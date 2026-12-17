//! Renders molecules off-screen with and without an [`Outline`] and compares
//! the pixels: one `Circles` atom, and a two-atom ball-and-stick (and
//! ball-only) molecule, alone, as periodic images, and among tens of thousands
//! of atoms. Every style draws the outline the same way: a dark rim of the
//! requested width inside each ray-traced ball's and stick's silhouette.
//!
//! Needs a wgpu adapter (a software one such as WARP or llvmpipe will do). When
//! none is available each test prints why and passes without checking
//! anything, so CI machines with no GPU stack are not failed by it.

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::{
    default_color_fn, Atom, Bond, Camera, Element, Molecule, OffscreenRenderer, OrbitalCamera,
    Outline, PeriodicImages, RenderFrameState, RenderStyle, SimulationCellState,
};

const SIZE: u32 = 256;
/// World radius of the `Circles` test atom. At the default orbital camera
/// (10 nm away, 45° vertical field of view) this is about 62 px on a 256 px
/// target.
const ATOM_RADIUS: f32 = 2.0;
const BACKGROUND: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const GREY: [f32; 4] = [0.8, 0.8, 0.8, 1.0];

fn render_state() -> Option<egui_wgpu::RenderState> {
    let instance = wgpu::Instance::default();
    match pollster::block_on(egui_wgpu::RenderState::create(
        &egui_wgpu::WgpuConfiguration::default(),
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    )) {
        Ok(state) => Some(state),
        Err(e) => {
            eprintln!("skipping: no wgpu adapter available ({e})");
            None
        }
    }
}

/// What to draw, and from where.
struct Shot<'a> {
    molecule: &'a Molecule,
    style: RenderStyle,
    camera: OrbitalCamera,
    radii: &'a [f32],
    colors: &'a [[f32; 4]],
    images: Option<&'a PeriodicImages>,
}

/// Render `shot` and return tightly packed RGBA rows.
fn render(
    state: &egui_wgpu::RenderState,
    renderer: &mut OffscreenRenderer,
    shot: &Shot<'_>,
) -> Vec<u8> {
    let camera = &shot.camera;
    let rotation = camera.camera_rotation();
    let frame = RenderFrameState::new(
        Some(shot.molecule),
        camera.view_projection().data,
        Some(camera.position()),
        camera.fov_y(),
        rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
        default_color_fn,
        None,
        shot.style,
        0,
        false,
        1.0,
    )
    .with_atom_attrs(Some(shot.radii), Some(shot.colors))
    .with_periodic_images(shot.images)
    .with_clear_color(BACKGROUND);

    renderer
        .render_frame_with_state(state, &frame)
        .expect("render");
    renderer.read_rgba(state).expect("readback")
}

/// Plain, outlined with `outline`, and plain again.
fn render_three(
    state: &egui_wgpu::RenderState,
    shot: &Shot<'_>,
    outline: Outline,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut renderer = OffscreenRenderer::new();
    renderer.set_render_style(shot.style);
    renderer
        .ensure_resources(state, SIZE, SIZE)
        .expect("resources");

    let plain = render(state, &mut renderer, shot);
    renderer.set_outline(Some(outline));
    let outlined = render(state, &mut renderer, shot);
    renderer.set_outline(None);
    let plain_again = render(state, &mut renderer, shot);
    (plain, outlined, plain_again)
}

fn luma(image: &[u8], x: u32, y: u32) -> f32 {
    let i = ((y * SIZE + x) * 4) as usize;
    (image[i] as f32 + image[i + 1] as f32 + image[i + 2] as f32) / 3.0
}

fn rgba(image: &[u8], x: u32, y: u32) -> &[u8] {
    &image[((y * SIZE + x) * 4) as usize..][..4]
}

fn is_background(image: &[u8], x: u32, y: u32) -> bool {
    luma(image, x, y) > 250.0
}

/// The first non-background row of column `x`, scanning `rows` in order.
fn first_drawn_row(image: &[u8], x: u32, mut rows: impl Iterator<Item = u32>) -> Option<u32> {
    rows.find(|&y| !is_background(image, x, y))
}

/// Pixel coordinates of world point `p` under `camera` (y down).
fn project(camera: &OrbitalCamera, p: Vec3) -> (u32, u32) {
    let m = camera.view_projection().data;
    // Column-major: element (row, col) is m[col * 4 + row].
    let clip = |row: usize| m[row] * p.x + m[4 + row] * p.y + m[8 + row] * p.z + m[12 + row];
    let w = clip(3);
    let (nx, ny) = (clip(0) / w, clip(1) / w);
    let px = (nx * 0.5 + 0.5) * SIZE as f32;
    let py = (0.5 - ny * 0.5) * SIZE as f32;
    (px.round() as u32, py.round() as u32)
}

#[test]
fn circles_outline_darkens_only_the_silhouette_rim() {
    let Some(state) = render_state() else {
        return;
    };
    let molecule = Molecule::from_atoms_bonds(
        vec![Atom::new(Vec3::new(0.0, 0.0, 0.0), Element::new("C"))],
        Vec::new(),
    );
    let shot = Shot {
        molecule: &molecule,
        style: RenderStyle::Circles,
        camera: OrbitalCamera::default(),
        radii: &[ATOM_RADIUS],
        colors: &[GREY],
        images: None,
    };
    let (plain, outlined, plain_again) = render_three(&state, &shot, black(4.0));

    assert_eq!(
        plain, plain_again,
        "turning the outline off restores the plain image"
    );

    let c = SIZE / 2;
    // The interior is untouched.
    for (x, y) in [(c, c), (c + 20, c), (c, c - 20), (c - 20, c + 20)] {
        assert_eq!(
            luma(&plain, x, y),
            luma(&outlined, x, y),
            "interior pixel ({x}, {y}) changed"
        );
    }

    // The silhouette did not move: the same pixels are background in both.
    for i in (0..plain.len()).step_by(4) {
        let p = (i / 4) as u32;
        let (x, y) = (p % SIZE, p / SIZE);
        assert_eq!(
            is_background(&plain, x, y),
            is_background(&outlined, x, y),
            "coverage differs at ({x}, {y})"
        );
    }

    // Walk the centre column in from the top and bottom to the first sphere
    // pixel. A pixel just inside is rim: black with the outline. Without it,
    // one of the two (the side facing the key light) is clearly lit.
    let top = first_drawn_row(&plain, c, 0..c).expect("top edge");
    let bottom = first_drawn_row(&plain, c, (c..SIZE).rev()).expect("bottom edge");
    let radius_px = (bottom - top) as f32 / 2.0;
    assert!(
        (50.0..75.0).contains(&radius_px),
        "unexpected sphere size {radius_px} px"
    );

    let inside = [(c, top + 1), (c, bottom - 1)];
    for &(x, y) in &inside {
        assert!(
            luma(&outlined, x, y) < 16.0,
            "rim pixel ({x}, {y}) is {} with the outline",
            luma(&outlined, x, y)
        );
    }
    let brightest_plain_rim = inside
        .iter()
        .map(|&(x, y)| luma(&plain, x, y))
        .fold(0.0, f32::max);
    assert!(
        brightest_plain_rim > 60.0,
        "plain rim is already dark ({brightest_plain_rim}), the comparison proves nothing"
    );

    // About 4 px of rim: 8 px in from the edge the sphere is its own colour.
    assert_eq!(luma(&plain, c, top + 8), luma(&outlined, c, top + 8));
}

/// Two bonded atoms along x, 0.24 nm apart, as balls of `BALL` nm joined by
/// the default single-bond stick (0.018 nm radius), seen from 0.8 nm: the
/// balls are about 23 px in radius, the stick about 7 px, the centres about
/// 46 px either side of the image centre.
const BALL: f32 = 0.06;
const HALF_BOND: f32 = 0.12;
const OUTLINE_PX: f32 = 3.0;

fn dimer(extra_atoms: usize) -> (Molecule, Vec<f32>, Vec<[f32; 4]>) {
    let mut atoms = vec![
        Atom::new(Vec3::new(-HALF_BOND, 0.0, 0.0), Element::new("C")),
        Atom::new(Vec3::new(HALF_BOND, 0.0, 0.0), Element::new("C")),
    ];
    // Extra atoms sit exactly on atom 0, the same size and colour, so they
    // add nothing to the picture -- only to the atom count.
    atoms.extend(
        (0..extra_atoms).map(|_| Atom::new(Vec3::new(-HALF_BOND, 0.0, 0.0), Element::new("C"))),
    );
    let count = atoms.len();
    let molecule = Molecule::from_atoms_bonds(atoms, vec![Bond::new(0, 1, 1)]);
    (molecule, vec![BALL; count], vec![GREY; count])
}

fn close_camera(distance: f32) -> OrbitalCamera {
    OrbitalCamera {
        radius: distance,
        ..OrbitalCamera::default()
    }
}

fn black(width_px: f32) -> Outline {
    Outline {
        width_px,
        color: [0.0, 0.0, 0.0],
    }
}

/// Every pixel the outline changed lies on the molecule, inside its unchanged
/// silhouette, within `reach` px of the background (or in `stick_band`, where
/// the stick's own silhouette runs across the balls it enters), and was
/// darkened: the rim is only a band inside the silhouettes.
fn assert_only_an_inner_dark_band_changed(
    plain: &[u8],
    outlined: &[u8],
    reach: i32,
    stick_band: Option<(std::ops::Range<u32>, std::ops::Range<u32>)>,
) {
    let mut changed = 0;
    for y in 0..SIZE {
        for x in 0..SIZE {
            assert_eq!(
                is_background(plain, x, y),
                is_background(outlined, x, y),
                "coverage differs at ({x}, {y})"
            );
            if rgba(plain, x, y) == rgba(outlined, x, y) {
                continue;
            }
            changed += 1;
            assert!(
                luma(outlined, x, y) <= luma(plain, x, y),
                "changed pixel ({x}, {y}) got brighter"
            );
            let near_background = (-reach..=reach).any(|dy| {
                (-reach..=reach).any(|dx| {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    !(0..SIZE as i32).contains(&nx)
                        || !(0..SIZE as i32).contains(&ny)
                        || is_background(plain, nx as u32, ny as u32)
                })
            });
            let on_stick = stick_band
                .as_ref()
                .is_some_and(|(xs, ys)| xs.contains(&x) && ys.contains(&y));
            assert!(
                near_background || on_stick,
                "changed pixel ({x}, {y}) is deep inside the molecule"
            );
        }
    }
    assert!(changed > 0, "the outline changed nothing");
}

/// Walking down column `x` through `rows`, the first molecule pixel: black
/// just inside the edge with the outline, and the surface's own (lit,
/// brighter) colour `width + 2` px further in, the same in both images.
fn assert_rim_on_column(
    what: &str,
    plain: &[u8],
    outlined: &[u8],
    x: u32,
    rows: std::ops::Range<u32>,
    width: u32,
) {
    let top = first_drawn_row(plain, x, rows.clone()).expect("an edge");
    assert_eq!(
        Some(top),
        first_drawn_row(outlined, x, rows),
        "{what}: the outline moved the silhouette"
    );
    assert!(
        luma(outlined, x, top + 1) < 16.0,
        "{what}: rim pixel ({x}, {}) is {} with the outline",
        top + 1,
        luma(outlined, x, top + 1)
    );
    assert!(
        luma(plain, x, top + 1) > 40.0,
        "{what}: the plain edge is already dark, the comparison proves nothing"
    );
    let inside = top + width + 2;
    assert_eq!(
        rgba(plain, x, inside),
        rgba(outlined, x, inside),
        "{what}: ({x}, {inside}) is past the rim but changed"
    );
}

#[test]
fn ballstick_outline_is_a_rim_of_constant_width_inside_balls_and_stick() {
    let Some(state) = render_state() else {
        return;
    };
    let (molecule, radii, colors) = dimer(0);
    let shot = Shot {
        molecule: &molecule,
        style: RenderStyle::BallStick,
        camera: close_camera(0.8),
        radii: &radii,
        colors: &colors,
        images: None,
    };
    let (plain, outlined, plain_again) = render_three(&state, &shot, black(OUTLINE_PX));

    assert_eq!(
        plain, plain_again,
        "turning the outline off restores the plain image"
    );

    let (left_x, cy) = project(&shot.camera, Vec3::new(-HALF_BOND, 0.0, 0.0));
    let (right_x, _) = project(&shot.camera, Vec3::new(HALF_BOND, 0.0, 0.0));
    let c = SIZE / 2;
    assert!(
        (30..60).contains(&(c - left_x)) && (30..60).contains(&(right_x - c)),
        "atoms at {left_x} / {right_x}"
    );

    // The balls' and the stick's interiors are untouched: the rim is a band
    // along the silhouette only.
    for (x, y) in [
        (left_x, cy),
        (right_x, cy),
        (left_x, cy - 10),
        (right_x + 10, cy + 5),
        (c, cy),
        (c + 6, cy - 2),
    ] {
        assert!(
            !is_background(&plain, x, y),
            "({x}, {y}) is not on the molecule"
        );
        assert_eq!(
            rgba(&plain, x, y),
            rgba(&outlined, x, y),
            "interior pixel ({x}, {y}) changed"
        );
    }

    // The silhouette stays put and turns dark just inside its edge, over both
    // balls and the stick.
    let width = OUTLINE_PX as u32;
    for (what, x) in [("left ball", left_x), ("right ball", right_x), ("stick", c)] {
        assert_rim_on_column(what, &plain, &outlined, x, 0..cy, width);
    }
    let stick_top = first_drawn_row(&plain, c, 0..cy).unwrap();
    let ball_top = first_drawn_row(&plain, left_x, 0..cy).unwrap();
    assert!(
        cy - stick_top < (cy - ball_top) / 2,
        "the stick ({stick_top}) should be much thinner than a ball ({ball_top})"
    );

    // Where the stick runs out of a ball, its silhouette crosses the ball,
    // and its rim with it.
    let stick_half = cy - stick_top;
    let band = (
        left_x..right_x + 1,
        cy - stick_half - width - 1..cy + stick_half + width + 2,
    );
    assert_only_an_inner_dark_band_changed(&plain, &outlined, width as i32 + 1, Some(band));
}

/// `BallOnly` draws the same ray-traced balls, so it gets the same rim.
#[test]
fn ballonly_outline_is_a_rim_inside_each_ball() {
    let Some(state) = render_state() else {
        return;
    };
    let (molecule, radii, colors) = dimer(0);
    let shot = Shot {
        molecule: &molecule,
        style: RenderStyle::BallOnly,
        camera: close_camera(0.8),
        radii: &radii,
        colors: &colors,
        images: None,
    };
    let (plain, outlined, plain_again) = render_three(&state, &shot, black(OUTLINE_PX));
    assert_eq!(plain, plain_again);

    let (left_x, cy) = project(&shot.camera, Vec3::new(-HALF_BOND, 0.0, 0.0));
    assert_rim_on_column("left ball", &plain, &outlined, left_x, 0..cy, OUTLINE_PX as u32);
    assert_eq!(rgba(&plain, left_x, cy), rgba(&outlined, left_x, cy));
    // No stick: the gap between the balls stays background.
    assert!(is_background(&outlined, SIZE / 2, cy));
    assert_only_an_inner_dark_band_changed(&plain, &outlined, OUTLINE_PX as i32 + 1, None);
}

/// The rim is part of every impostor fragment, so each periodic image
/// replayed with its own translation is outlined.
#[test]
fn ballstick_outline_follows_periodic_images() {
    let Some(state) = render_state() else {
        return;
    };
    let (molecule, radii, colors) = dimer(0);
    // A second image 0.3 nm up, well clear of the first.
    let images = PeriodicImages::new(
        SimulationCellState::rectangular(Vec3::new(1.0, 0.3, 1.0)),
        [1, 2, 1],
    );
    let shot = Shot {
        molecule: &molecule,
        style: RenderStyle::BallStick,
        camera: close_camera(1.6),
        radii: &radii,
        colors: &colors,
        images: Some(&images),
    };
    let (plain, outlined, plain_again) = render_three(&state, &shot, black(2.0));
    assert_eq!(plain, plain_again);

    let (x, primary_y) = project(&shot.camera, Vec3::new(-HALF_BOND, 0.0, 0.0));
    let (_, image_y) = project(&shot.camera, Vec3::new(-HALF_BOND, 0.3, 0.0));
    assert!(
        image_y + 30 < primary_y,
        "image at {image_y}, primary at {primary_y}"
    );

    // Coming down the column, the image is the first thing drawn; the
    // primary cell's ball is the first thing below the gap between them.
    let gap = (image_y + primary_y) / 2;
    assert!(is_background(&outlined, x, gap));
    for (what, rows) in [("image", 0..image_y), ("primary", gap..primary_y)] {
        assert_rim_on_column(what, &plain, &outlined, x, rows, 2);
    }
}

/// There is no separate large-molecule path any more: the same two balls and
/// stick among 80 000 more atoms (all on top of atom 0, so they add nothing
/// to the picture) come out pixel for pixel as they do alone, outline
/// included. The old renderer switched to a different pipeline past ~58k
/// atoms, and this checked that the switch kept the outline.
#[test]
fn a_large_molecule_is_drawn_and_outlined_like_a_small_one() {
    let Some(state) = render_state() else {
        return;
    };
    let shots = [0, 80_000].map(|extra| {
        let (molecule, radii, colors) = dimer(extra);
        let shot = Shot {
            molecule: &molecule,
            style: RenderStyle::BallStick,
            camera: close_camera(0.8),
            radii: &radii,
            colors: &colors,
            images: None,
        };
        render_three(&state, &shot, black(OUTLINE_PX))
    });
    let [(small_plain, small_outlined, _), (large_plain, large_outlined, _)] = shots;
    assert!(small_plain == large_plain, "plain images differ");
    assert!(small_outlined == large_outlined, "outlined images differ");
    assert!(small_plain != small_outlined);
}
