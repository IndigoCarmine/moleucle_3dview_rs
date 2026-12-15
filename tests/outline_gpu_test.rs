//! Renders molecules off-screen with and without an [`Outline`] and compares
//! the pixels: one `Circles` atom (a rim inside the silhouette), and a
//! two-atom ball-and-stick molecule drawn as meshes, as periodic images, and
//! through the large-molecule impostor fallback (an inverted hull outside the
//! silhouette).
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
        renderer.mesh_resolution(),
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

/// How far the outlined image's silhouette reaches past the plain one on
/// column `x`, scanning down `rows`, and the brightest of the pixels it
/// gained.
fn top_growth(plain: &[u8], outlined: &[u8], x: u32, rows: std::ops::Range<u32>) -> (u32, f32) {
    let plain_top = first_drawn_row(plain, x, rows.clone()).expect("plain edge");
    let outlined_top = first_drawn_row(outlined, x, rows).expect("outlined edge");
    assert!(
        outlined_top <= plain_top,
        "column {x}: the outline shrank it"
    );
    let brightest_gained = (outlined_top..plain_top)
        .map(|y| luma(outlined, x, y))
        .fold(0.0, f32::max);
    (plain_top - outlined_top, brightest_gained)
}

/// Every pixel the outline turned from background into something is dark, and
/// lies within `reach` px of a pixel the plain image draws: the hull only adds
/// a band around the silhouettes.
fn assert_only_a_dark_band_was_added(plain: &[u8], outlined: &[u8], reach: i32) {
    let mut gained = 0;
    for y in 0..SIZE {
        for x in 0..SIZE {
            if !is_background(plain, x, y) || is_background(outlined, x, y) {
                continue;
            }
            gained += 1;
            assert!(
                luma(outlined, x, y) < 16.0,
                "gained pixel ({x}, {y}) is {}",
                luma(outlined, x, y)
            );
            let near_plain = (-reach..=reach).any(|dy| {
                (-reach..=reach).any(|dx| {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    (0..SIZE as i32).contains(&nx)
                        && (0..SIZE as i32).contains(&ny)
                        && !is_background(plain, nx as u32, ny as u32)
                })
            });
            assert!(
                near_plain,
                "gained pixel ({x}, {y}) is far from the molecule"
            );
        }
    }
    assert!(gained > 0, "the outline added nothing");
}

#[test]
fn ballstick_outline_is_a_hull_of_constant_width_around_balls_and_stick() {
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

    // The balls' and the stick's interiors are untouched: the hull is behind
    // the molecule's own front surface there.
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

    // The silhouette grows by the outline width, in dark pixels, over both a
    // ball and the stick (the hull is outside the silhouette, unlike the
    // `Circles` rim). One pixel of slack for rasterisation.
    let width = OUTLINE_PX as u32;
    for (what, x) in [("left ball", left_x), ("right ball", right_x), ("stick", c)] {
        let (growth, brightest) = top_growth(&plain, &outlined, x, 0..cy);
        assert!(
            (width - 1..=width + 1).contains(&growth),
            "{what}: silhouette grew by {growth} px, expected about {width}"
        );
        assert!(
            brightest < 16.0,
            "{what}: the gained band is {brightest}, not dark"
        );
    }
    let stick_top = first_drawn_row(&plain, c, 0..cy).unwrap();
    let ball_top = first_drawn_row(&plain, left_x, 0..cy).unwrap();
    assert!(
        cy - stick_top < (cy - ball_top) / 2,
        "the stick ({stick_top}) should be much thinner than a ball ({ball_top})"
    );

    assert_only_a_dark_band_was_added(&plain, &outlined, width as i32 + 1);
}

/// `BallOnly` draws the same sphere mesh, so it gets the same hull.
#[test]
fn ballonly_outline_grows_each_ball_by_the_width() {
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
    let (growth, brightest) = top_growth(&plain, &outlined, left_x, 0..cy);
    assert!((2..=4).contains(&growth), "grew by {growth} px");
    assert!(brightest < 16.0);
    assert_eq!(rgba(&plain, left_x, cy), rgba(&outlined, left_x, cy));
    // No stick: the gap between the balls stays background.
    assert!(is_background(&outlined, SIZE / 2, cy));
    assert_only_a_dark_band_was_added(&plain, &outlined, OUTLINE_PX as i32 + 1);
}

/// The hull replays the molecule's geometry with each periodic image's
/// translation, so every image is outlined.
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
        let (growth, brightest) = top_growth(&plain, &outlined, x, rows);
        assert!((1..=3).contains(&growth), "{what}: grew by {growth} px");
        assert!(brightest < 16.0, "{what}: band is {brightest}");
    }
}

/// Past the mesh budget `BallStick` is drawn as sphere impostors plus
/// instanced bond cylinders. The balls then get the `Circles` rim (inside
/// their silhouette) and the bonds their own inverted hull, which checks the
/// instanced cylinder's mirrored winding.
#[test]
fn ballstick_fallback_outlines_balls_with_a_rim_and_bonds_with_a_hull() {
    let Some(state) = render_state() else {
        return;
    };
    // Comfortably past MAX_MESH_ATOMS (about 58k with the 240 MB vertex
    // budget). If that limit grows past this, the balls are drawn as meshes
    // again and the "rim, not hull" check below fails, pointing here.
    let (molecule, radii, colors) = dimer(80_000);
    let shot = Shot {
        molecule: &molecule,
        style: RenderStyle::BallStick,
        camera: close_camera(0.8),
        radii: &radii,
        colors: &colors,
        images: None,
    };
    let (plain, outlined, plain_again) = render_three(&state, &shot, black(OUTLINE_PX));
    assert_eq!(plain, plain_again);

    let (left_x, cy) = project(&shot.camera, Vec3::new(-HALF_BOND, 0.0, 0.0));
    let c = SIZE / 2;

    // Balls: the silhouette stays put and its inside edge turns dark.
    let (ball_growth, _) = top_growth(&plain, &outlined, left_x, 0..cy);
    assert_eq!(
        ball_growth, 0,
        "impostor balls should keep their silhouette"
    );
    let ball_top = first_drawn_row(&plain, left_x, 0..cy).unwrap();
    assert!(luma(&outlined, left_x, ball_top + 1) < 16.0);
    assert_eq!(rgba(&plain, left_x, cy), rgba(&outlined, left_x, cy));

    // Bond: grows by the width in dark pixels, interior untouched.
    let (bond_growth, brightest) = top_growth(&plain, &outlined, c, 0..cy);
    let width = OUTLINE_PX as u32;
    assert!(
        (width - 1..=width + 1).contains(&bond_growth),
        "bond grew by {bond_growth} px"
    );
    assert!(brightest < 16.0);
    assert_eq!(rgba(&plain, c, cy), rgba(&outlined, c, cy));
}
