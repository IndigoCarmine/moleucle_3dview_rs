//! Renders ball-and-stick molecules off-screen and checks, in pixels, what the
//! ray-traced impostors promise: balls are round however close the camera is,
//! a stick is one continuous rod of constant width coloured half and half like
//! its atoms, and depth is per pixel, so a stick passing behind a ball is
//! hidden by it and one passing in front of a ball hides it.
//!
//! Needs a wgpu adapter (a software one such as WARP or llvmpipe will do). When
//! none is available each test prints why and passes without checking
//! anything, so CI machines with no GPU stack are not failed by it.

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::{
    default_color_fn, Atom, Bond, Camera, Element, Molecule, OffscreenRenderer, OrbitalCamera,
    RenderFrameState, RenderStyle,
};

const SIZE: u32 = 256;
const RED: [f32; 4] = [0.9, 0.1, 0.1, 1.0];
const BLUE: [f32; 4] = [0.1, 0.2, 0.9, 1.0];
const GREEN: [f32; 4] = [0.1, 0.8, 0.1, 1.0];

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

fn camera_at(distance: f32) -> OrbitalCamera {
    OrbitalCamera {
        radius: distance,
        near: 0.01,
        ..OrbitalCamera::default()
    }
}

/// Render `molecule` in ball-and-stick on white and return RGBA rows.
fn render(
    state: &egui_wgpu::RenderState,
    molecule: &Molecule,
    radii: &[f32],
    colors: &[[f32; 4]],
    camera: &OrbitalCamera,
) -> Vec<u8> {
    let mut renderer = OffscreenRenderer::new();
    renderer.set_render_style(RenderStyle::BallStick);
    renderer
        .ensure_resources(state, SIZE, SIZE)
        .expect("resources");
    let rotation = camera.camera_rotation();
    let frame = RenderFrameState::new(
        Some(molecule),
        camera.view_projection().data,
        Some(camera.position()),
        camera.fov_y(),
        rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
        default_color_fn,
        None,
        RenderStyle::BallStick,
        0,
        false,
        1.0,
    )
    .with_atom_attrs(Some(radii), Some(colors))
    .with_clear_color([1.0, 1.0, 1.0, 1.0]);
    renderer
        .render_frame_with_state(state, &frame)
        .expect("render");
    renderer.read_rgba(state).expect("readback")
}

fn pixel(image: &[u8], x: u32, y: u32) -> [f32; 3] {
    let i = ((y * SIZE + x) * 4) as usize;
    [image[i] as f32, image[i + 1] as f32, image[i + 2] as f32]
}

fn is_background(image: &[u8], x: u32, y: u32) -> bool {
    pixel(image, x, y).iter().all(|&c| c > 250.0)
}

/// Which of the three test colours a pixel shows, by its dominant channel.
fn hue(image: &[u8], x: u32, y: u32) -> Option<&'static str> {
    let [r, g, b] = pixel(image, x, y);
    if r > g + 40.0 && r > b + 40.0 {
        Some("red")
    } else if g > r + 40.0 && g > b + 40.0 {
        Some("green")
    } else if b > r + 40.0 && b > g + 20.0 {
        Some("blue")
    } else {
        None
    }
}

/// Pixel coordinates (x right, y down) of world point `p`, unrounded.
fn project(camera: &OrbitalCamera, p: Vec3) -> (f32, f32) {
    let m = camera.view_projection().data;
    let clip = |row: usize| m[row] * p.x + m[4 + row] * p.y + m[8 + row] * p.z + m[12 + row];
    let w = clip(3);
    (
        (clip(0) / w * 0.5 + 0.5) * SIZE as f32,
        (0.5 - clip(1) / w * 0.5) * SIZE as f32,
    )
}

/// The camera's right, up and towards-the-eye directions in the world.
fn camera_axes(camera: &OrbitalCamera) -> (Vec3, Vec3, Vec3) {
    let rotation = camera.camera_rotation();
    let right = rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0));
    let up = rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0));
    let towards_eye = (camera.position() - camera.center).to_normalized();
    (right, up, towards_eye)
}

/// The distance from `(cx, cy)` to the last pixel of the shape under it,
/// walking out along each of `rays` evenly spaced directions, skipping those
/// within `skip` radians of `skip_dir` (where a stick leaves the ball).
fn radii_around(
    image: &[u8],
    (cx, cy): (f32, f32),
    rays: usize,
    skip: Option<(f32, f32)>,
) -> Vec<f32> {
    let mut out = Vec::new();
    for i in 0..rays {
        let angle = i as f32 / rays as f32 * std::f32::consts::TAU;
        if let Some((dir, width)) = skip {
            let d = (angle - dir).rem_euclid(std::f32::consts::TAU);
            if d < width || d > std::f32::consts::TAU - width {
                continue;
            }
        }
        let (dx, dy) = (angle.cos(), angle.sin());
        // Sub-pixel steps; the edge is the last step still on the shape.
        let mut edge = 0.0;
        let mut t = 0.0;
        while t < SIZE as f32 {
            let (x, y) = (cx + dx * t, cy + dy * t);
            if x < 0.0 || y < 0.0 || x >= SIZE as f32 || y >= SIZE as f32 {
                break;
            }
            if is_background(image, x as u32, y as u32) {
                break;
            }
            edge = t;
            t += 0.25;
        }
        out.push(edge);
    }
    out
}

fn spread(values: &[f32]) -> (f32, f32) {
    let min = values.iter().cloned().fold(f32::MAX, f32::min);
    let max = values.iter().cloned().fold(f32::MIN, f32::max);
    (min, max)
}

/// One bond along the camera's horizontal: a red and a blue ball 0.24 nm
/// apart, joined by the single-bond stick.
#[test]
fn a_single_bond_has_round_balls_and_a_continuous_two_coloured_stick() {
    let Some(state) = render_state() else {
        return;
    };
    let camera = camera_at(0.8);
    let (right, _, _) = camera_axes(&camera);
    let (a, b) = (right * -0.12, right * 0.12);
    let molecule = Molecule::from_atoms_bonds(
        vec![
            Atom::new(a, Element::new("C")),
            Atom::new(b, Element::new("C")),
        ],
        vec![Bond::new(0, 1, 1)],
    );
    let image = render(&state, &molecule, &[0.06, 0.06], &[RED, BLUE], &camera);

    let (ax, ay) = project(&camera, a);
    let (bx, by) = project(&camera, b);
    assert!((ay - by).abs() < 0.5, "the bond should be horizontal");

    // Round balls: the same radius in every direction but along the stick.
    for (what, centre, towards_stick) in [
        ("red ball", (ax, ay), 0.0),
        ("blue ball", (bx, by), std::f32::consts::PI),
    ] {
        let radii = radii_around(&image, centre, 48, Some((towards_stick, 0.6)));
        let (min, max) = spread(&radii);
        assert!(
            (15.0..35.0).contains(&min),
            "{what}: unexpected radius {min} px"
        );
        assert!(max - min <= 1.5, "{what}: radii {min}..{max} px, not round");
    }

    // A continuous stick from ball to ball, red on the red atom's half and
    // blue on the other.
    let cy = ay.round() as u32;
    let (left, right_px) = (ax.round() as u32, bx.round() as u32);
    let mid = (left + right_px) / 2;
    for x in left..=right_px {
        assert!(!is_background(&image, x, cy), "gap in the stick at x = {x}");
    }
    for x in mid - 12..mid - 2 {
        assert_eq!(hue(&image, x, cy), Some("red"), "x = {x}");
    }
    for x in mid + 3..mid + 12 {
        assert_eq!(hue(&image, x, cy), Some("blue"), "x = {x}");
    }

    // Of constant width along its visible length.
    let half_width = |x: u32| {
        let up = (0..cy)
            .rev()
            .find(|&y| is_background(&image, x, y))
            .unwrap();
        let down = (cy..SIZE).find(|&y| is_background(&image, x, y)).unwrap();
        (down - up) as i32
    };
    let widths: Vec<i32> = [mid - 8, mid, mid + 8].map(half_width).to_vec();
    assert!(
        widths.iter().max().unwrap() - widths.iter().min().unwrap() <= 1,
        "stick widths {widths:?}"
    );
    let ball_height = half_width(left);
    assert!(
        widths[1] * 2 < ball_height,
        "the stick ({}) should be much thinner than a ball ({ball_height})",
        widths[1]
    );
}

/// Zoomed in until a ball is a hundred pixels across, its silhouette is still
/// a circle to within a pixel. The old coarsest UV-sphere mesh drew a ball as
/// a hexagonal outline whose radius varied by ~13 %.
#[test]
fn a_close_up_ball_is_perfectly_round() {
    let Some(state) = render_state() else {
        return;
    };
    let camera = camera_at(0.25);
    let molecule =
        Molecule::from_atoms_bonds(vec![Atom::new(camera.center, Element::new("C"))], vec![]);
    let image = render(&state, &molecule, &[0.06], &[GREEN], &camera);

    let centre = project(&camera, camera.center);
    let radii = radii_around(&image, centre, 96, None);
    let (min, max) = spread(&radii);
    assert!(min > 50.0, "the ball is only {min} px in radius");
    assert!(max - min <= 1.0, "radii {min}..{max} px, not round");
}

/// A red–blue stick behind a green ball is hidden where the ball covers it
/// and shows on either side; the same stick in front of the ball hides it.
#[test]
fn depth_is_per_pixel_where_a_stick_passes_a_ball() {
    let Some(state) = render_state() else {
        return;
    };
    let camera = camera_at(0.8);
    let (right, _, towards_eye) = camera_axes(&camera);
    let colors = [RED, BLUE, GREEN];
    // Small end balls, so the stick between them is long.
    let radii = [0.02, 0.02, 0.05];

    for (stick_depth, ball_depth, expect_at_ball) in
        [(-0.12, 0.12, "green"), (0.12, -0.12, "stick")]
    {
        let stick = towards_eye * stick_depth;
        let molecule = Molecule::from_atoms_bonds(
            vec![
                Atom::new(stick - right * 0.2, Element::new("C")),
                Atom::new(stick + right * 0.2, Element::new("C")),
                Atom::new(towards_eye * ball_depth, Element::new("C")),
            ],
            vec![Bond::new(0, 1, 1)],
        );
        let image = render(&state, &molecule, &radii, &colors, &camera);

        let (cx, cy) = project(&camera, towards_eye * ball_depth);
        let (cx, cy) = (cx.round() as u32, cy.round() as u32);
        match expect_at_ball {
            "green" => {
                // The ball hides the stick across its whole disc, the band
                // the stick would cross included...
                for dx in -10i32..=10 {
                    let x = (cx as i32 + dx) as u32;
                    assert_eq!(hue(&image, x, cy), Some("green"), "x = {x}");
                }
                // ...and the stick carries on, unbroken, on both sides.
                let ball_px = radii_around(&image, (cx as f32, cy as f32), 8, None)[2];
                let (ex, _) = project(&camera, stick - right * 0.2);
                for x in (ex.round() as u32 + 6)..(cx - ball_px as u32 - 2) {
                    assert_eq!(hue(&image, x, cy), Some("red"), "x = {x}");
                }
                let (fx, _) = project(&camera, stick + right * 0.2);
                for x in (cx + ball_px as u32 + 2)..(fx.round() as u32 - 6) {
                    assert_eq!(hue(&image, x, cy), Some("blue"), "x = {x}");
                }
            }
            _ => {
                // In front, the stick covers the ball's middle row; the ball
                // still shows above and below the stick.
                let stick_colour = hue(&image, cx, cy);
                assert!(
                    matches!(stick_colour, Some("red") | Some("blue")),
                    "{stick_colour:?} at the ball's centre"
                );
                for dx in [-12i32, -6, 6, 12] {
                    let x = (cx as i32 + dx) as u32;
                    assert!(
                        matches!(hue(&image, x, cy), Some("red") | Some("blue")),
                        "x = {x}"
                    );
                }
                assert_eq!(hue(&image, cx, cy - 15), Some("green"));
                assert_eq!(hue(&image, cx, cy + 15), Some("green"));
            }
        }
    }
}
