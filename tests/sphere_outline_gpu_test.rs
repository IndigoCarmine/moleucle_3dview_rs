//! Renders one `Circles` atom off-screen with and without a sphere outline and
//! compares the pixels.
//!
//! Needs a wgpu adapter (a software one such as WARP or llvmpipe will do). When
//! none is available the test prints why and passes without checking anything,
//! so CI machines with no GPU stack are not failed by it.

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::{
    default_color_fn, Atom, Camera, Element, Molecule, OffscreenRenderer, OrbitalCamera,
    RenderFrameState, RenderStyle, SphereOutline,
};

const SIZE: u32 = 256;
/// World radius of the test atom. At the default orbital camera (10 nm away,
/// 45° vertical field of view) this is about 62 px on a 256 px target.
const ATOM_RADIUS: f32 = 2.0;
const BACKGROUND: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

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

/// Render one grey atom at the origin and return tightly packed RGBA rows.
fn render(
    state: &egui_wgpu::RenderState,
    renderer: &mut OffscreenRenderer,
    molecule: &Molecule,
) -> Vec<u8> {
    let camera = OrbitalCamera::default();
    let rotation = camera.camera_rotation();
    let radii = [ATOM_RADIUS];
    let colors = [[0.8, 0.8, 0.8, 1.0]];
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
        RenderStyle::Circles,
        renderer.mesh_resolution(),
        false,
        1.0,
    )
    .with_atom_attrs(Some(&radii), Some(&colors))
    .with_clear_color(BACKGROUND);

    renderer
        .render_frame_with_state(state, &frame)
        .expect("render");
    renderer.read_rgba(state).expect("readback")
}

fn luma(image: &[u8], x: u32, y: u32) -> f32 {
    let i = ((y * SIZE + x) * 4) as usize;
    (image[i] as f32 + image[i + 1] as f32 + image[i + 2] as f32) / 3.0
}

fn is_background(image: &[u8], x: u32, y: u32) -> bool {
    luma(image, x, y) > 250.0
}

#[test]
fn outline_darkens_only_the_silhouette_rim() {
    let Some(state) = render_state() else {
        return;
    };
    let molecule = Molecule::from_atoms_bonds(
        vec![Atom::new(Vec3::new(0.0, 0.0, 0.0), Element::new("C"))],
        Vec::new(),
    );

    let mut renderer = OffscreenRenderer::new();
    renderer.set_render_style(RenderStyle::Circles);
    renderer
        .ensure_resources(&state, SIZE, SIZE)
        .expect("resources");

    let plain = render(&state, &mut renderer, &molecule);
    renderer.set_sphere_outline(Some(SphereOutline {
        width_px: 4.0,
        color: [0.0, 0.0, 0.0],
    }));
    let outlined = render(&state, &mut renderer, &molecule);
    renderer.set_sphere_outline(None);
    let plain_again = render(&state, &mut renderer, &molecule);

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
    let top = (0..c)
        .find(|&y| !is_background(&plain, c, y))
        .expect("top edge");
    let bottom = (c..SIZE)
        .rev()
        .find(|&y| !is_background(&plain, c, y))
        .expect("bottom edge");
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
