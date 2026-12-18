//! Off-screen checks of the `PresentationRenderer`: ambient occlusion darkens
//! the contact between two touching spheres, and a transparent export keeps
//! its alpha (also through `InteractiveMoleculeViewport::with_renderer`).
//!
//! Needs a wgpu adapter (a software one will do). Without one each test
//! prints why and passes without checking anything.

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::presentation::Quality;
use moleucle_3dview_rs::{
    default_color_fn, Atom, Camera, Element, ImageExportRequest, InteractiveMoleculeViewport, Look,
    Molecule, MoleculeRenderer, OrbitalCamera, PresentationRenderer, PresentationStyle,
    RenderFrameState,
};

const SIZE: u32 = 256;
const R: f32 = 0.5;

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

fn camera() -> OrbitalCamera {
    OrbitalCamera {
        radius: 6.0,
        ..OrbitalCamera::default()
    }
}

fn render(
    state: &egui_wgpu::RenderState,
    look: Look,
    molecule: &Molecule,
    clear: [f32; 4],
) -> Vec<u8> {
    let mut renderer = PresentationRenderer::with_look(look);
    renderer.set_style(PresentationStyle::Spheres);
    renderer.set_quality(Quality::Full);
    renderer
        .ensure_resources(state, SIZE, SIZE)
        .expect("resources");
    let camera = camera();
    let rotation = camera.camera_rotation();
    let radii = vec![R; molecule.atoms.len()];
    let colors = vec![[0.8, 0.8, 0.8, 1.0]; molecule.atoms.len()];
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
        renderer.render_style(),
        renderer.mesh_resolution(),
        false,
        1.0,
    )
    .with_atom_attrs(Some(&radii), Some(&colors))
    .with_clear_color(clear);
    renderer
        .render_frame_with_state(state, &frame)
        .expect("render");
    renderer.read_rgba(state).expect("readback")
}

fn pixel(image: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    [image[i], image[i + 1], image[i + 2], image[i + 3]]
}

fn luma(image: &[u8], x: u32, y: u32) -> f32 {
    let p = pixel(image, x, y);
    (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0
}

fn project(p: Vec3) -> (u32, u32) {
    let m = camera().view_projection().data;
    let clip = |row: usize| m[row] * p.x + m[4 + row] * p.y + m[8 + row] * p.z + m[12 + row];
    let w = clip(3);
    let px = (clip(0) / w * 0.5 + 0.5) * SIZE as f32;
    let py = (0.5 - clip(1) / w * 0.5) * SIZE as f32;
    (px.round() as u32, py.round() as u32)
}

fn atoms(centres: &[Vec3]) -> Molecule {
    Molecule::from_atoms_bonds(
        centres
            .iter()
            .map(|&c| Atom::new(c, Element::new("C")))
            .collect(),
        Vec::new(),
    )
}

/// Paper with the lines and depth cue off, so only lighting and AO remain.
fn plain_look(ao: f32) -> Look {
    let mut look = Look::paper();
    look.silhouette.width_px = 0.0;
    look.depth_cue.strength = 0.0;
    look.ao.strength = ao;
    look
}

#[test]
fn ambient_occlusion_darkens_the_contact_between_two_spheres() {
    let Some(state) = render_state() else {
        return;
    };
    let single = atoms(&[Vec3::new(-R, 0.0, 0.0)]);
    let pair = atoms(&[Vec3::new(-R, 0.0, 0.0), Vec3::new(R, 0.0, 0.0)]);
    let white = [1.0, 1.0, 1.0, 1.0];

    // A point on the left sphere just beside the contact, and the same
    // point when the right sphere is absent (the isolated sphere's rim).
    let (x, y) = project(Vec3::new(-0.12 * R, 0.0, 0.0));
    let (cx, cy) = project(Vec3::new(-R, 0.0, 0.0));

    let single_ao = render(&state, plain_look(1.0), &single, white);
    let pair_ao = render(&state, plain_look(1.0), &pair, white);
    let single_off = render(&state, plain_look(0.0), &single, white);
    let pair_off = render(&state, plain_look(0.0), &pair, white);

    assert!(
        luma(&pair_ao, x, y) < 250.0,
        "the probe pixel is on the sphere"
    );
    let darkening_ao = luma(&single_ao, x, y) - luma(&pair_ao, x, y);
    let darkening_off = luma(&single_off, x, y) - luma(&pair_off, x, y);
    assert!(
        darkening_ao > 12.0,
        "with AO the gap is darker than the isolated rim (by {darkening_ao})"
    );
    assert!(
        darkening_off.abs() < 4.0,
        "without AO the neighbour does not change it ({darkening_off})"
    );
    // The far side of the sphere is untouched by the neighbour.
    let (fx, fy) = project(Vec3::new(-1.6 * R, 0.0, 0.0));
    assert!((luma(&single_ao, fx, fy) - luma(&pair_ao, fx, fy)).abs() < 8.0);
    // And the centre stays bright.
    assert!(luma(&pair_ao, cx, cy) > 120.0);
}

#[test]
fn transparent_background_keeps_alpha_for_every_look() {
    let Some(state) = render_state() else {
        return;
    };
    let molecule = atoms(&[Vec3::new(0.0, 0.0, 0.0)]);
    let (cx, cy) = project(Vec3::new(0.0, 0.0, 0.0));
    for look in Look::presets() {
        let image = render(&state, look, &molecule, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            pixel(&image, 2, 2)[3],
            0,
            "{}: corner is transparent",
            look.name
        );
        assert_eq!(
            pixel(&image, SIZE - 3, SIZE - 3)[3],
            0,
            "{}: corner",
            look.name
        );
        let centre = pixel(&image, cx, cy);
        assert!(centre[3] > 0, "{}: the atom is drawn", look.name);
        if look.material != moleucle_3dview_rs::Material::Glass {
            assert_eq!(centre[3], 255, "{}: an opaque atom is opaque", look.name);
        }
        // Premultiplied everywhere: no colour where there is no coverage,
        // which is what a background-coloured fringe would look like.
        for px in image.as_chunks::<4>().0 {
            for c in &px[..3] {
                assert!(*c <= px[3], "{}: premultiplied pixel {px:?}", look.name);
            }
        }
    }
}

#[test]
fn transparent_edges_have_no_dark_or_background_fringe() {
    let Some(state) = render_state() else {
        return;
    };
    // A light matte look with no ink line and no backdrop shadow: every
    // partially covered edge pixel must keep the sphere's own light colour
    // once un-premultiplied, not fade to black.
    let mut look = Look::porcelain();
    look.backdrop_shadow.strength = 0.0;
    let molecule = atoms(&[Vec3::new(0.0, 0.0, 0.0)]);
    let image = render(&state, look, &molecule, [0.0, 0.0, 0.0, 0.0]);
    let mut edge_pixels = 0;
    for px in image.as_chunks::<4>().0 {
        let a = px[3];
        if a == 0 || a == 255 {
            continue;
        }
        edge_pixels += 1;
        let straight = (px[0] as f32 + px[1] as f32 + px[2] as f32) / 3.0 * 255.0 / a as f32;
        assert!(straight > 90.0, "dark fringe: {px:?} -> {straight}");
    }
    assert!(
        edge_pixels > 20,
        "the silhouette is antialiased in alpha ({edge_pixels})"
    );
}

#[test]
fn the_depth_cue_does_not_fade_a_transparent_export() {
    let Some(state) = render_state() else {
        return;
    };
    // Two identical spheres at very different depths. On an opaque
    // background the far one fades towards it; with no background it must
    // not darken (there is nothing to fade to).
    let molecule = atoms(&[Vec3::new(-0.9, 0.0, -2.0), Vec3::new(0.9, 0.0, 2.0)]);
    let mut look = Look::stage();
    look.ao.strength = 0.0;
    look.silhouette.width_px = 0.0;
    let near = project(Vec3::new(-0.9, 0.0, -2.0 - R));
    let far = project(Vec3::new(0.9, 0.0, 2.0 - R));
    let opaque = render(&state, look, &molecule, [0.0, 0.0, 0.0, 1.0]);
    let clear = render(&state, look, &molecule, [0.0, 0.0, 0.0, 0.0]);
    let ratio = |img: &[u8]| luma(img, far.0, far.1) / luma(img, near.0, near.1).max(1.0);
    assert!(
        ratio(&opaque) < 0.85,
        "the cue fades the far sphere on screen"
    );
    assert!(
        ratio(&clear) > 0.9,
        "but not in a transparent export ({})",
        ratio(&clear)
    );
    assert_eq!(pixel(&clear, far.0, far.1)[3], 255);
}

#[test]
fn the_viewport_exports_through_the_presentation_renderer() {
    let Some(state) = render_state() else {
        return;
    };
    let mut viewport = InteractiveMoleculeViewport::with_renderer(PresentationRenderer::new());
    #[allow(deprecated)]
    viewport.set_render_style(moleucle_3dview_rs::RenderStyle::BallOnly);
    viewport.set_molecule(atoms(&[Vec3::new(0.0, 0.0, 0.0)]));
    viewport.set_atom_radii(Some(vec![1.5]));
    let image = viewport
        .render_image(
            &state,
            &ImageExportRequest {
                width: 128,
                height: 96,
                clear_color: [0.0, 0.0, 0.0, 0.0],
                supersample: 2,
                ..ImageExportRequest::default()
            },
        )
        .expect("export");
    assert_eq!((image.width, image.height), (128, 96));
    let at = |x: u32, y: u32| &image.rgba[((y * 128 + x) * 4) as usize..][..4];
    assert_eq!(at(1, 1)[3], 0, "transparent background");
    assert_eq!(at(64, 48)[3], 255, "opaque atom");
    // The look's outline is restored after the export.
    assert_eq!(
        viewport.outline().map(|o| o.width_px),
        Some(Look::paper().silhouette.width_px)
    );
}
