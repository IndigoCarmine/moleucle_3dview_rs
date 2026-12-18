//! The viewport fits the camera's near/far planes around the molecule *and*
//! the renderer's overlays, whichever renderer it drives: an overlay rod well
//! behind a small molecule must not be cut off by a far plane hugging the
//! atoms.
//!
//! Needs a wgpu adapter (a software one will do). Without one each test
//! prints why and passes without checking anything.

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::{
    AdditionalRender, Atom, Element, ImageExportRequest, InteractiveMoleculeViewport, Molecule,
    MoleculeRenderer, OffscreenRenderer, PresentationRenderer, RenderFrameState, Scene,
    SchematicRenderer, SketchRenderer,
};

const SIZE: u32 = 128;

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

/// A red rod across the middle of the view, 4 nm behind the camera's
/// target: past a far plane fitted to the 1 nm molecule alone.
struct FarRod;

impl AdditionalRender for FarRod {
    fn update_scene(&self, scene: &mut Scene, _frame: &RenderFrameState<'_>) {
        self.add_cylinder(
            scene,
            Vec3::new(0.0, -0.5, 3.0),
            Vec3::new(0.0, 0.5, 3.0),
            0.15,
            (1.0, 0.0, 0.0, 1.0),
        );
    }
}

fn centre_pixel<R: MoleculeRenderer>(state: &egui_wgpu::RenderState, renderer: R) -> [u8; 4] {
    let mut viewport = InteractiveMoleculeViewport::with_renderer(renderer);
    // Two unbonded carbons 1 nm apart: the default camera frames them from
    // 1 nm away, looking down +z at the empty middle.
    viewport.set_molecule(Molecule::from_atoms_bonds(
        vec![
            Atom::new(Vec3::new(-0.5, 0.0, 0.0), Element::new("C")),
            Atom::new(Vec3::new(0.5, 0.0, 0.0), Element::new("C")),
        ],
        Vec::new(),
    ));
    viewport.focus_on_molecule_center();
    viewport.add_additional_render_box(Box::new(FarRod));
    let request = ImageExportRequest {
        width: SIZE,
        height: SIZE,
        clear_color: [1.0, 1.0, 1.0, 1.0],
        supersample: 1,
        mesh_resolution: None,
        ..ImageExportRequest::default()
    };
    // Overlay bounds come from the previous frame: render once to build them.
    viewport
        .render_image(state, &request)
        .expect("first export");
    let image = viewport.render_image(state, &request).expect("export");
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    let p = &image.rgba[i..i + 4];
    [p[0], p[1], p[2], p[3]]
}

fn assert_red(name: &str, p: [u8; 4]) {
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        p[3] > 0 && r > g + 60 && r > b + 60,
        "{name}: the far overlay rod is clipped, centre is {p:?}"
    );
}

#[test]
fn offscreen_keeps_far_overlays_inside_the_clip_planes() {
    let Some(state) = render_state() else { return };
    assert_red(
        "OffscreenRenderer",
        centre_pixel(&state, OffscreenRenderer::new()),
    );
}

#[test]
fn presentation_keeps_far_overlays_inside_the_clip_planes() {
    let Some(state) = render_state() else { return };
    assert_red(
        "PresentationRenderer",
        centre_pixel(&state, PresentationRenderer::new()),
    );
}

#[test]
fn schematic_keeps_far_overlays_inside_the_clip_planes() {
    let Some(state) = render_state() else { return };
    assert_red(
        "SchematicRenderer",
        centre_pixel(&state, SchematicRenderer::new()),
    );
}

#[test]
fn sketch_keeps_far_overlays_inside_the_clip_planes() {
    let Some(state) = render_state() else { return };
    assert_red(
        "SketchRenderer",
        centre_pixel(&state, SketchRenderer::new()),
    );
}
