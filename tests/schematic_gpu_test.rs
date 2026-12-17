//! Off-screen smoke tests of the `SchematicRenderer`: it draws a benzene ring
//! and a chain through the shared `MoleculeRenderer` contract, keeps alpha for
//! transparent exports, honours visibility and opacity, and works inside
//! `InteractiveMoleculeViewport::with_renderer`.
//!
//! Needs a wgpu adapter (a software one such as WARP or llvmpipe will do). When
//! none is available each test prints why and passes without checking
//! anything, like `outline_gpu_test.rs`.

use lin_alg::f32::Vec3;
use moleucle_3dview_rs::schematic::{RingMode, SchematicRenderer, SchematicStyle};
use moleucle_3dview_rs::{
    default_color_fn, Atom, Bond, Camera, Element, ImageExportRequest, InteractiveMoleculeViewport,
    Molecule, MoleculeRenderer, OrbitalCamera, RenderFrameState, RenderStyle,
};

const SIZE: u32 = 160;
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// The default palette's background, #FAF7F2.
const OFF_WHITE: [u8; 3] = [0xFA, 0xF7, 0xF2];

fn render_state() -> Option<egui_wgpu::RenderState> {
    let instance = egui_wgpu::wgpu::Instance::default();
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

/// Benzene (Kekulé) in the xy plane plus a hexyl chain on one carbon.
fn phenylhexane() -> Molecule {
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for k in 0..6 {
        let t = k as f32 * std::f32::consts::PI / 3.0;
        atoms.push(Atom::new(
            Vec3::new(0.139 * t.cos(), 0.139 * t.sin(), 0.0),
            Element::new("C"),
        ));
        bonds.push(Bond::new(k, (k + 1) % 6, if k % 2 == 0 { 2 } else { 1 }));
    }
    let mut prev = 0;
    for i in 0..6 {
        let x = 0.139 + 0.15 + i as f32 * 0.127;
        let y = if i % 2 == 0 { 0.0 } else { 0.085 };
        atoms.push(Atom::new(Vec3::new(x, y, 0.0), Element::new("C")));
        bonds.push(Bond::new(prev, atoms.len() - 1, 1));
        prev = atoms.len() - 1;
    }
    Molecule::from_atoms_bonds(atoms, bonds)
}

fn camera_for(mol: &Molecule) -> OrbitalCamera {
    let mut camera = OrbitalCamera::default();
    camera.set_aspect(1.0);
    camera.center = mol.center();
    camera.radius = 2.5;
    camera.near = 0.5;
    camera.far = 10.0;
    camera
}

fn frame<'a>(mol: &'a Molecule, camera: &OrbitalCamera, clear: [f32; 4]) -> RenderFrameState<'a> {
    let rot = camera.camera_rotation();
    RenderFrameState::new(
        Some(mol),
        camera.view_projection().data,
        Some(camera.position()),
        camera.fov_y(),
        rot.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        rot.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        rot.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
        default_color_fn,
        None,
        RenderStyle::BallStick,
        16,
        false,
        1.0,
    )
    .with_clear_color(clear)
}

/// Render through the trait only, as any host would.
fn render<R: MoleculeRenderer>(
    state: &egui_wgpu::RenderState,
    renderer: &mut R,
    frame: &RenderFrameState<'_>,
) -> Vec<u8> {
    renderer
        .ensure_resources(state, SIZE, SIZE)
        .expect("resources");
    renderer
        .render_frame_with_state(state, frame)
        .expect("render");
    assert_eq!(renderer.size(), (SIZE, SIZE));
    assert!(renderer.texture_id().is_some());
    let rgba = renderer.read_rgba(state).expect("readback");
    assert_eq!(rgba.len(), (SIZE * SIZE * 4) as usize);
    rgba
}

fn pixels(rgba: &[u8]) -> impl Iterator<Item = &[u8]> {
    rgba.chunks_exact(4)
}

fn is_background(px: &[u8]) -> bool {
    px[3] == 255 && (0..3).all(|c| (px[c] as i32 - OFF_WHITE[c] as i32).abs() <= 2)
}

/// Dark, blue-green: the backbone teal.
fn is_teal(px: &[u8]) -> bool {
    px[0] < 90 && px[1] > px[0] && px[2] > px[0] && px[1] < 140
}

/// Green dominant, mid-light: the sage chain colour.
fn is_sage(px: &[u8]) -> bool {
    let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
    g > r + 15 && g > b + 10 && g > 120
}

#[test]
fn draws_ring_and_chain_on_the_palette_background() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let camera = camera_for(&mol);
    let mut renderer = SchematicRenderer::new();
    let image = render(&state, &mut renderer, &frame(&mol, &camera, WHITE));

    let background = pixels(&image).filter(|p| is_background(p)).count();
    let teal = pixels(&image).filter(|p| is_teal(p)).count();
    let sage = pixels(&image).filter(|p| is_sage(p)).count();
    let total = (SIZE * SIZE) as usize;
    assert!(background > total / 2, "background {background}/{total}");
    assert!(teal > 50, "teal ring pixels: {teal}");
    assert!(sage > 50, "sage chain pixels: {sage}");
    // Corner is background, opaque.
    assert!(is_background(&image[..4]), "{:?}", &image[..4]);
    // Benzene + 6-carbon chain: 6 ring strokes and 2 chain capsules.
    assert_eq!(renderer.instance_count(), 8);
}

#[test]
fn transparent_clear_keeps_alpha() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let camera = camera_for(&mol);
    let mut renderer = SchematicRenderer::new();
    let image = render(&state, &mut renderer, &frame(&mol, &camera, [0.0; 4]));
    let clear = pixels(&image).filter(|p| p[3] == 0).count();
    let solid = pixels(&image).filter(|p| p[3] == 255).count();
    assert!(
        clear > (SIZE * SIZE / 2) as usize,
        "transparent pixels: {clear}"
    );
    assert!(solid > 100, "opaque pixels: {solid}");
    // Premultiplied: no channel exceeds alpha.
    assert!(pixels(&image).all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]));
}

#[test]
fn hidden_atoms_and_zero_opacity_draw_nothing() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let camera = camera_for(&mol);
    let mut renderer = SchematicRenderer::new();

    let hidden = vec![false; mol.atoms.len()];
    let f = frame(&mol, &camera, WHITE).with_visible_atoms(Some(&hidden));
    let image = render(&state, &mut renderer, &f);
    assert!(pixels(&image).all(is_background));

    let mut f = frame(&mol, &camera, WHITE);
    f.molecule_opacity = 0.0;
    let image = render(&state, &mut renderer, &f);
    assert!(pixels(&image).all(is_background));

    // Hiding only the chain keeps the ring.
    let mut ring_only = vec![true; mol.atoms.len()];
    for v in ring_only.iter_mut().skip(6) {
        *v = false;
    }
    let f = frame(&mol, &camera, WHITE).with_visible_atoms(Some(&ring_only));
    let image = render(&state, &mut renderer, &f);
    assert!(pixels(&image).any(is_teal));
    assert!(!pixels(&image).any(is_sage));
}

#[test]
fn style_changes_take_effect_without_a_new_revision() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let camera = camera_for(&mol);
    let mut renderer = SchematicRenderer::new();
    let f = frame(&mol, &camera, WHITE).with_geometry_revision(7);
    let before = render(&state, &mut renderer, &f);
    let mut style = SchematicStyle::default();
    style.skeleton.atoms_per_bead = 2;
    renderer.set_style(style);
    let after = render(&state, &mut renderer, &f);
    assert_eq!(
        renderer.instance_count(),
        9,
        "6 ring strokes + 3 chain capsules"
    );
    assert_ne!(before, after);
}

#[test]
fn works_inside_the_generic_viewport() {
    let Some(state) = render_state() else { return };
    let mut viewport = InteractiveMoleculeViewport::with_renderer(SchematicRenderer::new());
    viewport.set_molecule(phenylhexane());
    viewport.focus_on_molecule_center();
    let image = viewport
        .render_image(
            &state,
            &ImageExportRequest {
                width: 120,
                height: 90,
                clear_color: WHITE,
                supersample: 2,
                ..ImageExportRequest::default()
            },
        )
        .expect("export");
    assert_eq!((image.width, image.height), (120, 90));
    assert!(image.rgba.chunks_exact(4).any(is_teal));
    assert!(image.rgba.chunks_exact(4).any(is_background));
}

/// The ring centre is empty in the stroke modes and filled by the plate.
#[test]
fn plate_mode_fills_the_ring_centre() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let mut camera = camera_for(&mol);
    // Centre the benzene ring in the view.
    camera.center = Vec3::new_zero();
    let mut renderer = SchematicRenderer::new();
    let centre = |image: &[u8]| -> Vec<u8> {
        let i = (((SIZE / 2) * SIZE + SIZE / 2) * 4) as usize;
        image[i..i + 4].to_vec()
    };
    for (mode, filled) in [
        (RingMode::Pairs, false),
        (RingMode::Loop, false),
        (RingMode::Plate, true),
    ] {
        let mut style = SchematicStyle::default();
        style.skeleton.ring_mode = mode;
        renderer.set_style(style);
        let image = render(&state, &mut renderer, &frame(&mol, &camera, WHITE));
        let px = centre(&image);
        assert_eq!(is_teal(&px), filled, "{mode:?}: centre pixel {px:?}");
        assert_eq!(is_background(&px), !filled, "{mode:?}: centre pixel {px:?}");
    }
}

/// Exports are always transparent, whatever the frame's clear colour, and
/// come back with straight alpha.
#[test]
fn export_image_is_transparent_whatever_the_clear_colour() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let camera = camera_for(&mol);
    let mut renderer = SchematicRenderer::new();
    // An on-screen frame first, so the export has to resize and restore.
    render(&state, &mut renderer, &frame(&mol, &camera, WHITE));
    let image = renderer
        .export_image(&state, &frame(&mol, &camera, WHITE), 200, 200)
        .expect("export");
    assert_eq!((image.width, image.height), (200, 200));
    assert_eq!(renderer.size(), (SIZE, SIZE), "target size restored");
    let px = |x: u32, y: u32| &image.rgba[((y * 200 + x) * 4) as usize..][..4];
    for (x, y) in [(0, 0), (199, 0), (0, 199), (199, 199)] {
        assert_eq!(px(x, y)[3], 0, "corner ({x},{y})");
    }
    let opaque: Vec<&[u8]> = image.rgba.chunks_exact(4).filter(|p| p[3] == 255).collect();
    assert!(opaque.len() > 200);
    assert!(opaque.iter().any(|p| is_teal(p)));
    // Straight alpha: half-covered edge pixels keep the stroke colour
    // instead of fading towards black.
    let edges: Vec<&[u8]> = image
        .rgba
        .chunks_exact(4)
        .filter(|p| p[3] > 40 && p[3] < 215)
        .collect();
    assert!(!edges.is_empty());
    assert!(
        edges.iter().all(|p| p[0].max(p[1]).max(p[2]) > 40),
        "an edge pixel went dark: premultiplied colour leaked into the export"
    );
    // The next on-screen frame still has the palette background.
    let screen = render(&state, &mut renderer, &frame(&mol, &camera, WHITE));
    assert!(is_background(&screen[..4]));
}

/// Two single capsules crossing at different depths: the halo of the near
/// one cuts a real alpha-0 gap into the far one in an export.
#[test]
fn halo_gaps_are_see_through_in_exports() {
    let Some(state) = render_state() else { return };
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    // Near: three carbons along x at z = 0 (one capsule), centred on x = 0.
    for (i, x) in [-0.127f32, 0.0, 0.127].into_iter().enumerate() {
        let y = if i == 1 { 0.085 } else { 0.0 };
        atoms.push(Atom::new(Vec3::new(x, y, 0.0), Element::new("C")));
    }
    bonds.push(Bond::new(0, 1, 1));
    bonds.push(Bond::new(1, 2, 1));
    // Far: three carbons along y at z = 0.6, crossing behind it.
    for (i, y) in [-0.127f32, 0.0, 0.127].into_iter().enumerate() {
        let x = if i == 1 { 0.085 } else { 0.0 };
        atoms.push(Atom::new(Vec3::new(x, y + 0.04, 0.6), Element::new("C")));
    }
    bonds.push(Bond::new(3, 4, 1));
    bonds.push(Bond::new(4, 5, 1));
    let mol = Molecule::from_atoms_bonds(atoms, bonds);
    let mut camera = camera_for(&mol);
    camera.center = Vec3::new(0.0, 0.0, 0.3);
    camera.radius = 1.6;

    const W: u32 = 240;
    let view_proj = camera.view_projection().data;
    let to_pixel = |p: Vec3| -> (u32, u32) {
        let m = &view_proj;
        let clip = [
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15],
        ];
        let (nx, ny) = (clip[0] / clip[2], clip[1] / clip[2]);
        (
            ((nx + 1.0) * 0.5 * W as f32) as u32,
            ((1.0 - ny) * 0.5 * W as f32) as u32,
        )
    };
    // The far capsule's axis column, between its ends.
    let (x, top) = to_pixel(Vec3::new(0.0, 0.04 + 0.12, 0.6));
    let (_, bottom) = to_pixel(Vec3::new(0.0, 0.04 - 0.12, 0.6));

    let transparent_in_column = |halo_px: f32| -> usize {
        let mut renderer = SchematicRenderer::new();
        renderer.set_style(SchematicStyle {
            halo_px,
            ..SchematicStyle::default()
        });
        let image = renderer
            .export_image(&state, &frame(&mol, &camera, WHITE), W, W)
            .expect("export");
        (top..=bottom)
            .filter(|&y| image.rgba[((y * W + x) * 4 + 3) as usize] == 0)
            .count()
    };
    assert_eq!(
        transparent_in_column(0.0),
        0,
        "no halo: the far capsule is solid"
    );
    assert!(
        transparent_in_column(3.0) >= 2,
        "the halo should cut see-through pixels into the far capsule"
    );
}

/// The dark preset: on screen the background is its near-black and the
/// backbone a bright teal; its exports are transparent like every export.
#[test]
fn dark_palette_on_screen_and_exported() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let camera = camera_for(&mol);
    let mut renderer = SchematicRenderer::with_style(SchematicStyle::dark());
    let image = render(&state, &mut renderer, &frame(&mol, &camera, WHITE));
    let near_black = [0x14u8, 0x17, 0x1C];
    assert!(
        (0..3).all(|c| (image[c] as i32 - near_black[c] as i32).abs() <= 2) && image[3] == 255,
        "corner {:?}",
        &image[..4]
    );
    // Bright teal (#52ABA5-ish, shaded): green and blue well above red.
    let bright_teal = |p: &[u8]| p[3] == 255 && p[1] > 120 && p[2] > 110 && p[0] < 110;
    assert!(image.chunks_exact(4).any(bright_teal));

    let export = renderer
        .export_image(&state, &frame(&mol, &camera, WHITE), 160, 160)
        .expect("export");
    assert_eq!(export.rgba[3], 0, "export corner must be transparent");
    assert!(export.rgba.chunks_exact(4).any(bright_teal));
}

/// A red rod below the molecule, added the way the built-in overlays add
/// theirs (`AdditionalRender::add_cylinder`, i.e. `Scene::cylinder_impostors`).
struct RedRod(Vec3, Vec3);

impl moleucle_3dview_rs::AdditionalRender for RedRod {
    fn update_scene(
        &self,
        scene: &mut moleucle_3dview_rs::Scene,
        _frame: &RenderFrameState<'_>,
    ) {
        self.add_cylinder(scene, self.0, self.1, 0.04, (1.0, 0.0, 0.0, 1.0));
    }
}

#[test]
fn overlay_cylinder_impostors_are_drawn() {
    let Some(state) = render_state() else { return };
    let mol = phenylhexane();
    let camera = camera_for(&mol);
    let is_red = |p: &&[u8]| p[0] as i32 > p[1] as i32 + 80 && p[0] as i32 > p[2] as i32 + 80;

    let mut plain = SchematicRenderer::new();
    let before = render(&state, &mut plain, &frame(&mol, &camera, WHITE));
    let red_before = pixels(&before).filter(is_red).count();

    let mut renderer = SchematicRenderer::new();
    let c = mol.center();
    renderer.add_additional_render(Box::new(RedRod(
        c + Vec3::new(-0.6, -0.45, 0.0),
        c + Vec3::new(0.6, -0.45, 0.0),
    )));
    let image = render(&state, &mut renderer, &frame(&mol, &camera, WHITE));
    let red = pixels(&image).filter(is_red).count();
    assert!(
        red > red_before + 100,
        "overlay rod pixels: {red} (without the overlay: {red_before})"
    );
}
