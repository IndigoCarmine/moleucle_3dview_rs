//! Per-atom drawing modes and opacity ([`AtomStyle`]) in every renderer:
//!
//! - (a) with no per-atom styles a renderer draws exactly what it drew before
//!   the list existed — also right after a frame that had one;
//! - (b) a molecule mixing `Spheres` and `Wireframe` atoms draws spheres only
//!   for the `Spheres` atoms;
//! - (c) a translucent atom in front of an opaque one lets the opaque one show
//!   through, partly.
//!
//! Needs a wgpu adapter (a software one such as WARP or llvmpipe will do).
//! When none is available each test prints why and passes without checking
//! anything, like the other GPU tests.

use lin_alg::f32::Vec3;
use moleucle_3dview_rs::presentation::Quality;
use moleucle_3dview_rs::schematic::{SchematicStyle, UnitColoring};
use moleucle_3dview_rs::{
    default_color_fn, Atom, AtomMode, AtomStyle, Bond, Camera, Element, Molecule, MoleculeRenderer,
    MoleculeViewer, OffscreenRenderer, OrbitalCamera, PresentationRenderer, RenderFrameState,
    RenderStyle, SchematicRenderer, SketchBackground, SketchRenderer,
};

const SIZE: u32 = 256;
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const RED: [f32; 4] = [0.9, 0.1, 0.1, 1.0];
const BLUE: [f32; 4] = [0.1, 0.2, 0.9, 1.0];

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

fn camera() -> OrbitalCamera {
    let mut camera = OrbitalCamera {
        radius: 1.5,
        near: 0.1,
        far: 10.0,
        ..OrbitalCamera::default()
    };
    camera.set_aspect(1.0);
    camera
}

/// The camera's right, up and towards-the-eye directions in the world.
fn axes(camera: &OrbitalCamera) -> (Vec3, Vec3, Vec3) {
    let rotation = camera.camera_rotation();
    let right = rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0));
    let up = rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0));
    let towards_eye = (camera.position() - camera.center).to_normalized();
    (right, up, towards_eye)
}

/// Pixel (x right, y down) of world point `p`.
fn project(camera: &OrbitalCamera, p: Vec3) -> (u32, u32) {
    let m = camera.view_projection().data;
    let clip = |row: usize| m[row] * p.x + m[4 + row] * p.y + m[8 + row] * p.z + m[12 + row];
    let w = clip(3);
    let x = (clip(0) / w * 0.5 + 0.5) * SIZE as f32;
    let y = (0.5 - clip(1) / w * 0.5) * SIZE as f32;
    (x.round() as u32, y.round() as u32)
}

/// A benzene ring (carbons only, Kekulé bonds) facing the camera, of ring
/// radius 0.139 nm, and its atoms' positions.
fn benzene(camera: &OrbitalCamera) -> Molecule {
    let (right, up, _) = axes(camera);
    let atoms = (0..6)
        .map(|k| {
            let t = k as f32 * std::f32::consts::PI / 3.0;
            Atom::new((right * t.cos() + up * t.sin()) * 0.139, Element::new("C"))
        })
        .collect();
    let bonds = (0..6)
        .map(|k| Bond::new(k, (k + 1) % 6, if k % 2 == 0 { 2 } else { 1 }))
        .collect();
    Molecule::from_atoms_bonds(atoms, bonds)
}

/// Two carbons on the line of sight: atom 0 at the centre (radius 0.15),
/// atom 1 0.4 nm nearer the eye (radius 0.08), wholly in front of it.
fn front_and_back(camera: &OrbitalCamera) -> Molecule {
    let (_, _, towards_eye) = axes(camera);
    Molecule::from_atoms_bonds(
        vec![
            Atom::new(Vec3::new(0.0, 0.0, 0.0), Element::new("C")),
            Atom::new(towards_eye * 0.4, Element::new("C")),
        ],
        Vec::new(),
    )
}

struct Inputs<'a> {
    colors: Option<&'a [[f32; 4]]>,
    radii: Option<&'a [f32]>,
    styles: Option<&'a [AtomStyle]>,
    style: RenderStyle,
    clear: [f32; 4],
}

impl Default for Inputs<'_> {
    fn default() -> Self {
        Self {
            colors: None,
            radii: None,
            styles: None,
            style: RenderStyle::BallStick,
            clear: WHITE,
        }
    }
}

fn frame<'a>(
    mol: &'a Molecule,
    camera: &OrbitalCamera,
    inputs: &Inputs<'a>,
) -> RenderFrameState<'a> {
    let rotation = camera.camera_rotation();
    let frame = RenderFrameState::new(
        Some(mol),
        camera.view_projection().data,
        Some(camera.position()),
        camera.fov_y(),
        rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
        default_color_fn,
        None,
        inputs.style,
        16,
        false,
        1.0,
    )
    // One revision for every frame: switching the styles on and off must
    // be seen by the renderers' caches on its own.
    .with_geometry_revision(1)
    .with_atom_attrs(inputs.radii, inputs.colors)
    .with_clear_color(inputs.clear);
    match inputs.styles {
        Some(styles) => frame.with_atom_styles(Some(styles)),
        None => frame,
    }
}

fn draw<R: MoleculeRenderer>(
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
    renderer.read_rgba(state).expect("readback")
}

fn px(image: &[u8], (x, y): (u32, u32)) -> [i32; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    [
        image[i] as i32,
        image[i + 1] as i32,
        image[i + 2] as i32,
        image[i + 3] as i32,
    ]
}

/// Largest channel difference between two pixels.
fn diff(a: [i32; 4], b: [i32; 4]) -> i32 {
    (0..4).map(|c| (a[c] - b[c]).abs()).max().unwrap()
}

/// Mean absolute RGB difference over the `(2r+1)²` window about `at`.
fn window_diff(a: &[u8], b: &[u8], at: (u32, u32), r: u32) -> f32 {
    let mut sum = 0.0;
    let mut n = 0.0;
    for y in at.1 - r..=at.1 + r {
        for x in at.0 - r..=at.0 + r {
            let (p, q) = (px(a, (x, y)), px(b, (x, y)));
            sum += (0..3).map(|c| (p[c] - q[c]).abs() as f32).sum::<f32>() / 3.0;
            n += 1.0;
        }
    }
    sum / n
}

// ---------------------------------------------------------------------------
// The four renderers, each made the way the tests need it.
// ---------------------------------------------------------------------------

fn offscreen(style: RenderStyle) -> OffscreenRenderer {
    let mut r = OffscreenRenderer::new();
    r.set_render_style(style);
    r
}

fn presentation() -> PresentationRenderer {
    let mut r = PresentationRenderer::new();
    r.set_use_look_background(false);
    r.set_quality(Quality::Full);
    r
}

fn schematic() -> SchematicRenderer {
    SchematicRenderer::with_style(SchematicStyle {
        unit_coloring: UnitColoring::AtomColors,
        ..SchematicStyle::default()
    })
}

fn sketch(style: RenderStyle) -> SketchRenderer {
    let mut r = SketchRenderer::new();
    r.set_background(SketchBackground::White);
    MoleculeRenderer::set_render_style(&mut r, style);
    r
}

/// (a) for one renderer: a fresh renderer drawing a frame without styles,
/// and another drawing the same frame right after one with styles, produce
/// the same bytes.
fn none_is_unchanged<R: MoleculeRenderer>(
    state: &egui_wgpu::RenderState,
    make: impl Fn() -> R,
    mol: &Molecule,
    camera: &OrbitalCamera,
    style: RenderStyle,
) {
    let colors = vec![RED; mol.atoms.len()];
    let styles = vec![AtomStyle::new(AtomMode::Wireframe, 0.5); mol.atoms.len()];
    let plain = Inputs {
        colors: Some(&colors),
        style,
        ..Inputs::default()
    };
    let styled = Inputs {
        styles: Some(&styles),
        ..plain
    };
    let before = draw(state, &mut make(), &frame(mol, camera, &plain));

    let mut renderer = make();
    let with = draw(state, &mut renderer, &frame(mol, camera, &styled));
    assert_ne!(before, with, "the styles change the picture");
    let after = draw(state, &mut renderer, &frame(mol, camera, &plain));
    assert!(before == after, "None draws what was drawn before");
}

#[test]
fn without_styles_every_renderer_draws_as_before() {
    let Some(state) = render_state() else { return };
    let camera = camera();
    let mol = benzene(&camera);
    for style in [
        RenderStyle::BallStick,
        RenderStyle::Circles,
        RenderStyle::Wireframe,
    ] {
        none_is_unchanged(&state, || offscreen(style), &mol, &camera, style);
        none_is_unchanged(&state, || sketch(style), &mol, &camera, style);
    }
    none_is_unchanged(&state, presentation, &mol, &camera, RenderStyle::BallStick);
    let chain = chain_and_ring();
    let chain_camera = schematic_camera(&chain);
    none_is_unchanged(
        &state,
        schematic,
        &chain,
        &chain_camera,
        RenderStyle::BallStick,
    );
}

/// In the standard renderer a list saying "ball and stick, opaque" for every
/// atom draws what the global ball-and-stick style draws.
#[test]
fn offscreen_uniform_styles_match_the_global_style() {
    let Some(state) = render_state() else { return };
    let camera = camera();
    let mol = benzene(&camera);
    let colors = vec![RED; 6];
    let styles = vec![AtomStyle::opaque(AtomMode::BallStick); 6];
    let plain = Inputs {
        colors: Some(&colors),
        ..Inputs::default()
    };
    let styled = Inputs {
        styles: Some(&styles),
        ..plain
    };
    let a = draw(
        &state,
        &mut offscreen(RenderStyle::BallStick),
        &frame(&mol, &camera, &plain),
    );
    let b = draw(
        &state,
        &mut offscreen(RenderStyle::BallStick),
        &frame(&mol, &camera, &styled),
    );
    let differing = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(p, q)| (0..4).any(|c| (p[c] as i32 - q[c] as i32).abs() > 2))
        .count();
    assert!(differing < 20, "{differing} pixels differ");
}

// ---------------------------------------------------------------------------
// (b) Mixed modes
// ---------------------------------------------------------------------------

/// Benzene with atoms 0, 2, 4 as `Spheres` (red) and 1, 3, 5 as `Wireframe`
/// (blue), all at radius 0.08. Returns, for `renderer`, the pixels 0.06 nm
/// radially outside a wireframe atom and outside a spheres atom, in the mixed
/// picture and in one where every atom is `Spheres`.
fn mixed_probe<R: MoleculeRenderer>(
    state: &egui_wgpu::RenderState,
    make: impl Fn() -> R,
) -> ([i32; 4], [i32; 4], [i32; 4], [i32; 4]) {
    let camera = camera();
    let mol = benzene(&camera);
    let colors: Vec<[f32; 4]> = (0..6)
        .map(|k| if k % 2 == 0 { RED } else { BLUE })
        .collect();
    let radii = vec![0.08; 6];
    let mixed: Vec<AtomStyle> = (0..6)
        .map(|k| {
            AtomStyle::opaque(if k % 2 == 0 {
                AtomMode::Spheres
            } else {
                AtomMode::Wireframe
            })
        })
        .collect();
    let all_spheres = vec![AtomStyle::opaque(AtomMode::Spheres); 6];
    let inputs = |styles| Inputs {
        colors: Some(&colors),
        radii: Some(&radii),
        styles: Some(styles),
        ..Inputs::default()
    };
    let outside = |k: usize| {
        let p = mol.atoms[k].position;
        project(&camera, p + p.to_normalized() * 0.06)
    };
    let image = draw(state, &mut make(), &frame(&mol, &camera, &inputs(&mixed)));
    let reference = draw(
        state,
        &mut make(),
        &frame(&mol, &camera, &inputs(&all_spheres)),
    );
    (
        px(&image, outside(1)),
        px(&reference, outside(1)),
        px(&image, outside(0)),
        px(&image, (2, 2)),
    )
}

fn assert_mixed(
    name: &str,
    (wire, wire_as_sphere, sphere, background): ([i32; 4], [i32; 4], [i32; 4], [i32; 4]),
) {
    assert!(
        diff(wire, background) <= 12,
        "{name}: a wireframe atom draws no sphere: {wire:?} vs background {background:?}"
    );
    assert!(
        diff(wire_as_sphere, background) > 40,
        "{name}: drawn as a sphere the same pixel is covered: {wire_as_sphere:?}"
    );
    assert!(
        diff(sphere, background) > 40,
        "{name}: a spheres atom is a sphere: {sphere:?}"
    );
}

#[test]
fn offscreen_draws_spheres_only_for_spheres_atoms() {
    let Some(state) = render_state() else { return };
    for style in [
        RenderStyle::BallStick,
        RenderStyle::Circles,
        RenderStyle::Wireframe,
    ] {
        assert_mixed("offscreen", mixed_probe(&state, || offscreen(style)));
    }
}

#[test]
fn presentation_draws_spheres_only_for_spheres_atoms() {
    let Some(state) = render_state() else { return };
    assert_mixed("presentation", mixed_probe(&state, presentation));
}

#[test]
fn sketch_draws_spheres_only_for_spheres_atoms() {
    let Some(state) = render_state() else { return };
    for style in [
        RenderStyle::BallStick,
        RenderStyle::Circles,
        RenderStyle::Wireframe,
    ] {
        assert_mixed("sketch", mixed_probe(&state, || sketch(style)));
    }
}

/// A benzene ring with a hexyl chain, in the xy plane (the schematic's own
/// test molecule).
fn chain_and_ring() -> Molecule {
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

fn schematic_camera(mol: &Molecule) -> OrbitalCamera {
    let mut camera = OrbitalCamera::default();
    camera.set_aspect(1.0);
    camera.center = mol.center();
    camera.radius = 2.5;
    camera.near = 0.5;
    camera.far = 10.0;
    camera
}

/// Pixels differing from the background in the image's columns `x0..x1`.
fn drawn_in(image: &[u8], background: [i32; 4], x0: u32, x1: u32) -> usize {
    (0..SIZE)
        .flat_map(|y| (x0..x1).map(move |x| (x, y)))
        .filter(|&p| diff(px(image, p), background) > 12)
        .count()
}

/// The schematic draws parts, not atoms: a `Wireframe` part is a thin
/// stroke, so where its usual stroke would be is background, and a `Spheres`
/// part is beads, larger than its usual stroke.
#[test]
fn schematic_draws_wireframe_parts_thin_and_spheres_parts_as_beads() {
    let Some(state) = render_state() else { return };
    let mol = chain_and_ring();
    let camera = schematic_camera(&mol);
    let n = mol.atoms.len();
    let colors = vec![RED; n];
    let plain = vec![AtomStyle::opaque(AtomMode::BallStick); n];
    let mixed: Vec<AtomStyle> = (0..n)
        .map(|i| {
            AtomStyle::opaque(if i < 6 {
                AtomMode::Spheres
            } else {
                AtomMode::Wireframe
            })
        })
        .collect();
    let inputs = |styles| Inputs {
        colors: Some(&colors),
        styles: Some(styles),
        ..Inputs::default()
    };
    let base = draw(
        &state,
        &mut schematic(),
        &frame(&mol, &camera, &inputs(&plain)),
    );
    let image = draw(
        &state,
        &mut schematic(),
        &frame(&mol, &camera, &inputs(&mixed)),
    );
    let background = px(&base, (2, 2));
    // The ring is left of the first chain atom, the chain right of it.
    let split = project(&camera, mol.atoms[6].position).0;
    let (ring_base, ring) = (
        drawn_in(&base, background, 0, split),
        drawn_in(&image, background, 0, split),
    );
    let (chain_base, chain) = (
        drawn_in(&base, background, split, SIZE),
        drawn_in(&image, background, split, SIZE),
    );
    assert!(chain_base > 200, "the chain is drawn: {chain_base}");
    assert!(
        (chain as f32) < 0.6 * chain_base as f32,
        "a wireframe chain is thin: {chain} vs {chain_base}"
    );
    assert!(chain > 0, "but still drawn");
    assert!(
        ring > ring_base,
        "beads cover more than the ring stroke: {ring} vs {ring_base}"
    );
}

// ---------------------------------------------------------------------------
// (c) Translucency
// ---------------------------------------------------------------------------

/// Draw the front-and-back pair with the front atom (blue) at `opacity` over
/// the opaque back atom (red), both `Spheres`.
fn pair<R: MoleculeRenderer>(
    state: &egui_wgpu::RenderState,
    renderer: &mut R,
    opacity: f32,
    clear: [f32; 4],
) -> Vec<u8> {
    let camera = camera();
    let mol = front_and_back(&camera);
    let colors = [RED, BLUE];
    let radii = [0.15, 0.08];
    let styles = [
        AtomStyle::opaque(AtomMode::Spheres),
        AtomStyle::new(AtomMode::Spheres, opacity),
    ];
    let inputs = Inputs {
        colors: Some(&colors),
        radii: Some(&radii),
        styles: Some(&styles),
        clear,
        ..Inputs::default()
    };
    draw(state, renderer, &frame(&mol, &camera, &inputs))
}

/// The translucent front atom's picture lies between the opaque front atom's
/// and the back atom's alone, in the middle of the front atom.
fn assert_shows_through<R: MoleculeRenderer>(
    name: &str,
    state: &egui_wgpu::RenderState,
    make: impl Fn() -> R,
) {
    let centre = (SIZE / 2, SIZE / 2);
    let front = pair(state, &mut make(), 1.0, WHITE);
    let back = pair(state, &mut make(), 0.0, WHITE);
    let half = pair(state, &mut make(), 0.5, WHITE);
    let (to_front, to_back) = (
        window_diff(&half, &front, centre, 4),
        window_diff(&half, &back, centre, 4),
    );
    let apart = window_diff(&front, &back, centre, 4);
    assert!(apart > 40.0, "{name}: front and back differ: {apart}");
    assert!(
        to_front > 0.2 * apart && to_back > 0.2 * apart,
        "{name}: half way between front ({to_front}) and back ({to_back}) of {apart}"
    );
}

#[test]
fn offscreen_translucent_atoms_show_what_is_behind() {
    let Some(state) = render_state() else { return };
    assert_shows_through("offscreen", &state, || offscreen(RenderStyle::BallStick));

    // Blended exactly: the 8-bit target holds 0.5 front + 0.5 back.
    let centre = (SIZE / 2, SIZE / 2);
    let front = px(
        &pair(&state, &mut offscreen(RenderStyle::BallStick), 1.0, WHITE),
        centre,
    );
    let back = px(
        &pair(&state, &mut offscreen(RenderStyle::BallStick), 0.0, WHITE),
        centre,
    );
    let half = px(
        &pair(&state, &mut offscreen(RenderStyle::BallStick), 0.5, WHITE),
        centre,
    );
    for c in 0..3 {
        let expected = (front[c] + back[c]) / 2;
        assert!(
            (half[c] - expected).abs() <= 3,
            "channel {c}: {half:?} vs ({front:?} + {back:?}) / 2"
        );
    }

    // On a transparent background (an export) a translucent atom alone is
    // half covering, premultiplied.
    let camera = camera();
    let lone = Molecule::from_atoms_bonds(
        vec![Atom::new(Vec3::new(0.0, 0.0, 0.0), Element::new("C"))],
        Vec::new(),
    );
    let colors = [BLUE];
    let radii = [0.1];
    let styles = [AtomStyle::new(AtomMode::Spheres, 0.5)];
    let image = draw(
        &state,
        &mut offscreen(RenderStyle::BallStick),
        &frame(
            &lone,
            &camera,
            &Inputs {
                colors: Some(&colors),
                radii: Some(&radii),
                styles: Some(&styles),
                clear: [0.0; 4],
                ..Inputs::default()
            },
        ),
    );
    let p = px(&image, centre);
    assert!((p[3] - 128).abs() <= 2, "half coverage: {p:?}");
    assert!(p[2] <= p[3] && p[2] > p[0], "premultiplied blue: {p:?}");
    assert_eq!(
        px(&image, (2, 2)),
        [0, 0, 0, 0],
        "the background stays clear"
    );
}

#[test]
fn presentation_translucent_atoms_show_what_is_behind() {
    let Some(state) = render_state() else { return };
    assert_shows_through("presentation", &state, presentation);
}

#[test]
fn sketch_translucent_atoms_show_what_is_behind() {
    let Some(state) = render_state() else { return };
    assert_shows_through("sketch", &state, || sketch(RenderStyle::BallStick));
}

/// Two hexyl chains along the camera's right, the front one (blue, at
/// `opacity`) 0.4 nm nearer the eye and a little lower, over the opaque back
/// one (red).
#[test]
fn schematic_translucent_parts_show_what_is_behind() {
    let Some(state) = render_state() else { return };
    let camera = schematic_camera(&chain_and_ring());
    let camera = OrbitalCamera {
        center: Vec3::new(0.0, 0.0, 0.0),
        ..camera
    };
    let (right, up, towards_eye) = axes(&camera);
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for (chain, offset) in [(0, Vec3::new(0.0, 0.0, 0.0)), (1, towards_eye * 0.4)] {
        for i in 0..6 {
            let zig = if i % 2 == 0 { 0.0 } else { 0.085 };
            atoms.push(Atom::new(
                right * (i as f32 * 0.127 - 0.3175) + up * zig + offset,
                Element::new("C"),
            ));
            if i > 0 {
                bonds.push(Bond::new(chain * 6 + i - 1, chain * 6 + i, 1));
            }
        }
    }
    let mol = Molecule::from_atoms_bonds(atoms, bonds);
    let colors: Vec<[f32; 4]> = (0..12).map(|i| if i < 6 { RED } else { BLUE }).collect();
    let draw_at = |opacity: f32| {
        let styles: Vec<AtomStyle> = (0..12)
            .map(|i| AtomStyle::new(AtomMode::BallStick, if i < 6 { 1.0 } else { opacity }))
            .collect();
        draw(
            &state,
            &mut schematic(),
            &frame(
                &mol,
                &camera,
                &Inputs {
                    colors: Some(&colors),
                    styles: Some(&styles),
                    ..Inputs::default()
                },
            ),
        )
    };
    let (front, back, half) = (draw_at(1.0), draw_at(0.0), draw_at(0.5));
    // Where the two chains overlap on screen: the middle of the first bond.
    let at = project(
        &camera,
        (mol.atoms[2].position + mol.atoms[3].position) * 0.5,
    );
    let apart = window_diff(&front, &back, at, 2);
    let (to_front, to_back) = (
        window_diff(&half, &front, at, 2),
        window_diff(&half, &back, at, 2),
    );
    // The palette's unit hues are muted: red and blue parts differ less
    // than raw red and blue.
    assert!(apart > 20.0, "front and back differ: {apart}");
    assert!(
        to_front > 0.2 * apart && to_back > 0.2 * apart,
        "half way between front ({to_front}) and back ({to_back}) of {apart}"
    );
}

// ---------------------------------------------------------------------------
// Picking
// ---------------------------------------------------------------------------

#[test]
fn picking_ignores_invisible_atoms_and_keeps_translucent_ones() {
    use moleucle_3dview_rs::viewer::ViewerEvent;
    let mut viewer = MoleculeViewer::new();
    viewer.set_molecule(Molecule::from_atoms_bonds(
        vec![
            Atom::new(Vec3::new(0.0, 0.0, 0.0), Element::new("C")),
            Atom::new(Vec3::new(0.0, 0.0, 0.5), Element::new("C")),
        ],
        Vec::new(),
    ));
    // Looking down -z: atom 1 (z = 0.5) is in front.
    let pick =
        |viewer: &MoleculeViewer| viewer.pick(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
    assert!(matches!(pick(&viewer), Some(ViewerEvent::AtomClicked(1))));
    viewer.set_atom_styles(Some(vec![
        AtomStyle::opaque(AtomMode::BallStick),
        AtomStyle::new(AtomMode::BallStick, 0.3),
    ]));
    assert!(matches!(pick(&viewer), Some(ViewerEvent::AtomClicked(1))));
    viewer.set_atom_styles(Some(vec![
        AtomStyle::opaque(AtomMode::BallStick),
        AtomStyle::new(AtomMode::BallStick, 0.0),
    ]));
    assert!(matches!(pick(&viewer), Some(ViewerEvent::AtomClicked(0))));
}
