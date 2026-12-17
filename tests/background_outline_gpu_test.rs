//! A host's own background and outline over any look, renderer by renderer:
//!
//! - background: an explicit colour shows on screen in every look (the
//!   presentation renderer with `set_use_look_background(false)`, the
//!   schematic with no palette background, the sketch with
//!   `SketchBackground::FrameClearColor`, each from the frame's opaque clear
//!   colour), the presentation depth cue fades towards it and a backdrop
//!   shadow darkens it, the schematic's halos cut to it; exports stay
//!   transparent;
//! - outline: switched on (`Look::outline_when_on`, glass included) or off it
//!   changes the picture, and the look's default comes back exactly.
//!
//! Needs a wgpu adapter (a software one will do). Without one each test
//! prints why and passes without checking anything.

#![allow(deprecated)]

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::presentation::Quality;
use moleucle_3dview_rs::schematic::SchematicStyle;
use moleucle_3dview_rs::{
    default_color_fn, Atom, Bond, Camera, Element, Look, Material, Molecule, MoleculeRenderer,
    OrbitalCamera, Outline, PresentationRenderer, PresentationStyle, RenderFrameState, RenderStyle,
    SchematicRenderer, SketchBackground, SketchRenderer, SketchStyle,
};

const SIZE: u32 = 192;
/// A deep navy, far from every look's own background (straight sRGB).
const NAVY: [u8; 3] = [0x1E, 0x2A, 0x44];
const WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];

fn clear(rgb: [u8; 3]) -> [f32; 4] {
    [
        rgb[0] as f32 / 255.0,
        rgb[1] as f32 / 255.0,
        rgb[2] as f32 / 255.0,
        1.0,
    ]
}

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
    let mut camera = OrbitalCamera {
        radius: 6.0,
        ..OrbitalCamera::default()
    };
    camera.set_aspect(1.0);
    camera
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

/// Two spheres, one partly in front of the other: an outer outline and a
/// depth step inside the picture.
fn overlapping() -> Molecule {
    atoms(&[Vec3::new(-0.35, 0.1, 0.8), Vec3::new(0.35, -0.1, -0.8)])
}

fn frame<'a>(
    molecule: &'a Molecule,
    camera: &OrbitalCamera,
    style: RenderStyle,
    radii: Option<&'a [f32]>,
    clear: [f32; 4],
) -> RenderFrameState<'a> {
    let rotation = camera.camera_rotation();
    RenderFrameState::new(
        Some(molecule),
        camera.view_projection().data,
        Some(camera.position()),
        camera.fov_y(),
        rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
        default_color_fn,
        None,
        style,
        16,
        false,
        1.0,
    )
    .with_atom_attrs(radii, None)
    .with_geometry_revision(1)
    .with_clear_color(clear)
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

fn pixel(image: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    [image[i], image[i + 1], image[i + 2], image[i + 3]]
}

fn luma(p: [u8; 4]) -> f32 {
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

const CORNERS: [(u32, u32); 4] = [(2, 2), (SIZE - 3, 2), (2, SIZE - 3), (SIZE - 3, SIZE - 3)];

fn assert_corners(image: &[u8], rgb: [u8; 3], what: &str) {
    for (x, y) in CORNERS {
        let p = pixel(image, x, y);
        assert_eq!(p[3], 255, "{what}: opaque corner ({x},{y}) {p:?}");
        for c in 0..3 {
            assert!(
                (p[c] as i32 - rgb[c] as i32).abs() <= 1,
                "{what}: corner ({x},{y}) is {p:?}, not {rgb:?}"
            );
        }
    }
}

fn assert_transparent_corners(image: &[u8], what: &str) {
    for (x, y) in CORNERS {
        assert_eq!(
            pixel(image, x, y)[3],
            0,
            "{what}: corner ({x},{y}) not transparent"
        );
    }
}

/// Pixels whose colour differs by more than `by` in some channel.
fn changed(a: &[u8], b: &[u8], by: i32) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(p, q)| (0..4).any(|c| (p[c] as i32 - q[c] as i32).abs() > by))
        .count()
}

// --- Presentation -------------------------------------------------------------

fn presentation(look: Look, use_look_background: bool) -> PresentationRenderer {
    let mut renderer = PresentationRenderer::with_look(look);
    renderer.set_style(PresentationStyle::Spheres);
    renderer.set_quality(Quality::Full);
    renderer.set_use_look_background(use_look_background);
    renderer
}

fn draw_presentation(
    state: &egui_wgpu::RenderState,
    renderer: &mut PresentationRenderer,
    molecule: &Molecule,
    clear: [f32; 4],
) -> Vec<u8> {
    let radii = vec![0.5; molecule.atoms.len()];
    let f = frame(
        molecule,
        &camera(),
        RenderStyle::BallOnly,
        Some(&radii),
        clear,
    );
    draw(state, renderer, &f)
}

#[test]
fn every_look_shows_a_chosen_background_and_exports_without_one() {
    let Some(state) = render_state() else { return };
    let molecule = overlapping();
    for look in Look::presets() {
        let mut own = presentation(look, true);
        assert!(own.uses_look_background());
        let image = draw_presentation(&state, &mut own, &molecule, clear(NAVY));
        let to_u8 = |v: f32| (v * 255.0).round() as u8;
        let [r, g, b, _] = look.background;
        assert_corners(&image, [to_u8(r), to_u8(g), to_u8(b)], look.name);

        for rgb in [NAVY, WHITE] {
            let mut chosen = presentation(look, false);
            assert!(!chosen.uses_look_background());
            let image = draw_presentation(&state, &mut chosen, &molecule, clear(rgb));
            assert_corners(&image, rgb, &format!("{} on {rgb:?}", look.name));
            // Lines on or off, the background stays.
            chosen.set_outline(Some(look.outline_when_on()));
            let image = draw_presentation(&state, &mut chosen, &molecule, clear(rgb));
            assert_corners(&image, rgb, &format!("{} lined on {rgb:?}", look.name));
            // An export of the same renderer has no background at all.
            let image = draw_presentation(&state, &mut chosen, &molecule, [0.0; 4]);
            assert_transparent_corners(&image, look.name);
        }
    }
}

#[test]
fn the_depth_cue_fades_towards_the_chosen_background() {
    let Some(state) = render_state() else { return };
    // Stage fades the far sphere towards black; on a white background of the
    // host's choosing the same cue must lighten it instead.
    let molecule = atoms(&[Vec3::new(-0.9, 0.0, -2.0), Vec3::new(0.9, 0.0, 2.0)]);
    let mut look = Look::stage();
    look.ao.strength = 0.0;
    look.silhouette.width_px = 0.0;
    let near = project(Vec3::new(-0.9, 0.0, -2.5));
    let far = project(Vec3::new(0.9, 0.0, 1.5));
    let ratio = |image: &[u8]| {
        luma(pixel(image, far.0, far.1)) / luma(pixel(image, near.0, near.1)).max(1.0)
    };
    let mut cue_off = look;
    cue_off.depth_cue.strength = 0.0;
    let plain = draw_presentation(
        &state,
        &mut presentation(cue_off, false),
        &molecule,
        clear(WHITE),
    );
    let own = draw_presentation(
        &state,
        &mut presentation(look, true),
        &molecule,
        clear(WHITE),
    );
    let white = draw_presentation(
        &state,
        &mut presentation(look, false),
        &molecule,
        clear(WHITE),
    );
    assert!(
        ratio(&own) < ratio(&plain) - 0.1,
        "on its black the far sphere darkens ({} vs {})",
        ratio(&own),
        ratio(&plain)
    );
    assert!(
        ratio(&white) > ratio(&plain) + 0.1,
        "on white it lightens ({} vs {})",
        ratio(&white),
        ratio(&plain)
    );
}

#[test]
fn the_backdrop_shadow_falls_on_the_chosen_background() {
    let Some(state) = render_state() else { return };
    let molecule = atoms(&[Vec3::new(0.0, 0.0, 0.0)]);
    for rgb in [WHITE, NAVY] {
        let mut with = Look::porcelain();
        with.silhouette.width_px = 0.0;
        let mut without = with;
        without.backdrop_shadow.strength = 0.0;
        let shadowed = draw_presentation(
            &state,
            &mut presentation(with, false),
            &molecule,
            clear(rgb),
        );
        let plain = draw_presentation(
            &state,
            &mut presentation(without, false),
            &molecule,
            clear(rgb),
        );
        // Among the pixels that are background without the shadow, the
        // darkest one with it: darkened, not replaced.
        let (darkest, ratio) = plain
            .as_chunks::<4>()
            .0
            .iter()
            .zip(shadowed.as_chunks::<4>().0)
            .filter(|(p, _)| (0..3).all(|c| (p[c] as i32 - rgb[c] as i32).abs() <= 1))
            .map(|(p, s)| (*s, luma(*s) / luma(*p)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("background pixels");
        assert!(
            ratio < 0.98,
            "{rgb:?}: the shadow darkens the chosen background ({ratio})"
        );
        assert_eq!(darkest[3], 255);
        if rgb == NAVY {
            assert!(
                darkest[2] > darkest[0] && darkest[2] > darkest[1],
                "{darkest:?} is still navy"
            );
        }
    }
}

#[test]
fn outlines_switch_on_and_off_in_every_look() {
    let Some(state) = render_state() else { return };
    let molecule = overlapping();
    for look in Look::presets() {
        let background = clear(WHITE);
        let mut renderer = presentation(look, false);
        let default = draw_presentation(&state, &mut renderer, &molecule, background);

        renderer.set_outline(None);
        assert_eq!(renderer.outline(), None);
        let off = draw_presentation(&state, &mut renderer, &molecule, background);

        let on_line = look.outline_when_on();
        renderer.set_outline(Some(on_line));
        assert_eq!(renderer.outline(), Some(on_line));
        let on = draw_presentation(&state, &mut renderer, &molecule, background);

        let lines = changed(&on, &off, 40);
        assert!(
            lines > 150,
            "{}: switched on, lines appear ({lines} pixels)",
            look.name
        );
        if look.silhouette.width_px > 0.0 {
            assert_eq!(on, default, "{}: on is the look's own line", look.name);
            assert!(
                changed(&default, &off, 40) > 150,
                "{}: off removes it",
                look.name
            );
        } else {
            assert_eq!(off, default, "{}: off is the look's default", look.name);
        }

        // Back to the look's own line: exactly the default picture again.
        renderer.set_outline(MoleculeRenderer::outline(&presentation(look, false)));
        let again = draw_presentation(&state, &mut renderer, &molecule, background);
        assert_eq!(again, default, "{}: the default comes back", look.name);
    }
}

#[test]
fn forced_lines_on_glass_are_ink_over_the_beads() {
    let Some(state) = render_state() else { return };
    let molecule = overlapping();
    let look = Look::frosted_glass();
    assert_eq!(look.material, Material::Glass);
    let mut renderer = presentation(look, false);
    let off = draw_presentation(&state, &mut renderer, &molecule, clear(WHITE));
    renderer.set_outline(Some(Outline {
        width_px: 2.0,
        color: [0.0; 3],
    }));
    let on = draw_presentation(&state, &mut renderer, &molecule, clear(WHITE));
    // Where the near bead overlaps the far one, a black line now crosses it.
    let darker = off
        .as_chunks::<4>()
        .0
        .iter()
        .zip(on.as_chunks::<4>().0)
        .filter(|(o, n)| luma(**o) - luma(**n) > 60.0)
        .count();
    assert!(darker > 150, "dark ink pixels: {darker}");
    // An export is still see-through at the corners and keeps its lines.
    let export = draw_presentation(&state, &mut renderer, &molecule, [0.0; 4]);
    assert_transparent_corners(&export, "glass export");
}

// --- Schematic ----------------------------------------------------------------

/// Two chains crossing at different depths, so the near one's halo cuts the
/// far one.
fn crossing_chains() -> Molecule {
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for (i, x) in [-0.127f32, 0.0, 0.127].into_iter().enumerate() {
        let y = if i == 1 { 0.085 } else { 0.0 };
        atoms.push(Atom::new(Vec3::new(x, y, 0.0), Element::new("C")));
    }
    bonds.push(Bond::new(0, 1, 1));
    bonds.push(Bond::new(1, 2, 1));
    for (i, y) in [-0.127f32, 0.0, 0.127].into_iter().enumerate() {
        let x = if i == 1 { 0.085 } else { 0.0 };
        atoms.push(Atom::new(Vec3::new(x, y + 0.04, 0.6), Element::new("C")));
    }
    bonds.push(Bond::new(3, 4, 1));
    bonds.push(Bond::new(4, 5, 1));
    Molecule::from_atoms_bonds(atoms, bonds)
}

fn schematic_camera() -> OrbitalCamera {
    let mut camera = OrbitalCamera::default();
    camera.set_aspect(1.0);
    camera.center = Vec3::new(0.0, 0.0, 0.3);
    camera.radius = 1.6;
    camera.near = 0.5;
    camera.far = 10.0;
    camera
}

fn count_rgb(image: &[u8], rgb: [u8; 3]) -> usize {
    image
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] == 255 && (0..3).all(|c| (p[c] as i32 - rgb[c] as i32).abs() <= 1))
        .count()
}

#[test]
fn the_schematic_shows_a_chosen_background_and_cuts_its_halos_to_it() {
    let Some(state) = render_state() else { return };
    let molecule = crossing_chains();
    let camera = schematic_camera();
    let palette_background = SchematicStyle::default()
        .palette
        .background
        .map(|c| c.map(|v| (v * 255.0).round() as u8))
        .expect("the light palette has one");

    // Its own background by default...
    let mut renderer = SchematicRenderer::new();
    let own = draw(
        &state,
        &mut renderer,
        &frame(
            &molecule,
            &camera,
            RenderStyle::BallStick,
            None,
            clear(NAVY),
        ),
    );
    assert_corners(&own, palette_background, "palette background");

    // ...the frame's with no palette background, or a colour put in it.
    let mut no_palette_background = SchematicStyle::default();
    no_palette_background.palette.background = None;
    let mut explicit = SchematicStyle::default();
    explicit.palette.background = Some(NAVY.map(|v| v as f32 / 255.0));
    for (what, style, clear_rgb) in [
        ("frame clear colour", no_palette_background, NAVY),
        ("palette set to the colour", explicit, WHITE),
    ] {
        let mut halo_off = style;
        halo_off.halo_px = 0.0;
        let mut renderer = SchematicRenderer::with_style(style);
        let f = frame(
            &molecule,
            &camera,
            RenderStyle::BallStick,
            None,
            clear(clear_rgb),
        );
        let image = draw(&state, &mut renderer, &f);
        assert_corners(&image, NAVY, what);
        assert_eq!(
            count_rgb(&image, palette_background),
            0,
            "{what}: no palette colour left"
        );
        // The halo gaps show the chosen colour: more of it than without halos.
        renderer.set_style(halo_off);
        let without = draw(&state, &mut renderer, &f);
        assert!(
            count_rgb(&image, NAVY) > count_rgb(&without, NAVY),
            "{what}: the halo cuts to the chosen colour"
        );
        // Exports stay transparent.
        renderer.set_style(style);
        let export = renderer
            .export_image(&state, &f, SIZE, SIZE)
            .expect("export");
        assert_transparent_corners(&export.rgba, what);
    }
}

#[test]
fn the_schematic_outline_switches_on_and_off() {
    let Some(state) = render_state() else { return };
    let molecule = crossing_chains();
    let camera = schematic_camera();
    let mut renderer = SchematicRenderer::new();
    let f = frame(
        &molecule,
        &camera,
        RenderStyle::BallStick,
        None,
        clear(WHITE),
    );
    let off = draw(&state, &mut renderer, &f);
    let ink = renderer.style().palette.ink;
    renderer.set_outline(Some(Outline {
        width_px: 1.5,
        color: ink,
    }));
    let on = draw(&state, &mut renderer, &f);
    assert!(changed(&on, &off, 40) > 100, "the outline shows");
    renderer.set_outline(None);
    assert_eq!(draw(&state, &mut renderer, &f), off, "and goes");
}

// --- Sketch -------------------------------------------------------------------

#[test]
fn the_sketch_shows_a_chosen_background_and_hides_its_outline_at_scale() {
    let Some(state) = render_state() else { return };
    let molecule = atoms(&[Vec3::new(0.0, 0.0, 0.0)]);
    let radii = [1.5f32];
    for style in SketchStyle::ALL {
        let mut renderer = SketchRenderer::with_style(style);
        renderer.set_draft_while_moving(false);
        renderer.set_background(SketchBackground::FrameClearColor);
        let f = frame(
            &molecule,
            &camera(),
            RenderStyle::BallOnly,
            Some(&radii),
            clear(NAVY),
        );
        let shown = draw(&state, &mut renderer, &f);
        assert_corners(&shown, NAVY, &format!("{style:?}"));

        // Hidden at three times the scale (as for an export): the scale is
        // kept, the line goes.
        let base = style.base_outline_px();
        renderer.set_outline(Some(Outline {
            width_px: -3.0 * base,
            color: style.outline_color(),
        }));
        assert!(!renderer.outline_enabled());
        assert!((renderer.pixel_scale() - 3.0).abs() < 1e-5);
        renderer.set_outline(Some(Outline {
            width_px: -base,
            color: style.outline_color(),
        }));
        assert!((renderer.pixel_scale() - 1.0).abs() < 1e-5);
        let hidden = draw(&state, &mut renderer, &f);
        assert_corners(&hidden, NAVY, &format!("{style:?} hidden"));
        assert!(
            changed(&shown, &hidden, 40) > 100,
            "{style:?}: the outline goes"
        );

        // Shown again: the same picture as before.
        renderer.set_outline(Some(Outline {
            width_px: base,
            color: style.outline_color(),
        }));
        assert_eq!(
            draw(&state, &mut renderer, &f),
            shown,
            "{style:?}: and comes back"
        );

        // An export has no background.
        renderer.set_lod_locked(true);
        let export = draw(&state, &mut renderer, &f);
        renderer.set_lod_locked(false);
        assert_transparent_corners(&export, &format!("{style:?} export"));
    }
}
