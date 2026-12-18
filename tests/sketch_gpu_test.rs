//! Off-screen checks of the hand-drawn [`SketchRenderer`]: every style and
//! representation renders; stipple dots get denser with darkness; marks stay
//! on the atom when the camera pans or orbits; exports are always
//! transparent with opaque atoms; overlays are drawn; the viewport's image export scales the
//! drawing with the magnification.
//!
//! Needs a wgpu adapter (a software one will do). Without one each test
//! prints why and passes without checking anything.

// `RenderStyle::BallOnly` is withdrawn from the OffscreenRenderer, but the
// SketchRenderer still draws it (space filling), so these tests cover it.
#![allow(deprecated)]

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::camera::Camera;
use moleucle_3dview_rs::{
    default_color_fn, AdditionalRender, Atom, Bond, Element, ImageExportRequest,
    InteractiveMoleculeViewport, Molecule, MoleculeRenderer, OrbitalCamera, RenderFrameState,
    RenderStyle, Scene, SketchBackground, SketchRenderer, SketchStyle,
};

const SIZE: u32 = 256;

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

fn one_atom() -> Molecule {
    Molecule::from_atoms_bonds(vec![Atom::new(Vec3::new_zero(), Element::new("C"))], vec![])
}

fn two_atoms() -> Molecule {
    Molecule::from_atoms_bonds(
        vec![
            Atom::new(Vec3::new(-0.07, 0.0, 0.0), Element::new("C")),
            Atom::new(Vec3::new(0.07, 0.0, 0.0), Element::new("O")),
        ],
        vec![Bond::new(0, 1, 1)],
    )
}

fn camera() -> OrbitalCamera {
    let mut c = OrbitalCamera::default();
    c.set_aspect(1.0);
    c
}

fn frame<'a>(
    molecule: &'a Molecule,
    camera: &OrbitalCamera,
    style: RenderStyle,
    radii: Option<&'a [f32]>,
    clear: [f32; 4],
) -> RenderFrameState<'a> {
    let r = camera.camera_rotation();
    RenderFrameState::new(
        Some(molecule),
        camera.view_projection().data,
        Some(camera.position()),
        camera.fov_y(),
        r.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        r.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        r.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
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

fn render(
    state: &egui_wgpu::RenderState,
    renderer: &mut SketchRenderer,
    f: &RenderFrameState<'_>,
) -> Vec<u8> {
    renderer
        .ensure_resources(state, SIZE, SIZE)
        .expect("resources");
    renderer.render_frame_with_state(state, f).expect("render");
    renderer.read_rgba(state).expect("readback")
}

fn px(image: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    [image[i], image[i + 1], image[i + 2], image[i + 3]]
}

fn luma(image: &[u8], x: u32, y: u32) -> f32 {
    let p = px(image, x, y);
    (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0
}

/// Screen position (pixels) of world point `p`.
fn project(camera: &OrbitalCamera, p: Vec3) -> (f32, f32) {
    let m = camera.view_projection().data;
    let clip = |row: usize| m[row] * p.x + m[4 + row] * p.y + m[8 + row] * p.z + m[12 + row];
    let w = clip(3);
    let (x, y) = (clip(0) / w, clip(1) / w);
    ((x * 0.5 + 0.5) * SIZE as f32, (0.5 - y * 0.5) * SIZE as f32)
}

#[test]
fn every_style_and_representation_draws_something() {
    let Some(state) = render_state() else { return };
    let molecule = two_atoms();
    let cam = {
        let mut c = camera();
        c.radius = 1.0;
        c
    };
    for style in SketchStyle::ALL {
        for rs in [
            RenderStyle::Circles,
            RenderStyle::BallOnly,
            RenderStyle::BallStick,
            RenderStyle::Wireframe,
        ] {
            let mut renderer = SketchRenderer::with_style(style);
            renderer.set_render_style(rs);
            renderer.set_background(SketchBackground::White);
            let image = render(
                &state,
                &mut renderer,
                &frame(&molecule, &cam, rs, None, [1.0; 4]),
            );
            let corner = px(&image, 2, 2);
            assert_eq!(corner, [255, 255, 255, 255], "{style:?}/{rs:?} background");
            let inked = (0..SIZE)
                .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
                .filter(|&(x, y)| luma(&image, x, y) < 120.0)
                .count();
            assert!(inked > 30, "{style:?}/{rs:?}: only {inked} dark pixels");
            assert_eq!(renderer.render_style(), rs);
        }
    }
}

/// Fraction of dark pixels in the middle of a big stippled disc drawn at a
/// forced uniform darkness.
fn stipple_coverage(state: &egui_wgpu::RenderState, tone: f32) -> f32 {
    let molecule = one_atom();
    let radii = [2.0f32];
    let mut renderer = SketchRenderer::with_style(SketchStyle::TechnicalPen);
    renderer.set_background(SketchBackground::White);
    renderer.set_tone_override(Some(tone));
    let image = render(
        state,
        &mut renderer,
        &frame(
            &molecule,
            &camera(),
            RenderStyle::BallOnly,
            Some(&radii),
            [1.0; 4],
        ),
    );
    let (c, r) = (SIZE as i32 / 2, 30i32);
    let mut dark = 0;
    let mut total = 0;
    for y in c - r..c + r {
        for x in c - r..c + r {
            if (x - c).pow(2) + (y - c).pow(2) > r * r {
                continue;
            }
            total += 1;
            if luma(&image, x as u32, y as u32) < 128.0 {
                dark += 1;
            }
        }
    }
    dark as f32 / total as f32
}

#[test]
fn stipple_density_follows_darkness() {
    let Some(state) = render_state() else { return };
    let tones = [0.0f32, 0.15, 0.35, 0.55, 0.75, 0.95];
    let cover: Vec<f32> = tones.iter().map(|&t| stipple_coverage(&state, t)).collect();
    eprintln!("stipple coverage by darkness {tones:?}: {cover:?}");
    assert!(cover[0] < 0.01, "white must stay white: {cover:?}");
    assert!(
        cover.windows(2).all(|w| w[1] > w[0]),
        "coverage must grow with darkness: {cover:?}"
    );
    assert!(cover[5] > 0.25 && cover[5] > 6.0 * cover[1], "{cover:?}");
}

/// Mean absolute difference of two `n` x `n` luma patches.
fn patch_diff(a: &[u8], (ax, ay): (i32, i32), b: &[u8], (bx, by): (i32, i32), n: i32) -> f32 {
    let mut sum = 0.0;
    for dy in -n / 2..n / 2 {
        for dx in -n / 2..n / 2 {
            sum += (luma(a, (ax + dx) as u32, (ay + dy) as u32)
                - luma(b, (bx + dx) as u32, (by + dy) as u32))
            .abs();
        }
    }
    sum / (n * n) as f32
}

fn marks_image(state: &egui_wgpu::RenderState, cam: &OrbitalCamera, style: SketchStyle) -> Vec<u8> {
    let molecule = one_atom();
    let radii = [2.0f32];
    let mut renderer = SketchRenderer::with_style(style);
    renderer.set_background(SketchBackground::White);
    renderer.set_tone_override(Some(0.5));
    // Coarse marks, so a sub-pixel misalignment does not decorrelate them.
    renderer.set_pixel_scale(3.0);
    render(
        state,
        &mut renderer,
        &frame(
            &molecule,
            cam,
            RenderStyle::BallOnly,
            Some(&radii),
            [1.0; 4],
        ),
    )
}

/// Panning moves the atom across the screen; its marks must move with it,
/// not stay where they were on the screen.
#[test]
fn marks_travel_with_the_atom_when_panning() {
    let Some(state) = render_state() else { return };
    for style in [
        SketchStyle::GraphitePencil,
        SketchStyle::TechnicalPen,
        SketchStyle::CrosshatchInk,
    ] {
        let a = camera();
        let mut b = camera();
        b.center = Vec3::new(0.35, 0.2, 0.0);
        let img_a = marks_image(&state, &a, style);
        let img_b = marks_image(&state, &b, style);
        if let Ok(dir) = std::env::var("SKETCH_TEST_DUMP") {
            for (name, img) in [("a", &img_a), ("b", &img_b)] {
                let f = std::fs::File::create(format!("{dir}/pan_{style:?}_{name}.png")).unwrap();
                let mut e = png::Encoder::new(f, SIZE, SIZE);
                e.set_color(png::ColorType::Rgba);
                e.write_header().unwrap().write_image_data(img).unwrap();
            }
        }
        let (ax, ay) = project(&a, Vec3::new_zero());
        let (bx, by) = project(&b, Vec3::new_zero());
        let pa = (ax.round() as i32, ay.round() as i32);
        let pb = (bx.round() as i32, by.round() as i32);
        assert!((pa.0 - pb.0).abs() > 4, "the pan must move the atom");
        // Perspective turns the sphere a little under a pan, so allow a
        // few pixels of slack around both hypotheses.
        let best = |q: (i32, i32)| {
            (-4..=4)
                .flat_map(|dy| (-4..=4).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| patch_diff(&img_a, pa, &img_b, (q.0 + dx, q.1 + dy), 24))
                .fold(f32::INFINITY, f32::min)
        };
        let on_atom = best(pb);
        let on_screen = best(pa);
        eprintln!(
            "{style:?}: patch diff following the atom {on_atom:.1}, fixed on screen {on_screen:.1}"
        );
        assert!(
            on_atom * 2.5 < on_screen,
            "{style:?}: marks did not follow the atom ({on_atom} vs {on_screen})"
        );
    }
}

/// Orbiting turns the sphere under the camera: the marks at the centre of
/// the disc must slide by about radius x angle, the way a painted ball's
/// surface would, rather than stay put like a screen-space texture.
#[test]
fn marks_turn_with_the_surface_when_orbiting() {
    let Some(state) = render_state() else { return };
    let a = camera();
    let mut b = camera();
    let angle = 0.12;
    b.orbit(angle, 0.0);
    let img_a = marks_image(&state, &a, SketchStyle::TechnicalPen);
    let img_b = marks_image(&state, &b, SketchStyle::TechnicalPen);
    let c = (SIZE as i32 / 2, SIZE as i32 / 2);
    // Radius of the disc in pixels.
    let radius_px = (0..SIZE as i32 / 2)
        .rev()
        .find(|&r| luma(&img_a, (c.0 + r) as u32, c.1 as u32) < 100.0)
        .unwrap_or(0) as f32;
    let (best, best_diff) = (-25..=25)
        .map(|s| (s, patch_diff(&img_a, (c.0 + s, c.1), &img_b, c, 20)))
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .unwrap();
    let still = patch_diff(&img_a, c, &img_b, c, 20);
    eprintln!(
        "orbit {angle} rad: best shift {best} px (expected ~{:.1}), diff {best_diff:.1} vs {still:.1} unshifted",
        radius_px * angle
    );
    assert!(
        best != 0 && best_diff * 2.0 < still,
        "marks did not move with the surface"
    );
    assert!(
        (best.abs() as f32 - radius_px * angle).abs() < 0.35 * radius_px * angle + 2.0,
        "shift {best} px, expected about {}",
        radius_px * angle
    );
}

/// Exports never have a background: the outside is alpha 0 whatever the
/// on-screen background, the atoms are fully opaque (translucent pencil and
/// marker layers sit on the atom's own paper base), and the outline's
/// antialiased edge is valid premultiplied alpha.
fn check_export_alpha(image: &[u8], what: &str) {
    for (x, y) in [(3, 3), (SIZE - 4, 3), (3, SIZE - 4), (SIZE - 4, SIZE - 4)] {
        assert_eq!(
            px(image, x, y),
            [0, 0, 0, 0],
            "{what}: corner ({x},{y}) not transparent"
        );
    }
    let c = SIZE as i32 / 2;
    for y in c - 40..c + 40 {
        for x in c - 40..c + 40 {
            if (x - c).pow(2) + (y - c).pow(2) < 40 * 40 {
                assert_eq!(
                    px(image, x as u32, y as u32)[3],
                    255,
                    "{what}: atom see-through at ({x},{y})"
                );
            }
        }
    }
    for p in image.as_chunks::<4>().0 {
        assert!(
            p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3],
            "{what}: not premultiplied: {p:?}"
        );
    }
    let edge = (SIZE / 2..SIZE).map(|x| px(image, x, SIZE / 2)[3]);
    assert!(
        edge.clone().any(|a| a > 0 && a < 255),
        "{what}: no soft edge"
    );
}

#[test]
fn exports_are_always_transparent() {
    let Some(state) = render_state() else { return };
    let molecule = one_atom();
    let radii = [2.0f32];
    for style in SketchStyle::ALL {
        for background in SketchBackground::ALL {
            // A frame asking for a transparent clear colour, as exporters do.
            let mut renderer = SketchRenderer::with_style(style);
            renderer.set_background(background);
            let f = frame(
                &molecule,
                &camera(),
                RenderStyle::BallOnly,
                Some(&radii),
                [0.0; 4],
            );
            let image = render(&state, &mut renderer, &f);
            check_export_alpha(&image, &format!("{style:?}/{background:?} clear alpha 0"));

            // A frame drawn inside render_image (LOD locked) even with an
            // opaque clear colour.
            renderer.set_lod_locked(true);
            let f = frame(
                &molecule,
                &camera(),
                RenderStyle::BallOnly,
                Some(&radii),
                [0.2, 0.3, 0.4, 1.0],
            );
            let image = render(&state, &mut renderer, &f);
            check_export_alpha(&image, &format!("{style:?}/{background:?} locked"));
            renderer.set_lod_locked(false);

            // On screen the background is still drawn.
            let f = frame(
                &molecule,
                &camera(),
                RenderStyle::BallOnly,
                Some(&radii),
                [1.0; 4],
            );
            let image = render(&state, &mut renderer, &f);
            assert_eq!(
                px(&image, 3, 3)[3],
                255,
                "{style:?}/{background:?}: screen background"
            );
        }
    }
}

struct RedBall;

impl AdditionalRender for RedBall {
    fn update_scene(&self, scene: &mut Scene, frame: &RenderFrameState<'_>) {
        self.add_sphere(
            scene,
            frame,
            Vec3::new(0.0, 0.0, -2.5),
            0.5,
            (1.0, 0.0, 0.0, 1.0),
        );
    }
}

#[test]
fn overlays_are_drawn_over_the_sketch() {
    let Some(state) = render_state() else { return };
    let molecule = one_atom();
    let radii = [2.0f32];
    for rs in [RenderStyle::Circles, RenderStyle::BallOnly] {
        let mut renderer = SketchRenderer::new();
        renderer.add_additional_render(Box::new(RedBall));
        let image = render(
            &state,
            &mut renderer,
            &frame(&molecule, &camera(), rs, Some(&radii), [1.0; 4]),
        );
        let p = px(&image, SIZE / 2, SIZE / 2);
        assert!(
            p[0] > 150 && p[1] < 80 && p[2] < 80,
            "{rs:?}: centre is {p:?}"
        );
    }
}

/// A red rod through the centre, added the way the built-in overlays add
/// theirs (`AdditionalRender::add_cylinder`, i.e. `Scene::cylinder_impostors`).
struct RedRod;

impl AdditionalRender for RedRod {
    fn update_scene(&self, scene: &mut Scene, _frame: &RenderFrameState<'_>) {
        self.add_cylinder(
            scene,
            Vec3::new(-1.5, 0.0, -2.5),
            Vec3::new(1.5, 0.0, -2.5),
            0.3,
            (1.0, 0.0, 0.0, 1.0),
        );
    }
}

#[test]
fn overlay_cylinders_are_drawn_over_the_sketch() {
    let Some(state) = render_state() else { return };
    let molecule = one_atom();
    let radii = [2.0f32];
    let mut renderer = SketchRenderer::new();
    renderer.add_additional_render(Box::new(RedRod));
    let image = render(
        &state,
        &mut renderer,
        &frame(
            &molecule,
            &camera(),
            RenderStyle::Circles,
            Some(&radii),
            [1.0; 4],
        ),
    );
    let p = px(&image, SIZE / 2, SIZE / 2);
    assert!(p[0] > 150 && p[1] < 80 && p[2] < 80, "centre is {p:?}");
}

/// Straight-alpha RGBA composited over white, summed over the channels.
fn over_white(p: &[u8]) -> f32 {
    let a = p[3] as f32 / 255.0;
    (0..3).map(|c| p[c] as f32 * a + 255.0 * (1.0 - a)).sum()
}

/// `render_image` at 3x the on-screen size must draw the same picture, not
/// a finer one: the renderer takes the magnification from the outline width
/// the viewport scales.
#[test]
fn viewport_export_scales_the_marks() {
    let Some(state) = render_state() else { return };
    let mut viewport = InteractiveMoleculeViewport::with_renderer(SketchRenderer::with_style(
        SketchStyle::CrosshatchInk,
    ));
    // Spread out, so the default framing leaves empty corners.
    viewport.set_molecule(Molecule::from_atoms_bonds(
        vec![
            Atom::new(Vec3::new(-0.5, 0.0, 0.0), Element::new("C")),
            Atom::new(Vec3::new(0.5, 0.1, 0.0), Element::new("O")),
        ],
        vec![],
    ));
    viewport.focus_on_molecule_center();
    viewport.set_render_style(RenderStyle::BallOnly);
    viewport
        .renderer_mut()
        .ensure_resources(&state, 128, 96)
        .unwrap();
    let export = |vp: &mut InteractiveMoleculeViewport<SketchRenderer>, w: u32, h: u32| {
        vp.render_image(
            &state,
            &ImageExportRequest {
                width: w,
                height: h,
                clear_color: [1.0, 1.0, 1.0, 1.0],
                supersample: 1,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let small = export(&mut viewport, 128, 96);
    let big = export(&mut viewport, 384, 288);
    // The request asked for white, but exports carry no background.
    assert_eq!(&small.rgba[..4], &[0, 0, 0, 0]);
    assert_eq!(&big.rgba[..4], &[0, 0, 0, 0]);
    // The scale is restored afterwards.
    assert!((viewport.renderer().pixel_scale() - 1.0).abs() < 1e-6);
    // Box-filter the big one down and compare: same drawing within noise.
    let mut diff = 0.0;
    for y in 0..96u32 {
        for x in 0..128u32 {
            let mut acc = 0.0;
            for dy in 0..3 {
                for dx in 0..3 {
                    let i = (((y * 3 + dy) * 384 + x * 3 + dx) * 4) as usize;
                    acc += over_white(&big.rgba[i..i + 4]);
                }
            }
            let i = ((y * 128 + x) * 4) as usize;
            let s = over_white(&small.rgba[i..i + 4]);
            diff += (acc / 9.0 - s).abs() / 3.0;
        }
    }
    let mean = diff / (128.0 * 96.0);
    eprintln!("mean |1x - downsampled 3x| = {mean:.2}");
    assert!(mean < 12.0, "3x export is not the same drawing ({mean})");
}

/// While the camera moves the renderer drafts and asks for one more repaint;
/// the next still frame is full quality and stops asking.
#[test]
fn drafts_while_moving_and_refines_when_still() {
    let Some(state) = render_state() else { return };
    let molecule = two_atoms();
    let mut renderer = SketchRenderer::new();
    let mut cam = camera();
    cam.radius = 1.0;
    let step = |renderer: &mut SketchRenderer, cam: &OrbitalCamera| {
        let low = renderer.is_low_mode();
        let r = cam.camera_rotation();
        let f = RenderFrameState::new(
            Some(&molecule),
            cam.view_projection().data,
            Some(cam.position()),
            cam.fov_y(),
            r.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
            r.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
            r.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
            default_color_fn,
            None,
            RenderStyle::BallOnly,
            16,
            low,
            1.0,
        )
        .with_geometry_revision(1);
        renderer.ensure_resources(&state, 64, 64).unwrap();
        renderer.render_frame_with_state(&state, &f).unwrap();
    };
    step(&mut renderer, &cam);
    assert!(!renderer.wants_refinement());
    cam.orbit(0.1, 0.0);
    step(&mut renderer, &cam);
    cam.orbit(0.1, 0.0);
    step(&mut renderer, &cam);
    assert!(renderer.last_frame().draft && renderer.wants_refinement());
    step(&mut renderer, &cam);
    assert!(!renderer.last_frame().draft && !renderer.wants_refinement());
}
