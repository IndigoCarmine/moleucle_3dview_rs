//! Gallery comparing the interactive `OffscreenRenderer` with the
//! `PresentationRenderer` and its looks.
//!
//! ```text
//! cargo run --release --example presentation_gallery
//! cargo run --release --example presentation_gallery -- --export <dir> [--size 900x700]
//! cargo run --release --example presentation_gallery -- --bench
//! ```
//!
//! Views (one camera, drag any view to orbit, Shift/right-drag to pan, wheel
//! to zoom):
//! - "Current vs new": 2×2, [OffscreenRenderer | PresentationRenderer] ×
//!   [white | black] (Paper and Stage looks for the new renderer).
//! - "All looks": every preset side by side.
//! - "Single": one large view of the picked look (or the current renderer).
//!
//! Every PNG export (the button and `--export`) has a transparent
//! background; the on-screen views keep their backgrounds.
//!
//! `--export` renders every molecule × style × look (plus the current
//! renderer) to PNGs without opening a window, and for checking writes
//! `check_white_*` / `check_black_*` sheets: the transparent exports
//! composited over white and over black. `--bench` prints frame times.

use eframe::egui;
use egui_wgpu::wgpu;
use lin_alg::f32::{Quaternion, Vec2, Vec3};
use moleucle_3dview_rs::presentation::Quality;
use moleucle_3dview_rs::{
    default_color_fn, Bond, Camera, Look, Molecule, MoleculeRenderer, OffscreenRenderer,
    OrbitalCamera, PresentationRenderer, PresentationStyle, RenderFrameState, RenderStyle,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Samples
// ---------------------------------------------------------------------------

struct Sample {
    name: &'static str,
    molecule: Molecule,
    /// Unit index per atom.
    units: Vec<usize>,
    /// Hide hydrogens by default (the reference look of the rosette).
    hide_h: bool,
    /// Default colouring: unit colours or element colours.
    unit_colors: bool,
    rotation: Quaternion,
}

fn data_dir() -> PathBuf {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("data");
    if here.exists() {
        return here;
    }
    PathBuf::from("examples/data")
}

fn load(name: &str) -> Option<Molecule> {
    Molecule::load(&data_dir().join(name)).ok()
}

/// Copies of `base` placed by `place(k, position) -> position`, `unit = k`.
fn replicate(
    base: &Molecule,
    copies: usize,
    place: impl Fn(usize, Vec3) -> Vec3,
) -> (Molecule, Vec<usize>) {
    let n = base.atoms.len();
    let mut atoms = Vec::with_capacity(n * copies);
    let mut bonds = Vec::with_capacity(base.bonds.len() * copies);
    let mut units = Vec::with_capacity(n * copies);
    for k in 0..copies {
        for atom in &base.atoms {
            let mut a = *atom;
            a.position = place(k, atom.position);
            atoms.push(a);
            units.push(k);
        }
        for bond in &base.bonds {
            let (a, b) = bond.endpoints();
            bonds.push(Bond::new(a + k * n, b + k * n, bond.order));
        }
    }
    (Molecule::from_atoms_bonds(atoms, bonds), units)
}

/// Helical BTA stack: copy k rotated k·60° about the ring normal (z) and
/// raised k·3.5 Å.
fn bta_stack(base: &Molecule, copies: usize, offset: Vec3) -> (Molecule, Vec<usize>) {
    replicate(base, copies, |k, p| {
        let ang = (k as f32) * 60f32.to_radians();
        let (s, c) = ang.sin_cos();
        Vec3::new(p.x * c - p.y * s, p.x * s + p.y * c, p.z + k as f32 * 0.35) + offset
    })
}

/// Units = connected components after removing `core` atoms; core atoms are
/// unit 0.
fn core_and_arms(molecule: &Molecule, core: &[usize]) -> Vec<usize> {
    let n = molecule.atoms.len();
    let mut adjacency = vec![Vec::new(); n];
    for bond in &molecule.bonds {
        let (a, b) = bond.endpoints();
        if a < n && b < n {
            adjacency[a].push(b);
            adjacency[b].push(a);
        }
    }
    let mut unit = vec![usize::MAX; n];
    for &c in core {
        unit[c] = 0;
    }
    let mut next = 1;
    for start in 0..n {
        if unit[start] != usize::MAX {
            continue;
        }
        let mut stack = vec![start];
        unit[start] = next;
        while let Some(i) = stack.pop() {
            for &j in &adjacency[i] {
                if unit[j] == usize::MAX {
                    unit[j] = next;
                    stack.push(j);
                }
            }
        }
        next += 1;
    }
    unit
}

fn tilt(x_deg: f32, y_deg: f32) -> Quaternion {
    let qx = Quaternion::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), x_deg.to_radians());
    let qy = Quaternion::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), y_deg.to_radians());
    (qy * qx).to_normalized()
}

fn load_samples() -> Vec<Sample> {
    let mut samples = Vec::new();
    let fallback = || {
        Molecule::load(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/Benzene.mol2"
        )))
        .ok()
    };

    if let Some(m) = load("rosette.mol2") {
        // Core = the central benzene: the six ring atoms nearest the origin.
        let mut by_distance: Vec<usize> = (0..m.atoms.len())
            .filter(|&i| m.atoms[i].element.eq_ignore_ascii_case("C"))
            .collect();
        by_distance.sort_by(|&a, &b| {
            m.atoms[a]
                .position
                .magnitude()
                .total_cmp(&m.atoms[b].position.magnitude())
        });
        let core: Vec<usize> = by_distance.into_iter().take(6).collect();
        let units = core_and_arms(&m, &core);
        samples.push(Sample {
            name: "rosette",
            molecule: m,
            units,
            hide_h: true,
            unit_colors: false,
            rotation: Quaternion::new_identity(),
        });
    }
    if let Some(m) = load("caffeine.mol2").or_else(fallback) {
        let units = vec![0; m.atoms.len()];
        samples.push(Sample {
            name: "caffeine",
            molecule: m,
            units,
            hide_h: false,
            unit_colors: false,
            rotation: tilt(-25.0, 15.0),
        });
    }
    if let Some(base) = load("bta_monomer.mol2") {
        let (m, units) = bta_stack(&base, 8, Vec3::new(0.0, 0.0, 0.0));
        samples.push(Sample {
            name: "bta_stack",
            molecule: m,
            units,
            hide_h: false,
            unit_colors: true,
            rotation: tilt(-70.0, 20.0),
        });
    }
    if let Some(m) = load("tpp.mol2") {
        let units = std::fs::read_to_string(data_dir().join("tpp.units"))
            .ok()
            .map(|text| {
                text.lines()
                    .filter_map(|l| l.trim().parse::<usize>().ok())
                    .collect::<Vec<_>>()
            })
            .filter(|u| u.len() == m.atoms.len())
            .unwrap_or_else(|| vec![0; m.atoms.len()]);
        samples.push(Sample {
            name: "tpp",
            molecule: m,
            units,
            hide_h: false,
            unit_colors: true,
            rotation: tilt(-35.0, 10.0),
        });
    }
    if let Some(base) = load("bta_monomer.mol2") {
        // 11 × 11 columns of 8: ~58k atoms.
        let mut atoms = Vec::new();
        let mut bonds = Vec::new();
        let mut units = Vec::new();
        let spacing = 2.3;
        for gx in 0..11 {
            for gy in 0..11 {
                let offset =
                    Vec3::new(gx as f32 * spacing - 11.5, gy as f32 * spacing - 11.5, -1.2);
                let (col, col_units) = bta_stack(&base, 8, offset);
                let base_index = atoms.len();
                let column = gx * 11 + gy;
                atoms.extend(col.atoms.iter().cloned());
                bonds.extend(col.bonds.iter().map(|b| {
                    let (a, c) = b.endpoints();
                    Bond::new(a + base_index, c + base_index, b.order)
                }));
                units.extend(col_units.iter().map(|_| column));
            }
        }
        samples.push(Sample {
            name: "bta_columns_58k",
            molecule: Molecule::from_atoms_bonds(atoms, bonds),
            units,
            hide_h: false,
            unit_colors: true,
            rotation: tilt(-55.0, 25.0),
        });
    }
    samples
}

fn hidden_h_mask(m: &Molecule) -> Vec<bool> {
    m.atoms
        .iter()
        .map(|a| !a.element.trim().eq_ignore_ascii_case("H"))
        .collect()
}

// ---------------------------------------------------------------------------
// Colours of the current app (open_draw_chemistry), for the "current" views
// ---------------------------------------------------------------------------

fn app_element_color(element: &str) -> [f32; 4] {
    let (r, g, b) = match element.trim().to_ascii_uppercase().as_str() {
        "H" => (0.92, 0.92, 0.92),
        "C" => (0.56, 0.56, 0.58),
        "N" => (0.25, 0.42, 0.98),
        "O" => (0.95, 0.20, 0.17),
        "F" | "CL" => (0.35, 0.88, 0.35),
        "BR" => (0.70, 0.25, 0.18),
        "I" => (0.60, 0.25, 0.75),
        "S" => (0.95, 0.85, 0.20),
        "P" => (1.00, 0.55, 0.10),
        _ => (0.85, 0.45, 0.85),
    };
    [r, g, b, 1.0]
}

fn app_palette_color(i: usize) -> [f32; 4] {
    let hue = (i as f32 * 0.618_034).fract();
    let c = egui::Color32::from(egui::ecolor::Hsva::new(hue, 0.55, 0.95, 1.0));
    let [r, g, b, _] = c.to_array();
    [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0]
}

// ---------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------

/// What one view draws.
#[derive(Clone, Copy, PartialEq, Debug)]
enum ViewKind {
    /// The interactive renderer on a white (`true`) or black background.
    Current { white: bool },
    /// The presentation renderer with preset `index` of `Look::presets()`.
    New { look: usize },
}

impl ViewKind {
    fn label(self) -> String {
        match self {
            ViewKind::Current { white: true } => "current - white".into(),
            ViewKind::Current { white: false } => "current - black".into(),
            ViewKind::New { look } => format!("new - {}", Look::presets()[look].name),
        }
    }

    fn file_tag(self) -> String {
        match self {
            ViewKind::Current { white: true } => "current_white".into(),
            ViewKind::Current { white: false } => "current_black".into(),
            ViewKind::New { look } => format!(
                "new_{}",
                Look::presets()[look]
                    .name
                    .to_ascii_lowercase()
                    .replace(' ', "_")
            ),
        }
    }
}

/// Every renderer the gallery owns: two current, one presentation per look.
struct Renderers {
    current: [OffscreenRenderer; 2],
    looks: Vec<PresentationRenderer>,
}

impl Renderers {
    fn new() -> Self {
        Self {
            current: [OffscreenRenderer::new(), OffscreenRenderer::new()],
            looks: Look::presets()
                .into_iter()
                .map(PresentationRenderer::with_look)
                .collect(),
        }
    }

    fn set_style(&mut self, style: PresentationStyle) {
        let current_style = match style {
            PresentationStyle::BallAndStick | PresentationStyle::Licorice => RenderStyle::BallStick,
            PresentationStyle::Spheres => RenderStyle::Circles,
        };
        for r in &mut self.current {
            r.set_render_style(current_style);
        }
        for r in &mut self.looks {
            r.set_style(style);
        }
    }
}

/// Inputs shared by every view of one frame.
struct Scene<'a> {
    molecule: &'a Molecule,
    visible: Option<&'a [bool]>,
    revision: u64,
    camera: &'a OrbitalCamera,
    current_colors: &'a [[f32; 4]],
    /// Per-look unit colours, `None` for element colouring.
    look_colors: &'a [Option<Vec<[f32; 4]>>],
    transparent: bool,
}

fn frame<'a>(
    scene: &'a Scene<'a>,
    style: RenderStyle,
    mesh_resolution: usize,
    colors: Option<&'a [[f32; 4]]>,
    clear: [f32; 4],
) -> RenderFrameState<'a> {
    let camera = scene.camera;
    let rotation = camera.camera_rotation();
    RenderFrameState::new(
        Some(scene.molecule),
        camera.view_projection().data,
        Some(camera.position()),
        camera.fov_y(),
        rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
        default_color_fn,
        None,
        style,
        mesh_resolution,
        false,
        1.0,
    )
    .with_geometry_revision(scene.revision)
    .with_visible_atoms(scene.visible)
    .with_atom_attrs(None, colors)
    .with_clear_color(clear)
}

/// Render `kind` at `w`×`h`. Returns the frame time in ms (render call plus,
/// with `wait`, the GPU finishing).
fn render_view(
    rs: &egui_wgpu::RenderState,
    renderers: &mut Renderers,
    kind: ViewKind,
    scene: &Scene<'_>,
    w: u32,
    h: u32,
    wait: bool,
) -> Result<f64, String> {
    let t0 = Instant::now();
    match kind {
        ViewKind::Current { white } => {
            let r = &mut renderers.current[if white { 0 } else { 1 }];
            let clear = if scene.transparent {
                [0.0; 4]
            } else if white {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
            r.ensure_resources(rs, w, h)?;
            // "Spheres": the current renderer's sphere impostors at the van
            // der Waals radius, for a like-for-like comparison.
            let radii: Vec<f32>;
            let mut f = frame(
                scene,
                r.render_style(),
                0,
                Some(scene.current_colors),
                clear,
            );
            if r.render_style() == RenderStyle::Circles {
                radii = scene
                    .molecule
                    .atoms
                    .iter()
                    .map(|a| moleucle_3dview_rs::vdw_radius(&a.element))
                    .collect();
                f = f.with_atom_attrs(Some(&radii), Some(scene.current_colors));
            }
            draw(r, rs, &f)?;
        }
        ViewKind::New { look } => {
            let r = &mut renderers.looks[look];
            let clear = if scene.transparent {
                [0.0; 4]
            } else {
                r.look().background
            };
            r.ensure_resources(rs, w, h)?;
            let colors = scene.look_colors[look].as_deref();
            let f = frame(scene, r.render_style(), r.mesh_resolution(), colors, clear);
            draw(r, rs, &f)?;
        }
    }
    if wait {
        let _ = rs.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

/// Generic over the trait: both renderers go through the same code.
fn draw<R: MoleculeRenderer>(
    r: &mut R,
    rs: &egui_wgpu::RenderState,
    f: &RenderFrameState<'_>,
) -> Result<(), String> {
    r.render_frame_with_state(rs, f)
}

fn texture_of(renderers: &Renderers, kind: ViewKind) -> Option<egui::TextureId> {
    match kind {
        ViewKind::Current { white } => renderers.current[if white { 0 } else { 1 }].texture_id(),
        ViewKind::New { look } => renderers.looks[look].texture_id(),
    }
}

fn frame_camera(sample: &Sample, aspect: f32) -> OrbitalCamera {
    let m = &sample.molecule;
    let center = m.center();
    let radius = m
        .atoms
        .iter()
        .map(|a| (a.position - center).magnitude())
        .fold(0.0f32, f32::max)
        + 0.2;
    let mut camera = OrbitalCamera {
        center,
        rotation: sample.rotation,
        ..OrbitalCamera::default()
    };
    camera.radius = radius / (camera.fov_y * 0.5).tan() * 1.08;
    camera.near = (camera.radius * 0.02).max(0.05);
    camera.far = camera.radius * 4.0 + 10.0;
    camera.set_aspect(aspect);
    camera
}

/// The current colours, and per-view colour overrides.
type ViewColours = (Vec<[f32; 4]>, Vec<Option<Vec<[f32; 4]>>>);

/// Colours for every view given the sample and colouring mode.
fn colours(sample: &Sample, unit_mode: bool) -> ViewColours {
    let m = &sample.molecule;
    let current: Vec<[f32; 4]> = if unit_mode {
        sample.units.iter().map(|&u| app_palette_color(u)).collect()
    } else {
        m.atoms
            .iter()
            .map(|a| app_element_color(&a.element))
            .collect()
    };
    let looks = Look::presets()
        .iter()
        .map(|look| {
            unit_mode.then(|| {
                m.atoms
                    .iter()
                    .zip(&sample.units)
                    .map(|(a, &u)| look.unit_atom_color(u, &a.element))
                    .collect()
            })
        })
        .collect();
    (current, looks)
}

// ---------------------------------------------------------------------------
// PNG helpers
// ---------------------------------------------------------------------------

fn unpremultiply(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a == 0 || a == 255 {
            continue;
        }
        for c in px.iter_mut().take(3) {
            *c = ((*c as f32) * 255.0 / a as f32).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn box_down(src: &[u8], w: u32, h: u32, f: u32) -> (u32, u32, Vec<u8>) {
    if f <= 1 {
        return (w, h, src.to_vec());
    }
    let (ow, oh) = (w / f, h / f);
    let mut out = Vec::with_capacity((ow * oh * 4) as usize);
    for oy in 0..oh {
        for ox in 0..ow {
            let mut acc = [0u32; 4];
            for dy in 0..f {
                for dx in 0..f {
                    let i = (((oy * f + dy) * w + ox * f + dx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += src[i + c] as u32;
                    }
                }
            }
            for a in acc {
                out.push(((a as f32) / (f * f) as f32).round() as u8);
            }
        }
    }
    (ow, oh, out)
}

fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())
}

/// Render `kind` at `w`×`h` × `scale` at full quality, always on a
/// transparent background, and return straight RGBA. The current renderer is additionally supersampled 2× on the CPU (as
/// the app's export does); the presentation renderer supersamples itself.
fn export_view(
    rs: &egui_wgpu::RenderState,
    renderers: &mut Renderers,
    kind: ViewKind,
    scene: &Scene<'_>,
    w: u32,
    h: u32,
    scale: u32,
) -> Result<(u32, u32, Vec<u8>), String> {
    // Exports never carry a background.
    let scene = &Scene {
        transparent: true,
        ..*scene
    };
    let (ew, eh) = (w * scale, h * scale);
    match kind {
        ViewKind::Current { white } => {
            let ss = 2;
            render_view(rs, renderers, kind, scene, ew * ss, eh * ss, false)?;
            let r = &renderers.current[if white { 0 } else { 1 }];
            let raw = r.read_rgba(rs)?;
            let (ow, oh, mut px) = box_down(&raw, ew * ss, eh * ss, ss);
            unpremultiply(&mut px);
            Ok((ow, oh, px))
        }
        ViewKind::New { look } => {
            let r = &mut renderers.looks[look];
            let outline = r.outline();
            if let Some(mut o) = outline {
                o.width_px *= scale as f32;
                r.set_outline(Some(o));
            }
            r.set_quality(Quality::Full);
            let result = render_view(rs, renderers, kind, scene, ew, eh, false);
            let r = &mut renderers.looks[look];
            r.set_quality(Quality::Auto);
            r.set_outline(outline);
            result?;
            let mut px = r.read_rgba(rs)?;
            unpremultiply(&mut px);
            Ok((ew, eh, px))
        }
    }
}

// ---------------------------------------------------------------------------
// Headless
// ---------------------------------------------------------------------------

fn headless_state() -> egui_wgpu::RenderState {
    let instance = wgpu::Instance::default();
    pollster::block_on(egui_wgpu::RenderState::create(
        &egui_wgpu::WgpuConfiguration::default(),
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    ))
    .expect("no wgpu adapter")
}

fn all_views() -> Vec<ViewKind> {
    let mut v = vec![
        ViewKind::Current { white: true },
        ViewKind::Current { white: false },
    ];
    v.extend((0..Look::presets().len()).map(|look| ViewKind::New { look }));
    v
}

fn headless_export(dir: &Path, w: u32, h: u32, only: Option<String>) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let rs = headless_state();
    let samples = load_samples();
    let mut renderers = Renderers::new();
    // Contact sheet order: top row light, bottom row dark.
    let sheet_order = [
        ViewKind::Current { white: true },
        ViewKind::New { look: 0 },
        ViewKind::New { look: 2 },
        ViewKind::New { look: 5 },
        ViewKind::Current { white: false },
        ViewKind::New { look: 1 },
        ViewKind::New { look: 3 },
        ViewKind::New { look: 4 },
    ];
    for (si, sample) in samples.iter().enumerate() {
        if only.as_deref().is_some_and(|o| !sample.name.contains(o)) {
            continue;
        }
        let mask = sample.hide_h.then(|| hidden_h_mask(&sample.molecule));
        for unit_mode in [false, true] {
            if unit_mode && sample.units.iter().all(|&u| u == 0) {
                continue;
            }
            let (current_colors, look_colors) = colours(sample, unit_mode);
            for style in PresentationStyle::ALL {
                renderers.set_style(style);
                let camera = frame_camera(sample, w as f32 / h as f32);
                let scene = Scene {
                    molecule: &sample.molecule,
                    visible: mask.as_deref(),
                    revision: (si * 4 + unit_mode as usize) as u64 + 1,
                    camera: &camera,
                    current_colors: &current_colors,
                    look_colors: &look_colors,
                    transparent: true,
                };
                let tag = format!(
                    "{}_{}_{}",
                    sample.name,
                    style.label().to_ascii_lowercase().replace([' ', '&'], ""),
                    if unit_mode { "unit" } else { "element" }
                );
                let mut images = Vec::new();
                for kind in all_views() {
                    let (iw, ih, px) = export_view(&rs, &mut renderers, kind, &scene, w, h, 1)?;
                    write_png(
                        &dir.join(format!("{tag}_{}.png", kind.file_tag())),
                        iw,
                        ih,
                        &px,
                    )?;
                    images.push((kind, px));
                }
                // Check sheets at half size: the transparent exports
                // composited over white and over black.
                let (tw, th) = (w / 2, h / 2);
                for (bg_name, bg) in [("white", [255u8; 3]), ("black", [0u8; 3])] {
                    let mut sheet = vec![0u8; (tw * 4 * th * 2 * 4) as usize];
                    for (slot, kind) in sheet_order.iter().enumerate() {
                        let Some((_, px)) = images.iter().find(|(k, _)| k == kind) else {
                            continue;
                        };
                        let over = composite_over(px, bg);
                        let (_, _, small) = box_down(&over, w, h, 2);
                        let (ox, oy) = ((slot as u32 % 4) * tw, (slot as u32 / 4) * th);
                        for y in 0..th {
                            let src = (y * tw * 4) as usize;
                            let dst = (((oy + y) * tw * 4 + ox) * 4) as usize;
                            sheet[dst..dst + (tw * 4) as usize]
                                .copy_from_slice(&small[src..src + (tw * 4) as usize]);
                        }
                    }
                    write_png(
                        &dir.join(format!("check_{bg_name}_{tag}.png")),
                        tw * 4,
                        th * 2,
                        &sheet,
                    )?;
                }
                for (kind, px) in &images {
                    let corners = [
                        0,
                        (w - 1) as usize,
                        ((h - 1) * w) as usize,
                        (h * w - 1) as usize,
                    ];
                    if corners.iter().any(|&i| px[i * 4 + 3] != 0) {
                        println!(
                            "WARNING: {tag} {}: a corner is not transparent",
                            kind.label()
                        );
                    }
                }
                println!("wrote {tag}");
            }
        }
    }
    Ok(())
}

/// Straight RGBA composited over an opaque `bg` (sRGB "over", as a slide
/// program or image viewer does it), returned opaque.
fn composite_over(px: &[u8], bg: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(px.len());
    for p in px.as_chunks::<4>().0 {
        let a = p[3] as f32 / 255.0;
        for c in 0..3 {
            out.push((p[c] as f32 * a + bg[c] as f32 * (1.0 - a)).round() as u8);
        }
        out.push(255);
    }
    out
}

fn headless_bench(w: u32, h: u32) -> Result<(), String> {
    let rs = headless_state();
    let info = rs.adapter.get_info();
    println!(
        "adapter: {} ({:?}), output {w}x{h}",
        info.name, info.backend
    );
    println!("| molecule | atoms | style | look | still ms (ssaa) | interacting ms |");
    println!("|---|---:|---|---|---:|---:|");
    let samples = load_samples();
    let mut renderers = Renderers::new();
    for (si, sample) in samples.iter().enumerate() {
        let (current_colors, look_colors) = colours(sample, false);
        for style in [PresentationStyle::BallAndStick, PresentationStyle::Spheres] {
            renderers.set_style(style);
            let mut camera = frame_camera(sample, w as f32 / h as f32);
            for kind in all_views() {
                let mut times = [Vec::new(), Vec::new()];
                let mut ssaa = 1;
                for (q, quality) in [Quality::Full, Quality::Interactive]
                    .into_iter()
                    .enumerate()
                {
                    if let ViewKind::New { look } = kind {
                        renderers.looks[look].set_quality(quality);
                    }
                    for i in 0..25 {
                        camera.orbit(0.01, 0.003);
                        let scene = Scene {
                            molecule: &sample.molecule,
                            visible: None,
                            revision: si as u64 + 1,
                            camera: &camera,
                            current_colors: &current_colors,
                            look_colors: &look_colors,
                            transparent: false,
                        };
                        let ms = render_view(&rs, &mut renderers, kind, &scene, w, h, true)?;
                        if i >= 5 {
                            times[q].push(ms);
                        }
                        if let (0, ViewKind::New { look }) = (q, kind) {
                            ssaa = renderers.looks[look].last_frame().ssaa;
                        }
                    }
                }
                if let ViewKind::New { look } = kind {
                    renderers.looks[look].set_quality(Quality::Auto);
                }
                let med = |v: &mut Vec<f64>| {
                    v.sort_by(|a, b| a.total_cmp(b));
                    v[v.len() / 2]
                };
                let still = med(&mut times[0]);
                let moving = med(&mut times[1]);
                if matches!(kind, ViewKind::Current { .. }) {
                    println!(
                        "| {} | {} | {} | {} | {still:.2} | (same) |",
                        sample.name,
                        sample.molecule.atoms.len(),
                        style.label(),
                        kind.label()
                    );
                } else {
                    println!(
                        "| {} | {} | {} | {} | {still:.2} (x{ssaa}) | {moving:.2} |",
                        sample.name,
                        sample.molecule.atoms.len(),
                        style.label(),
                        kind.label()
                    );
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GUI
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    CurrentVsNew,
    AllLooks,
    Single,
}

struct GalleryApp {
    samples: Vec<Sample>,
    sample: usize,
    style: PresentationStyle,
    unit_mode: bool,
    hide_h: bool,
    layout: Layout,
    single: ViewKind,
    camera: OrbitalCamera,
    renderers: Renderers,
    times: Vec<(ViewKind, f64)>,
    wait_gpu: bool,
    export_dir: String,
    status: String,
    revision: u64,
    colors: ViewColours,
    mask: Option<Vec<bool>>,
}

impl GalleryApp {
    fn new() -> Self {
        let samples = load_samples();
        let export_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|p| p.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("gallery_export")
            .display()
            .to_string();
        let mut app = Self {
            samples,
            sample: 0,
            style: PresentationStyle::Spheres,
            unit_mode: false,
            hide_h: false,
            layout: Layout::CurrentVsNew,
            single: ViewKind::New { look: 0 },
            camera: OrbitalCamera::default(),
            renderers: Renderers::new(),
            times: Vec::new(),
            wait_gpu: true,
            export_dir,
            status: String::new(),
            revision: 1,
            colors: (Vec::new(), Vec::new()),
            mask: None,
        };
        app.renderers.set_style(app.style);
        app.select(0);
        app
    }

    fn select(&mut self, index: usize) {
        self.sample = index;
        if let Some(s) = self.samples.get(index) {
            self.hide_h = s.hide_h;
            self.unit_mode = s.unit_colors;
            self.camera = frame_camera(s, self.camera.aspect.max(0.1));
        }
        self.refresh();
    }

    fn refresh(&mut self) {
        self.revision += 1;
        if let Some(s) = self.samples.get(self.sample) {
            self.colors = colours(s, self.unit_mode);
            self.mask = self.hide_h.then(|| hidden_h_mask(&s.molecule));
        }
    }

    fn views(&self) -> Vec<ViewKind> {
        match self.layout {
            Layout::CurrentVsNew => vec![
                ViewKind::Current { white: true },
                ViewKind::New { look: 0 },
                ViewKind::Current { white: false },
                ViewKind::New { look: 1 },
            ],
            Layout::AllLooks => (0..Look::presets().len())
                .map(|look| ViewKind::New { look })
                .collect(),
            Layout::Single => vec![self.single],
        }
    }

    fn export(&mut self, rs: &egui_wgpu::RenderState, cell: (u32, u32)) {
        let Some(sample) = self.samples.get(self.sample) else {
            return;
        };
        let dir = PathBuf::from(&self.export_dir);
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status = format!("export failed: {e}");
            return;
        }
        let views = match self.layout {
            Layout::Single => vec![self.single],
            _ => self.views(),
        };
        let scene = Scene {
            molecule: &sample.molecule,
            visible: self.mask.as_deref(),
            revision: self.revision,
            camera: &self.camera,
            current_colors: &self.colors.0,
            look_colors: &self.colors.1,
            transparent: true,
        };
        let mut written = 0;
        for kind in views {
            match export_view(rs, &mut self.renderers, kind, &scene, cell.0, cell.1, 3) {
                Ok((w, h, px)) => {
                    let name = format!(
                        "{}_{}_{}.png",
                        sample.name,
                        self.style
                            .label()
                            .to_ascii_lowercase()
                            .replace([' ', '&'], ""),
                        kind.file_tag(),
                    );
                    match write_png(&dir.join(name), w, h, &px) {
                        Ok(()) => written += 1,
                        Err(e) => self.status = e,
                    }
                }
                Err(e) => self.status = e,
            }
        }
        self.status = format!("wrote {written} PNG(s) to {}", dir.display());
    }
}

impl eframe::App for GalleryApp {
    fn ui(&mut self, root: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = &root.ctx().clone();
        let Some(rs) = frame.wgpu_render_state().cloned() else {
            return;
        };
        let mut export_requested = false;
        egui::Panel::left("controls").show(root, |ui| {
            ui.heading("Presentation gallery");
            ui.separator();
            ui.label("Molecule");
            let mut pick = None;
            for (i, s) in self.samples.iter().enumerate() {
                if ui
                    .selectable_label(
                        i == self.sample,
                        format!("{} ({} atoms)", s.name, s.molecule.atoms.len()),
                    )
                    .clicked()
                {
                    pick = Some(i);
                }
            }
            if let Some(i) = pick {
                self.select(i);
            }
            ui.separator();
            ui.label("Style");
            for style in PresentationStyle::ALL {
                if ui
                    .selectable_label(self.style == style, style.label())
                    .clicked()
                {
                    self.style = style;
                    self.renderers.set_style(style);
                }
            }
            ui.separator();
            ui.label("Colouring");
            let before = (self.unit_mode, self.hide_h);
            ui.radio_value(&mut self.unit_mode, false, "Element");
            ui.radio_value(&mut self.unit_mode, true, "Unit + heteroatoms");
            ui.checkbox(&mut self.hide_h, "Hide hydrogens");
            if before != (self.unit_mode, self.hide_h) {
                self.refresh();
            }
            ui.separator();
            ui.label("Layout");
            ui.radio_value(
                &mut self.layout,
                Layout::CurrentVsNew,
                "Current vs new (2×2)",
            );
            ui.radio_value(&mut self.layout, Layout::AllLooks, "Compare all looks");
            ui.radio_value(&mut self.layout, Layout::Single, "Single large view");
            ui.separator();
            ui.label("Look (single view)");
            for (i, look) in Look::presets().iter().enumerate() {
                let kind = ViewKind::New { look: i };
                if ui
                    .selectable_label(self.single == kind, look.name)
                    .clicked()
                {
                    self.single = kind;
                    self.layout = Layout::Single;
                }
            }
            for white in [true, false] {
                let kind = ViewKind::Current { white };
                if ui
                    .selectable_label(self.single == kind, kind.label())
                    .clicked()
                {
                    self.single = kind;
                    self.layout = Layout::Single;
                }
            }
            ui.separator();
            ui.checkbox(&mut self.wait_gpu, "Time includes GPU (waits)");
            ui.label("Export folder");
            ui.text_edit_singleline(&mut self.export_dir);
            if ui.button("Export PNG (3×, transparent)").clicked() {
                export_requested = true;
            }
            ui.label(egui::RichText::new(&self.status).small());
            ui.separator();
            if ui.button("Reset view").clicked() {
                let i = self.sample;
                let (u, h) = (self.unit_mode, self.hide_h);
                self.select(i);
                self.unit_mode = u;
                self.hide_h = h;
                self.refresh();
            }
        });

        egui::CentralPanel::default().show(root, |ui| {
            if self.samples.get(self.sample).is_none() {
                ui.label("No samples found in examples/data.");
                return;
            };
            let views = self.views();
            let (cols, rows) = match views.len() {
                1 => (1, 1),
                4 => (2, 2),
                _ => (3, 2),
            };
            let avail = ui.available_size();
            let ppp = ctx.pixels_per_point();
            let gap = 4.0;
            let cell = egui::vec2(
                ((avail.x - gap * (cols as f32 - 1.0)) / cols as f32).max(32.0),
                ((avail.y - gap * (rows as f32 - 1.0)) / rows as f32).max(32.0),
            );
            let (pw, ph) = ((cell.x * ppp) as u32, (cell.y * ppp) as u32);
            self.camera.set_aspect(pw as f32 / ph as f32);

            if export_requested {
                self.export(&rs, (pw, ph));
            }
            let sample = &self.samples[self.sample];
            let scene = Scene {
                molecule: &sample.molecule,
                visible: self.mask.as_deref(),
                revision: self.revision,
                camera: &self.camera,
                current_colors: &self.colors.0,
                look_colors: &self.colors.1,
                transparent: false,
            };
            self.times.clear();
            for &kind in &views {
                match render_view(
                    &rs,
                    &mut self.renderers,
                    kind,
                    &scene,
                    pw,
                    ph,
                    self.wait_gpu,
                ) {
                    Ok(ms) => self.times.push((kind, ms)),
                    Err(e) => self.status = e,
                }
            }

            let origin = ui.cursor().min;
            let mut orbit = Vec2::new(0.0, 0.0);
            let mut pan = Vec2::new(0.0, 0.0);
            let mut zoom = 0.0;
            for (i, &kind) in views.iter().enumerate() {
                let (cx, cy) = (i % cols, i / cols);
                let rect = egui::Rect::from_min_size(
                    origin + egui::vec2(cx as f32 * (cell.x + gap), cy as f32 * (cell.y + gap)),
                    cell,
                );
                let Some(tex) = texture_of(&self.renderers, kind) else {
                    continue;
                };
                let response = ui.put(
                    rect,
                    egui::Image::from_texture(egui::load::SizedTexture::new(tex, cell))
                        .sense(egui::Sense::click_and_drag()),
                );
                let shift = ctx.input(|i| i.modifiers.shift);
                if response.dragged_by(egui::PointerButton::Primary) && !shift {
                    let d = response.drag_delta();
                    orbit = Vec2::new(d.x * 0.005, d.y * 0.005);
                } else if response.dragged() {
                    let d = response.drag_delta();
                    pan = Vec2::new(d.x * 0.01, d.y * 0.01);
                }
                if response.hovered() {
                    zoom = ctx.input(|i| i.smooth_scroll_delta.y);
                }
                let ms = self
                    .times
                    .iter()
                    .find(|(k, _)| *k == kind)
                    .map(|t| t.1)
                    .unwrap_or(0.0);
                let quality = match kind {
                    ViewKind::New { look } => {
                        let f = self.renderers.looks[look].last_frame();
                        if f.interactive {
                            " (moving)".to_string()
                        } else {
                            format!(" ssaa×{}", f.ssaa)
                        }
                    }
                    _ => String::new(),
                };
                let text = format!("{}  {ms:.1} ms{quality}", kind.label());
                let dark = match kind {
                    ViewKind::Current { white } => !white,
                    ViewKind::New { look } => {
                        Look::presets()[look].theme == moleucle_3dview_rs::Theme::Stage
                    }
                };
                let color = if dark {
                    egui::Color32::from_gray(220)
                } else {
                    egui::Color32::from_gray(40)
                };
                ui.painter().text(
                    rect.min + egui::vec2(6.0, 4.0),
                    egui::Align2::LEFT_TOP,
                    text,
                    egui::FontId::proportional(13.0),
                    color,
                );
            }
            if orbit.x != 0.0 || orbit.y != 0.0 {
                self.camera.orbit(orbit.x, orbit.y);
            }
            if pan.x != 0.0 || pan.y != 0.0 {
                self.camera.pan(pan);
            }
            if zoom.abs() > f32::EPSILON {
                self.camera.radius = (self.camera.radius * (1.0 - zoom * 0.0015)).max(0.2);
            }
        });

        let refine = self.renderers.looks.iter().any(|r| r.wants_refinement());
        if refine {
            ctx.request_repaint();
        }
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut size = (900u32, 700u32);
    let mut export: Option<PathBuf> = None;
    let mut bench = false;
    let mut only = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--export" => {
                export = args.get(i + 1).map(PathBuf::from);
                i += 1;
            }
            "--size" => {
                if let Some((w, h)) = args.get(i + 1).and_then(|s| s.split_once('x')) {
                    size = (w.parse().unwrap_or(900), h.parse().unwrap_or(700));
                }
                i += 1;
            }
            "--only" => {
                only = args.get(i + 1).cloned();
                i += 1;
            }
            "--bench" => bench = true,
            _ => {}
        }
        i += 1;
    }
    if let Some(dir) = export {
        return headless_export(&dir, size.0, size.1, only);
    }
    if bench {
        return headless_bench(size.0, size.1);
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([1500.0, 950.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Presentation gallery",
        options,
        Box::new(|_cc| Ok(Box::new(GalleryApp::new()))),
    )
    .map_err(|e| e.to_string())
}
