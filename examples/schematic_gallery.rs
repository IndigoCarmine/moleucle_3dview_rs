//! The schematic (abstract, coarse-grained) renderer next to the default
//! `OffscreenRenderer`, both fed the *same* `RenderFrameState` through the
//! shared `MoleculeRenderer` trait, with one camera driving both.
//!
//! ```text
//! cargo run --release --example schematic_gallery
//! cargo run --release --example schematic_gallery -- --export <dir> [--size 1400] [--ss 3]
//! ```
//!
//! Molecules: `examples/data/*.mol2` (rosette, TPP, BTA, caffeine) when
//! present, the repository's `Benzene.mol2` and `A.pdb`, and a synthetic
//! glycerolipid built in code. `examples/data/tpp.units` (one 0-based unit per
//! atom line) drives the "units" colouring.
//!
//! Interactive: drag to orbit, Shift+drag / right-drag to pan, wheel to zoom.

use std::path::{Path, PathBuf};

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::schematic::style::UNIT_BASES;
use moleucle_3dview_rs::schematic::{
    PalettePreset, RingMode, SchematicRenderer, SchematicStyle, Theme, UnitColoring,
};
use moleucle_3dview_rs::{
    default_color_fn, Atom, Bond, Camera, Element, Molecule, MoleculeRenderer, OffscreenRenderer,
    OrbitalCamera, Outline, RenderFrameState, RenderStyle,
};

/// The ring segmentations, with the names used in file names and the UI.
const RING_MODES: [(RingMode, &str); 3] = [
    (RingMode::Pairs, "pairs"),
    (RingMode::Loop, "loop"),
    (RingMode::Plate, "plate"),
];

/// Molecules exported in every named palette.
const PALETTE_SHOWCASE: [&str; 3] = ["rosette", "tpp", "caffeine"];

/// The palettes, with the file-name suffix of their exports.
const THEMES: [(Theme, &str); 2] = [(Theme::Light, ""), (Theme::Dark, "_dark")];

const TRANSPARENT: [f32; 4] = [0.0, 0.0, 0.0, 0.0];

struct Entry {
    name: String,
    molecule: Molecule,
    /// Per-atom unit colours, when a `.units` file came with the molecule.
    unit_colors: Option<Vec<[f32; 4]>>,
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn load_units(path: &Path, atom_count: usize) -> Option<Vec<[f32; 4]>> {
    let text = std::fs::read_to_string(path).ok()?;
    let units: Vec<usize> = text.lines().filter_map(|l| l.trim().parse().ok()).collect();
    if units.len() != atom_count {
        eprintln!(
            "{}: {} units for {} atoms, ignoring",
            path.display(),
            units.len(),
            atom_count
        );
        return None;
    }
    Some(
        units
            .iter()
            .map(|&u| {
                let c = UNIT_BASES[u % UNIT_BASES.len()];
                [c[0], c[1], c[2], 1.0]
            })
            .collect(),
    )
}

fn load_entries() -> Vec<Entry> {
    let root = data_dir();
    let mut entries = Vec::new();
    let files = [
        ("rosette", "examples/data/rosette.mol2"),
        ("tpp", "examples/data/tpp.mol2"),
        ("bta_monomer", "examples/data/bta_monomer.mol2"),
        ("caffeine", "examples/data/caffeine.mol2"),
        ("benzene", "Benzene.mol2"),
        ("A_pdb", "A.pdb"),
    ];
    for (name, rel) in files {
        let path = root.join(rel);
        if !path.exists() {
            continue;
        }
        match Molecule::load(&path) {
            Ok(molecule) => {
                let unit_colors = load_units(&path.with_extension("units"), molecule.atoms.len());
                entries.push(Entry {
                    name: name.to_string(),
                    molecule,
                    unit_colors,
                });
            }
            Err(e) => eprintln!("skipping {}: {e}", path.display()),
        }
    }
    entries.push(Entry {
        name: "glycerolipid".to_string(),
        molecule: glycerolipid(),
        unit_colors: None,
    });
    entries
}

/// A synthetic 1,2-diacyl glycerol with a phenyl ether head, heavy atoms
/// only, built flat in the xy plane: polar ester pairs, two long chains and
/// one aromatic ring. Shows the mapping on something that is not a file.
fn glycerolipid() -> Molecule {
    let mut atoms: Vec<Atom> = Vec::new();
    let mut bonds: Vec<Bond> = Vec::new();
    let add = |atoms: &mut Vec<Atom>, e: &str, x: f32, y: f32| {
        atoms.push(Atom::new(Vec3::new(x, y, 0.0), Element::new(e)));
        atoms.len() - 1
    };
    // Glycerol backbone along x.
    let g1 = add(&mut atoms, "C", 0.0, 0.0);
    let g2 = add(&mut atoms, "C", 0.127, 0.085);
    let g3 = add(&mut atoms, "C", 0.254, 0.0);
    bonds.push(Bond::new(g1, g2, 1));
    bonds.push(Bond::new(g2, g3, 1));
    // Two ester chains hanging down (-y) from g1 and g2.
    for (k, &anchor) in [g1, g2].iter().enumerate() {
        let x0: f32 = if k == 0 { 0.0 } else { 0.30 };
        let base = atoms[anchor].position;
        let o = add(&mut atoms, "O", x0.max(base.x), base.y - 0.143);
        bonds.push(Bond::new(anchor, o, 1));
        let c = add(&mut atoms, "C", x0.max(base.x) - 0.067, base.y - 0.26);
        bonds.push(Bond::new(o, c, 1));
        let od = add(&mut atoms, "O", x0.max(base.x) - 0.19, base.y - 0.26);
        bonds.push(Bond::new(c, od, 2));
        let mut prev = c;
        for i in 0..14 {
            let y = base.y - 0.39 - i as f32 * 0.127;
            let x = x0.max(base.x) - 0.067 + if i % 2 == 0 { 0.085 } else { 0.0 };
            let ci = add(&mut atoms, "C", x, y);
            bonds.push(Bond::new(prev, ci, 1));
            prev = ci;
        }
    }
    // Phenyl ether head on g3, up (+y).
    let o = add(&mut atoms, "O", 0.33, 0.12);
    bonds.push(Bond::new(g3, o, 1));
    let center = Vec3::new(0.40, 0.37, 0.0);
    let mut ring = Vec::new();
    for k in 0..6 {
        let t = -std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::PI / 3.0;
        ring.push(add(
            &mut atoms,
            "C",
            center.x + 0.139 * t.cos(),
            center.y + 0.139 * t.sin(),
        ));
    }
    for k in 0..6 {
        bonds.push(Bond::new(
            ring[k],
            ring[(k + 1) % 6],
            if k % 2 == 0 { 2 } else { 1 },
        ));
    }
    bonds.push(Bond::new(o, ring[0], 1));
    Molecule::from_atoms_bonds(atoms, bonds)
}

/// Eigenvector of the smallest eigenvalue of the heavy atoms' covariance:
/// the normal of the molecule's best plane (Jacobi on the 3×3).
// Jacobi rotations on a 3x3 matrix read best with explicit indices.
#[allow(clippy::needless_range_loop)]
fn plane_normal(mol: &Molecule) -> Vec3 {
    let pts: Vec<Vec3> = mol
        .atoms
        .iter()
        .filter(|a| !a.element.eq_ignore_ascii_case("H"))
        .map(|a| a.position)
        .collect();
    if pts.len() < 3 {
        return Vec3::new(0.0, 0.0, 1.0);
    }
    let c = pts.iter().fold(Vec3::new_zero(), |s, p| s + *p) / pts.len() as f32;
    let mut m = [[0.0f64; 3]; 3];
    for p in &pts {
        let d = [(p.x - c.x) as f64, (p.y - c.y) as f64, (p.z - c.z) as f64];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0f64]];
    for _ in 0..50 {
        let (mut p, mut q, mut best) = (0, 1, 0.0);
        for i in 0..3 {
            for j in i + 1..3 {
                if m[i][j].abs() > best {
                    best = m[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if best < 1e-12 {
            break;
        }
        let theta = 0.5 * (2.0 * m[p][q]).atan2(m[q][q] - m[p][p]);
        let (s, co) = theta.sin_cos();
        for k in 0..3 {
            let (mkp, mkq) = (m[k][p], m[k][q]);
            m[k][p] = co * mkp - s * mkq;
            m[k][q] = s * mkp + co * mkq;
        }
        for k in 0..3 {
            let (mpk, mqk) = (m[p][k], m[q][k]);
            m[p][k] = co * mpk - s * mqk;
            m[q][k] = s * mpk + co * mqk;
        }
        for row in v.iter_mut() {
            let (vp, vq) = (row[p], row[q]);
            row[p] = co * vp - s * vq;
            row[q] = s * vp + co * vq;
        }
    }
    let k = (0..3).min_by(|&a, &b| m[a][a].total_cmp(&m[b][b])).unwrap();
    let n = Vec3::new(v[0][k] as f32, v[1][k] as f32, v[2][k] as f32).to_normalized();
    // Prefer looking down +z when the plane is (close to) the xy plane, so the
    // rosette matches the reference orientation.
    if n.z < 0.0 {
        n * -1.0
    } else {
        n
    }
}

/// A camera looking at `mol` face-on (down the normal of its best plane),
/// optionally tilted for a 3D view, framing the whole molecule.
fn frame_camera(mol: &Molecule, aspect: f32, tilt: f32) -> OrbitalCamera {
    let mut camera = OrbitalCamera::default();
    camera.set_aspect(aspect);
    let center = mol.center();
    let extent = mol
        .atoms
        .iter()
        .map(|a| (a.position - center).magnitude())
        .fold(0.0f32, f32::max)
        .max(0.2)
        + 0.1;
    let normal = plane_normal(mol);
    let distance = extent / (camera.fov_y * 0.5).tan() * 1.08 / aspect.min(1.0);
    camera.look_at(center - normal * distance, center, Vec3::new(0.0, 1.0, 0.0));
    camera.near = (distance - extent * 2.0).max(0.01);
    camera.far = distance + extent * 4.0;
    if tilt != 0.0 {
        camera.orbit(tilt * 0.6, tilt);
    }
    camera
}

fn frame_state<'a>(
    mol: &'a Molecule,
    camera: &OrbitalCamera,
    clear: [f32; 4],
    atom_colors: Option<&'a [[f32; 4]]>,
    revision: u64,
) -> RenderFrameState<'a> {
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
    .with_geometry_revision(revision)
    .with_atom_attrs(None, atom_colors)
    .with_clear_color(clear)
}

/// Export through any `MoleculeRenderer` (used for the `OffscreenRenderer`
/// column): always on a transparent background, rendered at 3× and
/// box-filtered while still premultiplied, then converted once to the
/// straight alpha PNG wants, so edges are antialiased without fringes.
fn render_to_rgba<R: MoleculeRenderer>(
    renderer: &mut R,
    rs: &egui_wgpu::RenderState,
    frame: &RenderFrameState<'_>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let max_dim = rs.device.limits().max_texture_dimension_2d;
    let mut factor = 3u32;
    while factor > 1 && (width * factor > max_dim || height * factor > max_dim) {
        factor -= 1;
    }
    let transparent = RenderFrameState {
        clear_color: TRANSPARENT,
        ..*frame
    };
    let (rw, rh) = (width * factor, height * factor);
    renderer.ensure_resources(rs, rw, rh)?;
    renderer.render_frame_with_state(rs, &transparent)?;
    let big = renderer.read_rgba(rs)?;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    let n = (factor * factor) as f32;
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0f32; 4];
            for dy in 0..factor {
                for dx in 0..factor {
                    let i = (((y * factor + dy) * rw + x * factor + dx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += big[i + c] as f32;
                    }
                }
            }
            let a = acc[3] / n;
            for &sum in &acc[..3] {
                let straight = if a > 0.0 { sum / n * 255.0 / a } else { 0.0 };
                rgba.push(straight.round().clamp(0.0, 255.0) as u8);
            }
            rgba.push(a.round().clamp(0.0, 255.0) as u8);
        }
    }
    Ok(rgba)
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    Ok(())
}

fn headless_render_state() -> Result<egui_wgpu::RenderState, String> {
    let instance = wgpu::Instance::default();
    pollster::block_on(egui_wgpu::RenderState::create(
        &egui_wgpu::WgpuConfiguration::default(),
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    ))
    .map_err(|e| format!("no wgpu adapter: {e}"))
}

/// Every exported image is transparent: no background is painted, and the
/// gaps between strokes are see-through. The schematic goes through
/// `SchematicRenderer::export_image` (straight alpha straight from the GPU);
/// the comparison column is the `OffscreenRenderer` cleared to alpha 0.
fn export(dir: &Path, size: u32, ss: u32, only: Option<&str>) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    // Which background each palette was designed for, so a checker can
    // composite the (transparent) exports over it.
    let mut table = String::from("# slug\tbackground\tname\n");
    for preset in PalettePreset::ALL {
        let bg = preset.palette().contrast_background();
        let hex: String = bg
            .iter()
            .map(|c| format!("{:02X}", (c * 255.0).round() as u8))
            .collect();
        table.push_str(&format!("{}\t{hex}\t{}\n", preset.slug(), preset.name()));
    }
    std::fs::write(dir.join("palettes.tsv"), table).map_err(|e| e.to_string())?;
    let rs = headless_render_state()?;
    let mut schematic = SchematicRenderer::new();
    schematic.set_supersample(ss);
    let mut offscreen = OffscreenRenderer::new();
    offscreen.set_render_style(RenderStyle::BallStick);

    for (index, entry) in load_entries().iter().enumerate() {
        if only.is_some_and(|o| o != entry.name) {
            continue;
        }
        let mol = &entry.molecule;
        let revision = 1000 + index as u64;
        let face = frame_camera(mol, 1.0, 0.0);
        let tilted = frame_camera(mol, 1.0, 0.7);
        let t0 = std::time::Instant::now();
        let mut shots: Vec<(String, Vec<u8>)> = Vec::new();
        let mut shoot = |schematic: &mut SchematicRenderer,
                         name: String,
                         camera: &OrbitalCamera,
                         colors: Option<&[[f32; 4]]>,
                         revision: u64|
         -> Result<(), String> {
            let frame = frame_state(mol, camera, TRANSPARENT, colors, revision);
            let image = schematic.export_image(&rs, &frame, size, size)?;
            shots.push((name, image.rgba));
            Ok(())
        };

        // Every palette: the light one without a suffix, the dark one with
        // "_dark".
        let mut stats = String::new();
        for (theme, suffix) in THEMES {
            let base = SchematicStyle::for_theme(theme);
            schematic.set_style(base);
            schematic.set_outline(None);
            shoot(
                &mut schematic,
                format!("schematic{suffix}"),
                &face,
                None,
                revision,
            )?;
            stats = format!(
                "{} primitives ({} capsules) from {} atoms",
                schematic.instance_count(),
                schematic
                    .skeleton()
                    .primitives
                    .iter()
                    .filter(|p| p.is_capsule())
                    .count(),
                mol.atoms.len()
            );
            shoot(
                &mut schematic,
                format!("schematic_3d{suffix}"),
                &tilted,
                None,
                revision,
            )?;

            // Units: from a .units file through the per-atom colour
            // overrides, otherwise one hue per connected component.
            schematic.set_style(SchematicStyle {
                unit_coloring: if entry.unit_colors.is_some() {
                    UnitColoring::AtomColors
                } else {
                    UnitColoring::Components
                },
                ..base
            });
            shoot(
                &mut schematic,
                format!("schematic_units{suffix}"),
                &face,
                entry.unit_colors.as_deref(),
                revision + 500,
            )?;

            schematic.set_style(base);
            schematic.set_outline(Some(Outline {
                width_px: 1.6 * size as f32 / 1000.0,
                color: base.palette.ink,
            }));
            shoot(
                &mut schematic,
                format!("schematic_outline{suffix}"),
                &face,
                None,
                revision,
            )?;
            schematic.set_outline(None);

            // Every ring mode, face-on and tilted.
            for (mode, label) in RING_MODES {
                let mut style = base;
                style.skeleton.ring_mode = mode;
                schematic.set_style(style);
                shoot(
                    &mut schematic,
                    format!("ring_{label}{suffix}"),
                    &face,
                    None,
                    revision,
                )?;
                shoot(
                    &mut schematic,
                    format!("ring_{label}_3d{suffix}"),
                    &tilted,
                    None,
                    revision,
                )?;
            }
        }
        // Every named palette, for the showcase molecules: Pairs rings,
        // face-on and tilted (TPP coloured by its units).
        if PALETTE_SHOWCASE.contains(&entry.name.as_str()) {
            for preset in PalettePreset::ALL {
                let colors = entry.unit_colors.as_deref();
                schematic.set_style(SchematicStyle {
                    unit_coloring: if colors.is_some() {
                        UnitColoring::AtomColors
                    } else {
                        UnitColoring::Off
                    },
                    ..SchematicStyle::with_preset(preset)
                });
                let rev = revision + 700 + u64::from(colors.is_some());
                let slug = preset.slug();
                shoot(
                    &mut schematic,
                    format!("palette_{slug}"),
                    &face,
                    colors,
                    rev,
                )?;
                shoot(
                    &mut schematic,
                    format!("palette_{slug}_3d"),
                    &tilted,
                    colors,
                    rev,
                )?;
            }
        }
        schematic.set_style(SchematicStyle::default());

        let frame = frame_state(mol, &face, TRANSPARENT, None, revision);
        shots.push((
            "offscreen".into(),
            render_to_rgba(&mut offscreen, &rs, &frame, size, size)?,
        ));

        for (suffix, rgba) in &shots {
            let path = dir.join(format!("{}_{suffix}.png", entry.name));
            write_png(&path, size, size, rgba)?;
            println!("wrote {}", path.display());
        }
        println!("  {}: {stats}, {:.0?}", entry.name, t0.elapsed());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Interactive window
// ---------------------------------------------------------------------------

struct GalleryApp {
    render_state: Option<egui_wgpu::RenderState>,
    entries: Vec<Entry>,
    selected: usize,
    camera: OrbitalCamera,
    schematic: SchematicRenderer,
    offscreen: OffscreenRenderer,
    style: SchematicStyle,
    preset: PalettePreset,
    outline: bool,
    use_units: bool,
    revision: u64,
    error: Option<String>,
    /// Where "Export PNGs" writes, and its last result.
    export_dir: String,
    export_requested: bool,
    export_status: Option<String>,
}

impl GalleryApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let entries = load_entries();
        let camera = frame_camera(&entries[0].molecule, 1.0, 0.0);
        let mut offscreen = OffscreenRenderer::new();
        offscreen.set_render_style(RenderStyle::BallStick);
        Self {
            render_state: cc.wgpu_render_state.clone(),
            entries,
            selected: 0,
            camera,
            schematic: SchematicRenderer::new(),
            offscreen,
            style: SchematicStyle::default(),
            preset: PalettePreset::Light,
            outline: false,
            use_units: false,
            revision: 1,
            error: None,
            export_dir: "schematic_export".to_string(),
            export_requested: false,
            export_status: None,
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Molecule");
        let mut selected = self.selected;
        for (i, entry) in self.entries.iter().enumerate() {
            ui.selectable_value(&mut selected, i, &entry.name);
        }
        if selected != self.selected {
            self.selected = selected;
            self.revision += 1;
            self.camera = frame_camera(&self.entries[selected].molecule, self.camera.aspect, 0.0);
        }
        if ui.button("Reset view (face-on)").clicked() {
            self.camera = frame_camera(
                &self.entries[self.selected].molecule,
                self.camera.aspect,
                0.0,
            );
        }
        ui.separator();
        ui.heading("Schematic style");
        let s = &mut self.style;
        let mut preset = self.preset;
        egui::ComboBox::from_label("Palette")
            .selected_text(preset.name())
            .show_ui(ui, |ui| {
                for p in PalettePreset::ALL {
                    ui.selectable_value(&mut preset, p, p.name());
                }
            });
        if preset != self.preset {
            self.preset = preset;
            s.palette = preset.palette();
        }
        ui.add(egui::Slider::new(&mut s.halo_px, 0.0..=6.0).text("gap halo px"));
        ui.add(egui::Slider::new(&mut s.shading, 0.0..=1.0).text("shading"));
        ui.add(egui::Slider::new(&mut s.skeleton.gap, 0.0..=0.06).text("gap (nm)"));
        ui.horizontal(|ui| {
            ui.label("Rings:");
            for (mode, label) in RING_MODES {
                ui.selectable_value(&mut s.skeleton.ring_mode, mode, label);
            }
        });
        ui.add(
            egui::Slider::new(&mut s.skeleton.stroke_radius, 0.02..=0.09)
                .text("stroke radius (nm)"),
        );
        ui.add(egui::Slider::new(&mut s.skeleton.polar_scale, 1.0..=2.0).text("polar × stroke"));
        ui.add(egui::Slider::new(&mut s.skeleton.atoms_per_bead, 1..=5).text("atoms / capsule"));
        ui.horizontal(|ui| {
            ui.label("Units:");
            ui.selectable_value(&mut s.unit_coloring, UnitColoring::Off, "off");
            ui.selectable_value(&mut s.unit_coloring, UnitColoring::Components, "components");
            ui.selectable_value(
                &mut s.unit_coloring,
                UnitColoring::AtomColors,
                "atom colours",
            );
        });
        ui.checkbox(&mut self.use_units, "feed .units as atom colours");
        ui.checkbox(&mut self.outline, "outline (editorial)");
        if ui.button("Default style").clicked() {
            *s = SchematicStyle::with_preset(self.preset);
        }
        ui.separator();
        ui.heading("Export (always transparent)");
        ui.horizontal(|ui| {
            ui.label("Folder:");
            ui.text_edit_singleline(&mut self.export_dir);
        });
        if ui.button("Export PNGs at 2× the view").clicked() {
            self.export_requested = true;
        }
        if let Some(status) = &self.export_status {
            ui.label(status);
        }
        ui.separator();
        let sk = self.schematic.skeleton();
        ui.label(format!(
            "{} primitives, {} units",
            sk.primitives.len(),
            sk.unit_count
        ));
        if let Some(err) = &self.error {
            ui.colored_label(egui::Color32::RED, err);
        }
    }

    fn views(&mut self, ui: &mut egui::Ui) {
        let Some(rs) = self.render_state.clone() else {
            ui.label("wgpu backend unavailable");
            return;
        };
        self.schematic.set_style(self.style);
        self.schematic.set_outline(self.outline.then_some(Outline {
            width_px: 1.5 * ui.ctx().pixels_per_point(),
            color: self.style.palette.ink,
        }));

        let avail = ui.available_size();
        let half = egui::vec2((avail.x - 8.0) * 0.5, avail.y).max(egui::vec2(16.0, 16.0));
        let ppp = ui.ctx().pixels_per_point();
        let (w, h) = ((half.x * ppp) as u32, (half.y * ppp) as u32);
        self.camera.set_aspect(w as f32 / h as f32);

        let entry = &self.entries[self.selected];
        let colors = if self.use_units {
            entry.unit_colors.as_deref()
        } else {
            None
        };
        let revision = self.revision * 2 + u64::from(colors.is_some());
        // Both panels on the palette's background, so they compare fairly.
        let bg = self.style.palette.contrast_background();
        let clear = [bg[0], bg[1], bg[2], 1.0];
        let frame = frame_state(&entry.molecule, &self.camera, clear, colors, revision);

        // Export first: it resizes the targets, and the on-screen draw below
        // puts them back.
        if std::mem::take(&mut self.export_requested) {
            let (ew, eh) = (w * 2, h * 2);
            let dir = PathBuf::from(&self.export_dir);
            let outline = self.schematic.outline();
            if let Some(o) = outline {
                self.schematic.set_outline(Some(Outline {
                    width_px: o.width_px * 2.0,
                    ..o
                }));
            }
            let result = (|| -> Result<String, String> {
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let image = self.schematic.export_image(&rs, &frame, ew, eh)?;
                let a = dir.join(format!("{}_schematic.png", entry.name));
                write_png(&a, ew, eh, &image.rgba)?;
                let transparent =
                    frame_state(&entry.molecule, &self.camera, TRANSPARENT, colors, revision);
                let rgba = render_to_rgba(&mut self.offscreen, &rs, &transparent, ew, eh)?;
                let b = dir.join(format!("{}_offscreen.png", entry.name));
                write_png(&b, ew, eh, &rgba)?;
                Ok(format!("wrote {} and {}", a.display(), b.display()))
            })();
            self.schematic.set_outline(outline);
            self.export_status = Some(result.unwrap_or_else(|e| format!("export failed: {e}")));
        }

        let mut result = Ok(());
        let mut ids = [None, None];
        for (k, renderer) in [
            &mut self.schematic as &mut dyn DynRender,
            &mut self.offscreen,
        ]
        .into_iter()
        .enumerate()
        {
            result = result.and_then(|()| renderer.draw(&rs, &frame, w, h));
            ids[k] = renderer.texture();
        }
        self.error = result.err();

        let mut responses = Vec::new();
        ui.horizontal(|ui| {
            for id in ids {
                let (rect, response) = ui.allocate_exact_size(half, egui::Sense::click_and_drag());
                if let Some(id) = id {
                    ui.painter().image(
                        id,
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                }
                responses.push(response);
            }
        });
        let ctx = ui.ctx().clone();
        for response in responses {
            if response.hovered() {
                let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > f32::EPSILON {
                    self.camera.dolly(scroll * 0.004 * self.camera.radius);
                }
            }
            let delta = response.drag_delta();
            let shift = ctx.input(|i| i.modifiers.shift);
            if response.dragged_by(egui::PointerButton::Primary) && !shift {
                self.camera.orbit(delta.x * 0.005, delta.y * 0.005);
            } else if response.dragged() {
                self.camera
                    .pan(lin_alg::f32::Vec2::new(delta.x * 0.01, delta.y * 0.01));
            }
        }
    }
}

/// Object-safe shim so both renderers go through one loop. Each call lands on
/// the `MoleculeRenderer` trait.
trait DynRender {
    fn draw(
        &mut self,
        rs: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
        w: u32,
        h: u32,
    ) -> Result<(), String>;
    fn texture(&self) -> Option<egui::TextureId>;
}

impl<R: MoleculeRenderer> DynRender for R {
    fn draw(
        &mut self,
        rs: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
        w: u32,
        h: u32,
    ) -> Result<(), String> {
        self.ensure_resources(rs, w.max(1), h.max(1))?;
        self.render_frame_with_state(rs, frame)
    }

    fn texture(&self) -> Option<egui::TextureId> {
        self.texture_id()
    }
}

impl eframe::App for GalleryApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::left("controls")
            .resizable(false)
            .show(ui, |ui| self.controls(ui));
        egui::CentralPanel::default().show(ui, |ui| {
            ui.label("Left: SchematicRenderer   Right: OffscreenRenderer (Ball & Stick) — same RenderFrameState, same camera");
            self.views(ui);
        });
    }

    fn on_exit(&mut self) {
        if let Some(rs) = &self.render_state {
            self.schematic.free_egui_texture(rs);
            self.offscreen.free_egui_texture(rs);
        }
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    if let Some(dir) = value("--export") {
        let size = value("--size").and_then(|s| s.parse().ok()).unwrap_or(1400);
        let ss = value("--ss").and_then(|s| s.parse().ok()).unwrap_or(3);
        return export(Path::new(&dir), size, ss, value("--only").as_deref());
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([1500.0, 820.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Schematic renderer gallery",
        options,
        Box::new(|cc| Ok(Box::new(GalleryApp::new(cc)))),
    )
    .map_err(|e| e.to_string())
}
