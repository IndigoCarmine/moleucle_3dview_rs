//! Hand-drawn molecule styles: graphite pencil, coloured pencil, technical
//! pen stippling, crosshatched ink and alcohol marker.
//!
//! ```text
//! cargo run --example sketch_gallery                    # interactive window
//! cargo run --example sketch_gallery -- --export <dir>  # every style x molecule to PNG at 3x
//! cargo run --example sketch_gallery -- --bench         # frame times, still vs moving
//! ```
//!
//! The molecules are read from `examples/data/` (caffeine, BTA monomer,
//! TPP with its `tpp.units` colouring, the six-arm rosette).

use eframe::egui;
use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::camera::Camera;
use moleucle_3dview_rs::{
    default_color_fn, vdw_radius, Atom, Bond, Element, ImageExportRequest,
    InteractiveMoleculeViewport, Molecule, MoleculeRenderer, OrbitalCamera, RenderFrameState,
    RenderStyle, SketchBackground, SketchRenderer, SketchStyle,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

// --- samples -----------------------------------------------------------------

struct Sample {
    name: String,
    molecule: Molecule,
    /// Per-atom unit colours (from a `.units` file), if any.
    unit_colors: Option<Vec<[f32; 4]>>,
}

/// Unit colours chosen to read well as pencil, ink and marker.
const UNIT_COLORS: [[f32; 4]; 6] = [
    [0.36, 0.55, 0.72, 1.0],
    [0.86, 0.52, 0.28, 1.0],
    [0.40, 0.66, 0.42, 1.0],
    [0.66, 0.42, 0.70, 1.0],
    [0.80, 0.68, 0.30, 1.0],
    [0.40, 0.68, 0.70, 1.0],
];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("data")
}

fn load_samples() -> Vec<Sample> {
    let dir = data_dir();
    let mut out = Vec::new();
    for name in ["rosette", "caffeine", "bta_monomer", "tpp"] {
        let path = dir.join(format!("{name}.mol2"));
        let molecule = match Molecule::load(&path) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipping {}: {e}", path.display());
                continue;
            }
        };
        let unit_colors = std::fs::read_to_string(dir.join(format!("{name}.units")))
            .ok()
            .map(|text| {
                text.lines()
                    .filter_map(|l| l.trim().parse::<usize>().ok())
                    .map(|u| UNIT_COLORS[u % UNIT_COLORS.len()])
                    .collect::<Vec<_>>()
            })
            .filter(|c| c.len() == molecule.atoms.len());
        out.push(Sample {
            name: name.to_string(),
            molecule,
            unit_colors,
        });
    }
    out
}

/// About 55k atoms: the rosette tiled on a 5 x 5 x 5 lattice.
fn big_sample(rosette: &Molecule) -> Sample {
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    let n = rosette.atoms.len();
    let spacing = 4.6;
    let mut copy = 0;
    for i in 0..5 {
        for j in 0..5 {
            for k in 0..5 {
                let offset = Vec3::new(i as f32 * spacing, j as f32 * spacing, k as f32 * 1.6);
                for atom in &rosette.atoms {
                    atoms.push(Atom::new(
                        atom.position + offset,
                        Element::new(&atom.element),
                    ));
                }
                for bond in &rosette.bonds {
                    let (a, b) = bond.endpoints();
                    bonds.push(Bond::new(a + copy * n, b + copy * n, bond.order));
                }
                copy += 1;
            }
        }
    }
    Sample {
        name: "rosette_x125".to_string(),
        molecule: Molecule::from_atoms_bonds(atoms, bonds),
        unit_colors: None,
    }
}

// --- representation ------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Representation {
    /// Balls at 0.75 x van der Waals: space filling but still readable,
    /// like the reference sheet.
    Balls,
    SpaceFilling,
    BallStick,
    Licorice,
    Circles,
}

impl Representation {
    const ALL: [Representation; 5] = [
        Representation::Balls,
        Representation::SpaceFilling,
        Representation::BallStick,
        Representation::Licorice,
        Representation::Circles,
    ];

    fn label(self) -> &'static str {
        match self {
            Representation::Balls => "Balls (0.75 vdW)",
            Representation::SpaceFilling => "Space filling",
            Representation::BallStick => "Ball & stick",
            Representation::Licorice => "Licorice",
            Representation::Circles => "Circles (0.5 vdW)",
        }
    }

    fn render_style(self) -> RenderStyle {
        match self {
            Representation::Balls | Representation::SpaceFilling => RenderStyle::BallOnly,
            Representation::BallStick => RenderStyle::BallStick,
            Representation::Licorice => RenderStyle::Wireframe,
            Representation::Circles => RenderStyle::Circles,
        }
    }

    fn radii(self, molecule: &Molecule) -> Option<Vec<f32>> {
        match self {
            Representation::Balls => Some(
                molecule
                    .atoms
                    .iter()
                    .map(|a| 0.75 * vdw_radius(&a.element))
                    .collect(),
            ),
            _ => None,
        }
    }
}

fn framing_camera(molecule: &Molecule, aspect: f32) -> OrbitalCamera {
    let fit = if aspect < 1.0 { 1.0 / aspect } else { 1.0 };
    let mut camera = OrbitalCamera {
        center: molecule.center(),
        radius: (molecule.radius() + 0.2) * 2.5 * fit,
        ..Default::default()
    };
    camera.set_aspect(aspect);
    camera
}

#[allow(clippy::too_many_arguments)]
fn frame_for<'a>(
    molecule: &'a Molecule,
    camera: &OrbitalCamera,
    representation: Representation,
    radii: Option<&'a [f32]>,
    colors: Option<&'a [[f32; 4]]>,
    revision: u64,
    clear: [f32; 4],
    low_mode: bool,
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
        representation.render_style(),
        16,
        low_mode,
        1.0,
    )
    .with_geometry_revision(revision)
    .with_atom_attrs(radii, colors)
    .with_clear_color(clear)
}

// --- offline rendering ----------------------------------------------------------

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

/// Box-filter premultiplied RGBA down by `factor` and return straight alpha.
fn downsample(src: &[u8], width: u32, height: u32, factor: u32) -> (u32, u32, Vec<u8>) {
    let (w, h) = (width / factor, height / factor);
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    let n = (factor * factor) as f32;
    for oy in 0..h {
        for ox in 0..w {
            let mut acc = [0.0f32; 4];
            for dy in 0..factor {
                for dx in 0..factor {
                    let i = (((oy * factor + dy) * width + ox * factor + dx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += src[i + c] as f32;
                    }
                }
            }
            let a = acc[3] / n;
            for channel in &acc[..3] {
                let v = if a > 0.0 { channel / n * 255.0 / a } else { 0.0 };
                out.push(v.round().clamp(0.0, 255.0) as u8);
            }
            out.push(a.round().clamp(0.0, 255.0) as u8);
        }
    }
    (w, h, out)
}

fn save_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())
}

/// Render `sample` the way it looks on a `width` x `height` screen, at
/// `magnify` times that resolution (supersampled `ss` times), and save it.
#[allow(clippy::too_many_arguments)]
fn export_direct(
    state: &egui_wgpu::RenderState,
    renderer: &mut SketchRenderer,
    sample: &Sample,
    camera: &OrbitalCamera,
    representation: Representation,
    (width, height): (u32, u32),
    magnify: u32,
    ss: u32,
    path: &Path,
) -> Result<f32, String> {
    let (rw, rh) = (width * magnify * ss, height * magnify * ss);
    renderer.set_pixel_scale((magnify * ss) as f32);
    renderer.set_render_style(representation.render_style());
    renderer.ensure_resources(state, rw, rh)?;
    let radii = representation.radii(&sample.molecule);
    let clear = if renderer.background() == SketchBackground::Transparent {
        [1.0, 1.0, 1.0, 0.0]
    } else {
        [1.0, 1.0, 1.0, 1.0]
    };
    let frame = frame_for(
        &sample.molecule,
        camera,
        representation,
        radii.as_deref(),
        sample.unit_colors.as_deref(),
        1,
        clear,
        false,
    );
    let started = Instant::now();
    renderer.render_frame_with_state(state, &frame)?;
    let rgba = renderer.read_rgba(state)?;
    let ms = started.elapsed().as_secs_f32() * 1000.0;
    let (w, h, out) = downsample(&rgba, rw, rh, ss);
    save_png(path, w, h, &out)?;
    renderer.set_pixel_scale(1.0);
    Ok(ms)
}

fn run_export(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let state = headless_render_state()?;
    let samples = load_samples();
    let screen = (800u32, 600u32);
    for sample in &samples {
        let camera = framing_camera(&sample.molecule, screen.0 as f32 / screen.1 as f32);
        for style in SketchStyle::ALL {
            let mut renderer = SketchRenderer::with_style(style);
            let path = dir.join(format!("{}_{}.png", sample.name, style.slug()));
            let ms = export_direct(
                &state,
                &mut renderer,
                sample,
                &camera,
                Representation::Balls,
                screen,
                3,
                2,
                &path,
            )?;
            println!("{} ({ms:.0} ms)", path.display());
        }
    }

    // Extras on the rosette: other representations, backgrounds, the same
    // drawing at 1x (to compare with 3x) and orbited views (to check that the
    // marks travel with the atoms).
    if let Some(rosette) = samples.iter().find(|s| s.name == "rosette") {
        let camera = framing_camera(&rosette.molecule, 4.0 / 3.0);
        let mut renderer = SketchRenderer::with_style(SketchStyle::ColoredPencil);
        export_direct(
            &state,
            &mut renderer,
            rosette,
            &camera,
            Representation::BallStick,
            screen,
            3,
            2,
            &dir.join("rosette_colored_pencil_ballstick.png"),
        )?;
        let mut renderer = SketchRenderer::with_style(SketchStyle::CrosshatchInk);
        export_direct(
            &state,
            &mut renderer,
            rosette,
            &camera,
            Representation::Licorice,
            screen,
            3,
            2,
            &dir.join("rosette_crosshatch_licorice.png"),
        )?;
        let mut renderer = SketchRenderer::with_style(SketchStyle::AlcoholMarker);
        renderer.set_background(SketchBackground::Transparent);
        export_direct(
            &state,
            &mut renderer,
            rosette,
            &camera,
            Representation::Balls,
            screen,
            3,
            2,
            &dir.join("rosette_marker_transparent.png"),
        )?;
        for style in SketchStyle::ALL {
            let mut renderer = SketchRenderer::with_style(style);
            export_direct(
                &state,
                &mut renderer,
                rosette,
                &camera,
                Representation::Balls,
                screen,
                1,
                2,
                &dir.join(format!("rosette_{}_1x.png", style.slug())),
            )?;
        }
        // Close-up camera orbiting in two steps.
        for (step, angle) in [0.0f32, 0.15, 0.30].iter().enumerate() {
            let mut cam = framing_camera(&rosette.molecule, 1.0);
            cam.radius *= 0.32;
            cam.orbit(*angle, 0.0);
            for style in [
                SketchStyle::GraphitePencil,
                SketchStyle::TechnicalPen,
                SketchStyle::CrosshatchInk,
            ] {
                let mut renderer = SketchRenderer::with_style(style);
                export_direct(
                    &state,
                    &mut renderer,
                    rosette,
                    &cam,
                    Representation::Balls,
                    (500, 500),
                    1,
                    2,
                    &dir.join(format!("orbit_{}_{step}.png", style.slug())),
                )?;
            }
        }
    }

    // The same export through InteractiveMoleculeViewport::render_image,
    // which scales the drawing through the trait's outline width.
    if let Some(caffeine) = samples.iter().find(|s| s.name == "caffeine") {
        let mut viewport = InteractiveMoleculeViewport::with_renderer(SketchRenderer::with_style(
            SketchStyle::CrosshatchInk,
        ));
        viewport.set_molecule(caffeine.molecule.clone());
        viewport.focus_on_molecule_center();
        viewport.set_render_style(RenderStyle::BallStick);
        // Pretend the on-screen view is 800 x 600.
        viewport.renderer_mut().ensure_resources(&state, 800, 600)?;
        let image = viewport.render_image(
            &state,
            &ImageExportRequest {
                width: 2400,
                height: 1800,
                clear_color: [1.0, 1.0, 1.0, 1.0],
                supersample: 2,
                ..Default::default()
            },
        )?;
        let path = dir.join("caffeine_crosshatch_viewport_export.png");
        save_png(&path, image.width, image.height, &image.rgba)?;
        println!("{}", path.display());
    }
    Ok(())
}

fn run_bench() -> Result<(), String> {
    let state = headless_render_state()?;
    let samples = load_samples();
    let Some(rosette) = samples.iter().find(|s| s.name == "rosette") else {
        return Err("rosette.mol2 not found".to_string());
    };
    let big = big_sample(&rosette.molecule);
    let (w, h) = (1280u32, 800u32);
    println!("frame times at {w}x{h} (GPU-complete, median of 30)");
    for sample in [rosette, &big] {
        for representation in [Representation::Balls, Representation::BallStick] {
            for style in SketchStyle::ALL {
                let mut renderer = SketchRenderer::with_style(style);
                renderer.set_render_style(representation.render_style());
                renderer.ensure_resources(&state, w, h)?;
                let radii = representation.radii(&sample.molecule);
                let mut camera = framing_camera(&sample.molecule, w as f32 / h as f32);
                let time = |renderer: &mut SketchRenderer, camera: &OrbitalCamera, moving: bool| {
                    let frame = frame_for(
                        &sample.molecule,
                        camera,
                        representation,
                        radii.as_deref(),
                        sample.unit_colors.as_deref(),
                        7,
                        [1.0; 4],
                        moving && renderer.is_low_mode(),
                    );
                    let t = Instant::now();
                    renderer.render_frame_with_state(&state, &frame).unwrap();
                    state
                        .device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .unwrap();
                    t.elapsed().as_secs_f32() * 1000.0
                };
                // Warm up (pipeline creation, first upload).
                for _ in 0..3 {
                    time(&mut renderer, &camera, false);
                }
                let mut still: Vec<f32> = (0..30)
                    .map(|_| time(&mut renderer, &camera, false))
                    .collect();
                let mut moving: Vec<f32> = (0..30)
                    .map(|_| {
                        camera.orbit(0.02, 0.01);
                        time(&mut renderer, &camera, true)
                    })
                    .collect();
                still.sort_by(f32::total_cmp);
                moving.sort_by(f32::total_cmp);
                println!(
                    "{:>13} {:>6} atoms {:<18} {:<24} still {:6.2} ms   moving {:6.2} ms",
                    sample.name,
                    sample.molecule.atoms.len(),
                    representation.label(),
                    style.label(),
                    still[15],
                    moving[15]
                );
            }
        }
    }
    Ok(())
}

// --- interactive app ---------------------------------------------------------------

struct GalleryApp {
    render_state: Option<egui_wgpu::RenderState>,
    samples: Vec<Sample>,
    current: usize,
    style: SketchStyle,
    background: SketchBackground,
    representation: Representation,
    outline: bool,
    units: bool,
    compare: bool,
    viewport: InteractiveMoleculeViewport<SketchRenderer>,
    grid: Vec<SketchRenderer>,
    grid_camera: OrbitalCamera,
    grid_radii: Option<Vec<f32>>,
    revision: u64,
    status: String,
}

impl GalleryApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut app = Self {
            render_state: cc.wgpu_render_state.clone(),
            samples: load_samples(),
            current: 0,
            style: SketchStyle::GraphitePencil,
            background: SketchBackground::Paper,
            representation: Representation::Balls,
            outline: true,
            units: true,
            compare: false,
            viewport: InteractiveMoleculeViewport::with_renderer(SketchRenderer::new()),
            grid: SketchStyle::ALL
                .iter()
                .map(|s| SketchRenderer::with_style(*s))
                .collect(),
            grid_camera: OrbitalCamera::default(),
            grid_radii: None,
            revision: 100,
            status: String::new(),
        };
        app.load_current();
        app
    }

    fn load_current(&mut self) {
        let Some(sample) = self.samples.get(self.current) else {
            return;
        };
        self.viewport.set_molecule(sample.molecule.clone());
        self.viewport.focus_on_molecule_center();
        self.grid_camera = framing_camera(&sample.molecule, 4.0 / 3.0);
        self.apply_settings();
    }

    fn apply_settings(&mut self) {
        let Some(sample) = self.samples.get(self.current) else {
            return;
        };
        let radii = self.representation.radii(&sample.molecule);
        let colors = if self.units {
            sample.unit_colors.clone()
        } else {
            None
        };
        self.viewport.set_atom_radii(radii.clone());
        self.viewport.set_atom_colors(colors);
        self.viewport
            .set_render_style(self.representation.render_style());
        let r = self.viewport.renderer_mut();
        r.set_style(self.style);
        r.set_background(self.background);
        r.set_outline_enabled(self.outline);
        for g in &mut self.grid {
            g.set_background(self.background);
            g.set_outline_enabled(self.outline);
            g.set_render_style(self.representation.render_style());
        }
        self.grid_radii = radii;
        self.revision += 1;
    }

    fn export_view(&mut self) {
        let Some(state) = self.render_state.clone() else {
            return;
        };
        let (w, h) = self.viewport.viewport_size();
        let clear = if self.background == SketchBackground::Transparent {
            [1.0, 1.0, 1.0, 0.0]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        let request = ImageExportRequest {
            width: w.max(1) * 3,
            height: h.max(1) * 3,
            clear_color: clear,
            supersample: 2,
            ..Default::default()
        };
        let name = format!(
            "sketch_{}_{}.png",
            self.samples[self.current].name,
            self.style.slug()
        );
        let path = std::env::temp_dir().join(name);
        self.status = match self
            .viewport
            .render_image(&state, &request)
            .and_then(|img| save_png(&path, img.width, img.height, &img.rgba))
        {
            Ok(()) => format!("saved {}", path.display()),
            Err(e) => format!("export failed: {e}"),
        };
    }

    fn show_grid(&mut self, ui: &mut egui::Ui, state: &egui_wgpu::RenderState) {
        let Some(sample) = self.samples.get(self.current) else {
            return;
        };
        let avail = ui.available_size();
        let cols = 3;
        let rows = 2;
        let cell = egui::vec2(avail.x / cols as f32 - 6.0, avail.y / rows as f32 - 22.0);
        let (cw, ch) = (cell.x.max(16.0) as u32, cell.y.max(16.0) as u32);
        self.grid_camera.set_aspect(cw as f32 / ch as f32);
        let colors = if self.units {
            sample.unit_colors.as_deref()
        } else {
            None
        };
        let mut refine = false;
        let mut drag = egui::Vec2::ZERO;
        let mut scroll = 0.0;
        egui::Grid::new("styles")
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                for (i, renderer) in self.grid.iter_mut().enumerate() {
                    ui.vertical(|ui| {
                        ui.label(renderer.style().label());
                        if renderer.ensure_resources(state, cw, ch).is_err() {
                            return;
                        }
                        let frame = frame_for(
                            &sample.molecule,
                            &self.grid_camera,
                            self.representation,
                            self.grid_radii.as_deref(),
                            colors,
                            self.revision,
                            [1.0, 1.0, 1.0, 1.0],
                            renderer.is_low_mode(),
                        );
                        if renderer.render_frame_with_state(state, &frame).is_ok() {
                            if let Some(tex) = renderer.texture_id() {
                                let response = ui.add(
                                    egui::Image::from_texture(egui::load::SizedTexture::new(
                                        tex, cell,
                                    ))
                                    .sense(egui::Sense::drag()),
                                );
                                if response.dragged() {
                                    drag += response.drag_delta();
                                }
                                if response.hovered() {
                                    scroll += ui.input(|inp| inp.smooth_scroll_delta.y);
                                }
                            }
                        }
                        refine |= renderer.wants_refinement();
                    });
                    if i % cols == cols - 1 {
                        ui.end_row();
                    }
                }
            });
        if drag != egui::Vec2::ZERO {
            self.grid_camera.orbit(drag.x * 0.005, drag.y * 0.005);
        }
        if scroll.abs() > 0.0 {
            self.grid_camera.dolly(scroll * 0.01);
        }
        if refine || drag != egui::Vec2::ZERO || scroll.abs() > 0.0 {
            ui.ctx().request_repaint();
        }
    }
}

impl eframe::App for GalleryApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let mut changed = false;
        let mut reload = false;
        egui::Panel::left("controls")
            .default_size(240.0)
            .show(ui, |ui| {
                ui.heading("Sketch gallery");
                egui::ComboBox::from_label("Molecule")
                    .selected_text(
                        self.samples
                            .get(self.current)
                            .map_or("-", |s| s.name.as_str()),
                    )
                    .show_ui(ui, |ui| {
                        for (i, s) in self.samples.iter().enumerate() {
                            reload |= ui.selectable_value(&mut self.current, i, &s.name).changed();
                        }
                    });
                egui::ComboBox::from_label("Style")
                    .selected_text(self.style.label())
                    .show_ui(ui, |ui| {
                        for s in SketchStyle::ALL {
                            changed |= ui.selectable_value(&mut self.style, s, s.label()).changed();
                        }
                    });
                egui::ComboBox::from_label("Atoms")
                    .selected_text(self.representation.label())
                    .show_ui(ui, |ui| {
                        for r in Representation::ALL {
                            changed |= ui
                                .selectable_value(&mut self.representation, r, r.label())
                                .changed();
                        }
                    });
                egui::ComboBox::from_label("Background")
                    .selected_text(self.background.label())
                    .show_ui(ui, |ui| {
                        for b in SketchBackground::ALL {
                            changed |= ui
                                .selectable_value(&mut self.background, b, b.label())
                                .changed();
                        }
                    });
                changed |= ui.checkbox(&mut self.outline, "Outline").changed();
                changed |= ui
                    .checkbox(&mut self.units, "Unit colours (.units)")
                    .changed();
                ui.checkbox(&mut self.compare, "Compare all styles");
                ui.separator();
                if !self.compare && ui.button("Export view at 3x").clicked() {
                    self.export_view();
                }
                let info = if self.compare {
                    self.grid[0].last_frame()
                } else {
                    self.viewport.renderer().last_frame()
                };
                ui.label(format!(
                    "{} primitives, CPU {:.2} ms{}",
                    info.primitives,
                    info.cpu_ms,
                    if info.draft { " (draft)" } else { "" }
                ));
                ui.label(&self.status);
                ui.separator();
                ui.small("Drag to orbit, shift-drag to pan, scroll to zoom.");
            });
        if reload {
            self.load_current();
        } else if changed {
            self.apply_settings();
        }

        egui::CentralPanel::default().show(ui, |ui| {
            let Some(state) = self.render_state.clone() else {
                ui.label("This example needs the wgpu backend.");
                return;
            };
            if self.compare {
                self.show_grid(ui, &state);
            } else if let Err(e) = self.viewport.show(ui, &state) {
                ui.colored_label(egui::Color32::RED, e);
            }
        });
    }

    fn on_exit(&mut self) {
        if let Some(state) = &self.render_state {
            self.viewport.free_egui_texture(state);
            for g in &mut self.grid {
                g.free_egui_texture(state);
            }
        }
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--export") {
        let dir = args
            .get(i + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("sketch_png"));
        if let Err(e) = run_export(&dir) {
            eprintln!("export failed: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.iter().any(|a| a == "--bench") {
        if let Err(e) = run_bench() {
            eprintln!("bench failed: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([1360.0, 860.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Sketch gallery",
        options,
        Box::new(|cc| Ok(Box::new(GalleryApp::new(cc)))),
    )
}
