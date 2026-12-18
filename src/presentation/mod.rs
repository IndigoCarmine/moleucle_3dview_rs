//! A presentation-quality renderer, independent of [`crate::OffscreenRenderer`].
//!
//! [`PresentationRenderer`] trades speed for looks: it shares no pipelines,
//! shaders or targets with the interactive renderer (whose speed is therefore
//! untouched) and implements the same [`MoleculeRenderer`] trait, so it drops
//! into [`crate::InteractiveMoleculeViewport::with_renderer`] or any host
//! written against the trait.
//!
//! # Pipeline
//!
//! 1. **Geometry** at `ssaa`× the output size, in linear light, into an
//!    `Rgba16Float` colour target plus a sampleable `Depth32Float` and an
//!    `R32Uint` object-id target. Atoms are ray-traced sphere impostors in
//!    every style; bonds are ray-traced cylinders split at the midpoint into
//!    the two atom colours. Both write their exact per-pixel depth. Overlays
//!    ([`AdditionalRender`] scenes) are drawn too. Glass looks draw the
//!    molecule with weighted-blended order-independent transparency (and,
//!    only when they have ink lines, its nearest surface into the depth
//!    target afterwards, for the lines).
//!    With per-atom styles ([`crate::RenderFrameState::atom_styles`]) each
//!    atom takes the preset its mode maps to
//!    ([`PresentationStyle::from_atom_mode`]) and each bond half its atom's;
//!    translucent atoms and halves are drawn after everything opaque, back to
//!    front, writing neither depth nor ids (glass: order-independent as
//!    always).
//! 2. **SSAO** from depth alone (normals reconstructed from depth) at half the
//!    internal resolution, then a depth-aware separable blur. On backdrop
//!    pixels the same pass computes the soft backdrop shadow some looks use.
//! 3. **Composite**: AO, glass resolve, ink lines (depth discontinuities, plus
//!    per-atom edges for the Editorial look; width in output pixels), depth
//!    cue, background, then the supersampling box filter and linear → sRGB
//!    into the `Rgba8Unorm` texture egui shows (premultiplied, gamma-encoded —
//!    the same contract as `OffscreenRenderer`).
//!
//! # Speed
//!
//! While the camera moves (same output size, different view) frames drop to
//! no supersampling and half the AO samples; the next still frame is full
//! quality again ([`MoleculeRenderer::wants_refinement`] asks the host for
//! it). Above [`SSAA_ATOM_LIMIT`] atoms, or when the supersampled target would
//! not fit the device, supersampling is turned off.

mod gpu;

use crate::additional_render::AdditionalRender;
use crate::atom_radii::vdw_radius;
use crate::atom_style::{atom_style_at, order_back_to_front, AtomMode, DepthItem, DepthRun};
use crate::frame_state::RenderFrameState;
use crate::look::{dimensions, srgb_to_linear, Look, Material, SilhouetteMode};
use crate::offscreen_renderer::{Outline, RenderStyle};
use crate::renderer::MoleculeRenderer;
use crate::scene_types::Scene;
use egui::TextureId;
use egui_wgpu::wgpu;
use gpu::{
    BondInstance, Globals, Gpu, ImageUniform, MeshVertex, PostUniform, SphereInstance, Targets,
};
use lin_alg::f32::Vec3;

/// Above this many atoms, still frames are not supersampled.
pub const SSAA_ATOM_LIMIT: usize = 50_000;

/// Largest internal (supersampled) target, in pixels, before supersampling is
/// reduced.
const MAX_INTERNAL_PIXELS: u64 = 40_000_000;

/// The atom/bond geometry presets. Dimensions are fixed (see
/// [`crate::look::dimensions`]); they are presets, not knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PresentationStyle {
    /// Atoms at a quarter of their van der Waals radius, 0.14 Å sticks.
    #[default]
    BallAndStick,
    /// Atoms and bonds the same 0.2 Å radius: smooth tubes.
    Licorice,
    /// Space-filling van der Waals spheres.
    Spheres,
}

impl PresentationStyle {
    pub const ALL: [PresentationStyle; 3] = [Self::BallAndStick, Self::Licorice, Self::Spheres];

    pub fn label(self) -> &'static str {
        match self {
            Self::BallAndStick => "Ball & Stick",
            Self::Licorice => "Licorice",
            Self::Spheres => "Spheres",
        }
    }

    /// The presentation style standing in for one of the interactive
    /// renderer's styles. (The withdrawn `BallOnly` still names the spheres
    /// style here; this renderer draws it itself.)
    #[allow(deprecated)]
    pub fn from_render_style(style: RenderStyle) -> Self {
        match style {
            RenderStyle::BallStick | RenderStyle::Circles => Self::BallAndStick,
            RenderStyle::BallOnly => Self::Spheres,
            RenderStyle::Wireframe => Self::Licorice,
        }
    }

    /// The interactive renderer's closest style.
    #[allow(deprecated)]
    pub fn to_render_style(self) -> RenderStyle {
        match self {
            Self::BallAndStick => RenderStyle::BallStick,
            Self::Licorice => RenderStyle::Wireframe,
            Self::Spheres => RenderStyle::BallOnly,
        }
    }

    fn has_bonds(self) -> bool {
        !matches!(self, Self::Spheres)
    }

    /// The preset a per-atom [`AtomMode`] draws its atom in: ball & stick,
    /// van der Waals spheres, and licorice for wireframe (as
    /// [`Self::from_render_style`] maps the global styles).
    pub fn from_atom_mode(mode: AtomMode) -> Self {
        match mode {
            AtomMode::BallStick => Self::BallAndStick,
            AtomMode::Spheres => Self::Spheres,
            AtomMode::Wireframe => Self::Licorice,
        }
    }
}

/// Most draw calls the translucent part of a per-atom frame may take per
/// periodic image (see [`order_back_to_front`]).
const MAX_TRANSLUCENT_RUNS: usize = 512;

/// The pipeline a translucent per-atom primitive is drawn with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TranslucentKind {
    Bond,
    Sphere,
}

/// Which quality the next frames render at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quality {
    /// Reduced while the camera moves, full when still (the default).
    #[default]
    Auto,
    /// Always full quality (exports, benchmarks).
    Full,
    /// Always the reduced interaction quality (benchmarks).
    Interactive,
}

/// What the last frame rendered at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameInfo {
    /// Supersampling factor actually used.
    pub ssaa: u32,
    /// Whether it was a reduced-quality interaction frame.
    pub interactive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CacheKey {
    revision: u64,
    style: PresentationStyle,
    palette: crate::look::Palette,
    glass: bool,
    theme_colors: bool,
    per_atom: bool,
}

#[derive(Default)]
struct OverlayBatch {
    scene: Scene,
    vertices: Vec<MeshVertex>,
    spheres: Vec<SphereInstance>,
    translucent: bool,
    revision: Option<u64>,
    built: bool,
    needs_upload: bool,
    vertex_buffer: Option<wgpu::Buffer>,
    vertex_capacity: usize,
    vertex_count: u32,
    sphere_buffer: Option<wgpu::Buffer>,
    sphere_capacity: usize,
    sphere_count: u32,
}

/// Presentation-quality molecule renderer. See the [module docs](self).
pub struct PresentationRenderer {
    look: Look,
    style: PresentationStyle,
    render_style: RenderStyle,
    theme_element_colors: bool,
    use_look_background: bool,
    quality: Quality,

    width: u32,
    height: u32,
    gpu: Option<Gpu>,
    output: Option<wgpu::Texture>,
    output_view: Option<wgpu::TextureView>,
    texture_id: Option<TextureId>,
    still: Option<Targets>,
    motion: Option<Targets>,

    sphere_scratch: Vec<SphereInstance>,
    bond_scratch: Vec<BondInstance>,
    sphere_buffer: Option<wgpu::Buffer>,
    sphere_capacity: usize,
    sphere_count: u32,
    bond_buffer: Option<wgpu::Buffer>,
    bond_capacity: usize,
    bond_count: u32,
    molecule_translucent: bool,
    /// Per-atom frames only (and never glass, which needs no order): the
    /// translucent atoms and bond halves, kept out of the buffers above and
    /// drawn after everything opaque, back to front.
    translucent_spheres: Vec<SphereInstance>,
    translucent_bonds: Vec<BondInstance>,
    translucent_order: TranslucentOrder,
    /// The geometry revision and projection the order was sorted for.
    translucent_order_key: Option<(u64, [u32; 16])>,
    cache_key: Option<CacheKey>,
    bounds: Option<(u64, Vec3, f32)>,

    overlays: Vec<Box<dyn AdditionalRender>>,
    overlay_batches: Vec<OverlayBatch>,

    last_view: Option<[f32; 16]>,
    last_size: (u32, u32),
    last_frame: FrameInfo,
}

impl Default for PresentationRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl PresentationRenderer {
    /// A renderer with the [`Look::paper`] preset and ball & stick.
    pub fn new() -> Self {
        Self::with_look(Look::paper())
    }

    pub fn with_look(look: Look) -> Self {
        Self {
            look,
            style: PresentationStyle::BallAndStick,
            render_style: RenderStyle::BallStick,
            theme_element_colors: true,
            use_look_background: true,
            quality: Quality::Auto,
            width: 0,
            height: 0,
            gpu: None,
            output: None,
            output_view: None,
            texture_id: None,
            still: None,
            motion: None,
            sphere_scratch: Vec::new(),
            bond_scratch: Vec::new(),
            sphere_buffer: None,
            sphere_capacity: 0,
            sphere_count: 0,
            bond_buffer: None,
            bond_capacity: 0,
            bond_count: 0,
            molecule_translucent: false,
            translucent_spheres: Vec::new(),
            translucent_bonds: Vec::new(),
            translucent_order: TranslucentOrder::default(),
            translucent_order_key: None,
            cache_key: None,
            bounds: None,
            overlays: Vec::new(),
            overlay_batches: Vec::new(),
            last_view: None,
            last_size: (0, 0),
            last_frame: FrameInfo::default(),
        }
    }

    pub fn look(&self) -> &Look {
        &self.look
    }

    pub fn set_look(&mut self, look: Look) {
        self.look = look;
    }

    pub fn style(&self) -> PresentationStyle {
        self.style
    }

    pub fn set_style(&mut self, style: PresentationStyle) {
        self.style = style;
        self.render_style = style.to_render_style();
    }

    /// When `true` (the default), atoms without an explicit per-atom colour
    /// use the look's element colours instead of the frame's `color_fn`.
    pub fn set_theme_element_colors(&mut self, enabled: bool) {
        self.theme_element_colors = enabled;
    }

    /// When `true` (the default), an opaque frame background is replaced by
    /// the look's background. A translucent `clear_color` (transparent export)
    /// is always kept.
    ///
    /// With `false` an opaque [`RenderFrameState::clear_color`] is the
    /// background on screen, whatever the look: the depth cue fades towards
    /// it and a backdrop shadow (Porcelain, Titanium) darkens it. This is how
    /// a host shows a look on a background of its own choosing; exports stay
    /// transparent either way.
    pub fn set_use_look_background(&mut self, enabled: bool) {
        self.use_look_background = enabled;
    }

    /// See [`Self::set_use_look_background`].
    pub fn uses_look_background(&self) -> bool {
        self.use_look_background
    }

    pub fn set_quality(&mut self, quality: Quality) {
        self.quality = quality;
    }

    /// What the last frame rendered at.
    pub fn last_frame(&self) -> FrameInfo {
        self.last_frame
    }

    fn background(&self, frame: &RenderFrameState<'_>) -> [f32; 4] {
        if frame.clear_color[3] < 1.0 || !self.use_look_background {
            frame.clear_color
        } else {
            self.look.background
        }
    }

    fn still_scale(&self, atoms: usize, max_dim: u32) -> u32 {
        let mut s = self.look.ssaa.max(1);
        if atoms > SSAA_ATOM_LIMIT {
            s = 1;
        }
        while s > 1
            && (self.width * s > max_dim
                || self.height * s > max_dim
                || (self.width as u64 * self.height as u64 * (s * s) as u64) > MAX_INTERNAL_PIXELS)
        {
            s -= 1;
        }
        s
    }

    fn rebuild_output(&mut self, render_state: &egui_wgpu::RenderState) {
        let device = &render_state.device;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("presentation-output"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gpu::OUTPUT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut renderer = render_state.renderer.write();
            match self.texture_id {
                Some(id) => renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    &view,
                    wgpu::FilterMode::Linear,
                    id,
                ),
                None => {
                    self.texture_id = Some(renderer.register_native_texture(
                        device,
                        &view,
                        wgpu::FilterMode::Linear,
                    ))
                }
            }
        }
        self.output = Some(texture);
        self.output_view = Some(view);
    }

    /// Colour (straight sRGB RGBA) of atom `index`.
    fn atom_color(&self, frame: &RenderFrameState<'_>, index: usize, glass: bool) -> [f32; 4] {
        self.atom_color_in(self.style, frame, index, glass)
    }

    /// [`Self::atom_color`] for an atom drawn in `style`.
    fn atom_color_in(
        &self,
        style: PresentationStyle,
        frame: &RenderFrameState<'_>,
        index: usize,
        glass: bool,
    ) -> [f32; 4] {
        let Some(mol) = frame.molecule else {
            return [1.0; 4];
        };
        let atom = &mol.atoms[index];
        let mut c = match frame.atom_colors.and_then(|colors| colors.get(index)) {
            Some(c) => *c,
            None if self.theme_element_colors => self.look.element_color(&atom.element),
            None => {
                let c = (frame.color_fn)(atom, false);
                [c.0, c.1, c.2, c.3]
            }
        };
        if glass {
            // Carbon and hydrogen are clear glass, heteroatoms denser. Thin
            // geometry (balls and sticks) needs denser glass to read at all.
            let el = atom.element.trim();
            let clear = el.eq_ignore_ascii_case("C") || el.eq_ignore_ascii_case("H");
            let thin = style != PresentationStyle::Spheres;
            c[3] = match (clear, thin) {
                (true, false) => 0.2,
                (true, true) => 0.42,
                (false, false) => 0.62,
                (false, true) => 0.75,
            };
        }
        c[3] *= frame.molecule_opacity;
        c
    }

    fn atom_radius(&self, frame: &RenderFrameState<'_>, index: usize) -> f32 {
        Self::atom_radius_in(self.style, frame, index)
    }

    /// The radius of atom `index` drawn in `style`.
    fn atom_radius_in(style: PresentationStyle, frame: &RenderFrameState<'_>, index: usize) -> f32 {
        let Some(mol) = frame.molecule else {
            return 0.0;
        };
        let custom = frame.atom_radii.and_then(|r| r.get(index)).copied();
        let vdw = || vdw_radius(&mol.atoms[index].element);
        match style {
            PresentationStyle::Spheres => custom.unwrap_or_else(vdw),
            PresentationStyle::BallAndStick => {
                custom.unwrap_or_else(vdw) * dimensions::BALL_STICK_ATOM_SCALE
            }
            PresentationStyle::Licorice => dimensions::LICORICE_RADIUS,
        }
    }

    fn bond_radius(&self) -> f32 {
        Self::bond_radius_in(self.style)
    }

    fn bond_radius_in(style: PresentationStyle) -> f32 {
        match style {
            PresentationStyle::Licorice => dimensions::LICORICE_RADIUS,
            _ => dimensions::BALL_STICK_BOND_RADIUS,
        }
    }

    /// Fill the instances of a frame with per-atom styles: every atom in the
    /// preset its mode maps to ([`PresentationStyle::from_atom_mode`]), every
    /// bond half in its own atom's preset (none for a sphere), the style's
    /// opacity folded into the colour. Translucent atoms and their halves go
    /// to the translucent lists, except in glass, where everything is drawn
    /// order-independently anyway.
    fn fill_per_atom_instances(&mut self, frame: &RenderFrameState<'_>, glass: bool) {
        let mut spheres = std::mem::take(&mut self.sphere_scratch);
        let mut bonds = std::mem::take(&mut self.bond_scratch);
        let mut t_spheres = std::mem::take(&mut self.translucent_spheres);
        let mut t_bonds = std::mem::take(&mut self.translucent_bonds);
        spheres.clear();
        bonds.clear();
        t_spheres.clear();
        t_bonds.clear();
        let (Some(mol), Some(styles)) = (frame.molecule, frame.atom_styles) else {
            self.sphere_scratch = spheres;
            self.bond_scratch = bonds;
            self.translucent_spheres = t_spheres;
            self.translucent_bonds = t_bonds;
            return;
        };
        let fallback = AtomMode::from_render_style(self.style.to_render_style());
        let n = mol.atoms.len();
        let atoms: Vec<(PresentationStyle, [f32; 4])> = (0..n)
            .map(|i| {
                let style = atom_style_at(styles, i, fallback);
                let preset = PresentationStyle::from_atom_mode(style.mode);
                let mut color = self.atom_color_in(preset, frame, i, glass);
                color[3] = if frame.is_atom_visible(i) {
                    (color[3] * style.clamped_opacity()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (preset, color)
            })
            .collect();
        // Glass blends everything order-independently: one list.
        let translucent = |color: [f32; 4]| !glass && color[3] < 1.0;
        for (i, atom) in mol.atoms.iter().enumerate() {
            let (preset, color) = atoms[i];
            if color[3] <= 0.0 {
                continue;
            }
            let p = atom.position;
            let instance = SphereInstance {
                center: [p.x, p.y, p.z],
                radius: Self::atom_radius_in(preset, frame, i),
                color: pack_rgba(color),
                id: i as u32 + 1,
            };
            if translucent(color) {
                t_spheres.push(instance);
            } else {
                spheres.push(instance);
            }
        }
        for (bi, bond) in mol.bonds.iter().enumerate() {
            let (ia, ib) = bond.endpoints();
            if ia >= n || ib >= n || !frame.is_atom_visible(ia) || !frame.is_atom_visible(ib) {
                continue;
            }
            let Some((a, b)) = mol.bond_endpoints(bond) else {
                continue;
            };
            if (b - a).magnitude() < 1e-4 {
                continue;
            }
            let half = |(preset, color): (PresentationStyle, [f32; 4])| {
                (color[3] > 0.0 && preset.has_bonds()).then(|| Self::bond_radius_in(preset))
            };
            let (ha, hb) = (half(atoms[ia]), half(atoms[ib]));
            let (ca, cb) = (atoms[ia].1, atoms[ib].1);
            let id = (n + 1 + bi) as u32;
            let mut push = |instance: BondInstance, color: [f32; 4]| {
                if translucent(color) {
                    t_bonds.push(instance);
                } else {
                    bonds.push(instance);
                }
            };
            if ha.is_some() && ha == hb && translucent(ca) == translucent(cb) {
                push(
                    BondInstance {
                        a: [a.x, a.y, a.z],
                        radius: ha.unwrap_or_default(),
                        b: [b.x, b.y, b.z],
                        color_a: pack_rgba(ca),
                        color_b: pack_rgba(cb),
                        id,
                    },
                    ca,
                );
                continue;
            }
            let mid = (a + b) * 0.5;
            for (radius, end, color) in [(ha, a, ca), (hb, b, cb)] {
                let Some(radius) = radius else {
                    continue;
                };
                let packed = pack_rgba(color);
                push(
                    BondInstance {
                        a: [end.x, end.y, end.z],
                        radius,
                        b: [mid.x, mid.y, mid.z],
                        color_a: packed,
                        color_b: packed,
                        id,
                    },
                    color,
                );
            }
        }
        // Only the glass decision reads this in a per-atom frame.
        self.molecule_translucent = !t_spheres.is_empty() || !t_bonds.is_empty();
        self.sphere_scratch = spheres;
        self.bond_scratch = bonds;
        self.translucent_spheres = t_spheres;
        self.translucent_bonds = t_bonds;
    }

    fn fill_instances(&mut self, frame: &RenderFrameState<'_>, glass: bool) {
        if frame.atom_styles.is_some() {
            self.fill_per_atom_instances(frame, glass);
            return;
        }
        self.translucent_spheres.clear();
        self.translucent_bonds.clear();
        let mut spheres = std::mem::take(&mut self.sphere_scratch);
        let mut bonds = std::mem::take(&mut self.bond_scratch);
        spheres.clear();
        bonds.clear();
        let mut translucent = false;
        if let Some(mol) = frame.molecule {
            let n = mol.atoms.len();
            let colors: Vec<u32> = (0..n)
                .map(|i| {
                    let c = self.atom_color(frame, i, glass);
                    translucent |= c[3] < 1.0;
                    pack_rgba(c)
                })
                .collect();
            spheres.reserve(n);
            for (i, atom) in mol.atoms.iter().enumerate() {
                if !frame.is_atom_visible(i) {
                    continue;
                }
                let p = atom.position;
                spheres.push(SphereInstance {
                    center: [p.x, p.y, p.z],
                    radius: self.atom_radius(frame, i),
                    color: colors[i],
                    id: i as u32 + 1,
                });
            }
            if self.style.has_bonds() {
                let radius = self.bond_radius();
                bonds.reserve(mol.bonds.len());
                for (bi, bond) in mol.bonds.iter().enumerate() {
                    let (ia, ib) = bond.endpoints();
                    if !frame.is_atom_visible(ia) || !frame.is_atom_visible(ib) {
                        continue;
                    }
                    let Some((a, b)) = mol.bond_endpoints(bond) else {
                        continue;
                    };
                    if (b - a).magnitude() < 1e-4 {
                        continue;
                    }
                    bonds.push(BondInstance {
                        a: [a.x, a.y, a.z],
                        radius,
                        b: [b.x, b.y, b.z],
                        color_a: colors[ia],
                        color_b: colors[ib],
                        id: (n + 1 + bi) as u32,
                    });
                }
            }
        }
        self.molecule_translucent = translucent;
        self.sphere_scratch = spheres;
        self.bond_scratch = bonds;
    }

    /// Bounding sphere of the molecule (atom surfaces included), cached per
    /// geometry revision.
    fn molecule_bounds(&mut self, frame: &RenderFrameState<'_>) -> Option<(Vec3, f32)> {
        if let Some((rev, c, r)) = self.bounds {
            if rev == frame.geometry_revision {
                return Some((c, r));
            }
        }
        let mol = frame.molecule?;
        if mol.atoms.is_empty() {
            return None;
        }
        let mut min = mol.atoms[0].position;
        let mut max = min;
        for atom in &mol.atoms {
            let p = atom.position;
            min = Vec3::new(min.x.min(p.x), min.y.min(p.y), min.z.min(p.z));
            max = Vec3::new(max.x.max(p.x), max.y.max(p.y), max.z.max(p.z));
        }
        let center = (min + max) * 0.5;
        let radius = (max - center).magnitude() + 0.2;
        self.bounds = Some((frame.geometry_revision, center, radius));
        Some((center, radius))
    }

    fn rebuild_overlays(&mut self, frame: &RenderFrameState<'_>) {
        for (index, overlay) in self.overlays.iter().enumerate() {
            let batch = &mut self.overlay_batches[index];
            let revision = overlay.revision(frame);
            if batch.built && revision.is_some() && revision == batch.revision {
                continue;
            }
            batch.revision = revision;
            batch.built = true;
            batch.needs_upload = true;
            batch.scene.clear();
            overlay.update_scene(&mut batch.scene, frame);
            // This renderer draws overlay meshes and sphere impostors but has
            // no overlay cylinder pipeline: take the cylinders as meshes.
            batch.scene.tessellate_cylinder_impostors(12);
            batch.vertices.clear();
            batch.spheres.clear();
            let mut translucent = false;
            for entity in &batch.scene.entities {
                let Some(mesh) = batch.scene.meshes.get(entity.mesh) else {
                    continue;
                };
                let scale = entity.scale_partial.unwrap_or(Vec3::new(
                    entity.scale,
                    entity.scale,
                    entity.scale,
                ));
                let color = [
                    entity.color.0,
                    entity.color.1,
                    entity.color.2,
                    entity.color.3 * entity.opacity,
                ];
                translucent |= color[3] < 1.0;
                for &idx in &mesh.indices {
                    let Some(v) = mesh.vertices.get(idx) else {
                        continue;
                    };
                    let local = Vec3::new(
                        v.position[0] * scale.x,
                        v.position[1] * scale.y,
                        v.position[2] * scale.z,
                    );
                    let p = entity.orientation.rotate_vec(local) + entity.position;
                    let inv = Vec3::new(
                        v.normal.x / scale.x.max(1e-6),
                        v.normal.y / scale.y.max(1e-6),
                        v.normal.z / scale.z.max(1e-6),
                    );
                    let nrm = entity.orientation.rotate_vec(inv).to_normalized();
                    batch.vertices.push(MeshVertex {
                        position: [p.x, p.y, p.z],
                        normal: [nrm.x, nrm.y, nrm.z],
                        color,
                    });
                }
            }
            for s in &batch.scene.sphere_impostors {
                translucent |= s.color[3] < 1.0;
                batch.spheres.push(SphereInstance {
                    center: s.center,
                    radius: s.radius,
                    color: pack_rgba(s.color),
                    id: gpu::OVERLAY_ID,
                });
            }
            batch.translucent = translucent;
        }
    }

    fn render(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        if self.gpu.is_none() || self.output_view.is_none() {
            return Err("PresentationRenderer: call ensure_resources first".to_string());
        }
        let device = &render_state.device;
        let queue = &render_state.queue;
        let max_dim = device.limits().max_texture_dimension_2d;

        // --- Quality for this frame ---------------------------------------
        let size = (self.width, self.height);
        let moving = size == self.last_size && self.last_view.is_some_and(|v| v != frame.view_proj);
        let interactive = match self.quality {
            Quality::Auto => moving,
            Quality::Full => false,
            Quality::Interactive => true,
        };
        self.last_view = Some(frame.view_proj);
        self.last_size = size;
        let atom_count = frame.molecule.map_or(0, |m| m.atoms.len());
        let scale = if interactive {
            1
        } else {
            self.still_scale(atom_count, max_dim)
        };
        let glass = self.look.material == Material::Glass;

        // --- Molecule geometry --------------------------------------------
        let key = CacheKey {
            revision: frame.geometry_revision,
            style: self.style,
            palette: self.look.palette,
            glass,
            theme_colors: self.theme_element_colors,
            per_atom: frame.atom_styles.is_some(),
        };
        let rebuilt = self.cache_key != Some(key);
        if rebuilt {
            self.fill_instances(frame, glass);
            self.sphere_count = gpu::upload(
                device,
                queue,
                &mut self.sphere_buffer,
                &mut self.sphere_capacity,
                "presentation-spheres",
                wgpu::BufferUsages::VERTEX,
                &self.sphere_scratch,
            );
            self.bond_count = gpu::upload(
                device,
                queue,
                &mut self.bond_buffer,
                &mut self.bond_capacity,
                "presentation-bonds",
                wgpu::BufferUsages::VERTEX,
                &self.bond_scratch,
            );
            self.cache_key = Some(key);
        }
        self.rebuild_overlays(frame);
        for batch in &mut self.overlay_batches {
            if !batch.needs_upload {
                continue;
            }
            batch.needs_upload = false;
            batch.vertex_count = gpu::upload(
                device,
                queue,
                &mut batch.vertex_buffer,
                &mut batch.vertex_capacity,
                "presentation-overlay-vertices",
                wgpu::BufferUsages::VERTEX,
                &batch.vertices,
            );
            batch.sphere_count = gpu::upload(
                device,
                queue,
                &mut batch.sphere_buffer,
                &mut batch.sphere_capacity,
                "presentation-overlay-spheres",
                wgpu::BufferUsages::VERTEX,
                &batch.spheres,
            );
        }

        // --- Camera and scene extent --------------------------------------
        let forward = frame.camera_forward.to_normalized();
        let eye = frame
            .camera_position
            .or_else(|| eye_from_view_proj(&frame.view_proj))
            .unwrap_or(Vec3::new(0.0, 0.0, -10.0));

        // A per-atom frame's translucent part, back to front for this view.
        let has_translucent =
            !(self.translucent_spheres.is_empty() && self.translucent_bonds.is_empty());
        let order_key = (frame.geometry_revision, frame.view_proj.map(f32::to_bits));
        if has_translucent && (rebuilt || self.translucent_order_key != Some(order_key)) {
            self.translucent_order.sort(
                &self.translucent_spheres,
                &self.translucent_bonds,
                eye,
                forward,
            );
            self.translucent_order.upload(device, queue);
            self.translucent_order_key = Some(order_key);
        }
        let (center, radius) = self
            .molecule_bounds(frame)
            .unwrap_or((eye + forward * 5.0, 1.0));
        let zc = (center - eye).dot(forward);
        let (z_near, z_far) = ((zc - radius).max(1e-3), zc + radius);
        let extent = (z_far - z_near).max(1e-3);

        let bg = self.background(frame);

        // --- Targets --------------------------------------------------------
        let gpu = self.gpu.as_ref().expect("checked above");
        let slot = if interactive {
            &mut self.motion
        } else {
            &mut self.still
        };
        if !slot
            .as_ref()
            .is_some_and(|t| t.matches(self.width, self.height, scale, glass))
        {
            *slot = Some(Targets::create(
                device,
                gpu,
                self.width,
                self.height,
                scale,
                glass,
            ));
        }
        let targets = slot.as_ref().expect("just created");

        // --- Uniforms -------------------------------------------------------
        let look = &self.look;
        let light = &look.light;
        let norm = |v: [f32; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let (kd, fd) = (norm(light.key_dir), norm(light.fill_dir));
        let mat = material_id(look.material);
        let overlay_mat = match look.material {
            Material::Glass => material_id(Material::Standard),
            m => material_id(m),
        };
        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        let globals = Globals {
            view_proj: frame.view_proj,
            eye: v4(eye, 1.0),
            cam_right: v4(frame.camera_right, 0.0),
            cam_up: v4(frame.camera_up, 0.0),
            cam_forward: v4(forward, 0.0),
            key: [kd[0], kd[1], kd[2], light.key],
            fill: [fd[0], fd[1], fd[2], light.fill],
            ambient: [
                light.ambient_sky,
                light.ambient_ground,
                light.specular,
                light.shininess,
            ],
            rim: [light.rim, light.rim_power, mat, overlay_mat],
            depth_range: [z_near, z_far, 0.0, 0.0],
        };
        queue.write_buffer(&gpu.globals_buffer, 0, bytemuck::bytes_of(&globals));

        let translations: Vec<Vec3> = frame
            .periodic_images
            .map(|images| images.translations().collect())
            .unwrap_or_else(|| vec![Vec3::new(0.0, 0.0, 0.0)]);
        let offsets: Vec<u32> = translations
            .iter()
            .take(gpu.image_capacity)
            .enumerate()
            .map(|(i, t)| {
                let offset = i as u32 * gpu.image_stride;
                queue.write_buffer(
                    &gpu.image_buffer,
                    offset as u64,
                    bytemuck::bytes_of(&ImageUniform {
                        translation: [t.x, t.y, t.z],
                        _pad: 0.0,
                    }),
                );
                offset
            })
            .collect();

        let (r, rn) = depth_linearization(&frame.view_proj);
        let lin3 = |c: [f32; 3]| {
            [
                srgb_to_linear(c[0]),
                srgb_to_linear(c[1]),
                srgb_to_linear(c[2]),
            ]
        };
        let bgl = lin3([bg[0], bg[1], bg[2]]);
        let sil = &look.silhouette;
        let sil_mode = if sil.width_px <= 0.0 {
            0.0
        } else {
            match sil.mode {
                SilhouetteMode::Depth => 1.0,
                SilhouetteMode::EveryAtom => 2.0,
            }
        };
        let silc = lin3(sil.color);
        let (iw, ih) = (targets.width as f32, targets.height as f32);
        let ao_on = look.ao.strength > 0.0;
        let shadow_on = look.backdrop_shadow.strength > 0.0;
        let post = PostUniform {
            view_proj: frame.view_proj,
            inv_view_proj: invert4(&frame.view_proj).unwrap_or(IDENTITY),
            eye: v4(eye, 1.0),
            cam_forward: v4(forward, 0.0),
            cam_up: v4(frame.camera_up, 0.0),
            internal: [iw, ih, 1.0 / iw, 1.0 / ih],
            ao_size: [
                targets.ao_width as f32,
                targets.ao_height as f32,
                1.0 / targets.ao_width as f32,
                1.0 / targets.ao_height as f32,
            ],
            lin: [r, rn, scale as f32, gpu::ao_divisor(scale) as f32],
            ao: [
                look.ao.radius_nm,
                look.ao.strength,
                if interactive { 8.0 } else { 16.0 },
                0.12 * ih,
            ],
            sil: [
                sil.width_px * scale as f32,
                (sil.depth_jump * extent).max(0.035),
                sil_mode,
                focal_px(&frame.view_proj, ih),
            ],
            sil_color: [silc[0], silc[1], silc[2], 1.0],
            cue: [
                z_near + look.depth_cue.start * extent,
                z_far,
                // A depth cue fades towards the background; with no
                // background (a transparent export) there is nothing to fade
                // to, so it is off.
                look.depth_cue.strength * bg[3],
                if glass { 1.0 } else { 0.0 },
            ],
            bg: [bgl[0], bgl[1], bgl[2], bg[3]],
            shadow: [
                look.backdrop_shadow.strength,
                look.backdrop_shadow.radius * ih,
                look.backdrop_shadow.offset[0] * ih,
                look.backdrop_shadow.offset[1] * ih,
            ],
        };
        queue.write_buffer(&targets.post_buffer, 0, bytemuck::bytes_of(&post));

        // --- Passes ---------------------------------------------------------
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("presentation-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("presentation-geometry"),
                color_attachments: &[
                    Some(clear_attachment(&targets.color, wgpu::Color::TRANSPARENT)),
                    Some(clear_attachment(&targets.id, wgpu::Color::TRANSPARENT)),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &gpu.globals_bind_group, &[]);
            let per_atom = frame.atom_styles.is_some();
            let molecule_phase = if glass {
                None
            } else if per_atom {
                // Opaque lists in the opaque phase; the translucent part
                // follows below, in order.
                Some(false)
            } else {
                Some(self.molecule_translucent)
            };
            for translucent_phase in [false, true] {
                for &offset in &offsets {
                    pass.set_bind_group(1, &gpu.image_bind_group, &[offset]);
                    if molecule_phase == Some(translucent_phase) {
                        draw_molecule(
                            &mut pass,
                            gpu.spheres.get(translucent_phase),
                            gpu.bonds.get(translucent_phase),
                            self.sphere_buffer.as_ref(),
                            self.sphere_count,
                            self.bond_buffer.as_ref(),
                            self.bond_count,
                        );
                    }
                    if translucent_phase && !glass && per_atom && has_translucent {
                        self.translucent_order.draw(&mut pass, gpu);
                    }
                    for batch in &self.overlay_batches {
                        if batch.translucent != translucent_phase {
                            continue;
                        }
                        if let (Some(buf), true) = (&batch.vertex_buffer, batch.vertex_count > 0) {
                            pass.set_pipeline(gpu.meshes.get(translucent_phase));
                            pass.set_vertex_buffer(0, buf.slice(..));
                            pass.draw(0..batch.vertex_count, 0..1);
                        }
                        if let (Some(buf), true) = (&batch.sphere_buffer, batch.sphere_count > 0) {
                            pass.set_pipeline(gpu.overlay_spheres.get(translucent_phase));
                            pass.set_vertex_buffer(0, buf.slice(..));
                            pass.draw(0..6, 0..batch.sphere_count);
                        }
                    }
                }
            }
        }

        if let (true, Some(accum), Some(reveal)) = (glass, &targets.accum, &targets.reveal) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("presentation-glass"),
                color_attachments: &[
                    Some(clear_attachment(accum, wgpu::Color::TRANSPARENT)),
                    Some(clear_attachment(reveal, wgpu::Color::WHITE)),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &gpu.globals_bind_group, &[]);
            for &offset in &offsets {
                pass.set_bind_group(1, &gpu.image_bind_group, &[offset]);
                draw_molecule(
                    &mut pass,
                    &gpu.sphere_oit,
                    &gpu.bond_oit,
                    self.sphere_buffer.as_ref(),
                    self.sphere_count,
                    self.bond_buffer.as_ref(),
                    self.bond_count,
                );
            }
        }

        // Glass writes no depth, so its ink lines (when the look has any, as
        // when an outline is switched on) need the beads' nearest surface in
        // the depth target. Drawn after the OIT pass, which has already been
        // tested against the opaque overlays; without lines the frame is
        // exactly as before.
        if glass && sil_mode > 0.0 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("presentation-glass-depth"),
                color_attachments: &[
                    Some(load_attachment(&targets.color)),
                    Some(load_attachment(&targets.id)),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &gpu.globals_bind_group, &[]);
            for &offset in &offsets {
                pass.set_bind_group(1, &gpu.image_bind_group, &[offset]);
                draw_molecule(
                    &mut pass,
                    &gpu.sphere_depth,
                    &gpu.bond_depth,
                    self.sphere_buffer.as_ref(),
                    self.sphere_count,
                    self.bond_buffer.as_ref(),
                    self.bond_count,
                );
            }
        }

        let output_view = self.output_view.as_ref().expect("checked above");
        fullscreen(
            &mut encoder,
            "presentation-ssao",
            &targets.ao_a,
            &gpu.ssao,
            &targets.ssao_bg,
        );
        if ao_on || shadow_on {
            fullscreen(
                &mut encoder,
                "presentation-blur-h",
                &targets.ao_b,
                &gpu.blur_h,
                &targets.blur_h_bg,
            );
            fullscreen(
                &mut encoder,
                "presentation-blur-v",
                &targets.ao_a,
                &gpu.blur_v,
                &targets.blur_v_bg,
            );
        }
        fullscreen(
            &mut encoder,
            "presentation-composite",
            output_view,
            &gpu.composite,
            &targets.composite_bg,
        );
        queue.submit(std::iter::once(encoder.finish()));

        self.last_frame = FrameInfo {
            ssaa: scale,
            interactive,
        };
        Ok(())
    }
}

fn fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(clear_attachment(target, wgpu::Color::TRANSPARENT))],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn clear_attachment(
    view: &wgpu::TextureView,
    color: wgpu::Color,
) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        depth_slice: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(color),
            store: wgpu::StoreOp::Store,
        },
    }
}

/// An attachment kept as it is (loaded and stored).
fn load_attachment(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        depth_slice: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        },
    }
}

fn draw_molecule(
    pass: &mut wgpu::RenderPass<'_>,
    spheres: &wgpu::RenderPipeline,
    bonds: &wgpu::RenderPipeline,
    sphere_buffer: Option<&wgpu::Buffer>,
    sphere_count: u32,
    bond_buffer: Option<&wgpu::Buffer>,
    bond_count: u32,
) {
    if let (Some(buf), true) = (bond_buffer, bond_count > 0) {
        pass.set_pipeline(bonds);
        pass.set_vertex_buffer(0, buf.slice(..));
        pass.draw(0..36, 0..bond_count);
    }
    if let (Some(buf), true) = (sphere_buffer, sphere_count > 0) {
        pass.set_pipeline(spheres);
        pass.set_vertex_buffer(0, buf.slice(..));
        pass.draw(0..6, 0..sphere_count);
    }
}

/// The translucent part of a per-atom frame, laid out back to front for one
/// view, with its draw calls.
#[derive(Default)]
struct TranslucentOrder {
    items: Vec<DepthItem<TranslucentKind>>,
    runs: Vec<DepthRun<TranslucentKind>>,
    spheres: Vec<SphereInstance>,
    bonds: Vec<BondInstance>,
    sphere_buffer: Option<wgpu::Buffer>,
    sphere_capacity: usize,
    bond_buffer: Option<wgpu::Buffer>,
    bond_capacity: usize,
}

impl TranslucentOrder {
    /// Order `spheres` and `bonds` by the view depth of their centres
    /// (a bond's midpoint), farthest first.
    fn sort(
        &mut self,
        spheres: &[SphereInstance],
        bonds: &[BondInstance],
        eye: Vec3,
        forward: Vec3,
    ) {
        let depth = |p: [f32; 3]| (Vec3::new(p[0], p[1], p[2]) - eye).dot(forward);
        self.items.clear();
        self.items
            .extend(spheres.iter().enumerate().map(|(i, s)| DepthItem {
                kind: TranslucentKind::Sphere,
                index: i as u32,
                depth: depth(s.center),
            }));
        self.items
            .extend(bonds.iter().enumerate().map(|(i, b)| DepthItem {
                kind: TranslucentKind::Bond,
                index: i as u32,
                depth: depth([
                    (b.a[0] + b.b[0]) * 0.5,
                    (b.a[1] + b.b[1]) * 0.5,
                    (b.a[2] + b.b[2]) * 0.5,
                ]),
            }));
        // Inside a coarsened slab, bonds before the balls around them.
        self.runs =
            order_back_to_front(&mut self.items, MAX_TRANSLUCENT_RUNS, |kind| kind as usize);
        self.spheres.clear();
        self.bonds.clear();
        for item in &self.items {
            match item.kind {
                TranslucentKind::Sphere => self.spheres.push(spheres[item.index as usize]),
                TranslucentKind::Bond => self.bonds.push(bonds[item.index as usize]),
            }
        }
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        gpu::upload(
            device,
            queue,
            &mut self.sphere_buffer,
            &mut self.sphere_capacity,
            "presentation-translucent-spheres",
            wgpu::BufferUsages::VERTEX,
            &self.spheres,
        );
        gpu::upload(
            device,
            queue,
            &mut self.bond_buffer,
            &mut self.bond_capacity,
            "presentation-translucent-bonds",
            wgpu::BufferUsages::VERTEX,
            &self.bonds,
        );
    }

    /// Blend the runs over the frame: depth-tested, writing neither depth nor
    /// ids (the translucent pipeline variants).
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, gpu: &Gpu) {
        for run in &self.runs {
            let (pipeline, buffer, vertices) = match run.kind {
                TranslucentKind::Bond => (gpu.bonds.get(true), &self.bond_buffer, 36),
                TranslucentKind::Sphere => (gpu.spheres.get(true), &self.sphere_buffer, 6),
            };
            if let Some(buffer) = buffer {
                pass.set_pipeline(pipeline);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..vertices, run.start..run.end);
            }
        }
    }
}

fn material_id(material: Material) -> f32 {
    match material {
        Material::Standard => 0.0,
        Material::Porcelain => 1.0,
        Material::Metal => 2.0,
        Material::Glass => 3.0,
        Material::Toon => 4.0,
    }
}

/// Pack a straight RGBA colour into `unpack4x8unorm` byte order.
fn pack_rgba(c: [f32; 4]) -> u32 {
    let b = |v: f32| ((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32) & 0xff;
    b(c[0]) | (b(c[1]) << 8) | (b(c[2]) << 16) | (b(c[3]) << 24)
}

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// `(r, r * near)` such that view depth `= r * near / (r - ndc_depth)` for the
/// crate's left-handed `[0, 1]` perspective projection (also under the
/// export's region crop, which leaves the z and w rows alone).
fn depth_linearization(m: &[f32; 16]) -> (f32, f32) {
    // Column-major: element (row, col) is m[col * 4 + row].
    let row = |r: usize| [m[r], m[4 + r], m[8 + r], m[12 + r]];
    let (z, w) = (row(2), row(3));
    let ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let r = (z[0] * w[0] + z[1] * w[1] + z[2] * w[2]) / ww.max(1e-20);
    (r, r * w[3] - z[3])
}

/// Approximate focal length in pixels of a target `height` px tall: how many
/// pixels one nanometre spans at one nanometre of view depth.
fn focal_px(m: &[f32; 16], height: f32) -> f32 {
    let y = [m[1], m[5], m[9]];
    let w = [m[3], m[7], m[11]];
    let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    0.5 * height * len(y) / len(w).max(1e-12)
}

/// The eye: the world point whose clip x, y and w are all zero.
fn eye_from_view_proj(m: &[f32; 16]) -> Option<Vec3> {
    let row = |r: usize| {
        [
            m[r] as f64,
            m[4 + r] as f64,
            m[8 + r] as f64,
            m[12 + r] as f64,
        ]
    };
    let rows = [row(0), row(1), row(3)];
    let det3 = |a: [[f64; 3]; 3]| {
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    let a = [
        [rows[0][0], rows[0][1], rows[0][2]],
        [rows[1][0], rows[1][1], rows[1][2]],
        [rows[2][0], rows[2][1], rows[2][2]],
    ];
    let b = [-rows[0][3], -rows[1][3], -rows[2][3]];
    let d = det3(a);
    if d.abs() < 1e-12 {
        return None;
    }
    let mut out = [0.0f64; 3];
    for (col, slot) in out.iter_mut().enumerate() {
        let mut m2 = a;
        for r in 0..3 {
            m2[r][col] = b[r];
        }
        *slot = det3(m2) / d;
    }
    Some(Vec3::new(out[0] as f32, out[1] as f32, out[2] as f32))
}

/// Inverse of a column-major 4x4 matrix (Gauss–Jordan in f64).
fn invert4(m: &[f32; 16]) -> Option<[f32; 16]> {
    // Work row-major: a[row][col].
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[c * 4 + r] as f64;
        }
        a[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let pivot = (col..4).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-30 {
            return None;
        }
        a.swap(col, pivot);
        let p = a[col][col];
        for v in a[col].iter_mut() {
            *v /= p;
        }
        for r in 0..4 {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    let pivot_row = a[col];
                    for (v, pv) in a[r].iter_mut().zip(pivot_row.iter()) {
                        *v -= f * pv;
                    }
                }
            }
        }
    }
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[c * 4 + r] = a[r][4 + c] as f32;
        }
    }
    Some(out)
}

impl MoleculeRenderer for PresentationRenderer {
    fn ensure_resources(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("Presentation output size must be non-zero".to_string());
        }
        if self.gpu.is_none() {
            self.gpu = Some(gpu::create(&render_state.device));
        }
        if self.output.is_none() || self.width != width || self.height != height {
            self.width = width;
            self.height = height;
            self.rebuild_output(render_state);
        }
        Ok(())
    }

    fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        self.render(render_state, frame)
    }

    fn texture_id(&self) -> Option<TextureId> {
        self.texture_id
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
        let texture = self
            .output
            .as_ref()
            .ok_or_else(|| "No output target to read; render a frame first".to_string())?;
        read_texture_rgba8(render_state, texture, self.width, self.height)
    }

    fn free_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        if let Some(id) = self.texture_id.take() {
            render_state.renderer.write().free_texture(&id);
        }
    }

    fn render_style(&self) -> RenderStyle {
        self.render_style
    }

    fn set_render_style(&mut self, render_style: RenderStyle) {
        self.render_style = render_style;
        self.style = PresentationStyle::from_render_style(render_style);
    }

    fn add_additional_render(&mut self, render: Box<dyn AdditionalRender>) {
        self.overlays.push(render);
        self.overlay_batches.push(OverlayBatch::default());
    }

    /// The look's ink line, as an [`Outline`]: `None` when the look draws none.
    fn outline(&self) -> Option<Outline> {
        let sil = &self.look.silhouette;
        (sil.width_px > 0.0).then_some(Outline {
            width_px: sil.width_px,
            color: sil.color,
        })
    }

    /// Override the look's ink line width and colour (`None` turns it off).
    fn set_outline(&mut self, outline: Option<Outline>) {
        match outline {
            Some(o) => {
                self.look.silhouette.width_px = o.width_px;
                self.look.silhouette.color = o.color;
            }
            None => self.look.silhouette.width_px = 0.0,
        }
    }

    fn wants_refinement(&self) -> bool {
        self.last_frame.interactive && self.quality == Quality::Auto
    }

    fn overlay_bounding_sphere(&self) -> Option<(Vec3, f32)> {
        crate::renderer::sphere_around(self.overlay_batches.iter().flat_map(|batch| {
            let points = batch
                .vertices
                .iter()
                .map(|v| (Vec3::new(v.position[0], v.position[1], v.position[2]), 0.0));
            let spheres = batch
                .spheres
                .iter()
                .map(|s| (Vec3::new(s.center[0], s.center[1], s.center[2]), s.radius));
            points.chain(spheres)
        }))
    }
}

/// Blocking readback of an Rgba8 texture as tightly packed top-down rows.
fn read_texture_rgba8(
    render_state: &egui_wgpu::RenderState,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("Output target has zero size".to_string());
    }
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let device = &render_state.device;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("presentation-readback"),
        size: padded as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("presentation-readback-encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let submission = render_state.queue.submit(std::iter::once(encoder.finish()));
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .map_err(|e| format!("Readback poll failed: {e}"))?;
    let mut out = Vec::with_capacity(unpadded as usize * height as usize);
    {
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Readback map failed: {e}"))?;
        for row in 0..height as usize {
            let start = row * padded as usize;
            out.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
    }
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Camera, OrbitalCamera};

    #[test]
    fn depth_linearization_recovers_view_depth() {
        let mut camera = OrbitalCamera::default();
        camera.set_aspect(1.5);
        camera.orbit(0.3, 0.1);
        let m = camera.view_projection().data;
        let (r, rn) = depth_linearization(&m);
        let eye = camera.position();
        let forward = camera
            .camera_rotation()
            .rotate_vec(Vec3::new(0.0, 0.0, 1.0));
        for p in [Vec3::new(0.3, -0.2, 0.5), Vec3::new(-1.0, 2.0, -3.0)] {
            let clip =
                |row: usize| m[row] * p.x + m[4 + row] * p.y + m[8 + row] * p.z + m[12 + row];
            let d = clip(2) / clip(3);
            let z = rn / (r - d);
            let expected = (p - eye).dot(forward);
            assert!((z - expected).abs() < 1e-3, "{z} vs {expected}");
        }
    }

    #[test]
    fn eye_and_inverse_match_the_camera() {
        let mut camera = OrbitalCamera::default();
        camera.orbit(0.4, 0.2);
        let m = camera.view_projection().data;
        let eye = eye_from_view_proj(&m).unwrap();
        assert!((eye - camera.position()).magnitude() < 1e-3);
        let inv = invert4(&m).unwrap();
        for row in 0..4 {
            for col in 0..4 {
                let v: f32 = (0..4).map(|k| inv[k * 4 + row] * m[col * 4 + k]).sum();
                let want = if row == col { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-3, "({row},{col}) = {v}");
            }
        }
    }

    #[test]
    #[allow(deprecated)]
    fn render_style_round_trips_through_the_trait() {
        let mut r = PresentationRenderer::new();
        for style in [
            RenderStyle::BallStick,
            RenderStyle::BallOnly,
            RenderStyle::Circles,
            RenderStyle::Wireframe,
        ] {
            r.set_render_style(style);
            assert_eq!(r.render_style(), style);
        }
        r.set_style(PresentationStyle::Spheres);
        assert_eq!(r.style(), PresentationStyle::Spheres);
    }
}
