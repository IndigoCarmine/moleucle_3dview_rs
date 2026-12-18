use crate::additional_render::{AdditionalRender, GpuPipeline};
use crate::frame_state::RenderFrameState;
use crate::render_state::SharedRenderStates;
use crate::scene_types::Scene;
use crate::viewer::ColorFn;
use crate::Molecule;
use egui::TextureId;
use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;

mod gpu;
mod lod;
mod render_styles;

pub use lod::LodSettings;

use crate::atom_radii::ball_stick_radius;
use crate::atom_style::{AtomMode, DepthRun};
use gpu::{
    create_gpu_resources, upload_instances, GpuResources, CYLINDER_VERTICES, SPHERE_VERTICES,
};
use render_styles::circles::{fill_circle_instances, fill_sphere_instances, CircleInstance};
use render_styles::per_atom::{Kind as TranslucentKind, PerAtomGeometry, TranslucentOrder};
use render_styles::sticks::fill_stick_instances;

/// What [`OffscreenRenderer::mesh_resolution`] reports until something sets
/// it. Kept only so that deprecated accessor returns what it always did.
const DEFAULT_MESH_RESOLUTION: usize = 3;
const SAFE_MAX_VERTEX_BUFFER_BYTES: usize = 240 * 1024 * 1024;
/// Vertex budget of one overlay's triangle (or line) batch.
const MAX_RENDER_VERTICES: usize = SAFE_MAX_VERTEX_BUFFER_BYTES / std::mem::size_of::<Vertex>();

/// Maximum instances per `Wireframe` buffer. Sized from the same byte budget as
/// the impostor cap, against the larger of the two line instance types, so one
/// limit covers both. At 32 bytes an instance that is ~7.8M bonds — far past
/// the ~3.1M the old baked-vertex path could hold before it began dropping
/// atoms silently.
const MAX_LINE_INSTANCES: usize =
    SAFE_MAX_VERTEX_BUFFER_BYTES / std::mem::size_of::<BondLineInstance>();

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffscreenRendererPreference {
    mesh_resolution: usize,
    lod_settings: LodSettings,
    render_style: RenderStyle,
    is_low_mode: bool,
}

impl Default for OffscreenRendererPreference {
    fn default() -> Self {
        Self {
            mesh_resolution: DEFAULT_MESH_RESOLUTION,
            lod_settings: LodSettings::default(),
            render_style: RenderStyle::default(),
            is_low_mode: false,
        }
    }
}

impl OffscreenRendererPreference {
    pub fn new() -> Self {
        Self::default()
    }

    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh resolution")]
    pub fn with_mesh_resolution(mesh_resolution: usize) -> Self {
        Self {
            mesh_resolution: mesh_resolution.max(3),
            ..Self::default()
        }
    }

    /// The value last set; it changes nothing that is drawn.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh resolution")]
    pub fn mesh_resolution(&self) -> usize {
        self.mesh_resolution
    }

    /// The value last set; it changes nothing that is drawn.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn lod_settings(&self) -> LodSettings {
        self.lod_settings
    }

    pub fn render_style(&self) -> RenderStyle {
        self.render_style
    }

    /// The value last set; it changes nothing that is drawn.
    #[deprecated(note = "there is no low (line) mode any more; every style is drawn in full")]
    pub fn is_low_mode(&self) -> bool {
        self.is_low_mode
    }

    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh resolution")]
    pub fn set_mesh_resolution(&mut self, mesh_resolution: usize) {
        self.mesh_resolution = mesh_resolution.max(3);
    }

    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn set_lod_settings(&mut self, lod_settings: LodSettings) {
        self.lod_settings = lod_settings;
    }

    pub fn set_render_style(&mut self, render_style: RenderStyle) {
        self.render_style = render_style;
    }

    #[deprecated(note = "there is no low (line) mode any more; every style is drawn in full")]
    pub fn set_is_low_mode(&mut self, low: bool) {
        self.is_low_mode = low;
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RenderStyle {
    /// Spheres and sticks: ray-traced sphere impostors at a fraction of the
    /// van der Waals radius, joined by ray-traced cylinder impostors coloured
    /// half and half like the atoms they join.
    BallStick,
    /// **Withdrawn**: drawn exactly as [`RenderStyle::Circles`] (same pipeline,
    /// same radii, per-atom radii included).
    ///
    /// It drew space-filling exact spheres at the van der Waals radius, which
    /// overlap so heavily that every hidden layer cost a full shade. The
    /// variant stays, at its old position, so existing code keeps compiling;
    /// for van der Waals spheres set per-atom radii on `Circles`.
    #[deprecated(note = "use RenderStyle::Circles; BallOnly is drawn exactly as Circles")]
    BallOnly,
    /// Sphere impostors at half the van der Waals radius.
    ///
    /// The default. Each atom is a few bytes of instance data rather than a
    /// mesh, which scales to millions of atoms.
    #[default]
    Circles,
    /// Lines for bonds and a small cross per atom.
    Wireframe,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CircleQuadVertex {
    corner: [f32; 2],
}

/// One ray-traced cylinder impostor: a `BallStick` stick or an overlay
/// cylinder from `a` to `b`. The shader colours the part from `a` up to
/// `split` (a distance along the axis from `a`) with `color_a` and the rest
/// with `color_b` (packed straight RGBA8, red in the low byte).
///
/// The split is stored rather than taken as the midpoint because an opaque
/// stick is trimmed to the part outside its two balls, asymmetrically when the
/// balls differ, while its colours still change at the bond's midpoint.
///
/// 40 bytes: at MD scale the instance array is the whole geometry budget, so
/// the colours are packed the way the `Wireframe` lines pack theirs.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CylinderInstance {
    a: [f32; 3],
    radius: f32,
    b: [f32; 3],
    split: f32,
    color_a: u32,
    color_b: u32,
}

/// Per-bond instance for the `Wireframe` style. One instance expands in the
/// vertex shader into the two half-bond segments that meet at the bond's
/// midpoint, each taking the colour of the atom on its side.
///
/// Colours are packed RGBA8 rather than `[f32; 4]`: at MD scale the instance
/// array is the whole geometry budget, and four bytes say as much about a line
/// colour as sixteen do.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BondLineInstance {
    a: [f32; 3],
    color_a: u32,
    b: [f32; 3],
    color_b: u32,
}

/// Per-atom instance for the `Wireframe` style's cross marker, emitted only for
/// atoms with no visible bond — a bonded atom is already drawn as the endpoint
/// of its own bonds, so a marker there is 3 extra lines saying nothing.
///
/// The cross's half-width lives in `LINE_SHADER`'s `CROSS_SPAN`; only the
/// shader needs it.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AtomCrossInstance {
    center: [f32; 3],
    color: u32,
}

/// Pack a straight RGBA colour into the `unpack4x8unorm` byte order (red in the
/// low byte).
fn pack_rgba(color: [f32; 4]) -> u32 {
    let byte = |v: f32| ((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32) & 0xff;
    byte(color[0]) | (byte(color[1]) << 8) | (byte(color[2]) << 16) | (byte(color[3]) << 24)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [f32; 16],
    viewport: [f32; 2],
    focal: f32,
    /// Outline width in pixels of the colour target. Read by the outlined
    /// fragment entry points (`CIRCLES_SHADER`'s `fs_outlined`,
    /// `IMPOSTOR_SHADER`'s `fs_*_outlined`).
    outline_px: f32,
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    camera_forward: [f32; 4],
    /// Outline colour (`rgb`, `a` unused). Read by the same entry points as
    /// `outline_px`.
    outline_color: [f32; 4],
    /// `xyz`: the eye in world space, the origin of every impostor ray. `w`:
    /// pixels per world unit at clip `w = 1`, for the impostor rims.
    eye: [f32; 4],
    /// The eye through `view_proj`: where every impostor ray's clip
    /// coordinates start (`x`, `y` and `w` are 0 for a perspective camera).
    eye_clip: [f32; 4],
}

/// A dark line of constant on-screen width drawn along the silhouettes of the
/// molecule's atoms (and bonds), for the classic outlined look. Set it with
/// [`OffscreenRenderer::set_outline`].
///
/// In [`RenderStyle::Circles`] and [`RenderStyle::BallStick`] it is a rim along the inside of every sphere's
/// and every stick's silhouette, computed per pixel by the impostor that draws
/// it. Where a nearer sphere or stick overlaps a farther one, its rim is drawn
/// over the farther one; a stick running out of a ball covers the ball's rim
/// there, and the stick's own rim starts at the ball, so a bond reads as one
/// connected shape. Because the rim is part of each fragment it works with a
/// translucent molecule too (the surface's alpha is kept).
/// [`RenderStyle::Wireframe`] is never outlined.
///
/// Overlays from additional renders (highlights, atom pairs, the simulation
/// cell, ...) are never outlined. Only silhouettes are outlined: the curve
/// where two interpenetrating spheres, or a stick and a ball, meet is not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outline {
    /// Line width in pixels of the render target. It stays the same on screen
    /// however far the camera zooms. A sphere or stick only a few pixels across
    /// is never more than half rim, so distant atoms do not turn solid.
    ///
    /// The interactive view renders at egui points, so this is in points
    /// there. [`crate::InteractiveMoleculeViewport::render_image`] scales it by
    /// the export's magnification over the on-screen view (supersampling
    /// included), so an export shows the same line as the screen.
    ///
    /// `0.0`, negative or non-finite widths draw no outline.
    pub width_px: f32,
    /// Straight RGB line colour, `0.0..=1.0`.
    pub color: [f32; 3],
}

impl Default for Outline {
    /// A 1.5 px black line.
    fn default() -> Self {
        Self {
            width_px: 1.5,
            color: [0.0, 0.0, 0.0],
        }
    }
}

impl Outline {
    /// Whether this outline draws anything at all.
    fn is_visible(&self) -> bool {
        self.width_px.is_finite() && self.width_px > 0.0
    }
}

/// Whether the molecule's own impostors take their outlined (rim) pipelines
/// this frame. `false` draws exactly what a renderer without an outline draws.
///
/// Every surface style is outlined the same way, by a rim inside each
/// impostor's silhouette, so neither translucency nor anything else about the
/// frame matters: only whether there is a visible outline, and whether the
/// style has surfaces at all.
fn outline_rim(outline: Option<Outline>, render_style: RenderStyle) -> bool {
    outline.is_some_and(|o| o.is_visible()) && drawn_style(render_style) != RenderStyle::Wireframe
}

/// The style a frame is actually drawn in: the withdrawn
/// [`RenderStyle::BallOnly`] is drawn as [`RenderStyle::Circles`], every other
/// style as itself.
#[allow(deprecated)]
fn drawn_style(render_style: RenderStyle) -> RenderStyle {
    match render_style {
        RenderStyle::BallOnly => RenderStyle::Circles,
        style => style,
    }
}

/// The `(outline_px, outline_color)` uniform pair for `outline`.
fn outline_uniforms(outline: Option<Outline>) -> (f32, [f32; 4]) {
    match outline {
        Some(o) => (o.width_px, [o.color[0], o.color[1], o.color[2], 1.0]),
        None => (0.0, [0.0, 0.0, 0.0, 1.0]),
    }
}

/// Identifies the geometry currently uploaded to the GPU, so an unchanged frame
/// costs a uniform write and the draw calls, with no CPU rebuild or upload.
///
/// Everything about the *molecule* — which molecule, its positions, its colors,
/// its per-atom overrides — is folded into `geometry_revision`
/// ([`RenderFrameState::geometry_revision`]). The style is tracked separately
/// because it is a renderer setting, not part of the frame.
///
/// This deliberately does *not* key on the molecule's address. It used to, and
/// that was the bug: `set_molecule` writes into the viewer's existing `Option`
/// slot, so replacing the molecule left the pointer unchanged and the cache hit
/// against geometry for a molecule that no longer existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GeometryCacheKey {
    geometry_revision: u64,
    render_style: RenderStyle,
    /// Whether the frame had per-atom styles, which are drawn by different
    /// builders into the same buffers.
    per_atom: bool,
}

pub struct OffscreenRenderer {
    width: u32,
    height: u32,
    preference: OffscreenRendererPreference,
    color_texture: Option<wgpu::Texture>,
    depth_texture: Option<wgpu::Texture>,
    texture_id: Option<TextureId>,
    gpu: Option<GpuResources>,
    geometry_cache_key: Option<GeometryCacheKey>,
    additional_renders: Vec<Box<dyn AdditionalRender>>,
    /// Per-overlay CPU scratch and GPU buffers, index-aligned with
    /// `additional_renders`. Kept across frames so an unchanged overlay costs a
    /// `write_buffer` into storage it already owns instead of a fresh
    /// allocation on both sides.
    additional_batches: Vec<AdditionalBatch>,
    /// Whether the molecule draws in the translucent phase, and the geometry
    /// revision it was decided at. Deciding means scanning every per-atom color
    /// for alpha, which is O(atoms); the answer changes only when the colors or
    /// the whole-molecule opacity do, and both move the revision.
    translucent_cache: Option<(u64, bool)>,
    /// The molecule's bounding sphere and the revision it was measured at.
    /// Recomputing it is O(atoms), and frustum-culling periodic images needs it
    /// every frame.
    molecule_bounds: Option<(u64, Vec3, f32)>,
    /// Reusable CPU scratch buffers for the atom and stick instances, kept
    /// across frames so trajectory playback refills them without reallocating.
    scratch_circle_instances: Vec<CircleInstance>,
    scratch_stick_instances: Vec<CylinderInstance>,
    /// Per-atom packed colours the sticks are coloured from.
    scratch_atom_colors: Vec<u32>,
    /// Reusable CPU scratch for the instanced `Wireframe` geometry.
    scratch_bond_line_instances: Vec<BondLineInstance>,
    scratch_atom_cross_instances: Vec<AtomCrossInstance>,
    /// Per-atom "has at least one visible bond" flags, rebuilt with the line
    /// instances and kept only to size the cross pass. Retained so a trajectory
    /// frame refills it instead of allocating.
    scratch_bonded_atoms: Vec<bool>,
    /// Silhouette rim for the molecule's surfaces; `None` draws them plain.
    outline: Option<Outline>,
    /// Geometry of a frame with per-atom styles. Untouched (and empty) while
    /// frames have none.
    per_atom: PerAtomGeometry,
    /// `per_atom`'s translucent part in back-to-front order for the view it
    /// was sorted for, and that view: the geometry revision and the
    /// projection's bits.
    translucent_order: TranslucentOrder,
    translucent_order_key: Option<(u64, [u32; 16])>,
}

/// One [`AdditionalRender`]'s retained CPU scratch and GPU buffers.
///
/// Overlay geometry used to be rebuilt into fresh `Vec`s and uploaded to a
/// brand-new `wgpu::Buffer` created *inside the render pass*, every batch, every
/// frame. With several overlays registered that is a steady stream of buffer
/// creation and CPU allocation on the render path; the main molecule has had a
/// cache and reusable scratch for exactly this reason.
#[derive(Default)]
struct AdditionalBatch {
    /// Reused across frames; cleared and refilled by `update_scene`.
    scene: Scene,
    /// The scene's entities baked into world-space triangles.
    vertices: Vec<Vertex>,
    /// The scene's cylinder impostors in the GPU instance layout.
    cylinders: Vec<CylinderInstance>,
    pipeline: GpuPipeline,
    vertex_buffer: Option<wgpu::Buffer>,
    vertex_capacity: usize,
    vertex_count: u32,
    sphere_buffer: Option<wgpu::Buffer>,
    sphere_capacity: usize,
    sphere_count: u32,
    cylinder_buffer: Option<wgpu::Buffer>,
    cylinder_capacity: usize,
    cylinder_count: u32,
    /// World-space bounds of this batch's geometry, or `None` when it drew
    /// nothing. Folded into the frame's bounding sphere so frustum culling
    /// never discards an image whose overlay is on screen even though its atoms
    /// are not.
    bounds: Option<(Vec3, Vec3)>,
    /// Whether this batch has to draw in the translucent phase. Computed once
    /// when the batch is rebuilt rather than by rescanning every vertex and
    /// every impostor on every frame.
    translucent: bool,
    /// What [`AdditionalRender::revision`] returned when this batch was last
    /// built. `None` means the overlay does not report one, so it is rebuilt
    /// every frame.
    revision: Option<u64>,
    /// Whether this batch has ever been built. Distinguishes "revision matches,
    /// reuse the buffers" from "first frame, nothing uploaded yet".
    built: bool,
    /// Set when the CPU geometry changed and the GPU copy is behind it.
    /// Without this a steady overlay would re-upload identical bytes every
    /// frame -- megabytes across the bus for geometry the GPU already has.
    needs_upload: bool,
}

impl OffscreenRenderer {
    pub fn new() -> Self {
        Self::new_with_preference(OffscreenRendererPreference::default())
    }

    #[deprecated(note = "atoms and bonds are ray-traced impostors; use `OffscreenRenderer::new`")]
    pub fn new_with_mesh_resolution(mesh_resolution: usize) -> Self {
        #[allow(deprecated)]
        Self::new_with_preference(OffscreenRendererPreference::with_mesh_resolution(
            mesh_resolution,
        ))
    }

    #[deprecated(note = "atoms and bonds are ray-traced impostors; use `OffscreenRenderer::new`")]
    pub fn new_with_mesh_resolution_and_lod(
        mesh_resolution: usize,
        lod_settings: LodSettings,
    ) -> Self {
        #[allow(deprecated)]
        let mut preference = OffscreenRendererPreference::with_mesh_resolution(mesh_resolution);
        preference.lod_settings = lod_settings;
        Self::new_with_preference(preference)
    }

    pub fn new_with_preference(preference: OffscreenRendererPreference) -> Self {
        Self {
            width: 0,
            height: 0,
            preference,
            color_texture: None,
            depth_texture: None,
            texture_id: None,
            gpu: None,
            geometry_cache_key: None,
            additional_renders: Vec::new(),
            additional_batches: Vec::new(),
            translucent_cache: None,
            molecule_bounds: None,
            scratch_circle_instances: Vec::new(),
            scratch_stick_instances: Vec::new(),
            scratch_atom_colors: Vec::new(),
            scratch_bond_line_instances: Vec::new(),
            scratch_atom_cross_instances: Vec::new(),
            scratch_bonded_atoms: Vec::new(),
            outline: None,
            per_atom: PerAtomGeometry::default(),
            translucent_order: TranslucentOrder::default(),
            translucent_order_key: None,
        }
    }

    /// Remembered and reported back by [`Self::mesh_resolution`], and nothing
    /// else: every atom and bond is a ray-traced impostor, exact at any zoom.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh resolution")]
    pub fn set_mesh_resolution(&mut self, mesh_resolution: usize) {
        self.preference.mesh_resolution = mesh_resolution.max(3);
    }

    /// The value last given to [`Self::set_mesh_resolution`] (3 by default).
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh resolution")]
    pub fn mesh_resolution(&self) -> usize {
        self.preference.mesh_resolution
    }

    /// The settings last given to [`Self::set_lod_settings`].
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn lod_settings(&self) -> LodSettings {
        self.preference.lod_settings
    }

    /// Remembered and reported back by [`Self::lod_settings`], and nothing
    /// else.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn set_lod_settings(&mut self, lod_settings: LodSettings) {
        self.preference.lod_settings = lod_settings;
    }

    pub fn render_style(&self) -> RenderStyle {
        self.preference.render_style()
    }

    /// The value last given to [`Self::set_is_low_mode`]; it changes nothing
    /// that is drawn.
    #[deprecated(note = "there is no low (line) mode any more; every style is drawn in full")]
    pub fn is_low_mode(&self) -> bool {
        self.preference.is_low_mode
    }

    pub fn set_render_style(&mut self, render_style: RenderStyle) {
        if self.preference.render_style() != render_style {
            self.preference.set_render_style(render_style);
            self.geometry_cache_key = None;
        }
    }

    /// Remembered and reported back by [`Self::is_low_mode`], and nothing
    /// else. `BallStick` used to drop to lines in low mode; its impostors are
    /// cheaper than those lines were.
    #[deprecated(note = "there is no low (line) mode any more; every style is drawn in full")]
    pub fn set_is_low_mode(&mut self, low: bool) {
        self.preference.is_low_mode = low;
    }

    /// The silhouette outline drawn around the molecule's atoms and bonds, if
    /// any.
    pub fn outline(&self) -> Option<Outline> {
        self.outline
    }

    /// Draw a line along the silhouettes of the molecule's atoms and bonds in
    /// [`RenderStyle::Circles`] and [`RenderStyle::BallStick`], or pass `None`
    /// (the default) for none. It is
    /// ignored in [`RenderStyle::Wireframe`], and overlays from additional
    /// renders are never outlined. See [`Outline`] for how it is drawn.
    ///
    /// With per-atom styles ([`RenderFrameState::atom_styles`]) the balls,
    /// spheres and sticks of every atom are outlined whatever the global
    /// style; lines never are, and a translucent atom's rim fades with it.
    ///
    /// Only a uniform and the pipeline choice change, so this is cheap to
    /// toggle every frame and does not rebuild any geometry.
    pub fn set_outline(&mut self, outline: Option<Outline>) {
        self.outline = outline;
    }

    pub fn preference(&self) -> OffscreenRendererPreference {
        self.preference
    }

    pub fn set_preference(&mut self, preference: OffscreenRendererPreference) {
        if self.preference == preference {
            return;
        }
        if self.preference.render_style() != preference.render_style() {
            self.geometry_cache_key = None;
        }
        self.preference = preference;
    }

    pub fn texture_id(&self) -> Option<TextureId> {
        self.texture_id
    }

    /// Current color-target size in pixels, or `(0, 0)` before the first
    /// [`Self::ensure_resources`].
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Copy the color target back to the CPU as tightly packed, top-down RGBA8
    /// rows (`width * height * 4` bytes).
    ///
    /// The bytes are the raw target contents, which are **premultiplied** wherever
    /// anything translucent was drawn: the pipelines blend with
    /// [`wgpu::BlendState::ALPHA_BLENDING`], so a fragment of opacity `a` over a
    /// transparent clear lands as `rgb = a * color`, `alpha = a`. Callers writing
    /// a PNG have to divide the color through by alpha first — that is what
    /// [`crate::InteractiveMoleculeViewport::render_image`] does. With an opaque
    /// background every pixel comes back at `alpha = 1` and the distinction
    /// disappears.
    ///
    /// Blocks until the GPU finishes the copy, so call it for an explicit export
    /// rather than per frame.
    pub fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
        let texture = self
            .color_texture
            .as_ref()
            .ok_or_else(|| "No color target to read; render a frame first".to_string())?;
        let (width, height) = (self.width, self.height);
        if width == 0 || height == 0 {
            return Err("Color target has zero size".to_string());
        }

        // `copy_texture_to_buffer` requires each row to start on a 256-byte
        // boundary, so the staging buffer is padded and the rows are compacted
        // again after mapping.
        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;

        let device = &render_state.device;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen-readback"),
            size: (padded as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("offscreen-readback-encoder"),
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

        let mut out = Vec::with_capacity((unpadded as usize) * (height as usize));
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

    pub fn ensure_resources(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("Offscreen size must be non-zero".to_string());
        }

        if self.gpu.is_none() {
            self.gpu = Some(create_gpu_resources(&render_state.device));
        }

        let needs_rebuild =
            self.color_texture.is_none() || self.width != width || self.height != height;
        if needs_rebuild {
            self.width = width;
            self.height = height;
            self.rebuild_targets(render_state);
        }

        Ok(())
    }

    pub fn add_additional_render(&mut self, render: Box<dyn AdditionalRender>) {
        self.additional_renders.push(render);
        // Keep the retained batches index-aligned with the overlays.
        self.additional_batches.push(AdditionalBatch::default());
    }

    /// The pipeline an overlay batch's baked vertices are drawn with, or
    /// `None` when its [`GpuPipeline`] says it draws impostors only.
    fn additional_vertex_pipeline(
        gpu: &GpuResources,
        pipeline: GpuPipeline,
        depth_write: bool,
    ) -> Option<&wgpu::RenderPipeline> {
        match pipeline {
            GpuPipeline::Triangles => Some(gpu.additional_pipeline.get(depth_write)),
            GpuPipeline::Wireframe => Some(gpu.wire_pipeline.get(depth_write)),
            GpuPipeline::SphereImpostor | GpuPipeline::CylinderImpostor => None,
        }
    }

    pub fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        let color_texture = self
            .color_texture
            .as_ref()
            .ok_or_else(|| "Offscreen color texture is not initialized".to_string())?;
        let depth_texture = self
            .depth_texture
            .as_ref()
            .ok_or_else(|| "Offscreen depth texture is not initialized".to_string())?;

        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let render_style = drawn_style(self.preference.render_style());
        // With per-atom styles every atom and bond half is built by
        // `PerAtomGeometry` and drawn by `draw_per_atom` instead of the
        // global style's builders below. Without them nothing on this path
        // changes.
        let per_atom = frame.atom_styles.is_some() && frame.molecule.is_some();
        // Every style but Wireframe draws one sphere impostor per atom;
        // BallStick adds one cylinder impostor per bond line. Nothing is
        // tessellated, so the cost is a few bytes per atom whatever the zoom.
        let use_lines = !per_atom && matches!(render_style, RenderStyle::Wireframe);
        let use_sticks = !per_atom && matches!(render_style, RenderStyle::BallStick);
        // Per-atom frames draw every sphere exact (ray traced), so that balls,
        // spheres and the sticks between them meet at their true depths.
        let circles = !per_atom && matches!(render_style, RenderStyle::Circles);

        // Instances don't depend on the camera, so rebuild them only when the
        // molecule/style/color/positions change — not every frame. The
        // revision in cache_key catches in-place trajectory updates. Refill
        // the reusable scratch Vecs (moved out to avoid reallocation) so an
        // idle 500k-atom view, and equal-size trajectory frames, don't churn.
        let cache_key = self.build_geometry_cache_key(frame);
        let cache_miss = self.geometry_cache_key != Some(cache_key);
        let rebuild_spheres = !per_atom && !use_lines && cache_miss;
        let rebuild_sticks = use_sticks && cache_miss;
        let rebuild_lines = use_lines && cache_miss;
        let rebuild_per_atom = per_atom && cache_miss;
        // Decided here, before `gpu` takes a mutable borrow of `self`. A
        // per-atom frame sorts its opaque and translucent parts itself.
        let molecule_translucent = !per_atom && self.molecule_translucency(frame);
        let rim = if per_atom {
            // Some atoms may have surfaces whatever the global style is.
            self.outline.is_some_and(|o| o.is_visible())
        } else {
            outline_rim(self.outline, render_style)
        };
        let eye = eye_from_view_proj(&frame.view_proj)
            .or(frame.camera_position)
            .unwrap_or(Vec3::new(0.0, 0.0, 0.0));

        if rebuild_per_atom {
            self.per_atom
                .fill(frame, AtomMode::from_render_style(render_style));
        }
        // The translucent part is re-sorted whenever the view or the
        // geometry changes; a still frame reuses the last order.
        let has_translucent = per_atom && self.per_atom.has_translucent();
        let order_key = (frame.geometry_revision, frame.view_proj.map(f32::to_bits));
        let sort_translucent =
            has_translucent && (rebuild_per_atom || self.translucent_order_key != Some(order_key));
        if sort_translucent {
            self.translucent_order
                .sort(&self.per_atom, eye, frame.camera_forward.to_normalized());
            self.translucent_order_key = Some(order_key);
        }

        let mut circle_scratch = std::mem::take(&mut self.scratch_circle_instances);
        let mut stick_scratch = std::mem::take(&mut self.scratch_stick_instances);
        let mut color_scratch = std::mem::take(&mut self.scratch_atom_colors);
        let mut bond_line_scratch = std::mem::take(&mut self.scratch_bond_line_instances);
        let mut cross_scratch = std::mem::take(&mut self.scratch_atom_cross_instances);
        let mut bonded_scratch = std::mem::take(&mut self.scratch_bonded_atoms);
        if rebuild_spheres {
            Self::fill_impostor_instances(&mut circle_scratch, render_style, frame);
        }
        if rebuild_sticks {
            // An opaque stick is trimmed to what can be seen outside its
            // balls; through a translucent ball the whole stick shows.
            fill_stick_instances(
                &mut stick_scratch,
                &mut color_scratch,
                frame,
                !molecule_translucent,
            );
        }
        if rebuild_lines {
            Self::fill_line_instances(
                &mut bond_line_scratch,
                &mut cross_scratch,
                &mut bonded_scratch,
                frame,
            );
        }

        // Rebuild every overlay's CPU geometry into its retained scratch. The
        // buffers keep their capacity across frames, so a steady overlay costs
        // no allocation here.
        //
        // `additional_batches` is a direct field rather than something reached
        // through a `&mut self` method on purpose: the render pass below holds
        // `self.gpu` mutably while still reading `self.preference`, and only
        // disjoint field borrows make that legal.
        for (index, additional) in self.additional_renders.iter().enumerate() {
            let batch = &mut self.additional_batches[index];

            // An overlay that reports an unchanged revision cannot draw
            // anything different, so its retained buffers are still correct and
            // the whole rebuild is skipped. For overlays whose cost scales with
            // the structure -- an index group covering the system, a surface
            // point cloud -- this is the difference between milliseconds of CPU
            // per frame and nothing at all, on every frame where the user is
            // only moving the camera.
            let revision = additional.revision(frame);
            if batch.built && revision.is_some() && revision == batch.revision {
                continue;
            }
            batch.revision = revision;
            batch.built = true;
            batch.needs_upload = true;

            batch.scene.clear();
            additional.update_scene(&mut batch.scene, frame);
            batch.pipeline = additional.gpu_pipeline();

            batch.vertices.clear();
            append_scene_triangles(&batch.scene, &mut batch.vertices, MAX_RENDER_VERTICES);

            batch.cylinders.clear();
            batch
                .cylinders
                .extend(batch.scene.cylinder_impostors.iter().map(|c| {
                    let color = pack_rgba(c.color);
                    CylinderInstance {
                        a: c.start,
                        radius: c.radius,
                        b: c.end,
                        split: 0.0,
                        color_a: color,
                        color_b: color,
                    }
                }));

            // Bounds (for frustum culling) and the draw phase in one pass over
            // the geometry, rather than one pass each.
            let mut bounds: Option<(Vec3, Vec3)> = None;
            let mut translucent = false;
            let mut grow = |point: Vec3| match &mut bounds {
                None => bounds = Some((point, point)),
                Some((min, max)) => {
                    min.x = min.x.min(point.x);
                    min.y = min.y.min(point.y);
                    min.z = min.z.min(point.z);
                    max.x = max.x.max(point.x);
                    max.y = max.y.max(point.y);
                    max.z = max.z.max(point.z);
                }
            };
            if Self::additional_vertex_pipeline_draws(batch.pipeline) {
                for vertex in &batch.vertices {
                    grow(Vec3::new(
                        vertex.position[0],
                        vertex.position[1],
                        vertex.position[2],
                    ));
                    translucent |= vertex.color[3] < 1.0;
                }
            }
            for sphere in &batch.scene.sphere_impostors {
                let center = Vec3::new(sphere.center[0], sphere.center[1], sphere.center[2]);
                let radius = Vec3::new(sphere.radius, sphere.radius, sphere.radius);
                grow(center - radius);
                grow(center + radius);
                translucent |= sphere.color[3] < 1.0;
            }
            for cylinder in &batch.scene.cylinder_impostors {
                let radius = Vec3::new(cylinder.radius, cylinder.radius, cylinder.radius);
                for end in [cylinder.start, cylinder.end] {
                    let end = Vec3::new(end[0], end[1], end[2]);
                    grow(end - radius);
                    grow(end + radius);
                }
                translucent |= cylinder.color[3] < 1.0;
            }
            batch.bounds = bounds;
            batch.translucent = translucent;
        }

        // Measured here, before `gpu` takes a mutable borrow of `self`: the
        // overlay batches above are already rebuilt, and caching the molecule's
        // half needs `&mut self`.
        let cull_sphere = frame
            .periodic_images
            .filter(|images| images.len() > 1)
            .and_then(|_| self.frame_bounding_sphere(frame));

        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| "Offscreen GPU resources are not initialized".to_string())?;

        if rebuild_spheres {
            gpu.circles_instance_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut gpu.circles_instance_buffer,
                &mut gpu.circles_instance_capacity,
                "offscreen-circles-instance-buffer",
                &circle_scratch,
            );
            self.geometry_cache_key = Some(cache_key);
        }

        if rebuild_sticks {
            gpu.stick_instance_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut gpu.stick_instance_buffer,
                &mut gpu.stick_instance_capacity,
                "offscreen-stick-instance-buffer",
                &stick_scratch,
            );
            self.geometry_cache_key = Some(cache_key);
        }

        if rebuild_per_atom {
            let geometry = &self.per_atom;
            let (device, queue) = (&render_state.device, &render_state.queue);
            gpu.circles_instance_count = upload_instances(
                device,
                queue,
                &mut gpu.circles_instance_buffer,
                &mut gpu.circles_instance_capacity,
                "offscreen-circles-instance-buffer",
                &geometry.spheres,
            );
            gpu.stick_instance_count = upload_instances(
                device,
                queue,
                &mut gpu.stick_instance_buffer,
                &mut gpu.stick_instance_capacity,
                "offscreen-stick-instance-buffer",
                &geometry.sticks,
            );
            gpu.bond_line_count = upload_instances(
                device,
                queue,
                &mut gpu.bond_line_buffer,
                &mut gpu.bond_line_capacity,
                "offscreen-bond-line-buffer",
                &geometry.lines,
            );
            gpu.atom_cross_count = upload_instances(
                device,
                queue,
                &mut gpu.atom_cross_buffer,
                &mut gpu.atom_cross_capacity,
                "offscreen-atom-cross-buffer",
                &geometry.crosses,
            );
            self.geometry_cache_key = Some(cache_key);
        }

        if sort_translucent {
            let order = &self.translucent_order;
            let (device, queue) = (&render_state.device, &render_state.queue);
            let buffers = &mut gpu.translucent;
            upload_instances(
                device,
                queue,
                &mut buffers.spheres,
                &mut buffers.sphere_capacity,
                "offscreen-translucent-sphere-buffer",
                &order.spheres,
            );
            upload_instances(
                device,
                queue,
                &mut buffers.sticks,
                &mut buffers.stick_capacity,
                "offscreen-translucent-stick-buffer",
                &order.sticks,
            );
            upload_instances(
                device,
                queue,
                &mut buffers.lines,
                &mut buffers.line_capacity,
                "offscreen-translucent-line-buffer",
                &order.lines,
            );
            upload_instances(
                device,
                queue,
                &mut buffers.crosses,
                &mut buffers.cross_capacity,
                "offscreen-translucent-cross-buffer",
                &order.crosses,
            );
        }
        let translucent_runs: &[DepthRun<TranslucentKind>] = if has_translucent {
            &self.translucent_order.runs
        } else {
            &[]
        };

        if rebuild_lines {
            gpu.bond_line_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut gpu.bond_line_buffer,
                &mut gpu.bond_line_capacity,
                "offscreen-bond-line-buffer",
                &bond_line_scratch,
            );
            gpu.atom_cross_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut gpu.atom_cross_buffer,
                &mut gpu.atom_cross_capacity,
                "offscreen-atom-cross-buffer",
                &cross_scratch,
            );
            self.geometry_cache_key = Some(cache_key);
        }

        // Upload the overlay batches before the pass opens. `upload_instances`
        // reuses the existing buffer whenever the new data fits, so a steady
        // overlay costs one `write_buffer` instead of creating a buffer per
        // batch per frame from inside the render pass.
        for batch in &mut self.additional_batches {
            // Only the batches whose CPU geometry actually changed. The rest
            // still have their previous upload on the GPU.
            if !batch.needs_upload {
                continue;
            }
            batch.needs_upload = false;

            batch.vertex_count = if batch.vertices.is_empty()
                || !Self::additional_vertex_pipeline_draws(batch.pipeline)
            {
                0
            } else {
                upload_instances(
                    &render_state.device,
                    &render_state.queue,
                    &mut batch.vertex_buffer,
                    &mut batch.vertex_capacity,
                    "offscreen-additional-vertex-buffer",
                    &batch.vertices,
                )
            };

            batch.sphere_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut batch.sphere_buffer,
                &mut batch.sphere_capacity,
                "offscreen-additional-sphere-instance-buffer",
                &batch.scene.sphere_impostors,
            );

            batch.cylinder_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut batch.cylinder_buffer,
                &mut batch.cylinder_capacity,
                "offscreen-additional-cylinder-instance-buffer",
                &batch.cylinders,
            );
        }

        let focal = 1.0 / (frame.fov_y * 0.5).tan();
        let (outline_px, outline_color) = outline_uniforms(self.outline.filter(|_| rim));
        let uniforms = Uniforms {
            view_proj: frame.view_proj,
            viewport: [self.width as f32, self.height as f32],
            focal,
            outline_px,
            outline_color,
            camera_right: [
                frame.camera_right.x,
                frame.camera_right.y,
                frame.camera_right.z,
                0.0,
            ],
            camera_up: [frame.camera_up.x, frame.camera_up.y, frame.camera_up.z, 0.0],
            camera_forward: [
                frame.camera_forward.x,
                frame.camera_forward.y,
                frame.camera_forward.z,
                0.0,
            ],
            eye: [
                eye.x,
                eye.y,
                eye.z,
                pixels_per_unit(&frame.view_proj, self.height as f32),
            ],
            eye_clip: transform_point(&frame.view_proj, eye),
        };
        render_state
            .queue
            .write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // One aligned uniform slot per periodic image that survives culling. The
        // geometry is already uploaded and is not touched: a drawn image costs
        // 16 bytes here and a `set_bind_group` in the pass below.
        //
        // Culling matters more than it looks. An off-screen image is not free:
        // the GPU still runs the vertex shader over every instance before
        // discarding it at the clip stage, so a 3x3x3 tiling of a large molecule
        // would shade 27x the geometry however far in the camera is zoomed.
        let image_offsets: Vec<u32> = {
            let translations: Vec<Vec3> = frame
                .periodic_images
                .map(|images| images.translations().collect())
                .unwrap_or_else(|| vec![Vec3::new(0.0, 0.0, 0.0)]);

            let cull = cull_sphere.map(|(center, radius)| {
                (
                    crate::frustum::Frustum::from_view_proj(&frame.view_proj),
                    center,
                    radius,
                )
            });

            translations
                .iter()
                .filter(|translation| match &cull {
                    Some((frustum, center, radius)) => {
                        frustum.intersects_sphere(*center + **translation, *radius)
                    }
                    None => true,
                })
                .enumerate()
                .map(|(index, translation)| {
                    let offset = index as u32 * gpu.image_stride;
                    render_state.queue.write_buffer(
                        &gpu.image_buffer,
                        offset as u64,
                        bytemuck::bytes_of(&gpu::ImageUniform {
                            translation: [translation.x, translation.y, translation.z],
                            _pad: 0.0,
                        }),
                    );
                    offset
                })
                .collect()
        };

        let mut encoder =
            render_state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("offscreen-render-encoder"),
                });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("offscreen-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: frame.clear_color[0] as f64,
                            g: frame.clear_color[1] as f64,
                            b: frame.clear_color[2] as f64,
                            a: frame.clear_color[3] as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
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

            // Draw every opaque thing before every translucent thing.
            //
            // Both groups depth-*test*, only the opaque group depth-*writes*, so
            // this is the usual ordering for mixed geometry: the opaque pass
            // establishes the depth buffer, then translucent fragments are
            // correctly hidden where opaque geometry is in front of them and
            // blended over it where they are in front.
            //
            // Drawing in registration order instead let an opaque batch that
            // came later overwrite translucent geometry sitting *in front* of it,
            // because the translucent draw had written no depth to reject it —
            // a faded molecule in front of an opaque NDX group simply vanished.
            //
            // Translucent-vs-translucent is still draw-order dependent; this
            // renderer does no depth sorting and no order-independent
            // transparency.
            // Every pipeline in this pass reads the same uniforms at group 0, so
            // bind once up front. It has to be outside the phase loop below:
            // when the molecule is translucent the opaque phase skips its draw
            // block entirely, and binding in there left the opaque additional
            // batches with no bind group at all (a wgpu validation failure).
            pass.set_bind_group(0, &gpu.uniform_bind_group, &[]);

            // Overlay spheres share the molecule's sphere pipeline: the
            // `Circles` approximation while the molecule is drawn that way (so
            // a highlight and its atom keep one depth mapping), the exact
            // ray-traced spheres otherwise.
            let overlay_spheres = |depth_write: bool| {
                if circles {
                    gpu.circles_pipeline.get(depth_write)
                } else {
                    gpu.sphere_pipeline.get(depth_write)
                }
            };

            // Periodic images replay the identical draws with a different
            // translation, selected by the dynamic offset into the image
            // uniform. The image loop sits *inside* the phase loop so the
            // opaque-before-translucent ordering still holds across the whole
            // tiling rather than only within one image.
            for translucent_phase in [false, true] {
                for &image_offset in &image_offsets {
                    pass.set_bind_group(1, &gpu.image_bind_group, &[image_offset]);
                    if per_atom {
                        Self::draw_per_atom(
                            &mut pass,
                            gpu,
                            rim,
                            translucent_phase,
                            translucent_runs,
                        );
                    } else if molecule_translucent == translucent_phase {
                        let depth_write = !molecule_translucent;

                        if use_lines {
                            // Two instanced draws, no baked vertices: four vertices
                            // per bond (its two half-coloured halves) and six per
                            // atom that no visible bond reaches.
                            if gpu.bond_line_count > 0 {
                                if let Some(buffer) = &gpu.bond_line_buffer {
                                    pass.set_pipeline(gpu.bond_line_pipeline.get(depth_write));
                                    pass.set_vertex_buffer(0, buffer.slice(..));
                                    pass.draw(0..4, 0..gpu.bond_line_count);
                                }
                            }
                            if gpu.atom_cross_count > 0 {
                                if let Some(buffer) = &gpu.atom_cross_buffer {
                                    pass.set_pipeline(gpu.atom_cross_pipeline.get(depth_write));
                                    pass.set_vertex_buffer(0, buffer.slice(..));
                                    pass.draw(0..6, 0..gpu.atom_cross_count);
                                }
                            }
                        } else {
                            // Sticks first, then the balls: the order the old mesh
                            // baked them in, which is what a translucent molecule
                            // (drawn without depth writes) blends by.
                            if use_sticks && gpu.stick_instance_count > 0 {
                                if let Some(buffer) = &gpu.stick_instance_buffer {
                                    let sticks = if rim {
                                        &gpu.cylinder_outlined_pipeline
                                    } else {
                                        &gpu.cylinder_pipeline
                                    };
                                    pass.set_pipeline(sticks.get(depth_write));
                                    pass.set_vertex_buffer(0, buffer.slice(..));
                                    pass.draw(0..CYLINDER_VERTICES, 0..gpu.stick_instance_count);
                                }
                            }
                            if gpu.circles_instance_count > 0 {
                                if let Some(buffer) = &gpu.circles_instance_buffer {
                                    if circles {
                                        let pipeline = if rim {
                                            &gpu.circles_outlined_pipeline
                                        } else {
                                            &gpu.circles_pipeline
                                        };
                                        pass.set_pipeline(pipeline.get(depth_write));
                                        pass.set_vertex_buffer(
                                            0,
                                            gpu.circles_quad_buffer.slice(..),
                                        );
                                        pass.set_vertex_buffer(1, buffer.slice(..));
                                        pass.draw(0..6, 0..gpu.circles_instance_count);
                                    } else {
                                        let pipeline = if rim {
                                            &gpu.sphere_outlined_pipeline
                                        } else {
                                            &gpu.sphere_pipeline
                                        };
                                        pass.set_pipeline(pipeline.get(depth_write));
                                        pass.set_vertex_buffer(0, buffer.slice(..));
                                        pass.draw(
                                            0..SPHERE_VERTICES,
                                            0..gpu.circles_instance_count,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    for batch in &self.additional_batches {
                        if batch.translucent != translucent_phase {
                            continue;
                        }
                        let depth_write = !batch.translucent;

                        if batch.vertex_count > 0 {
                            if let (Some(vertex_buffer), Some(pipeline)) = (
                                &batch.vertex_buffer,
                                Self::additional_vertex_pipeline(gpu, batch.pipeline, depth_write),
                            ) {
                                pass.set_pipeline(pipeline);
                                pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                                pass.draw(0..batch.vertex_count, 0..1);
                            }
                        }

                        if batch.cylinder_count > 0 {
                            if let Some(buffer) = &batch.cylinder_buffer {
                                pass.set_pipeline(gpu.cylinder_overlay_pipeline.get(depth_write));
                                pass.set_vertex_buffer(0, buffer.slice(..));
                                pass.draw(0..CYLINDER_VERTICES, 0..batch.cylinder_count);
                            }
                        }

                        if batch.sphere_count > 0 {
                            if let Some(sphere_buffer) = &batch.sphere_buffer {
                                pass.set_pipeline(overlay_spheres(depth_write));
                                if circles {
                                    pass.set_vertex_buffer(0, gpu.circles_quad_buffer.slice(..));
                                    pass.set_vertex_buffer(1, sphere_buffer.slice(..));
                                    pass.draw(0..6, 0..batch.sphere_count);
                                } else {
                                    pass.set_vertex_buffer(0, sphere_buffer.slice(..));
                                    pass.draw(0..SPHERE_VERTICES, 0..batch.sphere_count);
                                }
                            }
                        }
                    }
                }
            }
        }

        render_state.queue.submit(std::iter::once(encoder.finish()));

        // Return the scratch buffers (with their grown capacity) so the next
        // frame refills them without reallocating.
        self.scratch_circle_instances = circle_scratch;
        self.scratch_stick_instances = stick_scratch;
        self.scratch_atom_colors = color_scratch;
        self.scratch_bond_line_instances = bond_line_scratch;
        self.scratch_atom_cross_instances = cross_scratch;
        self.scratch_bonded_atoms = bonded_scratch;
        Ok(())
    }

    /// Draw a per-atom frame's molecule: in the opaque phase every opaque
    /// line, cross, stick and sphere, writing depth; in the translucent phase
    /// the translucent ones back to front (`runs`, see [`TranslucentOrder`]),
    /// depth-tested but writing no depth, so everything behind them shows
    /// through. Spheres are always the exact ray-traced impostors.
    fn draw_per_atom(
        pass: &mut wgpu::RenderPass<'_>,
        gpu: &GpuResources,
        rim: bool,
        translucent_phase: bool,
        runs: &[DepthRun<TranslucentKind>],
    ) {
        let sticks = if rim {
            &gpu.cylinder_outlined_pipeline
        } else {
            &gpu.cylinder_pipeline
        };
        let spheres = if rim {
            &gpu.sphere_outlined_pipeline
        } else {
            &gpu.sphere_pipeline
        };
        if !translucent_phase {
            let draws = [
                (
                    gpu.bond_line_pipeline.get(true),
                    &gpu.bond_line_buffer,
                    4,
                    gpu.bond_line_count,
                ),
                (
                    gpu.atom_cross_pipeline.get(true),
                    &gpu.atom_cross_buffer,
                    6,
                    gpu.atom_cross_count,
                ),
                (
                    sticks.get(true),
                    &gpu.stick_instance_buffer,
                    CYLINDER_VERTICES,
                    gpu.stick_instance_count,
                ),
                (
                    spheres.get(true),
                    &gpu.circles_instance_buffer,
                    SPHERE_VERTICES,
                    gpu.circles_instance_count,
                ),
            ];
            for (pipeline, buffer, vertices, count) in draws {
                if let (Some(buffer), true) = (buffer, count > 0) {
                    pass.set_pipeline(pipeline);
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    pass.draw(0..vertices, 0..count);
                }
            }
            return;
        }
        let buffers = &gpu.translucent;
        for run in runs {
            let (pipeline, buffer, vertices) = match run.kind {
                TranslucentKind::Line => (gpu.bond_line_pipeline.get(false), &buffers.lines, 4),
                TranslucentKind::Cross => (gpu.atom_cross_pipeline.get(false), &buffers.crosses, 6),
                TranslucentKind::Stick => (sticks.get(false), &buffers.sticks, CYLINDER_VERTICES),
                TranslucentKind::Sphere => (spheres.get(false), &buffers.spheres, SPHERE_VERTICES),
            };
            if let Some(buffer) = buffer {
                pass.set_pipeline(pipeline);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..vertices, run.start..run.end);
            }
        }
    }

    /// Whether a batch on `pipeline` draws its baked vertices at all.
    fn additional_vertex_pipeline_draws(pipeline: GpuPipeline) -> bool {
        matches!(pipeline, GpuPipeline::Triangles | GpuPipeline::Wireframe)
    }

    pub fn render_frame(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        molecule: Option<&Molecule>,
        view_proj: [f32; 16],
        color_fn: ColorFn,
        additionalstate: Option<SharedRenderStates>,
    ) -> Result<(), String> {
        let frame = RenderFrameState::new(
            molecule,
            view_proj,
            None,
            std::f32::consts::FRAC_PI_4,
            lin_alg::f32::Vec3::new(1.0, 0.0, 0.0),
            lin_alg::f32::Vec3::new(0.0, 1.0, 0.0),
            lin_alg::f32::Vec3::new(0.0, 0.0, 1.0),
            color_fn,
            additionalstate.as_ref(),
            self.preference.render_style(),
            self.preference.mesh_resolution,
            self.preference.is_low_mode,
            1.0,
        );
        self.render_frame_with_state(render_state, &frame)
    }

    /// Always `false`: there is no LOD left to act on a submitted distance, so
    /// a caller that asks before computing one (as it should) skips the
    /// O(atoms) `Molecule::center()` it would cost.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn lod_enabled(&self) -> bool {
        false
    }

    /// Does nothing.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn submit_lod_distance(&self, _distance: f32) {}

    /// Does nothing: nothing changes the (absent) mesh resolution behind the
    /// caller's back any more, so an export has nothing to lock.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn set_lod_locked(&mut self, _locked: bool) {}

    pub fn free_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        if let Some(id) = self.texture_id.take() {
            let mut renderer = render_state.renderer.write();
            renderer.free_texture(&id);
        }
    }

    fn rebuild_targets(&mut self, render_state: &egui_wgpu::RenderState) {
        let device = &render_state.device;

        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen-color"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            // COPY_SRC so `read_rgba` can pull the frame back to the CPU for
            // image export. Without it the copy fails wgpu validation.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen-depth"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24Plus,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        {
            let mut renderer = render_state.renderer.write();
            if let Some(id) = self.texture_id {
                renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    &color_view,
                    wgpu::FilterMode::Linear,
                    id,
                );
            } else {
                self.texture_id = Some(renderer.register_native_texture(
                    device,
                    &color_view,
                    wgpu::FilterMode::Linear,
                ));
            }
        }

        self.color_texture = Some(color_texture);
        self.depth_texture = Some(depth_texture);
    }

    /// Fill the `Wireframe` style's two instance arrays: one per bond, and one
    /// per atom that no visible bond reaches.
    ///
    /// This replaces a CPU bake of world-space line vertices. That bake cost 6
    /// vertices (240 bytes) per *atom* for a fixed-size cross plus 2 per bond,
    /// and at MD scale the crosses were ~82% of every line drawn — invisible at
    /// any zoom that fits the system on screen. Here a bonded atom emits
    /// nothing of its own, and a bond is 32 bytes that the shader expands into
    /// its two half-coloured halves.
    fn fill_line_instances(
        bonds_out: &mut Vec<BondLineInstance>,
        crosses_out: &mut Vec<AtomCrossInstance>,
        bonded: &mut Vec<bool>,
        frame: &RenderFrameState<'_>,
    ) {
        bonds_out.clear();
        crosses_out.clear();
        bonded.clear();
        let Some(mol) = frame.molecule else {
            return;
        };

        let opacity = frame.molecule_opacity;
        let atom_color = |index: usize| -> u32 {
            let base = frame
                .atom_colors
                .and_then(|colors| colors.get(index).copied())
                .unwrap_or_else(|| {
                    let c = (frame.color_fn)(&mol.atoms[index], false);
                    [c.0, c.1, c.2, c.3]
                });
            pack_rgba([base[0], base[1], base[2], base[3] * opacity])
        };

        bonded.resize(mol.atoms.len(), false);
        bonds_out.reserve(mol.bonds.len().min(MAX_LINE_INSTANCES));

        for bond in &mol.bonds {
            let (index_a, index_b) = bond.endpoints();
            if !frame.is_atom_visible(index_a) || !frame.is_atom_visible(index_b) {
                continue;
            }
            let Some((a, b)) = mol.bond_endpoints(bond) else {
                continue;
            };
            // Marked only for bonds that are actually drawn, and marked even
            // once the instance budget is spent. An atom whose bonds were all
            // hidden has nothing drawn for it and should take a cross, or it
            // would be shown and yet invisible; an atom whose bonds were
            // dropped for want of room already has geometry nearby, so it
            // should not sprout one.
            bonded[index_a] = true;
            bonded[index_b] = true;
            if bonds_out.len() >= MAX_LINE_INSTANCES {
                continue;
            }
            if (b - a).magnitude() < 1e-3 {
                continue;
            }
            bonds_out.push(BondLineInstance {
                a: [a.x, a.y, a.z],
                color_a: atom_color(index_a),
                b: [b.x, b.y, b.z],
                color_b: atom_color(index_b),
            });
        }

        for (index, atom) in mol.atoms.iter().enumerate() {
            if bonded[index] || !frame.is_atom_visible(index) {
                continue;
            }
            if crosses_out.len() >= MAX_LINE_INSTANCES {
                break;
            }
            crosses_out.push(AtomCrossInstance {
                center: [atom.position.x, atom.position.y, atom.position.z],
                color: atom_color(index),
            });
        }
    }

    /// Fill `out` with one sphere-impostor instance per visible atom, at the
    /// radius the active style draws its atoms with. `render_style` is the
    /// [`drawn_style`]. `out`'s capacity is reused across frames.
    #[allow(deprecated)]
    fn fill_impostor_instances(
        out: &mut Vec<CircleInstance>,
        render_style: RenderStyle,
        frame: &RenderFrameState<'_>,
    ) {
        let opacity = frame.molecule_opacity;
        let radii = frame.atom_radii;
        let colors = frame.atom_colors;
        let visible = frame.visible;
        match render_style {
            RenderStyle::Circles | RenderStyle::BallOnly => fill_circle_instances(
                out,
                frame.molecule,
                frame.color_fn,
                opacity,
                radii,
                colors,
                visible,
            ),
            RenderStyle::BallStick => fill_sphere_instances(
                out,
                frame.molecule,
                frame.color_fn,
                opacity,
                radii,
                colors,
                visible,
                |atom| ball_stick_radius(&atom.element, false),
            ),
            RenderStyle::Wireframe => out.clear(),
        }
    }

    /// A sphere containing everything one image draws: the molecule's atoms and
    /// every overlay's geometry.
    ///
    /// Overlays have to be in it — a simulation box reaches the cell corners,
    /// well past the atoms — or an image whose box edge is on screen while its
    /// atoms are not would be culled and the tiling would come apart at the
    /// edges of the view.
    ///
    /// The molecule half is cached against the geometry revision: it is
    /// O(atoms), and this runs every frame.
    fn frame_bounding_sphere(&mut self, frame: &RenderFrameState<'_>) -> Option<(Vec3, f32)> {
        let molecule_bounds = match self.molecule_bounds {
            Some((revision, center, radius)) if revision == frame.geometry_revision => {
                Some((center, radius))
            }
            _ => {
                let measured = crate::renderer::molecule_bounding_sphere(frame.molecule);
                self.molecule_bounds =
                    measured.map(|(center, radius)| (frame.geometry_revision, center, radius));
                measured
            }
        };

        // Grow it to cover the overlays. They are rebuilt every frame, so their
        // bounds are current by construction.
        crate::renderer::merge_spheres(molecule_bounds, self.overlay_bounding_sphere())
    }

    /// A sphere around the overlay geometry of the last frame (one periodic
    /// image), or `None` when the overlays drew nothing. See
    /// [`crate::MoleculeRenderer::overlay_bounding_sphere`].
    pub fn overlay_bounding_sphere(&self) -> Option<(Vec3, f32)> {
        let mut sphere = None;
        for batch in &self.additional_batches {
            let Some((min, max)) = batch.bounds else {
                continue;
            };
            let batch_center = (min + max) * 0.5;
            let batch_radius = (max - batch_center).magnitude();
            sphere = crate::renderer::merge_spheres(sphere, Some((batch_center, batch_radius)));
        }
        sphere
    }

    /// Whether the molecule belongs in the translucent phase, memoized against
    /// the frame's geometry revision.
    ///
    /// A faded molecule must not stamp the depth buffer, or the atoms behind it
    /// (and any additional render drawn later in this pass) stay depth-culled
    /// no matter how low the alpha goes. Per-atom colors carry their own alpha,
    /// so they have to be checked too -- which is the O(atoms) part.
    fn molecule_translucency(&mut self, frame: &RenderFrameState<'_>) -> bool {
        if let Some((revision, translucent)) = self.translucent_cache {
            if revision == frame.geometry_revision {
                return translucent;
            }
        }

        let translucent = frame.molecule_opacity < 1.0
            || frame
                .atom_colors
                .is_some_and(|colors| colors.iter().any(|color| color[3] < 1.0));
        self.translucent_cache = Some((frame.geometry_revision, translucent));
        translucent
    }

    fn build_geometry_cache_key(&self, frame: &RenderFrameState<'_>) -> GeometryCacheKey {
        GeometryCacheKey {
            geometry_revision: frame.geometry_revision,
            // BallOnly and Circles build the same instances.
            render_style: drawn_style(self.preference.render_style()),
            per_atom: frame.atom_styles.is_some(),
        }
    }
}

/// The eye: the world point whose clip `x`, `y` and `w` are all zero, i.e. the
/// centre of projection of `view_proj` (column-major). Solved in `f64` so a
/// far camera keeps its precision. `None` for a projection without a finite
/// centre (orthographic) or a degenerate matrix.
pub(crate) fn eye_from_view_proj(m: &[f32; 16]) -> Option<Vec3> {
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
    if !d.is_finite() || d.abs() < 1e-20 {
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
    out.iter()
        .all(|v| v.is_finite())
        .then(|| Vec3::new(out[0] as f32, out[1] as f32, out[2] as f32))
}

/// `m * (p, 1)` for a column-major `m`.
fn transform_point(m: &[f32; 16], p: Vec3) -> [f32; 4] {
    let row = |r: usize| m[r] * p.x + m[4 + r] * p.y + m[8 + r] * p.z + m[12 + r];
    [row(0), row(1), row(2), row(3)]
}

/// Pixels a world length spans, per unit of clip `w`, along the target's
/// height: a length `L` at clip depth `w` covers `L * pixels_per_unit / w`
/// pixels. Read off the matrix itself, so a cropped export projection is
/// measured correctly.
fn pixels_per_unit(m: &[f32; 16], height: f32) -> f32 {
    let y = [m[1], m[5], m[9]];
    0.5 * height * (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt()
}

/// Axis-aligned bounds of a point cloud, or `None` when it is empty.
pub(crate) fn bounds_of(points: impl Iterator<Item = Vec3>) -> Option<(Vec3, Vec3)> {
    let mut bounds: Option<(Vec3, Vec3)> = None;
    for p in points {
        match &mut bounds {
            None => bounds = Some((p, p)),
            Some((min, max)) => {
                min.x = min.x.min(p.x);
                min.y = min.y.min(p.y);
                min.z = min.z.min(p.z);
                max.x = max.x.max(p.x);
                max.y = max.y.max(p.y);
                max.z = max.z.max(p.z);
            }
        }
    }
    bounds
}

/// Bake a [`Scene`]'s entities into world-space triangles, appending to `out`.
///
/// Stops early once `max_vertices` is reached rather than growing without
/// bound; the caller clears `out` first, so its capacity is reused frame to
/// frame.
fn append_scene_triangles(scene: &Scene, out: &mut Vec<Vertex>, max_vertices: usize) {
    for entity in &scene.entities {
        let Some(mesh) = scene.meshes.get(entity.mesh) else {
            continue;
        };

        let scale =
            entity
                .scale_partial
                .unwrap_or(Vec3::new(entity.scale, entity.scale, entity.scale));
        let inv_scale = inverse_scale(scale);
        // Fold the entity's opacity into the color's alpha channel so both
        // per-color alpha and the entity-wide opacity affect blending.
        let color = [
            entity.color.0,
            entity.color.1,
            entity.color.2,
            entity.color.3 * entity.opacity,
        ];

        for tri in mesh.indices.as_chunks::<3>().0 {
            if out.len().saturating_add(3) > max_vertices {
                return;
            }

            for &idx in tri {
                let Some(src) = mesh.vertices.get(idx) else {
                    return;
                };

                let position = Vec3::new(src.position[0], src.position[1], src.position[2]);
                out.push(transform_vertex(
                    position,
                    src.normal,
                    entity.position,
                    entity.orientation,
                    scale,
                    inv_scale,
                    color,
                ));
            }
        }
    }
}

impl Default for OffscreenRenderer {
    fn default() -> Self {
        Self::new()
    }
}

/// Lateral offsets of the parallel sticks drawn for a bond of the given order.
///
/// Fixed-size and `Copy`: this is called once per bond on every geometry
/// rebuild, and on a fully-bonded system a `Vec` here meant one heap allocation
/// per bond per frame of trajectory playback. Orders past `MAX_BOND_LINES` are
/// drawn as that many sticks, which is already more than a chemical bond has.
const MAX_BOND_LINES: usize = 6;

#[derive(Clone, Copy)]
struct BondLineOffsets {
    offsets: [f32; MAX_BOND_LINES],
    len: usize,
}

impl IntoIterator for BondLineOffsets {
    type Item = f32;
    type IntoIter = std::iter::Take<std::array::IntoIter<f32, MAX_BOND_LINES>>;
    fn into_iter(self) -> Self::IntoIter {
        self.offsets.into_iter().take(self.len)
    }
}

fn bond_line_offsets(order: usize) -> BondLineOffsets {
    const DEFAULT_BOND_SPACING: f32 = 0.01;
    let count = order.clamp(1, MAX_BOND_LINES);
    let mut offsets = [0.0f32; MAX_BOND_LINES];
    match count {
        1 => {}
        2 => offsets[..2].copy_from_slice(&[-DEFAULT_BOND_SPACING, DEFAULT_BOND_SPACING]),
        3 => offsets[..3].copy_from_slice(&[-DEFAULT_BOND_SPACING, 0.0, DEFAULT_BOND_SPACING]),
        n => {
            let half = (n as f32 - 1.0) * 0.5;
            for (i, slot) in offsets[..n].iter_mut().enumerate() {
                *slot = (i as f32 - half) * DEFAULT_BOND_SPACING;
            }
        }
    }
    BondLineOffsets {
        offsets,
        len: count,
    }
}

/// Componentwise reciprocal of a scale, with zero components mapped to zero.
///
/// Normals transform by the inverse transpose of the model matrix. For a
/// scale-then-rotate transform that reduces to scaling the normal by the
/// reciprocal and then applying the same rotation.
#[inline]
fn inverse_scale(scale: Vec3) -> Vec3 {
    let safe = |v: f32| if v.abs() > 1e-6 { 1.0 / v } else { 0.0 };
    Vec3::new(safe(scale.x), safe(scale.y), safe(scale.z))
}

/// Place one overlay mesh vertex in world space.
///
/// The normal gets the inverse-scale correction: a mesh placed with an
/// extremely non-uniform `scale_partial` (an arbitrary user mesh stretched
/// along one axis) would otherwise be lit as though it were unscaled.
#[inline]
#[allow(clippy::too_many_arguments)]
fn transform_vertex(
    position: Vec3,
    normal: Vec3,
    entity_position: Vec3,
    orientation: lin_alg::f32::Quaternion,
    scale: Vec3,
    inv_scale: Vec3,
    color: [f32; 4],
) -> Vertex {
    let scaled = Vec3::new(
        position.x * scale.x,
        position.y * scale.y,
        position.z * scale.z,
    );
    let world = orientation.rotate_vec(scaled) + entity_position;

    let n_scaled = Vec3::new(
        normal.x * inv_scale.x,
        normal.y * inv_scale.y,
        normal.z * inv_scale.z,
    );
    let n_world = orientation.rotate_vec(n_scaled).to_normalized();

    Vertex {
        position: [world.x, world.y, world.z],
        normal: [n_world.x, n_world.y, n_world.z],
        color,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Element};
    use crate::viewer::{default_color_fn, MoleculeViewer};
    use lin_alg::f32::Vec3;

    fn molecule_with(atom_count: usize) -> Molecule {
        Molecule::from_atoms_bonds(
            (0..atom_count)
                .map(|i| Atom::new(Vec3::new(i as f32 * 0.15, 0.0, 0.0), Element::new("C")))
                .collect(),
            Vec::new(),
        )
    }

    /// Build the cache key the way `render_frame_with_state` does, from a
    /// viewer's current state.
    fn key_for(renderer: &OffscreenRenderer, viewer: &MoleculeViewer) -> GeometryCacheKey {
        let frame = RenderFrameState::new(
            viewer.molecule.as_ref(),
            [0.0; 16],
            None,
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            default_color_fn,
            None,
            RenderStyle::BallStick,
            16,
            false,
            viewer.molecule_opacity,
        )
        .with_geometry_revision(viewer.revision())
        .with_atom_attrs(viewer.atom_radii.as_deref(), viewer.atom_colors.as_deref());

        renderer.build_geometry_cache_key(&frame)
    }

    /// A minimal frame over `molecule`, with an optional visibility mask.
    fn line_frame<'a>(molecule: &'a Molecule, visible: Option<&'a [bool]>) -> RenderFrameState<'a> {
        RenderFrameState::new(
            Some(molecule),
            [0.0; 16],
            None,
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            default_color_fn,
            None,
            RenderStyle::Wireframe,
            16,
            false,
            1.0,
        )
        .with_visible_atoms(visible)
    }

    fn fill_lines(
        molecule: &Molecule,
        visible: Option<&[bool]>,
    ) -> (Vec<BondLineInstance>, Vec<AtomCrossInstance>) {
        let mut bonds = Vec::new();
        let mut crosses = Vec::new();
        let mut bonded = Vec::new();
        OffscreenRenderer::fill_line_instances(
            &mut bonds,
            &mut crosses,
            &mut bonded,
            &line_frame(molecule, visible),
        );
        (bonds, crosses)
    }

    /// Three atoms in a row, the first two bonded, the third isolated.
    fn chain_with_loner() -> Molecule {
        Molecule::from_atoms_bonds(
            vec![
                Atom::new(Vec3::new(0.0, 0.0, 0.0), Element::new("C")),
                Atom::new(Vec3::new(0.15, 0.0, 0.0), Element::new("O")),
                Atom::new(Vec3::new(5.0, 0.0, 0.0), Element::new("N")),
            ],
            vec![crate::molecule::Bond::new(0, 1, 1)],
        )
    }

    #[test]
    fn outline_is_off_by_default_and_settable() {
        let mut renderer = OffscreenRenderer::new();
        assert_eq!(renderer.outline(), None);

        let outline = Outline {
            width_px: 2.5,
            color: [0.2, 0.1, 0.0],
        };
        renderer.set_outline(Some(outline));
        assert_eq!(renderer.outline(), Some(outline));

        renderer.set_outline(None);
        assert_eq!(renderer.outline(), None);
    }

    #[test]
    fn outline_does_not_invalidate_the_geometry_cache() {
        let mut renderer = OffscreenRenderer::new();
        for render_style in [RenderStyle::Circles, RenderStyle::BallStick] {
            let key = GeometryCacheKey {
                geometry_revision: 7,
                render_style,
                per_atom: false,
            };
            renderer.geometry_cache_key = Some(key);
            renderer.set_outline(Some(Outline::default()));
            assert_eq!(renderer.geometry_cache_key, Some(key));
            renderer.set_outline(None);
            assert_eq!(renderer.geometry_cache_key, Some(key));
        }
    }

    /// Every surface style is outlined by its impostors' rim; only Wireframe,
    /// which has no surfaces, is not. The withdrawn BallOnly is drawn as
    /// Circles, so it is outlined as Circles.
    #[test]
    #[allow(deprecated)]
    fn every_surface_style_gets_the_impostor_rim() {
        let outline = Some(Outline::default());
        assert!(outline_rim(outline, RenderStyle::Circles));
        assert!(outline_rim(outline, RenderStyle::BallStick));
        assert!(outline_rim(outline, RenderStyle::BallOnly));
        assert!(!outline_rim(outline, RenderStyle::Wireframe));
    }

    /// BallOnly is withdrawn: it draws Circles' instances, at Circles' radii
    /// (per-atom overrides included), and shares Circles' cached upload.
    #[test]
    #[allow(deprecated)]
    fn ball_only_is_drawn_exactly_as_circles() {
        assert_eq!(drawn_style(RenderStyle::BallOnly), RenderStyle::Circles);
        for style in [
            RenderStyle::BallStick,
            RenderStyle::Circles,
            RenderStyle::Wireframe,
        ] {
            assert_eq!(drawn_style(style), style);
        }

        let molecule = chain_with_loner();
        let radii = [0.3, 0.2, 0.1];
        for atom_radii in [None, Some(&radii[..])] {
            let frame = line_frame(&molecule, None).with_atom_attrs(atom_radii, None);
            let fill = |style| {
                let mut out = Vec::new();
                OffscreenRenderer::fill_impostor_instances(&mut out, style, &frame);
                out.iter()
                    .map(|i| (i.center, i.radius, i.color))
                    .collect::<Vec<_>>()
            };
            assert_eq!(fill(RenderStyle::BallOnly), fill(RenderStyle::Circles));
        }

        let mut viewer = MoleculeViewer::new();
        viewer.set_molecule(molecule_with(3));
        let mut renderer = OffscreenRenderer::new();
        renderer.set_render_style(RenderStyle::Circles);
        let circles = key_for(&renderer, &viewer);
        renderer.set_render_style(RenderStyle::BallOnly);
        assert_eq!(key_for(&renderer, &viewer), circles);
    }

    #[test]
    fn no_outline_runs_no_outline_pass_in_any_style() {
        for style in [
            RenderStyle::Circles,
            RenderStyle::BallStick,
            RenderStyle::Wireframe,
        ] {
            assert!(!outline_rim(None, style), "{style:?}");
        }
    }

    #[test]
    fn invisible_widths_run_no_outline_pass() {
        for width_px in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let invisible = Some(Outline {
                width_px,
                ..Outline::default()
            });
            for style in [RenderStyle::Circles, RenderStyle::BallStick] {
                assert!(!outline_rim(invisible, style), "{style:?} width {width_px}");
            }
        }
    }

    /// The mesh styles' old inverted hull needed the molecule's depth and was
    /// dropped for a translucent molecule and for BallStick's low (line)
    /// mode. The rim is per fragment, so neither switches it off any more:
    /// the outline a user set is the outline they get.
    #[test]
    fn neither_translucency_nor_low_mode_drops_the_rim() {
        #![allow(deprecated)]
        let mut renderer = OffscreenRenderer::new();
        renderer.set_is_low_mode(true);
        renderer.set_outline(Some(Outline::default()));
        for style in [RenderStyle::BallStick, RenderStyle::Circles] {
            renderer.set_render_style(style);
            assert!(outline_rim(renderer.outline(), renderer.render_style()));
        }
    }

    #[test]
    fn outline_uniforms_carry_width_and_opaque_color() {
        assert_eq!(outline_uniforms(None), (0.0, [0.0, 0.0, 0.0, 1.0]));
        let outline = Outline {
            width_px: 3.0,
            color: [0.25, 0.5, 0.75],
        };
        assert_eq!(
            outline_uniforms(Some(outline)),
            (3.0, [0.25, 0.5, 0.75, 1.0])
        );
    }

    /// `outline_px` took over the old padding slot, so the fields before it
    /// keep their offsets; the outline colour and then the eye are 16-byte
    /// aligned tails.
    #[test]
    fn uniforms_layout_keeps_existing_offsets() {
        assert_eq!(std::mem::offset_of!(Uniforms, focal), 72);
        assert_eq!(std::mem::offset_of!(Uniforms, outline_px), 76);
        assert_eq!(std::mem::offset_of!(Uniforms, camera_right), 80);
        assert_eq!(std::mem::offset_of!(Uniforms, camera_forward), 112);
        assert_eq!(std::mem::offset_of!(Uniforms, outline_color), 128);
        assert_eq!(std::mem::offset_of!(Uniforms, eye), 144);
        assert_eq!(std::mem::offset_of!(Uniforms, eye_clip), 160);
        assert_eq!(std::mem::size_of::<Uniforms>(), 176);
    }

    /// The cylinder instance is what `IMPOSTOR_SHADER` reads at fixed byte
    /// offsets.
    #[test]
    fn cylinder_instance_layout_matches_the_shader_attributes() {
        assert_eq!(std::mem::offset_of!(CylinderInstance, radius), 12);
        assert_eq!(std::mem::offset_of!(CylinderInstance, b), 16);
        assert_eq!(std::mem::offset_of!(CylinderInstance, split), 28);
        assert_eq!(std::mem::offset_of!(CylinderInstance, color_a), 32);
        assert_eq!(std::mem::offset_of!(CylinderInstance, color_b), 36);
        assert_eq!(std::mem::size_of::<CylinderInstance>(), 40);
    }

    /// The eye recovered from the matrix is where the camera is, also through
    /// an export's crop matrix (which rescales clip x/y but keeps the centre
    /// of projection).
    #[test]
    fn the_eye_is_recovered_from_the_view_projection() {
        use crate::{Camera, OrbitalCamera};
        let mut camera = OrbitalCamera {
            center: Vec3::new(1.0, -2.0, 3.0),
            radius: 7.5,
            ..OrbitalCamera::default()
        };
        camera.orbit(0.7, -0.3);
        let m = camera.view_projection().data;
        let eye = eye_from_view_proj(&m).expect("perspective");
        assert!((eye - camera.position()).magnitude() < 1e-3, "{eye:?}");

        // Scale and shift clip x/y (a zoomed crop): same eye, twice the
        // pixels per unit.
        let mut cropped = m;
        for col in 0..4 {
            cropped[col * 4] = 2.0 * m[col * 4] + 0.3 * m[col * 4 + 3];
            cropped[col * 4 + 1] = 2.0 * m[col * 4 + 1] - 0.5 * m[col * 4 + 3];
        }
        let eye2 = eye_from_view_proj(&cropped).expect("perspective");
        assert!((eye2 - camera.position()).magnitude() < 1e-3);

        // At the default 45° field of view, a unit at unit depth is
        // 0.5 * height / tan(22.5°) pixels.
        let expected = 0.5 * 800.0 / (camera.fov_y() * 0.5).tan();
        let got = pixels_per_unit(&m, 800.0);
        assert!(
            (got - expected).abs() < 1e-2 * expected,
            "{got} vs {expected}"
        );
    }

    #[test]
    fn only_atoms_without_a_bond_get_a_cross() {
        let (bonds, crosses) = fill_lines(&chain_with_loner(), None);

        assert_eq!(bonds.len(), 1, "one bond, one instance");
        assert_eq!(crosses.len(), 1, "only the isolated atom is marked");
        assert_eq!(crosses[0].center, [5.0, 0.0, 0.0]);
    }

    /// The whole point of the instanced rewrite: a fully bonded system draws no
    /// per-atom geometry at all, where the baked path spent 6 vertices on every
    /// atom regardless.
    #[test]
    fn a_fully_bonded_molecule_draws_no_crosses() {
        let molecule = Molecule::from_atoms_bonds(
            (0..4)
                .map(|i| Atom::new(Vec3::new(i as f32 * 0.15, 0.0, 0.0), Element::new("C")))
                .collect(),
            (0..3)
                .map(|i| crate::molecule::Bond::new(i, i + 1, 1))
                .collect(),
        );

        let (bonds, crosses) = fill_lines(&molecule, None);

        assert_eq!(bonds.len(), 3);
        assert!(crosses.is_empty());
    }

    #[test]
    fn half_bond_colors_come_from_the_two_atoms() {
        let molecule = chain_with_loner();
        let (bonds, _) = fill_lines(&molecule, None);

        let expected = |index: usize| {
            let c = default_color_fn(&molecule.atoms[index], false);
            pack_rgba([c.0, c.1, c.2, c.3])
        };
        assert_eq!(bonds[0].color_a, expected(0));
        assert_eq!(bonds[0].color_b, expected(1));
        assert_ne!(
            bonds[0].color_a, bonds[0].color_b,
            "carbon and oxygen should not come out the same colour"
        );
    }

    /// Hiding one endpoint hides the bond, which leaves the other endpoint with
    /// nothing drawn for it — so it becomes an isolated atom and takes a cross.
    /// Without that it would be shown and yet invisible.
    #[test]
    fn hiding_a_bond_endpoint_leaves_the_other_end_marked() {
        let molecule = chain_with_loner();
        let visible = [true, false, false];

        let (bonds, crosses) = fill_lines(&molecule, Some(&visible));

        assert!(bonds.is_empty(), "the bond has a hidden endpoint");
        assert_eq!(crosses.len(), 1, "atom 0 has no visible bond left");
        assert_eq!(crosses[0].center, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_hidden_isolated_atom_gets_no_cross() {
        let molecule = chain_with_loner();
        let visible = [true, true, false];

        let (_, crosses) = fill_lines(&molecule, Some(&visible));

        assert!(crosses.is_empty());
    }

    #[test]
    fn packed_colors_round_trip_through_the_shader_byte_order() {
        // Red in the low byte, alpha in the high one, matching unpack4x8unorm.
        assert_eq!(pack_rgba([1.0, 0.0, 0.0, 1.0]), 0xff00_00ff);
        assert_eq!(pack_rgba([0.0, 1.0, 0.0, 1.0]), 0xff00_ff00);
        assert_eq!(pack_rgba([0.0, 0.0, 1.0, 1.0]), 0xffff_0000);
        assert_eq!(pack_rgba([0.0, 0.0, 0.0, 0.0]), 0x0000_0000);
        // Out-of-range input is clamped rather than wrapping round.
        assert_eq!(pack_rgba([2.0, -1.0, 0.0, 1.0]), 0xff00_00ff);
    }

    #[test]
    fn an_unchanged_viewer_keeps_the_same_key() {
        let renderer = OffscreenRenderer::new();
        let mut viewer = MoleculeViewer::new();
        viewer.set_molecule(molecule_with(3));

        assert_eq!(key_for(&renderer, &viewer), key_for(&renderer, &viewer));
    }

    /// The regression this whole key exists for: `set_molecule` writes into the
    /// viewer's existing `Option<Molecule>` slot, so a pointer-based key saw two
    /// different molecules as identical and left the first one on screen.
    #[test]
    fn replacing_the_molecule_invalidates_the_key() {
        let renderer = OffscreenRenderer::new();
        let mut viewer = MoleculeViewer::new();

        viewer.set_molecule(molecule_with(3));
        let first = key_for(&renderer, &viewer);

        viewer.set_molecule(molecule_with(5));
        let second = key_for(&renderer, &viewer);
        assert_ne!(first, second);

        // Even an identical replacement must invalidate: the caller asked for a
        // new molecule, and the renderer cannot cheaply prove it is the same.
        viewer.set_molecule(molecule_with(5));
        assert_ne!(second, key_for(&renderer, &viewer));
    }

    #[test]
    fn every_geometry_input_invalidates_the_key() {
        let renderer = OffscreenRenderer::new();
        let mut viewer = MoleculeViewer::new();
        viewer.set_molecule(molecule_with(3));

        let mut previous = key_for(&renderer, &viewer);
        let mut assert_changed = |viewer: &MoleculeViewer, what: &str| {
            let next = key_for(&renderer, viewer);
            assert_ne!(
                previous, next,
                "{what} should invalidate the geometry cache"
            );
            previous = next;
        };

        viewer
            .update_positions(&[
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
            ])
            .expect("matching atom count");
        assert_changed(&viewer, "moving atoms");

        viewer.set_molecule_opacity(0.5);
        assert_changed(&viewer, "changing opacity");

        viewer.set_atom_radii(Some(vec![0.1, 0.2, 0.3]));
        assert_changed(&viewer, "setting per-atom radii");

        viewer.set_atom_radii(None);
        assert_changed(&viewer, "clearing per-atom radii");

        viewer.set_atom_colors(Some(vec![[1.0, 0.0, 0.0, 1.0]; 3]));
        assert_changed(&viewer, "setting per-atom colors");

        viewer.set_color_fn(|_, _| (0.0, 1.0, 0.0, 1.0));
        assert_changed(&viewer, "changing the color function");

        viewer.mark_changed();
        assert_changed(&viewer, "an explicit mark_changed");
    }

    /// The style picks what is built, so it is part of the key. The mesh
    /// resolution used to be too (the LOD worker changed it mid-render); it
    /// no longer shapes any geometry, so setting it must not throw away a
    /// valid upload.
    #[test]
    fn style_invalidates_the_key_and_mesh_resolution_does_not() {
        #![allow(deprecated)]
        let mut renderer = OffscreenRenderer::new();
        let mut viewer = MoleculeViewer::new();
        viewer.set_molecule(molecule_with(3));

        let base = key_for(&renderer, &viewer);

        renderer.set_mesh_resolution(24);
        assert_eq!(base, key_for(&renderer, &viewer));
        assert_eq!(
            renderer.mesh_resolution(),
            24,
            "the value is still reported"
        );

        renderer.set_render_style(RenderStyle::Wireframe);
        assert_ne!(base, key_for(&renderer, &viewer));
    }

    /// The deprecated mesh/LOD accessors keep compiling callers working: they
    /// report back what was set, never ask for a distance, and draw nothing
    /// differently.
    #[test]
    fn deprecated_mesh_and_lod_api_round_trips_and_is_inert() {
        #![allow(deprecated)]
        let mut renderer = OffscreenRenderer::new();
        assert_eq!(renderer.mesh_resolution(), DEFAULT_MESH_RESOLUTION);
        renderer.set_mesh_resolution(1);
        assert_eq!(renderer.mesh_resolution(), 3, "still clamped to 3");

        let lod = LodSettings {
            enabled: true,
            ..LodSettings::default()
        };
        renderer.set_lod_settings(lod);
        assert_eq!(renderer.lod_settings(), lod);
        assert!(
            !renderer.lod_enabled(),
            "no caller should pay for a camera distance nobody reads"
        );
        renderer.submit_lod_distance(3.0);
        renderer.set_lod_locked(true);
        assert!(!renderer.is_low_mode());
        renderer.set_is_low_mode(true);
        assert!(renderer.is_low_mode());

        let preference = OffscreenRendererPreference::with_mesh_resolution(9);
        assert_eq!(preference.mesh_resolution(), 9);
        let renderer = OffscreenRenderer::new_with_mesh_resolution_and_lod(12, lod);
        assert_eq!(
            (renderer.mesh_resolution(), renderer.lod_settings()),
            (12, lod)
        );
    }

    /// Normals transform by the inverse transpose of the model matrix, so a
    /// non-uniform scale must scale the normal by the *reciprocal*. Overlay
    /// geometry used to skip that correction while the molecule path applied it,
    /// and an arbitrary user mesh may be placed with any `scale_partial`.
    #[test]
    fn non_uniform_scale_corrects_the_normal() {
        use crate::scene_types::{Entity, Mesh, Vertex as SceneVertex};
        use lin_alg::f32::Quaternion;

        // A normal at 45 degrees in the XY plane, so stretching Y has to bend it.
        let diagonal = Vec3::new(1.0, 1.0, 0.0).to_normalized();
        let mut scene = Scene::default();
        scene.meshes.push(Mesh {
            vertices: vec![
                SceneVertex::new([0.0, 0.0, 0.0], diagonal),
                SceneVertex::new([1.0, 0.0, 0.0], diagonal),
                SceneVertex::new([0.0, 1.0, 0.0], diagonal),
            ],
            indices: vec![0, 1, 2],
        });

        let mut entity = Entity::new(
            0,
            Vec3::new(0.0, 0.0, 0.0),
            Quaternion::new_identity(),
            1.0,
            (1.0, 1.0, 1.0, 1.0),
            1.0,
        );
        entity.scale_partial = Some(Vec3::new(1.0, 4.0, 1.0));
        scene.entities.push(entity);

        let mut out = Vec::new();
        append_scene_triangles(&scene, &mut out, MAX_RENDER_VERTICES);
        assert_eq!(out.len(), 3);

        let expected = Vec3::new(1.0, 1.0 / 4.0, 0.0).to_normalized();
        for vertex in &out {
            for (got, want) in vertex
                .normal
                .iter()
                .zip([expected.x, expected.y, expected.z])
            {
                assert!(
                    (got - want).abs() < 1e-5,
                    "normal {:?} should be {expected:?}",
                    vertex.normal
                );
            }
        }
    }

    #[test]
    fn scene_geometry_respects_the_vertex_budget() {
        use crate::scene_types::{Entity, Mesh, Vertex as SceneVertex};
        use lin_alg::f32::Quaternion;

        let up = Vec3::new(0.0, 1.0, 0.0);
        let mut scene = Scene::default();
        scene.meshes.push(Mesh {
            vertices: vec![
                SceneVertex::new([0.0, 0.0, 0.0], up),
                SceneVertex::new([1.0, 0.0, 0.0], up),
                SceneVertex::new([0.0, 1.0, 0.0], up),
            ],
            indices: vec![0, 1, 2],
        });
        for _ in 0..10 {
            scene.entities.push(Entity::new(
                0,
                Vec3::new(0.0, 0.0, 0.0),
                Quaternion::new_identity(),
                1.0,
                (1.0, 1.0, 1.0, 1.0),
                1.0,
            ));
        }

        let mut out = Vec::new();
        append_scene_triangles(&scene, &mut out, 12);
        assert_eq!(
            out.len(),
            12,
            "should stop at the budget, on a triangle boundary"
        );
    }

    /// The scratch is reused across frames, so `clear` has to keep the storage
    /// it grew -- otherwise the retained batch buys nothing.
    #[test]
    fn clearing_a_scene_keeps_its_capacity() {
        let mut scene = Scene::default();
        let first = scene.unit_cylinder_mesh(10);
        let again = scene.unit_cylinder_mesh(10);
        assert_eq!(first, again, "a repeated request reuses the generated mesh");
        assert_eq!(scene.meshes.len(), 1);

        // A different resolution is a different mesh.
        assert_ne!(first, scene.unit_sphere_mesh(6, 12));
        assert_eq!(scene.meshes.len(), 2);

        let capacity = scene.meshes.capacity();
        scene.clear();
        assert!(scene.meshes.is_empty());
        assert_eq!(scene.meshes.capacity(), capacity);

        // Indices were invalidated by the clear, so the memo must not hand back
        // a stale one.
        assert_eq!(scene.unit_cylinder_mesh(10), 0);
    }

    /// The whole point of the revision hook: an overlay that reports an
    /// unchanged value must not have `update_scene` called again. Without this,
    /// an index group covering a large system re-derives its geometry on every
    /// frame the user merely orbits the camera.
    #[test]
    fn an_unchanged_overlay_is_not_rebuilt() {
        use crate::additional_render::AdditionalRender;
        use crate::render_state::{new_shared_states, set_state_by_type};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Clone)]
        #[allow(dead_code)]
        struct Marker(u32);

        struct Counting(Arc<AtomicUsize>);
        impl AdditionalRender for Counting {
            fn revision(&self, frame: &RenderFrameState<'_>) -> Option<u64> {
                frame.overlay_revision::<Marker>()
            }
            fn update_scene(&self, _scene: &mut Scene, _frame: &RenderFrameState<'_>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let states = new_shared_states();
        set_state_by_type(&states, Marker(0));
        let molecule = molecule_with(3);
        let viewer = {
            let mut viewer = MoleculeViewer::new();
            viewer.set_molecule(molecule_with(3));
            viewer
        };

        macro_rules! frame {
            () => {
                RenderFrameState::new(
                    Some(&molecule),
                    [0.0; 16],
                    None,
                    1.0,
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                    default_color_fn,
                    Some(&states),
                    RenderStyle::BallStick,
                    16,
                    false,
                    1.0,
                )
                .with_geometry_revision(viewer.revision())
            };
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let overlay = Counting(Arc::clone(&calls));

        // Same inputs twice: the second frame must reuse the first's geometry.
        let first = overlay.revision(&frame!());
        let second = overlay.revision(&frame!());
        assert!(first.is_some());
        assert_eq!(first, second, "nothing changed, so the revision must not");

        // Touching the state has to invalidate it.
        set_state_by_type(&states, Marker(1));
        assert_ne!(first, overlay.revision(&frame!()));

        assert_eq!(
            calls.load(Ordering::Relaxed),
            0,
            "asking for a revision must not build geometry"
        );
    }

    /// The revision has to cover every input `update_scene` can read, not just
    /// the overlay's own state -- an overlay that follows atom positions would
    /// otherwise freeze during trajectory playback.
    #[test]
    fn the_overlay_revision_tracks_the_molecule_and_the_render_settings() {
        use crate::render_state::{new_shared_states, set_state_by_type};

        #[derive(Clone)]
        struct Marker;

        let states = new_shared_states();
        set_state_by_type(&states, Marker);
        let molecule = molecule_with(3);

        let build = |geometry_revision: u64, style: RenderStyle, resolution: usize, low: bool| {
            RenderFrameState::new(
                Some(&molecule),
                [0.0; 16],
                None,
                1.0,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                default_color_fn,
                Some(&states),
                style,
                resolution,
                low,
                1.0,
            )
            .with_geometry_revision(geometry_revision)
            .overlay_revision::<Marker>()
        };

        let base = build(1, RenderStyle::BallStick, 16, false);
        assert!(base.is_some());

        assert_eq!(base, build(1, RenderStyle::BallStick, 16, false));
        assert_ne!(
            base,
            build(2, RenderStyle::BallStick, 16, false),
            "molecule"
        );
        assert_ne!(base, build(1, RenderStyle::Wireframe, 16, false), "style");
        assert_ne!(
            base,
            build(1, RenderStyle::BallStick, 24, false),
            "resolution"
        );
        assert_ne!(base, build(1, RenderStyle::BallStick, 16, true), "low mode");
    }

    /// An overlay with no state stored cannot be cached, and must fall back to
    /// rebuilding rather than to a constant.
    #[test]
    fn an_absent_state_reports_no_revision() {
        use crate::render_state::new_shared_states;

        #[derive(Clone)]
        struct NeverSet;

        let states = new_shared_states();
        let molecule = molecule_with(1);
        let frame = RenderFrameState::new(
            Some(&molecule),
            [0.0; 16],
            None,
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            default_color_fn,
            Some(&states),
            RenderStyle::BallStick,
            16,
            false,
            1.0,
        );
        assert_eq!(frame.overlay_revision::<NeverSet>(), None);
    }

    /// A frame assembled by hand, without `with_geometry_revision`, must never
    /// hit the cache -- the renderer has no way to know whether it is stale.
    #[test]
    fn a_frame_without_a_declared_revision_never_caches() {
        let renderer = OffscreenRenderer::new();
        let molecule = molecule_with(3);

        let build = || {
            renderer.build_geometry_cache_key(&RenderFrameState::new(
                Some(&molecule),
                [0.0; 16],
                None,
                1.0,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                default_color_fn,
                None,
                RenderStyle::BallStick,
                16,
                false,
                1.0,
            ))
        };

        assert_ne!(build(), build());
    }
}
