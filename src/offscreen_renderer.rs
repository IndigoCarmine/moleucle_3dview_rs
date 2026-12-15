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

use crate::atom_radii::{ball_stick_radius, default_ball_stick_bond_radius, vdw_radius};
use gpu::{create_gpu_resources, upload_instances, GpuResources};
use render_styles::circles::{
    fill_circle_instances, fill_sphere_instances, CircleInstance, MAX_IMPOSTOR_INSTANCES,
};
use render_styles::{style_for, StyleBuildContext};

const DEFAULT_MESH_RESOLUTION: usize = 3;
const DEFAULT_BOND_CYLINDER_SIDES: usize = 12;
const SAFE_MAX_VERTEX_BUFFER_BYTES: usize = 240 * 1024 * 1024;
const MAX_RENDER_VERTICES: usize = SAFE_MAX_VERTEX_BUFFER_BYTES / std::mem::size_of::<Vertex>();

/// Vertices in the lowest-quality UV sphere (lat=3, lon=6): 3 * 6 quads * 6.
const MIN_SPHERE_VERTICES_PER_ATOM: usize = 3 * 6 * 6;
/// Above this atom count the mesh path cannot fit even at lowest quality, so
/// the renderer auto-switches mesh styles to the sphere-impostor pipeline
/// instead of silently truncating atoms.
const MAX_MESH_ATOMS: usize = MAX_RENDER_VERTICES / MIN_SPHERE_VERTICES_PER_ATOM;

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

    pub fn with_mesh_resolution(mesh_resolution: usize) -> Self {
        let mut preference = Self::default();
        preference.set_mesh_resolution(mesh_resolution);
        preference
    }

    pub fn mesh_resolution(&self) -> usize {
        self.mesh_resolution
    }

    pub fn lod_settings(&self) -> LodSettings {
        self.lod_settings
    }

    pub fn render_style(&self) -> RenderStyle {
        self.render_style
    }

    pub fn is_low_mode(&self) -> bool {
        self.is_low_mode
    }

    pub fn set_mesh_resolution(&mut self, mesh_resolution: usize) {
        self.mesh_resolution = mesh_resolution.max(3);
    }

    pub fn set_lod_settings(&mut self, lod_settings: LodSettings) {
        self.lod_settings = lod_settings;
    }

    pub fn set_render_style(&mut self, render_style: RenderStyle) {
        self.render_style = render_style;
    }

    pub fn set_is_low_mode(&mut self, low: bool) {
        self.is_low_mode = low;
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RenderStyle {
    /// Spheres and sticks. Shows connectivity, at the cost of a cylinder mesh
    /// per bond.
    BallStick,
    /// Space-filling spheres at the van der Waals radius, no bonds.
    BallOnly,
    /// Ray-traced sphere impostors at half the van der Waals radius.
    ///
    /// The default. Each atom is a few bytes of instance data rather than a
    /// mesh, so this is the one style whose cost does not grow with the sphere
    /// resolution and the only one that scales to millions of atoms without
    /// falling back to something else.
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

/// Per-vertex data for the unit cylinder reused by every instanced bond.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BondMeshVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

/// Per-bond instance data. One cylinder mesh is drawn once per bond via GPU
/// instancing, so a molecule's bonds cost a single small mesh plus this packed
/// array instead of duplicating cylinder geometry per bond on the CPU.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BondInstance {
    mid: [f32; 3],
    radius: f32,
    axis: [f32; 3],
    length: f32,
    color: [f32; 4],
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
    /// Outline width in pixels of the colour target. Read by `CIRCLES_SHADER`'s
    /// `fs_outlined` and by the `vs_outline` hull entry points of
    /// `MESH_SHADER` and `BOND_SHADER`; the other shaders declare this slot as
    /// padding.
    outline_px: f32,
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    camera_forward: [f32; 4],
    /// Outline colour (`rgb`, `a` unused). Read by the same entry points as
    /// `outline_px`.
    outline_color: [f32; 4],
}

/// A dark line of constant on-screen width drawn along the silhouettes of the
/// molecule's atoms (and bonds), for the classic outlined look. Set it with
/// [`OffscreenRenderer::set_outline`].
///
/// How it is drawn depends on the [`RenderStyle`]:
///
/// - [`RenderStyle::Circles`]: a rim along the inside of every sphere
///   impostor's silhouette. Where a nearer sphere overlaps a farther one its
///   rim is drawn over the farther sphere. Works with a translucent molecule
///   too (the sphere's alpha is kept).
/// - [`RenderStyle::BallStick`] and [`RenderStyle::BallOnly`]: an *inverted
///   hull*. The molecule's ball and stick meshes are drawn a second time with
///   only their back faces, pushed outward along the normal by `width_px` in
///   screen space and filled with `color`. Depth testing hides the hull
///   everywhere except in a band just outside each silhouette, so the
///   silhouette grows by `width_px`, and a ball in front of a stick or of
///   another ball draws its outline over what is behind it. A stick running
///   into a ball breaks the ball's outline there, and the stick's own outline
///   stops at the ball, so a bond reads as one connected shape. Only drawn
///   while the molecule is opaque (molecule opacity 1 and every per-atom alpha
///   1), and not in `BallStick`'s low (line) mode.
///   The large-molecule fallback that draws these styles as sphere impostors
///   and instanced bonds is outlined the same way: impostor rims for the
///   balls and an inverted hull for the bonds.
/// - [`RenderStyle::Wireframe`]: never outlined.
///
/// Overlays from additional renders (highlights, atom pairs, the simulation
/// cell, ...) are never outlined. Only silhouettes are outlined: the curve
/// where two interpenetrating spheres, or a stick and a ball, meet is not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outline {
    /// Line width in pixels of the render target. It stays the same on screen
    /// however far the camera zooms. In `Circles` a sphere only a few pixels
    /// across is never more than half rim, so distant atoms do not turn
    /// solid; the mesh styles' hull is not capped, so a far zoomed-out
    /// ball-and-stick molecule darkens as its balls shrink towards the line
    /// width.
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

/// The outline work one frame does for the molecule's own geometry. All
/// `false` draws exactly what a renderer without an outline draws.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct OutlinePasses {
    /// The molecule's sphere impostors use the outlined (`fs_outlined`)
    /// pipeline instead of the plain one.
    impostor_rim: bool,
    /// The baked ball/stick mesh is drawn a second time as an inverted hull.
    mesh_hull: bool,
    /// The instanced bonds of the large-molecule `BallStick` fallback are
    /// drawn a second time as an inverted hull.
    bond_hull: bool,
}

impl OutlinePasses {
    fn any(&self) -> bool {
        self.impostor_rim || self.mesh_hull || self.bond_hull
    }
}

/// Which outline passes to run for the molecule this frame.
///
/// - `mesh_overflow`: a mesh style is drawn by the impostor fallback.
/// - `low_mode`: `BallStick` is drawn through the line (wire) pipeline, which
///   has no surfaces to outline.
/// - `translucent`: the molecule draws without depth writes. The hull relies
///   on the molecule's depth to hide all but its silhouette band, so the mesh
///   styles (and, to look the same, their fallback) are left plain; `Circles`
///   keeps its rim, which is part of each sphere's own fragment.
fn outline_passes(
    outline: Option<Outline>,
    render_style: RenderStyle,
    mesh_overflow: bool,
    low_mode: bool,
    translucent: bool,
) -> OutlinePasses {
    if !outline.is_some_and(|o| o.is_visible()) {
        return OutlinePasses::default();
    }
    match render_style {
        RenderStyle::Circles => OutlinePasses {
            impostor_rim: true,
            ..OutlinePasses::default()
        },
        RenderStyle::Wireframe => OutlinePasses::default(),
        RenderStyle::BallStick | RenderStyle::BallOnly if translucent => OutlinePasses::default(),
        RenderStyle::BallStick | RenderStyle::BallOnly if mesh_overflow => OutlinePasses {
            impostor_rim: true,
            bond_hull: render_style == RenderStyle::BallStick,
            ..OutlinePasses::default()
        },
        RenderStyle::BallStick if low_mode => OutlinePasses::default(),
        RenderStyle::BallStick | RenderStyle::BallOnly => OutlinePasses {
            mesh_hull: true,
            ..OutlinePasses::default()
        },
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
/// ([`RenderFrameState::geometry_revision`]). The two render settings are
/// tracked separately because [`OffscreenRenderer::apply_pending_lod_resolution`]
/// can change the mesh resolution at the top of a render, after the caller has
/// already assembled the frame.
///
/// This deliberately does *not* key on the molecule's address. It used to, and
/// that was the bug: `set_molecule` writes into the viewer's existing `Option`
/// slot, so replacing the molecule left the pointer unchanged and the cache hit
/// against geometry for a molecule that no longer existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GeometryCacheKey {
    geometry_revision: u64,
    render_style: RenderStyle,
    mesh_resolution: usize,
}

pub struct OffscreenRenderer {
    width: u32,
    height: u32,
    preference: OffscreenRendererPreference,
    color_texture: Option<wgpu::Texture>,
    depth_texture: Option<wgpu::Texture>,
    texture_id: Option<TextureId>,
    gpu: Option<GpuResources>,
    sphere_mesh: RenderMesh,
    cylinder_mesh: RenderMesh,
    geometry_cache_key: Option<GeometryCacheKey>,
    lod: lod::LodManager,
    /// While set, [`OffscreenRenderer::apply_pending_lod_resolution`] is a no-op
    /// so a caller-forced mesh resolution survives the frame.
    lod_locked: bool,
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
    /// Reusable CPU scratch buffers for impostor/bond instances, kept across
    /// frames so trajectory playback refills them without reallocating.
    scratch_circle_instances: Vec<CircleInstance>,
    scratch_bond_instances: Vec<BondInstance>,
    /// Reusable CPU scratch for the instanced `Wireframe` geometry.
    scratch_bond_line_instances: Vec<BondLineInstance>,
    scratch_atom_cross_instances: Vec<AtomCrossInstance>,
    /// Per-atom "has at least one visible bond" flags, rebuilt with the line
    /// instances and kept only to size the cross pass. Retained so a trajectory
    /// frame refills it instead of allocating.
    scratch_bonded_atoms: Vec<bool>,
    /// Silhouette rim for `Circles` atoms; `None` draws them as before.
    outline: Option<Outline>,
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
    pipeline: GpuPipeline,
    vertex_buffer: Option<wgpu::Buffer>,
    vertex_capacity: usize,
    vertex_count: u32,
    sphere_buffer: Option<wgpu::Buffer>,
    sphere_capacity: usize,
    sphere_count: u32,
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

    pub fn new_with_mesh_resolution(mesh_resolution: usize) -> Self {
        Self::new_with_preference(OffscreenRendererPreference::with_mesh_resolution(
            mesh_resolution,
        ))
    }

    pub fn new_with_mesh_resolution_and_lod(
        mesh_resolution: usize,
        lod_settings: LodSettings,
    ) -> Self {
        let mut preference = OffscreenRendererPreference::with_mesh_resolution(mesh_resolution);
        preference.set_lod_settings(lod_settings);
        Self::new_with_preference(preference)
    }

    pub fn new_with_preference(preference: OffscreenRendererPreference) -> Self {
        let mesh_resolution = preference.mesh_resolution().max(3);
        let sphere_lat = mesh_resolution;
        let sphere_lon = mesh_resolution * 2;
        let cylinder_sides = DEFAULT_BOND_CYLINDER_SIDES;

        Self {
            width: 0,
            height: 0,
            lod: lod::LodManager::new(preference.lod_settings()),
            lod_locked: false,
            preference,
            color_texture: None,
            depth_texture: None,
            texture_id: None,
            gpu: None,
            sphere_mesh: RenderMesh::new_sphere_uv(1.0, sphere_lat, sphere_lon),
            cylinder_mesh: RenderMesh::new_cylinder_open_ended(1.0, 1.0, cylinder_sides),
            geometry_cache_key: None,
            additional_renders: Vec::new(),
            additional_batches: Vec::new(),
            translucent_cache: None,
            molecule_bounds: None,
            scratch_circle_instances: Vec::new(),
            scratch_bond_instances: Vec::new(),
            scratch_bond_line_instances: Vec::new(),
            scratch_atom_cross_instances: Vec::new(),
            scratch_bonded_atoms: Vec::new(),
            outline: None,
        }
    }

    pub fn set_mesh_resolution(&mut self, mesh_resolution: usize) {
        let mesh_resolution = mesh_resolution.max(3);
        if self.preference.mesh_resolution() == mesh_resolution {
            return;
        }

        self.preference.set_mesh_resolution(mesh_resolution);
        let sphere_lat = mesh_resolution;
        let sphere_lon = mesh_resolution * 2;
        let cylinder_sides = DEFAULT_BOND_CYLINDER_SIDES;
        self.sphere_mesh = RenderMesh::new_sphere_uv(1.0, sphere_lat, sphere_lon);
        self.cylinder_mesh = RenderMesh::new_cylinder_open_ended(1.0, 1.0, cylinder_sides);
        self.geometry_cache_key = None;
    }

    pub fn mesh_resolution(&self) -> usize {
        self.preference.mesh_resolution()
    }

    pub fn lod_settings(&self) -> LodSettings {
        self.preference.lod_settings()
    }

    pub fn set_lod_settings(&mut self, lod_settings: LodSettings) {
        if self.preference.lod_settings() == lod_settings {
            return;
        }

        self.preference.set_lod_settings(lod_settings);
        self.lod.update_settings(lod_settings);
        self.geometry_cache_key = None;
    }

    pub fn render_style(&self) -> RenderStyle {
        self.preference.render_style()
    }

    pub fn is_low_mode(&self) -> bool {
        self.preference.is_low_mode()
    }

    pub fn set_render_style(&mut self, render_style: RenderStyle) {
        if self.preference.render_style() != render_style {
            self.preference.set_render_style(render_style);
            self.geometry_cache_key = None;
        }
    }

    pub fn set_is_low_mode(&mut self, low: bool) {
        self.preference.set_is_low_mode(low);
        self.geometry_cache_key = None;
    }

    /// The silhouette outline drawn around the molecule's atoms and bonds, if
    /// any.
    pub fn outline(&self) -> Option<Outline> {
        self.outline
    }

    /// Draw a line along the silhouettes of the molecule's atoms and bonds in
    /// [`RenderStyle::Circles`], [`RenderStyle::BallStick`] and
    /// [`RenderStyle::BallOnly`], or pass `None` (the default) for none. It is
    /// ignored in [`RenderStyle::Wireframe`], and overlays from additional
    /// renders are never outlined. See [`Outline`] for how each style draws
    /// it.
    ///
    /// Only a uniform, the pipeline choice and (for the mesh styles) one extra
    /// draw of the already uploaded geometry change, so this is cheap to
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

        let mesh_resolution_changed =
            self.preference.mesh_resolution() != preference.mesh_resolution();
        let lod_changed = self.preference.lod_settings() != preference.lod_settings();
        self.preference = preference;

        if mesh_resolution_changed {
            let mesh_resolution = self.preference.mesh_resolution();
            let sphere_lat = mesh_resolution;
            let sphere_lon = mesh_resolution * 2;
            let cylinder_sides = DEFAULT_BOND_CYLINDER_SIDES;
            self.sphere_mesh = RenderMesh::new_sphere_uv(1.0, sphere_lat, sphere_lon);
            self.cylinder_mesh = RenderMesh::new_cylinder_open_ended(1.0, 1.0, cylinder_sides);
        }

        if lod_changed {
            self.lod.update_settings(self.preference.lod_settings());
        }

        self.geometry_cache_key = None;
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

    fn additional_pipeline_for(
        gpu: &GpuResources,
        pipeline: GpuPipeline,
        depth_write: bool,
    ) -> &wgpu::RenderPipeline {
        match pipeline {
            GpuPipeline::Triangles => gpu.additional_pipeline.get(depth_write),
            GpuPipeline::Wireframe => gpu.wire_pipeline.get(depth_write),
            GpuPipeline::SphereImpostor => gpu.circles_pipeline.get(depth_write),
        }
    }

    pub fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        self.apply_pending_lod_resolution();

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

        let render_style = self.preference.render_style();
        // Mesh styles duplicate sphere geometry per atom and would overflow the
        // vertex buffer past MAX_MESH_ATOMS, silently dropping atoms. Fall back
        // to the instanced impostor pipeline so every atom is still drawn.
        //
        // `visible_atom_count` is O(atoms) whenever a visibility mask is set, so
        // it is evaluated only for the two styles whose budget depends on it --
        // not once per frame for every style, as it used to be.
        let mesh_overflow = matches!(render_style, RenderStyle::BallStick | RenderStyle::BallOnly)
            && frame.visible_atom_count() > MAX_MESH_ATOMS;
        let use_impostors = matches!(render_style, RenderStyle::Circles) || mesh_overflow;
        // Wireframe has its own instanced pipelines and never goes through the
        // baked-vertex styles.
        let use_lines = matches!(render_style, RenderStyle::Wireframe);

        let style = if use_impostors || use_lines {
            None
        } else {
            style_for(render_style)
        };

        let cache_key = self.build_geometry_cache_key(frame);
        let rebuilt_vertices = if style.is_some() && self.geometry_cache_key != Some(cache_key) {
            if let Some(active_style) = style {
                let ctx = StyleBuildContext {
                    preference: self.preference,
                    sphere_mesh: &self.sphere_mesh,
                    cylinder_mesh: &self.cylinder_mesh,
                    molecule_opacity: frame.molecule_opacity,
                    atom_radii: frame.atom_radii,
                    atom_colors: frame.atom_colors,
                    visible: frame.visible,
                };
                Some(active_style.build_vertices(&ctx, frame.molecule, frame.color_fn))
            } else {
                None
            }
        } else {
            None
        };

        // Impostor instances don't depend on the camera, so rebuild them only
        // when the molecule/style/color/positions change — not every frame. The
        // generation in cache_key catches in-place trajectory updates. Refill
        // the reusable scratch Vecs (moved out to avoid reallocation) so an
        // idle 500k-atom view, and equal-size trajectory frames, don't churn.
        let cache_miss = self.geometry_cache_key != Some(cache_key);
        let rebuild_impostors = use_impostors && cache_miss;
        // Decided here, before `gpu` takes a mutable borrow of `self`.
        let molecule_translucent = self.molecule_translucency(frame);
        let outline_passes = outline_passes(
            self.outline,
            render_style,
            mesh_overflow,
            self.preference.is_low_mode(),
            molecule_translucent,
        );

        // When BallStick falls back to impostors, render its bonds via the
        // instanced cylinder pipeline (one instance per bond) so connectivity
        // still shows at a scale where the per-bond CPU mesh would overflow.
        let bonds_as_instances = mesh_overflow && matches!(render_style, RenderStyle::BallStick);
        let rebuild_bonds = bonds_as_instances && cache_miss;
        let rebuild_lines = use_lines && cache_miss;

        let mut circle_scratch = std::mem::take(&mut self.scratch_circle_instances);
        let mut bond_scratch = std::mem::take(&mut self.scratch_bond_instances);
        let mut bond_line_scratch = std::mem::take(&mut self.scratch_bond_line_instances);
        let mut cross_scratch = std::mem::take(&mut self.scratch_atom_cross_instances);
        let mut bonded_scratch = std::mem::take(&mut self.scratch_bonded_atoms);
        if rebuild_impostors {
            Self::fill_impostor_instances(&mut circle_scratch, render_style, frame);
        }
        if rebuild_bonds {
            Self::fill_bond_instances(&mut bond_scratch, frame);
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
            for vertex in &batch.vertices {
                grow(Vec3::new(
                    vertex.position[0],
                    vertex.position[1],
                    vertex.position[2],
                ));
                translucent |= vertex.color[3] < 1.0;
            }
            for sphere in &batch.scene.sphere_impostors {
                let center = Vec3::new(sphere.center[0], sphere.center[1], sphere.center[2]);
                let radius = Vec3::new(sphere.radius, sphere.radius, sphere.radius);
                grow(center - radius);
                grow(center + radius);
                translucent |= sphere.color[3] < 1.0;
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

        if let Some(mut vertices) = rebuilt_vertices {
            let primitive_stride = style
                .map(|active_style| active_style.primitive_stride())
                .unwrap_or(3);

            if vertices.len() > MAX_RENDER_VERTICES {
                let capped = MAX_RENDER_VERTICES - (MAX_RENDER_VERTICES % primitive_stride);
                vertices.truncate(capped);
            }

            gpu.vertex_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut gpu.vertex_buffer,
                &mut gpu.vertex_capacity,
                "offscreen-vertex-buffer",
                &vertices,
            );
            self.geometry_cache_key = Some(cache_key);
        }

        if rebuild_impostors {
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

        if rebuild_bonds {
            gpu.bond_instance_count = upload_instances(
                &render_state.device,
                &render_state.queue,
                &mut gpu.bond_instance_buffer,
                &mut gpu.bond_instance_capacity,
                "offscreen-bond-instance-buffer",
                &bond_scratch,
            );
            self.geometry_cache_key = Some(cache_key);
        }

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
                || batch.pipeline == GpuPipeline::SphereImpostor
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

            batch.sphere_count = if batch.scene.sphere_impostors.is_empty() {
                0
            } else {
                upload_instances(
                    &render_state.device,
                    &render_state.queue,
                    &mut batch.sphere_buffer,
                    &mut batch.sphere_capacity,
                    "offscreen-additional-sphere-instance-buffer",
                    &batch.scene.sphere_impostors,
                )
            };
        }

        let focal = 1.0 / (frame.fov_y * 0.5).tan();
        let (outline_px, outline_color) =
            outline_uniforms(self.outline.filter(|_| outline_passes.any()));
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
        };
        render_state
            .queue
            .write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // One aligned uniform slot per periodic image that survives culling. The
        // geometry is already uploaded and is not touched: a drawn image costs
        // 16 bytes here and a `set_bind_group` in the pass below.
        //
        // Culling matters more than it looks. An off-screen image is not free:
        // the GPU still runs the vertex shader over every vertex before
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

            // Periodic images replay the identical draws with a different
            // translation, selected by the dynamic offset into the image
            // uniform. The image loop sits *inside* the phase loop so the
            // opaque-before-translucent ordering still holds across the whole
            // tiling rather than only within one image.
            for translucent_phase in [false, true] {
              for &image_offset in &image_offsets {
                pass.set_bind_group(1, &gpu.image_bind_group, &[image_offset]);
                if molecule_translucent == translucent_phase {
                    let depth_write = !molecule_translucent;

                    if use_impostors {
                        // Only the molecule's own atoms take the outlined
                        // variant; overlay sphere impostors below always use the
                        // plain one.
                        let circles = if outline_passes.impostor_rim {
                            &gpu.circles_outlined_pipeline
                        } else {
                            &gpu.circles_pipeline
                        };
                        pass.set_pipeline(circles.get(depth_write));
                        if let Some(instance_buffer) = &gpu.circles_instance_buffer {
                            pass.set_vertex_buffer(0, gpu.circles_quad_buffer.slice(..));
                            pass.set_vertex_buffer(1, instance_buffer.slice(..));
                            pass.draw(0..6, 0..gpu.circles_instance_count);
                        }

                        // Instanced bonds for the BallStick large-molecule fallback.
                        if bonds_as_instances {
                            if let Some(bond_buffer) = &gpu.bond_instance_buffer {
                                if gpu.bond_instance_count > 0 {
                                    pass.set_pipeline(gpu.bond_pipeline.get(depth_write));
                                    pass.set_vertex_buffer(0, gpu.bond_mesh_buffer.slice(..));
                                    pass.set_vertex_buffer(1, bond_buffer.slice(..));
                                    pass.draw(
                                        0..gpu.bond_mesh_vertex_count,
                                        0..gpu.bond_instance_count,
                                    );
                                    // The same bonds again as an inverted hull.
                                    // Opaque only (see `outline_passes`), so it
                                    // always writes depth.
                                    if outline_passes.bond_hull {
                                        pass.set_pipeline(&gpu.bond_outline_pipeline);
                                        pass.draw(
                                            0..gpu.bond_mesh_vertex_count,
                                            0..gpu.bond_instance_count,
                                        );
                                    }
                                }
                            }
                        }
                    } else if use_lines {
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
                        let pipeline = match self.preference.render_style() {
                            RenderStyle::BallStick if self.preference.is_low_mode() => {
                                gpu.wire_pipeline.get(depth_write)
                            }
                            _ => gpu.pipeline.get(depth_write),
                        };
                        pass.set_pipeline(pipeline);
                        if let Some(vertex_buffer) = &gpu.vertex_buffer {
                            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                            pass.draw(0..gpu.vertex_count, 0..1);
                            // The same balls and sticks again as an inverted
                            // hull: back faces only, pushed out by the outline
                            // width. Drawn after the mesh so the depth it wrote
                            // rejects the hull everywhere but the band just
                            // outside each silhouette. Opaque only (see
                            // `outline_passes`), so it always writes depth.
                            if outline_passes.mesh_hull {
                                pass.set_pipeline(&gpu.mesh_outline_pipeline);
                                pass.draw(0..gpu.vertex_count, 0..1);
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
                        if let Some(vertex_buffer) = &batch.vertex_buffer {
                            let pipeline =
                                Self::additional_pipeline_for(gpu, batch.pipeline, depth_write);
                            pass.set_pipeline(pipeline);
                            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                            pass.draw(0..batch.vertex_count, 0..1);
                        }
                    }

                    if batch.sphere_count > 0 {
                        if let Some(sphere_buffer) = &batch.sphere_buffer {
                            let pipeline = Self::additional_pipeline_for(
                                gpu,
                                GpuPipeline::SphereImpostor,
                                depth_write,
                            );
                            pass.set_pipeline(pipeline);
                            pass.set_vertex_buffer(0, gpu.circles_quad_buffer.slice(..));
                            pass.set_vertex_buffer(1, sphere_buffer.slice(..));
                            pass.draw(0..6, 0..batch.sphere_count);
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
        self.scratch_bond_instances = bond_scratch;
        self.scratch_bond_line_instances = bond_line_scratch;
        self.scratch_atom_cross_instances = cross_scratch;
        self.scratch_bonded_atoms = bonded_scratch;
        Ok(())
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
            self.preference.mesh_resolution(),
            self.preference.is_low_mode(),
            1.0,
        );
        self.render_frame_with_state(render_state, &frame)
    }

    /// Whether the LOD manager will act on a submitted distance.
    ///
    /// Producing that distance means `Molecule::center()`, an O(atoms) fold, so
    /// a caller should ask first rather than paying it on every frame for a
    /// worker that is switched off and throws it away.
    pub fn lod_enabled(&self) -> bool {
        self.preference.lod_settings().enabled
    }

    pub fn submit_lod_distance(&self, distance: f32) {
        self.lod.submit_distance(distance);
    }

    /// Stop the LOD manager from changing the mesh resolution.
    ///
    /// Image export forces a high resolution for one frame, and
    /// [`Self::apply_pending_lod_resolution`] runs at the top of every render —
    /// so without this, a queued LOD decision would silently undo it and the
    /// export would come out faceted.
    pub fn set_lod_locked(&mut self, locked: bool) {
        self.lod_locked = locked;
    }

    fn apply_pending_lod_resolution(&mut self) {
        if self.lod_locked {
            return;
        }
        let Some(target_resolution) = self.lod.poll_resolution() else {
            return;
        };

        self.set_mesh_resolution(target_resolution.max(3));
    }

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

    /// Fill `out` with one cylinder instance per bond for the instanced bond
    /// pipeline. Used by the large-molecule BallStick fallback so bonds still
    /// render at a scale where the per-bond CPU mesh path would overflow the
    /// vertex buffer. `out`'s capacity is reused across frames.
    fn fill_bond_instances(out: &mut Vec<BondInstance>, frame: &RenderFrameState<'_>) {
        out.clear();
        let Some(mol) = frame.molecule else {
            return;
        };

        let radius = default_ball_stick_bond_radius();
        // Same bond color the mesh BallStick path bakes in, opacity included, so
        // the fallback fades with the molecule instead of staying opaque while
        // its own pipeline has depth writes disabled.
        let color = [0.55, 0.55, 0.55, frame.molecule_opacity];
        out.reserve(mol.bonds.len().min(MAX_IMPOSTOR_INSTANCES));

        for bond in &mol.bonds {
            if out.len() >= MAX_IMPOSTOR_INSTANCES {
                break;
            }
            let (index_a, index_b) = bond.endpoints();
            if !frame.is_atom_visible(index_a) || !frame.is_atom_visible(index_b) {
                continue;
            }
            let Some((a, b)) = mol.bond_endpoints(bond) else {
                continue;
            };
            let diff = b - a;
            let len = diff.magnitude();
            if len < 1e-4 {
                continue;
            }
            let axis = diff / len;
            let mid = (a + b) * 0.5;
            out.push(BondInstance {
                mid: [mid.x, mid.y, mid.z],
                radius,
                axis: [axis.x, axis.y, axis.z],
                length: len,
                color,
            });
        }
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

    /// Fill `out` with sphere-impostor instances for the active style, choosing
    /// a radius that matches the mesh each style would otherwise draw. `out`'s
    /// capacity is reused across frames.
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
            RenderStyle::Circles => fill_circle_instances(
                out,
                frame.molecule,
                frame.color_fn,
                opacity,
                radii,
                colors,
                visible,
            ),
            RenderStyle::BallOnly => fill_sphere_instances(
                out,
                frame.molecule,
                frame.color_fn,
                opacity,
                radii,
                colors,
                visible,
                |atom| vdw_radius(&atom.element),
            ),
            // BallStick falls back here only when the mesh path would overflow;
            // bonds are dropped at that scale, but every atom is still shown.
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
                let measured = frame.molecule.and_then(|mol| {
                    let (min, max) = bounds_of(mol.atoms.iter().map(|atom| atom.position))?;
                    let center = (min + max) * 0.5;
                    // Pad by the largest radius any style would draw, so the
                    // sphere covers the atoms' surfaces and not just their
                    // centres.
                    let padding = mol
                        .atoms
                        .iter()
                        .map(|atom| vdw_radius(&atom.element))
                        .fold(0.0_f32, f32::max);
                    Some((center, (max - center).magnitude() + padding))
                });
                self.molecule_bounds = measured
                    .map(|(center, radius)| (frame.geometry_revision, center, radius));
                measured
            }
        };

        // Grow it to cover the overlays. They are rebuilt every frame, so their
        // bounds are current by construction.
        let mut sphere = molecule_bounds;
        for batch in &self.additional_batches {
            let Some((min, max)) = batch.bounds else {
                continue;
            };
            let batch_center = (min + max) * 0.5;
            let batch_radius = (max - batch_center).magnitude();
            sphere = Some(match sphere {
                None => (batch_center, batch_radius),
                Some((center, radius)) => {
                    // Smallest sphere about `center` that also contains the
                    // batch's. Not minimal, but conservative and cheap.
                    let reach = (batch_center - center).magnitude() + batch_radius;
                    (center, radius.max(reach))
                }
            });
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
            render_style: self.preference.render_style(),
            mesh_resolution: self.preference.mesh_resolution(),
        }
    }

}

/// Axis-aligned bounds of a point cloud, or `None` when it is empty.
fn bounds_of(points: impl Iterator<Item = Vec3>) -> Option<(Vec3, Vec3)> {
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

        let scale = entity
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

        for tri in mesh.indices.chunks_exact(3) {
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

/// Lateral offsets of the parallel lines drawn for a bond of the given order.
///
/// Fixed-size and `Copy`: this is called once per bond on every geometry
/// rebuild, and on a fully-bonded system a `Vec` here meant one heap allocation
/// per bond per frame of trajectory playback. Orders past `MAX_BOND_LINES` are
/// drawn as that many lines, which is already more than a chemical bond has.
const MAX_BOND_LINES: usize = 6;

#[derive(Clone, Copy)]
struct BondLineOffsets {
    offsets: [f32; MAX_BOND_LINES],
    len: usize,
}

impl BondLineOffsets {
    fn len(&self) -> usize {
        self.len
    }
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

/// Place one mesh vertex in world space.
///
/// Both the molecule geometry and the overlay geometry go through here, which is
/// the point: the overlay path used to rotate the normal without the
/// inverse-scale correction. Every `add_cylinder` sets a `scale_partial` of
/// `(radius, length, radius)` — extremely non-uniform — so overlay cylinders
/// were lit as though they were unscaled, giving axis triads and interaction
/// sticks a flat, banded look that no amount of tweaking the light would fix.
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

fn append_mesh_triangles(
    out: &mut Vec<Vertex>,
    mesh: &RenderMesh,
    position: Vec3,
    orientation: lin_alg::f32::Quaternion,
    scale: Vec3,
    color: [f32; 4],
    max_vertices: usize,
) -> bool {
    let inv_scale = inverse_scale(scale);

    for tri in mesh.indices.chunks_exact(3) {
        if out.len().saturating_add(3) > max_vertices {
            return false;
        }

        for &idx in tri {
            let Some(src) = mesh.vertices.get(idx) else {
                return false;
            };

            out.push(transform_vertex(
                Vec3::new(src.position[0], src.position[1], src.position[2]),
                Vec3::new(src.normal[0], src.normal[1], src.normal[2]),
                position,
                orientation,
                scale,
                inv_scale,
                color,
            ));
        }
    }

    true
}

#[derive(Clone, Copy)]
struct RenderVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

struct RenderMesh {
    vertices: Vec<RenderVertex>,
    indices: Vec<usize>,
}

impl RenderMesh {
    fn new_sphere_uv(radius: f32, lat_segments: usize, lon_segments: usize) -> Self {
        let vertex_count = (lat_segments + 1) * (lon_segments + 1);
        let index_count = lat_segments * lon_segments * 6;

        let mut vertices = Vec::with_capacity(vertex_count);
        let mut indices = Vec::with_capacity(index_count);

        for lat in 0..=lat_segments {
            let v = lat as f32 / lat_segments as f32;
            let theta = v * std::f32::consts::PI;
            let sin_t = theta.sin();
            let cos_t = theta.cos();

            for lon in 0..=lon_segments {
                let u = lon as f32 / lon_segments as f32;
                let phi = u * std::f32::consts::TAU;
                let sin_p = phi.sin();
                let cos_p = phi.cos();

                let x = radius * sin_t * cos_p;
                let y = radius * cos_t;
                let z = radius * sin_t * sin_p;
                let n = lin_alg::f32::Vec3::new(x, y, z).to_normalized();

                vertices.push(RenderVertex {
                    position: [x, y, z],
                    normal: [n.x, n.y, n.z],
                });
            }
        }

        let row = lon_segments + 1;
        for lat in 0..lat_segments {
            for lon in 0..lon_segments {
                let i0 = lat * row + lon;
                let i1 = i0 + 1;
                let i2 = i0 + row;
                let i3 = i2 + 1;

                indices.push(i0);
                indices.push(i2);
                indices.push(i1);
                indices.push(i1);
                indices.push(i2);
                indices.push(i3);
            }
        }

        Self { vertices, indices }
    }

    fn new_cylinder_open_ended(len: f32, radius: f32, sides: usize) -> Self {
        let vertex_capacity = sides * 2;
        let index_capacity = sides * 6;

        let mut vertices = Vec::with_capacity(vertex_capacity);
        let mut indices = Vec::with_capacity(index_capacity);
        let half = len * 0.5;

        for i in 0..sides {
            let t = i as f32 / sides as f32;
            let angle = t * std::f32::consts::TAU;
            let x = radius * angle.cos();
            let z = radius * angle.sin();
            let n = lin_alg::f32::Vec3::new(x, 0.0, z).to_normalized();

            vertices.push(RenderVertex {
                position: [x, half, z],
                normal: [n.x, n.y, n.z],
            });
            vertices.push(RenderVertex {
                position: [x, -half, z],
                normal: [n.x, n.y, n.z],
            });
        }

        for i in 0..sides {
            let next = (i + 1) % sides;
            let top0 = i * 2;
            let bot0 = top0 + 1;
            let top1 = next * 2;
            let bot1 = top1 + 1;

            indices.push(top0);
            indices.push(bot0);
            indices.push(top1);
            indices.push(top1);
            indices.push(bot0);
            indices.push(bot1);
        }

        Self { vertices, indices }
    }
}

fn append_line(
    out: &mut Vec<Vertex>,
    a: lin_alg::f32::Vec3,
    b: lin_alg::f32::Vec3,
    color: [f32; 4],
    max_vertices: usize,
) -> bool {
    if out.len().saturating_add(2) > max_vertices {
        return false;
    }

    let normal = [0.0, 1.0, 0.0];
    out.push(Vertex {
        position: [a.x, a.y, a.z],
        normal,
        color,
    });
    out.push(Vertex {
        position: [b.x, b.y, b.z],
        normal,
        color,
    });

    true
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
                .map(|i| {
                    Atom::new(Vec3::new(i as f32 * 0.15, 0.0, 0.0), Element::new("C"))
                })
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
        .with_atom_attrs(
            viewer.atom_radii.as_deref(),
            viewer.atom_colors.as_deref(),
        );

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
                mesh_resolution: 16,
            };
            renderer.geometry_cache_key = Some(key);
            renderer.set_outline(Some(Outline::default()));
            assert_eq!(renderer.geometry_cache_key, Some(key));
            renderer.set_outline(None);
            assert_eq!(renderer.geometry_cache_key, Some(key));
        }
    }

    /// `outline_passes` for an opaque molecule in `style`, drawn as meshes.
    fn passes(outline: Option<Outline>, style: RenderStyle) -> OutlinePasses {
        outline_passes(outline, style, false, false, false)
    }

    const RIM: OutlinePasses = OutlinePasses {
        impostor_rim: true,
        mesh_hull: false,
        bond_hull: false,
    };
    const MESH_HULL: OutlinePasses = OutlinePasses {
        impostor_rim: false,
        mesh_hull: true,
        bond_hull: false,
    };
    const NONE: OutlinePasses = OutlinePasses {
        impostor_rim: false,
        mesh_hull: false,
        bond_hull: false,
    };

    #[test]
    fn each_style_gets_its_own_outline_pipelines() {
        let outline = Some(Outline::default());
        assert_eq!(passes(outline, RenderStyle::Circles), RIM);
        assert_eq!(passes(outline, RenderStyle::BallStick), MESH_HULL);
        assert_eq!(passes(outline, RenderStyle::BallOnly), MESH_HULL);
        assert_eq!(passes(outline, RenderStyle::Wireframe), NONE);
    }

    #[test]
    fn no_outline_runs_no_outline_pass_in_any_style() {
        for style in [
            RenderStyle::Circles,
            RenderStyle::BallStick,
            RenderStyle::BallOnly,
            RenderStyle::Wireframe,
        ] {
            for overflow in [false, true] {
                for low in [false, true] {
                    for translucent in [false, true] {
                        let p = outline_passes(None, style, overflow, low, translucent);
                        assert_eq!(p, NONE, "{style:?} {overflow} {low} {translucent}");
                        assert!(!p.any());
                    }
                }
            }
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
                assert_eq!(passes(invisible, style), NONE, "{style:?} width {width_px}");
            }
        }
    }

    /// Past the mesh budget the mesh styles are drawn as impostors (and
    /// BallStick's bonds as instanced cylinders); they stay outlined there.
    #[test]
    fn the_large_molecule_fallback_is_outlined_too() {
        let outline = Some(Outline::default());
        assert_eq!(
            outline_passes(outline, RenderStyle::BallStick, true, false, false),
            OutlinePasses {
                impostor_rim: true,
                mesh_hull: false,
                bond_hull: true,
            }
        );
        assert_eq!(
            outline_passes(outline, RenderStyle::BallOnly, true, false, false),
            RIM
        );
        // Low mode does not apply once the impostors take over.
        assert_eq!(
            outline_passes(outline, RenderStyle::BallStick, true, true, false),
            OutlinePasses {
                impostor_rim: true,
                mesh_hull: false,
                bond_hull: true,
            }
        );
    }

    /// The hull needs the molecule's depth to hide all but the silhouette
    /// band, so the mesh styles drop it while the molecule is translucent.
    /// `Circles` keeps its rim, which lives in each sphere's own fragment.
    #[test]
    fn a_translucent_molecule_keeps_only_the_circles_rim() {
        let outline = Some(Outline::default());
        assert_eq!(
            outline_passes(outline, RenderStyle::Circles, false, false, true),
            RIM
        );
        for style in [RenderStyle::BallStick, RenderStyle::BallOnly] {
            for overflow in [false, true] {
                assert_eq!(
                    outline_passes(outline, style, overflow, false, true),
                    NONE,
                    "{style:?} overflow {overflow}"
                );
            }
        }
    }

    /// BallStick's low mode draws the mesh through the line pipeline, which
    /// has no surface to outline. BallOnly ignores low mode.
    #[test]
    fn ballstick_low_mode_is_not_outlined() {
        let outline = Some(Outline::default());
        assert_eq!(
            outline_passes(outline, RenderStyle::BallStick, false, true, false),
            NONE
        );
        assert_eq!(
            outline_passes(outline, RenderStyle::BallOnly, false, true, false),
            MESH_HULL
        );
        assert_eq!(
            outline_passes(outline, RenderStyle::Circles, false, true, false),
            RIM
        );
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
    /// keep their offsets, and the new colour is a 16-byte aligned tail.
    #[test]
    fn uniforms_layout_keeps_existing_offsets() {
        assert_eq!(std::mem::offset_of!(Uniforms, focal), 72);
        assert_eq!(std::mem::offset_of!(Uniforms, outline_px), 76);
        assert_eq!(std::mem::offset_of!(Uniforms, camera_right), 80);
        assert_eq!(std::mem::offset_of!(Uniforms, camera_forward), 112);
        assert_eq!(std::mem::offset_of!(Uniforms, outline_color), 128);
        assert_eq!(std::mem::size_of::<Uniforms>(), 144);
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
            assert_ne!(previous, next, "{what} should invalidate the geometry cache");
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

    /// Mesh resolution is tracked separately because the LOD worker can change
    /// it at the top of a render, after the caller assembled the frame.
    #[test]
    fn mesh_resolution_and_style_invalidate_the_key() {
        let mut renderer = OffscreenRenderer::new();
        let mut viewer = MoleculeViewer::new();
        viewer.set_molecule(molecule_with(3));

        let base = key_for(&renderer, &viewer);

        renderer.set_mesh_resolution(24);
        assert_ne!(base, key_for(&renderer, &viewer));

        renderer.set_mesh_resolution(16);
        renderer.set_render_style(RenderStyle::Wireframe);
        assert_ne!(base, key_for(&renderer, &viewer));
    }

    /// Normals transform by the inverse transpose of the model matrix, so a
    /// non-uniform scale must scale the normal by the *reciprocal*. Overlay
    /// geometry used to skip that correction while the molecule path applied it,
    /// and `add_cylinder` always sets a `(radius, length, radius)` scale -- so
    /// every overlay cylinder was lit as though it were unscaled.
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
            for (got, want) in vertex.normal.iter().zip([expected.x, expected.y, expected.z]) {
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
        assert_eq!(out.len(), 12, "should stop at the budget, on a triangle boundary");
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
        assert_ne!(base, build(2, RenderStyle::BallStick, 16, false), "molecule");
        assert_ne!(base, build(1, RenderStyle::Wireframe, 16, false), "style");
        assert_ne!(base, build(1, RenderStyle::BallStick, 24, false), "resolution");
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
