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

/// Reported by the deprecated [`OffscreenRenderer::mesh_resolution`].
const DEFAULT_MESH_RESOLUTION: usize = 3;
const SAFE_MAX_VERTEX_BUFFER_BYTES: usize = 240 * 1024 * 1024;
/// Vertex budget of one overlay's triangle (or line) batch.
const MAX_RENDER_VERTICES: usize = SAFE_MAX_VERTEX_BUFFER_BYTES / std::mem::size_of::<Vertex>();

/// Maximum instances per `Wireframe` buffer, sized against the larger line
/// instance type so one limit covers both.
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
    /// **Withdrawn**: drawn exactly as [`RenderStyle::Circles`]. For van der
    /// Waals spheres set per-atom radii on `Circles`.
    #[deprecated(note = "use RenderStyle::Circles; BallOnly is drawn exactly as Circles")]
    BallOnly,
    /// Sphere impostors at half the van der Waals radius. The default.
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

/// One ray-traced cylinder impostor from `a` to `b`. The part from `a` up to
/// `split` (a distance along the axis) takes `color_a`, the rest `color_b`
/// (both [`pack_rgba`]). `split` is not always the midpoint: an opaque stick
/// is trimmed to the part outside its balls, but changes colour at the bond's
/// midpoint.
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

/// Per-bond `Wireframe` instance: two half-bond segments meeting at the
/// midpoint, each in the colour of the atom on its side.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BondLineInstance {
    a: [f32; 3],
    color_a: u32,
    b: [f32; 3],
    color_b: u32,
}

/// `Wireframe` cross marker for an atom with no visible bond. Its size is
/// `CROSS_SPAN` in the line shader.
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
    /// Outline width in pixels, for the outlined fragment entry points.
    outline_px: f32,
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    camera_forward: [f32; 4],
    /// Outline colour (`a` unused).
    outline_color: [f32; 4],
    /// `xyz`: the eye in world space (impostor ray origin). `w`: pixels per
    /// world unit at clip `w = 1`.
    eye: [f32; 4],
    /// The eye through `view_proj`.
    eye_clip: [f32; 4],
}

/// A line of constant on-screen width along the silhouettes of the molecule's
/// spheres and sticks. Set it with [`OffscreenRenderer::set_outline`].
///
/// It is a rim inside each impostor's silhouette, so it also works on a
/// translucent molecule. [`RenderStyle::Wireframe`] and overlays from
/// additional renders are never outlined, nor are the curves where two
/// shapes interpenetrate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outline {
    /// Line width in pixels of the render target (egui points in the
    /// interactive view; [`crate::InteractiveMoleculeViewport::render_image`]
    /// scales it to match). A sphere is never more than half rim.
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

/// Whether the molecule's impostors take their outlined (rim) pipelines.
fn outline_rim(outline: Option<Outline>, render_style: RenderStyle) -> bool {
    outline.is_some_and(|o| o.is_visible()) && drawn_style(render_style) != RenderStyle::Wireframe
}

/// The style a frame is drawn in: `BallOnly` is drawn as `Circles`.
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

/// Identifies the geometry uploaded to the GPU; an unchanged key skips the
/// rebuild and upload. Everything about the molecule is in
/// [`RenderFrameState::geometry_revision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GeometryCacheKey {
    geometry_revision: u64,
    render_style: RenderStyle,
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
    /// Index-aligned with `additional_renders`.
    additional_batches: Vec<AdditionalBatch>,
    /// Whether the molecule draws in the translucent phase, keyed by geometry
    /// revision.
    translucent_cache: Option<(u64, bool)>,
    /// The molecule's bounding sphere, keyed by geometry revision.
    molecule_bounds: Option<(u64, Vec3, f32)>,
    // CPU scratch reused across frames.
    scratch_circle_instances: Vec<CircleInstance>,
    scratch_stick_instances: Vec<CylinderInstance>,
    scratch_atom_colors: Vec<u32>,
    scratch_bond_line_instances: Vec<BondLineInstance>,
    scratch_atom_cross_instances: Vec<AtomCrossInstance>,
    scratch_bonded_atoms: Vec<bool>,
    outline: Option<Outline>,
    /// Geometry of a frame with per-atom styles; empty otherwise.
    per_atom: PerAtomGeometry,
    /// `per_atom`'s translucent part sorted back to front, keyed by geometry
    /// revision and the projection's bits.
    translucent_order: TranslucentOrder,
    translucent_order_key: Option<(u64, [u32; 16])>,
}

/// One [`AdditionalRender`]'s CPU scratch and GPU buffers, kept across frames.
#[derive(Default)]
struct AdditionalBatch {
    scene: Scene,
    /// The scene's entities baked into world-space triangles.
    vertices: Vec<Vertex>,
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
    /// World-space bounds of the geometry, folded into frustum culling.
    bounds: Option<(Vec3, Vec3)>,
    translucent: bool,
    /// [`AdditionalRender::revision`] at the last build; `None` rebuilds
    /// every frame.
    revision: Option<u64>,
    built: bool,
    /// The GPU copy is behind the CPU geometry.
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
    /// else.
    #[deprecated(note = "there is no low (line) mode any more; every style is drawn in full")]
    pub fn set_is_low_mode(&mut self, low: bool) {
        self.preference.is_low_mode = low;
    }

    /// The silhouette outline drawn around the molecule's atoms and bonds, if
    /// any.
    pub fn outline(&self) -> Option<Outline> {
        self.outline
    }

    /// Outline the molecule's spheres and sticks, or `None` (the default) for
    /// no outline. See [`Outline`]. With per-atom styles
    /// ([`RenderFrameState::atom_styles`]) every ball, sphere and stick is
    /// outlined, lines never. Cheap to toggle every frame.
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
    /// Over a transparent background the bytes are **premultiplied** alpha;
    /// divide by alpha before writing a PNG, as
    /// [`crate::InteractiveMoleculeViewport::render_image`] does.
    ///
    /// Blocks until the GPU finishes the copy.
    pub fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
        let texture = self
            .color_texture
            .as_ref()
            .ok_or_else(|| "No color target to read; render a frame first".to_string())?;
        let (width, height) = (self.width, self.height);
        if width == 0 || height == 0 {
            return Err("Color target has zero size".to_string());
        }

        // Rows are padded to the copy alignment, then compacted after mapping.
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
        // Per-atom frames are built by `PerAtomGeometry` and drawn by
        // `draw_per_atom` instead of the global style's builders.
        let per_atom = frame.atom_styles.is_some() && frame.molecule.is_some();
        let use_lines = !per_atom && matches!(render_style, RenderStyle::Wireframe);
        let use_sticks = !per_atom && matches!(render_style, RenderStyle::BallStick);
        let circles = !per_atom && matches!(render_style, RenderStyle::Circles);

        // Instances don't depend on the camera: rebuild them only on a cache miss.
        let cache_key = self.build_geometry_cache_key(frame);
        let cache_miss = self.geometry_cache_key != Some(cache_key);
        let rebuild_spheres = !per_atom && !use_lines && cache_miss;
        let rebuild_sticks = use_sticks && cache_miss;
        let rebuild_lines = use_lines && cache_miss;
        let rebuild_per_atom = per_atom && cache_miss;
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
        // A still frame reuses the last back-to-front order.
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

        for (index, additional) in self.additional_renders.iter().enumerate() {
            let batch = &mut self.additional_batches[index];

            // An unchanged revision keeps the retained buffers.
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

            let vertices: &[Vertex] = if Self::additional_vertex_pipeline_draws(batch.pipeline) {
                &batch.vertices
            } else {
                &[]
            };
            let spheres = &batch.scene.sphere_impostors;
            let cylinders = &batch.scene.cylinder_impostors;
            let vec3 = |p: [f32; 3]| Vec3::new(p[0], p[1], p[2]);
            let around = move |center: [f32; 3], radius: f32| {
                let radius = Vec3::new(radius, radius, radius);
                [vec3(center) - radius, vec3(center) + radius]
            };
            let bounds = bounds_of(
                vertices
                    .iter()
                    .map(|v| vec3(v.position))
                    .chain(spheres.iter().flat_map(|s| around(s.center, s.radius)))
                    .chain(cylinders.iter().flat_map(|c| {
                        [c.start, c.end]
                            .into_iter()
                            .flat_map(move |end| around(end, c.radius))
                    })),
            );
            let translucent = vertices.iter().any(|v| v.color[3] < 1.0)
                || spheres.iter().any(|s| s.color[3] < 1.0)
                || cylinders.iter().any(|c| c.color[3] < 1.0);
            batch.bounds = bounds;
            batch.translucent = translucent;
        }

        // Needs `&mut self`, so before `gpu` is borrowed.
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

        for batch in &mut self.additional_batches {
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

        // One aligned uniform slot per periodic image that survives frustum
        // culling; every image replays the same uploaded geometry.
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

            // Every opaque draw (depth write) before every translucent one
            // (depth test only). Translucent draws are not sorted among
            // themselves, except per-atom geometry.
            pass.set_bind_group(0, &gpu.uniform_bind_group, &[]);

            // Overlay spheres use the molecule's sphere pipeline, so a
            // highlight and its atom share one depth mapping.
            let overlay_spheres = |depth_write: bool| {
                if circles {
                    gpu.circles_pipeline.get(depth_write)
                } else {
                    gpu.sphere_pipeline.get(depth_write)
                }
            };

            // Images inside phases, so opaque-before-translucent holds across
            // the whole tiling.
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
                            // Sticks before balls: a translucent molecule
                            // blends in this order.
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

        self.scratch_circle_instances = circle_scratch;
        self.scratch_stick_instances = stick_scratch;
        self.scratch_atom_colors = color_scratch;
        self.scratch_bond_line_instances = bond_line_scratch;
        self.scratch_atom_cross_instances = cross_scratch;
        self.scratch_bonded_atoms = bonded_scratch;
        Ok(())
    }

    /// Draw a per-atom frame's molecule: the opaque part writing depth, or the
    /// translucent part back to front (`runs`) without depth writes.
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

    /// Always `false`.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn lod_enabled(&self) -> bool {
        false
    }

    /// Does nothing.
    #[deprecated(note = "atoms and bonds are ray-traced impostors; there is no mesh LOD")]
    pub fn submit_lod_distance(&self, _distance: f32) {}

    /// Does nothing.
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
            // COPY_SRC for `read_rgba`.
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

    /// Fill the `Wireframe` instances: one per bond, and a cross per atom that
    /// no visible bond reaches.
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
            // Marked even past the instance budget: only an atom whose bonds
            // are all hidden takes a cross.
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

    /// Fill `out` with one sphere impostor per visible atom, at the radius
    /// `render_style` draws atoms with.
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

    /// A sphere containing everything one image draws, overlays included
    /// (a simulation cell reaches past the atoms).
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

    /// Whether the molecule draws in the translucent phase (no depth writes),
    /// memoized against the geometry revision.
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

/// The centre of projection of `view_proj` (column-major): the world point
/// whose clip `x`, `y` and `w` are zero. `None` for an orthographic or
/// degenerate matrix.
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

/// Pixels a world length spans per unit of clip `w`: a length `L` at clip
/// depth `w` covers `L * pixels_per_unit / w` pixels.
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

/// Bake a [`Scene`]'s entities into world-space triangles, appending to `out`
/// up to `max_vertices`.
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

/// Orders past this are drawn as this many parallel sticks.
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

/// Lateral offsets of the parallel sticks drawn for a bond of `order`.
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

/// Componentwise reciprocal of a scale, with zero components mapped to zero
/// (normals scale by the reciprocal).
#[inline]
fn inverse_scale(scale: Vec3) -> Vec3 {
    let safe = |v: f32| if v.abs() > 1e-6 { 1.0 / v } else { 0.0 };
    Vec3::new(safe(scale.x), safe(scale.y), safe(scale.z))
}

/// Place one overlay mesh vertex in world space.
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

    /// Every style but Wireframe is outlined; BallOnly as Circles.
    #[test]
    #[allow(deprecated)]
    fn every_surface_style_gets_the_impostor_rim() {
        let outline = Some(Outline::default());
        assert!(outline_rim(outline, RenderStyle::Circles));
        assert!(outline_rim(outline, RenderStyle::BallStick));
        assert!(outline_rim(outline, RenderStyle::BallOnly));
        assert!(!outline_rim(outline, RenderStyle::Wireframe));
    }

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

    /// `IMPOSTOR_SHADER` reads these fixed byte offsets.
    #[test]
    fn cylinder_instance_layout_matches_the_shader_attributes() {
        assert_eq!(std::mem::offset_of!(CylinderInstance, radius), 12);
        assert_eq!(std::mem::offset_of!(CylinderInstance, b), 16);
        assert_eq!(std::mem::offset_of!(CylinderInstance, split), 28);
        assert_eq!(std::mem::offset_of!(CylinderInstance, color_a), 32);
        assert_eq!(std::mem::offset_of!(CylinderInstance, color_b), 36);
        assert_eq!(std::mem::size_of::<CylinderInstance>(), 40);
    }

    /// Also through an export's crop matrix.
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

    #[test]
    fn replacing_the_molecule_invalidates_the_key() {
        let renderer = OffscreenRenderer::new();
        let mut viewer = MoleculeViewer::new();

        viewer.set_molecule(molecule_with(3));
        let first = key_for(&renderer, &viewer);

        viewer.set_molecule(molecule_with(5));
        let second = key_for(&renderer, &viewer);
        assert_ne!(first, second);

        // Even an identical replacement.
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

        // The memo must not hand back an index from before the clear.
        assert_eq!(scene.unit_cylinder_mesh(10), 0);
    }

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

    /// The revision covers every input `update_scene` can read.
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

    /// A frame without `with_geometry_revision` never hits the cache.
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
