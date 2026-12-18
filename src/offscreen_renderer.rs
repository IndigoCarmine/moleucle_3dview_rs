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
    create_gpu_resources, GpuResources, InstanceBuffer, TranslucentBuffers, CYLINDER_VERTICES,
    SPHERE_VERTICES,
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
    scratch: MoleculeScratch,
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
    gpu_vertices: InstanceBuffer,
    gpu_spheres: InstanceBuffer,
    gpu_cylinders: InstanceBuffer,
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
            scratch: MoleculeScratch::default(),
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

        let plan = self.plan_frame(frame);
        let sort_translucent = self.build_molecule_geometry(frame, &plan);
        for (overlay, batch) in self
            .additional_renders
            .iter()
            .zip(&mut self.additional_batches)
        {
            batch.rebuild(overlay.as_ref(), frame);
        }
        let cull_sphere = frame
            .periodic_images
            .filter(|images| images.len() > 1)
            .and_then(|_| self.frame_bounding_sphere(frame));
        let uniforms = self.uniforms(frame, &plan);

        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| "Offscreen GPU resources are not initialized".to_string())?;
        upload_molecule(gpu, render_state, &plan, &self.scratch, &self.per_atom);
        if sort_translucent {
            upload_translucent(&mut gpu.translucent, render_state, &self.translucent_order);
        }
        if plan.cache_miss {
            self.geometry_cache_key = Some(plan.cache_key);
        }
        for batch in &mut self.additional_batches {
            batch.upload(render_state);
        }
        let gpu = &*gpu;

        render_state
            .queue
            .write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        let image_offsets = write_image_offsets(gpu, render_state, frame, cull_sphere);
        let translucent_runs: &[DepthRun<TranslucentKind>] =
            if plan.per_atom && self.per_atom.has_translucent() {
                &self.translucent_order.runs
            } else {
                &[]
            };

        let mut encoder =
            render_state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("offscreen-render-encoder"),
                });
        {
            let mut pass = begin_pass(&mut encoder, &color_view, &depth_view, frame.clear_color);
            pass.set_bind_group(0, &gpu.uniform_bind_group, &[]);
            // Every opaque draw (depth write) before every translucent one
            // (depth test only), across the whole periodic tiling. Translucent
            // draws are not sorted among themselves, except per-atom geometry.
            for translucent_phase in [false, true] {
                for &image_offset in &image_offsets {
                    pass.set_bind_group(1, &gpu.image_bind_group, &[image_offset]);
                    if plan.per_atom {
                        draw_per_atom(
                            &mut pass,
                            gpu,
                            plan.rim,
                            translucent_phase,
                            translucent_runs,
                        );
                    } else if plan.molecule_translucent == translucent_phase {
                        draw_molecule(&mut pass, gpu, &plan);
                    }
                    for batch in &self.additional_batches {
                        if batch.translucent == translucent_phase {
                            batch.draw(&mut pass, gpu, plan.circles);
                        }
                    }
                }
            }
        }
        render_state.queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    /// Decide what this frame draws and which instances it rebuilds.
    fn plan_frame(&mut self, frame: &RenderFrameState<'_>) -> FramePlan {
        let render_style = drawn_style(self.preference.render_style());
        let per_atom = frame.atom_styles.is_some() && frame.molecule.is_some();
        let cache_key = self.build_geometry_cache_key(frame);
        FramePlan {
            render_style,
            per_atom,
            use_lines: !per_atom && matches!(render_style, RenderStyle::Wireframe),
            use_sticks: !per_atom && matches!(render_style, RenderStyle::BallStick),
            circles: !per_atom && matches!(render_style, RenderStyle::Circles),
            cache_key,
            cache_miss: self.geometry_cache_key != Some(cache_key),
            molecule_translucent: !per_atom && self.molecule_translucency(frame),
            rim: if per_atom {
                // Some atoms may have surfaces whatever the global style is.
                self.outline.is_some_and(|o| o.is_visible())
            } else {
                outline_rim(self.outline, render_style)
            },
            eye: eye_from_view_proj(&frame.view_proj)
                .or(frame.camera_position)
                .unwrap_or(Vec3::new(0.0, 0.0, 0.0)),
        }
    }

    /// Rebuild the molecule's CPU instances the plan asks for, and re-sort the
    /// per-atom translucent part when the view or the geometry changed (a
    /// still frame reuses the last order). Returns whether it was re-sorted.
    fn build_molecule_geometry(&mut self, frame: &RenderFrameState<'_>, plan: &FramePlan) -> bool {
        if plan.rebuild_per_atom() {
            self.per_atom
                .fill(frame, AtomMode::from_render_style(plan.render_style));
        }
        let order_key = (frame.geometry_revision, frame.view_proj.map(f32::to_bits));
        let sort_translucent = plan.per_atom
            && self.per_atom.has_translucent()
            && (plan.rebuild_per_atom() || self.translucent_order_key != Some(order_key));
        if sort_translucent {
            self.translucent_order.sort(
                &self.per_atom,
                plan.eye,
                frame.camera_forward.to_normalized(),
            );
            self.translucent_order_key = Some(order_key);
        }

        let scratch = &mut self.scratch;
        if plan.rebuild_spheres() {
            Self::fill_impostor_instances(&mut scratch.circles, plan.render_style, frame);
        }
        if plan.rebuild_sticks() {
            // Opaque balls hide the stick ends inside them.
            fill_stick_instances(
                &mut scratch.sticks,
                &mut scratch.atom_colors,
                frame,
                !plan.molecule_translucent,
            );
        }
        if plan.rebuild_lines() {
            Self::fill_line_instances(
                &mut scratch.bond_lines,
                &mut scratch.crosses,
                &mut scratch.bonded,
                frame,
            );
        }
        sort_translucent
    }

    fn uniforms(&self, frame: &RenderFrameState<'_>, plan: &FramePlan) -> Uniforms {
        let (outline_px, outline_color) = outline_uniforms(self.outline.filter(|_| plan.rim));
        let eye = plan.eye;
        let v4 = |v: Vec3| [v.x, v.y, v.z, 0.0];
        Uniforms {
            view_proj: frame.view_proj,
            viewport: [self.width as f32, self.height as f32],
            focal: 1.0 / (frame.fov_y * 0.5).tan(),
            outline_px,
            outline_color,
            camera_right: v4(frame.camera_right),
            camera_up: v4(frame.camera_up),
            camera_forward: v4(frame.camera_forward),
            eye: [
                eye.x,
                eye.y,
                eye.z,
                pixels_per_unit(&frame.view_proj, self.height as f32),
            ],
            eye_clip: transform_point(&frame.view_proj, eye),
        }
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

/// What one frame draws, decided before anything is built.
#[derive(Clone, Copy)]
struct FramePlan {
    /// The style the frame is drawn in ([`drawn_style`]).
    render_style: RenderStyle,
    /// Per-atom styles: built by `PerAtomGeometry` and drawn by
    /// [`draw_per_atom`] instead of the global style's builders.
    per_atom: bool,
    use_lines: bool,
    use_sticks: bool,
    circles: bool,
    cache_key: GeometryCacheKey,
    /// Instances don't depend on the camera: rebuild them only on a miss.
    cache_miss: bool,
    molecule_translucent: bool,
    rim: bool,
    eye: Vec3,
}

impl FramePlan {
    fn rebuild_spheres(&self) -> bool {
        !self.per_atom && !self.use_lines && self.cache_miss
    }

    fn rebuild_sticks(&self) -> bool {
        self.use_sticks && self.cache_miss
    }

    fn rebuild_lines(&self) -> bool {
        self.use_lines && self.cache_miss
    }

    fn rebuild_per_atom(&self) -> bool {
        self.per_atom && self.cache_miss
    }
}

/// CPU instance scratch for the global styles, reused across frames.
#[derive(Default)]
struct MoleculeScratch {
    circles: Vec<CircleInstance>,
    sticks: Vec<CylinderInstance>,
    /// Per-atom packed colours the sticks are coloured from.
    atom_colors: Vec<u32>,
    bond_lines: Vec<BondLineInstance>,
    crosses: Vec<AtomCrossInstance>,
    /// Whether each atom has a visible bond.
    bonded: Vec<bool>,
}

/// Upload the molecule instances `plan` rebuilt.
fn upload_molecule(
    gpu: &mut GpuResources,
    render_state: &egui_wgpu::RenderState,
    plan: &FramePlan,
    scratch: &MoleculeScratch,
    per_atom: &PerAtomGeometry,
) {
    const CIRCLES: &str = "offscreen-circles-instance-buffer";
    const STICKS: &str = "offscreen-stick-instance-buffer";
    const LINES: &str = "offscreen-bond-line-buffer";
    const CROSSES: &str = "offscreen-atom-cross-buffer";
    if plan.rebuild_spheres() {
        gpu.circles.upload(render_state, CIRCLES, &scratch.circles);
    }
    if plan.rebuild_sticks() {
        gpu.sticks.upload(render_state, STICKS, &scratch.sticks);
    }
    if plan.rebuild_per_atom() {
        gpu.circles.upload(render_state, CIRCLES, &per_atom.spheres);
        gpu.sticks.upload(render_state, STICKS, &per_atom.sticks);
        gpu.bond_lines.upload(render_state, LINES, &per_atom.lines);
        gpu.atom_crosses
            .upload(render_state, CROSSES, &per_atom.crosses);
    }
    if plan.rebuild_lines() {
        gpu.bond_lines
            .upload(render_state, LINES, &scratch.bond_lines);
        gpu.atom_crosses
            .upload(render_state, CROSSES, &scratch.crosses);
    }
}

/// Upload the per-atom translucent primitives in their back-to-front order.
fn upload_translucent(
    buffers: &mut TranslucentBuffers,
    render_state: &egui_wgpu::RenderState,
    order: &TranslucentOrder,
) {
    let rs = render_state;
    buffers
        .spheres
        .upload(rs, "offscreen-translucent-sphere-buffer", &order.spheres);
    buffers
        .sticks
        .upload(rs, "offscreen-translucent-stick-buffer", &order.sticks);
    buffers
        .lines
        .upload(rs, "offscreen-translucent-line-buffer", &order.lines);
    buffers
        .crosses
        .upload(rs, "offscreen-translucent-cross-buffer", &order.crosses);
}

/// Write one aligned translation slot per periodic image that survives
/// frustum culling against `cull_sphere`, and return their offsets.
fn write_image_offsets(
    gpu: &GpuResources,
    render_state: &egui_wgpu::RenderState,
    frame: &RenderFrameState<'_>,
    cull_sphere: Option<(Vec3, f32)>,
) -> Vec<u32> {
    let translations: Vec<Vec3> = frame
        .periodic_images
        .map(|images| images.translations().collect())
        .unwrap_or_else(|| vec![Vec3::new(0.0, 0.0, 0.0)]);
    let cull = cull_sphere.map(|(center, radius)| {
        let frustum = crate::frustum::Frustum::from_view_proj(&frame.view_proj);
        (frustum, center, radius)
    });
    translations
        .iter()
        .filter(|&&translation| match &cull {
            Some((frustum, center, radius)) => {
                frustum.intersects_sphere(*center + translation, *radius)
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
}

/// Open the frame's one render pass, clearing colour to `clear_color` and
/// depth to 1.
fn begin_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    color_view: &'a wgpu::TextureView,
    depth_view: &'a wgpu::TextureView,
    clear_color: [f32; 4],
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("offscreen-pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: clear_color[0] as f64,
                    g: clear_color[1] as f64,
                    b: clear_color[2] as f64,
                    a: clear_color[3] as f64,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Draw the molecule in its global style.
fn draw_molecule(pass: &mut wgpu::RenderPass<'_>, gpu: &GpuResources, plan: &FramePlan) {
    let depth_write = !plan.molecule_translucent;
    if plan.use_lines {
        gpu.bond_lines
            .draw(pass, gpu.bond_line_pipeline.get(depth_write), 4);
        gpu.atom_crosses
            .draw(pass, gpu.atom_cross_pipeline.get(depth_write), 6);
        return;
    }
    // Sticks before balls: a translucent molecule blends in this order.
    if plan.use_sticks {
        let pipeline = gpu.cylinders(plan.rim).get(depth_write);
        gpu.sticks.draw(pass, pipeline, CYLINDER_VERTICES);
    }
    if plan.circles {
        let pipeline = gpu.circles(plan.rim).get(depth_write);
        gpu.circles
            .draw_quads(pass, pipeline, &gpu.circles_quad_buffer);
    } else {
        let pipeline = gpu.spheres(plan.rim).get(depth_write);
        gpu.circles.draw(pass, pipeline, SPHERE_VERTICES);
    }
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
    let (sticks, spheres) = (gpu.cylinders(rim), gpu.spheres(rim));
    if !translucent_phase {
        gpu.bond_lines
            .draw(pass, gpu.bond_line_pipeline.get(true), 4);
        gpu.atom_crosses
            .draw(pass, gpu.atom_cross_pipeline.get(true), 6);
        gpu.sticks.draw(pass, sticks.get(true), CYLINDER_VERTICES);
        gpu.circles.draw(pass, spheres.get(true), SPHERE_VERTICES);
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
        buffer.draw_range(pass, pipeline, vertices, run.start..run.end);
    }
}

impl AdditionalBatch {
    /// Rebuild the CPU geometry from `overlay`, unless it reports an unchanged
    /// revision.
    fn rebuild(&mut self, overlay: &dyn AdditionalRender, frame: &RenderFrameState<'_>) {
        let revision = overlay.revision(frame);
        if self.built && revision.is_some() && revision == self.revision {
            return;
        }
        self.revision = revision;
        self.built = true;
        self.needs_upload = true;

        self.scene.clear();
        overlay.update_scene(&mut self.scene, frame);
        self.pipeline = overlay.gpu_pipeline();

        self.vertices.clear();
        append_scene_triangles(&self.scene, &mut self.vertices, MAX_RENDER_VERTICES);

        self.cylinders.clear();
        self.cylinders
            .extend(self.scene.cylinder_impostors.iter().map(|c| {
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

        let vertices: &[Vertex] = if self.draws_vertices() {
            &self.vertices
        } else {
            &[]
        };
        let spheres = &self.scene.sphere_impostors;
        let cylinders = &self.scene.cylinder_impostors;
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
        self.bounds = bounds;
        self.translucent = translucent;
    }

    /// Upload the geometry if it changed since the last upload.
    fn upload(&mut self, render_state: &egui_wgpu::RenderState) {
        if !self.needs_upload {
            return;
        }
        self.needs_upload = false;
        if self.draws_vertices() {
            self.gpu_vertices.upload(
                render_state,
                "offscreen-additional-vertex-buffer",
                &self.vertices,
            );
        } else {
            self.gpu_vertices.count = 0;
        }
        self.gpu_spheres.upload(
            render_state,
            "offscreen-additional-sphere-instance-buffer",
            &self.scene.sphere_impostors,
        );
        self.gpu_cylinders.upload(
            render_state,
            "offscreen-additional-cylinder-instance-buffer",
            &self.cylinders,
        );
    }

    /// Draw the batch. Its spheres take the molecule's sphere pipeline
    /// (`circles` or exact), so a highlight and its atom share one depth
    /// mapping.
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, gpu: &GpuResources, circles: bool) {
        let depth_write = !self.translucent;
        let vertex_pipeline = match self.pipeline {
            GpuPipeline::Triangles => Some(gpu.additional_pipeline.get(depth_write)),
            GpuPipeline::Wireframe => Some(gpu.wire_pipeline.get(depth_write)),
            GpuPipeline::SphereImpostor | GpuPipeline::CylinderImpostor => None,
        };
        if let (Some(pipeline), Some(buffer), true) = (
            vertex_pipeline,
            &self.gpu_vertices.buffer,
            self.gpu_vertices.count > 0,
        ) {
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..self.gpu_vertices.count, 0..1);
        }

        self.gpu_cylinders.draw(
            pass,
            gpu.cylinder_overlay_pipeline.get(depth_write),
            CYLINDER_VERTICES,
        );

        if circles {
            self.gpu_spheres.draw_quads(
                pass,
                gpu.circles_pipeline.get(depth_write),
                &gpu.circles_quad_buffer,
            );
        } else {
            self.gpu_spheres
                .draw(pass, gpu.sphere_pipeline.get(depth_write), SPHERE_VERTICES);
        }
    }

    /// Whether the batch's pipeline draws its baked vertices at all.
    fn draws_vertices(&self) -> bool {
        matches!(
            self.pipeline,
            GpuPipeline::Triangles | GpuPipeline::Wireframe
        )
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
