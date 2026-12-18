//! [`SchematicRenderer`]: the GPU side of the schematic style.
//!
//! Completely separate from [`crate::OffscreenRenderer`]: its own pipelines,
//! shaders, targets and caches. Nothing here is touched by the default
//! renderer's render path, so its speed is unaffected.

use egui::TextureId;
use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use wgpu::util::DeviceExt;

use super::skeleton::{Primitive, Shape, Skeleton};
use super::style::{srgb3_to_linear, HueFamily, SchematicStyle, UnitColoring, UNIT_BASES};
use crate::additional_render::AdditionalRender;
use crate::atom_style::{
    atom_style_at, order_back_to_front, AtomMode, AtomStyle, DepthItem, DepthRun,
};
use crate::frame_state::RenderFrameState;
use crate::offscreen_renderer::{Outline, RenderStyle};
use crate::renderer::MoleculeRenderer;
use crate::scene_types::Scene;
use crate::viewport::ExportedImage;

const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Supersampling of the interactive view. Exports pick their own through the
/// host (which renders larger) or [`SchematicRenderer::set_supersample`].
pub const DEFAULT_SUPERSAMPLE: u32 = 2;
/// The internal target is never allowed to exceed this many pixels, whatever
/// the supersample factor asks for.
const MAX_INTERNAL_PIXELS: u64 = 64 * 1024 * 1024;

/// One capsule (or sphere, when `a == b`) as the GPU sees it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CapsuleInstance {
    /// xyz: end a, w: radius.
    pub a_radius: [f32; 4],
    /// xyz: end b, w: minimum halo push-back (nm) for multi-piece strokes,
    /// `0` for the default.
    pub b_pad: [f32; 4],
    /// Linear RGB and alpha.
    pub color: [f32; 4],
}

/// One ring-plate triangle as the GPU sees it: the triangle `p0 p1 p2`
/// thickened by `radius` on both sides of its plane.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SlabInstance {
    /// xyz: corner 0, w: half thickness.
    pub p0_radius: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
    /// Linear RGB and alpha.
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [f32; 16],
    inv_view_proj: [f32; 16],
    light: [f32; 4],
    params: [f32; 4],
    outline_color: [f32; 4],
    viewport: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompositeUniforms {
    background: [f32; 4],
    params: [f32; 4],
}

struct Gpu {
    body: wgpu::RenderPipeline,
    slab: wgpu::RenderPipeline,
    /// `slab` blended and writing no depth: translucent ring plates of a
    /// frame with per-atom styles. (Translucent capsules use `overlay`.)
    slab_translucent: wgpu::RenderPipeline,
    halo: wgpu::RenderPipeline,
    overlay: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    composite_layout: wgpu::BindGroupLayout,
    composite_buffer: wgpu::Buffer,
}

struct Targets {
    output: wgpu::Texture,
    output_view: wgpu::TextureView,
    scene_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    composite_bind_group: wgpu::BindGroup,
    supersample: u32,
}

/// A growable instance buffer.
#[derive(Default)]
struct InstanceBuffer {
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    count: u32,
}

impl InstanceBuffer {
    fn upload<T: bytemuck::Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[T],
        label: &str,
    ) {
        self.count = data.len() as u32;
        if data.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if let Some(buffer) = self
            .buffer
            .as_ref()
            .filter(|_| bytes.len() <= self.capacity)
        {
            queue.write_buffer(buffer, 0, bytes);
            return;
        }
        // Grow geometrically so a slowly growing scene does not reallocate
        // every frame.
        let size = bytes.len().max(self.capacity * 2).max(4096);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytes);
        self.buffer = Some(buffer);
        self.capacity = size;
    }
}

/// What the cached instances were built from.
#[derive(Clone, Copy, PartialEq)]
struct CacheKey {
    geometry_revision: u64,
    molecule: usize,
    atom_count: usize,
    style_seq: u64,
    image_count: usize,
    image_hash: u64,
    has_atom_colors: bool,
    has_atom_styles: bool,
}

/// Draws molecules as an abstract, coarse-grained illustration: the
/// molecule's skeleton ([`Skeleton`]) as soft, flat-shaded capsules and blobs
/// on an off-white background, with no atoms or hydrogens.
///
/// Implements the same [`MoleculeRenderer`] trait as
/// [`crate::OffscreenRenderer`] and takes the same [`RenderFrameState`], so it
/// plugs into [`crate::InteractiveMoleculeViewport::with_renderer`] unchanged:
///
/// ```no_run
/// # use moleucle_3dview_rs::{InteractiveMoleculeViewport, schematic::SchematicRenderer};
/// let mut viewport = InteractiveMoleculeViewport::with_renderer(SchematicRenderer::new());
/// ```
///
/// How the shared frame description is interpreted:
/// - `molecule`, camera, `geometry_revision`, `visible`, `periodic_images`,
///   `molecule_opacity`: as in every renderer. A primitive is hidden when any
///   atom it stands for is hidden.
/// - `clear_color`: its alpha decides transparent vs opaque; an opaque
///   background is replaced by [`super::SchematicPalette::background`] unless
///   that is `None`.
/// - `atom_colors`: hue source for [`UnitColoring::AtomColors`].
/// - `atom_styles`: a part takes the mode most of its atoms have and their
///   mean opacity (a part whose atoms are all at opacity 0 is not drawn).
///   [`AtomMode::BallStick`] draws the part as usual, [`AtomMode::Spheres`]
///   as beads on its atoms (a stroke becomes a row of balls; blobs and ring
///   plates stay), [`AtomMode::Wireframe`] as a thin stroke (ring plates
///   become their rim). Translucent parts are drawn after the opaque ones,
///   back to front, without halos.
/// - `color_fn`, `atom_radii`, `render_style`, `mesh_resolution`,
///   `is_low_mode`: atom-level knobs with no meaning for a skeleton; ignored.
/// - Overlays ([`AdditionalRender`]): their sphere impostors and entities are
///   drawn as translucent spheres / capsules on top; arbitrary meshes are
///   approximated by their bounding sphere.
pub struct SchematicRenderer {
    /// Set only inside [`Self::export_image`]: the composite then writes
    /// straight alpha, read back without an 8-bit un-premultiply.
    straight_output: bool,
    style: SchematicStyle,
    style_seq: u64,
    render_style: RenderStyle,
    outline: Option<Outline>,
    supersample: u32,
    overlays: Vec<Box<dyn AdditionalRender>>,
    overlay_scene: Scene,
    overlay_instances: Vec<CapsuleInstance>,

    width: u32,
    height: u32,
    gpu: Option<Gpu>,
    targets: Option<Targets>,
    texture_id: Option<TextureId>,

    cache_key: Option<CacheKey>,
    skeleton: Skeleton,
    instances: Vec<CapsuleInstance>,
    slab_instances: Vec<SlabInstance>,
    instance_buffer: InstanceBuffer,
    slab_buffer: InstanceBuffer,
    overlay_buffer: InstanceBuffer,
    /// Translucent parts of a frame with per-atom styles, in build order,
    /// then laid out back to front for the current view.
    translucent: Vec<CapsuleInstance>,
    translucent_slabs: Vec<SlabInstance>,
    translucent_order: TranslucentOrder,
    translucent_order_key: Option<(u64, [u32; 16])>,
    translucent_buffer: InstanceBuffer,
    translucent_slab_buffer: InstanceBuffer,
}

impl Default for SchematicRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl SchematicRenderer {
    pub fn new() -> Self {
        Self::with_style(SchematicStyle::default())
    }

    pub fn with_style(style: SchematicStyle) -> Self {
        Self {
            style,
            style_seq: 0,
            render_style: RenderStyle::default(),
            outline: None,
            supersample: DEFAULT_SUPERSAMPLE,
            straight_output: false,
            overlays: Vec::new(),
            overlay_scene: Scene::default(),
            overlay_instances: Vec::new(),
            width: 0,
            height: 0,
            gpu: None,
            targets: None,
            texture_id: None,
            cache_key: None,
            skeleton: Skeleton::default(),
            instances: Vec::new(),
            slab_instances: Vec::new(),
            instance_buffer: InstanceBuffer::default(),
            slab_buffer: InstanceBuffer::default(),
            overlay_buffer: InstanceBuffer::default(),
            translucent: Vec::new(),
            translucent_slabs: Vec::new(),
            translucent_order: TranslucentOrder::default(),
            translucent_order_key: None,
            translucent_buffer: InstanceBuffer::default(),
            translucent_slab_buffer: InstanceBuffer::default(),
        }
    }

    pub fn style(&self) -> &SchematicStyle {
        &self.style
    }

    /// Change the look. Re-extracts the skeleton on the next frame only when
    /// its geometry parameters changed.
    pub fn set_style(&mut self, style: SchematicStyle) {
        if style != self.style {
            self.style = style;
            self.style_seq = self.style_seq.wrapping_add(1);
        }
    }

    pub fn supersample(&self) -> u32 {
        self.supersample
    }

    /// Render internally at `factor`× the output size and box-filter down
    /// (1–4). Clamped further when the internal target would not fit.
    pub fn set_supersample(&mut self, factor: u32) {
        self.supersample = factor.clamp(1, 4);
    }

    /// The skeleton of the last rendered molecule.
    pub fn skeleton(&self) -> &Skeleton {
        &self.skeleton
    }

    /// Number of primitives (including periodic copies) in the last frame.
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    pub fn texture_id(&self) -> Option<TextureId> {
        self.texture_id
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn ensure_resources(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("Schematic target size must be non-zero".to_string());
        }
        let device = &render_state.device;
        if self.gpu.is_none() {
            self.gpu = Some(create_gpu(device));
        }
        let supersample = self.effective_supersample(device, width, height);
        let stale = match &self.targets {
            Some(t) => self.width != width || self.height != height || t.supersample != supersample,
            None => true,
        };
        if stale {
            self.width = width;
            self.height = height;
            self.rebuild_targets(render_state, supersample);
        }
        Ok(())
    }

    fn effective_supersample(&self, device: &wgpu::Device, width: u32, height: u32) -> u32 {
        let max_dim = device.limits().max_texture_dimension_2d;
        let mut ss = self.supersample.max(1);
        while ss > 1
            && (width * ss > max_dim
                || height * ss > max_dim
                || (width as u64 * ss as u64) * (height as u64 * ss as u64) > MAX_INTERNAL_PIXELS)
        {
            ss -= 1;
        }
        ss
    }

    fn rebuild_targets(&mut self, render_state: &egui_wgpu::RenderState, supersample: u32) {
        let device = &render_state.device;
        let gpu = self.gpu.as_ref().expect("gpu resources");
        let make = |label: &str, w: u32, h: u32, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let (iw, ih) = (self.width * supersample, self.height * supersample);
        let output = make(
            "schematic-output",
            self.width,
            self.height,
            OUTPUT_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let scene = make(
            "schematic-scene",
            iw,
            ih,
            SCENE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth = make(
            "schematic-depth",
            iw,
            ih,
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let scene_view = scene.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("schematic-composite-bind-group"),
            layout: &gpu.composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu.composite_buffer.as_entire_binding(),
                },
            ],
        });

        {
            let mut renderer = render_state.renderer.write();
            match self.texture_id {
                Some(id) => renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    &output_view,
                    wgpu::FilterMode::Linear,
                    id,
                ),
                None => {
                    self.texture_id = Some(renderer.register_native_texture(
                        device,
                        &output_view,
                        wgpu::FilterMode::Linear,
                    ))
                }
            }
        }

        self.targets = Some(Targets {
            output,
            output_view,
            scene_view,
            depth_view,
            composite_bind_group,
            supersample,
        });
    }

    pub fn free_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        if let Some(id) = self.texture_id.take() {
            render_state.renderer.write().free_texture(&id);
        }
    }

    pub fn add_additional_render(&mut self, render: Box<dyn AdditionalRender>) {
        self.overlays.push(render);
    }

    /// Rebuild the instance list if anything it depends on changed.
    fn update_instances(&mut self, frame: &RenderFrameState<'_>) {
        let images: Vec<Vec3> = match frame.periodic_images {
            Some(images) => images.translations().collect(),
            None => vec![Vec3::new_zero()],
        };
        let mut image_hash = 0xcbf2_9ce4_8422_2325_u64;
        for t in &images {
            for v in [t.x, t.y, t.z] {
                image_hash = (image_hash ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
        let key = CacheKey {
            geometry_revision: frame.geometry_revision,
            molecule: frame.molecule.map_or(0, |m| m as *const _ as usize),
            atom_count: frame.molecule.map_or(0, |m| m.atoms.len()),
            style_seq: self.style_seq,
            image_count: images.len(),
            image_hash,
            has_atom_colors: frame.atom_colors.is_some(),
            has_atom_styles: frame.atom_styles.is_some(),
        };
        if self.cache_key == Some(key) {
            return;
        }
        let skeleton_stale = match self.cache_key {
            Some(old) => {
                old.geometry_revision != key.geometry_revision
                    || old.molecule != key.molecule
                    || old.atom_count != key.atom_count
                    || old.style_seq != key.style_seq
            }
            None => true,
        };
        self.cache_key = Some(key);

        // The translucent order belongs to the old instances.
        self.translucent_order_key = None;
        let Some(mol) = frame.molecule else {
            self.skeleton = Skeleton::default();
            self.instances.clear();
            self.slab_instances.clear();
            self.translucent.clear();
            self.translucent_slabs.clear();
            return;
        };
        if skeleton_stale {
            self.skeleton = Skeleton::extract(mol, &self.style.skeleton);
        }
        build_instances(
            &mut Instances {
                capsules: &mut self.instances,
                slabs: &mut self.slab_instances,
                translucent: &mut self.translucent,
                translucent_slabs: &mut self.translucent_slabs,
            },
            &self.skeleton,
            &self.style,
            frame,
            &images,
        );
    }

    fn update_overlays(&mut self, frame: &RenderFrameState<'_>) {
        self.overlay_instances.clear();
        if self.overlays.is_empty() {
            return;
        }
        // Ask for impostor spheres where the overlay lets us choose.
        let overlay_frame = RenderFrameState {
            render_style: RenderStyle::Circles,
            ..*frame
        };
        let translations: Vec<Vec3> = match frame.periodic_images {
            Some(images) => images.translations().collect(),
            None => vec![Vec3::new_zero()],
        };
        for overlay in &self.overlays {
            self.overlay_scene.clear();
            overlay.update_scene(&mut self.overlay_scene, &overlay_frame);
            let scene = &self.overlay_scene;
            let mut push = |a: Vec3, b: Vec3, radius: f32, color: [f32; 4]| {
                if color[3] <= 0.0 || radius <= 0.0 {
                    return;
                }
                let lin = srgb3_to_linear([color[0], color[1], color[2]]);
                for t in &translations {
                    let (a, b) = (a + *t, b + *t);
                    self.overlay_instances.push(CapsuleInstance {
                        a_radius: [a.x, a.y, a.z, radius],
                        b_pad: [b.x, b.y, b.z, 0.0],
                        color: [lin[0], lin[1], lin[2], color[3]],
                    });
                }
            };
            for s in &scene.sphere_impostors {
                let c = Vec3::new(s.center[0], s.center[1], s.center[2]);
                push(c, c, s.radius, s.color);
            }
            // Rods from `add_cylinder` (selection, atom pairs, cell edges,
            // axes): drawn as capsules like every other stroke here.
            for c in &scene.cylinder_impostors {
                let a = Vec3::new(c.start[0], c.start[1], c.start[2]);
                let b = Vec3::new(c.end[0], c.end[1], c.end[2]);
                push(a, b, c.radius, c.color);
            }
            for e in &scene.entities {
                let color = [e.color.0, e.color.1, e.color.2, e.color.3 * e.opacity];
                match e.scale_partial {
                    // Unit cylinders along +Y, scaled (radius, length, radius).
                    Some(scale) => {
                        let axis =
                            e.orientation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)) * (scale.y * 0.5);
                        push(
                            e.position - axis,
                            e.position + axis,
                            scale.x.max(scale.z),
                            color,
                        );
                    }
                    None => push(e.position, e.position, e.scale, color),
                }
            }
        }
    }

    pub fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        if self.targets.is_none() {
            return Err("SchematicRenderer: call ensure_resources first".to_string());
        }
        self.update_instances(frame);
        self.update_overlays(frame);

        let device = &render_state.device;
        let queue = &render_state.queue;
        self.instance_buffer
            .upload(device, queue, &self.instances, "schematic-instances");
        self.slab_buffer.upload(
            device,
            queue,
            &self.slab_instances,
            "schematic-slab-instances",
        );
        self.overlay_buffer.upload(
            device,
            queue,
            &self.overlay_instances,
            "schematic-overlay-instances",
        );
        let has_translucent = !(self.translucent.is_empty() && self.translucent_slabs.is_empty());
        let order_key = (frame.geometry_revision, frame.view_proj.map(f32::to_bits));
        if has_translucent && self.translucent_order_key != Some(order_key) {
            let eye = crate::offscreen_renderer::eye_from_view_proj(&frame.view_proj)
                .or(frame.camera_position)
                .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
            self.translucent_order.sort(
                &self.translucent,
                &self.translucent_slabs,
                eye,
                frame.camera_forward.to_normalized(),
            );
            self.translucent_buffer.upload(
                device,
                queue,
                &self.translucent_order.capsules,
                "schematic-translucent-instances",
            );
            self.translucent_slab_buffer.upload(
                device,
                queue,
                &self.translucent_order.slabs,
                "schematic-translucent-slab-instances",
            );
            self.translucent_order_key = Some(order_key);
        }

        let gpu = self.gpu.as_ref().expect("gpu resources");
        let targets = self.targets.as_ref().expect("targets");
        let ss = targets.supersample;
        let (iw, ih) = (self.width * ss, self.height * ss);

        // --- Uniforms -------------------------------------------------------
        let view_proj = frame.view_proj;
        let inv_view_proj = invert4(&view_proj).unwrap_or(IDENTITY);
        // World size of one internal pixel per unit of clip w: the y row of
        // the projection maps world distance to NDC, NDC 2 spans `ih` pixels.
        let row_y = Vec3::new(view_proj[1], view_proj[5], view_proj[9]).magnitude();
        let px_per_w = if row_y > 0.0 {
            2.0 / (ih as f32 * row_y)
        } else {
            0.0
        };
        // Light from the viewer's upper left.
        let light = (frame.camera_forward * -1.0 + frame.camera_up * 0.75
            - frame.camera_right * 0.45)
            .to_normalized();
        let (outline_px, outline_color) = match self.outline {
            Some(o) if o.width_px.is_finite() && o.width_px > 0.0 => {
                (o.width_px * ss as f32, srgb3_to_linear(o.color))
            }
            _ => (0.0, [0.0; 3]),
        };
        let uniforms = Uniforms {
            view_proj,
            inv_view_proj,
            light: [
                light.x,
                light.y,
                light.z,
                self.style.shading.clamp(0.0, 1.0),
            ],
            params: [
                px_per_w,
                self.style.halo_px.max(0.0) * ss as f32,
                outline_px,
                1.6,
            ],
            outline_color: [outline_color[0], outline_color[1], outline_color[2], 1.0],
            viewport: [iw as f32, ih as f32, 0.0, 0.0],
        };
        queue.write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let background = self.background(frame.clear_color);
        let composite = CompositeUniforms {
            background,
            params: [
                ss as f32,
                frame.molecule_opacity.clamp(0.0, 1.0),
                if self.straight_output { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        queue.write_buffer(&gpu.composite_buffer, 0, bytemuck::bytes_of(&composite));

        // --- Passes ---------------------------------------------------------
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("schematic-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("schematic-scene-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.scene_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &gpu.uniform_bind_group, &[]);
            if let (Some(buffer), count) =
                (&self.instance_buffer.buffer, self.instance_buffer.count)
            {
                if count > 0 {
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    if self.style.halo_px > 0.0 {
                        pass.set_pipeline(&gpu.halo);
                        pass.draw(0..36, 0..count);
                    }
                    pass.set_pipeline(&gpu.body);
                    pass.draw(0..36, 0..count);
                }
            }
            if let (Some(buffer), count) = (&self.slab_buffer.buffer, self.slab_buffer.count) {
                if count > 0 {
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    pass.set_pipeline(&gpu.slab);
                    pass.draw(0..36, 0..count);
                }
            }
            // Translucent parts (per-atom styles): after everything opaque,
            // back to front, blended and writing no depth.
            if has_translucent {
                for run in &self.translucent_order.runs {
                    let (pipeline, buffer) = match run.kind {
                        TranslucentKind::Slab => {
                            (&gpu.slab_translucent, &self.translucent_slab_buffer.buffer)
                        }
                        TranslucentKind::Capsule => (&gpu.overlay, &self.translucent_buffer.buffer),
                    };
                    if let Some(buffer) = buffer {
                        pass.set_pipeline(pipeline);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..36, run.start..run.end);
                    }
                }
            }
            if let (Some(buffer), count) = (&self.overlay_buffer.buffer, self.overlay_buffer.count)
            {
                if count > 0 {
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    pass.set_pipeline(&gpu.overlay);
                    pass.draw(0..36, 0..count);
                }
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("schematic-composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.output_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&gpu.composite);
            pass.set_bind_group(0, &targets.composite_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    /// Render `frame` to a `width`×`height` image for export.
    ///
    /// Exports are always transparent: whatever `frame.clear_color` says,
    /// nothing is painted behind the molecule, and the gaps the halo pass
    /// cuts between strokes are real alpha-0 holes, not background-coloured
    /// paint. Edges are box-filtered from the supersampled target in
    /// premultiplied linear light and come back as **straight** alpha (no
    /// 8-bit un-premultiply, so no fringes), top-down RGBA8, ready for a PNG
    /// encoder. The on-screen texture keeps the palette background.
    ///
    /// The output target is resized for the export and put back to its
    /// previous size afterwards; the next interactive frame redraws it.
    pub fn export_image(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
        width: u32,
        height: u32,
    ) -> Result<ExportedImage, String> {
        let previous = self.size();
        let transparent = RenderFrameState {
            clear_color: [0.0; 4],
            ..*frame
        };
        self.ensure_resources(render_state, width, height)?;
        self.straight_output = true;
        let result = self
            .render_frame_with_state(render_state, &transparent)
            .and_then(|()| self.read_rgba(render_state));
        self.straight_output = false;
        if previous.0 > 0 && previous.1 > 0 && previous != (width, height) {
            let _ = self.ensure_resources(render_state, previous.0, previous.1);
        }
        let rgba = result?;
        Ok(ExportedImage {
            width,
            height,
            rgba,
        })
    }

    /// The background as linear premultiplied RGBA.
    fn background(&self, clear: [f32; 4]) -> [f32; 4] {
        let alpha = clear[3].clamp(0.0, 1.0);
        let rgb = match self.style.palette.background {
            Some(bg) if alpha > 0.0 => bg,
            _ => [clear[0], clear[1], clear[2]],
        };
        let lin = srgb3_to_linear(rgb);
        [lin[0] * alpha, lin[1] * alpha, lin[2] * alpha, alpha]
    }

    /// Copy the output target back (blocking): tightly packed top-down RGBA8,
    /// gamma-encoded, premultiplied alpha.
    pub fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
        let targets = self
            .targets
            .as_ref()
            .ok_or_else(|| "No schematic target to read; render a frame first".to_string())?;
        let (width, height) = (self.width, self.height);
        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let device = &render_state.device;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("schematic-readback"),
            size: padded as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("schematic-readback-encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.output,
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
}

/// The instance lists [`build_instances`] fills.
struct Instances<'a> {
    capsules: &'a mut Vec<CapsuleInstance>,
    slabs: &'a mut Vec<SlabInstance>,
    /// Translucent parts (per-atom styles only), in build order.
    translucent: &'a mut Vec<CapsuleInstance>,
    translucent_slabs: &'a mut Vec<SlabInstance>,
}

/// How much thicker than its stroke a [`AtomMode::Spheres`] part's beads are.
const BEAD_SCALE: f32 = 1.5;
/// How much thinner than its stroke a [`AtomMode::Wireframe`] part is drawn.
const WIRE_SCALE: f32 = 0.35;

/// The mode and opacity a part standing for `atoms` is drawn with: the mode
/// most of its atoms have (ties to the first in [`AtomMode::ALL`]) and their
/// mean opacity. `None` when every atom is at opacity 0.
fn part_style(styles: &[AtomStyle], atoms: &[u32], fallback: AtomMode) -> Option<(AtomMode, f32)> {
    let mut votes = [0usize; 3];
    let mut opacity = 0.0f32;
    for &i in atoms {
        let style = atom_style_at(styles, i as usize, fallback);
        let slot = AtomMode::ALL
            .iter()
            .position(|m| *m == style.mode)
            .unwrap_or(0);
        votes[slot] += 1;
        opacity += style.clamped_opacity();
    }
    if atoms.is_empty() {
        return Some((fallback, 1.0));
    }
    if opacity <= 0.0 {
        return None;
    }
    let best = (0..3).fold(0, |best, i| if votes[i] > votes[best] { i } else { best });
    Some((AtomMode::ALL[best], opacity / atoms.len() as f32))
}

/// Fill the instance lists with one instance per visible primitive per
/// periodic image (with per-atom styles: as many as the part's mode draws).
fn build_instances(
    lists: &mut Instances<'_>,
    skeleton: &Skeleton,
    style: &SchematicStyle,
    frame: &RenderFrameState<'_>,
    images: &[Vec3],
) {
    lists.capsules.clear();
    lists.slabs.clear();
    lists.translucent.clear();
    lists.translucent_slabs.clear();
    let out = &mut *lists.capsules;
    out.reserve(skeleton.primitives.len() * images.len());
    let atom_colors = match style.unit_coloring {
        UnitColoring::AtomColors => frame.atom_colors,
        _ => None,
    };
    let unit_families: Vec<HueFamily> = match style.unit_coloring {
        UnitColoring::Components => UNIT_BASES
            .iter()
            .map(|b| style.palette.unit_family(*b))
            .collect(),
        _ => Vec::new(),
    };

    // A stroke drawn as several pieces (a bent ring stroke, a ring loop)
    // must not be cut by its own halos where it turns away from the viewer:
    // each piece's halo is pushed back at least by the stroke's extent,
    // capped so a large ring system still separates from what lies behind.
    let mut stroke_box: std::collections::HashMap<u32, (Vec3, Vec3, u32)> =
        std::collections::HashMap::new();
    for prim in skeleton.primitives.iter().filter(|p| p.is_capsule()) {
        let (a, b) = prim.endpoints();
        let entry = stroke_box.entry(prim.stroke).or_insert((a, a, 0));
        for q in [a, b] {
            entry.0 = Vec3::new(entry.0.x.min(q.x), entry.0.y.min(q.y), entry.0.z.min(q.z));
            entry.1 = Vec3::new(entry.1.x.max(q.x), entry.1.y.max(q.y), entry.1.z.max(q.z));
        }
        entry.2 += 1;
    }
    let halo_back = |prim: &Primitive| -> f32 {
        match stroke_box.get(&prim.stroke) {
            Some(&(lo, hi, pieces)) if pieces > 1 => {
                ((hi - lo).magnitude() + 2.0 * prim.radius).min(MAX_STROKE_HALO_BACK)
            }
            _ => 0.0,
        }
    };

    for prim in &skeleton.primitives {
        let atoms = skeleton.atoms_of(prim);
        if frame.visible.is_some() && !atoms.iter().all(|&i| frame.is_atom_visible(i as usize)) {
            continue;
        }
        let family = if let Some(colors) = atom_colors {
            let mut sum = [0.0f32; 3];
            let mut n = 0.0f32;
            for &i in atoms {
                if let Some(c) = colors.get(i as usize) {
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                    n += 1.0;
                }
            }
            if n > 0.0 {
                style
                    .palette
                    .unit_family([sum[0] / n, sum[1] / n, sum[2] / n])
            } else {
                style.palette.family
            }
        } else if !unit_families.is_empty() {
            if prim.unit == 0 {
                style.palette.family
            } else {
                unit_families[prim.unit as usize % unit_families.len()]
            }
        } else {
            style.palette.family
        };
        let srgb = style.color_of(prim.class, &family, prim.tip_fraction);
        let lin = srgb3_to_linear(srgb);
        // Per-atom styles: the part's mode and opacity (the schematic's own
        // render style has no modes, so atoms past the list are ball & stick).
        let (mode, opacity) = match frame.atom_styles {
            Some(styles) => match part_style(styles, atoms, AtomMode::BallStick) {
                Some(part) => part,
                None => continue,
            },
            None => (AtomMode::BallStick, 1.0),
        };
        let translucent = opacity < 1.0;
        let color = [lin[0], lin[1], lin[2], opacity];
        let radius = match mode {
            AtomMode::Wireframe => prim.radius * WIRE_SCALE,
            _ => prim.radius,
        };
        let out: &mut Vec<CapsuleInstance> = if translucent {
            &mut *lists.translucent
        } else {
            &mut *out
        };
        let (a, b) = match prim.shape {
            Shape::Capsule { .. } if mode == AtomMode::Spheres => {
                // Beads on the part's atoms.
                let Some(mol) = frame.molecule else { continue };
                for &i in atoms {
                    let Some(atom) = mol.atoms.get(i as usize) else {
                        continue;
                    };
                    for t in images {
                        let p = atom.position + *t;
                        out.push(CapsuleInstance {
                            a_radius: [p.x, p.y, p.z, prim.radius * BEAD_SCALE],
                            b_pad: [p.x, p.y, p.z, 0.0],
                            color,
                        });
                    }
                }
                continue;
            }
            Shape::Capsule { a, b } => (a, b),
            Shape::Blob { center } => (center, center),
            // A wireframe ring is its rim: the edge capsules alone.
            Shape::Slab { .. } if mode == AtomMode::Wireframe => continue,
            Shape::Slab { a, b, c } => {
                let slabs: &mut Vec<SlabInstance> = if translucent {
                    &mut *lists.translucent_slabs
                } else {
                    &mut *lists.slabs
                };
                for t in images {
                    let (a, b, c) = (a + *t, b + *t, c + *t);
                    slabs.push(SlabInstance {
                        p0_radius: [a.x, a.y, a.z, prim.radius],
                        p1: [b.x, b.y, b.z, 0.0],
                        p2: [c.x, c.y, c.z, 0.0],
                        color,
                    });
                }
                continue;
            }
        };
        let back = halo_back(prim);
        for t in images {
            let (a, b) = (a + *t, b + *t);
            out.push(CapsuleInstance {
                a_radius: [a.x, a.y, a.z, radius],
                b_pad: [b.x, b.y, b.z, back],
                color,
            });
        }
    }
}

/// Which pipeline a translucent part is drawn with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TranslucentKind {
    Slab,
    Capsule,
}

/// Most draw calls the translucent parts may take (see
/// [`order_back_to_front`]).
const MAX_TRANSLUCENT_RUNS: usize = 512;

/// The translucent parts laid out back to front for one view.
#[derive(Default)]
struct TranslucentOrder {
    items: Vec<DepthItem<TranslucentKind>>,
    runs: Vec<DepthRun<TranslucentKind>>,
    capsules: Vec<CapsuleInstance>,
    slabs: Vec<SlabInstance>,
}

impl TranslucentOrder {
    fn sort(
        &mut self,
        capsules: &[CapsuleInstance],
        slabs: &[SlabInstance],
        eye: Vec3,
        forward: Vec3,
    ) {
        let depth = |p: Vec3| (p - eye).dot(forward);
        let v = |p: [f32; 4]| Vec3::new(p[0], p[1], p[2]);
        self.items.clear();
        self.items
            .extend(capsules.iter().enumerate().map(|(i, c)| DepthItem {
                kind: TranslucentKind::Capsule,
                index: i as u32,
                depth: depth((v(c.a_radius) + v(c.b_pad)) * 0.5),
            }));
        self.items
            .extend(slabs.iter().enumerate().map(|(i, s)| DepthItem {
                kind: TranslucentKind::Slab,
                index: i as u32,
                depth: depth((v(s.p0_radius) + v(s.p1) + v(s.p2)) * (1.0 / 3.0)),
            }));
        self.runs = order_back_to_front(&mut self.items, MAX_TRANSLUCENT_RUNS, |k| k as usize);
        self.capsules.clear();
        self.slabs.clear();
        for item in &self.items {
            match item.kind {
                TranslucentKind::Capsule => self.capsules.push(capsules[item.index as usize]),
                TranslucentKind::Slab => self.slabs.push(slabs[item.index as usize]),
            }
        }
    }
}

/// Upper bound (nm) on how far a multi-piece stroke pushes its halos back.
const MAX_STROKE_HALO_BACK: f32 = 0.45;

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Inverse of a column-major 4×4 matrix, computed in f64 (Gauss–Jordan with
/// partial pivoting); `None` if singular.
fn invert4(m: &[f32; 16]) -> Option<[f32; 16]> {
    // Work on rows: a[r][c] = m[c * 4 + r].
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[c * 4 + r] as f64;
        }
        a[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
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
                    for (x, p) in a[r].iter_mut().zip(pivot_row) {
                        *x -= f * p;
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

/// WGSL of the capsule impostor pipelines.
pub const CAPSULE_SHADER: &str = include_str!("capsule.wgsl");
/// WGSL of the resolve / composite pass.
pub const COMPOSITE_SHADER: &str = include_str!("composite.wgsl");

/// Which faces of the impostor boxes to skip. The box is convex, so its back
/// faces alone cover its silhouette — and keep working with the camera inside
/// the box.
const CULL: wgpu::Face = wgpu::Face::Front;

fn create_gpu(device: &wgpu::Device) -> Gpu {
    let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("schematic-uniform-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("schematic-uniforms"),
        contents: bytemuck::bytes_of(&Uniforms {
            view_proj: IDENTITY,
            inv_view_proj: IDENTITY,
            light: [0.0, 0.0, -1.0, 0.0],
            params: [0.0; 4],
            outline_color: [0.0; 4],
            viewport: [1.0, 1.0, 0.0, 0.0],
        }),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("schematic-uniform-bind-group"),
        layout: &uniform_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buffer.as_entire_binding(),
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("schematic-layout"),
        bind_group_layouts: &[Some(&uniform_layout)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("schematic-capsule-shader"),
        source: wgpu::ShaderSource::Wgsl(CAPSULE_SHADER.into()),
    });

    let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4];
    let capsule_pipeline =
        |label: &str, vs: &str, fs: &str, blend: Option<wgpu::BlendState>, depth_write: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<CapsuleInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &attributes,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SCENE_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(CULL),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
    let body = capsule_pipeline("schematic-body", "vs_body", "fs_body", None, true);
    let slab_attributes =
        wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4];
    let slab_pipeline = |label: &str, blend: Option<wgpu::BlendState>, depth_write: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_slab"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SlabInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &slab_attributes,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_slab"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_FORMAT,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(CULL),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(depth_write),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let slab = slab_pipeline("schematic-slab", None, true);
    let slab_translucent = slab_pipeline(
        "schematic-slab-translucent",
        Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        false,
    );
    let halo = capsule_pipeline("schematic-halo", "vs_halo", "fs_halo", None, true);
    let overlay = capsule_pipeline(
        "schematic-overlay",
        "vs_body",
        "fs_body",
        Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        false,
    );

    let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("schematic-composite-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let composite_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("schematic-composite-uniforms"),
        contents: bytemuck::bytes_of(&CompositeUniforms {
            background: [0.0; 4],
            params: [1.0, 1.0, 0.0, 0.0],
        }),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let composite_pipeline_layout =
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("schematic-composite-pipeline-layout"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
    let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("schematic-composite-shader"),
        source: wgpu::ShaderSource::Wgsl(COMPOSITE_SHADER.into()),
    });
    let composite = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("schematic-composite"),
        layout: Some(&composite_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &composite_shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &composite_shader,
            entry_point: Some("fs_composite"),
            targets: &[Some(wgpu::ColorTargetState {
                format: OUTPUT_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    Gpu {
        body,
        slab,
        slab_translucent,
        halo,
        overlay,
        composite,
        uniform_buffer,
        uniform_bind_group,
        composite_layout,
        composite_buffer,
    }
}

impl MoleculeRenderer for SchematicRenderer {
    fn ensure_resources(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        SchematicRenderer::ensure_resources(self, render_state, width, height)
    }

    fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        SchematicRenderer::render_frame_with_state(self, render_state, frame)
    }

    fn texture_id(&self) -> Option<TextureId> {
        self.texture_id
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
        SchematicRenderer::read_rgba(self, render_state)
    }

    fn free_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        SchematicRenderer::free_egui_texture(self, render_state)
    }

    /// Stored and reported back; the schematic draws the same in every style.
    fn render_style(&self) -> RenderStyle {
        self.render_style
    }

    fn set_render_style(&mut self, render_style: RenderStyle) {
        self.render_style = render_style;
    }

    fn add_additional_render(&mut self, render: Box<dyn AdditionalRender>) {
        SchematicRenderer::add_additional_render(self, render)
    }

    /// The schematic supports an outline: a line of constant pixel width
    /// inside every capsule's silhouette (the "editorial" look).
    fn outline(&self) -> Option<Outline> {
        self.outline
    }

    fn set_outline(&mut self, outline: Option<Outline>) {
        self.outline = outline;
    }

    fn overlay_bounding_sphere(&self) -> Option<(Vec3, f32)> {
        crate::renderer::sphere_around(self.overlay_instances.iter().flat_map(|c| {
            let a = Vec3::new(c.a_radius[0], c.a_radius[1], c.a_radius[2]);
            let b = Vec3::new(c.b_pad[0], c.b_pad[1], c.b_pad[2]);
            [(a, c.a_radius[3]), (b, c.a_radius[3])]
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_round_trips() {
        let m: [f32; 16] = [
            1.2, 0.0, 0.0, 0.0, 0.0, 2.4, 0.0, 0.0, 0.0, 0.0, 1.001, 1.0, 0.0, 0.0, -0.1001, 0.0,
        ];
        let inv = invert4(&m).unwrap();
        // m * inv == I
        for r in 0..4 {
            for c in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += m[k * 4 + r] * inv[c * 4 + k];
                }
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-4, "({r},{c}) = {s}");
            }
        }
        assert!(invert4(&[0.0; 16]).is_none());
    }

    fn validate(name: &str, src: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} failed to parse:\n{}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));
        module
    }

    fn entry_points(module: &naga::Module, stage: naga::ShaderStage) -> Vec<&str> {
        module
            .entry_points
            .iter()
            .filter(|ep| ep.stage == stage)
            .map(|ep| ep.name.as_str())
            .collect()
    }

    fn struct_size(module: &naga::Module, name: &str) -> u32 {
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no struct {name}"));
        layouter[handle].size
    }

    #[test]
    fn schematic_shaders_validate_and_name_the_pipeline_entry_points() {
        let capsule = validate("capsule.wgsl", CAPSULE_SHADER);
        let vs = entry_points(&capsule, naga::ShaderStage::Vertex);
        let fs = entry_points(&capsule, naga::ShaderStage::Fragment);
        for name in ["vs_body", "vs_halo", "vs_slab"] {
            assert!(vs.contains(&name), "{vs:?}");
        }
        for name in ["fs_body", "fs_halo", "fs_slab"] {
            assert!(fs.contains(&name), "{fs:?}");
        }
        let composite = validate("composite.wgsl", COMPOSITE_SHADER);
        assert_eq!(
            entry_points(&composite, naga::ShaderStage::Vertex),
            ["vs_fullscreen"]
        );
        assert_eq!(
            entry_points(&composite, naga::ShaderStage::Fragment),
            ["fs_composite"]
        );
    }

    #[test]
    fn wgsl_uniform_layouts_match_rust() {
        let capsule = validate("capsule.wgsl", CAPSULE_SHADER);
        assert_eq!(
            struct_size(&capsule, "Uniforms") as usize,
            std::mem::size_of::<Uniforms>()
        );
        let composite = validate("composite.wgsl", COMPOSITE_SHADER);
        assert_eq!(
            struct_size(&composite, "Composite") as usize,
            std::mem::size_of::<CompositeUniforms>()
        );
        assert_eq!(std::mem::size_of::<CapsuleInstance>(), 48);
        assert_eq!(std::mem::size_of::<SlabInstance>(), 64);
    }
}
