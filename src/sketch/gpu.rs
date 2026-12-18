//! GPU resources of the sketch renderer: its own pipelines, buffers and
//! render targets. Nothing here is shared with [`crate::OffscreenRenderer`].

use super::scene::GpuPrim;
use bytemuck::Zeroable;
use egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

const COMMON: &str = include_str!("shaders/common.wgsl");
const GBUFFER: &str = include_str!("shaders/gbuffer.wgsl");
const COMPOSITE: &str = include_str!("shaders/composite.wgsl");
const OVERLAY: &str = include_str!("shaders/overlay.wgsl");

pub(crate) fn gbuffer_source() -> String {
    format!("{COMMON}\n{GBUFFER}")
}

pub(crate) fn composite_source() -> String {
    format!("{COMMON}\n{COMPOSITE}")
}

pub(crate) fn overlay_source() -> String {
    format!("{COMMON}\n{OVERLAY}")
}

pub(crate) const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub(crate) const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The per-frame uniform (see `Frame` in `common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FrameUniform {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub eye: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub fwd: [f32; 4],
    pub light: [f32; 4],
    pub viewport: [f32; 4],
    pub scale: [f32; 4],
    pub params: [f32; 4],
    pub paper: [f32; 4],
    pub bg: [f32; 4],
    pub outline_color: [f32; 4],
    pub counts: [u32; 4],
}

/// One overlay mesh vertex: position, normal, straight RGBA.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct OverlayVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

pub(crate) struct Targets {
    pub width: u32,
    pub height: u32,
    pub id_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub color: wgpu::Texture,
    pub color_view: wgpu::TextureView,
}

impl Targets {
    pub(crate) fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let make = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let id = make(
            "sketch-id",
            ID_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth = make(
            "sketch-depth",
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let color = make(
            "sketch-color",
            COLOR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        Self {
            width,
            height,
            id_view: id.create_view(&Default::default()),
            depth_view: depth.create_view(&Default::default()),
            color_view: color.create_view(&Default::default()),
            color,
        }
    }
}

/// A storage/vertex buffer that grows to fit and is otherwise reused.
pub(crate) struct GrowBuffer {
    pub buffer: wgpu::Buffer,
    capacity: u64,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl GrowBuffer {
    fn new(device: &wgpu::Device, label: &'static str, usage: wgpu::BufferUsages) -> Self {
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 256,
                usage,
                mapped_at_creation: false,
            }),
            capacity: 256,
            usage,
            label,
        }
    }

    /// Upload `bytes`; returns whether the buffer was reallocated (bind
    /// groups referring to it must then be rebuilt).
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> bool {
        let needed = (bytes.len() as u64).max(16);
        let mut grew = false;
        if needed > self.capacity {
            let capacity = needed.next_power_of_two();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: capacity,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.capacity = capacity;
            grew = true;
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        grew
    }
}

pub(crate) struct Gpu {
    pub frame_buffer: wgpu::Buffer,
    pub prims: GrowBuffer,
    pub neighbours: GrowBuffer,
    pub overlay_spheres: GrowBuffer,
    pub overlay_mesh: GrowBuffer,
    pub gbuffer_layout: wgpu::BindGroupLayout,
    pub composite_layout: wgpu::BindGroupLayout,
    pub overlay_layout: wgpu::BindGroupLayout,
    pub sphere_pipeline: wgpu::RenderPipeline,
    pub cylinder_pipeline: wgpu::RenderPipeline,
    pub composite_pipeline: wgpu::RenderPipeline,
    pub composite_layer_pipeline: wgpu::RenderPipeline,
    pub overlay_sphere_pipeline: wgpu::RenderPipeline,
    pub overlay_mesh_pipeline: wgpu::RenderPipeline,
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Gpu {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let frame_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sketch-frame"),
            contents: bytemuck::bytes_of(&FrameUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let gbuffer_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sketch-gbuffer-layout"),
            entries: &[uniform_entry(0), storage_entry(1)],
        });
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sketch-composite-layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1),
                storage_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let overlay_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sketch-overlay-layout"),
            entries: &[uniform_entry(0)],
        });

        let gbuffer_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sketch-gbuffer"),
            source: wgpu::ShaderSource::Wgsl(gbuffer_source().into()),
        });
        let composite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sketch-composite"),
            source: wgpu::ShaderSource::Wgsl(composite_source().into()),
        });
        let overlay_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sketch-overlay"),
            source: wgpu::ShaderSource::Wgsl(overlay_source().into()),
        });

        let layout = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let gbuffer_pl = layout("sketch-gbuffer-pl", &gbuffer_layout);
        let composite_pl = layout("sketch-composite-pl", &composite_layout);
        let overlay_pl = layout("sketch-overlay-pl", &overlay_layout);

        let gbuffer_pipeline = |label: &str, vs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&gbuffer_pl),
                vertex: wgpu::VertexState {
                    module: &gbuffer_module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &gbuffer_module,
                    entry_point: Some("fs_prim"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: ID_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let sphere_pipeline = gbuffer_pipeline("sketch-spheres", "vs_sphere");
        let cylinder_pipeline = gbuffer_pipeline("sketch-cylinders", "vs_cylinder");

        let composite = |label: &str, entry: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&composite_pl),
                vertex: wgpu::VertexState {
                    module: &composite_module,
                    entry_point: Some("vs_full"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &composite_module,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let composite_pipeline = composite("sketch-composite", "fs_composite", None);
        // The translucent layer of a frame with per-atom styles, laid over
        // the opaque drawing.
        let composite_layer_pipeline = composite(
            "sketch-composite-layer",
            "fs_composite_layer",
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );

        let overlay_depth = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        });
        let overlay_target = [Some(wgpu::ColorTargetState {
            format: COLOR_FORMAT,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let overlay_sphere_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sketch-overlay-spheres"),
                layout: Some(&overlay_pl),
                vertex: wgpu::VertexState {
                    module: &overlay_module,
                    entry_point: Some("vs_ov_sphere"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 32,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &overlay_module,
                    entry_point: Some("fs_ov_sphere"),
                    targets: &overlay_target,
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: overlay_depth.clone(),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let overlay_mesh_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sketch-overlay-mesh"),
                layout: Some(&overlay_pl),
                vertex: wgpu::VertexState {
                    module: &overlay_module,
                    entry_point: Some("vs_ov_mesh"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<OverlayVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3, 1 => Float32x3, 2 => Float32x4
                        ],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &overlay_module,
                    entry_point: Some("fs_ov_mesh"),
                    targets: &overlay_target,
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: overlay_depth,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });

        Self {
            frame_buffer,
            prims: GrowBuffer::new(device, "sketch-prims", wgpu::BufferUsages::STORAGE),
            neighbours: GrowBuffer::new(device, "sketch-neighbours", wgpu::BufferUsages::STORAGE),
            overlay_spheres: GrowBuffer::new(
                device,
                "sketch-overlay-spheres",
                wgpu::BufferUsages::VERTEX,
            ),
            overlay_mesh: GrowBuffer::new(
                device,
                "sketch-overlay-mesh",
                wgpu::BufferUsages::VERTEX,
            ),
            gbuffer_layout,
            composite_layout,
            overlay_layout,
            sphere_pipeline,
            cylinder_pipeline,
            composite_pipeline,
            composite_layer_pipeline,
            overlay_sphere_pipeline,
            overlay_mesh_pipeline,
        }
    }

    pub(crate) fn upload_prims(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        prims: &[GpuPrim],
    ) {
        self.prims
            .upload(device, queue, bytemuck::cast_slice(prims));
    }
}
