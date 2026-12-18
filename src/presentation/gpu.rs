//! Pipelines and render targets of the presentation renderer. Entirely
//! separate from `offscreen_renderer`'s GPU state.

use egui_wgpu::wgpu;

pub(super) const SCENE_WGSL: &str = include_str!("shaders/scene.wgsl");
pub(super) const POST_WGSL: &str = include_str!("shaders/post.wgsl");

pub(super) const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(super) const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
pub(super) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub(super) const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
pub(super) const ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(super) const REVEAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
pub(super) const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Object id written for overlay spheres, so it never matches an atom.
pub(super) const OVERLAY_ID: u32 = 0xffff_ffff;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SphereInstance {
    pub center: [f32; 3],
    pub radius: f32,
    /// Straight sRGB RGBA8, red in the low byte.
    pub color: u32,
    pub id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BondInstance {
    pub a: [f32; 3],
    pub radius: f32,
    pub b: [f32; 3],
    pub color_a: u32,
    pub color_b: u32,
    pub id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Straight sRGB RGBA.
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Globals {
    pub view_proj: [f32; 16],
    pub eye: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_forward: [f32; 4],
    pub key: [f32; 4],
    pub fill: [f32; 4],
    pub ambient: [f32; 4],
    pub rim: [f32; 4],
    pub depth_range: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct PostUniform {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub eye: [f32; 4],
    pub cam_forward: [f32; 4],
    pub cam_up: [f32; 4],
    pub internal: [f32; 4],
    pub ao_size: [f32; 4],
    pub lin: [f32; 4],
    pub ao: [f32; 4],
    pub sil: [f32; 4],
    pub sil_color: [f32; 4],
    pub cue: [f32; 4],
    pub bg: [f32; 4],
    pub shadow: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ImageUniform {
    pub translation: [f32; 3],
    pub _pad: f32,
}

/// An opaque and a translucent variant of one geometry pipeline.
pub(super) struct PipelinePair {
    pub opaque: wgpu::RenderPipeline,
    pub translucent: wgpu::RenderPipeline,
}

impl PipelinePair {
    pub fn get(&self, translucent: bool) -> &wgpu::RenderPipeline {
        if translucent {
            &self.translucent
        } else {
            &self.opaque
        }
    }
}

pub(super) struct Gpu {
    pub spheres: PipelinePair,
    pub overlay_spheres: PipelinePair,
    pub bonds: PipelinePair,
    pub meshes: PipelinePair,
    pub sphere_oit: wgpu::RenderPipeline,
    pub bond_oit: wgpu::RenderPipeline,
    /// The molecule's spheres and bonds into the depth target only (colour
    /// and id targets attached but untouched): glass writes no depth, and its
    /// ink lines need its nearest surface.
    pub sphere_depth: wgpu::RenderPipeline,
    pub bond_depth: wgpu::RenderPipeline,
    pub ssao: wgpu::RenderPipeline,
    pub blur_h: wgpu::RenderPipeline,
    pub blur_v: wgpu::RenderPipeline,
    pub composite: wgpu::RenderPipeline,

    pub globals_buffer: wgpu::Buffer,
    pub globals_bind_group: wgpu::BindGroup,
    pub image_buffer: wgpu::Buffer,
    pub image_bind_group: wgpu::BindGroup,
    pub image_stride: u32,
    pub image_capacity: usize,

    pub post_layout: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
    /// 1x1 stand-ins bound where a pass reads nothing real.
    pub dummy_float: wgpu::TextureView,
}

fn sphere_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32, 2 => Uint32, 3 => Uint32
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SphereInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRS,
    }
}

fn bond_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Uint32, 4 => Uint32, 5 => Uint32
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<BondInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRS,
    }
}

fn mesh_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x3, 2 => Float32x4
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<MeshVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

struct GeometryDesc<'a> {
    label: &'a str,
    vs: &'a str,
    fs: &'a str,
    buffer: wgpu::VertexBufferLayout<'static>,
    cull: Option<wgpu::Face>,
}

const ADDITIVE: wgpu::BlendComponent = wgpu::BlendComponent {
    src_factor: wgpu::BlendFactor::One,
    dst_factor: wgpu::BlendFactor::One,
    operation: wgpu::BlendOperation::Add,
};

const REVEAL: wgpu::BlendComponent = wgpu::BlendComponent {
    src_factor: wgpu::BlendFactor::Zero,
    dst_factor: wgpu::BlendFactor::OneMinusSrc,
    operation: wgpu::BlendOperation::Add,
};

pub(super) fn create(device: &wgpu::Device) -> Gpu {
    let scene = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("presentation-scene"),
        source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()),
    });
    let post = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("presentation-post"),
        source: wgpu::ShaderSource::Wgsl(POST_WGSL.into()),
    });

    let uniform_entry =
        |binding: u32, dynamic: bool, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
    let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
    let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("presentation-globals-layout"),
        entries: &[uniform_entry(0, false, vf)],
    });
    let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("presentation-image-layout"),
        entries: &[uniform_entry(0, true, wgpu::ShaderStages::VERTEX)],
    });

    let texture_entry =
        |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
    let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("presentation-post-layout"),
        entries: &[
            uniform_entry(0, false, wgpu::ShaderStages::FRAGMENT),
            texture_entry(1, wgpu::TextureSampleType::Depth),
            texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
            texture_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
            texture_entry(4, wgpu::TextureSampleType::Uint),
            texture_entry(5, wgpu::TextureSampleType::Float { filterable: false }),
            texture_entry(6, wgpu::TextureSampleType::Float { filterable: false }),
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("presentation-scene-pipeline-layout"),
        bind_group_layouts: &[Some(&globals_layout), Some(&image_layout)],
        immediate_size: 0,
    });
    let post_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("presentation-post-pipeline-layout"),
        bind_group_layouts: &[Some(&post_layout)],
        immediate_size: 0,
    });

    let scene_pipeline = |label: &str,
                          vs: &str,
                          fs: &str,
                          buffer: wgpu::VertexBufferLayout<'static>,
                          cull: Option<wgpu::Face>,
                          targets: &[Option<wgpu::ColorTargetState>],
                          depth_write: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &scene,
                entry_point: Some(vs),
                buffers: &[Some(buffer)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene,
                entry_point: Some(fs),
                targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: cull,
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

    let geometry = |desc: &GeometryDesc<'_>, translucent: bool| {
        let targets = [
            Some(wgpu::ColorTargetState {
                format: COLOR_FORMAT,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: ID_FORMAT,
                blend: None,
                write_mask: if translucent {
                    wgpu::ColorWrites::empty()
                } else {
                    wgpu::ColorWrites::ALL
                },
            }),
        ];
        scene_pipeline(
            desc.label,
            desc.vs,
            desc.fs,
            desc.buffer.clone(),
            desc.cull,
            &targets,
            !translucent,
        )
    };
    let pair = |desc: GeometryDesc<'_>| PipelinePair {
        opaque: geometry(&desc, false),
        translucent: geometry(&desc, true),
    };

    let oit_targets = [
        Some(wgpu::ColorTargetState {
            format: ACCUM_FORMAT,
            blend: Some(wgpu::BlendState {
                color: ADDITIVE,
                alpha: ADDITIVE,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: REVEAL_FORMAT,
            blend: Some(wgpu::BlendState {
                color: REVEAL,
                alpha: REVEAL,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        }),
    ];

    let depth_only_targets = [
        Some(wgpu::ColorTargetState {
            format: COLOR_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::empty(),
        }),
        Some(wgpu::ColorTargetState {
            format: ID_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::empty(),
        }),
    ];

    let fullscreen = |label: &str, fs: &str, format: wgpu::TextureFormat| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&post_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &post,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post,
                entry_point: Some(fs),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };

    let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("presentation-globals"),
        size: std::mem::size_of::<Globals>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("presentation-globals-bg"),
        layout: &globals_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: globals_buffer.as_entire_binding(),
        }],
    });

    let image_stride = device
        .limits()
        .min_uniform_buffer_offset_alignment
        .max(std::mem::size_of::<ImageUniform>() as u32);
    let image_capacity = crate::periodic::MAX_PERIODIC_IMAGES;
    let image_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("presentation-images"),
        size: image_stride as u64 * image_capacity as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let image_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("presentation-image-bg"),
        layout: &image_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &image_buffer,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<ImageUniform>() as u64),
            }),
        }],
    });

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("presentation-linear"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Default::default()
    });

    let dummy_float = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("presentation-dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default());

    // Any one-sided culling works for the bond boxes: seen from outside, the
    // front faces and the back faces of a convex box cover the same pixels.
    let back = Some(wgpu::Face::Back);
    Gpu {
        spheres: pair(GeometryDesc {
            label: "presentation-spheres",
            vs: "vs_sphere",
            fs: "fs_sphere",
            buffer: sphere_layout(),
            cull: None,
        }),
        overlay_spheres: pair(GeometryDesc {
            label: "presentation-overlay-spheres",
            vs: "vs_sphere",
            fs: "fs_sphere_overlay",
            buffer: sphere_layout(),
            cull: None,
        }),
        bonds: pair(GeometryDesc {
            label: "presentation-bonds",
            vs: "vs_bond",
            fs: "fs_bond",
            buffer: bond_layout(),
            cull: back,
        }),
        meshes: pair(GeometryDesc {
            label: "presentation-meshes",
            vs: "vs_mesh",
            fs: "fs_mesh",
            buffer: mesh_layout(),
            cull: None,
        }),
        sphere_oit: scene_pipeline(
            "presentation-sphere-oit",
            "vs_sphere",
            "fs_sphere_oit",
            sphere_layout(),
            None,
            &oit_targets,
            false,
        ),
        bond_oit: scene_pipeline(
            "presentation-bond-oit",
            "vs_bond",
            "fs_bond_oit",
            bond_layout(),
            back,
            &oit_targets,
            false,
        ),
        sphere_depth: scene_pipeline(
            "presentation-sphere-depth",
            "vs_sphere",
            "fs_sphere",
            sphere_layout(),
            None,
            &depth_only_targets,
            true,
        ),
        bond_depth: scene_pipeline(
            "presentation-bond-depth",
            "vs_bond",
            "fs_bond",
            bond_layout(),
            back,
            &depth_only_targets,
            true,
        ),
        ssao: fullscreen("presentation-ssao", "fs_ssao", AO_FORMAT),
        blur_h: fullscreen("presentation-blur-h", "fs_blur_h", AO_FORMAT),
        blur_v: fullscreen("presentation-blur-v", "fs_blur_v", AO_FORMAT),
        composite: fullscreen("presentation-composite", "fs_composite", OUTPUT_FORMAT),
        globals_buffer,
        globals_bind_group,
        image_buffer,
        image_bind_group,
        image_stride,
        image_capacity,
        post_layout,
        sampler,
        dummy_float,
    }
}

/// AO is computed at half the *output* resolution per axis (at most a
/// quarter of the internal one): it is blurred anyway, and its cost is then
/// independent of the supersampling factor.
pub(super) fn ao_divisor(scale: u32) -> u32 {
    (2 * scale).clamp(2, 4)
}

/// The internal (supersampled) targets of one quality level.
pub(super) struct Targets {
    pub scale: u32,
    pub width: u32,
    pub height: u32,
    pub ao_width: u32,
    pub ao_height: u32,
    pub glass: bool,
    pub color: wgpu::TextureView,
    pub id: wgpu::TextureView,
    pub depth: wgpu::TextureView,
    pub ao_a: wgpu::TextureView,
    pub ao_b: wgpu::TextureView,
    pub accum: Option<wgpu::TextureView>,
    pub reveal: Option<wgpu::TextureView>,
    pub post_buffer: wgpu::Buffer,
    pub ssao_bg: wgpu::BindGroup,
    pub blur_h_bg: wgpu::BindGroup,
    pub blur_v_bg: wgpu::BindGroup,
    pub composite_bg: wgpu::BindGroup,
}

impl Targets {
    pub fn matches(&self, width: u32, height: u32, scale: u32, glass: bool) -> bool {
        self.width == width * scale
            && self.height == height * scale
            && self.scale == scale
            && self.glass == glass
    }

    pub fn create(
        device: &wgpu::Device,
        gpu: &Gpu,
        width: u32,
        height: u32,
        scale: u32,
        glass: bool,
    ) -> Self {
        let (w, h) = (width * scale, height * scale);
        let div = ao_divisor(scale);
        let (aw, ah) = (w.div_ceil(div).max(1), h.div_ceil(div).max(1));
        let tex = |label: &str, format: wgpu::TextureFormat, w: u32, h: u32| {
            device
                .create_texture(&wgpu::TextureDescriptor {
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
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let color = tex("presentation-color", COLOR_FORMAT, w, h);
        let id = tex("presentation-id", ID_FORMAT, w, h);
        let depth = tex("presentation-depth", DEPTH_FORMAT, w, h);
        let ao_a = tex("presentation-ao-a", AO_FORMAT, aw, ah);
        let ao_b = tex("presentation-ao-b", AO_FORMAT, aw, ah);
        let (accum, reveal) = if glass {
            (
                Some(tex("presentation-accum", ACCUM_FORMAT, w, h)),
                Some(tex("presentation-reveal", REVEAL_FORMAT, w, h)),
            )
        } else {
            (None, None)
        };
        let post_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("presentation-post-uniform"),
            size: std::mem::size_of::<PostUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind = |ao: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("presentation-post-bg"),
                layout: &gpu.post_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: post_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(ao),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&color),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&id),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(
                            accum.as_ref().unwrap_or(&gpu.dummy_float),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(
                            reveal.as_ref().unwrap_or(&gpu.dummy_float),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(&gpu.sampler),
                    },
                ],
            })
        };
        // ssao writes ao_a (its AO slot is unused, bound to ao_b), blur_h reads
        // ao_a into ao_b, blur_v reads ao_b back into ao_a, composite reads ao_a.
        let ssao_bg = bind(&ao_b);
        let blur_h_bg = bind(&ao_a);
        let blur_v_bg = bind(&ao_b);
        let composite_bg = bind(&ao_a);

        Self {
            scale,
            width: w,
            height: h,
            ao_width: aw,
            ao_height: ah,
            glass,
            color,
            id,
            depth,
            ao_a,
            ao_b,
            accum,
            reveal,
            post_buffer,
            ssao_bg,
            blur_h_bg,
            blur_v_bg,
            composite_bg,
        }
    }
}

/// Upload `data` into `buffer`, growing it when it does not fit. Returns the
/// element count.
pub(super) fn upload<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &mut Option<wgpu::Buffer>,
    capacity: &mut usize,
    label: &str,
    usage: wgpu::BufferUsages,
    data: &[T],
) -> u32 {
    if data.is_empty() {
        return 0;
    }
    let bytes: &[u8] = bytemuck::cast_slice(data);
    if buffer.is_none() || *capacity < bytes.len() {
        let size = (bytes.len() as u64).next_power_of_two().max(256);
        *buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        *capacity = size as usize;
    }
    if let Some(buffer) = buffer {
        queue.write_buffer(buffer, 0, bytes);
    }
    data.len() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(name: &str, src: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} failed to parse:\n{}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} failed validation:\n{}", e.emit_to_string(src)));
        module
    }

    fn entry_points(module: &naga::Module) -> Vec<&str> {
        module
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect()
    }

    #[test]
    fn presentation_shaders_validate_and_have_every_entry_point() {
        let scene = validate("scene.wgsl", SCENE_WGSL);
        let names = entry_points(&scene);
        for name in [
            "vs_sphere",
            "fs_sphere",
            "fs_sphere_overlay",
            "fs_sphere_oit",
            "vs_bond",
            "fs_bond",
            "fs_bond_oit",
            "vs_mesh",
            "fs_mesh",
        ] {
            assert!(names.contains(&name), "scene.wgsl lacks {name}");
        }
        let post = validate("post.wgsl", POST_WGSL);
        let names = entry_points(&post);
        for name in [
            "vs_fullscreen",
            "fs_ssao",
            "fs_blur_h",
            "fs_blur_v",
            "fs_composite",
        ] {
            assert!(names.contains(&name), "post.wgsl lacks {name}");
        }
    }

    #[test]
    fn uniform_structs_match_the_wgsl_layout() {
        let scene = validate("scene.wgsl", SCENE_WGSL);
        let post = validate("post.wgsl", POST_WGSL);
        let size_of = |module: &naga::Module, name: &str| {
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(module.to_ctx()).unwrap();
            let (handle, _) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("no struct {name}"));
            layouter[handle].size as usize
        };
        assert_eq!(size_of(&scene, "Globals"), std::mem::size_of::<Globals>());
        assert_eq!(size_of(&post, "Post"), std::mem::size_of::<PostUniform>());
    }
}
