use egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

use super::render_styles::circles::CircleInstance;
use super::{
    AtomCrossInstance, BondLineInstance, CircleQuadVertex, CylinderInstance, Uniforms, Vertex,
};
use crate::periodic::MAX_PERIODIC_IMAGES;

/// One render pipeline in two variants that differ *only* in
/// `depth_write_enabled`. Depth *testing* (`LessEqual`) stays on in both.
///
/// Translucent draws pick `no_depth_write` so a faded fragment does not stamp
/// the depth buffer and cull whatever is behind it — otherwise lowering an
/// object's alpha changes its color but still hides everything further away.
///
/// Caveat: with depth writes off, translucent fragments are blended in *draw
/// order* rather than back-to-front, so overlapping translucent geometry is
/// order-dependent. This renderer does no depth sorting and no order-independent
/// transparency; that approximation is accepted.
pub(super) struct PipelineSet {
    depth_write: wgpu::RenderPipeline,
    no_depth_write: wgpu::RenderPipeline,
}

impl PipelineSet {
    pub(super) fn get(&self, depth_write: bool) -> &wgpu::RenderPipeline {
        if depth_write {
            &self.depth_write
        } else {
            &self.no_depth_write
        }
    }
}

/// Build both variants of a pipeline from a closure that takes the label and
/// the `depth_write` flag to bake in.
fn pipeline_set(
    label: &str,
    mut build: impl FnMut(&str, bool) -> wgpu::RenderPipeline,
) -> PipelineSet {
    PipelineSet {
        depth_write: build(label, true),
        no_depth_write: build(&format!("{label}-no-depth-write"), false),
    }
}

/// Depth state shared by every pipeline: always depth-tested with `LessEqual`,
/// writing depth only when `depth_write` is set.
fn depth_stencil_state(depth_write: bool) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth24Plus,
        depth_write_enabled: Some(depth_write),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

/// One periodic image's translation. Padded to 16 bytes so it lines up with the
/// std140 rules the WGSL side is compiled against.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ImageUniform {
    pub(super) translation: [f32; 3],
    pub(super) _pad: f32,
}

pub(super) struct GpuResources {
    /// Overlay triangles ([`crate::GpuPipeline::Triangles`]).
    pub(super) additional_pipeline: PipelineSet,
    /// Overlay line lists ([`crate::GpuPipeline::Wireframe`]).
    pub(super) wire_pipeline: PipelineSet,
    /// Instanced line pipelines for the `Wireframe` style: one bond expands
    /// into two half-coloured segments, one unbonded atom into a cross.
    pub(super) bond_line_pipeline: PipelineSet,
    pub(super) atom_cross_pipeline: PipelineSet,
    /// The `Circles` style's sphere impostors: an orthographic approximation of
    /// a sphere on a camera-facing square (see `CIRCLES_SHADER`). Also draws the
    /// overlay sphere impostors while the molecule is in `Circles`, so they
    /// keep sharing its depth mapping.
    pub(super) circles_pipeline: PipelineSet,
    /// `circles_pipeline` with `fs_outlined`: the molecule's own `Circles`
    /// atoms while an outline is set. Never used for overlays.
    pub(super) circles_outlined_pipeline: PipelineSet,
    /// Exact ray-traced sphere impostors (`IMPOSTOR_SHADER`'s `vs_sphere`):
    /// the `BallStick` atoms, and overlay spheres in every style
    /// but `Circles`.
    pub(super) sphere_pipeline: PipelineSet,
    /// `sphere_pipeline` with a silhouette rim, for the molecule's own atoms.
    pub(super) sphere_outlined_pipeline: PipelineSet,
    /// Exact ray-traced cylinder impostors (`vs_cylinder`): the `BallStick`
    /// sticks.
    pub(super) cylinder_pipeline: PipelineSet,
    /// `cylinder_pipeline` with a silhouette rim, for the molecule's sticks.
    pub(super) cylinder_outlined_pipeline: PipelineSet,
    /// Overlay cylinders ([`crate::Scene::cylinder_impostors`]): the same
    /// impostor, kept at least about a pixel wide on screen.
    pub(super) cylinder_overlay_pipeline: PipelineSet,
    pub(super) uniform_buffer: wgpu::Buffer,
    pub(super) uniform_bind_group: wgpu::BindGroup,
    /// Per-periodic-image translations, one aligned slot each, read through a
    /// dynamic offset.
    pub(super) image_buffer: wgpu::Buffer,
    pub(super) image_bind_group: wgpu::BindGroup,
    /// Distance between image slots, i.e. the device's minimum uniform binding
    /// alignment.
    pub(super) image_stride: u32,
    pub(super) circles_quad_buffer: wgpu::Buffer,
    /// The molecule's atoms, one [`CircleInstance`] each, in every style but
    /// `Wireframe`.
    pub(super) circles_instance_buffer: Option<wgpu::Buffer>,
    pub(super) circles_instance_count: u32,
    /// Allocated byte capacity of `circles_instance_buffer`, so trajectory
    /// frames of equal size reuse it via `write_buffer` instead of reallocating.
    pub(super) circles_instance_capacity: usize,
    pub(super) bond_line_buffer: Option<wgpu::Buffer>,
    pub(super) bond_line_count: u32,
    pub(super) bond_line_capacity: usize,
    pub(super) atom_cross_buffer: Option<wgpu::Buffer>,
    pub(super) atom_cross_count: u32,
    pub(super) atom_cross_capacity: usize,
    /// The `BallStick` sticks, one [`CylinderInstance`] per drawn bond line.
    pub(super) stick_instance_buffer: Option<wgpu::Buffer>,
    pub(super) stick_instance_count: u32,
    pub(super) stick_instance_capacity: usize,
    /// The translucent part of a frame with per-atom styles, laid out back to
    /// front for the current view. Empty (and never allocated) otherwise.
    pub(super) translucent: TranslucentBuffers,
}

/// One growable instance buffer for each kind of translucent per-atom
/// primitive.
#[derive(Default)]
pub(super) struct TranslucentBuffers {
    pub(super) spheres: Option<wgpu::Buffer>,
    pub(super) sphere_capacity: usize,
    pub(super) sticks: Option<wgpu::Buffer>,
    pub(super) stick_capacity: usize,
    pub(super) lines: Option<wgpu::Buffer>,
    pub(super) line_capacity: usize,
    pub(super) crosses: Option<wgpu::Buffer>,
    pub(super) cross_capacity: usize,
}

/// Upload `data` into a persistent instance buffer, reusing the existing
/// allocation via `queue.write_buffer` when it still fits. Returns the new
/// instance count. Reusing the buffer keeps trajectory playback (fixed
/// topology, only positions change) from reallocating a large GPU buffer every
/// frame.
pub(super) fn upload_instances<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &mut Option<wgpu::Buffer>,
    capacity_bytes: &mut usize,
    label: &str,
    data: &[T],
) -> u32 {
    if data.is_empty() {
        return 0;
    }
    let bytes: &[u8] = bytemuck::cast_slice(data);

    let fits = buffer.is_some() && bytes.len() <= *capacity_bytes;
    if fits {
        queue.write_buffer(buffer.as_ref().unwrap(), 0, bytes);
    } else {
        *buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            }),
        );
        *capacity_bytes = bytes.len();
    }
    data.len() as u32
}

pub(super) fn create_gpu_resources(device: &wgpu::Device) -> GpuResources {
    let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("offscreen-uniform-layout"),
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

    let initial_uniforms = Uniforms {
        view_proj: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        viewport: [1.0, 1.0],
        focal: 1.0,
        outline_px: 0.0,
        camera_right: [1.0, 0.0, 0.0, 0.0],
        camera_up: [0.0, 1.0, 0.0, 0.0],
        camera_forward: [0.0, 0.0, 1.0, 0.0],
        outline_color: [0.0, 0.0, 0.0, 1.0],
        eye: [0.0, 0.0, -1.0, 1.0],
        eye_clip: [0.0, 0.0, 0.0, 0.0],
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("offscreen-uniform-buffer"),
        contents: bytemuck::bytes_of(&initial_uniforms),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("offscreen-uniform-bind-group"),
        layout: &uniform_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buffer.as_entire_binding(),
        }],
    });

    // Periodic images are drawn by replaying the same geometry with a different
    // translation. Rather than duplicating vertices (27 copies of a large
    // molecule is not affordable) or baking an image index into the instance
    // data (which would collide with the per-atom instance attributes the
    // impostor pipelines already use), each image is one aligned slot in a
    // uniform buffer selected by a dynamic offset. Cost per image: 16 bytes and
    // one `set_bind_group`.
    let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("offscreen-image-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<ImageUniform>() as u64),
            },
            count: None,
        }],
    });

    let image_stride = device
        .limits()
        .min_uniform_buffer_offset_alignment
        .max(std::mem::size_of::<ImageUniform>() as u32);
    let image_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen-image-buffer"),
        size: image_stride as u64 * MAX_PERIODIC_IMAGES as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let image_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("offscreen-image-bind-group"),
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

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("offscreen-layout"),
        bind_group_layouts: &[Some(&uniform_layout), Some(&image_layout)],
        immediate_size: 0,
    });

    let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-mesh-shader"),
        source: wgpu::ShaderSource::Wgsl(lit(MESH_SHADER).into()),
    });
    let additional_pipeline =
        pipeline_set("offscreen-additional-pipeline", |label, depth_write| {
            create_vertex_pipeline(
                device,
                &layout,
                &mesh_shader,
                label,
                depth_write,
                wgpu::PrimitiveTopology::TriangleList,
                Some(wgpu::Face::Back),
            )
        });

    let wire_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-wire-shader"),
        source: wgpu::ShaderSource::Wgsl(WIRE_SHADER.into()),
    });
    let wire_pipeline = pipeline_set("offscreen-wire-pipeline", |label, depth_write| {
        create_vertex_pipeline(
            device,
            &layout,
            &wire_shader,
            label,
            depth_write,
            wgpu::PrimitiveTopology::LineList,
            None,
        )
    });

    let line_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-line-shader"),
        source: wgpu::ShaderSource::Wgsl(LINE_SHADER.into()),
    });
    let bond_line_pipeline = pipeline_set("offscreen-bond-line-pipeline", |label, depth_write| {
        create_instance_pipeline(
            device,
            &layout,
            &line_shader,
            label,
            depth_write,
            InstanceDraw {
                vertex_entry: "vs_bond",
                fragment_entry: "fs_main",
                topology: wgpu::PrimitiveTopology::LineList,
                stride: std::mem::size_of::<BondLineInstance>() as u64,
                attributes: &BOND_LINE_ATTRIBUTES,
            },
        )
    });
    let atom_cross_pipeline =
        pipeline_set("offscreen-atom-cross-pipeline", |label, depth_write| {
            create_instance_pipeline(
                device,
                &layout,
                &line_shader,
                label,
                depth_write,
                InstanceDraw {
                    vertex_entry: "vs_cross",
                    fragment_entry: "fs_main",
                    topology: wgpu::PrimitiveTopology::LineList,
                    stride: std::mem::size_of::<AtomCrossInstance>() as u64,
                    attributes: &ATOM_CROSS_ATTRIBUTES,
                },
            )
        });

    let circles_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-circles-shader"),
        source: wgpu::ShaderSource::Wgsl(lit(CIRCLES_SHADER).into()),
    });
    let circles_pipeline = pipeline_set("offscreen-circles-pipeline", |label, depth_write| {
        create_circles_pipeline(
            device,
            &layout,
            &circles_shader,
            label,
            depth_write,
            "fs_main",
        )
    });
    let circles_outlined_pipeline = pipeline_set(
        "offscreen-circles-outlined-pipeline",
        |label, depth_write| {
            create_circles_pipeline(
                device,
                &layout,
                &circles_shader,
                label,
                depth_write,
                "fs_outlined",
            )
        },
    );
    let circles_quad_vertices = [
        CircleQuadVertex {
            corner: [-1.0, -1.0],
        },
        CircleQuadVertex {
            corner: [1.0, -1.0],
        },
        CircleQuadVertex { corner: [1.0, 1.0] },
        CircleQuadVertex {
            corner: [-1.0, -1.0],
        },
        CircleQuadVertex { corner: [1.0, 1.0] },
        CircleQuadVertex {
            corner: [-1.0, 1.0],
        },
    ];
    let circles_quad_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("offscreen-circles-quad-buffer"),
        contents: bytemuck::cast_slice(&circles_quad_vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });

    let impostor_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-impostor-shader"),
        source: wgpu::ShaderSource::Wgsl(
            impostor_shader_source(
                device
                    .features()
                    .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST),
            )
            .into(),
        ),
    });
    let impostor = |label: &str, depth_write: bool, draw: InstanceDraw<'_>| {
        create_instance_pipeline(device, &layout, &impostor_shader, label, depth_write, draw)
    };
    let sphere_pipeline = pipeline_set("offscreen-sphere-pipeline", |label, depth_write| {
        impostor(label, depth_write, SPHERE_DRAW)
    });
    let sphere_outlined_pipeline = pipeline_set(
        "offscreen-sphere-outlined-pipeline",
        |label, depth_write| impostor(label, depth_write, SPHERE_OUTLINED_DRAW),
    );
    let cylinder_pipeline = pipeline_set("offscreen-cylinder-pipeline", |label, depth_write| {
        impostor(label, depth_write, CYLINDER_DRAW)
    });
    let cylinder_outlined_pipeline = pipeline_set(
        "offscreen-cylinder-outlined-pipeline",
        |label, depth_write| impostor(label, depth_write, CYLINDER_OUTLINED_DRAW),
    );
    let cylinder_overlay_pipeline = pipeline_set(
        "offscreen-cylinder-overlay-pipeline",
        |label, depth_write| impostor(label, depth_write, CYLINDER_OVERLAY_DRAW),
    );

    GpuResources {
        additional_pipeline,
        wire_pipeline,
        bond_line_pipeline,
        atom_cross_pipeline,
        circles_pipeline,
        circles_outlined_pipeline,
        sphere_pipeline,
        sphere_outlined_pipeline,
        cylinder_pipeline,
        cylinder_outlined_pipeline,
        cylinder_overlay_pipeline,
        uniform_buffer,
        uniform_bind_group,
        image_buffer,
        image_bind_group,
        image_stride,
        circles_quad_buffer,
        circles_instance_buffer: None,
        circles_instance_count: 0,
        circles_instance_capacity: 0,
        bond_line_buffer: None,
        bond_line_count: 0,
        bond_line_capacity: 0,
        atom_cross_buffer: None,
        atom_cross_count: 0,
        atom_cross_capacity: 0,
        stick_instance_buffer: None,
        stick_instance_count: 0,
        stick_instance_capacity: 0,
        translucent: TranslucentBuffers::default(),
    }
}

/// A pipeline over the overlay [`Vertex`] layout (position, normal, colour):
/// the lit overlay triangles and the overlay line lists.
fn create_vertex_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    depth_write: bool,
    topology: wgpu::PrimitiveTopology,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: std::mem::size_of::<[f32; 3]>() as u64,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: (std::mem::size_of::<[f32; 3]>() * 2) as u64,
                        shader_location: 2,
                    },
                ],
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(color_target())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(depth_stencil_state(depth_write)),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn color_target() -> wgpu::ColorTargetState {
    wgpu::ColorTargetState {
        format: wgpu::TextureFormat::Rgba8Unorm,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    }
}

/// Instance attributes for [`BondLineInstance`]: `a`, `color_a`, `b`, `color_b`.
const BOND_LINE_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 28,
        shader_location: 3,
    },
];

/// Instance attributes for [`AtomCrossInstance`]: `center`, `color`.
const ATOM_CROSS_ATTRIBUTES: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 12,
        shader_location: 1,
    },
];

/// Instance attributes for [`CircleInstance`] as `IMPOSTOR_SHADER`'s
/// `vs_sphere` reads them: `center`, `radius`, `color`.
const SPHERE_ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 16,
        shader_location: 2,
    },
];

/// Instance attributes for [`CylinderInstance`]: `a`, `radius`, `b`,
/// `split`, `color_a`, `color_b`.
const CYLINDER_ATTRIBUTES: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 28,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 32,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 36,
        shader_location: 5,
    },
];

/// One instanced draw shape: entry points, topology and the per-instance
/// layout. Every vertex is derived from the instance and
/// `@builtin(vertex_index)`, so there is no per-vertex buffer at all.
#[derive(Debug, Clone, Copy)]
pub(super) struct InstanceDraw<'a> {
    pub(super) vertex_entry: &'static str,
    pub(super) fragment_entry: &'static str,
    pub(super) topology: wgpu::PrimitiveTopology,
    pub(super) stride: u64,
    pub(super) attributes: &'a [wgpu::VertexAttribute],
}

/// Vertices per sphere impostor: an eight-vertex triangle strip (an octagon).
pub(super) const SPHERE_VERTICES: u32 = 4;
/// Vertices per cylinder impostor: a four-vertex triangle strip (a quad).
pub(super) const CYLINDER_VERTICES: u32 = 4;

pub(super) const SPHERE_DRAW: InstanceDraw<'static> = InstanceDraw {
    vertex_entry: "vs_sphere",
    fragment_entry: "fs_sphere",
    topology: wgpu::PrimitiveTopology::TriangleStrip,
    stride: std::mem::size_of::<CircleInstance>() as u64,
    attributes: &SPHERE_ATTRIBUTES,
};

pub(super) const SPHERE_OUTLINED_DRAW: InstanceDraw<'static> = InstanceDraw {
    fragment_entry: "fs_sphere_outlined",
    ..SPHERE_DRAW
};

pub(super) const CYLINDER_DRAW: InstanceDraw<'static> = InstanceDraw {
    vertex_entry: "vs_cylinder",
    fragment_entry: "fs_cylinder",
    topology: wgpu::PrimitiveTopology::TriangleStrip,
    stride: std::mem::size_of::<CylinderInstance>() as u64,
    attributes: &CYLINDER_ATTRIBUTES,
};

pub(super) const CYLINDER_OUTLINED_DRAW: InstanceDraw<'static> = InstanceDraw {
    fragment_entry: "fs_cylinder_outlined",
    ..CYLINDER_DRAW
};

/// Overlay cylinders: never thinner than about a pixel on screen.
pub(super) const CYLINDER_OVERLAY_DRAW: InstanceDraw<'static> = InstanceDraw {
    vertex_entry: "vs_cylinder_overlay",
    ..CYLINDER_DRAW
};

fn create_instance_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    depth_write: bool,
    draw: InstanceDraw<'_>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(draw.vertex_entry),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: draw.stride,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: draw.attributes,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(draw.fragment_entry),
            targets: &[Some(color_target())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: draw.topology,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(depth_stencil_state(depth_write)),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// The `Circles` sphere impostor pipeline, with `fragment_entry` choosing
/// between the plain (`fs_main`) and outlined (`fs_outlined`) shading.
fn create_circles_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    depth_write: bool,
    fragment_entry: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<CircleQuadVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    }],
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<CircleInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32,
                            offset: std::mem::size_of::<[f32; 3]>() as u64,
                            shader_location: 2,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: std::mem::size_of::<[f32; 4]>() as u64,
                            shader_location: 3,
                        },
                    ],
                }),
            ],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            targets: &[Some(color_target())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(depth_stencil_state(depth_write)),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// A lit shader's source with the shared camera-following lighting
/// (`light_view_normal`, `light_shade`) appended; see [`crate::lighting`].
fn lit(shader: &str) -> String {
    format!(
        "{shader}
{}",
        crate::lighting::wgsl()
    )
}

/// The `Uniforms` block every offscreen shader declares. Mirrors the Rust
/// [`Uniforms`]; `shader_tests` checks the two agree.
macro_rules! uniforms_wgsl {
    () => {
        r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    focal: f32,
    // Outline width in pixels (read by the outlined fragment entry points).
    outline_px: f32,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_forward: vec4<f32>,
    outline_color: vec4<f32>,
    // xyz: the eye in world space. w: pixels per world unit at clip w = 1,
    // i.e. a length L at clip depth w spans L * eye.w / w pixels.
    eye: vec4<f32>,
    // The eye through view_proj (its clip z and w; x and y are 0).
    eye_clip: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

// Translation carrying the primary cell onto the periodic image being drawn.
// Zero for the primary cell itself. Selected per draw by a dynamic offset, so
// every image reuses the same geometry buffers.
struct ImageUniform {
    translation: vec3<f32>,
};

@group(1) @binding(0)
var<uniform> image: ImageUniform;
"#
    };
}

/// Overlay triangles ([`crate::GpuPipeline::Triangles`]).
const MESH_SHADER: &str = concat!(
    uniforms_wgsl!(),
    r#"
struct VSOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
) -> VSOut {
    var out: VSOut;
    out.position = uniforms.view_proj * vec4<f32>(position + image.translation, 1.0);
    out.color = color;
    out.normal = normal;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    // Lit in view space (see `src/lighting.rs`), so the side facing the camera
    // is the lit side however the model is turned.
    let lit = light_shade(in.color.rgb, light_view_normal(in.normal));
    return vec4<f32>(lit, in.color.a);
}
"#
);

/// Overlay line lists ([`crate::GpuPipeline::Wireframe`]).
const WIRE_SHADER: &str = concat!(
    uniforms_wgsl!(),
    r#"
struct VSOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) _normal: vec3<f32>,
    @location(2) color: vec4<f32>,
) -> VSOut {
    var out: VSOut;
    out.position = uniforms.view_proj * vec4<f32>(position + image.translation, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#
);

const LINE_SHADER: &str = concat!(
    uniforms_wgsl!(),
    r#"
struct VSOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

// Half-width of the cross drawn for an atom no bond reaches, in nanometers.
const CROSS_SPAN: f32 = 0.02;

fn project(world: vec3<f32>, packed: u32) -> VSOut {
    var out: VSOut;
    out.position = uniforms.view_proj * vec4<f32>(world + image.translation, 1.0);
    out.color = unpack4x8unorm(packed);
    return out;
}

// One bond instance, four vertices: a -> mid in the first atom's colour, then
// mid -> b in the second's. Drawn as two LineList segments.
@vertex
fn vs_bond(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) a: vec3<f32>,
    @location(1) color_a: u32,
    @location(2) b: vec3<f32>,
    @location(3) color_b: u32,
) -> VSOut {
    let mid = (a + b) * 0.5;
    var world = b;
    var packed = color_b;
    if (vertex_index == 0u) {
        world = a;
        packed = color_a;
    } else if (vertex_index == 1u) {
        world = mid;
        packed = color_a;
    } else if (vertex_index == 2u) {
        world = mid;
        packed = color_b;
    }
    return project(world, packed);
}

// One unbonded atom, six vertices: three axis-aligned segments through the
// centre, each running from -CROSS_SPAN to +CROSS_SPAN.
@vertex
fn vs_cross(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) center: vec3<f32>,
    @location(1) packed: u32,
) -> VSOut {
    let axis = vertex_index / 2u;
    let offset = select(1.0, -1.0, (vertex_index & 1u) == 0u) * CROSS_SPAN;
    var direction = vec3<f32>(0.0, 0.0, 1.0);
    if (axis == 0u) {
        direction = vec3<f32>(1.0, 0.0, 0.0);
    } else if (axis == 1u) {
        direction = vec3<f32>(0.0, 1.0, 0.0);
    }
    return project(center + direction * offset, packed);
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#
);

const CIRCLES_SHADER: &str = concat!(
    uniforms_wgsl!(),
    r#"
struct VSOut {
    @builtin(position) position: vec4<f32>,

    // sphere center in world/view space
    @location(0) center: vec3<f32>,

    @location(1) radius: f32,
    @location(2) color: vec4<f32>,
    @location(3) local: vec2<f32>,

    // The sphere's on-screen radius in pixels, for fs_outlined's rim width.
    @location(4) radius_px: f32,
};

struct FSOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_main(
    @location(0) corner: vec2<f32>,
    @location(1) center: vec3<f32>,
    @location(2) radius: f32,
    @location(3) color: vec4<f32>,
) -> VSOut {
    var out: VSOut;

    let center_ws = center + image.translation;

    let clip_center =
        uniforms.view_proj * vec4<f32>(center_ws, 1.0);

    let inv_w =
        1.0 / max(abs(clip_center.w), 0.0001);

    let ndc_radius =
        radius
        * uniforms.focal
        * inv_w;

    let aspect =
        uniforms.viewport.x
        / max(uniforms.viewport.y, 0.0001);

    // clip-space billboard offset
    let corner_clip =
        vec2<f32>(
            corner.x / aspect,
            corner.y,
        );

    let clip_offset =
        corner_clip
        * ndc_radius
        * clip_center.w;

    out.position = vec4<f32>(
        clip_center.xy + clip_offset,
        clip_center.z,
        clip_center.w,
    );

    out.center = center_ws;
    out.radius = radius;
    out.color = color;

    // IMPORTANT:
    // local coordinates must remain unit-circle space
    // DO NOT apply aspect correction here
    out.local = corner;

    // ndc_radius is in NDC y units, which span viewport.y pixels over 2.
    out.radius_px = ndc_radius * uniforms.viewport.y * 0.5;

    return out;
}

@fragment
fn fs_main(in: VSOut) -> FSOut {
    let r2 = dot(in.local, in.local);

    if (r2 > 1.0) {
        discard;
    }

    return shade_sphere(in, r2);
}

// fs_main plus a rim of uniforms.outline_px pixels along the silhouette.
// Depth still comes from the sphere surface, so a nearer sphere's rim covers
// a farther sphere and a farther sphere's rim is hidden behind a nearer one.
@fragment
fn fs_outlined(in: VSOut) -> FSOut {
    let r2 = dot(in.local, in.local);

    if (r2 > 1.0) {
        discard;
    }

    var out = shade_sphere(in, r2);

    let radius_px = max(in.radius_px, 0.0001);
    // One pixel, and the rim, in unit-circle units. The rim is capped at half
    // the radius so a sphere a few pixels across keeps some of its colour.
    let px = 1.0 / radius_px;
    let band = min(max(uniforms.outline_px, 0.0) * px, 0.5);
    let edge = 1.0 - band;
    // Blend across about one pixel for an antialiased inner edge.
    let t = smoothstep(edge - 0.5 * px, edge + 0.5 * px, sqrt(r2));
    let rim = select(0.0, t, uniforms.outline_px > 0.0);

    out.color = vec4<f32>(
        mix(out.color.rgb, uniforms.outline_color.rgb, rim),
        out.color.a,
    );

    return out;
}

// Lit colour and surface depth of the impostor fragment at in.local, whose
// squared distance from the centre is r2 (<= 1).
fn shade_sphere(in: VSOut, r2: f32) -> FSOut {
    var out: FSOut;

    let xy = in.local;

    let z = sqrt(1.0 - r2);

    let normal =
        vec3<f32>(xy, z);

    let cam_right = uniforms.camera_right.xyz;
    let cam_up = uniforms.camera_up.xyz;
    let cam_forward = uniforms.camera_forward.xyz;

    let sphere_offset =
        cam_right * normal.x
        + cam_up * normal.y
        - cam_forward * normal.z;

    let world_normal =
        normalize(sphere_offset);

    let sphere_pos =
        in.center + world_normal * in.radius;

    let clip =
        uniforms.view_proj * vec4<f32>(sphere_pos, 1.0);

    out.depth =
        clip.z / clip.w * 0.5 + 0.5;

    // Lit in view space (see `src/lighting.rs`). `normal` is already the
    // impostor's view-space normal: x right, y up, z towards the viewer.
    let lit = light_shade(in.color.rgb, normal);

    out.color = vec4<f32>(lit, in.color.a);

    return out;
}
"#
);

/// Exact ray-traced sphere and cylinder impostors. `EARLY_DEPTH_TEST` marks
/// the fragment entry points; [`impostor_shader_source`] replaces it.
///
/// Each instance is a small strip of world-space geometry whose perspective
/// projection is guaranteed to cover the primitive's silhouette: an octagon
/// for a sphere, a quad for a cylinder. Every fragment casts the ray from the
/// eye through its own position, intersects the exact sphere or capped
/// cylinder, and writes that hit's lit colour and true depth (the same `z / w`
/// mapping the rasteriser gives the triangle overlays), so primitives
/// interpenetrate exactly: a stick runs into a ball along the true
/// intersection curve however close the camera is.
///
/// The ray work is done in view space (eye at the origin, x right, y up, z
/// towards the viewer: the frame `src/lighting.rs` lights in), so a hit's
/// normal goes to the lights as it is. Depth needs no matrix either: the clip
/// `z`/`w` of the point at parameter `s` along a fragment's ray is the eye's
/// plus `s` times the ray's own clip delta, which is linear and so is simply
/// interpolated from the vertices.
const IMPOSTOR_SHADER: &str = concat!(
    uniforms_wgsl!(),
    r#"
struct FSOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

// A world offset from the eye in view space.
fn to_view(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(d, uniforms.camera_right.xyz),
        dot(d, uniforms.camera_up.xyz),
        -dot(d, uniforms.camera_forward.xyz),
    );
}

// A view-space offset back to a world offset from the eye.
fn from_view(v: vec3<f32>) -> vec3<f32> {
    return uniforms.camera_right.xyz * v.x
        + uniforms.camera_up.xyz * v.y
        - uniforms.camera_forward.xyz * v.z;
}

// Quad strip corner for vertex 0..3: (-1,-1), (1,-1), (-1,1), (1,1).
fn strip_corner(vi: u32) -> vec2<f32> {
    return vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
}

// Octagon strip corner for vertex 0..7: the regular octagon circumscribing the
// unit circle, in zig-zag strip order (octagon corners 0, 1, 7, 2, 6, 3, 5, 4,
// corner k at angle (2k + 1) pi / 8). 5 % over the circle's area where the
// square is 27 %, so 17 % fewer fragments per sphere.
fn octagon_corner(vi: u32) -> vec2<f32> {
    let k = select((8u - (vi >> 1u)) & 7u, (vi + 1u) >> 1u, (vi & 1u) == 1u);
    let angle = 0.39269908 + f32(k) * 0.78539816;
    return vec2<f32>(cos(angle), sin(angle)) * 1.0823922;
}

// A view-space corner of a polygon (`corner` on a square or octagon about the
// unit circle) that covers the perspective silhouette of the sphere of radius
// `r` about view-space `c`, which the eye is outside of (|c| > r).
//
// The polygon lies in the plane facing the eye that touches the sphere's
// nearest point, so every point of the sphere is behind it along the ray
// through it: its rasterised depth is a lower bound of the surface depth the
// fragment writes, which is what the conservative early depth test relies on.
// The cone of rays from the eye tangent to the sphere meets that plane, at
// distance d - r from the eye, in a circle of radius (d - r) r / sqrt(d^2 - r^2).
fn sphere_billboard(c: vec3<f32>, r: f32, corner: vec2<f32>) -> vec3<f32> {
    let d = length(c);
    let n = -c / d;
    var u = vec3<f32>(1.0, 0.0, 0.0) - n * n.x;
    if (dot(u, u) < 1e-8) {
        u = vec3<f32>(0.0, 1.0, 0.0) - n * n.y;
    }
    u = normalize(u);
    let v = cross(n, u);
    let s = (d - r) * r / sqrt(d * d - r * r) * 1.01;
    return c + n * r + (u * corner.x + v * corner.y) * s;
}

// Where every vertex of an instance that cannot be seen goes: one point
// outside the clip volume, so the instance has no area and is culled.
const CULLED: vec4<f32> = vec4<f32>(2.0, 2.0, 2.0, 1.0);

// The silhouette rim: `edge` runs from 0 in the middle of the primitive to 1
// on its silhouette, `radius_px` is the primitive's radius in pixels. Same
// band and antialiasing as the Circles rim.
fn rim_amount(edge: f32, radius_px: f32) -> f32 {
    let px = 1.0 / max(radius_px, 0.0001);
    let band = min(max(uniforms.outline_px, 0.0) * px, 0.5);
    let e = 1.0 - band;
    let t = smoothstep(e - 0.5 * px, e + 0.5 * px, edge);
    return select(0.0, t, uniforms.outline_px > 0.0);
}

// The depth of the point at `s` times a fragment's (unnormalised) view ray,
// given the ray's clip-space z/w delta, as (z / w, w).
fn depth_along(s: f32, clip_delta: vec2<f32>) -> vec2<f32> {
    let z = uniforms.eye_clip.z + s * clip_delta.x;
    let w = uniforms.eye_clip.w + s * clip_delta.y;
    return vec2<f32>(z / w, w);
}

// ---------------------------------------------------------------------------
// Spheres
// ---------------------------------------------------------------------------

struct SphereOut {
    @builtin(position) position: vec4<f32>,
    // View-space ray from the eye to this point of the octagon.
    @location(0) ray: vec3<f32>,
    // Clip-space z/w of `ray` (taken as a direction).
    @location(1) clip_delta: vec2<f32>,
    @location(2) @interpolate(flat) center: vec3<f32>,
    @location(3) @interpolate(flat) radius: f32,
    @location(4) @interpolate(flat) color: vec4<f32>,
};

@vertex
fn vs_sphere(
    @builtin(vertex_index) vi: u32,
    @location(0) center: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec4<f32>,
) -> SphereOut {
    var out: SphereOut;
    let c = to_view(center + image.translation - uniforms.eye.xyz);
    out.center = c;
    out.radius = radius;
    out.color = color;
    if (dot(c, c) <= radius * radius * 1.0002) {
        // The eye is inside the sphere: none of its outside faces the eye.
        out.position = CULLED;
        return out;
    }
    let p = sphere_billboard(c, radius, strip_corner(vi));
    let clip = uniforms.view_proj * vec4<f32>(uniforms.eye.xyz + from_view(p), 1.0);
    out.position = clip;
    out.ray = p;
    out.clip_delta = clip.zw - uniforms.eye_clip.zw;
    return out;
}

struct SphereHit {
    out: FSOut,
    // Distance of the ray from the centre over the radius: 1 on the
    // silhouette.
    edge: f32,
    clip_w: f32,
};

fn sphere_hit(in: SphereOut) -> SphereHit {
    let inv = inverseSqrt(dot(in.ray, in.ray));
    let dir = in.ray * inv;
    let b = dot(in.center, dir);
    // Distance from the centre to the ray, computed directly: b*b - c would
    // cancel catastrophically for small spheres seen from far away.
    let q = in.center - dir * b;
    let q2 = dot(q, q);
    let r2 = in.radius * in.radius;
    if (q2 > r2) {
        discard;
    }
    let t = b - sqrt(r2 - q2);
    let depth = depth_along(t * inv, in.clip_delta);
    if (t < 0.0 || depth.x < 0.0 || depth.x > 1.0) {
        discard;
    }
    let n = (dir * t - in.center) / in.radius;
    var hit: SphereHit;
    hit.out.color = vec4<f32>(light_shade(in.color.rgb, n), in.color.a);
    hit.out.depth = depth.x;
    hit.edge = sqrt(q2 / r2);
    hit.clip_w = depth.y;
    return hit;
}

@fragment EARLY_DEPTH_TEST
fn fs_sphere(in: SphereOut) -> FSOut {
    return sphere_hit(in).out;
}

@fragment EARLY_DEPTH_TEST
fn fs_sphere_outlined(in: SphereOut) -> FSOut {
    let hit = sphere_hit(in);
    var out = hit.out;
    let rim = rim_amount(hit.edge, in.radius * uniforms.eye.w / max(hit.clip_w, 1e-6));
    out.color = vec4<f32>(mix(out.color.rgb, uniforms.outline_color.rgb, rim), out.color.a);
    return out;
}

// ---------------------------------------------------------------------------
// Cylinders: flat-capped, two-coloured (split at `split` from the start)
// ---------------------------------------------------------------------------

struct CylinderOut {
    @builtin(position) position: vec4<f32>,
    @location(0) ray: vec3<f32>,
    @location(1) clip_delta: vec2<f32>,
    // View-space start, unit axis towards the end, and length.
    @location(2) @interpolate(flat) a: vec3<f32>,
    @location(3) @interpolate(flat) axis: vec3<f32>,
    @location(4) @interpolate(flat) len: f32,
    @location(5) @interpolate(flat) radius: f32,
    @location(6) @interpolate(flat) split: f32,
    @location(7) @interpolate(flat) color_a: u32,
    @location(8) @interpolate(flat) color_b: u32,
};

// One corner of a cylinder impostor's quad.
fn cylinder_vertex(
    vi: u32,
    a_in: vec3<f32>,
    radius: f32,
    b_in: vec3<f32>,
    split: f32,
    color_a: u32,
    color_b: u32,
) -> CylinderOut {
    let corner = strip_corner(vi);
    let a = to_view(a_in + image.translation - uniforms.eye.xyz);
    let b = to_view(b_in + image.translation - uniforms.eye.xyz);
    let span = b - a;
    let len = length(span);
    let ax = span / max(len, 1e-20);
    let r = radius;
    // The eye is at the origin: its offset from the midpoint, split into the
    // part along the axis and the part across it.
    let em = -(a + b) * 0.5;
    let along = dot(em, ax);
    let perp = em - ax * along;
    let dist = length(perp);
    let bound = sqrt(0.25 * len * len + r * r);

    var out: CylinderOut;
    out.a = a;
    out.axis = ax;
    out.len = len;
    out.radius = r;
    out.split = split;
    out.color_a = color_a;
    out.color_b = color_b;

    var p: vec3<f32>;
    if (dist > r * 1.5 || (dist > r * 1.0001 && dot(em, em) <= bound * bound * 1.0002)) {
        // The quad lies in the plane through the axis that faces the eye.
        // Seen from the eye, the side silhouette is two lines parallel to the
        // axis at r D / sqrt(D^2 - r^2) from it in that plane (D: the eye's
        // distance from the axis), and an end disk reaches past its end along
        // the axis by e r / (D - r) when the eye is on the far side of the end
        // plane's normal (e: the eye's distance from that plane), or by
        // |e| r / (D + r) when it is beyond that end.
        let nrm = perp / dist;
        let w = cross(ax, nrm);
        let s = r * dist / sqrt(dist * dist - r * r) * 1.01;
        let e_a = along + 0.5 * len;
        let e_b = 0.5 * len - along;
        let ext_a = select(-e_a * r / (dist + r), e_a * r / (dist - r), e_a > 0.0);
        let ext_b = select(-e_b * r / (dist + r), e_b * r / (dist - r), e_b > 0.0);
        var end = b + ax * (ext_b * 1.01 + r * 0.01);
        if (corner.x < 0.0) {
            end = a - ax * (ext_a * 1.01 + r * 0.01);
        }
        // Slide the corner along its eye ray onto the parallel plane that
        // touches the cylinder's near side: the same rays, so the same pixels,
        // and every point of the cylinder is behind it (see sphere_billboard).
        p = (end + w * (corner.y * s)) * ((dist - r) / dist);
    } else if (dot(em, em) > bound * bound * 1.0002) {
        // Looking (nearly) down the axis from outside its bounding sphere:
        // cover that sphere instead.
        p = sphere_billboard(-em, bound, corner);
    } else {
        // The eye is inside the cylinder.
        out.position = CULLED;
        return out;
    }

    let clip = uniforms.view_proj * vec4<f32>(uniforms.eye.xyz + from_view(p), 1.0);
    out.position = clip;
    out.ray = p;
    out.clip_delta = clip.zw - uniforms.eye_clip.zw;
    return out;
}

@vertex
fn vs_cylinder(
    @builtin(vertex_index) vi: u32,
    @location(0) a: vec3<f32>,
    @location(1) radius: f32,
    @location(2) b: vec3<f32>,
    @location(3) split: f32,
    @location(4) color_a: u32,
    @location(5) color_b: u32,
) -> CylinderOut {
    return cylinder_vertex(vi, a, radius, b, split, color_a, color_b);
}

// Overlay cylinders (box edges, axes, pair rods) never get thinner on screen
// than OVERLAY_MIN_RADIUS_PX: drawn at their true radius they would break up
// into dots, then vanish, as the camera pulls back, where the line drawing
// they replace stayed a solid pixel wide. The radius is widened for the whole
// rod, at its far end's depth, so it is still one exact (if slightly fatter)
// cylinder.
const OVERLAY_MIN_RADIUS_PX: f32 = 0.6;

@vertex
fn vs_cylinder_overlay(
    @builtin(vertex_index) vi: u32,
    @location(0) a: vec3<f32>,
    @location(1) radius: f32,
    @location(2) b: vec3<f32>,
    @location(3) split: f32,
    @location(4) color_a: u32,
    @location(5) color_b: u32,
) -> CylinderOut {
    let t = image.translation;
    let w_a = (uniforms.view_proj * vec4<f32>(a + t, 1.0)).w;
    let w_b = (uniforms.view_proj * vec4<f32>(b + t, 1.0)).w;
    let far_w = max(max(w_a, w_b), 1e-6);
    let min_radius = OVERLAY_MIN_RADIUS_PX * far_w / max(uniforms.eye.w, 1e-6);
    return cylinder_vertex(vi, a, max(radius, min_radius), b, split, color_a, color_b);
}

struct CylinderHit {
    out: FSOut,
    // Distance of the hit from the axis over the radius, measured as the
    // ray's closest approach for the side (1 on the silhouette) and as the
    // radial distance on a cap.
    edge: f32,
    clip_w: f32,
};

fn cylinder_hit(in: CylinderOut) -> CylinderHit {
    let inv = inverseSqrt(dot(in.ray, in.ray));
    let dir = in.ray * inv;
    let ax = in.axis;
    let len = in.len;
    let r2 = in.radius * in.radius;
    // The eye is the origin, so its offset from the start is -a.
    let oc = -in.a;
    let card = dot(ax, dir);
    let caoc = dot(ax, oc);
    // Ray and eye offset with the axial parts removed.
    let dp = dir - ax * card;
    let op = oc - ax * caoc;
    let aa = dot(dp, dp);

    var t = -1.0;
    var y = 0.0;
    var n = vec3<f32>(0.0);
    var edge2 = 0.0;
    if (aa > 1e-12) {
        // Closest approach of the ray to the axis, then back off along the
        // ray: numerically stable for thin cylinders seen from far away.
        let t0 = -dot(op, dp) / aa;
        let closest = op + dp * t0;
        let c2 = dot(closest, closest);
        if (c2 <= r2) {
            let ts = t0 - sqrt((r2 - c2) / aa);
            let ys = caoc + ts * card;
            if (ys >= 0.0 && ys <= len) {
                t = ts;
                y = ys;
                n = (op + dp * ts) / in.radius;
                edge2 = c2 / r2;
            }
        }
    }
    if (t < 0.0 && abs(card) > 1e-6) {
        // The side was missed (or hit beyond an end): the only cap that can
        // face the eye is the one on the eye's side of the slab.
        if (caoc < 0.0 || caoc > len) {
            let yc = select(len, 0.0, caoc < 0.0);
            let tc = (yc - caoc) / card;
            let radial = op + dp * tc;
            let rr = dot(radial, radial);
            if (rr <= r2) {
                t = tc;
                y = yc;
                n = select(ax, -ax, caoc < 0.0);
                edge2 = rr / r2;
            }
        }
    }
    if (t < 0.0) {
        discard;
    }
    let depth = depth_along(t * inv, in.clip_delta);
    if (depth.x < 0.0 || depth.x > 1.0) {
        discard;
    }
    let color = unpack4x8unorm(select(in.color_b, in.color_a, y < in.split));
    var hit: CylinderHit;
    hit.out.color = vec4<f32>(light_shade(color.rgb, n), color.a);
    hit.out.depth = depth.x;
    hit.edge = sqrt(edge2);
    hit.clip_w = depth.y;
    return hit;
}

@fragment EARLY_DEPTH_TEST
fn fs_cylinder(in: CylinderOut) -> FSOut {
    return cylinder_hit(in).out;
}

@fragment EARLY_DEPTH_TEST
fn fs_cylinder_outlined(in: CylinderOut) -> FSOut {
    let hit = cylinder_hit(in);
    var out = hit.out;
    let rim = rim_amount(hit.edge, in.radius * uniforms.eye.w / max(hit.clip_w, 1e-6));
    out.color = vec4<f32>(mix(out.color.rgb, uniforms.outline_color.rgb, rim), out.color.a);
    return out;
}
"#
);

/// [`IMPOSTOR_SHADER`], lit. With `early_depth` every fragment entry point
/// declares conservative depth (`greater_equal`: the depth it writes is never
/// nearer than the rasterised one, which the billboards guarantee), so the
/// hardware can reject hidden fragments before running them, as it does for
/// plain triangles. Needs [`wgpu::Features::SHADER_EARLY_DEPTH_TEST`]
/// (Vulkan, GL); without it every impostor fragment is shaded and then depth
/// tested.
pub(super) fn impostor_shader_source(early_depth: bool) -> String {
    let attribute = if early_depth {
        "@early_depth_test(greater_equal)"
    } else {
        ""
    };
    lit(&IMPOSTOR_SHADER.replace("EARLY_DEPTH_TEST", attribute))
}

#[cfg(test)]
mod shader_tests {
    use super::*;

    /// Every shader module exactly as `create_gpu_resources` compiles it.
    fn all_shaders() -> [(&'static str, String); 6] {
        [
            ("MESH_SHADER", lit(MESH_SHADER)),
            ("WIRE_SHADER", WIRE_SHADER.to_string()),
            ("LINE_SHADER", LINE_SHADER.to_string()),
            ("CIRCLES_SHADER", lit(CIRCLES_SHADER)),
            ("IMPOSTOR_SHADER", impostor_shader_source(false)),
            (
                "IMPOSTOR_SHADER (early depth)",
                impostor_shader_source(true),
            ),
        ]
    }

    fn validate(name: &str, src: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} failed to parse:\n{}", e.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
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

    #[test]
    fn all_wgsl_shaders_compile() {
        for (name, src) in all_shaders() {
            validate(name, &src);
        }
    }

    /// Both circles pipelines name a fragment entry point; a typo there is a
    /// pipeline-creation panic at runtime, which no CPU test would reach.
    #[test]
    fn circles_shader_has_plain_and_outlined_fragment_entry_points() {
        let module = validate("CIRCLES_SHADER", &lit(CIRCLES_SHADER));
        let fragment_entries = entry_points(&module, naga::ShaderStage::Fragment);
        assert!(
            fragment_entries.contains(&"fs_main"),
            "{fragment_entries:?}"
        );
        assert!(
            fragment_entries.contains(&"fs_outlined"),
            "{fragment_entries:?}"
        );
    }

    /// Every [`InstanceDraw`] an impostor pipeline is built with names entry
    /// points the impostor module really has, for the same reason.
    #[test]
    fn impostor_draws_name_existing_entry_points() {
        let module = validate("IMPOSTOR_SHADER", &impostor_shader_source(false));
        let vertex = entry_points(&module, naga::ShaderStage::Vertex);
        let fragment = entry_points(&module, naga::ShaderStage::Fragment);
        for draw in [
            SPHERE_DRAW,
            SPHERE_OUTLINED_DRAW,
            CYLINDER_DRAW,
            CYLINDER_OUTLINED_DRAW,
            CYLINDER_OVERLAY_DRAW,
        ] {
            assert!(
                vertex.contains(&draw.vertex_entry),
                "{draw:?} vs {vertex:?}"
            );
            assert!(
                fragment.contains(&draw.fragment_entry),
                "{draw:?} vs {fragment:?}"
            );
            assert_eq!(draw.topology, wgpu::PrimitiveTopology::TriangleStrip);
        }
    }

    /// With the device feature, every impostor fragment entry point declares
    /// conservative `greater_equal` depth (what lets hidden fragments be
    /// rejected before shading); without it none declares anything, or the
    /// pipeline would fail to build on a device lacking the feature.
    #[test]
    fn the_early_depth_variant_declares_conservative_depth() {
        for (early, expected) in [
            (
                true,
                Some(naga::EarlyDepthTest::Allow {
                    conservative: naga::ConservativeDepth::GreaterEqual,
                }),
            ),
            (false, None),
        ] {
            let module = validate("IMPOSTOR_SHADER", &impostor_shader_source(early));
            let fragments: Vec<_> = module
                .entry_points
                .iter()
                .filter(|ep| ep.stage == naga::ShaderStage::Fragment)
                .collect();
            assert_eq!(fragments.len(), 4);
            for ep in fragments {
                assert_eq!(ep.early_depth_test, expected, "{} early={early}", ep.name);
            }
        }
    }

    /// The vertex inputs each impostor entry point declares are exactly the
    /// locations, and of the types, its instance layout feeds it. A mismatch
    /// here is a pipeline-creation error only a GPU would otherwise catch.
    #[test]
    fn impostor_instance_layouts_match_the_vertex_inputs() {
        let module = validate("IMPOSTOR_SHADER", &impostor_shader_source(false));
        for draw in [SPHERE_DRAW, CYLINDER_DRAW, CYLINDER_OVERLAY_DRAW] {
            let ep = module
                .entry_points
                .iter()
                .find(|ep| ep.name == draw.vertex_entry)
                .unwrap();
            let mut inputs: Vec<(u32, naga::TypeInner)> = ep
                .function
                .arguments
                .iter()
                .filter_map(|arg| match arg.binding {
                    Some(naga::Binding::Location { location, .. }) => {
                        Some((location, module.types[arg.ty].inner.clone()))
                    }
                    _ => None,
                })
                .collect();
            inputs.sort_by_key(|(location, _)| *location);
            assert_eq!(inputs.len(), draw.attributes.len(), "{}", draw.vertex_entry);
            for ((location, inner), attribute) in inputs.iter().zip(draw.attributes) {
                assert_eq!(*location, attribute.shader_location);
                let expected = match attribute.format {
                    wgpu::VertexFormat::Float32 => naga::TypeInner::Scalar(naga::Scalar::F32),
                    wgpu::VertexFormat::Uint32 => naga::TypeInner::Scalar(naga::Scalar::U32),
                    wgpu::VertexFormat::Float32x3 => naga::TypeInner::Vector {
                        size: naga::VectorSize::Tri,
                        scalar: naga::Scalar::F32,
                    },
                    wgpu::VertexFormat::Float32x4 => naga::TypeInner::Vector {
                        size: naga::VectorSize::Quad,
                        scalar: naga::Scalar::F32,
                    },
                    other => panic!("unexpected format {other:?}"),
                };
                assert_eq!(
                    *inner, expected,
                    "{} location {location}",
                    draw.vertex_entry
                );
            }
            // The attributes fit inside the stride.
            let end = draw
                .attributes
                .iter()
                .map(|a| a.offset + a.format.size())
                .max()
                .unwrap();
            assert!(end <= draw.stride, "{}", draw.vertex_entry);
        }
        assert_eq!(
            SPHERE_DRAW.stride,
            std::mem::size_of::<CircleInstance>() as u64
        );
        assert_eq!(
            CYLINDER_DRAW.stride,
            std::mem::size_of::<CylinderInstance>() as u64
        );
    }

    /// Every shader binds the same uniform buffer at group 0, so every WGSL
    /// `Uniforms` must have the Rust struct's size, and the outline colour,
    /// width and eye must sit where the Rust struct puts them.
    #[test]
    fn every_wgsl_uniforms_struct_matches_the_rust_layout() {
        let rust_size = std::mem::size_of::<Uniforms>() as u32;
        let offsets = [
            (
                "outline_color",
                std::mem::offset_of!(Uniforms, outline_color),
            ),
            ("outline_px", std::mem::offset_of!(Uniforms, outline_px)),
            ("eye", std::mem::offset_of!(Uniforms, eye)),
            ("eye_clip", std::mem::offset_of!(Uniforms, eye_clip)),
            ("focal", std::mem::offset_of!(Uniforms, focal)),
            (
                "camera_forward",
                std::mem::offset_of!(Uniforms, camera_forward),
            ),
        ];

        for (name, src) in all_shaders() {
            let module = validate(name, &src);
            let mut layouter = naga::proc::Layouter::default();
            layouter
                .update(module.to_ctx())
                .unwrap_or_else(|e| panic!("{name}: layout failed: {e:?}"));

            let (handle, ty) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some("Uniforms"))
                .unwrap_or_else(|| panic!("{name} declares no Uniforms struct"));
            assert_eq!(layouter[handle].size, rust_size, "{name}: Uniforms size");

            let naga::TypeInner::Struct { members, .. } = &ty.inner else {
                panic!("{name}: Uniforms is not a struct");
            };
            for (field, offset) in offsets {
                let member = members
                    .iter()
                    .find(|m| m.name.as_deref() == Some(field))
                    .unwrap_or_else(|| panic!("{name}: Uniforms has no {field}"));
                assert_eq!(member.offset, offset as u32, "{name}: {field} offset");
            }
        }
    }
}
