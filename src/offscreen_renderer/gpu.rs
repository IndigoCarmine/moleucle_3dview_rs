use egui_wgpu::wgpu;
use wgpu::util::DeviceExt;

use super::render_styles::circles::CircleInstance;
use super::{
    AtomCrossInstance, BondInstance, BondLineInstance, BondMeshVertex, CircleQuadVertex,
    RenderMesh, Uniforms, Vertex, DEFAULT_BOND_CYLINDER_SIDES,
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
    pub(super) pipeline: PipelineSet,
    pub(super) additional_pipeline: PipelineSet,
    pub(super) wire_pipeline: PipelineSet,
    /// Instanced line pipelines for the `Wireframe` style: one bond expands
    /// into two half-coloured segments, one unbonded atom into a cross.
    pub(super) bond_line_pipeline: PipelineSet,
    pub(super) atom_cross_pipeline: PipelineSet,
    /// Sphere impostors. Draws the molecule's atoms in the `Circles` style and
    /// the large-molecule fallback, and every overlay sphere impostor.
    pub(super) circles_pipeline: PipelineSet,
    /// `circles_pipeline` with `fs_outlined`: the molecule's own `Circles`
    /// atoms while a sphere outline is set. Never used for overlays.
    pub(super) circles_outlined_pipeline: PipelineSet,
    pub(super) bond_pipeline: PipelineSet,
    /// Inverted-hull outline of the molecule's baked `BallStick`/`BallOnly`
    /// mesh: `MESH_SHADER`'s `vs_outline`/`fs_outline` over the same vertex
    /// buffer, front faces culled. Opaque only, so there is no
    /// `no_depth_write` variant.
    pub(super) mesh_outline_pipeline: wgpu::RenderPipeline,
    /// Inverted-hull outline of the instanced bonds of the large-molecule
    /// `BallStick` fallback: `BOND_SHADER`'s `vs_outline`/`fs_outline`.
    pub(super) bond_outline_pipeline: wgpu::RenderPipeline,
    pub(super) uniform_buffer: wgpu::Buffer,
    pub(super) uniform_bind_group: wgpu::BindGroup,
    /// Per-periodic-image translations, one aligned slot each, read through a
    /// dynamic offset. See [`super::OffscreenRenderer::upload_image_translations`].
    pub(super) image_buffer: wgpu::Buffer,
    pub(super) image_bind_group: wgpu::BindGroup,
    /// Distance between image slots, i.e. the device's minimum uniform binding
    /// alignment.
    pub(super) image_stride: u32,
    pub(super) vertex_buffer: Option<wgpu::Buffer>,
    pub(super) vertex_count: u32,
    /// Allocated byte capacity of `vertex_buffer`, so equal-size mesh rebuilds
    /// (e.g. trajectory frames of a small molecule) reuse it via `write_buffer`.
    pub(super) vertex_capacity: usize,
    pub(super) circles_quad_buffer: wgpu::Buffer,
    pub(super) circles_instance_buffer: Option<wgpu::Buffer>,
    pub(super) circles_instance_count: u32,
    /// Allocated byte capacity of `circles_instance_buffer`, so trajectory
    /// frames of equal size reuse it via `write_buffer` instead of reallocating.
    pub(super) circles_instance_capacity: usize,
    /// Unit cylinder mesh (non-indexed triangle list) shared by every bond.
    pub(super) bond_mesh_buffer: wgpu::Buffer,
    pub(super) bond_mesh_vertex_count: u32,
    pub(super) bond_line_buffer: Option<wgpu::Buffer>,
    pub(super) bond_line_count: u32,
    pub(super) bond_line_capacity: usize,
    pub(super) atom_cross_buffer: Option<wgpu::Buffer>,
    pub(super) atom_cross_count: u32,
    pub(super) atom_cross_capacity: usize,
    pub(super) bond_instance_buffer: Option<wgpu::Buffer>,
    pub(super) bond_instance_count: u32,
    pub(super) bond_instance_capacity: usize,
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
        *buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        }));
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
                min_binding_size: wgpu::BufferSize::new(
                    std::mem::size_of::<ImageUniform>() as u64
                ),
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

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-shader"),
        source: wgpu::ShaderSource::Wgsl(mesh_shader_source().into()),
    });

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("offscreen-layout"),
        bind_group_layouts: &[Some(&uniform_layout), Some(&image_layout)],
        immediate_size: 0,
    });

    let pipeline = pipeline_set("offscreen-pipeline", |label, depth_write| {
        create_triangle_pipeline(device, &layout, &shader, label, depth_write, MESH_SURFACE)
    });
    let additional_pipeline =
        pipeline_set("offscreen-additional-pipeline", |label, depth_write| {
            create_triangle_pipeline(device, &layout, &shader, label, depth_write, MESH_SURFACE)
        });
    let mesh_outline_pipeline = create_triangle_pipeline(
        device,
        &layout,
        &shader,
        "offscreen-mesh-outline-pipeline",
        true,
        MESH_OUTLINE_HULL,
    );

    let wire_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-wire-shader"),
        source: wgpu::ShaderSource::Wgsl(WIRE_SHADER.into()),
    });

    let wire_pipeline = pipeline_set("offscreen-wire-pipeline", |label, depth_write| {
        create_wire_pipeline(device, &layout, &wire_shader, label, depth_write)
    });

    let line_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-line-shader"),
        source: wgpu::ShaderSource::Wgsl(LINE_SHADER.into()),
    });
    let bond_line_pipeline = pipeline_set("offscreen-bond-line-pipeline", |label, depth_write| {
        create_line_pipeline(
            device,
            &layout,
            &line_shader,
            label,
            depth_write,
            "vs_bond",
            std::mem::size_of::<BondLineInstance>() as u64,
            &BOND_LINE_ATTRIBUTES,
        )
    });
    let atom_cross_pipeline =
        pipeline_set("offscreen-atom-cross-pipeline", |label, depth_write| {
            create_line_pipeline(
                device,
                &layout,
                &line_shader,
                label,
                depth_write,
                "vs_cross",
                std::mem::size_of::<AtomCrossInstance>() as u64,
                &ATOM_CROSS_ATTRIBUTES,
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
        CircleQuadVertex { corner: [-1.0, -1.0] },
        CircleQuadVertex { corner: [1.0, -1.0] },
        CircleQuadVertex { corner: [1.0, 1.0] },
        CircleQuadVertex { corner: [-1.0, -1.0] },
        CircleQuadVertex { corner: [1.0, 1.0] },
        CircleQuadVertex { corner: [-1.0, 1.0] },
    ];
    let circles_quad_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("offscreen-circles-quad-buffer"),
        contents: bytemuck::cast_slice(&circles_quad_vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });

    let bond_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("offscreen-bond-shader"),
        source: wgpu::ShaderSource::Wgsl(bond_shader_source().into()),
    });
    let bond_pipeline = pipeline_set("offscreen-bond-pipeline", |label, depth_write| {
        create_bond_pipeline(
            device,
            &layout,
            &bond_shader,
            label,
            depth_write,
            BOND_SURFACE,
        )
    });
    let bond_outline_pipeline = create_bond_pipeline(
        device,
        &layout,
        &bond_shader,
        "offscreen-bond-outline-pipeline",
        true,
        BOND_OUTLINE_HULL,
    );
    // Expand the indexed unit cylinder into a non-indexed triangle list, the
    // shared geometry every bond instance is drawn with.
    let cylinder = RenderMesh::new_cylinder_open_ended(1.0, 1.0, DEFAULT_BOND_CYLINDER_SIDES);
    let bond_mesh_vertices: Vec<BondMeshVertex> = cylinder
        .indices
        .iter()
        .map(|&idx| {
            let v = cylinder.vertices[idx];
            BondMeshVertex {
                position: v.position,
                normal: v.normal,
            }
        })
        .collect();
    let bond_mesh_vertex_count = bond_mesh_vertices.len() as u32;
    let bond_mesh_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("offscreen-bond-mesh-buffer"),
        contents: bytemuck::cast_slice(&bond_mesh_vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });

    GpuResources {
        pipeline,
        additional_pipeline,
        wire_pipeline,
        bond_line_pipeline,
        atom_cross_pipeline,
        circles_pipeline,
        circles_outlined_pipeline,
        bond_pipeline,
        mesh_outline_pipeline,
        bond_outline_pipeline,
        uniform_buffer,
        uniform_bind_group,
        image_buffer,
        image_bind_group,
        image_stride,
        vertex_buffer: None,
        vertex_count: 0,
        vertex_capacity: 0,
        circles_quad_buffer,
        circles_instance_buffer: None,
        circles_instance_count: 0,
        circles_instance_capacity: 0,
        bond_mesh_buffer,
        bond_mesh_vertex_count,
        bond_line_buffer: None,
        bond_line_count: 0,
        bond_line_capacity: 0,
        atom_cross_buffer: None,
        atom_cross_count: 0,
        atom_cross_capacity: 0,
        bond_instance_buffer: None,
        bond_instance_count: 0,
        bond_instance_capacity: 0,
    }
}

/// Entry points and face culling of one pipeline over a given geometry layout.
///
/// The surface and the outline hull of the same geometry differ only in
/// these: the hull runs `vs_outline`/`fs_outline` and culls the faces the
/// surface keeps, so only the back faces are pushed out around it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DrawVariant {
    pub(super) vertex_entry: &'static str,
    pub(super) fragment_entry: &'static str,
    pub(super) cull_mode: Option<wgpu::Face>,
}

/// The lit `BallStick`/`BallOnly` mesh (and every mesh overlay): front faces.
pub(super) const MESH_SURFACE: DrawVariant = DrawVariant {
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    cull_mode: Some(wgpu::Face::Back),
};

/// The mesh's inverted-hull outline: the faces [`MESH_SURFACE`] culls.
pub(super) const MESH_OUTLINE_HULL: DrawVariant = DrawVariant {
    vertex_entry: "vs_outline",
    fragment_entry: "fs_outline",
    cull_mode: Some(wgpu::Face::Front),
};

/// The instanced bond cylinders of the `BallStick` fallback. Not culled, so
/// they stay visible from inside the open tube.
pub(super) const BOND_SURFACE: DrawVariant = DrawVariant {
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    cull_mode: None,
};

/// The instanced bonds' inverted-hull outline.
///
/// `BOND_SHADER` places the unit cylinder with the basis
/// `(right, axis, forward)`, `forward = cross(axis, right)`, whose determinant
/// is -1: a mirror. The same index order that faces outward through
/// [`MESH_SURFACE`]'s rotation-only transform therefore faces *inward* here,
/// so the back faces (those facing away from the camera) are the ones wgpu
/// calls front-facing, and the hull culls `Back`.
pub(super) const BOND_OUTLINE_HULL: DrawVariant = DrawVariant {
    vertex_entry: "vs_outline",
    fragment_entry: "fs_outline",
    cull_mode: Some(wgpu::Face::Back),
};

fn create_triangle_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    depth_write: bool,
    variant: DrawVariant,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(variant.vertex_entry),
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
            entry_point: Some(variant.fragment_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: variant.cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(depth_stencil_state(depth_write)),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_wire_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    depth_write: bool,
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
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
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

/// A `LineList` pipeline whose every vertex comes from an instance plus
/// `@builtin(vertex_index)` — no per-vertex buffer at all. Both `Wireframe`
/// pipelines share this shape and differ only in entry point and instance
/// layout.
#[allow(clippy::too_many_arguments)]
fn create_line_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    depth_write: bool,
    entry_point: &str,
    instance_stride: u64,
    attributes: &[wgpu::VertexAttribute],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(entry_point),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: instance_stride,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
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

/// The sphere impostor pipeline, with `fragment_entry` choosing between the
/// plain (`fs_main`) and outlined (`fs_outlined`) shading.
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
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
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

fn create_bond_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    depth_write: bool,
    variant: DrawVariant,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(variant.vertex_entry),
            buffers: &[
                // Per-vertex unit cylinder geometry.
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<BondMeshVertex>() as u64,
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
                    ],
                }),
                // Per-bond instance data: mid, radius, axis, length, color.
                Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<BondInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 2,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32,
                            offset: std::mem::size_of::<[f32; 3]>() as u64,
                            shader_location: 3,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: std::mem::size_of::<[f32; 4]>() as u64,
                            shader_location: 4,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32,
                            offset: std::mem::size_of::<[f32; 7]>() as u64,
                            shader_location: 5,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: std::mem::size_of::<[f32; 8]>() as u64,
                            shader_location: 6,
                        },
                    ],
                }),
            ],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(variant.fragment_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            // See BOND_SURFACE / BOND_OUTLINE_HULL.
            cull_mode: variant.cull_mode,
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
    format!("{shader}
{}", crate::lighting::wgsl())
}

/// WGSL shared by the inverted-hull outline entry points of [`MESH_SHADER`]
/// and [`BOND_SHADER`], appended to both. Expects their `uniforms`.
const OUTLINE_HULL_WGSL: &str = r#"
// Push a hull vertex out of the silhouette by uniforms.outline_px pixels.
//
// clip is the vertex's clip-space position and clip_normal its normal through
// the same matrix (w = 0). The vertex moves along the normal's on-screen
// direction: the derivative of its NDC position as it slides along the
// normal, d(xy / w) = (n.xy * w - xy * n.w) / w^2, whose direction does not
// need the positive 1 / w^2. Measured in pixels, so the width is the same in
// every direction whatever the aspect ratio, and multiplied back by w, so it
// survives the perspective divide unchanged at any depth or zoom. Depth is
// left alone: the hull keeps the depth of the back faces it came from, behind
// the object's own front surface, so it only shows outside the silhouette.
fn extrude_outline(clip: vec4<f32>, clip_normal: vec4<f32>) -> vec4<f32> {
    let half_viewport = uniforms.viewport * 0.5;
    let dir_px = (clip_normal.xy * clip.w - clip.xy * clip_normal.w) * half_viewport;
    let len = length(dir_px);
    // A normal pointing straight along the view ray has no on-screen
    // direction (such a vertex is deep inside the silhouette anyway), and a
    // vertex behind the camera is clipped: leave both where they are.
    if (len <= 0.0 || clip.w <= 0.0) {
        return clip;
    }
    let offset_ndc = dir_px / len * uniforms.outline_px / half_viewport;
    return vec4<f32>(clip.xy + offset_ndc * clip.w, clip.z, clip.w);
}

@fragment
fn fs_outline() -> @location(0) vec4<f32> {
    return vec4<f32>(uniforms.outline_color.rgb, 1.0);
}
"#;

/// [`MESH_SHADER`], lit, with the outline hull helpers it calls.
fn mesh_shader_source() -> String {
    format!("{}{OUTLINE_HULL_WGSL}", lit(MESH_SHADER))
}

/// [`BOND_SHADER`], lit, with the outline hull helpers it calls.
fn bond_shader_source() -> String {
    format!("{}{OUTLINE_HULL_WGSL}", lit(BOND_SHADER))
}

const MESH_SHADER: &str = r#"
struct VSOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    focal: f32,
    outline_px: f32,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_forward: vec4<f32>,
    outline_color: vec4<f32>,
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

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
) -> VSOut {
    var out: VSOut;
    let clip = uniforms.view_proj * vec4<f32>(position + image.translation, 1.0);
    out.position = clip;
    out.color = color;
    out.normal = normal;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    // Lit in view space (see `src/lighting.rs`), so the side facing the camera
    // is the lit side however the model is turned. This used to blend almost
    // every fragment (all but the nearest few percent of the depth range)
    // towards a tone from the *world* z of the normal, which left the
    // camera-facing side of every ball dark from half the orbits, the default
    // view among them.
    let lit = light_shade(in.color.rgb, light_view_normal(in.normal));
    return vec4<f32>(lit, in.color.a);
}

// Inverted-hull outline: the same vertices, drawn with the faces vs_main's
// pipeline culls and pushed out of the silhouette (see OUTLINE_HULL_WGSL).
@vertex
fn vs_outline(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
) -> @builtin(position) vec4<f32> {
    let clip = uniforms.view_proj * vec4<f32>(position + image.translation, 1.0);
    let clip_normal = uniforms.view_proj * vec4<f32>(normal, 0.0);
    return extrude_outline(clip, clip_normal);
}
"#;

const WIRE_SHADER: &str = r#"
struct VSOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    focal: f32,
    _pad: f32,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_forward: vec4<f32>,
    outline_color: vec4<f32>,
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
"#;

const LINE_SHADER: &str = r#"
struct VSOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    focal: f32,
    _pad: f32,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_forward: vec4<f32>,
    outline_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct ImageUniform {
    translation: vec3<f32>,
};

@group(1) @binding(0)
var<uniform> image: ImageUniform;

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
"#;

const CIRCLES_SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    focal: f32,
    // Rim width in pixels for fs_outlined (padding to every other shader).
    outline_px: f32,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_forward: vec4<f32>,
    outline_color: vec4<f32>,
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
"#;

const BOND_SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    focal: f32,
    outline_px: f32,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_forward: vec4<f32>,
    outline_color: vec4<f32>,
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

struct VSOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) mid: vec3<f32>,
    @location(3) radius: f32,
    @location(4) axis: vec3<f32>,
    @location(5) length: f32,
    @location(6) color: vec4<f32>,
) -> VSOut {
    // Orthonormal basis perpendicular to the (unit) cylinder axis.
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(axis.y) > 0.99) {
        up = vec3<f32>(1.0, 0.0, 0.0);
    }
    let right = normalize(cross(up, axis));
    let forward = cross(axis, right);

    // Unit cylinder: position.xz on the circle, position.y in [-0.5, 0.5].
    let world_pos =
        mid
        + right * (position.x * radius)
        + axis * (position.y * length)
        + forward * (position.z * radius);

    // Radial normal lies in the right/forward plane.
    let world_normal =
        normalize(right * normal.x + forward * normal.z);

    var out: VSOut;
    out.position = uniforms.view_proj * vec4<f32>(world_pos + image.translation, 1.0);
    out.color = color;
    out.normal = world_normal;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    // The same camera-following lighting as the atoms (see `src/lighting.rs`).
    let lit = light_shade(in.color.rgb, light_view_normal(in.normal));
    return vec4<f32>(lit, in.color.a);
}

// Inverted-hull outline of the same instances: vs_main's placement, pushed
// out of the silhouette (see OUTLINE_HULL_WGSL). Kept as its own copy of the
// placement rather than shared with vs_main so the plain bonds' code is
// untouched.
@vertex
fn vs_outline(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) mid: vec3<f32>,
    @location(3) radius: f32,
    @location(4) axis: vec3<f32>,
    @location(5) length: f32,
) -> @builtin(position) vec4<f32> {
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(axis.y) > 0.99) {
        up = vec3<f32>(1.0, 0.0, 0.0);
    }
    let right = normalize(cross(up, axis));
    let forward = cross(axis, right);

    let world_pos =
        mid
        + right * (position.x * radius)
        + axis * (position.y * length)
        + forward * (position.z * radius);
    let world_normal = right * normal.x + forward * normal.z;

    let clip = uniforms.view_proj * vec4<f32>(world_pos + image.translation, 1.0);
    let clip_normal = uniforms.view_proj * vec4<f32>(world_normal, 0.0);
    return extrude_outline(clip, clip_normal);
}
"#;

#[cfg(test)]
mod shader_tests {
    use super::*;

    /// Every shader module exactly as `create_gpu_resources` compiles it.
    fn all_shaders() -> [(&'static str, String); 5] {
        [
            ("MESH_SHADER", mesh_shader_source()),
            ("WIRE_SHADER", WIRE_SHADER.to_string()),
            ("LINE_SHADER", LINE_SHADER.to_string()),
            ("CIRCLES_SHADER", lit(CIRCLES_SHADER)),
            ("BOND_SHADER", bond_shader_source()),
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

    /// Every [`DrawVariant`] a mesh or bond pipeline is built with names entry
    /// points its module really has, for the same reason.
    #[test]
    fn mesh_and_bond_draw_variants_name_existing_entry_points() {
        let cases = [
            ("MESH_SHADER", mesh_shader_source(), MESH_SURFACE),
            ("MESH_SHADER", mesh_shader_source(), MESH_OUTLINE_HULL),
            ("BOND_SHADER", bond_shader_source(), BOND_SURFACE),
            ("BOND_SHADER", bond_shader_source(), BOND_OUTLINE_HULL),
        ];
        for (name, src, variant) in cases {
            let module = validate(name, &src);
            let vertex = entry_points(&module, naga::ShaderStage::Vertex);
            let fragment = entry_points(&module, naga::ShaderStage::Fragment);
            assert!(
                vertex.contains(&variant.vertex_entry),
                "{name}: {variant:?} vs {vertex:?}"
            );
            assert!(
                fragment.contains(&variant.fragment_entry),
                "{name}: {variant:?} vs {fragment:?}"
            );
        }
    }

    /// The plain pipelines keep the entry points and culling they always had,
    /// and each hull draws the faces its surface does not.
    #[test]
    fn hull_variants_cull_the_faces_their_surface_keeps() {
        assert_eq!(
            (
                MESH_SURFACE.vertex_entry,
                MESH_SURFACE.fragment_entry,
                MESH_SURFACE.cull_mode
            ),
            ("vs_main", "fs_main", Some(wgpu::Face::Back))
        );
        assert_eq!(
            (
                BOND_SURFACE.vertex_entry,
                BOND_SURFACE.fragment_entry,
                BOND_SURFACE.cull_mode
            ),
            ("vs_main", "fs_main", None)
        );
        assert_eq!(MESH_OUTLINE_HULL.cull_mode, Some(wgpu::Face::Front));
        // The instanced cylinder is placed through a mirror, so its far side
        // has the winding the baked mesh's near side has.
        assert_eq!(BOND_OUTLINE_HULL.cull_mode, Some(wgpu::Face::Back));
        for hull in [MESH_OUTLINE_HULL, BOND_OUTLINE_HULL] {
            assert_eq!(
                (hull.vertex_entry, hull.fragment_entry),
                ("vs_outline", "fs_outline")
            );
        }
    }

    /// Every shader binds the same uniform buffer at group 0, so every WGSL
    /// `Uniforms` must have the Rust struct's size, and the outline colour must
    /// sit where the Rust struct puts it.
    #[test]
    fn every_wgsl_uniforms_struct_matches_the_rust_layout() {
        let rust_size = std::mem::size_of::<Uniforms>() as u32;
        let rust_color_offset = std::mem::offset_of!(Uniforms, outline_color) as u32;
        let rust_width_offset = std::mem::offset_of!(Uniforms, outline_px) as u32;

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
            let color = members
                .iter()
                .find(|m| m.name.as_deref() == Some("outline_color"))
                .unwrap_or_else(|| panic!("{name}: Uniforms has no outline_color"));
            assert_eq!(
                color.offset, rust_color_offset,
                "{name}: outline_color offset"
            );

            // The shaders that draw an outline read its width by name, from
            // the slot the Rust struct writes it to; the rest keep it as
            // padding.
            if matches!(name, "CIRCLES_SHADER" | "MESH_SHADER" | "BOND_SHADER") {
                let width = members
                    .iter()
                    .find(|m| m.name.as_deref() == Some("outline_px"))
                    .unwrap_or_else(|| panic!("{name}: Uniforms has no outline_px"));
                assert_eq!(width.offset, rust_width_offset, "{name}: outline_px offset");
            }
        }
    }
}
