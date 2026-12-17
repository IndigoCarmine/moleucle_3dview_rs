// Pass 1: ray-traced sphere and cylinder impostors writing only the
// primitive id (index + 1) and the exact depth. Everything the stylisation
// needs is recomputed analytically from the id in the composite pass.

struct GOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) prim: u32,
};

struct GFrag {
    @location(0) id: u32,
    @builtin(frag_depth) depth: f32,
};

const QUAD: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
);

fn degenerate() -> GOut {
    var out: GOut;
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.prim = 0u;
    return out;
}

@vertex
fn vs_sphere(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GOut {
    let p = prims[ii];
    let c = p.p0.xyz;
    let rad = p.p0.w;
    var facing: vec3<f32>;
    var half_size: f32;
    if is_perspective() {
        let to_eye = frame.eye.xyz - c;
        let d = length(to_eye);
        if d <= rad * 1.001 {
            return degenerate();
        }
        facing = to_eye / d;
        // The tangent cone from the eye meets the plane through the centre
        // at this distance from it.
        half_size = rad * d / sqrt(d * d - rad * rad);
    } else {
        facing = -frame.fwd.xyz;
        half_size = rad;
    }
    var side = cross(frame.up.xyz, facing);
    if dot(side, side) < 1e-8 {
        side = cross(frame.right.xyz, facing);
    }
    side = normalize(side);
    let upv = cross(facing, side);
    let corner = QUAD[vi];
    let world = c + (side * corner.x + upv * corner.y) * half_size * 1.03;
    var out: GOut;
    out.pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.prim = ii;
    return out;
}

const CUBE: array<vec3<f32>, 8> = array<vec3<f32>, 8>(
    vec3<f32>(-1.0, -1.0, -1.0),
    vec3<f32>(1.0, -1.0, -1.0),
    vec3<f32>(1.0, 1.0, -1.0),
    vec3<f32>(-1.0, 1.0, -1.0),
    vec3<f32>(-1.0, -1.0, 1.0),
    vec3<f32>(1.0, -1.0, 1.0),
    vec3<f32>(1.0, 1.0, 1.0),
    vec3<f32>(-1.0, 1.0, 1.0),
);

const CUBE_INDEX: array<u32, 36> = array<u32, 36>(
    0u, 1u, 2u, 0u, 2u, 3u,
    4u, 6u, 5u, 4u, 7u, 6u,
    0u, 4u, 5u, 0u, 5u, 1u,
    3u, 2u, 6u, 3u, 6u, 7u,
    0u, 3u, 7u, 0u, 7u, 4u,
    1u, 5u, 6u, 1u, 6u, 2u,
);

@vertex
fn vs_cylinder(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GOut {
    let index = ii + frame.counts.y;
    let p = prims[index];
    let a = p.p0.xyz;
    let b = p.p1.xyz;
    let rad = p.p0.w;
    let axis = b - a;
    let len = length(axis);
    if len < 1e-9 {
        return degenerate();
    }
    let u = axis / len;
    var helper = vec3<f32>(0.0, 0.0, 1.0);
    if abs(u.z) > 0.9 {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    let v = normalize(cross(u, helper));
    let w = cross(u, v);
    let corner = CUBE[CUBE_INDEX[vi]];
    let mid = 0.5 * (a + b);
    let world = mid + u * corner.x * (0.5 * len + rad * 0.05) + (v * corner.y + w * corner.z) * rad * 1.02;
    var out: GOut;
    out.pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.prim = index;
    return out;
}

fn finish(prim: u32, frag_xy: vec2<f32>) -> GFrag {
    let p = prims[prim];
    let ray = pixel_ray(frag_xy);
    let t = hit_prim(ray, p);
    if t <= 0.0 {
        discard;
    }
    let x = ray.o + ray.d * t;
    let clip = frame.view_proj * vec4<f32>(x, 1.0);
    var out: GFrag;
    out.id = prim + 1u;
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return out;
}

@fragment
fn fs_prim(in: GOut) -> GFrag {
    return finish(in.prim, in.pos.xy);
}
