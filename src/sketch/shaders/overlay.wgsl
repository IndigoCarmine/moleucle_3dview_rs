// Pass 3: overlays (selection highlights, helper spheres, meshes) drawn as
// flat translucent marker colour over the drawing, depth-tested against the
// molecule. Output is premultiplied.

struct OvSphereOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) center_radius: vec4<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
};

struct OvFrag {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

fn flat_shade(color: vec4<f32>, n: vec3<f32>, v: vec3<f32>) -> vec4<f32> {
    let ndl = dot(n, frame.light.xyz);
    let k = 0.82 + 0.18 * clamp(ndl, 0.0, 1.0);
    let rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0);
    let rgb = color.rgb * k * (1.0 - 0.35 * rim);
    let a = clamp(color.a, 0.0, 1.0);
    return vec4<f32>(rgb * a, a);
}

@vertex
fn vs_ov_sphere(
    @builtin(vertex_index) vi: u32,
    @location(0) center_radius: vec4<f32>,
    @location(1) color: vec4<f32>,
) -> OvSphereOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
    );
    let c = center_radius.xyz;
    let rad = center_radius.w;
    var facing = -frame.fwd.xyz;
    var half_size = rad;
    if is_perspective() {
        let to_eye = frame.eye.xyz - c;
        let d = max(length(to_eye), rad * 1.001);
        facing = to_eye / d;
        half_size = rad * d / sqrt(max(d * d - rad * rad, 1e-12));
    }
    var side = cross(frame.up.xyz, facing);
    if dot(side, side) < 1e-8 {
        side = cross(frame.right.xyz, facing);
    }
    side = normalize(side);
    let upv = cross(facing, side);
    let corner = quad[vi];
    let world = c + (side * corner.x + upv * corner.y) * half_size * 1.03;
    var out: OvSphereOut;
    out.pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.center_radius = center_radius;
    out.color = color;
    return out;
}

@fragment
fn fs_ov_sphere(in: OvSphereOut) -> OvFrag {
    let ray = pixel_ray(in.pos.xy);
    let t = hit_sphere(ray, in.center_radius.xyz, in.center_radius.w);
    if t <= 0.0 {
        discard;
    }
    let x = ray.o + ray.d * t;
    let n = normalize(x - in.center_radius.xyz);
    let clip = frame.view_proj * vec4<f32>(x, 1.0);
    var out: OvFrag;
    out.color = flat_shade(in.color, n, -ray.d);
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return out;
}

struct OvMeshOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) world: vec3<f32>,
};

@vertex
fn vs_ov_mesh(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
) -> OvMeshOut {
    var out: OvMeshOut;
    out.pos = frame.view_proj * vec4<f32>(position, 1.0);
    out.normal = normal;
    out.color = color;
    out.world = position;
    return out;
}

@fragment
fn fs_ov_mesh(in: OvMeshOut) -> @location(0) vec4<f32> {
    var v = -frame.fwd.xyz;
    if is_perspective() {
        v = normalize(frame.eye.xyz - in.world);
    }
    var n = normalize(in.normal);
    if dot(n, v) < 0.0 {
        n = -n;
    }
    return flat_shade(in.color, n, v);
}
