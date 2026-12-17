// Ray-traced capsule / sphere impostors for the schematic renderer.
//
// Each instance is a capsule (segment a-b swept by `radius`); a == b gives a
// sphere. The vertex stage draws the capsule's oriented bounding box (36
// vertices, no vertex buffer); the fragment stage intersects the view ray
// with the exact capsule, discards misses and writes the true surface depth,
// so impostors interpenetrate correctly with each other.
//
// Two entry-point pairs share this file:
// - vs_body / fs_body: the shaded primitive.
// - vs_halo / fs_halo: the same capsule grown by `halo_px` pixels, written
//   as transparent "background" and pushed back in depth. Drawn first, it
//   punches a clean gap between a primitive and anything well behind it — the
//   white separation lines of an editorial illustration.

struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    // xyz: world-space direction towards the light; w: shading amount 0..1.
    light: vec4<f32>,
    // x: world size of one target pixel per unit of clip w,
    // y: halo width (target px), z: outline width (target px),
    // w: how far a halo is pushed back, in multiples of its radius.
    params: vec4<f32>,
    // rgb: linear outline colour.
    outline_color: vec4<f32>,
    // xy: target size in pixels.
    viewport: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uni: Uniforms;

struct Instance {
    // xyz: end a, w: radius.
    @location(0) a_radius: vec4<f32>,
    // xyz: end b.
    @location(1) b_pad: vec4<f32>,
    // Linear RGB, alpha.
    @location(2) color: vec4<f32>,
};

struct VOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) a: vec3<f32>,
    @location(1) @interpolate(flat) b: vec3<f32>,
    // Radius the fragment stage intersects (grown for the halo).
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) color: vec4<f32>,
    // The primitive's own radius.
    @location(4) @interpolate(flat) body_radius: f32,
};

struct FOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

// Corner `i` of a 12-triangle cube, outward counter-clockwise in a
// right-handed frame.
fn cube_corner(i: u32) -> vec3<f32> {
    var idx = array<u32, 36>(
        0u, 4u, 6u, 0u, 6u, 2u,
        1u, 3u, 7u, 1u, 7u, 5u,
        0u, 1u, 5u, 0u, 5u, 4u,
        2u, 6u, 7u, 2u, 7u, 3u,
        0u, 2u, 3u, 0u, 3u, 1u,
        4u, 5u, 7u, 4u, 7u, 6u,
    );
    let c = idx[i];
    return vec3<f32>(
        select(-1.0, 1.0, (c & 1u) != 0u),
        select(-1.0, 1.0, (c & 2u) != 0u),
        select(-1.0, 1.0, (c & 4u) != 0u),
    );
}

fn box_vertex(vi: u32, a: vec3<f32>, b: vec3<f32>, r: f32) -> vec4<f32> {
    let axis = b - a;
    let len = length(axis);
    var u = vec3<f32>(1.0, 0.0, 0.0);
    if (len > 1e-6) {
        u = axis / len;
    }
    var helper = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(u.y) > 0.9) {
        helper = vec3<f32>(0.0, 0.0, 1.0);
    }
    let v = normalize(cross(helper, u));
    let w = cross(u, v);
    let c = cube_corner(vi);
    // A hair of slack so rasterisation never clips the true silhouette.
    let rr = r * 1.02;
    let mid = (a + b) * 0.5;
    let p = mid + u * (c.x * (len * 0.5 + rr)) + v * (c.y * rr) + w * (c.z * rr);
    return uni.view_proj * vec4<f32>(p, 1.0);
}

@vertex
fn vs_body(@builtin(vertex_index) vi: u32, inst: Instance) -> VOut {
    var out: VOut;
    let r = inst.a_radius.w;
    out.position = box_vertex(vi, inst.a_radius.xyz, inst.b_pad.xyz, r);
    out.a = inst.a_radius.xyz;
    out.b = inst.b_pad.xyz;
    out.radius = r;
    out.body_radius = r;
    out.color = inst.color;
    return out;
}

@vertex
fn vs_halo(@builtin(vertex_index) vi: u32, inst: Instance) -> VOut {
    var out: VOut;
    let a = inst.a_radius.xyz;
    let b = inst.b_pad.xyz;
    let w = max((uni.view_proj * vec4<f32>((a + b) * 0.5, 1.0)).w, 1e-4);
    let r = inst.a_radius.w + uni.params.y * uni.params.x * w;
    out.position = box_vertex(vi, a, b, r);
    out.a = a;
    out.b = b;
    out.radius = r;
    out.body_radius = inst.a_radius.w;
    out.color = inst.color;
    return out;
}

struct Ray {
    origin: vec3<f32>,
    dir: vec3<f32>,
};

// The view ray through this fragment, from the inverse view-projection so
// any projection (and a cropped export region) works.
fn view_ray(frag: vec4<f32>) -> Ray {
    let ndc = vec2<f32>(
        frag.x / uni.viewport.x * 2.0 - 1.0,
        1.0 - frag.y / uni.viewport.y * 2.0,
    );
    let near = uni.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let far = uni.inv_view_proj * vec4<f32>(ndc, 0.5, 1.0);
    let o = near.xyz / near.w;
    var r: Ray;
    r.origin = o;
    r.dir = normalize(far.xyz / far.w - o);
    return r;
}

// Distance along `rd` to the capsule pa-pb of radius r, or -1 on a miss.
// (Inigo Quilez's ray-capsule test, with a sphere special case.)
fn hit_capsule(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, r: f32) -> f32 {
    let ba = pb - pa;
    let oa = ro - pa;
    let baba = dot(ba, ba);
    if (baba > 1e-10) {
        let bard = dot(ba, rd);
        let baoa = dot(ba, oa);
        let rdoa = dot(rd, oa);
        let oaoa = dot(oa, oa);
        let a = baba - bard * bard;
        let b = baba * rdoa - baoa * bard;
        let c = baba * oaoa - baoa * baoa - r * r * baba;
        let h = b * b - a * c;
        if (h >= 0.0 && a > 1e-10) {
            let t = (-b - sqrt(h)) / a;
            let y = baoa + t * bard;
            if (y > 0.0 && y < baba) {
                return t;
            }
            // Hit the cylinder's infinite extension: try the nearer cap.
            var oc = oa;
            if (y >= baba) {
                oc = ro - pb;
            }
            let bb = dot(rd, oc);
            let cc = dot(oc, oc) - r * r;
            let hh = bb * bb - cc;
            if (hh > 0.0) {
                return -bb - sqrt(hh);
            }
            return -1.0;
        }
        if (a <= 1e-10) {
            // Looking straight down the axis: the nearer cap is what shows.
            var oc = oa;
            if (dot(ba, rd) < 0.0) {
                oc = ro - pb;
            }
            let bb = dot(rd, oc);
            let cc = dot(oc, oc) - r * r;
            let hh = bb * bb - cc;
            if (hh > 0.0) {
                return -bb - sqrt(hh);
            }
        }
        return -1.0;
    }
    let b = dot(oa, rd);
    let c = dot(oa, oa) - r * r;
    let h = b * b - c;
    if (h < 0.0) {
        return -1.0;
    }
    return -b - sqrt(h);
}

fn capsule_normal(p: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>) -> vec3<f32> {
    let ba = pb - pa;
    let pap = p - pa;
    let baba = dot(ba, ba);
    var h = 0.0;
    if (baba > 1e-10) {
        h = clamp(dot(pap, ba) / baba, 0.0, 1.0);
    }
    return normalize(pap - ba * h);
}

// Shortest distance between the (infinite) view ray and the segment pa-pb.
fn ray_segment_distance(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>) -> f32 {
    let ba = pb - pa;
    let baba = dot(ba, ba);
    let w0 = pa - ro;
    var s = 0.0;
    if (baba > 1e-10) {
        let b = dot(ba, rd);
        let d = dot(ba, w0);
        let e = dot(rd, w0);
        let denom = baba - b * b;
        if (denom > 1e-10) {
            s = clamp((b * e - d) / denom, 0.0, 1.0);
        }
    }
    let q = pa + ba * s;
    let t = dot(q - ro, rd);
    return length(q - (ro + rd * t));
}

struct Hit {
    t: f32,
    origin: vec3<f32>,
    dir: vec3<f32>,
};

// Intersect this fragment's ray with the capsule. The ray origin is moved up
// to the capsule first so the quadratic stays well conditioned however far
// the camera is.
fn trace(frag: vec4<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> Hit {
    let ray = view_ray(frag);
    let mid = (a + b) * 0.5;
    let reach = length(b - a) * 0.5 + r;
    let t0 = max(dot(mid - ray.origin, ray.dir) - reach * 2.0, 0.0);
    let ro = ray.origin + ray.dir * t0;
    var hit: Hit;
    hit.origin = ro;
    hit.dir = ray.dir;
    hit.t = hit_capsule(ro, ray.dir, a, b, r);
    return hit;
}

fn depth_of(p: vec3<f32>) -> f32 {
    let clip = uni.view_proj * vec4<f32>(p, 1.0);
    return clamp(clip.z / clip.w, 0.0, 1.0);
}

@fragment
fn fs_body(in: VOut) -> FOut {
    let hit = trace(in.position, in.a, in.b, in.radius);
    if (hit.t < 0.0) {
        discard;
    }
    let p = hit.origin + hit.dir * hit.t;
    let n = capsule_normal(p, in.a, in.b);

    // Soft, mostly flat shading: a wrapped Lambert term from the upper left
    // plus a faint darkening towards the silhouette. No specular.
    let shading = uni.light.w;
    let wrap = clamp((dot(n, uni.light.xyz) + 0.55) / 1.55, 0.0, 1.0);
    let facing = clamp(dot(n, -hit.dir), 0.0, 1.0);
    let edge = 1.0 - facing;
    let k = 1.0 + shading * (0.30 * wrap - 0.17 - 0.16 * edge * edge * edge);
    var color = in.color.rgb * k;

    // Optional outline: a band of constant pixel width inside the silhouette.
    let outline_px = uni.params.z;
    if (outline_px > 0.0) {
        let w = max((uni.view_proj * vec4<f32>(p, 1.0)).w, 1e-6);
        let px = uni.params.x * w;
        let inside_px = (in.radius - ray_segment_distance(hit.origin, hit.dir, in.a, in.b)) / px;
        let t = 1.0 - smoothstep(outline_px - 0.75, outline_px + 0.75, inside_px);
        color = mix(color, uni.outline_color.rgb, t);
    }

    var out: FOut;
    out.color = vec4<f32>(color * in.color.a, in.color.a);
    out.depth = depth_of(p);
    return out;
}

@fragment
fn fs_halo(in: VOut) -> FOut {
    let hit = trace(in.position, in.a, in.b, in.radius);
    if (hit.t < 0.0) {
        discard;
    }
    // Push the halo back so it only hides what lies clearly behind this
    // primitive, never its own neighbours along a chain.
    let back = in.radius * uni.params.w;
    let p = hit.origin + hit.dir * (hit.t + back);
    var out: FOut;
    out.color = vec4<f32>(0.0);
    out.depth = depth_of(p);
    return out;
}
