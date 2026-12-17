// Shared by every sketch-renderer shader: the frame uniform, the primitive
// table and the small maths/hash helpers. Prepended to each module's source.

struct Frame {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    // xyz: camera position, w: 1 for a perspective projection, 0 for ortho.
    eye: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // Into the scene.
    fwd: vec4<f32>,
    // World-space direction towards the key light.
    light: vec4<f32>,
    // width, height, 1/width, 1/height of the output target in pixels.
    viewport: vec4<f32>,
    // x: pixels per nm at clip.w == 1, y: pixels per nm at the molecule's
    // focus depth (the global mark scale), z: pixel scale (export
    // magnification), w: style mark spacing in pixels (already scaled).
    scale: vec4<f32>,
    // x: outline width px (scaled, 0 = none), y: tone override (< 0: none),
    // z: molecule opacity, w: outline wobble amount.
    params: vec4<f32>,
    // rgb: paper colour, a: paper texture strength.
    paper: vec4<f32>,
    // Straight RGBA background outside the molecule.
    bg: vec4<f32>,
    // rgb: outline ink, a: outline opacity.
    outline_color: vec4<f32>,
    // x: style, y: sphere count, z: primitive count, w: flags.
    counts: vec4<u32>,
};

// One atom sphere or bond cylinder. 112 bytes.
struct Prim {
    // Sphere: centre, radius. Cylinder: start point, radius.
    p0: vec4<f32>,
    // Cylinder: end point. w: kind (0 sphere, 1 cylinder).
    p1: vec4<f32>,
    // Pigment of the (first half of the) primitive; a: tonal value
    // (how dark the material itself is, 0 = white).
    pig_a: vec4<f32>,
    pig_b: vec4<f32>,
    // Wash colour under the strokes; a: wash strength.
    wash_a: vec4<f32>,
    wash_b: vec4<f32>,
    // x: random seed, y: neighbour list offset, z: neighbour count, w: flags.
    info: vec4<u32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> prims: array<Prim>;

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;

const FLAG_DRAFT: u32 = 1u;
const FLAG_PAPER_TEXTURE: u32 = 2u;
const FLAG_TRANSPARENT: u32 = 4u;

fn is_perspective() -> bool {
    return frame.eye.w > 0.5;
}

// --- hashing ---------------------------------------------------------------

fn hash_u(x: u32) -> u32 {
    var v = x;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn hash2u(a: u32, b: u32) -> u32 {
    return hash_u(a ^ hash_u(b + 0x9e3779b9u));
}

fn hash3u(a: u32, b: u32, c: u32) -> u32 {
    return hash_u(a ^ hash_u(b ^ hash_u(c + 0x632be5abu)));
}

// Uniform float in [0, 1).
fn u01(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn rand1(a: u32) -> f32 {
    return u01(hash_u(a));
}

fn rand2(a: u32, b: u32) -> f32 {
    return u01(hash2u(a, b));
}

fn rand3(a: u32, b: u32, c: u32) -> f32 {
    return u01(hash3u(a, b, c));
}

fn icell(x: f32) -> u32 {
    return bitcast<u32>(i32(floor(x)));
}

// --- rotations ---------------------------------------------------------------

// Rotate `v` by the unit quaternion `q` (xyz, w).
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_inv_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return quat_rotate(vec4<f32>(-q.xyz, q.w), v);
}

// A uniformly random rotation from a seed (Shoemake).
fn random_quat(seed: u32) -> vec4<f32> {
    let u1 = rand2(seed, 11u);
    let u2 = rand2(seed, 12u) * TAU;
    let u3 = rand2(seed, 13u) * TAU;
    let a = sqrt(1.0 - u1);
    let b = sqrt(u1);
    return vec4<f32>(a * sin(u2), a * cos(u2), b * sin(u3), b * cos(u3));
}

// A small random rotation (angle up to `max_angle` radians).
fn jitter_quat(seed: u32, max_angle: f32) -> vec4<f32> {
    let z = rand2(seed, 21u) * 2.0 - 1.0;
    let phi = rand2(seed, 22u) * TAU;
    let s = sqrt(max(0.0, 1.0 - z * z));
    let axis = vec3<f32>(s * cos(phi), s * sin(phi), z);
    let angle = (rand2(seed, 23u) * 2.0 - 1.0) * max_angle;
    return vec4<f32>(axis * sin(0.5 * angle), cos(0.5 * angle));
}

// --- camera helpers ----------------------------------------------------------

fn clip_w(p: vec3<f32>) -> f32 {
    return (frame.view_proj * vec4<f32>(p, 1.0)).w;
}

// Pixels per nanometre, for a lateral length at world point `p`.
fn px_per_nm_at(p: vec3<f32>) -> f32 {
    return frame.scale.x / max(clip_w(p), 1e-6);
}

// Ray through output pixel `px` (pixel coordinates, y down).
struct Ray {
    o: vec3<f32>,
    d: vec3<f32>,
};

fn pixel_ray(px: vec2<f32>) -> Ray {
    let ndc = vec2<f32>(
        px.x * frame.viewport.z * 2.0 - 1.0,
        1.0 - px.y * frame.viewport.w * 2.0,
    );
    let near_h = frame.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let far_h = frame.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let near_p = near_h.xyz / near_h.w;
    let far_p = far_h.xyz / far_h.w;
    var r: Ray;
    if is_perspective() {
        r.o = frame.eye.xyz;
        r.d = normalize(far_p - frame.eye.xyz);
    } else {
        r.o = near_p;
        r.d = normalize(far_p - near_p);
    }
    return r;
}

// --- ray / primitive intersection ---------------------------------------------

// Front intersection distance with a sphere, or -1.
fn hit_sphere(r: Ray, c: vec3<f32>, rad: f32) -> f32 {
    let oc = r.o - c;
    let b = dot(oc, r.d);
    let cc = dot(oc, oc) - rad * rad;
    let h = b * b - cc;
    if h < 0.0 {
        return -1.0;
    }
    let t = -b - sqrt(h);
    return t;
}

// Front intersection with an open cylinder between `a` and `b`, or -1.
fn hit_cylinder(r: Ray, a: vec3<f32>, b: vec3<f32>, rad: f32) -> f32 {
    let ba = b - a;
    let oc = r.o - a;
    let baba = dot(ba, ba);
    let bard = dot(ba, r.d);
    let baoc = dot(ba, oc);
    let k2 = baba - bard * bard;
    if k2 < 1e-12 {
        return -1.0;
    }
    let k1 = baba * dot(oc, r.d) - baoc * bard;
    let k0 = baba * dot(oc, oc) - baoc * baoc - rad * rad * baba;
    let h = k1 * k1 - k2 * k0;
    if h < 0.0 {
        return -1.0;
    }
    let t = (-k1 - sqrt(h)) / k2;
    let y = baoc + t * bard;
    if y < 0.0 || y > baba {
        return -1.0;
    }
    return t;
}

fn prim_is_cylinder(p: Prim) -> bool {
    return p.p1.w > 0.5;
}

fn hit_prim(r: Ray, p: Prim) -> f32 {
    if prim_is_cylinder(p) {
        return hit_cylinder(r, p.p0.xyz, p.p1.xyz, p.p0.w);
    }
    return hit_sphere(r, p.p0.xyz, p.p0.w);
}

// Outward surface normal of `p` at surface point `x`.
fn prim_normal(p: Prim, x: vec3<f32>) -> vec3<f32> {
    if prim_is_cylinder(p) {
        let ba = p.p1.xyz - p.p0.xyz;
        let s = clamp(dot(x - p.p0.xyz, ba) / dot(ba, ba), 0.0, 1.0);
        return normalize(x - (p.p0.xyz + ba * s));
    }
    return normalize(x - p.p0.xyz);
}

// Closest approach between the ray and the primitive's centre (sphere) or
// axis segment (cylinder): x = perpendicular distance minus radius in nm
// (negative inside the silhouette), y = ray parameter of the closest
// approach (the silhouette depth), z = 1 when the closest approach falls
// inside the cylinder's segment (always 1 for spheres).
fn silhouette_gap(r: Ray, p: Prim) -> vec3<f32> {
    if prim_is_cylinder(p) {
        let a = p.p0.xyz;
        let ba = p.p1.xyz - a;
        let len = length(ba);
        let u = ba / max(len, 1e-9);
        let w0 = r.o - a;
        let bb = dot(r.d, u);
        let denom = 1.0 - bb * bb;
        if denom < 1e-6 {
            // Looking straight down the axis: the silhouette is a circle.
            let t = dot(a - r.o, r.d);
            let dist = length(cross(w0, u));
            return vec3<f32>(dist - p.p0.w, t, 1.0);
        }
        let du = dot(u, w0);
        let dd = dot(r.d, w0);
        let sc = (bb * du - dd) / denom;
        let tc = (du - bb * dd) / denom;
        let pr = r.o + r.d * sc;
        let qa = a + u * tc;
        let inside = select(0.0, 1.0, tc >= 0.0 && tc <= len);
        return vec3<f32>(length(pr - qa) - p.p0.w, sc, inside);
    }
    let c = p.p0.xyz;
    let t = dot(c - r.o, r.d);
    let closest = r.o + r.d * t;
    return vec3<f32>(length(closest - c) - p.p0.w, t, 1.0);
}
