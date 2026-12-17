// PresentationRenderer: geometry pass.
//
// Atoms are ray-traced sphere impostors and bonds ray-traced cylinder
// impostors; both write their true per-pixel depth. Overlay meshes are plain
// triangles. Everything is lit in linear light and written premultiplied into
// an Rgba16Float target, with an object id into an R32Uint target (used by the
// per-atom ink lines of the Editorial look).
//
// Glass looks draw the molecule a second way: into weighted-blended OIT
// targets (McGuire & Bavoil 2013), see fs_*_oit.

struct Globals {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_forward: vec4<f32>,
    // xyz: direction towards the light in view space, w: intensity.
    key: vec4<f32>,
    fill: vec4<f32>,
    // sky ambient, ground ambient, specular strength, shininess.
    ambient: vec4<f32>,
    // rim strength, rim power, material id, overlay material id.
    rim: vec4<f32>,
    // nearest and farthest view depth of the scene, for the OIT weight.
    depth_range: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> g: Globals;

struct ImageUniform {
    translation: vec3<f32>,
};

@group(1) @binding(0)
var<uniform> image: ImageUniform;

const MAT_STANDARD: u32 = 0u;
const MAT_PORCELAIN: u32 = 1u;
const MAT_METAL: u32 = 2u;
const MAT_GLASS: u32 = 3u;
const MAT_TOON: u32 = 4u;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Packed straight sRGB RGBA8 to linear RGB + alpha.
fn unpack_color(c: u32) -> vec4<f32> {
    let v = unpack4x8unorm(c);
    return vec4<f32>(srgb_to_linear(v.rgb), v.a);
}

fn to_view(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(d, g.cam_right.xyz),
        dot(d, g.cam_up.xyz),
        -dot(d, g.cam_forward.xyz),
    );
}

// A simple studio environment for the metal look, in view space: dark floor,
// cool sky gradient, a bright soft box upper left and a faint horizon band.
fn studio_env(r: vec3<f32>) -> vec3<f32> {
    let up = r.y;
    var c = mix(vec3<f32>(0.035, 0.038, 0.05), vec3<f32>(0.42, 0.47, 0.58), smoothstep(-0.3, 0.75, up));
    let box_dir = normalize(vec3<f32>(-0.5, 0.55, 0.67));
    c += vec3<f32>(1.6, 1.6, 1.65) * smoothstep(0.9, 0.97, dot(r, box_dir));
    let side_dir = normalize(vec3<f32>(0.8, 0.1, 0.55));
    c += vec3<f32>(0.25, 0.3, 0.42) * smoothstep(0.75, 0.95, dot(r, side_dir));
    c += vec3<f32>(0.16, 0.18, 0.24) * exp(-pow((up + 0.05) / 0.07, 2.0));
    return c;
}

// Lit colour (linear, straight) and coverage alpha of a surface point.
// `n_w` is the world normal, `v_w` the world direction towards the eye.
fn shade(albedo: vec4<f32>, n_w: vec3<f32>, v_w: vec3<f32>, mat: u32) -> vec4<f32> {
    let n = normalize(to_view(n_w));
    let v = normalize(to_view(v_w));
    let l = normalize(g.key.xyz);
    let f = normalize(g.fill.xyz);
    let ndl = dot(n, l);
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let hemi = mix(g.ambient.y, g.ambient.x, n.y * 0.5 + 0.5);
    let h = normalize(l + v);
    let ndh = max(dot(n, h), 0.0);
    let base = albedo.rgb;

    if (mat == MAT_TOON) {
        // Two tones: lit and a soft shadow band away from the key light.
        let tone = mix(0.80, 1.0, smoothstep(-0.25, -0.05, ndl));
        return vec4<f32>(base * tone, albedo.a);
    }

    if (mat == MAT_METAL) {
        let r = reflect(-v, n);
        let fres = pow(1.0 - ndv, 5.0);
        let f0 = base;
        let fr = f0 + (vec3<f32>(1.0) - f0) * fres;
        // Thin-film-like sheen: blue towards violet at grazing angles.
        let graze = pow(1.0 - ndv, 1.6);
        let irid = mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.62, 1.25), graze)
            * mix(vec3<f32>(1.0), vec3<f32>(1.15, 0.75, 1.2), graze * graze);
        let diffuse = base * 0.32 * (hemi + g.key.w * max(ndl, 0.0));
        let spec = g.ambient.z * pow(ndh, g.ambient.w) * mix(base, vec3<f32>(1.0), 0.6);
        let sheen = g.rim.x * pow(1.0 - ndv, g.rim.y) * vec3<f32>(0.42, 0.36, 0.78);
        let col = diffuse + studio_env(r) * fr * irid + spec + sheen;
        return vec4<f32>(col, albedo.a);
    }

    if (mat == MAT_GLASS) {
        let fres = pow(1.0 - ndv, max(g.rim.y, 0.5));
        let a = clamp(albedo.a + (1.0 - albedo.a) * fres * 0.8, 0.0, 1.0);
        // Dense (coloured) atoms glow a little from inside.
        let glow = base * 0.45 * smoothstep(0.3, 0.6, albedo.a);
        let body = base * (0.45 * hemi + 0.5 * g.key.w * max(ndl, 0.0)) + glow;
        let rim = g.rim.x * fres * mix(base, vec3<f32>(1.0), 0.45);
        let spec = g.ambient.z * pow(ndh, g.ambient.w);
        let col = body + rim + vec3<f32>(spec);
        return vec4<f32>(col, max(a, min(spec * 0.6, 1.0)));
    }

    // Standard and porcelain.
    var wrap = 0.0;
    if (mat == MAT_PORCELAIN) {
        wrap = 0.35;
    }
    let diff = max((ndl + wrap) / (1.0 + wrap), 0.0);
    var col = base * (hemi + g.key.w * diff + g.fill.w * max(dot(n, f), 0.0));
    let spec = g.ambient.z * pow(ndh, g.ambient.w) * smoothstep(-0.1, 0.2, ndl);
    col += vec3<f32>(spec);
    if (mat == MAT_PORCELAIN) {
        // Glaze: a faint broad sheen that brightens grazing angles a little.
        col += vec3<f32>(0.05) * pow(1.0 - ndv, 2.0);
    }
    let rim = g.rim.x * pow(1.0 - ndv, g.rim.y);
    col += rim * mix(base, vec3<f32>(1.0), 0.5);
    return vec4<f32>(col, albedo.a);
}

struct GOut {
    @location(0) color: vec4<f32>,
    @location(1) id: u32,
    @builtin(frag_depth) depth: f32,
};

struct OitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
    @builtin(frag_depth) depth: f32,
};

fn depth_of(p: vec3<f32>) -> f32 {
    let clip = g.view_proj * vec4<f32>(p, 1.0);
    return clip.z / clip.w;
}

// Weighted-blended OIT output for a lit fragment at world point p.
fn oit_out(lit: vec4<f32>, p: vec3<f32>) -> OitOut {
    var out: OitOut;
    let z = dot(p - g.eye.xyz, g.cam_forward.xyz);
    let span = max(g.depth_range.y - g.depth_range.x, 1e-3);
    let zn = clamp((z - g.depth_range.x) / span, 0.0, 1.0);
    let a = clamp(lit.a, 0.0, 1.0);
    let w = a * (0.05 + 25.0 * pow(1.0 - 0.9 * zn, 3.0));
    out.accum = vec4<f32>(lit.rgb * a, a) * w;
    out.reveal = a;
    out.depth = depth_of(p);
    return out;
}

// ---------------------------------------------------------------------------
// Spheres
// ---------------------------------------------------------------------------

struct SphereOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) center: vec3<f32>,
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) color: vec4<f32>,
    @location(4) @interpolate(flat) id: u32,
};

@vertex
fn vs_sphere(
    @builtin(vertex_index) vi: u32,
    @location(0) center: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: u32,
    @location(3) id: u32,
) -> SphereOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = center + image.translation;
    let to_eye = g.eye.xyz - c;
    let d = length(to_eye);
    let n = to_eye / max(d, 1e-6);
    var u = g.cam_right.xyz - n * dot(g.cam_right.xyz, n);
    if (dot(u, u) < 1e-8) {
        u = g.cam_up.xyz - n * dot(g.cam_up.xyz, n);
    }
    u = normalize(u);
    let v = cross(n, u);
    // Half-size of the square, in the plane through the centre facing the
    // eye, that exactly contains the sphere's perspective silhouette.
    var s = radius * 4.0;
    if (d > radius * 1.001) {
        s = radius * d / sqrt(d * d - radius * radius);
    }
    s = s * 1.02;
    let corner = corners[vi];
    let world = c + (u * corner.x + v * corner.y) * s;

    var out: SphereOut;
    out.position = g.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.center = c;
    out.radius = radius;
    out.color = unpack_color(color);
    out.id = id;
    return out;
}

struct Hit {
    p: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
};

fn sphere_hit(in: SphereOut) -> Hit {
    let dir = normalize(in.world - g.eye.xyz);
    let oc = g.eye.xyz - in.center;
    let b = dot(oc, dir);
    // Distance from the centre to the ray, computed directly: b*b - c would
    // cancel catastrophically for small spheres seen from far away.
    let q = oc - b * dir;
    let h = in.radius * in.radius - dot(q, q);
    if (h < 0.0) {
        discard;
    }
    let t = -b - sqrt(h);
    var hit: Hit;
    hit.p = g.eye.xyz + dir * t;
    hit.n = (hit.p - in.center) / in.radius;
    hit.v = -dir;
    return hit;
}

@fragment
fn fs_sphere(in: SphereOut) -> GOut {
    let hit = sphere_hit(in);
    let lit = shade(in.color, hit.n, hit.v, u32(g.rim.z + 0.5));
    var out: GOut;
    out.color = vec4<f32>(lit.rgb * lit.a, lit.a);
    out.id = in.id;
    out.depth = depth_of(hit.p);
    return out;
}

// Overlay spheres: same impostor, the overlay material.
@fragment
fn fs_sphere_overlay(in: SphereOut) -> GOut {
    let hit = sphere_hit(in);
    let lit = shade(in.color, hit.n, hit.v, u32(g.rim.w + 0.5));
    var out: GOut;
    out.color = vec4<f32>(lit.rgb * lit.a, lit.a);
    out.id = in.id;
    out.depth = depth_of(hit.p);
    return out;
}

@fragment
fn fs_sphere_oit(in: SphereOut) -> OitOut {
    let hit = sphere_hit(in);
    return oit_out(shade(in.color, hit.n, hit.v, MAT_GLASS), hit.p);
}

// ---------------------------------------------------------------------------
// Bonds: two-coloured cylinders, split at the midpoint
// ---------------------------------------------------------------------------

struct BondOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) a: vec3<f32>,
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) b: vec3<f32>,
    @location(4) @interpolate(flat) color_a: vec4<f32>,
    @location(5) @interpolate(flat) color_b: vec4<f32>,
    @location(6) @interpolate(flat) id: u32,
};

@vertex
fn vs_bond(
    @builtin(vertex_index) vi: u32,
    @location(0) a_in: vec3<f32>,
    @location(1) radius: f32,
    @location(2) b_in: vec3<f32>,
    @location(3) color_a: u32,
    @location(4) color_b: u32,
    @location(5) id: u32,
) -> BondOut {
    // A box around the cylinder, 12 triangles. Only its back faces are drawn
    // (front faces are culled), which covers the same pixels from outside and
    // still works with the eye inside the box.
    var corners = array<vec3<f32>, 8>(
        vec3<f32>(-1.0, -1.0, 0.0), vec3<f32>(1.0, -1.0, 0.0),
        vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(-1.0, 1.0, 0.0),
        vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(1.0, -1.0, 1.0),
        vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(-1.0, 1.0, 1.0),
    );
    var indices = array<u32, 36>(
        0u, 2u, 1u, 0u, 3u, 2u, // z = 0
        4u, 5u, 6u, 4u, 6u, 7u, // z = 1
        0u, 1u, 5u, 0u, 5u, 4u, // y = -1
        3u, 7u, 6u, 3u, 6u, 2u, // y = +1
        0u, 4u, 7u, 0u, 7u, 3u, // x = -1
        1u, 2u, 6u, 1u, 6u, 5u, // x = +1
    );
    let a = a_in + image.translation;
    let b = b_in + image.translation;
    let axis = b - a;
    let len = max(length(axis), 1e-6);
    let ax = axis / len;
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(ax.y) > 0.9) {
        up = vec3<f32>(1.0, 0.0, 0.0);
    }
    let p = normalize(cross(up, ax));
    let q = cross(ax, p);
    let k = corners[indices[vi]];
    let world = a + ax * (k.z * len) + (p * k.x + q * k.y) * radius;

    var out: BondOut;
    out.position = g.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.a = a;
    out.b = b;
    out.radius = radius;
    out.color_a = unpack_color(color_a);
    out.color_b = unpack_color(color_b);
    out.id = id;
    return out;
}

struct BondHit {
    p: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    color: vec4<f32>,
};

fn bond_hit(in: BondOut) -> BondHit {
    let dir = normalize(in.world - g.eye.xyz);
    let axis = in.b - in.a;
    let len = length(axis);
    let ax = axis / max(len, 1e-6);
    let oc = g.eye.xyz - in.a;
    let card = dot(ax, dir);
    let caoc = dot(ax, oc);
    let dp = dir - ax * card;
    let op = oc - ax * caoc;
    let aa = dot(dp, dp);
    if (aa < 1e-10) {
        discard;
    }
    // Closest approach of the ray to the axis, then back off along the ray:
    // numerically stable for thin cylinders seen from far away.
    let t0 = -dot(op, dp) / aa;
    let closest = op + dp * t0;
    let h = (in.radius * in.radius - dot(closest, closest)) / aa;
    if (h < 0.0) {
        discard;
    }
    let t = t0 - sqrt(h);
    let y = caoc + t * card;
    if (y < 0.0 || y > len) {
        discard;
    }
    var hit: BondHit;
    hit.p = g.eye.xyz + dir * t;
    hit.n = (hit.p - (in.a + ax * y)) / in.radius;
    hit.v = -dir;
    hit.color = select(in.color_b, in.color_a, y < 0.5 * len);
    return hit;
}

@fragment
fn fs_bond(in: BondOut) -> GOut {
    let hit = bond_hit(in);
    let lit = shade(hit.color, hit.n, hit.v, u32(g.rim.z + 0.5));
    var out: GOut;
    out.color = vec4<f32>(lit.rgb * lit.a, lit.a);
    out.id = in.id;
    out.depth = depth_of(hit.p);
    return out;
}

@fragment
fn fs_bond_oit(in: BondOut) -> OitOut {
    let hit = bond_hit(in);
    return oit_out(shade(hit.color, hit.n, hit.v, MAT_GLASS), hit.p);
}

// ---------------------------------------------------------------------------
// Overlay triangles (AdditionalRender meshes)
// ---------------------------------------------------------------------------

struct MeshOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_mesh(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
) -> MeshOut {
    let world = position + image.translation;
    var out: MeshOut;
    out.position = g.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.normal = normal;
    out.color = vec4<f32>(srgb_to_linear(color.rgb), color.a);
    return out;
}

@fragment
fn fs_mesh(in: MeshOut) -> GOut {
    var n = normalize(in.normal);
    let v = normalize(g.eye.xyz - in.world);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let lit = shade(in.color, n, v, u32(g.rim.w + 0.5));
    var out: GOut;
    out.color = vec4<f32>(lit.rgb * lit.a, lit.a);
    out.id = 0xfffffffeu;
    out.depth = in.position.z;
    return out;
}
