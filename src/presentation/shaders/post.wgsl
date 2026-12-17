// PresentationRenderer: post-processing.
//
//   fs_ssao       depth -> ambient occlusion at half the internal resolution
//                 (normals reconstructed from depth). Background pixels carry
//                 the backdrop shadow instead.
//   fs_blur_h/v   separable depth-aware (bilateral) blur of that AO.
//   fs_composite  AO, glass (OIT resolve), ink lines, depth cue, background,
//                 then the supersampling box filter and linear -> sRGB, into
//                 the Rgba8Unorm output (premultiplied, gamma-encoded).

struct Post {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_up: vec4<f32>,
    // internal target: w, h, 1/w, 1/h
    internal: vec4<f32>,
    // AO target: w, h, 1/w, 1/h
    ao_size: vec4<f32>,
    // r, rn (view depth = rn / (r - d)), ssaa factor, AO divisor
    lin: vec4<f32>,
    // radius (nm), strength, sample count, max radius in internal px
    ao: vec4<f32>,
    // line width (internal px), depth jump (nm), mode (0 off, 1 depth, 2 every atom),
    // focal length in internal px
    sil: vec4<f32>,
    // linear line colour
    sil_color: vec4<f32>,
    // depth cue start, end (view depth), strength, glass on (1) / off (0)
    cue: vec4<f32>,
    // linear background rgb, alpha
    bg: vec4<f32>,
    // backdrop shadow: strength, radius (internal px), offset x, offset y (internal px)
    shadow: vec4<f32>,
};

@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var ao_tex: texture_2d<f32>;
@group(0) @binding(3) var color_tex: texture_2d<f32>;
@group(0) @binding(4) var id_tex: texture_2d<u32>;
@group(0) @binding(5) var accum_tex: texture_2d<f32>;
@group(0) @binding(6) var reveal_tex: texture_2d<f32>;
@group(0) @binding(7) var lin_sampler: sampler;

const FAR: f32 = 1.0e30;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn internal_max() -> vec2<i32> {
    return vec2<i32>(post.internal.xy) - vec2<i32>(1);
}

fn load_depth(p: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, clamp(p, vec2<i32>(0), internal_max()), 0);
}

// View-space depth of an NDC depth; FAR for the background.
fn view_z(d: f32) -> f32 {
    if (d >= 1.0) {
        return FAR;
    }
    return post.lin.y / max(post.lin.x - d, 1e-12);
}

fn world_at(p: vec2<i32>, d: f32) -> vec3<f32> {
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) * post.internal.zw;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = post.inv_view_proj * vec4<f32>(ndc, d, 1.0);
    return h.xyz / h.w;
}

// Interleaved gradient noise (Jimenez 2014).
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Fraction of a disc around `p` (internal px) covered by the molecule, for
// the backdrop shadow.
fn backdrop_coverage(p: vec2<i32>, noise: f32) -> f32 {
    let radius = post.shadow.y;
    let center = vec2<f32>(p) - post.shadow.zw;
    var covered = 0.0;
    let n = 16;
    for (var i = 0; i < n; i = i + 1) {
        let fi = (f32(i) + 0.5) / f32(n);
        let r = sqrt(fi) * radius;
        let phi = f32(i) * 2.39996323 + noise * 6.2831853;
        let q = vec2<i32>(center + vec2<f32>(cos(phi), sin(phi)) * r);
        if (all(q >= vec2<i32>(0)) && all(q <= internal_max())) {
            if (load_depth(q) < 1.0) {
                covered += 1.0;
            }
        }
    }
    return covered / f32(n);
}

@fragment
fn fs_ssao(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let div = i32(post.lin.w);
    let p = clamp(vec2<i32>(pos.xy) * div + vec2<i32>(div / 2), vec2<i32>(0), internal_max());
    let d = load_depth(p);
    let noise = ign(pos.xy);
    if (d >= 1.0) {
        if (post.shadow.x <= 0.0) {
            return vec4<f32>(1.0);
        }
        return vec4<f32>(1.0 - post.shadow.x * backdrop_coverage(p, noise));
    }
    if (post.ao.y <= 0.0) {
        return vec4<f32>(1.0);
    }

    let pw = world_at(p, d);
    // Normal from depth: per axis, the neighbour on the side with the
    // smaller depth step, so silhouettes do not smear the normal.
    let step = max(div, 1);
    let pr = world_at(p + vec2<i32>(step, 0), load_depth(p + vec2<i32>(step, 0)));
    let pl = world_at(p - vec2<i32>(step, 0), load_depth(p - vec2<i32>(step, 0)));
    let pd = world_at(p + vec2<i32>(0, step), load_depth(p + vec2<i32>(0, step)));
    let pu = world_at(p - vec2<i32>(0, step), load_depth(p - vec2<i32>(0, step)));
    var dx = pr - pw;
    if (length(pw - pl) < length(dx)) {
        dx = pw - pl;
    }
    var dy = pd - pw;
    if (length(pw - pu) < length(dy)) {
        dy = pw - pu;
    }
    var n = normalize(cross(dx, dy));
    let to_eye = post.eye.xyz - pw;
    if (dot(n, to_eye) < 0.0) {
        n = -n;
    }

    let zp = dot(pw - post.eye.xyz, post.cam_forward.xyz);
    // Limit the radius on screen so close-ups stay cheap and smooth.
    var radius = post.ao.x;
    let probe = post.view_proj * vec4<f32>(pw + post.cam_up.xyz * radius, 1.0);
    let centre = post.view_proj * vec4<f32>(pw, 1.0);
    let radius_px = abs(probe.y / probe.w - centre.y / centre.w) * 0.5 * post.internal.y;
    if (radius_px > post.ao.w) {
        radius = radius * post.ao.w / radius_px;
    }

    // Tangent frame rotated per pixel by the noise.
    var helper = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(n.z) > 0.9) {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    let t = normalize(cross(helper, n));
    let b = cross(n, t);

    let count = i32(post.ao.z);
    var occlusion = 0.0;
    for (var i = 0; i < count; i = i + 1) {
        let fi = (f32(i) + 0.5) / f32(count);
        let phi = f32(i) * 2.39996323 + noise * 6.2831853;
        let u = fract(fi + noise * 0.37);
        // Cosine-weighted direction, samples denser near the point.
        let sin_t = sqrt(u);
        let cos_t = sqrt(1.0 - u);
        let dir = t * (cos(phi) * sin_t) + b * (sin(phi) * sin_t) + n * cos_t;
        let scale = mix(0.12, 1.0, fi * fi);
        let s = pw + dir * (radius * scale);
        let clip = post.view_proj * vec4<f32>(s, 1.0);
        if (clip.w <= 0.0) {
            continue;
        }
        let ndc = clip.xy / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        let q = vec2<i32>(uv * post.internal.xy);
        if (any(q < vec2<i32>(0)) || any(q > internal_max())) {
            continue;
        }
        let ds = load_depth(q);
        if (ds >= 1.0) {
            continue;
        }
        let zs = view_z(ds);
        let bias = 0.02 * radius;
        if (zs < clip.w - bias) {
            let range = smoothstep(0.0, 1.0, radius / max(abs(zp - zs), 1e-6));
            occlusion += range;
        }
    }
    let ao = 1.0 - occlusion / f32(max(count, 1));
    return vec4<f32>(clamp(ao, 0.0, 1.0));
}

fn ao_depth(p: vec2<i32>) -> f32 {
    let div = i32(post.lin.w);
    let q = clamp(p * div + vec2<i32>(div / 2), vec2<i32>(0), internal_max());
    return load_depth(q);
}

fn blur(pos: vec4<f32>, dir: vec2<i32>) -> vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let ao_max = vec2<i32>(post.ao_size.xy) - vec2<i32>(1);
    let d0 = ao_depth(p);
    let z0 = view_z(d0);
    let tol = max(0.3 * post.ao.x, 0.01 * min(z0, 1.0e6));
    var sum = 0.0;
    var wsum = 0.0;
    for (var k = -4; k <= 4; k = k + 1) {
        let q = clamp(p + dir * k, vec2<i32>(0), ao_max);
        let dq = ao_depth(q);
        var w = exp(-f32(k * k) / 8.0);
        let bg0 = d0 >= 1.0;
        let bgq = dq >= 1.0;
        if (bg0 != bgq) {
            w = 0.0;
        } else if (!bg0) {
            w = w * max(0.0, 1.0 - abs(view_z(dq) - z0) / tol);
        }
        sum += textureLoad(ao_tex, q, 0).r * w;
        wsum += w;
    }
    return vec4<f32>(sum / max(wsum, 1e-6));
}

@fragment
fn fs_blur_h(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return blur(pos, vec2<i32>(1, 0));
}

@fragment
fn fs_blur_v(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return blur(pos, vec2<i32>(0, 1));
}

fn load_id(p: vec2<i32>) -> u32 {
    return textureLoad(id_tex, clamp(p, vec2<i32>(0), internal_max()), 0).r;
}

// Ink coverage (0 or 1) of internal pixel p with depth z and object id.
// Lines go on the far side of a depth step, so a nearer object's outline is
// drawn over what lies behind it; with mode 2 the boundary between two
// different atoms at about the same depth is inked on one side too.
fn ink(p: vec2<i32>, z: f32, id: u32) -> f32 {
    let mode = i32(post.sil.z + 0.5);
    let width = post.sil.x;
    if (mode == 0 || width <= 0.0) {
        return 0.0;
    }
    let jump = post.sil.y;
    // Per-atom lines fade out once an atom is only a few line widths across,
    // or a zoomed-out structure would turn into solid ink.
    var id_weight = 0.0;
    if (mode == 2 && z < FAR) {
        let atom_px = 0.15 * post.sil.w / max(z, 1e-6);
        id_weight = smoothstep(2.5 * width, 6.0 * width, atom_px);
    }
    var rings = array<f32, 3>(1.0, 0.66, 0.33);
    var ring_count = 3;
    if (width < 2.5) {
        ring_count = 1;
    } else if (width < 5.0) {
        ring_count = 2;
        rings[1] = 0.5;
    }
    var line = 0.0;
    for (var r = 0; r < ring_count; r = r + 1) {
        let rad = max(width * rings[r], 0.75);
        for (var k = 0; k < 8; k = k + 1) {
            let ang = f32(k) * 0.78539816 + f32(r) * 0.3927;
            let o = vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * rad));
            let q = p + o;
            let zq = view_z(load_depth(q));
            if (zq < z - jump) {
                return 1.0;
            }
            if (id_weight > 0.0 && zq < FAR) {
                let idq = load_id(q);
                if (idq != id && abs(zq - z) <= jump && idq > id) {
                    line = id_weight;
                }
            }
        }
    }
    return line;
}

// Composited premultiplied linear colour of internal pixel p.
fn shade_pixel(p: vec2<i32>) -> vec4<f32> {
    let d = textureLoad(depth_tex, p, 0);
    let z = view_z(d);
    var c = textureLoad(color_tex, p, 0);
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) * post.internal.zw;
    let aov = textureSampleLevel(ao_tex, lin_sampler, uv, 0.0).r;

    if (d < 1.0) {
        c = vec4<f32>(c.rgb * mix(1.0, aov, post.ao.y), c.a);
        let f = post.cue.z * smoothstep(post.cue.x, post.cue.y, z);
        c = vec4<f32>(mix(c.rgb, post.bg.rgb * c.a, f), c.a);
    }

    if (post.cue.w > 0.5) {
        let acc = textureLoad(accum_tex, p, 0);
        let revealage = textureLoad(reveal_tex, p, 0).r;
        let ga = 1.0 - revealage;
        let gcol = acc.rgb / max(acc.a, 1e-5);
        c = vec4<f32>(gcol * ga, ga) + c * (1.0 - ga);
    }

    var id = 0u;
    if (i32(post.sil.z + 0.5) == 2) {
        id = load_id(p);
    }
    let line = ink(p, z, id);
    c = vec4<f32>(post.sil_color.rgb * line, line) + c * (1.0 - line);

    // Background, darkened by the backdrop shadow where there is one.
    var sh = 0.0;
    if (d >= 1.0 && post.shadow.x > 0.0) {
        sh = 1.0 - aov;
    }
    let bga = post.bg.a;
    let bg = vec4<f32>(post.bg.rgb * bga * (1.0 - sh), bga + (1.0 - bga) * sh);
    return c + bg * (1.0 - c.a);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let s = i32(post.lin.z);
    let base = vec2<i32>(pos.xy) * s;
    var acc = vec4<f32>(0.0);
    for (var sy = 0; sy < s; sy = sy + 1) {
        for (var sx = 0; sx < s; sx = sx + 1) {
            let p = min(base + vec2<i32>(sx, sy), internal_max());
            acc += shade_pixel(p);
        }
    }
    acc = acc / f32(s * s);
    let a = clamp(acc.a, 0.0, 1.0);
    if (a <= 0.0) {
        return vec4<f32>(0.0);
    }
    let straight = clamp(acc.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(straight) * a, a);
}
