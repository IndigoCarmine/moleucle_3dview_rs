// Pass 2: one full-screen pass that turns the id buffer into a drawing.
//
// For every pixel the visible primitive is re-intersected analytically, so
// the exact surface point, normal and per-primitive frame are available
// without a float G-buffer. Marks (pencil strokes, ink lines, marker bands,
// stipple dots) are parametrised in the primitive's own world-space frame
// (seeded per atom) and sized in output pixels, so they stick to the atoms
// when the camera orbits and keep their pixel size at any zoom or export
// scale. Outlines are drawn from analytic silhouette / intersection
// distances of the primitives found around the pixel.

@group(0) @binding(2) var<storage, read> neighbours: array<u32>;
@group(0) @binding(3) var id_tex: texture_2d<u32>;

const STYLE_GRAPHITE: u32 = 0u;
const STYLE_COLORED_PENCIL: u32 = 1u;
const STYLE_STIPPLE: u32 = 2u;
const STYLE_CROSSHATCH: u32 = 3u;
const STYLE_MARKER: u32 = 4u;

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn load_id(px: vec2<i32>) -> u32 {
    let dims = vec2<i32>(textureDimensions(id_tex));
    if px.x < 0 || px.y < 0 || px.x >= dims.x || px.y >= dims.y {
        return 0u;
    }
    return textureLoad(id_tex, px, 0).x;
}

// --- noise -----------------------------------------------------------------

fn vnoise2(p: vec2<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let ix = bitcast<u32>(i32(i.x));
    let iy = bitcast<u32>(i32(i.y));
    let a = rand3(ix, iy, seed);
    let b = rand3(ix + 1u, iy, seed);
    let c = rand3(ix, iy + 1u, seed);
    let d = rand3(ix + 1u, iy + 1u, seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn vnoise3(p: vec3<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let ix = bitcast<u32>(i32(i.x));
    let iy = bitcast<u32>(i32(i.y));
    let iz = bitcast<u32>(i32(i.z));
    let s0 = hash_u(iz ^ seed);
    let s1 = hash_u((iz + 1u) ^ seed);
    let a0 = rand3(ix, iy, s0);
    let b0 = rand3(ix + 1u, iy, s0);
    let c0 = rand3(ix, iy + 1u, s0);
    let d0 = rand3(ix + 1u, iy + 1u, s0);
    let a1 = rand3(ix, iy, s1);
    let b1 = rand3(ix + 1u, iy, s1);
    let c1 = rand3(ix, iy + 1u, s1);
    let d1 = rand3(ix + 1u, iy + 1u, s1);
    let z0 = mix(mix(a0, b0, u.x), mix(c0, d0, u.x), u.y);
    let z1 = mix(mix(a1, b1, u.x), mix(c1, d1, u.x), u.y);
    return mix(z0, z1, u.z);
}

// Paper surface height in [0, 1], fixed to the sheet (screen), sized in
// output pixels.
fn paper_height(px: vec2<f32>) -> f32 {
    let q = px / frame.scale.z;
    let fibre = vnoise2(vec2<f32>(q.x * 0.09 + q.y * 0.02, q.y * 0.55), 91u);
    return 0.45 * vnoise2(q * 0.55, 17u) + 0.3 * vnoise2(q * 0.21, 29u)
        + 0.25 * fibre;
}

// Pencil tooth: how readily graphite sticks at this spot of the sheet.
fn tooth(px: vec2<f32>) -> f32 {
    let q = px / frame.scale.z;
    return 0.6 * vnoise2(q * 0.8, 5u) + 0.4 * vnoise2(q * 0.33, 7u);
}

// The same tooth, but carried by the surface: the graphite already on an
// atom does not re-sample the sheet as the atom turns. Sized in pixels.
fn tooth_on(s: Surf) -> f32 {
    let q = s.local * (frame.scale.y / frame.scale.z);
    return 0.6 * vnoise3(q * 0.8, 5u) + 0.4 * vnoise3(q * 0.33, 7u);
}

fn paper_color(px: vec2<f32>) -> vec3<f32> {
    let base = frame.paper.rgb;
    if (frame.counts.w & FLAG_PAPER_TEXTURE) == 0u {
        return base;
    }
    let h = paper_height(px);
    return base * (1.0 - frame.paper.a * (0.5 - h) * 0.035);
}

// --- coverage helpers --------------------------------------------------------

// Fraction of a one-pixel box at signed distance `d` (px) from the centre of
// a line `w` px wide that the line covers.
fn line_cov(d: f32, w: f32) -> f32 {
    let hw = 0.5 * max(w, 0.0);
    return clamp(min(d + 0.5, hw) - max(d - 0.5, -hw), 0.0, 1.0);
}

// Multiply-blend a translucent pigment layer over `base`.
fn layer(base: vec3<f32>, pigment: vec3<f32>, cov: f32) -> vec3<f32> {
    return base * mix(vec3<f32>(1.0), pigment, clamp(cov, 0.0, 1.0));
}

// --- surface context -----------------------------------------------------------

struct Surf {
    x: vec3<f32>,
    n: vec3<f32>,
    // Towards the viewer.
    v: vec3<f32>,
    // Surface point relative to the primitive's anchor (centre / start).
    local: vec3<f32>,
    pig: vec4<f32>,
    wash: vec4<f32>,
    seed: u32,
    // Pixels per nm at this point.
    ppn: f32,
    radius: f32,
    cyl: bool,
};

fn make_surf(p: Prim, ray: Ray, t: f32, seed: u32) -> Surf {
    var s: Surf;
    s.x = ray.o + ray.d * t;
    s.n = prim_normal(p, s.x);
    s.v = -ray.d;
    s.local = s.x - p.p0.xyz;
    s.cyl = prim_is_cylinder(p);
    s.radius = p.p0.w;
    s.pig = p.pig_a;
    s.wash = p.wash_a;
    if s.cyl {
        let ba = p.p1.xyz - p.p0.xyz;
        if dot(s.local, ba) > 0.5 * dot(ba, ba) {
            s.pig = p.pig_b;
            s.wash = p.wash_b;
        }
    }
    s.seed = seed;
    s.ppn = px_per_nm_at(s.x);
    return s;
}

// --- tone ----------------------------------------------------------------------

struct Tone {
    // Lit-ness in [0, 1], occlusion included.
    l: f32,
    // Highlight mask in [0, 1] (paper left white).
    hl: f32,
};

fn tone_at(n: vec3<f32>, v: vec3<f32>, ao: f32) -> Tone {
    var t: Tone;
    if frame.params.y >= 0.0 {
        t.l = 1.0 - frame.params.y;
        t.hl = 0.0;
        return t;
    }
    let lv = frame.light.xyz;
    let ndl = dot(n, lv);
    let diffuse = clamp((ndl + 0.3) / 1.3, 0.0, 1.0);
    // Reflected light: the shadow side brightens a little towards the rim.
    let nv = clamp(dot(n, v), 0.0, 1.0);
    let reflected = 0.22 * pow(1.0 - nv, 2.0) * clamp(-ndl * 1.5, 0.0, 1.0);
    let h = normalize(lv + v);
    let nh = clamp(dot(n, h), 0.0, 1.0);
    t.l = clamp((0.05 + 0.95 * diffuse * diffuse * (3.0 - 2.0 * diffuse) + reflected) * ao, 0.0, 1.0);
    t.hl = smoothstep(0.55, 0.85, pow(nh, 10.0)) * ao;
    return t;
}

// Darkness of a material of tonal `value` under `t`.
fn mono_dark(value: f32, t: Tone) -> f32 {
    if frame.params.y >= 0.0 {
        return frame.params.y;
    }
    let d = value + (1.0 - value) * (1.0 - t.l) * 0.92 - t.hl * (value + 0.2);
    return clamp(d, 0.0, 1.0);
}

// Analytic occlusion by the atoms overlapping or touching this one.
fn ambient_occlusion(p: Prim, s: Surf) -> f32 {
    if s.cyl || (frame.counts.w & FLAG_DRAFT) != 0u {
        return 1.0;
    }
    let off = p.info.y;
    let cnt = p.info.z;
    var occ = 0.0;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let q = prims[neighbours[off + i]];
        let d = q.p0.xyz - s.x;
        let dl = max(length(d), 1e-5);
        let c = clamp(dot(s.n, d) / dl, 0.0, 1.0);
        occ = occ + c * min(q.p0.w * q.p0.w / (dl * dl), 1.0);
    }
    return clamp(1.0 - 0.55 * occ, 0.35, 1.0);
}

// --- hatching line fields ------------------------------------------------------------

// The three hatching directions of a shared, world-fixed hatching frame.
// Kind 1 is a cube-corner triad: viewed down z every family is equally far
// from edge-on and its lines curve round the spheres (ink). Kind 0 lies
// (nearly) in the xy plane: viewed down z the strokes are long, almost
// straight diagonals (pencil); the third family only takes over when the
// view turns.
fn hatch_axis(i: u32, kind: u32) -> vec3<f32> {
    if kind == 1u {
        let a = -0.785398 + f32(i) * 2.094395;
        return vec3<f32>(0.816497 * cos(a), 0.816497 * sin(a), 0.57735);
    }
    var e = vec3<f32>(0.0, 0.0, 1.0);
    if i == 0u {
        e = vec3<f32>(0.707107, -0.707107, 0.0);
    } else if i == 1u {
        e = vec3<f32>(0.819152, 0.573576, 0.0);
        e = normalize(e - dot(e, vec3<f32>(0.707107, -0.707107, 0.0)) * vec3<f32>(0.707107, -0.707107, 0.0));
    }
    let tilt = vec4<f32>(0.707107 * 0.149438, 0.707107 * 0.149438, 0.0, 0.988771);
    return quat_rotate(tilt, e);
}

// Change of (axis . x) in nm per output pixel, moving across the screen on
// the surface. Lines of a field bunch up where the surface turns away.
fn field_rate(a: vec3<f32>, s: Surf) -> f32 {
    let nv = max(dot(s.n, s.v), 0.06);
    let g = a - s.n * (dot(a, s.v) / nv);
    let gs = g - s.v * dot(g, s.v);
    return length(gs) / s.ppn;
}

struct Family {
    a: vec3<f32>,
    b: vec3<f32>,
    // How far from edge-on the family is seen (0 = looking down its axis).
    weight: f32,
};

fn family(s: Surf, i: u32, kind: u32) -> Family {
    let q = jitter_quat(s.seed, select(0.2, 0.32, kind == 1u));
    let a = quat_rotate(q, hatch_axis(i, kind));
    let next = quat_rotate(q, hatch_axis((i + 1u) % 3u, kind));
    var f: Family;
    f.a = a;
    f.b = normalize(cross(a, next));
    let av = dot(a, s.v);
    // Near the family's pole its lines shrink to tiny concentric rings:
    // hand that spot over to the other families.
    let an = dot(a, s.n);
    let an2 = an * an;
    // Where its lines spread wider than their nominal pitch they cannot
    // carry their share of the tone either.
    let r = clamp(field_rate(a, s) * frame.scale.y, 0.0, 1.0);
    f.weight = max(1.0 - av * av, 0.0) * (1.0 - an2 * an2 * an2 * an2) * (0.15 + 0.85 * r * r);
    return f;
}

// Coverage targets of the three families for darkness `d`: they multiply
// back to `d` exactly, light tones go mostly to the first family and dark
// tones are crosshatched.
fn family_targets(s: Surf, d: f32, f0: Family, f1: Family, f2: Family) -> vec3<f32> {
    let dark = smoothstep(0.3, 0.95, d);
    let pr = vec3<f32>(1.0, mix(0.18, 1.0, dark), mix(0.04, 0.9, dark * dark));
    let w = vec3<f32>(f0.weight, f1.weight, f2.weight);
    let share = pr * w * w + vec3<f32>(1e-4);
    let sh = share / (share.x + share.y + share.z);
    let keep = 1.0 - clamp(d, 0.0, 0.999);
    return vec3<f32>(1.0) - pow(vec3<f32>(keep), sh);
}

struct StrokeParams {
    // Line spacing in px (scaled).
    spacing: f32,
    // Nominal stroke width in px (scaled).
    width: f32,
    // Dash length in line spacings.
    dash: f32,
    // Lateral wobble in line spacings.
    wobble: f32,
    // 0: pencil (strokes drop out for light tones),
    // 1: ink (lines thin out for light tones).
    ink: f32,
    // Hatching frame, see `hatch_axis`.
    kind: u32,
};

fn stroke_field(s: Surf, f: Family, fam: u32, tgt: f32, sp: StrokeParams) -> f32 {
    if tgt <= 0.002 {
        return 0.0;
    }
    let k = frame.scale.y / sp.spacing;
    let fs = dot(s.local, f.a) * k + rand2(s.seed, fam + 40u) * 17.0;
    let g = dot(s.local, f.b) * k;
    let spl = 1.0 / max(field_rate(f.a, s) * k, 1e-4);
    let line = floor(fs + 0.5);
    let li = bitcast<u32>(i32(line));
    let lseed = hash3u(s.seed, fam, li);
    let wob = sp.wobble * (sin(g * 0.45 + u01(lseed) * TAU) + 0.5 * sin(g * 1.3 + u01(hash_u(lseed)) * TAU));
    let jitter = select((u01(hash_u(lseed + 11u)) - 0.5) * 0.3, 0.0, sp.ink > 0.5);
    let df = (fs - line + wob + jitter) * spl;

    let dash_len = sp.dash * (0.7 + 0.6 * u01(hash_u(lseed + 3u)));
    let gg = g / dash_len + u01(hash_u(lseed + 5u)) * 7.0;
    let di = bitcast<u32>(i32(floor(gg)));
    let hd = hash2u(lseed, di);
    let along = fract(gg);

    var cov = 0.0;
    if sp.ink < 0.5 {
        // Pencil: a stroke tapers at both ends; light tones are made of fewer
        // strokes, dark ones of wider, harder ones.
        let taper = smoothstep(0.0, 0.2, along) * smoothstep(1.0, 0.78, along);
        let c0 = sp.width / spl;
        var w = sp.width * (0.7 + 0.6 * u01(hd));
        var present = 1.0;
        let pressure = 0.55 + 0.45 * u01(hash_u(hd + 1u));
        let t = tgt / mix(0.78, 1.0, smoothstep(0.5, 1.0, tgt));
        if t < c0 {
            present = select(0.0, 1.0, u01(hash_u(hd + 2u)) < t / c0);
        } else {
            w = min(max(w, t * spl), sp.width * 1.9);
        }
        cov = line_cov(df, w * mix(0.35, 1.0, taper)) * present * pressure;
    } else {
        // Ink: continuous lines whose width carries the tone, with the odd
        // pen lift.
        let gap = select(1.0, 0.0, along < 0.035 && u01(hd) < 0.6);
        let w = min(tgt * spl * (0.85 + 0.3 * u01(hd)), min(sp.width * 1.7, 0.7 * spl));
        let fade = clamp(w / 0.45, 0.0, 1.0);
        cov = line_cov(df, max(w, 0.45)) * fade * gap;
    }
    // Lines closer than ~1.5 px can't be drawn: show their average tone.
    let fine = smoothstep(2.6, 1.3, spl);
    return mix(cov, tgt * 0.85, fine);
}

// Combined coverage of up to three hatching families for darkness `d`.
fn hatch(s: Surf, d: f32, sp: StrokeParams, fam_base: u32) -> f32 {
    let f0 = family(s, 0u, sp.kind);
    let f1 = family(s, 1u, sp.kind);
    let f2 = family(s, 2u, sp.kind);
    let t = family_targets(s, d, f0, f1, f2);
    let c0 = stroke_field(s, f0, fam_base, t.x, sp);
    let c1 = stroke_field(s, f1, fam_base + 1u, t.y, sp);
    let c2 = stroke_field(s, f2, fam_base + 2u, t.z, sp);
    return 1.0 - (1.0 - c0) * (1.0 - c1) * (1.0 - c2);
}

// --- spherical Fibonacci stipple -------------------------------------------------

const PHI: f32 = 1.6180339887;
// round(2^32 / PHI): i * GOLDEN_U wraps to fract(i * PHI) * 2^32 exactly.
const GOLDEN_U: u32 = 2654435769u;

fn frac_phi(i: u32) -> f32 {
    return f32(i * GOLDEN_U) * 2.3283064365386963e-10;
}

fn sf_point(i: u32, n: f32) -> vec3<f32> {
    let phi = TAU * frac_phi(i);
    let z = 1.0 - (2.0 * f32(i) + 1.0) / n;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3<f32>(cos(phi) * r, sin(phi) * r, z);
}

// Index of the spherical Fibonacci point (of `n`) nearest the unit vector
// `p` (Keinert et al. 2015, "Spherical Fibonacci Mapping").
fn sf_nearest(p: vec3<f32>, n: f32) -> u32 {
    let m = 1.0 - 1.0 / n;
    let phi = min(atan2(p.y, p.x), PI);
    let cos_t = p.z;
    let k = max(2.0, floor(log(n * PI * sqrt(5.0) * (1.0 - cos_t * cos_t)) / log(PHI * PHI)));
    let fk = pow(PHI, k) / sqrt(5.0);
    let f0 = round(fk);
    let f1 = round(fk * PHI);
    let ka = vec2<f32>(2.0 * f0 / n, 2.0 * f1 / n);
    let kb = vec2<f32>(
        TAU * (frac_phi(u32(f0) + 1u) - (PHI - 1.0)),
        TAU * (frac_phi(u32(f1) + 1u) - (PHI - 1.0)),
    );
    let det = ka.y * kb.x - ka.x * kb.y;
    let q = vec2<f32>(phi, cos_t - m);
    let c = floor(vec2<f32>(ka.y * q.x + kb.y * q.y, -ka.x * q.x - kb.x * q.y) / det);
    var best = 0u;
    var best_d = 1e9;
    for (var s = 0u; s < 4u; s = s + 1u) {
        let uv = vec2<f32>(f32(s & 1u), f32(s >> 1u));
        let fi = round(dot(vec2<f32>(f0, f1), uv + c));
        if fi < 0.0 || fi > n - 1.0 {
            continue;
        }
        let i = u32(fi);
        let d = distance(sf_point(i, n), p);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    return best;
}

fn screen_dist(s: Surf, world: vec3<f32>) -> f32 {
    let d = world - s.x;
    return length(d - s.v * dot(d, s.v)) * s.ppn;
}

// Stipple threshold band of level `l`: sparse coarse dots come first, the
// denser levels join in darker tones.
fn stipple_band(l: u32) -> vec2<f32> {
    if l == 0u {
        return vec2<f32>(0.02, 0.24);
    }
    if l == 1u {
        return vec2<f32>(0.16, 0.5);
    }
    return vec2<f32>(0.4, 0.95);
}

fn stipple_spacing(l: u32) -> f32 {
    if l == 0u {
        return 2.1;
    }
    if l == 1u {
        return 1.45;
    }
    return 1.0;
}

fn stipple(p: Prim, s: Surf, ao: f32) -> f32 {
    let base_sp = frame.scale.w;
    let dot_r = 0.48 * frame.scale.z;
    var cov = 0.0;
    let value = s.pig.a;
    if !s.cyl {
        let q = random_quat(s.seed);
        let pu = quat_rotate(q, s.n);
        for (var l = 0u; l < 3u; l = l + 1u) {
            let spacing = base_sp * stipple_spacing(l);
            let rm = s.radius * frame.scale.y / spacing;
            // Quarter-octave steps: the lattice only changes while zooming.
            let n_ideal = max(4.0 * PI * rm * rm, 8.0);
            let n = round(exp2(round(log2(n_ideal) * 4.0) * 0.25));
            let j = sf_nearest(pu, n);
            let du = sf_point(j, n);
            let dn = quat_inv_rotate(q, du);
            if dot(dn, s.v) < 0.0 {
                continue;
            }
            let world = p.p0.xyz + dn * s.radius;
            let dist = screen_dist(s, world);
            let h = hash3u(s.seed, l + 100u, j);
            let band = stipple_band(l);
            let tau = mix(band.x, band.y, u01(h));
            let dd = min(1.0, 1.25 * mono_dark(value, tone_at(dn, s.v, ao)));
            if dd > tau {
                let r = dot_r * (0.8 + 0.4 * u01(hash_u(h))) * (0.85 + 0.35 * dd);
                cov = max(cov, clamp(r - dist + 0.5, 0.0, 1.0));
            }
        }
        return cov;
    }
    // Cylinders unroll without distortion: a jittered grid around and along.
    let a = p.p0.xyz;
    let ba = p.p1.xyz - a;
    let u = normalize(ba);
    var helper = vec3<f32>(0.0, 0.0, 1.0);
    if abs(u.z) > 0.9 {
        helper = vec3<f32>(1.0, 0.0, 0.0);
    }
    let bv = normalize(cross(u, helper));
    let bw = cross(u, bv);
    let theta = atan2(dot(s.n, bw), dot(s.n, bv));
    let axial = dot(s.local, u);
    for (var l = 0u; l < 3u; l = l + 1u) {
        let spacing = base_sp * stipple_spacing(l);
        let k = frame.scale.y / spacing;
        let around = max(3.0, round(TAU * s.radius * k));
        let uvp = vec2<f32>((theta / TAU + 0.5) * around, axial * k);
        let cell = floor(uvp);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cx = cell.x + f32(dx);
                let cy = cell.y + f32(dy);
                let wrapped = cx - around * floor(cx / around);
                let h = hash3u(s.seed + l * 7919u, bitcast<u32>(i32(wrapped)), bitcast<u32>(i32(cy)));
                let jit = vec2<f32>(u01(h), u01(hash_u(h))) * 0.8 + 0.1;
                let pt = vec2<f32>(cx, cy) + jit;
                let th = (pt.x / around - 0.5) * TAU;
                let nn = bv * cos(th) + bw * sin(th);
                let world = a + u * (pt.y / k) + nn * s.radius;
                let band = stipple_band(l);
                let tau = mix(band.x, band.y, u01(hash_u(h + 9u)));
                let dd = min(1.0, 1.25 * mono_dark(value, tone_at(nn, s.v, ao)));
                if dd > tau && dot(nn, s.v) > 0.0 {
                    let dist = screen_dist(s, world);
                    let r = dot_r * (0.8 + 0.4 * u01(hash_u(h + 4u))) * (0.85 + 0.35 * dd);
                    cov = max(cov, clamp(r - dist + 0.5, 0.0, 1.0));
                }
            }
        }
    }
    return cov;
}

// --- marker bands ------------------------------------------------------------------

struct Bands {
    // Number of translucent layers over this pixel (1 or 2, fractional at
    // the antialiased edges).
    layers: f32,
    // Per-band opacity jitter.
    jitter: f32,
};

fn marker_bands(s: Surf, f: Family, fam: u32, spacing: f32, overlap: f32) -> Bands {
    let k = frame.scale.y / spacing;
    let fs = dot(s.local, f.a) * k + rand2(s.seed, fam + 60u) * 11.0;
    let g = dot(s.local, f.b) * k;
    let spl = 1.0 / max(field_rate(f.a, s) * k, 1e-4);
    let band = floor(fs);
    let bi = bitcast<u32>(i32(band));
    let fr = fs - band;
    // The overlap strip at the lower edge of this band and the upper edge
    // of the previous one wanders a little along the stroke.
    let wander = overlap * (0.55 + 0.9 * vnoise2(vec2<f32>(g * 0.12, band * 3.1), s.seed + fam));
    let lo = line_cov((fr - 0.5 * wander) * spl, wander * spl);
    var b: Bands;
    b.layers = 1.0 + lo * smoothstep(1.2, 2.5, spl);
    b.jitter = u01(hash3u(s.seed, fam + 70u, bi));
    return b;
}

// --- styles ------------------------------------------------------------------------

fn graphite_params() -> StrokeParams {
    var sp: StrokeParams;
    sp.spacing = frame.scale.w;
    sp.width = 0.8 * frame.scale.z;
    sp.dash = 4.5;
    sp.wobble = 0.05;
    sp.ink = 0.0;
    sp.kind = 0u;
    return sp;
}

fn shade_graphite(p: Prim, s: Surf, paper: vec3<f32>, px: vec2<f32>, ao: f32) -> vec3<f32> {
    let t = tone_at(s.n, s.v, ao);
    let d = mono_dark(s.pig.a, t);
    let grain = tooth_on(s);
    // A soft, rubbed-in layer of graphite carries the broad tone...
    let smudge = pow(d, 1.25) * 0.62 * (0.55 + 0.45 * grain);
    var col = layer(paper, s.pig.rgb, smudge);
    // ...and the hatching on top catches the paper's tooth.
    let strokes = hatch(s, d * 0.9, graphite_params(), 0u);
    let marks = clamp(strokes * (0.35 + 0.95 * grain), 0.0, 1.0);
    col = layer(col, s.pig.rgb, marks);
    return col;
}

fn shade_colored_pencil(p: Prim, s: Surf, paper: vec3<f32>, px: vec2<f32>, ao: f32) -> vec3<f32> {
    let t = tone_at(s.n, s.v, ao);
    let dn = 1.0 - t.l;
    let grain = tooth_on(s);
    var sp = graphite_params();
    sp.width = 0.9 * frame.scale.z;
    // A light even layer of the lead's colour...
    let base = (0.38 + 0.3 * dn) * (1.0 - t.hl) * (0.6 + 0.4 * grain);
    var col = layer(paper, s.pig.rgb, base);
    // ...hatched over, heavier in the shade.
    let body = clamp((0.42 + 0.55 * dn) * (1.0 - t.hl), 0.0, 0.95);
    let c1 = hatch(s, body, sp, 0u) * (0.4 + 0.8 * grain);
    col = layer(col, s.pig.rgb, c1);
    // A darker shade of the same hue for the shadow side.
    let shade_pig = s.pig.rgb * mix(vec3<f32>(0.42, 0.44, 0.62), vec3<f32>(0.62), 0.5);
    let sd = smoothstep(0.42, 1.0, dn) * 0.8;
    let c2 = hatch(s, sd, sp, 3u) * (0.35 + 0.8 * grain);
    col = layer(col, shade_pig, c2);
    // Indigo accents in the deepest crevices.
    let deep = smoothstep(0.75, 1.0, dn) * 0.4;
    col = layer(col, vec3<f32>(0.32, 0.33, 0.48), deep * (0.4 + 0.6 * grain));
    return col;
}

fn shade_stipple(p: Prim, s: Surf, paper: vec3<f32>, ao: f32) -> vec3<f32> {
    let cov = stipple(p, s, ao);
    return layer(paper, s.pig.rgb, cov);
}

fn shade_crosshatch(p: Prim, s: Surf, paper: vec3<f32>, ao: f32) -> vec3<f32> {
    let t = tone_at(s.n, s.v, ao);
    let d = mono_dark(s.pig.a, t);
    var col = paper;
    // Watercolour-like wash under the lines for coloured atoms.
    let wash = s.wash.a * (1.0 - 0.85 * t.hl) * (0.55 + 0.45 * (1.0 - t.l));
    col = layer(col, s.wash.rgb, wash);
    var sp: StrokeParams;
    sp.spacing = frame.scale.w;
    sp.width = 0.7 * frame.scale.z;
    sp.dash = 26.0;
    sp.wobble = 0.035;
    sp.ink = 1.0;
    sp.kind = 1u;
    let lines = hatch(s, d * 0.95, sp, 0u);
    col = layer(col, s.pig.rgb, lines);
    return col;
}

fn shade_marker(p: Prim, s: Surf, paper: vec3<f32>, ao: f32) -> vec3<f32> {
    let t = tone_at(s.n, s.v, ao);
    let dn = 1.0 - t.l;
    let f0 = family(s, 0u, 0u);
    let f1 = family(s, 1u, 0u);
    let spacing = frame.scale.w;
    // Strokes run along the first direction; the second takes over only
    // where the first is seen end-on, blended so nothing pops while orbiting.
    let mixw = 1.0 - smoothstep(0.12, 0.4, f0.weight);
    let b0 = marker_bands(s, f0, 0u, spacing, 0.22);
    let b1 = marker_bands(s, f1, 1u, spacing, 0.22);
    let layers = mix(b0.layers, b1.layers, mixw);
    let jitter = mix(b0.jitter, b1.jitter, mixw);

    // The highlight is left unpainted, with the soft edge alcohol ink gives.
    let hl_edge = 0.12 * (vnoise3(s.local * frame.scale.y / (frame.scale.z * 6.0), s.seed + 9u) - 0.5);
    let unpainted = smoothstep(0.08, 0.7, t.hl + hl_edge);
    let alpha = (0.5 + 0.12 * jitter) * (1.0 - unpainted);
    let base = mix(vec3<f32>(1.0), s.pig.rgb, alpha);
    var col = paper * pow(base, vec3<f32>(layers));

    // Shadow layer: same hue, darker, its own stroke direction and a
    // slightly wavering edge.
    let edge = 0.5 + 0.08 * (vnoise3(s.local * frame.scale.y / (spacing * 3.0), s.seed) - 0.5);
    let shadow = smoothstep(edge - 0.03, edge + 0.03, dn);
    let b2 = marker_bands(s, f1, 2u, spacing * 1.3, 0.2);
    let shade_pig = s.pig.rgb * s.pig.rgb * 0.9 + vec3<f32>(0.02, 0.03, 0.08);
    let shade_alpha = 0.55 * shadow;
    col = col * pow(mix(vec3<f32>(1.0), shade_pig, shade_alpha), vec3<f32>(b2.layers));
    // A cool grey accent where atoms crowd each other.
    let deep = smoothstep(0.78, 0.98, dn) * 0.35;
    col = layer(col, vec3<f32>(0.55, 0.58, 0.66), deep);
    return col;
}

fn shade(style: u32, p: Prim, s: Surf, paper: vec3<f32>, px: vec2<f32>) -> vec3<f32> {
    let ao = ambient_occlusion(p, s);
    switch style {
        case 1u: {
            return shade_colored_pencil(p, s, paper, px, ao);
        }
        case 2u: {
            return shade_stipple(p, s, paper, ao);
        }
        case 3u: {
            return shade_crosshatch(p, s, paper, ao);
        }
        case 4u: {
            return shade_marker(p, s, paper, ao);
        }
        default: {
            return shade_graphite(p, s, paper, px, ao);
        }
    }
}

// --- outline -----------------------------------------------------------------------

// Hand-drawn width variation attached to the primitive.
fn line_wobble(p: Prim, dir_world: vec3<f32>, ppn: f32) -> f32 {
    let amount = frame.params.w;
    if amount <= 0.0 {
        return 1.0;
    }
    let r_px = p.p0.w * ppn;
    let freq = clamp(r_px / (9.0 * frame.scale.z), 1.0, 12.0);
    let n = vnoise3(dir_world * freq + vec3<f32>(3.1), p.info.x);
    return max(0.25, 1.0 + amount * (n - 0.5) * 2.0);
}

struct Ink {
    // Line coverage.
    line: f32,
    // Antialiased coverage of a primitive edge on a background pixel.
    fill: f32,
};

const MAX_CAND: u32 = 13u;

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return composite(pos, false);
}

// The translucent layer (per-atom styles): the nearest translucent primitive
// in front of the opaque drawing, drawn the same way, faded by its own
// opacity and with no background, blended over the opaque drawing.
@fragment
fn fs_composite_layer(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return composite(pos, true);
}

// A primitive's own opacity (per-atom styles), stored as f32 bits in info.w.
fn prim_opacity(p: Prim) -> f32 {
    return clamp(bitcast<f32>(p.info.w), 0.0, 1.0);
}

fn composite(pos: vec4<f32>, layer: bool) -> vec4<f32> {
    let pxf = pos.xy;
    let pxi = vec2<i32>(floor(pxf));
    let style = frame.counts.x;
    let draft = (frame.counts.w & FLAG_DRAFT) != 0u;
    let w_line = frame.params.x;
    let id0 = load_id(pxi);
    let ray = pixel_ray(pxf);

    // Primitives near this pixel: its own and those whose edges could reach
    // it within the line width.
    var cand: array<u32, 13>;
    var nc = 0u;
    let reach = max(1.0, ceil(0.5 * max(w_line, 1.0) + 1.0));
    let r2 = max(1.0, round(reach * 0.5));
    let n_ring = select(12u, 8u, draft);
    for (var k = 0u; k < n_ring; k = k + 1u) {
        var off: vec2<f32>;
        if k < 8u {
            let ang = f32(k) * 0.785398;
            off = vec2<f32>(cos(ang), sin(ang)) * reach;
        } else {
            let ang = f32(k - 8u) * 1.570796 + 0.785398;
            off = vec2<f32>(cos(ang), sin(ang)) * r2;
        }
        let id = load_id(pxi + vec2<i32>(round(off)));
        if id == 0u || id == id0 {
            continue;
        }
        var seen = false;
        for (var j = 0u; j < nc; j = j + 1u) {
            if cand[j] == id {
                seen = true;
            }
        }
        if !seen && nc < MAX_CAND {
            cand[nc] = id;
            nc = nc + 1u;
        }
    }

    // --- the surface itself ---
    var has_surface = false;
    var t_a = 1e30;
    var prim_a: Prim;
    if id0 != 0u {
        prim_a = prims[id0 - 1u];
        let t = hit_prim(ray, prim_a);
        if t > 0.0 {
            has_surface = true;
            t_a = t;
        }
    }

    let paper = paper_color(pxf);
    var inside_col = paper;
    if (frame.counts.w & FLAG_TRANSPARENT) != 0u {
        inside_col = vec3<f32>(1.0);
    }
    var surf_col = inside_col;
    if has_surface {
        let s = make_surf(prim_a, ray, t_a, prim_a.info.x);
        surf_col = shade(style, prim_a, s, inside_col, pxf);
    }

    // --- outlines ---
    var line = 0.0;
    var fill = 0.0;
    var rim_hidden = false;
    let wobble_on = frame.params.w > 0.0;
    var ray_x: Ray;
    var ray_y: Ray;
    var have_offsets = false;
    for (var j = 0u; j < nc; j = j + 1u) {
        let px_id = cand[j] - 1u;
        let q = prims[px_id];
        let t_q = hit_prim(ray, q);
        if t_q <= 0.0 {
            // Missed: this pixel may lie just outside q's silhouette.
            let g = silhouette_gap(ray, q);
            if g.z < 0.5 || g.x < 0.0 {
                continue;
            }
            let sil_point = ray.o + ray.d * g.y;
            let ppn = px_per_nm_at(sil_point);
            let d = g.x * ppn;
            if has_surface && g.y >= t_a {
                continue;
            }
            var w = w_line;
            if wobble_on && !prim_is_cylinder(q) {
                w = w * line_wobble(q, normalize(sil_point - q.p0.xyz), ppn);
            }
            line = max(line, line_cov(d, w));
            if !has_surface {
                fill = max(fill, clamp(0.5 - d, 0.0, 1.0));
            }
        } else if has_surface {
            if t_q < t_a {
                continue;
            }
            // q is hidden behind the visible surface here; the boundary
            // between the two is their intersection curve, where the depth
            // difference changes sign. Its distance in pixels comes from the
            // difference's screen gradient.
            if !have_offsets {
                ray_x = pixel_ray(pxf + vec2<f32>(1.0, 0.0));
                ray_y = pixel_ray(pxf + vec2<f32>(0.0, 1.0));
                have_offsets = true;
            }
            let diff = t_q - t_a;
            var grad = vec2<f32>(0.0);
            var valid = 0.0;
            let ax = hit_prim(ray_x, prim_a);
            let qx = hit_prim(ray_x, q);
            if ax > 0.0 && qx > 0.0 {
                grad.x = (qx - ax) - diff;
                valid = valid + 1.0;
            }
            let ay = hit_prim(ray_y, prim_a);
            let qy = hit_prim(ray_y, q);
            if ay > 0.0 && qy > 0.0 {
                grad.y = (qy - ay) - diff;
                valid = valid + 1.0;
            }
            let gl = length(grad);
            if valid > 0.0 && gl > 1e-9 {
                let d = diff / gl;
                line = max(line, line_cov(d, w_line));
            }
        }
        // Does q cover the visible surface's own rim near here?
        if has_surface && t_q > 0.0 {
            let ga = silhouette_gap(ray, prim_a);
            if t_q < ga.y {
                rim_hidden = true;
            }
        }
    }
    // The visible primitive's own silhouette, drawn inside its edge.
    if has_surface && !rim_hidden {
        let ga = silhouette_gap(ray, prim_a);
        if ga.z > 0.5 {
            let sil_point = ray.o + ray.d * ga.y;
            let ppn = px_per_nm_at(sil_point);
            let inside = -ga.x * ppn;
            var w = w_line;
            if wobble_on && !prim_is_cylinder(prim_a) {
                w = w * line_wobble(prim_a, normalize(sil_point - prim_a.p0.xyz), ppn);
            }
            line = max(line, line_cov(inside, w));
        }
    }
    if w_line <= 0.0 {
        line = 0.0;
    }

    var line_alpha = line * frame.outline_color.a;
    if style == STYLE_GRAPHITE || style == STYLE_COLORED_PENCIL {
        line_alpha = line_alpha * (0.55 + 0.6 * tooth(pxf));
    }
    line_alpha = clamp(line_alpha, 0.0, 1.0);

    // --- compose: background, then the molecule (paper inside, marks, ink) ---
    var mol_a = 0.0;
    var mol_rgb = vec3<f32>(0.0);
    if has_surface {
        mol_a = 1.0;
        mol_rgb = surf_col;
    } else {
        mol_a = fill;
        mol_rgb = inside_col;
    }
    // Ink over the molecule layer (straight alpha "over").
    let out_a = line_alpha + mol_a * (1.0 - line_alpha);
    var out_rgb = mol_rgb;
    if out_a > 1e-5 {
        out_rgb = (frame.outline_color.rgb * line_alpha + mol_rgb * mol_a * (1.0 - line_alpha)) / out_a;
    }
    var mol_alpha = out_a * frame.params.z;

    var bg_rgb = frame.bg.rgb;
    var bg_a = frame.bg.a;
    if layer {
        // The layer's own opacity: the visible primitive's, else (ink and
        // fill just outside a silhouette) the most opaque one nearby.
        var opacity = 0.0;
        if has_surface {
            opacity = prim_opacity(prim_a);
        } else {
            for (var j = 0u; j < nc; j = j + 1u) {
                opacity = max(opacity, prim_opacity(prims[cand[j] - 1u]));
            }
        }
        mol_alpha = mol_alpha * opacity;
        bg_a = 0.0;
    }
    if (frame.counts.w & FLAG_PAPER_TEXTURE) != 0u && bg_a > 0.0 {
        bg_rgb = paper;
    }
    // Premultiplied result.
    let rgb_p = out_rgb * mol_alpha + bg_rgb * bg_a * (1.0 - mol_alpha);
    let a = mol_alpha + bg_a * (1.0 - mol_alpha);
    return vec4<f32>(rgb_p, a);
}
