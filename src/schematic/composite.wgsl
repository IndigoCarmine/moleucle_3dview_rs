// Resolve pass of the schematic renderer: box-filters the supersampled,
// linear, premultiplied scene, fades it by the molecule opacity, lays it over
// the background and writes gamma-encoded premultiplied RGBA8 — the output
// contract every MoleculeRenderer shares.

struct Composite {
    // Background, linear and premultiplied.
    background: vec4<f32>,
    // x: supersample factor, y: molecule opacity, z: 1 to write straight
    // (non-premultiplied) alpha for an image export instead of the
    // premultiplied texture egui expects.
    params: vec4<f32>,
};

@group(0) @binding(0)
var scene: texture_2d<f32>;

@group(0) @binding(1)
var<uniform> comp: Composite;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // One triangle covering the whole target.
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn encode(c: f32) -> f32 {
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let ss = i32(comp.params.x);
    let base = vec2<i32>(floor(pos.xy)) * ss;
    var sum = vec4<f32>(0.0);
    for (var dy = 0; dy < ss; dy = dy + 1) {
        for (var dx = 0; dx < ss; dx = dx + 1) {
            sum = sum + textureLoad(scene, base + vec2<i32>(dx, dy), 0);
        }
    }
    let mol = sum / f32(ss * ss) * comp.params.y;
    let out = mol + comp.background * (1.0 - mol.a);
    if (out.a <= 1e-6) {
        return vec4<f32>(0.0);
    }
    let straight = clamp(out.rgb / out.a, vec3<f32>(0.0), vec3<f32>(1.0));
    let encoded = vec3<f32>(encode(straight.r), encode(straight.g), encode(straight.b));
    if (comp.params.z > 0.5) {
        return vec4<f32>(encoded, out.a);
    }
    return vec4<f32>(encoded * out.a, out.a);
}
