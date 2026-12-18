//! CPU side of the sketch renderer: the primitive table (atom spheres, bond
//! cylinders) and the per-atom neighbour lists used for contact shading.

use super::palette::{paint, Paint};
use super::SketchStyle;
use crate::atom_radii::{ball_stick_radius, default_ball_stick_bond_radius, vdw_radius};
use crate::atom_style::{atom_style_at, AtomMode};
use crate::frame_state::RenderFrameState;
use crate::offscreen_renderer::RenderStyle;
use std::collections::HashMap;

/// Sticks (and atoms) of the licorice look the sketch renderer draws for
/// [`RenderStyle::Wireframe`], in nm.
pub(crate) const LICORICE_RADIUS: f32 = 0.026;

/// At most this many neighbours shade an atom.
pub(crate) const MAX_NEIGHBOURS: usize = 10;

/// One atom sphere or bond cylinder, as the shaders see it (see `Prim` in
/// `common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuPrim {
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub pig_a: [f32; 4],
    pub pig_b: [f32; 4],
    pub wash_a: [f32; 4],
    pub wash_b: [f32; 4],
    pub info: [u32; 4],
}

/// Everything uploaded for one molecule state.
#[derive(Default)]
pub(crate) struct SceneData {
    /// Spheres first, then cylinders; within each, the opaque ones first.
    pub prims: Vec<GpuPrim>,
    pub neighbours: Vec<u32>,
    pub n_spheres: u32,
    pub n_cylinders: u32,
    /// How many of the spheres and of the cylinders are opaque. The rest
    /// (only with per-atom styles) are drawn as a translucent layer.
    pub n_opaque_spheres: u32,
    pub n_opaque_cylinders: u32,
    /// Centre of the visible atoms (primary image), where the global mark
    /// scale is measured.
    pub focus: [f32; 3],
}

fn pigment4(p: &Paint) -> [f32; 4] {
    [p.pigment[0], p.pigment[1], p.pigment[2], p.value]
}

fn wash4(p: &Paint) -> [f32; 4] {
    [p.wash[0], p.wash[1], p.wash[2], p.wash_strength]
}

fn seed(index: usize, image: usize, salt: u32) -> u32 {
    let mut h = (index as u32)
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add((image as u32).wrapping_mul(0x85eb_ca77))
        ^ salt;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h
}

/// The sphere radius of an atom for `render_style`. The withdrawn
/// `BallOnly` still means space filling here.
#[allow(deprecated)]
pub(crate) fn atom_radius(render_style: RenderStyle, element: &str) -> f32 {
    match render_style {
        RenderStyle::BallOnly => vdw_radius(element),
        RenderStyle::Circles => 0.5 * vdw_radius(element),
        RenderStyle::BallStick => ball_stick_radius(element, false),
        RenderStyle::Wireframe => LICORICE_RADIUS,
    }
}

#[allow(deprecated)]
fn bond_radius(render_style: RenderStyle) -> Option<f32> {
    match render_style {
        RenderStyle::BallStick => Some(default_ball_stick_bond_radius()),
        RenderStyle::Wireframe => Some(LICORICE_RADIUS),
        RenderStyle::Circles | RenderStyle::BallOnly => None,
    }
}

/// The sketch's own style an atom of per-atom `mode` is drawn in: its
/// ball-and-stick, its `Circles` spheres (no stick), its licorice for
/// wireframe.
pub(crate) fn render_style_of(mode: AtomMode) -> RenderStyle {
    match mode {
        AtomMode::BallStick => RenderStyle::BallStick,
        AtomMode::Spheres => RenderStyle::Circles,
        AtomMode::Wireframe => RenderStyle::Wireframe,
    }
}

pub(crate) fn build(
    frame: &RenderFrameState<'_>,
    style: SketchStyle,
    render_style: RenderStyle,
    unit_coloring: bool,
) -> SceneData {
    if frame.atom_styles.is_some() {
        return build_per_atom(frame, style, render_style, unit_coloring);
    }
    let mut out = SceneData::default();
    let Some(mol) = frame.molecule else {
        return out;
    };

    let translations: Vec<lin_alg::f32::Vec3> = match frame.periodic_images {
        Some(images) => images.translations().collect(),
        None => vec![lin_alg::f32::Vec3::new_zero()],
    };

    // Per-atom paint and radius, shared by every image.
    let paints: Vec<Paint> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let unit = if unit_coloring {
                frame
                    .atom_colors
                    .and_then(|c| c.get(i))
                    .map(|c| [c[0], c[1], c[2]])
            } else {
                None
            };
            paint(style, &atom.element, unit)
        })
        .collect();
    let radii: Vec<f32> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            frame
                .atom_radii
                .and_then(|r| r.get(i).copied())
                .filter(|r| r.is_finite() && *r > 0.0)
                .unwrap_or_else(|| atom_radius(render_style, &atom.element))
        })
        .collect();

    let visible: Vec<usize> = (0..mol.atoms.len())
        .filter(|&i| frame.is_atom_visible(i))
        .collect();

    let mut sum = [0.0f64; 3];
    for &i in &visible {
        let p = mol.atoms[i].position;
        sum[0] += p.x as f64;
        sum[1] += p.y as f64;
        sum[2] += p.z as f64;
    }
    if !visible.is_empty() {
        let n = visible.len() as f64;
        out.focus = [
            (sum[0] / n) as f32,
            (sum[1] / n) as f32,
            (sum[2] / n) as f32,
        ];
    }

    out.prims
        .reserve(visible.len() * translations.len() + mol.bonds.len() * translations.len());
    for (image, t) in translations.iter().enumerate() {
        for &i in &visible {
            let atom = &mol.atoms[i];
            let p = atom.position + *t;
            let paint = &paints[i];
            out.prims.push(GpuPrim {
                p0: [p.x, p.y, p.z, radii[i]],
                p1: [0.0, 0.0, 0.0, 0.0],
                pig_a: pigment4(paint),
                pig_b: pigment4(paint),
                wash_a: wash4(paint),
                wash_b: wash4(paint),
                info: [seed(i, image, 0x5eed), 0, 0, 0],
            });
        }
    }
    out.n_spheres = out.prims.len() as u32;

    if let Some(radius) = bond_radius(render_style) {
        for (image, t) in translations.iter().enumerate() {
            for (bi, bond) in mol.bonds.iter().enumerate() {
                let (a, b) = bond.endpoints();
                if a >= mol.atoms.len() || b >= mol.atoms.len() {
                    continue;
                }
                if !frame.is_atom_visible(a) || !frame.is_atom_visible(b) {
                    continue;
                }
                let pa = mol.atoms[a].position + *t;
                let pb = mol.atoms[b].position + *t;
                let r = radius.min(radii[a]).min(radii[b]);
                out.prims.push(GpuPrim {
                    p0: [pa.x, pa.y, pa.z, r],
                    p1: [pb.x, pb.y, pb.z, 1.0],
                    pig_a: pigment4(&paints[a]),
                    pig_b: pigment4(&paints[b]),
                    wash_a: wash4(&paints[a]),
                    wash_b: wash4(&paints[b]),
                    info: [seed(bi, image, 0xb0d5), 0, 0, 0],
                });
            }
        }
    }
    out.n_cylinders = out.prims.len() as u32 - out.n_spheres;
    out.n_opaque_spheres = out.n_spheres;
    out.n_opaque_cylinders = out.n_cylinders;
    finish(&mut out);
    out
}

/// Neighbour lists for the shading, over every sphere.
fn finish(out: &mut SceneData) {
    let (lists, flat) = neighbour_lists(&out.prims[..out.n_spheres as usize]);
    for (prim, (offset, count)) in out.prims.iter_mut().zip(lists) {
        prim.info[1] = offset;
        prim.info[2] = count;
    }
    out.neighbours = flat;
}

/// [`build`] with per-atom styles: each atom in the sketch style its mode
/// maps to ([`render_style_of`]), each bond half in its own atom's (none for
/// a sphere), translucent atoms and halves after the opaque ones with their
/// opacity in `info.w`.
fn build_per_atom(
    frame: &RenderFrameState<'_>,
    style: SketchStyle,
    render_style: RenderStyle,
    unit_coloring: bool,
) -> SceneData {
    let mut out = SceneData::default();
    let (Some(mol), Some(styles)) = (frame.molecule, frame.atom_styles) else {
        return out;
    };
    let n = mol.atoms.len();
    let fallback = AtomMode::from_render_style(render_style);
    let translations: Vec<lin_alg::f32::Vec3> = match frame.periodic_images {
        Some(images) => images.translations().collect(),
        None => vec![lin_alg::f32::Vec3::new_zero()],
    };

    let paints: Vec<Paint> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let unit = if unit_coloring {
                frame
                    .atom_colors
                    .and_then(|c| c.get(i))
                    .map(|c| [c[0], c[1], c[2]])
            } else {
                None
            };
            paint(style, &atom.element, unit)
        })
        .collect();
    // Per atom: its sketch style, radius and opacity (0 for hidden atoms).
    let atoms: Vec<(RenderStyle, f32, f32)> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let atom_style = atom_style_at(styles, i, fallback);
            let drawn = render_style_of(atom_style.mode);
            // Per-atom radii size balls and spheres; a wireframe atom stays
            // a thin licorice joint whatever its radius says.
            let radius = match atom_style.mode {
                AtomMode::Wireframe => LICORICE_RADIUS,
                _ => frame
                    .atom_radii
                    .and_then(|r| r.get(i).copied())
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .unwrap_or_else(|| atom_radius(drawn, &atom.element)),
            };
            let opacity = if frame.is_atom_visible(i) {
                atom_style.clamped_opacity()
            } else {
                0.0
            };
            (drawn, radius, opacity)
        })
        .collect();

    let shown: Vec<usize> = (0..n).filter(|&i| atoms[i].2 > 0.0).collect();
    let mut sum = [0.0f64; 3];
    for &i in &shown {
        let p = mol.atoms[i].position;
        sum[0] += p.x as f64;
        sum[1] += p.y as f64;
        sum[2] += p.z as f64;
    }
    if !shown.is_empty() {
        let count = shown.len() as f64;
        out.focus = [
            (sum[0] / count) as f32,
            (sum[1] / count) as f32,
            (sum[2] / count) as f32,
        ];
    }

    // Spheres: the opaque ones, then the translucent ones.
    for translucent in [false, true] {
        for (image, t) in translations.iter().enumerate() {
            for &i in &shown {
                let (_, radius, opacity) = atoms[i];
                if (opacity < 1.0) != translucent {
                    continue;
                }
                let p = mol.atoms[i].position + *t;
                let paint = &paints[i];
                out.prims.push(GpuPrim {
                    p0: [p.x, p.y, p.z, radius],
                    p1: [0.0, 0.0, 0.0, 0.0],
                    pig_a: pigment4(paint),
                    pig_b: pigment4(paint),
                    wash_a: wash4(paint),
                    wash_b: wash4(paint),
                    info: [seed(i, image, 0x5eed), 0, 0, opacity.to_bits()],
                });
            }
        }
        if !translucent {
            out.n_opaque_spheres = out.prims.len() as u32;
        }
    }
    out.n_spheres = out.prims.len() as u32;

    // Cylinders: whole bonds where both halves are alike, else halves.
    let mut opaque = Vec::new();
    let mut translucent = Vec::new();
    for (image, t) in translations.iter().enumerate() {
        for (bi, bond) in mol.bonds.iter().enumerate() {
            let (a, b) = bond.endpoints();
            if a >= n || b >= n || !frame.is_atom_visible(a) || !frame.is_atom_visible(b) {
                continue;
            }
            let (sa, ra, oa) = atoms[a];
            let (sb, rb, ob) = atoms[b];
            let half = |drawn: RenderStyle, opacity: f32| {
                (opacity > 0.0).then(|| bond_radius(drawn)).flatten()
            };
            let (ha, hb) = (half(sa, oa), half(sb, ob));
            let pa = mol.atoms[a].position + *t;
            let pb = mol.atoms[b].position + *t;
            let seed = seed(bi, image, 0xb0d5);
            let mut push = |prim: GpuPrim, opacity: f32| {
                if opacity < 1.0 {
                    translucent.push(prim);
                } else {
                    opaque.push(prim);
                }
            };
            if ha.is_some() && ha == hb && oa == ob {
                let r = ha.unwrap_or_default().min(ra).min(rb);
                push(
                    GpuPrim {
                        p0: [pa.x, pa.y, pa.z, r],
                        p1: [pb.x, pb.y, pb.z, 1.0],
                        pig_a: pigment4(&paints[a]),
                        pig_b: pigment4(&paints[b]),
                        wash_a: wash4(&paints[a]),
                        wash_b: wash4(&paints[b]),
                        info: [seed, 0, 0, oa.to_bits()],
                    },
                    oa,
                );
                continue;
            }
            let mid = (pa + pb) * 0.5;
            for (radius, end, ball, index, opacity) in [(ha, pa, ra, a, oa), (hb, pb, rb, b, ob)] {
                let Some(radius) = radius else {
                    continue;
                };
                let paint = &paints[index];
                push(
                    GpuPrim {
                        p0: [end.x, end.y, end.z, radius.min(ball)],
                        p1: [mid.x, mid.y, mid.z, 1.0],
                        pig_a: pigment4(paint),
                        pig_b: pigment4(paint),
                        wash_a: wash4(paint),
                        wash_b: wash4(paint),
                        info: [seed, 0, 0, opacity.to_bits()],
                    },
                    opacity,
                );
            }
        }
    }
    out.n_opaque_cylinders = opaque.len() as u32;
    out.n_cylinders = (opaque.len() + translucent.len()) as u32;
    out.prims.extend(opaque);
    out.prims.extend(translucent);
    finish(&mut out);
    out
}

/// For every sphere, the spheres touching or overlapping it (nearest first,
/// at most [`MAX_NEIGHBOURS`]). Returns per-sphere `(offset, count)` into
/// the flat index list.
pub(crate) fn neighbour_lists(spheres: &[GpuPrim]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let max_r = spheres.iter().map(|s| s.p0[3]).fold(0.0f32, f32::max);
    let mut lists = vec![(0u32, 0u32); spheres.len()];
    let mut flat = Vec::new();
    if spheres.is_empty() || max_r <= 0.0 {
        return (lists, flat);
    }
    let reach = 1.15;
    let cell = 2.0 * max_r * reach;
    let key = |p: &[f32; 4]| {
        (
            (p[0] / cell).floor() as i32,
            (p[1] / cell).floor() as i32,
            (p[2] / cell).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for (i, s) in spheres.iter().enumerate() {
        grid.entry(key(&s.p0)).or_default().push(i as u32);
    }
    let mut found: Vec<(f32, u32)> = Vec::new();
    for (i, s) in spheres.iter().enumerate() {
        found.clear();
        let (cx, cy, cz) = key(&s.p0);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &j in bucket {
                        if j as usize == i {
                            continue;
                        }
                        let o = &spheres[j as usize].p0;
                        let d = ((o[0] - s.p0[0]).powi(2)
                            + (o[1] - s.p0[1]).powi(2)
                            + (o[2] - s.p0[2]).powi(2))
                        .sqrt();
                        let contact = (o[3] + s.p0[3]) * reach;
                        if d < contact && d > 1e-6 {
                            found.push((d / contact, j));
                        }
                    }
                }
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found.truncate(MAX_NEIGHBOURS);
        lists[i] = (flat.len() as u32, found.len() as u32);
        flat.extend(found.iter().map(|(_, j)| *j));
    }
    (lists, flat)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere(x: f32, r: f32) -> GpuPrim {
        GpuPrim {
            p0: [x, 0.0, 0.0, r],
            ..Default::default()
        }
    }

    #[test]
    fn neighbours_are_the_touching_spheres_only() {
        let spheres = [sphere(0.0, 0.1), sphere(0.15, 0.1), sphere(1.0, 0.1)];
        let (lists, flat) = neighbour_lists(&spheres);
        assert_eq!(lists[0].1, 1);
        assert_eq!(flat[lists[0].0 as usize], 1);
        assert_eq!(lists[1].1, 1);
        assert_eq!(lists[2].1, 0);
    }

    #[test]
    fn primitive_layout_matches_the_shader() {
        // Seven vec4s, see `Prim` in common.wgsl.
        assert_eq!(std::mem::size_of::<GpuPrim>(), 112);
    }
}
