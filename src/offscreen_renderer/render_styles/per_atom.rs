//! The molecule's geometry when every atom has its own [`AtomStyle`]: each
//! atom in its own mode, each bond half in its atom's mode, opaque and
//! translucent geometry kept apart so the translucent part can be drawn
//! afterwards, back to front.
//!
//! Only built when [`RenderFrameState::atom_styles`] is set; without it the
//! style builders in [`super::circles`] and [`super::sticks`] and the
//! renderer's line builder run exactly as before.

use lin_alg::f32::Vec3;

use super::super::{
    bond_line_offsets, pack_rgba, AtomCrossInstance, BondLineInstance, CylinderInstance,
    MAX_LINE_INSTANCES,
};
use super::circles::{CircleInstance, MAX_IMPOSTOR_INSTANCES};
use super::sticks::MAX_CYLINDER_INSTANCES;
use crate::atom_radii::{ball_stick_radius, default_ball_stick_bond_radius, vdw_radius};
use crate::atom_style::{
    atom_style_at, bond_halves, halves_join, order_back_to_front, AtomMode, DepthItem, DepthRun,
    HalfBond,
};
use crate::frame_state::RenderFrameState;

/// Most draw calls the translucent part of one periodic image may take; past
/// it the back-to-front order is coarsened (see [`order_back_to_front`]).
pub(crate) const MAX_TRANSLUCENT_RUNS: usize = 512;

/// Which pipeline draws a translucent primitive. The order is the drawing
/// order inside one depth slab when the exact order would take too many
/// draws: thin lines first, then sticks, then the balls around them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Line,
    Cross,
    Stick,
    Sphere,
}

impl Kind {
    fn rank(self) -> usize {
        self as usize
    }
}

/// Every instance list of a per-atom frame: what the opaque pass draws, and
/// the translucent primitives in build order (sorted per view by
/// [`TranslucentOrder`]).
#[derive(Default)]
pub(crate) struct PerAtomGeometry {
    pub spheres: Vec<CircleInstance>,
    pub sticks: Vec<CylinderInstance>,
    pub lines: Vec<BondLineInstance>,
    pub crosses: Vec<AtomCrossInstance>,
    pub translucent_spheres: Vec<CircleInstance>,
    pub translucent_sticks: Vec<CylinderInstance>,
    pub translucent_lines: Vec<BondLineInstance>,
    pub translucent_crosses: Vec<AtomCrossInstance>,
    /// Per-atom final colour (straight, every opacity folded into alpha) and
    /// mode, refilled with the geometry.
    colors: Vec<[f32; 4]>,
    modes: Vec<AtomMode>,
    /// Per-atom: a line half was drawn from it (it needs no cross).
    has_line: Vec<bool>,
}

impl PerAtomGeometry {
    pub fn has_translucent(&self) -> bool {
        !(self.translucent_spheres.is_empty()
            && self.translucent_sticks.is_empty()
            && self.translucent_lines.is_empty()
            && self.translucent_crosses.is_empty())
    }

    fn clear(&mut self) {
        self.spheres.clear();
        self.sticks.clear();
        self.lines.clear();
        self.crosses.clear();
        self.translucent_spheres.clear();
        self.translucent_sticks.clear();
        self.translucent_lines.clear();
        self.translucent_crosses.clear();
        self.colors.clear();
        self.modes.clear();
        self.has_line.clear();
    }

    /// Rebuild every list from `frame`, whose `atom_styles` must be set.
    /// `fallback` is the mode of atoms past the end of the style list (the
    /// renderer's drawn style). Capacities are kept across calls.
    pub fn fill(&mut self, frame: &RenderFrameState<'_>, fallback: AtomMode) {
        self.clear();
        let (Some(mol), Some(styles)) = (frame.molecule, frame.atom_styles) else {
            return;
        };

        let n = mol.atoms.len();
        self.colors.reserve(n);
        self.modes.reserve(n);
        for (index, atom) in mol.atoms.iter().enumerate() {
            let style = atom_style_at(styles, index, fallback);
            let base = frame
                .atom_colors
                .and_then(|c| c.get(index).copied())
                .unwrap_or_else(|| {
                    let c = (frame.color_fn)(atom, false);
                    [c.0, c.1, c.2, c.3]
                });
            let alpha = if frame.is_atom_visible(index) {
                (base[3] * frame.molecule_opacity * style.clamped_opacity()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.colors.push([base[0], base[1], base[2], alpha]);
            self.modes.push(style.mode);
        }
        self.has_line.resize(n, false);

        let radius_of = |index: usize, mode: AtomMode| -> f32 {
            let element = &mol.atoms[index].element;
            frame
                .atom_radii
                .and_then(|r| r.get(index).copied())
                .unwrap_or_else(|| match mode {
                    AtomMode::Spheres => vdw_radius(element) * 0.5,
                    _ => ball_stick_radius(element, false),
                })
        };

        // Atoms: a sphere for every visible BallStick and Spheres atom.
        for (index, atom) in mol.atoms.iter().enumerate() {
            let (color, mode) = (self.colors[index], self.modes[index]);
            if color[3] <= 0.0 || mode == AtomMode::Wireframe {
                continue;
            }
            let p = atom.position;
            let instance = CircleInstance {
                center: [p.x, p.y, p.z],
                radius: radius_of(index, mode),
                color,
            };
            let out = if color[3] < 1.0 {
                &mut self.translucent_spheres
            } else {
                &mut self.spheres
            };
            if out.len() < MAX_IMPOSTOR_INSTANCES {
                out.push(instance);
            }
        }

        // Bonds: each half in its own atom's mode.
        let single_radius = default_ball_stick_bond_radius();
        for bond in &mol.bonds {
            let (ia, ib) = bond.endpoints();
            if ia >= n || ib >= n || !frame.is_atom_visible(ia) || !frame.is_atom_visible(ib) {
                continue;
            }
            let Some((a, b)) = mol.bond_endpoints(bond) else {
                continue;
            };
            let len = (b - a).magnitude();
            if len < 1e-3 {
                continue;
            }
            let (ca, cb) = (self.colors[ia], self.colors[ib]);
            let (half_a, half_b) = bond_halves((self.modes[ia], ca[3]), (self.modes[ib], cb[3]));
            let joined = halves_join((half_a, ca[3]), (half_b, cb[3]));
            let mid = (a + b) * 0.5;

            // Lines.
            if joined && half_a == HalfBond::Line {
                self.has_line[ia] = true;
                self.has_line[ib] = true;
                let out = if ca[3] < 1.0 {
                    &mut self.translucent_lines
                } else {
                    &mut self.lines
                };
                if out.len() < MAX_LINE_INSTANCES {
                    out.push(BondLineInstance {
                        a: [a.x, a.y, a.z],
                        color_a: pack_rgba(ca),
                        b: [b.x, b.y, b.z],
                        color_b: pack_rgba(cb),
                    });
                }
            } else {
                for (half, index, end, color) in [(half_a, ia, a, ca), (half_b, ib, b, cb)] {
                    if half != HalfBond::Line {
                        continue;
                    }
                    self.has_line[index] = true;
                    let out = if color[3] < 1.0 {
                        &mut self.translucent_lines
                    } else {
                        &mut self.lines
                    };
                    if out.len() < MAX_LINE_INSTANCES {
                        let packed = pack_rgba(color);
                        out.push(BondLineInstance {
                            a: [end.x, end.y, end.z],
                            color_a: packed,
                            b: [mid.x, mid.y, mid.z],
                            color_b: packed,
                        });
                    }
                }
            }

            // Sticks.
            if half_a != HalfBond::Stick && half_b != HalfBond::Stick {
                continue;
            }
            let dir = (b - a) / len;
            let order = bond.order.max(1) as usize;
            let radius = if order <= 1 {
                single_radius
            } else {
                single_radius * 0.5
            };
            let mut lateral = Vec3::new(1.0, 0.0, 0.0);
            if dir.dot(lateral).abs() > 0.9 {
                lateral = Vec3::new(0.0, 0.0, 1.0);
            }
            lateral = (lateral - dir * lateral.dot(dir)).to_normalized();
            // An opaque stick end is trimmed to just inside its opaque ball,
            // as the global ball-and-stick style does; through a translucent
            // ball the stick inside shows, so it is left whole.
            let ball = |index: usize, color: [f32; 4]| {
                if color[3] < 1.0 {
                    0.0
                } else {
                    radius_of(index, AtomMode::BallStick)
                }
            };
            let (ball_a, ball_b) = (ball(ia, ca), ball(ib, cb));
            for offset in bond_line_offsets(order) {
                let reach = offset.abs() + radius;
                let inset = |ball: f32| (ball * ball - reach * reach).max(0.0).sqrt() * 0.98;
                let shift = lateral * offset;
                if joined {
                    let (inset_a, inset_b) = (inset(ball_a), inset(ball_b));
                    if inset_a + inset_b >= len {
                        continue;
                    }
                    let (sa, sb) = (a + shift + dir * inset_a, b + shift - dir * inset_b);
                    push_stick(
                        if ca[3] < 1.0 {
                            &mut self.translucent_sticks
                        } else {
                            &mut self.sticks
                        },
                        CylinderInstance {
                            a: [sa.x, sa.y, sa.z],
                            radius,
                            b: [sb.x, sb.y, sb.z],
                            split: 0.5 * len - inset_a,
                            color_a: pack_rgba(ca),
                            color_b: pack_rgba(cb),
                        },
                    );
                    continue;
                }
                for (half, end, toward_mid, ball_r, color) in [
                    (half_a, a, dir, ball_a, ca),
                    (half_b, b, dir * -1.0, ball_b, cb),
                ] {
                    if half != HalfBond::Stick {
                        continue;
                    }
                    let start_inset = inset(ball_r);
                    if start_inset >= 0.5 * len {
                        continue;
                    }
                    let start = end + shift + toward_mid * start_inset;
                    let stop = mid + shift;
                    let packed = pack_rgba(color);
                    push_stick(
                        if color[3] < 1.0 {
                            &mut self.translucent_sticks
                        } else {
                            &mut self.sticks
                        },
                        CylinderInstance {
                            a: [start.x, start.y, start.z],
                            radius,
                            b: [stop.x, stop.y, stop.z],
                            split: len,
                            color_a: packed,
                            color_b: packed,
                        },
                    );
                }
            }
        }

        // A Wireframe atom no drawn line reaches is a cross.
        for (index, atom) in mol.atoms.iter().enumerate() {
            let color = self.colors[index];
            if self.modes[index] != AtomMode::Wireframe || color[3] <= 0.0 || self.has_line[index] {
                continue;
            }
            let out = if color[3] < 1.0 {
                &mut self.translucent_crosses
            } else {
                &mut self.crosses
            };
            if out.len() < MAX_LINE_INSTANCES {
                let p = atom.position;
                out.push(AtomCrossInstance {
                    center: [p.x, p.y, p.z],
                    color: pack_rgba(color),
                });
            }
        }
    }
}

fn push_stick(out: &mut Vec<CylinderInstance>, stick: CylinderInstance) {
    if out.len() < MAX_CYLINDER_INSTANCES {
        out.push(stick);
    }
}

/// The translucent primitives of a [`PerAtomGeometry`] laid out for one view:
/// each kind's instances in drawing order, and the draw calls (runs) that
/// draw them back to front.
#[derive(Default)]
pub(crate) struct TranslucentOrder {
    pub spheres: Vec<CircleInstance>,
    pub sticks: Vec<CylinderInstance>,
    pub lines: Vec<BondLineInstance>,
    pub crosses: Vec<AtomCrossInstance>,
    pub runs: Vec<DepthRun<Kind>>,
    items: Vec<DepthItem<Kind>>,
}

impl TranslucentOrder {
    /// Sort `geometry`'s translucent primitives for a camera at `eye` looking
    /// along `forward`, by the view depth of each one's centre (an atom's
    /// centre, a stick's or line's midpoint).
    pub fn sort(&mut self, geometry: &PerAtomGeometry, eye: Vec3, forward: Vec3) {
        let depth = |p: [f32; 3]| (Vec3::new(p[0], p[1], p[2]) - eye).dot(forward);
        let mid = |a: [f32; 3], b: [f32; 3]| {
            [
                (a[0] + b[0]) * 0.5,
                (a[1] + b[1]) * 0.5,
                (a[2] + b[2]) * 0.5,
            ]
        };
        self.items.clear();
        let mut push = |kind: Kind, index: usize, p: [f32; 3]| {
            self.items.push(DepthItem {
                kind,
                index: index as u32,
                depth: depth(p),
            })
        };
        for (i, s) in geometry.translucent_spheres.iter().enumerate() {
            push(Kind::Sphere, i, s.center);
        }
        for (i, s) in geometry.translucent_sticks.iter().enumerate() {
            push(Kind::Stick, i, mid(s.a, s.b));
        }
        for (i, l) in geometry.translucent_lines.iter().enumerate() {
            push(Kind::Line, i, mid(l.a, l.b));
        }
        for (i, c) in geometry.translucent_crosses.iter().enumerate() {
            push(Kind::Cross, i, c.center);
        }

        self.runs = order_back_to_front(&mut self.items, MAX_TRANSLUCENT_RUNS, Kind::rank);

        self.spheres.clear();
        self.sticks.clear();
        self.lines.clear();
        self.crosses.clear();
        for item in &self.items {
            let i = item.index as usize;
            match item.kind {
                Kind::Sphere => self.spheres.push(geometry.translucent_spheres[i]),
                Kind::Stick => self.sticks.push(geometry.translucent_sticks[i]),
                Kind::Line => self.lines.push(geometry.translucent_lines[i]),
                Kind::Cross => self.crosses.push(geometry.translucent_crosses[i]),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom_style::AtomStyle;
    use crate::molecule::{Atom, Bond, Element};
    use crate::offscreen_renderer::RenderStyle;
    use crate::viewer::default_color_fn;
    use crate::Molecule;

    /// Atoms in a row along x, 0.15 nm apart, each bonded to the next.
    fn chain(count: usize) -> Molecule {
        let atoms = (0..count)
            .map(|i| Atom::new(Vec3::new(i as f32 * 0.15, 0.0, 0.0), Element::new("C")))
            .collect();
        let bonds = (0..count.saturating_sub(1))
            .map(|i| Bond::new(i, i + 1, 1))
            .collect();
        Molecule::from_atoms_bonds(atoms, bonds)
    }

    fn build(molecule: &Molecule, styles: &[AtomStyle]) -> PerAtomGeometry {
        let frame = RenderFrameState::new(
            Some(molecule),
            [0.0; 16],
            None,
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            default_color_fn,
            None,
            RenderStyle::BallStick,
            16,
            false,
            1.0,
        )
        .with_atom_styles(Some(styles));
        let mut geometry = PerAtomGeometry::default();
        geometry.fill(&frame, AtomMode::BallStick);
        geometry
    }

    use AtomMode::*;

    #[test]
    fn uniform_ball_and_stick_is_one_split_stick_per_bond() {
        let g = build(&chain(3), &[AtomStyle::opaque(BallStick); 3]);
        assert_eq!(g.spheres.len(), 3);
        assert_eq!(g.sticks.len(), 2);
        assert!(g.lines.is_empty() && g.crosses.is_empty());
        assert!(!g.has_translucent());
    }

    #[test]
    fn a_mixed_bond_is_drawn_half_and_half() {
        // Ball-stick atom 0 bonded to wireframe atom 1.
        let g = build(
            &chain(2),
            &[AtomStyle::opaque(BallStick), AtomStyle::opaque(Wireframe)],
        );
        assert_eq!(g.spheres.len(), 1, "the wireframe atom has no sphere");
        assert_eq!(g.sticks.len(), 1);
        assert_eq!(g.lines.len(), 1);
        assert!(g.crosses.is_empty(), "the wireframe atom has its line");
        // The stick runs from atom 0's ball to the midpoint, the line from
        // atom 1 to the midpoint.
        assert!((g.sticks[0].b[0] - 0.075).abs() < 1e-6);
        assert!(g.sticks[0].a[0] > 0.0 && g.sticks[0].a[0] < 0.075);
        assert!((g.lines[0].a[0] - 0.15).abs() < 1e-6);
        assert!((g.lines[0].b[0] - 0.075).abs() < 1e-6);
    }

    #[test]
    fn a_spheres_atom_draws_no_stick_on_its_half() {
        let g = build(
            &chain(2),
            &[AtomStyle::opaque(Spheres), AtomStyle::opaque(BallStick)],
        );
        assert_eq!(g.spheres.len(), 2);
        assert_eq!(g.sticks.len(), 1, "only atom 1's half");
        assert!((g.sticks[0].b[0] - 0.075).abs() < 1e-6);
        // The Spheres atom is drawn at the Circles radius.
        assert!((g.spheres[0].radius - vdw_radius("C") * 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_lone_wireframe_atom_is_a_cross() {
        // Bonded to a sphere, a wireframe atom still draws its half line,
        // so it needs no cross.
        let g = build(
            &chain(2),
            &[AtomStyle::opaque(Wireframe), AtomStyle::opaque(Spheres)],
        );
        assert_eq!((g.lines.len(), g.crosses.len()), (1, 0));
        // With no bond at all it is a cross.
        let lone = build(&chain(1), &[AtomStyle::opaque(Wireframe)]);
        assert_eq!((lone.lines.len(), lone.crosses.len()), (0, 1));
    }

    #[test]
    fn translucent_atoms_and_their_halves_go_to_the_translucent_lists() {
        let g = build(
            &chain(2),
            &[AtomStyle::opaque(BallStick), AtomStyle::new(BallStick, 0.5)],
        );
        assert_eq!((g.spheres.len(), g.translucent_spheres.len()), (1, 1));
        assert_eq!((g.sticks.len(), g.translucent_sticks.len()), (1, 1));
        assert_eq!(g.translucent_spheres[0].color[3], 0.5);
        // The translucent half runs untrimmed from its atom's centre.
        assert!((g.translucent_sticks[0].a[0] - 0.15).abs() < 1e-6);
    }

    #[test]
    fn an_invisible_atom_draws_nothing_but_its_neighbour_keeps_its_half() {
        let g = build(
            &chain(2),
            &[AtomStyle::new(BallStick, 0.0), AtomStyle::opaque(BallStick)],
        );
        assert_eq!(g.spheres.len(), 1);
        assert_eq!(g.sticks.len(), 1);
        assert!(!g.has_translucent());
    }

    #[test]
    fn the_translucent_order_is_back_to_front() {
        let g = build(
            &chain(3),
            &[
                AtomStyle::new(Spheres, 0.5),
                AtomStyle::new(Spheres, 0.5),
                AtomStyle::new(Spheres, 0.5),
            ],
        );
        let mut order = TranslucentOrder::default();
        // Looking down +x from x = -1: atom 2 is the farthest.
        order.sort(&g, Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        let xs: Vec<f32> = order.spheres.iter().map(|s| s.center[0]).collect();
        assert_eq!(xs, vec![0.3, 0.15, 0.0]);
        assert_eq!(order.runs.len(), 1);
        // From the other side the order flips.
        order.sort(&g, Vec3::new(1.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0));
        let xs: Vec<f32> = order.spheres.iter().map(|s| s.center[0]).collect();
        assert_eq!(xs, vec![0.0, 0.15, 0.3]);
    }
}
