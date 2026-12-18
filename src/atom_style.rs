//! Per-atom drawing modes and opacity: [`AtomStyle`].
//!
//! A host that splits a model into parts (PDB residues, segments, chains)
//! can draw each part its own way by giving every atom an [`AtomStyle`]
//! through [`crate::MoleculeViewer::set_atom_styles`] (or
//! [`crate::InteractiveMoleculeViewport::set_atom_styles`], or
//! [`crate::RenderFrameState::with_atom_styles`] when driving a renderer
//! directly). `None`, the default, draws every atom in the renderer's global
//! style, exactly as before the list existed, and costs nothing.
//!
//! With a list, each atom is drawn in its own [`AtomMode`], and a bond is
//! drawn half and half: each half in the mode of the atom at its end, the way
//! its colours are already split. [`AtomStyle::opacity`] fades an atom and its
//! bond halves; translucent geometry is drawn after the opaque geometry,
//! sorted back to front, so the atoms behind show through.
//!
//! Every renderer reads the list; each maps the modes onto its own styles (see
//! [`AtomMode`]).

use crate::offscreen_renderer::RenderStyle;

/// How one atom (and its halves of its bonds) is drawn.
///
/// What each renderer draws for a mode:
///
/// | | `OffscreenRenderer` | `PresentationRenderer` | `SketchRenderer` | `SchematicRenderer` |
/// |---|---|---|---|---|
/// | `BallStick` | ball + stick halves ([`RenderStyle::BallStick`]) | ball & stick | ball & stick | the skeleton stroke as usual |
/// | `Spheres` | sphere, no stick ([`RenderStyle::Circles`]) | van der Waals sphere | sphere, no stick (`Circles`) | beads on the part's atoms |
/// | `Wireframe` | line halves, a cross when unbonded ([`RenderStyle::Wireframe`]) | licorice | licorice (its `Wireframe`) | a thin stroke |
///
/// Per-atom radii ([`crate::MoleculeViewer::set_atom_radii`]) still size the
/// spheres of `BallStick` and `Spheres` atoms wherever a renderer honours them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AtomMode {
    /// A ball at the ball-and-stick radius, with sticks on its bond halves.
    #[default]
    BallStick,
    /// A sphere as the `Circles` style draws it (half the van der Waals
    /// radius unless a per-atom radius is set — set it to the van der Waals
    /// radius for space filling), and no stick on its bond halves.
    Spheres,
    /// No sphere: its bond halves are lines, and an atom with no drawn bond
    /// is a small cross.
    Wireframe,
}

impl AtomMode {
    pub const ALL: [AtomMode; 3] = [AtomMode::BallStick, AtomMode::Spheres, AtomMode::Wireframe];

    /// The mode an atom takes in a renderer's global `style`: what an atom
    /// past the end of the per-atom list is drawn as.
    #[allow(deprecated)]
    pub fn from_render_style(style: RenderStyle) -> Self {
        match style {
            RenderStyle::BallStick => AtomMode::BallStick,
            RenderStyle::Circles | RenderStyle::BallOnly => AtomMode::Spheres,
            RenderStyle::Wireframe => AtomMode::Wireframe,
        }
    }

    /// What this mode draws on its half of a bond.
    pub(crate) fn half_bond(self) -> HalfBond {
        match self {
            AtomMode::BallStick => HalfBond::Stick,
            AtomMode::Spheres => HalfBond::None,
            AtomMode::Wireframe => HalfBond::Line,
        }
    }
}

/// One atom's drawing mode and opacity. See the [module docs](self).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomStyle {
    pub mode: AtomMode,
    /// `1.0` is opaque, `0.0` invisible (and not pickable). Multiplies the
    /// atom colour's own alpha and the whole-molecule opacity. Values outside
    /// `0.0..=1.0` are clamped; a non-finite value counts as `1.0`.
    pub opacity: f32,
}

impl Default for AtomStyle {
    /// An opaque ball-and-stick atom.
    fn default() -> Self {
        Self::opaque(AtomMode::BallStick)
    }
}

impl AtomStyle {
    pub const fn new(mode: AtomMode, opacity: f32) -> Self {
        Self { mode, opacity }
    }

    /// `mode`, fully opaque.
    pub const fn opaque(mode: AtomMode) -> Self {
        Self { mode, opacity: 1.0 }
    }

    /// [`Self::opacity`] clamped to `0.0..=1.0` (non-finite: `1.0`).
    pub fn clamped_opacity(&self) -> f32 {
        if self.opacity.is_finite() {
            self.opacity.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

/// The style of atom `index`: its entry in `styles`, or — past the end of the
/// list — an opaque atom in `fallback`, the renderer's global mode. An atom a
/// list does not describe is drawn as if there were no list, rather than
/// vanishing.
#[inline]
pub(crate) fn atom_style_at(styles: &[AtomStyle], index: usize, fallback: AtomMode) -> AtomStyle {
    styles
        .get(index)
        .copied()
        .unwrap_or(AtomStyle::opaque(fallback))
}

/// What one half of a bond is drawn as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HalfBond {
    /// A stick (cylinder) from the atom to the bond's midpoint.
    Stick,
    /// A line from the atom to the bond's midpoint.
    Line,
    /// Nothing: a sphere's half, or an invisible atom's.
    None,
}

/// What the two halves of a bond between atoms of `style_a` and `style_b`
/// are drawn as, given each atom's final alpha (colour, molecule and style
/// opacity together). An invisible atom draws nothing on its half; the other
/// half is drawn as its own atom's mode says.
pub(crate) fn bond_halves(
    (mode_a, alpha_a): (AtomMode, f32),
    (mode_b, alpha_b): (AtomMode, f32),
) -> (HalfBond, HalfBond) {
    let half = |mode: AtomMode, alpha: f32| {
        if alpha > 0.0 {
            mode.half_bond()
        } else {
            HalfBond::None
        }
    };
    (half(mode_a, alpha_a), half(mode_b, alpha_b))
}

/// Whether both halves of a bond can be drawn as one primitive split in the
/// middle (as the global styles draw every bond): the same kind on both
/// sides, and both opaque or both translucent, so they land in the same pass.
pub(crate) fn halves_join(
    (half_a, alpha_a): (HalfBond, f32),
    (half_b, alpha_b): (HalfBond, f32),
) -> bool {
    half_a == half_b && half_a != HalfBond::None && (alpha_a < 1.0) == (alpha_b < 1.0)
}

/// One translucent primitive to be ordered back to front: its kind (which
/// pipeline draws it), its index in that kind's list, and its view depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DepthItem<K> {
    pub kind: K,
    pub index: u32,
    /// Distance along the view direction from the eye: larger is farther.
    pub depth: f32,
}

/// A run of consecutive items of one kind in the drawing order: one draw call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DepthRun<K> {
    pub kind: K,
    /// Range into the kind's sorted list.
    pub start: u32,
    pub end: u32,
}

/// Order `items` back to front (farthest first) and cut the order into runs
/// of one kind, each one draw call.
///
/// Exactly back to front as long as that takes at most `max_runs` draws.
/// Past that (a large translucent region of mixed kinds), the order is cut
/// into slabs of consecutive depth, and inside each slab the kinds are drawn
/// one after the other (in the order of `rank`), each back to front: the
/// number of draws stays bounded and only primitives at nearly the same depth
/// can blend out of order.
///
/// Returns the runs; `per_kind` receives, for each item in drawing order, its
/// original `(kind, index)`, so the caller can lay out each kind's instances
/// in run order.
pub(crate) fn order_back_to_front<K: Copy + Eq>(
    items: &mut [DepthItem<K>],
    max_runs: usize,
    rank: impl Fn(K) -> usize,
) -> Vec<DepthRun<K>> {
    // Farthest first; `total_cmp` keeps NaN depths from poisoning the sort.
    items.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    let mut runs = runs_of(items);
    if runs.len() > max_runs && max_runs >= 4 {
        let slabs = (max_runs / 4).max(1);
        let slab_len = items.len().div_ceil(slabs).max(1);
        let mut keyed: Vec<(usize, usize, DepthItem<K>)> = items
            .iter()
            .enumerate()
            .map(|(position, item)| (position / slab_len, rank(item.kind), *item))
            .collect();
        // Stable: inside one slab and kind, back to front is kept.
        keyed.sort_by_key(|(slab, kind_rank, _)| (*slab, *kind_rank));
        for (slot, (_, _, item)) in items.iter_mut().zip(keyed) {
            *slot = item;
        }
        runs = runs_of(items);
    }
    runs
}

/// Consecutive same-kind stretches of `items`, with ranges counted per kind.
fn runs_of<K: Copy + Eq>(items: &[DepthItem<K>]) -> Vec<DepthRun<K>> {
    // Per-kind position counters; kinds are few, a short list will do.
    let mut counters: Vec<(K, u32)> = Vec::new();
    let mut runs: Vec<DepthRun<K>> = Vec::new();
    for item in items {
        let counter = match counters.iter_mut().find(|(kind, _)| *kind == item.kind) {
            Some((_, count)) => count,
            None => {
                counters.push((item.kind, 0));
                &mut counters.last_mut().expect("just pushed").1
            }
        };
        let position = *counter;
        *counter += 1;
        match runs.last_mut() {
            Some(run) if run.kind == item.kind => run.end = position + 1,
            _ => runs.push(DepthRun {
                kind: item.kind,
                start: position,
                end: position + 1,
            }),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_half_takes_its_own_atoms_mode() {
        use AtomMode::*;
        assert_eq!(
            bond_halves((BallStick, 1.0), (Wireframe, 1.0)),
            (HalfBond::Stick, HalfBond::Line)
        );
        assert_eq!(
            bond_halves((Spheres, 1.0), (BallStick, 0.5)),
            (HalfBond::None, HalfBond::Stick)
        );
        assert_eq!(
            bond_halves((Wireframe, 1.0), (Spheres, 1.0)),
            (HalfBond::Line, HalfBond::None)
        );
        // An invisible atom draws nothing on its half; the other keeps its own.
        assert_eq!(
            bond_halves((BallStick, 0.0), (BallStick, 1.0)),
            (HalfBond::None, HalfBond::Stick)
        );
    }

    #[test]
    fn halves_join_only_when_alike_and_in_the_same_pass() {
        assert!(halves_join((HalfBond::Stick, 1.0), (HalfBond::Stick, 1.0)));
        assert!(halves_join((HalfBond::Line, 0.3), (HalfBond::Line, 0.7)));
        assert!(!halves_join((HalfBond::Stick, 1.0), (HalfBond::Stick, 0.5)));
        assert!(!halves_join((HalfBond::Stick, 1.0), (HalfBond::Line, 1.0)));
        assert!(!halves_join((HalfBond::None, 1.0), (HalfBond::None, 1.0)));
    }

    #[test]
    fn atoms_past_the_list_take_the_global_mode_opaque() {
        let styles = [AtomStyle::new(AtomMode::Wireframe, 0.25)];
        assert_eq!(
            atom_style_at(&styles, 0, AtomMode::Spheres),
            AtomStyle::new(AtomMode::Wireframe, 0.25)
        );
        assert_eq!(
            atom_style_at(&styles, 5, AtomMode::Spheres),
            AtomStyle::opaque(AtomMode::Spheres)
        );
        #[allow(deprecated)]
        let ball_only = AtomMode::from_render_style(RenderStyle::BallOnly);
        assert_eq!(ball_only, AtomMode::Spheres);
    }

    #[test]
    fn opacity_is_clamped_and_nan_is_opaque() {
        assert_eq!(
            AtomStyle::new(AtomMode::Spheres, 2.0).clamped_opacity(),
            1.0
        );
        assert_eq!(
            AtomStyle::new(AtomMode::Spheres, -1.0).clamped_opacity(),
            0.0
        );
        assert_eq!(
            AtomStyle::new(AtomMode::Spheres, f32::NAN).clamped_opacity(),
            1.0
        );
    }

    fn item(kind: u8, index: u32, depth: f32) -> DepthItem<u8> {
        DepthItem { kind, index, depth }
    }

    #[test]
    fn translucent_items_are_drawn_farthest_first() {
        let mut items = vec![item(0, 0, 1.0), item(0, 1, 3.0), item(0, 2, 2.0)];
        let runs = order_back_to_front(&mut items, 64, |k| k as usize);
        let order: Vec<u32> = items.iter().map(|i| i.index).collect();
        assert_eq!(order, vec![1, 2, 0]);
        assert_eq!(
            runs,
            vec![DepthRun {
                kind: 0,
                start: 0,
                end: 3
            }]
        );
    }

    #[test]
    fn interleaved_kinds_become_runs_counted_per_kind() {
        // Far sphere (kind 1), then a stick (kind 0), then two near spheres.
        let mut items = vec![
            item(1, 0, 1.0),
            item(1, 1, 1.5),
            item(0, 0, 2.0),
            item(1, 2, 3.0),
        ];
        let runs = order_back_to_front(&mut items, 64, |k| k as usize);
        assert_eq!(
            runs,
            vec![
                DepthRun {
                    kind: 1,
                    start: 0,
                    end: 1
                },
                DepthRun {
                    kind: 0,
                    start: 0,
                    end: 1
                },
                DepthRun {
                    kind: 1,
                    start: 1,
                    end: 3
                },
            ]
        );
        let order: Vec<(u8, u32)> = items.iter().map(|i| (i.kind, i.index)).collect();
        assert_eq!(order, vec![(1, 2), (0, 0), (1, 1), (1, 0)]);
    }

    #[test]
    fn too_many_runs_are_bounded_by_depth_slabs() {
        // Alternating kinds: one run per item if sorted exactly.
        let mut items: Vec<DepthItem<u8>> = (0..1000)
            .map(|i| item((i % 2) as u8, i / 2, i as f32))
            .collect();
        let runs = order_back_to_front(&mut items, 16, |k| k as usize);
        assert!(runs.len() <= 16, "{} runs", runs.len());
        // Still roughly back to front: the first item drawn is from the
        // farthest slab, the last from the nearest.
        assert!(items[0].depth > 900.0);
        assert!(items[999].depth < 100.0);
        // Every item is still there exactly once.
        let mut seen: Vec<(u8, u32)> = items.iter().map(|i| (i.kind, i.index)).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 1000);
        // Runs cover each kind's list contiguously from zero.
        for kind in 0..2u8 {
            let mut next = 0;
            for run in runs.iter().filter(|r| r.kind == kind) {
                assert_eq!(run.start, next);
                next = run.end;
            }
            assert_eq!(next, 500);
        }
    }
}
