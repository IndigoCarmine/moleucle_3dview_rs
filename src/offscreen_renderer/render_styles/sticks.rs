//! `BallStick` sticks as cylinder impostor instances.

use lin_alg::f32::Vec3;

use crate::atom_radii::{ball_stick_radius, default_ball_stick_bond_radius};
use crate::frame_state::RenderFrameState;

use super::super::{bond_line_offsets, pack_rgba, CylinderInstance, SAFE_MAX_VERTEX_BUFFER_BYTES};

/// Maximum stick instances per buffer, from the same byte budget as the sphere
/// impostors.
pub(crate) const MAX_CYLINDER_INSTANCES: usize =
    SAFE_MAX_VERTEX_BUFFER_BYTES / std::mem::size_of::<CylinderInstance>();

/// Fill `out` with one cylinder impostor per drawn bond line: a single bond is
/// one stick of the default bond radius, a bond of order `n > 1` is `n`
/// parallel sticks of half that radius, offset sideways exactly as the old
/// mesh path laid them out. Each stick is coloured like the atoms it joins,
/// split at the bond's midpoint.
///
/// With `trim`, each stick is shortened at both ends to just inside the ball
/// it runs into (the ball the style draws: the per-atom radius when one is
/// set, else the element's ball-and-stick radius). Inside an opaque ball a
/// stick can never be seen, and the trimmed quad shades a fraction of the
/// pixels; a stick swallowed whole by its two balls is not drawn at all.
/// Through a translucent ball the inside shows, so the caller passes `false`
/// then.
///
/// `colors` is per-atom scratch (packed straight RGBA, molecule opacity
/// folded in), refilled here and kept by the caller so trajectory playback
/// does not reallocate it. A bond is drawn only when both of its atoms are
/// visible, or it would end in mid-air.
pub(crate) fn fill_stick_instances(
    out: &mut Vec<CylinderInstance>,
    colors: &mut Vec<u32>,
    frame: &RenderFrameState<'_>,
    trim: bool,
) {
    out.clear();
    colors.clear();
    let Some(mol) = frame.molecule else {
        return;
    };
    if mol.bonds.is_empty() {
        return;
    }

    let opacity = frame.molecule_opacity;
    colors.extend(mol.atoms.iter().enumerate().map(|(index, atom)| {
        let base = frame
            .atom_colors
            .and_then(|c| c.get(index).copied())
            .unwrap_or_else(|| {
                let c = (frame.color_fn)(atom, false);
                [c.0, c.1, c.2, c.3]
            });
        pack_rgba([base[0], base[1], base[2], base[3] * opacity])
    }));

    let single_radius = default_ball_stick_bond_radius();
    out.reserve(mol.bonds.len().min(MAX_CYLINDER_INSTANCES));

    'bonds: for bond in &mol.bonds {
        let (index_a, index_b) = bond.endpoints();
        if !frame.is_atom_visible(index_a) || !frame.is_atom_visible(index_b) {
            continue;
        }
        let Some((a, b)) = mol.bond_endpoints(bond) else {
            continue;
        };
        let diff = b - a;
        let len = diff.magnitude();
        if len < 0.001 {
            continue;
        }
        let dir = diff / len;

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

        let (color_a, color_b) = (colors[index_a], colors[index_b]);
        let ball = |index: usize| {
            frame
                .atom_radii
                .and_then(|r| r.get(index).copied())
                .unwrap_or_else(|| ball_stick_radius(&mol.atoms[index].element, false))
        };
        let (ball_a, ball_b) = if trim {
            (ball(index_a), ball(index_b))
        } else {
            (0.0, 0.0)
        };
        for offset in bond_line_offsets(order) {
            if out.len() >= MAX_CYLINDER_INSTANCES {
                break 'bonds;
            }
            // How far along the axis the stick stays inside each ball: every
            // point of its rim, `|offset| + radius` off the bond axis, is
            // inside a ball of radius R up to sqrt(R^2 - (|offset| + radius)^2)
            // from its centre. 2 % is left inside for safety.
            let reach = offset.abs() + radius;
            let inset = |ball: f32| (ball * ball - reach * reach).max(0.0).sqrt() * 0.98;
            let (inset_a, inset_b) = (inset(ball_a), inset(ball_b));
            if inset_a + inset_b >= len {
                continue;
            }
            let shift = lateral * offset;
            let (sa, sb) = (a + shift + dir * inset_a, b + shift - dir * inset_b);
            out.push(CylinderInstance {
                a: [sa.x, sa.y, sa.z],
                radius,
                b: [sb.x, sb.y, sb.z],
                split: 0.5 * len - inset_a,
                color_a,
                color_b,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Bond, Element};
    use crate::offscreen_renderer::render_styles::circles::fill_sphere_instances;
    use crate::offscreen_renderer::RenderStyle;
    use crate::viewer::default_color_fn;
    use crate::Molecule;

    /// A short chain: atoms in a line, bonded to their neighbour.
    fn chain(count: usize) -> Molecule {
        let atoms = (0..count)
            .map(|i| Atom::new(Vec3::new(i as f32 * 0.15, 0.0, 0.0), Element::new("C")))
            .collect();
        let bonds = (0..count.saturating_sub(1))
            .map(|i| Bond::new(i, i + 1, 1))
            .collect();
        Molecule::from_atoms_bonds(atoms, bonds)
    }

    fn frame<'a>(molecule: &'a Molecule, visible: Option<&'a [bool]>) -> RenderFrameState<'a> {
        RenderFrameState::new(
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
        .with_visible_atoms(visible)
    }

    /// `(spheres, sticks)` the ball-and-stick style draws for `molecule`.
    fn counts(molecule: &Molecule, visible: Option<&[bool]>) -> (usize, usize) {
        let frame = frame(molecule, visible);
        let mut spheres = Vec::new();
        fill_sphere_instances(
            &mut spheres,
            frame.molecule,
            frame.color_fn,
            1.0,
            None,
            None,
            frame.visible,
            |_| 0.05,
        );
        let mut sticks = Vec::new();
        fill_stick_instances(&mut sticks, &mut Vec::new(), &frame, false);
        (spheres.len(), sticks.len())
    }

    #[test]
    fn hiding_an_atom_removes_it_and_every_bond_touching_it() {
        let molecule = chain(4);
        assert_eq!(counts(&molecule, None), (4, 3));

        // Hide an interior atom: it takes both of its bonds with it.
        let mut mask = vec![true; 4];
        mask[1] = false;
        assert_eq!(counts(&molecule, Some(&mask)), (3, 1));

        // Hide an end atom: only its single bond goes.
        let mut mask = vec![true; 4];
        mask[3] = false;
        assert_eq!(counts(&molecule, Some(&mask)), (3, 2));
    }

    #[test]
    fn an_all_visible_mask_matches_no_mask() {
        let molecule = chain(4);
        assert_eq!(counts(&molecule, None), counts(&molecule, Some(&[true; 4])));
    }

    #[test]
    fn hiding_everything_draws_nothing() {
        let molecule = chain(4);
        assert_eq!(counts(&molecule, Some(&[false; 4])), (0, 0));
    }

    /// A mask that has fallen out of step with the molecule should show too
    /// much rather than silently blank the view.
    #[test]
    fn a_short_mask_leaves_the_remaining_atoms_visible() {
        let molecule = chain(4);
        // Only atom 0 is described, and it is hidden. Atoms 1..4 stay visible,
        // as do the two bonds between them.
        assert_eq!(counts(&molecule, Some(&[false])), (3, 2));
    }

    /// Bond orders keep the old mesh layout: `n` parallel sticks of half the
    /// single-bond radius, spread sideways about the bond axis.
    #[test]
    fn a_double_bond_is_two_thinner_parallel_sticks() {
        let molecule = Molecule::from_atoms_bonds(
            vec![
                Atom::new(Vec3::new(0.0, 0.0, 0.0), Element::new("C")),
                Atom::new(Vec3::new(0.0, 0.0, 0.13), Element::new("O")),
            ],
            vec![Bond::new(0, 1, 2)],
        );
        let mut sticks = Vec::new();
        fill_stick_instances(&mut sticks, &mut Vec::new(), &frame(&molecule, None), false);

        assert_eq!(sticks.len(), 2);
        let single = default_ball_stick_bond_radius();
        for stick in &sticks {
            assert!((stick.radius - single * 0.5).abs() < 1e-7);
            // Parallel to the bond: the same offset at both ends.
            for k in 0..2 {
                assert!((stick.a[k] - stick.b[k]).abs() < 1e-7);
            }
            assert!((stick.b[2] - stick.a[2] - 0.13).abs() < 1e-6);
        }
        // Mirror images of each other about the axis.
        assert!((sticks[0].a[0] + sticks[1].a[0]).abs() < 1e-7);
        assert!(sticks[0].a[0].abs() > 0.005);
    }

    /// Each half of a stick takes the colour of the atom at that end, with
    /// the molecule's opacity folded into its alpha.
    #[test]
    fn stick_halves_take_their_atoms_colours() {
        let molecule = chain(2);
        let colors = [[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.5]];
        let mut frame = frame(&molecule, None).with_atom_attrs(None, Some(&colors));
        frame.molecule_opacity = 0.5;
        let mut sticks = Vec::new();
        fill_stick_instances(&mut sticks, &mut Vec::new(), &frame, false);

        assert_eq!(sticks.len(), 1);
        assert_eq!(sticks[0].color_a, pack_rgba([1.0, 0.0, 0.0, 0.5]));
        assert_eq!(sticks[0].color_b, pack_rgba([0.0, 0.0, 1.0, 0.25]));
        assert!(
            (sticks[0].split - 0.075).abs() < 1e-6,
            "the bond's midpoint"
        );
    }

    fn length(stick: &CylinderInstance) -> f32 {
        (Vec3::new(stick.b[0], stick.b[1], stick.b[2])
            - Vec3::new(stick.a[0], stick.a[1], stick.a[2]))
        .magnitude()
    }

    /// Trimmed, a stick starts and ends just inside its balls (every point
    /// of its end rims inside them), and its colours still change at the
    /// bond's midpoint even when the balls differ.
    #[test]
    fn a_trimmed_stick_ends_just_inside_its_balls() {
        let molecule = chain(2);
        let radii = [0.05, 0.03];
        let frame = frame(&molecule, None).with_atom_attrs(Some(&radii), None);
        let mut sticks = Vec::new();
        fill_stick_instances(&mut sticks, &mut Vec::new(), &frame, true);

        assert_eq!(sticks.len(), 1);
        let stick = sticks[0];
        let r = stick.radius;
        // Distance from a ball's centre to the rim of the stick's end there.
        let rim = |end: f32, centre: f32| {
            let along = (end - centre).abs();
            (along * along + r * r).sqrt()
        };
        let (start_rim, end_rim) = (rim(stick.a[0], 0.0), rim(stick.b[0], 0.15));
        assert!(start_rim < 0.05 && start_rim > 0.05 * 0.97, "{start_rim}");
        assert!(end_rim < 0.03 && end_rim > 0.03 * 0.97, "{end_rim}");
        // The colour boundary is the bond's midpoint, x = 0.075.
        assert!((stick.a[0] + stick.split - 0.075).abs() < 1e-6);
        assert!(length(&stick) < 0.15 - 0.05);
    }

    /// Two balls that swallow the stick between them leave nothing to draw.
    #[test]
    fn a_stick_inside_its_balls_is_not_drawn() {
        let molecule = chain(2);
        let radii = [0.1, 0.1];
        let frame = frame(&molecule, None).with_atom_attrs(Some(&radii), None);
        let mut sticks = Vec::new();
        fill_stick_instances(&mut sticks, &mut Vec::new(), &frame, true);
        assert!(sticks.is_empty());

        // Untrimmed (a translucent molecule) it is drawn whole.
        fill_stick_instances(&mut sticks, &mut Vec::new(), &frame, false);
        assert_eq!(sticks.len(), 1);
        assert!((length(&sticks[0]) - 0.15).abs() < 1e-6);
    }
}
