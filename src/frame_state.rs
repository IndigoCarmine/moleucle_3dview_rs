use crate::atom_style::AtomStyle;
use crate::molecule::Molecule;
use crate::offscreen_renderer::RenderStyle;
use crate::render_state::SharedRenderStates;
use crate::viewer::ColorFn;
use lin_alg::f32::Vec3;

pub struct RenderFrameState<'a> {
    pub molecule: Option<&'a Molecule>,
    /// Identifies the state of everything the built-in molecule geometry is
    /// built from — see [`crate::MoleculeViewer::revision`], which is where the
    /// viewport path gets this value. The renderer keys its geometry cache on
    /// it: an unchanged revision means the cached vertex/instance buffers still
    /// describe this frame and no CPU rebuild or GPU upload is needed.
    ///
    /// [`RenderFrameState::new`] defaults it to a fresh value every call, so a
    /// caller assembling frame state by hand always gets a rebuild. Opt into
    /// caching with [`RenderFrameState::with_geometry_revision`].
    pub geometry_revision: u64,
    pub view_proj: [f32; 16],
    pub camera_position: Option<Vec3>,
    pub fov_y: f32,
    pub camera_right: Vec3,
    pub camera_up: Vec3,
    pub camera_forward: Vec3,
    pub color_fn: ColorFn,
    pub shared_states: Option<&'a SharedRenderStates>,
    pub render_style: RenderStyle,
    pub mesh_resolution: usize,
    pub is_low_mode: bool,
    /// Opacity applied to the whole main molecule (atoms + bonds) in
    /// `0.0..=1.0`. Folded into each geometry color's alpha channel so the
    /// molecule can be faded without changing its `color_fn`. `1.0` is opaque.
    pub molecule_opacity: f32,
    /// Optional per-atom sphere radius override, indexed by atom order. When
    /// present, entry `i` replaces the element-derived radius for atom `i`;
    /// indices past the end fall back to the element default. Lets callers draw
    /// e.g. coarse-grained beads through the built-in molecule pipeline.
    pub atom_radii: Option<&'a [f32]>,
    /// Optional per-atom RGBA color override, indexed by atom order. When
    /// present, entry `i` replaces `color_fn`'s result for atom `i` (indices
    /// past the end fall back to `color_fn`). `molecule_opacity` still applies.
    pub atom_colors: Option<&'a [[f32; 4]]>,
    /// Optional per-atom drawing mode and opacity, indexed by atom order (see
    /// [`crate::atom_style`]). `None` draws every atom in `render_style`, as
    /// if the field did not exist. With a list, each atom is drawn in its own
    /// [`crate::AtomMode`] (atoms past the end: `render_style`, opaque), each
    /// bond half in its atom's mode, and the opacity multiplies the atom's
    /// colour alpha and `molecule_opacity`.
    pub atom_styles: Option<&'a [AtomStyle]>,
    /// Optional per-atom visibility mask, indexed by atom order. `None` means
    /// every atom is visible. Where present, `visible[i] == false` hides atom
    /// `i` and every bond incident to it; indices past the end count as visible.
    ///
    /// **Indices never renumber.** Picking results, the per-atom radius and
    /// color overrides, `update_positions` and every `AdditionalRender` stay in
    /// full-molecule index space regardless of what is hidden.
    pub visible: Option<&'a [bool]>,
    /// Periodic images to draw the molecule in, or `None` for the primary cell
    /// only.
    ///
    /// The geometry is drawn once per image with a different translation, so
    /// images cost draw calls rather than memory — nothing here is duplicated.
    /// Overlays are replicated too, so a highlight or a simulation box appears
    /// in every image alongside the atoms it belongs to.
    pub periodic_images: Option<&'a crate::PeriodicImages>,
    /// Background the color target is cleared to, as straight (non-premultiplied)
    /// RGBA in `0.0..=1.0`. An alpha of `0.0` leaves the background fully
    /// transparent, which is what image export wants; the interactive view keeps
    /// [`DEFAULT_CLEAR_COLOR`].
    pub clear_color: [f32; 4],
}

/// The viewer's own background — the dark blue the interactive view has always
/// used. `RenderFrameState::new` defaults to it so existing callers are
/// unaffected by `clear_color` being added.
pub const DEFAULT_CLEAR_COLOR: [f32; 4] = [0.08, 0.10, 0.14, 1.0];

/// Whether atom `index` is visible under `mask`.
///
/// `None` means everything is visible, and an index past the end of the mask
/// counts as visible — a mask that has fallen out of step with the molecule
/// should show too much, not silently blank the view.
#[inline]
pub(crate) fn is_visible(mask: Option<&[bool]>, index: usize) -> bool {
    match mask {
        Some(mask) => mask.get(index).copied().unwrap_or(true),
        None => true,
    }
}

/// A revision value that is never equal to any previously issued one, so the
/// renderer's geometry cache always misses.
fn next_uncacheable_revision() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    // Start above any plausible `MoleculeViewer::revision` so the two counters
    // cannot collide in a frame that mixes the two sources.
    static COUNTER: AtomicU64 = AtomicU64::new(1 << 63);
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

impl<'a> RenderFrameState<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        molecule: Option<&'a Molecule>,
        view_proj: [f32; 16],
        camera_position: Option<Vec3>,
        fov_y: f32,
        camera_right: Vec3,
        camera_up: Vec3,
        camera_forward: Vec3,
        color_fn: ColorFn,
        shared_states: Option<&'a SharedRenderStates>,
        render_style: RenderStyle,
        mesh_resolution: usize,
        is_low_mode: bool,
        molecule_opacity: f32,
    ) -> Self {
        Self {
            molecule,
            // No caller-supplied revision means we cannot know whether anything
            // changed, so assume it did. A fixed default (0) would make a
            // hand-assembled frame cache-hit forever and never redraw.
            geometry_revision: next_uncacheable_revision(),
            view_proj,
            camera_position,
            fov_y,
            camera_right,
            camera_up,
            camera_forward,
            color_fn,
            shared_states,
            render_style,
            mesh_resolution,
            is_low_mode,
            molecule_opacity,
            atom_radii: None,
            atom_colors: None,
            atom_styles: None,
            visible: None,
            periodic_images: None,
            clear_color: DEFAULT_CLEAR_COLOR,
        }
    }

    /// Draw the molecule in every periodic image of `images` (see
    /// [`RenderFrameState::periodic_images`]).
    pub fn with_periodic_images(mut self, images: Option<&'a crate::PeriodicImages>) -> Self {
        self.periodic_images = images.filter(|images| !images.is_trivial());
        self
    }

    /// Attach a per-atom visibility mask (see [`RenderFrameState::visible`]).
    pub fn with_visible_atoms(mut self, visible: Option<&'a [bool]>) -> Self {
        self.visible = visible;
        self
    }

    /// A value that changes whenever anything an overlay keyed on `T` could
    /// draw differently changes: its own state, the molecule, and the render
    /// settings its geometry depends on.
    ///
    /// Return this from [`crate::AdditionalRender::revision`] and the renderer
    /// will skip rebuilding the overlay while it holds still. It deliberately
    /// bundles *every* input rather than letting each overlay pick — an overlay
    /// that forgets one silently stops updating, which is far worse than
    /// rebuilding a little more often than strictly necessary.
    pub fn overlay_revision<T: std::any::Any + Send + Sync>(&self) -> Option<u64> {
        let state_seq = crate::render_state::state_seq_by_type::<T>(self.shared_states?)?;

        // A cheap order-sensitive mix; these are counters and small enums, not
        // adversarial input, so anything that avoids trivial collisions will do.
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        };
        mix(state_seq);
        mix(self.geometry_revision);
        mix(self.mesh_resolution as u64);
        mix(self.render_style as u64);
        mix(self.is_low_mode as u64);

        Some(hash)
    }

    /// Whether atom `index` should be drawn. Always true when no mask is set.
    #[inline]
    pub fn is_atom_visible(&self, index: usize) -> bool {
        is_visible(self.visible, index)
    }

    /// How many atoms this frame will draw.
    pub fn visible_atom_count(&self) -> usize {
        let total = self.molecule.map(|mol| mol.atoms.len()).unwrap_or(0);
        match self.visible {
            // A mask shorter than the molecule leaves the rest visible.
            Some(mask) => {
                mask.iter().take(total).filter(|shown| **shown).count()
                    + total.saturating_sub(mask.len())
            }
            None => total,
        }
    }

    /// Opt this frame into the renderer's geometry cache by declaring which
    /// version of the geometry inputs it describes — normally
    /// [`crate::MoleculeViewer::revision`].
    ///
    /// Passing a revision that does not change when the molecule, its
    /// positions, its colors or its per-atom overrides change will leave stale
    /// geometry on screen.
    pub fn with_geometry_revision(mut self, geometry_revision: u64) -> Self {
        self.geometry_revision = geometry_revision;
        self
    }

    /// Attach optional per-atom radius / color overrides (see the field docs).
    pub fn with_atom_attrs(
        mut self,
        atom_radii: Option<&'a [f32]>,
        atom_colors: Option<&'a [[f32; 4]]>,
    ) -> Self {
        self.atom_radii = atom_radii;
        self.atom_colors = atom_colors;
        self
    }

    /// Attach per-atom drawing modes and opacities (see
    /// [`RenderFrameState::atom_styles`]).
    pub fn with_atom_styles(mut self, atom_styles: Option<&'a [AtomStyle]>) -> Self {
        self.atom_styles = atom_styles;
        self
    }

    /// Override the background (see [`RenderFrameState::clear_color`]).
    pub fn with_clear_color(mut self, clear_color: [f32; 4]) -> Self {
        self.clear_color = clear_color;
        self
    }
}
