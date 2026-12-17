//! The interface every molecule renderer offers to its host.
//!
//! [`MoleculeRenderer`] is exactly the set of operations
//! [`crate::InteractiveMoleculeViewport`] (and applications that drive a
//! renderer directly) call on a renderer, so a host written against it can
//! switch between the fast interactive [`OffscreenRenderer`] and the
//! presentation-quality [`crate::PresentationRenderer`] without changing
//! anything else.
//!
//! Dispatch is static: the viewport is generic over the renderer
//! (`InteractiveMoleculeViewport<R: MoleculeRenderer = OffscreenRenderer>`), so
//! the trait adds no indirection on the render path. The implementation for
//! [`OffscreenRenderer`] forwards to its inherent methods one to one.

use crate::additional_render::AdditionalRender;
use crate::frame_state::RenderFrameState;
use crate::offscreen_renderer::{LodSettings, OffscreenRenderer, Outline, RenderStyle};
use egui::TextureId;
use lin_alg::f32::Vec3;

/// What [`MoleculeRenderer::mesh_resolution`] reports for renderers that do
/// not tessellate.
pub const DEFAULT_MESH_RESOLUTION: usize = 16;

/// A renderer that draws a [`RenderFrameState`] into its own off-screen target
/// and hands the result to egui as a texture.
///
/// The contract, shared by every implementation:
///
/// - [`Self::ensure_resources`] sizes the output target (in pixels) and must be
///   called before the first [`Self::render_frame_with_state`].
/// - The output texture registered with egui ([`Self::texture_id`]) is an
///   `Rgba8Unorm` (not sRGB) texture holding gamma-encoded colour with
///   **premultiplied** alpha, exactly [`Self::size`] pixels large.
/// - [`Self::read_rgba`] returns those same bytes, top-down and tightly packed.
///
/// The input side is shared by every renderer: a [`RenderFrameState`]
/// (molecule, camera, style, colours, visibility, periodic images, shared
/// overlay state) plus the registered [`AdditionalRender`] overlays. What a
/// renderer draws from it — atoms and bonds, or something more abstract — is
/// its own business. Only the required methods have to be implemented; the
/// tessellation / LOD / outline knobs default to "not supported".
pub trait MoleculeRenderer {
    /// Create the GPU resources on first use and (re)size the output target.
    fn ensure_resources(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> Result<(), String>;

    /// Draw one frame into the output target.
    fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String>;

    /// The egui texture showing the output target, once it exists.
    fn texture_id(&self) -> Option<TextureId>;

    /// Output size in pixels, `(0, 0)` before [`Self::ensure_resources`].
    fn size(&self) -> (u32, u32);

    /// Copy the output target back to the CPU (blocking): tightly packed,
    /// top-down RGBA8 rows, premultiplied alpha.
    fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String>;

    /// Release the egui texture registration.
    fn free_egui_texture(&mut self, render_state: &egui_wgpu::RenderState);

    /// The style the host asked for. Renderers that do not draw atoms and
    /// bonds may interpret it loosely, but must return what was set.
    fn render_style(&self) -> RenderStyle;
    fn set_render_style(&mut self, render_style: RenderStyle);

    /// Register an overlay. Its [`crate::Scene`] output is drawn every frame.
    fn add_additional_render(&mut self, render: Box<dyn AdditionalRender>);

    // --- Optional knobs -----------------------------------------------------
    //
    // Mesh resolution, LOD and the outline only mean something to some
    // renderers. The defaults describe a renderer without them: fixed
    // quality, no LOD, no outline. Hosts may call them unconditionally.

    /// Sphere/cylinder tessellation, for renderers that tessellate.
    fn mesh_resolution(&self) -> usize {
        DEFAULT_MESH_RESOLUTION
    }
    fn set_mesh_resolution(&mut self, _mesh_resolution: usize) {}

    fn lod_settings(&self) -> LodSettings {
        LodSettings {
            enabled: false,
            ..LodSettings::default()
        }
    }
    fn set_lod_settings(&mut self, _lod_settings: LodSettings) {}
    /// Whether [`Self::submit_lod_distance`] is acted on (so the caller can
    /// skip computing the distance otherwise).
    fn lod_enabled(&self) -> bool {
        false
    }
    fn submit_lod_distance(&self, _distance: f32) {}
    /// Stop the LOD from changing the mesh resolution (used around exports).
    fn set_lod_locked(&mut self, _locked: bool) {}
    /// Whether the renderer is in its reduced-detail mode; passed on to the
    /// frame's [`RenderFrameState::is_low_mode`].
    fn is_low_mode(&self) -> bool {
        false
    }

    /// The silhouette line, if any. Its width is in pixels of the output
    /// target, so exporters scale it by their magnification.
    fn outline(&self) -> Option<Outline> {
        None
    }
    fn set_outline(&mut self, _outline: Option<Outline>) {}

    /// Whether the last frame was a reduced-quality one that the renderer
    /// would like to replace with a full-quality frame on the next repaint,
    /// even if nothing changed. Hosts that only repaint on input should request
    /// one more repaint while this is `true`.
    fn wants_refinement(&self) -> bool {
        false
    }

    /// A sphere `(centre, radius)` around everything the registered overlays
    /// drew in the last frame (one periodic image), or `None` when they drew
    /// nothing or the renderer does not track it.
    ///
    /// [`crate::InteractiveMoleculeViewport`] fits the camera's near/far clip
    /// planes around the molecule and this, so overlays that reach past the
    /// atoms (a simulation cell, axes) are not clipped. It lags the overlays
    /// by at most one frame.
    fn overlay_bounding_sphere(&self) -> Option<(Vec3, f32)> {
        None
    }
}

// The mesh/LOD forwards below reach `OffscreenRenderer`'s deprecated inert
// accessors on purpose: the trait keeps them for renderers that still have a
// resolution, and callers going through it stay warning-free.
#[allow(deprecated)]
impl MoleculeRenderer for OffscreenRenderer {
    #[inline]
    fn ensure_resources(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        OffscreenRenderer::ensure_resources(self, render_state, width, height)
    }

    #[inline]
    fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        OffscreenRenderer::render_frame_with_state(self, render_state, frame)
    }

    #[inline]
    fn texture_id(&self) -> Option<TextureId> {
        OffscreenRenderer::texture_id(self)
    }

    #[inline]
    fn size(&self) -> (u32, u32) {
        OffscreenRenderer::size(self)
    }

    #[inline]
    fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
        OffscreenRenderer::read_rgba(self, render_state)
    }

    #[inline]
    fn free_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        OffscreenRenderer::free_egui_texture(self, render_state)
    }

    #[inline]
    fn render_style(&self) -> RenderStyle {
        OffscreenRenderer::render_style(self)
    }

    #[inline]
    fn set_render_style(&mut self, render_style: RenderStyle) {
        OffscreenRenderer::set_render_style(self, render_style)
    }

    #[inline]
    fn mesh_resolution(&self) -> usize {
        OffscreenRenderer::mesh_resolution(self)
    }

    #[inline]
    fn set_mesh_resolution(&mut self, mesh_resolution: usize) {
        OffscreenRenderer::set_mesh_resolution(self, mesh_resolution)
    }

    #[inline]
    fn lod_settings(&self) -> LodSettings {
        OffscreenRenderer::lod_settings(self)
    }

    #[inline]
    fn set_lod_settings(&mut self, lod_settings: LodSettings) {
        OffscreenRenderer::set_lod_settings(self, lod_settings)
    }

    #[inline]
    fn lod_enabled(&self) -> bool {
        OffscreenRenderer::lod_enabled(self)
    }

    #[inline]
    fn submit_lod_distance(&self, distance: f32) {
        OffscreenRenderer::submit_lod_distance(self, distance)
    }

    #[inline]
    fn set_lod_locked(&mut self, locked: bool) {
        OffscreenRenderer::set_lod_locked(self, locked)
    }

    #[inline]
    fn is_low_mode(&self) -> bool {
        OffscreenRenderer::is_low_mode(self)
    }

    #[inline]
    fn add_additional_render(&mut self, render: Box<dyn AdditionalRender>) {
        OffscreenRenderer::add_additional_render(self, render)
    }

    #[inline]
    fn outline(&self) -> Option<Outline> {
        OffscreenRenderer::outline(self)
    }

    #[inline]
    fn set_outline(&mut self, outline: Option<Outline>) {
        OffscreenRenderer::set_outline(self, outline)
    }

    #[inline]
    fn overlay_bounding_sphere(&self) -> Option<(Vec3, f32)> {
        OffscreenRenderer::overlay_bounding_sphere(self)
    }
}

/// A sphere around a molecule's atoms, padded by the largest van der Waals
/// radius so it covers the atoms' surfaces in every style, not just their
/// centres. `None` for no molecule or no atoms. O(atoms).
pub(crate) fn molecule_bounding_sphere(
    molecule: Option<&crate::Molecule>,
) -> Option<(Vec3, f32)> {
    let mol = molecule?;
    let (min, max) =
        crate::offscreen_renderer::bounds_of(mol.atoms.iter().map(|atom| atom.position))?;
    let padding = mol
        .atoms
        .iter()
        .map(|atom| crate::atom_radii::vdw_radius(&atom.element))
        .fold(0.0_f32, f32::max);
    let center = (min + max) * 0.5;
    Some((center, (max - center).magnitude() + padding))
}

/// The smallest sphere about `a`'s centre that also contains `b` (or
/// whichever exists). Not minimal, but conservative and cheap.
pub(crate) fn merge_spheres(
    a: Option<(Vec3, f32)>,
    b: Option<(Vec3, f32)>,
) -> Option<(Vec3, f32)> {
    match (a, b) {
        (Some((center, radius)), Some((other, other_radius))) => {
            let reach = (other - center).magnitude() + other_radius;
            Some((center, radius.max(reach)))
        }
        (a, None) => a,
        (None, b) => b,
    }
}

/// A sphere around spheres given as `(centre, radius)` (a point is radius 0):
/// the centre of their bounding box and its half diagonal. Conservative, not
/// minimal. `None` for no items.
pub(crate) fn sphere_around(items: impl IntoIterator<Item = (Vec3, f32)>) -> Option<(Vec3, f32)> {
    let (min, max) = crate::offscreen_renderer::bounds_of(items.into_iter().flat_map(
        |(c, r)| {
            let r = Vec3::new(r, r, r);
            [c - r, c + r]
        },
    ))?;
    let center = (min + max) * 0.5;
    Some((center, (max - center).magnitude()))
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    fn sphere_around_covers_every_item() {
        let items = [
            (Vec3::new(0.0, 0.0, 0.0), 0.5),
            (Vec3::new(4.0, 0.0, 0.0), 1.0),
            (Vec3::new(0.0, -2.0, 1.0), 0.0),
        ];
        let (center, radius) = sphere_around(items).unwrap();
        for (c, r) in items {
            assert!((c - center).magnitude() + r <= radius + 1e-5);
        }
        assert!(sphere_around(std::iter::empty()).is_none());
    }

    #[test]
    fn merge_spheres_keeps_the_first_centre_and_covers_both() {
        let a = (Vec3::new(0.0, 0.0, 0.0), 1.0);
        let b = (Vec3::new(5.0, 0.0, 0.0), 2.0);
        let (center, radius) = merge_spheres(Some(a), Some(b)).unwrap();
        assert_eq!((center.x, center.y, center.z), (0.0, 0.0, 0.0));
        assert!((radius - 7.0).abs() < 1e-5);
        assert_eq!(merge_spheres(None, Some(b)).map(|s| s.1), Some(2.0));
        assert_eq!(merge_spheres(Some(a), None).map(|s| s.1), Some(1.0));
        assert!(merge_spheres(None, None).is_none());
    }

    #[test]
    fn molecule_bounding_sphere_pads_by_the_largest_vdw_radius() {
        use crate::{Atom, Element, Molecule};
        let molecule = Molecule::from_atoms_bonds(
            vec![
                Atom::new(Vec3::new(-1.0, 0.0, 0.0), Element::new("C")),
                Atom::new(Vec3::new(1.0, 0.0, 0.0), Element::new("C")),
            ],
            Vec::new(),
        );
        let (center, radius) = molecule_bounding_sphere(Some(&molecule)).unwrap();
        assert!(center.magnitude() < 1e-6);
        assert!((radius - (1.0 + crate::atom_radii::vdw_radius("C"))).abs() < 1e-5);
        assert!(molecule_bounding_sphere(None).is_none());
    }
}
