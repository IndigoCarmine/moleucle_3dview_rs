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
}
