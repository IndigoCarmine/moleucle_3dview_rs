//! A hand-drawn (non-photorealistic) molecule renderer: graphite pencil,
//! coloured pencil, technical-pen stippling, crosshatched ink and alcohol
//! marker.
//!
//! [`SketchRenderer`] is a separate renderer with its own pipelines, shaders
//! and targets; it shares nothing on the GPU with [`crate::OffscreenRenderer`]
//! and so cannot slow it down. It implements [`MoleculeRenderer`], so it
//! drops into [`crate::InteractiveMoleculeViewport::with_renderer`] and the
//! viewport's image export unchanged.
//!
//! # How it draws
//!
//! 1. **Id pass.** Atoms are ray-traced sphere impostors, bonds ray-traced
//!    cylinders (ball-and-stick and licorice), writing only the primitive id
//!    and the exact depth.
//! 2. **Drawing pass.** One full-screen pass re-intersects the visible
//!    primitive analytically, shades it, and lays down the medium's marks.
//!    Marks are parametrised in each atom's own world-space frame, seeded per
//!    atom: they stay on the atom while the camera orbits instead of the
//!    texture swimming over the screen. Their *size* is in output pixels times
//!    the [pixel scale](SketchRenderer::pixel_scale), so they look the same at
//!    any zoom and an export at 3x is the same drawing, not a finer one.
//!    Outlines come from analytic distances to the silhouettes and
//!    intersection curves of the primitives around each pixel, so every atom
//!    is outlined, including where one sphere cuts into another.
//! 3. **Overlay pass.** [`AdditionalRender`] spheres and meshes, flat and
//!    translucent, depth-tested against the drawing.
//!
//! With per-atom styles ([`crate::RenderFrameState::atom_styles`]) each atom
//! is drawn in the sketch's own style its mode maps to (ball-and-stick,
//! `Circles` spheres, licorice for wireframe) and each bond half in its
//! atom's. Translucent atoms and halves are left out of steps 1–2 and drawn
//! as one more layer after them: the id pass again, over the opaque depth,
//! then the drawing pass with no background, faded by each primitive's
//! opacity and blended over. Only the nearest translucent layer is drawn.
//!
//! # Colours
//!
//! Each [`SketchStyle`] has its own palette (see `palette.rs`); the frame's
//! `color_fn` is not used. Per-atom colours
//! ([`crate::RenderFrameState::atom_colors`]) are read as *unit* colours:
//! carbons take them, hydrogens a tint of them, heteroatoms keep their
//! element colour. [`SketchRenderer::set_unit_coloring`] turns that off.

#[cfg(test)]
mod fibonacci;
pub(crate) mod gpu;
mod palette;
mod scene;

use crate::additional_render::AdditionalRender;
use crate::frame_state::RenderFrameState;
use crate::offscreen_renderer::{Outline, RenderStyle};
use crate::renderer::MoleculeRenderer;
use crate::scene_types::{Scene, SphereImpostorInstance};
use egui::TextureId;
use egui_wgpu::wgpu;
use gpu::{FrameUniform, Gpu, OverlayVertex, Targets};
use scene::SceneData;

/// A drawing medium.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SketchStyle {
    /// Monochrome graphite: tone from pencil hatching on the paper's tooth,
    /// paper left white for the highlights, a slightly irregular outline.
    #[default]
    GraphitePencil,
    /// The same technique with coloured leads: slate-blue carbon, coral
    /// oxygen, deep-blue nitrogen, cream hydrogen.
    ColoredPencil,
    /// Technical pen stippling: black dots whose density follows the tone,
    /// crisp outlines.
    TechnicalPen,
    /// Ink hatching that follows each sphere's curvature, crosshatched in
    /// deep shadow; navy carbon, coloured heteroatoms with a light wash.
    CrosshatchInk,
    /// Alcohol marker: flat translucent layers with streaky strokes, a darker
    /// shadow layer, an unpainted highlight and a thin fineliner outline.
    AlcoholMarker,
}

impl SketchStyle {
    pub const ALL: [SketchStyle; 5] = [
        SketchStyle::GraphitePencil,
        SketchStyle::ColoredPencil,
        SketchStyle::TechnicalPen,
        SketchStyle::CrosshatchInk,
        SketchStyle::AlcoholMarker,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SketchStyle::GraphitePencil => "Graphite pencil",
            SketchStyle::ColoredPencil => "Colored pencil",
            SketchStyle::TechnicalPen => "Technical pen (stipple)",
            SketchStyle::CrosshatchInk => "Crosshatch ink",
            SketchStyle::AlcoholMarker => "Alcohol marker",
        }
    }

    /// A short file-name friendly id.
    pub fn slug(self) -> &'static str {
        match self {
            SketchStyle::GraphitePencil => "graphite",
            SketchStyle::ColoredPencil => "colored_pencil",
            SketchStyle::TechnicalPen => "stipple",
            SketchStyle::CrosshatchInk => "crosshatch",
            SketchStyle::AlcoholMarker => "marker",
        }
    }

    fn shader_id(self) -> u32 {
        match self {
            SketchStyle::GraphitePencil => 0,
            SketchStyle::ColoredPencil => 1,
            SketchStyle::TechnicalPen => 2,
            SketchStyle::CrosshatchInk => 3,
            SketchStyle::AlcoholMarker => 4,
        }
    }

    /// Outline width in pixels at pixel scale 1.
    pub fn base_outline_px(self) -> f32 {
        match self {
            SketchStyle::GraphitePencil => 1.5,
            SketchStyle::ColoredPencil => 1.3,
            SketchStyle::TechnicalPen => 1.25,
            SketchStyle::CrosshatchInk => 1.2,
            SketchStyle::AlcoholMarker => 1.0,
        }
    }

    /// Mark spacing in pixels at pixel scale 1: hatching line pitch, the
    /// densest stipple lattice, or the marker stroke width.
    fn mark_spacing_px(self) -> f32 {
        match self {
            SketchStyle::GraphitePencil => 2.1,
            SketchStyle::ColoredPencil => 2.3,
            SketchStyle::TechnicalPen => 1.9,
            SketchStyle::CrosshatchInk => 3.0,
            SketchStyle::AlcoholMarker => 7.5,
        }
    }

    fn outline_wobble(self) -> f32 {
        match self {
            SketchStyle::GraphitePencil => 0.35,
            SketchStyle::ColoredPencil => 0.3,
            SketchStyle::TechnicalPen => 0.04,
            SketchStyle::CrosshatchInk => 0.12,
            SketchStyle::AlcoholMarker => 0.18,
        }
    }

    /// The outline colour the style draws with.
    pub fn outline_color(self) -> [f32; 3] {
        palette::outline_color(self)
    }
}

/// What lies under the drawing **on screen**.
///
/// Exported images never have a background: a frame whose
/// [`RenderFrameState::clear_color`] has zero alpha, and every frame drawn
/// by [`crate::InteractiveMoleculeViewport::render_image`] (recognised by
/// [`MoleculeRenderer::set_lod_locked`]), is drawn on a transparent
/// background without paper texture. The atoms themselves stay opaque: every
/// translucent pencil or marker layer is laid onto the atom's own white
/// paper base, and only the antialiased outline edge is partly transparent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SketchBackground {
    /// Warm off-white drawing paper with a faint tooth and fibres.
    #[default]
    Paper,
    /// Plain white.
    White,
    /// The frame's [`RenderFrameState::clear_color`], flat: how a host shows
    /// the sketch on a background colour of its own. No paper texture; the
    /// atoms keep their own white paper base, as in an export.
    FrameClearColor,
}

impl SketchBackground {
    pub const ALL: [SketchBackground; 3] = [
        SketchBackground::Paper,
        SketchBackground::White,
        SketchBackground::FrameClearColor,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SketchBackground::Paper => "Paper",
            SketchBackground::White => "White",
            SketchBackground::FrameClearColor => "Viewer background",
        }
    }
}

const PAPER: [f32; 3] = [0.985, 0.975, 0.95];

/// What the last [`MoleculeRenderer::render_frame_with_state`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SketchFrameInfo {
    /// Rendered as a cheaper draft because the camera was moving.
    pub draft: bool,
    /// Primitives drawn (spheres + cylinders).
    pub primitives: usize,
    /// The primitive table was rebuilt and uploaded this frame.
    pub rebuilt: bool,
    /// CPU time spent building and encoding the frame, in milliseconds.
    pub cpu_ms: f32,
}

#[derive(Clone, PartialEq)]
struct SceneKey {
    revision: u64,
    style: SketchStyle,
    render_style: RenderStyle,
    unit_coloring: bool,
    visible_hash: u64,
    images: Option<Vec<[u32; 3]>>,
    per_atom: bool,
}

/// The hand-drawn renderer. See the [module docs](self).
pub struct SketchRenderer {
    style: SketchStyle,
    background: SketchBackground,
    render_style: RenderStyle,
    pixel_scale: f32,
    outline_enabled: bool,
    outline_color: Option<[f32; 3]>,
    unit_coloring: bool,
    draft_while_moving: bool,
    tone_override: Option<f32>,

    gpu: Option<Gpu>,
    targets: Option<Targets>,
    texture_id: Option<TextureId>,
    width: u32,
    height: u32,

    scene: SceneData,
    scene_key: Option<SceneKey>,
    additional_renders: Vec<Box<dyn AdditionalRender>>,
    overlay_scene: Scene,

    last_view_proj: Option<[f32; 16]>,
    moving: bool,
    /// Between `set_lod_locked(true)` and `(false)`: an image export.
    exporting: bool,
    last_info: SketchFrameInfo,
    /// Around the overlay geometry of the last frame, for
    /// [`MoleculeRenderer::overlay_bounding_sphere`].
    overlay_bounds: Option<(lin_alg::f32::Vec3, f32)>,
}

impl Default for SketchRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl SketchRenderer {
    pub fn new() -> Self {
        Self::with_style(SketchStyle::default())
    }

    // Space filling by default: the withdrawn `BallOnly` still names it here.
    #[allow(deprecated)]
    pub fn with_style(style: SketchStyle) -> Self {
        Self {
            style,
            background: SketchBackground::default(),
            render_style: RenderStyle::BallOnly,
            pixel_scale: 1.0,
            outline_enabled: true,
            outline_color: None,
            unit_coloring: true,
            draft_while_moving: true,
            tone_override: None,
            gpu: None,
            targets: None,
            texture_id: None,
            width: 0,
            height: 0,
            scene: SceneData::default(),
            scene_key: None,
            additional_renders: Vec::new(),
            overlay_scene: Scene::default(),
            last_view_proj: None,
            moving: false,
            exporting: false,
            last_info: SketchFrameInfo::default(),
            overlay_bounds: None,
        }
    }

    pub fn style(&self) -> SketchStyle {
        self.style
    }

    pub fn set_style(&mut self, style: SketchStyle) {
        self.style = style;
    }

    pub fn background(&self) -> SketchBackground {
        self.background
    }

    pub fn set_background(&mut self, background: SketchBackground) {
        self.background = background;
    }

    /// Multiplier on every mark, line and grain size, in output pixels per
    /// on-screen pixel. `1.0` draws for the screen; an export rendered at
    /// `k` times the on-screen resolution should use `k` so it shows the same
    /// drawing. [`crate::InteractiveMoleculeViewport::render_image`] does
    /// this on its own (through the outline width, see
    /// [`MoleculeRenderer::outline`]).
    pub fn pixel_scale(&self) -> f32 {
        self.pixel_scale
    }

    pub fn set_pixel_scale(&mut self, scale: f32) {
        if scale.is_finite() && scale > 0.0 {
            self.pixel_scale = scale;
        }
    }

    pub fn outline_enabled(&self) -> bool {
        self.outline_enabled
    }

    pub fn set_outline_enabled(&mut self, enabled: bool) {
        self.outline_enabled = enabled;
    }

    /// Whether per-atom colours are used as unit colours (see the module
    /// docs). On by default.
    pub fn unit_coloring(&self) -> bool {
        self.unit_coloring
    }

    pub fn set_unit_coloring(&mut self, enabled: bool) {
        self.unit_coloring = enabled;
    }

    /// Draw a cheaper frame (no contact shading, fewer outline probes) while
    /// the camera moves, and the full one as soon as it stops. On by default.
    pub fn set_draft_while_moving(&mut self, enabled: bool) {
        self.draft_while_moving = enabled;
    }

    /// Force one uniform darkness (`0.0..=1.0`) everywhere instead of the
    /// lighting. For tests and swatches.
    #[doc(hidden)]
    pub fn set_tone_override(&mut self, tone: Option<f32>) {
        self.tone_override = tone.map(|t| t.clamp(0.0, 1.0));
    }

    pub fn last_frame(&self) -> SketchFrameInfo {
        self.last_info
    }

    fn outline_px(&self) -> f32 {
        self.style.base_outline_px() * self.pixel_scale
    }

    fn rebuild_scene_if_needed(&mut self, frame: &RenderFrameState<'_>) -> bool {
        let visible_hash = frame.visible.map_or(0, |mask| {
            let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ mask.len() as u64;
            for (i, v) in mask.iter().enumerate() {
                if !*v {
                    h ^= i as u64 + 1;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
            h
        });
        let images = frame.periodic_images.map(|images| {
            images
                .translations()
                .map(|t| [t.x.to_bits(), t.y.to_bits(), t.z.to_bits()])
                .collect()
        });
        let key = SceneKey {
            revision: frame.geometry_revision,
            style: self.style,
            render_style: self.render_style,
            unit_coloring: self.unit_coloring,
            visible_hash,
            images,
            per_atom: frame.atom_styles.is_some(),
        };
        if self.scene_key.as_ref() == Some(&key) {
            return false;
        }
        self.scene = scene::build(frame, self.style, self.render_style, self.unit_coloring);
        self.scene_key = Some(key);
        true
    }

    fn frame_uniform(&self, frame: &RenderFrameState<'_>, draft: bool) -> FrameUniform {
        let m = frame.view_proj;
        let inv = invert4(&m).unwrap_or(IDENTITY);
        let perspective = m[3].abs() + m[7].abs() + m[11].abs() > 1e-9;
        let right = frame.camera_right;
        let up = frame.camera_up;
        let fwd = frame.camera_forward;
        let eye = frame
            .camera_position
            .map(|p| [p.x, p.y, p.z])
            .unwrap_or([0.0, 0.0, 0.0]);

        let light = normalize3([
            -0.5 * right.x + 0.62 * up.x - 0.6 * fwd.x,
            -0.5 * right.y + 0.62 * up.y - 0.6 * fwd.y,
            -0.5 * right.z + 0.62 * up.z - 0.6 * fwd.z,
        ]);

        let (w, h) = (self.width as f32, self.height as f32);
        // Pixels per nm along the camera's up axis at clip.w == 1.
        let ndc_per_nm = (m[1] * up.x + m[5] * up.y + m[9] * up.z).abs();
        let k = ndc_per_nm * 0.5 * h;
        let f = self.scene.focus;
        let w_focus = (m[3] * f[0] + m[7] * f[1] + m[11] * f[2] + m[15])
            .abs()
            .max(1e-4);
        let ppn_global = k / w_focus;

        let transparent = self.exporting || frame.clear_color[3] <= 0.0;
        let (paper, bg, textured) = if transparent {
            ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], false)
        } else {
            match self.background {
                SketchBackground::Paper => (PAPER, [PAPER[0], PAPER[1], PAPER[2], 1.0], true),
                SketchBackground::White => ([1.0; 3], [1.0, 1.0, 1.0, 1.0], false),
                SketchBackground::FrameClearColor => ([1.0; 3], frame.clear_color, false),
            }
        };
        let mut flags = 0u32;
        if draft {
            flags |= 1;
        }
        if textured {
            flags |= 2;
        }
        if transparent {
            flags |= 4;
        }

        let outline_rgb = self.outline_color.unwrap_or(self.style.outline_color());
        let outline_w = if self.outline_enabled {
            self.outline_px()
        } else {
            0.0
        };

        FrameUniform {
            view_proj: m,
            inv_view_proj: inv,
            eye: [eye[0], eye[1], eye[2], if perspective { 1.0 } else { 0.0 }],
            right: [right.x, right.y, right.z, 0.0],
            up: [up.x, up.y, up.z, 0.0],
            fwd: [fwd.x, fwd.y, fwd.z, 0.0],
            light: [light[0], light[1], light[2], 0.0],
            viewport: [w, h, 1.0 / w.max(1.0), 1.0 / h.max(1.0)],
            scale: [
                k,
                ppn_global,
                self.pixel_scale,
                self.style.mark_spacing_px() * self.pixel_scale,
            ],
            params: [
                outline_w,
                self.tone_override.unwrap_or(-1.0),
                frame.molecule_opacity.clamp(0.0, 1.0),
                self.style.outline_wobble(),
            ],
            paper: [paper[0], paper[1], paper[2], 1.0],
            bg,
            outline_color: [outline_rgb[0], outline_rgb[1], outline_rgb[2], 1.0],
            counts: [
                self.style.shader_id(),
                self.scene.n_spheres,
                self.scene.prims.len() as u32,
                flags,
            ],
        }
    }

    /// Flatten the overlays' [`Scene`]s into sphere instances and mesh
    /// triangles.
    fn collect_overlays(
        &mut self,
        frame: &RenderFrameState<'_>,
    ) -> (Vec<SphereImpostorInstance>, Vec<OverlayVertex>) {
        let mut spheres = Vec::new();
        let mut triangles = Vec::new();
        for render in &self.additional_renders {
            self.overlay_scene.clear();
            render.update_scene(&mut self.overlay_scene, frame);
            // Rods from `add_cylinder` (selection, atom pairs, cell edges,
            // axes) arrive as cylinder impostors; draw them as triangles.
            self.overlay_scene.tessellate_cylinder_impostors(12);
            let images: Vec<lin_alg::f32::Vec3> = match frame.periodic_images {
                Some(images) => images.translations().collect(),
                None => vec![lin_alg::f32::Vec3::new_zero()],
            };
            for t in &images {
                for s in &self.overlay_scene.sphere_impostors {
                    let mut s = *s;
                    s.center = [s.center[0] + t.x, s.center[1] + t.y, s.center[2] + t.z];
                    spheres.push(s);
                }
                for entity in &self.overlay_scene.entities {
                    let Some(mesh) = self.overlay_scene.meshes.get(entity.mesh) else {
                        continue;
                    };
                    let scale = entity.scale_partial.unwrap_or(lin_alg::f32::Vec3::new(
                        entity.scale,
                        entity.scale,
                        entity.scale,
                    ));
                    let color = [
                        entity.color.0,
                        entity.color.1,
                        entity.color.2,
                        entity.color.3 * entity.opacity,
                    ];
                    for &index in &mesh.indices {
                        let Some(v) = mesh.vertices.get(index) else {
                            continue;
                        };
                        let local = lin_alg::f32::Vec3::new(
                            v.position[0] * scale.x,
                            v.position[1] * scale.y,
                            v.position[2] * scale.z,
                        );
                        let p = entity.orientation.rotate_vec(local) + entity.position + *t;
                        let n = entity.orientation.rotate_vec(lin_alg::f32::Vec3::new(
                            v.normal.x / scale.x.max(1e-6),
                            v.normal.y / scale.y.max(1e-6),
                            v.normal.z / scale.z.max(1e-6),
                        ));
                        triangles.push(OverlayVertex {
                            position: [p.x, p.y, p.z],
                            normal: [n.x, n.y, n.z],
                            color,
                        });
                    }
                }
            }
        }
        (spheres, triangles)
    }
}

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

/// Inverse of a 4x4 matrix (any consistent storage order), in f64.
fn invert4(m: &[f32; 16]) -> Option<[f32; 16]> {
    let a: Vec<f64> = m.iter().map(|&x| x as f64).collect();
    let mut inv = [0.0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-300 || !det.is_finite() {
        return None;
    }
    let mut out = [0.0f32; 16];
    for (o, v) in out.iter_mut().zip(inv.iter()) {
        *o = (v / det) as f32;
    }
    Some(out)
}

impl MoleculeRenderer for SketchRenderer {
    fn ensure_resources(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("Sketch renderer size must be non-zero".to_string());
        }
        let device = &render_state.device;
        if self.gpu.is_none() {
            self.gpu = Some(Gpu::new(device));
        }
        if self.targets.is_none() || self.width != width || self.height != height {
            let targets = Targets::new(device, width, height);
            {
                let mut renderer = render_state.renderer.write();
                if let Some(id) = self.texture_id {
                    renderer.update_egui_texture_from_wgpu_texture(
                        device,
                        &targets.color_view,
                        wgpu::FilterMode::Linear,
                        id,
                    );
                } else {
                    self.texture_id = Some(renderer.register_native_texture(
                        device,
                        &targets.color_view,
                        wgpu::FilterMode::Linear,
                    ));
                }
            }
            self.targets = Some(targets);
            self.width = width;
            self.height = height;
        }
        Ok(())
    }

    fn render_frame_with_state(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        frame: &RenderFrameState<'_>,
    ) -> Result<(), String> {
        let started = std::time::Instant::now();
        if self.gpu.is_none() || self.targets.is_none() {
            return Err("ensure_resources must be called before rendering".to_string());
        }
        let device = &render_state.device;
        let queue = &render_state.queue;

        let rebuilt = self.rebuild_scene_if_needed(frame);
        let moved = self
            .last_view_proj
            .is_some_and(|last| last != frame.view_proj);
        self.last_view_proj = Some(frame.view_proj);
        // `frame.is_low_mode` is our own `is_low_mode()` handed back by the
        // viewport, and is forced off for image exports: a draft only ever
        // replaces an interactive frame.
        let draft = self.draft_while_moving && moved && frame.is_low_mode;
        self.moving = moved;

        let uniform = self.frame_uniform(frame, draft);
        let (ov_spheres, ov_mesh) = self.collect_overlays(frame);
        self.overlay_bounds = crate::renderer::sphere_around(
            ov_spheres
                .iter()
                .map(|s| {
                    let c = s.center;
                    (lin_alg::f32::Vec3::new(c[0], c[1], c[2]), s.radius)
                })
                .chain(ov_mesh.iter().map(|v| {
                    let p = v.position;
                    (lin_alg::f32::Vec3::new(p[0], p[1], p[2]), 0.0)
                })),
        );

        let gpu = self.gpu.as_mut().expect("checked above");
        let targets = self.targets.as_ref().expect("checked above");
        if rebuilt {
            gpu.upload_prims(device, queue, &self.scene.prims);
            gpu.neighbours
                .upload(device, queue, bytemuck::cast_slice(&self.scene.neighbours));
        }
        queue.write_buffer(&gpu.frame_buffer, 0, bytemuck::bytes_of(&uniform));
        if !ov_spheres.is_empty() {
            gpu.overlay_spheres
                .upload(device, queue, bytemuck::cast_slice(&ov_spheres));
        }
        if !ov_mesh.is_empty() {
            gpu.overlay_mesh
                .upload(device, queue, bytemuck::cast_slice(&ov_mesh));
        }

        let gbuffer_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sketch-gbuffer-bg"),
            layout: &gpu.gbuffer_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu.frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu.prims.buffer.as_entire_binding(),
                },
            ],
        });
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sketch-composite-bg"),
            layout: &gpu.composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu.frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu.prims.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu.neighbours.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.id_view),
                },
            ],
        });
        let overlay_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sketch-overlay-bg"),
            layout: &gpu.overlay_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: gpu.frame_buffer.as_entire_binding(),
            }],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sketch-frame"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sketch-id-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.id_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &gbuffer_bg, &[]);
            if self.scene.n_opaque_spheres > 0 {
                pass.set_pipeline(&gpu.sphere_pipeline);
                pass.draw(0..6, 0..self.scene.n_opaque_spheres);
            }
            if self.scene.n_opaque_cylinders > 0 {
                pass.set_pipeline(&gpu.cylinder_pipeline);
                pass.draw(0..36, 0..self.scene.n_opaque_cylinders);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sketch-draw-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&gpu.composite_pipeline);
            pass.set_bind_group(0, &composite_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        // Per-atom styles: the translucent atoms and bond halves as one more
        // layer. The id target is redrawn with the nearest translucent
        // primitive in front of the opaque drawing (its depth is kept), and
        // that layer is drawn the same way and blended over, faded by each
        // primitive's opacity. Only the nearest translucent layer is drawn.
        let (spheres, cylinders) = (
            self.scene.n_opaque_spheres..self.scene.n_spheres,
            self.scene.n_opaque_cylinders..self.scene.n_cylinders,
        );
        if !spheres.is_empty() || !cylinders.is_empty() {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sketch-id-layer-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.id_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &gbuffer_bg, &[]);
                if !spheres.is_empty() {
                    pass.set_pipeline(&gpu.sphere_pipeline);
                    pass.draw(0..6, spheres);
                }
                if !cylinders.is_empty() {
                    pass.set_pipeline(&gpu.cylinder_pipeline);
                    pass.draw(0..36, cylinders);
                }
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sketch-draw-layer-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&gpu.composite_layer_pipeline);
            pass.set_bind_group(0, &composite_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        if !ov_spheres.is_empty() || !ov_mesh.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sketch-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &overlay_bg, &[]);
            if !ov_mesh.is_empty() {
                pass.set_pipeline(&gpu.overlay_mesh_pipeline);
                pass.set_vertex_buffer(0, gpu.overlay_mesh.buffer.slice(..));
                pass.draw(0..ov_mesh.len() as u32, 0..1);
            }
            if !ov_spheres.is_empty() {
                pass.set_pipeline(&gpu.overlay_sphere_pipeline);
                pass.set_vertex_buffer(0, gpu.overlay_spheres.buffer.slice(..));
                pass.draw(0..6, 0..ov_spheres.len() as u32);
            }
        }
        queue.submit(std::iter::once(encoder.finish()));

        self.last_info = SketchFrameInfo {
            draft,
            primitives: self.scene.prims.len(),
            rebuilt,
            cpu_ms: started.elapsed().as_secs_f32() * 1000.0,
        };
        Ok(())
    }

    fn texture_id(&self) -> Option<TextureId> {
        self.texture_id
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn read_rgba(&self, render_state: &egui_wgpu::RenderState) -> Result<Vec<u8>, String> {
        let targets = self
            .targets
            .as_ref()
            .ok_or_else(|| "No color target to read; render a frame first".to_string())?;
        read_texture_rgba(render_state, &targets.color, targets.width, targets.height)
    }

    fn free_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        if let Some(id) = self.texture_id.take() {
            render_state.renderer.write().free_texture(&id);
        }
    }

    fn render_style(&self) -> RenderStyle {
        self.render_style
    }

    /// `Circles` (half-van-der-Waals spheres), `BallOnly` (space filling) and
    /// `BallStick` draw as themselves; `Wireframe` is drawn as licorice.
    /// (`BallOnly` is withdrawn from the `OffscreenRenderer`, which draws it
    /// as `Circles`; this renderer still draws it itself.)
    fn set_render_style(&mut self, render_style: RenderStyle) {
        self.render_style = render_style;
    }

    fn add_additional_render(&mut self, render: Box<dyn AdditionalRender>) {
        self.additional_renders.push(render);
    }

    /// The pen line. Its width is the style's line width times the
    /// [pixel scale](SketchRenderer::pixel_scale); a *negative* width
    /// reports a hidden outline while still carrying the scale.
    fn outline(&self) -> Option<Outline> {
        let width = self.outline_px();
        Some(Outline {
            width_px: if self.outline_enabled { width } else { -width },
            color: self.outline_color.unwrap_or(self.style.outline_color()),
        })
    }

    /// Setting a width sets the pen size: every mark scales with it (the
    /// pixel scale becomes `|width| / style line width`). This is how
    /// [`crate::InteractiveMoleculeViewport::render_image`] makes an export
    /// at `k` times the screen resolution draw with a `k` times larger pen.
    /// A positive width shows the outline, a negative one hides it, `None`
    /// hides it and keeps the scale.
    fn set_outline(&mut self, outline: Option<Outline>) {
        match outline {
            Some(o) if o.width_px.is_finite() && o.width_px != 0.0 => {
                self.pixel_scale = o.width_px.abs() / self.style.base_outline_px();
                self.outline_enabled = o.width_px > 0.0;
                self.outline_color = if o.color == self.style.outline_color() {
                    None
                } else {
                    Some(o.color)
                };
            }
            _ => self.outline_enabled = false,
        }
    }

    fn is_low_mode(&self) -> bool {
        self.moving
    }

    /// The sketch renderer has no LOD; the viewport locks it only around an
    /// image export, so a locked renderer draws export frames: transparent
    /// background, no paper texture.
    fn set_lod_locked(&mut self, locked: bool) {
        self.exporting = locked;
    }

    fn wants_refinement(&self) -> bool {
        self.last_info.draft
    }

    fn overlay_bounding_sphere(&self) -> Option<(lin_alg::f32::Vec3, f32)> {
        self.overlay_bounds
    }
}

/// Copy an `Rgba8Unorm` texture back as tightly packed top-down rows.
fn read_texture_rgba(
    render_state: &egui_wgpu::RenderState,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("Color target has zero size".to_string());
    }
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let device = &render_state.device;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sketch-readback"),
        size: padded as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sketch-readback-encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let submission = render_state.queue.submit(std::iter::once(encoder.finish()));
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .map_err(|e| format!("Readback poll failed: {e}"))?;
    let mut out = Vec::with_capacity(unpadded as usize * height as usize);
    {
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Readback map failed: {e}"))?;
        for row in 0..height as usize {
            let start = row * padded as usize;
            out.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
    }
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(name: &str, src: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} failed to parse:\n{}", e.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));
        module
    }

    fn entry_points(module: &naga::Module) -> Vec<&str> {
        module
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect()
    }

    #[test]
    fn sketch_shaders_validate_with_naga() {
        let g = validate("gbuffer", &gpu::gbuffer_source());
        assert_eq!(entry_points(&g), ["vs_sphere", "vs_cylinder", "fs_prim"]);
        let c = validate("composite", &gpu::composite_source());
        assert_eq!(
            entry_points(&c),
            ["vs_full", "fs_composite", "fs_composite_layer"]
        );
        let o = validate("overlay", &gpu::overlay_source());
        assert_eq!(
            entry_points(&o),
            ["vs_ov_sphere", "fs_ov_sphere", "vs_ov_mesh", "fs_ov_mesh"]
        );
    }

    #[test]
    fn uniform_layout_matches_the_shader() {
        let module = validate("composite", &gpu::composite_source());
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Frame"))
            .expect("Frame struct");
        assert_eq!(
            layouter[handle].size as usize,
            std::mem::size_of::<FrameUniform>()
        );
        let (prim, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Prim"))
            .expect("Prim struct");
        assert_eq!(
            layouter[prim].size as usize,
            std::mem::size_of::<scene::GpuPrim>()
        );
    }

    #[test]
    fn inverse_round_trips() {
        let m = [
            1.2, 0.1, 0.0, 0.0, 0.0, 0.9, 0.3, 0.0, 0.2, 0.0, 1.1, 1.0, 0.5, -0.4, 2.0, 3.0f32,
        ];
        let inv = invert4(&m).unwrap();
        for r in 0..4 {
            for c in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += m[k * 4 + r] * inv[c * 4 + k];
                }
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-4, "{r},{c}: {s}");
            }
        }
    }

    #[test]
    fn outline_carries_the_pixel_scale_both_ways() {
        let mut r = SketchRenderer::with_style(SketchStyle::TechnicalPen);
        let o = r.outline().unwrap();
        assert_eq!(o.width_px, SketchStyle::TechnicalPen.base_outline_px());
        // What render_image does around an export at 3x.
        r.set_outline(Some(Outline {
            width_px: o.width_px * 3.0,
            ..o
        }));
        assert!((r.pixel_scale() - 3.0).abs() < 1e-6);
        r.set_outline(Some(o));
        assert!((r.pixel_scale() - 1.0).abs() < 1e-6);

        // A hidden outline still carries the scale.
        r.set_outline_enabled(false);
        let hidden = r.outline().unwrap();
        assert!(hidden.width_px < 0.0);
        r.set_outline(Some(Outline {
            width_px: hidden.width_px * 2.0,
            ..hidden
        }));
        assert!((r.pixel_scale() - 2.0).abs() < 1e-6);
        assert!(!r.outline_enabled());
    }
}
