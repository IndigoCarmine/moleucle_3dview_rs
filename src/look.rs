//! Presentation looks: background, lighting, material, post effects and
//! colour palettes, chosen as a whole so that picking one preset looks good
//! without any further tuning.
//!
//! Everything here is plain CPU data. [`crate::PresentationRenderer`] renders a
//! [`Look`] completely; the colour functions ([`element_color`],
//! [`unit_color`], [`unit_atom_color`] and their [`Look`] methods) are just as
//! useful with [`crate::OffscreenRenderer`] through per-atom colours, at no
//! cost to its speed.
//!
//! All colours are **sRGB** (gamma-encoded) straight RGB in `0.0..=1.0`, like
//! everywhere else in the crate. The presentation renderer converts them to
//! linear light itself.
//!
//! # Presets
//!
//! | preset | background | character |
//! |---|---|---|
//! | [`Look::paper`] | white | matte, dark carbons, outlines — print / poster |
//! | [`Look::stage`] | black | slightly glossy with a rim light, light carbons — slides |
//! | [`Look::porcelain`] | warm off-white | creamy glazed balls, deep soft shadows, no lines |
//! | [`Look::titanium`] | charcoal | brushed-metal spheres with an iridescent edge |
//! | [`Look::frosted_glass`] | navy | translucent glass beads, bright rims |
//! | [`Look::editorial`] | white | flat illustration, an ink line around every atom |
//!
//! # Unit colouring
//!
//! "Unit" means any grouping the caller cares about: the molecules of an
//! assembly, or the parts of one molecule (a porphyrin core versus its phenyl
//! arms). The same rule serves both — [`unit_atom_color`]: carbons take the
//! unit's colour, hydrogens a light tint of it, and heteroatoms keep their
//! element colour so the chemistry stays readable.

/// The background family a look is designed for. Decides which curated
/// palette the colours come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Theme {
    /// Light background (white paper, posters, journal figures).
    Paper,
    /// Dark background (slides, projectors).
    Stage,
}

/// How surfaces respond to light.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Material {
    /// Diffuse plus a Blinn–Phong highlight and an optional rim light.
    Standard,
    /// Matte body with a broad, weak glaze sheen.
    Porcelain,
    /// Metallic: colour-tinted environment reflection, Fresnel edge with a
    /// slight iridescent shift, sharp highlight.
    Metal,
    /// Translucent glass: transparent centre, bright opaque rim. Drawn with
    /// order-independent transparency.
    Glass,
    /// Flat illustration: two tones, no highlight.
    Toon,
}

/// Which colour table a look's [`Look::element_color`] uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Palette {
    Paper,
    Stage,
    Porcelain,
    Titanium,
    Glass,
    Editorial,
}

/// Lights, all defined in view space (x right, y up, z towards the viewer) so
/// they follow the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightRig {
    /// Direction *towards* the key light.
    pub key_dir: [f32; 3],
    pub key: f32,
    /// Direction towards the fill light.
    pub fill_dir: [f32; 3],
    pub fill: f32,
    /// Hemispheric ambient: intensity from above / from below.
    pub ambient_sky: f32,
    pub ambient_ground: f32,
    /// Highlight strength and Blinn–Phong exponent.
    pub specular: f32,
    pub shininess: f32,
    /// Rim (back) light strength and falloff exponent; `0.0` for none.
    pub rim: f32,
    pub rim_power: f32,
}

/// Screen-space ambient occlusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ao {
    /// `0.0` disables AO; `1.0` applies the full occlusion.
    pub strength: f32,
    /// Sampling radius in nanometres.
    pub radius_nm: f32,
}

/// What a silhouette line is drawn along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SilhouetteMode {
    /// Depth discontinuities only: the outer outline and where one part of the
    /// molecule passes in front of another.
    Depth,
    /// Depth discontinuities plus every boundary between two different atoms
    /// (or bonds), so each sphere gets its own outline.
    EveryAtom,
}

/// Ink lines drawn in post-processing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Silhouette {
    /// Line width in output pixels; `0.0` disables the lines.
    pub width_px: f32,
    pub color: [f32; 3],
    pub mode: SilhouetteMode,
    /// A depth step counts as an edge when it exceeds this fraction of the
    /// scene's depth extent (with a floor of a few hundredths of a nm).
    pub depth_jump: f32,
}

/// Fade towards the background with depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthCue {
    /// Fraction of the background mixed in at the far end of the scene.
    pub strength: f32,
    /// Where the fade starts, as a fraction of the scene depth (0 = nearest).
    pub start: f32,
}

/// A soft shadow the molecule casts onto the backdrop (screen space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackdropShadow {
    /// Darkening at full coverage; `0.0` disables it.
    pub strength: f32,
    /// Blur radius as a fraction of the output height.
    pub radius: f32,
    /// Offset (right, down) as a fraction of the output height.
    pub offset: [f32; 2],
}

/// Everything that decides how a molecule looks, as one preset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    pub name: &'static str,
    pub theme: Theme,
    /// Straight sRGB RGBA background.
    pub background: [f32; 4],
    pub material: Material,
    pub palette: Palette,
    pub light: LightRig,
    pub ao: Ao,
    pub silhouette: Silhouette,
    pub depth_cue: DepthCue,
    pub backdrop_shadow: BackdropShadow,
    /// Supersampling factor of still frames (`1` = none). The renderer lowers
    /// it while the camera moves, for very large systems and to fit texture
    /// limits.
    pub ssaa: u32,
}

/// Width in screen pixels of the ink line [`Look::outline_when_on`] gives a
/// look that draws none of its own.
pub const FORCED_OUTLINE_WIDTH_PX: f32 = 1.5;

const NO_SHADOW: BackdropShadow = BackdropShadow {
    strength: 0.0,
    radius: 0.0,
    offset: [0.0, 0.0],
};

impl Look {
    /// White background: matte, charcoal carbons, crisp outlines. For print,
    /// posters and journal figures.
    pub fn paper() -> Self {
        Self {
            name: "Paper",
            theme: Theme::Paper,
            background: [1.0, 1.0, 1.0, 1.0],
            material: Material::Standard,
            palette: Palette::Paper,
            light: LightRig {
                key_dir: [-0.45, 0.6, 0.66],
                key: 0.62,
                fill_dir: [0.6, -0.15, 0.78],
                fill: 0.16,
                ambient_sky: 0.58,
                ambient_ground: 0.36,
                specular: 0.10,
                shininess: 14.0,
                rim: 0.0,
                rim_power: 3.0,
            },
            ao: Ao {
                strength: 0.9,
                radius_nm: 0.4,
            },
            silhouette: Silhouette {
                width_px: 1.6,
                color: [0.07, 0.07, 0.09],
                mode: SilhouetteMode::Depth,
                depth_jump: 0.03,
            },
            depth_cue: DepthCue {
                strength: 0.32,
                start: 0.35,
            },
            backdrop_shadow: NO_SHADOW,
            ssaa: 2,
        }
    }

    /// Black background: light carbons, a little gloss and a weak rim light.
    /// For slides and projectors.
    pub fn stage() -> Self {
        Self {
            name: "Stage",
            theme: Theme::Stage,
            background: [0.0, 0.0, 0.0, 1.0],
            material: Material::Standard,
            palette: Palette::Stage,
            light: LightRig {
                key_dir: [-0.45, 0.6, 0.66],
                key: 0.78,
                fill_dir: [0.6, -0.15, 0.78],
                fill: 0.14,
                ambient_sky: 0.36,
                ambient_ground: 0.16,
                specular: 0.38,
                shininess: 42.0,
                rim: 0.32,
                rim_power: 3.0,
            },
            ao: Ao {
                strength: 0.8,
                radius_nm: 0.4,
            },
            silhouette: Silhouette {
                width_px: 1.4,
                color: [0.0, 0.0, 0.0],
                mode: SilhouetteMode::Depth,
                depth_jump: 0.03,
            },
            depth_cue: DepthCue {
                strength: 0.55,
                start: 0.3,
            },
            backdrop_shadow: NO_SHADOW,
            ssaa: 2,
        }
    }

    /// 06 Porcelain: warm off-white backdrop, creamy glazed balls, deep soft
    /// contact shadows and a soft shadow on the backdrop. No lines.
    pub fn porcelain() -> Self {
        Self {
            name: "06 Porcelain",
            theme: Theme::Paper,
            background: hex(0xF2ECE5, 1.0),
            material: Material::Porcelain,
            palette: Palette::Porcelain,
            light: LightRig {
                key_dir: [-0.4, 0.65, 0.65],
                key: 0.68,
                fill_dir: [0.55, -0.1, 0.83],
                fill: 0.14,
                ambient_sky: 0.52,
                ambient_ground: 0.3,
                specular: 0.16,
                shininess: 9.0,
                rim: 0.0,
                rim_power: 3.0,
            },
            ao: Ao {
                strength: 1.0,
                radius_nm: 0.42,
            },
            silhouette: Silhouette {
                width_px: 0.0,
                color: [0.0, 0.0, 0.0],
                mode: SilhouetteMode::Depth,
                depth_jump: 0.03,
            },
            depth_cue: DepthCue {
                strength: 0.12,
                start: 0.4,
            },
            backdrop_shadow: BackdropShadow {
                strength: 0.22,
                radius: 0.018,
                offset: [0.006, 0.012],
            },
            ssaa: 2,
        }
    }

    /// 07 Titanium: charcoal backdrop, metallic spheres with a tinted
    /// reflection, a sharp highlight and a blue–violet sheen at the edges.
    pub fn titanium() -> Self {
        Self {
            name: "07 Titanium",
            theme: Theme::Stage,
            background: hex(0x2A2B2F, 1.0),
            material: Material::Metal,
            palette: Palette::Titanium,
            light: LightRig {
                key_dir: [-0.4, 0.62, 0.68],
                key: 0.55,
                fill_dir: [0.6, -0.2, 0.77],
                fill: 0.1,
                ambient_sky: 0.25,
                ambient_ground: 0.1,
                specular: 1.1,
                shininess: 90.0,
                rim: 0.3,
                rim_power: 3.5,
            },
            ao: Ao {
                strength: 0.85,
                radius_nm: 0.35,
            },
            silhouette: Silhouette {
                width_px: 0.0,
                color: [0.0, 0.0, 0.0],
                mode: SilhouetteMode::Depth,
                depth_jump: 0.03,
            },
            depth_cue: DepthCue {
                strength: 0.25,
                start: 0.4,
            },
            backdrop_shadow: BackdropShadow {
                strength: 0.35,
                radius: 0.016,
                offset: [0.005, 0.01],
            },
            ssaa: 2,
        }
    }

    /// 08 Frosted glass: deep navy backdrop, translucent glass beads with
    /// bright rims; heteroatoms more opaque and glowing.
    pub fn frosted_glass() -> Self {
        Self {
            name: "08 Frosted glass",
            theme: Theme::Stage,
            background: hex(0x0B1A33, 1.0),
            material: Material::Glass,
            palette: Palette::Glass,
            light: LightRig {
                key_dir: [-0.4, 0.62, 0.68],
                key: 0.5,
                fill_dir: [0.6, -0.2, 0.77],
                fill: 0.1,
                ambient_sky: 0.35,
                ambient_ground: 0.2,
                specular: 0.9,
                shininess: 220.0,
                rim: 1.1,
                rim_power: 2.2,
            },
            ao: Ao {
                strength: 0.0,
                radius_nm: 0.3,
            },
            silhouette: Silhouette {
                width_px: 0.0,
                color: [0.0, 0.0, 0.0],
                mode: SilhouetteMode::Depth,
                depth_jump: 0.03,
            },
            depth_cue: DepthCue {
                strength: 0.0,
                start: 0.4,
            },
            backdrop_shadow: NO_SHADOW,
            ssaa: 2,
        }
    }

    /// 09 Editorial: white background, flat two-tone fills and a navy ink line
    /// around every atom. No highlight, no depth cue.
    pub fn editorial() -> Self {
        Self {
            name: "09 Editorial",
            theme: Theme::Paper,
            background: [1.0, 1.0, 1.0, 1.0],
            material: Material::Toon,
            palette: Palette::Editorial,
            light: LightRig {
                key_dir: [-0.45, 0.6, 0.66],
                key: 1.0,
                fill_dir: [0.0, 0.0, 1.0],
                fill: 0.0,
                ambient_sky: 0.0,
                ambient_ground: 0.0,
                specular: 0.0,
                shininess: 1.0,
                rim: 0.0,
                rim_power: 1.0,
            },
            ao: Ao {
                strength: 0.0,
                radius_nm: 0.3,
            },
            silhouette: Silhouette {
                width_px: 1.7,
                color: srgb_hex(0x1A2236),
                mode: SilhouetteMode::EveryAtom,
                depth_jump: 0.03,
            },
            depth_cue: DepthCue {
                strength: 0.0,
                start: 0.4,
            },
            backdrop_shadow: NO_SHADOW,
            ssaa: 2,
        }
    }

    /// The ink line to draw when a host switches outlines **on** for this look,
    /// in screen pixels and sRGB, for [`crate::MoleculeRenderer::set_outline`]
    /// (scaled like any outline for an export): the look's own
    /// [`Silhouette`] when it has one (Paper, Stage, Editorial), otherwise
    /// [`FORCED_OUTLINE_WIDTH_PX`] wide in the ink of its theme's lined preset
    /// (Paper's near-black on light looks, Stage's black on dark ones).
    ///
    /// The line follows the look's [`SilhouetteMode`]: Editorial's line
    /// around every atom is its silhouette, so it comes and goes with it.
    pub fn outline_when_on(&self) -> crate::Outline {
        let own = self.silhouette;
        if own.width_px > 0.0 {
            return crate::Outline {
                width_px: own.width_px,
                color: own.color,
            };
        }
        crate::Outline {
            width_px: FORCED_OUTLINE_WIDTH_PX,
            color: Self::for_theme(self.theme).silhouette.color,
        }
    }

    /// Every preset, in menu order.
    pub fn presets() -> [Look; 6] {
        [
            Self::paper(),
            Self::stage(),
            Self::porcelain(),
            Self::titanium(),
            Self::frosted_glass(),
            Self::editorial(),
        ]
    }

    /// The preset for `theme` ([`Look::paper`] or [`Look::stage`]).
    pub fn for_theme(theme: Theme) -> Self {
        match theme {
            Theme::Paper => Self::paper(),
            Theme::Stage => Self::stage(),
        }
    }

    /// This look's colour for an element (sRGB, opaque).
    pub fn element_color(&self, element: &str) -> [f32; 4] {
        palette_element_color(self.palette, element)
    }

    /// This look's colour for unit `index` (sRGB, opaque).
    pub fn unit_color(&self, index: usize) -> [f32; 4] {
        let base = unit_color(self.theme, index);
        let rgb = [base[0], base[1], base[2]];
        let rgb = match self.palette {
            Palette::Paper | Palette::Stage => rgb,
            // Pastel glaze.
            Palette::Porcelain => mix3(rgb, srgb_hex(0xEDE6DA), 0.35),
            // Darker, steel-tinted metal.
            Palette::Titanium => mix3(rgb, srgb_hex(0x5F7390), 0.3),
            Palette::Glass => mix3(rgb, [1.0, 1.0, 1.0], 0.2),
            Palette::Editorial => mix3(rgb, [1.0, 1.0, 1.0], 0.3),
        };
        [rgb[0], rgb[1], rgb[2], 1.0]
    }

    /// The "unit + heteroatom" rule for this look (see [`unit_atom_color`]).
    pub fn unit_atom_color(&self, unit: usize, element: &str) -> [f32; 4] {
        match normalized_element(element) {
            Some(El::C) => self.unit_color(unit),
            Some(El::H) => {
                let u = self.unit_color(unit);
                let t = hydrogen_tint(self.theme);
                let rgb = mix3([u[0], u[1], u[2]], [1.0, 1.0, 1.0], t);
                [rgb[0], rgb[1], rgb[2], 1.0]
            }
            _ => self.element_color(element),
        }
    }
}

impl Default for Look {
    fn default() -> Self {
        Self::paper()
    }
}

/// How far hydrogens are lightened towards white under unit colouring.
fn hydrogen_tint(theme: Theme) -> f32 {
    match theme {
        Theme::Paper => 0.6,
        Theme::Stage => 0.55,
    }
}

// ---------------------------------------------------------------------------
// Palettes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum El {
    H,
    C,
    N,
    O,
    F,
    P,
    S,
    Cl,
    Br,
    I,
    B,
    Si,
}

fn normalized_element(element: &str) -> Option<El> {
    let bytes = element.trim().as_bytes();
    let up = |b: u8| b.to_ascii_uppercase();
    match bytes {
        [a] => match up(*a) {
            b'H' => Some(El::H),
            b'C' => Some(El::C),
            b'N' => Some(El::N),
            b'O' => Some(El::O),
            b'F' => Some(El::F),
            b'P' => Some(El::P),
            b'S' => Some(El::S),
            b'I' => Some(El::I),
            b'B' => Some(El::B),
            _ => None,
        },
        [a, b] => match (up(*a), up(*b)) {
            (b'C', b'L') => Some(El::Cl),
            (b'B', b'R') => Some(El::Br),
            (b'S', b'I') => Some(El::Si),
            _ => None,
        },
        _ => None,
    }
}

/// Element colour designed for `theme`'s background (sRGB, opaque).
///
/// Paper: charcoal carbon, light-grey hydrogen (outlines keep it readable),
/// deep heteroatom colours with at least 3:1 contrast against white.
/// Stage: light-grey carbon, white hydrogen, bright heteroatoms with at least
/// 3:1 contrast against black.
pub fn element_color(theme: Theme, element: &str) -> [f32; 4] {
    palette_element_color(
        match theme {
            Theme::Paper => Palette::Paper,
            Theme::Stage => Palette::Stage,
        },
        element,
    )
}

fn palette_element_color(palette: Palette, element: &str) -> [f32; 4] {
    let el = normalized_element(element);
    let hexv = match palette {
        Palette::Paper => match el {
            Some(El::H) => 0xD4D6DA,
            Some(El::C) => 0x464A52,
            Some(El::N) => 0x2B5CC8,
            Some(El::O) => 0xD2342A,
            Some(El::F) => 0x2E8A3A,
            Some(El::Cl) => 0x2B8A2B,
            Some(El::Br) => 0x8E2A1E,
            Some(El::I) => 0x6A2C8E,
            Some(El::S) => 0xA88400,
            Some(El::P) => 0xC25E00,
            Some(El::B) => 0xB0604A,
            Some(El::Si) => 0x8A6A3A,
            None => 0x9A3D8C,
        },
        Palette::Stage => match el {
            Some(El::H) => 0xF4F4F4,
            Some(El::C) => 0xBEC2C8,
            Some(El::N) => 0x6E9BFF,
            Some(El::O) => 0xFF5C4D,
            Some(El::F) => 0x8FE07A,
            Some(El::Cl) => 0x5FD35F,
            Some(El::Br) => 0xD9705A,
            Some(El::I) => 0xB57BE0,
            Some(El::S) => 0xFFD84A,
            Some(El::P) => 0xFF9A3C,
            Some(El::B) => 0xFFB0A0,
            Some(El::Si) => 0xE0C89A,
            None => 0xE88AD8,
        },
        Palette::Porcelain => match el {
            Some(El::H) => 0xF8F5EF,
            Some(El::C) => 0xEDE6DA,
            Some(El::N) => 0x8DB4DE,
            Some(El::O) => 0xE2675C,
            Some(El::S) => 0xE8C66A,
            Some(El::P) => 0xEFA067,
            Some(El::F) | Some(El::Cl) => 0x9CCB8E,
            Some(El::Br) => 0xC07A62,
            Some(El::I) => 0xA98BC4,
            Some(El::B) => 0xE9B6A8,
            Some(El::Si) => 0xD8C7A6,
            None => 0xD9A5C9,
        },
        Palette::Titanium => match el {
            Some(El::H) => 0xB7C3D3,
            Some(El::C) => 0x7A93B8,
            Some(El::N) => 0x3D6FE0,
            Some(El::O) => 0xD2463C,
            Some(El::S) => 0xD4AE3A,
            Some(El::P) => 0xD8803A,
            Some(El::F) | Some(El::Cl) => 0x52B052,
            Some(El::Br) => 0xA4503C,
            Some(El::I) => 0x8A5AC0,
            Some(El::B) => 0xD08C80,
            Some(El::Si) => 0xB09A70,
            None => 0xB070B0,
        },
        Palette::Glass => match el {
            Some(El::H) => 0xE6FAFF,
            Some(El::C) => 0x86D9E3,
            Some(El::N) => 0x4F7DFF,
            Some(El::O) => 0xFF5148,
            Some(El::S) => 0xFFD84A,
            Some(El::P) => 0xFF9A3C,
            Some(El::F) | Some(El::Cl) => 0x6EF07A,
            Some(El::Br) => 0xE06A50,
            Some(El::I) => 0xB57BFF,
            Some(El::B) => 0xFFB0A0,
            Some(El::Si) => 0xE0C89A,
            None => 0xFF8AE0,
        },
        Palette::Editorial => match el {
            Some(El::H) => 0xF7F8FA,
            Some(El::C) => 0xE3E5E8,
            Some(El::N) => 0x4F86D6,
            Some(El::O) => 0xE8735F,
            Some(El::S) => 0xF2CF55,
            Some(El::P) => 0xF2A057,
            Some(El::F) | Some(El::Cl) => 0x7CC48A,
            Some(El::Br) => 0xB8604C,
            Some(El::I) => 0x9A78C8,
            Some(El::B) => 0xF0B8A8,
            Some(El::Si) => 0xD8C7A6,
            None => 0xD58AC8,
        },
    };
    hex(hexv, 1.0)
}

/// Curated unit palette for white backgrounds: Okabe–Ito based, darkened so
/// that every colour keeps at least 3:1 contrast against white, ordered so
/// that neighbours differ strongly.
const PAPER_UNITS: [u32; 10] = [
    0x0072B2, // blue
    0xD55E00, // vermillion
    0x009E73, // bluish green
    0xB4589A, // reddish purple
    0xB07800, // dark amber
    0x3B3B98, // indigo
    0x5A8A00, // olive green
    0xB8323C, // crimson
    0x1F8FA8, // teal
    0x7A4A2A, // umber
];

/// Curated unit palette for black backgrounds: Okabe–Ito based, brightened so
/// that every colour keeps at least 3:1 contrast against black.
const STAGE_UNITS: [u32; 10] = [
    0x56B4E9, // sky blue
    0xE69F00, // orange
    0x2FD3A0, // bluish green
    0xE38CC4, // reddish purple
    0xF0E442, // yellow
    0x8C8CFF, // periwinkle
    0xFF6E4A, // vermillion
    0xA6D854, // lime
    0xC49BFF, // lavender
    0x5FE0E0, // cyan
];

/// Colour of unit `index` for `theme` (sRGB, opaque).
///
/// The first ten are curated; beyond that the palette repeats with a
/// lightness shift per cycle (darker on Paper, lighter on Stage, so contrast
/// against the background only improves) and the order rotated, so a
/// repeated hue never lands next to its earlier copy.
pub fn unit_color(theme: Theme, index: usize) -> [f32; 4] {
    let table = match theme {
        Theme::Paper => &PAPER_UNITS,
        Theme::Stage => &STAGE_UNITS,
    };
    let n = table.len();
    let cycle = index / n;
    let slot = (index + 3 * cycle) % n;
    let base = srgb_hex(table[slot]);
    let step = (cycle % 3) as f32;
    let rgb = match theme {
        Theme::Paper => mix3(base, [0.0, 0.0, 0.0], 0.18 * step),
        Theme::Stage => mix3(base, [1.0, 1.0, 1.0], 0.2 * step),
    };
    [rgb[0], rgb[1], rgb[2], 1.0]
}

/// The default "unit + heteroatom" colouring for `theme`: carbon takes the
/// unit colour, hydrogen a light tint of it, every other element keeps its
/// [`element_color`].
pub fn unit_atom_color(theme: Theme, unit: usize, element: &str) -> [f32; 4] {
    Look::for_theme(theme).unit_atom_color(unit, element)
}

// ---------------------------------------------------------------------------
// Colour math (also used by the renderer and the tests)
// ---------------------------------------------------------------------------

/// `0xRRGGBB` to sRGB floats.
pub const fn srgb_hex(rgb: u32) -> [f32; 3] {
    [
        ((rgb >> 16) & 0xff) as f32 / 255.0,
        ((rgb >> 8) & 0xff) as f32 / 255.0,
        (rgb & 0xff) as f32 / 255.0,
    ]
}

const fn hex(rgb: u32, alpha: f32) -> [f32; 4] {
    let c = srgb_hex(rgb);
    [c[0], c[1], c[2], alpha]
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// sRGB transfer function, encoded → linear.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// WCAG relative luminance of an sRGB colour.
pub fn relative_luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * srgb_to_linear(rgb[0])
        + 0.7152 * srgb_to_linear(rgb[1])
        + 0.0722 * srgb_to_linear(rgb[2])
}

/// WCAG contrast ratio between two sRGB colours (`1.0..=21.0`).
pub fn contrast_ratio(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (la, lb) = (relative_luminance(a), relative_luminance(b));
    let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// CIE L*a*b* (D65) of an sRGB colour.
pub fn srgb_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(srgb_to_linear);
    let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIE76 colour difference between two sRGB colours.
pub fn delta_e(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (la, lb) = (srgb_to_lab(a), srgb_to_lab(b));
    ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2)).sqrt()
}

// ---------------------------------------------------------------------------
// Style dimensions
// ---------------------------------------------------------------------------

/// Fixed geometry presets of the presentation styles (nanometres).
pub mod dimensions {
    /// Ball & stick: atom radius as a fraction of the van der Waals radius.
    pub const BALL_STICK_ATOM_SCALE: f32 = 0.25;
    /// Ball & stick: bond radius (0.14 Å).
    pub const BALL_STICK_BOND_RADIUS: f32 = 0.014;
    /// Licorice: atom and bond radius (0.2 Å).
    pub const LICORICE_RADIUS: f32 = 0.02;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb(c: [f32; 4]) -> [f32; 3] {
        [c[0], c[1], c[2]]
    }

    const ELEMENTS: [&str; 12] = [
        "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si", "Xx",
    ];

    #[test]
    fn unit_colours_keep_3_to_1_contrast_against_their_background() {
        for theme in [Theme::Paper, Theme::Stage] {
            let bg = rgb(Look::for_theme(theme).background);
            for i in 0..40 {
                let c = rgb(unit_color(theme, i));
                let ratio = contrast_ratio(c, bg);
                assert!(
                    ratio >= 3.0,
                    "{theme:?} unit {i} {c:?}: contrast {ratio:.2}"
                );
            }
        }
    }

    #[test]
    fn element_colours_keep_3_to_1_contrast_except_hydrogen() {
        for theme in [Theme::Paper, Theme::Stage] {
            let bg = rgb(Look::for_theme(theme).background);
            for el in ELEMENTS {
                let c = rgb(element_color(theme, el));
                let ratio = contrast_ratio(c, bg);
                assert!(ratio >= 3.0, "{theme:?} {el} {c:?}: contrast {ratio:.2}");
            }
        }
    }

    #[test]
    fn adjacent_unit_colours_are_clearly_distinct() {
        for theme in [Theme::Paper, Theme::Stage] {
            for i in 0..39 {
                let a = rgb(unit_color(theme, i));
                let b = rgb(unit_color(theme, i + 1));
                let de = delta_e(a, b);
                assert!(de >= 20.0, "{theme:?} units {i}/{}: dE {de:.1}", i + 1);
            }
            // The curated ten are all mutually distinguishable.
            for i in 0..10 {
                for j in (i + 1)..10 {
                    let de = delta_e(rgb(unit_color(theme, i)), rgb(unit_color(theme, j)));
                    assert!(de >= 12.0, "{theme:?} units {i}/{j}: dE {de:.1}");
                }
            }
        }
    }

    #[test]
    fn unit_rule_colours_carbon_tints_hydrogen_and_keeps_heteroatoms() {
        for look in Look::presets() {
            let unit = look.unit_color(3);
            assert_eq!(look.unit_atom_color(3, "C"), unit);
            assert_eq!(look.unit_atom_color(3, "c"), unit);
            assert_eq!(look.unit_atom_color(3, "O"), look.element_color("O"));
            assert_eq!(look.unit_atom_color(3, "N"), look.element_color("N"));
            let h = look.unit_atom_color(3, "H");
            assert!(relative_luminance(rgb(h)) > relative_luminance(rgb(unit)));
        }
    }

    #[test]
    fn cycling_beyond_ten_changes_lightness() {
        for theme in [Theme::Paper, Theme::Stage] {
            let first = rgb(unit_color(theme, 0));
            // Three lightness steps: the first 30 units are all different.
            let again = (1..30)
                .map(|i| rgb(unit_color(theme, i)))
                .filter(|c| delta_e(*c, first) < 1.0)
                .count();
            assert_eq!(again, 0, "{theme:?}: unit 0 repeats exactly");
        }
    }

    #[test]
    fn colour_math_reference_values() {
        assert!((contrast_ratio([0.0; 3], [1.0; 3]) - 21.0).abs() < 1e-3);
        let lab = srgb_to_lab([1.0, 1.0, 1.0]);
        assert!((lab[0] - 100.0).abs() < 0.1 && lab[1].abs() < 0.5 && lab[2].abs() < 0.5);
    }

    #[test]
    fn outline_when_on_keeps_a_look_s_own_line_and_gives_the_others_one() {
        for look in Look::presets() {
            let line = look.outline_when_on();
            assert!(line.width_px > 0.0, "{}: a visible line", look.name);
            if look.silhouette.width_px > 0.0 {
                assert_eq!(line.width_px, look.silhouette.width_px, "{}", look.name);
                assert_eq!(line.color, look.silhouette.color, "{}", look.name);
            } else {
                assert_eq!(line.width_px, FORCED_OUTLINE_WIDTH_PX, "{}", look.name);
                let ink = Look::for_theme(look.theme).silhouette.color;
                assert_eq!(line.color, ink, "{}: its theme's ink", look.name);
            }
        }
        // A look whose line was switched off still gets one back.
        let mut paper = Look::paper();
        paper.silhouette.width_px = 0.0;
        assert_eq!(paper.outline_when_on().width_px, FORCED_OUTLINE_WIDTH_PX);
    }
}
