//! Look of the schematic renderer: palette, unit colouring, shading.

use super::skeleton::{PartClass, SkeletonParams};

/// An sRGB colour from a `0xRRGGBB` literal, components in `0.0..=1.0`.
pub const fn hex(rgb: u32) -> [f32; 3] {
    [
        ((rgb >> 16) & 0xff) as f32 / 255.0,
        ((rgb >> 8) & 0xff) as f32 / 255.0,
        (rgb & 0xff) as f32 / 255.0,
    ]
}

/// Which kind of background a palette is designed for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Theme {
    /// Off-white paper: dark teal backbone, sage chains, coral polar groups.
    #[default]
    Light,
    /// Near-black screen or slide: the same hues, lifted so they read on
    /// black (bright teal, light sage, warm coral).
    Dark,
}

/// Smallest WCAG contrast ratio every class colour of a preset keeps against
/// its background, unit colours included.
pub const MIN_CONTRAST: f32 = 3.0;

/// One hue family: how backbone and chains of a unit are coloured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueFamily {
    /// Rings and conjugated chains (the strongest colour of the family).
    pub backbone: [f32; 3],
    /// Aliphatic capsules next to the attachment.
    pub aliphatic: [f32; 3],
    /// Aliphatic capsules at a free chain end.
    pub aliphatic_tip: [f32; 3],
}

impl HueFamily {
    /// The reference look on paper: dark teal backbone, sage chains, getting
    /// slightly lighter towards the tips (as light as 3:1 contrast on the
    /// off-white background allows).
    pub const TEAL_SAGE: HueFamily = HueFamily {
        backbone: hex(0x1F4E4F),
        aliphatic: hex(0x5E8E5A),
        aliphatic_tip: hex(0x6A9866),
    };

    /// The same family for dark backgrounds: bright teal backbone, light sage
    /// chains, lighter still at the tips.
    pub const TEAL_SAGE_DARK: HueFamily = HueFamily {
        backbone: hex(0x52ABA5),
        aliphatic: hex(0x93BF8C),
        aliphatic_tip: hex(0xC4DFBC),
    };

    /// A family derived from one mid-tone colour for a light background:
    /// darkened for the backbone, the chains near the base colour.
    pub fn from_base(base: [f32; 3]) -> Self {
        Self::from_base_for(base, Theme::Light, hex(0xFAF7F2))
    }

    /// A family derived from one mid-tone colour for `theme`, with every
    /// colour pushed (towards black on a light background, towards white on
    /// a dark one) until it keeps [`MIN_CONTRAST`] against `background`.
    pub fn from_base_for(base: [f32; 3], theme: Theme, background: [f32; 3]) -> Self {
        let family = match theme {
            Theme::Light => Self {
                backbone: mix(base, [0.0; 3], 0.45),
                aliphatic: mix(base, [1.0; 3], 0.10),
                aliphatic_tip: mix(base, [1.0; 3], 0.22),
            },
            Theme::Dark => Self {
                backbone: mix(base, [1.0; 3], 0.20),
                aliphatic: mix(base, [1.0; 3], 0.45),
                aliphatic_tip: mix(base, [1.0; 3], 0.65),
            },
        };
        Self {
            backbone: ensure_contrast(family.backbone, background, MIN_CONTRAST),
            aliphatic: ensure_contrast(family.aliphatic, background, MIN_CONTRAST),
            aliphatic_tip: ensure_contrast(family.aliphatic_tip, background, MIN_CONTRAST),
        }
    }
}

/// Colours of the schematic, all sRGB (gamma-encoded) like the rest of the
/// crate's colour API.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchematicPalette {
    /// What background the palette is designed for; decides how unit hue
    /// families are derived.
    pub theme: Theme,
    /// Background drawn behind the molecule on screen, or `None` to use the
    /// frame's own `clear_color`. Exports
    /// ([`super::SchematicRenderer::export_image`]) are always transparent.
    pub background: Option<[f32; 3]>,
    /// Backbone / chain colours when unit colouring is off.
    pub family: HueFamily,
    /// Polar groups and ring-heteroatom markers (always this colour, unit
    /// colouring or not).
    pub polar: [f32; 3],
    /// Suggested outline (ink) colour for this background.
    pub ink: [f32; 3],
}

impl Default for SchematicPalette {
    fn default() -> Self {
        Self::light()
    }
}

impl SchematicPalette {
    /// Off-white paper (#FAF7F2), the reference look.
    pub fn light() -> Self {
        Self {
            theme: Theme::Light,
            background: Some(hex(0xFAF7F2)),
            family: HueFamily::TEAL_SAGE,
            polar: hex(0xDB6A47),
            ink: hex(0x1F2226),
        }
    }

    /// Near-black (#14171C) for dark screens and slides.
    pub fn dark() -> Self {
        Self {
            theme: Theme::Dark,
            background: Some(hex(0x14171C)),
            family: HueFamily::TEAL_SAGE_DARK,
            polar: hex(0xE8836A),
            ink: hex(0xE9EDF0),
        }
    }

    pub fn for_theme(theme: Theme) -> Self {
        match theme {
            Theme::Light => Self::light(),
            Theme::Dark => Self::dark(),
        }
    }

    /// A dark palette from four colours: on-screen `background`, aromatic
    /// rings / backbone, side chains (the chain base; the tip is derived
    /// lighter, as in [`Self::dark`]) and functional groups (also the ring
    /// heteroatom markers). The ink is derived from the background. The
    /// given colours are used exactly as they are.
    pub fn dark_from(
        background: [f32; 3],
        backbone: [f32; 3],
        chain: [f32; 3],
        polar: [f32; 3],
    ) -> Self {
        Self {
            theme: Theme::Dark,
            background: Some(background),
            family: HueFamily {
                backbone,
                aliphatic: chain,
                aliphatic_tip: mix(chain, [1.0; 3], DARK_TIP_LIFT),
            },
            polar,
            ink: ensure_contrast(mix(background, [1.0; 3], 0.88), background, 7.0),
        }
    }

    /// One of the named presets.
    pub fn preset(preset: PalettePreset) -> Self {
        use PalettePreset::*;
        match preset {
            Light => Self::light(),
            Dark => Self::dark(),
            MutedBotanical => {
                Self::dark_from(hex(0x171D1B), hex(0x75B8BE), hex(0x91B986), hex(0xF0997B))
            }
            DeepOcean => {
                Self::dark_from(hex(0x101C2D), hex(0x7BBCE1), hex(0x4AC9BA), hex(0xF4B282))
            }
            Nordic => Self::dark_from(hex(0x242831), hex(0xA2B5E8), hex(0x9BCBB6), hex(0xEC969E)),
            HighContrast => {
                Self::dark_from(hex(0x111315), hex(0x54D7E6), hex(0xB6D768), hex(0xFA9670))
            }
            WarmGraphite => {
                Self::dark_from(hex(0x262324), hex(0xB8A0D2), hex(0x87BEA3), hex(0xF0BB78))
            }
            EditorialTeal => {
                Self::dark_from(hex(0x14292D), hex(0xE7E7CF), hex(0x78B8B7), hex(0xEA8B79))
            }
        }
    }

    /// The background colours are judged against: the palette's own, or the
    /// theme's default when it defers to the frame.
    pub fn contrast_background(&self) -> [f32; 3] {
        self.background.unwrap_or(match self.theme {
            Theme::Light => hex(0xFAF7F2),
            Theme::Dark => hex(0x14171C),
        })
    }

    /// The hue family for a unit of base colour `base` on this palette.
    pub fn unit_family(&self, base: [f32; 3]) -> HueFamily {
        HueFamily::from_base_for(base, self.theme, self.contrast_background())
    }
}

/// How much lighter (mixed towards white) a dark palette's chain tips are
/// than the chain base.
pub const DARK_TIP_LIFT: f32 = 0.45;

/// The named palettes: the two built-in themes and six dark designs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PalettePreset {
    /// Off-white paper, the reference look ([`SchematicPalette::light`]).
    #[default]
    Light,
    /// Near-black ([`SchematicPalette::dark`]).
    Dark,
    /// 01: #171D1B, teal rings, sage chains, coral groups.
    MutedBotanical,
    /// 02: #101C2D navy, sky-blue rings, aqua chains, apricot groups.
    DeepOcean,
    /// 03: #242831 slate, periwinkle rings, mint chains, rose groups.
    Nordic,
    /// 04: #111315, cyan rings, lime chains, orange groups.
    HighContrast,
    /// 05: #262324, lavender rings, jade chains, amber groups.
    WarmGraphite,
    /// 06: #14292D deep teal, cream rings, teal chains, salmon groups.
    EditorialTeal,
}

impl PalettePreset {
    pub const ALL: [PalettePreset; 8] = [
        PalettePreset::Light,
        PalettePreset::Dark,
        PalettePreset::MutedBotanical,
        PalettePreset::DeepOcean,
        PalettePreset::Nordic,
        PalettePreset::HighContrast,
        PalettePreset::WarmGraphite,
        PalettePreset::EditorialTeal,
    ];

    /// Display name.
    pub fn name(self) -> &'static str {
        match self {
            PalettePreset::Light => "Light",
            PalettePreset::Dark => "Dark",
            PalettePreset::MutedBotanical => "01 Muted Botanical",
            PalettePreset::DeepOcean => "02 Deep Ocean",
            PalettePreset::Nordic => "03 Nordic",
            PalettePreset::HighContrast => "04 High Contrast",
            PalettePreset::WarmGraphite => "05 Warm Graphite",
            PalettePreset::EditorialTeal => "06 Editorial Teal",
        }
    }

    /// File-name friendly name.
    pub fn slug(self) -> &'static str {
        match self {
            PalettePreset::Light => "light",
            PalettePreset::Dark => "dark",
            PalettePreset::MutedBotanical => "01_muted_botanical",
            PalettePreset::DeepOcean => "02_deep_ocean",
            PalettePreset::Nordic => "03_nordic",
            PalettePreset::HighContrast => "04_high_contrast",
            PalettePreset::WarmGraphite => "05_warm_graphite",
            PalettePreset::EditorialTeal => "06_editorial_teal",
        }
    }

    pub fn palette(self) -> SchematicPalette {
        SchematicPalette::preset(self)
    }
}

/// Families cycled through by [`UnitColoring::Components`]. The first is the
/// default teal/sage so a single molecule looks the same either way.
pub const UNIT_BASES: [[f32; 3]; 8] = [
    hex(0x3E8A86), // teal
    hex(0x4B6CB7), // indigo
    hex(0x9B5C8F), // plum
    hex(0xC0913A), // ochre
    hex(0x5E7F9A), // slate
    hex(0x7A9A3C), // olive
    hex(0xB0605A), // brick
    hex(0x6F62A8), // violet
];

/// How backbone and chain colours vary between units (polar groups always
/// stay coral).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum UnitColoring {
    /// Every unit uses [`SchematicPalette::family`].
    #[default]
    Off,
    /// Each covalently connected component gets its own hue family.
    Components,
    /// Each primitive takes its hue from the frame's per-atom colour
    /// overrides ([`crate::RenderFrameState::atom_colors`]), averaged over the
    /// atoms it stands for — the hook for host-defined units (residues,
    /// monomers, chains). Falls back to [`UnitColoring::Off`] when the frame
    /// carries no overrides.
    AtomColors,
}

/// Everything that decides how the schematic looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchematicStyle {
    pub palette: SchematicPalette,
    /// Geometry of the extracted skeleton (radii, gaps, atoms per capsule).
    pub skeleton: SkeletonParams,
    pub unit_coloring: UnitColoring,
    /// Width, in output pixels, of the background-coloured halo that
    /// separates a primitive from whatever lies behind it. `0` disables it.
    pub halo_px: f32,
    /// How strongly the soft lighting modulates the flat colour, `0` (flat)
    /// to `1`.
    pub shading: f32,
}

impl Default for SchematicStyle {
    fn default() -> Self {
        Self {
            palette: SchematicPalette::default(),
            skeleton: SkeletonParams::default(),
            unit_coloring: UnitColoring::Off,
            halo_px: 2.0,
            shading: 0.55,
        }
    }
}

impl SchematicStyle {
    /// The default style on the dark palette.
    pub fn dark() -> Self {
        Self {
            palette: SchematicPalette::dark(),
            ..Self::default()
        }
    }

    /// The default style on a named palette.
    pub fn with_preset(preset: PalettePreset) -> Self {
        Self {
            palette: SchematicPalette::preset(preset),
            ..Self::default()
        }
    }

    /// The default style on the palette for `theme`.
    pub fn for_theme(theme: Theme) -> Self {
        Self {
            palette: SchematicPalette::for_theme(theme),
            ..Self::default()
        }
    }

    /// sRGB colour of a primitive of `class` in hue `family`, at chain
    /// position `tip_fraction`.
    pub fn color_of(&self, class: PartClass, family: &HueFamily, tip_fraction: f32) -> [f32; 3] {
        match class {
            PartClass::Backbone => family.backbone,
            PartClass::Polar => self.palette.polar,
            PartClass::Aliphatic => mix(
                family.aliphatic,
                family.aliphatic_tip,
                tip_fraction.clamp(0.0, 1.0).powf(1.3),
            ),
        }
    }
}

pub fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// WCAG relative luminance of an sRGB colour.
pub fn relative_luminance(c: [f32; 3]) -> f32 {
    let l = srgb3_to_linear(c);
    0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]
}

/// WCAG contrast ratio between two sRGB colours (1 to 21).
pub fn contrast_ratio(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (la, lb) = (relative_luminance(a), relative_luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

/// `c`, moved towards black (on a light background) or white (on a dark
/// one) just far enough to keep `min` contrast against `background`.
pub fn ensure_contrast(c: [f32; 3], background: [f32; 3], min: f32) -> [f32; 3] {
    let target = if relative_luminance(background) > 0.18 {
        [0.0; 3]
    } else {
        [1.0; 3]
    };
    let mut out = c;
    for step in 1..=40 {
        if contrast_ratio(out, background) >= min {
            break;
        }
        out = mix(c, target, step as f32 / 40.0);
    }
    out
}

/// sRGB transfer function, encoded → linear.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb3_to_linear(c: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear(c[0]),
        srgb_to_linear(c[1]),
        srgb_to_linear(c[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_and_transfer() {
        assert_eq!(hex(0xFF0080), [1.0, 0.0, 128.0 / 255.0]);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
        assert!((srgb_to_linear(0.5) - 0.214).abs() < 1e-3);
    }

    #[test]
    fn chain_tips_are_lighter() {
        for style in [SchematicStyle::default(), SchematicStyle::dark()] {
            let f = &style.palette.family;
            let base = style.color_of(PartClass::Aliphatic, f, 0.0);
            let tip = style.color_of(PartClass::Aliphatic, f, 1.0);
            assert!(relative_luminance(tip) > relative_luminance(base));
            assert_eq!(
                style.color_of(PartClass::Polar, f, 1.0),
                style.palette.polar
            );
        }
    }

    /// The user's six dark designs keep their colours exactly.
    #[test]
    fn named_presets_use_the_given_colours() {
        let p = SchematicPalette::preset(PalettePreset::EditorialTeal);
        assert_eq!(p.background, Some(hex(0x14292D)));
        assert_eq!(p.family.backbone, hex(0xE7E7CF));
        assert_eq!(p.family.aliphatic, hex(0x78B8B7));
        assert_eq!(p.polar, hex(0xEA8B79));
        assert_eq!(p.theme, Theme::Dark);
        let names: std::collections::HashSet<_> =
            PalettePreset::ALL.iter().map(|p| p.slug()).collect();
        assert_eq!(names.len(), PalettePreset::ALL.len());
    }

    #[test]
    fn contrast_ratio_matches_wcag() {
        assert!((contrast_ratio([0.0; 3], [1.0; 3]) - 21.0).abs() < 1e-3);
        assert!((contrast_ratio(hex(0x777777), [1.0; 3]) - 4.48).abs() < 0.02);
    }

    /// Every class colour of both presets (backbone, chain from attachment to
    /// tip, polar and ring markers), and of every unit family derived on
    /// them, keeps 3:1 against the preset's background.
    #[test]
    fn every_class_and_unit_colour_keeps_3_to_1_on_its_background() {
        for preset in PalettePreset::ALL {
            let theme = preset;
            let style = SchematicStyle::with_preset(preset);
            let bg = style.palette.background.expect("presets have a background");
            let mut families = vec![style.palette.family];
            families.extend(UNIT_BASES.iter().map(|b| style.palette.unit_family(*b)));
            // Host-supplied unit colours (atom colour overrides) too.
            families.extend(
                [hex(0xFFFFFF), hex(0x000000), hex(0xFFFF00), hex(0x0000FF)]
                    .iter()
                    .map(|b| style.palette.unit_family(*b)),
            );
            for family in &families {
                for class in [PartClass::Backbone, PartClass::Polar, PartClass::Aliphatic] {
                    for tip in [0.0, 0.5, 1.0] {
                        let c = style.color_of(class, family, tip);
                        let ratio = contrast_ratio(c, bg);
                        assert!(
                            ratio >= MIN_CONTRAST - 0.01,
                            "{theme:?} {class:?} tip {tip}: {c:?} is {ratio:.2}:1"
                        );
                    }
                }
            }
            assert!(contrast_ratio(style.palette.ink, bg) >= 7.0);
        }
    }
}
