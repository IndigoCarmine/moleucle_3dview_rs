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

/// One hue family: how backbone and chains of a unit are coloured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueFamily {
    /// Rings and conjugated chains (dark).
    pub backbone: [f32; 3],
    /// Aliphatic capsules next to the attachment.
    pub aliphatic: [f32; 3],
    /// Aliphatic capsules at a free chain end.
    pub aliphatic_tip: [f32; 3],
}

impl HueFamily {
    /// The reference look: dark teal backbone, sage chains.
    pub const TEAL_SAGE: HueFamily = HueFamily {
        backbone: hex(0x1F4E4F),
        aliphatic: hex(0x86AD82),
        aliphatic_tip: hex(0xB4D0AD),
    };

    /// A family derived from one mid-tone colour: darkened for the backbone,
    /// lightened for chains.
    pub fn from_base(base: [f32; 3]) -> Self {
        Self {
            backbone: mix(base, [0.0; 3], 0.45),
            aliphatic: mix(base, [1.0; 3], 0.30),
            aliphatic_tip: mix(base, [1.0; 3], 0.55),
        }
    }
}

/// Colours of the schematic, all sRGB (gamma-encoded) like the rest of the
/// crate's colour API.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchematicPalette {
    /// Background drawn behind the molecule when the frame asks for an opaque
    /// background, or `None` to use the frame's own `clear_color`. A frame
    /// with a transparent clear colour (image export with alpha) always stays
    /// transparent.
    pub background: Option<[f32; 3]>,
    /// Backbone / chain colours when unit colouring is off.
    pub family: HueFamily,
    /// Polar groups (always this colour, unit colouring or not).
    pub polar: [f32; 3],
}

impl Default for SchematicPalette {
    fn default() -> Self {
        Self {
            background: Some(hex(0xFAF7F2)),
            family: HueFamily::TEAL_SAGE,
            polar: hex(0xE0704F),
        }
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
        let style = SchematicStyle::default();
        let f = &style.palette.family;
        let base = style.color_of(PartClass::Aliphatic, f, 0.0);
        let tip = style.color_of(PartClass::Aliphatic, f, 1.0);
        assert!(tip.iter().sum::<f32>() > base.iter().sum::<f32>());
        assert_eq!(
            style.color_of(PartClass::Polar, f, 1.0),
            style.palette.polar
        );
    }
}
