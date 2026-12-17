//! What each drawing medium puts down for each element.
//!
//! All colours are sRGB (gamma-encoded) straight RGB in `0.0..=1.0`, like the
//! rest of the crate; the sketch shaders mix them as pigments in that space,
//! which is close to how translucent media layer on paper.

use super::SketchStyle;

/// The media colours for one element in one style.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Paint {
    /// Colour of the marks (graphite, pencil lead, ink, marker ink).
    pub pigment: [f32; 3],
    /// How dark the material itself is drawn, `0.0` = left white in full
    /// light. Used by the monochrome styles to tell elements apart.
    pub value: f32,
    /// Flat wash under the marks (crosshatch ink only).
    pub wash: [f32; 3],
    pub wash_strength: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    H,
    C,
    N,
    O,
    S,
    P,
    Halogen,
    Other,
}

fn classify(element: &str) -> Class {
    match element.trim().as_bytes() {
        [b'H' | b'h'] => Class::H,
        [b'C' | b'c'] => Class::C,
        [b'N' | b'n'] => Class::N,
        [b'O' | b'o'] => Class::O,
        [b'S' | b's'] => Class::S,
        [b'P' | b'p'] => Class::P,
        [b'F' | b'f'] | [b'I' | b'i'] => Class::Halogen,
        [b'C' | b'c', b'L' | b'l'] | [b'B' | b'b', b'R' | b'r'] => Class::Halogen,
        _ => Class::Other,
    }
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn scale(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

const WHITE: [f32; 3] = [1.0, 1.0, 1.0];

/// Tonal value of an element in the monochrome media.
fn mono_value(class: Class) -> f32 {
    match class {
        Class::H => 0.0,
        Class::C => 0.44,
        Class::N => 0.27,
        Class::O => 0.2,
        Class::S => 0.3,
        Class::P => 0.28,
        Class::Halogen => 0.22,
        Class::Other => 0.3,
    }
}

/// The paint for `element` in `style`.
///
/// `unit` is the caller's per-atom colour (from
/// [`crate::RenderFrameState::atom_colors`]) when unit colouring is on:
/// carbons take it, hydrogens a light tint of it, heteroatoms keep their
/// element colour so the chemistry stays readable. The monochrome styles turn
/// it into a darker or lighter carbon tone instead.
pub(crate) fn paint(style: SketchStyle, element: &str, unit: Option<[f32; 3]>) -> Paint {
    let class = classify(element);
    let mut value = mono_value(class);
    if let (Some(u), Class::C) = (unit, class) {
        value = 0.12 + 0.42 * (1.0 - luminance(u));
    }
    match style {
        SketchStyle::GraphitePencil => Paint {
            pigment: [0.24, 0.24, 0.27],
            value,
            wash: WHITE,
            wash_strength: 0.0,
        },
        SketchStyle::TechnicalPen => Paint {
            pigment: [0.04, 0.04, 0.05],
            value: value * 0.9,
            wash: WHITE,
            wash_strength: 0.0,
        },
        SketchStyle::ColoredPencil => {
            let pigment = match class {
                Class::H => [0.95, 0.90, 0.76],
                Class::C => [0.40, 0.53, 0.68],
                Class::N => [0.22, 0.30, 0.72],
                Class::O => [0.94, 0.46, 0.37],
                Class::S => [0.93, 0.78, 0.28],
                Class::P => [0.95, 0.60, 0.25],
                Class::Halogen => [0.50, 0.78, 0.42],
                Class::Other => [0.62, 0.60, 0.70],
            };
            Paint {
                pigment: unit_tint(pigment, class, unit, 0.3),
                value,
                wash: WHITE,
                wash_strength: 0.0,
            }
        }
        SketchStyle::AlcoholMarker => {
            let pigment = match class {
                Class::H => [0.91, 0.89, 0.83],
                Class::C => [0.36, 0.62, 0.69],
                Class::N => [0.24, 0.30, 0.72],
                Class::O => [0.94, 0.43, 0.31],
                Class::S => [0.95, 0.80, 0.30],
                Class::P => [0.96, 0.62, 0.30],
                Class::Halogen => [0.55, 0.80, 0.45],
                Class::Other => [0.65, 0.62, 0.72],
            };
            Paint {
                pigment: unit_tint(pigment, class, unit, 0.22),
                value,
                wash: WHITE,
                wash_strength: 0.0,
            }
        }
        SketchStyle::CrosshatchInk => {
            let (ink, wash, wash_strength, value) = match class {
                Class::H => ([0.30, 0.33, 0.46], WHITE, 0.0, 0.0),
                Class::C => ([0.14, 0.18, 0.40], [0.80, 0.83, 0.93], 0.3, 0.36),
                Class::N => ([0.12, 0.18, 0.58], [0.55, 0.62, 0.93], 0.5, 0.3),
                Class::O => ([0.72, 0.24, 0.18], [0.97, 0.62, 0.50], 0.55, 0.24),
                Class::S => ([0.55, 0.42, 0.08], [0.96, 0.85, 0.45], 0.5, 0.25),
                Class::P => ([0.62, 0.32, 0.06], [0.98, 0.72, 0.42], 0.5, 0.25),
                Class::Halogen => ([0.18, 0.45, 0.16], [0.62, 0.86, 0.55], 0.45, 0.22),
                Class::Other => ([0.28, 0.28, 0.36], [0.78, 0.76, 0.86], 0.35, 0.3),
            };
            match (unit, class) {
                (Some(u), Class::C) => Paint {
                    pigment: scale(u, 0.55),
                    value: 0.32,
                    wash: mix(WHITE, u, 0.55),
                    wash_strength: 0.35,
                },
                (Some(u), Class::H) => Paint {
                    pigment: mix([0.30, 0.33, 0.46], scale(u, 0.6), 0.4),
                    value,
                    wash,
                    wash_strength,
                },
                _ => Paint {
                    pigment: ink,
                    value,
                    wash,
                    wash_strength,
                },
            }
        }
    }
}

fn unit_tint(pigment: [f32; 3], class: Class, unit: Option<[f32; 3]>, h_tint: f32) -> [f32; 3] {
    match (unit, class) {
        (Some(u), Class::C) => u,
        (Some(u), Class::H) => mix(pigment, u, h_tint),
        _ => pigment,
    }
}

/// Outline ink colour of a style.
pub(crate) fn outline_color(style: SketchStyle) -> [f32; 3] {
    match style {
        SketchStyle::GraphitePencil => [0.15, 0.15, 0.17],
        SketchStyle::ColoredPencil => [0.20, 0.20, 0.27],
        SketchStyle::TechnicalPen => [0.02, 0.02, 0.03],
        SketchStyle::CrosshatchInk => [0.07, 0.09, 0.20],
        SketchStyle::AlcoholMarker => [0.12, 0.12, 0.15],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_colour_replaces_carbon_only() {
        let unit = Some([0.9, 0.1, 0.1]);
        let c = paint(SketchStyle::AlcoholMarker, "C", unit);
        assert_eq!(c.pigment, [0.9, 0.1, 0.1]);
        let o = paint(SketchStyle::AlcoholMarker, "O", unit);
        assert_eq!(
            o.pigment,
            paint(SketchStyle::AlcoholMarker, "O", None).pigment
        );
        let h = paint(SketchStyle::AlcoholMarker, "H", unit);
        assert_ne!(
            h.pigment,
            paint(SketchStyle::AlcoholMarker, "H", None).pigment
        );
    }

    #[test]
    fn monochrome_styles_tell_elements_apart_by_value() {
        for style in [SketchStyle::GraphitePencil, SketchStyle::TechnicalPen] {
            let h = paint(style, "H", None).value;
            let c = paint(style, "C", None).value;
            assert!(h < c, "{style:?}: hydrogen should be lighter than carbon");
        }
    }

    #[test]
    fn element_matching_ignores_case() {
        let a = paint(SketchStyle::ColoredPencil, "Cl", None);
        let b = paint(SketchStyle::ColoredPencil, "CL", None);
        assert_eq!(a, b);
    }
}
