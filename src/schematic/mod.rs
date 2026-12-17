//! An abstract, coarse-grained "editorial infographic" renderer.
//!
//! [`SchematicRenderer`] does not draw atoms at all. It extracts the
//! molecule's structural skeleton ([`Skeleton`]) — conjugated backbone, polar
//! functional groups, aliphatic chains — and draws it as soft, flat-shaded
//! rounded capsules and blobs on an off-white background, in the style of a
//! journal-cover illustration:
//!
//! - backbone (rings, conjugated linkers): dark-teal strokes; rings as bent
//!   two-bond strokes, one closed loop or a filled plate ([`RingMode`]);
//! - polar groups (amide, ester, ether, hydroxyl, amine, nitro, halogens…):
//!   coral blobs, paired groups fusing into a heart shape;
//! - alkyl chains: sage capsules of 2–3 heavy atoms each, lighter towards the
//!   chain tips;
//! - thin background-coloured gaps between neighbouring pieces.
//!
//! Every stroke has one radius ([`SkeletonParams::stroke_radius`]) and one
//! gap ([`SkeletonParams::gap`]); blobs are fixed multiples of the radius.
//!
//! It is a separate renderer with its own pipelines and targets, sharing only
//! the input side with the other renderers: it implements
//! [`crate::MoleculeRenderer`] and reads the same [`crate::RenderFrameState`].

mod renderer;
pub mod skeleton;
pub mod style;

pub use renderer::{
    CapsuleInstance, SchematicRenderer, SlabInstance, CAPSULE_SHADER, COMPOSITE_SHADER,
    DEFAULT_SUPERSAMPLE,
};
pub use skeleton::{PartClass, Primitive, RingMode, Shape, Skeleton, SkeletonParams};
pub use style::{HueFamily, PalettePreset, SchematicPalette, SchematicStyle, Theme, UnitColoring};
