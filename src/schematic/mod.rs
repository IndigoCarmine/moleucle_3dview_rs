//! An abstract, coarse-grained "editorial infographic" renderer.
//!
//! [`SchematicRenderer`] does not draw atoms at all. It extracts the
//! molecule's structural skeleton ([`Skeleton`]) — conjugated backbone, polar
//! functional groups, aliphatic chains — and draws it as soft, flat-shaded
//! rounded capsules and blobs on an off-white background, in the style of a
//! journal-cover illustration:
//!
//! - backbone (rings, conjugated linkers): thick dark-teal capsules, rings as
//!   polygons of short strokes;
//! - polar groups (amide, ester, ether, hydroxyl, amine, nitro, halogens…):
//!   coral blobs, paired groups fusing into a heart shape;
//! - alkyl chains: sage capsules of 2–3 heavy atoms each, lighter towards the
//!   chain tips;
//! - thin background-coloured gaps between neighbouring pieces.
//!
//! It is a separate renderer with its own pipelines and targets, sharing only
//! the input side with the other renderers: it implements
//! [`crate::MoleculeRenderer`] and reads the same [`crate::RenderFrameState`].

mod renderer;
pub mod skeleton;
pub mod style;

pub use renderer::{
    CapsuleInstance, SchematicRenderer, CAPSULE_SHADER, COMPOSITE_SHADER, DEFAULT_SUPERSAMPLE,
};
pub use skeleton::{PartClass, Primitive, Shape, Skeleton, SkeletonParams};
pub use style::{HueFamily, SchematicPalette, SchematicStyle, UnitColoring};
