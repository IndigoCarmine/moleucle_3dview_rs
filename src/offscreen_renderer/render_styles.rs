//! CPU instance builders for the molecule's own geometry.
//!
//! Every style is drawn by GPU instancing: `Circles`, `BallOnly` and
//! `BallStick` as one sphere impostor per atom ([`circles`]), `BallStick`
//! additionally as one cylinder impostor per bond line ([`sticks`]), and
//! `Wireframe` from its own line instances. Nothing here builds triangles.

pub(super) mod circles;
pub(super) mod sticks;
