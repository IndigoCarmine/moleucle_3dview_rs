//! Ready-made [`crate::AdditionalRender`] implementations.
//!
//! Each overlay is registered once and driven by its state in the shared
//! render-state map (`viewport.set_state_by_type(...)`). An overlay whose
//! state was never set draws nothing, except [`AxesRender`].

pub mod atom_group;
pub mod atom_pair;
pub mod axes;
pub mod debug_ray;
pub mod point_cloud;
pub mod selected_atom;
pub mod simulation_cell;
pub mod sphere_set;

pub use atom_group::{AtomGroup, AtomGroupRender, AtomGroupState};
pub use atom_pair::{AtomPairRender, AtomPairState};
pub use axes::{AxesRender, AxesState};
pub use debug_ray::{DebugRender, DebugRenderState};
pub use point_cloud::{PointCloudLayer, PointCloudRender, PointCloudState};
pub use selected_atom::{SelectedAtomRender, SelectedAtomRenderState};
pub use simulation_cell::{SimulationCellRender, SimulationCellState};
pub use sphere_set::{OverlaySphere, SphereSet, SphereSetRender, SphereSetState};
