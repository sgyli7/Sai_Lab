//! Goose V0.3R3 280 Rapier 100 Hz physics assembly, dual-policy runtime, test terrain, and height-scan raycaster.

pub mod assembly;
pub mod runtime;

pub use assembly::{
    GooseJointHandleMapping, GooseRapierWorld, GooseSoleGeometry, GooseWorldConfig,
    SimulationError, TerrainHitSummary,
};
pub use runtime::{GooseV3Runtime, GooseV3StepResult};
