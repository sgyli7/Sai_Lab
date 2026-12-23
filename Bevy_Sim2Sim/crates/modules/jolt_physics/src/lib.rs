//! Safe Rust wrapper over the Sai_Labs multi-world C++ Jolt 5.6.0 bridge (`sai_jolt.dll`).

pub mod error;
pub mod ffi;
pub mod goose;
pub mod nested;
pub mod world;

pub use error::JoltError;
pub use goose::{
    GooseBodyFrame, GooseCargoKind, GooseJoltArticulation, GooseJoltConfig, GooseJoltRuntime,
    GooseJoltStepResult, GooseSpawnSpec, spawn_cargo_box, src_to_eng_inertia_3x3, src_to_eng_pos,
    src_to_eng_vec3,
};
pub use nested::{
    MacroProxyLink, NestedCoordinatorConfig, NestedPhysicsCoordinator, NestedStepReport,
    PhysicsTopology, PromotedCargoRecord,
};
pub use world::{
    JoltBodyDesc, JoltBodyId, JoltBodyPose, JoltConstraintId, JoltHeightFieldConfig, JoltHingeDesc,
    JoltMassOverride, JoltMotionType, JoltObjectLayer, JoltProxyImpulse, JoltRayHit, JoltShape,
    JoltSoilGridConfig, JoltSubShape, JoltWorld, JoltWorldConfig, check_jolt_abi,
};
