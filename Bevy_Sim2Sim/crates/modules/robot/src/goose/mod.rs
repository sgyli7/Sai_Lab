//! Goose V0.3R3 280 robot contract, V3 100 Hz ABI, N-skill runtime protocol, and frozen handoff loader.

pub mod contract;
pub mod definition;
pub mod outer_protocol;
pub mod v3_policy;

pub use contract::{
    ActionMap, GooseCommand, GooseJointContract, GooseMode, V3_ABI_VERSION, V3_BEAK_AXIS,
    V3_BEAK_CMD_INDEX, V3_BEAK_MAX_RAD, V3_BEAK_MIN_RAD, V3_COMMAND_DIM, V3_COMMAND_NAMES,
    V3_COMMAND_START, V3_DEFAULT_ACTION_GAIN, V3_DEFAULT_JOINTS, V3_DEFAULT_KNEE_BEND,
    V3_EXTERO_VALID_DIM, V3_EXTERO_VALID_INDEX, V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HEIGHT_SCAN_DIM, V3_HEIGHT_SCAN_MAX_M, V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY, V3_HEIGHT_SCAN_START, V3_HEIGHT_SCAN_STEP_M, V3_HEIGHT_SCAN_X_MAX,
    V3_HEIGHT_SCAN_X_MIN, V3_HEIGHT_SCAN_Y_MAX, V3_HEIGHT_SCAN_Y_MIN, V3_HISTORY_LEN,
    V3_IMPLICIT_KD, V3_JOINT_ORDER, V3_MODES, V3_NOMINAL_TARGET_COM_HEIGHT_M, V3_NON_CYCLIC_CLOCK,
    V3_NUM_JOINTS, V3_OBS_DIM, V3_PHYSICS_DT, V3_PHYSICS_HZ, V3_POLICY_DT, V3_POLICY_HZ,
    V3_PREV_ACTION_START, V3_PROPRIO_DIM, V3_PROPRIO_FRAME_DIM, V3_STAND_ROOT_ABOVE_FLOOR_M,
    V3_SUBSTEPS, V3_TERRAIN_FLOOR_GROUP, V3_TERRAIN_OVERHANG_GROUP, V3_UNIFIED_SCALE,
    V3UnifiedTargets, assemble_v3_observation, build_v3_proprio_frame,
    proj_gravity_from_source_quat_wxyz, v3_height_scan_points_local, v3_height_scan_points_world,
    v3_stand_pose, yaw_from_source_quat_wxyz,
};
pub use definition::{
    GooseBodySpec, GooseBundle, GooseJointSpec, GooseVariant, default_handoff_bundle_root,
};
pub use outer_protocol::{
    ActionGoalFeedback, ActionGoalKind, ActionGoalRequest, ActionGoalStatus, CANONICAL_V3_SKILLS,
    CommandLeaseWatchdog, DEFAULT_CMD_LEASE_TIMEOUT_S, DerateLevel, HOLD_REASON_CMD_LEASE_EXPIRED,
    PickupCargoKind, PickupCommandOutput, PickupGoal, PickupGoalAdapter, PickupOperation,
    PickupPhase, PickupStateInput, SKILL_JUMP, SKILL_LOCOMOTION, SKILL_NEUTRAL_HOLD, SKILL_PICKUP,
    SKILL_STANDUP, SYSTEM15_SCHEMA_VERSION, SYSTEM15_TERRAIN_SUMMARY_KEYS, SYSTEM15_TOP_LEVEL_KEYS,
    System15State, System15TerrainSummary, TAB_LOCAL_OFFSETS, V3_PICKUP_DEFAULT_STANDOFF_RADIUS_M,
    V3_PICKUP_NOMINAL_COM_H, V3_PICKUP_SQUAT_COM_H, V3System15Sensors, distill_terrain_summary,
    monotonic_wall_ts_ms,
};
pub use v3_policy::{
    ClosureV3Actor, ConstantV3Actor, DEFAULT_V3_BLEND_TICKS, DEFAULT_V3_MAX_BLEND_DELTA_RAD,
    GooseDualPolicyController, GooseOrtV3Actor, GooseSensorInput, GooseV3Actor,
    GooseV3ArtifactSpec, GooseV3PolicyRegistry, SkillRegistry, V3ControlMode, V3PolicySlot,
    V3SafetyConfig, V3Telemetry, find_default_v3_artifacts_root, find_v3_policy_json,
    inspect_artifact_spec, verify_v3_policy_receipt,
};
