//! V3 100 Hz N-skill cerebellar controller, RUA/ROS 2 Action shell, System 1.5 telemetry,
//! command lease watchdog, and ONNX loader for Goose V0.3R3 280 (`V3_ABI_SPEC.md` §1–§6).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{TensorElementType, TensorRef, ValueType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::contract::RobotError;
use crate::goose::contract::{
    GooseCommand, GooseMode, V3_ABI_VERSION, V3_BEAK_AXIS, V3_BEAK_CMD_INDEX, V3_BEAK_MAX_RAD,
    V3_BEAK_MIN_RAD, V3_DEFAULT_JOINTS, V3_HEIGHT_SCAN_DIM, V3_HISTORY_LEN,
    V3_NOMINAL_TARGET_COM_HEIGHT_M, V3_NON_CYCLIC_CLOCK, V3_NUM_JOINTS, V3_OBS_DIM, V3_POLICY_DT,
    V3_PROPRIO_FRAME_DIM, V3_SUBSTEPS, V3UnifiedTargets, assemble_v3_observation,
    build_v3_proprio_frame,
};
use crate::goose::outer_protocol::{
    ActionGoalFeedback, ActionGoalKind, ActionGoalRequest, ActionGoalStatus, CANONICAL_V3_SKILLS,
    CommandLeaseWatchdog, DEFAULT_CMD_LEASE_TIMEOUT_S, DerateLevel, HOLD_REASON_CMD_LEASE_EXPIRED,
    PickupCommandOutput, PickupGoal, PickupGoalAdapter, PickupOperation, PickupPhase,
    PickupStateInput, SKILL_JUMP, SKILL_LOCOMOTION, SKILL_NEUTRAL_HOLD, SKILL_PICKUP,
    SKILL_STANDUP, SYSTEM15_SCHEMA_VERSION, System15State, System15TerrainSummary,
    V3System15Sensors, distill_terrain_summary, monotonic_wall_ts_ms,
};

/// Default cross-policy boundary smoothing duration (50 Hz control ticks).
pub const DEFAULT_V3_BLEND_TICKS: usize = 4;

/// Default maximum target jump per tick during cross-policy boundary blending (rad).
pub const DEFAULT_V3_MAX_BLEND_DELTA_RAD: f32 = 0.15;

/// Safety, fall-detection, crouch-height, lease watchdog, and RUA waypoint parameters for Goose V3 runtime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct V3SafetyConfig {
    /// Allowed ROM tolerance during upright stand/locomotion/pickup monitoring (rad).
    pub post_stand_all18_rom_tol: f32,
    /// Allowed passive ROM tolerance during StandUp/kip-up maneuvers (rad).
    pub kipup_passive_rom_tol: f32,
    /// Head/beak contact force warning threshold (N).
    pub head_beak_sustained_force_n: f32,
    /// Consecutive contact substeps triggering a head/beak warning.
    pub head_beak_sustained_substeps: usize,
    /// Positive mechanical power ceiling (W).
    pub max_positive_mech_power_w: f32,
    /// Thermal warning ratio threshold.
    pub thermal_warn_threshold: f32,
    /// Thermal critical limit ratio threshold.
    pub thermal_limit_threshold: f32,
    /// Maximum allowed per-tick command target slew in Stand/Locomotion (rad/tick).
    pub max_target_delta_rad: f32,
    /// Minimum allowed signed distance before flagging self-penetration (m).
    pub self_penetration_tol_m: f32,
    /// Minimum torso `up_z` below which a fall timer increments.
    pub auto_standup_up_z_threshold: f32,
    /// Consecutive fallen 50 Hz ticks required to latch auto-StandUp.
    pub auto_standup_trigger_ticks: usize,
    /// Torso `up_z` required to count upright settling during StandUp.
    pub standup_recovery_up_z: f32,
    /// Consecutive upright 50 Hz ticks required to clear latched StandUp.
    pub standup_settle_ticks: usize,
    /// Nominal upright CoM height command above local support surface (m).
    pub nominal_com_height_m: f32,
    /// Minimum allowed target CoM height command (m).
    pub min_com_height_m: f32,
    /// Maximum allowed target CoM height command (m).
    pub max_com_height_m: f32,
    /// Closed-loop proportional gains `(vx, vy, vyaw)` converting RUA local waypoint errors into velocities.
    pub rua_waypoint_gains: [f32; 3],
    /// Maximum saturated body velocities `(vx, vy, vyaw)` emitted in RUA waypoint mode.
    pub rua_max_vel: [f32; 3],
    /// Linear arrival tolerance (m) under which RUA waypoint commands select `Stand`.
    pub rua_arrival_tol_m: f32,
    /// Heading yaw tolerance (rad) under which RUA waypoint commands select `Stand`.
    pub rua_yaw_tol_rad: f32,
    /// Upper-layer command lease deadman timeout in seconds (`0.5` s default).
    pub cmd_lease_timeout_s: f64,
}

impl Default for V3SafetyConfig {
    fn default() -> Self {
        Self {
            post_stand_all18_rom_tol: 0.001,
            kipup_passive_rom_tol: 0.025,
            head_beak_sustained_force_n: 5.0,
            head_beak_sustained_substeps: 5,
            max_positive_mech_power_w: 750.0,
            thermal_warn_threshold: 0.75,
            thermal_limit_threshold: 0.85,
            max_target_delta_rad: 0.15,
            self_penetration_tol_m: -1.0e-6,
            auto_standup_up_z_threshold: 0.55,
            auto_standup_trigger_ticks: 10,
            standup_recovery_up_z: 0.94,
            standup_settle_ticks: 25,
            nominal_com_height_m: V3_NOMINAL_TARGET_COM_HEIGHT_M,
            min_com_height_m: 0.12,
            max_com_height_m: 0.36,
            rua_waypoint_gains: [1.0, 1.0, 1.2],
            rua_max_vel: [0.60, 0.35, 1.00],
            rua_arrival_tol_m: 0.04,
            rua_yaw_tol_rad: 0.05,
            cmd_lease_timeout_s: DEFAULT_CMD_LEASE_TIMEOUT_S,
        }
    }
}

/// Canonical policy slot selected by the cerebellum N-skill router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum V3PolicySlot {
    /// Autonomous stand-up recovery actor (`standup_v3.onnx`, highest preemption priority).
    Standup,
    /// Upright stand + rough-terrain locomotion actor (`locomotion_v3.onnx`).
    Locomotion,
    /// 3-cargo pickup & placement actor (`pickup_v3.onnx`).
    Pickup,
    /// Reserved dynamic jump actor slot (`jump_v3.onnx`).
    Jump,
    /// Safe neutral-pose hold fallback when the requested ONNX model is absent.
    NeutralHold,
}

impl V3PolicySlot {
    /// Human-readable canonical slot identifier matching Python `SkillRegistry`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standup => SKILL_STANDUP,
            Self::Locomotion => SKILL_LOCOMOTION,
            Self::Pickup => SKILL_PICKUP,
            Self::Jump => SKILL_JUMP,
            Self::NeutralHold => SKILL_NEUTRAL_HOLD,
        }
    }

    /// Maps a canonical skill name string into a [`V3PolicySlot`].
    #[must_use]
    pub fn from_skill_name(name: &str) -> Option<Self> {
        match name {
            SKILL_STANDUP => Some(Self::Standup),
            SKILL_LOCOMOTION => Some(Self::Locomotion),
            SKILL_PICKUP => Some(Self::Pickup),
            SKILL_JUMP => Some(Self::Jump),
            SKILL_NEUTRAL_HOLD => Some(Self::NeutralHold),
            _ => None,
        }
    }
}

/// High-level control mode generating the 14-D command vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum V3ControlMode {
    /// Direct 3C keyboard / joystick body-velocity command (`step_velocity`).
    Velocity3C,
    /// RUA upper-layer closed-loop local waypoint/yaw command (`step_rua_waypoint`).
    RuaWaypoint,
    /// High-level cargo manipulation wrapper (`step_pickup_goal` / `PickupGoalAdapter`).
    PickupGoal,
    /// Emergency / lease-expired safe hold mode (`cancel_and_hold`).
    SafeHold,
}

impl V3ControlMode {
    /// Human-readable upper-layer control identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Velocity3C => "3c_velocity",
            Self::RuaWaypoint => "rua_waypoint",
            Self::PickupGoal => "pickup_goal",
            Self::SafeHold => "safe_hold",
        }
    }
}

/// Per-tick telemetry emitted by [`GooseDualPolicyController`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct V3Telemetry {
    /// Monotonic 50 Hz policy tick counter (`1`-indexed after first step).
    pub tick: u64,
    /// Monotonic sequence stamp aligned with `export_system15_state().tick_seq`.
    pub tick_seq: u64,
    /// Simulated time in seconds (`tick * V3_POLICY_DT` or physics clock override).
    pub sim_time_s: f64,
    /// Monotonic host wall timestamp in UNIX epoch milliseconds.
    pub wall_ts_ms: u64,
    /// Active 3-mode ABI selector (`Stand`, `Locomotion`, or `Standup`).
    pub policy_mode: GooseMode,
    /// Actual canonical actor slot executed (or `NeutralHold` fallback).
    pub active_policy: V3PolicySlot,
    /// Active canonical or custom skill name (`"standup"`, `"locomotion"`, `"pickup"`, `"jump"`, `"neutral_hold"`, or custom).
    pub active_skill: String,
    /// Upper-layer control source (`3c_velocity`, `rua_waypoint`, `pickup_goal`, or `safe_hold`).
    pub control_mode: V3ControlMode,
    /// Current dynamic envelope derate level (`NORMAL`, `CAUTIOUS`, `CRAWL`, `HOLD`).
    pub derate_level: DerateLevel,
    /// Current ROS 2 Action-compatible goal lifecycle state.
    pub goal_status: ActionGoalStatus,
    /// Active safe-hold or safety-abort reason string when applicable.
    pub hold_reason: Option<String>,
    /// Remaining upper-layer command lease time in seconds (`>= 0.0`).
    pub lease_remaining_s: f64,
    /// Whether autonomous fall-recovery latch is currently active.
    pub auto_standup_active: bool,
    /// Forward velocity command `vx` (m/s).
    pub cmd_vx: f32,
    /// Lateral velocity command `vy` (m/s).
    pub cmd_vy: f32,
    /// Yaw rate command `vyaw` (rad/s).
    pub cmd_vyaw: f32,
    /// Commanded CoM height above local support ground (m).
    pub target_com_height: f32,
    /// Active exteroception mask (`1.0` perceptive, `0.0` blind).
    pub extero_valid: f32,
    /// Current torso `up_z` projection (`1.0` upright, `0.0` on side).
    pub up_z: f32,
    /// Final commanded `beak_input_rotor` target (rad).
    pub beak_target_rad: f32,
    /// True when `beak_cmd == 0.0` resulted in exact `0.0` rad beak target.
    pub beak_quiet: bool,
    /// Peak per-joint target delta relative to the previous tick (rad), computed after beak zeroing.
    pub max_target_step_rad: f32,
    /// Peak measured `sensors.qpos` excess outside hardware `[hard_lo, hard_hi]` stops (rad).
    pub max_rom_excess_rad: f32,
    /// True when smoothness bounds were satisfied.
    pub smoothness_ok: bool,
    /// True when measured `sensors.qpos` lies within hardware ROM tolerances (`post_stand` or `kipup`).
    pub rom_ok: bool,
    /// True when head/beak sustained contact force guard is satisfied.
    pub head_beak_ok: bool,
    /// Combined safety check flag (`beak_quiet && smoothness_ok && rom_ok && self_pen_ok && power_ok && thermal_ok && head_beak_ok`).
    pub all_safe: bool,
    /// Remaining boundary smoothing ticks on current transition.
    pub blend_remaining: usize,
    /// Whether `standup` slot currently holds a loaded policy.
    pub standup_loaded: bool,
    /// Whether `locomotion` slot currently holds a loaded policy.
    pub locomotion_loaded: bool,
    /// Whether `pickup` slot currently holds a loaded policy.
    pub pickup_loaded: bool,
    /// Whether reserved `jump` slot currently holds a loaded policy.
    pub jump_loaded: bool,
    /// Optional pickup manipulation phase when `PickupGoalAdapter` is active.
    pub pickup_phase: Option<PickupPhase>,
}

/// Discovered V3 ONNX artifact specification and optional receipt metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GooseV3ArtifactSpec {
    /// Target policy role (`"standup"`, `"locomotion"`, `"pickup"`, `"jump"`, or custom).
    pub slot: String,
    /// Resolved path to the `.onnx` actor file.
    pub onnx_path: PathBuf,
    /// Lowercase hex SHA-256 of the ONNX file bytes.
    pub sha256: String,
    /// Optional sibling `policy_v3.json` receipt path.
    pub policy_json: Option<PathBuf>,
    /// Optional contract action gain recorded in `policy_v3.json`.
    pub action_gain: Option<f32>,
    /// Optional contract nominal knee bend recorded in `policy_v3.json`.
    pub knee_bend_rad: Option<f32>,
}

/// Registry holding discovered V3 ONNX artifact metadata across canonical & extensible skills.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GooseV3PolicyRegistry {
    /// Root V3 artifacts directory (`.../goose_v03r3_ppo_v3`).
    pub artifacts_root: PathBuf,
    /// Optional StandUp actor spec (`standup/standup_v3.onnx`).
    pub standup: Option<GooseV3ArtifactSpec>,
    /// Optional Locomotion actor spec (`locomotion/locomotion_v3.onnx`).
    pub locomotion: Option<GooseV3ArtifactSpec>,
    /// Optional Pickup actor spec (`pickup/pickup_v3.onnx`).
    pub pickup: Option<GooseV3ArtifactSpec>,
    /// Optional reserved Jump actor spec (`jump/jump_v3.onnx`).
    pub jump: Option<GooseV3ArtifactSpec>,
    /// Full deterministic map of discovered skill specs keyed by skill name.
    pub skills: BTreeMap<String, GooseV3ArtifactSpec>,
}

impl GooseV3PolicyRegistry {
    /// Discovers certified V3 ONNX artifacts inside `artifacts_root` across
    /// `standup`, `locomotion`, `pickup`, and reserved `jump`.
    ///
    /// Missing optional ONNX slots resolve cleanly to `None` without failing so the runtime
    /// falls back to safe neutral hold when an unmounted skill is invoked.
    pub fn discover(artifacts_root: impl AsRef<Path>) -> Result<Self, RobotError> {
        let root = artifacts_root.as_ref().to_path_buf();
        let mut skills = BTreeMap::new();
        for skill in CANONICAL_V3_SKILLS {
            let onnx_path = root.join(skill).join(format!("{skill}_v3.onnx"));
            if onnx_path.is_file() {
                let spec = inspect_artifact_spec(skill, &onnx_path)?;
                skills.insert(skill.to_owned(), spec);
            }
        }

        let standup = skills.get(SKILL_STANDUP).cloned();
        let locomotion = skills.get(SKILL_LOCOMOTION).cloned();
        let pickup = skills.get(SKILL_PICKUP).cloned();
        let jump = skills.get(SKILL_JUMP).cloned();

        Ok(Self {
            artifacts_root: root,
            standup,
            locomotion,
            pickup,
            jump,
            skills,
        })
    }

    /// Looks up a discovered artifact specification by skill name.
    #[must_use]
    pub fn get(&self, skill_name: &str) -> Option<&GooseV3ArtifactSpec> {
        self.skills.get(skill_name).or_else(|| match skill_name {
            SKILL_STANDUP => self.standup.as_ref(),
            SKILL_LOCOMOTION => self.locomotion.as_ref(),
            SKILL_PICKUP => self.pickup.as_ref(),
            SKILL_JUMP => self.jump.as_ref(),
            _ => None,
        })
    }
}

/// Searches env vars (`GOOSE_V3_ARTIFACTS_DIR` / `GOOSE_V3_ARTIFACTS_ROOT`) and
/// standard workspace-relative paths for `artifacts/goose_v03r3_ppo_v3`.
#[must_use]
pub fn find_default_v3_artifacts_root() -> Option<PathBuf> {
    for env_key in ["GOOSE_V3_ARTIFACTS_DIR", "GOOSE_V3_ARTIFACTS_ROOT"] {
        if let Some(env_root) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(env_root);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        PathBuf::from("artifacts/goose_v03r3_ppo_v3"),
        PathBuf::from("Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3"),
        manifest_dir.join("../../artifacts/goose_v03r3_ppo_v3"),
        manifest_dir.join("../../../artifacts/goose_v03r3_ppo_v3"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

/// Inspects an ONNX file and verifies its sibling `policy_v3.json` metadata if present.
pub fn inspect_artifact_spec(
    slot: &str,
    onnx_path: &Path,
) -> Result<GooseV3ArtifactSpec, RobotError> {
    let bytes = fs::read(onnx_path).map_err(|err| {
        RobotError::Policy(format!(
            "failed to read V3 {slot} ONNX {}: {err}",
            onnx_path.display()
        ))
    })?;
    let sha256 = sha256_hex(&bytes);
    let policy_json = find_v3_policy_json(onnx_path);
    let (action_gain, knee_bend_rad) =
        verify_v3_policy_receipt(onnx_path, &sha256, policy_json.as_deref())?;
    Ok(GooseV3ArtifactSpec {
        slot: slot.to_owned(),
        onnx_path: onnx_path.to_path_buf(),
        sha256,
        policy_json,
        action_gain,
        knee_bend_rad,
    })
}

/// Finds a sibling `policy_v3.json` (or `best_policy_v3.json` / `policy_<stem>.json` / `policy.json`).
#[must_use]
pub fn find_v3_policy_json(onnx_path: &Path) -> Option<PathBuf> {
    let stem = onnx_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let mut candidates = Vec::new();
    if stem == "best_actor" {
        candidates.push(onnx_path.with_file_name("best_policy_v3.json"));
    }
    if !stem.is_empty() {
        candidates.push(onnx_path.with_file_name(format!("policy_{stem}.json")));
    }
    candidates.push(onnx_path.with_file_name("policy_v3.json"));
    candidates.push(onnx_path.with_file_name("policy.json"));
    candidates.into_iter().find(|p| p.is_file())
}

/// Verifies `abi_version == 3` and `actor_sha256` inside a sibling `policy_v3.json` receipt.
pub fn verify_v3_policy_receipt(
    onnx_path: &Path,
    onnx_sha256: &str,
    policy_json: Option<&Path>,
) -> Result<(Option<f32>, Option<f32>), RobotError> {
    let Some(receipt_path) = policy_json else {
        return Ok((None, None));
    };
    let text = fs::read_to_string(receipt_path).map_err(|err| {
        RobotError::Contract(format!(
            "failed to read V3 receipt {}: {err}",
            receipt_path.display()
        ))
    })?;
    let val: serde_json::Value = serde_json::from_str(&text).map_err(|err| {
        RobotError::Contract(format!(
            "invalid JSON in V3 receipt {}: {err}",
            receipt_path.display()
        ))
    })?;

    if let Some(abi) = val.get("abi_version").and_then(|v| v.as_u64()) {
        if abi != u64::from(V3_ABI_VERSION) {
            return Err(RobotError::Contract(format!(
                "V3 policy receipt {} has abi_version {abi} != {V3_ABI_VERSION}",
                receipt_path.display()
            )));
        }
    }

    let file_name = onnx_path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let receipt_actor = val.get("actor").and_then(|v| v.as_str()).unwrap_or("");
    let is_canonical = matches!(
        file_name,
        "standup_v3.onnx" | "locomotion_v3.onnx" | "pickup_v3.onnx" | "jump_v3.onnx"
    );
    if let Some(expected_sha) = val.get("actor_sha256").and_then(|v| v.as_str()) {
        if (receipt_actor == file_name || is_canonical) && expected_sha != onnx_sha256 {
            return Err(RobotError::Contract(format!(
                "V3 ONNX {} SHA-256 mismatch against {}",
                onnx_path.display(),
                receipt_path.display()
            )));
        }
    }

    let contract = val.get("actor_contract");
    let action_gain = contract
        .and_then(|c| c.get("action_gain"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let knee_bend_rad = contract
        .and_then(|c| c.get("knee_bend_rad"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    Ok((action_gain, knee_bend_rad))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Stateless 458-D -> 18-D absolute-radian actor interface used by [`SkillRegistry`] and
/// [`GooseDualPolicyController`].
pub trait GooseV3Actor: Send {
    /// Human-readable actor name / path label.
    fn actor_label(&self) -> &str;

    /// Maps one 458-D V3 observation into 18 absolute joint target angles (rad).
    fn predict(&mut self, obs: &[f32; V3_OBS_DIM]) -> Result<[f32; V3_NUM_JOINTS], RobotError>;
}

/// Extensible N-skill hot-swap actor registry (`V3_ABI_SPEC.md` §6.1).
///
/// Supports canonical slots (`"standup"`, `"locomotion"`, `"pickup"`, reserved `"jump"`)
/// as well as arbitrary custom skill names, cleanly falling back to neutral hold when
/// optional ONNX actors are unmounted.
#[derive(Default)]
pub struct SkillRegistry {
    actors: BTreeMap<String, Box<dyn GooseV3Actor>>,
    specs: BTreeMap<String, GooseV3ArtifactSpec>,
}

impl SkillRegistry {
    /// Creates an empty N-skill registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Canonical V3 runtime skill names (`standup`, `locomotion`, `pickup`, `jump`).
    #[must_use]
    pub const fn canonical_skills() -> &'static [&'static str] {
        &CANONICAL_V3_SKILLS
    }

    /// Registers or replaces an actor under `skill_name`, returning the prior actor if any.
    ///
    /// Ignores empty or whitespace-only skill names (use [`Self::try_register`] for fallible
    /// validation).
    pub fn register(
        &mut self,
        skill_name: impl Into<String>,
        actor: Box<dyn GooseV3Actor>,
    ) -> Option<Box<dyn GooseV3Actor>> {
        let name = skill_name.into();
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        let key = trimmed.to_owned();
        self.specs.remove(&key);
        self.actors.insert(key, actor)
    }

    /// Validated registration rejecting empty or whitespace-only skill names.
    pub fn try_register(
        &mut self,
        skill_name: impl Into<String>,
        actor: Box<dyn GooseV3Actor>,
    ) -> Result<Option<Box<dyn GooseV3Actor>>, RobotError> {
        let name = skill_name.into();
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(RobotError::Contract(
                "SkillRegistry skill name must be non-empty".into(),
            ));
        }
        let key = trimmed.to_owned();
        self.specs.remove(&key);
        Ok(self.actors.insert(key, actor))
    }

    /// Registers or replaces an actor together with its verified [`GooseV3ArtifactSpec`].
    pub fn register_with_spec(
        &mut self,
        skill_name: impl Into<String>,
        actor: Box<dyn GooseV3Actor>,
        spec: GooseV3ArtifactSpec,
    ) -> Option<Box<dyn GooseV3Actor>> {
        let name = skill_name.into();
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        let key = trimmed.to_owned();
        self.specs.insert(key.clone(), spec);
        self.actors.insert(key, actor)
    }

    /// Hot-swaps `skill_name` live (`Some(actor)` mounts/replaces, `None` unmounts cleanly).
    pub fn hot_swap(
        &mut self,
        skill_name: impl Into<String>,
        actor: Option<Box<dyn GooseV3Actor>>,
    ) {
        let name = skill_name.into();
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return;
        }
        let key = trimmed.to_owned();
        match actor {
            Some(a) => {
                self.specs.remove(&key);
                self.actors.insert(key, a);
            }
            None => {
                self.specs.remove(&key);
                self.actors.remove(&key);
            }
        }
    }

    /// Unmounts and returns the actor registered under `skill_name`, if mounted.
    pub fn unregister(&mut self, skill_name: &str) -> Option<Box<dyn GooseV3Actor>> {
        self.specs.remove(skill_name);
        self.actors.remove(skill_name)
    }

    /// Returns whether `skill_name` currently has a mounted actor.
    #[must_use]
    pub fn has_skill(&self, skill_name: &str) -> bool {
        self.actors.contains_key(skill_name)
    }

    /// Returns mutable access to a mounted actor by skill name.
    pub fn actor_mut(&mut self, skill_name: &str) -> Option<&mut Box<dyn GooseV3Actor>> {
        self.actors.get_mut(skill_name)
    }

    /// Returns optional ONNX artifact metadata associated with `skill_name`.
    #[must_use]
    pub fn spec(&self, skill_name: &str) -> Option<&GooseV3ArtifactSpec> {
        self.specs.get(skill_name)
    }

    /// Lists currently mounted skill names in deterministic sorted order.
    #[must_use]
    pub fn registered_skills(&self) -> Vec<&str> {
        self.actors.keys().map(String::as_str).collect()
    }

    /// Number of currently mounted skills.
    #[must_use]
    pub fn len(&self) -> usize {
        self.actors.len()
    }

    /// Returns true when no skills are mounted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.actors.is_empty()
    }

    /// Dispatches `obs` to `skill_name` if mounted, or safely falls back to `neutral` (`NeutralHold`).
    pub fn predict_or_neutral(
        &mut self,
        skill_name: &str,
        obs: &[f32; V3_OBS_DIM],
        neutral: &[f32; V3_NUM_JOINTS],
    ) -> Result<([f32; V3_NUM_JOINTS], V3PolicySlot, String), RobotError> {
        if let Some(actor) = self.actors.get_mut(skill_name) {
            let targets = actor.predict(obs)?;
            let slot =
                V3PolicySlot::from_skill_name(skill_name).unwrap_or(V3PolicySlot::Locomotion);
            Ok((targets, slot, skill_name.to_owned()))
        } else {
            Ok((
                *neutral,
                V3PolicySlot::NeutralHold,
                SKILL_NEUTRAL_HOLD.to_owned(),
            ))
        }
    }
}

/// Deterministic fixed-pose actor for neutral-pose tests and offline harnesses.
#[derive(Debug, Clone)]
pub struct ConstantV3Actor {
    label: String,
    targets: [f32; V3_NUM_JOINTS],
}

impl ConstantV3Actor {
    /// Creates a constant actor outputting `targets` after checking finiteness.
    pub fn new(
        label: impl Into<String>,
        targets: [f32; V3_NUM_JOINTS],
    ) -> Result<Self, RobotError> {
        if targets.iter().any(|v| !v.is_finite()) {
            return Err(RobotError::NonFinite("ConstantV3Actor targets"));
        }
        Ok(Self {
            label: label.into(),
            targets,
        })
    }
}

impl GooseV3Actor for ConstantV3Actor {
    fn actor_label(&self) -> &str {
        &self.label
    }

    fn predict(&mut self, obs: &[f32; V3_OBS_DIM]) -> Result<[f32; V3_NUM_JOINTS], RobotError> {
        if obs.iter().any(|v| !v.is_finite()) {
            return Err(RobotError::NonFinite("ConstantV3Actor observation"));
        }
        Ok(self.targets)
    }
}

/// Closure-backed actor helper for unit/integration tests verifying routing and obs layout.
pub struct ClosureV3Actor<F> {
    label: String,
    func: F,
}

impl<F> ClosureV3Actor<F> {
    /// Wraps a mutable callback producing 18-D absolute radians from a 458-D observation.
    pub fn new(label: impl Into<String>, func: F) -> Self {
        Self {
            label: label.into(),
            func,
        }
    }
}

impl<F> GooseV3Actor for ClosureV3Actor<F>
where
    F: FnMut(&[f32; V3_OBS_DIM]) -> Result<[f32; V3_NUM_JOINTS], RobotError> + Send,
{
    fn actor_label(&self) -> &str {
        &self.label
    }

    fn predict(&mut self, obs: &[f32; V3_OBS_DIM]) -> Result<[f32; V3_NUM_JOINTS], RobotError> {
        (self.func)(obs)
    }
}

/// Live `ort` CPU ONNX session implementing the Goose V3 `obs[batch,458] -> targets[batch,18]` ABI.
pub struct GooseOrtV3Actor {
    spec: GooseV3ArtifactSpec,
    session: Session,
}

impl GooseOrtV3Actor {
    /// Loads a V3 `.onnx` actor using dynamic ONNX Runtime loading, verifies optional `policy_v3.json`,
    /// checks the `[1|-1, 458] -> [1|-1, 18]` f32 `"obs" -> "targets"` signature, and optionally runs
    /// the V3 quiet-beak probe.
    pub fn load(
        slot: &str,
        onnx_path: impl AsRef<Path>,
        ort_library: Option<&Path>,
        verify_receipt: bool,
        verify_quiet_beak: bool,
    ) -> Result<Self, RobotError> {
        let path = onnx_path.as_ref();
        let bytes = fs::read(path).map_err(|err| {
            RobotError::Policy(format!(
                "failed to read V3 {slot} ONNX {}: {err}",
                path.display()
            ))
        })?;
        let sha256 = sha256_hex(&bytes);
        let policy_json = find_v3_policy_json(path);
        let (action_gain, knee_bend_rad) = if verify_receipt {
            verify_v3_policy_receipt(path, &sha256, policy_json.as_deref())?
        } else {
            (None, None)
        };
        let spec = GooseV3ArtifactSpec {
            slot: slot.to_owned(),
            onnx_path: path.to_path_buf(),
            sha256,
            policy_json,
            action_gain,
            knee_bend_rad,
        };

        ensure_goose_ort_initialized(ort_library)?;
        let session = Session::builder()
            .map_err(policy_err)?
            .with_intra_threads(1)
            .map_err(policy_err)?
            .with_inter_threads(1)
            .map_err(policy_err)?
            .with_parallel_execution(false)
            .map_err(policy_err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(policy_err)?
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(policy_err)?
            .commit_from_memory(&bytes)
            .map_err(policy_err)?;

        if session.inputs().len() != 1
            || session.outputs().len() != 1
            || session.inputs()[0].name() != "obs"
            || session.outputs()[0].name() != "targets"
        {
            return Err(RobotError::Contract(format!(
                "V3 ONNX {} must expose single input 'obs' and single output 'targets'",
                path.display()
            )));
        }
        validate_v3_tensor(session.inputs()[0].dtype(), V3_OBS_DIM, "obs")?;
        validate_v3_tensor(session.outputs()[0].dtype(), V3_NUM_JOINTS, "targets")?;

        let mut actor = Self { spec, session };
        if verify_quiet_beak {
            actor.verify_quiet_beak_probe()?;
        }
        Ok(actor)
    }

    /// Returns the verified artifact specification metadata for this ONNX actor.
    #[must_use]
    pub fn spec(&self) -> &GooseV3ArtifactSpec {
        &self.spec
    }

    /// Feeds stand and locomotion probes with `beak_cmd == 0.0` and verifies `targets[V3_BEAK_AXIS] == 0.0`.
    pub fn verify_quiet_beak_probe(&mut self) -> Result<(), RobotError> {
        for mode_idx in [11_usize, 12_usize] {
            let mut probe = [0.0_f32; V3_OBS_DIM];
            probe[234..252].fill(-0.5);
            probe[256 + mode_idx] = 1.0;
            let targets = self.predict(&probe)?;
            if targets[V3_BEAK_AXIS] != 0.0 {
                return Err(RobotError::Contract(format!(
                    "V3 actor {} violated quiet-beak probe at mode index {mode_idx}: {}",
                    self.spec.onnx_path.display(),
                    targets[V3_BEAK_AXIS]
                )));
            }
        }
        Ok(())
    }
}

impl GooseV3Actor for GooseOrtV3Actor {
    fn actor_label(&self) -> &str {
        self.spec
            .onnx_path
            .to_str()
            .unwrap_or(self.spec.slot.as_str())
    }

    fn predict(&mut self, obs: &[f32; V3_OBS_DIM]) -> Result<[f32; V3_NUM_JOINTS], RobotError> {
        if obs.iter().any(|v| !v.is_finite()) {
            return Err(RobotError::NonFinite("GooseOrtV3Actor observation"));
        }
        let input = TensorRef::from_array_view(([1_usize, V3_OBS_DIM], obs.as_slice()))
            .map_err(policy_err)?;
        let outputs = self
            .session
            .run(ort::inputs! { "obs" => input })
            .map_err(policy_err)?;
        let (shape, values) = outputs["targets"]
            .try_extract_tensor::<f32>()
            .map_err(policy_err)?;
        if shape.as_ref() != [1_i64, V3_NUM_JOINTS as i64] || values.len() != V3_NUM_JOINTS {
            return Err(RobotError::Policy(format!(
                "V3 ONNX {} returned unexpected output shape {:?} (expected [1, {V3_NUM_JOINTS}])",
                self.spec.onnx_path.display(),
                shape.as_ref()
            )));
        }
        let mut out = [0.0_f32; V3_NUM_JOINTS];
        out.copy_from_slice(values);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(RobotError::NonFinite("GooseOrtV3Actor targets"));
        }
        Ok(out)
    }
}

fn ensure_goose_ort_initialized(library_path: Option<&Path>) -> Result<(), RobotError> {
    if let Some(lib) = library_path {
        let _ = ort::init_from(lib)
            .map_err(policy_err)?
            .with_name("goose_v3_ort")
            .with_telemetry(false)
            .commit();
        return Ok(());
    }
    if let Some(env_path) = std::env::var_os("ORT_DYLIB_PATH").filter(|v| !v.is_empty()) {
        let _ = ort::init_from(Path::new(&env_path))
            .map_err(policy_err)?
            .with_name("goose_v3_ort")
            .with_telemetry(false)
            .commit();
        return Ok(());
    }
    let _ = ort::init()
        .with_name("goose_v3_ort")
        .with_telemetry(false)
        .commit();
    Ok(())
}

fn validate_v3_tensor(dtype: &ValueType, width: usize, label: &str) -> Result<(), RobotError> {
    let ValueType::Tensor { ty, shape, .. } = dtype else {
        return Err(RobotError::Contract(format!(
            "V3 actor tensor '{label}' must be a Tensor"
        )));
    };
    let dims: &[i64] = shape.as_ref();
    if *ty != TensorElementType::Float32
        || dims.len() != 2
        || (dims[0] != 1 && dims[0] != -1)
        || dims[1] != width as i64
    {
        return Err(RobotError::Contract(format!(
            "V3 actor tensor '{label}' must have float32 shape [1|-1, {width}], got {dims:?}"
        )));
    }
    Ok(())
}

fn policy_err(err: impl std::fmt::Display) -> RobotError {
    RobotError::Policy(err.to_string())
}

/// Live robot state snapshot consumed by [`GooseDualPolicyController`] at 50 Hz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GooseSensorInput {
    /// World unit gravity `[0, 0, -1]` expressed in the torso frame.
    pub proj_grav: [f32; 3],
    /// Torso angular velocity in the MuJoCo Z-up body frame (rad/s).
    pub ang_vel_body: [f32; 3],
    /// Measured 18 joint positions (rad) ordered as `V3_JOINT_ORDER`.
    pub qpos: [f32; V3_NUM_JOINTS],
    /// Measured 18 joint velocities (rad/s) ordered as `V3_JOINT_ORDER`.
    pub qvel: [f32; V3_NUM_JOINTS],
    /// Binary/normalized foot contact flags `[left, right]`.
    pub foot_contact: [f32; 2],
    /// World torso up-axis projection `up_z` (`1.0` upright, `0.0` rolled 90 deg).
    pub up_z: f32,
}

impl Default for GooseSensorInput {
    fn default() -> Self {
        Self {
            proj_grav: [0.0, 0.0, -1.0],
            ang_vel_body: [0.0; 3],
            qpos: [0.0; V3_NUM_JOINTS],
            qvel: [0.0; V3_NUM_JOINTS],
            foot_contact: [1.0, 1.0],
            up_z: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveGoalState {
    goal_id: String,
    skill: String,
    kind: ActionGoalKind,
    start_sim_time_s: f64,
    timeout_s: Option<f64>,
}

/// Stateful 50 Hz N-skill cerebellum controller supporting `SkillRegistry`, dynamic `DerateLevel`,
/// `cancel_and_hold`, ROS 2 Action-compatible `ActionGoal` lifecycle, fixed-schema
/// `export_system15_state()` JSON, command lease watchdog, and `PickupGoalAdapter`.
pub struct GooseDualPolicyController {
    targets_codec: V3UnifiedTargets,
    safety: V3SafetyConfig,
    auto_standup_enabled: bool,
    phase_hz: f32,
    blend_ticks: usize,
    max_blend_delta_rad: f32,
    skills: SkillRegistry,
    neutral: [f32; V3_NUM_JOINTS],
    history: [[f32; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN],
    last_targets: [f32; V3_NUM_JOINTS],
    prev_encoded: [f32; V3_NUM_JOINTS],
    phase: f32,
    tick_count: u64,
    sim_time_s: f64,
    wall_ts_ms: u64,
    fall_ticks: usize,
    standup_active: bool,
    standup_settled_ticks: usize,
    active_slot: V3PolicySlot,
    active_skill: String,
    prev_skill: Option<String>,
    last_routed_mode: GooseMode,
    blend_remaining: usize,

    // §6.2 Derate & emergency safe hold
    derate_level: DerateLevel,
    torque_derate_enabled: bool,
    safe_hold_active: bool,
    hold_reason: Option<String>,

    // §6.3 ROS 2 Action-compatible goal shell
    next_goal_seq: u64,
    active_goal: Option<ActiveGoalState>,
    last_goal_id: Option<String>,
    goal_status: ActionGoalStatus,
    goal_remaining_xy_m: f32,
    goal_remaining_yaw_rad: f32,
    goal_elapsed_s: f64,

    // §6.4 System 1.5 fixed-schema summary cache
    system15_sensors: V3System15Sensors,
    last_up_z: f32,
    last_foot_contact: [bool; 2],
    last_terrain_summary: System15TerrainSummary,
    last_rom_ok: bool,
    last_all_safe: bool,
    hb_high_streak: usize,

    // §6.5 Command lease watchdog
    lease: CommandLeaseWatchdog,
    auto_refresh_lease_on_step: bool,
    pending_cmd_sim_time_s: Option<f64>,

    // §6.6 Pickup goal adapter
    pickup_adapter: PickupGoalAdapter,
    last_pickup_phase: Option<PickupPhase>,
}

impl GooseDualPolicyController {
    /// Creates a new cerebellum controller with an empty [`SkillRegistry`] (neutral hold until
    /// skills are mounted).
    pub fn new(safety: V3SafetyConfig, auto_standup_enabled: bool) -> Result<Self, RobotError> {
        let targets_codec = V3UnifiedTargets::default_v3()?;
        let mut neutral = [0.0_f32; V3_NUM_JOINTS];
        for (i, j) in V3_DEFAULT_JOINTS.iter().enumerate() {
            neutral[i] = j
                .neutral
                .clamp(targets_codec.lower[i], targets_codec.upper[i]);
        }
        let prev_encoded = targets_codec.encode(&neutral);
        let lease_timeout = safety.cmd_lease_timeout_s;
        let default_s15 = V3System15Sensors {
            com_height_m: safety.nominal_com_height_m,
            ..V3System15Sensors::default()
        };
        Ok(Self {
            targets_codec,
            safety,
            auto_standup_enabled,
            phase_hz: 1.0,
            blend_ticks: DEFAULT_V3_BLEND_TICKS,
            max_blend_delta_rad: DEFAULT_V3_MAX_BLEND_DELTA_RAD,
            skills: SkillRegistry::new(),
            neutral,
            history: [[0.0; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN],
            last_targets: neutral,
            prev_encoded,
            phase: 0.0,
            tick_count: 0,
            sim_time_s: 0.0,
            wall_ts_ms: monotonic_wall_ts_ms(0),
            fall_ticks: 0,
            standup_active: false,
            standup_settled_ticks: 0,
            active_slot: V3PolicySlot::NeutralHold,
            active_skill: SKILL_NEUTRAL_HOLD.to_owned(),
            prev_skill: None,
            last_routed_mode: GooseMode::Stand,
            blend_remaining: 0,
            derate_level: DerateLevel::Normal,
            torque_derate_enabled: false,
            safe_hold_active: false,
            hold_reason: None,
            next_goal_seq: 0,
            active_goal: None,
            last_goal_id: None,
            goal_status: ActionGoalStatus::Idle,
            goal_remaining_xy_m: 0.0,
            goal_remaining_yaw_rad: 0.0,
            goal_elapsed_s: 0.0,
            system15_sensors: default_s15,
            last_up_z: 1.0,
            last_foot_contact: [true, true],
            last_terrain_summary: System15TerrainSummary::default(),
            last_rom_ok: true,
            last_all_safe: true,
            hb_high_streak: 0,
            lease: CommandLeaseWatchdog::new(lease_timeout),
            auto_refresh_lease_on_step: true,
            pending_cmd_sim_time_s: None,
            pickup_adapter: PickupGoalAdapter::new(),
            last_pickup_phase: None,
        })
    }

    /// Creates a cerebellum controller populated from all discovered skills in `registry`
    /// (`standup`, `locomotion`, `pickup`, reserved `jump`, and any additional entries).
    pub fn from_registry(
        registry: &GooseV3PolicyRegistry,
        ort_library: Option<&Path>,
        safety: V3SafetyConfig,
        auto_standup_enabled: bool,
        verify_receipt: bool,
        verify_quiet_beak: bool,
    ) -> Result<Self, RobotError> {
        let mut ctrl = Self::new(safety, auto_standup_enabled)?;
        let mut to_load: BTreeMap<String, GooseV3ArtifactSpec> = registry.skills.clone();
        if let Some(su) = &registry.standup {
            to_load
                .entry(SKILL_STANDUP.to_owned())
                .or_insert_with(|| su.clone());
        }
        if let Some(loco) = &registry.locomotion {
            to_load
                .entry(SKILL_LOCOMOTION.to_owned())
                .or_insert_with(|| loco.clone());
        }
        if let Some(pickup) = &registry.pickup {
            to_load
                .entry(SKILL_PICKUP.to_owned())
                .or_insert_with(|| pickup.clone());
        }
        if let Some(jump) = &registry.jump {
            to_load
                .entry(SKILL_JUMP.to_owned())
                .or_insert_with(|| jump.clone());
        }

        for (skill_name, spec) in to_load {
            let actor = GooseOrtV3Actor::load(
                &skill_name,
                &spec.onnx_path,
                ort_library,
                verify_receipt,
                verify_quiet_beak,
            )?;
            let loaded_spec = actor.spec().clone();
            ctrl.skills
                .register_with_spec(skill_name, Box::new(actor), loaded_spec);
        }
        Ok(ctrl)
    }

    /// Configures cross-policy boundary blend tick count and per-tick delta cap.
    pub fn set_blend_policy(&mut self, blend_ticks: usize, max_blend_delta_rad: f32) {
        self.blend_ticks = blend_ticks;
        self.blend_remaining = self.blend_remaining.min(blend_ticks);
        self.max_blend_delta_rad = max_blend_delta_rad.max(0.0);
    }

    /// Resets the 4x64 history, gait phase, auto-standup, goal, hold, and lease state while keeping
    /// all mounted actors in the [`SkillRegistry`].
    pub fn reset(&mut self) {
        self.history = [[0.0; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN];
        self.last_targets = self.neutral;
        self.prev_encoded = self.targets_codec.encode(&self.neutral);
        self.phase = 0.0;
        self.tick_count = 0;
        self.sim_time_s = 0.0;
        self.wall_ts_ms = monotonic_wall_ts_ms(self.wall_ts_ms);
        self.fall_ticks = 0;
        self.standup_active = false;
        self.standup_settled_ticks = 0;
        self.active_slot = V3PolicySlot::NeutralHold;
        self.active_skill = SKILL_NEUTRAL_HOLD.to_owned();
        self.prev_skill = None;
        self.last_routed_mode = GooseMode::Stand;
        self.blend_remaining = 0;
        self.derate_level = DerateLevel::Normal;
        self.safe_hold_active = false;
        self.hold_reason = None;
        self.active_goal = None;
        self.last_goal_id = None;
        self.goal_status = ActionGoalStatus::Idle;
        self.goal_remaining_xy_m = 0.0;
        self.goal_remaining_yaw_rad = 0.0;
        self.goal_elapsed_s = 0.0;
        self.last_up_z = 1.0;
        self.last_foot_contact = [true, true];
        self.last_terrain_summary = System15TerrainSummary::default();
        self.last_rom_ok = true;
        self.last_all_safe = true;
        self.hb_high_streak = 0;
        self.lease.reset();
        self.pending_cmd_sim_time_s = None;
        self.pickup_adapter.reset();
        self.last_pickup_phase = None;
    }

    /// Returns read-only access to the underlying N-skill [`SkillRegistry`].
    #[must_use]
    pub fn skill_registry(&self) -> &SkillRegistry {
        &self.skills
    }

    /// Returns whether a StandUp policy is loaded.
    #[must_use]
    pub fn has_standup_policy(&self) -> bool {
        self.skills.has_skill(SKILL_STANDUP)
    }

    /// Returns whether a Locomotion policy is loaded.
    #[must_use]
    pub fn has_locomotion_policy(&self) -> bool {
        self.skills.has_skill(SKILL_LOCOMOTION)
    }

    /// Returns whether a Pickup policy is loaded.
    #[must_use]
    pub fn has_pickup_policy(&self) -> bool {
        self.skills.has_skill(SKILL_PICKUP)
    }

    /// Returns whether a reserved Jump policy is loaded.
    #[must_use]
    pub fn has_jump_policy(&self) -> bool {
        self.skills.has_skill(SKILL_JUMP)
    }

    /// Returns whether `skill_name` currently has a mounted policy.
    #[must_use]
    pub fn has_skill(&self, skill_name: &str) -> bool {
        self.skills.has_skill(skill_name)
    }

    /// Lists all mounted skills in deterministic sorted order.
    #[must_use]
    pub fn registered_skills(&self) -> Vec<&str> {
        self.skills.registered_skills()
    }

    /// Returns the cumulative 50 Hz policy step count.
    #[must_use]
    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Returns the latest simulation time stamp in seconds.
    #[must_use]
    pub fn sim_time_s(&self) -> f64 {
        self.sim_time_s
    }

    /// Returns the latest monotonic host wall timestamp in UNIX epoch milliseconds.
    #[must_use]
    pub fn wall_ts_ms(&self) -> u64 {
        self.wall_ts_ms
    }

    /// Returns the current active canonical policy slot.
    #[must_use]
    pub fn active_slot(&self) -> V3PolicySlot {
        self.active_slot
    }

    /// Returns the current active skill name (`"standup"`, `"locomotion"`, `"pickup"`, `"jump"`, `"neutral_hold"`, or custom).
    #[must_use]
    pub fn active_skill(&self) -> &str {
        &self.active_skill
    }

    /// Returns true while latched auto-StandUp recovery is active.
    #[must_use]
    pub fn is_standup_active(&self) -> bool {
        self.standup_active
    }

    /// Returns the oldest-first 4x64 proprioception history ring buffer.
    #[must_use]
    pub fn history(&self) -> &[[f32; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN] {
        &self.history
    }

    /// Returns the latest validated joint target vector (rad).
    #[must_use]
    pub fn last_targets(&self) -> &[f32; V3_NUM_JOINTS] {
        &self.last_targets
    }

    /// Returns the active [`DerateLevel`].
    #[must_use]
    pub fn derate_level(&self) -> DerateLevel {
        self.derate_level
    }

    /// Sets the active [`DerateLevel`] without altering ONNX weights.
    ///
    /// While `SAFE_HOLD` is active, non-`Hold` derate requests are ignored until
    /// [`Self::clear_hold`] explicitly releases the hold lock.
    /// Setting [`DerateLevel::Hold`] locks the controller in `SAFE_HOLD`.
    pub fn set_derate_level(&mut self, level: DerateLevel) {
        if self.safe_hold_active && level != DerateLevel::Hold {
            return;
        }
        self.derate_level = level;
        if level == DerateLevel::Hold {
            self.safe_hold_active = true;
            if self.hold_reason.is_none() {
                self.hold_reason = Some("derate_hold".to_owned());
            }
            self.active_goal = None;
            self.last_pickup_phase = None;
            if self.standup_active {
                if self.goal_status == ActionGoalStatus::Active {
                    self.goal_status = ActionGoalStatus::PreemptedByStandup;
                }
            } else {
                self.goal_status = ActionGoalStatus::SafeHold;
            }
        }
    }

    /// Returns whether optional actuator torque derating is enabled.
    #[must_use]
    pub fn torque_derate_enabled(&self) -> bool {
        self.torque_derate_enabled
    }

    /// Enables or disables optional actuator torque limit scaling from [`DerateLevel`].
    pub fn set_torque_derate_enabled(&mut self, enabled: bool) {
        self.torque_derate_enabled = enabled;
    }

    /// Returns the effective torque multiplier (`1.0` unless torque derating is enabled).
    #[must_use]
    pub fn effective_torque_scale(&self) -> f32 {
        if self.torque_derate_enabled {
            self.derate_level.torque_scale()
        } else {
            1.0
        }
    }

    /// Returns the effective non-standup joint target slew limit scaled by [`DerateLevel`]:
    /// `max(0.02, max_target_delta_rad * derate_level.scale())`.
    #[must_use]
    pub fn effective_max_target_delta_rad(&self) -> f32 {
        (self.safety.max_target_delta_rad * self.derate_level.scale()).max(0.02)
    }

    /// Returns true while locked in `SAFE_HOLD`.
    #[must_use]
    pub fn is_safe_hold(&self) -> bool {
        self.safe_hold_active
    }

    /// Returns the active hold/abort reason if present.
    #[must_use]
    pub fn hold_reason(&self) -> Option<&str> {
        self.hold_reason.as_deref()
    }

    /// First-class emergency hold entrypoint (`V3_ABI_SPEC.md` §6.2).
    ///
    /// Transitions safely into stand/neutral hold, sets `DerateLevel::Hold`,
    /// locks `ActionGoalStatus::SafeHold` with `reason`, and returns the updated feedback.
    pub fn cancel_and_hold(&mut self, reason: &str) -> ActionGoalFeedback {
        let normalized = if reason.trim().is_empty() {
            "cancel_and_hold".to_owned()
        } else {
            reason.to_owned()
        };
        self.safe_hold_active = true;
        self.derate_level = DerateLevel::Hold;
        self.hold_reason = Some(normalized);
        self.active_goal = None;
        self.last_pickup_phase = None;
        if self.standup_active {
            if self.goal_status == ActionGoalStatus::Active {
                self.goal_status = ActionGoalStatus::PreemptedByStandup;
            } else if self.goal_status == ActionGoalStatus::Idle {
                self.goal_status = ActionGoalStatus::SafeHold;
            }
        } else {
            self.goal_status = ActionGoalStatus::SafeHold;
        }
        self.get_feedback()
    }

    /// Clears `SAFE_HOLD`, restores `DerateLevel::Normal`, and refreshes the command lease.
    pub fn clear_hold(&mut self) {
        self.safe_hold_active = false;
        self.hold_reason = None;
        if self.derate_level == DerateLevel::Hold {
            self.derate_level = DerateLevel::Normal;
        }
        if self.goal_status == ActionGoalStatus::SafeHold
            || self.goal_status == ActionGoalStatus::AbortedSafety
        {
            self.goal_status = ActionGoalStatus::Idle;
        }
        self.lease.refresh(self.sim_time_s);
    }

    /// Returns the configured command lease watchdog timeout (s).
    #[must_use]
    pub fn cmd_lease_timeout_s(&self) -> f64 {
        self.lease.timeout_s()
    }

    /// Updates the command lease watchdog timeout (s).
    pub fn set_cmd_lease_timeout_s(&mut self, timeout_s: f64) {
        self.safety.cmd_lease_timeout_s = timeout_s;
        self.lease.set_timeout_s(timeout_s);
    }

    /// Controls whether direct `step_velocity` / `step_rua_waypoint` / `step_pickup_goal` calls
    /// automatically refresh the command lease (default `true` for backward compatibility;
    /// set `false` to enforce strict external System 1.5 heartbeats).
    pub fn set_auto_refresh_lease_on_step(&mut self, enabled: bool) {
        self.auto_refresh_lease_on_step = enabled;
    }

    /// Stamps a fresh upper-layer command lease heartbeat at the current `sim_time_s`.
    pub fn refresh_cmd_lease(&mut self) {
        self.lease.refresh(self.sim_time_s);
    }

    /// Stamps a fresh upper-layer command lease heartbeat at an explicit simulation timestamp (s).
    pub fn refresh_cmd_lease_at(&mut self, sim_time_s: f64) {
        self.lease.refresh(sim_time_s);
    }

    /// Validates an incoming command timestamp `cmd_sim_time_s` against the controller clock.
    ///
    /// Rejects stale commands (`sim_time_s - cmd_sim_time_s > cmd_lease_timeout_s`) by
    /// transitioning cleanly to `SAFE_HOLD` (`hold_reason = "cmd_lease_expired"`) and returning
    /// `false`.
    pub fn refresh_cmd_lease_checked(&mut self, cmd_sim_time_s: f64) -> bool {
        if self.lease.refresh_checked(self.sim_time_s, cmd_sim_time_s) {
            true
        } else {
            if !self.safe_hold_active {
                self.cancel_and_hold(HOLD_REASON_CMD_LEASE_EXPIRED);
            }
            false
        }
    }

    /// Attaches an optional producer `cmd_sim_time_s` timestamp to be validated on the next step.
    pub fn set_next_cmd_sim_time_s(&mut self, cmd_sim_time_s: Option<f64>) {
        self.pending_cmd_sim_time_s = cmd_sim_time_s;
    }

    /// Returns remaining command lease time in seconds (`>= 0.0`).
    #[must_use]
    pub fn lease_remaining_s(&self) -> f64 {
        self.lease.remaining_s(self.sim_time_s)
    }

    /// Checks whether the command lease is still valid at `current_sim_time_s`.
    ///
    /// Returns `true` if valid; if expired, automatically invokes
    /// [`Self::cancel_and_hold`]`("cmd_lease_expired")` and returns `false`.
    pub fn check_cmd_lease(&mut self, current_sim_time_s: f64) -> bool {
        if self.lease.check_expired(current_sim_time_s) {
            if !self.safe_hold_active {
                self.cancel_and_hold(HOLD_REASON_CMD_LEASE_EXPIRED);
            }
            false
        } else {
            true
        }
    }

    /// Updates optional physical/safety measurements for [`Self::export_system15_state`].
    pub fn update_system15_sensors(&mut self, extra: V3System15Sensors) {
        self.system15_sensors = extra;
    }

    /// Returns read-only access to the stateful [`PickupGoalAdapter`].
    #[must_use]
    pub fn pickup_adapter(&self) -> &PickupGoalAdapter {
        &self.pickup_adapter
    }

    /// Returns mutable access to the stateful [`PickupGoalAdapter`].
    pub fn pickup_adapter_mut(&mut self) -> &mut PickupGoalAdapter {
        &mut self.pickup_adapter
    }

    /// Latches manual StandUp recovery until upright settling criteria clear.
    ///
    /// Preempts any currently active non-standup [`ActionGoalRequest`] with
    /// [`ActionGoalStatus::PreemptedByStandup`].
    pub fn trigger_standup(&mut self) {
        self.standup_active = true;
        self.standup_settled_ticks = 0;
        self.preempt_active_goal_by_standup();
    }

    fn preempt_active_goal_by_standup(&mut self) {
        if self.goal_status == ActionGoalStatus::Active {
            let is_standup_goal = self
                .active_goal
                .as_ref()
                .map(|g| matches!(g.kind, ActionGoalKind::Standup) || g.skill == SKILL_STANDUP)
                .unwrap_or(false);
            if !is_standup_goal {
                self.active_goal = None;
                self.goal_status = ActionGoalStatus::PreemptedByStandup;
                self.hold_reason = None;
                self.last_pickup_phase = None;
            }
        }
    }

    /// Registers an actor into the N-skill [`SkillRegistry`] live without resetting history.
    pub fn register_skill(&mut self, skill_name: impl Into<String>, actor: Box<dyn GooseV3Actor>) {
        self.hot_swap_skill(skill_name, Some(actor));
    }

    /// Hot-swaps any skill slot live (`Some(actor)` mounts/replaces, `None` unmounts cleanly)
    /// without resetting the 4x64 history or tick count.
    pub fn hot_swap_skill(
        &mut self,
        skill_name: impl Into<String>,
        actor: Option<Box<dyn GooseV3Actor>>,
    ) {
        let name = skill_name.into();
        self.skills.hot_swap(name.clone(), actor);
        if self.blend_ticks > 0
            && self.last_routed_mode != GooseMode::Standup
            && name != SKILL_STANDUP
            && (self.active_skill == name || self.active_slot == V3PolicySlot::NeutralHold)
        {
            self.blend_remaining = self.blend_ticks;
        }
    }

    /// Hot-swaps the StandUp actor live without resetting the 4x64 history or tick count.
    pub fn hot_swap_standup(&mut self, actor: Option<Box<dyn GooseV3Actor>>) {
        self.hot_swap_skill(SKILL_STANDUP, actor);
    }

    /// Hot-swaps the Locomotion actor live without resetting the 4x64 history or tick count.
    pub fn hot_swap_locomotion(&mut self, actor: Option<Box<dyn GooseV3Actor>>) {
        self.hot_swap_skill(SKILL_LOCOMOTION, actor);
    }

    /// Submits an asynchronous ROS 2 Action-compatible goal (`V3_ABI_SPEC.md` §6.3).
    pub fn send_goal(
        &mut self,
        request: ActionGoalRequest,
    ) -> Result<ActionGoalFeedback, RobotError> {
        let goal_id = match request.goal_id {
            Some(id) if !id.trim().is_empty() => id,
            _ => {
                self.next_goal_seq += 1;
                format!("goal-{}", self.next_goal_seq)
            }
        };

        let is_standup_req =
            matches!(request.kind, ActionGoalKind::Standup) || request.skill == SKILL_STANDUP;

        // If latched StandUp is active, non-standup goals are immediately preempted.
        if self.standup_active && !is_standup_req {
            self.last_goal_id = Some(goal_id);
            self.active_goal = None;
            self.goal_status = ActionGoalStatus::PreemptedByStandup;
            self.goal_elapsed_s = 0.0;
            return Ok(self.get_feedback());
        }

        // SAFE_HOLD stays locked against ALL external send_goal requests until `clear_hold()`
        // (internal auto-standup still preempts automatically without clearing hold state).
        if self.safe_hold_active {
            self.last_goal_id = Some(goal_id);
            self.active_goal = None;
            self.goal_status = ActionGoalStatus::SafeHold;
            self.goal_elapsed_s = 0.0;
            return Ok(self.get_feedback());
        }

        let (rem_xy, rem_yaw) = match &request.kind {
            ActionGoalKind::Waypoint {
                dx_local,
                dy_local,
                dyaw_local,
                ..
            } => (dx_local.hypot(*dy_local), *dyaw_local),
            ActionGoalKind::Pickup(g) => {
                self.pickup_adapter.reset();
                self.last_pickup_phase = Some(PickupPhase::Approaching);
                (g.x_local.hypot(g.y_local), g.yaw_local)
            }
            _ => {
                self.last_pickup_phase = None;
                (0.0, 0.0)
            }
        };

        if is_standup_req {
            self.standup_active = true;
            self.standup_settled_ticks = 0;
        }

        self.last_goal_id = Some(goal_id.clone());
        self.goal_status = ActionGoalStatus::Active;
        self.goal_remaining_xy_m = rem_xy;
        self.goal_remaining_yaw_rad = rem_yaw;
        self.goal_elapsed_s = 0.0;
        self.hold_reason = None;
        self.lease.refresh(self.sim_time_s);
        self.active_goal = Some(ActiveGoalState {
            goal_id,
            skill: request.skill,
            kind: request.kind,
            start_sim_time_s: self.sim_time_s,
            timeout_s: request.timeout_s,
        });

        Ok(self.get_feedback())
    }

    /// Cancels the active goal (matching `goal_id` if provided) and returns updated feedback.
    pub fn cancel_goal(&mut self, goal_id: Option<&str>) -> ActionGoalFeedback {
        let matches_current = match (goal_id, self.active_goal.as_ref()) {
            (None, Some(_)) => true,
            (Some(req_id), Some(active)) => active.goal_id == req_id,
            _ => false,
        };
        if matches_current {
            self.active_goal = None;
            self.goal_status = ActionGoalStatus::Canceled;
            self.last_pickup_phase = None;
        }
        self.get_feedback()
    }

    /// Returns the current ROS 2 Action-compatible [`ActionGoalFeedback`] snapshot.
    #[must_use]
    pub fn get_feedback(&self) -> ActionGoalFeedback {
        ActionGoalFeedback {
            goal_id: self
                .active_goal
                .as_ref()
                .map(|g| g.goal_id.clone())
                .or_else(|| self.last_goal_id.clone()),
            status: self.goal_status,
            active_skill: self.active_skill.clone(),
            remaining_xy_m: self.goal_remaining_xy_m,
            remaining_yaw_rad: self.goal_remaining_yaw_rad,
            elapsed_s: self.goal_elapsed_s,
            hold_reason: self.hold_reason.clone(),
            pickup_phase: self.last_pickup_phase,
        }
    }

    /// Updates the live local waypoint error `(dx_local, dy_local, dyaw_local)` for an active
    /// `Waypoint` goal (e.g., as robot odometry advances between 50 Hz ticks).
    pub fn update_active_waypoint_residual(
        &mut self,
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
    ) {
        if let Some(active) = self.active_goal.as_mut() {
            if let ActionGoalKind::Waypoint {
                dx_local: dx,
                dy_local: dy,
                dyaw_local: dyaw,
                ..
            } = &mut active.kind
            {
                *dx = dx_local;
                *dy = dy_local;
                *dyaw = dyaw_local;
                self.goal_remaining_xy_m = dx_local.hypot(dy_local);
                self.goal_remaining_yaw_rad = dyaw_local;
            }
        }
    }

    /// Updates the live local cargo pose / toggle for an active `Pickup` goal.
    pub fn update_active_pickup_goal(&mut self, goal: PickupGoal) {
        if let Some(active) = self.active_goal.as_mut() {
            if let ActionGoalKind::Pickup(current) = &mut active.kind {
                *current = goal;
            }
        }
    }

    /// Exports the fixed-schema System 1.5 state summary (`goose-v3-sys15-v1`, 23 top-level keys +
    /// 4 `terrain_summary` keys, strictly omitting raw 18-D `targets_rad`).
    #[must_use]
    pub fn export_system15_state(&self) -> System15State {
        let s15 = &self.system15_sensors;
        System15State {
            schema_version: SYSTEM15_SCHEMA_VERSION.to_owned(),
            tick_seq: self.tick_count,
            sim_time_s: self.sim_time_s,
            wall_ts_ms: self.wall_ts_ms,
            goal_id: self
                .active_goal
                .as_ref()
                .map(|g| g.goal_id.clone())
                .or_else(|| self.last_goal_id.clone()),
            goal_status: self.goal_status,
            active_skill: self.active_skill.clone(),
            policy_mode: self.last_routed_mode.as_str().to_owned(),
            derate_level: self.derate_level,
            up_z: self.last_up_z,
            com_height_m: s15.com_height_m,
            vel_body_mps: s15.vel_body_mps,
            foot_contact: self.last_foot_contact,
            terrain_summary: self.last_terrain_summary,
            all_safe: self.last_all_safe,
            hb_force_n: s15.hb_force_n,
            max_thermal: s15.max_thermal,
            positive_power_w: s15.positive_power_w,
            rom_ok: self.last_rom_ok,
            self_pen_ok: s15.self_pen_ok,
            fall_streak_ticks: self.fall_ticks,
            lease_remaining_s: self.lease.remaining_s(self.sim_time_s),
            hold_reason: self.hold_reason.clone(),
        }
    }

    /// Exports [`Self::export_system15_state`] as deterministic key-ordered JSON (`goose-v3-sys15-v1`).
    pub fn export_system15_state_json(&self) -> Result<String, serde_json::Error> {
        self.export_system15_state().to_json_string()
    }

    /// Steps the cerebellum in 3C direct velocity mode (`vx`, `vy`, `vyaw`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_velocity(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
        mode_override: Option<GooseMode>,
    ) -> Result<([f32; V3_NUM_JOINTS], V3Telemetry, [f32; V3_OBS_DIM]), RobotError> {
        let refresh = self.auto_refresh_lease_on_step && !self.safe_hold_active;
        self.step_internal(
            sensors,
            extero_valid,
            height_scan,
            vx,
            vy,
            vyaw,
            target_com_height,
            upper_6dof,
            reserved_jump,
            mode_override,
            V3ControlMode::Velocity3C,
            None,
            refresh,
        )
    }

    /// Steps a named skill slot in the N-skill [`SkillRegistry`] (e.g. `"pickup"`, `"jump"`, or custom)
    /// without mutating the 3-way `obs[267:270]` ABI slice while preserving `"standup"` preemption.
    #[allow(clippy::too_many_arguments)]
    pub fn step_skill(
        &mut self,
        skill_name: &str,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
        mode_override: Option<GooseMode>,
    ) -> Result<([f32; V3_NUM_JOINTS], V3Telemetry, [f32; V3_OBS_DIM]), RobotError> {
        let refresh = self.auto_refresh_lease_on_step && !self.safe_hold_active;
        self.step_internal(
            sensors,
            extero_valid,
            height_scan,
            vx,
            vy,
            vyaw,
            target_com_height,
            upper_6dof,
            reserved_jump,
            mode_override,
            V3ControlMode::Velocity3C,
            Some(skill_name),
            refresh,
        )
    }

    /// Steps the cerebellum in RUA closed-loop local waypoint/yaw mode.
    #[allow(clippy::too_many_arguments)]
    pub fn step_rua_waypoint(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
    ) -> Result<([f32; V3_NUM_JOINTS], V3Telemetry, [f32; V3_OBS_DIM]), RobotError> {
        let refresh = self.auto_refresh_lease_on_step && !self.safe_hold_active;
        self.step_rua_waypoint_inner(
            sensors,
            extero_valid,
            height_scan,
            dx_local,
            dy_local,
            dyaw_local,
            target_com_height,
            upper_6dof,
            reserved_jump,
            refresh,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_rua_waypoint_inner(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
        refresh_lease: bool,
    ) -> Result<([f32; V3_NUM_JOINTS], V3Telemetry, [f32; V3_OBS_DIM]), RobotError> {
        let lin_err = dx_local.hypot(dy_local);
        let arrived = lin_err < self.safety.rua_arrival_tol_m
            && dyaw_local.abs() < self.safety.rua_yaw_tol_rad;
        let (vx, vy, vyaw, mode) = if arrived {
            (0.0, 0.0, 0.0, Some(GooseMode::Stand))
        } else {
            let [kx, ky, kyaw] = self.safety.rua_waypoint_gains;
            let [mx, my, myaw] = self.safety.rua_max_vel;
            (
                (kx * dx_local).clamp(-mx, mx),
                (ky * dy_local).clamp(-my, my),
                (kyaw * dyaw_local).clamp(-myaw, myaw),
                Some(GooseMode::Locomotion),
            )
        };
        self.goal_remaining_xy_m = lin_err;
        self.goal_remaining_yaw_rad = dyaw_local;
        let result = self.step_internal(
            sensors,
            extero_valid,
            height_scan,
            vx,
            vy,
            vyaw,
            target_com_height,
            upper_6dof,
            reserved_jump,
            mode,
            V3ControlMode::RuaWaypoint,
            Some(SKILL_LOCOMOTION),
            refresh_lease,
        )?;
        if arrived
            && self.goal_status == ActionGoalStatus::Active
            && matches!(
                self.active_goal.as_ref().map(|g| &g.kind),
                Some(ActionGoalKind::Waypoint { .. })
            )
        {
            self.active_goal = None;
            self.goal_status = ActionGoalStatus::Succeeded;
        }
        Ok(result)
    }

    /// Backward-compatible alias for [`Self::step_rua_waypoint`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_waypoint(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
    ) -> Result<([f32; V3_NUM_JOINTS], V3Telemetry, [f32; V3_OBS_DIM]), RobotError> {
        self.step_rua_waypoint(
            sensors,
            extero_valid,
            height_scan,
            dx_local,
            dy_local,
            dyaw_local,
            target_com_height,
            upper_6dof,
            reserved_jump,
        )
    }

    /// Translates a high-level [`PickupGoal`] via [`PickupGoalAdapter`] and dispatches one 50 Hz
    /// tick to the `"pickup"` skill (falling back safely to neutral hold if unmounted, and still
    /// honoring `"standup"` preemption).
    pub fn step_pickup_goal(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        goal: &PickupGoal,
        state: &PickupStateInput,
    ) -> Result<
        (
            [f32; V3_NUM_JOINTS],
            V3Telemetry,
            [f32; V3_OBS_DIM],
            PickupCommandOutput,
        ),
        RobotError,
    > {
        let refresh = self.auto_refresh_lease_on_step && !self.safe_hold_active;
        self.step_pickup_goal_inner(sensors, extero_valid, height_scan, goal, state, refresh)
    }

    fn step_pickup_goal_inner(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        goal: &PickupGoal,
        state: &PickupStateInput,
        refresh_lease: bool,
    ) -> Result<
        (
            [f32; V3_NUM_JOINTS],
            V3Telemetry,
            [f32; V3_OBS_DIM],
            PickupCommandOutput,
        ),
        RobotError,
    > {
        let out = self.pickup_adapter.step(goal, state);
        self.last_pickup_phase = Some(out.phase);
        self.goal_remaining_xy_m = out.remaining_xy_m;
        self.goal_remaining_yaw_rad = out.remaining_yaw_rad;

        let (targets, telemetry, obs) = self.step_internal(
            sensors,
            extero_valid,
            height_scan,
            out.command.vx,
            out.command.vy,
            out.command.vyaw,
            Some(out.command.target_com_height),
            out.command.upper_6dof,
            out.command.reserved_jump,
            Some(out.command.mode),
            V3ControlMode::PickupGoal,
            Some(SKILL_PICKUP),
            refresh_lease,
        )?;
        Ok((targets, telemetry, obs, out))
    }

    /// Executes one 50 Hz tick of the currently active asynchronous [`ActionGoalRequest`].
    ///
    /// Pass `refresh_lease = true` on ticks where a fresh System 1.5 / System 2 heartbeat arrived,
    /// and `false` on intermediate 50 Hz ticks so the command lease watchdog automatically
    /// transitions to `SAFE_HOLD` (`hold_reason = "cmd_lease_expired"`) if the upper layer stalls
    /// past `cmd_lease_timeout_s`.
    pub fn step_active_goal(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        pickup_state: Option<&PickupStateInput>,
        refresh_lease: bool,
    ) -> Result<
        (
            [f32; V3_NUM_JOINTS],
            V3Telemetry,
            [f32; V3_OBS_DIM],
            ActionGoalFeedback,
        ),
        RobotError,
    > {
        let Some(goal_snapshot) = self.active_goal.clone() else {
            // When idle with no active goal, do not spuriously trip cmd_lease_expired.
            let (targets, tel, obs) = self.step_internal(
                sensors,
                extero_valid,
                height_scan,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Stand),
                if self.safe_hold_active {
                    V3ControlMode::SafeHold
                } else {
                    V3ControlMode::Velocity3C
                },
                None,
                !self.safe_hold_active,
            )?;
            return Ok((targets, tel, obs, self.get_feedback()));
        };

        let (targets, tel, obs) = match &goal_snapshot.kind {
            ActionGoalKind::Waypoint {
                dx_local,
                dy_local,
                dyaw_local,
                target_com_height,
                upper_6dof,
            } => self.step_rua_waypoint_inner(
                sensors,
                extero_valid,
                height_scan,
                *dx_local,
                *dy_local,
                *dyaw_local,
                *target_com_height,
                *upper_6dof,
                0.0,
                refresh_lease,
            )?,
            ActionGoalKind::Velocity {
                vx,
                vy,
                vyaw,
                target_com_height,
                upper_6dof,
                duration_s,
            } => {
                let res = self.step_internal(
                    sensors,
                    extero_valid,
                    height_scan,
                    *vx,
                    *vy,
                    *vyaw,
                    *target_com_height,
                    *upper_6dof,
                    0.0,
                    None,
                    V3ControlMode::Velocity3C,
                    Some(goal_snapshot.skill.as_str()),
                    refresh_lease,
                )?;
                if let Some(dur) = duration_s {
                    let elapsed = (self.sim_time_s - goal_snapshot.start_sim_time_s).max(0.0);
                    if elapsed >= *dur - 1.0e-9 && self.goal_status == ActionGoalStatus::Active {
                        self.active_goal = None;
                        self.goal_status = ActionGoalStatus::Succeeded;
                    }
                }
                res
            }
            ActionGoalKind::Pickup(pickup_goal) => {
                let default_ps = PickupStateInput {
                    com_height_m: self.system15_sensors.com_height_m,
                    ..PickupStateInput::default()
                };
                let ps = pickup_state.unwrap_or(&default_ps);
                let (t, tel, o, out) = self.step_pickup_goal_inner(
                    sensors,
                    extero_valid,
                    height_scan,
                    pickup_goal,
                    ps,
                    refresh_lease,
                )?;
                if self.goal_status == ActionGoalStatus::Active {
                    let succeeded = match pickup_goal.operation {
                        PickupOperation::Pick => out.phase == PickupPhase::Lifted,
                        PickupOperation::Place => out.phase == PickupPhase::Placed,
                        PickupOperation::StandOnly => out.done,
                    };
                    if succeeded {
                        self.active_goal = None;
                        self.goal_status = ActionGoalStatus::Succeeded;
                    }
                }
                (t, tel, o)
            }
            ActionGoalKind::Standup => {
                let res = self.step_internal(
                    sensors,
                    extero_valid,
                    height_scan,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    [0.0; 6],
                    0.0,
                    Some(GooseMode::Standup),
                    V3ControlMode::Velocity3C,
                    Some(SKILL_STANDUP),
                    refresh_lease,
                )?;
                if !self.standup_active && self.goal_status == ActionGoalStatus::Active {
                    self.active_goal = None;
                    self.goal_status = ActionGoalStatus::Succeeded;
                }
                res
            }
            ActionGoalKind::Skill {
                vx,
                vy,
                vyaw,
                target_com_height,
                upper_6dof,
                reserved_jump,
                duration_s,
            } => {
                let res = self.step_internal(
                    sensors,
                    extero_valid,
                    height_scan,
                    *vx,
                    *vy,
                    *vyaw,
                    *target_com_height,
                    *upper_6dof,
                    *reserved_jump,
                    None,
                    V3ControlMode::Velocity3C,
                    Some(goal_snapshot.skill.as_str()),
                    refresh_lease,
                )?;
                if let Some(dur) = duration_s {
                    let elapsed = (self.sim_time_s - goal_snapshot.start_sim_time_s).max(0.0);
                    if elapsed >= *dur - 1.0e-9 && self.goal_status == ActionGoalStatus::Active {
                        self.active_goal = None;
                        self.goal_status = ActionGoalStatus::Succeeded;
                    }
                }
                res
            }
        };

        if self.goal_status == ActionGoalStatus::Active {
            self.goal_elapsed_s = (self.sim_time_s - goal_snapshot.start_sim_time_s).max(0.0);
            if let Some(timeout_s) = goal_snapshot.timeout_s {
                if self.goal_elapsed_s >= timeout_s - 1.0e-9 {
                    self.cancel_and_hold("goal_timeout");
                }
            }
        } else {
            self.goal_elapsed_s = (self.sim_time_s - goal_snapshot.start_sim_time_s).max(0.0);
        }

        let feedback = self.get_feedback();
        Ok((targets, tel, obs, feedback))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_internal(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
        mode_override: Option<GooseMode>,
        control_mode: V3ControlMode,
        requested_skill: Option<&str>,
        refresh_lease: bool,
    ) -> Result<([f32; V3_NUM_JOINTS], V3Telemetry, [f32; V3_OBS_DIM]), RobotError> {
        let up_z = sensors.up_z;
        if !up_z.is_finite() {
            return Err(RobotError::NonFinite("GooseSensorInput.up_z"));
        }

        // 0-indexed `sim_time_s` matching Python `abi.py` (`tick 1 -> 0.00 s`, `tick 2 -> 0.02 s`).
        let next_tick = self.tick_count + 1;
        let next_sim_time_s = self
            .system15_sensors
            .sim_time_s_override
            .unwrap_or((self.tick_count as f64) * V3_POLICY_DT);
        let next_wall_ts_ms = self
            .system15_sensors
            .wall_ts_ms_override
            .map(|t| t.max(self.wall_ts_ms))
            .unwrap_or_else(|| monotonic_wall_ts_ms(self.wall_ts_ms));

        let cmd_ts = self.pending_cmd_sim_time_s.take();
        if let Some(producer_t) = cmd_ts {
            if !self.lease.refresh_checked(next_sim_time_s, producer_t)
                && !self.standup_active
                && !self.safe_hold_active
            {
                self.cancel_and_hold(HOLD_REASON_CMD_LEASE_EXPIRED);
            }
        } else if refresh_lease {
            self.lease.refresh(next_sim_time_s);
        } else if !self.standup_active && self.lease.check_expired(next_sim_time_s) {
            if !self.safe_hold_active {
                self.cancel_and_hold(HOLD_REASON_CMD_LEASE_EXPIRED);
            }
        }

        // Auto-StandUp state machine (strict highest preemption priority).
        if self.auto_standup_enabled {
            if !self.standup_active {
                if mode_override != Some(GooseMode::Standup) {
                    if up_z < self.safety.auto_standup_up_z_threshold {
                        self.fall_ticks += 1;
                        if self.fall_ticks >= self.safety.auto_standup_trigger_ticks {
                            self.standup_active = true;
                            self.standup_settled_ticks = 0;
                        }
                    } else {
                        self.fall_ticks = 0;
                    }
                }
            } else if up_z >= self.safety.standup_recovery_up_z {
                self.standup_settled_ticks += 1;
                if self.standup_settled_ticks >= self.safety.standup_settle_ticks {
                    self.standup_active = false;
                    self.fall_ticks = 0;
                    self.standup_settled_ticks = 0;
                }
            } else {
                self.standup_settled_ticks = 0;
            }
        }

        let standup_forced = self.standup_active || mode_override == Some(GooseMode::Standup);
        if standup_forced {
            self.preempt_active_goal_by_standup();
        }

        let hold_enforced =
            !standup_forced && (self.safe_hold_active || self.derate_level == DerateLevel::Hold);
        let vel_scale = self.derate_level.velocity_scale();
        let (eff_vx, eff_vy, eff_vyaw) = if standup_forced || hold_enforced {
            (0.0, 0.0, 0.0)
        } else {
            (vx * vel_scale, vy * vel_scale, vyaw * vel_scale)
        };

        let effective_control_mode = if hold_enforced {
            V3ControlMode::SafeHold
        } else {
            control_mode
        };

        let effective_mode = if standup_forced {
            GooseMode::Standup
        } else if hold_enforced {
            GooseMode::Stand
        } else if let Some(explicit) = mode_override {
            explicit
        } else if eff_vx.abs() > 0.02 || eff_vy.abs() > 0.02 || eff_vyaw.abs() > 0.03 {
            GooseMode::Locomotion
        } else {
            GooseMode::Stand
        };

        let clamped_height = target_com_height
            .unwrap_or(self.safety.nominal_com_height_m)
            .clamp(self.safety.min_com_height_m, self.safety.max_com_height_m);

        let cmd = if effective_mode == GooseMode::Standup {
            GooseCommand {
                vx: 0.0,
                vy: 0.0,
                vyaw: 0.0,
                target_com_height: self.safety.nominal_com_height_m,
                upper_6dof: [0.0; 6],
                reserved_jump: 0.0,
                mode: GooseMode::Standup,
            }
        } else if hold_enforced {
            GooseCommand {
                vx: 0.0,
                vy: 0.0,
                vyaw: 0.0,
                target_com_height: self.safety.nominal_com_height_m,
                upper_6dof: [0.0; 6],
                reserved_jump: 0.0,
                mode: GooseMode::Stand,
            }
        } else {
            GooseCommand {
                vx: eff_vx,
                vy: eff_vy,
                vyaw: eff_vyaw,
                target_com_height: clamped_height,
                upper_6dof,
                reserved_jump,
                mode: effective_mode,
            }
        };

        let gait_clock = if effective_mode == GooseMode::Locomotion && self.phase_hz > 0.0 {
            let (s, c) = self.phase.sin_cos();
            [s, c]
        } else {
            V3_NON_CYCLIC_CLOCK
        };

        let frame = build_v3_proprio_frame(
            sensors.proj_grav,
            sensors.ang_vel_body,
            &sensors.qpos,
            &self.neutral,
            &sensors.qvel,
            &self.prev_encoded,
            gait_clock,
            sensors.foot_contact,
        );
        if self.tick_count == 0 {
            self.history = [frame; V3_HISTORY_LEN];
        } else {
            self.history.copy_within(1..V3_HISTORY_LEN, 0);
            self.history[V3_HISTORY_LEN - 1] = frame;
        }

        let eff_extero = if extero_valid > 0.5 { 1.0 } else { 0.0 };
        let cmd_arr = cmd.to_array();
        let obs = assemble_v3_observation(&self.history, &cmd_arr, eff_extero, height_scan);

        // N-skill routing: StandUp ALWAYS takes strict precedence; otherwise dispatch requested
        // skill (e.g. "pickup", "jump", custom) or default "locomotion" without mutating obs[267:270].
        let desired_skill = if effective_mode == GooseMode::Standup {
            SKILL_STANDUP
        } else if hold_enforced {
            SKILL_LOCOMOTION
        } else {
            requested_skill.unwrap_or(SKILL_LOCOMOTION)
        };

        let (mut raw_targets, effective_slot, effective_skill) =
            self.skills
                .predict_or_neutral(desired_skill, &obs, &self.neutral)?;

        if let Some(prev) = self.prev_skill.as_deref() {
            if prev != effective_skill
                && effective_mode != GooseMode::Standup
                && self.blend_ticks > 0
            {
                self.blend_remaining = self.blend_ticks;
            }
        }
        self.prev_skill = Some(effective_skill.clone());
        self.active_slot = effective_slot;
        self.active_skill = effective_skill.clone();
        self.last_routed_mode = effective_mode;

        let eff_max_delta = self.effective_max_target_delta_rad();
        let eff_blend_delta = (self.max_blend_delta_rad * self.derate_level.scale()).max(0.02);

        if self.blend_remaining > 0 && self.blend_ticks > 0 && effective_mode != GooseMode::Standup
        {
            let elapsed = self.blend_ticks.saturating_sub(self.blend_remaining) + 1;
            let alpha = (elapsed as f32 / (self.blend_ticks as f32)).clamp(0.0, 1.0);
            for (i, raw_i) in raw_targets.iter_mut().enumerate() {
                let blended = (1.0 - alpha) * self.last_targets[i] + alpha * (*raw_i);
                let step =
                    (blended - self.last_targets[i]).clamp(-eff_blend_delta, eff_blend_delta);
                *raw_i = self.last_targets[i] + step;
            }
            self.blend_remaining -= 1;
        }

        // Enforce hardware ROM limits, derated non-standup slew limit, and strict quiet-beak gate.
        let mut final_targets = [0.0_f32; V3_NUM_JOINTS];
        for (i, target_slot) in final_targets.iter_mut().enumerate() {
            let mut val = raw_targets[i];
            if !val.is_finite() {
                return Err(RobotError::NonFinite("GooseDualPolicyController target"));
            }
            val = val
                .clamp(self.targets_codec.lower[i], self.targets_codec.upper[i])
                .clamp(self.targets_codec.hard_lo[i], self.targets_codec.hard_hi[i]);
            if effective_mode != GooseMode::Standup {
                let delta = (val - self.last_targets[i]).clamp(-eff_max_delta, eff_max_delta);
                val = self.last_targets[i] + delta;
            }
            *target_slot = val;
        }

        let beak_cmd = cmd_arr[V3_BEAK_CMD_INDEX];
        if beak_cmd == 0.0 {
            final_targets[V3_BEAK_AXIS] = 0.0;
        } else {
            final_targets[V3_BEAK_AXIS] =
                final_targets[V3_BEAK_AXIS].clamp(V3_BEAK_MIN_RAD, V3_BEAK_MAX_RAD);
        }

        // Compute applied target step consistently AFTER beak zeroing, while exempting
        // intentional quiet-beak snap-to-zero (`beak_cmd: <0 -> 0.0`) from non-beak slew abort.
        let quiet_beak_release =
            beak_cmd == 0.0 && self.last_targets[V3_BEAK_AXIS].abs() > eff_max_delta;
        let mut max_step = 0.0_f32;
        let mut max_non_beak_step = 0.0_f32;
        for i in 0..V3_NUM_JOINTS {
            let d = (final_targets[i] - self.last_targets[i]).abs();
            if d > max_step {
                max_step = d;
            }
            if i != V3_BEAK_AXIS && d > max_non_beak_step {
                max_non_beak_step = d;
            }
        }

        // Check measured `sensors.qpos` against hardware hard stops (fixing post-clamp tautology).
        let rom_tol = if effective_mode == GooseMode::Standup {
            self.safety.kipup_passive_rom_tol
        } else {
            self.safety.post_stand_all18_rom_tol
        };
        let mut max_rom_excess = 0.0_f32;
        for i in 0..V3_NUM_JOINTS {
            let q = sensors.qpos[i];
            if !q.is_finite() {
                return Err(RobotError::NonFinite("GooseSensorInput.qpos"));
            }
            let below = (self.targets_codec.hard_lo[i] - q).max(0.0);
            let above = (q - self.targets_codec.hard_hi[i]).max(0.0);
            max_rom_excess = max_rom_excess.max(below.max(above));
        }
        let rom_ok = max_rom_excess <= rom_tol;

        if self.system15_sensors.hb_force_n >= self.safety.head_beak_sustained_force_n {
            self.hb_high_streak += 1;
        } else {
            self.hb_high_streak = 0;
        }
        let head_beak_ok =
            (self.hb_high_streak * V3_SUBSTEPS) < self.safety.head_beak_sustained_substeps;

        let beak_quiet = beak_cmd != 0.0 || final_targets[V3_BEAK_AXIS] == 0.0;
        let checked_step = if quiet_beak_release {
            max_non_beak_step
        } else {
            max_step
        };
        let smoothness_ok =
            effective_mode == GooseMode::Standup || checked_step <= eff_max_delta + 1.0e-5;
        let power_ok =
            self.system15_sensors.positive_power_w <= self.safety.max_positive_mech_power_w + 1e-3;
        let thermal_ok =
            self.system15_sensors.max_thermal <= self.safety.thermal_limit_threshold + 1e-6;
        let self_pen_ok = self.system15_sensors.self_pen_ok;
        let all_safe = beak_quiet
            && smoothness_ok
            && rom_ok
            && power_ok
            && thermal_ok
            && self_pen_ok
            && head_beak_ok;

        if !all_safe
            && self.goal_status == ActionGoalStatus::Active
            && effective_mode != GooseMode::Standup
            && self.fall_ticks == 0
            && up_z >= 0.80
        {
            self.active_goal = None;
            self.goal_status = ActionGoalStatus::AbortedSafety;
            self.hold_reason = Some("aborted_safety".to_owned());
        }

        // Advance gait phase ONLY during active cyclic locomotion (paused in Stand/Standup/NeutralHold).
        if effective_mode == GooseMode::Locomotion
            && self.phase_hz > 0.0
            && effective_slot != V3PolicySlot::NeutralHold
        {
            self.phase = (self.phase
                + std::f32::consts::TAU * self.phase_hz * (V3_POLICY_DT as f32))
                .rem_euclid(std::f32::consts::TAU);
        }

        self.last_targets = final_targets;
        self.prev_encoded = self.targets_codec.encode(&final_targets);
        self.tick_count = next_tick;
        self.sim_time_s = next_sim_time_s;
        self.wall_ts_ms = next_wall_ts_ms;
        self.last_up_z = up_z;
        self.last_foot_contact = [sensors.foot_contact[0] > 0.5, sensors.foot_contact[1] > 0.5];
        self.last_terrain_summary = distill_terrain_summary(height_scan, eff_extero);
        self.last_rom_ok = rom_ok;
        self.last_all_safe = all_safe;

        let lease_remaining_s = self.lease.remaining_s(self.sim_time_s);

        let telemetry = V3Telemetry {
            tick: self.tick_count,
            tick_seq: self.tick_count,
            sim_time_s: self.sim_time_s,
            wall_ts_ms: self.wall_ts_ms,
            policy_mode: effective_mode,
            active_policy: effective_slot,
            active_skill: effective_skill,
            control_mode: effective_control_mode,
            derate_level: self.derate_level,
            goal_status: self.goal_status,
            hold_reason: self.hold_reason.clone(),
            lease_remaining_s,
            auto_standup_active: self.standup_active,
            cmd_vx: cmd.vx,
            cmd_vy: cmd.vy,
            cmd_vyaw: cmd.vyaw,
            target_com_height: cmd.target_com_height,
            extero_valid: eff_extero,
            up_z,
            beak_target_rad: final_targets[V3_BEAK_AXIS],
            beak_quiet,
            max_target_step_rad: max_step,
            max_rom_excess_rad: max_rom_excess,
            smoothness_ok,
            rom_ok,
            head_beak_ok,
            all_safe,
            blend_remaining: self.blend_remaining,
            standup_loaded: self.has_standup_policy(),
            locomotion_loaded: self.has_locomotion_policy(),
            pickup_loaded: self.has_pickup_policy(),
            jump_loaded: self.has_jump_policy(),
            pickup_phase: self.last_pickup_phase,
        };

        Ok((final_targets, telemetry, obs))
    }
}

/// Unique temporary directory helper for unit tests.
#[cfg(test)]
fn unique_test_dir(prefix: &str) -> PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goose::contract::{
        V3_COMMAND_START, V3_EXTERO_VALID_INDEX, V3_HEIGHT_SCAN_START, v3_stand_pose,
    };
    use crate::goose::outer_protocol::{
        PickupCargoKind, SYSTEM15_TERRAIN_SUMMARY_KEYS, SYSTEM15_TOP_LEVEL_KEYS,
    };

    #[test]
    fn pickup_goal_step_and_aborted_safety_and_phase_pause_in_stand() {
        let mut ctrl =
            GooseDualPolicyController::new(V3SafetyConfig::default(), false).expect("ctrl");
        ctrl.register_skill(
            SKILL_PICKUP,
            Box::new(ConstantV3Actor::new("pu", v3_stand_pose(0.18).expect("p")).expect("a")),
        );
        let sensors = GooseSensorInput::default();

        // In Stand mode, gait_clock stays non-cyclic [0.0, 1.0] and phase stays paused.
        let (_, _, obs_stand1) = ctrl
            .step_velocity(
                &sensors,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Stand),
            )
            .expect("stand 1");
        let (_, _, obs_stand2) = ctrl
            .step_velocity(
                &sensors,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Stand),
            )
            .expect("stand 2");
        let newest = (V3_HISTORY_LEN - 1) * V3_PROPRIO_FRAME_DIM;
        assert_eq!(&obs_stand1[newest + 60..newest + 62], &[0.0, 1.0]);
        assert_eq!(&obs_stand2[newest + 60..newest + 62], &[0.0, 1.0]);

        // PickupGoalAdapter dispatches to "pickup" skill cleanly.
        let goal = PickupGoal {
            x_local: 0.85,
            y_local: 0.0,
            z_local: 0.04,
            yaw_local: 0.0,
            operation: PickupOperation::Pick,
            cargo_kind: PickupCargoKind::Red,
            grasp_toggle: true,
        };
        let (_, tel_pu, _, pu_out) = ctrl
            .step_pickup_goal(&sensors, 1.0, None, &goal, &PickupStateInput::default())
            .expect("pickup step");
        assert_eq!(tel_pu.active_policy, V3PolicySlot::Pickup);
        assert_eq!(tel_pu.active_skill, "pickup");
        assert_eq!(tel_pu.control_mode, V3ControlMode::PickupGoal);
        assert_eq!(pu_out.phase, PickupPhase::Approaching);
        assert_eq!(tel_pu.pickup_phase, Some(PickupPhase::Approaching));

        // Active goal aborts with ABORTED_SAFETY when measured qpos violates hardware ROM.
        let _ = ctrl
            .send_goal(ActionGoalRequest::waypoint(
                Some("wp-rom".to_owned()),
                1.0,
                0.0,
                0.0,
            ))
            .expect("send wp-rom");
        let mut bad_q = sensors;
        bad_q.qpos[9] = 2.05; // > 1.99 hard_hi
        let (_, tel_abort, _, fb_abort) = ctrl
            .step_active_goal(&bad_q, 1.0, None, None, true)
            .expect("rom abort step");
        assert!(!tel_abort.rom_ok);
        assert!(!tel_abort.all_safe);
        assert_eq!(fb_abort.status, ActionGoalStatus::AbortedSafety);
        assert_eq!(fb_abort.hold_reason.as_deref(), Some("aborted_safety"));
    }

    #[test]
    fn arch_review_p0_p1_p2_invariants_beak_release_safe_hold_lock_stale_cmd_and_hb() {
        let mut ctrl =
            GooseDualPolicyController::new(V3SafetyConfig::default(), true).expect("ctrl");

        // P2: SkillRegistry rejects empty/whitespace skill names.
        let mut reg = SkillRegistry::new();
        assert!(
            reg.try_register(
                "   ",
                Box::new(ConstantV3Actor::new("a", [0.0; 18]).expect("c"))
            )
            .is_err()
        );

        let mut open_beak_pose = v3_stand_pose(0.0).expect("pose");
        open_beak_pose[V3_BEAK_AXIS] = -0.62;
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("beak_actor", open_beak_pose).expect("a"),
        )));
        ctrl.set_blend_policy(0, 0.15);

        let sensors = GooseSensorInput::default();

        // P2: 0-indexed sim_time_s (tick 1 -> 0.00 s, tick 2 -> 0.02 s).
        // P0 #2: Active beak -> quiet beak (0.0) must NOT trip smoothness_ok=false or ABORTED_SAFETY.
        let _ = ctrl
            .send_goal(ActionGoalRequest::velocity(
                Some("beak-rel".to_owned()),
                0.0,
                0.0,
                0.0,
                None,
            ))
            .expect("send goal");
        // Drive beak open over several ticks with active beak_cmd = -0.62.
        for i in 0..6 {
            let (_, tel, _) = ctrl
                .step_velocity(
                    &sensors,
                    1.0,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    [0.0, 0.0, 0.0, 0.0, 0.0, -0.62],
                    0.0,
                    Some(GooseMode::Stand),
                )
                .expect("open beak tick");
            if i == 0 {
                assert_eq!(tel.tick, 1);
                assert!((tel.sim_time_s - 0.0).abs() < 1e-9);
            } else if i == 1 {
                assert_eq!(tel.tick, 2);
                assert!((tel.sim_time_s - V3_POLICY_DT).abs() < 1e-9);
            }
        }
        assert!(ctrl.last_targets()[V3_BEAK_AXIS] < -0.50);

        // Now drop beak_cmd to 0.0 (quiet beak release): targets[5] == 0.0, smoothness_ok == true,
        // all_safe == true, and active goal stays ACTIVE (no false ABORTED_SAFETY).
        let (t_rel, tel_rel, _) = ctrl
            .step_velocity(
                &sensors,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Stand),
            )
            .expect("quiet release");
        assert_eq!(t_rel[V3_BEAK_AXIS], 0.0);
        assert!(tel_rel.beak_quiet);
        assert!(tel_rel.smoothness_ok);
        assert!(tel_rel.all_safe);
        assert_eq!(ctrl.get_feedback().status, ActionGoalStatus::Active);

        // P1.1: SAFE_HOLD lock cannot be bypassed by set_derate_level(Normal) or send_goal(Standup).
        let fb_hold = ctrl.cancel_and_hold("manual_abort");
        assert_eq!(fb_hold.status, ActionGoalStatus::SafeHold);
        ctrl.set_derate_level(DerateLevel::Normal);
        assert!(ctrl.is_safe_hold());
        assert_eq!(ctrl.derate_level(), DerateLevel::Hold);
        assert!((ctrl.effective_max_target_delta_rad() - 0.02).abs() < 1e-6);

        let fb_su_rej = ctrl
            .send_goal(ActionGoalRequest::standup(Some(
                "su-during-hold".to_owned(),
            )))
            .expect("send standup during hold");
        assert_eq!(fb_su_rej.status, ActionGoalStatus::SafeHold);
        assert_eq!(fb_su_rej.hold_reason.as_deref(), Some("manual_abort"));
        assert!(!ctrl.is_standup_active());

        // P1.1: cancel_and_hold during active standup never leaves goal_status == Active.
        ctrl.clear_hold();
        let _ = ctrl
            .send_goal(ActionGoalRequest::standup(Some("su-live".to_owned())))
            .expect("send standup");
        assert!(ctrl.is_standup_active());
        let fb_ch_su = ctrl.cancel_and_hold("hold_in_standup");
        assert_ne!(fb_ch_su.status, ActionGoalStatus::Active);
        assert_eq!(fb_ch_su.hold_reason.as_deref(), Some("hold_in_standup"));

        // P1.4: Stale cmd_sim_time_s (> 0.5 s old) trips SAFE_HOLD("cmd_lease_expired").
        ctrl.reset();
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("loco", [0.0; 18]).expect("l"),
        )));
        for _ in 0..40 {
            let _ = ctrl
                .step_velocity(
                    &sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None,
                )
                .expect("advance clock");
        }
        assert!(ctrl.sim_time_s() >= 0.70);
        ctrl.set_next_cmd_sim_time_s(Some(0.05));
        let (_, tel_stale, _) = ctrl
            .step_velocity(
                &sensors, 1.0, None, 0.4, 0.0, 0.0, None, [0.0; 6], 0.0, None,
            )
            .expect("stale cmd step");
        assert_eq!(tel_stale.goal_status, ActionGoalStatus::SafeHold);
        assert_eq!(tel_stale.hold_reason.as_deref(), Some("cmd_lease_expired"));
        assert_eq!(tel_stale.cmd_vx, 0.0);

        // P1.2: Sustained head/beak force >= 5.0 N for >= 5 substeps (3 ticks @ 50 Hz) sets head_beak_ok=false.
        ctrl.clear_hold();
        ctrl.update_system15_sensors(V3System15Sensors {
            hb_force_n: 8.0,
            ..V3System15Sensors::default()
        });
        let mut hb_tripped = false;
        for _ in 0..3 {
            let (_, tel_hb, _) = ctrl
                .step_velocity(
                    &sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None,
                )
                .expect("hb tick");
            if !tel_hb.head_beak_ok {
                assert!(!tel_hb.all_safe);
                hb_tripped = true;
            }
        }
        assert!(
            hb_tripped,
            "sustained hb_force_n >= 5 N must trip head_beak_ok=false"
        );
    }

    #[test]
    fn registry_handles_empty_dir_discovers_n_skills_and_verifies_receipts() {
        let dir = unique_test_dir("goose_v3_registry_test");
        let empty = GooseV3PolicyRegistry::discover(&dir).expect("empty discovery succeeds");
        assert!(empty.standup.is_none());
        assert!(empty.locomotion.is_none());
        assert!(empty.pickup.is_none());
        assert!(empty.jump.is_none());
        assert!(empty.skills.is_empty());

        let su_dir = dir.join("standup");
        fs::create_dir_all(&su_dir).expect("create standup dir");
        let dummy_onnx = su_dir.join("standup_v3.onnx");
        fs::write(&dummy_onnx, b"dummy-onnx-bytes").expect("write dummy onnx");
        let good_sha = sha256_hex(b"dummy-onnx-bytes");

        let bad_receipt = serde_json::json!({
            "abi_version": 3,
            "actor": "standup_v3.onnx",
            "actor_sha256": "0".repeat(64),
        });
        fs::write(su_dir.join("policy_v3.json"), bad_receipt.to_string()).expect("write receipt");
        assert!(GooseV3PolicyRegistry::discover(&dir).is_err());

        let good_receipt = serde_json::json!({
            "abi_version": 3,
            "actor": "standup_v3.onnx",
            "actor_sha256": good_sha,
            "actor_contract": { "action_gain": 0.45, "knee_bend_rad": 0.0 }
        });
        fs::write(su_dir.join("policy_v3.json"), good_receipt.to_string()).expect("write receipt");

        // Also add optional pickup ONNX without jump ONNX to confirm partial discovery works cleanly.
        let pu_dir = dir.join("pickup");
        fs::create_dir_all(&pu_dir).expect("create pickup dir");
        let pu_onnx = pu_dir.join("pickup_v3.onnx");
        fs::write(&pu_onnx, b"dummy-pickup-onnx").expect("write dummy pickup");

        let reg = GooseV3PolicyRegistry::discover(&dir).expect("valid discovery succeeds");
        let su_spec = reg.standup.as_ref().expect("standup discovered");
        assert_eq!(su_spec.action_gain, Some(0.45));
        assert_eq!(su_spec.knee_bend_rad, Some(0.0));
        assert!(reg.locomotion.is_none());
        assert!(reg.pickup.is_some());
        assert!(reg.jump.is_none());
        assert!(reg.get("pickup").is_some());
        assert!(reg.get("jump").is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_standup_artifact_receipt_passes_if_present() {
        if let Some(root) = find_default_v3_artifacts_root() {
            let reg = GooseV3PolicyRegistry::discover(&root).expect("repo discovery succeeds");
            if let Some(su) = reg.standup {
                assert_eq!(su.sha256.len(), 64);
                assert!(su.policy_json.is_some());
            }
        }
    }

    #[test]
    fn neutral_hold_fallback_and_quiet_beak_invariants() {
        let mut ctrl = GooseDualPolicyController::new(V3SafetyConfig::default(), true)
            .expect("controller builds");
        assert!(!ctrl.has_standup_policy());
        assert!(!ctrl.has_locomotion_policy());
        assert!(!ctrl.has_pickup_policy());
        assert!(!ctrl.has_jump_policy());

        let sensors = GooseSensorInput::default();
        let scan = [-0.25_f32; V3_HEIGHT_SCAN_DIM];
        let (targets, tel, obs) = ctrl
            .step_velocity(
                &sensors,
                1.0,
                Some(&scan),
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                None,
            )
            .expect("step succeeds");

        assert_eq!(tel.policy_mode, GooseMode::Stand);
        assert_eq!(tel.active_policy, V3PolicySlot::NeutralHold);
        assert_eq!(tel.active_skill, "neutral_hold");
        assert_eq!(tel.beak_target_rad, 0.0);
        assert!(tel.beak_quiet);
        assert!(tel.rom_ok);
        assert!(tel.all_safe);
        assert_eq!(targets, [0.0; V3_NUM_JOINTS]);
        assert!((obs[V3_EXTERO_VALID_INDEX] - 1.0).abs() < 1e-6);
        assert!(
            obs[V3_HEIGHT_SCAN_START..]
                .iter()
                .all(|&v| (v - (-0.25)).abs() < 1e-6)
        );
        // Tick-0 cold start tiles frame 0 across all 4 history slots [0..256).
        for slot in 1..V3_HISTORY_LEN {
            let start = slot * V3_PROPRIO_FRAME_DIM;
            assert_eq!(
                &obs[0..V3_PROPRIO_FRAME_DIM],
                &obs[start..start + V3_PROPRIO_FRAME_DIM]
            );
        }

        // Tick 1 shifts FIFO cleanly while preserving frame 0 at oldest slot.
        let mut moved = sensors;
        moved.qpos[0] = 0.12;
        let (_, _, obs1) = ctrl
            .step_velocity(
                &moved,
                1.0,
                Some(&scan),
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                None,
            )
            .expect("second step succeeds");
        assert!((obs1[6] - 0.0).abs() < 1e-6);
        let newest = (V3_HISTORY_LEN - 1) * V3_PROPRIO_FRAME_DIM;
        assert!((obs1[newest + 6] - 0.12).abs() < 1e-6);
    }

    #[test]
    fn rom_ok_checks_measured_qpos_against_hard_stops_not_clamped_targets() {
        let mut ctrl =
            GooseDualPolicyController::new(V3SafetyConfig::default(), false).expect("ctrl");
        let mut bad_qpos = GooseSensorInput::default();
        // Exceed right_knee_pitch hard_hi (1.99 rad) by 0.01 rad (> 0.001 post_stand tol).
        bad_qpos.qpos[9] = 2.00;
        let (_, tel_bad, _) = ctrl
            .step_velocity(
                &bad_qpos, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None,
            )
            .expect("step runs");
        assert!(!tel_bad.rom_ok);
        assert!(tel_bad.max_rom_excess_rad >= 0.009);
        assert!(!tel_bad.all_safe);

        // Same 0.01 rad passive excess is tolerated during Standup (kipup_passive_rom_tol = 0.025).
        let (_, tel_su, _) = ctrl
            .step_velocity(
                &bad_qpos,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Standup),
            )
            .expect("standup step runs");
        assert!(tel_su.rom_ok);
    }

    #[test]
    fn skill_registry_hot_swaps_n_skills_and_handles_missing_jump_gracefully() {
        let mut ctrl = GooseDualPolicyController::new(V3SafetyConfig::default(), true).expect("c");
        let stand_pose = v3_stand_pose(0.0).expect("stand");
        let pickup_pose = v3_stand_pose(0.20).expect("pickup");
        ctrl.register_skill(
            SKILL_STANDUP,
            Box::new(ConstantV3Actor::new("standup", stand_pose).expect("su")),
        );
        ctrl.register_skill(
            SKILL_PICKUP,
            Box::new(ConstantV3Actor::new("pickup", pickup_pose).expect("pu")),
        );
        assert_eq!(ctrl.registered_skills(), vec!["pickup", "standup"]);
        assert!(ctrl.has_pickup_policy());
        assert!(!ctrl.has_jump_policy());

        let sensors = GooseSensorInput::default();
        // Dispatch pickup skill without mutating 3-way obs[267:270].
        let (_, tel_pu, obs_pu) = ctrl
            .step_skill(
                SKILL_PICKUP,
                &sensors,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Stand),
            )
            .expect("pickup step");
        assert_eq!(tel_pu.active_policy, V3PolicySlot::Pickup);
        assert_eq!(tel_pu.active_skill, "pickup");
        assert!((obs_pu[V3_COMMAND_START + 11] - 1.0).abs() < 1e-6);
        assert_eq!(obs_pu[V3_COMMAND_START + 12], 0.0);
        assert_eq!(obs_pu[V3_COMMAND_START + 13], 0.0);

        // Missing reserved "jump" slot falls back cleanly to neutral_hold without crashing.
        let (_, tel_jump, _) = ctrl
            .step_skill(
                SKILL_JUMP,
                &sensors,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                1.0,
                Some(GooseMode::Stand),
            )
            .expect("missing jump slot falls back cleanly");
        assert_eq!(tel_jump.active_policy, V3PolicySlot::NeutralHold);
        assert_eq!(tel_jump.active_skill, "neutral_hold");

        // Hot-swap jump actor in live -> immediately routes to Jump.
        ctrl.hot_swap_skill(
            SKILL_JUMP,
            Some(Box::new(
                ConstantV3Actor::new("jump_v3", stand_pose).expect("jump"),
            )),
        );
        assert!(ctrl.has_jump_policy());
        let (_, tel_jump_loaded, _) = ctrl
            .step_skill(
                SKILL_JUMP,
                &sensors,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                1.0,
                Some(GooseMode::Stand),
            )
            .expect("loaded jump step");
        assert_eq!(tel_jump_loaded.active_policy, V3PolicySlot::Jump);
        assert_eq!(tel_jump_loaded.active_skill, "jump");
    }

    #[test]
    fn derate_level_scales_velocity_slew_torque_and_cancel_and_hold_locks_safe_hold() {
        let mut ctrl = GooseDualPolicyController::new(V3SafetyConfig::default(), true).expect("c");
        let far_pose = v3_stand_pose(0.45).expect("pose");
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("loco", far_pose).expect("loco"),
        )));
        ctrl.set_blend_policy(0, 0.15);
        ctrl.set_torque_derate_enabled(true);

        let sensors = GooseSensorInput::default();
        ctrl.set_derate_level(DerateLevel::Cautious);
        assert!((ctrl.effective_torque_scale() - 0.85).abs() < 1e-6);
        let (_, tel_cautious, _) = ctrl
            .step_velocity(
                &sensors, 1.0, None, 0.50, 0.20, 0.50, None, [0.0; 6], 0.0, None,
            )
            .expect("cautious");
        assert_eq!(tel_cautious.derate_level, DerateLevel::Cautious);
        assert!((tel_cautious.cmd_vx - 0.30).abs() < 1e-5);
        assert!((tel_cautious.cmd_vy - 0.12).abs() < 1e-5);
        assert!((tel_cautious.cmd_vyaw - 0.30).abs() < 1e-5);
        assert!(tel_cautious.max_target_step_rad <= 0.15 * 0.6 + 1e-5);

        ctrl.set_derate_level(DerateLevel::Crawl);
        assert!((ctrl.effective_torque_scale() - 0.70).abs() < 1e-6);
        let (_, tel_crawl, _) = ctrl
            .step_velocity(
                &sensors, 1.0, None, 0.50, 0.20, 0.50, None, [0.0; 6], 0.0, None,
            )
            .expect("crawl");
        assert!((tel_crawl.cmd_vx - 0.15).abs() < 1e-5);
        assert!(tel_crawl.max_target_step_rad <= 0.15 * 0.3 + 1e-5);

        // Emergency cancel_and_hold transitions safely into stand + SAFE_HOLD + reason.
        let fb = ctrl.cancel_and_hold("ood_abstain");
        assert_eq!(fb.status, ActionGoalStatus::SafeHold);
        assert_eq!(fb.hold_reason.as_deref(), Some("ood_abstain"));
        assert!(ctrl.is_safe_hold());

        let (_, tel_hold, _) = ctrl
            .step_velocity(
                &sensors, 1.0, None, 0.50, 0.20, 0.50, None, [0.0; 6], 0.0, None,
            )
            .expect("safe hold step");
        assert_eq!(tel_hold.policy_mode, GooseMode::Stand);
        assert_eq!(tel_hold.control_mode, V3ControlMode::SafeHold);
        assert_eq!(tel_hold.goal_status, ActionGoalStatus::SafeHold);
        assert_eq!(tel_hold.derate_level, DerateLevel::Hold);
        assert_eq!(tel_hold.cmd_vx, 0.0);
        assert_eq!(tel_hold.cmd_vy, 0.0);
        assert_eq!(tel_hold.cmd_vyaw, 0.0);
        assert_eq!(tel_hold.hold_reason.as_deref(), Some("ood_abstain"));

        // Clear hold restores normal velocity command execution.
        ctrl.clear_hold();
        assert!(!ctrl.is_safe_hold());
        assert_eq!(ctrl.derate_level(), DerateLevel::Normal);
        let (_, tel_resumed, _) = ctrl
            .step_velocity(
                &sensors, 1.0, None, 0.40, 0.0, 0.0, None, [0.0; 6], 0.0, None,
            )
            .expect("resumed");
        assert!((tel_resumed.cmd_vx - 0.40).abs() < 1e-5);
        assert_eq!(tel_resumed.goal_status, ActionGoalStatus::Idle);
    }

    #[test]
    fn action_goal_lifecycle_standup_preemption_lease_expiry_and_system15_json() {
        let safety = V3SafetyConfig {
            auto_standup_trigger_ticks: 2,
            standup_settle_ticks: 3,
            cmd_lease_timeout_s: 0.5,
            ..V3SafetyConfig::default()
        };
        let mut ctrl = GooseDualPolicyController::new(safety, true).expect("ctrl");
        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("su", v3_stand_pose(0.0).expect("p")).expect("a"),
        )));
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("loco", v3_stand_pose(0.18).expect("p")).expect("a"),
        )));

        let upright = GooseSensorInput::default();
        let fallen = GooseSensorInput {
            proj_grav: [0.0, -1.0, 0.0],
            up_z: 0.0,
            ..GooseSensorInput::default()
        };

        // 1. Waypoint goal: ACTIVE -> SUCCEEDED when inside deadband.
        let fb0 = ctrl
            .send_goal(ActionGoalRequest::waypoint(
                Some("wp-1".to_owned()),
                0.8,
                0.0,
                0.1,
            ))
            .expect("send waypoint");
        assert_eq!(fb0.status, ActionGoalStatus::Active);
        assert_eq!(fb0.goal_id.as_deref(), Some("wp-1"));

        let (_, tel1, _, fb1) = ctrl
            .step_active_goal(&upright, 1.0, None, None, true)
            .expect("active tick");
        assert_eq!(fb1.status, ActionGoalStatus::Active);
        assert_eq!(tel1.active_skill, "locomotion");
        assert!(tel1.cmd_vx > 0.4);

        ctrl.update_active_waypoint_residual(0.01, 0.01, 0.01);
        let (_, _, _, fb_done) = ctrl
            .step_active_goal(&upright, 1.0, None, None, true)
            .expect("arrived tick");
        assert_eq!(fb_done.status, ActionGoalStatus::Succeeded);

        // 2. Cancel goal: ACTIVE -> CANCELED.
        let _ = ctrl
            .send_goal(ActionGoalRequest::waypoint(
                Some("wp-2".to_owned()),
                1.0,
                0.0,
                0.0,
            ))
            .expect("send wp-2");
        let fb_cancel = ctrl.cancel_goal(Some("wp-2"));
        assert_eq!(fb_cancel.status, ActionGoalStatus::Canceled);

        // 3. Standup preemption: ACTIVE pickup goal -> PREEMPTED_BY_STANDUP on fall!
        let _ = ctrl
            .send_goal(ActionGoalRequest::pickup(
                Some("pu-1".to_owned()),
                PickupGoal::default(),
            ))
            .expect("send pickup");
        for _ in 0..2 {
            let _ = ctrl
                .step_active_goal(&fallen, 1.0, None, None, true)
                .expect("fall tick");
        }
        let fb_preempt = ctrl.get_feedback();
        assert_eq!(fb_preempt.status, ActionGoalStatus::PreemptedByStandup);
        assert_eq!(fb_preempt.active_skill, "standup");
        assert!(ctrl.is_standup_active());

        // Settle upright again to clear standup latch.
        for _ in 0..3 {
            let _ = ctrl
                .step_velocity(
                    &upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None,
                )
                .expect("settle");
        }
        assert!(!ctrl.is_standup_active());

        // 4. Command lease watchdog expiry (> 0.50 s without refresh_lease) -> SAFE_HOLD + "cmd_lease_expired".
        let _ = ctrl
            .send_goal(ActionGoalRequest::waypoint(
                Some("wp-lease".to_owned()),
                1.5,
                0.0,
                0.0,
            ))
            .expect("send lease goal");
        let mut expired_seen = false;
        for tick in 1..=28 {
            let (_, tel, _, fb) = ctrl
                .step_active_goal(&upright, 1.0, None, None, false)
                .expect("unrefreshed tick");
            if tick <= 25 {
                assert_eq!(fb.status, ActionGoalStatus::Active, "tick={tick}");
            } else {
                assert_eq!(fb.status, ActionGoalStatus::SafeHold, "tick={tick}");
                assert_eq!(fb.hold_reason.as_deref(), Some("cmd_lease_expired"));
                assert_eq!(tel.cmd_vx, 0.0);
                expired_seen = true;
                break;
            }
        }
        assert!(expired_seen, "lease watchdog must fire after 0.5 s");

        // 5. Export fixed-schema System 1.5 JSON & verify exact 23 + 4 key ordering.
        let json = ctrl
            .export_system15_state_json()
            .expect("export system15 json");
        assert!(json.contains("\"schema_version\":\"goose-v3-sys15-v1\""));
        assert!(json.contains("\"goal_status\":\"SAFE_HOLD\""));
        assert!(json.contains("\"hold_reason\":\"cmd_lease_expired\""));
        assert!(!json.contains("targets_rad"));

        // Verify key positions strictly follow canonical order in raw JSON wire bytes.
        let mut prev_pos = 0_usize;
        for key in SYSTEM15_TOP_LEVEL_KEYS {
            let needle = format!("\"{key}\":");
            let pos = json[prev_pos..]
                .find(&needle)
                .unwrap_or_else(|| panic!("missing top-level key {key} after offset {prev_pos}"));
            prev_pos += pos + needle.len();
        }
        let ts_start = json.find("\"terrain_summary\":{").expect("terrain_summary");
        let mut prev_t = ts_start;
        for key in SYSTEM15_TERRAIN_SUMMARY_KEYS {
            let needle = format!("\"{key}\":");
            let pos = json[prev_t..]
                .find(&needle)
                .unwrap_or_else(|| panic!("missing terrain key {key}"));
            prev_t += pos + needle.len();
        }
    }

    #[test]
    fn dual_policy_routing_hot_swap_and_blending() {
        let mut ctrl = GooseDualPolicyController::new(V3SafetyConfig::default(), true)
            .expect("controller builds");
        ctrl.set_blend_policy(4, 0.15);

        let standup_pose = v3_stand_pose(0.0).expect("standup pose");
        let mut loco_a_pose = v3_stand_pose(0.18).expect("loco pose");
        loco_a_pose[V3_BEAK_AXIS] = -0.20; // should still be gated to 0.0 when beak_cmd == 0.0
        let mut loco_b_pose = v3_stand_pose(0.24).expect("loco b pose");
        loco_b_pose[V3_BEAK_AXIS] = 0.0;

        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("standup_mock", standup_pose).expect("su actor"),
        )));
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("loco_a", loco_a_pose).expect("loco a"),
        )));

        let sensors = GooseSensorInput::default();
        let (_, tel_su, _) = ctrl
            .step_velocity(
                &sensors,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Standup),
            )
            .expect("standup step");
        assert_eq!(tel_su.policy_mode, GooseMode::Standup);
        assert_eq!(tel_su.active_policy, V3PolicySlot::Standup);
        assert!(tel_su.beak_quiet);

        // Switch to locomotion: triggers boundary blend and routes to loco_a
        let mut prev = *ctrl.last_targets();
        for _ in 0..5 {
            let (t, tel, _) = ctrl
                .step_velocity(
                    &sensors,
                    1.0,
                    None,
                    0.35,
                    0.0,
                    0.0,
                    None,
                    [0.0; 6],
                    0.0,
                    Some(GooseMode::Locomotion),
                )
                .expect("loco step");
            assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
            assert_eq!(t[V3_BEAK_AXIS], 0.0);
            let max_delta = t
                .iter()
                .zip(prev.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_delta <= 0.15 + 1.0e-5);
            prev = t;
        }
        let ticks_before_swap = ctrl.tick_count();

        // Live hot-swap preserves tick count and 4x64 history while arming 4-tick blend
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("loco_b", loco_b_pose).expect("loco b"),
        )));
        assert_eq!(ctrl.tick_count(), ticks_before_swap);
        let (_, tel_swapped, _) = ctrl
            .step_velocity(
                &sensors,
                1.0,
                None,
                0.35,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                Some(GooseMode::Locomotion),
            )
            .expect("post swap step");
        assert_eq!(ctrl.tick_count(), ticks_before_swap + 1);
        assert_eq!(tel_swapped.blend_remaining, 3);
        assert!(tel_swapped.all_safe);
    }

    #[test]
    fn auto_standup_latches_on_fall_and_clears_when_upright() {
        let safety = V3SafetyConfig {
            auto_standup_trigger_ticks: 3,
            standup_settle_ticks: 4,
            ..V3SafetyConfig::default()
        };
        let mut ctrl = GooseDualPolicyController::new(safety, true).expect("ctrl");
        let su_pose = v3_stand_pose(0.0).expect("su pose");
        let loco_pose = v3_stand_pose(0.18).expect("loco pose");
        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("standup", su_pose).expect("su"),
        )));
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("locomotion", loco_pose).expect("loco"),
        )));

        let upright = GooseSensorInput::default();
        let fallen = GooseSensorInput {
            proj_grav: [0.0, -1.0, 0.0],
            up_z: 0.0,
            ..GooseSensorInput::default()
        };

        let (_, tel0, _) = ctrl
            .step_velocity(
                &upright, 1.0, None, 0.4, 0.0, 0.0, None, [0.0; 6], 0.0, None,
            )
            .expect("upright");
        assert_eq!(tel0.active_policy, V3PolicySlot::Locomotion);
        assert!(!tel0.auto_standup_active);

        for _ in 0..3 {
            let (_, tel, _) = ctrl
                .step_velocity(&fallen, 1.0, None, 0.4, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("fallen");
            let _ = tel;
        }
        assert!(ctrl.is_standup_active());

        let (_, tel_su, _) = ctrl
            .step_velocity(&fallen, 1.0, None, 0.4, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .expect("standup active");
        assert_eq!(tel_su.policy_mode, GooseMode::Standup);
        assert_eq!(tel_su.active_policy, V3PolicySlot::Standup);

        for _ in 0..4 {
            ctrl.step_velocity(
                &upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None,
            )
            .expect("recovering");
        }
        assert!(!ctrl.is_standup_active());
        let (_, tel_rec, _) = ctrl
            .step_velocity(
                &upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None,
            )
            .expect("recovered");
        assert_eq!(tel_rec.policy_mode, GooseMode::Stand);
        assert_eq!(tel_rec.active_policy, V3PolicySlot::Locomotion);
    }

    #[test]
    fn rua_waypoint_deadband_and_blind_extero_masking() {
        let mut ctrl = GooseDualPolicyController::new(V3SafetyConfig::default(), true).expect("c");
        let seen_obs = std::sync::Arc::new(std::sync::Mutex::new(Vec::<[f32; V3_OBS_DIM]>::new()));
        let seen_clone = seen_obs.clone();
        ctrl.hot_swap_locomotion(Some(Box::new(ClosureV3Actor::new(
            "spy_loco",
            move |obs: &[f32; V3_OBS_DIM]| {
                seen_clone.lock().expect("lock").push(*obs);
                Ok([0.0; V3_NUM_JOINTS])
            },
        ))));

        let sensors = GooseSensorInput::default();
        let scan = [0.22_f32; V3_HEIGHT_SCAN_DIM];

        let (_, tel_dead, obs_dead) = ctrl
            .step_rua_waypoint(
                &sensors,
                1.0,
                Some(&scan),
                0.01,
                0.01,
                0.01,
                None,
                [0.0; 6],
                0.0,
            )
            .expect("deadband");
        assert_eq!(tel_dead.policy_mode, GooseMode::Stand);
        assert_eq!(tel_dead.control_mode, V3ControlMode::RuaWaypoint);
        assert_eq!(tel_dead.cmd_vx, 0.0);
        assert!((obs_dead[V3_COMMAND_START + 11] - 1.0).abs() < 1e-6);
        assert!((obs_dead[V3_EXTERO_VALID_INDEX] - 1.0).abs() < 1e-6);
        assert!(
            obs_dead[V3_HEIGHT_SCAN_START..]
                .iter()
                .all(|&v| (v - 0.22).abs() < 1e-6)
        );

        let (_, tel_move, obs_blind) = ctrl
            .step_rua_waypoint(
                &sensors,
                0.0,
                Some(&scan),
                2.5,
                -1.0,
                2.0,
                None,
                [0.0; 6],
                0.0,
            )
            .expect("move");
        assert_eq!(tel_move.policy_mode, GooseMode::Locomotion);
        assert!((tel_move.cmd_vx - 0.60).abs() < 1e-6);
        assert!((tel_move.cmd_vy - (-0.35)).abs() < 1e-6);
        assert!((tel_move.cmd_vyaw - 1.00).abs() < 1e-6);
        assert_eq!(obs_blind[V3_EXTERO_VALID_INDEX], 0.0);
        assert!(obs_blind[V3_HEIGHT_SCAN_START..].iter().all(|&v| v == 0.0));
        assert_eq!(seen_obs.lock().expect("lock").len(), 2);
    }

    #[test]
    fn real_standup_onnx_loads_and_infers_when_ort_dylib_present() {
        let Some(root) = find_default_v3_artifacts_root() else {
            return;
        };
        let su_onnx = root.join("standup").join("standup_v3.onnx");
        if !su_onnx.is_file() {
            return;
        }
        let has_explicit_ort = std::env::var_os("ORT_DYLIB_PATH")
            .map(|p| PathBuf::from(p).is_file())
            .unwrap_or(false);
        if !has_explicit_ort {
            // Avoid failing offline unit suites when dynamic libonnxruntime.so is not configured.
            return;
        }
        let mut actor = GooseOrtV3Actor::load("standup", &su_onnx, None, true, true)
            .expect("real standup_v3.onnx loads when ORT_DYLIB_PATH is set");
        let mut obs = [0.0_f32; V3_OBS_DIM];
        obs[256 + 13] = 1.0; // standup mode one-hot
        obs[V3_EXTERO_VALID_INDEX] = 1.0;
        let targets = actor.predict(&obs).expect("real ORT inference succeeds");
        assert!(targets.iter().all(|v| v.is_finite()));
        assert_eq!(targets[V3_BEAK_AXIS], 0.0);
    }
}
