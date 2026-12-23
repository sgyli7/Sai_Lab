//! Goose V3 outer runtime protocol upgrades (`V3_ABI_SPEC.md` §6):
//! dynamic `DerateLevel`, ROS 2 Action-compatible `ActionGoal` shell,
//! fixed-schema System 1.5 JSON telemetry (`goose-v3-sys15-v1`),
//! command lease watchdog, and `PickupGoalAdapter`.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::goose::contract::{
    GooseCommand, GooseMode, V3_BEAK_MAX_RAD, V3_BEAK_MIN_RAD, V3_COMMAND_START,
    V3_HEIGHT_SCAN_DIM, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY, V3_HEIGHT_SCAN_STEP_M,
    V3_NOMINAL_TARGET_COM_HEIGHT_M,
};

/// Canonical schema version stamped on every [`System15State`] JSON snapshot.
pub const SYSTEM15_SCHEMA_VERSION: &str = "goose-v3-sys15-v1";

/// Default command lease deadman timeout in seconds (`0.3..0.5` s envelope).
pub const DEFAULT_CMD_LEASE_TIMEOUT_S: f64 = 0.5;

/// Canonical hold reason emitted when the command lease watchdog expires.
pub const HOLD_REASON_CMD_LEASE_EXPIRED: &str = "cmd_lease_expired";

/// Canonical skill slot name for highest-priority autonomous stand-up recovery.
pub const SKILL_STANDUP: &str = "standup";

/// Canonical skill slot name for rough-terrain bipedal locomotion.
pub const SKILL_LOCOMOTION: &str = "locomotion";

/// Canonical skill slot name for 3-cargo pickup & placement manipulation.
pub const SKILL_PICKUP: &str = "pickup";

/// Reserved canonical skill slot name for future dynamic jump maneuvers.
pub const SKILL_JUMP: &str = "jump";

/// Optional V3 skill slot name for 1.85 Hz dynamic sprint & cyclic-clock braking (`run/run_v3.onnx`).
pub const SKILL_RUN: &str = "run";

/// Optional V3 skill slot name for HOMIE+FALCON+HiWET loco-manipulation WBC (`wbc/loco_manip_wbc_v3.onnx`).
pub const SKILL_LOCO_MANIP: &str = "loco_manip";

/// Canonical fallback skill label when no actor is mounted for a requested skill.
pub const SKILL_NEUTRAL_HOLD: &str = "neutral_hold";

/// Ordered list of canonical V3 runtime skill names (unchanged for V3 ABI §6 compatibility).
pub const CANONICAL_V3_SKILLS: [&str; 4] =
    [SKILL_STANDUP, SKILL_LOCOMOTION, SKILL_PICKUP, SKILL_JUMP];

/// Ordered list of optional Wave 7+ V3 runtime skill names discovered alongside canonical slots.
pub const OPTIONAL_V3_SKILLS: [&str; 2] = [SKILL_RUN, SKILL_LOCO_MANIP];

/// Index of `cmd[10]` inside the 14-D `v3_command` vector (`reserved_jump` or `target_torso_pitch_rad`).
pub const V3_CMD10_INDEX: usize = 10;

/// Absolute index of `cmd[10]` inside the 458-D V3 observation vector (`obs[266]`).
pub const V3_OBS_TORSO_PITCH_IDX: usize = V3_COMMAND_START + V3_CMD10_INDEX;

/// Minimum allowed `target_torso_pitch_rad` forwarded on `cmd[10]` for `loco_manip` (rad).
pub const LOCO_MANIP_TORSO_PITCH_MIN_RAD: f32 = -0.10;

/// Maximum allowed `target_torso_pitch_rad` forwarded on `cmd[10]` for `loco_manip` (rad).
pub const LOCO_MANIP_TORSO_PITCH_MAX_RAD: f32 = 0.65;

/// Resolves ABI `cmd[10]` (`obs[266]`): legacy `reserved_jump` or WBC `target_torso_pitch_rad`.
///
/// Mirrors Python `v3/runtime/protocol.py:resolve_cmd10_scalar`: rejects non-finite values and
/// contradictory non-zero `reserved_jump` vs `target_torso_pitch_rad` inputs.
pub fn resolve_cmd10_scalar(
    reserved_jump: f32,
    target_torso_pitch_rad: Option<f32>,
    clamp_torso_pitch: bool,
) -> Result<f32, String> {
    if !reserved_jump.is_finite() {
        return Err(format!(
            "reserved_jump must be finite, got {reserved_jump}"
        ));
    }
    let Some(tp) = target_torso_pitch_rad else {
        return Ok(reserved_jump);
    };
    if !tp.is_finite() {
        return Err(format!("target_torso_pitch_rad must be finite, got {tp}"));
    }
    if reserved_jump.abs() > 1.0e-9 && (reserved_jump - tp).abs() > 1.0e-6 {
        return Err(format!(
            "Conflicting cmd[10] inputs: reserved_jump={reserved_jump} vs target_torso_pitch_rad={tp}"
        ));
    }
    if clamp_torso_pitch {
        Ok(tp.clamp(LOCO_MANIP_TORSO_PITCH_MIN_RAD, LOCO_MANIP_TORSO_PITCH_MAX_RAD))
    } else {
        Ok(tp)
    }
}

/// Exact top-level JSON key order required by `V3_ABI_SPEC.md` §6.4 (`goose-v3-sys15-v1`).
pub const SYSTEM15_TOP_LEVEL_KEYS: [&str; 23] = [
    "schema_version",
    "tick_seq",
    "sim_time_s",
    "wall_ts_ms",
    "goal_id",
    "goal_status",
    "active_skill",
    "policy_mode",
    "derate_level",
    "up_z",
    "com_height_m",
    "vel_body_mps",
    "foot_contact",
    "terrain_summary",
    "all_safe",
    "hb_force_n",
    "max_thermal",
    "positive_power_w",
    "rom_ok",
    "self_pen_ok",
    "fall_streak_ticks",
    "lease_remaining_s",
    "hold_reason",
];

/// Exact nested JSON key order for `terrain_summary` inside [`System15State`].
pub const SYSTEM15_TERRAIN_SUMMARY_KEYS: [&str; 4] = [
    "ahead_max_step_m",
    "ahead_min_drop_m",
    "slope_deg",
    "extero_valid",
];

/// Nominal upright CoM height target (m) used by `PickupGoalAdapter` (`v3/pickup/task.py`).
pub const V3_PICKUP_NOMINAL_COM_H: f32 = 0.326;

/// Deep squat CoM height target (m) used by `PickupGoalAdapter` (`v3/pickup/task.py`).
pub const V3_PICKUP_SQUAT_COM_H: f32 = 0.148;

/// Default standoff radius from robot base/feet to cargo center before initiating squat (m).
pub const V3_PICKUP_DEFAULT_STANDOFF_RADIUS_M: f32 = 0.245;

/// Cargo tab centers `[x, y, z]` in cargo-body local coordinates matching `v3/pickup/task.py`:
/// index `0 = standard`, `1 = blue`, `2 = red`.
pub const TAB_LOCAL_OFFSETS: [[f32; 3]; 3] = [
    [-0.031, 0.0, 0.003],
    [-0.028, 0.0, 0.001],
    [-0.040, 0.0, 0.001],
];

/// Runtime envelope scaling level applied by System 1.5 without retraining ONNX weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DerateLevel {
    /// Full nominal velocity envelope (`1.0`), slew clamp, and torque budget.
    #[default]
    #[serde(rename = "NORMAL")]
    Normal,
    /// Conservative envelope (`0.6` velocity & slew scale, optional `0.85` torque scale).
    #[serde(rename = "CAUTIOUS")]
    Cautious,
    /// Tightly damped crawl envelope (`0.3` velocity & slew scale, optional `0.70` torque scale).
    #[serde(rename = "CRAWL")]
    Crawl,
    /// Zero translational/yaw command envelope (`0.0`); forces safe station-keeping / `SAFE_HOLD`.
    #[serde(rename = "HOLD")]
    Hold,
}

impl DerateLevel {
    /// Canonical uppercase protocol string (`"NORMAL"`, `"CAUTIOUS"`, `"CRAWL"`, `"HOLD"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::Cautious => "CAUTIOUS",
            Self::Crawl => "CRAWL",
            Self::Hold => "HOLD",
        }
    }

    /// Parses a canonical derate level name (case-insensitive).
    #[must_use]
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_uppercase().as_str() {
            "NORMAL" => Some(Self::Normal),
            "CAUTIOUS" => Some(Self::Cautious),
            "CRAWL" => Some(Self::Crawl),
            "HOLD" => Some(Self::Hold),
            _ => None,
        }
    }

    /// Canonical numeric derate factor (`1.0`, `0.6`, `0.3`, `0.0`).
    #[must_use]
    pub const fn scale(self) -> f32 {
        match self {
            Self::Normal => 1.0,
            Self::Cautious => 0.6,
            Self::Crawl => 0.3,
            Self::Hold => 0.0,
        }
    }

    /// Velocity command clamp / envelope scale (`1.0`, `0.6`, `0.3`, `0.0`).
    #[must_use]
    pub const fn velocity_scale(self) -> f32 {
        self.scale()
    }

    /// Per-tick joint target slew scale applied to `max_target_delta_rad`.
    ///
    /// Keeps `0.3` in `Hold` so the cerebellum can smoothly decelerate back into stand pose
    /// rather than freezing mid-stride.
    #[must_use]
    pub const fn slew_scale(self) -> f32 {
        match self {
            Self::Normal => 1.0,
            Self::Cautious => 0.6,
            Self::Crawl => 0.3,
            Self::Hold => 0.3,
        }
    }

    /// Optional actuator peak-torque scaling factor preserving gravity-holding margin.
    #[must_use]
    pub const fn torque_scale(self) -> f32 {
        match self {
            Self::Normal => 1.0,
            Self::Cautious => 0.85,
            Self::Crawl => 0.70,
            Self::Hold => 0.70,
        }
    }
}

/// ROS 2 Action-compatible async goal lifecycle status (`V3_ABI_SPEC.md` §6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ActionGoalStatus {
    /// No active goal; cerebellum is idle or tracking direct 3C commands.
    #[default]
    #[serde(rename = "IDLE")]
    Idle,
    /// Goal accepted and actively executing at 50 Hz.
    #[serde(rename = "ACTIVE")]
    Active,
    /// Goal reached its arrival / completion criteria cleanly.
    #[serde(rename = "SUCCEEDED")]
    Succeeded,
    /// Goal was canceled cleanly via `cancel_goal`.
    #[serde(rename = "CANCELED")]
    Canceled,
    /// Active goal was preempted by highest-priority autonomous or manual `"standup"`.
    #[serde(rename = "PREEMPTED_BY_STANDUP")]
    PreemptedByStandup,
    /// Controller locked in safe stand hold (`cancel_and_hold`, `DerateLevel::Hold`, or lease timeout).
    #[serde(rename = "SAFE_HOLD")]
    SafeHold,
    /// Goal aborted due to hardware safety invariant failure (`!all_safe`).
    #[serde(rename = "ABORTED_SAFETY")]
    AbortedSafety,
}

impl ActionGoalStatus {
    /// Canonical uppercase protocol status string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Active => "ACTIVE",
            Self::Succeeded => "SUCCEEDED",
            Self::Canceled => "CANCELED",
            Self::PreemptedByStandup => "PREEMPTED_BY_STANDUP",
            Self::SafeHold => "SAFE_HOLD",
            Self::AbortedSafety => "ABORTED_SAFETY",
        }
    }

    /// Returns true once a goal has left `ACTIVE` into a permanent terminal outcome.
    ///
    /// Excludes [`Self::SafeHold`] (matching Python `ActionGoalStatus.is_terminal`),
    /// since `SAFE_HOLD` is a recoverable pause awaiting `clear_hold()`.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Canceled | Self::PreemptedByStandup | Self::AbortedSafety
        )
    }
}

/// High-level operation executed by [`PickupGoalAdapter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PickupOperation {
    /// Approach cargo, squat, grasp tab, and lift upright.
    #[default]
    #[serde(rename = "pick")]
    Pick,
    /// Carry cargo to target drop zone, lower, and release.
    #[serde(rename = "place")]
    Place,
    /// Hold upright stance without approaching or squatting.
    #[serde(rename = "stand_only")]
    StandOnly,
}

impl PickupOperation {
    /// Canonical lowercase operation string (`"pick"`, `"place"`, `"stand_only"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pick => "pick",
            Self::Place => "place",
            Self::StandOnly => "stand_only",
        }
    }
}

/// Supported Goose V3 cargo kind selecting `TAB_LOCAL_OFFSETS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PickupCargoKind {
    /// Standard cardboard cargo box (`tab_local = [-0.031, 0.0, 0.003]`).
    #[default]
    #[serde(rename = "standard")]
    Standard,
    /// Blue cargo variant (`tab_local = [-0.028, 0.0, 0.001]`).
    #[serde(rename = "blue")]
    Blue,
    /// Red cargo variant (`tab_local = [-0.040, 0.0, 0.001]`).
    #[serde(rename = "red")]
    Red,
}

impl PickupCargoKind {
    /// Canonical lowercase cargo kind string (`"standard"`, `"blue"`, `"red"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Blue => "blue",
            Self::Red => "red",
        }
    }

    /// Zero-based index into [`TAB_LOCAL_OFFSETS`].
    #[must_use]
    pub const fn offset_index(self) -> usize {
        match self {
            Self::Standard => 0,
            Self::Blue => 1,
            Self::Red => 2,
        }
    }

    /// Cargo tab center `[x, y, z]` in cargo-body local coordinates (m).
    #[must_use]
    pub const fn tab_local_offset(self) -> [f32; 3] {
        TAB_LOCAL_OFFSETS[self.offset_index()]
    }
}

/// Canonical feedback phase emitted by [`PickupGoalAdapter`] (`V3_ABI_SPEC.md` §6.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PickupPhase {
    /// Walking toward standoff / drop-zone coordinates.
    #[default]
    #[serde(rename = "APPROACHING")]
    Approaching,
    /// Squatting and servoing neck/head/beak onto the cargo tab or drop surface.
    #[serde(rename = "SQUATTING")]
    Squatting,
    /// Dual-pad pinch established on the cargo tab prior to reaching full upright height.
    #[serde(rename = "GRASPED")]
    Grasped,
    /// Cargo grasped and lifted cleanly above ground at upright carry height.
    #[serde(rename = "LIFTED")]
    Lifted,
    /// Cargo lowered into target zone and released cleanly.
    #[serde(rename = "PLACED")]
    Placed,
    /// Cargo grasp lost unexpectedly prior to authorized release.
    #[serde(rename = "DROPPED")]
    Dropped,
}

impl PickupPhase {
    /// Canonical uppercase pickup phase string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approaching => "APPROACHING",
            Self::Squatting => "SQUATTING",
            Self::Grasped => "GRASPED",
            Self::Lifted => "LIFTED",
            Self::Placed => "PLACED",
            Self::Dropped => "DROPPED",
        }
    }
}

/// Compact high-level cargo manipulation goal consumed by [`PickupGoalAdapter`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PickupGoal {
    /// Target cargo or drop-zone X coordinate in robot torso frame (m).
    pub x_local: f32,
    /// Target cargo or drop-zone Y coordinate in robot torso frame (m).
    pub y_local: f32,
    /// Target cargo or drop-zone Z coordinate in robot torso frame / above floor (m).
    pub z_local: f32,
    /// Target cargo or drop-zone yaw relative to robot torso heading (rad).
    pub yaw_local: f32,
    /// Requested high-level manipulation operation (`pick`, `place`, `stand_only`).
    pub operation: PickupOperation,
    /// Cargo geometry variant (`standard`, `blue`, `red`).
    pub cargo_kind: PickupCargoKind,
    /// `true` requests closing/holding grasp; `false` requests open/release.
    pub grasp_toggle: bool,
}

impl Default for PickupGoal {
    fn default() -> Self {
        Self {
            x_local: 0.40,
            y_local: 0.0,
            z_local: 0.04,
            yaw_local: 0.0,
            operation: PickupOperation::Pick,
            cargo_kind: PickupCargoKind::Standard,
            grasp_toggle: true,
        }
    }
}

/// Lightweight sensor summary fed into [`PickupGoalAdapter::step`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PickupStateInput {
    /// Measured CoM height above local support surface (m).
    pub com_height_m: f32,
    /// Whether dual-pad cargo grasp contact is currently detected.
    pub grasp_detected: bool,
    /// Measured vertical cargo clearance above floor (m).
    pub cargo_clearance_m: f32,
}

impl Default for PickupStateInput {
    fn default() -> Self {
        Self {
            com_height_m: V3_PICKUP_NOMINAL_COM_H,
            grasp_detected: false,
            cargo_clearance_m: 0.0,
        }
    }
}

/// Output produced at 50 Hz by [`PickupGoalAdapter::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickupCommandOutput {
    /// 14-D V3 ABI task command (`vx, vy, vyaw, target_com_height, upper_6dof, reserved_jump, mode`).
    pub command: GooseCommand,
    /// Canonical manipulation phase state.
    pub phase: PickupPhase,
    /// Remaining horizontal distance residual to standoff/zone target (m).
    pub remaining_xy_m: f32,
    /// Remaining heading residual to target (rad).
    pub remaining_yaw_rad: f32,
    /// Cargo tab target offset transformed into robot torso local coordinates (m).
    pub tab_local_m: [f32; 3],
    /// True when the requested pickup/place/stand_only operation has reached completion.
    pub done: bool,
}

/// High-level runtime wrapper mapping compact cargo goals into 50 Hz `v3_command` + [`PickupPhase`].
#[derive(Debug, Clone, PartialEq)]
pub struct PickupGoalAdapter {
    /// Nominal horizontal standoff radius from robot base to cargo center before squatting (m).
    pub standoff_radius_m: f32,
    /// Longitudinal standoff enter band (m).
    pub standoff_tol_m: f32,
    /// Lateral alignment tolerance prior to squat commit (m).
    pub lateral_tol_m: f32,
    /// Heading alignment tolerance prior to squat commit (rad).
    pub yaw_tol_rad: f32,
    /// Drop-zone horizontal radius triggering lower-and-release (m).
    pub place_zone_tol_m: f32,
    phase: PickupPhase,
    was_grasped: bool,
    squat_committed: bool,
}

impl Default for PickupGoalAdapter {
    fn default() -> Self {
        Self {
            standoff_radius_m: V3_PICKUP_DEFAULT_STANDOFF_RADIUS_M,
            standoff_tol_m: 0.050,
            lateral_tol_m: 0.045,
            yaw_tol_rad: 0.28,
            place_zone_tol_m: 0.11,
            phase: PickupPhase::Approaching,
            was_grasped: false,
            squat_committed: false,
        }
    }
}

impl PickupGoalAdapter {
    /// Creates a new `PickupGoalAdapter` with canonical Goose V3 pickup tolerances.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets stateful grasp & squat latches and returns phase to `Approaching`.
    pub fn reset(&mut self) {
        self.phase = PickupPhase::Approaching;
        self.was_grasped = false;
        self.squat_committed = false;
    }

    /// Returns the most recently emitted [`PickupPhase`].
    #[must_use]
    pub const fn phase(&self) -> PickupPhase {
        self.phase
    }

    /// Returns whether the adapter has observed an established grasp in the current goal.
    #[must_use]
    pub const fn was_grasped(&self) -> bool {
        self.was_grasped
    }

    /// Translates one local cargo [`PickupGoal`] + [`PickupStateInput`] into a 50 Hz `v3_command`.
    pub fn step(&mut self, goal: &PickupGoal, state: &PickupStateInput) -> PickupCommandOutput {
        let [tx_c, ty_c, tz_c] = goal.cargo_kind.tab_local_offset();
        let (sy, cy) = goal.yaw_local.sin_cos();
        let tab_local_m = [
            goal.x_local + cy * tx_c - sy * ty_c,
            goal.y_local + sy * tx_c + cy * ty_c,
            goal.z_local + tz_c,
        ];

        // Match Python `PickupGoalAdapter`: measure planar distance/heading to cargo center (x, y).
        let target_xy_dist = goal.x_local.hypot(goal.y_local);
        let heading_err = if target_xy_dist > 1.0e-4 {
            goal.y_local.atan2(goal.x_local)
        } else {
            goal.yaw_local
        };

        let (command, phase, remaining_xy_m, remaining_yaw_rad, done) = match goal.operation {
            PickupOperation::StandOnly => {
                if state.grasp_detected {
                    self.was_grasped = true;
                    let lifted = state.cargo_clearance_m >= 0.030;
                    let phase = if lifted {
                        PickupPhase::Lifted
                    } else {
                        PickupPhase::Grasped
                    };
                    let beak = if goal.grasp_toggle { -0.05 } else { 0.0 };
                    let cmd = GooseCommand {
                        vx: 0.0,
                        vy: 0.0,
                        vyaw: 0.0,
                        target_com_height: V3_PICKUP_NOMINAL_COM_H,
                        upper_6dof: [0.0, 0.0, 0.0, 0.0, 0.0, beak],
                        reserved_jump: 0.0,
                        mode: GooseMode::Stand,
                    };
                    (cmd, phase, 0.0, 0.0, true)
                } else {
                    // Ungrasped stand_only enforces strict quiet beak (0.0) and reports PLACED/done.
                    let cmd = GooseCommand {
                        vx: 0.0,
                        vy: 0.0,
                        vyaw: 0.0,
                        target_com_height: V3_PICKUP_NOMINAL_COM_H,
                        upper_6dof: [0.0; 6],
                        reserved_jump: 0.0,
                        mode: GooseMode::Stand,
                    };
                    (cmd, PickupPhase::Placed, 0.0, 0.0, true)
                }
            }
            PickupOperation::Pick => {
                let dist_err = target_xy_dist - self.standoff_radius_m;
                if state.grasp_detected {
                    self.was_grasped = true;
                    if !goal.grasp_toggle {
                        // Explicit release requested while grasped -> open/zero beak safely.
                        let cmd = GooseCommand {
                            vx: 0.0,
                            vy: 0.0,
                            vyaw: 0.0,
                            target_com_height: V3_PICKUP_NOMINAL_COM_H,
                            upper_6dof: [0.0; 6],
                            reserved_jump: 0.0,
                            mode: GooseMode::Stand,
                        };
                        (cmd, PickupPhase::Grasped, 0.0, 0.0, false)
                    } else {
                        let lifted = state.com_height_m >= 0.25 && state.cargo_clearance_m >= 0.030;
                        let phase = if lifted {
                            PickupPhase::Lifted
                        } else {
                            PickupPhase::Grasped
                        };
                        let cmd = GooseCommand {
                            vx: 0.0,
                            vy: 0.0,
                            vyaw: 0.0,
                            target_com_height: V3_PICKUP_NOMINAL_COM_H,
                            upper_6dof: [0.0, 0.0, 0.0, 0.0, 0.0, -0.05],
                            reserved_jump: 0.0,
                            mode: GooseMode::Stand,
                        };
                        (cmd, phase, 0.0, 0.0, lifted)
                    }
                } else if self.was_grasped && goal.grasp_toggle && state.cargo_clearance_m < 0.025 {
                    self.squat_committed = false;
                    let cmd = GooseCommand {
                        vx: 0.0,
                        vy: 0.0,
                        vyaw: 0.0,
                        target_com_height: V3_PICKUP_NOMINAL_COM_H,
                        upper_6dof: [0.0; 6],
                        reserved_jump: 0.0,
                        mode: GooseMode::Stand,
                    };
                    (
                        cmd,
                        PickupPhase::Dropped,
                        target_xy_dist,
                        heading_err,
                        false,
                    )
                } else {
                    let dir_x = goal.x_local / target_xy_dist.max(1.0e-3);
                    let at_standoff_enter = dist_err.abs() <= self.standoff_tol_m
                        && goal.y_local.abs() <= self.lateral_tol_m
                        && dir_x >= 0.96;
                    let at_standoff_hold = dist_err.abs() <= (self.standoff_tol_m + 0.035)
                        && goal.y_local.abs() <= (self.lateral_tol_m + 0.030)
                        && dir_x >= 0.90;
                    let at_standoff = if self.squat_committed {
                        at_standoff_hold
                    } else {
                        at_standoff_enter
                    };
                    let already_low = state.com_height_m < 0.29
                        && target_xy_dist <= self.standoff_radius_m + 0.12;
                    if at_standoff || already_low {
                        self.squat_committed = true;
                        let descending = state.com_height_m > 0.21;
                        let neck_yaw = (2.2 * tab_local_m[1]).clamp(-0.45, 0.45);
                        let dz = tab_local_m[2] - 0.04;
                        let neck_pitch = if descending {
                            0.76
                        } else {
                            (0.95 - 4.8 * dz).clamp(-0.46, 0.99)
                        };
                        let neck_mid_pitch = if descending { 0.0 } else { 0.138 };
                        let head_pitch = if descending { -0.35 } else { -1.534 };
                        let beak = if !descending && goal.grasp_toggle {
                            -0.05_f32
                        } else {
                            -0.62_f32
                        }
                        .clamp(V3_BEAK_MIN_RAD, V3_BEAK_MAX_RAD);
                        let cmd = GooseCommand {
                            vx: 0.0,
                            vy: 0.0,
                            vyaw: 0.0,
                            target_com_height: V3_PICKUP_SQUAT_COM_H,
                            upper_6dof: [
                                neck_yaw,
                                neck_pitch,
                                neck_mid_pitch,
                                head_pitch,
                                0.0,
                                beak,
                            ],
                            reserved_jump: 0.0,
                            mode: GooseMode::Stand,
                        };
                        (
                            cmd,
                            PickupPhase::Squatting,
                            dist_err.abs(),
                            heading_err,
                            false,
                        )
                    } else {
                        let vx = if heading_err.abs() <= 0.45 {
                            (0.95 * dist_err).clamp(-0.28, 0.36)
                        } else {
                            (0.20 * dist_err).clamp(-0.08, 0.15)
                        };
                        let vy = (0.90 * goal.y_local).clamp(-0.20, 0.20);
                        let vyaw = (1.60 * heading_err).clamp(-0.75, 0.75);
                        let cmd = GooseCommand {
                            vx,
                            vy,
                            vyaw,
                            target_com_height: V3_PICKUP_NOMINAL_COM_H,
                            upper_6dof: [0.0; 6],
                            reserved_jump: 0.0,
                            mode: GooseMode::Locomotion,
                        };
                        (
                            cmd,
                            PickupPhase::Approaching,
                            dist_err.abs(),
                            heading_err,
                            false,
                        )
                    }
                }
            }
            PickupOperation::Place => {
                let zone_dist = target_xy_dist;
                let zone_yaw = heading_err;
                if state.grasp_detected {
                    self.was_grasped = true;
                }
                if self.was_grasped
                    && !state.grasp_detected
                    && goal.grasp_toggle
                    && zone_dist > self.place_zone_tol_m
                {
                    let cmd = GooseCommand {
                        vx: 0.0,
                        vy: 0.0,
                        vyaw: 0.0,
                        target_com_height: V3_PICKUP_NOMINAL_COM_H,
                        upper_6dof: [0.0; 6],
                        reserved_jump: 0.0,
                        mode: GooseMode::Stand,
                    };
                    (cmd, PickupPhase::Dropped, zone_dist, zone_yaw, false)
                } else if zone_dist > self.place_zone_tol_m {
                    let vx = if zone_yaw.abs() <= 0.55 {
                        (1.25 * goal.x_local).clamp(-0.18, 0.42)
                    } else {
                        (0.25 * goal.x_local).clamp(-0.06, 0.16)
                    };
                    let vy = (0.90 * goal.y_local).clamp(-0.20, 0.20);
                    let vyaw = if zone_dist > 0.22 {
                        (1.50 * zone_yaw).clamp(-0.70, 0.70)
                    } else {
                        0.0
                    };
                    let beak = if goal.grasp_toggle { -0.05 } else { 0.0 };
                    let cmd = GooseCommand {
                        vx,
                        vy,
                        vyaw,
                        target_com_height: V3_PICKUP_NOMINAL_COM_H,
                        upper_6dof: [0.0, 0.0, 0.0, 0.0, 0.0, beak],
                        reserved_jump: 0.0,
                        mode: GooseMode::Locomotion,
                    };
                    (cmd, PickupPhase::Approaching, zone_dist, zone_yaw, false)
                } else if !goal.grasp_toggle
                    && !state.grasp_detected
                    && state.cargo_clearance_m < 0.045
                {
                    // Match Python post-release stand posture: nominal height 0.326 m & zero upper_6dof.
                    let cmd = GooseCommand {
                        vx: 0.0,
                        vy: 0.0,
                        vyaw: 0.0,
                        target_com_height: V3_PICKUP_NOMINAL_COM_H,
                        upper_6dof: [0.0; 6],
                        reserved_jump: 0.0,
                        mode: GooseMode::Stand,
                    };
                    (cmd, PickupPhase::Placed, 0.0, 0.0, true)
                } else {
                    let beak = if goal.grasp_toggle && state.cargo_clearance_m >= 0.045 {
                        -0.05
                    } else {
                        -0.62
                    };
                    let cmd = GooseCommand {
                        vx: 0.0,
                        vy: 0.0,
                        vyaw: 0.0,
                        target_com_height: 0.22,
                        upper_6dof: [0.0, 0.70, 0.05, -0.65, 0.0, beak],
                        reserved_jump: 0.0,
                        mode: GooseMode::Stand,
                    };
                    (cmd, PickupPhase::Squatting, zone_dist, zone_yaw, false)
                }
            }
        };

        self.phase = phase;
        PickupCommandOutput {
            command,
            phase,
            remaining_xy_m,
            remaining_yaw_rad,
            tab_local_m,
            done,
        }
    }
}

/// Goal payload accepted by the ROS 2 Action-compatible async shell (`send_goal`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ActionGoalKind {
    /// Local body-frame RUA waypoint goal `(dx_local, dy_local, dyaw_local)`.
    Waypoint {
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
    },
    /// Timed or open-ended 3C body velocity goal.
    Velocity {
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        duration_s: Option<f64>,
    },
    /// High-level cargo manipulation goal routed via [`PickupGoalAdapter`].
    Pickup(PickupGoal),
    /// Explicit stand-up recovery goal.
    Standup,
    /// Extensible skill-targeted goal (e.g. reserved `"jump"` or custom skill).
    Skill {
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
        duration_s: Option<f64>,
    },
}

/// Asynchronous goal request submitted to `send_goal`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionGoalRequest {
    /// Optional caller-assigned goal identifier (auto-generated monotonically if `None`).
    pub goal_id: Option<String>,
    /// Target skill slot name (`"locomotion"`, `"pickup"`, `"standup"`, `"jump"`, or custom).
    pub skill: String,
    /// Structured goal payload.
    pub kind: ActionGoalKind,
    /// Optional wall/sim execution timeout in seconds.
    pub timeout_s: Option<f64>,
}

impl ActionGoalRequest {
    /// Builds a RUA local waypoint goal routed to `"locomotion"`.
    #[must_use]
    pub fn waypoint(
        goal_id: Option<String>,
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
    ) -> Self {
        Self {
            goal_id,
            skill: SKILL_LOCOMOTION.to_owned(),
            kind: ActionGoalKind::Waypoint {
                dx_local,
                dy_local,
                dyaw_local,
                target_com_height: None,
                upper_6dof: [0.0; 6],
            },
            timeout_s: None,
        }
    }

    /// Builds a 3C body-velocity goal routed to `"locomotion"`.
    #[must_use]
    pub fn velocity(
        goal_id: Option<String>,
        vx: f32,
        vy: f32,
        vyaw: f32,
        duration_s: Option<f64>,
    ) -> Self {
        Self {
            goal_id,
            skill: SKILL_LOCOMOTION.to_owned(),
            kind: ActionGoalKind::Velocity {
                vx,
                vy,
                vyaw,
                target_com_height: None,
                upper_6dof: [0.0; 6],
                duration_s,
            },
            timeout_s: None,
        }
    }

    /// Builds a cargo manipulation goal routed to `"pickup"`.
    #[must_use]
    pub fn pickup(goal_id: Option<String>, goal: PickupGoal) -> Self {
        Self {
            goal_id,
            skill: SKILL_PICKUP.to_owned(),
            kind: ActionGoalKind::Pickup(goal),
            timeout_s: None,
        }
    }

    /// Builds an explicit stand-up recovery goal routed to `"standup"`.
    #[must_use]
    pub fn standup(goal_id: Option<String>) -> Self {
        Self {
            goal_id,
            skill: SKILL_STANDUP.to_owned(),
            kind: ActionGoalKind::Standup,
            timeout_s: None,
        }
    }

    /// Builds an extensible skill goal (e.g. `"jump"` or custom skill).
    #[must_use]
    pub fn custom_skill(
        goal_id: Option<String>,
        skill: impl Into<String>,
        vx: f32,
        vy: f32,
        vyaw: f32,
        reserved_jump: f32,
        duration_s: Option<f64>,
    ) -> Self {
        Self {
            goal_id,
            skill: skill.into(),
            kind: ActionGoalKind::Skill {
                vx,
                vy,
                vyaw,
                target_com_height: None,
                upper_6dof: [0.0; 6],
                reserved_jump,
                duration_s,
            },
            timeout_s: None,
        }
    }
}

/// Standardized ROS 2 Action feedback payload emitted by `send_goal` / `cancel_goal` / `get_feedback`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionGoalFeedback {
    /// Active or most recent goal identifier.
    pub goal_id: Option<String>,
    /// Current lifecycle state (`IDLE`, `ACTIVE`, `SUCCEEDED`, `CANCELED`, `PREEMPTED_BY_STANDUP`, `SAFE_HOLD`, `ABORTED_SAFETY`).
    pub status: ActionGoalStatus,
    /// Active skill slot serving the cerebellum (`"standup"`, `"locomotion"`, `"pickup"`, `"jump"`, `"neutral_hold"`).
    pub active_skill: String,
    /// Residual planar distance to the goal target (m).
    pub remaining_xy_m: f32,
    /// Residual heading angle to the goal target (rad).
    pub remaining_yaw_rad: f32,
    /// Elapsed simulation time since goal start (s).
    pub elapsed_s: f64,
    /// Reason string when in `SAFE_HOLD` (or `ABORTED_SAFETY`), `None` otherwise.
    pub hold_reason: Option<String>,
    /// Optional pickup manipulation phase when a pickup goal is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pickup_phase: Option<PickupPhase>,
}

/// Distilled 4-D terrain geometry summary extracted from the `17 x 11` local height scan.
///
/// Field declaration order MUST remain exact to guarantee deterministic JSON key ordering:
/// `["ahead_max_step_m", "ahead_min_drop_m", "slope_deg", "extero_valid"]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct System15TerrainSummary {
    /// Maximum positive upward step ahead of the robot relative to local support ground (m, `>= 0`).
    pub ahead_max_step_m: f32,
    /// Minimum relative drop / trench depth ahead of the robot relative to local support ground (m, `<= 0`).
    pub ahead_min_drop_m: f32,
    /// Estimated longitudinal terrain pitch slope ahead along robot `+X` (deg; positive = uphill).
    pub slope_deg: f32,
    /// True when perceptive height-scan measurements are valid; false under blind dropout.
    pub extero_valid: bool,
}

impl Default for System15TerrainSummary {
    fn default() -> Self {
        Self {
            ahead_max_step_m: 0.0,
            ahead_min_drop_m: 0.0,
            slope_deg: 0.0,
            extero_valid: false,
        }
    }
}

/// Distills a `17 x 11` ego-yaw height scan into the 4-D [`System15TerrainSummary`].
///
/// Matches Python `v3/runtime/protocol.py:distill_terrain_summary` bit-for-bit:
/// - Any non-finite cell marks the whole summary `extero_valid = false` with zeros.
/// - Local support reference: 3x3 (`ix=3..6, iy=4..7`), fallback 5x5 (`2..7, 3..8`), fallback global.
/// - Forward corridor: `ix=5..17, iy=2..9` (`x in [+0.10, +1.20]`, `y in [-0.30, +0.30]`).
/// - Longitudinal slope regression window: `ix=4..12, iy=3..8` (`x in [0.00, +0.70]`, `y in [-0.20, +0.20]`).
#[must_use]
pub fn distill_terrain_summary(
    height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
    extero_valid: f32,
) -> System15TerrainSummary {
    if extero_valid <= 0.5 {
        return System15TerrainSummary::default();
    }
    let Some(scan) = height_scan else {
        return System15TerrainSummary::default();
    };
    if scan.iter().any(|v| !v.is_finite()) {
        return System15TerrainSummary::default();
    }

    let base_h = mean_valid_patch(scan, 3..6, 4..7)
        .or_else(|| mean_valid_patch(scan, 2..7, 3..8))
        .or_else(|| mean_valid_patch(scan, 0..V3_HEIGHT_SCAN_NX, 0..V3_HEIGHT_SCAN_NY))
        .unwrap_or(0.0);

    // Forward corridor: x in [+0.10, +1.20] m (`ix in 5..17`), y in [-0.30, +0.30] m (`iy in 2..9`).
    let mut ahead_max_step = 0.0_f32;
    let mut ahead_min_drop = 0.0_f32;
    for ix in 5..V3_HEIGHT_SCAN_NX {
        for iy in 2..9 {
            let v = scan[ix * V3_HEIGHT_SCAN_NY + iy];
            let rel = v - base_h;
            if v > -0.95 && rel > ahead_max_step {
                ahead_max_step = rel;
            }
            if rel < ahead_min_drop {
                ahead_min_drop = rel;
            }
        }
    }

    // Center-strip longitudinal slope along ego +X (`ix in 4..12`, `iy in 3..8`).
    let mut n = 0.0_f64;
    let mut sum_x = 0.0_f64;
    let mut sum_h = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xh = 0.0_f64;
    for ix in 4..12 {
        let x = ((ix as i32 - 4) as f64) * f64::from(V3_HEIGHT_SCAN_STEP_M);
        for iy in 3..8 {
            let v = scan[ix * V3_HEIGHT_SCAN_NY + iy];
            if v > -0.95 {
                let h = f64::from(v);
                n += 1.0;
                sum_x += x;
                sum_h += h;
                sum_xx += x * x;
                sum_xh += x * h;
            }
        }
    }
    let slope_deg = if n >= 2.0 {
        let denom = n * sum_xx - sum_x * sum_x;
        if denom > 1.0e-8 {
            let dz_dx = (n * sum_xh - sum_x * sum_h) / denom;
            dz_dx.atan().to_degrees() as f32
        } else {
            0.0
        }
    } else {
        0.0
    };

    System15TerrainSummary {
        ahead_max_step_m: ahead_max_step,
        ahead_min_drop_m: ahead_min_drop,
        slope_deg,
        extero_valid: true,
    }
}

fn mean_valid_patch(
    scan: &[f32; V3_HEIGHT_SCAN_DIM],
    ix_range: std::ops::Range<usize>,
    iy_range: std::ops::Range<usize>,
) -> Option<f32> {
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for ix in ix_range {
        if ix >= V3_HEIGHT_SCAN_NX {
            continue;
        }
        for iy in iy_range.clone() {
            if iy >= V3_HEIGHT_SCAN_NY {
                continue;
            }
            let v = scan[ix * V3_HEIGHT_SCAN_NY + iy];
            if v.is_finite() && v > -0.95 {
                sum += f64::from(v);
                count += 1;
            }
        }
    }
    if count > 0 {
        Some((sum / count as f64) as f32)
    } else {
        None
    }
}

/// Optional physical & timing signals supplied by the host physics engine (Rapier/MuJoCo)
/// to populate [`System15State`] without altering the core [`crate::goose::GooseSensorInput`] struct.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct V3System15Sensors {
    /// Torso CoM height above local support surface (m).
    pub com_height_m: f32,
    /// Body-frame velocity `[vx, vy, vyaw]` (m/s, m/s, rad/s).
    pub vel_body_mps: [f32; 3],
    /// Head/beak contact force magnitude (N).
    pub hb_force_n: f32,
    /// Peak actuator thermal ratio across all 18 joints (`0.0..1.0+`).
    pub max_thermal: f32,
    /// Positive mechanical joint power sum (W).
    pub positive_power_w: f32,
    /// True when self-penetration check is satisfied (`min_dist >= self_penetration_tol_m`).
    pub self_pen_ok: bool,
    /// Optional simulation clock override (s); defaults to `tick_seq * V3_POLICY_DT`.
    pub sim_time_s_override: Option<f64>,
    /// Optional monotonic host wall timestamp override (ms); defaults to UNIX epoch ms.
    pub wall_ts_ms_override: Option<u64>,
}

impl Default for V3System15Sensors {
    fn default() -> Self {
        Self {
            com_height_m: V3_NOMINAL_TARGET_COM_HEIGHT_M,
            vel_body_mps: [0.0; 3],
            hb_force_n: 0.0,
            max_thermal: 0.0,
            positive_power_w: 0.0,
            self_pen_ok: true,
            sim_time_s_override: None,
            wall_ts_ms_override: None,
        }
    }
}

/// Fixed-schema, deterministic key-order System 1.5 state summary (`goose-v3-sys15-v1`).
///
/// Field declaration order MUST remain exact (23 top-level keys, omitting raw 18-D `targets_rad`):
/// `["schema_version", "tick_seq", "sim_time_s", "wall_ts_ms", "goal_id", "goal_status",
/// "active_skill", "policy_mode", "derate_level", "up_z", "com_height_m", "vel_body_mps",
/// "foot_contact", "terrain_summary", "all_safe", "hb_force_n", "max_thermal",
/// "positive_power_w", "rom_ok", "self_pen_ok", "fall_streak_ticks", "lease_remaining_s",
/// "hold_reason"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct System15State {
    pub schema_version: String,
    pub tick_seq: u64,
    pub sim_time_s: f64,
    pub wall_ts_ms: u64,
    pub goal_id: Option<String>,
    pub goal_status: ActionGoalStatus,
    pub active_skill: String,
    pub policy_mode: String,
    pub derate_level: DerateLevel,
    pub up_z: f32,
    pub com_height_m: f32,
    pub vel_body_mps: [f32; 3],
    pub foot_contact: [bool; 2],
    pub terrain_summary: System15TerrainSummary,
    pub all_safe: bool,
    pub hb_force_n: f32,
    pub max_thermal: f32,
    pub positive_power_w: f32,
    pub rom_ok: bool,
    pub self_pen_ok: bool,
    pub fall_streak_ticks: usize,
    pub lease_remaining_s: f64,
    pub hold_reason: Option<String>,
}

impl System15State {
    /// Returns true only when every floating-point field in this state snapshot is finite.
    #[must_use]
    pub fn all_floats_finite(&self) -> bool {
        self.sim_time_s.is_finite()
            && self.up_z.is_finite()
            && self.com_height_m.is_finite()
            && self.vel_body_mps.iter().all(|v| v.is_finite())
            && self.terrain_summary.ahead_max_step_m.is_finite()
            && self.terrain_summary.ahead_min_drop_m.is_finite()
            && self.terrain_summary.slope_deg.is_finite()
            && self.hb_force_n.is_finite()
            && self.max_thermal.is_finite()
            && self.positive_power_w.is_finite()
            && self.lease_remaining_s.is_finite()
    }

    /// Serializes this snapshot directly to compact JSON preserving exact 23-key + 4-key order,
    /// rejecting any non-finite float (matching Python `json.dumps(..., allow_nan=False)`).
    ///
    /// Note: serializes the struct directly via `serde_json::to_string` (never via `serde_json::Value`
    /// whose default `BTreeMap` would sort keys alphabetically).
    pub fn to_json_string(&self) -> Result<String, serde_json::Error> {
        if !self.all_floats_finite() {
            return Err(serde::ser::Error::custom(
                "System15State contains non-finite float (NaN/Inf rejected)",
            ));
        }
        serde_json::to_string(self)
    }
}

/// Command lease deadman watchdog tracking freshness of upper-layer commands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommandLeaseWatchdog {
    /// Maximum allowed silence between valid upper-layer commands/heartbeats (s).
    timeout_s: f64,
    /// Simulation timestamp of the most recent valid command/heartbeat (s).
    last_refresh_sim_time_s: Option<f64>,
    /// Whether the watchdog has already tripped on the current lease window.
    expired: bool,
}

impl CommandLeaseWatchdog {
    /// Creates a new lease watchdog with timeout `timeout_s` (clamped nonnegative).
    #[must_use]
    pub fn new(timeout_s: f64) -> Self {
        Self {
            timeout_s: if timeout_s.is_finite() && timeout_s >= 0.0 {
                timeout_s
            } else {
                DEFAULT_CMD_LEASE_TIMEOUT_S
            },
            last_refresh_sim_time_s: None,
            expired: false,
        }
    }

    /// Returns the configured lease timeout in seconds.
    #[must_use]
    pub const fn timeout_s(&self) -> f64 {
        self.timeout_s
    }

    /// Updates the configured lease timeout in seconds.
    pub fn set_timeout_s(&mut self, timeout_s: f64) {
        if timeout_s.is_finite() && timeout_s >= 0.0 {
            self.timeout_s = timeout_s;
        }
    }

    /// Resets lease state (clears expiry and last refresh timestamp).
    pub fn reset(&mut self) {
        self.last_refresh_sim_time_s = None;
        self.expired = false;
    }

    /// Stamps a fresh upper-layer command/heartbeat at `sim_time_s`.
    pub fn refresh(&mut self, sim_time_s: f64) {
        self.last_refresh_sim_time_s = Some(sim_time_s);
        self.expired = false;
    }

    /// Validates an incoming command timestamp `cmd_sim_time_s` against `current_sim_time_s`.
    ///
    /// Rejects non-finite or stale packets (`current_sim_time_s - cmd_sim_time_s > timeout_s`)
    /// by marking the lease expired and returning `false`. Returns `true` when fresh.
    pub fn refresh_checked(&mut self, current_sim_time_s: f64, cmd_sim_time_s: f64) -> bool {
        if !cmd_sim_time_s.is_finite()
            || !current_sim_time_s.is_finite()
            || (current_sim_time_s - cmd_sim_time_s) > self.timeout_s + 1.0e-9
        {
            self.expired = true;
            return false;
        }
        let clamped_t = cmd_sim_time_s.min(current_sim_time_s);
        if let Some(prev_t) = self.last_refresh_sim_time_s {
            if clamped_t + 1.0e-9 < prev_t {
                // Out-of-order older packet: do not advance lease; check existing freshness.
                return !self.check_expired(current_sim_time_s);
            }
        }
        self.last_refresh_sim_time_s = Some(clamped_t);
        self.expired = false;
        true
    }

    /// Returns remaining lease time in seconds (`>= 0.0`) at `current_sim_time_s`.
    #[must_use]
    pub fn remaining_s(&self, current_sim_time_s: f64) -> f64 {
        if self.expired {
            return 0.0;
        }
        match self.last_refresh_sim_time_s {
            Some(last_t) => (self.timeout_s - (current_sim_time_s - last_t).max(0.0)).max(0.0),
            None => self.timeout_s,
        }
    }

    /// Evaluates whether the lease has expired at `current_sim_time_s`.
    ///
    /// Returns `true` if expired (stamping `self.expired = true`), `false` while valid.
    pub fn check_expired(&mut self, current_sim_time_s: f64) -> bool {
        let Some(last_t) = self.last_refresh_sim_time_s else {
            return false;
        };
        if (current_sim_time_s - last_t) > self.timeout_s + 1.0e-9 {
            self.expired = true;
            true
        } else {
            false
        }
    }

    /// Returns whether the watchdog is currently in the expired state.
    #[must_use]
    pub const fn is_expired(&self) -> bool {
        self.expired
    }
}

/// Returns current host UNIX epoch timestamp in milliseconds, clamped monotonically against `floor_ms`.
#[must_use]
pub fn monotonic_wall_ts_ms(floor_ms: u64) -> u64 {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    now_ms.max(floor_ms)
}

#[cfg(test)]
mod tests {
    use std::fmt;

    use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};

    use super::*;

    /// Custom serde visitor extracting exact wire-order JSON object keys (without BTreeMap sorting).
    struct WireKeyTree {
        top_keys: Vec<String>,
        terrain_keys: Vec<String>,
    }

    struct TopLevelKeyVisitor;

    impl<'de> Visitor<'de> for TopLevelKeyVisitor {
        type Value = WireKeyTree;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a System15State JSON object")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut top_keys = Vec::new();
            let mut terrain_keys = Vec::new();
            while let Some(key) = map.next_key::<String>()? {
                if key == "terrain_summary" {
                    terrain_keys = map.next_value_seed(FlatKeyCollector)?;
                } else {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
                top_keys.push(key);
            }
            Ok(WireKeyTree {
                top_keys,
                terrain_keys,
            })
        }
    }

    struct FlatKeyCollector;

    impl<'de> DeserializeSeed<'de> for FlatKeyCollector {
        type Value = Vec<String>;

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_map(self)
        }
    }

    impl<'de> Visitor<'de> for FlatKeyCollector {
        type Value = Vec<String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a flat JSON object")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut keys = Vec::new();
            while let Some(key) = map.next_key::<String>()? {
                let _ = map.next_value::<IgnoredAny>()?;
                keys.push(key);
            }
            Ok(keys)
        }
    }

    #[test]
    fn derate_level_and_action_goal_status_serialize_exact_uppercase_strings() {
        let derates = [
            (DerateLevel::Normal, "\"NORMAL\"", 1.0_f32),
            (DerateLevel::Cautious, "\"CAUTIOUS\"", 0.6_f32),
            (DerateLevel::Crawl, "\"CRAWL\"", 0.3_f32),
            (DerateLevel::Hold, "\"HOLD\"", 0.0_f32),
        ];
        for (level, expected_json, expected_scale) in derates {
            let serialized = serde_json::to_string(&level).expect("serialize DerateLevel");
            assert_eq!(serialized, expected_json);
            assert!((level.scale() - expected_scale).abs() < 1.0e-6);
            assert_eq!(
                DerateLevel::from_str_name(level.as_str()),
                Some(level),
                "round-trip from_str_name"
            );
            let parsed: DerateLevel =
                serde_json::from_str(&serialized).expect("deserialize DerateLevel");
            assert_eq!(parsed, level);
        }

        let statuses = [
            (ActionGoalStatus::Idle, "\"IDLE\""),
            (ActionGoalStatus::Active, "\"ACTIVE\""),
            (ActionGoalStatus::Succeeded, "\"SUCCEEDED\""),
            (ActionGoalStatus::Canceled, "\"CANCELED\""),
            (
                ActionGoalStatus::PreemptedByStandup,
                "\"PREEMPTED_BY_STANDUP\"",
            ),
            (ActionGoalStatus::SafeHold, "\"SAFE_HOLD\""),
            (ActionGoalStatus::AbortedSafety, "\"ABORTED_SAFETY\""),
        ];
        for (status, expected_json) in statuses {
            let serialized = serde_json::to_string(&status).expect("serialize ActionGoalStatus");
            assert_eq!(serialized, expected_json);
            let parsed: ActionGoalStatus =
                serde_json::from_str(&serialized).expect("deserialize ActionGoalStatus");
            assert_eq!(parsed, status);
        }
        assert!(!ActionGoalStatus::SafeHold.is_terminal());
        assert!(!ActionGoalStatus::Idle.is_terminal());
        assert!(!ActionGoalStatus::Active.is_terminal());
        assert!(ActionGoalStatus::Succeeded.is_terminal());
        assert!(ActionGoalStatus::Canceled.is_terminal());
        assert!(ActionGoalStatus::PreemptedByStandup.is_terminal());
        assert!(ActionGoalStatus::AbortedSafety.is_terminal());
    }

    #[test]
    fn system15_state_json_has_exact_23_top_level_and_4_terrain_keys_in_wire_order() {
        let state = System15State {
            schema_version: SYSTEM15_SCHEMA_VERSION.to_owned(),
            tick_seq: 42,
            sim_time_s: 0.84,
            wall_ts_ms: 1_765_900_000_000,
            goal_id: Some("goal-7".to_owned()),
            goal_status: ActionGoalStatus::Active,
            active_skill: SKILL_LOCOMOTION.to_owned(),
            policy_mode: "locomotion".to_owned(),
            derate_level: DerateLevel::Cautious,
            up_z: 0.99,
            com_height_m: 0.326,
            vel_body_mps: [0.25, -0.02, 0.10],
            foot_contact: [true, false],
            terrain_summary: System15TerrainSummary {
                ahead_max_step_m: 0.10,
                ahead_min_drop_m: -0.05,
                slope_deg: 7.5,
                extero_valid: true,
            },
            all_safe: true,
            hb_force_n: 0.0,
            max_thermal: 0.22,
            positive_power_w: 45.0,
            rom_ok: true,
            self_pen_ok: true,
            fall_streak_ticks: 0,
            lease_remaining_s: 0.42,
            hold_reason: None,
        };

        let json = state.to_json_string().expect("serialize System15State");
        assert!(
            !json.contains("targets_rad"),
            "System15State JSON must omit raw 18-D targets_rad"
        );
        let mut de = serde_json::Deserializer::from_str(&json);
        let tree = de
            .deserialize_map(TopLevelKeyVisitor)
            .expect("collect wire keys");

        assert_eq!(tree.top_keys.len(), 23);
        let expected_top: Vec<String> = SYSTEM15_TOP_LEVEL_KEYS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(tree.top_keys, expected_top);

        assert_eq!(tree.terrain_keys.len(), 4);
        let expected_terrain: Vec<String> = SYSTEM15_TERRAIN_SUMMARY_KEYS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(tree.terrain_keys, expected_terrain);

        let roundtrip: System15State =
            serde_json::from_str(&json).expect("round-trip deserialize System15State");
        assert_eq!(roundtrip, state);

        // Non-finite floats MUST be rejected (no JSON `null` emission).
        let mut nan_state = state.clone();
        nan_state.up_z = f32::NAN;
        assert!(nan_state.to_json_string().is_err());
        let mut inf_state = state;
        inf_state.positive_power_w = f32::INFINITY;
        assert!(inf_state.to_json_string().is_err());
    }

    #[test]
    fn distill_terrain_summary_detects_step_drop_slope_and_blind_mask() {
        // Blind dropout yields all zeros and extero_valid == false.
        let mut scan = [-0.30_f32; V3_HEIGHT_SCAN_DIM];
        let blind = distill_terrain_summary(Some(&scan), 0.0);
        assert!(!blind.extero_valid);
        assert_eq!(blind.ahead_max_step_m, 0.0);
        assert_eq!(blind.ahead_min_drop_m, 0.0);
        assert_eq!(blind.slope_deg, 0.0);

        // Flat terrain: zero step, zero drop, zero slope.
        let flat = distill_terrain_summary(Some(&scan), 1.0);
        assert!(flat.extero_valid);
        assert!(flat.ahead_max_step_m.abs() < 1.0e-6);
        assert!(flat.ahead_min_drop_m.abs() < 1.0e-6);
        assert!(flat.slope_deg.abs() < 1.0e-4);

        // Step up (+0.12 m at ix=10, iy=5) and trench drop (-0.45 m at ix=12, iy=5).
        scan[10 * V3_HEIGHT_SCAN_NY + 5] = -0.18;
        scan[12 * V3_HEIGHT_SCAN_NY + 5] = -0.75;
        let stepped = distill_terrain_summary(Some(&scan), 1.0);
        assert!((stepped.ahead_max_step_m - 0.12).abs() < 1.0e-4);
        assert!((stepped.ahead_min_drop_m - (-0.45)).abs() < 1.0e-4);

        // Uniform 10 deg uphill ramp along ego +X.
        let mut ramp = [0.0_f32; V3_HEIGHT_SCAN_DIM];
        let slope_rad = 10.0_f32.to_radians();
        for ix in 0..V3_HEIGHT_SCAN_NX {
            let x = (ix as i32 - 4) as f32 * V3_HEIGHT_SCAN_STEP_M;
            let h = (-0.30 + x * slope_rad.tan()).clamp(-1.0, 0.6);
            for iy in 0..V3_HEIGHT_SCAN_NY {
                ramp[ix * V3_HEIGHT_SCAN_NY + iy] = h;
            }
        }
        let sloped = distill_terrain_summary(Some(&ramp), 1.0);
        assert!(
            (sloped.slope_deg - 10.0).abs() < 0.15,
            "slope={}",
            sloped.slope_deg
        );

        // Any NaN/Inf in scan marks entire terrain summary invalid (`extero_valid = false`).
        let mut nan_scan = ramp;
        nan_scan[0] = f32::NAN;
        let invalid = distill_terrain_summary(Some(&nan_scan), 1.0);
        assert!(!invalid.extero_valid);
        assert_eq!(invalid.ahead_max_step_m, 0.0);
        assert_eq!(invalid.ahead_min_drop_m, 0.0);
        assert_eq!(invalid.slope_deg, 0.0);
    }

    #[test]
    fn command_lease_watchdog_tracks_remaining_and_expires() {
        let mut wd = CommandLeaseWatchdog::new(DEFAULT_CMD_LEASE_TIMEOUT_S);
        assert!((wd.timeout_s() - 0.5).abs() < 1.0e-9);
        wd.refresh(1.0);
        assert!(!wd.check_expired(1.4));
        assert!((wd.remaining_s(1.4) - 0.1).abs() < 1.0e-9);
        assert!(wd.check_expired(1.52));
        assert!(wd.is_expired());
        assert_eq!(wd.remaining_s(1.6), 0.0);

        wd.refresh(1.6);
        assert!(!wd.is_expired());
        assert!((wd.remaining_s(1.6) - 0.5).abs() < 1.0e-9);

        // Stale cmd_sim_time_s (> timeout_s old) is rejected and marks lease expired.
        assert!(!wd.refresh_checked(2.5, 1.8));
        assert!(wd.is_expired());
        assert!(wd.refresh_checked(2.5, 2.4));
        assert!(!wd.is_expired());
        assert!((wd.remaining_s(2.5) - 0.4).abs() < 1.0e-9);
    }

    #[test]
    fn pickup_goal_adapter_covers_all_phases_and_cargo_offsets() {
        let mut adapter = PickupGoalAdapter::new();
        assert_eq!(
            PickupCargoKind::Standard.tab_local_offset(),
            [-0.031, 0.0, 0.003]
        );
        assert_eq!(
            PickupCargoKind::Blue.tab_local_offset(),
            [-0.028, 0.0, 0.001]
        );
        assert_eq!(
            PickupCargoKind::Red.tab_local_offset(),
            [-0.040, 0.0, 0.001]
        );

        // 1. Far cargo -> APPROACHING with quiet beak & locomotion mode.
        let far_pick = PickupGoal {
            x_local: 0.90,
            y_local: 0.05,
            z_local: 0.04,
            yaw_local: 0.0,
            operation: PickupOperation::Pick,
            cargo_kind: PickupCargoKind::Blue,
            grasp_toggle: true,
        };
        let out_app = adapter.step(&far_pick, &PickupStateInput::default());
        assert_eq!(out_app.phase, PickupPhase::Approaching);
        assert_eq!(out_app.command.mode, GooseMode::Locomotion);
        assert!(out_app.command.vx > 0.1);
        assert_eq!(out_app.command.upper_6dof[5], 0.0);
        assert!((out_app.command.target_com_height - V3_PICKUP_NOMINAL_COM_H).abs() < 1.0e-6);

        // 2. At standoff -> SQUATTING with V3_PICKUP_SQUAT_COM_H and open beak while descending.
        let near_pick = PickupGoal {
            x_local: 0.27,
            y_local: 0.0,
            z_local: 0.04,
            yaw_local: 0.0,
            operation: PickupOperation::Pick,
            cargo_kind: PickupCargoKind::Standard,
            grasp_toggle: true,
        };
        let out_sq_desc = adapter.step(
            &near_pick,
            &PickupStateInput {
                com_height_m: 0.28,
                grasp_detected: false,
                cargo_clearance_m: 0.0,
            },
        );
        assert_eq!(out_sq_desc.phase, PickupPhase::Squatting);
        assert_eq!(out_sq_desc.command.mode, GooseMode::Stand);
        assert!((out_sq_desc.command.target_com_height - V3_PICKUP_SQUAT_COM_H).abs() < 1.0e-6);
        assert!(out_sq_desc.command.upper_6dof[5] < -0.5);

        // At squat bottom with grasp_toggle=true -> beak commands pinch (-0.05).
        let out_sq_pinch = adapter.step(
            &near_pick,
            &PickupStateInput {
                com_height_m: 0.16,
                grasp_detected: false,
                cargo_clearance_m: 0.0,
            },
        );
        assert_eq!(out_sq_pinch.phase, PickupPhase::Squatting);
        assert!((out_sq_pinch.command.upper_6dof[5] - (-0.05)).abs() < 1.0e-6);

        // 3. Dual-pad grasp detected at low height -> GRASPED, rising to nominal height.
        let out_grasped = adapter.step(
            &near_pick,
            &PickupStateInput {
                com_height_m: 0.20,
                grasp_detected: true,
                cargo_clearance_m: 0.02,
            },
        );
        assert_eq!(out_grasped.phase, PickupPhase::Grasped);
        assert!((out_grasped.command.target_com_height - V3_PICKUP_NOMINAL_COM_H).abs() < 1.0e-6);

        // 4. Upright height (>= 0.25 m) + cargo clearance -> LIFTED & done.
        let out_lifted = adapter.step(
            &near_pick,
            &PickupStateInput {
                com_height_m: 0.26,
                grasp_detected: true,
                cargo_clearance_m: 0.05,
            },
        );
        assert_eq!(out_lifted.phase, PickupPhase::Lifted);
        assert!(out_lifted.done);

        // Pick with grasp_detected=true && grasp_toggle=false opens/zeroes beak cleanly.
        let mut release_pick = near_pick;
        release_pick.grasp_toggle = false;
        let out_rel = adapter.step(
            &release_pick,
            &PickupStateInput {
                com_height_m: 0.26,
                grasp_detected: true,
                cargo_clearance_m: 0.05,
            },
        );
        assert_eq!(out_rel.phase, PickupPhase::Grasped);
        assert_eq!(out_rel.command.upper_6dof[5], 0.0);

        // 5. Unexpected grasp loss while holding -> DROPPED.
        let out_dropped = adapter.step(
            &near_pick,
            &PickupStateInput {
                com_height_m: 0.32,
                grasp_detected: false,
                cargo_clearance_m: 0.0,
            },
        );
        assert_eq!(out_dropped.phase, PickupPhase::Dropped);

        // 6. Place at zone with release -> PLACED, nominal 0.326 m, zero upper_6dof, done=true.
        adapter.reset();
        let place_goal = PickupGoal {
            x_local: 0.04,
            y_local: 0.01,
            z_local: 0.02,
            yaw_local: 0.0,
            operation: PickupOperation::Place,
            cargo_kind: PickupCargoKind::Red,
            grasp_toggle: false,
        };
        let out_placed = adapter.step(
            &place_goal,
            &PickupStateInput {
                com_height_m: 0.22,
                grasp_detected: false,
                cargo_clearance_m: 0.01,
            },
        );
        assert_eq!(out_placed.phase, PickupPhase::Placed);
        assert_eq!(out_placed.command.mode, GooseMode::Stand);
        assert!((out_placed.command.target_com_height - V3_PICKUP_NOMINAL_COM_H).abs() < 1.0e-6);
        assert_eq!(out_placed.command.upper_6dof, [0.0; 6]);
        assert!(out_placed.done);

        // 7. StandOnly when ungrasped enforces quiet beak (0.0), PLACED, done=true.
        adapter.reset();
        let stand_only = PickupGoal {
            operation: PickupOperation::StandOnly,
            grasp_toggle: true,
            ..PickupGoal::default()
        };
        let out_so = adapter.step(&stand_only, &PickupStateInput::default());
        assert_eq!(out_so.phase, PickupPhase::Placed);
        assert_eq!(out_so.command.upper_6dof[5], 0.0);
        assert!(out_so.done);

        // Verify all 6 PickupPhase variants serialize to exact uppercase strings.
        for (phase, expected) in [
            (PickupPhase::Approaching, "\"APPROACHING\""),
            (PickupPhase::Squatting, "\"SQUATTING\""),
            (PickupPhase::Grasped, "\"GRASPED\""),
            (PickupPhase::Lifted, "\"LIFTED\""),
            (PickupPhase::Placed, "\"PLACED\""),
            (PickupPhase::Dropped, "\"DROPPED\""),
        ] {
            assert_eq!(serde_json::to_string(&phase).expect("ser"), expected);
        }
    }
}
