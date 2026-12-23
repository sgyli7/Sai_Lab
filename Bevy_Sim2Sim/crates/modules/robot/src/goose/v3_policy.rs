//! V3 100 Hz N-skill cerebellar controller, RUA/ROS 2 Action shell, System 1.5 telemetry,
//! command lease watchdog, and ONNX loader for Goose V0.3R3 280 (`V3_ABI_SPEC.md` §1–§6).

use std::collections::{BTreeMap, VecDeque};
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
    PickupStateInput, SKILL_JUMP, SKILL_LOCO_MANIP, SKILL_LOCOMOTION, SKILL_NEUTRAL_HOLD,
    SKILL_PICKUP, SKILL_RUN, SKILL_STANDUP, SYSTEM15_SCHEMA_VERSION, System15State,
    System15TerrainSummary, V3System15Sensors, distill_terrain_summary, monotonic_wall_ts_ms,
    resolve_cmd10_scalar,
};

/// Default cross-policy boundary smoothing duration (50 Hz control ticks).
pub const DEFAULT_V3_BLEND_TICKS: usize = 4;

/// Default maximum target jump per tick during cross-policy boundary blending (rad).
pub const DEFAULT_V3_MAX_BLEND_DELTA_RAD: f32 = 0.15;

/// Default gait clock frequency for `locomotion` and `loco_manip` skills (Hz).
pub const DEFAULT_WALK_PHASE_HZ: f32 = 0.95;

/// Default gait clock frequency for dynamic `run` sprint skill (Hz).
pub const DEFAULT_RUN_PHASE_HZ: f32 = 1.85;

/// Minimum `SPRINT_GATHER` stand-gather ticks on walk actor before aerial run launch.
pub const SPRINT_GATHER_MIN_TICKS: usize = 22;

/// Maximum `SPRINT_GATHER` stand-gather ticks before forcing run transition.
pub const SPRINT_GATHER_MAX_TICKS: usize = 28;

/// Duration of linear `vx` ramp from `SPRINT_VX_RAMP_START_MPS` to target sprint speed (s).
pub const SPRINT_VX_RAMP_S: f64 = 0.25;

/// Initial forward velocity command at the start of `RUN` launch (m/s).
pub const SPRINT_VX_RAMP_START_MPS: f32 = 0.40;

/// Minimum clamped target forward speed in `RUN` mode (m/s).
pub const SPRINT_VX_MIN_MPS: f32 = 0.70;

/// Maximum clamped target forward speed in `RUN` mode (m/s).
pub const SPRINT_VX_MAX_MPS: f32 = 1.00;

/// Symmetric yaw-rate command clamp active during `RUN` sprint (rad/s).
pub const SPRINT_TURN_CLAMP_RAD_S: f32 = 0.25;

/// Minimum `RUN_DECEL` braking ticks before settled early exit to `STAND`.
pub const RUN_STOP_MIN_TICKS: usize = 45;

/// Consecutive settled ticks required for early exit from `RUN_DECEL` to `STAND`.
pub const RUN_STOP_SETTLE_TICKS: usize = 10;

/// Hard upper bound on `RUN_DECEL` braking ticks before exiting to `STAND`/`WALK`.
pub const RUN_STOP_MAX_TICKS: usize = 85;

/// Maximum planar speed (m/s) counted as settled during `RUN_DECEL`.
pub const RUN_STOP_SPEED_MAX_MPS: f32 = 0.12;

/// Maximum yaw rate magnitude (rad/s) counted as settled during `RUN_DECEL`.
pub const RUN_STOP_YAW_RATE_MAX_RAD_S: f32 = 0.25;

/// Minimum torso `up_z` counted as settled during `RUN_DECEL`.
pub const RUN_STOP_UP_Z_MIN: f32 = 0.985;

/// Nominal CoM height enforced unconditionally on the `run` skill (m).
pub const RUN_NOMINAL_COM_HEIGHT_M: f32 = 0.326;

/// Planar speed threshold (m/s) above which `RUN_DECEL` keeps advancing the cyclic gait clock.
pub const RUN_DECEL_CYCLIC_SPEED_MPS: f32 = 0.15;

/// Forward body-velocity threshold (m/s) enabling smooth `RUN_DECEL -> WALK` handoff.
pub const RUN_TO_WALK_HANDOFF_BVX_MPS: f32 = 0.48;

/// Minimum braking ticks in `RUN_DECEL` before handing off to `WALK` when `W` is held.
pub const RUN_TO_WALK_MIN_TICKS: usize = 5;

/// Minimum torso `up_z` required for `RUN_DECEL -> WALK` handoff.
pub const RUN_TO_WALK_UP_Z_MIN: f32 = 0.96;

/// Maximum yaw rate magnitude (rad/s) required for `RUN_DECEL -> WALK` handoff.
pub const RUN_TO_WALK_YAW_RATE_MAX_RAD_S: f32 = 0.45;

/// Default crouch CoM height target (m) applied when `crouch=true` and height is unspecified.
pub const CROUCH_DEFAULT_COM_HEIGHT_M: f32 = 0.220;

/// Reverse `vx` threshold (m/s) routing `S` commands to `loco_manip` when loaded.
pub const OMNI_WBC_REVERSE_VX_THRESHOLD_MPS: f32 = -0.05;

/// Lateral `|vy|` threshold (m/s) routing `Q`/`E` strafe commands to `loco_manip` when loaded.
pub const OMNI_WBC_STRAFE_VY_THRESHOLD_MPS: f32 = 0.05;

/// Maximum forward `vx` (m/s) for lateral strafe routing to `loco_manip` (diagonal `W+Q` stays walk).
pub const OMNI_WBC_STRAFE_MAX_FWD_VX_MPS: f32 = 0.08;

/// Backward `bvx` threshold (m/s) triggering `OMNI_TO_LOCO` momentum bridge.
pub const OMNI_TO_LOCO_TRIGGER_BVX_MPS: f32 = -0.05;

/// Lateral `|bvy|` threshold (m/s) triggering `OMNI_TO_LOCO` momentum bridge.
pub const OMNI_TO_LOCO_TRIGGER_ABS_BVY_MPS: f32 = 0.12;

/// Minimum bridge ticks in `OMNI_TO_LOCO` before settled exit to `locomotion`.
pub const OMNI_TO_LOCO_MIN_TICKS: usize = 15;

/// Hard maximum bridge ticks in `OMNI_TO_LOCO`.
pub const OMNI_TO_LOCO_MAX_TICKS: usize = 40;

/// Consecutive settled ticks required to exit `OMNI_TO_LOCO` early.
pub const OMNI_TO_LOCO_SETTLE_TICKS: usize = 6;

/// Minimum `bvx` (m/s) to settle `OMNI_TO_LOCO` when transitioning to forward `WALK`.
pub const OMNI_TO_LOCO_WALK_MIN_BVX_MPS: f32 = 0.0;

/// Minimum `bvx` (m/s) to settle `OMNI_TO_LOCO` when transitioning to `STAND`.
pub const OMNI_TO_LOCO_STAND_MIN_BVX_MPS: f32 = -0.06;

/// Maximum `|bvy|` (m/s) allowed to settle `OMNI_TO_LOCO`.
pub const OMNI_TO_LOCO_MAX_ABS_BVY_MPS: f32 = 0.25;

/// Minimum torso `up_z` gate during `OMNI_TO_LOCO` bridge.
pub const OMNI_TO_LOCO_UP_Z_MIN: f32 = 0.96;

/// Minimum CoM height (m) gate during `OMNI_TO_LOCO` bridge.
pub const OMNI_TO_LOCO_MIN_HEIGHT_M: f32 = 0.295;

/// Exponential moving average smoothing factor for `omni_bvx_ema` / `omni_bvy_ema`.
pub const OMNI_VEL_EMA_ALPHA: f32 = 0.25;

/// Terrain slope magnitude (deg) above which `RUN` / `SPRINT_GATHER` falls back to perceptive `WALK`.
pub const SPRINT_MAX_SLOPE_DEG: f32 = 7.0;

/// Forward step-up height (m) above which `RUN` / `SPRINT_GATHER` falls back to perceptive `WALK`.
pub const SPRINT_MAX_STEP_M: f32 = 0.045;

/// Forward drop-off magnitude (m) above which `RUN` / `SPRINT_GATHER` falls back to perceptive `WALK`.
pub const SPRINT_MAX_DROP_M: f32 = 0.055;

/// Local 5x5 support-plane RMS roughness (m) above which `RUN` / `SPRINT_GATHER` falls back to `WALK`.
pub const SPRINT_MAX_PLANE_RMS_M: f32 = 0.015;

/// Minimum torso `up_z` allowed during `RUN` / `SPRINT_GATHER` (flat sprint min measured ~0.962).
pub const SPRINT_MIN_UP_Z: f32 = 0.90;

/// Maximum `|pitch_rate|` (rad/s) allowed during `RUN` / `SPRINT_GATHER` (flat sprint max ~2.19).
pub const SPRINT_MAX_PITCH_RATE_RAD_S: f32 = 3.5;

/// Maximum `|roll_rate|` (rad/s) allowed during `RUN` / `SPRINT_GATHER` (flat sprint max ~3.48).
pub const SPRINT_MAX_ROLL_RATE_RAD_S: f32 = 5.0;

/// Maximum `|bvy|` (m/s) allowed during `RUN` / `SPRINT_GATHER` (flat sprint max ~1.07).
pub const SPRINT_MAX_ABS_BVY_MPS: f32 = 1.35;

/// Cooldown hysteresis (50 Hz ticks = 0.50 s) blocking sprint re-entry after terrain/stability fallback.
pub const SPRINT_FALLBACK_COOLDOWN_TICKS: usize = 25;

/// Safe walk speed ceiling (m/s) while `Shift+W` is held during sprint fallback on rough terrain.
pub const SPRINT_FALLBACK_WALK_VX_MPS: f32 = 0.45;

/// Minimum braking ticks before emergency `RUN_DECEL -> WALK` handoff when `sprint` fallback is active.
pub const SPRINT_FALLBACK_DECEL_MIN_TICKS: usize = 20;

/// Forward speed limit (m/s) allowing emergency fallback handoff from `RUN_DECEL` to `WALK`.
pub const SPRINT_FALLBACK_DECEL_MAX_BVX_MPS: f32 = 0.55;

/// Minimum `up_z` allowing emergency fallback handoff from `RUN_DECEL` to `WALK`.
pub const SPRINT_FALLBACK_DECEL_MIN_UP_Z: f32 = 0.85;

/// Pure reverse speed ceiling (m/s) inside `loco_manip_wbc_v3.onnx` calm reverse sweet spot.
pub const OMNI_PURE_MAX_REVERSE_VX_MPS: f32 = 0.22;

/// Reverse body-velocity magnitude (m/s) above which the reverse governor throttles `vx` toward 0.
pub const OMNI_REVERSE_GOV_START_MPS: f32 = 0.40;

/// Proportional damping gain (s/m scaled) throttling reverse `vx` when `-bvx > OMNI_REVERSE_GOV_START_MPS`.
pub const OMNI_REVERSE_GOV_GAIN: f32 = 0.80;

/// Combo reverse speed ceiling (m/s) inside `loco_manip_wbc_v3.onnx` `is_combo` range `[-0.25, +0.35]`.
pub const OMNI_COMBO_MAX_REVERSE_VX_MPS: f32 = 0.22;

/// Yaw-rate magnitude clamp (rad/s) while reversing with `loco_manip` (`S+A`/`S+D`).
pub const OMNI_REVERSE_MAX_ABS_VYAW_RAD_S: f32 = 0.50;

/// Lateral speed clamp (m/s) while reversing diagonally with `loco_manip` (`S+Q`/`S+E`).
pub const OMNI_REVERSE_MAX_ABS_VY_MPS: f32 = 0.16;

/// Per-tick linear `vx` slew rate (m/s @ 50 Hz = 1.25 m/s^2) entering/varying `loco_manip` velocity.
pub const OMNI_VX_SLEW_PER_TICK: f32 = 0.025;

/// Ramp duration (50 Hz ticks = 0.36 s) accelerating forward `WALK` after exiting `OMNI_TO_LOCO`.
pub const OMNI_EXIT_WALK_RAMP_TICKS: usize = 18;

/// Forward body-velocity threshold (m/s) triggering `LOCO_TO_OMNI` braking bridge before reversing.
pub const LOCO_TO_OMNI_TRIGGER_BVX_MPS: f32 = 0.08;

/// Minimum braking ticks in `LOCO_TO_OMNI` before allowing settled entry into `loco_manip`.
pub const LOCO_TO_OMNI_MIN_TICKS: usize = 8;

/// Hard maximum braking ticks in `LOCO_TO_OMNI`.
pub const LOCO_TO_OMNI_MAX_TICKS: usize = 30;

/// Consecutive settled ticks required to exit `LOCO_TO_OMNI` early.
pub const LOCO_TO_OMNI_SETTLE_TICKS: usize = 4;

/// Maximum `bvx` (m/s) counted as settled in `LOCO_TO_OMNI`.
pub const LOCO_TO_OMNI_MAX_BVX_MPS: f32 = 0.06;

/// Maximum `|bvy|` (m/s) counted as settled in `LOCO_TO_OMNI`.
pub const LOCO_TO_OMNI_MAX_ABS_BVY_MPS: f32 = 0.20;

/// Minimum torso `up_z` counted as settled in `LOCO_TO_OMNI`.
pub const LOCO_TO_OMNI_UP_Z_MIN: f32 = 0.96;

/// Maximum `|pitch_rate|` (rad/s) counted as settled in `LOCO_TO_OMNI`.
pub const LOCO_TO_OMNI_MAX_PITCH_RATE_RAD_S: f32 = 1.2;

fn clamp_omni_command(vx: f32, vy: f32, vyaw: f32) -> (f32, f32, f32) {
    if vx < OMNI_WBC_REVERSE_VX_THRESHOLD_MPS {
        if vyaw.abs() > 0.05 || vy.abs() > 0.05 {
            (
                vx.max(-OMNI_COMBO_MAX_REVERSE_VX_MPS),
                vy.clamp(-OMNI_REVERSE_MAX_ABS_VY_MPS, OMNI_REVERSE_MAX_ABS_VY_MPS),
                vyaw.clamp(
                    -OMNI_REVERSE_MAX_ABS_VYAW_RAD_S,
                    OMNI_REVERSE_MAX_ABS_VYAW_RAD_S,
                ),
            )
        } else {
            (vx.max(-OMNI_PURE_MAX_REVERSE_VX_MPS), vy, vyaw)
        }
    } else {
        (vx, vy, vyaw)
    }
}

/// Default torso `up_z` threshold required to settle out of StandUp recovery (safe on 15 deg slopes).
pub const DEFAULT_STANDUP_RECOVERY_UP_Z: f32 = 0.92;

/// Minimum CoM height above local support surface (m) required to settle out of StandUp recovery.
pub const STANDUP_EXIT_MIN_COM_HEIGHT_M: f32 = 0.24;

/// Maximum planar horizontal speed (m/s) allowed to settle out of StandUp recovery.
pub const STANDUP_EXIT_MAX_SPEED_XY_MPS: f32 = 0.35;

/// Upright settle ticks (50 Hz = 0.24 s) before starting pre-handoff upper-body neutral unfold.
pub const STANDUP_UNFOLD_START_TICKS: usize = 12;

/// Smooth neck/head neutral unfold slew rate (rad/tick @ 50 Hz = 3.0 rad/s) before StandUp -> Locomotion handoff.
pub const STANDUP_UNFOLD_RATE_RAD: f32 = 0.06;

/// Maximum measured |qpos[0..5]| (rad) permitted to exit StandUp into another skill.
pub const STANDUP_EXIT_MAX_UPPER_RAD: f32 = 0.22;

/// Maximum commanded |standup_unfold_targets[0..5]| (rad) considered neutralized for handoff exit.
pub const STANDUP_UNFOLD_CMD_DONE_RAD: f32 = 0.02;

/// Hard tick cap (50 Hz = 0.90 s) for pre-handoff upper-body unfold so a jammed neck never deadlocks StandUp.
pub const STANDUP_UNFOLD_MAX_TICKS: u32 = 45;

/// Local 2D support-plane slope threshold (deg) above which idle StandUp holds balance instead of
/// handing off into static `locomotion(vx=0)` (which is unstable on steep uphill/cross-slopes).
pub const STANDUP_STEEP_SLOPE_HOLD_DEG: f32 = 6.0;

/// Maximum 5x5 local plane-fit RMS residual (m) accepted as a smooth slope (rejects 10+ cm step cliffs).
/// Note: 10 cm step at ix=4 yields RMS ~0.0245 m, while 25 deg soil berm yields RMS ~0.0025-0.0156 m.
pub const STANDUP_STEEP_SLOPE_MAX_PLANE_RMS_M: f32 = 0.020;

/// Minimum commanded |vx|, |vy|, or |vyaw| treated as active player/RUA motion releasing steep-slope hold.
pub const STANDUP_MOTION_CMD_EPS: f32 = 0.05;

/// Post-exit window (50 Hz ticks = 3.0 s) where an idle re-fall latches StandUp calm-hold until motion.
pub const STANDUP_REACTIVE_REFALL_WINDOW_TICKS: u32 = 150;

fn local_support_plane_slope(
    height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
    extero_valid: f32,
) -> (f32, f32) {
    if extero_valid <= 0.5 {
        return (0.0, 0.0);
    }
    let Some(scan) = height_scan else {
        return (0.0, 0.0);
    };
    const NY: usize = 11;
    const STEP_M: f64 = 0.10;
    let mut pts: [(f64, f64, f64); 25] = [(0.0, 0.0, 0.0); 25];
    let mut count = 0_usize;
    let (mut mx, mut my, mut mh) = (0.0_f64, 0.0_f64, 0.0_f64);
    for ix in 2..7 {
        let x = (ix as f64 - 4.0) * STEP_M;
        for iy in 3..8 {
            let v = scan[ix * NY + iy];
            if v.is_finite() && v > -0.95 {
                let y = (iy as f64 - 5.0) * STEP_M;
                let h = f64::from(v);
                pts[count] = (x, y, h);
                mx += x;
                my += y;
                mh += h;
                count += 1;
            }
        }
    }
    if count < 9 {
        return (0.0, 0.0);
    }
    let inv_n = 1.0 / (count as f64);
    mx *= inv_n;
    my *= inv_n;
    mh *= inv_n;
    let (mut sxx, mut syy, mut sxy, mut sxh, mut syh) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &(x, y, h) in &pts[..count] {
        let dx = x - mx;
        let dy = y - my;
        let dh = h - mh;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
        sxh += dx * dh;
        syh += dy * dh;
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1.0e-12 {
        return (0.0, 0.0);
    }
    let bx = (syy * sxh - sxy * syh) / det;
    let by = (sxx * syh - sxy * sxh) / det;
    let mut sum_sq = 0.0_f64;
    for &(x, y, h) in &pts[..count] {
        let r = (h - mh) - (bx * (x - mx) + by * (y - my));
        sum_sq += r * r;
    }
    let slope_deg = bx.hypot(by).atan().to_degrees() as f32;
    let rms_m = (sum_sq * inv_n).sqrt() as f32;
    (slope_deg, rms_m)
}

/// Rolling window length (50 Hz ticks = 1.0 s) monitored by the Stuck-Recovery Reflex Supervisor.
pub const STUCK_WINDOW_TICKS: usize = 50;

/// Minimum StandUp attempt duration (50 Hz ticks = 2.60 s) before triggering stuck recovery.
pub const STUCK_TRIGGER_ATTEMPT_TICKS: u32 = 130;

/// Maximum torso `up_z` below which the robot is considered stuck during StandUp.
pub const STUCK_TRIGGER_MAX_UP_Z: f32 = 0.70;

/// Maximum `up_z` peak-to-peak span across [`STUCK_WINDOW_TICKS`] to detect stagnation.
pub const STUCK_TRIGGER_MAX_UP_Z_SPAN: f32 = 0.10;

/// Maximum `com_height_m` peak-to-peak span (m) across [`STUCK_WINDOW_TICKS`] to detect stagnation.
pub const STUCK_TRIGGER_MAX_COM_H_SPAN_M: f32 = 0.035;

/// Hard StandUp attempt timeout (50 Hz ticks = 3.60 s, safely below 4.0 s deadlock threshold)
/// triggering anti-thrash unstick even when rocking/thrashing violates stagnation span caps.
pub const STUCK_HARD_TIMEOUT_TICKS: u32 = 180;

/// Maximum `up_z` across the last [`STUCK_WINDOW_TICKS`] (1.0 s) below which [`STUCK_HARD_TIMEOUT_TICKS`]
/// unconditionally triggers the Stuck-Recovery Reflex.
pub const STUCK_HARD_MAX_UP_Z: f32 = 0.55;

/// Attempt duration (50 Hz ticks = 3.0 s) before triggering stuck recovery on a motionless
/// wedged/propped pose in the `[0.70, standup_recovery_up_z)` dead zone (or missing foot/CoM).
pub const STUCK_WEDGED_ATTEMPT_TICKS: u32 = 150;

/// Maximum `up_z` peak-to-peak span across [`STUCK_WINDOW_TICKS`] for wedged stagnation detection.
pub const STUCK_WEDGED_MAX_UP_Z_SPAN: f32 = 0.06;

/// Maximum `com_height_m` peak-to-peak span (m) across [`STUCK_WINDOW_TICKS`] for wedged stagnation.
pub const STUCK_WEDGED_MAX_COM_H_SPAN_M: f32 = 0.025;

/// Total Stuck-Recovery Reflex duration (50 Hz ticks = 0.64 s: 16 untuck + 16 roll kick).
pub const UNSTICK_REFLEX_TICKS: u32 = 32;

/// Phase 1 (untuck & unfold) duration inside [`UNSTICK_REFLEX_TICKS`].
pub const UNSTICK_PHASE1_TICKS: u32 = 16;

const fn default_true() -> bool {
    true
}

/// Relative path of the V3 release manifest inside `artifacts/goose_v03r3_ppo_v3`.
pub const V3_RELEASE_MANIFEST_REL_PATH: &str = "release/manifest.json";

/// Optional skill relative `(dir, filename)` mappings matching Python `OPTIONAL_SKILL_RELATIVE_PATHS`.
const OPTIONAL_SKILL_RELATIVE_PATHS: [(&str, &str, &str); 2] = [
    (SKILL_RUN, "run", "run_v3.onnx"),
    (SKILL_LOCO_MANIP, "wbc", "loco_manip_wbc_v3.onnx"),
];

/// Workspace-local fallback path for dynamic `onnxruntime.dll`.
const DEFAULT_LOCAL_ORT_DLL: &str = "third_party/onnxruntime/onnxruntime.dll";

/// Win11 `sailab-sim312` venv `onnxruntime.dll` auto-discovery path.
#[cfg(windows)]
const DEFAULT_WINDOWS_SAILAB_ORT_DLL: &str = r"C:\Users\sgyli\DGX-Restore-20261213\.venvs\sailab-sim312\Lib\site-packages\onnxruntime\capi\onnxruntime.dll";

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
    /// Require at least one foot sole in contact (> 5 N / `foot_contact > 0.5`) to exit StandUp.
    #[serde(default = "default_true")]
    pub require_foot_contact_for_standup_exit: bool,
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
            standup_recovery_up_z: DEFAULT_STANDUP_RECOVERY_UP_Z,
            standup_settle_ticks: 25,
            require_foot_contact_for_standup_exit: true,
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
    /// Dynamic 1.85 Hz sprint & cyclic-clock braking actor (`run/run_v3.onnx`).
    Run,
    /// HOMIE+FALCON+HiWET loco-manipulation WBC actor (`wbc/loco_manip_wbc_v3.onnx`).
    LocoManip,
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
            Self::Run => SKILL_RUN,
            Self::LocoManip => SKILL_LOCO_MANIP,
            Self::NeutralHold => SKILL_NEUTRAL_HOLD,
        }
    }

    /// Maps a canonical or optional skill name string into a [`V3PolicySlot`].
    #[must_use]
    pub fn from_skill_name(name: &str) -> Option<Self> {
        match name {
            SKILL_STANDUP => Some(Self::Standup),
            SKILL_LOCOMOTION => Some(Self::Locomotion),
            SKILL_PICKUP => Some(Self::Pickup),
            SKILL_JUMP => Some(Self::Jump),
            SKILL_RUN => Some(Self::Run),
            SKILL_LOCO_MANIP => Some(Self::LocoManip),
            SKILL_NEUTRAL_HOLD => Some(Self::NeutralHold),
            _ => None,
        }
    }
}

/// Gait handoff state machine mirroring Python `DualPolicyCerebellumRunner.gait_state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum V3GaitState {
    #[default]
    Stand,
    Walk,
    SprintGather,
    Run,
    RunDecel,
    StopBrake,
    StandHold,
    Standup,
}

impl V3GaitState {
    /// Canonical uppercase state label matching Python `DualPolicyCerebellumRunner`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stand => "STAND",
            Self::Walk => "WALK",
            Self::SprintGather => "SPRINT_GATHER",
            Self::Run => "RUN",
            Self::RunDecel => "RUN_DECEL",
            Self::StopBrake => "STOP_BRAKE",
            Self::StandHold => "STAND_HOLD",
            Self::Standup => "STANDUP",
        }
    }

    /// True while inside the sprint launch / run / braking sub-machine.
    #[must_use]
    pub const fn in_run_flow(self) -> bool {
        matches!(
            self,
            Self::SprintGather | Self::Run | Self::RunDecel | Self::StopBrake
        )
    }
}

/// Additive 3C routing options mirroring Python `DualPolicyCerebellumRunner.step_velocity` kwargs.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct V3StepOptions {
    /// `Shift+W` sprint request enabling `SPRINT_GATHER -> RUN -> RUN_DECEL` flow.
    pub sprint: bool,
    /// `C` crouch/sit toggle routing to `loco_manip` when loaded (else `locomotion` height cmd).
    pub crouch: bool,
    /// `7` explicit bilateral `STAND_HOLD` request (distinct from emergency `STANDUP`).
    pub stand_hold: bool,
    /// Optional WBC torso pitch target forwarded on `cmd[10]` (`obs[266]`, clamped to `[-0.10, +0.65]`).
    pub target_torso_pitch_rad: Option<f32>,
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
    /// Whether optional `run` slot currently holds a loaded policy.
    pub run_loaded: bool,
    /// Whether optional `loco_manip` slot currently holds a loaded policy.
    pub loco_manip_loaded: bool,
    /// Active multi-skill gait handoff state (`STAND`, `WALK`, `SPRINT_GATHER`, `RUN`, `RUN_DECEL`, `STAND_HOLD`, `STANDUP`).
    pub gait_state: V3GaitState,
    /// Active per-skill gait clock frequency (Hz).
    pub active_phase_hz: f32,
    /// True while explicit bilateral `STAND_HOLD` (`7`) is engaged.
    pub stand_hold_active: bool,
    /// True on ticks where `RUN_DECEL` kept advancing the cyclic gait clock (`speed_xy > 0.15 m/s`).
    pub run_decel_cyclic_clock: bool,
    /// True while `C` crouch mode is active.
    pub crouch_active: bool,
    /// True while `OMNI_TO_LOCO` momentum/height/tilt bridge is holding `loco_manip`.
    pub omni_bridge_active: bool,
    /// Last `cmd[10]` (`obs[266]`) scalar forwarded (`reserved_jump` or `target_torso_pitch_rad`).
    pub target_torso_pitch_rad: f32,
    /// Optional pickup manipulation phase when `PickupGoalAdapter` is active.
    pub pickup_phase: Option<PickupPhase>,
    /// Number of completed Stuck-Recovery Reflex retries during the current StandUp episode.
    pub standup_retry_count: u32,
    /// True on ticks where the closed-loop Stuck-Recovery Reflex Supervisor overrides StandUp targets.
    pub unstick_reflex_active: bool,
}

/// Discovered V3 ONNX artifact specification and optional receipt metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GooseV3ArtifactSpec {
    /// Target policy role (`"standup"`, `"locomotion"`, `"pickup"`, `"jump"`, `"run"`, `"loco_manip"`, or custom).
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
    /// Optional per-skill gait clock frequency (Hz) from `release/manifest.json` or `policy_v3.json`.
    #[serde(default)]
    pub phase_hz: Option<f32>,
    /// Discovery source tag (e.g. `"release/manifest.json"` or `"artifacts/run/run_v3.onnx"`).
    #[serde(default)]
    pub source: String,
    /// Discovery status tag (e.g. `"certified"`, `"loaded"`, `"override"`).
    #[serde(default)]
    pub status: String,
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
    /// Optional Run actor spec (`run/run_v3.onnx`).
    pub run: Option<GooseV3ArtifactSpec>,
    /// Optional Loco-Manipulation WBC actor spec (`wbc/loco_manip_wbc_v3.onnx`).
    pub loco_manip: Option<GooseV3ArtifactSpec>,
    /// Full deterministic map of discovered skill specs keyed by skill name.
    pub skills: BTreeMap<String, GooseV3ArtifactSpec>,
}

impl GooseV3PolicyRegistry {
    /// Discovers certified V3 ONNX artifacts inside `artifacts_root`.
    ///
    /// Reads `release/manifest.json` when present (strictly verifying `abi_version == 3`,
    /// per-skill SHA-256 digests, and sibling `policy_v3.json` receipts, and honoring explicit
    /// `phase_hz` including `null` for non-cyclic skills such as `standup`).
    /// When `release/manifest.json` is absent, falls back to canonical `<skill>/<skill>_v3.onnx`
    /// plus optional `run/run_v3.onnx` and `wbc/loco_manip_wbc_v3.onnx` layout.
    pub fn discover(artifacts_root: impl AsRef<Path>) -> Result<Self, RobotError> {
        let root = artifacts_root.as_ref().to_path_buf();
        let mut skills = BTreeMap::new();
        let manifest_path = root.join(V3_RELEASE_MANIFEST_REL_PATH);

        if manifest_path.is_file() {
            let text = fs::read_to_string(&manifest_path).map_err(|err| {
                RobotError::Contract(format!(
                    "failed to read V3 release manifest {}: {err}",
                    manifest_path.display()
                ))
            })?;
            let val: serde_json::Value = serde_json::from_str(&text).map_err(|err| {
                RobotError::Contract(format!(
                    "invalid JSON in V3 release manifest {}: {err}",
                    manifest_path.display()
                ))
            })?;
            if let Some(abi) = val.get("abi_version").and_then(|v| v.as_u64()) {
                if abi != u64::from(V3_ABI_VERSION) {
                    return Err(RobotError::Contract(format!(
                        "V3 release manifest {} has abi_version {abi} != {V3_ABI_VERSION}",
                        manifest_path.display()
                    )));
                }
            }
            let manifest_skills = val
                .get("skills")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    RobotError::Contract(format!(
                        "V3 release manifest {} missing 'skills' object",
                        manifest_path.display()
                    ))
                })?;

            for (skill_name, entry) in manifest_skills {
                let rel_onnx = entry
                    .get("onnx_path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        RobotError::Contract(format!(
                            "manifest skill '{skill_name}' missing string 'onnx_path'"
                        ))
                    })?;
                let onnx_path = root.join(rel_onnx);
                if !onnx_path.is_file() {
                    return Err(RobotError::Policy(format!(
                        "manifest skill '{skill_name}' ONNX not found: {}",
                        onnx_path.display()
                    )));
                }
                let bytes = fs::read(&onnx_path).map_err(|err| {
                    RobotError::Policy(format!(
                        "failed to read V3 {skill_name} ONNX {}: {err}",
                        onnx_path.display()
                    ))
                })?;
                let sha256 = sha256_hex(&bytes);
                if let Some(expected_sha) = entry.get("sha256").and_then(|v| v.as_str()) {
                    if !sha256.eq_ignore_ascii_case(expected_sha) {
                        return Err(RobotError::Contract(format!(
                            "V3 manifest SHA-256 mismatch for skill '{skill_name}' ({}): got {sha256}, expected {expected_sha}",
                            onnx_path.display()
                        )));
                    }
                }
                let policy_json = entry
                    .get("policy_json")
                    .and_then(|v| v.as_str())
                    .map(|rel| root.join(rel))
                    .filter(|p| p.is_file())
                    .or_else(|| find_v3_policy_json(&onnx_path));
                let meta =
                    verify_v3_policy_receipt_full(&onnx_path, &sha256, policy_json.as_deref())?;
                // Honor explicit manifest `phase_hz` (including JSON `null` -> `None`).
                let phase_hz = match entry.get("phase_hz") {
                    Some(serde_json::Value::Null) => None,
                    Some(v) => v
                        .as_f64()
                        .map(|f| f as f32)
                        .filter(|f| f.is_finite() && *f > 0.0),
                    None => meta.phase_hz,
                };
                skills.insert(
                    skill_name.clone(),
                    GooseV3ArtifactSpec {
                        slot: skill_name.clone(),
                        onnx_path,
                        sha256,
                        policy_json,
                        action_gain: meta.action_gain,
                        knee_bend_rad: meta.knee_bend_rad,
                        phase_hz,
                        source: format!("{V3_RELEASE_MANIFEST_REL_PATH}:{rel_onnx}"),
                        status: "certified".to_owned(),
                    },
                );
            }
        } else {
            for skill in CANONICAL_V3_SKILLS {
                let rel_file = format!("{skill}_v3.onnx");
                let onnx_path = root.join(skill).join(&rel_file);
                if onnx_path.is_file() {
                    let mut spec = inspect_artifact_spec(skill, &onnx_path)?;
                    spec.source = format!("artifacts/{skill}/{rel_file}");
                    spec.status = "certified".to_owned();
                    skills.insert(skill.to_owned(), spec);
                }
            }
            for (skill, rel_dir, rel_file) in OPTIONAL_SKILL_RELATIVE_PATHS {
                let onnx_path = root.join(rel_dir).join(rel_file);
                if onnx_path.is_file() {
                    let mut spec = inspect_artifact_spec(skill, &onnx_path)?;
                    spec.source = format!("artifacts/{rel_dir}/{rel_file}");
                    spec.status = "certified".to_owned();
                    skills.insert(skill.to_owned(), spec);
                }
            }
        }

        let standup = skills.get(SKILL_STANDUP).cloned();
        let locomotion = skills.get(SKILL_LOCOMOTION).cloned();
        let pickup = skills.get(SKILL_PICKUP).cloned();
        let jump = skills.get(SKILL_JUMP).cloned();
        let run = skills.get(SKILL_RUN).cloned();
        let loco_manip = skills.get(SKILL_LOCO_MANIP).cloned();

        Ok(Self {
            artifacts_root: root,
            standup,
            locomotion,
            pickup,
            jump,
            run,
            loco_manip,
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
            SKILL_RUN => self.run.as_ref(),
            SKILL_LOCO_MANIP => self.loco_manip.as_ref(),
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

/// Parsed metadata extracted from a sibling `policy_v3.json` receipt.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct V3ReceiptMeta {
    action_gain: Option<f32>,
    knee_bend_rad: Option<f32>,
    phase_hz: Option<f32>,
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
    let meta = verify_v3_policy_receipt_full(onnx_path, &sha256, policy_json.as_deref())?;
    Ok(GooseV3ArtifactSpec {
        slot: slot.to_owned(),
        onnx_path: onnx_path.to_path_buf(),
        sha256,
        policy_json,
        action_gain: meta.action_gain,
        knee_bend_rad: meta.knee_bend_rad,
        phase_hz: meta.phase_hz,
        source: "auto".to_owned(),
        status: "loaded".to_owned(),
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
    let meta = verify_v3_policy_receipt_full(onnx_path, onnx_sha256, policy_json)?;
    Ok((meta.action_gain, meta.knee_bend_rad))
}

fn verify_v3_policy_receipt_full(
    onnx_path: &Path,
    onnx_sha256: &str,
    policy_json: Option<&Path>,
) -> Result<V3ReceiptMeta, RobotError> {
    let Some(receipt_path) = policy_json else {
        return Ok(V3ReceiptMeta::default());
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
        "standup_v3.onnx"
            | "locomotion_v3.onnx"
            | "pickup_v3.onnx"
            | "jump_v3.onnx"
            | "run_v3.onnx"
            | "loco_manip_wbc_v3.onnx"
    );
    if let Some(expected_sha) = val.get("actor_sha256").and_then(|v| v.as_str()) {
        if (receipt_actor == file_name || is_canonical)
            && !expected_sha.eq_ignore_ascii_case(onnx_sha256)
        {
            return Err(RobotError::Contract(format!(
                "V3 ONNX {} SHA-256 mismatch against {}",
                onnx_path.display(),
                receipt_path.display()
            )));
        }
    }

    let contract = val.get("actor_contract");
    let metadata = val.get("metadata");
    let action_gain = contract
        .and_then(|c| c.get("action_gain"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let knee_bend_rad = contract
        .and_then(|c| c.get("knee_bend_rad"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let phase_hz = val
        .get("phase_hz")
        .or_else(|| contract.and_then(|c| c.get("phase_hz")))
        .or_else(|| metadata.and_then(|m| m.get("phase_hz")))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0);
    Ok(V3ReceiptMeta {
        action_gain,
        knee_bend_rad,
        phase_hz,
    })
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
        let meta = if verify_receipt {
            verify_v3_policy_receipt_full(path, &sha256, policy_json.as_deref())?
        } else {
            V3ReceiptMeta::default()
        };
        let spec = GooseV3ArtifactSpec {
            slot: slot.to_owned(),
            onnx_path: path.to_path_buf(),
            sha256,
            policy_json,
            action_gain: meta.action_gain,
            knee_bend_rad: meta.knee_bend_rad,
            phase_hz: meta.phase_hz,
            source: "auto".to_owned(),
            status: "loaded".to_owned(),
        };
        Self::load_with_spec_and_bytes(spec, &bytes, ort_library, verify_quiet_beak)
    }

    /// Loads a V3 `.onnx` actor from a pre-discovered [`GooseV3ArtifactSpec`], verifying SHA-256
    /// integrity against `spec.sha256` and preserving manifest `phase_hz` / `source` / `status`.
    pub fn load_from_spec(
        spec: &GooseV3ArtifactSpec,
        ort_library: Option<&Path>,
        verify_receipt: bool,
        verify_quiet_beak: bool,
    ) -> Result<Self, RobotError> {
        let bytes = fs::read(&spec.onnx_path).map_err(|err| {
            RobotError::Policy(format!(
                "failed to read V3 {} ONNX {}: {err}",
                spec.slot,
                spec.onnx_path.display()
            ))
        })?;
        let sha256 = sha256_hex(&bytes);
        if !spec.sha256.is_empty() && !sha256.eq_ignore_ascii_case(&spec.sha256) {
            return Err(RobotError::Contract(format!(
                "V3 ONNX {} SHA-256 mismatch against spec: got {sha256}, expected {}",
                spec.onnx_path.display(),
                spec.sha256
            )));
        }
        let mut resolved = spec.clone();
        resolved.sha256 = sha256;
        if verify_receipt {
            let meta = verify_v3_policy_receipt_full(
                &resolved.onnx_path,
                &resolved.sha256,
                resolved.policy_json.as_deref(),
            )?;
            if resolved.action_gain.is_none() {
                resolved.action_gain = meta.action_gain;
            }
            if resolved.knee_bend_rad.is_none() {
                resolved.knee_bend_rad = meta.knee_bend_rad;
            }
            // Note: do NOT overwrite manifest-explicit `phase_hz = None` (e.g. standup).
            if resolved.source.is_empty() && resolved.phase_hz.is_none() {
                resolved.phase_hz = meta.phase_hz;
            }
        }
        Self::load_with_spec_and_bytes(resolved, &bytes, ort_library, verify_quiet_beak)
    }

    fn load_with_spec_and_bytes(
        spec: GooseV3ArtifactSpec,
        bytes: &[u8],
        ort_library: Option<&Path>,
        verify_quiet_beak: bool,
    ) -> Result<Self, RobotError> {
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
            .commit_from_memory(bytes)
            .map_err(policy_err)?;

        if session.inputs().len() != 1
            || session.outputs().len() != 1
            || session.inputs()[0].name() != "obs"
            || session.outputs()[0].name() != "targets"
        {
            return Err(RobotError::Contract(format!(
                "V3 ONNX {} must expose single input 'obs' and single output 'targets'",
                spec.onnx_path.display()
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

/// Auto-discovers the dynamic ONNX Runtime shared library path on the current host.
///
/// Search order:
/// 1. `ORT_DYLIB_PATH` environment variable (if set and non-empty);
/// 2. `third_party/onnxruntime/onnxruntime.dll` (cwd or workspace-relative);
/// 3. Win11 `sailab-sim312` venv `Lib\site-packages\onnxruntime\capi\onnxruntime.dll`.
#[must_use]
pub fn find_default_ort_dylib() -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("ORT_DYLIB_PATH").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let local_candidates = [
        PathBuf::from(DEFAULT_LOCAL_ORT_DLL),
        PathBuf::from("Bevy_Sim2Sim").join(DEFAULT_LOCAL_ORT_DLL),
        manifest_dir.join("../..").join(DEFAULT_LOCAL_ORT_DLL),
        manifest_dir.join("../../..").join(DEFAULT_LOCAL_ORT_DLL),
    ];
    if let Some(found) = local_candidates.into_iter().find(|p| p.is_file()) {
        return Some(found);
    }
    #[cfg(windows)]
    {
        let venv_dll = PathBuf::from(DEFAULT_WINDOWS_SAILAB_ORT_DLL);
        if venv_dll.is_file() {
            return Some(venv_dll);
        }
    }
    None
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
    if let Some(discovered) = find_default_ort_dylib() {
        let _ = ort::init_from(&discovered)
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
    default_walk_phase_hz: f32,
    default_run_phase_hz: f32,
    skills: SkillRegistry,
    neutral: [f32; V3_NUM_JOINTS],
    history: [[f32; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN],
    history_needs_reinit: bool,
    last_targets: [f32; V3_NUM_JOINTS],
    prev_encoded: [f32; V3_NUM_JOINTS],
    phase: f32,
    active_phase_hz: f32,
    tick_count: u64,
    sim_time_s: f64,
    wall_ts_ms: u64,
    fall_ticks: usize,
    standup_active: bool,
    standup_settled_ticks: usize,
    standup_attempt_ticks: u32,
    standup_retry_count: u32,
    standup_unfold_active: bool,
    standup_unfold_ticks: u32,
    standup_unfold_targets: [f32; 6],
    standup_in_calm_hold: bool,
    standup_hold_until_motion: bool,
    ticks_since_standup_exit: u32,
    unstick_ticks_remaining: u32,
    unstick_roll_sign: f32,
    stuck_up_z_window: VecDeque<f32>,
    stuck_com_h_window: VecDeque<f32>,
    unstick_start_targets: [f32; V3_NUM_JOINTS],
    unstick_phase2_start_targets: [f32; V3_NUM_JOINTS],
    last_unstick_reflex_active: bool,
    active_slot: V3PolicySlot,
    active_skill: String,
    prev_skill: Option<String>,
    last_routed_mode: GooseMode,
    blend_remaining: usize,

    // Wave 7+ 4-skill WALK <-> RUN <-> RUN_DECEL, STAND_HOLD, crouch & OMNI_TO_LOCO bridge state
    gait_state: V3GaitState,
    sprint_gather_ticks: usize,
    sprint_run_ticks: usize,
    run_stop_ticks: usize,
    run_stop_settle_ticks: usize,
    stand_hold_active: bool,
    run_decel_cyclic_clock_active: bool,
    last_run_decel_cyclic_clock: bool,
    crouch_active: bool,
    omni_bridge_active: bool,
    omni_bridge_ticks: usize,
    omni_bridge_settle_ticks: usize,
    omni_bvx_ema: f32,
    omni_bvy_ema: f32,
    loco_to_omni_bridge_active: bool,
    loco_to_omni_bridge_ticks: usize,
    loco_to_omni_bridge_settle_ticks: usize,
    omni_cmd_vx: f32,
    omni_exit_walk_ramp_active: bool,
    omni_exit_walk_ramp_ticks: usize,
    sprint_fallback_cooldown_ticks: usize,
    last_cmd10: f32,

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
            phase_hz: DEFAULT_WALK_PHASE_HZ,
            blend_ticks: DEFAULT_V3_BLEND_TICKS,
            max_blend_delta_rad: DEFAULT_V3_MAX_BLEND_DELTA_RAD,
            default_walk_phase_hz: DEFAULT_WALK_PHASE_HZ,
            default_run_phase_hz: DEFAULT_RUN_PHASE_HZ,
            skills: SkillRegistry::new(),
            neutral,
            history: [[0.0; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN],
            history_needs_reinit: true,
            last_targets: neutral,
            prev_encoded,
            phase: 0.0,
            active_phase_hz: DEFAULT_WALK_PHASE_HZ,
            tick_count: 0,
            sim_time_s: 0.0,
            wall_ts_ms: monotonic_wall_ts_ms(0),
            fall_ticks: 0,
            standup_active: false,
            standup_settled_ticks: 0,
            standup_attempt_ticks: 0,
            standup_retry_count: 0,
            standup_unfold_active: false,
            standup_unfold_ticks: 0,
            standup_unfold_targets: [0.0; 6],
            standup_in_calm_hold: false,
            standup_hold_until_motion: false,
            ticks_since_standup_exit: 1000,
            unstick_ticks_remaining: 0,
            unstick_roll_sign: 1.0,
            stuck_up_z_window: VecDeque::with_capacity(STUCK_WINDOW_TICKS),
            stuck_com_h_window: VecDeque::with_capacity(STUCK_WINDOW_TICKS),
            unstick_start_targets: neutral,
            unstick_phase2_start_targets: neutral,
            last_unstick_reflex_active: false,
            active_slot: V3PolicySlot::NeutralHold,
            active_skill: SKILL_NEUTRAL_HOLD.to_owned(),
            prev_skill: None,
            last_routed_mode: GooseMode::Stand,
            blend_remaining: 0,
            gait_state: V3GaitState::Stand,
            sprint_gather_ticks: 0,
            sprint_run_ticks: 0,
            run_stop_ticks: 0,
            run_stop_settle_ticks: 0,
            stand_hold_active: false,
            run_decel_cyclic_clock_active: false,
            last_run_decel_cyclic_clock: false,
            crouch_active: false,
            omni_bridge_active: false,
            omni_bridge_ticks: 0,
            omni_bridge_settle_ticks: 0,
            omni_bvx_ema: 0.0,
            omni_bvy_ema: 0.0,
            loco_to_omni_bridge_active: false,
            loco_to_omni_bridge_ticks: 0,
            loco_to_omni_bridge_settle_ticks: 0,
            omni_cmd_vx: 0.0,
            omni_exit_walk_ramp_active: false,
            omni_exit_walk_ramp_ticks: 0,
            sprint_fallback_cooldown_ticks: 0,
            last_cmd10: 0.0,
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
    /// (`standup`, `locomotion`, `pickup`, reserved `jump`, `run`, `loco_manip`, and any additional entries).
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
        if let Some(run) = &registry.run {
            to_load
                .entry(SKILL_RUN.to_owned())
                .or_insert_with(|| run.clone());
        }
        if let Some(lm) = &registry.loco_manip {
            to_load
                .entry(SKILL_LOCO_MANIP.to_owned())
                .or_insert_with(|| lm.clone());
        }

        for (skill_name, spec) in to_load {
            let actor = GooseOrtV3Actor::load_from_spec(
                &spec,
                ort_library,
                verify_receipt,
                verify_quiet_beak,
            )?;
            let loaded_spec = actor.spec().clone();
            ctrl.skills
                .register_with_spec(skill_name, Box::new(actor), loaded_spec);
        }
        let walk_hz = ctrl.walk_phase_hz();
        ctrl.phase_hz = walk_hz;
        ctrl.active_phase_hz = walk_hz;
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
        self.history_needs_reinit = true;
        self.last_targets = self.neutral;
        self.prev_encoded = self.targets_codec.encode(&self.neutral);
        self.phase = 0.0;
        let walk_hz = self.walk_phase_hz();
        self.phase_hz = walk_hz;
        self.active_phase_hz = walk_hz;
        self.tick_count = 0;
        self.sim_time_s = 0.0;
        self.wall_ts_ms = monotonic_wall_ts_ms(self.wall_ts_ms);
        self.fall_ticks = 0;
        self.standup_active = false;
        self.standup_hold_until_motion = false;
        self.ticks_since_standup_exit = 1000;
        self.reset_standup_supervisor_state(true);
        self.unstick_start_targets = self.neutral;
        self.unstick_phase2_start_targets = self.neutral;
        self.active_slot = V3PolicySlot::NeutralHold;
        self.active_skill = SKILL_NEUTRAL_HOLD.to_owned();
        self.prev_skill = None;
        self.last_routed_mode = GooseMode::Stand;
        self.blend_remaining = 0;
        self.reset_gait_handoff(V3GaitState::Stand);
        self.stand_hold_active = false;
        self.last_run_decel_cyclic_clock = false;
        self.crouch_active = false;
        self.sprint_fallback_cooldown_ticks = 0;
        self.last_cmd10 = 0.0;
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

    /// Returns whether an optional Run sprint policy is loaded.
    #[must_use]
    pub fn has_run_policy(&self) -> bool {
        self.skills.has_skill(SKILL_RUN)
    }

    /// Returns whether an optional Loco-Manipulation WBC policy is loaded.
    #[must_use]
    pub fn has_loco_manip_policy(&self) -> bool {
        self.skills.has_skill(SKILL_LOCO_MANIP)
    }

    /// Returns the resolved gait clock frequency (Hz) for `skill_name` (matches Python `_skill_phase_hz`).
    #[must_use]
    pub fn skill_phase_hz(&self, skill_name: Option<&str>) -> f32 {
        let key = skill_name.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(SKILL_LOCOMOTION);
        if let Some(hz) = self
            .skills
            .spec(key)
            .and_then(|s| s.phase_hz)
            .filter(|hz| hz.is_finite() && *hz > 0.0)
        {
            return hz;
        }
        if key == SKILL_RUN {
            self.default_run_phase_hz
        } else {
            self.default_walk_phase_hz
        }
    }

    /// Returns the active walk gait clock frequency (Hz; default `0.95`).
    #[must_use]
    pub fn walk_phase_hz(&self) -> f32 {
        self.skill_phase_hz(Some(SKILL_LOCOMOTION))
    }

    /// Returns the active run gait clock frequency (Hz; default `1.85`).
    #[must_use]
    pub fn run_phase_hz(&self) -> f32 {
        self.skill_phase_hz(Some(SKILL_RUN))
    }

    /// Returns the per-tick active gait clock frequency (Hz).
    #[must_use]
    pub const fn active_phase_hz(&self) -> f32 {
        self.active_phase_hz
    }

    /// Returns the current gait clock phase in `[0, 2*PI)` (rad).
    #[must_use]
    pub const fn phase(&self) -> f32 {
        self.phase
    }

    /// Updates the default walk gait clock frequency (Hz).
    pub fn set_phase_hz(&mut self, phase_hz: f32) -> Result<(), RobotError> {
        if !phase_hz.is_finite() || phase_hz < 0.0 {
            return Err(RobotError::Contract(format!(
                "phase_hz must be finite and >= 0.0, got {phase_hz}"
            )));
        }
        self.default_walk_phase_hz = phase_hz;
        self.phase_hz = phase_hz;
        self.active_phase_hz = phase_hz;
        Ok(())
    }

    /// Returns the current multi-skill gait handoff state.
    #[must_use]
    pub const fn gait_state(&self) -> V3GaitState {
        self.gait_state
    }

    /// Returns true while explicit bilateral `STAND_HOLD` (`7`) is engaged.
    #[must_use]
    pub const fn stand_hold_active(&self) -> bool {
        self.stand_hold_active
    }

    /// Returns true while `C` crouch mode is active.
    #[must_use]
    pub const fn crouch_active(&self) -> bool {
        self.crouch_active
    }

    /// Returns true while `OMNI_TO_LOCO` momentum/height/tilt bridge is active.
    #[must_use]
    pub const fn omni_bridge_active(&self) -> bool {
        self.omni_bridge_active
    }

    /// Returns true while `LOCO_TO_OMNI` forward-to-reverse braking bridge is active.
    #[must_use]
    pub const fn loco_to_omni_bridge_active(&self) -> bool {
        self.loco_to_omni_bridge_active
    }

    /// Returns true while sprint terrain/stability fallback cooldown is blocking `RUN` re-entry.
    #[must_use]
    pub const fn sprint_fallback_active(&self) -> bool {
        self.sprint_fallback_cooldown_ticks > 0
    }

    /// Returns the last `cmd[10]` (`obs[266]`) scalar forwarded (`reserved_jump` or `target_torso_pitch_rad`).
    #[must_use]
    pub const fn last_cmd10(&self) -> f32 {
        self.last_cmd10
    }

    /// Alias for [`Self::last_cmd10`] representing `target_torso_pitch_rad` in `loco_manip`.
    #[must_use]
    pub const fn last_target_torso_pitch_rad(&self) -> f32 {
        self.last_cmd10
    }

    /// Returns `"loco_manip"` when loaded, else `"locomotion"` for `C` crouch/sit routing.
    #[must_use]
    pub fn preferred_crouch_skill(&self) -> &'static str {
        if self.has_loco_manip_policy() {
            SKILL_LOCO_MANIP
        } else {
            SKILL_LOCOMOTION
        }
    }

    /// Routes reverse (`S`) and pure/lateral strafe (`Q`/`E`) to `"loco_manip"` when loaded,
    /// keeping big-stride forward `W` and diagonal `W+A`/`W+D`/`W+Q` on `"locomotion"`.
    #[must_use]
    pub fn preferred_omni_skill(&self, vx: f32, vy: f32) -> &'static str {
        if self.has_loco_manip_policy()
            && (vx < OMNI_WBC_REVERSE_VX_THRESHOLD_MPS
                || (vy.abs() > OMNI_WBC_STRAFE_VY_THRESHOLD_MPS
                    && vx <= OMNI_WBC_STRAFE_MAX_FWD_VX_MPS))
        {
            SKILL_LOCO_MANIP
        } else {
            SKILL_LOCOMOTION
        }
    }

    fn clear_omni_bridge(&mut self) {
        self.omni_bridge_active = false;
        self.omni_bridge_ticks = 0;
        self.omni_bridge_settle_ticks = 0;
        self.omni_bvx_ema = 0.0;
        self.omni_bvy_ema = 0.0;
    }

    fn clear_loco_to_omni_bridge(&mut self) {
        self.loco_to_omni_bridge_active = false;
        self.loco_to_omni_bridge_ticks = 0;
        self.loco_to_omni_bridge_settle_ticks = 0;
    }

    fn reset_gait_handoff(&mut self, state: V3GaitState) {
        self.gait_state = state;
        self.sprint_gather_ticks = 0;
        self.sprint_run_ticks = 0;
        self.run_stop_ticks = 0;
        self.run_stop_settle_ticks = 0;
        self.active_phase_hz = self.walk_phase_hz();
        self.run_decel_cyclic_clock_active = false;
        self.clear_omni_bridge();
        self.clear_loco_to_omni_bridge();
        self.omni_cmd_vx = 0.0;
        self.omni_exit_walk_ramp_active = false;
        self.omni_exit_walk_ramp_ticks = 0;
    }

    /// Engages explicit `STAND_HOLD` (`7`) bilateral stand, strictly distinct from emergency `STANDUP` (`F`).
    pub fn trigger_stand_hold(&mut self) {
        if self.standup_active {
            return;
        }
        self.stand_hold_active = true;
        self.crouch_active = false;
        if self.goal_status == ActionGoalStatus::Active {
            self.active_goal = None;
            self.goal_status = ActionGoalStatus::Canceled;
            self.last_pickup_phase = None;
        }
        if self.gait_state == V3GaitState::Run && self.has_run_policy() {
            self.sprint_run_ticks = 0;
            self.run_stop_ticks = 0;
            self.run_stop_settle_ticks = 0;
            self.gait_state = V3GaitState::RunDecel;
        } else if self.gait_state != V3GaitState::RunDecel {
            self.reset_gait_handoff(V3GaitState::StandHold);
        }
    }

    /// Releases explicit `STAND_HOLD` back to normal `STAND`/`WALK` routing.
    pub fn clear_stand_hold(&mut self) {
        if !self.stand_hold_active {
            return;
        }
        self.stand_hold_active = false;
        if self.gait_state == V3GaitState::StandHold {
            self.gait_state = V3GaitState::Stand;
        }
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

    /// Returns the number of completed Stuck-Recovery Reflex retries during the current StandUp episode.
    #[must_use]
    pub const fn standup_retry_count(&self) -> u32 {
        self.standup_retry_count
    }

    /// Returns true if the Stuck-Recovery Reflex Supervisor was active on the latest step.
    #[must_use]
    pub const fn unstick_reflex_active(&self) -> bool {
        self.last_unstick_reflex_active
    }

    /// Returns the number of StandUp attempt ticks accumulated since entry or last reflex exit.
    #[must_use]
    pub const fn standup_attempt_ticks(&self) -> u32 {
        self.standup_attempt_ticks
    }

    /// Returns the remaining ticks of the active Stuck-Recovery Reflex (`0` when inactive).
    #[must_use]
    pub const fn unstick_ticks_remaining(&self) -> u32 {
        self.unstick_ticks_remaining
    }

    /// Returns the current lateral roll sign (`+1.0` or `-1.0`) for the next Stuck-Recovery Reflex.
    #[must_use]
    pub const fn unstick_roll_sign(&self) -> f32 {
        self.unstick_roll_sign
    }

    fn clear_stuck_window(&mut self) {
        self.stuck_up_z_window.clear();
        self.stuck_com_h_window.clear();
    }

    fn reset_standup_supervisor_state(&mut self, reset_retries: bool) {
        self.standup_settled_ticks = 0;
        self.standup_attempt_ticks = 0;
        self.standup_unfold_active = false;
        self.standup_unfold_ticks = 0;
        self.standup_unfold_targets = [0.0; 6];
        self.standup_in_calm_hold = false;
        self.unstick_ticks_remaining = 0;
        self.last_unstick_reflex_active = false;
        self.clear_stuck_window();
        if reset_retries {
            self.standup_retry_count = 0;
            self.unstick_roll_sign = 1.0;
        }
    }

    fn clamp_to_joint_rom(&self, raw: &[f32; V3_NUM_JOINTS]) -> [f32; V3_NUM_JOINTS] {
        let mut out = [0.0_f32; V3_NUM_JOINTS];
        for i in 0..V3_NUM_JOINTS {
            let v = if raw[i].is_finite() {
                raw[i]
            } else {
                self.neutral[i]
            };
            out[i] = v
                .clamp(self.targets_codec.lower[i], self.targets_codec.upper[i])
                .clamp(self.targets_codec.hard_lo[i], self.targets_codec.hard_hi[i]);
        }
        out[V3_BEAK_AXIS] = 0.0;
        out
    }

    /// Computes one 50 Hz smooth cosine-ramped Stuck-Recovery Reflex target vector strictly within
    /// hardware ROM and slew clamp (`k = 32 - unstick_ticks_remaining` in `0..32`).
    ///
    /// Verified MuJoCo/contract sign conventions:
    /// - Neck/head retract UP & BACK away from floor: `neck_pitch=-0.35`, `neck_mid_pitch=-0.20`, `head_pitch=-0.35`, `beak=0.0`.
    /// - Knees flex safely inside `[0.0, 1.99]` (right) and `[-1.99, 0.0]` (left): `right_knee_pitch > 0`, `left_knee_pitch < 0`.
    /// - Hips unfold symmetrically in Phase 1 (`right_hip_pitch=-0.35`, `left_hip_pitch=+0.35`) with asymmetric `hip_roll`,
    ///   then execute an XZ-mirror-symmetric lateral roll kick in Phase 2 alternating with `unstick_roll_sign`.
    fn compute_unstick_reflex_targets(&mut self) -> [f32; V3_NUM_JOINTS] {
        let k = UNSTICK_REFLEX_TICKS.saturating_sub(self.unstick_ticks_remaining);
        let roll_sign = if self.unstick_roll_sign >= 0.0 {
            1.0_f32
        } else {
            -1.0_f32
        };

        // Phase 1 (ticks 0..16): untuck & unfold + retract neck/head UP/AWAY from floor.
        let p1_r_hr = (0.45_f32 * roll_sign).clamp(-0.18, 0.35);
        let p1_l_hr = (0.45_f32 * roll_sign).clamp(-0.35, 0.18);
        let phase1: [f32; V3_NUM_JOINTS] = [
            0.0, -0.35, -0.20, -0.35, 0.0, 0.0, // upper 6-DOF (beak=0.0)
            0.0, p1_r_hr, -0.35, 0.55, -0.25, 0.0, // right leg
            0.0, p1_l_hr, 0.35, -0.55, 0.25, 0.0, // left leg
        ];

        // Phase 2 (ticks 16..32): asymmetric lateral roll kick (exact XZ mirror for +1 vs -1).
        let phase2: [f32; V3_NUM_JOINTS] = if roll_sign >= 0.0 {
            [
                0.0, -0.35, -0.20, -0.35, 0.0, 0.0, // upper 6-DOF (beak=0.0)
                0.15, 0.35, -1.25, 1.35, -0.45, 0.25, // right leg (tuck + inward sweep)
                0.35, 0.18, 0.05, -0.15, 0.10, 0.25, // left leg (extend + outward push-off)
            ]
        } else {
            [
                0.0, -0.35, -0.20, -0.35, 0.0, 0.0, // upper 6-DOF (beak=0.0)
                -0.35, -0.18, -0.05, 0.15, -0.10, -0.25, // right leg (extend + outward push-off)
                -0.15, -0.35, 1.25, -1.35, 0.45, -0.25, // left leg (tuck + inward sweep)
            ]
        };

        if k == UNSTICK_PHASE1_TICKS {
            self.unstick_phase2_start_targets = self.clamp_to_joint_rom(&self.last_targets);
        }

        let (start_pose, goal_pose, phase_step) = if k < UNSTICK_PHASE1_TICKS {
            (self.unstick_start_targets, phase1, k)
        } else {
            (
                self.unstick_phase2_start_targets,
                phase2,
                k - UNSTICK_PHASE1_TICKS,
            )
        };

        let phase_len = UNSTICK_PHASE1_TICKS as f32;
        let frac = ((phase_step + 1) as f32 / phase_len).clamp(0.0, 1.0);
        let alpha = 0.5_f32 * (1.0_f32 - (std::f32::consts::PI * frac).cos());

        let slew_lim = self.safety.max_target_delta_rad.max(0.02);
        let mut out = [0.0_f32; V3_NUM_JOINTS];
        for i in 0..V3_NUM_JOINTS {
            let desired = start_pose[i] + alpha * (goal_pose[i] - start_pose[i]);
            let step = (desired - self.last_targets[i]).clamp(-slew_lim, slew_lim);
            out[i] = (self.last_targets[i] + step)
                .clamp(self.targets_codec.lower[i], self.targets_codec.upper[i])
                .clamp(self.targets_codec.hard_lo[i], self.targets_codec.hard_hi[i]);
        }
        out[V3_BEAK_AXIS] = 0.0;
        out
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
        self.stand_hold_active = false;
        self.crouch_active = false;
        self.run_decel_cyclic_clock_active = false;
        self.derate_level = DerateLevel::Hold;
        self.hold_reason = Some(normalized);
        self.active_goal = None;
        self.last_pickup_phase = None;
        self.reset_gait_handoff(V3GaitState::Stand);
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
        self.stand_hold_active = false;
        self.crouch_active = false;
        self.run_decel_cyclic_clock_active = false;
        self.standup_active = true;
        self.reset_standup_supervisor_state(false);
        self.reset_gait_handoff(V3GaitState::Standup);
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
        let is_unmount = actor.is_none();
        self.skills.hot_swap(name.clone(), actor);
        if name == SKILL_LOCOMOTION {
            self.phase_hz = self.walk_phase_hz();
        } else if name == SKILL_RUN && is_unmount && self.gait_state.in_run_flow() {
            let fallback = if self.stand_hold_active {
                V3GaitState::StandHold
            } else {
                V3GaitState::Stand
            };
            self.reset_gait_handoff(fallback);
        }
        if self.blend_ticks > 0
            && self.last_routed_mode != GooseMode::Standup
            && name != SKILL_STANDUP
            && (self.active_skill == name || self.active_slot == V3PolicySlot::NeutralHold)
        {
            self.blend_remaining = self.blend_ticks;
        }
    }

    /// Hot-swaps a skill slot live together with its verified [`GooseV3ArtifactSpec`]
    /// (preserving `phase_hz` metadata such as `0.95 Hz` or `1.85 Hz`).
    pub fn hot_swap_skill_with_spec(
        &mut self,
        skill_name: impl Into<String>,
        actor: Box<dyn GooseV3Actor>,
        spec: GooseV3ArtifactSpec,
    ) {
        let name = skill_name.into();
        self.skills.register_with_spec(name.clone(), actor, spec);
        if name == SKILL_LOCOMOTION {
            self.phase_hz = self.walk_phase_hz();
        }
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
            self.reset_standup_supervisor_state(false);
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
            true,
            V3StepOptions::default(),
        )
    }

    /// Steps the cerebellum in full V3 3C multi-skill mode (`Shift+W` sprint, `C` crouch,
    /// `7` stand-hold, `target_torso_pitch_rad` on `cmd[10]`, `S/Q/E -> loco_manip` omni routing,
    /// `OMNI_TO_LOCO` momentum/height/tilt bridge, and cyclic-clock `RUN_DECEL` braking).
    #[allow(clippy::too_many_arguments)]
    pub fn step_velocity_3c(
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
        skill_override: Option<&str>,
        opts: V3StepOptions,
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
            skill_override,
            refresh,
            true,
            opts,
        )
    }

    /// Steps a named skill slot in the N-skill [`SkillRegistry`] (e.g. `"pickup"`, `"jump"`, `"run"`,
    /// `"loco_manip"`, or custom) without mutating the 3-way `obs[267:270]` ABI slice while preserving
    /// `"standup"` preemption.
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
            true,
            V3StepOptions::default(),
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
            false,
            V3StepOptions::default(),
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
            false,
            V3StepOptions::default(),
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
                false,
                V3StepOptions::default(),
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
                    true,
                    V3StepOptions::default(),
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
                    false,
                    V3StepOptions::default(),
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
                    false,
                    V3StepOptions::default(),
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

    /// Exact 1:1 port of Python `DualPolicyCerebellumRunner._resolve_gait_handoff`.
    #[allow(clippy::too_many_arguments)]
    fn resolve_gait_handoff<'a>(
        &mut self,
        sensors: &GooseSensorInput,
        extero_valid: f32,
        height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
        support_slope_deg: f32,
        support_plane_rms_m: f32,
        eff_vx: f32,
        eff_vy: f32,
        eff_vyaw: f32,
        eff_mode: Option<GooseMode>,
        skill: Option<&'a str>,
        sprint: bool,
        crouch: bool,
        stand_hold: bool,
    ) -> (f32, f32, f32, Option<GooseMode>, Option<&'a str>, f32) {
        self.run_decel_cyclic_clock_active = false;
        let walk_hz = self.walk_phase_hz();
        let run_hz = self.run_phase_hz();

        if self.standup_active
            || eff_mode == Some(GooseMode::Standup)
            || skill == Some(SKILL_STANDUP)
        {
            self.stand_hold_active = false;
            self.crouch_active = false;
            self.reset_gait_handoff(V3GaitState::Standup);
            return (eff_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz);
        }

        if self.safe_hold_active || self.derate_level == DerateLevel::Hold {
            self.stand_hold_active = false;
            self.crouch_active = false;
            self.reset_gait_handoff(V3GaitState::Stand);
            return (eff_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz);
        }

        let wants_move = eff_mode != Some(GooseMode::Stand)
            && (eff_vx.abs() > 0.02 || eff_vy.abs() > 0.02 || eff_vyaw.abs() > 0.03);

        if stand_hold {
            if !self.stand_hold_active {
                self.trigger_stand_hold();
            }
        } else if self.stand_hold_active
            && (wants_move
                || sprint
                || crouch
                || (skill.is_some() && skill != Some(SKILL_LOCOMOTION)))
        {
            self.clear_stand_hold();
        }

        if self.stand_hold_active && self.gait_state != V3GaitState::RunDecel {
            self.gait_state = V3GaitState::StandHold;
            return (
                0.0,
                0.0,
                0.0,
                Some(GooseMode::Stand),
                Some(SKILL_LOCOMOTION),
                walk_hz,
            );
        }

        // Direct non-locomotion skill overrides (pickup, jump, loco_manip, custom).
        if let Some(sk) = skill {
            if sk != SKILL_LOCOMOTION && sk != SKILL_RUN {
                self.reset_gait_handoff(if wants_move {
                    V3GaitState::Walk
                } else {
                    V3GaitState::Stand
                });
                return (
                    eff_vx,
                    eff_vy,
                    eff_vyaw,
                    eff_mode,
                    Some(sk),
                    self.skill_phase_hz(Some(sk)),
                );
            }
        }

        let in_run_flow = self.gait_state.in_run_flow();

        // Clean C crouch/sit routing: use loco_manip when loaded, else locomotion height command.
        if crouch && !sprint && skill.is_none() && !in_run_flow {
            self.clear_omni_bridge();
            let crouch_slot = self.preferred_crouch_skill();
            self.gait_state = if wants_move {
                V3GaitState::Walk
            } else {
                V3GaitState::Stand
            };
            return (
                eff_vx,
                eff_vy,
                eff_vyaw,
                eff_mode,
                Some(crouch_slot),
                self.skill_phase_hz(Some(crouch_slot)),
            );
        }

        let up_z = sensors.up_z;
        let roll_rate = sensors.ang_vel_body[0];
        let pitch_rate = sensors.ang_vel_body[1];
        let yaw_rate = sensors.ang_vel_body[2];
        let bvx = self.system15_sensors.vel_body_mps[0];
        let bvy = self.system15_sensors.vel_body_mps[1];
        let com_height_m = self.system15_sensors.com_height_m;
        let speed_xy = bvx.hypot(bvy);

        // Issue #4: terrain & instability guard with cooldown hysteresis to keep RUN on flat ground.
        let ts = distill_terrain_summary(height_scan, extero_valid);
        let terrain_unsafe = ts.extero_valid
            && (ts.slope_deg.abs() >= SPRINT_MAX_SLOPE_DEG
                || support_slope_deg >= SPRINT_MAX_SLOPE_DEG
                || ts.ahead_max_step_m >= SPRINT_MAX_STEP_M
                || ts.ahead_min_drop_m.abs() >= SPRINT_MAX_DROP_M
                || support_plane_rms_m >= SPRINT_MAX_PLANE_RMS_M);
        let posture_unsafe = up_z < SPRINT_MIN_UP_Z
            || pitch_rate.abs() > SPRINT_MAX_PITCH_RATE_RAD_S
            || roll_rate.abs() > SPRINT_MAX_ROLL_RATE_RAD_S
            || bvy.abs() > SPRINT_MAX_ABS_BVY_MPS;
        let sprint_env_unsafe = terrain_unsafe || posture_unsafe;
        if sprint_env_unsafe {
            self.sprint_fallback_cooldown_ticks = SPRINT_FALLBACK_COOLDOWN_TICKS;
        } else {
            self.sprint_fallback_cooldown_ticks =
                self.sprint_fallback_cooldown_ticks.saturating_sub(1);
        }
        let sprint_blocked = sprint_env_unsafe || self.sprint_fallback_cooldown_ticks > 0;
        let safe_walk_vx = if sprint && sprint_blocked {
            eff_vx.min(SPRINT_FALLBACK_WALK_VX_MPS)
        } else {
            eff_vx
        };

        if sprint {
            self.clear_omni_bridge();
            self.clear_loco_to_omni_bridge();
            self.omni_cmd_vx = 0.0;
            self.omni_exit_walk_ramp_active = false;
            self.omni_exit_walk_ramp_ticks = 0;
        }

        // Clean S reverse & Q/E lateral strafe routing: use loco_manip when loaded,
        // guarded by LOCO_TO_OMNI braking bridge, in-distribution combo clamp, and vx slew ramp.
        let omni_wanted = wants_move
            && !sprint
            && skill.is_none()
            && !in_run_flow
            && self.preferred_omni_skill(eff_vx, eff_vy) == SKILL_LOCO_MANIP;
        if omni_wanted {
            self.clear_omni_bridge();
            self.omni_exit_walk_ramp_active = false;
            self.omni_exit_walk_ramp_ticks = 0;
            if !self.loco_to_omni_bridge_active
                && self.prev_skill.as_deref() != Some(SKILL_LOCO_MANIP)
                && (bvx > LOCO_TO_OMNI_TRIGGER_BVX_MPS
                    || (self.prev_skill.as_deref() == Some(SKILL_LOCOMOTION)
                        && pitch_rate.abs() > LOCO_TO_OMNI_MAX_PITCH_RATE_RAD_S))
            {
                self.loco_to_omni_bridge_active = true;
                self.loco_to_omni_bridge_ticks = 0;
                self.loco_to_omni_bridge_settle_ticks = 0;
            }
            if self.loco_to_omni_bridge_active {
                self.loco_to_omni_bridge_ticks += 1;
                let settled = bvx <= LOCO_TO_OMNI_MAX_BVX_MPS
                    && bvy.abs() <= LOCO_TO_OMNI_MAX_ABS_BVY_MPS
                    && up_z >= LOCO_TO_OMNI_UP_Z_MIN
                    && pitch_rate.abs() <= LOCO_TO_OMNI_MAX_PITCH_RATE_RAD_S;
                self.loco_to_omni_bridge_settle_ticks = if settled {
                    self.loco_to_omni_bridge_settle_ticks + 1
                } else {
                    0
                };
                let bridge_done = self.loco_to_omni_bridge_ticks >= LOCO_TO_OMNI_MAX_TICKS
                    || (self.loco_to_omni_bridge_ticks >= LOCO_TO_OMNI_MIN_TICKS
                        && self.loco_to_omni_bridge_settle_ticks >= LOCO_TO_OMNI_SETTLE_TICKS);
                if !bridge_done {
                    self.omni_cmd_vx = 0.0;
                    self.gait_state = V3GaitState::Stand;
                    return (
                        0.0,
                        0.0,
                        0.0,
                        Some(GooseMode::Stand),
                        Some(SKILL_LOCOMOTION),
                        walk_hz,
                    );
                }
                self.clear_loco_to_omni_bridge();
                self.omni_cmd_vx = 0.0;
            } else if self.prev_skill.as_deref() != Some(SKILL_LOCO_MANIP) {
                self.omni_cmd_vx = 0.0;
            }

            let (mut tgt_vx, tgt_vy, tgt_vyaw) = clamp_omni_command(eff_vx, eff_vy, eff_vyaw);
            if tgt_vx < OMNI_WBC_REVERSE_VX_THRESHOLD_MPS && bvx < -OMNI_REVERSE_GOV_START_MPS {
                let excess = -bvx - OMNI_REVERSE_GOV_START_MPS;
                tgt_vx = (tgt_vx + excess * OMNI_REVERSE_GOV_GAIN).min(0.0);
            }
            let dvx = (tgt_vx - self.omni_cmd_vx).clamp(-OMNI_VX_SLEW_PER_TICK, OMNI_VX_SLEW_PER_TICK);
            self.omni_cmd_vx += dvx;

            self.omni_bvx_ema =
                (1.0 - OMNI_VEL_EMA_ALPHA) * self.omni_bvx_ema + OMNI_VEL_EMA_ALPHA * bvx;
            self.omni_bvy_ema =
                (1.0 - OMNI_VEL_EMA_ALPHA) * self.omni_bvy_ema + OMNI_VEL_EMA_ALPHA * bvy;
            self.gait_state = V3GaitState::Walk;
            return (
                self.omni_cmd_vx,
                tgt_vy,
                tgt_vyaw,
                eff_mode,
                Some(SKILL_LOCO_MANIP),
                self.skill_phase_hz(Some(SKILL_LOCO_MANIP)),
            );
        }
        self.clear_loco_to_omni_bridge();
        self.omni_cmd_vx = 0.0;

        // Phase-immune OMNI_TO_LOCO momentum/height/tilt bridge leaving loco_manip toward W or stand.
        if self.has_loco_manip_policy() && !sprint && !crouch && skill.is_none() && !in_run_flow {
            if !self.omni_bridge_active && self.prev_skill.as_deref() == Some(SKILL_LOCO_MANIP) {
                if bvx < OMNI_TO_LOCO_TRIGGER_BVX_MPS
                    || bvy.abs() > OMNI_TO_LOCO_TRIGGER_ABS_BVY_MPS
                    || self.omni_bvx_ema < OMNI_TO_LOCO_TRIGGER_BVX_MPS
                    || self.omni_bvy_ema.abs() > OMNI_TO_LOCO_TRIGGER_ABS_BVY_MPS
                    || com_height_m < OMNI_TO_LOCO_MIN_HEIGHT_M
                    || up_z < OMNI_TO_LOCO_UP_Z_MIN
                {
                    self.omni_bridge_active = true;
                    self.omni_bridge_ticks = 0;
                    self.omni_bridge_settle_ticks = 0;
                }
            }
            if self.omni_bridge_active {
                self.omni_bridge_ticks += 1;
                self.omni_bvx_ema =
                    (1.0 - OMNI_VEL_EMA_ALPHA) * self.omni_bvx_ema + OMNI_VEL_EMA_ALPHA * bvx;
                self.omni_bvy_ema =
                    (1.0 - OMNI_VEL_EMA_ALPHA) * self.omni_bvy_ema + OMNI_VEL_EMA_ALPHA * bvy;
                let min_bvx = if wants_move && eff_vx > 0.02 {
                    OMNI_TO_LOCO_WALK_MIN_BVX_MPS
                } else {
                    OMNI_TO_LOCO_STAND_MIN_BVX_MPS
                };
                let settled = bvx >= min_bvx
                    && bvy.abs() <= OMNI_TO_LOCO_MAX_ABS_BVY_MPS
                    && up_z >= OMNI_TO_LOCO_UP_Z_MIN
                    && com_height_m >= OMNI_TO_LOCO_MIN_HEIGHT_M;
                self.omni_bridge_settle_ticks = if settled {
                    self.omni_bridge_settle_ticks + 1
                } else {
                    0
                };
                let bridge_done = self.omni_bridge_ticks >= OMNI_TO_LOCO_MAX_TICKS
                    || (self.omni_bridge_ticks >= OMNI_TO_LOCO_MIN_TICKS
                        && self.omni_bridge_settle_ticks >= OMNI_TO_LOCO_SETTLE_TICKS);
                if !bridge_done {
                    let lm_hz = self.skill_phase_hz(Some(SKILL_LOCO_MANIP));
                    self.gait_state = V3GaitState::Stand;
                    return (
                        0.0,
                        0.0,
                        0.0,
                        Some(GooseMode::Stand),
                        Some(SKILL_LOCO_MANIP),
                        lm_hz,
                    );
                }
                self.clear_omni_bridge();
                if wants_move && eff_vx > 0.02 {
                    self.omni_exit_walk_ramp_active = true;
                    self.omni_exit_walk_ramp_ticks = 0;
                }
            }
        }

        let mut loco_vx = safe_walk_vx;
        if self.omni_exit_walk_ramp_active {
            if wants_move && loco_vx > 0.02 && !sprint && !in_run_flow {
                self.omni_exit_walk_ramp_ticks += 1;
                let ramp_u = (self.omni_exit_walk_ramp_ticks as f32
                    / OMNI_EXIT_WALK_RAMP_TICKS as f32)
                    .min(1.0);
                loco_vx *= ramp_u;
                if self.omni_exit_walk_ramp_ticks >= OMNI_EXIT_WALK_RAMP_TICKS {
                    self.omni_exit_walk_ramp_active = false;
                    self.omni_exit_walk_ramp_ticks = 0;
                }
            } else {
                self.omni_exit_walk_ramp_active = false;
                self.omni_exit_walk_ramp_ticks = 0;
            }
        }

        if !self.has_run_policy() {
            if self.gait_state.in_run_flow()
                || matches!(self.gait_state, V3GaitState::Standup | V3GaitState::StandHold)
            {
                self.reset_gait_handoff(if wants_move {
                    V3GaitState::Walk
                } else {
                    V3GaitState::Stand
                });
            } else {
                self.gait_state = if wants_move {
                    V3GaitState::Walk
                } else {
                    V3GaitState::Stand
                };
            }
            let hz = if skill == Some(SKILL_RUN) {
                run_hz
            } else {
                walk_hz
            };
            return (loco_vx, eff_vy, eff_vyaw, eff_mode, skill, hz);
        }

        if skill == Some(SKILL_RUN) && !sprint && !self.gait_state.in_run_flow() {
            self.gait_state = if wants_move {
                V3GaitState::Run
            } else {
                V3GaitState::Stand
            };
            return (eff_vx, eff_vy, eff_vyaw, eff_mode, Some(SKILL_RUN), run_hz);
        }

        let wants_sprint = sprint
            && eff_mode != Some(GooseMode::Stand)
            && eff_vx > 0.02
            && self.derate_level == DerateLevel::Normal
            && !self.stand_hold_active
            && !sprint_blocked;

        if matches!(self.gait_state, V3GaitState::Standup | V3GaitState::StandHold) {
            self.reset_gait_handoff(V3GaitState::Stand);
        }

        // 1) STAND / WALK entry transitions.
        if self.gait_state == V3GaitState::Stand {
            if wants_sprint {
                self.gait_state = V3GaitState::Run;
                self.sprint_run_ticks = 0;
            } else if wants_move {
                self.gait_state = V3GaitState::Walk;
                return (loco_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz);
            } else {
                return (loco_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz);
            }
        } else if self.gait_state == V3GaitState::Walk {
            if wants_sprint {
                self.gait_state = V3GaitState::SprintGather;
                self.sprint_gather_ticks = 0;
            } else if !wants_move {
                self.gait_state = V3GaitState::Stand;
                return (loco_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz);
            } else {
                return (loco_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz);
            }
        }

        // 2) SPRINT_GATHER: 22-28 ticks stand gather on walk actor before aerial run launch.
        if self.gait_state == V3GaitState::SprintGather {
            if !wants_sprint {
                self.sprint_gather_ticks = 0;
                self.gait_state = if wants_move {
                    V3GaitState::Walk
                } else {
                    V3GaitState::Stand
                };
                return (loco_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz);
            }
            self.sprint_gather_ticks += 1;
            let gather_done = self.sprint_gather_ticks >= SPRINT_GATHER_MAX_TICKS
                || (self.sprint_gather_ticks >= SPRINT_GATHER_MIN_TICKS
                    && up_z >= 0.98
                    && pitch_rate.abs() < 0.65);
            if gather_done {
                self.sprint_gather_ticks = 0;
                self.sprint_run_ticks = 0;
                self.gait_state = V3GaitState::Run;
            } else {
                return (
                    0.0,
                    0.0,
                    0.0,
                    Some(GooseMode::Stand),
                    Some(SKILL_LOCOMOTION),
                    walk_hz,
                );
            }
        }

        // 3) RUN: 0.25 s vx ramp (0.40 -> target_vx), 1.85 Hz, vy=0, |vyaw| <= 0.25.
        if self.gait_state == V3GaitState::Run {
            if !wants_sprint {
                self.sprint_run_ticks = 0;
                self.run_stop_ticks = 0;
                self.run_stop_settle_ticks = 0;
                self.gait_state = V3GaitState::RunDecel;
                self.run_decel_cyclic_clock_active = speed_xy > RUN_DECEL_CYCLIC_SPEED_MPS;
                return (0.0, 0.0, 0.0, Some(GooseMode::Stand), Some(SKILL_RUN), run_hz);
            }
            let ramp_u =
                ((self.sprint_run_ticks as f64 * V3_POLICY_DT) / SPRINT_VX_RAMP_S).min(1.0) as f32;
            let run_vx_target = eff_vx.abs().clamp(SPRINT_VX_MIN_MPS, SPRINT_VX_MAX_MPS);
            let ramped_vx =
                SPRINT_VX_RAMP_START_MPS + (run_vx_target - SPRINT_VX_RAMP_START_MPS) * ramp_u;
            let clamped_vyaw = eff_vyaw.clamp(-SPRINT_TURN_CLAMP_RAD_S, SPRINT_TURN_CLAMP_RAD_S);
            self.sprint_run_ticks += 1;
            return (
                ramped_vx,
                0.0,
                clamped_vyaw,
                Some(GooseMode::Locomotion),
                Some(SKILL_RUN),
                run_hz,
            );
        }

        // 4) RUN_DECEL / STOP_BRAKE: cyclic-clock braking while speed_xy > 0.15 m/s
        //    + smooth WALK handoff when W held & bvx < 0.48 m/s (or fallback cooldown handoff).
        if matches!(self.gait_state, V3GaitState::RunDecel | V3GaitState::StopBrake) {
            self.run_stop_ticks += 1;
            let normal_to_walk = self.run_stop_ticks >= RUN_TO_WALK_MIN_TICKS
                && bvx < RUN_TO_WALK_HANDOFF_BVX_MPS
                && yaw_rate.abs() <= RUN_TO_WALK_YAW_RATE_MAX_RAD_S
                && up_z >= RUN_TO_WALK_UP_Z_MIN;
            let fallback_to_walk = self.sprint_fallback_cooldown_ticks > 0
                && self.run_stop_ticks >= SPRINT_FALLBACK_DECEL_MIN_TICKS
                && bvx < SPRINT_FALLBACK_DECEL_MAX_BVX_MPS
                && up_z >= SPRINT_FALLBACK_DECEL_MIN_UP_Z;
            if wants_move
                && eff_vx > 0.02
                && !wants_sprint
                && !self.stand_hold_active
                && !crouch
                && (normal_to_walk || fallback_to_walk)
            {
                self.run_stop_ticks = 0;
                self.run_stop_settle_ticks = 0;
                self.gait_state = V3GaitState::Walk;
                return (
                    safe_walk_vx,
                    eff_vy,
                    eff_vyaw,
                    eff_mode,
                    Some(SKILL_LOCOMOTION),
                    walk_hz,
                );
            }

            let settled_now = speed_xy <= RUN_STOP_SPEED_MAX_MPS
                && yaw_rate.abs() <= RUN_STOP_YAW_RATE_MAX_RAD_S
                && up_z >= RUN_STOP_UP_Z_MIN;
            self.run_stop_settle_ticks = if settled_now {
                self.run_stop_settle_ticks + 1
            } else {
                0
            };

            let brake_done = self.run_stop_ticks >= RUN_STOP_MAX_TICKS
                || (self.run_stop_ticks >= RUN_STOP_MIN_TICKS
                    && self.run_stop_settle_ticks >= RUN_STOP_SETTLE_TICKS);
            if brake_done {
                self.run_stop_ticks = 0;
                self.run_stop_settle_ticks = 0;
                if self.stand_hold_active {
                    self.gait_state = V3GaitState::StandHold;
                    return (
                        0.0,
                        0.0,
                        0.0,
                        Some(GooseMode::Stand),
                        Some(SKILL_LOCOMOTION),
                        walk_hz,
                    );
                }
                if wants_sprint {
                    self.sprint_run_ticks = 1;
                    self.gait_state = V3GaitState::Run;
                    let clamped_vyaw =
                        eff_vyaw.clamp(-SPRINT_TURN_CLAMP_RAD_S, SPRINT_TURN_CLAMP_RAD_S);
                    return (
                        SPRINT_VX_RAMP_START_MPS,
                        0.0,
                        clamped_vyaw,
                        Some(GooseMode::Locomotion),
                        Some(SKILL_RUN),
                        run_hz,
                    );
                }
                if wants_move {
                    self.gait_state = V3GaitState::Walk;
                    let next_slot =
                        skill.unwrap_or_else(|| self.preferred_omni_skill(eff_vx, eff_vy));
                    if next_slot == SKILL_LOCO_MANIP {
                        self.omni_cmd_vx = 0.0;
                        let (tgt_vx, tgt_vy, tgt_vyaw) =
                            clamp_omni_command(eff_vx, eff_vy, eff_vyaw);
                        let dvx = (tgt_vx - self.omni_cmd_vx)
                            .clamp(-OMNI_VX_SLEW_PER_TICK, OMNI_VX_SLEW_PER_TICK);
                        self.omni_cmd_vx += dvx;
                        return (
                            self.omni_cmd_vx,
                            tgt_vy,
                            tgt_vyaw,
                            eff_mode,
                            Some(next_slot),
                            self.skill_phase_hz(Some(next_slot)),
                        );
                    }
                    return (
                        safe_walk_vx,
                        eff_vy,
                        eff_vyaw,
                        eff_mode,
                        Some(next_slot),
                        self.skill_phase_hz(Some(next_slot)),
                    );
                }
                self.gait_state = V3GaitState::Stand;
                return (
                    0.0,
                    0.0,
                    0.0,
                    Some(GooseMode::Stand),
                    Some(SKILL_LOCOMOTION),
                    walk_hz,
                );
            }

            self.run_decel_cyclic_clock_active = speed_xy > RUN_DECEL_CYCLIC_SPEED_MPS;
            return (0.0, 0.0, 0.0, Some(GooseMode::Stand), Some(SKILL_RUN), run_hz);
        }

        (loco_vx, eff_vy, eff_vyaw, eff_mode, skill, walk_hz)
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
        enable_3c_routing: bool,
        opts: V3StepOptions,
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

        let motion_requested = vx.abs() >= STANDUP_MOTION_CMD_EPS
            || vy.abs() >= STANDUP_MOTION_CMD_EPS
            || vyaw.abs() >= STANDUP_MOTION_CMD_EPS;
        let (support_slope_deg, support_plane_rms_m) =
            local_support_plane_slope(height_scan, extero_valid);
        if motion_requested {
            self.standup_hold_until_motion = false;
        }
        if !self.standup_active {
            self.ticks_since_standup_exit = self.ticks_since_standup_exit.saturating_add(1);
        }

        // Auto-StandUp latch (strict highest preemption priority).
        if self.auto_standup_enabled
            && !self.standup_active
            && mode_override != Some(GooseMode::Standup)
        {
            if up_z < self.safety.auto_standup_up_z_threshold {
                self.fall_ticks += 1;
                if self.fall_ticks >= self.safety.auto_standup_trigger_ticks {
                    let reactive_refall = self.ticks_since_standup_exit
                        <= STANDUP_REACTIVE_REFALL_WINDOW_TICKS
                        && !motion_requested;
                    self.standup_active = true;
                    self.reset_standup_supervisor_state(true);
                    if reactive_refall {
                        self.standup_hold_until_motion = true;
                    }
                    self.stand_hold_active = false;
                    self.crouch_active = false;
                    self.reset_gait_handoff(V3GaitState::Standup);
                }
            } else {
                self.fall_ticks = 0;
            }
        }

        // Stricter StandUp exit gate + pre-handoff upper-body neutral unfold + 2D steep-slope/anti-loop calm hold + Closed-Loop Stuck-Recovery Reflex Supervisor.
        let will_handoff_to_other_skill =
            mode_override != Some(GooseMode::Standup) && requested_skill != Some(SKILL_STANDUP);
        let static_standup_hold = !motion_requested
            && (self.standup_hold_until_motion
                || (support_slope_deg >= STANDUP_STEEP_SLOPE_HOLD_DEG
                    && support_plane_rms_m <= STANDUP_STEEP_SLOPE_MAX_PLANE_RMS_M));
        if self.standup_active {
            if self.unstick_ticks_remaining == 0 {
                let com_h = self.system15_sensors.com_height_m;
                let speed_xy = self.system15_sensors.vel_body_mps[0]
                    .hypot(self.system15_sensors.vel_body_mps[1]);
                let up_ok = up_z >= self.safety.standup_recovery_up_z;
                let com_ok = com_h.is_finite() && com_h >= STANDUP_EXIT_MIN_COM_HEIGHT_M;
                let foot_ok = !self.safety.require_foot_contact_for_standup_exit
                    || sensors.foot_contact[0] > 0.5
                    || sensors.foot_contact[1] > 0.5;
                let speed_ok = speed_xy.is_finite() && speed_xy <= STANDUP_EXIT_MAX_SPEED_XY_MPS;
                let unfold_up_floor = (self.safety.standup_recovery_up_z - 0.07).max(0.82);
                let unfold_stable = up_z >= unfold_up_floor && com_ok && foot_ok;
                let max_upper_q = sensors.qpos[..5]
                    .iter()
                    .fold(0.0_f32, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc });
                let max_last_upper_cmd = self.last_targets[..5]
                    .iter()
                    .fold(0.0_f32, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc });
                let upper_already_neutral = max_upper_q <= STANDUP_EXIT_MAX_UPPER_RAD
                    && max_last_upper_cmd <= STANDUP_UNFOLD_CMD_DONE_RAD;

                if self.standup_unfold_active {
                    self.standup_in_calm_hold = false;
                    if !will_handoff_to_other_skill || !unfold_stable {
                        self.standup_unfold_active = false;
                        self.standup_unfold_ticks = 0;
                        self.standup_unfold_targets = [0.0; 6];
                        self.standup_settled_ticks = 0;
                    } else {
                        for i in 0..5 {
                            let cur = self.standup_unfold_targets[i];
                            let next = cur - cur.clamp(-STANDUP_UNFOLD_RATE_RAD, STANDUP_UNFOLD_RATE_RAD);
                            self.standup_unfold_targets[i] = next
                                .clamp(self.targets_codec.lower[i], self.targets_codec.upper[i])
                                .clamp(self.targets_codec.hard_lo[i], self.targets_codec.hard_hi[i]);
                        }
                        self.standup_unfold_targets[V3_BEAK_AXIS] = 0.0;
                        self.standup_unfold_ticks = self.standup_unfold_ticks.saturating_add(1);
                        let max_u_cmd = self.standup_unfold_targets[..5]
                            .iter()
                            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
                        if max_u_cmd <= STANDUP_UNFOLD_CMD_DONE_RAD
                            && (max_upper_q <= STANDUP_EXIT_MAX_UPPER_RAD
                                || self.standup_unfold_ticks >= STANDUP_UNFOLD_MAX_TICKS)
                        {
                            self.standup_active = false;
                            self.fall_ticks = 0;
                            self.ticks_since_standup_exit = 0;
                            self.reset_standup_supervisor_state(true);
                            self.history_needs_reinit = true;
                        }
                    }
                } else if up_ok && com_ok && foot_ok && speed_ok {
                    let unfold_start_ticks =
                        STANDUP_UNFOLD_START_TICKS.min(self.safety.standup_settle_ticks);
                    if will_handoff_to_other_skill && static_standup_hold {
                        let hold_cap = unfold_start_ticks.saturating_sub(1);
                        self.standup_settled_ticks = (self.standup_settled_ticks + 1).min(hold_cap);
                        if self.standup_settled_ticks >= hold_cap {
                            self.standup_in_calm_hold = true;
                        }
                    } else {
                        self.standup_in_calm_hold = false;
                        self.standup_settled_ticks += 1;
                        if will_handoff_to_other_skill {
                            if upper_already_neutral {
                                if self.standup_settled_ticks >= self.safety.standup_settle_ticks {
                                    self.standup_active = false;
                                    self.fall_ticks = 0;
                                    self.ticks_since_standup_exit = 0;
                                    self.reset_standup_supervisor_state(true);
                                    self.history_needs_reinit = true;
                                }
                            } else if self.standup_settled_ticks >= unfold_start_ticks {
                                let clamped = self.clamp_to_joint_rom(&self.last_targets);
                                self.standup_unfold_targets.copy_from_slice(&clamped[..6]);
                                for i in 0..5 {
                                    let cur = self.standup_unfold_targets[i];
                                    let next = cur
                                        - cur.clamp(
                                            -STANDUP_UNFOLD_RATE_RAD,
                                            STANDUP_UNFOLD_RATE_RAD,
                                        );
                                    self.standup_unfold_targets[i] = next
                                        .clamp(
                                            self.targets_codec.lower[i],
                                            self.targets_codec.upper[i],
                                        )
                                        .clamp(
                                            self.targets_codec.hard_lo[i],
                                            self.targets_codec.hard_hi[i],
                                        );
                                }
                                self.standup_unfold_targets[V3_BEAK_AXIS] = 0.0;
                                self.standup_unfold_active = true;
                                self.standup_unfold_ticks = 1;
                                let max_u_cmd = self.standup_unfold_targets[..5]
                                    .iter()
                                    .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
                                if max_u_cmd <= STANDUP_UNFOLD_CMD_DONE_RAD
                                    && max_upper_q <= STANDUP_EXIT_MAX_UPPER_RAD
                                {
                                    self.standup_active = false;
                                    self.fall_ticks = 0;
                                    self.ticks_since_standup_exit = 0;
                                    self.reset_standup_supervisor_state(true);
                                    self.history_needs_reinit = true;
                                }
                            }
                        } else if self.standup_settled_ticks >= self.safety.standup_settle_ticks {
                            self.standup_active = false;
                            self.fall_ticks = 0;
                            self.ticks_since_standup_exit = 0;
                            self.reset_standup_supervisor_state(true);
                        }
                    }
                } else {
                    if up_z < 0.85 || !com_ok {
                        self.standup_in_calm_hold = false;
                    }
                    self.standup_settled_ticks = 0;
                }

                let holding_static_upright = (up_ok && com_ok && foot_ok && speed_ok && static_standup_hold)
                    || (self.standup_in_calm_hold && up_z >= 0.85 && com_ok && static_standup_hold);
                if self.standup_active && !self.standup_unfold_active && !holding_static_upright {
                    self.standup_attempt_ticks = self.standup_attempt_ticks.saturating_add(1);
                    if self.stuck_up_z_window.len() >= STUCK_WINDOW_TICKS {
                        self.stuck_up_z_window.pop_front();
                    }
                    self.stuck_up_z_window.push_back(up_z);
                    let com_sample = if com_h.is_finite() { com_h } else { 0.0 };
                    if self.stuck_com_h_window.len() >= STUCK_WINDOW_TICKS {
                        self.stuck_com_h_window.pop_front();
                    }
                    self.stuck_com_h_window.push_back(com_sample);

                    if self.standup_attempt_ticks >= STUCK_TRIGGER_ATTEMPT_TICKS
                        && self.stuck_up_z_window.len() >= STUCK_WINDOW_TICKS
                        && self.stuck_com_h_window.len() >= STUCK_WINDOW_TICKS
                    {
                        let (mut min_up, mut max_up) = (f32::INFINITY, f32::NEG_INFINITY);
                        for &v in &self.stuck_up_z_window {
                            if v < min_up {
                                min_up = v;
                            }
                            if v > max_up {
                                max_up = v;
                            }
                        }
                        let (mut min_ch, mut max_ch) = (f32::INFINITY, f32::NEG_INFINITY);
                        for &v in &self.stuck_com_h_window {
                            if v < min_ch {
                                min_ch = v;
                            }
                            if v > max_ch {
                                max_ch = v;
                            }
                        }
                        let fast_stagnation_stuck = up_z < STUCK_TRIGGER_MAX_UP_Z
                            && (max_up - min_up) < STUCK_TRIGGER_MAX_UP_Z_SPAN
                            && (max_ch - min_ch) < STUCK_TRIGGER_MAX_COM_H_SPAN_M;
                        let hard_timeout_stuck = self.standup_attempt_ticks
                            >= STUCK_HARD_TIMEOUT_TICKS
                            && max_up < STUCK_HARD_MAX_UP_Z;
                        let wedged_stagnation_stuck = self.standup_attempt_ticks
                            >= STUCK_WEDGED_ATTEMPT_TICKS
                            && (!up_ok || !com_ok || !foot_ok)
                            && (max_up - min_up) < STUCK_WEDGED_MAX_UP_Z_SPAN
                            && (max_ch - min_ch) < STUCK_WEDGED_MAX_COM_H_SPAN_M;
                        if fast_stagnation_stuck || hard_timeout_stuck || wedged_stagnation_stuck {
                            self.unstick_ticks_remaining = UNSTICK_REFLEX_TICKS;
                            self.standup_settled_ticks = 0;
                            self.unstick_start_targets =
                                self.clamp_to_joint_rom(&self.last_targets);
                        }
                    }
                }
            } else {
                self.standup_settled_ticks = 0;
            }
        }

        let standup_forced = self.standup_active || mode_override == Some(GooseMode::Standup);
        if standup_forced {
            self.stand_hold_active = false;
            self.crouch_active = false;
            self.run_decel_cyclic_clock_active = false;
            self.reset_gait_handoff(V3GaitState::Standup);
            self.preempt_active_goal_by_standup();
        }

        let hold_enforced =
            !standup_forced && (self.safe_hold_active || self.derate_level == DerateLevel::Hold);
        let vel_scale = self.derate_level.velocity_scale();
        let (raw_vx, raw_vy, raw_vyaw) = if standup_forced || hold_enforced {
            (0.0, 0.0, 0.0)
        } else {
            (vx * vel_scale, vy * vel_scale, vyaw * vel_scale)
        };
        let mut eff_upper = if standup_forced || hold_enforced {
            [0.0; 6]
        } else {
            upper_6dof
        };
        let mut eff_cmd10 = if standup_forced || hold_enforced {
            0.0
        } else {
            resolve_cmd10_scalar(
                reserved_jump,
                opts.target_torso_pitch_rad,
                opts.target_torso_pitch_rad.is_some(),
            )
            .map_err(RobotError::Contract)?
        };
        let mut eff_h = if standup_forced || hold_enforced {
            Some(self.safety.nominal_com_height_m)
        } else {
            target_com_height
        };

        let (eff_vx, eff_vy, eff_vyaw, routed_mode_override, routed_skill, eff_phase_hz) =
            if enable_3c_routing && !standup_forced && !hold_enforced {
                self.resolve_gait_handoff(
                    sensors,
                    extero_valid,
                    height_scan,
                    support_slope_deg,
                    support_plane_rms_m,
                    raw_vx,
                    raw_vy,
                    raw_vyaw,
                    mode_override,
                    requested_skill,
                    opts.sprint,
                    opts.crouch,
                    opts.stand_hold,
                )
            } else {
                self.run_decel_cyclic_clock_active = false;
                if hold_enforced {
                    self.stand_hold_active = false;
                    self.crouch_active = false;
                    self.reset_gait_handoff(V3GaitState::Stand);
                }
                let hz = if standup_forced {
                    self.walk_phase_hz()
                } else {
                    self.skill_phase_hz(requested_skill)
                };
                (raw_vx, raw_vy, raw_vyaw, mode_override, requested_skill, hz)
            };
        self.active_phase_hz = eff_phase_hz;

        let effective_control_mode = if hold_enforced {
            V3ControlMode::SafeHold
        } else {
            control_mode
        };

        let effective_mode = if standup_forced {
            GooseMode::Standup
        } else if hold_enforced {
            GooseMode::Stand
        } else if let Some(explicit) = routed_mode_override {
            explicit
        } else if eff_vx.abs() > 0.02 || eff_vy.abs() > 0.02 || eff_vyaw.abs() > 0.03 {
            GooseMode::Locomotion
        } else {
            GooseMode::Stand
        };

        // N-skill routing: StandUp ALWAYS takes strict precedence; otherwise dispatch routed
        // skill (e.g. "run", "loco_manip", "pickup", "jump", custom) or default "locomotion"
        // without mutating obs[267:270].
        let desired_skill = if effective_mode == GooseMode::Standup {
            SKILL_STANDUP
        } else if hold_enforced {
            SKILL_LOCOMOTION
        } else {
            routed_skill.unwrap_or(SKILL_LOCOMOTION)
        };

        let effective_standup_skill =
            desired_skill == SKILL_STANDUP || effective_mode == GooseMode::Standup;
        let effective_run_active = desired_skill == SKILL_RUN && !effective_standup_skill;
        self.crouch_active = opts.crouch
            && !effective_run_active
            && !self.stand_hold_active
            && !effective_standup_skill;

        if effective_standup_skill {
            eff_upper = [0.0; 6];
            eff_cmd10 = 0.0;
        } else if effective_run_active {
            // Hard Wave 7 invariant: run skill ALWAYS receives 0.326 m nominal height & zero upper_6dof/cmd10.
            eff_h = Some(RUN_NOMINAL_COM_HEIGHT_M);
            eff_upper = [0.0; 6];
            eff_cmd10 = 0.0;
        } else if self.stand_hold_active {
            eff_h = Some(self.safety.nominal_com_height_m);
            eff_upper = [0.0; 6];
            eff_cmd10 = 0.0;
        } else if self.crouch_active && eff_h.is_none() {
            eff_h = Some(CROUCH_DEFAULT_COM_HEIGHT_M);
        }
        self.last_cmd10 = eff_cmd10;

        let clamped_height = eff_h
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
                upper_6dof: eff_upper,
                reserved_jump: eff_cmd10,
                mode: effective_mode,
            }
        };

        let run_decel_cyclic = self.run_decel_cyclic_clock_active
            && desired_skill == SKILL_RUN
            && effective_mode == GooseMode::Stand
            && eff_phase_hz > 0.0
            && self.has_run_policy();
        let use_cyclic_clock =
            (effective_mode == GooseMode::Locomotion && eff_phase_hz > 0.0) || run_decel_cyclic;
        let gait_clock = if use_cyclic_clock {
            let (s, c) = self.phase.sin_cos();
            [s, c]
        } else {
            V3_NON_CYCLIC_CLOCK
        };
        self.last_run_decel_cyclic_clock = run_decel_cyclic;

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
        if self.history_needs_reinit || self.tick_count == 0 {
            self.history = [frame; V3_HISTORY_LEN];
            self.history_needs_reinit = false;
        } else {
            self.history.copy_within(1..V3_HISTORY_LEN, 0);
            self.history[V3_HISTORY_LEN - 1] = frame;
        }

        let eff_extero = if extero_valid > 0.5 { 1.0 } else { 0.0 };
        let cmd_arr = cmd.to_array();
        let obs = assemble_v3_observation(&self.history, &cmd_arr, eff_extero, height_scan);

        let unstick_reflex_active = self.standup_active && self.unstick_ticks_remaining > 0;
        let (mut raw_targets, effective_slot, effective_skill) = if unstick_reflex_active {
            (
                self.compute_unstick_reflex_targets(),
                V3PolicySlot::Standup,
                SKILL_STANDUP.to_owned(),
            )
        } else {
            self.skills
                .predict_or_neutral(desired_skill, &obs, &self.neutral)?
        };
        if self.standup_active && self.standup_unfold_active && !unstick_reflex_active {
            raw_targets[..6].copy_from_slice(&self.standup_unfold_targets);
        }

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

        // Advance gait phase during active cyclic locomotion or cyclic-clock RUN_DECEL braking
        // (paused in Stand/Standup/NeutralHold).
        if use_cyclic_clock && effective_slot != V3PolicySlot::NeutralHold {
            self.phase = (self.phase
                + std::f32::consts::TAU * eff_phase_hz * (V3_POLICY_DT as f32))
                .rem_euclid(std::f32::consts::TAU);
        }

        self.last_targets = final_targets;
        self.prev_encoded = self.targets_codec.encode(&final_targets);
        self.last_unstick_reflex_active = unstick_reflex_active;
        if unstick_reflex_active {
            self.unstick_ticks_remaining = self.unstick_ticks_remaining.saturating_sub(1);
            if self.unstick_ticks_remaining == 0 {
                // On reflex exit (1 -> 0): clear 4x64 proprio history ring buffer, reset attempt
                // timer & stuck window, increment retry counter, and alternate lateral roll sign.
                self.history = [[0.0; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN];
                self.history_needs_reinit = true;
                self.standup_attempt_ticks = 0;
                self.clear_stuck_window();
                self.standup_retry_count = self.standup_retry_count.saturating_add(1);
                self.unstick_roll_sign = -self.unstick_roll_sign;
            }
        }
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
            run_loaded: self.has_run_policy(),
            loco_manip_loaded: self.has_loco_manip_policy(),
            gait_state: self.gait_state,
            active_phase_hz: self.active_phase_hz,
            stand_hold_active: self.stand_hold_active,
            run_decel_cyclic_clock: self.last_run_decel_cyclic_clock,
            crouch_active: self.crouch_active,
            omni_bridge_active: self.omni_bridge_active,
            target_torso_pitch_rad: self.last_cmd10,
            pickup_phase: self.last_pickup_phase,
            standup_retry_count: self.standup_retry_count,
            unstick_reflex_active,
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
    fn standup_pre_handoff_upper_unfold_neutralizes_neck_and_reinits_history() {
        let mut folded_pose = v3_stand_pose(0.0).expect("pose");
        folded_pose[1] = 0.90; // neck_pitch folded
        folded_pose[3] = -1.44; // head_pitch folded
        let neutral_pose = v3_stand_pose(0.0).expect("neutral");

        let safety = V3SafetyConfig {
            standup_recovery_up_z: 0.92,
            standup_settle_ticks: 25,
            ..V3SafetyConfig::default()
        };
        let mut ctrl = GooseDualPolicyController::new(safety.clone(), false).expect("ctrl");
        ctrl.register_skill(
            SKILL_STANDUP,
            Box::new(ConstantV3Actor::new("su_folded", folded_pose).expect("su")),
        );
        ctrl.register_skill(
            SKILL_LOCOMOTION,
            Box::new(ConstantV3Actor::new("loco_neutral", neutral_pose).expect("loco")),
        );

        let mut sensors = GooseSensorInput::default();
        sensors.up_z = 0.98;
        sensors.foot_contact = [1.0, 1.0];
        sensors.qpos[1] = 0.90;
        sensors.qpos[3] = -1.44;

        // 1) Folded neck ramps down at 0.06 rad/tick after 12 settle ticks, exits immediately once
        //    command <= 0.02 and measured |q_upp| <= 0.22, and uniformly re-inits 4x64 history.
        ctrl.trigger_standup();
        let mut saw_unfold = false;
        let mut handoff_obs: Option<[f32; V3_OBS_DIM]> = None;
        let mut prev_head_cmd = -1.44_f32;
        for tick in 1..=60 {
            let (tgt, tel, obs) = ctrl
                .step_velocity(&sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("step");
            if tick < STANDUP_UNFOLD_START_TICKS {
                assert!(tel.auto_standup_active);
                assert!(!ctrl.standup_unfold_active);
                prev_head_cmd = tgt[3];
            } else if tel.auto_standup_active {
                saw_unfold = true;
                assert!(ctrl.standup_unfold_active);
                assert!((tgt[3] - prev_head_cmd - STANDUP_UNFOLD_RATE_RAD).abs() <= 1e-4 || tgt[3].abs() <= 1e-4);
                assert_eq!(tgt[V3_BEAK_AXIS], 0.0);
                prev_head_cmd = tgt[3];
                sensors.qpos[1] = tgt[1];
                sensors.qpos[3] = tgt[3];
                assert_eq!(ctrl.standup_attempt_ticks, (STANDUP_UNFOLD_START_TICKS - 1) as u32);
            } else {
                assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
                handoff_obs = Some(obs);
                break;
            }
        }
        assert!(saw_unfold, "must enter pre-handoff upper-body unfold");
        let obs = handoff_obs.expect("must hand off to locomotion cleanly");
        let f0 = &obs[0..V3_PROPRIO_FRAME_DIM];
        for h in 1..V3_HISTORY_LEN {
            let fh = &obs[h * V3_PROPRIO_FRAME_DIM..(h + 1) * V3_PROPRIO_FRAME_DIM];
            assert_eq!(fh, f0, "handoff tick must uniformly re-init 4x64 history");
        }
        assert!(sensors.qpos[1].abs() <= STANDUP_EXIT_MAX_UPPER_RAD);
        assert!(sensors.qpos[3].abs() <= STANDUP_EXIT_MAX_UPPER_RAD);

        // 2) Tilt dip (up_z = 0.80) mid-unfold aborts unfold and stays in standup.
        ctrl.reset();
        sensors.qpos[1] = 0.90;
        sensors.qpos[3] = -1.44;
        sensors.up_z = 0.98;
        ctrl.trigger_standup();
        for _ in 0..STANDUP_UNFOLD_START_TICKS + 2 {
            let _ = ctrl
                .step_velocity(&sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("pre-dip");
        }
        assert!(ctrl.standup_unfold_active);
        sensors.up_z = 0.80;
        let (_, tel_dip, _) = ctrl
            .step_velocity(&sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .expect("dip");
        assert!(tel_dip.auto_standup_active);
        assert!(!ctrl.standup_unfold_active);
        assert_eq!(ctrl.standup_settled_ticks, 0);

        // 3) Already neutral upper body bypasses unfold with zero extra delay.
        ctrl.reset();
        ctrl.register_skill(
            SKILL_STANDUP,
            Box::new(ConstantV3Actor::new("su_neutral", neutral_pose).expect("su_n")),
        );
        sensors = GooseSensorInput::default();
        sensors.up_z = 0.98;
        sensors.foot_contact = [1.0, 1.0];
        ctrl.trigger_standup();
        for tick in 1..=safety.standup_settle_ticks {
            let (_, tel, _) = ctrl
                .step_velocity(&sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("neutral step");
            assert!(!ctrl.standup_unfold_active);
            if tick < safety.standup_settle_ticks {
                assert!(tel.auto_standup_active);
            } else {
                assert!(!tel.auto_standup_active);
                assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
            }
        }

        // 4) Explicit requested_skill = Some("standup") skips unfold even when neck is folded.
        ctrl.reset();
        ctrl.register_skill(
            SKILL_STANDUP,
            Box::new(ConstantV3Actor::new("su_folded2", folded_pose).expect("su_f2")),
        );
        sensors.qpos[1] = 0.90;
        sensors.qpos[3] = -1.44;
        ctrl.trigger_standup();
        for tick in 1..=safety.standup_settle_ticks {
            let (tgt, tel, _) = ctrl
                .step_velocity_3c(
                    &sensors,
                    1.0,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    [0.0; 6],
                    0.0,
                    None,
                    Some(SKILL_STANDUP),
                    V3StepOptions::default(),
                )
                .expect("standup-only step");
            assert!(!ctrl.standup_unfold_active);
            if tick == safety.standup_settle_ticks {
                assert!(!tel.auto_standup_active);
                assert!((tgt[3] - (-1.44)).abs() <= 1e-4);
            }
        }
    }

    #[test]
    fn standup_holds_on_steep_slope_when_idle_and_unfolds_on_motion_cmd() {
        let mut folded_pose = v3_stand_pose(0.0).expect("pose");
        folded_pose[1] = 0.90;
        folded_pose[3] = -1.44;
        let neutral_pose = v3_stand_pose(0.0).expect("neutral");
        let safety = V3SafetyConfig {
            standup_recovery_up_z: 0.92,
            standup_settle_ticks: 25,
            ..V3SafetyConfig::default()
        };

        let make_slope_scan = |uphill: bool| {
            let mut scan = [0.0_f32; V3_HEIGHT_SCAN_DIM];
            let t = 15.0_f32.to_radians().tan();
            for ix in 0..17 {
                for iy in 0..11 {
                    let coord = if uphill {
                        (ix as f32 - 4.0) * 0.10
                    } else {
                        (iy as f32 - 5.0) * 0.10
                    };
                    scan[ix * 11 + iy] = coord * t;
                }
            }
            scan
        };

        // 1) 15-deg uphill & 15-deg cross-slope idle hold -> stays in standup with zero unfold & no stuck trigger.
        for uphill in [true, false] {
            let scan = make_slope_scan(uphill);
            let mut ctrl = GooseDualPolicyController::new(safety.clone(), false).expect("ctrl");
            ctrl.register_skill(
                SKILL_STANDUP,
                Box::new(ConstantV3Actor::new("su_f", folded_pose).expect("su")),
            );
            ctrl.register_skill(
                SKILL_LOCOMOTION,
                Box::new(ConstantV3Actor::new("loco_n", neutral_pose).expect("loco")),
            );
            let mut sensors = GooseSensorInput::default();
            sensors.up_z = 0.966;
            sensors.foot_contact = [1.0, 1.0];
            sensors.qpos[1] = 0.90;
            sensors.qpos[3] = -1.44;
            ctrl.trigger_standup();
            for tick in 1..=200 {
                let (_, tel, obs) = ctrl
                    .step_velocity(&sensors, 1.0, Some(&scan), 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                    .expect("idle slope step");
                assert!(tel.auto_standup_active, "must hold standup idle on 15-deg slope (uphill={uphill})");
                assert_eq!(tel.active_policy, V3PolicySlot::Standup);
                assert!(!ctrl.standup_unfold_active);
                assert!(!tel.unstick_reflex_active);
                if tick >= STANDUP_UNFOLD_START_TICKS {
                    assert!(ctrl.standup_in_calm_hold, "must engage StandUp calm-hold mode (uphill={uphill})");
                    assert_eq!(&obs[V3_COMMAND_START + 11..V3_COMMAND_START + 14], &[0.0, 0.0, 1.0]);
                }
            }
            assert_eq!(ctrl.standup_attempt_ticks, 0);

            // 2) Active motion command (vx=0.42) immediately releases hold, unfolds smoothly at 0.06 rad/tick, and hands off.
            let mut saw_unfold = false;
            let mut handed_off = false;
            for _ in 0..60 {
                let (tgt, tel, _) = ctrl
                    .step_velocity(&sensors, 1.0, Some(&scan), 0.42, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                    .expect("move slope step");
                if tel.auto_standup_active {
                    saw_unfold |= ctrl.standup_unfold_active;
                    sensors.qpos[1] = tgt[1];
                    sensors.qpos[3] = tgt[3];
                } else {
                    assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
                    handed_off = true;
                    break;
                }
            }
            assert!(saw_unfold && handed_off, "motion cmd must release hold, unfold, and hand off (uphill={uphill})");
        }

        // 3) Discrete 10 cm vertical step cliff across ix=4 (RMS ~0.0245 > 0.020) does NOT hold in standup.
        let mut step_scan = [0.0_f32; V3_HEIGHT_SCAN_DIM];
        for ix in 4..17 {
            for iy in 0..11 {
                step_scan[ix * 11 + iy] = 0.10;
            }
        }
        let (step_deg, step_rms) = local_support_plane_slope(Some(&step_scan), 1.0);
        assert!(step_deg >= STANDUP_STEEP_SLOPE_HOLD_DEG);
        assert!(step_rms > STANDUP_STEEP_SLOPE_MAX_PLANE_RMS_M, "rms={step_rms}");

        let mut ctrl = GooseDualPolicyController::new(safety.clone(), false).expect("ctrl");
        ctrl.register_skill(
            SKILL_STANDUP,
            Box::new(ConstantV3Actor::new("su_f", folded_pose).expect("su")),
        );
        ctrl.register_skill(
            SKILL_LOCOMOTION,
            Box::new(ConstantV3Actor::new("loco_n", neutral_pose).expect("loco")),
        );
        let mut sensors = GooseSensorInput::default();
        sensors.up_z = 0.98;
        sensors.foot_contact = [1.0, 1.0];
        sensors.qpos[1] = 0.90;
        sensors.qpos[3] = -1.44;
        ctrl.trigger_standup();
        let mut step_handed_off = false;
        for _ in 0..60 {
            let (tgt, tel, _) = ctrl
                .step_velocity(&sensors, 1.0, Some(&step_scan), 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("step cliff");
            if tel.auto_standup_active {
                sensors.qpos[1] = tgt[1];
                sensors.qpos[3] = tgt[3];
            } else {
                step_handed_off = true;
                break;
            }
        }
        assert!(step_handed_off, "discrete 10cm step cliff must unfold and hand off normally");

        // 4) Reactive anti-loop latch: idle re-fall within 150 ticks of standup exit holds calmly in
        //    StandUp with GooseMode::Standup ([0,0,1]) until a motion command releases it.
        let mut ctrl_rl = GooseDualPolicyController::new(safety, true).expect("ctrl_rl");
        ctrl_rl.register_skill(
            SKILL_STANDUP,
            Box::new(ConstantV3Actor::new("su_f_rl", folded_pose).expect("su_rl")),
        );
        ctrl_rl.register_skill(
            SKILL_LOCOMOTION,
            Box::new(ConstantV3Actor::new("loco_n_rl", neutral_pose).expect("loco_rl")),
        );
        let flat_scan = [0.0_f32; V3_HEIGHT_SCAN_DIM];
        let mut s_rl = GooseSensorInput::default();
        s_rl.up_z = 0.98;
        s_rl.foot_contact = [1.0, 1.0];
        s_rl.qpos[1] = 0.90;
        s_rl.qpos[3] = -1.44;
        ctrl_rl.trigger_standup();
        let mut first_exit = false;
        for _ in 0..60 {
            let (tgt, tel, _) = ctrl_rl
                .step_velocity(&s_rl, 1.0, Some(&flat_scan), 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("first exit");
            if tel.auto_standup_active {
                s_rl.qpos[1] = tgt[1];
                s_rl.qpos[3] = tgt[3];
            } else {
                first_exit = true;
                break;
            }
        }
        assert!(first_exit);
        // Simulate quick re-fall within 150 ticks while idle.
        s_rl.up_z = 0.20;
        for _ in 0..ctrl_rl.safety.auto_standup_trigger_ticks {
            let _ = ctrl_rl
                .step_velocity(&s_rl, 1.0, Some(&flat_scan), 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("refall trigger");
        }
        assert!(ctrl_rl.standup_active);
        assert!(ctrl_rl.standup_hold_until_motion);
        s_rl.up_z = 0.98;
        s_rl.qpos[1] = 0.90;
        s_rl.qpos[3] = -1.44;
        for tick in 1..=60 {
            let (_, tel, obs) = ctrl_rl
                .step_velocity(&s_rl, 1.0, Some(&flat_scan), 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("reactive hold");
            assert!(tel.auto_standup_active);
            assert!(!ctrl_rl.standup_unfold_active);
            if tick >= STANDUP_UNFOLD_START_TICKS {
                assert!(ctrl_rl.standup_in_calm_hold);
                assert_eq!(&obs[V3_COMMAND_START + 11..V3_COMMAND_START + 14], &[0.0, 0.0, 1.0]);
            }
        }
        // Motion command clears reactive latch, unfolds, and hands off.
        let mut released = false;
        for _ in 0..60 {
            let (tgt, tel, _) = ctrl_rl
                .step_velocity(&s_rl, 1.0, Some(&flat_scan), 0.42, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("reactive release");
            if tel.auto_standup_active {
                s_rl.qpos[1] = tgt[1];
                s_rl.qpos[3] = tgt[3];
            } else {
                assert!(!ctrl_rl.standup_hold_until_motion);
                assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
                released = true;
                break;
            }
        }
        assert!(released);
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
        let has_ort = find_default_ort_dylib().is_some();
        if !has_ort {
            // Avoid failing offline unit suites when dynamic onnxruntime library is not available.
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

    #[test]
    fn standup_exit_gate_blocks_premature_unlatch_on_low_com_missing_foot_or_high_speed() {
        let default_safety = V3SafetyConfig::default();
        assert!((default_safety.standup_recovery_up_z - 0.92).abs() < 1e-6);
        assert!(default_safety.require_foot_contact_for_standup_exit);

        let safety = V3SafetyConfig {
            auto_standup_trigger_ticks: 2,
            standup_settle_ticks: 4,
            ..V3SafetyConfig::default()
        };
        let mut ctrl = GooseDualPolicyController::new(safety, true).expect("ctrl");
        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("standup", v3_stand_pose(0.0).expect("su")).expect("su"),
        )));
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("locomotion", v3_stand_pose(0.18).expect("loco")).expect("loco"),
        )));

        let mut high_up = GooseSensorInput {
            up_z: 0.96,
            foot_contact: [1.0, 1.0],
            ..GooseSensorInput::default()
        };

        // 1) Low CoM height (0.19 < 0.24) blocks unlatch even when up_z >= 0.94, feet loaded, speed 0.
        ctrl.trigger_standup();
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.19,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        for _ in 0..10 {
            let (_, tel, _) = ctrl
                .step_velocity(&high_up, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("low com step");
            assert!(tel.auto_standup_active);
            assert_eq!(tel.policy_mode, GooseMode::Standup);
            assert!(!tel.unstick_reflex_active);
        }

        // 2) Missing foot contact ([0.0, 0.0] => forces <= 5 N) blocks unlatch even when up_z >= 0.94 & com_h = 0.32.
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.32,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        high_up.foot_contact = [0.0, 0.0];
        for _ in 0..10 {
            let (_, tel, _) = ctrl
                .step_velocity(&high_up, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("no foot contact step");
            assert!(tel.auto_standup_active);
            assert_eq!(tel.policy_mode, GooseMode::Standup);
        }

        // 3) High horizontal speed (0.80 > 0.35 m/s) blocks unlatch even when up_z >= 0.94, com_h = 0.32, feet loaded.
        high_up.foot_contact = [1.0, 1.0];
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.32,
            vel_body_mps: [0.80, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        for _ in 0..10 {
            let (_, tel, _) = ctrl
                .step_velocity(&high_up, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("high speed step");
            assert!(tel.auto_standup_active);
            assert_eq!(tel.policy_mode, GooseMode::Standup);
        }

        // 4) Once all 4 gates hold (up_z >= 0.92, com_h >= 0.24, foot_contact, speed_xy <= 0.35),
        //    StandUp settles cleanly after standup_settle_ticks (4).
        high_up.up_z = 0.94;
        high_up.foot_contact = [1.0, 0.0];
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.28,
            vel_body_mps: [0.15, 0.10, 0.0],
            ..V3System15Sensors::default()
        });
        for tick in 1..=4 {
            let (_, tel, _) = ctrl
                .step_velocity(&high_up, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("settle step");
            if tick < 4 {
                assert!(tel.auto_standup_active, "tick={tick}");
            } else {
                assert!(!tel.auto_standup_active, "tick={tick}");
                assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
            }
        }

        // 5) Optional override require_foot_contact_for_standup_exit = false permits synthetic zero-force settle.
        let mut ctrl_no_fc = GooseDualPolicyController::new(
            V3SafetyConfig {
                standup_settle_ticks: 2,
                require_foot_contact_for_standup_exit: false,
                ..V3SafetyConfig::default()
            },
            true,
        )
        .expect("ctrl_no_fc");
        ctrl_no_fc.trigger_standup();
        ctrl_no_fc.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.30,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        let zero_fc = GooseSensorInput {
            up_z: 0.95,
            foot_contact: [0.0, 0.0],
            ..GooseSensorInput::default()
        };
        for _ in 0..2 {
            let _ = ctrl_no_fc
                .step_velocity(&zero_fc, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("no-fc settle");
        }
        assert!(!ctrl_no_fc.is_standup_active());
    }

    #[test]
    fn stuck_recovery_reflex_triggers_at_130_alternates_roll_clears_history_and_resumes_standup() {
        let safety = V3SafetyConfig {
            standup_settle_ticks: 3,
            ..V3SafetyConfig::default()
        };
        let mut ctrl = GooseDualPolicyController::new(safety.clone(), true).expect("ctrl");
        let codec = V3UnifiedTargets::default_v3().expect("codec");

        let su_calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::<[f32; V3_OBS_DIM]>::new()));
        let su_calls_clone = su_calls.clone();
        let su_pose = v3_stand_pose(0.0).expect("su pose");
        ctrl.hot_swap_standup(Some(Box::new(ClosureV3Actor::new(
            "spy_standup",
            move |obs: &[f32; V3_OBS_DIM]| {
                su_calls_clone.lock().expect("lock").push(*obs);
                Ok(su_pose)
            },
        ))));
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("loco", v3_stand_pose(0.18).expect("loco")).expect("loco"),
        )));

        // Flat stuck pose (supine/inverted up_z = -0.90, com_height_m = 0.18, folded legs).
        let mut stuck = GooseSensorInput {
            proj_grav: [0.0, 0.0, 0.90],
            up_z: -0.90,
            foot_contact: [0.0, 0.0],
            ..GooseSensorInput::default()
        };
        stuck.qpos[8] = -2.20;
        stuck.qpos[9] = 1.60;
        stuck.qpos[14] = 2.20;
        stuck.qpos[15] = -1.60;

        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.18,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        ctrl.trigger_standup();

        // Ticks 1..=129: standup actor runs normally, reflex inactive.
        for tick in 1..STUCK_TRIGGER_ATTEMPT_TICKS {
            let (_, tel, _) = ctrl
                .step_velocity(&stuck, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("pre-trigger step");
            assert!(tel.auto_standup_active, "tick={tick}");
            assert!(!tel.unstick_reflex_active, "tick={tick}");
            assert_eq!(tel.standup_retry_count, 0, "tick={tick}");
        }
        assert_eq!(su_calls.lock().expect("lock").len(), 129);
        assert_eq!(ctrl.unstick_roll_sign(), 1.0);

        // Tick 130..=161 (32 ticks): Stuck-Recovery Reflex #1 (+1.0 roll_sign).
        let mut prev_t = *ctrl.last_targets();
        let mut retry1_targets = Vec::with_capacity(UNSTICK_REFLEX_TICKS as usize);
        for r_idx in 0..UNSTICK_REFLEX_TICKS {
            let (t, tel, _) = ctrl
                .step_velocity(&stuck, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("reflex #1 step");
            assert!(tel.auto_standup_active);
            assert!(tel.unstick_reflex_active, "r_idx={r_idx}");
            assert_eq!(tel.active_policy, V3PolicySlot::Standup);
            assert_eq!(t[V3_BEAK_AXIS], 0.0);
            for j in 0..V3_NUM_JOINTS {
                assert!(t[j].is_finite(), "non-finite reflex target joint={j}");
                assert!(
                    t[j] >= codec.lower[j] - 1e-6 && t[j] <= codec.upper[j] + 1e-6,
                    "joint {j} target {} outside cmd range [{}, {}]",
                    t[j],
                    codec.lower[j],
                    codec.upper[j]
                );
                assert!(
                    t[j] >= codec.hard_lo[j] - 1e-6 && t[j] <= codec.hard_hi[j] + 1e-6,
                    "joint {j} target {} outside hard range [{}, {}]",
                    t[j],
                    codec.hard_lo[j],
                    codec.hard_hi[j]
                );
                assert!(
                    (t[j] - prev_t[j]).abs() <= safety.max_target_delta_rad + 1e-5,
                    "slew violated on joint {j} at r_idx={r_idx}: {} -> {}",
                    prev_t[j],
                    t[j]
                );
            }
            if r_idx + 1 < UNSTICK_REFLEX_TICKS {
                assert_eq!(tel.standup_retry_count, 0);
            } else {
                // Final reflex tick (1 -> 0 exit) increments retry count, flips roll sign, clears history.
                assert_eq!(tel.standup_retry_count, 1);
            }
            prev_t = t;
            retry1_targets.push(t);
        }
        // StandUp ONNX actor was NOT called during the 32 reflex ticks.
        assert_eq!(su_calls.lock().expect("lock").len(), 129);
        assert_eq!(ctrl.standup_retry_count(), 1);
        assert_eq!(ctrl.standup_attempt_ticks(), 0);
        assert_eq!(ctrl.unstick_ticks_remaining(), 0);
        assert!((ctrl.unstick_roll_sign() - (-1.0)).abs() < 1e-6);
        // 4x64 proprio history ring buffer is cleared immediately upon reflex exit.
        assert!(
            ctrl.history()
                .iter()
                .all(|frame| frame.iter().all(|&v| v == 0.0)),
            "4x64 history must be cleared on reflex exit"
        );

        // Next tick (162): resumes standup actor with clean freshly-tiled 4x64 history (no stale frames!).
        let mut post_reflex = stuck;
        post_reflex.qpos[0] = 0.27;
        let (_, tel_resume, obs_resume) = ctrl
            .step_velocity(
                &post_reflex,
                1.0,
                None,
                0.0,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                None,
            )
            .expect("resume standup");
        assert!(tel_resume.auto_standup_active);
        assert!(!tel_resume.unstick_reflex_active);
        assert_eq!(tel_resume.standup_retry_count, 1);
        assert_eq!(tel_resume.active_policy, V3PolicySlot::Standup);
        assert_eq!(su_calls.lock().expect("lock").len(), 130);
        for slot in 1..V3_HISTORY_LEN {
            let start = slot * V3_PROPRIO_FRAME_DIM;
            assert_eq!(
                &obs_resume[0..V3_PROPRIO_FRAME_DIM],
                &obs_resume[start..start + V3_PROPRIO_FRAME_DIM],
                "resumed standup obs must tile fresh frame across all 4 history slots"
            );
        }
        assert!((obs_resume[6] - 0.27).abs() < 1e-6);

        // Stay stuck for 128 more ticks (attempt_ticks 2..=129), then trigger retry #2 (-1.0 roll_sign).
        for _ in 0..(STUCK_TRIGGER_ATTEMPT_TICKS - 2) {
            let (_, tel, _) = ctrl
                .step_velocity(&stuck, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("retry2 buildup");
            assert!(!tel.unstick_reflex_active);
        }
        let mut retry2_targets = Vec::with_capacity(UNSTICK_REFLEX_TICKS as usize);
        for _ in 0..UNSTICK_REFLEX_TICKS {
            let (t, tel, _) = ctrl
                .step_velocity(&stuck, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("reflex #2 step");
            assert!(tel.unstick_reflex_active);
            retry2_targets.push(t);
        }
        assert_eq!(ctrl.standup_retry_count(), 2);
        assert!((ctrl.unstick_roll_sign() - 1.0).abs() < 1e-6);

        // Verify roll_sign alternation produced opposite lateral hip_roll and asymmetric Phase-2 leg kicks.
        let r1_end = retry1_targets[UNSTICK_REFLEX_TICKS as usize - 1];
        let r2_end = retry2_targets[UNSTICK_REFLEX_TICKS as usize - 1];
        assert!(r1_end[7] > 0.20 && r2_end[7] < -0.05, "right_hip_roll must flip sign");
        assert!(r1_end[13] > 0.05 && r2_end[13] < -0.20, "left_hip_roll must flip sign");
        assert!(
            r1_end[9] > 1.0 && r2_end[9] < 0.35 && r1_end[15] > -0.35 && r2_end[15] < -1.0,
            "Phase 2 tuck/extend leg roles must mirror across retry #1 and #2"
        );
        // Verify safe neck/head retraction UP/BACK away from ground on both retries.
        assert!(r1_end[1] < -0.25 && r1_end[3] < -0.25);
        assert!(r2_end[1] < -0.25 && r2_end[3] < -0.25);

        // Verify reset() clears standup_retry_count and unstick state cleanly.
        ctrl.reset();
        assert_eq!(ctrl.standup_retry_count(), 0);
        assert!(!ctrl.unstick_reflex_active());
        assert_eq!(ctrl.unstick_ticks_remaining(), 0);
        assert!((ctrl.unstick_roll_sign() - 1.0).abs() < 1e-6);

        // Also verify clean upright settle resets standup_retry_count back to 0.
        ctrl.trigger_standup();
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.18,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        for _ in 0..(STUCK_TRIGGER_ATTEMPT_TICKS + UNSTICK_REFLEX_TICKS - 1) {
            let _ = ctrl
                .step_velocity(&stuck, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("retry before settle");
        }
        assert_eq!(ctrl.standup_retry_count(), 1);
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.32,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        let upright = GooseSensorInput::default();
        for _ in 0..3 {
            let _ = ctrl
                .step_velocity(&upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("clean settle");
        }
        assert!(!ctrl.is_standup_active());
        assert_eq!(ctrl.standup_retry_count(), 0);
    }

    #[test]
    fn anti_thrash_hard_timeout_triggers_unstick_at_tick_180_even_when_rocking() {
        assert_eq!(STUCK_HARD_TIMEOUT_TICKS, 180);
        assert!((STUCK_HARD_MAX_UP_Z - 0.55).abs() < 1e-6);

        let safety = V3SafetyConfig {
            standup_settle_ticks: 3,
            ..V3SafetyConfig::default()
        };
        let mut ctrl = GooseDualPolicyController::new(safety, true).expect("ctrl");
        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("standup", v3_stand_pose(0.0).expect("su")).expect("su"),
        )));

        ctrl.trigger_standup();

        // Oscillate up_z between -0.4 and +0.4 (span 0.80 >= 0.10) and com_h by +-0.04 m
        // (span 0.08 >= 0.035): fast stagnation trigger MUST NOT fire on ticks 1..=179,
        // and hard timeout MUST trigger unstick cleanly at tick 180.
        for tick in 1..STUCK_HARD_TIMEOUT_TICKS {
            let phase = (tick as f32) * 0.5;
            let up_z = 0.40 * phase.sin();
            let com_h = 0.16 + 0.04 * phase.cos();
            let sensors = GooseSensorInput {
                proj_grav: [0.0, (1.0 - up_z * up_z).max(0.0).sqrt(), -up_z],
                up_z,
                foot_contact: [0.0, 0.0],
                ..GooseSensorInput::default()
            };
            ctrl.update_system15_sensors(V3System15Sensors {
                com_height_m: com_h,
                vel_body_mps: [0.0, 0.0, 0.0],
                ..V3System15Sensors::default()
            });
            let (_, tel, _) = ctrl
                .step_velocity(&sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("thrash pre-180");
            assert!(tel.auto_standup_active, "tick={tick}");
            assert!(
                !tel.unstick_reflex_active,
                "rocking/thrashing must not trip fast stagnation before tick 180 (tick={tick})"
            );
            assert_eq!(tel.standup_retry_count, 0, "tick={tick}");
        }

        // Tick 180: hard timeout triggers 32-tick unstick reflex unconditionally (max_up <= 0.40 < 0.55).
        for r_idx in 0..UNSTICK_REFLEX_TICKS {
            let tick = STUCK_HARD_TIMEOUT_TICKS + r_idx;
            let phase = (tick as f32) * 0.5;
            let up_z = 0.40 * phase.sin();
            let com_h = 0.16 + 0.04 * phase.cos();
            let sensors = GooseSensorInput {
                proj_grav: [0.0, (1.0 - up_z * up_z).max(0.0).sqrt(), -up_z],
                up_z,
                foot_contact: [0.0, 0.0],
                ..GooseSensorInput::default()
            };
            ctrl.update_system15_sensors(V3System15Sensors {
                com_height_m: com_h,
                vel_body_mps: [0.0, 0.0, 0.0],
                ..V3System15Sensors::default()
            });
            let (targets, tel, _) = ctrl
                .step_velocity(&sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("anti-thrash reflex step");
            assert!(tel.unstick_reflex_active, "r_idx={r_idx}");
            assert!(targets.iter().all(|v| v.is_finite()));
            assert_eq!(targets[V3_BEAK_AXIS], 0.0);
        }
        assert_eq!(ctrl.standup_retry_count(), 1);
        assert!((ctrl.unstick_roll_sign() - (-1.0)).abs() < 1e-6);

        // Guard check: a slow climb reaching up_z = 0.65 (>= 0.55) within the last 1.0 s
        // MUST NOT falsely trigger the hard timeout at or past tick 180.
        ctrl.reset();
        ctrl.trigger_standup();
        for tick in 1..=(STUCK_HARD_TIMEOUT_TICKS + 20) {
            let up_z: f32 = if tick % 20 == 0 { 0.65 } else { 0.48 };
            let com_h: f32 = if tick % 2 == 0 { 0.22 } else { 0.16 };
            let sensors = GooseSensorInput {
                proj_grav: [0.0, (1.0_f32 - up_z * up_z).max(0.0).sqrt(), -up_z],
                up_z,
                foot_contact: [1.0, 1.0],
                ..GooseSensorInput::default()
            };
            ctrl.update_system15_sensors(V3System15Sensors {
                com_height_m: com_h,
                vel_body_mps: [0.0, 0.0, 0.0],
                ..V3System15Sensors::default()
            });
            let (_, tel, _) = ctrl
                .step_velocity(&sensors, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("slow-climb guard step");
            assert!(
                !tel.unstick_reflex_active,
                "slow climb reaching up_z=0.65 (>= 0.55) in last 1.0 s must not trigger hard timeout (tick={tick})"
            );
        }
    }

    #[test]
    fn wedged_mid_tilt_stagnation_triggers_unstick_and_calm_hold_stays_immune() {
        assert_eq!(STUCK_WEDGED_ATTEMPT_TICKS, 150);
        assert!((STUCK_WEDGED_MAX_UP_Z_SPAN - 0.06).abs() < 1e-6);
        assert!((STUCK_WEDGED_MAX_COM_H_SPAN_M - 0.025).abs() < 1e-6);

        let safety = V3SafetyConfig {
            standup_settle_ticks: 3,
            ..V3SafetyConfig::default()
        };
        let mut ctrl = GooseDualPolicyController::new(safety, true).expect("ctrl");
        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("standup", v3_stand_pose(0.0).expect("su")).expect("su"),
        )));

        // Part 1: wedged pose in [0.70, 0.92) dead zone (up_z=0.756, com_h=0.26, one foot loaded).
        let wedged_up_z = 0.756_f32;
        let wedged = GooseSensorInput {
            proj_grav: [0.0, (1.0 - wedged_up_z * wedged_up_z).sqrt(), -wedged_up_z],
            up_z: wedged_up_z,
            foot_contact: [1.0, 0.0],
            ..GooseSensorInput::default()
        };
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.26,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        ctrl.trigger_standup();

        for tick in 1..STUCK_WEDGED_ATTEMPT_TICKS {
            let (_, tel, _) = ctrl
                .step_velocity(&wedged, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("wedged pre-trigger");
            assert!(tel.auto_standup_active, "tick={tick}");
            assert!(!tel.unstick_reflex_active, "tick={tick}");
            assert_eq!(tel.standup_retry_count, 0, "tick={tick}");
        }
        for r_idx in 0..UNSTICK_REFLEX_TICKS {
            let (targets, tel, _) = ctrl
                .step_velocity(&wedged, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("wedged reflex");
            assert!(tel.unstick_reflex_active, "r_idx={r_idx}");
            assert!(targets.iter().all(|v| v.is_finite()));
            assert_eq!(targets[V3_BEAK_AXIS], 0.0);
        }
        assert_eq!(ctrl.standup_retry_count(), 1);
        assert!((ctrl.unstick_roll_sign() - (-1.0)).abs() < 1e-6);

        // Part 2: smooth 15-deg slope calm hold stays 100% immune across 220 ticks.
        ctrl.reset();
        ctrl.trigger_standup();
        let mut slope_scan = [0.0_f32; V3_HEIGHT_SCAN_DIM];
        let slope_tan = 15.0_f32.to_radians().tan();
        for ix in 0..17 {
            let x = (ix as f32 - 4.0) * 0.10;
            for iy in 0..11 {
                slope_scan[ix * 11 + iy] = slope_tan * x;
            }
        }
        let slope_upright = GooseSensorInput {
            proj_grav: [0.0, (1.0_f32 - 0.94 * 0.94).sqrt(), -0.94],
            up_z: 0.94,
            foot_contact: [1.0, 1.0],
            ..GooseSensorInput::default()
        };
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.30,
            vel_body_mps: [0.0, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        for tick in 1..=220 {
            let (_, tel, _) = ctrl
                .step_velocity(
                    &slope_upright,
                    1.0,
                    Some(&slope_scan),
                    0.0,
                    0.0,
                    0.0,
                    None,
                    [0.0; 6],
                    0.0,
                    None,
                )
                .expect("slope calm hold");
            assert!(tel.auto_standup_active, "tick={tick}");
            assert!(!tel.unstick_reflex_active, "calm hold must not trigger unstick (tick={tick})");
            assert_eq!(tel.standup_retry_count, 0, "tick={tick}");
        }
    }

    #[test]
    fn sprint_terrain_and_stability_fallback_with_hysteresis() {
        let mut ctrl = GooseDualPolicyController::new(V3SafetyConfig::default(), true).expect("ctrl");
        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("standup", v3_stand_pose(0.0).expect("su")).expect("su"),
        )));
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("locomotion", v3_stand_pose(0.18).expect("loco")).expect("loco"),
        )));
        ctrl.register_skill(
            SKILL_RUN,
            Box::new(ConstantV3Actor::new("run", v3_stand_pose(0.30).expect("run")).expect("run")),
        );

        let flat_scan = [-0.30_f32; V3_HEIGHT_SCAN_DIM];
        let mut ramp_scan = [-0.30_f32; V3_HEIGHT_SCAN_DIM];
        let slope_tan = 15.0_f32.to_radians().tan();
        for ix in 0..17 {
            let x = (ix as f32 - 4.0) * 0.10;
            for iy in 0..11 {
                ramp_scan[ix * 11 + iy] = -0.30 + slope_tan * x;
            }
        }
        let mut step_scan = [-0.30_f32; V3_HEIGHT_SCAN_DIM];
        for ix in 9..13 {
            for iy in 0..11 {
                step_scan[ix * 11 + iy] = -0.24; // +6 cm step ahead
            }
        }
        let upright = GooseSensorInput {
            up_z: 1.0,
            foot_contact: [1.0, 1.0],
            ..GooseSensorInput::default()
        };
        let sprint_opts = V3StepOptions {
            sprint: true,
            ..V3StepOptions::default()
        };

        // 1) Flat ground enters RUN cleanly.
        let (_, tel_run, _) = ctrl
            .step_velocity_3c(&upright, 1.0, Some(&flat_scan), 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, sprint_opts)
            .expect("flat sprint");
        assert_eq!(tel_run.gait_state, V3GaitState::Run);
        assert_eq!(tel_run.active_policy, V3PolicySlot::Run);

        // 2) 15 deg ramp triggers RUN_DECEL -> WALK (clamped <= 0.45 m/s).
        let (_, tel_dec, _) = ctrl
            .step_velocity_3c(&upright, 1.0, Some(&ramp_scan), 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, sprint_opts)
            .expect("ramp decel");
        assert_eq!(tel_dec.gait_state, V3GaitState::RunDecel);
        let mut walk_tel = tel_dec;
        for _ in 0..SPRINT_FALLBACK_COOLDOWN_TICKS {
            let (_, t, _) = ctrl
                .step_velocity_3c(&upright, 1.0, Some(&ramp_scan), 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, sprint_opts)
                .expect("ramp walk");
            walk_tel = t;
            if walk_tel.gait_state == V3GaitState::Walk {
                break;
            }
        }
        assert_eq!(walk_tel.gait_state, V3GaitState::Walk);
        assert_eq!(walk_tel.active_policy, V3PolicySlot::Locomotion);
        assert!(walk_tel.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6);

        // 3) Hysteresis cooldown refuses RUN re-entry until 25 consecutive flat+stable ticks.
        for _ in 0..(SPRINT_FALLBACK_COOLDOWN_TICKS - 1) {
            let (_, t, _) = ctrl
                .step_velocity_3c(&upright, 1.0, Some(&flat_scan), 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, sprint_opts)
                .expect("cooldown");
            assert_eq!(t.gait_state, V3GaitState::Walk);
            assert!(t.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6);
        }
        let (_, tel_re, _) = ctrl
            .step_velocity_3c(&upright, 1.0, Some(&flat_scan), 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, sprint_opts)
            .expect("re-enter");
        assert_eq!(tel_re.gait_state, V3GaitState::SprintGather);

        // 4) 6 cm step immediately cancels SPRINT_GATHER back to WALK.
        let (_, tel_cancel, _) = ctrl
            .step_velocity_3c(&upright, 1.0, Some(&step_scan), 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, sprint_opts)
            .expect("cancel gather");
        assert_eq!(tel_cancel.gait_state, V3GaitState::Walk);
        assert!(tel_cancel.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6);

        // 5) High |pitch_rate| blocks sprint even when blind.
        ctrl.reset();
        let pitched = GooseSensorInput {
            up_z: 1.0,
            ang_vel_body: [0.0, 4.2, 0.0],
            foot_contact: [1.0, 1.0],
            ..GooseSensorInput::default()
        };
        let (_, tel_inst, _) = ctrl
            .step_velocity_3c(&pitched, 0.0, None, 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, sprint_opts)
            .expect("instability");
        assert_eq!(tel_inst.gait_state, V3GaitState::Walk);
        assert!(tel_inst.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6);
    }

    #[test]
    fn reverse_loco_to_omni_bridge_combo_clamp_and_exit_ramp() {
        let mut ctrl = GooseDualPolicyController::new(V3SafetyConfig::default(), true).expect("ctrl");
        ctrl.blend_ticks = 0;
        ctrl.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("standup", v3_stand_pose(0.0).expect("su")).expect("su"),
        )));
        ctrl.hot_swap_locomotion(Some(Box::new(
            ConstantV3Actor::new("locomotion", v3_stand_pose(0.18).expect("loco")).expect("loco"),
        )));
        ctrl.register_skill(
            SKILL_LOCO_MANIP,
            Box::new(ConstantV3Actor::new("loco_manip", v3_stand_pose(0.18).expect("lm")).expect("lm")),
        );

        let upright = GooseSensorInput {
            up_z: 1.0,
            foot_contact: [1.0, 1.0],
            ..GooseSensorInput::default()
        };
        let opts = V3StepOptions::default();

        // 1) Sustained S ramps smoothly to -0.28 m/s.
        let mut cmds = Vec::new();
        for _ in 0..15 {
            let (_, tel, _) = ctrl
                .step_velocity_3c(&upright, 1.0, None, -0.30, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, opts)
                .expect("rev");
            assert_eq!(tel.active_policy, V3PolicySlot::LocoManip);
            cmds.push(tel.cmd_vx);
        }
        assert!((cmds[0] + OMNI_VX_SLEW_PER_TICK).abs() < 1e-5);
        assert!((cmds[14] + OMNI_PURE_MAX_REVERSE_VX_MPS).abs() < 1e-5);

        // 2) Combo S+D clamps strictly inside loco_manip training envelope.
        let mut last_sd = None;
        for _ in 0..5 {
            let (_, tel, _) = ctrl
                .step_velocity_3c(&upright, 1.0, None, -0.30, 0.0, -0.55, None, [0.0; 6], 0.0, None, None, opts)
                .expect("sd");
            last_sd = Some(tel);
        }
        let sd = last_sd.expect("sd tel");
        assert!(sd.cmd_vx >= -OMNI_COMBO_MAX_REVERSE_VX_MPS - 1e-5);
        assert!((sd.cmd_vyaw + OMNI_REVERSE_MAX_ABS_VYAW_RAD_S).abs() < 1e-5);

        // 3) Instant S -> W holds loco_manip in Stand (vx=0.0) then ramps locomotion 0 -> +0.45.
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.326,
            vel_body_mps: [-0.35, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        ctrl.step_velocity_3c(&upright, 1.0, None, -0.30, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, opts)
            .expect("rev mom");
        let (_, tel_br, _) = ctrl
            .step_velocity_3c(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, opts)
            .expect("s to w bridge");
        assert_eq!(tel_br.active_policy, V3PolicySlot::LocoManip);
        assert_eq!(tel_br.policy_mode, GooseMode::Stand);
        assert!((tel_br.cmd_vx).abs() < 1e-6);

        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.326,
            vel_body_mps: [0.02, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        let mut ramp_vxs = Vec::new();
        for _ in 0..45 {
            let (_, t, _) = ctrl
                .step_velocity_3c(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, opts)
                .expect("s to w exit");
            if t.active_policy == V3PolicySlot::Locomotion {
                ramp_vxs.push(t.cmd_vx);
            }
            if ramp_vxs.len() >= OMNI_EXIT_WALK_RAMP_TICKS {
                break;
            }
        }
        assert_eq!(ramp_vxs.len(), OMNI_EXIT_WALK_RAMP_TICKS);
        assert!(ramp_vxs[0] < 0.10);
        assert!((ramp_vxs[OMNI_EXIT_WALK_RAMP_TICKS - 1] - 0.45).abs() < 1e-5);

        // 4) Instant W -> S while moving forward triggers LOCO_TO_OMNI braking bridge on locomotion.
        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.326,
            vel_body_mps: [0.40, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        ctrl.step_velocity_3c(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, opts)
            .expect("fwd walk");
        let (_, tel_l2o, _) = ctrl
            .step_velocity_3c(&upright, 1.0, None, -0.30, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, opts)
            .expect("w to s bridge");
        assert_eq!(tel_l2o.active_policy, V3PolicySlot::Locomotion);
        assert_eq!(tel_l2o.policy_mode, GooseMode::Stand);
        assert!((tel_l2o.cmd_vx).abs() < 1e-6);

        ctrl.update_system15_sensors(V3System15Sensors {
            com_height_m: 0.326,
            vel_body_mps: [0.02, 0.0, 0.0],
            ..V3System15Sensors::default()
        });
        let mut entered_omni = false;
        for _ in 0..15 {
            let (_, t, _) = ctrl
                .step_velocity_3c(&upright, 1.0, None, -0.30, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, opts)
                .expect("w to s enter");
            if t.active_policy == V3PolicySlot::LocoManip {
                assert!((t.cmd_vx + OMNI_VX_SLEW_PER_TICK).abs() < 1e-5);
                entered_omni = true;
                break;
            }
        }
        assert!(entered_omni);
    }
}
