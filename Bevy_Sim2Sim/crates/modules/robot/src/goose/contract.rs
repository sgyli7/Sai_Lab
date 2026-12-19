//! Goose V0.3R3 280 V3 100 Hz implicit-PD ABI constants, observation layout, and target mapping.

use crate::contract::RobotError;

/// Canonical Goose V3 ABI schema version.
pub const V3_ABI_VERSION: u32 = 3;

/// Physics integration rate in Hz (100 Hz unified across MuJoCo, MJWarp, and Rapier).
pub const V3_PHYSICS_HZ: f64 = 100.0;

/// Physics integration timestep in seconds (`1 / 100 s`).
pub const V3_PHYSICS_DT: f64 = 0.010;

/// Policy / cerebellum control frequency in Hz (`50 Hz`).
pub const V3_POLICY_HZ: f64 = 50.0;

/// Policy control period in seconds (`1 / 50 s`).
pub const V3_POLICY_DT: f64 = 0.020;

/// Physics substeps per 50 Hz policy step (`2 * 0.010 s = 0.020 s`).
pub const V3_SUBSTEPS: usize = 2;

/// Indicates actuator derivative damping `kd` is integrated implicitly.
pub const V3_IMPLICIT_KD: bool = true;

/// Total driven degrees of freedom in Goose V0.3R3 280.
pub const V3_NUM_JOINTS: usize = 18;

/// Index of `beak_input_rotor` in `V3_JOINT_ORDER`.
pub const V3_BEAK_AXIS: usize = 5;

/// Active lower bound for commanded beak rotation (rad).
pub const V3_BEAK_MIN_RAD: f32 = -0.65;

/// Active upper bound for commanded beak rotation (rad).
pub const V3_BEAK_MAX_RAD: f32 = 0.0;

/// Number of stacked proprioception history frames (oldest-first).
pub const V3_HISTORY_LEN: usize = 4;

/// Single proprioception frame dimension:
/// `proj_grav(3) + ang_vel(3) + qpos_rel(18) + qvel(18) + prev_act(18) + gait_clock(2) + foot_contact(2)`.
pub const V3_PROPRIO_FRAME_DIM: usize = 64;

/// Total proprioception slice width (`4 * 64 = 256`).
pub const V3_PROPRIO_DIM: usize = V3_HISTORY_LEN * V3_PROPRIO_FRAME_DIM;

/// High-level V3 command vector width (`[256..270]`).
pub const V3_COMMAND_DIM: usize = 14;

/// Index of `beak` target inside `v3_command`.
pub const V3_BEAK_CMD_INDEX: usize = 9;

/// Width of the `extero_valid` scalar flag (`[270..271]`).
pub const V3_EXTERO_VALID_DIM: usize = 1;

/// Number of forward/aft grid samples along ego X (`[-0.40, +1.20]` m @ `0.10` m).
pub const V3_HEIGHT_SCAN_NX: usize = 17;

/// Number of left/right grid samples along ego Y (`[-0.50, +0.50]` m @ `0.10` m).
pub const V3_HEIGHT_SCAN_NY: usize = 11;

/// Minimum local X offset (m) for the height-scan grid.
pub const V3_HEIGHT_SCAN_X_MIN: f32 = -0.40;

/// Maximum local X offset (m) for the height-scan grid.
pub const V3_HEIGHT_SCAN_X_MAX: f32 = 1.20;

/// Minimum local Y offset (m) for the height-scan grid.
pub const V3_HEIGHT_SCAN_Y_MIN: f32 = -0.50;

/// Maximum local Y offset (m) for the height-scan grid.
pub const V3_HEIGHT_SCAN_Y_MAX: f32 = 0.50;

/// Uniform spacing (m) between adjacent height-scan grid beams.
pub const V3_HEIGHT_SCAN_STEP_M: f32 = 0.10;

/// Total height-scan beam count (`17 * 11 = 187`, row-major `(NX, NY)`).
pub const V3_HEIGHT_SCAN_DIM: usize = V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY;

/// Minimum clamped relative floor height (m), also returned on ray misses / gaps.
pub const V3_HEIGHT_SCAN_MIN_M: f32 = -1.0;

/// Maximum clamped relative floor height (m).
pub const V3_HEIGHT_SCAN_MAX_M: f32 = 0.6;

/// Complete Goose V3 observation vector dimension (`256 + 14 + 1 + 187 = 458`).
pub const V3_OBS_DIM: usize =
    V3_PROPRIO_DIM + V3_COMMAND_DIM + V3_EXTERO_VALID_DIM + V3_HEIGHT_SCAN_DIM;

/// Start index of the newest frame's `prev_act` slice inside the 458-D observation (`234..252`).
pub const V3_PREV_ACTION_START: usize = (V3_HISTORY_LEN - 1) * V3_PROPRIO_FRAME_DIM + 42;

/// Start index of `v3_command` inside the 458-D observation (`256..270`).
pub const V3_COMMAND_START: usize = V3_PROPRIO_DIM;

/// Index of `extero_valid` inside the 458-D observation (`270`).
pub const V3_EXTERO_VALID_INDEX: usize = V3_PROPRIO_DIM + V3_COMMAND_DIM;

/// Start index of `height_scan` inside the 458-D observation (`271..458`).
pub const V3_HEIGHT_SCAN_START: usize = V3_EXTERO_VALID_INDEX + V3_EXTERO_VALID_DIM;

/// Non-cyclic gait clock `[sin(phase), cos(phase)]` emitted during standing / standup modes.
pub const V3_NON_CYCLIC_CLOCK: [f32; 2] = [0.0, 1.0];

/// Vertical/normal foot contact load threshold in Newtons used to set `foot_contact` flags.
pub const V3_FOOT_CONTACT_FORCE_THRESHOLD_N: f32 = 5.0;

/// Default root elevation offset (m) above the local floor plane at nominal standing spawn.
pub const V3_STAND_ROOT_ABOVE_FLOOR_M: f32 = 0.016;

/// Nominal torso CoM height target (m) above the local support surface.
pub const V3_NOMINAL_TARGET_COM_HEIGHT_M: f32 = 0.326;

/// MuJoCo geomgroup id assigned to walkable floor, ramp, stair, and cobble colliders.
pub const V3_TERRAIN_FLOOR_GROUP: u32 = 1;

/// MuJoCo geomgroup id assigned to overhead overhang beams excluded from floor scans.
pub const V3_TERRAIN_OVERHANG_GROUP: u32 = 4;

/// Default knee bend magnitude (rad) for `v3_stand_pose`.
pub const V3_DEFAULT_KNEE_BEND: f32 = 0.30;

/// Default first-order EMA slew rate applied by `V3UnifiedTargets` per 50 Hz step.
pub const V3_DEFAULT_ACTION_GAIN: f32 = 0.45;

/// Canonical 18-joint action and state ordering frozen in Goose V0.3R3 280.
pub const V3_JOINT_ORDER: [&str; V3_NUM_JOINTS] = [
    "neck_yaw",
    "neck_pitch",
    "neck_mid_pitch",
    "head_pitch",
    "head_roll",
    "beak_input_rotor",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
];

/// Canonical high-level operating mode names matching `mode_onehot` order.
pub const V3_MODES: [&str; 3] = ["stand", "locomotion", "standup"];

/// Canonical element names of the 14-D `v3_command` vector.
pub const V3_COMMAND_NAMES: [&str; V3_COMMAND_DIM] = [
    "vx",
    "vy",
    "vyaw",
    "target_com_height",
    "neck_yaw",
    "neck_pitch",
    "neck_mid_pitch",
    "head_pitch",
    "head_roll",
    "beak",
    "reserved_jump",
    "mode_stand",
    "mode_locomotion",
    "mode_standup",
];

/// Unified V3 target scale around `v3_stand_pose(V3_DEFAULT_KNEE_BEND)`.
pub const V3_UNIFIED_SCALE: [f32; V3_NUM_JOINTS] = [
    0.45, 0.95, 0.42, 1.50, 0.35, 0.65, 0.42, 0.42, 2.20, 1.85, 0.85, 0.40, 0.42, 0.42, 2.20, 1.85,
    0.85, 0.40,
];

/// Operating mode represented as the 3-element one-hot tail of `v3_command`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum GooseMode {
    /// Quiet upright standing with optional head/beak command tracking.
    #[default]
    Stand,
    /// Dynamic locomotion across rough, sloped, stair, or gap terrain.
    Locomotion,
    /// Autonomous recovery from prone/supine poses back to standing.
    Standup,
}

impl GooseMode {
    /// Returns the zero-based one-hot index (`0 = stand`, `1 = locomotion`, `2 = standup`).
    #[must_use]
    pub const fn onehot_index(self) -> usize {
        match self {
            Self::Stand => 0,
            Self::Locomotion => 1,
            Self::Standup => 2,
        }
    }

    /// Canonical lowercase ABI mode string matching [`V3_MODES`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        V3_MODES[self.onehot_index()]
    }
}

/// High-level 14-D task command appended at `obs[256..270]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GooseCommand {
    /// Forward body velocity command (m/s).
    pub vx: f32,
    /// Lateral body velocity command (m/s).
    pub vy: f32,
    /// Yaw angular velocity command (rad/s).
    pub vyaw: f32,
    /// Desired center-of-mass height above local support ground (m).
    pub target_com_height: f32,
    /// Target angles for `(neck_yaw, neck_pitch, neck_mid_pitch, head_pitch, head_roll, beak)` (rad).
    pub upper_6dof: [f32; 6],
    /// Reserved scalar jump trigger (kept at `0.0`).
    pub reserved_jump: f32,
    /// Operating mode one-hot selector.
    pub mode: GooseMode,
}

impl Default for GooseCommand {
    fn default() -> Self {
        Self {
            vx: 0.0,
            vy: 0.0,
            vyaw: 0.0,
            target_com_height: V3_NOMINAL_TARGET_COM_HEIGHT_M,
            upper_6dof: [0.0; 6],
            reserved_jump: 0.0,
            mode: GooseMode::Stand,
        }
    }
}

impl GooseCommand {
    /// Serializes the command into the exact 14-float V3 ABI vector.
    #[must_use]
    pub fn to_array(&self) -> [f32; V3_COMMAND_DIM] {
        let mut out = [0.0_f32; V3_COMMAND_DIM];
        out[0] = self.vx;
        out[1] = self.vy;
        out[2] = self.vyaw;
        out[3] = self.target_com_height;
        out[4..10].copy_from_slice(&self.upper_6dof);
        out[10] = self.reserved_jump;
        out[11 + self.mode.onehot_index()] = 1.0;
        out
    }
}

/// Static hardware limits and 100 Hz implicit-PD parameters for one Goose joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GooseJointContract {
    /// Official joint name matching `V3_JOINT_ORDER`.
    pub name: &'static str,
    /// Hardware mechanical hard stops `[lo, hi]` in radians.
    pub hard_range: [f32; 2],
    /// Policy command bounds `[lo, hi]` in radians (equals hard stops except ankle roll `+-24 deg`).
    pub command_range: [f32; 2],
    /// Neutral `stand_neutral` coordinate in radians (`0.0` across all 18 joints).
    pub neutral: f32,
    /// Proportional stiffness `kp` (N*m/rad).
    pub kp_nm_rad: f32,
    /// Implicit velocity damping `kd` (N*m*s/rad).
    pub kd_nm_s_rad: f32,
    /// Passive joint viscous damping (`damping` in XML, N*m*s/rad).
    pub base_damping_nm_s_rad: f32,
    /// Effective implicit MuJoCo `dof_damping = base_damping + kd` (N*m*s/rad).
    pub effective_implicit_damping_nm_s_rad: f32,
    /// Reflected rotor inertia (`armature`, kg*m^2).
    pub armature_kg_m2: f32,
    /// Dry joint coulomb friction loss (N*m).
    pub frictionloss_nm: f32,
    /// Peak actuator torque saturation limit (N*m).
    pub torque_peak_limit_nm: f32,
}

const ANKLE_ROLL_HARD_RAD: f32 = 0.436_332_32;
const ANKLE_ROLL_CMD_RAD: f32 = 0.418_879_03;

/// Frozen Goose V0.3R3 280 18-joint table matching `contract.json` and `V3_ABI_SPEC.md`.
pub const V3_DEFAULT_JOINTS: [GooseJointContract; V3_NUM_JOINTS] = [
    GooseJointContract {
        name: "neck_yaw",
        hard_range: [-0.50, 0.50],
        command_range: [-0.50, 0.50],
        neutral: 0.0,
        kp_nm_rad: 25.0,
        kd_nm_s_rad: 0.40,
        base_damping_nm_s_rad: 0.010,
        effective_implicit_damping_nm_s_rad: 0.410,
        armature_kg_m2: 0.001,
        frictionloss_nm: 0.05,
        torque_peak_limit_nm: 5.5,
    },
    GooseJointContract {
        name: "neck_pitch",
        hard_range: [-0.46, 1.00],
        command_range: [-0.46, 1.00],
        neutral: 0.0,
        kp_nm_rad: 80.0,
        kd_nm_s_rad: 1.20,
        base_damping_nm_s_rad: 0.015,
        effective_implicit_damping_nm_s_rad: 1.215,
        armature_kg_m2: 0.002,
        frictionloss_nm: 0.08,
        torque_peak_limit_nm: 14.0,
    },
    GooseJointContract {
        name: "neck_mid_pitch",
        hard_range: [-0.45, 0.20],
        command_range: [-0.45, 0.20],
        neutral: 0.0,
        kp_nm_rad: 80.0,
        kd_nm_s_rad: 1.20,
        base_damping_nm_s_rad: 0.015,
        effective_implicit_damping_nm_s_rad: 1.215,
        armature_kg_m2: 0.002,
        frictionloss_nm: 0.08,
        torque_peak_limit_nm: 8.0,
    },
    GooseJointContract {
        name: "head_pitch",
        hard_range: [-1.60, 0.50],
        command_range: [-1.60, 0.50],
        neutral: 0.0,
        kp_nm_rad: 20.0,
        kd_nm_s_rad: 0.25,
        base_damping_nm_s_rad: 0.010,
        effective_implicit_damping_nm_s_rad: 0.260,
        armature_kg_m2: 0.0004,
        frictionloss_nm: 0.03,
        torque_peak_limit_nm: 2.5,
    },
    GooseJointContract {
        name: "head_roll",
        hard_range: [-0.60, 0.40],
        command_range: [-0.60, 0.40],
        neutral: 0.0,
        kp_nm_rad: 2.0,
        kd_nm_s_rad: 0.025,
        base_damping_nm_s_rad: 0.010,
        effective_implicit_damping_nm_s_rad: 0.035,
        armature_kg_m2: 0.00002,
        frictionloss_nm: 0.006,
        torque_peak_limit_nm: 0.18,
    },
    GooseJointContract {
        name: "beak_input_rotor",
        hard_range: [-1.498_258_7, 0.0],
        command_range: [-1.498_258_7, 0.0],
        neutral: 0.0,
        kp_nm_rad: 20.0,
        kd_nm_s_rad: 0.25,
        base_damping_nm_s_rad: 0.001,
        effective_implicit_damping_nm_s_rad: 0.251,
        armature_kg_m2: 0.0004,
        frictionloss_nm: 0.03,
        torque_peak_limit_nm: 4.9,
    },
    GooseJointContract {
        name: "right_hip_yaw",
        hard_range: [-0.55, 0.25],
        command_range: [-0.55, 0.25],
        neutral: 0.0,
        kp_nm_rad: 25.0,
        kd_nm_s_rad: 0.04,
        base_damping_nm_s_rad: 0.010,
        effective_implicit_damping_nm_s_rad: 0.050,
        armature_kg_m2: 0.0,
        frictionloss_nm: 0.05,
        torque_peak_limit_nm: 14.0,
    },
    GooseJointContract {
        name: "right_hip_roll",
        hard_range: [-0.19, 0.44],
        command_range: [-0.19, 0.44],
        neutral: 0.0,
        kp_nm_rad: 120.0,
        kd_nm_s_rad: 0.20,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.220,
        armature_kg_m2: 0.0,
        frictionloss_nm: 0.15,
        torque_peak_limit_nm: 27.0,
    },
    GooseJointContract {
        name: "right_hip_pitch",
        hard_range: [-2.85, 1.20],
        command_range: [-2.85, 1.20],
        neutral: 0.0,
        kp_nm_rad: 120.0,
        kd_nm_s_rad: 0.20,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.220,
        armature_kg_m2: 0.03,
        frictionloss_nm: 0.15,
        torque_peak_limit_nm: 27.0,
    },
    GooseJointContract {
        name: "right_knee_pitch",
        hard_range: [0.00, 1.99],
        command_range: [0.00, 1.99],
        neutral: 0.0,
        kp_nm_rad: 120.0,
        kd_nm_s_rad: 0.20,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.220,
        armature_kg_m2: 0.03,
        frictionloss_nm: 0.15,
        torque_peak_limit_nm: 27.0,
    },
    GooseJointContract {
        name: "right_ankle_pitch",
        hard_range: [-0.91, 0.61],
        command_range: [-0.91, 0.61],
        neutral: 0.0,
        kp_nm_rad: 100.0,
        kd_nm_s_rad: 0.15,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.170,
        armature_kg_m2: 0.023_574_24,
        frictionloss_nm: 0.80,
        torque_peak_limit_nm: 24.0,
    },
    GooseJointContract {
        name: "right_ankle_roll",
        hard_range: [-ANKLE_ROLL_HARD_RAD, ANKLE_ROLL_HARD_RAD],
        command_range: [-ANKLE_ROLL_CMD_RAD, ANKLE_ROLL_CMD_RAD],
        neutral: 0.0,
        kp_nm_rad: 60.0,
        kd_nm_s_rad: 0.10,
        base_damping_nm_s_rad: 0.015,
        effective_implicit_damping_nm_s_rad: 0.115,
        armature_kg_m2: 0.001_573_3,
        frictionloss_nm: 0.10,
        torque_peak_limit_nm: 7.0,
    },
    GooseJointContract {
        name: "left_hip_yaw",
        hard_range: [-0.25, 0.55],
        command_range: [-0.25, 0.55],
        neutral: 0.0,
        kp_nm_rad: 25.0,
        kd_nm_s_rad: 0.04,
        base_damping_nm_s_rad: 0.010,
        effective_implicit_damping_nm_s_rad: 0.050,
        armature_kg_m2: 0.0,
        frictionloss_nm: 0.05,
        torque_peak_limit_nm: 14.0,
    },
    GooseJointContract {
        name: "left_hip_roll",
        hard_range: [-0.44, 0.19],
        command_range: [-0.44, 0.19],
        neutral: 0.0,
        kp_nm_rad: 120.0,
        kd_nm_s_rad: 0.20,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.220,
        armature_kg_m2: 0.0,
        frictionloss_nm: 0.15,
        torque_peak_limit_nm: 27.0,
    },
    GooseJointContract {
        name: "left_hip_pitch",
        hard_range: [-1.20, 2.85],
        command_range: [-1.20, 2.85],
        neutral: 0.0,
        kp_nm_rad: 120.0,
        kd_nm_s_rad: 0.20,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.220,
        armature_kg_m2: 0.03,
        frictionloss_nm: 0.15,
        torque_peak_limit_nm: 27.0,
    },
    GooseJointContract {
        name: "left_knee_pitch",
        hard_range: [-1.99, 0.00],
        command_range: [-1.99, 0.00],
        neutral: 0.0,
        kp_nm_rad: 120.0,
        kd_nm_s_rad: 0.20,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.220,
        armature_kg_m2: 0.03,
        frictionloss_nm: 0.15,
        torque_peak_limit_nm: 27.0,
    },
    GooseJointContract {
        name: "left_ankle_pitch",
        hard_range: [-0.61, 0.91],
        command_range: [-0.61, 0.91],
        neutral: 0.0,
        kp_nm_rad: 100.0,
        kd_nm_s_rad: 0.15,
        base_damping_nm_s_rad: 0.020,
        effective_implicit_damping_nm_s_rad: 0.170,
        armature_kg_m2: 0.023_574_24,
        frictionloss_nm: 0.80,
        torque_peak_limit_nm: 24.0,
    },
    GooseJointContract {
        name: "left_ankle_roll",
        hard_range: [-ANKLE_ROLL_HARD_RAD, ANKLE_ROLL_HARD_RAD],
        command_range: [-ANKLE_ROLL_CMD_RAD, ANKLE_ROLL_CMD_RAD],
        neutral: 0.0,
        kp_nm_rad: 60.0,
        kd_nm_s_rad: 0.10,
        base_damping_nm_s_rad: 0.015,
        effective_implicit_damping_nm_s_rad: 0.115,
        armature_kg_m2: 0.001_573_3,
        frictionloss_nm: 0.10,
        torque_peak_limit_nm: 7.0,
    },
];

/// Computes the symmetric V3 standing pose with static knee flexion `knee_bend` (nominal `0.30` rad).
pub fn v3_stand_pose(knee_bend: f32) -> Result<[f32; V3_NUM_JOINTS], RobotError> {
    if !knee_bend.is_finite() || knee_bend < 0.0 {
        return Err(RobotError::Contract(
            "expected finite nonnegative knee_bend for v3_stand_pose".into(),
        ));
    }
    let mut pose = [0.0_f32; V3_NUM_JOINTS];
    for (i, j) in V3_DEFAULT_JOINTS.iter().enumerate() {
        pose[i] = j.neutral;
    }
    pose[8] += -0.5 * knee_bend;
    pose[9] += knee_bend;
    pose[10] += -0.5 * knee_bend;
    pose[14] -= -0.5 * knee_bend;
    pose[15] -= knee_bend;
    pose[16] -= -0.5 * knee_bend;
    for (i, j) in V3_DEFAULT_JOINTS.iter().enumerate() {
        if pose[i] < j.command_range[0] || pose[i] > j.command_range[1] {
            return Err(RobotError::Contract(format!(
                "v3_stand_pose({knee_bend}) exceeds command range on joint {}",
                j.name
            )));
        }
    }
    Ok(pose)
}

/// Returns the 187 local ego-yaw `(x, y)` beam offsets in row-major `(NX = 17, NY = 11)` order.
#[must_use]
pub fn v3_height_scan_points_local() -> [[f32; 2]; V3_HEIGHT_SCAN_DIM] {
    let mut pts = [[0.0_f32; 2]; V3_HEIGHT_SCAN_DIM];
    for ix in 0..V3_HEIGHT_SCAN_NX {
        let lx = V3_HEIGHT_SCAN_X_MIN + (ix as f32) * V3_HEIGHT_SCAN_STEP_M;
        for iy in 0..V3_HEIGHT_SCAN_NY {
            let ly = V3_HEIGHT_SCAN_Y_MIN + (iy as f32) * V3_HEIGHT_SCAN_STEP_M;
            pts[ix * V3_HEIGHT_SCAN_NY + iy] = [lx, ly];
        }
    }
    pts
}

/// Transforms the `17 x 11` local height-scan offsets into MuJoCo world `(x, y)` coordinates using ego yaw.
#[must_use]
pub fn v3_height_scan_points_world(
    root_xy_source: [f32; 2],
    yaw_rad: f32,
) -> [[f32; 2]; V3_HEIGHT_SCAN_DIM] {
    let local = v3_height_scan_points_local();
    let (sy, cy) = yaw_rad.sin_cos();
    let mut world = [[0.0_f32; 2]; V3_HEIGHT_SCAN_DIM];
    for (i, [lx, ly]) in local.into_iter().enumerate() {
        world[i] = [
            root_xy_source[0] + cy * lx - sy * ly,
            root_xy_source[1] + sy * lx + cy * ly,
        ];
    }
    world
}

/// Extracts yaw heading (rad) around source `+Z` from a MuJoCo `wxyz` quaternion.
#[must_use]
pub fn yaw_from_source_quat_wxyz([w, x, y, z]: [f32; 4]) -> f32 {
    (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z))
}

/// Rotates unit world gravity `[0, 0, -1]` (MuJoCo Z-up) into the torso frame for a `wxyz` orientation.
#[must_use]
pub fn proj_gravity_from_source_quat_wxyz([w, x, y, z]: [f32; 4]) -> [f32; 3] {
    // Transpose of R(wxyz) acting on [0, 0, -1] is -1 * third row of R(wxyz)^T = -1 * third row of R?
    // Wait: local v_body = R^T * v_world; column 2 of R^T is row 2 of R negated, i.e. -(R^T[:, 2]) = -R[2, :]!
    // Check: R = [[..., ..., 2(xz+wy)], [..., ..., 2(yz-wx)], [2(xz-wy), 2(yz+wx), 1-2(x^2+y^2)]]
    // R^T * [0, 0, -1] = -[2(xz - wy), 2(yz + wx), 1 - 2(x^2 + y^2)].
    let gx = -2.0 * (x * z - w * y);
    let gy = -2.0 * (y * z + w * x);
    let gz = -(1.0 - 2.0 * (x * x + y * y));
    [gx, gy, gz]
}

/// Packs one 64-D V3 proprioception frame:
/// `proj_grav(3) + ang_vel(3) + qpos_rel(18) + qvel(18) + prev_act(18) + gait_clock(2) + foot_contact(2)`.
#[must_use]
pub fn build_v3_proprio_frame(
    proj_grav: [f32; 3],
    ang_vel_body: [f32; 3],
    qpos: &[f32; V3_NUM_JOINTS],
    neutral: &[f32; V3_NUM_JOINTS],
    qvel: &[f32; V3_NUM_JOINTS],
    previous_action: &[f32; V3_NUM_JOINTS],
    gait_clock: [f32; 2],
    foot_contact: [f32; 2],
) -> [f32; V3_PROPRIO_FRAME_DIM] {
    let mut frame = [0.0_f32; V3_PROPRIO_FRAME_DIM];
    frame[0..3].copy_from_slice(&proj_grav);
    frame[3..6].copy_from_slice(&ang_vel_body);
    for i in 0..V3_NUM_JOINTS {
        frame[6 + i] = qpos[i] - neutral[i];
        frame[24 + i] = qvel[i];
        frame[42 + i] = previous_action[i];
    }
    frame[60..62].copy_from_slice(&gait_clock);
    frame[62..64].copy_from_slice(&foot_contact);
    frame
}

/// Assembles the full 458-D V3 observation from 4 oldest-first proprio frames, 14-D command,
/// `extero_valid` scalar, and 187-D height scan (strictly zeroed when `extero_valid <= 0.5`).
#[must_use]
pub fn assemble_v3_observation(
    history_oldest_first: &[[f32; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN],
    command: &[f32; V3_COMMAND_DIM],
    extero_valid: f32,
    height_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
) -> [f32; V3_OBS_DIM] {
    let mut obs = [0.0_f32; V3_OBS_DIM];
    for (frame_idx, frame) in history_oldest_first.iter().enumerate() {
        let start = frame_idx * V3_PROPRIO_FRAME_DIM;
        obs[start..start + V3_PROPRIO_FRAME_DIM].copy_from_slice(frame);
    }
    obs[V3_COMMAND_START..V3_COMMAND_START + V3_COMMAND_DIM].copy_from_slice(command);
    let valid = if extero_valid > 0.5 { 1.0 } else { 0.0 };
    obs[V3_EXTERO_VALID_INDEX] = valid;
    if valid > 0.5 {
        if let Some(scan) = height_scan {
            for (dst, &src) in obs[V3_HEIGHT_SCAN_START..].iter_mut().zip(scan.iter()) {
                *dst = src.clamp(V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M);
            }
        }
    }
    obs
}

/// Asymmetric piecewise-affine map between normalized `[-1, 1]` actions and radians around neutral.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionMap {
    /// Neutral zero-reference angle per joint (rad).
    pub neutral: [f32; V3_NUM_JOINTS],
    /// Distance `neutral - lower` per joint (rad).
    pub negative_span: [f32; V3_NUM_JOINTS],
    /// Distance `upper - neutral` per joint (rad).
    pub positive_span: [f32; V3_NUM_JOINTS],
}

impl ActionMap {
    /// Constructs a validated asymmetric piecewise-affine action map.
    pub fn new(
        lower: [f32; V3_NUM_JOINTS],
        neutral: [f32; V3_NUM_JOINTS],
        upper: [f32; V3_NUM_JOINTS],
    ) -> Result<Self, RobotError> {
        let mut negative_span = [0.0_f32; V3_NUM_JOINTS];
        let mut positive_span = [0.0_f32; V3_NUM_JOINTS];
        for i in 0..V3_NUM_JOINTS {
            let (lo, n, hi) = (lower[i], neutral[i], upper[i]);
            if !lo.is_finite() || !n.is_finite() || !hi.is_finite() {
                return Err(RobotError::NonFinite("action map bounds"));
            }
            if !(lo < hi && lo <= n && n <= hi) {
                return Err(RobotError::Contract(format!(
                    "invalid action interval [{lo}, {n}, {hi}] at axis {i}"
                )));
            }
            negative_span[i] = n - lo;
            positive_span[i] = hi - n;
        }
        Ok(Self {
            neutral,
            negative_span,
            positive_span,
        })
    }

    /// Maps normalized `[-1, 1]` coordinates into absolute target angles (rad).
    #[must_use]
    pub fn decode(&self, actions: &[f32; V3_NUM_JOINTS]) -> [f32; V3_NUM_JOINTS] {
        let mut out = [0.0_f32; V3_NUM_JOINTS];
        for i in 0..V3_NUM_JOINTS {
            let a = actions[i].clamp(-1.0, 1.0);
            let span = if a < 0.0 {
                self.negative_span[i]
            } else {
                self.positive_span[i]
            };
            out[i] = self.neutral[i] + span * a;
        }
        out
    }

    /// Encodes absolute joint angles (rad) back into normalized `[-1, 1]` coordinates.
    #[must_use]
    pub fn encode(&self, targets: &[f32; V3_NUM_JOINTS]) -> [f32; V3_NUM_JOINTS] {
        let mut out = [0.0_f32; V3_NUM_JOINTS];
        for i in 0..V3_NUM_JOINTS {
            let offset = targets[i] - self.neutral[i];
            let span = if offset < 0.0 {
                self.negative_span[i]
            } else {
                self.positive_span[i]
            }
            .max(1.0e-8);
            out[i] = (offset / span).clamp(-1.0, 1.0);
        }
        out
    }
}

/// Hardware-safe V3 target decoder mapping `[-1, 1]` 18-D actor outputs + 458-D obs into radians.
#[derive(Debug, Clone, PartialEq)]
pub struct V3UnifiedTargets {
    /// First-order action smoothing coefficient (`(0, 1]`).
    pub action_gain: f32,
    /// Standing reference center angle per joint (rad).
    pub center: [f32; V3_NUM_JOINTS],
    /// Command lower clamp per joint (rad).
    pub lower: [f32; V3_NUM_JOINTS],
    /// Command upper clamp per joint (rad).
    pub upper: [f32; V3_NUM_JOINTS],
    /// Hardware mechanical lower clamp per joint (rad).
    pub hard_lo: [f32; V3_NUM_JOINTS],
    /// Hardware mechanical upper clamp per joint (rad).
    pub hard_hi: [f32; V3_NUM_JOINTS],
    /// Symmetrical displacement scale per joint (rad).
    pub scale: [f32; V3_NUM_JOINTS],
    /// Minimum active beak command angle (rad).
    pub beak_min: f32,
    /// Maximum active beak command angle (rad).
    pub beak_max: f32,
    /// Underlying normalized `prev_act` codec.
    pub position: ActionMap,
}

impl V3UnifiedTargets {
    /// Constructs the default V3 target mapper matching `experiments/goose_v03_ppo/v3/abi.py`.
    pub fn default_v3() -> Result<Self, RobotError> {
        let mut hard_lo = [0.0_f32; V3_NUM_JOINTS];
        let mut hard_hi = [0.0_f32; V3_NUM_JOINTS];
        let mut lower = [0.0_f32; V3_NUM_JOINTS];
        let mut upper = [0.0_f32; V3_NUM_JOINTS];
        let mut neutral = [0.0_f32; V3_NUM_JOINTS];
        for (i, j) in V3_DEFAULT_JOINTS.iter().enumerate() {
            hard_lo[i] = j.hard_range[0];
            hard_hi[i] = j.hard_range[1];
            lower[i] = j.command_range[0].max(j.hard_range[0]);
            upper[i] = j.command_range[1].min(j.hard_range[1]);
            neutral[i] = j.neutral.clamp(lower[i], upper[i]);
        }
        let mut center = v3_stand_pose(V3_DEFAULT_KNEE_BEND)?;
        for i in 0..V3_NUM_JOINTS {
            center[i] = center[i].clamp(lower[i], upper[i]);
        }
        let beak_min = lower[V3_BEAK_AXIS].max(V3_BEAK_MIN_RAD);
        let beak_max = upper[V3_BEAK_AXIS].min(V3_BEAK_MAX_RAD);
        if !(beak_min < 0.0 && beak_min <= beak_max && beak_max <= 0.0) {
            return Err(RobotError::Contract(format!(
                "invalid beak active range [{beak_min}, {beak_max}]"
            )));
        }
        Ok(Self {
            action_gain: V3_DEFAULT_ACTION_GAIN,
            center,
            lower,
            upper,
            hard_lo,
            hard_hi,
            scale: V3_UNIFIED_SCALE,
            beak_min,
            beak_max,
            position: ActionMap::new(lower, neutral, upper)?,
        })
    }

    /// Encodes absolute radians into `[-1, 1]` previous-action space, clamped within hard stops.
    #[must_use]
    pub fn encode(&self, targets: &[f32; V3_NUM_JOINTS]) -> [f32; V3_NUM_JOINTS] {
        let mut clamped = [0.0_f32; V3_NUM_JOINTS];
        for i in 0..V3_NUM_JOINTS {
            clamped[i] = targets[i].clamp(self.hard_lo[i], self.hard_hi[i]);
        }
        self.position.encode(&clamped)
    }

    /// Maps raw `[-1, 1]` policy outputs and a 458-D observation into hardware-safe target radians.
    #[must_use]
    pub fn decode(
        &self,
        raw: &[f32; V3_NUM_JOINTS],
        obs: &[f32; V3_OBS_DIM],
    ) -> [f32; V3_NUM_JOINTS] {
        let mut prev_norm = [0.0_f32; V3_NUM_JOINTS];
        prev_norm.copy_from_slice(&obs[V3_PREV_ACTION_START..V3_PREV_ACTION_START + V3_NUM_JOINTS]);
        let previous = self.position.decode(&prev_norm);
        let mut targets = [0.0_f32; V3_NUM_JOINTS];
        for i in 0..V3_NUM_JOINTS {
            let a = raw[i].clamp(-1.0, 1.0);
            let desired = (self.center[i] + self.scale[i] * a).clamp(self.lower[i], self.upper[i]);
            targets[i] = previous[i] + self.action_gain * (desired - previous[i]);
        }

        let beak_cmd = obs[V3_COMMAND_START + V3_BEAK_CMD_INDEX];
        if beak_cmd == 0.0 {
            targets[V3_BEAK_AXIS] = 0.0;
        } else {
            let a_beak = raw[V3_BEAK_AXIS].clamp(-1.0, 1.0);
            let wished = (self.scale[V3_BEAK_AXIS] * a_beak).clamp(self.beak_min, self.beak_max);
            targets[V3_BEAK_AXIS] = (previous[V3_BEAK_AXIS]
                + self.action_gain * (wished - previous[V3_BEAK_AXIS]))
                .clamp(self.beak_min, self.beak_max);
        }

        for i in 0..V3_NUM_JOINTS {
            targets[i] = targets[i]
                .clamp(self.lower[i], self.upper[i])
                .clamp(self.hard_lo[i], self.hard_hi[i]);
        }
        targets
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3_obs_dim_and_grid_dimensions_match_spec() {
        assert_eq!(V3_HISTORY_LEN, 4);
        assert_eq!(V3_PROPRIO_FRAME_DIM, 64);
        assert_eq!(V3_PROPRIO_DIM, 256);
        assert_eq!(V3_COMMAND_DIM, 14);
        assert_eq!(V3_HEIGHT_SCAN_NX, 17);
        assert_eq!(V3_HEIGHT_SCAN_NY, 11);
        assert_eq!(V3_HEIGHT_SCAN_DIM, 187);
        assert_eq!(V3_OBS_DIM, 458);
        assert_eq!(V3_PREV_ACTION_START, 234);
        assert_eq!(V3_COMMAND_START, 256);
        assert_eq!(V3_EXTERO_VALID_INDEX, 270);
        assert_eq!(V3_HEIGHT_SCAN_START, 271);

        let local = v3_height_scan_points_local();
        assert!((local[0][0] - (-0.40)).abs() < 1e-6);
        assert!((local[0][1] - (-0.50)).abs() < 1e-6);
        assert!((local[1][0] - (-0.40)).abs() < 1e-6);
        assert!((local[1][1] - (-0.40)).abs() < 1e-6);
        assert!((local[V3_HEIGHT_SCAN_DIM - 1][0] - 1.20).abs() < 1e-5);
        assert!((local[V3_HEIGHT_SCAN_DIM - 1][1] - 0.50).abs() < 1e-5);
    }

    #[test]
    fn blind_mask_zeroes_height_scan_and_valid_clamps() {
        let hist = [[0.0_f32; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN];
        let cmd = GooseCommand::default().to_array();
        let mut raw_scan = [0.25_f32; V3_HEIGHT_SCAN_DIM];
        raw_scan[0] = -3.0;
        raw_scan[1] = 2.0;

        let blind_obs = assemble_v3_observation(&hist, &cmd, 0.0, Some(&raw_scan));
        assert_eq!(blind_obs[V3_EXTERO_VALID_INDEX], 0.0);
        assert!(blind_obs[V3_HEIGHT_SCAN_START..].iter().all(|&v| v == 0.0));

        let active_obs = assemble_v3_observation(&hist, &cmd, 1.0, Some(&raw_scan));
        assert_eq!(active_obs[V3_EXTERO_VALID_INDEX], 1.0);
        assert_eq!(active_obs[V3_HEIGHT_SCAN_START], V3_HEIGHT_SCAN_MIN_M);
        assert_eq!(active_obs[V3_HEIGHT_SCAN_START + 1], V3_HEIGHT_SCAN_MAX_M);
        assert_eq!(active_obs[V3_HEIGHT_SCAN_START + 2], 0.25);
    }

    #[test]
    fn unified_targets_enforce_hard_limits_and_quiet_beak() {
        let mapper = V3UnifiedTargets::default_v3().expect("default V3 targets must construct");
        let stand = v3_stand_pose(V3_DEFAULT_KNEE_BEND).expect("stand pose");
        assert!((stand[9] - 0.30).abs() < 1e-6);
        assert!((stand[15] + 0.30).abs() < 1e-6);

        let hist = [[0.0_f32; V3_PROPRIO_FRAME_DIM]; V3_HISTORY_LEN];
        let quiet_cmd = GooseCommand::default().to_array();
        let quiet_obs = assemble_v3_observation(&hist, &quiet_cmd, 1.0, None);

        let extreme_raw = [5.0_f32; V3_NUM_JOINTS];
        let out_pos = mapper.decode(&extreme_raw, &quiet_obs);
        assert_eq!(out_pos[V3_BEAK_AXIS], 0.0);
        for (i, &val) in out_pos.iter().enumerate() {
            assert!(val >= mapper.hard_lo[i] && val <= mapper.hard_hi[i]);
            assert!(val >= mapper.lower[i] && val <= mapper.upper[i]);
        }

        let neg_raw = [-5.0_f32; V3_NUM_JOINTS];
        let mut active_cmd_struct = GooseCommand::default();
        active_cmd_struct.upper_6dof[5] = -0.35;
        let active_obs = assemble_v3_observation(&hist, &active_cmd_struct.to_array(), 1.0, None);
        let out_neg = mapper.decode(&neg_raw, &active_obs);
        assert!(out_neg[V3_BEAK_AXIS] < 0.0 && out_neg[V3_BEAK_AXIS] >= V3_BEAK_MIN_RAD);
        for (i, &val) in out_neg.iter().enumerate() {
            assert!(val >= mapper.hard_lo[i] && val <= mapper.hard_hi[i]);
            assert!(val >= mapper.lower[i] && val <= mapper.upper[i]);
        }
    }
}
