//! Headless M1-A Calibration Probe: C++ Jolt 5.6.0 (200 Hz, P1-P5) vs CPU MuJoCo 3.15.0.
//!
//! Writes `Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_200hz_calibration.json`.

use std::f32::consts::PI;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use jolt_physics_minigame::{
    GooseJoltArticulation, GooseJoltConfig, GooseSpawnSpec, JoltBodyDesc, JoltHeightFieldConfig,
    JoltHingeDesc, JoltMassOverride, JoltMotionType, JoltObjectLayer, JoltShape, JoltWorld,
    JoltWorldConfig, NestedCoordinatorConfig, NestedPhysicsCoordinator, PhysicsTopology,
    check_jolt_abi,
};
use robot_minigame::basis::engine_to_source_rotation;
use robot_minigame::goose::{
    GooseBundle, GooseVariant, V3_HEIGHT_SCAN_NY, V3_JOINT_ORDER, V3_NUM_JOINTS, V3_OBS_DIM,
    default_handoff_bundle_root, proj_gravity_from_source_quat_wxyz,
};
use serde::Serialize;

const MICRO_HZ: u32 = 200;
const MICRO_DT: f32 = 1.0 / (MICRO_HZ as f32);

#[derive(Clone, Copy)]
struct MujocoSettleRef {
    torso_z_m: f32,
    roll_rad: f32,
    pitch_rad: f32,
    max_joint_err_rad: f32,
    max_joint_speed_rad_s: f32,
}

#[derive(Clone, Copy)]
struct MujocoStepRef {
    joint: &'static str,
    base_rad: f32,
    step_delta_rad: f32,
    target_rad: f32,
    q_50ms: f32,
    q_100ms: f32,
    q_200ms: f32,
    q_500ms: f32,
    q_1000ms: f32,
    overshoot_ratio: f32,
}

const MJ_SETTLE_LIGHT: MujocoSettleRef = MujocoSettleRef {
    torso_z_m: 0.013_789_433,
    roll_rad: -0.000_147_495,
    pitch_rad: -0.025_147_923,
    max_joint_err_rad: 0.052_526_206,
    max_joint_speed_rad_s: 1.367_801_2,
};

const MJ_SETTLE_HEAVY: MujocoSettleRef = MujocoSettleRef {
    torso_z_m: 0.013_779_826,
    roll_rad: -0.000_167_301,
    pitch_rad: -0.039_507_62,
    max_joint_err_rad: 0.052_711_89,
    max_joint_speed_rad_s: 1.384_317_4,
};

const MJ_STEP_REFS: [MujocoStepRef; V3_NUM_JOINTS] = [
    MujocoStepRef {
        joint: "neck_yaw",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.233_160_7,
        q_100ms: 0.324_519_3,
        q_200ms: 0.223_798_57,
        q_500ms: 0.243_836_12,
        q_1000ms: 0.250_990_36,
        overshoot_ratio: 0.298_077_26,
    },
    MujocoStepRef {
        joint: "neck_pitch",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.247_063_03,
        q_100ms: 0.273_057_94,
        q_200ms: 0.247_444_21,
        q_500ms: 0.245_971_37,
        q_1000ms: 0.250_147_16,
        overshoot_ratio: 0.165_183_07,
    },
    MujocoStepRef {
        joint: "neck_mid_pitch",
        base_rad: 0.0,
        step_delta_rad: -0.20,
        target_rad: -0.20,
        q_50ms: -0.177_003_62,
        q_100ms: -0.218_577_4,
        q_200ms: -0.203_972_44,
        q_500ms: -0.197_534_86,
        q_1000ms: -0.200_002_22,
        overshoot_ratio: 0.131_907_78,
    },
    MujocoStepRef {
        joint: "head_pitch",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.197_941_28,
        q_100ms: 0.321_003_77,
        q_200ms: 0.228_154_65,
        q_500ms: 0.250_432_13,
        q_1000ms: 0.250_059_93,
        overshoot_ratio: 0.284_015_1,
    },
    MujocoStepRef {
        joint: "head_roll",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.151_568_12,
        q_100ms: 0.288_754_1,
        q_200ms: 0.244_022_75,
        q_500ms: 0.248_974_65,
        q_1000ms: 0.249_715_03,
        overshoot_ratio: 0.155_016_4,
    },
    MujocoStepRef {
        joint: "beak_input_rotor",
        base_rad: 0.0,
        step_delta_rad: -0.25,
        target_rad: -0.25,
        q_50ms: -0.251_872_4,
        q_100ms: -0.248_959,
        q_200ms: -0.250_421_05,
        q_500ms: -0.250_010_5,
        q_1000ms: -0.250_003_34,
        overshoot_ratio: 0.059_158_65,
    },
    MujocoStepRef {
        joint: "right_hip_yaw",
        base_rad: 0.0,
        step_delta_rad: -0.20,
        target_rad: -0.20,
        q_50ms: -0.254_237_83,
        q_100ms: -0.203_187_75,
        q_200ms: -0.235_291_8,
        q_500ms: -0.226_834_82,
        q_1000ms: -0.199_466_07,
        overshoot_ratio: 0.408_982_49,
    },
    MujocoStepRef {
        joint: "right_hip_roll",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.379_924_77,
        q_100ms: 0.185_273_95,
        q_200ms: 0.263_379_84,
        q_500ms: 0.274_191_05,
        q_1000ms: 0.234_575_06,
        overshoot_ratio: 0.585_431,
    },
    MujocoStepRef {
        joint: "right_hip_pitch",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.355_178_83,
        q_100ms: 0.281_962_22,
        q_200ms: 0.183_556_06,
        q_500ms: 0.239_253_12,
        q_1000ms: 0.249_967_5,
        overshoot_ratio: 0.493_931_32,
    },
    MujocoStepRef {
        joint: "right_knee_pitch",
        base_rad: 0.30,
        step_delta_rad: 0.25,
        target_rad: 0.55,
        q_50ms: 0.409_178_32,
        q_100ms: 0.195_225,
        q_200ms: 0.180_922_05,
        q_500ms: 0.264_953_8,
        q_1000ms: 0.248_925_02,
        overshoot_ratio: 0.636_713_27,
    },
    MujocoStepRef {
        joint: "right_ankle_pitch",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.446_152_15,
        q_100ms: 0.106_599_42,
        q_200ms: 0.179_643_9,
        q_500ms: 0.247_374_53,
        q_1000ms: 0.249_656_8,
        overshoot_ratio: 0.784_608_54,
    },
    MujocoStepRef {
        joint: "right_ankle_roll",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.216_305_9,
        q_100ms: 0.279_098_48,
        q_200ms: 0.250_514_27,
        q_500ms: 0.249_999_72,
        q_1000ms: 0.249_999_94,
        overshoot_ratio: 0.657_472_1,
    },
    MujocoStepRef {
        joint: "left_hip_yaw",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.320_464_85,
        q_100ms: 0.251_627_15,
        q_200ms: 0.289_045_02,
        q_500ms: 0.278_005_99,
        q_1000ms: 0.254_489_3,
        overshoot_ratio: 0.412_483_96,
    },
    MujocoStepRef {
        joint: "left_hip_roll",
        base_rad: 0.0,
        step_delta_rad: -0.20,
        target_rad: -0.20,
        q_50ms: -0.301_807_35,
        q_100ms: -0.150_882_61,
        q_200ms: -0.210_703_82,
        q_500ms: -0.218_483_68,
        q_1000ms: -0.188_996_66,
        overshoot_ratio: 0.606_737_5,
    },
    MujocoStepRef {
        joint: "left_hip_pitch",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.361_431_13,
        q_100ms: 0.281_988_2,
        q_200ms: 0.169_051_45,
        q_500ms: 0.258_321_87,
        q_1000ms: 0.251_673_28,
        overshoot_ratio: 0.533_237_7,
    },
    MujocoStepRef {
        joint: "left_knee_pitch",
        base_rad: -0.30,
        step_delta_rad: 0.25,
        target_rad: -0.05,
        q_50ms: 0.355_956_26,
        q_100ms: 0.193_664_57,
        q_200ms: 0.190_475_82,
        q_500ms: 0.246_151_29,
        q_1000ms: 0.250_723_45,
        overshoot_ratio: 0.472_657_1,
    },
    MujocoStepRef {
        joint: "left_ankle_pitch",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.444_440_6,
        q_100ms: 0.107_803_19,
        q_200ms: 0.175_394_34,
        q_500ms: 0.250_954_1,
        q_1000ms: 0.250_137_88,
        overshoot_ratio: 0.777_762_35,
    },
    MujocoStepRef {
        joint: "left_ankle_roll",
        base_rad: 0.0,
        step_delta_rad: 0.25,
        target_rad: 0.25,
        q_50ms: 0.216_142_4,
        q_100ms: 0.278_960_44,
        q_200ms: 0.250_809_45,
        q_500ms: 0.249_999_69,
        q_1000ms: 0.249_999_93,
        overshoot_ratio: 0.658_686_04,
    },
];

#[derive(Serialize)]
struct StandingSettleReport {
    variant: &'static str,
    duration_s: f32,
    steps: usize,
    jolt_torso_z_m: f32,
    mujoco_torso_z_m: f32,
    torso_z_diff_m: f32,
    jolt_up_z: f32,
    jolt_roll_rad: f32,
    jolt_pitch_rad: f32,
    mujoco_roll_rad: f32,
    mujoco_pitch_rad: f32,
    jolt_max_joint_err_rad: f32,
    mujoco_max_joint_err_rad: f32,
    jolt_max_joint_speed_rad_s: f32,
    mujoco_max_joint_speed_rad_s: f32,
    sole_contact_points: u32,
    left_sole_contacts: u32,
    right_sole_contacts: u32,
    foot_forces_n: [f32; 2],
    total_foot_force_n: f32,
    expected_weight_n: f32,
    foot_force_rel_err: f32,
    passed: bool,
}

#[derive(Clone, Copy, Serialize)]
struct JointStepReport {
    index: usize,
    joint: &'static str,
    highlighted: bool,
    base_rad: f32,
    step_delta_rad: f32,
    target_rad: f32,
    jolt_q_50ms: f32,
    mujoco_q_50ms: f32,
    jolt_q_100ms: f32,
    mujoco_q_100ms: f32,
    jolt_q_200ms: f32,
    mujoco_q_200ms: f32,
    jolt_q_500ms: f32,
    mujoco_q_500ms: f32,
    jolt_q_1000ms: f32,
    mujoco_q_1000ms: f32,
    jolt_final_abs_err_rad: f32,
    diff_at_1000ms_rad: f32,
    jolt_overshoot_ratio: f32,
    mujoco_overshoot_ratio: f32,
    jolt_max_speed_rad_s: f32,
    passed: bool,
}

#[derive(Serialize)]
struct TerrainContactReport {
    scenario: &'static str,
    torso_z_m: f32,
    up_z: f32,
    sole_contact_points: u32,
    foot_forces_n: [f32; 2],
    head_beak_force_n: f32,
    passed: bool,
}

#[derive(Serialize)]
struct HeightScanBenchmarkReport {
    grid_shape: [usize; 2],
    ray_count: usize,
    iterations: usize,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    p50_under_0_2ms: bool,
    overhang_beam_ignored: bool,
    blind_mask_zeroed: bool,
    floor_sample_rel_z_m: f32,
    step_10cm_sample_rel_z_m: f32,
    passed: bool,
}

#[derive(Serialize)]
struct NonPotHeightFieldSyncReport {
    sample_count: u32,
    block_size: u32,
    block_count: u32,
    ray_mound_y_m: f64,
    ray_pit_y_m: f64,
    ray_flat_y_m: f64,
    sphere_mound_y_m: f64,
    sphere_pit_y_m: f64,
    passed: bool,
}

#[derive(Serialize)]
struct NestedMultiRateTruckReport {
    truck_mass_kg: f32,
    goose_mass_kg: f64,
    macro_hz: u32,
    micro_hz: u32,
    macro_steps: usize,
    truck_travel_m: f64,
    truck_lateral_turn_m: f64,
    goose_offset_m: f64,
    min_clearance_m: f64,
    min_up_z: f32,
    avg_proxy_jy_ns: f64,
    expected_jy_ns: f64,
    impulse_rel_err: f64,
    micro_substep_mean_ms: f64,
    micro_substep_p95_ms: f64,
    micro_substep_max_ms: f64,
    passed: bool,
}

#[derive(Serialize)]
struct M1JoltCalibrationReport {
    phase: &'static str,
    abi_version: u32,
    patch_flags_hex: String,
    obs_dim: usize,
    physics_hz: u32,
    physics_dt_s: f64,
    policy_hz: u32,
    substeps_per_policy: u32,
    jolt_version: &'static str,
    mujoco_reference_version: &'static str,
    standing_settle: Vec<StandingSettleReport>,
    joint_step_responses: Vec<JointStepReport>,
    highlight_beak_and_ankle_roll: Vec<JointStepReport>,
    terrain_contacts: Vec<TerrainContactReport>,
    height_scan_benchmark: HeightScanBenchmarkReport,
    non_pot_384x384_sync: NonPotHeightFieldSyncReport,
    nested_multirate_truck: NestedMultiRateTruckReport,
    all_checks_passed: bool,
}

fn make_micro_world(gravity_y: f32) -> JoltWorld {
    JoltWorld::new(JoltWorldConfig {
        num_worker_threads: 0,
        gravity: [0.0, gravity_y, 0.0],
        num_velocity_steps: 80,
        num_position_steps: 8,
        penetration_slop: 0.001,
        speculative_contact_dist: 0.004,
        allow_sleeping: false,
        ..JoltWorldConfig::default()
    })
    .expect("create micro Jolt world")
}

fn add_flat_floor(world: &mut JoltWorld, top_y: f64, half_xz: f32, friction: f32) {
    let half_y = 0.25_f32;
    let shape = JoltShape::new_box([half_xz, half_y, half_xz], 0.002).expect("floor box");
    world
        .create_body(&JoltBodyDesc {
            shape: Some(shape),
            pos: [0.0, top_y - f64::from(half_y), 0.0],
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::StaticFloor,
            friction,
            ..JoltBodyDesc::default()
        })
        .expect("spawn floor");
}

fn add_floor_box_src(
    world: &mut JoltWorld,
    center_src: [f64; 3],
    half_src: [f32; 3],
    friction: f32,
    layer: JoltObjectLayer,
) {
    // Source Z-up [x, y, z] -> Engine Y-up [x, z, -y]
    let shape = JoltShape::new_box([half_src[0], half_src[2], half_src[1]], 0.002).expect("box");
    world
        .create_body(&JoltBodyDesc {
            shape: Some(shape),
            pos: [center_src[0], center_src[2], -center_src[1]],
            motion_type: JoltMotionType::Static,
            object_layer: layer,
            friction,
            ..JoltBodyDesc::default()
        })
        .expect("spawn box");
}

fn add_ramp_box_src(
    world: &mut JoltWorld,
    surface_anchor_src: [f64; 3],
    slope_deg: f32,
    half_len_x: f32,
    half_width_y: f32,
    friction: f32,
) {
    let half_thick = 0.10_f32;
    let theta = slope_deg.to_radians();
    // Uphill along +X in Y-up: rotate around +Z by +theta so local +X rises in +Y
    // and local +Y normal becomes (-sin(theta), cos(theta), 0).
    let rot_eng = [0.0, 0.0, (0.5 * theta).sin(), (0.5 * theta).cos()];
    let ax = surface_anchor_src[0];
    let ay = surface_anchor_src[2];
    let az = -surface_anchor_src[1];
    let center_eng = [
        ax + f64::from(half_thick * theta.sin()),
        ay - f64::from(half_thick * theta.cos()),
        az,
    ];
    let shape = JoltShape::new_box([half_len_x, half_thick, half_width_y], 0.002).expect("ramp");
    world
        .create_body(&JoltBodyDesc {
            shape: Some(shape),
            pos: center_eng,
            rot: rot_eng,
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::StaticFloor,
            friction,
            ..JoltBodyDesc::default()
        })
        .expect("spawn ramp");
}

fn source_rpy_from_wxyz(q: [f32; 4]) -> [f32; 3] {
    let [w, x, y, z] = q;
    let sinr_cosp = 2.0 * (w * x + y * z);
    let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    let roll = sinr_cosp.atan2(cosr_cosp);
    let sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
    let pitch = sinp.asin();
    let siny_cosp = 2.0 * (w * z + x * y);
    let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    let yaw = siny_cosp.atan2(cosy_cosp);
    [roll, pitch, yaw]
}

fn run_standing_settle(
    bundle: &GooseBundle,
    variant: &'static str,
    mj_ref: MujocoSettleRef,
) -> StandingSettleReport {
    let mut world = make_micro_world(-9.81);
    add_flat_floor(&mut world, -0.001, 6.0, 0.65);
    let cfg = GooseJoltConfig::default();
    let mut art =
        GooseJoltArticulation::from_bundle(&mut world, bundle, [0.0, 0.0, 0.0], &cfg).expect("art");
    art.set_joint_targets(&[0.0; V3_NUM_JOINTS])
        .expect("set neutral");
    world.optimize_broadphase();

    let steps = 400_usize; // 2.0 s @ 200 Hz
    let mut max_speed = 0.0_f32;
    let mut force_sum = 0.0_f64;
    let mut force_samples = 0_usize;
    for s in 0..steps {
        world.step(MICRO_DT, 1).expect("step");
        let st = art.read_raw_state().expect("state");
        for &v in &st.qvel[..V3_NUM_JOINTS] {
            max_speed = max_speed.max(v.abs());
        }
        if s >= steps - 40 {
            force_sum += f64::from(st.left_sole_force_n + st.right_sole_force_n);
            force_samples += 1;
        }
    }

    let st = art.read_raw_state().expect("final state");
    let q_src = engine_to_source_rotation(st.root_rot).expect("rot");
    let proj_g = proj_gravity_from_source_quat_wxyz(q_src);
    let up_z = -proj_g[2];
    let [roll, pitch, _] = source_rpy_from_wxyz(q_src);
    let torso_z = st.root_pos[1] as f32;
    let torso_z_diff = (torso_z - mj_ref.torso_z_m).abs();
    let max_joint_err = st.qpos[..V3_NUM_JOINTS]
        .iter()
        .fold(0.0_f32, |acc, &q| acc.max(q.abs()));
    let sole_pts = st.left_sole_contacts + st.right_sole_contacts;
    let expected_weight = (art.total_mass_kg() * 9.81) as f32;
    let avg_total_force = (force_sum / (force_samples.max(1) as f64)) as f32;
    let force_rel_err = (avg_total_force - expected_weight).abs() / expected_weight.max(1.0);

    let passed = torso_z.is_finite()
        && torso_z_diff < 0.003
        && up_z > 0.99
        && sole_pts >= 2
        && st.left_sole_contacts >= 1
        && st.right_sole_contacts >= 1
        && force_rel_err < 0.02
        && max_joint_err < 0.15;

    StandingSettleReport {
        variant,
        duration_s: (steps as f32) * MICRO_DT,
        steps,
        jolt_torso_z_m: torso_z,
        mujoco_torso_z_m: mj_ref.torso_z_m,
        torso_z_diff_m: torso_z_diff,
        jolt_up_z: up_z,
        jolt_roll_rad: roll,
        jolt_pitch_rad: pitch,
        mujoco_roll_rad: mj_ref.roll_rad,
        mujoco_pitch_rad: mj_ref.pitch_rad,
        jolt_max_joint_err_rad: max_joint_err,
        mujoco_max_joint_err_rad: mj_ref.max_joint_err_rad,
        jolt_max_joint_speed_rad_s: max_speed,
        mujoco_max_joint_speed_rad_s: mj_ref.max_joint_speed_rad_s,
        sole_contact_points: sole_pts,
        left_sole_contacts: st.left_sole_contacts,
        right_sole_contacts: st.right_sole_contacts,
        foot_forces_n: [st.left_sole_force_n, st.right_sole_force_n],
        total_foot_force_n: avg_total_force,
        expected_weight_n: expected_weight,
        foot_force_rel_err: force_rel_err,
        passed,
    }
}

fn run_joint_step_responses(bundle: &GooseBundle) -> Vec<JointStepReport> {
    let mut base_q = [0.0_f32; V3_NUM_JOINTS];
    base_q[9] = 0.30;
    base_q[15] = -0.30;

    let mut out = Vec::with_capacity(V3_NUM_JOINTS);
    for (idx, r) in MJ_STEP_REFS.iter().enumerate() {
        debug_assert_eq!(r.joint, V3_JOINT_ORDER[idx]);
        let mut world = make_micro_world(0.0);
        let cfg = GooseJoltConfig::default();
        let spawn = GooseSpawnSpec {
            root_offset_engine: [0.0, 2.0, 0.0],
            initial_qpos: base_q,
            initial_targets: base_q,
            fixed_root: false, // Matches MuJoCo 3.15.0 zero-G free-root step reference
            ..GooseSpawnSpec::default()
        };
        let mut art = GooseJoltArticulation::from_bundle_with_spawn(&mut world, bundle, &spawn, &cfg)
            .expect("zero-g goose");

        let mut target = base_q;
        target[idx] = r.target_rad;
        art.set_joint_targets(&target).expect("set target");

        let q_start = art.read_raw_state().expect("init st").qpos[idx];
        let mut q_50 = 0.0_f32;
        let mut q_100 = 0.0_f32;
        let mut q_200 = 0.0_f32;
        let mut q_500 = 0.0_f32;
        let mut q_1000 = 0.0_f32;
        let mut peak_mag = 0.0_f32;
        let mut max_speed = 0.0_f32;

        for step in 1..=200 {
            world.step(MICRO_DT, 1).expect("step");
            let st = art.read_raw_state().expect("st");
            let qi = st.qpos[idx] - q_start;
            let qdi = st.qvel[idx].abs();
            max_speed = max_speed.max(qdi);
            if r.step_delta_rad >= 0.0 {
                peak_mag = peak_mag.max(qi);
            } else {
                peak_mag = peak_mag.max(-qi);
            }
            match step {
                10 => q_50 = qi,
                20 => q_100 = qi,
                40 => q_200 = qi,
                100 => q_500 = qi,
                200 => q_1000 = qi,
                _ => {}
            }
        }
        let overshoot =
            ((peak_mag - r.step_delta_rad.abs()) / r.step_delta_rad.abs().max(1.0e-6)).max(0.0);
        let final_abs_err = (q_1000 - r.step_delta_rad).abs();
        let diff_at_1000 = (q_1000 - r.q_1000ms).abs();
        let highlighted = matches!(
            r.joint,
            "beak_input_rotor" | "right_ankle_roll" | "left_ankle_roll"
        );
        out.push(JointStepReport {
            index: idx,
            joint: r.joint,
            highlighted,
            base_rad: r.base_rad,
            step_delta_rad: r.step_delta_rad,
            target_rad: r.target_rad,
            jolt_q_50ms: q_50,
            mujoco_q_50ms: r.q_50ms,
            jolt_q_100ms: q_100,
            mujoco_q_100ms: r.q_100ms,
            jolt_q_200ms: q_200,
            mujoco_q_200ms: r.q_200ms,
            jolt_q_500ms: q_500,
            mujoco_q_500ms: r.q_500ms,
            jolt_q_1000ms: q_1000,
            mujoco_q_1000ms: r.q_1000ms,
            jolt_final_abs_err_rad: final_abs_err,
            diff_at_1000ms_rad: diff_at_1000,
            jolt_overshoot_ratio: overshoot,
            mujoco_overshoot_ratio: r.overshoot_ratio,
            jolt_max_speed_rad_s: max_speed,
            passed: final_abs_err < 0.02 && diff_at_1000 < 0.02,
        });
    }
    out
}

fn run_terrain_contact_checks(bundle: &GooseBundle) -> Vec<TerrainContactReport> {
    let mut reports = Vec::with_capacity(3);

    // 1. Flat ground at z = -0.001 m (1.5 s @ 200 Hz)
    {
        let mut world = make_micro_world(-9.81);
        add_flat_floor(&mut world, -0.001, 6.0, 0.65);
        let cfg = GooseJoltConfig::default();
        let art = GooseJoltArticulation::from_bundle(&mut world, bundle, [0.0; 3], &cfg)
            .expect("flat goose");
        world.optimize_broadphase();
        for _ in 0..300 {
            world.step(MICRO_DT, 1).expect("step");
        }
        let st = art.read_raw_state().expect("st");
        let q_src = engine_to_source_rotation(st.root_rot).expect("rot");
        let up_z = -proj_gravity_from_source_quat_wxyz(q_src)[2];
        let sole_pts = st.left_sole_contacts + st.right_sole_contacts;
        let torso_z = st.root_pos[1] as f32;
        reports.push(TerrainContactReport {
            scenario: "flat",
            torso_z_m: torso_z,
            up_z,
            sole_contact_points: sole_pts,
            foot_forces_n: [st.left_sole_force_n, st.right_sole_force_n],
            head_beak_force_n: st.head_beak_force_n,
            passed: up_z > 0.99 && sole_pts >= 2 && (torso_z - 0.014).abs() < 0.01,
        });
    }

    // 2. Slope 15 deg uphill ramp (1.0 s @ 200 Hz, statically balanced uphill lean verified in MuJoCo 3.15: up_z=0.9999)
    {
        let mut q_t = [0.0_f32; V3_NUM_JOINTS];
        let pitch_ankle = 15.0_f32.to_radians();
        let lean = -0.14_f32;
        q_t[8] = -0.20 + lean;
        q_t[9] = 0.40;
        q_t[10] = -0.20 + pitch_ankle - lean;
        q_t[14] = 0.20 - lean;
        q_t[15] = -0.40;
        q_t[16] = 0.20 - pitch_ankle + lean;

        let mut world = make_micro_world(-9.81);
        add_ramp_box_src(&mut world, [0.03582, 0.0, -0.001], 15.0, 1.5, 1.5, 0.85);
        let cfg = GooseJoltConfig {
            friction: 0.85,
            ..GooseJoltConfig::default()
        };
        let spawn = GooseSpawnSpec {
            root_offset_engine: [0.0, 0.015, 0.0],
            initial_qpos: q_t,
            initial_targets: q_t,
            ..GooseSpawnSpec::default()
        };
        let art = GooseJoltArticulation::from_bundle_with_spawn(&mut world, bundle, &spawn, &cfg)
            .expect("ramp goose");
        world.optimize_broadphase();
        for _ in 0..200 {
            world.step(MICRO_DT, 1).expect("step");
        }
        let st = art.read_raw_state().expect("st");
        let q_src = engine_to_source_rotation(st.root_rot).expect("rot");
        let up_z = -proj_gravity_from_source_quat_wxyz(q_src)[2];
        let sole_pts = st.left_sole_contacts + st.right_sole_contacts;
        let torso_z = st.root_pos[1] as f32;
        reports.push(TerrainContactReport {
            scenario: "slope_15deg",
            torso_z_m: torso_z,
            up_z,
            sole_contact_points: sole_pts,
            foot_forces_n: [st.left_sole_force_n, st.right_sole_force_n],
            head_beak_force_n: st.head_beak_force_n,
            passed: up_z > 0.95 && sole_pts >= 2 && torso_z > -0.10 && torso_z < 0.20,
        });
    }

    // 3. 10 cm step block under left foot (z_top = +0.099), right foot on flat -0.001 (1.0 s @ 200 Hz, statically balanced split-height pose verified in MuJoCo 3.15: up_z=0.9990)
    {
        let mut q_s = [0.0_f32; V3_NUM_JOINTS];
        q_s[7] = 0.04;
        q_s[8] = -0.15;
        q_s[9] = 0.30;
        q_s[10] = -0.15;
        q_s[11] = -0.04;
        q_s[13] = 0.04;
        q_s[14] = 0.72;
        q_s[15] = -1.44;
        q_s[16] = 0.72;
        q_s[17] = -0.04;

        let mut world = make_micro_world(-9.81);
        add_flat_floor(&mut world, -0.001, 6.0, 0.85);
        add_floor_box_src(
            &mut world,
            [0.0, 0.41, 0.049],
            [0.6, 0.4, 0.05],
            0.85,
            JoltObjectLayer::StaticFloor,
        );
        let cfg = GooseJoltConfig {
            friction: 0.85,
            ..GooseJoltConfig::default()
        };
        let spawn = GooseSpawnSpec {
            root_offset_engine: [0.0, 0.005, 0.0],
            initial_qpos: q_s,
            initial_targets: q_s,
            ..GooseSpawnSpec::default()
        };
        let art = GooseJoltArticulation::from_bundle_with_spawn(&mut world, bundle, &spawn, &cfg)
            .expect("stair goose");
        world.optimize_broadphase();
        for _ in 0..200 {
            world.step(MICRO_DT, 1).expect("step");
        }
        let st = art.read_raw_state().expect("st");
        let q_src = engine_to_source_rotation(st.root_rot).expect("rot");
        let up_z = -proj_gravity_from_source_quat_wxyz(q_src)[2];
        let sole_pts = st.left_sole_contacts + st.right_sole_contacts;
        let torso_z = st.root_pos[1] as f32;
        reports.push(TerrainContactReport {
            scenario: "stair_10cm",
            torso_z_m: torso_z,
            up_z,
            sole_contact_points: sole_pts,
            foot_forces_n: [st.left_sole_force_n, st.right_sole_force_n],
            head_beak_force_n: st.head_beak_force_n,
            passed: up_z > 0.95 && sole_pts >= 2 && torso_z > -0.10 && torso_z < 0.20,
        });
    }

    reports
}

fn run_height_scan_benchmark(bundle: &GooseBundle) -> HeightScanBenchmarkReport {
    let mut world = make_micro_world(-9.81);
    add_flat_floor(&mut world, -0.001, 8.0, 0.65);
    // 10 cm step ahead (x in [0.35, 0.85]), cobble blocks, and overhead beam on Overhang layer.
    add_floor_box_src(
        &mut world,
        [0.60, 0.0, 0.049],
        [0.25, 0.60, 0.050],
        0.65,
        JoltObjectLayer::StaticFloor,
    );
    for ix in 0..5 {
        for iy in 0..4 {
            let cx = -0.30 + (ix as f64) * 0.25;
            let cy = -0.45 + (iy as f64) * 0.30;
            add_floor_box_src(
                &mut world,
                [cx, cy, -0.01],
                [0.06, 0.06, 0.015],
                0.65,
                JoltObjectLayer::StaticFloor,
            );
        }
    }
    add_floor_box_src(
        &mut world,
        [0.20, 0.0, 0.90],
        [0.60, 0.60, 0.04],
        0.65,
        JoltObjectLayer::Overhang,
    );
    let cfg = GooseJoltConfig::default();
    let art = GooseJoltArticulation::from_bundle(&mut world, bundle, [0.0; 3], &cfg).expect("art");
    world.optimize_broadphase();
    world.step(MICRO_DT, 1).expect("step");

    let (_, _, blind_scan, _) = art
        .collect_sensors_in_world(&world, &cfg, 0.0, 0.0)
        .expect("blind scan");
    let blind_mask_zeroed = blind_scan.iter().all(|&v| v == 0.0);

    let (_, _, active_scan, frame) = art
        .collect_sensors_in_world(&world, &cfg, 0.0, 1.0)
        .expect("active scan");
    let root_z = frame.root_pos_source[2] as f32;
    let center_sample = active_scan[4 * V3_HEIGHT_SCAN_NY + 5];
    let step_sample = active_scan[10 * V3_HEIGHT_SCAN_NY + 5];
    let overhang_beam_ignored = (center_sample - (-0.001 - root_z)).abs() < 0.020
        && (step_sample - (0.099 - root_z)).abs() < 0.020;

    let st = art.read_raw_state().expect("st");
    for _ in 0..100 {
        black_box(
            world
                .cast_height_scan_17x11(st.root_pos, 0.0, 1.5, 3.5, -1.0, 0.6)
                .expect("warmup"),
        );
    }
    let iterations = 1000_usize;
    let mut durations_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        let res = black_box(
            world
                .cast_height_scan_17x11(st.root_pos, 0.0, 1.5, 3.5, -1.0, 0.6)
                .expect("scan"),
        );
        black_box(res);
        durations_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    durations_ms.sort_by(f64::total_cmp);
    let mean_ms = durations_ms.iter().sum::<f64>() / (iterations as f64);
    let pct = |q: f64| durations_ms[((((iterations - 1) as f64) * q).round() as usize).min(iterations - 1)];
    let p50_ms = pct(0.50);
    let p95_ms = pct(0.95);
    let p99_ms = pct(0.99);
    let max_ms = durations_ms[iterations - 1];

    let p50_under_0_2ms = p50_ms < 0.20;
    let passed = p50_under_0_2ms && overhang_beam_ignored && blind_mask_zeroed;

    HeightScanBenchmarkReport {
        grid_shape: [17, 11],
        ray_count: 187,
        iterations,
        mean_ms,
        p50_ms,
        p95_ms,
        p99_ms,
        max_ms,
        p50_under_0_2ms,
        overhang_beam_ignored,
        blind_mask_zeroed,
        floor_sample_rel_z_m: center_sample,
        step_10cm_sample_rel_z_m: step_sample,
        passed,
    }
}

fn run_non_pot_384x384_sync() -> NonPotHeightFieldSyncReport {
    let n = 384_u32; // 96 blocks of 4 -> NON-POWER-OF-TWO
    let block_size = 4_u32;
    let step = 0.125_f32;
    let off = -0.5 * ((n - 1) as f32) * step;
    let mut world = JoltWorld::new(JoltWorldConfig {
        num_worker_threads: 2,
        ..JoltWorldConfig::default()
    })
    .expect("hf world");
    let mut hf = JoltShape::new_heightfield(&JoltHeightFieldConfig {
        samples: vec![0.0_f32; (n * n) as usize],
        sample_count: n,
        offset: [off, 0.0, off],
        scale: [step, 1.0, step],
        min_height_value: -5.0,
        max_height_value: 5.0,
        block_size,
        bits_per_sample: 16,
        ..JoltHeightFieldConfig::default()
    })
    .expect("384x384 hf");
    let hf_id = world
        .create_body(&JoltBodyDesc {
            shape: Some(hf.clone()),
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::DynamicTerrain,
            friction: 0.7,
            ..JoltBodyDesc::default()
        })
        .expect("hf body");
    world.optimize_broadphase();

    // Mutate two disjoint 8x8 local patches in upper-right non-PoT quadrants
    hf.heightfield_set_heights(272, 272, 8, 8, &vec![2.5_f32; 64], 8)
        .expect("set mound");
    hf.heightfield_set_heights(304, 304, 8, 8, &vec![-1.5_f32; 64], 8)
        .expect("set pit");
    world.notify_shape_changed(hf_id, false, false);
    world.optimize_broadphase();

    let wx = |ix: u32| f64::from(off + (ix as f32) * step);
    let mask = JoltObjectLayer::DynamicTerrain.bit();
    let hit_mound = world
        .cast_ray([wx(276), 10.0, wx(276)], [0.0, -20.0, 0.0], mask)
        .expect("mound ray");
    let hit_pit = world
        .cast_ray([wx(308), 10.0, wx(308)], [0.0, -20.0, 0.0], mask)
        .expect("pit ray");
    let hit_flat = world
        .cast_ray([wx(128), 10.0, wx(128)], [0.0, -20.0, 0.0], mask)
        .expect("flat ray");

    // Drop two dynamic spheres (r = 0.20 m) onto the updated patches
    let sphere = JoltShape::new_sphere(0.20).expect("sphere");
    let s1 = world
        .create_body(&JoltBodyDesc {
            shape: Some(sphere.clone()),
            pos: [wx(276), 3.3, wx(276)],
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::CargoProp,
            mass_override: JoltMassOverride::ProvideMass { mass_kg: 5.0 },
            allow_sleeping: false,
            ..JoltBodyDesc::default()
        })
        .expect("s1");
    let s2 = world
        .create_body(&JoltBodyDesc {
            shape: Some(sphere),
            pos: [wx(308), -0.5, wx(308)],
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::CargoProp,
            mass_override: JoltMassOverride::ProvideMass { mass_kg: 5.0 },
            allow_sleeping: false,
            ..JoltBodyDesc::default()
        })
        .expect("s2");
    for _ in 0..100 {
        world.step(0.01, 1).expect("step");
    }
    let sp1_y = world.body_pose(s1).expect("sp1").pos[1];
    let sp2_y = world.body_pose(s2).expect("sp2").pos[1];

    let passed = hit_mound.hit
        && hit_pit.hit
        && hit_flat.hit
        && (hit_mound.hit_pos[1] - 2.5).abs() < 0.005
        && (hit_pit.hit_pos[1] + 1.5).abs() < 0.005
        && hit_flat.hit_pos[1].abs() < 0.005
        && (sp1_y - 2.70).abs() < 0.02
        && (sp2_y + 1.30).abs() < 0.02;

    NonPotHeightFieldSyncReport {
        sample_count: n,
        block_size,
        block_count: n / block_size,
        ray_mound_y_m: hit_mound.hit_pos[1],
        ray_pit_y_m: hit_pit.hit_pos[1],
        ray_flat_y_m: hit_flat.hit_pos[1],
        sphere_mound_y_m: sp1_y,
        sphere_pit_y_m: sp2_y,
        passed,
    }
}

fn run_nested_multirate_truck(bundle: &GooseBundle) -> NestedMultiRateTruckReport {
    let mut coord = NestedPhysicsCoordinator::new(NestedCoordinatorConfig {
        topology: PhysicsTopology::NestedMultiRate,
        macro_hz: 50,
        micro_hz: 200,
        macro_worker_threads: 2,
        micro_worker_threads: 0,
        co_mass_promotion_ratio: 5.0,
    })
    .expect("coordinator");

    // Static ground in World_Macro
    let ground = JoltShape::new_box([100.0, 0.25, 100.0], 0.01).expect("ground");
    coord
        .macro_world
        .create_body(&JoltBodyDesc {
            shape: Some(ground),
            pos: [0.0, -0.25, 0.0],
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::StaticFloor,
            friction: 0.45,
            ..JoltBodyDesc::default()
        })
        .expect("macro ground");

    // 20-ton (20,000 kg) 7-body 6-hinge articulated tractor-trailer
    let deck_shape = JoltShape::new_box([3.0, 0.20, 1.3], 0.01).expect("deck");
    let trailer_shape = JoltShape::new_box([1.5, 0.20, 1.2], 0.01).expect("trailer");
    let wheel_shape = JoltShape::new_sphere(0.45).expect("wheel");

    let truck_id = coord
        .macro_world
        .create_body(&JoltBodyDesc {
            shape: Some(deck_shape.clone()),
            pos: [0.0, 0.70, 0.0],
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::MacroVehicle,
            mass_override: JoltMassOverride::ProvideMass { mass_kg: 11_800.0 },
            friction: 0.85,
            linear_damping: 0.05,
            angular_damping: 0.30,
            allow_sleeping: false,
            ..JoltBodyDesc::default()
        })
        .expect("truck");

    let trailer_id = coord
        .macro_world
        .create_body(&JoltBodyDesc {
            shape: Some(trailer_shape),
            pos: [-4.6, 0.70, 0.0],
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::MacroVehicle,
            mass_override: JoltMassOverride::ProvideMass { mass_kg: 3_800.0 },
            friction: 0.85,
            linear_damping: 0.05,
            angular_damping: 0.30,
            allow_sleeping: false,
            ..JoltBodyDesc::default()
        })
        .expect("trailer");

    coord
        .macro_world
        .create_hinge(&JoltHingeDesc {
            body1: truck_id,
            body2: trailer_id,
            pivot1: [-3.1, 0.0, 0.0],
            pivot2: [1.5, 0.0, 0.0],
            axis1: [0.0, 1.0, 0.0],
            axis2: [0.0, 1.0, 0.0],
            limit_min: -0.6,
            limit_max: 0.6,
            ..JoltHingeDesc::default()
        })
        .expect("hitch");

    let front_steer = 10.0_f32.to_radians();
    for (i, &(wx, wz)) in [
        (2.0_f64, -1.85_f64),
        (2.0, 1.85),
        (-2.0, -1.85),
        (-2.0, 1.85),
    ]
    .iter()
    .enumerate()
    {
        let wid = coord
            .macro_world
            .create_body(&JoltBodyDesc {
                shape: Some(wheel_shape.clone()),
                pos: [wx, 0.45, wz],
                motion_type: JoltMotionType::Dynamic,
                object_layer: JoltObjectLayer::MacroVehicle,
                mass_override: JoltMassOverride::ProvideMass { mass_kg: 800.0 },
                friction: 0.90,
                allow_sleeping: false,
                ..JoltBodyDesc::default()
            })
            .expect("wheel");
        let axis = if i < 2 {
            [front_steer.sin(), 0.0, front_steer.cos()]
        } else {
            [0.0, 0.0, 1.0]
        };
        coord
            .macro_world
            .create_hinge(&JoltHingeDesc {
                body1: truck_id,
                body2: wid,
                pivot1: [wx as f32, -0.25, wz as f32],
                pivot2: [0.0; 3],
                axis1: axis,
                axis2: axis,
                limit_min: -PI,
                limit_max: PI,
                ..JoltHingeDesc::default()
            })
            .expect("axle");
    }
    for &wz in &[-1.75_f64, 1.75_f64] {
        let wid = coord
            .macro_world
            .create_body(&JoltBodyDesc {
                shape: Some(wheel_shape.clone()),
                pos: [-5.4, 0.45, wz],
                motion_type: JoltMotionType::Dynamic,
                object_layer: JoltObjectLayer::MacroVehicle,
                mass_override: JoltMassOverride::ProvideMass { mass_kg: 600.0 },
                friction: 0.90,
                allow_sleeping: false,
                ..JoltBodyDesc::default()
            })
            .expect("tr wheel");
        coord
            .macro_world
            .create_hinge(&JoltHingeDesc {
                body1: trailer_id,
                body2: wid,
                pivot1: [-0.8, -0.25, wz as f32],
                pivot2: [0.0; 3],
                axis1: [0.0, 0.0, 1.0],
                axis2: [0.0, 0.0, 1.0],
                limit_min: -PI,
                limit_max: PI,
                ..JoltHingeDesc::default()
            })
            .expect("tr axle");
    }

    for _ in 0..10 {
        coord.macro_world.step(0.02, 1).expect("settle truck");
    }
    let truck_t0 = coord.macro_world.body_pose(truck_id).expect("t0");
    coord
        .register_proxy(truck_id, &deck_shape, 0.85, 0.0)
        .expect("register proxy");

    let cfg = GooseJoltConfig::default();
    let mut goose = GooseJoltArticulation::from_bundle(
        coord.robot_world_mut(),
        bundle,
        [truck_t0.pos[0], truck_t0.pos[1] + 0.201, truck_t0.pos[2]],
        &cfg,
    )
    .expect("goose on truck");
    goose
        .set_joint_targets(&[0.0; V3_NUM_JOINTS])
        .expect("neutral");

    for _ in 0..15 {
        coord.step_macro_and_micro(0.02).expect("pre-settle");
    }

    let dt_macro = 0.02_f32;
    let n_steps = 150_usize;
    let mut sub_ms = Vec::with_capacity(n_steps);
    let mut sum_jy = 0.0_f64;
    let mut min_clearance = f64::INFINITY;
    let mut min_up_z = 1.0_f32;

    for step in 0..n_steps {
        let p = coord.macro_world.body_pose(truck_id).expect("pose");
        let ramp = ((step + 1) as f32 / 30.0).min(1.0);
        let [qx, qy, qz, qw] = p.rot;
        let fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz);
        let fwd_z = 2.0 * (qx * qz - qw * qy);
        let fmag = 6800.0 * ramp;
        coord
            .macro_world
            .add_force(truck_id, [fmag * fwd_x, 0.0, fmag * fwd_z]);

        let rep = coord.step_macro_and_micro(dt_macro).expect("nested step");
        sub_ms.push(rep.micro_step_total_ms / f64::from(rep.substeps));
        sum_jy += f64::from(rep.impulses[0].linear_impulse[1]);

        let p_now = coord.macro_world.body_pose(truck_id).expect("p_now");
        let st = goose.read_raw_state().expect("gst");
        let q_src = engine_to_source_rotation(st.root_rot).expect("rot");
        let up_z = -proj_gravity_from_source_quat_wxyz(q_src)[2];
        min_up_z = min_up_z.min(up_z);
        min_clearance = min_clearance.min(st.root_pos[1] - (p_now.pos[1] + 0.20));
    }

    let truck_final = coord.macro_world.body_pose(truck_id).expect("final");
    let gst_final = goose.read_raw_state().expect("gfinal");
    let truck_travel = (truck_final.pos[0] - truck_t0.pos[0])
        .hypot(truck_final.pos[2] - truck_t0.pos[2]);
    let truck_lateral = (truck_final.pos[2] - truck_t0.pos[2]).abs();
    let goose_offset = (gst_final.root_pos[0] - truck_final.pos[0])
        .hypot(gst_final.root_pos[2] - truck_final.pos[2]);
    let avg_jy = sum_jy / (n_steps as f64);
    let expected_jy = -goose.total_mass_kg() * 9.81 * f64::from(dt_macro);
    let impulse_rel_err = (avg_jy - expected_jy).abs() / expected_jy.abs();

    sub_ms.sort_by(f64::total_cmp);
    let mean_ms = sub_ms.iter().sum::<f64>() / (sub_ms.len() as f64);
    let p95_ms = sub_ms[((sub_ms.len() - 1) as f64 * 0.95).round() as usize];
    let max_ms = sub_ms[sub_ms.len() - 1];

    let passed = truck_travel > 1.0
        && truck_lateral > 0.05
        && goose_offset < 0.05
        && min_clearance > -0.015
        && min_up_z > 0.95
        && impulse_rel_err < 0.05
        && p95_ms < 0.30;

    NestedMultiRateTruckReport {
        truck_mass_kg: 20_000.0,
        goose_mass_kg: goose.total_mass_kg(),
        macro_hz: 50,
        micro_hz: 200,
        macro_steps: n_steps,
        truck_travel_m: truck_travel,
        truck_lateral_turn_m: truck_lateral,
        goose_offset_m: goose_offset,
        min_clearance_m: min_clearance,
        min_up_z,
        avg_proxy_jy_ns: avg_jy,
        expected_jy_ns: expected_jy,
        impulse_rel_err,
        micro_substep_mean_ms: mean_ms,
        micro_substep_p95_ms: p95_ms,
        micro_substep_max_ms: max_ms,
        passed,
    }
}

fn default_output_path() -> PathBuf {
    let mut cur = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    loop {
        if cur.join("Cargo.toml").is_file() && cur.join("crates").is_dir() {
            return cur
                .join("artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_200hz_calibration.json");
        }
        let nested = cur.join("Bevy_Sim2Sim");
        if nested.join("Cargo.toml").is_file() {
            return nested
                .join("artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_200hz_calibration.json");
        }
        if !cur.pop() {
            break;
        }
    }
    PathBuf::from("artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_200hz_calibration.json")
}

fn write_atomic_json(path: &Path, body: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create {}: {err}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, body).map_err(|err| format!("failed to write {}: {err}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|err| format!("failed to rename {}: {err}", path.display()))
}

fn main() {
    let patch_flags = check_jolt_abi().expect("Jolt C ABI check failed");
    let bundle_root = default_handoff_bundle_root().expect("frozen Goose handoff bundle exists");
    let light = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Light)
        .expect("light bundle loads");
    let heavy = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Heavy)
        .expect("heavy bundle loads");

    println!("=== M1-A: Jolt 5.6.0 (200 Hz) Calibration Probe ===");
    let settle_light = run_standing_settle(&light, "light", MJ_SETTLE_LIGHT);
    let settle_heavy = run_standing_settle(&heavy, "heavy", MJ_SETTLE_HEAVY);
    println!(
        "[Settle] light: z={:.5}m (diff={:.2}mm) up_z={:.5} pts={} F={:.1}/{:.1}N (err={:.2}%) -> {}",
        settle_light.jolt_torso_z_m,
        settle_light.torso_z_diff_m * 1000.0,
        settle_light.jolt_up_z,
        settle_light.sole_contact_points,
        settle_light.total_foot_force_n,
        settle_light.expected_weight_n,
        settle_light.foot_force_rel_err * 100.0,
        if settle_light.passed { "PASS" } else { "FAIL" }
    );
    println!(
        "[Settle] heavy: z={:.5}m (diff={:.2}mm) up_z={:.5} pts={} F={:.1}/{:.1}N (err={:.2}%) -> {}",
        settle_heavy.jolt_torso_z_m,
        settle_heavy.torso_z_diff_m * 1000.0,
        settle_heavy.jolt_up_z,
        settle_heavy.sole_contact_points,
        settle_heavy.total_foot_force_n,
        settle_heavy.expected_weight_n,
        settle_heavy.foot_force_rel_err * 100.0,
        if settle_heavy.passed { "PASS" } else { "FAIL" }
    );

    let step_responses = run_joint_step_responses(&light);
    let highlighted: Vec<JointStepReport> = step_responses
        .iter()
        .filter(|r| r.highlighted)
        .copied()
        .collect();
    let max_step_err = step_responses
        .iter()
        .map(|r| r.jolt_final_abs_err_rad)
        .fold(0.0_f32, f32::max);
    let max_mj_diff = step_responses
        .iter()
        .map(|r| r.diff_at_1000ms_rad)
        .fold(0.0_f32, f32::max);
    let steps_all_ok = step_responses.iter().all(|r| r.passed);
    println!(
        "[18-Joint Step] max_final_err={:.5} rad, max_diff_vs_mj={:.5} rad -> {}",
        max_step_err,
        max_mj_diff,
        if steps_all_ok { "PASS" } else { "FAIL" }
    );
    for h in &highlighted {
        println!(
            "  [Highlight P1] {:18} q50={:+.4}(mj {:+.4}) q100={:+.4}(mj {:+.4}) q1000={:+.4}(mj {:+.4}) err={:.5}",
            h.joint, h.jolt_q_50ms, h.mujoco_q_50ms, h.jolt_q_100ms, h.mujoco_q_100ms, h.jolt_q_1000ms, h.mujoco_q_1000ms, h.jolt_final_abs_err_rad
        );
    }

    let terrain_contacts = run_terrain_contact_checks(&light);
    for tc in &terrain_contacts {
        println!(
            "[Terrain {:11}] torso_z={:.4}m up_z={:.4} sole_pts={} F=[{:.1},{:.1}]N -> {}",
            tc.scenario,
            tc.torso_z_m,
            tc.up_z,
            tc.sole_contact_points,
            tc.foot_forces_n[0],
            tc.foot_forces_n[1],
            if tc.passed { "PASS" } else { "FAIL" }
        );
    }

    let height_scan_benchmark = run_height_scan_benchmark(&light);
    println!(
        "[17x11 Scan] p50={:.4}ms p95={:.4}ms p99={:.4}ms overhang_ignored={} blind_zero={} -> {}",
        height_scan_benchmark.p50_ms,
        height_scan_benchmark.p95_ms,
        height_scan_benchmark.p99_ms,
        height_scan_benchmark.overhang_beam_ignored,
        height_scan_benchmark.blind_mask_zeroed,
        if height_scan_benchmark.passed { "PASS" } else { "FAIL" }
    );

    let non_pot_384x384_sync = run_non_pot_384x384_sync();
    println!(
        "[P5 384x384] rays(mound={:.3}, pit={:.3}, flat={:.3}) spheres(mound={:.3}, pit={:.3}) -> {}",
        non_pot_384x384_sync.ray_mound_y_m,
        non_pot_384x384_sync.ray_pit_y_m,
        non_pot_384x384_sync.ray_flat_y_m,
        non_pot_384x384_sync.sphere_mound_y_m,
        non_pot_384x384_sync.sphere_pit_y_m,
        if non_pot_384x384_sync.passed { "PASS" } else { "FAIL" }
    );

    let nested_multirate_truck = run_nested_multirate_truck(&light);
    println!(
        "[Nested 20t Truck] travel={:.2}m turn={:.2}m off={:.3}m clear={:+.4}m up_z={:.4} Jy={:.3}/{:.3} micro_p95={:.4}ms -> {}",
        nested_multirate_truck.truck_travel_m,
        nested_multirate_truck.truck_lateral_turn_m,
        nested_multirate_truck.goose_offset_m,
        nested_multirate_truck.min_clearance_m,
        nested_multirate_truck.min_up_z,
        nested_multirate_truck.avg_proxy_jy_ns,
        nested_multirate_truck.expected_jy_ns,
        nested_multirate_truck.micro_substep_p95_ms,
        if nested_multirate_truck.passed { "PASS" } else { "FAIL" }
    );

    let all_checks_passed = settle_light.passed
        && settle_heavy.passed
        && steps_all_ok
        && terrain_contacts.iter().all(|t| t.passed)
        && height_scan_benchmark.passed
        && non_pot_384x384_sync.passed
        && nested_multirate_truck.passed;

    let report = M1JoltCalibrationReport {
        phase: "m1_jolt_200hz_calibration",
        abi_version: 1,
        patch_flags_hex: format!("0x{patch_flags:02X}"),
        obs_dim: V3_OBS_DIM,
        physics_hz: MICRO_HZ,
        physics_dt_s: f64::from(MICRO_DT),
        policy_hz: 50,
        substeps_per_policy: MICRO_HZ / 50,
        jolt_version: "5.6.0-sai-p1-p5",
        mujoco_reference_version: "3.15.0",
        standing_settle: vec![settle_light, settle_heavy],
        joint_step_responses: step_responses,
        highlight_beak_and_ankle_roll: highlighted,
        terrain_contacts,
        height_scan_benchmark,
        non_pot_384x384_sync,
        nested_multirate_truck,
        all_checks_passed,
    };

    let output_path = default_output_path();
    let pretty = serde_json::to_string_pretty(&report).expect("serialize M1-A JSON");
    write_atomic_json(&output_path, &pretty).expect("write M1-A JSON");
    println!(
        "Wrote {} (all_checks_passed={})",
        output_path.display(),
        all_checks_passed
    );
    if !all_checks_passed {
        std::process::exit(1);
    }
}
