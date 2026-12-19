//! Headless Goose V0.3R3 280 Phase 0B Rapier 100 Hz calibration probe against CPU MuJoCo 3.15.0.

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use robot_minigame::goose::{
    GooseBundle, GooseVariant, V3_HEIGHT_SCAN_NY, V3_JOINT_ORDER, V3_NUM_JOINTS, V3_OBS_DIM,
    V3_PHYSICS_DT, V3_SUBSTEPS, default_handoff_bundle_root,
};
use serde::Serialize;
use simulation_minigame::goose::{GooseRapierWorld, GooseWorldConfig};

#[derive(Clone, Copy)]
struct MujocoSettleRef {
    torso_z_m: f32,
    roll_rad: f32,
    pitch_rad: f32,
    max_joint_err_rad: f32,
    max_joint_speed_rad_s: f32,
    sole_penetration_m: f32,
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
    sole_penetration_m: 0.000_594_771,
};

const MJ_SETTLE_HEAVY: MujocoSettleRef = MujocoSettleRef {
    torso_z_m: 0.013_779_826,
    roll_rad: -0.000_167_301,
    pitch_rad: -0.039_507_62,
    max_joint_err_rad: 0.052_711_89,
    max_joint_speed_rad_s: 1.384_317_4,
    sole_penetration_m: 0.000_631_063,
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
    rapier_torso_z_m: f32,
    mujoco_torso_z_m: f32,
    torso_z_diff_m: f32,
    rapier_roll_rad: f32,
    rapier_pitch_rad: f32,
    mujoco_roll_rad: f32,
    mujoco_pitch_rad: f32,
    rapier_max_joint_err_rad: f32,
    mujoco_max_joint_err_rad: f32,
    rapier_max_joint_speed_rad_s: f32,
    mujoco_max_joint_speed_rad_s: f32,
    rapier_solver_penetration_m: f32,
    mujoco_sole_penetration_m: f32,
    sole_contact_points: usize,
    foot_forces_n: [f32; 2],
    stable: bool,
}

#[derive(Clone, Copy, Serialize)]
struct JointStepReport {
    index: usize,
    joint: &'static str,
    highlighted: bool,
    base_rad: f32,
    step_delta_rad: f32,
    target_rad: f32,
    rapier_q_50ms: f32,
    mujoco_q_50ms: f32,
    rapier_q_100ms: f32,
    mujoco_q_100ms: f32,
    rapier_q_200ms: f32,
    mujoco_q_200ms: f32,
    rapier_q_500ms: f32,
    mujoco_q_500ms: f32,
    rapier_q_1000ms: f32,
    mujoco_q_1000ms: f32,
    rapier_final_abs_err_rad: f32,
    diff_at_1000ms_rad: f32,
    rapier_overshoot_ratio: f32,
    mujoco_overshoot_ratio: f32,
    rapier_max_speed_rad_s: f32,
}

#[derive(Serialize)]
struct TerrainContactReport {
    scenario: &'static str,
    rapier_solver_penetration_m: f32,
    mujoco_solver_penetration_m: f32,
    penetration_delta_m: f32,
    sole_contact_points: usize,
    torso_z_m: f32,
    min_sole_y_m: f32,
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
    under_half_ms_p99: bool,
    overhang_beam_ignored: bool,
    blind_mask_zeroed: bool,
    floor_sample_rel_z_m: f32,
    step_10cm_sample_rel_z_m: f32,
}

#[derive(Serialize)]
struct CalibrationDrRecommendations {
    stiffness_kp_scale_range: [f32; 2],
    damping_kd_scale_range: [f32; 2],
    friction_mu_range: [f32; 2],
    sole_penetration_range_m: [f32; 2],
    physics_dt_range_s: [f32; 2],
    notes: &'static str,
}

#[derive(Serialize)]
struct Phase0BReport {
    phase: &'static str,
    abi_version: u32,
    obs_dim: usize,
    physics_hz: f64,
    physics_dt_s: f64,
    policy_hz: f64,
    substeps_per_policy: usize,
    implicit_kd: bool,
    rapier_version: &'static str,
    mujoco_reference_version: &'static str,
    solver_iterations: usize,
    internal_pgs_iterations: usize,
    standing_settle: Vec<StandingSettleReport>,
    joint_step_responses: Vec<JointStepReport>,
    highlight_beak_and_ankle_roll: Vec<JointStepReport>,
    terrain_contacts: Vec<TerrainContactReport>,
    height_scan_benchmark: HeightScanBenchmarkReport,
    recommended_mujoco_rapier_dr_ranges: CalibrationDrRecommendations,
    all_checks_passed: bool,
}

fn run_standing_settle(
    bundle: &GooseBundle,
    variant_label: &'static str,
    mj_ref: MujocoSettleRef,
) -> StandingSettleReport {
    let mut cfg = GooseWorldConfig::default();
    cfg.initial_qpos = [0.0; V3_NUM_JOINTS];
    cfg.initial_targets = [0.0; V3_NUM_JOINTS];
    let mut sim = GooseRapierWorld::from_bundle(bundle, cfg).expect("build standing goose");
    sim.add_flat_ground(-0.001, 6.0, 0.65);

    let mut max_speed = 0.0_f32;
    for _ in 0..200 {
        sim.step_physics_100hz();
        let qv = sim.joint_velocities();
        for &v in &qv {
            max_speed = max_speed.max(v.abs());
        }
    }
    let root_src = sim.root_position_source_m();
    let [roll, pitch, _yaw] = sim.root_rpy_rad();
    let q = sim.joint_positions();
    let max_joint_err = q.iter().fold(0.0_f32, |acc, &val| acc.max(val.abs()));
    let summary = sim.terrain_hit_summary();
    let forces = sim.foot_contact_forces_n();

    let stable = root_src[2].is_finite()
        && roll.abs() < 0.15
        && pitch.abs() < 0.20
        && max_joint_err < 0.20
        && summary.sole_contact_points >= 2;

    StandingSettleReport {
        variant: variant_label,
        duration_s: 2.0,
        steps: 200,
        rapier_torso_z_m: root_src[2],
        mujoco_torso_z_m: mj_ref.torso_z_m,
        torso_z_diff_m: (root_src[2] - mj_ref.torso_z_m).abs(),
        rapier_roll_rad: roll,
        rapier_pitch_rad: pitch,
        mujoco_roll_rad: mj_ref.roll_rad,
        mujoco_pitch_rad: mj_ref.pitch_rad,
        rapier_max_joint_err_rad: max_joint_err,
        mujoco_max_joint_err_rad: mj_ref.max_joint_err_rad,
        rapier_max_joint_speed_rad_s: max_speed,
        mujoco_max_joint_speed_rad_s: mj_ref.max_joint_speed_rad_s,
        rapier_solver_penetration_m: summary.solver_max_penetration_m,
        mujoco_sole_penetration_m: mj_ref.sole_penetration_m,
        sole_contact_points: summary.sole_contact_points,
        foot_forces_n: forces,
        stable,
    }
}

fn run_joint_step_responses(bundle: &GooseBundle) -> Vec<JointStepReport> {
    let mut base_q = [0.0_f32; V3_NUM_JOINTS];
    base_q[9] = 0.30;
    base_q[15] = -0.30;

    let mut out = Vec::with_capacity(V3_NUM_JOINTS);
    for (idx, r) in MJ_STEP_REFS.iter().enumerate() {
        debug_assert_eq!(r.joint, V3_JOINT_ORDER[idx]);
        let mut cfg = GooseWorldConfig::default();
        cfg.gravity_engine = [0.0, 0.0, 0.0];
        cfg.fixed_root = true;
        cfg.root_offset_source_m = [0.0, 0.0, 2.0];
        cfg.initial_qpos = base_q;
        cfg.initial_targets = base_q;
        let mut sim = GooseRapierWorld::from_bundle(bundle, cfg).expect("build fixed-root goose");

        let mut target = base_q;
        target[idx] = r.target_rad;
        sim.set_joint_targets(&target);

        let q_start = sim.joint_positions()[idx];
        let mut q_50 = 0.0_f32;
        let mut q_100 = 0.0_f32;
        let mut q_200 = 0.0_f32;
        let mut q_500 = 0.0_f32;
        let mut q_1000 = 0.0_f32;
        let mut peak_mag = 0.0_f32;
        let mut max_speed = 0.0_f32;

        for step in 1..=100 {
            sim.step_physics_100hz();
            let qi = sim.joint_positions()[idx] - q_start;
            let qdi = sim.joint_velocities()[idx].abs();
            max_speed = max_speed.max(qdi);
            if r.step_delta_rad >= 0.0 {
                peak_mag = peak_mag.max(qi);
            } else {
                peak_mag = peak_mag.max(-qi);
            }
            match step {
                5 => q_50 = qi,
                10 => q_100 = qi,
                20 => q_200 = qi,
                50 => q_500 = qi,
                100 => q_1000 = qi,
                _ => {}
            }
        }
        let overshoot =
            ((peak_mag - r.step_delta_rad.abs()) / r.step_delta_rad.abs().max(1.0e-6)).max(0.0);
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
            rapier_q_50ms: q_50,
            mujoco_q_50ms: r.q_50ms,
            rapier_q_100ms: q_100,
            mujoco_q_100ms: r.q_100ms,
            rapier_q_200ms: q_200,
            mujoco_q_200ms: r.q_200ms,
            rapier_q_500ms: q_500,
            mujoco_q_500ms: r.q_500ms,
            rapier_q_1000ms: q_1000,
            mujoco_q_1000ms: r.q_1000ms,
            rapier_final_abs_err_rad: (q_1000 - r.step_delta_rad).abs(),
            diff_at_1000ms_rad: (q_1000 - r.q_1000ms).abs(),
            rapier_overshoot_ratio: overshoot,
            mujoco_overshoot_ratio: r.overshoot_ratio,
            rapier_max_speed_rad_s: max_speed,
        });
    }
    out
}

fn run_terrain_contact_checks(bundle: &GooseBundle) -> Vec<TerrainContactReport> {
    let mut reports = Vec::with_capacity(3);

    // 1. Flat ground at z = -0.001 m.
    {
        let mut sim =
            GooseRapierWorld::from_bundle(bundle, GooseWorldConfig::default()).expect("flat sim");
        sim.add_flat_ground(-0.001, 6.0, 0.65);
        for _ in 0..150 {
            sim.step_physics_100hz();
        }
        let summary = sim.terrain_hit_summary();
        let mj_pen = 0.000_543_443_f32;
        reports.push(TerrainContactReport {
            scenario: "flat",
            rapier_solver_penetration_m: summary.solver_max_penetration_m,
            mujoco_solver_penetration_m: mj_pen,
            penetration_delta_m: (summary.solver_max_penetration_m - mj_pen).abs(),
            sole_contact_points: summary.sole_contact_points,
            torso_z_m: sim.root_position_source_m()[2],
            min_sole_y_m: summary.min_sole_y_m,
        });
    }

    // 2. Slope 15 deg uphill ramp.
    {
        let mut q_t = [0.0_f32; V3_NUM_JOINTS];
        let pitch_ankle = 15.0_f32.to_radians();
        q_t[8] = -0.20;
        q_t[9] = 0.40;
        q_t[10] = -0.20 + pitch_ankle;
        q_t[14] = 0.20;
        q_t[15] = -0.40;
        q_t[16] = 0.20 - pitch_ankle;

        let mut cfg = GooseWorldConfig::default();
        cfg.root_offset_source_m = [0.0, 0.0, 0.020];
        cfg.initial_qpos = q_t;
        cfg.initial_targets = q_t;
        cfg.sole_friction = 0.85;
        let mut sim = GooseRapierWorld::from_bundle(bundle, cfg).expect("ramp sim");
        sim.add_ramp_box([0.03582, 0.0, -0.001], 15.0, 1.5, 1.5, 0.85);
        for _ in 0..100 {
            sim.step_physics_100hz();
        }
        let summary = sim.terrain_hit_summary();
        let mj_pen = 0.002_485_071_f32;
        reports.push(TerrainContactReport {
            scenario: "slope_15deg",
            rapier_solver_penetration_m: summary.solver_max_penetration_m,
            mujoco_solver_penetration_m: mj_pen,
            penetration_delta_m: (summary.solver_max_penetration_m - mj_pen).abs(),
            sole_contact_points: summary.sole_contact_points,
            torso_z_m: sim.root_position_source_m()[2],
            min_sole_y_m: summary.min_sole_y_m,
        });
    }

    // 3. 10 cm step block under left foot (`y > 0.01`, `z_top = +0.099 m`), right foot on flat `-0.001`.
    {
        let mut q_s = [0.0_f32; V3_NUM_JOINTS];
        q_s[8] = -0.15;
        q_s[9] = 0.30;
        q_s[10] = -0.15;
        q_s[14] = 0.70;
        q_s[15] = -1.55;
        q_s[16] = 0.85;

        let mut cfg = GooseWorldConfig::default();
        cfg.root_offset_source_m = [0.0, 0.0, 0.008];
        cfg.initial_qpos = q_s;
        cfg.initial_targets = q_s;
        cfg.sole_friction = 0.85;
        let mut sim = GooseRapierWorld::from_bundle(bundle, cfg).expect("stair sim");
        sim.add_flat_ground(-0.001, 6.0, 0.85);
        sim.add_floor_box([0.0, 0.41, 0.049], [0.6, 0.4, 0.05], 0.85);
        for _ in 0..100 {
            sim.step_physics_100hz();
        }
        let summary = sim.terrain_hit_summary();
        let mj_pen = 0.001_446_351_f32;
        reports.push(TerrainContactReport {
            scenario: "stair_10cm",
            rapier_solver_penetration_m: summary.solver_max_penetration_m,
            mujoco_solver_penetration_m: mj_pen,
            penetration_delta_m: (summary.solver_max_penetration_m - mj_pen).abs(),
            sole_contact_points: summary.sole_contact_points,
            torso_z_m: sim.root_position_source_m()[2],
            min_sole_y_m: summary.min_sole_y_m,
        });
    }

    reports
}

fn run_height_scan_benchmark(bundle: &GooseBundle) -> HeightScanBenchmarkReport {
    let mut sim =
        GooseRapierWorld::from_bundle(bundle, GooseWorldConfig::default()).expect("scan sim");
    sim.add_flat_ground(-0.001, 8.0, 0.65);
    // Add 10 cm step ahead (`x in [0.35, 0.85]`), multiple cobble blocks, and overhead beams.
    sim.add_floor_box([0.60, 0.0, 0.049], [0.25, 0.60, 0.050], 0.65);
    for ix in 0..5 {
        for iy in 0..4 {
            let cx = -0.30 + (ix as f32) * 0.25;
            let cy = -0.45 + (iy as f32) * 0.30;
            sim.add_floor_box([cx, cy, -0.01], [0.06, 0.06, 0.015], 0.65);
        }
    }
    sim.add_overhang_beam([0.20, 0.0, 0.90], [0.60, 0.60, 0.04], 0.65);
    sim.step_physics_100hz();

    let blind = sim.query_height_scan_17x11(0.0);
    let blind_mask_zeroed = blind.iter().all(|&v| v == 0.0);
    let active = sim.query_height_scan_17x11(1.0);
    let root_z = sim.root_position_source_m()[2];
    let center_sample = active[4 * V3_HEIGHT_SCAN_NY + 5];
    let step_sample = active[10 * V3_HEIGHT_SCAN_NY + 5];
    let overhang_beam_ignored = (center_sample - (-0.001 - root_z)).abs() < 0.025
        && (step_sample - (0.099 - root_z)).abs() < 0.025;

    for _ in 0..100 {
        black_box(sim.query_height_scan_17x11(1.0));
    }

    let iterations = 1000_usize;
    let mut durations_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        let res = black_box(sim.query_height_scan_17x11(1.0));
        black_box(res);
        durations_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    durations_ms.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = durations_ms.iter().sum::<f64>() / (iterations as f64);
    let pct = |q: f64| -> f64 {
        let idx = (((iterations - 1) as f64) * q).round() as usize;
        durations_ms[idx.min(iterations - 1)]
    };
    let p50_ms = pct(0.50);
    let p95_ms = pct(0.95);
    let p99_ms = pct(0.99);
    let max_ms = durations_ms[iterations - 1];

    HeightScanBenchmarkReport {
        grid_shape: [17, 11],
        ray_count: 187,
        iterations,
        mean_ms,
        p50_ms,
        p95_ms,
        p99_ms,
        max_ms,
        under_half_ms_p99: p99_ms < 0.5,
        overhang_beam_ignored,
        blind_mask_zeroed,
        floor_sample_rel_z_m: center_sample,
        step_10cm_sample_rel_z_m: step_sample,
    }
}

fn default_output_path() -> PathBuf {
    let mut cur = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    loop {
        if cur.join("Cargo.toml").is_file() && cur.join("crates").is_dir() {
            return cur
                .join("artifacts/goose_v03r3_ppo_v3/infra/phase0b_rapier_100hz_calibration.json");
        }
        let nested = cur.join("Bevy_Sim2Sim");
        if nested.join("Cargo.toml").is_file() {
            return nested
                .join("artifacts/goose_v03r3_ppo_v3/infra/phase0b_rapier_100hz_calibration.json");
        }
        if !cur.pop() {
            break;
        }
    }
    PathBuf::from("artifacts/goose_v03r3_ppo_v3/infra/phase0b_rapier_100hz_calibration.json")
}

fn parse_output_arg() -> PathBuf {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--output" {
            if let Some(path) = args.next() {
                return PathBuf::from(path);
            }
        }
    }
    default_output_path()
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
    let bundle_root = default_handoff_bundle_root()
        .expect("frozen Goose handoff bundle root must exist under workspace");
    let light = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Light)
        .expect("light bundle loads");
    let heavy = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Heavy)
        .expect("heavy bundle loads");

    let settle_light = run_standing_settle(&light, "light", MJ_SETTLE_LIGHT);
    let settle_heavy = run_standing_settle(&heavy, "heavy", MJ_SETTLE_HEAVY);
    let step_responses = run_joint_step_responses(&light);
    let highlighted: Vec<JointStepReport> = step_responses
        .iter()
        .filter(|r| r.highlighted)
        .copied()
        .collect();
    let terrain_contacts = run_terrain_contact_checks(&light);
    let height_scan_benchmark = run_height_scan_benchmark(&light);

    let max_pen = terrain_contacts
        .iter()
        .map(|t| t.rapier_solver_penetration_m)
        .fold(0.0_f32, f32::max);
    let max_step_err = step_responses
        .iter()
        .map(|r| r.rapier_final_abs_err_rad)
        .fold(0.0_f32, f32::max);

    let all_checks_passed = settle_light.stable
        && settle_heavy.stable
        && max_step_err < 0.02
        && max_pen < 0.010
        && height_scan_benchmark.overhang_beam_ignored
        && height_scan_benchmark.blind_mask_zeroed
        && height_scan_benchmark.under_half_ms_p99;

    let default_cfg = GooseWorldConfig::default();
    let report = Phase0BReport {
        phase: "phase0b_rapier_100hz_calibration",
        abi_version: 3,
        obs_dim: V3_OBS_DIM,
        physics_hz: 100.0,
        physics_dt_s: V3_PHYSICS_DT,
        policy_hz: 50.0,
        substeps_per_policy: V3_SUBSTEPS,
        implicit_kd: true,
        rapier_version: "0.35.3",
        mujoco_reference_version: "3.15.0",
        solver_iterations: default_cfg.num_solver_iterations,
        internal_pgs_iterations: default_cfg.num_internal_pgs_iterations,
        standing_settle: vec![settle_light, settle_heavy],
        joint_step_responses: step_responses,
        highlight_beak_and_ankle_roll: highlighted,
        terrain_contacts,
        height_scan_benchmark,
        recommended_mujoco_rapier_dr_ranges: CalibrationDrRecommendations {
            stiffness_kp_scale_range: [0.85, 1.15],
            damping_kd_scale_range: [0.80, 1.25],
            friction_mu_range: [0.25, 1.60],
            sole_penetration_range_m: [0.000_2, 0.005_0],
            physics_dt_range_s: [0.008, 0.012],
            notes: "Calibrated for 100 Hz implicit PD (`MotorModel::ForceBased` in Rapier 0.35.3 vs MuJoCo 3.15.0 `implicitfast` with `kd` in `dof_damping`). DR ranges absorb solver contact compliance, multi-point ramp/stair sole contact stiffness, and implicit actuator phase differences.",
        },
        all_checks_passed,
    };

    let output_path = parse_output_arg();
    let pretty = serde_json::to_string_pretty(&report).expect("serialize Phase 0B report");
    write_atomic_json(&output_path, &pretty).expect("write Phase 0B report JSON");
    println!(
        "Wrote {} (all_checks_passed={}, max_step_err={:.5} rad, max_pen={:.5} m, raycast_p99={:.4} ms)",
        output_path.display(),
        all_checks_passed,
        max_step_err,
        max_pen,
        report.height_scan_benchmark.p99_ms
    );
}
