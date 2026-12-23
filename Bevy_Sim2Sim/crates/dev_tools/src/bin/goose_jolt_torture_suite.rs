//! Headless C++ Jolt 5.6.0 (200 Hz) Torture Benchmark for Goose V3 4-Skill ONNX Policies.
//!
//! Suites:
//! - Suite A: Folded-leg random falls (flat rigid, 15 deg slope, 8-12 cm step edge, soft-soil trench/berm)
//! - Suite B: 12-16 deg ramp ascent + plateau + descent (light & heavy)
//! - Suite C: 4-step 8-11 cm stairs up + landing + down (light & heavy)
//! - Suite D: 15 cm & 20 cm gap crossing, perceptive vs blind A/B (light & heavy)
//! - Suite E: Flat W big-stride & Shift+W sprint-brake regression (light & heavy)
//!
//! Flags:
//! - `--quick`: 20 falls (5/surface) + 2 trials/terrain
//! - `--out <path>`: JSON output path (default `Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/infra/jolt_torture_suite_report.json`)
//! - `--report-only`: exit 0 even when baseline policy gates fail

use std::env;
use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use jolt_physics_minigame::{
    GooseJoltConfig, GooseJoltRuntime, GooseSpawnSpec, JoltBodyDesc, JoltHeightFieldConfig,
    JoltMotionType, JoltObjectLayer, JoltShape, JoltSoilGridConfig, check_jolt_abi,
};
use robot_minigame::goose::{
    GooseBundle, GooseV3PolicyRegistry, GooseVariant, V3_DEFAULT_JOINTS,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N, V3_NUM_JOINTS, V3GaitState, V3PolicySlot, V3SafetyConfig,
    V3StepOptions, default_handoff_bundle_root, find_default_ort_dylib,
    find_default_v3_artifacts_root, inspect_artifact_spec,
};
use serde::Serialize;

const POLICY_HZ: usize = 50;
const POLICY_DT: f32 = 0.02;
const SUITE_A_TICKS: usize = 750; // 15.0 s (real standup -> unfold -> locomotion handoff)
const SUITE_A_SETTLE_SUBSTEPS: usize = 120; // 0.6 s @ 200 Hz
const SUITE_A_UPRIGHT_HOLD_TICKS: usize = 50; // 1.0 s
const SUITE_A_STALL_TICKS: usize = 200; // 4.0 s
const SEED_BASE: u64 = 0x5A1_1AB5_2026_1220;

// Dirt/topsoil bearing parameters matching `soil_sim_minigame::materials`.
const DIRT_BEARING_PA: f32 = 410_000.0;
const DIRT_STIFFNESS_PA_PER_M: f32 = 4_100_000.0;
const DIRT_DAMPING_PA_S_PER_M: f32 = 200_000.0;
const LOOSE_BEARING_PA: f32 = 250_000.0;
const LOOSE_STIFFNESS_PA_PER_M: f32 = 2_500_000.0;
const LOOSE_DAMPING_PA_S_PER_M: f32 = 150_000.0;

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[derive(Serialize)]
struct SuiteAFallTrial {
    surface: &'static str,
    pose_kind: &'static str,
    trial_idx: usize,
    initial_fallen_up_z: f32,
    peak_up_z: f32,
    end_up_z: f32,
    end_com_h_m: f32,
    recovered: bool,
    first_attempt_recovery: bool,
    stuck_deadlock: bool,
    recovery_time_s: Option<f32>,
    max_standup_retry_count: u32,
    saw_unstick_reflex: bool,
    max_low_stall_s: f32,
    handoff_to_loco: bool,
    post_handoff_refalls: u32,
    post_handoff_min_up_z: f32,
    all_finite: bool,
}

#[derive(Serialize)]
struct SuiteASurfaceSummary {
    surface: &'static str,
    count: usize,
    total_recovery_rate: f32,
    first_attempt_recovery_rate: f32,
    stuck_deadlock_rate: f32,
    post_handoff_refall_rate: f32,
    post_handoff_loop_rate: f32,
    median_recovery_s: Option<f32>,
}

#[derive(Serialize)]
struct SuiteASummary {
    total_falls: usize,
    total_recovery_rate: f32,
    first_attempt_recovery_rate: f32,
    stuck_deadlock_rate: f32,
    post_handoff_refall_rate: f32,
    post_handoff_loop_rate: f32,
    flat_rigid_refalls: usize,
    median_recovery_s: Option<f32>,
    by_surface: Vec<SuiteASurfaceSummary>,
    trials: Vec<SuiteAFallTrial>,
}

#[derive(Serialize)]
struct SuiteBRampTrial {
    variant: &'static str,
    trial_idx: usize,
    angle_deg: f32,
    crest_m: f32,
    max_x_m: f64,
    max_y_m: f64,
    min_up_z: f32,
    end_up_z: f32,
    reached_plateau: bool,
    completed: bool,
    passed: bool,
}

#[derive(Serialize)]
struct SuiteBSummary {
    count: usize,
    pass_rate: f32,
    light_pass_rate: f32,
    heavy_pass_rate: f32,
    trials: Vec<SuiteBRampTrial>,
}

#[derive(Serialize)]
struct SuiteCStairTrial {
    variant: &'static str,
    trial_idx: usize,
    riser_scale: f32,
    top_y_m: f32,
    max_x_m: f64,
    max_y_m: f64,
    min_up_z: f32,
    end_up_z: f32,
    reached_top: bool,
    completed: bool,
    passed: bool,
}

#[derive(Serialize)]
struct SuiteCSummary {
    count: usize,
    pass_rate: f32,
    light_pass_rate: f32,
    heavy_pass_rate: f32,
    trials: Vec<SuiteCStairTrial>,
}

#[derive(Serialize)]
struct SuiteDGapTrial {
    variant: &'static str,
    perception: &'static str,
    gap_m: f32,
    trial_idx: usize,
    end_x_m: f64,
    min_root_y_m: f64,
    min_up_z: f32,
    end_up_z: f32,
    crossed: bool,
    passed: bool,
}

#[derive(Serialize)]
struct SuiteDSummary {
    count: usize,
    perceptive_pass_rate: f32,
    blind_pass_rate: f32,
    trials: Vec<SuiteDGapTrial>,
}

#[derive(Serialize)]
struct SuiteEWalkMetric {
    variant: &'static str,
    forward_travel_m: f64,
    forward_speed_mps: f32,
    step_events: u32,
    cadence_hz: f32,
    stride_length_m: f32,
    min_up_z: f32,
    end_up_z: f32,
    passed: bool,
}

#[derive(Serialize)]
struct SuiteESprintBrakeMetric {
    variant: &'static str,
    mean_sprint_speed_mps: f32,
    peak_speed_mps: f32,
    entered_run: bool,
    entered_run_decel_cyclic: bool,
    min_up_z: f32,
    end_up_z: f32,
    end_speed_mps: f32,
    passed: bool,
}

#[derive(Serialize)]
struct SuiteESummary {
    walk: Vec<SuiteEWalkMetric>,
    sprint_brake: Vec<SuiteESprintBrakeMetric>,
    all_passed: bool,
}

#[derive(Serialize)]
struct TortureSuiteReport {
    schema: &'static str,
    mode: &'static str,
    seed: u64,
    manifest_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    standup_onnx_override: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    locomotion_onnx_override: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    run_onnx_override: Option<String>,
    standup_sha256: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    suite_a_only: bool,
    patch_flags_hex: String,
    physics_hz: u32,
    policy_hz: u32,
    ort_dylib: String,
    suite_a_folded_falls: SuiteASummary,
    suite_b_ramps: SuiteBSummary,
    suite_c_stairs: SuiteCSummary,
    suite_d_gaps_ab: SuiteDSummary,
    suite_e_flat_regression: SuiteESummary,
    hard_gates_passed: bool,
}

struct CliArgs {
    quick: bool,
    report_only: bool,
    suite_a_only: bool,
    out_path: Option<PathBuf>,
    standup_onnx: Option<PathBuf>,
    locomotion_onnx: Option<PathBuf>,
    run_onnx: Option<PathBuf>,
}

fn parse_args() -> CliArgs {
    let mut quick = false;
    let mut report_only = false;
    let mut suite_a_only = false;
    let mut out_path = None;
    let mut standup_onnx = None;
    let mut locomotion_onnx = None;
    let mut run_onnx = None;
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--quick" => quick = true,
            "--report-only" => report_only = true,
            "--suite-a-only" => suite_a_only = true,
            "--out" => {
                if let Some(p) = it.next() {
                    out_path = Some(PathBuf::from(p));
                }
            }
            "--standup-onnx" => {
                if let Some(p) = it.next() {
                    standup_onnx = Some(PathBuf::from(p));
                } else {
                    panic!("--standup-onnx requires a path argument");
                }
            }
            "--locomotion-onnx" => {
                if let Some(p) = it.next() {
                    locomotion_onnx = Some(PathBuf::from(p));
                } else {
                    panic!("--locomotion-onnx requires a path argument");
                }
            }
            "--run-onnx" => {
                if let Some(p) = it.next() {
                    run_onnx = Some(PathBuf::from(p));
                } else {
                    panic!("--run-onnx requires a path argument");
                }
            }
            other => {
                eprintln!("warning: ignoring unrecognized argument `{other}`");
            }
        }
    }
    CliArgs {
        quick,
        report_only,
        suite_a_only,
        out_path,
        standup_onnx,
        locomotion_onnx,
        run_onnx,
    }
}

fn apply_skill_override(registry: &mut GooseV3PolicyRegistry, slot: &str, path: &Path) {
    assert!(
        path.is_file(),
        "override ONNX for slot '{slot}' not found: {}",
        path.display()
    );
    let mut spec = inspect_artifact_spec(slot, path)
        .unwrap_or_else(|e| panic!("failed to inspect override ONNX {}: {e}", path.display()));
    spec.source = format!("cli_override:{slot}");
    spec.status = "candidate".to_owned();
    // Update BOTH the map entry (`registry.get()` checks `skills` first!) and the named field.
    registry.skills.insert(slot.to_owned(), spec.clone());
    match slot {
        "standup" => registry.standup = Some(spec),
        "locomotion" => registry.locomotion = Some(spec),
        "run" => registry.run = Some(spec),
        _ => {}
    }
}

fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let half = 0.5 * angle_rad;
    let s = half.sin() / n.max(1.0e-8);
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn wedge_hull_verts(x0: f32, x1: f32, y0: f32, y1: f32, z_center: f32, width: f32) -> Vec<f32> {
    let z0 = z_center - 0.5 * width;
    let z1 = z_center + 0.5 * width;
    if y1 >= y0 {
        vec![
            x0, 0.0, z0, x1, 0.0, z0, x1, 0.0, z1, x0, 0.0, z1, x1, y1, z0, x1, y1, z1,
        ]
    } else {
        vec![
            x0, 0.0, z0, x1, 0.0, z0, x1, 0.0, z1, x0, 0.0, z1, x0, y0, z0, x0, y0, z1,
        ]
    }
}

fn add_static_box(
    rt: &mut GooseJoltRuntime,
    center: [f64; 3],
    half_extents: [f32; 3],
    rot: [f32; 4],
    friction: f32,
) {
    let shape = JoltShape::new_box(half_extents, 0.002).expect("static box shape");
    rt.world
        .create_body(&JoltBodyDesc {
            shape: Some(shape),
            pos: center,
            rot,
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::StaticFloor,
            friction,
            ..JoltBodyDesc::default()
        })
        .expect("static box body");
}

fn add_static_wedge(
    rt: &mut GooseJoltRuntime,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z_center: f32,
    width: f32,
    friction: f32,
) {
    let verts = wedge_hull_verts(x0, x1, y0, y1, z_center, width);
    let shape = JoltShape::new_convex_hull(&verts, 0.002).expect("wedge hull");
    rt.world
        .create_body(&JoltBodyDesc {
            shape: Some(shape),
            pos: [0.0, 0.0, 0.0],
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::StaticFloor,
            friction,
            ..JoltBodyDesc::default()
        })
        .expect("wedge body");
}

fn new_bare_runtime(
    bundle: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
    spawn: GooseSpawnSpec,
    auto_standup: bool,
) -> GooseJoltRuntime {
    GooseJoltRuntime::from_bundle_and_registry_with_spawn(
        bundle,
        registry,
        Some(ort_path),
        V3SafetyConfig::default(),
        GooseJoltConfig::default(),
        spawn,
        auto_standup,
        true,
        true,
    )
    .expect("build GooseJoltRuntime")
}

fn trench_berm_height(wx: f32) -> f32 {
    let trench = -0.14 * (-((wx + 0.15) / 0.48).powi(2)).exp();
    let berm = 0.16 * (-((wx - 0.72) / 0.42).powi(2)).exp();
    trench + berm
}

fn attach_soft_soil_trench_berm(rt: &mut GooseJoltRuntime) {
    const N: usize = 64; // multiple of block_size 4
    const CELL: f32 = 0.125;
    const ORIGIN: f32 = -0.5 * (N as f32) * CELL; // -4.0 m
    let mut samples = vec![0.0_f32; N * N];
    let mut max_p = vec![DIRT_BEARING_PA; N * N];
    let mut stiff = vec![DIRT_STIFFNESS_PA_PER_M; N * N];
    let mut damp = vec![DIRT_DAMPING_PA_S_PER_M; N * N];
    for iz in 0..N {
        for ix in 0..N {
            let wx = ORIGIN + (ix as f32 + 0.5) * CELL;
            let h = trench_berm_height(wx);
            let idx = iz * N + ix;
            samples[idx] = h;
            if wx > -0.9 && wx < 1.35 {
                max_p[idx] = LOOSE_BEARING_PA;
                stiff[idx] = LOOSE_STIFFNESS_PA_PER_M;
                damp[idx] = LOOSE_DAMPING_PA_S_PER_M;
            }
        }
    }
    let hf = JoltShape::new_heightfield(&JoltHeightFieldConfig {
        samples,
        sample_count: N as u32,
        offset: [ORIGIN + 0.5 * CELL, 0.0, ORIGIN + 0.5 * CELL],
        scale: [CELL, 1.0, CELL],
        min_height_value: -2.0,
        max_height_value: 2.0,
        block_size: 4,
        bits_per_sample: 16,
        active_edge_cos_angle: 0.996_195,
    })
    .expect("soft-soil heightfield");
    let body_id = rt
        .world
        .create_body(&JoltBodyDesc {
            shape: Some(hf),
            pos: [0.0, 0.0, 0.0],
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::DynamicTerrain,
            friction: 0.72,
            ..JoltBodyDesc::default()
        })
        .expect("soft-soil body");
    rt.world
        .set_soil_grid(&JoltSoilGridConfig {
            terrain_body_id: Some(body_id),
            origin_x: f64::from(ORIGIN),
            origin_z: f64::from(ORIGIN),
            cell_size: CELL,
            cells_x: N as u32,
            cells_z: N as u32,
            max_pressure_pa: Some(max_p),
            stiffness_pa_per_m: Some(stiff),
            damping_pa_s_per_m: Some(damp),
            default_max_pressure_pa: DIRT_BEARING_PA,
            default_stiffness_pa_per_m: DIRT_STIFFNESS_PA_PER_M,
            default_damping_pa_s_per_m: DIRT_DAMPING_PA_S_PER_M,
            default_footprint_area_m2: 0.015,
        })
        .expect("attach soil grid");
}

fn median_opt(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let mid = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    })
}

fn random_folded_qpos(rng: &mut Rng) -> [f32; V3_NUM_JOINTS] {
    let mut q = [0.0_f32; V3_NUM_JOINTS];
    // Folded hips (+/- [2.0, 2.8] rad) & knees (+/- [1.4, 2.0] rad) strictly within ROM.
    q[8] = -rng.range_f32(2.0, 2.8); // right_hip_pitch: [-2.85, 1.20]
    q[9] = rng.range_f32(1.4, 2.0); // right_knee_pitch: [0.00, 1.99]
    q[14] = rng.range_f32(2.0, 2.8); // left_hip_pitch: [-1.20, 2.85]
    q[15] = -rng.range_f32(1.4, 2.0); // left_knee_pitch: [-1.99, 0.00]
    // Subtle random ankle/hip roll & neck jitter.
    q[7] = rng.range_f32(-0.15, 0.30);
    q[13] = rng.range_f32(-0.30, 0.15);
    q[10] = rng.range_f32(-0.45, 0.45);
    q[16] = rng.range_f32(-0.45, 0.45);
    q[1] = rng.range_f32(-0.30, 0.50);
    q[3] = rng.range_f32(-0.60, 0.30);
    for (j, val) in q.iter_mut().enumerate() {
        let [lo, hi] = V3_DEFAULT_JOINTS[j].hard_range;
        *val = val.clamp(lo, hi);
    }
    q
}

fn random_fallen_rot(rng: &mut Rng, idx: usize) -> (&'static str, [f32; 4]) {
    let yaw = quat_from_axis_angle([0.0, 1.0, 0.0], rng.range_f32(-PI, PI));
    let (label, local_rot) = match idx % 4 {
        0 => {
            let p = quat_from_axis_angle([0.0, 0.0, 1.0], rng.range_f32(98.0, 122.0).to_radians());
            let r = quat_from_axis_angle([1.0, 0.0, 0.0], rng.range_f32(-18.0, 18.0).to_radians());
            ("supine", quat_mul(p, r))
        }
        1 => {
            let p = quat_from_axis_angle([0.0, 0.0, 1.0], rng.range_f32(-102.0, -78.0).to_radians());
            let r = quat_from_axis_angle([1.0, 0.0, 0.0], rng.range_f32(-18.0, 18.0).to_radians());
            ("prone", quat_mul(p, r))
        }
        2 => {
            let r = quat_from_axis_angle([1.0, 0.0, 0.0], rng.range_f32(78.0, 102.0).to_radians());
            let p = quat_from_axis_angle([0.0, 0.0, 1.0], rng.range_f32(-18.0, 18.0).to_radians());
            ("left_side", quat_mul(r, p))
        }
        _ => {
            let r = quat_from_axis_angle([1.0, 0.0, 0.0], rng.range_f32(-102.0, -78.0).to_radians());
            let p = quat_from_axis_angle([0.0, 0.0, 1.0], rng.range_f32(-18.0, 18.0).to_radians());
            ("right_side", quat_mul(r, p))
        }
    };
    (label, quat_mul(yaw, local_rot))
}

// ============================================================================
// Suite A: Folded-Leg Random Falls
// ============================================================================
fn run_suite_a(
    light: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
    per_surface: usize,
    rng: &mut Rng,
) -> SuiteASummary {
    let surfaces = [
        "flat_rigid",
        "slope_15deg",
        "step_edge_8_12cm",
        "soft_soil_trench_berm",
    ];
    let mut trials = Vec::with_capacity(surfaces.len() * per_surface);
    let mut by_surface = Vec::with_capacity(surfaces.len());

    for &surface in &surfaces {
        let mut surf_trials_rec = 0_usize;
        let mut surf_trials_first = 0_usize;
        let mut surf_trials_dead = 0_usize;
        let mut surf_trials_refall = 0_usize;
        let mut surf_trials_loop = 0_usize;
        let mut surf_rec_times = Vec::new();

        for i in 0..per_surface {
            let (pose_kind, rot) = random_fallen_rot(rng, i);
            let q_init = random_folded_qpos(rng);
            let step_h = rng.range_f32(0.08, 0.12);
            let spawn_xz = match surface {
                "soft_soil_trench_berm" => [rng.range_f32(-0.35, 0.70), rng.range_f32(-0.5, 0.5)],
                "step_edge_8_12cm" => [rng.range_f32(-0.12, 0.12), rng.range_f32(-0.3, 0.3)],
                _ => [0.0, 0.0],
            };
            let local_max_y = match surface {
                "flat_rigid" => 0.0_f64,
                "slope_15deg" => {
                    let s = 15.0_f64.to_radians().tan();
                    (spawn_xz[0] as f64 + 0.45) * s
                }
                "step_edge_8_12cm" => f64::from(step_h),
                "soft_soil_trench_berm" => {
                    let mut m = f32::NEG_INFINITY;
                    for dx in [-0.45_f32, -0.2, 0.0, 0.2, 0.45] {
                        m = m.max(trench_berm_height(spawn_xz[0] + dx));
                    }
                    f64::from(m.max(0.0))
                }
                _ => 0.0,
            };
            let spawn = GooseSpawnSpec {
                root_offset_engine: [spawn_xz[0] as f64, local_max_y + 0.48, spawn_xz[1] as f64],
                root_rot_engine: rot,
                initial_qpos: q_init,
                initial_targets: q_init,
                ..GooseSpawnSpec::default()
            };
            let mut rt = new_bare_runtime(light, registry, ort_path, spawn, true);
            match surface {
                "flat_rigid" => {
                    rt.add_flat_ground(-0.001, 40.0, 0.72).expect("flat floor");
                }
                "slope_15deg" => {
                    let ang = 15.0_f32.to_radians();
                    let tilt = quat_from_axis_angle([0.0, 0.0, 1.0], ang);
                    add_static_box(
                        &mut rt,
                        [0.5 * ang.sin() as f64, -0.5 * ang.cos() as f64, 0.0],
                        [6.0, 0.5, 6.0],
                        tilt,
                        0.78,
                    );
                }
                "step_edge_8_12cm" => {
                    rt.add_flat_ground(-0.001, 40.0, 0.72).expect("flat floor");
                    add_static_box(
                        &mut rt,
                        [2.0, f64::from(step_h) * 0.5, 0.0],
                        [2.0, step_h * 0.5, 4.0],
                        [0.0, 0.0, 0.0, 1.0],
                        0.74,
                    );
                }
                "soft_soil_trench_berm" => {
                    attach_soft_soil_trench_berm(&mut rt);
                }
                _ => unreachable!(),
            }
            rt.world.optimize_broadphase();

            rt.articulation.set_joint_targets(&q_init).expect("settle hold");
            for _ in 0..SUITE_A_SETTLE_SUBSTEPS {
                rt.world.step(0.005, 1).expect("fall settle");
            }
            let (_, _, _, f_fallen) = rt.collect_sensors(1.0).expect("fallen sensors");
            let init_up_z = f_fallen.up_z;

            rt.controller.trigger_standup();
            let mut peak_up_z = init_up_z;
            let mut end_up_z = init_up_z;
            let mut end_com_h = f_fallen.com_height_m;
            let mut ever_085 = false;
            let mut upright_streak = 0_usize;
            let mut recovery_time_s: Option<f32> = None;
            let mut low_streak = 0_usize;
            let mut max_low_streak = 0_usize;
            let mut max_retry = 0_u32;
            let mut saw_unstick = false;
            let mut all_finite = true;
            let mut prev_slot = V3PolicySlot::Standup;
            let mut handoff_tick: Option<usize> = None;
            let mut handoff_to_loco = false;
            let mut post_handoff_refalls = 0_u32;
            let mut post_handoff_min_up_z = 1.0_f32;
            let mut refall_latched = false;
            let walk_after_handoff = surface == "flat_rigid";
            let require_handoff = matches!(surface, "flat_rigid" | "step_edge_8_12cm");

            for tick in 0..SUITE_A_TICKS {
                let vx_cmd = match handoff_tick {
                    Some(ht) if walk_after_handoff && tick.saturating_sub(ht) >= 150 => 0.42,
                    _ => 0.0,
                };
                let res = rt
                    .step_velocity_3c(
                        1.0,
                        vx_cmd,
                        0.0,
                        0.0,
                        None,
                        [0.0; 6],
                        None,
                        None,
                        V3StepOptions::default(),
                    )
                    .expect("standup handoff step");
                let up = res.body_frame.up_z;
                let cur_slot = res.telemetry.active_policy;
                if !handoff_to_loco
                    && prev_slot == V3PolicySlot::Standup
                    && cur_slot != V3PolicySlot::Standup
                    && !res.telemetry.auto_standup_active
                {
                    handoff_to_loco = true;
                    handoff_tick = Some(tick);
                }
                if handoff_to_loco {
                    post_handoff_min_up_z = post_handoff_min_up_z.min(up);
                    let re_entered_standup =
                        prev_slot != V3PolicySlot::Standup && cur_slot == V3PolicySlot::Standup;
                    let fell_low = up < 0.65;
                    if (re_entered_standup || fell_low) && !refall_latched {
                        post_handoff_refalls = post_handoff_refalls.saturating_add(1);
                        refall_latched = true;
                    } else if cur_slot != V3PolicySlot::Standup && up >= 0.85 {
                        refall_latched = false;
                    }
                }
                prev_slot = cur_slot;
                peak_up_z = peak_up_z.max(up);
                end_up_z = up;
                end_com_h = res.body_frame.com_height_m;
                max_retry = max_retry.max(res.telemetry.standup_retry_count);
                saw_unstick |= res.telemetry.unstick_reflex_active;
                if !res.targets.iter().all(|v| v.is_finite())
                    || !res.body_frame.root_pos_engine.iter().all(|v| v.is_finite())
                {
                    all_finite = false;
                }
                if up >= 0.85 {
                    ever_085 = true;
                    upright_streak += 1;
                    if upright_streak == SUITE_A_UPRIGHT_HOLD_TICKS && recovery_time_s.is_none() {
                        recovery_time_s = Some(((tick + 1) as f32) * POLICY_DT);
                    }
                } else {
                    upright_streak = 0;
                }
                if up < 0.50 {
                    low_streak += 1;
                    max_low_streak = max_low_streak.max(low_streak);
                } else {
                    low_streak = 0;
                }
            }

            let recovered = recovery_time_s.is_some()
                && (!require_handoff || handoff_to_loco)
                && end_up_z >= 0.85
                && post_handoff_refalls <= 1;
            let first_attempt_recovery =
                recovered && max_retry == 0 && !saw_unstick && post_handoff_refalls == 0;
            let stuck_deadlock =
                !ever_085 && max_low_streak > SUITE_A_STALL_TICKS && !saw_unstick;
            if recovered {
                surf_trials_rec += 1;
                if let Some(t) = recovery_time_s {
                    surf_rec_times.push(t);
                }
            }
            if first_attempt_recovery {
                surf_trials_first += 1;
            }
            if stuck_deadlock {
                surf_trials_dead += 1;
            }
            if post_handoff_refalls > 0 {
                surf_trials_refall += 1;
            }
            if post_handoff_refalls >= 2 {
                surf_trials_loop += 1;
            }
            trials.push(SuiteAFallTrial {
                surface,
                pose_kind,
                trial_idx: i,
                initial_fallen_up_z: init_up_z,
                peak_up_z,
                end_up_z,
                end_com_h_m: end_com_h,
                recovered,
                first_attempt_recovery,
                stuck_deadlock,
                recovery_time_s,
                max_standup_retry_count: max_retry,
                saw_unstick_reflex: saw_unstick,
                max_low_stall_s: (max_low_streak as f32) * POLICY_DT,
                handoff_to_loco,
                post_handoff_refalls,
                post_handoff_min_up_z,
                all_finite,
            });
        }

        let denom = per_surface.max(1) as f32;
        let s_sum = SuiteASurfaceSummary {
            surface,
            count: per_surface,
            total_recovery_rate: surf_trials_rec as f32 / denom,
            first_attempt_recovery_rate: surf_trials_first as f32 / denom,
            stuck_deadlock_rate: surf_trials_dead as f32 / denom,
            post_handoff_refall_rate: surf_trials_refall as f32 / denom,
            post_handoff_loop_rate: surf_trials_loop as f32 / denom,
            median_recovery_s: median_opt(&mut surf_rec_times),
        };
        println!(
            "  [SuiteA {:21}] rec={:.0}% first={:.0}% dead={:.0}% refall={:.0}% loop={:.0}% med_t={:?}",
            s_sum.surface,
            s_sum.total_recovery_rate * 100.0,
            s_sum.first_attempt_recovery_rate * 100.0,
            s_sum.stuck_deadlock_rate * 100.0,
            s_sum.post_handoff_refall_rate * 100.0,
            s_sum.post_handoff_loop_rate * 100.0,
            s_sum.median_recovery_s,
        );
        by_surface.push(s_sum);
    }

    let total = trials.len().max(1) as f32;
    let rec_cnt = trials.iter().filter(|t| t.recovered).count();
    let first_cnt = trials.iter().filter(|t| t.first_attempt_recovery).count();
    let dead_cnt = trials.iter().filter(|t| t.stuck_deadlock).count();
    let refall_cnt = trials.iter().filter(|t| t.post_handoff_refalls > 0).count();
    let loop_cnt = trials.iter().filter(|t| t.post_handoff_refalls >= 2).count();
    let flat_rigid_refalls = trials
        .iter()
        .filter(|t| t.surface == "flat_rigid" && t.post_handoff_refalls > 0)
        .count();
    let mut all_rec_t: Vec<f32> = trials.iter().filter_map(|t| t.recovery_time_s).collect();
    SuiteASummary {
        total_falls: trials.len(),
        total_recovery_rate: rec_cnt as f32 / total,
        first_attempt_recovery_rate: first_cnt as f32 / total,
        stuck_deadlock_rate: dead_cnt as f32 / total,
        post_handoff_refall_rate: refall_cnt as f32 / total,
        post_handoff_loop_rate: loop_cnt as f32 / total,
        flat_rigid_refalls,
        median_recovery_s: median_opt(&mut all_rec_t),
        by_surface,
        trials,
    }
}

// ============================================================================
// Suite B: 12-16 deg Ramp Ascent + Plateau + Descent
// ============================================================================
fn run_suite_b(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
    trials_per_variant: usize,
) -> SuiteBSummary {
    let angles_full = [12.0_f32, 13.0, 14.0, 15.0, 16.0];
    let angles_quick = [12.0_f32, 15.0];
    let angles: &[f32] = if trials_per_variant <= 2 {
        &angles_quick
    } else {
        &angles_full
    };
    let mut trials = Vec::new();
    for (variant, bundle) in [("light", light), ("heavy", heavy)] {
        for i in 0..trials_per_variant {
            let angle_deg = angles[i % angles.len()];
            let span_x = 2.6_f32;
            let plateau_len = 2.2_f32;
            let crest = span_x * angle_deg.to_radians().tan();
            let x_start = 1.4_f32;
            let x_p0 = x_start + span_x;
            let x_p1 = x_p0 + plateau_len;
            let x_end = x_p1 + span_x;

            let mut rt = new_bare_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
            rt.add_flat_ground(-0.001, 40.0, 0.72).expect("flat floor");
            add_static_wedge(&mut rt, x_start, x_p0, 0.0, crest, 0.0, 2.4, 0.78);
            add_static_box(
                &mut rt,
                [f64::from(0.5 * (x_p0 + x_p1)), f64::from(0.5 * crest), 0.0],
                [0.5 * plateau_len, 0.5 * crest, 1.2],
                [0.0, 0.0, 0.0, 1.0],
                0.78,
            );
            add_static_wedge(&mut rt, x_p1, x_end, crest, 0.0, 0.0, 2.4, 0.78);
            rt.world.optimize_broadphase();

            for _ in 0..25 {
                let _ = rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default());
            }
            let mut max_x = 0.0_f64;
            let mut max_y = 0.0_f64;
            let mut max_upright_y = 0.0_f64;
            let mut min_up = 1.0_f32;
            let mut end_up = 1.0_f32;
            for _ in 0..1500 {
                // 30 s @ 50 Hz (9.4 m ramp+plateau+descent arc at cmd vx=0.45 m/s requires >=21 s ideal)
                let res = rt
                    .step_velocity_3c(1.0, 0.45, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                    .expect("ramp step");
                let p = res.body_frame.root_pos_engine;
                max_x = max_x.max(p[0]);
                max_y = max_y.max(p[1]);
                if res.body_frame.up_z >= 0.70 {
                    max_upright_y = max_upright_y.max(p[1]);
                }
                min_up = min_up.min(res.body_frame.up_z);
                end_up = res.body_frame.up_z;
                if end_up < 0.45 || p[0] >= f64::from(x_end + 0.6) {
                    break;
                }
            }
            // Note: robot.xml `torso` origin sits at ~0.0 m above the ground when standing upright.
            let reached_plateau = max_upright_y >= f64::from(crest - 0.08);
            let completed = max_x >= f64::from(x_end + 0.40);
            let passed = reached_plateau && completed && min_up >= 0.70 && end_up >= 0.85;
            println!(
                "  [SuiteB {:5} {:4.1}deg] max_x={:.2}/{:.2}m max_y={:.2}m min_up={:.3} -> {}",
                variant,
                angle_deg,
                max_x,
                x_end + 0.4,
                max_y,
                min_up,
                if passed { "PASS" } else { "FAIL" }
            );
            trials.push(SuiteBRampTrial {
                variant,
                trial_idx: i,
                angle_deg,
                crest_m: crest,
                max_x_m: max_x,
                max_y_m: max_y,
                min_up_z: min_up,
                end_up_z: end_up,
                reached_plateau,
                completed,
                passed,
            });
        }
    }
    let cnt = trials.len().max(1) as f32;
    let light_t: Vec<_> = trials.iter().filter(|t| t.variant == "light").collect();
    let heavy_t: Vec<_> = trials.iter().filter(|t| t.variant == "heavy").collect();
    SuiteBSummary {
        count: trials.len(),
        pass_rate: trials.iter().filter(|t| t.passed).count() as f32 / cnt,
        light_pass_rate: light_t.iter().filter(|t| t.passed).count() as f32 / light_t.len().max(1) as f32,
        heavy_pass_rate: heavy_t.iter().filter(|t| t.passed).count() as f32 / heavy_t.len().max(1) as f32,
        trials,
    }
}

// ============================================================================
// Suite C: 4-Step 8-11 cm Stairs Up + Landing + Down
// ============================================================================
fn run_suite_c(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
    trials_per_variant: usize,
) -> SuiteCSummary {
    let mut trials = Vec::new();
    for (variant, bundle) in [("light", light), ("heavy", heavy)] {
        for i in 0..trials_per_variant {
            let riser_scale = 0.92 + 0.04 * (i as f32);
            let risers = [0.08 * riser_scale, 0.09 * riser_scale, 0.10 * riser_scale, 0.11 * riser_scale];
            let h1 = risers[0];
            let h2 = h1 + risers[1];
            let h3 = h2 + risers[2];
            let h4 = h3 + risers[3];
            let tread = 0.36_f32;
            let landing = 1.80_f32;
            let x0 = 1.40_f32;
            let x_end = x0 + 6.0 * tread + landing;

            let mut rt = new_bare_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
            rt.add_flat_ground(-0.001, 40.0, 0.72).expect("flat floor");
            let slices = [
                (x0, x0 + tread, h1),
                (x0 + tread, x0 + 2.0 * tread, h2),
                (x0 + 2.0 * tread, x0 + 3.0 * tread, h3),
                (x0 + 3.0 * tread, x0 + 3.0 * tread + landing, h4),
                (x0 + 3.0 * tread + landing, x0 + 4.0 * tread + landing, h3),
                (x0 + 4.0 * tread + landing, x0 + 5.0 * tread + landing, h2),
                (x0 + 5.0 * tread + landing, x_end, h1),
            ];
            for (sx0, sx1, h) in slices {
                add_static_box(
                    &mut rt,
                    [f64::from(0.5 * (sx0 + sx1)), f64::from(0.5 * h), 0.0],
                    [0.5 * (sx1 - sx0), 0.5 * h, 1.1],
                    [0.0, 0.0, 0.0, 1.0],
                    0.74,
                );
            }
            rt.world.optimize_broadphase();

            for _ in 0..25 {
                let _ = rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default());
            }
            let mut max_x = 0.0_f64;
            let mut max_y = 0.0_f64;
            let mut max_upright_y = 0.0_f64;
            let mut min_up = 1.0_f32;
            let mut end_up = 1.0_f32;
            for _ in 0..900 {
                let res = rt
                    .step_velocity_3c(1.0, 0.42, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                    .expect("stair step");
                let p = res.body_frame.root_pos_engine;
                max_x = max_x.max(p[0]);
                max_y = max_y.max(p[1]);
                if res.body_frame.up_z >= 0.65 {
                    max_upright_y = max_upright_y.max(p[1]);
                }
                min_up = min_up.min(res.body_frame.up_z);
                end_up = res.body_frame.up_z;
                if end_up < 0.45 || p[0] >= f64::from(x_end + 0.6) {
                    break;
                }
            }
            // Note: robot.xml `torso` origin sits at ~0.0 m above the ground when standing upright.
            let reached_top = max_upright_y >= f64::from(h4 - 0.08);
            let completed = max_x >= f64::from(x_end + 0.40);
            let passed = reached_top && completed && min_up >= 0.65 && end_up >= 0.85;
            println!(
                "  [SuiteC {:5} x{:.2}] max_x={:.2}/{:.2}m max_y={:.2}m min_up={:.3} -> {}",
                variant,
                riser_scale,
                max_x,
                x_end + 0.4,
                max_y,
                min_up,
                if passed { "PASS" } else { "FAIL" }
            );
            trials.push(SuiteCStairTrial {
                variant,
                trial_idx: i,
                riser_scale,
                top_y_m: h4,
                max_x_m: max_x,
                max_y_m: max_y,
                min_up_z: min_up,
                end_up_z: end_up,
                reached_top,
                completed,
                passed,
            });
        }
    }
    let cnt = trials.len().max(1) as f32;
    let light_t: Vec<_> = trials.iter().filter(|t| t.variant == "light").collect();
    let heavy_t: Vec<_> = trials.iter().filter(|t| t.variant == "heavy").collect();
    SuiteCSummary {
        count: trials.len(),
        pass_rate: trials.iter().filter(|t| t.passed).count() as f32 / cnt,
        light_pass_rate: light_t.iter().filter(|t| t.passed).count() as f32 / light_t.len().max(1) as f32,
        heavy_pass_rate: heavy_t.iter().filter(|t| t.passed).count() as f32 / heavy_t.len().max(1) as f32,
        trials,
    }
}

// ============================================================================
// Suite D: 15 cm & 20 cm Gap Crossing (Perceptive vs Blind A/B)
// ============================================================================
fn run_suite_d(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
    trials_per_variant: usize,
) -> SuiteDSummary {
    let mut trials = Vec::new();
    for (variant, bundle) in [("light", light), ("heavy", heavy)] {
        for (perception, extero) in [("perceptive", 1.0_f32), ("blind", 0.0_f32)] {
            for &gap_m in &[0.15_f32, 0.20_f32] {
                for i in 0..trials_per_variant {
                    let deck_h = 0.45_f32;
                    let gap_start = 0.85_f32 + 0.04 * (i as f32);
                    let gap_end = gap_start + gap_m;
                    let spawn = GooseSpawnSpec {
                        root_offset_engine: [0.0, f64::from(deck_h) + 0.005, 0.0],
                        ..GooseSpawnSpec::default()
                    };
                    let mut rt = new_bare_runtime(bundle, registry, ort_path, spawn, false);
                    rt.add_flat_ground(-0.001, 40.0, 0.72).expect("void floor");
                    // Slab 1: [-1.0, gap_start], top at deck_h.
                    add_static_box(
                        &mut rt,
                        [f64::from(0.5 * (gap_start - 1.0)), f64::from(0.5 * deck_h), 0.0],
                        [0.5 * (gap_start + 1.0), 0.5 * deck_h, 0.9],
                        [0.0, 0.0, 0.0, 1.0],
                        0.76,
                    );
                    // Slab 2: [gap_end, gap_end + 2.6], top at deck_h.
                    add_static_box(
                        &mut rt,
                        [f64::from(gap_end + 1.3), f64::from(0.5 * deck_h), 0.0],
                        [1.3, 0.5 * deck_h, 0.9],
                        [0.0, 0.0, 0.0, 1.0],
                        0.76,
                    );
                    rt.world.optimize_broadphase();

                    for _ in 0..25 {
                        let _ = rt.step_velocity_3c(extero, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default());
                    }
                    let mut end_x = 0.0_f64;
                    let mut min_y = f64::INFINITY;
                    let mut min_up = 1.0_f32;
                    let mut end_up = 1.0_f32;
                    for _ in 0..320 {
                        // 6.4 s @ 50 Hz
                        let res = rt
                            .step_velocity_3c(extero, 0.45, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                            .expect("gap step");
                        let p = res.body_frame.root_pos_engine;
                        end_x = p[0];
                        min_y = min_y.min(p[1]);
                        min_up = min_up.min(res.body_frame.up_z);
                        end_up = res.body_frame.up_z;
                        // robot.xml `torso` origin sits at ~deck_h (~0.45 m) when standing on deck; only break on true fall into void.
                        if end_up < 0.45 || p[1] < f64::from(deck_h - 0.25) || p[0] >= f64::from(gap_end + 0.65) {
                            break;
                        }
                    }
                    let crossed = end_x >= f64::from(gap_end + 0.35) && min_y >= f64::from(deck_h - 0.15);
                    let passed = crossed && min_up >= 0.65 && end_up >= 0.85;
                    trials.push(SuiteDGapTrial {
                        variant,
                        perception,
                        gap_m,
                        trial_idx: i,
                        end_x_m: end_x,
                        min_root_y_m: min_y,
                        min_up_z: min_up,
                        end_up_z: end_up,
                        crossed,
                        passed,
                    });
                }
            }
        }
    }
    let perc: Vec<_> = trials.iter().filter(|t| t.perception == "perceptive").collect();
    let blind: Vec<_> = trials.iter().filter(|t| t.perception == "blind").collect();
    let perc_rate = perc.iter().filter(|t| t.passed).count() as f32 / perc.len().max(1) as f32;
    let blind_rate = blind.iter().filter(|t| t.passed).count() as f32 / blind.len().max(1) as f32;
    println!(
        "  [SuiteD gaps A/B] perceptive={:.0}% ({}/{}) blind={:.0}% ({}/{})",
        perc_rate * 100.0,
        perc.iter().filter(|t| t.passed).count(),
        perc.len(),
        blind_rate * 100.0,
        blind.iter().filter(|t| t.passed).count(),
        blind.len(),
    );
    SuiteDSummary {
        count: trials.len(),
        perceptive_pass_rate: perc_rate,
        blind_pass_rate: blind_rate,
        trials,
    }
}

// ============================================================================
// Suite E: Flat W Big-Stride & Shift+W Sprint-Brake Regression
// ============================================================================
fn run_suite_e(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> SuiteESummary {
    let mut walk = Vec::new();
    let mut sprint_brake = Vec::new();

    for (variant, bundle) in [("light", light), ("heavy", heavy)] {
        // W big-stride walk (10.0 s)
        {
            let mut rt = new_bare_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
            rt.add_flat_ground(-0.001, 40.0, 0.72).expect("flat");
            for _ in 0..25 {
                let _ = rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default());
            }
            let x0 = rt.articulation.read_raw_state().expect("st0").root_pos[0];
            let mut min_up = 1.0_f32;
            let mut end_up = 1.0_f32;
            let mut end_x = x0;
            let mut prev_c = [false, false];
            let mut last_edge = [0_i32; 2];
            let mut step_events = 0_u32;
            let dur_ticks = 500_usize; // 10.0 s

            for tick in 0..dur_ticks {
                let res = rt
                    .step_velocity_3c(1.0, 0.45, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                    .expect("walk");
                end_x = res.body_frame.root_pos_engine[0];
                min_up = min_up.min(res.body_frame.up_z);
                end_up = res.body_frame.up_z;
                let forces = [res.body_frame.left_sole_force_n, res.body_frame.right_sole_force_n];
                for leg in 0..2 {
                    let c = forces[leg] > V3_FOOT_CONTACT_FORCE_THRESHOLD_N;
                    if c && !prev_c[leg] && (tick as i32 - last_edge[leg]) >= 6 {
                        step_events += 1;
                        last_edge[leg] = tick as i32;
                    }
                    prev_c[leg] = c;
                }
            }
            let fwd = end_x - x0;
            let dur_s = dur_ticks as f32 * POLICY_DT;
            let fwd_speed = (fwd as f32) / dur_s;
            let cadence_hz = step_events as f32 / dur_s;
            let stride_m = if step_events > 0 {
                (fwd as f32) / (step_events as f32)
            } else {
                0.0
            };
            let passed = min_up >= 0.90 && end_up >= 0.92 && fwd >= 2.5;
            println!(
                "  [SuiteE walk {:5}] fwd={:.2}m v={:.2}m/s cadence={:.2}Hz stride={:.3}m min_up={:.4} -> {}",
                variant,
                fwd,
                fwd_speed,
                cadence_hz,
                stride_m,
                min_up,
                if passed { "PASS" } else { "FAIL" }
            );
            walk.push(SuiteEWalkMetric {
                variant,
                forward_travel_m: fwd,
                forward_speed_mps: fwd_speed,
                step_events,
                cadence_hz,
                stride_length_m: stride_m,
                min_up_z: min_up,
                end_up_z: end_up,
                passed,
            });
        }

        // Shift+W sprint (4.2 s) + release W brake (2.5 s)
        {
            let mut rt = new_bare_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
            rt.add_flat_ground(-0.001, 40.0, 0.72).expect("flat");
            for _ in 0..25 {
                let _ = rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default());
            }
            let mut prev_x = rt.articulation.read_raw_state().expect("st0").root_pos[0];
            let mut entered_run = false;
            let mut entered_decel = false;
            let mut peak_v = 0.0_f32;
            let mut sum_v = 0.0_f64;
            let mut cnt_v = 0_usize;
            let mut min_up = 1.0_f32;
            let mut end_up = 1.0_f32;
            let mut end_v = 0.0_f32;

            for tick in 0..210 {
                let res = rt
                    .step_velocity_3c(
                        1.0,
                        0.85,
                        0.0,
                        0.0,
                        None,
                        [0.0; 6],
                        None,
                        None,
                        V3StepOptions {
                            sprint: true,
                            ..V3StepOptions::default()
                        },
                    )
                    .expect("sprint");
                if res.telemetry.active_policy == V3PolicySlot::Run
                    && res.telemetry.gait_state == V3GaitState::Run
                {
                    entered_run = true;
                }
                let px = res.body_frame.root_pos_engine[0];
                let inst_v = ((px - prev_x) / f64::from(POLICY_DT)) as f32;
                prev_x = px;
                if tick >= 75 {
                    peak_v = peak_v.max(inst_v);
                    sum_v += f64::from(inst_v);
                    cnt_v += 1;
                }
                min_up = min_up.min(res.body_frame.up_z);
            }
            for _ in 0..125 {
                let res = rt
                    .step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                    .expect("brake");
                if res.telemetry.gait_state == V3GaitState::RunDecel
                    && res.telemetry.run_decel_cyclic_clock
                {
                    entered_decel = true;
                }
                let px = res.body_frame.root_pos_engine[0];
                end_v = ((px - prev_x) / f64::from(POLICY_DT)).abs() as f32;
                prev_x = px;
                min_up = min_up.min(res.body_frame.up_z);
                end_up = res.body_frame.up_z;
            }
            let mean_v = (sum_v / cnt_v.max(1) as f64) as f32;
            let passed = entered_run
                && entered_decel
                && mean_v >= 0.55
                && min_up >= 0.85
                && end_up >= 0.92
                && end_v < 0.25;
            println!(
                "  [SuiteE sprn {:5}] mean_v={:.2}m/s peak={:.2}m/s run={} decel={} min_up={:.4} end_v={:.3} -> {}",
                variant,
                mean_v,
                peak_v,
                entered_run,
                entered_decel,
                min_up,
                end_v,
                if passed { "PASS" } else { "FAIL" }
            );
            sprint_brake.push(SuiteESprintBrakeMetric {
                variant,
                mean_sprint_speed_mps: mean_v,
                peak_speed_mps: peak_v,
                entered_run,
                entered_run_decel_cyclic: entered_decel,
                min_up_z: min_up,
                end_up_z: end_up,
                end_speed_mps: end_v,
                passed,
            });
        }
    }

    let all_passed = walk.iter().all(|w| w.passed) && sprint_brake.iter().all(|s| s.passed);
    SuiteESummary {
        walk,
        sprint_brake,
        all_passed,
    }
}

fn default_output_path() -> PathBuf {
    let mut cur = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    loop {
        if cur.join("Cargo.toml").is_file() && cur.join("crates").is_dir() {
            return cur.join("artifacts/goose_v03r3_ppo_v3/infra/jolt_torture_suite_report.json");
        }
        let nested = cur.join("Bevy_Sim2Sim");
        if nested.join("Cargo.toml").is_file() {
            return nested
                .join("artifacts/goose_v03r3_ppo_v3/infra/jolt_torture_suite_report.json");
        }
        if !cur.pop() {
            break;
        }
    }
    PathBuf::from("artifacts/goose_v03r3_ppo_v3/infra/jolt_torture_suite_report.json")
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
    let args = parse_args();
    let patch_flags = check_jolt_abi().expect("Jolt C ABI check failed");
    let bundle_root = default_handoff_bundle_root().expect("frozen Goose handoff bundle exists");
    let v3_root = find_default_v3_artifacts_root().expect("Goose V3 artifacts root exists");
    let manifest_path = v3_root.join("release/manifest.json");
    assert!(
        manifest_path.is_file(),
        "missing V3 release manifest at {}",
        manifest_path.display()
    );
    let ort_path = find_default_ort_dylib().expect("onnxruntime.dll auto-discovered");

    let light = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Light)
        .expect("light bundle loads");
    let heavy = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Heavy)
        .expect("heavy bundle loads");
    let mut registry = GooseV3PolicyRegistry::discover(&v3_root).expect("V3 manifest discovery");
    if let Some(ref p) = args.standup_onnx {
        apply_skill_override(&mut registry, "standup", p);
    }
    if let Some(ref p) = args.locomotion_onnx {
        apply_skill_override(&mut registry, "locomotion", p);
    }
    if let Some(ref p) = args.run_onnx {
        apply_skill_override(&mut registry, "run", p);
    }
    assert!(
        registry.standup.is_some()
            && registry.locomotion.is_some()
            && registry.run.is_some()
            && registry.loco_manip.is_some(),
        "all 4 V3 ONNX models must be present"
    );
    let standup_spec = registry.standup.as_ref().expect("standup spec");
    let standup_sha256 = standup_spec.sha256.clone();

    let per_surface = if args.quick { 5 } else { 25 };
    let trials_per_variant = if args.quick { 2 } else { 5 };
    let mut rng = Rng(SEED_BASE);

    println!(
        "=== Goose Jolt 200 Hz Torture Suite ({}{}) ===",
        if args.quick { "QUICK" } else { "FULL" },
        if args.suite_a_only { " / SUITE-A-ONLY" } else { "" }
    );
    println!("Manifest: {}", manifest_path.display());
    println!("StandUp ONNX: {} (sha256={standup_sha256})", standup_spec.onnx_path.display());
    if let Some(ref p) = args.locomotion_onnx {
        println!("Locomotion override: {}", p.display());
    }
    if let Some(ref p) = args.run_onnx {
        println!("Run override: {}", p.display());
    }
    println!("Jolt flags: 0x{patch_flags:02X}");

    println!("\n[Suite A] Random Folded-Leg Falls ({per_surface}/surface x 4 surfaces)...");
    let suite_a = run_suite_a(&light, &registry, &ort_path, per_surface, &mut rng);

    let (suite_b, suite_c, suite_d, suite_e) = if args.suite_a_only {
        println!("\n[--suite-a-only] Skipping Suites B-E.");
        (
            SuiteBSummary {
                count: 0,
                pass_rate: 0.0,
                light_pass_rate: 0.0,
                heavy_pass_rate: 0.0,
                trials: Vec::new(),
            },
            SuiteCSummary {
                count: 0,
                pass_rate: 0.0,
                light_pass_rate: 0.0,
                heavy_pass_rate: 0.0,
                trials: Vec::new(),
            },
            SuiteDSummary {
                count: 0,
                perceptive_pass_rate: 0.0,
                blind_pass_rate: 0.0,
                trials: Vec::new(),
            },
            SuiteESummary {
                walk: Vec::new(),
                sprint_brake: Vec::new(),
                all_passed: false,
            },
        )
    } else {
        println!("\n[Suite B] 12-16 deg Ramp Ascent + Plateau + Descent...");
        let suite_b = run_suite_b(&light, &heavy, &registry, &ort_path, trials_per_variant);

        println!("\n[Suite C] 4-Step 8-11 cm Stairs Up + Down...");
        let suite_c = run_suite_c(&light, &heavy, &registry, &ort_path, trials_per_variant);

        println!("\n[Suite D] 15 cm & 20 cm Gap Crossing (Perceptive vs Blind A/B)...");
        let suite_d = run_suite_d(&light, &heavy, &registry, &ort_path, trials_per_variant);

        println!("\n[Suite E] Flat W Big-Stride & Shift+W Sprint-Brake Regression...");
        let suite_e = run_suite_e(&light, &heavy, &registry, &ort_path);
        (suite_b, suite_c, suite_d, suite_e)
    };

    let hard_gates_passed = if args.suite_a_only {
        suite_a.stuck_deadlock_rate <= 0.02
            && suite_a.total_recovery_rate >= 0.85
            && suite_a.post_handoff_loop_rate <= 0.02
            && suite_a.flat_rigid_refalls == 0
    } else {
        suite_a.stuck_deadlock_rate <= 0.02
            && suite_a.total_recovery_rate >= 0.85
            && suite_a.post_handoff_loop_rate <= 0.02
            && suite_a.flat_rigid_refalls == 0
            && suite_b.pass_rate >= 0.80
            && suite_c.pass_rate >= 0.80
            && suite_d.perceptive_pass_rate >= 0.80
            && suite_e.all_passed
    };

    let report = TortureSuiteReport {
        schema: "goose-jolt-torture-suite-v1",
        mode: if args.quick { "quick" } else { "full" },
        seed: SEED_BASE,
        manifest_path: manifest_path.display().to_string(),
        standup_onnx_override: args.standup_onnx.as_ref().map(|p| p.display().to_string()),
        locomotion_onnx_override: args.locomotion_onnx.as_ref().map(|p| p.display().to_string()),
        run_onnx_override: args.run_onnx.as_ref().map(|p| p.display().to_string()),
        standup_sha256,
        suite_a_only: args.suite_a_only,
        patch_flags_hex: format!("0x{patch_flags:02X}"),
        physics_hz: 200,
        policy_hz: POLICY_HZ as u32,
        ort_dylib: ort_path.display().to_string(),
        suite_a_folded_falls: suite_a,
        suite_b_ramps: suite_b,
        suite_c_stairs: suite_c,
        suite_d_gaps_ab: suite_d,
        suite_e_flat_regression: suite_e,
        hard_gates_passed,
    };

    let out_path = args.out_path.unwrap_or_else(default_output_path);
    let pretty = serde_json::to_string_pretty(&report).expect("serialize torture report");
    write_atomic_json(&out_path, &pretty).expect("write torture report");

    println!(
        "\n=== SUMMARY: A_rec={:.1}% A_first={:.1}% A_dead={:.1}% A_refall={:.1}% A_loop={:.1}% flat_refalls={} med_t={:?} | B={:.0}% | C={:.0}% | D_perc={:.0}% D_blind={:.0}% | E={} | HARD={} ===",
        report.suite_a_folded_falls.total_recovery_rate * 100.0,
        report.suite_a_folded_falls.first_attempt_recovery_rate * 100.0,
        report.suite_a_folded_falls.stuck_deadlock_rate * 100.0,
        report.suite_a_folded_falls.post_handoff_refall_rate * 100.0,
        report.suite_a_folded_falls.post_handoff_loop_rate * 100.0,
        report.suite_a_folded_falls.flat_rigid_refalls,
        report.suite_a_folded_falls.median_recovery_s,
        report.suite_b_ramps.pass_rate * 100.0,
        report.suite_c_stairs.pass_rate * 100.0,
        report.suite_d_gaps_ab.perceptive_pass_rate * 100.0,
        report.suite_d_gaps_ab.blind_pass_rate * 100.0,
        report.suite_e_flat_regression.all_passed,
        hard_gates_passed,
    );
    println!("Wrote {}", out_path.display());

    if !hard_gates_passed && !args.report_only {
        std::process::exit(1);
    }
}
