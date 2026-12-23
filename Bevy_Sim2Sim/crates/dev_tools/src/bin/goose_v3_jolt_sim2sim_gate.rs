//! Headless M1-B Sim2Sim Qualification Gate: All 4 Certified Goose V3 ONNX Policies in C++ Jolt 5.6.0 (200 Hz).
//!
//! Runs Gates 1-7 and writes `Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_4skill_sim2sim_gate.json`.

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use jolt_physics_minigame::{
    GooseCargoKind, GooseJoltArticulation, GooseJoltConfig, GooseJoltRuntime, GooseSpawnSpec,
    JoltBodyDesc, JoltHingeDesc, JoltMassOverride, JoltMotionType, JoltObjectLayer, JoltShape,
    NestedCoordinatorConfig, NestedPhysicsCoordinator, PhysicsTopology, check_jolt_abi,
    spawn_cargo_box,
};
use robot_minigame::basis::engine_to_source_rotation;
use robot_minigame::goose::{
    GooseBundle, GooseDualPolicyController, GooseV3PolicyRegistry, GooseVariant,
    V3GaitState, V3PolicySlot, V3SafetyConfig, V3StepOptions, default_handoff_bundle_root,
    find_default_ort_dylib, find_default_v3_artifacts_root, proj_gravity_from_source_quat_wxyz,
    yaw_from_source_quat_wxyz,
};
use serde::Serialize;

const POLICY_HZ: usize = 50;
const POLICY_DT: f32 = 0.02;

#[derive(Serialize)]
struct Gate1WalkTrial {
    variant: &'static str,
    cmd_label: &'static str,
    duration_s: f32,
    survived_s: f32,
    min_up_z: f32,
    end_up_z: f32,
    forward_travel_m: f64,
    total_path_m: f64,
    net_yaw_change_rad: f32,
    passed: bool,
}

#[derive(Serialize)]
struct Gate2SprintBrakePhase {
    release_time_s: f32,
    peak_speed_mps: f32,
    mean_sprint_speed_mps: f32,
    entered_run: bool,
    entered_run_decel_cyclic: bool,
    min_up_z: f32,
    end_up_z: f32,
    end_speed_mps: f32,
    passed: bool,
}

#[derive(Serialize)]
struct Gate3OmniCase {
    label: &'static str,
    used_loco_manip: bool,
    min_up_z: f32,
    end_up_z: f32,
    delta_x_m: f64,
    delta_y_m: f64,
    min_com_h_m: f32,
    max_com_h_m: f32,
    com_drop_m: f32,
    passed: bool,
}

#[derive(Serialize)]
struct Gate4HotTransitionRun {
    variant: &'static str,
    total_duration_s: f32,
    min_up_z: f32,
    end_up_z: f32,
    saw_locomotion: bool,
    saw_run: bool,
    saw_run_decel: bool,
    saw_loco_manip: bool,
    saw_omni_bridge: bool,
    saw_stand_hold: bool,
    all_beak_quiet: bool,
    all_finite: bool,
    passed: bool,
}

#[derive(Serialize)]
struct Gate5StandupTrial {
    pose_label: &'static str,
    terrain_label: &'static str,
    initial_fallen_up_z: f32,
    recovered: bool,
    recovery_time_s: Option<f32>,
    peak_up_z: f32,
    end_up_z: f32,
    end_com_h_m: f32,
    passed: bool,
}

#[derive(Serialize)]
struct Gate6CargoContactReport {
    cargo_kind: &'static str,
    cargo_mass_kg: f32,
    min_up_z: f32,
    min_com_h_m: f32,
    box_start_pos_src: [f64; 3],
    box_end_pos_src: [f64; 3],
    box_displacement_m: f64,
    box_max_speed_mps: f32,
    max_hb_force_n: f32,
    all_finite: bool,
    passed: bool,
}

#[derive(Serialize)]
struct Gate7TruckWalkReport {
    truck_travel_m: f64,
    truck_lateral_turn_m: f64,
    goose_relative_fwd_walk_m: f64,
    min_up_z: f32,
    end_up_z: f32,
    min_clearance_m: f64,
    avg_proxy_jy_ns: f64,
    expected_jy_ns: f64,
    impulse_rel_err: f64,
    micro_substep_mean_ms: f64,
    micro_substep_p95_ms: f64,
    passed: bool,
}

#[derive(Serialize)]
struct Gate8SprintFallbackTrial {
    scenario: &'static str,
    variant: &'static str,
    saw_run: bool,
    fell_back_to_walk: bool,
    fallback_time_s: Option<f32>,
    fallback_switches: usize,
    min_up_z: f32,
    end_up_z: f32,
    max_abs_pitch_rate: f32,
    max_abs_roll_rate: f32,
    max_abs_bvy: f32,
    end_x_m: f64,
    passed: bool,
}

#[derive(Serialize)]
struct Gate9ReverseTrial {
    scenario: &'static str,
    variant: &'static str,
    survived_s: f32,
    target_s: f32,
    min_up_z: f32,
    end_up_z: f32,
    delta_x_m: f64,
    delta_yaw_rad: f32,
    min_com_h_m: f32,
    saw_loco_manip: bool,
    max_abs_pitch_rate: f32,
    fail_tick: Option<usize>,
    fail_note: Option<String>,
    passed: bool,
}

#[derive(Serialize)]
struct M1Sim2SimGateReport {
    phase: &'static str,
    abi_version: u32,
    patch_flags_hex: String,
    physics_hz: u32,
    policy_hz: u32,
    ort_dylib: String,
    gate1_walk: Vec<Gate1WalkTrial>,
    gate1_passed: bool,
    gate2_sprint_brake: Vec<Gate2SprintBrakePhase>,
    gate2_passed: bool,
    gate3_omni_crouch: Vec<Gate3OmniCase>,
    gate3_passed: bool,
    gate4_hot_transitions: Vec<Gate4HotTransitionRun>,
    gate4_passed: bool,
    gate5_standup: Vec<Gate5StandupTrial>,
    gate5_passed: bool,
    gate6_cargo_pickup: Gate6CargoContactReport,
    gate6_passed: bool,
    gate7_bonus_truck_walk: Gate7TruckWalkReport,
    gate7_passed: bool,
    gate8_sprint_terrain_fallback: Vec<Gate8SprintFallbackTrial>,
    gate8_passed: bool,
    gate9_reverse_stability: Vec<Gate9ReverseTrial>,
    gate9_passed: bool,
    all_gates_passed: bool,
}

fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let half = 0.5 * angle_rad;
    let s = half.sin() / n.max(1.0e-8);
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

fn new_runtime(
    bundle: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
    spawn: GooseSpawnSpec,
    auto_standup: bool,
) -> GooseJoltRuntime {
    let mut rt = GooseJoltRuntime::from_bundle_and_registry_with_spawn(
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
    .expect("build GooseJoltRuntime");
    rt.add_flat_ground(-0.001, 40.0, 0.65).expect("flat floor");
    rt
}

fn add_open_rough_flat_plates(rt: &mut GooseJoltRuntime, seed: u64) {
    // Light subtle micro-undulation plates (+/- 3 mm) matching open_rough_flat arena feel
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let plate_shape = JoltShape::new_box([0.22, 0.010, 0.22], 0.002).expect("plate");
    for ix in 0..16 {
        for iz in -3..=3 {
            let h_bump = (next_f() - 0.5) * 0.006; // +/- 3 mm subtle micro-roughness
            if h_bump <= 0.0005 {
                continue;
            }
            let px = 0.60 + (ix as f64) * 0.50;
            let pz = (iz as f64) * 0.50;
            rt.world
                .create_body(&JoltBodyDesc {
                    shape: Some(plate_shape.clone()),
                    pos: [px, -0.001 + f64::from(h_bump) - 0.010, pz],
                    motion_type: JoltMotionType::Static,
                    object_layer: JoltObjectLayer::StaticFloor,
                    friction: 0.65,
                    ..JoltBodyDesc::default()
                })
                .expect("plate body");
        }
    }
    rt.world.optimize_broadphase();
}

// =========================================================================
// Gate 1: open_rough_flat Big-Stride Walk (14 s, light & heavy, W / W+A / W+D)
// =========================================================================
fn run_gate1(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Vec<Gate1WalkTrial> {
    let mut out = Vec::new();
    for (variant, bundle, seed) in [("light", light, 101_u64), ("heavy", heavy, 202_u64)] {
        for &(cmd_label, vx, vyaw, dur_s) in &[
            ("W", 0.45_f32, 0.0_f32, 14.0_f32),
            ("W+A", 0.45_f32, 0.50_f32, 8.0_f32),
            ("W+D", 0.45_f32, -0.50_f32, 8.0_f32),
        ] {
            let mut rt = new_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
            add_open_rough_flat_plates(&mut rt, seed);
            // Brief 0.6 s stand warm-up before walking
            for _ in 0..30 {
                rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                    .expect("warmup");
            }
            let st0 = rt.articulation.read_raw_state().expect("st0");
            let x0 = st0.root_pos[0];
            let z0 = st0.root_pos[2];
            let mut prev_x = x0;
            let mut prev_z = z0;
            let mut total_path = 0.0_f64;
            let mut min_up_z = 1.0_f32;
            let mut end_up_z = 1.0_f32;
            let mut survived_s = 0.0_f32;
            let mut prev_yaw = yaw_from_source_quat_wxyz(
                engine_to_source_rotation(st0.root_rot).expect("rot"),
            );
            let mut accum_yaw = 0.0_f32;

            let total_ticks = (dur_s * (POLICY_HZ as f32)).round() as usize;
            for tick in 0..total_ticks {
                let res = rt
                    .step_velocity_3c(
                        1.0,
                        vx,
                        0.0,
                        vyaw,
                        None,
                        [0.0; 6],
                        None,
                        None,
                        V3StepOptions::default(),
                    )
                    .expect("walk step");
                let up = res.body_frame.up_z;
                min_up_z = min_up_z.min(up);
                end_up_z = up;
                let px = res.body_frame.root_pos_engine[0];
                let pz = res.body_frame.root_pos_engine[2];
                total_path += (px - prev_x).hypot(pz - prev_z);
                prev_x = px;
                prev_z = pz;
                let yaw = yaw_from_source_quat_wxyz(res.body_frame.root_rot_source_wxyz);
                let mut dyaw = yaw - prev_yaw;
                while dyaw > PI {
                    dyaw -= 2.0 * PI;
                }
                while dyaw < -PI {
                    dyaw += 2.0 * PI;
                }
                accum_yaw += dyaw;
                prev_yaw = yaw;
                survived_s = ((tick + 1) as f32) * POLICY_DT;
                if up < 0.50 {
                    break;
                }
            }
            let fwd_travel = prev_x - x0;
            let passed = if cmd_label == "W" {
                survived_s >= dur_s - 0.05 && min_up_z >= 0.90 && fwd_travel >= 2.5
            } else if cmd_label == "W+A" {
                survived_s >= dur_s - 0.05
                    && min_up_z >= 0.90
                    && total_path >= 1.5
                    && accum_yaw > 0.5
            } else {
                survived_s >= dur_s - 0.05
                    && min_up_z >= 0.90
                    && total_path >= 1.5
                    && accum_yaw < -0.5
            };
            let trial = Gate1WalkTrial {
                variant,
                cmd_label,
                duration_s: dur_s,
                survived_s,
                min_up_z,
                end_up_z,
                forward_travel_m: fwd_travel,
                total_path_m: total_path,
                net_yaw_change_rad: accum_yaw,
                passed,
            };
            println!(
                "  [Gate1 {:5} {:3}] surv={:.2}/{:.0}s min_up={:.4} fwd={:.2}m path={:.2}m dyaw={:+.2}rad -> {}",
                trial.variant,
                trial.cmd_label,
                trial.survived_s,
                trial.duration_s,
                trial.min_up_z,
                trial.forward_travel_m,
                trial.total_path_m,
                trial.net_yaw_change_rad,
                if trial.passed { "PASS" } else { "FAIL" }
            );
            out.push(trial);
        }
    }
    out
}

// =========================================================================
// Gate 2: Shift+W Sprint + Release-W 0-Faceplant Braking (4 Release Phases)
// =========================================================================
fn run_gate2(
    light: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Vec<Gate2SprintBrakePhase> {
    let mut out = Vec::new();
    // 4 distinct release phases spanning a full 1.85 Hz (0.54 s) sprint cycle
    for &release_s in &[4.00_f32, 4.14_f32, 4.28_f32, 4.42_f32] {
        let mut rt = new_runtime(light, registry, ort_path, GooseSpawnSpec::default(), false);
        for _ in 0..25 {
            rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                .expect("warmup");
        }
        let sprint_ticks = (release_s * (POLICY_HZ as f32)).round() as usize;
        let brake_ticks = (2.5 * (POLICY_HZ as f32)).round() as usize;

        let mut entered_run = false;
        let mut entered_run_decel = false;
        let mut peak_speed = 0.0_f32;
        let mut speed_sum = 0.0_f64;
        let mut speed_cnt = 0_usize;
        let mut min_up_z = 1.0_f32;
        let mut end_up_z = 1.0_f32;
        let mut prev_x = rt.articulation.read_raw_state().expect("st").root_pos[0];

        // Sprint phase (Shift+W)
        for tick in 0..sprint_ticks {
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
            let inst_vx = ((px - prev_x) / f64::from(POLICY_DT)) as f32;
            prev_x = px;
            if tick >= 75 {
                // After 1.5 s ramp-up
                peak_speed = peak_speed.max(inst_vx);
                speed_sum += f64::from(inst_vx);
                speed_cnt += 1;
            }
            min_up_z = min_up_z.min(res.body_frame.up_z);
        }

        // Release W -> RUN_DECEL cyclic braking -> STAND
        let mut end_speed = 0.0_f32;
        for _ in 0..brake_ticks {
            let res = rt
                .step_velocity_3c(
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    [0.0; 6],
                    None,
                    None,
                    V3StepOptions::default(),
                )
                .expect("brake");
            if res.telemetry.gait_state == V3GaitState::RunDecel && res.telemetry.run_decel_cyclic_clock {
                entered_run_decel = true;
            }
            let px = res.body_frame.root_pos_engine[0];
            end_speed = ((px - prev_x) / f64::from(POLICY_DT)).abs() as f32;
            prev_x = px;
            min_up_z = min_up_z.min(res.body_frame.up_z);
            end_up_z = res.body_frame.up_z;
        }
        let mean_sprint_speed = (speed_sum / (speed_cnt.max(1) as f64)) as f32;
        let passed = entered_run
            && entered_run_decel
            && mean_sprint_speed >= 0.55
            && min_up_z >= 0.85
            && end_up_z >= 0.95
            && end_speed < 0.20;
        let rep = Gate2SprintBrakePhase {
            release_time_s: release_s,
            peak_speed_mps: peak_speed,
            mean_sprint_speed_mps: mean_sprint_speed,
            entered_run,
            entered_run_decel_cyclic: entered_run_decel,
            min_up_z,
            end_up_z,
            end_speed_mps: end_speed,
            passed,
        };
        println!(
            "  [Gate2 t_rel={:.2}s] mean_v={:.2}m/s peak={:.2}m/s run={} decel={} min_up={:.4} end_up={:.4} end_v={:.3} -> {}",
            rep.release_time_s,
            rep.mean_sprint_speed_mps,
            rep.peak_speed_mps,
            rep.entered_run,
            rep.entered_run_decel_cyclic,
            rep.min_up_z,
            rep.end_up_z,
            rep.end_speed_mps,
            if rep.passed { "PASS" } else { "FAIL" }
        );
        out.push(rep);
    }
    out
}

// =========================================================================
// Gate 3: S / Q / E / C Omni & Deep Squat via loco_manip_wbc_v3.onnx
// =========================================================================
fn run_gate3(
    light: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Vec<Gate3OmniCase> {
    let mut out = Vec::new();
    let cases: [(&'static str, f32, f32, bool); 4] = [
        ("S_reverse", -0.25, 0.0, false),
        ("Q_strafe_left", 0.0, 0.20, false),
        ("E_strafe_right", 0.0, -0.20, false),
        ("C_deep_crouch", 0.0, 0.0, true),
    ];

    for (label, vx, vy, crouch) in cases {
        let mut rt = new_runtime(light, registry, ort_path, GooseSpawnSpec::default(), false);
        for _ in 0..25 {
            rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                .expect("warmup");
        }
        let (_, _, _, f0) = rt.collect_sensors(1.0).expect("f0");
        let x0 = f0.root_pos_source[0];
        let y0 = f0.root_pos_source[1];
        let start_com_h = f0.com_height_m;
        let mut min_com_h = start_com_h;
        let mut max_com_h = start_com_h;
        let mut min_up_z = 1.0_f32;
        let mut end_up_z = 1.0_f32;
        let mut used_loco_manip = false;
        let mut end_x = x0;
        let mut end_y = y0;

        let active_ticks = if crouch { 150 } else { 200 };
        for _ in 0..active_ticks {
            let opts = if crouch {
                V3StepOptions {
                    crouch: true,
                    target_torso_pitch_rad: Some(0.25),
                    ..V3StepOptions::default()
                }
            } else {
                V3StepOptions::default()
            };
            let res = rt
                .step_velocity_3c(1.0, vx, vy, 0.0, None, [0.0; 6], None, None, opts)
                .expect("omni step");
            if res.telemetry.active_policy == V3PolicySlot::LocoManip {
                used_loco_manip = true;
            }
            min_up_z = min_up_z.min(res.body_frame.up_z);
            end_up_z = res.body_frame.up_z;
            min_com_h = min_com_h.min(res.body_frame.com_height_m);
            max_com_h = max_com_h.max(res.body_frame.com_height_m);
            end_x = res.body_frame.root_pos_source[0];
            end_y = res.body_frame.root_pos_source[1];
        }
        // For crouch, also verify smooth rise back upright!
        if crouch {
            for _ in 0..100 {
                let res = rt
                    .step_velocity_3c(
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        None,
                        [0.0; 6],
                        None,
                        None,
                        V3StepOptions::default(),
                    )
                    .expect("rise step");
                min_up_z = min_up_z.min(res.body_frame.up_z);
                end_up_z = res.body_frame.up_z;
                max_com_h = max_com_h.max(res.body_frame.com_height_m);
            }
        }
        let dx = end_x - x0;
        let dy = end_y - y0;
        let com_drop = start_com_h - min_com_h;
        let passed = used_loco_manip
            && min_up_z >= 0.85
            && end_up_z >= 0.92
            && match label {
                "S_reverse" => dx <= -0.30,
                "Q_strafe_left" => dy >= 0.25,
                "E_strafe_right" => dy <= -0.25,
                "C_deep_crouch" => com_drop >= 0.05,
                _ => false,
            };
        let rep = Gate3OmniCase {
            label,
            used_loco_manip,
            min_up_z,
            end_up_z,
            delta_x_m: dx,
            delta_y_m: dy,
            min_com_h_m: min_com_h,
            max_com_h_m: max_com_h,
            com_drop_m: com_drop,
            passed,
        };
        println!(
            "  [Gate3 {:14}] wbc={} min_up={:.4} end_up={:.4} dx={:+.2}m dy={:+.2}m com_drop={:.3}m -> {}",
            rep.label,
            rep.used_loco_manip,
            rep.min_up_z,
            rep.end_up_z,
            rep.delta_x_m,
            rep.delta_y_m,
            rep.com_drop_m,
            if rep.passed { "PASS" } else { "FAIL" }
        );
        out.push(rep);
    }
    out
}

// =========================================================================
// Gate 4: 14-Step Live Hot-Transition Sequence (2 Variants: light & heavy)
// =========================================================================
fn run_gate4(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Vec<Gate4HotTransitionRun> {
    let mut out = Vec::new();
    // Sequence: STAND -> W -> W+A -> W+D -> Shift+W -> brake -> S -> Q -> E -> C -> rise -> W -> stand_hold
    struct Stage {
        secs: f32,
        vx: f32,
        vy: f32,
        vyaw: f32,
        opts: V3StepOptions,
    }
    let stages = [
        Stage { secs: 1.0, vx: 0.0, vy: 0.0, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 2.0, vx: 0.45, vy: 0.0, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 1.5, vx: 0.45, vy: 0.0, vyaw: 0.45, opts: V3StepOptions::default() },
        Stage { secs: 1.5, vx: 0.45, vy: 0.0, vyaw: -0.45, opts: V3StepOptions::default() },
        Stage { secs: 3.0, vx: 0.85, vy: 0.0, vyaw: 0.0, opts: V3StepOptions { sprint: true, ..V3StepOptions::default() } },
        Stage { secs: 2.0, vx: 0.0, vy: 0.0, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 2.0, vx: -0.25, vy: 0.0, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 1.5, vx: 0.0, vy: 0.20, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 1.5, vx: 0.0, vy: -0.20, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 2.0, vx: 0.0, vy: 0.0, vyaw: 0.0, opts: V3StepOptions { crouch: true, target_torso_pitch_rad: Some(0.25), ..V3StepOptions::default() } },
        Stage { secs: 1.5, vx: 0.0, vy: 0.0, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 2.0, vx: 0.45, vy: 0.0, vyaw: 0.0, opts: V3StepOptions::default() },
        Stage { secs: 1.5, vx: 0.0, vy: 0.0, vyaw: 0.0, opts: V3StepOptions { stand_hold: true, ..V3StepOptions::default() } },
    ];

    for (variant, bundle) in [("light", light), ("heavy", heavy)] {
        let mut rt = new_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
        let mut min_up_z = 1.0_f32;
        let mut end_up_z = 1.0_f32;
        let mut saw_locomotion = false;
        let mut saw_run = false;
        let mut saw_run_decel = false;
        let mut saw_loco_manip = false;
        let mut saw_omni_bridge = false;
        let mut saw_stand_hold = false;
        let mut all_beak_quiet = true;
        let mut all_finite = true;
        let mut total_s = 0.0_f32;

        for stg in &stages {
            let ticks = (stg.secs * (POLICY_HZ as f32)).round() as usize;
            for _ in 0..ticks {
                let res = rt
                    .step_velocity_3c(
                        1.0,
                        stg.vx,
                        stg.vy,
                        stg.vyaw,
                        None,
                        [0.0; 6],
                        None,
                        None,
                        stg.opts,
                    )
                    .expect("hot transition step");
                total_s += POLICY_DT;
                min_up_z = min_up_z.min(res.body_frame.up_z);
                end_up_z = res.body_frame.up_z;
                if res.telemetry.active_policy == V3PolicySlot::Locomotion {
                    saw_locomotion = true;
                }
                if res.telemetry.active_policy == V3PolicySlot::Run {
                    saw_run = true;
                }
                if res.telemetry.gait_state == V3GaitState::RunDecel {
                    saw_run_decel = true;
                }
                if res.telemetry.active_policy == V3PolicySlot::LocoManip {
                    saw_loco_manip = true;
                }
                if res.telemetry.omni_bridge_active {
                    saw_omni_bridge = true;
                }
                if res.telemetry.gait_state == V3GaitState::StandHold {
                    saw_stand_hold = true;
                }
                if !res.telemetry.beak_quiet {
                    all_beak_quiet = false;
                }
                if !res.targets.iter().all(|v| v.is_finite())
                    || !res.body_frame.root_pos_engine.iter().all(|v| v.is_finite())
                {
                    all_finite = false;
                }
            }
        }
        let passed = min_up_z >= 0.85
            && end_up_z >= 0.94
            && saw_locomotion
            && saw_run
            && saw_run_decel
            && saw_loco_manip
            && saw_stand_hold
            && all_beak_quiet
            && all_finite;
        let rep = Gate4HotTransitionRun {
            variant,
            total_duration_s: total_s,
            min_up_z,
            end_up_z,
            saw_locomotion,
            saw_run,
            saw_run_decel,
            saw_loco_manip,
            saw_omni_bridge,
            saw_stand_hold,
            all_beak_quiet,
            all_finite,
            passed,
        };
        println!(
            "  [Gate4 {:5}] dur={:.1}s min_up={:.4} end_up={:.4} loco={} run={} decel={} wbc={} bridge={} hold={} quiet={} -> {}",
            rep.variant,
            rep.total_duration_s,
            rep.min_up_z,
            rep.end_up_z,
            rep.saw_locomotion,
            rep.saw_run,
            rep.saw_run_decel,
            rep.saw_loco_manip,
            rep.saw_omni_bridge,
            rep.saw_stand_hold,
            rep.all_beak_quiet,
            if rep.passed { "PASS" } else { "FAIL" }
        );
        out.push(rep);
    }
    out
}

// =========================================================================
// Gate 5: F / Fallen Autonomous StandUp via standup_v3.onnx
// =========================================================================
fn run_gate5(
    light: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Vec<Gate5StandupTrial> {
    let mut out = Vec::new();
    // Engine Y-up: +X fwd, +Y up, +Z right.
    // Supine (back on floor): +104 deg around +Z with slight 10 deg roll (matches standup/fixtures.py) so torso rests genuinely supine (init_up < 0.45).
    // Prone (belly on floor): -85 deg around +Z.
    // Left / right side: +/-85 deg around +X.
    let neutral_q = [0.0_f32; robot_minigame::goose::V3_NUM_JOINTS];
    let supine_rot = {
        // Combine +104 deg backward pitch around +Z with +12 deg roll around +X (matching fixtures.py roll in [-0.35, 0.35])
        let qp = quat_from_axis_angle([0.0, 0.0, 1.0], 104.0_f32.to_radians());
        let qr = quat_from_axis_angle([1.0, 0.0, 0.0], 12.0_f32.to_radians());
        [
            qp[3] * qr[0] + qp[0] * qr[3] + qp[1] * qr[2] - qp[2] * qr[1],
            qp[3] * qr[1] - qp[0] * qr[2] + qp[1] * qr[3] + qp[2] * qr[0],
            qp[3] * qr[2] + qp[0] * qr[1] - qp[1] * qr[0] + qp[2] * qr[3],
            qp[3] * qr[3] - qp[0] * qr[0] - qp[1] * qr[1] - qp[2] * qr[2],
        ]
    };

    let trials: [(&'static str, &'static str, [f32; 4], [f64; 3], [f32; 18], bool); 5] = [
        ("supine", "flat", supine_rot, [0.0, 0.36, 0.0], neutral_q, false),
        ("prone", "flat", quat_from_axis_angle([0.0, 0.0, 1.0], -85.0_f32.to_radians()), [0.0, 0.36, 0.0], neutral_q, false),
        ("left_side", "flat", quat_from_axis_angle([1.0, 0.0, 0.0], 85.0_f32.to_radians()), [0.0, 0.36, 0.0], neutral_q, false),
        ("right_side", "flat", quat_from_axis_angle([1.0, 0.0, 0.0], -85.0_f32.to_radians()), [0.0, 0.36, 0.0], neutral_q, false),
        ("supine", "light_terrain", supine_rot, [0.0, 0.36, 0.0], neutral_q, true),
    ];

    for (pose_label, terrain_label, rot, offset, init_q, light_terrain) in trials {
        let spawn = GooseSpawnSpec {
            root_offset_engine: offset,
            root_rot_engine: rot,
            initial_qpos: init_q,
            initial_targets: init_q,
            ..GooseSpawnSpec::default()
        };
        let mut rt = new_runtime(light, registry, ort_path, spawn, true);
        if light_terrain {
            add_open_rough_flat_plates(&mut rt, 505);
        }
        // Let fallen robot drop and settle onto the ground for 0.6 s (120 micro substeps @ 200 Hz)
        rt.articulation
            .set_joint_targets(&init_q)
            .expect("settle hold");
        for _ in 0..120 {
            rt.world.step(0.005, 1).expect("fall settle");
        }
        let (_, _, _, f_fallen) = rt.collect_sensors(1.0).expect("fallen sensors");
        let init_up_z = f_fallen.up_z;

        // Trigger StandUp ('F') following certified dual_runner.py ActionGoal("standup") & standup/eval.py:
        // keep skill_override = Some("standup") during Standup -> Stand stabilization (up to 6.0 s recovery + 2.0 s hold).
        rt.controller.trigger_standup();
        let mut recovered_at: Option<f32> = None;
        let mut upright_streak = 0_usize;
        let mut peak_up_z = init_up_z;
        let mut end_up_z = init_up_z;
        let mut end_com_h = f_fallen.com_height_m;

        for tick in 0..400 {
            let res = rt
                .step_velocity_3c(
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    [0.0; 6],
                    None,
                    Some("standup"),
                    V3StepOptions::default(),
                )
                .expect("standup step");
            let up = res.body_frame.up_z;
            peak_up_z = peak_up_z.max(up);
            end_up_z = up;
            end_com_h = res.body_frame.com_height_m;
            if up >= 0.94 && res.body_frame.com_height_m >= 0.25 {
                upright_streak += 1;
                if upright_streak == 25 && recovered_at.is_none() {
                    recovered_at = Some(((tick + 1) as f32) * POLICY_DT);
                }
            } else {
                upright_streak = 0;
            }
        }
        let recovered = recovered_at.is_some();
        let passed = init_up_z < 0.45 && recovered && end_up_z >= 0.94 && end_com_h >= 0.25;
        let rep = Gate5StandupTrial {
            pose_label,
            terrain_label,
            initial_fallen_up_z: init_up_z,
            recovered,
            recovery_time_s: recovered_at,
            peak_up_z,
            end_up_z,
            end_com_h_m: end_com_h,
            passed,
        };
        println!(
            "  [Gate5 {:10} {:13}] init_up={:+.3} rec={} t_rec={:?} peak_up={:.4} end_up={:.4} com_h={:.3}m -> {}",
            rep.pose_label,
            rep.terrain_label,
            rep.initial_fallen_up_z,
            rep.recovered,
            rep.recovery_time_s,
            rep.peak_up_z,
            rep.end_up_z,
            rep.end_com_h_m,
            if rep.passed { "PASS" } else { "FAIL" }
        );
        out.push(rep);
    }
    out
}

// =========================================================================
// Gate 6: Co-Mass Standard Cargo Box Contact + loco_manip Pickup Reach
// =========================================================================
fn run_gate6(
    light: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Gate6CargoContactReport {
    let mut rt = new_runtime(light, registry, ort_path, GooseSpawnSpec::default(), false);
    // Spawn standard 0.25 kg cargo box directly ahead of Goose within walking & beak reach
    let box_start_eng = [0.22_f64, 0.044, 0.0];
    let (box_id, _box_shape) =
        spawn_cargo_box(&mut rt.world, GooseCargoKind::Standard, box_start_eng, [0.0, 0.0, 0.0, 1.0])
            .expect("spawn standard cargo");

    for _ in 0..25 {
        rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
            .expect("warmup");
    }
    let bp0 = rt.world.body_pose(box_id).expect("bp0");
    let box_start_src = [bp0.pos[0], -bp0.pos[2], bp0.pos[1]];

    let mut min_up_z = 1.0_f32;
    let mut min_com_h = 1.0_f32;
    let mut max_box_speed = 0.0_f32;
    let mut max_hb_force = 0.0_f32;
    let mut all_finite = true;

    // 4.0 s loco_manip approach + crouch + torso forward pitch + neck/head reach into cargo zone
    for tick in 0..200 {
        let vx = if tick < 75 { 0.22 } else { 0.0 };
        let pitch_cmd = if tick >= 40 && tick < 160 { 0.45 } else { 0.0 };
        let crouch = tick >= 40 && tick < 160;
        let upper = if tick >= 40 && tick < 160 {
            [0.0, 0.45, -0.20, 0.30, 0.0, 0.0]
        } else {
            [0.0; 6]
        };
        let res = rt
            .step_velocity_3c(
                1.0,
                vx,
                0.0,
                0.0,
                None,
                upper,
                None,
                Some("loco_manip"),
                V3StepOptions {
                    crouch,
                    target_torso_pitch_rad: Some(pitch_cmd),
                    ..V3StepOptions::default()
                },
            )
            .expect("cargo step");
        min_up_z = min_up_z.min(res.body_frame.up_z);
        min_com_h = min_com_h.min(res.body_frame.com_height_m);
        max_hb_force = max_hb_force.max(res.body_frame.head_beak_force_n);

        let bp = rt.world.body_pose(box_id).expect("bp");
        let (bv, _) = rt.world.body_velocity(box_id).expect("bv");
        let speed = (bv[0] * bv[0] + bv[1] * bv[1] + bv[2] * bv[2]).sqrt();
        max_box_speed = max_box_speed.max(speed);
        if !bp.pos.iter().all(|v| v.is_finite())
            || !bv.iter().all(|v| v.is_finite())
            || !res.body_frame.root_pos_engine.iter().all(|v| v.is_finite())
        {
            all_finite = false;
        }
    }
    let bp_end = rt.world.body_pose(box_id).expect("bp_end");
    let box_end_src = [bp_end.pos[0], -bp_end.pos[2], bp_end.pos[1]];
    let disp = (bp_end.pos[0] - bp0.pos[0]).hypot(bp_end.pos[2] - bp0.pos[2]);

    let passed = all_finite
        && min_up_z >= 0.80
        && max_box_speed < 5.0
        && bp_end.pos[1] > -0.02
        && bp_end.pos[1] < 1.5;

    let rep = Gate6CargoContactReport {
        cargo_kind: GooseCargoKind::Standard.as_str(),
        cargo_mass_kg: GooseCargoKind::Standard.mass_kg(),
        min_up_z,
        min_com_h_m: min_com_h,
        box_start_pos_src: box_start_src,
        box_end_pos_src: box_end_src,
        box_displacement_m: disp,
        box_max_speed_mps: max_box_speed,
        max_hb_force_n: max_hb_force,
        all_finite,
        passed,
    };
    println!(
        "  [Gate6 cargo] min_up={:.4} min_com_h={:.3}m box_disp={:.3}m box_max_v={:.2}m/s box_z={:.3}m hb_F={:.1}N -> {}",
        rep.min_up_z,
        rep.min_com_h_m,
        rep.box_displacement_m,
        rep.box_max_speed_mps,
        rep.box_end_pos_src[2],
        rep.max_hb_force_n,
        if rep.passed { "PASS" } else { "FAIL" }
    );
    rep
}

// =========================================================================
// Gate 7 (BONUS): Live ONNX Walk on Accelerating/Turning 20-ton Truck Deck!
// =========================================================================
fn run_gate7(
    light: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Gate7TruckWalkReport {
    let mut coord = NestedPhysicsCoordinator::new(NestedCoordinatorConfig {
        topology: PhysicsTopology::NestedMultiRate,
        macro_hz: 50,
        micro_hz: 200,
        macro_worker_threads: 2,
        micro_worker_threads: 0,
        co_mass_promotion_ratio: 5.0,
    })
    .expect("coord");

    let ground = JoltShape::new_box([120.0, 0.25, 120.0], 0.01).expect("ground");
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

    // 20-ton articulated tractor-trailer with spacious 10m x 3.2m flatbed deck for live walking!
    let deck_shape = JoltShape::new_box([5.0, 0.20, 1.6], 0.01).expect("deck");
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
            pos: [-6.6, 0.70, 0.0],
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
            pivot1: [-5.1, 0.0, 0.0],
            pivot2: [1.5, 0.0, 0.0],
            axis1: [0.0, 1.0, 0.0],
            axis2: [0.0, 1.0, 0.0],
            limit_min: -0.6,
            limit_max: 0.6,
            ..JoltHingeDesc::default()
        })
        .expect("hitch");

    let front_steer = 8.0_f32.to_radians();
    for (i, &(wx, wz)) in [
        (3.2_f64, -2.15_f64),
        (3.2, 2.15),
        (-3.2, -2.15),
        (-3.2, 2.15),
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
                pos: [-7.4, 0.45, wz],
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
        .register_proxy(truck_id, &deck_shape, 0.70, 0.0)
        .expect("register proxy");

    // Spawn Goose toward rear half of the 10m flatbed (x = -1.5 m) so it has 6.5 m of runway!
    let jolt_cfg = GooseJoltConfig::default();
    let mut goose = GooseJoltArticulation::from_bundle(
        coord.robot_world_mut(),
        light,
        [truck_t0.pos[0] - 1.5, truck_t0.pos[1] + 0.201, truck_t0.pos[2]],
        &jolt_cfg,
    )
    .expect("goose");
    let mut controller = GooseDualPolicyController::from_registry(
        registry,
        Some(ort_path),
        V3SafetyConfig::default(),
        false,
        true,
        true,
    )
    .expect("controller");

    // 0.6 s stationary stand warmup on truck deck
    let mut sim_t = 0.0_f64;
    for _ in 0..30 {
        let (sensors, s15, scan, _) = goose
            .collect_sensors_in_world(coord.robot_world_mut(), &jolt_cfg, sim_t, 1.0)
            .expect("s");
        controller.update_system15_sensors(s15);
        let (targets, _, _) = controller
            .step_velocity_3c(&sensors, 1.0, Some(&scan), 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None, None, V3StepOptions::default())
            .expect("ctrl");
        goose
            .set_joint_targets_with_torque_scale(&targets, controller.effective_torque_scale())
            .expect("tgt");
        coord.step_macro_and_micro(POLICY_DT).expect("step");
        sim_t += f64::from(POLICY_DT);
    }

    let truck_drive_start = coord.macro_world.body_pose(truck_id).expect("start");
    let gst_start = goose.read_raw_state().expect("gst0");
    let rel_x0 = gst_start.root_pos[0] - truck_drive_start.pos[0];

    // 4.5 s (225 ticks): truck accelerates smoothly along a turning arc while Goose stands (1.0 s)
    // then actively WALKS FORWARD with live locomotion_v3.onnx (3.5 s)!
    let n_ticks = 225_usize;
    let mut sub_ms = Vec::with_capacity(n_ticks);
    let mut sum_jy = 0.0_f64;
    let mut min_clearance = f64::INFINITY;
    let mut min_up_z = 1.0_f32;
    let mut end_up_z = 1.0_f32;

    for tick in 0..n_ticks {
        let p = coord.macro_world.body_pose(truck_id).expect("p");
        let ramp = ((tick + 1) as f32 / 40.0).min(1.0);
        let [qx, qy, qz, qw] = p.rot;
        let fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz);
        let fwd_z = 2.0 * (qx * qz - qw * qy);
        // Gentle cruise/turn acceleration (~0.25 m/s^2)
        let fmag = if tick < 120 { 5500.0 * ramp } else { 1500.0 };
        coord
            .macro_world
            .add_force(truck_id, [fmag * fwd_x, 0.0, fmag * fwd_z]);

        let (sensors, s15, scan, _) = goose
            .collect_sensors_in_world(coord.robot_world_mut(), &jolt_cfg, sim_t, 1.0)
            .expect("sensors");
        controller.update_system15_sensors(s15);
        let walk_vx = if tick >= 50 { 0.35 } else { 0.0 };
        let (targets, _, _) = controller
            .step_velocity_3c(
                &sensors,
                1.0,
                Some(&scan),
                walk_vx,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                None,
                None,
                V3StepOptions::default(),
            )
            .expect("ctrl");
        goose
            .set_joint_targets_with_torque_scale(&targets, controller.effective_torque_scale())
            .expect("tgt");

        let rep = coord.step_macro_and_micro(POLICY_DT).expect("nested");
        sim_t += f64::from(POLICY_DT);
        sub_ms.push(rep.micro_step_total_ms / f64::from(rep.substeps));
        sum_jy += f64::from(rep.impulses[0].linear_impulse[1]);

        let p_now = coord.macro_world.body_pose(truck_id).expect("p_now");
        let st = goose.read_raw_state().expect("st");
        let q_src = engine_to_source_rotation(st.root_rot).expect("rot");
        let up_z = -proj_gravity_from_source_quat_wxyz(q_src)[2];
        min_up_z = min_up_z.min(up_z);
        end_up_z = up_z;
        // Measure lowest physical sole bottom corner relative to moving deck top surface (zero tunneling check)
        let deck_top_y = p_now.pos[1] + 0.20;
        let mut lowest_sole_y = f64::INFINITY;
        for (bi, b) in light.bodies.iter().enumerate() {
            if b.name == "left_ankle_roll" || b.name == "right_ankle_roll" {
                let bp = st.body_poses[bi];
                let [qx, qy, qz, qw] = bp.rot;
                for &(lx, ly, lz) in &[
                    (0.03582_f32 - 0.088, -0.071_f32, -0.044_f32),
                    (0.03582 + 0.088, -0.071, -0.044),
                    (0.03582 - 0.088, -0.071, 0.044),
                    (0.03582 + 0.088, -0.071, 0.044),
                ] {
                    let tx = 2.0 * (qy * lz - qz * ly);
                    let ty = 2.0 * (qz * lx - qx * lz);
                    let tz = 2.0 * (qx * ly - qy * lx);
                    let wy = bp.pos[1] + f64::from(ly + qw * ty + (qz * tx - qx * tz));
                    lowest_sole_y = lowest_sole_y.min(wy);
                }
            }
        }
        min_clearance = min_clearance.min(lowest_sole_y - deck_top_y);
    }

    let truck_end = coord.macro_world.body_pose(truck_id).expect("end");
    let gst_end = goose.read_raw_state().expect("gend");
    let truck_travel = (truck_end.pos[0] - truck_drive_start.pos[0])
        .hypot(truck_end.pos[2] - truck_drive_start.pos[2]);
    let truck_lateral = (truck_end.pos[2] - truck_drive_start.pos[2]).abs();
    // Project relative displacement onto truck's final forward axis
    let [qx, qy, qz, qw] = truck_end.rot;
    let fx = f64::from(1.0 - 2.0 * (qy * qy + qz * qz));
    let fz = f64::from(2.0 * (qx * qz - qw * qy));
    let rel_x_end = (gst_end.root_pos[0] - truck_end.pos[0]) * fx
        + (gst_end.root_pos[2] - truck_end.pos[2]) * fz;
    let rel_walk = rel_x_end - rel_x0;

    let avg_jy = sum_jy / (n_ticks as f64);
    let expected_jy = -goose.total_mass_kg() * 9.81 * f64::from(POLICY_DT);
    let impulse_rel_err = (avg_jy - expected_jy).abs() / expected_jy.abs();

    sub_ms.sort_by(f64::total_cmp);
    let mean_ms = sub_ms.iter().sum::<f64>() / (sub_ms.len() as f64);
    let p95_ms = sub_ms[((sub_ms.len() - 1) as f64 * 0.95).round() as usize];

    let passed = truck_travel >= 1.0
        && rel_walk >= 0.40
        && min_up_z >= 0.90
        && end_up_z >= 0.92
        && min_clearance > -0.015
        && impulse_rel_err < 0.15
        && p95_ms < 0.30;

    let rep = Gate7TruckWalkReport {
        truck_travel_m: truck_travel,
        truck_lateral_turn_m: truck_lateral,
        goose_relative_fwd_walk_m: rel_walk,
        min_up_z,
        end_up_z,
        min_clearance_m: min_clearance,
        avg_proxy_jy_ns: avg_jy,
        expected_jy_ns: expected_jy,
        impulse_rel_err,
        micro_substep_mean_ms: mean_ms,
        micro_substep_p95_ms: p95_ms,
        passed,
    };
    println!(
        "  [Gate7 BONUS Truck Walk] truck={:.2}m(turn={:.2}m) rel_walk={:+.2}m min_up={:.4} end_up={:.4} clear={:+.4}m Jy={:.3}/{:.3} p95={:.4}ms -> {}",
        rep.truck_travel_m,
        rep.truck_lateral_turn_m,
        rep.goose_relative_fwd_walk_m,
        rep.min_up_z,
        rep.end_up_z,
        rep.min_clearance_m,
        rep.avg_proxy_jy_ns,
        rep.expected_jy_ns,
        rep.micro_substep_p95_ms,
        if rep.passed { "PASS" } else { "FAIL" }
    );
    rep
}

// =========================================================================
// Gate 8 (Issue #4): Shift+W on 15 deg Ramp & 4-Step Stairs -> Auto-Fallback to Walk
// =========================================================================
fn add_static_box_rt(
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

fn add_ramp_ahead(rt: &mut GooseJoltRuntime, start_x: f64, deg: f32, length_m: f64) {
    let ang = deg.to_radians();
    let c = f64::from(ang.cos());
    let s = f64::from(ang.sin());
    let half_t = 0.15_f64;
    let half_l = 0.5 * length_m;
    // Top face starts at (start_x, 0.0) and rises along +X.
    let cx = start_x + half_l * c + half_t * s;
    let cy = half_l * s - half_t * c;
    let rot = quat_from_axis_angle([0.0, 0.0, 1.0], ang);
    add_static_box_rt(rt, [cx, cy, 0.0], [half_l as f32, half_t as f32, 3.0], rot, 0.78);
    rt.world.optimize_broadphase();
}

fn add_stairs_ahead(rt: &mut GooseJoltRuntime, start_x: f64, steps: usize, riser_m: f64, tread_m: f64) {
    for i in 0..steps {
        let top_y = ((i + 1) as f64) * riser_m;
        let x0 = start_x + (i as f64) * tread_m;
        let half_x = 0.5 * tread_m;
        let half_y = 0.5 * top_y;
        add_static_box_rt(
            rt,
            [x0 + half_x, half_y, 0.0],
            [half_x as f32, half_y as f32, 3.0],
            [0.0, 0.0, 0.0, 1.0],
            0.78,
        );
    }
    // Top landing.
    let land_y = (steps as f64) * riser_m;
    let land_x0 = start_x + (steps as f64) * tread_m;
    add_static_box_rt(
        rt,
        [land_x0 + 2.0, 0.5 * land_y, 0.0],
        [2.0, (0.5 * land_y) as f32, 3.0],
        [0.0, 0.0, 0.0, 1.0],
        0.78,
    );
    rt.world.optimize_broadphase();
}

fn run_gate8_sprint_fallback(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Vec<Gate8SprintFallbackTrial> {
    let mut out = Vec::new();
    let cases: [(&'static str, &'static str, &GooseBundle, f32); 5] = [
        ("flat_baseline", "light", light, 4.5),
        ("ramp_15deg", "light", light, 7.0),
        ("ramp_15deg", "heavy", heavy, 7.0),
        ("stairs_4step_6cm", "light", light, 7.0),
        ("stairs_4step_6cm", "heavy", heavy, 7.0),
    ];

    for (scenario, variant, bundle, dur_s) in cases {
        let mut rt = new_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
        match scenario {
            "ramp_15deg" => add_ramp_ahead(&mut rt, 2.2, 15.0, 4.5),
            "stairs_4step_6cm" => add_stairs_ahead(&mut rt, 2.2, 4, 0.06, 0.34),
            _ => {}
        }
        for _ in 0..25 {
            rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                .expect("warmup");
        }
        let ticks = (dur_s * (POLICY_HZ as f32)).round() as usize;
        let mut saw_run = false;
        let mut fell_back_to_walk = false;
        let mut fallback_time_s = None;
        let mut fallback_switches = 0_usize;
        let mut was_in_run = false;
        let mut min_up_z = 1.0_f32;
        let mut end_up_z = 1.0_f32;
        let mut max_abs_pitch_rate = 0.0_f32;
        let mut max_abs_roll_rate = 0.0_f32;
        let mut max_abs_bvy = 0.0_f32;
        let mut end_x_m = 0.0_f64;

        for tick in 0..ticks {
            let (sensors, s15, _, _) = rt.collect_sensors(1.0).expect("s");
            max_abs_roll_rate = max_abs_roll_rate.max(sensors.ang_vel_body[0].abs());
            max_abs_pitch_rate = max_abs_pitch_rate.max(sensors.ang_vel_body[1].abs());
            max_abs_bvy = max_abs_bvy.max(s15.vel_body_mps[1].abs());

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
                .expect("sprint fallback step");
            let up = res.body_frame.up_z;
            min_up_z = min_up_z.min(up);
            end_up_z = up;
            end_x_m = res.body_frame.root_pos_engine[0];

            let in_run_now = res.telemetry.gait_state == V3GaitState::Run
                || res.telemetry.gait_state == V3GaitState::SprintGather;
            if res.telemetry.gait_state == V3GaitState::Run {
                saw_run = true;
            }
            if was_in_run && !in_run_now && res.telemetry.gait_state == V3GaitState::Walk {
                fell_back_to_walk = true;
                fallback_switches += 1;
                if fallback_time_s.is_none() {
                    fallback_time_s = Some(((tick + 1) as f32) * POLICY_DT);
                }
            } else if res.telemetry.gait_state == V3GaitState::RunDecel && was_in_run {
                fallback_switches += 1;
                if fallback_time_s.is_none() {
                    fallback_time_s = Some(((tick + 1) as f32) * POLICY_DT);
                }
                fell_back_to_walk = true;
            }
            was_in_run = in_run_now;
            if up < 0.50 {
                break;
            }
        }

        let passed = if scenario == "flat_baseline" {
            saw_run && !fell_back_to_walk && min_up_z >= 0.90 && end_up_z >= 0.92
        } else {
            saw_run && fell_back_to_walk && min_up_z >= 0.72 && end_up_z >= 0.85 && end_x_m >= 1.8
        };
        let rep = Gate8SprintFallbackTrial {
            scenario,
            variant,
            saw_run,
            fell_back_to_walk,
            fallback_time_s,
            fallback_switches,
            min_up_z,
            end_up_z,
            max_abs_pitch_rate,
            max_abs_roll_rate,
            max_abs_bvy,
            end_x_m,
            passed,
        };
        println!(
            "  [Gate8 {:17} {:5}] run={} fb={} t_fb={:?} sw={} min_up={:.4} end_up={:.4} pr={:.2} rr={:.2} bvy={:.2} x={:.2}m -> {}",
            rep.scenario,
            rep.variant,
            rep.saw_run,
            rep.fell_back_to_walk,
            rep.fallback_time_s,
            rep.fallback_switches,
            rep.min_up_z,
            rep.end_up_z,
            rep.max_abs_pitch_rate,
            rep.max_abs_roll_rate,
            rep.max_abs_bvy,
            rep.end_x_m,
            if rep.passed { "PASS" } else { "FAIL" }
        );
        out.push(rep);
    }
    out
}

// =========================================================================
// Gate 9 (Issue #5): Reverse (S), W->S, Run->S, S+A/D, Slope & Release
// =========================================================================
fn run_gate9_reverse_stability(
    light: &GooseBundle,
    heavy: &GooseBundle,
    registry: &GooseV3PolicyRegistry,
    ort_path: &Path,
) -> Vec<Gate9ReverseTrial> {
    let mut out = Vec::new();
    enum RevScenario {
        SustainedS,
        WalkToS,
        RunToS,
        SPlusLeft,
        SPlusRight,
        SRough,
        SSlope8,
        SToStand,
        SToWalk,
    }
    let cases: [(&'static str, &'static str, &GooseBundle, RevScenario); 16] = [
        ("S_sustained_10s", "light", light, RevScenario::SustainedS),
        ("S_sustained_10s", "heavy", heavy, RevScenario::SustainedS),
        ("W_to_S", "light", light, RevScenario::WalkToS),
        ("W_to_S", "heavy", heavy, RevScenario::WalkToS),
        ("Run_to_S", "light", light, RevScenario::RunToS),
        ("Run_to_S", "heavy", heavy, RevScenario::RunToS),
        ("S_plus_A", "light", light, RevScenario::SPlusLeft),
        ("S_plus_A", "heavy", heavy, RevScenario::SPlusLeft),
        ("S_plus_D", "light", light, RevScenario::SPlusRight),
        ("S_plus_D", "heavy", heavy, RevScenario::SPlusRight),
        ("S_micro_rough", "light", light, RevScenario::SRough),
        ("S_slope_8deg", "light", light, RevScenario::SSlope8),
        ("S_to_Stand", "light", light, RevScenario::SToStand),
        ("S_to_Stand", "heavy", heavy, RevScenario::SToStand),
        ("S_to_W", "light", light, RevScenario::SToWalk),
        ("S_to_W", "heavy", heavy, RevScenario::SToWalk),
    ];

    for (name, variant, bundle, scen) in cases {
        let mut rt = new_runtime(bundle, registry, ort_path, GooseSpawnSpec::default(), false);
        match scen {
            RevScenario::SRough => add_open_rough_flat_plates(&mut rt, 909),
            RevScenario::SSlope8 => {
                // Reverse backing onto a gentle 8 deg ramp placed behind spawn.
                let ang = -8.0_f32.to_radians();
                let c = f64::from(ang.cos());
                let s = f64::from(ang.sin());
                let half_t = 0.15_f64;
                let half_l = 2.5_f64;
                // Top surface runs from x=-0.5 backwards at +8 deg rise (so higher behind).
                let cx = -0.5 - half_l * c + half_t * (-s);
                let cy = half_l * (-s) - half_t * c;
                let rot = quat_from_axis_angle([0.0, 0.0, 1.0], ang);
                add_static_box_rt(&mut rt, [cx, cy, 0.0], [half_l as f32, half_t as f32, 3.0], rot, 0.78);
                rt.world.optimize_broadphase();
            }
            _ => {}
        }
        for _ in 0..25 {
            rt.step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
                .expect("warmup");
        }
        let (_, _, _, f0) = rt.collect_sensors(1.0).expect("f0");
        let x0 = f0.root_pos_source[0];
        let mut prev_yaw = yaw_from_source_quat_wxyz(f0.root_rot_source_wxyz);
        let mut accum_yaw = 0.0_f32;
        let mut min_up_z = 1.0_f32;
        let mut end_up_z = 1.0_f32;
        let mut min_com_h = f0.com_height_m;
        let mut saw_loco_manip = false;
        let mut max_abs_pitch_rate = 0.0_f32;
        let mut fail_tick = None;
        let mut fail_note = None;

        let total_ticks: usize = match scen {
            RevScenario::SustainedS => 500, // 10 s
            RevScenario::WalkToS => 400,    // 2.5 s W + 5.5 s S
            RevScenario::RunToS => 550,     // 3.5 s Run + 7.5 s S
            RevScenario::SPlusLeft | RevScenario::SPlusRight => 350, // 7 s
            RevScenario::SRough | RevScenario::SSlope8 => 400,       // 8 s
            RevScenario::SToStand | RevScenario::SToWalk => 400,     // 4 s S + 4 s Stand/W
        };
        let target_s = (total_ticks as f32) * POLICY_DT;
        let mut survived_s = 0.0_f32;
        let mut rev_start_x = x0;
        let mut rev_end_x = x0;

        for tick in 0..total_ticks {
            let (vx, vyaw, sprint) = match scen {
                RevScenario::SustainedS | RevScenario::SRough | RevScenario::SSlope8 => (-0.30, 0.0, false),
                RevScenario::WalkToS => {
                    if tick < 125 {
                        (0.45, 0.0, false)
                    } else {
                        (-0.30, 0.0, false)
                    }
                }
                RevScenario::RunToS => {
                    if tick < 175 {
                        (0.85, 0.0, true)
                    } else {
                        (-0.30, 0.0, false)
                    }
                }
                RevScenario::SPlusLeft => (-0.30, 0.55, false),
                RevScenario::SPlusRight => (-0.30, -0.55, false),
                RevScenario::SToStand => {
                    if tick < 200 { (-0.30, 0.0, false) } else { (0.0, 0.0, false) }
                }
                RevScenario::SToWalk => {
                    if tick < 200 { (-0.30, 0.0, false) } else { (0.45, 0.0, false) }
                }
            };
            let (sensors, s15, _, _) = rt.collect_sensors(1.0).expect("s");
            max_abs_pitch_rate = max_abs_pitch_rate.max(sensors.ang_vel_body[1].abs());
            let res = rt
                .step_velocity_3c(
                    1.0,
                    vx,
                    0.0,
                    vyaw,
                    None,
                    [0.0; 6],
                    None,
                    None,
                    V3StepOptions {
                        sprint,
                        ..V3StepOptions::default()
                    },
                )
                .expect("rev step");
            let up = res.body_frame.up_z;
            min_up_z = min_up_z.min(up);
            end_up_z = up;
            min_com_h = min_com_h.min(res.body_frame.com_height_m);
            if res.telemetry.active_policy == V3PolicySlot::LocoManip {
                saw_loco_manip = true;
            }
            if matches!(scen, RevScenario::WalkToS) && tick == 124 {
                rev_start_x = res.body_frame.root_pos_source[0];
            }
            if matches!(scen, RevScenario::RunToS) && tick == 174 {
                rev_start_x = res.body_frame.root_pos_source[0];
            }
            rev_end_x = res.body_frame.root_pos_source[0];

            let yaw = yaw_from_source_quat_wxyz(res.body_frame.root_rot_source_wxyz);
            let mut dyaw = yaw - prev_yaw;
            while dyaw > PI {
                dyaw -= 2.0 * PI;
            }
            while dyaw < -PI {
                dyaw += 2.0 * PI;
            }
            accum_yaw += dyaw;
            prev_yaw = yaw;
            survived_s = ((tick + 1) as f32) * POLICY_DT;
            if up < 0.65 && fail_tick.is_none() {
                fail_tick = Some(tick);
                fail_note = Some(format!(
                    "skill={} gait={} bridge={} cmd_vx={:.2} cmd_vyaw={:.2} bvx={:.2} bvy={:.2} up={:.3} com_h={:.3} pr={:.2}",
                    res.telemetry.active_skill,
                    res.telemetry.gait_state.as_str(),
                    res.telemetry.omni_bridge_active,
                    res.telemetry.cmd_vx,
                    res.telemetry.cmd_vyaw,
                    s15.vel_body_mps[0],
                    s15.vel_body_mps[1],
                    up,
                    res.body_frame.com_height_m,
                    sensors.ang_vel_body[1]
                ));
            }
            if up < 0.50 {
                break;
            }
        }
        let delta_x = match scen {
            RevScenario::WalkToS | RevScenario::RunToS => rev_end_x - rev_start_x,
            _ => rev_end_x - x0,
        };
        let passed = survived_s >= target_s - 0.05
            && min_up_z >= 0.85
            && end_up_z >= 0.92
            && saw_loco_manip
            && match scen {
                RevScenario::SustainedS => delta_x <= -1.2,
                RevScenario::WalkToS | RevScenario::RunToS => delta_x <= -0.15,
                RevScenario::SPlusLeft => accum_yaw > 0.5,
                RevScenario::SPlusRight => accum_yaw < -0.5,
                _ => true,
            };
        let rep = Gate9ReverseTrial {
            scenario: name,
            variant,
            survived_s,
            target_s,
            min_up_z,
            end_up_z,
            delta_x_m: delta_x,
            delta_yaw_rad: accum_yaw,
            min_com_h_m: min_com_h,
            saw_loco_manip,
            max_abs_pitch_rate,
            fail_tick,
            fail_note,
            passed,
        };
        println!(
            "  [Gate9 {:15} {:5}] surv={:.2}/{:.1}s min_up={:.4} end_up={:.4} dx={:+.2}m dyaw={:+.2}rad pr={:.2} wbc={} -> {}{}",
            rep.scenario,
            rep.variant,
            rep.survived_s,
            rep.target_s,
            rep.min_up_z,
            rep.end_up_z,
            rep.delta_x_m,
            rep.delta_yaw_rad,
            rep.max_abs_pitch_rate,
            rep.saw_loco_manip,
            if rep.passed { "PASS" } else { "FAIL" },
            rep.fail_note.as_deref().map(|s| format!(" | {s}")).unwrap_or_default()
        );
        out.push(rep);
    }
    out
}

fn default_output_path() -> PathBuf {
    let mut cur = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    loop {
        if cur.join("Cargo.toml").is_file() && cur.join("crates").is_dir() {
            return cur
                .join("artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_4skill_sim2sim_gate.json");
        }
        let nested = cur.join("Bevy_Sim2Sim");
        if nested.join("Cargo.toml").is_file() {
            return nested
                .join("artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_4skill_sim2sim_gate.json");
        }
        if !cur.pop() {
            break;
        }
    }
    PathBuf::from("artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_4skill_sim2sim_gate.json")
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
    let v3_root = find_default_v3_artifacts_root().expect("frozen Goose V3 ONNX root exists");
    let ort_path = find_default_ort_dylib().expect("onnxruntime.dll auto-discovered");

    let light = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Light)
        .expect("light bundle loads");
    let heavy = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Heavy)
        .expect("heavy bundle loads");
    let registry = GooseV3PolicyRegistry::discover(&v3_root).expect("V3 manifest discovery");
    assert!(
        registry.standup.is_some()
            && registry.locomotion.is_some()
            && registry.run.is_some()
            && registry.loco_manip.is_some(),
        "all 4 certified V3 ONNX models must be present"
    );

    let diag_only = std::env::args().any(|a| a == "--diag-only");
    println!("=== M1-B: Live 4-Skill Goose V3 ONNX Sim2Sim Gate in Jolt 5.6.0 (200 Hz) ===");
    println!("ORT dylib: {}", ort_path.display());

    let (gate1_walk, gate1_passed, gate2_sprint_brake, gate2_passed, gate3_omni_crouch, gate3_passed, gate4_hot_transitions, gate4_passed, gate5_standup, gate5_passed, gate6_cargo_pickup, gate6_passed, gate7_bonus_truck_walk, gate7_passed) = if diag_only {
        (
            Vec::new(), true,
            Vec::new(), true,
            Vec::new(), true,
            Vec::new(), true,
            Vec::new(), true,
            Gate6CargoContactReport {
                cargo_kind: "skipped",
                cargo_mass_kg: 0.0,
                min_up_z: 1.0,
                min_com_h_m: 0.0,
                box_start_pos_src: [0.0; 3],
                box_end_pos_src: [0.0; 3],
                box_displacement_m: 0.0,
                box_max_speed_mps: 0.0,
                max_hb_force_n: 0.0,
                all_finite: true,
                passed: true,
            }, true,
            Gate7TruckWalkReport {
                truck_travel_m: 0.0,
                truck_lateral_turn_m: 0.0,
                goose_relative_fwd_walk_m: 0.0,
                min_up_z: 1.0,
                end_up_z: 1.0,
                min_clearance_m: 0.0,
                avg_proxy_jy_ns: 0.0,
                expected_jy_ns: 0.0,
                impulse_rel_err: 0.0,
                micro_substep_mean_ms: 0.0,
                micro_substep_p95_ms: 0.0,
                passed: true,
            }, true,
        )
    } else {
        println!("\n[Gate 1] open_rough_flat Walk (14 s W + 8 s W+A / W+D, light & heavy)...");
        let g1 = run_gate1(&light, &heavy, &registry, &ort_path);
        let g1_ok = g1.iter().all(|t| t.passed);

        println!("\n[Gate 2] Shift+W Sprint + Release-W 0-Faceplant Braking (4 phases)...");
        let g2 = run_gate2(&light, &registry, &ort_path);
        let g2_ok = g2.iter().all(|p| p.passed);

        println!("\n[Gate 3] S / Q / E / C Omni & Deep Squat via loco_manip_wbc_v3.onnx...");
        let g3 = run_gate3(&light, &registry, &ort_path);
        let g3_ok = g3.iter().all(|c| c.passed);

        println!("\n[Gate 4] 14-Step Live Hot-Transition Sequence (light & heavy)...");
        let g4 = run_gate4(&light, &heavy, &registry, &ort_path);
        let g4_ok = g4.iter().all(|r| r.passed);

        println!("\n[Gate 5] F / Fallen Autonomous StandUp via standup_v3.onnx...");
        let g5 = run_gate5(&light, &registry, &ort_path);
        let g5_ok = g5.iter().all(|s| s.passed);

        println!("\n[Gate 6] Co-Mass Standard Cargo Box Contact + loco_manip Reach...");
        let g6 = run_gate6(&light, &registry, &ort_path);
        let g6_ok = g6.passed;

        println!("\n[Gate 7 BONUS] Live ONNX Walk on Accelerating/Turning 20-ton Truck Deck...");
        let g7 = run_gate7(&light, &registry, &ort_path);
        let g7_ok = g7.passed;
        (g1, g1_ok, g2, g2_ok, g3, g3_ok, g4, g4_ok, g5, g5_ok, g6, g6_ok, g7, g7_ok)
    };

    println!("\n[Gate 8] Issue #4: Shift+W Sprint Terrain/Stability Auto-Fallback to Walk...");
    let gate8_sprint_terrain_fallback =
        run_gate8_sprint_fallback(&light, &heavy, &registry, &ort_path);
    let gate8_passed = gate8_sprint_terrain_fallback.iter().all(|t| t.passed);

    println!("\n[Gate 9] Issue #5: Reverse (S) / W->S / Run->S / S+A/D / Slope / Release...");
    let gate9_reverse_stability =
        run_gate9_reverse_stability(&light, &heavy, &registry, &ort_path);
    let gate9_passed = gate9_reverse_stability.iter().all(|t| t.passed);

    let all_gates_passed = gate1_passed
        && gate2_passed
        && gate3_passed
        && gate4_passed
        && gate5_passed
        && gate6_passed
        && gate7_passed
        && gate8_passed
        && gate9_passed;

    let report = M1Sim2SimGateReport {
        phase: "m1_jolt_4skill_sim2sim_gate",
        abi_version: 1,
        patch_flags_hex: format!("0x{patch_flags:02X}"),
        physics_hz: 200,
        policy_hz: POLICY_HZ as u32,
        ort_dylib: ort_path.display().to_string(),
        gate1_walk,
        gate1_passed,
        gate2_sprint_brake,
        gate2_passed,
        gate3_omni_crouch,
        gate3_passed,
        gate4_hot_transitions,
        gate4_passed,
        gate5_standup,
        gate5_passed,
        gate6_cargo_pickup,
        gate6_passed,
        gate7_bonus_truck_walk,
        gate7_passed,
        gate8_sprint_terrain_fallback,
        gate8_passed,
        gate9_reverse_stability,
        gate9_passed,
        all_gates_passed,
    };

    let output_path = default_output_path();
    let pretty = serde_json::to_string_pretty(&report).expect("serialize M1-B JSON");
    if !diag_only {
        write_atomic_json(&output_path, &pretty).expect("write M1-B JSON");
    }
    println!(
        "\n=== SUMMARY: G1={} G2={} G3={} G4={} G5={} G6={} G7={} G8={} G9={} => ALL={} ===",
        gate1_passed,
        gate2_passed,
        gate3_passed,
        gate4_passed,
        gate5_passed,
        gate6_passed,
        gate7_passed,
        gate8_passed,
        gate9_passed,
        all_gates_passed
    );
    if !diag_only {
        println!("Wrote {}", output_path.display());
    }
    if !all_gates_passed {
        std::process::exit(1);
    }
}
