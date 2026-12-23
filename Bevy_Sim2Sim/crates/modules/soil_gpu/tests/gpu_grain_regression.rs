//! Headless `wgpu 30` GPU regression suite for `soil_gpu_minigame` (#524).
//!
//! Covers:
//! (a) WGSL shader validation & compilation under `naga 30` / `wgpu 30`;
//! (b) Resting grains on flat ground have ZERO spontaneous upward jump (`vy < 0.05 m/s` / 20 ticks);
//! (c) Material restitution differentiates Dirt / Sand / Gravel cleanly;
//! (d) Swept bulldozer blade pushes grains forward and returns opposing 3D force & torque;
//! (e) Settled grains after `0.1 s` dwell emit `GrainDepositEvent`s (and zero when blocked by a stationary plate!);
//! (f) Light-robot impulse clamp caps `|dv| <= 0.15 * g * dt_macro` while leaving bulldozer blade raw.

use soil_gpu_minigame::{
    FEEDBACK_BUFFER_BYTES, GrainFeedbackConfig, GrainToolDescriptor, GrainToolKind,
    SoilGpuConfig, SoilGpuRunner, clamp_tool_feedback, validate_grain_render_wgsl,
    validate_soil_wgsl,
};
use soil_sim_minigame::{GpuGrainState, SoilMaterial, TERRAIN_CELL_COUNT};

fn make_grain(pos: [f32; 3], vel: [f32; 3], mat: SoilMaterial, serial: u32) -> GpuGrainState {
    let spec = mat.spec();
    let (mat_id, mass) = match mat {
        SoilMaterial::Dirt => (0, 1.0),
        SoilMaterial::Clay => (2, 1.0),
        SoilMaterial::Sand => (3, 1.0),
        SoilMaterial::Gravel => (4, 1.125),
    };
    GpuGrainState {
        pos_radius: [pos[0], pos[1], pos[2], 0.05],
        vel_mass: [vel[0], vel[1], vel[2], mass],
        start_substep: [pos[0], pos[1], pos[2], 0.0],
        spin_angle: [0.0; 4],
        tag: [serial, mat_id, 0, 0],
        law: [
            spec.friction_static,
            spec.friction_kinetic,
            spec.rolling_resistance,
            spec.bond_pa,
        ],
        aux: [0.0, 0.12, 0.0, 10.0],
        burial: [0.0; 4],
        still_ref: [0.0; 4],
    }
}

fn flat_hf() -> Vec<f32> {
    vec![0.0_f32; TERRAIN_CELL_COUNT]
}

fn small_cfg(capacity: u32) -> SoilGpuConfig {
    SoilGpuConfig {
        grain_capacity: capacity,
        ..SoilGpuConfig::default()
    }
}

#[test]
fn a_wgsl_validates_under_naga_30_and_compiles_under_wgpu_30() {
    let module = validate_soil_wgsl().expect("naga 30 WGSL validation failed");
    assert!(module.entry_points.len() >= 5);
    assert!(FEEDBACK_BUFFER_BYTES < 4096);
    let _runner = SoilGpuRunner::new_headless(small_cfg(256)).expect("wgpu 30 headless init");
}

#[test]
fn b_resting_grains_have_zero_spontaneous_upward_jump() {
    let runner = SoilGpuRunner::new_headless(small_cfg(256)).expect("runner");
    runner.upload_heightfield(&flat_hf()).expect("hf");
    let grains: Vec<GpuGrainState> = (0..16)
        .map(|i| {
            let x = (i % 4) as f32 * 0.25 - 0.375;
            let z = (i / 4) as f32 * 0.25 - 0.375;
            make_grain([x, 0.05, z], [0.0; 3], SoilMaterial::Dirt, i + 1)
        })
        .collect();
    runner.upload_grains(0, &grains).expect("upload");

    let mut max_vy = 0.0_f32;
    for _ in 0..20 {
        let _fb = runner.step_macro(&[]).expect("step");
        let after = runner.read_grains_debug(16).expect("read");
        for g in &after {
            max_vy = max_vy.max(g.vel_mass[1]);
        }
    }
    println!("GPU RESTING MAX_VY={max_vy:.5} m/s");
    assert!(max_vy < 0.05, "spontaneous upward jump detected: max_vy={max_vy}");
}

#[test]
fn c_material_restitution_differentiates_dirt_sand_gravel() {
    let runner = SoilGpuRunner::new_headless(small_cfg(128)).expect("runner");
    runner.upload_heightfield(&flat_hf()).expect("hf");
    let grains = [
        make_grain([-1.0, 0.35, 0.0], [0.0, -3.5, 0.0], SoilMaterial::Dirt, 1),
        make_grain([0.0, 0.35, 0.0], [0.0, -3.5, 0.0], SoilMaterial::Sand, 2),
        make_grain([1.0, 0.35, 0.0], [0.0, -3.5, 0.0], SoilMaterial::Gravel, 3),
    ];
    runner.upload_grains(0, &grains).expect("upload");

    let mut max_vy = [0.0_f32; 3];
    for _ in 0..10 {
        let _ = runner.step_macro(&[]).expect("step");
        let state = runner.read_grains_debug(3).expect("read");
        for k in 0..3 {
            max_vy[k] = max_vy[k].max(state[k].vel_mass[1]);
        }
    }
    println!(
        "GPU RESTITUTION PEAK VY: dirt={:.3} sand={:.3} gravel={:.3}",
        max_vy[0], max_vy[1], max_vy[2]
    );
    assert!(max_vy[1] > max_vy[0] + 0.05, "expected sand > dirt: {max_vy:?}");
    assert!(max_vy[2] > max_vy[1] + 0.08, "expected gravel > sand: {max_vy:?}");
}

#[test]
fn d_swept_bulldozer_blade_pushes_grains_and_returns_opposing_force_and_torque() {
    let runner = SoilGpuRunner::new_headless(small_cfg(256)).expect("runner");
    runner.upload_heightfield(&flat_hf()).expect("hf");
    // Cluster of resting grains along Z = -0.35 m.
    let grains: Vec<GpuGrainState> = (0..12)
        .map(|i| {
            let x = (i as f32 - 5.5) * 0.18;
            make_grain([x, 0.05, -0.35], [0.0; 3], SoilMaterial::Dirt, i + 1)
        })
        .collect();
    runner.upload_grains(0, &grains).expect("upload");

    // Bulldozer blade sweeping forward along -Z (from z = -0.10 to z = -0.55).
    let blade = GrainToolDescriptor {
        kind: GrainToolKind::DozerBlade,
        edge_world: [0.0, 0.02, -0.55],
        right_world: [1.0, 0.0, 0.0],
        up_world: [0.0, 1.0, 0.0],
        front_world: [0.0, 0.0, -1.0],
        motion_world: [0.0, 0.0, -0.45],
        size: [2.04, 1.263, 0.067],
        mass_kg: 19_170.0,
        ..GrainToolDescriptor::default()
    };

    let fb = runner.step_macro(&[blade]).expect("blade step");
    let after = runner.read_grains_debug(12).expect("read");
    let min_z = after.iter().map(|g| g.pos_radius[2]).fold(f32::INFINITY, f32::min);
    let imp = fb.tool_impulses[0];
    println!(
        "GPU BLADE PUSH: min_z={min_z:.3} force={:?} torque={:?} clamped={}",
        imp.avg_force_n, imp.avg_torque_nm, imp.clamped
    );
    assert!(min_z < -0.50, "expected grains pushed past -0.50m, got min_z={min_z}");
    assert!(!imp.clamped, "19.17t bulldozer blade must receive raw unclamped feedback");
    assert!(
        imp.avg_force_n[2] > 1.0,
        "expected opposing +Z force on -Z-sweeping blade, got {:?}",
        imp.avg_force_n
    );
    let torque_mag = (imp.avg_torque_nm[0].powi(2)
        + imp.avg_torque_nm[1].powi(2)
        + imp.avg_torque_nm[2].powi(2))
    .sqrt();
    assert!(torque_mag > 0.05, "expected non-zero blade torque, got {torque_mag}");
}

#[test]
fn e_settled_grains_emit_deposits_after_dwell_and_zero_when_blocked_by_plate() {
    // Part 1: Clear ground -> deposits emitted after 0.1 s dwell (5+ ticks + 4 sleep ticks).
    let runner = SoilGpuRunner::new_headless(small_cfg(128)).expect("runner");
    runner.upload_heightfield(&flat_hf()).expect("hf");
    let grains: Vec<GpuGrainState> = (0..6)
        .map(|i| make_grain([i as f32 * 0.30, 0.05, 0.0], [0.0; 3], SoilMaterial::Sand, i + 1))
        .collect();
    runner.upload_grains(0, &grains).expect("upload");

    let mut total_deposits = 0_usize;
    let mut last_awake = 999_u32;
    for _ in 0..10 {
        let fb = runner.step_macro(&[]).expect("step");
        total_deposits += fb.deposits.len();
        last_awake = fb.awake_grains;
    }
    let after_dep = runner.read_grains_debug(6).expect("read after deposits");
    let live_after = after_dep.iter().filter(|g| g.pos_radius[3] > 0.0).count();
    println!("GPU DEPOSITS CLEAR={total_deposits} live_after={live_after} awake_after={last_awake}");
    assert_eq!(total_deposits, 6, "each deposited grain must hand off exactly 1-to-1");
    assert_eq!(live_after, 0, "deposited slots must be tombstoned");
    assert_eq!(last_awake, 0, "awake_grains must be 0 after all grains deposit");

    // Part 2: Stationary blocking plate overhead -> ZERO deposits!
    runner.upload_grains(0, &grains).expect("re-upload");
    let plate = GrainToolDescriptor {
        kind: GrainToolKind::BoxCollider,
        edge_world: [0.75, 0.18, 0.0],
        size: [1.5, 0.05, 0.5],
        motion_world: [0.0; 3],
        ..GrainToolDescriptor::default()
    };
    let mut blocked_deposits = 0_usize;
    let mut blocked_awake = 0_u32;
    for _ in 0..10 {
        let fb = runner.step_macro(&[plate]).expect("blocked step");
        blocked_deposits += fb.deposits.len();
        blocked_awake = fb.awake_grains;
    }
    println!("GPU DEPOSITS BLOCKED_BY_PLATE={blocked_deposits} awake={blocked_awake}");
    assert_eq!(blocked_deposits, 0, "stationary plate must block all deposits");
    assert_eq!(blocked_awake, 6, "grains under stationary plate stay awake/blocked");

    // Part 3: Sleeping grain wakes and falls immediately when terrain beneath is excavated.
    let mut sleeping = make_grain([0.0, 0.05, 0.0], [0.0; 3], SoilMaterial::Dirt, 99);
    sleeping.tag[2] = 10; // sleeping
    runner.upload_grains(0, &[sleeping]).expect("upload sleeping");
    runner.upload_heightfield(&vec![-0.30_f32; TERRAIN_CELL_COUNT]).expect("excavated hf");
    let fb_wake = runner.step_macro(&[]).expect("wake step");
    let woke = runner.read_grains_debug(1).expect("read woke");
    println!(
        "GPU EXCAVATION WAKE: y={:.4} vy={:.4} still_ticks={} awake={}",
        woke[0].pos_radius[1], woke[0].vel_mass[1], woke[0].tag[2], fb_wake.awake_grains
    );
    assert!(woke[0].pos_radius[1] < 0.049, "sleeping grain failed to drop over excavated terrain");
    assert!(fb_wake.awake_grains >= 1, "excavated grain must count as awake");
}

#[test]
fn f_light_robot_impulse_clamp_caps_dv_strictly() {
    let cfg = GrainFeedbackConfig::default();
    let dt_macro = 0.02_f32;
    let robot_mass = 16.348_f32; // Goose light
    let raw_j = [500.0_f32, 300.0_f32, -200.0_f32];
    let raw_t = [50.0_f32, 20.0_f32, 10.0_f32];

    let (cj, ct, clamped) =
        clamp_tool_feedback(GrainToolKind::LightRobot, robot_mass, dt_macro, raw_j, raw_t, cfg);
    assert!(clamped);
    let dv = (cj[0].powi(2) + cj[1].powi(2) + cj[2].powi(2)).sqrt() / robot_mass;
    let limit = 0.15 * 9.81 * dt_macro;
    assert!(
        dv <= limit + 1e-5,
        "light robot |dv|={dv} exceeded limit={limit}"
    );
    assert!(ct[0] < raw_t[0]);

    // Bulldozer blade receives 100% raw impulse and torque.
    let (bj, bt, b_clamped) =
        clamp_tool_feedback(GrainToolKind::DozerBlade, 19_170.0, dt_macro, raw_j, raw_t, cfg);
    assert!(!b_clamped);
    assert_eq!(bj, raw_j);
    assert_eq!(bt, raw_t);
}

#[test]
fn g_ping_pong_async_readback_and_grain_render_wgsl_validate() {
    let render_mod = validate_grain_render_wgsl().expect("naga 30 grain_instanced.wgsl valid");
    assert_eq!(render_mod.entry_points.len(), 2);

    let mut runner = SoilGpuRunner::new_headless(small_cfg(128)).expect("runner");
    runner.upload_heightfield(&flat_hf()).expect("hf");
    let grains: Vec<GpuGrainState> = (0..4)
        .map(|i| make_grain([i as f32 * 0.30, 0.05, 0.0], [0.0; 3], SoilMaterial::Sand, i + 1))
        .collect();
    runner.upload_grains(0, &grains).expect("upload");

    // Pump 12 async ping-pong frames alternating staging slots 0 and 1 (zero wait_indefinitely).
    let mut submitted = 0_usize;
    let mut slots_seen = [false; 2];
    let mut collected_packets = 0_usize;
    let mut total_deposits = 0_usize;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while collected_packets < 12 && std::time::Instant::now() < deadline {
        if submitted < 12 {
            if let Some(slot) = runner.submit_macro_async(&[]).expect("async submit") {
                slots_seen[slot] = true;
                submitted += 1;
            }
        }
        for fb in runner.drain_ready_async() {
            collected_packets += 1;
            total_deposits += fb.deposits.len();
        }
        if collected_packets < 12 {
            std::thread::sleep(std::time::Duration::from_micros(250));
        }
    }
    println!(
        "GPU ASYNC PING-PONG: submitted={submitted} collected={collected_packets} slots={slots_seen:?} deposits={total_deposits}"
    );
    assert_eq!(submitted, 12);
    assert_eq!(collected_packets, 12);
    assert!(slots_seen[0] && slots_seen[1], "expected both ping-pong staging slots used");
    assert_eq!(total_deposits, 4, "expected exact 1-to-1 async deposit handoff");
}
