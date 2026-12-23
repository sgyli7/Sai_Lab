//! Integration tests for `jolt_physics_minigame`:
//! 1. ABI version, P1-P5+f64 flags, multi-world isolation, 1000 km f64, non-PoT 384x384 HeightField
//! 2. Goose V0.3R3 `light` and `heavy` 200 Hz standing settle from frozen `GooseBundle` + 17x11 scan
//! 3. `NestedPhysicsCoordinator`: 20-ton multi-joint truck (50 Hz) <-> Goose (200 Hz) + cargo promotion
//! 4. Live 4-skill `GooseJoltRuntime` (all 4 certified ONNX models on real Jolt 200 Hz physics)

use jolt_physics_minigame::{
    GooseCargoKind, GooseJoltArticulation, GooseJoltConfig, GooseJoltRuntime, JoltBodyDesc,
    JoltBodyPose, JoltHeightFieldConfig, JoltHingeDesc, JoltMassOverride, JoltMotionType,
    JoltObjectLayer, JoltShape, JoltWorld, JoltWorldConfig, NestedCoordinatorConfig,
    NestedPhysicsCoordinator, PhysicsTopology, check_jolt_abi, spawn_cargo_box,
};
use robot_minigame::goose::{
    GooseBundle, GooseMode, GooseV3PolicyRegistry, GooseVariant, SKILL_STANDUP, V3_BEAK_AXIS,
    V3_HEIGHT_SCAN_NY, V3_NUM_JOINTS, V3PolicySlot, V3SafetyConfig, V3StepOptions,
    default_handoff_bundle_root, find_default_ort_dylib, find_default_v3_artifacts_root,
};

#[test]
fn abi_version_patches_multiworld_f64_and_non_pot_heightfield() {
    let flags = check_jolt_abi().expect("sai_jolt ABI valid");
    assert_eq!(
        flags,
        jolt_physics_minigame::ffi::SAI_JOLT_ALL_PATCH_FLAGS,
        "expected P1-P6 + DOUBLE_PRECISION (0x7F)"
    );

    let c1 = JoltWorldConfig {
        num_worker_threads: 2,
        gravity: [0.0, -9.81, 0.0],
        ..JoltWorldConfig::default()
    };
    let c2 = JoltWorldConfig {
        num_worker_threads: 0,
        gravity: [0.0, -1.62, 0.0],
        ..JoltWorldConfig::default()
    };
    let mut w1 = JoltWorld::new(c1).expect("w1");
    let mut w2 = JoltWorld::new(c2).expect("w2");

    let shared_box = JoltShape::new_box([0.25, 0.25, 0.25], 0.01).expect("box");
    let desc = JoltBodyDesc {
        shape: Some(shared_box.clone()),
        pos: [1_000_000.123_456, 10.0, -500_000.654_321],
        motion_type: JoltMotionType::Dynamic,
        object_layer: JoltObjectLayer::CargoProp,
        mass_override: JoltMassOverride::ProvideMass { mass_kg: 2.0 },
        allow_sleeping: false,
        ..JoltBodyDesc::default()
    };
    let b1 = w1.create_body(&desc).expect("b1");
    let b2 = w2.create_body(&desc).expect("b2");

    let dt = 0.01_f32;
    for _ in 0..50 {
        w1.step(dt, 1).expect("w1 step");
        w2.step(dt, 1).expect("w2 step");
    }
    let p1 = w1.body_pose(b1).expect("p1");
    let p2 = w2.body_pose(b2).expect("p2");

    let n = 50.0_f64;
    let exp_y1 = 10.0 - 9.81 * (dt as f64) * (dt as f64) * n * (n + 1.0) * 0.5;
    let exp_y2 = 10.0 - 1.62 * (dt as f64) * (dt as f64) * n * (n + 1.0) * 0.5;
    assert!((p1.pos[1] - exp_y1).abs() < 1e-4, "w1 y={} exp={exp_y1}", p1.pos[1]);
    assert!((p2.pos[1] - exp_y2).abs() < 1e-4, "w2 y={} exp={exp_y2}", p2.pos[1]);
    assert!((p1.pos[0] - 1_000_000.123_456).abs() < 1e-6);
    assert!((p2.pos[2] - (-500_000.654_321)).abs() < 1e-6);

    // P5 non-PoT 384x384 (96 blocks of 4) local height edit via safe Rust wrapper.
    let n_hf = 384_u32;
    let step = 0.25_f32;
    let off = -0.5 * ((n_hf - 1) as f32) * step;
    let mut hf = JoltShape::new_heightfield(&JoltHeightFieldConfig {
        samples: vec![0.0_f32; (n_hf * n_hf) as usize],
        sample_count: n_hf,
        offset: [off, 0.0, off],
        scale: [step, 1.0, step],
        min_height_value: -6.0,
        max_height_value: 20.0,
        block_size: 4,
        bits_per_sample: 16,
        active_edge_cos_angle: 0.996_195,
    })
    .expect("hf 384x384");
    let hf_id = w1
        .create_body(&JoltBodyDesc {
            shape: Some(hf.clone()),
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::DynamicTerrain,
            ..JoltBodyDesc::default()
        })
        .expect("hf body");
    hf.heightfield_set_heights(256, 256, 8, 8, &vec![4.0_f32; 64], 8)
        .expect("set heights");
    w1.notify_shape_changed(hf_id, false, false);
    w1.optimize_broadphase();

    let wx = f64::from(off) + 260.0 * f64::from(step);
    let wz = f64::from(off) + 260.0 * f64::from(step);
    let hit = w1
        .cast_ray(
            [wx, 15.0, wz],
            [0.0, -30.0, 0.0],
            JoltObjectLayer::DynamicTerrain.bit(),
        )
        .expect("raycast");
    assert!(hit.hit);
    assert!((hit.hit_pos[1] - 4.0).abs() < 0.02, "got y={}", hit.hit_pos[1]);
    let q_local = hf
        .heightfield_get_height_at(wx as f32, wz as f32)
        .expect("height_at");
    assert!((q_local - 4.0).abs() < 0.02);
}

#[test]
fn goose_light_and_heavy_bundle_stand_settle_200hz_and_scan() {
    let bundle_root = default_handoff_bundle_root().expect("frozen Goose bundle root exists");

    for variant in [GooseVariant::Light, GooseVariant::Heavy] {
        let bundle = GooseBundle::load_from_bundle_root(&bundle_root, variant).expect("bundle");
        let wcfg = JoltWorldConfig {
            num_worker_threads: 0,
            num_velocity_steps: 20,
            num_position_steps: 4,
            penetration_slop: 0.001,
            speculative_contact_dist: 0.004,
            allow_sleeping: false,
            ..JoltWorldConfig::default()
        };
        let mut world = JoltWorld::new(wcfg).expect("world");

        // Flat floor at y = -0.001, +10 cm step at x = +0.60, overhang beam at y = +0.90
        let floor_shape = JoltShape::new_box([10.0, 0.25, 10.0], 0.002).expect("floor");
        world
            .create_body(&JoltBodyDesc {
                shape: Some(floor_shape),
                pos: [0.0, -0.251, 0.0],
                motion_type: JoltMotionType::Static,
                object_layer: JoltObjectLayer::StaticFloor,
                friction: 0.65,
                ..JoltBodyDesc::default()
            })
            .expect("floor body");
        let step_shape = JoltShape::new_box([0.25, 0.05, 1.0], 0.002).expect("step");
        world
            .create_body(&JoltBodyDesc {
                shape: Some(step_shape),
                pos: [0.60, 0.049, 0.0],
                motion_type: JoltMotionType::Static,
                object_layer: JoltObjectLayer::StaticFloor,
                friction: 0.65,
                ..JoltBodyDesc::default()
            })
            .expect("step body");
        let ov_shape = JoltShape::new_box([0.40, 0.04, 0.50], 0.002).expect("overhang");
        world
            .create_body(&JoltBodyDesc {
                shape: Some(ov_shape),
                pos: [0.20, 0.90, 0.0],
                motion_type: JoltMotionType::Static,
                object_layer: JoltObjectLayer::Overhang,
                friction: 0.65,
                ..JoltBodyDesc::default()
            })
            .expect("overhang body");

        let mut art = GooseJoltArticulation::from_bundle(
            &mut world,
            &bundle,
            [0.0, 0.0, 0.0],
            &GooseJoltConfig::default(),
        )
        .expect("articulation");
        world.optimize_broadphase();

        art.set_joint_targets(&[0.0; V3_NUM_JOINTS]).expect("targets");
        for _ in 0..400 {
            world.step(0.005, 1).expect("step 200Hz");
        }
        let st = art.read_raw_state().expect("read state");
        let com_y = art.whole_body_com_y(&st);
        let frame = art
            .snapshot_body_frame(&st, (com_y - (-0.001)) as f32, 2.0)
            .expect("body frame");

        assert_eq!(frame.body_names.len(), 21);
        assert_eq!(frame.poses_engine.len(), 21);
        assert_eq!(frame.poses_source.len(), 21);
        assert!(frame.up_z > 0.99, "{variant:?} up_z={}", frame.up_z);
        assert!(
            (frame.root_pos_engine[1] - 0.015).abs() < 0.003,
            "{variant:?} root_y={}",
            frame.root_pos_engine[1]
        );
        let mg = (bundle.total_mass_kg() * 9.81) as f32;
        let fsum = frame.left_sole_force_n + frame.right_sole_force_n;
        assert!(
            frame.left_sole_force_n > 35.0 && frame.right_sole_force_n > 35.0,
            "{variant:?} L={} R={}",
            frame.left_sole_force_n,
            frame.right_sole_force_n
        );
        assert!((fsum - mg).abs() / mg < 0.05, "{variant:?} sum={fsum} mg={mg}");
        assert!(frame.head_beak_force_n < 0.1, "{variant:?} hb={}", frame.head_beak_force_n);

        // 17x11 height scan ignores robot & overhang and resolves +0.10 m step cleanly.
        let scan = world
            .cast_height_scan_17x11(frame.root_pos_engine, 0.0, 1.5, 3.5, -1.0, 0.6)
            .expect("scan");
        let center_h = scan[4 * V3_HEIGHT_SCAN_NY + 5];
        let step_h = scan[10 * V3_HEIGHT_SCAN_NY + 5];
        assert!((center_h - (-0.001 - frame.root_pos_engine[1] as f32)).abs() < 0.015);
        assert!(((step_h - center_h) - 0.10).abs() < 0.015);
        println!(
            "GOOSE {variant:?}: root_y={:.5}m com_h={:.4}m up_z={:.5} F=[L={:.1}N R={:.1}N sum={:.1}N vs mg={:.1}N] step={:.3}m",
            frame.root_pos_engine[1],
            frame.com_height_m,
            frame.up_z,
            frame.left_sole_force_n,
            frame.right_sole_force_n,
            fsum,
            mg,
            step_h - center_h
        );
    }
}

#[test]
fn nested_physics_coordinator_20t_truck_and_co_mass_cargo_promotion() {
    let bundle_root = default_handoff_bundle_root().expect("frozen Goose bundle root exists");
    let light = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Light).expect("light");
    let robot_mass = light.total_mass_kg() as f32;

    let mut coord = NestedPhysicsCoordinator::new(NestedCoordinatorConfig {
        topology: PhysicsTopology::NestedMultiRate,
        macro_hz: 50,
        micro_hz: 200,
        macro_worker_threads: 2,
        micro_worker_threads: 0,
        co_mass_promotion_ratio: 5.0,
    })
    .expect("coord");

    // Static ground in World_Macro (y = 0)
    let ground_shape = JoltShape::new_box([100.0, 0.25, 100.0], 0.01).expect("ground");
    coord
        .macro_world
        .create_body(&JoltBodyDesc {
            shape: Some(ground_shape),
            pos: [0.0, -0.25, 0.0],
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::StaticFloor,
            friction: 0.45,
            ..JoltBodyDesc::default()
        })
        .expect("ground body");

    // Co-mass cargo promotion check: 0.25 kg cargo promoted into World_Micro, 100 kg stays in Macro.
    assert!(coord.should_promote_cargo(GooseCargoKind::Standard.mass_kg(), robot_mass));
    assert!(!coord.should_promote_cargo(100.0, robot_mass));

    let (light_macro_id, light_shape) = spawn_cargo_box(
        &mut coord.macro_world,
        GooseCargoKind::Standard,
        [20.0, 0.5, 20.0],
        [0.0, 0.0, 0.0, 1.0],
    )
    .expect("spawn cargo");
    let promoted_id = coord
        .promote_cargo_to_micro(
            light_macro_id,
            &light_shape,
            GooseCargoKind::Standard.mass_kg(),
            robot_mass,
            0.75,
            0.0,
        )
        .expect("promote light")
        .expect("light cargo must promote");
    assert_eq!(coord.promoted_cargo().len(), 1);
    assert_eq!(coord.promoted_cargo()[0].micro_body_id, promoted_id);

    let heavy_shape = JoltShape::new_box([0.5, 0.5, 0.5], 0.01).expect("heavy box");
    let heavy_macro_id = coord
        .macro_world
        .create_body(&JoltBodyDesc {
            shape: Some(heavy_shape.clone()),
            pos: [30.0, 0.5, 20.0],
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::CargoProp,
            mass_override: JoltMassOverride::ProvideMass { mass_kg: 100.0 },
            ..JoltBodyDesc::default()
        })
        .expect("heavy body");
    assert!(
        coord
            .promote_cargo_to_micro(heavy_macro_id, &heavy_shape, 100.0, robot_mass, 0.75, 0.0)
            .expect("promote heavy")
            .is_none()
    );

    // 20-ton articulated truck in World_Macro (50 Hz) + zero-copy deck proxy in World_Micro (200 Hz).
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
    for (i, (wx, wz)) in [(2.0, -1.85), (2.0, 1.85), (-2.0, -1.85), (-2.0, 1.85)]
        .into_iter()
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
                pivot2: [0.0, 0.0, 0.0],
                axis1: axis,
                axis2: axis,
                ..JoltHingeDesc::default()
            })
            .expect("axle");
    }
    for wz in [-1.75, 1.75] {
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
            .expect("trailer wheel");
        coord
            .macro_world
            .create_hinge(&JoltHingeDesc {
                body1: trailer_id,
                body2: wid,
                pivot1: [-0.8, -0.25, wz as f32],
                pivot2: [0.0, 0.0, 0.0],
                axis1: [0.0, 0.0, 1.0],
                axis2: [0.0, 0.0, 1.0],
                ..JoltHingeDesc::default()
            })
            .expect("trailer axle");
    }

    for _ in 0..10 {
        coord.macro_world.step(0.02, 1).expect("truck settle");
    }
    let truck_t0: JoltBodyPose = coord.macro_world.body_pose(truck_id).expect("t0");
    let deck_top0 = truck_t0.pos[1] + 0.20;
    let _proxy_id = coord
        .register_proxy(truck_id, &deck_shape, 0.85, 0.0)
        .expect("register proxy");

    let mut art = {
        let micro = coord.micro_world.as_mut().expect("micro world");
        GooseJoltArticulation::from_bundle(
            micro,
            &light,
            [truck_t0.pos[0], deck_top0 + 0.001, truck_t0.pos[2]],
            &GooseJoltConfig::default(),
        )
        .expect("goose on deck")
    };
    art.set_joint_targets(&[0.0; V3_NUM_JOINTS]).expect("targets");

    for _ in 0..15 {
        coord.step_macro_and_micro(0.02).expect("pre-settle");
    }

    let n_steps = 150_usize;
    let mut sum_jy = 0.0_f64;
    let mut min_clear = f64::INFINITY;
    let mut min_up_y = 1.0_f32;
    let mut sub_ms_sum = 0.0_f64;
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

        let report = coord.step_macro_and_micro(0.02).expect("nested step");
        assert_eq!(report.substeps, 4);
        assert_eq!(report.impulses.len(), 1);
        sum_jy += f64::from(report.impulses[0].linear_impulse[1]);
        sub_ms_sum += report.micro_step_total_ms / f64::from(report.substeps);

        let t1 = coord.macro_world.body_pose(truck_id).expect("t1");
        let gst = art.read_raw_state().expect("gst");
        min_clear = min_clear.min(gst.root_pos[1] - (t1.pos[1] + 0.20));
        let up_y = 1.0 - 2.0 * (gst.root_rot[0] * gst.root_rot[0] + gst.root_rot[2] * gst.root_rot[2]);
        min_up_y = min_up_y.min(up_y);
    }

    let truck_end = coord.macro_world.body_pose(truck_id).expect("truck end");
    let goose_end = art.read_raw_state().expect("goose end");
    let travel = (truck_end.pos[0] - truck_t0.pos[0]).hypot(truck_end.pos[2] - truck_t0.pos[2]);
    let offset = (goose_end.root_pos[0] - truck_end.pos[0]).hypot(goose_end.root_pos[2] - truck_end.pos[2]);
    let avg_jy = sum_jy / (n_steps as f64);
    let exp_jy = -light.total_mass_kg() * 9.81 * 0.02;
    let mean_sub_ms = sub_ms_sum / (n_steps as f64);

    assert!(travel > 0.25, "truck travel={travel}");
    assert!(offset < 0.35, "goose slipped: offset={offset}");
    assert!(min_clear > -0.015, "goose tunneled: min_clear={min_clear}");
    assert!(min_up_y > 0.90, "goose tipped: min_up_y={min_up_y}");
    assert!((avg_jy - exp_jy).abs() / exp_jy.abs() < 0.15, "avg_jy={avg_jy} exp={exp_jy}");
    assert!(mean_sub_ms < 0.30, "micro substep mean_ms={mean_sub_ms}");
    println!(
        "NESTED 20t TRUCK: travel={travel:.2}m offset={offset:.3}m min_clear={min_clear:.4}m min_up_y={min_up_y:.4} avg_Jy={avg_jy:.3}N*s (exp {exp_jy:.3}) mean_substep={mean_sub_ms:.4}ms"
    );
}

#[test]
fn live_4_skill_goose_jolt_runtime_steps_all_certified_models() {
    let Some(_ort) = find_default_ort_dylib() else {
        return;
    };
    let bundle_root = default_handoff_bundle_root().expect("frozen bundle root");
    let art_root = find_default_v3_artifacts_root().expect("V3 artifacts root");
    let bundle = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Light).expect("light");
    let reg = GooseV3PolicyRegistry::discover(&art_root).expect("discover 4 skills");

    let mut rt = GooseJoltRuntime::from_bundle_and_registry(
        &bundle,
        &reg,
        None,
        V3SafetyConfig::default(),
        GooseJoltConfig::default(),
        true,
        true,
        true,
    )
    .expect("GooseJoltRuntime builds");
    rt.add_flat_ground(-0.001, 10.0, 0.65).expect("ground");

    // 1. Stand (5 ticks @ 50 Hz = 20 Jolt micro substeps @ 200 Hz)
    for _ in 0..5 {
        let r = rt
            .step_velocity_3c(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
            .expect("stand");
        assert_eq!(r.telemetry.active_policy, V3PolicySlot::Locomotion);
        assert_eq!(r.targets[V3_BEAK_AXIS], 0.0);
        assert!(r.targets.iter().all(|v| v.is_finite()));
        assert_eq!(r.body_frame.poses_engine.len(), 21);
    }
    // 2. Walk (W -> locomotion 0.95 Hz)
    let r_w = rt
        .step_velocity_3c(1.0, 0.45, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
        .expect("walk");
    assert_eq!(r_w.telemetry.active_policy, V3PolicySlot::Locomotion);
    assert!((r_w.telemetry.active_phase_hz - 0.95).abs() < 1e-6);

    // 3. Reverse (S -> loco_manip 0.95 Hz)
    let r_s = rt
        .step_velocity_3c(1.0, -0.25, 0.0, 0.0, None, [0.0; 6], None, None, V3StepOptions::default())
        .expect("reverse wbc");
    assert_eq!(r_s.telemetry.active_policy, V3PolicySlot::LocoManip);
    assert!((r_s.telemetry.active_phase_hz - 0.95).abs() < 1e-6);

    // 4. Crouch (C -> loco_manip with torso pitch cmd[10])
    let r_c = rt
        .step_velocity_3c(
            1.0,
            0.0,
            0.0,
            0.0,
            Some(0.22),
            [0.0; 6],
            None,
            None,
            V3StepOptions {
                crouch: true,
                target_torso_pitch_rad: Some(0.30),
                ..V3StepOptions::default()
            },
        )
        .expect("crouch wbc");
    assert_eq!(r_c.telemetry.active_policy, V3PolicySlot::LocoManip);
    assert!(r_c.telemetry.crouch_active);

    // 5. Sprint (Shift+W -> run 1.85 Hz)
    let r_run = rt
        .step_velocity_3c(
            1.0,
            0.85,
            0.0,
            0.0,
            None,
            [0.0; 6],
            None,
            Some("run"),
            V3StepOptions::default(),
        )
        .expect("run");
    assert_eq!(r_run.telemetry.active_policy, V3PolicySlot::Run);
    assert!((r_run.telemetry.active_phase_hz - 1.85).abs() < 1e-6);

    // 6. StandUp preemption (F -> standup, cmd10 zeroed, quiet beak)
    let r_su = rt
        .step_velocity_3c(
            1.0,
            0.0,
            0.0,
            0.0,
            None,
            [0.0; 6],
            Some(GooseMode::Standup),
            Some(SKILL_STANDUP),
            V3StepOptions {
                target_torso_pitch_rad: Some(0.40),
                ..V3StepOptions::default()
            },
        )
        .expect("standup");
    assert_eq!(r_su.telemetry.active_policy, V3PolicySlot::Standup);
    assert_eq!(r_su.telemetry.target_torso_pitch_rad, 0.0);
    assert_eq!(r_su.targets[V3_BEAK_AXIS], 0.0);
    assert!(r_su.body_frame.poses_engine.iter().all(|p| p.pos.iter().all(|v| v.is_finite())));
    println!(
        "LIVE 4-SKILL JOLT RUNTIME OK: sim_t={:.2}s root_y={:.4}m com_h={:.4}m up_z={:.4}",
        rt.sim_time_s(),
        r_su.body_frame.root_pos_engine[1],
        r_su.body_frame.com_height_m,
        r_su.body_frame.up_z
    );
}
