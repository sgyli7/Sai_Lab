//! Integration tests verifying 1:1 Rust port of Goose V3 4-skill runtime against
//! Python `dual_runner.py` and live `onnxruntime` outputs across all 4 certified ONNX checkpoints.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use robot_minigame::goose::{
    ActionGoalRequest, ActionGoalStatus, CROUCH_DEFAULT_COM_HEIGHT_M, ConstantV3Actor,
    DEFAULT_RUN_PHASE_HZ, DEFAULT_WALK_PHASE_HZ, GooseDualPolicyController, GooseMode,
    GooseOrtV3Actor, GooseSensorInput, GooseV3Actor, GooseV3ArtifactSpec, GooseV3PolicyRegistry,
    LOCO_MANIP_TORSO_PITCH_MAX_RAD, LOCO_MANIP_TORSO_PITCH_MIN_RAD, OMNI_TO_LOCO_MAX_TICKS,
    OMNI_TO_LOCO_MIN_HEIGHT_M, OMNI_TO_LOCO_MIN_TICKS, OMNI_TO_LOCO_SETTLE_TICKS,
    RUN_DECEL_CYCLIC_SPEED_MPS, RUN_NOMINAL_COM_HEIGHT_M, RUN_STOP_MAX_TICKS,
    RUN_TO_WALK_HANDOFF_BVX_MPS, RUN_TO_WALK_MIN_TICKS, SKILL_LOCO_MANIP, SKILL_LOCOMOTION,
    SKILL_RUN, SKILL_STANDUP, SPRINT_GATHER_MAX_TICKS, SPRINT_GATHER_MIN_TICKS,
    SPRINT_TURN_CLAMP_RAD_S, SPRINT_VX_RAMP_START_MPS, V3_BEAK_AXIS, V3_COMMAND_START,
    V3_HISTORY_LEN, V3_NON_CYCLIC_CLOCK, V3_NUM_JOINTS, V3_OBS_DIM, V3_OBS_TORSO_PITCH_IDX,
    V3_POLICY_DT, V3_PROPRIO_FRAME_DIM, V3GaitState, V3PolicySlot, V3SafetyConfig, V3StepOptions,
    V3System15Sensors, find_default_ort_dylib, find_default_v3_artifacts_root,
    resolve_cmd10_scalar, v3_stand_pose,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ParityFixture {
    schema: String,
    obs_dim: usize,
    action_dim: usize,
    cases: BTreeMap<String, Vec<f32>>,
    skills: BTreeMap<String, ParitySkillFixture>,
}

#[derive(Debug, Deserialize)]
struct ParitySkillFixture {
    onnx_rel_path: String,
    sha256: String,
    phase_hz: Option<f32>,
    outputs: BTreeMap<String, Vec<f32>>,
}

fn load_fixture() -> ParityFixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/goose_v3_onnx_parity.json");
    let text = fs::read_to_string(&path).expect("read parity fixture");
    serde_json::from_str(&text).expect("parse parity fixture")
}

fn make_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn mock_4skill_controller(safety: V3SafetyConfig) -> GooseDualPolicyController {
    let mut ctrl = GooseDualPolicyController::new(safety, true).expect("ctrl");
    let su_pose = v3_stand_pose(0.0).expect("su pose");
    let walk_pose = v3_stand_pose(0.18).expect("walk pose");
    let run_pose = v3_stand_pose(0.30).expect("run pose");
    let wbc_pose = v3_stand_pose(0.22).expect("wbc pose");

    ctrl.hot_swap_skill_with_spec(
        SKILL_STANDUP,
        Box::new(ConstantV3Actor::new("standup_mock", su_pose).expect("su")),
        GooseV3ArtifactSpec {
            slot: SKILL_STANDUP.to_owned(),
            onnx_path: PathBuf::from("standup/standup_v3.onnx"),
            sha256: String::new(),
            policy_json: None,
            action_gain: Some(0.28),
            knee_bend_rad: Some(0.0),
            phase_hz: None,
            source: "mock".to_owned(),
            status: "certified".to_owned(),
        },
    );
    ctrl.hot_swap_skill_with_spec(
        SKILL_LOCOMOTION,
        Box::new(ConstantV3Actor::new("walk_mock", walk_pose).expect("walk")),
        GooseV3ArtifactSpec {
            slot: SKILL_LOCOMOTION.to_owned(),
            onnx_path: PathBuf::from("locomotion/locomotion_v3.onnx"),
            sha256: String::new(),
            policy_json: None,
            action_gain: Some(0.35),
            knee_bend_rad: Some(0.18),
            phase_hz: Some(DEFAULT_WALK_PHASE_HZ),
            source: "mock".to_owned(),
            status: "certified".to_owned(),
        },
    );
    ctrl.hot_swap_skill_with_spec(
        SKILL_RUN,
        Box::new(ConstantV3Actor::new("run_mock", run_pose).expect("run")),
        GooseV3ArtifactSpec {
            slot: SKILL_RUN.to_owned(),
            onnx_path: PathBuf::from("run/run_v3.onnx"),
            sha256: String::new(),
            policy_json: None,
            action_gain: Some(0.60),
            knee_bend_rad: Some(0.30),
            phase_hz: Some(DEFAULT_RUN_PHASE_HZ),
            source: "mock".to_owned(),
            status: "certified".to_owned(),
        },
    );
    ctrl.hot_swap_skill_with_spec(
        SKILL_LOCO_MANIP,
        Box::new(ConstantV3Actor::new("wbc_mock", wbc_pose).expect("wbc")),
        GooseV3ArtifactSpec {
            slot: SKILL_LOCO_MANIP.to_owned(),
            onnx_path: PathBuf::from("wbc/loco_manip_wbc_v3.onnx"),
            sha256: String::new(),
            policy_json: None,
            action_gain: Some(0.35),
            knee_bend_rad: Some(0.18),
            phase_hz: Some(DEFAULT_WALK_PHASE_HZ),
            source: "mock".to_owned(),
            status: "certified".to_owned(),
        },
    );
    ctrl
}

fn set_body_state(ctrl: &mut GooseDualPolicyController, bvx: f32, bvy: f32, com_height_m: f32) {
    ctrl.update_system15_sensors(V3System15Sensors {
        com_height_m,
        vel_body_mps: [bvx, bvy, 0.0],
        ..V3System15Sensors::default()
    });
}

#[test]
fn manifest_discovers_all_4_certified_models_and_rejects_bad_sha() {
    let fixture = load_fixture();
    assert_eq!(fixture.schema, "goose-v3-onnx-parity-fixture-v1");
    assert_eq!(fixture.obs_dim, V3_OBS_DIM);
    assert_eq!(fixture.action_dim, V3_NUM_JOINTS);

    let root = find_default_v3_artifacts_root().expect("default V3 artifacts root exists");
    let reg = GooseV3PolicyRegistry::discover(&root).expect("manifest discovery succeeds");

    for (skill, expected) in &fixture.skills {
        let spec = reg
            .get(skill)
            .unwrap_or_else(|| panic!("missing discovered skill {skill}"));
        assert_eq!(spec.sha256, expected.sha256, "sha256 mismatch for {skill}");
        assert_eq!(
            spec.phase_hz, expected.phase_hz,
            "phase_hz mismatch for {skill}"
        );
        assert_eq!(spec.status, "certified");
        assert!(spec.onnx_path.is_file(), "onnx missing: {:?}", spec.onnx_path);
        assert!(
            spec.onnx_path
                .to_string_lossy()
                .replace('\\', "/")
                .ends_with(&expected.onnx_rel_path),
            "unexpected onnx path for {skill}: {:?}",
            spec.onnx_path
        );
    }
    assert!(reg.standup.is_some());
    assert!(reg.locomotion.is_some());
    assert!(reg.run.is_some());
    assert!(reg.loco_manip.is_some());
    assert_eq!(reg.standup.as_ref().unwrap().phase_hz, None);
    assert_eq!(reg.locomotion.as_ref().unwrap().phase_hz, Some(0.95));
    assert_eq!(reg.run.as_ref().unwrap().phase_hz, Some(1.85));
    assert_eq!(reg.loco_manip.as_ref().unwrap().phase_hz, Some(0.95));

    // Manifest SHA-256 tamper check + canonical fallback check (no manifest.json).
    let tmp = make_temp_dir("goose_v3_manifest_tamper");
    let su_dir = tmp.join("standup");
    let rel_dir = tmp.join("release");
    fs::create_dir_all(&su_dir).expect("mk standup");
    fs::create_dir_all(&rel_dir).expect("mk release");
    fs::write(su_dir.join("standup_v3.onnx"), b"standup-bytes").expect("write su");
    let bad_manifest = serde_json::json!({
        "abi_version": 3,
        "skills": {
            "standup": {
                "onnx_path": "standup/standup_v3.onnx",
                "sha256": "f".repeat(64),
                "phase_hz": null
            }
        }
    });
    fs::write(rel_dir.join("manifest.json"), bad_manifest.to_string()).expect("write manifest");
    assert!(GooseV3PolicyRegistry::discover(&tmp).is_err());

    // Remove manifest -> canonical fallback discovers run/run_v3.onnx and wbc/loco_manip_wbc_v3.onnx.
    fs::remove_file(rel_dir.join("manifest.json")).expect("rm manifest");
    fs::create_dir_all(tmp.join("run")).expect("mk run");
    fs::create_dir_all(tmp.join("wbc")).expect("mk wbc");
    fs::write(tmp.join("run/run_v3.onnx"), b"run-bytes").expect("write run");
    fs::write(tmp.join("wbc/loco_manip_wbc_v3.onnx"), b"wbc-bytes").expect("write wbc");
    let fb = GooseV3PolicyRegistry::discover(&tmp).expect("fallback discovery");
    assert!(fb.standup.is_some());
    assert!(fb.run.is_some());
    assert!(fb.loco_manip.is_some());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn live_ort_all_4_certified_skills_match_python_under_1e_5() {
    let ort_dll = find_default_ort_dylib().expect("onnxruntime.dll auto-discovered on host");
    println!("Using ORT dylib: {}", ort_dll.display());

    let fixture = load_fixture();
    let root = find_default_v3_artifacts_root().expect("default V3 artifacts root exists");
    let reg = GooseV3PolicyRegistry::discover(&root).expect("manifest discovery succeeds");

    let mut global_max_diff = 0.0_f32;
    for skill in [SKILL_STANDUP, SKILL_LOCOMOTION, SKILL_RUN, SKILL_LOCO_MANIP] {
        let spec = reg.get(skill).expect("skill spec present");
        let expected_skill = fixture.skills.get(skill).expect("fixture skill present");
        let mut actor = GooseOrtV3Actor::load_from_spec(spec, None, true, true)
            .unwrap_or_else(|e| panic!("failed to load live ONNX {skill}: {e}"));

        let mut skill_max_diff = 0.0_f32;
        for (case_name, obs_vec) in &fixture.cases {
            let obs: [f32; V3_OBS_DIM] = obs_vec
                .as_slice()
                .try_into()
                .expect("fixture obs has 458 elements");
            let pred = actor
                .predict(&obs)
                .unwrap_or_else(|e| panic!("predict failed for {skill}/{case_name}: {e}"));
            let expected_out = expected_skill
                .outputs
                .get(case_name)
                .expect("fixture output case present");
            for (j, (&got, &exp)) in pred.iter().zip(expected_out.iter()).enumerate() {
                assert!(got.is_finite(), "non-finite {skill}/{case_name}[{j}]");
                let diff = (got - exp).abs();
                skill_max_diff = skill_max_diff.max(diff);
                assert!(
                    diff < 1.0e-5,
                    "parity exceeded for {skill}/{case_name}[{j}]: got={got} exp={exp} diff={diff}"
                );
            }
            if case_name == "quiet_beak_probe_stand" {
                assert_eq!(pred[V3_BEAK_AXIS], 0.0, "{skill} violated quiet beak");
            }
        }
        println!("PARITY {skill}: max_abs_diff = {skill_max_diff:.3e} (< 1e-5)");
        global_max_diff = global_max_diff.max(skill_max_diff);
    }
    println!("PARITY GLOBAL MAX_ABS_DIFF = {global_max_diff:.3e}");

    // Also verify full 4-skill GooseDualPolicyController::from_registry loads and steps cleanly.
    let mut ctrl = GooseDualPolicyController::from_registry(
        &reg,
        None,
        V3SafetyConfig::default(),
        true,
        true,
        true,
    )
    .expect("from_registry loads all 4 certified ONNX models");
    assert!(ctrl.has_standup_policy());
    assert!(ctrl.has_locomotion_policy());
    assert!(ctrl.has_run_policy());
    assert!(ctrl.has_loco_manip_policy());
    assert!((ctrl.walk_phase_hz() - 0.95).abs() < 1e-6);
    assert!((ctrl.run_phase_hz() - 1.85).abs() < 1e-6);

    let upright = GooseSensorInput::default();
    let (_, tel, _) = ctrl
        .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .expect("live walk step");
    assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
    assert!(tel.all_safe);
    assert!(tel.run_loaded && tel.loco_manip_loaded);
}

#[test]
fn preferred_omni_skill_crouch_and_cmd10_guards() {
    assert_eq!(resolve_cmd10_scalar(0.0, None, false).unwrap(), 0.0);
    assert_eq!(
        resolve_cmd10_scalar(0.0, Some(1.2), true).unwrap(),
        LOCO_MANIP_TORSO_PITCH_MAX_RAD
    );
    assert_eq!(
        resolve_cmd10_scalar(0.0, Some(-0.5), true).unwrap(),
        LOCO_MANIP_TORSO_PITCH_MIN_RAD
    );
    assert!(resolve_cmd10_scalar(0.1, Some(0.4), false).is_err());
    assert!(resolve_cmd10_scalar(0.0, Some(f32::NAN), false).is_err());

    // Without loco_manip: S/Q/E/C gracefully fall back to locomotion.
    let mut ctrl_no_wbc = GooseDualPolicyController::new(V3SafetyConfig::default(), true).unwrap();
    ctrl_no_wbc.hot_swap_locomotion(Some(Box::new(
        ConstantV3Actor::new("walk", v3_stand_pose(0.18).unwrap()).unwrap(),
    )));
    assert_eq!(ctrl_no_wbc.preferred_omni_skill(-0.25, 0.0), SKILL_LOCOMOTION);
    assert_eq!(ctrl_no_wbc.preferred_omni_skill(0.0, 0.20), SKILL_LOCOMOTION);
    assert_eq!(ctrl_no_wbc.preferred_crouch_skill(), SKILL_LOCOMOTION);

    let upright = GooseSensorInput::default();
    let (_, tel_c_fb, _) = ctrl_no_wbc
        .step_velocity_3c(
            &upright,
            1.0,
            None,
            0.0,
            0.0,
            0.0,
            None,
            [0.0; 6],
            0.0,
            None,
            None,
            V3StepOptions {
                crouch: true,
                ..V3StepOptions::default()
            },
        )
        .unwrap();
    assert_eq!(tel_c_fb.active_policy, V3PolicySlot::Locomotion);
    assert!((tel_c_fb.target_com_height - CROUCH_DEFAULT_COM_HEIGHT_M).abs() < 1e-6);

    // With all 4 skills mounted: W/W+A/W+D/W+Q -> locomotion, S/Q/E/C -> loco_manip.
    let mut ctrl = mock_4skill_controller(V3SafetyConfig::default());
    assert_eq!(ctrl.preferred_omni_skill(0.45, 0.0), SKILL_LOCOMOTION);
    assert_eq!(ctrl.preferred_omni_skill(0.45, 0.20), SKILL_LOCOMOTION);
    assert_eq!(ctrl.preferred_omni_skill(-0.25, 0.0), SKILL_LOCO_MANIP);
    assert_eq!(ctrl.preferred_omni_skill(0.0, 0.20), SKILL_LOCO_MANIP);
    assert_eq!(ctrl.preferred_omni_skill(0.0, -0.20), SKILL_LOCO_MANIP);
    assert_eq!(ctrl.preferred_crouch_skill(), SKILL_LOCO_MANIP);

    for (vx, vy, vyaw, expected) in [
        (-0.25, 0.0, 0.0, V3PolicySlot::LocoManip),
        (0.0, 0.20, 0.0, V3PolicySlot::LocoManip),
        (0.0, -0.20, 0.0, V3PolicySlot::LocoManip),
        (0.45, 0.0, 0.0, V3PolicySlot::Locomotion),
        (0.45, 0.20, 0.0, V3PolicySlot::Locomotion),
        (0.45, 0.0, 0.50, V3PolicySlot::Locomotion),
        (0.45, 0.0, -0.50, V3PolicySlot::Locomotion),
    ] {
        let (_, tel, _) = ctrl
            .step_velocity(&upright, 1.0, None, vx, vy, vyaw, None, [0.0; 6], 0.0, None)
            .unwrap();
        assert_eq!(tel.active_policy, expected, "vx={vx} vy={vy} vyaw={vyaw}");
        assert!((tel.active_phase_hz - 0.95).abs() < 1e-6);
    }

    // Explicit skill override bypasses omni routing.
    let (_, tel_ov, _) = ctrl
        .step_skill(
            SKILL_LOCOMOTION,
            &upright,
            1.0,
            None,
            -0.25,
            0.0,
            0.0,
            None,
            [0.0; 6],
            0.0,
            None,
        )
        .unwrap();
    assert_eq!(tel_ov.active_policy, V3PolicySlot::Locomotion);

    // Crouch routes to loco_manip and clamps target_torso_pitch_rad into obs[266].
    let (_, tel_wbc, obs_wbc) = ctrl
        .step_velocity_3c(
            &upright,
            1.0,
            None,
            0.0,
            0.0,
            0.0,
            None,
            [0.0; 6],
            0.0,
            None,
            None,
            V3StepOptions {
                crouch: true,
                target_torso_pitch_rad: Some(1.20),
                ..V3StepOptions::default()
            },
        )
        .unwrap();
    assert_eq!(tel_wbc.active_policy, V3PolicySlot::LocoManip);
    assert!(tel_wbc.crouch_active);
    assert!((obs_wbc[V3_OBS_TORSO_PITCH_IDX] - LOCO_MANIP_TORSO_PITCH_MAX_RAD).abs() < 1e-6);
}

#[test]
fn omni_to_loco_momentum_height_and_tilt_bridge() {
    let mut ctrl = mock_4skill_controller(V3SafetyConfig::default());
    let upright = GooseSensorInput::default();

    // 1) Backward velocity bridge: hold loco_manip while moving backward, settle on W.
    set_body_state(&mut ctrl, -0.35, 0.0, 0.326);
    let (_, tel_rev, _) = ctrl
        .step_velocity(&upright, 1.0, None, -0.25, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    assert_eq!(tel_rev.active_policy, V3PolicySlot::LocoManip);

    let (_, tel_hold, _) = ctrl
        .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    assert_eq!(tel_hold.active_policy, V3PolicySlot::LocoManip);
    assert!(tel_hold.omni_bridge_active);

    set_body_state(&mut ctrl, 0.12, 0.0, 0.326);
    let mut exited_tick = None;
    for t in 2..=OMNI_TO_LOCO_MAX_TICKS + 2 {
        let (_, tel_br, _) = ctrl
            .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .unwrap();
        if tel_br.active_policy == V3PolicySlot::Locomotion {
            exited_tick = Some(t);
            break;
        }
    }
    let exit_t = exited_tick.expect("bridge exited cleanly to locomotion");
    assert!(
        exit_t >= OMNI_TO_LOCO_MIN_TICKS && exit_t >= OMNI_TO_LOCO_SETTLE_TICKS,
        "bridge exited too early at {exit_t}"
    );

    // 2) Height gate (< 0.295 m): exiting crouch holds loco_manip in Stand until risen.
    ctrl.reset();
    set_body_state(&mut ctrl, 0.0, 0.0, 0.24);
    let (_, tel_c, _) = ctrl
        .step_velocity_3c(
            &upright,
            1.0,
            None,
            0.0,
            0.0,
            0.0,
            Some(0.22),
            [0.0; 6],
            0.0,
            None,
            None,
            V3StepOptions {
                crouch: true,
                ..V3StepOptions::default()
            },
        )
        .unwrap();
    assert_eq!(tel_c.active_policy, V3PolicySlot::LocoManip);

    let (_, tel_low, _) = ctrl
        .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    assert_eq!(tel_low.active_policy, V3PolicySlot::LocoManip);
    assert_eq!(tel_low.policy_mode, GooseMode::Stand);
    assert!(tel_low.omni_bridge_active);

    set_body_state(&mut ctrl, 0.0, 0.0, OMNI_TO_LOCO_MIN_HEIGHT_M + 0.01);
    let mut exited_rise = false;
    for _ in 0..OMNI_TO_LOCO_MAX_TICKS {
        let (_, tel_r, _) = ctrl
            .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .unwrap();
        if tel_r.active_policy == V3PolicySlot::Locomotion {
            exited_rise = true;
            break;
        }
    }
    assert!(exited_rise);

    // 3) Tilt gate (up_z < 0.96): forces Stand on loco_manip until upright.
    ctrl.reset();
    let tilted = GooseSensorInput {
        up_z: 0.90,
        proj_grav: [0.4359, 0.0, -0.90],
        ..GooseSensorInput::default()
    };
    set_body_state(&mut ctrl, 0.0, 0.0, 0.326);
    ctrl.step_velocity(&tilted, 1.0, None, 0.0, 0.20, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    let (_, tel_tilt, _) = ctrl
        .step_velocity(&tilted, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    assert_eq!(tel_tilt.active_policy, V3PolicySlot::LocoManip);
    assert_eq!(tel_tilt.policy_mode, GooseMode::Stand);
    assert!(tel_tilt.omni_bridge_active);
}

#[test]
fn sprint_gather_run_ramp_cyclic_run_decel_and_walk_handoff() {
    let mut ctrl = mock_4skill_controller(V3SafetyConfig::default());
    let upright = GooseSensorInput::default();
    let newest = (V3_HISTORY_LEN - 1) * V3_PROPRIO_FRAME_DIM;

    // 1) STAND -> RUN direct launch + hard wave-7 clamp (0.326 m, zero upper_6dof/cmd10).
    let mut ramped_vxs = Vec::new();
    for _ in 0..15 {
        let (_, tel, obs) = ctrl
            .step_velocity_3c(
                &upright,
                1.0,
                None,
                0.85,
                0.18,
                0.60,
                Some(0.18),
                [0.2, -0.2, 0.1, -0.3, 0.1, -0.45],
                0.0,
                None,
                None,
                V3StepOptions {
                    sprint: true,
                    crouch: true,
                    target_torso_pitch_rad: Some(0.40),
                    ..V3StepOptions::default()
                },
            )
            .unwrap();
        assert_eq!(tel.active_policy, V3PolicySlot::Run);
        assert_eq!(tel.gait_state, V3GaitState::Run);
        assert!((tel.active_phase_hz - 1.85).abs() < 1e-6);
        assert!((tel.cmd_vy - 0.0).abs() < 1e-6);
        assert!(tel.cmd_vyaw.abs() <= SPRINT_TURN_CLAMP_RAD_S + 1e-6);
        assert!((tel.target_com_height - RUN_NOMINAL_COM_HEIGHT_M).abs() < 1e-6);
        assert_eq!(tel.beak_target_rad, 0.0);
        assert!(obs[V3_COMMAND_START + 4..V3_COMMAND_START + 11].iter().all(|&v| v == 0.0));
        ramped_vxs.push(tel.cmd_vx);
    }
    assert!((ramped_vxs[0] - SPRINT_VX_RAMP_START_MPS).abs() < 1e-4);
    assert!(ramped_vxs[6] > 0.55 && ramped_vxs[6] < 0.85);
    assert!((ramped_vxs[14] - 0.85).abs() < 1e-4);

    // 2) Cyclic-clock RUN_DECEL while speed_xy = 0.72 > 0.15 m/s (even with W held since bvx >= 0.48).
    set_body_state(&mut ctrl, 0.72, 0.0, 0.326);
    let mut clocks = Vec::new();
    let mut phases = Vec::new();
    for _ in 0..6 {
        let (_, tel, obs) = ctrl
            .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .unwrap();
        assert_eq!(tel.gait_state, V3GaitState::RunDecel);
        assert_eq!(tel.active_policy, V3PolicySlot::Run);
        assert_eq!(tel.policy_mode, GooseMode::Stand);
        assert!(tel.run_decel_cyclic_clock);
        assert!((tel.active_phase_hz - 1.85).abs() < 1e-6);
        clocks.push([obs[newest + 60], obs[newest + 61]]);
        phases.push(ctrl.phase());
    }
    assert!(clocks.iter().any(|c| c[0].abs() > 0.05));
    assert!((phases[5] - phases[0]).abs() > 1e-3);

    // Smooth RUN_DECEL -> WALK handoff once bvx drops below 0.48 m/s (after >= 5 ticks).
    set_body_state(&mut ctrl, RUN_TO_WALK_HANDOFF_BVX_MPS - 0.05, 0.0, 0.326);
    let (_, tel_handoff, _) = ctrl
        .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    assert_eq!(tel_handoff.gait_state, V3GaitState::Walk);
    assert_eq!(tel_handoff.active_policy, V3PolicySlot::Locomotion);
    assert!((tel_handoff.active_phase_hz - 0.95).abs() < 1e-6);

    // Non-cyclic [0.0, 1.0] clock when speed_xy <= 0.15 m/s during RUN_DECEL.
    ctrl.reset();
    set_body_state(&mut ctrl, 0.72, 0.0, 0.326);
    ctrl.step_velocity_3c(
        &upright,
        1.0,
        None,
        0.85,
        0.0,
        0.0,
        None,
        [0.0; 6],
        0.0,
        None,
        None,
        V3StepOptions {
            sprint: true,
            ..V3StepOptions::default()
        },
    )
    .unwrap();
    set_body_state(&mut ctrl, RUN_DECEL_CYCLIC_SPEED_MPS - 0.05, 0.0, 0.326);
    let (_, tel_nc, obs_nc) = ctrl
        .step_velocity(&upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    assert_eq!(tel_nc.gait_state, V3GaitState::RunDecel);
    assert!(!tel_nc.run_decel_cyclic_clock);
    assert_eq!(&obs_nc[newest + 60..newest + 62], &V3_NON_CYCLIC_CLOCK);

    // 3) Exact RUN_TO_WALK_MIN_TICKS (5) count + SPRINT_GATHER (22 settled / 28 pitched).
    ctrl.reset();
    set_body_state(&mut ctrl, 0.0, 0.0, 0.326);
    ctrl.step_velocity_3c(
        &upright,
        1.0,
        None,
        0.85,
        0.0,
        0.0,
        None,
        [0.0; 6],
        0.0,
        None,
        None,
        V3StepOptions {
            sprint: true,
            ..V3StepOptions::default()
        },
    )
    .unwrap();
    let mut brake_ticks = 0usize;
    for _ in 0..20 {
        let (_, tel, _) = ctrl
            .step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .unwrap();
        if tel.gait_state == V3GaitState::RunDecel {
            brake_ticks += 1;
        } else {
            assert_eq!(tel.gait_state, V3GaitState::Walk);
            break;
        }
    }
    assert_eq!(brake_ticks, RUN_TO_WALK_MIN_TICKS);

    let mut gather_ticks = 0usize;
    for _ in 0..=SPRINT_GATHER_MAX_TICKS {
        let (_, tel, _) = ctrl
            .step_velocity_3c(
                &upright,
                1.0,
                None,
                0.85,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                None,
                None,
                V3StepOptions {
                    sprint: true,
                    ..V3StepOptions::default()
                },
            )
            .unwrap();
        if tel.gait_state == V3GaitState::SprintGather {
            assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
            assert_eq!(tel.policy_mode, GooseMode::Stand);
            gather_ticks += 1;
        } else {
            assert_eq!(tel.gait_state, V3GaitState::Run);
            assert_eq!(tel.active_policy, V3PolicySlot::Run);
            break;
        }
    }
    assert_eq!(gather_ticks, SPRINT_GATHER_MIN_TICKS - 1);

    // High pitch rate waits full SPRINT_GATHER_MAX_TICKS (28).
    ctrl.reset();
    ctrl.step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None)
        .unwrap();
    let pitched = GooseSensorInput {
        ang_vel_body: [0.0, 1.2, 0.0],
        ..GooseSensorInput::default()
    };
    let mut pitched_gather = 0usize;
    for _ in 0..=SPRINT_GATHER_MAX_TICKS {
        let (_, tel, _) = ctrl
            .step_velocity_3c(
                &pitched,
                1.0,
                None,
                0.85,
                0.0,
                0.0,
                None,
                [0.0; 6],
                0.0,
                None,
                None,
                V3StepOptions {
                    sprint: true,
                    ..V3StepOptions::default()
                },
            )
            .unwrap();
        if tel.gait_state == V3GaitState::SprintGather {
            pitched_gather += 1;
        } else {
            assert_eq!(tel.gait_state, V3GaitState::Run);
            break;
        }
    }
    assert_eq!(pitched_gather, SPRINT_GATHER_MAX_TICKS - 1);

    // Unsettled RUN_DECEL hard cap = 85 ticks -> STAND.
    set_body_state(&mut ctrl, 0.60, 0.0, 0.326);
    let mut cap_ticks = 0usize;
    for _ in 0..RUN_STOP_MAX_TICKS + 2 {
        let (_, tel, _) = ctrl
            .step_velocity(&upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .unwrap();
        if tel.gait_state == V3GaitState::RunDecel {
            assert!(tel.run_decel_cyclic_clock);
            cap_ticks += 1;
        } else {
            assert_eq!(tel.gait_state, V3GaitState::Stand);
            assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
            assert!((tel.active_phase_hz - 0.95).abs() < 1e-6);
            break;
        }
    }
    assert_eq!(cap_ticks, RUN_STOP_MAX_TICKS);
}

#[test]
fn hot_transition_14_step_sequence_and_standup_preemption() {
    let safety = V3SafetyConfig {
        auto_standup_trigger_ticks: 2,
        standup_settle_ticks: 3,
        ..V3SafetyConfig::default()
    };
    let mut ctrl = mock_4skill_controller(safety);
    ctrl.set_blend_policy(4, 0.15);
    let upright = GooseSensorInput::default();
    let fallen = GooseSensorInput {
        proj_grav: [0.0, -1.0, 0.0],
        up_z: 0.0,
        ..GooseSensorInput::default()
    };
    let newest = (V3_HISTORY_LEN - 1) * V3_PROPRIO_FRAME_DIM;
    let mut prev = *ctrl.last_targets();

    let mut check = |t: [f32; V3_NUM_JOINTS],
                     tel: &robot_minigame::goose::V3Telemetry,
                     obs: &[f32; V3_OBS_DIM],
                     allow_standup_slew: bool| {
        assert!(t.iter().all(|v| v.is_finite()));
        assert_eq!(t[V3_BEAK_AXIS], 0.0);
        assert!(tel.beak_quiet);
        let max_d = t
            .iter()
            .zip(prev.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        if !allow_standup_slew {
            assert!(max_d <= 0.15 + 1e-5, "slew exceeded: {max_d}");
        }
        if tel.policy_mode == GooseMode::Standup || tel.gait_state == V3GaitState::StandHold {
            assert_eq!(&obs[newest + 60..newest + 62], &V3_NON_CYCLIC_CLOCK);
            assert_eq!(obs[V3_OBS_TORSO_PITCH_IDX], 0.0);
        }
        prev = t;
    };

    // 1. STAND
    set_body_state(&mut ctrl, 0.0, 0.0, 0.326);
    let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
    assert_eq!(tel.gait_state, V3GaitState::Stand);
    assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
    check(t, &tel, &obs, false);

    // 2. W -> WALK (locomotion, 0.95 Hz)
    let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
    assert_eq!(tel.gait_state, V3GaitState::Walk);
    assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
    assert!((tel.active_phase_hz - 0.95).abs() < 1e-6);
    check(t, &tel, &obs, false);

    // 3. S -> loco_manip reverse
    set_body_state(&mut ctrl, -0.25, 0.0, 0.326);
    let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, -0.25, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
    assert_eq!(tel.active_policy, V3PolicySlot::LocoManip);
    check(t, &tel, &obs, false);

    // 4. Q -> loco_manip left strafe
    let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.0, 0.20, 0.0, None, [0.0; 6], 0.0, None).unwrap();
    assert_eq!(tel.active_policy, V3PolicySlot::LocoManip);
    check(t, &tel, &obs, false);

    // 5. E -> loco_manip right strafe
    let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.0, -0.20, 0.0, None, [0.0; 6], 0.0, None).unwrap();
    assert_eq!(tel.active_policy, V3PolicySlot::LocoManip);
    check(t, &tel, &obs, false);

    // 6. C -> loco_manip crouch (com_height=0.22, torso_pitch=0.35)
    set_body_state(&mut ctrl, 0.0, 0.0, 0.22);
    let (t, tel, obs) = ctrl.step_velocity_3c(
        &upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None, None,
        V3StepOptions { crouch: true, target_torso_pitch_rad: Some(0.35), ..V3StepOptions::default() },
    ).unwrap();
    assert_eq!(tel.active_policy, V3PolicySlot::LocoManip);
    assert!((obs[V3_OBS_TORSO_PITCH_IDX] - 0.35).abs() < 1e-6);
    check(t, &tel, &obs, false);

    // 7. Release C while still low -> OMNI_TO_LOCO height bridge holds loco_manip in Stand
    let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
    assert_eq!(tel.active_policy, V3PolicySlot::LocoManip);
    assert_eq!(tel.policy_mode, GooseMode::Stand);
    assert!(tel.omni_bridge_active);
    check(t, &tel, &obs, false);

    // 8. Rise upright -> exits bridge cleanly to locomotion W
    set_body_state(&mut ctrl, 0.10, 0.0, 0.326);
    let mut reached_walk = false;
    for _ in 0..OMNI_TO_LOCO_MAX_TICKS {
        let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
        check(t, &tel, &obs, false);
        if tel.active_policy == V3PolicySlot::Locomotion {
            reached_walk = true;
            break;
        }
    }
    assert!(reached_walk);

    // 9. Shift+W from WALK -> SPRINT_GATHER -> 10. RUN (1.85 Hz)
    let mut entered_gather = false;
    let mut entered_run = false;
    for _ in 0..=SPRINT_GATHER_MAX_TICKS {
        let (t, tel, obs) = ctrl.step_velocity_3c(
            &upright, 1.0, None, 0.85, 0.0, 0.0, None, [0.0; 6], 0.0, None, None,
            V3StepOptions { sprint: true, ..V3StepOptions::default() },
        ).unwrap();
        check(t, &tel, &obs, false);
        if tel.gait_state == V3GaitState::SprintGather {
            entered_gather = true;
        }
        if tel.gait_state == V3GaitState::Run && tel.active_policy == V3PolicySlot::Run {
            entered_run = true;
            assert!((tel.active_phase_hz - 1.85).abs() < 1e-6);
            break;
        }
    }
    assert!(entered_gather && entered_run);

    // 11. Release Shift while fast -> RUN_DECEL cyclic braking
    set_body_state(&mut ctrl, 0.72, 0.0, 0.326);
    let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
    assert_eq!(tel.gait_state, V3GaitState::RunDecel);
    assert!(tel.run_decel_cyclic_clock);
    check(t, &tel, &obs, false);

    // 12. Decelerate below 0.48 m/s with W held -> WALK
    set_body_state(&mut ctrl, 0.35, 0.0, 0.326);
    let mut back_to_walk = false;
    for _ in 0..10 {
        let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
        check(t, &tel, &obs, false);
        if tel.gait_state == V3GaitState::Walk {
            back_to_walk = true;
            break;
        }
    }
    assert!(back_to_walk);

    // 13. Press '7' -> STAND_HOLD (never standup!) + preempts active goal
    ctrl.send_goal(ActionGoalRequest::velocity(Some("vel-1".to_owned()), 0.45, 0.0, 0.0, None)).unwrap();
    let (t, tel, obs) = ctrl.step_velocity_3c(
        &upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None, None,
        V3StepOptions { stand_hold: true, ..V3StepOptions::default() },
    ).unwrap();
    assert_eq!(tel.gait_state, V3GaitState::StandHold);
    assert!(tel.stand_hold_active);
    assert_eq!(tel.active_policy, V3PolicySlot::Locomotion);
    assert_eq!(tel.policy_mode, GooseMode::Stand);
    assert_eq!(tel.goal_status, ActionGoalStatus::Canceled);
    check(t, &tel, &obs, false);

    // 14. Auto-fall during active goal -> STANDUP strict preemption -> recover cleanly to STAND
    ctrl.send_goal(ActionGoalRequest::velocity(Some("vel-2".to_owned()), 0.45, 0.0, 0.0, None)).unwrap();
    for _ in 0..2 {
        let (t, tel, obs) = ctrl.step_velocity_3c(
            &fallen, 1.0, None, 0.45, 0.0, 0.0, None, [0.0; 6], 0.0, None, None,
            V3StepOptions { target_torso_pitch_rad: Some(0.50), ..V3StepOptions::default() },
        ).unwrap();
        check(t, &tel, &obs, true);
    }
    assert!(ctrl.is_standup_active());
    assert!(!ctrl.stand_hold_active());
    assert_eq!(ctrl.active_slot(), V3PolicySlot::Standup);
    assert_eq!(ctrl.get_feedback().status, ActionGoalStatus::PreemptedByStandup);
    assert_eq!(ctrl.gait_state(), V3GaitState::Standup);

    // Recover upright for 3 settle ticks -> STAND on locomotion.
    for _ in 0..3 {
        let (t, tel, obs) = ctrl.step_velocity(&upright, 1.0, None, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None).unwrap();
        check(t, &tel, &obs, true);
    }
    assert!(!ctrl.is_standup_active());
    assert_eq!(ctrl.active_slot(), V3PolicySlot::Locomotion);
    assert_eq!(ctrl.gait_state(), V3GaitState::Stand);
    assert!((ctrl.active_phase_hz() - 0.95).abs() < 1e-6);

    // Direct skill_override="standup" with mode_override=None must still zero cmd[10]/upper_6dof and clear crouch.
    let (t_su_ov, tel_su_ov, obs_su_ov) = ctrl
        .step_velocity_3c(
            &upright,
            1.0,
            None,
            0.0,
            0.0,
            0.0,
            None,
            [0.2, 0.3, -0.1, -0.4, 0.1, -0.3],
            0.0,
            None,
            Some(SKILL_STANDUP),
            V3StepOptions {
                crouch: true,
                target_torso_pitch_rad: Some(0.45),
                ..V3StepOptions::default()
            },
        )
        .unwrap();
    assert_eq!(tel_su_ov.active_policy, V3PolicySlot::Standup);
    assert!(!tel_su_ov.crouch_active);
    assert_eq!(ctrl.last_cmd10(), 0.0);
    assert_eq!(obs_su_ov[V3_OBS_TORSO_PITCH_IDX], 0.0);
    assert!(obs_su_ov[V3_COMMAND_START + 4..V3_COMMAND_START + 11].iter().all(|&v| v == 0.0));
    assert_eq!(t_su_ov[V3_BEAK_AXIS], 0.0);

    // Sanity check V3_POLICY_DT clock progression constant.
    assert!((V3_POLICY_DT - 0.020).abs() < 1e-9);
}
