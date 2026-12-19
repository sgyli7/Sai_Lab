"""Tier 1 AST, C1 Camera, C2 Control Map, and deterministic headless replay tests for teleop.py."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from experiments.goose_v03_ppo.plant import POLICY_DT
from experiments.goose_v03_ppo.v2.runtime.teleop import (
    CAM_DIST_CLOSE,
    CAM_DIST_RUN,
    CAM_DIST_SQUAT_PICKUP,
    CAM_DIST_STAND_WALK,
    CAM_FLOOR_CLEARANCE_M,
    CAMERA_MODES,
    RUN_SPRINT_SPEED,
    SPRINT_TURN_CLAMP_RAD_S,
    STRAFE_SPEED,
    TURN_RATE_RAD_S,
    WALK_BACK_SPEED,
    WALK_FWD_SPEED,
    FollowCamera,
    ScriptSegment,
    TeleopInputController,
    _build_glfw_keymap,
    build_hud_overlay,
    camera_eye_position,
    pause_hud_banner,
    run_headless_script,
)
from experiments.goose_v03_ppo.v2.runtime.unified_runner import (
    ControlInput,
    SkillState,
    UnifiedRuntime,
    build_runtime_world,
    resolve_skill_registry,
)

TELEOP_PATH = Path(__file__).with_name("teleop.py")


# ---------------------------------------------------------------------------
# 1. Hard AST Contract: Zero mujoco.viewer / launch_passive
# ---------------------------------------------------------------------------


def test_teleop_ast_has_zero_mujoco_viewer_or_launch_passive() -> None:
    source = TELEOP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(TELEOP_PATH))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "mujoco.viewer" not in alias.name, f"Forbidden import: {alias.name}"
                assert alias.name != "viewer"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "mujoco.viewer" not in mod, f"Forbidden from-import: {mod}"
            for alias in node.names:
                assert alias.name != "viewer" or mod != "mujoco", "Forbidden from mujoco import viewer"
                assert alias.name != "launch_passive", "Forbidden launch_passive import"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "launch_passive", "Forbidden launch_passive attribute reference"
            if isinstance(node.value, ast.Name) and node.value.id in ("mujoco", "mj"):
                assert node.attr != "viewer", "Forbidden mujoco.viewer attribute access"
        elif isinstance(node, ast.Name):
            assert node.id != "launch_passive", "Forbidden launch_passive identifier"

    # Also verify standalone custom GLFW loop primitives ARE wired
    required_attrs = {
        "window_should_close",
        "set_key_callback",
        "set_cursor_pos_callback",
        "set_mouse_button_callback",
        "set_scroll_callback",
        "set_window_focus_callback",
        "MjvScene",
        "MjvCamera",
        "MjvOption",
        "MjrContext",
        "mjv_updateScene",
        "mjr_render",
        "mjr_overlay",
    }
    found_attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    missing = required_attrs - found_attrs
    assert not missing, f"teleop.py missing required custom GLFW/MuJoCo rendering primitives: {sorted(missing)}"


# ---------------------------------------------------------------------------
# 2. C2 Exact Control Map, Multi-Key Chords, Opposing Cancel & Focus Hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("keys", "exp_vx", "exp_vy", "exp_wz", "exp_sprint"),
    [
        ((), 0.0, 0.0, 0.0, False),
        (("W",), WALK_FWD_SPEED, 0.0, 0.0, False),
        (("S",), WALK_BACK_SPEED, 0.0, 0.0, False),
        (("A",), 0.0, 0.0, TURN_RATE_RAD_S, False),       # A = Left TURN (not strafe!)
        (("D",), 0.0, 0.0, -TURN_RATE_RAD_S, False),      # D = Right TURN (not strafe!)
        (("Q",), 0.0, STRAFE_SPEED, 0.0, False),          # Q = Left STRAFE
        (("E",), 0.0, -STRAFE_SPEED, 0.0, False),         # E = Right STRAFE
        (("SHIFT", "W"), RUN_SPRINT_SPEED, 0.0, 0.0, True),
        # Full multi-key chords
        (("W", "A"), WALK_FWD_SPEED, 0.0, TURN_RATE_RAD_S, False),
        (("W", "D"), WALK_FWD_SPEED, 0.0, -TURN_RATE_RAD_S, False),
        (("W", "Q"), WALK_FWD_SPEED, STRAFE_SPEED, 0.0, False),
        (("W", "E"), WALK_FWD_SPEED, -STRAFE_SPEED, 0.0, False),
        (("S", "A"), WALK_BACK_SPEED, 0.0, TURN_RATE_RAD_S, False),
        (("S", "D"), WALK_BACK_SPEED, 0.0, -TURN_RATE_RAD_S, False),
        (("Q", "A"), 0.0, STRAFE_SPEED, TURN_RATE_RAD_S, False),
        (("E", "D"), 0.0, -STRAFE_SPEED, -TURN_RATE_RAD_S, False),
        (("SHIFT", "W", "A"), RUN_SPRINT_SPEED, 0.0, SPRINT_TURN_CLAMP_RAD_S, True),
        (("SHIFT", "W", "D"), RUN_SPRINT_SPEED, 0.0, -SPRINT_TURN_CLAMP_RAD_S, True),
        # Opposing key cancellation
        (("W", "S"), 0.0, 0.0, 0.0, False),
        (("SHIFT", "W", "S"), 0.0, 0.0, 0.0, False),
        (("A", "D"), 0.0, 0.0, 0.0, False),
        (("Q", "E"), 0.0, 0.0, 0.0, False),
        (("W", "A", "D"), WALK_FWD_SPEED, 0.0, 0.0, False),
        (("W", "Q", "E"), WALK_FWD_SPEED, 0.0, 0.0, False),
    ],
)
def test_c2_chord_mapping_and_opposing_cancellation(keys, exp_vx, exp_vy, exp_wz, exp_sprint) -> None:
    ctrl = TeleopInputController()
    for k in keys:
        ctrl.on_key_event(k, True)
    vx, vy, wz, sprint = ctrl.compute_target_velocities()
    assert vx == pytest.approx(exp_vx)
    assert vy == pytest.approx(exp_vy)
    assert wz == pytest.approx(exp_wz)
    assert sprint is exp_sprint


def test_c2_focus_loss_clears_all_keys_and_squat_buffer() -> None:
    ctrl = TeleopInputController()
    for k in ("W", "A", "SHIFT", "B", "C", "LEFT"):
        ctrl.on_key_event(k, True)
    assert len(ctrl.pressed) == 6
    assert ctrl.squat_buffer_s > 0.0

    ctrl.on_focus_change(False)
    assert len(ctrl.pressed) == 0
    assert ctrl.squat_buffer_s == 0.0
    assert ctrl.compute_target_velocities() == (0.0, 0.0, 0.0, False)


def test_c2_squat_input_buffer_and_5axis_neck_recenter() -> None:
    ctrl = TeleopInputController()
    # Press C while unconsumable for 200 ms -> still buffered and fires when consumable
    ctrl.on_key_event("C", True)
    ctrl.on_key_event("C", False)
    for _ in range(10):  # 0.20 s < 0.25 s
        out = ctrl.step(POLICY_DT, can_consume_squat=False)
        assert out.request_squat_toggle is False
    out_fire = ctrl.step(POLICY_DT, can_consume_squat=True)
    assert out_fire.request_squat_toggle is True
    # Consumed once
    assert ctrl.step(POLICY_DT, can_consume_squat=True).request_squat_toggle is False

    # Expires after > 250 ms
    ctrl.on_key_event("C", True)
    ctrl.on_key_event("C", False)
    for _ in range(14):  # 0.28 s > 0.25 s
        ctrl.step(POLICY_DT, can_consume_squat=False)
    assert ctrl.step(POLICY_DT, can_consume_squat=True).request_squat_toggle is False

    # 5-axis neck/head keys + H recenter
    for k in ("LEFT", "UP", "I", "U"):
        ctrl.on_key_event(k, True)
    for _ in range(10):
        out = ctrl.step(POLICY_DT)
    assert out.manual_neck_active is True
    assert out.neck_yaw > 0.1
    assert out.head_pitch < -0.1
    assert out.neck_pitch < -0.1
    assert out.neck_mid_pitch < -0.1
    assert out.head_roll > 0.1

    for k in ("LEFT", "UP", "I", "U"):
        ctrl.on_key_event(k, False)
    ctrl.on_key_event("H", True)
    ctrl.on_key_event("H", False)
    out_center = ctrl.step(POLICY_DT)
    assert out_center.manual_neck_active is False
    assert (out_center.neck_yaw, out_center.neck_pitch, out_center.neck_mid_pitch, out_center.head_pitch, out_center.head_roll) == (0.0, 0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 3. C1 Camera: Non-Bobbing Vertical Filter, Distance Pullback & Floor Anti-Clip
# ---------------------------------------------------------------------------


def test_c1_camera_non_bobbing_filter_and_floor_anti_clip() -> None:
    floor_z = -0.001
    cam = FollowCamera(mode="chase_follow", floor_z=floor_z)
    cam.reset(torso_pos=np.array([0.0, 0.0, 0.015]), yaw_rad=0.0, floor_z=floor_z)

    # Inject 50 mm peak-to-peak running bounce at 1.85 Hz for 4 seconds
    z_samples = []
    for tick in range(200):
        t = tick * POLICY_DT
        bounce_z = 0.015 + 0.025 * math.sin(math.tau * 1.85 * t)
        mjv = cam.update(
            torso_com=np.array([0.75 * t, 0.0, bounce_z]),
            torso_vel_xy=np.array([0.75, 0.0]),
            heading_yaw_rad=0.0,
            state=SkillState.RUN,
            dt=POLICY_DT,
        )
        if tick >= 50:  # steady state
            z_samples.append(float(mjv.lookat[2]))
        # Anti-floor-clip holds at every single tick
        assert camera_eye_position(mjv)[2] >= floor_z + CAM_FLOOR_CLEARANCE_M - 1e-6

    ptp_mm = (max(z_samples) - min(z_samples)) * 1000.0
    assert ptp_mm < 10.0, f"Vertical low-pass failed to damp 50mm gait bounce: ptp={ptp_mm:.2f} mm"
    # Distance smoothly pulled back toward RUN (~1.80 m)
    assert abs(cam.mjv_camera.distance - CAM_DIST_RUN) < 0.05

    # Test state-dependent pullback to BROOD_SQUAT (~1.15 m) and close_inspection (~0.85 m)
    for _ in range(150):
        mjv = cam.update(np.array([3.0, 0.0, -0.18]), np.zeros(2), 0.0, SkillState.BROOD_SQUAT, POLICY_DT)
    assert abs(mjv.distance - CAM_DIST_SQUAT_PICKUP) < 0.05

    # Aggressive upward mouse drag trying to dip camera UNDER the floor -> strictly clamped >= floor_z + 0.12
    cam.on_mouse_orbit(0.0, -500.0)  # drives elevation to +30 deg
    assert cam.elevation_deg > 10.0
    mjv = cam.update(np.array([3.0, 0.0, -0.18]), np.zeros(2), 0.0, SkillState.BROOD_SQUAT, POLICY_DT)
    eye = camera_eye_position(mjv)
    assert eye[2] >= floor_z + CAM_FLOOR_CLEARANCE_M - 1e-6, f"Camera clipped floor! eye_z={eye[2]}"

    # Mode cycling V: chase_follow -> free_orbit -> close_inspection -> chase_follow
    assert cam.cycle_mode() == "free_orbit"
    assert cam.cycle_mode() == "close_inspection"
    for _ in range(150):
        mjv = cam.update(np.array([3.0, 0.0, 0.015]), np.zeros(2), 0.0, SkillState.STAND, POLICY_DT)
    assert abs(mjv.distance - CAM_DIST_CLOSE) < 0.05
    assert cam.cycle_mode() == "chase_follow"
    assert tuple(CAMERA_MODES) == ("chase_follow", "free_orbit", "close_inspection")


# ---------------------------------------------------------------------------
# 4. Deterministic Headless Replay Parity + 50 Hz Latency Budget + HUD Format
# ---------------------------------------------------------------------------


def test_headless_deterministic_replay_and_50hz_latency() -> None:
    registry = resolve_skill_registry(use_manifest=False)
    short_script = (
        ScriptSegment("stand", 0.6),
        ScriptSegment("walk_arc", 1.4, keys=("W", "A")),
        ScriptSegment("sprint", 1.8, keys=("SHIFT", "W")),
        ScriptSegment("stop", 2.8),
        ScriptSegment("neck_look", 0.8, keys=("LEFT", "UP")),
    )

    rt1 = UnifiedRuntime(build_runtime_world(corner="light_cold", scene="flat"), registry)
    rt2 = UnifiedRuntime(build_runtime_world(corner="light_cold", scene="flat"), registry)

    res1 = run_headless_script(rt1, script=short_script, corner="light_cold", scene_name="flat")
    res2 = run_headless_script(rt2, script=short_script, corner="light_cold", scene_name="flat")

    assert res1["pass"] is True
    assert res2["pass"] is True
    assert res1["falls"] == 0
    assert res1["quiet_beak_violations"] == 0
    assert res1["blend_slew_pass"] is True
    assert res1["cam_floor_anti_clip_pass"] is True
    assert res1["latency_ms"]["p99"] < 20.0, f"50 Hz latency budget exceeded: p99={res1['latency_ms']['p99']} ms"

    # Bitwise-identical deterministic replay check
    assert res1["determinism"]["qpos_sha256"] == res2["determinism"]["qpos_sha256"]
    assert res1["determinism"]["targets_sha256"] == res2["determinism"]["targets_sha256"]

    # HUD overlay formatting check (compact vs F1 full help)
    tel = rt1.step(ControlInput())
    cam = FollowCamera()
    tl_compact, bl_compact = build_hud_overlay(tel, camera=cam, active_keys="W+A", full_help=False)
    tl_full, bl_full = build_hud_overlay(tel, camera=cam, active_keys="W+A", full_help=True)
    assert "[WIP]" in tl_compact[1] or "[VERIFIED]" in tl_compact[1]
    assert "W+A" in tl_compact[1]
    assert "BAT" in tl_compact[1] and "THERM" in tl_compact[1]
    assert len(bl_full[0].splitlines()) > len(bl_compact[0].splitlines())


def test_c2_pause_uses_p_key_not_space_and_centered_pause_hud() -> None:
    import glfw

    ctrl = TeleopInputController()
    # Pressing Space must NOT accidentally pause
    ctrl.on_key_event("SPACE", True)
    ctrl.on_key_event("SPACE", False)
    assert ctrl.consume_ui_actions()["toggle_pause"] is False

    # Pressing P edge-triggers pause; repeat & release do not re-trigger
    ctrl.on_key_event("P", True, is_repeat=False)
    ctrl.on_key_event("P", True, is_repeat=True)
    ctrl.on_key_event("P", False)
    assert ctrl.consume_ui_actions()["toggle_pause"] is True
    assert ctrl.consume_ui_actions()["toggle_pause"] is False

    keymap = _build_glfw_keymap(glfw)
    assert keymap[glfw.KEY_P] == "P"
    assert glfw.KEY_SPACE not in keymap

    world = build_runtime_world(corner="light_cold", scene="flat")
    rt = UnifiedRuntime(world, resolve_skill_registry(use_manifest=False))
    tel = rt.step(ControlInput())
    cam = FollowCamera()
    tl_paused, bl_compact = build_hud_overlay(tel, camera=cam, active_keys="(idle)", paused=True, full_help=False)
    _, bl_full = build_hud_overlay(tel, camera=cam, active_keys="(idle)", paused=True, full_help=True)
    assert "[PAUSED]" in tl_paused[1]
    assert "P Pause" in bl_compact[1] and "Space" not in bl_compact[1]
    assert "Pause (P)" in bl_full[1] and "Space" not in bl_full[0] and "Space" not in bl_full[1]

    assert pause_hud_banner(False) == ""
    banner = pause_hud_banner(True)
    assert "PAUSED" in banner and "Press P to Resume" in banner
