"""Unit and closed-loop tests for Goose V0.3R3 V3 100 Hz dual-policy runtime & teleop."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import ast
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import torch
from torch import nn

from ..plant import digest, load_model, spec_for
from .abi import (
    CerebellumController,
    V3_ABI_VERSION,
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_COMMAND_SLICE,
    V3_HEIGHT_SCAN_LOCAL_X,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_POLICY_DT,
    V3SafetyConfig,
    V3UnifiedTargets,
    v3_artifacts_root,
)
from .runtime import (
    ActionGoal,
    ActionGoalStatus,
    CAMERA_MODES,
    CAM_FLOOR_CLEARANCE_M,
    CANONICAL_V3_SKILLS,
    CROUCH_PRESET_HEIGHT_M,
    DEFAULT_CMD_LEASE_TIMEOUT_S,
    DerateLevel,
    DualPolicyCerebellumRunner,
    NOMINAL_COM_HEIGHT_M,
    PickupGoal,
    PickupGoalAdapter,
    PickupPhase,
    SYSTEM15_SCHEMA_VERSION,
    SYSTEM15_TERRAIN_SUMMARY_KEYS,
    SYSTEM15_TOP_LEVEL_KEYS,
    SkillCerebellumRunner,
    SkillRegistry,
    TAB_LOCAL_OFFSETS,
    TERRAIN_DIRECT_KEYS,
    V3FollowCamera,
    V3PolicyRegistry,
    V3ScriptSegment,
    V3TeleopInputController,
    V3_PICKUP_NOMINAL_COM_H,
    V3_PICKUP_SQUAT_COM_H,
    build_v3_hud_overlay,
    build_v3_world,
    camera_eye_position,
    collect_world_sensors,
    compute_cargo_tab_local,
    distill_terrain_summary,
    pause_hud_banner,
    qpos_yaw_rad,
    resolve_skill_registry,
    resolve_v3_artifacts_root,
    resolve_v3_policy_registry,
    run_v3_headless_script,
)
from .runtime.dual_runner import (
    DEFAULT_RUN_PHASE_HZ,
    DEFAULT_STANDUP_RECOVERY_UP_Z,
    DEFAULT_WALK_PHASE_HZ,
    OPTIONAL_SKILL_RELATIVE_PATHS,
    OMNI_COMBO_MAX_REVERSE_VX_MPS,
    OMNI_EXIT_WALK_RAMP_TICKS,
    OMNI_PURE_MAX_REVERSE_VX_MPS,
    OMNI_REVERSE_MAX_ABS_VYAW_RAD_S,
    OMNI_VX_SLEW_PER_TICK,
    RUN_DECEL_CYCLIC_SPEED_MPS,
    RUN_NOMINAL_COM_HEIGHT_M,
    RUN_STOP_MAX_TICKS,
    RUN_STOP_MIN_TICKS,
    RUN_STOP_SETTLE_TICKS,
    RUN_TO_WALK_HANDOFF_BVX_MPS,
    RUN_TO_WALK_MIN_TICKS,
    SPRINT_FALLBACK_COOLDOWN_TICKS,
    SPRINT_FALLBACK_WALK_VX_MPS,
    SPRINT_GATHER_MAX_TICKS,
    SPRINT_GATHER_MIN_TICKS,
    STANDUP_EXIT_MAX_SPEED_XY_MPS,
    STANDUP_EXIT_MIN_COM_HEIGHT_M,
    STUCK_HARD_MAX_UP_Z,
    STUCK_HARD_TIMEOUT_TICKS,
    STUCK_TRIGGER_ATTEMPT_TICKS,
    STUCK_WEDGED_ATTEMPT_TICKS,
    STUCK_WEDGED_MAX_COM_H_SPAN_M,
    STUCK_WEDGED_MAX_UP_Z_SPAN,
    UNSTICK_REFLEX_TICKS,
    get_obs_cmd10,
)
from .runtime.protocol import (
    BEAK_EE_FRAMES,
    BEAK_GRIP_TORQUE_DEFAULT_NM,
    BEAK_GRIP_TORQUE_MAX_NM,
    BeakEEGoal,
    LOCO_MANIP_FEEDBACK_KEYS,
    LOCO_MANIP_SCHEMA_VERSION,
    LOCO_MANIP_STATE_KEYS,
    LOCO_MANIP_TORSO_PITCH_MAX_RAD,
    LOCO_MANIP_TORSO_PITCH_MIN_RAD,
    LocoManipFeedback,
    V3_OBS_TORSO_PITCH_IDX,
    export_loco_manip_state,
    resolve_cmd10_scalar,
    serialize_loco_manip_state,
)
from .runtime.teleop import (
    ACTION_DOCK_BUTTON_SPECS,
    BEAK_OPEN_RAD,
    SPRINT_TURN_CLAMP_RAD_S,
    V3ActionDock,
    V3_TELEOP_TILES,
    _build_glfw_keymap,
    build_arg_parser,
)
from .terrain_arena import (
    FLOOR_Z_BASE,
    OBSTACLE_APRON_SPAWN_KNEE_BEND_RAD,
    OBSTACLE_APRON_SPAWN_LX_M,
    OBSTACLE_APRON_SPAWN_TILES,
    OPEN_ROUGH_FLAT_ARENA_CENTER_XY,
    V3CPUTerrainWorld,
    V3_TERRAIN_CATEGORIES,
    build_v3_tile_model,
    compute_sole_toe_heel_clearance,
)


def _export_const_v3_actor(
    path: Path,
    target_vec: Sequence[float],
    *,
    write_receipt: bool = True,
    corrupt_sha: bool = False,
    phase_hz: float | None = None,
) -> Path:
    """Export a deterministic 458 -> 18 ONNX actor outputting constant target_vec."""
    arr = np.asarray(target_vec, dtype=np.float32)
    assert arr.shape == (V3_N_JOINTS,)

    class _ConstActor(nn.Module):
        def __init__(self, vec: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("zero_w", torch.zeros((V3_OBS_DIM, V3_N_JOINTS), dtype=torch.float32))
            self.register_buffer("bias", torch.tensor(vec, dtype=torch.float32))

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return obs @ self.zero_w + self.bias

    model = _ConstActor(arr).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, V3_OBS_DIM), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["obs"],
        output_names=["targets"],
        dynamic_axes={"obs": {0: "batch"}, "targets": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    if write_receipt:
        receipt: dict[str, object] = {
            "abi_version": V3_ABI_VERSION,
            "actor": path.name,
            "actor_sha256": ("0" * 64) if corrupt_sha else digest(path),
            "actor_contract": {
                "obs_dim": V3_OBS_DIM,
                "action_dim": V3_N_JOINTS,
                "action_gain": 0.45,
                "knee_bend_rad": 0.18,
            },
        }
        if phase_hz is not None:
            receipt["metadata"] = {"phase_hz": float(phase_hz)}
        path.with_name("policy_v3.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return path


def _resolve_test_standup_onnx(tmp_path: Path, spec) -> Path:
    """Return promoted standup_v3.onnx when present, else export a deterministic V3 standup actor."""
    canonical = v3_artifacts_root() / "standup" / "standup_v3.onnx"
    if canonical.is_file():
        return canonical
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    return _export_const_v3_actor(tmp_path / "_fallback_standup" / "standup_v3.onnx", neutral)


def _make_fallen_sensors(spec, *, nq: int, nv: int, com_height_m: float = 0.08) -> dict[str, np.ndarray | float]:
    qpos = np.zeros(nq, dtype=np.float64)
    # 90 deg roll about X so torso up_z drops near 0.0 (< 0.55 fall threshold)
    qpos[2] = com_height_m
    qpos[3:7] = np.array([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0), 0.0, 0.0], dtype=np.float64)
    qpos[spec.qpos_adr] = np.asarray(spec.neutral, dtype=np.float64)
    return {
        "qpos": qpos,
        "qvel": np.zeros(nv, dtype=np.float64),
        "sim_time_s": 0.0,
        "extero_valid": 1.0,
        "height_scan": np.full(187, -0.08, dtype=np.float32),
        "com_height_m": com_height_m,
        "foot_contact": np.zeros(2, dtype=np.float32),
        "head_beak_force_n": 0.0,
        "self_penetration_min_m": 0.0,
        "positive_power_w": 0.0,
        "peak_torque_nm": 0.0,
        "max_thermal": 0.0,
    }


def _make_upright_sensors(spec, *, nq: int, nv: int, extero_valid: float = 1.0) -> dict[str, np.ndarray | float]:
    qpos = np.zeros(nq, dtype=np.float64)
    qpos[2] = 0.326
    qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qpos[spec.qpos_adr] = np.asarray(spec.neutral, dtype=np.float64)
    return {
        "qpos": qpos,
        "qvel": np.zeros(nv, dtype=np.float64),
        "sim_time_s": 0.0,
        "extero_valid": extero_valid,
        "height_scan": np.full(187, -0.22, dtype=np.float32),
        "com_height_m": 0.326,
        "foot_contact": np.ones(2, dtype=np.float32),
        "head_beak_force_n": 0.0,
        "self_penetration_min_m": 0.0,
        "positive_power_w": 0.0,
        "peak_torque_nm": 0.0,
        "max_thermal": 0.0,
    }


def test_registry_discovers_certified_standup_and_handles_missing_locomotion(tmp_path: Path) -> None:
    spec = spec_for("light", load_model("light"))
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0

    # Staged canonical root verifies discovery of certified standup_v3.onnx + graceful missing locomotion
    staged_root = tmp_path / "staged_root"
    staged_su = _export_const_v3_actor(staged_root / "standup" / "standup_v3.onnx", neutral)
    reg = resolve_v3_policy_registry(artifacts_root=staged_root)
    assert reg.standup is not None
    assert reg.standup.onnx_path.resolve() == staged_su.resolve()
    assert reg.standup.status == "certified"
    assert reg.locomotion is None
    assert reg.run is None
    assert reg.list_skills() == CANONICAL_V3_SKILLS

    # Also verify live artifacts root cleanly whether promoted standup_v3.onnx is present or quarantined
    live_root = v3_artifacts_root()
    live_su = live_root / "standup" / "standup_v3.onnx"
    live_reg = resolve_v3_policy_registry(artifacts_root=live_root)
    if live_su.is_file():
        assert live_reg.standup is not None
        assert live_reg.standup.onnx_path.resolve() == live_su.resolve()
        assert live_reg.standup.status == "certified"
    else:
        assert live_reg.standup is None

    # Empty artifacts root gracefully resolves all canonical slots to None
    empty_reg = resolve_v3_policy_registry(artifacts_root=tmp_path / "empty_root")
    assert empty_reg.standup is None
    assert empty_reg.locomotion is None
    assert empty_reg.run is None
    assert empty_reg.list_skills() == CANONICAL_V3_SKILLS


def test_neutral_hold_fallback_and_receipt_guards(tmp_path: Path) -> None:
    spec = spec_for("light", load_model("light"))
    runner = DualPolicyCerebellumRunner(spec=spec, artifacts_root=tmp_path)
    assert not runner.has_standup_policy
    assert not runner.has_locomotion_policy

    world = build_v3_world(mass="light", tile_id="flat_micro", arena=False)
    for _ in range(40):
        targets, tel, _ = runner.step_world_velocity(world, extero_valid=1.0, vx=0.0)
        assert targets.shape == (V3_N_JOINTS,)
        assert np.all(np.isfinite(targets))
        assert tel.extra["active_policy"] == "neutral_hold"
        assert tel.beak_target_rad == 0.0
    assert tel.up_z > 0.90
    assert tel.all_safe

    # Receipt SHA-256 mismatch is rejected
    bad_dir = tmp_path / "bad_sha" / "locomotion"
    neutral = spec.neutral.astype(np.float32)
    bad_onnx = _export_const_v3_actor(bad_dir / "locomotion_v3.onnx", neutral, corrupt_sha=True)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        DualPolicyCerebellumRunner(spec=spec, artifacts_root=tmp_path, locomotion_onnx=bad_onnx)

    # Quiet-beak violation is rejected
    noisy_vec = neutral.copy()
    noisy_vec[V3_BEAK_AXIS] = -0.15
    beak_dir = tmp_path / "noisy_beak" / "locomotion"
    noisy_onnx = _export_const_v3_actor(beak_dir / "locomotion_v3.onnx", noisy_vec)
    with pytest.raises(ValueError, match="quiet-beak"):
        DualPolicyCerebellumRunner(spec=spec, artifacts_root=tmp_path, locomotion_onnx=noisy_onnx)


def test_dual_policy_routing_hot_swap_and_blending(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    su_path = _resolve_test_standup_onnx(tmp_path, spec)
    assert su_path.is_file()

    # Stage empty locomotion dir first alongside real standup_v3.onnx
    art_root = tmp_path / "artifacts"
    (art_root / "standup").mkdir(parents=True, exist_ok=True)
    (art_root / "locomotion").mkdir(parents=True, exist_ok=True)

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=art_root,
        standup_onnx=su_path,
        blend_ticks=4,
    )
    assert runner.has_standup_policy
    assert not runner.has_locomotion_policy

    # Stand mode falls back to neutral_hold when locomotion_v3.onnx is absent
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    for _ in range(5):
        targets, tel = runner.step_velocity(upright, vx=0.0, mode="stand")
        assert tel.extra["active_policy"] == "neutral_hold"
        assert tel.beak_target_rad == 0.0
    assert runner.controller.tick_count == 5

    # Export two distinct valid 458->18 locomotion actors (quiet beak at index 5 == 0.0)
    cmd_lo = np.asarray(spec.command_ranges[:, 0], dtype=np.float32)
    cmd_hi = np.asarray(spec.command_ranges[:, 1], dtype=np.float32)
    hard_lo = np.asarray(spec.hard_ranges[:, 0], dtype=np.float32)
    hard_hi = np.asarray(spec.hard_ranges[:, 1], dtype=np.float32)

    target_a = spec.neutral.astype(np.float32).copy()
    target_a[V3_BEAK_AXIS] = 0.0
    target_a[7] = float(np.clip(target_a[7] + 0.08, cmd_lo[7], cmd_hi[7]))
    target_a[13] = float(np.clip(target_a[13] + 0.08, cmd_lo[13], cmd_hi[13]))
    loco_a = _export_const_v3_actor(tmp_path / "stage_a" / "loco_a.onnx", target_a)

    target_b = spec.neutral.astype(np.float32).copy()
    target_b[V3_BEAK_AXIS] = 0.0
    target_b[7] = float(np.clip(target_b[7] - 0.08, cmd_lo[7], cmd_hi[7]))
    target_b[13] = float(np.clip(target_b[13] - 0.08, cmd_lo[13], cmd_hi[13]))
    loco_b = _export_const_v3_actor(tmp_path / "stage_b" / "loco_b.onnx", target_b)

    # Hot-swap loco_a live without resetting controller tick_count/history
    prev_targets = targets.copy()
    runner.hot_swap("locomotion", loco_a)
    assert runner.has_locomotion_policy
    assert runner.controller.tick_count == 5

    for _ in range(6):
        t_out, tel = runner.step_velocity(upright, vx=0.35, mode="locomotion")
        assert tel.extra["active_policy"] == "locomotion"
        assert np.max(np.abs(t_out - prev_targets)) <= 0.15 + 1e-6
        assert t_out[V3_BEAK_AXIS] == 0.0
        prev_targets = t_out.copy()
    assert abs(float(t_out[7] - target_a[7])) < 1e-4

    # Test auto-reload via reload_if_changed() when locomotion_v3.onnx lands at canonical location
    canonical_loco = art_root / "locomotion" / "locomotion_v3.onnx"
    canonical_loco.write_bytes(loco_b.read_bytes())
    canonical_loco.with_name("policy_v3.json").write_text(
        loco_b.with_name("policy_v3.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    swapped = runner.reload_if_changed()
    assert "locomotion" in swapped
    assert runner.controller.tick_count == 11

    for _ in range(6):
        t_out, tel = runner.step_velocity(upright, vx=0.35, mode="locomotion")
        assert np.max(np.abs(t_out - prev_targets)) <= 0.15 + 1e-6
        prev_targets = t_out.copy()
    assert abs(float(t_out[7] - target_b[7])) < 1e-4

    # Routing to standup uses certified standup_v3.onnx and transitions cleanly back to locomotion
    t_su, tel_su = runner.step_velocity(upright, mode="standup")
    assert tel_su.policy_mode == "standup"
    assert tel_su.extra["active_policy"] == "standup"
    assert t_su[V3_BEAK_AXIS] == 0.0
    assert np.all(t_su >= hard_lo - 1e-6)
    assert np.all(t_su <= hard_hi + 1e-6)

    t_back, tel_back = runner.step_velocity(upright, vx=0.25, mode="locomotion")
    assert tel_back.extra["active_policy"] == "locomotion"
    assert runner.blend_remaining >= 0
    assert t_back[V3_BEAK_AXIS] == 0.0


def test_auto_standup_fall_and_recovery_routing(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    su_path = _resolve_test_standup_onnx(tmp_path, spec)
    loco_onnx = _export_const_v3_actor(tmp_path / "locomotion_v3.onnx", spec.neutral.astype(np.float32))
    safety = V3SafetyConfig(auto_standup_trigger_ticks=3, standup_settle_ticks=4)

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty_root",
        standup_onnx=su_path,
        locomotion_onnx=loco_onnx,
        safety=safety,
        auto_standup_enabled=True,
    )

    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fallen = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv)

    # Initially upright -> locomotion
    _, tel = runner.step_velocity(upright, vx=0.3)
    assert tel.policy_mode == "locomotion"
    assert tel.extra["active_policy"] == "locomotion"

    # Hold fallen for auto_standup_trigger_ticks -> latches auto-standup & routes to standup_v3.onnx
    for _ in range(3):
        _, tel = runner.step_velocity(fallen, vx=0.3)
    assert tel.auto_standup_active is True
    assert tel.policy_mode == "standup"
    assert tel.extra["active_policy"] == "standup"

    # Recover upright for standup_settle_ticks -> clears auto-standup and returns to locomotion
    for _ in range(10):
        _, tel = runner.step_velocity(upright, vx=0.0)
    assert tel.auto_standup_active is False
    assert tel.policy_mode == "stand"
    assert tel.extra["active_policy"] == "locomotion"


def test_rua_waypoint_and_blind_extero_masking(tmp_path: Path) -> None:
    spec = spec_for("light", load_model("light"))
    su_path = _resolve_test_standup_onnx(tmp_path, spec)
    seen_obs: list[np.ndarray] = []

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path,
        standup_onnx=su_path,
    )
    orig_route = runner._route_policy

    def _spy_route(obs_458: np.ndarray) -> np.ndarray:
        seen_obs.append(obs_458.copy())
        return orig_route(obs_458)

    runner.controller.policy_fn = _spy_route

    world = build_v3_world(mass="light", tile_id="stairs_varied", arena=False)

    # Inside RUA waypoint deadband -> stand mode (zero velocities)
    _, tel_dead, _ = runner.step_world_rua_waypoint(
        world,
        dx_local=0.01,
        dy_local=0.01,
        dyaw_local=0.01,
        extero_valid=1.0,
    )
    assert tel_dead.policy_mode == "stand"
    assert tel_dead.extra.get("upper_layer") == "RUA"
    assert tel_dead.cmd_vx == 0.0 and tel_dead.cmd_vy == 0.0 and tel_dead.cmd_vyaw == 0.0
    obs_perc = seen_obs[-1]
    assert obs_perc[V3_COMMAND_SLICE.start + 11] == pytest.approx(1.0)
    assert obs_perc[270] == pytest.approx(1.0)
    assert float(np.max(np.abs(obs_perc[V3_HEIGHT_SCAN_SLICE]))) > 0.01

    # Far RUA waypoint with blind toggle (extero_valid=0) -> locomotion + strictly zeroed scan
    for _ in range(10):
        _, tel_wp, _ = runner.step_world_waypoint(
            world,
            dx_local=1.0,
            dy_local=-0.25,
            dyaw_local=0.40,
            extero_valid=0.0,
        )
    assert tel_wp.policy_mode == "locomotion"
    assert tel_wp.extra.get("upper_layer") == "RUA"
    assert tel_wp.extero_valid == 0.0
    assert tel_wp.cmd_vx > 0.0
    assert tel_wp.beak_target_rad == 0.0
    obs_blind = seen_obs[-1]
    assert np.all(obs_blind[V3_HEIGHT_SCAN_SLICE] == 0.0)
    assert float(obs_blind[270]) == 0.0


def test_teleop_no_mujoco_viewer_import_in_v3_runtime() -> None:
    runtime_dir = Path(__file__).resolve().parent / "runtime"
    for fname in ("dual_runner.py", "protocol.py", "teleop.py"):
        tree = ast.parse((runtime_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "mujoco.viewer", f"{fname} must not import mujoco.viewer"
            elif isinstance(node, ast.ImportFrom):
                if node.module and "viewer" in node.module:
                    raise AssertionError(f"{fname} must not import from {node.module}")
            elif isinstance(node, ast.Attribute) and node.attr in ("viewer", "launch_passive"):
                raise AssertionError(f"{fname} must not reference .{node.attr}")


def test_teleop_pause_blind_crouch_and_12_terrains() -> None:
    ctrl = V3TeleopInputController()

    # Pause uses P only; SPACE is unmapped and never pauses
    assert pause_hud_banner(False) == ""
    assert pause_hud_banner(True) == "PAUSED -- Press P to Resume"
    ctrl.on_key_event("SPACE", True)
    ctrl.on_key_event("SPACE", False)
    assert ctrl.consume_ui_actions()["toggle_pause"] is False
    ctrl.on_key_event("P", True)
    ctrl.on_key_event("P", False)
    assert ctrl.consume_ui_actions()["toggle_pause"] is True

    # Blind toggle via B
    assert ctrl.extero_valid == 1.0
    ctrl.on_key_event("B", True)
    ctrl.on_key_event("B", False)
    assert ctrl.extero_valid == 0.0
    ctrl.on_key_event("B", True)
    ctrl.on_key_event("B", False)
    assert ctrl.extero_valid == 1.0

    # Crouch +/- & preset C clamped strictly to safety bounds
    assert ctrl.target_com_height == pytest.approx(NOMINAL_COM_HEIGHT_M)
    ctrl.on_key_event("C", True)
    ctrl.on_key_event("C", False)
    assert ctrl.target_com_height == pytest.approx(CROUCH_PRESET_HEIGHT_M)
    for _ in range(30):
        ctrl.on_key_event("MINUS", True)
        ctrl.on_key_event("MINUS", False)
    assert ctrl.target_com_height == pytest.approx(ctrl.safety.min_com_height_m)
    for _ in range(30):
        ctrl.on_key_event("PLUS", True)
        ctrl.on_key_event("PLUS", False)
    assert ctrl.target_com_height == pytest.approx(ctrl.safety.max_com_height_m)

    # Terrain selector keys preserve '7' exclusively for [7] Stand Hold; all 13 tiles reachable via dock/[ ]/T/F2-F4
    assert len(V3_TERRAIN_CATEGORIES) == 12
    assert len(V3_TELEOP_TILES) == 13
    assert "7" not in TERRAIN_DIRECT_KEYS
    assert TERRAIN_DIRECT_KEYS["F2"] == 10
    assert TERRAIN_DIRECT_KEYS["F3"] == 11
    assert TERRAIN_DIRECT_KEYS["F4"] == 12
    assert V3_TELEOP_TILES[12] == "open_rough_flat"
    visited: set[int] = set()
    for key, expected_idx in TERRAIN_DIRECT_KEYS.items():
        ctrl.on_key_event(key, True)
        ctrl.on_key_event(key, False)
        act = ctrl.consume_ui_actions()
        assert act["terrain_index"] == expected_idx
        visited.add(int(act["terrain_index"]))
    assert visited == set(range(13)) - {6}

    # Pressing '7' triggers Stand Hold and NEVER triggers a terrain switch
    ctrl.on_key_event("7", True)
    ctrl.on_key_event("7", False)
    act7 = ctrl.consume_ui_actions()
    assert act7["terrain_index"] is None
    step7 = ctrl.step(V3_POLICY_DT)
    assert step7.request_stand_hold is True
    assert ctrl.stand_hold_active is True

    # T / PREV_TERRAIN cycling
    ctrl.on_key_event("T", True)
    ctrl.on_key_event("T", False)
    ctrl.on_key_event("PREV_TERRAIN", True)
    ctrl.on_key_event("PREV_TERRAIN", False)
    assert ctrl.consume_ui_actions()["terrain_delta"] == 0

    # Opposing-key cancellation & focus loss cleanup
    ctrl.on_key_event("W", True)
    ctrl.on_key_event("S", True)
    tvx, _, _, _ = ctrl.compute_target_velocities()
    assert tvx == 0.0
    ctrl.on_focus_change(False)
    assert len(ctrl.pressed) == 0


def test_follow_camera_anticlip_and_hud_overlay(tmp_path: Path) -> None:
    world = build_v3_world(mass="light", tile_id="flat_micro", arena=False)
    cam = V3FollowCamera(mode="chase_follow", floor_z=FLOOR_Z_BASE)
    torso_com = world.data.subtree_com[world.torso_id].copy()
    cam.reset(torso_pos=torso_com, yaw_rad=qpos_yaw_rad(world.data.qpos), floor_z=FLOOR_Z_BASE)
    cam.elevation_deg = 25.0  # force low eye candidate that anti-clip must lift
    mjv_cam = cam.update(
        torso_com=torso_com,
        torso_vel_xy=np.array([0.4, 0.0]),
        heading_yaw_rad=0.0,
        policy_mode="locomotion",
        target_com_height=0.326,
        dt=V3_POLICY_DT,
        model=world.model,
        data=world.data,
        floor_z=FLOOR_Z_BASE,
    )
    eye = camera_eye_position(mjv_cam)
    assert eye[2] >= FLOOR_Z_BASE + CAM_FLOOR_CLEARANCE_M - 1e-4

    prev_mode = cam.mode
    next_mode = cam.cycle_mode()
    assert next_mode in CAMERA_MODES and next_mode != prev_mode

    spec = world.spec
    su_path = _resolve_test_standup_onnx(tmp_path, spec)
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty_root",
        standup_onnx=su_path,
    )
    sensors = collect_world_sensors(world, extero_valid=0.0)
    _, tel = runner.step_velocity(sensors, vx=0.0)
    tl, bl = build_v3_hud_overlay(
        tel,
        camera=cam,
        active_keys="W+B",
        tile_id="flat_micro",
        paused=True,
        full_help=True,
    )
    assert "[PAUSED]" in tl[1]
    assert "BLIND (extero_valid=0)" in tl[1]
    assert "flat_micro (1/12)" in tl[1]
    assert "Pause (P)" in bl[1]


def test_headless_script_deterministic_and_beak_quiet(tmp_path: Path) -> None:
    world = build_v3_world(mass="light", tile_id="flat_micro", arena=False)
    su_path = _resolve_test_standup_onnx(tmp_path, world.spec)
    runner = DualPolicyCerebellumRunner(
        spec=world.spec,
        artifacts_root=tmp_path / "empty_root",
        standup_onnx=su_path,
    )
    short_script = (
        V3ScriptSegment("stand", 0.30),
        V3ScriptSegment("crouch_blind", 0.30, edge_keys=("C", "B")),
        V3ScriptSegment("walk", 0.30, keys=("W",)),
    )
    r1 = run_v3_headless_script(runner, world, script=short_script, auto_exit_s=0.90)
    r2 = run_v3_headless_script(runner, world, script=short_script, auto_exit_s=0.90)
    assert r1["pass"] is True
    assert r1["total_ticks"] == 45
    assert r1["quiet_beak_violations"] == 0
    assert r1["all_safe_ticks"] == r1["total_ticks"]
    assert r1["determinism"] == r2["determinism"]


# ---------------------------------------------------------------------------
# V3 Outer Runtime Protocol & API Upgrades (V3_ABI_SPEC.md Section 6)
# ---------------------------------------------------------------------------


def _export_beak_gated_v3_actor(path: Path, base_target: Sequence[float]) -> Path:
    """Export a 458 -> 18 ONNX actor honoring quiet-beak gating when cmd[9]==0 else cmd[9]."""
    arr = np.asarray(base_target, dtype=np.float32)
    assert arr.shape == (V3_N_JOINTS,)

    class _BeakGatedActor(nn.Module):
        def __init__(self, vec: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("bias", torch.tensor(vec, dtype=torch.float32))
            self.register_buffer("beak_mask", torch.zeros(V3_N_JOINTS, dtype=torch.float32))
            self.beak_mask[V3_BEAK_AXIS] = 1.0

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            beak_cmd = obs[:, V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX : V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX + 1]
            beak_val = torch.clamp(beak_cmd, -0.65, 0.0)
            base = self.bias.unsqueeze(0).expand(obs.shape[0], -1)
            return base * (1.0 - self.beak_mask) + beak_val * self.beak_mask

    model = _BeakGatedActor(arr).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, V3_OBS_DIM), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["obs"],
        output_names=["targets"],
        dynamic_axes={"obs": {0: "batch"}, "targets": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    receipt = {
        "abi_version": V3_ABI_VERSION,
        "actor": path.name,
        "actor_sha256": digest(path),
        "actor_contract": {"obs_dim": V3_OBS_DIM, "action_dim": V3_N_JOINTS},
    }
    path.with_name("policy_v3.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return path


def test_skill_registry_n_skill_hot_swap_and_standup_preemption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert V3PolicyRegistry is SkillRegistry
    assert SkillCerebellumRunner is DualPolicyCerebellumRunner

    # Env var resolution honors both GOOSE_V3_ARTIFACTS_DIR and GOOSE_V3_ARTIFACTS_ROOT
    dir_a = tmp_path / "env_dir"
    dir_b = tmp_path / "env_root"
    monkeypatch.delenv("GOOSE_V3_ARTIFACTS_DIR", raising=False)
    monkeypatch.setenv("GOOSE_V3_ARTIFACTS_ROOT", str(dir_b))
    assert resolve_v3_artifacts_root() == dir_b
    monkeypatch.setenv("GOOSE_V3_ARTIFACTS_DIR", str(dir_a))
    assert resolve_v3_artifacts_root() == dir_a
    monkeypatch.delenv("GOOSE_V3_ARTIFACTS_DIR", raising=False)
    monkeypatch.delenv("GOOSE_V3_ARTIFACTS_ROOT", raising=False)

    # Empty root resolves all 4 canonical slots gracefully to None
    empty_reg = resolve_skill_registry(artifacts_root=tmp_path / "empty")
    assert empty_reg.list_skills() == CANONICAL_V3_SKILLS
    assert empty_reg.loaded_skills() == ()
    for slot in ("standup", "locomotion", "pickup", "jump"):
        assert empty_reg.get(slot) is None

    model = load_model("light")
    spec = spec_for("light", model)
    su_path = _resolve_test_standup_onnx(tmp_path, spec)
    assert su_path.is_file()

    art_root = tmp_path / "art"
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0

    pickup_vec = neutral.copy()
    pickup_vec[8] = float(np.clip(neutral[8] + 0.05, spec.command_ranges[8, 0], spec.command_ranges[8, 1]))
    jump_vec = neutral.copy()
    jump_vec[9] = float(np.clip(neutral[9] + 0.06, spec.command_ranges[9, 0], spec.command_ranges[9, 1]))
    climb_vec = neutral.copy()
    climb_vec[14] = float(np.clip(neutral[14] + 0.05, spec.command_ranges[14, 0], spec.command_ranges[14, 1]))

    pickup_onnx = _export_beak_gated_v3_actor(art_root / "pickup" / "pickup_v3.onnx", pickup_vec)
    jump_onnx = _export_const_v3_actor(tmp_path / "custom_jump" / "jump_v3.onnx", jump_vec)
    climb_onnx = _export_const_v3_actor(tmp_path / "custom_climb" / "climb_v3.onnx", climb_vec)

    safety = V3SafetyConfig(auto_standup_trigger_ticks=2, standup_settle_ticks=3)
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=art_root,
        standup_onnx=su_path,
        safety=safety,
        blend_ticks=0,
    )
    assert runner.has_standup_policy
    assert not runner.has_locomotion_policy
    assert runner.has_pickup_policy
    assert not runner.has_jump_policy
    assert set(runner.loaded_skills) == {"standup", "pickup"}

    # Missing jump slot gracefully falls back to neutral_hold without crashing
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    _, tel_miss = runner.step_velocity(upright, vx=0.0, skill="jump")
    assert tel_miss.extra["active_policy"] == "neutral_hold"

    # Hot-swap reserved jump slot & dynamically register custom "climb" skill (with blend on custom hot_swap)
    runner_blend = DualPolicyCerebellumRunner(spec=spec, artifacts_root=tmp_path / "empty_blend", blend_ticks=4)
    runner_blend.step_velocity(upright, vx=0.0)
    assert runner_blend.active_policy_slot == "neutral_hold"
    runner_blend.register_skill("climb", climb_onnx)
    assert runner_blend.blend_remaining == 4

    runner.hot_swap("jump", jump_onnx)
    runner.register_skill("climb", climb_onnx)
    assert runner.has_jump_policy
    assert runner.has_skill("climb")

    _, tel_j = runner.step_velocity(upright, vx=0.0, skill="jump")
    assert tel_j.extra["active_policy"] == "jump"
    _, tel_c = runner.step_velocity(upright, vx=0.0, skill="climb")
    assert tel_c.extra["active_policy"] == "climb"

    # Auto-reload discovers newly landed locomotion_v3.onnx at canonical path
    loco_onnx = _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", neutral)
    assert loco_onnx.is_file()
    swapped = runner.reload_if_changed()
    assert "locomotion" in swapped
    assert runner.has_locomotion_policy

    # Unregister custom skill cleanly
    runner.unregister_skill("climb")
    assert not runner.has_skill("climb")
    with pytest.raises(ValueError, match="Unknown"):
        runner.select_skill("climb")

    # Strict preemption invariant: fall during ACTIVE pickup goal -> standup ALWAYS wins
    fb = runner.send_goal(
        ActionGoal(
            goal_id="pick-001",
            skill="pickup",
            pickup_goal=PickupGoal(target_xyz_yaw=(0.55, 0.0, 0.05, 0.0), operation="pick", cargo_kind="blue"),
        )
    )
    assert fb.status == ActionGoalStatus.ACTIVE
    _, tel_p, fb_p = runner.step_goal(upright, refresh_lease=True)
    assert tel_p.extra["active_policy"] == "pickup"
    assert fb_p.status == ActionGoalStatus.ACTIVE
    assert fb_p.pickup_phase == PickupPhase.APPROACHING

    fallen = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv)
    for _ in range(2):
        _, tel_f, fb_f = runner.step_goal(fallen, refresh_lease=True)
    assert tel_f.auto_standup_active is True
    assert tel_f.policy_mode == "standup"
    assert tel_f.extra["active_policy"] == "standup"
    assert fb_f.status == ActionGoalStatus.PREEMPTED_BY_STANDUP
    assert fb_f.status.value == "PREEMPTED_BY_STANDUP"
    assert fb_f.active_skill == "standup"

    # Verify pickup ONNX path recorded cleanly
    assert runner.registry.pickup is not None
    assert runner.registry.pickup.onnx_path.resolve() == pickup_onnx.resolve()


def test_derate_level_scaling_and_cancel_and_hold(tmp_path: Path) -> None:
    assert [lvl.value for lvl in DerateLevel] == ["NORMAL", "CAUTIOUS", "CRAWL", "HOLD"]
    assert float(DerateLevel.NORMAL) == pytest.approx(1.0)
    assert float(DerateLevel.CAUTIOUS) == pytest.approx(0.6)
    assert float(DerateLevel.CRAWL) == pytest.approx(0.3)
    assert float(DerateLevel.HOLD) == pytest.approx(0.0)
    assert DerateLevel.from_any("cautious") is DerateLevel.CAUTIOUS
    assert DerateLevel.from_any(0.3) is DerateLevel.CRAWL

    model = load_model("light")
    spec = spec_for("light", model)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)

    # Actor commanding a +0.20 rad jump on hip_roll (exceeds 0.15 nominal slew)
    jump_tgt = spec.neutral.astype(np.float32).copy()
    jump_tgt[V3_BEAK_AXIS] = 0.0
    jump_tgt[7] = float(np.clip(jump_tgt[7] + 0.20, spec.command_ranges[7, 0], spec.command_ranges[7, 1]))
    loco_onnx = _export_const_v3_actor(tmp_path / "locomotion_v3.onnx", jump_tgt)

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path,
        locomotion_onnx=loco_onnx,
        blend_ticks=0,
    )

    # NORMAL (1.0): full velocity & 0.15 rad/tick slew
    _, tel_norm = runner.step_velocity(upright, vx=0.50, vy=0.20, vyaw=0.40)
    assert tel_norm.cmd_vx == pytest.approx(0.50)
    assert tel_norm.cmd_vy == pytest.approx(0.20)
    assert tel_norm.cmd_vyaw == pytest.approx(0.40)
    assert tel_norm.max_target_delta_rad <= 0.15 + 1e-5
    assert tel_norm.extra["derate_level"] == "NORMAL"

    # CAUTIOUS (0.6): 60% velocity & 0.09 rad/tick slew
    runner.reset()
    runner.set_derate_level(DerateLevel.CAUTIOUS)
    _, tel_caut = runner.step_velocity(upright, vx=0.50, vy=0.20, vyaw=0.40)
    assert tel_caut.cmd_vx == pytest.approx(0.30)
    assert tel_caut.cmd_vy == pytest.approx(0.12)
    assert tel_caut.cmd_vyaw == pytest.approx(0.24)
    assert tel_caut.max_target_delta_rad <= 0.09 + 1e-5
    assert tel_caut.extra["derate_level"] == "CAUTIOUS"

    # Waypoint velocity clamp also scales under CRAWL (0.3)
    runner.reset()
    runner.set_derate_level("CRAWL")
    _, tel_crawl = runner.step_rua_waypoint(upright, dx_local=2.0, dy_local=1.0, dyaw_local=1.5)
    assert tel_crawl.cmd_vx == pytest.approx(runner.safety.vla_max_vel[0] * 0.3)
    assert tel_crawl.cmd_vy == pytest.approx(runner.safety.vla_max_vel[1] * 0.3)
    assert tel_crawl.cmd_vyaw == pytest.approx(runner.safety.vla_max_vel[2] * 0.3)
    assert tel_crawl.max_target_delta_rad <= 0.045 + 1e-5
    assert tel_crawl.control_api_mode == "vla_waypoint"
    assert runner.effective_max_target_delta_rad == pytest.approx(0.045)
    assert runner.effective_torque_scale == pytest.approx(0.70)
    assert DerateLevel.NORMAL.torque_scale == pytest.approx(1.0)
    assert DerateLevel.CAUTIOUS.torque_scale == pytest.approx(0.85)
    assert DerateLevel.CRAWL.torque_scale == pytest.approx(0.70)
    assert DerateLevel.HOLD.torque_scale == pytest.approx(0.70)
    scaled_tau = runner.scale_torque_limits(np.array([10.0, 20.0], dtype=np.float32))
    np.testing.assert_allclose(scaled_tau, np.array([7.0, 14.0], dtype=np.float32), atol=1e-6)

    # cancel_and_hold locks SAFE_HOLD until explicitly cleared; is_terminal excludes SAFE_HOLD
    assert ActionGoalStatus.SAFE_HOLD.is_terminal is False
    runner.clear_hold()
    runner.send_goal(ActionGoal(goal_id="nav-42", skill="locomotion", dx_local=1.0))
    fb_hold = runner.cancel_and_hold("ood_abstain")
    assert fb_hold.status == ActionGoalStatus.SAFE_HOLD
    assert fb_hold.hold_reason == "ood_abstain"
    assert runner.safe_hold_active is True
    assert runner.derate_level == DerateLevel.HOLD
    assert runner.effective_max_target_delta_rad == pytest.approx(0.02)

    _, tel_hold = runner.step_velocity(
        upright,
        vx=0.60,
        vy=0.20,
        vyaw=0.50,
        upper_6dof=(0.2, 0.2, 0.1, -0.2, 0.1, -0.35),
        mode="locomotion",
        skill="pickup",
    )
    assert tel_hold.policy_mode == "stand"
    assert tel_hold.extra["active_policy"] == "locomotion"
    assert tel_hold.cmd_vx == 0.0 and tel_hold.cmd_vy == 0.0 and tel_hold.cmd_vyaw == 0.0
    assert tel_hold.beak_target_rad == 0.0
    assert tel_hold.max_target_delta_rad <= 0.02 + 1e-5
    assert tel_hold.smoothness_ok is True
    assert tel_hold.extra["goal_status"] == "SAFE_HOLD"
    assert tel_hold.extra["hold_reason"] == "ood_abstain"

    with pytest.raises(RuntimeError, match="SAFE_HOLD"):
        runner.send_goal(ActionGoal(skill="locomotion", dx_local=0.5))
    with pytest.raises(RuntimeError, match="SAFE_HOLD"):
        runner.set_derate_level(DerateLevel.NORMAL)

    fb_cleared = runner.clear_hold(derate_level=DerateLevel.NORMAL)
    assert fb_cleared.status == ActionGoalStatus.IDLE
    assert fb_cleared.hold_reason is None
    assert runner.safe_hold_active is False
    assert runner.derate_level == DerateLevel.NORMAL


def test_action_goal_lifecycle_and_safety_abort(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    loco_onnx = _export_const_v3_actor(tmp_path / "locomotion_v3.onnx", spec.neutral.astype(np.float32))
    runner = DualPolicyCerebellumRunner(spec=spec, artifacts_root=tmp_path, locomotion_onnx=loco_onnx)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)

    # IDLE initially
    fb0 = runner.get_feedback()
    assert fb0.status == ActionGoalStatus.IDLE
    assert fb0.goal_id is None

    # ACTIVE -> SUCCEEDED upon reaching world waypoint
    fb_start = runner.send_goal(
        ActionGoal(goal_id="wp-1", skill="locomotion", target_world_xy=(0.50, 0.0), target_world_yaw=0.0)
    )
    assert fb_start.status == ActionGoalStatus.ACTIVE
    assert fb_start.goal_id == "wp-1"

    _, tel1, fb1 = runner.step_goal(upright, refresh_lease=True)
    assert fb1.status == ActionGoalStatus.ACTIVE
    assert fb1.remaining_xy_m == pytest.approx(0.50, abs=1e-4)
    assert fb1.elapsed_s == pytest.approx(V3_POLICY_DT)
    assert tel1.policy_mode == "locomotion"

    arrived = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    arrived["qpos"][0] = 0.49
    arrived["sim_time_s"] = 0.04
    _, tel2, fb2 = runner.step_goal(arrived, refresh_lease=True)
    assert fb2.status == ActionGoalStatus.SUCCEEDED
    assert fb2.remaining_xy_m < runner.safety.vla_arrival_tol_m
    assert tel2.policy_mode == "stand"

    # ACTIVE -> CANCELED via cancel_goal()
    runner.send_goal(ActionGoal(goal_id="wp-2", skill="locomotion", dx_local=1.0))
    fb_cancel = runner.cancel_goal("wp-2")
    assert fb_cancel.status == ActionGoalStatus.CANCELED
    assert not runner.safe_hold_active

    # ACTIVE -> ABORTED_SAFETY on upright thermal critical violation
    runner.send_goal(ActionGoal(goal_id="wp-3", skill="locomotion", dx_local=1.0))
    overheated = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    overheated["max_thermal"] = 0.92
    _, tel_ab, fb_ab = runner.step_goal(overheated, refresh_lease=True)
    assert tel_ab.all_safe is False
    assert fb_ab.status == ActionGoalStatus.ABORTED_SAFETY
    assert fb_ab.hold_reason is not None and "thermal" in fb_ab.hold_reason

    # Upright guard (#192/#193 P1.2): transient fault mid-fall must preempt as PREEMPTED_BY_STANDUP,
    # NOT latch ABORTED_SAFETY before standup triggers
    safety_fall = V3SafetyConfig(auto_standup_trigger_ticks=2, standup_settle_ticks=3)
    runner_f = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path,
        locomotion_onnx=loco_onnx,
        safety=safety_fall,
    )
    runner_f.send_goal(ActionGoal(goal_id="wp-fall", skill="locomotion", dx_local=1.0))
    fallen_hot = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv)
    fallen_hot["max_thermal"] = 0.92
    _, _, fb_mid = runner_f.step_goal(fallen_hot, refresh_lease=True)
    assert fb_mid.status == ActionGoalStatus.ACTIVE  # upright guard suppresses ABORTED_SAFETY
    _, tel_pre, fb_pre = runner_f.step_goal(fallen_hot, refresh_lease=True)
    assert tel_pre.auto_standup_active is True
    assert fb_pre.status == ActionGoalStatus.PREEMPTED_BY_STANDUP


def test_system15_state_schema_exact_key_order_and_terrain_distillation(tmp_path: Path) -> None:
    expected_top_23 = [
        "schema_version",
        "tick_seq",
        "sim_time_s",
        "wall_ts_ms",
        "goal_id",
        "goal_status",
        "active_skill",
        "policy_mode",
        "derate_level",
        "up_z",
        "com_height_m",
        "vel_body_mps",
        "foot_contact",
        "terrain_summary",
        "all_safe",
        "hb_force_n",
        "max_thermal",
        "positive_power_w",
        "rom_ok",
        "self_pen_ok",
        "fall_streak_ticks",
        "lease_remaining_s",
        "hold_reason",
    ]
    expected_terrain_4 = [
        "ahead_max_step_m",
        "ahead_min_drop_m",
        "slope_deg",
        "extero_valid",
    ]
    assert list(SYSTEM15_TOP_LEVEL_KEYS) == expected_top_23
    assert list(SYSTEM15_TERRAIN_SUMMARY_KEYS) == expected_terrain_4

    # Terrain distillation unit checks
    flat_scan = np.full((V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY), -0.326, dtype=np.float32)
    s_flat = distill_terrain_summary(flat_scan.reshape(-1), 1.0)
    assert list(s_flat.keys()) == expected_terrain_4
    assert s_flat["ahead_max_step_m"] == pytest.approx(0.0, abs=1e-6)
    assert s_flat["ahead_min_drop_m"] == pytest.approx(0.0, abs=1e-6)
    assert s_flat["slope_deg"] == pytest.approx(0.0, abs=1e-4)
    assert s_flat["extero_valid"] is True

    # +0.18 m step ahead & -0.22 m drop ahead
    step_scan = flat_scan.copy()
    step_scan[8:11, 4:7] = -0.326 + 0.18
    step_scan[12:14, 4:7] = -0.326 - 0.22
    s_step = distill_terrain_summary(step_scan.reshape(-1), 1.0)
    assert s_step["ahead_max_step_m"] == pytest.approx(0.18, abs=1e-4)
    assert s_step["ahead_min_drop_m"] == pytest.approx(-0.22, abs=1e-4)

    # +15 deg upward ramp
    ramp_scan = np.zeros((V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY), dtype=np.float32)
    tan15 = math.tan(math.radians(15.0))
    for ix, x_loc in enumerate(V3_HEIGHT_SCAN_LOCAL_X):
        ramp_scan[ix, :] = -0.326 + x_loc * tan15
    s_ramp = distill_terrain_summary(ramp_scan.reshape(-1), 1.0)
    assert s_ramp["slope_deg"] == pytest.approx(15.0, abs=0.25)

    # Blind mode zeroes terrain summary and sets extero_valid=False
    s_blind = distill_terrain_summary(step_scan.reshape(-1), 0.0)
    assert s_blind == {
        "ahead_max_step_m": 0.0,
        "ahead_min_drop_m": 0.0,
        "slope_deg": 0.0,
        "extero_valid": False,
    }

    # Non-finite scan cell invalidates terrain summary cleanly (extero_valid=False)
    nan_scan = step_scan.copy()
    nan_scan[7, 5] = np.nan
    s_nan = distill_terrain_summary(nan_scan.reshape(-1), 1.0)
    assert s_nan == {
        "ahead_max_step_m": 0.0,
        "ahead_min_drop_m": 0.0,
        "slope_deg": 0.0,
        "extero_valid": False,
    }

    # Runner export_system15_state() + JSON serialization key order & body-frame velocity check
    model = load_model("light")
    spec = spec_for("light", model)
    clock_vals = iter([1_700_000_000_000, 1_700_000_000_020, 1_700_000_000_040])
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path,
        wall_clock_ms_fn=lambda: next(clock_vals),
    )

    sensors = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    # Yaw +90 deg about Z: world +Y velocity (+0.4 m/s) maps to body +X (+0.4 m/s)
    sensors["qpos"][3:7] = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)])
    sensors["qvel"][0:3] = np.array([0.0, 0.40, 0.0])
    sensors["qvel"][5] = 0.25
    sensors["foot_contact"] = np.array([1.0, 0.0], dtype=np.float32)
    sensors["height_scan"] = step_scan.reshape(-1)
    sensors["sim_time_s"] = 0.02

    runner.step_velocity(sensors, vx=0.3)
    state = runner.export_system15_state()
    raw_json = runner.export_system15_state_json()
    parsed = json.loads(raw_json)

    assert list(state.keys()) == expected_top_23
    assert list(parsed.keys()) == expected_top_23
    assert list(state["terrain_summary"].keys()) == expected_terrain_4
    assert list(parsed["terrain_summary"].keys()) == expected_terrain_4
    assert "targets_rad" not in parsed
    assert parsed["schema_version"] == SYSTEM15_SCHEMA_VERSION == "goose-v3-sys15-v1"
    assert parsed["tick_seq"] == 1
    assert parsed["sim_time_s"] == pytest.approx(0.02)
    assert parsed["wall_ts_ms"] == 1_700_000_000_020
    assert parsed["derate_level"] == "NORMAL"
    assert parsed["vel_body_mps"][0] == pytest.approx(0.40, abs=1e-4)
    assert parsed["vel_body_mps"][1] == pytest.approx(0.0, abs=1e-4)
    assert parsed["vel_body_mps"][2] == pytest.approx(0.25, abs=1e-4)
    assert parsed["foot_contact"] == [True, False]
    assert parsed["terrain_summary"]["ahead_max_step_m"] == pytest.approx(0.18, abs=1e-4)
    assert parsed["terrain_summary"]["extero_valid"] is True


def test_command_lease_watchdog_time_alignment_and_beak_delta_consistency(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    loco_onnx = _export_beak_gated_v3_actor(tmp_path / "locomotion_v3.onnx", spec.neutral.astype(np.float32))
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path,
        locomotion_onnx=loco_onnx,
        cmd_lease_timeout_s=DEFAULT_CMD_LEASE_TIMEOUT_S,
        blend_ticks=0,
    )
    assert runner.cmd_lease_timeout_s == pytest.approx(0.5)

    # 1) Periodic heartbeat keeps goal ACTIVE beyond 0.5 s
    runner.send_goal(ActionGoal(goal_id="lease-ok", skill="locomotion", dx_local=2.0), sim_time_s=0.0)
    prev_seq = 0
    prev_wall = 0
    for i in range(40):  # 0.80 s total
        s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
        s["sim_time_s"] = (i + 1) * V3_POLICY_DT
        if i % 10 == 0:
            runner.heartbeat(sim_time_s=s["sim_time_s"])
        _, tel, fb = runner.step_goal(s, refresh_lease=False)
        assert fb.status == ActionGoalStatus.ACTIVE
        assert tel.extra["tick_seq"] == prev_seq + 1
        assert tel.extra["wall_ts_ms"] >= prev_wall
        prev_seq = tel.extra["tick_seq"]
        prev_wall = tel.extra["wall_ts_ms"]

    # 2) Letting heartbeat lapse past 0.5 s transitions automatically into SAFE_HOLD
    runner.reset()
    runner.send_goal(ActionGoal(goal_id="lease-exp", skill="locomotion", dx_local=2.0), sim_time_s=0.0)
    expired_tick = None
    for i in range(30):
        s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
        s["sim_time_s"] = (i + 1) * V3_POLICY_DT
        _, tel, fb = runner.step_goal(s, refresh_lease=False)
        if fb.status == ActionGoalStatus.SAFE_HOLD:
            expired_tick = i + 1
            break
    assert expired_tick is not None and 25 <= expired_tick <= 27
    assert fb.hold_reason == "cmd_lease_expired"
    assert tel.policy_mode == "stand"
    assert tel.cmd_vx == 0.0 and tel.cmd_vy == 0.0 and tel.cmd_vyaw == 0.0
    st = runner.export_system15_state()
    assert st["goal_status"] == "SAFE_HOLD"
    assert st["hold_reason"] == "cmd_lease_expired"
    assert st["lease_remaining_s"] == pytest.approx(0.0)
    assert st["derate_level"] == "HOLD"

    # 3) Stale cmd_sim_time_s immediately trips cmd_lease_expired
    runner.clear_hold(sim_time_s=1.0)
    s_stale = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    s_stale["sim_time_s"] = 2.0
    _, tel_stale = runner.step_velocity(s_stale, vx=0.4, cmd_sim_time_s=1.0)
    assert runner.safe_hold_active is True
    assert runner.hold_reason == "cmd_lease_expired"
    assert tel_stale.cmd_vx == 0.0 and tel_stale.policy_mode == "stand"

    # 4) Quiet-beak release (#192/#193 P0 #2): beak_cmd -0.35 -> 0.0 zeroes cleanly without
    # tripping non-beak smoothness_ok or spurious ABORTED_SAFETY during an active goal
    runner.clear_hold(sim_time_s=2.0)
    runner.send_goal(ActionGoal(goal_id="beak-release", skill="locomotion", dx_local=1.0), sim_time_s=2.0)
    s_beak = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    for step_i in range(4):
        s_beak["sim_time_s"] = 2.02 + step_i * V3_POLICY_DT
        t_open, _ = runner.step_velocity(s_beak, upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, -0.35))
    assert t_open[V3_BEAK_AXIS] < -0.25
    s_beak["sim_time_s"] = 2.12
    t_zero, tel_zero = runner.step_velocity(s_beak, upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert t_zero[V3_BEAK_AXIS] == 0.0
    assert tel_zero.extra["beak_quiet"] is True
    assert tel_zero.extra["beak_quiet_release_snap_rad"] >= abs(float(t_open[V3_BEAK_AXIS])) - 1e-5
    assert tel_zero.max_target_delta_rad <= runner.effective_max_target_delta_rad + 1e-5
    assert tel_zero.smoothness_ok is True
    assert tel_zero.all_safe is True
    assert runner.get_feedback().status == ActionGoalStatus.ACTIVE


def test_pickup_goal_adapter_phases_tab_offsets_and_runner_integration(tmp_path: Path) -> None:
    # Verify exact constant parity with v3/pickup/task.py:47-65
    assert V3_PICKUP_NOMINAL_COM_H == pytest.approx(0.326)
    assert V3_PICKUP_SQUAT_COM_H == pytest.approx(0.148)
    assert TAB_LOCAL_OFFSETS == {
        "standard": (-0.031, 0.0, 0.003),
        "blue": (-0.028, 0.0, 0.001),
        "red": (-0.040, 0.0, 0.001),
    }

    # Verify rotated tab local offset calculation
    tab_90 = compute_cargo_tab_local((0.30, 0.10, 0.04, math.pi / 2.0), "red")
    assert tab_90[0] == pytest.approx(0.30, abs=1e-6)
    assert tab_90[1] == pytest.approx(0.10 - 0.040, abs=1e-6)
    assert tab_90[2] == pytest.approx(0.041, abs=1e-6)

    adapter = PickupGoalAdapter()

    # Phase 1: APPROACHING (far object -> locomotion + nominal height + strictly quiet beak)
    g_pick = PickupGoal(target_xyz_yaw=(0.55, 0.02, 0.04, 0.0), operation="pick", cargo_kind="standard", grasp_toggle=True)
    c_app = adapter.compute_command(g_pick, com_height_m=0.326, grasped=False)
    assert c_app.phase == PickupPhase.APPROACHING
    assert c_app.mode == "locomotion"
    assert c_app.vx > 0.0
    assert c_app.target_com_height == pytest.approx(V3_PICKUP_NOMINAL_COM_H)
    assert c_app.upper_6dof[5] == 0.0
    cmd14 = c_app.to_v3_command()
    assert cmd14.shape == (14,) and cmd14[V3_BEAK_CMD_IDX] == 0.0

    # Phase 2: SQUATTING (at standoff -> squat height 0.148 + active beak open/pinch)
    g_at_standoff = PickupGoal(
        target_xyz_yaw=(g_pick.standoff_r_m, 0.0, 0.04, 0.0),
        operation="pick",
        cargo_kind="blue",
        grasp_toggle=True,
    )
    c_sq = adapter.compute_command(g_at_standoff, com_height_m=0.31, body_vel_norm=0.02, grasped=False)
    assert c_sq.phase == PickupPhase.SQUATTING
    assert c_sq.mode == "stand"
    assert c_sq.target_com_height == pytest.approx(V3_PICKUP_SQUAT_COM_H)
    assert c_sq.upper_6dof[5] == pytest.approx(-0.62)

    # Phase 3: GRASPED (dual contact before full rise; grasp_toggle=False sets quiet beak 0.0)
    c_gr = adapter.compute_command(g_at_standoff, com_height_m=0.18, grasped=True, cargo_clearance_m=0.01)
    assert c_gr.phase == PickupPhase.GRASPED
    assert c_gr.target_com_height == pytest.approx(V3_PICKUP_NOMINAL_COM_H)
    assert c_gr.upper_6dof[5] == pytest.approx(-0.05)
    assert c_gr.done is False

    g_pick_rel = PickupGoal(
        target_xyz_yaw=(g_pick.standoff_r_m, 0.0, 0.04, 0.0),
        operation="pick",
        cargo_kind="blue",
        grasp_toggle=False,
    )
    c_gr_rel = adapter.compute_command(g_pick_rel, com_height_m=0.18, grasped=True, cargo_clearance_m=0.01)
    assert c_gr_rel.phase == PickupPhase.GRASPED
    assert c_gr_rel.upper_6dof[5] == 0.0

    # Phase 4: LIFTED (dual contact + clearance >= 0.03m + upright CoM)
    c_lf = adapter.compute_command(g_at_standoff, com_height_m=0.31, grasped=True, cargo_clearance_m=0.06)
    assert c_lf.phase == PickupPhase.LIFTED
    assert c_lf.done is True

    # Phase 5: DROPPED (lost grasp after ever_grasped while grasp_toggle=True)
    c_dr = adapter.compute_command(g_at_standoff, com_height_m=0.30, grasped=False, cargo_clearance_m=0.0)
    assert c_dr.phase == PickupPhase.DROPPED
    assert c_dr.upper_6dof[5] == 0.0

    # Phase 6: PLACED & stand_only
    adapter.reset()
    g_place = PickupGoal(target_xyz_yaw=(0.03, 0.0, 0.02, 0.0), operation="place", cargo_kind="red", grasp_toggle=False)
    c_pl = adapter.compute_command(g_place, com_height_m=0.28, grasped=False, cargo_clearance_m=0.01, cargo_ground_contact=True)
    assert c_pl.phase == PickupPhase.PLACED
    assert c_pl.upper_6dof[5] == 0.0
    assert c_pl.done is True

    g_stand = PickupGoal(target_xyz_yaw=(0.40, 0.0, 0.03, 0.0), operation="stand_only", cargo_kind="standard", grasp_toggle=False)
    c_st = adapter.compute_command(g_stand, com_height_m=0.326, grasped=False)
    assert c_st.mode == "stand"
    assert c_st.upper_6dof[5] == 0.0
    assert c_st.done is True

    # Integration through DualPolicyCerebellumRunner.step_pickup & send_goal(skill="pickup")
    model = load_model("light")
    spec = spec_for("light", model)
    pickup_onnx = _export_beak_gated_v3_actor(tmp_path / "pickup_v3.onnx", spec.neutral.astype(np.float32))
    runner = DualPolicyCerebellumRunner(spec=spec, artifacts_root=tmp_path, pickup_onnx=pickup_onnx)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)

    _, tel_pk, pcmd = runner.step_pickup(
        upright,
        target_xyz_yaw=(0.55, 0.0, 0.04, 0.0),
        operation="pick",
        cargo_kind="standard",
        grasp_toggle=True,
    )
    assert tel_pk.extra["active_policy"] == "pickup"
    assert tel_pk.extra["pickup_phase"] == "APPROACHING"
    assert tel_pk.beak_target_rad == 0.0
    assert pcmd.phase == PickupPhase.APPROACHING

    # Async ActionGoal pickup completes when lifted
    runner.send_goal(
        ActionGoal(
            goal_id="pk-goal-1",
            skill="pickup",
            pickup_goal=PickupGoal(target_xyz_yaw=(0.25, 0.0, 0.04, 0.0), operation="pick", cargo_kind="blue"),
        )
    )
    _, _, fb_done = runner.step_goal(
        upright,
        refresh_lease=True,
        pickup_state={"grasped": True, "cargo_clearance_m": 0.06, "cargo_ground_contact": False},
    )
    assert fb_done.status == ActionGoalStatus.SUCCEEDED
    assert fb_done.pickup_phase == PickupPhase.LIFTED


def test_real_standup_onnx_mujoco_cpu_outer_runtime_integration(tmp_path: Path) -> None:
    world = build_v3_world(mass="light", tile_id="stairs_varied", arena=False)
    su_path = _resolve_test_standup_onnx(tmp_path, world.spec)
    assert su_path.is_file(), f"Standup ONNX missing at {su_path}"

    runner = DualPolicyCerebellumRunner(
        spec=world.spec,
        artifacts_root=tmp_path / "empty_root",
        standup_onnx=su_path,
        cmd_lease_timeout_s=0.5,
    )
    assert runner.has_standup_policy

    # Active waypoint goal on real stairs_varied MuJoCo world with heartbeat
    fb_init = runner.send_goal(
        ActionGoal(goal_id="stairs-1", skill="locomotion", dx_local=0.80, dy_local=0.0, dyaw_local=0.0),
        sim_time_s=0.0,
    )
    assert fb_init.status == ActionGoalStatus.ACTIVE

    for tick in range(15):
        if tick % 5 == 0:
            runner.renew_cmd_lease(sim_time_s=float(world.steps) * float(world.drive.dt))
        targets, tel, _, fb = runner.step_world_goal(world, extero_valid=1.0, refresh_lease=False)
        assert targets.shape == (V3_N_JOINTS,)
        assert np.all(np.isfinite(targets))
        assert fb.status == ActionGoalStatus.ACTIVE

    state = runner.export_system15_state()
    assert list(state.keys()) == list(SYSTEM15_TOP_LEVEL_KEYS)
    assert list(state["terrain_summary"].keys()) == list(SYSTEM15_TERRAIN_SUMMARY_KEYS)
    assert state["schema_version"] == "goose-v3-sys15-v1"
    assert state["tick_seq"] == 15
    assert state["terrain_summary"]["extero_valid"] is True
    assert state["terrain_summary"]["ahead_max_step_m"] > 0.01

    # Trigger StandUp recovery: real standup_v3.onnx runs & preempts active goal
    runner.trigger_standup()
    targets_su, tel_su, _, fb_su = runner.step_world_goal(world, extero_valid=1.0)
    assert fb_su.status == ActionGoalStatus.PREEMPTED_BY_STANDUP
    assert tel_su.policy_mode == "standup"
    assert tel_su.extra["active_policy"] == "standup"
    assert np.all(np.isfinite(targets_su))
    assert np.all(targets_su >= world.spec.hard_ranges[:, 0] - 1e-6)
    assert np.all(targets_su <= world.spec.hard_ranges[:, 1] + 1e-6)
    assert tel_su.beak_target_rad == 0.0

    # Verify teleop CLI accepts --pickup-onnx and HUD renders pickup/derate cleanly
    args = build_arg_parser().parse_args(["--auto-exit-s", "4.0", "--pickup-onnx", "dummy.onnx"])
    assert args.pickup_onnx == Path("dummy.onnx")
    cam = V3FollowCamera(mode="chase_follow", floor_z=FLOOR_Z_BASE)
    tl, _ = build_v3_hud_overlay(tel_su, camera=cam, active_keys="(idle)", tile_id="stairs_varied")
    assert "pickup=" in tl[1]


def test_teleop_open_rough_flat_f4_switch_and_headless_arena(tmp_path: Path) -> None:
    from types import SimpleNamespace

    # Default arena (categories=None) keeps exact 12 canonical categories unchanged
    w12 = build_v3_world(mass="light", tile_id="flat_micro", arena=True)
    assert len(w12.layout.tiles) == 12
    assert "open_rough_flat" not in w12.layout.tile_by_id

    # 13-tile teleop arena includes open_rough_flat at isolated center (15.0, 44.0)
    w13 = build_v3_world(mass="light", tile_id="flat_micro", arena=True, categories=V3_TELEOP_TILES)
    assert len(w13.layout.tiles) == 13
    assert "open_rough_flat" in w13.layout.tile_by_id
    assert w13.layout.tile_by_id["open_rough_flat"].center_xy == OPEN_ROUGH_FLAT_ARENA_CENTER_XY

    # GLFW keymap binds KEY_F4 -> "F4" and CLI accepts --tile open_rough_flat
    fake_glfw = SimpleNamespace(
        **{f"KEY_{c}": 100 + i for i, c in enumerate("WSADQEBCFXHVTPIRKUO")},
        KEY_LEFT_SHIFT=200,
        KEY_RIGHT_SHIFT=201,
        KEY_LEFT_BRACKET=202,
        KEY_RIGHT_BRACKET=203,
        KEY_EQUAL=204,
        KEY_KP_ADD=205,
        KEY_MINUS=206,
        KEY_KP_SUBTRACT=207,
        KEY_F1=290,
        KEY_F2=291,
        KEY_F3=292,
        KEY_F4=293,
        KEY_F5=294,
        KEY_ESCAPE=256,
        KEY_UP=265,
        KEY_DOWN=264,
        KEY_LEFT=263,
        KEY_RIGHT=262,
        **{f"KEY_{d}": 48 + d for d in range(10)},
    )
    km = _build_glfw_keymap(fake_glfw)
    assert km[fake_glfw.KEY_F4] == "F4"

    args = build_arg_parser().parse_args(["--tile", "open_rough_flat", "--auto-exit-s", "3.0"])
    assert args.tile == "open_rough_flat"

    # Headless teleop switches flat_micro -> F4 (open_rough_flat) -> T (wraps to flat_micro) -> PREV_TERRAIN (back to open_rough_flat)
    su_path = _resolve_test_standup_onnx(tmp_path, w13.spec)
    runner = DualPolicyCerebellumRunner(
        spec=w13.spec,
        artifacts_root=tmp_path / "empty_root",
        standup_onnx=su_path,
    )
    script = (
        V3ScriptSegment("start_flat_micro", 0.10),
        V3ScriptSegment("jump_f4_open_rough", 0.20, edge_keys=("F4",), keys=("W",)),
        V3ScriptSegment("cycle_wrap_t", 0.10, edge_keys=("T",)),
        V3ScriptSegment("cycle_back_open_rough", 0.20, edge_keys=("PREV_TERRAIN",)),
    )
    res = run_v3_headless_script(runner, w13, script=script, auto_exit_s=0.60)
    assert res["pass"] is True
    assert res["tile_id"] == "open_rough_flat"
    assert w13.tile_id == "open_rough_flat"
    assert res["quiet_beak_violations"] == 0
    assert abs(float(w13.data.qpos[0]) - OPEN_ROUGH_FLAT_ARENA_CENTER_XY[0]) < 2.0
    assert abs(float(w13.data.qpos[1]) - OPEN_ROUGH_FLAT_ARENA_CENTER_XY[1]) < 2.0

    # HUD renders F4:OpenRough hint cleanly in both compact and full-help modes
    cam = V3FollowCamera(mode="chase_follow", floor_z=FLOOR_Z_BASE)
    _, tel = runner.step_velocity(collect_world_sensors(w13, extero_valid=1.0), vx=0.0)
    tl_c, bl_c = build_v3_hud_overlay(tel, camera=cam, active_keys="(idle)", tile_id="open_rough_flat", full_help=False)
    tl_f, bl_f = build_v3_hud_overlay(tel, camera=cam, active_keys="(idle)", tile_id="open_rough_flat", full_help=True)
    assert "open_rough_flat" in tl_c[1] and "F4:OpenRough" in bl_c[1]
    assert "F4:OpenRough" in bl_f[1] and "F2-F4" in bl_f[0]


def test_v3_dynamic_phase_hz_and_walk_run_handoff_state_machine(tmp_path: Path) -> None:
    # 1) Frozen contracts stay 100% unchanged
    assert CANONICAL_V3_SKILLS == ("standup", "locomotion", "pickup", "jump")
    assert len(SYSTEM15_TOP_LEVEL_KEYS) == 23
    assert len(SYSTEM15_TERRAIN_SUMMARY_KEYS) == 4
    assert DEFAULT_WALK_PHASE_HZ == pytest.approx(0.95)
    assert DEFAULT_RUN_PHASE_HZ == pytest.approx(1.85)

    model = load_model("light")
    spec = spec_for("light", model)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fallen = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv)

    # 2) CerebellumController dynamic phase_hz (set_phase_hz + per-step phase_hz_override)
    ctrl = CerebellumController(spec, phase_hz=0.95)
    ctrl.step_velocity(upright, vx=0.45)
    assert ctrl.phase == pytest.approx((math.tau * 0.95 * V3_POLICY_DT) % math.tau, abs=1e-6)
    p_after_walk = ctrl.phase
    ctrl.step_velocity(upright, vx=0.85, phase_hz_override=1.85)
    assert ctrl.phase == pytest.approx((p_after_walk + math.tau * 1.85 * V3_POLICY_DT) % math.tau, abs=1e-6)
    ctrl.set_phase_hz(1.85)
    assert ctrl.phase_hz == pytest.approx(1.85)
    with pytest.raises(ValueError, match="phase_hz"):
        ctrl.set_phase_hz(-0.5)

    # 3) Optional run skill auto-discovery + phase_hz parsing + reload_if_changed
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    walk_vec = neutral.copy()
    walk_vec[7] = float(np.clip(walk_vec[7] + 0.06, spec.command_ranges[7, 0], spec.command_ranges[7, 1]))
    run_vec = neutral.copy()
    run_vec[7] = float(np.clip(run_vec[7] - 0.06, spec.command_ranges[7, 0], spec.command_ranges[7, 1]))

    art_root = tmp_path / "art"
    su_onnx = _export_const_v3_actor(art_root / "standup" / "standup_v3.onnx", neutral)
    loco_onnx = _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", walk_vec, phase_hz=0.95)

    # Without run_v3.onnx: graceful fallback, CANONICAL_V3_SKILLS preserved
    reg_no_run = resolve_v3_policy_registry(artifacts_root=art_root)
    assert reg_no_run.list_skills() == CANONICAL_V3_SKILLS
    assert reg_no_run.run is None
    assert reg_no_run.locomotion is not None and reg_no_run.locomotion.phase_hz == pytest.approx(0.95)

    safety = V3SafetyConfig(auto_standup_trigger_ticks=2, standup_settle_ticks=3)
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=art_root,
        safety=safety,
        blend_ticks=4,
    )
    assert not runner.has_run_policy
    _, tel_fb = runner.step_velocity(upright, vx=0.85, sprint=True)
    assert tel_fb.extra["active_policy"] == "locomotion"
    assert tel_fb.extra["run_loaded"] is False
    assert tel_fb.extra["gait_state"] == "WALK"
    assert tel_fb.extra["active_phase_hz"] == pytest.approx(0.95)

    # Drop run_v3.onnx into canonical artifacts/run/run_v3.onnx and verify reload_if_changed() discovers it
    run_onnx = _export_const_v3_actor(art_root / "run" / "run_v3.onnx", run_vec, phase_hz=1.85)
    assert run_onnx.is_file() and su_onnx.is_file() and loco_onnx.is_file()
    swapped = runner.reload_if_changed()
    assert "run" in swapped
    assert runner.has_run_policy
    assert runner.walk_phase_hz == pytest.approx(0.95)
    assert runner.run_phase_hz == pytest.approx(1.85)
    assert runner.registry.run is not None and runner.registry.run.phase_hz == pytest.approx(1.85)

    # 4) STAND -> RUN direct launch (0.25s vx ramp 0.40 -> 0.85, 1.85Hz, vy=0, |vyaw|<=0.25, 4-tick slew<=0.15)
    runner.reset()
    prev_t = runner.controller.last_targets.copy()
    ramped_vxs: list[float] = []
    for _ in range(15):
        t_out, tel = runner.step_velocity(upright, vx=0.85, vy=0.18, vyaw=0.60, sprint=True)
        assert tel.extra["active_policy"] == "run"
        assert tel.extra["gait_state"] == "RUN"
        assert tel.extra["active_phase_hz"] == pytest.approx(1.85)
        assert tel.cmd_vy == pytest.approx(0.0)
        assert abs(tel.cmd_vyaw) <= 0.25 + 1e-6
        assert float(np.max(np.abs(t_out - prev_t))) <= 0.15 + 1e-6
        ramped_vxs.append(tel.cmd_vx)
        prev_t = t_out.copy()
    assert ramped_vxs[0] == pytest.approx(0.40, abs=1e-4)
    assert ramped_vxs[6] > 0.55 and ramped_vxs[6] < 0.85
    assert ramped_vxs[-1] == pytest.approx(0.85, abs=1e-4)

    # 5) RUN -> RUN_DECEL -> smooth WALK handoff when W held and bvx < 0.48 m/s
    still_sensors = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    still_sensors["qvel"][:] = 0.0
    brake_ticks = 0
    for _ in range(RUN_STOP_MIN_TICKS + 5):
        t_out, tel = runner.step_velocity(still_sensors, vx=0.45, sprint=False)
        assert float(np.max(np.abs(t_out - prev_t))) <= 0.15 + 1e-6
        prev_t = t_out.copy()
        if tel.extra["gait_state"] == "RUN_DECEL":
            assert tel.extra["active_policy"] == "run"
            assert tel.policy_mode == "stand"
            brake_ticks += 1
        else:
            assert tel.extra["gait_state"] == "WALK"
            assert tel.extra["active_policy"] == "locomotion"
            assert tel.extra["active_phase_hz"] == pytest.approx(0.95)
            break
    assert brake_ticks == RUN_TO_WALK_MIN_TICKS
    assert runner.gait_state == "WALK"

    # 6) WALK -> SPRINT_GATHER (22t early settle when up_z>=0.98 & |pitch_rate|<0.65) -> RUN (1.85Hz)
    gather_ticks = 0
    for _ in range(SPRINT_GATHER_MAX_TICKS + 2):
        t_out, tel = runner.step_velocity(still_sensors, vx=0.85, sprint=True)
        assert float(np.max(np.abs(t_out - prev_t))) <= 0.15 + 1e-6
        prev_t = t_out.copy()
        if tel.extra["gait_state"] == "SPRINT_GATHER":
            assert tel.extra["active_policy"] == "locomotion"
            assert tel.policy_mode == "stand"
            assert tel.extra["active_phase_hz"] == pytest.approx(0.95)
            gather_ticks += 1
        else:
            assert tel.extra["gait_state"] == "RUN"
            assert tel.extra["active_policy"] == "run"
            assert tel.extra["active_phase_hz"] == pytest.approx(1.85)
            assert tel.cmd_vx == pytest.approx(0.40, abs=1e-4)
            break
    assert gather_ticks == SPRINT_GATHER_MIN_TICKS - 1

    # Verify SPRINT_GATHER waits up to SPRINT_GATHER_MAX_TICKS (28) when pitch_rate is high
    runner.reset()
    runner.step_velocity(still_sensors, vx=0.45, sprint=False)
    assert runner.gait_state == "WALK"
    pitched = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    pitched["qvel"][4] = 1.2
    pitched_gather_ticks = 0
    for _ in range(SPRINT_GATHER_MAX_TICKS + 2):
        _, tel = runner.step_velocity(pitched, vx=0.85, sprint=True)
        if tel.extra["gait_state"] == "SPRINT_GATHER":
            pitched_gather_ticks += 1
        else:
            assert tel.extra["gait_state"] == "RUN"
            break
    assert pitched_gather_ticks == SPRINT_GATHER_MAX_TICKS - 1

    # 7) RUN -> RUN_DECEL hard cap (85t when unsettled, cyclic clock active while speed_xy > 0.15) -> STAND
    moving_fast = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    moving_fast["qvel"][0] = 0.60
    cap_brake_ticks = 0
    for _ in range(RUN_STOP_MAX_TICKS + 2):
        _, tel = runner.step_velocity(moving_fast, vx=0.0, sprint=False)
        if tel.extra["gait_state"] == "RUN_DECEL":
            assert tel.extra["run_decel_cyclic_clock"] is True
            cap_brake_ticks += 1
        else:
            assert tel.extra["gait_state"] == "STAND"
            assert tel.extra["active_policy"] == "locomotion"
            assert tel.extra["active_phase_hz"] == pytest.approx(0.95)
            break
    assert cap_brake_ticks == RUN_STOP_MAX_TICKS

    # 8) Strict preemption: standup ALWAYS preempts RUN and resets gait state cleanly
    runner.reset()
    _, tel_r = runner.step_velocity(still_sensors, vx=0.85, sprint=True)
    assert tel_r.extra["gait_state"] == "RUN" and tel_r.extra["active_policy"] == "run"
    for _ in range(2):
        _, tel_f = runner.step_velocity(fallen, vx=0.85, sprint=True)
    assert tel_f.auto_standup_active is True
    assert tel_f.policy_mode == "standup"
    assert tel_f.extra["active_policy"] == "standup"
    assert tel_f.extra["gait_state"] == "STANDUP"

    # Recover upright -> exits standup cleanly into STAND/WALK (not stuck in RUN/STOP_BRAKE)
    for _ in range(5):
        _, tel_rec = runner.step_velocity(still_sensors, vx=0.0, sprint=False)
    assert tel_rec.auto_standup_active is False
    assert tel_rec.extra["gait_state"] == "STAND"
    assert tel_rec.extra["active_policy"] == "locomotion"


def test_teleop_sprint_v2_parity_cli_and_hud_speed_freq(tmp_path: Path) -> None:
    assert SPRINT_TURN_CLAMP_RAD_S == pytest.approx(0.25)

    # Controller emits sprint=True on Shift+W, clamps turn to +-0.25, and False on W alone / Shift+S
    ctrl = V3TeleopInputController()
    ctrl.on_key_event("W", True)
    c_walk = ctrl.step(V3_POLICY_DT)
    assert c_walk.sprint is False

    ctrl.on_key_event("SHIFT", True)
    ctrl.on_key_event("A", True)
    tvx, tvy, twz, sp = ctrl.compute_target_velocities()
    assert sp is True and tvx == pytest.approx(0.85) and tvy == pytest.approx(0.0)
    assert twz == pytest.approx(0.25)
    c_sprint = ctrl.step(V3_POLICY_DT)
    assert c_sprint.sprint is True

    ctrl.on_key_event("W", False)
    ctrl.on_key_event("S", True)
    c_back = ctrl.step(V3_POLICY_DT)
    assert c_back.sprint is False

    # CLI accepts --run-onnx
    args = build_arg_parser().parse_args(["--run-onnx", "custom_run.onnx", "--auto-exit-s", "2.0"])
    assert args.run_onnx == Path("custom_run.onnx")

    # Headless script with staged walk + run exercises WALK -> SPRINT_GATHER -> RUN & HUD shows run=/spd=/Hz
    world = build_v3_world(mass="light", tile_id="flat_micro", arena=False)
    neutral = world.spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    art_root = tmp_path / "teleop_art"
    su_onnx = _export_const_v3_actor(art_root / "standup" / "standup_v3.onnx", neutral)
    loco_onnx = _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", neutral, phase_hz=0.95)
    run_onnx = _export_const_v3_actor(art_root / "run" / "run_v3.onnx", neutral, phase_hz=1.85)

    runner = DualPolicyCerebellumRunner(
        spec=world.spec,
        artifacts_root=art_root,
        standup_onnx=su_onnx,
        locomotion_onnx=loco_onnx,
        run_onnx=run_onnx,
    )
    cam = V3FollowCamera(mode="chase_follow", floor_z=FLOOR_Z_BASE)

    s_walk = collect_world_sensors(world, extero_valid=1.0)
    s_walk["qvel"][0] = 0.44
    _, tel_w = runner.step_velocity(s_walk, vx=0.45, sprint=False)
    tl_w, _ = build_v3_hud_overlay(tel_w, camera=cam, active_keys="W", tile_id="flat_micro")
    assert "run=ONNX" in tl_w[1]
    assert "WALK 0.95Hz" in tl_w[1]
    assert "spd=0.44m/s" in tl_w[1]

    runner.reset()
    s_run = collect_world_sensors(world, extero_valid=1.0)
    s_run["qvel"][0] = 0.82
    _, tel_r = runner.step_velocity(s_run, vx=0.85, sprint=True)
    tl_r, _ = build_v3_hud_overlay(tel_r, camera=cam, active_keys="SHIFT+W", tile_id="flat_micro")
    assert "run=ONNX" in tl_r[1]
    assert "RUN 1.85Hz" in tl_r[1]
    assert "spd=0.82m/s" in tl_r[1]

    sprint_script = (
        V3ScriptSegment("stand", 0.10),
        V3ScriptSegment("launch_run", 0.30, keys=("SHIFT", "W")),
        V3ScriptSegment("brake_walk", 0.20, keys=("W",)),
    )
    res = run_v3_headless_script(runner, world, script=sprint_script, auto_exit_s=0.60)
    assert res["pass"] is True
    assert res["quiet_beak_violations"] == 0
    assert "locomotion" in res["policies_used"]
    assert "run" in res["policies_used"]


def test_beak_ee_goal_loco_manip_feedback_and_additive_export(tmp_path: Path) -> None:
    # 1) Frozen goose-v3-sys15-v1 23+4 schema integrity stays 100% untouched
    expected_top_23 = [
        "schema_version",
        "tick_seq",
        "sim_time_s",
        "wall_ts_ms",
        "goal_id",
        "goal_status",
        "active_skill",
        "policy_mode",
        "derate_level",
        "up_z",
        "com_height_m",
        "vel_body_mps",
        "foot_contact",
        "terrain_summary",
        "all_safe",
        "hb_force_n",
        "max_thermal",
        "positive_power_w",
        "rom_ok",
        "self_pen_ok",
        "fall_streak_ticks",
        "lease_remaining_s",
        "hold_reason",
    ]
    expected_terrain_4 = [
        "ahead_max_step_m",
        "ahead_min_drop_m",
        "slope_deg",
        "extero_valid",
    ]
    assert list(SYSTEM15_TOP_LEVEL_KEYS) == expected_top_23
    assert list(SYSTEM15_TERRAIN_SUMMARY_KEYS) == expected_terrain_4
    assert BEAK_EE_FRAMES == ("world_stabilized", "torso")
    assert V3_OBS_TORSO_PITCH_IDX == 266
    assert LOCO_MANIP_TORSO_PITCH_MIN_RAD == pytest.approx(-0.10)
    assert LOCO_MANIP_TORSO_PITCH_MAX_RAD == pytest.approx(0.65)

    # 2) BeakEEGoal validation & serialization
    goal = BeakEEGoal(
        target_pos_xyz=(0.24, -0.02, 0.08),
        target_pitch_rad=0.45,
        target_yaw_rad=-0.12,
        beak_aperture_rad=-0.55,
        frame="WORLD_STABILIZED",
        grip_torque_limit_nm=BEAK_GRIP_TORQUE_DEFAULT_NM,
    )
    assert goal.frame == "world_stabilized"
    assert goal.target_pos_xyz == (0.24, -0.02, 0.08)
    assert goal.beak_aperture_rad == pytest.approx(-0.55)
    assert goal.grip_torque_limit_nm == pytest.approx(BEAK_GRIP_TORQUE_DEFAULT_NM)
    g_dict = goal.to_dict()
    assert g_dict["target_pos_xyz"] == [0.24, -0.02, 0.08]
    assert g_dict["frame"] == "world_stabilized"

    goal_torso = BeakEEGoal(target_pos_xyz=(0.20, 0.0, 0.05), frame="torso")
    assert goal_torso.frame == "torso"
    assert goal_torso.beak_aperture_rad == 0.0

    with pytest.raises(ValueError, match="3-tuple"):
        BeakEEGoal(target_pos_xyz=(0.2, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Non-finite"):
        BeakEEGoal(target_pos_xyz=(0.2, float("nan"), 0.1))
    with pytest.raises(ValueError, match="beak_aperture_rad"):
        BeakEEGoal(target_pos_xyz=(0.2, 0.0, 0.1), beak_aperture_rad=0.10)
    with pytest.raises(ValueError, match="beak_aperture_rad"):
        BeakEEGoal(target_pos_xyz=(0.2, 0.0, 0.1), beak_aperture_rad=-0.80)
    with pytest.raises(ValueError, match="frame"):
        BeakEEGoal(target_pos_xyz=(0.2, 0.0, 0.1), frame="world")
    with pytest.raises(ValueError, match="grip_torque_limit_nm"):
        BeakEEGoal(target_pos_xyz=(0.2, 0.0, 0.1), grip_torque_limit_nm=0.0)
    with pytest.raises(ValueError, match="grip_torque_limit_nm"):
        BeakEEGoal(target_pos_xyz=(0.2, 0.0, 0.1), grip_torque_limit_nm=BEAK_GRIP_TORQUE_MAX_NM + 1.0)

    # 3) LocoManipFeedback validation & export_loco_manip_state(...)
    expected_lm_fields = [
        "beak_ee_pos_local",
        "beak_ee_err_m",
        "reach_saturated",
        "stability_clamped",
        "com_support_margin_m",
        "beak_aperture_rad",
        "beak_pad_contact",
        "estimated_payload_kg",
    ]
    assert list(LOCO_MANIP_FEEDBACK_KEYS) == expected_lm_fields
    assert list(LOCO_MANIP_STATE_KEYS) == [
        "schema_version",
        "tick_seq",
        "sim_time_s",
        "wall_ts_ms",
        *expected_lm_fields,
    ]

    fb = LocoManipFeedback(
        beak_ee_pos_local=(0.235, -0.005, 0.078),
        beak_ee_err_m=0.0009,
        reach_saturated=False,
        stability_clamped=True,
        com_support_margin_m=0.018,
        beak_aperture_rad=-0.05,
        beak_pad_contact=True,
        estimated_payload_kg=0.42,
    )
    exported = export_loco_manip_state(
        fb,
        tick_seq=7,
        sim_time_s=0.14,
        wall_ts_ms=1_700_000_000_140,
    )
    assert list(exported.keys()) == list(LOCO_MANIP_STATE_KEYS)
    assert exported["schema_version"] == LOCO_MANIP_SCHEMA_VERSION == "goose-v3-loco-manip-v1"
    assert exported["tick_seq"] == 7
    assert exported["sim_time_s"] == pytest.approx(0.14)
    assert exported["wall_ts_ms"] == 1_700_000_000_140
    assert exported["beak_ee_pos_local"] == [0.235, -0.005, 0.078]
    assert exported["beak_ee_err_m"] == pytest.approx(0.0009)
    assert exported["reach_saturated"] is False
    assert exported["stability_clamped"] is True
    assert exported["com_support_margin_m"] == pytest.approx(0.018)
    assert exported["beak_aperture_rad"] == pytest.approx(-0.05)
    assert exported["beak_pad_contact"] is True
    assert exported["estimated_payload_kg"] == pytest.approx(0.42)
    raw_lm = serialize_loco_manip_state(exported)
    parsed_lm = json.loads(raw_lm)
    assert list(parsed_lm.keys()) == list(LOCO_MANIP_STATE_KEYS)

    # Kwarg-only call and negative com_support_margin_m (outside polygon) work cleanly
    exported_kw = export_loco_manip_state(
        beak_ee_pos_local=(0.30, 0.02, 0.04),
        beak_ee_err_m=0.015,
        reach_saturated=True,
        stability_clamped=True,
        com_support_margin_m=-0.004,
        beak_aperture_rad=-0.62,
        beak_pad_contact=False,
        estimated_payload_kg=0.0,
    )
    assert exported_kw["reach_saturated"] is True
    assert exported_kw["com_support_margin_m"] == pytest.approx(-0.004)

    with pytest.raises(ValueError, match="beak_ee_err_m"):
        LocoManipFeedback(beak_ee_err_m=-0.01)
    with pytest.raises(ValueError, match="estimated_payload_kg"):
        LocoManipFeedback(estimated_payload_kg=-0.1)
    with pytest.raises(TypeError, match="beak_pad_contact"):
        LocoManipFeedback(beak_pad_contact="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="beak_aperture_rad"):
        LocoManipFeedback(beak_aperture_rad=0.5)

    # 4) Runner exports additive loco_manip state time-aligned with untouched 23+4 sys15 state
    model = load_model("light")
    spec = spec_for("light", model)
    clocks = iter([1_700_000_001_000, 1_700_000_001_020])
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path,
        wall_clock_ms_fn=lambda: next(clocks),
    )
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    upright["sim_time_s"] = 0.02
    runner.step_velocity(upright, vx=0.0)
    runner.update_loco_manip_feedback(fb)

    sys15 = runner.export_system15_state()
    lm_state = runner.export_loco_manip_state()
    lm_parsed = json.loads(runner.export_loco_manip_state_json())
    assert list(sys15.keys()) == expected_top_23
    assert list(sys15["terrain_summary"].keys()) == expected_terrain_4
    assert "beak_ee_pos_local" not in sys15
    assert "estimated_payload_kg" not in sys15
    assert list(lm_state.keys()) == list(LOCO_MANIP_STATE_KEYS)
    assert list(lm_parsed.keys()) == list(LOCO_MANIP_STATE_KEYS)
    assert lm_state["tick_seq"] == sys15["tick_seq"] == 1
    assert lm_state["sim_time_s"] == pytest.approx(sys15["sim_time_s"])
    assert lm_state["wall_ts_ms"] == sys15["wall_ts_ms"] == 1_700_000_001_020
    assert lm_state["estimated_payload_kg"] == pytest.approx(0.42)


def test_skill_registry_optional_loco_manip_discovery_and_cmd10_torso_pitch(tmp_path: Path) -> None:
    assert CANONICAL_V3_SKILLS == ("standup", "locomotion", "pickup", "jump")
    assert OPTIONAL_SKILL_RELATIVE_PATHS["loco_manip"] == ("wbc", "loco_manip_wbc_v3.onnx")

    # resolve_cmd10_scalar defaults, clamping & conflict guards
    assert resolve_cmd10_scalar() == 0.0
    assert resolve_cmd10_scalar(reserved_jump=0.25) == pytest.approx(0.25)
    assert resolve_cmd10_scalar(target_torso_pitch_rad=0.45, clamp_torso_pitch=True) == pytest.approx(0.45)
    assert resolve_cmd10_scalar(target_torso_pitch_rad=1.20, clamp_torso_pitch=True) == pytest.approx(
        LOCO_MANIP_TORSO_PITCH_MAX_RAD
    )
    assert resolve_cmd10_scalar(target_torso_pitch_rad=-0.50, clamp_torso_pitch=True) == pytest.approx(
        LOCO_MANIP_TORSO_PITCH_MIN_RAD
    )
    with pytest.raises(ValueError, match="Conflicting"):
        resolve_cmd10_scalar(reserved_jump=0.10, target_torso_pitch_rad=0.40)
    with pytest.raises(ValueError, match="finite"):
        resolve_cmd10_scalar(target_torso_pitch_rad=float("nan"))

    model = load_model("light")
    spec = spec_for("light", model)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fallen = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0

    art_root = tmp_path / "wbc_art"
    su_onnx = _export_const_v3_actor(art_root / "standup" / "standup_v3.onnx", neutral)
    loco_onnx = _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", neutral, phase_hz=0.95)
    assert su_onnx.is_file() and loco_onnx.is_file()

    # Without wbc/loco_manip_wbc_v3.onnx: CANONICAL_V3_SKILLS preserved, graceful neutral_hold fallback
    reg_before = resolve_v3_policy_registry(artifacts_root=art_root)
    assert reg_before.list_skills() == CANONICAL_V3_SKILLS
    assert reg_before.loco_manip is None

    safety = V3SafetyConfig(auto_standup_trigger_ticks=2, standup_settle_ticks=3)
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=art_root,
        safety=safety,
        blend_ticks=0,
    )
    assert not runner.has_loco_manip_policy
    _, tel_miss = runner.step_velocity(upright, vx=0.0, skill="loco_manip")
    assert tel_miss.extra["active_policy"] == "neutral_hold"
    assert tel_miss.extra["loco_manip_loaded"] is False
    assert tel_miss.extra["target_torso_pitch_rad"] == 0.0

    # Drop certified wbc/loco_manip_wbc_v3.onnx -> auto-discovery & hot-reload work cleanly
    wbc_vec = neutral.copy()
    wbc_vec[8] = float(np.clip(neutral[8] + 0.05, spec.command_ranges[8, 0], spec.command_ranges[8, 1]))
    wbc_onnx = _export_beak_gated_v3_actor(art_root / "wbc" / "loco_manip_wbc_v3.onnx", wbc_vec)
    assert wbc_onnx.is_file()

    reg_after = resolve_v3_policy_registry(artifacts_root=art_root)
    assert reg_after.loco_manip is not None
    assert reg_after.loco_manip.onnx_path.resolve() == wbc_onnx.resolve()
    assert reg_after.loco_manip.status == "certified"
    assert reg_after.loco_manip.source == "artifacts/wbc/loco_manip_wbc_v3.onnx"

    swapped = runner.reload_if_changed()
    assert "loco_manip" in swapped
    assert runner.has_loco_manip_policy

    # Unregister optional loco_manip -> restores CANONICAL_V3_SKILLS; reload_if_changed rediscovers it
    runner.unregister_skill("loco_manip")
    assert not runner.has_loco_manip_policy
    assert runner.registered_skills == CANONICAL_V3_SKILLS
    swapped_again = runner.reload_if_changed()
    assert "loco_manip" in swapped_again
    assert runner.has_loco_manip_policy

    # Spy on routed obs_458 to verify obs[266] cmd[10] forwarding + standup zeroing
    seen_obs: list[np.ndarray] = []
    orig_route = runner._route_policy

    def _spy_route(obs_458: np.ndarray) -> np.ndarray:
        seen_obs.append(obs_458.copy())
        return orig_route(obs_458)

    runner.controller.policy_fn = _spy_route

    # Default locomotion caller keeps obs[266] == 0.0
    _, tel_walk = runner.step_velocity(upright, vx=0.30, skill="locomotion")
    assert tel_walk.extra["active_policy"] == "locomotion"
    assert get_obs_cmd10(seen_obs[-1]) == 0.0
    assert runner.last_cmd10 == 0.0
    assert runner.last_target_torso_pitch_rad == 0.0

    # Explicit target_torso_pitch_rad on loco_manip forwards into obs[266]
    _, tel_wbc = runner.step_velocity(
        upright,
        vx=0.20,
        target_com_height=0.18,
        upper_6dof=(0.05, 0.40, -0.10, -0.50, 0.0, -0.25),
        target_torso_pitch_rad=0.42,
        skill="loco_manip",
    )
    assert tel_wbc.extra["active_policy"] == "loco_manip"
    assert tel_wbc.extra["loco_manip_loaded"] is True
    assert get_obs_cmd10(seen_obs[-1]) == pytest.approx(0.42)
    assert runner.last_target_torso_pitch_rad == pytest.approx(0.42)
    assert tel_wbc.extra["target_torso_pitch_rad"] == pytest.approx(0.42)

    # Out-of-range torso pitch clamps to [-0.10, +0.65]
    _, tel_clamp = runner.step_velocity(upright, vx=0.0, target_torso_pitch_rad=1.20, skill="loco_manip")
    assert get_obs_cmd10(seen_obs[-1]) == pytest.approx(LOCO_MANIP_TORSO_PITCH_MAX_RAD)
    assert tel_clamp.extra["target_torso_pitch_rad"] == pytest.approx(LOCO_MANIP_TORSO_PITCH_MAX_RAD)

    # Waypoint + ActionGoal(beak_ee_goal=..., target_torso_pitch_rad=...) forward cmd[10] cleanly
    _, tel_wp = runner.step_rua_waypoint(
        upright,
        dx_local=0.30,
        dy_local=0.0,
        dyaw_local=0.0,
        target_torso_pitch_rad=0.33,
        skill="loco_manip",
    )
    assert tel_wp.extra["active_policy"] == "loco_manip"
    assert get_obs_cmd10(seen_obs[-1]) == pytest.approx(0.33)

    beak_goal = BeakEEGoal(target_pos_xyz=(0.24, 0.0, 0.06), target_pitch_rad=0.40, beak_aperture_rad=-0.45)
    fb_g = runner.send_goal(
        ActionGoal(
            goal_id="wbc-001",
            skill="loco_manip",
            dx_local=0.40,
            target_com_height=0.20,
            target_torso_pitch_rad=0.28,
            beak_ee_goal=beak_goal,
        )
    )
    assert fb_g.status == ActionGoalStatus.ACTIVE
    _, tel_g, fb_step = runner.step_goal(upright, refresh_lease=True)
    assert fb_step.status == ActionGoalStatus.ACTIVE
    assert tel_g.extra["active_policy"] == "loco_manip"
    assert get_obs_cmd10(seen_obs[-1]) == pytest.approx(0.28)

    # StandUp preemption overrides loco_manip goal and zeroes obs[266] for standup actor
    standup_seen_cmd10: list[float] = []
    su_policy = runner.policies["standup"]
    assert su_policy is not None
    orig_su_predict = su_policy.predict

    def _spy_su_predict(obs_in: np.ndarray) -> np.ndarray:
        standup_seen_cmd10.append(get_obs_cmd10(obs_in))
        return orig_su_predict(obs_in)

    su_policy.predict = _spy_su_predict  # type: ignore[method-assign]
    for _ in range(2):
        _, tel_fall, fb_fall = runner.step_goal(fallen, refresh_lease=True)
    assert tel_fall.auto_standup_active is True
    assert tel_fall.extra["active_policy"] == "standup"
    assert fb_fall.status == ActionGoalStatus.PREEMPTED_BY_STANDUP
    assert standup_seen_cmd10 and standup_seen_cmd10[-1] == 0.0
    assert runner.last_target_torso_pitch_rad == 0.0

    # SAFE_HOLD also zeroes target_torso_pitch_rad on obs[266]
    runner.reset()
    runner.cancel_and_hold("wbc_safety_check")
    _, tel_hold = runner.step_velocity(
        upright,
        vx=0.25,
        target_torso_pitch_rad=0.50,
        skill="loco_manip",
    )
    assert tel_hold.policy_mode == "stand"
    assert get_obs_cmd10(seen_obs[-1]) == 0.0
    assert runner.last_target_torso_pitch_rad == 0.0


# ---------------------------------------------------------------------------
# Wave 7 Tests: Terrain Arena Helpers, Dual Runner Safety/Handoff & Action Dock
# ---------------------------------------------------------------------------


def test_wave7_terrain_arena_stumble_sole_clearance_micro_lips_and_apron_spawn() -> None:
    # 1) foot_horiz_force: quiet flat stand vs stair riser horizontal stub
    w_flat = V3CPUTerrainWorld("light", "flat")
    for _ in range(5):
        out_flat = w_flat.step(w_flat.spec.neutral)
    assert out_flat["foot_horiz_force"].shape == (2,)
    assert np.all(out_flat["foot_horiz_force"] < 15.0)
    assert np.all(np.abs(out_flat["sole_clearance"]) < 0.005)

    w_stairs = V3CPUTerrainWorld("light", "stairs_varied")
    step0_x = min(
        float(w_stairs.model.geom_pos[g, 0] - w_stairs.model.geom_size[g, 0])
        for g in range(w_stairs.model.ngeom)
        if "step_0" in (w_stairs.model.geom(g).name or "")
    )
    q_stub = w_stairs.data.qpos.copy()
    q_stub[0] = step0_x - 0.13
    q_stub[2] += 0.02
    qv_stub = np.zeros_like(w_stairs.data.qvel)
    qv_stub[0] = 1.2
    w_stairs.reset(qpos=q_stub, qvel=qv_stub)
    max_horiz_stub = max(float(np.max(w_stairs.step(w_stairs.spec.neutral)["foot_horiz_force"])) for _ in range(8))
    assert max_horiz_stub > 25.0

    # 2) compute_sole_toe_heel_clearance: exact toe/heel extrema catch -15deg plantarflexion drop vs ankle center
    fpos = torch.tensor([[[0.0, 0.1, 0.111], [0.0, -0.1, 0.111]]], dtype=torch.float32)
    th = math.radians(15.0)
    rot_down = torch.tensor(
        [[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]],
        dtype=torch.float32,
    )
    frot = torch.stack((rot_down, torch.eye(3, dtype=torch.float32)), dim=0).unsqueeze(0)
    res_tilt = compute_sole_toe_heel_clearance(fpos, frot, fallback_floor_z=0.0)
    expected_toe_l = 0.111 - 0.124 * math.sin(th) - 0.071 * math.cos(th)
    assert float(res_tilt["toe_clear"][0, 0]) == pytest.approx(expected_toe_l, abs=1e-4)
    assert float(res_tilt["min_clear"][0, 0]) < float(res_tilt["min_clear"][0, 1]) - 0.025

    # Exact CPU floor ray vs height-scan bilinear sampling parity on flat world
    scan = w_flat.query_height_scan(extero_valid=1.0)
    clr_ray = w_flat.compute_sole_clearance()
    clr_scan = compute_sole_toe_heel_clearance(
        out_flat["foot_body_pos"],
        out_flat["foot_rot"],
        raw_height_scan=scan,
        root_pos=out_flat["qpos"][:3],
        root_quat=out_flat["qpos"][3:7],
    )
    assert float(torch.max(torch.abs(clr_ray["min_clear"] - clr_scan["min_clear"]))) < 0.003

    # 3) micro_lips standalone variant (15-40 mm) + opt-in include_micro_lips flag on flat_micro
    m_off, _ = build_v3_tile_model("light", "flat_micro", include_micro_lips=False)
    m_on, _ = build_v3_tile_model("light", "flat_micro", include_micro_lips=True)
    assert m_on.ngeom > m_off.ngeom
    m_ml, _ = build_v3_tile_model("light", "micro_lips")
    lip_mm = [
        ((float(m_ml.geom_pos[g, 2] + m_ml.geom_size[g, 2]) - FLOOR_Z_BASE) * 1000.0)
        for g in range(m_ml.ngeom)
        if "_lip_" in (m_ml.geom(g).name or "")
    ]
    assert len(lip_mm) == 6 and min(lip_mm) >= 14.9 and max(lip_mm) <= 40.1

    # 4) Obstacle apron spawn alignment (lx = -0.30 m, knee_bend = 0.15 rad) on both light & heavy
    assert OBSTACLE_APRON_SPAWN_LX_M == pytest.approx(-0.30)
    assert OBSTACLE_APRON_SPAWN_KNEE_BEND_RAD == pytest.approx(0.15)
    for mass in ("light", "heavy"):
        for tid in OBSTACLE_APRON_SPAWN_TILES + ("micro_lips",):
            wo = V3CPUTerrainWorld(mass, tid)
            lx = wo.tile.spawn_pos[0] - wo.tile.center_xy[0]
            assert lx == pytest.approx(OBSTACLE_APRON_SPAWN_LX_M, abs=1e-6)
            o1 = wo.step(wo.data.qpos[wo.drive.qadr].copy())
            assert o1["ncon"] >= 8
            assert float(o1["foot_load"].sum()) > 80.0
            assert o1["rom_excess_all18"] < 1e-3
            assert o1["self_penetration_min_m"] >= -1e-4


def test_wave7_dual_runner_run_clamp_cyclic_run_decel_stand_hold_and_crouch(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fallen = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0

    art_root = tmp_path / "w7_art"
    _export_const_v3_actor(art_root / "standup" / "standup_v3.onnx", neutral)
    _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", neutral, phase_hz=0.95)
    _export_const_v3_actor(art_root / "run" / "run_v3.onnx", neutral, phase_hz=1.85)

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=art_root,
        safety=V3SafetyConfig(auto_standup_trigger_ticks=2, standup_settle_ticks=3),
        blend_ticks=4,
    )

    run_seen_obs: list[np.ndarray] = []
    run_pol = runner.policies["run"]
    assert run_pol is not None
    orig_run_predict = run_pol.predict

    def _spy_run_predict(obs_in: np.ndarray) -> np.ndarray:
        run_seen_obs.append(obs_in.copy())
        return orig_run_predict(obs_in)

    run_pol.predict = _spy_run_predict  # type: ignore[method-assign]

    # 1) Hard clamp on run skill: target_com_height=0.326 & upper_6dof=(0,)*6 even if caller passes crouch+neck+beak
    _, tel_run = runner.step_velocity(
        upright,
        vx=0.85,
        sprint=True,
        crouch=True,
        target_com_height=0.18,
        upper_6dof=(0.25, -0.20, 0.10, -0.30, 0.15, -0.45),
        target_torso_pitch_rad=0.40,
    )
    assert tel_run.extra["active_policy"] == "run"
    assert tel_run.target_com_height == pytest.approx(RUN_NOMINAL_COM_HEIGHT_M)
    assert tel_run.beak_target_rad == 0.0
    obs_r = run_seen_obs[-1]
    cmd_s = V3_COMMAND_SLICE.start
    assert float(obs_r[cmd_s + 3]) == pytest.approx(RUN_NOMINAL_COM_HEIGHT_M)
    assert np.allclose(obs_r[cmd_s + 4 : cmd_s + 11], 0.0, atol=1e-6)

    # 2) Cyclic-clock RUN_DECEL while speed_xy > 0.15 m/s, switching to non-cyclic (0, 1) when <= 0.15 m/s
    fast_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fast_s["qvel"][0] = 0.72  # bvx=0.72 >= 0.48 -> stays in RUN_DECEL even when W is held
    clocks_fast: list[tuple[float, float]] = []
    phases_fast: list[float] = []
    for _ in range(6):
        _, tel_dec = runner.step_velocity(fast_s, vx=0.45, sprint=False)
        assert tel_dec.extra["gait_state"] == "RUN_DECEL"
        assert tel_dec.extra["active_policy"] == "run"
        assert tel_dec.policy_mode == "stand"
        assert tel_dec.extra["run_decel_cyclic_clock"] is True
        clk_obs = run_seen_obs[-1][252:254]
        clocks_fast.append((float(clk_obs[0]), float(clk_obs[1])))
        phases_fast.append(float(runner.controller.phase))
    # Phase advances strictly and clock varies across RUN_DECEL ticks while speed_xy > 0.15
    assert any(abs(c[0]) > 0.05 for c in clocks_fast)
    assert phases_fast[-1] != pytest.approx(phases_fast[0])
    # History ring buffer also preserves cyclic clock on frame[-1]
    assert runner.controller.history is not None
    assert np.allclose(runner.controller.history[-1, 60:62], clocks_fast[-1], atol=1e-6)

    # 3) Smooth RUN_DECEL -> WALK handoff once W remains held and bvx drops below 0.48 m/s
    slow_walk_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    slow_walk_s["qvel"][0] = RUN_TO_WALK_HANDOFF_BVX_MPS - 0.05  # 0.43 m/s < 0.48 m/s
    _, tel_handoff = runner.step_velocity(slow_walk_s, vx=0.45, sprint=False)
    assert tel_handoff.extra["gait_state"] == "WALK"
    assert tel_handoff.extra["active_policy"] == "locomotion"
    assert tel_handoff.extra["active_phase_hz"] == pytest.approx(0.95)

    # Verify RUN_DECEL switches to non-cyclic (0, 1) when speed_xy <= 0.15 m/s (braking to STAND)
    runner.reset()
    runner.step_velocity(fast_s, vx=0.85, sprint=True)
    slow_stop_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    slow_stop_s["qvel"][0] = RUN_DECEL_CYCLIC_SPEED_MPS - 0.05  # 0.10 <= 0.15
    _, tel_nc = runner.step_velocity(slow_stop_s, vx=0.0, sprint=False)
    assert tel_nc.extra["gait_state"] == "RUN_DECEL"
    assert tel_nc.extra["run_decel_cyclic_clock"] is False
    assert np.allclose(run_seen_obs[-1][252:254], (0.0, 1.0), atol=1e-6)

    # 4) Explicit STAND_HOLD (7) distinct from emergency STANDUP (F), preempted by fall/standup
    runner.reset()
    runner.trigger_stand_hold()
    _, tel_sh = runner.step_velocity(upright, vx=0.0, sprint=False)
    assert runner.stand_hold_active is True
    assert tel_sh.extra["stand_hold_active"] is True
    assert tel_sh.extra["gait_state"] == "STAND_HOLD"
    assert tel_sh.policy_mode == "stand"
    assert tel_sh.extra["active_policy"] == "locomotion"  # NEVER standup!
    assert tel_sh.auto_standup_active is False

    # Movement naturally clears STAND_HOLD -> WALK
    _, tel_mv = runner.step_velocity(upright, vx=0.40, sprint=False)
    assert runner.stand_hold_active is False
    assert tel_mv.extra["gait_state"] == "WALK"

    # Fall/StandUp strictly preempts STAND_HOLD
    runner.trigger_stand_hold()
    for _ in range(2):
        _, tel_pf = runner.step_velocity(fallen, vx=0.0, sprint=False)
    assert tel_pf.auto_standup_active is True
    assert tel_pf.extra["active_policy"] == "standup"
    assert runner.stand_hold_active is False

    # 5) Clean C crouch routing: locomotion when loco_manip absent, loco_manip when loaded
    runner.reset()
    assert runner.preferred_crouch_skill() == "locomotion"
    _, tel_c_loco = runner.step_velocity(upright, vx=0.0, crouch=True, target_com_height=0.22)
    assert tel_c_loco.extra["active_policy"] == "locomotion"
    assert tel_c_loco.target_com_height == pytest.approx(0.22)

    wbc_onnx = _export_beak_gated_v3_actor(art_root / "wbc" / "loco_manip_wbc_v3.onnx", neutral)
    runner.hot_swap("loco_manip", wbc_onnx)
    assert runner.preferred_crouch_skill() == "loco_manip"
    _, tel_c_wbc = runner.step_velocity(upright, vx=0.0, crouch=True, target_com_height=0.22)
    assert tel_c_wbc.extra["active_policy"] == "loco_manip"
    assert tel_c_wbc.target_com_height == pytest.approx(0.22)


def test_wave7_teleop_action_dock_hotkeys_click_consumption_and_standup_eval_seed() -> None:
    import mujoco
    from types import SimpleNamespace

    # 1) Dock layout, ASCII labels, non-overlap & viewport bounds at 1280x720 and 960x540
    dock = V3ActionDock()
    for w, h in ((1280, 720), (960, 540)):
        panel, btns = dock.layout(w, h, tile_id="rough_cobbles")
        pl, pb, pw, ph = panel
        assert 0 <= pl and 0 <= pb and pl + pw <= w and pb + ph <= h
        assert len(btns) == 3 + len(ACTION_DOCK_BUTTON_SPECS) == 11
        for b in btns:
            assert b.label.isascii(), f"Non-ASCII dock label: {b.label!r}"
            assert pl <= b.left and b.left + b.width <= pl + pw
            assert pb <= b.bottom and b.bottom + b.height <= pb + ph
        # Pairwise non-overlap check
        for i, a in enumerate(btns):
            for b in btns[i + 1 :]:
                ox = min(a.left + a.width, b.left + b.width) - max(a.left, b.left)
                oy = min(a.bottom + a.height, b.bottom + b.height) - max(a.bottom, b.bottom)
                assert ox <= 0 or oy <= 0, f"Overlapping dock buttons: {a.action_id} vs {b.action_id}"

    # Verify all 8 required MicroDuck-aligned buttons & labels exist verbatim
    panel, btns = dock.layout(1280, 720, tile_id="flat_micro")
    by_id = {b.action_id: b for b in btns}
    expected_labels = {
        "crouch": "[C] Squat/Rise",
        "stand_hold": "[7] Stand Hold",
        "pickup": "[G] PickUp/Place",
        "beak": "[J] Beak Open/Close",
        "standup": "[F] Emergency StandUp",
        "fall_push": "[X] Push Fall",
        "blind": "[B] Blind/Perc",
        "reset": "[R] Reset",
        "terrain_prev": "[<]",
        "terrain_next": "[>]",
    }
    for aid, lbl in expected_labels.items():
        assert by_id[aid].label == lbl

    # 2) HiDPI window->framebuffer conversion & click-consumption parity with hotkeys
    fx, fy = dock.window_to_fb_bottom_left(640.0, 180.0, win_w=1280, win_h=720, fb_w=2560, fb_h=1440)
    assert fx == pytest.approx(1280.0) and fy == pytest.approx(1080.0)

    ctrl = V3TeleopInputController()
    # Clicking outside dock does NOT get captured
    assert dock.contains_point(100.0, 100.0) is False
    assert dock.handle_mouse_click(100.0, 100.0, ctrl) is None

    def _click(aid: str):
        b = by_id[aid]
        cx = b.left + b.width * 0.5
        cy = b.bottom + b.height * 0.5
        assert dock.contains_point(cx, cy) is True
        hit = dock.handle_mouse_click(cx, cy, ctrl)
        assert hit is not None and hit.action_id == aid
        return hit

    _click("crouch")
    assert ctrl.crouch_active is True and ctrl.target_com_height == pytest.approx(CROUCH_PRESET_HEIGHT_M)
    _click("beak")
    assert ctrl.beak_open is True
    assert ctrl.step(V3_POLICY_DT).upper_6dof[5] == pytest.approx(BEAK_OPEN_RAD)
    _click("stand_hold")
    ui_sh = ctrl.consume_ui_actions()
    assert ui_sh["terrain_index"] is None  # '7' NEVER clobbers terrain!
    s_sh = ctrl.step(V3_POLICY_DT)
    assert s_sh.request_stand_hold is True and ctrl.stand_hold_active is True and ctrl.crouch_active is False
    assert ctrl.beak_open is False and s_sh.upper_6dof[5] == 0.0
    _click("pickup")
    assert ctrl.pickup_active is True and ctrl.step(V3_POLICY_DT).request_pickup_toggle is True
    _click("standup")
    assert ctrl.step(V3_POLICY_DT).request_standup is True
    _click("fall_push")
    assert ctrl.step(V3_POLICY_DT).request_fall_push is True
    _click("blind")
    assert ctrl.extero_valid == 0.0
    _click("terrain_next")
    assert ctrl.consume_ui_actions()["terrain_delta"] == 1
    _click("terrain_prev")
    assert ctrl.consume_ui_actions()["terrain_delta"] == -1
    _click("reset")
    assert ctrl.consume_ui_actions()["reset"] is True

    # GLFW keymap binds G & J cleanly alongside existing keys
    fake_glfw = SimpleNamespace(
        **{f"KEY_{c}": 100 + i for i, c in enumerate("WSADQEBCFGJHVTPIRKUOX")},
        KEY_LEFT_SHIFT=200,
        KEY_RIGHT_SHIFT=201,
        KEY_LEFT_BRACKET=202,
        KEY_RIGHT_BRACKET=203,
        KEY_EQUAL=204,
        KEY_KP_ADD=205,
        KEY_MINUS=206,
        KEY_KP_SUBTRACT=207,
        KEY_F1=290,
        KEY_F2=291,
        KEY_F3=292,
        KEY_F4=293,
        KEY_F5=294,
        KEY_ESCAPE=256,
        KEY_UP=265,
        KEY_DOWN=264,
        KEY_LEFT=263,
        KEY_RIGHT=262,
        **{f"KEY_{d}": 48 + d for d in range(10)},
    )
    km = _build_glfw_keymap(fake_glfw)
    assert km[fake_glfw.KEY_G] == "G" and km[fake_glfw.KEY_J] == "J" and km[fake_glfw.KEY_7] == "7"

    # CLI accepts --loco-manip-onnx cleanly
    cli_args = build_arg_parser().parse_args(["--loco-manip-onnx", "wbc.onnx"])
    assert cli_args.loco_manip_onnx == Path("wbc.onnx")

    # 3) standup/eval.py forwards seed=... into render_v3_dual_view(...)
    eval_src = (Path(__file__).resolve().parent / "standup" / "eval.py").read_text(encoding="utf-8")
    tree = ast.parse(eval_src)
    found_seed_kw = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "render_v3_dual_view":
            kw_names = {kw.arg for kw in node.keywords}
            assert "seed" in kw_names, "standup/eval.py must pass seed=... into render_v3_dual_view"
            found_seed_kw = True
    assert found_seed_kw is True

    # 4) Offscreen MuJoCo render smoke of V3ActionDock when GLContext is available
    try:
        gl = mujoco.GLContext(640, 480)
    except Exception:
        gl = None
    if gl is not None:
        m = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><light pos='0 0 3'/><geom type='plane' size='2 2 0.1'/></worldbody></mujoco>"
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        gl.make_current()
        ctx = None
        try:
            scn = mujoco.MjvScene(m, maxgeom=100)
            opt = mujoco.MjvOption()
            cam = mujoco.MjvCamera()
            ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
            vp = mujoco.MjrRect(0, 0, 640, 480)
            mujoco.mjv_updateScene(m, d, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
            mujoco.mjr_render(vp, scn, ctx)
            dock.render(ctx, vp, tile_id="rough_cobbles", states={"crouch": True, "stand_hold": False})
            assert mujoco.mjr_getError() == 0
            rgb = np.empty((480, 640, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(rgb, None, vp, ctx)
            pl2, pb2, pw2, ph2 = dock.panel_rect
            patch = rgb[pb2 : pb2 + ph2, pl2 : pl2 + pw2]
            assert int((patch.max(axis=2) > 180).sum()) > 100
        finally:
            if ctx is not None:
                ctx.free()
            gl.free()


def test_omni_reverse_and_strafe_routes_to_loco_manip_while_forward_stays_locomotion(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fallen = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0

    art_root = tmp_path / "omni_art"
    _export_const_v3_actor(art_root / "standup" / "standup_v3.onnx", neutral)
    _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", neutral, phase_hz=0.95)
    _export_const_v3_actor(art_root / "run" / "run_v3.onnx", neutral, phase_hz=1.85)

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=art_root,
        safety=V3SafetyConfig(auto_standup_trigger_ticks=2, standup_settle_ticks=3),
        blend_ticks=4,
    )

    # 1) When loco_manip is absent, S reverse & Q/E strafe route to 'locomotion'
    assert not runner.has_loco_manip_policy
    _, tel_s_no_wbc = runner.step_velocity(upright, vx=-0.25, vy=0.0)
    assert tel_s_no_wbc.extra["active_policy"] == "locomotion"
    _, tel_q_no_wbc = runner.step_velocity(upright, vx=0.0, vy=0.20)
    assert tel_q_no_wbc.extra["active_policy"] == "locomotion"
    _, tel_e_no_wbc = runner.step_velocity(upright, vx=0.0, vy=-0.20)
    assert tel_e_no_wbc.extra["active_policy"] == "locomotion"

    # 2) Hot-swap loco_manip and check automatic N-skill omni routing
    wbc_onnx = _export_beak_gated_v3_actor(art_root / "wbc" / "loco_manip_wbc_v3.onnx", neutral)
    runner.hot_swap("loco_manip", wbc_onnx)
    assert runner.has_loco_manip_policy

    _, tel_s = runner.step_velocity(upright, vx=-0.25, vy=0.0)
    assert tel_s.extra["active_policy"] == "loco_manip"
    _, tel_q = runner.step_velocity(upright, vx=0.0, vy=0.20)
    assert tel_q.extra["active_policy"] == "loco_manip"
    _, tel_e = runner.step_velocity(upright, vx=0.0, vy=-0.20)
    assert tel_e.extra["active_policy"] == "loco_manip"

    # Forward W, forward+strafe diagonal W+Q, and forward+turn W+A stay on 'locomotion'
    _, tel_w = runner.step_velocity(upright, vx=0.45, vy=0.0)
    assert tel_w.extra["active_policy"] == "locomotion"
    _, tel_wq = runner.step_velocity(upright, vx=0.45, vy=0.20)
    assert tel_wq.extra["active_policy"] == "locomotion"
    _, tel_wa = runner.step_velocity(upright, vx=0.45, vy=0.0, vyaw=0.50)
    assert tel_wa.extra["active_policy"] == "locomotion"

    # Explicit skill='locomotion' overrides reverse/strafe routing
    _, tel_explicit = runner.step_velocity(upright, vx=-0.25, vy=0.0, skill="locomotion")
    assert tel_explicit.extra["active_policy"] == "locomotion"

    # Sprint (Shift+W) from WALK enters SPRINT_GATHER then transitions to 'run'; from STAND enters 'run' directly
    _, tel_gather = runner.step_velocity(upright, vx=0.85, sprint=True)
    assert tel_gather.extra["gait_state"] == "SPRINT_GATHER"
    for _ in range(28):
        _, tel_run = runner.step_velocity(upright, vx=0.85, sprint=True)
        if tel_run.extra["active_policy"] == "run":
            break
    assert tel_run.extra["active_policy"] == "run"

    # Fall preemption routes to 'standup' even while commanding reverse
    runner.step_velocity(upright, vx=-0.25, vy=0.0)
    for _ in range(2):
        _, tel_fall = runner.step_velocity(fallen, vx=-0.25, vy=0.0)
    assert tel_fall.auto_standup_active is True
    assert tel_fall.extra["active_policy"] == "standup"

    # 3) Momentum bridge: leaving loco_manip with backward velocity latches on loco_manip until settled
    runner.reset()
    rev_sensors = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    rev_sensors["qvel"][0] = -0.35
    _, tel_rev = runner.step_velocity(rev_sensors, vx=-0.25, vy=0.0)
    assert tel_rev.extra["active_policy"] == "loco_manip"

    # Switch to W while still moving backward -> bridge holds on loco_manip
    _, tel_hold_bridge = runner.step_velocity(rev_sensors, vx=0.45, vy=0.0)
    assert tel_hold_bridge.extra["active_policy"] == "loco_manip"

    # Once forward velocity settles >= 0.0 for OMNI_TO_LOCO_MIN_TICKS & SETTLE_TICKS, exits cleanly to locomotion
    fwd_sensors = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fwd_sensors["qvel"][0] = 0.12
    exited = False
    for _ in range(40):
        _, tel_br = runner.step_velocity(fwd_sensors, vx=0.45, vy=0.0)
        if tel_br.extra["active_policy"] == "locomotion":
            exited = True
            break
    assert exited is True

    # 4) Crouch-rise bridge: exiting crouch at com_height_m=0.24 holds loco_manip in stand until >= 0.295 m
    runner.reset()
    crouch_low = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    crouch_low["com_height_m"] = 0.24
    _, tel_c_enter = runner.step_velocity(crouch_low, vx=0.0, crouch=True, target_com_height=0.22)
    assert tel_c_enter.extra["active_policy"] == "loco_manip"
    _, tel_c_hold = runner.step_velocity(crouch_low, vx=0.45, vy=0.0, crouch=False)
    assert tel_c_hold.extra["active_policy"] == "loco_manip"
    assert tel_c_hold.policy_mode == "stand"
    exited_rise = False
    for _ in range(40):
        _, tel_rise = runner.step_velocity(upright, vx=0.45, vy=0.0, crouch=False)
        if tel_rise.extra["active_policy"] == "locomotion":
            exited_rise = True
            break
    assert exited_rise is True


def test_standup_exit_gate_blocks_premature_unlatch(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    su_onnx = _export_const_v3_actor(tmp_path / "standup_v3.onnx", neutral)
    loco_onnx = _export_const_v3_actor(tmp_path / "locomotion_v3.onnx", neutral)

    # Default runner sets standup_recovery_up_z=0.92 and require_foot_contact_for_standup_exit=True
    default_runner = DualPolicyCerebellumRunner(spec=spec, artifacts_root=tmp_path)
    assert default_runner.safety.standup_recovery_up_z == pytest.approx(DEFAULT_STANDUP_RECOVERY_UP_Z)
    assert default_runner.safety.standup_recovery_up_z == pytest.approx(0.92)
    assert default_runner.require_foot_contact_for_standup_exit is True
    assert STANDUP_EXIT_MIN_COM_HEIGHT_M == pytest.approx(0.24)
    assert STANDUP_EXIT_MAX_SPEED_XY_MPS == pytest.approx(0.35)

    safety = V3SafetyConfig(
        auto_standup_trigger_ticks=2,
        standup_recovery_up_z=0.92,
        standup_settle_ticks=4,
    )
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_onnx,
        locomotion_onnx=loco_onnx,
        safety=safety,
        blend_ticks=0,
    )

    # 1) Low CoM height (0.19 < 0.24) blocks premature unlatch even when up_z >= 0.94, feet loaded, speed 0
    runner.trigger_standup()
    low_com = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    low_com["com_height_m"] = 0.19
    for _ in range(10):
        _, tel = runner.step_velocity(low_com, vx=0.0)
        assert tel.auto_standup_active is True
        assert tel.policy_mode == "standup"
        assert tel.extra["unstick_reflex_active"] is False

    # 2) Zero foot contact / zero sole forces blocks premature unlatch even when up_z >= 0.94 & com_h = 0.326
    no_fc = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    no_fc["foot_contact"] = np.zeros(2, dtype=np.float32)
    for _ in range(10):
        _, tel = runner.step_velocity(no_fc, vx=0.0)
        assert tel.auto_standup_active is True
        assert tel.policy_mode == "standup"

    zero_sole_force = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    zero_sole_force["left_sole_force_n"] = 0.0
    zero_sole_force["right_sole_force_n"] = 0.0
    for _ in range(10):
        _, tel = runner.step_velocity(zero_sole_force, vx=0.0)
        assert tel.auto_standup_active is True
        assert tel.policy_mode == "standup"

    # 3) High horizontal speed (0.80 > 0.35 m/s) blocks premature unlatch even when up_z >= 0.94, com_h = 0.326, feet loaded
    fast_xy = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fast_xy["qvel"][0] = 0.80
    for _ in range(10):
        _, tel = runner.step_velocity(fast_xy, vx=0.0)
        assert tel.auto_standup_active is True
        assert tel.policy_mode == "standup"

    # 4) Once all 4 gates hold (up_z >= 0.92, com_h >= 0.24, foot force > 5 N, speed_xy <= 0.35),
    #    StandUp settles cleanly after standup_settle_ticks (4)
    good = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    good["com_height_m"] = 0.28
    good["qvel"][0] = 0.15
    good["qvel"][1] = 0.10
    good["left_sole_force_n"] = 35.0
    good["right_sole_force_n"] = 0.0
    for tick in range(1, 5):
        _, tel = runner.step_velocity(good, vx=0.0)
        if tick < 4:
            assert tel.auto_standup_active is True
        else:
            assert tel.auto_standup_active is False
            assert tel.extra["active_policy"] == "locomotion"

    # 5) Optional require_foot_contact_for_standup_exit=False permits synthetic zero-force settle
    runner_no_fc = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_onnx,
        locomotion_onnx=loco_onnx,
        safety=V3SafetyConfig(standup_recovery_up_z=0.92, standup_settle_ticks=2),
        require_foot_contact_for_standup_exit=False,
        blend_ticks=0,
    )
    runner_no_fc.trigger_standup()
    for _ in range(2):
        _, tel = runner_no_fc.step_velocity(no_fc, vx=0.0)
    assert tel.auto_standup_active is False


def test_stuck_recovery_reflex_supervisor_parity_and_history_reset(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    su_onnx = _export_const_v3_actor(tmp_path / "standup_v3.onnx", neutral)
    loco_onnx = _export_const_v3_actor(tmp_path / "locomotion_v3.onnx", neutral)

    safety = V3SafetyConfig(standup_recovery_up_z=0.92, standup_settle_ticks=3)
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_onnx,
        locomotion_onnx=loco_onnx,
        safety=safety,
        blend_ticks=0,
    )

    su_calls: list[np.ndarray] = []
    su_policy = runner.policies["standup"]
    assert su_policy is not None
    orig_predict = su_policy.predict

    def _spy_su_predict(obs_in: np.ndarray) -> np.ndarray:
        su_calls.append(obs_in.copy())
        return orig_predict(obs_in)

    su_policy.predict = _spy_su_predict  # type: ignore[method-assign]

    # Supine/inverted flat stuck pose: up_z = -0.90, com_height_m = 0.18, folded legs
    stuck = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv, com_height_m=0.18)
    # qx = sqrt((1 - (-0.90)) / 2) = sqrt(0.95), qw = sqrt(0.05) => up_z = 1 - 2*0.95 = -0.90
    stuck["qpos"][3:7] = np.array([math.sqrt(0.05), math.sqrt(0.95), 0.0, 0.0], dtype=np.float64)
    stuck["qpos"][spec.qpos_adr[8]] = -2.20
    stuck["qpos"][spec.qpos_adr[9]] = 1.60
    stuck["qpos"][spec.qpos_adr[14]] = 2.20
    stuck["qpos"][spec.qpos_adr[15]] = -1.60

    cmd_lo = np.asarray(spec.command_ranges[:, 0], dtype=np.float32)
    cmd_hi = np.asarray(spec.command_ranges[:, 1], dtype=np.float32)
    hard_lo = np.asarray(spec.hard_ranges[:, 0], dtype=np.float32)
    hard_hi = np.asarray(spec.hard_ranges[:, 1], dtype=np.float32)

    runner.trigger_standup()

    # Ticks 1..129: standup_v3 runs normally, reflex inactive
    for tick in range(1, STUCK_TRIGGER_ATTEMPT_TICKS):
        _, tel = runner.step_velocity(stuck, vx=0.0)
        assert tel.auto_standup_active is True
        assert tel.extra["unstick_reflex_active"] is False
        assert tel.extra["standup_retry_count"] == 0
    assert len(su_calls) == 129
    assert runner.unstick_roll_sign == pytest.approx(1.0)

    # Ticks 130..161 (32 ticks): Stuck-Recovery Reflex #1 (+1.0 roll_sign)
    prev_t = runner.controller.last_targets.copy()
    retry1_targets: list[np.ndarray] = []
    for r_idx in range(UNSTICK_REFLEX_TICKS):
        t, tel = runner.step_velocity(stuck, vx=0.0)
        assert tel.auto_standup_active is True
        assert tel.extra["unstick_reflex_active"] is True
        assert tel.extra["active_policy"] == "standup"
        assert t[V3_BEAK_AXIS] == 0.0
        assert np.all(np.isfinite(t))
        assert np.all(t >= cmd_lo - 1e-6) and np.all(t <= cmd_hi + 1e-6)
        assert np.all(t >= hard_lo - 1e-6) and np.all(t <= hard_hi + 1e-6)
        assert float(np.max(np.abs(t - prev_t))) <= safety.max_target_delta_rad + 1e-5
        if r_idx + 1 < UNSTICK_REFLEX_TICKS:
            assert tel.extra["standup_retry_count"] == 0
        else:
            assert tel.extra["standup_retry_count"] == 1
        prev_t = t.copy()
        retry1_targets.append(t.copy())

    # StandUp ONNX actor was NOT called during the 32 reflex ticks
    assert len(su_calls) == 129
    assert runner.standup_retry_count == 1
    assert runner.standup_attempt_ticks == 0
    assert runner.unstick_ticks_remaining == 0
    assert runner.unstick_roll_sign == pytest.approx(-1.0)
    # 4x64 proprio history ring buffer is cleared immediately upon reflex exit
    assert runner.controller.history is None

    # Next tick (162): resumes standup_v3 with fresh 4x64 tiled history (zero stale pre-unstick frames)
    post_reflex = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stuck.items()}
    post_reflex["qpos"][spec.qpos_adr[0]] = 0.27
    _, tel_res = runner.step_velocity(post_reflex, vx=0.0)
    assert tel_res.auto_standup_active is True
    assert tel_res.extra["unstick_reflex_active"] is False
    assert tel_res.extra["standup_retry_count"] == 1
    assert tel_res.extra["active_policy"] == "standup"
    assert len(su_calls) == 130
    obs_res = su_calls[-1]
    for slot in range(1, 4):
        s0 = slot * 64
        np.testing.assert_allclose(obs_res[0:64], obs_res[s0 : s0 + 64], atol=1e-6)
    assert float(obs_res[6]) == pytest.approx(0.27, abs=1e-5)

    # Stay stuck for 128 more ticks -> triggers retry #2 (-1.0 roll_sign) and runs 32 ticks
    for _ in range(STUCK_TRIGGER_ATTEMPT_TICKS - 2):
        _, tel = runner.step_velocity(stuck, vx=0.0)
        assert tel.extra["unstick_reflex_active"] is False
    retry2_targets: list[np.ndarray] = []
    for _ in range(UNSTICK_REFLEX_TICKS):
        t, tel = runner.step_velocity(stuck, vx=0.0)
        assert tel.extra["unstick_reflex_active"] is True
        retry2_targets.append(t.copy())
    assert runner.standup_retry_count == 2
    assert runner.unstick_roll_sign == pytest.approx(1.0)

    # Verify roll_sign alternation produced mirrored hip_roll & Phase 2 leg kick + safe neck retraction
    r1_end = retry1_targets[-1]
    r2_end = retry2_targets[-1]
    assert r1_end[7] > 0.20 and r2_end[7] < -0.05
    assert r1_end[13] > 0.05 and r2_end[13] < -0.20
    assert r1_end[9] > 1.0 and r2_end[9] < 0.35 and r1_end[15] > -0.35 and r2_end[15] < -1.0
    assert r1_end[1] < -0.25 and r1_end[3] < -0.25
    assert r2_end[1] < -0.25 and r2_end[3] < -0.25

    # Verify reset() clears standup_retry_count and unstick state cleanly
    runner.reset()
    assert runner.standup_retry_count == 0
    assert runner.unstick_reflex_active is False
    assert runner.unstick_ticks_remaining == 0
    assert runner.unstick_roll_sign == pytest.approx(1.0)

    # Verify clean upright settle also resets standup_retry_count back to 0
    runner.trigger_standup()
    for _ in range(STUCK_TRIGGER_ATTEMPT_TICKS + UNSTICK_REFLEX_TICKS - 1):
        runner.step_velocity(stuck, vx=0.0)
    assert runner.standup_retry_count == 1
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    for _ in range(3):
        _, tel_settle = runner.step_velocity(upright, vx=0.0)
    assert tel_settle.auto_standup_active is False
    assert tel_settle.extra["standup_retry_count"] == 0
    assert runner.standup_retry_count == 0


def test_anti_thrash_hard_timeout_triggers_unstick_at_tick_180_even_when_rocking(tmp_path: Path) -> None:
    assert STUCK_HARD_TIMEOUT_TICKS == 180
    assert STUCK_HARD_MAX_UP_Z == pytest.approx(0.55)

    model = load_model("light")
    spec = spec_for("light", model)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    su_onnx = _export_const_v3_actor(tmp_path / "standup_v3.onnx", neutral)

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_onnx,
        safety=V3SafetyConfig(standup_recovery_up_z=0.92, standup_settle_ticks=3),
        blend_ticks=0,
    )

    def _make_rocking_sensors(up_z: float, com_h: float, foot_contact: tuple[float, float] = (0.0, 0.0)) -> dict[str, np.ndarray | float]:
        s = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv, com_height_m=com_h)
        # up_z = 1 - 2*qx^2 => qx = sqrt((1 - up_z) / 2), qw = sqrt((1 + up_z) / 2)
        qx = math.sqrt(max(0.0, (1.0 - up_z) * 0.5))
        qw = math.sqrt(max(0.0, (1.0 + up_z) * 0.5))
        s["qpos"][3:7] = np.array([qw, qx, 0.0, 0.0], dtype=np.float64)
        s["foot_contact"] = np.asarray(foot_contact, dtype=np.float32)
        return s

    runner.trigger_standup()

    # Oscillate up_z in [-0.4, +0.4] (span 0.80 >= 0.10) & com_h by +-0.04 m (span 0.08 >= 0.035):
    # fast stagnation MUST NOT fire on ticks 1..179; hard timeout MUST trigger at tick 180.
    for tick in range(1, STUCK_HARD_TIMEOUT_TICKS):
        phase = tick * 0.5
        s = _make_rocking_sensors(0.40 * math.sin(phase), 0.16 + 0.04 * math.cos(phase))
        _, tel = runner.step_velocity(s, vx=0.0)
        assert tel.auto_standup_active is True
        assert tel.extra["unstick_reflex_active"] is False, f"unexpected trigger at tick={tick}"
        assert tel.extra["standup_retry_count"] == 0

    for r_idx in range(UNSTICK_REFLEX_TICKS):
        tick = STUCK_HARD_TIMEOUT_TICKS + r_idx
        phase = tick * 0.5
        s = _make_rocking_sensors(0.40 * math.sin(phase), 0.16 + 0.04 * math.cos(phase))
        targets, tel = runner.step_velocity(s, vx=0.0)
        assert tel.extra["unstick_reflex_active"] is True, f"r_idx={r_idx}"
        assert np.all(np.isfinite(targets))
        assert targets[V3_BEAK_AXIS] == 0.0
    assert runner.standup_retry_count == 1
    assert runner.unstick_roll_sign == pytest.approx(-1.0)

    # Guard check: slow climb reaching up_z = 0.65 (>= 0.55) within last 1.0 s
    # must NOT falsely trigger hard timeout at or past tick 180.
    runner.reset()
    runner.trigger_standup()
    for tick in range(1, STUCK_HARD_TIMEOUT_TICKS + 21):
        up_z = 0.65 if (tick % 20 == 0) else 0.48
        com_h = 0.22 if (tick % 2 == 0) else 0.16
        s = _make_rocking_sensors(up_z, com_h, foot_contact=(1.0, 1.0))
        _, tel = runner.step_velocity(s, vx=0.0)
        assert tel.extra["unstick_reflex_active"] is False, f"false trigger at tick={tick}"


def test_standup_pre_handoff_upper_unfold_parity(tmp_path: Path) -> None:
    from .runtime.dual_runner import (
        STANDUP_EXIT_MAX_UPPER_RAD,
        STANDUP_UNFOLD_RATE_RAD,
        STANDUP_UNFOLD_START_TICKS,
    )

    model = load_model("light")
    spec = spec_for("light", model)
    folded = spec.neutral.astype(np.float32).copy()
    folded[1] = 0.90
    folded[3] = -1.44
    folded[V3_BEAK_AXIS] = 0.0
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[:6] = 0.0

    su_folded = _export_const_v3_actor(tmp_path / "su_folded.onnx", folded)
    su_neutral = _export_const_v3_actor(tmp_path / "su_neutral.onnx", neutral)
    loco_neutral = _export_const_v3_actor(tmp_path / "loco_neutral.onnx", neutral)

    safety = V3SafetyConfig(standup_recovery_up_z=0.92, standup_settle_ticks=25)
    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_folded,
        locomotion_onnx=loco_neutral,
        safety=safety,
        blend_ticks=0,
    )
    s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    s["qpos"][7 + 1] = 0.90
    s["qpos"][7 + 3] = -1.44

    # 1) Folded neck ramps smoothly at 0.06 rad/tick after 12 ticks, exits immediately once neutral,
    #    and uniformly re-inits 4x64 proprio history on handoff tick.
    runner.trigger_standup()
    saw_unfold = False
    prev_head_cmd = -1.44
    handed_off = False
    for tick in range(1, 61):
        tgt, tel = runner.step_velocity(s, vx=0.0)
        if tick < STANDUP_UNFOLD_START_TICKS:
            assert tel.auto_standup_active is True
            assert runner._standup_unfold_active is False
            prev_head_cmd = float(tgt[3])
        elif tel.auto_standup_active:
            saw_unfold = True
            assert runner._standup_unfold_active is True
            assert abs((float(tgt[3]) - prev_head_cmd) - STANDUP_UNFOLD_RATE_RAD) <= 1e-4 or abs(float(tgt[3])) <= 1e-4
            assert tgt[V3_BEAK_AXIS] == 0.0
            prev_head_cmd = float(tgt[3])
            s["qpos"][7 + 1] = float(tgt[1])
            s["qpos"][7 + 3] = float(tgt[3])
            assert runner._standup_attempt_ticks == STANDUP_UNFOLD_START_TICKS - 1
        else:
            assert runner.active_policy_slot == "locomotion"
            hist = runner.controller.history
            assert hist is not None
            for h in range(1, hist.shape[0]):
                assert np.allclose(hist[h], hist[0], atol=1e-6)
            handed_off = True
            break
    assert saw_unfold and handed_off
    assert abs(float(s["qpos"][7 + 1])) <= STANDUP_EXIT_MAX_UPPER_RAD
    assert abs(float(s["qpos"][7 + 3])) <= STANDUP_EXIT_MAX_UPPER_RAD

    # 2) Tilt dip (up_z=0.80) mid-unfold aborts unfold and stays in standup.
    runner.reset()
    s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    s["qpos"][7 + 1] = 0.90
    s["qpos"][7 + 3] = -1.44
    runner.trigger_standup()
    for _ in range(STANDUP_UNFOLD_START_TICKS + 2):
        runner.step_velocity(s, vx=0.0)
    assert runner._standup_unfold_active is True
    up_z = 0.80
    qx = math.sqrt((1.0 - up_z) * 0.5)
    qw = math.sqrt((1.0 + up_z) * 0.5)
    s["qpos"][3:7] = np.array([qw, qx, 0.0, 0.0], dtype=np.float64)
    _, tel_dip = runner.step_velocity(s, vx=0.0)
    assert tel_dip.auto_standup_active is True
    assert runner._standup_unfold_active is False
    assert runner._standup_settled_ticks == 0

    # 3) Neutral neck bypasses unfold with zero delay.
    runner_n = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_neutral,
        locomotion_onnx=loco_neutral,
        safety=safety,
        blend_ticks=0,
    )
    s_n = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    runner_n.trigger_standup()
    for tick in range(1, safety.standup_settle_ticks + 1):
        _, tel_n = runner_n.step_velocity(s_n, vx=0.0)
        assert runner_n._standup_unfold_active is False
        if tick < safety.standup_settle_ticks:
            assert tel_n.auto_standup_active is True
        else:
            assert tel_n.auto_standup_active is False
            assert runner_n.active_policy_slot == "locomotion"

    # 4) Explicit skill="standup" skips unfold even with folded neck.
    runner.reset()
    s_f = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    s_f["qpos"][7 + 1] = 0.90
    s_f["qpos"][7 + 3] = -1.44
    runner.trigger_standup()
    for tick in range(1, safety.standup_settle_ticks + 1):
        tgt_f, tel_f = runner.step_velocity(s_f, vx=0.0, skill="standup")
        assert runner._standup_unfold_active is False
        if tick == safety.standup_settle_ticks:
            assert tel_f.auto_standup_active is False
            assert abs(float(tgt_f[3]) - (-1.44)) <= 1e-4


def test_standup_steep_slope_static_hold_and_motion_release(tmp_path: Path) -> None:
    from .runtime.dual_runner import (
        STANDUP_STEEP_SLOPE_HOLD_DEG,
        STANDUP_STEEP_SLOPE_MAX_PLANE_RMS_M,
        _local_support_plane_slope,
    )

    model = load_model("light")
    spec = spec_for("light", model)
    folded = spec.neutral.astype(np.float32).copy()
    folded[1] = 0.90
    folded[3] = -1.44
    folded[V3_BEAK_AXIS] = 0.0
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[:6] = 0.0

    su_folded = _export_const_v3_actor(tmp_path / "su_folded.onnx", folded)
    loco_neutral = _export_const_v3_actor(tmp_path / "loco_neutral.onnx", neutral)
    safety = V3SafetyConfig(standup_recovery_up_z=0.92, standup_settle_ticks=25)

    def _slope_scan(uphill: bool) -> np.ndarray:
        scan = np.zeros((V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY), dtype=np.float32)
        t = math.tan(math.radians(15.0))
        for ix in range(V3_HEIGHT_SCAN_NX):
            for iy in range(V3_HEIGHT_SCAN_NY):
                coord = (ix - 4) * 0.10 if uphill else (iy - 5) * 0.10
                scan[ix, iy] = coord * t
        return scan.reshape(-1)

    for uphill in (True, False):
        runner = DualPolicyCerebellumRunner(
            spec=spec,
            artifacts_root=tmp_path / "empty",
            standup_onnx=su_folded,
            locomotion_onnx=loco_neutral,
            safety=safety,
            blend_ticks=0,
        )
        s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
        qx = math.sqrt((1.0 - 0.966) * 0.5)
        qw = math.sqrt((1.0 + 0.966) * 0.5)
        s["qpos"][3:7] = np.array([qw, qx, 0.0, 0.0], dtype=np.float64)
        s["qpos"][7 + 1] = 0.90
        s["qpos"][7 + 3] = -1.44
        s["height_scan"] = _slope_scan(uphill)
        s["extero_valid"] = 1.0

        seen_modes: list[list[float]] = []
        orig_predict = runner.policies["standup"].predict

        def _capture_predict(obs_arr: np.ndarray, _orig=orig_predict, _modes=seen_modes) -> np.ndarray:
            cmd_s = V3_COMMAND_SLICE.start
            _modes.append(obs_arr[cmd_s + 11 : cmd_s + 14].tolist())
            return _orig(obs_arr)

        runner.policies["standup"].predict = _capture_predict  # type: ignore[method-assign]
        runner.trigger_standup()
        for tick in range(1, 201):
            _, tel = runner.step_velocity(s, vx=0.0)
            assert tel.auto_standup_active is True
            assert runner._standup_unfold_active is False
            assert tel.extra["unstick_reflex_active"] is False
            if tick >= 12:
                assert runner._standup_in_calm_hold is True
                assert seen_modes[-1] == [0.0, 0.0, 1.0]
        assert runner._standup_attempt_ticks == 0

        saw_unfold = False
        handed_off = False
        for _ in range(60):
            tgt, tel = runner.step_velocity(s, vx=0.42)
            if tel.auto_standup_active:
                saw_unfold = saw_unfold or runner._standup_unfold_active
                s["qpos"][7 + 1] = float(tgt[1])
                s["qpos"][7 + 3] = float(tgt[3])
            else:
                assert runner.active_policy_slot == "locomotion"
                handed_off = True
                break
        assert saw_unfold and handed_off

    # Discrete 10 cm vertical step cliff across ix=4 must NOT hold in standup (RMS ~0.0245 > 0.020).
    step_scan = np.zeros((V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY), dtype=np.float32)
    step_scan[4:, :] = 0.10
    step_deg, step_rms = _local_support_plane_slope(step_scan.reshape(-1), 1.0)
    assert step_deg >= STANDUP_STEEP_SLOPE_HOLD_DEG
    assert step_rms > STANDUP_STEEP_SLOPE_MAX_PLANE_RMS_M

    runner_s = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_folded,
        locomotion_onnx=loco_neutral,
        safety=safety,
        blend_ticks=0,
    )
    s_step = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    s_step["qpos"][7 + 1] = 0.90
    s_step["qpos"][7 + 3] = -1.44
    s_step["height_scan"] = step_scan.reshape(-1)
    s_step["extero_valid"] = 1.0
    runner_s.trigger_standup()
    step_handed_off = False
    for _ in range(60):
        tgt, tel = runner_s.step_velocity(s_step, vx=0.0)
        if tel.auto_standup_active:
            s_step["qpos"][7 + 1] = float(tgt[1])
            s_step["qpos"][7 + 3] = float(tgt[3])
        else:
            step_handed_off = True
            break
    assert step_handed_off is True

    # Reactive anti-loop latch: idle re-fall within 150 ticks of standup exit holds calmly in
    # StandUp with standup mode ([0,0,1]) until a motion command releases it.
    runner_rl = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_folded,
        locomotion_onnx=loco_neutral,
        safety=safety,
        auto_standup_enabled=True,
        blend_ticks=0,
    )
    rl_modes: list[list[float]] = []
    orig_rl_predict = runner_rl.policies["standup"].predict

    def _capture_rl(obs_arr: np.ndarray) -> np.ndarray:
        cmd_s = V3_COMMAND_SLICE.start
        rl_modes.append(obs_arr[cmd_s + 11 : cmd_s + 14].tolist())
        return orig_rl_predict(obs_arr)

    runner_rl.policies["standup"].predict = _capture_rl  # type: ignore[method-assign]
    s_rl = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    s_rl["qpos"][7 + 1] = 0.90
    s_rl["qpos"][7 + 3] = -1.44
    s_rl["height_scan"] = np.zeros(V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY, dtype=np.float32)
    s_rl["extero_valid"] = 1.0
    runner_rl.trigger_standup()
    first_exit = False
    for _ in range(60):
        tgt, tel = runner_rl.step_velocity(s_rl, vx=0.0)
        if tel.auto_standup_active:
            s_rl["qpos"][7 + 1] = float(tgt[1])
            s_rl["qpos"][7 + 3] = float(tgt[3])
        else:
            first_exit = True
            break
    assert first_exit is True
    # Trigger idle re-fall within 150 ticks.
    qx_f = math.sqrt((1.0 - 0.20) * 0.5)
    qw_f = math.sqrt((1.0 + 0.20) * 0.5)
    s_rl["qpos"][3:7] = np.array([qw_f, qx_f, 0.0, 0.0], dtype=np.float64)
    for _ in range(safety.auto_standup_trigger_ticks):
        runner_rl.step_velocity(s_rl, vx=0.0)
    assert runner_rl._standup_active is True
    assert runner_rl._standup_hold_until_motion is True
    s_rl["qpos"][3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    s_rl["qpos"][7 + 1] = 0.90
    s_rl["qpos"][7 + 3] = -1.44
    for tick in range(1, 61):
        _, tel = runner_rl.step_velocity(s_rl, vx=0.0)
        assert tel.auto_standup_active is True
        assert runner_rl._standup_unfold_active is False
        if tick >= 12:
            assert runner_rl._standup_in_calm_hold is True
            assert rl_modes[-1] == [0.0, 0.0, 1.0]
    released = False
    for _ in range(60):
        tgt, tel = runner_rl.step_velocity(s_rl, vx=0.42)
        if tel.auto_standup_active:
            s_rl["qpos"][7 + 1] = float(tgt[1])
            s_rl["qpos"][7 + 3] = float(tgt[3])
        else:
            assert runner_rl._standup_hold_until_motion is False
            assert runner_rl.active_policy_slot == "locomotion"
            released = True
            break
    assert released is True


def test_wedged_mid_tilt_stagnation_triggers_unstick_and_calm_hold_stays_immune(tmp_path: Path) -> None:
    assert STUCK_WEDGED_ATTEMPT_TICKS == 150
    assert STUCK_WEDGED_MAX_UP_Z_SPAN == pytest.approx(0.06)
    assert STUCK_WEDGED_MAX_COM_H_SPAN_M == pytest.approx(0.025)

    model = load_model("light")
    spec = spec_for("light", model)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    su_onnx = _export_const_v3_actor(tmp_path / "standup_v3.onnx", neutral)

    runner = DualPolicyCerebellumRunner(
        spec=spec,
        artifacts_root=tmp_path / "empty",
        standup_onnx=su_onnx,
        safety=V3SafetyConfig(standup_recovery_up_z=0.92, standup_settle_ticks=3),
        blend_ticks=0,
    )

    # Part 1: wedged pose in [0.70, 0.92) dead zone (up_z=0.756, com_h=0.26, one foot loaded).
    wedged_up_z = 0.756
    s_wedged = _make_fallen_sensors(spec, nq=model.nq, nv=model.nv, com_height_m=0.26)
    qx_w = math.sqrt((1.0 - wedged_up_z) * 0.5)
    qw_w = math.sqrt((1.0 + wedged_up_z) * 0.5)
    s_wedged["qpos"][3:7] = np.array([qw_w, qx_w, 0.0, 0.0], dtype=np.float64)
    s_wedged["foot_contact"] = np.array([1.0, 0.0], dtype=np.float32)

    runner.trigger_standup()
    for tick in range(1, STUCK_WEDGED_ATTEMPT_TICKS):
        _, tel = runner.step_velocity(s_wedged, vx=0.45)
        assert tel.auto_standup_active is True, f"tick={tick}"
        assert tel.extra["unstick_reflex_active"] is False, f"tick={tick}"
        assert tel.extra["standup_retry_count"] == 0, f"tick={tick}"

    for r_idx in range(UNSTICK_REFLEX_TICKS):
        targets, tel = runner.step_velocity(s_wedged, vx=0.45)
        assert tel.extra["unstick_reflex_active"] is True, f"r_idx={r_idx}"
        assert np.all(np.isfinite(targets))
        assert targets[V3_BEAK_AXIS] == 0.0

    assert runner.standup_retry_count == 1
    assert runner.unstick_roll_sign == pytest.approx(-1.0)

    # Part 2: smooth 15-deg slope calm hold stays 100% immune across 220 ticks.
    runner.reset()
    runner.trigger_standup()
    slope_tan = math.tan(math.radians(15.0))
    slope_scan = np.zeros(V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY, dtype=np.float32)
    for ix in range(V3_HEIGHT_SCAN_NX):
        x = (ix - 4) * 0.10
        slope_scan[ix * V3_HEIGHT_SCAN_NY : (ix + 1) * V3_HEIGHT_SCAN_NY] = slope_tan * x

    s_slope = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    qx_s = math.sqrt((1.0 - 0.94) * 0.5)
    qw_s = math.sqrt((1.0 + 0.94) * 0.5)
    s_slope["qpos"][3:7] = np.array([qw_s, qx_s, 0.0, 0.0], dtype=np.float64)
    s_slope["com_height_m"] = 0.30
    s_slope["foot_contact"] = np.array([1.0, 1.0], dtype=np.float32)
    s_slope["height_scan"] = slope_scan
    s_slope["extero_valid"] = 1.0

    for tick in range(1, 221):
        _, tel = runner.step_velocity(s_slope, vx=0.0)
        assert tel.auto_standup_active is True, f"tick={tick}"
        assert tel.extra["unstick_reflex_active"] is False, f"calm hold triggered unstick at tick={tick}"
        assert tel.extra["standup_retry_count"] == 0, f"tick={tick}"


def test_sprint_terrain_and_stability_fallback_with_hysteresis(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    art_root = tmp_path / "art_sprint_fb"
    _export_const_v3_actor(art_root / "standup" / "standup_v3.onnx", neutral)
    _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", neutral)
    _export_const_v3_actor(art_root / "run" / "run_v3.onnx", neutral, phase_hz=DEFAULT_RUN_PHASE_HZ)

    runner = DualPolicyCerebellumRunner(spec=spec, artifacts_root=art_root, blend_ticks=0)
    flat = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)

    # Flat ramp scan (15 deg uphill) and 6 cm step scan
    ramp_scan = np.zeros(V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY, dtype=np.float32)
    slope_tan = math.tan(math.radians(15.0))
    for ix in range(V3_HEIGHT_SCAN_NX):
        x = (ix - 4) * 0.10
        ramp_scan[ix * V3_HEIGHT_SCAN_NY : (ix + 1) * V3_HEIGHT_SCAN_NY] = -0.30 + slope_tan * x
    ramp = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    ramp["height_scan"] = ramp_scan

    step_scan = np.full(V3_HEIGHT_SCAN_NX * V3_HEIGHT_SCAN_NY, -0.30, dtype=np.float32)
    step_scan[9 * V3_HEIGHT_SCAN_NY : 13 * V3_HEIGHT_SCAN_NY] = -0.24  # +6 cm step ahead
    step_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    step_s["height_scan"] = step_scan

    # 1) Flat ground enters RUN cleanly from STAND and stays unrestricted
    _, tel_run = runner.step_velocity(flat, vx=0.85, sprint=True)
    assert tel_run.extra["gait_state"] == "RUN"
    assert tel_run.extra["active_policy"] == "run"

    # 2) Hitting 15-deg ramp while sprinting enters RUN_DECEL then hands off to Walk <= 0.45 m/s
    _, tel_dec = runner.step_velocity(ramp, vx=0.85, sprint=True)
    assert tel_dec.extra["gait_state"] == "RUN_DECEL"
    for _ in range(SPRINT_FALLBACK_COOLDOWN_TICKS):
        _, tel_w = runner.step_velocity(ramp, vx=0.85, sprint=True)
        if tel_w.extra["gait_state"] == "WALK":
            break
    assert tel_w.extra["gait_state"] == "WALK"
    assert tel_w.extra["active_policy"] == "locomotion"
    assert tel_w.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6

    # 3) Hysteresis cooldown refuses RUN re-entry immediately upon returning to flat ground
    for _ in range(SPRINT_FALLBACK_COOLDOWN_TICKS - 1):
        _, tel_cd = runner.step_velocity(flat, vx=0.85, sprint=True)
        assert tel_cd.extra["gait_state"] == "WALK"
        assert tel_cd.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6
    _, tel_re = runner.step_velocity(flat, vx=0.85, sprint=True)
    assert tel_re.extra["gait_state"] == "SPRINT_GATHER"

    # 4) 6 cm step immediately cancels SPRINT_GATHER back to WALK
    _, tel_cancel = runner.step_velocity(step_s, vx=0.85, sprint=True)
    assert tel_cancel.extra["gait_state"] == "WALK"
    assert tel_cancel.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6

    # 5) Body instability (high |pitch_rate|) blocks sprint even when blind
    runner.reset()
    pitched = _make_upright_sensors(spec, nq=model.nq, nv=model.nv, extero_valid=0.0)
    pitched["qvel"][4] = 4.2
    _, tel_inst = runner.step_velocity(pitched, vx=0.85, sprint=True)
    assert tel_inst.extra["gait_state"] == "WALK"
    assert tel_inst.cmd_vx <= SPRINT_FALLBACK_WALK_VX_MPS + 1e-6


def test_reverse_loco_to_omni_bridge_combo_clamp_and_exit_ramp(tmp_path: Path) -> None:
    model = load_model("light")
    spec = spec_for("light", model)
    neutral = spec.neutral.astype(np.float32).copy()
    neutral[V3_BEAK_AXIS] = 0.0
    art_root = tmp_path / "art_rev_stab"
    _export_const_v3_actor(art_root / "standup" / "standup_v3.onnx", neutral)
    _export_const_v3_actor(art_root / "locomotion" / "locomotion_v3.onnx", neutral)
    _export_beak_gated_v3_actor(art_root / "wbc" / "loco_manip_wbc_v3.onnx", neutral)

    runner = DualPolicyCerebellumRunner(spec=spec, artifacts_root=art_root, blend_ticks=0)
    upright = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)

    # 1) Sustained S ramps smoothly to -0.28 m/s (never raw -0.30 step)
    cmds = []
    for _ in range(15):
        _, tel = runner.step_velocity(upright, vx=-0.30, vyaw=0.0)
        assert tel.extra["active_policy"] == "loco_manip"
        cmds.append(tel.cmd_vx)
    assert cmds[0] == pytest.approx(-OMNI_VX_SLEW_PER_TICK, abs=1e-5)
    assert cmds[-1] == pytest.approx(-OMNI_PURE_MAX_REVERSE_VX_MPS, abs=1e-5)

    # 2) Combo S+D clamps strictly inside loco_manip training envelope
    for _ in range(5):
        _, tel_sd = runner.step_velocity(upright, vx=-0.30, vyaw=-0.55)
    assert tel_sd.cmd_vx >= -OMNI_COMBO_MAX_REVERSE_VX_MPS - 1e-5
    assert tel_sd.cmd_vyaw == pytest.approx(-OMNI_REVERSE_MAX_ABS_VYAW_RAD_S, abs=1e-5)

    # 3) Instant S -> W holds loco_manip in Stand (vx=0.0, NEVER +0.45!) then ramps locomotion 0 -> +0.45
    rev_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    rev_s["qvel"][0] = -0.35
    runner.step_velocity(rev_s, vx=-0.30)
    _, tel_br = runner.step_velocity(rev_s, vx=0.45)
    assert tel_br.extra["active_policy"] == "loco_manip"
    assert tel_br.policy_mode == "stand"
    assert tel_br.cmd_vx == pytest.approx(0.0)

    stopped_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    stopped_s["qvel"][0] = 0.02
    ramp_vxs: list[float] = []
    for _ in range(45):
        _, tel_w = runner.step_velocity(stopped_s, vx=0.45)
        if tel_w.extra["active_policy"] == "locomotion":
            ramp_vxs.append(tel_w.cmd_vx)
        if len(ramp_vxs) >= OMNI_EXIT_WALK_RAMP_TICKS:
            break
    assert len(ramp_vxs) == OMNI_EXIT_WALK_RAMP_TICKS
    assert ramp_vxs[0] < 0.10
    assert ramp_vxs[-1] == pytest.approx(0.45, abs=1e-5)

    # 4) Instant W -> S while moving forward triggers LOCO_TO_OMNI braking bridge on locomotion
    fwd_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    fwd_s["qvel"][0] = 0.40
    runner.step_velocity(fwd_s, vx=0.45)
    _, tel_l2o = runner.step_velocity(fwd_s, vx=-0.30)
    assert tel_l2o.extra["active_policy"] == "locomotion"
    assert tel_l2o.policy_mode == "stand"
    assert tel_l2o.cmd_vx == pytest.approx(0.0)

    slow_s = _make_upright_sensors(spec, nq=model.nq, nv=model.nv)
    slow_s["qvel"][0] = 0.02
    entered_omni = False
    for _ in range(15):
        _, tel_o = runner.step_velocity(slow_s, vx=-0.30)
        if tel_o.extra["active_policy"] == "loco_manip":
            assert tel_o.cmd_vx == pytest.approx(-OMNI_VX_SLEW_PER_TICK, abs=1e-5)
            entered_omni = True
            break
    assert entered_omni is True







