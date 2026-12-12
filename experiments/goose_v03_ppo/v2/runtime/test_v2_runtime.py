"""Tier 1 unit & physics contract tests for Goose V0.3R3 V2 UnifiedRuntime."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.goose_v03_ppo.plant import POLICY_DT
from experiments.goose_v03_ppo.policy import BEAK_AXIS
from experiments.goose_v03_ppo.v2.eval.gait_checks import CFImplicitBeakCargoWorld, CFImplicitBeakWorld
from experiments.goose_v03_ppo.v2.runtime.unified_runner import (
    BLEND_TICKS,
    LOOK_INTO_TURN_MAX_RAD,
    MAX_BLEND_DELTA_RAD,
    ControlInput,
    SkillState,
    UnifiedRuntime,
    build_runtime_world,
    resolve_skill_registry,
    write_release_manifest,
)


@pytest.fixture(scope="module")
def shared_registry():
    return resolve_skill_registry(use_manifest=False)


def test_skill_registry_and_manifest_roundtrip(tmp_path: Path, shared_registry) -> None:
    assert set(shared_registry.skills) == {"walk", "run", "brood_squat", "standup", "pickup"}
    assert shared_registry.skills["run"].status == "verified"
    assert shared_registry.skills["brood_squat"].status == "verified"
    assert abs(shared_registry.skills["run"].phase_hz - 1.85) < 1e-6
    for name, spec in shared_registry.skills.items():
        assert spec.onnx_path.is_file(), f"Missing ONNX for {name}"
        assert len(spec.sha256) == 64

    manifest_path = write_release_manifest(shared_registry, tmp_path / "manifest.json")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["abi_version"] == 2
    assert data["transition_blend_ticks"] == BLEND_TICKS
    assert data["skills"]["run"]["verified"] is True
    assert data["skills"]["brood_squat"]["verified"] is True

    reloaded = resolve_skill_registry(manifest_path=manifest_path, use_manifest=True)
    assert reloaded.loaded_from_manifest is True
    for name in shared_registry.skills:
        assert reloaded.skills[name].sha256 == shared_registry.skills[name].sha256
        assert reloaded.skills[name].status == shared_registry.skills[name].status


def test_multi_skill_switching_quiet_beak_and_slew_blend(shared_registry) -> None:
    """Exercise STAND -> WALK -> RUN -> STOP_BRAKE -> STAND -> BROOD_SQUAT -> STAND continuously."""
    world = build_runtime_world(corner="light_cold", scene="flat")
    runtime = UnifiedRuntime(world, shared_registry)

    lo = world.spec.command_ranges[:, 0].astype(np.float32)
    hi = world.spec.command_ranges[:, 1].astype(np.float32)

    visited: set[SkillState] = set()
    max_blend_delta = 0.0
    min_up = 1.0
    observed_phase_hz: list[float] = []

    def run_ticks(n: int, ctrl_fn) -> list:
        nonlocal max_blend_delta, min_up
        out = []
        for i in range(n):
            ctrl = ctrl_fn(i)
            tel = runtime.step(ctrl)
            out.append(tel)
            visited.add(tel.state)
            min_up = min(min_up, tel.up_z)
            observed_phase_hz.append(tel.phase_hz)
            assert np.isfinite(tel.targets).all()
            assert np.all(tel.targets >= lo - 1e-6) and np.all(tel.targets <= hi + 1e-6)
            assert tel.beak_target_rad == 0.0, f"Quiet-beak violated in {tel.state}: {tel.beak_target_rad}"
            if tel.blend_remaining > 0:
                max_blend_delta = max(max_blend_delta, tel.max_target_delta_rad)
                assert tel.max_target_delta_rad <= MAX_BLEND_DELTA_RAD + 1e-5
        return out

    # 1. STAND
    run_ticks(30, lambda _: ControlInput())
    assert runtime.state == SkillState.STAND

    # 2. WALK
    run_ticks(75, lambda _: ControlInput(vx=0.40, movement_active=True))
    assert runtime.state == SkillState.WALK

    # 3. RUN (Shift+W from WALK -> brief gather -> RUN with smooth phase_hz ramp)
    run_tels = run_ticks(140, lambda _: ControlInput(vx=0.75, sprint=True, movement_active=True))
    assert any(t.state == SkillState.RUN for t in run_tels)
    assert max(t.phase_hz for t in run_tels) > 1.75

    # 4. STOP_BRAKE -> full-height STAND
    stop_tels = run_ticks(175, lambda _: ControlInput())
    assert any(t.state == SkillState.STOP_BRAKE for t in stop_tels)
    assert stop_tels[-1].state == SkillState.STAND
    assert abs(stop_tels[-1].z_err_mm) <= 10.0, f"Stop height err {stop_tels[-1].z_err_mm:.2f} mm > 10 mm"

    # 5. BROOD_SQUAT descend + hold -> C rise -> STAND
    sq_down = run_ticks(310, lambda i: ControlInput(request_squat_toggle=(i == 0)))
    assert sq_down[-1].state == SkillState.BROOD_SQUAT
    assert min(t.torso_z_m for t in sq_down) < -0.15

    sq_rise = run_ticks(235, lambda i: ControlInput(request_squat_toggle=(i == 0)))
    assert sq_rise[-1].state == SkillState.STAND
    assert abs(sq_rise[-1].z_err_mm) <= 10.0

    # Verify all required states visited, zero falls, smooth slew blend
    for req in (SkillState.STAND, SkillState.WALK, SkillState.RUN, SkillState.STOP_BRAKE, SkillState.BROOD_SQUAT):
        assert req in visited
    assert min_up > 0.85
    assert max_blend_delta > 0.0
    assert max_blend_delta <= MAX_BLEND_DELTA_RAD + 1e-5
    # Verify phase_hz ramped smoothly (no single-tick jump > 0.10 Hz)
    assert max(abs(b - a) for a, b in zip(observed_phase_hz, observed_phase_hz[1:])) <= 0.10 + 1e-6


def test_procedural_look_into_turn_and_instant_manual_override(shared_registry) -> None:
    world = build_runtime_world(corner="light_cold", scene="flat")
    runtime = UnifiedRuntime(world, shared_registry)

    # Walk + turn left without manual neck keys -> procedural look curves into positive turn
    for _ in range(30):
        tel = runtime.step(ControlInput(vx=0.40, wz=0.60, movement_active=True))
    assert tel.procedural_look_rad > 0.05
    assert abs(tel.procedural_look_rad) <= LOOK_INTO_TURN_MAX_RAD + 1e-6
    assert abs(tel.neck_yaw_cmd_rad - tel.procedural_look_rad) < 1e-6

    # Manual arrow override -> 100% instant override on the very first tick
    tel_override = runtime.step(
        ControlInput(
            vx=0.40,
            wz=0.60,
            movement_active=True,
            manual_neck_active=True,
            neck_yaw=-0.25,
            head_pitch=0.15,
        )
    )
    assert tel_override.procedural_look_rad == 0.0
    assert abs(tel_override.neck_yaw_cmd_rad - (-0.25)) < 1e-6


def test_beak_probe_safeguard_and_hot_swap(shared_registry) -> None:
    world = build_runtime_world(corner="light_cold", scene="flat")
    runtime = UnifiedRuntime(world, shared_registry)

    # Beak opens smoothly in STAND when B probe held
    for _ in range(10):
        tel = runtime.step(ControlInput(beak_probe=True, beak_probe_target=-0.35))
    assert -0.45 <= tel.beak_target_rad < -0.10

    # Immediate quiet-beak == 0.0 when B released
    tel_rel = runtime.step(ControlInput(beak_probe=False))
    assert tel_rel.beak_target_rad == 0.0

    # Beak stays strictly 0.0 during RUN even if beak_probe=True
    tel_run = runtime.step(ControlInput(vx=0.75, sprint=True, movement_active=True, beak_probe=True))
    assert tel_run.state == SkillState.RUN
    assert tel_run.beak_target_rad == 0.0

    # Live hot-swap keeps tick_count & history intact and arms 4-tick blend
    ticks_before = runtime.tick_count
    walk_path = shared_registry.skills["walk"].onnx_path
    runtime.hot_swap("walk", walk_path, status="verified", source="unit_test_hot_swap")
    assert runtime.tick_count == ticks_before
    assert runtime.history is not None
    assert runtime.registry.skills["walk"].status == "verified"
    assert runtime.registry.skills["walk"].hud_tag == "[VERIFIED]"

    # Hot-swapping the currently active actor arms 4-tick blend
    run_path = shared_registry.skills["run"].onnx_path
    runtime.hot_swap("run", run_path, status="verified", source="unit_test_active_swap")
    assert runtime.blend_remaining == BLEND_TICKS


def test_brood_squat_movement_auto_rise_to_walk(shared_registry) -> None:
    world = build_runtime_world(corner="light_cold", scene="flat")
    runtime = UnifiedRuntime(world, shared_registry)

    for _ in range(15):
        runtime.step(ControlInput())
    # Enter brood squat and reach hold
    for i in range(290):
        runtime.step(ControlInput(request_squat_toggle=(i == 0)))
    assert runtime.state == SkillState.BROOD_SQUAT

    # Press W movement -> should automatically rise and transition to WALK
    states_after = []
    for _ in range(260):
        tel = runtime.step(ControlInput(vx=0.40, movement_active=True))
        states_after.append(tel.state)
        assert tel.up_z > 0.85
    assert SkillState.STAND in states_after or SkillState.WALK in states_after
    assert states_after[-1] == SkillState.WALK


def test_fall_push_triggers_auto_standup_and_recovers(shared_registry) -> None:
    world = build_runtime_world(corner="light_cold", scene="flat")
    runtime = UnifiedRuntime(world, shared_registry, auto_fall_enabled=True)

    for _ in range(25):
        runtime.step(ControlInput())

    # Apply X fall push
    saw_fall = False
    saw_standup = False
    recovered_to_stand = False
    for i in range(420):
        tel = runtime.step(ControlInput(request_fall_push=(i == 0)))
        if tel.fallen:
            saw_fall = True
        if tel.state == SkillState.STANDUP:
            saw_standup = True
        if saw_standup and tel.state == SkillState.STAND and tel.up_z >= 0.96:
            recovered_to_stand = True
            break

    assert saw_fall, "Test lateral fall push (X) did not topple robot below up_z=0.55"
    assert saw_standup, "Auto-fall detection did not trigger STANDUP"
    assert recovered_to_stand, "STANDUP did not recover cleanly back to STAND"


def test_cf_implicit_beak_cargo_world_and_pickup_toggle(shared_registry) -> None:
    cf_flat = build_runtime_world(corner="light_cold", scene="flat", cf_implicit_beak_kd=True)
    assert isinstance(cf_flat, CFImplicitBeakWorld)
    assert float(cf_flat.drive.kd[BEAK_AXIS]) == 0.0

    world = build_runtime_world(corner="light_cold", scene="flat", cargo="standard", cf_implicit_beak_kd=True)
    assert isinstance(world, CFImplicitBeakCargoWorld)
    assert float(world.drive.kd[BEAK_AXIS]) == 0.0

    runtime = UnifiedRuntime(world, shared_registry)
    for _ in range(15):
        runtime.step(ControlInput())

    # Toggle G -> enter PICKUP cleanly
    tel_enter = runtime.step(ControlInput(request_pickup_toggle=True))
    assert tel_enter.state == SkillState.PICKUP
    for _ in range(25):
        tel = runtime.step(ControlInput())
        assert np.isfinite(tel.targets).all()
        assert tel.up_z > 0.70

    # Toggle G again -> exit PICKUP cleanly back to STAND with quiet-beak == 0.0
    tel_exit = runtime.step(ControlInput(request_pickup_toggle=True))
    assert tel_exit.state == SkillState.STAND
    assert tel_exit.beak_target_rad == 0.0
