"""Unit tests for the unified V2 266-D -> 18-D ABI, UnifiedTargets, and ONNX export."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

from ...plant import NativeWorld
from ...policy import BEAK_AXIS, BEAK_COMMAND, COMMAND_DIM, MODES, N_JOINTS, OBS_DIM, TRANSPORT_MODE
from ...qualification import UPPER, UPPER_AMPLITUDE
from .abi import (
    BEAK_MAX_RAD,
    BEAK_MIN_RAD,
    NON_CYCLIC_CLOCK,
    PREVIOUS_TARGET_SLICE,
    SKILL_SCALE_PRESETS,
    UnifiedTargets,
    V2_OBS_DIM,
    export_v2_onnx,
    make_v2_observation,
)


def _dummy_obs(batch: int, command_overrides: dict[int, float] | None = None, prev_encoded: float = 0.0) -> torch.Tensor:
    obs = torch.zeros((batch, V2_OBS_DIM), dtype=torch.float32)
    obs[:, PREVIOUS_TARGET_SLICE] = prev_encoded
    obs[:, OBS_DIM - COMMAND_DIM + MODES.index("stand")] = 1.0
    if command_overrides:
        for slot, val in command_overrides.items():
            obs[:, OBS_DIM - COMMAND_DIM + slot] = val
    obs[:, OBS_DIM:] = torch.tensor(NON_CYCLIC_CLOCK, dtype=torch.float32)
    return obs


def test_v2_obs_layout_and_non_cyclic_clock():
    history = torch.zeros((3, 4, 60), dtype=torch.float32)
    command = torch.zeros((3, 24), dtype=torch.float32)
    command[:, 0] = 1.0
    obs = make_v2_observation(history, command)
    assert obs.shape == (3, V2_OBS_DIM)
    assert V2_OBS_DIM == 266
    torch.testing.assert_close(obs[:, -2:], torch.tensor([[0.0, 1.0]]).expand(3, 2))


def test_unified_targets_fixes_upper_scales_and_beak_gating():
    world = NativeWorld("light")
    ut = UnifiedTargets(world.spec, skill="walk", action_gain=1.0)
    # Upper scales must reach or exceed qualification.UPPER_AMPLITUDE
    for idx, (name, amp) in enumerate(zip(UPPER, UPPER_AMPLITUDE, strict=True)):
        assert float(ut.scale[idx]) >= amp, f"{name} scale {ut.scale[idx]} < {amp}"

    # 1) Quiet beak (beak==0 and transport<=0.5): strictly 0.0 even with non-zero raw and non-zero previous target
    obs_quiet = _dummy_obs(2, prev_encoded=-0.5)
    raw = torch.ones((2, N_JOINTS), dtype=torch.float32)
    raw[0, BEAK_AXIS] = -1.0
    raw[1, BEAK_AXIS] = 1.0
    targets_quiet = ut(raw, obs_quiet)
    assert torch.all(targets_quiet[:, BEAK_AXIS] == 0.0)
    # Neck yaw must reach full +-0.20 rad UPPER_AMPLITUDE
    assert float(targets_quiet[0, 0]) >= 0.20

    # 2) Explicit beak command allows full [-0.65, 0.0]
    obs_beak = _dummy_obs(2, command_overrides={BEAK_COMMAND: -0.35}, prev_encoded=0.0)
    raw_beak = torch.zeros((2, N_JOINTS), dtype=torch.float32)
    raw_beak[0, BEAK_AXIS] = -1.0
    raw_beak[1, BEAK_AXIS] = 1.0
    targets_beak = ut(raw_beak, obs_beak)
    assert math.isclose(float(targets_beak[0, BEAK_AXIS]), BEAK_MIN_RAD, abs_tol=1e-6)
    assert math.isclose(float(targets_beak[1, BEAK_AXIS]), BEAK_MAX_RAD, abs_tol=1e-6)

    # 3) Transport mode (> 0.5) also enables beak in [-0.65, 0.0]
    obs_transport = _dummy_obs(1, command_overrides={0: 0.0, TRANSPORT_MODE: 1.0}, prev_encoded=0.0)
    raw_open = torch.full((1, N_JOINTS), -1.0, dtype=torch.float32)
    targets_transport = ut(raw_open, obs_transport)
    assert math.isclose(float(targets_transport[0, BEAK_AXIS]), BEAK_MIN_RAD, abs_tol=1e-6)


def test_unified_targets_run_leg_presets_unlock_hip_and_knee():
    world = NativeWorld("light")
    run_map = UnifiedTargets(world.spec, skill="run", action_gain=1.0)
    obs = _dummy_obs(2)
    # Right hip_pitch index=8, right knee_pitch index=9; left hip_pitch=14, left knee_pitch=15
    raw_pos = torch.ones((1, N_JOINTS), dtype=torch.float32)
    raw_neg = -torch.ones((1, N_JOINTS), dtype=torch.float32)
    t_pos = run_map(raw_pos, obs[:1])
    t_neg = run_map(raw_neg, obs[:1])

    # Run allows hip_pitch +-0.95 rad and knee_pitch up to 1.55 rad (inside 1.99 rad limit)
    assert float(t_pos[0, 8]) >= 0.95 - 1e-6
    assert float(t_neg[0, 8]) <= -0.95 + 1e-6
    assert float(t_neg[0, 14]) <= -0.95 + 1e-6
    assert float(t_pos[0, 14]) >= 0.95 - 1e-6
    assert 1.54 <= float(t_pos[0, 9]) <= 1.99
    assert 1.54 <= float(abs(t_neg[0, 15])) <= 1.99
    assert "standup" in SKILL_SCALE_PRESETS and "pickup" in SKILL_SCALE_PRESETS


class _TinyPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(V2_OBS_DIM, 64),
            torch.nn.ELU(),
            torch.nn.Linear(64, N_JOINTS),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


def test_export_v2_onnx_batches_quiet_beak_and_policy_json(tmp_path):
    world = NativeWorld("light")
    action_map = UnifiedTargets(world.spec, skill="run", action_gain=0.55)
    actor = _TinyPolicy()
    torch.manual_seed(42)
    sample_obs = torch.randn((16, V2_OBS_DIM), dtype=torch.float32) * 0.2
    sample_obs[:, OBS_DIM - COMMAND_DIM : OBS_DIM] = 0.0
    sample_obs[:, OBS_DIM - COMMAND_DIM] = 1.0
    sample_obs[:, OBS_DIM:] = torch.tensor(NON_CYCLIC_CLOCK)

    onnx_path = tmp_path / "actor_00050.onnx"
    receipt = export_v2_onnx(
        actor,
        action_map,
        onnx_path,
        sample_obs,
        skill="run",
        phase_hz=1.5,
        checkpoint_update=50,
    )
    policy_json = tmp_path / "policy.json"
    assert onnx_path.is_file()
    assert policy_json.is_file()
    data = json.loads(policy_json.read_text())
    assert data["actor_sha256"] == receipt["actor_sha256"]
    assert data["abi_version"] == 2
    assert data["input"]["shape"] == ["batch", 266]
    assert data["output"]["shape"] == ["batch", 18]
    assert set(data["ort_parity_max_abs_rad"].keys()) == {"batch_1", "batch_8", "batch_96", "overall"}
    assert data["ort_parity_max_abs_rad"]["overall"] < 2e-5
    assert data["quiet_beak_verified"] is True

    # Double check ORT runtime directly for batch=96
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    b96 = sample_obs.repeat(6, 1)
    out96 = sess.run(["targets"], {"obs": b96.numpy()})[0]
    assert out96.shape == (96, N_JOINTS)
    assert np.all(out96[:, BEAK_AXIS] == 0.0)
