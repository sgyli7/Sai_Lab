"""Unit and smoke tests for V2 StandupFastWorld, fixture bank, StandupTask, and ONNX export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ...plant import NativeWorld
from ...policy import BEAK_AXIS, MODES
from ...standup import ContactTrace, DIRECTIONS
from ..common.abi import NON_CYCLIC_CLOCK, V2_OBS_DIM
from ..eval.gait_checks import build_jittered_fall_fixture
from .fixtures import DEFAULT_FIXTURES_PATH, build_standup_fixture_bank, load_standup_fixtures
from .task import StandupTask
from .train import train_local
from .world import StandupFastWorld


def test_standup_fixture_bank_schema_and_tiers(tmp_path):
    out_npz = DEFAULT_FIXTURES_PATH if DEFAULT_FIXTURES_PATH.is_file() else (tmp_path / "fix.npz")
    if not out_npz.is_file():
        build_standup_fixture_bank(out_npz, trials_per_cell=2, workers=2)
    bank = load_standup_fixtures(out_npz)
    assert bank["qpos"].shape[1] == 27
    assert bank["qvel"].shape[1] == 26
    assert bank["thermal"].shape[1] == 18
    assert bank["init_excess"].shape[1] == 18
    for t in (0, 1, 2):
        mask = bank["tier"] == t
        assert bool(mask.any())
        assert float(bank["init_hb"][mask].max()) < 1.5
    t3 = bank["tier"] == 3
    assert bool(t3.any())
    for cid in range(4):
        for did in range(4):
            assert int(np.sum(t3 & (bank["corner_id"] == cid) & (bank["dir_id"] == did))) >= 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for StandupFastWorld")
def test_standup_fast_world_parity_and_no_overflow():
    dirs = list(DIRECTIONS.keys())
    w_gpu = StandupFastWorld(16, device="cuda:0", friction_range=None, nconmax=128, njmax=512)
    try:
        q0 = np.zeros((16, 27), dtype=np.float32)
        v0 = np.zeros((16, 26), dtype=np.float32)
        cpu_rows = []
        for i, (mass, hot, _) in enumerate(w_gpu.cases):
            w_cpu = NativeWorld(mass, hot)
            snap, _, _, _ = build_jittered_fall_fixture(w_cpu, dirs[i % 4], i // 4)
            assert snap is not None
            w_cpu.restore(snap)
            q0[i] = w_cpu.data.qpos.astype(np.float32)
            v0[i] = w_cpu.data.qvel.astype(np.float32)
            w_cpu.reset(qpos=w_cpu.data.qpos.copy(), qvel=w_cpu.data.qvel.copy(), hot=hot)
            ct = ContactTrace(w_cpu)
            w_cpu.step(w_cpu.spec.neutral, observer=ct)
            cpu_rows.append((w_cpu.data.qpos.copy(), ct.rows[-1]))

        w_gpu.reset(
            torch.ones(16, dtype=torch.bool, device="cuda:0"),
            qpos=torch.tensor(q0, device="cuda:0"),
            qvel=torch.tensor(v0, device="cuda:0"),
        )
        targ = torch.tensor(w_gpu.spec.neutral, device="cuda:0", dtype=torch.float32).repeat(16, 1)
        w_gpu.advance(targ)
        torch.cuda.synchronize()

        assert int(w_gpu.overflow.max()) == 0
        for i in range(16):
            cq, crow = cpu_rows[i]
            dq = float(np.max(np.abs(w_gpu.qpos[i].cpu().numpy() - cq)))
            dhb = abs(float(w_gpu.head_bill_force[i, -1]) - (crow[1] + crow[2]))
            dz = abs(float(w_gpu.torso_xipos_z[i, -1]) - crow[6])
            assert dq < 2e-3
            assert dhb < 0.5
            assert dz < 1e-4
    finally:
        w_gpu.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for StandupTask")
def test_standup_task_contract_snapshot_and_smoke_train(tmp_path):
    fix_path = DEFAULT_FIXTURES_PATH
    if not fix_path.is_file():
        fix_path = tmp_path / "fixtures.npz"
        build_standup_fixture_bank(fix_path, trials_per_cell=2, workers=2)

    out_dir = tmp_path / "smoke_train"
    res = train_local(
        num_envs=32,
        updates=3,
        horizon=8,
        episode_s=4.0,
        device="cuda:0",
        output_dir=out_dir,
        fixtures_path=fix_path,
        checkpoint_interval=2,
        export_interval=3,
    )
    assert res["last_update"] == 3
    onnx_path = out_dir / "actor.onnx"
    policy_json = out_dir / "policy.json"
    assert onnx_path.is_file() and policy_json.is_file()
    receipt = json.loads(policy_json.read_text())
    assert receipt["skill"] == "standup"
    assert receipt["abi_version"] == 2
    assert receipt["clock_mode"] == "fixed_non_cyclic"
    assert receipt["non_cyclic_clock"] == list(NON_CYCLIC_CLOCK)

    # Verify V2Actor & quick CPU evaluator accept exported artifact cleanly
    from ..eval.suite import V2Actor, eval_standup_suite

    w_cpu = NativeWorld("light", False)
    actor = V2Actor(w_cpu, onnx_path, policy_json=policy_json, expected_skill="standup")
    cmd = np.zeros(24, dtype=np.float32)
    cmd[MODES.index("recover")] = 1.0
    tgt = actor(cmd)
    assert tgt.shape == (18,) and float(tgt[BEAK_AXIS]) == 0.0

    rep = eval_standup_suite(
        onnx_path,
        policy_json=policy_json,
        quick=True,
        workers=1,
        directions=("back",),
        corners=(("light", False),),
        trials_per_cell=1,
    )
    assert rep["skill"] == "standup" and rep["is_full_blind_gate"] is False
