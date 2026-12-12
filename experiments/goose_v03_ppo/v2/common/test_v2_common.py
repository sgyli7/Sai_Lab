"""Unit tests for V2 ppo_loop, DeadPolicyWatchdog, DRFastWorld, dispatch, and BasicSkillRunner."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from tensordict import TensorDict

from ...basic_skill_runner import BasicSkillRunner
from ...beak_startup import DURATION_TICKS
from ...dispatch import Command, Skill, command_vector
from ...plant import NativeWorld
from ...policy import BEAK_AXIS, COMMAND_DIM, MODES, N_JOINTS
from .abi import NON_CYCLIC_CLOCK, UnifiedTargets, V2_OBS_DIM
from .ppo_loop import DeadPolicyError, DeadPolicyWatchdog, PPOConfig, run_ppo_loop
from .terrain_gpu import cpu_terrain_cases


def test_dispatch_widened_velocity_and_upper_targets():
    # Walk accepts vx in [-0.40, 0.40]
    c_back = Command(1, 0, 10, Skill.WALK, vx=-0.40)
    c_fwd = Command(2, 0, 10, Skill.WALK, vx=0.40)
    assert c_back.vx == -0.40 and c_fwd.vx == 0.40
    with pytest.raises(ValueError):
        Command(3, 0, 10, Skill.WALK, vx=-0.41)

    # Run accepts vx in [0.55, 1.00]
    c_run = Command(4, 0, 10, Skill.RUN, vx=1.00)
    assert c_run.vx == 1.00
    with pytest.raises(ValueError):
        Command(5, 0, 10, Skill.RUN, vx=1.01)

    # Optional upper_targets for STAND and WALK, serialized cleanly
    upper = (0.15, -0.05, 0.04, 0.10, -0.08, -0.35)
    c_stand = Command(6, 0, 10, Skill.STAND, upper_targets=upper)
    vec = command_vector(Skill.STAND, c_stand)
    np.testing.assert_allclose(vec[10:16], np.asarray(upper, dtype=np.float32))
    c_walk = Command(7, 0, 10, Skill.WALK, vx=0.30, upper_targets=upper)
    vec_walk = command_vector(Skill.WALK, c_walk)
    np.testing.assert_allclose(vec_walk[10:16], np.asarray(upper, dtype=np.float32))
    restored = Command.from_json({
        "sequence": 8, "issued_tick": 0, "ttl_ticks": 10, "skill": "stand", "upper_targets": list(upper),
    })
    assert restored.upper_targets == upper

    with pytest.raises(ValueError):
        Command(9, 0, 10, Skill.SQUAT, upper_targets=upper)


def test_basic_skill_runner_beak_startup_default_and_zero_bitwise():
    # 1) When q_beak == 0.0, BeakStartup is active-by-default yet bitwise-identical to beak_startup=False
    w_ref = NativeWorld("light")
    w_def = NativeWorld("light")
    r_ref = BasicSkillRunner(w_ref, beak_startup=False)
    r_def = BasicSkillRunner(w_def)
    assert r_def.beak_startup is not None
    assert r_def.beak_startup.active is False
    for _ in range(5):
        t_ref = r_ref.tick().targets
        t_def = r_def.tick().targets
        assert np.array_equal(t_ref, t_def)
    assert np.array_equal(w_ref.data.qpos, w_def.data.qpos)

    # 2) When fresh world has small initial beak displacement, BeakStartup closes it smoothly by default
    w_disp = NativeWorld("light")
    q_init = w_disp.spec.stand.copy()
    q_init[w_disp.spec.qpos_adr[BEAK_AXIS]] = -0.0035
    w_disp.reset(qpos=q_init)
    r_disp = BasicSkillRunner(w_disp)
    assert r_disp.beak_startup is not None and r_disp.beak_startup.active is True
    first = r_disp.tick().targets[BEAK_AXIS]
    assert first == np.float32(-0.0035)
    for _ in range(DURATION_TICKS):
        last = r_disp.tick().targets[BEAK_AXIS]
    assert last == 0.0


def test_dead_policy_watchdog_aborts_after_150_stall_and_passes_progress():
    wd = DeadPolicyWatchdog(metric_name="fwd", check_interval=25, stall_updates=150, near_zero_threshold=1e-2)
    for u in range(1, 150):
        assert wd.step(u, 0.002) is None
    diag = wd.step(150, 0.003, extra={"std_mean": 0.2})
    assert diag is not None
    assert diag["reason"] == "stalled_at_near_zero_progress"
    assert diag["update"] == 150
    assert len(diag["window"]) == 6

    wd_ok = DeadPolicyWatchdog(metric_name="fwd", check_interval=25, stall_updates=150, near_zero_threshold=1e-2)
    for u in range(25, 151, 25):
        val = 0.001 if u < 125 else 0.15
        assert wd_ok.step(u, val) is None


class _ToyV2Task:
    def __init__(self, num_envs: int = 8, progress_metric: float = 0.1) -> None:
        self.world = SimpleNamespace(num_envs=num_envs, device="cpu")
        self.num_envs = num_envs
        self.progress_metric = progress_metric
        self.step_count = 0
        self.progress = 0.0

    def set_progress(self, frac: float) -> None:
        self.progress = frac

    def observe(self) -> TensorDict:
        actor = torch.zeros((self.num_envs, V2_OBS_DIM), dtype=torch.float32)
        actor[:, -COMMAND_DIM - 2 + MODES.index("stand")] = 1.0
        actor[:, -2:] = torch.tensor(NON_CYCLIC_CLOCK, dtype=torch.float32)
        priv = torch.ones((self.num_envs, 12), dtype=torch.float32)
        return TensorDict({"actor": actor, "privileged": priv}, batch_size=[self.num_envs])

    def step(self, actions: torch.Tensor):
        self.step_count += 1
        obs = self.observe()
        reward = -actions.square().mean(dim=1) + 0.5
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        timeout = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.step_count % 4 == 0:
            done[:] = True
            timeout[:] = True
        stats = {"primary_metric": torch.full((self.num_envs,), self.progress_metric)}
        return obs, obs, reward, done, timeout, stats

    def snapshot(self) -> dict:
        return {"step_count": self.step_count, "progress": self.progress}

    def restore(self, state: dict) -> None:
        self.step_count = state["step_count"]
        self.progress = state["progress"]


@pytest.mark.parametrize("use_rnn", [False, True])
def test_ppo_loop_std_entropy_export_and_resume(tmp_path, use_rnn):
    world = NativeWorld("light")
    action_map = UnifiedTargets(world.spec, skill="standup")
    out = tmp_path / f"run_rnn_{use_rnn}"

    cfg = PPOConfig(
        total_updates=4,
        horizon=4,
        seed=7,
        device="cpu",
        skill="standup",
        use_rnn=use_rnn,
        hidden_dims=(32, 32),
        rnn_hidden_dim=32,
        init_std=0.20,
        entropy_coef_start=0.005,
        entropy_coef_end=0.001,
        checkpoint_interval=2,
        export_interval=2,
        watchdog_enabled=False,
    )
    res1 = run_ppo_loop(_ToyV2Task(), action_map, out, cfg)
    assert (out / "resume.pt").is_file()
    assert (out / "actor_00002.onnx").is_file()
    assert (out / "actor_00004.onnx").is_file()
    assert (out / "actor.onnx").is_file()
    assert (out / "policy.json").is_file()
    rows = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    assert math.isclose(rows[0]["entropy_coef"], 0.005, rel_tol=1e-5)
    assert math.isclose(rows[-1]["entropy_coef"], 0.001, rel_tol=1e-5)
    for r in rows:
        assert 0.05 - 1e-6 <= r["std_min"] <= r["std_max"] <= 0.80 + 1e-6

    # Resume up to update 6
    cfg2 = PPOConfig(
        total_updates=6,
        horizon=4,
        seed=7,
        device="cpu",
        skill="standup",
        use_rnn=use_rnn,
        hidden_dims=(32, 32),
        rnn_hidden_dim=32,
        init_std=0.20,
        entropy_coef_start=0.005,
        entropy_coef_end=0.001,
        checkpoint_interval=2,
        export_interval=2,
        watchdog_enabled=False,
    )
    res2 = run_ppo_loop(_ToyV2Task(), action_map, out, cfg2, resume_path="auto")
    assert res2["last_update"] == 6
    rows2 = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows2] == [1, 2, 3, 4, 5, 6]


def test_ppo_loop_watchdog_triggers_clean_abort(tmp_path):
    world = NativeWorld("light")
    action_map = UnifiedTargets(world.spec, skill="walk")
    out = tmp_path / "stall_run"
    cfg = PPOConfig(
        total_updates=12,
        horizon=4,
        seed=11,
        device="cpu",
        hidden_dims=(16, 16),
        checkpoint_interval=3,
        export_interval=50,
        watchdog_enabled=True,
        watchdog_interval=2,
        watchdog_stall_updates=6,
        watchdog_near_zero_threshold=1e-2,
    )
    with pytest.raises(DeadPolicyError):
        run_ppo_loop(_ToyV2Task(progress_metric=0.0), action_map, out, cfg)
    assert (out / "watchdog_abort.json").is_file()
    assert (out / "resume.pt").is_file()


def test_cpu_terrain_cases_50_25_25_split():
    cases = cpu_terrain_cases(16)
    assert len(cases) == 16
    assert sum(1 for _, _, s in cases if s == "flat") == 8
    assert sum(1 for _, _, s in cases if "mild" in s) == 4
    assert sum(1 for _, _, s in cases if "moderate" in s) == 4
