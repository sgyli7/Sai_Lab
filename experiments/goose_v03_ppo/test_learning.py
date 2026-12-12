"""Focused contracts for the R3 actor ABI and exact continuation."""

from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")

from .learn import RSL_VERSION, Config, train
from .policy import ActionMap, HISTORY, OBS_DIM, observation, student_frame


class ToyWorld:
    """Deterministic world that exposes the same state and target surfaces."""

    num_envs = 4
    device = "cpu"

    def __init__(self):
        stand = np.zeros(27)
        stand[2:4] = 1
        self.spec = SimpleNamespace(
            qpos_adr=np.arange(7, 25),
            qvel_adr=np.arange(6, 24),
            neutral=np.zeros(18),
            command_ranges=np.tile([-1.5, 1.0], (18, 1)),
            names=[f"joint_{index}" for index in range(18)],
            stand=stand,
        )
        self.qpos = torch.as_tensor(stand, dtype=torch.float32).repeat(4, 1)
        self.qvel = torch.zeros(4, 26)
        self.torso_com = self.qpos[:, :3].clone()
        self.foot_pos = torch.zeros(4, 2, 3)
        self.thermal = torch.zeros(4, 18)
        self.invalid = torch.zeros(4, dtype=torch.bool)

    def reset(self, mask, qpos, qvel):
        self.qpos[mask] = qpos[mask]
        self.qvel[mask] = qvel[mask]

    def advance(self, targets):
        self.qvel[:, 6:24] = targets - self.qpos[:, 7:25]
        self.qpos[:, 7:25] = targets

    def snapshot(self):
        return self.qpos.clone(), self.qvel.clone()

    def restore(self, state):
        self.qpos.copy_(state[0])
        self.qvel.copy_(state[1])


def test_asymmetric_targets_and_executed_history():
    neutral = torch.zeros(18)
    lower = torch.full((18,), -1.5)
    upper = torch.ones(18)
    lower[4], upper[5] = 0.0, 0.0
    mapping = ActionMap(lower, neutral, upper)

    requested = torch.zeros(2, 18)
    requested[0, :] = 0.50
    requested[1, :] = -0.75
    targets = mapping(requested)
    executed = mapping.encode(targets)
    assert executed[0, 5] == executed[1, 4] == 0.0
    torch.testing.assert_close(mapping(executed), targets)
    assert targets[0, 0] == 0.5 and targets[1, 0] == -1.125

    qpos, qvel = torch.zeros(2, 27), torch.zeros(2, 26)
    qpos[:, 3] = 1.0
    frames = student_frame(qpos, qvel, executed, torch.arange(7, 25), torch.arange(6, 24), neutral)
    command = torch.zeros(2, 24)
    command[:, 0] = 1.0
    encoded = observation(frames[:, None].repeat(1, HISTORY, 1), command)
    assert encoded.shape == (2, OBS_DIM)
    torch.testing.assert_close(encoded[:, -42:-24], executed)
    torch.testing.assert_close(encoded[:, :3], torch.tensor([[0., 0., -1.]]).expand(2, 3))


def test_exact_resume_after_bc(tmp_path):
    try:
        installed = version("rsl-rl-lib")
    except PackageNotFoundError:
        pytest.skip("RSL-RL is unavailable")
    if installed != RSL_VERSION:
        pytest.skip(f"exact resume test requires RSL-RL {RSL_VERSION}")

    world = ToyWorld()
    teacher = tmp_path / "teacher.npz"
    commands = np.zeros((16, 24))
    commands[:, 0] = 1.0
    np.savez(
        teacher, qpos=np.tile(world.spec.stand, (17, 1)), qvel=np.zeros((17, 26)),
        command=commands, targets=np.zeros((16, 18)),
    )
    first = Config(updates=1, transitions=16, bc_epochs=2, export=False)
    second = replace(first, updates=2)
    stopped = train(world, first, tmp_path / "resumed", teacher=[teacher])
    resumed = train(ToyWorld(), second, tmp_path / "resumed", resume=stopped)
    uninterrupted = train(ToyWorld(), second, tmp_path / "continuous", teacher=[teacher])

    resumed_data = torch.load(resumed, weights_only=False)
    continuous_data = torch.load(uninterrupted, weights_only=False)
    for model in ("actor_state_dict", "critic_state_dict"):
        resumed_state = resumed_data["ppo"][model]
        for key, expected in continuous_data["ppo"][model].items():
            torch.testing.assert_close(resumed_state[key], expected, rtol=0, atol=0)
    assert resumed_data["learning_rate"] == continuous_data["learning_rate"]
