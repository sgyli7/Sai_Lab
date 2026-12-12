"""Shared R3 actor input and absolute joint-target mapping."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor, nn

MODES = ("stand", "velocity", "squat", "recover", "transport")
COMMAND_NAMES = (
    *MODES, "body_vx", "body_vy", "body_yaw_rate",
    "look_yaw", "crouch_depth", "neck_yaw", "neck_pitch", "neck_mid_pitch",
    "head_pitch", "head_roll", "beak", "object_x", "object_y", "object_z", "zone_x", "zone_y",
    "zone_z", "object_present", "zone_present",
)
N_JOINTS = 18
HISTORY = 4
FRAME_DIM = 6 + 3 * N_JOINTS
COMMAND_DIM = len(COMMAND_NAMES)
OBS_DIM = HISTORY * FRAME_DIM + COMMAND_DIM
ABI_VERSION = 1
BEAK_AXIS = 5
BEAK_COMMAND = COMMAND_NAMES.index("beak")
TRANSPORT_MODE = MODES.index("transport")
BEAK_GATE = "zero_when_unrequested_outside_transport"


def body_vector(quat: Tensor, vector: Tensor) -> Tensor:
    """Rotate world vectors into the torso frame using WXYZ quaternions."""
    xyz = -quat[..., 1:]
    vector = vector.expand_as(xyz)
    cross = 2 * torch.cross(xyz, vector, dim=-1)
    return vector + quat[..., :1] * cross + torch.cross(xyz, cross, dim=-1)


def student_frame(
    qpos: Tensor, qvel: Tensor, previous_action: Tensor,
    qpos_adr: Tensor, qvel_adr: Tensor, neutral: Tensor,
) -> Tensor:
    """Torso gravity and gyro, joint angles relative to neutral, joint velocity, last action."""
    gravity = body_vector(qpos[..., 3:7], qpos.new_tensor([0.0, 0.0, -1.0]))
    return torch.cat((
        gravity, qvel[..., 3:6], qpos.index_select(-1, qpos_adr) - neutral,
        qvel.index_select(-1, qvel_adr), previous_action,
    ), dim=-1)


def observation(history: Tensor, command: Tensor) -> Tensor:
    """Flatten the proprioception frames in oldest-first order and append the current command."""
    return torch.cat((history.flatten(-2), command), dim=-1)


class ActionMap(nn.Module):
    """Piecewise affine normalized action map around the contract's neutral target."""

    def __init__(self, lower: Tensor, neutral: Tensor, upper: Tensor, stable_stance: bool = False) -> None:
        super().__init__()
        if not (lower.shape == neutral.shape == upper.shape == (N_JOINTS,)):
            raise ValueError("Action limits must contain the 18 ordered contract joints")
        if not bool(torch.isfinite(torch.stack((lower, neutral, upper))).all()):
            raise ValueError("Action limits must be finite")
        valid = (lower < upper) & (lower <= neutral) & (neutral <= upper)
        if not bool(valid.all()):
            raise ValueError("Invalid neutral or target interval")
        if stable_stance and not bool(lower[BEAK_AXIS] <= 0 <= upper[BEAK_AXIS]):
            raise ValueError("Stable stance requires zero radians inside the beak command interval")
        self.stable_stance = stable_stance
        self.register_buffer("neutral", neutral.clone())
        self.register_buffer("negative_span", neutral - lower)
        self.register_buffer("positive_span", upper - neutral)

    @classmethod
    def from_contract(cls, contract):
        lower, upper = torch.as_tensor(contract["command_ranges"], dtype=torch.float32).T
        neutral = torch.as_tensor(contract["neutral"], dtype=torch.float32)
        gate = contract.get("beak_gate")
        if gate not in (None, BEAK_GATE):
            raise ValueError(f"Unknown beak projection {gate!r}")
        return cls(lower, neutral, upper, stable_stance=gate == BEAK_GATE)

    def forward(self, actions: Tensor, command: Tensor | None = None) -> Tensor:
        actions = actions.clamp(-1.0, 1.0)
        span = torch.where(actions < 0, self.negative_span, self.positive_span)
        targets = self.neutral + span * actions
        if self.stable_stance and command is not None:
            allows_beak = (command[..., BEAK_COMMAND] != 0.0) | (command[..., TRANSPORT_MODE] > 0.5)
            beak = torch.where(allows_beak, targets[..., BEAK_AXIS], torch.zeros_like(targets[..., BEAK_AXIS]))
            targets = torch.cat((targets[..., :BEAK_AXIS], beak[..., None], targets[..., BEAK_AXIS + 1:]), dim=-1)
        return targets

    def encode(self, targets: Tensor) -> Tensor:
        offset = targets - self.neutral
        span = torch.where(offset < 0, self.negative_span, self.positive_span)
        return (offset / span.clamp_min(1e-8)).clamp(-1.0, 1.0)


class AbsoluteTargetActor(nn.Module):
    def __init__(self, actor: nn.Module, actions: ActionMap):
        super().__init__()
        self.actor = actor.as_jit()
        self.actions = copy.deepcopy(actions)

    def forward(self, obs: Tensor) -> Tensor:
        raw = self.actor(obs)
        if hasattr(self.actions, "from_observation"):
            return self.actions.from_observation(raw, obs)
        return self.actions(raw, obs[..., -COMMAND_DIM:])


def export_actor(
    actor: nn.Module, actions: ActionMap, destination: Path, observations: Tensor,
) -> float:
    """Publish an ONNX file after checking multiple batch sizes against torch."""
    import numpy as np
    import onnx
    import onnxruntime

    module = AbsoluteTargetActor(actor, actions).cpu().eval()
    sample = observations.detach().cpu()[:8]
    if sample.shape[-1] != OBS_DIM or sample.shape[0] < 1:
        raise ValueError(f"Expected at least one observed input of dimension {OBS_DIM}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".onnx", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with torch.no_grad():
            torch.onnx.export(
                module, sample, str(path), input_names=["obs"], output_names=["targets"],
                dynamic_axes={"obs": {0: "batch"}, "targets": {0: "batch"}},
                opset_version=17, dynamo=False,
            )
            onnx.checker.check_model(str(path))
            session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            error = 0.0
            checks = [sample[:1], torch.cat((sample, sample[:1]))]
            if actions.stable_stance:
                modes = sample[:1].repeat(3, 1)
                modes[:, -COMMAND_DIM:] = 0.0
                modes[:2, -COMMAND_DIM] = 1.0
                modes[1, -COMMAND_DIM + BEAK_COMMAND] = -0.30
                modes[2, -COMMAND_DIM + TRANSPORT_MODE] = 1.0
                checks.append(modes)
            for inputs in checks:
                expected = module(inputs).numpy()
                actual = session.run(["targets"], {"obs": inputs.numpy()})[0]
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)
                if actions.stable_stance:
                    command = inputs[:, -COMMAND_DIM:]
                    closed = (command[:, BEAK_COMMAND] == 0) & (command[:, TRANSPORT_MODE] <= .5)
                    if np.any(actual[closed.numpy(), BEAK_AXIS] != 0.0):
                        raise RuntimeError("Exported stable stance actor does not close A5 exactly")
                error = max(error, float(np.max(np.abs(actual - expected))))
        os.replace(path, destination)
    finally:
        path.unlink(missing_ok=True)
    return error
