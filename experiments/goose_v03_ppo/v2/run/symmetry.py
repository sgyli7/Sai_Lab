"""Bilateral mirror symmetry for Goose V0.3R3 V2 running (266-D -> 18-D UnifiedTargets)."""

from __future__ import annotations

import mujoco as mj
import numpy as np
import torch
from torch import Tensor, nn

from ...plant import NativeWorld
from ...policy import BEAK_AXIS, COMMAND_DIM, COMMAND_NAMES, FRAME_DIM, HISTORY, N_JOINTS, OBS_DIM
from ..common.abi import CLOCK_DIM, EXPECTED_ORDER, UnifiedTargets, V2_OBS_DIM


def compute_mirror_layout(world: NativeWorld | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute and verify the 18-joint left-right reflection permutation and signs from MuJoCo axes."""
    native = NativeWorld("light") if world is None else world
    model = native.model
    data = mj.MjData(model)
    data.qpos[:] = native.spec.stand
    mj.mj_forward(model, data)

    names = native.spec.names
    if tuple(names) != EXPECTED_ORDER:
        raise ValueError(f"Expected official 18-joint order, got {names}")
    qadr = native.spec.qpos_adr
    joints = [int(np.flatnonzero(model.jnt_qposadr == q)[0]) for q in qadr]

    perm = np.arange(N_JOINTS, dtype=np.int64)
    for i, name in enumerate(names):
        if name.startswith(("left_", "right_")):
            side, part = name.split("_", 1)
            other = "right" if side == "left" else "left"
            perm[i] = names.index(f"{other}_{part}")

    # Reflecting across XZ plane (y -> -y) keeps polar X/Z? No:
    # Polar vector [x, y, z] -> [x, -y, z]; axial (rotation axis) -> [-ax, ay, -az].
    axial = np.array([-1.0, 1.0, -1.0], dtype=np.float64)
    dot = np.array(
        [float((data.xaxis[joints[src]] * axial) @ data.xaxis[joints[dst]]) for dst, src in enumerate(perm)],
        dtype=np.float64,
    )
    if np.any(np.abs(dot) < 0.999):
        raise RuntimeError(f"Joint axes are not XZ-plane mirror symmetric: {dot.tolist()}")
    sign = np.sign(dot).astype(np.float32)
    if not np.array_equal(perm[perm], np.arange(N_JOINTS)) or not np.array_equal(sign * sign[perm], np.ones(N_JOINTS)):
        raise RuntimeError("Computed joint reflection is not an exact involution")
    return perm, sign


class RunMirror(nn.Module):
    """Reflect unnormalized 266-D V2 actor observations and 18-D raw Gaussian outputs."""

    def __init__(self, action_map: UnifiedTargets) -> None:
        super().__init__()
        perm_np, sign_np = compute_mirror_layout()
        perm = torch.as_tensor(perm_np, dtype=torch.long)
        sign = torch.as_tensor(sign_np, dtype=torch.float32)
        self.register_buffer("perm", perm)
        self.register_buffer("sign", sign)
        self.position = action_map.position

        neutral = action_map.neutral.detach().cpu()
        center = action_map.center.detach().cpu()
        scale = action_map.scale.detach().cpu()
        lower = action_map.lower.detach().cpu()
        upper = action_map.upper.detach().cpu()

        if not torch.allclose(neutral[perm] * sign, neutral, atol=1e-6):
            raise ValueError("Neutral joint posture is not reflection-invariant")
        if not torch.allclose(center[perm] * sign, center, atol=1e-6):
            raise ValueError("UnifiedTargets center is not reflection-invariant")
        if not torch.allclose(scale[perm], scale, atol=1e-6):
            raise ValueError("UnifiedTargets scale is not left-right symmetric")

        op_lo = torch.maximum(lower, center - scale)
        op_hi = torch.minimum(upper, center + scale)
        ref_a = sign * op_lo[perm]
        ref_b = sign * op_hi[perm]
        if not (
            torch.allclose(torch.minimum(ref_a, ref_b), op_lo, atol=1e-6)
            and torch.allclose(torch.maximum(ref_a, ref_b), op_hi, atol=1e-6)
        ):
            raise ValueError("UnifiedTargets operating interval is not closed under reflection")
        if int(perm_np[BEAK_AXIS]) != BEAK_AXIS or float(sign_np[BEAK_AXIS]) != 1.0:
            raise ValueError("Beak axis must be self-paired with +1 sign")

        cmd_signs = torch.ones(COMMAND_DIM, dtype=torch.float32)
        for name in ("body_vy", "body_yaw_rate", "look_yaw", "neck_yaw", "head_roll", "object_y", "zone_y"):
            cmd_signs[COMMAND_NAMES.index(name)] = -1.0
        self.register_buffer("command_sign", cmd_signs)
        self.register_buffer("polar", torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32))
        self.register_buffer("axial", torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32))

    def actions(self, raw: Tensor) -> Tensor:
        """Mirror 18-D raw actor mean actions."""
        if raw.shape[-1] != N_JOINTS:
            raise ValueError(f"Expected {N_JOINTS}-D actions, got {raw.shape[-1]}")
        return raw.index_select(-1, self.perm) * self.sign

    def observations(self, obs_266: Tensor) -> Tensor:
        """Mirror unnormalized 266-D V2 actor observations (including +pi cyclic clock shift)."""
        if obs_266.shape[-1] != V2_OBS_DIM:
            raise ValueError(f"Expected {V2_OBS_DIM}-D observations, got {obs_266.shape[-1]}")
        hist_dim = HISTORY * FRAME_DIM
        frames = obs_266[..., :hist_dim].reshape(*obs_266.shape[:-1], HISTORY, FRAME_DIM)
        gravity, gyro, pos, vel, prev = frames.split([3, 3, N_JOINTS, N_JOINTS, N_JOINTS], dim=-1)
        # Previous target is encoded piecewise by ActionMap around neutral; decode -> reflect -> re-encode.
        reflected_prev = self.position.encode(self.actions(self.position(prev)))
        mirrored_frames = torch.cat(
            (
                gravity * self.polar,
                gyro * self.axial,
                self.actions(pos),
                self.actions(vel),
                reflected_prev,
            ),
            dim=-1,
        )
        mirrored_cmd = obs_266[..., hist_dim:OBS_DIM] * self.command_sign
        # Half-cycle shift phase -> phase + pi negates [sin(phase), cos(phase)].
        mirrored_clock = -obs_266[..., OBS_DIM : OBS_DIM + CLOCK_DIM]
        return torch.cat((mirrored_frames.flatten(-2), mirrored_cmd, mirrored_clock), dim=-1)

    def forward(self, env, obs=None, actions=None):
        """RSL-RL Symmetry callback returning [original, mirrored] batches."""
        aug_obs = aug_actions = None
        if obs is not None:
            aug_obs = torch.cat((obs, obs), dim=0)
            aug_obs["actor"] = torch.cat((obs["actor"], self.observations(obs["actor"])), dim=0)
        if actions is not None:
            aug_actions = torch.cat((actions, self.actions(actions)), dim=0)
        return aug_obs, aug_actions


def run_symmetry_cfg(action_map: UnifiedTargets, *, coeff: float = 1.0) -> dict:
    """Build RSL-RL 5.0.1 / 5.4.x symmetry config for RunTask."""
    mirror = RunMirror(action_map).to(action_map.neutral.device)
    return {
        "use_mirror_loss": True,
        "use_data_augmentation": False,
        "mirror_loss_coeff": float(coeff),
        "data_augmentation_func": mirror,
    }
