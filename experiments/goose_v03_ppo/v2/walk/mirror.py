"""Bilateral L/R mirror symmetry for Goose V0.3R3 V2 266-D -> 18-D UnifiedTargets."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ...policy import ActionMap, BEAK_AXIS, COMMAND_DIM, COMMAND_NAMES, FRAME_DIM, HISTORY, N_JOINTS, OBS_DIM
from ..common.abi import CLOCK_DIM, EXPECTED_ORDER, UnifiedTargets, V2_OBS_DIM

# Official 18-joint order: [0..5] upper, [6..11] right leg, [12..17] left leg.
PAIR_ORDER: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11)
PAIR_SIGNS: tuple[float, ...] = (
    -1.0, 1.0, 1.0, 1.0, -1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
)
_NEGATED_COMMAND_NAMES = (
    "body_vy",
    "body_yaw_rate",
    "look_yaw",
    "neck_yaw",
    "head_roll",
    "object_y",
    "zone_y",
)


class UnifiedWalkMirror(nn.Module):
    """Reflect 266-D V2 actor observations and 18-D raw Gaussian means for RSL-RL Symmetry."""

    def __init__(self, action_map: UnifiedTargets) -> None:
        super().__init__()
        if tuple(action_map.position.neutral.shape) != (N_JOINTS,):
            raise ValueError("Expected 18-joint UnifiedTargets")
        device = action_map.center.device
        dtype = action_map.center.dtype

        perm = torch.tensor(PAIR_ORDER, device=device, dtype=torch.long)
        sign = torch.tensor(PAIR_SIGNS, device=device, dtype=dtype)
        self.register_buffer("perm", perm)
        self.register_buffer("sign", sign)

        lower = action_map.lower.to(device=device, dtype=dtype)
        upper = action_map.upper.to(device=device, dtype=dtype)
        neutral = action_map.neutral.to(device=device, dtype=dtype)
        self.position = ActionMap(lower, neutral, upper)

        if not torch.allclose(neutral[perm] * sign, neutral, atol=1e-6):
            raise ValueError("Neutral target is not reflection invariant")
        if not torch.allclose(action_map.center[perm] * sign, action_map.center, atol=1e-6):
            raise ValueError("UnifiedTargets center is not reflection invariant")
        if not torch.allclose(action_map.scale[perm], action_map.scale, atol=1e-6):
            raise ValueError("UnifiedTargets scale is not reflection invariant")

        # Verify every non-beak operating interval [max(lo, center-scale), min(hi, center+scale)]
        # is strictly closed under reflection so raw clipping commutes with mirroring.
        op_lo = torch.maximum(lower, action_map.center - action_map.scale)
        op_hi = torch.minimum(upper, action_map.center + action_map.scale)
        ref_a = sign * op_lo[perm]
        ref_b = sign * op_hi[perm]
        non_beak = [i for i in range(N_JOINTS) if i != BEAK_AXIS]
        if not (
            torch.allclose(torch.minimum(ref_a, ref_b)[non_beak], op_lo[non_beak], atol=1e-6)
            and torch.allclose(torch.maximum(ref_a, ref_b)[non_beak], op_hi[non_beak], atol=1e-6)
        ):
            raise ValueError("Non-beak operating interval is not closed under reflection")

        cmd_signs = torch.ones(COMMAND_DIM, device=device, dtype=dtype)
        for name in _NEGATED_COMMAND_NAMES:
            cmd_signs[COMMAND_NAMES.index(name)] = -1.0
        self.register_buffer("command_sign", cmd_signs)
        self.register_buffer("polar", torch.tensor([1.0, -1.0, 1.0], device=device, dtype=dtype))
        self.register_buffer("axial", torch.tensor([-1.0, 1.0, -1.0], device=device, dtype=dtype))
        self.register_buffer(
            "priv_perm",
            torch.tensor([0, 1, 2, 3, 4, 5, 7, 6, 9, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], device=device, dtype=torch.long),
        )
        self.register_buffer(
            "priv_sign",
            torch.tensor(
                [1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0],
                device=device,
                dtype=dtype,
            ),
        )

    def mirror_joints(self, x: Tensor) -> Tensor:
        if x.shape[-1] != N_JOINTS:
            raise ValueError(f"Expected {N_JOINTS}-D joint tensor, got {x.shape[-1]}")
        return x.index_select(-1, self.perm) * self.sign

    def mirror_obs(self, obs: Tensor) -> Tensor:
        if obs.shape[-1] != V2_OBS_DIM:
            raise ValueError(f"Expected {V2_OBS_DIM}-D actor obs, got {obs.shape[-1]}")
        hist_dim = HISTORY * FRAME_DIM
        frames = obs[..., :hist_dim].reshape(*obs.shape[:-1], HISTORY, FRAME_DIM)
        gravity, gyro, q_rel, qd, prev = frames.split([3, 3, N_JOINTS, N_JOINTS, N_JOINTS], dim=-1)
        reflected_prev = self.position.encode(self.mirror_joints(self.position(prev)))
        mirrored_frames = torch.cat(
            (
                gravity * self.polar,
                gyro * self.axial,
                self.mirror_joints(q_rel),
                self.mirror_joints(qd),
                reflected_prev,
            ),
            dim=-1,
        )
        cmd = obs[..., hist_dim:OBS_DIM] * self.command_sign
        clock = -obs[..., OBS_DIM : OBS_DIM + CLOCK_DIM]
        return torch.cat((mirrored_frames.flatten(-2), cmd, clock), dim=-1)

    def mirror_obs_var(self, var: Tensor) -> Tensor:
        """Reflect observation variance vector (pure L/R index permutation; signs stay +1)."""
        if var.shape[-1] != V2_OBS_DIM:
            raise ValueError(f"Expected {V2_OBS_DIM}-D actor obs var, got {var.shape[-1]}")
        hist_dim = HISTORY * FRAME_DIM
        frames = var[..., :hist_dim].reshape(*var.shape[:-1], HISTORY, FRAME_DIM)
        gravity, gyro, q_rel, qd, prev = frames.split([3, 3, N_JOINTS, N_JOINTS, N_JOINTS], dim=-1)
        mirrored_frames = torch.cat(
            (
                gravity,
                gyro,
                q_rel.index_select(-1, self.perm),
                qd.index_select(-1, self.perm),
                prev.index_select(-1, self.perm),
            ),
            dim=-1,
        )
        return torch.cat((mirrored_frames.flatten(-2), var[..., hist_dim:]), dim=-1)

    def mirror_privileged(self, priv: Tensor) -> Tensor:
        """Reflect 20-D walk privileged observations across the sagittal plane."""
        if priv.shape[-1] != 20:
            raise ValueError(f"Expected 20-D privileged obs, got {priv.shape[-1]}")
        return priv.index_select(-1, self.priv_perm) * self.priv_sign

    def forward(self, env, obs=None, actions=None):
        """RSL-RL 5.0.1 & 5.4.x symmetry callback: originals first, mirrored second."""
        aug_obs = None
        aug_actions = None
        if obs is not None:
            aug_obs = torch.cat((obs, obs), dim=0)
            aug_obs["actor"] = torch.cat((obs["actor"], self.mirror_obs(obs["actor"])), dim=0)
            if "privileged" in obs.keys():
                aug_obs["privileged"] = torch.cat((obs["privileged"], self.mirror_privileged(obs["privileged"])), dim=0)
        if actions is not None:
            aug_actions = torch.cat((actions, self.mirror_joints(actions)), dim=0)
        return aug_obs, aug_actions


def walk_symmetry_cfg(
    action_map: UnifiedTargets,
    *,
    mirror_loss_coeff: float = 1.0,
    use_data_augmentation: bool = False,
) -> dict:
    """Build RSL-RL symmetry_cfg for UnifiedTargets(skill='walk')."""
    mirror = UnifiedWalkMirror(action_map).to(action_map.center.device)
    return {
        "use_mirror_loss": True,
        "use_data_augmentation": bool(use_data_augmentation),
        "mirror_loss_coeff": float(mirror_loss_coeff),
        "data_augmentation_func": mirror,
    }
