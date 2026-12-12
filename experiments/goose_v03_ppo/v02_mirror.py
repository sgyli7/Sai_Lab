"""R3 walking symmetry for the RSL-RL 5.4.2 actor-mean auxiliary loss."""

import numpy as np
import torch
from torch import nn

from .evaluate import RawTrace
from .gait_periodic_optimization import measured_mirror
from .plant import NativeWorld
from .policy import ActionMap, BEAK_AXIS, COMMAND_NAMES, FRAME_DIM, HISTORY, N_JOINTS, OBS_DIM


class WalkMirror(nn.Module):
    """Reflect unnormalized actor inputs and raw Gaussian means in their own units."""

    def __init__(self, spec, center, scale):
        super().__init__()
        native = NativeWorld("light")
        if tuple(spec.names) != tuple(native.spec.names):
            raise ValueError("Walking mirror requires the R3 drive's joint order")
        if not np.array_equal(spec.command_ranges, native.spec.command_ranges):
            raise ValueError("Walking mirror requires the R3 command bounds")
        (permutation, signs), _ = measured_mirror(native, RawTrace(native))
        center = torch.as_tensor(center).detach()
        scale = torch.as_tensor(scale, device=center.device, dtype=center.dtype).detach()
        if center.shape != (N_JOINTS,) or scale.shape != center.shape or not center.is_floating_point():
            raise ValueError("Expected 18 floating point action centers and scales")
        if not torch.isfinite(center).all() or not torch.isfinite(scale).all() or (scale < 0).any():
            raise ValueError("Invalid raw-to-radian action map")

        perm = torch.as_tensor(permutation, device=center.device, dtype=torch.long)
        sign = torch.as_tensor(signs, device=center.device, dtype=center.dtype)
        self.register_buffer("perm", perm)
        self.register_buffer("sign", sign)
        neutral = torch.as_tensor(spec.neutral, device=center.device, dtype=center.dtype)
        lower, upper = torch.as_tensor(spec.command_ranges, device=center.device, dtype=center.dtype).T
        self.position = ActionMap(lower, neutral, upper)
        if not torch.equal(neutral[perm] * sign, neutral):
            raise ValueError("Relative joint positions require a reflection-invariant neutral")

        # DirectTargets clamps raw to [-1,1] before its affine map. Equal paired
        # scales/centers make clipping commute even for unbounded Gaussian means.
        if not torch.allclose(center[perm] * sign, center) or not torch.equal(scale[perm], scale):
            raise ValueError("Raw action clipping requires reflection-paired centers and scales")
        op_lo = torch.maximum(lower, center - scale)
        op_hi = torch.minimum(upper, center + scale)
        reflected_a, reflected_b = sign * op_lo[perm], sign * op_hi[perm]
        if not (torch.allclose(torch.minimum(reflected_a, reflected_b), op_lo)
                and torch.allclose(torch.maximum(reflected_a, reflected_b), op_hi)):
            raise ValueError("Operating command interval is not closed under physical reflection")
        if center[BEAK_AXIS] != 0 or scale[BEAK_AXIS] != 0:
            raise ValueError("R3 walking requires the quiet-beak action map")

        cmd_signs = torch.ones(len(COMMAND_NAMES), device=center.device, dtype=center.dtype)
        for name in ("body_vy", "body_yaw_rate", "look_yaw", "neck_yaw", "head_roll", "object_y", "zone_y"):
            cmd_signs[COMMAND_NAMES.index(name)] = -1
        self.register_buffer("command_sign", cmd_signs)
        self.register_buffer("polar", center.new_tensor([1, -1, 1]))
        self.register_buffer("axial", center.new_tensor([-1, 1, -1]))

    def actions(self, raw):
        """Exact raw equivalent of reflect(center + scale * raw) for this map.

        The unused beak latent is reflected identically; its commanded angle
        remains zero. Preserving it makes the raw mapping an involution too.
        """
        if raw.shape[-1] != N_JOINTS:
            raise ValueError("Expected 18 raw actor means")
        return raw.index_select(-1, self.perm) * self.sign

    def observations(self, values):
        if values.shape[-1] != OBS_DIM + 2:
            raise ValueError("Expected unnormalized 266-D R3 actor observations")
        split = HISTORY * FRAME_DIM
        frames = values[..., :split].reshape(*values.shape[:-1], HISTORY, FRAME_DIM)
        gravity, gyro, pos, vel, prev = frames.split([3, 3, N_JOINTS, N_JOINTS, N_JOINTS], dim=-1)
        # History contains the official piecewise encoding of actually issued
        # absolute targets. Its asymmetric spans differ from the actor scale.
        reflected_prev = self.position.encode(self.actions(self.position(prev)))
        history = torch.cat((gravity * self.polar, gyro * self.axial, self.actions(pos),
                             self.actions(vel), reflected_prev), dim=-1)
        return torch.cat((history.flatten(-2), values[..., split:OBS_DIM] * self.command_sign,
                          -values[..., OBS_DIM:]), dim=-1)

    def forward(self, env, obs=None, actions=None):
        """RSL callback: originals first; privileged rows are unused by the actor."""
        aug_obs = aug_actions = None
        if obs is not None:
            # RSL calls this only after the real PPO and critic losses are formed.
            # Duplicate the unused privileged inputs to keep the TensorDict batch aligned.
            aug_obs = torch.cat((obs, obs), dim=0)
            aug_obs["actor"] = torch.cat((obs["actor"], self.observations(obs["actor"])), dim=0)
        if actions is not None:
            aug_actions = torch.cat((actions, self.actions(actions)), dim=0)
        return aug_obs, aug_actions


def symmetry_cfg(spec, *, action_units, center, scale):
    """Configuration for direct PPO construction (supply env via RSL or the caller)."""
    if action_units != "affine_raw":
        raise ValueError("Expected DirectTargets raw units: center + scale * clipped raw")
    return {"use_mirror_loss": True, "use_data_augmentation": False, "mirror_loss_coeff": 1.0,
            "data_augmentation_func": WalkMirror(spec, center, scale)}
