"""Reusable RSL-RL 5.0.1 GPU PPO loop for Goose V3 458-D perceptive policies."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np
import torch
from tensordict import TensorDict

from ...plant import write_json
from ...v2.common.ppo_loop import DeadPolicyError, DeadPolicyWatchdog
from ..abi import (
    V3_COMMAND_DIM,
    V3_COMMAND_SLICE,
    V3_EXTERO_AND_SCAN_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PROPRIO_DIM,
    V3_STAND_ROOT_ABOVE_FLOOR_M,
    V3UnifiedTargets,
    export_v3_onnx,
)

V3_STD_HARD_MIN = 0.015
V3_STD_HARD_MAX = 0.80
V3_PPO_ARCHS: tuple[str, ...] = ("mlp", "perceptive_conv2d", "foothold_conv2d")

# Fixed physical scaling for the 14-D V3 command slice obs[:, 256:270]:
#   (vx, vy, vyaw, target_com_height, neck_yaw, neck_pitch, neck_mid_pitch,
#    head_pitch, head_roll, beak, reserved_jump, mode_stand, mode_locomotion, mode_standup)
# All antisymmetric (mirror sign -1) channels have center == 0.0 to preserve XZ mirror equivariance.
V3_CMD_PHYS_CENTER: tuple[float, ...] = (
    0.0, 0.0, 0.0, 0.326,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
)
V3_CMD_PHYS_SCALE: tuple[float, ...] = (
    1.0, 0.50, 1.0, 0.10,
    0.45, 0.95, 0.42, 1.50, 0.35, 0.65,
    1.0, 1.0, 1.0, 1.0,
)
V3_CMD_SCALED_CLAMP = 4.0
V3_HEIGHT_CLAMP_M = 0.35
V3_HEIGHT_VOID_THRESH_M = -0.90

# High-resolution foothold perceptive encoder constants (V3FootholdPerceptiveActor)
V3_FOOTHOLD_CMD_CLAMP = 3.0
V3_FOOTHOLD_VALID_THRESH_M = -0.85
V3_FOOTHOLD_REL_H_CLAMP_M = 0.60
V3_FOOTHOLD_DIFF_CLAMP_M = 0.35


def _atomic_torch_save(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with staging.open("wb") as handle:
            torch.save(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    line = json.dumps(dict(row), allow_nan=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()


@dataclass(frozen=True)
class V3PPOConfig:
    total_updates: int = 1500
    horizon: int = 24
    seed: int = 17
    device: str = "cuda:0"
    skill: str = "standup"

    # Network architecture
    arch: str = "mlp"
    hidden_dims: tuple[int, ...] = (512, 384, 256)
    activation: str = "elu"
    obs_normalization: bool = True

    # Exploration & PPO hyperparameters
    init_std: float = 0.28
    min_std: float = 0.04
    max_std: float = 0.75
    entropy_coef_start: float = 0.006
    entropy_coef_end: float = 0.001
    desired_kl: float = 0.01
    schedule: str = "adaptive"
    learning_rate: float = 3e-4
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    max_micro_batch_size: int = 4096
    use_amp: bool = True
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    normalize_advantage_per_mini_batch: bool = False

    # Checkpointing, export & Watchdog
    checkpoint_interval: int = 50
    export_interval: int = 100
    best_warmup_updates: int = 100
    critic_warmup_updates: int = 0
    actor_scan_init_scale: float | None = None
    actor_scan_weight_decay: float = 0.0
    freeze_actor_extero: bool = False
    use_symmetry: bool = False
    symmetry_mirror_loss_coeff: float = 0.25
    use_dual_critic: bool = False
    dual_critic_reg_weight: float = 0.35
    teacher_ckpt_path: Path | str | None = None
    multi_teacher_ckpt_paths: tuple[str, ...] | None = None
    dagger_lane_weights: tuple[float, float, float, float] | None = None
    dagger_coef_start: float = 0.0
    dagger_coef_end: float = 0.0
    dagger_decay_updates: int = 350
    watchdog_enabled: bool = True
    watchdog_interval: int = 25
    watchdog_stall_updates: int = 200
    watchdog_near_zero_threshold: float = 1e-2
    watchdog_min_delta: float = 1e-3
    primary_metric_key: str = "primary_metric"

    def __post_init__(self) -> None:
        if isinstance(self.teacher_ckpt_path, Path):
            object.__setattr__(self, "teacher_ckpt_path", str(self.teacher_ckpt_path))
        if self.multi_teacher_ckpt_paths is not None:
            norm_paths = tuple(str(p) for p in self.multi_teacher_ckpt_paths)
            if len(norm_paths) != 4 or any(not p.strip() for p in norm_paths):
                raise ValueError(
                    f"multi_teacher_ckpt_paths must contain 4 non-empty paths, got {self.multi_teacher_ckpt_paths!r}"
                )
            object.__setattr__(self, "multi_teacher_ckpt_paths", norm_paths)
        if self.dagger_lane_weights is not None:
            dlw = tuple(float(x) for x in self.dagger_lane_weights)
            if len(dlw) != 4 or any((not math.isfinite(x)) or x < 0.0 for x in dlw) or sum(dlw) <= 0.0:
                raise ValueError(
                    f"dagger_lane_weights must be 4 finite non-negative floats with sum > 0, got {self.dagger_lane_weights!r}"
                )
            object.__setattr__(self, "dagger_lane_weights", dlw)
        if self.arch not in V3_PPO_ARCHS:
            raise ValueError(f"Unknown V3 PPO arch {self.arch!r}; expected one of {V3_PPO_ARCHS}")
        if not self.hidden_dims or any(int(h) < 1 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must be a non-empty sequence of positive ints, got {self.hidden_dims!r}")
        if self.total_updates < 1 or self.horizon < 1:
            raise ValueError("total_updates and horizon must be positive")
        if self.min_std < V3_STD_HARD_MIN or self.max_std > V3_STD_HARD_MAX or self.min_std > self.max_std:
            raise ValueError(
                f"Action std bounds [{self.min_std}, {self.max_std}] must stay inside [{V3_STD_HARD_MIN}, {V3_STD_HARD_MAX}]"
            )
        if not (self.min_std <= self.init_std <= self.max_std):
            raise ValueError(f"init_std={self.init_std} must lie inside [{self.min_std}, {self.max_std}]")
        if self.entropy_coef_start <= 0.0 or self.entropy_coef_end <= 0.0:
            raise ValueError("entropy_coef_start and entropy_coef_end must remain strictly positive")
        if self.desired_kl <= 0.0:
            raise ValueError("desired_kl must be positive")
        if self.watchdog_interval < 1 or self.watchdog_stall_updates < self.watchdog_interval:
            raise ValueError("watchdog_stall_updates must be >= watchdog_interval >= 1")
        if self.critic_warmup_updates < 0:
            raise ValueError("critic_warmup_updates must be >= 0")
        if self.actor_scan_init_scale is not None and self.actor_scan_init_scale < 0.0:
            raise ValueError("actor_scan_init_scale must be >= 0.0 or None")
        if self.actor_scan_weight_decay < 0.0:
            raise ValueError("actor_scan_weight_decay must be >= 0.0")
        if self.symmetry_mirror_loss_coeff < 0.0:
            raise ValueError("symmetry_mirror_loss_coeff must be >= 0.0")
        if self.dual_critic_reg_weight < 0.0:
            raise ValueError("dual_critic_reg_weight must be >= 0.0")
        if self.dagger_coef_start < 0.0 or self.dagger_coef_end < 0.0:
            raise ValueError("dagger_coef_start and dagger_coef_end must be >= 0.0")
        if self.num_mini_batches < 1:
            raise ValueError("num_mini_batches must be >= 1")
        if self.max_micro_batch_size < 0:
            raise ValueError("max_micro_batch_size must be >= 0")
        if self.dagger_decay_updates < 1:
            raise ValueError("dagger_decay_updates must be >= 1")


def enforce_v3_clamped_std(ppo: Any, min_std: float = V3_STD_HARD_MIN, max_std: float = V3_STD_HARD_MAX) -> None:
    """Guarantee actor std remains learnable (requires_grad=True) and clamped in [min_std, max_std]."""
    if min_std < V3_STD_HARD_MIN or max_std > V3_STD_HARD_MAX or min_std > max_std:
        raise ValueError(f"Requested std bounds [{min_std}, {max_std}] violate [{V3_STD_HARD_MIN}, {V3_STD_HARD_MAX}]")
    dist = ppo.actor.distribution
    if hasattr(dist, "log_std_param"):
        param = dist.log_std_param
        is_log = True
    elif hasattr(dist, "std_param"):
        param = dist.std_param
        is_log = False
    else:
        raise RuntimeError("Actor distribution has neither log_std_param nor std_param")

    param.requires_grad_(True)
    lo = math.log(min_std) if is_log else float(min_std)
    hi = math.log(max_std) if is_log else float(max_std)

    @torch.no_grad()
    def _clamp(_optimizer=None, _args=None, _kwargs=None) -> None:
        param.clamp_(lo, hi)

    _clamp()
    ppo.optimizer.register_step_post_hook(_clamp)


def current_v3_actor_std(ppo: Any) -> torch.Tensor:
    dist = ppo.actor.distribution
    if hasattr(dist, "log_std_param"):
        return dist.log_std_param.detach().exp()
    return dist.std_param.detach()


def reset_v3_actor_std(ppo: Any, std_val: float) -> None:
    dist = ppo.actor.distribution
    with torch.no_grad():
        if hasattr(dist, "log_std_param"):
            dist.log_std_param.fill_(math.log(float(std_val)))
        elif hasattr(dist, "std_param"):
            dist.std_param.fill_(float(std_val))
        else:
            raise RuntimeError("Actor distribution has neither log_std_param nor std_param")


class _TorchV3PerceptiveConvActor(torch.nn.Module):
    """Exportable pure-tensor deterministic wrapper for V3PerceptiveConvActor (ONNX opset-17 native)."""

    def __init__(self, model: "V3PerceptiveConvActor") -> None:
        super().__init__()
        if model.priv_dim != 0:
            raise ValueError("as_jit() is only supported for actor models without privileged observation groups")
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.register_buffer("cmd_center", model.cmd_center.detach().clone())
        self.register_buffer("cmd_inv_scale", model.cmd_inv_scale.detach().clone())
        self.proprio_cmd_encoder = copy.deepcopy(model.proprio_cmd_encoder)
        self.conv_encoder = copy.deepcopy(model.conv_encoder)
        self.extero_proj = copy.deepcopy(model.extero_proj)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proprio = self.obs_normalizer(x[:, :V3_PROPRIO_DIM])
        cmd_scaled = torch.clamp(
            (x[:, V3_COMMAND_SLICE] - self.cmd_center) * self.cmd_inv_scale,
            -V3_CMD_SCALED_CLAMP,
            V3_CMD_SCALED_CLAMP,
        )
        proprio_cmd_feat = self.proprio_cmd_encoder(torch.cat((proprio, cmd_scaled), dim=-1))
        extero_valid = torch.clamp(x[:, V3_EXTERO_VALID_SLICE], 0.0, 1.0)
        scan = x[:, V3_HEIGHT_SCAN_SLICE].reshape(-1, 1, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        ch0 = torch.clamp(scan, -V3_HEIGHT_CLAMP_M, V3_HEIGHT_CLAMP_M) * (1.0 / V3_HEIGHT_CLAMP_M)
        ch1 = (scan > V3_HEIGHT_VOID_THRESH_M).to(scan.dtype)
        hmap = torch.cat((ch0, ch1), dim=1)
        h = proprio_cmd_feat + extero_valid * self.extero_proj(self.conv_encoder(hmap))
        return self.deterministic_output(self.mlp(h))

    @torch.jit.export
    def reset(self) -> None:
        pass


class V3PerceptiveConvActor(torch.nn.Module):
    """Perceptive Conv2d + zero-init extero-gated residual actor/critic for frozen 458-D V3 ABI.

    Design invariants:
      1. Running EmpiricalNormalization applies ONLY to proprio obs[:, :256] (and privileged critic obs if present).
      2. Command slice obs[:, 256:270] uses fixed physical scaling (zero running-normalizer saturation on rare cmds).
      3. Height scan obs[:, 271:458] -> [B, 2, 17, 11]:
           ch0 = clamp(scan, -0.35, 0.35) / 0.35 (void-shock proof)
           ch1 = (scan > -0.90).float()           (explicit valid/void mask)
      4. Compact 2-layer Conv2d (2 -> 16 -> 32, k=3, s=2, p=1, ELU) + AvgPool2d((3, 2), stride=(2, 1))
         [bit-exact equivalent of AdaptiveAvgPool2d((2, 2)) on (5, 3) with native ONNX opset-17 export]
         + Linear(128, 64) + ELU, fused via extero_valid-gated zero-initialized residual:
           h = proprio_cmd_feat + extero_valid * extero_proj(conv_feat)
         Guarantees Perceptive == Blind at update 0 and isolates Conv2d/extero_proj from blind_dropout gradients.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 384, 256),
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from rsl_rl.modules import EmpiricalNormalization, MLP
        from rsl_rl.utils import resolve_callable, resolve_nn_activation

        active_groups = list(obs_groups[obs_set])
        if "actor" not in active_groups:
            raise ValueError(f"V3PerceptiveConvActor requires 'actor' in obs_groups[{obs_set!r}], got {active_groups}")
        if int(obs["actor"].shape[-1]) != V3_OBS_DIM:
            raise ValueError(f"Expected {V3_OBS_DIM}-D actor obs, got {tuple(obs['actor'].shape)}")
        for g in active_groups:
            if len(obs[g].shape) != 2:
                raise ValueError(f"Expected 2-D obs tensor for {g!r}, got {tuple(obs[g].shape)}")

        self.obs_groups = active_groups
        self.priv_groups = [g for g in active_groups if g != "actor"]
        self.priv_dim = sum(int(obs[g].shape[-1]) for g in self.priv_groups)
        self.obs_dim = V3_OBS_DIM + self.priv_dim
        self.obs_normalization = bool(obs_normalization)

        if self.obs_normalization:
            self.obs_normalizer: torch.nn.Module = EmpiricalNormalization(V3_PROPRIO_DIM)
            self.priv_normalizer: torch.nn.Module = (
                EmpiricalNormalization(self.priv_dim) if self.priv_dim > 0 else torch.nn.Identity()
            )
        else:
            self.obs_normalizer = torch.nn.Identity()
            self.priv_normalizer = torch.nn.Identity()

        self.register_buffer("cmd_center", torch.tensor(V3_CMD_PHYS_CENTER, dtype=torch.float32))
        self.register_buffer("cmd_inv_scale", torch.tensor([1.0 / s for s in V3_CMD_PHYS_SCALE], dtype=torch.float32))

        dims = [int(h) for h in hidden_dims]
        if not dims:
            raise ValueError("hidden_dims must be non-empty")
        self.stem_dim = dims[0]

        if distribution_cfg is not None:
            dist_cfg_local = dict(distribution_cfg)
            dist_class = resolve_callable(dist_cfg_local.pop("class_name"))
            self.distribution = dist_class(output_dim, **dist_cfg_local)
            mlp_output_dim = int(self.distribution.input_dim)
        else:
            self.distribution = None
            mlp_output_dim = int(output_dim)

        proprio_cmd_in = V3_PROPRIO_DIM + V3_COMMAND_DIM + self.priv_dim
        self.proprio_cmd_encoder = torch.nn.Sequential(
            torch.nn.Linear(proprio_cmd_in, self.stem_dim),
            resolve_nn_activation(activation),
        )
        self.conv_encoder = torch.nn.Sequential(
            torch.nn.Conv2d(2, 16, kernel_size=3, stride=2, padding=1),
            torch.nn.ELU(),
            torch.nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            torch.nn.ELU(),
            torch.nn.AvgPool2d(kernel_size=(3, 2), stride=(2, 1)),
            torch.nn.Flatten(start_dim=1),
            torch.nn.Linear(32 * 2 * 2, 64),
            torch.nn.ELU(),
        )
        self.extero_proj = torch.nn.Linear(64, self.stem_dim)
        torch.nn.init.zeros_(self.extero_proj.weight)
        torch.nn.init.zeros_(self.extero_proj.bias)

        if len(dims) > 1:
            self.mlp: torch.nn.Module = MLP(self.stem_dim, mlp_output_dim, dims[1:], activation)
            if self.distribution is not None:
                self.distribution.init_mlp_weights(self.mlp)
        else:
            self.mlp = torch.nn.Sequential(torch.nn.Linear(self.stem_dim, mlp_output_dim))

    def encode_tensor(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor | None = None) -> torch.Tensor:
        proprio = self.obs_normalizer(actor_obs[:, :V3_PROPRIO_DIM])
        cmd_scaled = torch.clamp(
            (actor_obs[:, V3_COMMAND_SLICE] - self.cmd_center) * self.cmd_inv_scale,
            -V3_CMD_SCALED_CLAMP,
            V3_CMD_SCALED_CLAMP,
        )
        if priv_obs is not None:
            priv_norm = self.priv_normalizer(priv_obs)
            proprio_cmd = torch.cat((proprio, cmd_scaled, priv_norm), dim=-1)
        else:
            proprio_cmd = torch.cat((proprio, cmd_scaled), dim=-1)
        proprio_cmd_feat = self.proprio_cmd_encoder(proprio_cmd)

        extero_valid = torch.clamp(actor_obs[:, V3_EXTERO_VALID_SLICE], 0.0, 1.0)
        scan = actor_obs[:, V3_HEIGHT_SCAN_SLICE].reshape(-1, 1, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        ch0 = torch.clamp(scan, -V3_HEIGHT_CLAMP_M, V3_HEIGHT_CLAMP_M) * (1.0 / V3_HEIGHT_CLAMP_M)
        ch1 = (scan > V3_HEIGHT_VOID_THRESH_M).to(scan.dtype)
        hmap = torch.cat((ch0, ch1), dim=1)
        conv_feat = self.conv_encoder(hmap)
        return proprio_cmd_feat + extero_valid * self.extero_proj(conv_feat)

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: Any = None,
    ) -> torch.Tensor:
        del masks, hidden_state
        actor_obs = obs["actor"]
        priv_obs = torch.cat([obs[g] for g in self.priv_groups], dim=-1) if self.priv_dim > 0 else None
        return self.encode_tensor(actor_obs, priv_obs)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: Any = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        from rsl_rl.utils import unpad_trajectories

        if masks is not None and not self.is_recurrent:
            obs = unpad_trajectories(obs, masks)
        latent = self.get_latent(obs, masks, hidden_state)
        mlp_output = self.mlp(latent)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            self.obs_normalizer.update(obs["actor"][:, :V3_PROPRIO_DIM])
            if self.priv_dim > 0:
                priv = torch.cat([obs[g] for g in self.priv_groups], dim=-1)
                self.priv_normalizer.update(priv)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: Any = None) -> None:
        del dones, hidden_state

    def get_hidden_state(self) -> Any:
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        del dones

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(
        self,
        old_params: tuple[torch.Tensor, ...],
        new_params: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return self.distribution.kl_divergence(old_params, new_params)

    def as_jit(self) -> torch.nn.Module:
        return _TorchV3PerceptiveConvActor(self)


def _extract_foothold_geo_features(scan: torch.Tensor) -> torch.Tensor:
    """Compute 4-channel underfoot-debiased geometry tensor [B, 4, 17, 11] using pure opset-17 ONNX ops."""
    valid = (scan > V3_FOOTHOLD_VALID_THRESH_M).to(scan.dtype)
    foot_patch = scan[:, :, 3:6, 4:7]
    foot_valid = valid[:, :, 3:6, 4:7]
    h_ref = (foot_patch * foot_valid).sum(dim=(2, 3), keepdim=True) / foot_valid.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    ch0 = torch.clamp(scan - h_ref, -V3_FOOTHOLD_REL_H_CLAMP_M, V3_FOOTHOLD_REL_H_CLAMP_M) * (1.0 / V3_FOOTHOLD_REL_H_CLAMP_M) * valid

    # Forward & lateral finite differences via tail-slice concatenation (avoids replicate Pad for Rust ort parity).
    scan_next_x = torch.cat((scan[:, :, 1:, :], scan[:, :, -1:, :]), dim=2)
    valid_next_x = torch.cat((valid[:, :, 1:, :], valid[:, :, -1:, :]), dim=2)
    dh_dx = (scan_next_x - scan) * valid * valid_next_x
    ch1 = torch.clamp(dh_dx, -V3_FOOTHOLD_DIFF_CLAMP_M, V3_FOOTHOLD_DIFF_CLAMP_M) * (1.0 / V3_FOOTHOLD_DIFF_CLAMP_M)

    scan_next_y = torch.cat((scan[:, :, :, 1:], scan[:, :, :, -1:]), dim=3)
    valid_next_y = torch.cat((valid[:, :, :, 1:], valid[:, :, :, -1:]), dim=3)
    dh_dy = (scan_next_y - scan) * valid * valid_next_y
    ch2 = torch.clamp(dh_dy, -V3_FOOTHOLD_DIFF_CLAMP_M, V3_FOOTHOLD_DIFF_CLAMP_M) * (1.0 / V3_FOOTHOLD_DIFF_CLAMP_M)

    ch3 = valid
    return torch.cat((ch0, ch1, ch2, ch3), dim=1)


class _TorchV3FootholdPerceptiveActor(torch.nn.Module):
    """Exportable pure-tensor deterministic wrapper for V3FootholdPerceptiveActor (ONNX opset-17 native)."""

    def __init__(self, model: "V3FootholdPerceptiveActor") -> None:
        super().__init__()
        if model.priv_dim != 0:
            raise ValueError("as_jit() is only supported for actor models without privileged observation groups")
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.register_buffer("cmd_center", model.cmd_center.detach().clone())
        self.register_buffer("cmd_inv_scale", model.cmd_inv_scale.detach().clone())
        self.proprio_cmd_encoder = copy.deepcopy(model.proprio_cmd_encoder)
        self.geo_stem = copy.deepcopy(model.geo_stem)
        self.near_branch = copy.deepcopy(model.near_branch)
        self.far_branch = copy.deepcopy(model.far_branch)
        self.extero_proj = copy.deepcopy(model.extero_proj)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proprio = self.obs_normalizer(x[:, :V3_PROPRIO_DIM])
        cmd_scaled = torch.clamp(
            (x[:, V3_COMMAND_SLICE] - self.cmd_center) * self.cmd_inv_scale,
            -V3_FOOTHOLD_CMD_CLAMP,
            V3_FOOTHOLD_CMD_CLAMP,
        )
        extero_valid = torch.clamp(x[:, V3_EXTERO_VALID_SLICE], 0.0, 1.0)
        proprio_cmd_feat = self.proprio_cmd_encoder(torch.cat((proprio, cmd_scaled, extero_valid), dim=-1))

        scan = x[:, V3_HEIGHT_SCAN_SLICE].reshape(-1, 1, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        geo = _extract_foothold_geo_features(scan)
        feat = self.geo_stem(geo)
        near_feat = self.near_branch(feat[:, :, 2:12, 2:9])
        far_feat = self.far_branch(feat)
        geo_feat = torch.cat((near_feat, far_feat), dim=1)
        h = proprio_cmd_feat + extero_valid * self.extero_proj(geo_feat)
        return self.deterministic_output(self.mlp(h))

    @torch.jit.export
    def reset(self) -> None:
        pass


class V3FootholdPerceptiveActor(torch.nn.Module):
    """High-resolution foothold-preserving perceptive actor/critic for frozen 458-D V3 ABI.

    Preserves 10 cm riser/gap/curb geometry via:
      1. 256-D proprio-only EmpiricalNormalization + fixed command scaling (clamped [-3, 3]) + explicit extero_valid flag.
      2. Underfoot 3x3 local baseline de-biasing + forward/lateral terrain gradients [ch0=rel_h, ch1=dh_dx, ch2=dh_dy, ch3=valid].
      3. Resolution-preserving stride-1 stem (4->24->32) feeding dual spatial branches:
           - Near-field ego foothold branch: feat[:, :, 2:12, 2:9] (10x7) -> Conv(32->16, s=2) -> Linear(320, 96)
           - Far-field horizon branch: feat (17x11) -> Conv(32->16, s=2) -> AvgPool((3,2), (3,2)) -> Linear(144, 32)
      4. Non-zero orthogonal(gain=0.10) extero_proj fusion gated by extero_valid (immediate gradient flow, zero blind leak).
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 384, 256),
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from rsl_rl.modules import EmpiricalNormalization, MLP
        from rsl_rl.utils import resolve_callable, resolve_nn_activation

        active_groups = list(obs_groups[obs_set])
        if "actor" not in active_groups:
            raise ValueError(f"V3FootholdPerceptiveActor requires 'actor' in obs_groups[{obs_set!r}], got {active_groups}")
        if int(obs["actor"].shape[-1]) != V3_OBS_DIM:
            raise ValueError(f"Expected {V3_OBS_DIM}-D actor obs, got {tuple(obs['actor'].shape)}")
        for g in active_groups:
            if len(obs[g].shape) != 2:
                raise ValueError(f"Expected 2-D obs tensor for {g!r}, got {tuple(obs[g].shape)}")

        self.obs_groups = active_groups
        self.priv_groups = [g for g in active_groups if g != "actor"]
        self.priv_dim = sum(int(obs[g].shape[-1]) for g in self.priv_groups)
        self.obs_dim = V3_OBS_DIM + self.priv_dim
        self.obs_normalization = bool(obs_normalization)

        if self.obs_normalization:
            self.obs_normalizer: torch.nn.Module = EmpiricalNormalization(V3_PROPRIO_DIM)
            self.priv_normalizer: torch.nn.Module = (
                EmpiricalNormalization(self.priv_dim) if self.priv_dim > 0 else torch.nn.Identity()
            )
        else:
            self.obs_normalizer = torch.nn.Identity()
            self.priv_normalizer = torch.nn.Identity()

        self.register_buffer("cmd_center", torch.tensor(V3_CMD_PHYS_CENTER, dtype=torch.float32))
        self.register_buffer("cmd_inv_scale", torch.tensor([1.0 / s for s in V3_CMD_PHYS_SCALE], dtype=torch.float32))

        dims = [int(h) for h in hidden_dims]
        if not dims:
            raise ValueError("hidden_dims must be non-empty")
        self.stem_dim = dims[0]

        if distribution_cfg is not None:
            dist_cfg_local = dict(distribution_cfg)
            dist_class = resolve_callable(dist_cfg_local.pop("class_name"))
            self.distribution = dist_class(output_dim, **dist_cfg_local)
            mlp_output_dim = int(self.distribution.input_dim)
        else:
            self.distribution = None
            mlp_output_dim = int(output_dim)

        proprio_cmd_in = V3_PROPRIO_DIM + V3_COMMAND_DIM + 1 + self.priv_dim
        self.proprio_cmd_encoder = torch.nn.Sequential(
            torch.nn.Linear(proprio_cmd_in, self.stem_dim),
            resolve_nn_activation(activation),
        )
        self.geo_stem = torch.nn.Sequential(
            torch.nn.Conv2d(4, 24, kernel_size=3, stride=1, padding=1),
            torch.nn.ELU(),
            torch.nn.Conv2d(24, 32, kernel_size=3, stride=1, padding=1),
            torch.nn.ELU(),
        )
        # Near-field slice [B, 32, 10, 7] -> Conv(32->16, k=3, s=2, p=1) -> [B, 16, 5, 4] = 320 -> 96
        self.near_branch = torch.nn.Sequential(
            torch.nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1),
            torch.nn.ELU(),
            torch.nn.Flatten(start_dim=1),
            torch.nn.Linear(16 * 5 * 4, 96),
            torch.nn.ELU(),
        )
        # Far-field [B, 32, 17, 11] -> Conv(32->16, k=3, s=2, p=1) -> [B, 16, 9, 6] -> AvgPool((3,2),(3,2)) -> [B, 16, 3, 3] = 144 -> 32
        self.far_branch = torch.nn.Sequential(
            torch.nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1),
            torch.nn.ELU(),
            torch.nn.AvgPool2d(kernel_size=(3, 2), stride=(3, 2)),
            torch.nn.Flatten(start_dim=1),
            torch.nn.Linear(16 * 3 * 3, 32),
            torch.nn.ELU(),
        )
        self.extero_proj = torch.nn.Linear(96 + 32, self.stem_dim)
        torch.nn.init.orthogonal_(self.extero_proj.weight, gain=0.10)
        torch.nn.init.zeros_(self.extero_proj.bias)

        if len(dims) > 1:
            self.mlp: torch.nn.Module = MLP(self.stem_dim, mlp_output_dim, dims[1:], activation)
            if self.distribution is not None:
                self.distribution.init_mlp_weights(self.mlp)
        else:
            self.mlp = torch.nn.Sequential(torch.nn.Linear(self.stem_dim, mlp_output_dim))

    def encode_tensor(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor | None = None) -> torch.Tensor:
        proprio = self.obs_normalizer(actor_obs[:, :V3_PROPRIO_DIM])
        cmd_scaled = torch.clamp(
            (actor_obs[:, V3_COMMAND_SLICE] - self.cmd_center) * self.cmd_inv_scale,
            -V3_FOOTHOLD_CMD_CLAMP,
            V3_FOOTHOLD_CMD_CLAMP,
        )
        extero_valid = torch.clamp(actor_obs[:, V3_EXTERO_VALID_SLICE], 0.0, 1.0)
        if priv_obs is not None:
            priv_norm = self.priv_normalizer(priv_obs)
            proprio_cmd = torch.cat((proprio, cmd_scaled, extero_valid, priv_norm), dim=-1)
        else:
            proprio_cmd = torch.cat((proprio, cmd_scaled, extero_valid), dim=-1)
        proprio_cmd_feat = self.proprio_cmd_encoder(proprio_cmd)

        scan = actor_obs[:, V3_HEIGHT_SCAN_SLICE].reshape(-1, 1, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        geo = _extract_foothold_geo_features(scan)
        feat = self.geo_stem(geo)
        near_feat = self.near_branch(feat[:, :, 2:12, 2:9])
        far_feat = self.far_branch(feat)
        geo_feat = torch.cat((near_feat, far_feat), dim=1)
        return proprio_cmd_feat + extero_valid * self.extero_proj(geo_feat)

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: Any = None,
    ) -> torch.Tensor:
        del masks, hidden_state
        actor_obs = obs["actor"]
        priv_obs = torch.cat([obs[g] for g in self.priv_groups], dim=-1) if self.priv_dim > 0 else None
        return self.encode_tensor(actor_obs, priv_obs)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: Any = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        from rsl_rl.utils import unpad_trajectories

        if masks is not None and not self.is_recurrent:
            obs = unpad_trajectories(obs, masks)
        latent = self.get_latent(obs, masks, hidden_state)
        mlp_output = self.mlp(latent)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            self.obs_normalizer.update(obs["actor"][:, :V3_PROPRIO_DIM])
            if self.priv_dim > 0:
                priv = torch.cat([obs[g] for g in self.priv_groups], dim=-1)
                self.priv_normalizer.update(priv)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: Any = None) -> None:
        del dones, hidden_state

    def get_hidden_state(self) -> Any:
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        del dones

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(
        self,
        old_params: tuple[torch.Tensor, ...],
        new_params: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return self.distribution.kl_divergence(old_params, new_params)

    def as_jit(self) -> torch.nn.Module:
        return _TorchV3FootholdPerceptiveActor(self)


def _first_actor_input_linear(ppo: Any) -> torch.nn.Linear | None:
    mlp = getattr(ppo.actor, "mlp", ppo.actor)
    for mod in mlp.modules():
        if isinstance(mod, torch.nn.Linear) and int(mod.in_features) == V3_OBS_DIM:
            return mod
    return None


def _apply_actor_extero_ops(
    ppo: Any,
    *,
    scale: float | None = None,
    freeze: bool = False,
    weight_decay: float = 0.0,
) -> None:
    if isinstance(ppo.actor, V3FootholdPerceptiveActor):
        with torch.no_grad():
            if scale is not None:
                ppo.actor.extero_proj.weight.mul_(float(scale))
                ppo.actor.extero_proj.bias.mul_(float(scale))
            # Strictly skip actor_scan_weight_decay on V3FootholdPerceptiveActor to prevent blind collapse!
            if freeze:
                ppo.actor.extero_proj.weight.zero_()
                ppo.actor.extero_proj.bias.zero_()
        return
    if isinstance(ppo.actor, V3PerceptiveConvActor):
        with torch.no_grad():
            if scale is not None:
                ppo.actor.extero_proj.weight.mul_(float(scale))
                ppo.actor.extero_proj.bias.mul_(float(scale))
            if weight_decay > 0.0 and not freeze:
                ppo.actor.extero_proj.weight.mul_(max(0.0, 1.0 - float(weight_decay)))
            if freeze:
                ppo.actor.extero_proj.weight.zero_()
                ppo.actor.extero_proj.bias.zero_()
        return
    first_linear = _first_actor_input_linear(ppo)
    if first_linear is None:
        raise RuntimeError(f"Could not locate {V3_OBS_DIM}-D input Linear layer on actor")
    with torch.no_grad():
        if scale is not None:
            first_linear.weight[:, V3_HEIGHT_SCAN_SLICE].mul_(float(scale))
        if weight_decay > 0.0 and not freeze:
            first_linear.weight[:, V3_HEIGHT_SCAN_SLICE].mul_(max(0.0, 1.0 - float(weight_decay)))
        if freeze:
            first_linear.weight[:, V3_EXTERO_AND_SCAN_SLICE].zero_()


def _is_perceptive_conv_to_foothold_transfer(actor: torch.nn.Module, src_actor_sd: Mapping[str, Any]) -> bool:
    if not isinstance(actor, V3FootholdPerceptiveActor):
        return False
    if "conv_encoder.0.weight" not in src_actor_sd or "proprio_cmd_encoder.0.weight" not in src_actor_sd:
        return False
    w_src = src_actor_sd["proprio_cmd_encoder.0.weight"]
    expected_shape = (int(actor.stem_dim), V3_PROPRIO_DIM + V3_COMMAND_DIM)
    return isinstance(w_src, torch.Tensor) and tuple(w_src.shape) == expected_shape


def _transfer_perceptive_conv_to_foothold(
    ppo: Any,
    src_actor_sd: Mapping[str, Any],
    src_critic_sd: Mapping[str, Any] | None = None,
    *,
    extero_proj_gain: float = 0.30,
) -> None:
    """Warm-start V3FootholdPerceptiveActor proprio/cmd/MLP backbone from a V3PerceptiveConvActor checkpoint."""
    actor: V3FootholdPerceptiveActor = ppo.actor
    cur_actor_sd = actor.state_dict()
    copied_keys: list[str] = []

    for k, dst_t in list(cur_actor_sd.items()):
        if k == "proprio_cmd_encoder.0.weight":
            w_new = dst_t.clone()
            w_src = src_actor_sd[k].to(device=dst_t.device, dtype=dst_t.dtype)
            in_src = int(w_src.shape[1])
            w_new[:, :in_src].copy_(w_src)
            if w_new.shape[1] > in_src:
                w_new[:, in_src:].zero_()
            cur_actor_sd[k] = w_new
            copied_keys.append(k)
        elif (
            k.startswith("obs_normalizer.")
            or k in ("cmd_center", "cmd_inv_scale", "proprio_cmd_encoder.0.bias")
            or k.startswith("mlp.")
        ):
            src_t = src_actor_sd.get(k)
            if isinstance(src_t, torch.Tensor) and tuple(src_t.shape) == tuple(dst_t.shape):
                cur_actor_sd[k] = src_t.to(device=dst_t.device, dtype=dst_t.dtype).clone()
                copied_keys.append(k)

    actor.load_state_dict(cur_actor_sd, strict=True)
    # Keep geo_stem / near_branch / far_branch freshly initialized; use small non-zero orthogonal extero_proj
    # so Update-1 flat output stays < 0.08 rad from source while visual branches receive immediate gradients.
    with torch.no_grad():
        torch.nn.init.orthogonal_(actor.extero_proj.weight, gain=float(extero_proj_gain))
        actor.extero_proj.bias.zero_()

    critic_norm_copied = False
    critic_norm = getattr(ppo.critic, "obs_normalizer", None)
    if isinstance(critic_norm, torch.nn.Module):
        norm_src_sd = src_critic_sd if (isinstance(src_critic_sd, Mapping) and any(k.startswith("obs_normalizer.") for k in src_critic_sd)) else src_actor_sd
        cur_cn = critic_norm.state_dict()
        updated_cn = False
        for k, dst_t in list(cur_cn.items()):
            src_t = norm_src_sd.get(f"obs_normalizer.{k}")
            if isinstance(src_t, torch.Tensor) and tuple(src_t.shape) == tuple(dst_t.shape):
                cur_cn[k] = src_t.to(device=dst_t.device, dtype=dst_t.dtype).clone()
                updated_cn = True
        if updated_cn:
            critic_norm.load_state_dict(cur_cn, strict=True)
            critic_norm_copied = True

    print(
        f"[LOAD-V3-WEIGHTS] Cross-arch proprio warm-start: V3PerceptiveConvActor -> V3FootholdPerceptiveActor "
        f"(copied {len(copied_keys)} actor tensors, extero_proj orth gain={extero_proj_gain:.2f}, "
        f"critic_obs_norm={critic_norm_copied})",
        flush=True,
    )


def _is_mlp_to_foothold_transfer(actor: torch.nn.Module, src_actor_sd: Mapping[str, Any]) -> bool:
    if not isinstance(actor, V3FootholdPerceptiveActor):
        return False
    if (
        "geo_stem.0.weight" in src_actor_sd
        or "conv_encoder.0.weight" in src_actor_sd
        or "proprio_cmd_encoder.0.weight" in src_actor_sd
    ):
        return False
    w0 = src_actor_sd.get("mlp.0.weight")
    expected_shape = (int(actor.stem_dim), V3_OBS_DIM)
    return isinstance(w0, torch.Tensor) and tuple(w0.shape) == expected_shape


def _transfer_mlp_to_foothold(
    ppo: Any,
    src_actor_sd: Mapping[str, Any],
    src_critic_sd: Mapping[str, Any] | None = None,
    *,
    extero_proj_gain: float = 0.05,
) -> None:
    """Exact affine warm-start of V3FootholdPerceptiveActor proprio/cmd/MLP backbone from an MLPModel checkpoint."""
    actor: V3FootholdPerceptiveActor = ppo.actor
    cur_actor_sd = actor.state_dict()
    w_dst_ref = cur_actor_sd["proprio_cmd_encoder.0.weight"]
    dev = w_dst_ref.device
    dtype = w_dst_ref.dtype
    copied_keys: list[str] = []

    # 1. Copy proprio-only obs_normalizer[:256] statistics (and extract full 458-D mean/denom for exact affine fold)
    if "obs_normalizer._mean" in src_actor_sd and "obs_normalizer._std" in src_actor_sd:
        eps = float(getattr(actor.obs_normalizer, "eps", 1e-2))
        mean_458 = src_actor_sd["obs_normalizer._mean"].to(device=dev, dtype=dtype)[0]
        denom_458 = src_actor_sd["obs_normalizer._std"].to(device=dev, dtype=dtype)[0] + eps
        for k, dst_t in list(cur_actor_sd.items()):
            if not k.startswith("obs_normalizer."):
                continue
            src_t = src_actor_sd.get(k)
            if not isinstance(src_t, torch.Tensor):
                continue
            if src_t.ndim == 2 and dst_t.ndim == 2 and src_t.shape[0] == dst_t.shape[0] and src_t.shape[1] >= dst_t.shape[1]:
                cur_actor_sd[k] = src_t[:, : dst_t.shape[1]].to(device=dev, dtype=dst_t.dtype).clone()
                copied_keys.append(k)
            elif tuple(src_t.shape) == tuple(dst_t.shape):
                cur_actor_sd[k] = src_t.to(device=dev, dtype=dst_t.dtype).clone()
                copied_keys.append(k)
    else:
        mean_458 = torch.zeros(V3_OBS_DIM, device=dev, dtype=dtype)
        denom_458 = torch.ones(V3_OBS_DIM, device=dev, dtype=dtype)

    # 2. Exact affine fold of MLPModel.mlp.0 (stem_dim, 458) -> V3FootholdPerceptiveActor.proprio_cmd_encoder.0 (stem_dim, 271)
    w0 = src_actor_sd["mlp.0.weight"].to(device=dev, dtype=dtype)
    b0 = src_actor_sd["mlp.0.bias"].to(device=dev, dtype=dtype)
    cmd_center = actor.cmd_center.to(device=dev, dtype=dtype)
    cmd_inv_scale = actor.cmd_inv_scale.to(device=dev, dtype=dtype)

    w_new = torch.zeros_like(w_dst_ref)
    w_new[:, :V3_PROPRIO_DIM] = w0[:, :V3_PROPRIO_DIM]
    w_new[:, V3_PROPRIO_DIM : V3_PROPRIO_DIM + V3_COMMAND_DIM] = w0[:, V3_COMMAND_SLICE] / (
        cmd_inv_scale * denom_458[V3_COMMAND_SLICE]
    )
    w_new[:, V3_PROPRIO_DIM + V3_COMMAND_DIM : V3_PROPRIO_DIM + V3_COMMAND_DIM + 1] = (
        w0[:, V3_EXTERO_VALID_SLICE] / denom_458[V3_EXTERO_VALID_SLICE]
    )
    b_new = (
        b0
        + w0[:, V3_COMMAND_SLICE] @ ((cmd_center - mean_458[V3_COMMAND_SLICE]) / denom_458[V3_COMMAND_SLICE])
        + w0[:, V3_EXTERO_VALID_SLICE] @ (-mean_458[V3_EXTERO_VALID_SLICE] / denom_458[V3_EXTERO_VALID_SLICE])
        + w0[:, V3_HEIGHT_SCAN_SLICE] @ (-mean_458[V3_HEIGHT_SCAN_SLICE] / denom_458[V3_HEIGHT_SCAN_SLICE])
    )
    cur_actor_sd["proprio_cmd_encoder.0.weight"] = w_new
    cur_actor_sd["proprio_cmd_encoder.0.bias"] = b_new
    copied_keys.extend(["proprio_cmd_encoder.0.weight", "proprio_cmd_encoder.0.bias"])

    # 3. Map MLPModel.mlp.{2,4,6,...}.{weight,bias} -> V3FootholdPerceptiveActor.mlp.{0,2,4,...}.{weight,bias}
    for k, dst_t in list(cur_actor_sd.items()):
        if not k.startswith("mlp."):
            continue
        parts = k.split(".")
        if len(parts) >= 3 and parts[1].isdigit():
            src_k = f"mlp.{int(parts[1]) + 2}." + ".".join(parts[2:])
            src_t = src_actor_sd.get(src_k)
            if isinstance(src_t, torch.Tensor) and tuple(src_t.shape) == tuple(dst_t.shape):
                cur_actor_sd[k] = src_t.to(device=dev, dtype=dst_t.dtype).clone()
                copied_keys.append(k)

    actor.load_state_dict(cur_actor_sd, strict=True)
    with torch.no_grad():
        torch.nn.init.orthogonal_(actor.extero_proj.weight, gain=float(extero_proj_gain))
        actor.extero_proj.bias.zero_()

    # 4. Copy proprio obs_normalizer[:256] into critic.obs_normalizer when shapes allow
    critic_norm_copied = False
    critic_norm = getattr(ppo.critic, "obs_normalizer", None)
    if isinstance(critic_norm, torch.nn.Module):
        norm_src_sd = (
            src_critic_sd
            if (isinstance(src_critic_sd, Mapping) and "obs_normalizer._mean" in src_critic_sd)
            else src_actor_sd
        )
        cur_cn = critic_norm.state_dict()
        updated_cn = False
        for k, dst_t in list(cur_cn.items()):
            src_t = norm_src_sd.get(f"obs_normalizer.{k}")
            if not isinstance(src_t, torch.Tensor):
                continue
            if src_t.ndim == 2 and dst_t.ndim == 2 and src_t.shape[0] == dst_t.shape[0] and src_t.shape[1] >= dst_t.shape[1]:
                cur_cn[k] = src_t[:, : dst_t.shape[1]].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                updated_cn = True
            elif tuple(src_t.shape) == tuple(dst_t.shape):
                cur_cn[k] = src_t.to(device=dst_t.device, dtype=dst_t.dtype).clone()
                updated_cn = True
        if updated_cn:
            critic_norm.load_state_dict(cur_cn, strict=True)
            critic_norm_copied = True

    print(
        f"[LOAD-V3-WEIGHTS] Cross-arch proprio warm-start: MLPModel -> V3FootholdPerceptiveActor "
        f"(converted {len(copied_keys)} actor tensors, extero_proj orth gain={extero_proj_gain:.2f}, "
        f"critic_obs_norm={critic_norm_copied})",
        flush=True,
    )


def load_v3_weights(
    ppo: Any,
    ckpt_path: Path | str,
    *,
    init_std: float | None = None,
    actor_scan_init_scale: float | None = None,
    freeze_actor_extero: bool = False,
    extero_proj_gain: float | None = None,
) -> None:
    """Load actor (and optional critic) weights & obs normalizers while keeping fresh optimizer & curriculum."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("ppo", ckpt) if isinstance(ckpt, dict) else ckpt
    if isinstance(state, dict) and "actor_state_dict" in state:
        src_actor = state["actor_state_dict"]
        src_critic = state.get("critic_state_dict")
        if _is_perceptive_conv_to_foothold_transfer(ppo.actor, src_actor):
            gain = 0.30 if extero_proj_gain is None else float(extero_proj_gain)
            _transfer_perceptive_conv_to_foothold(ppo, src_actor, src_critic, extero_proj_gain=gain)
        elif _is_mlp_to_foothold_transfer(ppo.actor, src_actor):
            gain = 0.05 if extero_proj_gain is None else float(extero_proj_gain)
            _transfer_mlp_to_foothold(ppo, src_actor, src_critic, extero_proj_gain=gain)
        else:
            ppo.actor.load_state_dict(src_actor, strict=True)
            critic_loaded = False
            if src_critic is not None:
                cur_critic = ppo.critic.state_dict()
                if set(cur_critic.keys()) == set(src_critic.keys()) and all(
                    tuple(cur_critic[k].shape) == tuple(src_critic[k].shape) for k in cur_critic
                ):
                    ppo.critic.load_state_dict(src_critic, strict=True)
                    critic_loaded = True
            print(
                f"[LOAD-V3-WEIGHTS] Same-arch warm-start: {type(ppo.actor).__name__} "
                f"(actor=strict [{len(src_actor)} tensors, extero_proj preserved], critic={critic_loaded}, init_std={init_std})",
                flush=True,
            )
    else:
        ppo.load(state, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False}, strict=True)
    if init_std is not None:
        reset_v3_actor_std(ppo, float(init_std))
    if actor_scan_init_scale is not None or freeze_actor_extero:
        _apply_actor_extero_ops(ppo, scale=actor_scan_init_scale, freeze=freeze_actor_extero)


def _infer_actor_spec_from_ckpt(ckpt: Mapping[str, Any], fallback_cfg: V3PPOConfig) -> dict[str, Any]:
    """Detect teacher arch/hidden_dims/activation/obs_normalization from checkpoint config or state_dict."""
    saved_cfg = ckpt.get("config") if isinstance(ckpt, Mapping) else None
    state = ckpt.get("ppo", ckpt) if isinstance(ckpt, Mapping) else {}
    actor_sd = state.get("actor_state_dict", state) if isinstance(state, Mapping) else {}

    if isinstance(saved_cfg, Mapping) and "arch" in saved_cfg:
        arch = str(saved_cfg["arch"])
        hidden_dims = tuple(int(h) for h in saved_cfg.get("hidden_dims", fallback_cfg.hidden_dims))
        activation = str(saved_cfg.get("activation", fallback_cfg.activation))
        obs_norm = bool(saved_cfg.get("obs_normalization", fallback_cfg.obs_normalization))
        return {"arch": arch, "hidden_dims": hidden_dims, "activation": activation, "obs_normalization": obs_norm}

    keys = set(actor_sd.keys()) if isinstance(actor_sd, Mapping) else set()
    if any(k.startswith("geo_stem.") for k in keys):
        arch = "foothold_conv2d"
    elif any(k.startswith("conv_encoder.") for k in keys):
        arch = "perceptive_conv2d"
    else:
        arch = "mlp"

    dims: list[int] = []
    if arch in ("foothold_conv2d", "perceptive_conv2d") and "proprio_cmd_encoder.0.weight" in actor_sd:
        dims.append(int(actor_sd["proprio_cmd_encoder.0.weight"].shape[0]))
    mlp_weights = sorted(
        (
            (int(k.split(".")[1]), v)
            for k, v in actor_sd.items()
            if k.startswith("mlp.") and k.endswith(".weight") and isinstance(v, torch.Tensor) and v.ndim == 2
        ),
        key=lambda item: item[0],
    )
    for _, w in mlp_weights[:-1]:
        dims.append(int(w.shape[0]))
    hidden_dims = tuple(dims) if dims else tuple(fallback_cfg.hidden_dims)
    obs_norm = any(k.startswith("obs_normalizer.") for k in keys)
    return {
        "arch": arch,
        "hidden_dims": hidden_dims,
        "activation": fallback_cfg.activation,
        "obs_normalization": obs_norm,
    }


def load_frozen_v3_teacher(
    ckpt_path: Path | str,
    sample_obs: TensorDict,
    fallback_cfg: V3PPOConfig,
    *,
    device: torch.device | str | None = None,
) -> torch.nn.Module:
    """Load a frozen eval-mode V3 actor from resume.pt / init_weights.pt for Teacher-Student DAgger+PPO."""
    from rsl_rl.models import MLPModel

    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("ppo", ckpt) if isinstance(ckpt, Mapping) else ckpt
    if not isinstance(state, Mapping) or "actor_state_dict" not in state:
        raise ValueError(f"Teacher checkpoint {ckpt_path} does not contain 'actor_state_dict'")

    spec = _infer_actor_spec_from_ckpt(ckpt, fallback_cfg)
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": fallback_cfg.init_std, "std_type": "log"}
    groups = {"actor": ["actor"]}
    common = {
        "hidden_dims": list(spec["hidden_dims"]),
        "activation": spec["activation"],
        "obs_normalization": spec["obs_normalization"],
    }
    if spec["arch"] == "foothold_conv2d":
        teacher: torch.nn.Module = V3FootholdPerceptiveActor(sample_obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)
    elif spec["arch"] == "perceptive_conv2d":
        teacher = V3PerceptiveConvActor(sample_obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)
    else:
        teacher = MLPModel(sample_obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)

    teacher.load_state_dict(state["actor_state_dict"], strict=True)
    target_dev = torch.device(device if device is not None else fallback_cfg.device)
    teacher.to(target_dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


class MultiLaneV3Teacher(torch.nn.Module):
    """Frozen 4-lane specialist teacher router for multi-teacher DAgger+PPO consolidation.

    Deduplicates identical checkpoint paths to save VRAM, supports mixed architectures
    (e.g. V3PerceptiveConvActor for Lane 0 + V3FootholdPerceptiveActor for Lanes 1-3),
    and keeps every sub-teacher permanently frozen in eval() mode.
    """

    def __init__(
        self,
        ckpt_paths: tuple[Path | str, ...] | list[Path | str],
        sample_obs: TensorDict,
        fallback_cfg: V3PPOConfig,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if len(ckpt_paths) != 4:
            raise ValueError(f"MultiLaneV3Teacher requires exactly 4 checkpoint paths, got {len(ckpt_paths)}")
        self.ckpt_paths: tuple[str, ...] = tuple(str(p) for p in ckpt_paths)
        unique_key_to_idx: dict[str, int] = {}
        teachers_list: list[torch.nn.Module] = []
        lane_to_mod: list[int] = []
        mod_lanes_mut: list[list[int]] = []

        for lane_id, raw_p in enumerate(self.ckpt_paths):
            norm_key = str(Path(raw_p).resolve())
            if norm_key not in unique_key_to_idx:
                mod = load_frozen_v3_teacher(raw_p, sample_obs, fallback_cfg, device=device)
                mod_idx = len(teachers_list)
                unique_key_to_idx[norm_key] = mod_idx
                teachers_list.append(mod)
                mod_lanes_mut.append([lane_id])
            else:
                mod_idx = unique_key_to_idx[norm_key]
                mod_lanes_mut[mod_idx].append(lane_id)
            lane_to_mod.append(mod_idx)

        self.teachers = torch.nn.ModuleList(teachers_list)
        self.lane_to_module_idx: tuple[int, ...] = tuple(lane_to_mod)
        self.module_lanes: tuple[tuple[int, ...], ...] = tuple(tuple(ls) for ls in mod_lanes_mut)
        self.eval()

    def train(self, mode: bool = True):  # type: ignore[override]
        del mode
        super().train(False)
        for mod in self.teachers:
            mod.eval()
        return self

    @torch.no_grad()
    def forward(self, td: TensorDict, stochastic_output: bool = False) -> torch.Tensor:
        if "teacher_lane" not in td.keys():
            raise KeyError("MultiLaneV3Teacher requires 'teacher_lane' inside input TensorDict")
        actor_obs = td["actor"]
        lanes = td["teacher_lane"].reshape(-1).long().clamp(0, len(self.lane_to_module_idx) - 1)
        out = actor_obs.new_zeros((int(actor_obs.shape[0]), V3_N_JOINTS), dtype=torch.float32)
        for mod_idx, mod in enumerate(self.teachers):
            lane_ids = self.module_lanes[mod_idx]
            mask = lanes == lane_ids[0]
            for lid in lane_ids[1:]:
                mask = mask | (lanes == lid)
            count = int(mask.sum().item())
            if count == 0:
                continue
            sub_td = TensorDict(
                {"actor": actor_obs[mask]},
                batch_size=[count],
                device=actor_obs.device,
            )
            pred = mod(sub_td, stochastic_output=stochastic_output)
            out[mask] = pred.to(dtype=out.dtype)
        return out


def _make_v3_rollout_storage(
    num_envs: int,
    horizon: int,
    obs: TensorDict,
    device: str,
    *,
    value_dim: int = 1,
):
    """Build RSL-RL RolloutStorage supporting 1-D (single critic) or 2-D (dual critic) rewards/values/returns."""
    from rsl_rl.storage import RolloutStorage

    if value_dim == 1:
        return RolloutStorage("rl", num_envs, horizon, obs, (V3_N_JOINTS,), device)

    class _V3DualCriticRolloutStorage(RolloutStorage):
        def __init__(self) -> None:
            super().__init__("rl", num_envs, horizon, obs, (V3_N_JOINTS,), device)
            self.value_dim = int(value_dim)
            self.rewards = torch.zeros(horizon, num_envs, self.value_dim, device=self.device)
            self.values = torch.zeros(horizon, num_envs, self.value_dim, device=self.device)
            self.returns = torch.zeros(horizon, num_envs, self.value_dim, device=self.device)
            self.advantages = torch.zeros(horizon, num_envs, 1, device=self.device)

        def add_transition(self, transition: RolloutStorage.Transition) -> None:
            if self.step >= self.num_transitions_per_env:
                raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")
            self.observations[self.step].copy_(transition.observations)
            self.actions[self.step].copy_(transition.actions)  # type: ignore
            self.rewards[self.step].copy_(transition.rewards.view(-1, self.value_dim))
            self.dones[self.step].copy_(transition.dones.view(-1, 1))
            self.values[self.step].copy_(transition.values.view(-1, self.value_dim))  # type: ignore
            self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
            if self.distribution_params is None:
                self.distribution_params = tuple(
                    torch.zeros(self.num_transitions_per_env, *p.shape, device=self.device)
                    for p in transition.distribution_params  # type: ignore
                )
            for i, p in enumerate(transition.distribution_params):  # type: ignore
                self.distribution_params[i][self.step].copy_(p)
            self._save_hidden_states(transition.hidden_states)
            self.step += 1

    return _V3DualCriticRolloutStorage()


def _build_v3_extended_ppo_cls():
    from rsl_rl.algorithms import PPO

    class _V3ExtendedPPO(PPO):
        """RSL-RL PPO subclass adding Dual-Critic [V_task, V_reg] GAE, Teacher-Student DAgger,
        exact sample-weighted micro-batch grad accumulation, in-graph symmetry reuse, and safe CUDA AMP."""

        def __init__(
            self,
            *args: Any,
            use_dual_critic: bool = False,
            dual_critic_reg_weight: float = 0.35,
            teacher_actor: torch.nn.Module | None = None,
            dagger_coef: float = 0.0,
            dagger_lane_weights: tuple[float, float, float, float] | None = None,
            max_micro_batch_size: int = 4096,
            use_amp: bool = True,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.use_dual_critic = bool(use_dual_critic)
            self.dual_critic_reg_weight = float(dual_critic_reg_weight)
            self.teacher_actor = teacher_actor
            self.dagger_coef = float(dagger_coef)
            self.max_micro_batch_size = int(max_micro_batch_size)
            self._amp_enabled = False
            self._amp_dtype: torch.dtype | None = None
            self._use_scaler = False
            self._grad_scaler: Any = None
            dev = torch.device(self.device)
            self.dagger_lane_weights: torch.Tensor | None = (
                torch.tensor(dagger_lane_weights, dtype=torch.float32, device=dev)
                if dagger_lane_weights is not None
                else None
            )
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                if bool(use_amp):
                    major, _ = torch.cuda.get_device_capability(dev)
                    self._amp_enabled = True
                    if major >= 8:
                        self._amp_dtype = torch.bfloat16
                        self._use_scaler = False
                    else:
                        self._amp_dtype = torch.float16
                        self._use_scaler = True
                        self._grad_scaler = torch.amp.GradScaler("cuda", enabled=True)

        def compute_returns(self, obs: TensorDict) -> None:
            if not self.use_dual_critic:
                super().compute_returns(obs)
                return
            st = self.storage
            last_values = self.critic(obs).detach()  # [N, 2]
            advantage = torch.zeros_like(last_values)
            for step in reversed(range(st.num_transitions_per_env)):
                next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
                next_is_not_terminal = 1.0 - st.dones[step].float()  # [N, 1] -> broadcasts over [N, 2]
                delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
                advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
                st.returns[step] = advantage + st.values[step]
            adv_dual = st.returns - st.values  # [T, N, 2]
            adv_task = adv_dual[..., 0:1]
            adv_reg = adv_dual[..., 1:2]
            adv_task_norm = (adv_task - adv_task.mean()) / (adv_task.std() + 1e-8)
            adv_reg_norm = (adv_reg - adv_reg.mean()) / (adv_reg.std() + 1e-8)
            st.advantages = adv_task_norm + self.dual_critic_reg_weight * adv_reg_norm

        def _forward_actor_update_dist_fp32(
            self,
            obs_td: TensorDict,
            masks: torch.Tensor | None,
            hidden_state: Any,
        ) -> None:
            """Run actor neural forward under AMP (if enabled), then update distribution strictly in float32."""
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
                if (self._amp_enabled and self._amp_dtype is not None)
                else nullcontext()
            )
            if (
                not self.actor.is_recurrent
                and hasattr(self.actor, "get_latent")
                and hasattr(self.actor, "mlp")
                and getattr(self.actor, "distribution", None) is not None
            ):
                with amp_ctx:
                    latent = self.actor.get_latent(obs_td, masks=masks, hidden_state=hidden_state)
                    mlp_out = self.actor.mlp(latent)
                self.actor.distribution.update(mlp_out.float())
            else:
                self.actor(obs_td, masks=masks, hidden_state=hidden_state, stochastic_output=True)

        def update(self) -> dict[str, float]:
            dev = torch.device(self.device)
            acc_value_loss = torch.zeros((), device=dev, dtype=torch.float32)
            acc_value_task_loss = torch.zeros((), device=dev, dtype=torch.float32)
            acc_value_reg_loss = torch.zeros((), device=dev, dtype=torch.float32)
            acc_surrogate_loss = torch.zeros((), device=dev, dtype=torch.float32)
            acc_entropy = torch.zeros((), device=dev, dtype=torch.float32)
            acc_symmetry_loss = torch.zeros((), device=dev, dtype=torch.float32) if self.symmetry else None
            acc_dagger_loss = torch.zeros((), device=dev, dtype=torch.float32) if self.teacher_actor is not None else None

            is_recurrent = bool(self.actor.is_recurrent or self.critic.is_recurrent)
            if is_recurrent:
                generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
            else:
                generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

            use_sym_aug = bool(self.symmetry and self.symmetry["use_data_augmentation"])
            sym_factor = 2 if use_sym_aug else 1
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
                if (self._amp_enabled and self._amp_dtype is not None)
                else nullcontext()
            )

            for batch in generator:
                original_batch_size = int(batch.observations.batch_size[0])
                # Normalize advantages over the FULL logical minibatch BEFORE chunking so micro-batching is mathematically exact.
                if self.normalize_advantage_per_mini_batch:
                    with torch.no_grad():
                        batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

                if (not is_recurrent) and self.max_micro_batch_size > 0 and (original_batch_size * sym_factor) > self.max_micro_batch_size:
                    orig_chunk = max(1, self.max_micro_batch_size // sym_factor)
                    slices = [(s, min(s + orig_chunk, original_batch_size)) for s in range(0, original_batch_size, orig_chunk)]
                else:
                    slices = [(0, original_batch_size)]

                self.optimizer.zero_grad(set_to_none=True)
                kl_acc = torch.zeros((), device=dev, dtype=torch.float32)
                need_kl = bool(self.desired_kl is not None and self.schedule == "adaptive")

                for s_idx, e_idx in slices:
                    c_orig = e_idx - s_idx
                    chunk_w = float(c_orig) / float(original_batch_size)
                    if len(slices) == 1:
                        mb_obs = batch.observations
                        mb_act = batch.actions
                        mb_old_lp = batch.old_actions_log_prob
                        mb_vals = batch.values
                        mb_adv = batch.advantages
                        mb_ret = batch.returns
                        mb_old_dist = batch.old_distribution_params
                        mb_masks = batch.masks
                        mb_h0, mb_h1 = batch.hidden_states[0], batch.hidden_states[1]
                    else:
                        mb_obs = batch.observations[s_idx:e_idx]
                        mb_act = batch.actions[s_idx:e_idx]  # type: ignore
                        mb_old_lp = batch.old_actions_log_prob[s_idx:e_idx]  # type: ignore
                        mb_vals = batch.values[s_idx:e_idx]  # type: ignore
                        mb_adv = batch.advantages[s_idx:e_idx]  # type: ignore
                        mb_ret = batch.returns[s_idx:e_idx]  # type: ignore
                        mb_old_dist = tuple(p[s_idx:e_idx] for p in batch.old_distribution_params)  # type: ignore
                        mb_masks = None
                        mb_h0, mb_h1 = None, None

                    base_teacher_actor_obs = (
                        mb_obs["teacher_actor"]
                        if "teacher_actor" in mb_obs.keys()
                        else mb_obs["actor"]
                    )

                    if use_sym_aug:
                        data_augmentation_func = self.symmetry["data_augmentation_func"]
                        mb_obs, mb_act = data_augmentation_func(
                            env=self.symmetry["_env"],
                            obs=mb_obs,
                            actions=mb_act,
                        )
                        num_aug = int(mb_obs.batch_size[0] / c_orig)
                        mb_old_lp = mb_old_lp.repeat(num_aug, 1)  # type: ignore
                        mb_vals = mb_vals.repeat(num_aug, 1)  # type: ignore
                        mb_adv = mb_adv.repeat(num_aug, 1)  # type: ignore
                        mb_ret = mb_ret.repeat(num_aug, 1)  # type: ignore

                    self._forward_actor_update_dist_fp32(mb_obs, mb_masks, mb_h0)
                    actions_log_prob = self.actor.get_output_log_prob(mb_act).float()  # type: ignore
                    with amp_ctx:
                        values_raw = self.critic(mb_obs, masks=mb_masks, hidden_state=mb_h1)
                    values = values_raw.float()
                    distribution_params = tuple(p[:c_orig].float() for p in self.actor.output_distribution_params)
                    entropy = self.actor.output_entropy[:c_orig].float()

                    if need_kl:
                        with torch.inference_mode():
                            kl = self.actor.get_kl_divergence(
                                tuple(p.float() for p in mb_old_dist),  # type: ignore
                                distribution_params,
                            )
                            kl_acc = kl_acc + torch.mean(kl) * chunk_w

                    ratio = torch.exp(actions_log_prob - torch.squeeze(mb_old_lp.float()))  # type: ignore
                    adv_sq = torch.squeeze(mb_adv.float())  # type: ignore
                    surrogate = -adv_sq * ratio
                    surrogate_clipped = -adv_sq * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                    surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                    mb_vals_f = mb_vals.float()  # type: ignore
                    mb_ret_f = mb_ret.float()  # type: ignore
                    if self.use_clipped_value_loss:
                        value_clipped = mb_vals_f + (values - mb_vals_f).clamp(-self.clip_param, self.clip_param)
                        value_losses = (values - mb_ret_f).pow(2)
                        value_losses_clipped = (value_clipped - mb_ret_f).pow(2)
                        val_elem = torch.max(value_losses, value_losses_clipped)
                    else:
                        val_elem = (mb_ret_f - values).pow(2)
                    value_loss = val_elem.mean()
                    if self.use_dual_critic and val_elem.shape[-1] == 2:
                        acc_value_task_loss = acc_value_task_loss + val_elem[..., 0].mean().detach() * chunk_w
                        acc_value_reg_loss = acc_value_reg_loss + val_elem[..., 1].mean().detach() * chunk_w

                    loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                    if self.teacher_actor is not None:
                        student_mean_all = self.actor.output_mean.float()
                        if (
                            "teacher_actor" in mb_obs.keys()
                            and int(mb_obs["teacher_actor"].shape[0]) == int(student_mean_all.shape[0])
                        ):
                            t_obs_tensor = mb_obs["teacher_actor"]
                            s_mean_cmp = student_mean_all
                        else:
                            t_obs_tensor = base_teacher_actor_obs
                            s_mean_cmp = student_mean_all[:c_orig]
                        with torch.no_grad():
                            t_td_data: dict[str, torch.Tensor] = {"actor": t_obs_tensor}
                            if "teacher_lane" in mb_obs.keys():
                                tl = mb_obs["teacher_lane"]
                                if int(tl.shape[0]) != int(t_obs_tensor.shape[0]):
                                    tl = tl[: int(t_obs_tensor.shape[0])]
                                t_td_data["teacher_lane"] = tl
                            t_td = TensorDict(
                                t_td_data,
                                batch_size=[int(t_obs_tensor.shape[0])],
                                device=t_obs_tensor.device,
                            )
                            with amp_ctx:
                                teacher_mean = self.teacher_actor(t_td, stochastic_output=False)
                            teacher_mean = teacher_mean.float().detach()
                        per_sample_mse = (s_mean_cmp - teacher_mean).pow(2).mean(dim=-1)
                        if self.dagger_lane_weights is not None and "teacher_lane" in t_td_data:
                            lw = self.dagger_lane_weights[
                                t_td_data["teacher_lane"].reshape(-1).long().clamp(0, len(self.dagger_lane_weights) - 1)
                            ]
                            dagger_loss = (per_sample_mse * lw).mean()
                        else:
                            dagger_loss = per_sample_mse.mean()
                        if self.dagger_coef > 0.0:
                            loss = loss + self.dagger_coef * dagger_loss
                        assert acc_dagger_loss is not None
                        acc_dagger_loss = acc_dagger_loss + dagger_loss.detach() * chunk_w

                    if self.symmetry:
                        data_augmentation_func = self.symmetry["data_augmentation_func"]
                        if use_sym_aug and (not self.actor.is_recurrent):
                            # Reuse in-graph float32 output_mean from the forward pass above (zero duplicate actor fwd+bwd!)
                            mean_actions = self.actor.output_mean.float()
                        else:
                            if not use_sym_aug:
                                mb_obs, _ = data_augmentation_func(
                                    obs=mb_obs, actions=None, env=self.symmetry["_env"]
                                )
                            with amp_ctx:
                                mean_actions = self.actor(mb_obs.detach().clone())
                            mean_actions = mean_actions.float()
                        action_mean_orig = mean_actions[:c_orig]
                        _, actions_mean_symm = data_augmentation_func(
                            obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                        )
                        symmetry_loss = torch.nn.functional.mse_loss(
                            mean_actions[c_orig:], actions_mean_symm.detach()[c_orig:]
                        )
                        if self.symmetry["use_mirror_loss"]:
                            loss = loss + self.symmetry["mirror_loss_coeff"] * symmetry_loss
                        else:
                            symmetry_loss = symmetry_loss.detach()
                        assert acc_symmetry_loss is not None
                        acc_symmetry_loss = acc_symmetry_loss + symmetry_loss.detach() * chunk_w

                    scaled_chunk_loss = loss * chunk_w
                    if self._use_scaler and self._grad_scaler is not None:
                        self._grad_scaler.scale(scaled_chunk_loss).backward()
                    else:
                        scaled_chunk_loss.backward()

                    acc_value_loss = acc_value_loss + value_loss.detach() * chunk_w
                    acc_surrogate_loss = acc_surrogate_loss + surrogate_loss.detach() * chunk_w
                    acc_entropy = acc_entropy + entropy.mean().detach() * chunk_w

                if need_kl:
                    kl_val = float(kl_acc.item())
                    if kl_val > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_val < self.desired_kl / 2.0 and kl_val > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

                if self._use_scaler and self._grad_scaler is not None:
                    self._grad_scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self._grad_scaler.step(self.optimizer)
                    self._grad_scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.optimizer.step()

            num_updates = self.num_learning_epochs * self.num_mini_batches
            self.storage.clear()
            loss_dict: dict[str, float] = {
                "value": float(acc_value_loss.item()) / num_updates,
                "surrogate": float(acc_surrogate_loss.item()) / num_updates,
                "entropy": float(acc_entropy.item()) / num_updates,
            }
            if self.use_dual_critic:
                loss_dict["value_task"] = float(acc_value_task_loss.item()) / num_updates
                loss_dict["value_reg"] = float(acc_value_reg_loss.item()) / num_updates
            if acc_symmetry_loss is not None:
                loss_dict["symmetry"] = float(acc_symmetry_loss.item()) / num_updates
            if acc_dagger_loss is not None:
                loss_dict["dagger"] = float(acc_dagger_loss.item()) / num_updates
            return loss_dict

    return _V3ExtendedPPO


def build_v3_ppo(
    task: Any,
    cfg: V3PPOConfig,
    sample_obs: TensorDict | None = None,
    *,
    symmetry_fn: Callable[..., Any] | None = None,
):
    """Build RSL-RL 5.0.1 / 5.4.x PPO for 458-D V3 actor + asymmetric privileged (single or dual) critic."""
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel

    obs = sample_obs if sample_obs is not None else task.observe()
    if obs["actor"].shape[-1] != V3_OBS_DIM:
        raise ValueError(f"Expected {V3_OBS_DIM}-D actor observations, got {tuple(obs['actor'].shape)}")

    critic_groups = ["actor", "privileged"] if "privileged" in obs.keys() else ["actor"]
    groups = {"actor": ["actor"], "critic": critic_groups}
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": cfg.init_std, "std_type": "log"}
    critic_out_dim = 2 if cfg.use_dual_critic else 1

    common = {
        "hidden_dims": list(cfg.hidden_dims),
        "activation": cfg.activation,
        "obs_normalization": cfg.obs_normalization,
    }
    if cfg.arch == "foothold_conv2d":
        # Actor keeps full high-res stride-1 V3FootholdPerceptiveActor (frozen 458->18 opset-17 ONNX).
        # Critic uses stride-2 V3PerceptiveConvActor (6x less VRAM, 24x fewer Conv2D FLOPs, fixed cmd scaling,
        # non-zero orthogonal(0.10) extero_proj, zero critic scan weight decay, never exported to ONNX).
        actor: torch.nn.Module = V3FootholdPerceptiveActor(obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)
        critic: torch.nn.Module = V3PerceptiveConvActor(obs, groups, "critic", critic_out_dim, **common)
        torch.nn.init.orthogonal_(critic.extero_proj.weight, gain=0.10)
        torch.nn.init.zeros_(critic.extero_proj.bias)
    elif cfg.arch == "perceptive_conv2d":
        actor = V3PerceptiveConvActor(obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)
        critic = V3PerceptiveConvActor(obs, groups, "critic", critic_out_dim, **common)
    else:
        actor = MLPModel(obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)
        critic = MLPModel(obs, groups, "critic", critic_out_dim, **common)

    tail = [layer for layer in actor.mlp.modules() if isinstance(layer, torch.nn.Linear)][-1]
    torch.nn.init.zeros_(tail.weight)
    torch.nn.init.zeros_(tail.bias)

    symmetry_cfg = None
    if cfg.use_symmetry:
        if symmetry_fn is None:
            raise ValueError("symmetry_fn must be provided when cfg.use_symmetry=True")
        symmetry_cfg = {
            "use_data_augmentation": True,
            "use_mirror_loss": float(cfg.symmetry_mirror_loss_coeff) > 0.0,
            "mirror_loss_coeff": float(cfg.symmetry_mirror_loss_coeff),
            "data_augmentation_func": symmetry_fn,
            "_env": None,
        }

    num_envs = int(obs.batch_size[0])
    storage = _make_v3_rollout_storage(num_envs, cfg.horizon, obs, str(cfg.device), value_dim=critic_out_dim)

    teacher_actor: torch.nn.Module | None = None
    if cfg.multi_teacher_ckpt_paths is not None:
        teacher_actor = MultiLaneV3Teacher(cfg.multi_teacher_ckpt_paths, obs, cfg, device=cfg.device)
    elif cfg.teacher_ckpt_path is not None:
        teacher_actor = load_frozen_v3_teacher(cfg.teacher_ckpt_path, obs, cfg, device=cfg.device)

    ppo_kwargs: dict[str, Any] = dict(
        num_learning_epochs=cfg.num_learning_epochs,
        num_mini_batches=cfg.num_mini_batches,
        clip_param=cfg.clip_param,
        gamma=cfg.gamma,
        lam=cfg.lam,
        value_loss_coef=cfg.value_loss_coef,
        entropy_coef=cfg.entropy_coef_start,
        learning_rate=cfg.learning_rate,
        max_grad_norm=cfg.max_grad_norm,
        use_clipped_value_loss=cfg.use_clipped_value_loss,
        schedule=cfg.schedule,
        desired_kl=cfg.desired_kl,
        normalize_advantage_per_mini_batch=cfg.normalize_advantage_per_mini_batch,
        device=str(cfg.device),
        symmetry_cfg=symmetry_cfg,
    )
    if (
        cfg.use_dual_critic
        or teacher_actor is not None
        or cfg.arch == "foothold_conv2d"
        or cfg.use_symmetry
        or cfg.max_micro_batch_size > 0
    ):
        ext_cls = _build_v3_extended_ppo_cls()
        ppo = ext_cls(
            actor,
            critic,
            storage,
            use_dual_critic=cfg.use_dual_critic,
            dual_critic_reg_weight=cfg.dual_critic_reg_weight,
            teacher_actor=teacher_actor,
            dagger_coef=float(cfg.dagger_coef_start),
            dagger_lane_weights=cfg.dagger_lane_weights,
            max_micro_batch_size=int(cfg.max_micro_batch_size),
            use_amp=bool(cfg.use_amp),
            **ppo_kwargs,
        )
    else:
        ppo = PPO(actor, critic, storage, **ppo_kwargs)
    enforce_v3_clamped_std(ppo, cfg.min_std, cfg.max_std)
    return ppo


def _scheduled_dagger_coef(cfg: V3PPOConfig, update: int) -> float:
    if (cfg.teacher_ckpt_path is None and cfg.multi_teacher_ckpt_paths is None) or (
        cfg.dagger_coef_start <= 0.0 and cfg.dagger_coef_end <= 0.0
    ):
        return 0.0
    if cfg.dagger_decay_updates <= 1:
        return float(cfg.dagger_coef_end if update > 1 else cfg.dagger_coef_start)
    frac = min(1.0, max(0.0, (update - 1) / float(cfg.dagger_decay_updates)))
    val = cfg.dagger_coef_start + frac * (cfg.dagger_coef_end - cfg.dagger_coef_start)
    return max(0.0, float(val))


def _scheduled_entropy(cfg: V3PPOConfig, update: int) -> float:
    if cfg.total_updates <= 1:
        return float(cfg.entropy_coef_end)
    frac = min(1.0, max(0.0, (update - 1) / (cfg.total_updates - 1)))
    val = cfg.entropy_coef_start + frac * (cfg.entropy_coef_end - cfg.entropy_coef_start)
    return max(1e-6, float(val))


def _default_metric(row: Mapping[str, Any], key: str) -> float:
    metrics = row.get("task_metrics", {})
    if key in metrics:
        return float(metrics[key])
    if key in row:
        return float(row[key])
    for fallback in ("primary_metric_mean", "stand_rate_mean", "success_rate", "mean_reward"):
        if fallback in metrics:
            return float(metrics[fallback])
        if fallback in row:
            return float(row[fallback])
    return float(row["mean_reward"])


def _rng_state(device: torch.device) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state: Mapping[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def run_v3_ppo_loop(
    task: Any,
    action_map: V3UnifiedTargets,
    output_dir: Path | str,
    cfg: V3PPOConfig,
    *,
    resume_path: Path | str | None = None,
    init_weights_path: Path | str | None = None,
    metric_fn: Callable[[Mapping[str, Any]], float] | None = None,
    metadata: Mapping[str, Any] | None = None,
    stop_requested: Callable[[], bool] = lambda: False,
    symmetry_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run resumable V3 PPO training with periodic resume.pt, ONNX export, best tracking, and Watchdog."""
    if resume_path is not None and init_weights_path is not None:
        raise ValueError("Specify at most one of resume_path or init_weights_path")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % (2**32))
    random.seed(cfg.seed)

    obs = task.observe()
    ppo = build_v3_ppo(task, cfg, obs, symmetry_fn=symmetry_fn)
    watchdog = DeadPolicyWatchdog(
        metric_name=cfg.primary_metric_key,
        check_interval=cfg.watchdog_interval,
        stall_updates=cfg.watchdog_stall_updates,
        near_zero_threshold=cfg.watchdog_near_zero_threshold,
        min_delta=cfg.watchdog_min_delta,
    )

    start_update = 0
    prior_elapsed = 0.0
    best_metric = -math.inf
    best_update = 0
    resume_file = output / "resume.pt"
    if resume_path is not None:
        resolved = resume_file if str(resume_path) == "auto" else Path(resume_path)
        ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
        ppo.load(ckpt["ppo"], load_cfg=None, strict=True)
        ppo.learning_rate = float(ckpt["lr"])
        if hasattr(task, "restore") and "task" in ckpt and ckpt["task"] is not None:
            task.restore(ckpt["task"])
        if "watchdog" in ckpt:
            watchdog.restore(ckpt["watchdog"])
        if "rng" in ckpt:
            _restore_rng(ckpt["rng"], device)
        start_update = int(ckpt["update"])
        prior_elapsed = float(ckpt.get("elapsed_seconds", 0.0))
        best_metric = float(ckpt.get("best_metric", -math.inf))
        best_update = int(ckpt.get("best_update", 0))
        enforce_v3_clamped_std(ppo, cfg.min_std, cfg.max_std)
        obs = task.observe()
    elif init_weights_path is not None:
        load_v3_weights(
            ppo,
            init_weights_path,
            init_std=cfg.init_std,
            actor_scan_init_scale=cfg.actor_scan_init_scale,
            freeze_actor_extero=cfg.freeze_actor_extero,
        )
        enforce_v3_clamped_std(ppo, cfg.min_std, cfg.max_std)

    ppo.train_mode()
    if cfg.freeze_actor_extero:
        _apply_actor_extero_ops(ppo, freeze=True)
    elif cfg.actor_scan_weight_decay > 0.0 and not isinstance(ppo.actor, (V3PerceptiveConvActor, V3FootholdPerceptiveActor)):
        if _first_actor_input_linear(ppo) is None:
            raise RuntimeError(f"Could not locate {V3_OBS_DIM}-D input Linear layer on actor")
    frozen_actor = copy.deepcopy(ppo.actor.state_dict()) if cfg.critic_warmup_updates > 0 else None
    journal_path = output / "training.jsonl"
    run_meta = {"config": asdict(cfg), **(dict(metadata) if metadata else {})}
    write_json(output / "run_config.json", run_meta)

    num_envs = int(obs.batch_size[0])
    transitions_per_update = num_envs * cfg.horizon
    last_row: dict[str, Any] | None = None
    last_export: dict[str, Any] | None = None
    best_export: dict[str, Any] | None = None
    t0 = perf_counter()

    def _save_resume(update: int, elapsed: float, path: Path = resume_file) -> Path:
        payload = {
            "update": update,
            "transitions": update * transitions_per_update,
            "ppo": ppo.save(),
            "task": task.snapshot() if hasattr(task, "snapshot") else None,
            "lr": float(ppo.learning_rate),
            "entropy_coef": float(ppo.entropy_coef),
            "watchdog": watchdog.snapshot(),
            "rng": _rng_state(device),
            "elapsed_seconds": elapsed,
            "best_metric": best_metric,
            "best_update": best_update,
            "config": asdict(cfg),
        }
        _atomic_torch_save(payload, path)
        return path

    def _export_pair(onnx_path: Path, receipt_path: Path, sample_actor_obs: torch.Tensor, update: int, ckpt_path: Path) -> dict[str, Any]:
        meta = {
            **(dict(metadata) if metadata else {}),
            "arch": cfg.arch,
            "skill": cfg.skill,
            "checkpoint": str(ckpt_path),
            "checkpoint_update": int(update),
        }
        return export_v3_onnx(
            ppo.actor,
            action_map,
            onnx_path,
            sample_actor_obs,
            metadata=meta,
            receipt_path=receipt_path,
        )

    def _export_artifacts(update: int, sample_actor_obs: torch.Tensor) -> dict[str, Any]:
        ckpt_path = _save_resume(update, prior_elapsed + (perf_counter() - t0))
        numbered_onnx = output / f"actor_{update:05d}.onnx"
        numbered_receipt = output / f"policy_v3_{update:05d}.json"
        _export_pair(numbered_onnx, numbered_receipt, sample_actor_obs, update, ckpt_path)
        res_pair = _export_pair(output / "actor.onnx", output / "policy_v3.json", sample_actor_obs, update, ckpt_path)
        if update >= (cfg.total_updates // 2) and (output / "actor.onnx").is_file():
            ckpt_dir = output / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output / "actor.onnx", ckpt_dir / f"actor_u{update:04d}.onnx")
        return res_pair

    warmup = min(int(cfg.best_warmup_updates), max(1, cfg.total_updates - 1))

    for update in range(start_update + 1, cfg.total_updates + 1):
        if hasattr(task, "set_progress") and cfg.total_updates > 1:
            task.set_progress(min(1.0, (update - 1) / (cfg.total_updates - 1)))
        ppo.entropy_coef = _scheduled_entropy(cfg, update)
        cur_dagger_coef = _scheduled_dagger_coef(cfg, update)
        if hasattr(ppo, "dagger_coef"):
            ppo.dagger_coef = cur_dagger_coef

        step_start = perf_counter()
        reward_sum = torch.zeros((), device=device)
        done_sum = torch.zeros((), device=device)
        stat_sums_t: dict[str, torch.Tensor] = {}
        stat_sums_py: dict[str, float] = {}

        with torch.no_grad():
            for _ in range(cfg.horizon):
                actions = ppo.act(obs)
                step_out = task.step(actions)
                if len(step_out) == 6:
                    obs, terminal_obs, reward, done, timeout, stats = step_out
                elif len(step_out) == 5:
                    obs, terminal_obs, reward, done, timeout = step_out
                    stats = {}
                else:
                    raise ValueError(f"Expected 5 or 6 items from task.step, got {len(step_out)}")

                if cfg.use_dual_critic:
                    bootstrap_dual = ppo.critic(terminal_obs)
                    rew_task = stats.get("rew_task", reward)
                    rew_reg = stats.get("rew_reg", torch.zeros_like(reward))
                    rew_dual = torch.stack((rew_task, rew_reg), dim=-1)
                    timeout_col = timeout.float().unsqueeze(-1)
                    ppo.process_env_step(obs, rew_dual + ppo.gamma * bootstrap_dual * timeout_col, done, {})
                else:
                    bootstrap = ppo.critic(terminal_obs).squeeze(-1)
                    ppo.process_env_step(obs, reward + ppo.gamma * bootstrap * timeout, done, {})
                reward_sum += reward.sum()
                done_sum += done.sum()
                for k, v in stats.items():
                    dst_k = f"{k}_mean" if k in ("rew_task", "rew_reg") else k
                    if isinstance(v, torch.Tensor):
                        s_val = v.sum().to(device=device, dtype=torch.float32)
                        if dst_k in stat_sums_t:
                            stat_sums_t[dst_k] = stat_sums_t[dst_k] + s_val
                        else:
                            stat_sums_t[dst_k] = s_val
                    else:
                        stat_sums_py[dst_k] = stat_sums_py.get(dst_k, 0.0) + float(v)
            ppo.compute_returns(obs)

        losses = ppo.update()
        if frozen_actor is not None and update <= cfg.critic_warmup_updates:
            ppo.actor.load_state_dict(frozen_actor)
            if cfg.schedule == "adaptive":
                ppo.learning_rate = float(cfg.learning_rate)
                for param_group in ppo.optimizer.param_groups:
                    param_group["lr"] = ppo.learning_rate
            losses["critic_warmup"] = 1.0
        elif (
            cfg.actor_scan_weight_decay > 0.0
            and not cfg.freeze_actor_extero
            and not isinstance(ppo.actor, V3FootholdPerceptiveActor)
        ):
            _apply_actor_extero_ops(ppo, weight_decay=cfg.actor_scan_weight_decay)
        if cfg.freeze_actor_extero:
            _apply_actor_extero_ops(ppo, freeze=True)
        std = current_v3_actor_std(ppo)
        if not bool(ppo.actor.distribution.log_std_param.requires_grad):
            raise RuntimeError("Actor std requires_grad became False")
        if float(std.min()) < cfg.min_std - 1e-6 or float(std.max()) > cfg.max_std + 1e-6:
            raise RuntimeError(f"Actor std escaped [{cfg.min_std}, {cfg.max_std}]: [{float(std.min())}, {float(std.max())}]")

        iter_s = max(1e-9, perf_counter() - step_start)
        elapsed_s = prior_elapsed + (perf_counter() - t0)
        stat_sums: dict[str, float] = dict(stat_sums_py)
        if stat_sums_t:
            t_keys = list(stat_sums_t.keys())
            t_vals = torch.stack([stat_sums_t[k] for k in t_keys]).detach().cpu().tolist()
            for k, val in zip(t_keys, t_vals, strict=True):
                stat_sums[k] = stat_sums.get(k, 0.0) + float(val)
        task_metrics = {
            k: (v / transitions_per_update if k.endswith("_mean") else v)
            for k, v in stat_sums.items()
        }
        row: dict[str, Any] = {
            "event": "update",
            "update": update,
            "transitions": update * transitions_per_update,
            "mean_reward": float(reward_sum.item() / transitions_per_update),
            "episodes_ended": int(done_sum.item()),
            "learning_rate": float(ppo.learning_rate),
            "entropy_coef": float(ppo.entropy_coef),
            "dagger_coef": float(cur_dagger_coef),
            "std_min": float(std.min().item()),
            "std_mean": float(std.mean().item()),
            "std_max": float(std.max().item()),
            "policy_sps": float(transitions_per_update / iter_s),
            "iteration_seconds": iter_s,
            "elapsed_seconds": elapsed_s,
            "losses": {k: float(v) for k, v in losses.items()},
            "task_metrics": task_metrics,
        }
        primary = float(metric_fn(row)) if metric_fn is not None else _default_metric(row, cfg.primary_metric_key)
        row["primary_metric"] = primary
        _append_jsonl(journal_path, row)
        last_row = row
        if update == 1 or update % 25 == 0 or update == cfg.total_updates:
            extra_parts: list[str] = []
            if "lane0_flat_mean" in task_metrics:
                extra_parts.append(
                    f"lane0_flat={float(task_metrics.get('lane0_flat_mean', 0.0)):.2f} "
                    f"lane1_slope={float(task_metrics.get('lane1_slope_mean', 0.0)):.2f} "
                    f"lane2_stair={float(task_metrics.get('lane2_stair_mean', 0.0)):.2f} "
                    f"lane3_gap={float(task_metrics.get('lane3_gap_mean', 0.0)):.2f} "
                    f"lane_lvl={float(task_metrics.get('lane_lvl0_mean', 0.0)):.2f}/"
                    f"{float(task_metrics.get('lane_lvl1_mean', 0.0)):.2f}/"
                    f"{float(task_metrics.get('lane_lvl2_mean', 0.0)):.2f}/"
                    f"{float(task_metrics.get('lane_lvl3_mean', 0.0)):.2f}"
                )
            if cfg.use_dual_critic:
                extra_parts.append(
                    f"r_t={float(task_metrics.get('rew_task_mean', 0.0)):+.2f} "
                    f"r_r={float(task_metrics.get('rew_reg_mean', 0.0)):+.2f}"
                )
            if "dagger" in losses:
                extra_parts.append(f"dag={cur_dagger_coef:.2f}/{float(losses['dagger']):.4f}")
            extra_suffix = (" " + " ".join(extra_parts)) if extra_parts else ""
            print(
                f"[UPD {update:04d}/{cfg.total_updates}] sps={row['policy_sps']:.0f} "
                f"rew={row['mean_reward']:+.3f} prim={primary:.3f} "
                f"up85={float(task_metrics.get('up85_rate_mean', 0.0)):.3f} "
                f"cstd={float(task_metrics.get('curr_stand_rate_mean', 0.0)):.3f} "
                f"stand={float(task_metrics.get('stand_rate_mean', 0.0)):.3f} "
                f"t0={float(task_metrics.get('tier0_stand_rate_mean', 0.0)):.3f} "
                f"t3={float(task_metrics.get('tier3_curr_stand_rate_mean', task_metrics.get('tier3_stand_rate_mean', 0.0))):.3f} "
                f"lvl={float(task_metrics.get('curriculum_level_mean', 0.0)):.2f} "
                f"pull={float(task_metrics.get('pull_force_n_mean', 0.0)):.1f}N "
                f"std={row['std_mean']:.3f} lr={row['learning_rate']:.1e} "
                f"faults(hb/rom/sp/ovf)={int(task_metrics.get('hb_faults', 0))}/"
                f"{int(task_metrics.get('rom_faults', 0))}/"
                f"{int(task_metrics.get('sp_faults', 0))}/"
                f"{int(task_metrics.get('overflow_faults', 0))}"
                f"{extra_suffix}",
                flush=True,
            )

        if update >= warmup and math.isfinite(primary) and primary > best_metric:
            best_metric = primary
            best_update = update
            best_ckpt = _save_resume(update, elapsed_s, path=output / "best_resume.pt")
            best_export = _export_pair(
                output / "best_actor.onnx",
                output / "best_policy_v3.json",
                obs["actor"],
                update,
                best_ckpt,
            )

        if cfg.watchdog_enabled:
            abort_diag = watchdog.step(
                update,
                primary,
                extra={
                    "mean_reward": row["mean_reward"],
                    "std_min": row["std_min"],
                    "std_mean": row["std_mean"],
                    "std_max": row["std_max"],
                    "entropy_coef": row["entropy_coef"],
                    "learning_rate": row["learning_rate"],
                    "losses": row["losses"],
                },
            )
            if abort_diag is not None:
                _save_resume(update, elapsed_s)
                write_json(output / "watchdog_abort.json", abort_diag)
                raise DeadPolicyError(abort_diag)

        ending = bool(stop_requested()) or (update == cfg.total_updates)
        if update % cfg.checkpoint_interval == 0 or ending:
            _save_resume(update, elapsed_s)
        if update % cfg.export_interval == 0 or ending:
            last_export = _export_artifacts(update, obs["actor"])
        if stop_requested():
            break

    return {
        "output_dir": str(output),
        "resume_checkpoint": str(resume_file),
        "last_update": last_row["update"] if last_row else start_update,
        "last_row": last_row,
        "last_export": last_export,
        "best_update": best_update,
        "best_metric": best_metric if math.isfinite(best_metric) else None,
        "best_export": best_export,
    }


def _build_extero_probe_obs(
    batch_size: int = 64,
    *,
    seed: int = 17,
    mode: str = "locomotion",
    vx: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic batch of V3 458-D probe observations for extero sensitivity testing."""
    rng = np.random.default_rng(int(seed))
    b = int(batch_size)
    obs_base = np.zeros((b, V3_OBS_DIM), dtype=np.float32)

    phases = np.linspace(0.0, 2.0 * math.pi, b, endpoint=False, dtype=np.float32)
    # Build realistic 4-frame proprio history (64-D per frame: grav3 + angvel3 + qrel18 + qvel18 + prev18 + clk2 + c2)
    grav = np.zeros((b, 3), dtype=np.float32)
    grav[:, 0] = rng.uniform(-0.08, 0.08, size=b)
    grav[:, 1] = rng.uniform(-0.06, 0.06, size=b)
    grav[:, 2] = -np.sqrt(np.clip(1.0 - grav[:, 0] ** 2 - grav[:, 1] ** 2, 0.25, 1.0))
    ang_vel = rng.normal(0.0, 0.12, size=(b, 3)).astype(np.float32)
    qrel = rng.normal(0.0, 0.14, size=(b, V3_N_JOINTS)).astype(np.float32)
    qrel[:, :6] *= 0.25
    qvel = rng.normal(0.0, 0.60, size=(b, V3_N_JOINTS)).astype(np.float32)
    qvel[:, :6] *= 0.20
    prev_act = np.clip(rng.normal(0.0, 0.22, size=(b, V3_N_JOINTS)), -1.0, 1.0).astype(np.float32)
    prev_act[:, :6] *= 0.15
    if mode == "standup":
        grav[:, 0] = rng.uniform(-0.85, 0.85, size=b)
        grav[:, 1] = rng.uniform(-0.65, 0.65, size=b)
        grav[:, 2] = -np.sqrt(np.clip(1.0 - np.minimum(0.95, grav[:, 0] ** 2 + grav[:, 1] ** 2), 0.05, 1.0))

    for h in range(V3_HISTORY):
        off = h * V3_FRAME_DIM
        phi_h = phases - (V3_HISTORY - 1 - h) * 0.12
        obs_base[:, off : off + 3] = grav
        obs_base[:, off + 3 : off + 6] = ang_vel
        obs_base[:, off + 6 : off + 24] = qrel
        obs_base[:, off + 24 : off + 42] = qvel
        obs_base[:, off + 42 : off + 60] = prev_act
        if mode == "standup":
            obs_base[:, off + 60] = 0.0
            obs_base[:, off + 61] = 1.0
            obs_base[:, off + 62 : off + 64] = (rng.uniform(0.0, 1.0, size=(b, 2)) > 0.5).astype(np.float32)
        else:
            obs_base[:, off + 60] = np.sin(phi_h)
            obs_base[:, off + 61] = np.cos(phi_h)
            c_r = (np.sin(phi_h) >= 0.0).astype(np.float32)
            obs_base[:, off + 62] = c_r
            obs_base[:, off + 63] = 1.0 - c_r

    # 14-D command slice
    cmd = np.zeros((b, V3_COMMAND_DIM), dtype=np.float32)
    cmd[:, 3] = 0.326
    if mode == "standup":
        cmd[:, 13] = 1.0
    else:
        cmd[:, 0] = float(vx if vx is not None else (0.90 if mode == "run" else 0.45))
        cmd[:, 12] = 1.0
    obs_base[:, V3_COMMAND_SLICE] = cmd

    flat_h = float(-V3_STAND_ROOT_ABOVE_FLOOR_M)  # -0.016 m relative to root
    flat_grid = np.full((b, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY), flat_h, dtype=np.float32)

    stair_grid = flat_grid.copy()
    # +12 cm stair step directly ahead starting at x = +0.20 m (ix >= 6)
    stair_grid[:, 6:, :] = flat_h + 0.12

    gap_grid = flat_grid.copy()
    # 25 cm+ drop-off / trench ahead at x in [+0.20, +0.40] m (ix in 6..8)
    gap_grid[:, 6:9, :] = -1.0

    obs_flat = obs_base.copy()
    obs_flat[:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_flat[:, V3_HEIGHT_SCAN_SLICE] = flat_grid.reshape(b, V3_HEIGHT_SCAN_DIM)

    obs_stair = obs_base.copy()
    obs_stair[:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_stair[:, V3_HEIGHT_SCAN_SLICE] = stair_grid.reshape(b, V3_HEIGHT_SCAN_DIM)

    obs_gap = obs_base.copy()
    obs_gap[:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_gap[:, V3_HEIGHT_SCAN_SLICE] = gap_grid.reshape(b, V3_HEIGHT_SCAN_DIM)

    obs_blind_flat = obs_base.copy()
    obs_blind_flat[:, V3_EXTERO_VALID_SLICE] = 0.0
    obs_blind_flat[:, V3_HEIGHT_SCAN_SLICE] = 0.0

    obs_blind_stair = obs_base.copy()
    obs_blind_stair[:, V3_EXTERO_VALID_SLICE] = 0.0
    obs_blind_stair[:, V3_HEIGHT_SCAN_SLICE] = stair_grid.reshape(b, V3_HEIGHT_SCAN_DIM)

    return obs_flat, obs_stair, obs_gap, obs_blind_flat, obs_blind_stair


def measure_onnx_extero_sensitivity(
    onnx_path: Path | str,
    *,
    batch_size: int = 64,
    seed: int = 17,
    mode: str = "locomotion",
    vx: float | None = None,
    gate_mean_deg: float = 3.0,
    gate_max_deg: float = 12.0,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Measure exported V3 ONNX policy exteroceptive sensitivity on flat vs +12 cm stair vs 25 cm gap.

    Returns a JSON-serializable dict with `stair12cm_mean_deg`, `stair12cm_max_deg`,
    `gap25cm_mean_deg`, `gap25cm_max_deg`, `blind_diff_max_deg`, and gate diagnostics.
    """
    import onnxruntime as ort

    path = Path(onnx_path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    obs_flat, obs_stair, obs_gap, obs_blind_flat, obs_blind_stair = _build_extero_probe_obs(
        batch_size=batch_size,
        seed=seed,
        mode=mode,
        vx=vx,
    )
    out_flat = np.asarray(sess.run([out_name], {in_name: obs_flat})[0], dtype=np.float64)
    out_stair = np.asarray(sess.run([out_name], {in_name: obs_stair})[0], dtype=np.float64)
    out_gap = np.asarray(sess.run([out_name], {in_name: obs_gap})[0], dtype=np.float64)
    out_bflat = np.asarray(sess.run([out_name], {in_name: obs_blind_flat})[0], dtype=np.float64)
    out_bstair = np.asarray(sess.run([out_name], {in_name: obs_blind_stair})[0], dtype=np.float64)

    rad_to_deg = 180.0 / math.pi
    stair_diff_deg = np.abs(out_stair - out_flat) * rad_to_deg
    gap_diff_deg = np.abs(out_gap - out_flat) * rad_to_deg
    blind_diff_deg = np.abs(out_bstair - out_bflat) * rad_to_deg

    # Legs (6:18) are the primary foothold DOFs for locomotion/run; all 18 DOFs for standup.
    mean_slice = slice(0, V3_N_JOINTS) if mode == "standup" else slice(6, V3_N_JOINTS)
    stair_mean_deg = float(stair_diff_deg[:, mean_slice].mean())
    stair_max_deg = float(stair_diff_deg.max())
    gap_mean_deg = float(gap_diff_deg[:, mean_slice].mean())
    gap_max_deg = float(gap_diff_deg.max())
    blind_max_deg = float(blind_diff_deg.max())

    gate_passed = bool(
        stair_mean_deg >= float(gate_mean_deg)
        and stair_max_deg >= float(gate_max_deg)
        and gap_mean_deg >= float(gate_mean_deg)
        and gap_max_deg >= float(gate_max_deg)
        and blind_max_deg < 1e-3
    )

    result: dict[str, Any] = {
        "onnx_path": str(path),
        "input_name": in_name,
        "output_name": out_name,
        "batch_size": int(batch_size),
        "mode": str(mode),
        "vx": float(vx if vx is not None else (0.0 if mode == "standup" else (0.90 if mode == "run" else 0.45))),
        "stair12cm_mean_deg": stair_mean_deg,
        "stair12cm_max_deg": stair_max_deg,
        "gap25cm_mean_deg": gap_mean_deg,
        "gap25cm_max_deg": gap_max_deg,
        "blind_diff_max_deg": blind_max_deg,
        "stair12cm_all18_mean_deg": float(stair_diff_deg.mean()),
        "gap25cm_all18_mean_deg": float(gap_diff_deg.mean()),
        "stair12cm_leg_mean_deg": float(stair_diff_deg[:, 6:18].mean()),
        "gap25cm_leg_mean_deg": float(gap_diff_deg[:, 6:18].mean()),
        "gate_mean_deg_target": float(gate_mean_deg),
        "gate_max_deg_target": float(gate_max_deg),
        "gate_passed": gate_passed,
    }
    if out_json is not None:
        write_json(Path(out_json), result)
    return result


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Goose V3 PPO utilities (ONNX extero sensitivity probe).")
    parser.add_argument("--measure-extero", type=Path, required=True, help="Path to exported V3 actor ONNX.")
    parser.add_argument("--mode", choices=("locomotion", "run", "standup"), default="locomotion")
    parser.add_argument("--vx", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    res = measure_onnx_extero_sensitivity(
        args.measure_extero,
        batch_size=args.batch_size,
        seed=args.seed,
        mode=args.mode,
        vx=args.vx,
        out_json=args.out,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
