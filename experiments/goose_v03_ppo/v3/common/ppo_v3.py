"""Reusable RSL-RL 5.0.1 GPU PPO loop for Goose V3 458-D perceptive policies."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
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
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PROPRIO_DIM,
    V3UnifiedTargets,
    export_v3_onnx,
)

V3_STD_HARD_MIN = 0.015
V3_STD_HARD_MAX = 0.80
V3_PPO_ARCHS: tuple[str, ...] = ("mlp", "perceptive_conv2d")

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
    watchdog_enabled: bool = True
    watchdog_interval: int = 25
    watchdog_stall_updates: int = 200
    watchdog_near_zero_threshold: float = 1e-2
    watchdog_min_delta: float = 1e-3
    primary_metric_key: str = "primary_metric"

    def __post_init__(self) -> None:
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


def load_v3_weights(
    ppo: Any,
    ckpt_path: Path | str,
    *,
    init_std: float | None = None,
    actor_scan_init_scale: float | None = None,
    freeze_actor_extero: bool = False,
) -> None:
    """Load actor (and optional critic) weights & obs normalizers while keeping fresh optimizer & curriculum."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("ppo", ckpt) if isinstance(ckpt, dict) else ckpt
    if isinstance(state, dict) and "actor_state_dict" in state:
        ppo.actor.load_state_dict(state["actor_state_dict"], strict=True)
        if state.get("critic_state_dict") is not None:
            ppo.critic.load_state_dict(state["critic_state_dict"], strict=True)
    else:
        ppo.load(state, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False}, strict=True)
    if init_std is not None:
        reset_v3_actor_std(ppo, float(init_std))
    if actor_scan_init_scale is not None or freeze_actor_extero:
        _apply_actor_extero_ops(ppo, scale=actor_scan_init_scale, freeze=freeze_actor_extero)


def build_v3_ppo(
    task: Any,
    cfg: V3PPOConfig,
    sample_obs: TensorDict | None = None,
    *,
    symmetry_fn: Callable[..., Any] | None = None,
):
    """Build RSL-RL 5.0.1 / 5.4.x PPO for 458-D V3 actor + asymmetric privileged critic."""
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    obs = sample_obs if sample_obs is not None else task.observe()
    if obs["actor"].shape[-1] != V3_OBS_DIM:
        raise ValueError(f"Expected {V3_OBS_DIM}-D actor observations, got {tuple(obs['actor'].shape)}")

    critic_groups = ["actor", "privileged"] if "privileged" in obs.keys() else ["actor"]
    groups = {"actor": ["actor"], "critic": critic_groups}
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": cfg.init_std, "std_type": "log"}

    common = {
        "hidden_dims": list(cfg.hidden_dims),
        "activation": cfg.activation,
        "obs_normalization": cfg.obs_normalization,
    }
    if cfg.arch == "perceptive_conv2d":
        actor = V3PerceptiveConvActor(obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)
        critic = V3PerceptiveConvActor(obs, groups, "critic", 1, **common)
    else:
        actor = MLPModel(obs, groups, "actor", V3_N_JOINTS, **common, distribution_cfg=dist_cfg)
        critic = MLPModel(obs, groups, "critic", 1, **common)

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
    storage = RolloutStorage("rl", num_envs, cfg.horizon, obs, (V3_N_JOINTS,), str(cfg.device))

    ppo = PPO(
        actor,
        critic,
        storage,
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
    enforce_v3_clamped_std(ppo, cfg.min_std, cfg.max_std)
    return ppo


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
    elif cfg.actor_scan_weight_decay > 0.0 and not isinstance(ppo.actor, V3PerceptiveConvActor):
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
        return _export_pair(output / "actor.onnx", output / "policy_v3.json", sample_actor_obs, update, ckpt_path)

    warmup = min(int(cfg.best_warmup_updates), max(1, cfg.total_updates // 4))

    for update in range(start_update + 1, cfg.total_updates + 1):
        if hasattr(task, "set_progress") and cfg.total_updates > 1:
            task.set_progress(min(1.0, (update - 1) / (cfg.total_updates - 1)))
        ppo.entropy_coef = _scheduled_entropy(cfg, update)

        step_start = perf_counter()
        reward_sum = torch.zeros((), device=device)
        done_sum = torch.zeros((), device=device)
        stat_sums: dict[str, float] = {}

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

                bootstrap = ppo.critic(terminal_obs).squeeze(-1)
                ppo.process_env_step(obs, reward + ppo.gamma * bootstrap * timeout, done, {})
                reward_sum += reward.sum()
                done_sum += done.sum()
                for k, v in stats.items():
                    val = float(v.sum().item() if isinstance(v, torch.Tensor) else v)
                    stat_sums[k] = stat_sums.get(k, 0.0) + val
            ppo.compute_returns(obs)

        losses = ppo.update()
        if frozen_actor is not None and update <= cfg.critic_warmup_updates:
            ppo.actor.load_state_dict(frozen_actor)
            losses["critic_warmup"] = 1.0
        elif cfg.actor_scan_weight_decay > 0.0 and not cfg.freeze_actor_extero:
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
                f"{int(task_metrics.get('overflow_faults', 0))}",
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
