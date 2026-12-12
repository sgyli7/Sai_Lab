"""Reusable RSL-RL 5.0.1 / 5.4.x GPU PPO loop with std clamping, entropy annealing, and Dead-Policy Watchdog."""

from __future__ import annotations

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
from ...policy import N_JOINTS
from .abi import UnifiedTargets, V2_OBS_DIM, export_v2_onnx

STD_HARD_MIN = 0.05
STD_HARD_MAX = 0.80


class DeadPolicyError(RuntimeError):
    """Raised cleanly when the Dead-Policy Watchdog detects stalled near-zero progress."""

    def __init__(self, diagnostics: dict[str, Any]) -> None:
        self.diagnostics = diagnostics
        super().__init__(
            f"Dead-Policy Watchdog aborted at update {diagnostics['update']}: "
            f"{diagnostics['reason']} ({diagnostics['metric_name']}={diagnostics['latest_value']:.6g})"
        )


@dataclass(frozen=True)
class PPOConfig:
    total_updates: int = 500
    horizon: int = 24
    seed: int = 17
    device: str = "cuda:0"
    skill: str = "walk"
    phase_hz: float = 0.0

    # Network architecture
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    activation: str = "elu"
    obs_normalization: bool = True
    use_rnn: bool = False
    rnn_type: str = "lstm"
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 1

    # Exploration & PPO hyperparameters
    init_std: float = 0.25
    min_std: float = STD_HARD_MIN
    max_std: float = STD_HARD_MAX
    entropy_coef_start: float = 0.005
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

    # Checkpointing, export & Dead-Policy Watchdog
    checkpoint_interval: int = 25
    export_interval: int = 50
    watchdog_enabled: bool = True
    watchdog_interval: int = 25
    watchdog_stall_updates: int = 150
    watchdog_near_zero_threshold: float = 1e-2
    watchdog_min_delta: float = 1e-3
    primary_metric_key: str = "primary_metric"

    def __post_init__(self) -> None:
        if self.total_updates < 1 or self.horizon < 1:
            raise ValueError("total_updates and horizon must be positive")
        if self.min_std < STD_HARD_MIN or self.max_std > STD_HARD_MAX or self.min_std > self.max_std:
            raise ValueError(
                f"Action std bounds [{self.min_std}, {self.max_std}] must stay inside [{STD_HARD_MIN}, {STD_HARD_MAX}]"
            )
        if not (self.min_std <= self.init_std <= self.max_std):
            raise ValueError(f"init_std={self.init_std} must lie inside [{self.min_std}, {self.max_std}]")
        if self.entropy_coef_start <= 0.0 or self.entropy_coef_end <= 0.0:
            raise ValueError("entropy_coef_start and entropy_coef_end must remain strictly positive")
        if self.desired_kl <= 0.0:
            raise ValueError("desired_kl must be positive")
        if self.watchdog_interval < 1 or self.watchdog_stall_updates < self.watchdog_interval:
            raise ValueError("watchdog_stall_updates must be >= watchdog_interval >= 1")


class DeadPolicyWatchdog:
    """Checks primary metric every `check_interval` updates and aborts on 150-update near-zero stall."""

    def __init__(
        self,
        *,
        metric_name: str = "primary_metric",
        check_interval: int = 25,
        stall_updates: int = 150,
        near_zero_threshold: float = 1e-2,
        min_delta: float = 1e-3,
    ) -> None:
        if check_interval < 1 or stall_updates < check_interval:
            raise ValueError("stall_updates must be >= check_interval >= 1")
        self.metric_name = metric_name
        self.check_interval = int(check_interval)
        self.stall_updates = int(stall_updates)
        self.near_zero_threshold = float(near_zero_threshold)
        self.min_delta = float(min_delta)
        self.required_checks = max(2, self.stall_updates // self.check_interval)
        self.history: list[tuple[int, float]] = []
        self.best_value: float = -math.inf

    def snapshot(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "check_interval": self.check_interval,
            "stall_updates": self.stall_updates,
            "near_zero_threshold": self.near_zero_threshold,
            "min_delta": self.min_delta,
            "history": list(self.history),
            "best_value": self.best_value,
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        self.history = [(int(u), float(v)) for u, v in state.get("history", [])]
        self.best_value = float(state.get("best_value", -math.inf))

    def step(self, update: int, value: float, extra: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """Record/evaluate metric if `update` is on a check boundary; return diagnostics dict on abort else None."""
        val = float(value)
        if not math.isfinite(val):
            return self._build_diag(update, val, "nonfinite_primary_metric", extra)
        if update % self.check_interval != 0:
            return None

        self.history.append((int(update), val))
        if val > self.best_value:
            self.best_value = val

        if len(self.history) < self.required_checks:
            return None
        window = self.history[-self.required_checks :]
        span_updates = window[-1][0] - window[0][0] + self.check_interval
        if span_updates < self.stall_updates:
            return None

        vals = [v for _, v in window]
        max_abs = max(abs(v) for v in vals)
        spread = max(vals) - min(vals)
        if max_abs <= self.near_zero_threshold:
            return self._build_diag(update, val, "stalled_at_near_zero_progress", extra, window=window)
        if spread <= self.min_delta and max(vals) <= self.near_zero_threshold:
            return self._build_diag(update, val, "zero_progress_flatline", extra, window=window)
        return None

    def _build_diag(
        self,
        update: int,
        latest: float,
        reason: str,
        extra: Mapping[str, Any] | None,
        window: list[tuple[int, float]] | None = None,
    ) -> dict[str, Any]:
        return {
            "event": "watchdog_abort",
            "update": int(update),
            "metric_name": self.metric_name,
            "latest_value": latest if math.isfinite(latest) else None,
            "best_value": self.best_value if math.isfinite(self.best_value) else None,
            "reason": reason,
            "check_interval": self.check_interval,
            "stall_updates": self.stall_updates,
            "near_zero_threshold": self.near_zero_threshold,
            "min_delta": self.min_delta,
            "window": [{"update": u, "value": v} for u, v in (window or self.history[-self.required_checks :])],
            "diagnostics": dict(extra or {}),
        }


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


def _resolve_symmetry_for_installed_rsl(symmetry_cfg: dict[str, Any] | None, task: Any) -> dict[str, Any] | None:
    if symmetry_cfg is None:
        return None
    import rsl_rl.extensions as ext

    cfg = dict(symmetry_cfg)
    if hasattr(ext, "Symmetry"):
        # rsl-rl-lib >= 5.2 uses Symmetry(**cfg) expecting "env"
        cfg.pop("_env", None)
        cfg.setdefault("env", task)
    else:
        # rsl-rl-lib 5.0.1 expects "_env" in symmetry_cfg
        env_obj = cfg.pop("env", task)
        cfg.setdefault("_env", env_obj)
    return cfg


def enforce_learnable_clamped_std(ppo: Any, min_std: float = STD_HARD_MIN, max_std: float = STD_HARD_MAX) -> None:
    """Guarantee actor std remains learnable (requires_grad=True) and clamped in [min_std, max_std]."""
    if min_std < STD_HARD_MIN or max_std > STD_HARD_MAX or min_std > max_std:
        raise ValueError(f"Requested std bounds [{min_std}, {max_std}] violate [{STD_HARD_MIN}, {STD_HARD_MAX}]")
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


def current_actor_std(ppo: Any) -> torch.Tensor:
    dist = ppo.actor.distribution
    if hasattr(dist, "log_std_param"):
        return dist.log_std_param.detach().exp()
    return dist.std_param.detach()


def build_v2_ppo(
    task: Any,
    cfg: PPOConfig,
    sample_obs: TensorDict | None = None,
    *,
    symmetry_cfg: dict[str, Any] | None = None,
):
    """Build RSL-RL 5.0.1 / 5.4.x PPO with asymmetric critic and clamped learnable std."""
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel, RNNModel
    from rsl_rl.storage import RolloutStorage

    obs = sample_obs if sample_obs is not None else task.observe()
    if obs["actor"].shape[-1] != V2_OBS_DIM:
        raise ValueError(f"Expected {V2_OBS_DIM}-D actor observations, got {tuple(obs['actor'].shape)}")

    critic_groups = ["actor", "privileged"] if "privileged" in obs.keys() else ["actor"]
    groups = {"actor": ["actor"], "critic": critic_groups}
    # Pass only init_std and std_type so both rsl-rl-lib 5.0.1 and 5.4.x accept distribution_cfg.
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": cfg.init_std, "std_type": "log"}

    model_cls = RNNModel if cfg.use_rnn else MLPModel
    extra_model_kwargs: dict[str, Any] = (
        {
            "rnn_type": cfg.rnn_type,
            "rnn_hidden_dim": cfg.rnn_hidden_dim,
            "rnn_num_layers": cfg.rnn_num_layers,
        }
        if cfg.use_rnn
        else {}
    )
    common = {
        "hidden_dims": list(cfg.hidden_dims),
        "activation": cfg.activation,
        "obs_normalization": cfg.obs_normalization,
        **extra_model_kwargs,
    }
    actor = model_cls(obs, groups, "actor", N_JOINTS, **common, distribution_cfg=dist_cfg)
    critic = model_cls(obs, groups, "critic", 1, **common)

    tail = [layer for layer in actor.mlp.modules() if isinstance(layer, torch.nn.Linear)][-1]
    torch.nn.init.zeros_(tail.weight)
    torch.nn.init.zeros_(tail.bias)

    num_envs = int(obs.batch_size[0])
    storage = RolloutStorage("rl", num_envs, cfg.horizon, obs, (N_JOINTS,), str(cfg.device))
    resolved_sym = _resolve_symmetry_for_installed_rsl(symmetry_cfg, task)
    if cfg.use_rnn and resolved_sym is not None:
        raise ValueError("Symmetry is not supported for RNN models in RSL-RL")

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
        symmetry_cfg=resolved_sym,
    )
    enforce_learnable_clamped_std(ppo, cfg.min_std, cfg.max_std)
    return ppo


def _scheduled_entropy(cfg: PPOConfig, update: int) -> float:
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
    for fallback in ("active_forward_mean_m_s", "success_rate", "mean_reward"):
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


def run_ppo_loop(
    task: Any,
    action_map: UnifiedTargets,
    output_dir: Path | str,
    cfg: PPOConfig,
    *,
    resume_path: Path | str | None = None,
    metric_fn: Callable[[Mapping[str, Any]], float] | None = None,
    symmetry_cfg: dict[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    stop_requested: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """Run resumable PPO training with periodic resume.pt, every-50 ONNX export, JSONL, and Watchdog."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % (2**32))
    random.seed(cfg.seed)

    obs = task.observe()
    ppo = build_v2_ppo(task, cfg, obs, symmetry_cfg=symmetry_cfg)
    watchdog = DeadPolicyWatchdog(
        metric_name=cfg.primary_metric_key,
        check_interval=cfg.watchdog_interval,
        stall_updates=cfg.watchdog_stall_updates,
        near_zero_threshold=cfg.watchdog_near_zero_threshold,
        min_delta=cfg.watchdog_min_delta,
    )

    start_update = 0
    prior_elapsed = 0.0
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
        enforce_learnable_clamped_std(ppo, cfg.min_std, cfg.max_std)
        obs = task.observe()

    ppo.train_mode()
    journal_path = output / "training.jsonl"
    run_meta = {"config": asdict(cfg), **(dict(metadata) if metadata else {})}
    write_json(output / "run_config.json", run_meta)

    num_envs = int(obs.batch_size[0])
    transitions_per_update = num_envs * cfg.horizon
    last_row: dict[str, Any] | None = None
    last_export: dict[str, Any] | None = None
    t0 = perf_counter()

    def _save_resume(update: int, elapsed: float) -> Path:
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
            "config": asdict(cfg),
        }
        _atomic_torch_save(payload, resume_file)
        return resume_file

    def _export_artifacts(update: int, sample_actor_obs: torch.Tensor) -> dict[str, Any]:
        ckpt_path = _save_resume(update, prior_elapsed + (perf_counter() - t0))
        numbered_onnx = output / f"actor_{update:05d}.onnx"
        numbered_receipt = output / f"policy_{update:05d}.json"
        receipt = export_v2_onnx(
            ppo.actor,
            action_map,
            numbered_onnx,
            sample_actor_obs,
            skill=cfg.skill,
            phase_hz=cfg.phase_hz,
            metadata=metadata,
            receipt_path=numbered_receipt,
            checkpoint_path=ckpt_path,
            checkpoint_update=update,
        )
        # Also publish canonical latest actor.onnx + sibling policy.json
        latest_onnx = output / "actor.onnx"
        export_v2_onnx(
            ppo.actor,
            action_map,
            latest_onnx,
            sample_actor_obs,
            skill=cfg.skill,
            phase_hz=cfg.phase_hz,
            metadata=metadata,
            receipt_path=output / "policy.json",
            checkpoint_path=ckpt_path,
            checkpoint_update=update,
        )
        return receipt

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
        # Verify std stayed learnable and within bounds
        std = current_actor_std(ppo)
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
    }
