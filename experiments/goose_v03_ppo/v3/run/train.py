"""GPU PPO trainer for Goose V3 100 Hz Multi-Terrain Perceptive Dynamic Running (`run_v3`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Sequence

import torch

from ...plant import write_json
from ..abi import V3_EXTERO_VALID_SLICE, V3_HEIGHT_SCAN_SLICE, v3_artifacts_root
from ..common.ppo_v3 import V3_PPO_ARCHS, V3PPOConfig, run_v3_ppo_loop
from ..terrain_arena import V3DualMassTerrainWorld, V3SensorActuatorDRConfig
from .task import (
    RUN_ACTION_GAIN,
    RUN_KNEE_BEND,
    RUN_PHASE_HZ,
    V3RunTask,
    V3RunTaskConfig,
    run_symmetry_augment,
)


def build_parser() -> argparse.ArgumentParser:
    default_out = v3_artifacts_root() / "run" / "run_v3_s1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--arch", choices=V3_PPO_ARCHS, default="perceptive_conv2d")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=1200)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--critic-warmup", type=int, default=None)
    ap.add_argument("--init-curr-level", type=float, default=None)
    ap.add_argument("--action-gain", type=float, default=RUN_ACTION_GAIN)
    ap.add_argument("--knee-bend", type=float, default=RUN_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=RUN_PHASE_HZ)
    ap.add_argument("--episode-s", type=float, default=12.0)
    ap.add_argument("--blind-dropout", type=float, default=0.35)
    ap.add_argument("--include-micro-lips", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--init-std", type=float, default=None)
    ap.add_argument("--min-std", type=float, default=None)
    ap.add_argument("--max-std", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--actor-scan-init-scale", type=float, default=None)
    ap.add_argument("--actor-scan-weight-decay", type=float, default=1e-4)
    ap.add_argument("--use-symmetry", action="store_true")
    ap.add_argument("--symmetry-coeff", type=float, default=0.20)
    return ap


RUN_DEFAULT_MAX_STD: float = 0.040


def resolve_run_train_hparams(args: argparse.Namespace) -> dict[str, float | int | str | bool | None]:
    """Resolve fresh Conv2d vs warm-start/polish PPO hyperparameters cleanly."""
    arch = str(getattr(args, "arch", "perceptive_conv2d"))
    is_polish = str(args.stage) == "polish"
    is_warm = args.init_weights is not None or args.resume is not None
    is_fresh_conv = (not is_polish) and (not is_warm) and (arch == "perceptive_conv2d")

    default_init_std = 0.14 if is_fresh_conv else (0.022 if is_polish else 0.025)
    default_min_std = 0.020 if is_fresh_conv else 0.015
    default_max_std = 0.30 if is_fresh_conv else RUN_DEFAULT_MAX_STD
    default_lr = 3.0e-4 if is_fresh_conv else (5.0e-5 if is_polish else 6.0e-5)
    default_critic_warmup = 0 if is_fresh_conv else 25

    init_std = float(args.init_std) if args.init_std is not None else default_init_std
    min_std = float(args.min_std) if args.min_std is not None else default_min_std
    max_std = float(args.max_std) if getattr(args, "max_std", None) is not None else default_max_std
    if max_std < min_std:
        raise ValueError(f"max_std={max_std} must be >= min_std={min_std}")
    init_std = min(init_std, max_std)
    lr = float(args.lr) if args.lr is not None else default_lr
    critic_warmup = int(args.critic_warmup) if args.critic_warmup is not None else default_critic_warmup
    init_curr_level = (
        min(1.0, max(0.0, float(args.init_curr_level)))
        if args.init_curr_level is not None
        else (1.0 if is_polish else 0.0)
    )
    scan_init_scale = (
        float(args.actor_scan_init_scale)
        if args.actor_scan_init_scale is not None
        else (None if (is_warm or arch == "perceptive_conv2d") else 0.06)
    )
    return {
        "arch": arch,
        "init_std": init_std,
        "min_std": min_std,
        "max_std": max_std,
        "lr": lr,
        "critic_warmup": critic_warmup,
        "entropy_coef_start": 0.0012 if is_fresh_conv else 1e-4,
        "entropy_coef_end": 0.0002 if is_fresh_conv else 2e-5,
        "schedule": "fixed",
        "init_curr_level": init_curr_level,
        "override_curr_level": args.init_curr_level is not None,
        "scan_init_scale": scan_init_scale,
    }


def train_run(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    hp = resolve_run_train_hparams(args)
    arch = str(hp["arch"])
    init_std = float(hp["init_std"])
    min_std = float(hp["min_std"])
    max_std = float(hp["max_std"])
    lr = float(hp["lr"])
    critic_warmup = int(hp["critic_warmup"])
    init_level = float(hp["init_curr_level"])
    scan_init_scale = hp["scan_init_scale"]

    dr_cfg = V3SensorActuatorDRConfig(
        enabled=True,
        height_noise_std_m=0.015,
        patch_mask_prob=0.30,
        obs_lag_frames_range=(1, 2),
        blind_dropout_prob=float(args.blind_dropout),
        damping_scale_range=(0.80, 1.25),
        kp_scale_range=(0.85, 1.15),
        friction_range=(0.30, 1.60),
        push_prob_per_tick=0.015,
        tilt_max_deg=8.0,
        seed=int(args.seed),
    )
    world = V3DualMassTerrainWorld(
        int(args.num_envs),
        device=str(args.device),
        nconmax=64,
        njmax=320,
        seed=int(args.seed),
        dr=dr_cfg,
        enable_physics_dr=True,
        use_cuda_graph=True,
        include_micro_lips=bool(getattr(args, "include_micro_lips", True)),
    )
    try:
        task_cfg = V3RunTaskConfig(
            phase_hz=float(args.phase_hz),
            action_gain=float(args.action_gain),
            knee_bend=float(args.knee_bend),
            episode_s=float(args.episode_s),
            init_curr_level=init_level,
            override_curr_level=bool(hp["override_curr_level"]),
            seed=int(args.seed),
        )
        task = V3RunTask(world, task_cfg)

        # Fast 2-tick preflight check: zero overflow, finite obs/reward, exact blind zeroing
        zeros_act = torch.zeros((int(args.num_envs), 18), device=torch.device(args.device), dtype=torch.float32)
        for _ in range(2):
            obs_next, _, rew, _, _, _ = task.step(zeros_act)
            assert int((world.overflow != 0).sum().item()) == 0, "MJWarp overflow during V3RunTask 2-tick preflight!"
            assert bool(torch.isfinite(obs_next["actor"]).all()), "Non-finite actor obs during preflight!"
            assert bool(torch.isfinite(obs_next["privileged"]).all()), "Non-finite privileged obs during preflight!"
            assert bool(torch.isfinite(rew).all()), "Non-finite reward during preflight!"
        actor_t = obs_next["actor"]
        blind_rows = actor_t[:, V3_EXTERO_VALID_SLICE.start] < 0.5
        if bool(blind_rows.any()):
            assert float(actor_t[blind_rows, V3_HEIGHT_SCAN_SLICE].abs().max().item()) == 0.0
        task.reset(torch.ones(int(args.num_envs), dtype=torch.bool, device=torch.device(args.device)), stagger_phase=True)
        print("[PREFLIGHT] 2-tick GPU V3DualMassTerrainWorld Run + scan masking PASSED", flush=True)

        cfg = V3PPOConfig(
            total_updates=int(args.updates),
            horizon=int(args.horizon),
            seed=int(args.seed),
            device=str(args.device),
            skill="run",
            arch=arch,
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=init_std,
            min_std=min_std,
            max_std=max_std,
            entropy_coef_start=float(hp["entropy_coef_start"]),
            entropy_coef_end=float(hp["entropy_coef_end"]),
            schedule=str(hp["schedule"]),
            gamma=0.992,
            learning_rate=lr,
            actor_scan_init_scale=scan_init_scale,
            actor_scan_weight_decay=float(args.actor_scan_weight_decay),
            freeze_actor_extero=False,
            use_symmetry=bool(args.use_symmetry),
            symmetry_mirror_loss_coeff=float(args.symmetry_coeff),
            checkpoint_interval=50,
            export_interval=100,
            best_warmup_updates=min(max(critic_warmup + 25, 40), max(10, int(args.updates) // 4)),
            critic_warmup_updates=critic_warmup,
            watchdog_enabled=True,
            watchdog_interval=25,
            watchdog_stall_updates=250,
            primary_metric_key="primary_metric_mean",
        )
        res = run_v3_ppo_loop(
            task,
            task.actions,
            out_dir,
            cfg,
            resume_path=args.resume,
            init_weights_path=args.init_weights,
            symmetry_fn=run_symmetry_augment if args.use_symmetry else None,
            metadata={
                "skill": "run",
                "arch": arch,
                "stage": args.stage,
                "num_envs": int(args.num_envs),
                "episode_s": float(args.episode_s),
                "action_gain": float(args.action_gain),
                "knee_bend_rad": float(args.knee_bend),
                "phase_hz": float(args.phase_hz),
                "blind_dropout": float(args.blind_dropout),
                "include_micro_lips": bool(getattr(args, "include_micro_lips", True)),
            },
        )
        actor_onnx = out_dir / "actor.onnx"
        run_onnx = out_dir / "run_v3.onnx"
        if actor_onnx.is_file():
            shutil.copyfile(actor_onnx, run_onnx)
        write_json(
            out_dir / "train_summary.json",
            {
                "skill": "run",
                "stage": args.stage,
                "updates": int(res["last_update"]),
                "best_update": res.get("best_update"),
                "best_metric": res.get("best_metric"),
                "curr_level_end": float(task.curr_level),
                "last_row": res.get("last_row"),
                "run_v3_onnx": str(run_onnx),
                "policy_json": str(out_dir / "policy_v3.json"),
            },
        )
        return res
    finally:
        world.close()


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = train_run(args)
    print(
        json.dumps(
            {
                "last_update": res["last_update"],
                "best_update": res.get("best_update"),
                "best_metric": res.get("best_metric"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
