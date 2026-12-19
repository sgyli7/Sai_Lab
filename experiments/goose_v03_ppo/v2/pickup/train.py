"""GPU PPO training entrypoint for 3-cargo Goose V2 pickup (`CF_IMPLICIT_KD`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..common.abi import shared_artifacts_root
from ..common.ppo_loop import PPOConfig, run_ppo_loop
from .bc_warmstart import train_bc_warmstart
from .task import PICKUP_SCALE, PickupTask, pickup_symmetry_fn


def _enforce_thermal_guard(allow_local_gpu: bool) -> None:
    """Prevent accidental heavy local GB10 GPU training (run on Colab --high-mem per #112)."""
    if allow_local_gpu or os.environ.get("GOOSE_ALLOW_LOCAL_GB10") == "1":
        return
    if Path("/content").is_dir():
        return
    raise RuntimeError(
        "Refusing heavy local GB10 GPU run due to #112 thermal rule. "
        "Run via `experiments/goose_v03_ppo/v2/pickup/colab_job.py` on Colab --high-mem "
        "(or pass --allow-local-gpu only for emergency tiny checks)."
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", default="iter1_cf_pickup")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--num-envs", type=int, default=3072)
    p.add_argument("--total-updates", type=int, default=500)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--desired-kl", type=float, default=0.005)
    p.add_argument("--init-std", type=float, default=0.055)
    p.add_argument("--min-std", type=float, default=0.05)
    p.add_argument("--max-std", type=float, default=0.14)
    p.add_argument("--entropy-start", type=float, default=0.0004)
    p.add_argument("--entropy-end", type=float, default=0.0001)
    p.add_argument("--gamma", type=float, default=0.994)
    p.add_argument("--action-gain", type=float, default=0.18)
    p.add_argument("--knee-bend", type=float, default=0.30)
    p.add_argument("--checkpoint-interval", type=int, default=50)
    p.add_argument("--export-interval", type=int, default=50)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--bc-warmstart", action="store_true")
    p.add_argument("--bc-epochs", type=int, default=50)
    p.add_argument("--bc-scale", type=float, default=1.0)
    p.add_argument("--critic-warmup-updates", type=int, default=16)
    p.add_argument("--walk-dir", type=Path, default=None)
    p.add_argument("--symmetry", action="store_true", help="Enable sagittal L/R mirror symmetry (off by default to avoid non-cyclic y=0 gait deadlock)")
    p.add_argument("--no-symmetry", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Run a short 40-update sanity training check")
    p.add_argument("--allow-local-gpu", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _enforce_thermal_guard(args.allow_local_gpu)

    total_updates = 40 if args.smoke else int(args.total_updates)
    ckpt_interval = 20 if args.smoke else int(args.checkpoint_interval)
    exp_interval = 20 if args.smoke else int(args.export_interval)

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = shared_artifacts_root() / "pickup" / args.run_name

    task = PickupTask(
        num_envs=args.num_envs,
        device="cuda:0",
        cf_implicit_beak_kd=True,
        seed=args.seed,
        action_gain=args.action_gain,
        knee_bend=args.knee_bend,
    )

    cfg = PPOConfig(
        total_updates=total_updates,
        horizon=args.horizon,
        seed=args.seed,
        device="cuda:0",
        skill="pickup",
        phase_hz=0.0,
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        use_rnn=False,
        init_std=args.init_std,
        min_std=args.min_std,
        max_std=args.max_std,
        entropy_coef_start=args.entropy_start,
        entropy_coef_end=args.entropy_end,
        desired_kl=args.desired_kl,
        schedule="adaptive",
        learning_rate=args.lr,
        num_learning_epochs=4,
        num_mini_batches=8,
        clip_param=0.12,
        gamma=args.gamma,
        lam=0.95,
        checkpoint_interval=ckpt_interval,
        export_interval=exp_interval,
        watchdog_enabled=True,
        watchdog_interval=25,
        watchdog_stall_updates=400,
        watchdog_near_zero_threshold=1e-2,
        watchdog_min_delta=1e-3,
        primary_metric_key="stage_progress_mean",
    )

    use_symmetry = bool(args.symmetry and not args.no_symmetry)
    symmetry_cfg = (
        {
            "data_augmentation_func": pickup_symmetry_fn,
            "use_data_augmentation": True,
            "use_mirror_loss": False,
        }
        if use_symmetry
        else None
    )

    metadata = {
        "plant_mode": "CF_IMPLICIT_KD_COUNTERFACTUAL",
        "cf_implicit_beak_kd": True,
        "pickup_scale": list(PICKUP_SCALE),
        "action_gain": args.action_gain,
        "knee_bend": args.knee_bend,
        "num_envs": args.num_envs,
        "symmetry": use_symmetry,
    }

    resume_path = args.resume
    if args.bc_warmstart and resume_path is None and not args.smoke:
        bc_ckpt = train_bc_warmstart(
            out_dir,
            num_envs=args.num_envs,
            horizon=args.horizon,
            epochs=args.bc_epochs,
            init_std=args.init_std,
            min_std=args.min_std,
            max_std=args.max_std,
            ppo_lr=args.lr,
            ppo_updates=total_updates,
            seed=args.seed,
            device="cuda:0",
            walk_dir=args.walk_dir,
            dataset_scale=args.bc_scale,
            critic_warmup_updates=args.critic_warmup_updates,
            use_symmetry=use_symmetry,
            existing_task=task,
        )
        torch.cuda.empty_cache()
        resume_path = str(bc_ckpt)

    result = run_ppo_loop(
        task,
        task.action_map,
        out_dir,
        cfg,
        resume_path=resume_path,
        symmetry_cfg=symmetry_cfg,
        metadata=metadata,
    )
    print(f"Training complete: last_update={result['last_update']} output_dir={result['output_dir']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
