"""Train V2 unified Walk policy (Stage 1 GPU DRFastWorld + Stage 2 CPU terrain fine-tune)."""

from __future__ import annotations

import argparse
import os
import signal
import time
from pathlib import Path
from typing import Any

import torch

from ... import gpu
from ..common.abi import export_v2_onnx, shared_artifacts_root
from ..common.ppo_loop import PPOConfig, run_ppo_loop
from ..common.terrain_gpu import DRConfig, DRFastWorld
from .mirror import walk_symmetry_cfg
from .task import WALK_PHASE_HZ, WalkTask, default_walk_targets


def build_walk_dr_config(*, seed: int = 17, enable_dr: bool = True) -> DRConfig:
    """Domain randomization matched to flat + 5mm/10mm terrain robustness without stacked impulses."""
    return DRConfig(
        enabled=enable_dr,
        friction_range=(0.40, 1.15),
        foot_height_range_m=(-0.010, 0.011),
        spawn_z_jitter_m=0.003,
        impulse_prob_per_tick=0.0,  # WalkTask injects explicit 10% BW lateral pushes consistently across GPU/CPU.
        seed=seed,
    )


def prepare_staged_init_checkpoint(
    source_ckpt: Path,
    staged_ckpt: Path,
    *,
    learning_rate: float,
    min_std_floor: float = 0.08,
) -> Path:
    """Strip Stage 1 GPU task snapshot and reset update counter for Stage 2 fine-tuning."""
    ckpt = torch.load(source_ckpt, map_location="cpu", weights_only=False)
    ppo_state = ckpt["ppo"]
    actor_sd = ppo_state.get("actor_state_dict", {})
    log_std_key = "distribution.log_std_param"
    if log_std_key in actor_sd:
        floor_log = float(torch.log(torch.tensor(min_std_floor)).item())
        actor_sd[log_std_key] = torch.clamp(actor_sd[log_std_key], min=floor_log)

    staged = {
        "update": 0,
        "transitions": 0,
        "ppo": ppo_state,
        "task": None,
        "lr": float(learning_rate),
        "elapsed_seconds": 0.0,
    }
    staged_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = staged_ckpt.with_suffix(".pt.tmp")
    torch.save(staged, tmp_path)
    os.replace(tmp_path, staged_ckpt)
    return staged_ckpt


def export_named_walk_policy(
    ckpt_path: Path,
    sample_obs: torch.Tensor,
    dest_onnx: Path,
    *,
    device: str = "cpu",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a clean `locomotion_walk.onnx` + `policy.json` from any resume.pt checkpoint."""
    from ...plant import NativeWorld
    from .task import WalkTask

    dummy_world = gpu.VectorWorld(4, device=device, backend="cpu", workers=1)
    try:
        dummy_task = WalkTask(dummy_world, training=False)
        cfg = PPOConfig(device=device, skill="walk", phase_hz=WALK_PHASE_HZ)
        from ..common.ppo_loop import build_v2_ppo

        obs_td = dummy_task.observe()
        ppo = build_v2_ppo(dummy_task, cfg, obs_td)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ppo.load(ckpt["ppo"], load_cfg=None, strict=True)
        action_map = default_walk_targets(NativeWorld("light", hot=False).spec)
        return export_v2_onnx(
            ppo.actor,
            action_map,
            dest_onnx,
            sample_obs,
            skill="walk",
            phase_hz=WALK_PHASE_HZ,
            metadata=metadata,
            receipt_path=dest_onnx.with_name("policy.json"),
            checkpoint_path=ckpt_path,
            checkpoint_update=int(ckpt.get("update", 0)),
        )
    finally:
        if hasattr(dummy_world, "close"):
            dummy_world.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Goose V0.3R3 V2 unified walk policy.")
    p.add_argument("--backend", choices=("gpu_dr", "cpu_terrain"), default="gpu_dr")
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cpu-exact-contacts", action="store_true", help="Enable exact contact sensing on CPU terrain world.")
    p.add_argument("--total-updates", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--desired-kl", type=float, default=None)
    p.add_argument("--schedule", choices=("adaptive", "fixed"), default=None)
    p.add_argument("--clip-param", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None, help="Resume exact same stage (pass 'auto' or .pt path).")
    p.add_argument("--init-checkpoint", type=Path, default=None, help="Initialize Stage 2 weights from Stage 1 .pt.")
    p.add_argument("--checkpoint-interval", type=int, default=25)
    p.add_argument("--export-interval", type=int, default=50)
    p.add_argument("--mirror-loss-coeff", type=float, default=2.0)
    p.add_argument("--disable-dr", action="store_true")
    p.add_argument("--episode-steps", type=int, default=900)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.backend == "gpu_dr":
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        num_envs = int(args.num_envs or 4096)
        total_updates = int(args.total_updates or 1500)
        horizon = int(args.horizon or 24)
        lr = float(args.lr or 3e-4)
        entropy_start, entropy_end = (0.0005, 0.0002) if args.init_checkpoint else (0.004, 0.0005)
        desired_kl = float(args.desired_kl or 0.012)
        min_std = 0.05
        init_std = 0.16
        default_dir = shared_artifacts_root() / "walk" / "stage1_gpu"
    else:
        device = "cpu"
        num_envs = int(args.num_envs or 160)
        total_updates = int(args.total_updates or 60)
        horizon = int(args.horizon or 64)
        lr = float(args.lr or 6.0e-6)
        entropy_start, entropy_end = 0.0002, 0.0001
        desired_kl = float(args.desired_kl or 0.015)
        min_std = 0.05
        init_std = 0.12
        default_dir = shared_artifacts_root() / "walk" / "stage2_terrain"
        torch.set_num_threads(1)

    output_dir = Path(args.output_dir or default_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stop_flag = {"triggered": False}

    def _handle_sig(signum: int, _frame: Any) -> None:
        stop_flag["triggered"] = True

    signal.signal(signal.SIGTERM, _handle_sig)

    world: Any = None
    try:
        if args.backend == "gpu_dr":
            dr_cfg = build_walk_dr_config(seed=args.seed, enable_dr=not args.disable_dr)
            world = DRFastWorld(num_envs, device=device, dr=dr_cfg)
        else:
            if args.cpu_exact_contacts:
                from ...cpu import CPUVectorWorld
                from ...terrain import terrain_ids

                corners = (("light", False), ("light", True), ("heavy", False), ("heavy", True))
                mild_ids = terrain_ids("train", ("mild",))
                mod_ids = terrain_ids("train", ("moderate",))
                cases = []
                for idx in range(num_envs):
                    mass, hot = corners[idx % len(corners)]
                    c_idx = idx // len(corners)
                    slot = c_idx % 10
                    if slot < 1:
                        sc = "flat"
                    elif slot < 3:
                        sc = mild_ids[c_idx % len(mild_ids)]
                    else:
                        sc = mod_ids[c_idx % len(mod_ids)]
                    cases.append((mass, hot, sc))
                world = CPUVectorWorld(
                    num_envs,
                    torch.device("cpu"),
                    cases,
                    workers=args.workers,
                    measure_support=True,
                    measure_exact=True,
                )
            else:
                world = gpu.VectorWorld(
                    num_envs,
                    device="cpu",
                    backend="cpu",
                    scene="terrain",
                    seed=args.seed,
                    workers=args.workers,
                )

        action_map = default_walk_targets(world.spec)
        task = WalkTask(
            world,
            action_map=action_map,
            phase_hz=WALK_PHASE_HZ,
            episode_steps=args.episode_steps,
            seed=args.seed,
            training=True,
            min_progress=(0.20 if args.backend == "gpu_dr" else 1.0) if args.init_checkpoint is not None else 0.0,
        )
        is_stage2 = args.backend == "cpu_terrain"
        sym_cfg = walk_symmetry_cfg(
            task.action_map,
            mirror_loss_coeff=args.mirror_loss_coeff,
            use_data_augmentation=False,
        )

        resume_arg: Path | str | None = args.resume
        if args.init_checkpoint is not None:
            if resume_arg is not None:
                raise ValueError("Specify at most one of --resume or --init-checkpoint")
            resume_arg = prepare_staged_init_checkpoint(
                Path(args.init_checkpoint),
                output_dir / "init_staged.pt",
                learning_rate=lr,
                min_std_floor=0.10 if args.backend == "gpu_dr" else 0.05,
            )
        cfg = PPOConfig(
            total_updates=total_updates,
            horizon=horizon,
            seed=args.seed,
            device=device,
            skill="walk",
            phase_hz=WALK_PHASE_HZ,
            num_learning_epochs=int(args.epochs or (2 if is_stage2 else 5)),
            num_mini_batches=2 if is_stage2 else 4,
            clip_param=float(args.clip_param if args.clip_param is not None else (0.04 if is_stage2 else 0.2)),
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            use_rnn=False,
            init_std=init_std,
            min_std=min_std,
            max_std=0.80,
            entropy_coef_start=entropy_start,
            entropy_coef_end=entropy_end,
            desired_kl=desired_kl,
            schedule=args.schedule or ("fixed" if is_stage2 else "adaptive"),
            learning_rate=lr,
            checkpoint_interval=args.checkpoint_interval,
            export_interval=args.export_interval,
            watchdog_enabled=args.backend == "gpu_dr",
            watchdog_interval=25,
            watchdog_stall_updates=200,
            watchdog_near_zero_threshold=1e-2,
            watchdog_min_delta=1e-3,
            primary_metric_key="walk_progress_mean",
        )
        meta = {
            "backend": args.backend,
            "num_envs": num_envs,
            "knee_bend_center": float(task.action_map.knee_bend),
            "action_gain": float(task.action_map.action_gain),
            "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        }
        t_start = time.monotonic()
        result = run_ppo_loop(
            task,
            task.action_map,
            output_dir,
            cfg,
            resume_path=resume_arg,
            symmetry_cfg=sym_cfg,
            metadata=meta,
            stop_requested=lambda: stop_flag["triggered"],
        )
        print(
            f"[walk-train] finished backend={args.backend} updates={result.get('last_update')} "
            f"elapsed={time.monotonic() - t_start:.1f}s out={output_dir}",
            flush=True,
        )
        return result
    finally:
        if world is not None and hasattr(world, "close"):
            world.close()


if __name__ == "__main__":
    main()
