"""GPU PPO trainer for Goose V3 100 Hz Implicit-PD 3-Cargo Pickup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import torch

from ...plant import write_json
from ..abi import V3_EXTERO_VALID_SLICE, V3_HEIGHT_SCAN_SLICE, v3_artifacts_root
from ..common.ppo_v3 import V3PPOConfig, run_v3_ppo_loop
from ..terrain_arena import V3SensorActuatorDRConfig
from .task import (
    V3_PICKUP_ACTION_GAIN,
    V3_PICKUP_KNEE_BEND,
    V3_PICKUP_PHASE_HZ,
    V3PickupTask,
    pickup_symmetry_augment,
)
from .world import V3DualMassCargoWorld


def build_parser() -> argparse.ArgumentParser:
    default_out = v3_artifacts_root() / "pickup" / "pickup_v3_s1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--num-envs", type=int, default=3072)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--critic-warmup", type=int, default=None)
    ap.add_argument("--action-gain", type=float, default=V3_PICKUP_ACTION_GAIN)
    ap.add_argument("--knee-bend", type=float, default=V3_PICKUP_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=V3_PICKUP_PHASE_HZ)
    ap.add_argument("--episode-s", type=float, default=19.0)
    ap.add_argument("--blind-dropout", type=float, default=0.35)
    ap.add_argument("--init-std", type=float, default=None)
    ap.add_argument("--min-std", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--actor-scan-init-scale", type=float, default=None)
    ap.add_argument("--actor-scan-weight-decay", type=float, default=0.0005)
    ap.add_argument("--freeze-actor-extero", action="store_true")
    ap.add_argument("--bc-warmstart", action="store_true")
    ap.add_argument("--bc-epochs", type=int, default=45)
    ap.add_argument("--walk-dir", type=Path, default=None)
    ap.add_argument("--use-symmetry", action="store_true")
    ap.add_argument("--symmetry-coeff", type=float, default=0.20)
    return ap


def resolve_pickup_ppo_defaults(
    args: argparse.Namespace,
    *,
    init_weights: Path | None,
) -> dict[str, object]:
    """Resolve Pickup PPO hyperparameters with safe BC-init exploration & unfrozen extero preservation."""
    is_polish = args.stage == "polish"
    is_bc_init = (init_weights is not None) and (not is_polish)
    critic_warmup = (
        int(args.critic_warmup)
        if getattr(args, "critic_warmup", None) is not None
        else (25 if (is_bc_init and args.resume is None) else 0)
    )
    init_std = (
        float(args.init_std)
        if args.init_std is not None
        else (0.045 if is_polish else (0.018 if is_bc_init else 0.14))
    )
    min_std = (
        float(args.min_std)
        if args.min_std is not None
        else (0.015 if (is_polish or is_bc_init) else 0.018)
    )
    max_std = 0.08 if (is_polish or is_bc_init) else 0.25
    lr = (
        float(args.lr)
        if args.lr is not None
        else (7.0e-5 if is_polish else (5.0e-5 if is_bc_init else 2.2e-4))
    )
    entropy_coef_start = 8e-5 if (is_polish or is_bc_init) else 0.0008
    entropy_coef_end = 1e-5 if (is_polish or is_bc_init) else 0.0002
    scan_init_scale = (
        float(args.actor_scan_init_scale)
        if args.actor_scan_init_scale is not None
        else (None if (init_weights is not None or args.resume is not None) else 0.25)
    )
    return {
        "is_polish": is_polish,
        "is_bc_init": is_bc_init,
        "critic_warmup": critic_warmup,
        "init_std": init_std,
        "min_std": min_std,
        "max_std": max_std,
        "lr": lr,
        "entropy_coef_start": entropy_coef_start,
        "entropy_coef_end": entropy_coef_end,
        "scan_init_scale": scan_init_scale,
    }


def train_pickup(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_weights = args.init_weights
    if getattr(args, "bc_warmstart", False) and init_weights is None and args.resume is None:
        from .bc_warmstart import train_v3_bc_warmstart

        bc_res = train_v3_bc_warmstart(
            out_dir,
            epochs=int(getattr(args, "bc_epochs", 45)),
            seed=int(args.seed),
            device=str(args.device),
            walk_dir=getattr(args, "walk_dir", None),
            action_gain=float(args.action_gain),
            knee_bend=float(args.knee_bend),
            blind_dropout=float(args.blind_dropout),
        )
        init_weights = Path(bc_res["bc_ckpt"])

    hp = resolve_pickup_ppo_defaults(args, init_weights=init_weights)
    critic_warmup = int(hp["critic_warmup"])
    init_std = float(hp["init_std"])
    min_std = float(hp["min_std"])
    max_std = float(hp["max_std"])
    lr = float(hp["lr"])
    entropy_coef_start = float(hp["entropy_coef_start"])
    entropy_coef_end = float(hp["entropy_coef_end"])
    scan_init_scale = hp["scan_init_scale"]

    dr_cfg = V3SensorActuatorDRConfig(
        enabled=True,
        height_noise_std_m=0.015,
        patch_mask_prob=0.30,
        obs_lag_frames_range=(1, 2),
        blind_dropout_prob=float(args.blind_dropout),
        damping_scale_range=(0.85, 1.18),
        kp_scale_range=(0.90, 1.10),
        friction_range=(0.45, 1.35),
        push_prob_per_tick=0.0,
        tilt_max_deg=0.0,
        seed=int(args.seed),
    )
    world = V3DualMassCargoWorld(
        int(args.num_envs),
        device=str(args.device),
        nconmax=80,
        njmax=384,
        seed=int(args.seed),
        dr=dr_cfg,
        enable_physics_dr=True,
        use_cuda_graph=True,
    )
    try:
        task = V3PickupTask(
            world,
            episode_s=float(args.episode_s),
            action_gain=float(args.action_gain),
            knee_bend=float(args.knee_bend),
            phase_hz=float(args.phase_hz),
            seed=int(args.seed),
        )

        # Fast 2-tick GPU preflight check: zero overflow, finite obs/reward, blind height-scan zeroed
        zeros_act = torch.zeros((int(args.num_envs), 18), device=torch.device(args.device), dtype=torch.float32)
        for _ in range(2):
            obs_next, term_obs, rew, done, timeout, stats = task.step(zeros_act)
            assert int((world.overflow != 0).sum().item()) == 0, "MJWarp overflow during 2-tick pickup preflight!"
            assert bool(torch.isfinite(obs_next["actor"]).all()), "Non-finite actor obs during pickup preflight!"
            assert bool(torch.isfinite(obs_next["privileged"]).all()), "Non-finite privileged obs during pickup preflight!"
            assert bool(torch.isfinite(rew).all()), "Non-finite reward during pickup preflight!"
        actor_t = obs_next["actor"]
        blind_rows = actor_t[:, V3_EXTERO_VALID_SLICE.start] < 0.5
        if bool(blind_rows.any()):
            max_blind_scan = float(actor_t[blind_rows, V3_HEIGHT_SCAN_SLICE].abs().max().item())
            assert max_blind_scan == 0.0, f"Blind scan was not zeroed cleanly: {max_blind_scan}"
        task.reset(torch.ones(int(args.num_envs), dtype=torch.bool, device=torch.device(args.device)))
        print("[PREFLIGHT] 2-tick GPU V3DualMassCargoWorld Pickup + scan masking PASSED", flush=True)

        cfg = V3PPOConfig(
            total_updates=int(args.updates),
            horizon=int(args.horizon),
            seed=int(args.seed),
            device=str(args.device),
            skill="pickup",
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=init_std,
            min_std=min_std,
            max_std=max_std,
            entropy_coef_start=entropy_coef_start,
            entropy_coef_end=entropy_coef_end,
            schedule="fixed",
            gamma=0.994,
            learning_rate=lr,
            actor_scan_init_scale=scan_init_scale,
            actor_scan_weight_decay=float(args.actor_scan_weight_decay),
            freeze_actor_extero=bool(args.freeze_actor_extero),
            use_symmetry=bool(args.use_symmetry),
            symmetry_mirror_loss_coeff=float(args.symmetry_coeff),
            checkpoint_interval=50,
            export_interval=100,
            best_warmup_updates=min(max(critic_warmup + 25, 40), max(10, int(args.updates) // 4)),
            critic_warmup_updates=critic_warmup,
            watchdog_enabled=True,
            watchdog_interval=25,
            watchdog_stall_updates=300,
            primary_metric_key="primary_metric_mean",
        )
        res = run_v3_ppo_loop(
            task,
            task.actions,
            out_dir,
            cfg,
            resume_path=args.resume,
            init_weights_path=init_weights,
            symmetry_fn=pickup_symmetry_augment if args.use_symmetry else None,
            metadata={
                "stage": args.stage,
                "num_envs": int(args.num_envs),
                "episode_s": float(args.episode_s),
                "action_gain": float(args.action_gain),
                "knee_bend_rad": float(args.knee_bend),
                "phase_hz": float(args.phase_hz),
                "blind_dropout": float(args.blind_dropout),
            },
        )
        actor_onnx = out_dir / "actor.onnx"
        pickup_onnx = out_dir / "pickup_v3.onnx"
        if actor_onnx.is_file():
            shutil.copyfile(actor_onnx, pickup_onnx)
        write_json(
            out_dir / "train_summary.json",
            {
                "stage": args.stage,
                "updates": int(res["last_update"]),
                "best_update": res.get("best_update"),
                "best_metric": res.get("best_metric"),
                "last_row": res.get("last_row"),
                "pickup_v3_onnx": str(pickup_onnx),
                "policy_json": str(out_dir / "policy_v3.json"),
            },
        )
        return res
    finally:
        world.close()


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = train_pickup(args)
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
