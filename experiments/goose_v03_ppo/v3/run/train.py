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
from ..common.ppo_v3 import V3_PPO_ARCHS, V3PPOConfig, measure_onnx_extero_sensitivity, run_v3_ppo_loop
from ..terrain_arena import (
    V3_GRADED_TRAINING_TILES,
    V3_TERRAIN_CATEGORIES,
    V3DualMassTerrainWorld,
    V3SensorActuatorDRConfig,
)
from .task import (
    RUN_ACTION_GAIN,
    RUN_KNEE_BEND,
    RUN_PHASE_HZ,
    V3RunTask,
    V3RunTaskConfig,
    run_symmetry_augment,
)

RUN_PIPELINE_STAGES: tuple[str, ...] = ("legacy", "oracle_teacher", "student_dagger")


def parse_init_lane_levels(raw: str | None) -> tuple[float, float, float, float] | None:
    """Parse optional comma-separated 4-float --init-lane-levels string (e.g. '1.00,0.85,0.70,0.85')."""
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"--init-lane-levels requires 4 comma-separated floats, got {raw!r}")
    vals = tuple(min(1.0, max(0.0, float(p))) for p in parts)
    return vals  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    default_out = v3_artifacts_root() / "run" / "run_v3_s1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--pipeline-stage", choices=RUN_PIPELINE_STAGES, default="legacy")
    ap.add_argument("--arch", choices=V3_PPO_ARCHS, default="perceptive_conv2d")
    ap.add_argument("--parallel-lanes", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=1200)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--num-mini-batches", type=int, default=4)
    ap.add_argument("--max-micro-batch", type=int, default=4096)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--dagger-coef-start", type=float, default=None)
    ap.add_argument("--dagger-coef-end", type=float, default=None)
    ap.add_argument("--dagger-decay-updates", type=int, default=200)
    ap.add_argument("--critic-warmup", type=int, default=None)
    ap.add_argument("--init-curr-level", type=float, default=None)
    ap.add_argument("--init-lane-levels", type=str, default=None)
    ap.add_argument("--brake-polish", action="store_true")
    ap.add_argument("--action-gain", type=float, default=RUN_ACTION_GAIN)
    ap.add_argument("--knee-bend", type=float, default=RUN_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=RUN_PHASE_HZ)
    ap.add_argument("--episode-s", type=float, default=12.0)
    ap.add_argument("--blind-dropout", type=float, default=None)
    ap.add_argument("--height-noise-std", type=float, default=None)
    ap.add_argument("--patch-mask-prob", type=float, default=None)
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


def resolve_run_train_hparams(args: argparse.Namespace) -> dict[str, object]:
    """Resolve fresh Conv2d/Foothold, Teacher-Student DAgger, and warm-start/polish PPO hyperparameters cleanly."""
    pipeline_stage = str(getattr(args, "pipeline_stage", "legacy"))
    is_teacher = pipeline_stage == "oracle_teacher"
    is_student = pipeline_stage == "student_dagger"
    raw_arch = str(getattr(args, "arch", "perceptive_conv2d"))
    arch = "foothold_conv2d" if (pipeline_stage in ("oracle_teacher", "student_dagger") and raw_arch == "perceptive_conv2d") else raw_arch
    parallel_arg = getattr(args, "parallel_lanes", None)
    parallel_lanes = (
        bool(parallel_arg)
        if parallel_arg is not None
        else bool(is_teacher or is_student or arch == "foothold_conv2d")
    )

    is_polish = str(args.stage) == "polish"
    brake_polish = bool(getattr(args, "brake_polish", False))
    teacher_ckpt = getattr(args, "teacher_ckpt", None)
    # R3: student_dagger auto-initializes student weights from teacher_ckpt when --init-weights & --resume are omitted
    effective_init_weights = (
        args.init_weights
        if args.init_weights is not None
        else (teacher_ckpt if (is_student and args.resume is None and teacher_ckpt is not None) else None)
    )
    is_warm = effective_init_weights is not None or args.resume is not None
    is_warm_teacher = (not is_polish) and is_teacher and (effective_init_weights is not None)
    is_warm_student = (not is_polish) and is_student and (effective_init_weights is not None)
    is_fresh_conv = (not is_polish) and (not is_warm) and (arch in ("perceptive_conv2d", "foothold_conv2d"))

    default_init_std = (
        0.13
        if is_warm_teacher
        else (
            0.060
            if brake_polish
            else (
                0.055
                if is_warm_student
                else ((0.10 if is_student else 0.14) if is_fresh_conv else (0.022 if is_polish else 0.025))
            )
        )
    )
    default_min_std = 0.040 if is_warm_teacher else (0.030 if brake_polish else (0.020 if (is_fresh_conv or is_warm_student) else 0.015))
    default_max_std = (
        0.24
        if is_warm_teacher
        else (0.14 if (is_warm_student or brake_polish) else (0.30 if is_fresh_conv else RUN_DEFAULT_MAX_STD))
    )
    default_lr = (
        2.2e-4
        if is_warm_teacher
        else (1.0e-4 if brake_polish else (1.2e-4 if is_warm_student else (3.0e-4 if is_fresh_conv else (5.0e-5 if is_polish else 6.0e-5))))
    )
    default_critic_warmup = 15 if brake_polish else (20 if (is_warm_teacher or is_warm_student) else (0 if is_fresh_conv else 25))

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
    init_lane_levels = parse_init_lane_levels(getattr(args, "init_lane_levels", None))
    scan_init_scale = (
        float(args.actor_scan_init_scale)
        if args.actor_scan_init_scale is not None
        else (None if (is_warm or arch in ("perceptive_conv2d", "foothold_conv2d")) else 0.06)
    )
    scan_weight_decay = 0.0 if (arch == "foothold_conv2d" or is_teacher or is_student) else float(args.actor_scan_weight_decay)

    bd_arg = getattr(args, "blind_dropout", None)
    blind_dropout = float(bd_arg) if bd_arg is not None else (0.0 if is_teacher else (0.15 if is_student else 0.35))
    hn_arg = getattr(args, "height_noise_std", None)
    height_noise_std = float(hn_arg) if hn_arg is not None else (0.002 if is_teacher else (0.012 if is_student else 0.015))
    pm_arg = getattr(args, "patch_mask_prob", None)
    patch_mask_prob = float(pm_arg) if pm_arg is not None else (0.0 if is_teacher else (0.20 if is_student else 0.30))

    use_dagger = bool(is_student or teacher_ckpt is not None)
    dag_start_arg = getattr(args, "dagger_coef_start", None)
    dag_end_arg = getattr(args, "dagger_coef_end", None)
    dagger_coef_start = float(dag_start_arg) if dag_start_arg is not None else (1.0 if use_dagger else 0.0)
    dagger_coef_end = float(dag_end_arg) if dag_end_arg is not None else 0.0
    dagger_decay_updates = int(getattr(args, "dagger_decay_updates", 200))

    if is_teacher:
        friction_range = (0.55, 1.25)
        kp_scale_range = (0.95, 1.05)
        damping_scale_range = (0.95, 1.05)
        obs_lag_frames_range = (0, 0)
        stumble_dr_enabled = False
    elif is_student:
        friction_range = (0.30, 1.40)
        kp_scale_range = (0.85, 1.15)
        damping_scale_range = (0.85, 1.15)
        obs_lag_frames_range = (1, 2)
        stumble_dr_enabled = True
    else:
        friction_range = (0.30, 1.60)
        kp_scale_range = (0.85, 1.15)
        damping_scale_range = (0.80, 1.25)
        obs_lag_frames_range = (1, 2)
        stumble_dr_enabled = True

    return {
        "pipeline_stage": pipeline_stage,
        "arch": arch,
        "parallel_lanes": parallel_lanes,
        "include_teacher_obs": bool(is_student or teacher_ckpt is not None),
        "blind_dropout_prob": blind_dropout,
        "height_noise_std_m": height_noise_std,
        "patch_mask_prob": patch_mask_prob,
        "friction_range": friction_range,
        "kp_scale_range": kp_scale_range,
        "damping_scale_range": damping_scale_range,
        "obs_lag_frames_range": obs_lag_frames_range,
        "stumble_dr_enabled": stumble_dr_enabled,
        "dagger_coef_start": dagger_coef_start,
        "dagger_coef_end": dagger_coef_end,
        "dagger_decay_updates": dagger_decay_updates,
        "init_std": init_std,
        "min_std": min_std,
        "max_std": max_std,
        "lr": lr,
        "critic_warmup": critic_warmup,
        "effective_init_weights": effective_init_weights,
        "entropy_coef_start": 0.0020 if is_warm_teacher else (0.0005 if brake_polish else (0.0008 if is_warm_student else (0.0012 if is_fresh_conv else 1e-4))),
        "entropy_coef_end": 0.0004 if is_warm_teacher else (0.0001 if brake_polish else (0.0002 if (is_warm_student or is_fresh_conv) else 2e-5)),
        "schedule": "fixed",
        "init_curr_level": init_curr_level,
        "init_lane_levels": init_lane_levels,
        "brake_polish": brake_polish,
        "override_curr_level": args.init_curr_level is not None,
        "scan_init_scale": scan_init_scale,
        "actor_scan_weight_decay": scan_weight_decay,
    }


def train_run(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    hp = resolve_run_train_hparams(args)
    if hp["pipeline_stage"] == "student_dagger" and args.teacher_ckpt is None:
        raise ValueError("--teacher-ckpt is required when --pipeline-stage student_dagger")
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
        height_noise_std_m=float(hp["height_noise_std_m"]),
        patch_mask_prob=float(hp["patch_mask_prob"]),
        obs_lag_frames_range=tuple(hp["obs_lag_frames_range"]),  # type: ignore[arg-type]
        blind_dropout_prob=float(hp["blind_dropout_prob"]),
        damping_scale_range=tuple(hp["damping_scale_range"]),  # type: ignore[arg-type]
        kp_scale_range=tuple(hp["kp_scale_range"]),  # type: ignore[arg-type]
        friction_range=tuple(hp["friction_range"]),  # type: ignore[arg-type]
        push_prob_per_tick=0.015,
        tilt_max_deg=8.0,
        seed=int(args.seed),
    )
    arena_cats = (
        V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES
        if bool(hp["parallel_lanes"])
        else V3_TERRAIN_CATEGORIES
    )
    world = V3DualMassTerrainWorld(
        int(args.num_envs),
        device=str(args.device),
        categories=arena_cats,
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
            stumble_dr_enabled=bool(hp["stumble_dr_enabled"]),
            parallel_lanes=bool(hp["parallel_lanes"]),
            include_teacher_obs=bool(hp["include_teacher_obs"]),
            init_lane_levels=hp["init_lane_levels"],  # type: ignore[arg-type]
            brake_polish=bool(hp["brake_polish"]),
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
            num_mini_batches=int(getattr(args, "num_mini_batches", 4)),
            max_micro_batch_size=int(getattr(args, "max_micro_batch", 4096)),
            use_amp=not bool(getattr(args, "no_amp", False)),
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
            actor_scan_init_scale=scan_init_scale,  # type: ignore[arg-type]
            actor_scan_weight_decay=float(hp["actor_scan_weight_decay"]),
            freeze_actor_extero=False,
            teacher_ckpt_path=str(args.teacher_ckpt) if args.teacher_ckpt is not None else None,
            dagger_coef_start=float(hp["dagger_coef_start"]),
            dagger_coef_end=float(hp["dagger_coef_end"]),
            dagger_decay_updates=int(hp["dagger_decay_updates"]),
            use_symmetry=bool(args.use_symmetry),
            symmetry_mirror_loss_coeff=float(args.symmetry_coeff),
            checkpoint_interval=50,
            export_interval=100,
            best_warmup_updates=min(max(critic_warmup + 25, 40, int(args.updates) // 3), max(1, int(args.updates) - 1)),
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
            init_weights_path=hp["effective_init_weights"],  # type: ignore[arg-type]
            symmetry_fn=run_symmetry_augment if args.use_symmetry else None,
            metadata={
                "skill": "run",
                "pipeline_stage": str(hp["pipeline_stage"]),
                "arch": arch,
                "parallel_lanes": bool(hp["parallel_lanes"]),
                "init_lane_levels": list(hp["init_lane_levels"]) if hp["init_lane_levels"] is not None else None,
                "brake_polish": bool(hp["brake_polish"]),
                "teacher_ckpt": str(args.teacher_ckpt) if args.teacher_ckpt is not None else None,
                "dagger_coef_start": float(hp["dagger_coef_start"]),
                "dagger_coef_end": float(hp["dagger_coef_end"]),
                "dagger_decay_updates": int(hp["dagger_decay_updates"]),
                "stage": args.stage,
                "num_envs": int(args.num_envs),
                "episode_s": float(args.episode_s),
                "action_gain": float(args.action_gain),
                "knee_bend_rad": float(args.knee_bend),
                "phase_hz": float(args.phase_hz),
                "blind_dropout": float(hp["blind_dropout_prob"]),
                "height_noise_std_m": float(hp["height_noise_std_m"]),
                "patch_mask_prob": float(hp["patch_mask_prob"]),
                "actor_scan_weight_decay": float(hp["actor_scan_weight_decay"]),
                "include_micro_lips": bool(getattr(args, "include_micro_lips", True)),
            },
        )
        actor_onnx = out_dir / "actor.onnx"
        run_onnx = out_dir / "run_v3.onnx"
        extero_sens = None
        if actor_onnx.is_file():
            shutil.copyfile(actor_onnx, run_onnx)
            extero_sens = measure_onnx_extero_sensitivity(
                run_onnx,
                mode="run",
                vx=0.90,
                out_json=out_dir / "extero_sensitivity.json",
            )
        write_json(
            out_dir / "train_summary.json",
            {
                "skill": "run",
                "stage": args.stage,
                "pipeline_stage": str(hp["pipeline_stage"]),
                "arch": arch,
                "parallel_lanes": bool(hp["parallel_lanes"]),
                "init_lane_levels": list(hp["init_lane_levels"]) if hp["init_lane_levels"] is not None else None,
                "brake_polish": bool(hp["brake_polish"]),
                "updates": int(res["last_update"]),
                "best_update": res.get("best_update"),
                "best_metric": res.get("best_metric"),
                "curr_level_end": float(task.curr_level),
                "lane_level_end": [float(x) for x in task.lane_level.tolist()],
                "lane_ema_end": [float(x) for x in task.lane_ema.tolist()],
                "extero_sensitivity": extero_sens,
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
