"""GPU PPO trainer for Goose V3 100 Hz Unified 12-Terrain Perceptive Locomotion."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
from typing import Any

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
    LOCO_ACTION_GAIN,
    LOCO_KNEE_BEND,
    LOCO_PHASE_HZ,
    V3LocomotionTask,
    locomotion_symmetry_augment,
)

LOCO_PIPELINE_STAGES: tuple[str, ...] = ("legacy", "oracle_teacher", "student_dagger")


def parse_init_lane_levels(raw: str | None) -> tuple[float, float, float, float] | None:
    """Parse optional comma-separated 4-float --init-lane-levels string (e.g. '0.50,0.70,0.65,0.60')."""
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"--init-lane-levels requires 4 comma-separated floats, got {raw!r}")
    vals = tuple(min(1.0, max(0.0, float(p))) for p in parts)
    return vals  # type: ignore[return-value]


def parse_multi_teacher_ckpts(raw: str | None) -> tuple[str, str, str, str] | None:
    """Parse optional comma-separated 4-path --multi-teacher-ckpts string (t0,t1,t2,t3)."""
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",")]
    if len(parts) != 4 or any(not p for p in parts):
        raise ValueError(f"--multi-teacher-ckpts requires 4 non-empty comma-separated paths, got {raw!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def parse_lane_probs(raw: str | None) -> tuple[float, float, float, float] | None:
    """Parse optional comma-separated 4-positive-float --lane-probs string normalized to sum 1.0."""
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"--lane-probs requires 4 positive comma-separated floats, got {raw!r}")
    vals = [float(p) for p in parts]
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError(f"--lane-probs values must be finite and > 0.0, got {raw!r}")
    s = sum(vals)
    return (vals[0] / s, vals[1] / s, vals[2] / s, vals[3] / s)


def parse_dagger_lane_weights(raw: str | None) -> tuple[float, float, float, float] | None:
    """Parse optional comma-separated 4-non-negative-float --dagger-lane-weights string with sum > 0."""
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"--dagger-lane-weights requires 4 non-negative comma-separated floats, got {raw!r}")
    vals = [float(p) for p in parts]
    if any((not math.isfinite(v)) or v < 0.0 for v in vals) or sum(vals) <= 0.0:
        raise ValueError(f"--dagger-lane-weights values must be finite >= 0.0 with sum > 0, got {raw!r}")
    return (vals[0], vals[1], vals[2], vals[3])


def build_parser() -> argparse.ArgumentParser:
    default_out = v3_artifacts_root() / "locomotion" / "loco_v3_s1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--pipeline-stage", choices=LOCO_PIPELINE_STAGES, default="legacy")
    ap.add_argument("--arch", choices=V3_PPO_ARCHS, default="perceptive_conv2d")
    ap.add_argument("--parallel-lanes", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--include-micro-lips", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no-beamdojo", action="store_true")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=1200)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--num-mini-batches", type=int, default=4)
    ap.add_argument("--max-micro-batch", type=int, default=4096)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-weights", "--init-ckpt", dest="init_weights", type=Path, default=None)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--multi-teacher-ckpts", type=str, default=None)
    ap.add_argument("--dagger-lane-weights", type=str, default=None)
    ap.add_argument("--dagger-coef-start", type=float, default=None)
    ap.add_argument("--dagger-coef-end", type=float, default=None)
    ap.add_argument("--dagger-decay-updates", type=int, default=200)
    ap.add_argument("--critic-warmup", type=int, default=None)
    ap.add_argument("--init-curr-level", type=float, default=None)
    ap.add_argument("--init-lane-levels", type=str, default=None)
    ap.add_argument("--lane-probs", type=str, default=None)
    ap.add_argument("--jolt-polish", action="store_true")
    ap.add_argument("--stair-focus", action="store_true")
    ap.add_argument("--schedule", choices=("fixed", "adaptive"), default="fixed")
    ap.add_argument("--desired-kl", type=float, default=0.01)
    ap.add_argument("--export-interval", type=int, default=100)
    ap.add_argument("--action-gain", type=float, default=LOCO_ACTION_GAIN)
    ap.add_argument("--knee-bend", type=float, default=LOCO_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=LOCO_PHASE_HZ)
    ap.add_argument("--episode-s", type=float, default=12.0)
    ap.add_argument("--blind-dropout", type=float, default=None)
    ap.add_argument("--height-noise-std", type=float, default=None)
    ap.add_argument("--patch-mask-prob", type=float, default=None)
    ap.add_argument("--init-std", type=float, default=None)
    ap.add_argument("--min-std", type=float, default=None)
    ap.add_argument("--max-std", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--actor-scan-init-scale", type=float, default=None)
    ap.add_argument("--actor-scan-weight-decay", type=float, default=1e-4)
    ap.add_argument("--use-symmetry", action="store_true")
    ap.add_argument("--symmetry-coeff", type=float, default=0.20)
    return ap


def resolve_locomotion_hparams(args: argparse.Namespace) -> dict[str, Any]:
    is_polish = args.stage == "polish"
    pipeline_stage = str(getattr(args, "pipeline_stage", "legacy"))
    is_teacher = pipeline_stage == "oracle_teacher"
    is_student = pipeline_stage == "student_dagger"
    is_warm_train = (not is_polish) and (args.init_weights is not None)
    is_warm_teacher = is_warm_train and is_teacher
    raw_arch = str(getattr(args, "arch", "perceptive_conv2d"))
    arch = "foothold_conv2d" if (pipeline_stage in ("oracle_teacher", "student_dagger") and raw_arch == "perceptive_conv2d") else raw_arch
    multi_teacher_ckpts = parse_multi_teacher_ckpts(getattr(args, "multi_teacher_ckpts", None))
    parallel_arg = getattr(args, "parallel_lanes", None)
    parallel_lanes = (
        bool(parallel_arg)
        if parallel_arg is not None
        else bool(is_teacher or is_student or arch == "foothold_conv2d" or multi_teacher_ckpts is not None)
    )

    max_std_arg = getattr(args, "max_std", None)
    default_max_std = (
        0.042
        if is_polish
        else (0.24 if is_warm_teacher else (0.14 if is_student else (0.090 if is_warm_train else 0.30)))
    )
    max_std = float(max_std_arg) if max_std_arg is not None else default_max_std
    min_std = float(args.min_std) if args.min_std is not None else (0.015 if is_polish else (0.040 if is_warm_teacher else 0.020))
    default_init_std = (
        0.035
        if is_polish
        else (0.13 if is_warm_teacher else (0.055 if is_student else (0.050 if is_warm_train else 0.14)))
    )
    init_std_raw = float(args.init_std) if args.init_std is not None else default_init_std
    init_std = max(min_std, min(init_std_raw, max_std)) if (is_polish and max_std_arg is None) else init_std_raw
    default_lr = (
        7.0e-5
        if is_polish
        else (2.2e-4 if is_warm_teacher else (1.2e-4 if is_student else (8.0e-5 if is_warm_train else 3.0e-4)))
    )
    lr = float(args.lr) if args.lr is not None else default_lr
    cw_arg = getattr(args, "critic_warmup", None)
    critic_warmup = int(cw_arg) if cw_arg is not None else (20 if (is_warm_teacher or is_student) else (30 if is_warm_train else 0))
    init_level = float(args.init_curr_level) if args.init_curr_level is not None else (1.0 if is_polish else 0.0)
    init_lane_levels = parse_init_lane_levels(getattr(args, "init_lane_levels", None))
    lane_probs = parse_lane_probs(getattr(args, "lane_probs", None))
    dagger_lane_weights = parse_dagger_lane_weights(getattr(args, "dagger_lane_weights", None))
    jolt_polish = bool(getattr(args, "jolt_polish", False))
    stair_focus = bool(getattr(args, "stair_focus", False))
    schedule = str(getattr(args, "schedule", "fixed"))
    desired_kl = float(getattr(args, "desired_kl", 0.01))
    export_interval = int(getattr(args, "export_interval", 100))

    if args.actor_scan_init_scale is not None:
        scan_init_scale: float | None = float(args.actor_scan_init_scale)
    elif arch in ("perceptive_conv2d", "foothold_conv2d"):
        scan_init_scale = None
    else:
        scan_init_scale = None if (args.init_weights is not None or args.resume is not None) else 0.08
    scan_weight_decay = 0.0 if (arch == "foothold_conv2d" or is_teacher or is_student) else float(args.actor_scan_weight_decay)

    bd_arg = getattr(args, "blind_dropout", None)
    blind_dropout = float(bd_arg) if bd_arg is not None else (0.0 if is_teacher else (0.15 if is_student else 0.35))
    hn_arg = getattr(args, "height_noise_std", None)
    height_noise_std = float(hn_arg) if hn_arg is not None else (0.002 if is_teacher else (0.012 if is_student else 0.015))
    pm_arg = getattr(args, "patch_mask_prob", None)
    patch_mask_prob = float(pm_arg) if pm_arg is not None else (0.0 if is_teacher else (0.20 if is_student else 0.35))

    teacher_ckpt = getattr(args, "teacher_ckpt", None)
    use_dagger = bool(is_student or teacher_ckpt is not None or multi_teacher_ckpts is not None)
    dag_start_arg = getattr(args, "dagger_coef_start", None)
    dag_end_arg = getattr(args, "dagger_coef_end", None)
    dagger_coef_start = float(dag_start_arg) if dag_start_arg is not None else (1.0 if use_dagger else 0.0)
    dagger_coef_end = float(dag_end_arg) if dag_end_arg is not None else 0.0
    dag_decay_arg = getattr(args, "dagger_decay_updates", None)
    dagger_decay_updates = int(dag_decay_arg) if dag_decay_arg is not None else 200
    # In student_dagger, auto-initialize student weights from teacher_ckpt when --init-weights & --resume are omitted!
    effective_init_weights = (
        args.init_weights
        if args.init_weights is not None
        else (teacher_ckpt if (is_student and teacher_ckpt is not None and getattr(args, "resume", None) is None) else None)
    )

    if is_teacher:
        friction_range = (0.55, 1.25)
        kp_scale_range = (0.95, 1.05)
        damping_scale_range = (0.95, 1.05)
        obs_lag_frames_range = (0, 0)
        stumble_dr_enabled = False
    elif is_student:
        # Jolt-matched DR: friction=[0.30, 1.40], kp/kd +-15%, stumble impulses
        friction_range = (0.30, 1.40)
        kp_scale_range = (0.85, 1.15)
        damping_scale_range = (0.85, 1.15)
        obs_lag_frames_range = (1, 2)
        stumble_dr_enabled = True
    else:
        friction_range = (0.25, 1.60)
        kp_scale_range = (0.85, 1.15)
        damping_scale_range = (0.80, 1.25)
        obs_lag_frames_range = (1, 2)
        stumble_dr_enabled = True

    return {
        "is_polish": is_polish,
        "is_warm_train": is_warm_train,
        "pipeline_stage": pipeline_stage,
        "arch": arch,
        "parallel_lanes": parallel_lanes,
        "include_teacher_obs": bool(is_student or teacher_ckpt is not None or multi_teacher_ckpts is not None),
        "multi_teacher_ckpt_paths": multi_teacher_ckpts,
        "dagger_lane_weights": dagger_lane_weights,
        "lane_probs": lane_probs,
        "stair_focus": stair_focus,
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
        "effective_init_weights": effective_init_weights,
        "init_std": init_std,
        "min_std": min_std,
        "max_std": max_std,
        "lr": lr,
        "schedule": schedule,
        "desired_kl": desired_kl,
        "export_interval": export_interval,
        "jolt_polish": jolt_polish,
        "critic_warmup": critic_warmup,
        "init_curr_level": init_level,
        "init_lane_levels": init_lane_levels,
        "actor_scan_init_scale": scan_init_scale,
        "actor_scan_weight_decay": scan_weight_decay,
        "entropy_coef_start": (
            1e-4 if is_polish else (0.0020 if is_warm_teacher else (0.0005 if is_student else (0.0006 if is_warm_train else 0.0012)))
        ),
        "entropy_coef_end": (
            2e-5 if is_polish else (0.0004 if is_warm_teacher else (0.0001 if is_student else (0.00015 if is_warm_train else 0.0003)))
        ),
    }


def train_locomotion(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    hp = resolve_locomotion_hparams(args)
    if hp["pipeline_stage"] == "student_dagger" and args.teacher_ckpt is None and hp["multi_teacher_ckpt_paths"] is None:
        raise ValueError("--teacher-ckpt or --multi-teacher-ckpts is required when --pipeline-stage student_dagger")

    dr_cfg = V3SensorActuatorDRConfig(
        enabled=True,
        height_noise_std_m=float(hp["height_noise_std_m"]),
        patch_mask_prob=float(hp["patch_mask_prob"]),
        obs_lag_frames_range=tuple(hp["obs_lag_frames_range"]),
        blind_dropout_prob=float(hp["blind_dropout_prob"]),
        damping_scale_range=tuple(hp["damping_scale_range"]),
        kp_scale_range=tuple(hp["kp_scale_range"]),
        friction_range=tuple(hp["friction_range"]),
        push_prob_per_tick=0.015,
        tilt_max_deg=10.0,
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
        task = V3LocomotionTask(
            world,
            episode_s=float(args.episode_s),
            action_gain=float(args.action_gain),
            knee_bend=float(args.knee_bend),
            phase_hz=float(args.phase_hz),
            init_curr_level=float(hp["init_curr_level"]),
            init_lane_levels=hp["init_lane_levels"],
            seed=int(args.seed),
            beamdojo_enabled=not bool(getattr(args, "no_beamdojo", False)),
            stumble_dr_enabled=bool(hp["stumble_dr_enabled"]),
            parallel_lanes=bool(hp["parallel_lanes"]),
            include_teacher_obs=bool(hp["include_teacher_obs"]),
            jolt_polish=bool(hp["jolt_polish"]),
            lane_probs=hp["lane_probs"],
            stair_focus=bool(hp["stair_focus"]),
        )

        # Fast 2-tick preflight check: no MJWarp overflow, finite tensors, valid height-scan masking
        zeros_act = torch.zeros((int(args.num_envs), 18), device=torch.device(args.device), dtype=torch.float32)
        for _ in range(2):
            obs_next, term_obs, rew, done, timeout, stats = task.step(zeros_act)
            assert int((world.overflow != 0).sum().item()) == 0, "MJWarp overflow during 2-tick preflight!"
            assert bool(torch.isfinite(obs_next["actor"]).all()), "Non-finite actor obs during preflight!"
            assert bool(torch.isfinite(obs_next["privileged"]).all()), "Non-finite privileged obs during preflight!"
            assert bool(torch.isfinite(rew).all()), "Non-finite reward during preflight!"
        actor_t = obs_next["actor"]
        blind_rows = actor_t[:, V3_EXTERO_VALID_SLICE.start] < 0.5
        if bool(blind_rows.any()):
            max_blind_scan = float(actor_t[blind_rows, V3_HEIGHT_SCAN_SLICE].abs().max().item())
            assert max_blind_scan == 0.0, f"Blind scan was not zeroed cleanly: {max_blind_scan}"
        task.reset(torch.ones(int(args.num_envs), dtype=torch.bool, device=torch.device(args.device)), stagger_phase=True)
        print("[PREFLIGHT] 2-tick GPU V3DualMassTerrainWorld Locomotion + scan masking PASSED", flush=True)

        cfg = V3PPOConfig(
            total_updates=int(args.updates),
            horizon=int(args.horizon),
            num_mini_batches=int(getattr(args, "num_mini_batches", 4)),
            max_micro_batch_size=int(getattr(args, "max_micro_batch", 4096)),
            use_amp=not bool(getattr(args, "no_amp", False)),
            seed=int(args.seed),
            device=str(args.device),
            skill="locomotion",
            arch=str(hp["arch"]),
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=float(hp["init_std"]),
            min_std=float(hp["min_std"]),
            max_std=float(hp["max_std"]),
            entropy_coef_start=float(hp["entropy_coef_start"]),
            entropy_coef_end=float(hp["entropy_coef_end"]),
            schedule=str(hp["schedule"]),
            desired_kl=float(hp["desired_kl"]),
            gamma=0.992,
            learning_rate=float(hp["lr"]),
            actor_scan_init_scale=hp["actor_scan_init_scale"],
            actor_scan_weight_decay=float(hp["actor_scan_weight_decay"]),
            freeze_actor_extero=False,
            teacher_ckpt_path=str(args.teacher_ckpt) if args.teacher_ckpt is not None else None,
            multi_teacher_ckpt_paths=hp["multi_teacher_ckpt_paths"],
            dagger_lane_weights=hp["dagger_lane_weights"],
            dagger_coef_start=float(hp["dagger_coef_start"]),
            dagger_coef_end=float(hp["dagger_coef_end"]),
            dagger_decay_updates=int(hp["dagger_decay_updates"]),
            use_symmetry=bool(args.use_symmetry),
            symmetry_mirror_loss_coeff=float(args.symmetry_coeff),
            checkpoint_interval=50,
            export_interval=int(hp["export_interval"]),
            best_warmup_updates=min(
                max(int(hp["critic_warmup"]) + 25, 40, int(args.updates) // 3),
                max(1, int(args.updates) - 1),
            ),
            critic_warmup_updates=int(hp["critic_warmup"]),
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
            init_weights_path=hp["effective_init_weights"],
            symmetry_fn=locomotion_symmetry_augment if args.use_symmetry else None,
            metadata={
                "stage": args.stage,
                "pipeline_stage": str(hp["pipeline_stage"]),
                "arch": str(hp["arch"]),
                "parallel_lanes": bool(hp["parallel_lanes"]),
                "init_lane_levels": list(hp["init_lane_levels"]) if hp["init_lane_levels"] is not None else None,
                "lane_probs": list(hp["lane_probs"]) if hp["lane_probs"] is not None else None,
                "jolt_polish": bool(hp["jolt_polish"]),
                "stair_focus": bool(hp["stair_focus"]),
                "schedule": str(hp["schedule"]),
                "desired_kl": float(hp["desired_kl"]),
                "export_interval": int(hp["export_interval"]),
                "teacher_ckpt": str(args.teacher_ckpt) if args.teacher_ckpt is not None else None,
                "multi_teacher_ckpt_paths": list(hp["multi_teacher_ckpt_paths"]) if hp["multi_teacher_ckpt_paths"] is not None else None,
                "dagger_lane_weights": list(hp["dagger_lane_weights"]) if hp["dagger_lane_weights"] is not None else None,
                "dagger_coef_start": float(hp["dagger_coef_start"]),
                "dagger_coef_end": float(hp["dagger_coef_end"]),
                "dagger_decay_updates": int(hp["dagger_decay_updates"]),
                "include_micro_lips": bool(getattr(args, "include_micro_lips", True)),
                "beamdojo_enabled": not bool(getattr(args, "no_beamdojo", False)),
                "num_envs": int(args.num_envs),
                "episode_s": float(args.episode_s),
                "action_gain": float(args.action_gain),
                "knee_bend_rad": float(args.knee_bend),
                "phase_hz": float(args.phase_hz),
                "blind_dropout": float(hp["blind_dropout_prob"]),
                "height_noise_std_m": float(hp["height_noise_std_m"]),
                "patch_mask_prob": float(hp["patch_mask_prob"]),
                "actor_scan_weight_decay": float(hp["actor_scan_weight_decay"]),
            },
        )
        actor_onnx = out_dir / "actor.onnx"
        loco_onnx = out_dir / "locomotion_v3.onnx"
        extero_sens = None
        if actor_onnx.is_file():
            shutil.copyfile(actor_onnx, loco_onnx)
            extero_sens = measure_onnx_extero_sensitivity(
                loco_onnx,
                mode="locomotion",
                vx=0.45,
                out_json=out_dir / "extero_sensitivity.json",
            )
        write_json(
            out_dir / "train_summary.json",
            {
                "stage": args.stage,
                "pipeline_stage": str(hp["pipeline_stage"]),
                "arch": str(hp["arch"]),
                "parallel_lanes": bool(hp["parallel_lanes"]),
                "init_lane_levels": list(hp["init_lane_levels"]) if hp["init_lane_levels"] is not None else None,
                "lane_probs": list(hp["lane_probs"]) if hp["lane_probs"] is not None else None,
                "jolt_polish": bool(hp["jolt_polish"]),
                "stair_focus": bool(hp["stair_focus"]),
                "schedule": str(hp["schedule"]),
                "desired_kl": float(hp["desired_kl"]),
                "export_interval": int(hp["export_interval"]),
                "multi_teacher_ckpt_paths": list(hp["multi_teacher_ckpt_paths"]) if hp["multi_teacher_ckpt_paths"] is not None else None,
                "dagger_lane_weights": list(hp["dagger_lane_weights"]) if hp["dagger_lane_weights"] is not None else None,
                "updates": int(res["last_update"]),
                "best_update": res.get("best_update"),
                "best_metric": res.get("best_metric"),
                "curr_level_end": float(task.curr_level),
                "lane_level_end": [float(x) for x in task.lane_level.tolist()],
                "lane_ema_end": [float(x) for x in task.lane_ema.tolist()],
                "extero_sensitivity": extero_sens,
                "last_row": res.get("last_row"),
                "locomotion_v3_onnx": str(loco_onnx),
                "policy_json": str(out_dir / "policy_v3.json"),
            },
        )
        return res
    finally:
        world.close()


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = train_locomotion(args)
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
