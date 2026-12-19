"""GPU PPO trainer for Goose V3 HOMIE + FALCON Whole-Body Loco-Manipulation (loco_manip_wbc_v3.onnx)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import torch

from ...plant import write_json
from ..abi import V3_COMMAND_SLICE, V3_EXTERO_VALID_SLICE, V3_HEIGHT_SCAN_SLICE, V3_OBS_DIM, v3_artifacts_root
from ..common.ppo_v3 import V3PPOConfig, run_v3_ppo_loop
from ..terrain_arena import V3DualMassTerrainWorld, V3SensorActuatorDRConfig
from .ik import WBC_TORSO_PITCH_CMD_IDX
from .task import (
    WBC_ACTION_GAIN,
    WBC_KNEE_BEND,
    WBC_PHASE_HZ,
    WBC_PRIVILEGED_DIM,
    WBC_UPPER_GAIN,
    WBC_UPPER_MAX_DELTA_RAD,
    V3LocoManipTask,
    loco_manip_symmetry_augment,
)


def build_parser() -> argparse.ArgumentParser:
    default_out = v3_artifacts_root() / "wbc" / "loco_manip_wbc_v3_s1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--num-envs", type=int, default=3072)
    ap.add_argument("--updates", type=int, default=1600)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--critic-warmup", type=int, default=None)
    ap.add_argument("--init-curr-level", type=float, default=None)
    ap.add_argument("--action-gain", type=float, default=WBC_ACTION_GAIN)
    ap.add_argument("--upper-gain", type=float, default=WBC_UPPER_GAIN)
    ap.add_argument("--upper-max-delta", type=float, default=WBC_UPPER_MAX_DELTA_RAD)
    ap.add_argument("--knee-bend", type=float, default=WBC_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=WBC_PHASE_HZ)
    ap.add_argument("--episode-s", type=float, default=12.0)
    ap.add_argument("--blind-dropout", type=float, default=0.30)
    ap.add_argument("--init-std", type=float, default=None)
    ap.add_argument("--min-std", type=float, default=None)
    ap.add_argument("--max-std", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--actor-scan-init-scale", type=float, default=None)
    ap.add_argument("--actor-scan-weight-decay", type=float, default=1e-4)
    ap.add_argument("--arch", choices=("mlp", "perceptive_conv2d"), default="mlp")
    ap.add_argument("--use-symmetry", action="store_true")
    ap.add_argument("--symmetry-coeff", type=float, default=0.20)
    return ap


def resolve_wbc_hparams(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve WBC PPO hyperparameters; preserves w0[:, 270:458] when --init-weights/--resume is set."""
    is_polish = args.stage == "polish"
    has_warmstart = args.init_weights is not None
    critic_warmup = (
        int(args.critic_warmup)
        if getattr(args, "critic_warmup", None) is not None
        else (25 if (has_warmstart and args.resume is None) else 0)
    )
    min_std = float(args.min_std) if args.min_std is not None else 0.015
    max_std = (
        float(args.max_std)
        if getattr(args, "max_std", None) is not None
        else (0.038 if is_polish else 0.050)
    )
    init_std = (
        float(args.init_std)
        if args.init_std is not None
        else (0.032 if is_polish else (0.045 if has_warmstart else 0.050))
    )
    if getattr(args, "max_std", None) is None:
        init_std = min(init_std, max_std)
    else:
        max_std = max(max_std, min_std + 1e-4)
        init_std = min(init_std, max_std)
    lr = (
        float(args.lr)
        if args.lr is not None
        else (7.0e-5 if is_polish else (1.0e-4 if has_warmstart else 3.0e-4))
    )
    init_level = float(args.init_curr_level) if args.init_curr_level is not None else (1.0 if is_polish else 0.0)
    is_conv = str(getattr(args, "arch", "mlp")) == "perceptive_conv2d"
    scan_init_scale = (
        float(args.actor_scan_init_scale)
        if args.actor_scan_init_scale is not None
        else (None if (args.init_weights is not None or args.resume is not None or is_conv) else 0.08)
    )
    return {
        "is_polish": is_polish,
        "has_warmstart": has_warmstart,
        "critic_warmup": critic_warmup,
        "init_std": init_std,
        "min_std": min_std,
        "max_std": max_std,
        "lr": lr,
        "init_curr_level": init_level,
        "actor_scan_init_scale": scan_init_scale,
        "entropy_coef_start": 1e-4 if is_polish else (4e-4 if has_warmstart else 0.0010),
        "entropy_coef_end": 2e-5 if is_polish else (8e-5 if has_warmstart else 0.0002),
    }


def prepare_wbc_init_weights(
    init_weights_path: Path | str,
    out_dir: Path | str,
    *,
    expected_priv_dim: int = WBC_PRIVILEGED_DIM,
) -> Path:
    """Adapt cross-skill checkpoints (e.g. 223-D walk_v3) to actor-only warm-start when critic input dims differ.

    Preserves 100% of actor_state_dict (including obs_normalizer and w0[:, 270:458] extero weights) bit-exact.
    Same-dim WBC checkpoints (458 + 229 = 687) are returned directly so both actor and critic warm-start cleanly.
    """
    src = Path(init_weights_path)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = ckpt.get("ppo", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict) or "actor_state_dict" not in state:
        return src
    critic_sd = state.get("critic_state_dict")
    if critic_sd is None:
        return src

    expected_in = int(V3_OBS_DIM + expected_priv_dim)
    critic_in: int | None = None
    for k, v in critic_sd.items():
        if k.endswith(".weight") and isinstance(v, torch.Tensor) and v.ndim == 2:
            critic_in = int(v.shape[1])
            break
    if critic_in is None or critic_in == expected_in:
        return src

    # Sanitize previously unused cmd[10] (obs[266] = target_torso_pitch_rad) when warm-starting from
    # walk_v3 (where cmd[10] was always 0.0, leaving obs_normalizer._std[266] ~ 2.5e-3 -> +240-sigma shock).
    # Preserves 100% of proprio, walk-command, and w0[:, 270:458] extero weights bit-exact.
    pitch_obs_idx = int(V3_COMMAND_SLICE.start + WBC_TORSO_PITCH_CMD_IDX)
    actor_sd = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in state["actor_state_dict"].items()}
    sanitized_pitch = False
    if "obs_normalizer._std" in actor_sd:
        std_t = actor_sd["obs_normalizer._std"]
        if isinstance(std_t, torch.Tensor) and std_t.shape[-1] == V3_OBS_DIM and float(std_t[..., pitch_obs_idx].item()) < 0.05:
            if "obs_normalizer._mean" in actor_sd:
                actor_sd["obs_normalizer._mean"][..., pitch_obs_idx] = 0.0
            actor_sd["obs_normalizer._std"][..., pitch_obs_idx] = 0.30
            if "obs_normalizer._var" in actor_sd:
                actor_sd["obs_normalizer._var"][..., pitch_obs_idx] = 0.09
            for k, v in actor_sd.items():
                if k.endswith(".weight") and isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[1] == V3_OBS_DIM:
                    v[:, pitch_obs_idx] = 0.0
                    break
            sanitized_pitch = True

    staged = Path(out_dir) / "_warmstart_actor_only.pt"
    staged.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "actor_state_dict": actor_sd,
            "critic_state_dict": None,
            "source_checkpoint": str(src),
            "dropped_mismatched_critic_in_dim": critic_in,
            "expected_critic_in_dim": expected_in,
            "sanitized_cmd10_pitch_slot": sanitized_pitch,
        },
        staged,
    )
    print(
        f"[WBC-WARMSTART] Staged actor-only warm-start from {src.name} "
        f"(critic in_dim={critic_in} != {expected_in}; actor + extero w0[:,270:458] preserved bit-exact; "
        f"cmd10_pitch_sanitized={sanitized_pitch})",
        flush=True,
    )
    return staged


def train_wbc(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    hp = resolve_wbc_hparams(args)
    effective_init_weights = (
        prepare_wbc_init_weights(args.init_weights, out_dir)
        if (args.init_weights is not None and args.resume is None)
        else args.init_weights
    )

    dr_cfg = V3SensorActuatorDRConfig(
        enabled=True,
        height_noise_std_m=0.015,
        patch_mask_prob=0.30,
        obs_lag_frames_range=(1, 2),
        blind_dropout_prob=float(args.blind_dropout),
        damping_scale_range=(0.82, 1.22),
        kp_scale_range=(0.88, 1.12),
        friction_range=(0.30, 1.50),
        push_prob_per_tick=0.012,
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
    )
    try:
        task = V3LocoManipTask(
            world,
            episode_s=float(args.episode_s),
            action_gain=float(args.action_gain),
            upper_gain=float(args.upper_gain),
            upper_max_delta=float(args.upper_max_delta),
            knee_bend=float(args.knee_bend),
            phase_hz=float(args.phase_hz),
            init_curr_level=float(hp["init_curr_level"]),
            enable_falcon_wrench=True,
            seed=int(args.seed),
        )

        # Fast 2-tick GPU preflight check: zero overflow, finite tensors, strict blind height-scan zeroing
        zeros_act = torch.zeros((int(args.num_envs), 18), device=torch.device(args.device), dtype=torch.float32)
        for _ in range(2):
            obs_next, term_obs, rew, done, timeout, stats = task.step(zeros_act)
            assert int((world.overflow != 0).sum().item()) == 0, "MJWarp overflow during 2-tick WBC preflight!"
            assert bool(torch.isfinite(obs_next["actor"]).all()), "Non-finite actor obs during WBC preflight!"
            assert bool(torch.isfinite(obs_next["privileged"]).all()), "Non-finite privileged obs during WBC preflight!"
            assert bool(torch.isfinite(rew).all()), "Non-finite reward during WBC preflight!"
        actor_t = obs_next["actor"]
        blind_rows = actor_t[:, V3_EXTERO_VALID_SLICE.start] < 0.5
        if bool(blind_rows.any()):
            max_blind_scan = float(actor_t[blind_rows, V3_HEIGHT_SCAN_SLICE].abs().max().item())
            assert max_blind_scan == 0.0, f"Blind scan was not zeroed cleanly: {max_blind_scan}"
        task.reset(torch.ones(int(args.num_envs), dtype=torch.bool, device=torch.device(args.device)), stagger_phase=True)
        print("[PREFLIGHT] 2-tick GPU V3DualMassTerrainWorld Loco-Manip WBC + FALCON wrench + scan masking PASSED", flush=True)

        cfg = V3PPOConfig(
            total_updates=int(args.updates),
            horizon=int(args.horizon),
            seed=int(args.seed),
            device=str(args.device),
            skill="loco_manip",
            arch=str(getattr(args, "arch", "mlp")),
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=float(hp["init_std"]),
            min_std=float(hp["min_std"]),
            max_std=float(hp["max_std"]),
            entropy_coef_start=float(hp["entropy_coef_start"]),
            entropy_coef_end=float(hp["entropy_coef_end"]),
            schedule="fixed",
            gamma=0.992,
            learning_rate=float(hp["lr"]),
            actor_scan_init_scale=hp["actor_scan_init_scale"],
            actor_scan_weight_decay=float(args.actor_scan_weight_decay),
            freeze_actor_extero=False,
            use_symmetry=bool(args.use_symmetry),
            symmetry_mirror_loss_coeff=float(args.symmetry_coeff),
            checkpoint_interval=50,
            export_interval=100,
            best_warmup_updates=min(max(int(hp["critic_warmup"]) + 25, 40), max(10, int(args.updates) // 4)),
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
            init_weights_path=effective_init_weights,
            symmetry_fn=loco_manip_symmetry_augment if args.use_symmetry else None,
            metadata={
                "stage": args.stage,
                "num_envs": int(args.num_envs),
                "episode_s": float(args.episode_s),
                "action_gain": float(args.action_gain),
                "upper_gain": float(args.upper_gain),
                "upper_max_delta_rad": float(args.upper_max_delta),
                "knee_bend_rad": float(args.knee_bend),
                "phase_hz": float(args.phase_hz),
                "blind_dropout": float(args.blind_dropout),
                "architecture": "HOMIE+FALCON+HiWET_WBC",
                "actor_arch": str(getattr(args, "arch", "mlp")),
                "cmd10_semantic": "target_torso_pitch_rad",
            },
        )
        actor_onnx = out_dir / "actor.onnx"
        wbc_onnx = out_dir / "loco_manip_wbc_v3.onnx"
        if actor_onnx.is_file():
            shutil.copyfile(actor_onnx, wbc_onnx)
        best_actor_onnx = out_dir / "best_actor.onnx"
        best_wbc_onnx = out_dir / "best_loco_manip_wbc_v3.onnx"
        if best_actor_onnx.is_file():
            shutil.copyfile(best_actor_onnx, best_wbc_onnx)
        write_json(
            out_dir / "train_summary.json",
            {
                "stage": args.stage,
                "updates": int(res["last_update"]),
                "best_update": res.get("best_update"),
                "best_metric": res.get("best_metric"),
                "curr_level_end": float(task.curr_level),
                "last_row": res.get("last_row"),
                "loco_manip_wbc_v3_onnx": str(wbc_onnx),
                "policy_json": str(out_dir / "policy_v3.json"),
            },
        )
        return res
    finally:
        world.close()


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = train_wbc(args)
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
