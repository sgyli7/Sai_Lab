"""GPU PPO trainer for Goose V3 100 Hz HoST 12-Terrain StandUp."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import torch

from ...plant import write_json
from ..abi import v3_artifacts_root
from ..common.ppo_v3 import V3_PPO_ARCHS, V3PPOConfig, measure_onnx_extero_sensitivity, run_v3_ppo_loop
from ..terrain_arena import V3_TERRAIN_CATEGORIES, V3DualMassTerrainWorld, V3SensorActuatorDRConfig
from .fixtures import DEFAULT_FIXTURES_PATH, FIXTURE_VARIANTS, generate_standup_fixtures
from .task import V3HostStandupTask, standup_symmetry_augment


def build_parser() -> argparse.ArgumentParser:
    default_out = v3_artifacts_root() / "standup" / "host_v3_s1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES_PATH)
    ap.add_argument("--fixture-variant", choices=FIXTURE_VARIANTS, default="v1")
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--slope-polish", action="store_true")
    ap.add_argument("--slope15-wide", action="store_true")
    ap.add_argument("--export-interval", type=int, default=100)
    ap.add_argument("--arch", choices=V3_PPO_ARCHS, default="mlp")
    ap.add_argument("--dual-critic", action="store_true")
    ap.add_argument("--dual-critic-reg-weight", type=float, default=0.35)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--num-mini-batches", type=int, default=4)
    ap.add_argument("--max-micro-batch", type=int, default=4096)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--critic-warmup", type=int, default=0)
    ap.add_argument("--init-curr-level", type=float, default=0.0)
    ap.add_argument("--disable-pull", action="store_true")
    ap.add_argument("--max-pull-n", type=float, default=85.0)
    ap.add_argument("--action-gain", type=float, default=0.28)
    ap.add_argument("--episode-s", type=float, default=10.0)
    ap.add_argument("--init-std", type=float, default=None)
    ap.add_argument("--min-std", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--actor-scan-init-scale", type=float, default=None)
    ap.add_argument("--actor-scan-weight-decay", type=float, default=1e-4)
    ap.add_argument("--blind-dropout", type=float, default=None)
    ap.add_argument("--use-symmetry", action="store_true")
    ap.add_argument("--symmetry-coeff", type=float, default=0.25)
    ap.add_argument("--fixture-workers", type=int, default=2)
    return ap


def resolve_standup_train_hparams(args: argparse.Namespace) -> dict[str, float | bool | str | None]:
    """Resolve stage- and arch-aware StandUp V3 PPO & DR defaults while protecting warm-start scan weights."""
    is_slope_polish = bool(getattr(args, "slope_polish", False))
    is_polish = (args.stage == "polish") or is_slope_polish
    arch = str(getattr(args, "arch", "mlp"))
    is_foothold = arch == "foothold_conv2d"
    use_dual_critic = bool(getattr(args, "dual_critic", False))
    init_std = float(args.init_std) if args.init_std is not None else (0.036 if is_polish else 0.11)
    min_std = float(args.min_std) if args.min_std is not None else (0.015 if is_polish else 0.025)
    max_std = 0.09 if is_polish else 0.28
    lr = float(args.lr) if args.lr is not None else (7.0e-5 if is_polish else 2.5e-4)
    if args.blind_dropout is not None:
        blind_dropout = float(args.blind_dropout)
    elif is_foothold:
        blind_dropout = 0.15
    else:
        blind_dropout = 0.30 if is_polish else 0.50
    height_noise_std_m = 0.010 if is_polish else (0.012 if is_foothold else 0.015)
    patch_mask_prob = 0.15 if is_polish else (0.20 if is_foothold else 0.35)
    if args.actor_scan_init_scale is not None:
        scan_init_scale: float | None = float(args.actor_scan_init_scale)
    elif arch in ("foothold_conv2d", "perceptive_conv2d") or args.init_weights is not None or args.resume is not None:
        scan_init_scale = None
    else:
        scan_init_scale = 0.05
    scan_weight_decay = 0.0 if is_foothold else float(args.actor_scan_weight_decay)
    return {
        "is_polish": is_polish,
        "slope_polish": is_slope_polish,
        "watchdog_near_zero_threshold": 0.0 if is_slope_polish else 1e-2,
        "arch": arch,
        "use_dual_critic": use_dual_critic,
        "dual_critic_reg_weight": float(getattr(args, "dual_critic_reg_weight", 0.35)),
        "init_std": init_std,
        "min_std": min_std,
        "max_std": max_std,
        "lr": lr,
        "blind_dropout_prob": blind_dropout,
        "height_noise_std_m": height_noise_std_m,
        "patch_mask_prob": patch_mask_prob,
        "actor_scan_init_scale": scan_init_scale,
        "actor_scan_weight_decay": scan_weight_decay,
    }


def train_standup(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures_path = Path(args.fixtures)
    fixture_variant = str(getattr(args, "fixture_variant", "v1"))
    if not fixtures_path.is_file():
        print(f"[FIXTURES] Generating settled {fixture_variant} StandUp fixtures at {fixtures_path}...", flush=True)
        generate_standup_fixtures(
            fixtures_path,
            seed=args.seed,
            workers=args.fixture_workers,
            variant=fixture_variant,
        )

    hp = resolve_standup_train_hparams(args)
    is_polish = bool(hp["is_polish"])
    arch = str(hp["arch"])
    use_dual_critic = bool(hp["use_dual_critic"])
    dual_critic_reg_weight = float(hp["dual_critic_reg_weight"])
    init_std = float(hp["init_std"])
    min_std = float(hp["min_std"])
    max_std = float(hp["max_std"])
    lr = float(hp["lr"])
    scan_init_scale = hp["actor_scan_init_scale"]
    scan_weight_decay = float(hp["actor_scan_weight_decay"])

    dr_cfg = V3SensorActuatorDRConfig(
        enabled=True,
        height_noise_std_m=float(hp["height_noise_std_m"]),
        patch_mask_prob=float(hp["patch_mask_prob"]),
        obs_lag_frames_range=(1, 2),
        blind_dropout_prob=float(hp["blind_dropout_prob"]),
        damping_scale_range=(0.80, 1.25),
        kp_scale_range=(0.85, 1.15),
        friction_range=(0.25, 1.60),
        seed=int(args.seed),
    )
    world_cats = V3_TERRAIN_CATEGORIES + ("slope_15deg_wide",) if bool(getattr(args, "slope15_wide", False)) else V3_TERRAIN_CATEGORIES
    world = V3DualMassTerrainWorld(
        int(args.num_envs),
        categories=world_cats,
        device=str(args.device),
        nconmax=56,
        njmax=256,
        seed=int(args.seed),
        dr=dr_cfg,
        enable_physics_dr=True,
        use_cuda_graph=True,
    )
    try:
        disable_pull = bool(is_polish or args.disable_pull)
        task = V3HostStandupTask(
            world,
            fixtures_path=fixtures_path,
            episode_s=float(args.episode_s),
            action_gain=float(args.action_gain),
            max_pull_force_n=0.0 if disable_pull else float(args.max_pull_n),
            disable_pull=disable_pull,
            polish_mode=is_polish,
            slope_polish=bool(hp["slope_polish"]),
            use_dual_critic=use_dual_critic,
            dual_critic_reg_weight=dual_critic_reg_weight,
            seed=int(args.seed),
        )
        if is_polish:
            task.curr_level = 1.0
        else:
            task.curr_level = min(1.0, max(0.0, float(args.init_curr_level)))

        # Fast 2-tick preflight check + HoST +120 N vertical wrench sign verification before launching PPO
        zeros_act = torch.zeros((int(args.num_envs), 18), device=torch.device(args.device), dtype=torch.float32)
        for _ in range(2):
            obs_next, term_obs, rew, done, timeout, stats = task.step(zeros_act)
            assert int((world.overflow != 0).sum().item()) == 0, "MJWarp overflow during 2-tick preflight!"
            assert bool(torch.isfinite(obs_next["actor"]).all()), "Non-finite actor obs during preflight!"
            assert bool(torch.isfinite(obs_next["privileged"]).all()), "Non-finite privileged obs during preflight!"
            assert bool(torch.isfinite(rew).all()), "Non-finite reward during preflight!"
        task.reset(torch.ones(int(args.num_envs), dtype=torch.bool, device=torch.device(args.device)))
        snap0 = task.snapshot()
        tgt_zero = task.actions(zeros_act, task.observe()["actor"]).detach()
        world.set_torso_wrench(torch.zeros((int(args.num_envs), 3), device=torch.device(args.device), dtype=torch.float32))
        world.step(tgt_zero, apply_sensor_dr=False, apply_dynamic_perturb=False)
        vz_zero = world.qvel[:, 2].clone()
        task.restore(snap0)
        up_wrench = torch.zeros((int(args.num_envs), 3), device=torch.device(args.device), dtype=torch.float32)
        up_wrench[:, 2] = 120.0
        world.set_torso_wrench(up_wrench)
        world.step(tgt_zero, apply_sensor_dr=False, apply_dynamic_perturb=False)
        dvz_mean = float((world.qvel[:, 2] - vz_zero).mean().item())
        assert dvz_mean > 0.0, f"HoST +120N pull wrench failed to lift torso velocity: dvz={dvz_mean}"
        task.restore(snap0)
        print(f"[PREFLIGHT] 2-tick GPU V3DualMassTerrainWorld + HoST +120N pull dvz={dvz_mean:+.4f} PASSED", flush=True)

        cfg = V3PPOConfig(
            total_updates=int(args.updates),
            horizon=int(args.horizon),
            num_mini_batches=int(getattr(args, "num_mini_batches", 4)),
            max_micro_batch_size=int(getattr(args, "max_micro_batch", 4096)),
            use_amp=not bool(getattr(args, "no_amp", False)),
            seed=int(args.seed),
            device=str(args.device),
            skill="standup",
            arch=arch,
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=init_std,
            min_std=min_std,
            max_std=max_std,
            entropy_coef_start=8e-5 if is_polish else 0.0008,
            entropy_coef_end=1e-5 if is_polish else 0.0002,
            schedule="fixed",
            gamma=0.994,
            learning_rate=lr,
            actor_scan_init_scale=scan_init_scale,
            actor_scan_weight_decay=scan_weight_decay,
            freeze_actor_extero=False,
            use_dual_critic=use_dual_critic,
            dual_critic_reg_weight=dual_critic_reg_weight,
            use_symmetry=bool(args.use_symmetry),
            symmetry_mirror_loss_coeff=float(args.symmetry_coeff),
            checkpoint_interval=50,
            export_interval=int(getattr(args, "export_interval", 100)),
            best_warmup_updates=min(max(int(args.critic_warmup) + 25, 40, int(args.updates) // 3), max(1, int(args.updates) - 1)),
            critic_warmup_updates=int(args.critic_warmup),
            watchdog_enabled=True,
            watchdog_interval=25,
            watchdog_stall_updates=250,
            watchdog_near_zero_threshold=float(hp["watchdog_near_zero_threshold"]),
            primary_metric_key="primary_metric_mean",
        )
        res = run_v3_ppo_loop(
            task,
            task.actions,
            out_dir,
            cfg,
            resume_path=args.resume,
            init_weights_path=args.init_weights,
            symmetry_fn=standup_symmetry_augment if args.use_symmetry else None,
            metadata={
                "stage": args.stage,
                "slope_polish": bool(hp["slope_polish"]),
                "slope15_wide": bool(getattr(args, "slope15_wide", False)),
                "arch": arch,
                "use_dual_critic": use_dual_critic,
                "dual_critic_reg_weight": dual_critic_reg_weight,
                "fixture_variant": fixture_variant,
                "num_envs": int(args.num_envs),
                "episode_s": float(args.episode_s),
                "action_gain": float(args.action_gain),
                "max_pull_force_n": task.max_pull_force_n,
                "fixtures": str(fixtures_path),
                "blind_dropout_prob": float(dr_cfg.blind_dropout_prob),
                "height_noise_std_m": float(dr_cfg.height_noise_std_m),
                "patch_mask_prob": float(dr_cfg.patch_mask_prob),
                "actor_scan_init_scale": scan_init_scale,
                "actor_scan_weight_decay": scan_weight_decay,
                "freeze_actor_extero": False,
                "use_symmetry": bool(args.use_symmetry),
            },
        )
        # Ensure canonical standup_v3.onnx exists (copy final actor.onnx; colab_run selects winner vs best_actor.onnx via CPU eval)
        actor_onnx = out_dir / "actor.onnx"
        standup_onnx = out_dir / "standup_v3.onnx"
        extero_sens = None
        if actor_onnx.is_file():
            shutil.copyfile(actor_onnx, standup_onnx)
            extero_sens = measure_onnx_extero_sensitivity(
                standup_onnx,
                mode="standup",
                out_json=out_dir / "extero_sensitivity.json",
            )
        policy_json = out_dir / "policy_v3.json"
        last_tm = (res.get("last_row") or {}).get("task_metrics") or {}
        write_json(out_dir / "train_summary.json", {
            "stage": args.stage,
            "slope_polish": bool(hp["slope_polish"]),
            "arch": arch,
            "use_dual_critic": use_dual_critic,
            "fixture_variant": fixture_variant,
            "last_update": res.get("last_update"),
            "best_update": res.get("best_update"),
            "best_metric": res.get("best_metric"),
            "final_primary_metric": (res.get("last_row") or {}).get("primary_metric"),
            "final_curr_stand_rate": last_tm.get("curr_stand_rate_mean"),
            "final_up85_rate": last_tm.get("up85_rate_mean"),
            "final_stand_rate": last_tm.get("stand_rate_mean"),
            "final_strict_stand_rate": last_tm.get("strict_stand_rate_mean"),
            "final_in_stand_mode": last_tm.get("in_stand_mode_mean"),
            "final_ep_rom_clean": last_tm.get("ep_rom_clean_mean"),
            "final_ep_sp_clean": last_tm.get("ep_sp_clean_mean"),
            "final_ep_hb_clean": last_tm.get("ep_hb_clean_mean"),
            "final_xy_drift": last_tm.get("xy_drift_mean"),
            "final_perceptive_stand_rate": last_tm.get("perceptive_stand_rate_mean"),
            "final_blind_stand_rate": last_tm.get("blind_stand_rate_mean"),
            "final_stagnant_rate": last_tm.get("stagnant_rate_mean"),
            "extero_sensitivity": extero_sens,
            "policy_sps": (res.get("last_row") or {}).get("policy_sps"),
            "has_actor_onnx": actor_onnx.is_file(),
            "has_best_actor_onnx": (out_dir / "best_actor.onnx").is_file(),
            "has_policy_json": policy_json.is_file(),
        })
        return res
    finally:
        world.close()


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    res = train_standup(args)
    print(json.dumps({
        "output_dir": res["output_dir"],
        "last_update": res["last_update"],
        "best_update": res.get("best_update"),
        "best_metric": res.get("best_metric"),
        "last_primary_metric": (res.get("last_row") or {}).get("primary_metric"),
    }, indent=2))


if __name__ == "__main__":
    main()
