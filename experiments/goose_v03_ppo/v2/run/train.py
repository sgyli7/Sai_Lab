"""Train or fine-tune Goose V0.3R3 V2 dynamic bird-leg running (`266 -> 18` ABI)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
import json
import math
import os
from pathlib import Path
import shutil
import signal
from typing import Iterator

import torch

from ...plant import write_json
from ..common.abi import shared_artifacts_root
from ..common.ppo_loop import DeadPolicyError, PPOConfig, _atomic_torch_save, build_v2_ppo, run_ppo_loop
from ..common.terrain_gpu import DRConfig, DRFastWorld
from .symmetry import run_symmetry_cfg
from .task import RunTask, RunTaskConfig

GB10_LOCK_PATH = Path("/tmp/sai_lab_goose_v2_gb10.lock")


@contextmanager
def _gb10_lock(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    GB10_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GB10_LOCK_PATH.open("a+", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _prepare_init_resume(
    init_checkpoint: Path,
    task: RunTask,
    ppo_cfg: PPOConfig,
    symmetry_cfg: dict | None,
    output_dir: Path,
) -> Path:
    """Seed `output_dir/resume.pt` at update=0 from a flat/prior checkpoint without touching task/world layout."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_file = output_dir / "resume.pt"
    ckpt = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
    obs = task.observe()
    ppo = build_v2_ppo(task, ppo_cfg, obs, symmetry_cfg=symmetry_cfg)
    ppo.load(
        ckpt["ppo"],
        load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
        strict=True,
    )
    dist = getattr(ppo.actor, "distribution", None)
    with torch.no_grad():
        if dist is not None and hasattr(dist, "log_std_param"):
            dist.log_std_param.fill_(math.log(float(ppo_cfg.init_std)))
        elif dist is not None and hasattr(dist, "std_param"):
            dist.std_param.fill_(float(ppo_cfg.init_std))
    ppo.learning_rate = float(ppo_cfg.learning_rate)
    for group in ppo.optimizer.param_groups:
        group["lr"] = float(ppo_cfg.learning_rate)

    payload = {
        "update": 0,
        "transitions": 0,
        "ppo": ppo.save(),
        "task": task.snapshot(),
        "lr": float(ppo_cfg.learning_rate),
        "entropy_coef": float(ppo_cfg.entropy_coef_start),
        "elapsed_seconds": 0.0,
        "config": asdict(ppo_cfg),
        "initialized_from": str(init_checkpoint),
    }
    _atomic_torch_save(payload, resume_file)
    return resume_file


def build_world(args: argparse.Namespace):
    if args.stage == "flat":
        dr = DRConfig(
            enabled=not args.no_dr,
            friction_range=(0.45, 1.15),
            foot_height_range_m=(-0.005, 0.007),
            spawn_z_jitter_m=0.004,
            impulse_prob_per_tick=0.015,
            impulse_fraction_range=(0.02, 0.08),
            impulse_duration_ticks=5,
            seed=args.seed,
        )
        return DRFastWorld(
            args.num_envs,
            device=args.device,
            grouped=args.grouped,
            nconmax=args.nconmax,
            njmax=args.njmax,
            dr=dr,
        )
    from ...terrain import terrain_ids
    from .cpu_world import CPUTerrainWorld

    cases = None
    if getattr(args, "terrain_heavy", False):
        if args.num_envs % 8 != 0:
            raise ValueError("--terrain-heavy requires --num-envs divisible by 8")
        mild = terrain_ids("train", ("mild",))
        moderate = terrain_ids("train", ("moderate",))
        corners = [(mass, hot) for mass in ("light", "heavy") for hot in (False, True)]
        # 25% flat + 37.5% train-mild (5mm) + 37.5% train-moderate (10mm)
        slot_kinds = ("flat", "mild", "moderate", "mild", "moderate", "flat", "mild", "moderate")
        cases = []
        for idx in range(args.num_envs):
            mass, hot = corners[idx % 4]
            kind = slot_kinds[(idx // 4) % 8]
            if kind == "flat":
                scene = "flat"
            elif kind == "mild":
                scene = mild[(idx // 16) % len(mild)]
            else:
                scene = moderate[(idx // 16) % len(moderate)]
            cases.append((mass, hot, scene))
    return CPUTerrainWorld(args.num_envs, device=args.device, workers=args.workers, cases=cases)


def publish_locomotion_run(output_dir: Path) -> None:
    """Copy actor.onnx -> locomotion_run.onnx if exported cleanly."""
    src_onnx = output_dir / "actor.onnx"
    src_json = output_dir / "policy.json"
    if src_onnx.is_file():
        shutil.copy2(src_onnx, output_dir / "locomotion_run.onnx")
    if src_json.is_file():
        data = json.loads(src_json.read_text(encoding="utf-8"))
        data["canonical_actor"] = "locomotion_run.onnx"
        write_json(output_dir / "policy_locomotion_run.json", data)


def train(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "terrain" and args.device.startswith("cuda"):
        raise ValueError("Terrain stage runs on CPU MuJoCo 3.15.0 (--device cpu)")

    stop_flag = False

    def _on_signal(_signum, _frame) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    use_lock = args.stage == "flat" and args.device.startswith("cuda") and not args.no_lock
    with _gb10_lock(use_lock):
        world = build_world(args)
        try:
            task_cfg = RunTaskConfig(
                phase_hz=args.phase_hz,
                action_gain=args.action_gain,
                knee_bend=args.knee_bend,
                seed=args.seed,
                max_speed_m_s=args.max_speed,
                fail_penalty=args.fail_penalty,
                min_progress=args.min_progress,
            )
            task = RunTask(world, task_cfg)
            ppo_cfg = PPOConfig(
                total_updates=args.updates,
                horizon=args.horizon,
                seed=args.seed,
                device=args.device,
                skill="run",
                phase_hz=args.phase_hz,
                hidden_dims=(512, 256, 128),
                activation="elu",
                obs_normalization=True,
                use_rnn=False,
                init_std=args.init_std,
                min_std=0.05,
                max_std=0.80,
                entropy_coef_start=args.entropy_start,
                entropy_coef_end=args.entropy_end,
                desired_kl=args.desired_kl,
                schedule=args.schedule,
                learning_rate=args.lr,
                num_learning_epochs=5,
                num_mini_batches=4,
                checkpoint_interval=args.checkpoint_interval,
                export_interval=args.export_interval,
                watchdog_enabled=not args.no_watchdog,
                watchdog_interval=25,
                watchdog_stall_updates=150,
                watchdog_near_zero_threshold=0.01,
                watchdog_min_delta=1e-3,
                primary_metric_key="vx_mean",
            )
            sym_cfg = None if args.no_symmetry else run_symmetry_cfg(task.action_map, coeff=args.sym_coeff)

            resume_path: str | Path | None = args.resume
            if args.init_checkpoint is not None:
                if args.resume is not None:
                    raise ValueError("Specify at most one of --resume or --init-checkpoint")
                resume_path = _prepare_init_resume(
                    Path(args.init_checkpoint),
                    task,
                    ppo_cfg,
                    sym_cfg,
                    output,
                )

            meta = {
                "stage": args.stage,
                "num_envs": args.num_envs,
                "task_config": asdict(task_cfg),
                "symmetry_enabled": sym_cfg is not None,
                "sym_coeff": args.sym_coeff if sym_cfg is not None else 0.0,
                "dr_enabled": not args.no_dr if args.stage == "flat" else False,
            }
            try:
                summary = run_ppo_loop(
                    task,
                    task.action_map,
                    output,
                    ppo_cfg,
                    resume_path=resume_path,
                    symmetry_cfg=sym_cfg,
                    metadata=meta,
                    stop_requested=lambda: stop_flag,
                )
            except DeadPolicyError as exc:
                print(json.dumps({"event": "dead_policy_abort", "error": str(exc), **exc.diagnostics}), flush=True)
                return 2

            publish_locomotion_run(output)
            print(json.dumps({"event": "train_complete", **summary}, default=str), flush=True)
            return 0
        finally:
            world.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("flat", "terrain"), nargs="?", default="flat")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--nconmax", type=int, default=64)
    parser.add_argument("--njmax", type=int, default=320)

    parser.add_argument("--phase-hz", type=float, default=2.0)
    parser.add_argument("--action-gain", type=float, default=0.60)
    parser.add_argument("--knee-bend", type=float, default=0.30)
    parser.add_argument("--max-speed", type=float, default=1.00)
    parser.add_argument("--fail-penalty", type=float, default=-10.0)
    parser.add_argument("--min-progress", type=float, default=0.0)

    parser.add_argument("--init-std", type=float, default=0.14)
    parser.add_argument("--entropy-start", type=float, default=0.003)
    parser.add_argument("--entropy-end", type=float, default=0.0004)
    parser.add_argument("--desired-kl", type=float, default=0.01)
    parser.add_argument("--schedule", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--terrain-heavy", action="store_true")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--sym-coeff", type=float, default=1.0)
    parser.add_argument("--no-symmetry", action="store_true")
    parser.add_argument("--no-dr", action="store_true")
    parser.add_argument("--no-watchdog", action="store_true")
    parser.add_argument("--no-lock", action="store_true")

    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--export-interval", type=int, default=50)
    parser.add_argument("--resume")
    parser.add_argument("--init-checkpoint", type=Path)

    args = parser.parse_args(argv)
    if args.stage == "terrain":
        if args.device == "cuda:0":
            args.device = "cpu"
        if args.num_envs is None:
            args.num_envs = 64
        if args.updates is None:
            args.updates = 40
        if args.lr is None:
            args.lr = 8e-5
    else:
        if args.num_envs is None:
            args.num_envs = 4096
        if args.updates is None:
            args.updates = 1000
        if args.lr is None:
            args.lr = 3e-4
    if args.output is None:
        args.output = shared_artifacts_root() / "run" / args.stage
    return args


def main() -> None:
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    args = parse_args()
    raise SystemExit(train(args))


if __name__ == "__main__":
    main()
