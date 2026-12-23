"""Colab Wave 2 Orchestrator: Rollout Mining + VegaML Calibration + HF System 1.5 Arena.

Strictly uses ``rua-*`` Colab sessions via ``ColabSlotCoordinator``, keeps all
Goose/foreign sessions untouched, and cleans up its own session deterministically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .slot_coordinator import (
    COLAB_EXEC,
    ColabSlotCoordinator,
    _run_wsl_bash,
    win_to_wsl_path,
)
from ..adapters.sai001_arena import resolve_sai_labs_root, resolve_sai_robots_root


def _sync_minimal_workspace_to_colab(
    coord: ColabSlotCoordinator,
    session_name: str,
    *,
    sai_labs_root: Path,
    sai_robots_root: Path,
) -> None:
    """Pack and upload only the read-only Sai001 assets + rua_infra code (~25 MB gzip)."""
    mk = coord.ssh_exec(
        session_name,
        "mkdir -p /content/Sai_Labs/experiments/rua_infra "
        "/content/Sai_Labs/Godot_Sim2Sim/src/sim2sim/assets/sai "
        "/content/Sai_Robots/robots/Sai_Agent_001/models/full "
        "/content/Sai_Robots/robots/Sai_Agent_001/models/tasks "
        "/content/Sai_Robots/shared "
        "/content/Sai_Robots/src/sai_agent",
        timeout_s=45.0,
    )
    if mk.returncode != 0:
        raise RuntimeError(f"Remote mkdir failed: {mk.stderr or mk.stdout}")

    labs_wsl = win_to_wsl_path(sai_labs_root)
    robots_wsl = win_to_wsl_path(sai_robots_root)
    ssh_cmd = f"{COLAB_EXEC} --config {shlex.quote(coord.config_path)} ssh -s {shlex.quote(session_name)} --"

    # 1. Sync Sai_Labs subset (experiments/rua_infra + Godot sai assets + sai_suspension.py)
    cmd_labs = (
        f"tar -C {shlex.quote(labs_wsl)} "
        f"--exclude='__pycache__' --exclude='.pytest_cache' --exclude='experiments/rua_infra/data' --exclude='experiments/rua_infra/artifacts' "
        f"-czf - "
        f"experiments/rua_infra "
        f"Godot_Sim2Sim/src/sim2sim/assets/sai "
        f"Godot_Sim2Sim/src/sim2sim/sai_suspension.py "
        f"| {ssh_cmd} 'tar -C /content/Sai_Labs -xzf -'"
    )
    r1 = _run_wsl_bash(cmd_labs, timeout_s=180.0)
    if r1.returncode != 0:
        raise RuntimeError(f"Sync Sai_Labs subset failed: {r1.stderr or r1.stdout}")

    # 2. Sync read-only Sai_Robots minimal Sai_Agent_001 subset (skip heavy .glb files)
    cmd_robots = (
        f"tar -C {shlex.quote(robots_wsl)} "
        f"--exclude='__pycache__' --exclude='*.glb' "
        f"-czf - "
        f"robots/catalog.json "
        f"robots/Sai_Agent_001/models/tasks "
        f"robots/Sai_Agent_001/models/full/robot.xml "
        f"robots/Sai_Agent_001/models/full/visual.xml "
        f"robots/Sai_Agent_001/models/full/robot.json "
        f"robots/Sai_Agent_001/models/full/contacts "
        f"robots/Sai_Agent_001/models/full/visuals "
        f"shared "
        f"src/sai_agent "
        f"| {ssh_cmd} 'tar -C /content/Sai_Robots -xzf -'"
    )
    r2 = _run_wsl_bash(cmd_robots, timeout_s=240.0)
    if r2.returncode != 0:
        raise RuntimeError(f"Sync Sai_Robots subset failed: {r2.stderr or r2.stdout}")


def run_wave2_on_colab(
    *,
    tier: str = "throughput",
    episodes: int = 140,
    include_hf: bool = True,
    max_hf_samples: int = 60,
    keep_session: bool = False,
) -> dict[str, object]:
    labs_root = resolve_sai_labs_root()
    robots_root = resolve_sai_robots_root()
    coord = ColabSlotCoordinator(job_tag="wave2")
    session_name, gpu = coord.provision(role="sys15", tier=tier, reuse_existing=True)
    print(f"[wave2-colab] Provisioned session={session_name} gpu={gpu}", flush=True)

    try:
        t0 = time.perf_counter()
        _sync_minimal_workspace_to_colab(
            coord, session_name, sai_labs_root=labs_root, sai_robots_root=robots_root
        )
        print(f"[wave2-colab] Workspace synced in {time.perf_counter() - t0:.1f}s", flush=True)

        # Install deps in isolated venv (/content/rua_venv) without breaking Colab system PyTorch
        setup_cmd = (
            "set -e; "
            "if [ ! -x /content/rua_venv/bin/python ]; then "
            "  uv venv --python 3.12 /content/rua_venv; "
            "fi; "
            "uv pip install --python /content/rua_venv/bin/python -q "
            "mujoco==3.15.0 numpy==2.3.1 scipy onnx onnxruntime onnxscript torch "
            "transformers accelerate huggingface_hub pillow laya; "
            "/content/rua_venv/bin/python -c \"import torch, mujoco, onnxruntime, transformers; "
            "print('COLAB_ENV_OK cuda=', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\""
        )
        res_setup = coord.ssh_exec(session_name, setup_cmd, timeout_s=420.0)
        print(res_setup.stdout.strip(), flush=True)
        if res_setup.returncode != 0:
            raise RuntimeError(f"Colab env setup failed: {res_setup.stderr or res_setup.stdout}")

        # Mine rollout dataset with EGL offscreen rendering
        mine_cmd = (
            "set -e; cd /content/Sai_Labs; "
            "export SAI_ROBOTS_ROOT=/content/Sai_Robots; "
            "export MUJOCO_GL=egl; "
            "export OMP_NUM_THREADS=2; "
            f"/content/rua_venv/bin/python -m experiments.rua_infra.colab.rollout_miner "
            f"--out-dir experiments/rua_infra/data/rollouts_v1 --episodes {int(episodes)} --img-size 128"
        )
        res_mine = coord.ssh_exec(session_name, mine_cmd, timeout_s=420.0)
        print(res_mine.stdout.strip(), flush=True)
        if res_mine.returncode != 0:
            raise RuntimeError(f"Colab rollout mining failed: {res_mine.stderr or res_mine.stdout}")

        # Run System 1.5 VegaML training + conformal calibration + HF benchmark arena
        hf_flag = "--hf" if include_hf else ""
        bench_cmd = (
            "set -e; cd /content/Sai_Labs; "
            "export SAI_ROBOTS_ROOT=/content/Sai_Robots; "
            "export HF_HUB_DISABLE_TELEMETRY=1; "
            f"/content/rua_venv/bin/python -m experiments.rua_infra.system15.arena_benchmark "
            f"--dataset experiments/rua_infra/data/rollouts_v1/sai001_rollouts.npz "
            f"--meta experiments/rua_infra/data/rollouts_v1/sai001_rollouts_meta.jsonl "
            f"--out-dir experiments/rua_infra/artifacts {hf_flag} --max-hf-samples {int(max_hf_samples)}"
        )
        res_bench = coord.ssh_exec(session_name, bench_cmd, timeout_s=600.0)
        print(res_bench.stdout.strip(), flush=True)
        if res_bench.returncode != 0:
            raise RuntimeError(f"Colab benchmark failed: {res_bench.stderr or res_bench.stdout}")

        # Pull artifacts & rollout dataset back locally
        local_art = labs_root / "experiments" / "rua_infra" / "artifacts"
        local_data = labs_root / "experiments" / "rua_infra" / "data" / "rollouts_v1"
        coord.pull_from_session(session_name, "/content/Sai_Labs/experiments/rua_infra/artifacts", local_art)
        coord.pull_from_session(session_name, "/content/Sai_Labs/experiments/rua_infra/data/rollouts_v1", local_data)
        print(f"[wave2-colab] Pulled artifacts to {local_art} and rollouts to {local_data}", flush=True)
        return json.loads((local_art / "arena_benchmark_report.json").read_text(encoding="utf-8"))
    finally:
        if not keep_session:
            try:
                coord.stop_session(session_name)
                print(f"[wave2-colab] Stopped session {session_name}", flush=True)
            except Exception as exc:
                print(f"[wave2-colab] WARNING stop_session failed: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Wave 2 on Colab")
    parser.add_argument("--tier", choices=("throughput", "heavy"), default="throughput")
    parser.add_argument("--episodes", type=int, default=140)
    parser.add_argument("--no-hf", action="store_true")
    parser.add_argument("--max-hf-samples", type=int, default=60)
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()

    rep = run_wave2_on_colab(
        tier=args.tier,
        episodes=args.episodes,
        include_hf=not args.no_hf,
        max_hf_samples=args.max_hf_samples,
        keep_session=args.keep_session,
    )
    print("\n=== Final Colab Wave 2 Report ===")
    print(rep["markdown_table"])


if __name__ == "__main__":
    main()
