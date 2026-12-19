"""Phase 0A Colab GPU parity and batched throughput audit for Goose V3 100 Hz terrain arena."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np

from experiments.goose_v03_ppo.plant import write_json
from experiments.goose_v03_ppo.v2.colab.launcher import (
    ASSIGN_TIMEOUT_S,
    GPU_TIERS,
    REMOTE_PYTHON,
    ColabSession,
    bootstrap_remote_venv,
    colab_sessions,
    sync_payload,
)
from experiments.goose_v03_ppo.v3.abi import (
    V3_BEAK_AXIS,
    V3_HEIGHT_SCAN_DIM,
    V3_IMPLICIT_KD,
    V3_N_JOINTS,
    V3_PHYSICS_DT,
    V3_POLICY_DT,
    V3_SUBSTEPS,
    compute_v3_joint_stability,
    v3_artifacts_root,
)
from experiments.goose_v03_ppo.v3.terrain_arena import (
    V3_PARITY_TILES,
    V3_TERRAIN_CATEGORIES,
    V3CPUTerrainWorld,
)

DEFAULT_AUDIT_JSON = v3_artifacts_root() / "infra/phase0a_gpu_terrain_audit.json"
PARITY_DQ_TOL = 5.0e-3
PARITY_SCAN_TOL = 2.0e-3
PARITY_STEP50_DQ_TOL = 1.0e-2
PARITY_STEP50_SCAN_TOL = 5.0e-3
MIN_POLICY_SPS = 8000.0
PARITY_STEPS = 50


def _build_parity_schedule(world: V3CPUTerrainWorld, steps: int = PARITY_STEPS) -> np.ndarray:
    """Build a deterministic smooth 50-step (1.0 s) 100 Hz target schedule within hardware bounds."""
    stand = world.data.qpos[world.drive.qadr].copy()
    lo, hi = world.drive.ranges.T
    schedule = np.zeros((steps, V3_N_JOINTS), dtype=np.float32)
    for t in range(steps):
        tgt = stand.copy()
        s = math.sin(2.0 * math.pi * (t + 1) / 25.0)
        for j, name in enumerate(world.drive.names):
            sign = -1.0 if name.startswith("left_") else 1.0
            if "hip_pitch" in name or "ankle_pitch" in name:
                tgt[j] += sign * 0.025 * s
            elif "knee" in name:
                tgt[j] -= sign * 0.050 * s
        tgt[V3_BEAK_AXIS] = -0.18 * (0.5 - 0.5 * math.cos(2.0 * math.pi * (t + 1) / 25.0))
        schedule[t] = np.clip(tgt, lo, hi).astype(np.float32)
    return schedule


def compute_cpu_terrain_parity_refs(*, mass: str = "light", steps: int = PARITY_STEPS) -> dict[str, Any]:
    """Compute CPU MuJoCo 3.15.0 100 Hz implicit-PD 1-step & 50-step golden references across 5 parity tiles."""
    refs: dict[str, Any] = {}
    for tile_id in V3_PARITY_TILES:
        world = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, implicit_kd=V3_IMPLICIT_KD)
        schedule = _build_parity_schedule(world, steps=steps)
        init_qpos = world.data.qpos.copy()
        init_scan = world.query_height_scan()
        init_ncon = int(world.data.ncon)

        step1_out: dict[str, Any] | None = None
        step1_scan: np.ndarray | None = None
        last_out: dict[str, Any] | None = None
        beak_q_min = float(world.data.qpos[world.drive.qadr[V3_BEAK_AXIS]])
        beak_q_max = beak_q_min
        max_abs_beak_qd = 0.0

        for t in range(steps):
            out = world.step(schedule[t], substeps=V3_SUBSTEPS)
            bq = float(world.data.qpos[world.drive.qadr[V3_BEAK_AXIS]])
            bqd = abs(float(world.data.qvel[world.drive.dadr[V3_BEAK_AXIS]]))
            beak_q_min = min(beak_q_min, bq)
            beak_q_max = max(beak_q_max, bq)
            max_abs_beak_qd = max(max_abs_beak_qd, bqd)
            if t == 0:
                step1_out = out
                step1_scan = world.query_height_scan()
            last_out = out

        assert step1_out is not None and step1_scan is not None and last_out is not None
        step50_scan = world.query_height_scan()
        refs[tile_id] = {
            "tile_id": tile_id,
            "steps": int(steps),
            "substeps_per_step": V3_SUBSTEPS,
            "schedule": schedule.tolist(),
            "init_qpos": init_qpos.tolist(),
            "init_scan": init_scan.tolist(),
            "init_ncon": init_ncon,
            "step1_qpos": step1_out["qpos"].tolist(),
            "step1_qvel": step1_out["qvel"].tolist(),
            "step1_ncon": int(step1_out["ncon"]),
            "step1_foot_load": step1_out["foot_load"].tolist(),
            "step1_scan": step1_scan.tolist(),
            "step50_qpos": last_out["qpos"].tolist(),
            "step50_qvel": last_out["qvel"].tolist(),
            "step50_ncon": int(last_out["ncon"]),
            "step50_foot_load": last_out["foot_load"].tolist(),
            "step50_scan": step50_scan.tolist(),
            "beak_q_range": [beak_q_min, beak_q_max],
            "max_abs_beak_qd": max_abs_beak_qd,
        }

    stability = {}
    for m in ("light", "heavy"):
        rows = compute_v3_joint_stability(m, dt=V3_PHYSICS_DT, implicit_kd=V3_IMPLICIT_KD)
        by_name = {r["joint"]: r for r in rows}
        stability[m] = {
            "all_stable": all(r["stable"] for r in rows),
            "max_abs_eig_overall": max(r["max_abs_eig"] for r in rows),
            "beak_implicit_max_abs_eig": by_name["beak_input_rotor"]["max_abs_eig"],
            "beak_explicit_max_abs_eig": by_name["beak_input_rotor"]["explicit_kd_max_abs_eig"],
            "left_ankle_roll_max_abs_eig": by_name["left_ankle_roll"]["max_abs_eig"],
            "right_ankle_roll_max_abs_eig": by_name["right_ankle_roll"]["max_abs_eig"],
        }

    return {
        "mass": mass,
        "physics_dt_s": V3_PHYSICS_DT,
        "policy_dt_s": V3_POLICY_DT,
        "substeps": V3_SUBSTEPS,
        "implicit_kd": V3_IMPLICIT_KD,
        "beak_qadr": int(V3CPUTerrainWorld(mass=mass, tile_id="flat").drive.qadr[V3_BEAK_AXIS]),
        "beak_dadr": int(V3CPUTerrainWorld(mass=mass, tile_id="flat").drive.dadr[V3_BEAK_AXIS]),
        "tiles": refs,
        "stability_100hz": stability,
    }


_REMOTE_AUDIT_SCRIPT = r'''
import gc
import json
import os
import sys
from time import perf_counter

import warp as wp
wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
wp.config.deterministic_max_records = 32
wp.init()

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch

from experiments.goose_v03_ppo.v3.abi import (
    V3_BEAK_AXIS,
    V3_HEIGHT_SCAN_DIM,
    V3_IMPLICIT_KD,
    V3_N_JOINTS,
    V3_PHYSICS_DT,
    V3_POLICY_DT,
)
from experiments.goose_v03_ppo.v3.terrain_arena import (
    V3_PARITY_TILES,
    V3_TERRAIN_CATEGORIES,
    V3GPUTerrainWorld,
    V3SensorActuatorDRConfig,
)


def _env0_ncon(world: V3GPUTerrainWorld) -> int:
    nacon = min(int(world.wp.to_torch(world.wdata.nacon)[0].item()), int(world.wdata.naconmax))
    if nacon <= 0:
        return 0
    wids = world.wp.to_torch(world.wdata.contact.worldid)[:nacon]
    return int((wids == 0).sum().item())


def run_parity(payload: dict) -> dict:
    mass = payload["mass"]
    beak_qadr = int(payload["beak_qadr"])
    beak_dadr = int(payload["beak_dadr"])
    results = {}

    for tile_id in V3_PARITY_TILES:
        ref = payload["tiles"][tile_id]
        schedule = np.asarray(ref["schedule"], dtype=np.float32)
        world = V3GPUTerrainWorld(
            num_envs=4,
            mass=mass,
            tile_id=tile_id,
            device="cuda:0",
            nconmax=48,
            njmax=192,
            implicit_kd=V3_IMPLICIT_KD,
            enable_physics_dr=False,
            use_cuda_graph=False,
        )
        world.reset()
        init_scan_gpu = world.raw_height_scan[0].detach().cpu().numpy()
        init_scan_err = float(np.max(np.abs(init_scan_gpu - np.asarray(ref["init_scan"], dtype=np.float32))))

        step1_gpu_q = None
        step1_gpu_qd = None
        step1_gpu_scan = None
        step1_ncon = 0
        step1_fload = None
        beak_min = float("inf")
        beak_max = float("-inf")
        max_beak_qd = 0.0
        overflow_any = False

        for t in range(len(schedule)):
            tgt = torch.from_numpy(schedule[t]).to(device="cuda:0", dtype=torch.float32).unsqueeze(0).expand(4, -1)
            _, scan_t = world.step(tgt, apply_sensor_dr=False, apply_dynamic_perturb=False)
            world.compute_stream.synchronize()
            overflow_any = overflow_any or bool((world.overflow != 0).any().item())
            bq = float(world.qpos[0, beak_qadr].item())
            bqd = abs(float(world.qvel[0, beak_dadr].item()))
            beak_min = min(beak_min, bq)
            beak_max = max(beak_max, bq)
            max_beak_qd = max(max_beak_qd, bqd)
            if t == 0:
                step1_gpu_q = world.qpos[0].detach().cpu().numpy()
                step1_gpu_qd = world.qvel[0].detach().cpu().numpy()
                step1_gpu_scan = scan_t[0].detach().cpu().numpy()
                step1_ncon = _env0_ncon(world)
                step1_fload = world.foot_load[0].detach().cpu().numpy()

        step50_gpu_q = world.qpos[0].detach().cpu().numpy()
        step50_gpu_qd = world.qvel[0].detach().cpu().numpy()
        step50_gpu_scan = world.raw_height_scan[0].detach().cpu().numpy()
        step50_ncon = _env0_ncon(world)
        step50_fload = world.foot_load[0].detach().cpu().numpy()
        world.close()
        del world
        gc.collect()
        torch.cuda.empty_cache()

        cpu_q1 = np.asarray(ref["step1_qpos"], dtype=np.float64)
        cpu_qd1 = np.asarray(ref["step1_qvel"], dtype=np.float64)
        cpu_s1 = np.asarray(ref["step1_scan"], dtype=np.float64)
        cpu_q50 = np.asarray(ref["step50_qpos"], dtype=np.float64)
        cpu_qd50 = np.asarray(ref["step50_qvel"], dtype=np.float64)
        cpu_s50 = np.asarray(ref["step50_scan"], dtype=np.float64)

        dq1 = float(np.max(np.abs(step1_gpu_q - cpu_q1)))
        dqd1 = float(np.max(np.abs(step1_gpu_qd - cpu_qd1)))
        ds1 = float(np.max(np.abs(step1_gpu_scan - cpu_s1)))
        dq50 = float(np.max(np.abs(step50_gpu_q - cpu_q50)))
        dqd50 = float(np.max(np.abs(step50_gpu_qd - cpu_qd50)))
        ds50 = float(np.max(np.abs(step50_gpu_scan - cpu_s50)))

        results[tile_id] = {
            "init_scan_max_abs_err": init_scan_err,
            "step1_max_abs_dqpos": dq1,
            "step1_max_abs_dqvel": dqd1,
            "step1_max_abs_dscan": ds1,
            "step1_gpu_ncon_env0": step1_ncon,
            "step1_cpu_ncon": int(ref["step1_ncon"]),
            "step1_gpu_foot_load": step1_fload.tolist(),
            "step1_cpu_foot_load": ref["step1_foot_load"],
            "step50_max_abs_dqpos": dq50,
            "step50_max_abs_dqvel": dqd50,
            "step50_max_abs_dscan": ds50,
            "step50_gpu_ncon_env0": step50_ncon,
            "step50_cpu_ncon": int(ref["step50_ncon"]),
            "step50_gpu_foot_load": step50_fload.tolist(),
            "step50_cpu_foot_load": ref["step50_foot_load"],
            "gpu_beak_q_range": [beak_min, beak_max],
            "gpu_max_abs_beak_qd": max_beak_qd,
            "overflow_any": overflow_any,
            "finite": bool(np.isfinite(step50_gpu_q).all() and np.isfinite(step50_gpu_qd).all()),
        }
    return results


def run_benchmark(num_envs: int, ticks: int, mass: str) -> dict:
    torch.cuda.reset_peak_memory_stats()
    dr_cfg = V3SensorActuatorDRConfig(enabled=True)
    world = V3GPUTerrainWorld(
        num_envs=num_envs,
        mass=mass,
        tile_id=None,
        categories=V3_TERRAIN_CATEGORIES,
        device="cuda:0",
        nconmax=48,
        njmax=160,
        implicit_kd=V3_IMPLICIT_KD,
        dr=dr_cfg,
        enable_physics_dr=True,
        use_cuda_graph=True,
    )
    stand_q = world.spawn_bank[world.env_tile_id.long()][:, :27]
    qadr = torch.tensor(world.driver.parameters.qadr.numpy(), device="cuda:0", dtype=torch.long)
    targets = stand_q.index_select(1, qadr).clone()

    # Warmup Warp compilation & CUDA Graph capture (4 ticks)
    for w in range(4):
        targets[:, V3_BEAK_AXIS] = -0.10 * (w % 2)
        world.step(targets, apply_sensor_dr=True, apply_dynamic_perturb=True)
    torch.cuda.synchronize()

    t0 = perf_counter()
    for t in range(ticks):
        targets[:, V3_BEAK_AXIS] = -0.12 if (t % 2 == 0) else 0.0
        valid, scan = world.step(targets, apply_sensor_dr=True, apply_dynamic_perturb=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - t0

    overflow_total = int((world.overflow != 0).sum().item())
    nan_envs = int((~torch.isfinite(world.qpos).all(dim=1)).sum().item())
    blind_frac = float((valid[:, 0] < 0.5).float().mean().item())
    blind_zero_ok = bool(torch.all(scan[valid[:, 0] < 0.5] == 0.0).item()) if blind_frac > 0.0 else True
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    n_tiles = len(world.layout.tiles)
    world.close()
    del world
    gc.collect()
    torch.cuda.empty_cache()

    policy_sps = float(num_envs * ticks / elapsed)
    return {
        "num_envs": int(num_envs),
        "ticks": int(ticks),
        "substeps_per_tick": 2,
        "categories": n_tiles,
        "height_scan_dim": V3_HEIGHT_SCAN_DIM,
        "elapsed_s": float(elapsed),
        "policy_sps": policy_sps,
        "physics_substeps_sps": policy_sps * 2.0,
        "realtime_factor": policy_sps * V3_POLICY_DT,
        "overflow_envs": overflow_total,
        "nan_envs": nan_envs,
        "blind_fraction": blind_frac,
        "blind_zero_ok": blind_zero_ok,
        "peak_torch_vram_mb": peak_mb,
    }


def main() -> None:
    payload = json.loads(sys.stdin.read())
    bench_envs = [int(x) for x in os.environ.get("V3_BENCH_ENVS", "2048,4096").split(",") if x.strip()]
    bench_ticks = int(os.environ.get("V3_BENCH_TICKS", "100"))

    parity = run_parity(payload)
    benchmarks = {str(n): run_benchmark(n, bench_ticks, payload["mass"]) for n in bench_envs}

    out = {
        "gpu_name": torch.cuda.get_device_name(0),
        "mujoco_version": mujoco.__version__,
        "mujoco_warp_version": getattr(mjw, "__version__", "unknown"),
        "warp_version": getattr(wp, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "parity": parity,
        "benchmarks": benchmarks,
    }
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
'''


def evaluate_audit(golden: dict[str, Any], gpu_out: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 1-step & 50-step parity and 2048/4096 env GPU throughput against Phase 0A gates."""
    parity_rows = gpu_out["parity"]
    max_step1_dq = 0.0
    max_step50_dq = 0.0
    max_scan_err = 0.0
    all_tiles_pass = True

    per_tile_summary: dict[str, Any] = {}
    for tile_id, row in parity_rows.items():
        dq1 = float(row["step1_max_abs_dqpos"])
        dq50 = float(row["step50_max_abs_dqpos"])
        ds1 = max(float(row["init_scan_max_abs_err"]), float(row["step1_max_abs_dscan"]))
        ds50 = float(row["step50_max_abs_dscan"])
        ds = max(ds1, ds50)
        max_step1_dq = max(max_step1_dq, dq1)
        max_step50_dq = max(max_step50_dq, dq50)
        max_scan_err = max(max_scan_err, ds)

        tile_pass = (
            dq1 <= PARITY_DQ_TOL
            and ds1 <= PARITY_SCAN_TOL
            and dq50 <= PARITY_STEP50_DQ_TOL
            and ds50 <= PARITY_STEP50_SCAN_TOL
            and int(row["step1_gpu_ncon_env0"]) >= 6
            and int(row["step50_gpu_ncon_env0"]) >= 4
            and int(row["step50_gpu_ncon_env0"]) == int(row["step50_cpu_ncon"])
            and not bool(row["overflow_any"])
            and bool(row["finite"])
        )
        all_tiles_pass = all_tiles_pass and tile_pass
        per_tile_summary[tile_id] = {**row, "tile_pass": tile_pass}

    benchmarks = gpu_out["benchmarks"]
    bench_pass = True
    for key, b in benchmarks.items():
        ok = (
            float(b["policy_sps"]) >= MIN_POLICY_SPS
            and int(b["overflow_envs"]) == 0
            and int(b["nan_envs"]) == 0
            and bool(b["blind_zero_ok"])
        )
        b["bench_pass"] = ok
        bench_pass = bench_pass and ok

    stability_pass = all(v["all_stable"] for v in golden["stability_100hz"].values())
    return {
        "parity_pass": bool(all_tiles_pass),
        "benchmark_pass": bool(bench_pass),
        "stability_pass": bool(stability_pass),
        "overall_pass": bool(all_tiles_pass and bench_pass and stability_pass),
        "parity_dq_tol": PARITY_DQ_TOL,
        "parity_scan_tol": PARITY_SCAN_TOL,
        "parity_step50_dq_tol": PARITY_STEP50_DQ_TOL,
        "parity_step50_scan_tol": PARITY_STEP50_SCAN_TOL,
        "min_policy_sps_gate": MIN_POLICY_SPS,
        "max_step1_dqpos": max_step1_dq,
        "max_step50_dqpos": max_step50_dq,
        "max_height_scan_err": max_scan_err,
        "tiles": per_tile_summary,
        "benchmarks": benchmarks,
    }


def run_phase0a_audit(
    *,
    worker: str = "v3-p0a",
    tiers: Sequence[str] = GPU_TIERS,
    assign_timeout_s: float = ASSIGN_TIMEOUT_S,
    bench_envs: Sequence[int] = (2048, 4096),
    bench_ticks: int = 100,
    out_path: Path | None = DEFAULT_AUDIT_JSON,
) -> dict[str, Any]:
    """Run local CPU 3.15.0 reference vs remote Colab GPU 100 Hz terrain audit."""
    golden = compute_cpu_terrain_parity_refs(mass="light", steps=PARITY_STEPS)
    session = ColabSession(worker=worker, tiers=tiers, assign_timeout_s=assign_timeout_s)
    bootstrap_info = None
    payload_info = None
    gpu_out = None
    evaluation = None
    error = None

    try:
        session.start()
        bootstrap_info = bootstrap_remote_venv(session)
        payload_info = sync_payload(session)

        bench_envs_csv = ",".join(str(int(n)) for n in bench_envs)
        remote_dir = "/tmp/v3_phase0a_in"
        with TemporaryDirectory(prefix="v3_phase0a_in_") as stage_dir:
            stage = Path(stage_dir)
            (stage / "probe.py").write_text(_REMOTE_AUDIT_SCRIPT, encoding="utf-8")
            (stage / "golden.json").write_text(json.dumps(golden), encoding="utf-8")
            session.rsync_to_remote(stage, remote_dir, excludes=())

        remote_cmd = (
            f"set -euo pipefail\n"
            f"env -u CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1 "
            f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 "
            f"V3_BENCH_ENVS={shlex.quote(bench_envs_csv)} V3_BENCH_TICKS={int(bench_ticks)} "
            f"PYTHONPATH={shlex.quote(payload_info['remote_pythonpath'])} "
            f"{shlex.quote(REMOTE_PYTHON)} {remote_dir}/probe.py < {remote_dir}/golden.json\n"
        )
        proc = session.run_ssh(f"bash -lc {shlex.quote(remote_cmd)}", timeout=420.0)
        lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")]
        if not lines:
            raise RuntimeError(f"Missing JSON from remote Phase 0A script:\n{proc.stdout}\n{proc.stderr}")
        gpu_out = json.loads(lines[-1])
        evaluation = evaluate_audit(golden, gpu_out)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        stop_info = session.stop()

    global_sessions = colab_sessions(None)
    report: dict[str, Any] = {
        "schema": "goose-v03r3-v3-phase0a-gpu-terrain-audit-v1",
        "worker": worker,
        "session": session.session,
        "tier_used": session.active_tier,
        "tier_attempts": [
            {"tier": a.tier, "ok": a.ok, "returncode": a.returncode, "elapsed_s": a.elapsed_s, "detail": a.detail}
            for a in session.attempts
        ],
        "bootstrap": bootstrap_info,
        "payload": payload_info,
        "gpu_env": {
            "gpu_name": gpu_out["gpu_name"],
            "mujoco_version": gpu_out["mujoco_version"],
            "mujoco_warp_version": gpu_out["mujoco_warp_version"],
            "warp_version": gpu_out["warp_version"],
            "torch_version": gpu_out["torch_version"],
        }
        if gpu_out
        else None,
        "stability_100hz": golden["stability_100hz"],
        "evaluation": evaluation,
        "stop": stop_info,
        "global_sessions_after_stop": global_sessions,
        "error": error,
    }
    if out_path is not None:
        write_json(Path(out_path), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default="v3-p0a")
    parser.add_argument("--tiers", nargs="+", default=list(GPU_TIERS))
    parser.add_argument("--assign-timeout-s", type=float, default=ASSIGN_TIMEOUT_S)
    parser.add_argument("--bench-envs", nargs="+", type=int, default=[2048, 4096])
    parser.add_argument("--bench-ticks", type=int, default=100)
    parser.add_argument("--out", default=str(DEFAULT_AUDIT_JSON))
    args = parser.parse_args()

    report = run_phase0a_audit(
        worker=args.worker,
        tiers=args.tiers,
        assign_timeout_s=args.assign_timeout_s,
        bench_envs=args.bench_envs,
        bench_ticks=args.bench_ticks,
        out_path=Path(args.out),
    )
    print(json.dumps(report, indent=2))
    if report["error"] is not None or not (report.get("evaluation") or {}).get("overall_pass", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
