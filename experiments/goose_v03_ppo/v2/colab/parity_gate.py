"""CPU 3.15.0 golden reference vs local/remote Colab GPU FastWorld + BatchDrive parity gate."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shlex
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch

from ...batchdrive import BatchDrive
from ...fast_world import FastWorld, PLANE315_SHA
from ...plant import NativeWorld, SUBSTEPS, write_json
from ..common.abi import shared_artifacts_root
from .launcher import (
    ASSIGN_TIMEOUT_S,
    ColabSession,
    GPU_TIERS,
    REMOTE_PYTHON,
    REMOTE_ROOT,
    bootstrap_remote_venv,
    colab_sessions,
    sync_payload,
)

CORNERS: tuple[tuple[str, bool], ...] = (
    ("light", False),
    ("light", True),
    ("heavy", False),
    ("heavy", True),
)
DEFAULT_PARITY_JSON = shared_artifacts_root() / "infra/colab_parity.json"
QPOS_TOL = 1e-5
TORQUE_TOL = 0.0


def build_golden_actions() -> np.ndarray:
    """Four deterministic float32 50 Hz target vectors (smooth leg flexion ramp, quiet beak)."""
    spec = NativeWorld("light", False).spec
    actions = np.repeat(spec.neutral.astype(np.float32)[None, :], 4, axis=0)
    for k in range(4):
        s = np.float32(0.001 * (k + 1))
        actions[k, 8] = -s
        actions[k, 9] = np.float32(2.0) * s
        actions[k, 10] = -s
        actions[k, 14] = s
        actions[k, 15] = np.float32(-2.0) * s
        actions[k, 16] = s
    return actions


def compute_cpu_golden_ref(actions: np.ndarray | None = None) -> dict[str, Any]:
    """Run local CPU MuJoCo 3.15.0 4-step (1 policy tick = 4 substeps) + 4-tick golden ref across 4 corners."""
    actions = build_golden_actions() if actions is None else np.asarray(actions, dtype=np.float32)
    if actions.shape != (4, 18):
        raise ValueError(f"Expected (4, 18) float32 actions, got {actions.shape}")

    initial_qpos = []
    initial_qvel = []
    sub0_torque = []
    tick0_qpos = []
    tick3_qpos = []
    integrators = {}

    for mass, hot in CORNERS:
        w = NativeWorld(mass, hot)
        integrators[f"{mass}_{'hot' if hot else 'cold'}"] = int(w.model.opt.integrator)
        initial_qpos.append(w.data.qpos.copy())
        initial_qvel.append(w.data.qvel.copy())
        torques = []
        for tick in range(4):
            w.step(actions[tick].astype(np.float64), observer=lambda _w, _p, r: torques.append(r["actual_joint_torque"].copy()))
            if tick == 0:
                tick0_qpos.append(w.data.qpos.copy())
            if tick == 3:
                tick3_qpos.append(w.data.qpos.copy())
        sub0_torque.append(torques[0])

    return {
        "corners": [{"mass": m, "hot": h} for m, h in CORNERS],
        "actions_f32": actions.tolist(),
        "initial_qpos": np.stack(initial_qpos).tolist(),
        "initial_qvel": np.stack(initial_qvel).tolist(),
        "cpu_sub0_torque": np.stack(sub0_torque).tolist(),
        "cpu_4substep_qpos": np.stack(tick0_qpos).tolist(),
        "cpu_16substep_qpos": np.stack(tick3_qpos).tolist(),
        "integrators": integrators,
    }


def _local_gpu_probe(golden: dict[str, Any], bench_envs: int = 2048, bench_ticks: int = 50) -> dict[str, Any]:
    """Execute the exact same FastWorld + BatchDrive parity + benchmark locally on CUDA."""
    import warp as wp

    actions = np.asarray(golden["actions_f32"], dtype=np.float32)
    q0 = np.asarray(golden["initial_qpos"], dtype=np.float32)
    v0 = np.asarray(golden["initial_qvel"], dtype=np.float32)

    torques = []
    for idx, (mass, hot) in enumerate(CORNERS):
        w = NativeWorld(mass, hot)
        drv = BatchDrive(w.model, mass, 1, "cuda:0")
        drv.reset(hot=hot)
        qp = wp.array(q0[idx : idx + 1], dtype=wp.float32, device="cuda:0")
        qv = wp.array(v0[idx : idx + 1], dtype=wp.float32, device="cuda:0")
        tg = wp.array(actions[0:1], dtype=wp.float32, device="cuda:0")
        ct = wp.zeros((1, 18), dtype=wp.float32, device="cuda:0")
        drv.apply(qp, qv, tg, ct)
        torch.cuda.synchronize()
        torques.append(ct.numpy()[0])

    fw = FastWorld(4, device="cuda:0", grouped=False, nconmax=64, njmax=320)
    tick0_q = None
    tick3_q = None
    for tick in range(4):
        fw.advance(torch.as_tensor(actions[tick], device="cuda:0", dtype=torch.float32).repeat(4, 1))
        if tick == 0:
            tick0_q = fw.qpos.cpu().numpy().copy()
        if tick == 3:
            tick3_q = fw.qpos.cpu().numpy().copy()
    fw.close()

    # Benchmark
    fw_b = FastWorld(bench_envs, device="cuda:0", grouped=False, nconmax=64, njmax=320)
    targ = torch.as_tensor(actions[0], device="cuda:0", dtype=torch.float32).repeat(bench_envs, 1)
    for _ in range(3):
        fw_b.advance(targ)
    torch.cuda.synchronize()
    t0 = perf_counter()
    for _ in range(bench_ticks):
        fw_b.advance(targ)
    torch.cuda.synchronize()
    dt = perf_counter() - t0
    fw_b.close()

    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "plane315_sha256": PLANE315_SHA,
        "gpu_sub0_torque": np.stack(torques).tolist(),
        "gpu_4substep_qpos": tick0_q.tolist(),
        "gpu_16substep_qpos": tick3_q.tolist(),
        "bench_envs": bench_envs,
        "bench_ticks": bench_ticks,
        "bench_elapsed_s": dt,
        "policy_sps": float((bench_envs * bench_ticks) / dt),
    }


_REMOTE_PARITY_SCRIPT = r'''
import json, sys, os, subprocess
from time import perf_counter
import numpy as np
import torch
import warp as wp
import mujoco
from experiments.goose_v03_ppo.batchdrive import BatchDrive
from experiments.goose_v03_ppo.fast_world import FastWorld, PLANE315_SHA
from experiments.goose_v03_ppo.plant import NativeWorld

golden = json.loads(sys.stdin.read())
actions = np.asarray(golden["actions_f32"], dtype=np.float32)
q0 = np.asarray(golden["initial_qpos"], dtype=np.float32)
v0 = np.asarray(golden["initial_qvel"], dtype=np.float32)
corners = [(c["mass"], bool(c["hot"])) for c in golden["corners"]]

# Construct FastWorld BEFORE importing mujoco_warp so gpu.py configures wp.config.deterministic cleanly.
fw = FastWorld(4, device="cuda:0", grouped=False, nconmax=64, njmax=320)
import mujoco_warp as mjw

tick0_q = None
tick3_q = None
for tick in range(4):
    fw.advance(torch.as_tensor(actions[tick], device="cuda:0", dtype=torch.float32).repeat(4, 1))
    if tick == 0:
        tick0_q = fw.qpos.cpu().numpy().copy()
    if tick == 3:
        tick3_q = fw.qpos.cpu().numpy().copy()
fw.close()

torques = []
for idx, (mass, hot) in enumerate(corners):
    w = NativeWorld(mass, hot)
    drv = BatchDrive(w.model, mass, 1, "cuda:0")
    drv.reset(hot=hot)
    qp = wp.array(q0[idx : idx + 1], dtype=wp.float32, device="cuda:0")
    qv = wp.array(v0[idx : idx + 1], dtype=wp.float32, device="cuda:0")
    tg = wp.array(actions[0:1], dtype=wp.float32, device="cuda:0")
    ct = wp.zeros((1, 18), dtype=wp.float32, device="cuda:0")
    drv.apply(qp, qv, tg, ct)
    torch.cuda.synchronize()
    torques.append(ct.numpy()[0])

# Benchmark (try 2048 envs, fallback to 1024/512 if memory constrained)
bench_envs = int(os.environ.get("PARITY_BENCH_ENVS", "2048"))
bench_ticks = int(os.environ.get("PARITY_BENCH_TICKS", "50"))
fw_b = None
for candidate in (bench_envs, 1024, 512):
    try:
        fw_b = FastWorld(candidate, device="cuda:0", grouped=False, nconmax=64, njmax=320)
        bench_envs = candidate
        break
    except Exception:
        torch.cuda.empty_cache()
if fw_b is None:
    raise RuntimeError("Could not allocate FastWorld for benchmark")
targ = torch.as_tensor(actions[0], device="cuda:0", dtype=torch.float32).repeat(bench_envs, 1)
for _ in range(3):
    fw_b.advance(targ)
torch.cuda.synchronize()
t0 = perf_counter()
for _ in range(bench_ticks):
    fw_b.advance(targ)
torch.cuda.synchronize()
dt = perf_counter() - t0
fw_b.close()

print(json.dumps({
    "gpu_name": torch.cuda.get_device_name(0),
    "mujoco": mujoco.__version__,
    "mujoco_warp": mjw.__version__,
    "warp": wp.__version__,
    "plane315_sha256": PLANE315_SHA,
    "gpu_sub0_torque": np.stack(torques).tolist(),
    "gpu_4substep_qpos": tick0_q.tolist(),
    "gpu_16substep_qpos": tick3_q.tolist(),
    "bench_envs": bench_envs,
    "bench_ticks": bench_ticks,
    "bench_elapsed_s": dt,
    "policy_sps": float((bench_envs * bench_ticks) / dt),
}))
'''


def _compare_golden(golden: dict[str, Any], gpu_out: dict[str, Any]) -> dict[str, Any]:
    cpu_tau = np.asarray(golden["cpu_sub0_torque"], dtype=np.float32)
    gpu_tau = np.asarray(gpu_out["gpu_sub0_torque"], dtype=np.float32)
    max_dtau = float(np.max(np.abs(gpu_tau - cpu_tau)))
    per_corner_dtau = np.max(np.abs(gpu_tau - cpu_tau), axis=1).tolist()

    cpu_q4 = np.asarray(golden["cpu_4substep_qpos"], dtype=np.float64)
    gpu_q4 = np.asarray(gpu_out["gpu_4substep_qpos"], dtype=np.float64)
    max_dq4 = float(np.max(np.abs(gpu_q4 - cpu_q4)))
    per_corner_dq4 = np.max(np.abs(gpu_q4 - cpu_q4), axis=1).tolist()

    cpu_q16 = np.asarray(golden["cpu_16substep_qpos"], dtype=np.float64)
    gpu_q16 = np.asarray(gpu_out["gpu_16substep_qpos"], dtype=np.float64)
    max_dq16 = float(np.max(np.abs(gpu_q16 - cpu_q16)))

    qpos_pass = max_dq4 < QPOS_TOL
    torque_pass = max_dtau == TORQUE_TOL
    return {
        "max_abs_dqpos_4step": max_dq4,
        "per_corner_dqpos_4step": per_corner_dq4,
        "max_abs_dqpos_16step": max_dq16,
        "max_abs_dtorque": max_dtau,
        "per_corner_dtorque": per_corner_dtau,
        "qpos_tol": QPOS_TOL,
        "torque_tol": TORQUE_TOL,
        "qpos_pass": bool(qpos_pass),
        "torque_pass": bool(torque_pass),
        "parity_pass": bool(qpos_pass and torque_pass),
    }


def verify_local(out_path: Path | None = None) -> dict[str, Any]:
    golden = compute_cpu_golden_ref()
    gpu_out = _local_gpu_probe(golden)
    comparison = _compare_golden(golden, gpu_out)
    report = {
        "schema": "goose-v03r3-parity-gate-v1",
        "mode": "local",
        "gpu_name": gpu_out["gpu_name"],
        "plane315_sha256": gpu_out["plane315_sha256"],
        "benchmark": {
            "envs": gpu_out["bench_envs"],
            "ticks": gpu_out["bench_ticks"],
            "elapsed_s": gpu_out["bench_elapsed_s"],
            "policy_sps": gpu_out["policy_sps"],
        },
        **comparison,
    }
    if out_path is not None:
        write_json(Path(out_path), report)
    return report


def verify_remote(
    *,
    worker: str = "parity",
    tiers: Sequence[str] = GPU_TIERS,
    assign_timeout_s: float = ASSIGN_TIMEOUT_S,
    bench_envs: int = 2048,
    bench_ticks: int = 50,
    out_path: Path | None = DEFAULT_PARITY_JSON,
) -> dict[str, Any]:
    """Run local CPU 3.15.0 golden ref vs remote Colab GPU FastWorld + BatchDrive parity and benchmark."""
    golden = compute_cpu_golden_ref()
    session = ColabSession(worker=worker, tiers=tiers, assign_timeout_s=assign_timeout_s)
    bootstrap_info = None
    payload_info = None
    gpu_out = None
    comparison = None
    error = None
    stop_info = None

    try:
        session.start()
        bootstrap_info = bootstrap_remote_venv(session)
        payload_info = sync_payload(session)
        b64_script = base64.b64encode(_REMOTE_PARITY_SCRIPT.encode("utf-8")).decode("ascii")
        b64_golden = base64.b64encode(json.dumps(golden).encode("utf-8")).decode("ascii")
        remote_script = (
            f"set -euo pipefail\n"
            f"echo {b64_script} | base64 -d > /tmp/goose_parity_probe.py\n"
            f"echo {b64_golden} | base64 -d | "
            f"env -u CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1 "
            f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 "
            f"PARITY_BENCH_ENVS={int(bench_envs)} PARITY_BENCH_TICKS={int(bench_ticks)} "
            f"PYTHONPATH={shlex.quote(payload_info['remote_pythonpath'])} "
            f"{shlex.quote(REMOTE_PYTHON)} /tmp/goose_parity_probe.py\n"
        )
        proc = session.run_ssh(f"bash -lc {shlex.quote(remote_script)}", timeout=300.0)
        lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")]
        if not lines:
            raise RuntimeError(f"Missing JSON output from remote parity script:\n{proc.stdout}\n{proc.stderr}")
        gpu_out = json.loads(lines[-1])
        comparison = _compare_golden(golden, gpu_out)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        stop_info = session.stop()

    global_sessions = colab_sessions(None)
    report: dict[str, Any] = {
        "schema": "goose-v03r3-colab-parity-v1",
        "mode": "remote",
        "worker": worker,
        "session": session.session,
        "tier_used": session.active_tier,
        "tier_attempts": [
            {"tier": a.tier, "ok": a.ok, "returncode": a.returncode, "elapsed_s": a.elapsed_s, "detail": a.detail}
            for a in session.attempts
        ],
        "bootstrap": bootstrap_info,
        "payload": payload_info,
        "gpu_name": gpu_out.get("gpu_name") if gpu_out else None,
        "benchmark": (
            {
                "envs": gpu_out["bench_envs"],
                "ticks": gpu_out["bench_ticks"],
                "elapsed_s": gpu_out["bench_elapsed_s"],
                "policy_sps": gpu_out["policy_sps"],
            }
            if gpu_out
            else None
        ),
        **(comparison or {}),
        "stop_info": stop_info,
        "global_active_sessions": global_sessions["count"],
        "error": error,
        "pass": bool(error is None and comparison and comparison["parity_pass"] and global_sessions["count"] == 0),
    }
    if out_path is not None:
        write_json(Path(out_path), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-remote", action="store_true")
    mode.add_argument("--verify-local", action="store_true")
    parser.add_argument("--worker", default="parity")
    parser.add_argument("--tiers", nargs="+", default=list(GPU_TIERS))
    parser.add_argument("--assign-timeout", type=float, default=ASSIGN_TIMEOUT_S)
    parser.add_argument("--bench-envs", type=int, default=2048)
    parser.add_argument("--bench-ticks", type=int, default=50)
    parser.add_argument("--out", type=Path, default=DEFAULT_PARITY_JSON)
    args = parser.parse_args()

    if args.verify_local:
        rep = verify_local(args.out)
    else:
        rep = verify_remote(
            worker=args.worker,
            tiers=args.tiers,
            assign_timeout_s=args.assign_timeout,
            bench_envs=args.bench_envs,
            bench_ticks=args.bench_ticks,
            out_path=args.out,
        )
    print(json.dumps(rep, indent=2), flush=True)
    if not rep.get("pass", True):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
