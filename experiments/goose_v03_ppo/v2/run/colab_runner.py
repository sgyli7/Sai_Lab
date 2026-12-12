"""Managed Colab GPU training runner for V2 Run (A100 -> L4 -> T4, zero orphan leak)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
from time import perf_counter
from typing import Sequence

from ..colab.launcher import (
    ColabSession,
    REMOTE_PYTHON,
    REMOTE_ROOT,
    bootstrap_remote_venv,
    colab_sessions,
    proxy_free_env,
    sync_payload,
)
from ..common.abi import shared_artifacts_root


def _rsync_from_remote(
    session: ColabSession,
    remote_src: str,
    local_dst: Path,
    *,
    timeout: float = 300.0,
    retries: int = 4,
) -> None:
    local_dst.mkdir(parents=True, exist_ok=True)
    src = remote_src.rstrip("/") + "/"
    dst = str(local_dst).rstrip("/") + "/"
    last_proc = None
    for attempt in range(retries):
        session._respect_ssh_cooldown()
        ssh_transport = " ".join(shlex.quote(arg) for arg in session.ssh_base_args(force=(attempt > 0)))
        cmd = ["rsync", "-az", "-e", ssh_transport, f"root@colab:{src}", dst]
        proc = subprocess.run(cmd, env=proxy_free_env(), capture_output=True, text=True, timeout=timeout, check=False)
        session._last_ssh_end = perf_counter()
        last_proc = proc
        if proc.returncode == 0:
            return
        if attempt + 1 < retries and (proc.returncode == 255 or "429" in (proc.stderr or "")):
            import time

            time.sleep(4.0 * (attempt + 1))
        else:
            break
    assert last_proc is not None
    raise RuntimeError(
        f"rsync from remote failed ({last_proc.returncode}):\nSTDOUT:\n{last_proc.stdout}\nSTDERR:\n{last_proc.stderr}"
    )


def run_colab_training(
    *,
    output_dir: Path,
    repo_root: Path,
    train_args: Sequence[str],
    tiers: Sequence[str] = ("H100", "G4", "A100", "L4", "T4"),
    worker_tag: str = "run",
    assign_timeout_s: float = 25.0,
    remote_timeout_s: float = 5400.0,
    init_checkpoint: Path | None = None,
) -> dict:
    """Provision Colab GPU, sync code once, run V2 Run training, pull artifacts, and stop VM."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    remote_out = "/content/run_out"
    remote_init = "/content/init_resume.pt"

    session = ColabSession(worker=worker_tag, tiers=tiers, assign_timeout_s=assign_timeout_s)
    t0 = perf_counter()
    error = None
    train_rc = None
    bootstrap_info = None
    payload_info = None
    stop_info = None

    try:
        session.start()
        bootstrap_info = bootstrap_remote_venv(session)
        payload_info = sync_payload(session, repo_root=repo_root)

        extra_init = []
        if init_checkpoint is not None:
            init_cp = Path(init_checkpoint)
            if not init_cp.is_file():
                raise FileNotFoundError(f"Initial checkpoint not found: {init_cp}")
            # Upload single checkpoint file into /content/init_resume.pt with 429 retry
            last_scp = None
            for attempt in range(4):
                session._respect_ssh_cooldown()
                ssh_transport = " ".join(shlex.quote(arg) for arg in session.ssh_base_args(force=(attempt > 0)))
                scp_cmd = ["rsync", "-az", "-e", ssh_transport, str(init_cp), f"root@colab:{remote_init}"]
                scp_proc = subprocess.run(scp_cmd, env=proxy_free_env(), capture_output=True, text=True, timeout=180.0, check=False)
                session._last_ssh_end = perf_counter()
                last_scp = scp_proc
                if scp_proc.returncode == 0:
                    break
                if attempt + 1 < 4 and (scp_proc.returncode == 255 or "429" in (scp_proc.stderr or "")):
                    import time

                    time.sleep(4.0 * (attempt + 1))
                else:
                    break
            assert last_scp is not None
            if last_scp.returncode != 0:
                raise RuntimeError(f"scp init checkpoint failed ({last_scp.returncode}): {last_scp.stderr}")
            extra_init = ["--init-checkpoint", remote_init]

        quoted_args = " ".join(shlex.quote(a) for a in [*train_args, *extra_init, "--output", remote_out, "--no-lock"])
        remote_script = (
            f"set -euo pipefail\n"
            f"rm -rf {shlex.quote(remote_out)} && mkdir -p {shlex.quote(remote_out)}\n"
            f"cd {shlex.quote(REMOTE_ROOT)}\n"
            f"env -u CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1 "
            f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 "
            f"PYTHONPATH={shlex.quote(payload_info['remote_pythonpath'])} "
            f"{shlex.quote(REMOTE_PYTHON)} -m experiments.goose_v03_ppo.v2.run.train flat {quoted_args} "
            f"2>&1 | tee {shlex.quote(remote_out)}/train_stdout.log\n"
        )
        proc = session.run_ssh(f"bash -lc {shlex.quote(remote_script)}", timeout=remote_timeout_s, check=False)
        train_rc = proc.returncode
        # Always pull back whatever logs/checkpoints/ONNX were produced (even on watchdog abort rc=2)
        _rsync_from_remote(session, remote_out, output_dir)
        if train_rc not in (0, 2):
            error = f"Remote training exited {train_rc}:\n{proc.stdout[-2000:]}\n{proc.stderr[-1000:]}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        stop_info = session.stop()

    global_sessions = colab_sessions(None)
    receipt = {
        "tier_used": session.active_tier,
        "train_returncode": train_rc,
        "elapsed_s": perf_counter() - t0,
        "bootstrap": bootstrap_info,
        "output_dir": str(output_dir),
        "stop_info": stop_info,
        "global_active_sessions": global_sessions["count"],
        "error": error,
    }
    (output_dir / "colab_run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--tiers", nargs="+", default=["H100", "G4", "A100", "L4", "T4"])
    parser.add_argument("--worker-tag", default="run")
    parser.add_argument("--assign-timeout", type=float, default=25.0)
    parser.add_argument("--remote-timeout", type=float, default=5400.0)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("train_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    repo = args.repo_root or Path(__file__).resolve().parents[4]
    extra = list(args.train_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    res = run_colab_training(
        output_dir=args.output,
        repo_root=repo,
        train_args=extra,
        tiers=args.tiers,
        worker_tag=args.worker_tag,
        assign_timeout_s=args.assign_timeout,
        remote_timeout_s=args.remote_timeout,
        init_checkpoint=args.init_checkpoint,
    )
    print(json.dumps(res, indent=2), flush=True)
    if res["error"] is not None or res["train_returncode"] not in (0, 2):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
