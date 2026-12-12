"""Colab L4/T4 training driver for Stage 1 unified Walk with periodic checkpoint sync and stop guard."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..common.abi import shared_artifacts_root
from ..colab.launcher import (
    REMOTE_PYTHON,
    REMOTE_ROOT,
    ColabLedger,
    ColabProvisionError,
    ColabSession,
    TierAttempt,
    _run_colab_cli,
    _utc_now,
    bootstrap_remote_venv,
    colab_sessions,
    colab_usage,
    proxy_free_env,
    sync_payload,
)

REMOTE_RUN_DIR = "/content/walk_run"


def _install_sigterm_exit() -> None:
    def _raise_exit(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _raise_exit)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _rsync_from_remote(session: ColabSession, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    time.sleep(2.5)
    ssh_cmd = " ".join(shlex.quote(arg) for arg in session.ssh_base_args())
    cmd = [
        "rsync",
        "-az",
        "--partial",
        "-e",
        ssh_cmd,
        f"root@colab:{REMOTE_RUN_DIR}/",
        f"{local_dir}/",
    ]
    subprocess.run(cmd, env=proxy_free_env(), check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pj = local_dir / "policy.json"
    rp = local_dir / "resume.pt"
    if pj.is_file() and rp.is_file():
        try:
            meta = json.loads(pj.read_text(encoding="utf-8"))
            u = int(meta.get("checkpoint_update", 0))
            exp_sha = meta.get("checkpoint_sha256")
            snap = local_dir / f"ckpt_{u:05d}.pt"
            if u > 0 and not snap.exists() and exp_sha:
                got_sha = hashlib.sha256(rp.read_bytes()).hexdigest()
                if got_sha == exp_sha:
                    tmp = local_dir / f".ckpt_{u:05d}.pt.tmp"
                    shutil.copy2(rp, tmp)
                    tmp.replace(snap)
        except Exception:
            pass
    time.sleep(2.5)


def _read_latest_jsonl(jsonl_path: Path) -> dict | None:
    if not jsonl_path.is_file():
        return None
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Stage 1 V2 Walk training on Colab L4/T4.")
    p.add_argument("--backend", choices=("gpu_dr", "cpu_terrain"), default="gpu_dr")
    p.add_argument("--cpu-exact-contacts", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--assign-timeout", type=float, default=90.0)
    p.add_argument("--total-updates", type=int, default=1500)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--desired-kl", type=float, default=None)
    p.add_argument("--schedule", choices=("adaptive", "fixed"), default=None)
    p.add_argument("--clip-param", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--mirror-loss-coeff", type=float, default=None)
    p.add_argument("--export-interval", type=int, default=50)
    p.add_argument("--checkpoint-interval", type=int, default=25)
    p.add_argument("--poll-seconds", type=float, default=45.0)
    p.add_argument("--local-dir", type=Path, default=None)
    p.add_argument("--worker", type=str, default="walk")
    p.add_argument("--tiers", nargs="+", default=["L4", "T4", "A100"])
    p.add_argument("--resume-local", action="store_true", help="Upload local resume.pt first and continue training.")
    p.add_argument("--init-local", action="store_true", help="Upload local init_src.pt and fine-tune via --init-checkpoint.")
    p.add_argument("--attach", action="store_true", help="Attach to existing active goose-walk session and sync until done.")
    p.add_argument("--min-poll-updates", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _make_walk_colab_session(worker: str, tiers: tuple[str, ...], assign_timeout_s: float) -> ColabSession:
    """Create a ColabSession supporting GPU tiers or V5E1/V6E1 TPU host Linux VMs."""
    tpu_tiers = tuple(t for t in tiers if t in ("V5E1", "V6E1"))
    gpu_tiers = tuple(t for t in tiers if t not in ("V5E1", "V6E1"))
    if gpu_tiers and not tpu_tiers:
        return ColabSession(worker=worker, tiers=gpu_tiers, assign_timeout_s=assign_timeout_s)

    class _MixedColabSession(ColabSession):
        def start(self) -> "ColabSession":
            if gpu_tiers:
                try:
                    return super().start()
                except ColabProvisionError:
                    pass
            self.budget_before = self.ledger.check_budget(self.verified_skills)
            self.usage_before = colab_usage(self.config_path)
            self.attempts.clear()
            self._failed_tiers.clear()
            try:
                self._before_endpoints = {
                    item["endpoint"] for item in colab_sessions(self.config_path).get("parsed", [])
                }
            except Exception:
                self._before_endpoints = set()
            for tpu in tpu_tiers:
                t0 = time.perf_counter()
                proc = _run_colab_cli(
                    ["new", "-s", self.session, "--tpu", tpu],
                    config_path=self.config_path,
                    timeout=self.assign_timeout_s,
                )
                elapsed = time.perf_counter() - t0
                msg = (proc.stdout + "\n" + proc.stderr).strip()
                if proc.returncode == 0:
                    self.active_tier = tpu
                    self.attempts.append(TierAttempt(tpu, True, 0, elapsed, msg))
                    self._started = True
                    self.ledger.append({
                        "event": "session_start",
                        "timestamp": _utc_now(),
                        "worker": self.worker,
                        "session": self.session,
                        "tier": tpu,
                        "config_path": str(self.config_path),
                        "balance_before_cu": self.usage_before.get("balance_cu"),
                        "budget_cap_cu": self.budget_before["cap_cu"],
                        "cumulative_before_cu": self.budget_before["cumulative_cu_spent"],
                    })
                    return self
                self.attempts.append(TierAttempt(tpu, False, proc.returncode, elapsed, msg))
                self._cleanup_orphaned_endpoints(self._before_endpoints)
            raise ColabProvisionError(f"Failed to provision Colab tiers {tiers}")

    return _MixedColabSession(worker=worker, tiers=gpu_tiers or ("L4",), assign_timeout_s=assign_timeout_s)


def _attach_existing_session(worker: str, tiers: tuple[str, ...], assign_timeout_s: float = 90.0) -> ColabSession:
    """Re-attach to an active ColabSession tracked in /tmp/colab_<worker>.json without starting a duplicate."""
    session = ColabSession(worker=worker, tiers=tiers, assign_timeout_s=assign_timeout_s)
    info = colab_sessions(session.config_path)
    matched = [s for s in info.get("parsed", []) if s.get("label") == session.session]
    if not matched:
        raise RuntimeError(f"No active session {session.session!r} found to attach: {info.get('sessions')}")
    session._started = True
    detail = matched[0].get("detail", "")
    for tier in ("H100", "G4", "A100", "L4", "T4"):
        if tier in detail:
            session.active_tier = tier
            break
    events = [e for e in ColabLedger().read_events() if e.get("session") == session.session and e.get("event") == "session_start"]
    if events:
        b = events[-1].get("balance_before_cu")
        if b is not None:
            session.usage_before = {"balance_cu": float(b)}
    return session


def _poll_and_sync(session: ColabSession, local_dir: Path, total_updates: int, poll_seconds: float) -> None:
    last_update = -1
    while True:
        res = session.run_ssh(
            f"PID=$(cat {REMOTE_RUN_DIR}/train.pid 2>/dev/null || true); "
            f"if [ -n \"$PID\" ] && kill -0 \"$PID\" 2>/dev/null; then echo RUNNING:$PID; else echo EXITED:$PID; fi",
            check=False,
        )
        state_line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "UNKNOWN"
        _rsync_from_remote(session, local_dir)

        row = _read_latest_jsonl(local_dir / "training.jsonl")
        if row and int(row.get("update", -1)) != last_update:
            last_update = int(row["update"])
            tm = row.get("task_metrics", {})
            print(
                f"[walk-colab] u={last_update}/{total_updates} "
                f"rew={row.get('mean_reward', 0):+.2f} "
                f"prog={tm.get('walk_progress_mean', 0):.3f} "
                f"h_mm={tm.get('stand_height_abs_mm_mean', 0):.2f} "
                f"tau_ar={tm.get('ankle_roll_torque_max_mean', 0):.2f} "
                f"therm={tm.get('leg_thermal_max_mean', 0):.3f} "
                f"flight={tm.get('flight_frac_mean', 0):.4f} "
                f"fall={tm.get('fall_rate_mean', 0):.4f} "
                f"ep={tm.get('episode_len_mean', 0):.0f} "
                f"sps={row.get('policy_sps', 0):.0f}",
                flush=True,
            )

        if state_line.startswith("EXITED"):
            _rsync_from_remote(session, local_dir)
            print(f"[walk-colab] remote process finished ({state_line})", flush=True)
            break
        time.sleep(max(10.0, float(poll_seconds)))


def main(argv: list[str] | None = None) -> int:
    _install_sigterm_exit()
    args = parse_args(argv)
    repo_root = _repo_root()
    local_dir = Path(args.local_dir or (shared_artifacts_root() / "walk" / "stage1_colab"))
    local_dir.mkdir(parents=True, exist_ok=True)

    if args.attach:
        session = _attach_existing_session(args.worker, tuple(args.tiers), args.assign_timeout)
        try:
            _poll_and_sync(session, local_dir, args.total_updates, args.poll_seconds)
        finally:
            stop_info = session.stop()
            print(f"[walk-colab] stopped session: {stop_info.get('cu_spent', 0):.2f} CU spent", flush=True)
    else:
        with _make_walk_colab_session(args.worker, tuple(args.tiers), args.assign_timeout) as session:
            boot = bootstrap_remote_venv(session)
            print(f"[walk-colab] boot={boot}", flush=True)
            sync = sync_payload(session, repo_root=repo_root)
            print(f"[walk-colab] payload synced ({sync.get('remote_root', REMOTE_ROOT)})", flush=True)

            session.run_ssh(f"mkdir -p {shlex.quote(REMOTE_RUN_DIR)}")
            if args.init_local and (local_dir / "init_src.pt").is_file():
                session.rsync_to_remote(local_dir, REMOTE_RUN_DIR, excludes=("*.log", "*.pid"))
                resume_args = ["--init-checkpoint", f"{REMOTE_RUN_DIR}/init_src.pt"]
            elif args.resume_local and (local_dir / "resume.pt").is_file():
                session.rsync_to_remote(local_dir, REMOTE_RUN_DIR, excludes=("*.log", "*.pid"))
                resume_args = ["--resume", f"{REMOTE_RUN_DIR}/resume.pt"]
            else:
                resume_args = []

            extra_args: list[str] = []
            if args.backend == "cpu_terrain":
                extra_args += ["--workers", str(args.workers), "--device", "cpu"]
                if args.cpu_exact_contacts:
                    extra_args.append("--cpu-exact-contacts")
            if args.desired_kl is not None:
                extra_args += ["--desired-kl", str(args.desired_kl)]
            if args.schedule is not None:
                extra_args += ["--schedule", str(args.schedule)]
            if args.clip_param is not None:
                extra_args += ["--clip-param", str(args.clip_param)]
            if args.epochs is not None:
                extra_args += ["--epochs", str(args.epochs)]
            if args.mirror_loss_coeff is not None:
                extra_args += ["--mirror-loss-coeff", str(args.mirror_loss_coeff)]

            remote_py_path = f"{REMOTE_ROOT}:{REMOTE_ROOT}/overlays/goose_source007_plane315_001"
            train_args = [
                REMOTE_PYTHON,
                "-u",
                "-m",
                "experiments.goose_v03_ppo.v2.walk.train",
                "--backend",
                args.backend,
                "--num-envs",
                str(args.num_envs),
                "--total-updates",
                str(args.total_updates),
                "--horizon",
                str(args.horizon),
                "--seed",
                str(args.seed),
                "--lr",
                str(args.lr),
                "--checkpoint-interval",
                str(args.checkpoint_interval),
                "--export-interval",
                str(args.export_interval),
                "--output-dir",
                REMOTE_RUN_DIR,
                *extra_args,
                *resume_args,
            ]
            launcher_py = (
                "import os, subprocess; "
                "env = os.environ.copy(); env['PYTHONDONTWRITEBYTECODE']='1'; "
                "env['OPENBLAS_NUM_THREADS']='1'; env['OMP_NUM_THREADS']='1'; "
                "env['MKL_NUM_THREADS']='1'; env['MALLOC_ARENA_MAX']='2'; "
                f"env['PYTHONPATH']={remote_py_path!r}; "
                f"log = open({REMOTE_RUN_DIR + '/train.log'!r}, 'wb'); "
                f"p = subprocess.Popen({train_args!r}, cwd={REMOTE_ROOT!r}, env=env, "
                "stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, "
                "start_new_session=True, close_fds=True); "
                f"open({REMOTE_RUN_DIR + '/train.pid'!r}, 'w').write(str(p.pid) + '\\n'); "
                "print(p.pid)"
            )
            launch_res = session.run_ssh(f"python3 -c {shlex.quote(launcher_py)}")
            print(f"[walk-colab] training launched pid={launch_res.stdout.strip()} (updates={args.total_updates}, envs={args.num_envs})", flush=True)
            _poll_and_sync(session, local_dir, args.total_updates, args.poll_seconds)

    log_tail = (local_dir / "train.log")
    if log_tail.is_file():
        tail_lines = log_tail.read_text(encoding="utf-8", errors="ignore").splitlines()[-10:]
        for ln in tail_lines:
            print(f"[remote-log] {ln}", flush=True)
    return 0 if (local_dir / "actor.onnx").is_file() else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
