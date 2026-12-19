#!/usr/bin/env python3
"""Launch standup positive-dominant V2 PPO polish on Colab with detached nohup execution."""

from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from experiments.goose_v03_ppo.v2.colab.launcher import (
    ColabSession,
    MAX_ACTIVE_ASSIGNMENTS,
    REMOTE_PYTHON,
    bootstrap_remote_venv,
    colab_sessions,
    colab_usage,
    sync_payload,
)
from experiments.goose_v03_ppo.v2.common.abi import shared_artifacts_root


def _wait_for_colab_slot(*, max_wait_s: float = 900.0, poll_s: float = 30.0) -> dict:
    """Wait politely when all 3 Colab account slots are busy."""
    deadline = time.time() + float(max_wait_s)
    while True:
        pre = colab_sessions(None)
        if int(pre.get("count", 0)) < MAX_ACTIVE_ASSIGNMENTS:
            return pre
        if time.time() >= deadline:
            raise RuntimeError(f"{MAX_ACTIVE_ASSIGNMENTS}/{MAX_ACTIVE_ASSIGNMENTS} Colab slots stayed busy for {max_wait_s:.0f}s: {pre}")
        print(f"[WAIT-SLOT] {pre.get('count')}/{MAX_ACTIVE_ASSIGNMENTS} Colab slots active; retrying in {poll_s:.0f}s...", flush=True)
        time.sleep(float(poll_s))


def _run_ssh_retry(sess: ColabSession, cmd: str, *, timeout: float = 120.0, max_attempts: int = 4) -> subprocess.CompletedProcess[str]:
    """Run SSH with retries across transient TimeoutExpired or proxy transport failures."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return sess.run_ssh(cmd, timeout=timeout)
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
            wait_s = 5.0 * (attempt + 1)
            print(f"[SSH-RETRY {attempt + 1}/{max_attempts}] {type(exc).__name__}: {exc} (waiting {wait_s:.0f}s)", flush=True)
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def build_parser() -> argparse.ArgumentParser:
    default_art = shared_artifacts_root() / "standup"
    ap = argparse.ArgumentParser(description="Run V2 Standup PPO polish (v15+v16 -> v17) on Colab GPU.")
    ap.add_argument("--worker", default="standup")
    ap.add_argument("--tiers", nargs="+", default=["L4", "A100", "T4", "G4"])
    ap.add_argument("--assign-timeout", type=float, default=120.0)
    ap.add_argument("--v15-resume", type=Path, default=default_art / "ppo_4dir_noninv_v15/resume.pt")
    ap.add_argument("--v16-resume", type=Path, default=default_art / "ppo_4dir_noninv_v16/resume.pt")
    ap.add_argument("--fixtures", type=Path, default=default_art / "standup_fixtures_v2.npz")
    ap.add_argument("--output-dir", type=Path, default=default_art / "ppo_4dir_noninv_v17")
    ap.add_argument("--warmup-updates", type=int, default=28)
    ap.add_argument("--updates", type=int, default=240)
    ap.add_argument("--eval-interval", type=int, default=15)
    ap.add_argument("--init-std", type=float, default=0.055)
    ap.add_argument("--end-max-std", type=float, default=0.015)
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--poll-s", type=float, default=90.0)
    ap.add_argument("--max-runtime-s", type=float, default=3600.0)
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def _stage_inputs(v15: Path, v16: Path, fixtures: Path, stage_dir: Path) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for src, name in ((fixtures, "standup_fixtures_v2.npz"), (v15, "v15_resume.pt"), (v16, "v16_resume.pt")):
        if not src.exists():
            raise FileNotFoundError(f"Missing required input: {src}")
        os.symlink(src, stage_dir / name)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps({"worker": args.worker, "tiers": args.tiers, "output_dir": str(args.output_dir), "updates": args.updates}, indent=2))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(f"/tmp/standup_polish_{args.worker}_stage")
    _stage_inputs(args.v15_resume, args.v16_resume, args.fixtures, stage_dir)

    pre = _wait_for_colab_slot()
    print("Pre-launch sessions:", json.dumps(pre, indent=2), flush=True)

    sess = ColabSession(
        worker=args.worker,
        tiers=tuple(args.tiers),
        assign_timeout_s=float(args.assign_timeout),
        high_mem=bool(args.high_mem),
    )
    t0 = time.time()
    try:
        sess.start()
        print(f"[STATUS] Acquired {sess.active_tier}: {sess.session}", flush=True)
        bootstrap_remote_venv(sess)
        payload = sync_payload(sess, repo_root=repo_root())
        r_pypath = payload["remote_pythonpath"]
        sess.rsync_to_remote(stage_dir, "/content/v9_in", copy_links=True)

        n_upds = int(args.updates) if sess.active_tier != "T4" else min(int(args.updates), 220)
        skip_flag = " --skip-merge" if args.skip_merge else ""
        run_sh = (
            "#!/usr/bin/env bash\n"
            "set -uo pipefail\n"
            "cd /content/sai_lab\n"
            "env -u CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1 "
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 "
            f"PYTHONPATH={shlex.quote(r_pypath)} "
            f"{shlex.quote(REMOTE_PYTHON)} -u -m experiments.goose_v03_ppo.v2.standup.polish_ppo "
            "--v15-resume /content/v9_in/v15_resume.pt "
            "--v16-resume /content/v9_in/v16_resume.pt "
            "--fixtures /content/v9_in/standup_fixtures_v2.npz "
            "--output /content/v9_out "
            f"--warmup-updates {int(args.warmup_updates)} --updates {n_upds} --eval-interval {int(args.eval_interval)} "
            f"--init-std {float(args.init_std)} --end-max-std {float(args.end_max_std)}{skip_flag} "
            "> /content/v9_out/stdout.log 2>&1\n"
            "echo $? > /content/v9_out/rc.txt\n"
        )
        run_sh_b64 = base64.b64encode(run_sh.encode("utf-8")).decode("ascii")
        _run_ssh_retry(
            sess,
            "mkdir -p /content/v9_out && rm -f /content/v9_out/rc.txt /content/v9_out/train.pid /content/v9_out/stdout.log",
            timeout=60.0,
        )
        launch_py = (
            "import base64, os, pathlib, subprocess; "
            "out = pathlib.Path('/content/v9_out'); "
            "pid_f = out / 'train.pid'; "
            "existing = pid_f.read_text().strip() if pid_f.is_file() else ''; "
            "alive = False\n"
            "if existing.isdigit():\n"
            "    try:\n"
            "        os.kill(int(existing), 0)\n"
            "        alive = True\n"
            "    except OSError:\n"
            "        alive = False\n"
            "if alive:\n"
            "    print(existing)\n"
            "else:\n"
            "    sh = out / 'run.sh'\n"
            f"    sh.write_bytes(base64.b64decode({run_sh_b64!r}))\n"
            "    sh.chmod(0o755)\n"
            "    p = subprocess.Popen(['bash', str(sh)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
            "stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)\n"
            "    pid_f.write_text(str(p.pid) + chr(10))\n"
            "    print(p.pid)\n"
        )
        pid_res = _run_ssh_retry(sess, f"python3 -c {shlex.quote(launch_py)}", timeout=120.0)
        print(f"[LAUNCHED] pid={pid_res.stdout.strip()} updates={n_upds}", flush=True)

        last_line = 1
        while True:
            st = _run_ssh_retry(
                sess,
                f"bash -lc 'pid=$(cat /content/v9_out/train.pid 2>/dev/null || echo 0); "
                f"alive=$(kill -0 $pid 2>/dev/null && echo 1 || echo 0); "
                f"rc=$(cat /content/v9_out/rc.txt 2>/dev/null || echo \"\"); "
                f"total=$(wc -l < /content/v9_out/stdout.log 2>/dev/null || echo 0); "
                f"echo \"__META__ $alive $total $rc\"; "
                f"if [ $total -ge {last_line} ]; then sed -n \"{last_line},\\$p\" /content/v9_out/stdout.log; fi'",
                timeout=120.0,
            )
            alive = "0"
            rc_txt = ""
            for line in st.stdout.splitlines():
                if line.startswith("__META__ "):
                    parts = line.split()
                    alive = parts[1] if len(parts) > 1 else "0"
                    total = int(parts[2]) if len(parts) > 2 else last_line - 1
                    rc_txt = parts[3] if len(parts) > 3 else ""
                    last_line = max(last_line, total + 1)
                else:
                    print(line, flush=True)
            if alive == "0" and rc_txt != "":
                print(f"[REMOTE DONE] rc={rc_txt}", flush=True)
                break
            if time.time() - t0 > float(args.max_runtime_s):
                print("[TIMEOUT] downloading best artifacts saved so far before stopping VM", flush=True)
                break
            time.sleep(float(args.poll_s))

        dl = _run_ssh_retry(
            sess,
            "bash -lc 'tar -czf /content/v9_bundle.tar.gz -C /content/v9_out . && "
            "echo __TAR_B64_START__ && base64 -w 0 /content/v9_bundle.tar.gz && echo && echo __TAR_B64_END__'",
            timeout=300.0,
        )
        b64_chunks = []
        in_b64 = False
        for line in dl.stdout.splitlines():
            s = line.strip()
            if s == "__TAR_B64_START__":
                in_b64 = True
            elif s == "__TAR_B64_END__":
                in_b64 = False
            elif in_b64:
                b64_chunks.append(s)
        if b64_chunks:
            tar_p = args.output_dir / "bundle.tar.gz"
            tar_p.write_bytes(base64.b64decode("".join(b64_chunks)))
            shutil.unpack_archive(tar_p, args.output_dir)
            tar_p.unlink(missing_ok=True)
            print(f"[DOWNLOADED] {args.output_dir}", flush=True)
    finally:
        stop_res = sess.stop()
        try:
            post = colab_sessions(None)
        except Exception as exc:
            post = {"count": -1, "error": str(exc)}
        try:
            u_now = colab_usage(sess.config_path) if sess.config_path.exists() else {}
        except Exception as exc:
            u_now = {"balance_cu": None, "error": str(exc)}
        print(f"[SLOT-FREE] stopped tier={sess.active_tier} elapsed={time.time()-t0:.1f}s stop={stop_res} post_sessions={post.get('count', -1)} cu={u_now.get('balance_cu')}", flush=True)


if __name__ == "__main__":
    main()
