"""Colab GPU runner for Goose V3 training, CPU evaluation, and GPU EGL video rendering."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from time import perf_counter
from typing import Sequence

from ...v2.colab.launcher import (
    MAX_ACTIVE_ASSIGNMENTS,
    REMOTE_PYTHON,
    REMOTE_ROOT,
    ColabSession,
    bootstrap_remote_venv,
    colab_sessions,
    colab_usage,
    effective_max_active_assignments,
    proxy_free_env,
    stop_session,
    sync_payload,
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def wait_for_colab_slot(*, max_wait_s: float = 900.0, poll_s: float = 30.0) -> dict:
    """Wait politely when all Colab account slots are busy."""
    deadline = time.time() + float(max_wait_s)
    while True:
        max_active = effective_max_active_assignments()
        pre = colab_sessions(None)
        if int(pre.get("count", 0)) < max_active:
            return pre
        if time.time() >= deadline:
            raise RuntimeError(
                f"{max_active}/{max_active} Colab slots stayed busy for {max_wait_s:.0f}s: {pre}"
            )
        print(
            f"[WAIT-SLOT] {pre.get('count')}/{max_active} Colab slots active; retrying in {poll_s:.0f}s...",
            flush=True,
        )
        time.sleep(float(poll_s))


def run_ssh_retry(
    sess: ColabSession,
    cmd: str,
    *,
    timeout: float = 180.0,
    max_attempts: int = 5,
) -> subprocess.CompletedProcess[str]:
    """Run SSH with retries across transient TimeoutExpired or proxy transport failures."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return sess.run_ssh(cmd, timeout=timeout)
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
            wait_s = 6.0 * (attempt + 1)
            print(f"[SSH-RETRY {attempt + 1}/{max_attempts}] {type(exc).__name__}: {exc} (waiting {wait_s:.0f}s)", flush=True)
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def rsync_from_remote(
    sess: ColabSession,
    remote_src: str,
    local_dst: Path | str,
    *,
    includes: Sequence[str] = (),
    excludes: Sequence[str] = ("__pycache__", "*.pyc", "actor_[0-9]*.onnx", "policy_v3_[0-9]*.json"),
    timeout: float = 420.0,
    retries: int = 4,
) -> None:
    """Download remote directory reliably over Colab SSH ProxyCommand."""
    dst_dir = Path(local_dst)
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_str = remote_src.rstrip("/") + "/"
    dst_str = str(dst_dir).rstrip("/") + "/"
    last_proc = None
    last_exc: Exception | None = None
    for attempt in range(retries):
        sess._respect_ssh_cooldown(min_gap_s=4.5)
        ssh_transport = " ".join(shlex.quote(arg) for arg in sess.ssh_base_args(force=(attempt > 0)))
        cmd = ["rsync", "-az", "--partial"]
        for pat in includes:
            cmd.extend(["--include", pat])
        for pat in excludes:
            cmd.extend(["--exclude", pat])
        cmd.extend(["-e", ssh_transport, f"root@colab:{src_str}", dst_str])
        try:
            proc = subprocess.run(cmd, env=proxy_free_env(), capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            sess._last_ssh_end = perf_counter()
            last_exc = exc
            print(f"[RSYNC-TIMEOUT {attempt + 1}/{retries}] {src_str} -> {dst_str} after {timeout:.0f}s", flush=True)
            if attempt + 1 < retries:
                time.sleep(5.0 * (attempt + 1))
                continue
            raise RuntimeError(f"rsync download timed out after {retries} attempts for {src_str} -> {dst_str}") from exc
        sess._last_ssh_end = perf_counter()
        last_proc = proc
        if proc.returncode == 0:
            return
        if attempt + 1 < retries and (proc.returncode == 255 or "429" in (proc.stderr or "")):
            time.sleep(5.0 * (attempt + 1))
        else:
            break
    if last_proc is None:
        assert last_exc is not None
        raise last_exc
    raise RuntimeError(
        f"rsync download failed ({last_proc.returncode}) for {src_str} -> {dst_str}\n"
        f"STDOUT:\n{last_proc.stdout}\nSTDERR:\n{last_proc.stderr}"
    )


def ensure_remote_media_deps(sess: ColabSession) -> None:
    """Ensure Pillow, ffmpeg, and NVIDIA EGL vendor ICD are ready inside Colab VM."""
    script = f"""
set -euo pipefail
UV_BIN="$(command -v uv || echo /usr/local/bin/uv)"
if ! {shlex.quote(REMOTE_PYTHON)} -c "import PIL" >/dev/null 2>&1; then
  "$UV_BIN" pip install --python {shlex.quote(REMOTE_PYTHON)} pillow
fi
cat <<'EOF' > /tmp/colab_nvidia_egl.json
{{
  "file_format_version": "1.0.0",
  "ICD": {{
    "library_path": "libEGL_nvidia.so.0"
  }}
}}
EOF
command -v ffmpeg >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq ffmpeg)
"""
    run_ssh_retry(sess, f"bash -lc {shlex.quote(script)}", timeout=240.0)


def run_colab_v3_job(
    worker: str,
    remote_commands: Sequence[str],
    output_dir: Path | str,
    *,
    tiers: Sequence[str] = ("G4", "H100", "A100", "L4", "T4"),
    local_inputs: dict[str, Path] | None = None,
    remote_out: str = "/content/v3_out",
    max_runtime_s: float = 5400.0,
    poll_s: float = 60.0,
    enable_egl: bool = True,
    assign_timeout_s: float = 120.0,
    high_mem: bool = False,
    excludes_download: Sequence[str] = ("__pycache__", "*.pyc", "actor_[0-9]*.onnx", "policy_v3_[0-9]*.json"),
    stop_all_sessions: bool = False,
) -> dict:
    """Provision Colab GPU VM, sync payload, run detached commands, download outputs, and stop own VM."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(f"/tmp/v3_{worker}_in_stage")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    if local_inputs:
        stage_dir.mkdir(parents=True, exist_ok=True)
        for remote_name, src_path in local_inputs.items():
            src = Path(src_path)
            if not src.exists():
                raise FileNotFoundError(f"Missing local Colab input {remote_name}: {src}")
            os.symlink(src.resolve(), stage_dir / remote_name)

    pre = wait_for_colab_slot()
    print("Pre-launch sessions:", json.dumps(pre, indent=2), flush=True)

    sess = ColabSession(
        worker=worker,
        tiers=tuple(tiers),
        assign_timeout_s=float(assign_timeout_s),
        high_mem=bool(high_mem),
    )
    t0 = time.time()
    rc_val: int | None = None
    try:
        sess.start()
        print(f"[STATUS] Acquired {sess.active_tier}: {sess.session} (balance_before={sess.usage_before.get('balance_cu')} CU)", flush=True)
        boot_info = bootstrap_remote_venv(sess)
        print("[BOOTSTRAP]", json.dumps(boot_info), flush=True)
        if enable_egl:
            ensure_remote_media_deps(sess)
        payload = sync_payload(sess, repo_root=repo_root())
        r_pypath = payload["remote_pythonpath"]
        if local_inputs:
            sess.rsync_to_remote(stage_dir, "/content/v3_in", copy_links=True, delete=True)

        egl_lines = (
            "export __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/colab_nvidia_egl.json\n"
            "export MUJOCO_GL=egl\n"
            "export GOOSE_EVAL_KEEP_CUDA_FOR_EGL=1\n"
            if enable_egl
            else ""
        )
        cmd_block = "\n".join(remote_commands)
        run_sh = (
            "#!/usr/bin/env bash\n"
            "set -uo pipefail\n"
            f"cd {REMOTE_ROOT}\n"
            "unset CUDA_VISIBLE_DEVICES\n"
            "export PYTHONDONTWRITEBYTECODE=1\n"
            "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2\n"
            f"export PYTHONPATH={shlex.quote(r_pypath)}\n"
            f"export V3_PYTHON={shlex.quote(REMOTE_PYTHON)}\n"
            f"export V3_OUT={shlex.quote(remote_out)}\n"
            f"export V3_ACTIVE_TIER={shlex.quote(str(sess.active_tier or ''))}\n"
            f"{egl_lines}"
            f"mkdir -p {shlex.quote(remote_out)}\n"
            f"(\nset -e\n{cmd_block}\n) > {shlex.quote(remote_out)}/stdout.log 2>&1\n"
            f"echo $? > {shlex.quote(remote_out)}/rc.txt\n"
        )
        run_sh_b64 = base64.b64encode(run_sh.encode("utf-8")).decode("ascii")
        run_ssh_retry(
            sess,
            f"mkdir -p {shlex.quote(remote_out)} && rm -f {shlex.quote(remote_out)}/rc.txt {shlex.quote(remote_out)}/train.pid {shlex.quote(remote_out)}/stdout.log",
            timeout=60.0,
        )
        launch_py = (
            "import base64, os, pathlib, subprocess; "
            f"out = pathlib.Path({remote_out!r}); "
            "pid_f = out / 'train.pid'; "
            "sh = out / 'run.sh'; "
            f"sh.write_bytes(base64.b64decode({run_sh_b64!r})); "
            "sh.chmod(0o755); "
            "p = subprocess.Popen(['bash', str(sh)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
            "stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True); "
            "pid_f.write_text(str(p.pid) + chr(10)); "
            "print(p.pid)"
        )
        pid_res = run_ssh_retry(sess, f"python3 -c {shlex.quote(launch_py)}", timeout=120.0)
        print(f"[LAUNCHED] pid={pid_res.stdout.strip()} tier={sess.active_tier}", flush=True)

        last_line = 1
        while True:
            st = run_ssh_retry(
                sess,
                f"bash -lc 'pid=$(cat {remote_out}/train.pid 2>/dev/null || echo 0); "
                f"alive=$(kill -0 $pid 2>/dev/null && echo 1 || echo 0); "
                f"rc=$(cat {remote_out}/rc.txt 2>/dev/null || echo \"\"); "
                f"total=$(wc -l < {remote_out}/stdout.log 2>/dev/null || echo 0); "
                f"echo \"__META__ $alive $total $rc\"; "
                f"if [ $total -ge {last_line} ]; then sed -n \"{last_line},\\$p\" {remote_out}/stdout.log; fi'",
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
                rc_val = int(rc_txt)
                print(f"[REMOTE DONE] rc={rc_val}", flush=True)
                break
            if time.time() - t0 > float(max_runtime_s):
                print("[TIMEOUT] downloading best artifacts saved so far before stopping VM", flush=True)
                break
            time.sleep(float(poll_s))

        rsync_from_remote(
            sess,
            remote_out,
            out_dir,
            excludes=tuple(excludes_download) + ("*.pt",),
            timeout=420.0,
            retries=4,
        )
        print(f"[DOWNLOADED] lightweight artifacts -> {out_dir}", flush=True)
        try:
            rsync_from_remote(
                sess,
                remote_out,
                out_dir,
                includes=("*/", "*.pt"),
                excludes=("*",),
                timeout=900.0,
                retries=3,
            )
            print(f"[DOWNLOADED] checkpoints -> {out_dir}", flush=True)
        except Exception as exc:
            print(f"[WARN] checkpoint .pt download failed: {exc}", flush=True)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stop_res = sess.stop()
        try:
            post = colab_sessions(None)
            if stop_all_sessions and int(post.get("count", 0)) > 0:
                for item in post.get("parsed", []):
                    ep = item.get("endpoint")
                    if ep:
                        stop_session(ep, sess.config_path)
                post = colab_sessions(None)
        except Exception as exc:
            post = {"count": -1, "error": str(exc)}
        try:
            u_now = colab_usage(sess.config_path) if sess.config_path.exists() else colab_usage(None)
        except Exception as exc:
            u_now = {"balance_cu": None, "error": str(exc)}
        print(
            f"[SLOT-FREE] tier={sess.active_tier} elapsed={time.time()-t0:.1f}s "
            f"stop={stop_res.get('stopped')} cu_spent={stop_res.get('cu_spent'):.3f} "
            f"post_sessions={post.get('count', -1)} balance_cu={u_now.get('balance_cu')}",
            flush=True,
        )

    return {
        "worker": worker,
        "tier": sess.active_tier,
        "output_dir": str(out_dir),
        "remote_rc": rc_val,
        "elapsed_s": time.time() - t0,
        "stop": stop_res,
        "post_sessions": post,
        "balance_cu": u_now.get("balance_cu"),
    }
