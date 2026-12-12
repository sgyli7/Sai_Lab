"""Offload heavy 240/320-trial CPU 200 Hz MuJoCo 3.15.0 blind suites to a Colab --high-mem VM."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import time
from time import perf_counter
from typing import Any, Sequence

from ..colab.launcher import (
    ColabProvisionError,
    ColabSession,
    GPU_TIERS,
    MAX_ACTIVE_ASSIGNMENTS,
    REMOTE_PYTHON,
    REMOTE_ROOT,
    bootstrap_remote_venv,
    colab_sessions,
    proxy_free_env,
    sync_payload,
)
from ..common.abi import shared_artifacts_root
from .suite import (
    RUN_TARGET_SPEED,
    STANDUP_LENSES,
    _resolve_policy_json,
    promote_final_receipt,
)


DEFAULT_EVAL_TIERS: tuple[str, ...] = (*GPU_TIERS, "V5E1", "V6E1", "CPU_HIGHMEM", "CPU")


def _wait_for_colab_slot(config_path: Path, *, max_wait_s: float = 900.0, poll_s: float = 30.0) -> None:
    """Wait politely if all 3 Colab account slots are already active (#118/#126)."""
    wait_start = perf_counter()
    while True:
        try:
            sess = colab_sessions(config_path)
            if int(sess.get("count", 0)) < MAX_ACTIVE_ASSIGNMENTS:
                return
        except Exception:
            return
        if perf_counter() - wait_start >= max_wait_s:
            raise ColabProvisionError(
                f"All {MAX_ACTIVE_ASSIGNMENTS} Colab slots remained active for {max_wait_s:.0f}s"
            )
        time.sleep(poll_s)


def _stage_and_upload_inputs(
    session: ColabSession,
    *,
    skill: str,
    actor: Path,
    policy_json: Path | None,
    stand_actor: Path | None = None,
    stand_policy_json: Path | None = None,
) -> dict[str, str]:
    """Upload actor ONNX + policy receipt(s) to remote /content/sai_lab/eval_inputs/<skill>/."""
    remote_dir = f"{REMOTE_ROOT}/eval_inputs/{skill}"
    session.run_ssh(f"mkdir -p {shlex.quote(remote_dir)}", timeout=60.0)
    resolved_policy = _resolve_policy_json(actor, policy_json)
    resolved_stand_policy = _resolve_policy_json(stand_actor, stand_policy_json) if stand_actor is not None else None

    with TemporaryDirectory(prefix=f"colab_eval_in_{skill}_") as tmp:
        stage = Path(tmp)
        mapping: dict[str, str] = {}
        items: list[tuple[str, Path, str]] = [("actor", actor, actor.name)]
        if resolved_policy is not None and resolved_policy.is_file():
            p_name = resolved_policy.name
            if p_name == actor.name:
                p_name = f"policy_{p_name}"
            items.append(("policy_json", resolved_policy, p_name))
        if stand_actor is not None:
            sa_name = f"stand_{stand_actor.name}" if stand_actor.name == actor.name else stand_actor.name
            items.append(("stand_actor", stand_actor, sa_name))
        if resolved_stand_policy is not None and resolved_stand_policy.is_file():
            sp_name = (
                f"stand_{resolved_stand_policy.name}"
                if (resolved_policy is not None and resolved_stand_policy.name == resolved_policy.name)
                else resolved_stand_policy.name
            )
            items.append(("stand_policy_json", resolved_stand_policy, sp_name))

        for key, src, dst_name in items:
            if not src.is_file():
                raise FileNotFoundError(f"Missing evaluation input {key}: {src}")
            link_dst = stage / dst_name
            if not link_dst.exists():
                os.symlink(src.resolve(), link_dst)
            mapping[key] = f"{remote_dir}/{dst_name}"

        session.rsync_to_remote(stage, remote_dir, copy_links=True, delete=True, timeout=180.0)
    return mapping


def _rsync_from_remote(
    session: ColabSession,
    remote_src: str,
    local_dst: Path,
    *,
    timeout: float = 300.0,
    retries: int = 4,
) -> None:
    """Pull remote evaluation artifacts back to local disk with SSH proxy cooldown & retries."""
    local_dst.mkdir(parents=True, exist_ok=True)
    src_str = remote_src.rstrip("/") + "/"
    dst_str = str(local_dst).rstrip("/") + "/"
    last_proc = None
    for attempt in range(retries):
        session._respect_ssh_cooldown()
        ssh_transport = " ".join(shlex.quote(arg) for arg in session.ssh_base_args(force=(attempt > 0)))
        cmd = ["rsync", "-az", "-e", ssh_transport, f"root@colab:{src_str}", dst_str]
        proc = subprocess.run(cmd, env=proxy_free_env(), capture_output=True, text=True, timeout=timeout, check=False)
        session._last_ssh_end = perf_counter()
        last_proc = proc
        if proc.returncode == 0:
            return
        if attempt + 1 < retries and (proc.returncode == 255 or "429" in (proc.stderr or "")):
            time.sleep(4.0 * (attempt + 1))
        else:
            break
    assert last_proc is not None
    raise RuntimeError(
        f"rsync from remote failed ({last_proc.returncode}) for {src_str} -> {dst_str}\n"
        f"STDOUT:\n{last_proc.stdout}\nSTDERR:\n{last_proc.stderr}"
    )


def _render_deps_probe_script() -> str:
    """Build bash script to probe MuJoCo EGL/OSMesa renderer and deps on Colab."""
    return f"""
set -euo pipefail
UV_BIN="$(command -v uv || echo /usr/local/bin/uv)"
if ! {shlex.quote(REMOTE_PYTHON)} -c "import PIL" >/dev/null 2>&1; then
  "$UV_BIN" pip install --python {shlex.quote(REMOTE_PYTHON)} pillow
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq ffmpeg
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg unavailable on Colab VM" >&2
  exit 3
fi
MUJOCO_GL_BACKEND=""
EGL_VENDOR_FILE=""
KEEP_CUDA_FOR_EGL="0"
for cand_json in /usr/share/glvnd/egl_vendor.d/*nvidia*.json /etc/glvnd/egl_vendor.d/*nvidia*.json; do
  if [[ -f "$cand_json" ]]; then
    if MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES="$cand_json" {shlex.quote(REMOTE_PYTHON)} -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\\"plane\\" size=\\"1 1 1\\"/></worldbody></mujoco>')
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 480, 480)
mujoco.mj_forward(m, d)
r.update_scene(d)
_ = r.render()
" >/dev/null 2>&1; then
      MUJOCO_GL_BACKEND="egl"
      EGL_VENDOR_FILE="$cand_json"
      KEEP_CUDA_FOR_EGL="1"
      break
    fi
  fi
done
if [[ -z "$MUJOCO_GL_BACKEND" ]]; then
  for cand_lib in /usr/lib64-nvidia/libEGL_nvidia.so.0 /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0; do
    if [[ -f "$cand_lib" ]]; then
      cat >/tmp/colab_nvidia_egl.json <<EOF
{{"file_format_version":"1.0.0","ICD":{{"library_path":"$cand_lib"}}}}
EOF
      if MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/colab_nvidia_egl.json {shlex.quote(REMOTE_PYTHON)} -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\\"plane\\" size=\\"1 1 1\\"/></worldbody></mujoco>')
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 480, 480)
mujoco.mj_forward(m, d)
r.update_scene(d)
_ = r.render()
r.close()
" >/dev/null 2>&1; then
        MUJOCO_GL_BACKEND="egl"
        EGL_VENDOR_FILE="/tmp/colab_nvidia_egl.json"
        KEEP_CUDA_FOR_EGL="1"
        break
      fi
      rm -f /tmp/colab_nvidia_egl.json
    fi
  done
fi
if [[ -z "$MUJOCO_GL_BACKEND" ]]; then
  for cand in egl osmesa; do
    if CUDA_VISIBLE_DEVICES="" MUJOCO_GL="$cand" {shlex.quote(REMOTE_PYTHON)} -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\\"plane\\" size=\\"1 1 1\\"/></worldbody></mujoco>')
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 64, 64)
mujoco.mj_forward(m, d)
r.update_scene(d)
_ = r.render()
" >/dev/null 2>&1; then
      MUJOCO_GL_BACKEND="$cand"
      break
    fi
  done
fi
if [[ -z "$MUJOCO_GL_BACKEND" ]]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq libosmesa6 libgl1-mesa-glx >/dev/null 2>&1 || true
  if CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa {shlex.quote(REMOTE_PYTHON)} -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\\"plane\\" size=\\"1 1 1\\"/></worldbody></mujoco>')
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 64, 64)
mujoco.mj_forward(m, d)
r.update_scene(d)
_ = r.render()
" >/dev/null 2>&1; then
    MUJOCO_GL_BACKEND="osmesa"
  fi
fi
if [[ -z "$MUJOCO_GL_BACKEND" ]]; then
  echo "ERROR: neither MUJOCO_GL=egl nor osmesa works on Colab VM" >&2
  exit 4
fi
export MUJOCO_GL="$MUJOCO_GL_BACKEND"
if [[ -n "$EGL_VENDOR_FILE" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$EGL_VENDOR_FILE"
else
  export CUDA_VISIBLE_DEVICES=""
fi
{shlex.quote(REMOTE_PYTHON)} -c "
import json, os, shutil, time, mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\\"plane\\" size=\\"1 1 1\\"/></worldbody></mujoco>')
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 480, 480)
mujoco.mj_forward(m, d)
t0 = time.perf_counter()
for _ in range(10):
    r.update_scene(d)
    _ = r.render()
dt10 = time.perf_counter() - t0
mem_kb = 0
try:
    with open('/proc/meminfo') as fh:
        for line in fh:
            if line.startswith('MemAvailable:'):
                mem_kb = int(line.split()[1])
                break
except OSError:
    pass
print(json.dumps({{
    'ffmpeg': shutil.which('ffmpeg'),
    'mujoco_gl': '$MUJOCO_GL_BACKEND',
    'egl_vendor': '$EGL_VENDOR_FILE' or None,
    'keep_cuda_for_egl': '$KEEP_CUDA_FOR_EGL' == '1',
    'render_10_480_s': round(dt10, 4),
    'cpu_count': os.cpu_count() or 2,
    'mem_avail_gb': round(mem_kb / (1024 * 1024), 2),
}}))"
"""


def _ensure_remote_render_deps(session: ColabSession) -> dict[str, Any]:
    """Verify pillow, ffmpeg, and MuJoCo headless renderer backend on the Colab VM."""
    script = _render_deps_probe_script()
    proc = session.run_ssh(f"bash -lc {shlex.quote(script)}", timeout=300.0)
    last_line = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")][-1]
    return json.loads(last_line)


def _build_remote_suite_cmd(
    *,
    remote_pythonpath: str,
    mujoco_gl: str,
    remote_workers: int,
    skill: str,
    remote_inputs: dict[str, str],
    remote_video_dir: str,
    remote_out_json: str,
    egl_vendor: str | None = None,
    keep_cuda_for_egl: bool = False,
    phase_hz: float | None = None,
    quick: bool = False,
    speed_sweep: bool = False,
    speeds: Sequence[float] = (0.70, 0.80, 0.90, 1.00),
    target_speed: float = RUN_TARGET_SPEED,
    corners: Sequence[str] | None = None,
    scenes: Sequence[str] | None = None,
    trials: int | None = None,
    standup_lens: str = "all",
    cf_implicit_beak_kd: bool = False,
) -> str:
    """Construct the exact shell command executing v2.eval.suite inside Colab."""
    argv: list[str] = [
        REMOTE_PYTHON,
        "-m",
        "experiments.goose_v03_ppo.v2.eval.suite",
        "--skill",
        skill,
        "--actor",
        remote_inputs["actor"],
        "--workers",
        str(int(remote_workers)),
        "--video-dir",
        remote_video_dir,
        "--out-json",
        remote_out_json,
    ]
    if "policy_json" in remote_inputs:
        argv.extend(["--policy-json", remote_inputs["policy_json"]])
    if "stand_actor" in remote_inputs:
        argv.extend(["--stand-actor", remote_inputs["stand_actor"]])
    if "stand_policy_json" in remote_inputs:
        argv.extend(["--stand-policy-json", remote_inputs["stand_policy_json"]])
    if phase_hz is not None:
        argv.extend(["--phase-hz", str(phase_hz)])
    if quick:
        argv.append("--quick")
    if speed_sweep:
        argv.append("--speed-sweep")
        argv.extend(["--speeds", *[str(s) for s in speeds]])
    if skill == "run":
        argv.extend(["--target-speed", str(target_speed)])
    if corners:
        argv.extend(["--corners", *corners])
    if scenes:
        argv.extend(["--scenes", *scenes])
    if trials is not None:
        argv.extend(["--trials", str(int(trials))])
    if skill == "standup":
        argv.extend(["--standup-lens", standup_lens])
    if cf_implicit_beak_kd:
        argv.append("--cf-implicit-beak-kd")

    cap = max(4, min(32, int(remote_workers)))
    env_list = [
        "OPENBLAS_NUM_THREADS=1",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "MALLOC_ARENA_MAX=2",
        "GOOSE_EVAL_PROGRESS=1",
        f"MUJOCO_GL={shlex.quote(mujoco_gl)}",
        f"GOOSE_EVAL_COLAB_MAX_WORKERS={cap}",
        f"PYTHONPATH={shlex.quote(remote_pythonpath)}",
    ]
    if egl_vendor:
        env_list.append(f"__EGL_VENDOR_LIBRARY_FILENAMES={shlex.quote(egl_vendor)}")
    if keep_cuda_for_egl:
        env_list.append("GOOSE_EVAL_KEEP_CUDA_FOR_EGL=1")
    env_vars = " ".join(env_list)
    quoted_cmd = " ".join(shlex.quote(tok) for tok in argv)
    return f"cd {shlex.quote(REMOTE_ROOT)} && {env_vars} {quoted_cmd}"


def _run_remote_detached(
    session: ColabSession,
    *,
    cmd: str,
    tag: str,
    timeout_s: float,
    poll_s: float = 60.0,
) -> str:
    """Run remote command detached via Popen(start_new_session=True, close_fds=True) + short polls."""
    state_dir = f"/tmp/colab_eval_{tag}"
    log_path = f"{state_dir}/run.log"
    pid_path = f"{state_dir}/run.pid"
    rc_path = f"{state_dir}/run.rc"
    wrapper = f"{cmd}; rc=$?; printf '%s\\n' \"$rc\" > {shlex.quote(rc_path)}; exit \"$rc\""
    b64_wrapper = base64.b64encode(wrapper.encode("utf-8")).decode("ascii")
    py_launch = (
        "import base64, pathlib, shutil, subprocess; "
        f"d = pathlib.Path({state_dir!r}); "
        "shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True, exist_ok=True); "
        f"cmd = base64.b64decode({b64_wrapper!r}).decode('utf-8'); "
        f"lf = open({log_path!r}, 'wb'); "
        "p = subprocess.Popen(['bash', '-lc', cmd], stdin=subprocess.DEVNULL, stdout=lf, "
        "stderr=subprocess.STDOUT, start_new_session=True, close_fds=True); "
        "lf.close(); "
        f"pathlib.Path({pid_path!r}).write_text(str(p.pid), encoding='utf-8'); "
        "print('LAUNCHED', p.pid)"
    )
    launch_proc = session.run_ssh(f"{shlex.quote(REMOTE_PYTHON)} -c {shlex.quote(py_launch)}", timeout=60.0)
    print(f"[colab_eval:{tag}] {launch_proc.stdout.strip()}", flush=True)

    t0 = perf_counter()
    while True:
        time.sleep(poll_s)
        poll_cmd = (
            f"if [[ -f {shlex.quote(rc_path)} ]]; then "
            f"echo \"STATUS:DONE:$(cat {shlex.quote(rc_path)})\"; "
            f"elif [[ -f {shlex.quote(pid_path)} ]] && kill -0 \"$(cat {shlex.quote(pid_path)})\" 2>/dev/null; then "
            f"echo STATUS:RUNNING; "
            f"else echo STATUS:GONE; fi; "
            f"tail -n 6 {shlex.quote(log_path)} 2>/dev/null || true"
        )
        proc = session.run_ssh(f"bash -lc {shlex.quote(poll_cmd)}", timeout=60.0, check=False)
        lines = proc.stdout.splitlines()
        status_line = next((ln for ln in lines if ln.startswith("STATUS:")), "STATUS:UNKNOWN")
        tail_lines = [ln for ln in lines if not ln.startswith("STATUS:")][-3:]
        print(
            f"[colab_eval:{tag}] +{perf_counter() - t0:.0f}s {status_line}"
            + (f" | {' ; '.join(tail_lines)}" if tail_lines else ""),
            flush=True,
        )
        if status_line.startswith("STATUS:DONE:") or status_line == "STATUS:GONE":
            rc_str = (
                status_line.split(":", 2)[2].strip()
                if status_line.startswith("STATUS:DONE:")
                else session.run_ssh(
                    f"cat {shlex.quote(rc_path)} 2>/dev/null || echo MISSING",
                    timeout=60.0,
                    check=False,
                ).stdout.strip()
            )
            tail_log = session.run_ssh(
                f"tail -c 4000 {shlex.quote(log_path)} 2>/dev/null || true",
                timeout=60.0,
                check=False,
            ).stdout
            if rc_str.isdigit():
                rc = int(rc_str)
                if rc != 0:
                    raise RuntimeError(f"Remote {tag} exited with rc={rc}:\n{tail_log}")
                return tail_log
            raise RuntimeError(f"Remote {tag} disappeared without exit code:\n{tail_log}")
        if perf_counter() - t0 >= timeout_s:
            session.run_ssh(
                f"[[ -f {shlex.quote(pid_path)} ]] && kill -TERM \"$(cat {shlex.quote(pid_path)})\" 2>/dev/null || true",
                timeout=30.0,
                check=False,
            )
            raise TimeoutError(f"Remote {tag} timed out after {timeout_s:.0f}s")


def _rewrite_pulled_paths(
    report: dict[str, Any],
    *,
    remote_out_dir: str,
    local_out_dir: Path,
    local_actor: Path,
    local_policy_json: Path | None,
) -> dict[str, Any]:
    """Map pulled Colab /content/... paths back to local canonical paths inside the receipt."""
    remote_prefix = remote_out_dir.rstrip("/") + "/"
    local_dir_resolved = local_out_dir.resolve()

    def _map_path(val: Any) -> Any:
        if isinstance(val, str) and val.startswith(remote_prefix):
            rel = val[len(remote_prefix) :]
            return str(local_dir_resolved / rel)
        return val

    out = dict(report)
    out["actor"] = str(local_actor.resolve())
    if local_policy_json is not None:
        out["policy_receipt"] = str(local_policy_json.resolve())
    elif isinstance(out.get("policy_receipt"), str):
        out["policy_receipt"] = None

    if isinstance(out.get("videos"), list):
        mapped_videos = []
        for item in out["videos"]:
            if isinstance(item, dict):
                mapped_videos.append({k: _map_path(v) for k, v in item.items()})
            else:
                mapped_videos.append(_map_path(item))
        out["videos"] = mapped_videos

    for trial_key in ("trials",):
        if isinstance(out.get(trial_key), list):
            out[trial_key] = [
                {**tr, "video": _map_path(tr["video"])} if isinstance(tr, dict) and "video" in tr else tr
                for tr in out[trial_key]
            ]
    if isinstance(out.get("lenses"), dict):
        new_lenses = {}
        for lname, lval in out["lenses"].items():
            if isinstance(lval, dict) and isinstance(lval.get("trials"), list):
                new_lenses[lname] = {
                    **lval,
                    "trials": [
                        {**tr, "video": _map_path(tr["video"])} if isinstance(tr, dict) and "video" in tr else tr
                        for tr in lval["trials"]
                    ],
                }
            else:
                new_lenses[lname] = lval
        out["lenses"] = new_lenses
    return out


def eval_skill_on_colab(
    *,
    skill: str,
    actor: Path,
    policy_json: Path | None = None,
    stand_actor: Path | None = None,
    stand_policy_json: Path | None = None,
    phase_hz: float | None = None,
    quick: bool = False,
    speed_sweep: bool = False,
    speeds: Sequence[float] = (0.70, 0.80, 0.90, 1.00),
    target_speed: float = RUN_TARGET_SPEED,
    corners: Sequence[str] | None = None,
    scenes: Sequence[str] | None = None,
    trials: int | None = None,
    standup_lens: str = "all",
    cf_implicit_beak_kd: bool = False,
    workers: int = 16,
    worker: str = "verifier",
    tiers: Sequence[str] = DEFAULT_EVAL_TIERS,
    video_dir: Path | None = None,
    out_json: Path | None = None,
    promote_final: bool = False,
    include_speed_sweep: bool = False,
    remote_timeout_s: float = 4800.0,
) -> dict[str, Any]:
    """Run a heavy blind evaluation suite on a Colab --high-mem VM and pull back receipts & MP4s."""
    if cf_implicit_beak_kd and skill != "pickup":
        raise ValueError("--cf-implicit-beak-kd applies only to --skill pickup")

    eval_root = shared_artifacts_root() / "eval"
    local_skill_dir = video_dir if video_dir is not None else (eval_root / skill)
    local_skill_dir.mkdir(parents=True, exist_ok=True)
    if out_json is None:
        tag = "speed_sweep" if speed_sweep else ("quick" if quick else "blind_full")
        cf_tag = "_cf_implicit_beak_kd" if cf_implicit_beak_kd else ""
        out_json = local_skill_dir / f"{skill}{cf_tag}_{tag}.json"
    out_json = Path(out_json)

    local_actor = Path(actor).resolve()
    local_policy = _resolve_policy_json(local_actor, Path(policy_json) if policy_json is not None else None)
    remote_out_dir = f"{REMOTE_ROOT}/eval_out/{skill}"
    remote_out_json = f"{remote_out_dir}/{out_json.name}"

    _wait_for_colab_slot(Path(f"/tmp/colab_{worker}.json"))
    with ColabSession(worker=worker, tiers=tiers, high_mem=True) as session:
        t0 = perf_counter()
        boot_info = bootstrap_remote_venv(session)
        render_info = _ensure_remote_render_deps(session)
        remote_cpus = int(render_info.get("cpu_count") or 2)
        remote_mem_gb = float(render_info.get("mem_avail_gb") or 8.0)
        eff_workers = max(1, min(int(workers), remote_cpus, max(2, int(remote_mem_gb // 2))))
        print(f"[colab_eval:env] tier={session.active_tier} eff_workers={eff_workers} render={render_info}", flush=True)
        sync_info = sync_payload(session)
        remote_inputs = _stage_and_upload_inputs(
            session,
            skill=skill,
            actor=local_actor,
            policy_json=local_policy,
            stand_actor=Path(stand_actor) if stand_actor is not None else None,
            stand_policy_json=Path(stand_policy_json) if stand_policy_json is not None else None,
        )
        session.run_ssh(f"rm -rf {shlex.quote(remote_out_dir)} && mkdir -p {shlex.quote(remote_out_dir)}", timeout=60.0)
        cmd = _build_remote_suite_cmd(
            remote_pythonpath=sync_info["remote_pythonpath"],
            mujoco_gl=render_info["mujoco_gl"],
            remote_workers=eff_workers,
            skill=skill,
            remote_inputs=remote_inputs,
            remote_video_dir=remote_out_dir,
            remote_out_json=remote_out_json,
            egl_vendor=render_info.get("egl_vendor"),
            keep_cuda_for_egl=bool(render_info.get("keep_cuda_for_egl", False)),
            phase_hz=phase_hz,
            quick=quick,
            speed_sweep=speed_sweep,
            speeds=speeds,
            target_speed=target_speed,
            corners=corners,
            scenes=scenes,
            trials=trials,
            standup_lens=standup_lens,
            cf_implicit_beak_kd=cf_implicit_beak_kd,
        )
        main_log = _run_remote_detached(
            session,
            cmd=cmd,
            tag=f"{skill}_suite",
            timeout_s=remote_timeout_s,
            poll_s=15.0 if quick else 60.0,
        )
        if include_speed_sweep and skill == "run" and not speed_sweep:
            remote_sweep_json = f"{remote_out_dir}/run_speed_sweep.json"
            sweep_cmd = _build_remote_suite_cmd(
                remote_pythonpath=sync_info["remote_pythonpath"],
                mujoco_gl=render_info["mujoco_gl"],
                remote_workers=eff_workers,
                skill="run",
                remote_inputs=remote_inputs,
                remote_video_dir=remote_out_dir,
                remote_out_json=remote_sweep_json,
                egl_vendor=render_info.get("egl_vendor"),
                keep_cuda_for_egl=bool(render_info.get("keep_cuda_for_egl", False)),
                phase_hz=phase_hz,
                quick=quick,
                speed_sweep=True,
                speeds=speeds,
                target_speed=target_speed,
                corners=corners,
            )
            _run_remote_detached(
                session,
                cmd=sweep_cmd,
                tag="run_speed_sweep",
                timeout_s=900.0,
                poll_s=15.0 if quick else 30.0,
            )
        _rsync_from_remote(session, remote_out_dir, local_skill_dir, timeout=600.0)
        elapsed_s = perf_counter() - t0

        pulled_json_path = local_skill_dir / out_json.name
        report = json.loads(pulled_json_path.read_text(encoding="utf-8"))
        report = _rewrite_pulled_paths(
            report,
            remote_out_dir=remote_out_dir,
            local_out_dir=local_skill_dir,
            local_actor=local_actor,
            local_policy_json=local_policy,
        )
        if include_speed_sweep and skill == "run" and not speed_sweep:
            pulled_sweep_path = local_skill_dir / "run_speed_sweep.json"
            if pulled_sweep_path.is_file():
                sweep_rep = json.loads(pulled_sweep_path.read_text(encoding="utf-8"))
                sweep_rep = _rewrite_pulled_paths(
                    sweep_rep,
                    remote_out_dir=remote_out_dir,
                    local_out_dir=local_skill_dir,
                    local_actor=local_actor,
                    local_policy_json=local_policy,
                )
                pulled_sweep_path.write_text(json.dumps(sweep_rep, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                report["speed_sweep_receipt"] = str(pulled_sweep_path.resolve())
                report["speed_sweep_summary"] = sweep_rep.get("summary_by_speed")
        report["remote_colab"] = {
            "worker": worker,
            "session": session.session,
            "tier": session.active_tier,
            "high_mem": True,
            "remote_workers": eff_workers,
            "elapsed_s": round(elapsed_s, 2),
            "boot_info": boot_info,
            "render_info": render_info,
            "stdout_tail": main_log[-2000:],
        }
        out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if out_json.resolve() != pulled_json_path.resolve():
            pulled_json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        if promote_final and (
            report.get("pass") is True or (report.get("skill") == "standup" and report.get("option_a_pass") is True)
        ):
            final_path = promote_final_receipt(report, eval_root=eval_root)
            report["promoted_final_receipt"] = str(final_path)
            out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True, choices=("walk", "run", "standup", "pickup"))
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--policy-json", type=Path)
    parser.add_argument("--stand-actor", type=Path)
    parser.add_argument("--stand-policy-json", type=Path)
    parser.add_argument("--phase-hz", type=float)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--speed-sweep", action="store_true")
    parser.add_argument("--speeds", nargs="+", type=float, default=[0.70, 0.80, 0.90, 1.00])
    parser.add_argument("--target-speed", type=float, default=RUN_TARGET_SPEED)
    parser.add_argument("--corners", nargs="+", choices=("light_cold", "light_hot", "heavy_cold", "heavy_hot"))
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--standup-lens", choices=STANDUP_LENSES, default="all")
    parser.add_argument("--cf-implicit-beak-kd", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--worker", default="verifier")
    parser.add_argument("--tiers", nargs="+", default=list(DEFAULT_EVAL_TIERS))
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--promote-final", action="store_true")
    parser.add_argument("--include-speed-sweep", action="store_true")
    parser.add_argument("--timeout", type=float, default=4800.0)
    args = parser.parse_args()

    rep = eval_skill_on_colab(
        skill=args.skill,
        actor=args.actor,
        policy_json=args.policy_json,
        stand_actor=args.stand_actor,
        stand_policy_json=args.stand_policy_json,
        phase_hz=args.phase_hz,
        quick=args.quick,
        speed_sweep=args.speed_sweep,
        speeds=args.speeds,
        target_speed=args.target_speed,
        corners=args.corners,
        scenes=args.scenes,
        trials=args.trials,
        standup_lens=args.standup_lens,
        cf_implicit_beak_kd=args.cf_implicit_beak_kd,
        workers=args.workers,
        worker=args.worker,
        tiers=tuple(args.tiers),
        video_dir=args.video_dir,
        out_json=args.out_json,
        promote_final=args.promote_final,
        include_speed_sweep=args.include_speed_sweep,
        remote_timeout_s=args.timeout,
    )
    compact = {k: v for k, v in rep.items() if k not in ("trials", "lenses")}
    if "lenses" in rep and isinstance(rep["lenses"], dict):
        compact["lenses"] = {
            lname: {lk: lv for lk, lv in lval.items() if lk != "trials"}
            for lname, lval in rep["lenses"].items()
        }
    compact["trial_count"] = len(rep.get("trials", []))
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
