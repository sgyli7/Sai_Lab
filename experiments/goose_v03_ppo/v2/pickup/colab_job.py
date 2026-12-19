"""Run pickup GPU tests, training, CPU 240-trial eval, and MP4 renders on Colab --high-mem."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import time
from time import perf_counter

from ..common.abi import shared_artifacts_root
from ..colab.launcher import (
    ColabProvisionError,
    ColabSession,
    REMOTE_PYTHON,
    REMOTE_ROOT,
    bootstrap_remote_venv,
    proxy_free_env,
    sync_payload,
)
from ..eval.colab_eval import _ensure_remote_render_deps

DEFAULT_TIERS = ("L4", "A100", "T4")
REMOTE_OVERLAY = f"{REMOTE_ROOT}/overlays/goose_source007_plane315_001"
REMOTE_PYTHONPATH = f"{REMOTE_ROOT}:{REMOTE_OVERLAY}"


def rsync_from_remote(
    session: ColabSession,
    remote_src: str,
    local_dst: Path,
    *,
    timeout: float = 600.0,
    retries: int = 4,
) -> None:
    """Download remote directory contents into local_dst with SSH retry cooldown."""
    local_dst.mkdir(parents=True, exist_ok=True)
    src_str = remote_src.rstrip("/") + "/"
    dst_str = str(local_dst).rstrip("/") + "/"
    last_proc = None
    for attempt in range(retries):
        session._respect_ssh_cooldown()
        ssh_transport = " ".join(shlex.quote(arg) for arg in session.ssh_base_args(force=(attempt > 0)))
        cmd = ["rsync", "-az", "--partial", "-e", ssh_transport, f"root@colab:{src_str}", dst_str]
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
        f"rsync download failed ({last_proc.returncode}) {src_str} -> {dst_str}\n"
        f"STDOUT:\n{last_proc.stdout}\nSTDERR:\n{last_proc.stderr}"
    )


def _remote_run(session: ColabSession, inner_cmd: str, *, timeout: float = 1800.0) -> str:
    cmd = f"cd {shlex.quote(REMOTE_ROOT)} && PYTHONPATH={shlex.quote(REMOTE_PYTHONPATH)} {inner_cmd}"
    proc = session.run_ssh(f"bash -lc {shlex.quote(cmd)}", timeout=timeout)
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default="pickup")
    parser.add_argument("--tiers", nargs="+", default=list(DEFAULT_TIERS))
    parser.add_argument("--assign-timeout", type=float, default=180.0)
    parser.add_argument("--run-name", default="iter1_cf_pickup")
    parser.add_argument("--mode", choices=("test", "train", "train_and_eval", "eval_only"), default="train_and_eval")
    parser.add_argument("--num-envs", type=int, default=3072)
    parser.add_argument("--total-updates", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--init-std", type=float, default=0.055)
    parser.add_argument("--bc-warmstart", action="store_true")
    parser.add_argument("--bc-scale", type=float, default=1.0)
    parser.add_argument("--critic-warmup-updates", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--eval-quick", action="store_true")
    parser.add_argument("--local-actor-dir", type=Path, default=None, help="For eval_only or resuming from local artifacts")
    parser.add_argument("--resume-from-local", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[4]
    local_run_dir = args.local_actor_dir or (shared_artifacts_root() / "pickup" / args.run_name)
    remote_run_dir = f"{REMOTE_ROOT}/artifacts/pickup/{args.run_name}"

    last_err: Exception | None = None
    configs: list[tuple[tuple[str, ...], bool]] = [
        (tuple(args.tiers), True),
        (tuple(args.tiers), False),
    ]
    for attempt in range(1, 5):
        tiers_try, hm_try = configs[(attempt - 1) % len(configs)]
        try:
            with ColabSession(
                worker=args.worker,
                tiers=tiers_try,
                assign_timeout_s=args.assign_timeout,
                high_mem=hm_try,
            ) as session:
                return _run_session_pipeline(session, args, repo_root, local_run_dir, remote_run_dir)
        except ColabProvisionError as exc:
            last_err = exc
            if attempt >= 4:
                raise
            print(
                f"[provision retry {attempt}/4] tiers={tiers_try} high_mem={hm_try} failed ({exc}); "
                "sleeping 45s before fallback...",
                flush=True,
            )
            time.sleep(45.0)
    assert last_err is not None
    raise last_err


def _run_session_pipeline(
    session: ColabSession,
    args: argparse.Namespace,
    repo_root: Path,
    local_run_dir: Path,
    remote_run_dir: str,
) -> int:
        info = bootstrap_remote_venv(session)
        print(f"Remote VM ready: tier={session.active_tier} gpu={info.get('gpu_name')}", flush=True)
        sync_payload(session, repo_root=repo_root)
        v02_src = repo_root / "experiments/goose_v02_vla"
        if not v02_src.is_dir():
            v02_src = Path.home() / "Projects/Sai_Lab/experiments/goose_v02_vla"
        if not v02_src.is_dir():
            raise FileNotFoundError(f"Required cargo dependency directory missing: {v02_src}")
        session.rsync_to_remote(v02_src, f"{REMOTE_ROOT}/experiments/goose_v02_vla", delete=False, copy_links=True)

        if args.bc_warmstart:
            local_shared = Path.home() / "Projects/Sai_Lab/Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211"
            walk_candidates = (
                (shared_artifacts_root() / "walk" / "best_v5_03875", "locomotion_walk.onnx"),
                (shared_artifacts_root() / "walk" / "stage2_terrain_v46", "actor.onnx"),
                (local_shared / "walk" / "best_v5_03875", "locomotion_walk.onnx"),
                (local_shared / "walk" / "stage2_terrain_v46", "actor.onnx"),
                (shared_artifacts_root() / "walk" / "stage1_stately_v8", "actor.onnx"),
                (local_shared / "walk" / "stage1_stately_v8", "actor.onnx"),
            )
            walk_teacher_dir = None
            walk_onnx_name = None
            for cand_dir, onnx_name in walk_candidates:
                if (cand_dir / onnx_name).is_file() and (cand_dir / "policy.json").is_file():
                    walk_teacher_dir = cand_dir
                    walk_onnx_name = onnx_name
                    break
            if walk_teacher_dir is None or walk_onnx_name is None:
                raise FileNotFoundError(f"Walk teacher missing for --bc-warmstart in {walk_candidates}")
            print(f"[COLAB-JOB] Syncing walk teacher: {walk_teacher_dir / walk_onnx_name}")
            _remote_run(session, f"mkdir -p {shlex.quote(REMOTE_ROOT + '/teacher_walk')}")
            session.rsync_to_remote(walk_teacher_dir, f"{REMOTE_ROOT}/teacher_walk", delete=False, copy_links=True)

        if args.resume_from_local and (local_run_dir / "resume.pt").is_file():
            _remote_run(session, f"mkdir -p {shlex.quote(remote_run_dir)}")
            session.rsync_to_remote(local_run_dir, remote_run_dir, delete=False)

        if args.mode == "test" or (args.mode in ("train", "train_and_eval") and not args.skip_tests):
            print("Installing remote pytest and running GPU parity & task tests on Colab...", flush=True)
            _remote_run(
                session,
                f"UV_BIN=\"$(command -v uv || echo /usr/local/bin/uv)\"; "
                f"\"{REMOTE_PYTHON}\" -c \"import pytest\" 2>/dev/null || \"$UV_BIN\" pip install --python {shlex.quote(REMOTE_PYTHON)} pytest",
                timeout=300.0,
            )
            out = _remote_run(
                session,
                f"{REMOTE_PYTHON} -m pytest -v experiments/goose_v03_ppo/v2/pickup/test_gpu_world.py experiments/goose_v03_ppo/v2/pickup/test_pickup.py",
                timeout=600.0,
            )
            print(out, flush=True)

        if args.mode in ("train", "train_and_eval"):
            smoke_flag = " --smoke" if args.smoke else ""
            bc_flag = f" --bc-warmstart --bc-scale {args.bc_scale} --critic-warmup-updates {args.critic_warmup_updates}" if args.bc_warmstart else ""
            resume_flag = f" --resume {shlex.quote(remote_run_dir + '/resume.pt')}" if args.resume_from_local else ""
            log_file = f"{remote_run_dir}/train.log"
            exit_file = f"{remote_run_dir}/train.exit"
            train_cmd = (
                f"mkdir -p {shlex.quote(remote_run_dir)} && "
                f"rm -f {shlex.quote(exit_file)} && "
                f"({REMOTE_PYTHON} -u -m experiments.goose_v03_ppo.v2.pickup.train "
                f"--run-name {shlex.quote(args.run_name)} "
                f"--output-dir {shlex.quote(remote_run_dir)} "
                f"--num-envs {args.num_envs} --total-updates {args.total_updates} "
                f"--horizon {args.horizon} --seed {args.seed} --lr {args.lr} --init-std {args.init_std}"
                f"{smoke_flag}{bc_flag}{resume_flag}; echo $? > {shlex.quote(exit_file)}) > {shlex.quote(log_file)} 2>&1"
            )
            print(f"Launching remote training: {args.run_name} ({args.total_updates}u, {args.num_envs} envs)...", flush=True)
            bg_cmd = f"nohup bash -lc {shlex.quote('cd ' + shlex.quote(REMOTE_ROOT) + ' && export PYTHONPATH=' + shlex.quote(REMOTE_PYTHONPATH) + ' && ' + train_cmd)} >/dev/null 2>&1 & echo $!"
            pid_out = session.run_ssh(bg_cmd).stdout.strip().splitlines()[-1].strip()
            print(f"Remote train PID={pid_out}", flush=True)

            poll_i = 0
            consec_poll_err = 0
            while True:
                time.sleep(45.0)
                poll_i += 1
                try:
                    chk = session.run_ssh(
                        f"cat {shlex.quote(exit_file)} 2>/dev/null || echo RUNNING; "
                        f"tail -n 2 {shlex.quote(remote_run_dir + '/training.jsonl')} 2>/dev/null || true; "
                        f"tail -n 3 {shlex.quote(log_file)} 2>/dev/null || true",
                        check=False,
                        timeout=60.0,
                    )
                    consec_poll_err = 0
                except Exception as exc:
                    consec_poll_err += 1
                    print(f"[poll-warn {consec_poll_err}/4] transient SSH poll error: {exc}", flush=True)
                    if consec_poll_err >= 4:
                        raise
                    continue
                lines = chk.stdout.strip().splitlines()
                exit_status = lines[0].strip() if lines else "RUNNING"
                print(f"[poll:{exit_status}] {' | '.join(lines[1:])}", flush=True)
                if exit_status != "RUNNING":
                    if exit_status != "0":
                        log_tail = session.run_ssh(f"tail -n 60 {shlex.quote(log_file)}", check=False).stdout
                        raise RuntimeError(f"Remote training exited with code {exit_status}.\n{log_tail}")
                    break
                if poll_i % 6 == 0:
                    try:
                        rsync_from_remote(session, remote_run_dir, local_run_dir, retries=2)
                    except Exception as exc:
                        print(f"[sync-warn] periodic checkpoint sync failed (continuing): {exc}", flush=True)

            rsync_from_remote(session, remote_run_dir, local_run_dir)

        if args.mode in ("train_and_eval", "eval_only"):
            if args.mode == "eval_only":
                _remote_run(session, f"mkdir -p {shlex.quote(remote_run_dir)}")
                session.rsync_to_remote(local_run_dir, remote_run_dir, delete=False)

            render_info = _ensure_remote_render_deps(session)
            mujoco_gl = render_info["mujoco_gl"]
            print(f"Remote render ready: mujoco_gl={mujoco_gl} ffmpeg={render_info['ffmpeg']}", flush=True)
            eval_out_dir = f"{remote_run_dir}/eval"
            quick_flag = " --quick" if args.eval_quick else ""
            out_json = f"{eval_out_dir}/pickup_cf_implicit_beak_kd_{'quick' if args.eval_quick else 'blind_full'}.json"
            egl_env = f"MUJOCO_GL={shlex.quote(mujoco_gl)} "
            if render_info.get("egl_vendor"):
                egl_env += f"__EGL_VENDOR_LIBRARY_FILENAMES={shlex.quote(str(render_info['egl_vendor']))} "
            if render_info.get("keep_cuda_for_egl"):
                egl_env += "GOOSE_EVAL_KEEP_CUDA_FOR_EGL=1 "
            eval_cmd = (
                f"mkdir -p {shlex.quote(eval_out_dir)} && "
                f"{egl_env}"
                f"{REMOTE_PYTHON} -u -m experiments.goose_v03_ppo.v2.eval.suite "
                f"--skill pickup --cf-implicit-beak-kd "
                f"--actor {shlex.quote(remote_run_dir + '/actor.onnx')} "
                f"--policy-json {shlex.quote(remote_run_dir + '/policy.json')} "
                f"--workers {args.eval_workers} "
                f"--video-dir {shlex.quote(eval_out_dir)} "
                f"--out-json {shlex.quote(out_json)}{quick_flag}"
            )
            print("Running remote CPU 200 Hz CF_IMPLICIT_KD pickup eval...", flush=True)
            eval_stdout = _remote_run(session, eval_cmd, timeout=3600.0)
            print(eval_stdout, flush=True)
            rsync_from_remote(session, eval_out_dir, local_run_dir / "eval")

        return 0


if __name__ == "__main__":
    raise SystemExit(main())
