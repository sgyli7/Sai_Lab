"""Train V2 Standup PPO locally or remotely via ColabSession(worker='standup', tiers=('L4', 'T4'))."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import shlex
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ...policy import BEAK_AXIS
from ..colab.launcher import ColabSession, REMOTE_PYTHON, REMOTE_ROOT, bootstrap_remote_venv, sync_payload
from ..common import ppo_loop as ppo_loop_mod
from ..common.abi import PREVIOUS_TARGET_SLICE, shared_artifacts_root
from ..common.ppo_loop import PPOConfig, run_ppo_loop
from .fixtures import DEFAULT_FIXTURES_PATH, build_standup_fixture_bank
from .task import StandupTask
from .world import StandupFastWorld

DEFAULT_OUTPUT = shared_artifacts_root() / "standup"


def train_local(
    *,
    num_envs: int = 4096,
    updates: int = 800,
    horizon: int = 24,
    episode_s: float = 10.0,
    action_gain: float = 0.34,
    seed: int = 17,
    device: str = "cuda:0",
    output_dir: Path | str = DEFAULT_OUTPUT,
    fixtures_path: Path | str = DEFAULT_FIXTURES_PATH,
    resume: str | None = None,
    friction_min: float = 0.50,
    friction_max: float = 0.90,
    no_friction_dr: bool = False,
    init_std: float = 0.11,
    learning_rate: float = 2.5e-4,
    checkpoint_interval: int = 25,
    export_interval: int = 50,
    rom_tol_floor: float = 0.030,
    bc_dataset: Path | str | None = None,
    bc_anchor_coef: float = 0.35,
    bc_anchor_end: float = 0.55,
    critic_warmup: int = 0,
    override_std: float | None = None,
    override_lr: bool = False,
) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fpath = Path(fixtures_path)
    if not fpath.is_file():
        build_standup_fixture_bank(fpath)

    friction_range = None if no_friction_dr else (friction_min, friction_max)
    world = StandupFastWorld(
        num_envs,
        device=device,
        grouped=False,
        nconmax=128,
        njmax=512,
        friction_range=friction_range,
        seed=seed,
    )
    try:
        task = StandupTask(
            world,
            fixtures_path=fpath,
            episode_s=episode_s,
            action_gain=action_gain,
            seed=seed,
            rom_tol_floor=rom_tol_floor,
        )
        cfg = PPOConfig(
            total_updates=updates,
            horizon=horizon,
            seed=seed,
            device=device,
            skill="standup",
            phase_hz=0.0,
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            use_rnn=False,
            init_std=init_std,
            min_std=0.05,
            max_std=0.28,
            entropy_coef_start=0.0005,
            entropy_coef_end=0.0001,
            desired_kl=0.010,
            schedule="fixed",
            learning_rate=learning_rate,
            gamma=0.994,
            lam=0.95,
            num_learning_epochs=5,
            num_mini_batches=4,
            checkpoint_interval=checkpoint_interval,
            export_interval=export_interval,
            watchdog_enabled=True,
            watchdog_interval=25,
            watchdog_stall_updates=150,
            watchdog_near_zero_threshold=1e-2,
            primary_metric_key="primary_metric_mean",
        )
        metadata = {
            "num_envs": num_envs,
            "episode_s": episode_s,
            "friction_range": list(friction_range) if friction_range else None,
            "fixtures_path": str(fpath),
            "bc_dataset": str(bc_dataset) if bc_dataset is not None else None,
            "bc_anchor_coef": float(bc_anchor_coef),
            "bc_anchor_end": float(bc_anchor_end),
            "critic_warmup": int(critic_warmup),
            "override_std": float(override_std) if override_std is not None else None,
            "override_lr": bool(override_lr),
        }
        use_bc = bc_dataset is not None and bc_anchor_coef > 0.0 and bc_anchor_end > 0.0
        use_wrapper = use_bc or critic_warmup > 0 or override_std is not None or override_lr
        if use_wrapper:
            if use_bc:
                ds = np.load(Path(bc_dataset))
                obs_bc = torch.from_numpy(ds["obs"]).to(device=device, dtype=torch.float32)
                tgt_bc = torch.from_numpy(ds["tgt"]).to(device=device, dtype=torch.float32)
                prev_pos = task.actions.position(obs_bc[..., PREVIOUS_TARGET_SLICE])
                desired_t = prev_pos + (tgt_bc - prev_pos) / task.actions.action_gain
                raw_bc = ((desired_t - task.actions.center) / task.actions.scale).clamp(-0.98, 0.98)

            orig_build = ppo_loop_mod.build_v2_ppo

            def _build_wrapped(*b_args: Any, **b_kwargs: Any) -> Any:
                ppo = orig_build(*b_args, **b_kwargs)
                orig_load = ppo.load
                orig_update = ppo.update
                state: dict[str, Any] = {
                    "opt": None,
                    "frozen_actor": None,
                    "warmup_done": 0,
                    "lr_initialized": False,
                    "base_lr": float(learning_rate),
                }

                def _wrapped_load(*l_args: Any, **l_kwargs: Any) -> Any:
                    out_l = orig_load(*l_args, **l_kwargs)
                    if override_std is not None:
                        with torch.no_grad():
                            ppo.actor.distribution.log_std_param.fill_(math.log(float(override_std)))
                    state["frozen_actor"] = copy.deepcopy(ppo.actor.state_dict())
                    return out_l

                def _wrapped_update() -> dict[str, Any]:
                    if not state["lr_initialized"]:
                        state["base_lr"] = float(learning_rate if override_lr else ppo.learning_rate)
                        state["lr_initialized"] = True
                        if state["frozen_actor"] is None:
                            state["frozen_actor"] = copy.deepcopy(ppo.actor.state_dict())

                    if state["warmup_done"] < critic_warmup:
                        ppo.learning_rate = 5e-4
                        losses = orig_update()
                        if state["frozen_actor"] is not None:
                            ppo.actor.load_state_dict(state["frozen_actor"])
                        state["warmup_done"] += 1
                        if state["warmup_done"] >= critic_warmup:
                            ppo.learning_rate = state["base_lr"]
                        losses["critic_warmup"] = 1.0
                        return losses

                    if override_lr:
                        ppo.learning_rate = float(learning_rate)
                    losses = orig_update()
                    if use_bc:
                        step_frac = min(1.0, max(0.0, float(task.progress)))
                        if step_frac < bc_anchor_end:
                            decay = 1.0 - step_frac / bc_anchor_end
                            w_anchor = float(bc_anchor_coef) * decay
                            if state["opt"] is None:
                                state["opt"] = torch.optim.AdamW(
                                    ppo.actor.mlp.parameters(),
                                    lr=float(ppo.learning_rate),
                                    weight_decay=1e-5,
                                )
                            bc_opt = state["opt"]
                            for grp in bc_opt.param_groups:
                                grp["lr"] = float(ppo.learning_rate) * w_anchor
                            n_bc = obs_bc.shape[0]
                            bc_loss_sum = 0.0
                            n_steps = 2
                            for _ in range(n_steps):
                                idx_b = torch.randint(0, n_bc, (min(2048, n_bc),), device=device)
                                ob = obs_bc[idx_b]
                                tg = tgt_bc[idx_b]
                                rw = raw_bc[idx_b]
                                with torch.no_grad():
                                    ob_norm = ppo.actor.obs_normalizer(ob)
                                raw_pred = ppo.actor.mlp(ob_norm)
                                tgt_pred = task.actions(raw_pred, ob)
                                loss_rad = F.smooth_l1_loss(tgt_pred, tg, beta=0.03)
                                loss_raw = F.mse_loss(raw_pred, rw)
                                loss_beak = raw_pred[:, BEAK_AXIS].square().mean()
                                bc_loss = 2.0 * loss_rad + 0.25 * loss_raw + 0.02 * loss_beak
                                bc_opt.zero_grad()
                                bc_loss.backward()
                                torch.nn.utils.clip_grad_norm_(ppo.actor.mlp.parameters(), 0.5)
                                bc_opt.step()
                                bc_loss_sum += float(bc_loss.item())
                            losses["bc_anchor"] = bc_loss_sum / n_steps
                    return losses

                ppo.load = _wrapped_load
                ppo.update = _wrapped_update
                return ppo

            ppo_loop_mod.build_v2_ppo = _build_wrapped
            try:
                return run_ppo_loop(
                    task,
                    task.actions,
                    out,
                    cfg,
                    resume_path=resume,
                    metadata=metadata,
                )
            finally:
                ppo_loop_mod.build_v2_ppo = orig_build

        return run_ppo_loop(
            task,
            task.actions,
            out,
            cfg,
            resume_path=resume,
            metadata=metadata,
        )
    finally:
        world.close()


def _rsync_with_retries(
    session: ColabSession,
    src: str,
    dst: str,
    *,
    timeout: float = 300.0,
    retries: int = 4,
) -> None:
    import subprocess
    import time
    from ..colab.launcher import proxy_free_env

    last_proc = None
    for attempt in range(retries):
        session._respect_ssh_cooldown()
        ssh_transport = " ".join(shlex.quote(a) for a in session.ssh_base_args(force=(attempt > 0)))
        cmd = ["rsync", "-az", "-e", ssh_transport, src, dst]
        proc = subprocess.run(cmd, env=proxy_free_env(), capture_output=True, text=True, timeout=timeout, check=False)
        session._last_ssh_end = time.perf_counter()
        last_proc = proc
        if proc.returncode == 0:
            return
        if attempt + 1 < retries and (proc.returncode == 255 or "429" in (proc.stderr or "")):
            time.sleep(4.0 * (attempt + 1))
        else:
            break
    assert last_proc is not None
    raise RuntimeError(
        f"rsync failed ({last_proc.returncode}) for {src} -> {dst}\n"
        f"STDOUT:\n{last_proc.stdout}\nSTDERR:\n{last_proc.stderr}"
    )


def train_remote_colab(args: argparse.Namespace) -> dict[str, Any]:
    """Provision Colab L4/T4 via ColabSession, sync worktree payload + fixtures, train, and sync artifacts back."""
    import subprocess
    from ..colab.launcher import proxy_free_env

    repo_root = Path(__file__).resolve().parents[4]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    fpath = Path(args.fixtures)
    if not fpath.is_file():
        build_standup_fixture_bank(fpath)

    remote_out = "/content/standup_out"
    remote_fix = "/content/standup_fixtures_v2.npz"

    session = ColabSession(
        worker=str(args.worker_tag),
        tiers=tuple(args.tiers),
        assign_timeout_s=45.0,
        high_mem=bool(args.high_mem),
    )
    try:
        session.start()
        boot = bootstrap_remote_venv(session)
        payload = sync_payload(session, repo_root=repo_root)
        session.run_ssh(f"mkdir -p {shlex.quote(remote_out)}")
        _rsync_with_retries(session, str(fpath.resolve()), f"root@colab:{remote_fix}")

        resume_flag = ""
        if args.resume is not None:
            local_resume = (out_dir / "resume.pt") if str(args.resume) == "auto" else Path(args.resume)
            if local_resume.is_file():
                _rsync_with_retries(session, str(local_resume), f"root@colab:{remote_out}/resume.pt")
                local_jsonl = out_dir / "training.jsonl"
                if local_jsonl.is_file():
                    _rsync_with_retries(session, str(local_jsonl), f"root@colab:{remote_out}/training.jsonl")
                resume_flag = " --resume auto"

        bc_flag = ""
        if args.bc_dataset is not None:
            bc_path = Path(args.bc_dataset)
            if not bc_path.is_file():
                raise FileNotFoundError(f"BC dataset not found: {bc_path}")
            _rsync_with_retries(session, str(bc_path.resolve()), f"root@colab:{remote_out}/bc_dataset.npz")
            bc_flag = (
                f" --bc-dataset {shlex.quote(remote_out + '/bc_dataset.npz')}"
                f" --bc-anchor-coef {float(args.bc_anchor_coef)}"
                f" --bc-anchor-end {float(args.bc_anchor_end)}"
            )

        train_cmd = (
            f"set -euo pipefail\n"
            f"env -u CUDA_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1 "
            f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 "
            f"PYTHONPATH={shlex.quote(payload['remote_pythonpath'])} "
            f"{shlex.quote(REMOTE_PYTHON)} -m experiments.goose_v03_ppo.v2.standup.train "
            f"--num-envs {int(args.num_envs)} --updates {int(args.updates)} --horizon {int(args.horizon)} "
            f"--episode-s {float(args.episode_s)} --action-gain {float(args.action_gain)} --seed {int(args.seed)} "
            f"--init-std {float(args.init_std)} --lr {float(args.lr)} "
            f"--checkpoint-interval {int(args.checkpoint_interval)} --export-interval {int(args.export_interval)} "
            f"--rom-tol-floor {float(args.rom_tol_floor)} "
            f"--fixtures {shlex.quote(remote_fix)} --output {shlex.quote(remote_out)}"
            + (" --no-friction-dr" if args.no_friction_dr else "")
            + resume_flag
            + bc_flag
            + f" > {shlex.quote(remote_out)}/train_stdout.log 2>&1 &\n"
            f"PID=$!\n"
            f"LAST=0\n"
            f"while kill -0 $PID 2>/dev/null; do\n"
            f"  sleep 25\n"
            f"  if [[ -f {shlex.quote(remote_out)}/training.jsonl ]]; then\n"
            f"    CUR=$(wc -l < {shlex.quote(remote_out)}/training.jsonl)\n"
            f"    if (( CUR > LAST )); then\n"
            f"      tail -n 1 {shlex.quote(remote_out)}/training.jsonl\n"
            f"      LAST=$CUR\n"
            f"    fi\n"
            f"  fi\n"
            f"done\n"
            f"set +e\n"
            f"wait $PID\n"
            f"RC=$?\n"
            f"tail -n 40 {shlex.quote(remote_out)}/train_stdout.log || true\n"
            f"exit $RC\n"
        )
        session._respect_ssh_cooldown()
        ssh_cmd = [*session.ssh_base_args(force=True), "root@colab", f"bash -lc {shlex.quote(train_cmd)}"]
        train_err = None
        try:
            proc = subprocess.run(
                ssh_cmd,
                env=proxy_free_env(),
                text=True,
                timeout=args.remote_timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                train_err = RuntimeError(f"Remote training exited {proc.returncode}")
        except Exception as exc:
            train_err = exc
        finally:
            try:
                _rsync_with_retries(session, f"root@colab:{remote_out}/", str(out_dir) + "/")
            except Exception as sync_exc:
                if train_err is None:
                    train_err = sync_exc
        if train_err is not None:
            raise train_err

        return {
            "remote_tier": session.active_tier,
            "bootstrap": boot,
            "output_dir": str(out_dir),
        }
    finally:
        stop_info = session.stop()
        print(json.dumps({"event": "colab_stop", **stop_info}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--updates", type=int, default=800)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--episode-s", type=float, default=10.0)
    parser.add_argument("--action-gain", type=float, default=0.34)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES_PATH)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-friction-dr", action="store_true")
    parser.add_argument("--init-std", type=float, default=0.11)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--export-interval", type=int, default=50)
    parser.add_argument("--rom-tol-floor", type=float, default=0.030)
    parser.add_argument("--bc-dataset", type=Path, default=None)
    parser.add_argument("--bc-anchor-coef", type=float, default=0.35)
    parser.add_argument("--bc-anchor-end", type=float, default=0.55)
    parser.add_argument("--critic-warmup", type=int, default=0)
    parser.add_argument("--override-std", type=float, default=None)
    parser.add_argument("--override-lr", action="store_true")
    parser.add_argument("--colab", action="store_true")
    parser.add_argument("--worker-tag", default="standup")
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--tiers", nargs="+", default=["H100", "G4", "A100", "L4", "T4"])
    parser.add_argument("--remote-timeout-s", type=float, default=2400.0)
    args = parser.parse_args()

    if args.colab:
        res = train_remote_colab(args)
    else:
        res = train_local(
            num_envs=args.num_envs,
            updates=args.updates,
            horizon=args.horizon,
            episode_s=args.episode_s,
            action_gain=args.action_gain,
            seed=args.seed,
            device=args.device,
            output_dir=args.output,
            fixtures_path=args.fixtures,
            resume=args.resume,
            no_friction_dr=args.no_friction_dr,
            init_std=args.init_std,
            learning_rate=args.lr,
            checkpoint_interval=args.checkpoint_interval,
            export_interval=args.export_interval,
            rom_tol_floor=args.rom_tol_floor,
            bc_dataset=args.bc_dataset,
            bc_anchor_coef=args.bc_anchor_coef,
            bc_anchor_end=args.bc_anchor_end,
            critic_warmup=args.critic_warmup,
            override_std=args.override_std,
            override_lr=args.override_lr,
        )
    print(json.dumps(res, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
