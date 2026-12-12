"""Seeded recurrent PPO for the frozen Goose R3 running recipe."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import signal
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .cassie_entries import load_bank
from .cassie_task import ACTIVE_AXES, OBS_WIDTH, CassieRunTask
from .learn import RSL_VERSION, atomic_save
from .plant import digest, source_identity, write_json

NAMES = (
    "reward", "fixed_course_speed_m_s", "relative_gait_reward", "physical_failures",
    "brake_handoffs", "episode_age_ticks", "max_abs_raw",
)


class PhysicalNormalization(nn.Module):
    """Fixed physical scales preserve recurrent state meaning across updates."""

    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, value):
        return ((value - self.mean) / self.scale).clamp(-10., 10.)


def build_ppo(task, history_steps, learning_rate):
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import RNNModel
    from rsl_rl.storage import RolloutStorage

    obs = task.observations()
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    model = dict(hidden_dims=(128,), activation="elu", obs_normalization=False,
                 rnn_type="lstm", rnn_hidden_dim=128, rnn_num_layers=2)
    actor = RNNModel(obs, groups, "actor", len(ACTIVE_AXES),
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": .25}, **model)
    critic = RNNModel(obs, groups, "critic", 1, **model)
    means = [0.] * 60 + [.65, 0., 0., 0., 1.6, .6]
    scales = [1.] * 3 + [4.] * 3 + [1.] * 18 + [8.] * 18 + [1.] * 18 + [.6, .4, 1., 1., .6, .15]
    actor.obs_normalizer = PhysicalNormalization(means, scales)
    critic.obs_normalizer = PhysicalNormalization(means + [0.] * 4 + [.25] * 18,
                                                    scales + [1.] * 4 + [.5] * 18)
    with torch.no_grad():
        torch.nn.init.uniform_(actor.mlp[-1].weight, -.001, .001)
        actor.mlp[-1].bias.zero_()
        critic.mlp[-1].weight.zero_()
        critic.mlp[-1].bias.zero_()
        deviations = actor.distribution.std_param
        deviations.copy_(deviations.new_tensor([.135 if i < 6 else .25 for i in ACTIVE_AXES]))
        deviations.requires_grad_(False)

    memory = RolloutStorage("rl", task.num_envs, history_steps, obs, [len(ACTIVE_AXES)], str(task.dev))
    return PPO(actor, critic, memory, num_learning_epochs=4, num_mini_batches=4,
               clip_param=.2, gamma=.99, lam=.95, learning_rate=learning_rate,
               max_grad_norm=1., optimizer="adam", schedule="fixed", entropy_coef=0.,
               symmetry_cfg=None, device=str(task.dev))


class WrappedActor(nn.Module):
    def __init__(self, actor, actions):
        super().__init__()
        self.policy = actor
        self.actions = actions

    def forward(self, obs, h_in, c_in):
        raw, h_out, c_out = self.policy(obs, h_in, c_in)
        return self.actions(raw, obs), h_out, c_out


def publish(path, ppo, task):
    """Check numerical recurrent output and state before publishing one ONNX."""
    import copy
    import onnxruntime as ort

    path = Path(path)
    model = WrappedActor(ppo.actor.as_onnx(verbose=False).cpu(),
                         copy.deepcopy(task.actions).cpu()).eval()
    obs_rows = task.observations()["actor"][:8].detach().cpu().clone()
    hidden = torch.zeros(2, 1, 128)
    inputs = ("obs", "h_in", "c_in")
    outputs = ("targets", "h_out", "c_out")
    stream = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(model, (obs_rows[:1], hidden, hidden), stream,
                          input_names=list(inputs), output_names=list(outputs),
                          opset_version=17, dynamo=False)
    packed = stream.getvalue()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(packed, options, providers=["CPUExecutionProvider"])
    host_h, host_c = hidden, hidden
    onnx_h, onnx_c = hidden.numpy(), hidden.numpy()
    error = np.zeros(3)
    with torch.inference_mode():
        for i in range(96):
            obs = obs_rows[i % len(obs_rows):i % len(obs_rows) + 1]
            targets, host_h, host_c = model(obs, host_h, host_c)
            targets_onnx, onnx_h, onnx_c = session.run(list(outputs), dict(
                zip(inputs, (obs.numpy(), onnx_h, onnx_c))))
            observed = (targets_onnx, onnx_h, onnx_c)
            expected = (targets.numpy(), host_h.numpy(), host_c.numpy())
            error = np.maximum(error, [np.max(np.abs(a - b)) for a, b in zip(observed, expected)])
    if not np.isfinite(error).all() or error.max() > 2e-5:
        raise RuntimeError(f"ONNX recurrent parity failure: {error.tolist()}")
    temporary = path.with_suffix(".onnx.tmp")
    with temporary.open("wb") as file:
        file.write(packed)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    return {"actor": str(path.resolve()), "sha256": digest(path), "parity_targets_h_c": error.tolist(),
            "interface": "[1,66] + [2,1,128] twice -> absolute [1,18] + updated h/c",
            "observation_count": OBS_WIDTH}


def _hidden(module):
    state = module.get_hidden_state()
    return None if state is None else tuple(v.clone() for v in state)


def checkpoint(path, identity, update, task, ppo):
    atomic_save({
        "identity": identity, "update": update, "task": task.snapshot(), "ppo": ppo.save(),
        "actor_hidden": _hidden(ppo.actor), "critic_hidden": _hidden(ppo.critic),
        "rng_state": torch.random.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if task.dev.type == "cuda" else None,
    }, path)


def resume(path, identity, task, ppo):
    state = torch.load(path, map_location=task.dev, weights_only=False)
    if state["identity"] != identity:
        raise ValueError("Checkpoint does not match run configuration or original model")
    ppo.load(state["ppo"], load_cfg=None, strict=True)
    task.restore(state["task"])
    ppo.actor.reset(hidden_state=state["actor_hidden"])
    ppo.critic.reset(hidden_state=state["critic_hidden"])
    torch.random.set_rng_state(state["rng_state"].cpu())
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    return state["update"]


def log_row(path, row):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()


def train(args):
    from importlib.metadata import version

    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError("The validated recurrent RSL-RL runtime is required")
    if args.device.startswith("cuda") and "CUDA_VISIBLE_DEVICES" in os.environ:
        raise ValueError("Unset CUDA_VISIBLE_DEVICES before the GPU job")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    world = None
    if args.stage == "flat":
        from .cassie_gpu import CassieGPUWorld

        world = CassieGPUWorld(args.worlds, device=args.device, nconmax=96, njmax=512)
    else:
        from .cassie_cpu import CassieCPUWorld

        world = CassieCPUWorld(args.worlds, device=args.device, workers=args.workers)

    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        bank = load_bank(args.entries)
        learning_rate = 1e-4 if args.stage == "flat" else 5e-5
        output = args.output
        output.mkdir(parents=True, exist_ok=True)
        identity = {"schema": "goose_v03r3_cassie_ppo_v1", "stage": args.stage, "seed": args.seed,
                    "worlds": args.worlds, "history_steps": args.horizon,
                    "cases": sorted({(mass, hot, scene) for mass, hot, scene in world.cases}),
                    "physics": {mass: source_identity(mass)["robot.xml"] for mass in ("light", "heavy")},
                    "rsl_rl": RSL_VERSION, "observation_count": OBS_WIDTH, "learning_rate": learning_rate,
                    "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in (
                        "cassie_train.py", "cassie_task.py", "cassie_entries.py",
                        "cassie_gpu.py" if args.stage == "flat" else "cassie_cpu.py",
                    )}}
        manifest = output / "training_config.json"
        if manifest.exists() and not args.resume:
            raise ValueError(f"Use --resume for the existing training path {output}")
        if not manifest.exists():
            write_json(manifest, identity)
        task = CassieRunTask(world, bank, args.seed, 1 if args.stage == "flat" else 251)
        ppo = build_ppo(task, args.horizon, learning_rate)
        last = 0
        pending = output / "resume.pt"
        if args.resume:
            last = resume(pending, identity, task, ppo)
        elif args.initialize:
            parent = torch.load(args.initialize, map_location="cpu", weights_only=False)
            if parent["identity"]["stage"] != "flat" or parent["identity"]["seed"] != args.seed:
                raise ValueError("Terrain initialization requires the completed flat run from the same seed")
            ppo.actor.load_state_dict(parent["ppo"]["actor_state_dict"])
            ppo.critic.load_state_dict(parent["ppo"]["critic_state_dict"])
            ppo.optimizer.load_state_dict(parent["ppo"]["optimizer_state_dict"])
            for group in ppo.optimizer.param_groups:
                group["lr"] = learning_rate

        obs = task.observations()
        print(f"START {args.stage} seed={args.seed} worlds={args.worlds} update={last}/{args.updates}", flush=True)
        for update in range(last + 1, args.updates + 1):
            begin = perf_counter()
            task.update = update if args.stage == "flat" else 1500 + update
            summaries = []
            with torch.no_grad():
                for _ in range(args.horizon):
                    raw = ppo.act(obs)
                    obs, reward, done, stats = task.step(raw, obs)
                    ppo.process_env_step(obs, reward, done, {})
                    summaries.append(stats)
                ppo.compute_returns(obs)
            sample_seconds = perf_counter() - begin
            losses = ppo.update()
            elapsed = perf_counter() - begin
            stats = torch.stack(summaries).mean(0).cpu().tolist()
            row = dict(zip(NAMES, stats))
            # Rate values are means, event counts cover this entire rollout.
            for name in ("physical_failures", "brake_handoffs"):
                row[name] = round(row[name] * args.horizon)
            transitions = args.horizon * args.worlds
            row.update(update=update, stage=args.stage, total_control_steps=update * transitions,
                       wall_seconds=elapsed, sample_seconds=sample_seconds,
                       control_steps_per_second=transitions / elapsed, losses=losses)
            log_row(output / "training.jsonl", row)
            if update == 1 or update % 5 == 0 or update == args.updates:
                print(f"UPDATE {args.stage} {update}/{args.updates} {transitions / elapsed:.0f} steps/s "
                      f"v={row['fixed_course_speed_m_s']:.3f} fall={row['physical_failures']} "
                      f"handoff={row['brake_handoffs']}", flush=True)
            if update % 25 == 0 or stop or update == args.updates:
                checkpoint(pending, identity, update, task, ppo)
                pub = publish(output / f"actor_{update:05d}.onnx", ppo, task)
                write_json(output / f"policy_{update:05d}.json", {**pub, **row})
                print(f"ACTOR {pub['actor']}", flush=True)
            if stop:
                return 130
        write_json(output / "complete.json", {"stage": args.stage, "seed": args.seed,
                   "updates": args.updates, "control_steps": args.updates * args.worlds * args.horizon,
                   "checkpoint": str(pending.resolve()), "actor": str((output / f"actor_{args.updates:05d}.onnx").resolve())})
        return 0
    finally:
        if world is not None:
            world.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("flat", "terrain"))
    parser.add_argument("--entries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(17, 29), default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--worlds", type=int)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initialize", type=Path)
    args = parser.parse_args()
    flat = args.stage == "flat"
    args.worlds = args.worlds if args.worlds is not None else (2048 if flat else 128)
    args.updates = args.updates if args.updates is not None else (1500 if flat else 512)
    if args.worlds < 4 or args.worlds % 4 or args.updates < 1 or args.horizon < 1:
        parser.error("Expected complete four-corner batches and a positive run budget")
    if args.initialize and (flat or args.resume):
        parser.error("Only initialize a new terrain run")
    if not flat and not (args.resume or args.initialize or args.device == "cpu"):
        parser.error("Terrain training requires this seed's flat checkpoint")
    raise SystemExit(train(args))


if __name__ == "__main__":
    main()
