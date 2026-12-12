"""Train a fresh synchronous forward-hop actor on the original R3 drive."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
from importlib.metadata import version
import json
import math
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .fast_campaign import GPU_LOCK
from .hop_task import CMD, OBS, TICKS, HopTask
from .learn import RSL_VERSION, atomic_save
from .plant import ARTIFACTS, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, source_identity, write_json

DEFAULT = ARTIFACTS / "goose_v03r3_hop_20261203" / "ppo"
SCHEMA = "goose-v03r3-synchronous-hop-ppo-v1"
METRICS = ("reward_sum", "moving_ticks", "moving_forward_sum_m_s", "bilateral_land_ticks",
           "takeoff_ticks", "bad_land_ticks", "unsafe_ticks", "episode_completions",
           "repeat_and_settled_episodes")


class NativeCPU:
    """Small native CPU batch for startup and export checks."""

    def __init__(self, num_envs):
        from .evaluate import RawTrace
        from .gait_exact_sensor import ExactContactSensor
        from .plant import NativeWorld

        self.device = torch.device("cpu")
        self.num_envs = num_envs
        self.cases = tuple((mass, hot, "flat") for mass in ("light", "heavy")
                           for hot in (False, True) for _ in range(num_envs // 4))
        self.worlds = [NativeWorld(mass, hot) for mass, hot, _ in self.cases]
        self.raw = [RawTrace(world) for world in self.worlds]
        self.exact = [ExactContactSensor(world) for world in self.worlds]
        self.spec = self.worlds[0].spec
        self.masses = self._tensor([world.spec.mass for world in self.worlds])
        self.invalid = torch.zeros(num_envs, dtype=torch.bool)
        self._read()

    @staticmethod
    def _tensor(rows):
        return torch.as_tensor(np.asarray(rows), dtype=torch.float32)

    def _read(self):
        self.qpos = self._tensor([world.data.qpos for world in self.worlds])
        self.qvel = self._tensor([world.data.qvel for world in self.worlds])
        self.torso_com = self._tensor([world.data.body("torso").subtree_com for world in self.worlds])
        self.torso_rot = self._tensor([world.data.body("torso").xmat.reshape(3, 3) for world in self.worlds])

    def reset(self, mask, qpos):
        for i in mask.nonzero().flatten().tolist():
            self.worlds[i].reset(qpos=qpos[i].numpy(), hot=self.cases[i][1])
            self.invalid[i] = False
        self._read()

    def advance(self, targets):
        fields = {name: [] for name in ("foot_load", "clearance", "slip_speed", "rom_excess",
                                      "forbidden", "self_pen")}
        lo, hi = self.spec.hard_ranges.T
        for index, (world, trace, exact) in enumerate(zip(self.worlds, self.raw, self.exact, strict=True)):
            trace.rows.clear()
            exact.begin(world)

            def observe(w, before, record):
                trace(w, before, record)
                exact(w, before, record)

            world.step(targets[index].numpy(), observe)
            world.forward()
            a = trace.arrays()
            q = a["qpos"][:, self.spec.qpos_adr]
            fields["rom_excess"].append(np.maximum(np.maximum(lo - q, q - hi), 0.).max(1))
            fields["foot_load"].append(a["foot_force"])
            fields["clearance"].append(a["clearance"])
            fields["slip_speed"].append(np.array([s.tangential_speed_m_s for s in exact.solves]).reshape(SUBSTEPS, 2))
            fields["forbidden"].append(a["forbidden_force"])
            fields["self_pen"].append(a["self_penetration"])
            self.invalid[index] = not (np.isfinite(q).all() and np.isfinite(a["qvel"]).all())
        for name, value in fields.items():
            setattr(self, name, self._tensor(value))
        self._read()

    def snapshot(self):
        return [world.snapshot() for world in self.worlds]

    def restore(self, state):
        for world, snapshot in zip(self.worlds, state, strict=True):
            world.restore(snapshot)
        self.invalid.zero_()
        self._read()

    def close(self):
        pass


def build_ppo(task, horizon):
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"RSL-RL {RSL_VERSION} required")
    obs = task.observe()
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    actor = MLPModel(obs, groups, "actor", TICKS, hidden_dims=(128, 128), activation="elu",
                     obs_normalization=True, distribution_cfg={"class_name": "GaussianDistribution",
                         "init_std": .26, "std_type": "log", "std_range": (.06, .55)})
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(192, 128), activation="elu",
                      obs_normalization=True)
    last = [layer for layer in actor.mlp.modules() if isinstance(layer, nn.Linear)][-1]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    storage = RolloutStorage("rl", task.world.num_envs, horizon, obs, (TICKS,), str(task.dev))
    return PPO(actor, critic, storage, device=str(task.dev), num_learning_epochs=4, num_mini_batches=4,
               clip_param=.2, gamma=.995, lam=.95, desired_kl=.015, entropy_coef=.002,
               max_grad_norm=1., learning_rate=3e-4, schedule="adaptive")


class ExportedActor(nn.Module):
    def __init__(self, task, ppo):
        super().__init__()
        self.raw = deepcopy(ppo.actor.as_jit()).cpu().eval()
        self.target = deepcopy(task.targets).cpu().eval()

    def forward(self, input1, input2):
        return self.target(input1, input2, self.raw(torch.cat((input1, input2), dim=1)))


def publish(args, task, ppo, identity, update, metrics):
    import onnx
    import onnxruntime as ort

    artifact = f"{update:05d}"
    actor = args.output / f"actor_{artifact}.onnx"
    checkpoint = args.output / f"update_{artifact}.pt"
    receipt = args.output / f"policy_{artifact}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    network = ExportedActor(task, ppo).eval()
    observed = task.observe()["actor"].detach().cpu()[:64]
    # Exercise phases beyond the actual rollout rows (including the initial stand).
    prop = observed[:, :OBS].repeat(2, 1)
    phase = torch.linspace(0., math.tau, len(observed))
    command = torch.cat((observed[:, OBS:], torch.stack((torch.full_like(phase, args.command_mps),
                                                        phase.sin(), phase.cos()), dim=1)))
    with TemporaryDirectory(prefix=".publish-", dir=args.output) as tmp:
        path = Path(tmp) / actor.name
        with torch.inference_mode():
            torch.onnx.export(network, (prop, command), path, input_names=["input1", "input2"],
                              output_names=["targets"], opset_version=17, dynamo=False,
                              dynamic_axes={name: {0: "N"} for name in ("input1", "input2", "targets")})
            reference = network(prop, command).numpy()
        model = onnx.load(path)
        onnx.helper.set_model_props(model, {
            "hop_clock_hz": str(1. / args.period), "hop_command_mps": str(args.command_mps),
            "hop_clock_initial_phase_rad": "0", "policy_dt_s": str(POLICY_DT),
            "joint_order": json.dumps(task.world.spec.names), "output_unit": "absolute radians",
            "training_update": str(update),
        })
        onnx.checker.check_model(model)
        onnx.save(model, path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        runtime = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        actual = runtime.run(None, {"input1": prop.numpy(), "input2": command.numpy()})[0]
        parity = float(np.max(np.abs(reference - actual)))
        if not np.isfinite(parity) or parity > 2.e-5:
            raise RuntimeError(f"CPU ONNX target parity failed: {parity:g} rad")
        path.replace(actor)
    atomic_save({"identity": identity, "update": update, "task": task.snapshot(), "ppo": ppo.save(),
                 "lr": ppo.learning_rate, "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state(task.dev) if task.dev.type == "cuda" else None},
                checkpoint)
    write_json(receipt, {"identity": identity, "update": update, "actor": actor.name,
                        "actor_sha256": digest(actor), "checkpoint": checkpoint.name,
                        "checkpoint_sha256": digest(checkpoint), "onnx_max_error_rad": parity,
                        "metrics": metrics, "scope": "training candidate"})
    print(f"EVENT hop_publication {update} {actor}", flush=True)


def restore(args, task, ppo, identity):
    path = args.resume
    if path is None:
        if any(args.output.glob("policy_*.json")):
            raise FileExistsError("Choose a fresh output directory or pass --resume")
        return 0
    if path == "auto":
        for receipt in sorted(args.output.glob("policy_*.json"), reverse=True):
            manifest = json.loads(receipt.read_text())
            path = args.output / manifest["checkpoint"]
            if path.is_file() and digest(path) == manifest["checkpoint_sha256"]:
                break
        else:
            raise FileNotFoundError("No complete hop checkpoint receipt")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["identity"] != identity:
        raise ValueError("Resume requires the same plant, batch, period, command, seed and rollout horizon")
    if max((int(item.stem.split("_")[-1]) for item in args.output.glob("policy_*.json")),
           default=0) > saved["update"]:
        raise ValueError("The output already contains a later publication")
    task.restore(saved["task"])
    ppo.load(saved["ppo"], load_cfg=None, strict=True)
    ppo.learning_rate = saved["lr"]
    torch.set_rng_state(saved["torch_rng"])
    if task.dev.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], task.dev)
    return saved["update"]


@torch.no_grad()
def collect(ppo, task, horizon):
    obs = task.observe()
    counters = torch.zeros(len(METRICS), device=task.dev)
    for _ in range(horizon):
        raw = ppo.act(obs)
        obs, reward, done, stats = task.step(obs, raw)
        ppo.process_env_step(obs, reward, done, {})
        counters += stats
    ppo.compute_returns(obs)
    return counters


def run(args, stopped):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        lock = resources.enter_context((args.output / ".hop.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.device == "cpu":
            torch.set_num_threads(1)
            world = NativeCPU(args.worlds)
        else:
            lock = resources.enter_context(args.gpu_lock.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"GPU already in use by another campaign ({args.gpu_lock})") from error
            from .fast_world import FastWorld

            world = FastWorld(args.worlds, device=args.device, grouped=args.grouped,
                              nconmax=args.nconmax, njmax=args.njmax)
        resources.callback(world.close)
        sources = {mass: source_identity(mass) for mass in ("light", "heavy")}
        identity = {"schema": SCHEMA, "device": str(world.device), "seed": args.seed,
                    "period": args.period, "command_mps": args.command_mps, "worlds": args.worlds,
                    "horizon": args.horizon, "grouped": args.grouped, "nconmax": args.nconmax,
                    "njmax": args.njmax, "native_source": sources, "scene": "flat",
                    "physics_dt_s": PHYSICS_DT, "policy_dt_s": POLICY_DT}
        torch.manual_seed(args.seed)
        task = HopTask(world, args.period, args.command_mps, args.seed)
        ppo = build_ppo(task, args.horizon)
        previous = restore(args, task, ppo, identity)
        if args.resume is None:
            publish(args, task, ppo, identity, 0, {})
        print(f"EVENT hop_start {args.worlds} worlds at {world.device}, from update {previous}", flush=True)
        for update in range(previous + 1, args.updates + 1):
            start = perf_counter()
            stats = collect(ppo, task, args.horizon)
            losses = ppo.update()
            values = stats.cpu().tolist()
            elapsed = perf_counter() - start
            row = dict(zip(METRICS, values, strict=True))
            row.update(update=update, losses=losses,
                       control_steps_per_second=args.worlds * args.horizon / elapsed,
                       active_speed_m_s=row["moving_forward_sum_m_s"] / max(row["moving_ticks"], 1))
            line = json.dumps(row, allow_nan=False)
            with (args.output / "training.jsonl").open("a") as journal:
                journal.write(line + "\n")
            print(line, flush=True)
            ending = stopped()
            if update in (1, args.updates) or update % args.export_every == 0 or ending:
                publish(args, task, ppo, identity, update, row)
            if ending:
                break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", choices=("cpu", "cuda", "cuda:0"))
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--period", type=float, default=.72)
    parser.add_argument("--command-mps", type=float, default=.30)
    parser.add_argument("--export-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--resume", nargs="?", const="auto")
    parser.add_argument("--gpu-lock", type=Path, default=GPU_LOCK)
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--nconmax", type=int, default=64)
    parser.add_argument("--njmax", type=int, default=320)
    args = parser.parse_args(argv)
    if args.worlds < 4 or args.worlds % 4 or min(args.horizon, args.export_every, args.nconmax, args.njmax) < 1:
        parser.error("Require a positive multiple of four worlds and positive horizon, export interval and capacities")
    if not (args.updates >= 0 and .24 <= args.period <= 2. and .05 <= args.command_mps <= .65):
        parser.error("Require nonnegative updates, period in [.24, 2] s and speed in [.05, .65] m/s")
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    run(args, lambda: stop)


if __name__ == "__main__":
    main()
