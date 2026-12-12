"""Train a small symmetric active-hop residual over a qualified CEM and stop pair."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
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
from .hop_population import read_params
from .hop_stop import StopActor
from .hop_task import HopTask, OBS
from .hop_train import NativeCPU
from .learn import atomic_save
from .plant import ARTIFACTS, POLICY_DT, digest, source_identity, write_json

ROOT = ARTIFACTS / "goose_v03r3_hop_20261203"
MOTION = ROOT / "search6/legal_018.json"
SETTLE = ROOT / "stop_robust_c6/settle.json"
REFERENCE = ROOT / "stop_robust_c6/actor.onnx"
SCALE = (.030, .045, .040, .012)
SCHEMA = "goose-v03r3-hop-symmetric-residual-v1"
STAT_NAMES = ("reward_sum", "moving_ticks", "moving_forward_sum_m_s", "takeoffs",
              "bilateral_landings", "repeated_landings", "unsafe_ticks", "strict_rom_ticks",
              "quiet_stop_ticks", "settled_episodes", "episode_completions")


class ResidualTarget(nn.Module):
    def __init__(self, spec, motion, settle):
        super().__init__()
        self.baseline = StopActor(spec, motion, settle)
        transform = torch.zeros(4, len(spec.names))
        for i, axis in enumerate(("hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")):
            transform[i, spec.names.index("right_" + axis)] = SCALE[i]
            transform[i, spec.names.index("left_" + axis)] = SCALE[i] if i == 3 else -SCALE[i]
        self.register_buffer("transform", transform)

    def forward(self, input1, input2, raw):
        base = self.baseline(input1, input2)
        lower = self.baseline.motion.pattern.lower
        upper = self.baseline.motion.pattern.upper
        # Scale both feet together at a limit rather than severing their symmetry.
        offset = raw.tanh() @ self.transform
        margin = torch.where(offset > 0., upper - base, base - lower)
        ratio = torch.where(offset != 0., margin / offset.abs().clamp_min(1.e-12), 1.)
        corrected = base + offset * ratio.amin(1, keepdim=True).clamp(0., 1.)
        return torch.where(input2[:, :1] > 0., corrected, base)


class Task(HopTask):
    def __init__(self, world, args, motion, settle):
        self.start_ticks = round(2. / POLICY_DT)
        self.move_ticks = round(args.move_seconds / POLICY_DT)
        self.stop_ticks = round(args.stop_seconds / POLICY_DT)
        self.final_tick = self.start_ticks + self.move_ticks + self.stop_ticks
        super().__init__(world, float(motion[0]), args.command_mps, args.seed)
        self.action = ResidualTarget(world.spec, motion, settle).to(self.dev)
        self.stop_quiet = torch.zeros_like(self.age)
        self.stop_anchor = torch.zeros_like(self.heading)

    def reset(self, mask):
        if not bool(mask.any()):
            return
        super().reset(mask)
        self.start[mask] = self.start_ticks
        self.stop[mask] = self.start_ticks + self.move_ticks
        self.speed[mask] = self.command_mps
        if hasattr(self, "stop_quiet"):
            self.stop_quiet[mask] = 0
            self.stop_anchor[mask] = 0.

    @torch.no_grad()
    def warmup(self):
        """Reach the standard standing handoff before the first learner update."""
        for _ in range(self.start_ticks):
            obs = self.observe()
            previous = self.action.baseline(obs["actor"][:, :OBS], obs["actor"][:, OBS:])
            self.world.advance(previous)
            self.last_target.copy_(previous)
            self.age += 1
        valid = (~self.world.invalid & (self.world.torso_rot[:, 2, 2] > .95)
                 & (self.world.rom_excess.amax(1) <= .001))
        if not bool(valid.all()):
            raise RuntimeError("At least one native world failed the standing handoff")

    def step(self, obs, raw):
        world = self.world
        actor = obs["actor"]
        cmd = actor[:, OBS:]
        moving = cmd[:, 0] > 0.
        target = self.action(actor[:, :OBS], cmd, raw.nan_to_num(0., 0., 0.))
        target_change = (target - self.last_target).square().mean(1)
        self.last_target = target
        world.advance(target)
        force = world.foot_load.nan_to_num(0., 0., 0.).clamp_min(0.)
        clearance = world.clearance.nan_to_num(0., 0., 0.)
        velocity = world.qvel.nan_to_num(0., 0., 0.)
        forward = (velocity[:, :2] * self.heading).sum(1)
        lateral = velocity[:, 1] * self.heading[:, 0] - velocity[:, 0] * self.heading[:, 1]
        heading = (world.torso_rot[:, :2, 0] * self.heading).sum(1)
        up = world.torso_rot[:, 2, 2]
        landed, launch, flight, bad_land = self._contact_events(force, clearance, moving, forward)
        impact = (force.sum(2).amax(1) / self.weight - 2.2).clamp(0., 6.)
        bilateral = (force > 5.).all(2)
        slip = (world.slip_speed.nan_to_num(0., 0., 0.) * force).sum((1, 2))
        slip /= force.sum((1, 2)).clamp_min(1.)
        one_foot = ((force > 5.).sum(2) == 1).float().mean(1)
        rom = world.rom_excess.amax(1)
        forbidden = world.forbidden.amax(1)
        self_pen = world.self_pen.amin(1)
        strict_rom = rom > .001
        healthy = (~world.invalid & raw.isfinite().all(1) & up.isfinite() & (up > .70)
                   & (world.torso_com[:, 2] > .17) & (rom <= .012)
                   & (forbidden <= .5) & (self_pen >= -.002))
        speed = velocity[:, :2].norm(dim=1)
        stopping = self.age >= self.stop
        near_end = self.age >= self.final_tick - round(1. / POLICY_DT)
        xy = world.torso_com[:, :2]
        anchor = self.age == self.final_tick - round(1. / POLICY_DT)
        self.stop_anchor = torch.where(anchor[:, None], xy, self.stop_anchor)
        settled_tick = near_end & (speed < .04) & (up > .90) & bilateral.all(1)
        self.stop_quiet = torch.where(settled_tick, self.stop_quiet + 1, 0)
        settled = (self.stop_quiet >= round(.75 / POLICY_DT)) & ((xy - self.stop_anchor).norm(dim=1) < .05)

        # Per-solve positive flight motion and validated bilateral landing drive the
        # main learning signal. Forward progress on the ground is intentionally small.
        moving_reward = (.50 * forward.clamp(-.35, .65) + 6. * flight / 4.
                         + .45 * launch - .35 * one_foot - .65 * slip - .40 * impact.square())
        settled_reward = .60 * bilateral.float().mean(1) - 4. * speed.square()
        reward = POLICY_DT * (torch.where(moving, moving_reward, settled_reward * stopping)
                              - 4. * lateral.square() - 4. * (1. - heading) - 2. * (1. - up)
                              - 120. * (rom - .001).clamp_min(0.) - 1.2 * target_change)
        repeat = (landed > 0.) & (self.flight_count >= 2)
        reward += (.52 + .16 * repeat.float()) * landed - .12 * bad_land
        self.age += 1
        next_moving = moving & (self.age < self.stop)
        self.phase = torch.where(next_moving, (self.phase + self.increment).remainder(math.tau), 0.)
        complete = self.age >= self.final_tick
        reward = torch.where(healthy, reward + .70 * (complete & settled), -2.)
        done = ~healthy | complete
        stats = torch.stack((reward.sum(), moving.sum(), torch.where(moving, forward, 0.).sum(),
                             (launch > 0.).sum(), (landed > 0.).sum(), repeat.sum(), (~healthy).sum(),
                             strict_rom.sum(), settled_tick.sum(), (complete & settled & healthy).sum(), complete.sum()))
        self.reset(done)
        return self.observe(), reward, done, stats

    def snapshot(self):
        state = super().snapshot()
        state["states"].update(stop_quiet=self.stop_quiet.clone(), stop_anchor=self.stop_anchor.clone())
        return state


def build(task, horizon):
    from importlib.metadata import version

    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    from .learn import RSL_VERSION

    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"RSL-RL {RSL_VERSION} required")
    obs = task.observe()
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    actor = MLPModel(obs, groups, "actor", 4, hidden_dims=(96, 64), activation="elu",
                     obs_normalization=True, distribution_cfg={"class_name": "GaussianDistribution",
                         "init_std": .20, "std_type": "log", "std_range": (.035, .32)})
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(128, 96), activation="elu",
                      obs_normalization=True)
    final = [module for module in actor.mlp.modules() if isinstance(module, nn.Linear)][-1]
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)
    storage = RolloutStorage("rl", task.world.num_envs, horizon, obs, (4,), str(task.dev))
    return PPO(actor, critic, storage, device=str(task.dev), num_learning_epochs=3, num_mini_batches=4,
               clip_param=.12, gamma=.997, lam=.96, desired_kl=.007, entropy_coef=.0004,
               max_grad_norm=.7, learning_rate=6.e-5, schedule="fixed")


class Exported(nn.Module):
    def __init__(self, task, ppo):
        super().__init__()
        self.action = deepcopy(task.action).cpu()
        self.raw = deepcopy(ppo.actor.as_jit()).cpu()

    def forward(self, input1, input2):
        return self.action(input1, input2, self.raw(torch.cat((input1, input2), dim=1)))


def publish(args, task, ppo, identity, update, metrics):
    import onnx
    import onnxruntime as ort

    artifact = f"{update:05d}"
    actor = args.output / f"actor_{artifact}.onnx"
    checkpoint = args.output / f"update_{artifact}.pt"
    receipt = args.output / f"policy_{artifact}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    network = Exported(task, ppo).eval()
    rng = np.random.default_rng(17)
    prop = rng.normal(0., .50, (384, OBS)).astype("f")
    prop[:, 2] = rng.uniform(.74, 1., len(prop))
    phase = rng.uniform(0., math.tau, len(prop) // 2)
    command = np.zeros((len(prop), 3), np.float32)
    command[:len(phase), 0] = args.command_mps
    command[:len(phase), 1:] = np.stack((np.sin(phase), np.cos(phase)), 1)
    command[len(phase):, 2] = 1.
    feed = {"input1": prop, "input2": command}
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    with TemporaryDirectory(prefix=".hop-residual-", dir=args.output) as staging:
        path = Path(staging) / actor.name
        tensors = tuple(torch.from_numpy(value) for value in feed.values())
        with torch.inference_mode():
            expected = network(*tensors).numpy()
            baseline = network.action.baseline(*tensors).numpy()
            unchanged = slice(None) if update == 0 else slice(len(phase), None)
            np.testing.assert_array_equal(expected[unchanged], baseline[unchanged])
            torch.onnx.export(network, tensors, path, input_names=list(feed), output_names=["targets"],
                              opset_version=17, dynamo=False,
                              dynamic_axes={name: {0: "N"} for name in (*feed, "targets")})
        model = onnx.load(path)
        onnx.helper.set_model_props(model, {
            "hop_clock_hz": str(1. / task.period), "hop_command_mps": str(args.command_mps),
            "hop_clock_initial_phase_rad": "0", "policy_dt_s": str(POLICY_DT),
            "joint_order": json.dumps(task.world.spec.names), "output_unit": "absolute radians",
            "source_motion_sha256": identity["motion_sha256"], "source_stop_sha256": identity["settle_sha256"],
            "training_update": str(update), "residual_abs_limit_rad": json.dumps(SCALE),
        })
        onnx.checker.check_model(model)
        onnx.save(model, path)
        runtime = ort.InferenceSession(str(path), options, providers=providers)
        actual = runtime.run(None, feed)[0]
        parity = float(np.max(np.abs(expected - actual)))
        unchanged_parity = float(np.max(np.abs(actual[unchanged] - baseline[unchanged])))
        source_parity = None
        if args.reference is not None:
            source = ort.InferenceSession(str(args.reference), options, providers=providers)
            source_output = source.run(None, feed)[0]
            source_parity = float(np.max(np.abs(source_output[unchanged] - actual[unchanged])))
        if not (parity <= 1.e-5 and unchanged_parity <= 1.e-5
                and (source_parity is None or source_parity <= 1.e-5)):
            raise RuntimeError("Residual ONNX parity check failed")
        path.replace(actor)
    atomic_save({"identity": identity, "update": update, "task": task.snapshot(), "ppo": ppo.save(),
                 "rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state(task.dev) if task.dev.type == "cuda" else None},
                checkpoint)
    row = {**identity, "update": update, "actor": actor.name, "actor_sha256": digest(actor),
           "checkpoint": checkpoint.name, "checkpoint_sha256": digest(checkpoint),
           "pytorch_frozen_output_exact": True, "onnx_max_error_rad": parity,
           "onnx_frozen_max_error_rad": unchanged_parity, "source_onnx_frozen_max_error_rad": source_parity,
           "metrics": metrics, "scope": "training candidate"}
    write_json(receipt, row)
    print(f"EVENT hop_residual_publication {update} {actor} "
          f"torch_frozen_exact=true source_onnx_max_rad={source_parity}", flush=True)


@torch.no_grad()
def collect(task, ppo, horizon):
    obs = task.observe()
    counters = torch.zeros(len(STAT_NAMES), device=task.dev)
    for _ in range(horizon):
        raw = ppo.act(obs)
        obs, reward, done, stats = task.step(obs, raw)
        ppo.process_env_step(obs, reward, done, {})
        counters += stats
    ppo.compute_returns(obs)
    return counters


def run(args, stopped):
    settle_data = json.loads(args.settle.read_text())
    motion_sha = digest(args.motion)
    if settle_data.get("motion_sha256") != motion_sha:
        raise ValueError("Stop parameters were not verified against the supplied hop motion policy")
    motion = read_params(args.motion)
    settle = np.asarray(settle_data["params"], dtype=np.float64)
    if settle.shape != (12,) or not np.isfinite(settle).all():
        raise ValueError("Expected twelve finite stop parameters")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with ExitStack() as resources:
        locks = [args.output / ".residual.lock"]
        if args.device != "cpu":
            locks.insert(0, GPU_LOCK)
        for path in locks:
            lock = resources.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another job holds {path}") from error
        if args.device == "cpu":
            world = NativeCPU(args.worlds)
        else:
            from .fast_world import FastWorld

            world = FastWorld(args.worlds, device=args.device)
        resources.callback(world.close)
        identity = {"schema": SCHEMA, "device": str(world.device), "seed": args.seed,
                    "worlds": args.worlds, "horizon": args.horizon, "move_seconds": args.move_seconds,
                    "stop_seconds": args.stop_seconds, "motion_sha256": motion_sha,
                    "settle_sha256": digest(args.settle), "reference_sha256": digest(args.reference)
                    if args.reference is not None else None,
                    "native_source": {mass: source_identity(mass) for mass in ("light", "heavy")},
                    "command_mps": args.command_mps, "period": float(motion[0]),
                    "residual_abs_limit_rad": list(SCALE)}
        torch.manual_seed(args.seed)
        task = Task(world, args, motion, settle)
        ppo = build(task, args.horizon)
        receipts = sorted(args.output.glob("policy_*.json"))
        previous = 0
        if args.resume:
            if not receipts:
                raise FileNotFoundError("No residual checkpoint publication")
            publication = json.loads(receipts[-1].read_text())
            path = args.output / publication["checkpoint"]
            if digest(path) != publication["checkpoint_sha256"]:
                raise ValueError("Invalid residual checkpoint receipt")
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["identity"] != identity:
                raise ValueError("Resume requires the original plant, model pair, horizon and command schedule")
            task.restore(saved["task"])
            ppo.load(saved["ppo"], load_cfg=None, strict=True)
            torch.set_rng_state(saved["rng"])
            if task.dev.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"], task.dev)
            previous = saved["update"]
        else:
            if receipts:
                raise FileExistsError("Choose a fresh output directory or pass --resume")
            task.warmup()
            publish(args, task, ppo, identity, 0, {})
        for update in range(previous + 1, args.updates + 1):
            start = perf_counter()
            counters = collect(task, ppo, args.horizon)
            losses = ppo.update()
            row = dict(zip(STAT_NAMES, counters.cpu().tolist(), strict=True))
            row.update(update=update, losses=losses,
                       control_steps_per_second=args.worlds * args.horizon / (perf_counter() - start),
                       moving_speed_m_s=row["moving_forward_sum_m_s"] / max(row["moving_ticks"], 1.))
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
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--updates", type=int, default=96)
    parser.add_argument("--export-every", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--motion", type=Path, default=MOTION)
    parser.add_argument("--settle", type=Path, default=SETTLE)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--move-seconds", type=float, default=8.)
    parser.add_argument("--stop-seconds", type=float, default=4.)
    parser.add_argument("--command-mps", type=float, default=.30)
    parser.add_argument("--output", type=Path, default=ROOT / "residual_ppo")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.reference is None and args.motion == MOTION and args.settle == SETTLE:
        args.reference = REFERENCE
    if (args.worlds < 4 or args.worlds % 4 or args.horizon < 1 or args.updates < 0
            or args.export_every < 1 or not 2. <= args.move_seconds <= 30.
            or not 1. <= args.stop_seconds <= 10. or not 0. < args.command_mps <= 1.):
        parser.error("Invalid environment count, training budget or command schedule")
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    run(args, lambda: stopping)


if __name__ == "__main__":
    main()
