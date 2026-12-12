"""Train the exploratory R3 rhythm policy on native CPU physics."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import cpu, gait_rhythm
from .gait_rhythm import ACTOR_DIM, TRAIN_SPEEDS, RhythmTask
from .gait_momentum import MomentumBank, MomentumTask, SPEEDS
from .gait_exact_training import ExactMomentumTask
from .gait_warmstart import GaitCorpus, clone_actor, diagnostic_rollout
from .learn import RSL_VERSION, atomic_save, initialize_scratch_normalizer
from .plant import PHYSICS_DT, POLICY_DT, digest, source_identity, write_json
from .policy import COMMAND_NAMES, N_JOINTS, OBS_DIM

CORNERS = tuple((mass, hot) for mass in ("light", "heavy") for hot in (False, True))
STAT_KEYS = ("reward", "unsafe_ticks", "active_ticks", "healthy_steps", "active_forward_sum_m_s")
PPO_PARAMETERS = dict(num_learning_epochs=5, num_mini_batches=4, clip_param=.2, gamma=.99,
                      lam=.95, desired_kl=.01, max_grad_norm=1., entropy_coef=.004,
                      learning_rate=3e-4, schedule="adaptive")


def cases_for(worlds):
    cases = []
    for corner_id, (mass, hot) in enumerate(CORNERS):
        for local in range(worlds // 4):
            level = ("mild", "moderate")[(corner_id + local // 2) % 2]
            scene = f"train-{level}-{corner_id}" if local % 2 else "flat"
            cases.append((mass, hot, scene))
    return cases


def checked_device(requested):
    device = torch.device(requested)
    if device.type == "cpu" and device.index is None:
        return device
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        if 0 <= index < torch.cuda.device_count():
            return torch.device("cuda", index)
    raise ValueError(f"Unavailable optimizer device {requested!r}; select cpu or an available CUDA device")


def initialize_actor(actor):
    normalizer = actor.obs_normalizer
    projection = SimpleNamespace(**{field: getattr(normalizer, field)[..., :OBS_DIM]
                                    for field in ("_mean", "_std", "_var")})
    initialize_scratch_normalizer(SimpleNamespace(obs_normalizer=projection))
    with torch.no_grad():
        normalizer._std[..., OBS_DIM:].fill_(.7)
        normalizer._var[..., OBS_DIM:].fill_(.7**2)


def build(task, rollout_ticks):
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    obs = task.observe()
    if obs["actor"].shape != (task.world.num_envs, ACTOR_DIM):
        raise ValueError("Rhythm task actor observations do not match the declared ABI")
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    common = dict(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True)
    actor = MLPModel(obs, groups, "actor", N_JOINTS, **common,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": .10,
                                       "std_type": "log", "std_range": (.001, .60)})
    critic = MLPModel(obs, groups, "critic", 1, **common)
    tail = [layer for layer in actor.mlp.modules() if isinstance(layer, nn.Linear)][-1]
    nn.init.zeros_(tail.weight)
    nn.init.zeros_(tail.bias)
    initialize_actor(actor)
    storage = RolloutStorage("rl", task.world.num_envs, rollout_ticks, obs, (N_JOINTS,), str(task.dev))
    return PPO(actor, critic, storage, device=str(task.dev), **PPO_PARAMETERS)


class ExportedRhythmActor(nn.Module):
    def __init__(self, actor, actions):
        super().__init__()
        self.actor = actor.as_jit()
        self.actions = deepcopy(actions)

    def forward(self, obs):
        return self.actions(self.actor(obs), obs)


def export(task, ppo, destination):
    import onnx
    import onnxruntime as ort

    model = ExportedRhythmActor(ppo.actor, task.action_model).cpu().eval()
    sample = task.observe()["actor"][:8].detach().cpu()
    with NamedTemporaryFile(dir=destination.parent, suffix=".onnx", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with torch.no_grad():
            torch.onnx.export(model, sample, str(temporary), input_names=["obs"], output_names=["targets"],
                              opset_version=17, dynamo=False,
                              dynamic_axes={field: {0: "batch"} for field in ("obs", "targets")})
            onnx.checker.check_model(str(temporary))
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(temporary), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            error = 0.
            for inputs in (sample[:1], torch.cat((sample, sample[:1]))):
                expected = model(inputs).numpy()
                actual, = session.run(["targets"], {"obs": inputs.numpy()})
                if actual.shape != (len(inputs), N_JOINTS) or not np.isfinite(actual).all():
                    raise RuntimeError("Exported rhythm policy violated the absolute target ABI")
                bounds = np.array(task.world.spec.command_ranges)
                if (np.any(actual < bounds[:, 0] - 1e-7) or np.any(actual > bounds[:, 1] + 1e-7)
                    or np.any(actual[:, 5] != 0.)):
                    raise RuntimeError("Exported rhythm policy violated joint limits or quiet A5")
                np.testing.assert_allclose(expected, actual, atol=2e-6, rtol=1e-5)
                error = max(error, float(np.abs(expected - actual).max()))
        temporary.replace(destination)
        return error
    finally:
        temporary.unlink(missing_ok=True)


def identity_for(world, args, device, bank=None, corpus=None):
    identity = {
        "seed": args.seed, "device": str(device), "worlds": args.worlds, "workers": args.workers,
        "transitions_per_update": args.transitions, "cases": world.cases,
        "scene_sha256": world.scene_sha, "ppo": PPO_PARAMETERS, "rsl_rl": RSL_VERSION,
        "actor_dimension": ACTOR_DIM, "control_period_s": POLICY_DT, "physics_period_s": PHYSICS_DT,
        "training_speeds_m_s": TRAIN_SPEEDS,
        "sources": {mass: {key: source_identity(mass)[key] for key in ("robot.xml", "drive.py")}
                    for mass in ("light", "heavy")},
        "code_sha256": {Path(path).name: digest(path) for path in (
            __file__, gait_rhythm.__file__, cpu.__file__, Path(__file__).with_name("learn.py"),
            Path(__file__).with_name("policy.py"),
        )},
    }
    if bank is not None:
        identity["momentum_bank"] = bank.identity
        identity["training_speeds_m_s"] = SPEEDS
        identity["code_sha256"]["gait_momentum.py"] = digest(Path(__file__).with_name("gait_momentum.py"))
    if corpus is not None:
        identity["gait_warmstart"] = corpus.identity
        identity["code_sha256"]["gait_warmstart.py"] = digest(Path(__file__).with_name("gait_warmstart.py"))
    if args.exact_gait:
        identity["exact_gait"] = {"physics_contact": "four native solves", "slip_deadband_m_s": .012}
        for file in ("gait_exact_training.py", "gait_exact_sensor.py"):
            identity["code_sha256"][file] = digest(Path(__file__).with_name(file))
    return identity


def publish(task, ppo, output, identity, update, seconds):
    checkpoint = output / f"update_{update:05d}.pt"
    atomic_save(dict(identity=identity, update=update, weights=ppo.save(), task=task.snapshot(),
                     lr=ppo.learning_rate, seconds=seconds, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(task.dev) if task.dev.type == "cuda" else None),
                checkpoint)
    actor = output / f"actor_{update:05d}.onnx"
    parity = export(task, ppo, actor)
    write_json(output / "policy.json", {
        **identity, "actor": actor.name, "actor_sha256": digest(actor), "checkpoint": checkpoint.name,
        "checkpoint_update": update, "max_torch_onnx_rad": parity,
        "input": {"name": "obs", "size": ACTOR_DIM, "command_fields": COMMAND_NAMES,
                  "layout": ["264 R3 observation values", "nominal phase sine", "nominal phase cosine"]},
        "output": {"name": "targets", "size": N_JOINTS, "absolute_radians": True,
                   "joint_names": task.world.spec.names}, "actor_normalization": "fixed physical scales",
        "qualification": "Actor-only cloning diagnostic" if update == 0 else "Exploratory PPO training artifact",
    })
    print(json.dumps({"event": "checkpoint", "checkpoint": str(checkpoint), "actor": str(actor),
                      "parity_rad": parity}), flush=True)


def train(args):
    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"RSL-RL {RSL_VERSION} is required for the rhythm trainer")
    device = checked_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    bank = MomentumBank(args.momentum_bank) if args.momentum_bank else None
    corpus = GaitCorpus(args.gait_warmstart, device) if args.gait_warmstart else None
    cases = cases_for(args.worlds)
    rollout = args.transitions // args.worlds
    world = cpu.CPUVectorWorld(args.worlds, device, cases, workers=args.workers, measure_support=True,
                               measure_exact=args.exact_gait)
    try:
        limits = corpus.limits if corpus is not None else None
        if args.exact_gait:
            task = ExactMomentumTask(world, args.seed, bank, limits)
        elif bank is not None:
            task = MomentumTask(world, args.seed, bank, limits)
        else:
            task = RhythmTask(world, args.seed)
        metrics = STAT_KEYS if bank is None else STAT_KEYS + task.extra_stats
        if bank is not None:
            occupied = [{"case": case, "rows": len(bank.rows[case]["integration"])}
                        for case in sorted(set(cases)) if case in bank.rows]
            write_json(args.output / "momentum_coverage.json", {
                "occupied_training_cases": occupied, "distinct_training_cases": len(set(cases)),
                "initial_bank_resets": int(task.reset_counts[0]), "initial_neutral_resets": int(task.reset_counts[1]),
            })
        ppo = build(task, rollout)
        identity = identity_for(world, args, device, bank, corpus)
        iteration, elapsed = 0, 0.
        if args.resume:
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
            if checkpoint["identity"] != identity or checkpoint["update"] >= args.updates:
                raise ValueError("Resume requires the original native layout, source, optimizer config and a later update")
            task.restore(checkpoint["task"])
            ppo.load(checkpoint["weights"], load_cfg=None, strict=True)
            ppo.learning_rate = checkpoint["lr"]
            torch.set_rng_state(checkpoint["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            iteration, elapsed = checkpoint["update"], checkpoint["seconds"]
        elif corpus is not None:
            fit = clone_actor(ppo.actor, task.action_model, corpus, args.seed)
            print(json.dumps({"event": "actor_clone", **fit}, allow_nan=False), flush=True)
            write_json(args.output / "clone_fit.json", fit)
        ppo.train_mode()
        # Calibration is fixed for the actor so PPO's stored probabilities use
        # the same input transform throughout a rollout and its optimizer steps.
        ppo.actor.obs_normalizer.eval()
        if args.clone_only:
            probe = diagnostic_rollout(task, ppo.actor)
            write_json(args.output / "clone_native_probe.json", probe)
            publish(task, ppo, args.output, identity, 0, 0.)
            return
        obs = task.observe()
        started = perf_counter()
        for update in range(iteration + 1, args.updates + 1):
            total = torch.zeros(len(metrics), device=device)
            with torch.no_grad():
                for _ in range(rollout):
                    action = ppo.act(obs)
                    obs, reward, done, stats = task.step(action)
                    ppo.process_env_step(obs, reward, done, {})
                    total += torch.stack([stats[key] for key in metrics]).to(total.dtype)
                ppo.compute_returns(obs)
            losses = ppo.update()
            sums = dict(zip(metrics, total.tolist(), strict=True))
            row = dict(event="update", update=update, transitions=args.transitions * update,
                       seconds=elapsed + perf_counter() - started, learning_rate=ppo.learning_rate,
                       mean_reward=sums["reward"] / args.transitions,
                       unsafe_ticks=int(sums["unsafe_ticks"]), active_ticks=int(sums["active_ticks"]),
                       healthy_steps=int(sums["healthy_steps"]),
                       active_forward_sum_m_s=sums["active_forward_sum_m_s"],
                       active_forward_mean_m_s=sums["active_forward_sum_m_s"] / max(1., sums["active_ticks"]),
                       **losses)
            if bank is not None:
                row.update(bank_resets=int(sums["bank_resets"]), neutral_resets=int(sums["neutral_resets"]))
            if args.exact_gait:
                row.update(measured_air_solves=int(sums["measured_air_solves"]),
                           velocity_eligible_ticks=int(sums["velocity_eligible_ticks"]))
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            with (args.output / "training.jsonl").open("a") as stream:
                stream.write(line + "\n")
            if update % 25 == 0 or update == args.updates:
                publish(task, ppo, args.output, identity, update, row["seconds"])
    finally:
        world.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=25)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--transitions", type=int, default=24_576)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--momentum-bank", type=Path, help="Hash-bound native moving-state bank manifest")
    parser.add_argument("--gait-warmstart", type=Path, help="Weighted physical momentum corpus")
    parser.add_argument("--clone-only", action="store_true",
                        help="Fit and check the initial actor, then export before PPO")
    parser.add_argument("--exact-gait", action="store_true",
                        help="Use four native contact solves, actual clearance and tangential slip")
    args = parser.parse_args()
    if args.exact_gait and (not args.gait_warmstart or not args.momentum_bank):
        parser.error("--exact-gait requires its physical momentum bank and verified warm-start corpus")
    if args.gait_warmstart and not args.momentum_bank:
        parser.error("--gait-warmstart requires --momentum-bank")
    if args.clone_only and (not args.gait_warmstart or args.resume):
        parser.error("--clone-only requires a fresh gait warm-start")
    if args.worlds < 8 or args.worlds % 8:
        parser.error("Use a multiple of eight worlds to balance each mass/temperature pair across surfaces")
    if not 1 <= args.workers <= 8 or args.updates < 1:
        parser.error("Use at least one update and one to eight native workers")
    if args.transitions < args.worlds or args.transitions % args.worlds:
        parser.error("Transitions must be a positive multiple of the environment count")
    train(args)


if __name__ == "__main__":
    main()
