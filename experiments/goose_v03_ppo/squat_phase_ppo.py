"""Residual PPO on the self-contained R3 squat actor and native CPU physics."""

from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import hashlib
import json

import numpy as np
import torch
from torch import nn
from tensordict import TensorDict

from .cpu import CPUVectorWorld
from .learn import RSL_VERSION, atomic_save
from .plant import OUTPUT, POLICY_DT, digest, source_identity, write_json
from .policy import body_vector
from .squat_phase import SquatPhaseActor, TICKS, bound_clip
from .teacher import CASES, commands


def policy_features(command, encoders, balance):
    return torch.cat((command[:, :1] / 11., command[:, 1:] / .262,
                      encoders[:, :18] / 2., encoders[:, 18:] / 5.,
                      balance[:, :3], balance[:, 3:] / 5.), dim=1)


def command_targets(base, raw, scale, command, encoders):
    nominal = base(command, encoders)
    legs = nominal[:, 6:] + raw.clamp(-1., 1.) * scale
    return torch.cat((nominal[:, :6], bound_clip(legs, base.lower[6:], base.upper[6:])), dim=1)


class ExportedPolicy(nn.Module):
    def __init__(self, base, actor, scale):
        super().__init__()
        self.base = base.cpu()
        self.actor = actor.as_jit().cpu()
        self.register_buffer("scale", scale.detach().cpu())

    def forward(self, command, encoders, balance):
        features = policy_features(command, encoders, balance)
        return command_targets(self.base, self.actor(features), self.scale, command, encoders)


class SquatTask:
    """Complete-cycle resets with closed four-bar starts and native disturbances."""

    fields = ("tick", "sign", "push_onset", "force", "origin")

    def __init__(self, world, parameters, teacher, seed, scale):
        self.world = world
        self.dev = world.device
        spec = world.spec
        self.scale = torch.full((12,), scale, dtype=torch.float32, device=self.dev)
        with np.load(parameters, allow_pickle=False) as z:
            feedback = z["feedback"].copy()
            feedback[:, spec.names.index("neck_yaw")] = 0.
            self.base = SquatPhaseActor(z["prior"], z["state_curves"], feedback, z["ranges"],
                                        common=True, knee_inset=True).to(self.dev)
        sources = [teacher / f"{mass}_cold.npz" for mass in ("light", "heavy")]
        reference = []
        for source in sources:
            with np.load(source, allow_pickle=False) as tape:
                physics = tape["substeps"]
                reference.append(np.column_stack((physics[::4, 1], physics[::4, 2])))
        self.reference = self.tensor(np.asarray(reference), dtype=torch.float32)
        self.mass_idx = self.tensor([side == "heavy" for side, _ in world.cases]).long()
        self.qadr = self.tensor(spec.qpos_adr).long()
        self.vadr = self.tensor(spec.qvel_adr).long()
        self.stand = self.tensor(spec.stand, dtype=torch.float32)
        self.range = self.tensor(spec.hard_ranges, dtype=torch.float32)
        phase = np.arange(TICKS) * POLICY_DT - .8
        self.look = self.tensor(commands(phase)[:, 8])
        self.normal = self.tensor([0., 0., -1.], dtype=torch.float32)
        self.random = torch.Generator(device=self.dev).manual_seed(seed)
        count = world.num_envs
        self.tick = torch.zeros(count, dtype=torch.long, device=self.dev)
        self.sign = torch.ones(count, device=self.dev)
        self.push_onset = self.tick.clone()
        self.force = torch.zeros(count, 3, device=self.dev)
        self.origin = torch.zeros(count, 2, device=self.dev)
        self.reset(torch.ones(count, dtype=torch.bool, device=self.dev))

    def tensor(self, value, dtype=None):
        return torch.as_tensor(np.asarray(value).copy(), dtype=dtype, device=self.dev)

    def reset(self, mask):
        rows = mask.nonzero().squeeze(1)
        n = len(rows)
        if not n:
            return
        trials = torch.rand(n, 5, device=self.dev, generator=self.random)
        qpos = self.world.qpos.clone()
        qvel = self.world.qvel.clone()
        pose = self.stand.repeat(n, 1)
        # Rotate the actual neutral assembly rigidly. Passive beak links retain
        # their closure and the leg perturbations stay inside physical ranges.
        yaw = (trials[:, 0] - .5) * .025
        pose[:, 3], pose[:, 6] = torch.cos(yaw), torch.sin(yaw)
        angles = torch.rand(n, 12, device=self.dev, generator=self.random) * .002 - .001
        idx = self.qadr[6:]
        pose[:, idx] = bound_clip(pose[:, idx] + angles, self.range[6:, 0], self.range[6:, 1])
        qpos[rows], qvel[rows] = pose, 0.
        self.world.reset(mask, qpos=qpos, qvel=qvel)
        self.origin[rows] = self.world.torso_com[rows, :2]
        self.tick[rows] = 0
        self.sign[rows] = torch.where(trials[:, 1] < .5, -1., 1.)
        self.push_onset[rows] = (trials[:, 2] * 420).long() + 35
        magnitude = torch.where(trials[:, 3] < .30, 0., 3. + 9. * trials[:, 3])
        heading = 2. * torch.pi * trials[:, 4]
        self.force[rows] = torch.stack((magnitude * torch.cos(heading),
                                       magnitude * torch.sin(heading), torch.zeros_like(heading)), dim=1)

    def inputs(self):
        w = self.world
        tick = self.tick.clamp(max=TICKS - 1)
        command = torch.stack((tick * POLICY_DT, self.look[tick] * self.sign), dim=1)
        encoders = torch.cat((w.qpos[:, self.qadr], w.qvel[:, self.vadr]), dim=1)
        gravity = body_vector(w.qpos[:, 3:7], self.normal)
        balance = torch.cat((gravity, w.qvel[:, 3:6]), dim=1)
        return command, encoders, balance

    def observe(self):
        features = policy_features(*self.inputs()).nan_to_num(0., 0., 0.)
        w = self.world
        privileged = torch.cat((w.qpos[:, 2:3], w.torso_com[:, 2:3],
                                (w.torso_com[:, :2] - self.origin) * 5.,
                                w.support_metrics[:, :4] / 40., w.support_metrics[:, 4:],
                                w.thermal), dim=-1).nan_to_num(0., 0., 0.)
        return TensorDict({"actor": features, "privileged": privileged},
                          batch_size=[w.num_envs], device=self.dev)

    def step(self, raw):
        command, encoders, _ = self.inputs()
        target = command_targets(self.base, raw, self.scale, command, encoders)
        active = ((self.tick >= self.push_onset) & (self.tick < self.push_onset + 6))
        self.world.advance(target, self.force * active[:, None])
        w = self.world
        support = w.support_metrics
        # Region loads and ROM extrema come from all four native solves of this tick.
        both_support = (support[:, :4].min(1).values / 6.).clamp(0., 1.)
        sole_flat = ((support[:, 4] - .994) / .006).clamp(0., 1.)
        goal = self.reference[self.mass_idx, self.tick]
        depth = self.stand[2] - w.qpos[:, 2]
        com = w.torso_com[:, 2] + .001
        upright = -self.inputs()[2][:, 2]
        drift = (w.torso_com[:, :2] - self.origin).norm(dim=1)
        healthy = (~w.invalid & (support[:, 5] <= .001) & (support[:, 6] <= .5)
                   & (support[:, 7] >= -1.e-6) & (upright > .85) & torch.isfinite(com))
        tracking = torch.exp(-((depth - goal[:, 0]).abs() / .014 + (com - goal[:, 1]).abs() / .014))
        reward = .4 + 1.4 * tracking * (.25 + .75 * both_support * sole_flat)
        reward += .45 * upright + .20 * torch.exp(-(drift / .020).square())
        reward -= .08 * raw.square().mean(dim=-1)
        reward = torch.where(healthy, reward, -6.)
        holding = (self.tick >= 270) & (self.tick < 370)
        passed_hold = (holding & healthy & (both_support > (1. / 6.))
                       & (support[:, 4] >= np.cos(np.deg2rad(1.)))
                       & (depth >= .190) & (depth <= .200) & (com >= .190) & (com <= .205))
        self.tick += 1
        done = (~healthy) | (self.tick == TICKS)
        self.reset(done)
        return self.observe(), reward, done, (~healthy).sum(), passed_hold.sum()

    def snapshot(self):
        return {"world": self.world.snapshot(), "rng": self.random.get_state(),
                **{key: getattr(self, key).clone() for key in self.fields}}

    def restore(self, state):
        self.world.restore(state["world"])
        self.random.set_state(state["rng"].cpu())
        for key in self.fields:
            setattr(self, key, state[key].to(self.dev))


def build(task, rollout):
    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError("The released R3 training stack requires RSL-RL 5.4.2")
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    obs = task.observe()
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    common = dict(hidden_dims=(128, 128), activation="elu", obs_normalization=False)
    actor = MLPModel(obs, groups, "actor", 12, **common,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": .035,
                                       "std_type": "log", "std_range": (.012, .15)})
    critic = MLPModel(obs, groups, "critic", 1, **common)
    tail = [layer for layer in actor.mlp.modules() if isinstance(layer, nn.Linear)][-1]
    nn.init.zeros_(tail.weight)
    nn.init.zeros_(tail.bias)
    storage = RolloutStorage("rl", task.world.num_envs, rollout, obs, (12,), str(task.dev))
    return PPO(actor, critic, storage, num_learning_epochs=4, num_mini_batches=4,
               clip_param=.15, gamma=.99, lam=.95, desired_kl=.01, entropy_coef=.002,
               learning_rate=8.e-5, device=str(task.dev))


def export(task, ppo, path):
    import copy
    import onnx
    import onnxruntime as ort

    model = ExportedPolicy(copy.deepcopy(task.base), ppo.actor, task.scale).eval()
    nominal = task.inputs()
    sample = tuple(x[:8].detach().cpu() for x in nominal)
    tmp = path.with_suffix(".partial.onnx")
    with torch.no_grad():
        torch.onnx.export(model, sample, str(tmp), input_names=["command", "encoders", "balance"],
                          output_names=["targets"], opset_version=17, dynamo=False,
                          dynamic_axes={k: {0: "batch"} for k in ("command", "encoders", "balance", "targets")})
        onnx.checker.check_model(str(tmp))
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(tmp), sess_options=options, providers=["CPUExecutionProvider"])
        original = model(*sample).numpy()
        replay, = session.run(["targets"], {k: x.numpy() for k, x in zip(
            ("command", "encoders", "balance"), sample, strict=True)})
    np.testing.assert_allclose(original, replay, atol=2.e-6, rtol=1.e-6)
    tmp.replace(path)
    return float(abs(original - replay).max())


def train(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cases = [(mass, hot) for mass, hot in CASES for _ in range(args.worlds // 4)]
    world = CPUVectorWorld(args.worlds, args.device, cases, workers=args.workers, measure_support=True)
    try:
        task = SquatTask(world, args.parameters, args.teacher, args.seed, args.residual_rad)
        ppo = build(task, args.rollout)
        identity = {
            "parameters_sha256": digest(args.parameters),
            "teacher_sha256": {p.name: digest(p) for p in sorted(args.teacher.glob("*_cold.npz"))},
            "worlds": args.worlds, "rollout": args.rollout, "seed": args.seed,
            "residual_rad": args.residual_rad, "native_physics_hz": 200, "control_hz": 50,
            "source": {m: source_identity(m)["robot.xml"] for m, _ in CASES},
            "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        iteration = 0
        if args.resume:
            cp = torch.load(args.resume, map_location="cpu", weights_only=False)
            if cp["identity"] != identity or cp["update"] >= args.updates:
                raise ValueError("Resume requires the original training configuration and a later update")
            task.restore(cp["task"])
            ppo.load(cp["weights"], load_cfg=None, strict=True)
            ppo.learning_rate = cp["lr"]
            torch.set_rng_state(cp["torch_rng"])
            if task.dev.type == "cuda":
                torch.cuda.set_rng_state(cp["cuda_rng"], task.dev)
            iteration = cp["update"]
        ppo.train_mode()
        observation = task.observe()
        start = perf_counter()
        transitions = args.worlds * args.rollout
        for update in range(iteration + 1, args.updates + 1):
            total = torch.zeros(3, device=task.dev)
            with torch.no_grad():
                for _ in range(args.rollout):
                    action = ppo.act(observation)
                    observation, reward, done, unsafe, holds = task.step(action)
                    ppo.process_env_step(observation, reward, done, {})
                    total += torch.stack((reward.sum(), unsafe, holds))
                ppo.compute_returns(observation)
            results = ppo.update()
            row = dict(event="update", update=update, transitions=update * transitions,
                       mean_reward=float(total[0] / transitions), failed_ticks=int(total[1]),
                       hold_ticks_passing=int(total[2]), seconds=perf_counter() - start, **results)
            print(json.dumps(row, allow_nan=False), flush=True)
            with (args.output / "training.jsonl").open("a") as out:
                out.write(json.dumps(row) + "\n")
            if update % 5 == 0 or update == args.updates:
                checkpoint = dict(identity=identity, update=update, weights=ppo.save(), task=task.snapshot(),
                                  lr=ppo.learning_rate, torch_rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state(task.dev) if task.dev.type == "cuda" else None)
                atomic_save(checkpoint, args.output / f"update_{update:05d}.pt")
        actor = args.output / "actor.onnx"
        parity = export(task, ppo, actor)
        write_json(args.output / "policy.json", {
            **identity, "actor_sha256": digest(actor), "max_torch_onnx_rad": parity,
            "checkpoint_update": args.updates, "base_knee_inset_rad": .0045,
            "yaw": "Independent commanded yaw without nominal-motion residual",
            "inputs": {"command": ["elapsed_s", "neck_yaw_rad"],
                       "encoders": ["18 joint angles in rad", "18 joint rates in rad/s"],
                       "balance": ["3 projected gravity components", "3 torso gyro rates in rad/s"]},
            "output": "18 absolute radian position targets",
        })
    finally:
        world.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worlds", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--rollout", default=64, type=int)
    parser.add_argument("--updates", default=20, type=int)
    parser.add_argument("--seed", default=88041, type=int)
    parser.add_argument("--residual-rad", default=.012, type=float)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.worlds < 4 or args.worlds % 4 or min(args.updates, args.rollout, args.workers) < 1:
        parser.error("Need at least four worlds, a balanced corner split and positive training sizes")
    if not 0. < args.residual_rad <= .025:
        parser.error("The R3 residual trust range is at most 0.025 rad")
    train(args)


if __name__ == "__main__":
    main()
