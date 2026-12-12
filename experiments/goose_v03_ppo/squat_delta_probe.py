"""CPU-only closed-loop squat probe with a physical per-axis target-rate bound."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json, write_npz
from .policy import (
    ActionMap, COMMAND_DIM, FRAME_DIM, HISTORY, N_JOINTS, OBS_DIM,
    observation, student_frame,
)
from .squat_teacher_bank import first_fault
from .teacher import FoldEvidence, commands

WINDOW = slice(-COMMAND_DIM - N_JOINTS, -COMMAND_DIM)
TICKS = 550
FLOOR_RAD = .002


def as_float(values):
    return torch.as_tensor(np.array(values, copy=True), dtype=torch.float32)


class DeltaActor(nn.Module):
    """Produce absolute radians from the latest executed target plus a bounded increment."""

    def __init__(self, action_map, limit, mean, scale):
        super().__init__()
        self.actions = action_map
        self.register_buffer("limit", limit)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(), nn.Linear(128, N_JOINTS),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def corrections(self, obs):
        return torch.tanh(self.net((obs - self.mean) / self.scale))

    def forward(self, obs):
        command = obs[:, -COMMAND_DIM:]
        previous = self.actions(obs[:, WINDOW], command)
        proposal = previous + self.limit * self.corrections(obs)
        return self.actions(self.actions.encode(proposal), command)


def load_sources(directory):
    trajectories = []
    for path in sorted(directory.glob("*.npz")):
        if path.stem not in ("light_cold", "light_hot", "heavy_cold", "heavy_hot"):
            continue
        with np.load(path, allow_pickle=False) as src:
            arrays = {key: as_float(src[key]) for key in ("qpos", "qvel", "targets", "command")}
        if len(arrays["targets"]) != TICKS or not bool((arrays["targets"][:, 5] == 0.0).all()):
            raise ValueError(f"Expected complete quiet-beak teacher trace: {path}")
        trajectories.append((path, arrays))
    if len(trajectories) != 4:
        raise ValueError("Expected all four nominal mass and thermal variants")
    return trajectories


def action_limits(sources, floor):
    deltas = [data["targets"].diff(dim=0).abs().amax(dim=0) for _, data in sources]
    return (torch.stack(deltas).amax(dim=0) * 1.15).clamp_min(floor)


def recorded_inputs(rows, spec, mapping):
    targets = rows["targets"]
    previous = torch.cat((mapping.neutral[None], targets[:-1]), dim=0)
    frame = student_frame(
        rows["qpos"][:-1], rows["qvel"][:-1], mapping.encode(previous),
        torch.as_tensor(spec.qpos_adr, dtype=torch.long), torch.as_tensor(spec.qvel_adr, dtype=torch.long),
        mapping.neutral,
    )
    indices = (torch.arange(len(targets))[:, None] - torch.arange(HISTORY - 1, -1, -1)[None]).clamp_min(0)
    return observation(frame[indices], rows["command"]), previous, targets


def neutral_examples(count, mapping, seed):
    generator = np.random.default_rng(seed)
    examples = []
    for mass, hot in (("light", True), ("heavy", False)):
        world = NativeWorld(mass, hot)
        lower, upper = world.spec.command_ranges.T
        poses, speeds, targets = [world.data.qpos.copy()], [world.data.qvel.copy()], []
        for _ in range(count):
            command = world.spec.neutral + generator.normal(0., .002, N_JOINTS)
            command[5] = 0.0
            command = np.clip(command, lower, upper)
            world.step(command)
            targets.append(command)
            poses.append(world.data.qpos.copy())
            speeds.append(world.data.qvel.copy())
        stand = torch.zeros(count, COMMAND_DIM)
        stand[:, 0] = 1.0
        inputs, previous, _ = recorded_inputs({
            "qpos": as_float(poses), "qvel": as_float(speeds),
            "command": stand, "targets": as_float(targets),
        }, world.spec, mapping)
        examples.append((inputs, previous, mapping.neutral[None].expand(count, -1)))
    return examples


def optimize(teacher, spec, action_map, limit, epochs, seed, perturb, neutral_count):
    gen = torch.Generator().manual_seed(seed)
    rows = [recorded_inputs(traj, spec, action_map) for _, traj in teacher]
    actual_neutral = neutral_examples(neutral_count, action_map, seed) if neutral_count else []
    # These examples label the next command at the observed near-neutral
    # states. Their noisy previous targets come from real native integration.
    inputs, previous, target = (torch.cat(parts) for parts in zip(*rows, *actual_neutral, strict=True))
    neutral_hist = inputs[:1].clone().expand(48, -1).contiguous()
    neutral_hist[:, WINDOW] = 0.0
    neutral_hist[:, -COMMAND_DIM:] = 0.0
    neutral_hist[:, -COMMAND_DIM] = 1.0
    neutral_target = action_map.neutral[None].expand(len(neutral_hist), -1)
    # Give the exact neutral initial pose its own stationary command samples.
    inputs = torch.cat((inputs, neutral_hist))
    previous = torch.cat((previous, neutral_target))
    target = torch.cat((target, neutral_target))
    minimum = torch.tensor(([.02] * 3 + [.06] * 3 + [.035] * 18 + [.10] * 18 + [.04] * 18) * 4 + [.15] * COMMAND_DIM)
    actor = DeltaActor(action_map, limit, inputs.mean(0), inputs.std(dim=0).clamp_min(minimum))
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    samples = torch.arange(len(inputs))
    startup = torch.cat([torch.arange(index * TICKS, index * TICKS + 20) for index in range(len(rows))])
    samples = torch.cat((samples, startup.repeat(3)))
    for _ in range(epochs):
        for ids in samples[torch.randperm(len(samples), generator=gen)].split(256):
            obs = inputs[ids].clone()
            prior = previous[ids]
            if perturb:
                error = torch.randn(prior.shape, generator=gen) * limit * perturb
                error[:len(ids)//3] = 0.
                prior = action_map(action_map.encode(prior + error), obs[:, -COMMAND_DIM:])
                # Shift all four prior target blocks consistently in physical units.
                for frame in range(HISTORY):
                    columns = slice((frame + 1) * FRAME_DIM - N_JOINTS, (frame + 1) * FRAME_DIM)
                    old = action_map(obs[:, columns])
                    obs[:, columns] = action_map.encode(old + error)
                obs[:, WINDOW] = action_map.encode(prior)
                noise = torch.randn(obs.shape, generator=gen) * .08 * actor.scale
                for frame in range(HISTORY):
                    columns = slice(frame * FRAME_DIM, (frame + 1) * FRAME_DIM - N_JOINTS)
                    obs[:, columns] += noise[:, columns]
            desired = ((target[ids] - prior) / limit).clamp(-1.0, 1.0)
            desired[:, 5] = 0.
            loss = (actor.corrections(obs) - desired).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return actor.eval()


def replay(actor, mass, hot, phase, out, label):
    world = NativeWorld(mass, hot)
    evidence = FoldEvidence(world)
    qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    command_stream = as_float(commands(phase))
    history = None
    previous = actor.actions.neutral[None].clone()
    targets, positions, velocities = [], [world.data.qpos.copy()], [world.data.qvel.copy()]
    with torch.no_grad():
        for command in command_stream:
            frame = student_frame(
                as_float(world.data.qpos[None]), as_float(world.data.qvel[None]),
                actor.actions.encode(previous), qadr, vadr, actor.actions.neutral,
            )
            history = (frame[:, None].repeat(1, HISTORY, 1) if history is None
                       else torch.cat((history[:, 1:], frame[:, None]), dim=1))
            action = actor(observation(history, command[None]))
            if not bool(((action - previous).abs() <= actor.limit + 1e-6).all()):
                raise RuntimeError("Closed-loop command violated the physical rate bound")
            world.step(action[0].numpy(), evidence)
            previous = action
            targets.append(action[0].numpy().copy())
            positions.append(world.data.qpos.copy())
            velocities.append(world.data.qvel.copy())
    substeps, result = evidence.summarize(phase, world.steps)
    trajectory = np.asarray(targets)
    jumps = np.diff(trajectory, axis=0, prepend=world.spec.neutral[None])
    trial = f"{mass}_{'hot' if hot else 'cold'}"
    result.update(
        case=trial, earliest_fault=first_fault(substeps),
        first_four_targets_rad=trajectory[:4].tolist(),
        first_four_max_axis_increments_rad=np.abs(jumps[:4]).max(axis=1).tolist(),
        initial_four_early_rom_excess_rad=float(substeps[:16, 6].max()),
        initial_four_min_upright=float(substeps[:16, 9].min()),
        peak_shell_drop_mm=float(substeps[:, 1].max() * 1000),
    )
    path = out / f"{label}_{trial}.npz"
    write_npz(path, targets=trajectory, qpos=positions, qvel=velocities,
              command=command_stream.numpy(), substeps=substeps)
    result["trace"] = str(path)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    parser.add_argument("--out", type=Path, default=OUTPUT / "squat_delta_probe")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--perturb", type=float, nargs="+", default=[0., 1.25])
    parser.add_argument("--neutral-examples", type=int, default=0)
    args = parser.parse_args()
    if args.neutral_examples < 0 or args.epochs < 1:
        parser.error("Use nonnegative neutral examples and at least one training epoch")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    sources = load_sources(args.teacher)
    train = [(path, rows) for path, rows in sources if path.stem in ("light_hot", "heavy_cold")]
    world = NativeWorld("light")
    spec = world.spec
    lower, upper = as_float(spec.command_ranges).T
    mapping = ActionMap(lower, as_float(spec.neutral), upper, stable_stance=True)
    limit = action_limits(sources, FLOOR_RAD)
    phase = np.arange(TICKS) * POLICY_DT - .8
    report = {
        "max_increment_rad": dict(zip(spec.names, limit.tolist(), strict=True)),
        "limit_reference": {path.stem: digest(path) for path, _ in sources},
        "fitted_sources": [path.stem for path, _ in train],
        "validation_cases": ["light_cold", "heavy_hot"],
        "first_command_s": float(phase[0]), "native_neutral_samples_per_training_mass": args.neutral_examples, "trials": [],
    }
    for perturb in args.perturb:
        torch.manual_seed(args.seed)
        actor = optimize(train, spec, mapping, limit, args.epochs, args.seed, perturb, args.neutral_examples)
        label = f"perturb_{perturb:g}"
        predictions = []
        with torch.no_grad():
            for path, rows in sources:
                obs, _, targets = recorded_inputs(rows, spec, mapping)
                patches = actor(obs)
                predictions.append({"source": path.stem,
                                    "teacher_forced_target_rmse_deg": (patches - targets).square().mean().sqrt().rad2deg().item()})
        result = {"label": label, "predictions": predictions, "native": []}
        for mass, hot in (("light", False), ("heavy", True)):
            native = replay(actor, mass, hot, phase, args.out, label)
            result["native"].append(native)
            print(label, native["case"], native["hold_substeps"], native["earliest_fault"],
                  native["peak_shell_drop_mm"], flush=True)
        report["trials"].append(result)
        write_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
