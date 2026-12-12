"""CPU-only comparison of binary and continuous requested squat depth."""

from argparse import ArgumentParser
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from . import squat_delta_probe as probe
from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json
from .policy import ActionMap, COMMAND_NAMES
from .teacher import commands

# Fixed high-level request calibrated to the official quiet teacher's measured
# depth landmarks. All these constants are commanded depth and elapsed time.
DEPTH_SCHEDULE = (
    (-.8, 0.0), (.3, 0.0), (1.05, .030), (1.55, .074), (2.20, .108),
    (3.0, .110), (3.55, .139), (4.10, .180), (4.60, .195),
    (6.85, .195), (7.48, .168), (8.02, .090), (8.52, .032), (9.25, 0.0), (10.18, 0.0),
)


DEPTH_PROFILE = "quiet_r3_squat_depth_v1"
DESCENT_ONSET_PHASE = .30
RISE_ONSET_PHASE = 6.6


def requested_depth(phase):
    """Public depth function with identical NumPy and Torch arithmetic."""
    profile = phase * 0.

    for (start, depth0), (finish, depth1) in zip(DEPTH_SCHEDULE[:-1], DEPTH_SCHEDULE[1:], strict=True):
        x = ((phase - start) / (finish - start)).clip(0., 1.)
        profile += (depth1 - depth0) * x * x * (3. - 2. * x)
    return profile.clip(0., .195)


def depth_lookup(steps, device):
    elapsed = POLICY_DT * np.arange(steps + 1, dtype=np.float64)
    phases = np.stack((DESCENT_ONSET_PHASE + elapsed, RISE_ONSET_PHASE + elapsed))
    return torch.as_tensor(requested_depth(phases), dtype=torch.float32, device=device)


def continuous_commands(phase):
    result = commands(phase)
    profile = requested_depth(phase)
    result[:, COMMAND_NAMES.index("crouch_depth")] = profile
    return result


def settled_ramp_commands(phase):
    result = continuous_commands(phase)
    idle = phase < DESCENT_ONSET_PHASE - 1e-9
    result[idle] = 0.
    result[idle, 0] = 1.
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_quiet_teacher")
    parser.add_argument("--out", type=Path, default=OUTPUT / "squat_depth_probe")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--neutral-examples", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    sources = probe.load_sources(args.teacher)
    world = NativeWorld("light")
    lower, upper = probe.as_float(world.spec.command_ranges).T
    mapping = ActionMap(lower, probe.as_float(world.spec.neutral), upper, stable_stance=True)
    limit = probe.action_limits(sources, probe.FLOOR_RAD)
    phase = np.arange(probe.TICKS) * POLICY_DT - .8
    output = {
        "command_schedule_depth_m": DEPTH_SCHEDULE,
        "provenance": {p.name: digest(p) for p, _ in sources},
        "trained_on": ["light_hot", "heavy_cold"], "validation": ["light_cold", "heavy_hot"],
        "epochs": args.epochs, "seed": 17, "neutral_examples_per_training_mass": args.neutral_examples,
        "inference_inputs": "current and previous executed student sample frames plus public command",
        "trials": [],
    }
    for name, profile in (("binary", commands), ("ramp", continuous_commands)):
        training = []
        for path, data in sources:
            # Verify the public profile aligns to the source's 50 Hz clock.
            with np.load(path, allow_pickle=False) as source:
                np.testing.assert_allclose(source["phase"], phase, atol=1e-9, rtol=0)
                np.testing.assert_allclose(data["command"].numpy(), commands(phase), atol=1e-6, rtol=0)
            if path.stem in output["trained_on"]:
                training.append((path, {**data, "command": probe.as_float(profile(phase))}))
        torch.manual_seed(17)
        actor = probe.optimize(training, world.spec, mapping, limit, args.epochs, 17, 0., args.neutral_examples)
        destination = args.out / f"{name}.pt"
        torch.save(actor.state_dict(), destination)
        check = {"arm": name, "state_sha256": digest(destination), "native": []}
        with patch.object(probe, "commands", profile):
            for mass, hot in (("light", False), ("heavy", True)):
                native = probe.replay(actor, mass, hot, phase, args.out, name)
                check["native"].append(native)
                print(name, native["case"], native["hold_substeps"], native["earliest_fault"],
                      native["depth_mm"], flush=True)
        output["trials"].append(check)
        write_json(args.out / "report.json", output)


if __name__ == "__main__":
    main()
