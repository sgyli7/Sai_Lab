"""Test one alternate release search from the measured bilateral yaw preparation."""

import json

import numpy as np

from . import gait_alternate_release as alt
from . import gait_alternate_yaw as yaw
from .plant import PHYSICS_DT, digest, write_json


SOURCE = alt.OUT / "yaw_preparation/trial_01.npz"
OUT = alt.OUT / "yaw_preparation/release"


def fault_details(trace, spec, first_fault):
    if first_fault is None:
        return None
    arrays = trace.arrays()
    i = np.argmin(np.abs(arrays["time"] + PHYSICS_DT - first_fault["solved_time_s"]))
    requested = [n for n in ("left_hip_yaw", "right_hip_yaw", first_fault["axis"]) if n]
    result = {}
    for n in dict.fromkeys(requested):
        axis = spec.names.index(n)
        result[n] = dict(actual_rad=float(arrays["qpos"][i, spec.qpos_adr[axis]]),
                         actual_speed_rad_s=float(arrays["qvel"][i, spec.qvel_adr[axis]]),
                         command_rad=float(arrays["drive_target"][i, axis]),
                         hard_limits_rad=spec.hard_ranges[axis].tolist())
    return result


def main():
    world, prefix, neutral, mirror, exact = alt.begin(SOURCE)
    snapshot = world.snapshot()
    previous = json.loads((yaw.OUT / "decision.json").read_text())["selected"]
    horizon = 0.
    params = previous["params"]
    left = world.spec.names.index("left_hip_yaw")
    right = world.spec.names.index("right_hip_yaw")
    measured = world.data.qpos[world.spec.qpos_adr[[left, right]]]
    reserve = [measured[0] - world.spec.hard_ranges[left, 0],
               world.spec.hard_ranges[right, 1] - measured[1]]
    trials = yaw.cem(snapshot, prefix[-1], mirror, horizon, params)
    candidate = trials[0]
    observed, trace, actions = yaw.run(world, prefix[-1], mirror, candidate["params"], horizon)
    if any(observed[key] != candidate[key] for key in observed):
        raise RuntimeError("Prepared-source candidate changed after native replay")
    yaw.save("selected", prefix, actions, trace, OUT)
    write_json(OUT / "release_trials.json", trials)
    recovery = yaw.recover(prefix, actions, observed, neutral, OUT) if observed["eligible_release"] else None
    result = dict(source_sha=digest(SOURCE), exact_prefix=exact, trials=len(trials),
                  eligible=sum(r["eligible_release"] for r in trials), prepared_yaw_rad=measured.tolist(),
                  prepared_operating_limit_reserve_rad=reserve, selected=candidate,
                  fault_angles=fault_details(trace, world.spec, observed["first_fault"]),
                  recovery=recovery)
    write_json(OUT / "decision.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
