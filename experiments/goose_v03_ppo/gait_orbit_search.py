"""Select recurrent native motion by uninterrupted physical replay over several periods."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .gait_orbit import AXES, Orbit, STATE_SCALE, brief
from .plant import OUTPUT, digest, write_json, write_npz


DEST = OUTPUT / "gait_orbit_round3"
PARAMS = 2 + 3 * len(AXES)
SCALE = .023


def initialize(plan_path, entry, period, speed):
    global orbit, control, basis
    orbit = Orbit(entry, period, speed)
    with np.load(plan_path, allow_pickle=False) as saved:
        control = {name: saved[name].copy() for name in ("targets", "feedback", "qpos", "qvel")}
    phase = 2. * np.pi * np.arange(len(orbit.feedforward)) / len(orbit.feedforward)
    basis = np.stack((np.ones_like(phase), np.sin(phase), np.cos(phase)), axis=1)


def run(params, cycles, anchor):
    blend, feedback = params[:2]
    biases = SCALE * (basis @ params[2:].reshape(3, len(AXES)))
    actions = orbit.feedforward + blend * (control["targets"] - orbit.feedforward)
    actions[:, AXES] += biases
    gains = feedback * control["feedback"] if feedback else None
    return orbit.rollout(actions, gains, control, cycles=cycles, anchor_translation=anchor)


def evaluate(job):
    params, cycles, anchor = job
    result = run(params, cycles, anchor)
    report = brief(result)
    phases = [event["foot"] for event in result["primary"]]
    order = orbit.base_sides * cycles
    count = 0
    for actual, expected in zip(phases, order):
        if actual != expected:
            break
        count += 1
    # A replay that simply remains standing is not a recurrent gait.
    matched = result["completed"] and count == len(order)
    yaw = orbit.state(result["qpos"][-1], result["qvel"][-1], orbit.initial_qpos, orbit.initial_qvel)[5] * STATE_SCALE[5]
    return dict(parameters=params.tolist(), anchored_translation=anchor, paired_touchdowns=count,
                matched_full_window=matched, endpoint_yaw_rad=float(yaw), **report)


def rank(row):
    forward = row["speed_m_s"]
    drift = abs(row["lateral_m"]) / max(row["duration_s"], .02)
    return (row["matched_full_window"], row["paired_touchdowns"],
            min(forward, .42) - .7 * drift - .04 * abs(row["endpoint_yaw_rad"]), row["duration_s"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEST / "two_step_return" / "control.npz")
    parser.add_argument("--out", type=Path, default=DEST / "recurrent_search")
    parser.add_argument("--generations", type=int, default=7)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.population < 8 or args.cycles < 2 or args.generations < 1:
        parser.error("Provide 1–8 workers, at least eight samples and at least two physical periods")
    base = json.loads(args.plan.with_name("decision.json").read_text())
    settings = (args.plan, base["entry_s"], base["period_s"], base["target_speed_m_s"])
    rng = np.random.default_rng(70508)
    trials, updates = [], []
    seeds = []
    for blend in (0., .25, .5, .75, 1.):
        for gain in (0., .04, .12, .24, .48):
            vector = np.zeros(PARAMS)
            vector[:2] = blend, gain
            seeds.extend((vector, args.cycles, anchor) for anchor in ((False, True) if gain else (False,)))
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=settings) as executor:
        trials.extend(executor.map(evaluate, seeds, chunksize=1))
        for i in range(args.generations):
            selected = sorted(trials, key=rank, reverse=True)[:min(10, 4 + i)]
            center = np.array([row["parameters"] for row in selected])
            location = rng.integers(len(center), size=args.population)
            spread = max(.09, .29 * .80**i)
            batch = center[location] + rng.normal(0., spread, (args.population, PARAMS))
            batch[:, 0] = np.clip(batch[:, 0], 0., 1.)
            batch[:, 1] = np.clip(batch[:, 1], 0., .6)
            batch[:, 2:] = np.clip(batch[:, 2:], -1.5, 1.5)
            jobs = [(v, args.cycles, bool(rng.integers(2))) for v in batch]
            trials.extend(executor.map(evaluate, jobs, chunksize=1))
            best = max(trials, key=rank)
            status = {"generation": i+1, "tested":len(trials), "touchdowns":best["paired_touchdowns"],
                      "speed_m_s":best["speed_m_s"], "lateral_m":best["lateral_m"],
                      "all_periods_safe":best["matched_full_window"]}
            updates.append(status)
            write_json(args.out / "progress.json", updates)
            print(status, flush=True)
    initialize(*settings)
    selection = max(trials, key=rank)
    vector = np.asarray(selection["parameters"])
    selected = run(vector, args.cycles, selection["anchored_translation"])
    verification = orbit.verify_route(selected, args.out / "selected_native.npz")
    write_npz(args.out / "parameters.npz", parameters=vector, anchored_translation=selection["anchored_translation"],
              heading=orbit.heading, input_state_scale=STATE_SCALE)
    result = {"scope":"Evidence from one measured light/cold/flat moving entry, followed by repeated live native solves",
              "plan_sha256":digest(args.plan), "requested_cycles":args.cycles, "selected":selection,
              "initial_seed_baseline":trials[0], "native_verification":verification, "progress":updates,
              "total_trials":len(trials), "complete_candidates":sum(r["matched_full_window"] for r in trials)}
    write_json(args.out / "decision.json", result)
    write_json(args.out / "trials.json", trials)
    print("selected", rank(selection), verification, flush=True)


if __name__ == "__main__":
    main()
