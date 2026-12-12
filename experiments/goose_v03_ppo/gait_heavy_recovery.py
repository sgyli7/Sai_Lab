"""Retain the measured heavy-model landing and search only its recovery."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import gait_native_release_recovery as recovery
from .evaluate import score_safety
from .gait_landing_recovery import (CONTROL_LIMIT, POPULATIONS, SETTLED_SAMPLES, TAIL_TICKS,
                                    controls, first_safety_fault, replay)
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT = OUTPUT / "gait_native_release_round2"
SOURCE = ROOT / "recenter_corners/heavy_cold_flat.npz"


def setup(snapshot, baseline, initial_com, region):
    recovery.WORK.update(world=NativeWorld(snapshot["mass"], snapshot["hot"]), state=snapshot,
                         baseline=baseline, initial_com=initial_com, footprint=region)


def prepare(source, more_ticks):
    with np.load(source, allow_pickle=False) as raw:
        controls_on_tape = raw["targets"].copy()
        time, qpos, qvel, force, clearance, feet = (raw[k] for k in
            ("time", "qpos", "qvel", "foot_force", "clearance", "sole_position"))
    air = ((time >= 10.10) & (time < 10.90) & (force[:, 0] < .5)
           & (force[:, 1] > 10.) & (clearance[:, 0] > .005))
    air_edges = np.flatnonzero(np.diff(np.r_[False, air, False])).reshape(-1, 2)
    begin, finish = max(air_edges, key=lambda bounds: bounds[1] - bounds[0])
    loaded = (force[:, 0] > 5.) & (force[:, 1] > 10.) & (np.arange(len(time)) >= finish)
    intervals = np.flatnonzero(np.diff(np.r_[False, loaded, False])).reshape(-1, 2)
    for touchdown, end in intervals:
        boundary = ((touchdown + 4 + SUBSTEPS - 1) // SUBSTEPS + more_ticks) * SUBSTEPS
        if boundary <= end:
            break
    else:
        raise RuntimeError("No measured bilateral touchdown before the requested control boundary")
    prefix = controls_on_tape[:boundary // SUBSTEPS]
    w = NativeWorld("heavy", False)
    neutral = w.data.subtree_com[w.model.body("torso").id].copy()
    trace, _ = replay(w, prefix)
    measured = trace.arrays()
    if not (np.array_equal(qpos[:boundary], measured["qpos"])
            and np.array_equal(qvel[:boundary], measured["qvel"])
            and score_safety(trace, w.spec)["pass"]):
        raise RuntimeError("Heavy release and touchdown did not replay safely")
    touchdown_sites = feet[touchdown, :, 0]
    floor = touchdown_sites - .015
    floor[0] = max(floor[0], feet[begin, 0, 0] + .010)
    complete = boundary // SUBSTEPS
    next_ticks = np.minimum(np.arange(complete, complete + TAIL_TICKS), len(controls_on_tape) - 1)
    baseline = controls_on_tape[next_ticks]
    return w, prefix, baseline, neutral, (touchdown_sites, floor), {
        "air_s": (finish - begin) * PHYSICS_DT,
        "true_touchdown_s": float(time[touchdown] + PHYSICS_DT),
        "left_advance_in_air_mm": float(1000 * (feet[touchdown, 0, 0] - feet[begin, 0, 0])),
        "takeover_s": boundary * PHYSICS_DT,
        "takeover_loads_n": measured["foot_force"][-1].tolist(),
        "footmarks_at_touchdown_m": touchdown_sites.tolist(),
    }


def search(w, baseline, initial, region, workers):
    rng = np.random.default_rng(26120285)
    center = np.zeros(20)
    spread = np.full(20, .060)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=setup,
                             initargs=(w.snapshot(), baseline, initial, region)) as pool:
        for count in POPULATIONS:
            candidates = np.clip(rng.normal(center, spread, (count, 20)), -CONTROL_LIMIT, CONTROL_LIMIT)
            candidates[0] = center
            rows += list(pool.map(recovery.assess, enumerate(candidates, len(rows)), chunksize=2))
            rows.sort(key=lambda row: row["key"])
            elite = np.asarray([row["knots_rad"] for row in rows[:8]])
            center = elite.mean(axis=0)
            spread = np.maximum(.012, .65 * elite.std(axis=0) + .35 * spread)
            print(f"through {len(rows)} trials, recovered={sum(r['admitted'] for r in rows)}", flush=True)
    return rows


def run(source, output, workers, extra_ticks):
    w, prefix, baseline, initial, region, event = prepare(source, extra_ticks)
    rows = search(w, baseline, initial, region, workers)
    write_json(output / "search.json", rows)
    best = rows[0]
    knots = np.asarray(best["knots_rad"])
    future = controls(w, baseline, knots)
    tail = np.repeat(future[-1:], round(2. / POLICY_DT), axis=0) if best["admitted"] else future[:0]
    targets = np.vstack((prefix, future, tail))
    states = {}
    previous = None
    for hot in ((False, True) if best["admitted"] else (False,)):
        plant = NativeWorld("heavy", hot)
        trace, marks = replay(plant, targets)
        arrays = trace.arrays()
        sample_window = round(2. / PHYSICS_DT) if len(tail) else SETTLED_SAMPLES
        violations, cost, metrics = recovery.score(trace, marks, initial, region, knots, sample_window)
        safety = score_safety(trace, plant.spec)
        condition = "hot" if hot else "cold"
        path = output / f"heavy_{condition}.npz"
        write_npz(path, **arrays, targets=targets, sole_position=marks)
        states[condition] = {"diagnostic_hold_pass": bool(len(tail) and safety["pass"] and not any(violations)),
                             "safety": safety, "first_fault": first_safety_fault(trace, plant.spec),
                             "metrics": metrics, "cost": cost, "violations": violations,
                             "identical_cold_qpos_and_qvel": None if previous is None else all(
                                 np.array_equal(previous[k], arrays[k]) for k in ("qpos", "qvel")),
                             "trace_sha256": digest(path)}
        previous = arrays
    result = {"scope": "Heavy physical landing recovery from actual earlier verified commands",
              "source_sha256": digest(source), "native_event": event, "short_recoveries": sum(
                  row["admitted"] for row in rows), "candidates": len(rows), "selected_trial": best["index"],
              "full_replay": states}
    write_json(output / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT / "recenter_heavy_recovery")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--extra-takeover-ticks", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    run(args.source, args.output, args.workers, args.extra_takeover_ticks)
