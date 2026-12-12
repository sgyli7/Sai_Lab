"""Recover prepared candidate 43 at the first bilateral loaded boundary."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from . import gait_alternate_prepared as prepared
from . import gait_alternate_release as alt
from . import gait_alternate_yaw as yaw
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import (CONTROL_LIMIT, POPULATIONS, SEED, SETTLED_SAMPLES,
                                    TAIL_TICKS, controls, first_safety_fault, replay)
from .gait_native_release_recovery import score
from .gait_retarget import feet, smooth
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


OUT = alt.OUT / "yaw_preparation/recovery_early"
WORK = {}
GUARD_HORIZON = .060
GUARD_RESERVE = .075
GUARD_CAP = .16


def guarded(world, baseline, knots, hold=0, use_guard=True):
    trace = RawTrace(world)
    sole, applied, history = [], [], []
    spec = world.spec
    axis = spec.names.index("right_hip_roll")
    hard_lower = spec.hard_ranges[axis, 0]
    lower, upper = spec.command_ranges[axis]
    actions = controls(world, baseline, knots)

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        sole.append(p)

    for k in range(len(actions) + hold):
        target = actions[min(k, len(actions) - 1)].copy()
        q = float(world.data.qpos[spec.qpos_adr[axis]])
        dq = float(world.data.qvel[spec.qvel_adr[axis]])
        forecast = q + GUARD_HORIZON * min(0., dq)
        projected_deficit = max(0., hard_lower + GUARD_RESERVE - forecast)
        correction = min(GUARD_CAP, 1.2 * projected_deficit) if use_guard else 0.
        target[axis] = np.clip(target[axis] + correction, lower, upper)
        target[5] = 0.
        world.step(target, observe)
        applied.append(target)
        history.append([q, dq, forecast, correction])
    return trace, np.array(sole), np.array(applied), np.array(history)


def prepare():
    world, approach, origin, mirror, exact = alt.begin(prepared.SOURCE)
    trials_path = prepared.OUT / "release_trials.json"
    case = next(r for r in json.loads(trials_path.read_text()) if r["index"] == 43)
    observed, original, issued = yaw.run(world, approach[-1], mirror, case["params"], 0.)
    if any(observed[key] != case[key] for key in ("loaded_touchdown_s", "recovery_cut_substeps", "first_fault")):
        raise RuntimeError("Candidate 43 native behavior changed")
    cut = observed["recovery_cut_substeps"] // SUBSTEPS
    end = cut * SUBSTEPS
    prefix = np.vstack((approach, issued[:cut]))
    fresh = NativeWorld()
    trace, _ = replay(fresh, prefix)
    old = original.arrays()
    new = trace.arrays()
    prefix_exact = all(np.array_equal(old[k][:end], new[k][-end:])
                       for k in ("qpos", "qvel", "foot_force", "clearance"))
    safety = score_safety(trace, fresh.spec)
    if not (prefix_exact and safety["pass"] and (new["foot_force"][-4:] > [10., 5.]).all()):
        raise RuntimeError("Early candidate did not reach independently confirmed loaded contact")
    u = issued[np.minimum(np.arange(cut, cut + TAIL_TICKS), len(issued) - 1)]
    elapsed = np.arange(TAIL_TICKS) * POLICY_DT
    blend = smooth((elapsed - .04) / .22)[:, None]
    baseline = u + blend * (issued[cut - 1] - u)
    touchdown = np.array(observed["touchdown_sole_x_mm"]) / 1000.
    floor = touchdown - .015
    floor[1] = max(floor[1], observed["swing_origin_x_mm"] / 1000. + .015)
    yaw.save("original_43", approach, issued, original, OUT)
    event = dict(candidate=43, source_sha=digest(prepared.SOURCE), release_trials_sha=digest(trials_path),
                 underlying_source_exact=exact, contact_replay_exact=prefix_exact,
                 touchdown_s=observed["loaded_touchdown_s"], recovery_start_s=float(fresh.data.time),
                 recovery_start_load_n=new["foot_force"][-1].tolist(),
                 original_fault=observed["first_fault"], initial_safety=safety,
                 air_release_s=observed["safe_clear_s"], swing_advance_mm=observed["airborne_forward_mm"])
    return fresh, prefix, origin, baseline, (touchdown, floor), event


def report(world, trace, sole, neutral, footprint, knots, final_samples):
    safety = score_safety(trace, world.spec)
    violations, cost, metrics = score(trace, sole, neutral, footprint, knots, final_samples)
    unsafe = (max(0., safety["joint_range_excess_rad"] / .001 - 1.)
              + max(0., safety["forbidden_ground_force_peak_n"] / .5 - 1.)
              + max(0., -safety["self_penetration_min_m"] / 1.e-6 - 1.))
    right_retreat = max(0., metrics["retreat_from_touchdown_mm"][1])
    loss = cost + .2 * right_retreat / 15.
    return dict(safety=safety, metrics=metrics, violations=violations,
                pass_gate=bool(safety["pass"] and not any(violations)),
                rank=[int(not safety["pass"]), unsafe, loss],
                first_fault=first_safety_fault(trace, world.spec))


def initialize(snapshot, baseline, origin, footprint):
    WORK.update(world=NativeWorld(), snapshot=snapshot, baseline=baseline, origin=origin, footprint=footprint)


def particle(item):
    index, knots = item
    world = WORK["world"]
    world.restore(WORK["snapshot"])
    tr, sole, _, _ = guarded(world, WORK["baseline"], knots)
    return dict(index=index, knots=knots.tolist(),
                **report(world, tr, sole, WORK["origin"], WORK["footprint"], knots, SETTLED_SAMPLES))


def search(snapshot, baseline, origin, footprint):
    rng = np.random.default_rng(SEED)
    mean, spread = np.zeros(20), np.full(20, .061)
    all_rows = []
    with ProcessPoolExecutor(2, initializer=initialize, initargs=(snapshot, baseline, origin, footprint)) as pool:
        for size in POPULATIONS:
            params = np.clip(rng.normal(mean, spread, (size, len(mean))), -CONTROL_LIMIT, CONTROL_LIMIT)
            params[0] = mean
            all_rows += list(pool.map(particle, enumerate(params, len(all_rows))))
            selected = sorted(all_rows, key=lambda row: row["rank"])[:8]
            knots = np.array([p["knots"] for p in selected])
            mean = knots.mean(axis=0)
            spread = np.maximum(.012, .65 * knots.std(axis=0) + .35 * spread)
            print(json.dumps(dict(count=len(all_rows), winner=selected[0]["index"], rank=selected[0]["rank"],
                                  admitted=sum(x["pass_gate"] for x in all_rows))), flush=True)
    return sorted(all_rows, key=lambda row: (not row["pass_gate"], row["rank"]))


def main():
    world, prefix, origin, baseline, footprint, event = prepare()
    snap = world.snapshot()
    unguarded, path, _, _ = guarded(world, baseline, np.zeros(20), use_guard=False)
    reference = report(world, unguarded, path, origin, footprint, np.zeros(20), SETTLED_SAMPLES)
    trials = search(snap, baseline, origin, footprint)
    checks = []
    for selected in trials[:8]:
        if checks and not selected["pass_gate"]:
            break
        knots = np.array(selected["knots"])
        world.restore(snap)
        hold_ticks = round(2. / POLICY_DT) if selected["pass_gate"] else 0
        tr, _, issued, history = guarded(world, baseline, knots, hold_ticks)
        fresh = NativeWorld()
        action = np.vstack((prefix, issued))
        trace, sole = replay(fresh, action)
        final_samples = hold_ticks * SUBSTEPS if hold_ticks else SETTLED_SAMPLES
        result = report(fresh, trace, sole, origin, footprint, knots, final_samples)
        samples = trace.arrays()
        exact = all(np.array_equal(samples[k][-len(tr.rows):], tr.arrays()[k])
                    for k in ("qpos", "qvel", "foot_force", "clearance"))
        if not exact:
            raise RuntimeError("Selected early recovery changed after fresh neutral replay")
        result.update(index=selected["index"], exact_search_replay=exact, hold_tested_s=hold_ticks * POLICY_DT,
                      final_sole_x_mm=(1000. * sole[-1, :, 0]).tolist(),
                      guarded_ticks=int(np.count_nonzero(history[:, -1])),
                      peak_guard_correction_rad=float(history[:, -1].max()))
        if not checks or result["pass_gate"]:
            write_npz(OUT / "selected_recovery.npz", **samples, targets=action, sole_position=sole,
                      guard_measured_q_dq_forecast_correction=history)
        checks.append(result)
        if result["pass_gate"]:
            break
    chosen = checks[-1] if checks[-1]["pass_gate"] else checks[0]
    summary = dict(event=event, unguarded_same_baseline=reference, guard_horizon_s=GUARD_HORIZON,
                   guard_reserve_rad=GUARD_RESERVE, candidates=len(trials),
                   admitted_half_s=sum(r["pass_gate"] for r in trials), selected=chosen, tested=checks)
    write_json(OUT / "decision.json", summary)
    write_json(OUT / "trials.json", trials)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
