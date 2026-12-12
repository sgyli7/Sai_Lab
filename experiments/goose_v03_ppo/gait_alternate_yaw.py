"""Isolate the loaded-to-unloaded right hip yaw command transition."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from . import gait_alternate_release as alt
from .gait_landing_recovery import (TAIL_TICKS, controls, first_safety_fault, measure, replay, search)
from .evaluate import score_safety
from .plant import NativeWorld, PHYSICS_DT, SUBSTEPS, write_json, write_npz


OUT = alt.OUT / "yaw_unload"
HORIZONS = (0., .04, .08, .12)
BLEND = .08
WORK = {}


def run(w, baseline, mirror, params, horizon=None, fixed=None):
    y = None if horizon is None else (horizon, BLEND)
    tr, sole, actions = alt.release(w, baseline, mirror, params, y, fixed)
    result = alt.assess(tr, sole, w.spec)
    if fixed is not None:
        except_yaw = np.arange(18) != w.spec.names.index("right_hip_yaw")
        n = min(len(actions), len(fixed))
        result["paired_other17_exact"] = bool(np.array_equal(actions[:n, except_yaw], fixed[:n, except_yaw]))
        result["paired_other17_ticks"] = n
    return result, tr, actions


def save(name, prefix, actions, suffix, output=OUT, mass="light"):
    world = NativeWorld(mass)
    targets = np.vstack((prefix, actions))
    tr, soles = replay(world, targets)
    a = tr.arrays()
    pre = suffix.arrays()
    if not all(np.array_equal(a[key][-len(suffix.rows):], pre[key])
               for key in ("qpos", "qvel", "foot_force", "clearance")):
        raise RuntimeError("Full independent replay changed the yaw diagnostic")
    write_npz(output / f"{name}.npz", **a, targets=targets, sole_position=soles)


def init(state, baseline, mirror, horizon):
    WORK.update(world=NativeWorld(), state=state, baseline=baseline, mirror=mirror, horizon=horizon)


def particle(item):
    index, params = item
    w = WORK["world"]
    w.restore(WORK["state"])
    result, _, _ = run(w, WORK["baseline"], WORK["mirror"], params, WORK["horizon"])
    return dict(index=index, params=params.tolist(), **result)


def rank(r):
    first = r["first_fault"]
    return (not r["eligible_release"],
            -r["safe_clear_s"],
            -r["airborne_forward_mm"],
            first is not None,
            -r["maximum_supported_clearance_mm"] if r["maximum_supported_clearance_mm"] is not None else 0.)


def cem(snapshot, baseline, mirror, horizon, params):
    rng = np.random.default_rng(alt.SEED + 11)
    mean = np.array(params)
    stdev = .23 * (alt.HIGH - alt.LOW)
    results = []
    with ProcessPoolExecutor(2, initializer=init, initargs=(snapshot, baseline, mirror, horizon)) as pool:
        for _ in range(4):
            batch = np.clip(rng.normal(mean, stdev, (32, len(mean))), alt.LOW, alt.HIGH)
            batch[0] = mean
            results += list(pool.map(particle, enumerate(batch, len(results))))
            elite = sorted(results, key=rank)[:8]
            knobs = np.array([r["params"] for r in elite])
            mean = knobs.mean(axis=0)
            stdev = np.maximum(.06*(alt.HIGH-alt.LOW), .67*knobs.std(axis=0) + .33*stdev)
            print(json.dumps(dict(searched=len(results), best=elite[0])), flush=True)
    return sorted(results, key=rank)


def recover(prefix, issued, result, neutral, output=OUT):
    cut = result["recovery_cut_substeps"] // SUBSTEPS
    safe_route = np.vstack((prefix, issued[:cut]))
    initial = NativeWorld()
    tr, _ = replay(initial, safe_route)
    if not score_safety(tr, initial.spec)["pass"]:
        raise RuntimeError("Recovery did not reach verified touchdown safely")
    touchdown = np.array(result["touchdown_sole_x_mm"]) / 1000.
    floor = touchdown - .015
    floor[1] = max(floor[1], result["swing_origin_x_mm"] / 1000. + .015)
    frame = touchdown, floor
    base = issued[np.minimum(np.arange(cut, cut + TAIL_TICKS), len(issued) - 1)]
    selected, trials = search(initial.snapshot(), base, neutral, frame, 2)
    target = np.vstack((safe_route, controls(initial, base, np.array(selected["knots_rad"]))))
    final = NativeWorld()
    trace, sole = replay(final, target)
    safety = score_safety(trace, final.spec)
    data = measure(trace, sole, neutral, frame)
    error = max(float(np.max(np.abs(np.asarray(v) - selected["metrics"][k]))) for k, v in data.items())
    if error > 1.e-7:
        raise RuntimeError("Fresh alternate recovery differs from search")
    write_npz(output / "recovered.npz", **trace.arrays(), targets=target, sole_position=sole)
    write_json(output / "recovery_trials.json", trials)
    return dict(passed=bool(safety["pass"] and selected["admission"]), metrics=data,
                safety=safety, exact_search=True, first_fault=first_safety_fault(trace, final.spec),
                takeover_s=initial.data.time, takeover_forces_n=tr.rows[-1]["foot_force"].tolist())


def main():
    src = json.loads((alt.OUT / "decision.json").read_text())
    w, prefix, neutral, mirror, match = alt.begin()
    snapshot = w.snapshot()
    baseline = prefix[-1]
    pairs, free_trials = [], []
    for name, chosen in (("best", src["selected"]), ("longest", src["longest_clearance"])):
        params = chosen["parameters"]
        w.restore(snapshot)
        base, trace, control = run(w, baseline, mirror, params)
        save(f"{name}_original", prefix, control, trace)
        pair = dict(source=name, params=params, baseline=base, exact17=[], five_dof=[])
        for horizon in HORIZONS:
            w.restore(snapshot)
            fixed, fixed_trace, fixed_actions = run(w, baseline, mirror, params, horizon, control)
            if horizon == 0.:
                save(f"{name}_yaw_anchor_exact17", prefix, fixed_actions, fixed_trace)
            pair["exact17"].append(dict(horizon_s=horizon, **fixed))
            w.restore(snapshot)
            free, _, _ = run(w, baseline, mirror, params, horizon)
            row = dict(source=name, params=params, horizon_s=horizon, **free)
            pair["five_dof"].append(row)
            free_trials.append(row)
        pairs.append(pair)
    best = min(free_trials, key=rank)
    recovered = None
    searched = []
    no_original_yaw_fault = [x for x in free_trials
                             if x["first_fault"] is None or x["first_fault"]["axis"] != "right_hip_yaw"]
    if no_original_yaw_fault:
        seed = min(no_original_yaw_fault, key=rank)
        searched = cem(snapshot, baseline, mirror, seed["horizon_s"], seed["params"])
        chosen = dict(horizon_s=seed["horizon_s"], **searched[0])
        best = min((best, chosen), key=rank)
        write_json(OUT / "search_trials.json", searched)
    w.restore(snapshot)
    observed, trace, issued = run(w, baseline, mirror, best["params"], best["horizon_s"])
    save("selected", prefix, issued, trace)
    if observed["eligible_release"]:
        recovered = recover(prefix, issued, observed, neutral)
    results = dict(prefix_exact=match, duration_limit_s=alt.COUNT*.020, blend_s=BLEND,
                   pairs=pairs, search_cases=len(searched), selected=best, recovery=recovered,
                   search_first_faults=dict(Counter((r["first_fault"]["axis"] or "contact")
                                                    if r["first_fault"] else "none" for r in searched)))
    write_json(OUT / "decision.json", results)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
