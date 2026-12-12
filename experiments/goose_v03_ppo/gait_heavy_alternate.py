"""Test measured alternate right swing in the verified heavy post-left world."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from . import gait_alternate_release as alt
from . import gait_alternate_yaw as yaw
from . import gait_heavy_native_release as heavy
from .gait_alternate_prepared import fault_details
from .plant import NativeWorld, digest, write_json


SOURCE = heavy.ROOT / "heavy_preload/second_support_yaw/trial_02.npz"
OUT = heavy.ROOT / "heavy_preload/alternate"
LOW = alt.LOW.copy()
HIGH = alt.HIGH.copy()
LOW[4], HIGH[4] = -.020, .038
SEED = 261202688
WORK = {}


def init(state, nominal, mirror):
    WORK.update(world=NativeWorld("heavy"), state=state, nominal=nominal, mirror=mirror)


def particle(item):
    index, anchored, params = item
    world = WORK["world"]
    world.restore(WORK["state"])
    data, _, _ = yaw.run(world, WORK["nominal"], WORK["mirror"], params, 0. if anchored else None)
    return dict(index=index, yaw_anchored=anchored, parameters=params.tolist(), **data)


def order(result):
    base = heavy.rank(result)
    if result["eligible_release"]:
        return base
    return (True, 0., -result["safe_clear_s"], -result["airborne_forward_mm"],
            base[-1], result["first_fault"] is not None)


def optimize(snapshot, nominal, mirror, params):
    rng = np.random.default_rng(SEED)
    means = {mode: np.clip(np.array(params), LOW, HIGH) for mode in (False, True)}
    spreads = {mode: .27 * (HIGH - LOW) for mode in means}
    reports = []
    with ProcessPoolExecutor(2, initializer=init, initargs=(snapshot, nominal, mirror)) as pool:
        for _ in range(6):
            inputs = []
            for mode in means:
                seeds = np.clip(rng.normal(means[mode], spreads[mode], (16, len(LOW))), LOW, HIGH)
                seeds[0] = means[mode]
                inputs.extend((mode, seed) for seed in seeds)
            tasks = [(len(reports) + i, mode, seed) for i, (mode, seed) in enumerate(inputs)]
            reports += list(pool.map(particle, tasks))
            for mode in means:
                elite = sorted((r for r in reports if r["yaw_anchored"] == mode), key=order)[:7]
                p = np.array([r["parameters"] for r in elite])
                means[mode] = p.mean(axis=0)
                spreads[mode] = np.maximum(.07 * (HIGH - LOW), .67 * p.std(axis=0) + .33 * spreads[mode])
            best = min(reports, key=order)
            print(f"searched={len(reports)} best={best['index']} clear_s={best['safe_clear_s']} "
                  f"qualifying={sum(r['eligible_release'] for r in reports)}", flush=True)
    return sorted(reports, key=order)


def main():
    world, prefix, neutral, mirror, exact = alt.begin(SOURCE, "heavy")
    left, right = [world.spec.names.index(f"{side}_hip_yaw") for side in ("left", "right")]
    q = world.data.qpos[world.spec.qpos_adr[[left, right]]]
    reserve = [q[0] - world.spec.hard_ranges[left, 0], world.spec.hard_ranges[right, 1] - q[1]]
    light = json.loads((alt.OUT / "yaw_preparation/release/decision.json").read_text())["selected"]
    reports = optimize(world.snapshot(), prefix[-1], mirror, light["params"])
    best = reports[0]
    selected, trace, controls = yaw.run(world, prefix[-1], mirror, best["parameters"],
                                        0. if best["yaw_anchored"] else None)
    if any(selected[k] != best[k] for k in selected):
        raise RuntimeError("Heavy search changed in the actual continuous world")
    yaw.save("selected_release", prefix, controls, trace, OUT, "heavy")
    recovery = heavy.recover(prefix, controls, selected, neutral, "heavy", OUT, swing=1) if best["eligible_release"] else None
    hold = heavy.verify_hold(selected, "heavy", OUT) if recovery and recovery["physical_half_second_pass"] else None
    distinction = {}
    for mode in (False, True):
        rows = [r for r in reports if r["yaw_anchored"] == mode]
        distinction[str(mode)] = dict(eligible_release=sum(r["eligible_release"] for r in rows), best=min(rows, key=order),
                                      faults=dict(Counter((r["first_fault"]["axis"] or "contact")
                                                          if r["first_fault"] else "none" for r in rows)))
    summary = dict(source_sha=digest(SOURCE), exact_prefix=exact, source_yaw_reserve_rad=reserve,
                   searched=len(reports), qualified=sum(r["eligible_release"] for r in reports),
                   observed_loaded_landings=sum(r["loaded_touchdown_s"] is not None for r in reports),
                   observed_safe_contact_boundaries=sum(r["recovery_cut_substeps"] is not None for r in reports),
                   maximum_airborne_forward_mm=max(r["airborne_forward_mm"] for r in reports),
                   comparison=distinction, selected=best, recovery=recovery, hold=hold,
                   fault_angles=fault_details(trace, world.spec, selected["first_fault"]))
    write_json(OUT / "release_trials.json", reports)
    write_json(OUT / "decision.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
