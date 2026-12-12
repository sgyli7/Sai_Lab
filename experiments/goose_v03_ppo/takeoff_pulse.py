"""Search a real two-sole lift and recovery using position targets on R3."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace, score_safety
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz


SOURCE = OUTPUT / "takeoff_round2/light_cold_2.25.npz"
BEGIN = 7.72
END = 11.0
SPACE_LOWER = np.array([7.80, .024, .04, .00, .08, .035, -.11, -.015])
SPACE_UPPER = np.array([8.38, .075, .16, .13, .36, .25, .11, .015])
INITIAL = np.array([8.04, .041, .085, .045, .18, .12, 0., 0.])
WORK = {}


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


def prepare(source, mass, hot):
    with np.load(source, allow_pickle=False) as data:
        targets = data["targets"]
    start = round(BEGIN / POLICY_DT)
    end = round(END / POLICY_DT)
    world = NativeWorld(mass, hot)
    trace = RawTrace(world)
    for target in targets[:start]:
        world.step(target, trace)
    if not score_safety(trace, world.spec)["pass"]:
        raise ValueError(f"The {mass}/{hot} input trajectory is unsafe before the pulse")
    return world, world.snapshot(), targets[:start], targets[start:end], trace


def window(w, baseline, param, observer=None):
    onset, height, rise, hold, fall, pitch_scale, pitch, settle_x = param
    sites = [w.model.site(f"{s}_foot_center").id for s in ("left", "right")]
    legs = [np.array([w.spec.names.index(f"{s}_{j}_pitch") for j in ("hip", "knee", "ankle")])
            for s in ("left", "right")]
    jacobians = np.zeros((2, 3, w.model.nv))
    scratch = mujoco.MjData(w.model)
    trace = RawTrace(w) if observer is None else observer
    issued = []
    for index, row in enumerate(baseline):
        time = BEGIN + index * POLICY_DT
        age = time - onset
        duration = rise + hold + fall
        hl = height * smooth(age / rise) * (1. - smooth((age - rise - hold) / fall))
        toe_weight = smooth((age + pitch_scale) / pitch_scale) * (1. - smooth(age / rise))
        direction = np.array([settle_x * smooth((age - rise) / .14)
                              * (1. - smooth((age - duration) / .24)), hl, pitch * toe_weight])
        command = row.copy()
        if np.any(direction):
            scratch.qpos[:] = w.data.qpos
            mujoco.mj_kinematics(w.model, scratch)
            mujoco.mj_comPos(w.model, scratch)
            for site, axes in zip(sites, legs):
                mujoco.mj_jacSite(w.model, scratch, jacobians[0], jacobians[1], site)
                columns = w.spec.qvel_adr[axes]
                sagittal = jacobians.reshape((6, -1))[np.ix_((0, 2, 4), columns)]
                residual = np.linalg.lstsq(sagittal, direction, rcond=.05)[0]
                command[axes] += np.clip(residual, -.32, .32)
        command = np.clip(command, *w.spec.command_ranges.T)
        issued.append(command)
        w.step(command, trace)
    return trace, np.asarray(issued)


def measure(trace, spec):
    # Limit the optimization metric to loads/geometries from the same solve.
    a = trace.arrays()
    t = a["time"]
    foot = a["foot_force"]
    clear = a["clearance"].min(axis=1)
    flight = (foot.max(axis=1) <= .5) & (clear > 0.) & (a["forbidden_force"] <= .5)
    edges = np.flatnonzero(np.diff(np.r_[False, flight, False].astype(int))).reshape((-1, 2))
    # Count only contiguous free-air samples bracketed by solved foot support.
    episodes = [dict(start_s=float(t[lo]), duration_s=(hi - lo) * PHYSICS_DT,
                     min_sole_clearance_m=float(clear[lo:hi].min()))
                for lo, hi in edges if lo > 0 and hi < len(t)
                and np.any(foot[:lo].sum(axis=1) > 10.) and np.any(foot[hi:].sum(axis=1) > 10.)]
    last = t >= t[-1] - .5 + 1.e-8
    up = 1. - 2. * (a["qpos"][:, 4:6]**2).sum(axis=1)
    safety = score_safety(trace, spec)
    late_load = float(foot[last].min())
    late_up = float(up[last].min())
    max_duration = max((interval["duration_s"] for interval in episodes), default=0.)
    end_speed = float(np.linalg.norm(a["qvel"][-1, :3]))
    settled = late_load > 5. and late_up >= .99 and end_speed <= .05
    gap = float(np.max(clear - 0.0001 * foot.max(axis=1)))
    violation = (max(0., safety["joint_range_excess_rad"] - .001) * 20.
                 + safety["forbidden_ground_force_peak_n"] / 1e3
                 + max(0., -safety["self_penetration_min_m"] - 1.e-6) * 100.)
    value = (int(not safety["pass"]), violation, int(not settled), -max_duration,
             -(gap - 0.005 * end_speed))
    return {"rank": value, "safety": safety, "times_with_both_soles_clear": episodes,
            "max_airborne_s": max_duration, "max_both_clearance_m": float(clear.max()),
            "minimum_final_sole_load_n": late_load, "minimum_final_upright": late_up,
            "final_root_speed_m_s": end_speed, "final_half_second_settled": settled,
            "positive_hop": bool(safety["pass"] and settled and max_duration > 0.)}


def init_worker(source):
    world, snapshot, _, baseline, _ = prepare(source, "light", False)
    WORK.update(world=world, snapshot=snapshot, baseline=baseline)


def evaluate(params):
    w = WORK["world"]
    w.restore(WORK["snapshot"])
    trace, _ = window(w, WORK["baseline"], params)
    return {"parameters": params.tolist(), **measure(trace, w.spec)}


def search(source, jobs, populations):
    rng = np.random.default_rng(2612027)
    mean = INITIAL.copy()
    scale = (SPACE_UPPER - SPACE_LOWER) * .27
    results = []
    baseline = INITIAL.copy()
    baseline[[1, 6, 7]] = 0.
    with ProcessPoolExecutor(max_workers=jobs, initializer=init_worker, initargs=(source,)) as pool:
        for index in range(populations):
            guesses = np.clip(rng.normal(mean, scale, (32, len(mean))), SPACE_LOWER, SPACE_UPPER)
            guesses[0] = baseline if not index else results[0]["parameters"]
            guesses[1] = mean
            results += list(pool.map(evaluate, guesses, chunksize=2))
            results.sort(key=lambda row: row["rank"])
            top = np.asarray([item["parameters"] for item in results[:8]])
            mean = np.clip(top.mean(axis=0), SPACE_LOWER, SPACE_UPPER)
            scale = np.maximum((SPACE_UPPER-SPACE_LOWER)*.06, top.std(axis=0)*1.35)
            print(f"calls={len(results)} safe={sum(item['safety']['pass'] for item in results)} "
                  f"safe_hops={sum(item['positive_hop'] for item in results)} "
                  f"best={results[0]['max_airborne_s']:.3f}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT / "takeoff_pulse_round2")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--populations", type=int, choices=(1, 2, 3, 4, 5, 6), default=4)
    args = parser.parse_args()
    results = search(args.source, args.workers, args.populations)
    write_json(args.out / "search.json", results)
    selected = results[0]
    replays = {}
    for mass, hot in (("light", False), ("light", True), ("heavy", False), ("heavy", True)):
        w, _, prefix, baseline, trace = prepare(args.source, mass, hot)
        trace, commands = window(w, baseline, selected["parameters"], trace)
        path = args.out / f"{mass}_{'hot' if hot else 'cold'}.npz"
        write_npz(path, **trace.arrays(), targets=np.vstack((prefix, commands)))
        replays[path.stem] = {**measure(trace, w.spec), "trace": str(path), "sha256": digest(path)}
    write_json(args.out / "summary.json", {
        "scope": "Two-foot takeoff mechanics, from actual continuous squat, not an alternating run",
        "source_sha256": digest(args.source), "selected": selected,
        "all_native_replays": replays, "candidates": len(results),
    })


if __name__ == "__main__":
    main()
