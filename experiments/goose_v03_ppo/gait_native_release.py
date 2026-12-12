"""Search the release of a lightly loaded foot with actual native solves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz


SOURCE = OUTPUT / "contact_id_teacher/power_aware_release/supply_hold_400/trace.npz"
TAKEOVER = 10.26
RECOVERY_INPUT = 9.98
LEG_REQUEST = np.array([.17, .34, -.01, .025, .02, -.035, 0., 0., 0., 0., 0.])
LIMIT_LO = np.array([.08, .20, -.08, .002, -.045, -.16, -.11, -.11, -.15, -.14, -.10])
LIMIT_HI = np.array([.30, .65, .06, .080, .065, .10, .11, .11, .15, .14, .10])
TICKS = 48
WORKER = {}


def prepare(source, mass="light"):
    w = NativeWorld(mass)
    trace = RawTrace(w)
    with np.load(source, allow_pickle=False) as data:
        recorded, original = data["targets"], data["qpos"]
    first = round(TAKEOVER / POLICY_DT)
    for action in recorded[:first]:
        w.step(action, trace)
    matched_reference = np.array_equal(trace.arrays()["qpos"], original[:first * 4])
    if (mass == "light" and not matched_reference) or not score_safety(trace, w.spec)["pass"]:
        raise RuntimeError("Native takeover does not reproduce the safe source prefix")
    tail_index = np.minimum(first + np.arange(TICKS), round(10.42 / POLICY_DT))
    nominal = recorded[tail_index]
    ending = recorded[round(RECOVERY_INPUT / POLICY_DT) - 1]
    return w, trace, recorded[:first], nominal, ending


def load_worker(source, mass):
    w, _, _, baseline, ending = prepare(source, mass)
    WORKER.update(world=w, start=w.snapshot(), baseline=baseline, ending=ending)


def replay(w, baseline, ending, params, trace=None):
    lift, plant, dx, dz, dy, pitch, yaw_trim, roll, knee, ap, ar = params
    trace = RawTrace(w) if trace is None else trace
    start_row = len(trace.rows)
    commands = []
    soles = []
    spec = w.spec
    scratch = mujoco.MjData(w.model)
    site = trace.sites[0]
    left = np.arange(12, 18)
    right = [spec.names.index(f"right_{name}") for name in
             ("hip_roll", "knee_pitch", "ankle_pitch", "ankle_roll")]
    jp = np.empty((3, w.model.nv))
    jr = np.empty_like(jp)

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        soles.append(p)

    for k, nominal in enumerate(baseline):
        time = k * POLICY_DT
        push = smooth(time / lift)
        down = smooth((time - lift) / (plant - lift))
        relax = smooth((time - plant) / .34)
        amount = push * (1. - down)
        # Move the swing foot in its sagittal/lateral coordinates. This
        # acceleration comes from leg commands and only actual physics is scored.
        reach = smooth((time - .5 * lift) / (plant - .5 * lift))
        displacement = np.array([dx * reach, dy * push, dz * amount, pitch * amount])
        scratch.qpos[:] = w.data.qpos
        mujoco.mj_kinematics(w.model, scratch)
        mujoco.mj_comPos(w.model, scratch)
        mujoco.mj_jacSite(w.model, scratch, jp, jr, site)
        j = spec.qvel_adr[left]
        orient = .075
        matrix = np.vstack((jp[:, j], orient * jr[1, j], .047 * np.eye(6)))
        objective = np.r_[displacement[:3], orient * displacement[3], np.zeros(6)]
        change = np.linalg.lstsq(matrix, objective, rcond=None)[0]
        target = (1. - relax) * nominal + relax * ending
        target[left] += np.clip(change, -.33, .33)
        target[left[0]] += yaw_trim * push
        target[right] += push * (1. - .65 * relax) * np.array([roll, knee, ap, ar])
        target = np.clip(target, *spec.command_ranges.T)
        target[5] = 0.
        commands.append(target)
        w.step(target, observe)
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-4:]
        if first_safety_fault(recent, spec) is not None:
            break
    return trace, np.asarray(commands), np.asarray(soles), start_row


def measure(trace, soles, start, spec):
    rows = trace.rows[start:]
    current = RawTrace.__new__(RawTrace)
    current.rows = rows
    fault = first_safety_fault(current, spec)
    safety = score_safety(current, spec)
    count = len(rows)
    if fault:
        count = next(i for i, row in enumerate(rows)
                     if row["time"] + PHYSICS_DT >= fault["solved_time_s"] - 1.e-8)
    forces = np.array([row["foot_force"] for row in rows[:count]]) if count else np.zeros((1, 2))
    clear = np.array([row["clearance"][0] for row in rows[:count]]) if count else np.zeros(1)
    masks = (forces[:, 0] < .5) & (forces[:, 1] > 10.) & (clear > .005)
    transitions = np.flatnonzero(np.diff(np.r_[False, masks, False])).reshape(-1, 2)
    lo, hi = max(transitions, key=lambda two: two[1] - two[0]) if len(transitions) else (0, 0)
    landed = np.flatnonzero((forces[hi:, 0] > 5.) & (forces[hi:, 1] > 10.)) if hi > lo else []
    touchdown = hi + landed[0] if len(landed) else None
    advance = float((soles[touchdown, 0, 0] - soles[lo, 0, 0]) * 1000) if touchdown is not None else 0.
    end_rows = rows[-60:]
    settled_force = min(float(np.min(r["foot_force"])) for r in end_rows)
    end_up = min(float(1.-2.*np.square(r["qpos"][4:6]).sum()) for r in end_rows)
    support = (forces[:, 1] > 10.)
    clearance_index = int(np.argmax(np.where(support, clear - .00008 * forces[:, 0], -1.)))
    effective_height = float(clear[clearance_index] - .00008 * forces[clearance_index, 0])
    duration = (hi - lo) * PHYSICS_DT
    positive = bool(safety["pass"] and duration >= .04 and advance >= 30.
                    and settled_force > 5. and end_up >= .97)
    span = duration + min(advance / 1000., .06)
    rank = (int(not safety["pass"]), int(not positive), -span, -effective_height,
            max(0., 5. - settled_force) / 100.)
    return {"rank": rank, "safety": safety, "first_fault": fault, "safe_release_s": duration,
            "highest_supported_clearance_mm": float(1000 * clear[support].max()) if support.any() else None,
            "effective_height_mm": effective_height * 1000,
            "min_left_force_n": float(forces[support, 0].min()) if support.any() else None,
            "forward_advance_from_air_to_loaded_step_mm": advance,
            "end_forward_from_start_mm": float((soles[-1, 0, 0] - soles[0, 0, 0])*1000),
            "minimum_final_0_3s_bilateral_n": settled_force, "minimum_final_upright": end_up,
            "positive_step": positive}


def evaluate(params):
    w = WORKER["world"]
    w.restore(WORKER["start"])
    trace, _, soles, start = replay(w, WORKER["baseline"], WORKER["ending"], params)
    return {"parameters": params.tolist(), **measure(trace, soles, start, w.spec)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT / "gait_native_release_round2")
    parser.add_argument("--mass", choices=("light", "heavy"), default="light")
    parser.add_argument("--populations", choices=range(1, 9), type=int, default=6)
    parser.add_argument("--workers", choices=(1, 2), type=int, default=2)
    args = parser.parse_args()
    rng = np.random.default_rng(26120297)
    origin = LEG_REQUEST.copy()
    spread = .27 * (LIMIT_HI - LIMIT_LO)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_worker, initargs=(args.source, args.mass)) as pool:
        for turn in range(args.populations):
            seeds = np.clip(rng.normal(origin, spread, size=(32, len(origin))), LIMIT_LO, LIMIT_HI)
            seeds[:, 1] = np.maximum(seeds[:, 1], seeds[:, 0] + .06)
            seeds[0] = rows[0]["parameters"] if turn else origin
            rows.extend(pool.map(evaluate, seeds, chunksize=2))
            rows.sort(key=lambda case: case["rank"])
            best = np.asarray([case["parameters"] for case in rows[:6]])
            origin = best.mean(axis=0)
            spread = np.maximum(.06 * (LIMIT_HI - LIMIT_LO), 1.35 * best.std(axis=0))
            print(f"trials={len(rows)} positives={sum(case['positive_step'] for case in rows)} "
                  f"safe_air={rows[0]['safe_release_s']} best_clear={rows[0]['highest_supported_clearance_mm']}", flush=True)
    w, trace, prefix, baseline, ending = prepare(args.source, args.mass)
    selected = rows[0]["parameters"]
    trace, targets, soles, start = replay(w, baseline, ending, selected, trace)
    report = measure(trace, soles, start, w.spec)
    if report["rank"] != rows[0]["rank"]:
        raise RuntimeError("Selected plant response differs when replayed from original neutral")
    write_npz(args.output / "best_native.npz", **trace.arrays(),
              targets=np.vstack((prefix, targets)), release_sole_positions=soles)
    write_json(args.output / "trials.json", rows)
    write_json(args.output / "summary.json", {
        "scope": "Release from an original continuous native state, one nominal cold case", "mass": args.mass,
        "source_sha256": digest(args.source), "takeover_s": TAKEOVER, "trials": len(rows),
        "safe_trials": sum(r["safety"]["pass"] for r in rows),
        "positive_steps": sum(r["positive_step"] for r in rows), "selected": report,
    })


if __name__ == "__main__":
    main()
