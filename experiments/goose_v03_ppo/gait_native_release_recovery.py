"""Recover the two measured native left-foot releases without changing their prefix."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .evaluate import score_safety
from .gait_landing_recovery import (CONTROL_LIMIT, POPULATIONS, SEED, SETTLED_SAMPLES,
                                    TAIL_TICKS, controls, first_safety_fault, measure, replay)
from .gait_native_release import SOURCE, prepare, replay as source_release
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT = OUTPUT / "gait_native_release_round2"
OUT = ROOT / "recovery"
TRIALS = (0, 8)
HOLD_S = 2.
WORK = {}


def prepare_case(index, row):
    world, source_trace, approach, baseline, finish = prepare(SOURCE)
    source_trace, release, source_soles, start = source_release(world, baseline, finish, row["parameters"], source_trace)
    original = np.vstack((approach, release))
    expected = source_trace.arrays()
    if index == 0:
        with np.load(ROOT / "best_native.npz") as saved:
            if not (np.array_equal(saved["targets"], original) and np.array_equal(saved["qpos"], expected["qpos"])):
                raise RuntimeError("Best native release source changed")
    forces = expected["foot_force"][start:]
    clearance = expected["clearance"][start:, 0]
    air = (forces[:, 0] < .5) & (forces[:, 1] > 10.) & (clearance > .005)
    spans = np.flatnonzero(np.diff(np.r_[False, air, False])).reshape(-1, 2)
    air_lo, air_hi = max(spans, key=lambda bounds: bounds[1] - bounds[0])
    loaded = (forces[:, 0] > 5.) & (forces[:, 1] > 10.)
    loaded[:air_hi] = False
    bouts = np.flatnonzero(np.diff(np.r_[False, loaded, False])).reshape(-1, 2)
    contact, end = next((lo, hi) for lo, hi in bouts if hi - lo >= 6)
    # First control boundary in the sustained bout after at least four solved
    # bilateral substeps, preserving native integration and driver history.
    absolute_boundary = ((start + contact + 4 + SUBSTEPS - 1) // SUBSTEPS) * SUBSTEPS
    if absolute_boundary > start + end:
        raise RuntimeError("Sustained touchdown has no eligible native control boundary")
    prefix = original[:absolute_boundary // SUBSTEPS]
    fresh = NativeWorld()
    torso = fresh.model.body("torso").id
    neutral_com = fresh.data.subtree_com[torso].copy()
    trace, _ = replay(fresh, prefix)
    actual = trace.arrays()
    exact = all(np.array_equal(actual[k], expected[k][:absolute_boundary])
                for k in ("qpos", "qvel", "foot_force", "clearance"))
    if not exact or not score_safety(trace, fresh.spec)["pass"]:
        raise RuntimeError("Recovery prefix failed independent safe replay")
    stop = absolute_boundary // SUBSTEPS
    commands = original[np.minimum(np.arange(stop, stop + TAIL_TICKS), len(original) - 1)]
    touchdown = source_soles[contact, :, 0]
    swing_origin = source_soles[air_lo, 0, 0]
    floor = touchdown - .015
    floor[0] = max(floor[0], swing_origin + .010)
    event = dict(source_index=index, sorted_trial_parameters=row["parameters"],
                 clear_air_duration_s=float((air_hi - air_lo) * PHYSICS_DT),
                 clear_air_peak_mm=float(1000. * clearance[air_lo:air_hi].max()),
                 touchdown_s=float((start + contact + 1) * PHYSICS_DT),
                 touchdown_force_n=forces[contact].tolist(),
                 sustained_first_bout_s=float((end - contact) * PHYSICS_DT),
                 takeover_s=float(fresh.data.time), takeover_force_n=actual["foot_force"][-1].tolist(),
                 touchdown_sole_x_mm=(1000. * touchdown).tolist(),
                 initial_clear_swing_x_mm=float(1000. * swing_origin),
                 swing_advance_at_touchdown_mm=float(1000. * (touchdown[0] - swing_origin)),
                 exact_prefix=exact)
    return fresh, prefix, commands, neutral_com, (touchdown, floor), event


def score(trace, positions, initial_com, footprint, knots, sample_count):
    metrics = measure(trace, positions, initial_com, footprint)
    if sample_count != SETTLED_SAMPLES:
        rows = trace.rows[-sample_count:]
        velocity = np.array([r["qvel"][:6] for r in rows])
        quat = np.array([r["qpos"][3:7] for r in rows])
        force = np.array([r["foot_force"] for r in rows])
        metrics["hold_2s"] = {
            "minimum_foot_force_n": force.min(axis=0).tolist(),
            "max_speed_m_s": float(np.linalg.norm(velocity[:, :3], axis=1).max()),
            "max_angular_rad_s": float(np.linalg.norm(velocity[:, 3:6], axis=1).max()),
            "max_torso_tilt_deg": float(np.rad2deg(np.arccos(
                np.clip(1. - 2. * np.square(quat[:, 1:3]).sum(axis=1), -1., 1.))).max()),
            "sole_x_retreat_from_touchdown_mm": (1000. * (footprint[0] - positions[-1, :, 0])).tolist(),
            "max_sole_drift_mm": (1000. * np.linalg.norm(positions[-sample_count:, :, :2] -
                                                       positions[-sample_count, :, :2], axis=2).max(axis=0)).tolist(),
        }
    g = metrics
    violation = [1. - g["bilateral_fraction"],
                 max(0., g["max_torso_tilt_deg"] / 11.5 - 1.),
                 max(0., g["max_root_speed_m_s"] / .08 - 1.),
                 max(0., g["max_root_angular_rad_s"] / .55 - 1.),
                 max(0., -min(g["sole_position_margin_mm"]) / 15.)]
    if "hold_2s" in g:
        hold = g["hold_2s"]
        violation += [max(0., (10. - min(hold["minimum_foot_force_n"])) / 10.),
                      max(0., hold["max_speed_m_s"] / .08 - 1.),
                      max(0., hold["max_angular_rad_s"] / .55 - 1.),
                      max(0., hold["max_torso_tilt_deg"] / 11.5 - 1.),
                      max(0., max(hold["max_sole_drift_mm"]) / 5. - 1.)]
    loss = (8. * violation[0] + 3. * sum(violation[1:]) + .3 * g["mean_torso_tilt_deg"] / 11.5
            + .20 * g["rms_root_speed_m_s"] / .08 + .20 * g["rms_root_angular_rad_s"] / .55
            + .35 * max(0., g["retreat_from_touchdown_mm"][0]) / 15.
            + .07 * g["mean_com_lateral_offset_mm"] / 30. + .06 * float(np.linalg.norm(knots)))
    return tuple(violation), float(loss), metrics


def init_worker(state, baseline, initial_com, footprint):
    WORK.update(world=NativeWorld(), state=state, baseline=baseline, initial_com=initial_com, footprint=footprint)


def assess(item):
    index, knots = item
    w = WORK["world"]
    w.restore(WORK["state"])
    trace, sole = replay(w, controls(w, WORK["baseline"], knots))
    safety = score_safety(trace, w.spec)
    violations, loss, metrics = score(trace, sole, WORK["initial_com"], WORK["footprint"], knots, SETTLED_SAMPLES)
    unsafe = (max(0., safety["joint_range_excess_rad"] / .001 - 1.)
              + max(0., safety["forbidden_ground_force_peak_n"] / .5 - 1.)
              + max(0., -safety["self_penetration_min_m"] / 1.e-6 - 1.))
    return dict(index=index, knots_rad=knots.tolist(), safety=safety, metrics=metrics,
                admitted=bool(safety["pass"] and not any(violations)), violations=violations,
                key=[int(not safety["pass"]), unsafe, loss])


def recover(index, row):
    world, prefix, baseline, initial_com, footprint, event = prepare_case(index, row)
    rng = np.random.default_rng(SEED)
    mean, stdev = np.zeros(20), np.full(20, .060)
    reports = []
    with ProcessPoolExecutor(2, initializer=init_worker,
                             initargs=(world.snapshot(), baseline, initial_com, footprint)) as pool:
        for size in POPULATIONS:
            particles = np.clip(rng.normal(mean, stdev, (size, len(mean))), -CONTROL_LIMIT, CONTROL_LIMIT)
            particles[0] = mean
            reports += list(pool.map(assess, enumerate(particles, len(reports))))
            elite = sorted(reports, key=lambda r: r["key"])[:8]
            knots = np.array([r["knots_rad"] for r in elite])
            mean = knots.mean(axis=0)
            stdev = np.maximum(.012, .65 * knots.std(axis=0) + .35 * stdev)
    ordered = sorted(reports, key=lambda r: (not r["admitted"], r["key"]))
    checked = []
    for chosen in ordered[:8]:
        if checked and not chosen["admitted"]:
            break
        knots = np.array(chosen["knots_rad"])
        targets = np.vstack((prefix, controls(world, baseline, knots)))
        sample_count = SETTLED_SAMPLES
        if chosen["admitted"]:
            targets = np.vstack((targets, np.repeat(targets[-1:], round(HOLD_S / POLICY_DT), axis=0)))
            sample_count = round(HOLD_S / PHYSICS_DT)
        fresh = NativeWorld()
        trace, sole = replay(fresh, targets)
        safety = score_safety(trace, fresh.spec)
        violations, loss, metrics = score(trace, sole, initial_com, footprint, knots, sample_count)
        end = (len(prefix) + TAIL_TICKS) * SUBSTEPS
        original = type(trace).__new__(type(trace))
        original.rows = trace.rows[:end]
        _, _, replay_recovery = score(original, sole[:end], initial_com, footprint, knots, SETTLED_SAMPLES)
        if max(float(np.max(np.abs(np.array(v) - np.array(chosen["metrics"][k]))))
               for k, v in replay_recovery.items()) > 1.e-7:
            raise RuntimeError("Full-world recovery did not reproduce the snapshot search")
        case = dict(chosen=chosen["index"], recovery_half_s_pass=chosen["admitted"],
                    final_hold_s=HOLD_S if chosen["admitted"] else 0.,
                    pass_full_hold=bool(chosen["admitted"] and safety["pass"] and not any(violations)),
                    safety=safety, metrics=metrics, violations=violations, final_recovery_cost=loss,
                    first_fault=first_safety_fault(trace, fresh.spec),
                    final_sole_x_mm=(1000. * sole[-1, :, 0]).tolist(),
                    final_swing_x_gain_from_air_start_mm=float(sole[-1, 0, 0] * 1000.
                                                               - event["initial_clear_swing_x_mm"]))
        if not checked or case["pass_full_hold"]:
            write_npz(OUT / f"trial_{index}_selected.npz", **trace.arrays(),
                      targets=targets, sole_position=sole, prefix_ticks=len(prefix))
        checked.append(case)
        if case["pass_full_hold"]:
            break
    report = dict(event=event, candidates=len(reports), admitted_half_s=sum(r["admitted"] for r in reports),
                  selected=checked[-1] if checked[-1]["pass_full_hold"] else checked[0],
                  inspected_extension=checked)
    write_json(OUT / f"trial_{index}.json", report)
    write_json(OUT / f"trial_{index}_particles.json", reports)
    print(json.dumps(report), flush=True)
    return report


def main():
    path = ROOT / "trials.json"
    rows = json.loads(path.read_text())
    reports = [recover(idx, rows[idx]) for idx in TRIALS]
    write_json(OUT / "decision.json", dict(reports=reports, trials_sha256=digest(path),
                                          passed_hold_2s=sum(r["selected"]["pass_full_hold"] for r in reports)))


if __name__ == "__main__":
    main()
