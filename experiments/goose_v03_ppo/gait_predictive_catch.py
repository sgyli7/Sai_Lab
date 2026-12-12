"""Recover the faster native right landing using the safeguarded recovery shape."""

import json

import numpy as np

from .evaluate import score_safety
from .gait_heavy_native_release import verify_hold
from .gait_landing_recovery import TAIL_TICKS, controls, first_safety_fault, measure, replay, search
from .gait_pace_probe import contacts
from .gait_retarget import smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT = OUTPUT / "gait_predictive_round2/transfer_tempo/rate_1.75"
SOURCE = ROOT / "replanned/trace.npz"
REFERENCE = (OUTPUT / "gait_native_release_round2/fused_heading_round2/release/"
             "recenter_after_right/hold_trim/shortest_pass.npz")
OUT = ROOT / "catch"


def load(path):
    with np.load(path) as src:
        return {k: src[k] for k in ("time", "qpos", "qvel", "foot_force", "clearance", "sole_position", "targets")}


def right_landing(a):
    right = [event for event in contacts(a, a["sole_position"], len(a["time"]))
             if event["foot"] == "right" and event["site_forward_unload_to_touchdown_mm"] > 30.]
    if not right:
        raise RuntimeError("No true right touchdown")
    event = right[0]
    i = round(event["pre_solve_touchdown_s"] / PHYSICS_DT)
    bilateral = (a["foot_force"] > 10.).all(axis=1)
    bilateral[:i] = False
    edges = np.flatnonzero(np.diff(np.r_[False, bilateral, False])).reshape(-1, 2)
    for start, end in edges:
        cut = ((start + 4 + SUBSTEPS - 1) // SUBSTEPS) * SUBSTEPS
        if end - start >= 4 and cut <= end:
            return i, cut, event
    raise RuntimeError("No fully loaded control boundary after right touchdown")


def main():
    source, reference = load(SOURCE), load(REFERENCE)
    landing, boundary, event = right_landing(source)
    _, ref_bound, ref_event = right_landing(reference)
    tick = boundary // SUBSTEPS
    ref_tick = ref_bound // SUBSTEPS
    prefix = source["targets"][:tick]
    w = NativeWorld()
    neutral = w.data.subtree_com[w.model.body("torso").id].copy()
    trace, _ = replay(w, prefix)
    raw = trace.arrays()
    exact = {k: bool(np.array_equal(raw[k], source[k][:boundary]))
             for k in ("qpos", "qvel", "foot_force", "clearance")}
    safety = score_safety(trace, w.spec)
    if not all(exact.values()) or not safety["pass"]:
        raise RuntimeError("Failed original native prefix replay")
    original = source["targets"][np.minimum(tick + np.arange(TAIL_TICKS), len(source["targets"])-1)]
    source_u = reference["targets"]
    ref_targets = source_u[np.minimum(ref_tick + np.arange(TAIL_TICKS), len(source_u)-1)]
    anchor = prefix[-1]
    mapped = anchor + ref_targets - source_u[ref_tick - 1]
    blend = smooth(np.arange(TAIL_TICKS)*POLICY_DT / .16)[:, None]
    base = original + blend * (mapped - original)
    base[:, 5] = 0.
    base = np.clip(base, *w.spec.command_ranges.T)
    footprint = source["sole_position"][landing, :, 0]
    floor = footprint - .015
    swing_start = round(event["clear_start_s"] / PHYSICS_DT)
    floor[1] = max(floor[1], source["sole_position"][swing_start, 1, 0] + .025)
    frame = footprint, floor
    best, trials = search(w.snapshot(), base, neutral, frame, 2)
    knots = np.array(best["knots_rad"])
    tail = controls(w, base, knots)
    actions = np.vstack((prefix, tail))
    fresh = NativeWorld()
    full, soles = replay(fresh, actions)
    final_safety = score_safety(full, fresh.spec)
    settled = measure(full, soles, neutral, frame)
    error = max(float(np.max(np.abs(np.asarray(v) - best["metrics"][k]))) for k, v in settled.items())
    if error > 1.e-7:
        raise RuntimeError("Snapshot candidate and fresh neutral same-world recovery differ")
    physical = (final_safety["pass"] and settled["bilateral_fraction"] == 1.
                and settled["max_torso_tilt_deg"] < 12. and settled["max_root_speed_m_s"] < .08
                and settled["max_root_angular_rad_s"] < .55 and settled["retreat_from_touchdown_mm"][1] < 15.)
    e = full.arrays()
    write_npz(OUT / "recovery.npz", **e, sole_position=soles, targets=actions, baseline=base)
    write_json(OUT / "trials.json", trials)
    hold = verify_hold(dict(touchdown_sole_x_mm=(1000. * footprint).tolist()), "light", OUT) if physical else None
    result = dict(source_sha=digest(SOURCE), reference_sha=digest(REFERENCE), exact_prefix=exact,
                  contact=event, takeoff_and_touch_reference=ref_event, takeover_s=w.data.time,
                  takeover_load_n=raw["foot_force"][-1].tolist(), original_takeover_safety=safety,
                  trials=len(trials), safe_candidates=sum(r["safety"]["pass"] for r in trials),
                  selected_index=best["index"], generic_admission=best["admission"],
                  physical_half_second_pass=bool(physical), metrics=settled, safety=final_safety,
                  first_fault=first_safety_fault(full, fresh.spec), exact_recovery_error=error, hold=hold)
    write_json(OUT / "decision.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
