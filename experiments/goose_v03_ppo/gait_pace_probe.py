"""Measure whether faster timing preserves the four-step native demonstration."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

from .evaluate import flight_episodes, score_safety
from .gait_landing_recovery import first_safety_fault, measure, replay
from .gait_retarget import digest
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, write_json, write_npz


SOURCE = OUTPUT / "gait_landing_round2/fourth/selected_replay.npz"
SCALES = (1.0, 1.1, 1.25, 1.5)
PRESERVE_S = 0.8


def retime(targets, scale):
    if scale == 1.0:
        return targets.copy()
    source_ticks = np.arange(len(targets))
    keep = round(PRESERVE_S / POLICY_DT)
    queries = np.r_[source_ticks[:keep], keep + np.arange(
        int(np.ceil((len(targets) - keep - 1) / scale)) + 1) * scale]
    return np.column_stack([np.interp(queries, source_ticks, column) for column in targets.T])


def contacts(arrays, feet, admissible_count):
    times = arrays["time"][:admissible_count]
    forces = arrays["foot_force"][:admissible_count]
    clearance = arrays["clearance"][:admissible_count]
    events = []
    for side_index, name in enumerate(("left", "right")):
        swing = (clearance[:, side_index] > .005) & (forces[:, side_index] < .5)
        swing &= forces[:, 1 - side_index] > 10.
        edges = np.flatnonzero(np.diff(np.r_[False, swing, False].astype(int)))
        after_previous_touch = -1
        for lo, hi in zip(edges[::2], edges[1::2]):
            if hi - lo < 4 or lo < after_previous_touch:
                continue
            still_supported = forces[hi:, 1 - side_index] > 10.
            touches = np.flatnonzero((forces[hi:, side_index] > 5.) & still_supported)
            if not len(touches):
                continue
            td = hi + touches[0]
            after_previous_touch = td
            events.append({
                "foot": name,
                "clear_start_s": float(times[lo]),
                "supported_clear_s": float((hi - lo) * PHYSICS_DT),
                "pre_solve_touchdown_s": float(times[td]),
                "stance_min_force_n": float(forces[lo:hi, 1 - side_index].min()),
                "site_forward_unload_to_touchdown_mm": float(
                    1000 * (feet[td, side_index, 0] - feet[lo, side_index, 0])),
            })
    return sorted(events, key=lambda event: event["pre_solve_touchdown_s"])


def trial(source, out, scale, original_targets, expected_qpos, expected_qvel):
    targets = retime(original_targets, scale)
    world = NativeWorld()
    initial_com = world.data.subtree_com[world.model.body("torso").id].copy()
    trace, feet = replay(world, targets)
    arrays = trace.arrays()
    fault = first_safety_fault(trace, world.spec)
    safe_n = len(trace.rows) if fault is None else round(fault["solved_time_s"] / PHYSICS_DT) - 1
    events = contacts(arrays, feet, safe_n)
    # Short air gaps from the same foot can precede its actual placement. Keep
    # their raw evidence and report the longest swing per same-foot sequence.
    principal = [max(group, key=lambda event: event["supported_clear_s"])
                 for _, group in groupby(events, key=lambda event: event["foot"])]
    safety = score_safety(trace, world.spec)
    exact = None
    if scale == 1.0:
        exact = (np.array_equal(arrays["qpos"], expected_qpos)
                 and np.array_equal(arrays["qvel"], expected_qvel))
        if not exact:
            raise RuntimeError(f"Nominal replay differs from {source}")
    folder = out / f"pace_{scale:.2f}"
    write_npz(folder / "trace.npz", **arrays, sole_position=feet, targets=targets)
    report = {
        "rate_multiplier": scale,
        "native_controls_preserved_before_s": PRESERVE_S,
        "duration_s": len(targets) * POLICY_DT,
        "same_state_as_source": exact,
        "safety": safety,
        "first_safety_fault": fault,
        "safe_prefix_s": safe_n * PHYSICS_DT,
        "supported_clearance_events_in_safe_prefix": events,
        "principal_landings_in_safe_prefix": principal,
        "principal_forward_landings": sum(e["site_forward_unload_to_touchdown_mm"] > 5.
                                          for e in principal),
        "flight_between_opposite_supports": flight_episodes(arrays, 0., safe_n * PHYSICS_DT),
        "final_half_second": measure(trace, feet, initial_com),
        "safe_prefix_forward_mm": float(1000 * (arrays["com"][safe_n - 1, 0] - initial_com[0]))
        if safe_n else None,
    }
    write_json(folder / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT / "gait_pace_round2")
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as data:
        targets, qpos, qvel = data["targets"], data["qpos"], data["qvel"]
    results = []
    for scale in SCALES:
        result = trial(args.source, args.output, scale, targets, qpos, qvel)
        results.append(result)
        print(f"{scale=:.2f} safe={result['safety']['pass']} "
              f"principal_forward_landings={result['principal_forward_landings']} "
              f"first_fault={result['first_safety_fault']}", flush=True)
    write_json(args.output / "summary.json", {
        "scope": "One light/cold native initial state; open-loop timing diagnostic only",
        "source": str(args.source.resolve()),
        "source_sha256": digest(args.source),
        "physical_step_s": PHYSICS_DT,
        "target_interval_s": POLICY_DT,
        "results": results,
    })


if __name__ == "__main__":
    main()
