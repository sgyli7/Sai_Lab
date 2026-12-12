"""Attempt further anchored native placements after the measured landing recovery."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import OUT, first_safety_fault, replay as replay_native
from .gait_retarget import (MANIFEST, Retarget, SIDES, Variant, anchored_goals, digest,
                            feet, load_reference, measured_step, smooth)
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, write_json, write_npz


SOURCE = OUT / "selected_replay.npz"
BLEND = .80
VARIANTS = (
    Variant("continuation_live", .45, .08, 3.76, .60, 0),
    Variant("continuation_nominal", 1., .12, 3.76, .60, 0, True),
    Variant("continuation_lateral", .65, .10, 3.76, .60, 8),
)
FOURTH = (
    Variant("fourth_live", .45, .08, 3.76, .60, 0),
    Variant("fourth_nominal", 1., .12, 3.76, .60, 0, True),
    Variant("fourth_lateral", .65, .10, 3.76, .60, 8),
)


def run(variant, source_path, sides):
    world = NativeWorld()
    trace = RawTrace(world)
    rt = Retarget(world, trace)
    manifest = json.loads(MANIFEST.read_text())
    cases = [next(c for c in manifest["cases"] if c["case"] == "light_cold_" + side) for side in SIDES]
    paths = [Path(c["force_trace"]) for c in cases]
    for case, path in zip(cases, paths):
        if digest(path) != case["source_sha"]:
            raise ValueError(f"Reference changed: {path}")
    sources = [load_reference(world.model, rt.scratch, trace.sites, trace.torso, p) for p in paths]
    with np.load(source_path) as replay:
        prefix = replay["targets"]
        final_prefix_qpos = replay["qpos"][-1]
    position = []
    targets = list(prefix)
    stages = []
    limits = world.spec.command_ranges.T
    a5 = world.spec.names.index("beak_input_rotor")

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        position.append(p)

    for target in prefix:
        world.step(target, observe)
    prefix_safety = score_safety(trace, world.spec)
    if not np.array_equal(world.data.qpos, final_prefix_qpos) or not prefix_safety["pass"]:
        raise RuntimeError("Full recovery prefix did not reproduce the verified state")

    last = prefix[-1].copy()
    reason = None
    for side in sides:
        start = len(trace.rows)
        rt.update(world.data.qpos)
        anchor_p, anchor_r = feet(rt.scratch, rt.sites)
        anchor_c = rt.scratch.subtree_com[trace.torso].copy()
        source = sources[side]
        origin = round(variant.start / POLICY_DT)
        incoming = last.copy()
        for index in range(origin, round(variant.cut / POLICY_DT) + 1):
            p, r, com, weights, elapsed = anchored_goals(
                source, index, origin, anchor_p, anchor_r, anchor_c, side, variant)
            if variant.nominal_pose:
                shift = rt.shift_reference(source.qpos[index], source.com[index], p, r, com, weights)
            else:
                rt.update(world.data.qpos)
                shift = rt.solve(p, r, com, weights)[6:]
            cmd = source.targets[index].copy()
            cmd[rt.legs] += np.clip(variant.gain * shift, -variant.limit, variant.limit)
            blend = smooth(elapsed / BLEND)
            last = np.clip(incoming + blend * (cmd - incoming), *limits)
            last[a5] = 0.
            world.step(last, observe)
            targets.append(last.copy())
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-4:]
            fault = first_safety_fault(recent, world.spec)
            if fault:
                reason = "first native safety fault"
                break
        span = trace.rows[start:]
        evidence = measured_step(position[start:], span, side)
        n = round(BLEND / PHYSICS_DT)
        blend_force = np.array([r["foot_force"] for r in span[:n]])
        all_forces = np.array([r["foot_force"] for r in span])
        below = (blend_force <= 5.).any(axis=1)
        step_positions = np.asarray(position[start:])
        touchdown = evidence.get("touchdown_s")
        if touchdown is not None:
            idx = int(np.argmin([abs(row["time"] - touchdown) for row in span]))
            evidence["touchdown_solved_s"] = touchdown + PHYSICS_DT
            evidence["sole_x_at_touchdown_mm"] = (1000. * step_positions[idx, :, 0]).tolist()
        if np.any(below):
            clear = np.array([r["clearance"] for r in span[:n]])
            evidence["blend_low_force_max_clearance_mm"] = float(
                1000. * clear[blend_force <= 5.].max())
        evidence.update(start_s=span[0]["time"], end_s=span[-1]["time"] + PHYSICS_DT,
                        blend_force_min_n=blend_force.min(axis=0).tolist(),
                        blend_bilateral_fraction=float((blend_force > 5.).all(axis=1).mean()),
                        sole_x_at_start_mm=(1000. * step_positions[0, :, 0]).tolist(),
                        sole_x_at_stop_mm=(1000. * step_positions[-1, :, 0]).tolist(),
                        intended_support_only_s=float(np.sum((all_forces[:, side] < .5)
                                                              & (all_forces[:, 1 - side] > 10.))
                                                      * PHYSICS_DT),
                        first_fault=fault)
        stages.append(evidence)
        if not reason:
            if not evidence.get("genuine_step", False) or evidence.get("air_s", 0.) < .08:
                reason = "no valid intended touchdown"
            elif evidence["last_double_support_s"] < .08:
                reason = "touchdown did not produce sustained bilateral load"
        if reason:
            break

    score = score_safety(trace, world.spec)
    data = trace.arrays()
    dx = float((data["com"][-1, 0] - data["com"][0, 0]) * 1000.)
    retained_advance = False
    if len(stages) == len(sides) and not reason:
        s = stages[-1]
        swing = sides[-1]
        retained_advance = bool(s["sole_x_at_stop_mm"][swing] - s["sole_x_at_start_mm"][swing] > 5.)
    result = dict(variant=vars(variant), continuous_prefix_sha=digest(source_path), stages=stages,
                  safety=score, first_stop=reason, com_forward_mm=dx,
                  final_placement_retained=retained_advance,
                  teacher_admitted=bool(retained_advance and (len(sides) == 2 or sides == (0,))
                                        and not reason and score["pass"] and dx > 0.))
    write_json(OUT / f"{variant.name}.json", result)
    write_npz(OUT / f"{variant.name}.npz", **data, sole_position=position, targets=targets)
    print(json.dumps(result), flush=True)
    return result


def audit_four_steps():
    path = OUT / "fourth/selected_replay.npz"
    with np.load(path) as data:
        targets = data["targets"]
        saved_qpos = data["qpos"]
        saved_qvel = data["qvel"]
    world = NativeWorld()
    com_origin = world.data.subtree_com[world.model.body("torso").id, 0]
    trace, positions = replay_native(world, targets)
    a = trace.arrays()
    t = a["time"]
    limits = (0., 3.78, 7.76, 11.70, 15.56)
    stages = []
    for side, begin, end in zip((1, 0, 1, 0), limits[:-1], limits[1:]):
        span = np.flatnonzero((t >= begin - 1.e-8) & (t < end - 1.e-8))
        force = a["foot_force"][span]
        clearance = a["clearance"][span]
        supported = (force[:, side] < .5) & (clearance[:, side] > .005) & (force[:, 1 - side] > 10.)
        edges = np.flatnonzero(np.diff(np.r_[False, supported, False])).reshape(-1, 2)
        lo, hi = max(edges, key=lambda edge: edge[1] - edge[0])
        loaded = span[hi:][(force[hi:, side] > 5.) & (force[hi:, 1 - side] > 10.)]
        touchdown = int(loaded[0])
        first, last = span[0], span[-1]
        unload = span[lo]
        x = 1000. * positions[:, :, 0]
        stages.append(dict(swing=SIDES[side], solved_air_start_s=t[unload] + PHYSICS_DT,
                           solved_touchdown_s=t[touchdown] + PHYSICS_DT, air_s=(hi - lo) * PHYSICS_DT,
                           minimum_stance_force_in_air_n=float(force[lo:hi, 1 - side].min()),
                           landing_force_n=a["foot_force"][touchdown].tolist(),
                           sole_x_at_start_mm=x[first].tolist(),
                           sole_x_at_touchdown_mm=x[touchdown].tolist(),
                           sole_x_at_stage_end_mm=x[last].tolist(),
                           swing_x_gain_during_clearance_mm=float(x[touchdown, side] - x[unload, side]),
                           swing_x_gain_at_touchdown_mm=float(x[touchdown, side] - x[first, side]),
                           swing_x_gain_at_stage_end_mm=float(x[last, side] - x[first, side]),
                           com_x_gain_from_neutral_at_stage_end_mm=float(1000. * (a["com"][last, 0] - com_origin))))
    exact = bool(np.array_equal(a["qpos"], saved_qpos) and np.array_equal(a["qvel"], saved_qvel))
    safety = score_safety(trace, world.spec)
    end_dx = stages[-1]["com_x_gain_from_neutral_at_stage_end_mm"]
    admitted = (exact and safety["pass"] and end_dx > 0.
                and all(s["air_s"] >= .08 and s["swing_x_gain_during_clearance_mm"] > 5. for s in stages))
    report = dict(native_four_step_sequence_pass=admitted, exact_qpos_qvel_replay=exact,
                  source_sha256=digest(path), duration_s=world.data.time,
                  final_com_displacement_mm=end_dx, average_speed_m_s=.001 * end_dx / world.data.time,
                  stages=stages, safety=safety)
    write_json(OUT / "fourth/four_step_evidence.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    import argparse
    from functools import partial

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fourth", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit_four_steps()
        raise SystemExit(0)
    source_path, sides, variants = ((OUT / "third/selected_replay.npz", (0,), FOURTH)
                                    if args.fourth else (SOURCE, (1, 0), VARIANTS))
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(partial(run, source_path=source_path, sides=sides), variants))
    name = "decision_fourth.json" if args.fourth else "decision_continuation.json"
    write_json(OUT / name, dict(
        teacher_admitted=any(r["teacher_admitted"] for r in results), results=results,
    ))
