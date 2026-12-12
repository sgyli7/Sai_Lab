"""Test one-axis predictive ankle roll protection in the frozen depth trace."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz


SOURCE = OUTPUT / "gait_depth_round2/upper_balance"
OUT = OUTPUT / "gait_ankle_round2"
TRANSFER_START_S = 4.78
EXTENSION_TICKS = 50
CAP_RAD = .065
CASES = tuple(product((.04, .07), (.045, .075), (1., 1.5)))


def longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return max((int(hi - lo) for lo, hi in edges), default=0)


def run(mass, config, export=False):
    path = SOURCE / f"{mass}_2.78.npz"
    with np.load(path) as src:
        original = src["targets"]
        expected = {k: src[k] for k in ("qpos", "qvel", "foot_force", "actuator_force")}
    world = NativeWorld(mass)
    trace = RawTrace(world)
    spec = world.spec
    axis = spec.names.index("right_ankle_roll")
    qadr, vadr = spec.qpos_adr[axis], spec.qvel_adr[axis]
    lower, upper = spec.hard_ranges[axis]
    cmdlo, cmdhi = spec.command_ranges[axis]
    applied, blend_info = [], []

    def step(target):
        pred = float(world.data.qpos[qadr])
        command = target.copy()
        if config is not None:
            horizon, margin, gain = config
            pred += horizon * world.data.qvel[vadr]
            violation = pred - np.clip(pred, lower + margin, upper - margin)
            adjusted = target[axis] + np.clip(-gain * violation, -CAP_RAD, CAP_RAD)
            command[axis] = np.clip(adjusted, cmdlo, cmdhi)
        world.step(command, trace)
        applied.append(command)
        blend_info.append([pred, command[axis] - target[axis]])

    for target in original:
        step(target)
    duration_safety = score_safety(trace, spec)
    original_fault = first_safety_fault(trace, spec)
    initial_n = len(trace.rows)
    if duration_safety["pass"] and config is not None:
        for _ in range(EXTENSION_TICKS):
            step(original[-1])
    data = trace.arrays()
    independent = None
    if config is None:
        independent = {k: bool(np.array_equal(expected[k], data[k])) for k in expected}
        if not all(independent.values()):
            raise RuntimeError(f"Frozen {mass} replay changed {independent}")
    applied = np.array(applied)
    baseline = original[np.minimum(np.arange(len(applied)), len(original) - 1)]
    rest = np.arange(len(spec.names)) != axis
    rest_exact = bool(np.array_equal(applied[:, rest], baseline[:, rest]))
    if not rest_exact:
        raise RuntimeError("An axis other than right ankle roll changed")
    fault = first_safety_fault(trace, spec)
    t_solved = data["time"] + PHYSICS_DT
    pre_fault = np.ones(len(t_solved), dtype=bool) if fault is None else t_solved < fault["solved_time_s"] - 1.e-9
    force = data["foot_force"]
    valid = pre_fault & (data["time"] >= TRANSFER_START_S - 1.e-9)
    unloading = valid & (force[:, 0] < 20.) & (force[:, 1] > 10.)
    hold_count = max(1, round(.5 / PHYSICS_DT))
    hold_f, hold_v = force[-hold_count:], data["qvel"][-hold_count:]
    maxlin = float(np.linalg.norm(hold_v[:, :3], axis=1).max())
    maxang = float(np.linalg.norm(hold_v[:, 3:6], axis=1).max())
    safety = score_safety(trace, spec)
    hold = dict(stance_force_min_n=float(hold_f[:, 1].min()),
                swing_force_min_n=float(hold_f[:, 0].min()),
                max_root_speed_m_s=maxlin, max_root_rate_rad_s=maxang,
                stable=bool(safety["pass"] and hold_f[:, 1].min() > 10.
                            and maxlin < .08 and maxang < .55))
    ankle = data["qpos"][:, qadr]
    report = dict(mass=mass, guard=config, source_sha=digest(path), bitwise_frozen_baseline=independent,
                  rest17_bitwise=rest_exact, time_s=float(world.data.time),
                  corrected_ticks=int(np.count_nonzero(applied[:, axis] != baseline[:, axis])),
                  first_correction_s=(float(np.flatnonzero(applied[:, axis] != baseline[:, axis])[0] * POLICY_DT)
                                      if np.any(applied[:, axis] != baseline[:, axis]) else None),
                  peak_abs_correction_rad=float(np.abs(applied[:, axis] - baseline[:, axis]).max()),
                  ankle_angle_range_rad=[float(ankle.min()), float(ankle.max())],
                  original_duration_safety=duration_safety, original_duration_first_fault=original_fault,
                  original_duration_substeps=initial_n, safety=safety, first_fault=fault,
                  intent_before_fault=dict(minimum_swing_n=float(force[valid, 0].min()) if np.any(valid) else None,
                                           unloading_total_s=float(unloading.sum() * PHYSICS_DT),
                                           unloading_continuous_s=float(longest_run(unloading) * PHYSICS_DT),
                                           airborne_geometric_s=float(((data["clearance"][:, 0] > .005)
                                                                        & unloading).sum() * PHYSICS_DT)),
                  final_half_second=hold)
    if fault:
        i = round(fault["solved_time_s"] / PHYSICS_DT) - 1
        report["right_ankle_at_first_fault"] = dict(actual_rad=float(ankle[i]),
                                                    qvel_rad_s=float(data["qvel"][i, vadr]),
                                                    target_rad=float(data["drive_target"][i, axis]),
                                                    torque_nm=float(data["drive_actual_joint_torque"][i, axis]),
                                                    available_record_nm=float(data["drive_available_peak"][i, axis]))
    if export:
        name = f"{mass}_baseline" if config is None else f"{mass}_best"
        write_npz(OUT / f"{name}.npz", **data, targets=applied, original_targets=baseline,
                  predictor_and_applied_delta=blend_info)
        write_json(OUT / f"{name}.json", report)
    return report


def ordering(result):
    fault = result["first_fault"]
    return (result["original_duration_safety"]["pass"], result["safety"]["pass"],
            result["final_half_second"]["stable"],
            result["time_s"] if fault is None else fault["solved_time_s"],
            result["intent_before_fault"]["unloading_continuous_s"])


def light(config):
    return run("light", config)


def main():
    baseline = run("light", None, export=True)
    with ProcessPoolExecutor(2) as pool:
        light_results = list(pool.map(light, CASES))
    result = max(light_results, key=ordering)
    winner = run("light", result["guard"], export=True)
    if result != winner:
        raise RuntimeError("Selected light trial did not replay identically")
    # Test a heavy replay only if the selected light behavior preserved native
    # safety over the original time window or measurably widened its window.
    light_time = ordering(winner)[3]
    baseline_time = ordering(baseline)[3]
    baseline_heavy = run("heavy", None, export=True)
    heavy = []
    if winner["original_duration_safety"]["pass"] or light_time > baseline_time + .040:
        heavy = [baseline_heavy, run("heavy", winner["guard"], export=True)]
    decision = dict(scope="Prescribed one-axis guard; physical unloading diagnostic",
                    baseline_light=baseline, light_trials=light_results, selected_light=winner,
                    baseline_heavy=baseline_heavy, heavy_pair=heavy)
    write_json(OUT / "decision.json", decision)
    for row in [baseline, *light_results, *heavy]:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
