"""Test native standing at the feet actually reached by the finite step."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_common_hot_entry import OUT as ENTRY
from .gait_landing_recovery import first_safety_fault
from .gait_retarget import feet
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .qualification import stationary, yaw


OUT = ENTRY / "at_actual_feet"
SUSTAIN_S = 60.
SETTLE_S = 2.
PULSE_S = .10
RECOVERY_S = 2.5
DRIFT_M = .015


def pulse_evidence(a, onset, pre_com, delivered):
    end = onset + PULSE_S
    first = None
    for delay in np.arange(0., 2. + POLICY_DT/2., POLICY_DT):
        start = end + delay
        status = stationary(a, start, .5, settle=0.)
        use = (a["time"] >= start - 1.e-8) & (a["time"] < start + .5 - 1.e-8)
        if not np.any(use):
            continue
        retained_m = float(np.linalg.norm(a["com"][use, :2] - pre_com, axis=1).max())
        if status["pass"] and first is None:
            first = dict(delay_s=float(delay), hold=status, maximum_displacement_from_prepulse_m=retained_m)
        if status["pass"] and retained_m <= DRIFT_M and delivered == 20:
            return dict(passed=True, pulse_substeps=delivered, **{
                "delay_s": float(delay), "hold": status, "maximum_displacement_from_prepulse_m": retained_m})
    return dict(passed=False, pulse_substeps=delivered, recovered_local_hold=first)


def run_trial(case):
    mass, hot, pulse_sign = case
    temp = "hot" if hot else "cold"
    source = ENTRY / f"{mass}_{temp}_blend0.4_entry_only.npz"
    world = NativeWorld(mass, hot)
    trace = RawTrace(world)
    positions = []
    forces = []
    issued = []

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        positions.append(p)

    def advance(target, wrench=None):
        world.step(target, observe, wrench=wrench)
        issued.append(target.copy())
        forces.append(np.zeros(3) if wrench is None else wrench[trace.torso, :3].copy())
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-SUBSTEPS:]
        return first_safety_fault(recent, world.spec)

    with np.load(source) as saved:
        for target in saved["targets"]:
            if advance(target):
                raise RuntimeError("Previously accepted entry is no longer safe")
        prefix = trace.arrays()
        exact = {k: bool(np.array_equal(prefix[k], saved[k]))
                 for k in ("qpos", "qvel", "foot_force", "actuator_force")}
    if not all(exact.values()):
        raise RuntimeError("Step entry is no longer bitwise exact")
    hold_start = world.data.time
    hold_s = SUSTAIN_S if not pulse_sign else SETTLE_S + PULSE_S + RECOVERY_S
    target = issued[-1].copy()
    count = round(hold_s / POLICY_DT)
    force = np.zeros_like(world.data.xfrc_applied)
    sent = 0
    first_fault = None
    push_start = None
    pre_com = None
    for i in range(count):
        wrench = None
        if pulse_sign and round(SETTLE_S / POLICY_DT) <= i < round((SETTLE_S + PULSE_S) / POLICY_DT):
            if sent == 0:
                head = float(yaw(world.data.qpos))
                force[trace.torso, :2] = (pulse_sign * .10 * world.spec.mass * abs(world.model.opt.gravity[2])
                                         * np.array([-np.sin(head), np.cos(head)]))
                push_start = float(world.data.time)
                pre_com = trace.rows[-1]["com"][:2].copy()
            wrench = force
            sent += SUBSTEPS
        first_fault = advance(target, wrench)
        if first_fault:
            break
    a = trace.arrays()
    safety = score_safety(trace, world.spec)
    name = f"{mass}_{temp}_" + ("unforced" if not pulse_sign else "pulse_pos" if pulse_sign > 0 else "pulse_neg")
    achieved = float(world.data.time - hold_start)
    completed = first_fault is None and abs(achieved-hold_s) < 1.e-8
    support_start = round(hold_start/PHYSICS_DT)
    steady = stationary(a, hold_start, SUSTAIN_S) if not pulse_sign else None
    whole_hold = stationary(a, hold_start, SUSTAIN_S, settle=0.) if not pulse_sign else None
    pulse = (pulse_evidence(a, push_start, pre_com, sent)
             if pulse_sign and push_start is not None else None)
    final_displacement = float(np.linalg.norm(a["com"][-1,:2] - a["com"][support_start-1,:2]))
    if pre_com is not None:
        transient = a["com"][round(push_start/PHYSICS_DT):, :2] - pre_com
        pulse["peak_transient_from_prepulse_m"] = float(np.linalg.norm(transient, axis=1).max())
        pulse["final_displacement_from_prepulse_m"] = float(np.linalg.norm(transient[-1]))
    idx = slice(support_start, None)
    min_force = a["foot_force"][idx].min(axis=0).tolist()
    x0 = np.array(positions)[support_start - 1, :, :2]
    sole_drift = 1000. * np.linalg.norm(np.array(positions)[idx, :, :2] - x0, axis=2).max(axis=0)
    path = OUT / f"{name}.npz"
    fields = ("time", "qpos", "qvel", "pre_qpos", "foot_force", "clearance", "com", "forbidden_force",
              "self_penetration", "actuator_force", "drive_thermal", "drive_actual_joint_torque")
    write_npz(path, **{k:a[k] for k in fields}, targets=issued, sole_position=positions,
              torso_force_world_n=forces)
    result = dict(case=name, pulse_sign=pulse_sign, passed=bool(completed and safety["pass"] and
                                       (pulse["passed"] if pulse_sign and pulse is not None
                                        else bool(whole_hold and whole_hold["pass"]))),
                  source_trace_sha256=digest(source), exact_entry=exact, hold_start_s=hold_start,
                  hold_achieved_s=achieved, wrench_force_world_n=force[trace.torso,:3].tolist(),
                  pulse_start_s=push_start, pulse=pulse, whole_hold=whole_hold, after_settle=steady,
                  minimum_foot_loads_n=min_force, maximum_sole_drift_mm=sole_drift.tolist(),
                  final_displacement_from_step_end_mm=1000.*final_displacement, safety=safety,
                  first_fault=first_fault, trace=path.name, trace_sha256=digest(path))
    write_json(OUT / f"{name}.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    with ProcessPoolExecutor(2) as pool:
        cases = list(pool.map(run_trial, product(("light","heavy"), (False,True), (0,1,-1))))
    write_json(OUT / "report.json", dict(cases=cases,
                                        static_pass=sum(r["passed"] and r["pulse_sign"] == 0 for r in cases),
                                        pulse_pass=sum(r["passed"] and r["pulse_sign"] != 0 for r in cases),
                                        scope="Final fixed targets at achieved foot positions, from continuously replayed entry"))


if __name__ == "__main__":
    main()
