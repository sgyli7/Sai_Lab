"""Check how a physically established bend changes R3 weight transfer."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_stance_audit import StanceSolve
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from .squat_phase import measure_state
from .squat_takeoff_probe import load_actor


ACTOR = OUTPUT / "squat_phase_ppo_round2/actor.onnx"
PHASES = (1.90, 2.34, 2.78, 3.22, 3.66)


def hold_configuration(w, session, phase, settle_s=2.):
    trace = RawTrace(w)
    issued = []
    z = w.data.subtree_com[w.model.body("torso").id, 2]
    for k in range(round((phase + settle_s) / POLICY_DT)):
        angle = np.empty(9)
        d = w.data
        mujoco.mju_quat2Mat(angle, d.qpos[3:7])
        obs = {"command": np.array([[min(k * POLICY_DT, phase), 0.]], np.float32),
               "encoders": measure_state(w.spec, d.qpos, d.qvel)[None].astype(np.float32),
               "balance": np.r_[-angle[6:], d.qvel[3:6]][None].astype(np.float32)}
        target, = session.run(["targets"], obs)
        issued.append(target[0])
        w.step(target[0], trace)
    rows = trace.arrays()
    return trace, np.array(issued), {
        "com_drop_mm": float((z - rows["com"][-1, 2]) * 1000.),
        "minimum_bilateral_force_last_half_s": float(rows["foot_force"][-100:].min()),
        "maximum_joint_rate_last_half_s": float(np.abs(rows["qvel"][-100:, w.spec.qvel_adr]).max()),
        "safety": score_safety(trace, w.spec),
    }


def transfer(w, trace, targets, score_rows, command_path):
    start = w.data.time
    last = targets[-1]
    # The scripted trajectory is a diagnostic; only replay through the last
    # solvable command and hold. The free pelvis remains under physics control.
    valid = []
    for i, row in enumerate(score_rows):
        if (row["foot_error_mm"] > 1. or row["foot_error_deg"] > 1.
                or not row["command_within_contract"] or row["static_wrench_residual"] > 1.):
            break
        valid.append(i)
    if not valid:
        return {"executed": False, "reason": "No fitted command with fixed feet and static balance"}, []
    index = max(valid)
    progress = np.arange(round(1.2 / POLICY_DT)) / (1.0 / POLICY_DT)
    fade = np.clip(progress, 0., 1.)
    phase = index * fade**2 * (3. - 2. * fade)
    samples = np.column_stack([np.interp(phase, np.arange(len(command_path)), a)
                               for a in command_path.T])
    connect = (np.arange(len(samples)) * POLICY_DT / .20).clip(0., 1.)
    connect = (3. - 2. * connect) * connect**2
    samples = last + (samples - last) * connect[:, None]
    issued = []
    for target in samples:
        command = np.clip(target, *w.spec.command_ranges.T)
        w.step(command, trace)
        issued.append(command)
    a = trace.arrays()
    mask = a["time"] >= start - 1.e-8
    loads = a["foot_force"][mask]
    fault = first_safety_fault(trace, w.spec)
    return {"executed": True, "fitted_path_part": score_rows[index]["part"],
            "minimum_swing_load_n": float(loads[:, 0].min()),
            "minimum_stance_load_n": float(loads[:, 1].min()),
            "time_swing_below_20_stance_above_10_s": float(
                ((loads[:, 0] < 20.) & (loads[:, 1] > 10.)).sum() * PHYSICS_DT),
            "first_native_safety_fault": fault,
            "native_safety": score_safety(trace, w.spec)}, issued


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", default=ACTOR, type=Path)
    parser.add_argument("--output", default=OUTPUT / "gait_depth_round2", type=Path)
    parser.add_argument("--upper-balance", action="store_true", help="Allow five head/neck joints in the balance fit")
    args = parser.parse_args()
    session = load_actor(args.actor)
    results = []
    for mass in ("light", "heavy"):
        for phase in PHASES:
            w = NativeWorld(mass)
            trace, prefix, initialization = hold_configuration(w, session, phase)
            row = {"mass": mass, "phase_s": phase, "actual_init": initialization}
            name = f"{mass}_{phase:g}"
            if initialization["safety"]["pass"] and initialization["minimum_bilateral_force_last_half_s"] > 5.:
                try:
                    solve = StanceSolve(w, upper_balance=args.upper_balance)
                except (ValueError, RuntimeError) as exc:
                    row["reason"] = str(exc)
                else:
                    data, poses, fitted = solve.sweep(.38)
                    row["best_geometric_margin_mm"] = max(b["right_support_margin_mm"] for b in data)
                    row["geometry"] = data
                    row["live"], targets = transfer(w, trace, prefix, data, fitted)
                    actions = np.vstack((prefix, targets)) if len(targets) else prefix
                    write_npz(args.output / f"{name}.npz", **trace.arrays(), targets=actions,
                              fitted_qpos=poses, fitted_targets=fitted)
            results.append(row)
            print(name, initialization, row.get("best_geometric_margin_mm"), row.get("live"), flush=True)
    write_json(args.output / "report.json", {
        "scope": "Native one-side transfer from a commanded held squat, not continuous gait",
        "actor_sha256": digest(args.actor), "upper_balance": args.upper_balance, "cases": results,
    })


if __name__ == "__main__":
    main()
