"""Counterfactual on the first growing pitch impulse in the fast gait branch."""

import argparse
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_retarget import feet
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz


SOURCE = OUTPUT / "gait_third_momentum_round2/one_second_continuation.npz"


def attitude(w):
    root = np.empty(9)
    mujoco.mju_quat2Mat(root, w.data.qpos[3:7])
    r = root.reshape(3, 3)
    return np.arctan2(-r[2, 0], np.hypot(r[2, 1], r[2, 2])), r[:, 1]


def trial(base, start, kp, kd, limit):
    w = NativeWorld()
    trace = RawTrace(w)
    sole = []
    pitch = []
    rate = []
    requested = []
    issued = []
    axes = np.array([i for i, name in enumerate(w.spec.names)
                     if name.startswith(("left_", "right_")) and name.endswith("_pitch")])
    jp = np.zeros((3, w.model.nv))
    jr = np.zeros_like(jp)

    def observe(world, before, record):
        trace(world, before, record)
        positions, _ = feet(trace.scratch, trace.sites)
        sole.append(positions)
        pitch.append(float(attitude(world)[0]))
        rate.append(float(world.data.qvel[4]))

    for k, row in enumerate(base):
        command = row.copy()
        moment = 0.
        if k * POLICY_DT >= start and trace.rows:
            angle, axis = attitude(w)
            loads = trace.rows[-1]["foot_force"].copy()
            loads[loads < 10.] = 0.
            if loads.sum() > 0.:
                moment = np.clip(-kp * angle - kd * w.data.qvel[4], -limit, limit)
                torque_delta = np.zeros(len(axes))
                for j, site in enumerate(trace.sites):
                    mujoco.mj_jacSite(w.model, w.data, jp, jr, site)
                    torque_delta -= (axis @ jr[:, w.spec.qvel_adr[axes]]) * moment * loads[j] / loads.sum()
                command[axes] += np.clip(torque_delta / w.spec.kp[axes], -.3, .3)
        command = np.clip(command, *w.spec.command_ranges.T)
        requested.append(moment)
        issued.append(command)
        w.step(command, observe)
    data = trace.arrays()
    fault = first_safety_fault(trace, w.spec)
    safety = score_safety(trace, w.spec)
    t = data["time"] + PHYSICS_DT
    by_window = {}
    for name, begin, end in (("lead_in", 3.8, 4.15), ("third_site_at_contact", 4.15, 4.35),
                             ("recovery", 4.35, float(t[-1]) + 1.e-8)):
        use = np.flatnonzero((t >= begin - 1.e-8) & (t < end - 1.e-8))
        if not len(use):
            continue
        by_window[name] = {
            "peak_abs_pitch_deg": float(np.rad2deg(np.abs(np.array(pitch)[use]).max())),
            "terminal_pitch_rate_rad_s": rate[use[-1]],
            "forward_com_delta_mm": float(1000. * (data["com"][use[-1], 0] - data["com"][use[0], 0])),
            "sole_contact_fraction": float((data["foot_force"][use].max(axis=1) > 5.).mean()),
        }
    data.update(sole_position=np.asarray(sole), targets=np.asarray(issued), pitch_rad=np.asarray(pitch),
                pitch_rate_rad_s=np.asarray(rate), requested_pitch_moment_nm=np.asarray(requested))
    return {"start_s": start, "kp": kp, "kd": kd, "limit_nm": limit, "first_fault": fault,
            "safety": safety, "windows": by_window, "max_requested_abs_moment_nm": max(map(abs, requested))}, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT / "gait_pitch_round2")
    args = parser.parse_args()
    with np.load(SOURCE, allow_pickle=False) as archive:
        base = archive["targets"]
        expected = archive["qpos"]
    results = []
    params = [(5., 0., 0., 0.)] + [(start, kp, kd, limit) for start, (kp, kd), limit in
                                    product((3.78, 4.0), ((7., 2.5), (14., 4.5), (-7., -2.5)), (6., 12.))]
    for i, (start, kp, kd, limit) in enumerate(params):
        report, data = trial(base, start, kp, kd, limit)
        if i == 0 and not np.array_equal(data["qpos"], expected):
            raise ValueError("Native source replay disagreed with pitch control off")
        report["case"] = f"trial_{i:02d}"
        write_npz(args.out / f"trial_{i:02d}.npz", **data)
        results.append(report)
        print(f"trial={i} {start=} {kp=} {kd=} {limit=} {report['first_fault']=}", flush=True)
    write_json(args.out / "summary.json", {
        "source_sha256": digest(SOURCE), "mode": "50Hz joint target bias during solved sole support",
        "scope": "Light/cold forward pitch impulse diagnostic; no pace or duration qualification",
        "results": results,
    })


if __name__ == "__main__":
    main()
