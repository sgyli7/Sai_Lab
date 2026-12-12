"""Bounded native check of takeoff from faster squat extension, separate from gait scoring."""

from argparse import ArgumentParser
from pathlib import Path
import json

import mujoco
import numpy as np

from .evaluate import RawTrace, score_safety
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from .squat_phase import measure_state
from .teacher import commands


def load_actor(actor):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(actor), sess_options=opts, providers=["CPUExecutionProvider"])


def simulate(session, mass, shorten, out):
    world = NativeWorld(mass, False)
    trace = RawTrace(world)
    actions, clock = [], []
    for tick in range(600):
        elapsed = tick * POLICY_DT
        phase_time = elapsed if elapsed < 7.4 else min(10.98, 7.4 + shorten * (elapsed - 7.4))
        request = commands(np.array([phase_time - .8]))[0, 8]
        qpos, qvel = world.data.qpos, world.data.qvel
        encoded = measure_state(world.spec, qpos, qvel)
        inputs = {"command": np.array([[phase_time, request]], dtype=np.float32),
                  "encoders": encoded[None].astype(np.float32)}
        if any(x.name == "balance" for x in session.get_inputs()):
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, qpos[3:7])
            signals = np.r_[-matrix[6:9], qvel[3:6]]
            inputs["balance"] = signals[None].astype(np.float32)
        targets, = session.run(["targets"], inputs)
        world.step(targets[0], trace)
        actions.append(targets[0].copy())
        clock.append(phase_time)
    samples = trace.arrays()
    rising = samples["time"] >= 7.4 - 1e-9
    air = (rising & (samples["foot_force"].max(axis=1) < .5)
           & (samples["clearance"].min(axis=1) > .0001)
           & (samples["forbidden_force"] <= .5))
    edges = np.flatnonzero(np.diff(np.r_[False, air, False]))
    width = max((b - a for a, b in zip(edges[::2], edges[1::2], strict=True)), default=0)
    dz = np.diff(samples["com"][:, 2][rising]) / PHYSICS_DT
    impulse = np.maximum(0., samples["foot_force"][rising].sum(axis=1) - world.spec.mass*9.81)
    tilt = 1. - 2. * np.square(samples["qpos"][-200:, 4:6]).sum(axis=1)
    safety = score_safety(trace, world.spec)
    bilateral_end = bool((samples["foot_force"][-200:].min(axis=1) > .5).all())
    path = out / f"{mass}_cold_{shorten:g}.npz"
    write_npz(path, **samples, targets=actions, command_clock_s=clock)
    return {
        "mass": mass, "rise_clock_ratio": shorten, "safety": safety,
        "peak_upward_com_m_s": float(dz.max()), "positive_vertical_impulse_n_s": float(impulse.sum()*PHYSICS_DT),
        "longest_unsupported_clearance_s": width * PHYSICS_DT,
        "first_airborne_t_s": float(samples["time"][edges[0]]) if len(edges) else None,
        "bilateral_final_1s": bilateral_end, "final_window_upright": float(tilt.min()),
        "safe_takeoff_and_landing": bool(safety["pass"] and width and bilateral_end and tilt.min() >= .99),
        "trace": str(path), "trace_sha256": digest(path),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT / "takeoff_round2")
    args = parser.parse_args()
    session = load_actor(args.actor)
    rows = []
    for mass in ("light", "heavy"):
        for ratio in (1., 1.5, 2.25, 3.):
            report = simulate(session, mass, ratio, args.output)
            rows.append(report)
            print(json.dumps(report), flush=True)
    write_json(args.output / "summary.json", {
        "scope": "Diagnostic two-foot takeoff from the existing deep squat, not alternating gait",
        "actor": str(args.actor.resolve()), "actor_sha256": digest(args.actor),
        "physics_hz": 200, "policy_hz": 50, "cases": rows,
    })


if __name__ == "__main__":
    main()
