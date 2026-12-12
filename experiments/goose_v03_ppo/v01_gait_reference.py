"""Measure and probe transfer of Move023 motion, using no old network weights."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import flight_episodes, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .plant import ARTIFACTS, NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz


OLD_MODEL = Path("/home/ethan/ProjectBackups/2026-10-09/Sai_Lab/goose_move_200hz_fast_001/model/robot.xml")
OLD_MODEL_SHA = "c2f0f55e3048691fd6a1618c6990fba596880f6711f740eca17d6f81765878cb"
OLD_TRACE = (ARTIFACTS / "goose_v02_ppo_v2_20261122/run_reference_calibration_verified_20261125"
             / "move023_cold_run70_200hz.npz")
OLD_TRACE_SHA = "e9c2da72860674162be56389cd8698d61ea1e3682a180b7a867ecd79708a7990"
RUN_START = 5.
RUN_STOP = 13.


def load_reference(world):
    if digest(OLD_MODEL) != OLD_MODEL_SHA or digest(OLD_TRACE) != OLD_TRACE_SHA:
        raise ValueError("Move023 model or trace differs from the archived receipt")
    model = mujoco.MjModel.from_xml_path(str(OLD_MODEL))
    source = mujoco.MjData(model)
    mujoco.mj_forward(model, source)
    joints = [model.joint(name) for name in world.spec.names]
    for joint, name in zip(joints, world.spec.names):
        direction = world.data.xaxis[world.model.joint(name).id]
        if not np.allclose(source.xaxis[joint.id], direction, atol=1.e-8):
            raise ValueError(f"Joint {name} differs in direction from Move023")
    qpos_adr = np.array([j.qposadr[0] for j in joints])
    qvel_adr = np.array([j.dofadr[0] for j in joints])
    with np.load(OLD_TRACE, allow_pickle=False) as trace:
        t = trace["time_s"]
        q = trace["qpos"][:, qpos_adr]
        v = trace["qvel"][:, qvel_adr]
        com = trace["com"]
        source_load = np.column_stack([trace["left_normal_z_n"], trace["right_normal_z_n"]])
        source_air = (source_load.max(axis=1) <= .5) & (trace["previous_pose_clearance_m"] > 0.)
    use = (t >= RUN_START + 2. - 1.e-8) & (t < RUN_STOP - 1.e-8)
    lo, hi = world.spec.command_ranges.T
    old = q[use]
    new_limits = np.maximum(lo - old, old - hi)

    def width(model, data):
        return float(data.xpos[model.body("left_ankle_roll").id, 1]
                     - data.xpos[model.body("right_ankle_roll").id, 1])

    safety = {
        name: {"old_run_actual_min_max_rad": [float(old[:, i].min()), float(old[:, i].max())],
               "r3_target_limits_rad": [float(lo[i]), float(hi[i])],
               "old_run_fraction_outside_r3_command": float((new_limits[:, i] > 1.e-7).mean()),
               "old_run_r3_limit_excess_rad": float(max(0., new_limits[:, i].max()))}
        for i, name in enumerate(world.spec.names)
    }
    first, last = np.flatnonzero(use)[[0, -1]]
    scale_report = {
        "old_robot_mass_kg": mujoco.mj_getTotalmass(model),
        "r3_light_mass_kg": mujoco.mj_getTotalmass(world.model),
        "old_zero_pose_ankle_axis_width_m": width(model, source),
        "r3_neutral_ankle_axis_width_m": width(world.model, world.data),
        "historical_com_forward_m_s": float((com[last, 0] - com[first, 0]) / (t[last] - t[first])),
        "historical_air_solves": int(source_air[use].sum()),
        "window_s": [float(t[first]), float(t[last])],
        "joint_comparison": safety,
    }
    return t, q, v, scale_report


def targets(world, time, position, velocity, amplitude, flexed, lead):
    sample = np.arange(0., 4., POLICY_DT)
    at = RUN_START + sample
    old_neutral = np.array([np.interp(RUN_START, time, col) for col in position.T])
    at_position = np.column_stack([np.interp(at, time, col) for col in position.T])
    at_velocity = np.column_stack([np.interp(at, time, col) for col in velocity.T])
    variation = amplitude * (at_position - old_neutral + lead * at_velocity)
    # Following an archived 12-DOF motion alone keeps the live robot's head quiet.
    variation[:, :6] = 0.
    left = tuple(world.spec.names.index(f"left_{n}") for n in ("hip_pitch", "knee_pitch", "ankle_pitch"))
    right = tuple(world.spec.names.index(f"right_{n}") for n in ("hip_pitch", "knee_pitch", "ankle_pitch"))
    bent = np.zeros(18)
    if flexed:
        bent[list(left)] = [flexed / 2, -flexed, flexed / 2]
        bent[list(right)] = [-flexed / 2, flexed, -flexed / 2]
    setup = np.linspace(0., 1., round(1.2 / POLICY_DT), endpoint=False)[:, None]
    ramp = np.clip(sample / .35, 0., 1.)[:, None]
    command = world.spec.neutral + np.vstack((bent * setup**2 * (3. - 2. * setup),
                                              bent + variation * ramp**2 * (3. - 2. * ramp)))
    return np.clip(command, *world.spec.command_ranges.T), command


def yaw_guard(world, baseline, mode, issued):
    hips = [world.spec.names.index(f"{side}_hip_yaw") for side in ("right", "left")]
    lo, hi = world.spec.command_ranges[hips].T
    for row in baseline:
        target = row.copy()
        if mode == "quiet":
            target[hips] = world.spec.neutral[hips]
        elif mode == "brake":
            q = world.data.qpos[world.spec.qpos_adr[hips]]
            dq = world.data.qvel[world.spec.qvel_adr[hips]]
            projected = q + .06 * dq
            margin_excess = projected - np.clip(projected, lo + .045, hi - .045)
            target[hips] = np.clip(target[hips] - np.clip(1.5 * margin_excess, -.26, .26), lo, hi)
        issued.append(target)
        yield target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "gait_v01_reference_round2")
    parser.add_argument("--yaw", choices=("direct", "quiet", "brake"), default="direct")
    args = parser.parse_args()
    t, q, v, comparison = load_reference(NativeWorld())
    results = []
    for amplitude, flexed, lead in ((.5, .045, .0), (.7, .045, .0), (1., .045, .0),
                                    (.5, .085, .02), (.7, .085, .02), (1., .085, .02)):
        world = NativeWorld()
        initial = world.data.subtree_com[world.model.body("torso").id].copy()
        command, raw_command = targets(world, t, q, v, amplitude, flexed, lead)
        issued = []
        trace, feet = replay(world, yaw_guard(world, command, args.yaw, issued))
        safety = score_safety(trace, world.spec)
        rows = trace.arrays()
        fault = first_safety_fault(trace, world.spec)
        count = len(trace.rows) if fault is None else round(fault["solved_time_s"] / PHYSICS_DT) - 1
        events = contacts(rows, feet, count)
        name = f"a{amplitude:.2f}_flex{flexed:.3f}_lead{lead:.2f}"
        result = {
            "case": name,
            "yaw": args.yaw,
            "safety": safety,
            "first_fault": fault,
            "com_forward_mm_until_first_fault": float((rows["com"][count-1, 0] - initial[0]) * 1000)
            if count else None,
            "clipped_ticks": int(np.any(command != raw_command, axis=1).sum()),
            "supported_swings": events,
            "flights_between_opposite_supports": flight_episodes(rows, 0., count * PHYSICS_DT),
        }
        write_npz(args.output / name / "trace.npz", **rows, targets=np.array(issued), sole_position=feet)
        results.append(result)
        print(f"{name}: {safety['pass']=} {fault=}", flush=True)
    write_json(args.output / "summary.json", {
        "scope": "Imported kinematic phase diagnostic only. Same R3 native model, no V0.1 weights.",
        "old_trace_sha256": OLD_TRACE_SHA,
        "old_model_sha256": OLD_MODEL_SHA,
        "models": comparison,
        "native_light_cold_trials": results,
    })


if __name__ == "__main__":
    main()
