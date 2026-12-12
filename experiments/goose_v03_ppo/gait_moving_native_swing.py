"""From a measured moving support transfer, lift and land the right shoe."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import mujoco as mj
import numpy as np

from . import gait_alternate_release as alt
from . import gait_alternate_yaw as yaw
from . import gait_heavy_native_release as common
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json


ROOT = OUTPUT / "gait_soft_inverse_round2/moving_soft_left/force_triggered"
SOURCE = ROOT / "trace.npz"
OUT = ROOT / "native_swing"
SEED = 26120314
BASE = np.array([.15, .34, .060, .044, -.010, .16, .00, .016, 1.2, -.035])
LOW = np.array([.075, .18, .025, .018, -.035, .02, -.085, -.045, .50, -.115])
HIGH = np.array([.245, .54, .140, .094, .035, .32, .085, .085, 1.8, .07])
WORK = {}


def prepare():
    meta = json.loads((ROOT / "report.json").read_text())
    desired = meta["start"] + meta["transitions"][0]["t"]
    with np.load(SOURCE) as saved:
        actions = saved["targets"]
        source = {k: saved[k] for k in ("time", "qpos", "qvel", "foot_force", "clearance", "sole_position", "com")}
    tick = round(desired / POLICY_DT)
    count = tick * SUBSTEPS
    original_force = source["foot_force"][count - 1]
    if original_force[0] < 10. or original_force[1] >= .5:
        raise RuntimeError("Expected moving transfer trigger is not an actual unloaded boundary")
    world = NativeWorld()
    neutral = world.data.subtree_com[world.model.body("torso").id].copy()
    trace, _ = replay(world, actions[:tick])
    result = trace.arrays()
    exact = {k: bool(np.array_equal(result[k], source[k][:count])) for k in
             ("qpos", "qvel", "foot_force", "clearance")}
    safety = score_safety(trace, world.spec)
    if not all(exact.values()) or not safety["pass"]:
        raise RuntimeError("Moving source prefix changed")
    axis = world.spec.names.index("left_ankle_pitch")
    fault = meta["actual_fault"]["time_s"]
    fault_id = min(len(source["time"]) - 1, round(fault / PHYSICS_DT)-1)
    state = dict(source_sha=digest(SOURCE), initial_load_n=original_force.tolist(),
                 right_clearance_mm=float(source["clearance"][count-1,1] * 1000.),
                 time_s=world.data.time, exact_prefix=exact, prefix_safety=safety,
                 first_nominal_fault=meta["actual_fault"],
                 first_nominal_fault_load_n=source["foot_force"][fault_id].tolist(),
                 fault_left_ankle_q_dq=[float(source["qpos"][fault_id, world.spec.qpos_adr[axis]]),
                                       float(source["qvel"][fault_id,world.spec.qvel_adr[axis]])],
                 initial_left_ankle_q_dq=[float(world.data.qpos[world.spec.qpos_adr[axis]]),
                                          float(world.data.qvel[world.spec.qvel_adr[axis]])])
    return world, actions[:tick], actions[tick:], neutral, state


def swing(world, incoming, original, params):
    up_s, land_s, dx, dz, dy, knee, left_roll, left_ankle, brake_gain, left_hip = params
    land_s = max(land_s, up_s+.08)
    trace = RawTrace(world)
    model, spec = world.model, world.spec
    data = mj.MjData(model)
    positions, actions = [], []
    qadr = spec.qpos_adr
    dadr = spec.qvel_adr
    cols = np.arange(7, 12)
    main = np.arange(6, 12)
    lo, hi = spec.command_ranges.T
    angle = world.data.qpos[qadr].copy()
    left_pitch = spec.names.index("left_ankle_pitch")
    left_knee = spec.names.index("left_knee_pitch")
    yaw_axis = spec.names.index("right_hip_yaw")
    torso = trace.torso
    jp, jr = np.empty((3, model.nv)), np.empty((3, model.nv))
    target_quaternion, rotation_error = np.empty(4), np.empty(3)

    def kinematics():
        data.qpos[:] = world.data.qpos
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
    kinematics()
    anchor, orientation = feet(data, trace.sites)
    desired_heading = orientation[1].copy()

    def observe(w, before, rec):
        trace(w, before, rec)
        p, _ = feet(trace.scratch, trace.sites)
        positions.append(p)

    for tick in range(45):
        t = tick * POLICY_DT
        lift = smooth(t / up_s) * (1. - smooth((t - up_s) / (land_s - up_s)))
        reach = smooth((t - .025) / max(.06, land_s - .05))
        entry = smooth(t / .060)
        soft = smooth(t / .080)
        relax = smooth((t - land_s) / .26)
        target = incoming.copy()
        # Keep early support effort from its actual moving trace, then remove
        # this feedforward smoothly. Never reuse the old right-foot commands.
        lead = (1. - smooth((t - .04) / .14))
        base = original[min(tick, len(original) - 1)]
        target[12:] += lead * (base[12:] - incoming[12:])
        target[13] += left_roll * soft * (1. - .65 * relax)
        target[14] += left_hip * soft * (1. - .5 * relax)
        target[left_pitch] += left_ankle * soft * (1. - .55 * relax)
        q, v = world.data.qpos[qadr[left_pitch]], world.data.qvel[dadr[left_pitch]]
        margin = spec.hard_ranges[left_pitch, 0] + .16
        correction = np.clip(brake_gain * max(0., margin - q - .060 * min(0., v)), 0., .16)
        target[left_pitch] += soft * correction
        target[left_knee] -= .18 * soft * correction
        kinematics()
        sole, now_rotation = feet(data, trace.sites)
        want = anchor[1] + np.array([dx * reach, dy * reach, dz * lift])
        mj.mj_jacSite(model, data, jp, jr, trace.sites[1])
        mj.mju_mat2Quat(target_quaternion, (desired_heading @ now_rotation[1].T).ravel())
        mj.mju_quat2Vel(rotation_error, target_quaternion, 1.)
        j = np.vstack((jp[:, dadr[cols]], .047*jr[:, dadr[cols]], .052*np.eye(len(cols))))
        error = np.r_[want - sole[1], .047*rotation_error, np.zeros(len(cols))]
        delta = np.linalg.lstsq(j, error, rcond=None)[0]
        target[main] = (1. - entry) * incoming[main] + entry * world.data.qpos[qadr[main]]
        target[cols] += np.clip(delta, -.27, .27)
        target[9] += knee * lift
        target[8] -= .55 * knee * lift
        target[yaw_axis] = (1. - entry) * incoming[yaw_axis] + entry * (
            angle[yaw_axis] - .035 * world.data.qvel[dadr[yaw_axis]])
        target[5] = 0.
        target = np.clip(target, lo, hi)
        world.step(target, observe)
        actions.append(target.copy())
        latest = RawTrace.__new__(RawTrace)
        latest.rows = trace.rows[-SUBSTEPS:]
        if first_safety_fault(latest, spec):
            break
    return trace, np.array(positions), np.array(actions)


def init(snapshot, incoming, original):
    WORK.update(world=NativeWorld(), snapshot=snapshot, incoming=incoming, original=original)


def assess(item):
    idx, params = item
    world = WORK["world"]
    world.restore(WORK["snapshot"])
    trace, sole, _ = swing(world, WORK["incoming"], WORK["original"], params)
    return dict(index=idx, params=params.tolist(), **alt.assess(trace, sole, world.spec))


def rank(row):
    if row["eligible_release"]:
        return common.rank(row)
    return (True, 0., -row["safe_clear_s"], -row["airborne_forward_mm"],
            -(row["maximum_supported_clearance_mm"] or 0.))


def optimize(state, incoming, original):
    rng = np.random.default_rng(SEED)
    mean, spread = BASE.copy(), .27*(HIGH-LOW)
    polls = []
    with ProcessPoolExecutor(2, initializer=init, initargs=(state, incoming, original)) as pool:
        for _ in range(4):
            values = np.clip(rng.normal(mean, spread, (32, len(mean))), LOW, HIGH)
            values[0] = mean
            polls += list(pool.map(assess, enumerate(values, len(polls))))
            elite = sorted(polls, key=rank)[:8]
            best = np.array([r["params"] for r in elite])
            mean = best.mean(axis=0)
            spread = np.maximum(.065*(HIGH-LOW), .67*best.std(axis=0)+.33*spread)
            print(f"done {len(polls)} eligible {sum(r['eligible_release'] for r in polls)} ", flush=True)
    return sorted(polls, key=rank)


def main():
    world, prefix, original, neutral, source = prepare()
    trials = optimize(world.snapshot(), prefix[-1], original)
    best = trials[0]
    trace, sole, actions = swing(world, prefix[-1], original, best["params"])
    observed = alt.assess(trace, sole, world.spec)
    if any(best[k] != observed[k] for k in observed):
        raise RuntimeError("Moving release changed after exact fresh prefix")
    yaw.save("selected_release", prefix, actions, trace, OUT)
    recovery = common.recover(prefix, actions, best, neutral, "light", OUT, swing=1) if best["eligible_release"] else None
    hold = common.verify_hold(best, "light", OUT) if recovery and recovery["physical_half_second_pass"] else None
    result = dict(source=source, trials=len(trials), eligible=sum(r["eligible_release"] for r in trials),
                  best=best, recovery=recovery, hold=hold,
                  fault_counts=dict(Counter((r["first_fault"]["axis"] or "contact")
                                            if r["first_fault"] else "none" for r in trials)))
    write_json(OUT / "trials.json", trials)
    write_json(OUT / "decision.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
