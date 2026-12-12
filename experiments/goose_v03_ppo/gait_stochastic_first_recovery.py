"""Bounded native recovery after the original stochastic left/right placements."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .qualification import stationary


ROOT = OUTPUT / "gait_stochastic_witness_round2"
SOURCE = ROOT / "flat/G1_261203047.npz"
OUT = ROOT / "first_safe_recovery"
PAIR = ("rear_shell", "left_shin_back_part_0")
ENTRY_S = 13.18
HANDOFF_S = 14.32
RECOVERY_TICKS = 70
HOLD_TICKS = 100
SEED = 26120391
NAMES = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee_pitch",
         "right_hip_pitch", "right_knee_pitch", "left_ankle_pitch", "right_ankle_pitch",
         "left_ankle_roll", "right_ankle_roll")
LIMIT = np.array([.095, .105, .12, .125, .14, .14, .115, .115, .115, .115])
WORK = {}


def geometry(world):
    model = world.model
    scratch = mj.MjData(model)
    ids = [model.geom(name).id for name in PAIR]

    def distance(qpos):
        scratch.qpos[:] = qpos
        mj.mj_kinematics(model, scratch)
        return float(mj.mj_geomDistance(model, scratch, *ids, .20, None))
    return distance, ids


def prepare():
    world = NativeWorld()
    trace = RawTrace(world)
    distance, pair_ids = geometry(world)
    near = []
    exact_pair_contact = []

    def observe(w, before, rec):
        trace(w, before, rec)
        near.append(distance(before))
        for c in w.data.contact:
            if set(c.geom) == set(pair_ids):
                exact_pair_contact.append(dict(solved_s=rec["time"] + PHYSICS_DT, distance_m=float(c.dist)))

    with np.load(SOURCE) as a:
        target = a["targets"]
        first_qpos = a["initial_qpos"]
        if not np.array_equal(world.data.qpos, first_qpos):
            raise RuntimeError("Source does not start at official neutral")
        for cmd in target:
            world.step(cmd, observe)
            if world.steps == round(ENTRY_S / PHYSICS_DT):
                head = world.data.xmat[trace.torso].reshape(3, 3)[:2, 0].copy()
                head /= np.linalg.norm(head)
        result = trace.arrays()
        exact = {key: bool(np.array_equal(result[key], a[key]))
                 for key in ("qpos", "qvel", "foot_force", "actuator_force", "clearance")}
        end = round(HANDOFF_S/PHYSICS_DT)
        diagnostic = []
        for threshold in (.005, .003, .002, .001, .0005, 0.):
            ix = np.flatnonzero(np.asarray(near) < threshold)
            diagnostic.append(dict(threshold_mm=1000.*threshold,
                                   first_pre_solve_s=float(a["time"][ix[0]]) if len(ix) else None,
                                   geometry_distance_mm=float(1000.*near[ix[0]]) if len(ix) else None))
    if not all(exact.values()) or not exact_pair_contact:
        raise RuntimeError("Original native self contact did not reproduce")
    prefix = target[:end//SUBSTEPS]
    initial = NativeWorld()
    pre_trace, positions = replay(initial, prefix)
    safety = score_safety(pre_trace, initial.spec)
    if not safety["pass"]:
        raise RuntimeError("Fault precedes selected contact-avoidance boundary")
    data = pre_trace.arrays()
    orientation = positions.copy()
    orientation[:,:,0] = positions[:,:,:2] @ head
    original = [r for r in contacts(data, orientation, len(positions))
                if r["clear_start_s"] >= ENTRY_S+.35 and r["site_forward_unload_to_touchdown_mm"] >= 5.]
    if len(original) != 2 or [r["foot"] for r in original] != ["left", "right"]:
        raise RuntimeError("Handoff did not preserve original left/right placements")
    critical = diagnostic[-3]["first_pre_solve_s"]
    if not .040 < critical-HANDOFF_S < .120:
        raise RuntimeError("Initial collision correction is not in the planned window")
    axes = [initial.spec.names.index(n) for n in NAMES]
    data0 = initial.data.qpos.copy()
    derivatives = {}
    origin_distance = distance(data0)
    for i,n in zip(axes,NAMES):
        q = data0.copy()
        q[initial.spec.qpos_adr[i]] += .001
        derivatives[n] = float((distance(q)-origin_distance)/.001)
    meta = dict(source_sha=digest(SOURCE), exact_original_replay=exact, colliding_pair=list(PAIR),
                native_pair_contacts=exact_pair_contact, thresholds=diagnostic,
                original_first_fault=first_safety_fault(trace, world.spec), corrected_handoff_s=initial.data.time,
                handoff_distance_mm=1000.*origin_distance,
                handoff_load_n=pre_trace.rows[-1]["foot_force"].tolist(),
                handoff_com_m=pre_trace.rows[-1]["com"].tolist(), handoff_sole_m=positions[-1].tolist(),
                handoff_com_velocity_m_s=((data["com"][-1]-data["com"][-5])/(4*PHYSICS_DT)).tolist(),
                distance_gradient_m_per_rad=derivatives, preserved_prefix_landings=original)
    return initial, prefix, target[end//SUBSTEPS:], meta


def tail(world, source, params):
    trace = RawTrace(world)
    distance, _ = geometry(world)
    axis = np.array([world.spec.names.index(n) for n in NAMES])
    incoming = WORK["incoming"]
    # Use the actual pre-collision command stream first and then settle at
    # the achieved stance. Two knots shape early avoidance and terminal hold.
    first, terminal = params.reshape(2, len(NAMES))
    issued, soles, gaps = [], [], []

    def observe(w, before, rec):
        trace(w, before, rec)
        p,_ = feet(trace.scratch, trace.sites)
        soles.append(p)
        gaps.append(distance(before))

    for k in range(RECOVERY_TICKS+HOLD_TICKS):
        t = k*POLICY_DT
        i = min(k,len(source)-1)
        form = smooth(t/.085)
        settle = smooth((t-.085)/.56)
        nominal = source[i] + smooth((t-.10)/.28)*(incoming-source[i])
        target = nominal.copy()
        target[axis] += form*(1.-settle)*first + settle*terminal
        target = np.clip(target, *world.spec.command_ranges.T)
        target[5] = 0.
        world.step(target, observe)
        issued.append(target.copy())
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-SUBSTEPS:]
        if first_safety_fault(recent, world.spec):
            break
    return trace,np.array(soles),np.array(gaps),np.array(issued)


def evaluate(world, trace, soles, gaps, issued):
    a = trace.arrays()
    safety = score_safety(trace, world.spec)
    fault = first_safety_fault(trace, world.spec)
    complete = len(issued) == RECOVERY_TICKS+HOLD_TICKS and safety["pass"]
    hold_start = HANDOFF_S+RECOVERY_TICKS*POLICY_DT
    posture = stationary(a, hold_start, 2., settle=0.) if complete else None
    check = bool(complete and posture and posture["pass"])
    count = len(gaps) if fault is None else round((fault["solved_time_s"]-HANDOFF_S)/PHYSICS_DT)-1
    numeric = a["com"][max(0, count - 1)] - a["com"][0]
    avoided = bool(len(gaps) > round((14.475-HANDOFF_S)/PHYSICS_DT)
                   and np.min(gaps) >= -1.e-6
                   and (fault is None or fault["solved_time_s"] > 14.475+1.e-8))
    return dict(safety=safety, first_fault=fault, usable_substeps=count, minimum_pair_distance_mm=float(gaps.min()*1000.),
                avoided_original_contact=avoided, stable_hold=posture, qualified=check,
                last_safe_com_delta_mm=(1000.*numeric).tolist(),
                last_sole_xy_mm=(1000.*soles[-1,:,:2]).tolist())


def initialize(snap, incoming, source):
    WORK.update(world=NativeWorld(), snap=snap, incoming=incoming, source=source)


def trial(item):
    index, params = item
    world=WORK["world"]
    world.restore(WORK["snap"])
    trace,soles,gaps,targets = tail(world, WORK["source"], params)
    return dict(index=index, knot_rad=params.tolist(), **evaluate(world,trace,soles,gaps,targets))


def rank(r):
    return (not r["qualified"], not r["safety"]["pass"], not r["avoided_original_contact"],
            -r["usable_substeps"], -r["minimum_pair_distance_mm"])


def search(snapshot, incoming, source):
    rng = np.random.default_rng(SEED)
    limits = np.tile(LIMIT,2)
    mean = np.r_[[-.014,-.047,-.021,.010,0.,0.,0.,0.,0.,0.], np.zeros(len(NAMES))]
    std = .38*limits
    rows = []
    with ProcessPoolExecutor(2,initializer=initialize,initargs=(snapshot,incoming,source)) as pool:
        for _ in range(5):
            values = np.clip(rng.normal(mean,std,(32,len(mean))),-limits,limits)
            values[0] = mean
            rows += list(pool.map(trial,enumerate(values,len(rows))))
            elite = sorted(rows,key=rank)[:8]
            v = np.array([r["knot_rad"] for r in elite])
            mean = v.mean(axis=0)
            std = np.maximum(.08*limits,.66*v.std(axis=0)+.34*std)
            print(f"{len(rows)}: safe={sum(x['qualified'] for x in rows)} "
                  f"avoids={sum(x['avoided_original_contact'] for x in rows)} "
                  f"best={elite[0]['index']}",flush=True)
    return sorted(rows,key=rank)


def main():
    w,prefix,source,meta = prepare()
    reports = search(w.snapshot(),prefix[-1],source)
    best = reports[0]
    WORK["incoming"] = prefix[-1]
    tr,soles,gaps,issued = tail(w,source,np.array(best["knot_rad"]))
    now = evaluate(w,tr,soles,gaps,issued)
    if any(now[k] != best[k] for k in now):
        raise RuntimeError("Current native recovery did not reproduce cached result")
    full = np.vstack((prefix,issued))
    check, positions = replay(NativeWorld(),full)
    actual, expected = check.arrays(),tr.arrays()
    exact = {k:bool(np.array_equal(actual[k][-len(gaps):],expected[k]))
             for k in ("qpos","qvel","foot_force","actuator_force","clearance")}
    if not all(exact.values()):
        raise RuntimeError("Independent whole path changed")
    write_npz(OUT/"selected_recovery.npz",**actual,targets=full,sole_position=positions,
              pair_distance_after_handoff_m=gaps)
    write_json(OUT/"trials.json",reports)
    result = dict(original=meta,trial_count=len(reports),qualified=sum(r["qualified"] for r in reports),
                  original_pair_contact_avoided=sum(r["avoided_original_contact"] for r in reports),
                  exact_replay=exact,selected=best,
                  first_fault_counts=dict(Counter((r["first_fault"]["axis"] or "contact")
                                           if r["first_fault"] else "none" for r in reports)))
    write_json(OUT/"decision.json",result)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
