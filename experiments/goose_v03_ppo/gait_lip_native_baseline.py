"""Replay LIP seed controls from the verified native moving entries."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_orbit_dynamics import state_error
from .gait_pace_probe import contacts
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT=OUTPUT/"gait_orbit_round3"
ENTRY=ROOT/"entry_bank"
REF=ROOT/"lip_reference"
OUT=ROOT/"lip_native_baseline"
ROWS=(0,5,6)
WIDTHS=(230,280)
CHECK=("qpos","qvel","foot_force","clearance","actuator_force")
FF_LIMIT_RAD=.035
WORK={}


def read():
    manifest=json.loads((ENTRY/"manifest.json").read_text())
    receipt=json.loads((ENTRY/"cold_replay.json").read_text())
    picked={p["row"] for p in receipt["entries"] if p["actual_prefix_snapshot_exact"]}
    path=Path(manifest["file"])
    if digest(path)!=manifest["file_sha256"] or not set(ROWS)<=picked:
        raise RuntimeError("A chosen real entry does not have exact admission evidence")
    source={p["id"]:p for p in manifest["sources"]}
    with np.load(path) as saved:
        states={i:dict({k:saved[k][i].copy() for k in
                 ("integration","qpos","qvel","support","swing","previous_targets","sole_position",
                  "sole_rotation","world_com","com_velocity","foot_force","clearance","fixed_heading")},
                 entry=manifest["rows"][i],snapshot=json.loads(saved["snapshot"][i].item()),
                 source=source[manifest["rows"][i]["source"]]) for i in ROWS}
    seeds={}
    for width in WIDTHS:
        seed=REF/f"width_{width}mm.npz"
        with np.load(seed) as a:
            seeds[width]={k:a[k] for k in ("targets","time_s","qpos","qvel","support_side",
                            "actual_sole_position_m","actual_sole_rotation","actual_com_m",
                            "actual_com_velocity_m_s")}
        seeds[width]["sha"]=digest(seed)
    return states,seeds


def yaw(matrix):
    return float(np.arctan2(matrix[1,0],matrix[0,0]))


def match(state, seed, spec):
    side=int(state["support"])
    swing=1-side
    real_rot=Rotation.from_euler("z",yaw(state["sole_rotation"][side])).as_matrix()
    real=real_rot.T@(state["sole_position"][swing]-state["sole_position"][side])
    actual_q=state["qpos"][spec.qpos_adr]
    costs=[]
    for k in np.flatnonzero(seed["support_side"]==side):
        # Leave multiple subsequent solves before the end of the sampled tape.
        if k>=len(seed["time_s"])-3:
            continue
        measured_r=seed["actual_sole_rotation"][k,side]
        ref_rot=Rotation.from_euler("z",yaw(measured_r)).as_matrix()
        p=seed["actual_sole_position_m"][k]
        foot=ref_rot.T@(p[swing]-p[side])
        rel=real-foot
        shape=actual_q[6:]-seed["targets"][k,6:]
        err=np.linalg.norm(rel/[.080,.050,.025]) + .45*np.sqrt(np.mean((shape/.35)**2))
        costs.append((float(err),int(k),rel.tolist()))
    _,k,difference=min(costs)
    at=seed["actual_sole_position_m"][k,side]
    rotation=real_rot @ Rotation.from_euler("z",yaw(seed["actual_sole_rotation"][k,side])).as_matrix().T
    translation=state["sole_position"][side]-rotation@at
    seed_world=seed["qpos"].copy()
    seed_world[:,:3]=seed_world[:,:3]@rotation.T+translation
    quat=Rotation.from_quat(seed_world[:,[4,5,6,3]])
    seed_world[:,3:7]=(Rotation.from_matrix(rotation)*quat).as_quat()[:,[3,0,1,2]]
    velocity_world=seed["qvel"].copy()
    velocity_world[:,:3]=velocity_world[:,:3]@rotation.T
    transformed=seed["actual_sole_position_m"]@rotation.T+translation
    com=seed["actual_com_m"]@rotation.T+translation
    return k, dict(actual_support=side,offset_m=translation.tolist(),yaw_degrees=float(np.rad2deg(yaw(rotation))),
                   residual_swing_position_at_entry_m=difference,
                   entry_leg_delta_rad=(actual_q[6:]-seed["targets"][k,6:]).tolist(),
                   initial_geometric_com_delta_m=(state["world_com"]-com[k]).tolist(),
                   matched_reference_time_s=float(seed["time_s"][k])),seed_world,velocity_world,transformed,com


def execute(w,state,seed,blend,feedforward):
    spec=w.spec
    t0=w.data.time
    k0, alignment, qref,vref,footref,comref=match(state,seed,spec)
    trace=RawTrace(w)
    soles=[]
    used=[]
    ref_index=[]
    maximum_feedforward=0.

    def observe(w,before,record):
        trace(w,before,record)
        current,_=feet(trace.scratch,trace.sites)
        soles.append(current)
    fault=None
    last=np.asarray(state["previous_targets"],dtype=float)
    lower,upper=spec.command_ranges.T
    for k in range(k0,len(qref)):
        alpha=smooth((k-k0)*POLICY_DT/blend)
        q_target=seed["targets"][k]
        u=q_target.copy()
        if feedforward:
            q=w.data.qpos[spec.qpos_adr]
            v=w.data.qvel[spec.qvel_adr]
            v_ref=seed["qvel"][k,spec.qvel_adr]
            # Evaluate the desired PD task at measured q and qdot and convert
            # back into absolute position under the official native Drive.
            effort=spec.kp*(q_target-q)+spec.kd*(v_ref-v)
            mapped=q+(effort+spec.kd*v)/spec.kp
            extra=np.clip(mapped-q_target,-FF_LIMIT_RAD,FF_LIMIT_RAD)
            extra[:6]=0.
            maximum_feedforward=max(maximum_feedforward,float(np.max(np.abs(extra))))
            u+=extra
        target=np.clip(last+alpha*(u-last),lower,upper)
        target[5]=0.
        w.step(target,observe)
        used.append(target.copy())
        ref_index.append(k)
        recent=RawTrace.__new__(RawTrace)
        recent.rows=trace.rows[-SUBSTEPS:]
        fault=first_safety_fault(recent,spec)
        if fault:
            break
    raw=trace.arrays()
    usable=len(trace.rows) if fault is None else max(0,round((fault["solved_time_s"]-t0)/PHYSICS_DT)-1)
    h=state["fixed_heading"]
    p=np.array(soles)
    oriented=p.copy()
    oriented[:,:,0]=p[:,:,:2]@h
    events=contacts(raw,oriented,usable)
    for event in events:
        event["solved_time_s"]=event["pre_solve_touchdown_s"]+PHYSICS_DT
    f=raw["foot_force"][:usable]
    s=int(state["support"]); sw=1-s
    both=np.flatnonzero((f[:,s]>10.)&(f[:,sw]>5.))
    first_contact=None
    if len(both):
        i=int(both[0])
        first_contact=dict(solved_time_s=float(raw["time"][i]+PHYSICS_DT),
                           loads_n=f[i].tolist(),clearance_m=raw["clearance"][i].tolist())
    time=usable*PHYSICS_DT
    distance=float((raw["com"][usable-1,:2]-state["world_com"][:2])@h) if usable else 0.
    first_rollout_error=state_error(w.model,raw["qpos"][0],raw["qvel"][0],qref[k0],vref[k0])
    target_error=state_error(w.model,w.data.qpos,w.data.qvel,qref[ref_index[-1]],
                             vref[ref_index[-1]])
    report=dict(alignment=alignment,blend_s=blend,feedforward=feedforward,
                feedforward_peak_rad=maximum_feedforward,physical_contacts=events,
                first_loaded_bilateral_window=first_contact,first_fault=fault,
                safety=score_safety(trace,spec),safe_time_s=time,
                fixed_heading_forward_m=distance,fixed_heading_average_speed_m_s=distance/time if time else None,
                executed_control_ticks=len(used), available_control_ticks=len(qref)-k0,
                actual_to_seed_first_state_error=first_rollout_error.tolist(),
                actual_to_seed_final_state_error=target_error.tolist())
    anchors=dict(anchored_qpos=qref,anchored_qvel=vref,anchored_sole_position=footref,anchored_com=comref,
                 used_ref_index=np.array(ref_index))
    return report,trace,p,np.array(used),anchors


def initialize():
    states,seeds=read()
    WORK.update(states=states,seeds=seeds,world=NativeWorld())


def trial(args):
    row,width,blend,ff=args
    state=WORK["states"][row]
    w=WORK["world"]
    w.restore(dict(**state["snapshot"],integration=state["integration"]))
    r,*_=execute(w,state,WORK["seeds"][width],blend,ff)
    return dict(entry_row=row,width_mm=width,entry_speed_m_s=state["entry"]["speed_m_s"],**r)


def confirm(label,row):
    states,seeds=read()
    state=states[row["entry_row"]]
    path=Path(state["source"]["source_path"])
    if digest(path)!=state["source"]["source_sha256"]:
        raise RuntimeError("Original controls no longer match the entry receipt")
    with np.load(path) as source:
        base=source["targets"][:state["entry"]["source_tick"]]
    w=NativeWorld()
    prefix,p=replay(w,base)
    solid=w.snapshot()
    if not (np.array_equal(solid["integration"],state["integration"])
            and solid["drive"]==state["snapshot"]["drive"] and score_safety(prefix,w.spec)["pass"]):
        raise RuntimeError("Official no-reset replay changed the actual initial state")
    result,tail,q,actions,anchors=execute(w,state,seeds[row["width_mm"]],row["blend_s"],row["feedforward"])
    if any(result[k]!=row[k] for k in result):
        raise RuntimeError(f"Cached entry execution differs from native neutral case {label}")
    route=np.vstack((base,actions))
    independent,soles=replay(NativeWorld(),route)
    exact={}
    a,b,c=independent.arrays(),prefix.arrays(),tail.arrays()
    for k in CHECK:
        exact[k]=bool(np.array_equal(a[k],np.concatenate((b[k],c[k]),axis=0)))
    if not all(exact.values()):
        raise RuntimeError("Complete native trajectory did not independently replay")
    destination=OUT/f"{label}.npz"
    write_npz(destination,**a,targets=route,sole_position=soles,**anchors)
    return dict(**row,exact_no_reset_replay=exact,trace=destination.name,trace_sha=digest(destination),
                original_source_sha=digest(path),reference_sha=seeds[row["width_mm"]]["sha"])


def main():
    with ProcessPoolExecutor(2,initializer=initialize) as pool:
        rows=list(pool.map(trial,product(ROWS,WIDTHS,(.04,.08),(False,True))))
    def rank(r):
        forward=sum(e["site_forward_unload_to_touchdown_mm"]>=5. for e in r["physical_contacts"])
        return (forward,r["safety"]["pass"],r["safe_time_s"],r["fixed_heading_forward_m"])
    best=max(rows,key=rank)
    failed=[r for r in rows if r["first_fault"]]
    decisive=min(failed,key=lambda r:(r["safe_time_s"],-r["entry_speed_m_s"])) if failed else None
    result=dict(cases=rows, best=confirm("best_native",best),
                earliest_failure=confirm("representative_failure",decisive) if decisive else None,
                scope="Original native driver applied to geometric seed; no gait speed claim",
                full_safe_cases=sum(r["safety"]["pass"] for r in rows),
                supported_forward_contacts=sum(sum(e["site_forward_unload_to_touchdown_mm"]>=5.
                                               for e in r["physical_contacts"]) for r in rows))
    write_json(OUT/"decision.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}),flush=True)


if __name__=="__main__":
    main()
