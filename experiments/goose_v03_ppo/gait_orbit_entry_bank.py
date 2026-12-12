"""Replay original native tapes to publish diverse, exact moving entry states."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np
import torch

from .evaluate import RawTrace
from .gait_fast_stop import SOURCE as FAST
from .gait_landing_recovery import first_safety_fault
from .gait_retarget import feet
from .incremental import float_array, frame
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, XML_SHA, digest, write_json, write_npz
from .policy import ActionMap, HISTORY


OUT=OUTPUT/"gait_orbit_round3/entry_bank"
EXACT=OUTPUT/"gait_moving_bank_round2/manifest.json"
MAX_ROWS=24
BINS=(.055,.10,.15,.20,.25,.35,1.)


def provenance():
    m=json.loads(EXACT.read_text())
    old=next(r for r in m["cases"] if r["case"]==["light",False,"flat"])
    prior_path=Path(old["file"])
    if digest(prior_path)!=old["file_sha256"]:
        raise RuntimeError("Original exact PPO momentum bank changed")
    for item in old["sources"]:
        if digest(Path(item["source"]))!=item["sha256"]:
            raise RuntimeError("Prior moment bank target tape changed")
    paths=[(FAST,digest(FAST),False),*((Path(row["source"]),row["sha256"],True) for row in old["sources"])]
    return paths,prior_path


def fixed_heading(path,w):
    with np.load(path) as a:
        if "fixed_heading" in a:
            x=np.array(a["fixed_heading"],dtype=float)
            return x[:2]/np.linalg.norm(x[:2]),"original fixed heading"
    return np.array([1.,0.]),"original neutral +X"


def collectible(world,raw,scratch,jac,heading,last,history,tick,contact_substeps):
    r=raw.rows[-1]
    normals=r["foot_force"]
    foot=r["clearance"]
    s=0 if normals[0]>10. and normals[1]<.5 and foot[1]>.005 else (
        1 if normals[1]>10. and normals[0]<.5 and foot[0]>.005 else -1)
    if s<0 or contact_substeps[s]<4:
        return None
    scratch.qpos[:]=world.data.qpos
    mj.mj_kinematics(world.model,scratch)
    mj.mj_comPos(world.model,scratch)
    mj.mj_jacSubtreeCom(world.model,scratch,jac,raw.torso)
    velocity=jac@world.data.qvel
    forward=float(velocity[:2]@heading)
    root_rotation=scratch.xmat[raw.torso].reshape(3,3)
    up=float(root_rotation[2,2])
    if forward<.055 or velocity[0] <= .055 or up<=.94 or last[5]!=0.:
        return None
    points,rotations=feet(scratch,raw.sites)
    snap=world.snapshot()
    return dict(integration=snap.pop("integration"),snapshot=json.dumps(snap,sort_keys=True),
        previous_targets=last.copy(),history=np.array(history),support=s,swing=1-s,
        time_s=tick*POLICY_DT,source_tick=tick,qpos=world.data.qpos.copy(),qvel=world.data.qvel.copy(),
        foot_force=normals.copy(),clearance=foot.copy(),com_velocity=velocity.copy(),
        world_com=scratch.subtree_com[raw.torso].copy(),sole_position=points,sole_rotation=rotations,
        fixed_heading=heading.copy(),actual_torso_heading_rad=float(np.arctan2(root_rotation[1,0],root_rotation[0,0])),
        forward_speed_m_s=forward,side_speed_m_s=float(velocity[:2]@np.array([-heading[1],heading[0]])),
        upright=up,preceding_single_support_s=float(contact_substeps[s]*PHYSICS_DT))


def gather(task):
    torch.set_num_threads(1)
    index,path,sha,old=task
    w=NativeWorld()
    raw=RawTrace(w)
    scratch=mj.MjData(w.model)
    jac=np.empty((3,w.model.nv))
    spec=w.spec
    lo,hi=float_array(spec.command_ranges).T
    amap=ActionMap(lo,float_array(spec.neutral),hi,stable_stance=True)
    qadr,dadr=(torch.as_tensor(ids.copy(),dtype=torch.long) for ids in (spec.qpos_adr,spec.qvel_adr))
    history=[]
    last=spec.neutral.copy()
    support=np.zeros(2,dtype=int)
    heading,axis_source=fixed_heading(path,w)
    records=[]
    with np.load(path) as s:
        actions=s["targets"]
        native_match={k:True for k in ("qpos","qvel","foot_force","actuator_force","clearance")}
        expected={k:s[k] for k in native_match} if not old else {}
    fault=None
    for i,action in enumerate(actions):
        history=[*history[-(HISTORY-1):],frame(w,amap,last,qadr,dadr)]
        candidate=None
        if raw.rows and len(history)==HISTORY:
            candidate=collectible(w,raw,scratch,jac,heading,last,history,i,support)
        raw.rows.clear()
        w.step(action,raw)
        fault=first_safety_fault(raw,w.spec)
        if not old:
            for key in native_match:
                native_match[key] &= bool(np.array_equal(expected[key][i*SUBSTEPS:(i+1)*SUBSTEPS],
                                                         np.array([r[key] for r in raw.rows])))
        if fault:
            break
        if candidate is not None and action[5]==0.:
            candidate.update(source_index=index,next_targets=action.copy())
            records.append(candidate)
        for r in raw.rows:
            f=r["foot_force"]
            c=r["clearance"]
            for side in (0,1):
                support[side]=support[side]+1 if f[side]>10. and f[1-side]<.5 and c[1-side]>.005 else 0
        last=action.copy()
    if not old and (fault or not all(native_match.values())):
        raise RuntimeError("Current frozen six-step tape diverged during independent replay")
    return records,dict(id=index,source_path=str(path),source_sha256=sha,old_exact_bank_provenance=old,
                        heading_method=axis_source,original_recorded_plant_bitwise=native_match if not old else None,
                        candidate_count=len(records),first_fault=fault)


def diverse(rows):
    """Cover real side, speed, source and different support phases first."""
    groups={}
    for r in rows:
        velocity=r["forward_speed_m_s"]
        bucket=max(0,np.searchsorted(BINS,velocity,side="right")-1)
        groups.setdefault((r["support"],bucket),[]).append(r)
    result=[]
    def acceptable(row):
        return not any(u["source_index"]==row["source_index"] and u["support"]==row["support"]
                       and abs(u["source_tick"]-row["source_tick"])*POLICY_DT<.060-1.e-8 for u in result)
    priority=(3,2,1,4,5,0,6)
    for pass_ in range(3):
        for bucket in priority:
            for side in (0,1):
                pending=[p for p in groups.get((side,bucket),[]) if acceptable(p)]
                if not pending:
                    continue
                if pass_==0:
                    p=min(pending,key=lambda r:(r["source_index"]!=0,
                        abs(r["forward_speed_m_s"]-.5*(BINS[min(bucket,len(BINS)-2)]+BINS[min(bucket+1,len(BINS)-1)]))))
                else:
                    p=max(pending,key=lambda r:min((np.linalg.norm(r["qpos"][6:]-u["qpos"][6:])
                        +.5*abs(r["side_speed_m_s"]-u["side_speed_m_s"])
                        +.5*(r["source_index"]!=u["source_index"])
                        for u in result if u["support"]==side),default=0.))
                result.append(p)
                if len(result)==MAX_ROWS:
                    return result
    return result


def main():
    sources,older=provenance()
    tasks=[(i,*s) for i,s in enumerate(sources)]
    with ProcessPoolExecutor(2) as pool:
        findings=list(pool.map(gather,tasks))
    pool=[r for translated,_ in findings for r in translated]
    picked=diverse(pool)
    if not picked:
        raise RuntimeError("No safely verified moving entries exist")
    path=OUT/"entries.npz"
    write_npz(path,**{k:np.array([r[k] for r in picked]) for k in picked[0]})
    with np.load(older) as before:
        known=set(u.tobytes() for u in before["integration"])
    summary=[]
    for i,row in enumerate(picked):
        summary.append(dict(row=i,source=row["source_index"],source_tick=row["source_tick"],
                            time_s=row["time_s"],support=("left","right")[row["support"]],
                            speed_m_s=row["forward_speed_m_s"],world_com=row["world_com"].tolist(),
                            was_in_exact_ppo_flat_bank=row["integration"].tobytes() in known))
    write_json(OUT/"manifest.json",dict(scope="Observed moving light cold flat contact entries, no deployment qualification",
             clock_hz=[200,50],robot_model_sha256=XML_SHA["light"],mujoco=mj.__version__,
             exact_ppo_bank_manifest_sha256=digest(EXACT),sources=[r for _,r in findings],
             rows=summary,rows_count=len(summary),steady_or_static_excluded=True,
             collected_from_live_controls=len(pool), previous_target_is_actual=True,
             support_side_counts=dict(Counter(r["support"] for r in summary)),
             actual_ge_0_20_m_s=sum(r["speed_m_s"]>=.20 for r in summary),
             case=["light",False,"flat"],file=str(path),file_sha256=digest(path),
             requires_cold_receipt="cold_replay.json"))
    print(json.dumps({"candidate_count":len(pool),"selected":len(picked),
                      "speeds":[(r["support"],round(r["speed_m_s"],4)) for r in summary]}),flush=True)


def verify():
    manifest=json.loads((OUT/"manifest.json").read_text())
    path=Path(manifest["file"])
    if digest(path)!=manifest["file_sha256"] or XML_SHA["light"]!=manifest["robot_model_sha256"]:
        raise RuntimeError("Stored exact model/entry identity changed")
    results=[]
    with np.load(path) as banks:
        for source in manifest["sources"]:
            chosen=[r for r in manifest["rows"] if r["source"]==source["id"]]
            if not chosen:
                continue
            from_path=Path(source["source_path"])
            if digest(from_path)!=source["source_sha256"]:
                raise RuntimeError("Original action tape changed")
            by_tick={r["source_tick"]:r for r in chosen}
            with np.load(from_path) as f:
                targets=f["targets"]
            clean=NativeWorld()
            for tick,command in enumerate(targets[:max(by_tick)+1]):
                if tick not in by_tick:
                    clean.step(command)
                    continue
                row=by_tick[tick]["row"]
                recorded=json.loads(banks["snapshot"][row].item())
                reconstructed=clean.snapshot()
                state_equal=np.array_equal(reconstructed["integration"],banks["integration"][row])
                drive_equal=(reconstructed["drive"]==recorded["drive"] and reconstructed["steps"]==recorded["steps"])
                if not state_equal or not drive_equal or not np.array_equal(command,banks["next_targets"][row]):
                    raise RuntimeError("A published handoff differs from native prefix")
                if not np.array_equal(targets[tick-1],banks["previous_targets"][row]):
                    raise RuntimeError("Published previous native action changed")
                restored=NativeWorld()
                restored.restore(dict(**recorded,integration=banks["integration"][row]))
                a,b=RawTrace(clean),RawTrace(restored)
                clean.step(command,a)
                restored.step(command,b)
                left,right=a.arrays(),b.arrays()
                equal={k:bool(np.array_equal(left[k],right[k])) for k in
                       ("qpos","qvel","foot_force","clearance","actuator_force","drive_actual_joint_torque")}
                end0,end1=clean.snapshot(),restored.snapshot()
                if (not all(equal.values()) or not np.array_equal(end0["integration"],end1["integration"])
                    or end0["drive"]!=end1["drive"]):
                    raise RuntimeError("Restored one-control-tick physical and drive traces disagree")
                results.append(dict(row=row,source=source["id"],tick=tick,actual_prefix_snapshot_exact=True,
                                    qvel_and_actuator=equal,full_drive_exact=True))
    if len(results)!=manifest["rows_count"]:
        raise RuntimeError("The cold receipt omitted an entry")
    write_json(OUT/"cold_replay.json",dict(entries=results,passed=len(results),file_sha=digest(path)))
    print(f"Verified {len(results)} independently reconstructed entries across the original control tick",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    verify() if parser.parse_args().verify else main()
