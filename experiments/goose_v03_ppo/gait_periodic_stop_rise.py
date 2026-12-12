"""Try one full-height rise from each independently admitted crouched stop."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json

import numpy as np
import torch

from . import gait_periodic_stop as stopped
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_retarget import feet, smooth
from .phase_squat_cycle import BoundedSquat, RELEASE
from .plant import PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


OUT=stopped.OUT/"full_height"
CHECK=("qpos","qvel","foot_force","actuator_force","clearance")
RAMP=1.2
HOLD=2.


def case(record, knee_inset=0., output=OUT):
    torch.set_num_threads(1)
    scene=record["scene"]
    path=stopped.OUT/record["selected"]["trace"]
    with np.load(path) as saved:
        targets=saved["targets"]
        init=saved["initial_qpos"]
        prefix={k:saved[k] for k in CHECK}
    w=stopped.world_for(record["configuration"],init)
    skill=BoundedSquat(RELEASE/"release.json")
    raw=RawTrace(w)
    poses=[]
    def observe(world,before,r):
        raw(world,before,r)
        p,_=feet(raw.scratch,raw.sites)
        poses.append(p)
    for target in targets:
        w.step(target,observe)
    a=raw.arrays()
    exact={k:bool(np.array_equal(a[k],prefix[k])) for k in CHECK}
    if not all(exact.values()) or not score_safety(raw,w.spec)["pass"]:
        raise RuntimeError("The stopped prefix did not replay safely")
    anchor=w.data.qpos[:3].copy()
    initial_feet=np.array(poses[-1])
    start=w.data.time
    incoming=targets[-1]
    issued=[]
    fault=None
    n=round(RAMP/POLICY_DT)
    end_pose=None
    for i in range(n+round(HOLD/POLICY_DT)):
        if i<n:
            actor=skill.squat_targets(w,0,0.).astype(float)
            alpha=smooth(i*POLICY_DT/RAMP)
            command=incoming+alpha*(actor-incoming)
            command[:6]=incoming[:6]
            if knee_inset:
                axes=[w.spec.names.index(f"{side}_knee_pitch") for side in ("left","right")]
                command[axes]+=alpha*knee_inset*np.array([-1.,1.])
                command[axes]=np.clip(command[axes],*w.spec.command_ranges[axes].T)
        else:
            if i==n:
                end_pose=w.data.qpos[:3].copy()
            command=issued[-1].copy()
        command[5]=0.
        w.step(command,observe)
        issued.append(command.copy())
        recent=RawTrace.__new__(RawTrace)
        recent.rows=raw.rows[-SUBSTEPS:]
        fault=first_safety_fault(recent,w.spec)
        if fault:
            break
    hold=None
    a=raw.arrays()
    complete=len(issued)==n+round(HOLD/POLICY_DT) and not fault
    if complete:
        length=round(HOLD/PHYSICS_DT)
        q=a["pre_qpos"][-length:]
        nominal_z=w.spec.stand[2]+(init[2]-w.spec.stand[2])
        up=1.-2.*np.square(q[:,4:6]).sum(axis=1)
        h=float(np.abs(q[:,2]-nominal_z).max())
        exact_z=float(np.abs(q[:,2]-w.spec.stand[2]).max())
        xy=float(np.linalg.norm(q[:,:2]-end_pose[:2],axis=1).max())
        foot_after=np.array(poses[-length:])
        foot_dist=1000.*np.linalg.norm(foot_after[:,:,:2]-initial_feet[:,:2],axis=2).max(axis=0)
        f=a["foot_force"][-length:].min(axis=0)
        hold=dict(full_height=bool(h<=.015), native_neutral_absolute_error_mm=1000.*exact_z,
                  terrain_spawn_height_error_mm=1000.*h,minimum_upright=float(up.min()),
                  planar_drift_mm=1000.*xy,min_loads_n=f.tolist(),sole_drift_vs_stop_mm=foot_dist.tolist())
        hold["pass"]=bool(hold["full_height"] and up.min()>=.99 and xy<=.015 and f.min()>10.)
    commands=np.vstack((targets,issued))
    file=output/f"{scene}.npz"
    write_npz(file,**a,targets=commands,initial_qpos=init,sole_position=poses)
    safety=score_safety(raw,w.spec)
    result=dict(scene=scene,configuration=record["configuration"], source_sha=digest(path),
                preserved_exact_stop_prefix=exact, rise_from_s=start,rise_elapsed_s=w.data.time-start,
                first_fault=fault,full_hold=hold, safety=safety,knee_inset_rad=knee_inset,
                passed=bool(safety["pass"] and hold and hold["pass"]),
                trace=file.name,trace_sha=digest(file),stop_root_xyz_m=anchor.tolist())
    write_json(output/f"{scene}.json",result)
    print(json.dumps(result),flush=True)
    return result


def cold(output=OUT):
    d=json.loads((output/"decision.json").read_text())
    checks=[]
    for record in d["cases"]:
        if not record["passed"]:
            continue
        with np.load(output/record["trace"]) as a:
            w=stopped.world_for(record["configuration"],a["initial_qpos"])
            r=RawTrace(w)
            for cmd in a["targets"]:
                w.step(cmd,r)
            b=r.arrays()
            exact={k:bool(np.array_equal(a[k],b[k])) for k in CHECK}
        if not all(exact.values()):
            raise RuntimeError("Cold full-stop/rise replay diverged")
        checks.append(dict(scene=record["scene"],exact=exact,trace=record["trace"]))
    write_json(output/"cold_replay.json",checks)


def main(knee_inset=False):
    parent=json.loads((stopped.OUT/"decision.json").read_text())
    configs=[r for r in parent["cases"] if r["selected"]["passed"]]
    if knee_inset:
        output=OUT/"flat_knee_inset"
        results=[case(next(r for r in configs if r["scene"]=="flat"), .0045, output)]
        write_json(output/"decision.json",dict(cases=results,passed=sum(r["passed"] for r in results)))
        return
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(case,configs))
    write_json(OUT/"decision.json",dict(cases=results,passed=sum(r["passed"] for r in results)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold",action="store_true")
    parser.add_argument("--flat-knee-inset",action="store_true")
    args=parser.parse_args()
    if args.cold:
        cold(OUT/"flat_knee_inset" if args.flat_knee_inset else OUT)
    else:
        main(args.flat_knee_inset)
