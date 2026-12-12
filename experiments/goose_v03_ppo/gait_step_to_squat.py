"""Check the original squat from the finite step's measured ending stance."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np
import torch

from .continuous import Observer
from .evaluate import RawTrace, score_safety
from .gait_common_hot_entry import OUT as ENTRY, STAND_COMMAND, hold
from .gait_landing_recovery import first_safety_fault, replay
from .gait_retarget import feet, smooth
from .phase_squat_cycle import BoundedSquat, RELEASE
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .squat_phase import START_PHASE, TICKS
from .teacher import FoldEvidence, commands


OUT = OUTPUT / "gait_step_to_squat_round2"
POSE_CORRECTION_CAP = .08
FLAT_CORNERS = tuple(product(("light","heavy"),(False,True)))


def run_trial(job):
    mass, hot, blend_s, anchored = job
    torch.set_num_threads(1)
    label=f'{mass}_{"hot" if hot else "cold"}_{blend_s:g}'+("_anchored" if anchored else "")
    world=NativeWorld(mass,hot)
    actual=RawTrace(world)
    fold=FoldEvidence(world)
    observer=Observer(world.spec)
    skill=BoundedSquat(RELEASE/"release.json")
    source=ENTRY/f'{mass}_{"hot" if hot else "cold"}_blend0.4_entry_only.npz'
    targets,sites = [],[]
    args=[]
    initial=world.snapshot()

    def observe(w,before,rec):
        actual(w,before,rec)
        fold(w,before,rec)
        poses,_=feet(actual.scratch,actual.sites)
        sites.append(poses)

    def step(target, parameters):
        observer.observe(world,STAND_COMMAND)
        skill.advance(world,observer,target,observe)
        targets.append(target.copy())
        args.append(parameters)
        recent=RawTrace.__new__(RawTrace)
        recent.rows=actual.rows[-SUBSTEPS:]
        return first_safety_fault(recent,world.spec)

    with np.load(source) as recorded:
        prefix=recorded["targets"]
        for target in prefix:
            if step(target,[-1.,0.,0.]):
                raise RuntimeError("Previously qualified step prefix failed")
        pre=actual.arrays()
        exact={k:bool(np.array_equal(pre[k],recorded[k])) for k in
               ("qpos","qvel","foot_force","clearance","actuator_force")}
    if not all(exact.values()):
        raise RuntimeError("Original step ending state changed")
    start_pose=world.data.qpos.copy()
    start_com=pre["com"][-1].copy()
    foot_origin=np.array(sites[-1])
    start_s=world.data.time
    depth_origin_m=float(world.spec.stand[2]-start_pose[2])
    entry=hold({k:v[-round(2./PHYSICS_DT):] for k,v in pre.items()})
    incoming=prefix[-1]
    phase=START_PHASE+np.arange(TICKS)*POLICY_DT
    yaw=commands(phase)[:,8]
    phase0=skill.squat_targets(world,0,yaw[0]).astype(float)
    delta=incoming-phase0
    offset=np.zeros(18)
    if anchored:
        # Offset only the legs, only toward their own measured existing
        # final targets, and limit the additional travel symmetrically.
        offset[6:]=np.clip(delta[6:],-POSE_CORRECTION_CAP,POSE_CORRECTION_CAP)
    lo,hi=world.spec.command_ranges.T
    n0=len(actual.rows)
    fault=None
    for k in range(TICKS+round(3./POLICY_DT)):
        t=world.data.time-start_s
        elapsed=min(k,TICKS-1)
        correction=skill.squat_targets(world,elapsed,yaw[elapsed]).astype(float)+offset
        alpha=smooth(t/blend_s)
        ret=smooth((k-TICKS)*POLICY_DT)
        u=incoming + (correction-incoming)*alpha*(1.-ret)
        u=np.clip(u,lo,hi)
        fault=step(u,[elapsed*POLICY_DT,alpha,ret])
        if fault:
            break
    a=actual.arrays()
    q=world.snapshot()
    phase_end=n0+TICKS*SUBSTEPS
    safety=score_safety(actual,world.spec)
    evidence=None
    if len(fold.rows)>=phase_end:
        verifier=FoldEvidence(world)
        verifier.rows=np.array(fold.rows[n0:phase_end])
        verifier.rows[:,0]-=verifier.rows[0,0]
        _,evidence=verifier.summarize(phase,TICKS*SUBSTEPS)
    held=None
    complete=len(targets)==len(prefix)+TICKS+round(3./POLICY_DT)
    if complete and not fault:
        count=round(2./PHYSICS_DT)
        held=hold({k:v[-count:] for k,v in a.items()})
        qx=a["qpos"][-count:,:2]
        acquired=float(np.linalg.norm(qx-start_pose[:2],axis=1).max())
        held.update(max_planar_drift_from_actual_entry_mm=1000.*acquired,
                    COM_drift_from_actual_entry_mm=float(1000.*np.linalg.norm(
                        a["com"][-count:,:2]-start_com[:2],axis=1).max()),
                    foot_drift_max_mm=(1000.*np.linalg.norm(np.array(sites[-count:])[:,:,:2]-
                                                         foot_origin[:,:2],axis=2).max(axis=0)).tolist(),
                    returned_to_actual_targets=bool(np.array_equal(np.asarray(targets[-100:]),
                                                                 np.repeat(incoming[None],100,axis=0))))
    passed=bool(complete and safety["pass"] and entry["passed"] and evidence and evidence["pass"]
                and held and held["passed"] and held["max_planar_drift_from_actual_entry_mm"]<=15.
                and held["returned_to_actual_targets"])
    saved=np.array(targets)
    validated, _=replay(NativeWorld(mass,hot),saved)
    b=validated.arrays()
    final_exact={k:bool(np.array_equal(a[k],b[k])) for k in ("qpos","qvel","foot_force","actuator_force","clearance")}
    if not all(final_exact.values()) or q["steps"]!=len(targets)*SUBSTEPS or initial["steps"]!=0:
        raise RuntimeError("Full native action cold-object replay changed")
    path=OUT/f"{label}.npz"
    write_npz(path,**a,targets=saved,sole_position=sites,fold_evidence=fold.rows,phase_and_blend=args)
    report=dict(case=label, mass=mass,hot=hot,blend_s=blend_s,anchored=anchored,source_sha=digest(source),
                exact_original_entry=exact,actual_entry_hold=entry,entry_s=start_s,
                actual_entry_official_height_drop_mm=1000.*depth_origin_m,
                entry_root_xyz_m=start_pose[:3].tolist(),unclipped_landing_delta_rad=delta.tolist(),
                actual_leg_bias_rad=offset[6:].tolist(),first_fault=fault,
                first_fault_since_squat_request_s=None if not fault else fault["solved_time_s"]-start_s,
                no_reset_steps=q["steps"],fold_evidence=evidence,final_hold=held,safety=safety,
                passed=passed,exact_full=final_exact,trace=path.name,trace_sha=digest(path))
    write_json(OUT/f"{label}.json",report)
    print(json.dumps(report),flush=True)
    return report


def cold_verify(results):
    audited=[]
    for row in results:
        if not row["passed"]:
            continue
        path=OUT/row["trace"]
        with np.load(path) as saved:
            trace,_=replay(NativeWorld(row["mass"],row["hot"]),saved["targets"])
            a=trace.arrays()
            checks={k:bool(np.array_equal(a[k],saved[k])) for k in ("qpos","qvel","foot_force","actuator_force")}
        if not all(checks.values()):
            raise RuntimeError("Cold process replay mismatch")
        audited.append(dict(case=row["case"],trace=path.name,exact=checks))
    write_json(OUT/"cold_replay.json",audited)


def main():
    with ProcessPoolExecutor(2) as pool:
        simple=list(pool.map(run_trial,[(m,h,.4,False) for m,h in FLAT_CORNERS]))
        smooth_direct=list(pool.map(run_trial,[(m,h,1.2,False) for m,h in FLAT_CORNERS
                                              if not next(r for r in simple if (r["mass"],r["hot"])==(m,h))["passed"]]))
        anchored=list(pool.map(run_trial,[(m,h,1.2,True) for m,h in FLAT_CORNERS
                                         if not any(r["passed"] and (r["mass"],r["hot"])==(m,h)
                                                    for r in simple+smooth_direct)]))
    results=simple+smooth_direct+anchored
    write_json(OUT/"decision.json",dict(cases=results,qualified=sum(r["passed"] for r in results),
        groups=dict(Counter(r["first_fault"]["axis"] or "contact"
                            if r["first_fault"] else "none" for r in results)),
        squat_release_sha=digest(RELEASE/"release.json"),
        original_fold_gate_unchanged=True))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold",action="store_true")
    if parser.parse_args().cold:
        cold_verify(json.loads((OUT/"decision.json").read_text())["cases"])
    else:
        main()
