"""Round-trip native walk stop into the released streamed squat."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import torch

from .basic_skill_runner import BasicSkillRunner
from .continuous import Observer
from .dispatch import Command, Skill
from .evaluate import RawTrace, score_safety
from .gait_common_hot_entry import STAND_COMMAND, hold, setup
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .gait_retarget import feet, smooth
from .gait_step_ppo import frame_for
from .phase_squat_cycle import EXIT_TICKS
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .squat_phase import START_PHASE, TICKS
from .teacher import FoldEvidence


SOURCE=OUTPUT/"gait_periodic_stop_round2/full_height/static_footprint/selected.npz"
OUT=OUTPUT/"gait_walk_to_squat_round2"
EXPECTED_SHA="f8bc7cb0c13064e9c8bf37c7b7cb7ae32c54d9dd8301f3d6863a959509c9da9f"
CHECK=("pre_qpos","qpos","qvel","foot_force","clearance","actuator_force")


def case(hot, use_handoff=False, prepare_tick0=False, output=OUT):
    torch.set_num_threads(1)
    if digest(SOURCE)!=EXPECTED_SHA:
        raise RuntimeError("Frozen walking stop artifact changed")
    w=NativeWorld("light",hot)
    observer=Observer(w.spec)
    raw=RawTrace(w)
    fold=FoldEvidence(w)
    actions, soles = [], []
    history=None
    previous=torch.from_numpy(w.spec.neutral.copy())[None]

    def watch(w,before,rec):
        raw(w,before,rec)
        fold(w,before,rec)
        p,_=feet(raw.scratch,raw.sites)
        soles.append(p)

    def update_history():
        nonlocal history
        frame=frame_for(w,torch.from_numpy(w.data.qpos.copy())[None],
                        torch.from_numpy(w.data.qvel.copy())[None],previous)
        history=(frame[:,None].repeat(1,4,1) if history is None else
                 torch.cat((history[:,1:],frame[:,None]),dim=1))

    def add(target):
        nonlocal previous
        issued=np.asarray(target,dtype=np.float64).copy()
        actions.append(issued)
        previous=torch.from_numpy(issued)[None]

    with np.load(SOURCE) as pre:
        for target in pre["targets"]:
            update_history()
            observer.observe(w,STAND_COMMAND)
            w.step(target,watch)
            observer.set_previous(target)
            add(target)
        exact={k:bool(np.array_equal(raw.arrays()[k],pre[k])) for k in CHECK}
    before=score_safety(raw,w.spec)
    if not all(exact.values()) or not before["pass"]:
        raise RuntimeError("Actual walk→stop→stand prefix did not reproduce")
    separate_prep=None
    if prepare_tick0:
        from .phase_squat_cycle import BoundedSquat, RELEASE
        controller=BoundedSquat(RELEASE/"release.json")
        incoming=actions[-1].copy()
        prep_fault=None
        for k in range(round((1.2+1.6)/POLICY_DT)):
            elapsed=k*POLICY_DT
            if elapsed<1.2:
                next_target=controller.squat_targets(w,0,0.).astype(float)
                target=incoming+smooth(elapsed/1.2)*(next_target-incoming)
            else:
                target=actions[-1].copy()
            update_history()
            observer.observe(w,STAND_COMMAND)
            controller.advance(w,observer,target,watch)
            add(target)
            recent=RawTrace.__new__(RawTrace)
            recent.rows=raw.rows[-SUBSTEPS:]
            prep_fault=first_safety_fault(recent,w.spec)
            if prep_fault:
                break
        a=raw.arrays()
        recent={k:v[-round(1./PHYSICS_DT):] for k,v in a.items()}
        standing=hold(recent)
        anchor_now=recent["pre_qpos"][0,:3]
        maximum_height_error=float(np.abs(recent["pre_qpos"][:,2]-w.spec.stand[2]).max())
        drift=float(np.linalg.norm(recent["pre_qpos"][:,:2]-anchor_now[:2],axis=1).max())
        prep_pass=bool(not prep_fault and standing["passed"] and maximum_height_error<=.015 and drift<=.015
                       and standing["maximum_root_speed_m_s"]<=.015)
        separate_prep=dict(passed=prep_pass,first_fault=prep_fault,hold=standing,
                           height_error_mm=1000.*maximum_height_error,planar_drift_mm=1000.*drift)
    n0=len(raw.rows)
    anchor=w.data.qpos[:3].copy()
    contact=raw.rows[-1]["foot_force"].tolist()
    request=w.data.time
    native=None
    if separate_prep is None or separate_prep["passed"]:
        native=BasicSkillRunner(w,observer=observer,last_sent_targets=actions[-1] if use_handoff else None)
        native.submit(Command(1,0,TICKS+EXIT_TICKS+1,Skill.SQUAT))
        for _ in range(TICKS+EXIT_TICKS):
            update_history()
            edge=native.tick(watch)
            add(edge.targets)
            if edge.fault:
                break
    squash_data=raw.arrays()
    squat_fault=first_safety_fault(raw,w.spec)
    squat=None
    amended=np.empty((0,15))
    if len(raw.rows)>=n0+TICKS*SUBSTEPS:
        n=n0+TICKS*SUBSTEPS
        amended=np.array(fold.rows[n0:n])
        q=squash_data["pre_qpos"][n0:n]
        amended[:,0]-=amended[0,0]
        amended[:,1]=anchor[2]-q[:,2]
        amended[:,10]=np.linalg.norm(q[:,:2]-anchor[:2],axis=1)
        assessor=FoldEvidence(w)
        assessor.rows=amended
        _,squat=assessor.summarize(START_PHASE+np.arange(TICKS)*POLICY_DT,TICKS*SUBSTEPS)
    finished=bool(squat and squat["pass"] and squat_fault is None and
                  len(raw.rows)==n0+(TICKS+EXIT_TICKS)*SUBSTEPS
                  and native and native.events and native.events[-1]["state"]=="completed")

    next_step=None
    if finished:
        _,step=setup()
        onset=w.data.time
        i0=len(raw.rows)
        incoming=actions[-1].copy()
        later_fault=None
        for k in range(round(16.9/POLICY_DT)):
            update_history()
            elapsed=w.data.time-onset
            recommended,=step.run(["targets"],{"elapsed":np.array([[elapsed]],np.float64),
                                               "history":history.numpy()})
            alpha=smooth(k*POLICY_DT/.4)
            target=incoming+alpha*(recommended[0]-incoming) if alpha<1. else recommended[0]
            if target[5]!=0:
                raise RuntimeError("Frozen finite step violates A5 quiet contract")
            w.step(target,watch)
            add(target)
            recent=RawTrace.__new__(RawTrace)
            recent.rows=raw.rows[-SUBSTEPS:]
            later_fault=first_safety_fault(recent,w.spec)
            if later_fault:
                break
        a=raw.arrays()
        local={key:val[i0:] for key,val in a.items()}
        local["time"]=local["time"]-onset
        count=len(local["time"]) if not later_fault else round(
            (later_fault["solved_time_s"]-onset)/PHYSICS_DT)-1
        landings=[e for e in contacts(local,np.array(soles[i0:]),count)
                  if e["foot"]=="left" and 12.9<e["clear_start_s"]<13.65
                  and e["site_forward_unload_to_touchdown_mm"]>=20.]
        full=len(local["time"])==round(16.9/PHYSICS_DT) and later_fault is None
        last=hold({k:v[-round(2./PHYSICS_DT):] for k,v in local.items()}) if full else None
        next_step=dict(request_s=onset,key_landings=landings,first_fault=later_fault,landed_hold=last,
                       passed=bool(full and last and last["passed"] and landings))
    final=raw.arrays()
    fresh,_=replay(NativeWorld("light",hot),np.array(actions))
    rebuilt=fresh.arrays()
    check={k:bool(np.array_equal(final[k],rebuilt[k])) for k in CHECK}
    if not all(check.values()):
        raise RuntimeError("Independent original-neutral action replay changed")
    name="hot" if hot else "cold"
    trial=name+"_prepared" if prepare_tick0 else name
    path=output/f"{trial}.npz"
    write_npz(path,**final,targets=actions,sole_position=soles,translated_squat_evidence=amended)
    report=dict(case=name,expected_walk_steps=10,prefix_sha=digest(SOURCE),prefix_exact=exact,
                squat_request_s=request,reference_xyz_m=anchor.tolist(),entry_load_n=contact,
                initial_prefix_safety=before,runner_events=native.events if native else [],
                used_previous_target_anchor=use_handoff,separate_preparation=separate_prep,
                squat_first_fault=squat_fault,squat_gate=squat,squat_passed=finished,
                next_finite_step=next_step,continuous_replay_exact=check,all_safety=score_safety(raw,w.spec),
                trace=path.name,trace_sha=digest(path))
    write_json(output/f"{trial}.json",report)
    print(json.dumps(report),flush=True)
    return report


def main():
    with ProcessPoolExecutor(2) as pool:
        cases=list(pool.map(case,(False,True)))
    write_json(OUT/"decision.json",dict(cases=cases,pass_squat=sum(r["squat_passed"] for r in cases),
                                       original_scorer_criteria_unchanged=True))


def handoff_job(args):
    return case(*args)


def handoff():
    output=OUT/"handoff"
    with ProcessPoolExecutor(2) as pool:
        runs=list(pool.map(handoff_job,[(hot,True,False,output) for hot in (False,True)]))
        jobs=[(row["case"]=="hot",True,True,output) for row in runs
              if row["squat_first_fault"] and row["squat_first_fault"]["solved_time_s"]-row["squat_request_s"]<=1.2]
        fallback=list(pool.map(handoff_job,jobs))
    write_json(output/"decision.json",dict(runs=runs,fallback=fallback,
        squat_passes=sorted({r["case"] for r in runs+fallback if r["squat_passed"]})))


def prepared_handoff():
    output=OUT/"handoff"
    path=output/"decision.json"
    result=json.loads(path.read_text())
    if not result["fallback"]:
        with ProcessPoolExecutor(2) as pool:
            result["fallback"]=list(pool.map(handoff_job,[(hot,True,True,output) for hot in (False,True)]))
    result["squat_passes"]=sorted({r["case"] for r in result["runs"]+result["fallback"] if r["squat_passed"]})
    write_json(path,result)


def cold():
    output=OUT/"handoff"
    decision=json.loads((output/"decision.json").read_text())
    checks=[]
    for r in decision["runs"]+decision["fallback"]:
        path=output/r["trace"]
        with np.load(path) as saved:
            actual,_=replay(NativeWorld("light",r["case"]=="hot"),saved["targets"])
            raw=actual.arrays()
            exact={k:bool(np.array_equal(raw[k],saved[k])) for k in CHECK}
        if not all(exact.values()):
            raise RuntimeError("Cold action replay changed")
        checks.append(dict(case=r["case"],trace=path.name,trace_sha=digest(path),exact=exact))
    write_json(output/"cold_replay.json",checks)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff",action="store_true")
    parser.add_argument("--prepare-handoff",action="store_true")
    parser.add_argument("--cold",action="store_true")
    args=parser.parse_args()
    if args.cold:
        cold()
    elif args.prepare_handoff:
        prepared_handoff()
    elif args.handoff:
        handoff()
    else:
        main()
