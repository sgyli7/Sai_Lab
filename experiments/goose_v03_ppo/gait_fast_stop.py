"""Independent safe six-half replay, one stop, and one supported rise attempt."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import importlib.util
import json

import numpy as np

from . import gait_periodic_stop as stopping
from .evaluate import RawTrace, score_safety, score_stop
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .gait_retarget import smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT=OUTPUT/"gait_speed_gap_round2"
PAIRED=ROOT/"bilateral_placement/paired_tempo"
SOURCE=PAIRED/"repeat/loaded_ankle/following_pair/selected.npz"
STATIC=OUTPUT/"gait_periodic_stop_round2/full_height/static_footprint/recover.py"
OUT=ROOT/"fast_stop"
CHECK=("qpos","qvel","foot_force","actuator_force","clearance")
WORK={}


def prepare():
    source=json.loads((SOURCE.parent/"decision.json").read_text())["selected"]
    first=json.loads((PAIRED/"decision.json").read_text())["selected"]
    t0=first["entry"]
    h=np.array(first["heading"],dtype=float)
    h/=np.linalg.norm(h)
    if digest(SOURCE)!=source["trace_sha"]:
        raise RuntimeError("Fast six-half trace SHA changed")
    with np.load(SOURCE) as old:
        target=old["targets"]
        w=NativeWorld()
        trace,feet=replay(w,target)
        a=trace.arrays()
        identical={k:bool(np.array_equal(a[k],old[k])) for k in CHECK}
    safety=score_safety(trace,w.spec)
    if not all(identical.values()) or not safety["pass"]:
        raise RuntimeError("Complete frozen source is not exact and safe")
    projected=feet.copy()
    projected[:,:,0]=projected[:,:,:2]@h
    genuine=[r for r in contacts(a,projected,len(a["time"]))
             if r["clear_start_s"]>=t0-1.e-8 and r["site_forward_unload_to_touchdown_mm"]>=5.]
    middle=json.loads((SOURCE.parent.parent/"decision.json").read_text())["selected"]
    witnesses=[*first["events"],*middle["additional_steps"],*source["additional_steps"]]
    seq=[]
    for event in witnesses:
        side=event.get("side",event.get("swing"))
        foot=("left","right")[side]
        when=event.get("touch",event.get("touch_s"))
        observed=[r for r in genuine if r["foot"]==foot and
                  abs(r["pre_solve_touchdown_s"]+PHYSICS_DT-when)<1.e-7]
        if len(observed)!=1:
            raise RuntimeError(f"Did not independently reproduce {foot} touchdown {when}")
        seq.append(observed[0])
    if [r["foot"] for r in seq]!=["right","left"]*3:
        raise RuntimeError("Six physical alternating landings not independently confirmed")
    for r in seq:
        r["touch_s"]=r["pre_solve_touchdown_s"]+PHYSICS_DT
        i=round(r["pre_solve_touchdown_s"]/PHYSICS_DT)
        r["loaded_touchdown_n"]=a["foot_force"][i].tolist()
    t6=seq[-1]["touch_s"]
    origin=a["com"][round(t0/PHYSICS_DT),:2]
    at=lambda time: a["com"][min(len(a["com"])-1,round(time/PHYSICS_DT)),:2]
    dist=float((at(t6)-origin)@h)
    end=len(target)*POLICY_DT
    whole=float((at(end)-origin)@h)
    evidence=dict(cold_official_source_exact=identical, source_sha=digest(SOURCE),safety=safety,
                  policy_real_entry_s=t0,selected_heading=h.tolist(),events=seq,
                  other_measured_contacts=[r for r in genuine if r not in seq],
                  duration_to_sixth_s=t6-t0,fixed_heading_distance_to_sixth_m=dist,
                  fixed_heading_speed_to_sixth_m_s=dist/(t6-t0),safe_source_end_s=end,
                  fixed_heading_distance_to_safe_end_m=whole,
                  fixed_heading_speed_to_safe_end_m_s=whole/(end-t0))
    stops=[]
    velocities=np.gradient(a["com"][:,:2],PHYSICS_DT,axis=0)
    for i in range(round(t6/PHYSICS_DT)-1,len(a["time"])):
        load=a["foot_force"][i]
        if ((i+1)%SUBSTEPS or load.min()<=10.
                or (a["foot_force"][i-3:i+1]>5.).all(axis=1).sum()<3):
            continue
        speed=float(np.linalg.norm(velocities[i]))
        stops.append(dict(tick=(i+1)//SUBSTEPS,time_s=(i+1)*PHYSICS_DT,
                          expected_completed_steps=6,support_n=load.tolist(),
                          support_velocity_m_s=velocities[i].tolist(),velocity_m_s=speed,
                          score=speed+.04*abs(float(load[0]-load[1]))/load.sum()))
    stops=sorted(stops,key=lambda row:row["score"])[:12]
    selected={}
    for p in stops:
        selected[p["tick"]]=p
    w=NativeWorld()
    incoming=RawTrace(w)
    for i,u in enumerate(target[:max(selected)] if selected else [],1):
        w.step(u,incoming)
        if i in selected:
            p=selected[i]
            p["snapshot"]=w.snapshot()
            p["target"]=u.copy()
            p["mean_tau"]=np.array([r["drive"]["actual_joint_torque"] for r in incoming.rows[-4:]]).mean(axis=0)
    return target,stops,evidence


def init():
    WORK["world"]=NativeWorld()


def stop_trial(item):
    p,m=item
    w=WORK["world"]
    w.restore(p["snapshot"])
    return stopping.stop(w,p,m)[0]


def audited_route(prefix,added,suffix,out,metadata):
    whole=w=NativeWorld()
    trace,soles=replay(whole,np.vstack((prefix,added)))
    a,b=trace.arrays(),suffix.arrays()
    exact={k:bool(np.array_equal(a[k][-len(b[k]):],b[k])) for k in CHECK}
    if not all(exact.values()):
        raise RuntimeError("Complete cold native action sequence differs")
    write_npz(out,**a,targets=np.vstack((prefix,added)),sole_position=soles)
    return dict(**metadata,whole_safety=score_safety(trace,w.spec),exact=exact,
                trace=out.name,trace_sha=digest(out))


def rise():
    with np.load(OUT/"selected_stop.npz") as s:
        actions=s["targets"]
    w=NativeWorld()
    replay(w,actions)
    spec=importlib.util.spec_from_file_location("verified_static_footprint",STATIC)
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    start=w.data.time
    last=actions[-1]
    result=None
    try:
        plan=lib.StandingPlan(w,w.data.qpos.copy(),last)
        curve,geometric=plan.solve(.014,(-.022,.013))
    except (RuntimeError,ValueError,FloatingPointError) as exc:
        return dict(pass_rise=False,reason=str(exc),schema_sha=digest(STATIC))
    trace=RawTrace(w)
    issued=[]
    fault=None
    for k in range(round((3.1+2.2)/POLICY_DT)):
        t=k*POLICY_DT
        alpha=smooth(t/3.1)
        target=np.array([np.interp(alpha,np.linspace(0.,1.,len(curve)),axis) for axis in curve.T])
        target+=(last-curve[0])*(1.-smooth(t/.72))
        target=np.clip(target,*w.spec.command_ranges.T)
        target[5]=0.
        w.step(target,trace)
        issued.append(target.copy())
        recent=RawTrace.__new__(RawTrace)
        recent.rows=trace.rows[-SUBSTEPS:]
        fault=first_safety_fault(recent,w.spec)
        if fault:
            break
    a=trace.arrays()
    stable=None
    if not fault and len(issued)==round((3.1+2.2)/POLICY_DT):
        q=a["qpos"][-400:]
        up=1.-2.*np.square(q[:,4:6]).sum(axis=1)
        xy=q[:,:2]
        loads=a["foot_force"][-400:].min(axis=0)
        err=float(np.abs(q[:,2]-w.spec.stand[2]).max())
        drift=float(np.linalg.norm(xy-xy[0],axis=1).max())
        stable=dict(passed=bool(up.min()>=.99 and err<=.015 and loads.min()>1. and drift<=.015),
                    min_up=float(up.min()),height_error_mm=1000.*err,foot_load_n=loads.tolist(),
                    xy_drift_mm=1000.*drift)
    saf=score_safety(trace,w.spec)
    metadata=dict(pass_rise=bool(stable and stable["passed"] and saf["pass"]),full_height_hold=stable,
                  fault=fault,duration_s=w.data.time-start,single_ramp_s=3.1,source_sha=digest(STATIC),
                  plan_details=geometric[-1])
    return audited_route(actions,issued,trace,OUT/"rise.npz",metadata)


def main():
    target,points,source=prepare()
    write_json(OUT/"six_step_cold_receipt.json",source)
    if not points:
        write_json(OUT/"decision.json",dict(six_steps=source,trial_count=0,selected=None,rise=None))
        return
    decision=OUT/"decision.json"
    previous=json.loads(decision.read_text()) if decision.exists() else None
    results=previous["trials"] if previous and previous["six_steps"]["source_sha"]==source["source_sha"] else []
    tried={(r["point"]["tick"],r["mode"]) for r in results}
    todo=[(p,m) for p in points for m in ("last","locked") if (p["tick"],m) not in tried]
    if todo:
        with ProcessPoolExecutor(2,initializer=init) as pool:
            results+=list(pool.map(stop_trial,todo))
    best=min(results,key=stopping.rank)
    point=next(p for p in points if p["tick"]==best["point"]["tick"])
    w=NativeWorld()
    prefix=target[:point["tick"]]
    replay(w,prefix)
    actual,trace,positions,issued=stopping.stop(w,point,best["mode"])
    if actual!=best:
        raise RuntimeError("Fresh official prefix did not reproduce the selected stop")
    retained=audited_route(prefix,issued,trace,OUT/"selected_stop.npz",best)
    ready=retained["passed"] and retained["whole_safety"]["pass"]
    result=dict(six_steps=source,candidate_windows=len(points),trials=results,selected=retained,
                rise=rise() if ready else None)
    write_json(OUT/"decision.json",result)
    print(json.dumps(dict(six_steps=source,stop=retained,rise=result["rise"])),flush=True)


def cold():
    x=json.loads((OUT/"decision.json").read_text())
    artifacts=[r for r in (x["selected"],x["rise"]) if r and "trace" in r]
    reports=[]
    for r in artifacts:
        p=OUT/r["trace"]
        with np.load(p) as u:
            t,_=replay(NativeWorld(),u["targets"])
            a=t.arrays()
            identical={k:bool(np.array_equal(a[k],u[k])) for k in CHECK}
        if not all(identical.values()):
            raise RuntimeError("Separate-process action replay differs")
        reports.append(dict(trace=p.name,trace_sha=digest(p),exact=identical))
    write_json(OUT/"cold_replay.json",reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold",action="store_true")
    cold() if parser.parse_args().cold else main()
