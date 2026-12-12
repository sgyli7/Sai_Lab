"""Controlled native stops at actual periodic double-support boundaries."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import importlib.util
import json
import sys

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety, score_stop
from .gait_landing_recovery import first_safety_fault
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .terrain import load_terrain_model


BASE=OUTPUT/"gait_periodic_tempo_round2/native_guard/new_starts"
OUT=OUTPUT/"gait_periodic_stop_round2"
SOFT=OUTPUT/"gait_soft_inverse_round2/soft_id.py"
CASES={
    "flat":("light_cold_flat_pre-2_horizon3.npz","flat",False,8,11),
    "moderate":("light_hot_moderate_through7.npz","heldout-moderate-4",True,6,7),
}
WORK={}


def load(scene):
    file,grid,hot,a,b=CASES[scene]
    with np.load(BASE/file) as data:
        arrays={k:data[k] for k in ("time","com","qpos","qvel","foot_force","actuator_force","clearance",
                                    "targets","initial_qpos")}
    if scene=="flat":
        report=json.loads((BASE/"decision.json").read_text())
        rows=next(x for x in report.values() if isinstance(x,list) and x
                  and isinstance(x[0],dict) and "events" in x[0])
        summary=next(x for x in rows if x.get("mass")=="light" and not x.get("hot")
                     and x.get("variation")==-2 and x.get("horizon_ticks")==3 and x["surface"]=="flat")
    else:
        summary=json.loads((BASE/"seven_rough_independent.json").read_text())["case"]
    return arrays,summary,(grid,hot,a,b)


def world_for(case, initial):
    scene,hot,*_=case
    w=NativeWorld("light",hot,model=load_terrain_model("light",scene))
    w.reset(qpos=initial)
    return w


def candidates(arr,summary,nmin,nmax):
    events=summary["events"]
    start=events[nmin-1]["touch_s"]
    i0=round(start/PHYSICS_DT)-1
    stop=events[nmax]["touch_s"] if nmax<len(events) else arr["time"][-1]+PHYSICS_DT
    i1=round(stop/PHYSICS_DT)-1
    v=np.gradient(arr["com"][:,:2],PHYSICS_DT,axis=0)
    out=[]
    for i in range(i0,i1):
        if (i+1)%SUBSTEPS or i<3:
            continue
        current=arr["foot_force"][i]
        if current.min()<=10. or (arr["foot_force"][i-3:i+1]>5.).all(axis=1).sum()<3:
            continue
        elapsed=(i+1)*PHYSICS_DT
        prior_commits=sum(x["touch_s"]<=elapsed+1.e-8 for x in events)
        speed=float(np.linalg.norm(v[i]))
        relative=abs(float(current[0]-current[1]))/float(current.sum())
        out.append(dict(tick=(i+1)//SUBSTEPS,time_s=elapsed,expected_completed_steps=prior_commits,
                        support_n=current.tolist(),support_velocity_m_s=v[i].tolist(),velocity_m_s=speed,
                        score=speed+.04*relative))
    selected=[]
    for r in sorted(out,key=lambda item:item["score"]):
        if all(abs(r["time_s"]-x["time_s"])>=.115 for x in selected):
            selected.append(r)
            if len(selected)==12:
                break
    return selected,len(out)


def grab(scene):
    arr, summary, case=load(scene)
    points,count=candidates(arr,summary,*case[2:])
    if not points:
        raise RuntimeError("No verified bilateral stop windows")
    w=world_for(case,arr["initial_qpos"])
    trace=RawTrace(w)
    lookup={v["tick"]:v for v in points}
    for k,target in enumerate(arr["targets"][:max(lookup)],1):
        w.step(target,trace)
        if k in lookup:
            edge=trace.rows[-1]
            lookup[k]["snapshot"]=w.snapshot()
            lookup[k]["target"]=target.copy()
            lookup[k]["mean_tau"]=np.array(
                [row["drive"]["actual_joint_torque"] for row in trace.rows[-SUBSTEPS:]]).mean(axis=0)
    raw=trace.arrays()
    eq={k:bool(np.array_equal(raw[k],arr[k][:len(raw[k])]))
        for k in ("qpos","qvel","foot_force","clearance","actuator_force")}
    if not all(eq.values()) or not score_safety(trace,w.spec)["pass"]:
        raise RuntimeError("Frozen stop-action source prefix changed")
    return arr, case,points,dict(candidate_available=count,selected=len(points), exact_original_prefix=eq,
                                source_sha=digest(BASE/CASES[scene][0]))


def init(case, initial):
    WORK.update(world=world_for(case,initial))


def soft_controller(w):
    spec=importlib.util.spec_from_file_location("periodic_stop_soft_id",SOFT)
    module=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(SOFT.parent))
    spec.loader.exec_module(module)
    return module.SoftID(w)


def stop(world, point, mode):
    raw=RawTrace(world)
    scratch=mj.MjData(world.model)
    scratch.qpos[:]=world.data.qpos
    mj.mj_kinematics(world.model,scratch)
    mj.mj_comPos(world.model,scratch)
    foot,orientation=feet(scratch,raw.sites)
    xyz0=scratch.subtree_com[raw.torso].copy()
    torso=scratch.xmat[raw.torso].reshape(3,3).copy()
    start_q=world.data.qpos.copy()
    stop_s=world.data.time
    actions=[]
    positions=[]
    error=None
    spec=world.spec
    incoming=point["target"]
    locks=incoming.copy()
    # Static equivalent of the observed last interval's support torque. Damping
    # stays inside the native Drive and applies as the measured limb slows.
    locks[6:]=world.data.qpos[spec.qpos_adr[6:]]+point["mean_tau"][6:]/spec.kp[6:]
    locks=np.clip(locks,*spec.command_ranges.T)
    locks[5]=0.
    if mode=="softid":
        controller=soft_controller(world)
        controller.torso_reference=torso
        controller.sole_reference=orientation
        controller.com_gain=(55.,12.)
        force0=np.asarray(point["support_n"])
        controller.floor_ref=force0/force0.sum()*spec.mass*abs(world.model.opt.gravity[2])

    def observe(w,b,record):
        raw(w,b,record)
        p,_=feet(raw.scratch,raw.sites)
        positions.append(p)
    fault=None
    for k in range(round(4./POLICY_DT)):
        elapsed=k*POLICY_DT
        if mode=="last":
            target=incoming.copy()
        elif mode=="locked":
            target=incoming+smooth(elapsed/.20)*(locks-incoming)
        else:
            try:
                proposed,*_=controller.compute(incoming,np.zeros(18),xyz0,foot,"terrain_hold")
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                error=str(exc)
                break
            target=incoming+smooth(elapsed/.20)*(proposed-incoming)
            target[:6]=incoming[:6]
        target[5]=0.
        world.step(target,observe)
        actions.append(target.copy())
        recent=RawTrace.__new__(RawTrace)
        recent.rows=raw.rows[-SUBSTEPS:]
        fault=first_safety_fault(recent,spec)
        if fault:
            break
    scores=score_safety(raw,spec)
    a=raw.arrays()
    parked=score_stop(a,stop_s)
    stable=None
    if len(actions)==round(4./POLICY_DT):
        n=round(2./PHYSICS_DT)
        p=np.array(positions[-n:])
        q=a["qpos"][-n:]
        z=q[:,2]-spec.stand[2]
        up=1.-2.*np.sum(q[:,4:6]**2,axis=1)
        load=a["foot_force"][-n:].min(axis=0)
        stable=dict(two_seconds_bilateral=bool(load.min()>10.), minimum_load_n=load.tolist(),
                    upright_min=float(up.min()), full_neutral_height=bool(np.abs(z).max()<.015),
                    official_neutral_height_error_mm=(1000.*np.array([z.min(),z.max()])).tolist(),
                    actual_soles_drift_mm=(1000.*np.linalg.norm(p[:,:,:2]-foot[:,:2],axis=2).max(axis=0)).tolist(),
                    root_drop_immediately_at_stop_mm=1000.*float(spec.stand[2]-start_q[2]))
    report=dict(mode=mode,point={x:point[x] for x in ("tick","time_s","support_n","support_velocity_m_s",
        "velocity_m_s","expected_completed_steps")},score_stop=parked,native_safety=scores,first_fault=fault,
        solver_error=error,final_two_seconds=stable,elapsed_s=float(world.data.time-stop_s),
        passed=bool(parked["pass"] and scores["pass"] and fault is None and error is None))
    return report,raw,np.array(positions),np.array(actions)


def trial(item):
    point,mode=item
    world=WORK["world"]
    world.restore(point["snapshot"])
    return stop(world,point,mode)[0]


def rank(r):
    hold=r["final_two_seconds"]
    return (not r["passed"], not r["native_safety"]["pass"], not (hold and hold["two_seconds_bilateral"]),
            r["score_stop"].get("speed_at_1s_m_s",1.),
            r["score_stop"].get("max_distance_after_1s_m",1.),
            -r["elapsed_s"])


def replay_selected(scene, arr, configuration, best, point):
    w=world_for(configuration,arr["initial_qpos"])
    before=RawTrace(w)
    prefix=arr["targets"][:point["tick"]]
    for u in prefix:
        w.step(u,before)
    verified,res,raw_pos,issued=stop(w,point,best["mode"])
    if verified!=best:
        raise RuntimeError("Snapshot monitor and fresh stop differ")
    route=np.vstack((prefix,issued))
    w=world_for(configuration,arr["initial_qpos"])
    joined=RawTrace(w)
    copies=[]

    def observe(w,b,r):
        joined(w,b,r)
        p,_=feet(joined.scratch,joined.sites)
        copies.append(p)
    for u in route:
        w.step(u,observe)
    ck=joined.arrays(); p,q=before.arrays(),res.arrays()
    exact={k:bool(np.array_equal(ck[k],np.concatenate((p[k],q[k]),axis=0)))
           for k in ("qpos","qvel","foot_force","clearance","actuator_force")}
    if not all(exact.values()):
        raise RuntimeError("Native exact raw action replay changed")
    path=OUT/f"{scene}_selected.npz"
    write_npz(path,**ck,targets=route,sole_position=copies,initial_qpos=arr["initial_qpos"])
    return dict(**best,exact=exact,trace=path.name,trace_sha=digest(path))


def scene_run(scene):
    arr,config,points,meta=grab(scene)
    with ProcessPoolExecutor(2,initializer=init,initargs=(config,arr["initial_qpos"])) as pool:
        base=list(pool.map(trial,[(p,m) for p in points for m in ("last","locked")]))
        fallback=[]
        if not any(r["passed"] for r in base):
            ordered=[]
            for row in sorted(base,key=rank):
                tick=row["point"]["tick"]
                if tick not in ordered:
                    ordered.append(tick)
                    if len(ordered)==4:
                        break
            fallback=list(pool.map(trial,[(p,"softid") for p in points if p["tick"] in ordered]))
    best=min(base+fallback,key=rank)
    point=next(p for p in points if p["tick"]==best["point"]["tick"])
    result=dict(scene=scene,configuration=config,source=meta,baseline_trials=base,softid_trials=fallback,
                selected=replay_selected(scene,arr,config,best,point))
    write_json(OUT/f"{scene}.json",result)
    print(json.dumps(dict(scene=scene, selected=result["selected"],base_pass=sum(x["passed"] for x in base),
                          fallback_pass=sum(x["passed"] for x in fallback))),flush=True)
    return result


def cold():
    result=json.loads((OUT/"decision.json").read_text())
    checks=[]
    for row in result["cases"]:
        selected=row["selected"]
        if not selected["passed"]:
            continue
        with np.load(OUT/selected["trace"]) as a:
            w=world_for(row["configuration"],a["initial_qpos"])
            raw=RawTrace(w)
            for target in a["targets"]:
                w.step(target,raw)
            observed=raw.arrays()
            same={k:bool(np.array_equal(observed[k],a[k])) for k in
                  ("qpos","qvel","foot_force","clearance","actuator_force")}
        if not all(same.values()):
            raise RuntimeError("Cold native stop replay mismatch")
        checks.append(dict(scene=row["scene"],trace=selected["trace"],exact=same))
    write_json(OUT/"cold_replay.json",checks)


def main():
    rows=[scene_run(scene) for scene in CASES]
    write_json(OUT/"decision.json",dict(cases=rows,passed=sum(r["selected"]["passed"] for r in rows),
                                       unmodified_score_stop=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold",action="store_true")
    cold() if parser.parse_args().cold else main()
