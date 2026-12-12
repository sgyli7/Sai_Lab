"""Measured swing-foot placement selection on the unchanged heavy-212 gait law."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import inspect
import json

import mujoco as mj
import numpy as np

from . import gait_periodic_optimization as periodic
from . import gait_periodic_heavy_entry as entry
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


OUT=OUTPUT/"gait_periodic_heavy_closed_loop_round2"
ARCH=OUTPUT/"gait_propulsion_round2/placement.py"
BUDGET_PER_BRANCH=30
Z_LEVELS=(0.,.010)
WORK={}


def instrument():
    src=inspect.getsource(periodic.rollout)
    exact="        world.step(command,observe)"
    if src.count(exact)!=1:
        raise RuntimeError("Frozen rollout writer no longer matches the placement hook")
    src=src.replace("def rollout(","def placed(",1)
    src=src.replace(exact,("        command=placement_filter.apply(command,mode,age,raw,world,swing,phys)\n"+exact),1)
    namespace=dict(periodic.__dict__)
    exec(compile(src,str(periodic.__file__), "exec"),namespace)
    return namespace


class Placer:
    """Adjust the actual swing sole with otherwise unchanged native targets."""

    def __init__(self, seq, heading):
        self.seq=seq
        self.heading=np.r_[heading,0.]
        self.previous_side=1
        self.i=0
        self.adjustments=[]

    def apply(self, command, mode, age, raw, world, side, phys):
        if side!=self.previous_side:
            self.i+=1
            self.previous_side=side
        if mode!="swing":
            return command
        dx,pitch,z=self.seq[min(self.i,len(self.seq)-1)]
        if dx==0. and pitch==0. and z==0.:
            return command
        u=periodic.smooth((age-.025)/.13)
        # Extra clearance decreases on descent rather than leaving the foot held up.
        lift=u*(1.-periodic.smooth((age-.16)/.16))
        if not u and not lift:
            return command
        off=12 if side==0 else 6
        columns=world.spec.qvel_adr[off+1:off+6]
        jp,jr=np.empty((3,world.model.nv)),np.empty((3,world.model.nv))
        mj.mj_jacSite(world.model,phys.scratch,jp,jr,raw.sites[side])
        ax=np.array([-self.heading[1],self.heading[0],0.])
        J=np.vstack((jp,.085*jr))[:,columns]
        rhs=np.r_[self.heading*(dx*u)+[0.,0.,z*lift],.085*ax*pitch*u]
        corrections=J.T@np.linalg.solve(J@J.T+.014**2*np.eye(6),rhs)
        changed=command.copy()
        changed[off+1:off+6]+=np.clip(corrections,-.35,.35)
        changed=np.clip(changed,*world.spec.command_ranges.T)
        if not np.array_equal(changed,command):
            self.adjustments.append((float(world.data.time),side,dx,pitch,z))
        return changed


def get_entries(hot=False):
    prior=json.loads((entry.OUT/"decision.json").read_text())
    params=prior["parameters"]
    _,launch,nominal,_,_=entry.reference()
    result={}
    for name,key in (("best","best"),("nearest","nearest_light_state")):
        row=prior[key]
        with np.load(Path(row["source"])) as data:
            targets=data["targets"][:row["tick"]]
        w=NativeWorld("heavy",hot)
        prefix,_=replay(w,targets)
        safe=score_safety(prefix,w.spec)
        fault=first_safety_fault(prefix,w.spec)
        if not safe["pass"] or fault:
            result[name]=dict(failed_prefix=fault,safety=safe,route=targets)
            continue
        loads=prefix.rows[-1]["foot_force"]
        if not hot and loads.tolist()!=row["loads_n"]:
            raise RuntimeError("Heavy stored physical start differs")
        layout,_=periodic.measured_mirror(w,prefix)
        scratch=mj.MjData(w.model)
        scratch.qpos[:]=w.data.qpos
        mj.mj_kinematics(w.model,scratch)
        torso=w.model.body("torso").id
        h=scratch.xmat[torso].reshape(3,3)[:2,0].copy()
        h/=np.linalg.norm(h)
        result[name]=dict(prefix=targets,initial_load=loads,layout=layout,heading=h,
                          state=w.snapshot(), source_sha=digest(Path(row["source"])),
                          first_212=prior[key]["first_fault"],safety=safe)
    return result, launch, nominal, params


def init(known, launch, nominal, params):
    WORK.update(known=known, launch=launch, nominal=nominal, params=params,
                w=NativeWorld("heavy"), namespace=instrument())


def native(w,src,launch,nominal,params,seq,namespace):
    ctl=Placer(seq,src["heading"])
    namespace["placement_filter"]=ctl
    report,tr,soles,cmd=namespace["placed"](
        w,launch,nominal,src["layout"],src["prefix"][-1],src["initial_load"],params,len(seq))
    a=tr.arrays()
    times=a["time"]+PHYSICS_DT
    h=src["heading"]
    sc=mj.MjData(w.model)
    j=[]
    for event in report["events"]:
        i=int(np.argmin(np.abs(times-event["touch_s"])))
        side=event["swing"]
        # Forecast that actual configuration and use the measured gap, not a
        # fixed step length or inferred pelvis pose.
        sc.qpos[:]=a["pre_qpos"][i]
        mj.mj_kinematics(w.model,sc)
        f=sc.site_xmat[tr.sites[side]].reshape(3,3)[:,0]
        vel=np.gradient(a["com"][:,:2],PHYSICS_DT,axis=0)[i]
        gap=(soles[i,side,:2]-a["com"][i,:2])@h
        peak=float(a["foot_force"][i:i+7,side].max())
        j.append(dict(**event,grounded_fore_aft_gap_m=float(gap),com_speed_at_touch_m_s=float(vel@h),
                      actual_sole_pitch_rad=float(np.arctan2(-f[2],f[:2]@h)),
                      first_35ms_vertical_peak_n=peak))
    report.update(forecasts=j,first_command_delta_s=ctl.adjustments[0][0] if ctl.adjustments else None)
    return report,tr,soles,cmd


def trial(job):
    name,seq=job
    src=WORK["known"][name]
    w=WORK["w"]
    w.restore(src["state"])
    result,*_=native(w,src,WORK["launch"],WORK["nominal"],WORK["params"],seq,WORK["namespace"])
    return dict(sequence=seq,**result)


def branch(pool,name,z):
    cache={}
    commits=[]
    locked=()
    zero=(0.,0.,z)
    def fetch(values):
        opts=list(dict.fromkeys(x for x in values if x not in cache))
        opts=opts[:BUDGET_PER_BRANCH-len(cache)]
        for seq,result in zip(opts,pool.map(trial,[(name,s) for s in opts])):
            cache[seq]=result
    fetch([((0.,0.,0.),)])
    fixed=cache[((0.,0.,0.),)]
    for _ in range(5):
        fetch([locked+(zero,)])
        baseline=cache.get(locked+(zero,))
        if baseline is None:
            break
        events=baseline["forecasts"]
        prediction=events[len(locked)] if len(events)>len(locked) else None
        x=.025 if prediction is None else float(np.clip(.035-prediction["grounded_fore_aft_gap_m"],-.045,.045))
        raw_pitch=0. if prediction is None else -prediction["actual_sole_pitch_rad"]
        pitch=float(np.clip(raw_pitch,-.075,.075))
        if abs(pitch)<.025:
            pitch=.055
        opts=[zero,(x,0.,z),(x*.55,pitch,z),(-x*.5,-pitch,z),
              (float(np.clip(1.5*x,-.045,.045)),-pitch,z),
              (.0,pitch,z)]
        choices=[locked+(tuple(round(float(c),6) for c in p),) for p in opts]
        fetch(choices)
        feasible=[s for s in choices if s in cache and cache[s]["qualified"]]
        if not feasible:
            commits.append(dict(half=len(locked)+1,baseline=baseline,accepted=None))
            break
        def order(seq):
            r=cache[seq]
            landing=r["forecasts"][-1]
            return (r["average_com_speed_m_s"]-.20*abs(landing["grounded_fore_aft_gap_m"]-.035))
        best=sorted(feasible,key=order,reverse=True)[:2]
        fetch([p+(zero,) for p in best])
        chosen=max(best,key=lambda p:(bool(cache.get(p+(zero,),{}).get("qualified",False)),order(p)))
        commits.append(dict(half=len(chosen),baseline=baseline,accepted=cache[chosen],
                            following=cache.get(chosen+(zero,))))
        locked=chosen
        if len(cache)>=BUDGET_PER_BRANCH:
            break
    ranked=sorted(cache.values(),key=lambda r:(-r["completed_boundaries"],-len(r["events"]),
                    not r["safety"]["pass"],-r["duration_s"]))
    selected=next(row for row in ranked if row["sequence"][0][2]==z)
    return dict(entry_name=name,measured_clearance_offset_m=z,tested=len(cache),
                original_fixed=fixed,commits=commits,results=ranked,selected=selected)


def confirm(name, src,seq,launch,nominal,params,tag):
    w=NativeWorld("heavy")
    prefix,replay_sole=replay(w,src["prefix"])
    if not score_safety(prefix,w.spec)["pass"]:
        raise RuntimeError("Original heavy entry no longer safe")
    result, tail, _, cmd=native(w,src,launch,nominal,params,seq,instrument())
    route=np.vstack((src["prefix"],cmd))
    raw,poses=replay(NativeWorld("heavy"),route)
    a,b=raw.arrays(),tail.arrays()
    exact={k:bool(np.array_equal(a[k][-len(b[k]):],b[k]))
           for k in ("qpos","qvel","clearance","actuator_force","foot_force")}
    if not all(exact.values()):
        raise RuntimeError("Fresh heavy chosen trace changed")
    path=OUT/f"{tag}.npz"
    write_npz(path,**a,targets=route,sole_position=poses)
    return dict(entry=name,sequence=seq,exact_from_official=exact,trace=path.name,trace_sha=digest(path),**result)


def comparative(original,new,path):
    with np.load(OUT/original["trace"]) as a,np.load(OUT/new["trace"]) as b:
        n=min(len(a["targets"]),len(b["targets"]))
        delta=np.flatnonzero(np.any(a["targets"][:n]!=b["targets"][:n],axis=1))
        original_events=original["forecasts"]; new_events=new["forecasts"]
        changed=[i for i,(x,y) in enumerate(zip(original_events,new_events),1)
                 if x["touch_s"]!=y["touch_s"] or x["grounded_fore_aft_gap_m"]!=y["grounded_fore_aft_gap_m"]]
        result=dict(first_distinct_command_s=float(delta[0]*POLICY_DT) if len(delta) else None,
                    first_changed_landing_index=changed[0] if changed else None,
                    first_changed_original_touch=original_events[changed[0]-1] if changed else None,
                    first_changed_new_touch=new_events[changed[0]-1] if changed else None,
                    original_first_native_fault=original["first_fault"],refit_first_native_fault=new["first_fault"])
    write_json(path,result)
    return result


def main():
    known,launch,nominal,params=get_entries()
    if any("failed_prefix" in source for source in known.values()):
        raise RuntimeError("A supposed safe heavy prefix failed independently")
    with ProcessPoolExecutor(2,initializer=init,initargs=(known,launch,nominal,params)) as pool:
        branches=[branch(pool,name,z) for name in known for z in Z_LEVELS]
    originals={name:confirm(name,src,((0.,0.,0.),)*5,launch,nominal,params,f"{name}_no_offset")
               for name,src in known.items()}
    results=[]
    for patch in branches:
        origin=patch["entry_name"]
        tag=f'{origin}_z{int(patch["measured_clearance_offset_m"]*1000)}'
        best=patch["selected"]
        actual=confirm(origin,known[origin],best["sequence"],launch,nominal,params,tag)
        diff=comparative(originals[origin],actual,OUT/f"{tag}_difference.json")
        results.append(dict(**patch,verified=actual,difference=diff))
    strongest=max(results,key=lambda r:(r["verified"]["completed_boundaries"],
                    len(r["verified"]["events"]),r["verified"]["safety"]["pass"]))
    hot=None
    if strongest["verified"]["completed_boundaries"]>3:
        best=strongest["verified"]
        with np.load(OUT/best["trace"]) as a:
            w=NativeWorld("heavy",True)
            traced,poses=replay(w,a["targets"])
            q=traced.arrays()
            hot=dict(safety=score_safety(traced,w.spec),first_fault=first_safety_fault(traced,w.spec),
                     exact={k:bool(np.array_equal(q[k],a[k])) for k in ("qpos","qvel","foot_force","clearance")})
            file=OUT/"heavy_hot_replay.npz"
            write_npz(file,**q,targets=a["targets"],sole_position=poses)
            hot["trace"]=file.name
    result=dict(primary_frozen_candidate=212,placement_reference_sha=digest(ARCH),
                branches=results,original_zero=originals,total_two_half_previews=sum(b["tested"] for b in branches),
                strongest=strongest["verified"],hot=hot)
    write_json(OUT/"decision.json",result)
    print(json.dumps(dict(best=strongest["verified"],total_previews=result["total_two_half_previews"],hot=hot)),flush=True)


def verify_saved_comparisons():
    path=OUT/"decision.json"
    prior=json.loads(path.read_text())
    known,launch,nominal,params=get_entries()
    originals={name:confirm(name,src,((0.,0.,0.),)*5,launch,nominal,params,f"{name}_no_offset")
               for name,src in known.items()}
    for patch in prior["branches"]:
        origin=patch["entry_name"]
        height=patch["measured_clearance_offset_m"]
        tag=f"{origin}_z{int(height*1000)}"
        best=next(r for r in patch["results"] if r["sequence"][0][2]==height)
        if best["sequence"]!=patch["verified"]["sequence"]:
            patch["verified"]=confirm(origin,known[origin],best["sequence"],launch,nominal,params,tag)
            patch["selected"]=best
        patch["difference"]=comparative(originals[origin],patch["verified"],OUT/f"{tag}_difference.json")
    prior["original_zero"]=originals
    write_json(path,prior)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-comparisons",action="store_true")
    verify_saved_comparisons() if parser.parse_args().verify_comparisons else main()
