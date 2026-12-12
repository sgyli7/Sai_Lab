"""One bounded first-right-shoe soft landing experiment on the 10 mm terrain."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import importlib.util
import json

import mujoco as mj
import numpy as np

from . import gait_periodic_optimization as periodic
from . import gait_periodic_stop as stop_eval
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .terrain import load_terrain_model


ROOT=OUTPUT/"gait_rough_impact_round2"
OUT=ROOT/"soft_landing"
AUDIT=ROOT/"audit/impact.json"
GUARD=OUTPUT/"gait_periodic_tempo_round2/native_guard/guard.py"
DIRECT=GUARD.parent/"new_starts/light_hot_moderate_through7.npz"
CORNER=("heldout-moderate-4",True,4,7)
WORK={}


def guard_class():
    spec=importlib.util.spec_from_file_location("preserved_rough_native_guard",GUARD)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Guard


def prepare():
    model=load_terrain_model("light",CORNER[0])
    w=NativeWorld("light",True,model=model)
    with np.load(DIRECT) as f:
        init=f["initial_qpos"]
        source={k:f[k] for k in ("targets","qpos","qvel","clearance","foot_force","actuator_force")}
    w.reset(qpos=init)
    _,prefix,launch,nominal,_,_=periodic.setup(-2)
    if not np.array_equal(prefix,source["targets"][:len(prefix)]):
        raise RuntimeError("Preloaded trajectory source changed")
    trace,positions=replay(w,prefix)
    a=trace.arrays()
    same={k:bool(np.array_equal(a[k],source[k][:len(a[k])])) for k in
          ("qpos","qvel","foot_force","clearance","actuator_force")}
    if not all(same.values()) or not score_safety(trace,w.spec)["pass"]:
        raise RuntimeError("Rough terrain handoff does not match the actual saved initial state")
    layout,_=periodic.measured_mirror(w,trace)
    p=json.loads((periodic.OUT/"repeated_trials.json").read_text())
    params=next(r["parameters"] for r in p if r["index"]==212)
    return dict(w=w,init=init,prefix=prefix,launch=launch,nominal=nominal,layout=layout,
                params=params,load=trace.rows[-1]["foot_force"],prefix_exact=same,source=source)


class SoftLanding:
    def __init__(self, k):
        self.onset,self.level_gain,self.z,self.damping=k
        self.done=False
        self.changed=[]
        self.joint=None

    def __call__(self,w,target,swing,age,phys):
        if swing!=1:
            self.done=True
        if self.done or swing!=1 or age<=self.onset:
            return target
        ramp=smooth((age-self.onset)/.040)
        _,rotation,basis=phys.frame(1)
        x=rotation[1,:,0]
        pitch=float(np.arctan2(-x[2],np.linalg.norm(x[:2])))
        heel=phys.scratch.site_xpos[phys.trace.sites[1]]-.075*x
        m=w.model
        jp,jr,heel_j=np.empty((3,m.nv)),np.empty((3,m.nv)),np.empty((3,m.nv))
        mj.mj_jac(m,phys.scratch,heel_j,None,heel,int(phys.trace.feet[1]))
        v=float(heel_j[2]@w.data.qvel)
        # A measured downward heel velocity adds a small correction in the
        # same vertical allowance, clipped to the configured 8 mm bound.
        height=np.clip(self.z+self.damping*max(0.,-v),0.,.008)*ramp
        tilt=np.clip(-self.level_gain*pitch,-.13,.13)*ramp
        mj.mj_jacSite(m,phys.scratch,jp,jr,phys.trace.sites[1])
        which=np.arange(7,12)
        columns=w.spec.qvel_adr[which]
        j=np.vstack((jp,.085*jr))[:,columns]
        desired=np.r_[0.,0.,height,.085*tilt*basis[1]]
        step=j.T@np.linalg.solve(j@j.T+.018**2*np.eye(6),desired)
        u=target.copy()
        u[which]+=np.clip(step,-.24,.24)
        u=np.clip(u,*w.spec.command_ranges.T)
        if not np.array_equal(u,target):
            self.changed.append([w.data.time,age,pitch,v,height,tilt])
        return u


def initialize():
    s=prepare()
    WORK.update(**s,snapshot=s["w"].snapshot())


def execute(s, settings=None):
    w=s["w"]
    ctl=SoftLanding(settings) if settings is not None else None
    guard=guard_class()(w,3)
    expected=[]
    def protected(w, target):
        out=guard.filter(w,target)
        expected.append(guard.pending_first.copy())
        return out
    report,trace,sites,targets=periodic.rollout(w,s["launch"],s["nominal"],s["layout"],s["prefix"][-1],s["load"],
        s["params"],7,target_filter=protected,swing_adjustment=ctl)
    a=trace.arrays()
    if not np.array_equal(np.array(expected),a["qpos"][::SUBSTEPS]):
        raise RuntimeError("Fixed native guard no longer exactly predicts its first solve")
    events=report["events"]
    impacts=None
    if events and events[0]["swing"]==1:
        j=int(np.argmin(np.abs(a["time"]+PHYSICS_DT-events[0]["touch_s"])))
        rows=a["foot_force"][j:j+7]
        if len(rows)==7:
            impacts=dict(touchdown_s=events[0]["touch_s"],physical_time_pre_s=float(a["time"][j]),
                         right_vertical_first_n=float(rows[0,1]),
                         right_vertical_peak_35ms_n=float(rows[:,1].max()),
                         right_vertical_impulse_35ms_ns=float(rows[:,1].sum()*PHYSICS_DT),
                         both_vertical_peak_35ms_n=float(rows.sum(1).max()),
                         both_vertical_impulse_35ms_ns=float(rows.sum()*PHYSICS_DT))
    metrics=dict(settings=settings,events=events,score_safety=report["safety"],
                 completed_boundaries=report["completed_boundaries"],
                 first_fault=report["first_fault"],duration_s=report["duration_s"],
                 impact=impacts,guard_updates=len(guard.changes),
                 adjustment_start_s=ctl.changed[0][0] if ctl and ctl.changed else None,
                 adjustment_peak_mm=max((1000.*row[4] for row in ctl.changed),default=0.) if ctl else 0.,
                 go_forward=report["forward_com_mm"])
    return metrics,trace,sites,targets


def run(knobs):
    s=WORK
    s["w"].restore(s["snapshot"])
    return execute(s,knobs)[0]


def order(r):
    impact=r["impact"]
    return (r["completed_boundaries"]<4, impact is None,
            impact["right_vertical_impulse_35ms_ns"] if impact else float("inf"),
            impact["right_vertical_peak_35ms_n"] if impact else float("inf"),
            -r["completed_boundaries"])


def test_stop(knobs):
    s=prepare()
    _,sections,_,actions=execute(s,knobs)
    route=np.vstack((s["prefix"],actions))
    result=sections.arrays()
    # Search physical windows in a completed sequence, prior to any later fault.
    fault=first_safety_fault(sections,s["w"].spec)
    safe_n=len(result["time"]) if fault is None else int(np.flatnonzero(
        result["time"]+PHYSICS_DT>=fault["solved_time_s"]-1.e-9)[0])
    s=prepare()
    metrics,_,_,_=execute(s,knobs)
    if metrics["completed_boundaries"]<4:
        return None
    scene="heldout-moderate-4"
    w=NativeWorld("light",True,model=load_terrain_model("light",scene))
    w.reset(qpos=s["init"])
    prefix,_=replay(w,route[:len(s["prefix"])+safe_n//SUBSTEPS])
    a=prefix.arrays()
    props,_=stop_eval.candidates(a,{"events":metrics["events"]},4,min(7,len(metrics["events"])))
    if not props:
        return dict(error="no physically loaded stop boundary")
    point=props[0]
    w=NativeWorld("light",True,model=load_terrain_model("light",scene))
    w.reset(qpos=s["init"])
    before,poses=replay(w,route[:point["tick"]])
    point["target"]=route[point["tick"]-1]
    point["mean_tau"]=np.array([r["drive"]["actual_joint_torque"] for r in before.rows[-4:]]).mean(axis=0)
    parking,tail,_,added=stop_eval.stop(w,point,"locked")
    if not parking["passed"] or not parking["final_two_seconds"]["two_seconds_bilateral"]:
        return parking
    exact_route=np.vstack((route[:point["tick"]],added))
    w=NativeWorld("light",True,model=load_terrain_model("light",scene))
    w.reset(qpos=s["init"])
    trace,poses=replay(w,exact_route)
    full=trace.arrays()
    a,b=before.arrays(),tail.arrays()
    fidelity={k:bool(np.array_equal(full[k],np.concatenate((a[k],b[k]),axis=0)))
              for k in ("qpos","qvel","actuator_force","clearance","foot_force")}
    if not all(fidelity.values()):
        raise RuntimeError("Cold full action replay differs")
    name=OUT/"selected.npz"
    write_npz(name,**full,targets=exact_route,sole_position=poses,initial_qpos=s["init"])
    return dict(**parking, exact_inputs=fidelity,trace=name.name,trace_sha=digest(name))


def main():
    s=prepare()
    original,_,_,targets=execute(s)
    with np.load(DIRECT) as source:
        matched=bool(np.array_equal(targets,source["targets"][len(s["prefix"]):len(s["prefix"])+len(targets)]))
    if not matched:
        raise RuntimeError("Original frozen rough commands no longer bitwise")
    variants=list(product((.18,.22),(0.,.42,.75),(0.,.004,.008),(0.,.007)))
    with ProcessPoolExecutor(2,initializer=initialize) as pool:
        all_trials=list(pool.map(run,variants))
    ranked=sorted(all_trials,key=order)
    parked=[]
    first=original["impact"]
    chosen=None
    for case in [r for r in ranked if r["completed_boundaries"]>=4 and r["impact"] and
                 r["impact"]["right_vertical_impulse_35ms_ns"]<first["right_vertical_impulse_35ms_ns"] and
                 r["impact"]["right_vertical_peak_35ms_n"]<first["right_vertical_peak_35ms_n"]][:3]:
        st=test_stop(case["settings"])
        parked.append(dict(landing=case,stop=st))
        if st and st.get("trace"):
            chosen=parked[-1]
            break
    result=dict(original=original,original_commands_bitwise=matched,trial_count=len(all_trials),
                original_audit_sha=digest(AUDIT),rough_source_sha=digest(DIRECT),guard_sha=digest(GUARD),
                comparable_safe_four=sum(r["completed_boundaries"]>=4 for r in all_trials),
                passed=chosen is not None,best_attempt=ranked[0],selected=chosen,stop_trials=parked)
    write_json(OUT/"trials.json",all_trials)
    write_json(OUT/"decision.json",result)
    print(json.dumps(result),flush=True)


def cold():
    row=json.loads((OUT/"decision.json").read_text())
    chosen=row["selected"]
    if not chosen:
        return
    path=OUT/chosen["stop"]["trace"]
    with np.load(path) as stored:
        w=NativeWorld("light",True,model=load_terrain_model("light",CORNER[0]))
        w.reset(qpos=stored["initial_qpos"])
        trace=RawTrace(w)
        touch=chosen["landing"]["impact"]["touchdown_s"]
        measured=[]
        rotation={}
        previous=w.data.qvel.copy()

        def observe(engine,before,record):
            nonlocal previous
            trace(engine,before,record)
            if abs(record["time"]+PHYSICS_DT-touch)<1.e-8:
                body=trace.feet[1]
                rot=trace.scratch.xmat[body].reshape(3,3)
                rotation["tilt_deg"]=float(np.rad2deg(np.arccos(np.clip(rot[2,2],-1.,1.))))
                rotation["sagittal_pitch_deg"]=float(np.rad2deg(np.arctan2(
                    -rot[2,0],np.linalg.norm(rot[:2,0]))))
                for i,contact in enumerate(engine.data.contact):
                    geom=tuple(map(int,contact.geom))
                    if not any(g in trace.surfaces for g in geom):
                        continue
                    sign=1. if geom[0] in trace.surfaces else -1.
                    active=geom[1] if sign>0. else geom[0]
                    if engine.model.geom_bodyid[active]!=body:
                        continue
                    force=np.zeros(6)
                    jac=np.empty((3,engine.model.nv))
                    mj.mj_contactForce(engine.model,engine.data,i,force)
                    mj.mj_jac(engine.model,trace.scratch,jac,None,contact.pos,body)
                    basis=contact.frame.reshape(3,3)
                    measured.append(dict(geom=engine.model.geom(active).name,
                        world_vertical_force_n=float(sign*(force[:3]@basis)[2]),
                        normal_velocity_m_s=float((jac@previous)@(sign*basis[0])),
                        eccentricity_m=float((contact.pos-trace.scratch.site_xpos[trace.sites[1]])@rot[:,0])))
            previous=engine.data.qvel.copy()
        for target in stored["targets"]:
            w.step(target,observe)
        a=trace.arrays()
        proof={k:bool(np.array_equal(a[k],stored[k])) for k in
               ("qpos","qvel","foot_force","actuator_force","clearance")}
    if not all(proof.values()):
        raise RuntimeError("Cold-process rough stop changed")
    write_json(OUT/"cold_replay.json",dict(trace=path.name,exact=proof,safety=score_safety(trace,w.spec),
              measured_first_impact_contacts=measured,first_impact_shoe_rotation=rotation))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold",action="store_true")
    cold() if parser.parse_args().cold else main()
