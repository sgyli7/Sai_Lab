"""Test frozen Candidate 212 from actual native heavy preparation windows."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import gait_periodic_optimization as periodic
from . import gait_periodic_long_repeat as long
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT = OUTPUT / "gait_native_release_round2/heavy_preload"
OUT = OUTPUT / "gait_periodic_heavy_entry_round2"
PATHS = [ROOT / "release/hold_replay.npz",
         *sorted(ROOT.glob("second_support*/*.npz")), *sorted((ROOT/"alternate").glob("selected_release.npz"))]
CAP = 72
PER_SOURCE = 12
MIN_DIFFERENT_S = .12
WORK = {}


def match_errors(reference, state):
    return periodic.mismatch(reference,state)


def rank_distance(errors, state):
    # All observations refer to the measured planted left shoe. Time is
    # neither an input nor an objective in the matching.
    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))
    return (rms(errors["com_relative"][:2])/.045 + rms(errors["com_velocity"][:2])/.15
            + .4*abs(errors["torso_roll"])/.18 + .4*abs(errors["roll_rate"])/.9
            + .7*rms(errors["joints"])/.42 + .65*rms(errors["joint_rate"])/1.8
            + .7*rms(errors["foot_relative"])/.085 + .4*rms(errors["foot_orientation"])/.25
            + .3*rms(errors["leg_length"])/.05 + .35*rms(errors["contact_load"])/.35
            + .15*max(0.,state["contact_load"][1]-.40))


def reference():
    world,prefix,launch,nominal,layout,meta=periodic.setup()
    trace=RawTrace(world)
    state=periodic.PhysicalPhase(world,layout,trace).snapshot(1,meta["preload_load_n"])
    all_rows=json.loads((periodic.OUT/"repeated_trials.json").read_text())
    params=next(r["parameters"] for r in all_rows if r["index"]==212 and r["qualified"])
    return state, launch, nominal, params, meta


def capture(path, ref):
    w=NativeWorld("heavy")
    trace=RawTrace(w)
    mirror,_=periodic.measured_mirror(w,trace)
    phys=periodic.PhysicalPhase(w,mirror,trace)
    with np.load(path) as raw:
        commands=raw["targets"]
    pool=[]
    fault=None
    for i,target in enumerate(commands):
        w.step(target,trace)
        recent=RawTrace.__new__(RawTrace)
        recent.rows=trace.rows[-SUBSTEPS:]
        fault=first_safety_fault(recent,w.spec)
        if fault:
            break
        load=trace.rows[-1]["foot_force"]
        if load[0]<=50.:
            continue
        comparison=phys.snapshot(1,load)
        delta=match_errors(ref,comparison)
        value=rank_distance(delta,comparison)
        pool.append(dict(source=str(path), tick=i+1, match_score=value, loads_n=load.tolist(),
                         state=comparison, delta=delta, snapshot=w.snapshot(), incoming=target.copy(),
                         clearance_mm=(1000.*trace.rows[-1]["clearance"]).tolist()))
    chosen=[]
    for point in sorted(pool,key=lambda p:p["match_score"]):
        if all(abs(p["tick"]-point["tick"])*POLICY_DT>=MIN_DIFFERENT_S for p in chosen):
            chosen.append(point)
            if len(chosen)==PER_SOURCE:
                break
    report=dict(path=str(path.relative_to(ROOT)),source_sha=digest(path),saved_control_windows=len(chosen),
                native_first_fault=fault,eligible_solved_control_ticks=len(pool),
                min_compared_score=min((p["match_score"] for p in pool),default=None))
    return chosen,report


def choose(sources):
    # Round-robin provides actual coverage across sources, while exact native
    # duplicate physical/action states use only one trial.
    selected, seen = [], set()
    for i in range(PER_SOURCE):
        band=sorted((s[i] for s in sources if i<len(s)),key=lambda p:p["match_score"])
        for r in band:
            key=(r["snapshot"]["integration"].tobytes(),r["incoming"].tobytes())
            if key in seen:
                continue
            seen.add(key)
            selected.append(r)
            if len(selected)>=CAP:
                return selected
    return selected


def initialize(launch, nominal, params):
    w=NativeWorld("heavy")
    mirror,_=periodic.measured_mirror(w,RawTrace(w))
    WORK.update(world=w,launch=launch,nominal=nominal,params=params,mirror=mirror)


def same_instant_metrics(world, launch, nominal, mirror, incoming, loads, params):
    # MuJoCo's solved-state integration updates q before its derived transforms
    # are recomputed. Use the same measured q for both snapshot and fresh paths.
    scratch=mj.MjData(world.model)
    scratch.qpos[:]=world.data.qpos
    mj.mj_kinematics(world.model,scratch)
    mj.mj_comPos(world.model,scratch)
    torso=world.model.body("torso").id
    direction=scratch.xmat[torso].reshape(3,3)[:2,0].copy()
    direction/=np.linalg.norm(direction)
    origin=scratch.subtree_com[torso].copy()
    start=world.data.time
    summary,trace,soles,targets=periodic.rollout(world,launch,nominal,mirror,incoming,loads,params,12)
    marks, physical, fixed=long.paired_metrics(summary,trace,soles,direction,origin,start,params)
    return dict(**summary,physical_steps=physical,milestones=marks,fixed_world_result=fixed),trace,targets


def case(item):
    i,p=item
    w=WORK["world"]
    w.restore(p["snapshot"])
    summary,*_=same_instant_metrics(w,WORK["launch"],WORK["nominal"],WORK["mirror"],p["incoming"],
                                     p["loads_n"],WORK["params"])
    meta={k:v for k,v in p.items() if k not in ("snapshot","incoming")}
    return dict(index=i,**meta,completed_boundaries=summary["completed_boundaries"],
                events=summary["physical_steps"],first_fault=summary["first_fault"],
                terminal_reason=summary["terminal_reason"],safety=summary["safety"],
                elapsed_s=summary["duration_s"],fixed_world=summary["fixed_world_result"])


def ranking(row):
    return (-row["completed_boundaries"],-len(row["events"]),not row["safety"]["pass"],
            row["match_score"],-row["elapsed_s"])


def verify(row, hot, launch, nominal, params):
    w=NativeWorld("heavy", hot)
    with np.load(Path(row["source"])) as raw:
        prefix=raw["targets"][:row["tick"]]
    pre,_=replay(w,prefix)
    safety=score_safety(pre,w.spec)
    fault=first_safety_fault(pre,w.spec)
    label=f'candidate_{row["index"]:02}_{"hot" if hot else "cold"}'
    output=OUT/f"{label}.npz"
    if not safety["pass"]:
        write_npz(output,**pre.arrays(),targets=prefix)
        return dict(index=row["index"],prefix_pass=False,prefix_first_fault=fault,prefix_safety=safety,trace=output.name)
    if not hot and pre.rows[-1]["foot_force"].tolist()!=row["loads_n"]:
        raise RuntimeError("Cold world entry differs from physical preprocessing")
    mirror,_=periodic.measured_mirror(w,pre)
    summary,trace,cmd=same_instant_metrics(w,launch,nominal,mirror,prefix[-1],pre.rows[-1]["foot_force"],params)
    if not hot and (summary["completed_boundaries"]!=row["completed_boundaries"]
                    or summary["physical_steps"]!=row["events"] or summary["first_fault"]!=row["first_fault"]):
        raise RuntimeError("Frozen candidate search differs from fresh native replay")
    route=np.vstack((prefix,cmd))
    fresh, sole=replay(NativeWorld("heavy",hot),route)
    a,b,c=fresh.arrays(),pre.arrays(),trace.arrays()
    exact={k:bool(np.array_equal(a[k],np.concatenate((b[k],c[k]),axis=0)))
           for k in ("qpos","qvel","foot_force","clearance","actuator_force")}
    if not all(exact.values()):
        raise RuntimeError("Independent actual 18-axis replay diverged")
    write_npz(output,**a,targets=route,sole_position=sole)
    return dict(index=row["index"],prefix_pass=True,prefix_safety=safety,trace=output.name,
                trace_sha=digest(output),exact_replay=exact,continuation=summary)


def main():
    ref, launch, nominal, params, ref_meta=reference()
    groups=[]
    provenance=[]
    for path in PATHS:
        candidates, record=capture(path,ref)
        groups.append(candidates)
        provenance.append(record)
    selected=choose(groups)
    if not selected:
        raise RuntimeError("No safe heavy left-loaded native windows found")
    with ProcessPoolExecutor(2,initializer=initialize,initargs=(launch,nominal,params)) as pool:
        trials=list(pool.map(case,enumerate(selected),chunksize=2))
    write_json(OUT/"trials.json",trials)
    best=min(trials,key=ranking)
    nearest=min(trials,key=lambda r:r["match_score"])
    cool=verify(best,False,launch,nominal,params)
    warm=verify(best,True,launch,nominal,params) if best["completed_boundaries"]>=4 else None
    if nearest["index"]!=best["index"]:
        nearest_audit=verify(nearest,False,launch,nominal,params)
    else:
        nearest_audit=None
    result=dict(candidate=212,law_immutable=True, parameters=params, light_preload=ref_meta,
                light_state=ref, input_sources=provenance, actual_search_candidates=len(trials),
                native_landings_histogram=dict(Counter(len(r["events"]) for r in trials)),
                finished_boundary_histogram=dict(Counter(r["completed_boundaries"] for r in trials)),
                verified_four=sum(r["completed_boundaries"]>=4 for r in trials),
                first_faults=dict(Counter((r["first_fault"]["axis"] or "contact")
                                            if r["first_fault"] else "none" for r in trials)),
                best=best, nearest_light_state=nearest,
                full_cold=cool,full_hot=warm,nearest_cold=nearest_audit)
    write_json(OUT/"decision.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
