"""Freeze feasible four-half parameters and audit longer native continuity."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math

import numpy as np

from . import gait_periodic_optimization as periodic
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz


OUT = periodic.OUT / "long_repeat"
WORK = {}


def initialize():
    w, prefix, launch, nominal, layout, meta = periodic.setup()
    WORK.update(world=w, snapshot=w.snapshot(), prefix=prefix, launch=launch, nominal=nominal,
                layout=layout, initial_load=meta["preload_load_n"])


def next_tick(time):
    return math.ceil((time - 1.e-8)/POLICY_DT) * POLICY_DT


def held_heading(world, torso):
    axis = world.data.xmat[torso].reshape(3,3)[:2,0].copy()
    return axis / np.linalg.norm(axis)


def paired_metrics(summary, trace, positions, heading, com0, start, parameters):
    data = trace.arrays()
    solved = data["time"] + PHYSICS_DT
    elapsed = solved[-1]-start
    result = {}
    for n in (8,12):
        full = summary["completed_boundaries"] >= n and len(summary["events"]) >= n
        if full:
            event = summary["events"][n-1]
            end = next_tick(event["touch_s"]) + next_tick(parameters[0]+parameters[1])
            idx = int(np.argmin(np.abs(solved-end)))
            if abs(solved[idx]-end)>1.e-7:
                raise RuntimeError("Derived half-boundary does not align with native clock")
        else:
            idx=len(solved)-1
        diff=data["com"][idx]-com0
        span=solved[idx]-start
        projected=float(diff[:2]@heading)
        result[str(n)]=dict(complete_native=bool(full),elapsed_s=float(span),world_x_mm=float(1000.*diff[0]),
                            fixed_heading_com_mm=1000.*projected,
                            fixed_heading_speed_m_s=projected/span)
    exact_steps=[]
    for event in summary["events"]:
        i = int(np.argmin(abs(solved-event["lift_s"])))
        j = int(np.argmin(abs(solved-event["touch_s"])))
        side=event["swing"]
        diff=positions[j,side]-positions[i,side]
        exact_steps.append(dict(**event,world_x_advance_mm=1000.*diff[0],
                                fixed_heading_advance_mm=1000.*float(diff[:2]@heading)))
    cumulative = data["com"][-1]-com0
    return result,exact_steps, dict(fixed_heading_xy=heading.tolist(),
                                  forward_speed_m_s=float(cumulative[:2]@heading)/elapsed,
                                  world_x_mm=float(1000.*cumulative[0]))


def execute(world, launch, nominal, layout, warm, initial_load, params):
    torso=world.model.body("torso").id
    direction=held_heading(world,torso)
    origin=world.data.subtree_com[torso].copy()
    start=world.data.time
    summary, trace, soles, targets=periodic.rollout(world,launch,nominal,layout,warm,initial_load,params,12)
    marks, physical, overall=paired_metrics(summary,trace,soles,direction,origin,start,params)
    return dict(**summary, physical_steps=physical, milestones=marks, fixed_world_result=overall),trace,targets


def particle(row):
    w=WORK["world"]
    w.restore(WORK["snapshot"])
    report,*_=execute(w,WORK["launch"],WORK["nominal"],WORK["layout"],WORK["prefix"][-1],
                     WORK["initial_load"],row["parameters"])
    return dict(index=row["index"],parameters=row["parameters"],**report)


def order(row):
    return (not row["milestones"]["8"]["complete_native"], not row["milestones"]["12"]["complete_native"],
            -row["completed_boundaries"],-len(row["events"]),
            -row["milestones"]["8"]["fixed_heading_speed_m_s"])


def verify(row, mass, hot):
    w=NativeWorld(mass,hot)
    prefix_state, prefix, launch, nominal, _, original=periodic.setup()
    del prefix_state
    pre=RawTrace(w)
    fault=None
    count=0
    for u in prefix:
        w.step(u,pre)
        count+=1
        recent=RawTrace.__new__(RawTrace)
        recent.rows=pre.rows[-4:]
        fault=first_safety_fault(recent,w.spec)
        if fault:
            break
    label=f'{row["index"]}_{mass}_{"hot" if hot else "cold"}'
    output=OUT/f"{label}.npz"
    before=score_safety(pre,w.spec)
    report=dict(index=row["index"],case=label, parameters=row["parameters"],
                prefix_safety=before,prefix_duration_s=w.data.time,prefix_first_fault=fault)
    if fault or not before["pass"]:
        write_npz(output,**pre.arrays(),targets=prefix[:count])
        report.update(prefix_pass=False,continuation=None,trace=output.name,trace_sha=digest(output))
        return report
    mirror, _=periodic.measured_mirror(w,pre)
    case,tail,cmd=execute(w,launch,nominal,mirror,prefix[-1],pre.rows[-1]["foot_force"],row["parameters"])
    commands=np.vstack((prefix,cmd))
    exact,step=replay(NativeWorld(mass,hot),commands)
    actual=exact.arrays()
    aud=tail.arrays()
    n=len(prefix)*round(POLICY_DT/PHYSICS_DT)
    q=pre.arrays()
    equal={k:bool(np.array_equal(actual[k],np.concatenate((q[k],aud[k]),axis=0)))
           for k in ("qpos","qvel","foot_force","clearance","actuator_force")}
    if not all(equal.values()):
        raise RuntimeError("Complete native action stream differs on independent replay")
    write_npz(output,**actual,targets=commands,sole_position=step)
    report.update(prefix_pass=True,continuation=case,exact_replay=equal,trace=output.name,trace_sha=digest(output))
    print(f"candidate {label}: 8={case['milestones']['8']['complete_native']} "
          f"12={case['milestones']['12']['complete_native']}, fault={case['first_fault']}",flush=True)
    return report


def check_job(job):
    return verify(*job)


def cold():
    decision=json.loads((OUT/"decision.json").read_text())
    confirmed=[]
    for row in decision["corners"]:
        if not row["prefix_pass"] or not row["continuation"]["milestones"]["8"]["complete_native"]:
            continue
        # Cold process opens only native evidence and fixed 18-axis commands.
        _,mass,temp=row["case"].split("_")
        with np.load(OUT/row["trace"]) as data:
            saved_targets=data["targets"]
            world=NativeWorld(mass,temp=="hot")
            trial,poses=replay(world,saved_targets)
            actual=trial.arrays()
            exact={k:bool(np.array_equal(actual[k],data[k]))
                   for k in ("qpos","qvel","foot_force","clearance","actuator_force")}
        if not all(exact.values()):
            raise RuntimeError("Cold-process replay diverged")
        closed_s=row["prefix_duration_s"]+row["continuation"]["milestones"]["8"]["elapsed_s"]
        n=round(closed_s/PHYSICS_DT)
        through_eight=RawTrace.__new__(RawTrace)
        through_eight.rows=trial.rows[:n]
        safety=score_safety(through_eight,world.spec)
        if not safety["pass"]:
            raise RuntimeError("Cropped eight-half trace is not safe")
        safe_path=OUT/f'{row["case"]}_through8.npz'
        write_npz(safe_path,**through_eight.arrays(),targets=saved_targets[:round(closed_s/POLICY_DT)],
                  sole_position=poses[:n])
        confirmed.append(dict(case=row["case"],trace=row["trace"],exact=exact,
                              milestones=row["continuation"]["milestones"], safe_trace=safe_path.name,
                              safe_trace_sha=digest(safe_path), eight_half_safety=safety))
    write_json(OUT/"cold_replay.json",confirmed)
    print(json.dumps(confirmed),flush=True)


def main():
    old=periodic.OUT/"repeated_trials.json"
    rows=[r for r in json.loads(old.read_text()) if r["qualified"]]
    if len(rows)!=17:
        raise RuntimeError("Expected exactly the frozen seventeen four-step selections")
    with ProcessPoolExecutor(2,initializer=initialize) as pool:
        nominal=list(pool.map(particle,rows))
    print([(r["index"],len(r["events"]),r["completed_boundaries"],r["first_fault"],r["milestones"]["8"])
           for r in nominal],flush=True)
    write_json(OUT/"nominal_trials.json",nominal)
    best=sorted(nominal,key=order)[:2]
    jobs=[(r,mass,hot) for r in best for mass,hot in product(("light","heavy"),(False,True))]
    with ProcessPoolExecutor(2) as pool:
        cases=list(pool.map(check_job,jobs))
    result=dict(path_to_frozen=p_uri(old), source_sha=digest(old), candidates=len(rows),
                passed_nominal_8=sum(r["milestones"]["8"]["complete_native"] for r in nominal),
                passed_nominal_12=sum(r["milestones"]["12"]["complete_native"] for r in nominal),
                nominal=nominal, best_frozen=[r["index"] for r in best],corners=cases)
    write_json(OUT/"decision.json",result)


def p_uri(path):
    return str(path.relative_to(periodic.OUTPUT))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold",action="store_true")
    cold() if parser.parse_args().cold else main()
