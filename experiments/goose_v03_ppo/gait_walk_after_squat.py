"""Reissue the recorded walk and stop from the reached squat standing boundary."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .evaluate import RawTrace, score_safety, score_stop
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT=OUTPUT/"gait_walk_to_squat_round2"
OUT=ROOT/"repeated_walk"
WALK=OUTPUT/"gait_periodic_stop_round2/flat_selected.npz"
CHECK=("pre_qpos","qpos","qvel","foot_force","actuator_force","clearance")
ORIGINAL_WALK_ONSET=15.74
ORIGINAL_STOP_ONSET=23.94
BLEND=.4


def run_case(temp):
    previous=json.loads((ROOT/"handoff/decision.json").read_text())
    source=next(r for r in previous["fallback"] if r["case"]==temp)
    path=ROOT/"handoff"/source["trace"]
    if not source["squat_passed"] or digest(path)!=source["trace_sha"]:
        raise RuntimeError("Frozen post-squat boundary is not verified")
    after_s=source["next_finite_step"]["request_s"]
    i0=round(after_s/POLICY_DT)
    with np.load(path) as saved:
        prefix=saved["targets"][:i0]
        original={k:saved[k][:i0*SUBSTEPS] for k in CHECK}
    with np.load(WALK) as saved:
        original_route=saved["targets"]
        original_first_q=saved["pre_qpos"][0]
        original_first_foot=saved["sole_position"][0]
    w=NativeWorld("light",temp=="hot")
    raw=RawTrace(w)
    positions=[]
    def observe(engine,before,record):
        raw(engine,before,record)
        p,_=feet(raw.scratch,raw.sites)
        positions.append(p)
    for target in prefix:
        w.step(target,observe)
    start=len(raw.rows)
    a=raw.arrays()
    prefix_equal={k:bool(np.array_equal(original[k],a[k])) for k in CHECK}
    prefix_safety=score_safety(raw,w.spec)
    if not all(prefix_equal.values()) or not prefix_safety["pass"]:
        raise RuntimeError("No-reset walk/squat prefix changed")
    initial=w.data.qpos.copy()
    q0=w.data.qpos[w.spec.qpos_adr].copy()
    dq0=w.data.qvel[w.spec.qvel_adr].copy()
    foot0=positions[-1].copy()
    incoming=prefix[-1]
    begun=w.data.time
    fault=None
    command=[]
    for k,nominal in enumerate(original_route):
        alpha=smooth(k*POLICY_DT/BLEND)
        target=incoming+alpha*(nominal-incoming) if alpha<1. else nominal
        if target[5]!=0.:
            raise RuntimeError("Original walk targets violate quiet A5")
        w.step(target,observe)
        command.append(target.copy())
        block=RawTrace.__new__(RawTrace)
        block.rows=raw.rows[-SUBSTEPS:]
        fault=first_safety_fault(block,w.spec)
        if fault:
            break
    a=raw.arrays()
    safety=score_safety(raw,w.spec)
    local={k:v[start:] for k,v in a.items()}
    local["time"]=local["time"]-begun
    count=len(local["time"]) if not fault else round((fault["solved_time_s"]-begun)/PHYSICS_DT)-1
    events=[event for event in contacts(local,np.array(positions[start:]),count)
            if event["clear_start_s"]>=ORIGINAL_WALK_ONSET and event["site_forward_unload_to_touchdown_mm"]>.005*1000]
    sequence=[r["foot"] for r in events]
    alternating=sum(i==0 or side!=sequence[i-1] for i,side in enumerate(sequence))
    stop=score_stop(a,begun+ORIGINAL_STOP_ONSET)
    passed=bool(safety["pass"] and fault is None and alternating>=4 and stop["pass"])
    saved_actions=np.vstack((prefix,command))
    cold,_=replay(NativeWorld("light",temp=="hot"),saved_actions)
    rebuilt=cold.arrays()
    exact={k:bool(np.array_equal(rebuilt[k],a[k])) for k in CHECK}
    if not all(exact.values()):
        raise RuntimeError("No-reset full action replay differed")
    trace=OUT/f"{temp}.npz"
    write_npz(trace,**a,targets=saved_actions,sole_position=positions)
    original_relative=original_first_foot-original_first_q[:3]
    restart_relative=foot0-initial[:3]
    details=None
    if fault and fault["axis"]:
        axis=w.spec.names.index(fault["axis"])
        p=round(fault["solved_time_s"]/PHYSICS_DT)-1
        details=dict(command_rad=float(a["drive_target"][p,axis]),
                     actual_rad=float(a["qpos"][p,w.spec.qpos_adr[axis]]),
                     rate_rad_s=float(a["qvel"][p,w.spec.qvel_adr[axis]]),
                     hard_limits_rad=w.spec.hard_ranges[axis].tolist())
    result=dict(case=temp,passed=passed,qualified_prefix_exact=prefix_equal,prefix_sha=digest(path),
                walking_source_sha=digest(WALK),first_fault=fault,
                first_fault_after_repeat_request_s=None if not fault else fault["solved_time_s"]-begun,
                first_fault_details=details,initial_reached_root_xyz_m=initial[:3].tolist(),
                initial_reached_joint_delta_rad=(q0-original_first_q[w.spec.qpos_adr]).tolist(),
                initial_joint_rates_rad_s=dq0.tolist(),initial_contact_load_n=a["foot_force"][start-1].tolist(),
                initial_feet_relative_to_root_delta_mm=(1000.*(restart_relative-original_relative)).tolist(),
                initial_sole_pair_difference_mm=(1000.*((foot0[1]-foot0[0])
                                                        -(original_first_foot[1]-original_first_foot[0]))).tolist(),
                request_world_s=begun,phase_at_stop="initial preparation" if w.data.time-begun<ORIGINAL_WALK_ONSET
                else "periodic walking", new_alternating_steps=alternating,events=events,
                score_stop=stop,native_full_safety=safety,exact_action_replay=exact,
                trace=trace.name,trace_sha=digest(trace))
    write_json(OUT/f"{temp}.json",result)
    print(json.dumps(result),flush=True)
    return result


def main():
    with ProcessPoolExecutor(2) as pool:
        cases=list(pool.map(run_case,("cold","hot")))
    write_json(OUT/"decision.json",dict(cases=cases,passed=sum(r["passed"] for r in cases),
                                      exact_0_4s_handoff_unmodified=True,
                                      original_walk_preparation_repeated=True))


if __name__=="__main__":
    main()
