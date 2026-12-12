"""Two bounded fore-aft damping checks on the exact fast-stop branch."""

import argparse
import json

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety, score_stop
from .gait_fast_stop import OUT as PREVIOUS, CHECK
from .gait_landing_recovery import first_safety_fault, replay
from .gait_retarget import smooth
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


SOURCE=PREVIOUS/"selected_stop.npz"
OUT=PREVIOUS/"velocity_damping"
MAX_PELVIS_SHIFT=.018


def trial(gain, baseline, header):
    w=NativeWorld()
    n=header["selected"]["point"]["tick"]
    prefix=baseline["targets"][:n]
    trace, _=replay(w,prefix)
    exact={k:bool(np.array_equal(trace.arrays()[k],baseline[k][:n*SUBSTEPS])) for k in CHECK}
    if not all(exact.values()) or not score_safety(trace,w.spec)["pass"]:
        raise RuntimeError("Original fast-stop prefix did not replay exactly")
    direction=np.r_[header["six_steps"]["selected_heading"],0.]
    lo,hi=w.spec.command_ranges.T
    scratch=mj.MjData(w.model)
    jac=np.empty((3,w.model.nv))
    angular=np.empty_like(jac)
    start=w.data.time
    issued=[]
    correction=[]
    fault=None
    for i,base in enumerate(baseline["targets"][n:]):
        elapsed=i*POLICY_DT
        envelope=smooth((elapsed-.15)/.14)*(1.-smooth((elapsed-.87)/.18))
        command=base.copy()
        forward_velocity=0.
        displacement=0.
        if envelope:
            scratch.qpos[:]=w.data.qpos
            mj.mj_kinematics(w.model,scratch)
            mj.mj_comPos(w.model,scratch)
            mj.mj_jacSubtreeCom(w.model,scratch,jac,trace.torso)
            forward_velocity=float((jac@w.data.qvel)@direction)
            displacement=float(np.clip(-gain*forward_velocity,-MAX_PELVIS_SHIFT,MAX_PELVIS_SHIFT)*envelope)
            # Keep the same soles in world coordinates as the pelvis shifts.
            foot_delta=-displacement*direction
            for site,off in ((trace.sites[0],12),(trace.sites[1],6)):
                mj.mj_jacSite(w.model,scratch,jac,angular,site)
                cols=w.spec.qvel_adr[off:off+6]
                j=np.vstack((jac,.085*angular))[:,cols]
                dq=j.T@np.linalg.solve(j@j.T+.018**2*np.eye(6),np.r_[foot_delta,0.,0.,0.])
                command[off:off+6]+=np.clip(dq,-.095,.095)
            command[6:]=np.clip(command[6:],lo[6:],hi[6:])
        if not np.array_equal(command[:6],base[:6]):
            raise RuntimeError("Fore-aft stop adjustment changed upper body")
        w.step(command,trace)
        issued.append(command.copy())
        correction.append([elapsed,envelope,forward_velocity,displacement])
        recent=RawTrace.__new__(RawTrace)
        recent.rows=trace.rows[-SUBSTEPS:]
        fault=first_safety_fault(recent,w.spec)
        if fault:
            break
    a=trace.arrays()
    score=score_stop(a,start)
    safety=score_safety(trace,w.spec)
    two=None
    if len(issued)==round(4./POLICY_DT):
        q=a["qpos"][-400:]
        two=dict(min_load_n=a["foot_force"][-400:].min(axis=0).tolist(),
                 min_upright=float((1.-2.*np.square(q[:,4:6]).sum(axis=1)).min()),
                 height_error_mm=float(1000.*np.abs(q[:,2]-w.spec.stand[2]).max()))
    name=f"kv_{gain:.2f}"
    path=OUT/f"{name}.npz"
    write_npz(path,**a,targets=np.vstack((prefix,issued)),damping_trace=correction)
    result=dict(gain_s=gain,pass_stop=bool(safety["pass"] and score["pass"] and fault is None),
                first_fault=fault,existing_gate=score,safety=safety,prefix_exact=exact,
                last_two_seconds=two,source_sha=digest(SOURCE),trace=path.name,trace_sha=digest(path),
                peak_applied_pelvis_shift_mm=1000.*max(abs(r[3]) for r in correction))
    write_json(OUT/f"{name}.json",result)
    print(json.dumps(result),flush=True)
    return result


def cold():
    meta=json.loads((OUT/"decision.json").read_text())
    checked=[]
    for r in meta["cases"]:
        if not r["pass_stop"]:
            continue
        with np.load(OUT/r["trace"]) as saved:
            trace,_=replay(NativeWorld(),saved["targets"])
            a=trace.arrays()
            exact={k:bool(np.array_equal(a[k],saved[k])) for k in CHECK}
        if not all(exact.values()):
            raise RuntimeError("Separate cold action replay disagreed")
        checked.append(dict(gain_s=r["gain_s"],trace=r["trace"],exact=exact))
    write_json(OUT/"cold_replay.json",checked)


def main():
    header=json.loads((PREVIOUS/"decision.json").read_text())
    chosen=header["selected"]
    if chosen["point"]["time_s"]!=25.66 or digest(SOURCE)!=chosen["trace_sha"]:
        raise RuntimeError("The recorded near-miss stop trace changed")
    with np.load(SOURCE) as raw:
        baseline={k:raw[k] for k in (*CHECK,"targets")}
    rows=[trial(gain,baseline,header) for gain in (.03,.06)]
    write_json(OUT/"decision.json",dict(cases=rows,passed=sum(r["pass_stop"] for r in rows),
                                      fixed_prefix_s=25.66,original_stop=chosen["score_stop"],
                                      original_method="0.20s locked support targets"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold",action="store_true")
    cold() if parser.parse_args().cold else main()
