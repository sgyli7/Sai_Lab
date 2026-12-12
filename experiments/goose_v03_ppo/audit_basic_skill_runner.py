"""Compare streamed commands to the frozen synchronous squat release."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import torch

from .basic_skill_runner import BasicSkillRunner
from .dispatch import Command, Skill
from .evaluate import RawTrace, score_safety
from .phase_squat_cycle import (EXIT_TICKS, IDLE_AFTER_TICKS, IDLE_BEFORE_TICKS, RELEASE, TICKS,
                                idle_evidence)
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .squat_phase import START_PHASE
from .teacher import CASES, FoldEvidence


OUT = RELEASE / "streamed_dispatch"
REFERENCE = RELEASE / "native"
MIDDLE = IDLE_BEFORE_TICKS + 270
END = IDLE_BEFORE_TICKS + TICKS + EXIT_TICKS


def corner(case):
    mass, hot=case
    torch.set_num_threads(1)
    name=f"{mass}_{'hot' if hot else 'cold'}"
    source=REFERENCE/f"{name}.npz"
    reference_meta=json.loads((REFERENCE/"summary.json").read_text())["cases"][name]
    if digest(source)!=reference_meta["trace_sha256"]:
        raise RuntimeError("Frozen synchronous release evidence changed")
    world=NativeWorld(mass,hot)
    initial=world.snapshot()
    runner=BasicSkillRunner(world)
    native=RawTrace(world)
    fold=FoldEvidence(world)
    poses=[world.data.qpos.copy()]
    speeds=[world.data.qvel.copy()]
    targets=[]

    def observe(w,q,record):
        native(w,q,record)
        fold(w,q,record)

    # Three independent variants prove asynchronous STOP, lease expiry, and
    # ordinary one-shot completion. None changes an issued physical target.
    cancel="stop" if mass=="light" and not hot else "lease expired" if mass=="heavy" and hot else None
    ttl=MIDDLE-IDLE_BEFORE_TICKS if cancel=="lease expired" else TICKS+EXIT_TICKS+20
    for tick in range(END + IDLE_AFTER_TICKS):
        if tick == IDLE_BEFORE_TICKS:
            runner.submit(Command(1,tick,ttl,Skill.SQUAT))
        if tick == MIDDLE and cancel=="stop":
            runner.submit(Command(2,tick,10,Skill.STOP))
        output=runner.tick(observe)
        if output.fault:
            raise RuntimeError(f"A released squat produced a native fault: {output.fault}")
        targets.append(output.targets)
        poses.append(world.data.qpos.copy())
        speeds.append(world.data.qvel.copy())

    actual=np.array(targets)
    with np.load(source) as archived:
        exact={key:bool(np.array_equal(archived[key],data)) for key,data in
               (("targets",actual),("qpos",poses),("qvel",speeds),("physics_evidence",fold.rows))}
        end_exact=bool(np.array_equal(archived["final_integration"],world.snapshot()["integration"]))
    if not all(exact.values()) or not end_exact or reference_meta["final_drive"]!=world.snapshot()["drive"]:
        raise RuntimeError(f"Streamed execution differs from frozen synchronous release: {exact}")
    event_states=[r["state"] for r in runner.events]
    expected=["squat started","finishing","canceled"] if cancel else ["squat started","completed"]
    if event_states!=expected or runner.events[-1]["tick"]!=END-1:
        raise RuntimeError("Unexpected streamed squat lifecycle")
    if cancel and (runner.events[1]["tick"]!=MIDDLE or runner.events[1]["reason"]!=cancel):
        raise RuntimeError("Cancellation was reported at the wrong physical boundary")

    rows=np.array(fold.rows)
    begin=IDLE_BEFORE_TICKS*SUBSTEPS
    finish=begin+TICKS*SUBSTEPS
    verifier=FoldEvidence(world)
    verifier.rows=rows[begin:finish].copy()
    verifier.rows[:,0]-=verifier.rows[0,0]
    _, evidence=verifier.summarize(START_PHASE+np.arange(TICKS)*POLICY_DT,TICKS*SUBSTEPS)
    xy=native.arrays()["qpos"][:,:2]
    after=END*SUBSTEPS
    stable=idle_evidence(rows[after:],xy[after:],np.array(poses)[END,:2])
    safety=score_safety(native,world.spec)
    path=OUT/f"{name}.npz"
    write_npz(path,targets=actual,qpos=poses,qvel=speeds,physics_evidence=fold.rows,
              initial_integration=initial["integration"],
              final_integration=world.snapshot()["integration"])
    return dict(case=name,passed=bool(evidence["pass"] and stable["pass"] and safety["pass"]),
                unchanged_synchronous=exact,native_integration_bitwise=end_exact,native_drive_exact=True,
                synchronous_trace_sha=digest(source),trace=path.name,trace_sha=digest(path),events=runner.events,
                dispatcher_events=runner.dispatcher.events,cycle_evidence=evidence,stand_after=stable,safety=safety,
                row_count=world.steps,clock_hz=[round(1./PHYSICS_DT),round(1./POLICY_DT)])


def main():
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(corner,CASES))
    write_json(OUT/"report.json",dict(cases=rows,passed=sum(r["passed"] for r in rows),
                  skills=["stand","squat","stop"],release_manifest_sha=digest(RELEASE/"release.json"),
                  original_squat_clock_s=11.,original_exit_s=1.))
    print(f"streamed squat parity and evidence: {sum(r['passed'] for r in rows)}/{len(rows)}",flush=True)


if __name__=="__main__":
    main()
