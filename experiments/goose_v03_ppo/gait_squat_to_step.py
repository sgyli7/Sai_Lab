"""Run the accepted bounded squat and finite step in one live servo session."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np
import torch

from .continuous import Observer
from .evaluate import RawTrace, score_safety
from .gait_common_hot_entry import ROOT, STAND, STEP, STAND_COMMAND, hold, setup
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .gait_retarget import feet, smooth
from .gait_step_ppo import frame_for
from .phase_squat_cycle import BoundedSquat, RELEASE, idle_evidence
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .squat_phase import START_PHASE, TICKS
from .teacher import FoldEvidence


OUT = ROOT / "squat_to_step"
PRE_IDLE_S = 3.
MID_IDLE_S = 5.
STEP_S = 16.9


class PhysicalFault(Exception):
    """Stop after the completed control tick that caused the first native fault."""


def run_case(case):
    mass, hot = case
    torch.set_num_threads(1)
    controller = BoundedSquat(RELEASE / "release.json")
    _, actor = setup()
    world = NativeWorld(mass, hot)
    observer = Observer(world.spec)
    trace = RawTrace(world)
    fold = FoldEvidence(world)
    sole, issued, histories = [], [], []
    boundaries = {}
    segments = {}
    last = torch.from_numpy(world.spec.neutral.copy())[None]
    previous_q = torch.from_numpy(world.data.qpos.copy())[None]
    previous_v = torch.from_numpy(world.data.qvel.copy())[None]
    history = None

    def observe(w, before, record):
        trace(w, before, record)
        fold(w, before, record)
        feet_position, _ = feet(trace.scratch, trace.sites)
        sole.append(feet_position)

    def append_frame():
        frame = frame_for(world, previous_q, previous_v, last)
        return (frame[:, None].repeat(1, 4, 1) if history is None else
                torch.cat((history[:, 1:], frame[:, None]), dim=1))

    def record(target):
        nonlocal history, last, previous_q, previous_v
        history = append_frame()
        histories.append(history.numpy()[0].copy())
        last = torch.from_numpy(np.asarray(target, dtype=np.float64).copy())[None]
        previous_q = torch.from_numpy(world.data.qpos.copy())[None]
        previous_v = torch.from_numpy(world.data.qvel.copy())[None]
        issued.append(last.numpy()[0].copy())
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-SUBSTEPS:]
        if first_safety_fault(recent, world.spec):
            raise PhysicalFault

    current = "initial_idle"
    fault = None
    setup_error = None
    try:
        controller.idle(world, observer, round(PRE_IDLE_S / POLICY_DT), observe, record)
        boundaries["squat_start"] = len(trace.rows)
        current = "squat"
        controller.run(world, observer, 1, observe, record)
        boundaries["squat_exit_end"] = len(trace.rows)
        current = "middle_idle"
        controller.idle(world, observer, round(MID_IDLE_S / POLICY_DT), observe, record)
        boundaries["step_start"] = len(trace.rows)
        current = "step"
        anchor = world.data.time
        for k in range(round(STEP_S / POLICY_DT)):
            elapsed = world.data.time - anchor
            observation = observer.observe(world, STAND_COMMAND)
            phase = actor.run(["targets"], {"elapsed": np.array([[elapsed]], np.float64),
                                            "history": append_frame().numpy()})[0][0]
            alpha = smooth(k * POLICY_DT / .4)
            if alpha < 1.:
                idle = controller.idle_targets(observation).astype(np.float64)
                target = (1. - alpha) * idle + alpha * phase
            else:
                target = phase
            controller.advance(world, observer, target, observe)
            record(target)
        boundaries["step_end"] = len(trace.rows)
    except PhysicalFault:
        fault = first_safety_fault(trace, world.spec)
    except ValueError as exc:
        setup_error = str(exc)

    a = trace.arrays()
    measured = np.array(fold.rows)
    positions = np.array(sole)

    begin = boundaries.get("squat_start")
    if begin is not None:
        mark = round(1. / PHYSICS_DT)
        segments["initial_idle"] = idle_evidence(
            measured[mark:begin], a["qpos"][mark:begin, :2], a["qpos"][mark, :2])
    if "squat_exit_end" in boundaries:
        cycle = FoldEvidence(world)
        cycle.rows = measured[begin:begin + TICKS * SUBSTEPS].copy()
        cycle.rows[:, 0] -= cycle.rows[0, 0]
        _, evidence = cycle.summarize(START_PHASE + np.arange(TICKS) * POLICY_DT, TICKS * SUBSTEPS)
        segments["squat_phase"] = evidence
    if "step_start" in boundaries:
        i0, i1 = boundaries["squat_exit_end"], boundaries["step_start"]
        segments["middle_idle"] = idle_evidence(measured[i0:i1], a["qpos"][i0:i1,:2], a["qpos"][i0,:2])
        step = {k: v[i1:] for k, v in a.items()}
        if len(step["time"]):
            step["time"] = a["time"][i1:] - a["time"][i1]
            keep = len(step["time"]) if fault is None else round(
                (fault["solved_time_s"] - a["time"][i1]) / PHYSICS_DT) - 1
            records = [m for m in contacts(step, positions[i1:], keep)
                       if m["foot"] == "left" and 12.9 < m["clear_start_s"] < 13.65
                       and m["site_forward_unload_to_touchdown_mm"] >= 20.]
            for record_row in records:
                record_row["solved_touchdown_world_s"] = (a["time"][i1]
                                                          + record_row["pre_solve_touchdown_s"] + PHYSICS_DT)
            final_hold = hold({k: v[-round(2. / PHYSICS_DT):] for k,v in step.items()}) if "step_end" in boundaries else None
            segments["step"] = dict(landings=records, final_hold=final_hold,
                                    pass_phase=bool(records and final_hold and final_hold["passed"]))

    safety = score_safety(trace, world.spec)
    full, _ = replay(NativeWorld(mass, hot), np.array(issued))
    b = full.arrays()
    exact = {k: bool(np.array_equal(a[k], b[k])) for k in ("qpos", "qvel", "foot_force", "actuator_force")}
    if not all(exact.values()) or world.steps != len(issued)*SUBSTEPS:
        raise RuntimeError("Single-world native sequence changed on independent full-action replay")
    stable = (safety["pass"] and all(segments.get(k, {}).get("pass", False)
                                   for k in ("initial_idle", "squat_phase", "middle_idle"))
              and segments.get("step", {}).get("pass_phase", False))
    name = f"{mass}_{'hot' if hot else 'cold'}"
    path = OUT / f"{name}.npz"
    write_npz(path, **a, sole_position=positions, targets=issued, step_actor_history=histories,
              fold_evidence=measured)
    report = dict(case=name, passed=bool(stable), last_active_segment=current, safety=safety,
                  first_fault=fault, interface_error=setup_error, segments=segments,
                  solved_boundaries_s={k: v * PHYSICS_DT for k,v in boundaries.items()},
                  exact_replay=exact, trace_sha256=digest(path), trace=path.name)
    write_json(OUT / f"{name}.json", report)
    print(json.dumps(report), flush=True)
    return report


def main():
    with ProcessPoolExecutor(2) as pool:
        cases = list(pool.map(run_case, product(("light", "heavy"), (False, True))))
    write_json(OUT / "report.json", dict(cases=cases, passed=sum(r["passed"] for r in cases),
                                        squat_release_sha=digest(RELEASE / "release.json"),
                                        idle_policy_sha=digest(STAND), step_policy_sha=digest(STEP),
                                        scope="Stand, one squat cycle, stand, one left placement and bilateral hold"))


if __name__ == "__main__":
    main()
