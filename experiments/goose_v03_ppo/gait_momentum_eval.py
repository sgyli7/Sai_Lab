"""Test gait continuation after a physically executed entry, with no state restore."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .evaluate import RawTrace, score_safety, score_stop
from .gait_landing_recovery import first_safety_fault
from .gait_pace_probe import contacts
from .gait_retarget import feet
from .gait_rhythm import terrain_starts
from .gait_rhythm_eval import RhythmActor, session
from .incremental import float_array, frame
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from .policy import ActionMap, HISTORY
from .terrain import load_terrain_model


STEP = OUTPUT / "gait_native_release_round2/heavy_preload/release/hold_replay.npz"


def attempt(actor, targets, command, entered_at, group, out, exploration=None, motion_s=6., save_trace=True):
    mass, hot, scene = group
    world = NativeWorld(mass, hot, model=load_terrain_model(mass, scene))
    q = world.spec.stand.copy()
    q[:3] += terrain_starts([group])[0]
    world.reset(qpos=q)
    trace = RawTrace(world)
    spec = world.spec
    pos = []
    actions = []

    def observe(world, before, record):
        trace(world, before, record)
        soles, _ = feet(trace.scratch, trace.sites)
        pos.append(soles)

    lo, hi = float_array(spec.command_ranges).T
    encoder = ActionMap(lo, float_array(spec.neutral), hi, stable_stance=True)
    qadr, vadr = (torch.as_tensor(a.copy(), dtype=torch.long) for a in (spec.qpos_adr, spec.qvel_adr))
    past = []
    previous = spec.neutral.copy()
    entry_ticks = round(entered_at / POLICY_DT)
    for target in targets[:entry_ticks]:
        past = [*past[-(HISTORY-1):], frame(world, encoder, previous, qadr, vadr)]
        world.step(target, observe)
        actions.append(target.copy())
        previous = target.copy()
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-4:]
        if first_safety_fault(recent, spec):
            break

    entry_fault = first_safety_fault(trace, spec)
    entered = len(actions) == entry_ticks and entry_fault is None
    initial_support = trace.rows[-1]["foot_force"].tolist()
    heading = world.data.xmat[trace.torso].reshape(3, 3)[:2, 0].copy()
    heading /= max(np.linalg.norm(heading), 1.e-12)
    if entered:
        # The first requested phase is an experimental initialization, not a
        # contact observation given to the ONNX network on later ticks.
        phase = np.pi / 2. if initial_support[0] > initial_support[1] else 3. * np.pi / 2.
        runtime = RhythmActor(session(actor), spec, phase)
        runtime.history = np.asarray(past)
        runtime.previous = encoder.encode(float_array(previous)).numpy()
        for tick in range(round((motion_s + 4.2) / POLICY_DT)):
            action = runtime.command(world, command if tick * POLICY_DT < motion_s else 0.)
            if exploration is not None and tick * POLICY_DT < motion_s:
                action = np.clip(action + exploration[tick], *spec.command_ranges.T)
                action[5] = 0.
                runtime.previous = encoder.encode(float_array(action)).numpy()
            world.step(action, observe)
            actions.append(action)
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-4:]
            if first_safety_fault(recent, spec):
                break
    data = trace.arrays()
    raw_pos = np.array(pos)
    oriented_pos = raw_pos.copy()
    oriented_pos[:, :, 0] = raw_pos[:, :, :2] @ heading
    fault = first_safety_fault(trace, spec)
    n = len(trace.rows) if fault is None else round(fault["solved_time_s"] / PHYSICS_DT)-1
    landings = [x for x in contacts(data, oriented_pos, n)
                if entered_at + .35 <= x["clear_start_s"] <= entered_at + motion_s
                and x["site_forward_unload_to_touchdown_mm"] > 5.]
    count_alternating = sum(i == 0 or landings[i-1]["foot"] != landings[i]["foot"] for i in range(len(landings)))
    use = np.flatnonzero((data["time"] >= entered_at+.5) & (data["time"] < entered_at+motion_s)
                         & (np.arange(len(data["time"])) < n))
    rate = None
    if len(use) > 1:
        length = (data["com"][use[-1], :2] - data["com"][use[0], :2]) @ heading
        rate = float(length / (data["time"][use[-1]] - data["time"][use[0]]))
    safety = score_safety(trace, spec)
    settled = score_stop(data, entered_at + motion_s)
    trace_sha = None
    if save_trace:
        path = out / "trace.npz"
        write_npz(path, **data, sole_position=raw_pos, targets=np.array(actions), initial_qpos=q)
        trace_sha = digest(path)
    return {"case": group, "native_entry_completed": entered, "start_support_n": initial_support,
            "commanded_speed_m_s": command, "duration_s": len(actions)*POLICY_DT,
            "first_fault": fault, "safety": safety, "new_forward_alternating_landings": count_alternating,
            "landings": landings, "forward_speed_after_entry_m_s": rate, "stop": settled,
            "trace_sha256": trace_sha}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--entry", type=Path, default=STEP)
    parser.add_argument("--entered-at", type=float, default=13.18)
    parser.add_argument("--speed", type=float, default=.18)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.entry, allow_pickle=False) as clip:
        targets = clip["targets"].copy()
    if not HISTORY <= round(args.entered_at / POLICY_DT) <= len(targets):
        raise ValueError("Entry must occur within the recorded controls with a full history")
    results = []
    for index, (mass, hot) in enumerate(product(("light", "heavy"), (False, True))):
        for terrain in ("flat", f"heldout-{'mild' if index % 2 else 'moderate'}-{index+4}"):
            name = f"{mass}_{'hot' if hot else 'cold'}_{terrain}"
            folder = args.output / name
            result = attempt(args.actor, targets, args.speed, args.entered_at, (mass, hot, terrain), folder)
            results.append(result)
            write_json(folder / "report.json", result)
            print(name, result["safety"]["pass"], result["new_forward_alternating_landings"],
                  result["forward_speed_after_entry_m_s"], flush=True)
    write_json(args.output / "summary.json", {
        "scope": "Native continuation diagnostic from a real action prefix, separate from neutral autonomy",
        "actor_sha256": digest(args.actor), "entry_sha256": digest(args.entry), "entry_s": args.entered_at,
        "cases": results,
    })


if __name__ == "__main__":
    main()
