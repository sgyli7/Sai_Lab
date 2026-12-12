"""Engineering live idle entry and exit for the pinned common step actor."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .continuous import Observer
from .dispatch import Skill, command_vector
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .gait_retarget import feet, smooth
from .gait_step_ppo import frame_for
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT = OUTPUT / "gait_common_step_round2"
OUT = ROOT / "hot_entry"
STAND = OUTPUT / "stand_policy.json"
STEP = ROOT / "ppo/policy.json"
PRE_IDLE_S = 3.
STEP_S = 16.9
EXIT_BLEND_S = 1.
POST_IDLE_S = 2.
STAND_COMMAND = command_vector(Skill.STAND)


def open_actor(path, sha, expected_inputs, output_type):
    if digest(path) != sha:
        raise RuntimeError(f"Actor pin changed: {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = [(node.name, node.type, node.shape[1:]) for node in session.get_inputs()]
    outputs = [(node.name, node.type, node.shape[1:]) for node in session.get_outputs()]
    if inputs != expected_inputs or outputs != [("targets", output_type, [18])]:
        raise ValueError(f"Unexpected ONNX contract for {path}: {inputs}, {outputs}")
    return session


def setup():
    stand = json.loads(STAND.read_text())
    step = json.loads(STEP.read_text())
    stand_actor = open_actor(Path(stand["actor"]), stand["actor_sha256"],
                             [("obs", "tensor(float)", [264])], "tensor(float)")
    step_actor = open_actor(STEP.parent / step["actor"], step["actor_sha256"],
                            [("elapsed", "tensor(double)", [1]), ("history", "tensor(double)", [4, 60])],
                            "tensor(double)")
    return stand_actor, step_actor


def hold(a):
    q = a["qpos"]
    up = 1. - 2. * np.square(q[:, 4:6]).sum(axis=1)
    force = a["foot_force"].min(axis=0)
    speed = np.linalg.norm(a["qvel"][:, :3], axis=1).max()
    return dict(minimum_upright=float(up.min()), minimum_load_n=force.tolist(),
                maximum_root_speed_m_s=float(speed),
                supported=bool(force.min() > 10.),
                passed=bool(up.min() >= .99 and force.min() > 10.))


def run_trial(job):
    mass, hot, blend_s, *exit_options = job
    exit_blend, idle_after, knee_peak = (exit_options[:3] or (EXIT_BLEND_S, POST_IDLE_S, 0.))
    feedback = exit_options[3] if len(exit_options) > 3 else None
    revised = bool(exit_options)
    torch.set_num_threads(1)
    stand, step = setup()
    world = NativeWorld(mass, hot)
    raw = RawTrace(world)
    observer = Observer(world.spec)
    step_history = None
    last = torch.from_numpy(world.spec.neutral.copy())[None]
    sites, targets, commands, observations = [], [], [], []
    initial = world.snapshot()

    def measure(w, q, drive):
        raw(w, q, drive)
        p, _ = feet(raw.scratch, raw.sites)
        sites.append(p)

    def advance(stand_blend, elapsed=None, knee_inset=0.):
        nonlocal step_history, last
        obs = observer.observe(world, STAND_COMMAND)
        frame = frame_for(world, torch.from_numpy(world.data.qpos.copy())[None],
                          torch.from_numpy(world.data.qvel.copy())[None], last)
        step_history = (frame[:, None].repeat(1, 4, 1) if step_history is None else
                        torch.cat((step_history[:, 1:], frame[:, None]), dim=1))
        phase = None if elapsed is None else step.run(["targets"], {
            "elapsed": np.array([[elapsed]], np.float64), "history": step_history.numpy()})[0][0]
        idle = stand.run(["targets"], {"obs": obs})[0][0] if stand_blend > 0. else None
        if phase is None or stand_blend == 1.:
            target = np.asarray(idle, dtype=np.float64)
        elif stand_blend == 0.:
            target = phase
        else:
            target = stand_blend * idle.astype(np.float64) + (1.-stand_blend) * phase
        if knee_inset:
            axes = [world.spec.names.index(f"{side}_knee_pitch") for side in ("left", "right")]
            target = target.copy()
            target[axes] += knee_inset * np.array([-1., 1.])
            target = np.clip(target, *world.spec.command_ranges.T)
        if target[5] != 0.:
            raise RuntimeError("Pinned quiet actors requested an open beak")
        world.step(target, measure)
        observer.set_previous(target)
        last = torch.from_numpy(target.copy())[None]
        targets.append(target.copy())
        commands.append([-1. if elapsed is None else elapsed, stand_blend, knee_inset])
        observations.append(step_history.numpy()[0].copy())
        recent = RawTrace.__new__(RawTrace)
        recent.rows = raw.rows[-SUBSTEPS:]
        return first_safety_fault(recent, world.spec)

    idle_ticks = round(PRE_IDLE_S / POLICY_DT)
    step_ticks = round(STEP_S / POLICY_DT)
    fault = None
    for _ in range(idle_ticks):
        fault = advance(1.)
        if fault:
            break
    idle_n = len(raw.rows)
    idle_complete = len(targets) == idle_ticks and fault is None
    before = hold({k: v[-round(1. / PHYSICS_DT):] for k, v in raw.arrays().items()})
    step_anchor = world.data.time
    if idle_complete:
        for k in range(step_ticks):
            elapsed = world.data.time - step_anchor
            fault = advance(1. - smooth(k*POLICY_DT/blend_s), elapsed)
            if fault:
                break
    entry_n = len(raw.rows)
    step_complete = idle_complete and len(targets) == idle_ticks + step_ticks and fault is None
    entry_safety = score_safety(raw, world.spec)
    a = raw.arrays()
    local = {k: v[idle_n:entry_n] for k, v in a.items()}
    local["time"] = a["time"][idle_n:entry_n] - step_anchor
    usable = len(local["time"]) if not fault else max(0, round((fault["solved_time_s"] - step_anchor)/PHYSICS_DT)-1)
    landings = ([l for l in contacts(local, np.array(sites)[idle_n:entry_n], usable)
                 if l["foot"] == "left" and 12.9 < l["clear_start_s"] < 13.65
                 and l["site_forward_unload_to_touchdown_mm"] >= 20.]
                if usable else [])
    for landing in landings:
        m = round(landing["pre_solve_touchdown_s"] / PHYSICS_DT)
        forces = local["foot_force"][m:m+7, 0]
        landing["solved_touchdown_since_request_s"] = landing["pre_solve_touchdown_s"] + PHYSICS_DT
        landing["touchdown_world_s"] = step_anchor + landing["solved_touchdown_since_request_s"]
        landing["first_35ms_peak_n"] = float(forces.max())
        landing["first_35ms_impulse_ns"] = float(forces.sum() * PHYSICS_DT)
    final_hold = hold({k: v[-round(2. / PHYSICS_DT):] for k, v in local.items()}) if step_complete else None
    end_fault = fault
    entry_pass = bool(step_complete and before["passed"] and entry_safety["pass"] and landings and final_hold["passed"])
    exit_report = None
    if entry_pass:
        exit_anchor = world.data.time
        count = round((exit_blend + idle_after) / POLICY_DT)
        exit_budget = round(6. / POLICY_DT) if feedback else count
        axes = [world.spec.names.index(f"{side}_knee_pitch") for side in ("left", "right")]
        sign = np.array([-1., 1.])
        settled, fade_age, neutral_ticks = 0, 0., 0
        guards = []
        for _ in range(exit_budget + (round(idle_after / POLICY_DT) if feedback else 0)):
            t = world.data.time - exit_anchor
            alpha = smooth(t / exit_blend)
            inset = knee_peak * smooth(t / .26) * (1. - smooth((t - .70 * exit_blend) / (.30 * exit_blend)))
            if feedback:
                angles = world.data.qpos[world.spec.qpos_adr[axes]]
                rates = world.data.qvel[world.spec.qvel_adr[axes]]
                projection = sign * (angles + .06 * rates)
                loaded = bool((raw.rows[-1]["foot_force"] > 10.).all())
                poised = bool(loaded and projection.min() >= .003 and np.abs(rates).max() <= .10)
                if feedback == "staged":
                    alpha = .97 * smooth(t / exit_blend) + .03 * smooth((t - exit_blend) / .70)
                alpha = float(np.clip(alpha, 0., 1.))
                if alpha == 1. and neutral_ticks == 0:
                    settled = settled + 1 if poised else 0
                    if settled >= 10:
                        fade_age = min(.50, fade_age + POLICY_DT)
                    elif not poised:
                        fade_age = max(0., fade_age - POLICY_DT)
                inset = knee_peak * smooth(t / .24) * (1. - smooth(fade_age / .50))
                guards.append([*projection, *rates, inset, alpha])
            fault = advance(alpha, (step_ticks - 1) * POLICY_DT if alpha < 1. else None, inset)
            if fault:
                break
            if feedback and alpha == 1. and inset == 0.:
                neutral_ticks += 1
                if neutral_ticks >= round(idle_after / POLICY_DT):
                    break
            elif feedback and t >= 6.:
                break
        a = raw.arrays()
        complete = (neutral_ticks == round(idle_after / POLICY_DT) if feedback else
                    len(raw.rows) - entry_n == count * SUBSTEPS) and fault is None
        end_hold = hold({k: v[-round(idle_after / PHYSICS_DT):] for k,v in a.items()}) if complete else None
        exit_safety = score_safety(raw, world.spec)
        exit_report = dict(passed=bool(complete and end_hold["passed"] and exit_safety["pass"]),
                           complete=complete, first_fault=fault, hold=end_hold, safety=exit_safety,
                           blend_s=exit_blend, idle_s=idle_after, requested_knee_peak_rad=knee_peak,
                           position_change_mm=(1000.*(a["com"][-1] - a["com"][entry_n-1])).tolist())
        if feedback:
            exit_report.update(feedback=feedback, zero_inset_idle_ticks=neutral_ticks,
                               peak_inset_rad=float(np.max(np.array(guards)[:, 4])),
                               final_projected_knee_reserve_rad=guards[-1][:2],
                               final_knee_rates_rad_s=guards[-1][2:4])
        if complete:
            final_window = a["qpos"][-round(idle_after / PHYSICS_DT):, :2]
            last_second = a["qvel"][-round(1. / PHYSICS_DT):, :3]
            idle_commands = np.asarray(commands)[-round(idle_after / POLICY_DT):]
            exit_report.update(
                last_second_peak_speed_m_s=float(np.linalg.norm(last_second, axis=1).max()),
                five_second_max_planar_position_change_mm=float(
                    1000. * np.linalg.norm(final_window - final_window[0], axis=1).max()) if idle_after == 5. else None,
                knee_inset_zero_all_5s=bool((idle_commands[:, 2] == 0.).all()) if idle_after == 5. else None,
            )
    a = raw.arrays()
    target_array = np.array(targets)
    copied, _ = replay(NativeWorld(mass, hot), target_array)
    copied_data = copied.arrays()
    replay_eq = {key: bool(np.array_equal(a[key], copied_data[key]))
                 for key in ("qpos", "qvel", "foot_force", "actuator_force")}
    if not all(replay_eq.values()) or world.steps - initial["steps"] != len(targets)*SUBSTEPS:
        raise RuntimeError("Live hot switch was not reproduced by its actual native action stream")
    name = f"{mass}_{'hot' if hot else 'cold'}_blend{blend_s:g}"
    output = OUT / f"exit_feedback/{feedback}" if feedback else OUT / "exit_revised" if revised else OUT
    path = output / f"{name}.npz"
    write_npz(path, **a, targets=target_array, sole_position=sites, onnx_history=observations,
              elapsed_idle_weight_knee_inset=commands, initial_integration=initial["integration"],
              knee_feedback=np.array(guards) if feedback and entry_pass else np.empty((0, 6)))
    if revised:
        with np.load(OUT / f"{name}.npz") as original:
            entry_tick = entry_n // SUBSTEPS
            unchanged_entry = bool(np.array_equal(original["targets"][:entry_tick], target_array[:entry_tick])
                                   and np.array_equal(original["qpos"][:entry_n], a["qpos"][:entry_n]))
        if not unchanged_entry:
            raise RuntimeError("Revised exit changed the accepted entry trajectory")
        exit_report["unchanged_entry_prefix"] = unchanged_entry
    report = dict(case=name, mass=mass, thermal="hot" if hot else "cold", entry_blend_s=blend_s,
                  original_idle_s=step_anchor, idle_evidence=before, step_complete=step_complete,
                  entry_safety=entry_safety, entry_first_fault=end_fault, entry_passed=entry_pass,
                  landings=landings, final_step_hold=final_hold, exit=exit_report,
                  action_replay=replay_eq, trace=path.name, trace_sha256=digest(path))
    write_json(output / f"{name}.json", report)
    print(json.dumps(report), flush=True)
    return report


def main(revised_exit=False, feedback_exit=False):
    trials = [(mass, hot, .40) for mass, hot in product(("light","heavy"), (False, True))]
    if feedback_exit:
        with ProcessPoolExecutor(2) as pool:
            jobs = [(*job, 1.60, 5., peak, mode) for mode, peak in (("settled", .010), ("staged", .012))
                    for job in trials]
            cases = list(pool.map(run_trial, jobs))
        write_json(OUT / "exit_feedback/report.json", dict(
            cases=cases, passes_by_mode={mode: sum(r["exit"]["passed"] for r in cases
                                                  if r["exit"]["feedback"] == mode)
                                       for mode in ("settled", "staged")}))
        return
    if revised_exit:
        with ProcessPoolExecutor(2) as pool:
            cases = list(pool.map(run_trial, [(*job, 1.60, 5., .008) for job in trials]))
        write_json(OUT / "exit_revised/report.json",
                   dict(cases=cases, passed=sum(r["exit"]["passed"] for r in cases)))
        return
    with ProcessPoolExecutor(2) as pool:
        first = list(pool.map(run_trial, trials))
        retry = [(r["mass"], r["thermal"] == "hot", 1.) for r in first
                 if not r["entry_passed"] or not r["exit"]["passed"]]
        fallback = list(pool.map(run_trial, retry))
    valid = [r for r in [*first, *fallback] if r["entry_passed"]]
    entry_corners = {(r["mass"], r["thermal"]) for r in valid}
    exit_corners = {(r["mass"], r["thermal"]) for r in valid if r["exit"]["passed"]}
    write_json(OUT / "report.json", dict(stand_manifest_sha=digest(STAND), common_step_manifest_sha=digest(STEP),
                                        short_blend=first, fallback=fallback,
                                        flat_entry_passes=len(entry_corners),
                                        flat_exit_passes=len(exit_corners)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--revised-exit", action="store_true")
    modes.add_argument("--feedback-exit", action="store_true")
    args = parser.parse_args()
    main(args.revised_exit, args.feedback_exit)
