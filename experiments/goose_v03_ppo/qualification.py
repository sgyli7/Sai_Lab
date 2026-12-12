"""Fixed-seed native CPU qualification for each core Goose R3 motion."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import math
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .evaluate import (DT, RawTrace, flight_episodes, make_starts, reliability,
                       score_run, score_safety, score_stop)
from .plant import NativeWorld, POLICY_DT, XML_SHA, digest, write_json, write_npz
from .policy import COMMAND_NAMES, OBS_DIM
from .teacher import FoldEvidence, commands as fold_commands, fold_targets

TASKS = ("stand", "walk", "run", "squat")
CORNERS = tuple((m, hot) for m in ("light", "heavy") for hot in (False, True))
UPPER = ("neck_yaw", "neck_pitch", "neck_mid_pitch", "head_pitch", "head_roll", "beak")
UPPER_AMPLITUDE = (.20, .12, .10, .14, .10, .30)
CMD = {name: i for i, name in enumerate(COMMAND_NAMES)}
TARGET = .70
PREDECESSOR = .7241
PULSE_DURATION = .1


@dataclass(frozen=True)
class Phase:
    name: str
    duration: float
    velocity: tuple[float, float, float] = (0., 0., 0.)
    behavior: str = "stand"


@dataclass(frozen=True)
class Trial:
    task: str
    mass: str
    hot: bool
    split: str
    index: int
    cohort: str = "corner"

    @property
    def id(self):
        return f"{self.cohort}_{self.mass}_{'hot' if self.hot else 'cold'}_{self.index:02d}"


def trial_plan(task, split):
    base = [Trial(task, mass, hot, split, i) for mass, hot in CORNERS for i in range(20)]
    if task == "run" and split == "heldout":
        base.extend(Trial(task, "light", False, split, i, "predecessor") for i in range(8))
    return base


def program(task, cohort):
    stop = Phase("controlled_stop", 4.)
    if task == "run":
        return (Phase("run_60s", 60., (TARGET, 0., 0.), "velocity"), stop)
    if task == "squat":
        return (Phase("squat_rise", 11., behavior="squat"),)
    if task == "stand":
        return (Phase("stand_60s", 60.), Phase("upper_six", 8., behavior="upper"),
                Phase("stand_pulse", 5., behavior="pulse"))
    walk = [
        Phase("forward_60s", 60., (.4, 0., 0.), "velocity"), stop,
        Phase("backward", 6., (-.2, 0., 0.), "velocity"),
    ]
    for side, sign in (("positive", 1), ("negative", -1)):
        for name, velocity in (("lateral", (0., .2*sign, 0.)),
                               ("turn", (0., 0., .6*sign)),
                               ("arc", (.4, 0., .6*sign))):
            walk.append(Phase(f"{name}_{side}", 6., velocity, "velocity"))
    walk.extend((Phase("walk_pulse", 5., (.4, 0., 0.), "pulse"), Phase("final_stop", 4.)))
    return tuple(walk)


def command(phase, t):
    if phase.behavior == "squat":
        return fold_commands(np.array([t - .8]))[0]
    vector = np.zeros(len(COMMAND_NAMES), np.float32)
    if phase.velocity != (0., 0., 0.):
        vector[CMD["velocity"]] = 1.
        vector[CMD["body_vx"]:CMD["body_yaw_rate"] + 1] = phase.velocity
    else:
        vector[CMD["stand"]] = 1.
    if phase.behavior == "upper":
        wave = np.sin(2 * np.pi * t / 4.)
        for name, amplitude in zip(UPPER, UPPER_AMPLITUDE):
            vector[CMD[name]] = -.35 + amplitude * wave if name == "beak" else amplitude * wave
    return vector


def yaw(q):
    w, x, y, z = np.asarray(q)[..., 3:7].T
    return np.arctan2(2*(w*z + x*y), 1-2*(y*y + z*z))


def elapsed_window(a, onset, duration):
    t = a["time"]
    if len(t) < 2 or t[0] > onset + 1e-8 or t[-1] < onset + duration - DT - 1e-8:
        return None
    return (t >= onset - 1e-8) & (t < onset + duration - 1e-8)


def walking_contacts(a, onset, duration, steady_start, direction):
    """Require measured unload, swing, placement and weight transfer on both feet."""
    if not all(key in a for key in ("foot_force", "clearance", "sole_position")):
        return {"pass":False,"reason":"missing solved foot contact or geometry evidence"}
    t, load, clearance, p = (np.asarray(a[key]) for key in ("time","foot_force","clearance","sole_position"))
    if (load.shape != (len(t),2) or clearance.shape != (len(t),2) or p.shape != (len(t),2,3)
            or not all(np.isfinite(values).all() for values in (t,load,clearance,p))
            or not np.allclose(np.diff(t),DT,rtol=0.,atol=1.e-8)):
        return {"pass":False,"reason":"invalid 5 ms foot evidence"}
    first = int(np.searchsorted(t,onset-1.e-8))
    end = int(np.searchsorted(t,onset+duration-1.e-8))
    events = []
    for side in (0,1):
        opposite = 1-side
        swing = (load[first:end,side]<.5) & (clearance[first:end,side]>.005) & (load[first:end,opposite]>10.)
        edges = np.flatnonzero(np.diff(np.r_[False,swing,False]))
        after_previous_landing = first
        for off, down in edges.reshape(-1,2)+first:
            if down-off<4 or off<after_previous_landing:
                continue
            near = min(down+round(.12/DT),end)
            actual = np.flatnonzero(load[down:near,side]>5.)
            if not len(actual):
                continue
            landing = down+int(actual[0])
            after_previous_landing = landing+1
            if t[landing]<steady_start-1.e-8:
                continue
            displacement = p[landing,side,:2]-p[off,side,:2]
            unit = direction[landing]
            advance = displacement@unit if np.any(unit) else np.linalg.norm(displacement)
            catch = min(end,landing+round(.20/DT))
            taking_weight = (load[landing:catch,side]>10.) & (load[landing:catch,side]>load[landing:catch,opposite])
            if advance>.005 and np.any(np.convolve(taking_weight.astype(int),np.ones(4,dtype=int),mode="valid")>=4):
                events.append({"foot":("left","right")[side],"touchdown_s":float(t[landing]+DT),
                               "advance_mm":float(1000.*advance)})
    events.sort(key=lambda item:item["touchdown_s"])
    windows = []
    for start in np.arange(steady_start,onset+duration-1.e-8,6.):
        stop = min(float(start)+6.,onset+duration)
        if stop-start<2.-1.e-8:
            continue
        sides = sorted({event["foot"] for event in events if start-1.e-8 <= event["touchdown_s"] < stop-1.e-8})
        windows.append({"start_s":float(start),"end_s":stop,"feet_transferred":sides})
    return {"pass":bool(windows and all(len(window["feet_transferred"])==2 for window in windows)),
            "events":events,"windows":windows}


def tracking(a, onset, duration, velocity, *, settle=2., require_steps=True):
    use = elapsed_window(a, onset, duration)
    if use is None:
        return {"pass": False, "reason": "incomplete command phase"}
    ids = np.flatnonzero(use & (a["time"] >= onset + settle - 1.e-8))
    if len(ids) < 2:
        return {"pass": False, "reason": "missing steady samples"}
    heading = np.unwrap(yaw(a["pre_qpos"]))
    dt = np.diff(a["time"][ids])
    mid = (heading[ids[1:]] + heading[ids[:-1]]) / 2.
    world = np.diff(a["com"][ids, :2], axis=0)
    body = np.column_stack((np.cos(mid)*world[:, 0] + np.sin(mid)*world[:, 1],
                           -np.sin(mid)*world[:, 0] + np.cos(mid)*world[:, 1]))
    linear = body.sum(axis=0) / dt.sum()
    angular = (heading[ids[-1]] - heading[ids[0]]) / dt.sum()
    start = int(np.flatnonzero(use)[0])
    expected = heading[start] + velocity[2] * (a["time"] - onset)
    command_mid = (expected[ids[1:]] + expected[ids[:-1]]) / 2.
    command_xy = np.column_stack((np.cos(command_mid)*world[:,0] + np.sin(command_mid)*world[:,1],
                                  -np.sin(command_mid)*world[:,0] + np.cos(command_mid)*world[:,1])).sum(axis=0)/dt.sum()
    xy_error = float(np.linalg.norm(command_xy - velocity[:2]))
    yaw_error = abs(float(angular - velocity[2]))
    support = bool((a["foot_force"][ids].max(axis=1) > .5).all())
    roll_pitch = a["pre_qpos"][ids,4:6]
    tilt = np.rad2deg(np.arccos(np.clip(1.-2.*np.square(roll_pitch).sum(1),-1.,1.)))
    expected_yaw_error = np.rad2deg((heading[ids]-expected[ids]+np.pi)%(2.*np.pi)-np.pi)
    gait = None
    if require_steps and any(velocity):
        vx,vy = velocity[:2]
        direction = np.column_stack((np.cos(expected)*vx-np.sin(expected)*vy,
                                     np.sin(expected)*vx+np.cos(expected)*vy)) / max(1.e-9,math.hypot(vx,vy))
        gait = walking_contacts(a,onset,duration,onset+settle,direction)
    return {"pass": xy_error <= .05 and yaw_error <= .10 and support and (gait is None or gait["pass"]),
            "steady_body_xy_m_s": linear.tolist(), "steady_yaw_rad_s": float(angular),
            "steady_command_frame_xy_m_s":command_xy.tolist(),"linear_error_m_s": xy_error,"angular_error_rad_s": yaw_error,
            "continuous_foot_support":support,"peak_torso_tilt_deg":float(tilt.max()),
            "peak_command_heading_error_deg":float(np.abs(expected_yaw_error).max()),"walking_support":gait}


def stationary(a, onset, duration, settle=2.):
    use = elapsed_window(a, onset, duration)
    if use is None:
        return {"pass": False, "reason": "incomplete stable window"}
    use &= a["time"] >= onset + settle - 1e-8
    q = a["pre_qpos"][use]
    xy = a["com"][use, :2]
    up = float((1.-2.*(q[:, 4]**2+q[:, 5]**2)).min())
    drift = float(np.linalg.norm(xy - xy[0], axis=1).max())
    support = bool((a["foot_force"][use].min(axis=1) > .5).all())
    return {"pass": up >= .99 and drift <= .015 and support, "min_upright": up,
            "drift_m": drift, "bilateral_support": support}


def upper_score(a, onset, phase, spec):
    result = stationary(a, onset, phase.duration, settle=0.)
    use = elapsed_window(a, onset, phase.duration)
    if use is None:
        return result
    t = a["time"][use] - onset
    target = np.stack([command(phase, x) for x in t])
    errors = {}
    for channel in UPPER:
        idx = spec.names.index("beak_input_rotor" if channel == "beak" else channel)
        actual = a["pre_qpos"][use, spec.qpos_adr[idx]]
        expected = target[:, CMD[channel]]
        errors[channel] = float(np.sqrt(np.mean((actual - expected)**2)))
    result["axis_rms_error_rad"] = errors
    result["pass"] &= all(err <= .5 * amp for err, amp in zip(errors.values(), UPPER_AMPLITUDE))
    return result


def pulse_score(a, onset, phase, pulse_count):
    pulse_end = onset + 2. + PULSE_DURATION
    for delay in np.arange(0., 2. + POLICY_DT / 2, POLICY_DT):
        start = pulse_end + float(delay)
        score = (tracking(a, start, .5, phase.velocity, settle=0., require_steps=False) if any(phase.velocity)
                 else stationary(a, start, .5, settle=0.))
        if score["pass"] and pulse_count == 20:
            return {"pass": True, "recovery_s": float(delay), "pulse_substeps": pulse_count, **score}
    return {"pass": False, "pulse_substeps": pulse_count, "reason": "no recovered half-second within 2s"}


@lru_cache(maxsize=1)
def onnx_session(path, expected_sha):
    import onnxruntime as ort
    model = path.read_bytes()
    if sha256(model).hexdigest() != expected_sha:
        raise ValueError("Actor changed during the evaluation")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    if [v.name for v in session.get_inputs()] != ["obs"] or [v.name for v in session.get_outputs()] != ["targets"]:
        raise ValueError("Unexpected R3 actor ABI")
    return session


class Actor:
    def __init__(self, world, path, sha):
        self.world = world
        self.session = onnx_session(path, sha)
        self.prev = np.zeros(18, np.float32)
        self.history = None

    def __call__(self, cmd):
        data, spec = self.world.data, self.world.spec
        _, x, y, z = data.qpos[3:7].astype(np.float32)
        w = np.float32(data.qpos[3])
        gravity = np.array([2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1], np.float32)
        frame = np.concatenate((gravity, data.qvel[3:6], data.qpos[spec.qpos_adr] - spec.neutral,
                                data.qvel[spec.qvel_adr], self.prev)).astype(np.float32)
        if self.history is None:
            self.history = np.tile(frame, (4, 1))
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        obs = np.concatenate((self.history.ravel(), cmd))[None, :]
        if obs.shape != (1, OBS_DIM):
            raise RuntimeError("Invalid observation size")
        targets, = self.session.run(["targets"], {"obs": obs})
        if targets.shape != (1, 18) or not np.isfinite(targets).all():
            raise ValueError("Actor did not return a finite 18-axis target")
        targets = targets[0]
        lo, hi = spec.command_ranges.astype(np.float32).T
        neutral = spec.neutral.astype(np.float32)
        offset = targets - neutral
        self.prev = np.clip(offset / np.maximum(np.where(offset < 0, neutral-lo, hi-neutral), 1e-8), -1., 1.)
        return targets


def initial(world, trial):
    split = "development" if trial.split == "dev" else "heldout"
    index = trial.index + (20 if trial.cohort == "predecessor" else 0)
    starts = make_starts(world.spec, count=index+1, split=split)
    return starts[-1]["id"], starts[-1]["qpos"]


def trial_run(args):
    trial, actor_path, sha, out, teacher_source = args
    world = NativeWorld(trial.mass, trial.hot)
    seed_id, starting = initial(world, trial)
    world.reset(qpos=starting)
    actor = Actor(world, actor_path, sha) if actor_path is not None else None
    instructor = fold_targets(world, teacher_source)[1] if teacher_source is not None else None
    fold = FoldEvidence(world) if trial.task == "squat" else None
    trace = RawTrace(world)
    phases = program(trial.task, trial.cohort)
    starts, pulses, command_rows, soles = [], {}, [], []
    begin_tick = 0
    error = None
    terminal = None
    width = float(np.linalg.norm(world.data.site_xpos[trace.sites[0], :2] -
                                 world.data.site_xpos[trace.sites[1], :2]))
    force = np.zeros_like(world.data.xfrc_applied)
    def observe(plant, qpos, record):
        trace(plant, qpos, record)
        if trial.task == "walk":
            soles.append(trace.scratch.site_xpos[trace.sites].copy())
        if fold is not None:
            fold(plant, qpos, record)

    try:
        for phase in phases:
            onset = begin_tick * POLICY_DT
            starts.append((phase, onset))
            turns = round(phase.duration / POLICY_DT)
            f = 0
            for tick in range(turns):
                t = tick * POLICY_DT
                cmd = command(phase, t)
                targets = (actor(cmd) if actor is not None else instructor[tick] if instructor is not None
                           else world.spec.neutral)
                command_rows.append(np.r_[onset+t, cmd, targets])
                disturbance = None
                if phase.behavior == "pulse" and 100 <= tick < 105:
                    if f == 0:
                        heading = float(yaw(world.data.qpos))
                        lateral = np.array([-math.sin(heading), math.cos(heading)])
                        sign = -1 if trial.index % 2 else 1
                        force[trace.torso, :2] = sign * .10 * world.spec.mass * abs(world.model.opt.gravity[2]) * lateral
                    disturbance = force
                    f += 4
                world.step(targets, observer=observe, wrench=disturbance)
                # The full interval requires no harmful ground contact. Once
                # any solve violates it the attempt cannot recover to a pass.
                if any(row["forbidden_force"] > .5 for row in trace.rows[-4:]):
                    terminal = "forbidden ground force exceeded 0.5 N"
                    break
                if phase.name == "run_60s" and tick == round(8.10 / POLICY_DT):
                    channel = ("time", "foot_force", "clearance", "forbidden_force", "self_penetration")
                    early = {name: np.asarray([row[name] for row in trace.rows]) for name in channel}
                    if len(flight_episodes(early, onset+2., onset+8.)) < 3:
                        terminal = "first six-second gait window closed without three alternating flights"
                        break
            pulses[phase.name] = f
            if terminal:
                break
            begin_tick += turns
    except (ValueError, RuntimeError, AssertionError, FloatingPointError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    requested = sum(p.duration for p in phases)
    seconds = float(world.data.time)
    report = {
        **asdict(trial), "id": trial.id, "seed_id": seed_id, "actor_sha256": sha,
        "policy_source": "onnx" if actor else "fold_teacher" if instructor is not None else "neutral",
        "teacher_source_sha256": digest(teacher_source) if teacher_source is not None else None,
        "robot_sha256": XML_SHA[trial.mass], "initial_qpos": starting.tolist(),
        "initial_qvel": [0.] * world.model.nv, "initial_stance_width_m": width,
        "final_qpos": world.data.qpos.tolist(), "final_qvel": world.data.qvel.tolist(),
        "requested_s": requested, "physics_s": seconds, "samples": len(trace.rows),
        "terminal_failure": terminal, "rollout_error": error, "checks": {},
        "planned_phases": [asdict(phase) for phase in phases], "pulse_substeps": pulses,
    }
    if trace.rows:
        a = trace.arrays()
        if soles:
            a["sole_position"] = np.asarray(soles)
        checks = {"safety": score_safety(trace, world.spec)}
        for phase, onset in starts:
            if phase.name == "run_60s":
                check = score_run(a, speed=TARGET, onset=onset)
            elif phase.name.endswith("stop"):
                check = score_stop(a, onset)
            elif phase.behavior == "upper":
                check = upper_score(a, onset, phase, world.spec)
            elif phase.behavior == "pulse":
                check = pulse_score(a, onset, phase, pulses.get(phase.name, 0))
            elif phase.behavior == "velocity":
                check = tracking(a, onset, phase.duration, phase.velocity)
            elif phase.behavior == "squat":
                if len(fold.rows) != 2200:
                    check = {"pass": False, "reason": "incomplete squat, hold and rise"}
                else:
                    rows, check = fold.summarize(np.array([-.8]), 2200)
                    local_yaw = np.rad2deg(rows[1080:1480, 11])
                    plus, minus = np.flatnonzero(local_yaw >= 14.5), np.flatnonzero(local_yaw <= -14.5)
                    check["positive_then_negative_yaw"] = bool(len(plus) and len(minus) and plus[0] < minus[-1])
                    check["pass"] &= check["positive_then_negative_yaw"]
            else:
                check = stationary(a, onset, phase.duration)
            checks[phase.name] = check
        report["checks"] = checks
        if trial.index in (0, 19):
            drive_evidence = {"drive_actual_joint_torque", "drive_positive_joint_power",
                              "drive_thermal", "drive_available_peak"}
            arrays = {name: value for name, value in a.items()
                      if not name.startswith("drive_") or name in drive_evidence}
            arrays["command_target"] = np.asarray(command_rows)
            arrays["applied_pulse_force_world_n"] = force[trace.torso, :3]
            if fold is not None:
                arrays["fold_evidence"] = np.asarray(fold.rows)
            file = out / (trial.id + ".npz")
            write_npz(file, **arrays)
            report["trace"] = file.name
            report["trace_sha256"] = digest(file)
    for phase in phases:
        report["checks"].setdefault(phase.name, {"pass": False, "reason": "phase not reached"})
    complete = abs(seconds-requested) <= 1e-8 and len(trace.rows) == round(requested/DT)
    result = complete and error is None and terminal is None and all(c["pass"] for c in report["checks"].values())
    report["physical_pass"] = bool(result)
    report["pass"] = actor is not None and trial.split == "heldout" and bool(result)
    write_json(out / (trial.id + ".json"), report)
    print(f"{trial.id} {'PASS' if report['pass'] else 'FAIL'} {seconds:.2f}/{requested:.2f}s", flush=True)
    return report


def execute(task, split, out, actor_path=None, workers=1, teacher_source=None):
    out.mkdir(parents=True, exist_ok=False)
    plan = trial_plan(task, split)
    sha = digest(actor_path) if actor_path is not None else None
    write_json(out / "plan.json", {"task": task, "split": split, "actor_sha256": sha,
                                  "teacher_source": str(teacher_source) if teacher_source is not None else None,
                                  "teacher_sha256": digest(teacher_source) if teacher_source is not None else None,
                                  "command_names": list(COMMAND_NAMES), "command_period_s": POLICY_DT,
                                  "physics_period_s": DT,
                                  "protocol_sha256": digest(Path(__file__)),
                                  "trials": [{**asdict(trial), "id": trial.id} for trial in plan]})
    jobs = [(trial, actor_path, sha, out, teacher_source) for trial in plan]
    if workers == 1:
        reports = [trial_run(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            reports = list(pool.map(trial_run, jobs))
    corners = []
    for mass, hot in CORNERS:
        results = [r for r in reports if r["cohort"] == "corner" and r["mass"] == mass and r["hot"] == hot]
        checked = reliability([{"pass": r["pass"], "id": r["id"]} for r in results])
        corners.append({"mass": mass, "hot": hot,
                        "physical_passed": sum(r["physical_pass"] for r in results), **checked})
    predecessor = [r for r in reports if r["cohort"] == "predecessor"]
    parity = None
    if predecessor:
        speeds = [r["checks"]["run_60s"].get("speed_m_s") for r in predecessor]
        mean_speed = float(np.mean(speeds)) if all(v is not None for v in speeds) else None
        parity = {"pass":len(predecessor)==8 and all(r["pass"] for r in predecessor)
                         and mean_speed is not None and mean_speed>=PREDECESSOR,
                  "passed":sum(r["pass"] for r in predecessor),"mean_fixed_heading_m_s":mean_speed,
                  "required_mean_m_s":PREDECESSOR,"attempts":[r["id"] for r in predecessor]}
    summary = {"pass": all(c["pass"] for c in corners) and (parity is None or parity["pass"]),
               "actor_sha256": sha, "split": split, "task": task, "corners": corners,
               "predecessor": parity, "requested_trials": len(plan), "recorded_trials": len(reports)}
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--teacher", type=Path, help="Optional original fold trajectory for squat diagnostics")
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    args = parser.parse_args()
    if args.teacher is not None and (args.task != "squat" or args.actor is not None):
        parser.error("--teacher is only for squat diagnostics without --actor")
    summary = execute(args.task, args.split, args.out, args.actor, args.workers, args.teacher)
    print(f"Recorded {summary['recorded_trials']} trials in {args.out}", flush=True)


if __name__ == "__main__":
    main()
