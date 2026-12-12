"""Fixed, separate CPU replays for experimental phase-conditioned gait actors."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace, flight_episodes, score_run, score_safety, score_stop, score_tracking
from .gait_landing_recovery import first_safety_fault
from .gait_pace_probe import contacts
from .gait_rhythm import ACTOR_DIM, CMD, gait_hz, terrain_starts
from .gait_retarget import feet
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from .policy import COMMAND_DIM, HISTORY
from .terrain import load_terrain_model, surface_geom_ids, terrain_identity


@lru_cache(maxsize=2)
def session(actor):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    result = ort.InferenceSession(str(actor), sess_options=options, providers=["CPUExecutionProvider"])
    if [item.name for item in result.get_inputs()] != ["obs"]:
        raise ValueError("Expected the phase-conditioned observation entry")
    return result


class RhythmActor:
    def __init__(self, model, spec, phase):
        self.model = model
        self.spec = spec
        self.phase = phase
        self.history = None
        self.previous = np.zeros(18, np.float32)

    def command(self, world, speed):
        s, d = self.spec, world.data
        w, x, y, z = d.qpos[3:7]
        gravity = np.array([2.*(w*y-x*z), -2.*(w*x+y*z), 2.*(x*x+y*y)-1.])
        frame = np.r_[gravity, d.qvel[3:6], d.qpos[s.qpos_adr] - s.neutral,
                      d.qvel[s.qvel_adr], self.previous].astype(np.float32)
        if self.history is None:
            self.history = np.tile(frame, (HISTORY, 1))
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        vector = np.zeros(COMMAND_DIM, np.float32)
        vector[CMD["velocity"] if speed else CMD["stand"]] = 1.
        vector[CMD["body_vx"]] = speed
        phase = np.zeros(2, np.float32)
        if speed:
            phase[:] = np.sin(self.phase), np.cos(self.phase)
            self.phase = (self.phase + 2.*np.pi*POLICY_DT*gait_hz(speed)) % (2.*np.pi)
        observed = np.r_[self.history.ravel(), vector, phase].astype(np.float32)
        if observed.shape != (ACTOR_DIM,):
            raise RuntimeError("Unexpected phase-conditioned observation length")
        targets, = self.model.run(["targets"], {"obs": observed[None]})
        if targets.shape != (1, 18) or not np.isfinite(targets).all():
            raise RuntimeError("Expected finite 18-channel output")
        target = targets[0].astype(np.float64)
        lower, upper = s.command_ranges.T
        target = np.clip(target, lower, upper)
        offset = target - s.neutral
        width = np.maximum(np.where(offset < 0., s.neutral - lower, upper - s.neutral), 1.e-8)
        self.previous = np.clip(offset / width, -1., 1.).astype(np.float32)
        return target


def run(actor_path, scene, mass, hot, speed, mirror, out, motion_s=5.):
    model = load_terrain_model(mass, scene)
    world = NativeWorld(mass, hot, model=model)
    initial = world.spec.stand.copy()
    initial[:3] += terrain_starts([(mass, hot, scene)])[0]
    initial_speed = world.data.qvel.copy()
    world.reset(qpos=initial, qvel=initial_speed)
    runtime = RhythmActor(session(actor_path), world.spec, np.pi if mirror else 0.)
    trace = RawTrace(world)
    foot_positions = []
    actual_rough_load = []
    actions = []
    rough_geoms = surface_geom_ids(model) - {model.geom("ground").id}
    normal = np.zeros(6)

    def measure(w, before, record):
        trace(w, before, record)
        positions, _ = feet(trace.scratch, trace.sites)
        foot_positions.append(positions)
        count = 0
        for i, contact in enumerate(w.data.contact):
            for a, b in (contact.geom, contact.geom[::-1]):
                if a in rough_geoms and model.geom_bodyid[b] in trace.feet:
                    mujoco.mj_contactForce(model, w.data, i, normal)
                    count += normal[0] > 1.
        actual_rough_load.append(count)

    onset = 1.
    stop = onset + motion_s
    for tick in range(round((stop + 4.2) / POLICY_DT)):
        t = tick * POLICY_DT
        action = runtime.command(world, speed if onset <= t < stop else 0.)
        actions.append(action)
        world.step(action, measure)
        # Preserve the entire first invalid tick to show the exact first failure.
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-4:]
        if first_safety_fault(recent, world.spec) is not None:
            break

    samples = trace.arrays()
    fault = first_safety_fault(trace, world.spec)
    safety = score_safety(trace, world.spec)
    times = samples["time"]
    n = len(times) if fault is None else round(fault["solved_time_s"] / PHYSICS_DT) - 1
    foot_positions = np.asarray(foot_positions)
    landings = [e for e in contacts(samples, foot_positions, n)
                if onset <= e["pre_solve_touchdown_s"] < stop
                and e["site_forward_unload_to_touchdown_mm"] > 5.]
    alternating = sum(i == 0 or event["foot"] != landings[i-1]["foot"]
                      for i, event in enumerate(landings))
    use = np.flatnonzero((times >= onset + .5 - 1.e-8) & (times < stop) & (np.arange(len(times)) < n))
    speed_estimate = (float((samples["com"][use[-1], 0] - samples["com"][use[0], 0])
                            / (times[use[-1]] - times[use[0]])) if len(use) > 1 else None)
    path = out / "trace.npz"
    write_npz(path, **samples, targets=np.array(actions), sole_position=foot_positions,
              rough_loaded_contacts=np.array(actual_rough_load), initial_qpos=initial)
    full_score = None
    if motion_s >= 60.:
        if speed >= .7:
            full_score = score_run(samples, speed=speed, onset=onset, min_duration=motion_s)
        elif times[-1] >= stop - PHYSICS_DT * 1.01:
            motion = (times >= onset - 1.e-8) & (times < stop - 1.e-8)
            full_score = score_tracking({k: v[motion] for k, v in samples.items()}, (speed, 0.))
        else:
            full_score = {"pass": False, "reason": "incomplete actual motion window"}
    return {"scene": terrain_identity(mass, scene, model), "mass": mass, "hot": hot, "speed": speed,
            "mirror": mirror, "first_fault": fault, "safety": safety, "duration_s": len(actions)*POLICY_DT,
            "steady_forward_speed_m_s": speed_estimate, "safe_alternating_forward_landings": alternating,
            "landings": landings, "stop": score_stop(samples, stop), "full_speed_score": full_score,
            "flight": flight_episodes(samples, onset, max(onset, min(stop, n * PHYSICS_DT))),
            "physics_samples_with_rough_support": int(np.count_nonzero(actual_rough_load)),
            "trace": str(path), "trace_sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, choices=(.12, .18, .24, .30, .4, .7), default=.18)
    parser.add_argument("--duration", type=float, default=5., help="Command duration; use 60 seconds for the pace gate")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration < 1. or abs(round(args.duration / POLICY_DT)
            - args.duration / POLICY_DT) > 1.e-8:
        parser.error("Duration must be at least one second and aligned to policy ticks")
    results = []
    for index, (mass, hot) in enumerate(product(("light", "heavy"), (False, True))):
        scene = f"heldout-{'mild' if index % 2 else 'moderate'}-{index + 4}"
        for id in ("flat", scene):
            name = f"{mass}_{'hot' if hot else 'cold'}_{id}"
            result = run(args.actor, id, mass, hot, args.speed, index % 2 == 1, args.output / name, args.duration)
            write_json(args.output / name / "report.json", result)
            results.append(result)
            print(f"{name} safe={result['safety']['pass']} v={result['steady_forward_speed_m_s']} "
                  f"alternate={result['safe_alternating_forward_landings']}", flush=True)
    write_json(args.output / "summary.json", {"scope": "Development diagnostic, 8 starts",
              "requested_motion_duration_s": args.duration,
              "actor_sha256": digest(args.actor), "cases": results})


if __name__ == "__main__":
    main()
