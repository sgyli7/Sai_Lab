"""Solve and recheck a complete native two-step return, starting from recorded motion."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_orbit_dynamics import linearize, state_error
from .gait_pace_probe import contacts
from .gait_retarget import feet
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


SOURCE = OUTPUT / "gait_speed_gap_round2/bilateral_placement/paired_tempo/repeat/loaded_ankle/following_pair/selected.npz"
DESTINATION = OUTPUT / "gait_orbit_round3" / "two_step_return"
AXES = np.arange(6, 18)
ACTION_SCALE = np.full(len(AXES), .12)
STATE_SCALE = np.r_[[.07, .07, .045, .18, .18, .23], np.full(20, .18),
                    [.27, .27, .24, .95, .95, 1.20], np.full(20, 2.6)]
WRAP_FIELDS = ("pre_qpos", "qpos", "qvel", "foot_force", "actuator_force", "clearance")


def fixed_heading(qpos):
    w, x, y, z = qpos[3:7]
    vector = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)])
    return vector / np.linalg.norm(vector)


class Orbit:
    def __init__(self, entry, duration, speed):
        first = round(entry / POLICY_DT)
        count = round(duration / POLICY_DT)
        last = first + count
        if abs(first * POLICY_DT - entry) > 1.e-8 or abs(count * POLICY_DT - duration) > 1.e-8:
            raise ValueError("Entry and period must be on actual 20 ms boundaries")
        self.world = world = NativeWorld()
        self.entry = entry
        self.duration = duration
        self.speed = speed
        with np.load(SOURCE, allow_pickle=False) as source:
            if not 0 < first < last <= len(source["targets"]):
                raise ValueError("Trial window is outside the source action tape")
            self.prefix = source["targets"][:first].copy()
            self.feedforward = source["targets"][first:last].copy()
            stop = last * SUBSTEPS
            expected = {name: source[name][:stop].copy() for name in WRAP_FIELDS}
        prefix_trace, _ = replay(world, self.prefix)
        if not score_safety(prefix_trace, world.spec)["pass"]:
            raise RuntimeError("Source entry does not have a native safe prefix")
        self.seed = world.snapshot()
        self.initial_qpos = world.data.qpos.copy()
        self.initial_qvel = world.data.qvel.copy()
        self.heading = fixed_heading(self.initial_qpos)
        self.displacement = duration * speed * self.heading
        self.goal_qpos = self.initial_qpos.copy()
        self.goal_qpos[:2] += self.displacement
        self.lo, self.hi = world.spec.command_ranges.T
        self.scratch = mj.MjData(world.model)
        self.torso = world.model.body("torso").id
        self.origin = self.center()
        trajectory = self.rollout(self.feedforward)
        prefix_data, base_data = prefix_trace.arrays(), trajectory["trace"].arrays()
        exact = {name: np.array_equal(np.concatenate((prefix_data[name], base_data[name])), expected[name])
                 for name in WRAP_FIELDS}
        if not all(exact.values()) or not trajectory["safe"]:
            raise RuntimeError(f"Exact native source check failed: {exact}")
        self.reference_qpos = trajectory["qpos"].copy()
        self.reference_qvel = trajectory["qvel"].copy()
        self.base_sides = tuple(event["foot"] for event in trajectory["primary"])
        if len(self.base_sides) != 2 or len(set(self.base_sides)) != 2:
            raise RuntimeError(f"Source period lacks an observed pair of opposite touchdowns: {self.base_sides}")
        self.base = trajectory

    def center(self):
        self.scratch.qpos[:] = self.world.data.qpos
        mj.mj_kinematics(self.world.model, self.scratch)
        mj.mj_comPos(self.world.model, self.scratch)
        return self.scratch.subtree_com[self.torso].copy()

    def state(self, qpos, qvel, reference_qpos, reference_qvel):
        return state_error(self.world.model, qpos, qvel, reference_qpos, reference_qvel) / STATE_SCALE

    def rollout(self, commands, gains=None, nominal=None, correction=None, alpha=0., cycles=1,
                anchor_translation=False):
        w = self.world
        w.restore(self.seed)
        trace = RawTrace(w)
        pose = [w.data.qpos.copy()]
        velocity = [w.data.qvel.copy()]
        positions, targets, snapshots = [], [], []
        fault = None
        native_ticks = len(commands)
        reference_shift = np.zeros(2)

        def observe(world, before, record):
            trace(world, before, record)
            soles, _ = feet(trace.scratch, trace.sites)
            positions.append(soles)

        for k in range(native_ticks * cycles):
            cycle, i = divmod(k, native_ticks)
            target = commands[i].copy()
            if gains is not None:
                if i == 0:
                    reference_shift = (w.data.qpos[:2] - nominal["qpos"][0, :2]
                                       if anchor_translation else cycle * self.displacement)
                reference = nominal["qpos"][i].copy()
                reference[:2] += reference_shift
                delta = self.state(w.data.qpos, w.data.qvel, reference, nominal["qvel"][i])
                delta_u = gains[i] @ delta
                if correction is not None:
                    delta_u += alpha * correction[i]
                target[AXES] += ACTION_SCALE * np.clip(delta_u, -1.25, 1.25)
            target = np.clip(target, self.lo, self.hi)
            if cycles == 1:
                snapshots.append(w.snapshot())
            w.step(target, observe)
            targets.append(target)
            pose.append(w.data.qpos.copy())
            velocity.append(w.data.qvel.copy())
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-SUBSTEPS:]
            fault = first_safety_fault(recent, w.spec)
            if fault:
                break
        arrays = trace.arrays()
        safety = score_safety(trace, w.spec)
        duration = len(targets) * POLICY_DT
        tcount = len(trace.rows) if fault is None else round((fault["solved_time_s"] - self.entry) / PHYSICS_DT) - 1
        soles = np.array(positions)
        projected = soles.copy()
        projected[:, :, 0] = soles[:, :, :2] @ self.heading
        events = contacts(arrays, projected, tcount)
        primary = []
        for event in events:
            if event["site_forward_unload_to_touchdown_mm"] <= 5.:
                continue
            if not primary or primary[-1]["foot"] != event["foot"]:
                primary.append(event)
            elif event["supported_clear_s"] > primary[-1]["supported_clear_s"]:
                primary[-1] = event
        displacement = (self.center() - self.origin)[:2]
        progress = float(displacement @ self.heading)
        drift = float(displacement @ np.array([-self.heading[1], self.heading[0]]))
        return dict(qpos=np.asarray(pose), qvel=np.asarray(velocity), targets=np.asarray(targets),
                    snapshots=snapshots, trace=trace, soles=soles, safe=safety["pass"],
                    safety=safety, fault=fault, primary=primary, progression_m=progress, lateral_m=drift,
                    speed_m_s=progress / duration, duration_s=duration,
                    completed=bool(safety["pass"] and len(targets) == native_ticks * cycles))

    def admission(self, trajectory):
        return trajectory["completed"] and tuple(row["foot"] for row in trajectory["primary"]) == self.base_sides

    def wrap_error(self, trajectory):
        return self.state(trajectory["qpos"][-1], trajectory["qvel"][-1], self.goal_qpos, self.initial_qvel)

    def cost(self, trajectory):
        if not self.admission(trajectory):
            return float("inf")
        terminal = self.wrap_error(trajectory)
        stages = [self.state(q, v, qr, vr) for q,v,qr,vr in
                  zip(trajectory["qpos"][:-1], trajectory["qvel"][:-1],
                      self.reference_qpos[:-1], self.reference_qvel[:-1], strict=True)]
        action = (trajectory["targets"][:, AXES] - self.feedforward[:, AXES]) / ACTION_SCALE
        return float(.5 * (terminal @ terminal + .012 * np.square(stages).sum() + .045 * np.square(action).sum()))

    def backward(self, nominal, matrices, damping):
        n = len(self.feedforward)
        identity = np.eye(len(STATE_SCALE))
        reg = np.eye(len(AXES))
        value_gradient = self.wrap_error(nominal)
        value_matrix = identity.copy()
        kff = np.empty((n, len(AXES)))
        gains = np.empty((n, len(AXES), len(STATE_SCALE)))
        for i in reversed(range(n)):
            a, b, _ = matrices[i]
            e = self.state(nominal["qpos"][i], nominal["qvel"][i], self.reference_qpos[i], self.reference_qvel[i])
            u = (nominal["targets"][i, AXES] - self.feedforward[i, AXES]) / ACTION_SCALE
            qx = .012 * e + a.T @ value_gradient
            qu = .045 * u + b.T @ value_gradient
            qxx = .012 * identity + a.T @ value_matrix @ a
            qxu = a.T @ value_matrix @ b
            quu = (.045 + damping) * reg + b.T @ value_matrix @ b
            gains[i] = -np.linalg.solve(quu, qxu.T)
            kff[i] = -np.linalg.solve(quu, qu)
            value_gradient = qx + qxu @ kff[i]
            value_matrix = qxx + qxu @ gains[i]
            value_matrix = (value_matrix + value_matrix.T) * .5
        return kff, gains

    def derivatives(self, nominal, workers):
        return list(workers.map(native_linearization, zip(nominal["snapshots"], nominal["targets"],
                                nominal["qpos"][1:], nominal["qvel"][1:], strict=True)))

    def verify_route(self, continuation, filename):
        actions = np.vstack((self.prefix, continuation["targets"]))
        world = NativeWorld()
        trace, soles = replay(world, actions)
        actual = trace.arrays()
        tail = continuation["trace"].arrays()
        exact = {field: np.array_equal(values[-len(tail[field]):], tail[field])
                 for field, values in actual.items() if field in WRAP_FIELDS}
        if not all(exact.values()):
            raise RuntimeError(f"Final uninterrupted native replay differs: {exact}")
        write_npz(filename, **actual, targets=actions, sole_position=soles)
        return dict(path=filename.name, sha256=digest(filename), exact=exact,
                    whole_native_safety=score_safety(trace, world.spec))


def init_worker():
    global shadow
    shadow = NativeWorld()


def native_linearization(pair):
    snapshot, target, next_qpos, next_qvel = pair
    return linearize(shadow, snapshot, target, next_qpos, next_qvel, STATE_SCALE, AXES, ACTION_SCALE)


def brief(case):
    return {key: case[key] for key in ("safe", "safety", "fault", "primary", "progression_m", "lateral_m", "speed_m_s",
                                       "duration_s", "completed")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--entry", type=float, default=24.34)
    parser.add_argument("--period", type=float, default=1.44)
    parser.add_argument("--target-speed", type=float, default=.11)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.iterations < 1 or args.period <= 0. or args.target_speed <= 0.:
        parser.error("Choose positive period, speed and iterations, and 1–8 CPU workers")
    orbit = Orbit(args.entry, args.period, args.target_speed)
    base = orbit.base
    nominal = base
    original_repeat = orbit.rollout(orbit.feedforward, cycles=6)
    report = dict(scope="Native full-cycle planning from an actual moving entry, not a 60-second qualification",
                  source_sha256=digest(SOURCE), entry_s=orbit.entry, period_s=orbit.duration,
                  target_speed_m_s=orbit.speed, fixed_heading=orbit.heading.tolist(),
                  baseline={**brief(base), "score":orbit.cost(base), "return_error":orbit.wrap_error(base).tolist()},
                  repeated_original=brief(original_repeat), iterations=[])
    report_file = args.out / "decision.json"
    write_json(report_file, report)
    print("baseline", orbit.cost(base), len(original_repeat["primary"]), original_repeat["fault"], flush=True)
    damping = .16
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as workers:
        for generation in range(args.iterations):
            matrices = orbit.derivatives(nominal, workers)
            old_score = orbit.cost(nominal)
            kff, gains = orbit.backward(nominal, matrices, damping)
            candidate = None
            trials = []
            for alpha in (1., .5, .25, .125, .0625, .03125, .015625):
                row = orbit.rollout(nominal["targets"], gains, nominal, kff, alpha)
                value = orbit.cost(row)
                trials.append(dict(alpha=alpha, score=value if np.isfinite(value) else None,
                                   fault=row["fault"], contacts=len(row["primary"])))
                if value < old_score:
                    candidate = row
                    break
            iteration = dict(number=generation+1, start_score=old_score,
                             parity_max=max(row[2] for row in matrices), damping=damping, trials=trials,
                             accepted=bool(candidate), result_score=orbit.cost(candidate) if candidate else old_score)
            report["iterations"].append(iteration)
            if candidate:
                nominal = candidate
                damping = max(.07, damping * .62)
            else:
                damping *= 5
            write_json(report_file, report)
            print(iteration, flush=True)
            if damping > 20:
                break
        _, gains = orbit.backward(nominal, orbit.derivatives(nominal, workers), max(damping, .5))
    open_repeat = orbit.rollout(nominal["targets"], cycles=6)
    feedback_repeat = orbit.rollout(nominal["targets"], gains, nominal, cycles=6)
    report.update(optimized={**brief(nominal), "score":orbit.cost(nominal), "return_error":orbit.wrap_error(nominal).tolist()},
                  optimized_open_repeat=brief(open_repeat), optimized_feedback_repeat=brief(feedback_repeat))
    report["optimized"]["official_replay"] = orbit.verify_route(nominal, args.out / "optimized.npz")
    report["optimized_feedback_repeat"]["official_replay"] = orbit.verify_route(feedback_repeat, args.out / "repeat.npz")
    write_npz(args.out / "control.npz", targets=nominal["targets"], qpos=nominal["qpos"], qvel=nominal["qvel"],
              feedback=gains, state_scale=STATE_SCALE, action_scale=ACTION_SCALE, displacement=orbit.displacement,
              fixed_heading=orbit.heading, entry_s=orbit.entry)
    write_json(report_file, report)
    print("final", orbit.cost(nominal), len(feedback_repeat["primary"]), feedback_repeat["fault"], flush=True)


if __name__ == "__main__":
    main()
