"""Native left-foot catch from the recorded moving right-leg support."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_pace_probe import contacts
from .gait_retarget import Retarget, feet, smooth
from .gait_support_handoff import DEST, HEADING, LEFTWARD
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


SOURCE = DEST / "selected_native.npz"
OUT = OUTPUT / "gait_orbit_round3/left_transfer"
END = 27.28
SCALE = np.array([.060, .065, .022, .075, .065, .040, .12, .055, .06, .055])


def longest_span(condition):
    changes = np.flatnonzero(np.diff(np.r_[False, condition, False]))
    return float(max(changes[1::2] - changes[::2], default=0) * PHYSICS_DT)


class Transfer:
    def __init__(self, start):
        self.first_tick = round(start / POLICY_DT)
        self.start = self.first_tick * POLICY_DT
        self.world = world = NativeWorld()
        trace = RawTrace(world)
        self.geometry = Retarget(world, trace)
        self.calc = mj.MjData(world.model)
        self.jac = np.empty((3, world.model.nv))
        self.floor = float(world.data.geom_xpos[trace.floor, 2])
        with np.load(SOURCE, allow_pickle=False) as archive:
            self.targets = archive["targets"].copy()
            self.reference = archive["pre_qpos"][::SUBSTEPS].copy()
            expect = archive["qpos"][self.first_tick * SUBSTEPS-1].copy()
        prefix, _ = replay(world, self.targets[:self.first_tick])
        if not score_safety(prefix, world.spec)["pass"] or not np.array_equal(world.data.qpos, expect):
            raise RuntimeError("Cannot reproduce the recorded start of right-leg loading")
        self.seed = world.snapshot()
        self.geometry.update(world.data.qpos)
        self.anchor, self.initial_rotation = feet(self.geometry.scratch, self.geometry.sites)
        fields = []
        for q in self.reference[self.first_tick:]:
            self.geometry.update(q)
            p, r = feet(self.geometry.scratch, self.geometry.sites)
            fields.append((p, r, self.geometry.scratch.subtree_com[trace.torso].copy()))
        self.feet, self.rotations, self.com = map(np.array, zip(*fields, strict=True))
        self.torso = trace.torso
        self.low, self.high = world.spec.command_ranges.T
        self.weight = world.spec.mass * abs(world.model.opt.gravity[2])
        self.initial_com, _ = self.body()

    def body(self):
        world = self.world
        self.calc.qpos[:] = world.data.qpos
        mj.mj_kinematics(world.model, self.calc)
        mj.mj_comPos(world.model, self.calc)
        mj.mj_jacSubtreeCom(world.model, self.calc, self.jac, self.torso)
        return self.calc.subtree_com[self.torso].copy(), self.jac @ world.data.qvel

    def command(self, tick, params, landed):
        dx, dy, lift, cx, cy, delay, anchor, swing_yaw, push, swing_out = SCALE * params
        elapsed = (tick - self.first_tick) * POLICY_DT
        time_to_catch = .22 + delay
        tau = np.clip(elapsed / time_to_catch, 0., 1.)
        source_time = self.start + .21 * tau + max(0., elapsed-time_to_catch)
        j = int(np.clip(round(source_time / POLICY_DT), self.first_tick, len(self.targets)-1))
        k = j - self.first_tick
        p = self.feet[k].copy()
        r = self.rotations[k].copy()
        center = self.com[k].copy()
        change = float(smooth(tau))
        p[0] += change * (dx * HEADING + dy * LEFTWARD)
        p[0, 2] += lift * np.sin(np.pi * tau)**2
        p[0, 2] += change * (self.floor - p[0, 2])
        rotation = Rotation.from_matrix(r[0]).as_euler("xyz")
        rotation[:2] *= 1. - .9 * change
        rotation[2] += change * swing_yaw
        r[0] = Rotation.from_euler("xyz", rotation).as_matrix()
        right_anchor = np.clip(.4 + 2. * anchor, 0., .85) * change
        p[1] += right_anchor * (self.anchor[1] - p[1])
        center += change * (cx * HEADING + cy * LEFTWARD)
        weights = [1., 1.40]
        if landed is not None:
            at, left_pos, left_rotation, right_pos = landed
            since = tick * POLICY_DT - at
            shift = float(smooth(since / .26))
            p[0] = (1.-shift) * p[0] + shift * left_pos
            r[0] = left_rotation
            c, v = self.body()
            capture = c + v / np.sqrt(9.81 / max(.20, c[2] - self.floor))
            correction = np.clip((left_pos - capture) @ LEFTWARD, -.085, .085)
            center += shift * (.7 * correction + push) * LEFTWARD
            # A clearing old foot only counts once it leaves and lands through native dynamics.
            phase = float(np.clip((since - .20) / .34, 0., 1.))
            p[1] = (1. - shift) * p[1] + shift * (right_pos + swing_out * LEFTWARD)
            p[1] += (.17 * float(smooth(phase))) * HEADING
            p[1, 2] += .035 * np.sin(np.pi * phase)**2
            weights = [1.55, 1.]
        legs = self.geometry.legs
        shift = self.geometry.shift_reference(self.reference[j], self.com[k], p, r, center, weights)
        cmd = self.targets[j].copy()
        cmd[legs] += np.clip(shift, -.29, .29)
        fade = float(smooth(elapsed / .070))
        return np.clip((1. - fade) * self.targets[self.first_tick - 1] + fade * cmd, self.low, self.high)

    def run(self, params, baseline=False):
        world = self.world
        world.restore(self.seed)
        trace = RawTrace(world)
        positions, commands = [], []
        airborne, landed = 0, None
        fault = None

        def observe(w, qpos, record):
            trace(w, qpos, record)
            positions.append(feet(trace.scratch, trace.sites)[0])

        for tick in range(self.first_tick, round(END / POLICY_DT)):
            command = (self.targets[min(tick, len(self.targets)-1)] if baseline
                       else self.command(tick, params, landed))
            world.step(command, observe)
            commands.append(command)
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-SUBSTEPS:]
            fault = first_safety_fault(recent, world.spec)
            for row in recent.rows:
                forces = row["foot_force"]
                if airborne < 4:
                    is_clear = row["clearance"][0] > .005 and forces[0] < .5 and forces[1] > 10.
                    airborne = airborne + 1 if is_clear else 0
                elif landed is None and forces[0] >= 10.:
                    self.geometry.update(world.data.qpos)
                    p, r = feet(self.geometry.scratch, self.geometry.sites)
                    yaw = Rotation.from_matrix(r[0]).as_euler("xyz")[2]
                    p[0, 2] = self.floor
                    landed = row["time"] + PHYSICS_DT, p[0], Rotation.from_euler("z", yaw).as_matrix(), p[1]
            if fault:
                break

        arrays = trace.arrays()
        safety = score_safety(trace, world.spec)
        count = len(trace.rows) if fault is None else round((fault["solved_time_s"]-self.start)/PHYSICS_DT) - 1
        positions = np.asarray(positions)
        projected = positions.copy()
        projected[:, :, 0] = positions @ HEADING
        events = contacts(arrays, projected, count)
        left = next((event for event in events if event["foot"] == "left" and
                     event["site_forward_unload_to_touchdown_mm"] > 5.), None)
        right = next((event for event in events if left and event["foot"] == "right" and
                      event["clear_start_s"] > left["pre_solve_touchdown_s"] and
                      event["site_forward_unload_to_touchdown_mm"] > 5.), None)
        after = arrays["time"][:count] > (left["pre_solve_touchdown_s"] if left else END)
        left_load, right_load = arrays["foot_force"][:count].T
        stance = after & (left_load > .5 * self.weight) & (right_load < 12.)
        majority = after & (left_load > .47 * self.weight) & (left_load > right_load)
        pos, vel = self.body()
        trial = {
            "start_s": self.start, "parameters": params.tolist(), "left_touch": left, "next_right": right,
            "left_independent_support_s": longest_span(stance), "left_majority_support_s": longest_span(majority),
            "peak_left_vertical_n_after_touch": float(left_load[after].max()) if after.any() else 0.,
            "continued_full_window": bool(safety["pass"] and abs(world.data.time-END)<1.e-8),
            "safety": safety, "first_fault": fault, "end_s": world.data.time,
            "fixed_heading_progress_m": float((pos-self.initial_com) @ HEADING),
            "fixed_axis_lateral_m": float((pos-self.initial_com) @ LEFTWARD),
            "final_fixed_heading_m_s": float(vel @ HEADING), "final_lateral_m_s": float(vel @ LEFTWARD),
        }
        return trial, np.asarray(commands), arrays


def init(start):
    global transfer
    transfer = Transfer(start)


def sample(params):
    return transfer.run(params)[0]


def rank(trial):
    safe = trial["continued_full_window"]
    left = trial["left_independent_support_s"]
    return (bool(safe and left >= .05 and trial["next_right"]), bool(safe and left >= .05),
            min(left, .15), safe, bool(trial["left_touch"]), bool(trial["next_right"]),
            min(trial["left_majority_support_s"], .25), trial["fixed_heading_progress_m"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, choices=(26.24, 26.26, 26.28), default=26.26)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--generations", type=int, default=7)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    init(args.start)
    base, *_ = transfer.run(np.zeros(len(SCALE)), baseline=True)
    rng = np.random.default_rng(279674 + transfer.first_tick)
    mean = np.array([.5, -1., .2, .1, .5, 0., .2, 0., .7, .1])
    std = np.full_like(mean, .65)
    original = mean.copy()
    candidates = []
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.start,)) as workers:
        for generation in range(args.generations):
            batch = np.clip(mean + rng.normal(size=(28, len(mean))) * std, -1.8, 1.8)
            batch[0], batch[1] = mean, original
            candidates.extend(workers.map(sample, batch, chunksize=1))
            elite = sorted(candidates, key=rank, reverse=True)[:7]
            params = np.array([candidate["parameters"] for candidate in elite])
            mean = params.mean(0)
            std = np.maximum(.13, .65 * params.std(0) + .35 * std)
            write_json(args.out / "progress.json", {"completed": len(candidates), "baseline": base, "leader": elite[0]})
            print(generation+1, len(candidates), rank(elite[0]), elite[0]["first_fault"], flush=True)
    best = max(candidates, key=rank)
    report, suffix, observed = transfer.run(np.asarray(best["parameters"]))
    targets = np.vstack((transfer.targets[:transfer.first_tick], suffix))
    world = NativeWorld()
    trace, feet_world = replay(world, targets)
    full = trace.arrays()
    parity = {name: np.array_equal(values[-len(observed[name]):], observed[name])
              for name, values in full.items() if name in {"pre_qpos", "qpos", "qvel", "foot_force", "actuator_force", "clearance"}}
    if not all(parity.values()):
        raise RuntimeError(f"Full-from-standing replay differs at the new contact: {parity}")
    archive = args.out / "native.npz"
    write_npz(archive, **full, targets=targets, sole_position=feet_world)
    write_json(args.out / "decision.json", {"trials": len(candidates), "baseline": base, "best": report,
               "parity": parity, "source_sha256": digest(SOURCE), "archive_sha256": digest(archive),
               "trials_full_safe": sum(row["continued_full_window"] for row in candidates),
               "trials_next_right_and_left_support": sum(bool(rank(row)[0]) for row in candidates)})
    write_json(args.out / "trials.json", candidates)


if __name__ == "__main__":
    main()
