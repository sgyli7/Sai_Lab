"""Synthesize the native swing and ensuing support shift as one physical trial."""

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
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


SOURCE = (OUTPUT / "gait_speed_gap_round2/bilateral_placement/paired_tempo/repeat/loaded_ankle"
          / "verified_support_handoff/selected.npz")
DEST = OUTPUT / "gait_orbit_round3" / "support_handoff"
HEADING = np.array([0.953656, -0.300898, 0.])
HEADING /= np.linalg.norm(HEADING)
LEFTWARD = np.array([-HEADING[1], HEADING[0], 0.])
TOUCH = 26.135
START = 25.78
SCALES = np.array([.045, .055, .014, .155, .038, .055, .020, .050])
END = 26.68


class Case:
    def __init__(self, start):
        self.start = start
        self.first_tick = round(start / POLICY_DT)
        if abs(self.first_tick * POLICY_DT - start) > 1.e-8 or start >= TOUCH:
            raise ValueError("Require a real policy boundary before the measured swing touchdown")
        self.world = world = NativeWorld()
        self.kinematics = Retarget(world, RawTrace(world))
        with np.load(SOURCE, allow_pickle=False) as evidence:
            actions = evidence["targets"]
            self.prefix = actions[:self.first_tick].copy()
            self.nominal = actions.copy()
            self.reference_pose = evidence["pre_qpos"][::SUBSTEPS].copy()
            self.prior_fields = {name: evidence[name][:self.first_tick*SUBSTEPS].copy()
                                 for name in ("pre_qpos", "qpos", "qvel", "foot_force", "actuator_force", "clearance")}
        trace, _ = replay(world, self.prefix)
        arrays = trace.arrays()
        if not score_safety(trace, world.spec)["pass"] or not all(np.array_equal(arrays[k], v) for k,v in self.prior_fields.items()):
            raise RuntimeError("Uninterrupted physical prefix differs from the recorded evidence")
        self.seed = world.snapshot()
        self.touch_index = round(TOUCH / POLICY_DT)
        self.last_index = round(26.36 / POLICY_DT)
        self.reference_feet, self.reference_orientation, self.reference_com = [], [], []
        for q in self.reference_pose[self.first_tick:self.last_index+1]:
            self.kinematics.update(q)
            p, orientation = feet(self.kinematics.scratch, self.kinematics.sites)
            self.reference_feet.append(p)
            self.reference_orientation.append(orientation)
            self.reference_com.append(self.kinematics.scratch.subtree_com[self.kinematics.torso].copy())
        self.initial_feet = self.reference_feet[0].copy()
        self.sole_landed = self.reference_feet[self.touch_index-self.first_tick][1].copy()
        self.sole_attitude = self.reference_orientation[self.touch_index-self.first_tick][1].copy()
        self.planning_scratch = mj.MjData(world.model)
        self.jac = np.empty((3, world.model.nv))
        self.target_min, self.target_max = world.spec.command_ranges.T

    def body(self):
        world = self.world
        data = self.planning_scratch
        data.qpos[:] = world.data.qpos
        mj.mj_kinematics(world.model, data)
        mj.mj_comPos(world.model, data)
        mj.mj_jacSubtreeCom(world.model, data, self.jac, self.kinematics.torso)
        c = data.subtree_com[self.kinematics.torso].copy()
        return c, self.jac @ world.data.qvel

    def command(self, tick, params, landed):
        fx, fy, z, yaw, bx, by, timing, rate = params * SCALES
        t = tick * POLICY_DT
        elapsed = t - self.start
        swing_duration = TOUCH - self.start + timing
        swing_phase = np.clip(elapsed / swing_duration, 0., 1.)
        source_time = self.start + swing_phase * (TOUCH - self.start) + max(0., elapsed-swing_duration) * (1. + rate)
        j = np.clip(round(source_time / POLICY_DT), self.first_tick, self.last_index)
        k = j - self.first_tick
        offset = float(smooth(swing_phase)) * (fx*HEADING + fy*LEFTWARD)
        p, r, center = (self.reference_feet[k].copy(), self.reference_orientation[k].copy(), self.reference_com[k].copy())
        p[1] += offset
        p[1, 2] += z * np.sin(np.pi*swing_phase)**2
        r[1] = Rotation.from_rotvec([0., 0., yaw*smooth(swing_phase)]).as_matrix() @ r[1]
        center += smooth((swing_phase-.10)/.90)*(bx*HEADING + by*LEFTWARD)
        blend = 0. if landed is None else float(smooth((t-landed[0])/.24))
        if landed is not None:
            # During the actual load transfer, anchor to the observed right sole.
            # Plan the body shift alongside the retiring left foot, not as a joint clamp.
            c, v = self.body()
            landing = landed[1]
            nominal_height = max(.16, center[2] - landing[2])
            omega = np.sqrt(abs(self.world.model.opt.gravity[2]) / nominal_height)
            capture = c + v / omega
            lateral_error = np.clip((landing - capture) @ LEFTWARD, -.060, .060)
            forward_error = np.clip((landing - capture) @ HEADING, -.060, .060)
            center += blend * (.75*lateral_error*LEFTWARD + .42*forward_error*HEADING)
            p[1] = landing
            r[1] = landed[2]
            p[0, 2] += .019 * blend
        weights = np.array([1.3, 1.]) if landed is None else np.array([1., 1.5])
        delta = self.kinematics.shift_reference(self.reference_pose[j], self.reference_com[k], p, r, center, weights)
        target = self.nominal[j].copy()
        target[self.kinematics.legs] += smooth(elapsed/.08) * np.clip(delta, -.24, .24)
        return np.clip(target, self.target_min, self.target_max)

    def rollout(self, params, raw_mode=False):
        w = self.world
        w.restore(self.seed)
        c0, _ = self.body()
        trace = RawTrace(w)
        marks, commands = [], []
        lifted, touchdown = 0, None
        landed = None
        fault = None

        def observe(world, pre, record):
            trace(world, pre, record)
            marks.append(feet(trace.scratch, trace.sites)[0])

        for i in range(self.first_tick, round(END / POLICY_DT)):
            if raw_mode and i >= len(self.nominal):
                break
            command = self.nominal[i] if raw_mode else self.command(i, params, landed)
            w.step(command, observe)
            commands.append(command.copy())
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-SUBSTEPS:]
            fault = first_safety_fault(recent, w.spec)
            for r in recent.rows:
                if lifted < 4:
                    good = r["foot_force"][1] < .5 and r["clearance"][1] > .005 and r["foot_force"][0] > 10.
                    lifted = lifted + 1 if good else 0
                elif touchdown is None and r["foot_force"][1] > 5.:
                    touchdown = r["time"] + PHYSICS_DT
            if touchdown is not None and landed is None:
                self.kinematics.update(w.data.qpos)
                p,r = feet(self.kinematics.scratch,self.kinematics.sites)
                landed = touchdown, p[1], r[1]
            if fault:
                break
        arrays = trace.arrays()
        safety = score_safety(trace, w.spec)
        count = len(trace.rows) if fault is None else round((fault["solved_time_s"]-self.start)/PHYSICS_DT) - 1
        spots = np.asarray(marks)
        projected = spots.copy()
        projected[:,:,0] = spots @ HEADING
        events = contacts(arrays, projected, count)
        right = next((r for r in events if r["foot"] == "right" and r["site_forward_unload_to_touchdown_mm"] > 5.), None)
        left = next((r for r in events if right and r["foot"] == "left" and r["clear_start_s"] > right["pre_solve_touchdown_s"]
                      and r["site_forward_unload_to_touchdown_mm"] > 5.), None)
        supported = np.zeros(count, dtype=bool)
        if right:
            forces = arrays["foot_force"][:count]
            supported = (arrays["time"][:count] > right["pre_solve_touchdown_s"]) & (forces[:,0] < 12.)
            supported &= forces[:,1] > .5 * w.spec.mass * abs(w.model.opt.gravity[2])
        padded = np.r_[False,supported,False]
        edges = np.flatnonzero(np.diff(padded))
        continuity = float(max(edges[1::2]-edges[::2], default=0) * PHYSICS_DT)
        final, v = self.body()
        return dict(parameters=params.tolist(), scope="Recorded upright six-step prefix, change the measured next support only",
                    right=right, next_left=left, actual_right_support_s=continuity, safety=safety, fault=fault,
                    continued_full_window=bool(safety["pass"] and abs(w.data.time-END)<1.e-8),
                    progressed_m=float((final-c0)@HEADING), lateral_m=float((final-c0)@LEFTWARD),
                    end_vx_m_s=float(v@HEADING), end_lateral_m_s=float(v@LEFTWARD), end_s=w.data.time), commands, arrays


def init(start):
    global case
    case = Case(start)


def trial(params):
    return case.rollout(params)[0]


def rank(value):
    return (bool(value["continued_full_window"] and value["next_left"]),
            bool(value["continued_full_window"] and value["right"] and value["actual_right_support_s"] >= .050),
            bool(value["next_left"]), bool(value["right"]),
            min(value["actual_right_support_s"], .15), value["continued_full_window"],
            value["progressed_m"] - .5*abs(value["lateral_m"]), value["end_s"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=START)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("Choose 1–8 workers")
    init(args.start)
    control = case.rollout(np.zeros(8), raw_mode=True)[0]
    rng = np.random.default_rng(386393)
    mean, scale = np.zeros(8), np.full(8, .65)
    discovered = []
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.start,)) as workers:
        for g in range(7):
            samples = np.clip(mean + rng.normal(size=(28,8))*scale, -1.6, 1.6)
            samples[0] = mean
            discovered.extend(workers.map(trial, samples, chunksize=1))
            elite = sorted(discovered,key=rank,reverse=True)[:7]
            params = np.asarray([row["parameters"] for row in elite])
            mean = params.mean(0)
            scale = np.maximum(.10, .65*params.std(0)+.35*scale)
            best = elite[0]
            write_json(args.out / "progress.json", {"generation":g+1,"tested":len(discovered),"current":best})
            print(g+1, len(discovered), rank(best), best["fault"], flush=True)
    best = max(discovered,key=rank)
    report, actions, suffix = case.rollout(np.asarray(best["parameters"]))
    combined = np.vstack((case.prefix,actions))
    raw, sole = replay(NativeWorld(),combined)
    arrays = raw.arrays()
    parity = {k:np.array_equal(arrays[k][-len(suffix[k]):],suffix[k]) for k in case.prior_fields}
    if not all(parity.values()):
        raise RuntimeError(f"Warm and uninterrupted physical replay differ: {parity}")
    raw_path = args.out / "selected_native.npz"
    write_npz(raw_path, **arrays, targets=combined, sole_position=sole)
    write_json(args.out / "decision.json", {"baseline":control,"selected":report,"source_sha256":digest(SOURCE),
               "uninterrupted_replay":parity,"archive_sha256":digest(raw_path),"trials":len(discovered),
               "right_only_support_trials":sum(bool(r["actual_right_support_s"] >= .050 and r["continued_full_window"])
                                                for r in discovered),
               "next_left_trials":sum(bool(r["continued_full_window"] and r["next_left"]) for r in discovered)})
    write_json(args.out / "trials.json", discovered)


if __name__ == "__main__":
    main()
