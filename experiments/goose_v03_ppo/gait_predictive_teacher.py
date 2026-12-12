"""Replan a fragile support change using short rolls of the original simulator."""

import argparse
from pathlib import Path

import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_pace_probe import contacts
from .gait_retarget import feet, smooth
from .gait_rhythm import terrain_starts
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .terrain import load_terrain_model, terrain_identity


ROOT = OUTPUT / "gait_native_release_round2/fused_heading_round2/release/recenter_after_right"
SOURCE = ROOT / "trial_01.npz"
TAKEOVER = 15.40
END = 17.70
LOOKAHEAD = 8
LANDING_WINDOWS = (("left", 10.10, 10.95), ("right", 15.40, 16.40))


class Planner:
    """Optimize targets in a shadow world. The real plant only advances on the chosen target."""

    def __init__(self, world, reference, shift):
        self.shadow = NativeWorld(world.mass, world.hot, model=world.model)
        self.spec = self.shadow.spec
        self.reference = reference
        self.shift = shift
        self.next_targets = None

    def predict(self, snapshot, nominal, targets, tick):
        self.shadow.restore(snapshot)
        trace = RawTrace(self.shadow)
        error = []

        def measure(world, pre, record):
            trace(world, pre, record)
            row = trace.rows[-1]
            index = SUBSTEPS * tick + len(trace.rows) - 1
            pose_delta = row["qpos"][self.spec.qpos_adr] - self.reference["qpos"][index, self.spec.qpos_adr]
            current_foot, _ = feet(trace.scratch, trace.sites)
            desired_foot = self.reference["sole_position"][index] + self.shift
            position_delta = current_foot - desired_foot
            center_delta = row["com"] - (self.reference["com"][index] + self.shift)
            error.append(float(0.3 * np.linalg.norm(pose_delta)
                               + 6. * np.linalg.norm(position_delta) + 12. * np.linalg.norm(center_delta)))

        fault = None
        for action in targets:
            self.shadow.step(action, measure)
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-SUBSTEPS:]
            fault = first_safety_fault(recent, self.spec)
            if fault:
                break
        failure_row = None
        safe_count = len(trace.rows)
        if fault:
            failure_row = round((fault["solved_time_s"] - trace.rows[0]["time"]) / PHYSICS_DT) - 1
            safe_count = max(0, failure_row)
        deviation = float(np.sqrt(np.mean(np.square(nominal - targets))))
        rank = (-safe_count, float(np.mean(error[:max(1, safe_count)])) + 4. * deviation)
        return {"targets": targets, "rank": rank, "safe_samples": safe_count, "fault": fault,
                "first_sample_qpos": trace.rows[0]["qpos"], "first_sample_force": trace.rows[0]["foot_force"],
                "failure_pose": None if failure_row is None else trace.rows[failure_row]["qpos"]}

    def propose(self, nominal, seed, initial):
        fault = seed["fault"]
        axis = self.spec.names.index(fault["axis"]) if fault["axis"] else None
        primary = np.zeros(18)
        if axis is not None:
            q = seed["failure_pose"][self.spec.qpos_adr[axis]]
            lo, hi = self.spec.hard_ranges[axis]
            primary[axis] = 1. if q < lo else -1. if q > hi else 0.
        else:
            # Steering toward the live position neutralizes an aggressive command
            # while the native preview checks whether the feet catch the body.
            primary = np.clip((initial - nominal[0]) / .08, -1., 1.)
            primary[:6] = 0.
        ramps = (np.ones(LOOKAHEAD), 1. - smooth(np.arange(LOOKAHEAD) / LOOKAHEAD))
        for amplitude in (.018, .038, .070, .105):
            for ramp in ramps:
                yield (seed["targets"] + amplitude * ramp[:, None] * primary)
        if axis is not None and axis >= 6:
            mirror = axis + 6 if axis < 12 else axis - 6
            paired = primary.copy()
            paired[mirror] = -.35 * primary[axis]
            for amplitude in (.025, .050, .090):
                yield seed["targets"] + amplitude * ramps[1][:, None] * paired
        rng = np.random.default_rng(261202 + seed["safe_samples"])
        for _ in range(4):
            correction = primary + rng.uniform(-.23, .23, 18)
            correction[:6] = primary[:6]
            yield seed["targets"] + .06 * ramps[1][:, None] * correction

    def choose(self, world, tick, source):
        nominal = source[tick:tick + LOOKAHEAD]
        snapshot = world.snapshot()
        primary = self.predict(snapshot, nominal, nominal, tick)
        records = [primary]
        if self.next_targets is not None:
            warm = np.vstack((self.next_targets[1:], nominal[-1:]))
            if not np.array_equal(warm, nominal):
                records.append(self.predict(snapshot, nominal, warm, tick))
        best = min(records, key=lambda row: row["rank"])
        if best["fault"]:
            for trial in self.propose(nominal, best, world.data.qpos[self.spec.qpos_adr]):
                bounded = np.clip(trial, *self.spec.command_ranges.T)
                bounded[:, 5] = 0.
                candidate = self.predict(snapshot, nominal, bounded, tick)
                if candidate["rank"] < best["rank"]:
                    best = candidate
        self.next_targets = best["targets"].copy()
        return best, primary["fault"]


def run(scene, source, output, hot, start=TAKEOVER, end=END, windows=LANDING_WINDOWS, spawn_seed=None,
        student_prefix=None, mass="light", hold_s=.5):
    w = NativeWorld(mass, hot, model=load_terrain_model(mass, scene))
    shift = terrain_starts([(mass, hot, scene)])[0]
    q = w.spec.stand.copy()
    q[:3] += shift
    if spawn_seed is not None:
        rng = np.random.default_rng(spawn_seed)
        yaw = rng.uniform(-.025, .025)
        q[3:7] = [np.cos(yaw / 2.), 0., 0., np.sin(yaw / 2.)]
        axes = w.spec.qpos_adr[6:]
        q[axes] = np.clip(q[axes] + rng.uniform(-.0012, .0012, len(axes)), *w.spec.hard_ranges[6:].T)
    prefix_targets = prefix_qpos = None
    prefix_ticks = round(start / POLICY_DT)
    if student_prefix is not None:
        if spawn_seed is not None:
            raise ValueError("A student prefix already carries its actual initial conditions")
        with np.load(student_prefix, allow_pickle=False) as student:
            q = student["pre_qpos"][0].copy()
            prefix_targets = student["targets"][:prefix_ticks].copy()
            prefix_qpos = student["qpos"][:prefix_ticks*SUBSTEPS].copy()
        if len(prefix_targets) != prefix_ticks or len(prefix_qpos) != prefix_ticks*SUBSTEPS:
            raise ValueError("Student trajectory ends before the proposed teacher handoff")
        shift = q[:3] - w.spec.stand[:3]
    w.reset(qpos=q)
    with np.load(source, allow_pickle=False) as data:
        controls = data["targets"].copy()
        reference = {key: data[key] for key in ("qpos", "sole_position", "com")}
    yaw = 2. * np.arctan2(q[6], q[3])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for name in ("com", "sole_position"):
        reference[name][..., :2] = reference[name][..., :2] @ rotation.T
    if not 0. <= start < end <= (len(controls) - LOOKAHEAD) * POLICY_DT:
        raise ValueError("Replanning window must include a full native preview at every selected tick")
    planner = Planner(w, reference, shift)
    live = RawTrace(w)
    actual_actions = []
    footmarks = []
    planning = []
    equal_preview = True
    stopped_before_unsafe = False

    def observe(world, before, record):
        live(world, before, record)
        pos, _ = feet(live.scratch, live.sites)
        footmarks.append(pos)

    for tick, nominal in enumerate(controls):
        time = tick * POLICY_DT
        predicted = None
        if prefix_targets is not None and tick < prefix_ticks:
            target = prefix_targets[tick]
        elif start <= time < end:
            predicted, unaltered_fault = planner.choose(w, tick, controls)
            if predicted["safe_samples"] < SUBSTEPS:
                stopped_before_unsafe = True
                planning.append({"time_s": time, "nominal_fault": unaltered_fault,
                                 "selected_safe_substeps": predicted["safe_samples"],
                                 "selected_fault": predicted["fault"]})
                break
            target = predicted["targets"][0]
            if unaltered_fault or not np.array_equal(nominal, target):
                planning.append({"time_s": time, "nominal_fault": unaltered_fault,
                                 "selected_fault": predicted["fault"],
                                 "selected_safe_substeps": predicted["safe_samples"],
                                 "delta_rad": (target - nominal).tolist()})
        else:
            target = nominal
        first = len(live.rows)
        w.step(target, observe)
        actual_actions.append(target)
        if prefix_targets is not None and tick < prefix_ticks:
            current_q = [row["qpos"] for row in live.rows[first:]]
            if not np.array_equal(current_q, prefix_qpos[first:first + SUBSTEPS]):
                raise RuntimeError(f"Student trajectory differs at physical step {first}")
        if predicted is not None:
            equal_preview &= (np.array_equal(predicted["first_sample_qpos"], live.rows[first]["qpos"])
                              and np.array_equal(predicted["first_sample_force"], live.rows[first]["foot_force"]))
        recent = RawTrace.__new__(RawTrace)
        recent.rows = live.rows[-SUBSTEPS:]
        if first_safety_fault(recent, w.spec):
            break
    arrays = live.arrays()
    marks = np.array(footmarks)
    fault = first_safety_fault(live, w.spec)
    count = len(live.rows) if fault is None else round(fault["solved_time_s"] / PHYSICS_DT) - 1
    landings = [row for row in contacts(arrays, marks, count)
                if any(row["foot"] == foot and lo < row["clear_start_s"] < hi for foot, lo, hi in windows)
                and row["site_forward_unload_to_touchdown_mm"] > 10.]
    tail = round(hold_s / PHYSICS_DT)
    last = arrays["foot_force"][-tail:]
    up = 1. - 2. * np.square(arrays["qpos"][-tail:, 4:6]).sum(1)
    expected = {foot for foot, _, _ in windows}
    safety = score_safety(live, w.spec)
    ok = bool(equal_preview and safety["pass"] and len(actual_actions) == len(controls)
              and {row["foot"] for row in landings} == expected
              and last.min() > 10. and up.min() >= .99)
    write_npz(output / "trace.npz", **arrays, initial_qpos=q, targets=np.asarray(actual_actions), sole_position=marks)
    report = {"scope": "Native preview teacher during a development trajectory.",
              "source_sha256": digest(source), "terrain": terrain_identity(mass, scene, w.model),
              "mass": mass, "hot": hot, "spawn_seed": spawn_seed, "time_s": len(actual_actions)*POLICY_DT,
              "student_prefix_sha256": None if student_prefix is None else digest(student_prefix),
              "preview_start_and_end_s": [start, end], "landing_windows_s": windows, "actual_first_fault": fault,
              "stopped_before_unavoidable_shadow_fault": stopped_before_unsafe, "first_solve_preview_exact": equal_preview,
              "safety": safety, "both_steps_recovered": ok and expected == {"left", "right"},
              "placement_sequence_recovered": ok, "native_landings": landings,
              "final_hold_s": hold_s, "minimum_final_load_n": last.min(axis=0).tolist(),
              "minimum_final_upright": float(up.min()),
              "planning_actions": planning}
    write_json(output / "report.json", report)
    print({key: value for key, value in report.items() if key not in ("planning_actions", "terrain")}, flush=True)
    return report


def landing_window(text):
    foot, begin, end = text.split(",")
    interval = (foot, float(begin), float(end))
    if foot not in ("left", "right") or not 0. <= interval[1] < interval[2]:
        raise ValueError("Expected a valid foot and start/end times")
    return interval


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--hot", action="store_true")
    parser.add_argument("--mass", choices=("light", "heavy"), default="light")
    parser.add_argument("--hold-seconds", type=float, default=.5)
    parser.add_argument("--start", type=float, default=TAKEOVER)
    parser.add_argument("--end", type=float, default=END)
    parser.add_argument("--landing-window", action="append", type=landing_window)
    parser.add_argument("--spawn-seed", type=int)
    parser.add_argument("--student-prefix", type=Path,
                        help="Replay a student's actual trajectory up to the teacher handoff")
    args = parser.parse_args()
    if not np.isfinite(args.hold_seconds) or args.hold_seconds < PHYSICS_DT:
        parser.error("The final hold duration must include a native solve")
    run(args.scene, args.source, args.output, args.hot, args.start, args.end,
        args.landing_window or LANDING_WINDOWS, args.spawn_seed, args.student_prefix, args.mass, args.hold_seconds)
