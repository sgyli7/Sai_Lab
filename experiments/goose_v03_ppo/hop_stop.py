"""Fit and export a closed-loop landing and settle transition for native R3 hops."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from .hop_population import Export, read_params
from .hop_search import IDLE, NativeSearch, pattern, pose_knots, sense
from .plant import POLICY_DT, digest, write_json

NAMES = ("knee_depth", "hip_ratio", "ankle_trim", "ankle_pitch_gain", "ankle_rate_gain",
         "ankle_speed_gain", "hip_pitch_gain", "hip_rate_gain", "hip_speed_gain", "blend",
         "knee_sink_gain", "roll_gain")
CENTER = np.array([.55, .66, .01, .4, .035, 0., -.30, -.035, 0., .13, .25, .55])
LOW = np.array([.25, .40, -.14, -.9, -.06, -.24, -1.9, -.18, -.52, .055, 0., .25])
HIGH = np.array([.98, .94, .17, 2.2, .20, .24, 1.9, .18, .52, .68, .75, 1.8])
JOINTS = (8, 9, 10, 11, 14, 15, 16, 17)


def brake_axes(obs, params, ops):
    depth, ratio, trim, kp, kd, kv, hp, hd, hv, blend, sink, roll_gain = params
    previous = obs[:, 45:]
    pitch = ops.atan2(-obs[:, 0], obs[:, 2])
    roll = ops.atan2(obs[:, 1], obs[:, 2])
    forward = obs[:, 6]
    angular = obs[:, 4]
    knee = ops.clip(depth + sink * ops.clip(-obs[:, 8] - .25, 0., .65), .23, 1.4)
    hip = -ratio * knee + ops.clip(hp * pitch + hd * angular + hv * forward, -.38, .38)
    ankle = -(hip + knee) + trim + ops.clip(kp * pitch + kd * angular + kv * forward, -.40, .40)
    bank = ops.clip(-roll_gain * roll - .045 * obs[:, 3], -.22, .22)
    # The prior knee target encodes the active landing/settle state without
    # changing the stateless two-input actor contract. Neutral/idle is below .21.
    knee_history = (previous[:, 9] - previous[:, 15]) * .5
    hip_history = (previous[:, 8] - previous[:, 14]) * .5
    ankle_history = (previous[:, 10] - previous[:, 16]) * .5
    braking = (knee_history > .21) | (hip_history < -.145) | (hip_history > .04) | (ankle_history < -.13) | (ankle_history > .09)
    return ops.stack((hip, knee, ankle, bank, -hip, -knee, -ankle, bank), 1), braking, blend


class StopActor(nn.Module):
    def __init__(self, spec, motion, settle):
        super().__init__()
        self.motion = Export(spec, motion)
        self.register_buffer("settle", torch.as_tensor(settle, dtype=torch.float32))

    def forward(self, input1, input2):
        base = self.motion(input1, input2)
        axes, braking, blend = brake_axes(input1, self.settle.unbind(), torch)
        previous = input1[:, 45:63]
        draft = torch.cat((base[:, :8], axes[:, :4], base[:, 12:14], axes[:, 4:]), dim=1)
        lower, upper = self.motion.pattern.lower, self.motion.pattern.upper
        target = (previous + blend * (draft.clamp(lower, upper) - previous)).clamp(lower, upper)
        return torch.where((braking & (input2[:, 0] == 0.))[:, None], target, base)


class NumpyOps:
    atan2 = np.arctan2
    clip = np.clip
    stack = np.stack


def observation(world, previous):
    d, spec = world.data, world.spec
    return np.r_[sense(world), d.qpos[spec.qpos_adr], d.qvel[spec.qvel_adr], previous]


def stop_target(obs, previous, settle, lower, upper):
    axes, braking, blend = brake_axes(obs[None], settle, NumpyOps)
    nominal = pattern(None, None, 0., obs, previous, False, lower, upper)
    if not braking[0]:
        return nominal
    nominal[list(JOINTS)] = axes[0]
    return np.clip(previous + blend * (np.clip(nominal, lower, upper) - previous), lower, upper)


class StopReplay:
    def __init__(self, mass, hot, policy, move_seconds, trace_path=None):
        self.replay = NativeSearch(mass, hot)
        n = self.replay
        w = n.world
        if trace_path is not None:
            self._load_onset(trace_path)
            return
        previous = n.idle_previous.copy()
        knots = pose_knots(policy)
        move_ticks = round(move_seconds / POLICY_DT)
        n.rows = []
        for tick in range(move_ticks):
            previous = pattern(policy, knots, tick * POLICY_DT / policy[0] % 1.,
                               sense(w), previous, True, n.lower, n.upper)
            w.step(previous, n.record)
        self.movement = np.asarray(n.rows)
        self.onset = w.snapshot()
        self.previous = previous
        self.input_hash = None

    def _load_onset(self, trace_path):
        w = self.replay.world
        with np.load(trace_path, allow_pickle=False) as trace:
            targets = trace["targets"]
            commands = trace["actor_commands"][:, 0]
            positive = np.flatnonzero(commands > 0.)
            if not len(positive) or positive[-1] == len(commands) - 1:
                raise ValueError(f"Trace has no complete qualified motion-to-stop onset: {trace_path}")
            onset = positive[-1] + 1
            w.reset(qpos=trace["qpos"][0], hot=w.hot)
            for target in targets[:onset]:
                w.step(target)
            np.testing.assert_array_equal(w.data.qpos, trace["qpos"][4 * onset])
            np.testing.assert_array_equal(w.data.qvel, trace["qvel"][4 * onset - 1])
            self.onset = w.snapshot()
            self.previous = targets[onset - 1].copy()
            self.input_hash = digest(trace_path)

    def run(self, settle, stop_seconds):
        n = self.replay
        w = n.world
        w.restore(self.onset)
        previous = self.previous.copy()
        n.rows = []
        count = round(stop_seconds / POLICY_DT)
        for _ in range(count):
            obs = observation(w, previous)
            previous = stop_target(obs, previous, settle, n.lower, n.upper)
            w.step(previous, n.record)
            row = n.rows[-1]
            if row[7] < .65 or row[3] < .16 or row[9] > 5. or row[10] < -.01:
                break
        a = np.asarray(n.rows)
        tail = a[-min(200, len(a)):]
        full = len(a) == 4 * count
        sway = np.linalg.norm(tail[:, 1:3] - tail[0, 1:3], axis=1).max()
        body_weight = w.spec.mass * abs(w.model.opt.gravity[2])
        support = (tail[:, 4:6].min(axis=1) >= .08 * body_weight).mean()
        speed = np.linalg.norm(np.diff(tail[:, 1:3], axis=0) / .005, axis=1)
        rms = np.sqrt(np.mean(np.square(speed)))
        legal = bool(full and a[:, 7].min() >= .70 and a[:, 8].max() <= .001
                     and a[:, 9].max() <= .5 and a[:, 10].min() >= -1.e-6)
        still = bool(rms <= .04 and sway <= .05 and support >= .95)
        score = (4. * len(a) / (4 * count) + 2. * legal + 2. * still + 1.5 * a[:, 7].min()
                 + support - 4. * sway - rms - 4. * min(.2, a[:, 8].max()))
        return dict(score=float(score), pass_cpu_stop=legal and still, complete=full,
                    input_trace_sha256=self.input_hash,
                    max_range_excess_rad=float(a[:, 8].max()), min_up=float(a[:, 7].min()),
                    peak_forbidden_n=float(a[:, 9].max()), min_self_m=float(a[:, 10].min()),
                    rms_stop_m_s=float(rms), still_drift_m=float(sway), bilateral_support=float(support))


REPLAYS = []


def init_worker(policy, move_seconds, cases):
    REPLAYS[:] = [StopReplay(mass, hot, policy, move_seconds, path) for mass, hot, path in cases]


def evaluate_trial(args):
    settle, seconds = args
    return [replay.run(settle, seconds) for replay in REPLAYS]


def find(args):
    motion = read_params(args.policy)
    rng = np.random.default_rng(args.seed)
    mean = CENTER.copy()
    std = (HIGH - LOW) * .23
    elite = mean.copy()
    if args.trace_matrix:
        cases = tuple((mass, hot, args.trace_matrix / f"{mass}_{condition}_{start}" / "trace.npz")
                      for mass in args.mass or ("light", "heavy")
                      for condition, hot in (("cold", False), ("hot", True))
                      for start in ("nominal", "perturbed"))
    else:
        cases = tuple((mass, hot, None) for mass in args.mass for hot in (False, True)) if args.mass else (("light", False, None),)
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork"),
                             initializer=init_worker, initargs=(motion, args.move_seconds, cases)) as pool:
        for gen in range(args.generations):
            population = np.clip(mean + std * rng.standard_normal((args.population, len(mean))), LOW, HIGH)
            population[0], population[1] = elite, mean
            results = list(pool.map(evaluate_trial, ((p, args.stop_seconds) for p in population)))
            ranks = sorted(range(len(population)), key=lambda k: (
                sum(r["pass_cpu_stop"] for r in results[k]),
                np.mean([r["score"] for r in results[k]]) + .5 * min(r["score"] for r in results[k])), reverse=True)
            elite = population[ranks[0]].copy()
            best = results[ranks[0]]
            cohort = population[ranks[:max(3, len(ranks) // 6)]]
            mean = .18 * mean + .82 * cohort.mean(axis=0)
            std = np.maximum((HIGH - LOW) * .035, .34 * std + .66 * cohort.std(axis=0))
            summary = {"motion_policy": str(args.policy.resolve()), "motion_sha256": digest(args.policy),
                       "onset_source": "verified native ONNX trace replay" if args.trace_matrix else "native pattern replay",
                       "move_seconds": args.move_seconds, "stop_seconds": args.stop_seconds,
                       "params": elite.tolist(), "names": NAMES,
                       "cases": [{"mass": mass, "hot": hot, "trace": str(trace) if trace else None, **row}
                                 for (mass, hot, trace), row in zip(cases, best, strict=True)]}
            write_json(args.output / "settle.json", summary)
            passed = sum(row["pass_cpu_stop"] for row in best)
            max_rom = max(row["max_range_excess_rad"] for row in best)
            print(f"stop fit {gen + 1}: {passed}/{len(best)} passed, worst ROM excess {max_rom:.6g} rad",
                  flush=True)
            if all(row["pass_cpu_stop"] for row in best):
                break
    export(args.policy, args.output / "settle.json", args.output / "actor.onnx", args.command)


def export(policy, settle, output, command):
    import onnx
    import onnxruntime as ort

    motion = read_params(policy)
    params = np.asarray(json.loads(settle.read_text())["params"], dtype=np.float64)
    if params.shape != CENTER.shape or not np.isfinite(params).all():
        raise ValueError("Invalid stop parameters")
    n = NativeSearch()
    spec = n.world.spec
    controller = StopActor(spec, motion, params).eval()
    rng = np.random.default_rng(27025)
    obs = rng.normal(0., .4, (128, 63)).astype(np.float32)
    obs[:, 2] = .97
    obs[0, 45:] = spec.neutral
    encoded = np.zeros((len(obs), 3), dtype=np.float32)
    phase = rng.uniform(0., math.tau, len(obs))
    encoded[:, 1] = np.sin(phase)
    encoded[:, 2] = np.cos(phase)
    encoded[64:, 0] = command
    inputs = torch.from_numpy(obs), torch.from_numpy(encoded)
    with torch.inference_mode():
        model = controller(*inputs).numpy()
        original = controller.motion(*inputs).numpy()
    np.testing.assert_array_equal(model[64:], original[64:])
    np.testing.assert_array_equal(model[0], original[0])
    reference = np.vstack([stop_target(x, x[45:], params, n.lower, n.upper) for x in obs[:64]])
    np.testing.assert_allclose(model[:64], reference, atol=2.e-6, rtol=0.)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hop-stop-", dir=output.parent) as temporary:
        pending = Path(temporary) / output.name
        torch.onnx.export(controller, inputs, pending, input_names=["input1", "input2"],
                          output_names=["targets"], opset_version=17, dynamo=False,
                          dynamic_axes={key: {0: "N"} for key in ("input1", "input2", "targets")})
        artifact = onnx.load(pending)
        onnx.helper.set_model_props(artifact, {
            "hop_clock_hz": str(1. / motion[0]), "hop_command_mps": str(command),
            "hop_clock_initial_phase_rad": "0", "policy_dt_s": str(POLICY_DT),
            "joint_order": json.dumps(spec.names), "output_unit": "absolute radians",
            "source_motion_sha256": digest(policy), "source_stop_sha256": digest(settle),
            "stop_policy": "closed-loop landing into a supported crouch",
        })
        onnx.checker.check_model(artifact)
        onnx.save(artifact, pending)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        runtime = ort.InferenceSession(str(pending), sess_options=options, providers=["CPUExecutionProvider"])
        actual = runtime.run(None, {"input1": obs, "input2": encoded})[0]
        np.testing.assert_allclose(actual, model, atol=2.e-6, rtol=0.)
        pending.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settle", type=Path, help="Export these fitted parameters without searching")
    parser.add_argument("--trace-matrix", type=Path, help="Replay all canonical native evaluator traces to the exact stop onset")
    parser.add_argument("--move-seconds", type=float, default=8.)
    parser.add_argument("--stop-seconds", type=float, default=4.)
    parser.add_argument("--command", type=float, default=.30)
    parser.add_argument("--seed", type=int, default=4021)
    parser.add_argument("--mass", choices=("light", "heavy"), action="append")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--population", type=int, default=54)
    parser.add_argument("--generations", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.settle:
        export(args.policy, args.settle, args.output, args.command)
    else:
        find(args)


if __name__ == "__main__":
    main()
