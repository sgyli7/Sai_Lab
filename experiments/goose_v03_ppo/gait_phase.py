"""Fit and replay a finite native gait prior from an evidence-pinned action trace."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, measure
from .gait_retarget import SIDES, feet, measured_step
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, source_identity, write_json, write_npz
from .squat_phase import BEAK, bound_clip, measure_state

OUT = OUTPUT / "gait_phase_round2"
CORNERS = tuple((mass, hot) for mass in ("light", "heavy") for hot in (False, True))


class GaitPhaseActor(torch.nn.Module):
    """Embedded finite cubic prior with bounded encoder tracking."""

    def __init__(self, targets, encoders, ranges, gains, limit):
        super().__init__()
        self.ticks = len(targets)
        self.limit = limit
        for name, array in (("target_knots", targets), ("encoder_knots", encoders),
                            ("target_slopes", np.gradient(targets, axis=0)),
                            ("encoder_slopes", np.gradient(encoders, axis=0)),
                            ("lower", ranges[:, 0]), ("upper", ranges[:, 1]), ("gains", gains)):
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float64))
        mask = np.ones(18)
        mask[BEAK] = 0.
        self.register_buffer("closed_beak", torch.from_numpy(mask))

    @staticmethod
    def interpolate(knots, slopes, index, fraction):
        f = fraction[:, None]
        f2, f3 = f*f, f*f*f
        return ((2*f3-3*f2+1)*knots[index] + (f3-2*f2+f)*slopes[index]
                + (-2*f3+3*f2)*knots[index+1] + (f3-f2)*slopes[index+1])

    def forward(self, command, encoders):
        tick = (command[:, 0] / POLICY_DT).clamp(0., self.ticks - 1.)
        nearest = tick.round()
        tick = torch.where((tick-nearest).abs() <= 1.e-9, nearest, tick)
        idx = tick.floor().long().clamp(max=self.ticks - 2)
        f = tick - idx
        targets = self.interpolate(self.target_knots, self.target_slopes, idx, f)
        center = self.interpolate(self.encoder_knots, self.encoder_slopes, idx, f)
        error = (encoders - center).reshape(-1, 2, 18)
        delta = (error*self.gains).sum(dim=1).clamp(-self.limit, self.limit)
        return bound_clip((targets + delta)*self.closed_beak, self.lower, self.upper)


def source_tape(path, world):
    with np.load(path, allow_pickle=False) as data:
        targets = data["targets"]
        n = len(targets)
        if targets.shape != (n, 18) or n < 2 or not np.isfinite(targets).all():
            raise ValueError("Expected at least two finite native action18 targets")
        if not np.all(targets[:, BEAK] == 0.):
            raise ValueError("Expected a physically evidenced closed-beak gait trace")
        q, v = data["qpos"], data["qvel"]
        if len(q) == SUBSTEPS*n and len(v) == len(q):
            pre_q = data["pre_qpos"][::SUBSTEPS].copy()
            pre_v = np.vstack((np.zeros(world.model.nv), v[SUBSTEPS-1:-1:SUBSTEPS]))
            final_q, final_v = q[-1], v[-1]
        elif len(q) == n+1 and len(v) == n+1:
            pre_q, pre_v = q[:-1], v[:-1]
            final_q, final_v = q[-1], v[-1]
        else:
            raise ValueError("Expected either N+1 control states or all four physical states per target")
    if (pre_q.shape != (n, world.model.nq) or pre_v.shape != (n, world.model.nv)
            or not np.isfinite(pre_q).all() or not np.isfinite(pre_v).all()
            or not np.array_equal(pre_q[0], world.data.qpos) or not np.array_equal(pre_v[0], world.data.qvel)):
        raise ValueError("Tape must start at the native neutral reset with physical pre-step states")
    return targets, pre_q, pre_v, final_q, final_v


def landing_events(trace, positions, windows):
    reports = []
    for foot, start, end in windows:
        begin, stop = round(start/PHYSICS_DT), round(end/PHYSICS_DT)
        rows = trace.rows[begin:stop]
        side = SIDES.index(foot)
        report = measured_step(positions[begin:stop], rows, side)
        if "touchdown_s" in report:
            report["touchdown_solved_s"] = report["touchdown_s"] + PHYSICS_DT
        reports.append(report)
    return reports


def landing_window(raw):
    try:
        foot, start, end = raw.split(",")
        window = foot, float(start), float(end)
    except ValueError as exc:
        raise ValueError("Expected a window in foot,start_seconds,end_seconds format") from exc
    if foot not in SIDES or not 0. <= window[1] < window[2]:
        raise ValueError("Invalid side or window range")
    return window


def rollout(world, count, actor, output, windows, reference=None):
    trace = RawTrace(world)
    initial = world.snapshot()
    poses, velocities, actions, positions = [world.data.qpos.copy()], [world.data.qvel.copy()], [], []

    def observe(plant, before, record):
        trace(plant, before, record)
        samples, _ = feet(trace.scratch, trace.sites)
        positions.append(samples)

    for tick in range(count):
        state = measure_state(world.spec, world.data.qpos, world.data.qvel)
        action = actor(tick, state)
        if action[BEAK] != 0.:
            raise ValueError("Native gait encoder requested a nonzero beak target")
        world.step(action, observe)
        actions.append(action)
        poses.append(world.data.qpos.copy())
        velocities.append(world.data.qvel.copy())

    data = trace.arrays()
    positions = np.array(positions)
    final = world.snapshot()
    evidence = {
        "safety": score_safety(trace, world.spec),
        "first_fault": first_safety_fault(trace, world.spec),
        "landings": landing_events(trace, positions, windows),
        "settled": measure(trace, positions, data["com"][0]),
        "com_delta_mm": (1000*(data["com"][-1] - data["com"][0])).tolist(),
        "initial_drive": initial["drive"], "final_drive": final["drive"],
        "initial_steps": initial["steps"], "final_steps": final["steps"],
    }
    if reference is not None:
        target_ref, pre_q, pre_v, final_q, final_v = reference
        evidence["fit_error_rad"] = float(np.max(np.abs(actions-target_ref)))
        evidence["physical_reference_exact"] = bool(np.array_equal(poses[:-1], pre_q)
                                                      and np.array_equal(velocities[:-1], pre_v)
                                                      and np.array_equal(poses[-1], final_q)
                                                      and np.array_equal(velocities[-1], final_v))
        evidence["physical_reference_max_pos_error"] = float(np.max(np.abs(poses[:-1] - pre_q)))
    write_npz(output, **data, control_qpos=poses, control_qvel=velocities, targets=actions, sole_position=positions,
              initial_integration=initial["integration"], final_integration=final["integration"])
    evidence["trace"] = str(output)
    evidence["trace_sha256"] = digest(output)
    return evidence


def fit(source, expected_sha, output, windows, diagnostic, encoder_feedback=True):
    source_sha = digest(source)
    if source_sha != expected_sha:
        raise ValueError("Source tape SHA-256 differs from the explicit input receipt")
    world = NativeWorld()
    reference = source_tape(source, world)
    targets, q, v, *_ = reference
    if any(round(end/PHYSICS_DT) > SUBSTEPS*len(targets) or end - start < PHYSICS_DT
           for _, start, end in windows):
        raise ValueError("Landing window outside the native tape")
    if any(a[0] == b[0] or a[2] > b[1] for a, b in zip(windows, windows[1:])):
        raise ValueError("Expected chronological nonoverlapping alternating landing windows")
    source_evidence = rollout(world, len(targets), lambda tick, _: targets[tick],
                              output/"source_replay.npz", windows, reference)
    if not source_evidence["physical_reference_exact"] or not source_evidence["safety"]["pass"]:
        raise ValueError("Source native replay differs or violates physical safety")
    landings = source_evidence["landings"]
    if not all(step.get("genuine_step", False) for step in landings):
        raise ValueError("Source replay did not verify the requested alternating landings")
    if not diagnostic and (source_evidence["settled"]["bilateral_fraction"] != 1.
                           or source_evidence["settled"]["min_com_forward_mm"] <= 5.):
        raise ValueError("Source did not verify a forward retained stable end")
    enc = measure_state(world.spec, q, v)
    target_knots, encoder_knots = targets, enc
    gains = np.zeros((2, 18))
    if encoder_feedback:
        gains[:, 6:] = np.array([[-.08], [-.002]])
    ranges = world.spec.command_ranges
    actor = GaitPhaseActor(target_knots, encoder_knots, ranges, gains, .012)
    path = output/"actor.onnx"
    if path.exists():
        raise FileExistsError(f"Use a fresh output directory for another fit: {path}")
    torch.onnx.export(actor, (torch.zeros(1, 1, dtype=torch.float64), torch.zeros(1, 36, dtype=torch.float64)), str(path),
                      input_names=["command", "encoders"], output_names=["targets"], dynamo=False,
                      dynamic_axes={"command": {0: "batch"}, "encoders": {0: "batch"}, "targets": {0: "batch"}},
                      opset_version=17)
    write_npz(output/"parameters.npz", target_knots=target_knots, encoder_knots=encoder_knots,
              ranges=ranges, gains=gains, tracking_limit_rad=.012)
    write_json(output/"policy.json", {
        "diagnostic": diagnostic, "scope": "Fixed finite action sequence from native neutral",
        "source": str(source), "source_sha256": source_sha, "source_native_replay": source_evidence,
        "landing_windows": windows, "ticks": len(targets), "period_s": POLICY_DT,
        "actor_sha256": digest(path), "parameters_sha256": digest(output/"parameters.npz"),
        "command": ["elapsed seconds"], "encoders": ["18 absolute positions rad", "18 velocities rad/s"],
        "targets": "18 absolute position targets in rad", "tensor_dtype": "float64",
        "spline": "interpolatory cubic Hermite; preserve source samples at the 50 Hz knots", "axis_order": list(world.spec.names),
        "tracking": ("Preset bounded leg encoder tracking around the fitted native pre-state curve"
                     if encoder_feedback else "Fixed reference with encoder correction disabled"),
        "plant_identity": source_identity("light"),
    })
    return reference


def replay(output, reference=None, mass="light", hot=False):
    metadata = json.loads((output/"policy.json").read_text())
    path = output/"actor.onnx"
    if digest(path) != metadata["actor_sha256"] or metadata["plant_identity"] != source_identity("light"):
        raise ValueError("Actor or native plant receipt mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    actor = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def act(tick, state):
        feed = {"command": np.array([[tick*POLICY_DT]], dtype=np.float64),
                "encoders": state.astype(np.float64)[None]}
        return actor.run(["targets"], feed)[0][0]

    case = f"{mass}_{'hot' if hot else 'cold'}"
    result = rollout(NativeWorld(mass, hot), metadata["ticks"], act,
                     output/f"onnx_{case}.npz", metadata["landing_windows"], reference)
    observed = [x["swing"] for x in result["landings"] if x.get("genuine_step", False)]
    expected = [x["swing"] for x in metadata["source_native_replay"]["landings"]]
    replay_matches = (result["safety"]["pass"] and observed == expected
                      and result["settled"]["bilateral_fraction"] == 1.
                      and result["settled"]["min_com_forward_mm"] > 5.)
    report = {
        "scope": "Finite learned-prior diagnostic from native neutral",
        "case": case, "replay_matches": replay_matches, "walking_cycle_qualified": False,
        "actor_sha256": digest(path), **result,
    }
    write_json(output/f"replay_{case}.json", report)
    print(f"{case}: finite ONNX {observed}, safety {result['safety']['pass']}, matched {replay_matches}", flush=True)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit-replay", "replay"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--landing", type=landing_window, action="append",
                        help="Evidence window specified as foot,start_seconds,end_seconds")
    parser.add_argument("--matrix", action="store_true", help="Exercise light/heavy and cold/hot")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--zero-encoder-feedback", action="store_true",
                        help="Preserve a reference already replayed on multiple model variants")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reference = None
    if args.stage == "fit-replay":
        if args.source is None or not args.source_sha256 or not args.landing:
            parser.error("Fit requires a source, expected SHA-256 and landing windows")
        if len(args.landing) < 4 and not args.diagnostic:
            parser.error("An incomplete sequence requires --diagnostic")
        args.output.mkdir(parents=True, exist_ok=True)
        reference = fit(args.source, args.source_sha256, args.output, args.landing, args.diagnostic,
                        encoder_feedback=not args.zero_encoder_feedback)
    cases = CORNERS if args.matrix else (CORNERS[0],)
    reports = [replay(args.output, reference if (mass, hot) == CORNERS[0] else None, mass, hot)
               for mass, hot in cases]
    passed = sum(r["replay_matches"] for r in reports)
    if args.matrix:
        write_json(args.output/"matrix.json", {"passed": passed, "cases": reports})
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
