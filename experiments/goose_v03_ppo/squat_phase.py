"""Fit and replay the R3 squat actor with an independent 50 Hz command clock."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
import torch

from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, verify_bundle, write_json, write_npz
from .policy import body_vector
from .squat_teacher_bank import first_fault, perturbed_start
from .teacher import CASES, FoldEvidence, commands

START_PHASE = -.8
TICKS = 550
FEEDBACK_LIMIT = .055
AXES = 18
YAW = 0
BEAK = 5
MASSES = ("light", "heavy")


def measure_state(spec, qpos, qvel):
    return np.concatenate((qpos[..., spec.qpos_adr], qvel[..., spec.qvel_adr]), axis=-1)


def spline_weights(samples):
    # Cardinal cubic B-spline at the clock knots gives a tridiagonal system.
    # At either endpoint tie the exterior coefficient to the immediate interior.
    count = len(samples)
    band = np.tile(np.array([1., 4., 1.])[:, None], (1, count))
    band[0, 1] = 2.
    band[2, -2] = 2.
    solved = solve_banded((1, 1), band, 6. * samples)
    return np.concatenate((solved[1:2], solved, solved[-2:-1]), axis=0)


def bound_clip(values, low, high):
    return torch.maximum(torch.minimum(values, high), low)


class SquatPhaseActor(torch.nn.Module):
    """Dispatch clock + installed variant + yaw request + encoder state to radian targets."""

    def __init__(self, prior, state_curves, feedback, ranges, common=False, knee_inset=False):
        super().__init__()
        for name, array in (("prior", prior), ("state_curves", state_curves),
                            ("feedback", feedback), ("lower", ranges[:, 0]), ("upper", ranges[:, 1])):
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float32))
        self.common = common
        self.knee_inset = knee_inset
        self.register_buffer("offsets", torch.arange(4, dtype=torch.long))
        self.register_buffer("yaw_axis", torch.as_tensor(np.eye(AXES)[YAW], dtype=torch.float32))
        active = np.ones(AXES, dtype=np.float32)
        active[BEAK] = 0.
        self.register_buffer("active", torch.from_numpy(active))
        if knee_inset:
            direction = np.zeros(AXES, dtype=np.float32)
            direction[[9, 15]] = [1., -1.]
            self.register_buffer("knee_direction", torch.from_numpy(direction))

    def forward(self, command, encoders):
        tick = (command[:, 0] / POLICY_DT).clamp(0., TICKS - 1.)
        index = tick.floor().long().clamp(max=TICKS - 2)
        fraction = tick - index
        weights = torch.stack(((1. - fraction)**3, 4. - 6.*fraction**2 + 3.*fraction**3,
                               1. + 3.*fraction + 3.*fraction**2 - 3.*fraction**3, fraction**3), -1) / 6.
        knot_indices = index[:, None] + self.offsets
        if self.common:
            yaw = command[:, 1:2]
            mass = torch.full_like(yaw, .5)
        else:
            yaw = command[:, 2:3]
            mass = command[:, 1:2].clamp(0., 1.)
        prior = self.interpolate(self.prior, knot_indices, weights, mass)
        predicted = self.interpolate(self.state_curves, knot_indices, weights, mass)
        pos, rate = (encoders - predicted).split(AXES, dim=1)
        correction = (pos*self.feedback[0] + rate*self.feedback[1]).clamp(-FEEDBACK_LIMIT, FEEDBACK_LIMIT)
        yaw = yaw.clamp(-np.pi/12, np.pi/12)
        targets = (prior + correction + yaw*self.yaw_axis) * self.active
        if self.knee_inset:
            # Use the measured neutral-stand inset, then fade before descent.
            fade = ((.8 - command[:, :1]) / .4).clamp(0., 1.)
            inset = .0045 * fade**2 * (3. - 2.*fade)
            direction = self.knee_direction
            missing = (inset - targets * direction).clamp(min=0.)
            targets = targets + missing * direction
        return bound_clip(targets, self.lower, self.upper)

    @staticmethod
    def interpolate(curves, indices, weights, mass):
        sampled = (curves[:, indices] * weights[None, :, :, None]).sum(dim=2)
        return sampled[0] + mass*(sampled[1] - sampled[0])


def load_nominal(path, spec):
    with np.load(path, allow_pickle=False) as trace:
        phase = trace["phase"]
        np.testing.assert_allclose(phase, START_PHASE + np.arange(TICKS)*POLICY_DT, rtol=0, atol=1.e-8)
        targets = trace["targets"].copy()
        if np.any(targets[:, BEAK] != 0.) or spec.neutral[BEAK] != 0.:
            raise ValueError("Quiet squat requires a zero unrequested beak target")
        targets[:, YAW] -= trace["command"][:, 8]
        state = measure_state(spec, trace["qpos"][:-1], trace["qvel"][:-1])
    return targets, state


def fit_feedback(bank, nominal, specs):
    state_deltas, target_deltas = [], []
    sources = sorted(bank.glob("*_feedback_*.npz"))
    if not sources:
        raise ValueError("Cannot fit feedback without passing disturbed trajectories")
    for path in sources:
        key = "_".join(path.stem.split("_")[:2])
        targets, center = nominal[key]
        with np.load(path, allow_pickle=False) as trace:
            state = measure_state(specs[key.split("_")[0]], trace["qpos"][:-1], trace["qvel"][:-1])
            action = trace["targets"].copy()
            action[:, YAW] -= trace["command"][:, 8]
        state_deltas.append(state - center)
        target_deltas.append(action - targets)
    pos, rate = np.split(np.concatenate(state_deltas), 2, axis=1)
    labels = np.concatenate(target_deltas)
    # Joint-local feedback prevents learning cross-axis spurious correlations.
    coeff = np.zeros((2, AXES))
    prediction = np.zeros_like(labels)
    for axis in range(AXES):
        design = np.column_stack((pos[:, axis], rate[:, axis]))
        observable = np.linalg.norm(design, axis=0)
        if axis == BEAK or min(observable) < 1.e-6:
            continue
        scaled = design / observable
        lhs = scaled.T @ scaled + np.eye(2)*1.e-5
        coeff[:, axis] = np.linalg.solve(lhs, scaled.T @ labels[:, axis]) / observable
        prediction[:, axis] = design @ coeff[:, axis]
    return coeff, {
        "training_trace_count": len(sources),
        "training_receipts": {path.name: digest(path) for path in sources},
        "active_joint_residual_rmse_rad": float(
            np.sqrt(np.mean(np.delete(prediction-labels, BEAK, axis=1)**2))),
        "active_joint_zero_feedback_rmse_rad": float(np.sqrt(np.mean(np.delete(labels, BEAK, axis=1)**2))),
        "position_gain_rad_per_rad": coeff[0].tolist(),
        "rate_gain_rad_per_rad_s": coeff[1].tolist(),
    }


def export(actor, path):
    torch.onnx.export(actor, (torch.zeros(1, 2 if actor.common else 3), torch.zeros(1, 2*AXES)), str(path),
                      input_names=["command", "encoders"], output_names=["targets"],
                      dynamic_axes={"command": {0: "batch"}, "encoders": {0: "batch"}, "targets": {0: "batch"}},
                      dynamo=False, opset_version=17)


def train(teacher, bank, output):
    specs = {mass: NativeWorld(mass).spec for mass in MASSES}
    np.testing.assert_array_equal(specs["light"].command_ranges, specs["heavy"].command_ranges)
    nominal = {f"{mass}_{'hot' if hot else 'cold'}":
               load_nominal(teacher / f"{mass}_{'hot' if hot else 'cold'}.npz", specs[mass])
               for mass, hot in CASES}
    prior, state_curves = [], []
    for mass in MASSES:
        cold_actions, cold_state = nominal[f"{mass}_cold"]
        hot_actions, hot_state = nominal[f"{mass}_hot"]
        np.testing.assert_array_equal(cold_actions, hot_actions)
        prior.append(spline_weights(cold_actions))
        state_curves.append(spline_weights((cold_state + hot_state)/2.))
    feedback, metrics = fit_feedback(bank, nominal, specs)
    prior = np.stack(prior)
    state_curves = np.stack(state_curves)
    ranges = specs["light"].command_ranges
    parameters = output/"parameters.npz"
    weights = {"prior": prior, "state_curves": state_curves, "feedback": feedback, "ranges": ranges}
    if parameters.exists():
        with np.load(parameters, allow_pickle=False) as existing:
            for key, array in weights.items():
                np.testing.assert_array_equal(existing[key], array,
                                              err_msg="Use a new output directory when training inputs change")
    else:
        write_npz(parameters, **weights)
    receipt = output/"training.json"
    saved_hashes = json.loads(receipt.read_text())["artifacts"] if receipt.exists() else {}
    actors = []
    for name, coefficients in (("prior", np.zeros_like(feedback)), ("feedback", feedback)):
        for common, knee_inset in ((False, False), (True, False), (True, True)):
            prefix = "common_guarded_" if knee_inset else "common_" if common else ""
            filename = f"{prefix}{name}.onnx"
            path = output/filename
            if path.exists():
                if saved_hashes.get(filename) != digest(path):
                    raise ValueError(f"Existing ONNX actor differs from its receipt: {path}")
            else:
                export(SquatPhaseActor(prior, state_curves, coefficients, ranges, common, knee_inset), path)
            actors.append(filename)
    yaw_independent = feedback.copy()
    yaw_independent[:, YAW] = 0.
    direct_yaw = output/"common_guarded_direct_yaw.onnx"
    if direct_yaw.exists():
        if saved_hashes.get(direct_yaw.name) != digest(direct_yaw):
            raise ValueError(f"Existing ONNX actor differs from its receipt: {direct_yaw}")
    else:
        export(SquatPhaseActor(prior, state_curves, yaw_independent, ranges, True, True), direct_yaw)
    actors.append(direct_yaw.name)
    write_json(output/"training.json", {
        "teacher_receipts": {key: digest(teacher/f"{key}.npz") for key in nominal},
        "artifacts": {name: digest(output/name) for name in (*actors, "parameters.npz")},
        "feedback": metrics,
        "deployment": {"tick_s": POLICY_DT, "duration_s": TICKS*POLICY_DT, "command": [
            "elapsed seconds from start of the command", "installed platform variant (light 0, heavy 1)",
            "neck yaw request in radians"],
            "common_actor_command": ["elapsed seconds from start of the command", "neck yaw request in radians"],
            "encoders": ["18 absolute joint angles in radians",
            "18 joint velocities in radians per second"], "targets": "18 absolute radian position targets",
            "clock_windows_s": {"settling": [0., .8], "descent": [.8, 5.4],
                                "verified_hold": [5.4, 7.4], "rise_and_settle": [7.4, 11.]},
            "scope": "finite full leg squat cycle from neutral at 50Hz; yaw loads qualified on the scripted request",
            "axis_order": list(specs["light"].names),
            "guard": "common_guarded actors inset each knee by up to 0.0045 rad during initial settling",
            "direct_yaw": "Apply requested yaw and the fitted feedforward bias. The axis uses native actuator PD without phase-relative encoder correction."},
    })


def reset_state(world, seed, amplitude, keep_beak_neutral):
    qpos, qvel = perturbed_start(world, seed, amplitude)
    if keep_beak_neutral:
        for name in ("beak_hinge", "beak_input_rotor", "beak_coupler_link"):
            joint = world.model.joint(name)
            qpos[joint.qposadr[0]] = world.spec.stand[joint.qposadr[0]]
            qvel[joint.dofadr[0]] = 0.
    return qpos, qvel


def replay(job):
    import onnxruntime as ort

    actor, output, mass, hot, seed, amplitude, push_n, tag, variant = job
    world = NativeWorld(mass, hot)
    keep_beak_neutral = tag in ("guarded_closed_beak", "guarded_yaw_orders", "independent_yaw")
    world.reset(*reset_state(world, seed, amplitude, keep_beak_neutral))
    evidence = FoldEvidence(world)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(actor), sess_options=opts, providers=["CPUExecutionProvider"])
    force_angle = np.random.default_rng(seed).uniform(-np.pi, np.pi)
    force = np.zeros_like(world.data.xfrc_applied)
    force[evidence.torso, :2] = push_n*np.array([np.cos(force_angle), np.sin(force_angle)])
    push_at = [1.0, 3.5, 4.5, 7.5][seed % 4] if push_n else None
    phase = START_PHASE + np.arange(TICKS)*POLICY_DT
    yaw_offset = (np.random.default_rng(seed + 13009).uniform(-.07, .07)
                  if tag in ("guarded_fresh", "guarded_closed_beak", "guarded_yaw_orders", "independent_yaw") else 0.)
    yaw_sign = -1. if tag in ("guarded_yaw_orders", "independent_yaw") and seed % 2 else 1.
    yaw = yaw_sign*commands(phase + yaw_offset)[:, 8]
    inputs = np.column_stack((np.arange(TICKS)*POLICY_DT, np.full(TICKS, variant), yaw))
    input_spec = {node.name: node.shape[1] for node in session.get_inputs()}
    has_balance = "balance" in input_spec
    expected = {"command": input_spec.get("command"), "encoders": 2*AXES}
    if has_balance:
        expected["balance"] = 6
    if input_spec != expected or input_spec["command"] not in (2, 3):
        raise ValueError(f"Squat ONNX has an unsupported input contract: {input_spec}")
    if input_spec["command"] == 2:
        inputs = inputs[:, [0, 2]]
    state = [world.data.qpos.copy()]
    target = []
    for tick, features in enumerate(inputs.astype(np.float32)):
        encoders = measure_state(world.spec, world.data.qpos, world.data.qvel).astype(np.float32)
        feed = {"command": features[None], "encoders": encoders[None]}
        if has_balance:
            quaternion = torch.tensor(world.data.qpos[3:7], dtype=torch.float32)
            gravity = body_vector(quaternion, quaternion.new_tensor([0., 0., -1.]))
            gyro = world.data.qvel[3:6].astype(np.float32)
            feed["balance"] = np.concatenate((gravity.numpy(), gyro))[None]
        action = session.run(["targets"], feed)[0][0]
        if action[BEAK] != 0.:
            raise ValueError("ONNX requested nonzero unrequested beak target")
        wrench = force if push_at is not None and push_at <= phase[tick] < push_at + .119 else None
        world.step(action, evidence, wrench=wrench)
        state.append(world.data.qpos.copy())
        target.append(action)
    raw, summary = evidence.summarize(phase, world.steps)
    key = f"{mass}_{'hot' if hot else 'cold'}"
    destination = output / tag / f"{actor.stem}_{key}_{seed}_a{amplitude:g}_p{push_n:g}_v{variant:g}.npz"
    write_npz(destination, phase=phase, command=inputs, qpos=state, targets=target, substeps=raw)
    return {**summary, "world": key, "seed": seed, "reset_amplitude": amplitude,
            "push_force_n": push_n, "yaw_clock_offset_s": yaw_offset, "yaw_order_sign": yaw_sign,
            "keep_beak_neutral": keep_beak_neutral,
            "push_elapsed_s": (push_at - START_PHASE) if push_at is not None else None,
            "actor": actor.name, "actor_sha256": digest(actor), "variant": variant,
            "first_fault": first_fault(raw), "trace": str(destination), "trace_sha256": digest(destination)}


def run_matrix(output, actors, tests, workers):
    jobs = [(output/name, output, mass, hot, seed, amplitude, push, tag,
             MASSES.index(mass) if variant is None else variant)
            for name in actors for mass, hot in CASES
            for seed, amplitude, push, tag, variant in tests]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(replay, jobs):
            rows.append(result)
            print(result["actor"], result["world"], result["seed"], result["reset_amplitude"],
                  result["push_force_n"], result["variant"], result["pass"],
                  result["hold_substeps"], result["first_fault"], flush=True)
    return {"passed": sum(r["pass"] for r in rows), "trials": len(rows), "rows": rows}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "nominal", "heldout", "midpoint", "common_nominal",
                                         "common_heldout", "guarded_nominal", "guarded_diagnostic",
                                         "guarded_fresh", "guarded_closed_beak", "guarded_yaw_orders", "independent_yaw",
                                         "independent_yaw_nominal"])
    parser.add_argument("--output", type=Path, default=OUTPUT/"squat_phase_round2")
    parser.add_argument("--teacher", type=Path, default=OUTPUT/"squat_quiet_teacher")
    parser.add_argument("--bank", type=Path, default=OUTPUT/"squat_push_teacher")
    parser.add_argument("--actor", type=Path, help="Replay an external compatible ONNX actor")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    args = parser.parse_args()
    verify_bundle()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        train(args.teacher, args.bank, args.output)
        return
    actors = ["prior.onnx", "feedback.onnx"]
    if args.stage.startswith("common_"):
        actors = ["common_prior.onnx", "common_feedback.onnx"]
    if args.stage.startswith("guarded_"):
        actors = ["common_guarded_prior.onnx", "common_guarded_feedback.onnx"]
    variant = .5 if args.stage.startswith(("common_", "guarded_")) else None
    if args.stage in ("nominal", "common_nominal", "guarded_nominal"):
        cases = [(0, 0., 0., args.stage, variant)]
    elif args.stage in ("heldout", "common_heldout"):
        cases = [(seed, amplitude, push, args.stage, variant) for seed in range(204, 212)
                 for amplitude, push in ((1., 0.), (1., 12.), (1., 25.))]
    elif args.stage == "guarded_diagnostic":
        cases = [(205, 1., 25., args.stage, variant)]
    elif args.stage == "guarded_fresh":
        cases = [(seed, amplitude, push, args.stage, variant) for seed in range(420, 432)
                 for amplitude, push in ((1., 0.), (1., 25.))]
    elif args.stage == "guarded_closed_beak":
        cases = [(seed, amplitude, push, args.stage, variant) for seed in range(608, 620)
                 for amplitude, push in ((1., 0.), (1., 25.))]
    elif args.stage == "guarded_yaw_orders":
        actors = ["common_guarded_feedback.onnx"]
        cases = [(seed, 1., 25., args.stage, variant) for seed in range(812, 820)]
    elif args.stage.startswith("independent_yaw"):
        actors = ["common_guarded_direct_yaw.onnx"]
        cases = ([(0, 0., 0., args.stage, .5)] if args.stage.endswith("nominal") else
                 [(seed, 1., push, args.stage, .5) for seed in range(900, 912) for push in (0., 25.)])
    else:
        cases = [(0, 0., 0., "midpoint", .5)]
    report = args.stage
    if args.actor:
        actor_path = args.actor.resolve(strict=True)
        actors = [actor_path]
        report = f"{actor_path.stem}_{report}"
    results = run_matrix(args.output, actors, cases, args.workers)
    write_json(args.output/f"{report}.json", results)


if __name__ == "__main__":
    main()
