"""Distill finite native preview corrections while preserving the exact nominal tape."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import json

import numpy as np
import torch
from torch import nn

from .gait_step_ppo import TWO_STEP, evaluate, features, frame_for, load_base
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json
from .policy import FRAME_DIM, HISTORY, N_JOINTS

ROOT = OUTPUT / "gait_predictive_round2"
BEGIN = 770
END = 885
MIN_CORRECTION = 1e-5
DEVELOPMENT = ("moderate_4_cold", "mild_5_hot")
INDEPENDENT = (
    ("light", False, "flat"), ("light", True, "flat"),
    ("light", False, "heldout-mild-6"), ("light", True, "heldout-moderate-7"),
)


def resolve_cases(path, dev_root, nominal_sha256):
    raw = json.loads(path.read_text())
    if raw["official_reference_sha256"] != nominal_sha256:
        raise ValueError("The training bank uses a different nominal source")
    cases = [{**item, "origin": "native training bank"} for item in raw["episodes"] if item["admitted"]]
    for name in DEVELOPMENT:
        folder = dev_root / name
        trace, report = folder / "trace.npz", folder / "report.json"
        if not trace.is_file() or not report.is_file():
            continue
        evidence = json.loads(report.read_text())
        if evidence["both_steps_recovered"]:
            cases.append({"case": [evidence["hot"], evidence["terrain"]["id"], evidence.get("spawn_seed")],
                          "trace": str(trace), "trace_sha256": digest(trace), "report": str(report),
                          "admitted": True, "origin": "development; used for training only"})
    return cases


def row_data(case, base, nominal_sha256, world):
    path = Path(case["trace"])
    report = Path(case["report"])
    proof = json.loads(report.read_text())
    if (digest(path) != case["trace_sha256"] or not proof["both_steps_recovered"]
        or not proof["safety"]["pass"] or proof["source_sha256"] != nominal_sha256
        or not proof["first_solve_preview_exact"] or proof["actual_first_fault"] is not None
        or case["case"] != [proof["hot"], proof["terrain"]["id"], proof.get("spawn_seed")]):
        raise ValueError(f"Missing complete native correction evidence: {path}")
    with np.load(path, allow_pickle=False) as trace:
        target, before = trace["targets"], trace["pre_qpos"][::SUBSTEPS]
        velocity = np.vstack((np.zeros(world.model.nv), trace["qvel"][SUBSTEPS-1:-1:SUBSTEPS]))
        np.testing.assert_allclose(trace["time"][::SUBSTEPS], np.arange(len(target))*POLICY_DT,
                                   atol=1e-8, rtol=0.)
        np.testing.assert_array_equal(before[0], trace["initial_qpos"])
    if target.shape != (TWO_STEP.ticks, N_JOINTS) or not (target[:, 5] == 0.).all():
        raise ValueError(f"Unexpected target stream: {path}")
    if not all(np.isfinite(x).all() for x in (target, before, velocity)):
        raise ValueError(f"Nonfinite teacher input: {path}")
    previous = np.vstack((world.spec.neutral, target[:-1]))
    selected = np.arange(BEGIN, END)
    frames = frame_for(world, *[torch.from_numpy(array) for array in (before, velocity, previous)])
    frame_ids = selected[:, None] - np.arange(HISTORY - 1, -1, -1)[None]
    elapsed = torch.as_tensor(selected[:, None]*POLICY_DT, dtype=torch.float64)
    history = frames[frame_ids]
    with torch.no_grad():
        expected = base(elapsed, history[:, -1, 6:42]).numpy()
    actual = target[selected]
    delta = actual - expected
    if np.any(abs(delta[:, :6]) > MIN_CORRECTION):
        raise ValueError("The selected corrections must target leg actuators")
    return {"elapsed": elapsed, "history": history, "delta": torch.from_numpy(delta[:, 6:]).float(),
            "positive": torch.from_numpy(np.abs(delta).max(axis=1) > MIN_CORRECTION),
            "receipt": {**case, "report_sha256": digest(report)}}


class GatedCorrection(nn.Module):
    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.net = nn.Sequential(nn.Linear(1+FRAME_DIM*HISTORY, 128), nn.ELU(),
                                 nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 13))
        denominator = torch.tensor(
            [1.] + ([.10]*3 + [.5]*3 + [.5]*18 + [2.]*18 + [.25]*18)*HISTORY)
        mean = torch.zeros_like(denominator)
        mean[3::FRAME_DIM] = -1.
        self.register_buffer("denominator", denominator)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.register_buffer("threshold", torch.zeros(()))

    def predict(self, elapsed, history):
        raw = self.net((features(elapsed, history, BEGIN) - self.mean) / self.denominator)
        return raw[:, :1], raw[:, 1:].tanh()

    def forward(self, elapsed, history):
        encoders = history[:, -1, 6:42]
        nominal = self.base(elapsed, encoders)
        score, residual = self.predict(elapsed, history)
        # Keep the certified nominal state exactly on the original controller.
        # The knot is the current time, with no future observations.
        tick = (elapsed[:, 0] / POLICY_DT).round().long().clamp(0, self.base.ticks-1)
        deviation = (encoders - self.base.encoder_knots[tick]).abs().amax(dim=1, keepdim=True)
        correct = ((score > self.threshold) & (deviation > 1e-7)
                   & (elapsed >= BEGIN * POLICY_DT - 1e-9)
                   & (elapsed < END * POLICY_DT - 1e-9))
        corrected = nominal[:, 6:] + (residual * self.scale).double()
        corrected = corrected.maximum(self.base.lower[6:]).minimum(self.base.upper[6:])
        return torch.cat((nominal[:, :6], torch.where(correct, corrected, nominal[:, 6:])), dim=1)


def merge(rows):
    return {key: torch.cat([row[key] for row in rows]) for key in
            ("elapsed", "history", "delta", "positive")}


def fit(base, training, validation, epochs, seed):
    data = merge(training)
    test = merge(validation)
    positive = data["positive"].nonzero().flatten()
    negative = (~data["positive"]).nonzero().flatten()
    scale = data["delta"][positive].abs().amax(dim=0)
    actor = GatedCorrection(base, scale)
    rnd = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    for _ in range(epochs):
        for _ in range(max(1, len(data["positive"]) // 96)):
            ids = [group[torch.randint(len(group), (48,), generator=rnd)] for group in (positive, negative)]
            indices = torch.cat(ids)
            logit, corrected = actor.predict(data["elapsed"][indices], data["history"][indices])
            target = data["positive"][indices].float()
            loss_gate = nn.functional.binary_cross_entropy_with_logits(logit[:, 0], target)
            expected = data["delta"][ids[0]] / scale.clamp_min(MIN_CORRECTION)
            loss_delta = ((corrected[:len(ids[0])] - expected).square() * (scale > 0.)).sum(dim=1).mean()
            loss = loss_gate + loss_delta
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        logits, _ = actor.predict(test["elapsed"], test["history"])
        actor.threshold.copy_(logits[~test["positive"]].max())
        diagnostic = {
            "training_positive_frames": len(positive), "training_nominal_frames": len(negative),
            "development_gate_validation_nominal_frames": int((~test["positive"]).sum()),
            "gate_threshold": float(actor.threshold),
            "false_activation_frames_on_validation": int((logits[:, 0] > actor.threshold).sum()),
            "training_scale_rad": scale.tolist(),
            "training_gate_recall_after_calibration": float((
                actor.predict(data["elapsed"][positive], data["history"][positive])[0] > actor.threshold
            ).float().mean()),
        }
    return actor.eval(), data, diagnostic


def export(actor, sample, path):
    import onnx
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    with NamedTemporaryFile(dir=path.parent, suffix=".onnx", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with torch.no_grad():
            example = (sample["elapsed"][:16], sample["history"][:16])
            torch.onnx.export(actor, example, str(tmp), opset_version=17, dynamo=False,
                              input_names=["elapsed", "history"], output_names=["targets"],
                              dynamic_axes={key: {0: "batch"} for key in ("elapsed", "history", "targets")})
            onnx.checker.check_model(str(tmp))
            replay = ort.InferenceSession(str(tmp), options, providers=["CPUExecutionProvider"])
            measured = actor(sample["elapsed"], sample["history"]).numpy()
            actual = replay.run(["targets"], {key: sample[key].numpy()
                                               for key in ("elapsed", "history")})[0]
            np.testing.assert_allclose(measured, actual, atol=2e-7, rtol=1e-7)
            if np.any(actual[:, 5] != 0.):
                raise RuntimeError("Correction output violated the A5 closure")
        tmp.replace(path)
        return float(np.abs(actual-measured).max())
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "training_bank/manifest.json")
    parser.add_argument("--development", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "distilled")
    parser.add_argument("--validation-rough", nargs=2, metavar=("COLD_MILD", "HOT_MODERATE"),
                        help="Two separate held-out rough tile IDs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    base = load_base(TWO_STEP.parameters, TWO_STEP)
    nominal = json.loads(TWO_STEP.parameters.with_name("policy.json").read_text())["source_sha256"]
    cases = resolve_cases(args.manifest, args.development, nominal)
    independent_cases = INDEPENDENT
    if args.validation_rough:
        mild, moderate = args.validation_rough
        if (not mild.startswith("heldout-mild-") or not moderate.startswith("heldout-moderate-")
            or {mild, moderate} & {row["case"][1] for row in cases}):
            raise ValueError("Use independent held-out rough tiles omitted from teacher data")
        independent_cases = (*INDEPENDENT[:2], ("light", False, mild), ("light", True, moderate))
    world = NativeWorld("light")
    all_rows = [row_data(case, base, nominal, world) for case in cases]
    positives = [row for row in all_rows if row["positive"].any()]
    negatives = [row for row in all_rows if not row["positive"].any()]
    audit = {
        "manifest_sha256": digest(args.manifest), "base_parameters_sha256": TWO_STEP.sha256,
        "episodes": [{**row["receipt"], "positive_frames": int(row["positive"].sum())} for row in all_rows],
        "scope": "Exploratory finite light-only two-placement residual",
        "physical_validation_cases": independent_cases,
    }
    write_json(args.out/"derived_manifest.json", audit)
    if len(positives) < 2 or len(negatives) < 2:
        audit["status"] = "Insufficient independent correction or nominal episodes"
        write_json(args.out/"report.json", audit)
        print(audit["status"], len(positives), len(negatives), flush=True)
        return
    training = positives + negatives[:-1]
    validation = negatives[-1:]
    audit["fit_episodes"] = [row["receipt"]["trace"] for row in training]
    audit["nominal_gate_validation_episodes"] = [row["receipt"]["trace"] for row in validation]
    actor, _, diagnostics = fit(base, training, validation, args.epochs, args.seed)
    actor_path = args.out / "actor.onnx"
    audit["fit"] = diagnostics
    audit["onnx_parity_rad"] = export(actor, merge(training + validation), actor_path)
    audit["actor_sha256"] = digest(actor_path)
    torch.save({"state": actor.state_dict(), "provenance": audit}, args.out/"actor.pt")
    destination = args.out/"independent"
    destination.mkdir(exist_ok=True)
    evaluate(SimpleNamespace(evaluate=actor_path, output=destination, extended_eval=False),
             replace(TWO_STEP, eval_cases=independent_cases))
    checked_path = destination / "eval_report.json"
    independent = json.loads(checked_path.read_text())
    nominal_targets = base.target_knots.detach().numpy()
    for result in independent["cases"]:
        with np.load(result["trace"], allow_pickle=False) as native:
            last = slice(-round(2. / PHYSICS_DT), None)
            difference = np.abs(native["targets"] - nominal_targets)
            result["target_difference"] = {
                "nominal_bit_exact": bool((difference == 0).all()),
                "corrected_ticks_gt_10_urad": int((difference.max(axis=1) > MIN_CORRECTION).sum()),
                "max_delta_rad": float(difference.max()),
            }
            minimum_support = native["foot_force"][last].min(axis=0).tolist()
            upright = 1. - 2. * np.square(native["qpos"][last, 4:6]).sum(axis=1)
        result["two_second_settle"] = {
            "minimum_upright": float(upright.min()), "minimum_foot_force_n": minimum_support,
            "pass": bool(upright.min() >= .99 and min(minimum_support) > 10.),
        }
        result["pass"] &= result["two_second_settle"]["pass"]
    write_json(checked_path, independent)
    audit["independent_report_sha256"] = digest(checked_path)
    audit["physical_pass_count"] = sum(item["pass"] for item in independent["cases"])
    write_json(args.out/"report.json", audit)


if __name__ == "__main__":
    main()
