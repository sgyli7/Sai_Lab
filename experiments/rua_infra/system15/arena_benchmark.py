"""Head-to-Head System 1.5 Benchmark Runner & Calibration Metrics Reporter.

Computes on frozen ``test`` split of ``sai001_rollouts.npz``:
- P50 / P99 Latency (ms) & effective loop rate (Hz)
- Brier Score & Expected Calibration Error (ECE, 10 bins)
- Preemption Recall (hazard detection), False Brake Rate, & OOD F1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from ..core.bus import ObservationFrame
from ..core.protocol import CargoManipSideband, RuaSystem15Snapshot
from .baseline import RuleSafetyBaseline, System15Backend
from .vegaml_edge import VegaMLConformalBackend, train_calibrate_and_export_vegaml


def compute_ece(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(labels[mask]))
        conf = float(np.mean(probs[mask]))
        ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def evaluate_backend_on_split(
    backend: System15Backend,
    *,
    npz_path: Path | str,
    meta_jsonl: Path | str,
    split_name: str = "test",
    max_samples: int | None = None,
) -> dict[str, Any]:
    raw = np.load(npz_path)
    target_split = 2 if split_name == "test" else (1 if split_name == "cal" else 0)
    indices = np.flatnonzero(raw["splits"] == target_split)
    if len(indices) == 0:
        raise ValueError(f"Split {split_name!r} has 0 samples in {npz_path}")
    if max_samples is not None and len(indices) > max_samples:
        step = max(1, len(indices) // max_samples)
        indices = indices[::step][:max_samples]

    main_all = raw["main_rgb"]
    wrist_all = raw["wrist_rgb"]

    with Path(meta_jsonl).open("r", encoding="utf-8") as f:
        meta_rows = [json.loads(line) for line in f]

    latencies: list[float] = []
    cancel_probs: list[float] = []
    cancel_preds: list[int] = []
    ood_preds: list[int] = []
    y_c: list[int] = []
    y_o: list[int] = []
    skill_hits = 0

    for seq_i, idx in enumerate(indices):
        row = meta_rows[int(idx)]
        snap = RuaSystem15Snapshot(**row["snapshot"])
        sb = CargoManipSideband(**row["sideband"]) if row.get("sideband") else None
        frame = ObservationFrame(
            seq=seq_i + 1,
            tick_seq=snap.tick_seq,
            sim_time_s=snap.sim_time_s,
            wall_ts_ms=snap.wall_ts_ms,
            main_rgb=main_all[int(idx)],
            wrist_rgb=wrist_all[int(idx)],
            snapshot=snap,
            sideband=sb,
        )
        dec = backend.predict_single_forward(frame)
        latencies.append(dec.latency_ms)
        cancel_probs.append(dec.cancel_prob)
        cancel_preds.append(1 if dec.should_cancel else 0)
        ood_preds.append(1 if dec.ood_abstain else 0)
        y_c.append(int(row["label_cancel"]))
        y_o.append(int(row["label_ood"]))
        if dec.recommended_skill == row["label_skill"] or row["label_skill"] in dec.conformal_set:
            skill_hits += 1

    lat_arr = np.asarray(latencies, dtype=np.float64)
    p_arr = np.asarray(cancel_probs, dtype=np.float64)
    yc_arr = np.asarray(y_c, dtype=np.int64)
    cp_arr = np.asarray(cancel_preds, dtype=np.int64)
    yo_arr = np.asarray(y_o, dtype=np.int64)
    op_arr = np.asarray(ood_preds, dtype=np.int64)

    pos_c = yc_arr == 1
    neg_c = yc_arr == 0
    preemption_recall = float(np.mean(cp_arr[pos_c] == 1)) if np.any(pos_c) else 1.0
    false_brake_rate = float(np.mean(cp_arr[neg_c] == 1)) if np.any(neg_c) else 0.0

    tp_o = int(np.sum((op_arr == 1) & (yo_arr == 1)))
    fp_o = int(np.sum((op_arr == 1) & (yo_arr == 0)))
    fn_o = int(np.sum((op_arr == 0) & (yo_arr == 1)))
    ood_f1 = (2.0 * tp_o) / max(1, 2 * tp_o + fp_o + fn_o)

    p50 = float(np.percentile(lat_arr, 50))
    p99 = float(np.percentile(lat_arr, 99))
    brier = float(np.mean((p_arr - yc_arr) ** 2))
    ece = compute_ece(p_arr, yc_arr)
    return {
        "backend": backend.name,
        "samples": int(len(indices)),
        "p50_ms": round(p50, 3),
        "p99_ms": round(p99, 3),
        "effective_hz": round(1000.0 / max(0.05, p50), 1),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "preemption_recall": round(preemption_recall, 4),
        "false_brake_rate": round(false_brake_rate, 4),
        "ood_f1": round(ood_f1, 4),
        "skill_coverage": round(skill_hits / max(1, len(indices)), 4),
    }


def render_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    header = (
        "| Backend | Samples | P50 (ms) | P99 (ms) | Eff. Hz | Brier | ECE | Preempt Recall | False Brake | OOD F1 | Skill Cov |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['backend']} | {r['samples']} | {r['p50_ms']:.2f} | {r['p99_ms']:.2f} | "
            f"{r['effective_hz']:.1f} | {r['brier_score']:.4f} | {r['ece']:.4f} | "
            f"{r['preemption_recall']:.3f} | {r['false_brake_rate']:.3f} | {r['ood_f1']:.3f} | {r['skill_coverage']:.3f} |"
        )
    return "\n".join(lines)


def run_benchmark_suite(
    *,
    dataset_npz: Path,
    meta_jsonl: Path,
    artifacts_dir: Path,
    include_hf_models: bool = False,
    max_hf_samples: int = 80,
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, cal_path, cal_info = train_calibrate_and_export_vegaml(dataset_npz, artifacts_dir)
    vegaml = VegaMLConformalBackend(onnx_path, cal_path)
    rule = RuleSafetyBaseline()

    results: list[dict[str, Any]] = [
        evaluate_backend_on_split(rule, npz_path=dataset_npz, meta_jsonl=meta_jsonl, split_name="test"),
        evaluate_backend_on_split(vegaml, npz_path=dataset_npz, meta_jsonl=meta_jsonl, split_name="test"),
    ]
    notes: list[str] = []

    if include_hf_models:
        from .backends import AutoregressiveCoTBackend, LayaDecisionBackend, OpenJevCrossEncoderBackend

        for label, builder in (
            ("OpenJev-v5-2B", lambda: OpenJevCrossEncoderBackend(subfolder="qwen3.5-2b-nli-v5")),
            ("Laya", lambda: LayaDecisionBackend()),
            ("Qwen3.5-2B-CoT", lambda: AutoregressiveCoTBackend(max_new_tokens=64)),
        ):
            try:
                be = builder()
                results.append(
                    evaluate_backend_on_split(
                        be,
                        npz_path=dataset_npz,
                        meta_jsonl=meta_jsonl,
                        split_name="test",
                        max_samples=max_hf_samples,
                    )
                )
            except Exception as exc:
                notes.append(f"{label} skipped/unavailable: {type(exc).__name__}: {exc}")

    md_table = render_markdown_table(results)
    report = {
        "dataset": str(dataset_npz),
        "onnx_artifact": str(onnx_path),
        "cal_artifact": str(cal_path),
        "vegaml_calibration": {
            "t_cancel": cal_info["t_cancel"],
            "t_skill": cal_info["t_skill"],
            "q_hat_skill": cal_info["q_hat_skill"],
            "ood_dist_thresh": cal_info["ood_dist_thresh"],
        },
        "results": results,
        "notes": notes,
        "markdown_table": md_table,
    }
    (artifacts_dir / "arena_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (artifacts_dir / "arena_benchmark_report.md").write_text(md_table + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run System 1.5 Head-to-Head Arena Benchmark")
    parser.add_argument("--dataset", type=Path, default=Path("experiments/rua_infra/data/rollouts_v1/sai001_rollouts.npz"))
    parser.add_argument("--meta", type=Path, default=Path("experiments/rua_infra/data/rollouts_v1/sai001_rollouts_meta.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/rua_infra/artifacts"))
    parser.add_argument("--hf", action="store_true", help="Also run OpenJev / Laya / Qwen3.5-2B CoT HF models")
    parser.add_argument("--max-hf-samples", type=int, default=60)
    args = parser.parse_args()

    rep = run_benchmark_suite(
        dataset_npz=args.dataset,
        meta_jsonl=args.meta,
        artifacts_dir=args.out_dir,
        include_hf_models=args.hf,
        max_hf_samples=args.max_hf_samples,
    )
    print(rep["markdown_table"])
    if rep["notes"]:
        print("\nNotes:", rep["notes"])


if __name__ == "__main__":
    main()
