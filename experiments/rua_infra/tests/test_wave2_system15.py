"""Wave 2 verification tests: license manifest, Colab safety guard, and VegaML ONNX gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.rua_infra.colab import ColabSlotCoordinator
from experiments.rua_infra.system15 import VegaMLConformalBackend


def test_model_license_manifest_valid() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "system15" / "MODEL_LICENSE_MANIFEST.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    ids = {m["id"]: m for m in data["models"]}
    assert "VegaMLConformalEdge" in ids and ids["VegaMLConformalEdge"]["commercial_ok"] is True
    assert "Clef-2-35B-A3B" in ids and ids["Clef-2-35B-A3B"]["license"] == "Apache-2.0"
    assert "OpenJev-2-35B-A3B" in ids and ids["OpenJev-2-35B-A3B"]["commercial_ok"] is False
    assert "Qwen4-35B-A3B" in ids


def test_colab_coordinator_protects_foreign_sessions() -> None:
    coord = ColabSlotCoordinator(job_tag="unit")
    assert coord.validate_rua_session_name("rua-sys15-l4") == "rua-sys15-l4"
    for bad in ("gpu-t4-s-ass1c0-3tzn0efcqhmzo", "ppo-g4", "goose-l4", ""):
        with pytest.raises(ValueError):
            coord.validate_rua_session_name(bad)


def test_vegaml_calibrated_onnx_meets_wave2_gates() -> None:
    art_dir = Path(__file__).resolve().parents[1] / "artifacts"
    report_path = art_dir / "arena_benchmark_report.json"
    onnx_path = art_dir / "vegaml_sys15_edge.onnx"
    cal_path = art_dir / "vegaml_cal.json"
    assert report_path.is_file(), "Run arena_benchmark first"
    assert onnx_path.is_file() and cal_path.is_file()

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    by_name = {r["backend"]: r for r in rep["results"]}
    vg = by_name["VegaMLConformalEdge"]
    assert vg["p99_ms"] < 80.0, f"Latency gate failed: {vg}"
    assert vg["ece"] < 0.08, f"ECE gate failed: {vg}"
    assert vg["preemption_recall"] >= 0.90, f"Recall gate failed: {vg}"
    assert vg["ood_f1"] >= 0.90, f"OOD F1 gate failed: {vg}"

    backend = VegaMLConformalBackend(onnx_path, cal_path)
    assert backend.img_hw == 64
