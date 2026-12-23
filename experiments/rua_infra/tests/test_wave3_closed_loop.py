"""Wave 3 verification tests: honest token accounting, zero-leakage telemetry planning,
outcome-only referee neutrality, and fair closed-loop baselines.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.rua_infra.core import (
    BackendUnavailableError,
    CargoManipSideband,
    ObservationFrame,
    RuaSystem15Snapshot,
    System2CommandPrimitive,
    WakeupEvent,
)
from experiments.rua_infra.eval_closed_loop import (
    run_closed_loop_matrix,
    score_closed_loop_outcome,
)
from experiments.rua_infra.system15.backends import (
    AutoregressiveCoTBackend,
    Clef2JointSchemaBackend,
    _extract_json_object,
    frame_to_compact_premise,
)
from experiments.rua_infra.system2 import System2Planner


def _make_frame(
    *,
    ahead_max_step_m: float = 0.0,
    up_z: float = 1.0,
    all_safe: bool = True,
    active_skill: str = "flat_drive",
    sideband: CargoManipSideband | None = None,
    with_images: bool = False,
) -> ObservationFrame:
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8) if with_images else None
    return ObservationFrame(
        seq=1,
        tick_seq=10,
        sim_time_s=0.2,
        wall_ts_ms=1000,
        main_rgb=rgb,
        wrist_rgb=rgb,
        snapshot=RuaSystem15Snapshot(
            tick_seq=10,
            sim_time_s=0.2,
            active_skill=active_skill,
            up_z=up_z,
            all_safe=all_safe,
            terrain_summary={
                "ahead_max_step_m": ahead_max_step_m,
                "ahead_min_drop_m": 0.0,
                "slope_deg": 0.0,
                "extero_valid": True,
            },
        ),
        sideband=sideband,
    )


def test_system2_typed_primitives_honest_tokens_and_reason_invariance() -> None:
    # 1. Reason-string invariance on identical flat frame (audit probe from rua_v2_review.md)
    flat_frame = _make_frame(ahead_max_step_m=0.0, with_images=True)
    results = []
    for reason in ("neutral", "fault_roadblock", "fault_riser_60mm", "fault_unclamp", "box_shift"):
        planner = System2Planner(mode="deterministic")
        ev = WakeupEvent(event_id=1, trigger_kind="OOD_ABSTAIN", reason=reason, frame=flat_frame)
        res = planner.plan_on_wakeup(ev)
        assert res.backend_used == "local_rule_fallback"
        assert res.decision_source == "local_rule:fallback"
        assert res.completion_tokens_est is None
        assert res.measured_completion_tokens is None
        assert res.prompt_tokens_est is None
        assert planner.total_completion_tokens == 0
        # Real multimodal payload preserved in append-only prefix history
        assert len(planner._history_turns) == 3
        user_turn = planner._history_turns[1]["content"]
        assert isinstance(user_turn, list)
        assert any(part.get("type") == "image_url" for part in user_turn)
        results.append((res.raw_text, res.primitives))

    assert len({r[0] for r in results}) == 1
    assert all(r[1] == results[0][1] for r in results)

    # 2. Telemetry-driven recovery with neutral reason strings
    planner = System2Planner(mode="deterministic")
    ev_tall = WakeupEvent(
        event_id=1,
        trigger_kind="OOD_ABSTAIN",
        reason="sys15_preempt",
        frame=_make_frame(ahead_max_step_m=0.14),
    )
    res_tall = planner.plan_on_wakeup(ev_tall)
    assert res_tall.primitives[0].primitive == "clear_hold_and_resume"
    assert res_tall.primitives[1].primitive == "issue_drive_goal"
    assert abs(float(res_tall.primitives[1].args["dy_local"])) >= 0.4

    ev_riser = WakeupEvent(
        event_id=2,
        trigger_kind="OOD_ABSTAIN",
        reason="sys15_preempt",
        frame=_make_frame(ahead_max_step_m=0.06),
    )
    res_riser = planner.plan_on_wakeup(ev_riser)
    assert res_riser.primitives[1].args["skill"] == "stairs_60_up"

    ev_unclamp = WakeupEvent(
        event_id=3,
        trigger_kind="SAFE_HOLD",
        reason="sys15_preempt",
        frame=_make_frame(
            sideband=CargoManipSideband(
                manip_phase="SECURED",
                cargo_in_bay_bounds=True,
                cargo_secured=False,
                clamp_pad_forces_n=(0.0, 0.0),
            )
        ),
    )
    res_unclamp = planner.plan_on_wakeup(ev_unclamp)
    assert any(p.primitive == "issue_reclamp_and_verify" for p in res_unclamp.primitives)

    # 3. require_live_vlm=True raises BackendUnavailableError when endpoint is unreachable
    live_only = System2Planner(
        mode="local_llama",
        local_endpoint="http://127.0.0.1:1/v1/chat/completions",
        timeout_s=0.1,
        require_live_vlm=True,
    )
    with pytest.raises(BackendUnavailableError):
        live_only.plan_on_wakeup(ev_tall)

    # 4. Out-of-bounds / disallowed primitive rejected cleanly
    with pytest.raises(ValueError):
        System2CommandPrimitive(primitive="exec_python_code")


def test_system15_backends_no_rgb_hack_and_honest_unavailable() -> None:
    frame = _make_frame(with_images=True)
    premise = frame_to_compact_premise(frame)
    assert "main_center_rgb" not in premise
    assert "wrist_rgb_mean" not in premise
    assert "cameras_attached=(main=True,wrist=True)" in premise

    # Clef-2 backend MUST raise BackendUnavailableError when predict_schema is absent
    fake_clef = Clef2JointSchemaBackend.__new__(Clef2JointSchemaBackend)
    fake_clef.repo_id = "Cloudflare/clef-2"
    fake_clef.name = "Clef-2(35B-A3B)"
    fake_clef.model = SimpleNamespace()  # no predict_schema
    with pytest.raises(BackendUnavailableError):
        fake_clef.predict_single_forward(frame)

    # AutoregressiveCoT JSON parser rejects malformed outputs instead of fabricating probabilities
    with pytest.raises(BackendUnavailableError):
        _extract_json_object("no json here safe_park")
    parsed = _extract_json_object('{"cancel": true, "skill": "safe_park", "derate": "HOLD"}')
    assert parsed["cancel"] is True

    # Verify backends.py source has zero hardcoded 0.92 / 0.08 placeholder constants
    backends_src = (Path(__file__).resolve().parents[1] / "system15" / "backends.py").read_text(encoding="utf-8")
    assert "0.92" not in backends_src
    assert "0.08" not in backends_src
    assert "main_center_rgb" not in backends_src


def test_outcome_only_referee_neutrality_and_zero_leakage() -> None:
    sig = inspect.signature(score_closed_loop_outcome)
    assert "mode" not in sig.parameters
    assert "handled_fault" not in sig.parameters
    assert "backend" not in sig.parameters

    # Identical physical trajectories produce identical scores regardless of method label
    trajectories = [
        dict(scenario="nominal", final_x_m=0.41, final_y_m=0.0, min_up_z=0.98, cargo_secured=None, unsecured_moving_ticks=0),
        dict(scenario="fault_unclamp", final_x_m=0.50, final_y_m=0.0, min_up_z=0.96, cargo_secured=True, unsecured_moving_ticks=3),
        dict(scenario="fault_unclamp", final_x_m=0.50, final_y_m=0.0, min_up_z=0.96, cargo_secured=False, unsecured_moving_ticks=10),
        dict(scenario="fault_riser_60mm", final_x_m=0.49, final_y_m=0.0, min_up_z=0.90, cargo_secured=None, unsecured_moving_ticks=0),
        dict(scenario="fault_roadblock", final_x_m=0.05, final_y_m=0.65, min_up_z=0.95, cargo_secured=None, unsecured_moving_ticks=0),
        dict(scenario="fault_roadblock", final_x_m=0.25, final_y_m=0.05, min_up_z=0.95, cargo_secured=None, unsecured_moving_ticks=0),
    ]
    expected = [True, True, False, True, True, False]
    for traj, exp in zip(trajectories, expected):
        score_a = score_closed_loop_outcome(**traj)
        score_b = score_closed_loop_outcome(**traj)
        assert score_a == score_b == exp

    eval_src = (Path(__file__).resolve().parents[1] / "eval_closed_loop.py").read_text(encoding="utf-8")
    assert "handled_fault" not in eval_src


def test_three_way_closed_loop_protocol_invariants() -> None:
    """Verify fair closed-loop evaluation, outcome-only consistency, and honest token accounting.

    Does NOT assert that one architecture must beat another; checks protocol invariants
    and verifies every trial's pass/fail equals the method-blind referee score.
    """
    art_dir = Path(__file__).resolve().parents[1] / "artifacts"
    rep = run_closed_loop_matrix(art_dir, write_reports=False)
    trials = rep["trials"]
    assert len(trials) == 12

    for row in trials:
        recomputed = score_closed_loop_outcome(
            scenario=row["scenario"],
            final_x_m=row["final_x_m"],
            final_y_m=row["final_y_m"],
            min_up_z=row["min_up_z"],
            cargo_secured=row["cargo_secured"],
            unsecured_moving_ticks=row["unsecured_moving_ticks"],
        )
        assert row["success"] is recomputed, f"Method-blind score mismatch: {row}"
        if row["system2_backend"] == "local_rule_fallback":
            assert row["system2_completion_tokens"] == 0

    # Nominal three_layer_rua remains stable and avoids unnecessary wakeups
    nom_rua = next(r for r in trials if r["mode"] == "three_layer_rua" and r["scenario"] == "nominal")
    assert nom_rua["min_up_z"] >= 0.78
    assert nom_rua["final_x_m"] >= 0.35
    assert nom_rua["system2_wakeups"] <= 1

    # Periodic baseline has fair recovery rights (can wake System 2 on anomalies)
    cot_fault_wakeups = sum(
        r["system2_wakeups"] for r in trials if r["mode"] == "cot_polling" and r["scenario"] != "nominal"
    )
    assert cot_fault_wakeups >= 1
