"""Unit and integration tests for the blind V2 CPU 200 Hz evaluation suite."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from ...cargo import CargoPose, CargoWorld, PickupGrader
from ...evaluate import DT, RawTrace, score_safety
from ...plant import NativeWorld, write_npz
from ...policy import BEAK_AXIS, COMMAND_DIM, MODES, N_JOINTS, OBS_DIM
from ...standup import ContactTrace, DIRECTIONS as STANDUP_DIRECTIONS
from ...terrain import load_terrain_model
from ..common.abi import NON_CYCLIC_CLOCK, UnifiedTargets, V2_OBS_DIM, export_v2_onnx
from .colab_eval import (
    DEFAULT_EVAL_TIERS,
    _build_remote_suite_cmd,
    _render_deps_probe_script,
    _rewrite_pulled_paths,
)
from .gait_checks import (
    CFImplicitBeakCargoWorld,
    CFImplicitBeakWorld,
    CargoRawTrace,
    FastRawTrace,
    build_blind_locomotion_start,
    build_jittered_fall_fixture,
    build_pickup_scenario,
    build_predecessor_run_starts,
    resolve_scene_for_trial,
    score_run_anti_racewalk,
    score_standup_safety,
    score_walk_full_height_stop,
    summarize_cells,
    validate_scene_not_train,
)
from .media_v2 import render_dual_view, render_feet_closeup_slowmo
from .suite import (
    V2Actor,
    _run_walk_program,
    eval_pickup_suite,
    eval_run,
    eval_run_speed_sweep,
    eval_run_suite,
    eval_standup_suite,
    eval_walk_suite,
    promote_final_receipt,
)
from ...qualification import Phase


class _ZeroActor(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros((obs.shape[0], N_JOINTS), dtype=torch.float32, device=obs.device)


def _export_dummy_actor(tmp_path: Path, skill: str, *, phase_hz: float = 0.0, name: str = "actor.onnx") -> tuple[Path, Path]:
    world = NativeWorld("light", False)
    ut = UnifiedTargets(world.spec, skill=skill, knee_bend=0.0, action_gain=1.0)
    sample = torch.zeros((4, V2_OBS_DIM), dtype=torch.float32)
    sample[:, OBS_DIM - COMMAND_DIM + MODES.index("stand")] = 1.0
    sample[:, OBS_DIM:] = torch.tensor(NON_CYCLIC_CLOCK, dtype=torch.float32)
    onnx_path = tmp_path / name
    receipt_path = tmp_path / (
        f"policy_{onnx_path.stem.removeprefix('actor_')}.json" if onnx_path.stem.startswith("actor_") else "policy.json"
    )
    export_v2_onnx(
        _ZeroActor(),
        ut,
        onnx_path,
        sample,
        skill=skill,
        phase_hz=phase_hz,
        receipt_path=receipt_path,
    )
    return onnx_path, receipt_path


def test_rejects_train_terrains_and_resolves_heldout_stars():
    validate_scene_not_train("flat")
    validate_scene_not_train("heldout-mild-*")
    validate_scene_not_train("heldout-moderate-*")
    validate_scene_not_train("heldout-mild-3")
    with pytest.raises(ValueError, match="forbidden"):
        validate_scene_not_train("train-mild-0")
    with pytest.raises(ValueError, match="forbidden"):
        validate_scene_not_train("train-moderate-4")
    resolved = [resolve_scene_for_trial("heldout-mild-*", i) for i in range(10)]
    assert resolved[0] == "heldout-mild-0"
    assert resolved[8] == "heldout-mild-0"
    assert len(set(resolved)) == 8


def test_fast_raw_trace_exact_parity_with_official_raw_trace():
    for scene in ("flat", "heldout-moderate-0"):
        model = load_terrain_model("light", scene) if scene != "flat" else None
        w1 = NativeWorld("light", False, model=model)
        w2 = NativeWorld("light", False, model=model)
        start = build_blind_locomotion_start(w1, mass="light", hot=False, scene=scene, trial_index=0)
        w1.reset(qpos=start["qpos"])
        w2.reset(qpos=start["qpos"])
        tr1 = RawTrace(w1)
        tr2 = FastRawTrace(w2)
        for _ in range(10):
            w1.step(w1.spec.neutral, observer=tr1)
            w2.step(w2.spec.neutral, observer=tr2)
        a1, a2 = tr1.arrays(), tr2.arrays()
        for key in ("time", "qpos", "qvel", "pre_qpos", "foot_force", "clearance", "forbidden_force", "self_penetration", "com"):
            np.testing.assert_allclose(a2[key], a1[key], rtol=0.0, atol=1e-12, err_msg=f"{scene}:{key}")


def test_cargo_raw_trace_ignores_cargo_weight_and_beak_grasp():
    world = CargoWorld("standard", CargoPose(x=0.35, y=0.0, yaw=0.2), mass="light", hot=False)
    tr = CargoRawTrace(world)
    gr = PickupGrader(world, placement_xy=(0.40, 0.25))
    for _ in range(15):
        world.step(world.spec.neutral, observer=lambda w, b, r: (tr(w, b, r), gr(w, b, r)))
    s = score_safety(tr, world.spec)
    assert s["pass"] is True, s
    assert s["forbidden_ground_force_peak_n"] == 0.0
    assert s["self_penetration_min_m"] == 0.0


def _make_synthetic_run_trace(
    *,
    duration: float = 12.0,
    speed: float = 0.78,
    flight_samples: int = 5,  # 25 ms
    clearance_air_m: float = 0.015,
    alternating: bool = True,
    compression_m: float = 0.008,
    extension_m: float = 0.008,
    vaulting: bool = False,
) -> dict[str, np.ndarray]:
    n = round(duration / DT)
    t = np.arange(n, dtype=np.float64) * DT
    f = np.zeros((n, 2), dtype=np.float64)
    c = np.zeros((n, 2), dtype=np.float64)
    forb = np.zeros(n, dtype=np.float64)
    pen = np.zeros(n, dtype=np.float64)
    q = np.zeros((n, 27), dtype=np.float64)
    q[:, 3] = 1.0  # upright yaw=0
    q[:, 2] = 0.015
    com = np.zeros((n, 3), dtype=np.float64)
    com[:, 0] = speed * t
    com[:, 2] = 0.36
    soles = np.zeros((n, 2, 3), dtype=np.float64)
    soles[:, 0, 0] = com[:, 0]
    soles[:, 1, 0] = com[:, 0]
    soles[:, 0, 1] = 0.08
    soles[:, 1, 1] = -0.08

    # Build periodic stride cycles: stance (25 samples = 125ms) + flight (flight_samples)
    stance_len = 25
    cycle = stance_len + max(1, flight_samples)
    step_idx = 0
    i = 0
    while i < n:
        side = (step_idx % 2) if alternating else 0
        s_end = min(n, i + stance_len)
        f[i:s_end, side] = 30.0
        c[i:s_end, side] = 0.0
        c[i:s_end, 1 - side] = 0.025
        # Mid-stance COM trajectory
        m = s_end - i
        if m >= 3:
            u = np.linspace(-1.0, 1.0, m)
            if vaulting:
                # Vaulting: COM rises in mid-stance instead of compressing!
                com[i:s_end, 2] = 0.36 + 0.010 * (1.0 - u * u)
            else:
                # Compliant spring-mass: dips by compression_m in mid-stance then extends by extension_m
                dip = np.where(u <= 0.0, compression_m * (1.0 - u * u), extension_m * (1.0 - u * u))
                com[i:s_end, 2] = 0.365 - dip
        f_end = min(n, s_end + flight_samples)
        if f_end > s_end and flight_samples > 0:
            f[s_end:f_end, :] = 0.0
            c[s_end:f_end, :] = clearance_air_m
            com[s_end:f_end, 2] = 0.370
        i += cycle
        step_idx += 1

    return {
        "time": t,
        "foot_force": f,
        "clearance": c,
        "forbidden_force": forb,
        "self_penetration": pen,
        "pre_qpos": q,
        "qpos": q.copy(),
        "com": com,
        "sole_position": soles,
    }


def test_anti_racewalk_catches_racewalk_hopping_and_vaulting():
    # 1) Valid compliant running passes
    good = _make_synthetic_run_trace(flight_samples=5, clearance_air_m=0.015, alternating=True, vaulting=False)
    res_good = score_run_anti_racewalk(good, mass_kg=2.8, scene="flat", duration=12.0, quick=True)
    assert res_good["pass"] is True, res_good
    assert res_good["alternating_landing_pct"] == 100.0
    assert res_good["median_flight_ms"] == 25.0
    assert res_good["vaulting_detected"] is False

    # 2) Race-walking (0 flight) rejected
    racewalk = _make_synthetic_run_trace(flight_samples=0, alternating=True)
    res_rw = score_run_anti_racewalk(racewalk, mass_kg=2.8, scene="flat", duration=12.0, quick=True)
    assert res_rw["pass"] is False

    # 3) Micro-flight (< 15ms) or toe-grazing (< 5mm clearance) rejected
    short_air = _make_synthetic_run_trace(flight_samples=2, clearance_air_m=0.015)  # 10 ms < 15 ms
    assert score_run_anti_racewalk(short_air, mass_kg=2.8, scene="flat", duration=12.0, quick=True)["pass"] is False

    low_clr = _make_synthetic_run_trace(flight_samples=5, clearance_air_m=0.002)  # 2 mm < 5 mm
    assert score_run_anti_racewalk(low_clr, mass_kg=2.8, scene="flat", duration=12.0, quick=True)["pass"] is False

    # 4) One-foot hopping (not alternating) rejected
    hop = _make_synthetic_run_trace(flight_samples=5, clearance_air_m=0.015, alternating=False)
    res_hop = score_run_anti_racewalk(hop, mass_kg=2.8, scene="flat", duration=12.0, quick=True)
    assert res_hop["pass"] is False
    assert res_hop["alternating_landing_pct"] == 0.0

    # 5) Stiff-legged vaulting rejected
    vault = _make_synthetic_run_trace(flight_samples=5, clearance_air_m=0.015, alternating=True, vaulting=True)
    res_vault = score_run_anti_racewalk(vault, mass_kg=2.8, scene="flat", duration=12.0, quick=True)
    assert res_vault["pass"] is False
    assert res_vault["vaulting_detected"] is True


def test_walk_full_height_stop_enforces_10mm_height():
    world = NativeWorld("light", False)
    n = round(4.0 / DT)
    t = np.arange(n, dtype=np.float64) * DT
    q = np.tile(world.spec.stand, (n, 1))
    com = np.tile([0.0, 0.0, 0.36], (n, 1))
    soles = np.zeros((n, 2, 3), dtype=np.float64)
    a = {"time": t, "pre_qpos": q, "com": com, "sole_position": soles}
    ok = score_walk_full_height_stop(a, world, onset=0.0, duration=4.0)
    assert ok["pass"] is True and ok["full_height_pass"] is True

    q_crouch = q.copy()
    q_crouch[:, 2] -= 0.025  # 25 mm crouch > 10 mm limit
    a_crouch = {**a, "pre_qpos": q_crouch}
    bad = score_walk_full_height_stop(a_crouch, world, onset=0.0, duration=4.0)
    assert bad["pass"] is False and bad["full_height_pass"] is False


def test_standup_safety_enforces_head_bill_limit_and_10s_hold():
    world = NativeWorld("light", False)
    tr = FastRawTrace(world)
    ct = ContactTrace(world)
    # Simulate 2200 substeps (11s): 0.5s recovery + 10.5s clean stand
    for _ in range(10):
        world.step(world.spec.neutral, observer=lambda w, b, r: (tr(w, b, r), ct(w, b, r)))
    # Inject synthetic recovery->stand ContactTrace + RawTrace check
    init_ex = np.zeros(N_JOINTS, dtype=np.float64)
    n_rec = 100
    n_hold = 2000
    n_tot = n_rec + n_hold
    t = np.arange(n_tot, dtype=np.float64) * DT
    q = np.tile(world.spec.stand, (n_tot, 1))
    qvel = np.zeros((n_tot, world.model.nv), dtype=np.float64)
    com = np.tile([0.0, 0.0, 0.36], (n_tot, 1))
    ff = np.tile([15.0, 15.0], (n_tot, 1))
    forb = np.zeros(n_tot, dtype=np.float64)
    forb[:30] = 20.0  # torso resting on ground in first 0.15s of recovery
    pen = np.zeros(n_tot, dtype=np.float64)

    class _FakeTrace(RawTrace):
        def __init__(self):
            self.rows = []
            for k in range(n_tot):
                self.rows.append({
                    "time": float(t[k]),
                    "qpos": q[k],
                    "qvel": qvel[k],
                    "pre_qpos": q[k],
                    "pads": np.ones((2, 2)) * 7.5,
                    "foot_force": ff[k],
                    "clearance": np.zeros(2),
                    "shoe_tilt": np.zeros(2),
                    "forbidden_force": float(forb[k]),
                    "self_penetration": float(pen[k]),
                    "unknown_ground_force": 0.0,
                    "unknown_ground_contacts": 0,
                    "drive": {
                        "actual_joint_torque": np.zeros(18),
                        "positive_joint_power": np.zeros(18),
                        "thermal": np.zeros(18),
                        "available_peak": np.ones(18) * 10.0,
                    },
                    "actuator_force": np.zeros(18),
                    "com": com[k],
                })

    class _FakeCT:
        def __init__(self, hb_reload: bool):
            self.rows = []
            for k in range(n_tot):
                z = 0.20 if k < 20 else 0.36
                hb = 10.0 if (hb_reload and 25 <= k < 40) else (8.0 if k < 20 else 0.0)
                self.rows.append((t[k], hb, 0.0, 0.0, 15.0, 15.0, z, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.0, -0.1))

    res_ok = score_standup_safety(_FakeTrace(), _FakeCT(False), world.spec, init_ex, stand_onset_s=n_rec * DT)
    assert res_ok["pass"] is True, res_ok

    res_hb = score_standup_safety(_FakeTrace(), _FakeCT(True), world.spec, init_ex, stand_onset_s=n_rec * DT)
    assert res_hb["pass"] is False and res_hb["head_beak_pass"] is False

    # Passive front/hot initial self_pen (-0.000226 m) clearing within 0.25s passes; deepening or failing to clear fails
    tr_pass = _FakeTrace()
    tr_pass.rows[0]["self_penetration"] = -0.000226
    tr_pass.rows[1]["self_penetration"] = -0.000210
    assert (
        score_standup_safety(
            tr_pass, _FakeCT(False), world.spec, init_ex, stand_onset_s=n_rec * DT, init_self_pen=-0.000226
        )["pass"]
        is True
    )
    # Without passive initial fixture penetration, -0.000226 at t=0 fails
    assert (
        score_standup_safety(
            tr_pass, _FakeCT(False), world.spec, init_ex, stand_onset_s=n_rec * DT, init_self_pen=0.0
        )["pass"]
        is False
    )
    # Deepening during release fails
    tr_deep = _FakeTrace()
    tr_deep.rows[0]["self_penetration"] = -0.000400
    assert (
        score_standup_safety(
            tr_deep, _FakeCT(False), world.spec, init_ex, stand_onset_s=n_rec * DT, init_self_pen=-0.000226
        )["pass"]
        is False
    )

    # Strict 18-joint pass fails on post-t=0 beak pole fault while non_beak_pass stays read-only True
    tr_beak = _FakeTrace()
    beak_qadr = world.spec.qpos_adr[BEAK_AXIS]
    beak_bad = float(world.spec.hard_ranges[BEAK_AXIS, 1]) + 0.055
    for k in range(10, n_tot):
        q_bad = tr_beak.rows[k]["qpos"].copy()
        q_bad[beak_qadr] = beak_bad
        tr_beak.rows[k]["qpos"] = q_bad
        tr_beak.rows[k]["pre_qpos"] = q_bad.copy()
    res_beak_post = score_standup_safety(
        tr_beak,
        _FakeCT(False),
        world.spec,
        init_ex,
        stand_onset_s=n_rec * DT,
        pre_t0_beak_4bar_inverted=False,
    )
    assert res_beak_post["pass"] is False
    assert res_beak_post["rom_pass"] is False
    assert res_beak_post["hold_10s_pass"] is False
    assert res_beak_post["non_beak_pass"] is True
    assert res_beak_post["non_beak_rom_pass"] is True
    assert res_beak_post["non_beak_hold_10s_pass"] is True
    assert res_beak_post["post_t0_beak_pole_fault"] is True
    assert res_beak_post["pre_t0_beak_4bar_inverted"] is False

    res_beak_pre = score_standup_safety(
        tr_beak,
        _FakeCT(False),
        world.spec,
        init_ex,
        stand_onset_s=n_rec * DT,
        pre_t0_beak_4bar_inverted=True,
    )
    assert res_beak_pre["pass"] is False
    assert res_beak_pre["pre_t0_beak_4bar_inverted"] is True
    assert res_beak_pre["post_t0_beak_pole_fault"] is False


def test_v2_actor_receipt_verification_and_quiet_beak(tmp_path):
    onnx_path, receipt_path = _export_dummy_actor(tmp_path, "walk", phase_hz=1.2, name="actor_00050.onnx")
    world = NativeWorld("light", False)
    actor = V2Actor(world, onnx_path, expected_skill="walk")
    assert actor.phase_hz == pytest.approx(1.2)
    assert actor.policy_receipt_path == str(receipt_path)

    # Corrupt receipt SHA -> fail closed
    data = json.loads(receipt_path.read_text())
    data["actor_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        V2Actor(world, onnx_path, expected_skill="walk")


def test_summarize_cells_18_of_20_and_promote_guards(tmp_path):
    trials = [
        {"id": f"t_{i}", "mass": "light", "hot": False, "scene_bucket": "flat", "pass": i < 18}
        for i in range(20)
    ]
    cells, ok = summarize_cells(trials, cell_keys=("mass", "hot", "scene_bucket"), required_per_cell=18, total_per_cell=20)
    assert ok is True and cells[0]["passed"] == 18

    trials_fail = [
        {"id": f"t_{i}", "mass": "light", "hot": False, "scene_bucket": "flat", "pass": i < 17}
        for i in range(20)
    ]
    _, ok_fail = summarize_cells(trials_fail, cell_keys=("mass", "hot", "scene_bucket"), required_per_cell=18, total_per_cell=20)
    assert ok_fail is False

    with pytest.raises(ValueError, match="did not pass"):
        promote_final_receipt({"skill": "walk", "pass": True, "is_full_blind_gate": False}, eval_root=tmp_path)

    # Standup Option A requires full blind gate + 4 non-empty MP4s and preserves raw_exact_200hz_all18_pass=False
    fake_vids = []
    for d in ("front", "back", "left", "right"):
        vp = tmp_path / f"standup_{d}.mp4"
        vp.write_bytes(b"\x00" * 2048)
        fake_vids.append(str(vp))
    with pytest.raises(ValueError, match="did not pass"):
        promote_final_receipt(
            {
                "skill": "standup",
                "pass": False,
                "raw_exact_200hz_all18_pass": False,
                "option_a_pass": True,
                "is_full_blind_gate": True,
                "videos": fake_vids[:3],  # missing 4th direction
            },
            eval_root=tmp_path,
        )
    dest = promote_final_receipt(
        {
            "skill": "standup",
            "pass": False,
            "raw_exact_200hz_all18_pass": False,
            "cf_hold_all18_pass": True,
            "option_a_pass": True,
            "is_full_blind_gate": True,
            "videos": fake_vids,
        },
        eval_root=tmp_path,
    )
    promoted = json.loads(dest.read_text())
    assert promoted["pass"] is False and promoted["raw_exact_200hz_all18_pass"] is False
    assert promoted["option_a_pass"] is True and promoted["cf_hold_all18_pass"] is True


def test_predecessor_starts_and_blind_fixtures():
    world = NativeWorld("light", False)
    preds = build_predecessor_run_starts(world)
    assert len(preds) == 8
    blind = build_blind_locomotion_start(world, mass="light", hot=False, scene="flat", trial_index=0)
    assert blind["qpos"][world.spec.qpos_adr[BEAK_AXIS]] == 0.0
    assert np.any(blind["qpos"][world.spec.qpos_adr] != world.spec.stand[world.spec.qpos_adr])
    snap, _, _, init_ex = build_jittered_fall_fixture(world, "back", 0)
    assert snap is not None and init_ex.shape == (N_JOINTS,)
    w_hc = NativeWorld("heavy", False)
    for idx in (13, 17):
        s_hc, _, _, ex_hc = build_jittered_fall_fixture(w_hc, "left", idx, zero_beak_jitter=True)
        assert s_hc is not None, f"left/heavy/cold idx={idx} failed to settle"
        assert "pre_t0_beak_4bar_inverted" in s_hc
        assert s_hc["pre_t0_beak_4bar_inverted"] is bool(ex_hc[BEAK_AXIS] > 0.001)

    cf_w = CFImplicitBeakWorld("heavy", False)
    assert float(cf_w.drive.kd[BEAK_AXIS]) == 0.0
    assert float(cf_w.model.dof_damping[cf_w.spec.qvel_adr[BEAK_AXIS]]) > 0.20
    cf_w.reset()
    assert float(cf_w.drive.kd[BEAK_AXIS]) == 0.0
    cf_cw = CFImplicitBeakCargoWorld(kind="blue", pose=CargoPose(), mass="heavy", hot=True)
    assert float(cf_cw.drive.kd[BEAK_AXIS]) == 0.0
    assert float(cf_cw.model.dof_damping[cf_cw.spec.qvel_adr[BEAK_AXIS]]) > 0.20
    snap_cw = cf_cw.snapshot()
    cf_cw.reset()
    assert float(cf_cw.drive.kd[BEAK_AXIS]) == 0.0
    cf_cw.restore(snap_cw)
    assert float(cf_cw.drive.kd[BEAK_AXIS]) == 0.0
    scen = build_pickup_scenario("red", "heavy", True, 3)
    assert math.hypot(scen["placement_xy"][0] - scen["pose"].x, scen["placement_xy"][1] - scen["pose"].y) >= 0.19


def test_suite_quick_runs_and_video_rendering(tmp_path):
    # Export dummy actors for each skill and verify quick suite + dual-view + 8x slowmo MP4 generation
    walk_onnx, walk_json = _export_dummy_actor(tmp_path / "w", "walk", phase_hz=1.2)
    run_onnx, run_json = _export_dummy_actor(tmp_path / "r", "run", phase_hz=1.5)
    st_onnx, st_json = _export_dummy_actor(tmp_path / "s", "standup", phase_hz=0.0)
    pk_onnx, pk_json = _export_dummy_actor(tmp_path / "p", "pickup", phase_hz=0.0)

    w_rep = eval_walk_suite(
        walk_onnx,
        policy_json=walk_json,
        quick=True,
        workers=1,
        corners=(("light", False),),
        scenes=("flat",),
        trials_per_cell=1,
        video_dir=tmp_path / "vid_w",
        out_json=tmp_path / "w_quick.json",
    )
    assert w_rep["skill"] == "walk" and w_rep["pass"] is False and w_rep["is_full_blind_gate"] is False
    assert "cells_5axis_neck_head" in w_rep and "cells_6axis_incl_beak" in w_rep
    assert "pass_5axis_neck_head" in w_rep and "pass_6axis_incl_beak" in w_rep
    assert len(w_rep["videos"]) == 1 and Path(w_rep["videos"][0]).stat().st_size > 1024

    # Exercise _run_walk_program directly on upper_six (verifying UPPER / UPPER_AMPLITUDE imports)
    w_upper = NativeWorld("light", False)
    walk_actor = V2Actor(w_upper, walk_onnx, policy_json=walk_json, expected_skill="walk")
    upper_res, _, _ = _run_walk_program(
        w_upper,
        walk_actor,
        (Phase("upper_six", 1.0, (0.0, 0.0, 0.0), "upper"),),
        start_qpos=w_upper.spec.stand.copy(),
        trial_index=0,
        part_name="stand",
        quick=True,
    )
    assert "upper_six" in upper_res["checks"]
    assert "upper_5axis_neck_head" in upper_res["checks"]["upper_six"]
    assert "upper_6axis_incl_beak" in upper_res["checks"]["upper_six"]

    # Exercise predecessor beak preclose on make_starts[21] (raw_qb0=-0.00609)
    preds = build_predecessor_run_starts(w_upper)
    pred_rep = eval_run(
        run_onnx,
        policy_json=run_json,
        mass="light",
        hot=False,
        scene="flat",
        trial_index=1,
        cohort="predecessor",
        custom_start_qpos=preds[1]["qpos"],
        duration=2.0,
        stop_duration=1.0,
        quick=True,
    )
    assert pred_rep["predecessor_beak_preclose"]["preclose_safety_pass"] is True
    assert abs(pred_rep["predecessor_beak_preclose"]["settled_qb0_rad"]) < 0.001

    r_rep = eval_run_suite(
        run_onnx,
        policy_json=run_json,
        quick=True,
        workers=1,
        corners=(("light", False),),
        scenes=("flat",),
        trials_per_cell=1,
        video_dir=tmp_path / "vid_r",
        out_json=tmp_path / "r_quick.json",
    )
    assert r_rep["skill"] == "run" and r_rep["pass"] is False and r_rep["is_full_blind_gate"] is False
    assert len(r_rep["videos"]) == 1
    assert Path(r_rep["videos"][0]["dual_view_1x"]).stat().st_size > 1024
    assert Path(r_rep["videos"][0]["feet_closeup_8x"]).stat().st_size > 1024

    sweep = eval_run_speed_sweep(
        run_onnx,
        policy_json=run_json,
        speeds=(0.70, 0.80),
        corners=(("light", False),),
        duration=4.0,
        workers=1,
        out_json=tmp_path / "r_sweep.json",
    )
    assert sweep["mode"] == "speed_sweep" and sweep["pass"] is False and len(sweep["summary_by_speed"]) == 2

    s_rep = eval_standup_suite(
        st_onnx,
        policy_json=st_json,
        quick=True,
        workers=1,
        directions=("back",),
        corners=(("light", False),),
        trials_per_cell=1,
        standup_lens="all",
        video_dir=tmp_path / "vid_s",
        out_json=tmp_path / "s_quick.json",
    )
    assert s_rep["skill"] == "standup" and s_rep["pass"] is False and len(s_rep["videos"]) == 1
    assert s_rep["raw_exact_200hz_all18_pass"] is False
    assert s_rep["option_a_pass"] is False
    assert isinstance(s_rep["cf_hold_all18_pass"], bool)
    assert set(s_rep["option_a_gate"]) == {
        "raw_exact_200hz_non_beak_pass",
        "valid_start_exact_200hz_non_beak_pass",
        "cf_implicit_beak_kd_non_beak_pass",
        "cf_hold_all18_pass",
        "all_lenses_full_gate",
    }
    assert set(s_rep["lenses"]) == {"raw_exact_200hz", "valid_start_exact_200hz", "cf_implicit_beak_kd"}
    assert s_rep["lenses"]["cf_implicit_beak_kd"]["plant_mode"] == "CF_IMPLICIT_KD_COUNTERFACTUAL"
    assert s_rep["lenses"]["cf_implicit_beak_kd"]["pass"] is False
    assert "cf_hold_all18_pass" in s_rep["lenses"]["cf_implicit_beak_kd"]
    assert "cf_hold_all18_pass" in s_rep["lenses"]["cf_implicit_beak_kd"]["trials"][0]
    assert s_rep["lenses"]["valid_start_exact_200hz"]["trials"][0]["pre_t0_beak_4bar_inverted"] is False
    assert "non_beak_pass" in s_rep["lenses"]["raw_exact_200hz"]["trials"][0]

    s_cf_only = eval_standup_suite(
        st_onnx,
        policy_json=st_json,
        quick=True,
        workers=1,
        directions=("back",),
        corners=(("light", False),),
        trials_per_cell=1,
        standup_lens="cf_implicit_beak_kd",
    )
    assert s_cf_only["pass"] is False and s_cf_only["quick_pass"] is False
    assert s_cf_only["plant_mode"] == "CF_IMPLICIT_KD_COUNTERFACTUAL"

    p_rep = eval_pickup_suite(
        pk_onnx,
        policy_json=pk_json,
        quick=True,
        workers=1,
        kinds=("standard",),
        corners=(("light", False),),
        trials_per_cell=1,
        video_dir=tmp_path / "vid_p",
        out_json=tmp_path / "p_quick.json",
    )
    assert p_rep["skill"] == "pickup" and p_rep["pass"] is False and len(p_rep["videos"]) == 1
    assert p_rep["plant_mode"] == "EXACT_200HZ" and p_rep["cf_implicit_beak_kd"] is False

    p_cf_rep = eval_pickup_suite(
        pk_onnx,
        policy_json=pk_json,
        quick=True,
        cf_implicit_beak_kd=True,
        workers=1,
        kinds=("blue",),
        corners=(("light", False),),
        trials_per_cell=1,
        video_dir=tmp_path / "vid_p_cf",
        out_json=tmp_path / "p_cf_quick.json",
    )
    assert p_cf_rep["skill"] == "pickup"
    assert p_cf_rep["plant_mode"] == "CF_IMPLICIT_KD_COUNTERFACTUAL"
    assert p_cf_rep["cf_implicit_beak_kd"] is True
    assert p_cf_rep["pass"] is False and p_cf_rep["exact_200hz_all18_pass"] is False
    assert p_cf_rep["quick_pass"] is False
    assert isinstance(p_cf_rep["cf_quick_pass"], bool)
    assert p_cf_rep["trials"][0]["plant_mode"] == "CF_IMPLICIT_KD_COUNTERFACTUAL"
    assert len(p_cf_rep["videos"]) == 1 and "_cf_implicit_kd.mp4" in p_cf_rep["videos"][0]

    # Also test multiprocessing workers=2 and 8x slow-motion feet-closeup rendering on heldout-moderate-0
    r_mp = eval_run_suite(
        run_onnx,
        policy_json=run_json,
        quick=True,
        workers=2,
        corners=(("light", False),),
        scenes=("heldout-moderate-*",),
        trials_per_cell=1,
    )
    assert len(r_mp["trials"]) == 3  # 1 corner trial + 2 quick predecessor trials

    # Render a multi-frame 8x slowmo clip on heldout-moderate-0 with simulated flight samples
    w_mod = NativeWorld("light", False, model=load_terrain_model("light", "heldout-moderate-0"))
    st_mod = build_blind_locomotion_start(w_mod, mass="light", hot=False, scene="heldout-moderate-0", trial_index=0)
    w_mod.reset(qpos=st_mod["qpos"])
    tr_mod = FastRawTrace(w_mod)
    soles_mod = []
    for _ in range(25):  # 0.5 s = 100 substeps -> 4s @ 25fps 8x slowmo
        w_mod.step(w_mod.spec.neutral, observer=lambda w, b, r: (tr_mod(w, b, r), soles_mod.append(tr_mod.scratch.site_xpos[tr_mod.sites].copy())))
    arr_mod = tr_mod.arrays()
    arr_mod["sole_position"] = np.asarray(soles_mod)
    arr_mod["foot_force"][20:26, :] = 0.0
    arr_mod["clearance"][20:26, :] = 0.012
    npz_mod = tmp_path / "mod_slowmo.trace.npz"
    write_npz(npz_mod, **arr_mod)
    slow_mp4 = render_feet_closeup_slowmo(
        npz_mod,
        tmp_path / "mod_8x_feet.mp4",
        mass="light",
        condition="cold",
        scene="heldout-moderate-0",
        window_s=(0.0, 0.5),
    )
    assert slow_mp4.is_file() and slow_mp4.stat().st_size > 4096
    meta = json.loads(slow_mp4.with_suffix(".json").read_text())
    assert meta["slowmo_factor"] == 8 and meta["rendered_frames"] == 100


def test_pickup_cli_cf_flag_and_colab_eval_helpers(tmp_path):
    cmd_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.goose_v03_ppo.v2.eval.suite",
            "--skill",
            "walk",
            "--actor",
            str(tmp_path / "missing.onnx"),
            "--cf-implicit-beak-kd",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cmd_res.returncode != 0
    assert "--cf-implicit-beak-kd applies only to --skill pickup" in cmd_res.stderr

    remote_cmd = _build_remote_suite_cmd(
        remote_pythonpath="/content/sai_lab:/content/sai_lab/overlays/goose_source007_plane315_001",
        mujoco_gl="egl",
        remote_workers=8,
        skill="pickup",
        remote_inputs={"actor": "/content/sai_lab/eval_inputs/pickup/actor.onnx"},
        remote_video_dir="/content/sai_lab/eval_out/pickup",
        remote_out_json="/content/sai_lab/eval_out/pickup/pickup_cf.json",
        cf_implicit_beak_kd=True,
    )
    assert "GOOSE_EVAL_COLAB_MAX_WORKERS=8" in remote_cmd
    assert "--cf-implicit-beak-kd" in remote_cmd

    rewritten = _rewrite_pulled_paths(
        {
            "skill": "run",
            "actor": "/content/sai_lab/eval_inputs/run/actor.onnx",
            "policy_receipt": "/content/sai_lab/eval_inputs/run/policy.json",
            "videos": [
                {
                    "dual_view_1x": "/content/sai_lab/eval_out/run/run_flat_1x.mp4",
                    "feet_closeup_8x": "/content/sai_lab/eval_out/run/run_flat_8x.mp4",
                }
            ],
            "trials": [{"id": "t0", "video": "/content/sai_lab/eval_out/run/run_flat_1x.mp4"}],
        },
        remote_out_dir="/content/sai_lab/eval_out/run",
        local_out_dir=tmp_path / "eval_run",
        local_actor=tmp_path / "local_actor.onnx",
        local_policy_json=tmp_path / "local_policy.json",
    )
    assert rewritten["actor"] == str((tmp_path / "local_actor.onnx").resolve())
    assert rewritten["policy_receipt"] == str((tmp_path / "local_policy.json").resolve())
    assert rewritten["videos"][0]["dual_view_1x"] == str((tmp_path / "eval_run/run_flat_1x.mp4").resolve())
    assert rewritten["trials"][0]["video"] == str((tmp_path / "eval_run/run_flat_1x.mp4").resolve())

    assert DEFAULT_EVAL_TIERS == ("H100", "G4", "A100", "L4", "T4", "V5E1", "V6E1", "CPU_HIGHMEM", "CPU")
    probe_script = _render_deps_probe_script()
    assert "eval " not in probe_script
    assert "/tmp/colab_nvidia_egl.json" in probe_script
    if shutil.which("bash"):
        subprocess.run(["bash", "-n"], input=probe_script.replace("\r\n", "\n").encode("utf-8"), check=True)
