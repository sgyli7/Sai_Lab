"""Unit tests for Goose V3 100 Hz ABI, CerebellumController, and 12-category terrain arena."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from torch import nn

from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.v3.abi import (
    CerebellumController,
    V3_ABI_VERSION,
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_BEAK_MAX_RAD,
    V3_BEAK_MIN_RAD,
    V3_COMMAND_DIM,
    V3_COMMAND_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_MAX_M,
    V3_HEIGHT_SCAN_MIN_M,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_IMPLICIT_KD,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PHYSICS_DT,
    V3_POLICY_DT,
    V3_PREV_ACTION_SLICE,
    V3_PROPRIO_DIM,
    V3_PROPRIO_SLICE,
    V3_SUBSTEPS,
    V3ImplicitDrive,
    V3SafetyConfig,
    V3UnifiedTargets,
    compute_v3_joint_stability,
    export_v3_onnx,
    make_v3_command,
    make_v3_observation,
    v3_height_scan_points_local,
    v3_proprio_frame,
)
from experiments.goose_v03_ppo.v3.terrain_arena import (
    ARENA_GRID_COLS,
    ARENA_TILE_HALF_EXTENT_M,
    ARENA_TILE_SPACING_M,
    FLOOR_Z_BASE,
    OPEN_ROUGH_FLAT_ARENA_CENTER_XY,
    V3_ALL_TILES,
    V3_PARITY_TILES,
    V3_PLAYGROUND_TILES,
    V3_TERRAIN_CATEGORIES,
    V3CPUTerrainWorld,
    V3SensorActuatorDR,
    V3SensorActuatorDRConfig,
    build_v3_arena_model,
)


def _spec(mass: str = "light"):
    return spec_for(mass, load_model(mass))


class _DummyV3Actor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(V3_OBS_DIM, 32), nn.Tanh(), nn.Linear(32, V3_N_JOINTS))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def test_v3_obs_dim_and_blind_mask_zeroing() -> None:
    assert V3_ABI_VERSION == 3
    assert math.isclose(V3_PHYSICS_DT, 0.010, abs_tol=1e-9)
    assert math.isclose(V3_POLICY_DT, 0.020, abs_tol=1e-9)
    assert V3_SUBSTEPS == 2
    assert V3_IMPLICIT_KD is True
    assert V3_HISTORY * V3_FRAME_DIM == V3_PROPRIO_DIM == 256
    assert V3_COMMAND_DIM == 14
    assert V3_HEIGHT_SCAN_NX == 17 and V3_HEIGHT_SCAN_NY == 11
    assert V3_HEIGHT_SCAN_DIM == 187
    assert V3_OBS_DIM == 458
    assert V3_PROPRIO_SLICE == slice(0, 256)
    assert V3_PREV_ACTION_SLICE == slice(234, 252)
    assert V3_COMMAND_SLICE == slice(256, 270)
    assert V3_EXTERO_VALID_SLICE == slice(270, 271)
    assert V3_HEIGHT_SCAN_SLICE == slice(271, 458)

    pts = v3_height_scan_points_local()
    assert pts.shape == (V3_HEIGHT_SCAN_DIM, 2)
    assert math.isclose(float(pts[:, 0].min()), -0.40, abs_tol=1e-6)
    assert math.isclose(float(pts[:, 0].max()), 1.20, abs_tol=1e-6)
    assert math.isclose(float(pts[:, 1].min()), -0.50, abs_tol=1e-6)
    assert math.isclose(float(pts[:, 1].max()), 0.50, abs_tol=1e-6)

    spec = _spec("light")
    qpos = torch.tensor(spec.stand, dtype=torch.float32).unsqueeze(0).repeat(2, 1)
    qvel = torch.zeros((2, 26), dtype=torch.float32)
    prev = torch.zeros((2, V3_N_JOINTS), dtype=torch.float32)
    frame = v3_proprio_frame(
        qpos,
        qvel,
        prev,
        torch.tensor(spec.qpos_adr, dtype=torch.long),
        torch.tensor(spec.qvel_adr, dtype=torch.long),
        torch.tensor(spec.neutral, dtype=torch.float32),
    )
    assert frame.shape == (2, V3_FRAME_DIM)
    hist = frame.unsqueeze(1).repeat(1, V3_HISTORY, 1)
    cmd = torch.from_numpy(make_v3_command(vx=0.4, mode="locomotion")).unsqueeze(0).repeat(2, 1)
    raw_scan = torch.full((2, V3_HEIGHT_SCAN_DIM), 2.5, dtype=torch.float32)
    raw_scan[:, 0] = -3.0

    obs = make_v3_observation(hist, cmd, extero_valid=torch.tensor([1.0, 0.0]), height_scan=raw_scan)
    assert obs.shape == (2, V3_OBS_DIM)
    assert obs.dtype == torch.float32
    assert torch.isclose(obs[0, V3_EXTERO_VALID_SLICE], torch.tensor([1.0])).all()
    assert torch.isclose(obs[1, V3_EXTERO_VALID_SLICE], torch.tensor([0.0])).all()
    assert math.isclose(float(obs[0, V3_HEIGHT_SCAN_SLICE][0]), V3_HEIGHT_SCAN_MIN_M, abs_tol=1e-6)
    assert math.isclose(float(obs[0, V3_HEIGHT_SCAN_SLICE][1]), V3_HEIGHT_SCAN_MAX_M, abs_tol=1e-6)
    assert torch.equal(obs[1, V3_HEIGHT_SCAN_SLICE], torch.zeros(V3_HEIGHT_SCAN_DIM, dtype=torch.float32))


@pytest.mark.parametrize("mass", ("light", "heavy"))
def test_v3_unified_targets_strict_hard_limits_and_beak_gate(mass: str, tmp_path: Path) -> None:
    spec = _spec(mass)
    umap = V3UnifiedTargets(spec)
    assert umap.hard_lo.shape == (V3_N_JOINTS,)
    assert umap.hard_hi.shape == (V3_N_JOINTS,)

    # Extreme actions and corrupted obs previous-action values must stay strictly inside [hard_lo, hard_hi]
    batch = 16
    hist = torch.zeros((batch, V3_HISTORY, V3_FRAME_DIM), dtype=torch.float32)
    hist[:, -1, 42:60] = torch.linspace(-1e3, 1e3, batch).unsqueeze(-1)  # out-of-range prev_act slot (234:252)
    cmds = torch.zeros((batch, V3_COMMAND_DIM), dtype=torch.float32)
    cmds[:, 11] = 1.0
    cmds[1::2, V3_BEAK_CMD_IDX] = -0.35
    obs = make_v3_observation(hist, cmds, extero_valid=1.0)

    raw_extreme = torch.where(
        torch.arange(batch).unsqueeze(-1) % 2 == 0,
        torch.full((batch, V3_N_JOINTS), 1e4),
        torch.full((batch, V3_N_JOINTS), -1e4),
    )
    with torch.no_grad():
        targets = umap(raw_extreme, obs)

    assert torch.all(targets >= umap.hard_lo - 1e-7)
    assert torch.all(targets <= umap.hard_hi + 1e-7)
    assert torch.equal(targets[0::2, V3_BEAK_AXIS], torch.zeros(batch // 2))
    assert torch.all(targets[1::2, V3_BEAK_AXIS] >= V3_BEAK_MIN_RAD - 1e-7)
    assert torch.all(targets[1::2, V3_BEAK_AXIS] <= V3_BEAK_MAX_RAD + 1e-7)
    assert float(targets[1::2, V3_BEAK_AXIS].abs().max()) > 0.0

    # ONNX round-trip parity verification via ORT
    actor = _DummyV3Actor()
    onnx_path = tmp_path / f"v3_{mass}_actor.onnx"
    receipt = export_v3_onnx(actor, umap, onnx_path, obs[:4], metadata={"mass": mass})
    assert onnx_path.is_file()
    assert receipt["ort_parity_max_abs_rad"]["overall"] < 1e-4
    assert receipt["quiet_beak_verified"] is True


@pytest.mark.parametrize("mass", ("light", "heavy"))
def test_v3_18_joint_100hz_implicit_pd_stability(mass: str) -> None:
    rows = compute_v3_joint_stability(mass, dt=V3_PHYSICS_DT, implicit_kd=True)
    assert len(rows) == V3_N_JOINTS
    by_name = {r["joint"]: r for r in rows}
    for r in rows:
        assert r["stable"] is True, f"{mass} joint {r['joint']} unstable at 100 Hz: {r['max_abs_eig']}"
        assert r["max_abs_eig"] < 1.0
    # Verify explicit kd on beak_input_rotor would fail 100 Hz Nyquist (> 1.0), proving implicit_kd necessity
    assert by_name["beak_input_rotor"]["explicit_kd_max_abs_eig"] > 1.0
    assert by_name["beak_input_rotor"]["max_abs_eig"] < 1.0
    assert by_name["left_ankle_roll"]["max_abs_eig"] < 1.0
    assert by_name["right_ankle_roll"]["max_abs_eig"] < 1.0


def test_v3_cerebellum_dual_mode_safety_and_auto_standup() -> None:
    spec = _spec("light")
    ctrl = CerebellumController(spec, safety=V3SafetyConfig())
    stand_q = np.asarray(spec.stand, dtype=np.float32)
    zeros_v = np.zeros(26, dtype=np.float32)

    base_sensors = {
        "qpos": stand_q.copy(),
        "qvel": zeros_v.copy(),
        "foot_contact": np.array([1.0, 1.0], dtype=np.float32),
        "head_beak_force_n": 0.0,
        "self_penetration_min_m": 0.0,
        "positive_power_w": 120.0,
        "peak_torque_nm": 12.0,
        "max_thermal": 0.25,
    }

    # 3C velocity API: stand -> locomotion
    t_stand, tel0 = ctrl.step_velocity(base_sensors, vx=0.0, vy=0.0, vyaw=0.0)
    assert tel0.control_api_mode == "velocity_3c"
    assert tel0.policy_mode == "stand"
    assert tel0.all_safe is True
    assert float(tel0.beak_target_rad) == 0.0
    assert t_stand.shape == (V3_N_JOINTS,)

    _, tel1 = ctrl.step_velocity(base_sensors, vx=0.45, vy=0.10, vyaw=-0.20, upper_6dof=(0, 0, 0, 0, 0, -0.3))
    assert tel1.policy_mode == "locomotion"
    assert math.isclose(tel1.cmd_vx, 0.45, abs_tol=1e-6)
    assert tel1.beak_target_rad <= 0.0

    # VLA local waypoint/yaw closed-loop API
    _, tel_far = ctrl.step_waypoint(base_sensors, dx_local=1.0, dy_local=-0.5, dyaw_local=0.8)
    assert tel_far.control_api_mode == "vla_waypoint"
    assert tel_far.policy_mode == "locomotion"
    assert 0.0 < tel_far.cmd_vx <= ctrl.safety.vla_max_vel[0]
    assert -ctrl.safety.vla_max_vel[1] <= tel_far.cmd_vy < 0.0

    _, tel_near = ctrl.step_waypoint(base_sensors, dx_local=0.01, dy_local=0.01, dyaw_local=0.01)
    assert tel_near.policy_mode == "stand"
    assert tel_near.cmd_vx == 0.0 and tel_near.cmd_vy == 0.0 and tel_near.cmd_vyaw == 0.0

    # Auto-StandUp state machine & sustained head/beak > 5N detection + ROM tolerances
    ctrl.reset()
    fallen_q = stand_q.copy()
    fallen_q[2] = 0.05
    fallen_q[3:7] = np.array([math.cos(0.75), math.sin(0.75), 0.0, 0.0], dtype=np.float32)  # up_z = cos(1.5) ~= 0.07 < 0.55
    fallen_sensors = dict(base_sensors, qpos=fallen_q)

    for _ in range(ctrl.safety.auto_standup_trigger_ticks):
        _, tel_f = ctrl.step_velocity(fallen_sensors, vx=0.5)
    assert tel_f.auto_standup_active is True
    assert tel_f.control_api_mode == "auto_standup"
    assert tel_f.policy_mode == "standup"

    # Rise by > 1 cm, then apply sustained >= 5.0 N head/beak contact -> violation after 3 ticks (6 substeps >= 5)
    risen_q = fallen_q.copy()
    risen_q[2] = 0.12
    for _ in range(3):
        _, tel_hb = ctrl.step_velocity(dict(base_sensors, qpos=risen_q, head_beak_force_n=7.5))
    assert tel_hb.head_beak_sustained_violation is True
    assert tel_hb.head_beak_ok is False
    assert tel_hb.all_safe is False

    # Recover upright for 25 ticks -> exits standup
    recovered_q = stand_q.copy()
    for _ in range(ctrl.safety.standup_settle_ticks):
        _, tel_rec = ctrl.step_velocity(dict(base_sensors, qpos=recovered_q, head_beak_force_n=0.0))
    assert tel_rec.auto_standup_active is False

    # Verify post_stand_all18_rom_tol = 0.001 rad triggers when joint exceeds hard_hi by 0.002 rad
    bad_rom_q = stand_q.copy()
    bad_rom_q[spec.qpos_adr[0]] = float(spec.hard_ranges[0, 1]) + 0.002
    _, tel_rom = ctrl.step_velocity(dict(base_sensors, qpos=bad_rom_q))
    assert tel_rom.rom_ok is False
    assert tel_rom.max_rom_excess_rad > ctrl.safety.post_stand_all18_rom_tol


def test_v3_cpu_12_category_arena_and_100hz_stepping() -> None:
    assert len(V3_TERRAIN_CATEGORIES) == 12
    arena_model, layout = build_v3_arena_model("light")
    assert arena_model.nhfield == 0
    assert arena_model.opt.timestep == pytest.approx(V3_PHYSICS_DT)
    assert len(layout.tiles) == 12

    for tile_id in V3_ALL_TILES:
        w = V3CPUTerrainWorld("light", tile_id=tile_id)
        assert w.model.nhfield == 0
        assert w.data.ncon >= 8, f"{tile_id} expected >= 8 multi-point sole contacts, got {w.data.ncon}"
        stand = w.data.qpos[w.drive.qadr].copy()
        for k in range(5):
            targets = stand.copy()
            if tile_id in V3_PARITY_TILES:
                targets[V3_BEAK_AXIS] = -0.15 * (0.5 + 0.5 * math.sin(k))
            out = w.step(targets)
        assert np.isfinite(out["qpos"]).all()
        assert np.isfinite(out["qvel"]).all()
        assert float(out["foot_load"].sum()) > 50.0, f"{tile_id} lost foot support: {out['foot_load']}"


def test_v3_height_scan_cpu_accuracy_and_dr() -> None:
    # Gap 20 cm -> exact -1.0 m rays in trench, floor elsewhere
    w_gap = V3CPUTerrainWorld("light", tile_id="gap_20cm")
    scan_gap = w_gap.query_height_scan()
    assert int((scan_gap <= -0.999).sum()) >= 11
    assert math.isclose(float(scan_gap.max()), -0.016, abs_tol=1e-3)

    # Stairs 10 cm -> ascending steps up to 0.40 - 0.016 = +0.384 m
    w_stairs = V3CPUTerrainWorld("light", tile_id="stairs_10cm")
    scan_stairs = w_stairs.query_height_scan()
    assert math.isclose(float(scan_stairs.min()), -0.016, abs_tol=1e-3)
    assert math.isclose(float(scan_stairs.max()), 0.384, abs_tol=1e-3)

    # Overhangs -> overhead beams in group 4 must NOT corrupt floor height-scan
    w_ovh = V3CPUTerrainWorld("light", tile_id="overhangs")
    scan_ovh = w_ovh.query_height_scan()
    assert np.allclose(scan_ovh, -0.016, atol=1e-3)

    # Rough cobbles -> continuous mortar subfloor + rough blocks, zero false -1.0 gaps
    w_cob = V3CPUTerrainWorld("light", tile_id="rough_cobbles")
    scan_cob = w_cob.query_height_scan()
    assert int((scan_cob <= -0.999).sum()) == 0
    assert -0.10 <= float(scan_cob.min()) < float(scan_cob.max()) <= 0.08

    # Dynamic perturb -> tilting mocap platform reflects in height scan
    w_dyn = V3CPUTerrainWorld("light", tile_id="dynamic_perturb")
    scan0 = w_dyn.query_height_scan()
    tilt = math.radians(8.0)
    w_dyn.data.mocap_quat[0] = [math.cos(0.5 * tilt), 0.0, math.sin(0.5 * tilt), 0.0]
    scan1 = w_dyn.query_height_scan()
    assert np.allclose(scan0, -0.016, atol=1e-3)
    assert float(scan1.max() - scan1.min()) > 0.15

    # Blind zeroing on CPU query
    assert np.all(w_stairs.query_height_scan(extero_valid=0.0) == 0.0)

    # Category-12 DR: blind dropout (50%), lag, patch masking, noise
    dr = V3SensorActuatorDR(
        64,
        "cpu",
        V3SensorActuatorDRConfig(
            enabled=True,
            blind_dropout_prob=0.5,
            height_noise_std_m=0.0,
            patch_mask_prob=0.0,
            obs_lag_frames_range=(2, 2),
        ),
    )
    s0 = torch.full((64, V3_HEIGHT_SCAN_DIM), 0.10)
    s1 = torch.full((64, V3_HEIGHT_SCAN_DIM), 0.25)
    s2 = torch.full((64, V3_HEIGHT_SCAN_DIM), -0.20)
    dr.reset(torch.ones(64, dtype=torch.bool), initial_scan=s0)
    dr.apply(s1)
    valid, out2 = dr.apply(s2)
    blind_mask = (valid[:, 0] < 0.5)
    assert 10 < int(blind_mask.sum()) < 54  # ~50% blind
    assert torch.all(out2[blind_mask] == 0.0)
    assert torch.allclose(out2[~blind_mask], torch.full_like(out2[~blind_mask], 0.10), atol=1e-5)


def test_v3_void_ground_non_colliding() -> None:
    arena_model, _ = build_v3_arena_model("light")
    gid = arena_model.geom("ground").id
    assert int(arena_model.geom_contype[gid]) == 0
    assert int(arena_model.geom_conaffinity[gid]) == 0
    assert int(arena_model.geom_group[gid]) == 5


def test_v3_open_rough_flat_playground_and_13_tile_arena() -> None:
    # Hard invariants: canonical 12-category layout constants remain strictly untouched
    assert len(V3_TERRAIN_CATEGORIES) == 12
    assert ARENA_GRID_COLS == 4
    assert ARENA_TILE_SPACING_M == pytest.approx(10.0)
    assert ARENA_TILE_HALF_EXTENT_M == pytest.approx(3.2)
    assert V3_PLAYGROUND_TILES == ("open_rough_flat",)
    assert "open_rough_flat" not in V3_TERRAIN_CATEGORIES
    assert "open_rough_flat" in V3_ALL_TILES

    # Single-tile open_rough_flat: 24x24 m, <=80 geoms, nhfield==0, gentle <=3 deg roughness, valid scan at (+-8, +-8)
    w = V3CPUTerrainWorld("light", tile_id="open_rough_flat", arena=False)
    assert w.model.nhfield == 0
    assert w.tile.category == "flat_micro"
    assert len(w.tile.floor_geom_names) <= 80
    assert w.data.ncon >= 8

    # Check every geom's tilt <= 3.0 deg and footprint within [-12.01, +12.01]^2
    mujoco.mj_kinematics(w.model, w.data)
    for gname in w.tile.floor_geom_names:
        gid = int(w.model.geom(gname).id)
        xmat = w.data.geom_xmat[gid].reshape(3, 3)
        up_z = float(xmat[2, 2])
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
        assert tilt_deg <= 3.0 + 1e-4, f"{gname} tilt {tilt_deg:.2f} deg > 3.0 deg"
        gx, gy = float(w.data.geom_xpos[gid, 0]), float(w.data.geom_xpos[gid, 1])
        hx, hy, _ = (float(v) for v in w.model.geom_size[gid])
        assert abs(gx) + hx <= 12.05 and abs(gy) + hy <= 12.05, f"{gname} exceeds 24x24m bounds"

    # Height scan valid (zero -1.0 void hits) across central and (+-8m, +-8m) probes with real roughness variation
    surf_zs: list[np.ndarray] = []
    q_base = w.data.qpos.copy()
    for px, py in ((0.0, 0.0), (-8.0, -8.0), (-8.0, 8.0), (8.0, -8.0), (8.0, 8.0), (9.0, 0.0), (0.0, -9.0)):
        q_probe = q_base.copy()
        q_probe[0] = px
        q_probe[1] = py
        w.reset(qpos=q_probe, qvel=np.zeros(w.model.nv, dtype=np.float64))
        scan = w.query_height_scan(extero_valid=1.0)
        assert scan.shape == (V3_HEIGHT_SCAN_DIM,)
        assert np.isfinite(scan).all()
        assert int((scan <= V3_HEIGHT_SCAN_MIN_M + 1e-3).sum()) == 0, f"Void hit at ({px}, {py})"
        world_z = scan + float(q_probe[2])
        assert float(world_z.min()) >= FLOOR_Z_BASE - 0.0155
        assert float(world_z.max()) <= FLOOR_Z_BASE + 0.0195
        surf_zs.append(world_z)
    all_z = np.concatenate(surf_zs)
    assert float(all_z.max() - all_z.min()) >= 0.010, "Expected non-trivial micro-roughness variation"

    # Multi-tile 13-tile arena: canonical 12 centers preserved, open_rough_flat isolated at (15.0, 44.0), zero overlap
    teleop_cats = V3_TERRAIN_CATEGORIES + V3_PLAYGROUND_TILES
    arena_model, arena_layout = build_v3_arena_model("light", categories=teleop_cats)
    assert arena_model.nhfield == 0
    assert len(arena_layout.tiles) == 13
    for idx, cat in enumerate(V3_TERRAIN_CATEGORIES):
        exp_xy = (float((idx % ARENA_GRID_COLS) * ARENA_TILE_SPACING_M), float((idx // ARENA_GRID_COLS) * ARENA_TILE_SPACING_M))
        assert arena_layout.tile_by_id[cat].center_xy == exp_xy
    pg_tile = arena_layout.tile_by_id["open_rough_flat"]
    assert pg_tile.center_xy == OPEN_ROUGH_FLAT_ARENA_CENTER_XY == (15.0, 44.0)

    adata = mujoco.MjData(arena_model)
    mujoco.mj_kinematics(arena_model, adata)
    canon_max_y = max(
        float(adata.geom_xpos[gid, 1]) + float(arena_model.geom_size[gid, 1])
        for cat in V3_TERRAIN_CATEGORIES
        for gid in arena_layout.floor_geom_ids_by_tile[cat]
    )
    pg_min_y = min(
        float(adata.geom_xpos[gid, 1]) - float(arena_model.geom_size[gid, 1])
        for gid in arena_layout.floor_geom_ids_by_tile["open_rough_flat"]
    )
    assert pg_min_y - canon_max_y >= 8.0, f"Insufficient air gap: pg_min_y={pg_min_y:.2f}, canon_max_y={canon_max_y:.2f}"
