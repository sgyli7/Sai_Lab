"""Independent CPU 100 Hz held-out evaluation suite (48 trials + dual-view videos) for V3 Locomotion ONNX."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from typing import Any, Sequence
import zlib

import mujoco
import numpy as np
import onnxruntime as ort
import torch

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import write_json, write_npz
from ..abi import (
    V3_BEAK_AXIS,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HISTORY,
    V3_NON_CYCLIC_CLOCK,
    V3_POLICY_DT,
    V3UnifiedTargets,
    make_v3_command,
    make_v3_observation,
    v3_proprio_frame,
)
from ..common.media_v3 import render_v3_dual_view
from ..terrain_arena import FLOOR_Z_BASE, V3_TERRAIN_CATEGORIES, V3CPUTerrainWorld
from .task import LOCO_KNEE_BEND, LOCO_NOMINAL_COM_H, LOCO_PHASE_HZ, TILE_SAFE_BOUNDS, TILE_SPAWN_SPECS

STANDARD_4_TILES: frozenset[str] = frozenset({"flat_micro", "slopes_multi", "stairs_varied", "rough_cobbles"})
NORMAL_GAIT_TILES: frozenset[str] = frozenset(
    {"flat_micro", "open_rough_flat", "friction_compliance", "overhangs", "sensor_actuator_dr", "flat"}
)
SPRINT_MULTI_TILES: tuple[str, ...] = (
    "open_rough_flat",
    "flat_micro",
    "slopes_multi",
    "rough_cobbles",
    "friction_compliance",
    "stairs_varied",
    "curbs_dropoffs",
    "gaps_trenches",
)
SHOWCASE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("stairs_varied", "light", "perceptive"),
    ("gaps_trenches", "light", "perceptive"),
    ("stepping_stones_beams", "light", "perceptive"),
    ("slopes_multi", "heavy", "perceptive"),
    ("overhangs", "light", "perceptive"),
    ("rough_cobbles", "heavy", "blind"),
)

EVAL_DURATION_S: dict[str, float] = {
    "flat_micro": 9.0,
    "slopes_multi": 9.0,
    "stairs_varied": 9.0,
    "stepping_stones_beams": 8.0,
    "gaps_trenches": 8.0,
    "curbs_dropoffs": 9.0,
    "rough_cobbles": 8.0,
    "overhangs": 8.0,
    "friction_compliance": 8.0,
    "dynamic_perturb": 8.0,
    "standup_clutter": 8.0,
    "sensor_actuator_dr": 8.0,
    "open_rough_flat": 14.0,
}

MIN_TRAVERSAL_M: dict[str, float] = {
    "dynamic_perturb": 0.90,
    "standup_clutter": 1.00,
    "open_rough_flat": 4.00,
}
SPRINT_MIN_TRAVERSAL_M: dict[str, float] = {
    "open_rough_flat": 5.00,
}
DEFAULT_MIN_TRAVERSAL_M = 1.50
GAIT_CADENCE_MIN_STEPS_S = 1.2
GAIT_CADENCE_MAX_STEPS_S = 3.0
GAIT_FOOT_SEP_X_MIN_MM = 140.0
GAIT_STRIDE_ADV_MIN_MM = 140.0
GAIT_SPRINT_CADENCE_MIN_STEPS_S = 1.4
GAIT_SPRINT_CADENCE_MAX_STEPS_S = 3.4
GAIT_SPRINT_FOOT_SEP_X_MIN_MM = 160.0
GAIT_SPRINT_STRIDE_ADV_MIN_MM = 180.0
GAIT_ROUGH_CADENCE_MIN_STEPS_S = 1.0
GAIT_ROUGH_CADENCE_MAX_STEPS_S = 4.5
GAIT_ROUGH_FOOT_SEP_X_MIN_MM = 110.0
GAIT_ROUGH_STRIDE_ADV_MIN_MM = 85.0


def gait_tier_for_tile(tile_id: str) -> str:
    """Classify a tile into 'normal_strict' (smooth/flat/sprint anti-shuffle) vs 'rough_balance'."""
    return "normal_strict" if tile_id in NORMAL_GAIT_TILES else "rough_balance"


def _eval_gait_and_stall_gates(
    tile_id: str,
    *,
    dur_s: float,
    moving_s: float,
    course_completed: bool,
    traversal_m: float,
    moving_cmd_progress_m: float,
    cadence_steps_per_s: float,
    stride_advance_mm: float,
    foot_sep_x_p95_mm: float,
    eval_suite: str = "standard",
    survived: bool = True,
) -> tuple[bool, bool]:
    """Check anti-stall forward progress and tiered big-stride / rough balance-recovery gait gates."""
    base_dur = float(EVAL_DURATION_S.get(tile_id, 8.0))
    dur_scale = min(1.0, max(0.0, float(dur_s)) / max(1e-6, base_dur))
    min_map = SPRINT_MIN_TRAVERSAL_M if eval_suite == "sprint_multi" else MIN_TRAVERSAL_M
    min_req = float(min_map.get(tile_id, MIN_TRAVERSAL_M.get(tile_id, DEFAULT_MIN_TRAVERSAL_M))) * dur_scale
    effective_progress_m = max(float(traversal_m), float(moving_cmd_progress_m))
    not_stalled = bool(course_completed or (effective_progress_m >= min_req))
    if moving_s >= 1.5:
        if gait_tier_for_tile(tile_id) == "normal_strict":
            if eval_suite == "sprint_multi":
                cad_lo, cad_hi = GAIT_SPRINT_CADENCE_MIN_STEPS_S, GAIT_SPRINT_CADENCE_MAX_STEPS_S
                sep_min, adv_min = GAIT_SPRINT_FOOT_SEP_X_MIN_MM, GAIT_SPRINT_STRIDE_ADV_MIN_MM
            else:
                cad_lo, cad_hi = GAIT_CADENCE_MIN_STEPS_S, GAIT_CADENCE_MAX_STEPS_S
                sep_min, adv_min = GAIT_FOOT_SEP_X_MIN_MM, GAIT_STRIDE_ADV_MIN_MM
        else:
            cad_lo, cad_hi = GAIT_ROUGH_CADENCE_MIN_STEPS_S, GAIT_ROUGH_CADENCE_MAX_STEPS_S
            sep_min, adv_min = GAIT_ROUGH_FOOT_SEP_X_MIN_MM, GAIT_ROUGH_STRIDE_ADV_MIN_MM
        gait_big_stride_ok = bool(
            (cad_lo <= cadence_steps_per_s <= cad_hi)
            and (foot_sep_x_p95_mm >= sep_min)
            and (stride_advance_mm >= adv_min)
        )
    else:
        # Never vacuously pass gait when the trial fell before accumulating moving ticks (e.g. dynamic_perturb stand fall).
        gait_big_stride_ok = bool(survived or course_completed)
    return not_stalled, gait_big_stride_ok

_WORKER_SESSION: ort.InferenceSession | None = None
_WORKER_ONNX_PATH: str | None = None


def _get_ort_session(onnx_path: str) -> ort.InferenceSession:
    global _WORKER_SESSION, _WORKER_ONNX_PATH
    if _WORKER_SESSION is None or _WORKER_ONNX_PATH != onnx_path:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _WORKER_SESSION = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        _WORKER_ONNX_PATH = onnx_path
    return _WORKER_SESSION


def _local_floor_height_cpu(world: V3CPUTerrainWorld, scan: np.ndarray) -> float:
    grid = scan.reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    p3 = grid[3:6, 4:7].reshape(-1)
    v3 = p3 > -0.95
    if np.any(v3):
        rel = float(np.mean(p3[v3]))
    else:
        p5 = grid[2:7, 3:8].reshape(-1)
        v5 = p5 > -0.95
        if np.any(v5):
            rel = float(np.mean(p5[v5]))
        else:
            fz = min(float(world.data.xipos[b, 2]) for b in world.feet_ids)
            rel = fz - 0.020 - float(world.data.qpos[2])
    return float(world.data.qpos[2]) + rel


def _body_xy_vel_cpu(world: V3CPUTerrainWorld, qvel_xy: np.ndarray) -> tuple[float, float]:
    rmat = world.data.xmat[world.torso_id].reshape(3, 3)
    fwd = rmat[:2, 0]
    norm = float(np.linalg.norm(fwd))
    if norm < 1e-6:
        return float(qvel_xy[0]), float(qvel_xy[1])
    fwd = fwd / norm
    vx = float(qvel_xy[0] * fwd[0] + qvel_xy[1] * fwd[1])
    vy = float(-qvel_xy[0] * fwd[1] + qvel_xy[1] * fwd[0])
    return vx, vy


def _scripted_command(
    tile_id: str,
    t_s: float,
    com_xy: np.ndarray,
    torso_yaw: float,
    *,
    eval_suite: str = "standard",
) -> tuple[float, float, float, float, tuple[float, ...], str]:
    """Held-out evaluation command profile per terrain category and evaluation suite."""
    lane_vyaw = 0.0
    if tile_id in ("slopes_multi", "stairs_varied", "stepping_stones_beams", "gaps_trenches", "curbs_dropoffs", "overhangs"):
        desired_yaw = max(-0.35, min(0.35, -1.2 * float(com_xy[1])))
        yaw_diff = math.atan2(math.sin(desired_yaw - torso_yaw), math.cos(desired_yaw - torso_yaw))
        lane_vyaw = max(-0.65, min(0.65, 1.6 * yaw_diff))

    upper = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    cmd_h = LOCO_NOMINAL_COM_H

    if eval_suite == "sprint_multi":
        if tile_id == "open_rough_flat":
            if t_s < 1.5:
                return 0.45, 0.0, 0.0, cmd_h, upper, "locomotion"
            if t_s < 7.5:
                return 0.85, 0.0, 0.0, cmd_h, upper, "locomotion"
            if t_s < 11.0:
                return 0.75, 0.0, 0.35, cmd_h, upper, "locomotion"
            return 0.85, 0.0, 0.0, cmd_h, upper, "locomotion"
        if tile_id == "stairs_varied":
            return 0.70, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
        if tile_id == "curbs_dropoffs":
            return 0.75, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
        if tile_id == "gaps_trenches":
            return 0.80, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
        if tile_id == "stepping_stones_beams":
            return 0.70, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
        if tile_id == "overhangs":
            lx = float(com_xy[0])
            if abs(lx - 1.75) < 0.46:
                return 0.45, 0.0, lane_vyaw, 0.22, (0.0, 0.55, -0.25, -0.35, 0.0, 0.0), "locomotion"
            if abs(lx - 1.15) < 0.42:
                return 0.45, 0.0, lane_vyaw, 0.255, (0.0, 0.55, -0.25, -0.35, 0.0, 0.0), "locomotion"
            if abs(lx - 0.55) < 0.42:
                return 0.70, 0.0, lane_vyaw, 0.30, upper, "locomotion"
            return 0.85, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
        return 0.85, 0.0, lane_vyaw, cmd_h, upper, "locomotion"

    if tile_id == "open_rough_flat":
        if t_s < 3.0:
            return 0.45, 0.0, 0.0, cmd_h, upper, "locomotion"
        if t_s < 6.5:
            return 0.58, 0.0, 0.0, cmd_h, upper, "locomotion"
        if t_s < 9.5:
            return 0.45, 0.0, 0.45, cmd_h, upper, "locomotion"
        if t_s < 12.0:
            return 0.30, 0.22, 0.0, cmd_h, upper, "locomotion"
        return 0.0, 0.0, 0.0, cmd_h, upper, "stand"
    if tile_id == "flat_micro":
        if t_s < 2.5:
            return 0.45, 0.0, 0.0, cmd_h, upper, "locomotion"
        if t_s < 5.0:
            return 0.55, 0.0, 0.0, cmd_h, upper, "locomotion"
        if t_s < 7.2:
            u = (0.14 * math.sin(2.0 * math.pi * 0.4 * t_s), 0.08, 0.0, 0.0, 0.0, 0.0)
            return 0.0, 0.22, 0.45, cmd_h, u, "locomotion"
        return 0.0, 0.0, 0.0, cmd_h, upper, "stand"
    if tile_id == "slopes_multi":
        return 0.45, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
    if tile_id == "stairs_varied":
        return 0.38, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
    if tile_id == "stepping_stones_beams":
        return 0.35, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
    if tile_id == "gaps_trenches":
        return 0.45, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
    if tile_id == "curbs_dropoffs":
        return 0.42, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
    if tile_id == "rough_cobbles":
        return 0.45, 0.0, 0.0, cmd_h, upper, "locomotion"
    if tile_id == "overhangs":
        lx = float(com_xy[0])
        if abs(lx - 1.75) < 0.46:
            cmd_h = 0.22
            upper = (0.0, 0.55, -0.25, -0.35, 0.0, 0.0)
        elif abs(lx - 1.15) < 0.42:
            cmd_h = 0.255
            upper = (0.0, 0.55, -0.25, -0.35, 0.0, 0.0)
        elif abs(lx - 0.55) < 0.42:
            cmd_h = 0.30
        return 0.40, 0.0, lane_vyaw, cmd_h, upper, "locomotion"
    if tile_id == "friction_compliance":
        return 0.45, 0.0, 0.0, cmd_h, upper, "locomotion"
    if tile_id == "dynamic_perturb":
        if t_s < 3.5:
            return 0.0, 0.0, 0.0, cmd_h, upper, "stand"
        return 0.35, 0.0, 0.0, cmd_h, upper, "locomotion"
    if tile_id == "standup_clutter":
        if t_s < 2.5:
            return 0.35, 0.0, 0.0, cmd_h, upper, "locomotion"
        return 0.30, 0.0, 0.45, cmd_h, upper, "locomotion"
    # sensor_actuator_dr
    return 0.42, 0.0, 0.0, cmd_h, upper, "locomotion"


def run_locomotion_trial(
    onnx_path: Path | str,
    tile_id: str,
    mass: str,
    *,
    extero_valid: float = 1.0,
    seed: int = 9001,
    duration_s: float | None = None,
    trace_out: Path | str | None = None,
    eval_suite: str = "standard",
) -> dict[str, Any]:
    """Run one independent 100 Hz CPU held-out locomotion trial across a V3 terrain tile."""
    sensor_mode = "perceptive" if float(extero_valid) > 0.5 else "blind"
    dur_s = float(duration_s) if duration_s is not None else float(EVAL_DURATION_S.get(tile_id, 8.0))
    total_ticks = max(1, round(dur_s / V3_POLICY_DT))

    world = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, hot=False, arena=False, seed=int(seed))
    q_init = preserve_footprint(world.spec, mass, resting_center(world.spec, LOCO_KNEE_BEND))
    lx, ly, top_z, yaw, _, _ = TILE_SPAWN_SPECS.get(tile_id, ((0.0, 0.0, FLOOR_Z_BASE, 0.0, 0.0, 0.0),))[0]
    q_init[0] = lx
    q_init[1] = ly
    q_init[2] = float(q_init[2]) + float(top_z) + 0.002
    q_init[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    world.reset(tile_id=tile_id, qpos=q_init, qvel=np.zeros(world.model.nv, dtype=np.float64))

    umap = V3UnifiedTargets(world.spec, action_gain=1.0, knee_bend=LOCO_KNEE_BEND)
    session = _get_ort_session(str(Path(onnx_path).resolve()))
    qadr_t = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr_t = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    neut_t = torch.as_tensor(world.spec.neutral, dtype=torch.float32)

    center_np = resting_center(world.spec, LOCO_KNEE_BEND).astype(np.float32)
    prev_encoded = umap.encode(torch.from_numpy(center_np)).numpy()
    last_target = center_np.copy()

    history: np.ndarray | None = None
    phase = 0.0
    fc = np.ones(2, dtype=np.float32)
    trial_tag = zlib.crc32(f"{tile_id}|{mass}|{sensor_mode}".encode("utf-8")) % 100000
    rng = np.random.default_rng(int(seed) + trial_tag)
    prev_scan = world.query_height_scan(extero_valid=1.0)
    total_mass = float(world.model.body_mass.sum())

    min_x, max_x, min_y, max_y = TILE_SAFE_BOUNDS.get(tile_id, (-1.5, 1.5, -1.5, 1.5))
    start_xy = world.data.subtree_com[world.torso_id, :2].copy()
    course_completed = False
    fell = False
    nonfinite = False
    fall_reason = "none"
    ticks_completed = 0
    hb_streak = 0
    max_hb_streak = 0
    max_hb_n = 0.0
    min_sp = 0.0
    max_rom_all18 = 0.0
    max_delta = 0.0
    max_beak_abs = 0.0
    max_power_w = 0.0
    max_thermal = 0.0

    vel_errs: list[float] = []
    yaw_errs: list[float] = []
    h_errs: list[float] = []
    upper_errs: list[float] = []
    rec_qpos, rec_t, rec_up, rec_h, rec_hb, rec_rom, rec_mode = [], [], [], [], [], [], []
    prev_fc = fc.copy()
    prev_com_xy = start_xy.copy()
    moving_ticks = 0
    moving_touchdowns = 0
    moving_cmd_progress_m = 0.0
    foot_sep_x_samples: list[float] = []
    foot_clear_z_samples: list[float] = []

    for tick in range(total_ticks):
        t_s = tick * V3_POLICY_DT
        if tile_id == "dynamic_perturb" and world.model.nmocap > 0:
            tilt = math.radians(10.0) * math.sin(2.0 * math.pi * 0.5 * t_s)
            world.data.mocap_quat[0] = [math.cos(0.5 * tilt), 0.0, math.sin(0.5 * tilt), 0.0]
            # Refresh geom_xpos/xmat before height-scan so perceptive scan sees the live platform tilt.
            mujoco.mj_kinematics(world.model, world.data)

        clean_scan = world.query_height_scan(extero_valid=1.0)
        floor_z = _local_floor_height_cpu(world, clean_scan)
        if float(extero_valid) > 0.5:
            if tile_id == "sensor_actuator_dr":
                actor_scan = np.clip(prev_scan + rng.normal(0.0, 0.015, size=clean_scan.shape).astype(np.float32), -1.0, 0.6)
            else:
                actor_scan = clean_scan
        else:
            actor_scan = np.zeros_like(clean_scan)
        prev_scan = clean_scan

        rmat = world.data.xmat[world.torso_id].reshape(3, 3)
        torso_yaw = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
        com_xy = world.data.subtree_com[world.torso_id, :2]
        vx_c, vy_c, vyaw_c, h_c, upper_c, mode_str = _scripted_command(
            tile_id, t_s, com_xy, torso_yaw, eval_suite=eval_suite
        )

        if mode_str == "locomotion":
            clk = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            phase = (phase + math.tau * LOCO_PHASE_HZ * V3_POLICY_DT) % math.tau
        else:
            clk = np.asarray(V3_NON_CYCLIC_CLOCK, dtype=np.float32)

        qpos_t = torch.from_numpy(world.data.qpos.astype(np.float32))
        qvel_t = torch.from_numpy(world.data.qvel.astype(np.float32))
        frame = v3_proprio_frame(
            qpos_t,
            qvel_t,
            torch.from_numpy(prev_encoded.astype(np.float32)),
            qadr_t,
            vadr_t,
            neut_t,
            gait_clock=torch.from_numpy(clk),
            foot_contact=torch.from_numpy(fc),
        ).numpy()
        if history is None:
            history = np.tile(frame, (V3_HISTORY, 1))
        else:
            history[:-1] = history[1:].copy()
            history[-1] = frame

        cmd = make_v3_command(
            vx=vx_c,
            vy=vy_c,
            vyaw=vyaw_c,
            target_com_height=h_c,
            upper_6dof=upper_c,
            mode=mode_str,
        )
        obs = make_v3_observation(
            torch.from_numpy(history).unsqueeze(0),
            torch.from_numpy(cmd).unsqueeze(0),
            extero_valid=extero_valid,
            height_scan=torch.from_numpy(actor_scan).unsqueeze(0),
        ).numpy()
        targets = session.run(["targets"], {"obs": obs})[0][0].astype(np.float32)

        delta = targets - last_target
        max_delta = max(max_delta, float(np.max(np.abs(delta))))
        last_target = targets.copy()
        prev_encoded = umap.encode(torch.from_numpy(targets)).numpy()
        if cmd[9] == 0.0:
            max_beak_abs = max(max_beak_abs, abs(float(targets[V3_BEAK_AXIS])))

        wrench = None
        if tile_id == "dynamic_perturb" and (abs(t_s - 2.0) < 0.04 or abs(t_s - 5.5) < 0.04):
            wrench = np.zeros((world.model.nbody, 6), dtype=np.float64)
            wrench[world.torso_id, 1 if t_s < 4.0 else 0] = 0.08 * total_mass * 9.81

        out = world.step(targets, wrench=wrench)
        ticks_completed = tick + 1
        if not np.isfinite(out["qpos"]).all() or not np.isfinite(out["qvel"]).all():
            nonfinite = True
            fall_reason = "nonfinite"
            break

        fc = out["foot_contact"]
        cur_com_xy = out["torso_com"][:2].copy()
        d_com_xy = cur_com_xy - prev_com_xy
        cmd_speed = math.hypot(vx_c, vy_c)
        is_moving_cmd = (mode_str == "locomotion") and (cmd_speed >= 0.20)
        if is_moving_cmd:
            moving_ticks += 1
            moving_touchdowns += int(np.sum((fc > 0.5) & (prev_fc <= 0.5)))
            fwd_raw = out["torso_rot"][:2, 0]
            fwd_norm = float(np.linalg.norm(fwd_raw))
            fwd_xy = (
                np.array([1.0, 0.0], dtype=np.float64)
                if fwd_norm < 1e-6
                else np.asarray(fwd_raw / fwd_norm, dtype=np.float64)
            )
            left_xy = np.array([-fwd_xy[1], fwd_xy[0]], dtype=np.float64)
            cmd_world_dir = (vx_c * fwd_xy + vy_c * left_xy) / max(cmd_speed, 1e-6)
            moving_cmd_progress_m += float(np.dot(d_com_xy, cmd_world_dir))
            f0 = world.data.xipos[world.feet_ids[0]]
            f1 = world.data.xipos[world.feet_ids[1]]
            foot_sep_x_samples.append(abs(float(np.dot(f0[:2] - f1[:2], fwd_xy))))
            foot_clear_z_samples.append(abs(float(f0[2] - f1[2])))
        prev_fc = fc.copy()
        prev_com_xy = cur_com_xy
        up_z = float(out["torso_rot"][2, 2])
        com_h = float(out["torso_com"][2]) - floor_z
        max_rom_all18 = max(max_rom_all18, float(out["rom_excess_all18"]))
        min_sp = min(min_sp, float(out["self_penetration_min_m"]))
        max_power_w = max(max_power_w, float(out["positive_power_w"]))
        max_thermal = max(max_thermal, float(out["max_thermal"]))
        for hb_v in out["head_beak_substeps_n"]:
            max_hb_n = max(max_hb_n, float(hb_v))
            if hb_v >= 5.0:
                hb_streak += 1
                max_hb_streak = max(max_hb_streak, hb_streak)
            else:
                hb_streak = 0

        vx_b, vy_b = _body_xy_vel_cpu(world, out["qvel"][:2])
        wz_b = float(out["qvel"][5])
        vel_errs.append(math.hypot(vx_b - vx_c, vy_b - vy_c))
        yaw_errs.append(abs(wz_b - vyaw_c))
        h_errs.append(abs(com_h - h_c))
        q_j = out["qpos"][world.spec.qpos_adr]
        upper_errs.append(float(np.sqrt(np.mean((q_j[:5] - np.asarray(upper_c[:5])) ** 2))))

        if trace_out is not None:
            rec_qpos.append(out["qpos"].astype(np.float32))
            rec_t.append(float((tick + 1) * V3_POLICY_DT))
            rec_up.append(up_z)
            rec_h.append(com_h)
            rec_hb.append(float(out["head_beak_force_n"]))
            rec_rom.append(float(out["rom_excess_all18"]))
            rec_mode.append(0 if mode_str == "stand" else 1)

        cxy = out["torso_com"][:2]
        low_z = float(out["qpos"][2]) < -0.45
        low_com = com_h < 0.13
        low_up = up_z < 0.68
        void_or_low = low_z or low_com or low_up
        if void_or_low:
            fell = True
            fall_reason = "void_z" if low_z else ("low_com" if low_com else "low_up")
            break
        if cxy[0] < min_x or cxy[0] > max_x or cxy[1] < min_y or cxy[1] > max_y:
            course_completed = True
            break

    if trace_out is not None and rec_t:
        write_npz(
            Path(trace_out),
            time=np.asarray(rec_t, dtype=np.float32),
            qpos=np.stack(rec_qpos, axis=0),
            up_z=np.asarray(rec_up, dtype=np.float32),
            com_above_floor=np.asarray(rec_h, dtype=np.float32),
            head_beak_force_n=np.asarray(rec_hb, dtype=np.float32),
            rom_excess_all18=np.asarray(rec_rom, dtype=np.float32),
            mode_id=np.asarray(rec_mode, dtype=np.int32),
        )

    traversal_m = float(np.linalg.norm(world.data.subtree_com[world.torso_id, :2] - start_xy))
    survived = (not fell) and (not nonfinite)
    hb_ok = max_hb_streak < 5
    beak_ok = max_beak_abs == 0.0
    sp_ok = min_sp >= -1e-6
    rom_ok = max_rom_all18 <= 0.001
    smooth_ok = max_delta <= 0.15 + 1e-5
    power_ok = max_power_w <= 750.0 + 1e-3
    thermal_ok = max_thermal < 0.85

    vel_rmse = float(np.sqrt(np.mean(np.square(vel_errs)))) if vel_errs else 9.99
    yaw_rmse = float(np.sqrt(np.mean(np.square(yaw_errs)))) if yaw_errs else 9.99
    h_rmse = float(np.sqrt(np.mean(np.square(h_errs)))) if h_errs else 9.99
    upper_rmse = float(np.sqrt(np.mean(np.square(upper_errs)))) if upper_errs else 9.99

    moving_s = moving_ticks * V3_POLICY_DT
    cadence_steps_per_s = (moving_touchdowns / moving_s) if moving_s >= 0.5 else 0.0
    stride_advance_mm = (max(0.0, moving_cmd_progress_m) / moving_touchdowns * 1000.0) if moving_touchdowns > 0 else 0.0
    foot_sep_x_p95_mm = float(np.percentile(foot_sep_x_samples, 95) * 1000.0) if foot_sep_x_samples else 0.0
    foot_clear_z_p95_mm = float(np.percentile(foot_clear_z_samples, 95) * 1000.0) if foot_clear_z_samples else 0.0
    gait_tier = gait_tier_for_tile(tile_id)
    not_stalled, gait_big_stride_ok = _eval_gait_and_stall_gates(
        tile_id,
        dur_s=dur_s,
        moving_s=moving_s,
        course_completed=course_completed,
        traversal_m=traversal_m,
        moving_cmd_progress_m=moving_cmd_progress_m,
        cadence_steps_per_s=cadence_steps_per_s,
        stride_advance_mm=stride_advance_mm,
        foot_sep_x_p95_mm=foot_sep_x_p95_mm,
        eval_suite=eval_suite,
        survived=survived,
    )

    functional_pass = bool(
        survived and hb_ok and beak_ok and not_stalled and gait_big_stride_ok and (vel_rmse < 0.30 or course_completed)
    )
    strict_pass = bool(functional_pass and rom_ok and sp_ok and smooth_ok and power_ok and thermal_ok)
    group_name = (
        "playground"
        if tile_id == "open_rough_flat"
        else ("standard_4" if tile_id in STANDARD_4_TILES else "complex_8")
    )
    return {
        "mass": mass,
        "tile_id": tile_id,
        "group": group_name,
        "gait_tier": gait_tier,
        "eval_suite": str(eval_suite),
        "sensor_mode": sensor_mode,
        "survived": survived,
        "survived_s": float(ticks_completed * V3_POLICY_DT),
        "moving_s": float(moving_s),
        "fall_reason": fall_reason,
        "course_completed": course_completed,
        "traversal_m": traversal_m,
        "moving_cmd_progress_m": moving_cmd_progress_m,
        "cadence_steps_per_s": cadence_steps_per_s,
        "stride_advance_mm": stride_advance_mm,
        "foot_sep_x_p95_mm": foot_sep_x_p95_mm,
        "foot_clear_z_p95_mm": foot_clear_z_p95_mm,
        "not_stalled": not_stalled,
        "gait_big_stride_ok": gait_big_stride_ok,
        "vel_rmse_mps": vel_rmse,
        "yaw_rmse_rps": yaw_rmse,
        "height_rmse_m": h_rmse,
        "upper_rmse_rad": upper_rmse,
        "hb_sustained_50ms_ok": hb_ok,
        "max_hb_force_n": max_hb_n,
        "beak_quiet_ok": beak_ok,
        "max_beak_abs_rad": max_beak_abs,
        "self_pen_ok": sp_ok,
        "min_self_pen_m": min_sp,
        "all18_rom_ok": rom_ok,
        "max_rom_all18": max_rom_all18,
        "smooth_ok": smooth_ok,
        "max_target_delta": max_delta,
        "power_ok": power_ok,
        "max_pos_power_w": max_power_w,
        "thermal_ok": thermal_ok,
        "max_thermal": max_thermal,
        "nonfinite": nonfinite,
        "functional_pass": functional_pass,
        "strict_pass": strict_pass,
    }


def _eval_worker_job(job: tuple[str, str, str, float, int, str]) -> dict[str, Any]:
    onnx_path, tile_id, mass, extero_valid, seed, eval_suite = job
    return run_locomotion_trial(onnx_path, tile_id, mass, extero_valid=extero_valid, seed=seed, eval_suite=eval_suite)


def _summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "survived_rate": sum(1 for r in rows if r["survived"]) / n,
        "course_completed_rate": sum(1 for r in rows if r["course_completed"]) / n,
        "not_stalled_rate": sum(1 for r in rows if r["not_stalled"]) / n,
        "gait_big_stride_ok_rate": sum(1 for r in rows if r["gait_big_stride_ok"]) / n,
        "functional_pass_rate": sum(1 for r in rows if r["functional_pass"]) / n,
        "strict_pass_rate": sum(1 for r in rows if r["strict_pass"]) / n,
        "hb_ok_rate": sum(1 for r in rows if r["hb_sustained_50ms_ok"]) / n,
        "beak_quiet_rate": sum(1 for r in rows if r["beak_quiet_ok"]) / n,
        "self_pen_ok_rate": sum(1 for r in rows if r["self_pen_ok"]) / n,
        "rom_ok_rate": sum(1 for r in rows if r["all18_rom_ok"]) / n,
        "smooth_ok_rate": sum(1 for r in rows if r["smooth_ok"]) / n,
        "power_ok_rate": sum(1 for r in rows if r["power_ok"]) / n,
        "thermal_ok_rate": sum(1 for r in rows if r["thermal_ok"]) / n,
        "mean_vel_rmse_mps": float(np.mean([r["vel_rmse_mps"] for r in rows])),
        "mean_yaw_rmse_rps": float(np.mean([r["yaw_rmse_rps"] for r in rows])),
        "mean_height_rmse_m": float(np.mean([r["height_rmse_m"] for r in rows])),
        "mean_traversal_m": float(np.mean([r["traversal_m"] for r in rows])),
        "mean_cadence_steps_per_s": float(np.mean([r["cadence_steps_per_s"] for r in rows])),
        "mean_stride_advance_mm": float(np.mean([r["stride_advance_mm"] for r in rows])),
        "mean_foot_sep_x_p95_mm": float(np.mean([r["foot_sep_x_p95_mm"] for r in rows])),
        "mean_foot_clear_z_p95_mm": float(np.mean([r["foot_clear_z_p95_mm"] for r in rows])),
        "max_rom_all18": max(float(r["max_rom_all18"]) for r in rows),
    }


def evaluate_locomotion_onnx(
    onnx_path: Path | str,
    *,
    out_json: Path | str | None = None,
    categories: Sequence[str] | None = None,
    masses: Sequence[str] = ("light", "heavy"),
    sensor_modes: Sequence[str] = ("perceptive", "blind"),
    seed: int = 9001,
    workers: int = 6,
    render_videos: bool = False,
    videos_only: bool = False,
    media_dir: Path | str | None = None,
    eval_suite: str = "standard",
) -> dict[str, Any]:
    """Run independent CPU 100 Hz held-out evaluation and optional dual-view showcase MP4s."""
    onnx_p = Path(onnx_path).resolve()
    resolved_categories: Sequence[str] = (
        tuple(categories)
        if categories is not None
        else (SPRINT_MULTI_TILES if eval_suite == "sprint_multi" else V3_TERRAIN_CATEGORIES)
    )
    if videos_only:
        results: list[dict[str, Any]] = []
        render_videos = True
    else:
        jobs = [
            (str(onnx_p), str(cat), str(mass), 1.0 if sm == "perceptive" else 0.0, int(seed) + i, str(eval_suite))
            for i, (cat, mass, sm) in enumerate(
                (c, m, s) for s in sensor_modes for m in masses for c in resolved_categories
            )
        ]
        if int(workers) > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs))) as ex:
                results = list(ex.map(_eval_worker_job, jobs))
        else:
            results = [_eval_worker_job(j) for j in jobs]

    perc_s = _summarize_group([r for r in results if r["sensor_mode"] == "perceptive"])
    blind_s = _summarize_group([r for r in results if r["sensor_mode"] == "blind"])
    by_group: dict[str, dict[str, Any]] = {
        g: _summarize_group([r for r in results if r["group"] == g]) for g in ("standard_4", "complex_8")
    }
    if any(r["group"] == "playground" for r in results):
        by_group["playground"] = _summarize_group([r for r in results if r["group"] == "playground"])
    summary: dict[str, Any] = {
        "schema": "goose-v3-locomotion-eval-v1",
        "eval_suite": str(eval_suite),
        "onnx": str(onnx_p),
        "seed": int(seed),
        "total_trials": len(results),
        "overall": _summarize_group(results),
        "by_group": by_group,
        "by_gait_tier": {
            gt: _summarize_group([r for r in results if r["gait_tier"] == gt])
            for gt in ("normal_strict", "rough_balance")
        },
        "by_sensor_mode": {"perceptive": perc_s, "blind": blind_s},
        "perceptive_vs_blind_delta": {
            "functional_pp": (
                (perc_s.get("functional_pass_rate", 0.0) - blind_s.get("functional_pass_rate", 0.0)) * 100.0
                if perc_s.get("count", 0) and blind_s.get("count", 0)
                else None
            ),
            "survived_pp": (
                (perc_s.get("survived_rate", 0.0) - blind_s.get("survived_rate", 0.0)) * 100.0
                if perc_s.get("count", 0) and blind_s.get("count", 0)
                else None
            ),
        },
        "by_mass": {m: _summarize_group([r for r in results if r["mass"] == m]) for m in masses},
        "by_category": {cat: _summarize_group([r for r in results if r["tile_id"] == cat]) for cat in resolved_categories},
        "videos": [],
    }

    if render_videos:
        vdir = Path(media_dir) if media_dir is not None else onnx_p.parent / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        for cat, mass, sm in SHOWCASE_SPECS:
            ev = 1.0 if sm == "perceptive" else 0.0
            stem = f"loco_{cat}_{mass}_{sm}"
            trace_p = vdir / f"{stem}.npz"
            mp4_p = vdir / f"{stem}.mp4"
            trial_res = run_locomotion_trial(
                onnx_p, cat, mass, extero_valid=ev, seed=seed, trace_out=trace_p, eval_suite=eval_suite
            )
            if trace_p.is_file():
                if trial_res["strict_pass"]:
                    status_tag = "STRICT PASS"
                elif trial_res["functional_pass"]:
                    status_tag = "FUNC PASS"
                elif not trial_res["survived"]:
                    status_tag = "FAIL (FELL)"
                elif not trial_res["not_stalled"]:
                    status_tag = "FAIL (STALL)"
                elif not trial_res["gait_big_stride_ok"]:
                    status_tag = "FAIL (SHUFFLE)"
                else:
                    status_tag = "FAIL (VEL)"
                render_v3_dual_view(
                    trace_p,
                    mp4_p,
                    mass=mass,
                    tile_id=cat,
                    sensor_mode=sm,
                    label=f"Loco ({cat})",
                    status_tag=status_tag,
                    seed=int(seed),
                )
                summary["videos"].append({"mp4": str(mp4_p), "trial": trial_res})

    summary["trials"] = results
    if out_json is not None:
        write_json(Path(out_json), summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--suite", choices=("standard", "sprint_multi"), default="standard")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--masses", nargs="+", default=["light", "heavy"])
    ap.add_argument("--sensor-modes", nargs="+", default=["perceptive", "blind"])
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--videos-only", action="store_true")
    ap.add_argument("--media-dir", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    out_p = args.out or (args.onnx.parent / ("videos_summary.json" if args.videos_only else "eval_locomotion_v3.json"))
    res = evaluate_locomotion_onnx(
        args.onnx,
        out_json=out_p,
        categories=args.categories,
        masses=args.masses,
        sensor_modes=args.sensor_modes,
        seed=args.seed,
        workers=args.workers,
        render_videos=args.render_videos,
        videos_only=args.videos_only,
        media_dir=args.media_dir,
        eval_suite=args.suite,
    )
    compact = {
        "eval_suite": res["eval_suite"],
        "onnx": res["onnx"],
        "total_trials": res["total_trials"],
        "overall": res["overall"],
        "by_group": res["by_group"],
        "by_gait_tier": res["by_gait_tier"],
        "by_sensor_mode": res["by_sensor_mode"],
        "perceptive_vs_blind_delta": res["perceptive_vs_blind_delta"],
        "by_mass": res["by_mass"],
        "by_category": {
            k: {
                m: v[m]
                for m in (
                    "survived_rate",
                    "not_stalled_rate",
                    "gait_big_stride_ok_rate",
                    "functional_pass_rate",
                    "strict_pass_rate",
                    "mean_cadence_steps_per_s",
                    "mean_stride_advance_mm",
                    "mean_vel_rmse_mps",
                    "mean_traversal_m",
                )
                if m in v
            }
            for k, v in res["by_category"].items()
        },
        "videos": [v["mp4"] for v in res["videos"]],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
