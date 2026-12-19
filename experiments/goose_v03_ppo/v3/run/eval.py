"""Honest 100 Hz CPU evaluator & dual-view 1x MP4 renderer for Goose V3 Multi-Terrain Running ONNX."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from typing import Any, Sequence
import zlib

import numpy as np
import onnxruntime as ort
import torch

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import write_json, write_npz
from ..abi import (
    V3_BEAK_AXIS,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_STEP_M,
    V3_HEIGHT_SCAN_X_MIN,
    V3_HEIGHT_SCAN_Y_MIN,
    V3_HISTORY,
    V3_NON_CYCLIC_CLOCK,
    V3_PHYSICS_DT,
    V3_POLICY_DT,
    V3_SUBSTEPS,
    V3UnifiedTargets,
    make_v3_command,
    make_v3_observation,
    v3_proprio_frame,
)
from ..common.media_v3 import render_v3_dual_view
from ..runtime.dual_runner import local_floor_height_cpu
from ..terrain_arena import FLOOR_Z_BASE, V3CPUTerrainWorld
from .task import (
    RUN_FLIGHT_FORCE_THRESHOLD_N,
    RUN_KNEE_BEND,
    RUN_MIN_FLIGHT_CLEARANCE_M,
    RUN_MIN_FLIGHT_SUBSTEPS,
    RUN_NOMINAL_COM_H,
    RUN_PHASE_HZ,
    RUN_STANCE_FORCE_THRESHOLD_N,
    RUN_TILE_SAFE_BOUNDS,
    RUN_TILE_SPAWN_SPECS,
)

RUN_EVAL_CATEGORIES: tuple[str, ...] = (
    "open_rough_flat",
    "flat_micro",
    "slopes_multi",
    "rough_cobbles",
    "friction_compliance",
    "curbs_dropoffs",
    "gaps_trenches",
    "dynamic_perturb",
)
RUN_EVAL_SPEEDS: tuple[float, ...] = (0.70, 0.80, 0.85, 0.95)
SMOOTH_AERIAL_TILES: frozenset[str] = frozenset({"flat", "open_rough_flat", "flat_micro", "friction_compliance"})
RUN_SHOWCASE_SPECS: tuple[tuple[str, str, str, float], ...] = (
    ("open_rough_flat", "light", "perceptive", 0.85),
    ("open_rough_flat", "heavy", "perceptive", 0.85),
    ("flat", "light", "perceptive", 0.80),
    ("slopes_multi", "light", "perceptive", 0.75),
    ("rough_cobbles", "heavy", "perceptive", 0.75),
    ("gaps_trenches", "light", "perceptive", 0.75),
)

RUN_DURATION_S: dict[str, float] = {
    "open_rough_flat": 6.0,
    "flat": 4.0,
    "flat_micro": 4.5,
    "slopes_multi": 5.5,
    "rough_cobbles": 5.5,
    "friction_compliance": 5.0,
    "curbs_dropoffs": 5.5,
    "gaps_trenches": 5.5,
    "dynamic_perturb": 5.5,
}
RUN_STOP_DURATION_S: dict[str, float] = {
    "open_rough_flat": 2.5,
    "flat": 2.5,
}
RUN_MIN_TRAVERSAL_M: dict[str, float] = {
    "open_rough_flat": 3.5,
    "flat": 2.2,
    "flat_micro": 1.6,
    "slopes_multi": 1.5,
    "rough_cobbles": 1.5,
    "friction_compliance": 1.8,
    "curbs_dropoffs": 1.5,
    "gaps_trenches": 1.5,
    "dynamic_perturb": 1.2,
}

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


def _spans(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _foot_clearances_cpu(world: V3CPUTerrainWorld, clean_scan: np.ndarray, floor_z: float) -> np.ndarray:
    grid = clean_scan.reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    rmat = world.data.xmat[world.torso_id].reshape(3, 3)
    fwd = rmat[:2, 0]
    fn = float(np.linalg.norm(fwd))
    fwd = np.array([1.0, 0.0], dtype=np.float64) if fn < 1e-6 else fwd / fn
    rp = world.data.qpos[:3]
    out = np.zeros(2, dtype=np.float64)
    for side, bid in enumerate(world.feet_ids):
        fpos = world.data.xipos[bid]
        dx = float(fpos[0] - rp[0])
        dy = float(fpos[1] - rp[1])
        fx = dx * fwd[0] + dy * fwd[1]
        fy = -dx * fwd[1] + dy * fwd[0]
        ix = int(np.clip(round((fx - V3_HEIGHT_SCAN_X_MIN) / V3_HEIGHT_SCAN_STEP_M), 0, V3_HEIGHT_SCAN_NX - 1))
        iy = int(np.clip(round((fy - V3_HEIGHT_SCAN_Y_MIN) / V3_HEIGHT_SCAN_STEP_M), 0, V3_HEIGHT_SCAN_NY - 1))
        rel = float(grid[ix, iy])
        gz = float(rp[2]) + rel if rel > -0.95 else float(floor_z)
        out[side] = float(fpos[2]) - 0.020 - gz
    return out


def score_v3_run_gait(
    *,
    tile_id: str,
    target_speed_mps: float,
    actual_speed_mps: float,
    traversal_m: float,
    course_completed: bool,
    survived: bool,
    substep_fz: np.ndarray,
    substep_clr: np.ndarray,
    substep_com: np.ndarray,
    substep_foot_z: np.ndarray,
    mass_kg: float,
    stop_tested: bool,
    stop_end_speed_mps: float,
    stop_end_up_z: float,
    stop_bilateral: bool,
    run_duration_s: float,
    settle_s: float = 1.0,
) -> dict[str, Any]:
    """Score true 100 Hz aerial flight, SLIP compression-extension anti-vaulting, speed, stall & stop-brake."""
    n_sub = int(substep_fz.shape[0])
    start_idx = min(n_sub, max(0, round(settle_s / V3_PHYSICS_DT)))
    fz = substep_fz[start_idx:]
    clr = substep_clr[start_idx:]
    com = substep_com[start_idx:]
    foot_z = substep_foot_z[start_idx:]
    m = int(fz.shape[0])

    # 1) Bilateral aerial flight (fz <= 0.5 N AND clearance > 5 mm on BOTH feet)
    if m > 0:
        bilat_air = (fz.max(axis=1) <= RUN_FLIGHT_FORCE_THRESHOLD_N) & (clr.min(axis=1) > RUN_MIN_FLIGHT_CLEARANCE_M)
        flight_fraction = float(np.mean(bilat_air))
        air_spans = _spans(bilat_air)
        flights_ge_20ms = [
            (hi - lo) * V3_PHYSICS_DT * 1000.0
            for lo, hi in air_spans
            if (hi - lo) >= RUN_MIN_FLIGHT_SUBSTEPS
        ]
        all_flight_ms = [(hi - lo) * V3_PHYSICS_DT * 1000.0 for lo, hi in air_spans]
    else:
        bilat_air = np.zeros(0, dtype=bool)
        flight_fraction = 0.0
        flights_ge_20ms = []
        all_flight_ms = []

    # 2) Single-support stance bouts -> alternating transfers & SLIP mid-stance compression-then-extension
    weight_n = float(mass_kg) * 9.81
    bouts: list[tuple[int, int, int]] = []
    if m > 0:
        for side in (0, 1):
            single = (fz[:, side] > RUN_FLIGHT_FORCE_THRESHOLD_N) & (fz[:, 1 - side] <= RUN_FLIGHT_FORCE_THRESHOLD_N)
            for lo, hi in _spans(single):
                if (hi - lo) >= 2 and float(np.max(fz[lo:hi, side])) > 0.35 * weight_n:
                    bouts.append((lo, hi, side))
    cores: list[dict[str, int]] = []
    for lo, hi, side in sorted(bouts):
        if cores and side == cores[-1]["side"]:
            gap_lo, gap_hi = cores[-1]["end"], lo
            had_air = bool(np.any(bilat_air[gap_lo:gap_hi])) if gap_hi > gap_lo else False
            if not had_air:
                cores[-1]["end"] = hi
                continue
        cores.append({"start": lo, "end": hi, "side": side})

    n_trans = 0
    alt_trans = 0
    clean_20ms_transfers = 0
    clean_flight_ms_list: list[float] = []
    stance_ok = 0
    stance_total = 0
    vaulting_count = 0
    comp_mm_list: list[float] = []
    ext_mm_list: list[float] = []

    for ci, core in enumerate(cores):
        lo, hi, side = core["start"], core["end"], core["side"]
        if (hi - lo) >= 3:
            z_rel = com[lo:hi, 2] - foot_z[lo:hi, side]
            k = int(np.argmin(z_rel))
            comp_m = float(z_rel[0] - z_rel[k])
            ext_m = float(z_rel[-1] - z_rel[k])
            frac = float(k / max(1, len(z_rel) - 1))
            interior = (1 <= k <= len(z_rel) - 2) and (0.10 <= frac <= 0.90)
            spring_ok = bool(interior and comp_m >= 0.0020 and ext_m >= 0.0020)
            # Strict stiff-legged vaulting: CoM rises at mid-stance (peaks above BOTH endpoints with < 0.5mm compression)
            k_max = int(np.argmax(z_rel))
            is_vault = bool(
                (1 <= k_max <= len(z_rel) - 2)
                and (float(z_rel[k_max] - z_rel[0]) >= 0.0040)
                and (float(z_rel[k_max] - z_rel[-1]) >= 0.0040)
                and (comp_m < 0.0010)
            )
            stance_total += 1
            if spring_ok:
                stance_ok += 1
            if is_vault:
                vaulting_count += 1
            comp_mm_list.append(comp_m * 1000.0)
            ext_mm_list.append(ext_m * 1000.0)

        if ci + 1 >= len(cores):
            continue
        nxt = cores[ci + 1]
        x = core["end"] - 1
        y = nxt["start"]
        if y <= x:
            continue
        n_trans += 1
        contacts = np.flatnonzero(fz[x + 1 : y + 1].max(axis=1) > RUN_FLIGHT_FORCE_THRESHOLD_N)
        opp_first = False
        if len(contacts):
            td = x + 1 + int(contacts[0])
            landed = fz[td] > RUN_FLIGHT_FORCE_THRESHOLD_N
            opp_first = bool(landed[1 - side] and not landed[side])
        if opp_first:
            alt_trans += 1
        seg_air = (fz[x : y + 1].max(axis=1) <= RUN_FLIGHT_FORCE_THRESHOLD_N) & (
            clr[x : y + 1].min(axis=1) > RUN_MIN_FLIGHT_CLEARANCE_M
        )
        frags = _spans(seg_air)
        if len(frags) == 1:
            flo, fhi = frags[0]
            dur_s = fhi - flo
            if dur_s >= RUN_MIN_FLIGHT_SUBSTEPS and opp_first:
                clean_20ms_transfers += 1
                clean_flight_ms_list.append(float(dur_s * V3_PHYSICS_DT * 1000.0))

    spring_mass_pct = (100.0 * stance_ok / stance_total) if stance_total > 0 else 0.0
    alt_pct = (100.0 * alt_trans / n_trans) if n_trans > 0 else 0.0
    median_flight_ms = (
        float(np.median(clean_flight_ms_list))
        if clean_flight_ms_list
        else (float(np.median(flights_ge_20ms)) if flights_ge_20ms else (float(np.median(all_flight_ms)) if all_flight_ms else 0.0))
    )
    med_comp_mm = float(np.median(comp_mm_list)) if comp_mm_list else 0.0
    med_ext_mm = float(np.median(ext_mm_list)) if ext_mm_list else 0.0

    # Stall & speed gates
    base_dur = float(RUN_DURATION_S.get(tile_id, 5.0))
    dur_scale = min(1.0, max(0.0, float(run_duration_s)) / max(1e-6, base_dur))
    min_trav = float(RUN_MIN_TRAVERSAL_M.get(tile_id, 1.5)) * dur_scale
    not_stalled = bool(course_completed or traversal_m >= min_trav)

    is_smooth = tile_id in SMOOTH_AERIAL_TILES
    gait_tier = "smooth_aerial" if is_smooth else "rough_balance"
    if target_speed_mps >= 0.79:
        min_req_speed = 0.72
    else:
        min_req_speed = max(0.45, 0.85 * float(target_speed_mps))

    speed_ok = bool(actual_speed_mps >= min_req_speed) if is_smooth else bool(actual_speed_mps >= 0.40 or course_completed)
    aerial_ok = bool(
        (flight_fraction > 0.0)
        and (len(flights_ge_20ms) >= 1)
        and (vaulting_count == 0)
        and (alt_pct >= 70.0 if n_trans >= 2 else True)
    )
    stop_brake_ok = (
        bool(survived and (stop_end_speed_mps <= 0.08) and (stop_end_up_z >= 0.92) and stop_bilateral)
        if stop_tested
        else True
    )
    gait_pass = bool(not_stalled and speed_ok and stop_brake_ok and (aerial_ok if is_smooth else True))

    return {
        "gait_tier": gait_tier,
        "flight_fraction": flight_fraction,
        "flights_ge_20ms_count": len(flights_ge_20ms),
        "clean_20ms_transfers": clean_20ms_transfers,
        "transfer_count": n_trans,
        "alternating_landing_pct": alt_pct,
        "median_flight_ms": median_flight_ms,
        "stance_count": stance_total,
        "spring_mass_stance_pct": spring_mass_pct,
        "median_compression_mm": med_comp_mm,
        "median_extension_mm": med_ext_mm,
        "vaulting_count": vaulting_count,
        "not_stalled": not_stalled,
        "speed_ok": speed_ok,
        "aerial_ok": aerial_ok,
        "stop_brake_ok": stop_brake_ok,
        "gait_pass": gait_pass,
    }


def run_v3_run_trial(
    onnx_path: Path | str,
    tile_id: str,
    mass: str,
    *,
    extero_valid: float = 1.0,
    target_speed_mps: float = 0.85,
    seed: int = 9001,
    run_duration_s: float | None = None,
    stop_duration_s: float | None = None,
    phase_hz: float = RUN_PHASE_HZ,
    knee_bend: float = RUN_KNEE_BEND,
    trace_out: Path | str | None = None,
) -> dict[str, Any]:
    """Run one honest 100 Hz CPU held-out trial for Goose V3 dynamic running + optional STOP_BRAKE."""
    sensor_mode = "perceptive" if float(extero_valid) > 0.5 else "blind"
    run_s = float(run_duration_s) if run_duration_s is not None else float(RUN_DURATION_S.get(tile_id, 5.0))
    stop_s = float(stop_duration_s) if stop_duration_s is not None else float(RUN_STOP_DURATION_S.get(tile_id, 0.0))
    run_ticks = max(1, round(run_s / V3_POLICY_DT))
    stop_ticks = max(0, round(stop_s / V3_POLICY_DT))
    total_ticks = run_ticks + stop_ticks

    world = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, hot=False, arena=False, seed=int(seed))
    q_init = preserve_footprint(world.spec, mass, resting_center(world.spec, float(knee_bend)))
    sp_rows = RUN_TILE_SPAWN_SPECS.get(tile_id, ((0.0, 0.0, FLOOR_Z_BASE, 0.0, 0.0, 0.0),))
    lx, ly, top_z, yaw, _, _ = sp_rows[0]
    q_init[0] = float(lx)
    q_init[1] = float(ly)
    q_init[2] = float(q_init[2]) + float(top_z) + 0.002
    q_init[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    world.reset(tile_id=tile_id, qpos=q_init, qvel=np.zeros(world.model.nv, dtype=np.float64))

    umap = V3UnifiedTargets(world.spec, action_gain=1.0, knee_bend=float(knee_bend))
    session = _get_ort_session(str(Path(onnx_path).resolve()))
    qadr_t = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr_t = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    neut_t = torch.as_tensor(world.spec.neutral, dtype=torch.float32)

    center_np = resting_center(world.spec, float(knee_bend)).astype(np.float32)
    prev_encoded = umap.encode(torch.from_numpy(center_np)).numpy()
    last_target = center_np.copy()

    history: np.ndarray | None = None
    phase = 0.0
    fc = np.ones(2, dtype=np.float32)
    trial_tag = zlib.crc32(f"run|{tile_id}|{mass}|{sensor_mode}|{target_speed_mps:.2f}".encode("utf-8")) % 100000
    rng = np.random.default_rng(int(seed) + trial_tag)
    prev_scan = world.query_height_scan(extero_valid=1.0)
    total_mass = float(world.model.body_mass.sum())

    min_x, max_x, min_y, max_y = RUN_TILE_SAFE_BOUNDS.get(tile_id, (-2.8, 2.8, -2.8, 2.8))
    start_xy = world.data.subtree_com[world.torso_id, :2].copy()
    heading0 = float(yaw)
    dir0 = np.array([math.cos(heading0), math.sin(heading0)], dtype=np.float64)

    course_completed = False
    fell = False
    nonfinite = False
    hb_streak = 0
    max_hb_streak = 0
    max_hb_n = 0.0
    min_sp = 0.0
    max_rom_all18 = 0.0
    max_delta = 0.0
    max_beak_abs = 0.0
    max_power_w = 0.0
    max_thermal = 0.0

    sub_fz_list: list[np.ndarray] = []
    sub_clr_list: list[np.ndarray] = []
    sub_com_list: list[np.ndarray] = []
    sub_fz_pos_list: list[np.ndarray] = []
    run_com_xy: list[np.ndarray] = []
    run_t_list: list[float] = []
    stop_ran_ticks = 0
    rec_qpos, rec_t, rec_up, rec_h, rec_hb, rec_rom, rec_mode = [], [], [], [], [], [], []

    for tick in range(total_ticks):
        t_s = tick * V3_POLICY_DT
        in_stop = tick >= run_ticks
        if tile_id == "dynamic_perturb" and world.model.nmocap > 0:
            tilt = math.radians(8.0) * math.sin(2.0 * math.pi * 0.5 * t_s)
            world.data.mocap_quat[0] = [math.cos(0.5 * tilt), 0.0, math.sin(0.5 * tilt), 0.0]

        clean_scan = world.query_height_scan(extero_valid=1.0)
        floor_z = local_floor_height_cpu(world, clean_scan)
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

        # Gentle lane centering on narrow directional lanes; straight on flat/open_rough_flat
        vyaw_c = 0.0
        if not in_stop and tile_id in ("slopes_multi", "curbs_dropoffs", "gaps_trenches", "stairs_varied"):
            desired_yaw = max(-0.25, min(0.25, -1.0 * float(com_xy[1])))
            yaw_diff = math.atan2(math.sin(desired_yaw - torso_yaw), math.cos(desired_yaw - torso_yaw))
            vyaw_c = max(-0.25, min(0.25, 1.4 * yaw_diff))

        mode_str = "stand" if in_stop else "locomotion"
        vx_c = 0.0 if in_stop else float(target_speed_mps)
        speed_xy_now = float(np.linalg.norm(world.data.qvel[:2]))
        if (not in_stop) or (speed_xy_now > 0.15):
            clk = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            phase = (phase + math.tau * float(phase_hz) * V3_POLICY_DT) % math.tau
        else:
            clk = np.asarray(V3_NON_CYCLIC_CLOCK, dtype=np.float32)

        frame = v3_proprio_frame(
            torch.from_numpy(world.data.qpos.astype(np.float32)),
            torch.from_numpy(world.data.qvel.astype(np.float32)),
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
            vy=0.0,
            vyaw=vyaw_c,
            target_com_height=RUN_NOMINAL_COM_H,
            upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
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
        max_beak_abs = max(max_beak_abs, abs(float(targets[V3_BEAK_AXIS])))

        wrench = None
        if tile_id == "dynamic_perturb" and abs(t_s - 2.0) < 0.04:
            wrench = np.zeros((world.model.nbody, 6), dtype=np.float64)
            wrench[world.torso_id, 1] = 0.06 * total_mass * 9.81

        # Step 2 x 10 ms substeps bit-identically so we record exact 100 Hz flight & SLIP telemetry
        last_out = None
        for _ in range(V3_SUBSTEPS):
            out_s = world.step(targets, substeps=1, wrench=wrench)
            last_out = out_s
            if not np.isfinite(out_s["qpos"]).all() or not np.isfinite(out_s["qvel"]).all():
                nonfinite = True
                break
            max_rom_all18 = max(max_rom_all18, float(out_s["rom_excess_all18"]))
            min_sp = min(min_sp, float(out_s["self_penetration_min_m"]))
            max_power_w = max(max_power_w, float(out_s["positive_power_w"]))
            max_thermal = max(max_thermal, float(out_s["max_thermal"]))
            for hb_v in out_s["head_beak_substeps_n"]:
                max_hb_n = max(max_hb_n, float(hb_v))
                if hb_v >= 5.0:
                    hb_streak += 1
                    max_hb_streak = max(max_hb_streak, hb_streak)
                else:
                    hb_streak = 0
            if not in_stop:
                fz_sub = np.maximum(out_s["foot_load"], out_s["foot_normal"])
                clr_sub = _foot_clearances_cpu(world, clean_scan, floor_z)
                sub_fz_list.append(fz_sub.copy())
                sub_clr_list.append(clr_sub.copy())
                sub_com_list.append(out_s["torso_com"].copy())
                sub_fz_pos_list.append(out_s["foot_pos"][:, 2].copy())
        if nonfinite or last_out is None:
            break

        fc = last_out["foot_contact"]
        up_z = float(last_out["torso_rot"][2, 2])
        com_h = float(last_out["torso_com"][2]) - floor_z
        cxy = last_out["torso_com"][:2].copy()
        if not in_stop:
            run_com_xy.append(cxy)
            run_t_list.append(float((tick + 1) * V3_POLICY_DT))
        else:
            stop_ran_ticks += 1

        if trace_out is not None:
            rec_qpos.append(last_out["qpos"].astype(np.float32))
            rec_t.append(float((tick + 1) * V3_POLICY_DT))
            rec_up.append(up_z)
            rec_h.append(com_h)
            rec_hb.append(float(last_out["head_beak_force_n"]))
            rec_rom.append(float(last_out["rom_excess_all18"]))
            rec_mode.append(0 if in_stop else 1)

        if float(last_out["qpos"][2]) < -0.45 or com_h < 0.16 or up_z < 0.68:
            fell = True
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

    survived = (not fell) and (not nonfinite)
    end_xy = run_com_xy[-1] if run_com_xy else start_xy
    traversal_m = float(np.linalg.norm(end_xy - start_xy))

    # Actual speed over steady running window [1.0s .. end_of_run]
    actual_speed_mps = 0.0
    if len(run_t_list) >= 15:
        t_arr = np.asarray(run_t_list, dtype=np.float64)
        xy_arr = np.stack(run_com_xy, axis=0)
        settle_t = min(1.0, 0.25 * float(t_arr[-1]))
        i0 = int(np.searchsorted(t_arr, settle_t))
        if i0 < len(t_arr) - 2:
            dt_win = float(t_arr[-1] - t_arr[i0])
            disp = xy_arr[-1] - xy_arr[i0]
            actual_speed_mps = float(np.dot(disp, dir0) / max(1e-6, dt_win))

    stop_tested = bool(stop_ticks > 0 and stop_ran_ticks >= 1)
    stop_end_speed = float(np.linalg.norm(world.data.qvel[:2]))
    stop_end_up_z = float(world.data.xmat[world.torso_id, 8])
    stop_bilateral = bool(np.all(fc > 0.5))

    gait_metrics = score_v3_run_gait(
        tile_id=tile_id,
        target_speed_mps=float(target_speed_mps),
        actual_speed_mps=actual_speed_mps,
        traversal_m=traversal_m,
        course_completed=course_completed,
        survived=survived,
        substep_fz=np.stack(sub_fz_list, axis=0) if sub_fz_list else np.zeros((0, 2)),
        substep_clr=np.stack(sub_clr_list, axis=0) if sub_clr_list else np.zeros((0, 2)),
        substep_com=np.stack(sub_com_list, axis=0) if sub_com_list else np.zeros((0, 3)),
        substep_foot_z=np.stack(sub_fz_pos_list, axis=0) if sub_fz_pos_list else np.zeros((0, 2)),
        mass_kg=total_mass,
        stop_tested=stop_tested,
        stop_end_speed_mps=stop_end_speed,
        stop_end_up_z=stop_end_up_z,
        stop_bilateral=stop_bilateral,
        run_duration_s=run_s,
    )

    hb_ok = max_hb_streak < 5
    beak_ok = max_beak_abs == 0.0
    sp_ok = min_sp >= -1e-6
    rom_ok = max_rom_all18 <= 0.001
    smooth_ok = max_delta <= 0.15 + 1e-5
    power_ok = max_power_w <= 750.0 + 1e-3
    thermal_ok = max_thermal < 0.85

    functional_pass = bool(survived and hb_ok and beak_ok and gait_metrics["gait_pass"])
    strict_pass = bool(functional_pass and rom_ok and sp_ok and smooth_ok and power_ok and thermal_ok)
    return {
        "tile_id": tile_id,
        "mass": mass,
        "sensor_mode": sensor_mode,
        "target_speed_mps": float(target_speed_mps),
        "actual_speed_mps": actual_speed_mps,
        "survived": survived,
        "course_completed": course_completed,
        "traversal_m": traversal_m,
        "stop_tested": stop_tested,
        "stop_end_speed_mps": stop_end_speed,
        "stop_end_up_z": stop_end_up_z,
        "stop_bilateral": stop_bilateral,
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
        **gait_metrics,
        "functional_pass": functional_pass,
        "strict_pass": strict_pass,
    }


def _eval_worker(job: tuple[str, str, str, float, float, int, float, float]) -> dict[str, Any]:
    onnx_p, tile_id, mass, ev, spd, seed, phase_hz, knee_bend = job
    return run_v3_run_trial(
        onnx_p,
        tile_id,
        mass,
        extero_valid=ev,
        target_speed_mps=spd,
        seed=seed,
        phase_hz=phase_hz,
        knee_bend=knee_bend,
    )


def _summarize_trials(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    n = len(rows)
    return {
        "count": n,
        "survived_rate": sum(1 for r in rows if r["survived"]) / n,
        "not_stalled_rate": sum(1 for r in rows if r["not_stalled"]) / n,
        "aerial_ok_rate": sum(1 for r in rows if r["aerial_ok"]) / n,
        "stop_brake_ok_rate": sum(1 for r in rows if r["stop_brake_ok"]) / n,
        "functional_pass_rate": sum(1 for r in rows if r["functional_pass"]) / n,
        "strict_pass_rate": sum(1 for r in rows if r["strict_pass"]) / n,
        "hb_ok_rate": sum(1 for r in rows if r["hb_sustained_50ms_ok"]) / n,
        "beak_quiet_rate": sum(1 for r in rows if r["beak_quiet_ok"]) / n,
        "self_pen_ok_rate": sum(1 for r in rows if r["self_pen_ok"]) / n,
        "rom_ok_rate": sum(1 for r in rows if r["all18_rom_ok"]) / n,
        "smooth_ok_rate": sum(1 for r in rows if r["smooth_ok"]) / n,
        "power_ok_rate": sum(1 for r in rows if r["power_ok"]) / n,
        "thermal_ok_rate": sum(1 for r in rows if r["thermal_ok"]) / n,
        "mean_actual_speed_mps": float(np.mean([r["actual_speed_mps"] for r in rows])),
        "mean_flight_fraction": float(np.mean([r["flight_fraction"] for r in rows])),
        "mean_median_flight_ms": float(np.mean([r["median_flight_ms"] for r in rows])),
        "mean_spring_mass_stance_pct": float(np.mean([r["spring_mass_stance_pct"] for r in rows])),
        "total_vaulting_count": int(sum(int(r["vaulting_count"]) for r in rows)),
        "mean_traversal_m": float(np.mean([r["traversal_m"] for r in rows])),
        "max_rom_all18": float(max(r["max_rom_all18"] for r in rows)),
    }


def evaluate_v3_run_onnx(
    onnx_path: Path | str,
    *,
    suite: str = "all",
    categories: Sequence[str] | None = None,
    speeds: Sequence[float] = RUN_EVAL_SPEEDS,
    masses: Sequence[str] = ("light", "heavy"),
    sensor_modes: Sequence[str] = ("perceptive", "blind"),
    seed: int = 9001,
    workers: int = 6,
    phase_hz: float = RUN_PHASE_HZ,
    knee_bend: float = RUN_KNEE_BEND,
    out_json: Path | str | None = None,
    render_videos: bool = False,
    videos_only: bool = False,
    media_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run honest multi-terrain + speed-sweep 100 Hz CPU evaluation and optional dual-view MP4 rendering."""
    onnx_resolved = str(Path(onnx_path).resolve())
    rows: list[dict[str, Any]] = []

    if not videos_only:
        jobs: list[tuple[str, str, str, float, float, int, float, float]] = []
        if suite in ("multi_terrain", "all"):
            cats = tuple(categories) if categories is not None else RUN_EVAL_CATEGORIES
            for cat in cats:
                spd = 0.85 if cat in ("open_rough_flat", "flat", "flat_micro", "friction_compliance") else 0.75
                for mass in masses:
                    for sm in sensor_modes:
                        ev = 1.0 if sm == "perceptive" else 0.0
                        jobs.append((onnx_resolved, cat, mass, ev, spd, int(seed), float(phase_hz), float(knee_bend)))
        if suite in ("speed_sweep", "all"):
            sweep_tiles = ("open_rough_flat", "flat") if categories is None else tuple(categories)
            for tile in sweep_tiles:
                for spd in speeds:
                    for mass in masses:
                        jobs.append((onnx_resolved, tile, mass, 1.0, float(spd), int(seed), float(phase_hz), float(knee_bend)))

        w_cnt = max(1, min(int(workers), len(jobs))) if jobs else 1
        if w_cnt > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=w_cnt) as ex:
                rows = list(ex.map(_eval_worker, jobs))
        else:
            rows = [_eval_worker(j) for j in jobs]

    videos: list[dict[str, Any]] = []
    if render_videos or videos_only:
        mdir = Path(media_dir) if media_dir is not None else Path(onnx_path).resolve().parent / "videos"
        mdir.mkdir(parents=True, exist_ok=True)
        for tile_id, mass, sm, spd in RUN_SHOWCASE_SPECS:
            ev = 1.0 if sm == "perceptive" else 0.0
            stem = f"run_{tile_id}_{mass}_{sm}_{int(round(spd * 100)):03d}"
            trace_p = mdir / f"{stem}_trace.npz"
            mp4_p = mdir / f"{stem}.mp4"
            res_t = run_v3_run_trial(
                onnx_resolved,
                tile_id,
                mass,
                extero_valid=ev,
                target_speed_mps=spd,
                seed=int(seed),
                phase_hz=float(phase_hz),
                knee_bend=float(knee_bend),
                trace_out=trace_p,
            )
            status = "PASS" if res_t["functional_pass"] else "FAIL"
            render_v3_dual_view(
                trace_p,
                mp4_p,
                mass=mass,
                tile_id=tile_id,
                sensor_mode=sm,
                label=f"Goose V3 Run ({spd:.2f}m/s)",
                status_tag=status,
                playback_speed=1.0,
                seed=int(seed),
            )
            videos.append(
                {
                    "tile_id": tile_id,
                    "mass": mass,
                    "sensor_mode": sm,
                    "target_speed_mps": spd,
                    "actual_speed_mps": res_t["actual_speed_mps"],
                    "flight_fraction": res_t["flight_fraction"],
                    "vaulting_count": res_t["vaulting_count"],
                    "status_tag": status,
                    "mp4": str(mp4_p),
                }
            )

    by_tier = {
        tier: _summarize_trials([r for r in rows if r["gait_tier"] == tier])
        for tier in ("smooth_aerial", "rough_balance")
    }
    by_tile = {
        tile: _summarize_trials([r for r in rows if r["tile_id"] == tile])
        for tile in sorted({r["tile_id"] for r in rows})
    }
    by_speed = {
        f"{spd:.2f}": _summarize_trials([r for r in rows if abs(r["target_speed_mps"] - spd) < 1e-4])
        for spd in sorted({r["target_speed_mps"] for r in rows})
    }
    report = {
        "onnx": onnx_resolved,
        "suite": suite,
        "phase_hz": float(phase_hz),
        "knee_bend_rad": float(knee_bend),
        "total_trials": len(rows),
        "overall": _summarize_trials(rows),
        "by_gait_tier": by_tier,
        "by_tile": by_tile,
        "by_speed": by_speed,
        "trials": rows,
        "videos": videos,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--suite", choices=("multi_terrain", "speed_sweep", "all"), default="all")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--speeds", nargs="+", type=float, default=list(RUN_EVAL_SPEEDS))
    ap.add_argument("--masses", nargs="+", choices=("light", "heavy"), default=["light", "heavy"])
    ap.add_argument("--sensor-modes", nargs="+", choices=("perceptive", "blind"), default=["perceptive", "blind"])
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--phase-hz", type=float, default=RUN_PHASE_HZ)
    ap.add_argument("--knee-bend", type=float, default=RUN_KNEE_BEND)
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--videos-only", action="store_true")
    ap.add_argument("--media-dir", type=Path, default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rep = evaluate_v3_run_onnx(
        args.onnx,
        suite=str(args.suite),
        categories=args.categories,
        speeds=args.speeds,
        masses=args.masses,
        sensor_modes=args.sensor_modes,
        seed=int(args.seed),
        workers=int(args.workers),
        phase_hz=float(args.phase_hz),
        knee_bend=float(args.knee_bend),
        out_json=args.out,
        render_videos=bool(args.render_videos),
        videos_only=bool(args.videos_only),
        media_dir=args.media_dir,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    main()
