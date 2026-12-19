"""Independent CPU 100 Hz evaluation suites for Goose V3 HOMIE + FALCON + HiWET WBC ONNX.

- Suite A (``evaluate_wbc_balance_suite``): Universal RUA Loco-Manipulation Balance Bench
  (deep squat 0.148 m + pitch +0.60 rad + random upper sweeps + 0.5 kg payload + multi-terrain walk).
- Suite B (``evaluate_wbc_cargo_integration``): End-to-End 24-Trial 3-Cargo Integration
  (V3CPUCargoWorld + PickupGrader, standard/blue/red, <15s, 0 forbidden ground) plugging
  high-level ``WbcCargoPlanner`` -> ``solve_beak_ee_ik()`` -> ``loco_manip_wbc_v3.onnx``.
"""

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

from ...cargo import KINDS, PickupGrader
from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import write_json, write_npz
from ..abi import (
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_COMMAND_SLICE,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HISTORY,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_POLICY_DT,
    V3_PREV_ACTION_SLICE,
    make_v3_command,
    make_v3_observation,
    v3_proprio_frame,
)
from ..common.media_v3 import render_v3_dual_view
from ..locomotion.task import TILE_SPAWN_SPECS
from ..pickup.eval import build_v3_pickup_scenario
from ..pickup.task import TAB_LOCAL_OFFSETS, V3_PICKUP_FLOOR_Z
from ..pickup.world import V3CPUCargoWorld
from ..terrain_arena import FLOOR_Z_BASE, V3CPUTerrainWorld
from .ik import (
    WBC_COM_HEIGHT_RANGE,
    WBC_TORSO_PITCH_CMD_IDX,
    WBC_TORSO_PITCH_RANGE,
    BeakEECommand,
    BeakIKResult,
    solve_beak_ee_ik,
)
from .task import (
    WBC_KNEE_BEND,
    WBC_NOMINAL_COM_H,
    WBC_PHASE_HZ,
    make_v3_wbc_action_map,
)

# Suite A universal RUA manipulation & multi-terrain balance benchmark scenarios
BALANCE_BENCH_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "deep_squat_pitch_sweep_light_perc",
        "kind": "deep_squat_pitch_sweep",
        "tile_id": "flat_micro",
        "mass": "light",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 3.0,
    },
    {
        "id": "deep_squat_pitch_sweep_heavy_blind",
        "kind": "deep_squat_pitch_sweep",
        "tile_id": "flat_micro",
        "mass": "heavy",
        "hot": True,
        "sensor_mode": "blind",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 3.0,
    },
    {
        "id": "ik_bobbing_stab_light_perc",
        "kind": "ik_bobbing_stabilization",
        "tile_id": "flat_micro",
        "mass": "light",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 7.0,
        "payload_kg": 0.35,
        "lat_wrench_n": 2.0,
    },
    {
        "id": "payload_walk_flat_light_perc",
        "kind": "payload_carry_walk",
        "tile_id": "flat_micro",
        "mass": "light",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 3.0,
    },
    {
        "id": "payload_walk_slopes_heavy_perc",
        "kind": "payload_carry_walk",
        "tile_id": "slopes_multi",
        "mass": "heavy",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 2.5,
    },
    {
        "id": "payload_walk_cobbles_heavy_blind",
        "kind": "payload_carry_walk",
        "tile_id": "rough_cobbles",
        "mass": "heavy",
        "hot": True,
        "sensor_mode": "blind",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 2.5,
    },
    {
        "id": "payload_walk_stairs_light_perc",
        "kind": "payload_carry_walk",
        "tile_id": "stairs_varied",
        "mass": "light",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.40,
        "lat_wrench_n": 2.0,
    },
    {
        "id": "payload_walk_overhangs_light_perc",
        "kind": "payload_carry_walk",
        "tile_id": "overhangs",
        "mass": "light",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.40,
        "lat_wrench_n": 2.0,
    },
    {
        "id": "payload_walk_perturb_heavy_perc",
        "kind": "payload_carry_walk",
        "tile_id": "dynamic_perturb",
        "mass": "heavy",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 3.5,
    },
    {
        "id": "payload_walk_curbs_light_perc",
        "kind": "payload_carry_walk",
        "tile_id": "curbs_dropoffs",
        "mass": "light",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.40,
        "lat_wrench_n": 2.0,
    },
    {
        "id": "payload_walk_friction_heavy_blind",
        "kind": "payload_carry_walk",
        "tile_id": "friction_compliance",
        "mass": "heavy",
        "hot": True,
        "sensor_mode": "blind",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 2.5,
    },
    {
        "id": "payload_walk_sensor_dr_light_perc",
        "kind": "payload_carry_walk",
        "tile_id": "sensor_actuator_dr",
        "mass": "light",
        "hot": False,
        "sensor_mode": "perceptive",
        "duration_s": 8.0,
        "payload_kg": 0.50,
        "lat_wrench_n": 3.0,
    },
)

_SMOOTH_WALK_TILES: frozenset[str] = frozenset(
    ("flat_micro", "dynamic_perturb", "friction_compliance", "sensor_actuator_dr")
)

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


def _verify_wbc_onnx_probe(session: ort.InferenceSession) -> None:
    probe = np.zeros((2, V3_OBS_DIM), dtype=np.float32)
    probe[:, V3_PREV_ACTION_SLICE] = -0.4
    probe[:, V3_COMMAND_SLICE.start + 11] = 1.0  # mode_stand
    probe[1, V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX] = -0.35
    out = session.run(["targets"], {"obs": probe})[0]
    if out.shape != (2, V3_N_JOINTS) or not np.isfinite(out).all():
        raise RuntimeError("V3 WBC ONNX probe returned nonfinite or malformed output")
    if float(out[0, V3_BEAK_AXIS]) != 0.0:
        raise RuntimeError(f"Quiet-beak violation in WBC ONNX when cmd[9]==0.0: beak={out[0, V3_BEAK_AXIS]}")


def _torso_pitch_roll_np(rot: np.ndarray) -> tuple[float, float]:
    pitch = float(math.atan2(-float(rot[2, 0]), math.hypot(float(rot[2, 1]), float(rot[2, 2]))))
    roll = float(math.atan2(float(rot[2, 1]), float(rot[2, 2])))
    return pitch, roll


def _local_floor_height_cpu(world: V3CPUTerrainWorld, scan: np.ndarray) -> float:
    """Compute local terrain floor elevation under robot from a clean 17x11 height-scan."""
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


def _build_head_wrench_array(
    world: V3CPUTerrainWorld,
    force_world_xyz: np.ndarray,
    extra_torque_xyz: np.ndarray | None = None,
) -> np.ndarray:
    """Build (nbody, 6) MuJoCo xfrc_applied placing world force at beak_tip on head_roll."""
    wrench = np.zeros((world.model.nbody, 6), dtype=np.float64)
    f = np.asarray(force_world_xyz, dtype=np.float64)
    tip = world.data.site_xpos[world.beak_site_id]
    hcom = world.data.xipos[world.head_body_id]
    tau = np.cross(tip - hcom, f)
    if extra_torque_xyz is not None:
        tau = tau + np.asarray(extra_torque_xyz, dtype=np.float64)
    wrench[world.head_body_id, :3] = f
    wrench[world.head_body_id, 3:6] = tau
    return wrench


# ---------------------------------------------------------------------------
# Suite A: Universal RUA Loco-Manipulation Balance Bench
# ---------------------------------------------------------------------------

def _smoothstep_close(t_s: float, t0: float, dur: float, val: float) -> float:
    """Quintic smoothstep (zero velocity & acceleration at endpoints) ramping val -> exact 0.0."""
    if t_s < t0:
        return float(val)
    if t_s >= t0 + dur:
        return 0.0
    s = (t_s - t0) / max(1e-6, float(dur))
    return float(val) * (1.0 - (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5))


def _smoothstep_open(t_s: float, t0: float, dur: float, val: float) -> float:
    """Quintic smoothstep ramping exact 0.0 -> val with zero endpoint velocity/acceleration."""
    if t_s <= t0:
        return 0.0
    if t_s >= t0 + dur:
        return float(val)
    s = (t_s - t0) / max(1e-6, float(dur))
    return float(val) * (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)


def _run_balance_scenario(args: tuple[Any, ...]) -> dict[str, Any]:
    onnx_path, sc, seed, trace_out = args
    session = _get_ort_session(str(onnx_path))
    _verify_wbc_onnx_probe(session)

    tile_id = str(sc["tile_id"])
    mass = str(sc["mass"])
    hot = bool(sc["hot"])
    sensor_mode = str(sc["sensor_mode"])
    kind = str(sc["kind"])
    dur_s = float(sc["duration_s"])
    payload_kg = float(sc.get("payload_kg", 0.50))
    lat_wrench_n = float(sc.get("lat_wrench_n", 3.0))

    world = V3CPUTerrainWorld(tile_id=tile_id, mass=mass, hot=hot, seed=int(seed))
    umap = make_v3_wbc_action_map(world.spec)

    # Spawn cleanly at tile start in neutral crouch
    sp = TILE_SPAWN_SPECS.get(tile_id, ((0.0, 0.0, FLOOR_Z_BASE, 0.0, 0.0, 0.0),))[0]
    q0 = preserve_footprint(world.spec, mass, resting_center(world.spec, WBC_KNEE_BEND))
    q0[0] = float(world.tile.center_xy[0]) + float(sp[0])
    q0[1] = float(world.tile.center_xy[1]) + float(sp[1])
    q0[2] = float(sp[2]) + (q0[2] - float(FLOOR_Z_BASE))
    world.reset(qpos=q0)
    start_com_xy = world.data.subtree_com[world.torso_id, :2].copy()
    last_com_xy = start_com_xy.copy()

    n_ticks = max(1, int(round(dur_s / V3_POLICY_DT)))
    qadr_t = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr_t = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    neut_t = torch.as_tensor(world.spec.neutral, dtype=torch.float32)

    last_target = umap.center.detach().cpu().numpy().astype(np.float32)
    prev_encoded = umap.encode(torch.from_numpy(last_target)).numpy()
    fc = np.array([1.0, 1.0], dtype=np.float32)
    phase = 0.0
    history: np.ndarray | None = None
    extero_valid = 1.0 if sensor_mode == "perceptive" else 0.0

    h_errs: list[float] = []
    p_errs: list[float] = []
    vy_abs_vals: list[float] = []
    vel_err_sq_vals: list[float] = []
    ik_errs_mm: list[float] = []
    max_rom = 0.0
    min_sp = 0.0
    max_hb_streak = 0
    hb_streak = 0
    max_delta = 0.0
    max_power = 0.0
    max_thermal = 0.0
    max_beak_quiet = 0.0
    fell = False
    nonfinite = False

    rec_qpos: list[np.ndarray] = []
    rec_t: list[float] = []
    rec_up: list[float] = []

    rng = np.random.default_rng(int(seed) + zlib.crc32(str(sc["id"]).encode("utf-8")) % 10000)
    # Smooth head sweep frequencies (0.12..0.20 Hz -> <= 0.35 rad/s) so closed jaw never bounces inertially
    up_freq = rng.uniform(0.12, 0.20, size=5)
    up_phase = rng.uniform(0.0, math.tau, size=5)

    for tick in range(n_ticks):
        t_s = tick * V3_POLICY_DT
        clean_scan = world.query_height_scan(extero_valid=1.0)
        floor_z = _local_floor_height_cpu(world, clean_scan)
        actor_scan = clean_scan if extero_valid > 0.5 else np.zeros_like(clean_scan)

        # Smooth fade-in/out envelope on upper wave so t=0 and beak-close settle calmly
        wave_env = min(1.0, t_s / 0.60) * max(0.0, min(1.0, (dur_s - 0.80 - t_s) / 0.60)) if dur_s > 2.0 else min(1.0, t_s / 0.40)
        wave5 = wave_env * np.sin(math.tau * up_freq * t_s + up_phase)
        pay_now = payload_kg
        lat_pulse = lat_wrench_n * math.sin(2.5 * t_s) if (2.0 <= t_s <= dur_s - 1.5) else 0.0

        if kind == "deep_squat_pitch_sweep":
            # Option (A)+(A1) uniform realistic pickup duty cycle (identical across light/heavy & cold/hot):
            # 0.0..1.5s unloaded descend -> 1.5..3.4s deep squat+bow sweep at (0.148 m, +0.60 rad) ->
            # latch full 0.50 kg payload at t=3.4s -> 3.4..4.6s loaded lift -> 4.6..8.0s upright carry sweep
            if t_s < 1.5:
                alpha = 0.5 * (1.0 - math.cos(math.pi * (t_s / 1.5)))
            elif t_s < 3.4:
                alpha = 1.0
            elif t_s < 4.6:
                alpha = 0.5 * (1.0 + math.cos(math.pi * ((t_s - 3.4) / 1.2)))
            else:
                alpha = 0.0
            cmd_h = WBC_NOMINAL_COM_H + alpha * (0.148 - WBC_NOMINAL_COM_H)
            cmd_pitch = alpha * 0.60
            vx_c, vy_c, vyaw_c = 0.0, 0.0, 0.0
            mode = "stand"
            # Smooth quintic beak open (0.20..0.60s) & close (dur-1.5..dur-0.5 -> exact 0.0 quiet beak)
            b_close0 = max(1.0, dur_s - 1.5)
            if t_s < 0.20:
                beak_c = 0.0
            elif t_s < 0.60:
                beak_c = _smoothstep_open(t_s, 0.20, 0.40, -0.45)
            elif t_s < b_close0:
                beak_c = -0.45
            else:
                beak_c = _smoothstep_close(t_s, b_close0, 1.00, -0.45)
            # Sag-safe deterministic upper sweep (neck_pitch <= 0.74, neck_mid <= 0.08 -> physical q1 ~ 0.81 under 0.5 kg)
            upper6 = np.array(
                [
                    0.30 * wave5[0],
                    0.66 * alpha + 0.08 * wave5[1],
                    0.04 * alpha + 0.04 * wave5[2],
                    -0.95 * alpha + 0.12 * wave5[3],
                    0.18 * wave5[4],
                    beak_c,
                ],
                dtype=np.float32,
            )
            pay_alpha = max(0.0, min(1.0, (t_s - 3.4) / 0.25))
            pay_now = payload_kg * pay_alpha
            lat_pulse = lat_wrench_n * math.sin(2.5 * t_s) if (3.4 <= t_s <= dur_s - 1.2) else 0.0
        elif kind == "ik_bobbing_stabilization":
            # Walk slowly while HiWET DLS-IK holds a world-stabilized beak target
            vx_c = 0.18 if 1.0 <= t_s <= dur_s - 1.5 else 0.0
            vy_c, vyaw_c = 0.0, 0.0
            mode = "locomotion" if abs(vx_c) > 0.01 else "stand"
            foot_mid = 0.5 * (
                world.data.site_xpos[world.model.site("right_foot_center").id]
                + world.data.site_xpos[world.model.site("left_foot_center").id]
            )
            tgt_xyz = (float(foot_mid[0] + 0.36), float(foot_mid[1] + 0.06 * math.sin(1.2 * t_s)), float(floor_z + 0.34))
            ik_res = solve_beak_ee_ik(
                BeakEECommand(
                    target_pos_xyz=tgt_xyz,
                    target_pitch_rad=0.10,
                    target_yaw_rad=0.0,
                    beak_aperture_rad=-0.25,
                    frame="world_stabilized",
                    payload_mass_kg=payload_kg,
                ),
                world.data.qpos,
                mass=mass,
                floor_z=floor_z,
            )
            ik_errs_mm.append(ik_res.beak_ee_err_m * 1000.0)
            cmd_h = ik_res.target_com_height
            cmd_pitch = ik_res.target_torso_pitch
            upper6 = ik_res.upper_6dof
        else:
            # Multi-terrain omnidirectional payload carry walk + mid crouch/pitch + sag/inertia-safe upper sweep
            vx_c = 0.35 if t_s < dur_s - 1.5 else 0.0
            vy_c = 0.10 * math.sin(0.9 * t_s) if tile_id in ("flat_micro", "dynamic_perturb", "friction_compliance", "sensor_actuator_dr") and vx_c > 0 else 0.0
            vyaw_c = 0.0
            mode = "locomotion" if (abs(vx_c) > 0.01 or abs(vy_c) > 0.01) else "stand"
            crouch_a = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, (t_s - 1.5) / 2.5)))) if tile_id != "stairs_varied" else 0.0
            cmd_h = 0.24 if tile_id == "overhangs" else (WBC_NOMINAL_COM_H - 0.08 * crouch_a)
            cmd_pitch = 0.18 * crouch_a
            # Smooth quintic beak open (0.0..0.40s) & close (dur-1.0..dur-0.40s after walk-to-stand stop -> exact 0.0 quiet)
            b_close0 = max(0.40, dur_s - 1.00)
            if t_s < 0.40:
                beak_c = _smoothstep_open(t_s, 0.0, 0.40, -0.10)
            elif t_s < b_close0:
                beak_c = -0.10
            else:
                beak_c = _smoothstep_close(t_s, b_close0, 0.60, -0.10)
            upper6 = np.array(
                [0.22 * wave5[0], 0.28 * crouch_a + 0.10 * wave5[1], 0.05 * wave5[2], -0.40 * crouch_a + 0.10 * wave5[3], 0.12 * wave5[4], beak_c],
                dtype=np.float32,
            )

        cmd_np = make_v3_command(
            vx=vx_c,
            vy=vy_c,
            vyaw=vyaw_c,
            target_com_height=float(np.clip(cmd_h, *WBC_COM_HEIGHT_RANGE)),
            upper_6dof=upper6,
            reserved_jump=float(np.clip(cmd_pitch, *WBC_TORSO_PITCH_RANGE)),
            mode=mode,
        )

        if mode == "locomotion":
            clk = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            phase = (phase + math.tau * WBC_PHASE_HZ * V3_POLICY_DT) % math.tau
        else:
            clk = np.array(V3_NON_CYCLIC_CLOCK, dtype=np.float32)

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

        obs = make_v3_observation(
            torch.from_numpy(history).unsqueeze(0),
            torch.from_numpy(cmd_np).unsqueeze(0),
            extero_valid=extero_valid,
            height_scan=torch.from_numpy(actor_scan).unsqueeze(0),
        ).numpy()
        targets = session.run(["targets"], {"obs": obs})[0][0].astype(np.float32)

        max_delta = max(max_delta, float(np.max(np.abs(targets - last_target))))
        last_target = targets.copy()
        prev_encoded = umap.encode(torch.from_numpy(targets)).numpy()
        if cmd_np[V3_BEAK_CMD_IDX] == 0.0:
            max_beak_quiet = max(max_beak_quiet, abs(float(targets[V3_BEAK_AXIS])))

        # FALCON beak-tip payload + periodic lateral wrench pulse
        f_world = np.array([0.5 * lat_pulse, lat_pulse, -pay_now * 9.81], dtype=np.float64)
        wrench = _build_head_wrench_array(world, f_world)

        out = world.step(targets, wrench=wrench)
        if not np.isfinite(out["qpos"]).all() or not np.isfinite(out["qvel"]).all():
            nonfinite = True
            break

        last_com_xy = out["torso_com"][:2].copy()
        fc = out["foot_contact"]
        rot = out["torso_rot"]
        up_z = float(rot[2, 2])
        act_pitch, act_roll = _torso_pitch_roll_np(rot)
        post_floor_z = _local_floor_height_cpu(world, world.query_height_scan(extero_valid=1.0))
        com_h = float(out["torso_com"][2]) - post_floor_z
        h_errs.append(abs(com_h - float(cmd_np[3])))
        p_errs.append(abs(act_pitch - float(cmd_np[WBC_TORSO_PITCH_CMD_IDX])))
        fwd_xy = rot[:2, 0] / max(1e-6, float(np.linalg.norm(rot[:2, 0])))
        vx_inst = float(out["qvel"][0]) * float(fwd_xy[0]) + float(out["qvel"][1]) * float(fwd_xy[1])
        vy_inst = -float(out["qvel"][0]) * float(fwd_xy[1]) + float(out["qvel"][1]) * float(fwd_xy[0])
        if mode == "locomotion":
            vy_abs_vals.append(abs(vy_inst))
            vel_err_sq_vals.append((vx_inst - vx_c) ** 2 + (vy_inst - vy_c) ** 2)

        max_rom = max(max_rom, float(out["rom_excess_all18"]))
        min_sp = min(min_sp, float(out["self_penetration_min_m"]))
        max_power = max(max_power, float(out["positive_power_w"]))
        max_thermal = max(max_thermal, float(out["max_thermal"]))
        for hb_v in out["head_beak_substeps_n"]:
            if hb_v >= 5.0:
                hb_streak += 1
                max_hb_streak = max(max_hb_streak, hb_streak)
            else:
                hb_streak = 0

        if trace_out is not None:
            rec_qpos.append(out["qpos"].astype(np.float32))
            rec_t.append(float(t_s + V3_POLICY_DT))
            rec_up.append(up_z)

        if abs(act_roll) > 0.55 or abs(act_pitch - float(cmd_np[WBC_TORSO_PITCH_CMD_IDX])) > 0.55 or up_z < 0.42:
            fell = True
            break

    if trace_out is not None and rec_t:
        write_npz(
            Path(trace_out),
            time=np.asarray(rec_t, dtype=np.float32),
            qpos=np.stack(rec_qpos, axis=0),
            up_z=np.asarray(rec_up, dtype=np.float32),
        )

    h_rmse = float(math.sqrt(float(np.mean(np.square(h_errs))))) if h_errs else 1.0
    p_rmse = float(math.sqrt(float(np.mean(np.square(p_errs))))) if p_errs else 1.0
    vy_mean = float(np.mean(vy_abs_vals)) if vy_abs_vals else 0.0
    traversal_m = float(np.linalg.norm(last_com_xy - start_com_xy))
    vel_rmse_mps = float(math.sqrt(float(np.mean(vel_err_sq_vals)))) if vel_err_sq_vals else 0.0
    if kind == "payload_carry_walk":
        min_traversal_m = 1.20 if tile_id in _SMOOTH_WALK_TILES else 0.70
        traversal_ok = traversal_m >= min_traversal_m
        vel_ok = bool(vel_err_sq_vals) and (vel_rmse_mps <= 0.35)
    elif kind == "ik_bobbing_stabilization":
        min_traversal_m = 0.45
        traversal_ok = traversal_m >= min_traversal_m
        vel_ok = True
    else:
        min_traversal_m = 0.0
        traversal_ok = True
        vel_ok = True

    survived = (not fell) and (not nonfinite)
    hb_ok = max_hb_streak < 5
    rom_ok = max_rom <= 0.001
    sp_ok = min_sp >= -1e-6
    beak_ok = max_beak_quiet == 0.0
    smooth_ok = max_delta <= 0.15 + 1e-5
    power_ok = max_power <= 750.0 + 1e-3
    thermal_ok = max_thermal < 0.85

    functional_pass = bool(
        survived and hb_ok and beak_ok and h_rmse <= 0.055 and p_rmse <= 0.16 and traversal_ok and vel_ok
    )
    strict_pass = bool(functional_pass and rom_ok and sp_ok and smooth_ok and power_ok and thermal_ok)

    return {
        "id": sc["id"],
        "kind": kind,
        "tile_id": tile_id,
        "mass": mass,
        "hot": hot,
        "sensor_mode": sensor_mode,
        "survived": survived,
        "fell": fell,
        "nonfinite": nonfinite,
        "height_rmse_m": h_rmse,
        "pitch_rmse_rad": p_rmse,
        "traversal_m": traversal_m,
        "min_traversal_m": min_traversal_m,
        "vel_rmse_mps": vel_rmse_mps,
        "traversal_ok": traversal_ok,
        "vel_ok": vel_ok,
        "inst_vy_abs_mean": vy_mean,
        "ik_err_mean_mm": float(np.mean(ik_errs_mm)) if ik_errs_mm else None,
        "max_rom_excess": max_rom,
        "min_self_pen_m": min_sp,
        "max_hb_streak": max_hb_streak,
        "max_delta_rad": max_delta,
        "max_power_w": max_power,
        "max_thermal": max_thermal,
        "beak_quiet_ok": beak_ok,
        "functional_pass": functional_pass,
        "strict_pass": strict_pass,
    }


def evaluate_wbc_balance_suite(
    onnx_path: Path | str,
    *,
    out_json: Path | str | None = None,
    scenarios: Sequence[dict[str, Any]] = BALANCE_BENCH_SCENARIOS,
    seed: int = 9001,
    workers: int = 1,
    render_videos: bool = False,
    video_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run Suite A (Universal RUA Loco-Manipulation Balance Bench) on CPU 100 Hz MuJoCo."""
    onnx_p = Path(onnx_path)
    vid_dir = Path(video_dir) if video_dir is not None else onnx_p.parent / "wbc_videos"
    if render_videos:
        vid_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[Any, ...]] = []
    trace_paths: dict[str, Path] = {}
    for idx, sc in enumerate(scenarios):
        tr_path = (vid_dir / f"{sc['id']}.npz") if (render_videos and idx < 6) else None
        if tr_path is not None:
            trace_paths[sc["id"]] = tr_path
        jobs.append((str(onnx_p), sc, int(seed) + idx * 17, str(tr_path) if tr_path is not None else None))

    if int(workers) > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs))) as pool:
            rows = list(pool.map(_run_balance_scenario, jobs))
    else:
        rows = [_run_balance_scenario(j) for j in jobs]

    videos: list[str] = []
    if render_videos:
        for idx, sc in enumerate(scenarios[:6]):
            tr_p = trace_paths.get(sc["id"])
            if tr_p is not None and tr_p.is_file():
                mp4_p = vid_dir / f"{sc['id']}.mp4"
                render_v3_dual_view(
                    tr_p,
                    mp4_p,
                    tile_id=str(sc["tile_id"]),
                    mass=str(sc["mass"]),
                    seed=int(seed) + idx * 17,
                    label=f"WBC {sc['id']}",
                )
                videos.append(str(mp4_p))

    n = max(1, len(rows))
    walk_rows = [r for r in rows if r["kind"] == "payload_carry_walk"]
    summary = {
        "suite": "wbc_balance_bench_A",
        "onnx": str(onnx_p),
        "total_trials": len(rows),
        "overall": {
            "survival_rate": sum(1 for r in rows if r["survived"]) / n,
            "functional_pass_rate": sum(1 for r in rows if r["functional_pass"]) / n,
            "strict_pass_rate": sum(1 for r in rows if r["strict_pass"]) / n,
            "traversal_pass_rate": sum(1 for r in rows if r["traversal_ok"]) / n,
            "vel_pass_rate": sum(1 for r in rows if r["vel_ok"]) / n,
            "beak_quiet_rate": sum(1 for r in rows if r["beak_quiet_ok"]) / n,
            "mean_height_rmse_m": float(np.mean([r["height_rmse_m"] for r in rows])),
            "mean_pitch_rmse_rad": float(np.mean([r["pitch_rmse_rad"] for r in rows])),
            "mean_traversal_m": float(np.mean([r["traversal_m"] for r in rows])),
            "mean_vel_rmse_mps": float(np.mean([r["vel_rmse_mps"] for r in walk_rows])) if walk_rows else 0.0,
            "mean_inst_vy_abs": float(np.mean([r["inst_vy_abs_mean"] for r in rows])),
            "max_rom_excess": max(r["max_rom_excess"] for r in rows),
            "min_self_pen_m": min(r["min_self_pen_m"] for r in rows),
        },
        "videos": videos,
        "trials": rows,
    }
    if out_json is not None:
        write_json(Path(out_json), summary)
    return summary


# ---------------------------------------------------------------------------
# Suite B: End-to-End 24-Trial 3-Cargo Integration (Planner -> HiWET IK -> WBC ONNX)
# ---------------------------------------------------------------------------

class WbcCargoPlanner:
    """High-level RUA BeakEE finite-state planner translating cargo state -> BeakEECommand + base vel."""

    def __init__(
        self,
        kind: str,
        *,
        standoff_r: float = 0.455,
        ee_site: str = "grip",
        close_duration_s: float = 0.60,
        dual_confirm_ticks: int = 3,
    ) -> None:
        self.kind = str(kind)
        self.standoff_r = float(standoff_r)
        self.ee_site = str(ee_site)
        # Kind-aware open aperture keeping lower_bill_shell clear of the floor while straddling low tabs
        self.open_aperture: float = -0.38 if self.kind == "standard" else -0.26
        self.close_aperture: float = -0.015
        self.close_ticks_total: int = max(1, int(round(float(close_duration_s) / V3_POLICY_DT)))
        self.dual_confirm_ticks: int = max(1, int(dual_confirm_ticks))
        self.phase: str = "APPROACH"
        self.approach_ticks: int = 0
        self.stop_ticks: int = 0
        self.stop_settle_ticks: int = 15  # 0.30 s upright brake settle after walking before descending
        self.settle_ticks: int = 0
        self.pinch_ticks: int = 0
        self.reach_ticks: int = 0
        self.lift_ticks: int = 0
        self.carry_rise_ticks: int = 0
        self.dual_hold_ticks: int = 0
        self.dual_lost_ticks: int = 0
        self.lift_latched: bool = False
        self.release_ticks: int = 0
        self._z_hov_cur: float | None = None
        self._pinch_tab_anchor: np.ndarray | None = None
        self._pinch_tab_anchor_orig: np.ndarray | None = None
        self._lift_start_ee: np.ndarray | None = None
        self._cmd_h: float = WBC_NOMINAL_COM_H
        self._cmd_pitch: float = 0.0
        self._cmd_u5: np.ndarray | None = None

    def _ramp_upper6(
        self,
        target_u6: np.ndarray,
        *,
        alpha: float = 0.22,
        max_step: float | None = 0.055,
    ) -> np.ndarray:
        """Smooth EMA + optional slew limit on neck/head 5-DOF targets; keep beak aperture exact."""
        out = np.asarray(target_u6, dtype=np.float32).copy()
        if self._cmd_u5 is None:
            self._cmd_u5 = np.zeros(5, dtype=np.float32)
        du = float(alpha) * (out[:5] - self._cmd_u5)
        if max_step is not None:
            du = np.clip(du, -float(max_step), float(max_step))
        self._cmd_u5 = (self._cmd_u5 + du).astype(np.float32)
        out[:5] = self._cmd_u5
        return out

    def _ramp_h_pitch(self, target_h: float, target_pitch: float) -> tuple[float, float]:
        """Smoothly slew-limit height/pitch commands for balanced deep bow & lift transitions."""
        dh = float(np.clip(float(target_h) - self._cmd_h, -0.003, 0.003))
        dp = float(np.clip(float(target_pitch) - self._cmd_pitch, -0.012, 0.012))
        self._cmd_h = float(np.clip(self._cmd_h + dh, *WBC_COM_HEIGHT_RANGE))
        self._cmd_pitch = float(np.clip(self._cmd_pitch + dp, *WBC_TORSO_PITCH_RANGE))
        return self._cmd_h, self._cmd_pitch

    def _smooth_close_aperture(self, close_tick: int) -> float:
        s = min(1.0, max(0.0, float(close_tick) / float(self.close_ticks_total)))
        w = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        return float(self.open_aperture + w * (self.close_aperture - self.open_aperture))

    def step(
        self,
        *,
        qpos: np.ndarray,
        torso_rot: np.ndarray,
        torso_com: np.ndarray,
        foot_mid_xy: np.ndarray,
        beak_tip_world: np.ndarray,
        cargo_com: np.ndarray,
        tab_world: np.ndarray,
        cargo_clr: float,
        cargo_mass_kg: float,
        zone_xy: np.ndarray,
        dual_now: bool,
        picked_up: bool,
        place_done: bool,
        mass: str = "light",
        grip_world: np.ndarray | None = None,
    ) -> tuple[np.ndarray, BeakIKResult | None]:
        """Compute canonical 14-D V3 command for loco_manip_wbc_v3 via HiWET solve_beak_ee_ik."""
        fwd_xy = torso_rot[:2, 0] / max(1e-6, float(np.linalg.norm(torso_rot[:2, 0])))
        cur_yaw = float(math.atan2(float(fwd_xy[1]), float(fwd_xy[0])))
        com_h = float(torso_com[2]) - float(V3_PICKUP_FLOOR_Z)
        actual_pitch = float(
            math.atan2(
                -float(torso_rot[2, 0]),
                math.hypot(float(torso_rot[2, 1]), float(torso_rot[2, 2])),
            )
        )
        ee_world = beak_tip_world if grip_world is None else grip_world

        if place_done:
            self.phase = "QUIET_STAND"
            ch, cp = self._ramp_h_pitch(WBC_NOMINAL_COM_H, 0.0)
            u6_quiet = self._ramp_upper6(np.zeros(6, dtype=np.float32), alpha=0.25, max_step=0.055)
            u6_quiet[5] = np.float32(0.0)
            cmd = make_v3_command(
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                target_com_height=ch,
                upper_6dof=u6_quiet,
                reserved_jump=cp,
                mode="stand",
            )
            return cmd, None

        # Pre-grasp state transitions
        if not picked_up:
            dxy_obj = tab_world[:2] - foot_mid_xy
            d_foot_tab = float(np.linalg.norm(dxy_obj))
            dy_b = float(-dxy_obj[0] * fwd_xy[1] + dxy_obj[1] * fwd_xy[0])
            yaw_to_tab = float(math.atan2(float(dxy_obj[1]), float(dxy_obj[0])))
            yaw_err = float((yaw_to_tab - cur_yaw + math.pi) % math.tau - math.pi)

            at_standoff = (
                (abs(d_foot_tab - self.standoff_r) <= 0.035)
                and (abs(dy_b) <= 0.030)
                and (abs(yaw_err) <= 0.15)
            )
            at_standoff_settled = (
                (abs(d_foot_tab - self.standoff_r) <= 0.042)
                and (abs(dy_b) <= 0.040)
                and (abs(yaw_err) <= 0.18)
            )
            if self.phase == "APPROACH" and at_standoff:
                if self.approach_ticks > 0:
                    self.phase = "STOP_SETTLE"
                    self.stop_ticks = 0
                else:
                    self.phase = "DESCEND_ALIGN"
                    self.settle_ticks = 0
                    self._z_hov_cur = None
            elif self.phase == "STOP_SETTLE":
                self.stop_ticks += 1
                if self.stop_ticks >= self.stop_settle_ticks:
                    if at_standoff_settled:
                        self.phase = "DESCEND_ALIGN"
                        self.settle_ticks = 0
                        self._z_hov_cur = None
                    else:
                        self.phase = "APPROACH"
                        self.stop_ticks = 0
            elif self.phase in ("DESCEND_ALIGN", "REACH_PINCH") and not self.lift_latched and (
                d_foot_tab < self.standoff_r - 0.09
                or d_foot_tab > self.standoff_r + 0.11
                or abs(dy_b) > 0.09
                or abs(yaw_err) > 0.35
            ):
                self.phase = "APPROACH"
                self.stop_ticks = 0
                self.settle_ticks = 0
                self.pinch_ticks = 0
                self.reach_ticks = 0
                self.lift_ticks = 0
                self.dual_hold_ticks = 0
                self.dual_lost_ticks = 0
                self.lift_latched = False
                self._z_hov_cur = None
                self._pinch_tab_anchor = None
                self._pinch_tab_anchor_orig = None
                self._lift_start_ee = None

            if self.phase == "APPROACH":
                self.approach_ticks += 1
                dist_err = d_foot_tab - self.standoff_r
                # Min-velocity floor outside small deadband eliminates micro-step stalls (e.g. -0.04 m/s)
                if abs(yaw_err) < 0.45:
                    if abs(dist_err) > 0.015:
                        vx_mag = max(0.15, min(0.38 if dist_err > 0.0 else 0.26, 1.3 * abs(dist_err)))
                        vx = math.copysign(vx_mag, dist_err)
                    else:
                        vx = 0.0
                else:
                    vx = float(np.clip(0.25 * dist_err, -0.10, 0.12))
                if abs(dy_b) > 0.015:
                    vy_mag = max(0.10, min(0.18, 1.0 * abs(dy_b)))
                    vy = math.copysign(vy_mag, dy_b)
                else:
                    vy = 0.0
                if abs(yaw_err) > 0.07:
                    vyaw_mag = max(0.20, min(0.70, 1.8 * abs(yaw_err)))
                    vyaw = math.copysign(vyaw_mag, yaw_err)
                else:
                    vyaw = 0.0
                ch, cp = self._ramp_h_pitch(WBC_NOMINAL_COM_H, 0.0)
                u6_app = self._ramp_upper6(np.zeros(6, dtype=np.float32), alpha=0.25, max_step=0.055)
                u6_app[5] = np.float32(0.0)
                cmd = make_v3_command(
                    vx=vx,
                    vy=vy,
                    vyaw=vyaw,
                    target_com_height=ch,
                    upper_6dof=u6_app,
                    reserved_jump=cp,
                    mode="locomotion",
                )
                return cmd, None

            if self.phase == "STOP_SETTLE":
                ch, cp = self._ramp_h_pitch(WBC_NOMINAL_COM_H, 0.0)
                u6_stop = self._ramp_upper6(np.zeros(6, dtype=np.float32), alpha=0.25, max_step=0.055)
                u6_stop[5] = np.float32(0.0)
                cmd = make_v3_command(
                    vx=0.0,
                    vy=0.0,
                    vyaw=0.0,
                    target_com_height=ch,
                    upper_6dof=u6_stop,
                    reserved_jump=cp,
                    mode="stand",
                )
                return cmd, None

            # DESCEND_ALIGN -> 3-substage REACH_PINCH (closed descent -> open -> straddle slide & close) -> pure-vertical LIFT_HOLD
            dir_tab_xy = dxy_obj / max(1e-6, d_foot_tab)
            tab_eff = tab_world.copy()
            if self.kind == "red":
                # Aim onto the thicker rear section (+15 mm) of red's tilted front ramp
                tab_eff[0] = float(tab_world[0]) + 0.015 * float(dir_tab_xy[0])
                tab_eff[1] = float(tab_world[1]) + 0.015 * float(dir_tab_xy[1])

            if dual_now:
                self.dual_hold_ticks += 1
                self.dual_lost_ticks = 0
                if self.dual_hold_ticks >= self.dual_confirm_ticks and (
                    self.pinch_ticks >= int(0.80 * self.close_ticks_total) or self.lift_latched
                ):
                    if not self.lift_latched:
                        self._lift_start_ee = ee_world.copy()
                        self.lift_ticks = 0
                    self.lift_latched = True
            else:
                self.dual_hold_ticks = 0
                if self.lift_latched:
                    self.dual_lost_ticks += 1
                    if self.dual_lost_ticks >= 15:
                        self.lift_latched = False
                        self._lift_start_ee = None
                        self.dual_lost_ticks = 0

            ik: BeakIKResult | None = None
            beak_pitch_des = 0.35
            if self.lift_latched:
                self.phase = "LIFT_HOLD"
                self.lift_ticks += 1
                if self._lift_start_ee is None:
                    self._lift_start_ee = ee_world.copy()
                w_l = min(1.0, float(self.lift_ticks) / 35.0)
                ws_l = 10.0 * w_l**3 - 15.0 * w_l**4 + 6.0 * w_l**5
                lx = float(self._lift_start_ee[0])
                ly = float(self._lift_start_ee[1])
                lz = float(self._lift_start_ee[2]) + ws_l * 0.145
                lp = float(beak_pitch_des * (1.0 - 0.18 * ws_l))
                yaw_l = float(math.atan2(ly - float(foot_mid_xy[1]), lx - float(foot_mid_xy[0])))
                ik = solve_beak_ee_ik(
                    BeakEECommand(
                        target_pos_xyz=(lx, ly, lz),
                        target_pitch_rad=lp,
                        target_yaw_rad=yaw_l,
                        beak_aperture_rad=self.close_aperture,
                        frame="world_stabilized",
                        payload_mass_kg=cargo_mass_kg,
                    ),
                    qpos,
                    mass=mass,
                    floor_z=V3_PICKUP_FLOOR_Z,
                    ee_site=self.ee_site,
                )
                tgt_u6 = ik.upper_6dof.copy()
                tgt_h_cmd = float(np.clip(0.184 + ws_l * 0.036, *WBC_COM_HEIGHT_RANGE))
                tgt_p_cmd = float(np.clip(1.04 - ws_l * 0.14, *WBC_TORSO_PITCH_RANGE))
            else:
                if self.phase == "LIFT_HOLD":
                    # Lost bilateral contact for >= 0.30 s before pickup_at latched -> re-descend & regrasp cleanly
                    self.phase = "REACH_PINCH"
                    self.pinch_ticks = 0
                    self.lift_ticks = 0
                    self.reach_ticks = 0
                    self._pinch_tab_anchor = tab_eff.copy()
                    self._pinch_tab_anchor_orig = tab_eff.copy()

                x_retract = 0.056
                if self.kind == "standard":
                    x_pinch = 0.031
                    z_open_rel = 0.0355
                    z_close_rel = 0.0330
                    max_follow_m = 0.006
                    wz_ticks = 14.0
                elif self.kind == "blue":
                    x_pinch = 0.029
                    z_open_rel = 0.0286
                    z_close_rel = 0.0268
                    max_follow_m = 0.008
                    wz_ticks = 22.0
                else:
                    x_pinch = 0.038
                    z_open_rel = 0.0310
                    z_close_rel = 0.0275
                    max_follow_m = 0.004
                    wz_ticks = 22.0

                tgt_hover = np.array(
                    [
                        float(tab_eff[0]) - x_retract * float(dir_tab_xy[0]),
                        float(tab_eff[1]) - x_retract * float(dir_tab_xy[1]),
                        float(V3_PICKUP_FLOOR_Z) + 0.056,
                    ],
                    dtype=np.float64,
                )
                if self.phase == "DESCEND_ALIGN":
                    if (
                        com_h < 0.202
                        and actual_pitch > 0.95
                        and self._z_hov_cur is not None
                        and self._z_hov_cur <= 0.062
                        and float(np.linalg.norm(ee_world - tgt_hover)) < 0.028
                    ):
                        self.settle_ticks += 1
                    else:
                        self.settle_ticks = 0
                    if self.settle_ticks >= 10:
                        self.phase = "REACH_PINCH"
                        self.reach_ticks = 0
                        self._pinch_tab_anchor = tab_eff.copy()
                        self._pinch_tab_anchor_orig = tab_eff.copy()

                if self.phase == "DESCEND_ALIGN":
                    if actual_pitch < 0.88 or self._cmd_pitch < 0.995:
                        p_f = float(actual_pitch) / 0.94
                        yaw_pre = float(
                            math.atan2(
                                float(tgt_hover[1]) - float(foot_mid_xy[1]),
                                float(tgt_hover[0]) - float(foot_mid_xy[0]),
                            )
                            - cur_yaw
                        )
                        yaw_pre = float((yaw_pre + math.pi) % math.tau - math.pi)
                        tgt_u6 = np.array(
                            [yaw_pre * p_f, 0.78 * p_f, 0.02 * p_f, -1.46 * p_f, 0.0, 0.0],
                            dtype=np.float32,
                        )
                        self._z_hov_cur = None
                    else:
                        live_z_rel = max(0.062, float(ee_world[2]) - float(V3_PICKUP_FLOOR_Z))
                        if self._z_hov_cur is None:
                            self._z_hov_cur = min(0.20, live_z_rel)
                        else:
                            self._z_hov_cur = max(0.060, self._z_hov_cur - 0.0036)
                        tgt_ee = np.array(
                            [tgt_hover[0], tgt_hover[1], float(V3_PICKUP_FLOOR_Z) + self._z_hov_cur],
                            dtype=np.float64,
                        )
                        yaw_ee = float(
                            math.atan2(
                                float(tgt_ee[1]) - float(foot_mid_xy[1]),
                                float(tgt_ee[0]) - float(foot_mid_xy[0]),
                            )
                        )
                        ik = solve_beak_ee_ik(
                            BeakEECommand(
                                target_pos_xyz=tuple(tgt_ee.tolist()),
                                target_pitch_rad=beak_pitch_des,
                                target_yaw_rad=yaw_ee,
                                beak_aperture_rad=0.0,
                                frame="world_stabilized",
                                pinch_mode=(self._z_hov_cur < 0.095),
                            ),
                            qpos,
                            mass=mass,
                            floor_z=V3_PICKUP_FLOOR_Z,
                            ee_site=self.ee_site,
                        )
                        tgt_u6 = ik.upper_6dof.copy()
                    tgt_h_cmd, tgt_p_cmd = 0.184, 1.04
                else:
                    if self._pinch_tab_anchor is None or self._pinch_tab_anchor_orig is None:
                        self._pinch_tab_anchor = tab_eff.copy()
                        self._pinch_tab_anchor_orig = tab_eff.copy()
                    if self.pinch_ticks == 0 and self.reach_ticks > 24 and max_follow_m > 0.0:
                        delta = tab_eff[:2] - self._pinch_tab_anchor_orig[:2]
                        dn = float(np.linalg.norm(delta))
                        if dn > max_follow_m:
                            delta = delta * (max_follow_m / dn)
                        self._pinch_tab_anchor[:2] = self._pinch_tab_anchor_orig[:2] + delta
                    tab_ref = self._pinch_tab_anchor

                    self.reach_ticks += 1
                    z_mid = 0.0445
                    if self.reach_ticks <= 28:
                        w1 = float(self.reach_ticks) / 28.0
                        x_back = x_retract
                        z_tgt = float(V3_PICKUP_FLOOR_Z) + 0.060 + w1 * (z_mid - 0.060)
                        ap_open_now = 0.0
                    elif self.reach_ticks <= 42:
                        w_op = float(self.reach_ticks - 28) / 14.0
                        x_back = x_retract
                        z_tgt = float(V3_PICKUP_FLOOR_Z) + z_mid
                        ap_open_now = float(self.open_aperture * w_op)
                    else:
                        w2 = min(1.0, float(self.reach_ticks - 42) / 30.0)
                        wz = min(1.0, float(self.reach_ticks - 42) / wz_ticks)
                        close_frac = min(1.0, max(0.0, float(self.pinch_ticks) / float(self.close_ticks_total)))
                        x_back = x_retract + w2 * (x_pinch - x_retract)
                        z_slide = z_mid + wz * (z_open_rel - z_mid)
                        z_tgt = float(V3_PICKUP_FLOOR_Z) + z_slide + close_frac * (z_close_rel - z_open_rel)
                        ap_open_now = self.open_aperture

                    tgt_ee = np.array(
                        [
                            float(tab_ref[0]) - x_back * float(dir_tab_xy[0]),
                            float(tab_ref[1]) - x_back * float(dir_tab_xy[1]),
                            z_tgt,
                        ],
                        dtype=np.float64,
                    )
                    d_ee_tgt = float(np.linalg.norm(ee_world - tgt_ee))
                    if (self.reach_ticks >= 74 and (d_ee_tgt < 0.022 or self.reach_ticks >= 80)) or self.pinch_ticks > 0 or dual_now:
                        self.pinch_ticks += 1
                    if self.pinch_ticks > self.close_ticks_total + 18 and not dual_now:
                        self.pinch_ticks = 0
                        self.reach_ticks = 0
                        self._pinch_tab_anchor = tab_eff.copy()
                        self._pinch_tab_anchor_orig = tab_eff.copy()
                    ap = self._smooth_close_aperture(self.pinch_ticks) if self.pinch_ticks > 0 else ap_open_now
                    yaw_ee = float(
                        math.atan2(
                            float(tgt_ee[1]) - float(foot_mid_xy[1]),
                            float(tgt_ee[0]) - float(foot_mid_xy[0]),
                        )
                    )
                    ik = solve_beak_ee_ik(
                        BeakEECommand(
                            target_pos_xyz=tuple(tgt_ee.tolist()),
                            target_pitch_rad=beak_pitch_des,
                            target_yaw_rad=yaw_ee,
                            beak_aperture_rad=ap,
                            frame="world_stabilized",
                            pinch_mode=True,
                        ),
                        qpos,
                        mass=mass,
                        floor_z=V3_PICKUP_FLOOR_Z,
                        ee_site=self.ee_site,
                    )
                    tgt_u6 = ik.upper_6dof.copy()
                    tgt_h_cmd, tgt_p_cmd = 0.184, 1.04

            ch, cp = self._ramp_h_pitch(tgt_h_cmd, tgt_p_cmd)
            alpha_u = 0.16 if self.phase in ("DESCEND_ALIGN", "LIFT_HOLD") else 0.22
            if self.phase == "DESCEND_ALIGN":
                step_cap: float | None = 0.025
            elif self.phase == "REACH_PINCH" and self.reach_ticks <= 42:
                step_cap = 0.014
            else:
                step_cap = None
            u6_cmd = self._ramp_upper6(tgt_u6, alpha=alpha_u, max_step=step_cap)
            cmd = make_v3_command(
                vx=0.0,
                vy=0.0,
                vyaw=0.0,
                target_com_height=ch,
                upper_6dof=u6_cmd,
                reserved_jump=cp,
                mode="stand",
            )
            return cmd, ik

        # Post-pickup: LIFT_CARRY -> LOWER_RELEASE
        z_vec = zone_xy - cargo_com[:2]
        d_zone = float(np.linalg.norm(z_vec))
        zx_b = float(z_vec[0] * fwd_xy[0] + z_vec[1] * fwd_xy[1])
        zy_b = float(-z_vec[0] * fwd_xy[1] + z_vec[1] * fwd_xy[0])
        yaw_z = float(math.atan2(zy_b, zx_b))

        if d_zone > 0.10 and self.phase != "LOWER_RELEASE":
            self.phase = "LIFT_CARRY"
            self.carry_rise_ticks += 1
            # Wait until upright (actual_pitch < 0.22 rad) before walking so carried cargo isn't shaken loose while pitched
            if actual_pitch >= 0.22:
                vx = 0.0
                vy = 0.0
                vyaw = 0.0
                carry_mode = "stand"
                alpha_carry = 0.16
                step_carry = 0.030
            else:
                if abs(yaw_z) < 0.55:
                    if abs(zx_b) > 0.025:
                        vx = math.copysign(max(0.14, min(0.34 if zx_b > 0.0 else 0.22, 1.05 * abs(zx_b))), zx_b)
                    else:
                        vx = 0.0
                else:
                    vx = 0.0
                if abs(zy_b) > 0.025:
                    vy = math.copysign(max(0.10, min(0.18, 0.95 * abs(zy_b))), zy_b)
                else:
                    vy = 0.0
                if abs(yaw_z) > 0.08:
                    vyaw = math.copysign(max(0.20, min(0.65, 1.5 * abs(yaw_z))), yaw_z)
                else:
                    vyaw = 0.0
                carry_mode = "locomotion"
                alpha_carry = 0.25
                step_carry = 0.055
            tgt_carry = (float(foot_mid_xy[0] + 0.24 * fwd_xy[0]), float(foot_mid_xy[1] + 0.24 * fwd_xy[1]), float(V3_PICKUP_FLOOR_Z + 0.56))
            ik = solve_beak_ee_ik(
                BeakEECommand(
                    target_pos_xyz=tgt_carry,
                    target_pitch_rad=0.0,
                    target_yaw_rad=cur_yaw,
                    beak_aperture_rad=self.close_aperture,
                    frame="world_stabilized",
                    payload_mass_kg=cargo_mass_kg,
                ),
                qpos,
                mass=mass,
                floor_z=V3_PICKUP_FLOOR_Z,
                ee_site=self.ee_site,
            )
            ch, cp = self._ramp_h_pitch(WBC_NOMINAL_COM_H, 0.0)
            u6_carry = self._ramp_upper6(ik.upper_6dof, alpha=alpha_carry, max_step=step_carry)
            cmd = make_v3_command(
                vx=vx,
                vy=vy,
                vyaw=vyaw,
                target_com_height=ch,
                upper_6dof=u6_carry,
                reserved_jump=cp,
                mode=carry_mode,
            )
            return cmd, ik

        self.phase = "LOWER_RELEASE"
        if cargo_clr < 0.030:
            self.release_ticks += 1
        released = self.release_ticks >= 10
        tgt_rel = (
            float(zone_xy[0]),
            float(zone_xy[1]),
            float(V3_PICKUP_FLOOR_Z + (0.28 if released else 0.035)),
        )
        ik = solve_beak_ee_ik(
            BeakEECommand(
                target_pos_xyz=tgt_rel,
                target_pitch_rad=0.0 if released else 0.30,
                target_yaw_rad=cur_yaw,
                beak_aperture_rad=self.open_aperture if self.release_ticks > 0 else self.close_aperture,
                frame="world_stabilized",
                pinch_mode=not released,
                payload_mass_kg=0.0 if released else cargo_mass_kg,
            ),
            qpos,
            mass=mass,
            floor_z=V3_PICKUP_FLOOR_Z,
            ee_site=self.ee_site,
        )
        ch, cp = self._ramp_h_pitch(
            WBC_NOMINAL_COM_H if released else ik.target_com_height,
            0.0 if released else ik.target_torso_pitch,
        )
        u6_rel = self._ramp_upper6(ik.upper_6dof, alpha=0.22, max_step=0.045)
        cmd = make_v3_command(
            vx=0.0,
            vy=0.0,
            vyaw=0.0,
            target_com_height=ch,
            upper_6dof=u6_rel,
            reserved_jump=cp,
            mode="stand",
        )
        return cmd, ik


def _compute_breakaway_assist_wrench(
    world: V3CPUCargoWorld,
    *,
    grip_site_id: int,
    head_body_id: int,
    tab_world: np.ndarray,
    dual_now: bool,
    phase: str,
    max_force_n: float = 1.5,
    max_dist_m: float = 0.045,
) -> np.ndarray | None:
    """MicroDuck-style contact-gated breakaway grip assist (<= 1.5 N, opt-in only).

    Active ONLY when live bilateral pad contact is verified AND tab is physically inside the jaw
    (and never during APPROACH, LOWER_RELEASE, or QUIET_STAND). Applies equal-and-opposite force
    between cargo and head_roll so Newton's 3rd law and full cargo gravity weight are preserved.
    """
    if (not dual_now) or phase in ("APPROACH", "LOWER_RELEASE", "QUIET_STAND"):
        return None
    grip_pos = world.data.site_xpos[grip_site_id]
    err_pos = grip_pos - tab_world
    if float(np.linalg.norm(err_pos)) > float(max_dist_m):
        return None

    jacp = np.zeros((3, world.model.nv), dtype=np.float64)
    mujoco.mj_jacSite(world.model, world.data, jacp, None, grip_site_id)
    grip_vel = jacp @ world.data.qvel

    cargo_com = world.data.xipos[world.cargo.body]
    c_v = world.data.qvel[world.cargo.dadr : world.cargo.dadr + 3]
    c_w = world.data.qvel[world.cargo.dadr + 3 : world.cargo.dadr + 6]
    tab_vel = c_v + np.cross(c_w, tab_world - cargo_com)

    f_raw = 90.0 * err_pos + 3.5 * (grip_vel - tab_vel)
    f_norm = float(np.linalg.norm(f_raw))
    if f_norm <= 1e-8:
        return None
    f_assist = f_raw * min(1.0, float(max_force_n) / f_norm)

    wrench = np.zeros((world.model.nbody, 6), dtype=np.float64)
    wrench[world.cargo.body, :3] = f_assist
    wrench[world.cargo.body, 3:6] = np.cross(tab_world - cargo_com, f_assist)
    head_com = world.data.xipos[head_body_id]
    wrench[head_body_id, :3] = -f_assist
    wrench[head_body_id, 3:6] = np.cross(grip_pos - head_com, -f_assist)
    return wrench


def _run_cargo_integration_trial(args: tuple[Any, ...]) -> dict[str, Any]:
    if len(args) == 9:
        onnx_path, kind, mass, hot, sensor_mode, trial_index, seed, max_completion_s, stand_hold_s = args
        assist_grip = False
        standoff_r = 0.455
    else:
        onnx_path, kind, mass, hot, sensor_mode, trial_index, seed, max_completion_s, stand_hold_s, assist_grip, standoff_r = args
    session = _get_ort_session(str(onnx_path))
    _verify_wbc_onnx_probe(session)

    scenario = build_v3_pickup_scenario(kind, mass, hot, trial_index, seed=seed)
    pose = scenario["pose"]
    placement_xy = np.asarray(scenario["placement_xy"], dtype=np.float64)

    world = V3CPUCargoWorld(kind=kind, mass=mass, pose=pose, hot=hot, seed=seed + trial_index)
    umap = make_v3_wbc_action_map(world.spec)
    q0 = world.model.qpos0.copy()
    q_stand = preserve_footprint(world.spec, mass, resting_center(world.spec, WBC_KNEE_BEND))
    q0[:27] = q_stand
    ryaw = float(scenario["robot_yaw_rad"])
    q0[3:7] = np.array([math.cos(0.5 * ryaw), 0.0, 0.0, math.sin(0.5 * ryaw)], dtype=np.float64)
    q0[world.spec.qpos_adr] = np.clip(
        q0[world.spec.qpos_adr] + scenario["joint_jitter"],
        world.spec.command_ranges[:, 0] + 1e-4,
        world.spec.command_ranges[:, 1] - 1e-4,
    )
    q0[world.spec.qpos_adr[V3_BEAK_AXIS]] = 0.0
    world.reset(qpos=q0)

    grader = PickupGrader(world, placement_xy=tuple(placement_xy.tolist()))
    planner = WbcCargoPlanner(kind, standoff_r=float(standoff_r), ee_site="grip")
    tab_off = np.asarray(TAB_LOCAL_OFFSETS[KINDS.index(kind)], dtype=np.float64)
    cargo_mass_kg = float(world.cargo.weight / 9.81)
    grip_site_id = int(world.model.site("grip").id)
    beak_tip_site_id = int(world.model.site("beak_tip").id)
    head_body_id = int(world.model.body("head_roll").id)

    qadr_t = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr_t = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    neut_t = torch.as_tensor(world.spec.neutral, dtype=torch.float32)

    last_target = umap.center.detach().cpu().numpy().astype(np.float32)
    prev_encoded = umap.encode(torch.from_numpy(last_target)).numpy()
    fc = np.array([1.0, 1.0], dtype=np.float32)
    phase = 0.0
    history: np.ndarray | None = None
    extero_valid = 1.0 if sensor_mode == "perceptive" else 0.0

    max_ticks = int(round((float(max_completion_s) + float(stand_hold_s) + 1.5) / V3_POLICY_DT))
    hold_ticks_target = int(round(float(stand_hold_s) / V3_POLICY_DT))
    picked_up = False
    place_done = False
    stand_hold_ticks = 0
    stand_beak_vals: list[float] = []
    stand_up_vals: list[float] = []

    max_rom = 0.0
    min_sp = 0.0
    max_hb_streak = 0
    hb_streak = 0
    max_delta = 0.0
    max_power = 0.0
    max_thermal = 0.0
    max_beak_quiet = 0.0
    fell = False
    nonfinite = False
    last_out: dict[str, Any] | None = None

    for tick in range(max_ticks):
        torso_rot = world.data.xmat[world.torso_id].reshape(3, 3) if last_out is None else last_out["torso_rot"]
        torso_com = world.data.subtree_com[world.torso_id] if last_out is None else last_out["torso_com"]
        foot_pos = (
            np.stack([world.data.xipos[b] for b in world.feet_ids], axis=0)
            if last_out is None
            else last_out["foot_pos"]
        )
        beak_tip = world.data.site_xpos[beak_tip_site_id]
        grip_pos = world.data.site_xpos[grip_site_id]
        cargo_com = world.data.xipos[world.cargo.body] if last_out is None else last_out["cargo_com"]
        cargo_pos = world.data.xpos[world.cargo.body] if last_out is None else last_out["cargo_pos"]
        cargo_rot = world.data.xmat[world.cargo.body].reshape(3, 3) if last_out is None else last_out["cargo_rot"]
        cargo_clr = float(world.cargo.clearance(world.model, world.data)) if last_out is None else float(last_out["cargo_clearance"])
        tab_world = cargo_pos + cargo_rot @ tab_off
        live_dual = bool(grader.did_dual)

        cmd_np, _ = planner.step(
            qpos=world.data.qpos,
            torso_rot=torso_rot,
            torso_com=torso_com,
            foot_mid_xy=foot_pos[:, :2].mean(axis=0),
            beak_tip_world=beak_tip,
            grip_world=grip_pos,
            cargo_com=cargo_com,
            tab_world=tab_world,
            cargo_clr=cargo_clr,
            cargo_mass_kg=cargo_mass_kg,
            zone_xy=placement_xy,
            dual_now=live_dual,
            picked_up=picked_up,
            place_done=place_done,
            mass=mass,
        )

        in_loco = float(cmd_np[12]) > 0.5
        if in_loco:
            clk = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            phase = (phase + math.tau * WBC_PHASE_HZ * V3_POLICY_DT) % math.tau
        else:
            clk = np.array(V3_NON_CYCLIC_CLOCK, dtype=np.float32)

        qpos_t = torch.from_numpy(world.data.qpos[:27].astype(np.float32))
        qvel_t = torch.from_numpy(world.data.qvel[:26].astype(np.float32))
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

        scan = world.query_height_scan(extero_valid=extero_valid)
        obs = make_v3_observation(
            torch.from_numpy(history).unsqueeze(0),
            torch.from_numpy(cmd_np).unsqueeze(0),
            extero_valid=extero_valid,
            height_scan=torch.from_numpy(scan).unsqueeze(0),
        ).numpy()
        targets = session.run(["targets"], {"obs": obs})[0][0].astype(np.float32)

        max_delta = max(max_delta, float(np.max(np.abs(targets - last_target))))
        last_target = targets.copy()
        prev_encoded = umap.encode(torch.from_numpy(targets)).numpy()
        if cmd_np[V3_BEAK_CMD_IDX] == 0.0:
            max_beak_quiet = max(max_beak_quiet, abs(float(targets[V3_BEAK_AXIS])))

        assist_wrench = (
            _compute_breakaway_assist_wrench(
                world,
                grip_site_id=grip_site_id,
                head_body_id=head_body_id,
                tab_world=tab_world,
                dual_now=live_dual,
                phase=planner.phase,
            )
            if assist_grip
            else None
        )
        out = world.step(targets, wrench=assist_wrench, observer=lambda _w, pre, rec: grader(_w, pre, rec))
        last_out = out
        if not np.isfinite(out["qpos"]).all() or not np.isfinite(out["qvel"]).all():
            nonfinite = True
            break

        fc = out["foot_contact"]
        up_z = float(out["torso_rot"][2, 2])
        max_rom = max(max_rom, float(out["rom_excess_all18"]))
        min_sp = min(min_sp, float(out["self_penetration_min_m"]))
        max_power = max(max_power, float(out["positive_power_w"]))
        max_thermal = max(max_thermal, float(out["max_thermal"]))
        for hb_v in out["head_beak_substeps_n"]:
            if hb_v >= 5.0:
                hb_streak += 1
                max_hb_streak = max(max_hb_streak, hb_streak)
            else:
                hb_streak = 0

        if grader.pickup_at is not None:
            picked_up = True
        if grader.place_at is not None and not place_done:
            place_done = True

        if up_z < 0.42:
            fell = True
            break
        if place_done:
            stand_hold_ticks += 1
            stand_beak_vals.append(abs(float(out["qpos"][world.spec.qpos_adr[V3_BEAK_AXIS]])))
            stand_up_vals.append(up_z)
            if stand_hold_ticks >= hold_ticks_target:
                break
        elif (tick + 1) * V3_POLICY_DT >= float(max_completion_s) + 1.0:
            break

    grade = grader.result()
    pickup_at = grade.get("pickup_at")
    place_at = grade.get("place_at")
    completed_under_limit = bool(
        pickup_at is not None and place_at is not None and float(place_at) <= float(max_completion_s)
    )
    final_zone_dist = float(np.linalg.norm(world.data.xipos[world.cargo.body, :2] - placement_xy))
    quiet_stand_ok = bool(
        place_done
        and stand_hold_ticks >= hold_ticks_target
        and (not stand_up_vals or min(stand_up_vals) >= 0.88)
        and (not stand_beak_vals or max(stand_beak_vals) <= 0.025)
        and final_zone_dist <= 0.065
    )
    no_forbidden_ground = not bool(grade.get("forbidden_ground_geoms"))
    hb_ok = max_hb_streak < 5
    beak_ok = max_beak_quiet == 0.0
    sp_ok = min_sp >= -1e-6
    rom_ok = max_rom <= 0.001
    smooth_ok = max_delta <= 0.15 + 1e-5
    power_ok = max_power <= 750.0 + 1e-3
    thermal_ok = max_thermal < 0.85

    functional_pass = bool((not fell) and (not nonfinite) and completed_under_limit and quiet_stand_ok and hb_ok and beak_ok)
    strict_pass = bool(functional_pass and no_forbidden_ground and rom_ok and sp_ok and smooth_ok and power_ok and thermal_ok)

    return {
        "id": scenario["id"],
        "kind": kind,
        "mass": mass,
        "hot": bool(hot),
        "sensor_mode": sensor_mode,
        "assist_grip": bool(assist_grip),
        "standoff_r": float(standoff_r),
        "trial_index": int(trial_index),
        "pickup_at_s": pickup_at,
        "place_at_s": place_at,
        "final_zone_dist_m": final_zone_dist,
        "fell": fell,
        "nonfinite": nonfinite,
        "forbidden_ground": not no_forbidden_ground,
        "beak_quiet_ok": beak_ok,
        "rom_ok": rom_ok,
        "sp_ok": sp_ok,
        "hb_ok": hb_ok,
        "smooth_ok": smooth_ok,
        "power_ok": power_ok,
        "thermal_ok": thermal_ok,
        "functional_pass": functional_pass,
        "strict_pass": strict_pass,
    }


def evaluate_wbc_cargo_integration(
    onnx_path: Path | str,
    *,
    out_json: Path | str | None = None,
    kinds: Sequence[str] = KINDS,
    masses: Sequence[str] = ("light", "heavy"),
    thermals: Sequence[bool] = (False, True),
    sensor_modes: Sequence[str] = ("perceptive", "blind"),
    trials_per_cell: int = 1,
    seed: int = 9001,
    workers: int = 1,
    max_completion_s: float = 15.0,
    stand_hold_s: float = 3.0,
    assist_grip: bool = False,
    standoff_r: float = 0.455,
) -> dict[str, Any]:
    """Run Suite B (24-trial 3-Cargo Integration: WbcCargoPlanner -> HiWET IK -> WBC ONNX)."""
    onnx_p = Path(onnx_path)
    jobs: list[tuple[Any, ...]] = []
    for k in kinds:
        for m in masses:
            for h in thermals:
                for sm in sensor_modes:
                    for ti in range(int(trials_per_cell)):
                        jobs.append(
                            (
                                str(onnx_p),
                                k,
                                m,
                                bool(h),
                                sm,
                                ti,
                                int(seed),
                                float(max_completion_s),
                                float(stand_hold_s),
                                bool(assist_grip),
                                float(standoff_r),
                            )
                        )

    if int(workers) > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs))) as pool:
            rows = list(pool.map(_run_cargo_integration_trial, jobs))
    else:
        rows = [_run_cargo_integration_trial(j) for j in jobs]

    n = max(1, len(rows))
    by_kind: dict[str, Any] = {}
    for k in kinds:
        kr = [r for r in rows if r["kind"] == k]
        kn = max(1, len(kr))
        by_kind[k] = {
            "trials": len(kr),
            "pickup_rate": sum(1 for r in kr if r["pickup_at_s"] is not None) / kn,
            "place_rate": sum(1 for r in kr if r["place_at_s"] is not None) / kn,
            "functional_pass_rate": sum(1 for r in kr if r["functional_pass"]) / kn,
            "strict_pass_rate": sum(1 for r in kr if r["strict_pass"]) / kn,
        }

    summary = {
        "suite": "wbc_cargo_integration_B",
        "onnx": str(onnx_p),
        "assist_grip": bool(assist_grip),
        "standoff_r": float(standoff_r),
        "total_trials": len(rows),
        "overall": {
            "pickup_rate": sum(1 for r in rows if r["pickup_at_s"] is not None) / n,
            "place_rate": sum(1 for r in rows if r["place_at_s"] is not None) / n,
            "functional_pass_rate": sum(1 for r in rows if r["functional_pass"]) / n,
            "strict_pass_rate": sum(1 for r in rows if r["strict_pass"]) / n,
            "forbidden_ground_rate": sum(1 for r in rows if r["forbidden_ground"]) / n,
            "beak_quiet_rate": sum(1 for r in rows if r["beak_quiet_ok"]) / n,
            "fall_rate": sum(1 for r in rows if r["fell"]) / n,
        },
        "by_kind": by_kind,
        "trials": rows,
    }
    if out_json is not None:
        write_json(Path(out_json), summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--suite", choices=("balance", "cargo", "both"), default="both")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--assist-grip", action="store_true", help="Opt-in MicroDuck-style 1.5 N contact-gated breakaway grip assist (default False)")
    ap.add_argument("--standoff-r", type=float, default=0.455)
    args = ap.parse_args(argv)

    out: dict[str, Any] = {}
    if args.suite in ("balance", "both"):
        out["suite_a_balance"] = evaluate_wbc_balance_suite(
            args.onnx,
            out_json=args.out_json if args.suite == "balance" else None,
            seed=args.seed,
            workers=args.workers,
            render_videos=args.render_videos,
        )
    if args.suite in ("cargo", "both"):
        out["suite_b_cargo"] = evaluate_wbc_cargo_integration(
            args.onnx,
            out_json=args.out_json if args.suite == "cargo" else None,
            seed=args.seed,
            workers=args.workers,
            assist_grip=bool(args.assist_grip),
            standoff_r=float(args.standoff_r),
        )
    if args.suite == "both" and args.out_json is not None:
        write_json(args.out_json, out)
    print(json.dumps({k: v.get("overall") for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
