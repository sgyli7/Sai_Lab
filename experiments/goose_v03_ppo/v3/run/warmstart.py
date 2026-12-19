"""Single-pass CPU BC distillation from V2 certified `locomotion_run.onnx` (235/240 = 97.9%) into V3 `run_v3`."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
from tensordict import TensorDict
import torch
import torch.nn.functional as F

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import load_model, spec_for, write_json
from ...policy import COMMAND_DIM as V2_COMMAND_DIM, COMMAND_NAMES as V2_COMMAND_NAMES, MODES as V2_MODES
from ..abi import (
    V3_BEAK_AXIS,
    V3_COMMAND_NAMES,
    V3_COMMAND_SLICE,
    V3_EXTERO_AND_SCAN_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_N_JOINTS,
    V3_NON_CYCLIC_CLOCK,
    V3_OBS_DIM,
    V3_POLICY_DT,
    V3_PREV_ACTION_SLICE,
    V3_PROPRIO_DIM,
    V3_UNIFIED_SCALE,
    V3UnifiedTargets,
    export_v3_onnx,
    make_v3_command,
    mirror_v3_actions,
    v3_artifacts_root,
    v3_proprio_frame,
)
from ..common.ppo_v3 import V3_CMD_SCALED_CLAMP, V3_PPO_ARCHS, V3PerceptiveConvActor
from ..runtime.dual_runner import local_floor_height_cpu
from ..terrain_arena import FLOOR_Z_BASE, V3CPUTerrainWorld
from .task import (
    RUN_ACTION_GAIN,
    RUN_KNEE_BEND,
    RUN_NOMINAL_COM_H,
    RUN_PHASE_HZ,
    RUN_SPEED_LEVELS,
    RUN_TILE_SAFE_BOUNDS,
    mirror_run_actor_obs,
)

_TEACHER_REL = Path("Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/run/iter32_24v_final_cpu/locomotion_run.onnx")
_V2_STAND_IDX = V2_MODES.index("stand")
_V2_VEL_IDX = V2_MODES.index("velocity")
_V2_VX_IDX = V2_COMMAND_NAMES.index("body_vx")
_V2_WZ_IDX = V2_COMMAND_NAMES.index("body_yaw_rate")

_DEFAULT_RUN_DEMO_TILES: tuple[str, ...] = (
    "open_rough_flat",
    "flat",
    "flat_micro",
    "friction_compliance",
)

_WORKER_TEACHER: ort.InferenceSession | None = None
_WORKER_TEACHER_PATH: str | None = None
_WORKER_WORLDS: dict[tuple[str, str], V3CPUTerrainWorld] = {}


def default_v2_run_teacher_onnx() -> Path:
    """Resolve read-only frozen V2 certified `locomotion_run.onnx` across Win11 / WSL2 workspaces."""
    repo_root = Path(__file__).resolve().parents[4]
    for root in (repo_root, Path.home() / "Projects/Sai_Lab", Path("/mnt/s/Works/Sai_Labs")):
        cand = root / _TEACHER_REL
        if cand.is_file():
            return cand
    return repo_root / _TEACHER_REL


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_worker_teacher(path_str: str) -> ort.InferenceSession:
    global _WORKER_TEACHER, _WORKER_TEACHER_PATH
    if _WORKER_TEACHER is None or _WORKER_TEACHER_PATH != path_str:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _WORKER_TEACHER = ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])
        _WORKER_TEACHER_PATH = path_str
    return _WORKER_TEACHER


def _get_worker_world(mass: str, tile_id: str, seed: int = 17) -> V3CPUTerrainWorld:
    key = (mass, tile_id)
    w = _WORKER_WORLDS.get(key)
    if w is None:
        w = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, arena=False, seed=int(seed))
        _WORKER_WORLDS[key] = w
    return w


def _v2_run_command(mode: str, vx: float = 0.0, vyaw: float = 0.0) -> np.ndarray:
    cmd = np.zeros(V2_COMMAND_DIM, dtype=np.float32)
    if mode == "stand":
        cmd[_V2_STAND_IDX] = 1.0
    else:
        cmd[_V2_VEL_IDX] = 1.0
        cmd[_V2_VX_IDX] = float(vx)
        cmd[_V2_WZ_IDX] = float(vyaw)
    return cmd


def _sample_run_rollout_specs(
    n_episodes: int,
    *,
    seed: int = 17,
    tiles: Sequence[str] = _DEFAULT_RUN_DEMO_TILES,
    masses: Sequence[str] = ("light", "heavy"),
) -> list[dict[str, Any]]:
    """Sample diverse dynamic SLIP run + ramp + turning + STOP_BRAKE episodes across open/flat/micro/friction."""
    rng = np.random.default_rng(int(seed))
    specs: list[dict[str, Any]] = []
    # Give open_rough_flat and flat highest weight because their long runways sustain 0.70..1.00 m/s + stop-brake cleanly
    tile_cycle = list(tiles)
    if set(tiles) == set(_DEFAULT_RUN_DEMO_TILES):
        tile_cycle = ["open_rough_flat", "open_rough_flat", "flat", "open_rough_flat", "flat_micro", "friction_compliance"]

    speed_pool = (0.55, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
    for ep in range(int(n_episodes)):
        tile_id = str(tile_cycle[ep % len(tile_cycle)])
        mass = str(masses[(ep // len(tile_cycle)) % len(masses)])
        if tile_id == "open_rough_flat":
            sx = float(rng.uniform(-7.5, -2.5))
            sy = float(rng.uniform(-5.0, 5.0))
            syaw = float(rng.uniform(-0.30, 0.30))
        elif tile_id == "flat":
            sx = float(rng.uniform(-2.3, -1.7))
            sy = float(rng.uniform(-0.6, 0.6))
            syaw = float(rng.uniform(-0.12, 0.12))
        elif tile_id == "flat_micro":
            sx = float(rng.uniform(-0.60, -0.35))
            sy = float(rng.uniform(-0.35, 0.35))
            syaw = float(rng.uniform(-0.10, 0.10))
        else:  # friction_compliance or fallback
            sx = float(rng.uniform(-0.55, -0.25))
            sy = float(rng.uniform(-0.35, 0.35))
            syaw = float(rng.uniform(-0.10, 0.10))

        pattern = ep % 6
        spd = float(speed_pool[(ep // 2) % len(speed_pool)])
        if tile_id in ("flat_micro", "friction_compliance"):
            spd = min(spd, 0.85)
        vyaw_turn = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.25))

        if pattern in (0, 1):
            # Direct dynamic run -> full 3.0s controlled STOP_BRAKE
            run_ticks = 210 if tile_id == "open_rough_flat" else (140 if tile_id == "flat" else 90)
            segments = [
                {"mode": "locomotion", "vx": spd, "vyaw": 0.0, "len": run_ticks},
                {"mode": "stand", "vx": 0.0, "vyaw": 0.0, "len": 150},
            ]
        elif pattern == 2:
            # 0.40 m/s ramp -> dynamic run -> STOP_BRAKE
            run_ticks = 190 if tile_id == "open_rough_flat" else (120 if tile_id == "flat" else 80)
            segments = [
                {"mode": "locomotion", "vx": 0.40, "vyaw": 0.0, "len": 65},
                {"mode": "locomotion", "vx": spd, "vyaw": 0.0, "len": run_ticks},
                {"mode": "stand", "vx": 0.0, "vyaw": 0.0, "len": 130},
            ]
        elif pattern == 3:
            # Curved run with vyaw in [-0.25, +0.25] -> straight -> STOP_BRAKE
            seg_ticks = 110 if tile_id == "open_rough_flat" else 70
            segments = [
                {"mode": "locomotion", "vx": min(spd, 0.85), "vyaw": vyaw_turn, "len": seg_ticks},
                {"mode": "locomotion", "vx": min(spd, 0.85), "vyaw": -vyaw_turn, "len": seg_ticks},
                {"mode": "stand", "vx": 0.0, "vyaw": 0.0, "len": 120},
            ]
        elif pattern == 4:
            # Multi-speed run (0.70 -> 0.85 -> 0.95) -> STOP_BRAKE
            seg_t = 95 if tile_id == "open_rough_flat" else 55
            segments = [
                {"mode": "locomotion", "vx": 0.70, "vyaw": 0.0, "len": seg_t},
                {"mode": "locomotion", "vx": 0.85, "vyaw": 0.0, "len": seg_t},
                {"mode": "locomotion", "vx": 0.95 if tile_id == "open_rough_flat" else 0.80, "vyaw": 0.0, "len": seg_t},
                {"mode": "stand", "vx": 0.0, "vyaw": 0.0, "len": 140},
            ]
        else:
            # Pure stand / launch-brake cycle
            segments = [
                {"mode": "stand", "vx": 0.0, "vyaw": 0.0, "len": 60},
                {"mode": "locomotion", "vx": 0.80, "vyaw": 0.0, "len": 150 if tile_id == "open_rough_flat" else 90},
                {"mode": "stand", "vx": 0.0, "vyaw": 0.0, "len": 150},
            ]

        specs.append(
            {
                "tile_id": tile_id,
                "mass": mass,
                "spawn_xy": [sx, sy],
                "yaw": syaw,
                "use_flex": bool(ep % 4 != 0),  # 75% flex_stand (0.30), 25% neutral stand
                "phase0": 0.0 if (ep % 3 == 0) else (math.pi if (ep % 3 == 1) else float(rng.uniform(0.0, math.tau))),
                "segments": segments,
            }
        )
    return specs


def _rollout_run_teacher_batch(
    job: tuple[str, list[dict[str, Any]], float, float, float, float],
) -> list[dict[str, Any]]:
    teacher_path, specs, action_gain, knee_bend, phase_hz, max_delta_rad = job
    sess = _get_worker_teacher(teacher_path)
    in_name = sess.get_inputs()[0].name
    umap_cache: dict[str, V3UnifiedTargets] = {}

    kept: list[dict[str, Any]] = []
    for sp in specs:
        mass = str(sp["mass"])
        tile_id = str(sp["tile_id"])
        w = _get_worker_world(mass, tile_id)
        umap = umap_cache.get(mass)
        if umap is None:
            umap = V3UnifiedTargets(
                w.spec,
                action_gain=float(action_gain),
                knee_bend=float(knee_bend),
                scale=V3_UNIFIED_SCALE,
            )
            umap_cache[mass] = umap

        s = w.spec
        if sp["use_flex"]:
            q_init = preserve_footprint(s, mass, resting_center(s, float(knee_bend)))
            start_tgt = resting_center(s, float(knee_bend)).astype(np.float32)
        else:
            q_init = np.asarray(s.stand, dtype=np.float64).copy()
            start_tgt = s.neutral.astype(np.float32).copy()
        q_init[0] = float(sp["spawn_xy"][0])
        q_init[1] = float(sp["spawn_xy"][1])
        q_init[2] = float(q_init[2]) + FLOOR_Z_BASE + 0.002
        yaw0 = float(sp["yaw"])
        q_init[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        w.reset(tile_id=tile_id, qpos=q_init, qvel=np.zeros(w.model.nv, dtype=np.float64))

        lo = s.command_ranges[:, 0].astype(np.float32)
        hi = s.command_ranges[:, 1].astype(np.float32)
        hard_lo = s.hard_ranges[:, 0].astype(np.float32)
        hard_hi = s.hard_ranges[:, 1].astype(np.float32)
        eff_lo = np.maximum(lo, hard_lo)
        eff_hi = np.minimum(hi, hard_hi)
        neu = s.neutral.astype(np.float32)
        qadr_t = torch.as_tensor(s.qpos_adr, dtype=torch.long)
        vadr_t = torch.as_tensor(s.qvel_adr, dtype=torch.long)
        neut_t = torch.from_numpy(neu)
        center_np = umap.center.detach().cpu().numpy().astype(np.float32)
        scale_np = umap.scale.detach().cpu().numpy().astype(np.float32)

        off0 = start_tgt - neu
        span0 = np.maximum(np.where(off0 < 0.0, neu - lo, hi - neu), 1e-8)
        v2_prev = np.clip(off0 / span0, -1.0, 1.0).astype(np.float32)
        v3_prev = umap.encode(torch.from_numpy(start_tgt)).numpy().astype(np.float32)
        last_tgt = start_tgt.copy()
        fc = np.ones(2, dtype=np.float32)
        v2_hist: np.ndarray | None = None
        v3_hist: np.ndarray | None = None
        phase = float(sp["phase0"]) % math.tau

        min_x, max_x, min_y, max_y = RUN_TILE_SAFE_BOUNDS.get(tile_id, (-2.6, 2.6, -2.6, 2.6))
        # Leave margin before edge so running stops cleanly instead of stepping into void
        margin = 0.55 if tile_id != "open_rough_flat" else 0.80
        hist_list: list[np.ndarray] = []
        cmd_list: list[np.ndarray] = []
        scan_list: list[np.ndarray] = []
        tgt_list: list[np.ndarray] = []
        fell = False
        flight_ticks = 0

        for seg in sp["segments"]:
            mode_str = str(seg["mode"])
            vx_c = float(seg["vx"])
            vyaw_c = float(seg["vyaw"])
            for _ in range(int(seg["len"])):
                clean_scan = w.query_height_scan(extero_valid=1.0).astype(np.float32)
                floor_z = local_floor_height_cpu(w, clean_scan)

                # V2 run teacher ALWAYS uses cyclic 1.85 Hz clock (even during stop-brake);
                # V3 student matches eval.py / task.py / dual_runner.py: cyclic 1.85 Hz during locomotion AND
                # DECEL_CATCH braking while speed_xy > 0.15 m/s, switching to V3_NON_CYCLIC_CLOCK (0, 1) once settled!
                v2_clk = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
                speed_xy_now = float(np.linalg.norm(w.data.qvel[:2]))
                v3_clk = (
                    v2_clk
                    if (mode_str == "locomotion" or speed_xy_now > 0.15)
                    else np.asarray(V3_NON_CYCLIC_CLOCK, dtype=np.float32)
                )
                phase = (phase + math.tau * float(phase_hz) * V3_POLICY_DT) % math.tau

                d = w.data
                qw, qx, qy, qz = d.qpos[3:7].astype(np.float32)
                grav = np.array(
                    [2.0 * (qw * qy - qx * qz), -2.0 * (qw * qx + qy * qz), 2.0 * (qx * qx + qy * qy) - 1.0],
                    dtype=np.float32,
                )
                ang = d.qvel[3:6].astype(np.float32)
                qj_rel = d.qpos[s.qpos_adr].astype(np.float32) - neu
                qd_f = d.qvel[s.qvel_adr].astype(np.float32)

                v2_frame = np.concatenate((grav, ang, qj_rel, qd_f, v2_prev))
                v2_hist = np.tile(v2_frame, (4, 1)) if v2_hist is None else np.vstack((v2_hist[1:], v2_frame))
                v2_cmd = _v2_run_command(mode_str, vx=vx_c, vyaw=vyaw_c)
                v2_obs = np.concatenate((v2_hist.ravel(), v2_cmd, v2_clk))[None, :].astype(np.float32)

                v3_frame = v3_proprio_frame(
                    torch.from_numpy(d.qpos.astype(np.float32)),
                    torch.from_numpy(d.qvel.astype(np.float32)),
                    torch.from_numpy(v3_prev),
                    qadr_t,
                    vadr_t,
                    neut_t,
                    gait_clock=torch.from_numpy(v3_clk),
                    foot_contact=torch.from_numpy(fc),
                ).numpy().astype(np.float32)
                v3_hist = np.tile(v3_frame, (V3_HISTORY, 1)) if v3_hist is None else np.vstack((v3_hist[1:], v3_frame))
                v3_cmd = make_v3_command(
                    vx=vx_c if mode_str == "locomotion" else 0.0,
                    vy=0.0,
                    vyaw=vyaw_c if mode_str == "locomotion" else 0.0,
                    target_com_height=RUN_NOMINAL_COM_H,
                    upper_6dof=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    mode=mode_str,
                )

                raw_tgt = sess.run(None, {in_name: v2_obs})[0][0].astype(np.float32)
                tgt = np.clip(raw_tgt, eff_lo, eff_hi)
                tgt[V3_BEAK_AXIS] = 0.0
                if not np.isfinite(tgt).all():
                    fell = True
                    break

                # Enforce V3 0.15 rad/tick smoothness envelope + exact V3UnifiedTargets feasibility
                if max_delta_rad > 0.0:
                    tgt = last_tgt + np.clip(tgt - last_tgt, -float(max_delta_rad), float(max_delta_rad))
                tgt = np.clip(tgt, eff_lo, eff_hi)
                tgt[V3_BEAK_AXIS] = 0.0

                prev_pos = umap.position(torch.from_numpy(v3_prev)).numpy().astype(np.float32)
                desired = prev_pos + (tgt - prev_pos) / float(action_gain)
                raw_v3 = np.clip((desired - center_np) / scale_np, -0.98, 0.98).astype(np.float32)
                raw_v3[V3_BEAK_AXIS] = 0.0
                des_clamped = np.clip(center_np + scale_np * raw_v3, eff_lo, eff_hi)
                applied = np.clip(prev_pos + float(action_gain) * (des_clamped - prev_pos), eff_lo, eff_hi).astype(np.float32)
                applied[V3_BEAK_AXIS] = 0.0

                hist_list.append(v3_hist.ravel().copy())
                cmd_list.append(v3_cmd.copy())
                scan_list.append(clean_scan.copy())
                tgt_list.append(applied.copy())

                out = w.step(applied)
                if not np.isfinite(out["qpos"]).all() or not np.isfinite(out["qvel"]).all():
                    fell = True
                    break

                if float(out["foot_load"].max()) <= 0.5 and float(out["foot_normal"].max()) <= 0.5:
                    flight_ticks += 1

                last_tgt = applied.copy()
                off = applied - neu
                span = np.maximum(np.where(off < 0.0, neu - lo, hi - neu), 1e-8)
                v2_prev = np.clip(off / span, -1.0, 1.0).astype(np.float32)
                v3_prev = umap.encode(torch.from_numpy(applied)).numpy().astype(np.float32)
                fc = out["foot_contact"].astype(np.float32)

                up_z = float(out["torso_rot"][2, 2])
                com_h = float(out["torso_com"][2]) - floor_z
                cxy = out["torso_com"][:2]
                if up_z < 0.72 or com_h < 0.19 or float(out["qpos"][2]) < -0.35:
                    fell = True
                    break
                if (
                    cxy[0] < min_x + margin
                    or cxy[0] > max_x - margin
                    or cxy[1] < min_y + margin
                    or cxy[1] > max_y - margin
                ):
                    break
            if fell:
                break

        if fell and len(tgt_list) > 35:
            hist_list = hist_list[:-25]
            cmd_list = cmd_list[:-25]
            scan_list = scan_list[:-25]
            tgt_list = tgt_list[:-25]
        elif fell:
            continue

        if len(tgt_list) < 35:
            continue
        kept.append(
            {
                "tile_id": tile_id,
                "mass": mass,
                "fell": bool(fell),
                "ticks": len(tgt_list),
                "flight_ticks": int(flight_ticks),
                "hist": np.stack(hist_list, axis=0),
                "cmd": np.stack(cmd_list, axis=0),
                "scan": np.stack(scan_list, axis=0),
                "tgt": np.stack(tgt_list, axis=0),
            }
        )
    return kept


def collect_v3_run_teacher_demos(
    teacher_onnx: Path | str,
    out_npz: Path | str,
    *,
    n_episodes: int = 120,
    action_gain: float = RUN_ACTION_GAIN,
    knee_bend: float = RUN_KNEE_BEND,
    phase_hz: float = RUN_PHASE_HZ,
    max_delta_rad: float = 0.148,
    tiles: Sequence[str] = _DEFAULT_RUN_DEMO_TILES,
    masses: Sequence[str] = ("light", "heavy"),
    mirror_augment: bool = True,
    workers: int = 8,
    seed: int = 17,
) -> dict[str, Any]:
    """Roll out frozen V2 `locomotion_run.onnx` into V3 458-D perceptive+blind BC dataset."""
    t_path = Path(teacher_onnx).resolve()
    if not t_path.is_file():
        raise FileNotFoundError(f"Frozen V2 run teacher ONNX not found: {t_path}")

    specs = _sample_run_rollout_specs(n_episodes, seed=int(seed), tiles=tiles, masses=masses)
    w_count = max(1, min(int(workers), len(specs)))
    chunks = [specs[i::w_count] for i in range(w_count)]
    jobs = [
        (str(t_path), ch, float(action_gain), float(knee_bend), float(phase_hz), float(max_delta_rad))
        for ch in chunks
        if ch
    ]
    if w_count > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=w_count) as ex:
            kept_lists = list(ex.map(_rollout_run_teacher_batch, jobs))
    else:
        kept_lists = [_rollout_run_teacher_batch(j) for j in jobs]
    kept = [row for sub in kept_lists for row in sub]
    if not kept:
        raise RuntimeError(f"No valid run demonstrations collected from {t_path}")

    rng = np.random.default_rng(int(seed) + 709)
    obs_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    for row in kept:
        hist_f, cmd_f, scan_c, tgt_f = row["hist"], row["cmd"], row["scan"], row["tgt"]
        m = tgt_f.shape[0]
        ones = np.ones((m, 1), dtype=np.float32)
        zeros = np.zeros((m, 1), dtype=np.float32)
        noisy_scan = np.clip(scan_c + rng.normal(0.0, 0.015, scan_c.shape), -1.0, 0.6).astype(np.float32)
        zero_scan = np.zeros_like(scan_c, dtype=np.float32)
        obs_parts.append(np.concatenate((hist_f, cmd_f, ones, noisy_scan), axis=1).astype(np.float32))
        obs_parts.append(np.concatenate((hist_f, cmd_f, zeros, zero_scan), axis=1).astype(np.float32))
        tgt_parts.extend((tgt_f, tgt_f))

    obs_arr = np.concatenate(obs_parts, axis=0).astype(np.float32)
    tgt_arr = np.concatenate(tgt_parts, axis=0).astype(np.float32)

    if mirror_augment:
        obs_m = mirror_run_actor_obs(torch.from_numpy(obs_arr)).numpy().astype(np.float32)
        tgt_m = mirror_v3_actions(torch.from_numpy(tgt_arr)).numpy().astype(np.float32)
        tgt_m[:, V3_BEAK_AXIS] = 0.0
        obs_arr = np.concatenate((obs_arr, obs_m), axis=0)
        tgt_arr = np.concatenate((tgt_arr, tgt_m), axis=0)

    perm = rng.permutation(obs_arr.shape[0])
    obs_arr = obs_arr[perm]
    tgt_arr = tgt_arr[perm]

    dest = Path(out_npz)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, obs=obs_arr, tgt=tgt_arr)

    summary = {
        "teacher_onnx": str(t_path),
        "teacher_sha256": _sha256_file(t_path),
        "requested_episodes": int(n_episodes),
        "kept_episodes": len(kept),
        "clean_no_fall_episodes": sum(1 for r in kept if not r["fell"]),
        "total_flight_ticks": sum(int(r["flight_ticks"]) for r in kept),
        "samples": int(obs_arr.shape[0]),
        "obs_dim": int(obs_arr.shape[1]),
        "action_gain": float(action_gain),
        "knee_bend": float(knee_bend),
        "phase_hz": float(phase_hz),
        "max_delta_rad": float(max_delta_rad),
        "speed_levels": list(RUN_SPEED_LEVELS),
        "mirror_augment": bool(mirror_augment),
        "dataset_npz": str(dest),
    }
    write_json(dest.with_suffix(".json"), summary)
    print("[RUN-BC-COLLECT]", json.dumps(summary, indent=2), flush=True)
    return summary


def _first_actor_linear(actor: torch.nn.Module) -> torch.nn.Linear:
    mlp = getattr(actor, "mlp", actor)
    for mod in mlp.modules():
        if isinstance(mod, torch.nn.Linear) and int(mod.in_features) == V3_OBS_DIM:
            return mod
    raise RuntimeError(f"Could not locate {V3_OBS_DIM}-D input Linear layer on actor")


def initialize_run_extero_columns(
    actor: torch.nn.Module,
    *,
    scale: float = 0.06,
    seed: int = 17,
) -> dict[str, float]:
    """Initialize actor extero columns [:, 270:458] with small Y-symmetric non-zero variance (never frozen at 0)."""
    if not (0.0 < float(scale) <= 1.0):
        raise ValueError(f"extero init scale must be in (0, 1], got {scale}")
    first = _first_actor_linear(actor)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 971)
    with torch.no_grad():
        proprio_std = float(first.weight[:, : V3_EXTERO_AND_SCAN_SLICE.start].detach().std().item())
        base_std = max(proprio_std, 1.0 / math.sqrt(float(V3_OBS_DIM)))
        target_std = float(scale) * base_std
        h_dim = int(first.weight.shape[0])
        ev_noise = torch.randn((h_dim, 1), generator=gen, dtype=first.weight.dtype) * target_std
        scan_raw = torch.randn((h_dim, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY), generator=gen, dtype=first.weight.dtype)
        scan_sym = 0.5 * (scan_raw + scan_raw.flip(-1))
        scan_sym = scan_sym * (target_std / scan_sym.std().clamp_min(1e-8))
        noise = torch.cat((ev_noise, scan_sym.reshape(h_dim, V3_HEIGHT_SCAN_DIM)), dim=1)
        first.weight[:, V3_EXTERO_AND_SCAN_SLICE].copy_(noise.to(first.weight.device))
        extero_std = float(first.weight[:, V3_EXTERO_AND_SCAN_SLICE].detach().std().item())
        extero_max = float(first.weight[:, V3_EXTERO_AND_SCAN_SLICE].detach().abs().max().item())
        scan_w = first.weight[:, V3_HEIGHT_SCAN_SLICE].detach().reshape(h_dim, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        y_sym_diff = float((scan_w - scan_w.flip(-1)).abs().max().item())
    return {
        "extero_init_scale": float(scale),
        "proprio_weight_std": proprio_std,
        "extero_weight_std": extero_std,
        "extero_weight_max_abs": extero_max,
        "extero_scan_y_sym_max_diff": y_sym_diff,
    }


def _condition_actor_normalizer(actor: Any) -> None:
    norm = getattr(actor, "obs_normalizer", None)
    if norm is None or not hasattr(norm, "_std") or not hasattr(norm, "_var"):
        return
    with torch.no_grad():
        std = norm._std
        std[..., V3_COMMAND_SLICE].clamp_(min=0.08)
        std[..., V3_EXTERO_VALID_SLICE].clamp_(min=0.45)
        std[..., V3_HEIGHT_SCAN_SLICE].clamp_(min=0.18)
        norm._var.copy_(std.square())
        if hasattr(norm, "count"):
            norm.count.clamp_(max=200_000)


def train_v3_run_bc_warmstart(
    bc_npz: Path | str,
    out_dir: Path | str,
    *,
    arch: str = "perceptive_conv2d",
    action_gain: float = RUN_ACTION_GAIN,
    knee_bend: float = RUN_KNEE_BEND,
    phase_hz: float = RUN_PHASE_HZ,
    init_std: float = 0.06,
    extero_init_scale: float = 0.06,
    epochs: int = 35,
    batch_size: int = 1024,
    lr: float = 1.2e-3,
    seed: int = 17,
    device: str = "cpu",
) -> dict[str, Any]:
    """Single-pass supervised BC fit of V3 458-D actor (perceptive_conv2d or mlp) to V2 certified SLIP running demos."""
    from rsl_rl.models import MLPModel

    arch_str = str(arch)
    if arch_str not in V3_PPO_ARCHS:
        raise ValueError(f"Unknown V3 run warmstart arch {arch_str!r}; expected one of {V3_PPO_ARCHS}")
    is_conv = arch_str == "perceptive_conv2d"

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    dev = torch.device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with np.load(Path(bc_npz), allow_pickle=False) as src:
        obs_np = np.asarray(src["obs"], dtype=np.float32)
        tgt_np = np.asarray(src["tgt"], dtype=np.float32)

    obs_t = torch.from_numpy(obs_np).to(dev)
    tgt_t = torch.from_numpy(tgt_np).to(dev)
    if obs_t.shape[1] != V3_OBS_DIM or tgt_t.shape[1] != V3_N_JOINTS:
        raise ValueError(f"Expected ({V3_OBS_DIM}, {V3_N_JOINTS}) BC shapes, got {tuple(obs_t.shape)}, {tuple(tgt_t.shape)}")

    spec = spec_for("light", load_model("light"))
    tgt_map = V3UnifiedTargets(
        spec,
        action_gain=float(action_gain),
        knee_bend=float(knee_bend),
        scale=V3_UNIFIED_SCALE,
    ).to(dev)

    sample_td = TensorDict({"actor": obs_t[: min(8, obs_t.shape[0])]}, batch_size=[min(8, obs_t.shape[0])])
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": float(init_std), "std_type": "log"}
    if is_conv:
        actor: torch.nn.Module = V3PerceptiveConvActor(
            sample_td,
            {"actor": ["actor"]},
            "actor",
            V3_N_JOINTS,
            hidden_dims=[512, 384, 256],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=dist_cfg,
        ).to(dev)
    else:
        actor = MLPModel(
            sample_td,
            {"actor": ["actor"]},
            "actor",
            V3_N_JOINTS,
            hidden_dims=[512, 384, 256],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=dist_cfg,
        ).to(dev)

    actor.train()
    chunk_sz = max(1024, int(batch_size))
    with torch.no_grad():
        for start in range(0, obs_t.shape[0], chunk_sz):
            chunk = obs_t[start : start + chunk_sz]
            if is_conv:
                # V3PerceptiveConvActor normalizes ONLY proprio obs[:, :256]; commands use fixed physical scaling.
                actor.update_normalization(TensorDict({"actor": chunk}, batch_size=[chunk.shape[0]]))
            else:
                actor.obs_normalizer.update(chunk)
    if not is_conv:
        _condition_actor_normalizer(actor)
    actor.obs_normalizer.eval()

    with torch.no_grad():
        prev_pos = tgt_map.position(obs_t[..., V3_PREV_ACTION_SLICE])
        desired_t = prev_pos + (tgt_t - prev_pos) / float(action_gain)
        raw_bc = ((desired_t - tgt_map.center) / tgt_map.scale).clamp(-0.98, 0.98)
        raw_bc[:, V3_BEAK_AXIS] = 0.0

    first_linear: torch.nn.Linear | None = None
    if is_conv:
        with torch.no_grad():
            actor.extero_proj.weight.zero_()
            actor.extero_proj.bias.zero_()
        train_params = [
            p
            for n, p in actor.named_parameters()
            if not n.startswith("extero_")
            and "extero_proj" not in n
            and not n.startswith("conv_encoder")
            and not n.startswith("distribution")
        ]
    else:
        first_linear = _first_actor_linear(actor)
        with torch.no_grad():
            first_linear.weight[:, V3_EXTERO_AND_SCAN_SLICE].zero_()
        train_params = list(actor.mlp.parameters())

    # Upweight dynamic sagittal leg joints (hip_pitch, knee, ankle_pitch) for exact SLIP aerial timing
    j_weights = torch.tensor(
        [0.8, 0.8, 0.8, 0.8, 0.8, 1.5, 1.0, 1.1, 1.7, 1.8, 1.6, 1.1, 1.0, 1.1, 1.7, 1.8, 1.6, 1.1],
        dtype=torch.float32,
        device=dev,
    )
    # Upweight rare high-speed STOP_BRAKE DECEL_CATCH transitions (mode_stand + cyclic clock, ~6% of demos)
    # so running->brake handoffs match the V2 teacher as tightly as steady-state running and settled stand.
    with torch.no_grad():
        cmd_all = obs_t[:, V3_COMMAND_SLICE]
        stand_idx = V3_COMMAND_NAMES.index("mode_stand")
        loco_idx = V3_COMMAND_NAMES.index("mode_locomotion")
        last_clk = obs_t[:, V3_PROPRIO_DIM - 4 : V3_PROPRIO_DIM - 2]
        non_cyclic_ref = torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=obs_t.dtype, device=dev)
        is_non_cyclic = (last_clk - non_cyclic_ref).abs().max(dim=-1).values < 1e-4
        is_stand = cmd_all[:, stand_idx] > 0.5
        is_loco = cmd_all[:, loco_idx] > 0.5
        is_decel_catch = is_stand & (~is_non_cyclic)
        sample_w = torch.full((int(obs_t.shape[0]), 1), 0.7, dtype=torch.float32, device=dev)
        sample_w = torch.where(is_loco.unsqueeze(-1), torch.full_like(sample_w, 1.2), sample_w)
        sample_w = torch.where(is_decel_catch.unsqueeze(-1), torch.full_like(sample_w, 3.5), sample_w)
        sample_w = sample_w / sample_w.mean().clamp_min(1e-6)

    opt = torch.optim.AdamW(train_params, lr=float(lr), weight_decay=1e-5)
    n_samples = int(obs_t.shape[0])
    steps_per_ep = max(1, (n_samples + int(batch_size) - 1) // int(batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs) * steps_per_ep), eta_min=1e-5)

    for ep in range(1, int(epochs) + 1):
        perm = torch.randperm(n_samples, device=dev)
        loss_sum = 0.0
        n_b = 0
        for start in range(0, n_samples, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            ob = obs_t[idx]
            tg = tgt_t[idx]
            rw = raw_bc[idx]
            sw = sample_w[idx]
            if is_conv:
                # extero_proj is strictly zero during BC, so proprio+cmd path is bit-exact identical to full forward
                # without running redundant Conv2d passes over millions of samples on 1-thread CPU.
                with torch.no_grad():
                    proprio_norm = actor.obs_normalizer(ob[:, :V3_PROPRIO_DIM])
                    cmd_scaled = torch.clamp(
                        (ob[:, V3_COMMAND_SLICE] - actor.cmd_center) * actor.cmd_inv_scale,
                        -V3_CMD_SCALED_CLAMP,
                        V3_CMD_SCALED_CLAMP,
                    )
                    pc_in = torch.cat((proprio_norm, cmd_scaled), dim=-1)
                raw_pred = actor.mlp(actor.proprio_cmd_encoder(pc_in))
            else:
                with torch.no_grad():
                    ob_norm = actor.obs_normalizer(ob)
                raw_pred = actor.mlp(ob_norm)
            tgt_pred = tgt_map(raw_pred, ob)
            loss = (
                2.8 * (F.smooth_l1_loss(tgt_pred, tg, beta=0.015, reduction="none") * j_weights * sw).mean()
                + 0.30 * ((raw_pred - rw).square() * j_weights * sw).mean()
                + 0.05 * raw_pred[:, V3_BEAK_AXIS].square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.5)
            opt.step()
            with torch.no_grad():
                if is_conv:
                    actor.extero_proj.weight.zero_()
                    actor.extero_proj.bias.zero_()
                elif first_linear is not None:
                    first_linear.weight[:, V3_EXTERO_AND_SCAN_SLICE].zero_()
            sched.step()
            loss_sum += float(loss.item())
            n_b += 1
        if ep == 1 or ep % 5 == 0 or ep == int(epochs):
            print(
                f"[RUN-BC {ep:02d}/{int(epochs)}] arch={arch_str} loss={loss_sum / max(1, n_b):.5f} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

    if is_conv:
        with torch.no_grad():
            actor.extero_proj.weight.zero_()
            actor.extero_proj.bias.zero_()
            proprio_std = float(actor.proprio_cmd_encoder[0].weight[:, :V3_PROPRIO_DIM].detach().std().item())
        extero_stats = {
            "extero_init_scale": 0.0,
            "proprio_weight_std": proprio_std,
            "extero_weight_std": 0.0,
            "extero_weight_max_abs": 0.0,
            "extero_scan_y_sym_max_diff": 0.0,
        }
    else:
        extero_stats = initialize_run_extero_columns(actor, scale=float(extero_init_scale), seed=int(seed))

    actor.eval()
    with torch.no_grad():
        errs_perc: list[float] = []
        errs_blind: list[float] = []
        pb_diffs: list[float] = []
        beak_max = 0.0
        for start in range(0, n_samples, 4096):
            ob = obs_t[start : start + 4096]
            tg = tgt_t[start : start + 4096]
            ob_blind = ob.clone()
            ob_blind[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0
            raw_p = actor(TensorDict({"actor": ob}, batch_size=[ob.shape[0]]), stochastic_output=False)
            raw_b = actor(TensorDict({"actor": ob_blind}, batch_size=[ob.shape[0]]), stochastic_output=False)
            tgt_p = tgt_map(raw_p, ob)
            tgt_b = tgt_map(raw_b, ob_blind)
            errs_perc.append(float((tgt_p - tg).abs().mean().item()))
            errs_blind.append(float((tgt_b - tg).abs().mean().item()))
            pb_diffs.append(float((tgt_p - tgt_b).abs().max().item()))
            beak_max = max(beak_max, float(tgt_p[:, V3_BEAK_AXIS].abs().max().item()))
        mean_err_perc = float(np.mean(errs_perc))
        mean_err_blind = float(np.mean(errs_blind))
        max_pb_diff = float(max(pb_diffs))

    meta = {
        "skill": "run",
        "arch": arch_str,
        "stage": "v2_to_v3_run_bc",
        "teacher_onnx": str(_TEACHER_REL),
        "warmstart_dataset": str(bc_npz),
        "action_gain": float(action_gain),
        "knee_bend_rad": float(knee_bend),
        "phase_hz": float(phase_hz),
        "init_std": float(init_std),
        "samples": n_samples,
        "mean_abs_rad_err_perc": mean_err_perc,
        "mean_abs_rad_err_blind": mean_err_blind,
        "max_perc_vs_blind_diff_rad": max_pb_diff,
        "max_beak_abs": beak_max,
        **extero_stats,
    }
    ckpt_path = out / "init_weights.pt"
    onnx_path = out / "actor.onnx"
    receipt_path = out / "policy_v3.json"

    torch.save({"actor_state_dict": actor.state_dict(), "meta": meta}, ckpt_path)
    export_v3_onnx(
        actor,
        tgt_map,
        onnx_path,
        obs_t[: min(16, n_samples)].cpu(),
        metadata=meta,
        receipt_path=receipt_path,
        atol=1e-5,
    )

    summary = {
        "arch": arch_str,
        "ckpt_path": str(ckpt_path),
        "ckpt_bytes": ckpt_path.stat().st_size,
        "ckpt_sha256": _sha256_file(ckpt_path),
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": _sha256_file(onnx_path),
        "receipt_path": str(receipt_path),
        "receipt_bytes": receipt_path.stat().st_size,
        "receipt_sha256": _sha256_file(receipt_path),
        "action_gain": float(action_gain),
        "knee_bend_rad": float(knee_bend),
        "phase_hz": float(phase_hz),
        "samples": n_samples,
        "mean_abs_rad_err_perc": mean_err_perc,
        "mean_abs_rad_err_blind": mean_err_blind,
        "max_perc_vs_blind_diff_rad": max_pb_diff,
        "max_beak_abs": beak_max,
        **extero_stats,
    }
    write_json(out / "warmstart_summary.json", summary)
    print(
        f"[RUN-BC-DONE] err(perc/blind)={mean_err_perc:.4f}/{mean_err_blind:.4f} rad "
        f"extero_std={extero_stats['extero_weight_std']:.5f} pb_diff={max_pb_diff:.5f} -> {ckpt_path}",
        flush=True,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=V3_PPO_ARCHS, default="perceptive_conv2d")
    ap.add_argument("--teacher", type=Path, default=default_v2_run_teacher_onnx())
    ap.add_argument("--out-dir", type=Path, default=v3_artifacts_root() / "run" / "run_v3_s1_bc")
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--action-gain", type=float, default=RUN_ACTION_GAIN)
    ap.add_argument("--knee-bend", type=float, default=RUN_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=RUN_PHASE_HZ)
    ap.add_argument("--max-delta-rad", type=float, default=0.148)
    ap.add_argument("--init-std", type=float, default=0.06)
    ap.add_argument("--extero-init-scale", type=float, default=0.06)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--no-mirror", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    bc_npz = out / "bc_dataset_v3.npz"
    if not args.skip_collect or not bc_npz.is_file():
        collect_v3_run_teacher_demos(
            args.teacher,
            bc_npz,
            n_episodes=int(args.episodes),
            action_gain=float(args.action_gain),
            knee_bend=float(args.knee_bend),
            phase_hz=float(args.phase_hz),
            max_delta_rad=float(args.max_delta_rad),
            mirror_augment=not bool(args.no_mirror),
            workers=int(args.workers),
            seed=int(args.seed),
        )
    res = train_v3_run_bc_warmstart(
        bc_npz,
        out,
        arch=str(args.arch),
        action_gain=float(args.action_gain),
        knee_bend=float(args.knee_bend),
        phase_hz=float(args.phase_hz),
        init_std=float(args.init_std),
        extero_init_scale=float(args.extero_init_scale),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        seed=int(args.seed),
        device=str(args.device),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
