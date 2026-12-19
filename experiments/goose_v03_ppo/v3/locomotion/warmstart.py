"""V2-to-V3 Locomotion stately big-stride BC warmstart & optional CPU 100 Hz refinement."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import onnxruntime as ort
from tensordict import TensorDict
import torch
import torch.nn.functional as F

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import load_model, spec_for, write_json
from ...policy import COMMAND_DIM as V2_COMMAND_DIM, COMMAND_NAMES as V2_COMMAND_NAMES, MODES as V2_MODES
from ...qualification import UPPER_AMPLITUDE
from ..abi import (
    V3_BEAK_AXIS,
    V3_COMMAND_SLICE,
    V3_EXTERO_AND_SCAN_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_MAX_M,
    V3_HEIGHT_SCAN_MIN_M,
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
    V3_TERRAIN_FLOOR_GROUP,
    V3_UNIFIED_SCALE,
    V3UnifiedTargets,
    export_v3_onnx,
    make_v3_command,
    make_v3_observation,
    v3_artifacts_root,
    v3_height_scan_points_world,
    v3_proprio_frame,
)
from ..common.ppo_v3 import (
    V3_PPO_ARCHS,
    V3PPOConfig,
    V3PerceptiveConvActor,
    build_v3_ppo,
    load_v3_weights,
    run_v3_ppo_loop,
)
from ..terrain_arena import (
    ARENA_GRID_COLS,
    ARENA_TILE_SPACING_M,
    ArenaLayout,
    FLOOR_Z_BASE,
    TerrainTileSpec,
    V3CPUTerrainWorld,
    V3SensorActuatorDR,
    V3SensorActuatorDRConfig,
    V3_TERRAIN_CATEGORIES,
)
from .eval import _local_floor_height_cpu
from .task import (
    LOCO_ACTION_GAIN,
    LOCO_KNEE_BEND,
    LOCO_NOMINAL_COM_H,
    LOCO_PHASE_HZ,
    TILE_SAFE_BOUNDS,
    TILE_SPAWN_SPECS,
    V3LocomotionTask,
    locomotion_symmetry_augment,
    mirror_locomotion_actor_obs,
)
from ..abi import mirror_v3_actions

_TEACHER_CANDIDATES_REL: tuple[Path, ...] = (
    Path("Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/walk/stage1_stately_v8/actor.onnx"),
    Path("Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/walk/stage1_stately_v6/actor.onnx"),
)
_OMNI_TEACHER_REL: Path = Path("Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/walk/stage1_stately_v6/actor.onnx")

_V2_STAND_IDX = V2_MODES.index("stand")
_V2_VEL_IDX = V2_MODES.index("velocity")
_V2_VX_IDX = V2_COMMAND_NAMES.index("body_vx")
_V2_VY_IDX = V2_COMMAND_NAMES.index("body_vy")
_V2_WZ_IDX = V2_COMMAND_NAMES.index("body_yaw_rate")
_V2_UPPER_START = V2_COMMAND_NAMES.index("neck_yaw")

_DEFAULT_DEMO_TILES: tuple[str, ...] = (
    "flat",
    "flat_micro",
    "open_rough_flat",
    "friction_compliance",
)
_DEFAULT_REFINE_CATS: dict[str, float] = {
    "flat_micro": 0.60,
    "slopes_multi": 0.25,
    "friction_compliance": 0.08,
    "sensor_actuator_dr": 0.07,
}

_WORKER_TEACHERS: dict[str, ort.InferenceSession] = {}
_WORKER_WORLDS: dict[tuple[str, str], V3CPUTerrainWorld] = {}


def default_teacher_onnx() -> Path:
    """Resolve read-only frozen V2 stately walk teacher ONNX across Win11 / WSL2 workspaces.

    Prefers ``stage1_stately_v8/actor.onnx`` (true 0.95 Hz stately big-stride walker,
    ``stately_step_ema=0.718, chatter=0.0``) and falls back to ``stage1_stately_v6/actor.onnx``
    if ``v8`` is not present on the current filesystem.
    """
    repo_root = Path(__file__).resolve().parents[4]
    roots = (
        repo_root,
        Path.home() / "Projects/Sai_Lab",
        Path("/mnt/s/Works/Sai_Labs"),
    )
    for rel in _TEACHER_CANDIDATES_REL:
        for root in roots:
            cand = root / rel
            if cand.is_file():
                return cand
    return repo_root / _TEACHER_CANDIDATES_REL[0]


def default_omni_teacher_onnx() -> Path | None:
    """Resolve optional frozen V2 omni-strafe/reverse/turn specialist teacher (``stage1_stately_v6/actor.onnx``)."""
    repo_root = Path(__file__).resolve().parents[4]
    for root in (repo_root, Path.home() / "Projects/Sai_Lab", Path("/mnt/s/Works/Sai_Labs")):
        cand = root / _OMNI_TEACHER_REL
        if cand.is_file():
            return cand
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _teacher_phase_hz(teacher_onnx: Path, fallback: float = LOCO_PHASE_HZ) -> float:
    pol = teacher_onnx.with_name("policy.json")
    if pol.is_file():
        try:
            data = json.loads(pol.read_text(encoding="utf-8"))
            hz = float(data.get("phase_hz", fallback))
            if hz > 0.1:
                return hz
        except Exception:
            pass
    return float(fallback)


def _get_worker_teacher(path_str: str) -> ort.InferenceSession:
    sess = _WORKER_TEACHERS.get(path_str)
    if sess is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])
        _WORKER_TEACHERS[path_str] = sess
    return sess


def _kb_for_com_h(target_com_h: float) -> float:
    """Map desired standing CoM height in [0.220, 0.326] m to balanced knee-bend parameter in [0.18, 1.65] rad."""
    frac = float(np.clip((LOCO_NOMINAL_COM_H - float(target_com_h)) / (LOCO_NOMINAL_COM_H - 0.225), 0.0, 1.0))
    return 0.18 + frac * (1.65 - 0.18)


def _balanced_crouch_targets_from_kb(spec: Any, kb: float, upper_6dof: np.ndarray) -> np.ndarray:
    """Compute CoM-centered standing crouch joint targets from scalar knee-bend kb in [0.18, 1.65] rad (up>0.997, pitch ~0 deg)."""
    bias = max(0.0, (float(kb) - 0.50) * 0.18)
    tgt = resting_center(spec, float(kb)).astype(np.float32).copy()
    tgt[8] -= bias
    tgt[10] += bias
    tgt[14] += bias
    tgt[16] -= bias
    tgt[:5] = np.asarray(upper_6dof[:5], dtype=np.float32)
    tgt[V3_BEAK_AXIS] = 0.0
    return tgt


def _balanced_crouch_targets(spec: Any, target_com_h: float, upper_6dof: np.ndarray) -> np.ndarray:
    """Compute CoM-centered standing crouch joint targets across target_com_h in [0.220, 0.326] m (0 ROM, 0 sp)."""
    return _balanced_crouch_targets_from_kb(spec, _kb_for_com_h(target_com_h), upper_6dof)


def _get_worker_world(mass: str, tile_id: str, seed: int = 17) -> V3CPUTerrainWorld:
    key = (mass, tile_id)
    w = _WORKER_WORLDS.get(key)
    if w is None:
        w = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, arena=False, seed=int(seed))
        _WORKER_WORLDS[key] = w
    return w


def _v2_walk_command(
    mode: str,
    vx: float = 0.0,
    vy: float = 0.0,
    vyaw: float = 0.0,
    upper_6dof: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    cmd = np.zeros(V2_COMMAND_DIM, dtype=np.float32)
    if mode == "stand":
        cmd[_V2_STAND_IDX] = 1.0
    else:
        cmd[_V2_VEL_IDX] = 1.0
        cmd[_V2_VX_IDX] = float(vx)
        cmd[_V2_VY_IDX] = float(vy)
        cmd[_V2_WZ_IDX] = float(vyaw)
    up = np.asarray(upper_6dof, dtype=np.float32)
    up[5] = 0.0  # Keep beak strictly quiet (0.0)
    cmd[_V2_UPPER_START : _V2_UPPER_START + 6] = up
    return cmd


def _sample_rollout_specs(
    n_episodes: int,
    *,
    seed: int = 17,
    tiles: Sequence[str] = _DEFAULT_DEMO_TILES,
    masses: Sequence[str] = ("light", "heavy"),
    ticks_per_episode: int = 260,
    use_omni_teacher: bool = False,
    include_crouch_demos: bool = False,
) -> list[dict[str, Any]]:
    """Build diverse pure-walk flat & gentle-terrain episodes spanning vx in [0.22, 0.60], vy, vyaw, upper_6dof, crouch, and stand."""
    rng = np.random.default_rng(int(seed))
    specs: list[dict[str, Any]] = []
    for ep in range(int(n_episodes)):
        tile_id = str(tiles[ep % len(tiles)])
        mass = str(masses[(ep // len(tiles)) % len(masses)])
        if tile_id == "flat":
            sx, sy, top_z, syaw = 0.0, 0.0, FLOOR_Z_BASE, float(rng.uniform(-math.pi, math.pi))
        elif tile_id == "open_rough_flat":
            sx = float(rng.uniform(-5.5, 5.5))
            sy = float(rng.uniform(-5.5, 5.5))
            top_z = FLOOR_Z_BASE
            syaw = float(rng.uniform(-math.pi, math.pi))
        else:
            sp_rows = TILE_SPAWN_SPECS[tile_id]
            lx, ly, top_z, yaw, yj, xyj = sp_rows[int(rng.integers(0, len(sp_rows)))]
            sx = float(lx + rng.uniform(-0.5 * xyj, 0.5 * xyj))
            sy = float(ly + rng.uniform(-0.5 * xyj, 0.5 * xyj))
            syaw = float(yaw + rng.uniform(-0.5 * yj, 0.5 * yj))

        # 2-3 segments per episode covering pure V2 stately walk, arcs, strafes, turns, upper_6dof, crouch, and stand
        segments: list[dict[str, Any]] = []
        rem = int(ticks_per_episode)
        # Rotate bucket offset every 8 episodes so light/heavy masses & all 4 tiles cover every bucket uniformly
        bucket_cycle = (ep + (ep // 8) * 3) % 8
        seg_idx = 0
        while rem > 0:
            slen = min(rem, int(rng.integers(85, 145)))
            b = (bucket_cycle + seg_idx) % 8
            upper_on = bool(rng.random() < 0.28)
            upper_amp = [
                float(rng.uniform(-0.6, 0.6) * UPPER_AMPLITUDE[j]) if upper_on and j < 5 else 0.0
                for j in range(6)
            ]
            upper_freq = float(rng.uniform(0.20, 0.45))
            teacher_role = "primary"
            target_h = float(LOCO_NOMINAL_COM_H)
            if b in (0, 1):
                # Pure V2 forward stately walk across [0.22, 0.60] m/s (no sprint contamination)
                vx = float(rng.uniform(0.22, 0.60))
                vy = 0.0
                vyaw = float(rng.uniform(-0.15, 0.15)) if rng.random() < 0.35 else 0.0
                mode = "locomotion"
            elif b == 2:
                # Nominal cruise stately walk [0.42, 0.60] m/s (matches W-key & flat_micro/open_rough_flat eval)
                vx = float(rng.uniform(0.42, 0.60))
                vy = 0.0
                vyaw = 0.0
                mode = "locomotion"
            elif b == 3:
                # Arc walk OR diagonal walk (mirrors open_rough_flat arc + diagonal segments -> primary v8)
                if rng.random() < 0.50:
                    vx = float(rng.uniform(0.28, 0.52))
                    vy = 0.0
                    vyaw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.55))
                else:
                    vx = float(rng.uniform(0.24, 0.40))
                    vy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.14, 0.25))
                    vyaw = 0.0
                mode = "locomotion"
            elif b == 4:
                # Pure lateral Q/E strafe (strictly disjoint command region -> 100% omni v6 when available!)
                if use_omni_teacher:
                    vx = 0.0
                    vy = float((1.0 if ((ep + seg_idx) % 2 == 0) else -1.0) * rng.uniform(0.15, 0.28))
                    vyaw = 0.0
                    teacher_role = "omni"
                else:
                    vx = float(rng.uniform(0.0, 0.32)) if rng.random() < 0.5 else 0.0
                    vy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.25))
                    vyaw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.50)) if vx < 0.15 else 0.0
                mode = "locomotion"
            elif b == 5:
                # Pure in-place A/D heading turn (100% omni v6 when available for zero parasitic vx!)
                vx = 0.0
                vy = 0.0
                vyaw = float((1.0 if ((ep + seg_idx) % 2 == 0) else -1.0) * rng.uniform(0.32, 0.68))
                if use_omni_teacher:
                    teacher_role = "omni"
                mode = "locomotion"
            elif b == 6:
                # Stand quiet (including moving->stand braking!) OR step-response C-crouch [0.215, 0.275] m
                vx, vy, vyaw = 0.0, 0.0, 0.0
                mode = "stand"
                if include_crouch_demos and seg_idx == 0 and tile_id != "slopes_multi":
                    target_h = 0.220 if (ep % 2 == 0 or rng.random() < 0.50) else float(rng.uniform(0.215, 0.275))
                    teacher_role = "crouch"
                    slen = min(rem, max(slen, int(rng.integers(180, 220))))
            else:
                # Pure S-key reverse walk (100% omni v6 when available!) or oblique mid-speed walk
                if use_omni_teacher:
                    vx = float(rng.uniform(-0.38, -0.18))
                    vy, vyaw = 0.0, 0.0
                    teacher_role = "omni"
                elif rng.random() < 0.45:
                    vx = float(rng.uniform(-0.28, -0.15))
                    vy, vyaw = 0.0, 0.0
                else:
                    vx = float(rng.uniform(0.22, 0.55))
                    vy = float(rng.uniform(-0.15, 0.15))
                    vyaw = float(rng.uniform(-0.25, 0.25))
                mode = "locomotion"
            # Add frequent locomotion -> stand braking transitions on the final segment (matches eval open_rough_flat!)
            if seg_idx >= 1 and rem <= 110 and mode == "locomotion" and (ep % 4 == 0) and b in (0, 1, 2, 3):
                vx, vy, vyaw = 0.0, 0.0, 0.0
                mode = "stand"
                teacher_role = "primary"
                target_h = float(LOCO_NOMINAL_COM_H)
            segments.append(
                {
                    "len": slen,
                    "mode": mode,
                    "vx": vx,
                    "vy": vy,
                    "vyaw": vyaw,
                    "target_com_height": target_h,
                    "teacher_role": teacher_role,
                    "upper_amp": upper_amp,
                    "upper_freq": upper_freq,
                }
            )
            rem -= slen
            seg_idx += 1

        specs.append(
            {
                "tile_id": tile_id,
                "mass": mass,
                "spawn_xy": [sx, sy],
                "top_z": float(top_z),
                "yaw": syaw,
                "phase0": float(rng.uniform(0.0, math.tau)),
                "segments": segments,
            }
        )
    return specs


def _rollout_teacher_batch(
    job: tuple[str, str | None, list[dict[str, Any]], float, float, float, float, float],
) -> list[dict[str, Any]]:
    teacher_path, omni_teacher_path, specs, action_gain, knee_bend, phase_hz, max_delta_rad, v2_vx_scale = job
    sess_primary = _get_worker_teacher(teacher_path)
    in_name_primary = sess_primary.get_inputs()[0].name
    sess_omni = _get_worker_teacher(omni_teacher_path) if omni_teacher_path else None
    in_name_omni = sess_omni.get_inputs()[0].name if sess_omni is not None else in_name_primary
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
        q_init = preserve_footprint(s, mass, resting_center(s, float(knee_bend)))
        q_init[0] = float(sp["spawn_xy"][0])
        q_init[1] = float(sp["spawn_xy"][1])
        q_init[2] = float(q_init[2]) + float(sp["top_z"]) + 0.002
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

        v2_prev = np.zeros(V3_N_JOINTS, dtype=np.float32)
        v3_prev = umap.encode(torch.from_numpy(center_np)).numpy().astype(np.float32)
        last_tgt = center_np.copy()
        fc = np.ones(2, dtype=np.float32)
        v2_hist: np.ndarray | None = None
        v3_hist: np.ndarray | None = None
        phase = float(sp["phase0"]) % math.tau

        bounds = TILE_SAFE_BOUNDS.get(tile_id, (-2.6, 2.6, -2.6, 2.6))
        min_x, max_x, min_y, max_y = bounds

        hist_list: list[np.ndarray] = []
        cmd_list: list[np.ndarray] = []
        scan_list: list[np.ndarray] = []
        tgt_list: list[np.ndarray] = []
        fell = False
        crouch_kb = float(knee_bend)

        tick_global = 0
        for seg in sp["segments"]:
            mode_str = str(seg["mode"])
            vx_c = float(seg["vx"])
            vy_c = float(seg["vy"])
            vyaw_c = float(seg["vyaw"])
            seg_h = float(seg.get("target_com_height", LOCO_NOMINAL_COM_H))
            role = str(seg.get("teacher_role", "primary"))
            seg_len = int(seg["len"])
            up_amp = np.asarray(seg["upper_amp"], dtype=np.float32)
            up_freq = float(seg["upper_freq"])

            for seg_t in range(seg_len):
                clean_scan = w.query_height_scan(extero_valid=1.0).astype(np.float32)
                floor_z = _local_floor_height_cpu(w, clean_scan)

                t_s = seg_t * V3_POLICY_DT
                upper_c = (up_amp * math.sin(math.tau * up_freq * t_s)).astype(np.float32)
                upper_c[5] = 0.0  # Beak strictly 0.0

                if mode_str == "locomotion":
                    clk = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
                    phase = (phase + math.tau * float(phase_hz) * V3_POLICY_DT) % math.tau
                else:
                    clk = np.asarray(V3_NON_CYCLIC_CLOCK, dtype=np.float32)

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

                # Step-response C-crouch: hold step command (seg_h -> nominal rise) while interpolating scalar knee_bend
                # smoothly so hip : knee : ankle stay in exact balanced ratio on every tick (up_z > 0.997 light & heavy)
                if role == "crouch":
                    if seg_t == 0:
                        crouch_kb = float(np.clip(0.5 * (float(d.qpos[s.qpos_adr[9]]) - float(d.qpos[s.qpos_adr[15]])), 0.18, 1.65))
                    rise_start = max(int(seg_len * 0.78), seg_len - 35)
                    h_for_v3 = float(LOCO_NOMINAL_COM_H) if seg_t >= rise_start else float(seg_h)
                    goal_kb = _kb_for_com_h(h_for_v3)
                    crouch_kb = float(crouch_kb + np.clip(goal_kb - crouch_kb, -0.025, 0.025))
                    raw_tgt = _balanced_crouch_targets_from_kb(s, crouch_kb, upper_c)
                else:
                    crouch_kb = float(knee_bend)
                    use_omni = (role == "omni") and (sess_omni is not None)
                    sess_cur = sess_omni if use_omni else sess_primary
                    in_cur = in_name_omni if use_omni else in_name_primary
                    vx_scale_eff = 1.0 if use_omni else float(v2_vx_scale)
                    v2_vx = float(np.clip(vx_c * vx_scale_eff, -0.45, 0.95)) if mode_str == "locomotion" else 0.0
                    v2_cmd = _v2_walk_command(mode_str, vx=v2_vx, vy=vy_c, vyaw=vyaw_c, upper_6dof=upper_c)
                    v2_obs = np.concatenate((v2_hist.ravel(), v2_cmd, clk))[None, :].astype(np.float32)
                    raw_tgt = sess_cur.run(None, {in_cur: v2_obs})[0][0].astype(np.float32)
                    h_for_v3 = float(LOCO_NOMINAL_COM_H)

                v3_frame = v3_proprio_frame(
                    torch.from_numpy(d.qpos.astype(np.float32)),
                    torch.from_numpy(d.qvel.astype(np.float32)),
                    torch.from_numpy(v3_prev),
                    qadr_t,
                    vadr_t,
                    neut_t,
                    gait_clock=torch.from_numpy(clk),
                    foot_contact=torch.from_numpy(fc),
                ).numpy().astype(np.float32)
                v3_hist = np.tile(v3_frame, (V3_HISTORY, 1)) if v3_hist is None else np.vstack((v3_hist[1:], v3_frame))
                v3_cmd = make_v3_command(
                    vx=vx_c if mode_str == "locomotion" else 0.0,
                    vy=vy_c if mode_str == "locomotion" else 0.0,
                    vyaw=vyaw_c if mode_str == "locomotion" else 0.0,
                    target_com_height=h_for_v3,
                    upper_6dof=upper_c,
                    mode=mode_str,
                )

                tgt = np.clip(raw_tgt, eff_lo, eff_hi)
                tgt[V3_BEAK_AXIS] = 0.0
                if not np.isfinite(tgt).all():
                    fell = True
                    break

                # Enforce V3 smoothness envelope and exact V3UnifiedTargets feasibility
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

                last_tgt = applied.copy()
                off = applied - neu
                span = np.maximum(np.where(off < 0.0, neu - lo, hi - neu), 1e-8)
                v2_prev = np.clip(off / span, -1.0, 1.0).astype(np.float32)
                v3_prev = umap.encode(torch.from_numpy(applied)).numpy().astype(np.float32)
                fc = out["foot_contact"].astype(np.float32)
                tick_global += 1

                up_z = float(out["torso_rot"][2, 2])
                com_h = float(out["torso_com"][2]) - floor_z
                cxy = out["torso_com"][:2]
                if up_z < 0.78 or com_h < 0.18 or float(out["qpos"][2]) < -0.35:
                    fell = True
                    break
                if cxy[0] < min_x or cxy[0] > max_x or cxy[1] < min_y or cxy[1] > max_y:
                    break
            if fell:
                break

        # Trim last 25 ticks if episode ended in a fall so we never clone stumble recovery failures
        if fell and len(tgt_list) > 30:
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
                "hist": np.stack(hist_list, axis=0),
                "cmd": np.stack(cmd_list, axis=0),
                "scan": np.stack(scan_list, axis=0),
                "tgt": np.stack(tgt_list, axis=0),
            }
        )
    return kept


def collect_v3_loco_teacher_demos(
    teacher_onnx: Path | str,
    out_npz: Path | str,
    *,
    omni_teacher_onnx: Path | str | None = None,
    include_crouch_demos: bool = False,
    n_episodes: int = 120,
    ticks_per_episode: int = 260,
    action_gain: float = LOCO_ACTION_GAIN,
    knee_bend: float = LOCO_KNEE_BEND,
    phase_hz: float = LOCO_PHASE_HZ,
    max_delta_rad: float = 0.140,
    v2_vx_scale: float = 1.35,
    tiles: Sequence[str] = _DEFAULT_DEMO_TILES,
    masses: Sequence[str] = ("light", "heavy"),
    mirror_augment: bool = True,
    workers: int = 8,
    seed: int = 17,
) -> dict[str, Any]:
    """Roll out frozen V2 stately walk teacher (+ optional omni & crouch demos) into V3 458-D BC dataset."""
    t_path = Path(teacher_onnx).resolve()
    if not t_path.is_file():
        raise FileNotFoundError(f"Frozen V2 walk teacher ONNX not found: {t_path}")
    omni_path: Path | None = None
    if omni_teacher_onnx is not None:
        cand = Path(omni_teacher_onnx).resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"Frozen V2 omni teacher ONNX not found: {cand}")
        omni_path = cand

    specs = _sample_rollout_specs(
        n_episodes,
        seed=int(seed),
        tiles=tiles,
        masses=masses,
        ticks_per_episode=int(ticks_per_episode),
        use_omni_teacher=omni_path is not None,
        include_crouch_demos=bool(include_crouch_demos),
    )
    w_count = max(1, min(int(workers), len(specs)))
    chunks = [specs[i::w_count] for i in range(w_count)]
    jobs = [
        (
            str(t_path),
            str(omni_path) if omni_path is not None else None,
            ch,
            float(action_gain),
            float(knee_bend),
            float(phase_hz),
            float(max_delta_rad),
            float(v2_vx_scale),
        )
        for ch in chunks
        if ch
    ]
    if w_count > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=w_count) as ex:
            kept_lists = list(ex.map(_rollout_teacher_batch, jobs))
    else:
        kept_lists = [_rollout_teacher_batch(j) for j in jobs]
    kept = [row for sub in kept_lists for row in sub]
    if not kept:
        raise RuntimeError(f"No valid locomotion demonstrations collected from teacher {t_path}")

    rng = np.random.default_rng(int(seed) + 503)
    obs_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    for row in kept:
        hist_f = row["hist"]
        cmd_f = row["cmd"]
        scan_c = row["scan"]
        tgt_f = row["tgt"]
        m = tgt_f.shape[0]
        # Randomize extero_valid 0/1 across paired perceptive + blind views
        ones = np.ones((m, 1), dtype=np.float32)
        zeros = np.zeros((m, 1), dtype=np.float32)
        noisy_scan = np.clip(scan_c + rng.normal(0.0, 0.015, scan_c.shape), -1.0, 0.6).astype(np.float32)
        zero_scan = np.zeros_like(scan_c, dtype=np.float32)
        obs_perc = np.concatenate((hist_f, cmd_f, ones, noisy_scan), axis=1).astype(np.float32)
        obs_blind = np.concatenate((hist_f, cmd_f, zeros, zero_scan), axis=1).astype(np.float32)
        obs_parts.extend((obs_perc, obs_blind))
        tgt_parts.extend((tgt_f, tgt_f))

    obs_arr = np.concatenate(obs_parts, axis=0).astype(np.float32)
    tgt_arr = np.concatenate(tgt_parts, axis=0).astype(np.float32)

    if mirror_augment:
        obs_t = torch.from_numpy(obs_arr)
        tgt_t = torch.from_numpy(tgt_arr)
        obs_m = mirror_locomotion_actor_obs(obs_t).numpy().astype(np.float32)
        tgt_m = mirror_v3_actions(tgt_t).numpy().astype(np.float32)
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
        "omni_teacher_onnx": str(omni_path) if omni_path is not None else None,
        "omni_teacher_sha256": _sha256_file(omni_path) if omni_path is not None else None,
        "include_crouch_demos": bool(include_crouch_demos),
        "teacher_phase_hz": _teacher_phase_hz(t_path, fallback=float(phase_hz)),
        "requested_episodes": int(n_episodes),
        "kept_episodes": len(kept),
        "clean_no_fall_episodes": sum(1 for r in kept if not r["fell"]),
        "samples": int(obs_arr.shape[0]),
        "obs_dim": int(obs_arr.shape[1]),
        "action_gain": float(action_gain),
        "knee_bend": float(knee_bend),
        "phase_hz": float(phase_hz),
        "v2_vx_scale": float(v2_vx_scale),
        "tiles": list(tiles),
        "mirror_augment": bool(mirror_augment),
        "dataset_npz": str(dest),
    }
    write_json(dest.with_suffix(".json"), summary)
    print("[LOCO-BC-COLLECT]", json.dumps(summary, indent=2), flush=True)
    return summary


def _first_actor_linear(actor: torch.nn.Module) -> torch.nn.Linear:
    mlp = getattr(actor, "mlp", actor)
    for mod in mlp.modules():
        if isinstance(mod, torch.nn.Linear) and int(mod.in_features) == V3_OBS_DIM:
            return mod
    raise RuntimeError(f"Could not locate {V3_OBS_DIM}-D input Linear layer on actor")


def initialize_actor_extero_columns(
    actor: torch.nn.Module,
    *,
    scale: float = 0.06,
    seed: int = 17,
) -> dict[str, float]:
    """Initialize actor input columns [:, 270:458] with small Y-symmetric non-zero variance (zero lateral bias)."""
    if not (0.0 < float(scale) <= 1.0):
        raise ValueError(f"extero init scale must be in (0, 1], got {scale}")
    first = _first_actor_linear(actor)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 919)
    with torch.no_grad():
        proprio_std = float(first.weight[:, : V3_EXTERO_AND_SCAN_SLICE.start].detach().std().item())
        base_std = max(proprio_std, 1.0 / math.sqrt(float(V3_OBS_DIM)))
        target_std = float(scale) * base_std
        h_dim = int(first.weight.shape[0])
        ev_noise = torch.randn((h_dim, 1), generator=gen, dtype=first.weight.dtype) * target_std
        scan_raw = torch.randn((h_dim, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY), generator=gen, dtype=first.weight.dtype)
        # Symmetrize initial scan columns across Y so mirrored flat/symmetric terrains incur zero lateral bias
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
    """Floor obs_normalizer std so near-constant BC slots never spike at inference."""
    norm = getattr(actor, "obs_normalizer", None)
    if norm is None or not hasattr(norm, "_std") or not hasattr(norm, "_var"):
        return
    with torch.no_grad():
        std = norm._std
        if int(std.shape[-1]) == V3_PROPRIO_DIM:
            # V3PerceptiveConvActor normalizes ONLY proprio [:256] (cmd [256:270] & scan [271:458] use fixed scaling)
            std.clamp_(min=0.05)
        else:
            # Legacy MLP normalizes all 458-D; floor constant-in-BC slots (height, beak, standup mode, scan)
            std[..., V3_COMMAND_SLICE].clamp_(min=0.08)
            std[..., V3_EXTERO_VALID_SLICE].clamp_(min=0.45)
            std[..., V3_HEIGHT_SCAN_SLICE].clamp_(min=0.18)
        norm._var.copy_(std.square())
        if hasattr(norm, "count"):
            norm.count.clamp_(max=200_000)


def train_v3_loco_bc_warmstart(
    bc_npz: Path | str,
    out_dir: Path | str,
    *,
    arch: str = "mlp",
    action_gain: float = LOCO_ACTION_GAIN,
    knee_bend: float = LOCO_KNEE_BEND,
    phase_hz: float = LOCO_PHASE_HZ,
    init_std: float = 0.08,
    extero_init_scale: float = 0.06,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1.2e-3,
    seed: int = 17,
    device: str = "cpu",
    save_as_final: bool = True,
) -> dict[str, Any]:
    """Fit V3 458-D MLPModel or V3PerceptiveConvActor to V2 stately+omni demos."""
    from rsl_rl.models import MLPModel

    arch_s = str(arch)
    if arch_s not in V3_PPO_ARCHS:
        raise ValueError(f"Unsupported arch={arch_s!r}; expected one of {V3_PPO_ARCHS}")
    is_conv = arch_s == "perceptive_conv2d"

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
        raise ValueError(
            f"Expected ({V3_OBS_DIM}, {V3_N_JOINTS}) BC shapes, got {tuple(obs_t.shape)}, {tuple(tgt_t.shape)}"
        )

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
            if is_conv:
                # V3PerceptiveConvActor normalizes ONLY proprio [:256] (preserves fixed command scaling [256:270])
                actor.obs_normalizer.update(obs_t[start : start + chunk_sz, :V3_PROPRIO_DIM])
            else:
                actor.obs_normalizer.update(obs_t[start : start + chunk_sz])
    _condition_actor_normalizer(actor)
    actor.obs_normalizer.eval()

    with torch.no_grad():
        prev_pos = tgt_map.position(obs_t[..., V3_PREV_ACTION_SLICE])
        desired_t = prev_pos + (tgt_t - prev_pos) / float(action_gain)
        raw_bc = ((desired_t - tgt_map.center) / tgt_map.scale).clamp(-0.98, 0.98)
        raw_bc[:, V3_BEAK_AXIS] = 0.0

    if is_conv:
        assert isinstance(actor, V3PerceptiveConvActor)
        with torch.no_grad():
            actor.extero_proj.weight.zero_()
            actor.extero_proj.bias.zero_()
        train_params = list(actor.proprio_cmd_encoder.parameters()) + list(actor.mlp.parameters())
        first_linear = None
    else:
        first_linear = _first_actor_linear(actor)
        with torch.no_grad():
            first_linear.weight[:, V3_EXTERO_AND_SCAN_SLICE].zero_()
        train_params = list(actor.mlp.parameters())

    # Upweight leg pitch/knee/ankle joints slightly so stately swing clearance & stride track tightly
    j_weights = torch.tensor(
        [0.8, 0.8, 0.8, 0.8, 0.8, 1.5, 1.0, 1.1, 1.6, 1.6, 1.5, 1.1, 1.0, 1.1, 1.6, 1.6, 1.5, 1.1],
        dtype=torch.float32,
        device=dev,
    )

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
            if is_conv:
                assert isinstance(actor, V3PerceptiveConvActor)
                # Bit-exact fast path while extero_proj == 0: avoids wasted Conv2d FLOPs multiplied by zero
                with torch.no_grad():
                    proprio_n = actor.obs_normalizer(ob[:, :V3_PROPRIO_DIM])
                    cmd_s = (ob[:, V3_COMMAND_SLICE] - actor.cmd_center) * actor.cmd_inv_scale
                raw_pred = actor.mlp(actor.proprio_cmd_encoder(torch.cat((proprio_n, cmd_s), dim=-1)))
            else:
                with torch.no_grad():
                    ob_norm = actor.obs_normalizer(ob)
                raw_pred = actor.mlp(ob_norm)
            tgt_pred = tgt_map(raw_pred, ob)
            loss = (
                2.5 * (F.smooth_l1_loss(tgt_pred, tg, beta=0.02, reduction="none") * j_weights).mean()
                + 0.35 * ((raw_pred - rw).square() * j_weights).mean()
                + 0.05 * raw_pred[:, V3_BEAK_AXIS].square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.5)
            opt.step()
            with torch.no_grad():
                if is_conv:
                    assert isinstance(actor, V3PerceptiveConvActor)
                    actor.extero_proj.weight.zero_()
                    actor.extero_proj.bias.zero_()
                elif first_linear is not None:
                    # Keep extero columns clean during pure proprio BC; initialized explicitly right after
                    first_linear.weight[:, V3_EXTERO_AND_SCAN_SLICE].zero_()
            sched.step()
            loss_sum += float(loss.item())
            n_b += 1
        if ep == 1 or ep % 5 == 0 or ep == int(epochs):
            print(
                f"[LOCO-BC({arch_s}) {ep:02d}/{int(epochs)}] loss={loss_sum / max(1, n_b):.5f} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

    if is_conv:
        assert isinstance(actor, V3PerceptiveConvActor)
        with torch.no_grad():
            actor.extero_proj.weight.zero_()
            actor.extero_proj.bias.zero_()
            extero_proj_max = float(
                max(
                    actor.extero_proj.weight.detach().abs().max().item(),
                    actor.extero_proj.bias.detach().abs().max().item(),
                )
            )
            conv_w = next(m for m in actor.conv_encoder.modules() if isinstance(m, torch.nn.Conv2d)).weight.detach()
            prop_w = next(m for m in actor.proprio_cmd_encoder.modules() if isinstance(m, torch.nn.Linear)).weight.detach()
        extero_stats = {
            "extero_init_scale": 0.0,
            "proprio_weight_std": float(prop_w.std().item()),
            "extero_weight_std": 0.0,
            "extero_weight_max_abs": extero_proj_max,
            "extero_scan_y_sym_max_diff": 0.0,
            "conv_encoder_weight_std": float(conv_w.std().item()),
        }
    else:
        extero_stats = initialize_actor_extero_columns(actor, scale=float(extero_init_scale), seed=int(seed))

    actor.eval()
    with torch.no_grad():
        errs_perc: list[float] = []
        errs_blind: list[float] = []
        perc_blind_diffs: list[float] = []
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
            perc_blind_diffs.append(float((tgt_p - tgt_b).abs().max().item()))
            beak_max = max(beak_max, float(tgt_p[:, V3_BEAK_AXIS].abs().max().item()))
        mean_err_perc = float(np.mean(errs_perc))
        mean_err_blind = float(np.mean(errs_blind))
        max_pb_diff = float(max(perc_blind_diffs))

    meta = {
        "skill": "locomotion",
        "arch": arch_s,
        "stage": "v2_to_v3_bc",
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
    bc_ckpt = out / ("init_weights.pt" if save_as_final else "bc_init_weights.pt")
    bc_onnx = out / ("actor.onnx" if save_as_final else "bc_actor.onnx")
    bc_receipt = out / ("policy_v3.json" if save_as_final else "bc_policy_v3.json")

    torch.save({"actor_state_dict": actor.state_dict(), "meta": meta}, bc_ckpt)
    export_v3_onnx(actor, tgt_map, bc_onnx, obs_t[: min(16, n_samples)].cpu(), metadata=meta, receipt_path=bc_receipt)

    res = {
        "arch": arch_s,
        "ckpt_path": str(bc_ckpt),
        "ckpt_bytes": bc_ckpt.stat().st_size,
        "ckpt_sha256": _sha256_file(bc_ckpt),
        "onnx_path": str(bc_onnx),
        "onnx_bytes": bc_onnx.stat().st_size,
        "onnx_sha256": _sha256_file(bc_onnx),
        "receipt_path": str(bc_receipt),
        "receipt_bytes": bc_receipt.stat().st_size,
        "receipt_sha256": _sha256_file(bc_receipt),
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
    write_json(out / ("warmstart_summary.json" if save_as_final else "bc_stage1_summary.json"), res)
    print(
        f"[LOCO-BC-DONE({arch_s})] err(perc/blind)={mean_err_perc:.4f}/{mean_err_blind:.4f} rad "
        f"extero_max={extero_stats['extero_weight_max_abs']:.5f} pb_diff={max_pb_diff:.6f} -> {bc_ckpt}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage 2: Fast CPU 100 Hz V3 Stately Calibration & Slope Adaptation
# ---------------------------------------------------------------------------


def _build_fast_height_scanner(w: V3CPUTerrainWorld):
    """Exact vectorized static-box height scanner with mj_ray fallback for meshes/mocap (0.0 m error, 4-8x faster)."""
    import mujoco

    model = w.model
    data = w.data
    mujoco.mj_kinematics(model, data)
    static_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    other_aabbs: list[tuple[float, float, float, float]] = []
    for g in range(model.ngeom):
        if int(model.geom_group[g]) != V3_TERRAIN_FLOOR_GROUP:
            continue
        if int(model.geom_bodyid[g]) != 0:
            return lambda: w.query_height_scan(extero_valid=1.0).astype(np.float32)
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX):
            static_boxes.append(
                (
                    data.geom_xpos[g].copy(),
                    data.geom_xmat[g].reshape(3, 3).copy(),
                    model.geom_size[g].copy(),
                )
            )
        else:
            c = data.geom_xpos[g]
            r = float(model.geom_rbound[g]) + 0.05
            other_aabbs.append((float(c[0] - r), float(c[0] + r), float(c[1] - r), float(c[1] + r)))

    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[V3_TERRAIN_FLOOR_GROUP] = 1
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid = np.empty(1, dtype=np.int32)
    pnt = np.empty(3, dtype=np.float64)

    def _scan() -> np.ndarray:
        rp = data.qpos[:3]
        rq = data.qpos[3:7]
        wxy = v3_height_scan_points_world(rp[:2], rq).astype(np.float64)
        ray_z0 = float(rp[2]) + 1.5
        best_z = np.full(V3_HEIGHT_SCAN_DIM, -1e9, dtype=np.float64)
        ox = wxy[:, 0]
        oy = wxy[:, 1]
        for pos, rot, sz in static_boxes:
            dx0 = ox - pos[0]
            dy0 = oy - pos[1]
            dz0 = ray_z0 - pos[2]
            ol0 = rot[0, 0] * dx0 + rot[1, 0] * dy0 + rot[2, 0] * dz0
            ol1 = rot[0, 1] * dx0 + rot[1, 1] * dy0 + rot[2, 1] * dz0
            ol2 = rot[0, 2] * dx0 + rot[1, 2] * dy0 + rot[2, 2] * dz0
            dl0, dl1, dl2 = -rot[2, 0], -rot[2, 1], -rot[2, 2]
            tmin = np.zeros(V3_HEIGHT_SCAN_DIM, dtype=np.float64)
            tmax = np.full(V3_HEIGHT_SCAN_DIM, 1e9, dtype=np.float64)
            hit = np.ones(V3_HEIGHT_SCAN_DIM, dtype=bool)
            for ol, dl, s_val in ((ol0, dl0, sz[0]), (ol1, dl1, sz[1]), (ol2, dl2, sz[2])):
                if abs(dl) < 1e-12:
                    hit &= (ol >= -s_val) & (ol <= s_val)
                else:
                    t1 = (-s_val - ol) / dl
                    t2 = (s_val - ol) / dl
                    tmin = np.maximum(tmin, np.minimum(t1, t2))
                    tmax = np.minimum(tmax, np.maximum(t1, t2))
            hit &= (tmax >= tmin) & (tmin >= 0.0)
            if np.any(hit):
                z_hit = ray_z0 - tmin
                best_z = np.where(hit & (z_hit > best_z), z_hit, best_z)

        if other_aabbs:
            need = np.zeros(V3_HEIGHT_SCAN_DIM, dtype=bool)
            for x0, x1, y0, y1 in other_aabbs:
                need |= (ox >= x0) & (ox <= x1) & (oy >= y0) & (oy <= y1)
            for i in np.nonzero(need)[0]:
                pnt[0], pnt[1], pnt[2] = ox[i], oy[i], ray_z0
                dist = float(mujoco.mj_ray(model, data, pnt, ray_dir, geomgroup, True, -1, geomid))
                if dist >= 0.0:
                    zh = ray_z0 - dist
                    if zh > best_z[i]:
                        best_z[i] = zh

        rel = np.where(best_z > -1e8, best_z - float(rp[2]), V3_HEIGHT_SCAN_MIN_M)
        return np.clip(rel, V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M).astype(np.float32)

    return _scan


def _cpu_vec_worker_loop(conn: Any, masses: list[str], seed: int) -> None:
    """Persistent worker owning a slice of V3CPUTerrainWorld instances for zero-overhead CPU PPO."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    k = len(masses)
    cache: dict[tuple[int, str], tuple[V3CPUTerrainWorld, Any]] = {}
    active_tiles = ["flat_micro"] * k
    active_centers = np.zeros((k, 2), dtype=np.float64)
    worlds: list[V3CPUTerrainWorld] = []
    scanners: list[Any] = []
    for i, mass in enumerate(masses):
        w = V3CPUTerrainWorld(mass=mass, tile_id="flat_micro", hot=False, arena=False, seed=int(seed) + i)
        sc = _build_fast_height_scanner(w)
        cache[(i, "flat_micro")] = (w, sc)
        worlds.append(w)
        scanners.append(sc)

    def _get_world(mass: str, tile_id: str, idx: int) -> tuple[V3CPUTerrainWorld, Any]:
        key = (idx, tile_id)
        pair = cache.get(key)
        if pair is None:
            w = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, hot=False, arena=False, seed=int(seed) + idx)
            pair = (w, _build_fast_height_scanner(w))
            cache[key] = pair
        return pair

    def _pack_state(i: int, w: V3CPUTerrainWorld, sc: Any, out: dict[str, Any] | None = None) -> dict[str, Any]:
        cx, cy = float(active_centers[i, 0]), float(active_centers[i, 1])
        qpos = w.data.qpos.astype(np.float32).copy()
        qpos[0] += cx
        qpos[1] += cy
        qvel = w.data.qvel.astype(np.float32).copy()
        if out is not None:
            com = out["torso_com"].astype(np.float32).copy()
            rot = out["torso_rot"].astype(np.float32).copy()
            fpos = out["foot_pos"].astype(np.float32).copy()
            fup = out["foot_up"].astype(np.float32).copy()
            fl = out["foot_load"].astype(np.float32).copy()
            fn = out["foot_normal"].astype(np.float32).copy()
            hb = np.asarray(out["head_beak_substeps_n"], dtype=np.float32)
            if hb.shape[0] < 2:
                hb = np.pad(hb, (0, 2 - hb.shape[0]), mode="edge")
            hb = hb[:2]
            other = float(out["other_force_n"])
            sp = float(out["self_penetration_min_m"])
            rom = float(out["rom_excess_all18"])
            pwr = float(out["positive_power_w"])
            therm = w.drive.thermal.astype(np.float32).copy()
        else:
            com = w.data.subtree_com[w.torso_id].astype(np.float32).copy()
            rot = w.data.xmat[w.torso_id].reshape(3, 3).astype(np.float32).copy()
            fpos = np.stack([w.data.xipos[b].astype(np.float32).copy() for b in w.feet_ids], axis=0)
            fup = np.array([float(w.data.xmat[b, 8]) for b in w.feet_ids], dtype=np.float32)
            fl = np.array([80.0, 80.0], dtype=np.float32)
            fn = np.array([80.0, 80.0], dtype=np.float32)
            hb = np.zeros(2, dtype=np.float32)
            other = 0.0
            sp = 0.0
            rom = 0.0
            pwr = 0.0
            therm = w.drive.thermal.astype(np.float32).copy()
        com[0] += cx
        com[1] += cy
        fpos[:, 0] += cx
        fpos[:, 1] += cy
        scan = sc()
        return {
            "qpos": qpos,
            "qvel": qvel,
            "com": com,
            "rot": rot,
            "fpos": fpos,
            "fup": fup,
            "fl": fl,
            "fn": fn,
            "hb": hb,
            "other": other,
            "sp": sp,
            "rom": rom,
            "pwr": pwr,
            "therm": therm,
            "scan": scan,
            "invalid": not (np.isfinite(qpos).all() and np.isfinite(qvel).all()),
        }

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                break
            elif cmd == "reset":
                # items: list of (local_i, tile_id, cx, cy, qpos_arena, qvel)
                items = msg[1]
                out_list: list[tuple[int, dict[str, Any]]] = []
                for li, tile_id, cx, cy, q_arena, v_arr in items:
                    w, sc = _get_world(masses[li], tile_id, li)
                    worlds[li] = w
                    scanners[li] = sc
                    active_tiles[li] = tile_id
                    active_centers[li, 0] = float(cx)
                    active_centers[li, 1] = float(cy)
                    q_loc = np.asarray(q_arena, dtype=np.float64).copy()
                    q_loc[0] -= float(cx)
                    q_loc[1] -= float(cy)
                    w.reset(tile_id=tile_id, qpos=q_loc, qvel=np.asarray(v_arr, dtype=np.float64))
                    out_list.append((li, _pack_state(li, w, sc, None)))
                conn.send(out_list)
            elif cmd == "step":
                targets_arr = msg[1]
                out_list = []
                for li in range(k):
                    w = worlds[li]
                    sc = scanners[li]
                    lo, hi = w.drive.ranges.T
                    t_clamped = np.clip(np.asarray(targets_arr[li], dtype=np.float64), lo + 1e-7, hi - 1e-7)
                    t_clamped[V3_BEAK_AXIS] = 0.0 if abs(float(targets_arr[li, V3_BEAK_AXIS])) < 1e-7 else t_clamped[V3_BEAK_AXIS]
                    step_out = w.step(t_clamped)
                    out_list.append(_pack_state(li, w, sc, step_out))
                conn.send(out_list)
    finally:
        conn.close()


class V3CPULocoVectorWorld:
    """Multiprocessing (or in-process) CPU vector world over V3CPUTerrainWorld compatible with V3LocomotionTask."""

    def __init__(
        self,
        num_envs: int,
        *,
        workers: int = 8,
        dr: V3SensorActuatorDRConfig | None = None,
        seed: int = 17,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.spec = spec_for("light", load_model("light"))
        self.seed = int(seed)

        tiles: list[TerrainTileSpec] = []
        for idx, cat in enumerate(V3_TERRAIN_CATEGORIES):
            cx = float((idx % ARENA_GRID_COLS) * ARENA_TILE_SPACING_M)
            cy = float((idx // ARENA_GRID_COLS) * ARENA_TILE_SPACING_M)
            tiles.append(
                TerrainTileSpec(
                    tile_id=cat,
                    category=cat,
                    center_xy=(cx, cy),
                    spawn_pos=(cx, cy, FLOOR_Z_BASE + 0.016),
                    spawn_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                    floor_geom_names=(),
                    overhang_geom_names=(),
                )
            )
        self.layout = ArenaLayout(
            tiles=tuple(tiles),
            tile_by_id={t.tile_id: t for t in tiles},
            floor_geom_ids_by_tile={t.tile_id: () for t in tiles},
            overhang_geom_ids=(),
            mocap_body_id=None,
        )

        self.env_mass_id = torch.arange(self.num_envs, dtype=torch.long) % 2
        self.env_corner_id = self.env_mass_id * 2
        self.masses = ["heavy" if int(m) == 1 else "light" for m in self.env_mass_id.tolist()]
        self.env_kp_scale = torch.ones((self.num_envs, V3_N_JOINTS), dtype=torch.float32)
        self.env_friction_scale = torch.ones(self.num_envs, dtype=torch.float32)
        self.env_damping_scale = torch.ones(self.num_envs, dtype=torch.float32)

        n = self.num_envs
        self.qpos = torch.zeros((n, 27), dtype=torch.float32)
        self.qvel = torch.zeros((n, 26), dtype=torch.float32)
        self.torso_com = torch.zeros((n, 3), dtype=torch.float32)
        self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
        self.foot_pos = torch.zeros((n, 2, 3), dtype=torch.float32)
        self.foot_up = torch.ones((n, 2), dtype=torch.float32)
        self.foot_load_sub = torch.full((n, 2, 2), 80.0, dtype=torch.float32)
        self.foot_normal_sub = torch.full((n, 2, 2), 80.0, dtype=torch.float32)
        self.head_bill_force_sub = torch.zeros((n, 2), dtype=torch.float32)
        self.other_force_sub = torch.zeros((n, 2), dtype=torch.float32)
        self.self_pen_sub = torch.zeros((n, 2), dtype=torch.float32)
        self.rom_excess_sub = torch.zeros((n, 2), dtype=torch.float32)
        self.pos_power_sub = torch.zeros((n, 2), dtype=torch.float32)
        self.thermal = torch.zeros((n, V3_N_JOINTS), dtype=torch.float32)
        self.invalid = torch.zeros(n, dtype=torch.bool)
        self.overflow = torch.zeros(n, dtype=torch.int32)
        self.leg_guard_gain = torch.ones((n, 12), dtype=torch.float32)
        self.raw_height_scan = torch.zeros((n, V3_HEIGHT_SCAN_DIM), dtype=torch.float32)

        self.sensor_dr = V3SensorActuatorDR(
            self.num_envs,
            self.device,
            dr
            or V3SensorActuatorDRConfig(
                enabled=True,
                height_noise_std_m=0.015,
                patch_mask_prob=0.25,
                obs_lag_frames_range=(1, 2),
                blind_dropout_prob=0.35,
                seed=int(seed),
            ),
        )

        self._workers_n = max(0, min(int(workers), self.num_envs))
        self._conns: list[Any] = []
        self._procs: list[Any] = []
        self._slices: list[tuple[int, int]] = []
        self._local_worlds: list[V3CPUTerrainWorld] = []
        self._local_scanners: list[Any] = []
        self._local_cache: dict[tuple[int, str], tuple[V3CPUTerrainWorld, Any]] = {}
        self._local_centers = np.zeros((self.num_envs, 2), dtype=np.float64)

        if self._workers_n <= 1:
            self._workers_n = 0
            for i in range(self.num_envs):
                m_str = self.masses[i]
                w = V3CPUTerrainWorld(mass=m_str, tile_id="flat_micro", hot=False, arena=False, seed=int(seed) + i)
                sc = _build_fast_height_scanner(w)
                self._local_cache[(i, "flat_micro")] = (w, sc)
                self._local_worlds.append(w)
                self._local_scanners.append(sc)
        else:
            ctx = mp.get_context("spawn")
            base = self.num_envs // self._workers_n
            rem = self.num_envs % self._workers_n
            cur = 0
            for wi in range(self._workers_n):
                cnt = base + (1 if wi < rem else 0)
                if cnt == 0:
                    continue
                end = cur + cnt
                parent_c, child_c = ctx.Pipe()
                proc = ctx.Process(
                    target=_cpu_vec_worker_loop,
                    args=(child_c, self.masses[cur:end], int(seed) + 100 * wi),
                    daemon=True,
                )
                proc.start()
                child_c.close()
                self._conns.append(parent_c)
                self._procs.append(proc)
                self._slices.append((cur, end))
                cur = end

    def _apply_state(self, gi: int, st: Mapping[str, Any]) -> None:
        self.qpos[gi] = torch.from_numpy(st["qpos"])
        self.qvel[gi] = torch.from_numpy(st["qvel"])
        self.torso_com[gi] = torch.from_numpy(st["com"])
        self.torso_rot[gi] = torch.from_numpy(st["rot"])
        self.foot_pos[gi] = torch.from_numpy(st["fpos"])
        self.foot_up[gi] = torch.from_numpy(st["fup"])
        fl_t = torch.from_numpy(st["fl"])
        fn_t = torch.from_numpy(st["fn"])
        self.foot_load_sub[gi, 0] = fl_t
        self.foot_load_sub[gi, 1] = fl_t
        self.foot_normal_sub[gi, 0] = fn_t
        self.foot_normal_sub[gi, 1] = fn_t
        self.head_bill_force_sub[gi] = torch.from_numpy(st["hb"])
        self.other_force_sub[gi].fill_(float(st["other"]))
        self.self_pen_sub[gi].fill_(float(st["sp"]))
        self.rom_excess_sub[gi].fill_(float(st["rom"]))
        self.pos_power_sub[gi].fill_(float(st["pwr"]))
        self.thermal[gi] = torch.from_numpy(st["therm"])
        self.raw_height_scan[gi] = torch.from_numpy(st["scan"])
        self.invalid[gi] = bool(st["invalid"])
        self.overflow[gi] = 0

    def _pack_local(
        self,
        gi: int,
        w: V3CPUTerrainWorld,
        sc: Any,
        out: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cx, cy = float(self._local_centers[gi, 0]), float(self._local_centers[gi, 1])
        qpos = w.data.qpos.astype(np.float32).copy()
        qpos[0] += cx
        qpos[1] += cy
        qvel = w.data.qvel.astype(np.float32).copy()
        if out is not None:
            com = out["torso_com"].astype(np.float32).copy()
            rot = out["torso_rot"].astype(np.float32).copy()
            fpos = out["foot_pos"].astype(np.float32).copy()
            fup = out["foot_up"].astype(np.float32).copy()
            fl = out["foot_load"].astype(np.float32).copy()
            fn = out["foot_normal"].astype(np.float32).copy()
            hb = np.asarray(out["head_beak_substeps_n"], dtype=np.float32)
            hb = hb[:2] if hb.shape[0] >= 2 else np.pad(hb, (0, 2 - hb.shape[0]), mode="edge")
            other = float(out["other_force_n"])
            sp = float(out["self_penetration_min_m"])
            rom = float(out["rom_excess_all18"])
            pwr = float(out["positive_power_w"])
            therm = w.drive.thermal.astype(np.float32).copy()
        else:
            com = w.data.subtree_com[w.torso_id].astype(np.float32).copy()
            rot = w.data.xmat[w.torso_id].reshape(3, 3).astype(np.float32).copy()
            fpos = np.stack([w.data.xipos[b].astype(np.float32).copy() for b in w.feet_ids], axis=0)
            fup = np.array([float(w.data.xmat[b, 8]) for b in w.feet_ids], dtype=np.float32)
            fl = np.array([80.0, 80.0], dtype=np.float32)
            fn = np.array([80.0, 80.0], dtype=np.float32)
            hb = np.zeros(2, dtype=np.float32)
            other, sp, rom, pwr = 0.0, 0.0, 0.0, 0.0
            therm = w.drive.thermal.astype(np.float32).copy()
        com[0] += cx
        com[1] += cy
        fpos[:, 0] += cx
        fpos[:, 1] += cy
        scan = sc()
        return {
            "qpos": qpos,
            "qvel": qvel,
            "com": com,
            "rot": rot,
            "fpos": fpos,
            "fup": fup,
            "fl": fl,
            "fn": fn,
            "hb": hb,
            "other": other,
            "sp": sp,
            "rom": rom,
            "pwr": pwr,
            "therm": therm,
            "scan": scan,
            "invalid": not (np.isfinite(qpos).all() and np.isfinite(qvel).all()),
        }

    def reset(
        self,
        mask: torch.Tensor,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        *,
        tile_ids: torch.Tensor | None = None,
    ) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        if not bool(mask.any()):
            return
        idx_list = mask.nonzero().flatten().tolist()
        q_np = qpos.detach().cpu().numpy()
        v_np = qvel.detach().cpu().numpy()
        t_np = tile_ids.detach().cpu().numpy() if tile_ids is not None else np.zeros(self.num_envs, dtype=np.int32)

        if self._workers_n == 0:
            for gi in idx_list:
                t_spec = self.layout.tiles[int(t_np[gi])]
                cx, cy = t_spec.center_xy
                key = (gi, t_spec.tile_id)
                pair = self._local_cache.get(key)
                if pair is None:
                    w = V3CPUTerrainWorld(
                        mass=self.masses[gi],
                        tile_id=t_spec.tile_id,
                        hot=False,
                        arena=False,
                        seed=self.seed + gi,
                    )
                    pair = (w, _build_fast_height_scanner(w))
                    self._local_cache[key] = pair
                w, sc = pair
                self._local_worlds[gi] = w
                self._local_scanners[gi] = sc
                self._local_centers[gi, 0] = cx
                self._local_centers[gi, 1] = cy
                q_loc = q_np[gi].astype(np.float64).copy()
                q_loc[0] -= cx
                q_loc[1] -= cy
                w.reset(tile_id=t_spec.tile_id, qpos=q_loc, qvel=v_np[gi].astype(np.float64))
                self._apply_state(gi, self._pack_local(gi, w, sc, None))
        else:
            idx_set = set(idx_list)
            active_conns: list[tuple[int, int]] = []
            for wi, (s0, s1) in enumerate(self._slices):
                batch: list[tuple[int, str, float, float, np.ndarray, np.ndarray]] = []
                for gi in range(s0, s1):
                    if gi not in idx_set:
                        continue
                    t_spec = self.layout.tiles[int(t_np[gi])]
                    cx, cy = t_spec.center_xy
                    batch.append((gi - s0, t_spec.tile_id, cx, cy, q_np[gi], v_np[gi]))
                if batch:
                    self._conns[wi].send(("reset", batch))
                    active_conns.append((wi, s0))
            for wi, s0 in active_conns:
                for li, st in self._conns[wi].recv():
                    self._apply_state(s0 + li, st)

        self.sensor_dr.reset(mask, initial_scan=self.raw_height_scan)

    def step(
        self,
        targets: torch.Tensor,
        *,
        apply_sensor_dr: bool = True,
        apply_dynamic_perturb: bool = True,
        clear_wrench: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del apply_dynamic_perturb, clear_wrench
        t_np = targets.detach().cpu().numpy()
        if self._workers_n == 0:
            for gi in range(self.num_envs):
                w = self._local_worlds[gi]
                sc = self._local_scanners[gi]
                lo, hi = w.drive.ranges.T
                t_c = np.clip(t_np[gi].astype(np.float64), lo + 1e-7, hi - 1e-7)
                if abs(float(t_np[gi, V3_BEAK_AXIS])) < 1e-7:
                    t_c[V3_BEAK_AXIS] = 0.0
                out = w.step(t_c)
                self._apply_state(gi, self._pack_local(gi, w, sc, out))
        else:
            for wi, (s0, s1) in enumerate(self._slices):
                self._conns[wi].send(("step", t_np[s0:s1]))
            for wi, (s0, s1) in enumerate(self._slices):
                states = self._conns[wi].recv()
                for li, st in enumerate(states):
                    self._apply_state(s0 + li, st)

        if apply_sensor_dr:
            return self.sensor_dr.apply(self.raw_height_scan)
        valid = torch.ones((self.num_envs, 1), dtype=torch.float32)
        return valid, self.raw_height_scan.clone()

    def snapshot(self) -> dict[str, Any]:
        return {"qpos": self.qpos.clone(), "qvel": self.qvel.clone()}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.qpos.copy_(state["qpos"])
        self.qvel.copy_(state["qvel"])

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close",))
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            try:
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.terminate()
            except Exception:
                pass
        self._conns.clear()
        self._procs.clear()


class _WarmstartLocoTask(V3LocomotionTask):
    """V3LocomotionTask restricted to gentle warmstart categories (flat_micro + slopes_multi + friction/DR)."""

    def __init__(
        self,
        world: Any,
        *,
        cat_weights: Mapping[str, float] | None = None,
        episode_s: float = 9.0,
        action_gain: float = LOCO_ACTION_GAIN,
        knee_bend: float = LOCO_KNEE_BEND,
        phase_hz: float = LOCO_PHASE_HZ,
        seed: int = 17,
    ) -> None:
        weights_map = dict(cat_weights) if cat_weights is not None else dict(_DEFAULT_REFINE_CATS)
        w_vec = [float(weights_map.get(c, 0.0)) for c in V3_TERRAIN_CATEGORIES]
        w_sum = sum(w_vec)
        if w_sum <= 0.0:
            raise ValueError("Warmstart category weights must sum to > 0")
        self._fixed_cat_probs = torch.tensor([v / w_sum for v in w_vec], dtype=torch.float32)
        super().__init__(
            world,
            episode_s=episode_s,
            action_gain=action_gain,
            knee_bend=knee_bend,
            phase_hz=phase_hz,
            init_curr_level=0.35,
            seed=seed,
        )

    @torch.no_grad()
    def reset(self, mask: torch.Tensor, *, stagger_phase: bool = False) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m = int(idx.numel())
        cat_sel = torch.multinomial(self._fixed_cat_probs.to(self.dev), m, replacement=True, generator=self.rng)

        poses = self.world.qpos.clone()
        vels = self.world.qvel.clone()
        masses_sel = self.env_mass_id[idx]

        q_new = self.base_qpos_by_mass[masses_sel].clone()
        v_new = torch.zeros((m, self.world.qvel.shape[1]), dtype=torch.float32, device=self.dev)
        yaws = torch.zeros(m, dtype=torch.float32, device=self.dev)
        side_off = torch.zeros(m, dtype=torch.float32, device=self.dev)

        for ci in range(len(V3_TERRAIN_CATEGORIES)):
            cm = cat_sel == ci
            k = int(cm.sum().item())
            if k == 0:
                continue
            sp = self.cat_spawns[ci]
            pick = torch.randint(0, sp.shape[0], (k,), device=self.dev, generator=self.rng)
            rows = sp[pick]
            jx = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 5]
            jy = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 5]
            jyaw = (2.0 * torch.rand(k, device=self.dev, generator=self.rng) - 1.0) * rows[:, 4]
            cx, cy = self.cat_center_xy[ci, 0], self.cat_center_xy[ci, 1]
            q_new[cm, 0] = cx + rows[:, 0] + jx
            q_new[cm, 1] = cy + rows[:, 1] + jy
            q_new[cm, 2] = rows[:, 2] + self.base_qpos_by_mass[masses_sel[cm], 2]
            yaw_k = rows[:, 3] + jyaw
            half = 0.5 * yaw_k
            q_new[cm, 3:7] = torch.stack(
                (torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)),
                dim=-1,
            )
            yaws[cm] = rows[:, 3]
            side_off[cm] = rows[:, 1]

        poses[idx] = q_new
        vels[idx] = v_new
        tile_ids_all = torch.zeros(self.num_envs, dtype=torch.int32, device=self.dev)
        tile_ids_all[idx] = self.cat_to_world_tile[cat_sel].to(torch.int32)
        self.world.reset(mask, poses, vels, tile_ids=tile_ids_all)

        self.age[idx] = 0
        self.env_cat_id[idx] = cat_sel
        self.lane_target_yaw[idx] = yaws
        self.lane_side_offset[idx] = side_off
        fwd_rst = self.world.torso_rot[idx, :2, 0]
        self.target_yaw[idx] = torch.atan2(fwd_rst[:, 1], fwd_rst[:, 0])
        if stagger_phase:
            self.phase[idx] = 2.0 * math.pi * torch.rand(m, device=self.dev, generator=self.rng)
        else:
            self.phase[idx] = torch.where(
                torch.rand(m, device=self.dev, generator=self.rng) < 0.5,
                torch.zeros(m, device=self.dev),
                torch.full((m,), math.pi, device=self.dev),
            )

        self.previous[idx] = self.encoded_center.expand(m, -1)
        self.last_target[idx] = self.center.expand(m, -1)
        self.prev_target_delta[idx] = 0.0
        self.prev_com[idx] = self.world.torso_com[idx]
        self.com_vel_world[idx] = 0.0
        self.filtered_vel[idx] = 0.0
        self.com_xy_hist[idx] = self.world.torso_com[idx, None, :2].expand(m, self.com_xy_hist.shape[1], 2)
        self.prev_foot_xy[idx] = self.world.foot_pos[idx, :, :2]
        self.prev_foot_contact[idx] = True
        self.stance_ticks[idx] = 2
        self.air_ticks[idx] = 0
        self.cur_clean_air_ticks[idx] = 0
        self.peak_clean_air_ticks[idx] = 0
        self.peak_swing_clear[idx] = 0.0
        self.last_stance_ticks[idx] = 16
        self.last_td_side[idx] = -1
        self.step_ema[idx] = 0.0
        self.stately_step_ema[idx] = 0.55
        self.phase_lock_ema[idx] = 0.55
        self.hb_streak[idx] = 0
        self.ep_rom_clean[idx] = True
        self.ep_sp_clean[idx] = True
        self.ep_hb_clean[idx] = True

        blind = self._current_blind_mask()
        valid_now = (~blind).float().unsqueeze(-1)
        scan_now = torch.where(valid_now > 0.5, self.world.raw_height_scan, torch.zeros_like(self.world.raw_height_scan))
        self.extero_valid[idx] = valid_now[idx]
        self.actor_scan[idx] = scan_now[idx]

        self._sample_command_segments(mask)
        frames = self._frame()
        self.history[idx] = frames[idx, None]


def refine_v3_loco_warmstart_cpu(
    bc_ckpt: Path | str,
    out_dir: Path | str,
    *,
    num_envs: int = 64,
    workers: int = 16,
    updates: int = 120,
    horizon: int = 48,
    critic_warmup: int = 15,
    action_gain: float = LOCO_ACTION_GAIN,
    knee_bend: float = LOCO_KNEE_BEND,
    phase_hz: float = LOCO_PHASE_HZ,
    init_std: float = 0.075,
    lr: float = 7e-5,
    blind_dropout: float = 0.35,
    cat_weights: Mapping[str, float] | None = None,
    seed: int = 17,
) -> dict[str, Any]:
    """Refine Stage-1 V2->V3 BC actor in 100 Hz V3 CPU physics for stately big-stride speed + slope readiness."""
    out = Path(out_dir)
    refine_dir = out / "cpu_refine"
    refine_dir.mkdir(parents=True, exist_ok=True)

    dr_cfg = V3SensorActuatorDRConfig(
        enabled=True,
        height_noise_std_m=0.015,
        patch_mask_prob=0.25,
        obs_lag_frames_range=(1, 2),
        blind_dropout_prob=float(blind_dropout),
        seed=int(seed),
    )
    world = V3CPULocoVectorWorld(int(num_envs), workers=int(workers), dr=dr_cfg, seed=int(seed))
    if int(workers) > 1:
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    try:
        task = _WarmstartLocoTask(
            world,
            cat_weights=cat_weights,
            episode_s=9.0,
            action_gain=float(action_gain),
            knee_bend=float(knee_bend),
            phase_hz=float(phase_hz),
            seed=int(seed),
        )
        init_for_ppo = Path(bc_ckpt)
        if int(critic_warmup) > 0:
            # Warm up the asymmetric privileged critic cleanly with frozen actor (zero stale actor Adam momentum)
            cw_cfg = V3PPOConfig(
                total_updates=int(critic_warmup),
                horizon=int(horizon),
                seed=int(seed),
                device="cpu",
                skill="locomotion",
                hidden_dims=(512, 384, 256),
                activation="elu",
                obs_normalization=True,
                init_std=float(init_std),
                min_std=0.025,
                max_std=0.18,
                clip_param=0.15,
                num_learning_epochs=4,
                num_mini_batches=4,
                entropy_coef_start=1e-6,
                entropy_coef_end=1e-6,
                schedule="fixed",
                gamma=0.992,
                learning_rate=5e-4,
                actor_scan_init_scale=None,
                freeze_actor_extero=False,
                use_symmetry=False,
                watchdog_enabled=False,
            )
            obs_cw = task.observe()
            ppo_cw = build_v3_ppo(task, cw_cfg, obs_cw)
            load_v3_weights(
                ppo_cw,
                bc_ckpt,
                init_std=float(init_std),
                actor_scan_init_scale=None,
                freeze_actor_extero=False,
            )
            for p in ppo_cw.actor.parameters():
                p.requires_grad_(False)
            ppo_cw.actor.eval()
            ppo_cw.critic.train()
            last_vl = 0.0
            for cw_u in range(1, int(critic_warmup) + 1):
                with torch.no_grad():
                    for _ in range(int(horizon)):
                        act_cw = ppo_cw.act(obs_cw)
                        obs_cw, term_cw, rew_cw, done_cw, to_cw, _ = task.step(act_cw)
                        boot_cw = ppo_cw.critic(term_cw).squeeze(-1)
                        ppo_cw.process_env_step(obs_cw, rew_cw + ppo_cw.gamma * boot_cw * to_cw, done_cw, {})
                    ppo_cw.compute_returns(obs_cw)
                cw_losses = ppo_cw.update()
                last_vl = float(cw_losses.get("value", 0.0))
                if cw_u == 1 or cw_u % 5 == 0 or cw_u == int(critic_warmup):
                    print(f"[CRITIC-WARMUP {cw_u:02d}/{int(critic_warmup)}] value_loss={last_vl:.2f}", flush=True)
            for p in ppo_cw.actor.parameters():
                p.requires_grad_(True)
            warmed_init = refine_dir / "critic_warmed_init.pt"
            torch.save(
                {
                    "actor_state_dict": ppo_cw.actor.state_dict(),
                    "critic_state_dict": ppo_cw.critic.state_dict(),
                    "meta": {"critic_warmup_updates": int(critic_warmup), "final_value_loss": last_vl},
                },
                warmed_init,
            )
            init_for_ppo = warmed_init

        cfg = V3PPOConfig(
            total_updates=int(updates),
            horizon=int(horizon),
            seed=int(seed),
            device="cpu",
            skill="locomotion",
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=float(init_std),
            min_std=0.025,
            max_std=0.18,
            clip_param=0.15,
            num_learning_epochs=4,
            entropy_coef_start=0.0008,
            entropy_coef_end=0.0002,
            schedule="fixed",
            gamma=0.992,
            learning_rate=float(lr),
            actor_scan_init_scale=None,  # Preserve Stage-1 initialized non-zero extero columns
            actor_scan_weight_decay=1e-4,
            freeze_actor_extero=False,
            use_symmetry=True,
            symmetry_mirror_loss_coeff=0.15,
            checkpoint_interval=max(1, min(40, int(updates))),
            export_interval=max(1, min(40, int(updates))),
            best_warmup_updates=min(15, max(1, int(updates) // 4)),
            critic_warmup_updates=0,
            watchdog_enabled=False,
            primary_metric_key="primary_metric_mean",
        )
        res = run_v3_ppo_loop(
            task,
            task.actions,
            refine_dir,
            cfg,
            init_weights_path=init_for_ppo,
            symmetry_fn=locomotion_symmetry_augment,
            metadata={
                "stage": "v2_to_v3_bc_cpu_refine",
                "bc_source": str(bc_ckpt),
                "action_gain": float(action_gain),
                "knee_bend_rad": float(knee_bend),
                "phase_hz": float(phase_hz),
                "blind_dropout": float(blind_dropout),
            },
        )

        # Pick best_resume.pt if available and stronger, else final resume.pt
        best_ckpt = refine_dir / "best_resume.pt"
        final_ckpt = refine_dir / "resume.pt"
        src_ckpt = best_ckpt if best_ckpt.is_file() else final_ckpt
        loaded = torch.load(src_ckpt, map_location="cpu", weights_only=False)
        actor_sd = loaded["ppo"]["actor_state_dict"]

        # Verify extero columns remain strictly non-zero
        w0 = next(
            v
            for k, v in actor_sd.items()
            if isinstance(v, torch.Tensor) and "mlp" in k and v.ndim == 2 and v.shape[1] == V3_OBS_DIM
        )
        extero_std = float(w0[:, V3_EXTERO_AND_SCAN_SLICE].std().item())
        extero_max = float(w0[:, V3_EXTERO_AND_SCAN_SLICE].abs().max().item())
        if extero_max <= 1e-6:
            raise RuntimeError("Refined actor extero columns collapsed to zero!")

        # Build clean actor-only init_weights.pt loadable by v3/common/ppo_v3.load_v3_weights
        init_ckpt = out / "init_weights.pt"
        actor_onnx = out / "actor.onnx"
        policy_json = out / "policy_v3.json"
        meta = {
            "skill": "locomotion",
            "stage": "v2_to_v3_bc_refined",
            "bc_source": str(bc_ckpt),
            "refine_source": str(src_ckpt),
            "refine_updates": int(res["last_update"]),
            "best_update": res.get("best_update"),
            "best_metric": res.get("best_metric"),
            "action_gain": float(action_gain),
            "knee_bend_rad": float(knee_bend),
            "phase_hz": float(phase_hz),
            "extero_weight_std": extero_std,
            "extero_weight_max_abs": extero_max,
        }
        torch.save({"actor_state_dict": actor_sd, "meta": meta}, init_ckpt)

        # Export matching ONNX directly from actor_sd via MLPModel
        from rsl_rl.models import MLPModel

        obs_sample = task.observe()["actor"][: min(16, int(num_envs))].cpu()
        td_s = TensorDict({"actor": obs_sample}, batch_size=[obs_sample.shape[0]])
        dist_cfg = {"class_name": "GaussianDistribution", "init_std": float(init_std), "std_type": "log"}
        actor = MLPModel(
            td_s,
            {"actor": ["actor"]},
            "actor",
            V3_N_JOINTS,
            hidden_dims=[512, 384, 256],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=dist_cfg,
        )
        actor.load_state_dict(actor_sd, strict=True)
        actor.eval()
        export_v3_onnx(actor, task.actions, actor_onnx, obs_sample, metadata=meta, receipt_path=policy_json)

        summary = {
            "ckpt_path": str(init_ckpt),
            "ckpt_sha256": _sha256_file(init_ckpt),
            "onnx_path": str(actor_onnx),
            "onnx_sha256": _sha256_file(actor_onnx),
            "receipt_path": str(policy_json),
            "refine_updates": int(res["last_update"]),
            "best_update": res.get("best_update"),
            "best_metric": res.get("best_metric"),
            "extero_weight_std": extero_std,
            "extero_weight_max_abs": extero_max,
        }
        write_json(out / "warmstart_summary.json", summary)
        print("[LOCO-REFINE-DONE]", json.dumps(summary, indent=2), flush=True)
        return summary
    finally:
        world.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", type=Path, default=default_teacher_onnx())
    ap.add_argument("--omni-teacher", type=Path, default=None)
    ap.add_argument("--include-crouch-demos", action="store_true")
    ap.add_argument("--arch", choices=V3_PPO_ARCHS, default="perceptive_conv2d")
    ap.add_argument("--out-dir", type=Path, default=v3_artifacts_root() / "locomotion" / "walk_v3_s13_bc")
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--ticks-per-episode", type=int, default=260)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--action-gain", type=float, default=LOCO_ACTION_GAIN)
    ap.add_argument("--knee-bend", type=float, default=LOCO_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=LOCO_PHASE_HZ)
    ap.add_argument("--v2-vx-scale", type=float, default=1.35)
    ap.add_argument("--init-std", type=float, default=0.06)
    ap.add_argument("--extero-init-scale", type=float, default=0.06)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--skip-bc", action="store_true")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--refine-updates", type=int, default=0)
    ap.add_argument("--refine-envs", type=int, default=64)
    ap.add_argument("--refine-workers", type=int, default=16)
    ap.add_argument("--refine-horizon", type=int, default=48)
    ap.add_argument("--refine-critic-warmup", type=int, default=15)
    ap.add_argument("--refine-lr", type=float, default=7e-5)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    bc_npz = out / "bc_dataset_v3.npz"
    if not args.skip_collect or not bc_npz.is_file():
        collect_v3_loco_teacher_demos(
            args.teacher,
            bc_npz,
            omni_teacher_onnx=args.omni_teacher,
            include_crouch_demos=bool(args.include_crouch_demos),
            n_episodes=int(args.episodes),
            ticks_per_episode=int(args.ticks_per_episode),
            action_gain=float(args.action_gain),
            knee_bend=float(args.knee_bend),
            phase_hz=float(args.phase_hz),
            v2_vx_scale=float(args.v2_vx_scale),
            mirror_augment=not bool(args.no_mirror),
            workers=int(args.workers),
            seed=int(args.seed),
        )

    do_refine = int(args.refine_updates) > 0
    bc_ckpt = out / ("bc_init_weights.pt" if do_refine else "init_weights.pt")
    if not args.skip_bc or not bc_ckpt.is_file():
        res = train_v3_loco_bc_warmstart(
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
            save_as_final=not do_refine,
        )
    else:
        res = {"ckpt_path": str(bc_ckpt)}

    if do_refine:
        res = refine_v3_loco_warmstart_cpu(
            bc_ckpt,
            out,
            num_envs=int(args.refine_envs),
            workers=int(args.refine_workers),
            updates=int(args.refine_updates),
            horizon=int(args.refine_horizon),
            critic_warmup=int(args.refine_critic_warmup),
            action_gain=float(args.action_gain),
            knee_bend=float(args.knee_bend),
            phase_hz=float(args.phase_hz),
            init_std=float(args.init_std),
            lr=float(args.refine_lr),
            seed=int(args.seed),
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
