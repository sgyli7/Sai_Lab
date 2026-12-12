"""Pre-computed multi-level settled standup fixture bank for 4-dir x 4-corner reverse curriculum PPO."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import NativeWorld, write_json
from ...standup import ContactTrace, DIRECTIONS
from ..common.abi import shared_artifacts_root

DIRECTIONS_LIST = tuple(DIRECTIONS.keys())  # ("front", "back", "left", "right")
CORNERS = tuple((m, hot) for m in ("light", "heavy") for hot in (False, True))
TIER_NAMES = ("tier0_stand_crouch", "tier1_deep_tilt", "tier2_head_unloaded", "tier3_full_fall")
DEFAULT_FIXTURES_PATH = shared_artifacts_root() / "standup" / "standup_fixtures_v2.npz"


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _measure_snapshot(world: NativeWorld, snap: dict[str, Any]) -> dict[str, Any]:
    """Measure exact t=0 contact load, xipos_z, com_z, init_excess, init_self_pen, thermal."""
    world.restore(snap)
    ct = ContactTrace(world)
    lo, hi = np.asarray(world.spec.hard_ranges, dtype=np.float64).T
    init_q = world.data.qpos[world.spec.qpos_adr].copy()
    init_excess = np.maximum(0.0, np.maximum(lo - init_q, init_q - hi)).astype(np.float32)

    m, d = world.model, world.data
    pre_sp = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if m.geom_bodyid[c.geom1] != 0 and m.geom_bodyid[c.geom2] != 0:
            pre_sp = min(pre_sp, float(c.dist))

    cmd_lo, cmd_hi = np.asarray(world.spec.command_ranges, dtype=np.float64).T
    hold_tgt = np.clip(init_q, cmd_lo, cmd_hi)
    world.step(hold_tgt, observer=ct)
    world.restore(snap)

    row0 = ct.rows[0]
    init_hb = float(row0[1] + row0[2])
    init_xipos_z = float(world.data.xipos[world.model.body("torso").id, 2])
    init_com_z = float(world.data.subtree_com[world.model.body("torso").id, 2])
    thermal = np.asarray(world.drive.checkpoint_state()["thermal"], dtype=np.float32)
    return {
        "qpos": world.data.qpos.astype(np.float32).copy(),
        "qvel": world.data.qvel.astype(np.float32).copy(),
        "thermal": thermal,
        "init_xipos_z": np.float32(init_xipos_z),
        "init_com_z": np.float32(init_com_z),
        "init_hb": np.float32(init_hb),
        "init_excess": init_excess,
        "init_self_pen": np.float32(pre_sp),
    }


def _settle_fall_pose(
    world: NativeWorld,
    direction: str,
    rng: np.random.Generator,
    *,
    tilt_deg: float,
    cross_deg: float,
    max_ticks: int = 500,
) -> dict[str, Any] | None:
    """Drop and settle a randomized fall pose on CPU MuJoCo 3.15.0."""
    axis, sign = DIRECTIONS[direction]
    world.reset()
    stand = np.asarray(world.spec.stand, dtype=np.float64)
    targets = stand[world.spec.qpos_adr].copy()
    limits = np.asarray(world.spec.hard_ranges, dtype=np.float64)

    q = world.data.qpos.copy()
    yaw = float(rng.uniform(-math.pi, math.pi))

    q_tilt = np.zeros(4, dtype=np.float64)
    half = math.radians(tilt_deg) * 0.5
    q_tilt[0] = math.cos(half)
    q_tilt[axis] = sign * math.sin(half)

    other_axis = 1 if axis == 2 else 2
    q_cross = np.zeros(4, dtype=np.float64)
    chalf = math.radians(cross_deg) * 0.5
    q_cross[0] = math.cos(chalf)
    q_cross[other_axis] = math.sin(chalf)

    q_yaw = np.array([math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)], dtype=np.float64)
    q[3:7] = _quat_mul_wxyz(q_yaw, _quat_mul_wxyz(q_tilt, q_cross))
    q[world.spec.qpos_adr] = np.clip(
        targets + rng.uniform(-0.08, 0.08, len(targets)),
        limits[:, 0] + 0.002,
        limits[:, 1] - 0.002,
    )

    m = world.model
    tmp = mujoco.MjData(m)
    tmp.qpos[:] = q
    mujoco.mj_forward(m, tmp)
    floor = m.geom("ground").id
    gaps = [
        mujoco.mj_geomDistance(m, tmp, floor, g, 5.0, None)
        for g in range(m.ngeom)
        if g != floor
        and (
            (m.geom_contype[g] & m.geom_conaffinity[floor])
            or (m.geom_conaffinity[g] & m.geom_contype[floor])
        )
    ]
    q[2] += 0.010 - min(gaps)
    world.reset(qpos=q, qvel=np.zeros(m.nv))

    ct = ContactTrace(world)
    for _ in range(max_ticks):
        world.step(targets, observer=ct)
        if len(ct.rows) < 100:
            continue
        a = np.asarray(ct.rows[-50:])
        if np.all(
            (a[:, 10] < 0.035)
            & (a[:, 11] < 0.18)
            & (a[:, 1:6].sum(axis=1) > 5.0)
            & (a[:, 7] < 0.65)
        ):
            return world.snapshot()
    return None


def _collect_roll_bridges(
    world: NativeWorld,
    d_name: str,
    rng: np.random.Generator,
    cmd_lo: np.ndarray,
    cmd_hi: np.ndarray,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Capture head-unloaded mid-roll (Tier 2) and post-roll catch (Tier 1) states from settled falls."""
    snap0 = _settle_fall_pose(
        world,
        d_name,
        rng,
        tilt_deg=80.0 + float(rng.uniform(-8.0, 8.0)),
        cross_deg=float(rng.uniform(-5.0, 5.0)),
        max_ticks=500,
    )
    if snap0 is None:
        return None, None

    world.restore(snap0)
    tyz0 = float(world.data.xmat[1].reshape(3, 3)[2, 1])

    roll_l = np.clip(
        [0.45, -0.40, -0.38, -1.45, 0.32, 0.0, 0.15, -0.18, 2.50, 0.0, -0.45, 0.0, -0.15, -0.36, -1.20, -1.85, 0.0, 0.0],
        cmd_lo,
        cmd_hi,
    )
    roll_r = np.clip(
        [-0.45, -0.40, -0.38, -1.45, -0.32, 0.0, 0.15, 0.36, 1.20, 1.85, 0.0, 0.0, -0.15, 0.18, -2.50, 0.0, 0.45, 0.0],
        cmd_lo,
        cmd_hi,
    )
    belly_l = np.clip(
        [0.45, -0.40, -0.38, -1.45, 0.32, 0.0, 0.20, 0.36, -2.40, 1.85, -0.45, 0.0, 0.25, 0.18, 1.00, -0.20, -0.45, 0.0],
        cmd_lo,
        cmd_hi,
    )
    push_back = np.clip(
        [0.0, 0.65, 0.12, 0.30, 0.0, 0.0, 0.0, 0.12, -2.75, 1.88, -0.82, 0.0, 0.0, -0.12, 2.75, -1.88, 0.82, 0.0],
        cmd_lo,
        cmd_hi,
    )

    ct = ContactTrace(world)
    mid_cands: list[dict[str, Any]] = []
    high_cands: list[dict[str, Any]] = []

    if d_name == "back":
        mid_cands.append(snap0)
        q0 = np.clip(world.data.qpos[world.spec.qpos_adr], cmd_lo, cmd_hi)
        for k in range(55):
            a = min(1.0, (k + 1) / 14.0)
            cmd = (1.0 - a) * q0 + a * push_back
            cmd[5] = 0.0
            world.step(cmd, observer=ct)
            up = float(ct.rows[-1][7])
            hb = float(ct.rows[-1][1] + ct.rows[-1][2])
            if 0.60 <= up < 0.74 and hb < 1.0:
                mid_cands.append(world.snapshot())
            elif up >= 0.74 and hb < 1.0:
                high_cands.append(world.snapshot())
                if up >= 0.88:
                    break
        c_sq = np.clip(resting_center(world.spec, float(rng.uniform(1.15, 1.45))), cmd_lo, cmd_hi)
        for _ in range(18):
            world.step(c_sq, observer=ct)
            up = float(ct.rows[-1][7])
            hb = float(ct.rows[-1][1] + ct.rows[-1][2])
            if up >= 0.72 and hb < 1.0:
                high_cands.append(world.snapshot())
    else:
        if abs(tyz0) < 0.25:
            for _ in range(42):
                world.step(belly_l, observer=ct)
                up = float(ct.rows[-1][7])
                hb = float(ct.rows[-1][1] + ct.rows[-1][2])
                if -0.25 <= up <= 0.70 and hb < 1.0:
                    mid_cands.append(world.snapshot())
        cmd_roll = roll_r if (d_name == "right" or tyz0 > 0.25) else roll_l
        for _ in range(60):
            world.step(cmd_roll, observer=ct)
            up = float(ct.rows[-1][7])
            hb = float(ct.rows[-1][1] + ct.rows[-1][2])
            if -0.20 <= up <= 0.70 and hb < 1.0:
                mid_cands.append(world.snapshot())
            elif up >= 0.72 and hb < 1.0:
                high_cands.append(world.snapshot())
                if up >= 0.90:
                    break
        if high_cands:
            c_sq = np.clip(resting_center(world.spec, float(rng.uniform(1.25, 1.55))), cmd_lo, cmd_hi)
            c_sq[1], c_sq[3] = 0.25, 0.15
            for _ in range(12):
                world.step(c_sq, observer=ct)
                up = float(ct.rows[-1][7])
                hb = float(ct.rows[-1][1] + ct.rows[-1][2])
                if up >= 0.72 and hb < 1.0:
                    high_cands.append(world.snapshot())

    def _pick_clean(cands: list[dict[str, Any]], *, prefer_last: bool) -> dict[str, Any] | None:
        ordered = list(reversed(cands)) if prefer_last else cands[len(cands) // 2 :] + cands[: len(cands) // 2]
        best_any: tuple[float, float, dict[str, Any]] | None = None
        for s in ordered[:12]:
            m = _measure_snapshot(world, s)
            ex_max = float(m["init_excess"].max())
            sp_val = float(m["init_self_pen"])
            if m["init_hb"] < 1.5 and sp_val >= -1e-6 and ex_max <= 0.008:
                return s
            if m["init_hb"] < 1.5 and (best_any is None or (sp_val - 0.1 * ex_max) > (best_any[0] - 0.1 * best_any[1])):
                best_any = (sp_val, ex_max, s)
        if best_any is not None and best_any[0] >= -5e-4 and best_any[1] <= 0.035:
            return best_any[2]
        return None

    return _pick_clean(high_cands, prefer_last=True), _pick_clean(mid_cands, prefer_last=False)


def _collect_straight_sit_bridge(
    world: NativeWorld,
    d_name: str,
    rng: np.random.Generator,
    cmd_lo: np.ndarray,
    cmd_hi: np.ndarray,
) -> dict[str, Any] | None:
    """Capture a settled head-unloaded pelvis-sit with straight/semi-extended legs (teaches knee-tuck -> stand)."""
    snap0 = _settle_fall_pose(
        world,
        d_name,
        rng,
        tilt_deg=80.0 + float(rng.uniform(-6.0, 6.0)),
        cross_deg=float(rng.uniform(-5.0, 5.0)),
        max_ticks=500,
    )
    if snap0 is None:
        return None
    world.restore(snap0)
    tyz0 = float(world.data.xmat[1].reshape(3, 3)[2, 1])
    sit_l = np.clip(
        [0.10, -0.32, -0.05, -0.15, 0.0, 0.0, 0.05, 0.08, -1.62, 0.05, 0.05, -0.06, -0.08, -0.13, 1.32, -0.05, -0.03, 0.0],
        cmd_lo,
        cmd_hi,
    )
    sit_r = np.clip(
        [-0.10, -0.32, -0.05, -0.15, 0.0, 0.0, 0.08, 0.13, -1.32, 0.05, 0.03, 0.0, -0.05, -0.08, 1.62, -0.05, -0.05, 0.06],
        cmd_lo,
        cmd_hi,
    )
    roll_l = np.clip(
        [0.45, -0.40, -0.38, -1.45, 0.32, 0.0, 0.15, -0.18, 2.50, 0.0, -0.45, 0.0, -0.15, -0.36, -1.20, -1.85, 0.0, 0.0],
        cmd_lo,
        cmd_hi,
    )
    roll_r = np.clip(
        [-0.45, -0.40, -0.38, -1.45, -0.32, 0.0, 0.15, 0.36, 1.20, 1.85, 0.0, 0.0, -0.15, 0.18, -2.50, 0.0, 0.45, 0.0],
        cmd_lo,
        cmd_hi,
    )
    use_r = (d_name == "right") or (tyz0 > 0.25)
    ct = ContactTrace(world)
    for _ in range(45):
        world.step(roll_r if use_r else roll_l, observer=ct)
        if float(ct.rows[-1][7]) >= 0.72 and float(ct.rows[-1][1] + ct.rows[-1][2]) < 1.0:
            break
    c_sit = sit_r if use_r else sit_l
    best: dict[str, Any] | None = None
    for k in range(35):
        world.step(c_sit, observer=ct)
        if k < 15:
            continue
        up = float(ct.rows[-1][7])
        hb = float(ct.rows[-1][1] + ct.rows[-1][2])
        if up >= 0.72 and hb < 1.0:
            s = world.snapshot()
            m = _measure_snapshot(world, s)
            if float(m["init_self_pen"]) >= -2e-4 and float(m["init_excess"].max()) <= 0.008:
                best = s
    return best


def _build_corner_fixtures(args: tuple[int, str, bool, int]) -> list[dict[str, Any]]:
    corner_id, mass, hot, trials_per_cell = args
    world = NativeWorld(mass, hot)
    cmd_lo, cmd_hi = np.asarray(world.spec.command_ranges, dtype=np.float64).T
    hard_lo, hard_hi = np.asarray(world.spec.hard_ranges, dtype=np.float64).T
    records: list[dict[str, Any]] = []

    def add_record(tier: int, dir_id: int, snap: dict[str, Any]) -> None:
        m = _measure_snapshot(world, snap)
        m["tier"] = np.int32(tier)
        m["dir_id"] = np.int32(dir_id)
        m["corner_id"] = np.int32(corner_id)
        records.append(m)

    # Tier 0: stand perturbations & mild crouches (8 poses per corner)
    rng0 = np.random.default_rng(np.random.SeedSequence([55100, corner_id]))
    for idx in range(4):
        q = world.spec.stand.copy()
        yaw = float(rng0.uniform(-math.pi, math.pi))
        roll = float(rng0.uniform(-0.04, 0.04))
        pitch = float(rng0.uniform(-0.04, 0.04))
        q[3:7] = _quat_from_euler(roll, pitch, yaw)
        q[world.spec.qpos_adr] = np.clip(
            q[world.spec.qpos_adr] + rng0.uniform(-0.025, 0.025, 18),
            hard_lo + 0.002,
            hard_hi - 0.002,
        )
        q[world.spec.qpos_adr[5]] = 0.0
        world.reset(qpos=q)
        for _ in range(10):
            world.step(world.spec.neutral)
        add_record(0, 0, world.snapshot())

    for kb in (0.25, 0.45, 0.65, 0.85):
        c = resting_center(world.spec, kb)
        q = preserve_footprint(world.spec, mass, c)
        yaw = float(rng0.uniform(-math.pi, math.pi))
        q[3:7] = _quat_from_euler(0.0, 0.0, yaw)
        world.reset(qpos=q)
        for _ in range(15):
            world.step(np.clip(c, cmd_lo, cmd_hi))
        add_record(0, 1, world.snapshot())

    # Tier 1 & Tier 2: deep planted squats + genuine mid-roll & post-roll recovery bridges
    rng1 = np.random.default_rng(np.random.SeedSequence([55101, corner_id]))
    for kb in (1.05, 1.25, 1.45, 1.65):
        c = resting_center(world.spec, kb)
        q = preserve_footprint(world.spec, mass, c)
        yaw = float(rng1.uniform(-math.pi, math.pi))
        q[3:7] = _quat_from_euler(0.0, 0.0, yaw)
        world.reset(qpos=q)
        for _ in range(20):
            world.step(np.clip(c, cmd_lo, cmd_hi))
        add_record(1, 0, world.snapshot())

    for d_id, d_name in enumerate(DIRECTIONS_LIST):
        t1_added = 0
        for idx in range(4):
            rng2 = np.random.default_rng(np.random.SeedSequence([55108, d_id, corner_id, idx]))
            s_t1, s_t2 = _collect_roll_bridges(world, d_name, rng2, cmd_lo, cmd_hi)

            if t1_added < 3:
                if s_t1 is not None:
                    add_record(1, d_id, s_t1)
                else:
                    c_fb = resting_center(world.spec, float(rng1.uniform(1.20, 1.60)))
                    q_fb = preserve_footprint(world.spec, mass, c_fb)
                    q_fb[3:7] = _quat_from_euler(0.0, 0.0, float(rng2.uniform(-math.pi, math.pi)))
                    world.reset(qpos=q_fb)
                    for _ in range(15):
                        world.step(np.clip(c_fb, cmd_lo, cmd_hi))
                    add_record(1, d_id, world.snapshot())
                t1_added += 1

            if s_t2 is not None:
                add_record(2, d_id, s_t2)
            elif d_name == "back":
                snap_b = _settle_fall_pose(
                    world,
                    "back",
                    rng2,
                    tilt_deg=80.0 + float(rng2.uniform(-8.0, 8.0)),
                    cross_deg=float(rng2.uniform(-5.0, 5.0)),
                    max_ticks=500,
                )
                assert snap_b is not None
                add_record(2, d_id, snap_b)
            else:
                c_fb2 = resting_center(world.spec, 1.55)
                q_fb2 = preserve_footprint(world.spec, mass, c_fb2)
                q_fb2[3:7] = _quat_from_euler(0.0, 0.0, float(rng2.uniform(-math.pi, math.pi)))
                world.reset(qpos=q_fb2)
                for _ in range(15):
                    world.step(np.clip(c_fb2, cmd_lo, cmd_hi))
                add_record(2, d_id, world.snapshot())

    # Ensure Tier 2 also directly trains straight-leg pelvis-sit & settled back-fall escapes per corner
    for d_id, d_name in ((0, "front"), (2, "left"), (3, "right")):
        rng_s = np.random.default_rng(np.random.SeedSequence([55112, d_id, corner_id]))
        s_sit = _collect_straight_sit_bridge(world, d_name, rng_s, cmd_lo, cmd_hi)
        if s_sit is not None:
            add_record(2, d_id, s_sit)
    for b_idx in range(2):
        rng_b = np.random.default_rng(np.random.SeedSequence([55113, corner_id, b_idx]))
        snap_b = _settle_fall_pose(
            world,
            "back",
            rng_b,
            tilt_deg=80.0 + float(rng_b.uniform(-8.0, 8.0)),
            cross_deg=float(rng_b.uniform(-6.0, 6.0)),
            max_ticks=500,
        )
        if snap_b is not None:
            add_record(2, 1, snap_b)

    # Tier 3: full settled 80±10 deg fall fixtures (disjoint seed from gait_checks.py!)
    for d_id, d_name in enumerate(DIRECTIONS_LIST):
        for idx in range(trials_per_cell):
            rng3 = np.random.default_rng(np.random.SeedSequence([55109, d_id, corner_id, idx]))
            snap = _settle_fall_pose(
                world,
                d_name,
                rng3,
                tilt_deg=80.0 + float(rng3.uniform(-10.0, 10.0)),
                cross_deg=float(rng3.uniform(-8.0, 8.0)),
                max_ticks=500,
            )
            if snap is None:
                # Retry once with slightly perturbed seed so cell count stays exact
                rng_retry = np.random.default_rng(np.random.SeedSequence([55110, d_id, corner_id, idx]))
                snap = _settle_fall_pose(
                    world,
                    d_name,
                    rng_retry,
                    tilt_deg=80.0 + float(rng_retry.uniform(-8.0, 8.0)),
                    cross_deg=float(rng_retry.uniform(-6.0, 6.0)),
                    max_ticks=600,
                )
            if snap is None:
                raise RuntimeError(f"Failed to settle Tier 3 fixture: {d_name} {mass} hot={hot} idx={idx}")
            add_record(3, d_id, snap)

    return records


def build_standup_fixture_bank(
    out_path: Path | str = DEFAULT_FIXTURES_PATH,
    *,
    trials_per_cell: int = 24,
    workers: int = 4,
) -> dict[str, Any]:
    """Build and save multi-level settled fixture bank across 4 corners x 4 directions."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(cid, mass, hot, int(trials_per_cell)) for cid, (mass, hot) in enumerate(CORNERS)]

    if workers <= 1:
        batches = [_build_corner_fixtures(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(4, int(workers)), mp_context=get_context("spawn")) as pool:
            batches = list(pool.map(_build_corner_fixtures, jobs))

    records = [r for batch in batches for r in batch]
    packed: dict[str, np.ndarray] = {}
    for key in records[0].keys():
        packed[key] = np.stack([r[key] for r in records], axis=0)

    np.savez_compressed(dest, **packed)

    tier_counts = {TIER_NAMES[t]: int(np.sum(packed["tier"] == t)) for t in range(4)}
    dir_counts_t3 = {
        DIRECTIONS_LIST[d]: int(np.sum((packed["tier"] == 3) & (packed["dir_id"] == d)))
        for d in range(4)
    }
    hb_t3 = {
        DIRECTIONS_LIST[d]: {
            "min_n": float(packed["init_hb"][(packed["tier"] == 3) & (packed["dir_id"] == d)].min()),
            "max_n": float(packed["init_hb"][(packed["tier"] == 3) & (packed["dir_id"] == d)].max()),
        }
        for d in range(4)
    }
    manifest = {
        "schema": "goose-v03r3-standup-fixtures-v2",
        "path": str(dest),
        "total_fixtures": int(len(records)),
        "trials_per_cell_tier3": int(trials_per_cell),
        "tier_counts": tier_counts,
        "tier3_by_direction": dir_counts_t3,
        "tier3_init_hb_n": hb_t3,
        "tier2_max_init_hb_n": float(packed["init_hb"][packed["tier"] == 2].max()),
        "tier1_max_init_hb_n": float(packed["init_hb"][packed["tier"] == 1].max()),
        "tier0_max_init_hb_n": float(packed["init_hb"][packed["tier"] == 0].max()),
    }
    write_json(dest.with_suffix(".json"), manifest)
    return manifest


def load_standup_fixtures(path: Path | str = DEFAULT_FIXTURES_PATH) -> dict[str, np.ndarray]:
    """Load precomputed fixture bank (building it on demand if missing)."""
    p = Path(path)
    if not p.is_file():
        build_standup_fixture_bank(p)
    with np.load(p, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_FIXTURES_PATH)
    parser.add_argument("--trials-per-cell", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = build_standup_fixture_bank(
        args.out,
        trials_per_cell=args.trials_per_cell,
        workers=args.workers,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
