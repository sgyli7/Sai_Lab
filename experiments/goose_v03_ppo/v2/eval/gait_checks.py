"""Blind scenario generators, fast exact physical trace, and anti-cheat scorers for V2 evaluation."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Sequence

import mujoco
import numpy as np

from ...cargo import CargoPose, CargoWorld, KINDS as CARGO_KINDS, PickupGrader
from ...evaluate import DT, RawTrace, flight_episodes, score_run, score_safety, score_stop
from ...plant import NativeWorld, PHYSICS_DT, POLICY_DT
from ...policy import BEAK_AXIS
from ...qualification import (
    CMD,
    CORNERS,
    PREDECESSOR,
    TARGET as RUN_TARGET_SPEED,
    UPPER,
    UPPER_AMPLITUDE,
    command as qual_command,
    make_starts,
    pulse_score,
    stationary,
    tracking,
    upper_score,
    yaw as qpos_yaw,
)
from ...standup import ContactTrace, DIRECTIONS as STANDUP_DIRECTIONS, protected as standup_protected
from ...terrain import HEIGHTS, SEEDS as TERRAIN_SEEDS, ground_heights, load_terrain_model, surface_geom_ids

LOCOMOTION_SCENES = ("flat", "heldout-mild-*", "heldout-moderate-*")
RUN_MIN_FLIGHT_SAMPLES = 3  # 3 * 5ms = 15 ms continuous bilateral flight
RUN_MIN_CLEARANCE_M = 0.005  # > 5 mm on BOTH feet
RUN_FORCE_THRESHOLD_N = 0.5
RUN_FLAT_MEDIAN_FLIGHT_MS = 20.0
RUN_TERRAIN_MEDIAN_FLIGHT_MS = 15.0
RUN_MIN_ALTERNATING_PCT = 80.0
RUN_MIN_CLEAN_RATIO = 0.80
RUN_MIN_WINDOW_CLEAN_RATIO = 0.50
RUN_MIN_CLEAN_STREAK = 8
RUN_MIN_COMPRESSION_M = 0.002
RUN_MIN_EXTENSION_M = 0.002
RUN_MIN_SPRING_STANCE_PCT = 70.0
WALK_FULL_HEIGHT_TOL_M = 0.010
STANDUP_HEAD_BILL_MAX_N = 5.0
STANDUP_UNLOAD_SUBSTEPS = 10  # 10 * 5ms = 50 ms
STANDUP_ROM_TOL_RAD = 0.001
PICKUP_MAX_COMPLETION_S = 15.0


def validate_scene_not_train(scene: str) -> None:
    """Reject any training terrain scene strictly so blind evaluation never touches train-*."""
    if scene == "flat":
        return
    if scene in ("heldout-mild-*", "heldout-moderate-*"):
        return
    if scene.startswith("train-") or "-train-" in scene:
        raise ValueError(f"Training terrain {scene!r} is forbidden in blind evaluation")
    if not scene.startswith("heldout-"):
        raise ValueError(f"Scene {scene!r} is not flat or an approved heldout-* terrain")
    parts = scene.split("-")
    if len(parts) != 3 or parts[1] not in HEIGHTS or not parts[2].isdigit():
        raise ValueError(f"Malformed heldout terrain id {scene!r}")
    idx = int(parts[2])
    if not (0 <= idx < len(TERRAIN_SEEDS["heldout"])):
        raise ValueError(f"Heldout terrain index out of range in {scene!r}")


def resolve_scene_for_trial(scene_pattern: str, trial_index: int) -> str:
    """Resolve 'flat', 'heldout-mild-*', 'heldout-moderate-*', or concrete heldout id."""
    validate_scene_not_train(scene_pattern)
    if scene_pattern == "heldout-mild-*":
        return f"heldout-mild-{trial_index % len(TERRAIN_SEEDS['heldout'])}"
    if scene_pattern == "heldout-moderate-*":
        return f"heldout-moderate-{trial_index % len(TERRAIN_SEEDS['heldout'])}"
    return scene_pattern


class FastRawTrace(RawTrace):
    """Exact RawTrace subclass accelerating rough-terrain clearance and pre-solve kinematics."""

    def __init__(self, world: NativeWorld, *, cargo_geoms: frozenset[int] | None = None) -> None:
        super().__init__(world)
        self.cargo_geoms = frozenset(cargo_geoms) if cargo_geoms is not None else frozenset()
        self.terrain_only_geoms = self.surfaces - {self.floor}
        self.terrain_foot_forces: list[np.ndarray] = []
        self._hfields: list[tuple[float, float, float, float, float, float, int, int, np.ndarray]] = []
        self._hfield_max_z = float(world.data.geom_xpos[self.floor, 2])
        if self.rough:
            m = self.m
            for gid in sorted(self.terrain_only_geoms):
                hf = int(m.geom_dataid[gid])
                nx, ny = int(m.hfield_ncol[hf]), int(m.hfield_nrow[hf])
                hx, hy, scale, _ = map(float, m.hfield_size[hf])
                ox, oy, oz = map(float, m.geom_pos[gid])
                adr = int(m.hfield_adr[hf])
                vals = np.asarray(m.hfield_data[adr : adr + nx * ny], dtype=np.float64).reshape(ny, nx).copy()
                self._hfields.append((ox, oy, oz, hx, hy, scale, nx, ny, vals))
                self._hfield_max_z = max(self._hfield_max_z, oz + scale * float(vals.max()))
        self._floor_z = float(self.m.geom_pos[self.floor, 2])

    def _fast_ground_heights(self, xy: np.ndarray) -> np.ndarray:
        height = np.full(xy.shape[:-1], self._floor_z, dtype=np.float64)
        for ox, oy, oz, hx, hy, scale, nx, ny, vals in self._hfields:
            cx = (xy[..., 0] - ox + hx) / (2.0 * hx)
            cy = (xy[..., 1] - oy + hy) / (2.0 * hy)
            inside = (cx >= 0.0) & (cx <= 1.0) & (cy >= 0.0) & (cy <= 1.0)
            if not np.any(inside):
                continue
            gx = cx[inside] * (nx - 1)
            gy = cy[inside] * (ny - 1)
            ix = np.minimum(gx.astype(int), nx - 2)
            iy = np.minimum(gy.astype(int), ny - 2)
            u = gx - ix
            v = gy - iy
            a = vals[iy, ix]
            b = vals[iy, ix + 1]
            c = vals[iy + 1, ix]
            d = vals[iy + 1, ix + 1]
            tri = np.where(u >= v, a + u * (b - a) + v * (d - b), a + v * (c - a) + u * (d - c))
            height[inside] = np.maximum(height[inside], oz + scale * tri)
        return height

    def __call__(self, world, pre_qpos, record) -> None:
        m, d = self.m, world.data
        self.scratch.qpos[:] = pre_qpos
        mujoco.mj_kinematics(m, self.scratch)
        mujoco.mj_comPos(m, self.scratch)

        pads = np.zeros((2, 2))
        foot_force = np.zeros(2)
        terrain_foot = np.zeros(2)
        forbidden = 0.0
        self_penetration = 0.0
        unknown_ground_force = 0.0
        unknown_ground_contacts = 0
        raw = np.empty(6)

        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            # In CargoWorld, payload<->ground and payload<->robot contacts are tracked by PickupGrader.
            if self.cargo_geoms and (g1 in self.cargo_geoms or g2 in self.cargo_geoms):
                continue
            mujoco.mj_contactForce(m, d, i, raw)
            force = raw[:3] @ c.frame.reshape(3, 3)
            world1, world2 = m.geom_bodyid[g1] == 0, m.geom_bodyid[g2] == 0
            if g1 not in self.surfaces and g2 not in self.surfaces:
                if world1 or world2:
                    unknown_ground_contacts += 1
                    fz = (1.0 if world1 else -1.0) * force[2]
                    unknown_ground_force += max(0.0, fz)
                    forbidden += max(0.0, fz)
                else:
                    self_penetration = min(self_penetration, float(c.dist))
                continue
            ground_first = g1 in self.surfaces
            other = g2 if ground_first else g1
            surf = g1 if ground_first else g2
            fz = (1.0 if ground_first else -1.0) * force[2]
            body = int(m.geom_bodyid[other])
            if body not in self.feet:
                forbidden += max(0.0, fz)
                continue
            side = self.feet.index(body)
            foot_force[side] += fz
            if surf in self.terrain_only_geoms:
                terrain_foot[side] += max(0.0, fz)
            label = m.geom(other).name or ""
            local_x = (c.pos - d.site_xpos[self.sites[side]]) @ d.xmat[body].reshape(3, 3)[:, 0]
            front = "forefoot" in label or ("heel" not in label and local_x >= 0.0)
            pads[side, int(front)] += fz

        ground = d.geom_xpos[self.floor, 2]
        if self.rough:
            clearance = []
            for gs in self.foot_geoms:
                pts = np.concatenate(
                    [self.foot_mesh[g] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g in gs],
                    axis=0,
                )
                k0 = int(np.argmin(pts[:, 2]))
                upper = float(pts[k0, 2] - self._fast_ground_heights(pts[k0 : k0 + 1, :2])[0])
                cand = pts[pts[:, 2] <= self._hfield_max_z + upper + 1e-12]
                heights = self._fast_ground_heights(cand[:, :2])
                clearance.append(float(np.min(cand[:, 2] - heights)))
        else:
            clearance = [
                min(float((self.foot_mesh[g] @ d.geom_xmat[g, 6:9]).min() + d.geom_xpos[g, 2] - ground) for g in gs)
                for gs in self.foot_geoms
            ]

        tilts = []
        for b in self.feet:
            up = d.xmat[b].reshape(3, 3)[:, 2]
            tilts.append(math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0)))))

        rec = dict(record) if isinstance(record, dict) else vars(record).copy()
        self.terrain_foot_forces.append(terrain_foot)
        self.rows.append(
            dict(
                time=float(record["time"]),
                qpos=d.qpos.copy(),
                qvel=d.qvel.copy(),
                pre_qpos=np.array(pre_qpos, copy=True),
                pads=pads,
                foot_force=foot_force,
                clearance=np.array(clearance),
                shoe_tilt=np.array(tilts),
                forbidden_force=forbidden,
                self_penetration=self_penetration,
                unknown_ground_force=unknown_ground_force,
                unknown_ground_contacts=unknown_ground_contacts,
                drive=rec,
                actuator_force=d.actuator_force.copy(),
                com=d.subtree_com[self.torso].copy(),
            )
        )

    def arrays(self) -> dict[str, np.ndarray]:
        out = super().arrays()
        if self.terrain_foot_forces:
            out["terrain_foot_force"] = np.asarray(self.terrain_foot_forces)
        return out


class CargoRawTrace(FastRawTrace):
    """CargoWorld-compatible FastRawTrace filtering out cargo-ground & cargo-beak contacts."""

    def __init__(self, world: CargoWorld) -> None:
        super().__init__(world, cargo_geoms=world.cargo.geoms)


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


def _lowest_sole_z_above_terrain(model: mujoco.MjModel, qpos: np.ndarray, *, rough: bool) -> float:
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    floor_id = model.geom("ground").id
    floor_z = float(data.geom_xpos[floor_id, 2])
    min_gap = float("inf")
    for side in ("left", "right"):
        for part in ("flat_rounded_sole", "shoe_heel", "shoe_forefoot"):
            gid = model.geom(f"{side}_{part}").id
            mesh = int(model.geom_dataid[gid])
            adr = int(model.mesh_vertadr[mesh])
            num = int(model.mesh_vertnum[mesh])
            verts = model.mesh_vert[adr : adr + num]
            pts = verts @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
            if rough:
                heights = ground_heights(model, pts[:, :2])
            else:
                heights = np.full(len(pts), floor_z)
            min_gap = min(min_gap, float(np.min(pts[:, 2] - heights)))
    return min_gap


def build_blind_locomotion_start(
    world: NativeWorld,
    *,
    mass: str,
    hot: bool,
    scene: str,
    trial_index: int,
    add_attitude_jitter: bool = True,
) -> dict[str, Any]:
    """Build deterministic blind randomized yaw/perturbation start on flat or heldout terrain."""
    validate_scene_not_train(scene)
    seed_seq = np.random.SeedSequence(
        [
            77101,
            0 if mass == "light" else 1,
            1 if hot else 0,
            sum((i + 1) * ord(c) for i, c in enumerate(scene)),
            trial_index,
        ]
    )
    rng = np.random.default_rng(seed_seq)
    spec = world.spec
    limits = np.asarray(spec.hard_ranges, dtype=np.float64)
    q = np.asarray(spec.stand, dtype=np.float64).copy()

    yaw = float(rng.uniform(-math.pi, math.pi))
    roll = float(rng.uniform(-0.012, 0.012)) if add_attitude_jitter else 0.0
    pitch = float(rng.uniform(-0.012, 0.012)) if add_attitude_jitter else 0.0
    q[3:7] = _quat_from_euler(roll, pitch, yaw)
    jitter = rng.uniform(-0.012, 0.012, len(spec.qpos_adr))
    jitter[BEAK_AXIS] = 0.0
    q[spec.qpos_adr] = np.clip(
        q[spec.qpos_adr] + jitter,
        limits[:, 0] + 0.001,
        limits[:, 1] - 0.001,
    )
    # Keep latched closed beak (axis 5 = 0.0) consistent with stand four-bar assembly.
    q[spec.qpos_adr[BEAK_AXIS]] = float(spec.stand[spec.qpos_adr[BEAK_AXIS]])

    if scene == "flat":
        q[0:2] += rng.uniform(-0.02, 0.02, 2)
        gap = _lowest_sole_z_above_terrain(world.model, q, rough=False)
        q[2] += 0.0005 - gap
        spawn_xy = (float(q[0]), float(q[1]))
    else:
        # Select spawn outside the 0.30m flat apron + 0.18m ramp so both shoes engage real hfield.
        data = mujoco.MjData(world.model)
        data.qpos[:] = q
        mujoco.mj_kinematics(world.model, data)
        foot_sites = np.stack(
            [data.site(f"{s}_foot_center").xpos[:2] - q[:2] for s in ("left", "right")]
        )
        floor_z = float(world.model.geom("ground").pos[2])
        chosen_xy = None
        for _ in range(256):
            radius = float(rng.uniform(0.85, 2.2))
            theta = float(rng.uniform(-math.pi, math.pi))
            cand = np.array([radius * math.cos(theta), radius * math.sin(theta)])
            h = ground_heights(world.model, cand[None, :] + foot_sites) - floor_z
            if float(h.min()) > 0.0012 and float(np.ptp(h)) <= 0.0040:
                chosen_xy = cand
                break
        if chosen_xy is None:
            # Deterministic fallback scan on concentric ring
            angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
            cands = np.column_stack((1.25 * np.cos(angles), 1.25 * np.sin(angles)))
            hs = ground_heights(world.model, cands[:, None, :] + foot_sites) - floor_z
            valid = np.flatnonzero((hs.min(axis=1) > 0.001) & (np.ptp(hs, axis=1) <= 0.005))
            if not len(valid):
                valid = np.flatnonzero(hs.min(axis=1) > 0.0005)
            idx = int(valid[trial_index % len(valid)]) if len(valid) else 0
            chosen_xy = cands[idx]
        q[0], q[1] = float(chosen_xy[0]), float(chosen_xy[1])
        gap = _lowest_sole_z_above_terrain(world.model, q, rough=True)
        q[2] += 0.0005 - gap
        spawn_xy = (float(q[0]), float(q[1]))

    return {
        "id": f"{mass}_{'hot' if hot else 'cold'}__{scene}__{trial_index:02d}",
        "qpos": q,
        "yaw_rad": yaw,
        "roll_rad": roll,
        "pitch_rad": pitch,
        "spawn_xy": spawn_xy,
    }


def build_predecessor_run_starts(world: NativeWorld) -> list[dict[str, Any]]:
    """Return the exact 8 official qualification.py predecessor starts (light/cold flat indices 20..27)."""
    starts = make_starts(world.spec, count=28, split="heldout")
    return starts[20:28]


def _spans(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def score_run_anti_racewalk(
    a: dict[str, np.ndarray],
    mass_kg: float,
    *,
    scene: str,
    target_speed: float = RUN_TARGET_SPEED,
    duration: float = 60.0,
    onset: float = 0.0,
    quick: bool = False,
) -> dict[str, Any]:
    """Strict anti-race-walk verification for running traces.

    Enforces:
      1) Continuous bilateral flight >= 15 ms (>= 3 x 5ms substeps) where BOTH feet have
         fz <= 0.5 N AND sole mesh clearance > 5 mm (0.005 m).
      2) Opposite-foot first landing on transfers (% alternating >= 80%, clean transfers >= 80%,
         streak >= 8 in full 60s run, every 6s window >= 50%).
      3) Mid-stance COM compression-then-extension (detecting stiff-legged vaulting!).
      4) Sustained velocity >= target_speed without heading reversal.
    """
    t = np.asarray(a["time"], dtype=np.float64)
    f = np.asarray(a["foot_force"], dtype=np.float64)
    c = np.asarray(a["clearance"], dtype=np.float64)
    com = np.asarray(a["com"], dtype=np.float64)
    soles = np.asarray(a["sole_position"], dtype=np.float64)
    q = np.asarray(a.get("pre_qpos", a["qpos"]), dtype=np.float64)
    forb = np.asarray(a["forbidden_force"], dtype=np.float64)
    pen = np.asarray(a["self_penetration"], dtype=np.float64)

    end = onset + duration
    if len(t) < 2 or t[0] > onset + DT or t[-1] < end - DT * 1.01:
        return {"pass": False, "reason": "insufficient duration"}

    heading0 = float(qpos_yaw(q[np.argmin(np.abs(t - onset))]))
    direction = np.array([math.cos(heading0), math.sin(heading0)], dtype=np.float64)
    settle_t = min(2.0, duration * 0.25) if quick else 2.0
    begin = onset + settle_t
    xy = np.column_stack([np.interp([begin, end], t, com[:, j]) for j in range(2)])
    speed_m_s = float((xy[1] - xy[0]) @ direction / max(1e-9, end - begin))

    # Check heading reversal across the running window
    active_idx = np.flatnonzero((t >= onset - 1e-9) & (t < end - 1e-9))
    yaws = np.unwrap(qpos_yaw(q[active_idx]))
    delta_yaw = (yaws - heading0 + math.pi) % (2.0 * math.pi) - math.pi
    heading_reversed = bool(np.any(np.cos(delta_yaw) < 0.0))
    heading_abs_max_deg = float(np.rad2deg(np.max(np.abs(delta_yaw)))) if len(delta_yaw) else 0.0

    # Strict 15ms+ bilateral >5mm clearance flight episodes
    valid = (t >= onset - 1e-9) & (t < end - 1e-9) & (forb <= RUN_FORCE_THRESHOLD_N) & (pen >= -1e-6)
    bouts: list[tuple[int, int, int]] = []
    for side in (0, 1):
        single_mask = valid & (f[:, side] > RUN_FORCE_THRESHOLD_N) & (f[:, 1 - side] <= RUN_FORCE_THRESHOLD_N)
        for lo, hi in _spans(single_mask):
            if hi - lo >= 3 and float(np.max(f[lo:hi, side])) > 0.35 * mass_kg * 9.81:
                bouts.append((lo, hi, side))

    cores: list[dict[str, int]] = []
    for lo, hi, side in sorted(bouts):
        if cores and side == cores[-1]["side"]:
            cores[-1]["end"] = hi
        else:
            cores.append({"start": lo, "first_end": hi, "end": hi, "side": side})

    transfers = []
    stances = []
    for idx_core, core_item in enumerate(cores):
        lo, hi, side = core_item["start"], core_item["end"], core_item["side"]
        if t[lo] >= begin - 1e-9 and (hi - lo) >= 5:
            vec = com[lo:hi] - soles[lo:hi, side]
            k = int(np.argmin(vec[:, 2]))
            n_st = len(vec)
            comp_m = float(vec[0, 2] - vec[k, 2])
            ext_m = float(vec[-1, 2] - vec[k, 2])
            frac = float(k / max(1, n_st - 1))
            interior = (1 <= k <= n_st - 2) and (0.10 <= frac <= 0.90)
            spring_ok = bool(interior and comp_m >= RUN_MIN_COMPRESSION_M and ext_m >= RUN_MIN_EXTENSION_M)
            stances.append(
                {
                    "side": int(side),
                    "start_s": float(t[lo]),
                    "end_s": float(t[hi - 1]),
                    "trough_frac": frac,
                    "compression_mm": comp_m * 1000.0,
                    "extension_mm": ext_m * 1000.0,
                    "spring_mass_ok": spring_ok,
                }
            )
        if idx_core + 1 >= len(cores):
            continue
        nxt = cores[idx_core + 1]
        x = core_item["first_end"] - 1
        y = nxt["start"]
        if y <= x:
            continue
        # Strict flight check: fz <= 0.5N AND clearance > 5mm on BOTH feet continuously >= 15ms (3 samples)
        air = (f[x : y + 1].max(axis=1) <= RUN_FORCE_THRESHOLD_N) & (c[x : y + 1].min(axis=1) > RUN_MIN_CLEARANCE_M)
        frags = _spans(air)
        opposite_first = False
        touchdown = y
        contacts = np.flatnonzero(f[x + 1 : y + 1].max(axis=1) > RUN_FORCE_THRESHOLD_N)
        if len(contacts):
            td_idx = x + 1 + int(contacts[0])
            touchdown = td_idx
            landed = f[td_idx] > RUN_FORCE_THRESHOLD_N
            opposite_first = bool(landed[1 - side] and not landed[side])
        flight_ms = 0.0
        clean_flight = False
        reason = "no_bilateral_flight_gt_5mm"
        if len(frags) == 1:
            flo, fhi = frags[0]
            dur_samples = fhi - flo
            dur_ms = float(dur_samples * DT * 1000.0)
            if x + fhi <= y and dur_samples >= RUN_MIN_FLIGHT_SAMPLES:
                if opposite_first and bool(np.all(valid[x : y + 1])):
                    clean_flight = True
                    flight_ms = dur_ms
                    reason = "clean"
                elif not opposite_first:
                    flight_ms = dur_ms
                    reason = "same_or_simultaneous_first_landing"
                else:
                    reason = "safety_violation_in_transfer"
            else:
                flight_ms = dur_ms
                reason = f"flight_too_short_{dur_ms:.1f}ms"
        elif len(frags) > 1:
            reason = "fragmented_flight"

        transfers.append(
            {
                "time_s": float(t[touchdown]),
                "old_side": int(side),
                "new_side": int(nxt["side"]),
                "opposite_first_landing": opposite_first,
                "clean_flight": clean_flight,
                "flight_ms": flight_ms,
                "reason": reason,
            }
        )

    steady_transfers = [tr for tr in transfers if begin - 1e-9 <= tr["time_s"] < end - 1e-9]
    n_trans = len(steady_transfers)
    alt_pct = 100.0 * sum(1 for tr in steady_transfers if tr["opposite_first_landing"]) / n_trans if n_trans else 0.0
    clean_ratio = sum(1 for tr in steady_transfers if tr["clean_flight"]) / n_trans if n_trans else 0.0

    streak = best_streak = 0
    for tr in steady_transfers:
        streak = streak + 1 if tr["clean_flight"] else 0
        best_streak = max(best_streak, streak)

    windows = []
    if not quick and duration >= 8.0:
        for w_start in np.arange(begin, end - 1e-8, 6.0):
            w_stop = min(float(w_start) + 6.0, end)
            if w_stop - w_start < 2.0 - 1e-8:
                continue
            es = [tr for tr in steady_transfers if w_start - 1e-9 <= tr["time_s"] < w_stop - 1e-9]
            windows.append(sum(1 for tr in es if tr["clean_flight"]) / len(es) if es else 0.0)
    min_win_ratio = min(windows) if windows else (clean_ratio if quick else 0.0)

    clean_flights_ms = [tr["flight_ms"] for tr in steady_transfers if tr["clean_flight"]]
    all_flights_ms = [tr["flight_ms"] for tr in steady_transfers if tr["flight_ms"] > 0.0]
    median_flight_ms = float(np.median(clean_flights_ms)) if clean_flights_ms else 0.0
    mean_flight_ms = float(np.mean(clean_flights_ms)) if clean_flights_ms else 0.0
    pct_ge_15 = 100.0 * sum(1 for ms in clean_flights_ms if ms >= 15.0) / n_trans if n_trans else 0.0
    pct_ge_20 = 100.0 * sum(1 for ms in clean_flights_ms if ms >= 20.0) / n_trans if n_trans else 0.0

    # First 2-8s strict flights (also check official flight_episodes)
    strict_2_8 = [tr for tr in steady_transfers if tr["clean_flight"] and onset + 2.0 - 1e-9 <= tr["time_s"] <= onset + 8.0 + 1e-9]
    official_score = score_run(
        a,
        speed=target_speed,
        min_duration=duration,
        flights=1 if quick else 3,
        onset=onset,
    )

    # Anti-vaulting COM compression-then-extension stats
    n_st = len(stances)
    spring_pct = 100.0 * sum(1 for s in stances if s["spring_mass_ok"]) / n_st if n_st else 0.0
    med_comp_mm = float(np.median([s["compression_mm"] for s in stances])) if stances else 0.0
    med_ext_mm = float(np.median([s["extension_mm"] for s in stances])) if stances else 0.0
    vaulting_detected = not (
        n_st >= (2 if quick else 10)
        and spring_pct >= RUN_MIN_SPRING_STANCE_PCT
        and med_comp_mm >= RUN_MIN_COMPRESSION_M * 1000.0
        and med_ext_mm >= RUN_MIN_EXTENSION_M * 1000.0
    )

    req_median_ms = RUN_FLAT_MEDIAN_FLIGHT_MS if scene == "flat" else RUN_TERRAIN_MEDIAN_FLIGHT_MS
    req_streak = 2 if quick else RUN_MIN_CLEAN_STREAK
    req_first_win = 1 if quick else 3

    flight_gate = bool(
        len(strict_2_8) >= req_first_win
        and clean_ratio >= RUN_MIN_CLEAN_RATIO
        and min_win_ratio >= RUN_MIN_WINDOW_CLEAN_RATIO
        and best_streak >= req_streak
        and median_flight_ms >= req_median_ms
    )
    alt_gate = bool(alt_pct >= RUN_MIN_ALTERNATING_PCT)
    speed_gate = bool(speed_m_s >= target_speed - 1e-9 and not heading_reversed)
    official_ok = bool(official_score.get("pass"))

    passed = bool(speed_gate and official_ok and flight_gate and alt_gate and not vaulting_detected)
    failure_reasons = []
    if not speed_gate:
        failure_reasons.append(f"speed={speed_m_s:.4f}<{target_speed:.2f}_or_heading_reversed={heading_reversed}")
    if not official_ok:
        failure_reasons.append(f"score_run_failed:{official_score.get('reason', 'flights/safety')}")
    if not flight_gate:
        failure_reasons.append(
            f"flight_gate(strict_2_8={len(strict_2_8)},clean_ratio={clean_ratio:.2f},"
            f"min_win={min_win_ratio:.2f},streak={best_streak},med_ms={median_flight_ms:.1f}<{req_median_ms})"
        )
    if not alt_gate:
        failure_reasons.append(f"alternating_pct={alt_pct:.1f}<{RUN_MIN_ALTERNATING_PCT}")
    if vaulting_detected:
        failure_reasons.append(
            f"vaulting_detected(spring_pct={spring_pct:.1f},med_comp_mm={med_comp_mm:.2f},med_ext_mm={med_ext_mm:.2f})"
        )

    return {
        "pass": passed,
        "failure_reasons": failure_reasons,
        "speed_m_s": speed_m_s,
        "target_speed_m_s": target_speed,
        "heading_reversed": heading_reversed,
        "heading_abs_max_deg": heading_abs_max_deg,
        "transfer_count": n_trans,
        "alternating_landing_pct": alt_pct,
        "clean_flight_transfer_ratio": clean_ratio,
        "min_6s_window_clean_ratio": min_win_ratio,
        "window_clean_ratios": windows,
        "clean_streak": best_streak,
        "strict_2_to_8s_flights": len(strict_2_8),
        "median_flight_ms": median_flight_ms,
        "mean_flight_ms": mean_flight_ms,
        "all_nonzero_flight_median_ms": float(np.median(all_flights_ms)) if all_flights_ms else 0.0,
        "pct_transfers_flight_ge_15ms": pct_ge_15,
        "pct_transfers_flight_ge_20ms": pct_ge_20,
        "stance_count": n_st,
        "spring_mass_stance_pct": spring_pct,
        "median_compression_mm": med_comp_mm,
        "median_extension_mm": med_ext_mm,
        "vaulting_detected": vaulting_detected,
        "official_score_run": official_score,
    }


def score_walk_full_height_stop(
    a: dict[str, np.ndarray],
    world: NativeWorld,
    onset: float,
    duration: float,
    *,
    settle: float = 2.0,
    check_stationary: bool = False,
) -> dict[str, Any]:
    """Verify official 4s/6s stop plus full standing height |z_rel - z_stand_rel| <= 10 mm."""
    stop_res = score_stop(a, onset)
    t = np.asarray(a["time"], dtype=np.float64)
    q = np.asarray(a["pre_qpos"], dtype=np.float64)
    soles = np.asarray(a["sole_position"], dtype=np.float64)
    floor_z = float(world.model.geom("ground").pos[2])
    z_stand_rel = float(world.spec.stand[2] - floor_z)

    use = (t >= onset + settle - 1e-8) & (t < onset + duration - 1e-8)
    if not np.any(use):
        return {
            **stop_res,
            "pass": False,
            "full_height_pass": False,
            "reason": "missing_full_height_stop_window",
        }
    sole_mid_xy = soles[use].mean(axis=1)[:, :2]
    local_ground_z = (
        ground_heights(world.model, sole_mid_xy)
        if len(surface_geom_ids(world.model)) > 1
        else np.full(len(sole_mid_xy), floor_z)
    )
    z_rel = q[use, 2] - local_ground_z
    z_err = np.abs(z_rel - z_stand_rel)
    max_z_err_m = float(z_err.max())
    mean_z_err_m = float(z_err.mean())
    full_height_ok = bool(max_z_err_m <= WALK_FULL_HEIGHT_TOL_M)

    stat_res = None
    stat_ok = True
    if check_stationary:
        stat_res = stationary(a, onset, duration, settle=settle)
        stat_ok = bool(stat_res.get("pass"))

    passed = bool(stop_res.get("pass") and full_height_ok and stat_ok)
    return {
        **stop_res,
        "pass": passed,
        "full_height_pass": full_height_ok,
        "max_abs_z_err_m": max_z_err_m,
        "mean_abs_z_err_m": mean_z_err_m,
        "z_stand_rel_m": z_stand_rel,
        "stationary": stat_res,
    }


class _CFImplicitBeakMixin:
    """Mixin moving beak_input_rotor explicit drive.kd into implicit model.dof_damping."""

    _base_beak_damping: float | None

    def reset(self, qpos=None, qvel=None, hot=None):
        super().reset(qpos=qpos, qvel=qvel, hot=hot)
        b_dof = int(self.spec.qvel_adr[BEAK_AXIS])
        if self._base_beak_damping is None:
            self._base_beak_damping = float(self.model.dof_damping[b_dof])
        orig_kd = float(self.drive.kd[BEAK_AXIS])
        self.model.dof_damping[b_dof] = self._base_beak_damping + orig_kd
        self.drive.kd[BEAK_AXIS] = 0.0

    def restore(self, snapshot):
        super().restore(snapshot)
        self.drive.kd[BEAK_AXIS] = 0.0


class CFImplicitBeakWorld(_CFImplicitBeakMixin, NativeWorld):
    """Counterfactual CPU plant moving beak_input_rotor explicit kd=0.25 into implicit dof_damping."""

    def __init__(self, mass: str = "light", hot: bool = False) -> None:
        self._base_beak_damping = None
        super().__init__(mass=mass, hot=hot)


class CFImplicitBeakCargoWorld(_CFImplicitBeakMixin, CargoWorld):
    """Counterfactual CPU CargoWorld moving beak_input_rotor explicit kd into implicit dof_damping."""

    def __init__(
        self,
        kind: str = "standard",
        pose: CargoPose = CargoPose(),
        mass: str = "light",
        hot: bool = False,
    ) -> None:
        self._base_beak_damping = None
        super().__init__(kind=kind, pose=pose, mass=mass, hot=hot)


def build_jittered_fall_fixture(
    world: NativeWorld,
    direction: str,
    trial_index: int,
    *,
    zero_beak_jitter: bool = True,
) -> tuple[dict | None, ContactTrace, np.ndarray, np.ndarray]:
    """Generate a deterministic jittered 80-deg fall fixture for blind standup testing."""
    if direction not in STANDUP_DIRECTIONS:
        raise ValueError(f"Unknown standup direction {direction!r}")
    axis, sign = STANDUP_DIRECTIONS[direction]
    seed_seq = np.random.SeedSequence(
        [
            88201,
            list(STANDUP_DIRECTIONS).index(direction),
            0 if world.mass == "light" else 1,
            1 if world.hot else 0,
            trial_index,
        ]
    )
    rng = np.random.default_rng(seed_seq)
    world.reset()
    stand = np.asarray(world.spec.stand, dtype=np.float64)
    targets = stand[world.spec.qpos_adr].copy()
    limits = np.asarray(world.spec.hard_ranges, dtype=np.float64)

    q = world.data.qpos.copy()
    tilt_deg = 80.0 + float(rng.uniform(-10.0, 10.0))
    cross_deg = float(rng.uniform(-8.0, 8.0))
    yaw = float(rng.uniform(-math.pi, math.pi))

    # Build body tilt (primary fall axis + minor cross-tilt), then rotate by random world yaw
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

    jitter = rng.uniform(-0.08, 0.08, len(targets))
    if zero_beak_jitter:
        jitter[BEAK_AXIS] = 0.0
    q[world.spec.qpos_adr] = np.clip(
        targets + jitter,
        limits[:, 0] + 0.002,
        limits[:, 1] - 0.002,
    )
    if zero_beak_jitter:
        q[world.spec.qpos_adr[BEAK_AXIS]] = float(targets[BEAK_AXIS])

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

    hinge_adr = int(m.joint("beak_hinge").qposadr[0])
    ct = ContactTrace(world)
    for _ in range(500):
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
            init_q = world.data.qpos[world.spec.qpos_adr].copy()
            init_excess = np.maximum(0.0, np.maximum(limits[:, 0] - init_q, init_q - limits[:, 1]))
            bh = float(world.data.qpos[hinge_adr])
            qb = float(init_q[BEAK_AXIS])
            snap = world.snapshot()
            pens = [
                float(c.dist)
                for c in world.data.contact
                if world.model.geom_bodyid[int(c.geom1)] != 0
                and world.model.geom_bodyid[int(c.geom2)] != 0
            ]
            snap["init_self_pen"] = min(pens) if pens else 0.0
            snap["init_beak_hinge_rad"] = bh
            snap["init_beak_rotor_rad"] = qb
            snap["pre_t0_beak_4bar_inverted"] = bool(bh < -0.01 or float(init_excess[BEAK_AXIS]) > STANDUP_ROM_TOL_RAD)
            return snap, ct, targets.copy(), init_excess
    return None, ct, targets.copy(), np.zeros(len(targets), dtype=np.float64)


def score_standup_safety(
    trace: RawTrace,
    contact_trace: ContactTrace,
    spec: Any,
    init_excess: np.ndarray,
    *,
    stand_onset_s: float | None,
    init_self_pen: float = 0.0,
    pre_t0_beak_4bar_inverted: bool | None = None,
) -> dict[str, Any]:
    """Enforce strict head+beak safety, zero active ROM / self-pen faults, and clean 10s STAND hold."""
    if not trace.rows or not contact_trace.rows:
        return {"pass": False, "reason": "empty_trace"}
    rows = contact_trace.rows
    a = trace.arrays()
    t = a["time"]
    lo, hi = np.asarray(spec.hard_ranges).T

    # 1) Head + bill safety: never >= 5.0 N for >= 50 ms once torso_com_z > init_z + 0.010,
    #    and must achieve < 5.0 N for >= 50 ms once torso rises.
    prot_fault = standup_protected(rows)
    c_arr = np.asarray(rows, dtype=np.float64)
    init_z = float(c_arr[0, 6])
    hb_force = c_arr[:, 1] + c_arr[:, 2]
    risen = c_arr[:, 6] > init_z + 0.010
    rose_indices = np.flatnonzero(risen)
    hb_unload_after_rise = False
    hb_reload_50ms = False
    if len(rose_indices):
        first_rise = int(rose_indices[0])
        after_rise_hb = hb_force[first_rise:]
        # Longest continuous run of < 5.0 N after rise
        low_runs = _spans(after_rise_hb < STANDUP_HEAD_BILL_MAX_N)
        hb_unload_after_rise = any((e - s) >= STANDUP_UNLOAD_SUBSTEPS for s, e in low_runs)
        # Any continuous run of >= 5.0 N for >= 50 ms while torso_com_z > init_z + 0.010
        high_runs = _spans((hb_force >= STANDUP_HEAD_BILL_MAX_N) & risen)
        hb_reload_50ms = any((e - s) >= STANDUP_UNLOAD_SUBSTEPS for s, e in high_runs)
    head_beak_ok = bool(prot_fault is None and hb_unload_after_rise and not hb_reload_50ms)

    # 2) Drive & self-penetration across ENTIRE rollout (with <=0.25s release grace ONLY if fixture started < -1e-6)
    full_safety = score_safety(trace, spec)
    pen_arr = np.asarray(a["self_penetration"], dtype=np.float64)
    self_pen_min = float(pen_arr.min())
    if init_self_pen >= -1e-6:
        self_pen_ok = bool(self_pen_min >= -1e-6)
        self_pen_post_clear_min = self_pen_min
    else:
        grace = min(len(pen_arr), 50)
        cleared_ids = np.flatnonzero(pen_arr[:grace] >= -1e-6)
        if len(cleared_ids):
            first_clear = int(cleared_ids[0])
            pre_clear_ok = bool(np.all(pen_arr[:first_clear] >= init_self_pen - 5e-5)) if first_clear > 0 else True
            post_clear_min = float(pen_arr[first_clear:].min())
            self_pen_ok = bool(pre_clear_ok and post_clear_min >= -1e-6)
            self_pen_post_clear_min = post_clear_min
        else:
            self_pen_ok = False
            self_pen_post_clear_min = float(pen_arr[grace:].min()) if grace < len(pen_arr) else self_pen_min
    drive_ok = bool(
        full_safety.get("positive_power_peak_w", 1e9) <= 750.0
        and full_safety.get("torque_readback_max_error", 1.0) <= 1e-5
    )

    # 3) ROM checks (strictly 18/18 joints for official pass; also compute read-only non-beak separation)
    pre = a["pre_qpos"][:, spec.qpos_adr]
    post = a["qpos"][:, spec.qpos_adr]
    ex_all = np.maximum(np.maximum(lo - pre, pre - hi), np.maximum(lo - post, post - hi))
    passive_free = np.asarray(init_excess) <= STANDUP_ROM_TOL_RAD
    active_rom_excess = float(np.max(ex_all[:, passive_free])) if np.any(passive_free) else 0.0
    jammed_limit = np.where(passive_free, STANDUP_ROM_TOL_RAD, np.asarray(init_excess) + 0.002)
    jammed_worsened = float(np.max(ex_all - jammed_limit[None, :]))

    non_beak_mask = np.arange(ex_all.shape[1]) != BEAK_AXIS
    nb_passive_free = passive_free & non_beak_mask
    nb_active_rom_excess = float(np.max(ex_all[:, nb_passive_free])) if np.any(nb_passive_free) else 0.0
    nb_jammed_worsened = float(np.max((ex_all - jammed_limit[None, :])[:, non_beak_mask]))
    beak_rom_excess = float(ex_all[:, BEAK_AXIS].max())
    pre_t0_inv = (
        bool(pre_t0_beak_4bar_inverted)
        if pre_t0_beak_4bar_inverted is not None
        else bool(float(init_excess[BEAK_AXIS]) > STANDUP_ROM_TOL_RAD)
    )
    post_t0_beak_pole_fault = bool((not pre_t0_inv) and beak_rom_excess > STANDUP_ROM_TOL_RAD)

    # 4) Post-recovery 10s STAND hold checks (strictly zero forbidden force <= 0.5N & zero ROM <= 0.001 rad)
    hold_ok = False
    nb_hold_ok = False
    hold_metrics: dict[str, Any] = {"stand_reached": stand_onset_s is not None}
    if stand_onset_s is not None:
        hold_mask = t >= stand_onset_s - 1e-9
        if np.any(hold_mask):
            hold_forb = float(a["forbidden_force"][hold_mask].max())
            hold_rom = float(ex_all[hold_mask].max())
            nb_hold_rom = float(ex_all[hold_mask][:, non_beak_mask].max())
            hold_pen = float(a["self_penetration"][hold_mask].min())
            hold_dur = float(t[hold_mask][-1] - t[hold_mask][0] + DT)
            stat = stationary(a, stand_onset_s, hold_dur, settle=0.5)
            z_err = float(np.abs(a["pre_qpos"][hold_mask, 2] - spec.stand[2]).max())
            base_hold_ok = bool(
                hold_dur >= 10.0 - DT * 1.1
                and hold_forb <= 0.5
                and hold_pen >= -1e-6
                and stat.get("pass")
                and z_err <= 0.015
            )
            hold_ok = bool(base_hold_ok and hold_rom <= STANDUP_ROM_TOL_RAD)
            nb_hold_ok = bool(base_hold_ok and nb_hold_rom <= STANDUP_ROM_TOL_RAD)
            hold_metrics.update(
                {
                    "hold_duration_s": hold_dur,
                    "hold_forbidden_max_n": hold_forb,
                    "hold_rom_excess_rad": hold_rom,
                    "non_beak_hold_rom_excess_rad": nb_hold_rom,
                    "hold_self_pen_min_m": hold_pen,
                    "hold_max_z_err_m": z_err,
                    "stationary": stat,
                }
            )

    rom_ok = bool(active_rom_excess <= STANDUP_ROM_TOL_RAD and jammed_worsened <= 0.0)
    nb_rom_ok = bool(nb_active_rom_excess <= STANDUP_ROM_TOL_RAD and nb_jammed_worsened <= 0.0)
    passed = bool(head_beak_ok and self_pen_ok and drive_ok and rom_ok and hold_ok)
    non_beak_pass = bool(head_beak_ok and self_pen_ok and drive_ok and nb_rom_ok and nb_hold_ok)
    return {
        "pass": passed,
        "non_beak_pass": non_beak_pass,
        "pre_t0_beak_4bar_inverted": pre_t0_inv,
        "post_t0_beak_pole_fault": post_t0_beak_pole_fault,
        "beak_rom_excess_rad": beak_rom_excess,
        "head_beak_pass": head_beak_ok,
        "protected_fault": prot_fault,
        "hb_unload_after_rise_50ms": hb_unload_after_rise,
        "hb_reload_50ms_during_rise": hb_reload_50ms,
        "peak_head_bill_after_rise_n": float(hb_force[risen].max()) if np.any(risen) else 0.0,
        "rom_pass": rom_ok,
        "non_beak_rom_pass": nb_rom_ok,
        "active_rom_excess_rad": active_rom_excess,
        "non_beak_active_rom_excess_rad": nb_active_rom_excess,
        "jammed_worsened_rad": jammed_worsened,
        "non_beak_jammed_worsened_rad": nb_jammed_worsened,
        "init_passive_rom_excess_rad": float(np.max(init_excess)),
        "self_pen_pass": self_pen_ok,
        "self_penetration_min_m": self_pen_min,
        "init_self_penetration_m": float(init_self_pen),
        "self_pen_post_clear_min_m": self_pen_post_clear_min,
        "drive_pass": drive_ok,
        "positive_power_peak_w": full_safety.get("positive_power_peak_w"),
        "torque_readback_max_error": full_safety.get("torque_readback_max_error"),
        "hold_10s_pass": hold_ok,
        "non_beak_hold_10s_pass": nb_hold_ok,
        "hold_metrics": hold_metrics,
    }


def build_pickup_scenario(kind: str, mass: str, hot: bool, trial_index: int) -> dict[str, Any]:
    """Generate deterministic randomized cargo pose, robot initial yaw, and non-trivial placement zone."""
    if kind not in CARGO_KINDS:
        raise ValueError(f"Unknown cargo kind {kind!r}")
    seed_seq = np.random.SeedSequence(
        [
            99301,
            CARGO_KINDS.index(kind),
            0 if mass == "light" else 1,
            1 if hot else 0,
            trial_index,
        ]
    )
    rng = np.random.default_rng(seed_seq)
    robot_yaw = float(rng.uniform(-math.pi, math.pi))
    c_y, s_y = math.cos(robot_yaw), math.sin(robot_yaw)

    d_obj = float(rng.uniform(0.28, 0.54))
    lat_obj = float(rng.uniform(-0.14, 0.14))
    obj_x = d_obj * c_y - lat_obj * s_y
    obj_y = d_obj * s_y + lat_obj * c_y
    cargo_yaw = float(rng.uniform(-math.pi, math.pi))

    for _ in range(64):
        d_zone = float(rng.uniform(0.24, 0.55))
        lat_zone = float(rng.uniform(-0.32, 0.32))
        if math.hypot(d_zone - d_obj, lat_zone - lat_obj) >= 0.20:
            break
    zone_x = d_zone * c_y - lat_zone * s_y
    zone_y = d_zone * s_y + lat_zone * c_y

    return {
        "id": f"{kind}__{mass}_{'hot' if hot else 'cold'}__{trial_index:02d}",
        "kind": kind,
        "robot_yaw_rad": robot_yaw,
        "joint_jitter": rng.uniform(-0.010, 0.010, 18),
        "pose": CargoPose(x=obj_x, y=obj_y, yaw=cargo_yaw, drop_height=0.0001),
        "placement_xy": (float(zone_x), float(zone_y)),
    }


def score_pickup_trial(
    trace: CargoRawTrace,
    grader: PickupGrader,
    world: CargoWorld,
    *,
    stand_onset_s: float | None,
    max_completion_s: float = PICKUP_MAX_COMPLETION_S,
) -> dict[str, Any]:
    """Score pickup completion < 15s, zero ROM/forbidden/self-pen faults, and return to quiet stand."""
    grade = grader.result()
    safety = score_safety(trace, world.spec) if trace.rows else {"pass": False, "reason": "empty_trace"}
    a = trace.arrays() if trace.rows else None

    pickup_at = grade.get("pickup_at")
    place_at = grade.get("place_at")
    completed_under_limit = bool(
        pickup_at is not None
        and place_at is not None
        and float(place_at) < max_completion_s
    )
    no_forbidden_cargo = not bool(grade.get("forbidden_ground_geoms"))

    quiet_stand_ok = False
    quiet_stand_metrics: dict[str, Any] = {"stand_reached": stand_onset_s is not None}
    if a is not None and stand_onset_s is not None:
        t = a["time"]
        hold_mask = t >= stand_onset_s - 1e-9
        if np.any(hold_mask):
            hold_dur = float(t[hold_mask][-1] - t[hold_mask][0] + DT)
            stat = stationary(a, stand_onset_s, hold_dur, settle=0.5)
            z_err = float(np.abs(a["pre_qpos"][hold_mask, 2] - world.spec.stand[2]).max())
            beak_q = a["pre_qpos"][hold_mask, world.spec.qpos_adr[5]]
            beak_max_abs = float(np.abs(beak_q).max())
            cargo_xy = world.data.xipos[world.cargo.body, :2]
            zone_dist = float(np.linalg.norm(cargo_xy - grader.placement_xy))
            quiet_stand_ok = bool(
                hold_dur >= 2.0 - DT * 1.1
                and stat.get("pass")
                and z_err <= 0.015
                and beak_max_abs <= 0.025
                and zone_dist <= grader.placement_radius
            )
            quiet_stand_metrics.update(
                {
                    "hold_duration_s": hold_dur,
                    "max_z_err_m": z_err,
                    "beak_max_abs_rad": beak_max_abs,
                    "final_cargo_zone_dist_m": zone_dist,
                    "stationary": stat,
                }
            )

    passed = bool(
        completed_under_limit
        and no_forbidden_cargo
        and safety.get("pass")
        and quiet_stand_ok
    )
    return {
        "pass": passed,
        "completed_under_limit": completed_under_limit,
        "max_completion_s": max_completion_s,
        "pickup_at_s": pickup_at,
        "place_at_s": place_at,
        "no_forbidden_cargo_ground": no_forbidden_cargo,
        "grade": grade,
        "safety": safety,
        "quiet_stand_pass": quiet_stand_ok,
        "quiet_stand_metrics": quiet_stand_metrics,
    }


def summarize_cells(
    trials: Sequence[dict[str, Any]],
    *,
    cell_keys: Sequence[str],
    required_per_cell: int,
    total_per_cell: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Aggregate blind cell pass/fail counts (e.g. >= 18/20 per cell)."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for tr in trials:
        key = tuple(tr[k] for k in cell_keys)
        grouped.setdefault(key, []).append(tr)

    cells = []
    all_pass = bool(grouped)
    for key, items in sorted(grouped.items()):
        passed = sum(1 for it in items if it.get("pass"))
        total = len(items)
        cell_pass = bool(total == total_per_cell and passed >= required_per_cell)
        all_pass = all_pass and cell_pass
        cell_entry = {k: v for k, v in zip(cell_keys, key, strict=True)}
        cell_entry.update(
            {
                "passed": passed,
                "total": total,
                "required": required_per_cell,
                "pass": cell_pass,
                "failed_ids": [it["id"] for it in items if not it.get("pass")],
            }
        )
        cells.append(cell_entry)
    return cells, all_pass
