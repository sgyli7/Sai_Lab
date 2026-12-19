"""Goose V3 100 Hz implicit-PD CPU and MJWarp GPU cargo worlds with 17x11 height-scan & DR."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import replace
from functools import lru_cache
import math
from typing import Any, Callable, Sequence

import mujoco
import numpy as np
import torch
from torch import Tensor

from ...cargo import CargoBinding, CargoPose, KINDS, cargo_model
from ...plant import RobotSpec, contract as load_contract, load_model, spec_for
from ..abi import (
    V3_BEAK_AXIS,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HEIGHT_SCAN_DIM,
    V3_IMPLICIT_KD,
    V3_JOINT_ORDER,
    V3_N_JOINTS,
    V3_PHYSICS_DT,
    V3_SUBSTEPS,
    V3_TERRAIN_FLOOR_GROUP,
    V3ImplicitDrive,
    v3_height_scan_points_local,
)
from ..terrain_arena import (
    DEFAULT_FRICTION,
    V3BatchDrive,
    V3SensorActuatorDR,
    V3SensorActuatorDRConfig,
    query_height_scan_cpu,
    query_height_scan_gpu,
)

CARGO_KINDS: tuple[str, ...] = tuple(KINDS)


@lru_cache(maxsize=2)
def _v3_robot_spec(mass: str) -> RobotSpec:
    return spec_for(mass, load_model(mass))
_POSE_OUTPUTS: tuple[str, ...] = (
    "xpos",
    "xquat",
    "xanchor",
    "xaxis",
    "xmat",
    "xipos",
    "ximat",
    "geom_xpos",
    "geom_xmat",
    "site_xpos",
    "site_xmat",
    "subtree_com",
    "cinert",
    "cdof",
    "cvel",
    "cdof_dot",
)
_INTEGRATION_FIELDS: tuple[str, ...] = (
    "time",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "subtree_linvel",
    "eq_active",
    "cvel",
    "cdof_dot",
)


def build_v3_cargo_model(
    kind: str = "standard",
    mass: str = "light",
    pose: CargoPose = CargoPose(),
    *,
    implicit_kd: bool = V3_IMPLICIT_KD,
    physics_dt: float = V3_PHYSICS_DT,
    enable_multiccd: bool = True,
) -> mujoco.MjModel:
    """Build an in-memory 100 Hz implicit-PD MuJoCo 3.15.0 cargo model without modifying frozen assets."""
    base = cargo_model(kind, mass, pose)
    model = copy.copy(base)
    model.opt.timestep = float(physics_dt)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if enable_multiccd:
        model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)

    contract = load_contract(mass)
    by_name = {row["name"]: row for row in contract["joints"]}
    if implicit_kd:
        for name in V3_JOINT_ORDER:
            jnt_id = int(model.joint(name).id)
            dof = int(model.jnt_dofadr[jnt_id])
            model.dof_damping[dof] = float(model.dof_damping[dof]) + float(by_name[name]["kd_nm_s_rad"])

    # Assign ground geom to V3_TERRAIN_FLOOR_GROUP so downward 17x11 height-scan queries hit the floor
    ground_id = int(model.geom("ground").id)
    model.geom_group[ground_id] = V3_TERRAIN_FLOOR_GROUP
    if model.nhfield != 0:
        raise RuntimeError(f"V3 cargo model forbids hfields, found nhfield={model.nhfield}")
    return model


def _pad_tip_and_center_local(model: mujoco.MjModel, cargo: CargoBinding) -> tuple[np.ndarray, np.ndarray, list[int]]:
    pad_gids = [
        int(model.geom("upper_grip_cassette_pad__grip_plane").id),
        int(model.geom("lower_grip_cassette_pad__grip_plane").id),
    ]
    pad_centers: list[np.ndarray] = []
    pad_tips: list[np.ndarray] = []
    for gid in pad_gids:
        wf = cargo.pads[gid]
        verts = wf.vertices[
            np.any(np.abs(wf.vertices @ wf.planes[wf.inner, :3].T + wf.planes[wf.inner, 3]) < 3e-8, axis=1)
        ]
        pad_centers.append(verts.mean(axis=0).astype(np.float32))
        z_cut = float(np.quantile(verts[:, 2], 0.65))
        pad_tips.append(verts[verts[:, 2] >= z_cut].mean(axis=0).astype(np.float32))
    return np.stack(pad_centers), np.stack(pad_tips), pad_gids


class V3CPUCargoWorld:
    """Single-env 100 Hz implicit-PD CPU MuJoCo 3.15.0 cargo world with WorkingFace & 17x11 height-scan."""

    def __init__(
        self,
        kind: str = "standard",
        mass: str = "light",
        *,
        pose: CargoPose = CargoPose(),
        hot: bool = False,
        seed: int = 17,
        implicit_kd: bool = V3_IMPLICIT_KD,
    ) -> None:
        self.kind = str(kind)
        self.mass = str(mass)
        self.pose = pose
        self.hot = bool(hot)
        self.seed = int(seed)
        self.implicit_kd = bool(implicit_kd)

        self.model = build_v3_cargo_model(self.kind, self.mass, self.pose, implicit_kd=self.implicit_kd)
        self.data = mujoco.MjData(self.model)
        self.spec: RobotSpec = _v3_robot_spec(self.mass)
        self.cargo = CargoBinding(self.model, self.kind)
        self.drive = V3ImplicitDrive(
            self.model,
            self.mass,
            hot=self.hot,
            implicit_kd=self.implicit_kd,
            dt_override=V3_PHYSICS_DT,
        )
        self.scratch = mujoco.MjData(self.model)

        self.torso_id = int(self.model.body("torso").id)
        self.feet_ids = [int(self.model.body(f"{side}_ankle_roll").id) for side in ("left", "right")]
        self.foot_geom_set = self.cargo.foot
        self.pad_local_centers, self.pad_tip_local, self.pad_gids = _pad_tip_and_center_local(self.model, self.cargo)
        self.head_bill_geom_mask = np.array(
            [
                any(tok in (self.model.geom(g).name or "") for tok in ("head", "bill", "beak", "grip_cassette_pad"))
                for g in range(self.model.ngeom)
            ],
            dtype=bool,
        )
        self.steps = 0
        self.reset()

    def reset(
        self,
        *,
        qpos: np.ndarray | None = None,
        qvel: np.ndarray | None = None,
        hot: bool | None = None,
    ) -> None:
        if hot is not None:
            self.hot = bool(hot)
        self.drive = V3ImplicitDrive(
            self.model,
            self.mass,
            hot=self.hot,
            implicit_kd=self.implicit_kd,
            dt_override=V3_PHYSICS_DT,
        )
        mujoco.mj_resetData(self.model, self.data)
        if qpos is None:
            self.data.qpos[:27] = self.spec.stand
        else:
            self.data.qpos[:] = np.asarray(qpos, dtype=np.float64)
        if qvel is not None:
            self.data.qvel[:] = np.asarray(qvel, dtype=np.float64)
        self.steps = 0
        mujoco.mj_forward(self.model, self.data)

    def _pad_positions(self) -> tuple[np.ndarray, np.ndarray]:
        centers = np.empty((2, 3), dtype=np.float32)
        tips = np.empty((2, 3), dtype=np.float32)
        for idx, gid in enumerate(self.pad_gids):
            rmat = self.data.geom_xmat[gid].reshape(3, 3)
            gpos = self.data.geom_xpos[gid]
            centers[idx] = (rmat @ self.pad_local_centers[idx] + gpos).astype(np.float32)
            tips[idx] = (rmat @ self.pad_tip_local[idx] + gpos).astype(np.float32)
        return centers, tips

    def step(
        self,
        targets: np.ndarray,
        *,
        substeps: int = V3_SUBSTEPS,
        wrench: np.ndarray | None = None,
        observer: Callable[[V3CPUCargoWorld, np.ndarray, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        targets = np.asarray(targets, dtype=np.float64)
        lo, hi = self.drive.ranges.T
        if targets.shape != (V3_N_JOINTS,) or not np.isfinite(targets).all():
            raise ValueError("Expected finite 18-D radian target vector")
        if np.any(targets < lo - 1e-7) or np.any(targets > hi + 1e-7):
            raise ValueError("Position target outside V3 command bounds")

        foot_load_sub = np.zeros((substeps, 2), dtype=np.float64)
        foot_normal_sub = np.zeros((substeps, 2), dtype=np.float64)
        pad_force_sub = np.zeros((substeps, 2), dtype=np.float64)
        pad_normal_sub = np.zeros((substeps, 2, 3), dtype=np.float64)
        cargo_ground_sub = np.zeros(substeps, dtype=np.float64)
        robot_cargo_sub = np.zeros(substeps, dtype=np.float64)
        non_bill_cargo_sub = np.zeros(substeps, dtype=np.float64)
        cargo_clearance_sub = np.zeros(substeps, dtype=np.float64)

        hb_sub: list[float] = []
        other_sub: list[float] = []
        self_pen_min = 0.0
        pos_power_max = 0.0
        peak_torque = 0.0
        hard_lo, hard_hi = self.spec.hard_ranges.T
        qadr = self.drive.qadr
        rom_excess_all18 = 0.0
        rom_excess_nonbeak = 0.0
        raw = np.zeros(6, dtype=np.float64)
        ground_id = self.cargo.ground
        cargo_geoms = self.cargo.geoms

        def _accum_rom() -> None:
            nonlocal rom_excess_all18, rom_excess_nonbeak
            q_j = self.data.qpos[qadr]
            ex = np.maximum(0.0, np.maximum(hard_lo - q_j, q_j - hard_hi))
            rom_excess_all18 = max(rom_excess_all18, float(np.max(ex)))
            nb = max(float(np.max(ex[:V3_BEAK_AXIS])), float(np.max(ex[V3_BEAK_AXIS + 1 :])))
            rom_excess_nonbeak = max(rom_excess_nonbeak, nb)

        for s in range(substeps):
            _accum_rom()
            pre_qpos = self.data.qpos.copy()
            self.data.xfrc_applied.fill(0.0)
            if wrench is not None:
                self.data.xfrc_applied[:] = wrench
            self.drive.apply(self.data, targets)
            mujoco.mj_step(self.model, self.data)
            rec = self.drive.observe(self.data)
            pos_power_max = max(pos_power_max, float(rec["positive_joint_power"]))
            peak_torque = max(peak_torque, float(np.max(np.abs(rec["actual_joint_torque"]))))
            self.drive.history.clear()
            self.steps += 1
            _accum_rom()
            if observer is not None:
                observer(self, pre_qpos, rec)

            hb_s = 0.0
            other_s = 0.0
            have_pad = False
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                c1, c2 = (g1 in cargo_geoms), (g2 in cargo_geoms)

                if c1 or c2:
                    if c1 and c2:
                        continue
                    other_g = g2 if c1 else g1
                    mujoco.mj_contactForce(self.model, self.data, i, raw)
                    fn = max(0.0, float(raw[0]))
                    if fn <= 0.0:
                        continue
                    if other_g == ground_id:
                        cargo_ground_sub[s] += fn
                    elif other_g in self.cargo.robot:
                        robot_cargo_sub[s] += fn
                        if other_g not in self.cargo.bill:
                            non_bill_cargo_sub[s] += fn
                        if other_g in self.cargo.pads:
                            if not have_pad:
                                self.scratch.qpos[:] = pre_qpos
                                mujoco.mj_kinematics(self.model, self.scratch)
                                have_pad = True
                            outward = c.frame[:3] if g1 == other_g else -c.frame[:3]
                            if self.cargo.pads[other_g].contains(self.scratch, c.pos, outward, c.dist):
                                p_idx = self.pad_gids.index(other_g)
                                pad_force_sub[s, p_idx] += fn
                                pad_normal_sub[s, p_idx] += fn * outward
                    continue

                if g1 != ground_id and g2 != ground_id:
                    self_pen_min = min(self_pen_min, float(c.dist))
                    continue
                if g1 == ground_id and g2 == ground_id:
                    continue

                mujoco.mj_contactForce(self.model, self.data, i, raw)
                fn = max(0.0, float(raw[0]))
                fz = float((raw[:3] @ c.frame.reshape(3, 3))[2])
                e1 = g1 == ground_id
                other_g = g2 if e1 else g1
                other_b = int(self.model.geom_bodyid[other_g])
                signed_fz = max(0.0, fz if e1 else -fz)
                if other_b in self.feet_ids:
                    fidx = self.feet_ids.index(other_b)
                    foot_load_sub[s, fidx] += signed_fz
                    foot_normal_sub[s, fidx] += fn
                elif self.head_bill_geom_mask[other_g]:
                    hb_s += fn
                else:
                    other_s += fn

            hb_sub.append(hb_s)
            other_sub.append(other_s)
            cargo_clearance_sub[s] = self.cargo.clearance(self.model, self.data)

        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        foot_load = foot_load_sub[-1]
        foot_normal = foot_normal_sub[-1]
        head_beak_n = max(hb_sub) if hb_sub else 0.0
        other_force_n = max(other_sub) if other_sub else 0.0
        forbidden_ground_n = max(
            (hb + ot for hb, ot in zip(hb_sub, other_sub, strict=True)),
            default=0.0,
        )
        foot_contact = (np.maximum(foot_load, foot_normal) > V3_FOOT_CONTACT_FORCE_THRESHOLD_N).astype(np.float32)
        foot_pos = np.stack([self.data.xipos[b].copy() for b in self.feet_ids], axis=0)
        foot_up = np.array([float(self.data.xmat[b, 8]) for b in self.feet_ids], dtype=np.float64)
        pad_pos, pad_tip_pos = self._pad_positions()
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "foot_load": foot_load,
            "foot_normal": foot_normal,
            "foot_contact": foot_contact,
            "head_beak_force_n": head_beak_n,
            "head_beak_substeps_n": hb_sub,
            "other_force_n": other_force_n,
            "forbidden_ground_n": forbidden_ground_n,
            "torso_com": self.data.subtree_com[self.torso_id].copy(),
            "torso_pos": self.data.xpos[self.torso_id].copy(),
            "torso_rot": self.data.xmat[self.torso_id].reshape(3, 3).copy(),
            "foot_pos": foot_pos,
            "foot_up": foot_up,
            "pad_pos": pad_pos,
            "pad_tip_pos": pad_tip_pos,
            "cargo_pos": self.data.xpos[self.cargo.body].copy(),
            "cargo_com": self.data.xipos[self.cargo.body].copy(),
            "cargo_rot": self.data.xmat[self.cargo.body].reshape(3, 3).copy(),
            "cargo_clearance": float(cargo_clearance_sub[-1]),
            "cargo_clearance_sub": cargo_clearance_sub,
            "pad_force_sub": pad_force_sub,
            "pad_normal_sub": pad_normal_sub,
            "cargo_ground_force_sub": cargo_ground_sub,
            "robot_cargo_force_sub": robot_cargo_sub,
            "non_bill_cargo_force_sub": non_bill_cargo_sub,
            "self_penetration_min_m": self_pen_min,
            "rom_excess_all18": rom_excess_all18,
            "rom_excess_nonbeak": rom_excess_nonbeak,
            "positive_power_w": pos_power_max,
            "peak_torque_nm": peak_torque,
            "max_thermal": float(np.max(self.drive.thermal)),
            "ncon": int(self.data.ncon),
        }

    def query_height_scan(self, *, extero_valid: float = 1.0) -> np.ndarray:
        return query_height_scan_cpu(self.model, self.data, extero_valid=extero_valid)


# ---------------------------------------------------------------------------
# Batched GPU MJWarp 3.15.0 100 Hz Implicit-PD Cargo World (Lazy Warp Import)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _init_warp_mjw() -> tuple[Any, Any]:
    import sys
    import warp as wp

    mode = wp.DeterministicMode.NOT_GUARANTEED
    if "mujoco_warp" not in sys.modules:
        wp.config.deterministic = mode
        wp.config.deterministic_max_records = 32
    wp.init()
    import mujoco_warp as mjw

    return wp, mjw


def _masked_copy(destination: Tensor, selected: Tensor, source: Tensor | float) -> None:
    mask = selected.reshape((len(selected),) + (1,) * (destination.ndim - 1))
    src = source if isinstance(source, Tensor) else destination.new_full((), float(source))
    torch.where(mask, src, destination, out=destination)


@lru_cache(maxsize=1)
def _build_v3_cargo_kernels():
    wp, _mjw = _init_warp_mjw()
    from mujoco_warp._src.support import contact_force_fn
    from mujoco_warp._src.types import ContactType, vec5
    from ..terrain_arena import _build_v3_warp_kernels

    globals()["wp"] = wp
    globals()["vec5"] = vec5
    globals()["contact_force_fn"] = contact_force_fn

    _CONSTRAINT = wp.constant(int(ContactType.CONSTRAINT))
    _GEOM_BOX = wp.constant(int(mujoco.mjtGeom.mjGEOM_BOX))
    _GEOM_ELLIPSOID = wp.constant(int(mujoco.mjtGeom.mjGEOM_ELLIPSOID))
    _GEOM_CYLINDER = wp.constant(int(mujoco.mjtGeom.mjGEOM_CYLINDER))
    _, _, scale_kp_k, _, _, _ = _build_v3_warp_kernels()

    @wp.struct
    class V3CargoGeom:
        ground: int
        floor_z: float
        qadr: wp.array(dtype=int)
        dadr: wp.array(dtype=int)
        hard_lo: wp.array(dtype=float)
        hard_hi: wp.array(dtype=float)
        geom_role: wp.array(dtype=int)  # 0=ground, 1=left_foot, 2=right_foot, 3=head_bill, 4=other_robot, 5=cargo
        is_bill: wp.array(dtype=int)
        geom_pad: wp.array(dtype=int)
        cargo_geoms: wp.array(dtype=int)
        cargo_geom_types: wp.array(dtype=int)
        cargo_geom_sizes: wp.array(dtype=wp.vec3)
        pad_nplanes: wp.array(dtype=int)
        pad_planes: wp.array2d(dtype=wp.vec4)
        pad_inner: wp.array2d(dtype=int)

    @wp.struct
    class V3CargoReadings:
        foot_load_sub: wp.array3d(dtype=float)
        foot_normal_sub: wp.array3d(dtype=float)
        head_bill_force_sub: wp.array2d(dtype=float)
        other_force_sub: wp.array2d(dtype=float)
        forbidden_sub: wp.array2d(dtype=float)
        self_pen_sub: wp.array2d(dtype=float)
        rom_excess_sub: wp.array2d(dtype=float)
        pos_power_sub: wp.array2d(dtype=float)
        pad_force_sub: wp.array3d(dtype=float)
        pad_normal_sub: wp.array4d(dtype=float)
        cargo_ground_force_sub: wp.array2d(dtype=float)
        robot_cargo_force_sub: wp.array2d(dtype=float)
        non_bill_cargo_force_sub: wp.array2d(dtype=float)
        cargo_clearance_sub: wp.array2d(dtype=float)
        overflow_sub: wp.array2d(dtype=int)

    globals()["V3CargoGeom"] = V3CargoGeom
    globals()["V3CargoReadings"] = V3CargoReadings

    @wp.func
    def _working_face_contains(
        geom: V3CargoGeom,
        pad_idx: int,
        rot: wp.mat33,
        gpos: wp.vec3,
        pos: wp.vec3,
        outward: wp.vec3,
        distance: float,
    ) -> bool:
        midpoint = pos - 0.5 * distance * outward - gpos
        local_pt = wp.transpose(rot) * midpoint
        local_n = wp.transpose(rot) * outward
        n_planes = geom.pad_nplanes[pad_idx]
        max_offset = float(-1e9)
        has_inner = int(0)
        for k in range(n_planes):
            pl = geom.pad_planes[pad_idx, k]
            pnorm = wp.vec3(pl[0], pl[1], pl[2])
            offset = wp.dot(pnorm, local_pt) + pl[3]
            max_offset = wp.max(max_offset, offset)
            if geom.pad_inner[pad_idx, k] != 0:
                if wp.abs(offset) <= 0.00045 and wp.dot(pnorm, local_n) >= 0.7:
                    has_inner = 1
        return (max_offset <= 0.001) and (has_inner != 0)

    @wp.func
    def _rom_max18(geom: V3CargoGeom, qpos: wp.array2d(dtype=float), world: int) -> float:
        ex = float(0.0)
        for j in range(18):
            q = qpos[world, geom.qadr[j]]
            if not wp.isfinite(q):
                return wp.inf
            ex = wp.max(ex, wp.max(geom.hard_lo[j] - q, q - geom.hard_hi[j]))
        return ex

    @wp.kernel(enable_backward=False)
    def _v3_cargo_before(
        geom: V3CargoGeom,
        rd: V3CargoReadings,
        qpos: wp.array2d(dtype=float),
        substep: int,
        physics_overflow: wp.array(dtype=int),
    ):
        w = wp.tid()
        if substep == 0:
            physics_overflow[w] = 0
        rd.rom_excess_sub[w, substep] = _rom_max18(geom, qpos, w)
        rd.head_bill_force_sub[w, substep] = 0.0
        rd.other_force_sub[w, substep] = 0.0
        rd.forbidden_sub[w, substep] = 0.0
        rd.self_pen_sub[w, substep] = 0.0
        rd.pos_power_sub[w, substep] = 0.0
        rd.cargo_ground_force_sub[w, substep] = 0.0
        rd.robot_cargo_force_sub[w, substep] = 0.0
        rd.non_bill_cargo_force_sub[w, substep] = 0.0
        rd.cargo_clearance_sub[w, substep] = 0.0
        rd.overflow_sub[w, substep] = 0
        for side in range(2):
            rd.foot_load_sub[w, substep, side] = 0.0
            rd.foot_normal_sub[w, substep, side] = 0.0
            rd.pad_force_sub[w, substep, side] = 0.0
            for ax in range(3):
                rd.pad_normal_sub[w, substep, side, ax] = 0.0

    @wp.kernel(enable_backward=False)
    def _v3_cargo_collect(
        geom: V3CargoGeom,
        rd: V3CargoReadings,
        nworld: int,
        substep: int,
        cone: int,
        nacon: wp.array(dtype=int),
        nefc: wp.array(dtype=int),
        njmax: int,
        worldid_arr: wp.array(dtype=int),
        geom_arr: wp.array(dtype=wp.vec2i),
        type_arr: wp.array(dtype=int),
        dist_arr: wp.array(dtype=float),
        pos_arr: wp.array(dtype=wp.vec3),
        frame_arr: wp.array(dtype=wp.mat33),
        friction_arr: wp.array(dtype=vec5),
        dim_arr: wp.array(dtype=int),
        efc_address_arr: wp.array2d(dtype=int),
        adhesion_arr: wp.array(dtype=float),
        efc_force: wp.array2d(dtype=float),
        geom_xpos: wp.array2d(dtype=wp.vec3),
        geom_xmat: wp.array2d(dtype=wp.mat33),
    ):
        cid = wp.tid()
        if cid >= nacon[0] or (type_arr[cid] & _CONSTRAINT) == 0:
            return
        w = worldid_arr[cid]
        if w < 0 or w >= nworld or nefc[w] > njmax:
            return
        pair = geom_arr[cid]
        g1, g2 = pair[0], pair[1]
        if g1 < 0 or g2 < 0:
            return
        r1 = geom.geom_role[g1]
        r2 = geom.geom_role[g2]

        # Case 1: Cargo contact (role 5)
        if r1 == 5 or r2 == 5:
            if r1 == 5 and r2 == 5:
                return
            other = g2 if r1 == 5 else g1
            row = efc_address_arr[cid, 0]
            if row < 0 or row >= njmax:
                return
            reaction = contact_force_fn(
                cone, frame_arr, friction_arr, dim_arr, efc_address_arr,
                adhesion_arr, efc_force, njmax, nacon, w, cid, False,
            )
            fn = float(reaction[0])
            if fn <= 0.0:
                return
            if other == geom.ground:
                wp.atomic_add(rd.cargo_ground_force_sub, w, substep, fn)
                return
            wp.atomic_add(rd.robot_cargo_force_sub, w, substep, fn)
            if geom.is_bill[other] == 0:
                wp.atomic_add(rd.non_bill_cargo_force_sub, w, substep, fn)
            pad_idx = geom.geom_pad[other]
            if pad_idx >= 0:
                frame = frame_arr[cid]
                outward = frame[0] if g1 == other else -frame[0]
                if _working_face_contains(
                    geom, pad_idx, geom_xmat[w, other], geom_xpos[w, other], pos_arr[cid], outward, dist_arr[cid]
                ):
                    wp.atomic_add(rd.pad_force_sub, w, substep, pad_idx, fn)
                    wp.atomic_add(rd.pad_normal_sub, w, substep, pad_idx, 0, fn * outward[0])
                    wp.atomic_add(rd.pad_normal_sub, w, substep, pad_idx, 1, fn * outward[1])
                    wp.atomic_add(rd.pad_normal_sub, w, substep, pad_idx, 2, fn * outward[2])
            return

        # Case 2: Robot <-> Robot self penetration
        if r1 != 0 and r2 != 0:
            wp.atomic_min(rd.self_pen_sub, w, substep, dist_arr[cid])
            return
        if r1 == 0 and r2 == 0:
            return

        # Case 3: Robot <-> Ground
        row = efc_address_arr[cid, 0]
        if row < 0 or row >= njmax:
            return
        reaction = contact_force_fn(
            cone, frame_arr, friction_arr, dim_arr, efc_address_arr,
            adhesion_arr, efc_force, njmax, nacon, w, cid, False,
        )
        fn = wp.max(0.0, float(reaction[0]))
        dir_sign = float(1.0)
        rob_role = r2
        if r2 == 0:
            dir_sign = -1.0
            rob_role = r1
        fz = wp.max(0.0, dir_sign * (wp.spatial_top(reaction) @ frame_arr[cid])[2])
        if rob_role == 1:
            wp.atomic_add(rd.foot_load_sub, w, substep, 0, fz)
            wp.atomic_add(rd.foot_normal_sub, w, substep, 0, fn)
        elif rob_role == 2:
            wp.atomic_add(rd.foot_load_sub, w, substep, 1, fz)
            wp.atomic_add(rd.foot_normal_sub, w, substep, 1, fn)
        elif rob_role == 3:
            wp.atomic_add(rd.head_bill_force_sub, w, substep, fn)
            wp.atomic_add(rd.forbidden_sub, w, substep, fn)
        else:
            wp.atomic_add(rd.other_force_sub, w, substep, fn)
            wp.atomic_add(rd.forbidden_sub, w, substep, fn)

    @wp.kernel(enable_backward=False)
    def _v3_cargo_after(
        geom: V3CargoGeom,
        rd: V3CargoReadings,
        qpos: wp.array2d(dtype=float),
        qvel: wp.array2d(dtype=float),
        actuator_force: wp.array2d(dtype=float),
        geom_xpos: wp.array2d(dtype=wp.vec3),
        geom_xmat: wp.array2d(dtype=wp.mat33),
        nacon: wp.array(dtype=int),
        ncollision: wp.array(dtype=int),
        nefc: wp.array(dtype=int),
        naconmax: int,
        njmax: int,
        substep: int,
        overflow_all: wp.array(dtype=int),
    ):
        w = wp.tid()
        rd.rom_excess_sub[w, substep] = wp.max(rd.rom_excess_sub[w, substep], _rom_max18(geom, qpos, w))
        pos_p = float(0.0)
        for j in range(18):
            pj = actuator_force[w, j] * qvel[w, geom.dadr[j]]
            if pj > 0.0:
                pos_p += pj
        rd.pos_power_sub[w, substep] = pos_p

        min_clr = float(1.0e9)
        for idx in range(2):
            gid = geom.cargo_geoms[idx]
            z = geom_xpos[w, gid][2]
            vertical = geom_xmat[w, gid][2]
            if not wp.isfinite(z) or not wp.isfinite(vertical[0]) or not wp.isfinite(vertical[1]) or not wp.isfinite(vertical[2]):
                min_clr = wp.nan
                break
            gtype = geom.cargo_geom_types[idx]
            sz = geom.cargo_geom_sizes[idx]
            radius = float(0.0)
            if gtype == _GEOM_BOX:
                radius = wp.abs(vertical[0]) * sz[0] + wp.abs(vertical[1]) * sz[1] + wp.abs(vertical[2]) * sz[2]
            elif gtype == _GEOM_ELLIPSOID:
                vx = vertical[0] * sz[0]
                vy = vertical[1] * sz[1]
                vz = vertical[2] * sz[2]
                radius = wp.sqrt(vx * vx + vy * vy + vz * vz)
            elif gtype == _GEOM_CYLINDER:
                radius = sz[0] * wp.sqrt(vertical[0] * vertical[0] + vertical[1] * vertical[1]) + sz[1] * wp.abs(vertical[2])
            min_clr = wp.min(min_clr, z - radius - geom.floor_z)
        rd.cargo_clearance_sub[w, substep] = min_clr

        ov = int(0)
        if nacon[0] > naconmax:
            ov = ov | 1
        if ncollision[0] > naconmax:
            ov = ov | 2
        if nefc[w] > njmax:
            ov = ov | 4
        rd.overflow_sub[w, substep] = ov
        if substep == 0:
            overflow_all[w] = ov
        else:
            overflow_all[w] = overflow_all[w] | ov

    return (
        V3CargoGeom,
        V3CargoReadings,
        scale_kp_k,
        _v3_cargo_before,
        _v3_cargo_collect,
        _v3_cargo_after,
    )


class _V3CargoGroup:
    """One (cargo_kind, mass) MJWarp 3.15.0 100 Hz implicit-PD GPU group with cold/hot thermal split."""

    def __init__(
        self,
        kind: str,
        mass: str,
        count: int,
        device: torch.device,
        nconmax: int,
        njmax: int,
        *,
        dr_cfg: V3SensorActuatorDRConfig,
        enable_physics_dr: bool = True,
        use_cuda_graph: bool = True,
        implicit_kd: bool = V3_IMPLICIT_KD,
    ) -> None:
        wp, mjw = _init_warp_mjw()
        self.wp, self.mjw = wp, mjw
        self.kind = kind
        self.mass = mass
        self.count = int(count)
        self.device = device
        self.enable_physics_dr = bool(enable_physics_dr)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.dr_cfg = dr_cfg
        if self.count < 2 or self.count % 2 != 0:
            raise ValueError(f"_V3CargoGroup requires even count >= 2, got {count}")

        self.model = build_v3_cargo_model(kind, mass, CargoPose(), implicit_kd=implicit_kd)
        self.spec = _v3_robot_spec(mass)
        self.cargo = CargoBinding(self.model, kind)

        self.compute_stream = torch.cuda.Stream(device=self.device)
        self.warp_stream = wp.stream_from_torch(self.compute_stream)
        batch_sizes: dict[str, int] = {}
        if self.enable_physics_dr:
            batch_sizes = {
                "geom_friction": self.count,
                "geom_solref": self.count,
                "dof_damping": self.count,
            }

        V3CargoGeom, V3CargoReadings, scale_kp_k, before_k, collect_k, after_k = _build_v3_cargo_kernels()
        self._scale_kp_kernel = scale_kp_k
        self._before_kernel = before_k
        self._collect_kernel = collect_k
        self._after_kernel = after_k

        with torch.cuda.stream(self.compute_stream), wp.ScopedStream(self.warp_stream):
            self.wmodel = mjw.put_model(self.model, batch_sizes=batch_sizes)
            self.wdata = mjw.make_data(self.model, nworld=self.count, nconmax=int(nconmax), njmax=int(njmax))
            self.driver = V3BatchDrive(
                self.model,
                mass,
                self.count,
                str(self.device),
                implicit_kd=implicit_kd,
                dt=V3_PHYSICS_DT,
                thermal_period_steps=V3_SUBSTEPS,
            )

            self.torso_id = int(self.model.body("torso").id)
            self.left_foot_body = int(self.model.body("left_ankle_roll").id)
            self.right_foot_body = int(self.model.body("right_ankle_roll").id)
            self.foot_ids = torch.tensor([self.left_foot_body, self.right_foot_body], device=self.device, dtype=torch.long)
            self.ground_gid = int(self.cargo.ground)

            pad_centers, pad_tips, pad_gids = _pad_tip_and_center_local(self.model, self.cargo)
            self.pad_local_centers = torch.as_tensor(pad_centers, device=self.device, dtype=torch.float32)
            self.pad_tip_local = torch.as_tensor(pad_tips, device=self.device, dtype=torch.float32)
            self.pad_gid_tensor = torch.tensor(pad_gids, device=self.device, dtype=torch.long)

            def upload(val: Any, dtype: Any) -> Any:
                return wp.array(np.ascontiguousarray(val), dtype=dtype, device=str(self.device))

            self.geom_struct = gs = V3CargoGeom()
            gs.ground = self.ground_gid
            gs.floor_z = float(self.cargo.floor)
            gs.qadr = upload(self.spec.qpos_adr.astype(np.int32), int)
            gs.dadr = upload(self.spec.qvel_adr.astype(np.int32), int)
            gs.hard_lo = upload(self.spec.hard_ranges[:, 0].astype(np.float32), float)
            gs.hard_hi = upload(self.spec.hard_ranges[:, 1].astype(np.float32), float)

            geom_role_np = np.zeros(self.model.ngeom, dtype=np.int32)
            is_bill_np = np.zeros(self.model.ngeom, dtype=np.int32)
            geom_pad_np = np.full(self.model.ngeom, -1, dtype=np.int32)
            for g in range(self.model.ngeom):
                b = int(self.model.geom_bodyid[g])
                if g == self.ground_gid or b == 0:
                    geom_role_np[g] = 0
                elif g in self.cargo.geoms:
                    geom_role_np[g] = 5
                elif b == self.left_foot_body:
                    geom_role_np[g] = 1
                elif b == self.right_foot_body:
                    geom_role_np[g] = 2
                else:
                    gname = self.model.geom(g).name or ""
                    if any(tok in gname for tok in ("head", "bill", "beak", "grip_cassette_pad")):
                        geom_role_np[g] = 3
                    else:
                        geom_role_np[g] = 4
                if g in self.cargo.bill:
                    is_bill_np[g] = 1
            for pidx, gid in enumerate(pad_gids):
                geom_pad_np[gid] = pidx
            gs.geom_role = upload(geom_role_np, int)
            gs.is_bill = upload(is_bill_np, int)
            gs.geom_pad = upload(geom_pad_np, int)

            c_geoms = sorted(self.cargo.geoms)
            gs.cargo_geoms = upload(c_geoms, int)
            gs.cargo_geom_types = upload([int(self.model.geom_type[g]) for g in c_geoms], int)
            gs.cargo_geom_sizes = upload(np.array([self.model.geom_size[g] for g in c_geoms], dtype=np.float32), wp.vec3)

            faces = [self.cargo.pads[gid] for gid in pad_gids]
            max_planes = max(len(f.planes) for f in faces)
            planes_arr = np.zeros((2, max_planes, 4), dtype=np.float32)
            inner_arr = np.zeros((2, max_planes), dtype=np.int32)
            nplanes = np.zeros(2, dtype=np.int32)
            for pidx, f in enumerate(faces):
                n_p = len(f.planes)
                nplanes[pidx] = n_p
                planes_arr[pidx, :n_p] = f.planes.astype(np.float32)
                inner_arr[pidx, :n_p] = f.inner.astype(np.int32)
            gs.pad_nplanes = upload(nplanes, int)
            gs.pad_planes = upload(planes_arr, wp.vec4)
            gs.pad_inner = upload(inner_arr, int)

            self.readings = rd = V3CargoReadings()
            self._reading_tensors: dict[str, Tensor] = {}
            r_shapes: dict[str, tuple[tuple[int, ...], Any]] = {
                "foot_load_sub": ((self.count, V3_SUBSTEPS, 2), float),
                "foot_normal_sub": ((self.count, V3_SUBSTEPS, 2), float),
                "head_bill_force_sub": ((self.count, V3_SUBSTEPS), float),
                "other_force_sub": ((self.count, V3_SUBSTEPS), float),
                "forbidden_sub": ((self.count, V3_SUBSTEPS), float),
                "self_pen_sub": ((self.count, V3_SUBSTEPS), float),
                "rom_excess_sub": ((self.count, V3_SUBSTEPS), float),
                "pos_power_sub": ((self.count, V3_SUBSTEPS), float),
                "pad_force_sub": ((self.count, V3_SUBSTEPS, 2), float),
                "pad_normal_sub": ((self.count, V3_SUBSTEPS, 2, 3), float),
                "cargo_ground_force_sub": ((self.count, V3_SUBSTEPS), float),
                "robot_cargo_force_sub": ((self.count, V3_SUBSTEPS), float),
                "non_bill_cargo_force_sub": ((self.count, V3_SUBSTEPS), float),
                "cargo_clearance_sub": ((self.count, V3_SUBSTEPS), float),
                "overflow_sub": ((self.count, V3_SUBSTEPS), int),
            }
            for name, (shape, dtype) in r_shapes.items():
                arr = wp.zeros(shape, dtype=dtype, device=str(self.device))
                setattr(rd, name, arr)
                self._reading_tensors[name] = wp.to_torch(arr)

            # Height scan over ground geom
            self.env_tile_id = torch.zeros(self.count, device=self.device, dtype=torch.int32)
            self.env_tile_id_wp = wp.from_torch(self.env_tile_id)
            self.tile_floor_geoms_wp = wp.array(np.array([[self.ground_gid]], dtype=np.int32), dtype=wp.int32, device=str(self.device))
            self.tile_floor_count_wp = wp.array(np.array([1], dtype=np.int32), dtype=wp.int32, device=str(self.device))
            self.local_xy_wp = wp.array(v3_height_scan_points_local(), dtype=wp.vec2, device=str(self.device))
            self.extero_valid = torch.ones(self.count, device=self.device, dtype=torch.float32)
            self.extero_valid_wp = wp.from_torch(self.extero_valid)
            self.raw_height_scan = torch.zeros((self.count, V3_HEIGHT_SCAN_DIM), device=self.device, dtype=torch.float32)
            self.raw_height_scan_wp = wp.from_torch(self.raw_height_scan)

            self.targets = torch.zeros((self.count, V3_N_JOINTS), device=self.device, dtype=torch.float32)
            self.wtargets = wp.from_torch(self.targets)
            self.effective_targets = torch.zeros((self.count, V3_N_JOINTS), device=self.device, dtype=torch.float32)
            self.weffective_targets = wp.from_torch(self.effective_targets)
            self.env_kp_scale = torch.ones((self.count, V3_N_JOINTS), device=self.device, dtype=torch.float32)
            self.env_kp_scale_wp = wp.from_torch(self.env_kp_scale)
            self.env_friction_scale = torch.ones(self.count, device=self.device, dtype=torch.float32)
            self.env_damping_scale = torch.ones(self.count, device=self.device, dtype=torch.float32)

            self.qadr_wp = gs.qadr
            self.cmd_lo_wp = upload(self.spec.command_ranges[:, 0].astype(np.float32), float)
            self.cmd_hi_wp = upload(self.spec.command_ranges[:, 1].astype(np.float32), float)

            self.qpos = wp.to_torch(self.wdata.qpos)
            self.qvel = wp.to_torch(self.wdata.qvel)
            self.overflow = wp.to_torch(self.wdata.overflow)
            self.thermal = self.driver.thermal
            self.invalid = self.driver.invalid
            self.leg_guard_gain = wp.to_torch(self.driver.leg_guard_gain_wp)
            self.eq_active0 = wp.to_torch(self.wmodel.eq_active0)

            self.integration = {
                name: wp.to_torch(getattr(self.wdata, name))
                for name in _INTEGRATION_FIELDS
                if getattr(self.wdata, name).size
            }
            self.pose_data = replace(
                self.wdata,
                **{name: wp.clone(getattr(self.wdata, name)) for name in _POSE_OUTPUTS},
            )
            self.pose_rows = {
                name: wp.to_torch(getattr(self.pose_data, name))
                for name in ("subtree_com", "xpos", "xmat", "xipos", "site_xpos", "geom_xpos", "geom_xmat", "cvel", "cdof_dot")
            }
            self.pad_pos_buf = torch.zeros((self.count, 2, 3), device=self.device, dtype=torch.float32)
            self.pad_tip_buf = torch.zeros((self.count, 2, 3), device=self.device, dtype=torch.float32)
            self.boundary = {name: value.clone() for name, value in self._pose_views()}

            default_q = self.model.qpos0.copy()
            default_q[:27] = self.spec.stand
            self.default_q = torch.as_tensor(default_q, device=self.device, dtype=torch.float32)
            self.default_hot = (torch.arange(self.count, device=self.device, dtype=torch.long) % 2) == 1
            self.sensor_dr = V3SensorActuatorDR(self.count, self.device, self.dr_cfg)
            self.base_dof_damping = wp.to_torch(self.wmodel.dof_damping).clone()
            self.base_geom_friction = wp.to_torch(self.wmodel.geom_friction).clone()

            self._graph = None
            self._warmed = False

    def _pose_views(self) -> tuple[tuple[str, Tensor], ...]:
        gpos = self.pose_rows["geom_xpos"].index_select(1, self.pad_gid_tensor)
        gmat = self.pose_rows["geom_xmat"].index_select(1, self.pad_gid_tensor)
        self.pad_pos_buf.copy_(gpos + torch.einsum("npij,pj->npi", gmat, self.pad_local_centers))
        self.pad_tip_buf.copy_(gpos + torch.einsum("npij,pj->npi", gmat, self.pad_tip_local))
        return (
            ("torso_com", self.pose_rows["subtree_com"][:, self.torso_id]),
            ("torso_pos", self.pose_rows["xpos"][:, self.torso_id]),
            ("torso_rot", self.pose_rows["xmat"][:, self.torso_id].reshape(self.count, 3, 3)),
            ("foot_pos", self.pose_rows["xipos"].index_select(1, self.foot_ids)),
            (
                "foot_up",
                torch.stack(
                    (
                        self.pose_rows["xmat"][:, self.left_foot_body].reshape(self.count, 9)[:, 8],
                        self.pose_rows["xmat"][:, self.right_foot_body].reshape(self.count, 9)[:, 8],
                    ),
                    dim=1,
                ),
            ),
            ("cargo_pos", self.pose_rows["xpos"][:, self.cargo.body]),
            ("cargo_com", self.pose_rows["xipos"][:, self.cargo.body]),
            ("cargo_rot", self.pose_rows["xmat"][:, self.cargo.body].reshape(self.count, 3, 3)),
            ("pad_pos", self.pad_pos_buf),
            ("pad_tip_pos", self.pad_tip_buf),
        )

    def _apply_physics_dr(self, mask: Tensor) -> None:
        idx = mask.nonzero().flatten()
        if len(idx) == 0:
            return
        n = len(idx)
        lo_kp, hi_kp = self.dr_cfg.kp_scale_range
        self.env_kp_scale[idx] = lo_kp + (hi_kp - lo_kp) * torch.rand(
            (n, V3_N_JOINTS), device=self.device, generator=self.sensor_dr.rng
        )
        if self.wmodel.dof_damping.shape[0] != self.count:
            return
        lo_d, hi_d = self.dr_cfg.damping_scale_range
        d_scale = lo_d + (hi_d - lo_d) * torch.rand((n, 1), device=self.device, generator=self.sensor_dr.rng)
        self.env_damping_scale[idx] = d_scale[:, 0]
        dd = self.wp.to_torch(self.wmodel.dof_damping)
        dd[idx] = self.base_dof_damping[idx] * d_scale

        # Only randomize ground floor friction so beak grip pad physics stays calibrated
        lo_f, hi_f = self.dr_cfg.friction_range
        f_val = lo_f + (hi_f - lo_f) * torch.rand(n, device=self.device, generator=self.sensor_dr.rng)
        self.env_friction_scale[idx] = f_val / float(DEFAULT_FRICTION[0])
        gf = self.wp.to_torch(self.wmodel.geom_friction)
        gf[idx, self.ground_gid, 0] = f_val

    def reset(
        self,
        mask: Tensor,
        qpos: Tensor | None = None,
        qvel: Tensor | None = None,
        hot: Tensor | None = None,
    ) -> None:
        if not bool(mask.any()):
            return
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            if hot is not None:
                _masked_copy(self.default_hot, mask, hot)
            _masked_copy(self.qpos, mask, self.default_q if qpos is None else qpos)
            _masked_copy(self.qvel, mask, 0.0 if qvel is None else qvel)
            _masked_copy(self.integration["eq_active"], mask, self.eq_active0)
            for name in ("time", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied", "subtree_linvel"):
                _masked_copy(self.integration[name], mask, 0.0)
            self.overflow.masked_fill_(mask, 0)

            cold_m = mask & ~self.default_hot
            hot_m = mask & self.default_hot
            if bool(cold_m.any()):
                self.driver.reset(cold_m, hot=False)
            if bool(hot_m.any()):
                self.driver.reset(hot_m, hot=True)

            if self.dr_cfg.enabled and self.enable_physics_dr:
                self._apply_physics_dr(mask)
            else:
                self.env_kp_scale[mask] = 1.0
                self.env_friction_scale[mask] = 1.0
                self.env_damping_scale[mask] = 1.0

            for tensor in self._reading_tensors.values():
                _masked_copy(tensor, mask, 0.0)

            self.mjw.kinematics(self.wmodel, self.pose_data)
            self.mjw.com_pos(self.wmodel, self.pose_data)
            self.mjw.com_vel(self.wmodel, self.pose_data)
            for name in ("cvel", "cdof_dot"):
                _masked_copy(self.integration[name], mask, self.pose_rows[name])
            for name, val in self._pose_views():
                _masked_copy(self.boundary[name], mask, val)

            self.extero_valid.fill_(1.0)
            self.query_height_scan()
            self.sensor_dr.reset(mask, self.raw_height_scan)
        caller.wait_stream(self.compute_stream)

    def _substep_and_scan(self) -> None:
        c = self.wdata.contact
        for s in range(V3_SUBSTEPS):
            if s > 0:
                # Refresh cvel/cdof_dot before MJWarp equality_connect for 4-bar beak parity
                self.mjw.kinematics(self.wmodel, self.wdata)
                self.mjw.com_pos(self.wmodel, self.wdata)
                self.mjw.com_vel(self.wmodel, self.wdata)
            self.wp.launch(
                self._before_kernel,
                self.count,
                inputs=[self.geom_struct, self.readings, self.wdata.qpos, s, self.wdata.overflow],
                device=str(self.device),
                block_dim=64,
            )
            self.wp.launch(
                self._scale_kp_kernel,
                dim=(self.count, V3_N_JOINTS),
                inputs=[
                    self.wdata.qpos,
                    self.qadr_wp,
                    self.wtargets,
                    self.env_kp_scale_wp,
                    self.cmd_lo_wp,
                    self.cmd_hi_wp,
                ],
                outputs=[self.weffective_targets],
                device=str(self.device),
            )
            self.driver.apply(self.wdata.qpos, self.wdata.qvel, self.weffective_targets, self.wdata.ctrl)
            self.mjw.step(self.wmodel, self.wdata)
            self.driver.observe(self.wdata.actuator_force)
            self.wp.launch(
                self._collect_kernel,
                self.wdata.naconmax,
                inputs=[
                    self.geom_struct,
                    self.readings,
                    self.count,
                    s,
                    int(self.wmodel.opt.cone),
                    self.wdata.nacon,
                    self.wdata.nefc,
                    int(self.wdata.njmax),
                    c.worldid,
                    c.geom,
                    c.type,
                    c.dist,
                    c.pos,
                    c.frame,
                    c.friction,
                    c.dim,
                    c.efc_address,
                    c.adhesion,
                    self.wdata.efc.force,
                    self.wdata.geom_xpos,
                    self.wdata.geom_xmat,
                ],
                device=str(self.device),
                block_dim=128,
            )
            self.wp.launch(
                self._after_kernel,
                self.count,
                inputs=[
                    self.geom_struct,
                    self.readings,
                    self.wdata.qpos,
                    self.wdata.qvel,
                    self.wdata.actuator_force,
                    self.wdata.geom_xpos,
                    self.wdata.geom_xmat,
                    self.wdata.nacon,
                    self.wdata.ncollision,
                    self.wdata.nefc,
                    int(self.wdata.naconmax),
                    int(self.wdata.njmax),
                    s,
                    self.wdata.overflow,
                ],
                device=str(self.device),
                block_dim=64,
            )

        self.mjw.kinematics(self.wmodel, self.pose_data)
        self.mjw.com_pos(self.wmodel, self.pose_data)
        self.mjw.com_vel(self.wmodel, self.pose_data)
        self.integration["cvel"].copy_(self.pose_rows["cvel"])
        self.integration["cdof_dot"].copy_(self.pose_rows["cdof_dot"])
        self.query_height_scan()

    def query_height_scan(self, *, extero_valid: Tensor | None = None) -> Tensor:
        if extero_valid is not None:
            self.extero_valid.copy_(torch.as_tensor(extero_valid, device=self.device, dtype=torch.float32).view(-1))
        query_height_scan_gpu(
            self.wmodel,
            self.wdata,
            local_xy_wp=self.local_xy_wp,
            extero_valid_wp=self.extero_valid_wp,
            env_tile_id_wp=self.env_tile_id_wp,
            tile_floor_geoms_wp=self.tile_floor_geoms_wp,
            tile_floor_count_wp=self.tile_floor_count_wp,
            out_scan_wp=self.raw_height_scan_wp,
            device=str(self.device),
        )
        return self.raw_height_scan

    @torch.no_grad()
    def step(self, targets: Tensor, *, apply_sensor_dr: bool = False) -> tuple[Tensor, Tensor]:
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            self.targets.copy_(torch.as_tensor(targets, device=self.device, dtype=torch.float32))
            if not self._warmed:
                self._substep_and_scan()
                self._warmed = True
            elif not self.use_cuda_graph:
                self._substep_and_scan()
            else:
                if self._graph is None:
                    with self.wp.ScopedCapture(stream=self.warp_stream) as cap:
                        self._substep_and_scan()
                    self._graph = cap.graph
                self.wp.capture_launch(self._graph, stream=self.warp_stream)

            for name, val in self._pose_views():
                self.boundary[name].copy_(val)
            if apply_sensor_dr:
                valid, scan = self.sensor_dr.apply(self.raw_height_scan)
            else:
                valid = self.extero_valid.unsqueeze(-1)
                scan = self.raw_height_scan
        caller.wait_stream(self.compute_stream)
        return valid, scan

    def snapshot(self) -> dict[str, Any]:
        self.compute_stream.synchronize()
        drv_state = {k: t.detach().clone() for k, t in self.driver._tensors.items()}
        state: dict[str, Any] = {
            "integration": {k: v.detach().clone() for k, v in self.integration.items()},
            "qpos": self.qpos.detach().clone(),
            "qvel": self.qvel.detach().clone(),
            "overflow": self.overflow.detach().clone(),
            "default_hot": self.default_hot.detach().clone(),
            "env_kp_scale": self.env_kp_scale.detach().clone(),
            "env_friction_scale": self.env_friction_scale.detach().clone(),
            "env_damping_scale": self.env_damping_scale.detach().clone(),
            "boundary": {k: v.detach().clone() for k, v in self.boundary.items()},
            "readings": {k: v.detach().clone() for k, v in self._reading_tensors.items()},
            "driver": drv_state,
            "sensor_dr": {
                "lag_buffer": self.sensor_dr.lag_buffer.detach().clone(),
                "env_lag": self.sensor_dr.env_lag.detach().clone(),
                "env_blind": self.sensor_dr.env_blind.detach().clone(),
                "rng": self.sensor_dr.rng.get_state(),
            },
        }
        if self.wmodel.dof_damping.shape[0] == self.count:
            state["dof_damping"] = self.wp.to_torch(self.wmodel.dof_damping).detach().clone()
            state["geom_friction"] = self.wp.to_torch(self.wmodel.geom_friction).detach().clone()
        return state

    def restore(self, state: dict[str, Any]) -> None:
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            for k, val in state["integration"].items():
                self.integration[k].copy_(val.to(self.device))
            self.qpos.copy_(state["qpos"].to(self.device))
            self.qvel.copy_(state["qvel"].to(self.device))
            self.overflow.copy_(state["overflow"].to(self.device))
            self.default_hot.copy_(state["default_hot"].to(self.device))
            self.env_kp_scale.copy_(state["env_kp_scale"].to(self.device))
            self.env_friction_scale.copy_(state["env_friction_scale"].to(self.device))
            self.env_damping_scale.copy_(state["env_damping_scale"].to(self.device))
            for k, val in state["boundary"].items():
                self.boundary[k].copy_(val.to(self.device))
            for k, val in state["readings"].items():
                self._reading_tensors[k].copy_(val.to(self.device))
            for k, val in state["driver"].items():
                self.driver._tensors[k].copy_(val.to(self.driver._tensors[k].device))
            sd = state["sensor_dr"]
            self.sensor_dr.lag_buffer.copy_(sd["lag_buffer"].to(self.device))
            self.sensor_dr.env_lag.copy_(sd["env_lag"].to(self.device))
            self.sensor_dr.env_blind.copy_(sd["env_blind"].to(self.device))
            self.sensor_dr.rng.set_state(sd["rng"].cpu())
            if "dof_damping" in state and self.wmodel.dof_damping.shape[0] == self.count:
                self.wp.to_torch(self.wmodel.dof_damping).copy_(state["dof_damping"].to(self.device))
                self.wp.to_torch(self.wmodel.geom_friction).copy_(state["geom_friction"].to(self.device))
            self.mjw.kinematics(self.wmodel, self.pose_data)
            self.mjw.com_pos(self.wmodel, self.pose_data)
            self.extero_valid.fill_(1.0)
            self.query_height_scan()
        caller.wait_stream(self.compute_stream)

    def close(self) -> None:
        self.compute_stream.synchronize()


class V3DualMassCargoWorld:
    """Balanced 12-cell (3 cargo kinds x 2 masses x cold/hot) 100 Hz implicit-PD GPU cargo world."""

    def __init__(
        self,
        num_envs: int = 3072,
        *,
        kinds: Sequence[str] = CARGO_KINDS,
        device: str = "cuda:0",
        nconmax: int = 80,
        njmax: int = 384,
        seed: int = 17,
        implicit_kd: bool = V3_IMPLICIT_KD,
        dr: V3SensorActuatorDRConfig | None = None,
        enable_physics_dr: bool = True,
        use_cuda_graph: bool = True,
    ) -> None:
        self.kinds = tuple(kinds)
        if not self.kinds or any(k not in CARGO_KINDS for k in self.kinds):
            raise ValueError(f"Unknown cargo kinds {self.kinds!r}")
        cells = 4 * len(self.kinds)
        if int(num_envs) < cells or int(num_envs) % cells != 0:
            raise ValueError(f"V3DualMassCargoWorld requires num_envs divisible by {cells}, got {num_envs}")
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("V3DualMassCargoWorld requires CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())

        self.dr_cfg = dr or V3SensorActuatorDRConfig(
            enabled=enable_physics_dr,
            height_noise_std_m=0.015,
            patch_mask_prob=0.30,
            obs_lag_frames_range=(1, 2),
            blind_dropout_prob=0.35,
            damping_scale_range=(0.85, 1.18),
            kp_scale_range=(0.90, 1.10),
            friction_range=(0.45, 1.35),
            seed=int(seed),
        )
        per_group = self.num_envs // (2 * len(self.kinds))
        self.per_group = per_group
        groups: list[_V3CargoGroup] = []
        for gi, (kind, mass) in enumerate((k, m) for k in self.kinds for m in ("light", "heavy")):
            g_dr = V3SensorActuatorDRConfig(
                enabled=self.dr_cfg.enabled,
                height_noise_std_m=self.dr_cfg.height_noise_std_m,
                patch_mask_prob=self.dr_cfg.patch_mask_prob,
                patch_mask_size_xy=self.dr_cfg.patch_mask_size_xy,
                obs_lag_frames_range=self.dr_cfg.obs_lag_frames_range,
                blind_dropout_prob=self.dr_cfg.blind_dropout_prob,
                physics_dt_range_s=self.dr_cfg.physics_dt_range_s,
                damping_scale_range=self.dr_cfg.damping_scale_range,
                kp_scale_range=self.dr_cfg.kp_scale_range,
                friction_range=self.dr_cfg.friction_range,
                payload_mass_kg_range=self.dr_cfg.payload_mass_kg_range,
                push_prob_per_tick=0.0,
                tilt_max_deg=0.0,
                seed=int(self.dr_cfg.seed) + 1009 * gi,
            )
            groups.append(
                _V3CargoGroup(
                    kind,
                    mass,
                    per_group,
                    self.device,
                    nconmax=nconmax,
                    njmax=njmax,
                    dr_cfg=g_dr,
                    enable_physics_dr=enable_physics_dr,
                    use_cuda_graph=use_cuda_graph,
                    implicit_kd=implicit_kd,
                )
            )
        self.groups: tuple[_V3CargoGroup, ...] = tuple(groups)
        self.spec = self.groups[0].spec
        self.nq = int(self.groups[0].model.nq)
        self.nv = int(self.groups[0].model.nv)
        self.cargo_qadr = int(self.groups[0].cargo.qadr)
        self.cargo_dadr = int(self.groups[0].cargo.dadr)

        self.kind_ids = torch.cat(
            [torch.full((per_group,), CARGO_KINDS.index(g.kind), device=self.device, dtype=torch.long) for g in self.groups]
        )
        self.env_mass_id = torch.cat(
            [torch.full((per_group,), 1 if g.mass == "heavy" else 0, device=self.device, dtype=torch.long) for g in self.groups]
        )
        self.env_hot_mask = torch.cat([g.default_hot for g in self.groups])
        self.env_corner_id = self.env_mass_id * 2 + self.env_hot_mask.long()
        self.cargo_weights = torch.cat(
            [torch.full((per_group,), float(g.cargo.weight), device=self.device, dtype=torch.float32) for g in self.groups]
        )
        self.cases = tuple(
            (g.kind, g.mass, bool(h))
            for g in self.groups
            for h in g.default_hot.tolist()
        )
        self.reset(torch.ones(self.num_envs, device=self.device, dtype=torch.bool))

    def _sync_views(self) -> None:
        gs = self.groups
        self.qpos = torch.cat([g.qpos for g in gs], dim=0)
        self.qvel = torch.cat([g.qvel for g in gs], dim=0)
        self.torso_com = torch.cat([g.boundary["torso_com"] for g in gs], dim=0)
        self.torso_pos = torch.cat([g.boundary["torso_pos"] for g in gs], dim=0)
        self.torso_rot = torch.cat([g.boundary["torso_rot"] for g in gs], dim=0)
        self.foot_pos = torch.cat([g.boundary["foot_pos"] for g in gs], dim=0)
        self.foot_up = torch.cat([g.boundary["foot_up"] for g in gs], dim=0)
        self.cargo_pos = torch.cat([g.boundary["cargo_pos"] for g in gs], dim=0)
        self.cargo_com = torch.cat([g.boundary["cargo_com"] for g in gs], dim=0)
        self.cargo_rot = torch.cat([g.boundary["cargo_rot"] for g in gs], dim=0)
        self.pad_pos = torch.cat([g.boundary["pad_pos"] for g in gs], dim=0)
        self.pad_tip_pos = torch.cat([g.boundary["pad_tip_pos"] for g in gs], dim=0)

        self.foot_load_sub = torch.cat([g._reading_tensors["foot_load_sub"] for g in gs], dim=0)
        self.foot_normal_sub = torch.cat([g._reading_tensors["foot_normal_sub"] for g in gs], dim=0)
        self.head_bill_force_sub = torch.cat([g._reading_tensors["head_bill_force_sub"] for g in gs], dim=0)
        self.other_force_sub = torch.cat([g._reading_tensors["other_force_sub"] for g in gs], dim=0)
        self.forbidden_sub = torch.cat([g._reading_tensors["forbidden_sub"] for g in gs], dim=0)
        self.self_pen_sub = torch.cat([g._reading_tensors["self_pen_sub"] for g in gs], dim=0)
        self.rom_excess_sub = torch.cat([g._reading_tensors["rom_excess_sub"] for g in gs], dim=0)
        self.pos_power_sub = torch.cat([g._reading_tensors["pos_power_sub"] for g in gs], dim=0)
        self.pad_force_sub = torch.cat([g._reading_tensors["pad_force_sub"] for g in gs], dim=0)
        self.pad_normal_sub = torch.cat([g._reading_tensors["pad_normal_sub"] for g in gs], dim=0)
        self.cargo_ground_force_sub = torch.cat([g._reading_tensors["cargo_ground_force_sub"] for g in gs], dim=0)
        self.robot_cargo_force_sub = torch.cat([g._reading_tensors["robot_cargo_force_sub"] for g in gs], dim=0)
        self.non_bill_cargo_force_sub = torch.cat([g._reading_tensors["non_bill_cargo_force_sub"] for g in gs], dim=0)
        self.cargo_clearance_sub = torch.cat([g._reading_tensors["cargo_clearance_sub"] for g in gs], dim=0)

        self.raw_height_scan = torch.cat([g.raw_height_scan for g in gs], dim=0)
        self.thermal = torch.cat([g.thermal for g in gs], dim=0)
        self.invalid = torch.cat([g.invalid for g in gs], dim=0)
        self.overflow = torch.cat([g.overflow for g in gs], dim=0)
        self.leg_guard_gain = torch.cat([g.leg_guard_gain for g in gs], dim=0)
        self.env_kp_scale = torch.cat([g.env_kp_scale for g in gs], dim=0)
        self.env_friction_scale = torch.cat([g.env_friction_scale for g in gs], dim=0)
        self.env_damping_scale = torch.cat([g.env_damping_scale for g in gs], dim=0)
        self.env_blind = torch.cat([g.sensor_dr.env_blind for g in gs], dim=0)

    @torch.no_grad()
    def reset(
        self,
        mask: Tensor | None = None,
        qpos: Tensor | None = None,
        qvel: Tensor | None = None,
        hot: Tensor | None = None,
    ) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if not bool(mask.any()):
            return
        n_g = len(self.groups)
        masks = mask.chunk(n_g, dim=0)
        qpos_c = qpos.chunk(n_g, dim=0) if qpos is not None else (None,) * n_g
        qvel_c = qvel.chunk(n_g, dim=0) if qvel is not None else (None,) * n_g
        hot_c = hot.chunk(n_g, dim=0) if hot is not None else (None,) * n_g
        for g, m, q, v, h in zip(self.groups, masks, qpos_c, qvel_c, hot_c, strict=True):
            g.reset(m, q, v, h)
        self._sync_views()

    @torch.no_grad()
    def step(self, targets: Tensor, *, apply_sensor_dr: bool = False) -> tuple[Tensor, Tensor]:
        t = torch.as_tensor(targets, device=self.device, dtype=torch.float32)
        chunks = t.chunk(len(self.groups), dim=0)
        valids, scans = [], []
        for g, tc in zip(self.groups, chunks, strict=True):
            v, s = g.step(tc, apply_sensor_dr=apply_sensor_dr)
            valids.append(v)
            scans.append(s)
        self._sync_views()
        return torch.cat(valids, dim=0), torch.cat(scans, dim=0)

    def snapshot(self) -> dict[str, Any]:
        return {"groups": [g.snapshot() for g in self.groups]}

    def restore(self, state: dict[str, Any]) -> None:
        for g, st in zip(self.groups, state["groups"], strict=True):
            g.restore(st)
        self._sync_views()

    def close(self) -> None:
        for g in self.groups:
            g.close()
