"""Multiprocess CPU MuJoCo 3.15.0 vector world matching DRFastWorld's sensor ABI for terrain fine-tuning."""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Sequence

import mujoco
import numpy as np
import torch

from ...fast_world import PLANE315_SHA
from ...gait_rhythm import terrain_starts
from ...plant import NativeWorld, PHYSICS_DT, SUBSTEPS, load_model
from ...terrain import ground_heights, load_terrain_model
from ..common.terrain_gpu import cpu_terrain_cases
from ..eval.gait_checks import FastRawTrace


def _read_state(world: NativeWorld, torso_id: int, foot_site_ids: list[int]) -> tuple[np.ndarray, ...]:
    d = world.data
    return (
        d.qpos.copy(),
        d.qvel.copy(),
        d.subtree_com[torso_id].copy(),
        d.xmat[torso_id].reshape(3, 3).copy(),
        d.site_xpos[foot_site_ids].copy(),
        world.drive.thermal.copy(),
    )


def _worker(channel, cases: list[tuple[str, bool, str]]) -> None:
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

    models: dict[tuple[str, str], mujoco.MjModel] = {}
    worlds: list[NativeWorld] = []
    traces: list[FastRawTrace] = []
    foot_site_ids_list: list[list[int]] = []
    ankles_dadr: list[np.ndarray] = []

    for mass, hot, scene in cases:
        key = (mass, scene)
        if key not in models:
            models[key] = load_model(mass) if scene == "flat" else load_terrain_model(mass, scene)
        w = NativeWorld(mass, hot, model=models[key])
        cf_mode = os.environ.get("GOOSE_CF48V", "").strip().lower()
        if cf_mode in ("1", "full", "bus", "ankle"):
            from .diagnostics import Clean48VDrive

            boost_ankle = cf_mode in ("1", "full", "ankle")
            boost_bus = cf_mode in ("1", "full", "bus")
            _orig_reset = w.reset

            def _cf48_reset(*args, _w=w, _fn=_orig_reset, _ba=boost_ankle, _bb=boost_bus, **kwargs):
                out = _fn(*args, **kwargs)
                _w.drive = Clean48VDrive(_w.drive, boost_ankle=_ba, boost_bus=_bb)
                return out

            w.reset = _cf48_reset
            w.drive = Clean48VDrive(w.drive, boost_ankle=boost_ankle, boost_bus=boost_bus)
        worlds.append(w)
        tr = FastRawTrace(w)
        traces.append(tr)
        foot_site_ids_list.append(tr.sites)
        # [left_pitch, left_roll, right_pitch, right_roll] matching FastSensors.ankle_speed
        ankles_dadr.append(np.asarray(w.spec.qvel_adr[[16, 17, 10, 11]], dtype=np.int64))

    torso_id = worlds[0].model.body("torso").id
    n_local = len(worlds)
    invalid = np.zeros(n_local, dtype=bool)
    overflow = np.zeros(n_local, dtype=np.int32)
    jac = np.zeros((3, worlds[0].model.nv), dtype=np.float64)
    force6 = np.zeros(6, dtype=np.float64)

    while True:
        try:
            op, payload = channel.recv()
        except EOFError:
            return
        if op == "close":
            return
        try:
            if op == "snapshot":
                channel.send(("ok", [w.snapshot() for w in worlds]))
                continue

            if op == "restore":
                for i, (w, st) in enumerate(zip(worlds, payload, strict=True)):
                    w.restore(st)
                    invalid[i] = False
            elif op == "reset":
                sel, qp, qv, hot_arr = payload
                for i in np.flatnonzero(sel):
                    worlds[i].reset(
                        None if qp is None else qp[i],
                        None if qv is None else qv[i],
                        None if hot_arr is None else bool(hot_arr[i]),
                    )
                    invalid[i] = False

            foot_load = np.zeros((n_local, SUBSTEPS, 2), dtype=np.float32)
            clearance = np.zeros((n_local, SUBSTEPS, 2), dtype=np.float32)
            leg_gain = np.ones((n_local, SUBSTEPS, 2), dtype=np.float32)
            ankle_speed = np.zeros((n_local, SUBSTEPS, 4), dtype=np.float32)
            rom_excess = np.zeros((n_local, SUBSTEPS), dtype=np.float32)
            forbidden = np.zeros((n_local, SUBSTEPS), dtype=np.float32)
            self_pen = np.zeros((n_local, SUBSTEPS), dtype=np.float32)
            slip_speed = np.zeros((n_local, SUBSTEPS, 2), dtype=np.float32)

            if op == "advance":
                targets, push_world = payload
                for i, w in enumerate(worlds):
                    if invalid[i]:
                        continue
                    m = w.model
                    lo, hi = w.spec.hard_ranges.T
                    tr = traces[i]
                    foot_side = {b: s for s, b in enumerate(tr.feet)}
                    pre_vel = w.data.qvel.copy()
                    sub_idx = 0

                    def observe(plant: NativeWorld, pre_qpos: np.ndarray, rec: dict) -> None:
                        nonlocal sub_idx, pre_vel
                        d = plant.data
                        tr.scratch.qpos[:] = pre_qpos
                        mujoco.mj_kinematics(m, tr.scratch)
                        mujoco.mj_comPos(m, tr.scratch)

                        fz_lr = np.zeros(2, dtype=np.float64)
                        normal_lr = np.zeros(2, dtype=np.float64)
                        slip_num_lr = np.zeros(2, dtype=np.float64)
                        forb = 0.0
                        spen = 0.0
                        for c_idx in range(d.ncon):
                            c = d.contact[c_idx]
                            g1, g2 = int(c.geom1), int(c.geom2)
                            if g1 not in tr.surfaces and g2 not in tr.surfaces:
                                if m.geom_bodyid[g1] == 0 or m.geom_bodyid[g2] == 0:
                                    mujoco.mj_contactForce(m, d, c_idx, force6)
                                    fz_u = (1.0 if m.geom_bodyid[g1] == 0 else -1.0) * (force6[:3] @ c.frame.reshape(3, 3))[2]
                                    forb += max(0.0, fz_u)
                                else:
                                    spen = min(spen, float(c.dist))
                                continue
                            g_first = g1 in tr.surfaces
                            other = g2 if g_first else g1
                            mujoco.mj_contactForce(m, d, c_idx, force6)
                            frame = c.frame.reshape(3, 3)
                            fz = (1.0 if g_first else -1.0) * (force6[:3] @ frame)[2]
                            body = int(m.geom_bodyid[other])
                            side = foot_side.get(body)
                            if side is None:
                                forb += max(0.0, fz)
                                continue
                            fz_lr[side] += fz
                            rn = max(0.0, float(force6[0]))
                            if rn > 0.0:
                                mujoco.mj_jac(m, d, jac, None, c.pos, body)
                                pvel = jac @ pre_vel
                                nrm = frame[0]
                                tang = pvel - nrm * float(nrm @ pvel)
                                normal_lr[side] += rn
                                slip_num_lr[side] += rn * float(np.linalg.norm(tang))

                        if tr.rough:
                            clr_lr = []
                            for gs in tr.foot_geoms:
                                pts = np.concatenate(
                                    [
                                        tr.foot_mesh[g] @ tr.scratch.geom_xmat[g].reshape(3, 3).T
                                        + tr.scratch.geom_xpos[g]
                                        for g in gs
                                    ],
                                    axis=0,
                                )
                                k0 = int(np.argmin(pts[:, 2]))
                                upper = float(pts[k0, 2] - tr._fast_ground_heights(pts[k0 : k0 + 1, :2])[0])
                                cand = pts[pts[:, 2] <= tr._hfield_max_z + upper + 1e-12]
                                heights = tr._fast_ground_heights(cand[:, :2])
                                clr_lr.append(float(np.min(cand[:, 2] - heights)))
                        else:
                            ground_z = tr.scratch.geom_xpos[tr.floor, 2]
                            clr_lr = [
                                min(
                                    float(
                                        (tr.foot_mesh[g] @ tr.scratch.geom_xmat[g, 6:9]).min()
                                        + tr.scratch.geom_xpos[g, 2]
                                        - ground_z
                                    )
                                    for g in gs
                                )
                                for gs in tr.foot_geoms
                            ]

                        q_pre = pre_qpos[w.spec.qpos_adr]
                        q_post = d.qpos[w.spec.qpos_adr]
                        rom_ex = float(
                            max(
                                np.maximum(lo - q_pre, q_pre - hi).max(),
                                np.maximum(lo - q_post, q_post - hi).max(),
                            )
                        )
                        foot_load[i, sub_idx] = fz_lr
                        clearance[i, sub_idx] = clr_lr
                        leg_gain[i, sub_idx] = rec["power"]["leg_guard_gain"]
                        ankle_speed[i, sub_idx] = pre_vel[ankles_dadr[i]]
                        rom_excess[i, sub_idx] = rom_ex
                        forbidden[i, sub_idx] = forb
                        self_pen[i, sub_idx] = spen
                        slip_speed[i, sub_idx] = np.divide(
                            slip_num_lr, normal_lr, out=np.zeros_like(slip_num_lr), where=normal_lr > 0.0
                        )
                        pre_vel = d.qvel.copy()
                        sub_idx += 1

                    wrench = None
                    if push_world is not None and np.any(push_world[i]):
                        wrench = np.zeros_like(w.data.xfrc_applied)
                        wrench[torso_id, :3] = push_world[i]
                    try:
                        w.step(targets[i], observer=observe, wrench=wrench)
                        invalid[i] = (
                            not np.isfinite(w.data.qpos).all()
                            or not np.isfinite(w.data.qvel).all()
                            or rom_excess[i].max() > 0.035
                        )
                    except (ValueError, RuntimeError, AssertionError, FloatingPointError):
                        invalid[i] = True

            states = [_read_state(w, torso_id, foot_side) for w, foot_side in zip(worlds, foot_site_ids_list, strict=True)]
            cols = [np.stack(col) for col in zip(*states, strict=True)]
            channel.send(
                (
                    "ok",
                    (
                        cols,
                        invalid.copy(),
                        overflow.copy(),
                        foot_load,
                        clearance,
                        leg_gain,
                        ankle_speed,
                        rom_excess,
                        forbidden,
                        self_pen,
                        slip_speed,
                    ),
                )
            )
        except Exception as exc:
            channel.send(("error", f"{type(exc).__name__}: {exc}"))


class CPUTerrainWorld:
    """Official CPU 200 Hz MuJoCo 3.15.0 mixed-terrain batched world matching DRFastWorld ABI."""

    backend = "cpu"
    scene_sha = PLANE315_SHA

    def __init__(
        self,
        num_envs: int,
        device: str = "cpu",
        *,
        cases: Sequence[tuple[str, bool, str]] | None = None,
        workers: int = 8,
    ) -> None:
        if num_envs < 4 or num_envs % 4:
            raise ValueError("num_envs must be a positive multiple of 4")
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        self.cases = tuple(cases) if cases is not None else tuple(cpu_terrain_cases(num_envs))
        if len(self.cases) != self.num_envs:
            raise ValueError("len(cases) must equal num_envs")

        ref = NativeWorld("light", False)
        self.spec = ref.spec
        masses_map = {"light": float(ref.spec.mass), "heavy": float(NativeWorld("heavy", False).spec.mass)}
        self.masses = torch.tensor([masses_map[m] for m, _, _ in self.cases], device=self.device, dtype=torch.float32)
        self.terrain_offsets_np = terrain_starts(self.cases)
        self.terrain_offsets = torch.as_tensor(self.terrain_offsets_np, device=self.device, dtype=torch.float32)

        self.groups = np.array_split(np.arange(num_envs), min(int(workers), num_envs))
        self.channels = []
        self.processes = []
        ctx = mp.get_context("spawn")
        try:
            for ids in self.groups:
                parent, child = ctx.Pipe()
                proc = ctx.Process(
                    target=_worker,
                    args=(child, [self.cases[int(i)] for i in ids]),
                    daemon=True,
                )
                proc.start()
                child.close()
                self.channels.append(parent)
                self.processes.append(proc)
            self._receive("read", [None] * len(self.groups))
        except BaseException:
            self.close()
            raise

    def _call(self, op: str, payloads: list) -> list:
        for ch, pl in zip(self.channels, payloads, strict=True):
            ch.send((op, pl))
        results = [ch.recv() for ch in self.channels]
        for status, msg in results:
            if status != "ok":
                raise RuntimeError(f"CPUTerrainWorld worker error: {msg}")
        return [res for _, res in results]

    def _receive(self, op: str, payloads: list) -> None:
        res = self._call(op, payloads)
        pose_names = ("qpos", "qvel", "torso_com", "torso_rot", "foot_pos", "thermal")
        for idx, name in enumerate(pose_names):
            arr = np.concatenate([r[0][idx] for r in res], axis=0)
            setattr(self, name, torch.as_tensor(arr, dtype=torch.float32, device=self.device))
        self.invalid = torch.as_tensor(np.concatenate([r[1] for r in res]), dtype=torch.bool, device=self.device)
        self.overflow = torch.as_tensor(np.concatenate([r[2] for r in res]), dtype=torch.int32, device=self.device)
        sensor_names = (
            "foot_load",
            "clearance",
            "leg_gain",
            "ankle_speed",
            "rom_excess",
            "forbidden",
            "self_pen",
            "slip_speed",
        )
        for s_idx, name in enumerate(sensor_names, start=3):
            arr = np.concatenate([r[s_idx] for r in res], axis=0)
            setattr(self, name, torch.as_tensor(arr, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def reset(self, mask, qpos=None, qvel=None, hot=None) -> None:
        mask_np = torch.as_tensor(mask, dtype=torch.bool).detach().cpu().numpy()
        if not mask_np.any():
            return
        qp_np = qpos.detach().cpu().numpy() if qpos is not None else None
        qv_np = qvel.detach().cpu().numpy() if qvel is not None else None
        ht_np = hot.detach().cpu().numpy() if hot is not None else None
        payloads = [
            (
                mask_np[ids],
                None if qp_np is None else qp_np[ids],
                None if qv_np is None else qv_np[ids],
                None if ht_np is None else ht_np[ids],
            )
            for ids in self.groups
        ]
        self._receive("reset", payloads)

    @torch.no_grad()
    def advance(self, targets, push_world=None) -> None:
        t_np = torch.as_tensor(targets, dtype=torch.float32).detach().cpu().numpy()
        p_np = None if push_world is None else torch.as_tensor(push_world, dtype=torch.float32).detach().cpu().numpy()
        payloads = [(t_np[ids], None if p_np is None else p_np[ids]) for ids in self.groups]
        self._receive("advance", payloads)

    def snapshot(self) -> dict:
        worlds = self._call("snapshot", [None] * len(self.groups))
        return {"backend": "cpu", "cases": self.cases, "worlds": sum(worlds, [])}

    @torch.no_grad()
    def restore(self, state: dict) -> None:
        if state.get("backend") != "cpu" or tuple(state.get("cases", ())) != self.cases:
            raise ValueError("CPU terrain world layout mismatch")
        self._receive("restore", [[state["worlds"][int(i)] for i in ids] for ids in self.groups])

    def close(self) -> None:
        for ch in self.channels:
            try:
                ch.send(("close", None))
                ch.close()
            except (OSError, EOFError):
                pass
        for proc in self.processes:
            proc.join(timeout=0.5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
