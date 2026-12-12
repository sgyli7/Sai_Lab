"""Batched MJWarp GPU world for free cargo pickup across all 3 cargo kinds and 4 corners."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from ...batchdrive import BatchDrive
from ...cargo import CargoBinding, CargoPose, KINDS, cargo_model
from ...fast_world import PLANE315_SHA, POSE_OUTPUTS, _masked_copy, _overflow_summary_kernel
from ...gpu import INTEGRATION_FIELDS
from ...mixed_model import install_mixed_model
from ...plant import SUBSTEPS, digest, source_identity, spec_for


class _CargoGroup:
    """One cargo kind (standard/blue/red) batched with mixed light<->heavy + cold<->hot."""

    def __init__(
        self,
        kind: str,
        count: int,
        device: torch.device,
        nconmax: int,
        njmax: int,
        *,
        mixed: bool = True,
        cf_implicit_beak_kd: bool = False,
    ):
        import warp as wp

        mode = wp.DeterministicMode.NOT_GUARANTEED
        if "mujoco_warp" in sys.modules and (
            wp.config.deterministic != mode or wp.config.deterministic_max_records != 32
        ):
            raise RuntimeError("Deterministic atomics must be set before importing MJWarp")
        wp.config.deterministic = mode
        wp.config.deterministic_max_records = 32
        wp.init()
        import mujoco_warp as mjw
        from .sensors import CargoSensors

        if (mjw.__version__, wp.__version__) != ("3.15.0", "1.15.0"):
            raise RuntimeError("Pinned MJWarp 3.15.0 and Warp 1.15.0 required")
        collision_module = Path(mjw.__file__).parent / "_src" / "collision_primitive.py"
        if digest(collision_module) != PLANE315_SHA:
            raise RuntimeError("CargoFastWorld requires the benchmarked MJWarp plane315 overlay")
        if count < 4 or count % 4:
            raise ValueError("CargoGroup requires count divisible by 4 (light/heavy x cold/hot)")

        self.wp, self.mjw = wp, mjw
        self.kind = kind
        self.mass = "light"
        self.device = device
        self.count = count
        self.cf_implicit_beak_kd = bool(cf_implicit_beak_kd)
        self.compute_stream = torch.cuda.Stream(device=device)
        self.warp_stream = wp.stream_from_torch(self.compute_stream)

        self.model = copy.copy(cargo_model(kind, "light", CargoPose()))
        self.spec = spec_for("light", self.model)
        b_dof = int(self.spec.qvel_adr[5])
        beak_kd = float(self.spec.kd[5])
        orig_damp = float(self.model.dof_damping[b_dof])
        if self.cf_implicit_beak_kd:
            self.model.dof_damping[b_dof] = orig_damp + beak_kd
        self.cargo = CargoBinding(self.model, kind)
        self.torso = self.model.body("torso").id
        self.feet = [self.model.site(f"{side}_foot_center").id for side in ("left", "right")]
        self.pad_gids = [
            self.model.geom(name).id
            for name in ("upper_grip_cassette_pad__grip_plane", "lower_grip_cassette_pad__grip_plane")
        ]
        pad_local = []
        pad_tip_local = []
        for gid in self.pad_gids:
            wf = self.cargo.pads[gid]
            verts = wf.vertices[np.any(
                np.abs(wf.vertices @ wf.planes[wf.inner, :3].T + wf.planes[wf.inner, 3]) < 3e-8, axis=1
            )]
            pad_local.append(verts.mean(axis=0).astype(np.float32))
            z_cut = float(np.quantile(verts[:, 2], 0.65))
            tip_verts = verts[verts[:, 2] >= z_cut]
            pad_tip_local.append(tip_verts.mean(axis=0).astype(np.float32))
        self.pad_local_centers = torch.tensor(np.stack(pad_local), device=device, dtype=torch.float32)
        self.pad_tip_local = torch.tensor(np.stack(pad_tip_local), device=device, dtype=torch.float32)

        self.default_hot = torch.arange(count, device=device) >= count // 2
        self.targets = torch.zeros((count, 18), dtype=torch.float32, device=device)
        self.qadr = torch.as_tensor(self.spec.qpos_adr, device=device, dtype=torch.long)
        self.rom = torch.as_tensor(self.spec.hard_ranges, device=device, dtype=torch.float32)
        self.graph = None
        self._warmed = False

        self.identity = (
            kind,
            source_identity("light")["robot.xml"],
            source_identity("light")["drive.py"],
            nconmax,
            njmax,
            count,
            "not_guaranteed",
            PLANE315_SHA,
            "cf_implicit_beak_kd" if self.cf_implicit_beak_kd else "exact_200hz",
        )

        with self.stream():
            self.wmodel = mjw.put_model(self.model)
            self.data = mjw.make_data(self.model, nworld=count, nconmax=nconmax, njmax=njmax)
            self.driver = BatchDrive(self.model, "light", count, str(device))
            if mixed:
                heavy = copy.copy(cargo_model(kind, "heavy", CargoPose()))
                if self.cf_implicit_beak_kd:
                    heavy.dof_damping[b_dof] += beak_kd
                install_mixed_model(self, heavy)
                self.identity += (source_identity("heavy")["robot.xml"],)
                self.heavy_robot_mass = float(heavy.body_subtreemass[heavy.body("torso").id])
            else:
                self.heavy_robot_mass = self.spec.mass
            if self.cf_implicit_beak_kd:
                joint_np = self.driver.parameters.joint.numpy().copy()
                joint_np[5, 3] = 0.0
                wp.copy(
                    self.driver.parameters.joint,
                    wp.array(joint_np, dtype=wp.float64, device=self.driver.device),
                )
                d_gpu = float(self.wmodel.dof_damping.numpy().reshape(-1)[b_dof])
                if abs(d_gpu - (orig_damp + beak_kd)) > 1e-5 or float(self.driver.parameters.joint.numpy()[5, 3]) != 0.0:
                    raise RuntimeError("Failed to apply CF_IMPLICIT_KD to CargoGroup MJWarp model/driver")

            if any(getattr(self.model, key) for key in ("na", "nmocap", "nuserdata", "nhistory", "nflex")):
                raise ValueError("CargoFastWorld requires the delivered stateless-actuator R3 topology")
            if self.wmodel.opt.enableflags & self.mjw.EnableBit.SLEEP:
                raise ValueError("CargoFastWorld requires the delivered sleep-off option")

            self.sensors = CargoSensors(
                self.model, self.spec, self.cargo, self.wmodel, self.data, self.driver, str(device)
            )
            self.wtargets = wp.from_torch(self.targets)
            self.rows = {
                name: wp.to_torch(getattr(self.data, name))
                for name in ("qpos", "qvel", "subtree_com", "site_xpos", "xmat", "time", "overflow")
            }
            self.counters = torch.zeros((count,), dtype=torch.int32, device=device)
            self.wcounters = wp.from_torch(self.counters)
            self._overflow_summary = _overflow_summary_kernel(wp)

            self.integration = {
                name: wp.to_torch(getattr(self.data, name))
                for name in INTEGRATION_FIELDS
                if getattr(self.data, name).size
            }
            self.pose_data = replace(self.data, **{
                name: wp.clone(getattr(self.data, name)) for name in POSE_OUTPUTS
            })
            self.pose_rows = {
                name: wp.to_torch(getattr(self.pose_data, name))
                for name in ("subtree_com", "xpos", "xmat", "xipos", "site_xpos", "geom_xpos", "geom_xmat", "cvel", "cdof_dot")
            }
            self.foot_ids = torch.tensor(self.feet, device=device, dtype=torch.long)
            self.pad_gid_tensor = torch.tensor(self.pad_gids, device=device, dtype=torch.long)
            self.pad_pos_buf = torch.zeros((count, 2, 3), device=device, dtype=torch.float32)
            self.pad_tip_buf = torch.zeros((count, 2, 3), device=device, dtype=torch.float32)
            self.boundary = {name: value.clone() for name, value in self._pose()}
            default_q = self.model.qpos0.copy()
            default_q[:27] = self.spec.stand
            self.stand = torch.as_tensor(default_q, device=device, dtype=torch.float32)
            self.zero = self.stand.new_zeros(())
            self.eq_active0 = wp.to_torch(self.wmodel.eq_active0)
            self.push_invalid = torch.zeros(count, device=device, dtype=torch.bool)
            self.torso_force = self.integration["xfrc_applied"][:, self.torso, :3]

    @contextmanager
    def stream(self):
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            yield
        caller.wait_stream(self.compute_stream)

    def _compute_pad_pos(self) -> torch.Tensor:
        gpos = self.pose_rows["geom_xpos"].index_select(1, self.pad_gid_tensor)
        gmat = self.pose_rows["geom_xmat"].index_select(1, self.pad_gid_tensor)
        self.pad_pos_buf.copy_(gpos + torch.einsum("npij,pj->npi", gmat, self.pad_local_centers))
        return self.pad_pos_buf

    def _compute_pad_tip_pos(self) -> torch.Tensor:
        gpos = self.pose_rows["geom_xpos"].index_select(1, self.pad_gid_tensor)
        gmat = self.pose_rows["geom_xmat"].index_select(1, self.pad_gid_tensor)
        self.pad_tip_buf.copy_(gpos + torch.einsum("npij,pj->npi", gmat, self.pad_tip_local))
        return self.pad_tip_buf

    def _pose(self):
        return (
            ("torso_com", self.pose_rows["subtree_com"][:, self.torso]),
            ("torso_pos", self.pose_rows["xpos"][:, self.torso]),
            ("torso_rot", self.pose_rows["xmat"][:, self.torso]),
            ("foot_pos", self.pose_rows["site_xpos"].index_select(1, self.foot_ids)),
            ("cargo_pos", self.pose_rows["xpos"][:, self.cargo.body]),
            ("cargo_com", self.pose_rows["xipos"][:, self.cargo.body]),
            ("cargo_rot", self.pose_rows["xmat"][:, self.cargo.body]),
            ("pad_pos", self._compute_pad_pos()),
            ("pad_tip_pos", self._compute_pad_tip_pos()),
        )

    def _project_pose(self) -> None:
        self.mjw.kinematics(self.wmodel, self.pose_data)
        self.mjw.com_pos(self.wmodel, self.pose_data)

    def initialize(self) -> None:
        self.reset(torch.ones_like(self.default_hot), None, None, None)

    def reset(self, selected, qpos, qvel, hot) -> None:
        with self.stream():
            if hot is not None:
                _masked_copy(self.default_hot, selected, hot)
            _masked_copy(self.rows["qpos"], selected, self.stand if qpos is None else qpos)
            _masked_copy(self.rows["qvel"], selected, self.zero if qvel is None else qvel)
            _masked_copy(self.integration["eq_active"], selected, self.eq_active0)
            for name in ("time", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied", "subtree_linvel"):
                _masked_copy(self.integration[name], selected, self.zero)

            self.driver.reset(selected & ~self.default_hot, hot=False)
            self.driver.reset(selected & self.default_hot, hot=True)
            self.push_invalid.masked_fill_(selected, False)
            self.counters.masked_fill_(selected, 0)
            for field in self.sensors.channels:
                value = getattr(self.sensors, field)
                _masked_copy(value, selected, value.new_zeros(()))

            self._project_pose()
            self.mjw.com_vel(self.wmodel, self.pose_data)
            for name in ("cvel", "cdof_dot"):
                _masked_copy(self.integration[name], selected, self.pose_rows[name])
            for name, value in self._pose():
                _masked_copy(self.boundary[name], selected, value)

    def _advance_substeps(self) -> None:
        for substep in range(SUBSTEPS):
            if substep > 0:
                # MJWarp 3.15 step() runs equality_connect before fwd_velocity; refresh cvel/cdof_dot so
                # active 4-bar beak motion matches CPU MuJoCo 3.15.0 connect-equality dynamics.
                self.mjw.kinematics(self.wmodel, self.data)
                self.mjw.com_pos(self.wmodel, self.data)
                self.mjw.com_vel(self.wmodel, self.data)
            self.sensors.before_step(substep)
            self.driver.apply(self.data.qpos, self.data.qvel, self.wtargets, self.data.ctrl)
            self.mjw.step(self.wmodel, self.data)
            self.sensors.after_step(substep)
            self.driver.observe(self.data.actuator_force)
        self.wp.launch(
            self._overflow_summary,
            self.count,
            [self.sensors.readings.overflow, self.wcounters],
            device=str(self.device),
        )
        self._project_pose()
        self.mjw.com_vel(self.wmodel, self.pose_data)
        self.integration["cvel"].copy_(self.pose_rows["cvel"])
        self.integration["cdof_dot"].copy_(self.pose_rows["cdof_dot"])

    def advance(self, targets, push_world) -> None:
        with self.stream():
            self.targets.copy_(targets)
            if push_world is None:
                self.push_invalid.zero_()
            else:
                self.push_invalid.copy_(~push_world.isfinite().all(1))
                torch.where(self.push_invalid[:, None], self.zero, push_world, out=self.torso_force)
            if not self._warmed:
                self._advance_substeps()
                self._warmed = True
            else:
                if self.graph is None:
                    with self.wp.ScopedCapture(stream=self.warp_stream) as capture:
                        self._advance_substeps()
                    self.graph = capture.graph
                self.wp.capture_launch(self.graph, stream=self.warp_stream)
            if push_world is not None:
                self.torso_force.zero_()
            for name, value in self._pose():
                self.boundary[name].copy_(value)

    def readback(self) -> dict[str, torch.Tensor]:
        invalid = (
            self.driver.invalid
            | self.push_invalid
            | (self.counters != 0)
            | ~self.rows["qpos"].isfinite().all(1)
            | ~self.rows["qvel"].isfinite().all(1)
        )
        return {
            "qpos": self.rows["qpos"],
            "qvel": self.rows["qvel"],
            **self.boundary,
            "thermal": self.driver.thermal.float(),
            "motor_bus_voltage": self.driver._tensors["motor_v"].float(),
            "invalid": invalid,
            "overflow": self.counters,
            "hot": self.default_hot,
            **{
                ("substep_overflow" if name == "overflow" else name): getattr(self.sensors, name)
                for name in self.sensors.channels
            },
        }

    def snapshot(self) -> dict:
        return {
            "identity": self.identity,
            "integration": {name: value.clone() for name, value in self.integration.items()},
            "driver": self.driver.snapshot(),
            "hot": self.default_hot.clone(),
            "overflow": self.counters.clone(),
            "push_invalid": self.push_invalid.clone(),
            "boundary": {name: value.clone() for name, value in self.boundary.items()},
            "sensors": {name: getattr(self.sensors, name).clone() for name in self.sensors.channels},
        }

    def restore(self, snapshot: dict) -> None:
        if (
            snapshot["identity"] != self.identity
            or snapshot["integration"].keys() != self.integration.keys()
            or snapshot["boundary"].keys() != self.boundary.keys()
            or snapshot["sensors"].keys() != set(self.sensors.channels)
        ):
            raise ValueError("Different CargoFastWorld group layout, pinned model or solver capacities")
        with self.stream():
            for name, value in snapshot["integration"].items():
                self.integration[name].copy_(value)
            self.driver.restore(snapshot["driver"])
            self.default_hot.copy_(snapshot["hot"])
            self.counters.copy_(snapshot["overflow"])
            self.push_invalid.copy_(snapshot["push_invalid"])
            for name, value in snapshot["boundary"].items():
                self.boundary[name].copy_(value)
            for name, value in snapshot["sensors"].items():
                getattr(self.sensors, name).copy_(value)


class CargoFastWorld:
    """Batched GPU MJWarp world over free cargo kinds x (light/heavy) x (cold/hot)."""

    backend = "gpu"
    scene_sha = PLANE315_SHA

    def __init__(
        self,
        num_envs: int = 3072,
        device: str = "cuda:0",
        *,
        kinds: tuple[str, ...] = KINDS,
        nconmax: int = 96,
        njmax: int = 512,
        cf_implicit_beak_kd: bool = False,
    ) -> None:
        if not kinds or any(k not in KINDS for k in kinds):
            raise ValueError(f"Unknown cargo kinds {kinds!r}")
        if num_envs < 4 * len(kinds) or num_envs % (4 * len(kinds)):
            raise ValueError(
                f"CargoFastWorld requires num_envs divisible by 4 * {len(kinds)} = {4 * len(kinds)}, got {num_envs}"
            )
        if nconmax < 1 or njmax < 1:
            raise ValueError("CargoFastWorld requires positive solver capacities")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CargoFastWorld requires CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())

        self.num_envs = int(num_envs)
        self.kinds = tuple(kinds)
        self.n_kinds = len(self.kinds)
        self.per_kind = self.num_envs // self.n_kinds
        self.cf_implicit_beak_kd = bool(cf_implicit_beak_kd)
        half = self.per_kind // 2

        self.groups = tuple(
            _CargoGroup(
                kind,
                self.per_kind,
                self.device,
                nconmax,
                njmax,
                mixed=True,
                cf_implicit_beak_kd=self.cf_implicit_beak_kd,
            )
            for kind in self.kinds
        )
        self.spec = self.groups[0].spec

        ids = torch.arange(self.per_kind, device=self.device)
        self._to_public = 2 * (ids % half) + ids // half
        self._to_group = (ids % 2) * half + ids // 2

        self.cases = tuple(
            (kind, mass, hot)
            for kind in self.kinds
            for mass in ("light", "heavy")
            for hot in (False, True)
            for _ in range(self.per_kind // 4)
        )
        self.kind_ids = torch.tensor(
            [KINDS.index(kind) for kind in self.kinds for _ in range(self.per_kind)],
            device=self.device,
            dtype=torch.long,
        )
        self.cargo_weights = torch.tensor(
            [group.cargo.weight for group in self.groups for _ in range(self.per_kind)],
            device=self.device,
            dtype=torch.float32,
        )
        self.masses = torch.cat(
            [
                torch.tensor(
                    [group.spec.mass, group.heavy_robot_mass],
                    device=self.device,
                    dtype=torch.float32,
                ).repeat_interleave(half)
                for group in self.groups
            ]
        )
        self.cargo_qadr = self.groups[0].cargo.qadr
        self.cargo_dadr = self.groups[0].cargo.dadr
        self.nq = self.groups[0].model.nq
        self.nv = self.groups[0].model.nv

        self._fields: tuple[str, ...] = ()
        for group in self.groups:
            group.initialize()
        self._read()

    def _read(self) -> None:
        outputs = [group.readback() for group in self.groups]
        self._fields = tuple(outputs[0])
        for name in self._fields:
            value = torch.cat([output[name].index_select(0, self._to_public) for output in outputs], dim=0)
            setattr(self, name, value)

    def _partition(self, value, shape: tuple[int, ...], dtype: torch.dtype, label: str):
        if value is None:
            return (None,) * self.n_kinds
        tensor = torch.as_tensor(value, device=self.device, dtype=dtype)
        if tensor.shape != (self.num_envs, *shape):
            raise ValueError(f"Invalid {label} shape {tuple(tensor.shape)}, expected {(self.num_envs, *shape)}")
        chunks = tensor.chunk(self.n_kinds, dim=0)
        return tuple(chunk.index_select(0, self._to_group) for chunk in chunks)

    @torch.no_grad()
    def advance(self, targets, push_world=None) -> None:
        if targets is None:
            raise ValueError("CargoFastWorld requires one position target per actuator and world")
        actions = self._partition(targets, (len(self.spec.names),), torch.float32, "position target")
        pushes = self._partition(push_world, (3,), torch.float32, "torso force")
        for group, action, push in zip(self.groups, actions, pushes, strict=True):
            group.advance(action, push)
        self._read()

    @torch.no_grad()
    def reset(self, mask, qpos=None, qvel=None, hot=None) -> None:
        if mask is None:
            raise ValueError("CargoFastWorld requires a world reset mask")
        selections = self._partition(mask, (), torch.bool, "reset mask")
        positions = self._partition(qpos, (self.nq,), torch.float32, "reset qpos")
        velocities = self._partition(qvel, (self.nv,), torch.float32, "reset qvel")
        heat = self._partition(hot, (), torch.bool, "reset heat")
        for group, selected, pos, vel, therm in zip(
            self.groups, selections, positions, velocities, heat, strict=True
        ):
            group.reset(selected, pos, vel, therm)
        self._read()

    def snapshot(self) -> dict:
        return {
            "backend": self.backend,
            "kinds": self.kinds,
            "cf_implicit_beak_kd": self.cf_implicit_beak_kd,
            "groups": tuple(group.snapshot() for group in self.groups),
        }

    @torch.no_grad()
    def restore(self, snapshot: dict) -> None:
        if (
            snapshot["backend"] != self.backend
            or tuple(snapshot["kinds"]) != self.kinds
            or bool(snapshot.get("cf_implicit_beak_kd", False)) != self.cf_implicit_beak_kd
            or len(snapshot["groups"]) != len(self.groups)
        ):
            raise ValueError("Snapshot belongs to another CargoFastWorld layout")
        for group, state in zip(self.groups, snapshot["groups"], strict=True):
            group.restore(state)
        self._read()

    def close(self) -> None:
        for group in self.groups:
            group.compute_stream.synchronize()
        self.groups = ()
        for name in self._fields:
            setattr(self, name, None)
