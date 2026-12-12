"""R3 flat-ground CUDA plant with one coherent state at each 50 Hz boundary."""

from dataclasses import replace
from pathlib import Path

import torch

from .gpu import CudaGroup, INTEGRATION_FIELDS
from .mixed_model import install_mixed_model
from .plant import SUBSTEPS, digest, load_model, source_identity


PLANE315_SHA = "539cd69baaf104e604e6e0c06de5cebbc0a4a7b798fc3bf4c800ee94b151b534"
POSE_OUTPUTS = (
    "xpos", "xquat", "xanchor", "xaxis", "xmat", "xipos", "ximat", "geom_xpos", "geom_xmat",
    "site_xpos", "site_xmat", "subtree_com", "cinert", "cdof", "cvel", "cdof_dot",
)


def _masked_copy(destination, selected, source):
    mask = selected.reshape((len(selected),) + (1,) * (destination.ndim - 1))
    torch.where(mask, source, destination, out=destination)


def _overflow_summary_kernel(wp):
    @wp.kernel(enable_backward=False)
    def summarize(steps: wp.array2d(dtype=wp.int32), overflow: wp.array(dtype=wp.int32)):
        world = wp.tid()
        bits = wp.int32(0)
        for substep in range(steps.shape[1]):
            bits = bits | steps[world, substep]
        overflow[world] = bits

    return summarize


class _FastGroup(CudaGroup):
    @staticmethod
    def sensor_type():
        from .fast_sensors import FastSensors

        return FastSensors

    def __init__(self, mass, count, device, nconmax, njmax, *, heavy_model=None):
        import warp as wp

        super().__init__(mass, count, device, nconmax, njmax,
                         deterministic=wp.DeterministicMode.NOT_GUARANTEED)
        collision_module = Path(self.mjw.__file__).parent / "_src" / "collision_primitive.py"
        if digest(collision_module) != PLANE315_SHA:
            raise RuntimeError("FastWorld requires the benchmarked MJWarp plane315 overlay")
        self.identity += (count, "not_guaranteed", PLANE315_SHA)
        if heavy_model is not None:
            install_mixed_model(self, heavy_model)
            self.identity += (source_identity("heavy")["robot.xml"],)
        # This reset works on the pinned flat topology. The solver resets its
        # contact arena on the next collision pass; reset_data would clear the
        # shared nacon whenever world zero resets.
        if any(getattr(self.model, key) for key in ("na", "nmocap", "nuserdata", "nhistory", "nflex")):
            raise ValueError("FastWorld requires the delivered stateless-actuator R3 topology")
        if self.wmodel.opt.enableflags & self.mjw.EnableBit.SLEEP:
            raise ValueError("FastWorld requires the delivered sleep-off option")

        with self.stream():
            self.sensors = self.sensor_type()(self.model, self.spec, self.wmodel, self.data,
                                              self.driver, str(device))
            self.integration = {
                name: wp.to_torch(getattr(self.data, name))
                for name in INTEGRATION_FIELDS if getattr(self.data, name).size
            }
            # The boundary pose lives separately from the solve-time fields.
            # In particular, the next solve consumes cvel/cdof_dot from the
            # previous solve. A selected reset replaces just those worlds.
            self.pose_data = replace(self.data, **{
                name: wp.clone(getattr(self.data, name)) for name in POSE_OUTPUTS
            })
            self.pose_rows = {
                name: wp.to_torch(getattr(self.pose_data, name))
                for name in ("subtree_com", "xmat", "site_xpos", "cvel", "cdof_dot")
            }
            self.foot_ids = torch.tensor(self.feet, device=device, dtype=torch.long)
            self.boundary = {name: value.clone() for name, value in self._pose()}
            self.stand = torch.as_tensor(self.spec.stand, device=device, dtype=torch.float32)
            self.zero = self.stand.new_zeros(())
            self.eq_active0 = wp.to_torch(self.wmodel.eq_active0)
            self.push_invalid = torch.zeros(count, device=device, dtype=torch.bool)
            self.torso_force = self.integration["xfrc_applied"][:, self.torso, :3]
            self._overflow_summary = _overflow_summary_kernel(wp)

    def _pose(self):
        return (
            ("torso_com", self.pose_rows["subtree_com"][:, self.torso]),
            ("torso_rot", self.pose_rows["xmat"][:, self.torso]),
            ("foot_pos", self.pose_rows["site_xpos"].index_select(1, self.foot_ids)),
        )

    def _project_pose(self):
        self.mjw.kinematics(self.wmodel, self.pose_data)
        self.mjw.com_pos(self.wmodel, self.pose_data)

    def initialize(self):
        self.reset(torch.ones_like(self.default_hot), None, None, None)

    def reset(self, selected, qpos, qvel, hot):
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

    def _advance_substeps(self):
        for substep in range(SUBSTEPS):
            self.sensors.before_step(substep)
            self.driver.apply(self.data.qpos, self.data.qvel, self.wtargets, self.data.ctrl)
            self.mjw.step(self.wmodel, self.data)
            self.sensors.after_step(substep)
            self.driver.observe(self.data.actuator_force)
        self.wp.launch(self._overflow_summary, self.count,
                       [self.sensors.readings.overflow, self.wcounters], device=str(self.device))
        self._project_pose()

    def advance(self, targets, push_world):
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

    def readback(self):
        invalid = (self.driver.invalid | self.push_invalid | (self.counters != 0)
                   | ~self.rows["qpos"].isfinite().all(1) | ~self.rows["qvel"].isfinite().all(1))
        return {
            "qpos": self.rows["qpos"],
            "qvel": self.rows["qvel"],
            **self.boundary,
            "thermal": self.driver.thermal.float(),
            "motor_bus_voltage": self.driver._tensors["motor_v"].float(),
            "invalid": invalid,
            "overflow": self.counters,
            "hot": self.default_hot,
            **{("substep_overflow" if name == "overflow" else name): getattr(self.sensors, name)
               for name in self.sensors.channels},
        }

    def snapshot(self):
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

    def restore(self, snapshot):
        if (snapshot["identity"] != self.identity
                or snapshot["integration"].keys() != self.integration.keys()
                or snapshot["boundary"].keys() != self.boundary.keys()
                or snapshot["sensors"].keys() != set(self.sensors.channels)):
            raise ValueError("Different FastWorld group layout, pinned model or solver capacities")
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


class FastWorld:
    """Batched frozen R3 models with equal light/cold, light/hot, heavy/cold, heavy/hot blocks."""

    backend = "gpu"
    scene_sha = PLANE315_SHA
    group_type = _FastGroup

    def __init__(self, num_envs, device="cuda:0", grouped=False, nconmax=64, njmax=320):
        if num_envs < 4 or num_envs % 4:
            raise ValueError("FastWorld requires equal mass and thermal groups")
        if nconmax < 1 or njmax < 1:
            raise ValueError("FastWorld requires positive solver capacities")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("FastWorld requires CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_envs = num_envs
        self.grouped = grouped
        self.cases = tuple((mass, hot, "flat") for mass in ("light", "heavy")
                           for hot in (False, True) for _ in range(num_envs // 4))
        half = num_envs // 2
        if grouped:
            self.groups = tuple(self.group_type(mass, half, self.device, nconmax, njmax)
                                for mass in ("light", "heavy"))
            masses = tuple(group.spec.mass for group in self.groups)
        else:
            heavy = load_model("heavy")
            self.groups = (self.group_type("light", num_envs, self.device, nconmax, njmax, heavy_model=heavy),)
            masses = (self.groups[0].spec.mass, float(heavy.body_subtreemass[heavy.body("torso").id]))
            ids = torch.arange(num_envs, device=self.device)
            self._to_public = 2 * (ids % half) + ids // half
            self._to_group = (ids % 2) * half + ids // 2
        self.spec = self.groups[0].spec
        self.masses = torch.tensor(masses, device=self.device, dtype=torch.float32).repeat_interleave(half)
        self._fields = ()
        for group in self.groups:
            group.initialize()
        self._read()

    def _read(self):
        outputs = [group.readback() for group in self.groups]
        self._fields = tuple(outputs[0])
        for name in self._fields:
            if self.grouped:
                value = torch.cat([output[name] for output in outputs])
            else:
                value = outputs[0][name].index_select(0, self._to_public)
            setattr(self, name, value)

    def _partition(self, value, shape, dtype, label):
        if value is None:
            return (None,) * len(self.groups)
        value = torch.as_tensor(value, device=self.device, dtype=dtype)
        if value.shape != (self.num_envs, *shape):
            raise ValueError(f"Invalid {label} shape {tuple(value.shape)}")
        if self.grouped:
            return value.chunk(2)
        return (value.index_select(0, self._to_group),)

    @torch.no_grad()
    def advance(self, targets, push_world=None):
        if targets is None:
            raise ValueError("FastWorld requires one position target per actuator and world")
        actions = self._partition(targets, (len(self.spec.names),), torch.float32, "position target")
        pushes = self._partition(push_world, (3,), torch.float32, "torso force")
        for group, action, push in zip(self.groups, actions, pushes, strict=True):
            group.advance(action, push)
        self._read()

    @torch.no_grad()
    def reset(self, mask, qpos=None, qvel=None, hot=None):
        if mask is None:
            raise ValueError("FastWorld requires a world reset mask")
        selections = self._partition(mask, (), torch.bool, "reset mask")
        positions = self._partition(qpos, (self.qpos.shape[1],), torch.float32, "reset qpos")
        velocities = self._partition(qvel, (self.qvel.shape[1],), torch.float32, "reset qvel")
        heat = self._partition(hot, (), torch.bool, "reset heat")
        for group, selected, pos, vel, therm in zip(self.groups, selections, positions, velocities, heat,
                                                   strict=True):
            group.reset(selected, pos, vel, therm)
        self._read()

    def snapshot(self):
        return {"backend": self.backend, "grouped": self.grouped,
                "groups": tuple(group.snapshot() for group in self.groups)}

    @torch.no_grad()
    def restore(self, snapshot):
        if (snapshot["backend"] != self.backend or snapshot["grouped"] != self.grouped
                or len(snapshot["groups"]) != len(self.groups)):
            raise ValueError("Checkpoint belongs to another FastWorld layout")
        for group, state in zip(self.groups, snapshot["groups"], strict=True):
            group.restore(state)
        self._read()

    def close(self):
        for group in self.groups:
            group.compute_stream.synchronize()
        self.groups = ()
        for name in self._fields:
            setattr(self, name, None)
