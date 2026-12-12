"""Two unchanged mass variants batched on the DGX Spark."""

from contextlib import contextmanager
import sys

import numpy as np
import torch

from .cpu import CPUVectorWorld
from .plant import SUBSTEPS, load_model, spec_for, source_identity

# Velocity terms are carried into the next MJWarp 3.15 connect-equality solve.
INTEGRATION_FIELDS = (
    "time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
    "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat", "cvel", "cdof_dot", "subtree_linvel",
)


class CudaGroup:
    def __init__(self, mass, count, device, nconmax, njmax, *, deterministic=None):
        import warp as wp

        mode = wp.DeterministicMode.RUN_TO_RUN if deterministic is None else deterministic
        if "mujoco_warp" in sys.modules and (wp.config.deterministic != mode
                                            or wp.config.deterministic_max_records != 32):
            raise RuntimeError("Deterministic atomics must be set before importing MJWarp")
        wp.config.deterministic = mode
        wp.config.deterministic_max_records = 32
        wp.init()
        import mujoco_warp as mjw

        from .batchdrive import BatchDrive

        if (mjw.__version__, wp.__version__) != ("3.15.0", "1.15.0"):
            raise RuntimeError("Pinned MJWarp 3.15.0 and Warp 1.15.0 required")
        self.wp, self.mjw = wp, mjw
        self.mass = mass
        self.device = device
        self.compute_stream = torch.cuda.Stream(device=device)
        self.warp_stream = wp.stream_from_torch(self.compute_stream)
        self.count = count
        self.model = load_model(mass)
        self.spec = spec_for(mass, self.model)
        self.torso = self.model.body("torso").id
        self.feet = [self.model.site(f"{side}_foot_center").id for side in ("left", "right")]
        self.identity = (source_identity(mass)["robot.xml"], source_identity(mass)["drive.py"],
                         nconmax, njmax, mjw.__version__, wp.__version__)
        self.default_hot = torch.arange(count, device=device) >= count // 2
        self.targets = torch.zeros((count, 18), dtype=torch.float32, device=device)
        self.qadr = torch.as_tensor(self.spec.qpos_adr, device=device, dtype=torch.long)
        self.rom = torch.as_tensor(self.spec.hard_ranges, device=device, dtype=torch.float32)
        self.graph = None
        self._warmed = False
        self.uses_graph = True
        with self.stream():
            self.wmodel = mjw.put_model(self.model)
            self.data = mjw.make_data(self.model, nworld=count, nconmax=nconmax, njmax=njmax)
            self.driver = BatchDrive(self.model, mass, count, str(device))
            self.wtargets = wp.from_torch(self.targets)
            self.rows = {name: wp.to_torch(getattr(self.data, name))
                         for name in ("qpos", "qvel", "subtree_com", "site_xpos", "xmat", "time", "overflow")}
            self.counters = torch.zeros((count,), dtype=torch.int32, device=device)
            self.wcounters = wp.from_torch(self.counters)
            self._fault_kernel = _overflow_kernel(wp)

    @contextmanager
    def stream(self):
        caller = torch.cuda.current_stream(self.device)
        self.compute_stream.wait_stream(caller)
        with torch.cuda.stream(self.compute_stream), self.wp.ScopedStream(self.warp_stream):
            yield
        caller.wait_stream(self.compute_stream)

    def initialize(self):
        valid = torch.ones(self.count, device=self.device, dtype=torch.bool)
        self.reset(valid, None, None, None)
        with self.stream():
            self.mjw.forward(self.wmodel, self.data)

    def reset(self, selected, qpos, qvel, hot):
        wp, mjw = self.wp, self.mjw
        with self.stream():
            mjw.reset_data(self.wmodel, self.data, wp.from_torch(selected))
            if qpos is not None:
                torch.where(selected[:, None], qpos, self.rows["qpos"], out=self.rows["qpos"])
            if qvel is not None:
                torch.where(selected[:, None], qvel, self.rows["qvel"], out=self.rows["qvel"])
            hot = self.default_hot if hot is None else hot
            self.driver.reset(selected & ~hot, hot=False)
            self.driver.reset(selected & hot, hot=True)
            self.counters.masked_fill_(selected, 0)
            mjw.kinematics(self.wmodel, self.data)
            mjw.com_pos(self.wmodel, self.data)

    def _step(self):
        self.driver.apply(self.data.qpos, self.data.qvel, self.wtargets, self.data.ctrl)
        self.mjw.step(self.wmodel, self.data)
        self.driver.observe(self.data.actuator_force)
        self.wp.launch(self._fault_kernel, self.count,
                       [self.data.overflow, self.wcounters], device=str(self.device))

    def advance(self, targets):
        self.targets.copy_(targets)
        self.counters.zero_()
        with self.stream():
            if not self._warmed:
                self._warmed = True
                for _ in range(SUBSTEPS):
                    self._step()
                return
            if not self.uses_graph:
                for _ in range(SUBSTEPS):
                    self._step()
                return
            if self.graph is None:
                with self.wp.ScopedCapture(stream=self.warp_stream) as capture:
                    for _ in range(SUBSTEPS):
                        self._step()
                self.graph = capture.graph
            self.wp.capture_launch(self.graph, stream=self.warp_stream)

    def state(self):
        rows = self.rows
        j = rows["qpos"].index_select(1, self.qadr)
        runaway = ((j < self.rom[:, 0] - .035) | (j > self.rom[:, 1] + .035)).any(dim=1)
        failed = self.driver.invalid | (self.counters != 0) | runaway | ~rows["qvel"].isfinite().all(dim=1)
        return (rows["qpos"], rows["qvel"], rows["subtree_com"][:, self.torso],
                rows["site_xpos"][:, self.feet], self.driver.thermal.float(),
                rows["xmat"][:, self.torso], failed)

    def snapshot(self):
        fields = {name: self.wp.to_torch(getattr(self.data, name)).clone()
                  for name in INTEGRATION_FIELDS if getattr(self.data, name).size}
        return {"identity": self.identity, "integration": fields, "driver": self.driver.snapshot(),
                "default_hot": self.default_hot.clone(), "overflow": self.counters.clone()}

    def restore(self, state):
        if state["identity"] != self.identity:
            raise ValueError("Different MJWarp, solver capacities or frozen model")
        fields = {name for name in INTEGRATION_FIELDS if getattr(self.data, name).size}
        if fields != state["integration"].keys():
            raise ValueError("Incomplete GPU integration state")
        with self.stream():
            for name, value in state["integration"].items():
                self.wp.to_torch(getattr(self.data, name)).copy_(value)
            self.driver.restore(state["driver"])
            self.default_hot.copy_(state["default_hot"])
            self.counters.copy_(state["overflow"])
            self.mjw.kinematics(self.wmodel, self.data)
            self.mjw.com_pos(self.wmodel, self.data)


def _overflow_kernel(wp):
    @wp.kernel(enable_backward=False)
    def accumulate(overflow: wp.array(dtype=wp.int32), pending: wp.array(dtype=wp.int32)):
        i = wp.tid()
        pending[i] = pending[i] | overflow[i]

    return accumulate


class CudaVectorWorld:
    def __init__(self, num_envs, device, nconmax, njmax):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("MJWarp batch training requires CUDA")
        self.num_envs = num_envs
        self.backend = "gpu"
        self.beginning_state = None
        self.groups = [CudaGroup(mass, num_envs // 2, self.device, nconmax, njmax)
                       for mass in ("light", "heavy")]
        self.spec = self.groups[0].spec
        for group in self.groups:
            group.initialize()
        self._read()

    def _read(self):
        keys = ("qpos", "qvel", "torso_com", "foot_pos", "thermal", "torso_rot", "invalid")
        for key, parts in zip(keys, zip(*(group.state() for group in self.groups), strict=True), strict=True):
            setattr(self, key, torch.cat(parts, dim=0))
        self.overflow = torch.cat([group.counters for group in self.groups])

    def advance(self, targets):
        for group, action in zip(self.groups, targets.chunk(2), strict=True):
            group.advance(action)
        self._read()

    def reset(self, mask, qpos=None, qvel=None, hot=None):
        if not bool(mask.any()):
            return
        arguments = [(None, None) if value is None else value.chunk(2) for value in (qpos, qvel, hot)]
        for group, selected, pos, vel, heat in zip(self.groups, mask.chunk(2), *arguments, strict=True):
            group.reset(selected, pos, vel, heat)
        # Preserve the latest solve-time state for worlds that were not reset.
        self._read()

    def snapshot(self):
        return {"backend": self.backend, "groups": [group.snapshot() for group in self.groups]}

    def restore(self, snapshot):
        if snapshot["backend"] != self.backend:
            raise ValueError("Training checkpoint belongs to another engine")
        for group, state in zip(self.groups, snapshot["groups"], strict=True):
            group.restore(state)
        self._read()


def VectorWorld(num_envs, device="cuda:0", backend="gpu", seed=17, scene=None,
                nconmax=160, njmax=640, workers=8):
    """Select the admitted sampler; actuator meaning is identical on both samplers."""
    if num_envs < 4 or num_envs % 4:
        raise ValueError("World count must be divisible by four for the mass and thermal matrix")
    _ = seed  # Episode randomization is owned by the learning task and checkpointed there.
    if backend == "cpu":
        corners = [(mass, hot) for mass in ("light", "heavy") for hot in (False, True)]
        if scene is None:
            cases = [corner for corner in corners for _ in range(num_envs // 4)]
        elif scene == "terrain":
            from .terrain import terrain_ids
            tiles = terrain_ids("train")
            cases = [(*corner, tiles[(local // 2 + 3 * index) % len(tiles)] if local % 2 else "flat")
                     for index, corner in enumerate(corners) for local in range(num_envs // 4)]
        else:
            raise ValueError(f"Unknown R3 sampler scene {scene!r}")
        world = CPUVectorWorld(num_envs, device, cases, workers)
        world.backend = "cpu"
        return world
    if backend != "gpu":
        raise ValueError(f"Unknown R3 sampling engine {backend!r}")
    if scene is not None:
        raise ValueError("Mixed terrain training uses the original CPU solver")
    return CudaVectorWorld(num_envs, device, nconmax, njmax)
