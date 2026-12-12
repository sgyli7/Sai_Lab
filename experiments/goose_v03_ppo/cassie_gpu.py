"""Cassie training telemetry and native-boundary reset on the frozen R3 CUDA plant."""

from functools import cache

import torch

from .fast_world import FastWorld, _FastGroup, _masked_copy
from .plant import SUBSTEPS


@cache
def _sensor_type():
    # FastGroup configures Warp's atomics before importing MJWarp.
    import warp as wp

    from .fast_sensors import FastSensors, _clearance

    @wp.kernel(enable_backward=False)
    def capture(
        torso: int,
        sites: wp.array(dtype=int),
        site_body: wp.array(dtype=int),
        body_root: wp.array(dtype=int),
        subtree_com: wp.array2d(dtype=wp.vec3),
        xquat: wp.array2d(dtype=wp.quat),
        cvel: wp.array2d(dtype=wp.spatial_vector),
        site_xpos: wp.array2d(dtype=wp.vec3),
        pack_gain: wp.array(dtype=wp.float64),
        substep: int,
        out_com: wp.array2d(dtype=wp.vec3),
        out_quat: wp.array2d(dtype=wp.vec4),
        out_site_speed: wp.array3d(dtype=float),
        out_pack_gain: wp.array2d(dtype=float),
    ):
        world = wp.tid()
        out_com[world, substep] = subtree_com[world, torso]
        orientation = xquat[world, torso]
        # MJWarp stores MuJoCo quaternions in their original WXYZ order.
        out_quat[world, substep] = wp.vec4(orientation[0], orientation[1], orientation[2], orientation[3])
        out_pack_gain[world, substep] = float(pack_gain[world])
        for side in range(2):
            site = sites[side]
            body = site_body[site]
            velocity = cvel[world, body]
            offset = site_xpos[world, site] - subtree_com[world, body_root[body]]
            point_velocity = wp.spatial_bottom(velocity) + wp.cross(wp.spatial_top(velocity), offset)
            out_site_speed[world, substep, side] = wp.length(point_velocity)

    class CassieSensors(FastSensors):
        def __init__(self, model, spec, wmodel, data, driver, device):
            super().__init__(model, spec, wmodel, data, driver, device, positive_fz_slip=True)
            self.torso = model.body("torso").id
            self.sites = wp.array([model.site(f"{side}_foot_center").id for side in ("left", "right")],
                                  dtype=int, device=self.device)
            self.cassie_readings = {}
            for name, dims, dtype in (
                ("substep_com", (), wp.vec3),
                ("substep_quat", (), wp.vec4),
                ("foot_site_speed", (2,), float),
                ("pack_gain", (), float),
            ):
                array = wp.zeros((data.nworld, SUBSTEPS, *dims), dtype=dtype, device=self.device)
                self.cassie_readings[name] = array
                setattr(self, name, wp.to_torch(array))
            self.channels = (*self.channels, *self.cassie_readings)
            self.boundary_sole = wp.zeros((data.nworld, 1, 2), dtype=float, device=self.device)
            self.sole_height = wp.to_torch(self.boundary_sole)[:, 0]

        def after_step(self, substep):
            super().after_step(substep)
            d, m = self.data, self.wmodel
            wp.launch(capture, d.nworld, [
                self.torso, self.sites, m.site_bodyid, m.body_rootid, d.subtree_com, d.xquat, d.cvel,
                d.site_xpos, self.driver.pack_guard_gain_wp, substep, *self.cassie_readings.values(),
            ], device=self.device, block_dim=64)

        def project_sole(self, pose_data):
            wp.launch(_clearance, (self.data.nworld, 2),
                      [self.geometry, pose_data.xpos, pose_data.xmat, 0, self.boundary_sole],
                      device=self.device, block_dim=32)

    return CassieSensors


class _CassieGroup(_FastGroup):
    sensor_type = staticmethod(_sensor_type)

    def _project_pose(self):
        super()._project_pose()
        self.sensors.project_sole(self.pose_data)

    def _pose(self):
        # _clearance returns z relative to the floor. Recover absolute world z.
        return (*super()._pose(), ("sole_height", self.sensors.sole_height + self.sensors.geometry.floor_z))


class CassieGPUWorld(FastWorld):
    """R3 GPU world with WXYZ substep pose, site speeds and positive-Fz slip.

    All substep readings are staged at the solve input, including applied drive
    guard gain and the contact solution at that pose. Sole heights are absolute
    world z at the final policy boundary, left then right.
    """

    group_type = _CassieGroup

    def feet_at_boundary(self):
        return self.sole_height

    @torch.no_grad()
    def reset_from_bank(self, mask, qpos, qvel, drive_state, integration=None):
        """Restore selected rows from full public-order banks.

        Drive state uses BatchDrive tensor keys. Omitted states use the standard
        hot or cold reset defaults. Accept optional native time, warmstart and
        previous ctrl without transferring solver-specific caches.
        """
        if mask is None or qpos is None or qvel is None:
            raise ValueError("Bank reset requires mask, qpos and qvel")
        integration = {} if integration is None else integration
        first_group = self.groups[0]
        if set(drive_state) - first_group.driver._tensors.keys():
            raise ValueError("Unknown BatchDrive state fields")
        if set(integration) - {"time", "qacc_warmstart", "ctrl"}:
            raise ValueError("Unknown integration state fields")
        selections = self._partition(mask, (), torch.bool, "bank reset mask")
        positions = self._partition(qpos, (self.qpos.shape[1],), torch.float32, "bank qpos")
        velocities = self._partition(qvel, (self.qvel.shape[1],), torch.float32, "bank qvel")

        drives = {name: self._partition(values, target.shape[1:], target.dtype, name)
                  for name, values in drive_state.items()
                  for target in (first_group.driver._tensors[name],)}
        physics = {name: self._partition(values, target.shape[1:], target.dtype, name)
                   for name, values in integration.items()
                   for target in (first_group.integration[name],)}
        for index, (group, selected, pos, vel) in enumerate(zip(self.groups, selections, positions, velocities,
                                                               strict=True)):
            group.reset(selected, pos, vel, None)
            with group.stream():
                for name, values in drives.items():
                    _masked_copy(group.driver._tensors[name], selected, values[index])
                for name, values in physics.items():
                    _masked_copy(group.integration[name], selected, values[index])
        self._read()
