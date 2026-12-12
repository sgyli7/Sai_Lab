"""Standup-specific FastWorld adding exact head/bill floor force, torso xipos_z, and friction DR."""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from ...fast_world import FastWorld, _FastGroup


class _StandupFastGroup(_FastGroup):
    @staticmethod
    def sensor_type():
        from .sensors import StandupSensors

        return StandupSensors

    def __init__(self, mass, count, device, nconmax, njmax, *, heavy_model=None):
        super().__init__(mass, count, device, nconmax, njmax, heavy_model=heavy_model)
        with self.stream():
            self.pose_rows["xipos"] = wp.to_torch(self.pose_data.xipos)
            self.foot_body_ids = torch.tensor(
                [self.model.body(f"{s}_ankle_roll").id for s in ("left", "right")],
                device=device,
                dtype=torch.long,
            )
            self.boundary = {name: value.clone() for name, value in self._pose()}

    def _pose(self):
        base = super()._pose()
        if "xipos" not in getattr(self, "pose_rows", {}) or not hasattr(self, "foot_body_ids"):
            return base
        return base + (
            ("torso_xipos", self.pose_rows["xipos"][:, self.torso]),
            ("foot_up", self.pose_rows["xmat"].index_select(1, self.foot_body_ids)[:, :, 2, 2]),
        )


class StandupFastWorld(FastWorld):
    """FastWorld with StandupSensors, nconmax=128, njmax=512, and optional sliding friction DR."""

    group_type = _StandupFastGroup

    def __init__(
        self,
        num_envs: int,
        device: str = "cuda:0",
        *,
        grouped: bool = False,
        nconmax: int = 128,
        njmax: int = 512,
        friction_range: tuple[float, float] | None = (0.50, 0.90),
        seed: int = 17,
    ) -> None:
        super().__init__(num_envs, device=device, grouped=grouped, nconmax=nconmax, njmax=njmax)
        self.friction_range = tuple(float(v) for v in friction_range) if friction_range is not None else None
        self.dr_rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.friction_scale = torch.full((num_envs,), 0.65, device=self.device, dtype=torch.float32)

        self._group_friction: list[dict] = []
        if self.friction_range is not None:
            for group in self.groups:
                m = group.model
                collidable = [
                    g for g in range(m.ngeom) if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
                ]
                with group.stream():
                    gf_base = np.broadcast_to(group.wmodel.geom_friction.numpy(), (group.count, m.ngeom, 3)).copy()
                    group.wmodel.geom_friction = wp.array(gf_base, dtype=wp.vec3, device=str(self.device))
                    self._group_friction.append(
                        {"geom_ids": torch.tensor(collidable, device=self.device, dtype=torch.long)}
                    )
            self._randomize_friction(torch.ones(num_envs, device=self.device, dtype=torch.bool))

    def _randomize_friction(self, mask: torch.Tensor) -> None:
        if self.friction_range is None or not bool(mask.any()):
            return
        lo, hi = self.friction_range
        n = int(mask.sum().item())
        self.friction_scale[mask] = lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.dr_rng)
        mask_parts = self._partition(mask, (), torch.bool, "friction mask")
        fric_parts = self._partition(self.friction_scale, (), torch.float32, "friction scale")
        for group, info, gmask, gfric in zip(self.groups, self._group_friction, mask_parts, fric_parts, strict=True):
            if not bool(gmask.any()):
                continue
            idx = gmask.nonzero().flatten()
            with group.stream():
                gf = wp.to_torch(group.wmodel.geom_friction)
                gf[idx[:, None], info["geom_ids"][None, :], 0] = gfric[idx, None]

    @torch.no_grad()
    def reset(self, mask, qpos=None, qvel=None, hot=None):
        mask_t = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        self._randomize_friction(mask_t)
        super().reset(mask_t, qpos=qpos, qvel=qvel, hot=hot)

    @torch.no_grad()
    def reset_with_thermal(
        self,
        mask,
        qpos,
        qvel,
        *,
        thermal: torch.Tensor | None = None,
        hot: torch.Tensor | None = None,
    ) -> None:
        """Reset selected worlds and optionally restore driver thermal ratio from settled snapshots."""
        self.reset(mask, qpos=qpos, qvel=qvel, hot=hot)
        if thermal is None:
            return
        mask_t = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if not bool(mask_t.any()):
            return
        mask_parts = self._partition(mask_t, (), torch.bool, "thermal mask")
        therm_parts = self._partition(thermal, (18,), torch.float32, "thermal")
        for group, gmask, gtherm in zip(self.groups, mask_parts, therm_parts, strict=True):
            if not bool(gmask.any()):
                continue
            with group.stream():
                torch.where(gmask[:, None], gtherm.double(), group.driver.thermal, out=group.driver.thermal)
        self._read()
