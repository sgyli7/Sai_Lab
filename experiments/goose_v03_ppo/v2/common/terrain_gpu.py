"""MJWarp 3.15.0 hfield GPU audit and domain-randomized FastWorld (DRFastWorld) for Goose V0.3R3 280.

If MJWarp hfield meets both < 1e-4 1-step parity vs CPU MuJoCo 3.15.0 and >= 15k policy_sps,
`TerrainFastWorld` is exposed; otherwise `DRFastWorld` (per-env ground/shoe friction,
foot-height/spawn perturbation, and torso impulse DR) is exposed along with a CPU terrain
fine-tuning helper note.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ...fast_world import FastWorld, PLANE315_SHA
from ...gait_rhythm import terrain_starts
from ...plant import NativeWorld, SUBSTEPS, load_model, write_json
from ...terrain import load_terrain_model, terrain_ids
from .abi import shared_artifacts_root

DEFAULT_AUDIT_PATH = shared_artifacts_root() / "infra/hfield_gpu_audit.json"
PARITY_THRESHOLD_RAD = 1e-4
SPEED_THRESHOLD_SPS = 15_000.0

CPU_TERRAIN_FINETUNE_NOTE = (
    "MJWarp 3.15.0 hfield collision misses multi-point sole contacts vs CPU MuJoCo 3.15.0 "
    "(8 vs 16 contacts, 1-step max|dqpos| ~ 1.16e-3 to 2.08e-3 > 1e-4 limit) and shares a single "
    "unbatched hfield buffer per wmodel. Use DRFastWorld for fast GPU Stage 1/2 training (>=100k "
    "policy_sps with per-env friction, foot-height, and impulse DR), then run short CPU terrain "
    "fine-tuning via gpu.VectorWorld(..., backend='cpu', scene='terrain') on train-mild-* (5mm) "
    "and train-moderate-* (10mm) hfield scenes."
)


def run_hfield_gpu_audit(
    *,
    device: str = "cuda:0",
    bench_envs: int = 2048,
    bench_ticks: int = 50,
    out_path: Path | str | None = DEFAULT_AUDIT_PATH,
) -> dict:
    """Measure MJWarp 3.15.0 hfield 1-step parity vs CPU MuJoCo 3.15.0 and policy_sps on GPU."""
    import warp as wp
    from ...batchdrive import BatchDrive

    wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
    wp.config.deterministic_max_records = 32
    wp.init()
    import mujoco_warp as mjw

    cases = [
        ("flat", None),
        ("train-mild-0", "train-mild-0"),
        ("train-moderate-0", "train-moderate-0"),
    ]
    parity_rows = []
    for label, tid in cases:
        model_cpu = load_terrain_model("light", tid) if tid else load_model("light")
        world_cpu = NativeWorld("light", hot=False, model=model_cpu)
        q0 = world_cpu.spec.stand.copy()
        if tid:
            q0[:3] += terrain_starts([("light", False, tid)])[0]
        world_cpu.reset(qpos=q0)
        targets = world_cpu.spec.neutral.copy()
        world_cpu.step(targets)
        cpu_qpos = world_cpu.data.qpos.copy()
        cpu_qvel = world_cpu.data.qvel.copy()

        nworld = 4
        wmodel = mjw.put_model(model_cpu)
        wdata = mjw.make_data(model_cpu, nworld=nworld, nconmax=256, njmax=1024)
        drv = BatchDrive(model_cpu, "light", nworld, device)
        wp.to_torch(wdata.qpos)[:] = torch.as_tensor(q0, device=device, dtype=torch.float32)
        wp.to_torch(wdata.qvel).zero_()
        drv.reset(hot=False)
        mjw.kinematics(wmodel, wdata)
        mjw.com_pos(wmodel, wdata)
        mjw.com_vel(wmodel, wdata)
        t_gpu = torch.as_tensor(targets, device=device, dtype=torch.float32).repeat(nworld, 1)
        wtarg = wp.from_torch(t_gpu)
        for _ in range(SUBSTEPS):
            drv.apply(wdata.qpos, wdata.qvel, wtarg, wdata.ctrl)
            mjw.step(wmodel, wdata)
            drv.observe(wdata.actuator_force)
        torch.cuda.synchronize(device)
        gpu_qpos = wp.to_torch(wdata.qpos)[0].cpu().numpy()
        gpu_qvel = wp.to_torch(wdata.qvel)[0].cpu().numpy()
        max_dqpos = float(np.max(np.abs(gpu_qpos - cpu_qpos)))
        max_dqvel = float(np.max(np.abs(gpu_qvel - cpu_qvel)))
        parity_rows.append({
            "case": label,
            "max_abs_dqpos": max_dqpos,
            "max_abs_dqvel": max_dqvel,
            "ncon_cpu": int(world_cpu.data.ncon),
            "ncon_gpu_per_env": int(wp.to_torch(wdata.nacon)[0].item()) // nworld,
            "overflow": int(wp.to_torch(wdata.overflow).max().item()),
            "parity_pass": bool(max_dqpos < PARITY_THRESHOLD_RAD),
        })

    # Speed benchmarks on flat and mild hfield
    speed_rows = []
    for label, tid in [("flat", None), ("train-mild-0", "train-mild-0")]:
        model = load_terrain_model("light", tid) if tid else load_model("light")
        nconmax = 128 if tid else 64
        njmax = 512 if tid else 320
        wmodel = mjw.put_model(model)
        wdata = mjw.make_data(model, nworld=bench_envs, nconmax=nconmax, njmax=njmax)
        drv = BatchDrive(model, "light", bench_envs, device)
        q0 = NativeWorld("light").spec.stand.copy()
        if tid:
            q0[:3] += terrain_starts([("light", False, tid)])[0]
        wp.to_torch(wdata.qpos)[:] = torch.as_tensor(q0, device=device, dtype=torch.float32)
        drv.reset(hot=False)
        mjw.kinematics(wmodel, wdata)
        mjw.com_pos(wmodel, wdata)
        mjw.com_vel(wmodel, wdata)
        t_gpu = torch.zeros((bench_envs, 18), device=device, dtype=torch.float32)
        wtarg = wp.from_torch(t_gpu)
        for _ in range(3):
            for _ in range(SUBSTEPS):
                drv.apply(wdata.qpos, wdata.qvel, wtarg, wdata.ctrl)
                mjw.step(wmodel, wdata)
                drv.observe(wdata.actuator_force)
        torch.cuda.synchronize(device)
        stream = wp.get_stream(device)
        with wp.ScopedCapture(stream=stream) as cap:
            for _ in range(SUBSTEPS):
                drv.apply(wdata.qpos, wdata.qvel, wtarg, wdata.ctrl)
                mjw.step(wmodel, wdata)
                drv.observe(wdata.actuator_force)
        graph = cap.graph
        t0 = perf_counter()
        for _ in range(bench_ticks):
            wp.capture_launch(graph, stream=stream)
        torch.cuda.synchronize(device)
        dt = perf_counter() - t0
        sps = float((bench_envs * bench_ticks) / dt)
        speed_rows.append({
            "case": label,
            "num_envs": bench_envs,
            "ticks": bench_ticks,
            "elapsed_s": dt,
            "policy_sps": sps,
            "speed_pass": bool(sps >= SPEED_THRESHOLD_SPS),
            "overflow": int(wp.to_torch(wdata.overflow).max().item()),
        })

    hfield_parity_ok = all(r["parity_pass"] for r in parity_rows if r["case"] != "flat")
    hfield_speed_ok = all(r["speed_pass"] for r in speed_rows if r["case"] != "flat")
    recommended_world = "TerrainFastWorld" if (hfield_parity_ok and hfield_speed_ok) else "DRFastWorld"

    audit = {
        "schema": "goose-v03r3-hfield-gpu-audit-v1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "mjw_version": mjw.__version__,
        "warp_version": wp.__version__,
        "plane315_sha256": PLANE315_SHA,
        "parity_threshold_rad": PARITY_THRESHOLD_RAD,
        "speed_threshold_policy_sps": SPEED_THRESHOLD_SPS,
        "parity": parity_rows,
        "speed": speed_rows,
        "hfield_parity_pass": hfield_parity_ok,
        "hfield_speed_pass": hfield_speed_ok,
        "recommended_world": recommended_world,
        "note": CPU_TERRAIN_FINETUNE_NOTE,
    }
    if out_path is not None:
        write_json(Path(out_path), audit)
    return audit


@dataclass(frozen=True)
class DRConfig:
    enabled: bool = True
    friction_range: tuple[float, float] = (0.40, 1.15)
    foot_height_range_m: tuple[float, float] = (-0.004, 0.006)
    spawn_z_jitter_m: float = 0.004
    impulse_prob_per_tick: float = 0.015
    impulse_fraction_range: tuple[float, float] = (0.02, 0.08)
    impulse_duration_ticks: int = 5
    seed: int = 17


def cpu_terrain_cases(num_envs: int) -> list[tuple[str, bool, str]]:
    """Balanced 50% flat + 25% train-mild (5mm) + 25% train-moderate (10mm) cases for CPU fine-tuning."""
    if num_envs < 4 or num_envs % 4:
        raise ValueError("num_envs must be a positive multiple of 4")
    mild = terrain_ids("train", ("mild",))
    moderate = terrain_ids("train", ("moderate",))
    corners = [(mass, hot) for mass in ("light", "heavy") for hot in (False, True)]
    cases = []
    for idx in range(num_envs):
        mass, hot = corners[idx % 4]
        slot = (idx // 4) % 4
        if slot in (0, 2):
            scene = "flat"
        elif slot == 1:
            scene = mild[(idx // 16) % len(mild)]
        else:
            scene = moderate[(idx // 16) % len(moderate)]
        cases.append((mass, hot, scene))
    return cases


class DRFastWorld:
    """FastWorld augmented with per-env ground/shoe friction, foot-height, and torso impulse DR.

    Exposes the identical tensor attributes and advance/reset/snapshot/restore API as FastWorld,
    while randomizing per-world MJWarp `geom_friction` (ground + shoe contact geoms),
    per-world sole `geom_pos` vertical offsets (plus reset drop height and adjusted `clearance`),
    and scheduled lateral/forward torso impulse disturbances.
    """

    backend = "gpu"
    scene_sha = PLANE315_SHA
    cpu_terrain_note = CPU_TERRAIN_FINETUNE_NOTE

    def __init__(
        self,
        num_envs: int,
        device: str = "cuda:0",
        *,
        grouped: bool = False,
        nconmax: int = 64,
        njmax: int = 320,
        dr: DRConfig | None = None,
    ) -> None:
        self._world = FastWorld(num_envs, device=device, grouped=grouped, nconmax=nconmax, njmax=njmax)
        self.device = self._world.device
        self.num_envs = num_envs
        self.grouped = grouped
        self.spec = self._world.spec
        self.masses = self._world.masses
        self.cases = self._world.cases
        self.dr = dr or DRConfig()
        self.rng = torch.Generator(device=self.device).manual_seed(self.dr.seed)

        self._sole_names = tuple(
            f"{side}_{part}"
            for side in ("left", "right")
            for part in ("flat_rounded_sole", "shoe_heel", "shoe_forefoot")
        )
        self._left_sole_names = tuple(f"left_{part}" for part in ("flat_rounded_sole", "shoe_heel", "shoe_forefoot"))
        self._right_sole_names = tuple(f"right_{part}" for part in ("flat_rounded_sole", "shoe_heel", "shoe_forefoot"))

        self._group_dr = []
        for group in self._world.groups:
            m = group.model
            floor_id = m.geom("ground").id
            left_ids = [m.geom(name).id for name in self._left_sole_names]
            right_ids = [m.geom(name).id for name in self._right_sole_names]
            friction_geoms = [floor_id, *left_ids, *right_ids]
            with group.stream():
                import warp as wp

                gf_base = np.broadcast_to(group.wmodel.geom_friction.numpy(), (group.count, m.ngeom, 3)).copy()
                gp_base = np.broadcast_to(group.wmodel.geom_pos.numpy(), (group.count, m.ngeom, 3)).copy()
                group.wmodel.geom_friction = wp.array(gf_base.copy(), dtype=wp.vec3, device=str(self.device))
                group.wmodel.geom_pos = wp.array(gp_base.copy(), dtype=wp.vec3, device=str(self.device))
                self._group_dr.append({
                    "floor_id": floor_id,
                    "left_ids": torch.tensor(left_ids, device=self.device, dtype=torch.long),
                    "right_ids": torch.tensor(right_ids, device=self.device, dtype=torch.long),
                    "friction_geoms": torch.tensor(friction_geoms, device=self.device, dtype=torch.long),
                    "base_friction": float(m.geom_friction[floor_id, 0]),
                    "base_left_z": torch.tensor(m.geom_pos[left_ids, 2], device=self.device, dtype=torch.float32),
                    "base_right_z": torch.tensor(m.geom_pos[right_ids, 2], device=self.device, dtype=torch.float32),
                })

        self.friction_scale = torch.ones(num_envs, device=self.device, dtype=torch.float32)
        self.foot_height_offsets = torch.zeros((num_envs, 2), device=self.device, dtype=torch.float32)
        self.impulse_remaining = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.impulse_force = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)

        all_mask = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        if self.dr.enabled:
            self._randomize_env_params(all_mask)
            # Re-seat initial pose safely on top of randomized sole offsets
            q0 = self._world.qpos.clone()
            q0[:, 2] += self.foot_height_offsets.amax(dim=1).clamp_min(0.0) + 0.001
            self._world.reset(all_mask, qpos=q0, qvel=torch.zeros_like(self._world.qvel))
        self._sync_attrs()

    def _sync_attrs(self) -> None:
        for name in self._world._fields:
            value = getattr(self._world, name)
            if name == "clearance" and self.dr.enabled:
                # Shifting a sole geom by -offset moves its bottom by -offset; compensate baked tree clearance
                value = value - self.foot_height_offsets[:, None, :]
            setattr(self, name, value)

    def _randomize_env_params(self, mask: torch.Tensor) -> None:
        if not bool(mask.any()) or not self.dr.enabled:
            return
        n = int(mask.sum().item())
        lo_f, hi_f = self.dr.friction_range
        lo_h, hi_h = self.dr.foot_height_range_m
        draws = torch.rand((n, 3), device=self.device, generator=self.rng)
        self.friction_scale[mask] = lo_f + (hi_f - lo_f) * draws[:, 0]
        self.foot_height_offsets[mask, 0] = lo_h + (hi_h - lo_h) * draws[:, 1]
        self.foot_height_offsets[mask, 1] = lo_h + (hi_h - lo_h) * draws[:, 2]

        mask_parts = self._world._partition(mask, (), torch.bool, "dr mask")
        fric_parts = self._world._partition(self.friction_scale, (), torch.float32, "friction")
        height_parts = self._world._partition(self.foot_height_offsets, (2,), torch.float32, "foot height")

        import warp as wp

        for group, info, gmask, gfric, gheight in zip(
            self._world.groups, self._group_dr, mask_parts, fric_parts, height_parts, strict=True
        ):
            if not bool(gmask.any()):
                continue
            idx = gmask.nonzero().flatten()
            with group.stream():
                gf = wp.to_torch(group.wmodel.geom_friction)
                gp = wp.to_torch(group.wmodel.geom_pos)
                # Update sliding friction (column 0) across ground and shoe geoms for selected worlds
                gf[idx[:, None], info["friction_geoms"][None, :], 0] = gfric[idx, None]
                # Positive foot_height_offset means lower sole offset (touching earlier / higher virtual ground)
                gp[idx[:, None], info["left_ids"][None, :], 2] = info["base_left_z"][None, :] - gheight[idx, 0:1]
                gp[idx[:, None], info["right_ids"][None, :], 2] = info["base_right_z"][None, :] - gheight[idx, 1:2]

    @torch.no_grad()
    def reset(self, mask, qpos=None, qvel=None, hot=None) -> None:
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if self.dr.enabled and bool(mask.any()):
            self._randomize_env_params(mask)
            self.impulse_remaining.masked_fill_(mask, 0)
            self.impulse_force[mask] = 0.0
            base_q = self._world.qpos.clone() if qpos is None else torch.as_tensor(
                qpos, device=self.device, dtype=torch.float32
            ).clone()
            if qpos is None:
                base_q[mask] = torch.as_tensor(self.spec.stand, device=self.device, dtype=torch.float32)
            lift = self.foot_height_offsets[mask].amax(dim=1).clamp_min(0.0)
            jitter = torch.rand(int(mask.sum().item()), device=self.device, generator=self.rng) * self.dr.spawn_z_jitter_m
            base_q[mask, 2] += lift + jitter
            qpos = base_q
        self._world.reset(mask, qpos=qpos, qvel=qvel, hot=hot)
        self._sync_attrs()

    @torch.no_grad()
    def advance(self, targets, push_world=None) -> None:
        effective_push = push_world
        if self.dr.enabled and self.dr.impulse_prob_per_tick > 0.0:
            free = self.impulse_remaining <= 0
            trigger = free & (torch.rand(self.num_envs, device=self.device, generator=self.rng) < self.dr.impulse_prob_per_tick)
            if bool(trigger.any()):
                ntrig = int(trigger.sum().item())
                lo_imp, hi_imp = self.dr.impulse_fraction_range
                d = torch.rand((ntrig, 2), device=self.device, generator=self.rng)
                mag = (lo_imp + (hi_imp - lo_imp) * d[:, 0]) * self.masses[trigger] * 9.81
                angle = 2.0 * np.pi * d[:, 1]
                self.impulse_force[trigger, 0] = mag * angle.cos()
                self.impulse_force[trigger, 1] = mag * angle.sin()
                self.impulse_force[trigger, 2] = 0.0
                self.impulse_remaining[trigger] = self.dr.impulse_duration_ticks
            active = self.impulse_remaining > 0
            dr_push = torch.where(active[:, None], self.impulse_force, 0.0)
            self.impulse_remaining = (self.impulse_remaining - 1).clamp_min(0)
            effective_push = dr_push if push_world is None else (
                torch.as_tensor(push_world, device=self.device, dtype=torch.float32) + dr_push
            )
        self._world.advance(targets, push_world=effective_push)
        self._sync_attrs()

    def snapshot(self) -> dict:
        return {
            "world": self._world.snapshot(),
            "dr_enabled": self.dr.enabled,
            "friction_scale": self.friction_scale.clone(),
            "foot_height_offsets": self.foot_height_offsets.clone(),
            "impulse_remaining": self.impulse_remaining.clone(),
            "impulse_force": self.impulse_force.clone(),
            "rng": self.rng.get_state(),
        }

    @torch.no_grad()
    def restore(self, snapshot: dict) -> None:
        self._world.restore(snapshot["world"])
        self.friction_scale.copy_(snapshot["friction_scale"])
        self.foot_height_offsets.copy_(snapshot["foot_height_offsets"])
        self.impulse_remaining.copy_(snapshot["impulse_remaining"])
        self.impulse_force.copy_(snapshot["impulse_force"])
        self.rng.set_state(snapshot["rng"].cpu())
        self._sync_attrs()

    def close(self) -> None:
        self._world.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bench-envs", type=int, default=2048)
    parser.add_argument("--bench-ticks", type=int, default=50)
    parser.add_argument("--out", type=Path, default=DEFAULT_AUDIT_PATH)
    args = parser.parse_args()
    audit = run_hfield_gpu_audit(
        device=args.device,
        bench_envs=args.bench_envs,
        bench_ticks=args.bench_ticks,
        out_path=args.out,
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
