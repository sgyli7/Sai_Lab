"""Unified V2 Walk task: Stand + 6-axis Upper-Body + Full Omni-Walk + Hot Full-Height Stop."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict
from torch import Tensor

from ...plant import NativeWorld
from ...policy import COMMAND_DIM, COMMAND_NAMES, FRAME_DIM, HISTORY, N_JOINTS
from ...qualification import UPPER_AMPLITUDE
from ..common.abi import (
    BEAK_COMMAND,
    BEAK_MAX_RAD,
    BEAK_MIN_RAD,
    CLOCK_DIM,
    POLICY_DT,
    UnifiedTargets,
    V2_OBS_DIM,
    body_vector,
    make_v2_observation,
    student_frame,
)

WALK_SKILL = "walk"
WALK_PHASE_HZ = 0.95
WALK_ACTION_GAIN = 0.40
WALK_KNEE_BEND = 0.12

STAND_MODE = COMMAND_NAMES.index("stand")
VEL_MODE = COMMAND_NAMES.index("velocity")
VX_CMD = COMMAND_NAMES.index("body_vx")
VY_CMD = COMMAND_NAMES.index("body_vy")
WZ_CMD = COMMAND_NAMES.index("body_yaw_rate")
UPPER_CMD_START = COMMAND_NAMES.index("neck_yaw")

BEAK_HINGE_QADR = 12
BEAK_ROTOR_QADR = 13
BEAK_HINGE_RANGE = (0.0, 0.35)

ANKLE_ROLL_AXES = (11, 17)
NON_BEAK_AXES = tuple(i for i in range(N_JOINTS) if i != 5)
LEG_AXES = tuple(range(6, N_JOINTS))

TARGET_STAND_COM_REL_Z = 0.3262
TARGET_WALK_COM_REL_Z = 0.3240
THERMAL_PENALTY_LIMIT = 0.72
ANKLE_ROLL_TORQUE_LIMIT = 1.8

# 11 balanced command buckets summing to 1.00.
BUCKET_SPECS: tuple[tuple[str, float], ...] = (
    ("idle", 0.16),
    ("fwd_020", 0.09),
    ("fwd_040", 0.10),
    ("bwd_020", 0.06),
    ("bwd_040", 0.05),
    ("strafe_pos", 0.12),
    ("strafe_neg", 0.12),
    ("turn_pos", 0.09),
    ("turn_neg", 0.08),
    ("arc", 0.08),
    ("combo", 0.05),
)
BUCKET_NAMES: tuple[str, ...] = tuple(name for name, _ in BUCKET_SPECS)
BUCKET_PROBS: tuple[float, ...] = tuple(prob for _, prob in BUCKET_SPECS)
_HOT_RESTART_WALK_PROBS: tuple[float, ...] = (0.0, 0.15, 0.45, 0.06, 0.04, 0.06, 0.06, 0.05, 0.05, 0.05, 0.03)
PRIVILEGED_DIM = 20


def default_walk_targets(spec: Any) -> UnifiedTargets:
    """Build UnifiedTargets(skill='walk', knee_bend=0.07) so stops hold full stand height safely."""
    return UnifiedTargets(
        spec,
        skill=WALK_SKILL,
        action_gain=WALK_ACTION_GAIN,
        knee_bend=WALK_KNEE_BEND,
        beak_range=(BEAK_MIN_RAD, BEAK_MAX_RAD),
    )


def _quat_mul(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _yaw_from_quat(q: Tensor) -> Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(angle: Tensor) -> Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class WalkTask:
    """Unified vectorized Walk RL task supporting GPU DRFastWorld and CPU terrain CPUVectorWorld."""

    def __init__(
        self,
        world: Any,
        action_map: UnifiedTargets | None = None,
        *,
        phase_hz: float = WALK_PHASE_HZ,
        episode_steps: int = 900,
        hot_restart_prob: float = 0.24,
        push_prob: float = 0.10,
        seed: int = 17,
        training: bool = True,
        min_progress: float = 0.0,
    ) -> None:
        self.world = world
        self.num_envs = int(world.num_envs)
        self.device = torch.device(world.device)
        self.spec = world.spec
        self.phase_hz = float(phase_hz)
        self.episode_steps = int(episode_steps)
        self.hot_restart_prob = float(hot_restart_prob)
        self.push_prob = float(push_prob)
        self.training = bool(training)
        self.min_progress = float(max(0.0, min(1.0, min_progress)))
        self.progress = 1.0 if not training else self.min_progress

        self.action_map = (
            action_map.to(self.device) if action_map is not None else default_walk_targets(self.spec).to(self.device)
        )
        if self.action_map.skill != WALK_SKILL:
            raise ValueError(f"Expected walk action_map, got {self.action_map.skill!r}")

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self._np_rng = np.random.default_rng(int(seed) + 101)

        ref_light = NativeWorld("light", hot=False)
        ref_heavy = NativeWorld("heavy", hot=False)
        light_mass = float(ref_light.model.body_mass.sum())
        heavy_mass = float(ref_heavy.model.body_mass.sum())
        self._drive_cont = torch.as_tensor(ref_light.drive.cont, device=self.device, dtype=torch.float32)
        self._drive_limit = self._compute_drive_peak(ref_light)

        self.has_fast_sensors = hasattr(world, "foot_load") and hasattr(world, "clearance")
        self.has_terrain_cases = hasattr(world, "cases")
        self._terrain_models: dict[str, Any] = {}
        self._case_scenes: list[str] | None = None
        if self.has_terrain_cases:
            self._case_scenes = [str(case[2] or "flat") for case in world.cases]
            self._masses = torch.tensor(
                [light_mass if case[0] == "light" else heavy_mass for case in world.cases],
                device=self.device,
                dtype=torch.float32,
            )
            self._case_hot = torch.tensor(
                [bool(case[1]) for case in world.cases],
                device=self.device,
                dtype=torch.bool,
            )
            terrain_names = sorted({s for s in self._case_scenes if s != "flat"})
            if terrain_names:
                from ...terrain import load_terrain_model

                for scene_name in terrain_names:
                    self._terrain_models[scene_name] = load_terrain_model("light", scene_name)
        else:
            self._masses = (
                world.masses.to(device=self.device, dtype=torch.float32)
                if hasattr(world, "masses")
                else torch.full((self.num_envs,), light_mass, device=self.device, dtype=torch.float32)
            )
            self._case_hot = None

        self.qpos_adr = torch.as_tensor(self.spec.qpos_adr, device=self.device, dtype=torch.long)
        self.qvel_adr = torch.as_tensor(self.spec.qvel_adr, device=self.device, dtype=torch.long)
        self.neutral = torch.as_tensor(self.spec.neutral, device=self.device, dtype=torch.float32)
        self.stand_qpos = torch.as_tensor(self.spec.stand, device=self.device, dtype=torch.float32)
        self.kp = torch.as_tensor(self.spec.kp, device=self.device, dtype=torch.float32)
        self.kd = torch.as_tensor(self.spec.kd, device=self.device, dtype=torch.float32)

        limits = torch.as_tensor(self.spec.hard_ranges, device=self.device, dtype=torch.float32)
        self.non_beak_idx = torch.tensor(NON_BEAK_AXES, device=self.device, dtype=torch.long)
        self.non_beak_lo = limits[self.non_beak_idx, 0]
        self.non_beak_hi = limits[self.non_beak_idx, 1]
        self.leg_idx = torch.tensor(LEG_AXES, device=self.device, dtype=torch.long)

        self.upper_amp = torch.tensor(UPPER_AMPLITUDE, device=self.device, dtype=torch.float32)
        self.bucket_probs = torch.tensor(BUCKET_PROBS, device=self.device, dtype=torch.float32)
        self.hot_walk_probs = torch.tensor(_HOT_RESTART_WALK_PROBS, device=self.device, dtype=torch.float32)

        # Episode & segment state tensors
        n = self.num_envs
        self.history = torch.zeros((n, HISTORY, FRAME_DIM), device=self.device, dtype=torch.float32)
        self.prev_encoded = torch.zeros((n, N_JOINTS), device=self.device, dtype=torch.float32)
        self.prev_targets = self.action_map.center.unsqueeze(0).expand(n, -1).clone()
        self.prev_prev_targets = self.prev_targets.clone()
        self.phase = torch.zeros(n, device=self.device, dtype=torch.float32)

        self.step_count = torch.zeros(n, device=self.device, dtype=torch.long)
        self.max_steps = torch.full((n,), self.episode_steps, device=self.device, dtype=torch.long)
        self.command = torch.zeros((n, COMMAND_DIM), device=self.device, dtype=torch.float32)
        self.bucket_id = torch.zeros(n, device=self.device, dtype=torch.long)
        self.is_hot_restart = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.hot_stage = torch.zeros(n, device=self.device, dtype=torch.long)
        self.seg_steps = torch.zeros(n, device=self.device, dtype=torch.long)
        self.seg_len = torch.full((n,), 200, device=self.device, dtype=torch.long)

        self.upper_active = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.upper_sync = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.upper_freq = torch.ones((n, 6), device=self.device, dtype=torch.float32) * 0.25
        self.upper_phase = torch.zeros((n, 6), device=self.device, dtype=torch.float32)
        self.upper_time = torch.zeros(n, device=self.device, dtype=torch.float32)

        self.target_yaw = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.stop_anchor_xy = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self.anchor_set = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.prev_com_xy = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self.hot_env = torch.zeros(n, device=self.device, dtype=torch.bool)

        self.push_start = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self.push_sign = torch.ones(n, device=self.device, dtype=torch.float32)
        self.push_frac = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.last_push_xy = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self.last_tau_ar_max = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.last_leg_gain_min = torch.ones(n, device=self.device, dtype=torch.float32)
        self.filtered_vel = torch.zeros((n, 3), device=self.device, dtype=torch.float32)  # body [vx, vy, wz]
        self.stance_ticks = torch.zeros((n, 2), device=self.device, dtype=torch.long)
        self.air_ticks = torch.zeros((n, 2), device=self.device, dtype=torch.long)
        self.prev_foot_contact = torch.ones((n, 2), device=self.device, dtype=torch.bool)
        self.cur_air_ticks = torch.zeros((n, 2), device=self.device, dtype=torch.long)
        self.cur_stance_ticks = torch.zeros((n, 2), device=self.device, dtype=torch.long)
        self.cur_clean_air_ticks = torch.zeros((n, 2), device=self.device, dtype=torch.long)
        self.peak_clean_air_ticks = torch.zeros((n, 2), device=self.device, dtype=torch.long)
        self.peak_swing_clear = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self.last_stance_ticks = torch.zeros((n, 2), device=self.device, dtype=torch.long)
        self.last_td_side = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self.stately_step_ema = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.phase_lock_ema = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.upper_beak_probe = torch.zeros(n, device=self.device, dtype=torch.bool)

        self.reset(torch.ones(n, device=self.device, dtype=torch.bool), stagger_phase=training)

    def _compute_drive_peak(self, ref_world: NativeWorld) -> Tensor:
        specs = getattr(ref_world.drive, "_specs", None)
        if specs:
            vals = [float(specs[key].peak_torque) for key in ref_world.drive.motor_keys]
            return torch.tensor(vals, device=self.device, dtype=torch.float32)
        # Fallback scaled from continuous rating if private spec dict unavailable.
        return self._drive_cont * 2.5

    def set_progress(self, progress: float) -> None:
        self.progress = float(max(self.min_progress, min(1.0, progress)))

    def _clock_tensor(self) -> Tensor:
        if self.phase_hz <= 0.0:
            return torch.tensor([0.0, 1.0], device=self.device, dtype=torch.float32).expand(self.num_envs, CLOCK_DIM)
        return torch.stack((torch.sin(self.phase), torch.cos(self.phase)), dim=-1)

    def _actor_obs(self) -> Tensor:
        return make_v2_observation(self.history, self.command, self._clock_tensor())

    def _privileged_obs(self) -> Tensor:
        qpos = self.world.qpos.to(device=self.device, dtype=torch.float32)
        qvel = self.world.qvel.to(device=self.device, dtype=torch.float32)
        com = self.world.torso_com.to(device=self.device, dtype=torch.float32)
        foot_pos = self.world.foot_pos.to(device=self.device, dtype=torch.float32)
        rel_com_z = (com[:, 2] - foot_pos[:, :, 2].mean(dim=1)).unsqueeze(-1)
        z_flat_err = (qpos[:, 2] - float(self.stand_qpos[2])).unsqueeze(-1)

        rot = self.world.torso_rot.to(device=self.device, dtype=torch.float32)
        v_world_xy = qvel[:, :2]
        fwd = rot[:, :2, 0]
        fwd_norm = torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
        fwd = fwd / fwd_norm
        left = torch.stack((-fwd[:, 1], fwd[:, 0]), dim=-1)
        vx_b = (v_world_xy * fwd).sum(dim=-1, keepdim=True)
        vy_b = (v_world_xy * left).sum(dim=-1, keepdim=True)
        vz = qvel[:, 2:3]

        if self.has_fast_sensors:
            load_z = (self.world.foot_load.mean(dim=1) / 200.0).to(device=self.device, dtype=torch.float32)
            clear = self.world.clearance.mean(dim=1).to(device=self.device, dtype=torch.float32)
        elif getattr(self.world, "exact_contact", None) is not None:
            ec = self.world.exact_contact.to(device=self.device, dtype=torch.float32)
            load_z = ec[:, :, :, 1].mean(dim=1) / 200.0
            clear = ec[:, :, :, 2].mean(dim=1)
        else:
            load_z = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
            clear = (foot_pos[:, :, 2] - foot_pos[:, :, 2].min(dim=1, keepdim=True).values).clamp(0.0, 0.2)

        therm_max = self.world.thermal[:, 6:18].max(dim=1, keepdim=True).values.to(
            device=self.device, dtype=torch.float32
        )
        beak_hinge = qpos[:, BEAK_HINGE_QADR : BEAK_HINGE_QADR + 1]
        anchor_err = (com[:, :2] - self.stop_anchor_xy) * self.anchor_set.float().unsqueeze(-1)
        yaw_err = _wrap_angle(_yaw_from_quat(qpos[:, 3:7]) - self.target_yaw).unsqueeze(-1)
        mass_norm = (self._masses.unsqueeze(-1) - 1.5) / 0.5
        hot_f = self.hot_env.float().unsqueeze(-1)
        tau_ar = (self.last_tau_ar_max / 2.5).unsqueeze(-1)
        gain_min = self.last_leg_gain_min.unsqueeze(-1)
        push_scaled = self.last_push_xy / (self._masses.unsqueeze(-1) * 9.81 * 0.12)

        return torch.cat(
            (
                vx_b,
                vy_b,
                vz,
                rel_com_z - TARGET_STAND_COM_REL_Z,
                z_flat_err,
                yaw_err,
                load_z,
                clear,
                tau_ar,
                therm_max,
                gain_min,
                beak_hinge,
                anchor_err,
                push_scaled,
                mass_norm,
                hot_f,
            ),
            dim=-1,
        )

    def observe(self) -> TensorDict:
        return TensorDict(
            {"actor": self._actor_obs(), "privileged": self._privileged_obs()},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def _rand_u(self, n: int, *shape: int) -> Tensor:
        return torch.rand((n, *shape), device=self.device, generator=self.rng)

    def _sample_bucket_ids(self, n: int, *, hot_walk_only: bool = False) -> Tensor:
        probs = self.hot_walk_probs if hot_walk_only else self.bucket_probs
        return torch.multinomial(probs, n, replacement=True, generator=self.rng)

    def _fill_segment(self, idx: Tensor, bucket_ids: Tensor, *, seg_len: Tensor | None = None) -> None:
        m = int(idx.numel())
        if m == 0:
            return
        self.bucket_id[idx] = bucket_ids
        self.seg_steps[idx] = 0
        if seg_len is None:
            self.seg_len[idx] = torch.randint(150, 301, (m,), device=self.device, generator=self.rng)
        else:
            self.seg_len[idx] = seg_len

        cmd = torch.zeros((m, COMMAND_DIM), device=self.device, dtype=torch.float32)
        is_idle = bucket_ids == 0
        cmd[is_idle, STAND_MODE] = 1.0
        cmd[~is_idle, VEL_MODE] = 1.0

        exact_mask = self._rand_u(m) < 0.55
        imu_hold_mask = self._rand_u(m) < 0.35
        vx = torch.zeros(m, device=self.device, dtype=torch.float32)
        vy = torch.zeros(m, device=self.device, dtype=torch.float32)
        wz = torch.zeros(m, device=self.device, dtype=torch.float32)

        # Buckets: 0:idle, 1:fwd_020, 2:fwd_040, 3:bwd_020, 4:bwd_040,
        #          5:strafe_pos, 6:strafe_neg, 7:turn_pos, 8:turn_neg, 9:arc, 10:combo
        b1 = bucket_ids == 1
        vx = torch.where(b1, torch.where(exact_mask, 0.20, 0.14 + 0.12 * self._rand_u(m)), vx)
        b2 = bucket_ids == 2
        vx = torch.where(b2, torch.where(exact_mask, 0.40, 0.30 + 0.14 * self._rand_u(m)), vx)
        # Small IMU heading-hold yaw perturbations during forward walking
        wz = torch.where((b1 | b2) & imu_hold_mask, (self._rand_u(m) * 2.0 - 1.0) * 0.12, wz)

        b3 = bucket_ids == 3
        vx = torch.where(b3, torch.where(exact_mask, -0.20, -0.26 + 0.12 * self._rand_u(m)), vx)
        b4 = bucket_ids == 4
        vx = torch.where(b4, torch.where(exact_mask, -0.40, -0.44 + 0.14 * self._rand_u(m)), vx)

        b5 = bucket_ids == 5
        vy = torch.where(b5, torch.where(exact_mask, 0.20, 0.12 + 0.12 * self._rand_u(m)), vy)
        b6 = bucket_ids == 6
        vy = torch.where(b6, torch.where(exact_mask, -0.20, -0.24 + 0.12 * self._rand_u(m)), vy)

        b7 = bucket_ids == 7
        wz = torch.where(b7, torch.where(exact_mask, 0.60, 0.35 + 0.30 * self._rand_u(m)), wz)
        b8 = bucket_ids == 8
        wz = torch.where(b8, torch.where(exact_mask, -0.60, -0.65 + 0.30 * self._rand_u(m)), wz)

        b9 = bucket_ids == 9
        arc_sign = torch.where(self._rand_u(m) < 0.5, 1.0, -1.0)
        vx_arc = torch.where(exact_mask, 0.40, 0.22 + 0.20 * self._rand_u(m))
        wz_arc = torch.where(exact_mask, 0.60 * arc_sign, (0.28 + 0.36 * self._rand_u(m)) * arc_sign)
        vx = torch.where(b9, vx_arc, vx)
        wz = torch.where(b9, wz_arc, wz)

        b10 = bucket_ids == 10
        vx = torch.where(b10, -0.30 + 0.72 * self._rand_u(m), vx)
        vy = torch.where(b10, -0.20 + 0.40 * self._rand_u(m), vy)
        wz = torch.where(b10, -0.60 + 1.20 * self._rand_u(m), wz)

        cmd[:, VX_CMD] = vx
        cmd[:, VY_CMD] = vy
        cmd[:, WZ_CMD] = wz
        self.command[idx] = cmd

        # Upper-body activation: 65% of stand, 30% of walk
        u_prob = torch.where(is_idle, 0.65, 0.30)
        upper_on = self._rand_u(m) < u_prob
        if self.training:
            # Keep quiet beak & upper early stabilization clean even from update 0
            upper_on = upper_on & (self._rand_u(m) < (0.50 + 0.50 * min(1.0, self.progress / 0.15)))
        self.upper_active[idx] = upper_on
        self.upper_beak_probe[idx] = upper_on & (self._rand_u(m) < 0.50)
        self.upper_sync[idx] = self._rand_u(m) < 0.55
        self.upper_freq[idx] = 0.18 + 0.22 * self._rand_u(m, 6)
        self.upper_phase[idx] = (self._rand_u(m, 6) * 2.0 * math.pi)
        self.upper_time[idx] = 0.0

        # Lateral pushes: ~10% of segments (scaled smoothly during first 15% of training)
        eff_push_prob = self.push_prob * (0.25 + 0.75 * min(1.0, self.progress / 0.15) if self.training else 1.0)
        do_push = (self._rand_u(m) < eff_push_prob) & (self.seg_len[idx] >= 100)
        # Never stack a lateral push onto a hot_stop_6s cooling check during eval-style stage 1
        if torch.any(self.is_hot_restart[idx] & (self.hot_stage[idx] == 1)):
            do_push = do_push & ~(self.is_hot_restart[idx] & (self.hot_stage[idx] == 1))
        push_t = torch.where(
            do_push,
            torch.randint(60, 120, (m,), device=self.device, generator=self.rng).clamp_max(self.seg_len[idx] - 10),
            torch.full((m,), -1, device=self.device, dtype=torch.long),
        )
        self.push_start[idx] = push_t
        self.push_sign[idx] = torch.where(self._rand_u(m) < 0.5, 1.0, -1.0)
        self.push_frac[idx] = 0.06 + 0.045 * self._rand_u(m)

        # Reset heading & stop anchor cleanly at segment boundary
        qpos = self.world.qpos[idx].to(device=self.device, dtype=torch.float32)
        com_xy = self.world.torso_com[idx, :2].to(device=self.device, dtype=torch.float32)
        self.target_yaw[idx] = _yaw_from_quat(qpos[:, 3:7])
        self.stop_anchor_xy[idx] = com_xy
        self.anchor_set[idx] = False
        self._apply_upper_commands(idx)

    def _apply_upper_commands(self, idx: Tensor) -> None:
        if idx.numel() == 0:
            return
        active = self.upper_active[idx]
        vals = torch.zeros((idx.numel(), 6), device=self.device, dtype=torch.float32)
        if bool(active.any()):
            t = self.upper_time[idx].unsqueeze(-1)
            sync_wave = torch.sin(2.0 * math.pi * 0.25 * t).expand(-1, 6)
            ind_wave = torch.sin(2.0 * math.pi * self.upper_freq[idx] * t + self.upper_phase[idx])
            wave = torch.where(self.upper_sync[idx].unsqueeze(-1), sync_wave, ind_wave)
            neck_vals = wave[:, :5] * self.upper_amp[:5]
            beak_raw = (-0.35 + wave[:, 5:6] * self.upper_amp[5]).clamp(BEAK_MIN_RAD, -0.04)
            beak_vals = torch.where(self.upper_beak_probe[idx].unsqueeze(-1), beak_raw, torch.zeros_like(beak_raw))
            active_vals = torch.cat((neck_vals, beak_vals), dim=-1)
            vals = torch.where(active.unsqueeze(-1), active_vals, vals)
        quiet_stand_preanchor = (self.command[idx, STAND_MODE] > 0.5) & (self.seg_steps[idx] < 25) & (self.upper_time[idx] <= 0.0)
        vals = torch.where(quiet_stand_preanchor.unsqueeze(-1), torch.zeros_like(vals), vals)
        self.command[idx, UPPER_CMD_START : UPPER_CMD_START + 6] = vals

    def reset(self, mask: Tensor | None = None, *, stagger_phase: bool = False) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if not bool(mask.any()):
            return
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        m = int(idx.numel())

        # Decide which episodes are dedicated hot-restart sequences
        hot_restart = self._rand_u(m) < self.hot_restart_prob
        if self._case_hot is not None:
            hot_flags = self._case_hot[idx]
            hot_restart = hot_restart & hot_flags
        else:
            hot_flags = hot_restart | (self._rand_u(m) < 0.55)

        self.is_hot_restart[idx] = hot_restart
        self.hot_stage[idx] = 0
        self.hot_env[idx] = hot_flags
        self.max_steps[idx] = torch.where(
            hot_restart,
            torch.full((m,), 950, device=self.device, dtype=torch.long),
            torch.randint(700, self.episode_steps + 1, (m,), device=self.device, generator=self.rng),
        )
        if stagger_phase:
            self.step_count[idx] = (self._rand_u(m) * (self.max_steps[idx] - 120).clamp_min(1).float()).long()
        else:
            self.step_count[idx] = 0

        # Build reset pose around full-height kb=0.07 stand
        q_reset = self.stand_qpos.unsqueeze(0).repeat(m, 1)
        center_q = self.action_map.center.clone()
        center_q[5] = 0.0
        q_reset[:, self.qpos_adr] = center_q.unsqueeze(0)
        q_reset[:, BEAK_HINGE_QADR] = 0.0
        q_reset[:, BEAK_ROTOR_QADR] = 0.0

        # Randomize planar yaw and subtle joint posture perturbations (keep non-beak inside limits)
        yaws = self._rand_u(m) * 2.0 * math.pi - math.pi
        roll = (self._rand_u(m) * 2.0 - 1.0) * 0.025
        pitch = (self._rand_u(m) * 2.0 - 1.0) * 0.025
        q_y = torch.stack((torch.cos(yaws * 0.5), torch.zeros_like(yaws), torch.zeros_like(yaws), torch.sin(yaws * 0.5)), -1)
        q_p = torch.stack((torch.cos(pitch * 0.5), torch.zeros_like(pitch), torch.sin(pitch * 0.5), torch.zeros_like(pitch)), -1)
        q_r = torch.stack((torch.cos(roll * 0.5), torch.sin(roll * 0.5), torch.zeros_like(roll), torch.zeros_like(roll)), -1)
        q_reset[:, 3:7] = _quat_mul(q_y, _quat_mul(q_p, q_r))

        joint_noise = (self._rand_u(m, N_JOINTS) * 2.0 - 1.0) * 0.025
        joint_noise[:, 5] = 0.0
        q_joints = q_reset[:, self.qpos_adr] + joint_noise
        q_joints[:, self.non_beak_idx] = torch.clamp(
            q_joints[:, self.non_beak_idx],
            self.non_beak_lo + 0.015,
            self.non_beak_hi - 0.015,
        )
        # Keep knees away from 0.0 hard ROM wall on initial spawn
        q_joints[:, 9] = q_joints[:, 9].clamp(min=0.06)
        q_joints[:, 15] = q_joints[:, 15].clamp(max=-0.06)
        q_joints[:, 5] = 0.0
        q_reset[:, self.qpos_adr] = q_joints

        # Drop-safe spawn height: kb=0.07 stand settles ~3.1mm below spec.stand[2] on flat; adjust terrain tiles cleanly
        q_reset[:, 2] = float(self.stand_qpos[2]) - 0.001
        if self.has_terrain_cases and self._case_scenes is not None and self._terrain_models:
            from ...terrain import ground_heights

            xy_np = self._np_rng.uniform(-0.35, 0.35, (m, 2))
            for local_i, env_i in enumerate(idx.tolist()):
                sc = self._case_scenes[env_i]
                if sc != "flat" and sc in self._terrain_models:
                    gz = float(ground_heights(self._terrain_models[sc], xy_np[local_i : local_i + 1])[0])
                    q_reset[local_i, 0] = float(xy_np[local_i, 0])
                    q_reset[local_i, 1] = float(xy_np[local_i, 1])
                    q_reset[local_i, 2] = gz + float(self.stand_qpos[2]) + 0.001

        nv = int(self.world.qvel.shape[1])
        v_reset = torch.zeros((m, nv), device=self.device, dtype=torch.float32)
        if self.training:
            # Small initial base velocity jitter on 20% of spawns for disturbance resilience
            v_jit = self._rand_u(m) < 0.20
            v_reset[v_jit, 0] = (self._rand_u(int(v_jit.sum().item())) * 2.0 - 1.0) * 0.08
            v_reset[v_jit, 1] = (self._rand_u(int(v_jit.sum().item())) * 2.0 - 1.0) * 0.08

        if hasattr(self.world, "dr"):
            full_q = self.world.qpos.to(device=self.device, dtype=torch.float32).clone()
            full_v = self.world.qvel.to(device=self.device, dtype=torch.float32).clone()
            full_hot = self.hot_env.clone()
            full_q[idx] = q_reset
            full_v[idx] = v_reset
            full_hot[idx] = hot_flags
            self.world.reset(mask, qpos=full_q, qvel=full_v, hot=full_hot)
        else:
            full_q = self.world.qpos.to(device=self.device, dtype=torch.float32).clone()
            full_v = self.world.qvel.to(device=self.device, dtype=torch.float32).clone()
            full_q[idx] = q_reset
            full_v[idx] = v_reset
            self.world.reset(mask, qpos=full_q, qvel=full_v)

        self.prev_encoded[idx] = 0.0
        self.prev_targets[idx] = self.action_map.center.unsqueeze(0)
        self.prev_prev_targets[idx] = self.prev_targets[idx]
        if stagger_phase:
            self.phase[idx] = self._rand_u(m) * 2.0 * math.pi
        else:
            self.phase[idx] = 0.0

        q_after = self.world.qpos[idx].to(device=self.device, dtype=torch.float32)
        v_after = self.world.qvel[idx].to(device=self.device, dtype=torch.float32)
        frame0 = student_frame(q_after, v_after, self.prev_encoded[idx], self.qpos_adr, self.qvel_adr, self.neutral)
        self.history[idx] = frame0.unsqueeze(1).expand(-1, HISTORY, -1)
        self.prev_com_xy[idx] = self.world.torso_com[idx, :2].to(device=self.device, dtype=torch.float32)
        self.last_push_xy[idx] = 0.0
        self.last_tau_ar_max[idx] = 0.0
        self.last_leg_gain_min[idx] = 1.0
        self.filtered_vel[idx] = 0.0
        self.stance_ticks[idx] = 0
        self.air_ticks[idx] = 0
        self.prev_foot_contact[idx] = True
        self.cur_air_ticks[idx] = 0
        self.cur_stance_ticks[idx] = 0
        self.cur_clean_air_ticks[idx] = 0
        self.peak_clean_air_ticks[idx] = 0
        self.peak_swing_clear[idx] = 0.0
        self.last_stance_ticks[idx] = 0
        self.last_td_side[idx] = -1
        self.stately_step_ema[idx] = 0.0
        self.phase_lock_ema[idx] = 0.0

        # Sample initial segment command (stage 0 for hot-restart, random 11-bucket otherwise)
        init_buckets = torch.where(
            hot_restart,
            torch.full((m,), 2, device=self.device, dtype=torch.long),  # start hot-restart with fwd_040
            self._sample_bucket_ids(m),
        )
        init_len = torch.where(
            hot_restart,
            torch.full((m,), 150, device=self.device, dtype=torch.long),  # 3.0s initial hot walk
            torch.randint(150, 301, (m,), device=self.device, generator=self.rng),
        )
        self._fill_segment(idx, init_buckets, seg_len=init_len)

    def _advance_commands_and_pushes(self) -> Tensor | None:
        self.seg_steps += 1
        stand_pre = (self.command[:, STAND_MODE] > 0.5) & (self.seg_steps < 25)
        self.upper_time = torch.where(stand_pre, torch.zeros_like(self.upper_time), self.upper_time + POLICY_DT)

        # Set anchor once stand has actually settled (v < 0.035 m/s, fallback 1.2s) and re-latch after pushes
        is_stand = self.command[:, STAND_MODE] > 0.5
        after_push = is_stand & (self.push_start >= 0) & (self.seg_steps == self.push_start + 35)
        if bool(after_push.any()):
            self.anchor_set[after_push] = False
        vel_xy = self.filtered_vel[:, :2].norm(dim=-1)
        need_anchor = is_stand & (~self.anchor_set) & (((self.seg_steps >= 25) & (vel_xy < 0.035)) | (self.seg_steps >= 60))
        if bool(need_anchor.any()):
            com_xy = self.world.torso_com[:, :2].to(device=self.device, dtype=torch.float32)
            self.stop_anchor_xy[need_anchor] = com_xy[need_anchor]
            self.anchor_set[need_anchor] = True

        # Switch segments when seg_steps >= seg_len
        switch = self.seg_steps >= self.seg_len
        if bool(switch.any()):
            s_idx = torch.nonzero(switch, as_tuple=False).squeeze(-1)
            self.stance_ticks[s_idx] = 0
            self.air_ticks[s_idx] = 0
            self.last_td_side[s_idx] = -1
            hr = self.is_hot_restart[s_idx]
            if bool(hr.any()):
                hr_idx = s_idx[hr]
                self.hot_stage[hr_idx] = (self.hot_stage[hr_idx] + 1) % 4
                st = self.hot_stage[hr_idx]
                next_b = torch.zeros_like(st)
                next_len = torch.full_like(st, 200)
                st0 = st == 0
                st1 = st == 1
                st2 = st == 2
                st3 = st == 3
                if bool(st0.any()):
                    next_b[st0] = self._sample_bucket_ids(int(st0.sum().item()), hot_walk_only=True)
                    next_len[st0] = 150
                if bool(st1.any()):
                    next_b[st1] = 0
                    next_len[st1] = 300  # exact 6.0s hot_stop_6s
                if bool(st2.any()):
                    next_b[st2] = self._sample_bucket_ids(int(st2.sum().item()), hot_walk_only=True)
                    next_len[st2] = 300  # 6.0s hot restart walk
                if bool(st3.any()):
                    next_b[st3] = 0
                    next_len[st3] = 200  # 4.0s final stop
                self._fill_segment(hr_idx, next_b, seg_len=next_len)

            nhr_idx = s_idx[~hr]
            if nhr_idx.numel() > 0:
                self._fill_segment(nhr_idx, self._sample_bucket_ids(int(nhr_idx.numel())))

        # Update upper sine waves cleanly every step
        active_idx = torch.nonzero(self.upper_active, as_tuple=False).squeeze(-1)
        self._apply_upper_commands(active_idx)

        # Compute lateral push wrench (5 ticks = 100ms, lateral in body frame)
        push_active = (self.push_start >= 0) & (self.seg_steps >= self.push_start) & (self.seg_steps < self.push_start + 5)
        if not bool(push_active.any()):
            self.last_push_xy.zero_()
            return None
        qpos = self.world.qpos.to(device=self.device, dtype=torch.float32)
        yaw = _yaw_from_quat(qpos[:, 3:7])
        lateral = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=-1)
        mag = self.push_frac * self._masses * 9.81 * self.push_sign
        wrench = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        wrench[push_active, :2] = mag[push_active].unsqueeze(-1) * lateral[push_active]
        self.last_push_xy = wrench[:, :2].clone()
        return wrench

    def _compute_torques_and_power(self, targets: Tensor) -> tuple[Tensor, Tensor]:
        if self.has_fast_sensors:
            driver = self.world._world.groups[0].driver
            tau = driver.ctrl.index_select(0, self.world._world._to_public).to(device=self.device, dtype=torch.float32)
            leg_gain = self.world.leg_gain.min(dim=2).values.min(dim=1).values.to(device=self.device, dtype=torch.float32)
            return tau, leg_gain
        q_j = self.world.qpos[:, self.qpos_adr].to(device=self.device, dtype=torch.float32)
        qd_j = self.world.qvel[:, self.qvel_adr].to(device=self.device, dtype=torch.float32)
        tau = (self.kp * (targets - q_j) - self.kd * qd_j).clamp(-self._drive_limit, self._drive_limit)
        # Approximate thermal current clamp and power gain factor for CPU path
        therm = self.world.thermal.to(device=self.device, dtype=torch.float32)
        pos_power = torch.relu(tau * qd_j).sum(dim=-1)
        leg_gain = (750.0 / pos_power.clamp_min(750.0)).clamp(0.0, 1.0)
        leg_gain = torch.where(therm[:, 6:18].max(dim=1).values > 0.84, torch.minimum(leg_gain, torch.full_like(leg_gain, 0.8)), leg_gain)
        return tau, leg_gain

    @torch.no_grad()
    def step(self, raw: Tensor) -> tuple[TensorDict, TensorDict, Tensor, Tensor, Tensor, dict[str, float]]:
        obs_t = self._actor_obs()
        raw_t = torch.as_tensor(raw, device=self.device, dtype=torch.float32)
        targets = self.action_map.forward(raw_t, obs_t)

        wrench = self._advance_commands_and_pushes()
        if hasattr(self.world, "dr"):
            self.world.advance(targets, push_world=wrench)
        else:
            self.world.advance(targets, forces=wrench)

        qpos = self.world.qpos.to(device=self.device, dtype=torch.float32)
        qvel = self.world.qvel.to(device=self.device, dtype=torch.float32)
        com = self.world.torso_com.to(device=self.device, dtype=torch.float32)
        rot = self.world.torso_rot.to(device=self.device, dtype=torch.float32)
        foot_pos = self.world.foot_pos.to(device=self.device, dtype=torch.float32)
        therm = self.world.thermal.to(device=self.device, dtype=torch.float32)
        invalid = self.world.invalid.to(device=self.device, dtype=torch.bool)
        overflow = (
            self.world.overflow.to(device=self.device, dtype=torch.bool)
            if hasattr(self.world, "overflow")
            else torch.zeros_like(invalid)
        )

        tau, leg_gain_min = self._compute_torques_and_power(targets)
        tau_ar_max = torch.maximum(tau[:, 11].abs(), tau[:, 17].abs())
        self.last_tau_ar_max = tau_ar_max
        self.last_leg_gain_min = leg_gain_min

        q_j = qpos[:, self.qpos_adr]
        qd_j = qvel[:, self.qvel_adr]
        non_beak_q = q_j[:, self.non_beak_idx]
        non_beak_ex = torch.maximum(self.non_beak_lo - non_beak_q, non_beak_q - self.non_beak_hi).clamp_min(0.0).max(dim=1).values
        beak_hinge = qpos[:, BEAK_HINGE_QADR]
        beak_hinge_ex = (torch.relu(BEAK_HINGE_RANGE[0] - beak_hinge) + torch.relu(beak_hinge - BEAK_HINGE_RANGE[1]))
        beak_rotor_pos = torch.relu(q_j[:, 5] + 0.0005)

        if self.has_fast_sensors:
            foot_load = self.world.foot_load.to(device=self.device, dtype=torch.float32)  # (N, 4, 2)
            clearance = self.world.clearance.to(device=self.device, dtype=torch.float32)
            slip_speed = self.world.slip_speed.to(device=self.device, dtype=torch.float32)
            forbidden = self.world.forbidden.max(dim=1).values.to(device=self.device, dtype=torch.float32)
            self_pen = self.world.self_pen.min(dim=1).values.to(device=self.device, dtype=torch.float32)
            ankle_spd = self.world.ankle_speed.to(device=self.device, dtype=torch.float32)
        elif getattr(self.world, "exact_contact", None) is not None and getattr(self.world, "support_metrics", None) is not None:
            ec = self.world.exact_contact.to(device=self.device, dtype=torch.float32)
            sm = self.world.support_metrics.to(device=self.device, dtype=torch.float32)
            foot_load = ec[:, :, :, 1]
            clearance = ec[:, :, :, 2]
            slip_speed = ec[:, :, :, 6]
            forbidden = sm[:, 6]
            self_pen = sm[:, 7]
            ankle_spd = qd_j[:, [10, 11, 16, 17]].unsqueeze(1).expand(-1, 4, -1)
        else:
            foot_load = None
            clearance = None
            slip_speed = None
            forbidden = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            self_pen = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            ankle_spd = qd_j[:, [10, 11, 16, 17]].unsqueeze(1)

        # Planar body-frame velocity (EMA-smoothed) & yaw
        fwd = rot[:, :2, 0]
        fwd = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
        left = torch.stack((-fwd[:, 1], fwd[:, 0]), dim=-1)
        com_vel_xy = (com[:, :2] - self.prev_com_xy) / POLICY_DT
        self.prev_com_xy = com[:, :2].clone()
        vx_inst = (com_vel_xy * fwd).sum(dim=-1)
        vy_inst = (com_vel_xy * left).sum(dim=-1)
        wz_inst = qvel[:, 5]
        inst_vel = torch.stack((vx_inst, vy_inst, wz_inst), dim=-1)
        self.filtered_vel.lerp_(inst_vel, 0.25)
        vx_b, vy_b, wz_b = self.filtered_vel.unbind(dim=-1)
        v_xy_norm = torch.linalg.norm(com_vel_xy, dim=-1)

        cmd_vx = self.command[:, VX_CMD]
        cmd_vy = self.command[:, VY_CMD]
        cmd_wz = self.command[:, WZ_CMD]
        is_stand = self.command[:, STAND_MODE] > 0.5
        stop_settled = is_stand & self.anchor_set
        push_now = (self.push_start >= 0) & (self.seg_steps >= self.push_start) & (self.seg_steps < self.push_start + 35)

        # Integrate desired heading yaw smoothly on walk steps for zero-drift heading
        self.target_yaw = _wrap_angle(self.target_yaw + torch.where(is_stand, 0.0, cmd_wz * POLICY_DT))
        cur_yaw = _yaw_from_quat(qpos[:, 3:7])
        yaw_err = _wrap_angle(cur_yaw - self.target_yaw)
        big_yaw = yaw_err.abs() > 0.8
        self.target_yaw = torch.where(big_yaw, cur_yaw, self.target_yaw)
        yaw_err = torch.where(big_yaw, 0.0, yaw_err)

        # Upright & CoM height
        up = rot[:, 2, 2]
        rel_com_z = com[:, 2] - foot_pos[:, :, 2].mean(dim=1)
        flat_z_err = qpos[:, 2] - float(self.stand_qpos[2])
        up_gate = ((up - 0.78) / 0.22).clamp(0.0, 1.0) * ((rel_com_z - 0.230) / 0.060).clamp(0.0, 1.0)
        motion_gate = torch.maximum(v_xy_norm / 0.08, wz_b.abs() / 0.18).clamp(0.0, 1.0) * up_gate

        # --- CONTACTS & GAIT TIMING ---
        clock = self._clock_tensor()
        clock_sin = clock[:, 0]
        clock_cos = clock[:, 1]
        if foot_load is not None:
            mean_load = foot_load.mean(dim=1)  # [left, right]
            torso_pitch = torch.asin(torch.clamp(-rot[:, 2, 0], -1.0, 1.0))
            left_foot_pitch = torso_pitch + q_j[:, 14] + q_j[:, 15] + q_j[:, 16]
            right_foot_pitch = torso_pitch - (q_j[:, 8] + q_j[:, 9] + q_j[:, 10])
            left_stance_fp = torch.relu(left_foot_pitch.abs() - 0.06) * (mean_load[:, 0] > 35.0).float()
            right_stance_fp = torch.relu(right_foot_pitch.abs() - 0.06) * (mean_load[:, 1] > 35.0).float()
            stance_pitch_cost = 8.0 * (left_stance_fp.square() + right_stance_fp.square()) * (~is_stand).float()
            mean_clear = clearance.mean(dim=1).clamp(0.0, 0.05)
            loaded = foot_load > 5.0  # (N, 4, 2)
            leg_loaded = loaded.all(dim=1)  # (N, 2)
            firm_loaded = (foot_load > 28.0).all(dim=1)  # (N, 2) >17% BW firmly planted before swing unload
            leg_air = (~loaded).all(dim=1) & (mean_clear > 0.004)
            self.stance_ticks = torch.where(leg_loaded, self.stance_ticks + 1, 0)
            self.air_ticks = torch.where(leg_air, self.air_ticks + 1, 0)

            foot_contact = mean_load > 15.0
            touchdown = foot_contact & (~self.prev_foot_contact)
            liftoff = (~foot_contact) & self.prev_foot_contact
            self.last_stance_ticks = torch.where(liftoff, self.cur_stance_ticks, self.last_stance_ticks)

            td_l = touchdown[:, 0] & (~touchdown[:, 1])
            td_r = touchdown[:, 1] & (~touchdown[:, 0])
            cos_ok_l = clock_cos < 0.25
            cos_ok_r = clock_cos > -0.25
            alt_td_l = td_l & (self.last_td_side != 0) & (~is_stand) & cos_ok_l
            alt_td_r = td_r & (self.last_td_side != 1) & (~is_stand) & cos_ok_r
            air_q = (
                ((self.cur_air_ticks.float() - 3.0) / 11.0).clamp(0.0, 1.0)
                * (1.0 - ((self.cur_air_ticks.float() - 26.0) / 8.0).clamp(0.0, 1.0))
            )
            clr_q = (self.peak_swing_clear / 0.024).clamp(0.0, 1.0)
            stance_q = ((self.last_stance_ticks.float() - 4.0) / 14.0).clamp(0.0, 1.0)
            step_q_pair = air_q * clr_q * stance_q
            step_q_l = torch.where(
                alt_td_l,
                step_q_pair[:, 0] * (0.35 + 0.65 * (-clock_cos).clamp(0.0, 1.0)),
                torch.zeros_like(clock_sin),
            )
            step_q_r = torch.where(
                alt_td_r,
                step_q_pair[:, 1] * (0.35 + 0.65 * clock_cos.clamp(0.0, 1.0)),
                torch.zeros_like(clock_sin),
            )
            step_q = torch.maximum(step_q_l, step_q_r)
            valid_step_l = alt_td_l
            alt_td = alt_td_l | alt_td_r
            same_td = (
                ((touchdown[:, 0] & (self.last_td_side == 0)) | (touchdown[:, 1] & (self.last_td_side == 1)))
                & (~is_stand)
                & (self.seg_steps >= 10)
            )
            wrong_half_td = ((td_l & (~cos_ok_l)) | (td_r & (~cos_ok_r))) & (~is_stand) & (self.seg_steps >= 10)

            short_l = touchdown[:, 0] & ((self.cur_air_ticks[:, 0] < 10) | (self.peak_clean_air_ticks[:, 0] < 6))
            short_r = touchdown[:, 1] & ((self.cur_air_ticks[:, 1] < 10) | (self.peak_clean_air_ticks[:, 1] < 6))
            chatter_td = (short_l | short_r | same_td | wrong_half_td) & (~is_stand) & (self.seg_steps >= 10)
            short_sev_l = torch.where(
                short_l, ((11.0 - self.cur_air_ticks[:, 0].float()) / 10.0).clamp(0.30, 1.0), 0.0
            )
            short_sev_r = torch.where(
                short_r, ((11.0 - self.cur_air_ticks[:, 1].float()) / 10.0).clamp(0.30, 1.0), 0.0
            )
            chatter_sev = torch.where(
                chatter_td,
                torch.maximum(
                    torch.maximum(short_sev_l, short_sev_r),
                    torch.where(same_td | wrong_half_td, 1.5, 0.0),
                ),
                torch.zeros_like(clock_sin),
            )

            self.last_td_side = torch.where(
                td_l & (~is_stand),
                torch.zeros_like(self.last_td_side),
                torch.where(td_r & (~is_stand), torch.ones_like(self.last_td_side), self.last_td_side),
            )
            stance_timeout = (~is_stand) & (self.seg_steps >= 36) & (self.cur_stance_ticks.min(dim=1).values > 34)
            self.stately_step_ema = torch.where(
                alt_td,
                0.72 * self.stately_step_ema + 0.28 * step_q,
                torch.where(
                    chatter_td,
                    0.75 * self.stately_step_ema,
                    torch.where(stance_timeout, 0.94 * self.stately_step_ema, self.stately_step_ema),
                ),
            )

            clean_air_now = (mean_load < 6.0) & (mean_clear > 0.008)
            self.cur_stance_ticks = torch.where(foot_contact, self.cur_stance_ticks + 1, 0)
            self.cur_air_ticks = torch.where(~foot_contact, self.cur_air_ticks + 1, 0)
            self.cur_clean_air_ticks = torch.where((~foot_contact) & clean_air_now, self.cur_clean_air_ticks + 1, 0)
            self.peak_clean_air_ticks = torch.where(
                ~foot_contact,
                torch.maximum(self.peak_clean_air_ticks, self.cur_clean_air_ticks),
                0,
            )
            self.peak_swing_clear = torch.where(
                ~foot_contact,
                torch.maximum(self.peak_swing_clear, mean_clear),
                0.0,
            )
            self.prev_foot_contact = foot_contact

            w_l_swing = ((clock_sin - 0.28) / 0.22).clamp(0.0, 1.0)
            w_r_swing = ((-clock_sin - 0.28) / 0.22).clamp(0.0, 1.0)
            w_ds = (1.0 - w_l_swing - w_r_swing).clamp(0.0, 1.0)

            l_stance_q = (mean_load[:, 0] / 38.0).clamp(0.0, 1.0)
            r_stance_q = (mean_load[:, 1] / 38.0).clamp(0.0, 1.0)
            l_unload_q = (1.0 - mean_load[:, 0] / 12.0).clamp(0.0, 1.0)
            r_unload_q = (1.0 - mean_load[:, 1] / 12.0).clamp(0.0, 1.0)
            l_clr_q = (mean_clear[:, 0] / 0.025).clamp(0.0, 1.0)
            r_clr_q = (mean_clear[:, 1] / 0.025).clamp(0.0, 1.0)

            bad_l_swing = torch.maximum(
                (1.0 - mean_load[:, 1] / 35.0).clamp(0.0, 1.0),
                ((mean_load[:, 0] - 8.0) / 28.0).clamp(0.0, 1.0),
            )
            bad_r_swing = torch.maximum(
                (1.0 - mean_load[:, 0] / 35.0).clamp(0.0, 1.0),
                ((mean_load[:, 1] - 8.0) / 28.0).clamp(0.0, 1.0),
            )
            seg_ramp = (self.seg_steps.float() / 10.0).clamp(0.0, 1.0)
            wrong_phase_err = (w_l_swing * bad_l_swing + w_r_swing * bad_r_swing) * seg_ramp

            bilateral = leg_loaded.all(dim=1)
            min_sub_max_load = foot_load.max(dim=2).values.min(dim=1).values
            min_sub_total_load = (foot_load[:, :, 0] + foot_load[:, :, 1]).min(dim=1).values
            min_both_load = foot_load.min(dim=2).values.min(dim=1).values
            flight_sub = (foot_load <= 10.0).all(dim=2)  # (N, 4) bilateral flight w/ 9.5 N cushion above 0.5 N
            flight_flag = (min_sub_max_load <= 10.0).float()

            phase_swing_left = clock_sin > 0.0
            phase_lock_q = (
                w_l_swing * r_stance_q * l_unload_q * (0.30 + 0.70 * (mean_clear[:, 0] / 0.010).clamp(0.0, 1.0))
                + w_r_swing * l_stance_q * r_unload_q * (0.30 + 0.70 * (mean_clear[:, 1] / 0.010).clamp(0.0, 1.0))
                + w_ds * (min_both_load / 30.0).clamp(0.0, 1.0) * motion_gate
            )
            self.phase_lock_ema = torch.where(
                ~is_stand,
                0.98 * self.phase_lock_ema + 0.02 * phase_lock_q,
                self.phase_lock_ema,
            )
            swing_unload_q = (
                w_l_swing * r_stance_q * l_unload_q * (0.40 + 0.60 * l_clr_q)
                + w_r_swing * l_stance_q * r_unload_q * (0.40 + 0.60 * r_clr_q)
            )
            swing_or_ds_q = (
                w_l_swing * r_stance_q * l_unload_q
                + w_r_swing * l_stance_q * r_unload_q
                + w_ds * (min_both_load / 35.0).clamp(0.0, 1.0)
            )
            target_clear = 0.030 * ((clock_sin.abs() - 0.30) / 0.70).clamp(0.0, 1.0)
            swing_side_clear = torch.where(phase_swing_left, mean_clear[:, 0], mean_clear[:, 1])
            swing_side_load = torch.where(phase_swing_left, mean_load[:, 0], mean_load[:, 1])
            stance_side_load = torch.where(phase_swing_left, mean_load[:, 1], mean_load[:, 0])
            stance_firm = torch.where(phase_swing_left, firm_loaded[:, 1], firm_loaded[:, 0])
            swing_clear_q = (
                (swing_side_clear / target_clear.clamp_min(0.010)).clamp(0.0, 1.0)
                * stance_firm.float()
                * (clock_sin.abs() > 0.30).float()
            )
            swing_knee_abs = torch.where(phase_swing_left, (-q_j[:, 15]).clamp_min(0.0), q_j[:, 9].clamp_min(0.0))
            swing_leg_unloaded = (
                (1.0 - swing_side_load / 18.0).clamp(0.0, 1.0)
                * (stance_side_load / 35.0).clamp(0.0, 1.0)
                * (clock_sin.abs() > 0.28).float()
            )
            swing_knee_bonus = swing_leg_unloaded * ((swing_knee_abs - 0.25) / 0.40).clamp(0.0, 1.0)
            ds_bridge = w_ds * (min_both_load / 35.0).clamp(0.0, 1.0)
            mean_slip = (slip_speed.mean(dim=1) * mean_load.clamp_min(0.0)).sum(dim=-1) / mean_load.sum(dim=-1).clamp_min(1.0)
        else:
            bilateral = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
            min_sub_max_load = torch.full((self.num_envs,), 50.0, device=self.device, dtype=torch.float32)
            min_sub_total_load = torch.full((self.num_envs,), 160.0, device=self.device, dtype=torch.float32)
            min_both_load = torch.full((self.num_envs,), 50.0, device=self.device, dtype=torch.float32)
            flight_sub = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.bool)
            flight_flag = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            valid_step_l = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            step_q = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            chatter_td = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            chatter_sev = torch.zeros_like(clock_sin)
            dz_feet = foot_pos[:, 0, 2] - foot_pos[:, 1, 2]
            swing_unload_q = torch.where(
                clock_sin > 0.28,
                (dz_feet > 0.004).float(),
                torch.where(clock_sin < -0.28, (dz_feet < -0.004).float(), torch.zeros_like(clock_sin)),
            )
            swing_or_ds_q = torch.where(clock_sin.abs() > 0.28, swing_unload_q, torch.ones_like(clock_sin))
            swing_clear_q = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            swing_knee_bonus = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            ds_bridge = (clock_sin.abs() <= 0.28).float()
            wrong_phase_err = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            self.phase_lock_ema = torch.where(
                ~is_stand,
                0.98 * self.phase_lock_ema + 0.02 * swing_or_ds_q,
                self.phase_lock_ema,
            )
            stance_pitch_cost = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            mean_slip = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # --- REWARD (positive-dominant bounded stately 0.95 Hz: Fall -10 << Freeze +0.39 < Shuffle +0.75 <<< Stately +4.80) ---
        hw_w = 0.15 + 0.85 * min(1.0, max(0.0, self.progress))
        gait_ramp = min(1.0, 0.35 + 0.65 * min(1.0, max(0.0, self.progress) / 0.20))
        cadence_gate = 0.45 * self.stately_step_ema + 0.55 * self.phase_lock_ema
        vel_mult = 1.0 - 0.72 * gait_ramp * (1.0 - cadence_gate)
        base_alive = torch.where(is_stand, 0.65 * up_gate, 0.25 * up_gate)

        neck_err = (q_j[:, :5] - self.command[:, UPPER_CMD_START : UPPER_CMD_START + 5]) / self.upper_amp[:5]
        neck_mse = neck_err.square().mean(dim=-1)
        upper_rew = (0.35 * torch.exp(-neck_mse / 0.08) + 0.15 * torch.exp(-neck_mse / 0.30)) - 0.18 * neck_mse.clamp_max(2.0)

        # 1. Omni velocity tracking & stately 0.95 Hz cadence/stride shaping
        cmd_xy = torch.stack((cmd_vx, cmd_vy), dim=-1)
        cmd_xy_norm = torch.linalg.norm(cmd_xy, dim=-1)
        vel_xy = torch.stack((vx_b, vy_b), dim=-1)
        dir_xy = cmd_xy / cmd_xy_norm.clamp_min(1e-3).unsqueeze(-1)
        along = (vel_xy * dir_xy).sum(dim=-1)

        xy_on = cmd_xy_norm > 0.01
        yaw_on = cmd_wz.abs() > 0.01
        r_raw = along / cmd_xy_norm.clamp_min(0.10)
        linear_ratio = torch.clamp(1.0 - (r_raw - 1.0).abs(), min=-0.7, max=1.0)
        yaw_raw = (wz_b * cmd_wz.sign()) / cmd_wz.abs().clamp_min(0.12)
        yaw_ratio = torch.clamp(1.0 - (yaw_raw - 1.0).abs(), min=-0.7, max=1.0)

        linear_std = 0.085 - 0.03 * self.progress
        angular_std = 0.30 - 0.10 * self.progress
        eff_ang_std = torch.where(
            yaw_on,
            torch.full_like(cmd_wz, float(angular_std)),
            torch.full_like(cmd_wz, 0.025),
        )
        lin_err_sq = (vel_xy - cmd_xy).square().sum(dim=-1)
        yaw_err_sq = (wz_b - cmd_wz).square()

        trans_fit = torch.where(xy_on, linear_ratio.clamp_min(0.0), torch.ones_like(linear_ratio))
        turn_fit = torch.where(yaw_on, yaw_ratio.clamp_min(0.0), torch.ones_like(yaw_ratio))
        walk_fit = torch.minimum(trans_fit, turn_fit)

        straight_walk = xy_on & (~yaw_on)
        in_place_turn = (~xy_on) & yaw_on
        orth_vel = -vel_xy[:, 0] * dir_xy[:, 1] + vel_xy[:, 1] * dir_xy[:, 0]
        yaw_align_scale = torch.where(
            straight_walk,
            torch.full_like(yaw_err, 0.035),
            torch.full_like(yaw_err, 0.35),
        )
        yaw_align = torch.exp(-(yaw_err / yaw_align_scale) ** 2)

        vel_prog = 1.15 * linear_ratio.clamp(-0.3, 1.0) * xy_on.float() + 0.85 * yaw_ratio.clamp(-0.3, 1.0) * yaw_on.float()
        vel_kern_wide = (
            0.65 * (torch.exp(-lin_err_sq / (0.28 ** 2)) - torch.exp(-(cmd_xy_norm.square()) / (0.28 ** 2))).clamp_min(0.0) * xy_on.float()
            + 0.45 * (torch.exp(-yaw_err_sq / (0.55 ** 2)) - torch.exp(-(cmd_wz.square()) / (0.55 ** 2))).clamp_min(0.0) * yaw_on.float()
        )
        vel_kern_sharp = (
            0.50 * (torch.exp(-lin_err_sq / (linear_std ** 2)) - torch.exp(-(cmd_xy_norm.square()) / (linear_std ** 2))).clamp_min(0.0) * xy_on.float()
            + 0.30 * (torch.exp(-yaw_err_sq / eff_ang_std.square()) - torch.exp(-(cmd_wz.square()) / eff_ang_std.square())).clamp_min(0.0) * yaw_on.float()
        )
        heading_bonus = 0.25 * yaw_align * walk_fit
        track_pen = (
            0.18 * (yaw_err / 0.06).square().clamp_max(2.0) * straight_walk.float()
            + 0.15 * (orth_vel / 0.05).square().clamp_max(2.0) * straight_walk.float()
            + 0.25 * (lin_err_sq / (0.045 ** 2)).clamp_max(2.0) * in_place_turn.float()
        )
        stately_vel_bonus = 1.85 * vel_kern_sharp * (0.10 + 0.90 * cadence_gate) * (0.25 + 0.75 * swing_or_ds_q)

        dir_world_xy = dir_xy[:, 0:1] * fwd + dir_xy[:, 1:2] * left
        neutral_offset_world = torch.where((clock_sin > 0.0).unsqueeze(-1), 0.28 * left, -0.28 * left)
        foot_delta_world = (
            torch.where(
                (clock_sin > 0.0).unsqueeze(-1),
                foot_pos[:, 0, :2] - foot_pos[:, 1, :2],
                foot_pos[:, 1, :2] - foot_pos[:, 0, :2],
            )
            - neutral_offset_world
        )
        lead = (foot_delta_world * dir_world_xy).sum(dim=-1)
        target_lead = (cmd_xy_norm / (2.0 * max(self.phase_hz, 0.2))).clamp(0.08, 0.24)
        lead_window = (
            (clock_sin * clock_cos < 0.0)
            & (clock_sin.abs() > 0.25)
            & (clock_sin.abs() < 0.80)
            & xy_on
            & (~is_stand)
        )
        lead_bonus = torch.where(
            lead_window,
            torch.exp(-((lead - target_lead) / 0.07) ** 2),
            torch.zeros_like(lead),
        )
        phase_gait_bonus = (
            (1.10 * swing_unload_q + 0.75 * swing_clear_q + 0.25 * swing_knee_bonus + 0.65 * lead_bonus) * up_gate
            + (0.30 * ds_bridge * motion_gate * up_gate)
        )

        td_neutral_world = torch.where(valid_step_l.unsqueeze(-1), 0.28 * left, -0.28 * left)
        td_delta_world = (
            torch.where(
                valid_step_l.unsqueeze(-1),
                foot_pos[:, 0, :2] - foot_pos[:, 1, :2],
                foot_pos[:, 1, :2] - foot_pos[:, 0, :2],
            )
            - td_neutral_world
        )
        td_lead = (td_delta_world * dir_world_xy).sum(dim=-1)
        td_lead_factor = torch.where(
            xy_on,
            0.50 + 0.50 * torch.exp(-((td_lead - target_lead) / 0.08) ** 2),
            torch.ones_like(td_lead),
        )
        step_event_bonus = 3.00 * step_q * walk_fit * td_lead_factor
        chatter_cost = gait_ramp * 1.40 * chatter_sev
        wrong_phase_cost = gait_ramp * 1.60 * wrong_phase_err
        stall_pen = 0.35 * ((self.seg_steps >= 30) & (self.stance_ticks > 28).all(dim=1) & (xy_on | yaw_on) & (~is_stand)).float()
        walk_h_pen = 0.45 * ((0.292 - rel_com_z) / 0.030).clamp(0.0, 1.5).square()

        move_reward = (
            vel_mult * (vel_prog + vel_kern_wide + vel_kern_sharp + heading_bonus)
            + stately_vel_bonus
            + phase_gait_bonus
            + step_event_bonus
            - track_pen
            - stall_pen
            - chatter_cost
            - wrong_phase_cost
            - walk_h_pen
        ) * (xy_on | yaw_on).float()

        # 2. Stand stillness + upright posture + full height + bounded transient braking
        anchor_dist = torch.linalg.norm(com[:, :2] - self.stop_anchor_xy, dim=-1)
        stand_settled_ok = stop_settled & (~push_now)
        sin_tilt = (rot[:, 2, 0].square() + rot[:, 2, 1].square()).clamp_min(0.0).sqrt()
        stand_pos = (
            0.50 * bilateral.float() * torch.exp(-(v_xy_norm / 0.03) ** 2)
            + 0.25 * torch.exp(-(wz_b / 0.10) ** 2)
            + 0.45 * torch.exp(-((rel_com_z - TARGET_STAND_COM_REL_Z) / 0.006) ** 2)
            + 0.45 * torch.exp(-(sin_tilt / 0.035) ** 2)
            + 0.55 * stand_settled_ok.float() * bilateral.float() * torch.exp(-(anchor_dist / 0.006) ** 2)
        )
        stand_pen = torch.where(
            stand_settled_ok,
            0.55 * (anchor_dist / 0.010).clamp(0.0, 2.0)
            + 0.35 * ((v_xy_norm - 0.002) / 0.020).clamp(0.0, 1.5)
            + 2.50 * sin_tilt.clamp(0.0, 0.35)
            + hw_w * 0.45 * (1.0 - min_both_load / 45.0).clamp(0.0, 1.0)
            + hw_w * 0.45 * ((0.3215 - rel_com_z) / 0.015).clamp(0.0, 1.5),
            0.25 * (v_xy_norm / 0.25).clamp(0.0, 1.5) + 1.00 * sin_tilt.clamp(0.0, 0.35),
        )
        stand_reward = stand_pos - stand_pen

        # 3. Bounded hardware, flight, knee hyperextension guard, and safety penalties
        beak_cmd = self.command[:, BEAK_COMMAND]
        beak_pen = (
            torch.where(
                beak_cmd != 0.0,
                6.0 * targets[:, 5].abs() + 0.5 * ((0.40 - raw_t[:, 5]).clamp(0.0, 1.4) / 1.4),
                torch.zeros_like(beak_cmd),
            )
            + 4.0 * beak_hinge_ex
            + 3.0 * beak_rotor_pos
            + 0.015 * qd_j[:, 5].square()
        ).clamp(0.0, 0.50)

        flight_pen = hw_w * (2.50 * flight_sub.float().mean(dim=-1) + 0.80 * (min_sub_max_load <= 10.0).float())
        if foot_load is not None:
            walk_near_flight = torch.where(
                is_stand,
                torch.zeros_like(min_sub_max_load),
                hw_w
                * (
                    0.85 * ((50.0 - min_sub_max_load) / 50.0).clamp(0.0, 1.0).square()
                    + 0.30 * ((140.0 - min_sub_total_load) / 140.0).clamp(0.0, 1.0).square()
                ),
            )
        else:
            walk_near_flight = torch.zeros_like(up)

        q_knee_abs = torch.stack((q_j[:, 9].clamp_min(0.0), (-q_j[:, 15]).clamp_min(0.0)), dim=-1)
        tgt_knee_abs = torch.stack((targets[:, 9].clamp_min(0.0), (-targets[:, 15]).clamp_min(0.0)), dim=-1)
        knee_guard_pen = hw_w * (
            0.50 * ((0.06 - q_knee_abs) / 0.06).clamp(0.0, 1.0).sum(dim=-1)
            + 0.35 * ((0.08 - tgt_knee_abs) / 0.08).clamp(0.0, 1.0).sum(dim=-1)
        )

        tau_ar_over = torch.relu(tau_ar_max - ANKLE_ROLL_TORQUE_LIMIT)
        leg_therm_max = therm[:, 6:18].max(dim=1).values
        therm_over = torch.relu(leg_therm_max - THERMAL_PENALTY_LIMIT) / 0.20
        power_lim = torch.relu(1.0 - leg_gain_min) / 0.25

        d1_leg = (targets[:, self.leg_idx] - self.prev_targets[:, self.leg_idx]).square().mean(dim=-1)
        d2_leg = (targets[:, self.leg_idx] - 2.0 * self.prev_targets[:, self.leg_idx] + self.prev_prev_targets[:, self.leg_idx]).square().mean(dim=-1)
        smooth_pen = (0.04 * d1_leg + 0.04 * d2_leg).clamp(0.0, 0.25)
        slip_pen = (0.80 * torch.relu(mean_slip - 0.012)).clamp(0.0, 0.25)
        stance_pitch_pen = (0.25 * stance_pitch_cost).clamp(0.0, 0.25)

        soft_ex = (
            torch.relu((self.non_beak_lo + 0.042) - non_beak_q)
            + torch.relu(non_beak_q - (self.non_beak_hi - 0.042))
        ).max(dim=1).values
        ar_ex = ((q_j[:, [11, 17]].abs() - 0.25).clamp_min(0.0).sum(dim=-1) / 0.15).clamp(0.0, 2.0)
        hy_ex = (((q_j[:, 6] - 0.165).clamp_min(0.0) + ((-0.165) - q_j[:, 12]).clamp_min(0.0)) / 0.10).clamp(0.0, 2.0)
        foot_xy_dist = torch.linalg.norm(foot_pos[:, 0, :2] - foot_pos[:, 1, :2], dim=-1)
        foot_sep_target = torch.where(self.command[:, VY_CMD].abs() > 0.10, 0.132, 0.144)
        foot_sep_margin = torch.relu(foot_sep_target - foot_xy_dist) / 0.144

        safety_hw_pen = (
            1.50 * (non_beak_ex / 0.005).clamp(0.0, 2.0)
            + hw_w
            * (
                0.60 * (soft_ex / 0.042).clamp(0.0, 1.5)
                + 0.45 * ar_ex
                + 0.55 * hy_ex
                + 0.35 * tau_ar_over.clamp(0.0, 2.0)
                + 0.80 * therm_over.clamp(0.0, 2.0)
                + 0.80 * power_lim.clamp(0.0, 2.0)
                + 0.35 * foot_sep_margin.clamp(0.0, 1.5)
            )
            + 1.20 * (forbidden > 0.5).float()
            + 1.20 * (self_pen < -1e-6).float()
        )
        total_pen = flight_pen + walk_near_flight + knee_guard_pen + safety_hw_pen + slip_pen + smooth_pen + beak_pen + stance_pitch_pen

        # Step counters & termination
        self.step_count += 1
        timeout = self.step_count >= self.max_steps
        fallen = (up < 0.55) | (rel_com_z < 0.18) | invalid | overflow
        nb_term_thresh = 0.050 - 0.045 * min(1.0, max(0.0, self.progress) / 0.20)
        severe_safety = (non_beak_ex > nb_term_thresh) | (forbidden > 20.0) | (self_pen < -0.005)
        terminated = fallen | severe_safety
        done = terminated | timeout

        healthy_reward = torch.where(is_stand, stand_reward, move_reward) + base_alive + upper_rew - total_pen
        reward = torch.where(terminated & (~timeout), torch.full_like(healthy_reward, -10.0), healthy_reward)

        # Advance history, previous targets, and clock for continuing envs
        self.prev_prev_targets = self.prev_targets.clone()
        self.prev_targets = targets.clone()
        self.prev_encoded = self.action_map.position.encode(targets)
        if self.phase_hz > 0.0:
            self.phase = torch.remainder(self.phase + (2.0 * math.pi * self.phase_hz * POLICY_DT), 2.0 * math.pi)
        frame_next = student_frame(qpos, qvel, self.prev_encoded, self.qpos_adr, self.qvel_adr, self.neutral)
        self.history = torch.cat((self.history[:, 1:], frame_next.unsqueeze(1)), dim=1)

        # Capture terminal_obs BEFORE resetting terminated/timed-out envs
        terminal_obs = self.observe()

        # Compute clean stats before reset; return per-env sums because run_ppo_loop divides _mean keys by num_envs * horizon.
        walk_prog = torch.where(is_stand, torch.exp(-(v_xy_norm / 0.05) ** 2), walk_fit)
        stand_h_err_mm = (rel_com_z - 0.3297).abs() * 1000.0
        stand_h_sum = (
            float(stand_h_err_mm[is_stand].mean().item()) * self.num_envs if bool(is_stand.any()) else 0.0
        )
        upper_rms_sum = (
            float(torch.sqrt(neck_mse[self.upper_active].clamp_min(0.0)).mean().item()) * self.num_envs
            if bool(self.upper_active.any())
            else 0.0
        )
        finished = terminated | timeout
        ep_len_val = (
            float(self.step_count[finished].float().mean().item())
            if bool(finished.any())
            else float(self.step_count.float().mean().item())
        )
        stats = {
            "walk_progress_mean": walk_prog,
            "stand_height_abs_mm_mean": stand_h_sum,
            "ankle_roll_torque_max_mean": tau_ar_max,
            "leg_thermal_max_mean": leg_therm_max,
            "leg_gain_min_mean": leg_gain_min,
            "upper_rms_norm_mean": upper_rms_sum,
            "beak_hinge_excess_mean": beak_hinge_ex,
            "flight_frac_mean": flight_flag,
            "non_beak_rom_excess_mean": non_beak_ex,
            "episode_len_mean": ep_len_val * float(self.num_envs),
            "fall_rate_mean": (terminated & (~timeout)).float(),
            "stately_step_ema_mean": self.stately_step_ema,
            "phase_lock_ema_mean": self.phase_lock_ema,
            "valid_steps_per_tick_mean": step_q,
            "chatter_td_per_tick_mean": chatter_td.float(),
        }

        if bool(finished.any()):
            self.reset(finished)

        obs_next = self.observe()
        return obs_next, terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        return {
            "world": self.world.snapshot(),
            "progress": self.progress,
            "rng": self.rng.get_state().cpu().clone(),
            "np_rng": self._np_rng.bit_generator.state,
            "history": self.history.detach().cpu().clone(),
            "prev_encoded": self.prev_encoded.detach().cpu().clone(),
            "prev_targets": self.prev_targets.detach().cpu().clone(),
            "prev_prev_targets": self.prev_prev_targets.detach().cpu().clone(),
            "phase": self.phase.detach().cpu().clone(),
            "step_count": self.step_count.detach().cpu().clone(),
            "max_steps": self.max_steps.detach().cpu().clone(),
            "command": self.command.detach().cpu().clone(),
            "bucket_id": self.bucket_id.detach().cpu().clone(),
            "is_hot_restart": self.is_hot_restart.detach().cpu().clone(),
            "hot_stage": self.hot_stage.detach().cpu().clone(),
            "seg_steps": self.seg_steps.detach().cpu().clone(),
            "seg_len": self.seg_len.detach().cpu().clone(),
            "upper_active": self.upper_active.detach().cpu().clone(),
            "upper_sync": self.upper_sync.detach().cpu().clone(),
            "upper_freq": self.upper_freq.detach().cpu().clone(),
            "upper_phase": self.upper_phase.detach().cpu().clone(),
            "upper_time": self.upper_time.detach().cpu().clone(),
            "target_yaw": self.target_yaw.detach().cpu().clone(),
            "stop_anchor_xy": self.stop_anchor_xy.detach().cpu().clone(),
            "anchor_set": self.anchor_set.detach().cpu().clone(),
            "prev_com_xy": self.prev_com_xy.detach().cpu().clone(),
            "hot_env": self.hot_env.detach().cpu().clone(),
            "push_start": self.push_start.detach().cpu().clone(),
            "push_sign": self.push_sign.detach().cpu().clone(),
            "push_frac": self.push_frac.detach().cpu().clone(),
            "last_push_xy": self.last_push_xy.detach().cpu().clone(),
            "last_tau_ar_max": self.last_tau_ar_max.detach().cpu().clone(),
            "last_leg_gain_min": self.last_leg_gain_min.detach().cpu().clone(),
            "filtered_vel": self.filtered_vel.detach().cpu().clone(),
            "stance_ticks": self.stance_ticks.detach().cpu().clone(),
            "air_ticks": self.air_ticks.detach().cpu().clone(),
            "prev_foot_contact": self.prev_foot_contact.detach().cpu().clone(),
            "cur_air_ticks": self.cur_air_ticks.detach().cpu().clone(),
            "cur_stance_ticks": self.cur_stance_ticks.detach().cpu().clone(),
            "cur_clean_air_ticks": self.cur_clean_air_ticks.detach().cpu().clone(),
            "peak_clean_air_ticks": self.peak_clean_air_ticks.detach().cpu().clone(),
            "peak_swing_clear": self.peak_swing_clear.detach().cpu().clone(),
            "last_stance_ticks": self.last_stance_ticks.detach().cpu().clone(),
            "last_td_side": self.last_td_side.detach().cpu().clone(),
            "stately_step_ema": self.stately_step_ema.detach().cpu().clone(),
            "phase_lock_ema": self.phase_lock_ema.detach().cpu().clone(),
            "upper_beak_probe": self.upper_beak_probe.detach().cpu().clone(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.world.restore(state["world"])
        self.progress = float(state.get("progress", 1.0))
        rng_state = state["rng"]
        self.rng.set_state(rng_state.to(device="cpu", dtype=torch.uint8).clone())
        if "np_rng" in state:
            self._np_rng.bit_generator.state = state["np_rng"]
        for attr in (
            "history",
            "prev_encoded",
            "prev_targets",
            "prev_prev_targets",
            "phase",
            "step_count",
            "max_steps",
            "command",
            "bucket_id",
            "is_hot_restart",
            "hot_stage",
            "seg_steps",
            "seg_len",
            "upper_active",
            "upper_sync",
            "upper_freq",
            "upper_phase",
            "upper_time",
            "target_yaw",
            "stop_anchor_xy",
            "anchor_set",
            "prev_com_xy",
            "hot_env",
            "push_start",
            "push_sign",
            "push_frac",
            "last_push_xy",
            "last_tau_ar_max",
            "last_leg_gain_min",
            "filtered_vel",
            "stance_ticks",
            "air_ticks",
            "prev_foot_contact",
            "cur_air_ticks",
            "cur_stance_ticks",
            "cur_clean_air_ticks",
            "peak_clean_air_ticks",
            "peak_swing_clear",
            "last_stance_ticks",
            "last_td_side",
            "stately_step_ema",
            "phase_lock_ema",
            "upper_beak_probe",
        ):
            if attr in state:
                setattr(self, attr, state[attr].to(device=self.device).clone())
