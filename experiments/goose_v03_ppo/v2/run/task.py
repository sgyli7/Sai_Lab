"""True dynamic bird-leg running task for Goose V0.3R3 280 (V2 266 -> 18 ABI)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from ...direct_locomotion import preserve_footprint, resting_center
from ...plant import PHYSICS_DT, POLICY_DT, SUBSTEPS, contract
from ...policy import BEAK_AXIS, COMMAND_DIM, COMMAND_NAMES, FRAME_DIM, HISTORY, N_JOINTS, body_vector, student_frame
from ..common.abi import UnifiedTargets, make_v2_observation

CMD = {name: idx for idx, name in enumerate(COMMAND_NAMES)}
VELOCITY_SLICE = slice(CMD["body_vx"], CMD["body_yaw_rate"] + 1)
EMA_ALPHA = -math.expm1(-POLICY_DT / 0.20)
GRAVITY_MPS2 = 9.81
RUN_SPEED_LEVELS = (0.0, 0.40, 0.55, 0.70, 0.80, 0.90, 1.00)


def _yaw(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))


def _rotate_xy(vec: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    c, s = angle.cos(), angle.sin()
    x, y = vec.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def _finite(x: torch.Tensor) -> torch.Tensor:
    return x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)


@dataclass(frozen=True)
class RunTaskConfig:
    phase_hz: float = 2.0
    action_gain: float = 0.60
    knee_bend: float = 0.30
    seed: int = 17

    # Episode / curriculum layout
    direct_stand_frac: float = 0.55
    walk_ramp_frac: float = 0.25
    sustained_run_frac: float = 0.20
    acc_ramp_s: float = 1.5
    stop_hold_s: float = 4.0
    max_speed_m_s: float = 1.00
    min_progress: float = 0.0

    # Strict anti-trap & anti-race-walk gates
    min_run_gate_speed: float = 0.35
    min_flight_substeps: int = 4  # 4 * 5ms = 20 ms
    min_flight_clearance_m: float = 0.005
    flight_force_threshold_n: float = 0.5
    stance_force_threshold_n: float = 5.0
    fail_penalty: float = -10.0

    # Safety thresholds (tightening toward official 0.001 rad ROM / -1e-6 self-pen gates)
    rom_fail_early_rad: float = 0.012
    rom_fail_late_rad: float = 0.004
    self_pen_fail_early_m: float = -0.002
    self_pen_fail_late_m: float = -0.0005
    forbidden_fail_n: float = 0.5

    def __post_init__(self) -> None:
        if not 1.8 <= self.phase_hz <= 2.2:
            raise ValueError(f"phase_hz={self.phase_hz} must lie in [1.8, 2.2] Hz")
        total_frac = self.direct_stand_frac + self.walk_ramp_frac + self.sustained_run_frac
        if not math.isclose(total_frac, 1.0, abs_tol=1e-5):
            raise ValueError(f"Episode mode fractions must sum to 1.0, got {total_frac}")
        if not -12.0 <= self.fail_penalty <= -8.0:
            raise ValueError(f"fail_penalty={self.fail_penalty} should lie in [-12, -8]")


class RunTask:
    """Vectorized GPU/CPU task training dynamic bird-leg SLIP running (`266 -> 18` V2 ABI)."""

    _STATE_FIELDS = (
        "age",
        "seg_stage",
        "episode_mode",
        "seg_ticks_left",
        "seg_elapsed",
        "bucket",
        "seg_from_rest",
        "request",
        "command",
        "history",
        "last_target",
        "prev_target",
        "phase",
        "desired_yaw",
        "prev_com",
        "inst_vel_course",
        "ema_vel_course",
        "inst_vel_body",
        "ema_ang_body",
        "air_substeps",
        "peak_air_substeps",
        "both_off_substeps",
        "double_gap_substeps",
        "in_transfer",
        "transfer_fragmented",
        "last_stance_side",
        "single_substeps",
        "single_side",
        "single_peak_fz",
        "stance_seconds",
        "stance_active_side",
        "stance_tick_count",
        "stance_trough_tick",
        "stance_z_start",
        "stance_z_min",
        "stance_z_last",
        "stance_comz_start",
        "stance_knee_start",
        "yaw_pulse_ticks",
        "push_start_tick",
        "push_force_n",
        "flight_ema",
        "clean_streak",
        "air_l_ema",
        "air_r_ema",
        "slip_l_ema",
        "slip_r_ema",
        "stance_comp_done",
        "stop_settled_ticks",
        "stop_anchor_xy",
    )

    def __init__(self, world: Any, cfg: RunTaskConfig | None = None) -> None:
        self.world = world
        self.cfg = cfg or RunTaskConfig()
        self.dev = torch.device(world.device)
        self.num_envs = int(world.num_envs)
        self.progress = float(min(1.0, max(0.0, self.cfg.min_progress)))
        self.rng = torch.Generator(device=self.dev).manual_seed(self.cfg.seed)

        spec = world.spec
        self.action_map = UnifiedTargets(
            spec,
            skill="run",
            action_gain=self.cfg.action_gain,
            knee_bend=self.cfg.knee_bend,
        ).to(self.dev)
        self.actions = self.action_map
        self.neutral = self.action_map.neutral
        self.lower = self.action_map.lower
        self.upper = self.action_map.upper
        self.qadr = torch.as_tensor(spec.qpos_adr, device=self.dev, dtype=torch.long)
        self.vadr = torch.as_tensor(spec.qvel_adr, device=self.dev, dtype=torch.long)
        self.hard_ranges = torch.as_tensor(spec.hard_ranges, device=self.dev, dtype=torch.float32)

        self.stand = torch.as_tensor(spec.stand, device=self.dev, dtype=torch.float32)
        flex = resting_center(spec, self.cfg.knee_bend)
        light_flex = torch.as_tensor(preserve_footprint(spec, "light", flex), device=self.dev, dtype=torch.float32)
        heavy_flex = torch.as_tensor(preserve_footprint(spec, "heavy", flex), device=self.dev, dtype=torch.float32)
        light_mass = float(contract("light")["mass_budget"]["total_mass_kg"])
        heavy_mass = float(contract("heavy")["mass_budget"]["total_mass_kg"])
        self.stand_com_above_foot = 0.3215  # Exact NativeWorld torso_com_z - foot_z at knee_bend=0.30 flex_stand
        is_heavy = (world.masses - heavy_mass).abs() < (world.masses - light_mass).abs()
        self.flex_stand = torch.where(is_heavy[:, None], heavy_flex, light_flex)
        self.weight = world.masses * GRAVITY_MPS2

        # Ankle roll PD gains for explicit |tau_ankle_roll| > 2.0 Nm penalty
        self.ar_idx = torch.tensor([11, 17], device=self.dev, dtype=torch.long)
        kp_arr = torch.as_tensor(spec.kp, device=self.dev, dtype=torch.float32)
        kd_arr = torch.as_tensor(spec.kd, device=self.dev, dtype=torch.float32)
        self.kp_ar = kp_arr[self.ar_idx]
        self.kd_ar = kd_arr[self.ar_idx]
        self.knee_idx = torch.tensor([9, 15], device=self.dev, dtype=torch.long)
        self.hip_pitch_idx = torch.tensor([8, 14], device=self.dev, dtype=torch.long)
        self.leg_idx = torch.arange(6, N_JOINTS, device=self.dev, dtype=torch.long)

        # Optional terrain offsets for CPUTerrainWorld
        self.terrain_offsets = getattr(world, "terrain_offsets", None)
        if self.terrain_offsets is not None:
            self.terrain_offsets = torch.as_tensor(self.terrain_offsets, device=self.dev, dtype=torch.float32)

        n = self.num_envs
        for name in (
            "age",
            "seg_stage",
            "episode_mode",
            "seg_ticks_left",
            "seg_elapsed",
            "bucket",
            "air_substeps",
            "peak_air_substeps",
            "both_off_substeps",
            "double_gap_substeps",
            "last_stance_side",
            "single_substeps",
            "single_side",
            "stance_active_side",
            "stance_tick_count",
            "stance_trough_tick",
            "yaw_pulse_ticks",
            "push_start_tick",
            "clean_streak",
            "stop_settled_ticks",
        ):
            setattr(self, name, torch.zeros(n, device=self.dev, dtype=torch.long))
        for name in (
            "phase",
            "desired_yaw",
            "single_peak_fz",
            "stance_z_start",
            "stance_z_min",
            "stance_z_last",
            "stance_comz_start",
            "stance_knee_start",
            "push_force_n",
            "flight_ema",
            "air_l_ema",
            "air_r_ema",
            "slip_l_ema",
            "slip_r_ema",
        ):
            setattr(self, name, torch.zeros(n, device=self.dev, dtype=torch.float32))

        self.seg_from_rest = torch.zeros(n, device=self.dev, dtype=torch.bool)
        self.in_transfer = torch.zeros(n, device=self.dev, dtype=torch.bool)
        self.transfer_fragmented = torch.zeros(n, device=self.dev, dtype=torch.bool)
        self.stance_comp_done = torch.zeros(n, device=self.dev, dtype=torch.bool)

        self.request = torch.zeros((n, 3), device=self.dev, dtype=torch.float32)
        self.command = torch.zeros((n, COMMAND_DIM), device=self.dev, dtype=torch.float32)
        self.history = torch.zeros((n, HISTORY, FRAME_DIM), device=self.dev, dtype=torch.float32)
        self.last_target = self.neutral.repeat(n, 1)
        self.prev_target = self.neutral.repeat(n, 1)
        self.prev_com = torch.zeros((n, 3), device=self.dev, dtype=torch.float32)
        self.inst_vel_course = torch.zeros((n, 2), device=self.dev, dtype=torch.float32)
        self.ema_vel_course = torch.zeros((n, 2), device=self.dev, dtype=torch.float32)
        self.inst_vel_body = torch.zeros((n, 3), device=self.dev, dtype=torch.float32)
        self.ema_ang_body = torch.zeros((n, 3), device=self.dev, dtype=torch.float32)
        self.stance_seconds = torch.zeros((n, 2), device=self.dev, dtype=torch.float32)
        self.stop_anchor_xy = torch.zeros((n, 2), device=self.dev, dtype=torch.float32)
        self._push_world = torch.zeros((n, 3), device=self.dev, dtype=torch.float32)

        self.reset(torch.ones(n, device=self.dev, dtype=torch.bool))

    def set_progress(self, fraction: float) -> None:
        p = float(min(1.0, max(0.0, fraction)))
        self.progress = float(max(self.cfg.min_progress, p))

    def _draw(self, count: int, width: int) -> torch.Tensor:
        return torch.rand((count, width), device=self.dev, generator=self.rng)

    def _sample_run_speed(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Curriculum across [0.55, 0.70, 0.80, 0.90, 1.00] m/s."""
        p = self.progress
        # Buckets: 2=0.55, 3=0.70, 4=0.80, 5=0.90, 6=1.00
        if p < 0.20:
            probs = [0.45, 0.45, 0.10, 0.0, 0.0]
        elif p < 0.45:
            probs = [0.18, 0.44, 0.34, 0.04, 0.0]
        elif p < 0.75:
            probs = [0.10, 0.36, 0.34, 0.16, 0.04]
        else:
            probs = [0.06, 0.36, 0.24, 0.18, 0.16]
        if self.cfg.max_speed_m_s < 0.99:
            # Cap speeds if requested
            speeds = (0.55, 0.70, 0.80, 0.90, 1.00)
            for idx, spd in enumerate(speeds):
                if spd > self.cfg.max_speed_m_s + 1e-6:
                    probs[min(idx - 1, 2)] += probs[idx]
                    probs[idx] = 0.0
        probs_t = torch.tensor(probs, device=self.dev, dtype=torch.float32)
        rel_idx = torch.multinomial(probs_t, count, replacement=True, generator=self.rng)
        bucket = 2 + rel_idx
        speeds_t = torch.tensor(RUN_SPEED_LEVELS, device=self.dev, dtype=torch.float32)
        return speeds_t[bucket], bucket

    def _configure_segment(self, indices: torch.Tensor, *, stage: int) -> None:
        n = len(indices)
        draw = self._draw(n, 6)
        modes = self.episode_mode[indices]
        self.seg_stage[indices] = stage
        self.seg_elapsed[indices] = 0
        self.stop_settled_ticks[indices] = 0

        is_mode0 = modes == 0
        is_mode1 = modes == 1
        is_mode2 = modes == 2

        # Determine segment type:
        # Mode 0: stage 0 = run (from rest), stage 1 = 4s stop
        # Mode 1: stage 0 = 0.40 m/s walk ramp, stage 1 = run, stage 2 = 4s stop
        # Mode 2: stage 0 = sustained run (16..24s)
        is_stop = (is_mode0 & (stage == 1)) | (is_mode1 & (stage == 2))
        is_walk = is_mode1 & (stage == 0)
        is_run = (~is_stop) & (~is_walk)

        run_spd, run_bucket = self._sample_run_speed(n)
        vx = torch.where(is_stop, 0.0, torch.where(is_walk, 0.40, run_spd))
        bucket = torch.where(is_stop, 0, torch.where(is_walk, 1, run_bucket))

        # Small corrective yaw rates on 20% of sustained runs (Mode 2) so policy respects yaw command,
        # while keeping 80%+ strictly straight (wz=0) for zero-drift open-loop 60s evaluation.
        yaw_sign = torch.where(draw[:, 0] < 0.5, -1.0, 1.0)
        yaw_active = is_mode2 & (self.progress > 0.25) & (draw[:, 1] < 0.25)
        wz = torch.where(yaw_active, yaw_sign * 0.12, 0.0)
        self.yaw_pulse_ticks[indices] = ((0.8 + 0.5 * draw[:, 2]) / POLICY_DT).round().long()

        # Segment durations
        stop_ticks = round(self.cfg.stop_hold_s / POLICY_DT)
        walk_dur = 1.5 + 1.0 * draw[:, 3]
        run_dur = torch.where(is_mode2, 16.0 + 8.0 * draw[:, 3], 1.5 + 2.5 * draw[:, 3])
        dur_s = torch.where(is_stop, float(self.cfg.stop_hold_s), torch.where(is_walk, walk_dur, run_dur))
        self.seg_ticks_left[indices] = (dur_s / POLICY_DT).round().long()

        self.bucket[indices] = bucket
        self.request[indices] = torch.stack((vx, torch.zeros_like(vx), wz), dim=1)
        self.seg_from_rest[indices] = (is_mode0 & (stage == 0)) | is_walk
        self.desired_yaw[indices] = _finite(_yaw(self.world.qpos[indices, 3:7]))
        self.stop_anchor_xy[indices] = _finite(self.world.torso_com[indices, :2])

        # Occasional lateral push impulse during run segments
        push_active = is_run & (draw[:, 4] < 0.12 + 0.18 * self.progress)
        push_mag = (0.02 + 0.05 * self.progress * draw[:, 5]) * self.weight[indices]
        push_sign = torch.where(draw[:, 0] < 0.5, -1.0, 1.0)
        self.push_start_tick[indices] = ((2.0 + 2.5 * draw[:, 2]) / POLICY_DT).round().long()
        self.push_force_n[indices] = torch.where(push_active, push_sign * push_mag, 0.0)

    def _write_command(self) -> None:
        idle = self.bucket == 0
        self.command.zero_()
        self.command[:, CMD["stand"]] = idle.float()
        self.command[:, CMD["velocity"]] = (~idle).float()
        self.command[:, VELOCITY_SLICE] = self.request
        # Balanced zero-net-yaw corrective pulse for Mode 2 yaw segments
        tick = self.seg_elapsed - round(1.5 / POLICY_DT)
        pulse = torch.where(tick < self.yaw_pulse_ticks, 1.0, -1.0)
        use_pulse = (self.episode_mode == 2) & (tick >= 0) & (tick < 2 * self.yaw_pulse_ticks)
        self.command[:, CMD["body_yaw_rate"]] = torch.where(
            use_pulse, self.request[:, 2] * pulse, 0.0
        )

    def _frame(self) -> torch.Tensor:
        w = self.world
        encoded_prev = self.action_map.position.encode(self.last_target)
        return student_frame(w.qpos, w.qvel, encoded_prev, self.qadr, self.vadr, self.neutral)

    def observe(self) -> TensorDict:
        w = self.world
        clock = torch.stack((self.phase.sin(), self.phase.cos()), dim=1)
        actor_obs = _finite(make_v2_observation(self.history, self.command, clock))
        feet_rel = (w.foot_pos - w.torso_com[:, None]).flatten(1)
        yaw_err = _finite(_yaw(w.qpos[:, 3:7]) - self.desired_yaw)
        yaw_sc = torch.stack((yaw_err.sin(), yaw_err.cos()), dim=1)
        fric = getattr(w, "friction_scale", torch.ones(self.num_envs, device=self.dev))[:, None]
        foff = getattr(w, "foot_height_offsets", torch.zeros((self.num_envs, 2), device=self.dev))
        priv = torch.cat(
            (
                w.torso_com[:, 2:3],
                self.inst_vel_body,
                self.ema_vel_course,
                yaw_sc,
                feet_rel,
                w.foot_load[:, -1] / self.weight[:, None],
                w.clearance[:, -1],
                w.leg_gain[:, -1],
                w.thermal,
                fric,
                foff,
                self._push_world[:, :2] / self.weight[:, None],
            ),
            dim=1,
        )
        return TensorDict({"actor": actor_obs, "privileged": _finite(priv)}, batch_size=[self.num_envs])

    @torch.no_grad()
    def reset(self, mask: torch.Tensor) -> None:
        indices = mask.nonzero().flatten()
        if not len(indices):
            return
        n = len(indices)
        draw = self._draw(n, 10)
        w = self.world

        # Sample episode mode
        m0 = self.cfg.direct_stand_frac
        m1 = m0 + self.cfg.walk_ramp_frac
        mode = torch.where(draw[:, 0] < m0, 0, torch.where(draw[:, 0] < m1, 1, 2))
        self.episode_mode[indices] = mode

        # 30% of Mode 0 start directly in is_stop (stage=1) with v ~ 0..0.65 m/s so braking/stopping is densely practiced!
        start_stop = (mode == 0) & (draw[:, 9] < 0.30)

        # 75% official spec.stand (+-0.015 jitter), 25% flex_stand (knee_bend=0.30) — always flex for direct stop starts
        use_flex = (draw[:, 1] < 0.25) | start_stop
        pose = torch.where(use_flex[:, None], self.flex_stand[indices], self.stand)
        if self.terrain_offsets is not None:
            pose[:, :3] += self.terrain_offsets[indices]

        yaw = (2.0 * draw[:, 2] - 1.0) * math.pi
        roll = (2.0 * draw[:, 3] - 1.0) * 0.015
        pitch = (2.0 * draw[:, 4] - 1.0) * 0.015
        cr, sr = (roll * 0.5).cos(), (roll * 0.5).sin()
        cp, sp = (pitch * 0.5).cos(), (pitch * 0.5).sin()
        cy, sy = (yaw * 0.5).cos(), (yaw * 0.5).sin()
        pose[:, 3:7] = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            dim=1,
        )
        j_jitter = (2.0 * self._draw(n, N_JOINTS) - 1.0) * 0.015
        j_jitter[:, BEAK_AXIS] = 0.0
        j_q = pose[:, self.qadr] + j_jitter
        clamped = j_q.maximum(self.hard_ranges[:, 0] + 0.001).minimum(self.hard_ranges[:, 1] - 0.001)
        clamped[:, BEAK_AXIS] = 0.0
        pose[:, self.qadr] = clamped
        pose[:, 2] += 0.001 * draw[:, 5]

        qpos_all = w.qpos.clone()
        qpos_all[indices] = pose
        qvel_all = torch.where(mask[:, None], 0.0, w.qvel)
        # Dynamic 0.38 m/s kick on 40% of Mode 1 resets; 0..0.65 m/s braking velocities on direct start_stop resets
        dyn_kick = (mode == 1) & (draw[:, 6] < 0.40)
        v_kick = torch.where(start_stop, 0.65 * draw[:, 6].square(), torch.where(dyn_kick, 0.38, 0.0))
        qvel_all[indices, 0] = v_kick * yaw.cos()
        qvel_all[indices, 1] = v_kick * yaw.sin()

        w.reset(mask, qpos=qpos_all, qvel=qvel_all)

        init_targ = torch.where(use_flex[:, None], self.action_map.center, self.neutral)
        self.last_target[indices] = init_targ
        self.prev_target[indices] = init_targ
        self.age[indices] = 0

        # 25% phase=0.0, 25% phase=pi (exact cold-start match for eval_run), 50% Uniform[0, 2pi)
        u_ph = draw[:, 7]
        init_ph = torch.where(
            u_ph < 0.25,
            0.0,
            torch.where(u_ph < 0.50, math.pi, draw[:, 8] * math.tau),
        )
        self.phase[indices] = init_ph
        self.prev_com[indices] = _finite(w.torso_com[indices])
        init_vx_vec = torch.stack((v_kick, torch.zeros_like(v_kick)), dim=1)
        self.inst_vel_course[indices] = init_vx_vec
        self.ema_vel_course[indices] = init_vx_vec
        self.inst_vel_body[indices] = 0.0
        self.inst_vel_body[indices, 0] = v_kick
        self.ema_ang_body[indices] = 0.0

        self.air_substeps[indices] = 0
        self.peak_air_substeps[indices] = 0
        self.both_off_substeps[indices] = 0
        self.double_gap_substeps[indices] = 0
        self.in_transfer[indices] = False
        self.transfer_fragmented[indices] = False
        self.last_stance_side[indices] = -1
        self.single_substeps[indices] = 0
        self.single_side[indices] = -1
        self.single_peak_fz[indices] = 0.0
        self.stance_seconds[indices] = 0.0
        self.stance_active_side[indices] = -1
        self.stance_tick_count[indices] = 0
        self.stance_trough_tick[indices] = 0
        self.stance_z_start[indices] = 0.0
        self.stance_z_min[indices] = 0.0
        self.stance_z_last[indices] = 0.0
        self.stance_comz_start[indices] = 0.0
        self.stance_knee_start[indices] = 0.0
        self.stance_comp_done[indices] = False
        self.flight_ema[indices] = 0.0
        self.clean_streak[indices] = 0
        self.air_l_ema[indices] = 0.0
        self.air_r_ema[indices] = 0.0
        self.slip_l_ema[indices] = 0.0
        self.slip_r_ema[indices] = 0.0
        self._push_world[indices] = 0.0

        stop_idx = indices[start_stop]
        run_idx = indices[~start_stop]
        if len(run_idx):
            self._configure_segment(run_idx, stage=0)
        if len(stop_idx):
            self._configure_segment(stop_idx, stage=1)
        self._write_command()
        self.history[indices] = self._frame()[indices, None]

    @torch.no_grad()
    def step(self, raw: torch.Tensor) -> tuple[TensorDict, TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        w = self.world
        obs_in = make_v2_observation(
            self.history,
            self.command,
            torch.stack((self.phase.sin(), self.phase.cos()), dim=1),
        )
        invalid_action = ~raw.isfinite().all(dim=1)
        target = self.action_map(_finite(raw), obs_in)

        # Lateral push force during run segments
        push_active = (self.seg_elapsed >= self.push_start_tick) & (self.seg_elapsed < self.push_start_tick + 5)
        push_lat = self.push_force_n * push_active
        yaw_now = _yaw(w.qpos[:, 3:7])
        push_world = torch.stack((-yaw_now.sin() * push_lat, yaw_now.cos() * push_lat, torch.zeros_like(push_lat)), dim=1)
        self._push_world.copy_(_finite(push_world))

        w.advance(target, push_world=self._push_world)
        target_delta = target - self.last_target
        target_acc = target - 2.0 * self.last_target + self.prev_target
        self.prev_target.copy_(self.last_target)
        self.last_target.copy_(target)

        # Update course & body velocities
        com_now = _finite(w.torso_com)
        vel_world = (com_now - self.prev_com) / POLICY_DT
        com_vz = vel_world[:, 2]
        self.prev_com.copy_(com_now)
        vel_course = _rotate_xy(vel_world[:, :2], -self.desired_yaw)
        self.inst_vel_course.copy_(_finite(vel_course))
        self.ema_vel_course.lerp_(self.inst_vel_course, EMA_ALPHA)

        vel_body = body_vector(w.qpos[:, 3:7], vel_world)
        self.inst_vel_body.copy_(_finite(vel_body))
        ang_body = _finite(w.qvel[:, 3:6])
        self.ema_ang_body.lerp_(ang_body, EMA_ALPHA)

        # Advance desired yaw & cyclic clock unconditionally (matching V2Actor)
        cmd_wz = self.command[:, CMD["body_yaw_rate"]]
        self.desired_yaw.add_(POLICY_DT * cmd_wz)
        self.phase.add_(math.tau * self.cfg.phase_hz * POLICY_DT).remainder_(math.tau)

        # Safety & termination checks
        up_cos = _finite(w.torso_rot[:, 2, 2])
        rom = _finite(w.rom_excess.amax(dim=1))
        forbidden = _finite(w.forbidden.amax(dim=1))
        self_pen = _finite(w.self_pen.amin(dim=1))
        finite_ok = (
            w.qpos.isfinite().all(1)
            & w.qvel.isfinite().all(1)
            & w.torso_com.isfinite().all(1)
            & w.torso_rot.isfinite().all((1, 2))
            & w.foot_pos.isfinite().all((1, 2))
            & w.foot_load.isfinite().all((1, 2))
            & w.clearance.isfinite().all((1, 2))
            & w.leg_gain.isfinite().all((1, 2))
            & w.ankle_speed.isfinite().all((1, 2))
            & w.thermal.isfinite().all(1)
        )
        rom_fail = self.cfg.rom_fail_early_rad + self.progress * (
            self.cfg.rom_fail_late_rad - self.cfg.rom_fail_early_rad
        )
        # Early recovery margin on is_stop so run-trained checkpoints survive past tick 3 to learn bent-knee stop
        stop_rom_extra = 0.065 * max(0.0, (0.85 - self.progress) / 0.35)
        rom_fail_eff = torch.where(self.bucket == 0, rom_fail + stop_rom_extra, rom_fail)
        spen_fail = self.cfg.self_pen_fail_early_m + self.progress * (
            self.cfg.self_pen_fail_late_m - self.cfg.self_pen_fail_early_m
        )
        fallen = (up_cos < 0.72) | (com_now[:, 2] < 0.235)
        failed = (
            w.invalid
            | (w.overflow != 0)
            | invalid_action
            | (~finite_ok)
            | fallen
            | (rom > rom_fail_eff)
            | (forbidden > self.cfg.forbidden_fail_n)
            | (self_pen < spen_fail)
        )
        healthy = ~failed

        # ------------------------------------------------------------------
        # Substep bilateral flight + opposite-foot landing state machine
        # ------------------------------------------------------------------
        fz_all = _finite(w.foot_load)
        clr_all = _finite(w.clearance)
        f_thr = self.cfg.flight_force_threshold_n
        c_thr = self.cfg.min_flight_clearance_m
        flight_posture_ok = (com_now[:, 2] >= 0.275) & (up_cos >= 0.88)

        flight_sub_reward = torch.zeros(self.num_envs, device=self.dev)
        flight_td_pos = torch.zeros(self.num_envs, device=self.dev)
        flight_td_pen = torch.zeros(self.num_envs, device=self.dev)
        clean_20ms_events = torch.zeros(self.num_envs, device=self.dev)
        clean_20ms_l = torch.zeros(self.num_envs, device=self.dev)
        clean_20ms_r = torch.zeros(self.num_envs, device=self.dev)
        opp_td_events = torch.zeros(self.num_envs, device=self.dev)
        same_td_events = torch.zeros(self.num_envs, device=self.dev)
        bilat_air_substeps = torch.zeros(self.num_envs, device=self.dev)
        double_supp_substeps = torch.zeros(self.num_envs, device=self.dev)
        stance_firm_substeps = torch.zeros(self.num_envs, device=self.dev)
        micro_drop_events = torch.zeros(self.num_envs, device=self.dev)

        for s in range(SUBSTEPS):
            fz = fz_all[:, s]
            clr = clr_all[:, s]
            left_on = fz[:, 0] > f_thr
            right_on = fz[:, 1] > f_thr
            both_off = (~left_on) & (~right_on)
            bilat_air = both_off & (clr[:, 0] > c_thr) & (clr[:, 1] > c_thr)
            left_only = left_on & (~right_on)
            right_only = right_on & (~left_on)
            both_on = left_on & right_on
            bilat_air_substeps += bilat_air.float()
            double_supp_substeps += both_on.float()

            micro_drop_s = (
                (self.bucket >= 2)
                & (self.last_stance_side >= 0)
                & (~both_off)
                & (self.both_off_substeps >= 1)
                & (self.both_off_substeps < self.cfg.min_flight_substeps)
            )
            micro_drop_events += micro_drop_s.float()
            if bool(micro_drop_s.any()):
                self.clean_streak.masked_fill_(micro_drop_s, 0)
            self.both_off_substeps = torch.where(both_off, self.both_off_substeps + 1, 0)

            # 1) Touchdown / transfer completion check:
            # Fires on return from bilateral air (peak_air_substeps > 0) OR immediately when
            # opposite single-foot stance takes over with ZERO >5mm bilateral air!
            zero_air_opp_switch = (
                (self.last_stance_side >= 0)
                & (self.peak_air_substeps == 0)
                & (self.in_transfer | ((self.single_side >= 0) & (self.last_stance_side == self.single_side)))
                & (((self.last_stance_side == 0) & right_only) | ((self.last_stance_side == 1) & left_only))
            )
            td_now = (self.in_transfer & (left_on | right_on)) | zero_air_opp_switch
            if bool(td_now.any()):
                landed_opp = ((self.last_stance_side == 0) & right_only) | (
                    (self.last_stance_side == 1) & left_only
                )
                opp_ok = td_now & landed_opp
                bad_td = td_now & (~landed_opp)
                clean_20ms = (
                    opp_ok
                    & (~self.transfer_fragmented)
                    & (self.peak_air_substeps >= self.cfg.min_flight_substeps)
                    & (self.peak_air_substeps <= 9)
                    & flight_posture_ok
                )
                clean_20ms_events += clean_20ms.float()
                clean_20ms_l += (clean_20ms & (self.last_stance_side == 0)).float()
                clean_20ms_r += (clean_20ms & (self.last_stance_side == 1)).float()
                opp_td_events += opp_ok.float()
                same_td_events += bad_td.float()

                # Streak & per-side symmetry tracking (anti-one-legged skip gate!)
                self.clean_streak = torch.where(
                    td_now,
                    torch.where(clean_20ms, (self.clean_streak + 1).clamp_max(16), 0),
                    self.clean_streak,
                )
                from_l = td_now & (self.last_stance_side == 0)
                from_r = td_now & (self.last_stance_side == 1)
                self.air_l_ema = torch.where(from_l, self.air_l_ema + 0.20 * (clean_20ms.float() - self.air_l_ema), self.air_l_ema)
                self.air_r_ema = torch.where(from_r, self.air_r_ema + 0.20 * (clean_20ms.float() - self.air_r_ema), self.air_r_ema)

                streak_bon = 0.45 * ((self.clean_streak - 2).clamp(0, 6).float() / 6.0)
                td_clean_rew = torch.where(self.clean_streak >= 2, 2.05 + streak_bon, 0.35)
                flight_td_pos += torch.where(
                    clean_20ms,
                    td_clean_rew * (self.peak_air_substeps.float() / 4.5).clamp(0.95, 1.12),
                    0.0,
                )
                # Strict monotonic penalties for <20ms / fragmented / non-alternating transfers
                # 0ms: -1.40, 5ms: -1.05, 10ms: -0.55, 15ms: -0.12, >=20ms(streak=1): +0.35, >=20ms(streak>=2): +2.05..2.50
                short_air_pen = torch.where(
                    self.transfer_fragmented | (self.peak_air_substeps == 0),
                    1.40,
                    torch.where(
                        self.peak_air_substeps == 1,
                        1.05,
                        torch.where(
                            self.peak_air_substeps == 2,
                            0.55,
                            torch.where(self.peak_air_substeps == 3, 0.12, 0.90),
                        ),
                    ),
                )
                no_flight_opp = opp_ok & (~clean_20ms)
                flight_td_pen += torch.where(no_flight_opp, short_air_pen, 0.0)
                flight_td_pen += torch.where(bad_td, 4.00, 0.0)

                self.in_transfer.masked_fill_(td_now, False)
                self.peak_air_substeps.masked_fill_(td_now, 0)
                self.double_gap_substeps.masked_fill_(td_now, 0)
                self.transfer_fragmented.masked_fill_(td_now, False)

            # 2) Single-support core tracking & departure trigger
            cur_side = torch.where(left_only, 0, torch.where(right_only, 1, -1))
            same_single = (cur_side >= 0) & (cur_side == self.single_side)
            new_single = (cur_side >= 0) & (cur_side != self.single_side)
            cur_fz = torch.where(cur_side == 0, fz[:, 0], fz[:, 1])

            exited_confirmed = (
                (self.single_side >= 0)
                & (~same_single)
                & (self.last_stance_side == self.single_side)
                & (~zero_air_opp_switch)
            )
            if bool(exited_confirmed.any()):
                self.in_transfer = torch.where(exited_confirmed, True, self.in_transfer)
                self.peak_air_substeps = torch.where(exited_confirmed, 0, self.peak_air_substeps)
                self.double_gap_substeps = torch.where(exited_confirmed, 0, self.double_gap_substeps)
                self.transfer_fragmented = torch.where(exited_confirmed, False, self.transfer_fragmented)

            self.single_substeps = torch.where(
                same_single, self.single_substeps + 1, torch.where(new_single, 1, 0)
            )
            self.single_peak_fz = torch.where(
                same_single,
                torch.maximum(self.single_peak_fz, cur_fz),
                torch.where(new_single, cur_fz, 0.0),
            )
            self.single_side = torch.where(cur_side >= 0, cur_side, -1)
            confirmed = (self.single_substeps >= 3) & (self.single_peak_fz > 0.35 * self.weight)
            self.last_stance_side = torch.where(confirmed, self.single_side, self.last_stance_side)

            # 3) Bilateral flight counter & per-substep flight bonus (gated on bilateral symmetry!)
            gap_both = both_on & self.in_transfer & (self.peak_air_substeps == 0)
            self.double_gap_substeps = torch.where(gap_both, self.double_gap_substeps + 1, self.double_gap_substeps)
            self.transfer_fragmented |= gap_both & (self.double_gap_substeps >= 3)
            frag_restart = bilat_air & self.in_transfer & (self.peak_air_substeps > 0) & (self.air_substeps == 0)
            self.transfer_fragmented |= frag_restart
            self.air_substeps = torch.where(bilat_air, self.air_substeps + 1, 0)
            self.peak_air_substeps = torch.maximum(self.peak_air_substeps, self.air_substeps * bilat_air.long())

            bilat_air_sym_now = (self.air_l_ema * self.air_r_ema).sqrt().clamp(0.0, 1.0)
            sym_scale = 0.25 + 0.75 * (bilat_air_sym_now / 0.45).clamp(0.0, 1.0)
            alt_in_flight = self.in_transfer & (self.last_stance_side >= 0) & (~self.transfer_fragmented) & flight_posture_ok
            both_unloaded = (~left_on) & (~right_on) & alt_in_flight
            flight_sub_reward += torch.where(
                both_unloaded,
                0.085 * (clr.amin(dim=1) / 0.008).clamp(0.0, 1.0),
                0.0,
            )
            clr_margin = ((clr.amin(dim=1) - c_thr) / 0.025).clamp(0.0, 1.0)
            valid_air = bilat_air & alt_in_flight & (self.air_substeps >= self.cfg.min_flight_substeps) & (self.air_substeps <= 9)
            flight_sub_reward += torch.where(valid_air, sym_scale * (0.24 + 0.10 * clr_margin), 0.0)
            b_scale = max(0.25, 1.0 - 0.65 * self.progress)
            early_15 = bilat_air & alt_in_flight & (self.air_substeps == 3)
            early_10 = bilat_air & alt_in_flight & (self.air_substeps == 2)
            flight_sub_reward += torch.where(early_15, 0.10 * b_scale, 0.0)
            flight_sub_reward += torch.where(early_10, 0.04 * b_scale, 0.0)
            too_long_air = bilat_air & (self.air_substeps > 8)
            flight_sub_reward -= torch.where(too_long_air, 0.14, 0.0)

            # Firm uninterrupted single-leg stance contact (>= 25% weight)
            firm_st = (left_only & (fz[:, 0] >= 0.25 * self.weight)) | (
                right_only & (fz[:, 1] >= 0.25 * self.weight)
            )
            stance_firm_substeps += firm_st.float()

            # Continuous stance contact seconds for double-stance stall guard
            loaded_st = fz > self.cfg.stance_force_threshold_n
            self.stance_seconds = torch.where(loaded_st, self.stance_seconds + PHYSICS_DT, 0.0)

        flight_td_pen += 1.65 * micro_drop_events

        # ------------------------------------------------------------------
        # SLIP Mid-Stance COM Compression-Then-Extension + Level-Foot Landing
        # ------------------------------------------------------------------
        q_legs = _finite(w.qpos.index_select(1, self.qadr))
        knee_abs = q_legs[:, self.knee_idx].abs()  # [right_knee, left_knee]
        fz_mean = fz_all.mean(dim=1)
        left_st = (fz_mean[:, 0] > 0.12 * self.weight) & (fz_mean[:, 1] <= 1.5)
        right_st = (fz_mean[:, 1] > 0.12 * self.weight) & (fz_mean[:, 0] <= 1.5)
        st_side = torch.where(left_st, 0, torch.where(right_st, 1, -1))
        com_above_l = com_now[:, 2] - w.foot_pos[:, 0, 2]
        com_above_r = com_now[:, 2] - w.foot_pos[:, 1, 2]
        cur_z_rel = torch.where(st_side == 0, com_above_l, com_above_r)
        cur_st_knee = torch.where(st_side == 0, knee_abs[:, 1], knee_abs[:, 0])

        # Exact sagittal foot pitch (R joints have Y=-1 axis; L joints have Y=+1 axis)
        pitch_t = torch.atan2(-w.torso_rot[:, 2, 0], w.torso_rot[:, 2, 2])
        foot_pitch_l = pitch_t + q_legs[:, 14] + q_legs[:, 15] + q_legs[:, 16]
        foot_pitch_r = pitch_t - q_legs[:, 8] - q_legs[:, 9] - q_legs[:, 10]

        slip_spring_pos = torch.zeros(self.num_envs, device=self.dev)
        slip_spring_pen = torch.zeros(self.num_envs, device=self.dev)
        slip_spring_pass = torch.zeros(self.num_envs, device=self.dev)
        slip_vault_fail = torch.zeros(self.num_envs, device=self.dev)
        slip_pass_l = torch.zeros(self.num_envs, device=self.dev)
        slip_pass_r = torch.zeros(self.num_envs, device=self.dev)

        continuing_st = (st_side >= 0) & (st_side == self.stance_active_side)
        new_st = (st_side >= 0) & (~continuing_st)
        exited_st = (self.stance_active_side >= 0) & (~continuing_st)
        completed_long = exited_st & (self.stance_tick_count >= 2)
        if bool(completed_long.any()):
            comp = self.stance_z_start - self.stance_z_min
            ext = self.stance_z_last - self.stance_z_min
            frac = self.stance_trough_tick.float() / (self.stance_tick_count - 1).clamp_min(1).float()
            interior = (
                (self.stance_trough_tick >= 1)
                & (self.stance_trough_tick <= self.stance_tick_count - 2)
                & (frac >= 0.10)
                & (frac <= 0.90)
            )
            spring_ok = completed_long & interior & (comp >= 0.0020) & (ext >= 0.0020) & flight_posture_ok
            vault_bad = completed_long & (~spring_ok)
            slip_spring_pass = spring_ok.float()
            slip_vault_fail = vault_bad.float()
            slip_pass_l = (spring_ok & (self.stance_active_side == 0)).float()
            slip_pass_r = (spring_ok & (self.stance_active_side == 1)).float()
            st_l = completed_long & (self.stance_active_side == 0)
            st_r = completed_long & (self.stance_active_side == 1)
            self.slip_l_ema = torch.where(st_l, self.slip_l_ema + 0.20 * (spring_ok.float() - self.slip_l_ema), self.slip_l_ema)
            self.slip_r_ema = torch.where(st_r, self.slip_r_ema + 0.20 * (spring_ok.float() - self.slip_r_ema), self.slip_r_ema)

            bilat_slip_sym = (self.slip_l_ema * self.slip_r_ema).sqrt().clamp(0.0, 1.0)
            slip_spring_pos += torch.where(
                spring_ok,
                (2.50 + 0.90 * bilat_slip_sym) * (comp / 0.006).clamp(0.0, 1.0) * (ext / 0.006).clamp(0.0, 1.0),
                0.0,
            )
            # Monotonic gradients pushing BOTH vec_comp AND vec_ext toward >= +4.0..4.5mm
            slip_spring_pen += torch.where(
                completed_long,
                1.85 * ((0.0040 - comp).clamp(0.0, 0.025) / 0.025)
                + 1.85 * ((0.0045 - ext).clamp(0.0, 0.020) / 0.020),
                0.0,
            )
            slip_spring_pen += torch.where(vault_bad, 0.85, 0.0)

        # Update ongoing stance COM compression tracking
        self.stance_tick_count = torch.where(
            continuing_st, self.stance_tick_count + 1, torch.where(new_st, 1, 0)
        )
        new_trough = continuing_st & (cur_z_rel < self.stance_z_min)
        self.stance_trough_tick = torch.where(
            new_trough, self.stance_tick_count - 1, torch.where(continuing_st, self.stance_trough_tick, 0)
        )
        self.stance_z_min = torch.where(
            continuing_st,
            torch.minimum(self.stance_z_min, cur_z_rel),
            torch.where(new_st, cur_z_rel, 0.0),
        )
        self.stance_z_start = torch.where(
            continuing_st, self.stance_z_start, torch.where(new_st, cur_z_rel, 0.0)
        )
        self.stance_comz_start = torch.where(
            continuing_st, self.stance_comz_start, torch.where(new_st, com_now[:, 2], 0.0)
        )
        self.stance_knee_start = torch.where(
            continuing_st, self.stance_knee_start, torch.where(new_st, cur_st_knee, 0.0)
        )
        self.stance_comp_done = torch.where(
            continuing_st,
            self.stance_comp_done | ((self.stance_z_start - self.stance_z_min) >= 0.0020),
            False,
        )
        # Penalize dropping again right before takeoff after already rebounding upward!
        pre_exit_drop = continuing_st & self.stance_comp_done & (cur_z_rel < self.stance_z_last - 0.0012) & (self.stance_tick_count >= 5)
        self.stance_z_last = torch.where(st_side >= 0, cur_z_rel, 0.0)
        self.stance_active_side = st_side

        # Level midfoot landing guidance (descending late-swing clr<85mm + early stance ticks 1..3):
        # Eliminates -14 deg heel-edge slaps at <3 rad/s so 24V ankles flatten BEFORE landing!
        clr_last_slip = clr_all[:, -1]
        l_land_win = ((st_side == 0) & (self.stance_tick_count <= 3)) | (self.in_transfer & (self.last_stance_side == 1) & (clr_last_slip[:, 0] < 0.085))
        r_land_win = ((st_side == 1) & (self.stance_tick_count <= 3)) | (self.in_transfer & (self.last_stance_side == 0) & (clr_last_slip[:, 1] < 0.085))
        slip_spring_pen += torch.where(l_land_win, 1.25 * ((foot_pitch_l.abs() - 0.045) / 0.18).clamp(0.0, 1.0), 0.0)
        slip_spring_pen += torch.where(r_land_win, 1.25 * ((foot_pitch_r.abs() - 0.045) / 0.18).clamp(0.0, 1.0), 0.0)
        slip_spring_pos += torch.where((st_side == 0) & (self.stance_tick_count <= 2) & (foot_pitch_l.abs() < 0.075), 0.25, 0.0)
        slip_spring_pos += torch.where((st_side == 1) & (self.stance_tick_count <= 2) & (foot_pitch_r.abs() < 0.075), 0.25, 0.0)

        # Dense early-stance knee flexion + COM dip shaping + push-off foot control vs vaulting
        st_pitch_abs = torch.where(st_side == 0, foot_pitch_l.abs(), foot_pitch_r.abs())
        slip_spring_pen += torch.where(
            continuing_st & (self.stance_tick_count >= 4),
            0.65 * ((st_pitch_abs - 0.14) / 0.16).clamp(0.0, 1.0),
            0.0,
        )
        early_dip = continuing_st & (self.stance_tick_count >= 2) & (self.stance_tick_count <= 5)
        com_dip_depth = ((self.stance_comz_start - com_now[:, 2]) / 0.006).clamp(0.0, 1.0)
        knee_flex_gain = ((cur_st_knee - self.stance_knee_start) / 0.14).clamp(0.0, 1.0)
        slip_spring_pos += torch.where(early_dip & (com_now[:, 2] < self.stance_comz_start - 0.0008), 1.35 * com_dip_depth, 0.0)
        slip_spring_pos += torch.where(early_dip, 1.00 * knee_flex_gain, 0.0)
        slip_spring_pen += torch.where(early_dip & (self.stance_tick_count <= 4) & (com_now[:, 2] > self.stance_comz_start + 0.0010), 0.70, 0.0)
        slip_spring_pen += torch.where(pre_exit_drop, 0.35, 0.0)
        slip_spring_pos += torch.where(
            flight_posture_ok & self.stance_comp_done & (com_vz > 0.04),
            0.30 * ((com_vz - 0.04) / 0.22).clamp(0.0, 1.0),
            0.0,
        )

        # ------------------------------------------------------------------
        # Velocity Tracking & Strict Zero-Speed Trap Elimination
        # ------------------------------------------------------------------
        vx = self.ema_vel_course[:, 0]
        vy = self.ema_vel_course[:, 1]
        vx_inst = self.inst_vel_course[:, 0]
        vx_cmd = self.request[:, 0]
        wz_cmd = self.command[:, CMD["body_yaw_rate"]]

        is_stop = self.bucket == 0
        is_walk = self.bucket == 1
        is_run = self.bucket >= 2
        is_moving = ~is_stop

        # Smooth acceleration reference only for reward when launching from rest; actor still sees constant cmd
        acc_ticks = round(self.cfg.acc_ramp_s / POLICY_DT)
        ramp = _smoothstep(self.seg_elapsed.float() / max(1, acc_ticks))
        v_ref = torch.where(self.seg_from_rest, (0.12 + (vx_cmd - 0.12) * ramp).clamp_max(vx_cmd), vx_cmd)

        v_tgt = v_ref + torch.where(is_run, 0.035, 0.0)
        sigma_v = 0.42 - 0.24 * self.progress
        err_sq = (vx - v_tgt).square() + vy.square()
        zero_err_sq = v_tgt.square()
        vel_track = (
            0.42 * (torch.exp(-err_sq / (sigma_v**2)) - torch.exp(-zero_err_sq / (sigma_v**2)))
            + 0.48 * torch.exp(-err_sq / (0.11**2))
            - 0.75 * torch.where(is_run & (self.seg_elapsed >= 35), ((v_tgt - vx).clamp_min(0.0) / 0.16).clamp(0.0, 1.0), 0.0)
            - 0.35 * torch.where(is_run & (self.seg_elapsed >= 20), (vy.abs() / 0.10).clamp(0.0, 1.5), 0.0)
        )
        vel_progress = 0.28 * (vx / v_tgt.clamp_min(0.15)).clamp(-0.5, 1.0)

        yaw_err = _finite(_yaw(w.qpos[:, 3:7]) - self.desired_yaw)
        yaw_err = torch.atan2(yaw_err.sin(), yaw_err.cos())
        ang_yaw_err = (self.ema_ang_body[:, 2] - wz_cmd).square()
        ang_yaw_abs = (self.ema_ang_body[:, 2] - wz_cmd).abs()
        heading_bonus = 0.22 * torch.exp(-(yaw_err.square()) / (0.08**2)) * (vx >= 0.20).float()
        heading_pen = (
            -0.45 * (yaw_err / 0.14).square().clamp_max(2.0)
            - 0.65 * (yaw_err.abs() / 0.08).clamp(0.0, 2.0)
            - 0.25 * ang_yaw_err.clamp_max(2.0)
            - 0.50 * ang_yaw_abs.clamp_max(1.5)
        )

        # Strict forward_gate: ZERO positive gait/flight/SLIP reward whenever vx < 0.35 m/s or collapsing posture!
        posture_gate = ((up_cos - 0.84) / 0.12).clamp(0.0, 1.0) * ((com_now[:, 2] - 0.255) / 0.035).clamp(0.0, 1.0)
        speed_frac = ((vx - self.cfg.min_run_gate_speed) / (v_tgt - self.cfg.min_run_gate_speed).clamp_min(0.20)).clamp(0.0, 1.0)
        forward_gate = (
            speed_frac
            * posture_gate
            * (vx >= self.cfg.min_run_gate_speed).float()
            * (vx_inst >= 0.25).float()
            * is_run.float()
        )
        # Smooth penalty ramp above 0.25 m/s avoids step-function walls at 0.35 / 0.45 m/s
        run_pen_gate = ((vx - 0.25) / 0.25).clamp(0.0, 1.0) * is_run.float()
        # Walk ramp (0.40 m/s) uses simple alternating stepping without forcing bilateral flight
        walk_gate = (vx / 0.40).clamp(0.0, 1.0) * (vx >= 0.18).float() * is_walk.float()

        # Phase-clock synchronization (symmetric under phase -> phase + pi, left <-> right, anti-hop!)
        clr_last = clr_all[:, -1]
        fz_last = fz_all[:, -1]
        l_air = (fz_last[:, 0] <= f_thr) & (clr_last[:, 0] > c_thr)
        r_air = (fz_last[:, 1] <= f_thr) & (clr_last[:, 1] > c_thr)
        l_grnd = fz_last[:, 0] > self.cfg.stance_force_threshold_n
        r_grnd = fz_last[:, 1] > self.cfg.stance_force_threshold_n
        left_on_last = fz_last[:, 0] > f_thr
        right_on_last = fz_last[:, 1] > f_thr
        both_grnd = l_grnd & r_grnd
        both_free = (~left_on_last) & (~right_on_last)
        sin_ph = self.phase.sin()
        r_swing_rew = (
            (l_grnd & (~right_on_last)).float() * (0.18 + 0.24 * (clr_last[:, 1] / 0.042).clamp(0.0, 1.0))
            + both_free.float() * 0.08
            - (both_grnd | (r_grnd & (~l_grnd))).float() * 0.20
        )
        l_swing_rew = (
            (r_grnd & (~left_on_last)).float() * (0.18 + 0.24 * (clr_last[:, 0] / 0.042).clamp(0.0, 1.0))
            + both_free.float() * 0.08
            - (both_grnd | (l_grnd & (~r_grnd))).float() * 0.20
        )
        crossing_air = (
            0.10 * bilat_air_substeps
            - 0.12 * double_supp_substeps
        )
        w_r = ((sin_ph - 0.15) / 0.25).clamp(0.0, 1.0)
        w_l = ((-sin_ph - 0.15) / 0.25).clamp(0.0, 1.0)
        w_air = (1.0 - w_r - w_l).clamp(0.0, 1.0)
        phase_sync = w_r * r_swing_rew + w_l * l_swing_rew + w_air * crossing_air

        # Swing knee flexion bonus (unlocks bird-leg knee fold up to ~80 deg vs 52.7 deg lock)
        swing_l = (~l_grnd)
        swing_r = (~r_grnd)
        swing_knee_bonus = 0.18 * (
            swing_r.float() * ((knee_abs[:, 0] - 0.55) / 0.70).clamp(0.0, 1.0)
            + swing_l.float() * ((knee_abs[:, 1] - 0.55) / 0.70).clamp(0.0, 1.0)
        )

        double_supp_pen = -0.70 * (double_supp_substeps / SUBSTEPS) * run_pen_gate

        got_clean_air = clean_20ms_events > 0
        self.flight_ema.lerp_(got_clean_air.float(), 0.05)
        bilat_air_sym = (self.air_l_ema * self.air_r_ema).sqrt().clamp(0.0, 1.0)
        flight_vel_bonus = (
            1.00
            * (torch.exp(-err_sq / (sigma_v**2)) - torch.exp(-zero_err_sq / (sigma_v**2))).clamp_min(0.0)
            * ((vx - 0.45) / 0.20).clamp(0.0, 1.0)
            * (bilat_air_sym / 0.45).clamp(0.0, 1.0)
        )

        run_gait_total = (
            forward_gate * (
                flight_sub_reward.clamp_min(0.0)
                + flight_td_pos
                + slip_spring_pos
                + phase_sync.clamp_min(0.0)
                + swing_knee_bonus
                + flight_vel_bonus
                + 0.14 * (stance_firm_substeps / SUBSTEPS)
            )
            + is_run.float() * (flight_sub_reward.clamp_max(0.0) + phase_sync.clamp_max(0.0))
            + run_pen_gate * (-flight_td_pen - slip_spring_pen)
            + double_supp_pen
        )

        walk_gait_total = walk_gate * (phase_sync + 0.08 * (bilat_air_substeps == 0).float())

        # Stall penalty during moving commands after 0.8s launch window
        double_stall = (self.stance_seconds > 0.32).all(dim=1)
        too_slow = torch.where(is_run, vx < 0.30, vx < 0.15)
        stall_pen = torch.where(
            is_moving & (self.seg_elapsed >= 40) & (double_stall | too_slow),
            -0.30,
            0.0,
        )

        upright_rew = (
            0.80
            * ((up_cos - 0.78) / 0.22).clamp(0.0, 1.0)
            * ((com_now[:, 2] - 0.235) / 0.055).clamp(0.0, 1.0)
        )
        move_reward = (
            vel_track + vel_progress + heading_bonus + heading_pen + run_gait_total + walk_gait_total + stall_pen + upright_rew
        )

        # ------------------------------------------------------------------
        # Controlled Stop Reward (bucket == 0 -> v <= 0.04 m/s, bilateral)
        # ------------------------------------------------------------------
        bilateral_st = (fz_last > self.cfg.stance_force_threshold_n).all(dim=1)
        speed_xy_norm = vel_world[:, :2].norm(dim=1)
        ang_norm = ang_body.norm(dim=1)
        qd_legs = _finite(w.qvel.index_select(1, self.vadr[6:]))
        com_above_feet = com_now[:, 2] - w.foot_pos[:, :, 2].mean(dim=1)
        z_err_stand = (com_above_feet - self.stand_com_above_foot).abs()

        # Track 4s stop hold completion & drift
        settle_tick = round(1.0 / POLICY_DT)
        self.stop_anchor_xy = torch.where(
            (is_stop & (self.seg_elapsed == settle_tick))[:, None],
            com_now[:, :2],
            self.stop_anchor_xy,
        )
        stop_drift = (com_now[:, :2] - self.stop_anchor_xy).norm(dim=1)
        drift_pen = torch.where(
            is_stop & (self.seg_elapsed > settle_tick),
            25.0 * (stop_drift - 0.004).clamp(0.0, 0.25)
            + 80.0 * (stop_drift - 0.020).clamp(0.0, 0.20).square(),
            0.0,
        )
        sin_tilt = (w.torso_rot[:, 2, 0].square() + w.torso_rot[:, 2, 1].square()).sqrt()
        com_over_feet_xy = (com_now[:, :2] - w.foot_pos[:, :, :2].mean(dim=1)).norm(dim=1)
        swing_clr_max = clr_last.amax(dim=1)
        v_stop_ref = 0.75 * (1.0 - self.seg_elapsed.float() / 32.0).clamp(0.0, 1.0)
        stop_ramp = is_stop & (self.seg_elapsed < 34)
        stop_late = is_stop & (self.seg_elapsed >= 34)
        stop_reward = (
            0.55 * bilateral_st.float()
            + 0.45 * torch.exp(-speed_xy_norm.square() / (0.35**2))
            + torch.where(
                stop_ramp,
                0.45 * torch.exp(-(speed_xy_norm - v_stop_ref).square() / (0.14**2)),
                0.65 * torch.exp(-speed_xy_norm.square() / (0.05**2))
                + 0.85 * torch.exp(-speed_xy_norm.square() / (0.020**2)),
            )
            + 0.25 * torch.exp(-ang_norm.square() / (0.18**2))
            + 0.50 * torch.exp(-sin_tilt.square() / (0.045**2))
            + 0.35 * ((up_cos - 0.94) / 0.06).clamp(0.0, 1.0)
            + 0.20 * torch.exp(-((z_err_stand - 0.008).clamp_min(0.0)).square() / (0.025**2))
            - 6.00 * sin_tilt.clamp_max(0.50)
            - 1.00 * z_err_stand.clamp_max(0.10)
            - torch.where(stop_late, 4.50 * (com_over_feet_xy - 0.020).clamp(0.0, 0.20), 0.0)
            - 0.45 * ang_norm.clamp_max(2.0)
            - 1.05 * (~bilateral_st).float()
            - 0.55 * (swing_clr_max / 0.06).clamp(0.0, 1.0)
            - 0.08 * qd_legs.square().mean(dim=1).clamp_max(4.0)
            - 0.20 * speed_xy_norm.clamp_max(1.2)
            - torch.where(stop_late, 2.00 * ((speed_xy_norm - 0.022) / 0.035).clamp(0.0, 1.0), 0.0)
            - 0.25 * (q_legs[:, 8] + q_legs[:, 14]).square().clamp_max(1.0)
            - drift_pen
        )
        stop_ok_tick = is_stop & healthy & bilateral_st & (speed_xy_norm <= 0.04) & (ang_norm <= 0.10)
        self.stop_settled_ticks = torch.where(stop_ok_tick, self.stop_settled_ticks + 1, 0)

        # ------------------------------------------------------------------
        # Hardware Protection & Regularization Penalties
        # (Gentle early factor preserves positive exploration at init; ramps to 1.0 for clean sim2real)
        # ------------------------------------------------------------------
        hw_w = 0.15 + 0.85 * self.progress

        # 1) 24V 221W per-leg guard clip penalty: 1 - leg_gain
        leg_gain = _finite(w.leg_gain).clamp(0.0, 1.0)
        leg_clip = 1.0 - leg_gain
        pen_leg_clip = hw_w * (0.55 * leg_clip.mean((1, 2)) + 0.45 * leg_clip.amax((1, 2)))

        # 2) |tau_ankle_roll| > 2.0 Nm penalty
        q_ar = q_legs[:, self.ar_idx]
        qd_ar = _finite(w.qvel.index_select(1, self.vadr[self.ar_idx]))
        tau_ar = (self.kp_ar * (target[:, self.ar_idx] - q_ar) - self.kd_ar * qd_ar).clamp(-7.0, 7.0)
        ar_over = (tau_ar.abs() - 2.0).clamp_min(0.0)
        pen_ar_tau = hw_w * (0.06 * ar_over.square().mean(dim=1) + 0.03 * ar_over.mean(dim=1))

        # 3) Strong stance 221W leg clip (5.20x), stance/swing knee speed guards, and |qd_ankle_pitch| > 3.85 guards
        qd_ap = _finite(w.ankle_speed[:, :, [0, 2]]).abs()
        ap_over = (qd_ap - 3.85).clamp_min(0.0)
        ap_peak_over = (qd_ap.amax(dim=(1, 2)) - 3.85).clamp_min(0.0)
        stance_sub = (fz_all > 5.0).to(dtype=fz_all.dtype)
        stance_foot = stance_sub.mean(dim=1)
        qd_knee = _finite(w.qvel.index_select(1, self.vadr[self.knee_idx])).abs()
        knee_stance_over = ((qd_knee - 4.9).clamp(0.0, 2.5) * stance_foot).sum(dim=1)
        knee_swing_over = ((qd_knee - 4.9).clamp(0.0, 2.5) * (1.0 - stance_foot)).sum(dim=1)
        stance_leg_clip = ((1.0 - _finite(w.leg_gain).clamp(0.0, 1.0)) * stance_sub).mean(dim=1).sum(dim=1)
        pen_ap_spd = hw_w * (
            0.35 * ap_over.square().mean((1, 2))
            + 0.16 * ap_over.mean((1, 2))
            + 0.28 * ap_peak_over.clamp_max(1.5)
            + 0.50 * knee_stance_over
            + 0.80 * knee_swing_over
            + 5.20 * stance_leg_clip
        )

        # 4) Joint ROM-margin guard (knees away from 0.0 stop at ALL ticks, hip_yaw +-0.25, ankle_roll +-0.419)
        target_knee_abs = target[:, self.knee_idx].abs()
        knee_guard = ((0.14 - knee_abs) / 0.14).clamp(0.0, 1.0).sum(dim=1)
        knee_tgt_guard = ((0.16 - target_knee_abs) / 0.16).clamp(0.0, 1.0).sum(dim=1)
        stop_knee_guard = ((0.30 - knee_abs) / 0.30).clamp(0.0, 1.0).sum(dim=1)
        stop_knee_tgt_guard = ((0.35 - target_knee_abs) / 0.35).clamp(0.0, 1.0).sum(dim=1)
        stop_knee_flex = ((knee_abs - 1.25) / 0.35).clamp(0.0, 1.0).sum(dim=1)
        stop_knee_flex_tgt = ((target_knee_abs - 1.20) / 0.35).clamp(0.0, 1.0).sum(dim=1)
        run_knee_flex = ((knee_abs - 1.45) / 0.35).clamp(0.0, 1.0).sum(dim=1)
        ap_guard = (
            ((q_legs[:, 10] - 0.40) / 0.18).clamp(0.0, 1.0)
            + ((-0.40 - q_legs[:, 16]) / 0.18).clamp(0.0, 1.0)
            + ((-0.68 - q_legs[:, 10]) / 0.20).clamp(0.0, 1.0)
            + ((q_legs[:, 16] - 0.68) / 0.20).clamp(0.0, 1.0)
        )
        ap_tgt_guard = (
            ((target[:, 10] - 0.40) / 0.18).clamp(0.0, 1.0)
            + ((-0.40 - target[:, 16]) / 0.18).clamp(0.0, 1.0)
        )
        ar_q_guard = ((q_ar.abs() - 0.14) / 0.15).clamp(0.0, 1.0).sum(dim=1)
        ar_tgt_guard = ((target[:, self.ar_idx].abs() - 0.15) / 0.15).clamp(0.0, 1.0).sum(dim=1)
        ar_center = q_ar.square().sum(dim=1)
        hy_q_guard = (
            ((q_legs[:, 6] - 0.07) / 0.16).clamp(0.0, 1.0)
            + ((-0.07 - q_legs[:, 12]) / 0.16).clamp(0.0, 1.0)
        )
        hy_tgt_guard = (
            ((target[:, 6] - 0.08) / 0.15).clamp(0.0, 1.0)
            + ((-0.08 - target[:, 12]) / 0.15).clamp(0.0, 1.0)
        )
        hy_center = q_legs[:, [6, 12]].square().sum(dim=1)
        pen_knee_stop = (
            torch.where(
                is_stop,
                2.40 * stop_knee_guard
                + 1.60 * stop_knee_tgt_guard
                + 6.00 * stop_knee_flex
                + 4.00 * stop_knee_flex_tgt
                + 2.40 * ap_guard
                + 1.60 * ap_tgt_guard
                + 2.00 * hy_q_guard
                + 1.35 * hy_tgt_guard
                + 0.70 * hy_center
                + 3.60 * ar_q_guard
                + 2.40 * ar_tgt_guard
                + 1.60 * ar_center,
                torch.where(
                    is_run,
                    (0.55 + 0.30 * self.progress) * knee_guard
                    + 0.50 * knee_tgt_guard
                    + 0.80 * run_knee_flex,
                    0.0,
                )
                + 0.60 * ap_guard
                + 1.80 * hy_q_guard
                + 1.15 * hy_tgt_guard
                + 0.60 * hy_center
                + 1.25 * ar_q_guard
                + 0.85 * ar_tgt_guard
                + 0.55 * ar_center,
            )
        )

        # 5) ROM (>0.0003 rad), self-pen (<-1e-6 m), thermal, slip, smoothness, quiet upper-body
        rom_excess = (rom - 0.0003).clamp_min(0.0)
        pen_rom = 0.65 * (rom_excess / 0.0007).clamp(0.0, 1.0) + 1.50 * ((rom - 0.001) / 0.004).clamp(0.0, 1.0)
        spen_excess = (-self_pen - 1e-6).clamp_min(0.0)
        pen_spen = 1.60 * (spen_excess / 0.0005).clamp(0.0, 1.0)
        pen_therm = 1.20 * (_finite(w.thermal) - 0.62).clamp_min(0.0).square().sum(dim=1)
        slip = (fz_all.clamp_min(0.0) * _finite(w.slip_speed).clamp_min(0.0)).sum((1, 2)) / fz_all.clamp_min(0.0).sum((1, 2)).clamp_min(1.0)
        pen_slip = torch.where(
            is_moving,
            hw_w * 0.55 * (slip - 0.02).clamp(0.0, 1.0),
            0.22 * (slip - 0.025).clamp(0.0, 1.0),
        )
        # Soft-landing impact guard: curb extreme rigid slaps (> 2.6*W peak) while preserving running reward margin
        fz_peak = fz_all.clamp_min(0.0).amax(dim=(1, 2))
        impact_over = (fz_peak - 2.6 * self.weight) / (2.4 * self.weight).clamp_min(1.0)
        pen_impact = torch.where(
            is_run,
            hw_w * 1.20 * impact_over.clamp(0.0, 1.0),
            0.0,
        )

        # Moderate amax rate/jerk guard: suppress 10+ deg/20ms single-joint snaps without starving running reward
        delta_leg = (target_delta[:, self.leg_idx] / 0.12).square()
        acc_leg = (target_acc[:, self.leg_idx] / 0.08).square()
        delta_scale = torch.where(is_run, 0.15, 0.04 + 0.04 * self.progress)
        acc_scale = torch.where(is_run, 0.08, 0.01 + 0.02 * self.progress)
        pen_smooth = (
            delta_scale * (delta_leg.amax(dim=1).clamp_max(9.0) + 0.35 * delta_leg.mean(dim=1))
            + acc_scale * (acc_leg.amax(dim=1).clamp_max(9.0) + 0.35 * acc_leg.mean(dim=1))
        )
        upper_q = q_legs[:, :6] - self.neutral[:6]
        upper_qd = _finite(w.qvel.index_select(1, self.vadr[:6]))
        upper_w = 0.30 + 0.70 * self.progress
        kp_up = q_legs.new_tensor([25.0, 80.0, 80.0, 20.0, 2.0])
        kd_up = q_legs.new_tensor([0.4, 1.2, 1.2, 0.25, 0.02])
        cont_up = q_legs.new_tensor([1.2, 3.5, 8.0, 2.5, 0.14])
        tau_up = kp_up * (target[:, :5] - q_legs[:, :5]) - kd_up * upper_qd[:, :5]
        neck_pitch_guard = ((-0.16 - q_legs[:, 1]) / 0.08).clamp(0.0, 1.0).square()
        neck_tau_over = ((tau_up[:, 1].abs() - 1.5) / 1.5).clamp_min(0.0).square()
        up_tau_over = ((tau_up.abs() / cont_up) - 0.50).clamp_min(0.0).square().sum(dim=1)
        pen_upper = upper_w * (
            0.35 * upper_q.square().sum(dim=1)
            + 0.02 * upper_qd.square().sum(dim=1)
            + 0.06 * (target_delta[:, :5] / 0.10).square().sum(dim=1)
            + 0.65 * up_tau_over
            + 1.20 * neck_tau_over
            + 1.80 * neck_pitch_guard
        )

        total_pen = (
            pen_leg_clip
            + pen_ar_tau
            + pen_ap_spd
            + pen_knee_stop
            + pen_rom
            + pen_spen
            + pen_therm
            + pen_slip
            + pen_impact
            + pen_smooth
            + pen_upper
        )

        healthy_reward = torch.where(is_stop, stop_reward, move_reward) - total_pen
        reward = torch.where(healthy, _finite(healthy_reward), torch.full_like(healthy_reward, self.cfg.fail_penalty))

        # Advance counters & history
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)
        self.age.add_(1)
        self.seg_elapsed.add_(1)
        self.seg_ticks_left.sub_(1)

        # Check segment transitions vs episode timeout
        seg_ended = healthy & (self.seg_ticks_left <= 0)
        last_stage = torch.where(self.episode_mode == 1, 2, torch.where(self.episode_mode == 0, 1, 0))
        timeout = seg_ended & (self.seg_stage >= last_stage)
        done = failed | timeout

        # Stats (keys ending in _mean are averaged across num_envs * horizon by ppo_loop.py)
        active_run = healthy & is_run
        vx_mean_val = vx_inst[active_run].mean() if bool(active_run.any()) else torch.zeros((), device=self.dev)
        ema_vx_mean_val = vx[active_run].mean() if bool(active_run.any()) else torch.zeros((), device=self.dev)

        stats = {
            "vx_mean": vx_mean_val.expand(self.num_envs),
            "ema_vx_mean": ema_vx_mean_val.expand(self.num_envs),
            "reward_mean": reward,
            "flight_substeps": bilat_air_substeps.sum(),
            "clean_20ms_flights": clean_20ms_events.sum(),
            "clean_20ms_l": clean_20ms_l.sum(),
            "clean_20ms_r": clean_20ms_r.sum(),
            "opp_td_events": opp_td_events.sum(),
            "same_td_events": same_td_events.sum(),
            "slip_spring_pass": slip_spring_pass.sum(),
            "slip_pass_l": slip_pass_l.sum(),
            "slip_pass_r": slip_pass_r.sum(),
            "slip_vault_fail": slip_vault_fail.sum(),
            "knee_max_deg_mean": torch.rad2deg(knee_abs.amax(dim=1)),
            "leg_clip_solves": (leg_clip > 1e-4).sum(),
            "ap_over_42_solves": (qd_ap > 4.2).sum(),
            "ar_tau_over_2_ticks": (tau_ar.abs() > 2.0).sum(),
            "rom_over_001_ticks": (rom > 0.001).sum(),
            "thermal_over_85_ticks": (_finite(w.thermal).amax(dim=1) >= 0.85).sum(),
            "failed_count": failed.sum(),
            "timeout_count": timeout.sum(),
            "stop_active_mean": is_stop.float(),
            "stop_settled_ticks_mean": (self.stop_settled_ticks > 0).float(),
        }

        terminal_obs = self.observe()

        # Advance multi-segment episodes that haven't finished yet
        advance_seg = seg_ended & (~done)
        if bool(advance_seg.any()):
            adv_idx = advance_seg.nonzero().flatten()
            for st_val in (1, 2):
                sub = adv_idx[(self.seg_stage[adv_idx] + 1) == st_val]
                if len(sub):
                    self._configure_segment(sub, stage=st_val)

        self.reset(done)
        self._write_command()
        next_obs = self.observe()
        return next_obs, terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        return {
            "world": self.world.snapshot(),
            "progress": self.progress,
            "rng": self.rng.get_state(),
            "fields": {k: getattr(self, k).clone() for k in self._STATE_FIELDS},
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.world.restore(state["world"])
        self.set_progress(state["progress"])
        self.rng.set_state(state["rng"].cpu())
        fields = state.get("fields", state)
        for k in self._STATE_FIELDS:
            if k in fields:
                getattr(self, k).copy_(fields[k].to(self.dev))
