"""GPU Curriculum Standup PPO Task (266-D -> 18-D V2 ABI, mode='recover' + 'stand' hold)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from tensordict import TensorDict
import torch

from ...plant import POLICY_DT, SUBSTEPS
from ...policy import BEAK_AXIS, COMMAND_DIM, FRAME_DIM, HISTORY, MODES, N_JOINTS, body_vector, student_frame
from ..common.abi import NON_CYCLIC_CLOCK, UnifiedTargets, make_v2_observation
from .fixtures import CORNERS, DEFAULT_FIXTURES_PATH, DIRECTIONS_LIST, load_standup_fixtures

RECOVER_MODE_IDX = MODES.index("recover")
STAND_MODE_IDX = MODES.index("stand")
STAND_ROOT_Z = 0.015
STAND_COM_Z = 0.3285
HB_FORCE_LIMIT_N = 5.0
HB_PERSIST_SUBSTEPS = 10  # 10 * 5ms = 50 ms
STAND_STABLE_SUBSTEPS = 100  # 100 * 5ms = 0.5 s continuous upright recovery before mode -> stand

# Full command-range action scale unlocking hip_pitch +-2.85, knee +-1.99, head -1.60, neck_pitch +1.00
# while keeping small roll/yaw axes gentle during early exploration
STANDUP_FULL_SCALE: tuple[float, ...] = (
    0.45, 0.95, 0.42, 1.50, 0.35, 0.65,
    0.36, 0.41, 2.80, 1.94, 0.86, 0.35,
    0.36, 0.41, 2.80, 1.94, 0.86, 0.35,
)


def _curriculum_weights(level: float) -> tuple[float, float, float, float]:
    """Performance-gated reverse-curriculum mixture retaining Tier 0/1/2 anchor throughout."""
    lv = min(1.0, max(0.0, float(level)))
    if lv < 0.35:
        t = lv / 0.35
        a, b = (0.25, 0.35, 0.25, 0.15), (0.12, 0.23, 0.32, 0.33)
    elif lv < 0.70:
        t = (lv - 0.35) / 0.35
        a, b = (0.12, 0.23, 0.32, 0.33), (0.07, 0.10, 0.20, 0.63)
    else:
        t = (lv - 0.70) / 0.30
        a, b = (0.07, 0.10, 0.20, 0.63), (0.05, 0.06, 0.14, 0.75)
    w = tuple(ai + t * (bi - ai) for ai, bi in zip(a, b, strict=True))
    s = sum(w)
    return tuple(v / s for v in w)  # type: ignore[return-value]


def _quat_mul_batch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


class StandupTask:
    """Vectorized 4096-env Standup curriculum PPO task with strict head+beak protection."""

    def __init__(
        self,
        world: Any,
        *,
        fixtures_path: Path | str = DEFAULT_FIXTURES_PATH,
        episode_s: float = 12.0,
        action_gain: float = 0.34,
        seed: int = 17,
        yaw_augment: bool = True,
        rom_tol_floor: float = 0.030,
    ) -> None:
        self.world = world
        self.dev = torch.device(world.device)
        self.num_envs = int(world.num_envs)
        self.episode_ticks = max(1, round(float(episode_s) / POLICY_DT))
        self.yaw_augment = bool(yaw_augment)
        self.rom_tol_floor = float(rom_tol_floor)
        self.rng = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.progress = 0.0
        self.curr_level = 0.0

        self.actions = UnifiedTargets(
            world.spec,
            skill="standup",
            action_gain=action_gain,
            scale=STANDUP_FULL_SCALE,
        ).to(self.dev)
        self.neutral = self.actions.neutral
        self.qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long, device=self.dev)
        self.vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long, device=self.dev)
        self.hard_lo = torch.as_tensor(world.spec.hard_ranges[:, 0], dtype=torch.float32, device=self.dev)
        self.hard_hi = torch.as_tensor(world.spec.hard_ranges[:, 1], dtype=torch.float32, device=self.dev)

        # Map each env to corner_id in {0: light/cold, 1: light/hot, 2: heavy/cold, 3: heavy/hot}
        corner_map = {c: idx for idx, c in enumerate(CORNERS)}
        env_corners = [corner_map[(m, bool(h))] for m, h, _ in world.cases]
        self.env_corner = torch.tensor(env_corners, dtype=torch.long, device=self.dev)

        # Load settled fixture bank onto GPU
        bank = load_standup_fixtures(fixtures_path)
        self.fix_qpos = torch.as_tensor(bank["qpos"], dtype=torch.float32, device=self.dev)
        self.fix_qvel = torch.as_tensor(bank["qvel"], dtype=torch.float32, device=self.dev)
        self.fix_thermal = torch.as_tensor(bank["thermal"], dtype=torch.float32, device=self.dev)
        self.fix_init_hb = torch.as_tensor(bank["init_hb"], dtype=torch.float32, device=self.dev)
        self.fix_init_excess = torch.as_tensor(bank["init_excess"], dtype=torch.float32, device=self.dev)
        self.fix_init_sp = torch.as_tensor(bank["init_self_pen"], dtype=torch.float32, device=self.dev)
        self.fix_tier = torch.as_tensor(bank["tier"], dtype=torch.long, device=self.dev)
        self.fix_dir = torch.as_tensor(bank["dir_id"], dtype=torch.long, device=self.dev)
        self.fix_corner = torch.as_tensor(bank["corner_id"], dtype=torch.long, device=self.dev)

        self.idx_table: list[list[torch.Tensor]] = []
        clean_beak = self.fix_init_excess[:, BEAK_AXIS] <= 0.001
        for cid in range(4):
            row_list: list[torch.Tensor] = []
            for tid in range(4):
                matches = ((self.fix_corner == cid) & (self.fix_tier == tid) & clean_beak).nonzero().flatten()
                if matches.numel() == 0:
                    matches = ((self.fix_corner == cid) & (self.fix_tier == tid)).nonzero().flatten()
                if matches.numel() == 0:
                    matches = (self.fix_corner == cid).nonzero().flatten()
                row_list.append(matches)
            self.idx_table.append(row_list)

        n = self.num_envs
        self.age = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.tier = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.dir_id = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.init_xipos_z = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.init_hb = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.init_excess = torch.zeros((n, N_JOINTS), dtype=torch.float32, device=self.dev)
        self.passive_free = torch.ones((n, N_JOINTS), dtype=torch.bool, device=self.dev)
        self.init_self_pen = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.self_pen_cleared = torch.ones(n, dtype=torch.bool, device=self.dev)

        self.hb_low_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hb_high_rise_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hb_unloaded = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.has_risen = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.hb_after_rise_low_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hb_after_rise_ok = torch.zeros(n, dtype=torch.bool, device=self.dev)

        self.best_com_z = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.best_up = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.has_rolled_up = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.stand_stable_substeps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.in_stand_mode = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.ep_rom_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ep_sp_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ep_max_rom = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.ep_max_sp_viol = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.ep_rom_sum = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.ep_sp_sum = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.tier_stand_ema = torch.zeros(4, dtype=torch.float32, device=self.dev)
        self.tier_up85_ema = torch.zeros(4, dtype=torch.float32, device=self.dev)
        self.dir_rom_cap = torch.full((4,), max(0.11, self.rom_tol_floor), dtype=torch.float32, device=self.dev)
        self.dir_sp_cap = torch.full((4,), 0.0028, dtype=torch.float32, device=self.dev)
        self.dir_finish_ema = torch.full((4,), 0.80, dtype=torch.float32, device=self.dev)
        self.dir_sp_tol = torch.full((4,), 0.00065, dtype=torch.float32, device=self.dev)
        self.dir_sp_finish_ema = torch.full((4,), 0.88, dtype=torch.float32, device=self.dev)
        self.dir_up85_ema = torch.full((4,), 0.85, dtype=torch.float32, device=self.dev)

        self.prev_com = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.com_vel = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.history = torch.zeros((n, HISTORY, FRAME_DIM), dtype=torch.float32, device=self.dev)
        self.command = torch.zeros((n, COMMAND_DIM), dtype=torch.float32, device=self.dev)
        self.clock = torch.tensor(NON_CYCLIC_CLOCK, dtype=torch.float32, device=self.dev).expand(n, 2)
        self.previous = torch.zeros((n, N_JOINTS), dtype=torch.float32, device=self.dev)
        self.last_target = self.neutral.repeat(n, 1)
        self.prev_target_delta = torch.zeros((n, N_JOINTS), dtype=torch.float32, device=self.dev)

        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def set_progress(self, frac: float) -> None:
        self.progress = min(1.0, max(0.0, float(frac)))

    def _frame(self) -> torch.Tensor:
        w = self.world
        return student_frame(w.qpos, w.qvel, self.previous, self.qadr, self.vadr, self.neutral)

    def _update_command(self, mask: torch.Tensor) -> None:
        if not bool(mask.any()):
            return
        self.command[mask] = 0.0
        stand_f = self.in_stand_mode[mask].float()
        self.command[mask, STAND_MODE_IDX] = stand_f
        self.command[mask, RECOVER_MODE_IDX] = 1.0 - stand_f

    def actor_obs(self) -> torch.Tensor:
        return make_v2_observation(self.history, self.command, self.clock).nan_to_num()

    def observe(self) -> TensorDict:
        w = self.world
        # Privileged critic state (cleanly normalized, zero actor leakage)
        rel_feet = (w.foot_pos - w.torso_com[:, None, :]).reshape(self.num_envs, 6)
        up = w.torso_rot[:, 2, 2:3]
        torso_z_axes = w.torso_rot[:, :, 2]  # world +Z in body frame (gravity proxy)
        hb_last = w.head_bill_force[:, -1:] / 50.0
        other_last = w.other_force[:, -1:] / 50.0
        head_z_last = w.head_z[:, -1:]
        foot_load_last = w.foot_load[:, -1, :] / 100.0
        clearance_last = w.clearance[:, -1, :]
        dz_xipos = (w.torso_xipos[:, 2] - self.init_xipos_z)[:, None]
        flags = torch.stack(
            (
                self.hb_unloaded.float(),
                self.has_risen.float(),
                self.in_stand_mode.float(),
                self.tier.float() / 3.0,
                self.dir_id.float() / 3.0,
                w.friction_scale,
                (0.40 * self.ep_rom_sum + 10.0 * self.ep_max_rom).clamp_max(4.0),
                (self.ep_sp_sum * 100.0 + self.ep_max_sp_viol * 500.0).clamp_max(4.0),
            ),
            dim=1,
        )
        priv = torch.cat(
            (
                w.torso_com,
                dz_xipos,
                self.com_vel,
                up,
                torso_z_axes,
                w.qvel[:, 3:6] * 0.2,
                rel_feet,
                w.foot_up,
                foot_load_last,
                clearance_last,
                hb_last,
                other_last,
                head_z_last,
                w.thermal,
                flags,
            ),
            dim=1,
        ).nan_to_num()
        return TensorDict({"actor": self.actor_obs(), "privileged": priv}, batch_size=[self.num_envs])

    @torch.no_grad()
    def reset(self, mask: torch.Tensor) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m_count = int(idx.numel())

        probs = torch.tensor(_curriculum_weights(self.curr_level), dtype=torch.float32, device=self.dev)
        tiers_sel = torch.multinomial(probs, m_count, replacement=True)
        corners_sel = self.env_corner[idx]

        sel_rows = torch.empty(m_count, dtype=torch.long, device=self.dev)
        for cid in range(4):
            c_mask = corners_sel == cid
            if not bool(c_mask.any()):
                continue
            for tid in range(4):
                ct_mask = c_mask & (tiers_sel == tid)
                if not bool(ct_mask.any()):
                    continue
                pool = self.idx_table[cid][tid]
                pick = torch.randint(0, int(pool.numel()), (int(ct_mask.sum().item()),), device=self.dev, generator=self.rng)
                sel_rows[ct_mask] = pool[pick]

        q_sub = self.fix_qpos[sel_rows].clone()
        v_sub = self.fix_qvel[sel_rows].clone()
        th_sub = self.fix_thermal[sel_rows].clone()

        if self.yaw_augment:
            dyaw = (torch.rand(m_count, device=self.dev, generator=self.rng) * 2.0 - 1.0) * math.pi
            half = 0.5 * dyaw
            q_yaw = torch.stack((torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)), dim=-1)
            q_sub[:, 3:7] = _quat_mul_batch(q_yaw, q_sub[:, 3:7])
            c = torch.cos(dyaw)
            s = torch.sin(dyaw)
            vx, vy = v_sub[:, 0].clone(), v_sub[:, 1].clone()
            v_sub[:, 0] = c * vx - s * vy
            v_sub[:, 1] = s * vx + c * vy

        poses = self.world.qpos.clone()
        vels = self.world.qvel.clone()
        therms = self.world.thermal.clone()
        poses[idx] = q_sub
        vels[idx] = v_sub
        therms[idx] = th_sub
        self.world.reset_with_thermal(mask, poses, vels, thermal=therms)

        self.age[idx] = 0
        self.tier[idx] = self.fix_tier[sel_rows]
        self.dir_id[idx] = self.fix_dir[sel_rows]
        self.init_xipos_z[idx] = self.world.torso_xipos[idx, 2]
        self.init_hb[idx] = self.fix_init_hb[sel_rows]
        self.init_excess[idx] = self.fix_init_excess[sel_rows]
        self.passive_free[idx] = self.init_excess[idx] <= 0.001
        self.init_self_pen[idx] = self.fix_init_sp[sel_rows]
        self.self_pen_cleared[idx] = self.init_self_pen[idx] >= -1e-6

        self.hb_low_streak[idx] = 0
        self.hb_high_rise_streak[idx] = 0
        self.hb_unloaded[idx] = self.init_hb[idx] < 2.0
        self.has_risen[idx] = False
        self.hb_after_rise_low_streak[idx] = 0
        self.hb_after_rise_ok[idx] = False

        self.best_com_z[idx] = self.world.torso_com[idx, 2]
        self.best_up[idx] = self.world.torso_rot[idx, 2, 2]
        self.has_rolled_up[idx] = self.world.torso_rot[idx, 2, 2] >= 0.45
        self.stand_stable_substeps[idx] = 0
        self.ep_rom_clean[idx] = True
        self.ep_sp_clean[idx] = True
        self.ep_max_rom[idx] = 0.0
        self.ep_max_sp_viol[idx] = 0.0
        self.ep_rom_sum[idx] = 0.0
        self.ep_sp_sum[idx] = 0.0

        # 70% of Tier 0 near-standing starts train directly in mode='stand'; all others start in mode='recover'
        stand_roll = torch.rand(m_count, device=self.dev, generator=self.rng) < 0.70
        self.in_stand_mode[idx] = (self.tier[idx] == 0) & (self.dir_id[idx] == 0) & stand_roll

        self.prev_com[idx] = self.world.torso_com[idx]
        self.com_vel[idx] = 0.0
        self.previous[idx] = 0.0
        self.last_target[idx] = self.neutral
        self.prev_target_delta[idx] = 0.0

        self._update_command(mask)
        frames = self._frame()
        self.history[idx] = frames[idx, None]

    @torch.no_grad()
    def step(self, raw: torch.Tensor):
        w = self.world
        target = self.actions(raw, self.actor_obs()).detach()
        delta = target - self.last_target
        delta2 = delta - self.prev_target_delta
        self.prev_target_delta.copy_(delta)
        self.last_target.copy_(target)

        w.advance(target)
        self.previous.copy_(self.actions.position.encode(target))

        self.com_vel.copy_(((w.torso_com - self.prev_com) / POLICY_DT).nan_to_num())
        self.prev_com.copy_(w.torso_com)

        hb = w.head_bill_force  # [N, 4]
        other = w.other_force  # [N, 4]
        xipos_z = w.torso_xipos_z  # [N, 4]
        head_z = w.head_z  # [N, 4]
        fload = w.foot_load  # [N, 4, 2]
        sp = w.self_pen  # [N, 4]
        rom_sub = w.rom_excess  # [N, 4]

        up = w.torso_rot[:, 2, 2]
        com_z = w.torso_com[:, 2]
        q_z = w.qpos[:, 2]
        foot_up_min = w.foot_up.amin(dim=1)
        v_root = torch.norm(w.qvel[:, :3], dim=1)
        v_lin = torch.maximum(torch.norm(self.com_vel, dim=1), v_root)
        w_ang = torch.norm(w.qvel[:, 3:6], dim=1)

        newly_unloaded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        hb_fault = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        sp_worsened = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        sp_active_bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)

        for s in range(SUBSTEPS):
            risen_s = xipos_z[:, s] > (self.init_xipos_z + 0.010)
            self.has_risen |= risen_s

            hb_s = hb[:, s]
            self.hb_low_streak = torch.where(hb_s < 2.0, self.hb_low_streak + 1, 0)
            now_unloaded = self.hb_low_streak >= HB_PERSIST_SUBSTEPS
            newly_unloaded |= now_unloaded & ~self.hb_unloaded
            self.hb_unloaded |= now_unloaded

            hb_bad_s = (hb_s >= HB_FORCE_LIMIT_N) & risen_s
            self.hb_high_rise_streak = torch.where(hb_bad_s, self.hb_high_rise_streak + 1, 0)
            hb_fault |= self.hb_high_rise_streak >= HB_PERSIST_SUBSTEPS

            self.hb_after_rise_low_streak = torch.where(
                self.has_risen & (hb_s < HB_FORCE_LIMIT_N),
                self.hb_after_rise_low_streak + 1,
                0,
            )
            self.hb_after_rise_ok |= self.hb_after_rise_low_streak >= HB_PERSIST_SUBSTEPS

            sp_s = sp[:, s]
            sp_worsened |= ~self.self_pen_cleared & (sp_s < self.init_self_pen - 5e-5)
            sp_active_bad |= self.self_pen_cleared & (sp_s < -1e-6)
            self.self_pen_cleared |= sp_s >= -1e-6

            # Substep stability check matching eval_standup Phase 1 -> Phase 2 switch
            feet_s = (fload[:, s, 0] > 2.0) & (fload[:, s, 1] > 2.0) & ((hb_s + other[:, s]) < 2.0)
            stand_ok_s = (
                feet_s
                & (foot_up_min >= 0.982)
                & (up >= 0.985)
                & ((q_z - STAND_ROOT_Z).abs() <= 0.020)
                & (v_lin <= 0.14)
                & (w_ang <= 0.25)
            )
            self.stand_stable_substeps = torch.where(stand_ok_s, self.stand_stable_substeps + 1, 0)

        # Option A (#84): enforce strict active+substep ROM on the 17 stable non-beak joints
        # (beak pole triggers on EXACT_200HZ physics regardless; beak is still penalized softly at stand).
        q_j = w.qpos[:, self.qadr]
        ex_j = torch.maximum(self.hard_lo[None, :] - q_j, q_j - self.hard_hi[None, :])
        nonbeak_passive = self.passive_free.clone()
        nonbeak_passive[:, BEAK_AXIS] = False
        active_rom_nb = torch.where(nonbeak_passive, ex_j, torch.zeros_like(ex_j)).amax(dim=1).clamp_min(0.0)
        jammed_mask_nb = ~self.passive_free.clone()
        jammed_mask_nb[:, BEAK_AXIS] = False
        jammed_limit = torch.where(self.passive_free, 0.001, self.init_excess + 0.002)
        jammed_worsened = torch.where(
            jammed_mask_nb, (ex_j - jammed_limit).clamp_min(0.0), torch.zeros_like(ex_j)
        ).amax(dim=1)
        # FastSensors.rom_excess (rom_sub) aggregates over all 18 joints including beak_input_rotor
        # (which spikes due to the frozen 5 ms explicit kd pole); keep effective_rom strictly non-beak.
        effective_rom = active_rom_nb

        # Smooth ROM/SP termination tolerances avoid sudden execution cliffs while adaptive
        # per-direction frontier caps + broad episode cleanliness drive nb_ex <= 0.001 and sp >= -1e-6.
        rom_strict = min(self.curr_level, 0.20 + 0.90 * self.progress)
        late_frac = min(1.0, max(0.0, (rom_strict - 0.35) / 0.65))
        sched_rom_tol = max(self.rom_tol_floor, 0.35 - 0.338 * (late_frac**1.3))
        sched_jam_tol = max(self.rom_tol_floor, 0.25 - 0.238 * (late_frac**1.3))
        sched_sp_tol = -0.025 + 0.0210 * (late_frac**1.3)
        if self.curr_level >= 0.85:
            rom_tol_vec = self.dir_rom_cap[self.dir_id].clamp(min=self.rom_tol_floor, max=max(0.14, sched_rom_tol))
            jam_tol_vec = (rom_tol_vec + 0.001).clamp_max(max(0.14, sched_jam_tol))
            sp_tol_vec = -self.dir_sp_tol[self.dir_id].clamp(min=1e-6, max=0.0015)
            rom_fault = (effective_rom > rom_tol_vec) | (jammed_worsened > jam_tol_vec)
        else:
            rom_tol_vec = torch.full_like(effective_rom, sched_rom_tol)
            sp_tol_vec = torch.full_like(effective_rom, sched_sp_tol)
            rom_fault = (effective_rom > sched_rom_tol) | (jammed_worsened > sched_jam_tol)
        sp_min = sp.amin(dim=1)
        sp_fault = (
            (self.self_pen_cleared & (sp_min < sp_tol_vec))
            | ((self.age >= 13) & (sp_min < sp_tol_vec))
            | (sp_worsened & (sp_min < sp_tol_vec))
        )
        nonfinite = w.invalid | ~torch.isfinite(w.qpos).all(dim=1) | ~torch.isfinite(w.qvel).all(dim=1)
        stand_fall_fault = self.in_stand_mode & ((up < 0.85) | (com_z < 0.24))

        failed = nonfinite | hb_fault | rom_fault | sp_fault | stand_fall_fault
        healthy = ~failed

        # ---- Dense staged rewards (low passive floor, roll -> tuck -> push -> quiet STAND) ----
        hb_max = hb.amax(dim=1)
        hb_mean = hb.mean(dim=1)
        other_max = other.amax(dim=1)
        foot_load_mean = fload.mean(dim=1)
        risen = self.has_risen | (w.torso_xipos[:, 2] > self.init_xipos_z + 0.010)
        hb_safe = self.hb_unloaded

        newly_rolled_up = (~self.has_rolled_up) & (up >= 0.45) & hb_safe & (hb_max < 2.0)
        self.has_rolled_up |= newly_rolled_up

        # 1) Survival + head+bill unload & strict protection during rise (never reward camping face-down or sitting low)
        on_feet_only = other_max <= 2.0
        standing_zone = hb_safe & on_feet_only & (com_z >= 0.24)
        r_survival = torch.where(standing_zone, torch.full_like(hb_mean, 0.30), torch.zeros_like(hb_mean))
        r_hb_unload = torch.where(
            hb_safe,
            torch.where(self.age < 60, torch.full_like(hb_mean, 0.10), torch.zeros_like(hb_mean)),
            0.75 * torch.exp(-hb_mean / 5.0) + 0.45 * ((head_z.mean(dim=1) - 0.04) / 0.12).clamp(0.0, 1.0),
        )
        r_unload_bonus = torch.where(
            (self.init_hb >= 2.0) & newly_unloaded,
            torch.full_like(hb_mean, 6.0),
            torch.zeros_like(hb_mean),
        )
        post_unload_hb = risen | (self.hb_unloaded & (self.age >= 15))
        p_hb_rise = torch.where(
            post_unload_hb & (hb_max >= 2.0),
            -1.10 * ((hb_max - 2.0).clamp_min(0.0) / 8.0).clamp(0.0, 1.5)
            - 0.90 * (hb_max >= HB_FORCE_LIMIT_N).float()
            - torch.where(risen & (hb_max >= HB_FORCE_LIMIT_N), torch.full_like(hb_max, 1.2), torch.zeros_like(hb_max)),
            torch.zeros_like(hb_max),
        )
        p_inverted = torch.where(
            self.has_rolled_up & (up < -0.10),
            -1.80 * ((-up - 0.10) / 0.55).clamp(0.0, 1.0),
            torch.zeros_like(up),
        )

        # 2) Early roll bridge up to up=0.50 (vanishes past age>=60 unless upright on feet so tail-sit camping pays 0)
        early_roll = (self.age < 60).float()
        r_roll_bridge = (
            0.25 * early_roll * hb_safe.float() * ((up + 0.30) / 0.80).clamp(0.0, 1.0)
            + torch.where(newly_rolled_up, torch.full_like(up, 4.0), torch.zeros_like(up))
        )

        # 3) Bilateral foot placement, foot flatness, & under-CoM alignment (no dangling knee-tuck sink)
        both_loaded = (torch.minimum(foot_load_mean[:, 0], foot_load_mean[:, 1]) / 30.0).clamp(0.0, 1.0)
        any_loaded = 0.5 * ((foot_load_mean[:, 0] > 5.0).float() + (foot_load_mean[:, 1] > 5.0).float())
        flat_shoes = ((foot_up_min - 0.80) / 0.195).clamp(0.0, 1.0)
        flat_tight = torch.exp(-((1.0 - foot_up_min) / 0.012).square())
        foot_mid_xy = w.foot_pos[:, :, :2].mean(dim=1)
        com_to_feet_xy = torch.norm(w.torso_com[:, :2] - foot_mid_xy, dim=1)
        feet_dist = torch.norm(w.foot_pos[:, 0, :2] - w.foot_pos[:, 1, :2], dim=1)
        under_com = torch.exp(-(com_to_feet_xy / 0.16).square()) * torch.exp(-((feet_dist - 0.28) / 0.14).square())
        r_feet = hb_safe.float() * torch.where(
            on_feet_only,
            0.80 * any_loaded + 1.20 * both_loaded * flat_shoes * (0.40 + 0.60 * flat_tight) + 0.70 * under_com,
            0.60 * both_loaded * flat_shoes * under_com,
        )

        # 4) Upright & height lift (strictly higher once pelvis leaves floor onto both feet)
        h_norm = ((com_z - 0.14) / (STAND_COM_Z - 0.14)).clamp(0.0, 1.0)
        up_norm = ((up - 0.15) / 0.84).clamp(0.0, 1.0)
        r_height = hb_safe.float() * torch.where(
            on_feet_only,
            1.70 * h_norm + 1.00 * up_norm * (0.25 + 0.75 * h_norm),
            0.40 * h_norm,
        )

        dh_best = (com_z - self.best_com_z).clamp_min(0.0)
        dup_best = (up - self.best_up).clamp_min(0.0)
        clean_rise = hb_safe & (hb_max < 2.0)
        r_progress = torch.where(clean_rise, 16.0 * dh_best + 8.0 * dup_best, torch.zeros_like(dh_best))
        self.best_com_z = torch.where(clean_rise, torch.maximum(self.best_com_z, com_z), self.best_com_z)
        self.best_up = torch.where(clean_rise, torch.maximum(self.best_up, up), self.best_up)

        # 5) Quiet bilateral full-height STAND lock (reachable at up>=0.96, smoothly peaks at up>=0.994 & flat>=0.995)
        z_err = (q_z - STAND_ROOT_Z).abs()
        q_leg_err = (q_j[:, 6:] - self.neutral[6:]).square().mean(dim=1)
        q_upper_err = (q_j[:, :5] - self.neutral[:5]).square().mean(dim=1)
        qd = w.qvel[:, self.vadr]
        qd_rms = torch.sqrt(qd.square().mean(dim=1) + 1e-8)
        calm_det = torch.exp(-(v_lin / 0.030).square() - (w_ang / 0.15).square() - (qd_rms / 0.40).square())
        calm_soft = torch.exp(-(v_root / 0.080).square() - (w_ang / 0.30).square() - (qd_rms / 1.45).square())
        calm = 0.65 * calm_soft + 0.35 * calm_det
        foot_balance = torch.exp(-((foot_load_mean[:, 0] - foot_load_mean[:, 1]).abs() / 45.0).square())
        upright_gate = ((up - 0.88) / 0.11).clamp(0.0, 1.0) * ((com_z - 0.25) / 0.07).clamp(0.0, 1.0)
        up_tight = torch.exp(-((1.0 - up) / 0.012).square())
        flat_gate = ((foot_up_min - 0.95) / 0.045).clamp(0.0, 1.0) * (0.35 + 0.65 * flat_tight)
        r_stand_pose = (
            hb_safe.float()
            * upright_gate
            * (0.30 + 0.70 * flat_gate * up_tight)
            * (0.50 + 0.50 * calm)
            * (
                1.00 * torch.exp(-(z_err / 0.015).square())
                + 0.60 * torch.exp(-q_leg_err / 0.12)
                + 0.40 * torch.exp(-q_upper_err / 0.08)
            )
        )
        bilateral_clean = (
            (foot_load_mean.amin(dim=1) > 5.0)
            & (foot_up_min >= 0.980)
            & (other_max <= 0.5)
            & (hb_max <= 0.5)
        )
        at_stand = hb_safe & (up >= 0.960) & (com_z >= 0.28) & bilateral_clean
        # Encourage bending knees & tucking feet under CoM instead of sitting straight-legged on pelvis
        knee_bend_mean = 0.5 * (q_j[:, 9].clamp_min(0.0) + (-q_j[:, 15]).clamp_min(0.0))
        r_tuck = torch.where(
            hb_safe & (up >= 0.55) & (com_z < 0.255) & (~on_feet_only),
            0.70 * ((knee_bend_mean - 0.55) / 1.25).clamp(0.0, 1.0) * (0.4 + 0.6 * under_com),
            torch.zeros_like(up),
        )
        p_sit_trap = torch.where(
            hb_safe & (self.age >= 45) & (com_z < 0.255),
            -1.30 * (~on_feet_only).float() - 0.85 * ((0.255 - com_z) / 0.11).clamp(0.0, 1.0),
            torch.zeros_like(up),
        )
        r_stand_lock = torch.where(
            at_stand,
            2.50 * calm * foot_balance * flat_gate * up_tight * torch.exp(-(z_err / 0.010).square()),
            torch.zeros_like(calm),
        )
        sp_step_viol = torch.where(sp_active_bad | sp_worsened, (-sp_min - 1e-6).clamp_min(0.0), torch.zeros_like(sp_min))
        active_ex_vec = torch.where(nonbeak_passive, ex_j.clamp_min(0.0), torch.zeros_like(ex_j))
        jammed_ex_vec = torch.where(jammed_mask_nb, (ex_j - jammed_limit).clamp_min(0.0), torch.zeros_like(ex_j))
        rom_sum_step = (active_ex_vec + jammed_ex_vec).sum(dim=1)
        self.ep_max_rom = torch.maximum(self.ep_max_rom, torch.maximum(effective_rom, jammed_worsened))
        self.ep_max_sp_viol = torch.maximum(self.ep_max_sp_viol, sp_step_viol)
        self.ep_rom_sum = self.ep_rom_sum + rom_sum_step
        self.ep_sp_sum = self.ep_sp_sum + sp_step_viol
        self.ep_rom_clean &= (effective_rom <= 0.0008) & (jammed_worsened <= 0.0015)
        self.ep_sp_clean &= ~(sp_active_bad | sp_worsened)
        rom_broad = (1.0 - self.ep_max_rom / 0.080).clamp(0.0, 1.0)
        rom_mid = (1.0 - self.ep_max_rom / 0.025).clamp(0.0, 1.0)
        rom_fine = (1.0 - self.ep_max_rom / 0.006).clamp(0.0, 1.0)
        rom_quality = (
            0.20 * rom_broad
            + 0.30 * rom_mid
            + 0.25 * rom_fine
            + 0.15 * torch.exp(-self.ep_max_rom / 0.0018)
            + 0.10 * torch.exp(-self.ep_rom_sum / 0.08)
        )
        sp_mid = (1.0 - self.ep_max_sp_viol / 0.00065).clamp(0.0, 1.0)
        sp_fine = (1.0 - self.ep_max_sp_viol / 0.00018).clamp(0.0, 1.0)
        sp_quality = (
            0.35 * sp_mid
            + 0.35 * sp_fine
            + 0.30 * torch.exp(-self.ep_max_sp_viol / 0.00012)
        )
        both_strict_clean = (self.ep_rom_clean & self.ep_sp_clean).float()
        # Keep clean-vs-dirty stand signal intact under stochastic exploration noise (avoid calm_det ~1e-4 collapse).
        r_clean_ep = torch.where(
            at_stand,
            (
                7.50 * rom_quality * sp_quality
                + 2.50 * rom_quality
                + 1.50 * sp_quality
                + 4.50 * both_strict_clean
            )
            * (0.85 + 0.15 * calm_soft),
            torch.zeros_like(calm),
        )

        # 6) Cleanliness, ROM, predictive velocity stop-buffer, self-penetration, stand stillness
        p_other_upright = torch.where(
            (up >= 0.88) & (com_z >= 0.25) & (other_max > 0.5),
            -0.40 - 0.60 * ((other_max - 0.5) / 10.0).clamp(0.0, 1.5),
            torch.zeros_like(other_max),
        )
        q_pred = q_j + 0.125 * qd
        pred_ex_vec = torch.maximum(self.hard_lo[None, :] - q_pred, q_pred - self.hard_hi[None, :]).clamp_min(0.0)
        pred_ex_sum = torch.where(nonbeak_passive, pred_ex_vec, torch.zeros_like(pred_ex_vec)).sum(dim=1)
        qd_nb = torch.where(nonbeak_passive, qd, torch.zeros_like(qd))
        dist_hi = (self.hard_hi[None, :] - q_j).clamp_min(0.0)
        dist_lo = (q_j - self.hard_lo[None, :]).clamp_min(0.0)
        vel_toward = torch.where(
            (dist_hi < 0.85) & (qd_nb > 0.0),
            qd_nb * (1.0 - dist_hi / 0.85),
            torch.where((dist_lo < 0.85) & (qd_nb < 0.0), (-qd_nb) * (1.0 - dist_lo / 0.85), torch.zeros_like(qd_nb)),
        )
        p_stop_vel = -0.32 * (vel_toward - 2.2).clamp_min(0.0).sum(dim=1).clamp_max(4.0)
        p_rom = (
            -26.0 * rom_sum_step.clamp_max(0.60)
            - 18.0 * pred_ex_sum.clamp_max(1.20)
            + p_stop_vel
            - 1.50 * (rom_sum_step / 0.004).clamp(0.0, 2.0)
            - 0.50 * (effective_rom > 0.0008).float()
        )
        stop_margin_idx = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
        stop_dist = torch.minimum(
            q_j[:, stop_margin_idx] - self.hard_lo[None, stop_margin_idx],
            self.hard_hi[None, stop_margin_idx] - q_j[:, stop_margin_idx],
        )
        near_stop = ((0.065 - stop_dist).clamp_min(0.0) / 0.065) * nonbeak_passive[:, stop_margin_idx].float()
        p_rom -= 1.35 * near_stop.sum(dim=1).clamp_max(2.8)
        r_clean_rom = (
            0.80 * torch.exp(-effective_rom / 0.002) * ((on_feet_only & (com_z >= 0.24)) | at_stand).float()
            + r_clean_ep
        )

        head_delta_sq = delta[:, :5].square().sum(dim=1)
        p_head_snap = torch.where(
            hb_safe | (self.age >= 30),
            (-0.12 * head_delta_sq).clamp_min(-0.70),
            torch.zeros_like(up),
        )
        beak_active = (self.age >= 12) & ((self.init_excess[:, BEAK_AXIS] <= 0.001) | hb_safe)
        p_beak_pole = torch.where(
            beak_active,
            -0.25 * ((qd[:, BEAK_AXIS].abs() - 0.15).clamp_min(0.0) / 1.50).clamp(0.0, 1.2)
            - 0.20 * ((-q_j[:, BEAK_AXIS] - 0.002).clamp_min(0.0) / 0.05).clamp(0.0, 1.0),
            torch.zeros_like(up),
        )

        sp_pen_depth = (-sp_min - 1e-6).clamp_min(0.0)
        p_sp = torch.where(
            sp_active_bad | sp_worsened,
            -500.0 * sp_pen_depth.clamp_max(0.006)
            - 0.70 * (sp_pen_depth / 0.0005).clamp(0.0, 1.5)
            - 0.25,
            torch.zeros_like(sp_min),
        )

        rate_w = torch.where(at_stand, torch.full_like(up, 0.35), torch.full_like(up, 0.03 + 0.04 * rom_strict))
        accel_w = torch.where(at_stand, torch.full_like(up, 0.12), torch.full_like(up, 0.015))
        p_smooth = (-rate_w * delta.square().mean(dim=1) - accel_w * delta2.square().mean(dim=1)).clamp_min(-0.60)
        p_stand_move = torch.where(
            at_stand,
            (-0.65 * ((v_root - 0.010).clamp_min(0.0) / 0.04).clamp(0.0, 1.5)
             - 0.45 * ((v_lin - 0.020).clamp_min(0.0) / 0.06).clamp(0.0, 1.5)
             - 0.25 * ((w_ang - 0.08).clamp_min(0.0) / 0.18).clamp(0.0, 1.0)
             - 0.06 * qd.square().mean(dim=1).clamp_max(6.0)
             - 0.35 * ((foot_load_mean[:, 0] - foot_load_mean[:, 1]).abs() / 55.0).clamp(0.0, 1.2)),
            torch.zeros_like(up),
        )
        p_hw = (
            -0.3 * (w.thermal.amax(dim=1) - 0.82).clamp_min(0.0)
            - 0.4 * (1.0 - w.leg_gain.amin(dim=(1, 2))).clamp_min(0.0)
        )

        dense_reward = (
            r_survival
            + r_hb_unload
            + r_unload_bonus
            + p_hb_rise
            + p_inverted
            + r_roll_bridge
            + r_feet
            + r_height
            + r_tuck
            + r_progress
            + r_stand_pose
            + r_stand_lock
            + r_clean_rom
            + p_sit_trap
            + p_other_upright
            + p_rom
            + p_head_snap
            + p_beak_pole
            + p_sp
            + p_smooth
            + p_stand_move
            + p_hw
        ).clamp_min(-3.50)
        fail_penalty = torch.where(hb_fault, -25.0, -18.0)
        reward = torch.where(healthy, dense_reward, fail_penalty)

        # Update history & mode transitions BEFORE terminal_obs snapshot
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)
        self.age += 1
        switched_to_stand = ~self.in_stand_mode & (self.stand_stable_substeps >= STAND_STABLE_SUBSTEPS)
        self.in_stand_mode |= switched_to_stand
        self._update_command(~failed)

        timeout = (self.age >= self.episode_ticks) & healthy
        done = failed | timeout
        terminal_obs = self.observe()

        stand_ok_now = healthy & (up >= 0.985) & (com_z >= 0.28) & bilateral_clean & (v_lin <= 0.06)
        curr_stand_now = (
            healthy
            & (up >= 0.970)
            & (com_z >= 0.26)
            & (foot_load_mean.amin(dim=1) > 2.0)
            & (foot_up_min >= 0.980)
            & (other_max <= 1.5)
            & hb_safe
        )
        up85_ok_now = healthy & (up >= 0.85) & (com_z >= 0.24) & hb_safe

        # Performance-gated curriculum progression driven by per-tier stand & rise EMAs (noise-tolerant)
        for tid in range(4):
            tm = self.tier == tid
            if int(tm.sum().item()) >= 8:
                s_rate = curr_stand_now[tm].float().mean()
                u_rate = up85_ok_now[tm].float().mean()
                self.tier_stand_ema[tid] = 0.99 * self.tier_stand_ema[tid] + 0.01 * s_rate
                self.tier_up85_ema[tid] = 0.99 * self.tier_up85_ema[tid] + 0.01 * u_rate
        e0 = float(self.tier_stand_ema[0].item())
        e1 = float(self.tier_stand_ema[1].item())
        e2 = float(self.tier_stand_ema[2].item())
        e3 = float(self.tier_stand_ema[3].item())
        u1 = float(self.tier_up85_ema[1].item())
        u2 = float(self.tier_up85_ema[2].item())
        g1 = min(1.0, max(0.0, 0.5 * ((e0 - 0.15) / 0.45) + 0.5 * ((0.6 * e1 + 0.4 * u1 - 0.10) / 0.40)))
        g2 = min(1.0, max(0.0, 0.5 * ((e1 - 0.15) / 0.40) + 0.5 * ((0.6 * e2 + 0.4 * u2 - 0.10) / 0.40)))
        g3 = min(1.0, max(0.0, 0.5 * ((e2 - 0.12) / 0.40) + 0.5 * ((e3 - 0.08) / 0.35)))
        gate_target = 0.35 * g1
        if g1 > 0.65:
            gate_target = 0.35 + 0.35 * g2
        if g1 > 0.65 and g2 > 0.60:
            gate_target = 0.70 + 0.30 * g3
        floor_level = min(1.0, 1.05 * self.progress)
        target_level = max(gate_target, floor_level)
        if target_level > self.curr_level:
            self.curr_level = min(target_level, self.curr_level + 0.0015)

        t3 = self.tier == 3
        t3_f = t3.float()
        t3_denom = t3_f.sum().clamp_min(1.0)
        primary_progress = (
            0.40 * ((up + 0.30) / 1.29).clamp(0.0, 1.0)
            + 0.30 * h_norm
            + 0.30 * stand_ok_now.float()
        )

        stats: dict[str, torch.Tensor] = {
            "primary_metric_mean": primary_progress,
            "com_z_mean": com_z,
            "upright_mean": up,
            "stand_rate_mean": stand_ok_now.float(),
            "in_stand_mode_mean": self.in_stand_mode.float(),
            "hb_unload_rate_mean": self.hb_unloaded.float(),
            "hb_force_mean": hb_mean,
            "tier3_frac_mean": t3_f,
            "tier0_stand_rate_mean": torch.full_like(com_z, e0),
            "tier1_stand_rate_mean": torch.full_like(com_z, e1),
            "tier2_stand_rate_mean": torch.full_like(com_z, e2),
            "tier3_stand_rate_mean": (stand_ok_now & t3).float().sum() / t3_denom * self.num_envs if bool(t3.any()) else torch.zeros_like(com_z),
            "ep_rom_clean_mean": self.ep_rom_clean.float(),
            "ep_sp_clean_mean": self.ep_sp_clean.float(),
            "ep_max_rom_mean": self.ep_max_rom,
            "ep_max_sp_mean": self.ep_max_sp_viol,
            "ep_rom_sum_mean": self.ep_rom_sum,
            "ep_sp_sum_mean": self.ep_sp_sum,
            "rom_excess_max": effective_rom.max(),
            "hb_faults": hb_fault.sum(),
            "rom_faults": rom_fault.sum(),
            "sp_faults": sp_fault.sum(),
            "stand_fall_faults": stand_fall_fault.sum(),
            "overflow_faults": (w.overflow != 0).sum(),
            "timeouts": timeout.sum(),
            "curriculum_level_mean": torch.full_like(com_z, self.curr_level),
            "curriculum_tier3_prob_mean": torch.full_like(com_z, _curriculum_weights(self.curr_level)[3]),
        }
        for d_idx, d_name in enumerate(DIRECTIONS_LIST):
            dm = t3 & (self.dir_id == d_idx)
            if bool(dm.any()):
                dm_sum = dm.float().sum()
                stats[f"t3_{d_name}_stand_mean"] = (stand_ok_now & dm).float().sum() / dm_sum * self.num_envs
                stats[f"t3_{d_name}_up85_mean"] = (up85_ok_now & dm).float().sum() / dm_sum * self.num_envs
                self.dir_up85_ema[d_idx] = 0.99 * self.dir_up85_ema[d_idx] + 0.01 * up85_ok_now[dm].float().mean()
            else:
                stats[f"t3_{d_name}_stand_mean"] = torch.zeros_like(com_z)
                stats[f"t3_{d_name}_up85_mean"] = torch.zeros_like(com_z)
            t3_done_d = dm & done
            n_d = int(t3_done_d.sum().item())
            if n_d > 0 and self.curr_level >= 0.85:
                # Decouple ROM finish EMA from sp_fault aborts so SP tightening never stalls ROM tightening.
                t3_done_no_sp = t3_done_d & (~sp_fault)
                n_no_sp = int(t3_done_no_sp.sum().item())
                if n_no_sp > 0:
                    rom_succ_d = (timeout & (up >= 0.90) & hb_safe)[t3_done_no_sp].float().mean()
                    alpha_r = min(0.15, 0.015 * n_no_sp)
                    self.dir_finish_ema[d_idx] = (1.0 - alpha_r) * self.dir_finish_ema[d_idx] + alpha_r * rom_succ_d
                sp_succ_d = (~sp_fault)[t3_done_d].float().mean()
                alpha_s = min(0.15, 0.015 * n_d)
                self.dir_sp_finish_ema[d_idx] = (1.0 - alpha_s) * self.dir_sp_finish_ema[d_idx] + alpha_s * sp_succ_d
                fin = float(self.dir_finish_ema[d_idx].item())
                up85_d = float(self.dir_up85_ema[d_idx].item())
                sp_fin = float(self.dir_sp_finish_ema[d_idx].item())
                cur_r = float(self.dir_rom_cap[d_idx].item())
                cur_s = float(self.dir_sp_tol[d_idx].item())
                if fin >= 0.62 and up85_d >= 0.78 and n_no_sp > 0:
                    step_frac = min(0.0045, 0.0005 * n_no_sp)
                    self.dir_rom_cap[d_idx] = max(self.rom_tol_floor, cur_r * (1.0 - step_frac) - 0.00005 * step_frac)
                elif (fin < 0.50 or up85_d < 0.72) and n_no_sp > 0:
                    step_frac = min(0.008, 0.0008 * max(1, n_no_sp))
                    self.dir_rom_cap[d_idx] = min(0.10, cur_r * (1.0 + step_frac) + 0.0002 * step_frac)
                if sp_fin >= 0.76 and up85_d >= 0.76:
                    sp_step = min(0.006, 0.0006 * n_d)
                    self.dir_sp_tol[d_idx] = max(0.000001, cur_s * (1.0 - sp_step) - 1e-6 * sp_step)
                elif sp_fin < 0.64:
                    sp_step = min(0.010, 0.0010 * n_d)
                    self.dir_sp_tol[d_idx] = min(0.0015, cur_s * (1.0 + sp_step) + 0.00001)
            stats[f"t3_{d_name}_rom_cap"] = torch.full_like(com_z, float(self.dir_rom_cap[d_idx].item()))
            stats[f"t3_{d_name}_sp_cap"] = torch.full_like(com_z, float(self.dir_sp_tol[d_idx].item()))
            stats[f"t3_{d_name}_finish_ema"] = torch.full_like(com_z, float(self.dir_finish_ema[d_idx].item()))

        self.reset(done)
        return self.observe(), terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        fields = (
            "age",
            "tier",
            "dir_id",
            "init_xipos_z",
            "init_hb",
            "init_excess",
            "passive_free",
            "init_self_pen",
            "self_pen_cleared",
            "hb_low_streak",
            "hb_high_rise_streak",
            "hb_unloaded",
            "has_risen",
            "hb_after_rise_low_streak",
            "hb_after_rise_ok",
            "best_com_z",
            "best_up",
            "has_rolled_up",
            "stand_stable_substeps",
            "in_stand_mode",
            "ep_rom_clean",
            "ep_sp_clean",
            "ep_max_rom",
            "ep_max_sp_viol",
            "ep_rom_sum",
            "ep_sp_sum",
            "tier_stand_ema",
            "tier_up85_ema",
            "dir_rom_cap",
            "dir_sp_cap",
            "dir_finish_ema",
            "dir_sp_tol",
            "dir_sp_finish_ema",
            "dir_up85_ema",
            "prev_com",
            "com_vel",
            "history",
            "command",
            "previous",
            "last_target",
            "prev_target_delta",
        )
        return {
            "world": self.world.snapshot(),
            "progress": self.progress,
            "curr_level": self.curr_level,
            "rng": self.rng.get_state(),
            **{k: getattr(self, k).clone() for k in fields},
        }

    @torch.no_grad()
    def restore(self, state: dict[str, Any]) -> None:
        self.world.restore(state["world"])
        self.progress = float(state["progress"])
        self.curr_level = float(state.get("curr_level", 0.0))
        self.rng.set_state(state["rng"].cpu())
        for k, val in state.items():
            if k in ("world", "progress", "curr_level", "rng"):
                continue
            getattr(self, k).copy_(val)
