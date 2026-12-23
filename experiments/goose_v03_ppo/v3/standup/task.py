"""Goose V3 100 Hz HoST 12-Terrain Arbitrary-Pose StandUp GPU PPO Task (458-D -> 18-D)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from tensordict import TensorDict
import torch

from ...direct_locomotion import resting_center
from ..abi import (
    V3_BEAK_AXIS,
    V3_COMMAND_DIM,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HISTORY,
    V3_MIRROR_JOINT_PERM,
    V3_MODES,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_POLICY_DT,
    V3_STAND_ROOT_ABOVE_FLOOR_M,
    V3_SUBSTEPS,
    V3UnifiedTargets,
    make_v3_observation,
    mirror_v3_actions,
    mirror_v3_actor_obs,
    v3_proprio_frame,
)
from ..terrain_arena import SLOPE_15DEG_WIDE_ARENA_CENTER_XY, V3_TERRAIN_CATEGORIES
from .fixtures import DEFAULT_FIXTURES_PATH, POSE_FAMILIES, load_standup_fixtures

STAND_MODE_IDX = 11 + V3_MODES.index("stand")
STANDUP_MODE_IDX = 11 + V3_MODES.index("standup")
TARGET_COM_HEIGHT_CMD_IDX = 3

STAND_COM_ABOVE_FLOOR_M = 0.326
STAND_ROOT_ABOVE_FLOOR_M = V3_STAND_ROOT_ABOVE_FLOOR_M
STAND_HOLD_KNEE_BEND_RAD = 0.14
STAND_HOLD_ROOT_ABOVE_FLOOR_M = 0.011
OVERHANG_STAND_COM_ABOVE_FLOOR_M = 0.285
OVERHANG_STAND_KNEE_BEND_RAD = 1.05
OVERHANG_STAND_ROOT_ABOVE_FLOOR_M = -0.045
DRIFT_FREE_RADIUS_M = 0.24
DRIFT_DECAY_SCALE_M = 0.25
CLIFF4_CATEGORIES: tuple[str, ...] = (
    "stepping_stones_beams",
    "slopes_multi",
    "gaps_trenches",
    "rough_cobbles",
)
CLIFF4_DRIFT_FREE_RADIUS_M = 0.18
CLIFF4_DRIFT_DECAY_SCALE_M = 0.18
CLIFF4_MINING_WEIGHTS: dict[str, float] = {
    "stepping_stones_beams": 2.20,
    "slopes_multi": 2.00,
    "gaps_trenches": 1.80,
    "rough_cobbles": 1.70,
}
HARD_POSE_MINING_WEIGHTS: dict[str, float] = {
    "prone": 1.80,
    "right": 1.60,
    "left": 1.45,
}
VOID_FAULT_PENALTY = -80.0
KIPUP_ROM_EARLY_SETTLE_TICKS = 10
KIPUP_ROM_EARLY_SETTLE_TOL_RAD = 0.042
KIPUP_ROM_POLISH_START_RAD = 0.040
KIPUP_ROM_POLISH_FLOOR_RAD = 0.024
KIPUP_SOFT_EX_THRESH_RAD = 0.012
EARLY_TARGET_MARGIN_TICKS = 40
EARLY_TARGET_MARGIN_RAD = 0.08
HB_FORCE_LIMIT_N = 5.0
HB_POLISH_TERM_FLOOR_N = 6.5
HB_PERSIST_SUBSTEPS = 5  # 5 * 10 ms = 50 ms at 100 Hz (matches V3SafetyConfig)
STAND_STABLE_TICKS = 15  # 15 * 20 ms = 0.30 s training transition window (eval.py keeps strict 25 ticks = 0.50 s)
STAND_TICK_V_MAX_MPS = 0.22  # Aligned with eval.py:259
STAND_TICK_W_MAX_RPS = 0.35  # Aligned with eval.py:260
UPRIGHT_JITTER_V_THRESH_MPS = 0.22
UPRIGHT_JITTER_V_FLOOR_MPS = 0.18
UPRIGHT_JITTER_PENALTY_SCALE = 1.50
PULL_CUTOFF_PROGRESS = 0.45

V3_STANDUP_SCALE: tuple[float, ...] = (
    0.45, 0.95, 0.42, 1.50, 0.35, 0.65,
    0.42, 0.42, 2.80, 1.94, 0.86, 0.40,
    0.42, 0.42, 2.80, 1.94, 0.86, 0.40,
)


def _curriculum_weights(level: float) -> tuple[float, float, float, float]:
    """Smooth 4-tier curriculum mixture retaining anchor poses on flat & 12-terrain complex falls."""
    lv = min(1.0, max(0.0, float(level)))
    if lv < 0.35:
        t = lv / 0.35
        a, b = (0.30, 0.35, 0.22, 0.13), (0.15, 0.25, 0.32, 0.28)
    elif lv < 0.70:
        t = (lv - 0.35) / 0.35
        a, b = (0.15, 0.25, 0.32, 0.28), (0.08, 0.12, 0.30, 0.50)
    else:
        t = (lv - 0.70) / 0.30
        a, b = (0.08, 0.12, 0.30, 0.50), (0.05, 0.08, 0.27, 0.60)
    w = tuple(ai + t * (bi - ai) for ai, bi in zip(a, b, strict=True))
    s = sum(w)
    return tuple(v / s for v in w)  # type: ignore[return-value]


def mirror_standup_privileged_obs(priv: torch.Tensor) -> torch.Tensor:
    """Mirror a (..., 243) StandUp privileged observation across the XZ symmetry plane."""
    if priv.shape[-1] != 243:
        raise ValueError(f"Expected 243-D StandUp privileged obs, got {priv.shape[-1]}")
    prefix = priv.shape[:-1]
    scan_m = (
        priv[..., :V3_HEIGHT_SCAN_DIM]
        .reshape(*prefix, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        .flip(-1)
        .reshape(*prefix, V3_HEIGHT_SCAN_DIM)
    )
    h_pair = priv[..., 187:189]
    com_vel_m = priv[..., 189:192] * priv.new_tensor((1.0, -1.0, 1.0))
    up = priv[..., 192:193]
    z_axes_m = priv[..., 193:196] * priv.new_tensor((1.0, -1.0, 1.0))
    angvel_m = priv[..., 196:199] * priv.new_tensor((-1.0, 1.0, -1.0))
    rel_feet_m = torch.stack(
        (
            priv[..., 202],
            -priv[..., 203],
            priv[..., 204],
            priv[..., 199],
            -priv[..., 200],
            priv[..., 201],
        ),
        dim=-1,
    )
    foot_up_m = torch.stack((priv[..., 206], priv[..., 205]), dim=-1)
    foot_norm_m = torch.stack((priv[..., 208], priv[..., 207]), dim=-1)
    scalars = priv[..., 209:213]
    therm_perm = torch.as_tensor(V3_MIRROR_JOINT_PERM, dtype=torch.long, device=priv.device)
    thermal_m = priv[..., 213:231].index_select(-1, therm_perm)
    flags = priv[..., 231:243]
    return torch.cat(
        (scan_m, h_pair, com_vel_m, up, z_axes_m, angvel_m, rel_feet_m, foot_up_m, foot_norm_m, scalars, thermal_m, flags),
        dim=-1,
    )


def standup_symmetry_augment(
    env: Any = None,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Bilateral XZ-mirror augmentation callback compatible with RSL-RL PPO symmetry_cfg."""
    del env
    out_obs: TensorDict | None = None
    out_act: torch.Tensor | None = None
    if obs is not None:
        data: dict[str, torch.Tensor] = {
            "actor": mirror_v3_actor_obs(obs["actor"], flip_gait_clock=False),
        }
        if "teacher_actor" in obs.keys():
            data["teacher_actor"] = mirror_v3_actor_obs(obs["teacher_actor"], flip_gait_clock=False)
        if "privileged" in obs.keys():
            data["privileged"] = mirror_standup_privileged_obs(obs["privileged"])
        mirror_td = TensorDict(data, batch_size=obs.batch_size, device=obs.device)
        out_obs = torch.cat([obs, mirror_td], dim=0)
    if actions is not None:
        out_act = torch.cat([actions, mirror_v3_actions(actions)], dim=0)
    return out_obs, out_act


class V3HostStandupTask:
    """Vectorized 458-D V3 HoST 12-Terrain StandUp task with safety invariants and 50% blind fallback."""

    def __init__(
        self,
        world: Any,
        *,
        fixtures_path: Path | str = DEFAULT_FIXTURES_PATH,
        episode_s: float = 10.0,
        action_gain: float = 0.28,
        max_pull_force_n: float = 85.0,
        disable_pull: bool = False,
        polish_mode: bool = False,
        slope_polish: bool = False,
        use_dual_critic: bool = False,
        dual_critic_reg_weight: float = 0.35,
        terminate_on_rom_sp: bool | None = None,
        seed: int = 17,
        hold_rom_tol_floor: float = 0.001,
        kipup_rom_tol_floor: float = 0.025,
    ) -> None:
        self.world = world
        self.dev = torch.device(world.device)
        self.num_envs = int(world.num_envs)
        self.episode_ticks = max(1, round(float(episode_s) / V3_POLICY_DT))
        self.max_pull_force_n = 0.0 if disable_pull else float(max_pull_force_n)
        self.slope_polish = bool(slope_polish)
        self.polish_mode = bool(polish_mode or self.slope_polish)
        self.use_dual_critic = bool(use_dual_critic)
        self.dual_critic_reg_weight = float(dual_critic_reg_weight)
        # In R2 (use_dual_critic=True) or non-polish training, ROM/SP faults use smooth hinge barriers instead of terminating episodes.
        self.terminate_on_rom_sp = (
            bool(self.polish_mode and not self.use_dual_critic)
            if terminate_on_rom_sp is None
            else bool(terminate_on_rom_sp)
        )
        self.hold_rom_tol_floor = float(hold_rom_tol_floor)
        self.kipup_rom_tol_floor = float(kipup_rom_tol_floor)
        self.rng = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.progress = 0.0
        self.curr_level = 0.0

        self.actions = V3UnifiedTargets(
            world.spec,
            action_gain=action_gain,
            knee_bend=0.0,
            scale=V3_STANDUP_SCALE,
        ).to(self.dev)
        self.neutral = self.actions.neutral
        self.stand_ref_q = torch.as_tensor(
            resting_center(world.spec, STAND_HOLD_KNEE_BEND_RAD),
            dtype=torch.float32,
            device=self.dev,
        ).clamp(self.actions.lower, self.actions.upper)
        self.stand_ref_q[V3_BEAK_AXIS] = 0.0
        self.overhang_cat_id = V3_TERRAIN_CATEGORIES.index("overhangs")
        # Map fixture categories to world layout tiles (supports 12-tile arena, optional slope_15deg_wide, and single-tile test worlds)
        world_tile_map = {t.tile_id: (idx, t.center_xy) for idx, t in enumerate(world.layout.tiles)}
        self.category_names: tuple[str, ...] = V3_TERRAIN_CATEGORIES + (
            ("slope_15deg_wide",) if "slope_15deg_wide" in world_tile_map else ()
        )
        self.num_cats = len(self.category_names)
        self.slopes_multi_cat_id = self.category_names.index("slopes_multi")
        self.slope15_wide_cat_id = (
            self.category_names.index("slope_15deg_wide") if "slope_15deg_wide" in self.category_names else -1
        )
        self.leg_non_ankle_idx = torch.tensor([6, 7, 8, 9, 12, 13, 14, 15], dtype=torch.long, device=self.dev)
        self.cliff4_cat_mask = torch.zeros(self.num_cats, dtype=torch.bool, device=self.dev)
        self.cat_priority_w = torch.ones(self.num_cats, dtype=torch.float32, device=self.dev)
        for cat in CLIFF4_CATEGORIES:
            cid = self.category_names.index(cat)
            self.cliff4_cat_mask[cid] = True
            self.cat_priority_w[cid] = float(CLIFF4_MINING_WEIGHTS.get(cat, 1.0))
        if self.slope15_wide_cat_id >= 0:
            self.cliff4_cat_mask[self.slope15_wide_cat_id] = True
            self.cat_priority_w[self.slope15_wide_cat_id] = 2.5
        self.prone_fam_id = POSE_FAMILIES.index("prone")
        self.right_fam_id = POSE_FAMILIES.index("right")
        self.overhang_stand_ref_q = torch.as_tensor(
            resting_center(world.spec, OVERHANG_STAND_KNEE_BEND_RAD),
            dtype=torch.float32,
            device=self.dev,
        ).clamp(self.actions.lower, self.actions.upper)
        self.overhang_stand_ref_q[V3_BEAK_AXIS] = 0.0
        self.nonbeak_mask = torch.ones(V3_N_JOINTS, dtype=torch.bool, device=self.dev)
        self.nonbeak_mask[V3_BEAK_AXIS] = False
        polish_cushion = torch.full((1, V3_N_JOINTS), 0.085, dtype=torch.float32, device=self.dev)
        polish_cushion[:, 6:18] = 0.105
        self.polish_cushion = polish_cushion
        self.qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long, device=self.dev)
        self.vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long, device=self.dev)
        self.hard_lo = torch.as_tensor(world.spec.hard_ranges[:, 0], dtype=torch.float32, device=self.dev)
        self.hard_hi = torch.as_tensor(world.spec.hard_ranges[:, 1], dtype=torch.float32, device=self.dev)

        if hasattr(world, "env_mass_id"):
            self.env_mass_id = world.env_mass_id.to(dtype=torch.long, device=self.dev)
        else:
            m_val = 1 if getattr(world, "mass", "light") == "heavy" else 0
            self.env_mass_id = torch.full((self.num_envs,), m_val, dtype=torch.long, device=self.dev)

        self.cat_to_world_tile = torch.zeros(self.num_cats, dtype=torch.long, device=self.dev)
        self.cat_offset_xy = torch.zeros((self.num_cats, 2), dtype=torch.float32, device=self.dev)
        from ...v3.terrain_arena import ARENA_GRID_COLS, ARENA_TILE_SPACING_M

        for cat_idx, cat in enumerate(self.category_names):
            if cat == "slope_15deg_wide":
                ax, ay = SLOPE_15DEG_WIDE_ARENA_CENTER_XY
            else:
                ax = float((cat_idx % ARENA_GRID_COLS) * ARENA_TILE_SPACING_M)
                ay = float((cat_idx // ARENA_GRID_COLS) * ARENA_TILE_SPACING_M)
            if cat in world_tile_map:
                w_idx, (wx, wy) = world_tile_map[cat]
                self.cat_to_world_tile[cat_idx] = w_idx
                self.cat_offset_xy[cat_idx, 0] = float(wx) - ax
                self.cat_offset_xy[cat_idx, 1] = float(wy) - ay
            else:
                self.cat_to_world_tile[cat_idx] = 0
                w0x, w0y = world.layout.tiles[0].center_xy
                self.cat_offset_xy[cat_idx, 0] = float(w0x) - ax
                self.cat_offset_xy[cat_idx, 1] = float(w0y) - ay

        bank = load_standup_fixtures(fixtures_path)
        self.fix_qpos = torch.as_tensor(bank["qpos"], dtype=torch.float32, device=self.dev)
        self.fix_qvel = torch.as_tensor(bank["qvel"], dtype=torch.float32, device=self.dev)
        self.fix_tile_idx = torch.as_tensor(bank["tile_idx"], dtype=torch.long, device=self.dev)
        self.fix_mass_id = torch.as_tensor(bank["mass_id"], dtype=torch.long, device=self.dev)
        self.fix_tier = torch.as_tensor(bank["tier"], dtype=torch.long, device=self.dev)
        self.fix_family_id = torch.as_tensor(bank["family_id"], dtype=torch.long, device=self.dev)
        self.num_families = max(6, int(self.fix_family_id.max().item()) + 1)
        self.fam_priority_w = torch.ones(self.num_families, dtype=torch.float32, device=self.dev)
        for fam_name, mult in HARD_POSE_MINING_WEIGHTS.items():
            fid = POSE_FAMILIES.index(fam_name)
            if fid < self.num_families:
                self.fam_priority_w[fid] = float(mult)
        self.fix_init_hb = torch.as_tensor(bank["init_hb"], dtype=torch.float32, device=self.dev)
        self.fix_init_excess = torch.as_tensor(bank["init_excess"], dtype=torch.float32, device=self.dev)
        self.fix_init_sp = torch.as_tensor(bank["init_self_pen"], dtype=torch.float32, device=self.dev)

        self.idx_table: list[list[torch.Tensor]] = []
        self.pool_cell_inv_w: list[list[torch.Tensor]] = []
        self.slope_polish_pool_w: list[list[torch.Tensor]] = []
        # R3c / R3e --slope-polish target terrain allocation:
        if self.slope15_wide_cat_id >= 0:
            slope_polish_cat_target: dict[str, float] = {
                "slope_15deg_wide": 0.45,
                "slopes_multi": 0.10,
                "curbs_dropoffs": 0.12,
                "stairs_varied": 0.08,
                "standup_clutter": 0.075,
                "rough_cobbles": 0.075,
                "flat_micro": 0.10,
            }
        else:
            slope_polish_cat_target = {
                "slopes_multi": 0.50,
                "curbs_dropoffs": 0.12,
                "stairs_varied": 0.08,
                "standup_clutter": 0.075,
                "rough_cobbles": 0.075,
                "flat_micro": 0.15,
            }
        slope_cat_target_t = torch.tensor(
            [float(slope_polish_cat_target.get(c, 0.0)) for c in self.category_names],
            dtype=torch.float32,
            device=self.dev,
        )
        clean_beak = self.fix_init_excess[:, V3_BEAK_AXIS] <= 0.002
        for mid in range(2):
            rows: list[torch.Tensor] = []
            w_rows: list[torch.Tensor] = []
            sp_w_rows: list[torch.Tensor] = []
            for tid in range(4):
                matches = ((self.fix_mass_id == mid) & (self.fix_tier == tid) & clean_beak).nonzero().flatten()
                if matches.numel() == 0:
                    matches = ((self.fix_mass_id == mid) & (self.fix_tier == tid)).nonzero().flatten()
                if matches.numel() == 0:
                    matches = ((self.fix_mass_id == mid) & clean_beak).nonzero().flatten()
                if matches.numel() == 0:
                    matches = (self.fix_tier == tid).nonzero().flatten()
                if matches.numel() == 0:
                    matches = torch.arange(self.fix_qpos.shape[0], dtype=torch.long, device=self.dev)
                rows.append(matches)
                # Inverse (category, family) cell frequency so hard categories with fewer settled fixtures aren't starved
                m_cats = self.fix_tile_idx[matches]
                m_fams = self.fix_family_id[matches]
                cell_ids = m_cats * self.num_families + m_fams
                n_cells = self.num_cats * self.num_families
                cell_counts = torch.bincount(cell_ids, minlength=n_cells).float().clamp_min(1.0)
                inv_w = 1.0 / cell_counts[cell_ids]
                inv_w_norm = inv_w / inv_w.sum().clamp_min(1e-8)
                w_rows.append(inv_w_norm)
                # Exact marginal category weighting for --slope-polish, balanced uniformly across present pose families per category
                n_fams_per_cat = (
                    (torch.bincount(cell_ids, minlength=n_cells).view(self.num_cats, self.num_families) > 0)
                    .float()
                    .sum(dim=1)
                    .clamp_min(1.0)
                )
                sp_w = slope_cat_target_t[m_cats] / (n_fams_per_cat[m_cats] * cell_counts[cell_ids])
                if float(sp_w.sum().item()) > 1e-8:
                    sp_w_rows.append(sp_w / sp_w.sum().clamp_min(1e-8))
                else:
                    sp_w_rows.append(inv_w_norm)
            self.idx_table.append(rows)
            self.pool_cell_inv_w.append(w_rows)
            self.slope_polish_pool_w.append(sp_w_rows)

        n = self.num_envs
        self.age = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.tier = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.env_cat_id = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.env_fam_id = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.init_xy = torch.zeros((n, 2), dtype=torch.float32, device=self.dev)
        self.init_xipos_z = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.init_hb = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.init_excess = torch.zeros((n, V3_N_JOINTS), dtype=torch.float32, device=self.dev)
        self.passive_free = torch.ones((n, V3_N_JOINTS), dtype=torch.bool, device=self.dev)
        self.init_self_pen = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.self_pen_cleared = torch.ones(n, dtype=torch.bool, device=self.dev)

        self.hb_low_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hb_high_rise_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hb_cat_streak = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hb_unloaded = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.has_risen = torch.zeros(n, dtype=torch.bool, device=self.dev)

        self.best_com_h = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.best_up = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.has_rolled_up = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.stand_stable_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.in_stand_mode = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.last_pull_n = torch.zeros(n, dtype=torch.float32, device=self.dev)

        self.ep_rom_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ep_sp_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ep_hb_clean = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ep_max_rom = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.kipup_max_rom = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.hold_max_rom = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.ep_max_sp_viol = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.ep_rom_sum = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.ep_sp_sum = torch.zeros(n, dtype=torch.float32, device=self.dev)
        self.tier_stand_ema = torch.zeros(4, dtype=torch.float32, device=self.dev)
        self.tier_up85_ema = torch.zeros(4, dtype=torch.float32, device=self.dev)
        self.cat_fam_ema = torch.full((self.num_cats, self.num_families), 0.5, dtype=torch.float32, device=self.dev)

        self.prev_com = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.com_vel = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        self.history = torch.zeros((n, V3_HISTORY, V3_FRAME_DIM), dtype=torch.float32, device=self.dev)
        self.command = torch.zeros((n, V3_COMMAND_DIM), dtype=torch.float32, device=self.dev)
        self.clock = torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=torch.float32, device=self.dev).expand(n, 2)
        self.previous = torch.zeros((n, V3_N_JOINTS), dtype=torch.float32, device=self.dev)
        self.last_target = self.neutral.repeat(n, 1)
        self.prev_target_delta = torch.zeros((n, V3_N_JOINTS), dtype=torch.float32, device=self.dev)
        self.extero_valid = torch.ones((n, 1), dtype=torch.float32, device=self.dev)
        self.actor_scan = torch.zeros((n, V3_HEIGHT_SCAN_DIM), dtype=torch.float32, device=self.dev)

        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def set_progress(self, frac: float) -> None:
        self.progress = min(1.0, max(0.0, float(frac)))

    def _floor_height(self) -> torch.Tensor:
        w = self.world
        grid = w.raw_height_scan.view(self.num_envs, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        patch = grid[:, 3:6, 4:7].reshape(self.num_envs, 9)
        valid_r = patch > -0.95
        n_valid = valid_r.float().sum(dim=1)
        rel_mean = torch.where(valid_r, patch, torch.zeros_like(patch)).sum(dim=1) / n_valid.clamp_min(1.0)
        fallback = w.foot_pos[:, :, 2].amin(dim=1) - w.qpos[:, 2] - 0.032
        rel = torch.where(n_valid > 0.5, rel_mean, fallback)
        return w.qpos[:, 2] + rel

    def _current_blind_mask(self) -> torch.Tensor:
        if hasattr(self.world, "worlds"):
            return torch.cat([sub.sensor_dr.env_blind for sub in self.world.worlds], dim=0)
        return self.world.sensor_dr.env_blind

    def _frame(self) -> torch.Tensor:
        w = self.world
        fc = (
            torch.maximum(w.foot_load_sub[:, -1, :], w.foot_normal_sub[:, -1, :])
            > V3_FOOT_CONTACT_FORCE_THRESHOLD_N
        ).float()
        return v3_proprio_frame(
            w.qpos,
            w.qvel,
            self.previous,
            self.qadr,
            self.vadr,
            self.neutral,
            gait_clock=self.clock,
            foot_contact=fc,
        )

    def _update_command(self, mask: torch.Tensor) -> None:
        if not bool(mask.any()):
            return
        self.command[mask] = 0.0
        self.command[mask, TARGET_COM_HEIGHT_CMD_IDX] = STAND_COM_ABOVE_FLOOR_M
        stand_f = (
            torch.zeros_like(self.in_stand_mode[mask], dtype=torch.float32)
            if self.slope_polish
            else self.in_stand_mode[mask].float()
        )
        self.command[mask, STAND_MODE_IDX] = stand_f
        self.command[mask, STANDUP_MODE_IDX] = 1.0 - stand_f

    def actor_obs(self) -> torch.Tensor:
        return make_v3_observation(
            self.history,
            self.command,
            extero_valid=self.extero_valid,
            height_scan=self.actor_scan,
        ).nan_to_num()

    def observe(self) -> TensorDict:
        w = self.world
        floor_z = self._floor_height()
        com_above_floor = (w.torso_com[:, 2] - floor_z)[:, None]
        root_above_floor = (w.qpos[:, 2] - floor_z)[:, None]
        rel_feet = (w.foot_pos - w.torso_com[:, None, :]).reshape(self.num_envs, 6)
        up = w.torso_rot[:, 2, 2:3]
        torso_z_axes = w.torso_rot[:, :, 2]
        hb_last = w.head_bill_force_sub[:, -1:] / 50.0
        other_last = w.other_force_sub[:, -1:] / 50.0
        head_above_floor = (w.head_z_sub[:, -1:] - floor_z[:, None])
        foot_normal_last = w.foot_normal_sub[:, -1, :] / 100.0
        pos_power_last = w.pos_power_sub[:, -1:] / 750.0
        on_feet = ((foot_normal_last.amin(dim=1) > 0.05) & (w.other_force_sub.amax(dim=1) <= 2.0)).float()

        flags = torch.stack(
            (
                self.hb_unloaded.float(),
                self.has_risen.float(),
                self.in_stand_mode.float(),
                self.extero_valid[:, 0],
                self.tier.float() / 3.0,
                self.env_mass_id.float(),
                w.env_friction_scale,
                w.env_damping_scale,
                self.last_pull_n / 60.0,
                on_feet,
                (0.40 * self.ep_rom_sum + 10.0 * self.ep_max_rom).clamp_max(4.0),
                (self.ep_sp_sum * 100.0 + self.ep_max_sp_viol * 500.0).clamp_max(4.0),
            ),
            dim=1,
        )
        # Clean un-noised raw height scan lets asymmetric critic know exact floor even during 50% blind actor dropout
        clean_scan = w.raw_height_scan
        priv = torch.cat(
            (
                clean_scan,
                com_above_floor,
                root_above_floor,
                self.com_vel,
                up,
                torso_z_axes,
                w.qvel[:, 3:6] * 0.2,
                rel_feet,
                w.foot_up,
                foot_normal_last,
                hb_last,
                other_last,
                head_above_floor,
                pos_power_last,
                w.thermal.float(),
                flags,
            ),
            dim=1,
        ).nan_to_num()
        return TensorDict({"actor": self.actor_obs(), "privileged": priv}, batch_size=[self.num_envs])

    def polish_sampling_probs(self, mass_id: int, tier_id: int) -> torch.Tensor:
        """Compute polish-stage sampling probabilities prioritizing cliff-4 tiles, hard poses & low-EMA cells."""
        pool = self.idx_table[mass_id][tier_id]
        base_w = self.pool_cell_inv_w[mass_id][tier_id]
        prio_w = self.cat_priority_w[self.fix_tile_idx[pool]] * self.fam_priority_w[self.fix_family_id[pool]]
        base_prio = base_w * prio_w
        base_prio = base_prio / base_prio.sum().clamp_min(1e-8)
        ema_vals = self.cat_fam_ema[self.fix_tile_idx[pool], self.fix_family_id[pool]]
        diff_w = base_w * prio_w * (1.0 / (ema_vals + 0.12)).clamp(0.5, 4.5)
        diff_w = diff_w / diff_w.sum().clamp_min(1e-8)
        return 0.25 * base_prio + 0.75 * diff_w

    @torch.no_grad()
    def reset(self, mask: torch.Tensor) -> None:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.dev)
        if not bool(mask.any()):
            return
        idx = mask.nonzero().flatten()
        m_count = int(idx.numel())

        tier_weights = (0.02, 0.03, 0.10, 0.85) if self.polish_mode else _curriculum_weights(self.curr_level)
        probs = torch.tensor(tier_weights, dtype=torch.float32, device=self.dev)
        tiers_sel = torch.multinomial(probs, m_count, replacement=True)
        masses_sel = self.env_mass_id[idx]

        sel_rows = torch.empty(m_count, dtype=torch.long, device=self.dev)
        for mid in range(2):
            m_mask = masses_sel == mid
            if not bool(m_mask.any()):
                continue
            for tid in range(4):
                mt_mask = m_mask & (tiers_sel == tid)
                if not bool(mt_mask.any()):
                    continue
                pool = self.idx_table[mid][tid]
                base_w = self.pool_cell_inv_w[mid][tid]
                if self.slope_polish and int(pool.numel()) > 1:
                    probs_p = self.slope_polish_pool_w[mid][tid]
                    pick = torch.multinomial(probs_p, int(mt_mask.sum().item()), replacement=True, generator=self.rng)
                elif self.polish_mode and tid >= 2 and int(pool.numel()) > 1:
                    probs_p = self.polish_sampling_probs(mid, tid)
                    pick = torch.multinomial(probs_p, int(mt_mask.sum().item()), replacement=True, generator=self.rng)
                elif tid >= 2 and int(pool.numel()) > 1:
                    pick = torch.multinomial(base_w, int(mt_mask.sum().item()), replacement=True, generator=self.rng)
                else:
                    pick = torch.randint(0, int(pool.numel()), (int(mt_mask.sum().item()),), device=self.dev, generator=self.rng)
                sel_rows[mt_mask] = pool[pick]

        q_sub = self.fix_qpos[sel_rows].clone()
        v_sub = self.fix_qvel[sel_rows].clone()
        cat_sub = self.fix_tile_idx[sel_rows]
        q_sub[:, :2] += self.cat_offset_xy[cat_sub]

        poses = self.world.qpos.clone()
        vels = self.world.qvel.clone()
        poses[idx] = q_sub
        vels[idx] = v_sub
        tile_ids_all = torch.zeros(self.num_envs, dtype=torch.int32, device=self.dev)
        tile_ids_all[idx] = self.cat_to_world_tile[cat_sub].to(torch.int32)
        self.world.reset(mask, poses, vels, tile_ids=tile_ids_all)

        self.age[idx] = 0
        self.tier[idx] = self.fix_tier[sel_rows]
        self.env_cat_id[idx] = cat_sub
        self.env_fam_id[idx] = self.fix_family_id[sel_rows]
        self.init_xy[idx] = self.world.qpos[idx, :2]
        self.init_xipos_z[idx] = self.world.torso_xipos[idx, 2]
        self.init_hb[idx] = self.fix_init_hb[sel_rows]
        self.init_excess[idx] = self.fix_init_excess[sel_rows]
        self.passive_free[idx] = self.init_excess[idx] <= 0.001
        self.init_self_pen[idx] = self.fix_init_sp[sel_rows]
        self.self_pen_cleared[idx] = self.init_self_pen[idx] >= -1e-6

        self.hb_low_streak[idx] = 0
        self.hb_high_rise_streak[idx] = 0
        self.hb_cat_streak[idx] = 0
        self.hb_unloaded[idx] = self.init_hb[idx] < 2.0
        self.has_risen[idx] = False
        self.last_pull_n[idx] = 0.0

        floor_z = self._floor_height()
        com_h = self.world.torso_com[:, 2] - floor_z
        self.best_com_h[idx] = com_h[idx]
        self.best_up[idx] = self.world.torso_rot[idx, 2, 2]
        self.has_rolled_up[idx] = self.world.torso_rot[idx, 2, 2] >= 0.45
        self.stand_stable_ticks[idx] = 0
        self.ep_rom_clean[idx] = True
        self.ep_sp_clean[idx] = True
        self.ep_hb_clean[idx] = True
        self.ep_max_rom[idx] = 0.0
        self.kipup_max_rom[idx] = 0.0
        self.hold_max_rom[idx] = 0.0
        self.ep_max_sp_viol[idx] = 0.0
        self.ep_rom_sum[idx] = 0.0
        self.ep_sp_sum[idx] = 0.0

        # Only upright Tier 0 poses (up >= 0.92 and com_h >= 0.26) start directly in mode='stand'
        init_up = self.world.torso_rot[idx, 2, 2]
        init_com_h = com_h[idx]
        stand_roll = torch.rand(m_count, device=self.dev, generator=self.rng) < 0.60
        self.in_stand_mode[idx] = (self.tier[idx] == 0) & (init_up >= 0.92) & (init_com_h >= 0.26) & stand_roll

        self.prev_com[idx] = self.world.torso_com[idx]
        self.com_vel[idx] = 0.0
        self.previous[idx] = self.actions.encode(self.neutral).expand(m_count, -1)
        self.last_target[idx] = self.neutral
        self.prev_target_delta[idx] = 0.0

        blind = self._current_blind_mask()
        valid_now = (~blind).float().unsqueeze(-1)
        scan_now = torch.where(valid_now > 0.5, self.world.raw_height_scan, torch.zeros_like(self.world.raw_height_scan))
        self.extero_valid[idx] = valid_now[idx]
        self.actor_scan[idx] = scan_now[idx]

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

        # HoST vertical pull-up curriculum force (strictly 0.0 past progress >= 0.45)
        pre_floor_z = self._floor_height()
        pre_com_h = w.torso_com[:, 2] - pre_floor_z
        pre_up = w.torso_rot[:, 2, 2]
        if self.max_pull_force_n > 0.0 and self.progress < PULL_CUTOFF_PROGRESS:
            anneal = max(0.0, 1.0 - self.progress / PULL_CUTOFF_PROGRESS)
            pre_hb_clean = torch.exp(-w.head_bill_force_sub.amax(dim=1) / 4.0)
            h_deficit = ((0.30 - pre_com_h) / 0.18).clamp(0.15, 1.0)
            pull_active = (self.tier >= 1) & ((pre_com_h < 0.28) | (pre_up < 0.88))
            pull_mag = torch.where(
                pull_active,
                self.max_pull_force_n * anneal * h_deficit * (0.30 + 0.70 * pre_hb_clean),
                torch.zeros(self.num_envs, device=self.dev),
            )
        else:
            pull_mag = torch.zeros(self.num_envs, device=self.dev)
        self.last_pull_n.copy_(pull_mag)
        wrench_xyz = torch.zeros((self.num_envs, 3), device=self.dev, dtype=torch.float32)
        wrench_xyz[:, 2] = pull_mag
        w.set_torso_wrench(wrench_xyz)

        extero_valid, actor_scan = w.step(target, apply_sensor_dr=True, apply_dynamic_perturb=False)
        self.extero_valid.copy_(extero_valid)
        self.actor_scan.copy_(actor_scan)
        self.previous.copy_(self.actions.encode(target))

        self.com_vel.copy_(((w.torso_com - self.prev_com) / V3_POLICY_DT).nan_to_num())
        self.prev_com.copy_(w.torso_com)

        hb = w.head_bill_force_sub
        other = w.other_force_sub
        xipos_z = w.torso_xipos_z_sub
        head_z = w.head_z_sub
        fload = w.foot_load_sub
        fnorm = w.foot_normal_sub
        sp = w.self_pen_sub
        rom_sub = w.rom_excess_sub
        pos_power = w.pos_power_sub

        floor_z = self._floor_height()
        com_h = w.torso_com[:, 2] - floor_z
        root_h = w.qpos[:, 2] - floor_z
        xy_drift = torch.norm(w.qpos[:, :2] - self.init_xy, dim=1)
        up = w.torso_rot[:, 2, 2]
        foot_up_min = w.foot_up.amin(dim=1)
        v_root = torch.norm(w.qvel[:, :3], dim=1)
        v_lin = torch.maximum(torch.norm(self.com_vel, dim=1), v_root)
        w_ang = torch.norm(w.qvel[:, 3:6], dim=1)

        newly_unloaded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        hb_fault = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        hb_cat_fault = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        sp_worsened = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)
        sp_active_bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.dev)

        rise_thresh = 0.015 if self.polish_mode else 0.030
        hb_anneal = min(1.0, max(0.0, (self.progress - 0.05) / 0.60))
        hb_term_thresh = (
            max(HB_POLISH_TERM_FLOOR_N, 9.5 - (9.5 - HB_POLISH_TERM_FLOOR_N) * hb_anneal)
            if self.polish_mode
            else 15.0
        )
        for s in range(V3_SUBSTEPS):
            risen_s = xipos_z[:, s] > (self.init_xipos_z + rise_thresh)
            self.has_risen |= risen_s

            hb_s = hb[:, s]
            self.hb_low_streak = torch.where(hb_s < 2.0, self.hb_low_streak + 1, 0)
            now_unloaded = self.hb_low_streak >= HB_PERSIST_SUBSTEPS
            newly_unloaded |= now_unloaded & ~self.hb_unloaded
            self.hb_unloaded |= now_unloaded

            if self.polish_mode:
                hb_bad_s = (hb_s >= HB_FORCE_LIMIT_N) & self.has_risen
            else:
                hb_bad_s = (hb_s >= HB_FORCE_LIMIT_N) & self.has_risen & (self.hb_unloaded | (self.age >= 40))
            self.hb_high_rise_streak = torch.where(hb_bad_s, self.hb_high_rise_streak + 1, 0)
            hb_fault |= self.hb_high_rise_streak >= HB_PERSIST_SUBSTEPS

            hb_cat_s = (hb_s >= hb_term_thresh) & self.has_risen
            self.hb_cat_streak = torch.where(hb_cat_s, self.hb_cat_streak + 1, 0)
            hb_cat_fault |= self.hb_cat_streak >= HB_PERSIST_SUBSTEPS

            sp_s = sp[:, s]
            sp_worsened |= ~self.self_pen_cleared & (sp_s < self.init_self_pen - 1e-4)
            sp_active_bad |= self.self_pen_cleared & (sp_s < -1e-6)
            self.self_pen_cleared |= sp_s >= -1e-6

        foot_norm_mean = fnorm.mean(dim=1)
        foot_load_mean = fload.mean(dim=1)
        hb_max = hb.amax(dim=1)
        hb_mean = hb.mean(dim=1)
        other_max = other.amax(dim=1)
        power_max = pos_power.amax(dim=1)
        head_h_mean = (head_z.mean(dim=1) - floor_z)

        on_feet_only = other_max <= 2.0
        bilateral_clean = (
            (torch.maximum(foot_norm_mean, foot_load_mean).amin(dim=1) > 5.0)
            & (foot_up_min >= 0.85)
            & on_feet_only
            & (hb_max <= 2.0)
        )
        q_j = w.qpos[:, self.qadr]
        qd = w.qvel[:, self.vadr]
        on_overhang = self.env_cat_id == self.overhang_cat_id
        upper_unfold_ok = on_overhang | (q_j[:, :5].abs().amax(dim=1) <= 0.28)
        stand_tick_ok = (
            bilateral_clean
            & (up >= 0.90)
            & (com_h >= 0.25)
            & (v_root <= STAND_TICK_V_MAX_MPS)
            & (w_ang <= STAND_TICK_W_MAX_RPS)
        )
        if not self.slope_polish:
            stand_tick_ok = stand_tick_ok & upper_unfold_ok
        near_stand_ok = bilateral_clean & (up >= 0.88) & (com_h >= 0.24)
        self.stand_stable_ticks = torch.where(
            stand_tick_ok,
            self.stand_stable_ticks + 1,
            torch.where(near_stand_ok, (self.stand_stable_ticks - 1).clamp_min(0), torch.zeros_like(self.stand_stable_ticks)),
        )

        # All-18 joint ROM checks (100 Hz implicit kd keeps all 18 joints including beak stable)
        ex_j = torch.maximum(self.hard_lo[None, :] - q_j, q_j - self.hard_hi[None, :])
        active_rom = torch.where(self.passive_free, ex_j, torch.zeros_like(ex_j)).amax(dim=1).clamp_min(0.0)
        jammed_lim = torch.where(self.passive_free, 0.001, self.init_excess + 0.002)
        jammed_worsen = torch.where(~self.passive_free, (ex_j - jammed_lim).clamp_min(0.0), torch.zeros_like(ex_j)).amax(dim=1)
        clean_start = self.init_excess.amax(dim=1) <= 0.001
        sub_rom = torch.where(clean_start | self.in_stand_mode, rom_sub.amax(dim=1), active_rom)
        effective_rom = torch.maximum(torch.maximum(active_rom, sub_rom), jammed_worsen)

        # Two-phase polish kip-up ROM envelope: keep early passive-settle tolerance 0.042 rad for age < 10
        # so steep slopes/stones don't freeze on initial drop contact, then anneal 0.040 -> 0.024 rad for age >= 10
        # to close the final 0.030 -> <= 0.025 rad eval gate cleanly.
        max_delta = delta.abs().amax(dim=1)
        hold_smooth_fault = self.in_stand_mode & (max_delta > 0.145)
        if self.polish_mode:
            polish_p = min(1.0, max(0.0, self.progress / 0.60))
            kipup_p = min(1.0, max(0.0, (self.progress - 0.05) / 0.70))
            kipup_late_tol = max(
                KIPUP_ROM_POLISH_FLOOR_RAD,
                KIPUP_ROM_POLISH_START_RAD - (KIPUP_ROM_POLISH_START_RAD - KIPUP_ROM_POLISH_FLOOR_RAD) * kipup_p,
            )
            kipup_tol_vec = torch.where(
                self.age < KIPUP_ROM_EARLY_SETTLE_TICKS,
                torch.full_like(effective_rom, KIPUP_ROM_EARLY_SETTLE_TOL_RAD),
                torch.full_like(effective_rom, kipup_late_tol),
            )
            hold_tol = max(0.00090, 0.0020 - (0.0020 - 0.00090) * polish_p)
            sp_tol = -0.0040 + (0.0040 - 5.0e-4) * (kipup_p**1.3)
        else:
            anneal_p = min(1.0, max(0.0, (self.progress - 0.15) / 0.70))
            kipup_tol_val = max(self.kipup_rom_tol_floor, 0.14 - (0.14 - self.kipup_rom_tol_floor) * anneal_p)
            kipup_tol_vec = torch.full_like(effective_rom, kipup_tol_val)
            hold_tol = max(self.hold_rom_tol_floor, 0.035 - (0.035 - self.hold_rom_tol_floor) * anneal_p)
            sp_tol = -0.014 + (0.014 - 2e-5) * (anneal_p**1.3)
        rom_tol = torch.where(self.in_stand_mode, torch.full_like(effective_rom, hold_tol), kipup_tol_vec)
        rom_fault = (effective_rom > rom_tol) & (self.age >= 2)

        sp_min = sp.amin(dim=1)
        sp_fault = (
            (self.self_pen_cleared & (sp_min < sp_tol))
            | ((self.age >= 15) & (sp_min < sp_tol))
            | (sp_worsened & (sp_min < sp_tol))
        )

        if self.polish_mode:
            hb_fault_term = hb_cat_fault
            rom_fault_term = rom_fault if self.terminate_on_rom_sp else torch.zeros_like(rom_fault)
            sp_fault_term = sp_fault if self.terminate_on_rom_sp else torch.zeros_like(sp_fault)
        else:
            hb_fault_term = hb_cat_fault if self.use_dual_critic else (hb_fault & (self.progress >= 0.25))
            rom_fault_term = (rom_fault & (self.progress >= 0.30)) if self.terminate_on_rom_sp else torch.zeros_like(rom_fault)
            sp_fault_term = (sp_fault & (self.progress >= 0.30)) if self.terminate_on_rom_sp else torch.zeros_like(sp_fault)

        void_fault = (w.qpos[:, 2] < -0.55) | (floor_z < -0.50)
        stand_fall_fault = self.in_stand_mode & ((up < 0.82) | (com_h < 0.21))
        nonfinite = (
            w.invalid
            | (w.overflow != 0)
            | ~torch.isfinite(w.qpos).all(dim=1)
            | ~torch.isfinite(w.qvel).all(dim=1)
        )
        failed = (
            nonfinite
            | void_fault
            | stand_fall_fault
            | hb_fault_term
            | rom_fault_term
            | sp_fault_term
        )
        healthy = ~failed

        # ---- Strictly positive-dominant HoST rewards (terrain-elevation-invariant) ----
        hb_safe = self.hb_unloaded
        newly_rolled_up = (~self.has_rolled_up) & (up >= 0.45) & hb_safe & (hb_max < 2.0)
        self.has_rolled_up |= newly_rolled_up

        hb_clean_factor = torch.exp(-hb_max / (2.0 if self.polish_mode else 4.0))
        standing_zone = hb_safe & on_feet_only & (com_h >= 0.23)
        other_unload = torch.exp(-other_max / 18.0)
        stuck_on_floor = (self.age > 120) & ((~on_feet_only) | (up < 0.80) | (com_h < 0.22))
        r_alive = torch.where(
            standing_zone,
            torch.full_like(hb_mean, 0.35),
            torch.where(stuck_on_floor, torch.zeros_like(hb_mean), torch.full_like(hb_mean, 0.03)),
        )
        r_hb_unload = torch.where(
            hb_safe,
            torch.where(self.age < 60, torch.full_like(hb_mean, 0.12), torch.zeros_like(hb_mean)),
            0.55 * hb_clean_factor + 0.25 * ((head_h_mean - 0.03) / 0.15).clamp(0.0, 1.0),
        )
        head_protect_active = (~self.in_stand_mode) & ((self.age < 90) | (up >= 0.45) | (com_h >= 0.22))
        r_head_protect = torch.where(
            head_protect_active,
            0.70 * hb_clean_factor * ((head_h_mean - 0.07) / 0.20).clamp(0.0, 1.0),
            torch.zeros_like(up),
        )
        r_unload_bonus = torch.where(
            (self.init_hb >= 2.0) & newly_unloaded,
            torch.full_like(hb_mean, 4.0),
            torch.zeros_like(hb_mean),
        )
        early_roll = (self.age < 60).float()
        r_orient = 0.35 * early_roll * hb_safe.float() * ((up + 0.30) / 0.80).clamp(0.0, 1.0)
        r_roll_bonus = torch.where(newly_rolled_up, torch.full_like(up, 3.0), torch.zeros_like(up))

        # Downhill / side roll shaping when supine (up < 0.20) so Goose rolls smoothly onto side/stomach
        # before pushing up on slopes and steps (motion-gated so motionless floor-frozen poses earn 0.0).
        scan_g = w.raw_height_scan.reshape(self.num_envs, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
        scan_v = (scan_g > -0.85).float()
        left_h = (scan_g[:, 3:6, 6:9] * scan_v[:, 3:6, 6:9]).sum(dim=(1, 2)) / scan_v[:, 3:6, 6:9].sum(dim=(1, 2)).clamp_min(1.0)
        right_h = (scan_g[:, 3:6, 2:5] * scan_v[:, 3:6, 2:5]).sum(dim=(1, 2)) / scan_v[:, 3:6, 2:5].sum(dim=(1, 2)).clamp_min(1.0)
        lat_slope = (left_h - right_h).clamp(-0.35, 0.35)
        roll_vel = w.qvel[:, 3]
        has_lat_slope = lat_slope.abs() > 0.03
        downhill_roll_term = torch.where(
            has_lat_slope,
            (roll_vel * torch.sign(lat_slope)).clamp(0.0, 2.5) / 2.5,
            roll_vel.abs().clamp(0.0, 2.5) / 2.5,
        )
        side_align = (1.0 - up.abs()).clamp(0.0, 1.0)
        supine_active = (~self.in_stand_mode) & (up < 0.20) & (hb_max < 4.0)
        active_motion = (qd.abs().mean(dim=1) > 0.15) | (w.qvel[:, 3:6].abs().amax(dim=1) > 0.25)
        r_supine_roll = torch.where(
            supine_active & active_motion,
            0.55 * side_align + 0.45 * downhill_roll_term,
            torch.zeros_like(up),
        )

        # Anti-stagnation penalty: discourages passive frozen lying OR belly-sitting after 1.2 s (age > 60)
        stagnant = (self.age > 60) & ((~on_feet_only) | (up < 0.80) | (com_h < 0.22)) & (qd.abs().mean(dim=1) < 0.45)
        p_anti_stagnation = torch.where(stagnant, torch.full_like(up, 0.45), torch.zeros_like(up))

        foot_supp = torch.maximum(foot_norm_mean, foot_load_mean)
        both_loaded = (foot_supp.amin(dim=1) / 30.0).clamp(0.0, 1.0)
        any_loaded = 0.5 * ((foot_supp[:, 0] > 5.0).float() + (foot_supp[:, 1] > 5.0).float())
        flat_slope = ((foot_up_min - 0.78) / 0.18).clamp(0.0, 1.0)
        foot_mid_xy = w.foot_pos[:, :, :2].mean(dim=1)
        com_to_feet_xy = torch.norm(w.torso_com[:, :2] - foot_mid_xy, dim=1)
        feet_dist = torch.norm(w.foot_pos[:, 0, :2] - w.foot_pos[:, 1, :2], dim=1)
        under_com = torch.exp(-(com_to_feet_xy / 0.17).square()) * torch.exp(-((feet_dist - 0.27) / 0.14).square())
        r_feet = hb_safe.float() * torch.where(
            on_feet_only,
            0.80 * any_loaded + 1.40 * both_loaded * flat_slope + 0.80 * under_com,
            torch.where(stuck_on_floor, torch.zeros_like(up), 0.50 * both_loaded * flat_slope * under_com),
        )

        target_com_h = torch.where(
            on_overhang,
            torch.full_like(com_h, OVERHANG_STAND_COM_ABOVE_FLOOR_M),
            torch.full_like(com_h, STAND_COM_ABOVE_FLOOR_M),
        )
        h_norm = ((com_h - 0.12) / (target_com_h - 0.12)).clamp(0.0, 1.0)
        up_norm = ((up - 0.15) / 0.84).clamp(0.0, 1.0)
        r_height = hb_safe.float() * torch.where(
            on_feet_only,
            2.20 * h_norm + 1.20 * up_norm * (0.25 + 0.75 * h_norm),
            torch.where(stuck_on_floor, torch.zeros_like(h_norm), 0.35 * h_norm + 0.45 * other_unload * h_norm),
        )

        dh_best = (com_h - self.best_com_h).clamp_min(0.0)
        dup_best = (up - self.best_up).clamp_min(0.0)
        clean_rise = hb_safe & (hb_max < 2.0)
        r_progress = torch.where(hb_max < 2.0, 16.0 * dh_best + 8.0 * dup_best, torch.zeros_like(dh_best))
        self.best_com_h = torch.where(clean_rise, torch.maximum(self.best_com_h, com_h), self.best_com_h)
        self.best_up = torch.where(clean_rise, torch.maximum(self.best_up, up), self.best_up)

        knee_bend_mean = 0.5 * (q_j[:, 9].clamp_min(0.0) + (-q_j[:, 15]).clamp_min(0.0))
        tuck_sweet = torch.exp(-((knee_bend_mean - 0.95) / 0.45).square())
        r_tuck = torch.where(
            hb_safe & (self.age < 150) & (up >= 0.45) & (com_h < 0.25) & (~on_feet_only) & (sp_min >= -1e-6),
            0.55 * tuck_sweet * (0.30 + 0.70 * under_com),
            torch.zeros_like(up),
        )

        # Upright & quiet hold reward (overhangs target a ceiling-safe 0.285 m crouch >= 0.25 m eval gate)
        target_root_h = torch.where(
            on_overhang,
            torch.full_like(root_h, OVERHANG_STAND_ROOT_ABOVE_FLOOR_M),
            torch.full_like(root_h, STAND_HOLD_ROOT_ABOVE_FLOOR_M),
        )
        target_stand_q = torch.where(
            on_overhang[:, None],
            self.overhang_stand_ref_q[None, :],
            self.stand_ref_q[None, :],
        )
        z_err = (root_h - target_root_h).abs()
        q_leg_err_all = (q_j[:, 6:] - target_stand_q[:, 6:]).square().mean(dim=1)
        if self.slope_polish:
            on_steep_slope = (self.env_cat_id == self.slopes_multi_cat_id) | (self.env_cat_id == self.slope15_wide_cat_id)
            q_leg_err_no_ankle = (
                q_j.index_select(1, self.leg_non_ankle_idx) - target_stand_q.index_select(1, self.leg_non_ankle_idx)
            ).square().mean(dim=1)
            q_leg_err = torch.where(on_steep_slope, q_leg_err_no_ankle, q_leg_err_all)
        else:
            q_leg_err = q_leg_err_all
        q_upper_err = (q_j[:, :6] - target_stand_q[:, :6]).square().mean(dim=1)
        q_upper_l1 = (q_j[:, :5] - target_stand_q[:, :5]).abs().mean(dim=1)
        upper_neutral_factor = torch.where(
            on_overhang,
            torch.ones_like(q_upper_l1),
            0.55 * torch.exp(-q_upper_l1 / 0.55) + 0.45 * torch.exp(-q_upper_err / 0.10),
        )
        overhang_head_factor = torch.where(
            on_overhang,
            torch.exp(-((head_h_mean - 0.56).clamp_min(0.0) / 0.06).square()),
            torch.ones_like(head_h_mean),
        )
        qd_rms = torch.sqrt(qd.square().mean(dim=1) + 1e-8)
        calm = (
            0.65 * torch.exp(-(v_root / 0.09).square() - (w_ang / 0.30).square() - (qd_rms / 1.45).square())
            + 0.35 * torch.exp(-(v_lin / 0.035).square() - (w_ang / 0.16).square() - (qd_rms / 0.45).square())
        )
        foot_balance = torch.exp(-((foot_supp[:, 0] - foot_supp[:, 1]).abs() / 45.0).square())
        upright_gate = ((up - 0.85) / 0.13).clamp(0.0, 1.0) * ((com_h - 0.24) / 0.08).clamp(0.0, 1.0)
        up_tight = torch.exp(-((1.0 - up) / 0.08).square())
        still_gate = torch.exp(-(v_root / 0.14).square())
        r_stand_pose = (
            upright_gate
            * (0.35 + 0.65 * flat_slope * up_tight)
            * (0.45 + 0.55 * calm)
            * still_gate
            * (
                1.50 * torch.exp(-(z_err / 0.025).square())
                + 0.85 * torch.exp(-q_leg_err / 0.20)
                + 1.20 * upper_neutral_factor
            )
            * hb_clean_factor
            * overhang_head_factor
        )
        at_stand = hb_safe & (up >= 0.90) & (com_h >= 0.25) & bilateral_clean
        r_stand_lock = torch.where(
            at_stand,
            4.00
            * calm
            * still_gate
            * foot_balance
            * flat_slope
            * up_tight
            * torch.exp(-(z_err / 0.020).square())
            * overhang_head_factor
            * (0.25 + 0.75 * upper_neutral_factor),
            torch.zeros_like(calm),
        )

        # Lateral drift containment (tighter 0.18 m radius on cliff-4 tiles) + stronger cliff-support shaping
        on_cliff4 = self.cliff4_cat_mask[self.env_cat_id]
        drift_free_r = torch.where(
            on_cliff4,
            torch.full_like(xy_drift, CLIFF4_DRIFT_FREE_RADIUS_M),
            torch.full_like(xy_drift, DRIFT_FREE_RADIUS_M),
        )
        drift_scale = torch.where(
            on_cliff4,
            torch.full_like(xy_drift, CLIFF4_DRIFT_DECAY_SCALE_M),
            torch.full_like(xy_drift, DRIFT_DECAY_SCALE_M),
        )
        drift_excess = (xy_drift - drift_free_r).clamp_min(0.0)
        drift_factor = torch.exp(-(drift_excess / drift_scale).square())
        scan_world_z = w.qpos[:, 2:3] + w.raw_height_scan
        valid_patch_frac = (
            (w.raw_height_scan > -0.95) & (scan_world_z >= (floor_z[:, None] - 0.12))
        ).float().mean(dim=1)
        cliff_support_factor = 0.25 + 0.75 * valid_patch_frac.square()
        r_cliff_support = torch.where(
            on_feet_only & (com_h >= 0.20),
            1.25 * valid_patch_frac,
            torch.where(stuck_on_floor, torch.zeros_like(valid_patch_frac), 0.30 * valid_patch_frac * other_unload * h_norm),
        )

        # Track episode ROM / SP cleanliness separately for kipup vs hold
        sp_step_viol = torch.where(sp_active_bad | sp_worsened, (-sp_min - 1e-6).clamp_min(0.0), torch.zeros_like(sp_min))
        active_ex_vec = torch.where(self.passive_free, ex_j.clamp_min(0.0), torch.zeros_like(ex_j))
        jammed_ex_vec = torch.where(~self.passive_free, (ex_j - jammed_lim).clamp_min(0.0), torch.zeros_like(ex_j))
        rom_sum_step = (active_ex_vec + jammed_ex_vec).sum(dim=1)
        self.ep_max_rom = torch.maximum(self.ep_max_rom, effective_rom)
        self.kipup_max_rom = torch.where(~self.in_stand_mode, torch.maximum(self.kipup_max_rom, effective_rom), self.kipup_max_rom)
        self.hold_max_rom = torch.where(self.in_stand_mode, torch.maximum(self.hold_max_rom, effective_rom), self.hold_max_rom)
        self.ep_max_sp_viol = torch.maximum(self.ep_max_sp_viol, sp_step_viol)
        self.ep_rom_sum += rom_sum_step
        self.ep_sp_sum += sp_step_viol
        self.ep_rom_clean &= torch.where(self.in_stand_mode, effective_rom <= 0.001, effective_rom <= 0.025)
        self.ep_sp_clean &= ~(sp_active_bad | sp_worsened)
        self.ep_hb_clean &= ~hb_fault

        in_place_clean = self.ep_hb_clean & self.ep_rom_clean & self.ep_sp_clean & (xy_drift <= drift_free_r + 0.10)
        r_clean_full = (
            (
                3.00 * torch.exp(-self.hold_max_rom / 0.0010)
                + 6.00 * torch.exp(-self.kipup_max_rom / 0.009)
                + 4.00 * self.ep_hb_clean.float()
                + 4.00 * self.ep_sp_clean.float()
                + 1.50 * drift_factor
                + 10.00 * in_place_clean.float()
            )
            if self.polish_mode
            else (
                2.50 * torch.exp(-self.hold_max_rom / 0.0012)
                + 2.50 * torch.exp(-self.kipup_max_rom / 0.015)
                + 2.00 * self.ep_hb_clean.float()
                + 2.50 * self.ep_sp_clean.float()
                + 1.00 * drift_factor
                + 4.50 * in_place_clean.float()
            )
        )
        # Gate r_clean_bonus strictly on self.in_stand_mode so PPO cannot vibrate upright to dodge hold_tol;
        # provide only a tiny 0.20*calm entry bridge while stand_tick_ok counts up to STAND_STABLE_TICKS.
        r_clean_bonus = torch.where(
            at_stand & self.in_stand_mode,
            r_clean_full * still_gate * (0.35 + 0.65 * upper_neutral_factor),
            torch.zeros_like(up),
        )
        r_stand_entry_bridge = torch.where(
            (~self.in_stand_mode) & hb_safe & stand_tick_ok,
            0.20 * calm,
            torch.zeros_like(up),
        )

        # Multiplicative safety, hard-stop margin, drift containment & smoothness quality modulation (non-suicidal)
        rom_scale = torch.where(
            self.in_stand_mode,
            torch.full_like(effective_rom, 0.003),
            torch.full_like(effective_rom, 0.006 if self.polish_mode else 0.025),
        )
        rom_factor = torch.exp(-effective_rom / rom_scale)
        sp_depth = (-sp_min - 1e-6).clamp_min(0.0)
        sp_factor = torch.exp(-sp_depth / (0.00030 if self.polish_mode else 0.0008))
        delta_lim_stand = 0.11 if self.polish_mode else 0.10
        delta_lim = torch.where(self.in_stand_mode, torch.full_like(up, delta_lim_stand), torch.full_like(up, 0.15))[:, None]
        delta_over = (delta.abs() - delta_lim).clamp_min(0.0).sum(dim=1)
        smooth_k_stand = 3.5 if self.polish_mode else 2.5
        smooth_k = torch.where(self.in_stand_mode, torch.full_like(up, smooth_k_stand), torch.full_like(up, 0.45))
        smooth_factor = torch.exp(-smooth_k * delta_over)
        hw_factor = torch.exp(
            -2.0 * (w.thermal.float().amax(dim=1) - 0.78).clamp_min(0.0)
            - 1.5 * ((power_max - 680.0).clamp_min(0.0) / 70.0)
            - 1.5 * (1.0 - w.leg_guard_gain.float().amin(dim=1)).clamp_min(0.0)
        )
        nonbeak_free = self.passive_free & self.nonbeak_mask[None, :]
        q_pred = q_j + 0.08 * qd
        pred_ex = torch.maximum(self.hard_lo[None, :] - q_pred, q_pred - self.hard_hi[None, :]).clamp_min(0.0)
        pred_ex_sum = torch.where(nonbeak_free, pred_ex, torch.zeros_like(pred_ex)).sum(dim=1)
        stop_dist = torch.minimum(q_j - self.hard_lo[None, :], self.hard_hi[None, :] - q_j)
        tgt_stop_dist = torch.minimum(target - self.hard_lo[None, :], self.hard_hi[None, :] - target)
        cushion: torch.Tensor | float = self.polish_cushion if self.polish_mode else 0.055
        near_stop = ((cushion - stop_dist).clamp_min(0.0) / cushion) * nonbeak_free.float()
        tgt_near_stop = ((cushion - tgt_stop_dist).clamp_min(0.0) / cushion) * nonbeak_free.float()
        margin_k = torch.where(
            self.in_stand_mode,
            torch.full_like(up, 2.00),
            torch.full_like(up, 1.40 if self.polish_mode else 0.45),
        )
        tgt_margin_k = 0.85 if self.polish_mode else 0.25
        pred_ex_coeff = 14.0 if self.polish_mode else 7.0
        kipup_soft_ex = (
            torch.where(
                (~self.in_stand_mode) & (effective_rom > KIPUP_SOFT_EX_THRESH_RAD),
                (effective_rom - KIPUP_SOFT_EX_THRESH_RAD).clamp_max(0.20),
                torch.zeros_like(effective_rom),
            )
            if self.polish_mode
            else torch.zeros_like(effective_rom)
        )
        early_push = (
            ((~self.in_stand_mode) & (self.age < EARLY_TARGET_MARGIN_TICKS)).float()
            if self.polish_mode
            else torch.zeros_like(up)
        )
        is_prone_or_right = (self.env_fam_id == self.prone_fam_id) | (self.env_fam_id == self.right_fam_id)
        early_push_mult = torch.where(is_prone_or_right, torch.full_like(up, 2.20), torch.full_like(up, 1.40))
        early_tgt_over = (
            ((EARLY_TARGET_MARGIN_RAD - tgt_stop_dist).clamp_min(0.0) / EARLY_TARGET_MARGIN_RAD)
            * nonbeak_free.float()
        )
        margin_factor = torch.exp(
            -pred_ex_coeff * pred_ex_sum.clamp_max(0.80)
            - margin_k * near_stop.sum(dim=1).clamp_max(6.0)
            - tgt_margin_k * tgt_near_stop.sum(dim=1).clamp_max(6.0)
            - 36.0 * kipup_soft_ex
            - early_push_mult * early_push * early_tgt_over.sum(dim=1).clamp_max(6.0)
        )
        step_safety = hb_clean_factor * rom_factor * sp_factor * drift_factor * cliff_support_factor
        rise_safety = hb_clean_factor * drift_factor * cliff_support_factor * (0.35 + 0.65 * rom_factor * sp_factor)
        q_floor = 0.18 if self.polish_mode else 0.25
        quality = q_floor + (1.0 - q_floor) * (step_safety * smooth_factor * hw_factor * margin_factor)
        upright_jitter = (up >= 0.90) & on_feet_only & (v_root > UPRIGHT_JITTER_V_THRESH_MPS)
        p_upright_jitter = torch.where(
            upright_jitter,
            UPRIGHT_JITTER_PENALTY_SCALE * (v_root - UPRIGHT_JITTER_V_FLOOR_MPS).clamp(0.0, 1.0),
            torch.zeros_like(v_root),
        )
        # R3c/R3e --slope-polish: strong upright zero-velocity braking & hold reward on steep slopes
        speed_xy_sq = w.qvel[:, :2].square().sum(dim=1)
        if self.slope_polish:
            r_slope_still = torch.where(
                hb_safe & on_feet_only & (up >= 0.85) & (com_h >= 0.24),
                3.0 * torch.exp(-(v_lin / 0.10).square()) * torch.exp(-(w_ang / 0.25).square()) * up_tight,
                torch.zeros_like(up),
            )
            p_slope_vel_damp = torch.where(
                up >= 0.72,
                2.5 * speed_xy_sq.clamp_max(6.0) + 1.2 * (v_lin - 0.12).clamp(0.0, 2.5),
                torch.zeros_like(up),
            )
        else:
            r_slope_still = torch.zeros_like(up)
            p_slope_vel_damp = torch.zeros_like(up)
        base_pos = (
            r_alive
            + r_hb_unload
            + r_head_protect
            + r_orient
            + r_supine_roll
            + r_height
            + r_feet
            + r_tuck
            + r_cliff_support
            + r_stand_pose
            + r_stand_lock
            + r_slope_still
            + r_stand_entry_bridge
            + r_clean_bonus
        )
        fail_rew = torch.where(void_fault, torch.full_like(base_pos, VOID_FAULT_PENALTY), torch.zeros_like(base_pos))

        # Dual-Critic reward decomposition:
        #   rew_task: roll to prone/crouch, orient up_z, lift CoM, feet under CoM, stand tall, anti-stagnation (-0.45)
        #   rew_reg:  soft ROM/SP hinge barriers, smooth actions, head/beak unload protection, quiet hold
        non_stagnant = (~stagnant).float()
        rew_task_raw = (
            (r_alive + r_cliff_support) * non_stagnant
            + r_supine_roll
            + r_orient
            + r_height
            + r_feet
            + r_tuck
            + r_stand_pose
            + r_stand_lock
            + r_slope_still
            + r_stand_entry_bridge
            + r_roll_bonus
            + r_progress
            - p_anti_stagnation
            - p_slope_vel_damp
        )
        rew_task = torch.where(healthy, rew_task_raw, fail_rew)

        rom_hinge = (effective_rom - rom_tol).clamp_min(0.0)
        sp_hinge = (-sp_min - max(0.0, -float(sp_tol))).clamp_min(0.0)
        p_rom_barrier = (
            6.0 * effective_rom.clamp_max(0.50)
            + 18.0 * rom_hinge.clamp_max(0.35)
            + 2.5 * pred_ex_sum.clamp_max(0.80)
            + 0.25 * near_stop.sum(dim=1).clamp_max(6.0)
        )
        p_sp_barrier = 80.0 * sp_depth.clamp_max(0.05) + 120.0 * sp_hinge.clamp_max(0.05)
        p_hb_barrier = 0.25 * (hb_max - 2.0).clamp_min(0.0).clamp_max(20.0)
        p_smooth = 0.15 * delta.square().mean(dim=1) + 0.08 * delta2.square().mean(dim=1) + 0.35 * delta_over.clamp_max(4.0)
        p_hw = (
            1.0 * (w.thermal.float().amax(dim=1) - 0.78).clamp_min(0.0)
            + 0.6 * ((power_max - 680.0).clamp_min(0.0) / 70.0)
            + 0.8 * (1.0 - w.leg_guard_gain.float().amin(dim=1)).clamp_min(0.0)
        )
        r_reg_pos = (
            r_hb_unload
            + r_head_protect
            + r_unload_bonus
            + 0.40 * r_clean_bonus
            + torch.where(self.in_stand_mode & at_stand, 1.20 * calm * smooth_factor, torch.zeros_like(calm))
        )
        rew_reg_raw = r_reg_pos - p_rom_barrier - p_sp_barrier - p_hb_barrier - p_smooth - p_hw - p_upright_jitter
        rew_reg_kipup = rew_reg_raw.clamp_min(-1.25)
        rew_reg_eff = torch.where(self.in_stand_mode, rew_reg_raw, rew_reg_kipup)
        rew_reg = torch.where(healthy, rew_reg_eff, torch.zeros_like(rew_reg_raw))

        if self.use_dual_critic:
            reward = rew_task + self.dual_critic_reg_weight * rew_reg
        else:
            dense_reward = (
                base_pos * quality
                + r_unload_bonus
                + r_roll_bonus * rise_safety
                + r_progress * rise_safety
                - p_upright_jitter
                - p_slope_vel_damp
                - 0.02 * delta.square().mean(dim=1)
                - 0.01 * delta2.square().mean(dim=1)
            ).clamp_min(0.0)
            reward = torch.where(healthy, dense_reward, fail_rew)

        # Update history, mode switching & command BEFORE terminal observation snapshot
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)
        self.age += 1
        switched_to_stand = ~self.in_stand_mode & (self.stand_stable_ticks >= STAND_STABLE_TICKS)
        self.in_stand_mode |= switched_to_stand
        self._update_command(~failed)

        timeout = (self.age >= self.episode_ticks) & healthy
        done = failed | timeout
        terminal_obs = self.observe()

        curr_stand_now = (
            healthy
            & (up >= 0.90)
            & (com_h >= 0.25)
            & (foot_supp.amin(dim=1) > 2.0)
            & (foot_up_min >= 0.82)
            & on_feet_only
            & (hb_max <= 2.5)
        )
        stand_ok_now = (
            healthy
            & (up >= 0.90)
            & (com_h >= 0.25)
            & bilateral_clean
            & (v_root <= STAND_TICK_V_MAX_MPS)
            & (w_ang <= STAND_TICK_W_MAX_RPS)
        )
        up85_ok_now = healthy & (up >= 0.85) & (com_h >= 0.24) & hb_safe

        # Performance-gated curriculum progression driven by per-tier EMAs + progress floor
        for tid in range(4):
            tm = self.tier == tid
            if int(tm.sum().item()) >= 8:
                self.tier_stand_ema[tid] = 0.99 * self.tier_stand_ema[tid] + 0.01 * curr_stand_now[tm].float().mean()
                self.tier_up85_ema[tid] = 0.99 * self.tier_up85_ema[tid] + 0.01 * up85_ok_now[tm].float().mean()
        e0, e1, e2, e3 = [float(self.tier_stand_ema[i].item()) for i in range(4)]
        u2, u3 = float(self.tier_up85_ema[2].item()), float(self.tier_up85_ema[3].item())
        g1 = min(1.0, max(0.0, 0.5 * ((e0 - 0.15) / 0.45) + 0.5 * ((e1 - 0.10) / 0.40)))
        g2 = min(1.0, max(0.0, 0.5 * ((e1 - 0.15) / 0.40) + 0.5 * ((0.6 * e2 + 0.4 * u2 - 0.10) / 0.40)))
        g3 = min(1.0, max(0.0, 0.5 * ((e2 - 0.12) / 0.40) + 0.5 * ((0.6 * e3 + 0.4 * u3 - 0.08) / 0.35)))
        gate_target = 0.35 * g1
        if g1 > 0.65:
            gate_target = 0.35 + 0.35 * g2
        if g1 > 0.65 and g2 > 0.60:
            gate_target = 0.70 + 0.30 * g3
        target_level = max(gate_target, min(0.35, 0.45 * self.progress))
        if target_level > self.curr_level:
            self.curr_level = min(target_level, self.curr_level + 0.002)

        t23_done = done & (self.tier >= 2)
        if bool(t23_done.any()):
            ep_func_ok = timeout & self.in_stand_mode & self.ep_hb_clean & self.ep_sp_clean
            ep_strict_ok = (
                ep_func_ok & self.ep_rom_clean & (xy_drift <= drift_free_r + 0.10)
            ).float()
            ep_mining_score = (0.70 * ep_func_ok.float() + 0.30 * ep_strict_ok)[t23_done]
            flat_idx = self.env_cat_id[t23_done] * self.num_families + self.env_fam_id[t23_done]
            n_cells = self.num_cats * self.num_families
            counts = torch.zeros(n_cells, dtype=torch.float32, device=self.dev)
            sums = torch.zeros(n_cells, dtype=torch.float32, device=self.dev)
            counts.scatter_add_(0, flat_idx, torch.ones_like(ep_mining_score))
            sums.scatter_add_(0, flat_idx, ep_mining_score)
            c_mat = counts.view(self.num_cats, self.num_families)
            s_mat = sums.view(self.num_cats, self.num_families)
            valid_cell = c_mat >= 1.0
            cell_mean = torch.where(valid_cell, s_mat / c_mat.clamp_min(1.0), self.cat_fam_ema)
            self.cat_fam_ema = torch.where(
                valid_cell,
                0.95 * self.cat_fam_ema + 0.05 * cell_mean,
                self.cat_fam_ema,
            )

        t3 = self.tier == 3
        t3_denom = t3.float().sum().clamp_min(1.0)
        blind_m = self.extero_valid[:, 0] < 0.5
        perc_m = ~blind_m
        func_stand_now = stand_ok_now & self.ep_hb_clean & self.ep_sp_clean
        strict_stand_now = func_stand_now & self.ep_rom_clean
        if self.polish_mode:
            primary_progress = (
                0.20 * (self.in_stand_mode & func_stand_now).float()
                + 0.80 * (self.in_stand_mode & strict_stand_now & (xy_drift <= drift_free_r + 0.10)).float()
            )
        else:
            primary_progress = (
                0.20 * ((up + 0.30) / 1.28).clamp(0.0, 1.0)
                + 0.20 * h_norm
                + 0.20 * curr_stand_now.float()
                + 0.15 * stand_ok_now.float()
                + 0.25 * strict_stand_now.float()
            )

        stats: dict[str, torch.Tensor] = {
            "primary_metric_mean": primary_progress,
            "rew_task": rew_task,
            "rew_reg": rew_reg,
            "stagnant_rate_mean": stagnant.float(),
            "com_above_floor_mean": com_h,
            "xy_drift_mean": xy_drift,
            "xy_drift_max": xy_drift.max(),
            "valid_patch_frac_mean": valid_patch_frac,
            "upright_mean": up,
            "up85_rate_mean": up85_ok_now.float(),
            "curr_stand_rate_mean": curr_stand_now.float(),
            "stand_rate_mean": stand_ok_now.float(),
            "strict_stand_rate_mean": strict_stand_now.float(),
            "in_stand_mode_mean": self.in_stand_mode.float(),
            "upright_jitter_rate_mean": upright_jitter.float(),
            "hb_unload_rate_mean": self.hb_unloaded.float(),
            "hb_force_mean": hb_mean,
            "pull_force_n_mean": self.last_pull_n,
            "max_target_delta_mean": max_delta,
            "kipup_rom_max": self.kipup_max_rom.max(),
            "hold_rom_max": self.hold_max_rom.max(),
            "ep_rom_clean_mean": self.ep_rom_clean.float(),
            "ep_sp_clean_mean": self.ep_sp_clean.float(),
            "ep_hb_clean_mean": self.ep_hb_clean.float(),
            "tier0_stand_rate_mean": torch.full_like(com_h, e0),
            "tier1_stand_rate_mean": torch.full_like(com_h, e1),
            "tier2_stand_rate_mean": torch.full_like(com_h, e2),
            "tier3_curr_stand_rate_mean": (curr_stand_now & t3).float().sum() / t3_denom * self.num_envs if bool(t3.any()) else torch.zeros_like(com_h),
            "tier3_stand_rate_mean": (stand_ok_now & t3).float().sum() / t3_denom * self.num_envs if bool(t3.any()) else torch.zeros_like(com_h),
            "blind_stand_rate_mean": (stand_ok_now & blind_m).float().sum() / blind_m.float().sum().clamp_min(1.0) * self.num_envs if bool(blind_m.any()) else torch.zeros_like(com_h),
            "perceptive_stand_rate_mean": (stand_ok_now & perc_m).float().sum() / perc_m.float().sum().clamp_min(1.0) * self.num_envs if bool(perc_m.any()) else torch.zeros_like(com_h),
            "hb_faults": hb_fault.sum(),
            "rom_faults": rom_fault.sum(),
            "sp_faults": sp_fault.sum(),
            "smooth_faults": hold_smooth_fault.sum(),
            "stand_fall_faults": stand_fall_fault.sum(),
            "void_faults": void_fault.sum(),
            "overflow_faults": (w.overflow != 0).sum(),
            "timeouts": timeout.sum(),
            "curriculum_level_mean": torch.full_like(com_h, self.curr_level),
        }
        for c_idx, cat in enumerate(self.category_names):
            cm = self.env_cat_id == c_idx
            if bool(cm.any()):
                stats[f"tile_{cat}_stand_mean"] = (stand_ok_now & cm).float().sum() / cm.float().sum().clamp_min(1.0) * self.num_envs

        self.reset(done)
        return self.observe(), terminal_obs, reward, done, timeout, stats

    def snapshot(self) -> dict[str, Any]:
        fields = (
            "age",
            "tier",
            "env_cat_id",
            "env_fam_id",
            "init_xy",
            "init_xipos_z",
            "init_hb",
            "init_excess",
            "passive_free",
            "init_self_pen",
            "self_pen_cleared",
            "hb_low_streak",
            "hb_high_rise_streak",
            "hb_cat_streak",
            "hb_unloaded",
            "has_risen",
            "best_com_h",
            "best_up",
            "has_rolled_up",
            "stand_stable_ticks",
            "in_stand_mode",
            "last_pull_n",
            "ep_rom_clean",
            "ep_sp_clean",
            "ep_hb_clean",
            "ep_max_rom",
            "kipup_max_rom",
            "hold_max_rom",
            "ep_max_sp_viol",
            "ep_rom_sum",
            "ep_sp_sum",
            "tier_stand_ema",
            "tier_up85_ema",
            "cat_fam_ema",
            "prev_com",
            "com_vel",
            "history",
            "command",
            "previous",
            "last_target",
            "prev_target_delta",
            "extero_valid",
            "actor_scan",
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
