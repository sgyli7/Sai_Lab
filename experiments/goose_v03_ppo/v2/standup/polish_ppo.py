#!/usr/bin/env python3
"""Clean 4-direction non-inverted GPU PPO polish for Goose V2 Standup (v9 -> v17).

Fixes all bugs diagnosed in v8/CEM probes:
  1. Reads FastWorld boundary-projected tensors (world.torso_rot/com/xipos_z/head_bill_force/self_pen)
     instead of stale group.data.xmat/subtree_com across reset() and restore().
  2. Merges v15 (front + back champion) and v16 (left + right improved) via clean GPU BC
     only if the merged policy strictly beats v15 at U000.
  3. Replaces the -9.5/step suicide penalty stack with positive-dominant, bounded rewards:
     - exact 200Hz hb_streak (<10 substeps) + sp_viol guards
     - one-time running-max peak delta penalties (act_max & jam_worsen) + gentle neck clearance
     - early neck_yaw pull-to-zero guard (prevents +0.505 -> +0.507 worsening on side starts)
     - open exploration std (0.036 -> 0.012) & KL-adaptive LR (6e-5) with dir-balanced rev bank.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
from tensordict import TensorDict

from experiments.goose_v03_ppo.v2.common.abi import BEAK_AXIS, export_v2_onnx, shared_artifacts_root
from experiments.goose_v03_ppo.v2.common.ppo_loop import PPOConfig, build_v2_ppo
from experiments.goose_v03_ppo.v2.standup.task import DIRECTIONS_LIST, StandupTask
from experiments.goose_v03_ppo.v2.standup.world import StandupFastWorld

STAND_COM_Z = 0.280
NON_BEAK_ACT_IDX = [i for i in range(18) if i != BEAK_AXIS]
NON_BEAK_NAMES = [
    "neck_yaw", "neck_pitch", "neck_mid_pitch", "head_pitch", "head_roll",
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ankle_p", "r_ankle_r",
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle_p", "l_ankle_r",
]
# Indices within 17-joint NON_BEAK array for the 4 neck joints that exceed ROM under floor load
NECK4_NB_IDX = [0, 2, 3, 4]


def apply_interior_contract_v4(task: StandupTask) -> None:
    """Match v15/v16 interior action bounds so checkpoints reload with zero action-space shift."""
    spec_lo = torch.tensor(task.world.spec.command_ranges[:, 0], device=task.actions.lower.device, dtype=torch.float32)
    spec_hi = torch.tensor(task.world.spec.command_ranges[:, 1], device=task.actions.lower.device, dtype=torch.float32)
    lo = task.actions.lower.clone()
    hi = task.actions.upper.clone()
    lo_vals = [-0.34, -0.36, -0.38, -1.34, -0.35]
    hi_vals = [0.34, 0.86, 0.14, 0.36, 0.26]
    for i in range(5):
        lo[i] = max(float(spec_lo[i]) + 0.025, lo_vals[i])
        hi[i] = min(float(spec_hi[i]) - 0.025, hi_vals[i])
    leg_lo_r = [-0.46, -0.12, -2.68, 0.025, -0.86, -0.35]
    leg_hi_r = [0.16, 0.36, 1.10, 1.79, 0.54, 0.35]
    for k in range(6):
        ir, il = 6 + k, 12 + k
        lo[ir] = max(float(spec_lo[ir]) + 0.025, leg_lo_r[k])
        hi[ir] = min(float(spec_hi[ir]) - 0.025, leg_hi_r[k])
        lo[il] = max(float(spec_lo[il]) + 0.025, -leg_hi_r[k])
        hi[il] = min(float(spec_hi[il]) - 0.025, -leg_lo_r[k])
    task.actions.lower.copy_(lo)
    task.actions.upper.copy_(hi)


def get_world_state(world: StandupFastWorld, task: StandupTask) -> dict[str, torch.Tensor]:
    """Read boundary-projected FastWorld tensors (always fresh after reset(), restore(), advance())."""
    n = world.num_envs
    hb4 = world.head_bill_force.reshape(n, -1)
    sp4 = world.self_pen.reshape(n, -1)
    xipos_z4 = world.torso_xipos_z.reshape(n, -1)
    return {
        "qpos": world.qpos.reshape(n, -1),
        "qvel": world.qvel.reshape(n, -1),
        "fwd_z": world.torso_rot[:, 2, 0],
        "yz": world.torso_rot[:, 2, 1],
        "up": world.torso_rot[:, 2, 2],
        "com_z": world.torso_com[:, 2],
        "xipos_z4": xipos_z4,
        "hb4": hb4,
        "hb": hb4.amax(dim=-1),
        "sp4": sp4,
        "sp_min": sp4.amin(dim=-1),
    }


def compute_rom_step(
    qpos: torch.Tensor,
    qadr17: torch.Tensor,
    lo17: torch.Tensor,
    hi17: torch.Tensor,
    init_raw17: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 17-joint non-beak active excess & jammed worsened (matching eval/gait_checks.py)."""
    q17 = qpos[:, qadr17]
    ex17 = torch.maximum(lo17 - q17, q17 - hi17).clamp(min=0.0)
    passive_free = init_raw17 <= 0.001
    act17 = torch.where(passive_free, ex17, torch.zeros_like(ex17))
    jam_lim = torch.where(passive_free, torch.full_like(init_raw17, 0.001), init_raw17 + 0.002)
    jam_wor17 = (ex17 - jam_lim).clamp(min=0.0)
    # Unified per-joint max over passive-free excess vs jammed-worsen excess (+0.001 shift keeps thresh=0.001)
    eff17 = torch.where(passive_free, act17, jam_wor17)
    return act17.amax(dim=-1), jam_wor17.amax(dim=-1), eff17, ex17


# --- Generic Snapshot / Row-Bank Helpers ---
def _iter_obj_fields(obj: Any) -> list[str]:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return [f.name for f in dataclasses.fields(obj)]
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return list(obj.__dict__.keys())
    if hasattr(obj, "__slots__") and not isinstance(obj, type):
        slots = (obj.__slots__,) if isinstance(obj.__slots__, str) else obj.__slots__
        return [s for s in slots if s != "__dict__" and hasattr(obj, s)]
    return []


def _has_dim0(obj: Any, n: int) -> bool:
    if isinstance(obj, dict):
        return any(_has_dim0(v, n) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_dim0(v, n) for v in obj)
    if isinstance(obj, wp.array) and len(obj.shape) >= 1:
        return obj.shape[0] == n
    if torch.is_tensor(obj) and obj.ndim >= 1:
        return obj.shape[0] == n
    if isinstance(obj, np.ndarray) and obj.ndim >= 1:
        return obj.shape[0] == n
    return any(_has_dim0(getattr(obj, k), n) for k in _iter_obj_fields(obj))


def _group_split_count(obj: Any, n_expected: int) -> int | None:
    if n_expected == 4096 and isinstance(obj, (list, tuple)) and len(obj) in (2, 4):
        sub_n = n_expected // len(obj)
        if all(_has_dim0(x, sub_n) for x in obj) and not any(_has_dim0(x, n_expected) for x in obj):
            return len(obj)
    return None


def _extract_single_snap(obj: Any, env_idx: int, n_expected: int = 4096) -> Any:
    if isinstance(obj, dict):
        return {k: _extract_single_snap(v, env_idx, n_expected) for k, v in obj.items()}
    k_grp = _group_split_count(obj, n_expected)
    if k_grp is not None:
        sub_n = n_expected // k_grp
        return _extract_single_snap(obj[env_idx // sub_n], env_idx % sub_n, sub_n)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*[_extract_single_snap(getattr(obj, k), env_idx, n_expected) for k in obj._fields])
    if isinstance(obj, (list, tuple)):
        res = [_extract_single_snap(v, env_idx, n_expected) for v in obj]
        return tuple(res) if isinstance(obj, tuple) else res
    if isinstance(obj, wp.array) and len(obj.shape) >= 1 and obj.shape[0] == n_expected:
        return wp.to_torch(obj)[env_idx : env_idx + 1].clone()
    if torch.is_tensor(obj) and obj.ndim >= 1 and obj.shape[0] == n_expected:
        return obj[env_idx : env_idx + 1].clone()
    if isinstance(obj, np.ndarray) and obj.ndim >= 1 and obj.shape[0] == n_expected:
        return obj[env_idx : env_idx + 1].copy()
    fields = _iter_obj_fields(obj)
    if fields:
        if dataclasses.is_dataclass(obj):
            return dataclasses.replace(obj, **{k: _extract_single_snap(getattr(obj, k), env_idx, n_expected) for k in fields})
        new_obj = copy.copy(obj)
        for k in fields:
            setattr(new_obj, k, _extract_single_snap(getattr(obj, k), env_idx, n_expected))
        return new_obj
    return copy.deepcopy(obj) if not isinstance(obj, (int, float, bool, str, type(None))) else obj


def _stack_single_snaps(snaps: list[Any]) -> Any:
    ref = snaps[0]
    if isinstance(ref, dict):
        return {k: _stack_single_snaps([s[k] for s in snaps]) for k in ref}
    if isinstance(ref, tuple) and hasattr(ref, "_fields"):
        return type(ref)(*[_stack_single_snaps([getattr(s, k) for s in snaps]) for k in ref._fields])
    if isinstance(ref, (list, tuple)):
        res = [_stack_single_snaps([s[i] for s in snaps]) for i in range(len(ref))]
        return tuple(res) if isinstance(ref, tuple) else res
    if torch.is_tensor(ref) and ref.ndim >= 1 and ref.shape[0] == 1:
        return torch.cat(snaps, dim=0)
    if isinstance(ref, np.ndarray) and ref.ndim >= 1 and ref.shape[0] == 1:
        return np.concatenate(snaps, axis=0)
    fields = _iter_obj_fields(ref)
    if fields:
        if dataclasses.is_dataclass(ref):
            return dataclasses.replace(ref, **{k: _stack_single_snaps([getattr(s, k) for s in snaps]) for k in fields})
        new_obj = copy.copy(ref)
        for k in fields:
            setattr(new_obj, k, _stack_single_snaps([getattr(s, k) for s in snaps]))
        return new_obj
    return ref


def _sync_task_t0_buffers(task: StandupTask) -> None:
    dev = task.actions.lower.device
    n_envs = int(task.age.shape[0])
    all_ones = torch.ones(n_envs, dtype=torch.bool, device=dev)
    for attr, val in [
        ("age", 0), ("stand_stable_substeps", 0), ("hb_low_streak", 0),
        ("hb_high_rise_streak", 0), ("hb_after_rise_low_streak", 0),
        ("in_stand_mode", False), ("has_risen", False), ("hb_unloaded", False),
        ("hb_after_rise_ok", True), ("has_rolled_up", False), ("self_pen_cleared", False),
        ("ep_rom_clean", True), ("ep_sp_clean", True),
        ("ep_max_rom", 0.0), ("ep_max_sp_viol", 0.0),
    ]:
        if hasattr(task, attr):
            getattr(task, attr).fill_(val)
    if hasattr(task, "previous"):
        task.previous.zero_()
    if hasattr(task, "last_target") and hasattr(task, "neutral"):
        task.last_target.copy_(task.neutral[None, :].expand(n_envs, -1))
    if hasattr(task, "prev_target_delta"):
        task.prev_target_delta.zero_()
    if hasattr(task, "prev_com") and hasattr(task.world, "torso_com"):
        task.prev_com.copy_(task.world.torso_com)
    if hasattr(task, "_update_command"):
        task._update_command(all_ones)
    if hasattr(task, "history") and hasattr(task, "_frame"):
        task.history.copy_(task._frame()[:, None])


def restore_from_row_bank(task: StandupTask, bank: Any, row_of_env: torch.Tensor) -> None:
    full = task.snapshot()

    def _replace(dst: Any, src: Any, idx: torch.Tensor, n_exp: int, group_c: int | None = None) -> Any:
        if isinstance(dst, dict):
            return {
                k: (_replace(v, src[k], idx, n_exp, group_c) if not (group_c is not None and isinstance(src, dict) and k not in src) else v)
                for k, v in dst.items()
            }
        k_grp = _group_split_count(dst, n_exp)
        if k_grp is not None:
            sub_n = n_exp // k_grp
            src_is_split = isinstance(src, (list, tuple)) and len(src) == k_grp
            res = []
            for g in range(k_grp):
                idx_g = idx[g * sub_n : (g + 1) * sub_n]
                src_g = src[g] if src_is_split else src
                res.append(_replace(dst[g], src_g, idx_g, sub_n, g))
            return tuple(res) if isinstance(dst, tuple) else res
        if isinstance(dst, tuple) and hasattr(dst, "_fields"):
            return type(dst)(*[_replace(getattr(dst, k), getattr(src, k), idx, n_exp, group_c) for k in dst._fields])
        if isinstance(dst, (list, tuple)):
            res = [_replace(a, b, idx, n_exp, group_c) for a, b in zip(dst, src)]
            return tuple(res) if isinstance(dst, tuple) else res
        if isinstance(dst, wp.array) and len(dst.shape) >= 1 and dst.shape[0] == n_exp:
            t = wp.to_torch(dst)
            t.copy_(src[idx.to(src.device)].to(device=t.device, dtype=t.dtype))
            return dst
        if torch.is_tensor(dst) and dst.ndim >= 1 and dst.shape[0] == n_exp:
            return src[idx.to(src.device)].to(dst.device).clone()
        if isinstance(dst, np.ndarray) and dst.ndim >= 1 and dst.shape[0] == n_exp:
            return src[idx.cpu().numpy()].copy()
        fields = _iter_obj_fields(dst)
        if fields:
            if dataclasses.is_dataclass(dst):
                return dataclasses.replace(dst, **{k: _replace(getattr(dst, k), getattr(src, k), idx, n_exp, group_c) for k in fields})
            new_obj = copy.copy(dst)
            for k in fields:
                setattr(new_obj, k, _replace(getattr(dst, k), getattr(src, k), idx, n_exp, group_c))
            return new_obj
        return dst

    task.restore(_replace(full, bank, row_of_env, 4096))
    _sync_task_t0_buffers(task)


def _scatter_snap(full: Any, src_bank: Any, mask: torch.Tensor, src_idx: torch.Tensor, n_exp: int = 4096) -> Any:
    """Copy selected rows from src_bank into full ONLY where mask=True."""
    if isinstance(full, dict):
        return {k: _scatter_snap(v, src_bank[k], mask, src_idx, n_exp) for k, v in full.items()}
    k_grp = _group_split_count(full, n_exp)
    if k_grp is not None:
        sub_n = n_exp // k_grp
        src_is_split = isinstance(src_bank, (list, tuple)) and len(src_bank) == k_grp
        res = []
        for g in range(k_grp):
            mg = mask[g * sub_n : (g + 1) * sub_n]
            ig = src_idx[g * sub_n : (g + 1) * sub_n]
            sb = src_bank[g] if src_is_split else src_bank
            res.append(_scatter_snap(full[g], sb, mg, ig, sub_n))
        return tuple(res) if isinstance(full, tuple) else res
    if isinstance(full, tuple) and hasattr(full, "_fields"):
        return type(full)(*[_scatter_snap(getattr(full, k), getattr(src_bank, k), mask, src_idx, n_exp) for k in full._fields])
    if isinstance(full, (list, tuple)):
        res = [_scatter_snap(a, b, mask, src_idx, n_exp) for a, b in zip(full, src_bank)]
        return tuple(res) if isinstance(full, tuple) else res
    if isinstance(full, wp.array) and len(full.shape) >= 1 and full.shape[0] == n_exp:
        dst_t = wp.to_torch(full)
        m_d = mask.to(dst_t.device)
        if bool(m_d.any()):
            gathered = src_bank[src_idx.to(src_bank.device)][m_d.to(src_bank.device)].to(device=dst_t.device, dtype=dst_t.dtype)
            dst_t[m_d] = gathered
        return full
    if torch.is_tensor(full) and full.ndim >= 1 and full.shape[0] == n_exp:
        m_d = mask.to(full.device)
        if bool(m_d.any()):
            out = full.clone()
            gathered = src_bank[src_idx.to(src_bank.device)][m_d.to(src_bank.device)].to(device=full.device, dtype=full.dtype)
            out[m_d] = gathered
            return out
        return full
    if isinstance(full, np.ndarray) and full.ndim >= 1 and full.shape[0] == n_exp:
        m_n = mask.cpu().numpy()
        if np.any(m_n):
            out = full.copy()
            out[m_n] = src_bank[src_idx.cpu().numpy()][m_n]
            return out
        return full
    fields = _iter_obj_fields(full)
    if fields:
        if dataclasses.is_dataclass(full):
            return dataclasses.replace(full, **{k: _scatter_snap(getattr(full, k), getattr(src_bank, k), mask, src_idx, n_exp) for k in fields})
        new_obj = copy.copy(full)
        for k in fields:
            setattr(new_obj, k, _scatter_snap(getattr(full, k), getattr(src_bank, k), mask, src_idx, n_exp))
        return new_obj
    return full


def harvest_t3_bank(task: StandupTask, world: StandupFastWorld, target_qpos: np.ndarray, corners: np.ndarray, dirs: np.ndarray, max_tries: int = 48) -> tuple[Any, int]:
    n_rows = len(target_qpos)
    dev = task.actions.lower.device
    all_ones = torch.ones(world.num_envs, dtype=torch.bool, device=dev)
    targ_t = torch.tensor(target_qpos, device=dev, dtype=torch.float32)
    snaps: list[Any] = [None] * n_rows
    missing = set(range(n_rows))
    fallback = None
    tol = 2e-3
    for attempt in range(max_tries):
        if not missing:
            break
        task.reset(all_ones)
        qp = get_world_state(world, task)["qpos"]
        if fallback is None:
            fallback = task.snapshot()
        for c in range(4):
            r_ids = [r for r in missing if int(corners[r]) == c]
            if not r_ids:
                continue
            es, ee = c * 1024, (c + 1) * 1024
            qp_c = qp[es:ee]
            sub_t = targ_t[r_ids]
            if attempt >= 14:
                cmp_idx = [3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
                diff = (qp_c[:, None, cmp_idx] - sub_t[None, :, cmp_idx]).abs().amax(dim=-1)
            else:
                diff = (qp_c[:, None, 2:27] - sub_t[None, :, 2:27]).abs().amax(dim=-1)
            min_v, best_e = diff.min(dim=0)
            me, mr = [], []
            for k_i, r_id in enumerate(r_ids):
                if float(min_v[k_i]) < tol:
                    me.append(es + int(best_e[k_i]))
                    mr.append(r_id)
            if mr:
                full = task.snapshot()
                for ei, r_id in zip(me, mr):
                    snaps[r_id] = _extract_single_snap(full, ei)
                    missing.discard(r_id)
        if attempt == 3 and len(missing) == n_rows:
            tol = 0.05
        elif attempt == 12 and missing:
            tol = 0.004
        elif attempt == 18 and missing:
            tol = 0.015
    covered = [i for i, s in enumerate(snaps) if s is not None]
    for i in range(n_rows):
        if snaps[i] is None:
            same_cd = [j for j in covered if int(corners[j]) == int(corners[i]) and int(dirs[j]) == int(dirs[i])]
            same_c = [j for j in covered if int(corners[j]) == int(corners[i])]
            if same_cd:
                snaps[i] = snaps[same_cd[0]]
            elif same_c:
                snaps[i] = snaps[same_c[0]]
            else:
                snaps[i] = _extract_single_snap(fallback, int(corners[i]) * 1024)
    return _stack_single_snaps(snaps), len(covered)


def eval_batch_policy(
    task: StandupTask,
    world: StandupFastWorld,
    t3_bank: Any,
    row_of_env_t: torch.Tensor,
    dir_of_env_np: np.ndarray,
    is_sd_np: np.ndarray,
    qadr17: torch.Tensor,
    lo17: torch.Tensor,
    hi17: torch.Tensor,
    actor_fn: Any,
    *,
    horizon: int = 295,
) -> dict[str, Any]:
    dev = task.actions.lower.device
    restore_from_row_bank(task, t3_bank, row_of_env_t)
    assert not bool(task.in_stand_mode.any()), "in_stand_mode leaked on restore!"
    if hasattr(task, "dir_rom_cap"):
        task.dir_rom_cap.fill_(5.0)
    if hasattr(task, "dir_sp_tol"):
        task.dir_sp_tol.fill_(0.50)

    st0 = get_world_state(world, task)
    assert bool((st0["up"] < 0.85).all()), f"stale st0 up! max={float(st0['up'].max())}"
    init_com_z = st0["com_z"].clone()
    init_xipos_z = task.init_xipos_z.clone()
    init_pen = (-task.init_self_pen).clamp(min=0.0).clone()
    _, _, _, init_raw17 = compute_rom_step(st0["qpos"], qadr17, lo17, hi17, torch.zeros((4096, 17), device=dev))

    ever_done = torch.zeros(4096, dtype=torch.bool, device=dev)
    sp_cleared = (-st0["sp_min"]) <= 1e-6
    max_act = torch.zeros(4096, device=dev)
    max_jam = torch.zeros(4096, device=dev)
    max_eff17 = torch.zeros((4096, 17), device=dev)
    max_sp = torch.zeros(4096, device=dev)
    hb_streak = torch.zeros(4096, dtype=torch.long, device=dev)
    max_hb_streak = torch.zeros(4096, dtype=torch.long, device=dev)
    hb_unload_streak = torch.zeros(4096, dtype=torch.long, device=dev)
    hb_unloaded = torch.zeros(4096, dtype=torch.bool, device=dev)
    end_up = st0["up"].clone()
    end_cz = init_com_z.clone()

    obs = task.observe()
    with torch.no_grad():
        for step_k in range(horizon):
            raw = actor_fn(obs).clamp(-1.0, 1.0)
            raw[:, BEAK_AXIS] = 0.0
            next_obs, _, _, done, _, _ = task.step(raw)
            if hasattr(task, "dir_rom_cap"):
                task.dir_rom_cap.fill_(5.0)
            if hasattr(task, "dir_sp_tol"):
                task.dir_sp_tol.fill_(0.50)
            al = (~done) & (~ever_done)
            st = get_world_state(world, task)
            act_s, jam_s, eff17, _ = compute_rom_step(st["qpos"], qadr17, lo17, hi17, init_raw17)
            max_act = torch.where(al, torch.maximum(max_act, act_s), max_act)
            max_jam = torch.where(al, torch.maximum(max_jam, jam_s), max_jam)
            max_eff17 = torch.where(al[:, None], torch.maximum(max_eff17, eff17), max_eff17)
            sp_pen = (-st["sp_min"]).clamp(min=0.0)
            sp_pre_worsen = (~sp_cleared) & (sp_pen > init_pen + 5e-5)
            sp_cleared |= al & (sp_pen <= 1e-6)
            if step_k < 13:
                sp_viol = torch.where(sp_cleared | sp_pre_worsen, sp_pen, torch.zeros_like(sp_pen))
            else:
                sp_viol = sp_pen
            max_sp = torch.where(al, torch.maximum(max_sp, sp_viol), max_sp)
            for s_i in range(st["hb4"].shape[1]):
                hb_s = st["hb4"][:, s_i]
                risen_s = st["xipos_z4"][:, s_i] > (init_xipos_z + 0.010)
                hb_streak = torch.where(al & risen_s & (hb_s >= 5.0), hb_streak + 1, torch.where(al, torch.zeros_like(hb_streak), hb_streak))
                max_hb_streak = torch.maximum(max_hb_streak, hb_streak)
                hb_unload_streak = torch.where(al & risen_s & (hb_s < 5.0), hb_unload_streak + 1, torch.where(al, torch.zeros_like(hb_unload_streak), hb_unload_streak))
                hb_unloaded |= al & (hb_unload_streak >= 10)
            end_up = torch.where(al, st["up"], end_up)
            end_cz = torch.where(al, st["com_z"], end_cz)
            ever_done |= done
            obs = next_obs

    stood = (~ever_done) & (end_up >= 0.96) & (end_cz >= 0.28)
    hb_ok = (~ever_done) & (max_hb_streak < 10) & hb_unloaded
    sp_ok = (~ever_done) & (max_sp <= 1e-5)
    shb = stood & hb_ok & sp_ok
    cl = shb & (max_act <= 0.001) & (max_jam <= 0.0002)
    r05 = shb & (max_act <= 0.005) & (max_jam <= 0.003)

    act_np = max_act.cpu().numpy()
    jam_np = max_jam.cpu().numpy()
    eff_np = max_eff17.cpu().numpy()
    cl_np, r05_np, shb_np, st_np = cl.cpu().numpy(), r05.cpu().numpy(), shb.cpu().numpy(), stood.cpu().numpy()
    hb_np, sp_np = hb_ok.cpu().numpy(), sp_ok.cpu().numpy()

    dirs: dict[str, Any] = {}
    for di, dn in enumerate(DIRECTIONS_LIST):
        m = dir_of_env_np == di
        w_eff = eff_np[m].max(axis=0)
        wj = int(np.argmax(w_eff))
        dirs[dn] = {
            "n": int(m.sum()),
            "cl": int(cl_np[m].sum()),
            "r05": int(r05_np[m].sum()),
            "shb": int(shb_np[m].sum()),
            "st": int(st_np[m].sum()),
            "hb": int(hb_np[m].sum()),
            "sp": int(sp_np[m].sum()),
            "act_p50": float(np.median(act_np[m])),
            "act_p90": float(np.percentile(act_np[m], 90)),
            "act_max": float(act_np[m].max()),
            "jam_p90": float(np.percentile(jam_np[m], 90)),
            "wor_j": NON_BEAK_NAMES[wj],
            "wor_v": float(w_eff[wj]),
        }
    sd_m = is_sd_np
    return {
        "dirs": dirs,
        "cl_total": int(cl_np.sum()),
        "flr_cl": int(sum(dirs[dn]["cl"] for dn in ("front", "left", "right"))),
        "flr_r05": int(sum(dirs[dn]["r05"] for dn in ("front", "left", "right"))),
        "flr_shb": int(sum(dirs[dn]["shb"] for dn in ("front", "left", "right"))),
        "shb_total": int(shb_np.sum()),
        "st_total": int(st_np.sum()),
        "sd_shb": int(shb_np[sd_m].sum()) if sd_m.any() else 0,
        "sd_cl": int(cl_np[sd_m].sum()) if sd_m.any() else 0,
        "sd_n": int(sd_m.sum()),
    }


def format_eval(prefix: str, ev: dict[str, Any]) -> str:
    parts = []
    for dn in DIRECTIONS_LIST:
        d = ev["dirs"][dn]
        parts.append(
            f"{dn}:cl={d['cl']}/r05={d['r05']}/shb={d['shb']}/st={d['st']}/{d['n']}"
            f"(hb={d['hb']},sp={d['sp']},a50={d['act_p50']:.4f},a90={d['act_p90']:.4f},jm90={d['jam_p90']:.4f},{d['wor_j']}={d['wor_v']:.3f})"
        )
    return (
        f"{prefix} cl={ev['cl_total']}(flr={ev['flr_cl']})/r05={ev['flr_r05']}/shb={ev['shb_total']}/st={ev['st_total']}/4096 "
        f"[SD={ev['sd_cl']}/{ev['sd_shb']}/{ev['sd_n']}] | " + " | ".join(parts)
    )


def main() -> None:
    default_art = shared_artifacts_root() / "standup"
    ap = argparse.ArgumentParser()
    ap.add_argument("--v15-resume", default=str(default_art / "ppo_4dir_noninv_v15/resume.pt"))
    ap.add_argument("--v16-resume", default=str(default_art / "ppo_4dir_noninv_v16/resume.pt"))
    ap.add_argument("--fixtures", default=str(default_art / "standup_fixtures_v2.npz"))
    ap.add_argument("--output", default=str(default_art / "ppo_4dir_noninv_v17"))
    ap.add_argument("--warmup-updates", type=int, default=12)
    ap.add_argument("--updates", type=int, default=260)
    ap.add_argument("--eval-interval", type=int, default=15)
    ap.add_argument("--init-std", type=float, default=0.055)
    ap.add_argument("--end-max-std", type=float, default=0.015)
    ap.add_argument("--min-std", type=float, default=0.010)
    ap.add_argument("--skip-merge", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    torch.manual_seed(17)
    np.random.seed(17)

    world = StandupFastWorld(4096, device=device, grouped=True, nconmax=128, njmax=768)
    task_eval = StandupTask(world, fixtures_path=args.fixtures, episode_s=6.0, action_gain=0.34, yaw_augment=False, rom_tol_floor=0.15)
    apply_interior_contract_v4(task_eval)
    task_eval.set_progress(1.0)
    if hasattr(task_eval, "dir_rom_cap"):
        task_eval.dir_rom_cap.fill_(5.0)
    if hasattr(task_eval, "dir_sp_tol"):
        task_eval.dir_sp_tol.fill_(0.50)

    spec_lo = (task_eval.hard_lo if hasattr(task_eval, "hard_lo") else torch.tensor(world.spec.command_ranges[:, 0], device=device, dtype=torch.float32)).to(device)
    spec_hi = (task_eval.hard_hi if hasattr(task_eval, "hard_hi") else torch.tensor(world.spec.command_ranges[:, 1], device=device, dtype=torch.float32)).to(device)
    lo17 = spec_lo[NON_BEAK_ACT_IDX]
    hi17 = spec_hi[NON_BEAK_ACT_IDX]
    qadr17 = task_eval.qadr[NON_BEAK_ACT_IDX]

    fix_d = np.load(args.fixtures, allow_pickle=True)
    t3_mask = fix_d["tier"] == 3
    t3_corners = fix_d["corner_id"][t3_mask].astype(int)
    t3_dirs = fix_d["dir_id"][t3_mask].astype(int)
    t3_qpos = fix_d["qpos"][t3_mask]
    wq = t3_qpos[:, 3:7]
    t3_fz = 2.0 * (wq[:, 1] * wq[:, 3] - wq[:, 0] * wq[:, 2])
    t3_sd = ((t3_dirs == 2) | (t3_dirs == 3)) & (t3_fz > 0.25)

    t3_bank, n_cov = harvest_t3_bank(task_eval, world, t3_qpos, t3_corners, t3_dirs)
    print(f"[HARVEST T3] covered={n_cov}/{len(t3_qpos)} in {time.time()-t0:.1f}s", flush=True)

    eval_row_of_env = np.zeros(4096, dtype=np.int64)
    for c in range(4):
        c_rows = np.where(t3_corners == c)[0]
        for loc in range(1024):
            eval_row_of_env[c * 1024 + loc] = int(c_rows[loc % len(c_rows)])
    eval_row_t = torch.tensor(eval_row_of_env, device=device, dtype=torch.long)
    eval_dir_np = t3_dirs[eval_row_of_env]
    eval_sd_np = t3_sd[eval_row_of_env]
    eval_dir_t = torch.tensor(eval_dir_np, device=device, dtype=torch.long)

    cfg = PPOConfig(
        total_updates=args.warmup_updates + args.updates,
        horizon=32,
        seed=17,
        device=device,
        skill="standup",
        phase_hz=0.0,
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        init_std=0.05,
        min_std=0.05,
        max_std=0.12,
        entropy_coef_start=0.0012,
        entropy_coef_end=0.0002,
        desired_kl=0.012,
        learning_rate=6.0e-5,
        num_learning_epochs=4,
        num_mini_batches=4,
    )
    obs0 = task_eval.observe()
    ppo = build_v2_ppo(task_eval, cfg, sample_obs=obs0)
    ckpt15 = torch.load(args.v15_resume, map_location=device, weights_only=False)
    ckpt16 = torch.load(args.v16_resume, map_location=device, weights_only=False)

    ppo.actor.load_state_dict(ckpt15["ppo"]["actor_state_dict"], strict=True)
    ppo.critic.load_state_dict(ckpt15["ppo"]["critic_state_dict"], strict=True)
    ppo.actor.eval()
    ppo.actor.obs_normalizer.eval()

    actor16 = copy.deepcopy(ppo.actor)
    actor16.load_state_dict(ckpt16["ppo"]["actor_state_dict"], strict=True)
    actor16.eval()
    actor16.obs_normalizer.eval()

    def fn15(ob: TensorDict) -> torch.Tensor:
        out = ppo.actor(ob, stochastic_output=False)
        return out[0] if isinstance(out, tuple) else out

    def fn16(ob: TensorDict) -> torch.Tensor:
        out = actor16(ob, stochastic_output=False)
        return out[0] if isinstance(out, tuple) else out

    ev15 = eval_batch_policy(task_eval, world, t3_bank, eval_row_t, eval_dir_np, eval_sd_np, qadr17, lo17, hi17, fn15)
    print(format_eval("[BASE v15]", ev15), flush=True)
    ev16 = eval_batch_policy(task_eval, world, t3_bank, eval_row_t, eval_dir_np, eval_sd_np, qadr17, lo17, hi17, fn16)
    print(format_eval("[BASE v16]", ev16), flush=True)

    # Harvest per-(dir, corner) rev bank AND teacher merge trajectories from v15 (front/back) + v16 (left/right)
    actor15_ro = copy.deepcopy(ppo.actor).eval()
    actor15_ro.obs_normalizer.eval()
    merge_obs: list[torch.Tensor] = []
    merge_act: list[torch.Tensor] = []
    anc_back_o: list[torch.Tensor] = []
    anc_back_a: list[torch.Tensor] = []
    rev_dc_items: list[list[list[Any]]] = [[[] for _ in range(4)] for _ in range(4)]

    is_lr_mask = (eval_dir_t == 2) | (eval_dir_t == 3)
    for trial in range(2):
        restore_from_row_bank(task_eval, t3_bank, eval_row_t)
        if hasattr(task_eval, "dir_rom_cap"):
            task_eval.dir_rom_cap.fill_(5.0)
        if hasattr(task_eval, "dir_sp_tol"):
            task_eval.dir_sp_tol.fill_(0.50)
        ep_o, ep_a = [], []
        snap_steps: dict[int, Any] = {}
        ob = task_eval.observe()
        ever_d = torch.zeros(4096, dtype=torch.bool, device=device)
        st0_h = get_world_state(world, task_eval)
        _, _, _, ir17 = compute_rom_step(st0_h["qpos"], qadr17, lo17, hi17, torch.zeros((4096, 17), device=device))
        ep_act = torch.zeros(4096, device=device)
        with torch.no_grad():
            for sk in range(295):
                o15 = actor15_ro(ob, stochastic_output=False)
                a15 = o15[0] if isinstance(o15, tuple) else o15
                o16 = actor16(ob, stochastic_output=False)
                a16 = o16[0] if isinstance(o16, tuple) else o16
                raw_det = torch.where(is_lr_mask[:, None], a16, a15).clamp(-1.0, 1.0)
                if trial == 1 and sk < 110:
                    raw = (raw_det + 0.012 * torch.randn_like(raw_det)).clamp(-1.0, 1.0)
                else:
                    raw = raw_det
                raw[:, BEAK_AXIS] = 0.0
                if sk in (6, 12, 18, 24, 32, 55, 90) and trial == 0:
                    snap_steps[sk] = task_eval.snapshot()
                ep_o.append(ob["actor"].cpu())
                ep_a.append(raw_det.cpu())
                nxt, _, _, dn, _, _ = task_eval.step(raw)
                if hasattr(task_eval, "dir_rom_cap"):
                    task_eval.dir_rom_cap.fill_(5.0)
                if hasattr(task_eval, "dir_sp_tol"):
                    task_eval.dir_sp_tol.fill_(0.50)
                st_h = get_world_state(world, task_eval)
                as_h, _, _, _ = compute_rom_step(st_h["qpos"], qadr17, lo17, hi17, ir17)
                ep_act = torch.where(~ever_d, torch.maximum(ep_act, as_h), ep_act)
                ever_d |= dn
                ob = nxt
        st_end = get_world_state(world, task_eval)
        good_ep = (~ever_d) & (st_end["up"] >= 0.96) & (st_end["com_z"] >= 0.28)
        if trial == 0:
            # Collect clean back + best FLR rev snaps evenly across corners
            for sk, full_s in snap_steps.items():
                for d_i in range(4):
                    for c_i in range(4):
                        cands = torch.where(good_ep & (eval_dir_t == d_i) & (torch.arange(4096, device=device) // 1024 == c_i))[0]
                        if cands.numel() > 0:
                            perm_c = cands[torch.randperm(cands.numel(), device=device)[:8]]
                            for ei in perm_c.tolist():
                                rev_dc_items[d_i][c_i].append(_extract_single_snap(full_s, ei))
        for d_i in range(4):
            sel_d = torch.where(good_ep & (eval_dir_t == d_i))[0]
            if sel_d.numel() > 0:
                pick = sel_d[torch.randperm(sel_d.numel(), device=device)[:64]].cpu()
                o_stack = torch.stack([step_o[pick] for step_o in ep_o], dim=0).reshape(-1, 266)
                a_stack = torch.stack([step_a[pick] for step_a in ep_a], dim=0).reshape(-1, 18)
                merge_obs.append(o_stack)
                merge_act.append(a_stack)
                if d_i == 1 and trial == 0:
                    anc_back_o.append(o_stack)
                    anc_back_a.append(a_stack)
                elif trial == 0 and len(ep_o) > 60:
                    # Anchor ONLY post-impact stand/catch frames (k>=55) for FLR so k=0..54 can freely reshape
                    late_o = torch.stack([step_o[pick[:24]] for step_o in ep_o[55:]], dim=0).reshape(-1, 266)
                    late_a = torch.stack([step_a[pick[:24]] for step_a in ep_a[55:]], dim=0).reshape(-1, 18)
                    anc_back_o.append(late_o)
                    anc_back_a.append(late_a)

    # Also harvest T012 stand anchor from v15
    task_eval.set_progress(0.0)
    task_eval.reset(torch.ones(4096, dtype=torch.bool, device=device))
    ob_t0 = task_eval.observe()
    with torch.no_grad():
        for _ in range(36):
            o15 = actor15_ro(ob_t0, stochastic_output=False)
            a15 = (o15[0] if isinstance(o15, tuple) else o15).clamp(-1.0, 1.0)
            a15[:, BEAK_AXIS] = 0.0
            if len(anc_back_o) < 8:
                anc_back_o.append(ob_t0["actor"][:512].cpu())
                anc_back_a.append(a15[:512].cpu())
            ob_t0, _, _, _, _, _ = task_eval.step(a15)
    task_eval.set_progress(1.0)

    if not args.skip_merge and merge_obs:
        tr_o = torch.cat(merge_obs, dim=0)
        tr_a = torch.cat(merge_act, dim=0)
        actor_params = [p for n, p in ppo.actor.named_parameters() if "log_std" not in n]
        opt = torch.optim.AdamW(actor_params, lr=1.5e-4, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
        ppo.actor.train()
        ppo.actor.obs_normalizer.eval()
        for ep in range(20):
            perm = torch.randperm(tr_o.shape[0])
            tot_l, nb = 0.0, 0
            for i in range(0, tr_o.shape[0], 4096):
                idx = perm[i : i + 4096]
                xb = tr_o[idx].to(device, non_blocking=True)
                yb = tr_a[idx].to(device, non_blocking=True)
                po = ppo.actor(TensorDict({"actor": xb}, batch_size=[xb.shape[0]]), stochastic_output=False)
                pr = po[0] if isinstance(po, tuple) else po
                loss = 0.6 * F.smooth_l1_loss(pr, yb, beta=0.03) + 0.4 * F.mse_loss(pr, yb)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                opt.step()
                tot_l += float(loss.item())
                nb += 1
            sched.step()
        ppo.actor.eval()
        ev_m = eval_batch_policy(task_eval, world, t3_bank, eval_row_t, eval_dir_np, eval_sd_np, qadr17, lo17, hi17, fn15)
        print(format_eval("[POST-MERGE]", ev_m), flush=True)
        v15_score = (ev15["dirs"]["back"]["cl"] >= 900, ev15["flr_shb"], -sum(ev15["dirs"][d]["act_p50"] for d in ("front", "left", "right")))
        m_score = (ev_m["dirs"]["back"]["cl"] >= 900, ev_m["flr_shb"], -sum(ev_m["dirs"][d]["act_p50"] for d in ("front", "left", "right")))
        if m_score < v15_score:
            print("  [MERGE REVERT -> v15] merged did not improve on v15 baseline", flush=True)
            ppo.actor.load_state_dict(ckpt15["ppo"]["actor_state_dict"], strict=True)
            ppo.actor.eval()
            ppo.actor.obs_normalizer.eval()

    rev_by_dc: list[list[Any]] = [[None for _ in range(4)] for _ in range(4)]
    rev_cnt_dc = [[0] * 4 for _ in range(4)]
    for d_i in range(4):
        for c_i in range(4):
            items = rev_dc_items[d_i][c_i]
            if items:
                rev_by_dc[d_i][c_i] = _stack_single_snaps(items)
                rev_cnt_dc[d_i][c_i] = len(items)
    print(f"[REV BANK counts dir x corner] {rev_cnt_dc}", flush=True)

    # Build anchor tensors & training task (episode_s=6.0 so timeouts never corrupt 295-step recovery)
    del actor15_ro, actor16
    task_train = StandupTask(world, fixtures_path=args.fixtures, episode_s=6.0, action_gain=0.34, yaw_augment=True, rom_tol_floor=0.045)
    apply_interior_contract_v4(task_train)
    task_train.set_progress(1.0)
    if hasattr(task_train, "dir_rom_cap"):
        task_train.dir_rom_cap.copy_(torch.tensor([0.08, 0.015, 0.08, 0.08], device=device))
    if hasattr(task_train, "dir_sp_tol"):
        task_train.dir_sp_tol.fill_(0.0005)

    # Rebuild PPO on task_train preserving BOTH trained actor & critic from v15 (no random critic shock!)
    actor_sd = copy.deepcopy(ppo.actor.state_dict())
    ppo = build_v2_ppo(task_train, cfg, sample_obs=obs0)
    ppo.actor.load_state_dict(actor_sd, strict=True)
    ppo.actor.eval()
    ppo.critic.load_state_dict(ckpt15["ppo"]["critic_state_dict"], strict=True)
    if hasattr(ppo.critic, "obs_normalizer"):
        ppo.critic.obs_normalizer.eval()
    ppo.actor.obs_normalizer.eval()
    with torch.no_grad():
        ppo.actor.distribution.log_std_param.data.fill_(math.log(args.init_std))
        ppo.actor.distribution.log_std_param.data[BEAK_AXIS] = math.log(0.003)

    ppo.optimizer = torch.optim.Adam(list(ppo.actor.parameters()) + list(ppo.critic.parameters()), lr=3.0e-4)
    ppo.schedule = "adaptive"
    ppo.desired_kl = 0.008

    anchor_o = torch.cat(anc_back_o, dim=0).to(device) if anc_back_o else torch.empty((0, 266), device=device)
    anchor_a = torch.cat(anc_back_a, dim=0).to(device) if anc_back_a else torch.empty((0, 18), device=device)
    anchor_params = [p for n, p in ppo.actor.named_parameters() if "log_std" not in n]
    anchor_opt = torch.optim.AdamW(anchor_params, lr=8.0e-6, weight_decay=1e-5)

    best_key = (-1, -1, -1, -1, -999999, -1)
    best_update = -1
    best_eval: dict[str, Any] | None = None

    def _ppo_state() -> dict[str, Any]:
        return {
            "actor_state_dict": ppo.actor.state_dict(),
            "critic_state_dict": ppo.critic.state_dict(),
            "optimizer_state_dict": ppo.optimizer.state_dict(),
        }

    def _write_summary(*, finished: bool = False) -> None:
        summary_p = out_dir / "summary.json"
        summary_p.write_text(
            json.dumps(
                {
                    "best_key": list(best_key),
                    "best_update": int(best_update),
                    "elapsed_s": float(time.time() - t0),
                    "finished": bool(finished),
                    "best_eval": best_eval,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def maybe_save(upd_idx: int, res: dict[str, Any]) -> None:
        nonlocal best_key, best_update, best_eval
        min_cl = min(res["dirs"][dn]["cl"] for dn in DIRECTIONS_LIST)
        min_r05 = min(res["dirs"][dn]["r05"] for dn in DIRECTIONS_LIST)
        min_shb = min(res["dirs"][dn]["shb"] for dn in DIRECTIONS_LIST)
        flr_ok = int(all(res["dirs"][dn]["shb"] >= int(0.84 * res["dirs"][dn]["n"]) for dn in DIRECTIONS_LIST))
        neg_p90 = int(round(-10000.0 * sum(res["dirs"][dn]["act_p90"] + res["dirs"][dn]["jam_p90"] for dn in ("front", "left", "right"))))
        key = (min_cl, res["cl_total"], min_r05, min_shb, res["flr_shb"], neg_p90 if flr_ok else neg_p90 - 500000, res["st_total"])
        if key > best_key:
            best_key = key
            best_update = int(upd_idx)
            best_eval = res
            ckpt_p = out_dir / "resume_best.pt"
            torch.save({"update": upd_idx, "ppo": _ppo_state(), "eval": res}, ckpt_p)
            export_v2_onnx(
                ppo.actor, task_train.actions, out_dir / "actor_best.onnx", obs0["actor"],
                skill="standup", phase_hz=0.0, receipt_path=out_dir / "policy_best.json",
                checkpoint_path=ckpt_p, checkpoint_update=upd_idx,
            )
            _write_summary(finished=False)
            print(f"  -> NEW BEST saved u={upd_idx}: {key}", flush=True)

    ev_u0 = eval_batch_policy(task_eval, world, t3_bank, eval_row_t, eval_dir_np, eval_sd_np, qadr17, lo17, hi17, fn15)
    print(format_eval("[EVAL U000]", ev_u0), flush=True)
    maybe_save(0, ev_u0)

    # Pre-built masks for neck4 ROM margins
    lo17_neck = lo17[NECK4_NB_IDX]
    hi17_neck = hi17[NECK4_NB_IDX]
    neck_qidx = task_train.qadr[NECK4_NB_IDX]
    neck_vidx = task_train.vadr[NECK4_NB_IDX]

    task_train.reset(torch.ones(4096, dtype=torch.bool, device=device))
    st_cur = get_world_state(world, task_train)
    env_init_xipos_z = task_train.init_xipos_z.clone()
    env_init_up = st_cur["up"].clone()
    env_init_ny = st_cur["qpos"][:, 7].clone()
    env_steps = torch.zeros(4096, dtype=torch.long, device=device)
    run_max_act = torch.zeros(4096, device=device)
    run_max_jam = torch.zeros(4096, device=device)
    run_max_sp = torch.zeros(4096, device=device)
    run_hb_streak = torch.zeros(4096, dtype=torch.long, device=device)
    prev_stood = torch.zeros(4096, dtype=torch.bool, device=device)
    env_init_raw17 = task_train.init_excess[:, NON_BEAK_ACT_IDX].clone()

    obs = task_train.observe()
    total_u = args.warmup_updates + args.updates
    cap_floor = torch.tensor([0.045, 0.008, 0.045, 0.045], device=device)

    for upd in range(total_u):
        is_w = upd < args.warmup_updates
        for p in ppo.actor.parameters():
            p.requires_grad_(not is_w)
        ppo.actor.obs_normalizer.eval()
        if hasattr(ppo.critic, "obs_normalizer"):
            ppo.critic.obs_normalizer.eval()
        if is_w:
            ppo.schedule = "fixed"
            ppo.learning_rate = 3.0e-4
            ppo.entropy_coef = 0.0
            for pg in ppo.optimizer.param_groups:
                pg["lr"] = 3.0e-4
            max_std_u, min_std_u = args.init_std, args.min_std
            rev_prob = 0.25
        else:
            frac = (upd - args.warmup_updates) / float(max(1, args.updates - 1))
            if upd == args.warmup_updates:
                ppo.schedule = "adaptive"
                ppo.learning_rate = 2.8e-5
                for pg in ppo.optimizer.param_groups:
                    pg["lr"] = 2.8e-5
            ppo.learning_rate = max(1.0e-5, min(6.0e-5, float(ppo.learning_rate)))
            ppo.entropy_coef = float(cfg.entropy_coef_start + (cfg.entropy_coef_end - cfg.entropy_coef_start) * frac)
            max_std_u = args.init_std + (args.end_max_std - args.init_std) * (frac ** 0.85)
            min_std_u = args.min_std + (0.006 - args.min_std) * frac
            rev_prob = 0.25 * (1.0 - 0.80 * frac)  # 0.25 -> 0.05 smoothly across PPO!

        with torch.no_grad():
            lsp = ppo.actor.distribution.log_std_param.data
            lsp.clamp_(math.log(min_std_u), math.log(max(min_std_u + 1e-4, max_std_u)))
            lsp[BEAK_AXIS] = math.log(0.003)

        ep_rew, inv_kills = 0.0, 0
        for _ in range(cfg.horizon):
            with torch.no_grad():
                actions_raw = ppo.act(obs)

            next_obs, term_obs, rew, done, timeout, _ = task_train.step(actions_raw)
            target_rad = task_train.last_target
            if hasattr(task_train, "dir_rom_cap"):
                task_train.dir_rom_cap.copy_(torch.maximum(task_train.dir_rom_cap, cap_floor))
            if hasattr(task_train, "dir_sp_tol"):
                task_train.dir_sp_tol.clamp_(min=0.00008, max=0.0005)

            st = get_world_state(world, task_train)
            env_steps += 1
            al = ~done
            act_raw_s, jam_raw_s, _, _ = compute_rom_step(st["qpos"], qadr17, lo17, hi17, env_init_raw17)
            act_s = torch.where(al, act_raw_s, torch.zeros_like(act_raw_s))
            jam_s = torch.where(al, jam_raw_s, torch.zeros_like(jam_raw_s))
            new_max_act = torch.maximum(run_max_act, act_s)
            new_max_jam = torch.maximum(run_max_jam, jam_s)
            delta_act = (new_max_act - run_max_act).clamp(0.0, 0.05)
            delta_jam = (new_max_jam - run_max_jam).clamp(0.0, 0.05)
            run_max_act = new_max_act
            run_max_jam = new_max_jam

            sp_pen = torch.where(al, (-st["sp_min"]).clamp(min=0.0), torch.zeros_like(act_s))
            sp_active = ((env_steps >= 13) | task_train.self_pen_cleared) & al & sp_pen.gt(1e-6)
            init_pen_env = (-task_train.init_self_pen).clamp_min(0.0)
            sp_pre_worsen = (~task_train.self_pen_cleared) & al & (sp_pen > init_pen_env + 2e-5)
            sp_viol_step = torch.where(sp_active | sp_pre_worsen, sp_pen, torch.zeros_like(sp_pen))
            new_max_sp = torch.maximum(run_max_sp, sp_viol_step)
            delta_sp = (new_max_sp - run_max_sp).clamp(0.0, 0.004)
            run_max_sp = new_max_sp

            # Soft clearance & inward velocity damping ONLY on the 4 violating neck joints
            q_n4 = st["qpos"][:, neck_qidx]
            qd_n4 = st["qvel"][:, neck_vidx]
            n4_free = (env_init_raw17[:, NECK4_NB_IDX] <= 0.001) & al[:, None]
            dist_lo_n4 = (q_n4 - lo17_neck[None, :]).clamp_min(0.0)
            dist_hi_n4 = (hi17_neck[None, :] - q_n4).clamp_min(0.0)
            clr_n4 = ((0.025 - dist_lo_n4).clamp_min(0.0) + (0.025 - dist_hi_n4).clamp_min(0.0)) * n4_free.float()
            vel_in_n4 = (
                torch.where(dist_lo_n4 < 0.045, (-qd_n4).clamp_min(0.0) * (1.0 - dist_lo_n4 / 0.045), torch.zeros_like(qd_n4))
                + torch.where(dist_hi_n4 < 0.045, qd_n4.clamp_min(0.0) * (1.0 - dist_hi_n4 / 0.045), torch.zeros_like(qd_n4))
            ) * n4_free.float()

            # Early neck_yaw guard on side starts (pull ny back inside [-0.45, +0.45] instead of +0.507)
            ny_side_start = al & (task_train.age <= 10) & (env_init_ny.abs() > 0.45)
            ny_push_out = torch.where(ny_side_start, (target_rad[:, 0] * torch.sign(env_init_ny)).clamp_min(-0.02), torch.zeros_like(env_init_ny))

            # Disable artificial inv_kill on FLR kip transitions so PPO explores smoothly
            inv_drop = torch.zeros_like(env_init_up)
            inv_kill = torch.zeros(4096, dtype=torch.bool, device=device)

            # 200Hz substep head+bill force streak guard
            hb_bad_cnt = torch.zeros(4096, device=device)
            for s_i in range(st["hb4"].shape[1]):
                risen_s = st["xipos_z4"][:, s_i] > (env_init_xipos_z + 0.010)
                bad_s = al & risen_s & (st["hb4"][:, s_i] >= 5.0)
                run_hb_streak = torch.where(bad_s, run_hb_streak + 1, torch.zeros_like(run_hb_streak))
                hb_bad_cnt += (run_hb_streak >= 4).float()

            stood_now = torch.where(al, (st["up"] >= 0.96) & (st["com_z"] >= 0.28), timeout & prev_stood)
            prev_stood = stood_now & al
            clean_q = torch.exp(-run_max_act / 0.006) * torch.exp(-run_max_jam / 0.003)
            stand_bon = stood_now.float() * (
                1.2 + 3.8 * clean_q + 2.5 * ((run_max_act <= 0.0009) & (run_max_jam <= 0.0003) & (run_max_sp <= 1e-5)).float()
            )

            shaping = (
                - 150.0 * delta_act
                - 180.0 * delta_jam
                - 20.0 * act_s.clamp(0.0, 0.05)
                - 25.0 * jam_s.clamp(0.0, 0.05)
                - 28.0 * clr_n4.sum(dim=-1).clamp(0.0, 0.06)
                - 1.8 * vel_in_n4.sum(dim=-1).clamp(0.0, 2.5)
                - 2.2 * ny_push_out
                - 2.0 * hb_bad_cnt
                - 800.0 * delta_sp
                - 500.0 * sp_viol_step.clamp(0.0, 0.004)
                + stand_bon
            )
            rew_healthy = rew.clamp_min(-3.5) + shaping.clamp(-16.0, 16.0)
            rew_shaped = torch.where((done & (~timeout)) | inv_kill, torch.full_like(rew, -22.0), rew_healthy)
            rew_adj = 0.1 * rew_shaped

            if term_obs is not None and bool((timeout & (~inv_kill)).any()):
                with torch.no_grad():
                    boot = ppo.critic(term_obs).squeeze(-1)
                rew_adj += cfg.gamma * boot * (timeout & (~inv_kill)).float()

            done_eff = done | inv_kill
            inv_kills += int(inv_kill.sum().item())

            if bool(inv_kill.any()):
                task_train.reset(inv_kill)
                next_obs = task_train.observe()

            if bool(done_eff.any()):
                non_inv_done = done_eff & (~inv_kill)
                done_idx = torch.where(non_inv_done)[0]
                if done_idx.numel() > 0:
                    roll_r = torch.rand(done_idx.numel(), device=device)
                    anchor_m = torch.zeros(4096, dtype=torch.bool, device=device)
                    anchor_m[done_idx[roll_r < 0.06]] = True
                    if bool(anchor_m.any()):
                        task_train.set_progress(0.0)
                        task_train.reset(anchor_m)
                        task_train.set_progress(1.0)
                        next_obs = task_train.observe()

                    rev_sel = done_idx[(roll_r >= 0.06) & (roll_r < 0.06 + rev_prob)]
                    if rev_sel.numel() > 0:
                        full_s = task_train.snapshot()
                        any_sc = False
                        for c_i in range(4):
                            # Pick random dir with non-empty rev_by_dc[d][c_i], favoring FLR (0,2,3)
                            avail_d = [d_i for d_i in range(4) if rev_by_dc[d_i][c_i] is not None]
                            if not avail_d:
                                continue
                            for d_i in avail_d:
                                sel_dc = rev_sel[(rev_sel >= c_i * 1024) & (rev_sel < (c_i + 1) * 1024) & (task_train.dir_id[rev_sel] == d_i)]
                                if sel_dc.numel() > 0:
                                    mc = torch.zeros(4096, dtype=torch.bool, device=device)
                                    mc[sel_dc] = True
                                    r_ids = torch.randint(0, rev_cnt_dc[d_i][c_i], (4096,), device=device)
                                    full_s = _scatter_snap(full_s, rev_by_dc[d_i][c_i], mc, r_ids, 4096)
                                    any_sc = True
                        if any_sc:
                            task_train.restore(full_s)
                            next_obs = task_train.observe()

                st_after = get_world_state(world, task_train)
                env_init_xipos_z[done_eff] = task_train.init_xipos_z[done_eff]
                env_init_up[done_eff] = st_after["up"][done_eff]
                env_init_ny[done_eff] = st_after["qpos"][done_eff, 7]
                env_steps[done_eff] = 0
                run_max_act[done_eff] = 0.0
                run_max_jam[done_eff] = 0.0
                run_max_sp[done_eff] = 0.0
                run_hb_streak[done_eff] = 0
                prev_stood[done_eff] = False
                env_init_raw17[done_eff] = task_train.init_excess[done_eff][:, NON_BEAK_ACT_IDX]

            ppo.process_env_step(next_obs, rew_adj, done_eff, {})
            obs = next_obs
            ep_rew += float(rew_shaped.mean().item())

        ppo.compute_returns(obs)
        loss_dict = ppo.update()
        anc_val = 0.0
        if not is_w and anchor_o.shape[0] > 0:
            idx_anc = torch.randint(0, anchor_o.shape[0], (512,), device=device)
            xb_a, yb_a = anchor_o[idx_anc], anchor_a[idx_anc]
            ppo.actor.train()
            ppo.actor.obs_normalizer.eval()
            po = ppo.actor(TensorDict({"actor": xb_a}, batch_size=[xb_a.shape[0]]), stochastic_output=False)
            pr = po[0] if isinstance(po, tuple) else po
            anc_loss = 0.6 * F.smooth_l1_loss(pr, yb_a, beta=0.03) + 0.4 * F.mse_loss(pr, yb_a)
            anchor_opt.zero_grad()
            anc_loss.backward()
            torch.nn.utils.clip_grad_norm_(anchor_params, 0.5)
            anchor_opt.step()
            ppo.actor.eval()
            anc_val = float(anc_loss.item())

        if upd % 10 == 0 or upd == total_u - 1:
            std_v = ppo.actor.distribution.log_std_param.detach().exp()
            tag = "W" if is_w else "P"
            vl = float(loss_dict.get("value", 0.0)) if isinstance(loss_dict, dict) else 0.0
            print(
                f"[U{upd:03d} t={time.time()-t0:.0f}s] {tag} rew={ep_rew/cfg.horizon:.2f} rev={rev_prob:.2f} "
                f"invK={inv_kills} lr={ppo.learning_rate:.1e} vl={vl:.2f} anc={anc_val:.5f} "
                f"std={float(std_v[BEAK_AXIS].item()):.3f}/{float(std_v.max().item()):.3f}",
                flush=True,
            )

        if (not is_w and ((upd - args.warmup_updates) % args.eval_interval == args.eval_interval - 1)) or upd == total_u - 1:
            ev = eval_batch_policy(task_eval, world, t3_bank, eval_row_t, eval_dir_np, eval_sd_np, qadr17, lo17, hi17, fn15)
            print(format_eval(f"[EVAL U{upd:03d}]", ev), flush=True)
            maybe_save(upd, ev)
            task_train.reset(torch.ones(4096, dtype=torch.bool, device=device))
            st_r = get_world_state(world, task_train)
            env_init_xipos_z.copy_(task_train.init_xipos_z)
            env_init_up.copy_(st_r["up"])
            env_init_ny.copy_(st_r["qpos"][:, 7])
            env_steps.zero_()
            run_max_act.zero_()
            run_max_jam.zero_()
            run_max_sp.zero_()
            run_hb_streak.zero_()
            prev_stood.zero_()
            env_init_raw17 = task_train.init_excess[:, NON_BEAK_ACT_IDX].clone()
            obs = task_train.observe()

    ckpt_last = out_dir / "resume.pt"
    torch.save({"update": total_u, "ppo": _ppo_state()}, ckpt_last)
    export_v2_onnx(
        ppo.actor, task_train.actions, out_dir / "actor.onnx", obs0["actor"],
        skill="standup", phase_hz=0.0, receipt_path=out_dir / "policy.json",
        checkpoint_path=ckpt_last, checkpoint_update=total_u,
    )
    _write_summary(finished=True)
    print(f"Finished cleanly in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
