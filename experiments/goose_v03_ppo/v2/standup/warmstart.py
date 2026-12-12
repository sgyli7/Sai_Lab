"""Behavioral-cloning warmstart from multi-phase 4-direction recovery demos + Stage-A stander."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import dataclasses
import math
import multiprocessing as mp
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from ...plant import NativeWorld
from ...policy import BEAK_AXIS, MODES
from ...standup import ContactTrace
from ..common.abi import (
    COMMAND_DIM,
    NON_CYCLIC_CLOCK,
    N_JOINTS,
    PREVIOUS_TARGET_SLICE,
    UnifiedTargets,
    export_v2_onnx,
)
from ..common.ppo_loop import PPOConfig, build_v2_ppo
from .fixtures import CORNERS, DEFAULT_FIXTURES_PATH, load_standup_fixtures
from .task import STANDUP_FULL_SCALE, StandupTask
from .world import StandupFastWorld

if TYPE_CHECKING:
    from ..eval.suite import V2Actor


def _sym18(v: tuple[float, ...]) -> np.ndarray:
    """Expand symmetric 7-param pose [np, nmp, hp, hpitch, knee, ankle, hip_roll] to 18 joints."""
    np_, nmp, hp, hpitch, knee, ankle, hroll = v
    return np.array(
        [
            0.0, np_, nmp, hp, 0.0, 0.0,
            0.0, hroll, hpitch, knee, ankle, 0.0,
            0.0, -hroll, -hpitch, -knee, -ankle, 0.0,
        ],
        dtype=np.float64,
    )


def _p18(v17: tuple[float, ...]) -> np.ndarray:
    """Expand 17 non-beak joint targets to 18 joints with beak_input_rotor fixed at 0.0."""
    return np.array([*v17[:5], 0.0, *v17[5:]], dtype=np.float64)


# Unimodal state-triggered recovery primitives from CEM polish (200 Hz, 0.02s/tick).
_BACK_P1 = _sym18((0.740670, 0.189773, 0.217867, -3.179903, 2.158477, -0.776891, 0.285138))
_BACK_P2 = _sym18((0.065935, -0.215776, 0.061943, -0.901924, 1.446674, -0.069465, 0.268641))
_BACK_P3 = _sym18((-0.230367, 0.197855, -0.263262, -0.610674, 0.784806, -0.535595, 0.011657))
_BACK_D1, _BACK_D2 = 24, 43
_BACK_ALS = (0.173154, 0.183713, 0.158765)

_LEFT_C1 = _p18((
    0.163520, 0.019591, 0.240609, -0.716562, -0.185791,
    0.012565, 0.021650, -2.464918, 0.669806, -0.550976, 0.146934,
    -0.243918, -0.362157, 2.335528, -0.232981, 0.341874, 0.293179,
))
_LV_P1 = _sym18((1.015243, -0.126545, -0.236586, -3.136250, 1.417191, -0.683102, 0.724757))
_LV_P2 = _sym18((0.204313, -0.500980, -0.652709, -0.100329, 2.234345, -0.175353, -0.070358))
_LV_P3 = _sym18((0.747171, 0.305293, 0.033580, -0.634413, 0.963764, -0.441986, 0.173133))
_LV_D1, _LV_D2 = 23, 46
_LEFT_AL_C1, _LV_AL1, _LV_AL2, _LEFT_TH_R2X = 0.153742, 0.169228, 0.148423, -0.086065

_FRONT_P0 = _p18((
    0.215692, 0.262843, 0.126240, -0.498314, 0.116984,
    0.010802, 0.254260, -2.435159, 0.374837, -0.671820, 0.051031,
    0.374026, -0.261990, 1.937795, -0.624201, -0.692881, 0.199983,
))
_FRONT_C1 = _p18((
    0.202840, -0.442841, -0.127549, -0.747284, -0.442412,
    0.067353, 0.335185, -2.400910, 0.664741, -0.423609, -0.006527,
    -0.414860, -0.510632, 2.256860, -0.423293, 0.345339, 0.054016,
))
_FRONT_AL_F, _FRONT_AL_C1 = 0.131923, 0.090833
_FRONT_DF0_MAX, _FRONT_TH_UP, _FRONT_TH_R2X_C1F = 26, 0.948927, -0.053618

_WORKER_CACHE: dict[str, Any] = {}


def _mirror_18(tgt: np.ndarray) -> np.ndarray:
    """Mirror 18-D target vector across torso sagittal plane."""
    out = tgt.copy()
    out[0] = -tgt[0]
    out[4] = -tgt[4]
    left = tgt[12:18].copy()
    right = tgt[6:12].copy()
    out[6:12] = -left
    out[12:18] = -right
    return out


class _ObsTracker:
    """Exact replica of V2Actor's 266-D observation builder & normalized prev tracker."""

    def __init__(self, world: NativeWorld) -> None:
        self.world = world
        self.prev = np.zeros(N_JOINTS, dtype=np.float32)
        self.history: np.ndarray | None = None

    def reset(self) -> None:
        self.prev.fill(0.0)
        self.history = None

    def build_obs(self, cmd: np.ndarray) -> np.ndarray:
        """Build 266-D observation matching V2Actor.__call__ bit-for-bit."""
        d, s = self.world.data, self.world.spec
        w, x, y, z = d.qpos[3:7].astype(np.float32)
        gravity = np.array(
            [2.0 * (w * y - x * z), -2.0 * (w * x + y * z), 2.0 * (x * x + y * y) - 1.0],
            dtype=np.float32,
        )
        angvel = d.qvel[3:6].astype(np.float32)
        frame = np.concatenate(
            (gravity, angvel, d.qpos[s.qpos_adr] - s.neutral, d.qvel[s.qvel_adr], self.prev)
        ).astype(np.float32)
        if self.history is None:
            self.history = np.tile(frame, (4, 1))
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        clock = np.asarray(NON_CYCLIC_CLOCK, dtype=np.float32)
        return np.concatenate((self.history.ravel(), cmd, clock)).astype(np.float32)

    def advance_prev(self, targets: np.ndarray) -> None:
        """Update normalized prev from emitted absolute radian targets."""
        s = self.world.spec
        lo, hi = s.command_ranges.astype(np.float32).T
        neutral = s.neutral.astype(np.float32)
        offset = np.asarray(targets, dtype=np.float32) - neutral
        span = np.maximum(np.where(offset < 0.0, neutral - lo, hi - neutral), 1e-8)
        self.prev = np.clip(offset / span, -1.0, 1.0)

    def sync_to_actor(self, actor: V2Actor) -> None:
        """Copy running history & prev into V2Actor for seamless mid-episode handoff."""
        actor.prev = self.prev.copy()
        actor.history = self.history.copy() if self.history is not None else None


def _cmd_vec(mode_name: str) -> np.ndarray:
    cmd = np.zeros(COMMAND_DIM, dtype=np.float32)
    cmd[MODES.index(mode_name)] = 1.0
    return cmd


def _init_collect_worker(actor_path: str, policy_json: str, fixtures_path: str) -> None:
    from ..eval.suite import V2Actor

    bank = load_standup_fixtures(fixtures_path)
    worlds: dict[int, NativeWorld] = {}
    actors: dict[int, V2Actor] = {}
    for cid, (mass, hot) in enumerate(CORNERS):
        w = NativeWorld(mass, hot)
        worlds[cid] = w
        actors[cid] = V2Actor(w, actor_path, policy_json=policy_json, expected_skill="standup")
    _WORKER_CACHE["bank"] = bank
    _WORKER_CACHE["worlds"] = worlds
    _WORKER_CACHE["actors"] = actors


def _unimodal_teacher_mode(dir_id: int, r2_up_body: np.ndarray) -> tuple[str, dict[str, Any]]:
    """Build single deterministic state-triggered teacher config per direction (zero multi-modality)."""
    lv_tail = [(_LV_D1, _LV_P1, _LV_AL1), (_LV_D2, _LV_P2, _LV_AL2), (65, _LV_P3, 0.14)]
    if dir_id == 1:
        seq = [
            (_BACK_D1, _BACK_P1, _BACK_ALS[0]),
            (_BACK_D2, _BACK_P2, _BACK_ALS[1]),
            (65, _BACK_P3, _BACK_ALS[2]),
        ]
        return "back", {"seq": seq, "min_hand_k": max(26, _BACK_D1 + 6), "margin": 0.050}
    if dir_id in (2, 3):
        c1 = _mirror_18(_LEFT_C1) if dir_id == 3 else _LEFT_C1
        return "side", {"c1": c1, "tail": lv_tail, "margin": 0.025}
    flip = float(r2_up_body[1]) > 0.0
    f0 = _mirror_18(_FRONT_P0) if flip else _FRONT_P0
    c1_f = _mirror_18(_FRONT_C1) if flip else _FRONT_C1
    return "front", {"f0": f0, "c1": c1_f, "tail": lv_tail, "margin": 0.025}


def _rollout_with_sequence(
    idx: int,
    mode: str,
    cfg_dict: dict[str, Any],
    *,
    actor_from_start: bool,
) -> dict[str, Any] | None:
    bank = _WORKER_CACHE["bank"]
    cid = int(bank["corner_id"][idx])
    tier = int(bank["tier"][idx])
    dir_id = int(bank["dir_id"][idx])
    hot = bool(CORNERS[cid][1])
    w: NativeWorld = _WORKER_CACHE["worlds"][cid]
    actor: V2Actor = _WORKER_CACHE["actors"][cid]
    q_adr = np.asarray(w.spec.qpos_adr, dtype=int)
    clo, chi = w.spec.command_ranges[:, 0], w.spec.command_ranges[:, 1]
    margin = float(cfg_dict.get("margin", 0.025))
    slo, shi = clo + margin, chi - margin
    slo[BEAK_AXIS] = 0.0
    shi[BEAK_AXIS] = 0.0
    j_lo = w.spec.hard_ranges[:, 0]
    j_hi = w.spec.hard_ranges[:, 1]

    w.reset(qpos=bank["qpos"][idx], qvel=bank["qvel"][idx], hot=hot)
    mujoco.mj_forward(w.model, w.data)
    actor.reset()
    tracker = _ObsTracker(w)
    ct = ContactTrace(w)

    init_q = w.data.qpos[q_adr].copy()
    init_ex = np.maximum(0.0, np.maximum(j_lo - init_q, init_q - j_hi))
    nonbeak_mask = (init_ex <= 0.001) & (np.arange(N_JOINTS) != BEAK_AXIS)
    max_ex_nb = init_ex.copy()
    end_ex_nb = 0.0

    cmd_recover = _cmd_vec("recover")
    cmd_stand = _cmd_vec("stand")
    in_stand = False
    stand_streak = 0
    actor_active = bool(actor_from_start)
    hand_k = 0 if actor_from_start else -1
    ready_streak = 0

    tc = np.clip(init_q.copy(), clo, chi)
    tc[BEAK_AXIS] = 0.0
    ph, pt = 0, 0
    sw_side = -1
    sw_f0 = -1
    sw_f1 = -1
    tz0 = float(w.data.xipos[1, 2])
    rising, unloaded, reloaded, u_st, r_st = False, False, False, 0, 0

    obs_list: list[np.ndarray] = []
    tgt_list: list[np.ndarray] = []
    total_mass = float(np.sum(w.model.body_mass[1:]))
    max_ticks = 220 if tier < 3 else 255
    clock_vec = np.asarray(NON_CYCLIC_CLOCK, dtype=np.float32)

    hb_ever_hit = False
    for k in range(max_ticks):
        r2 = w.data.xmat[1].reshape(3, 3)[2, :]
        up = float(r2[2])
        cz = float(np.sum(w.model.body_mass[1:] * w.data.xipos[1:, 2]) / total_mass)
        if not actor_active:
            if len(ct.rows) > 0:
                last_r = ct.rows[-1]
                oth_now, fl_now, fr_now = float(last_r[3]), float(last_r[4]), float(last_r[5])
            else:
                fl_now = fr_now = oth_now = 0.0
            if mode == "side":
                if sw_side < 0 and (k >= 56 or (k >= 22 and float(r2[0]) >= _LEFT_TH_R2X)):
                    sw_side = k
                min_hand_k = (sw_side + _LV_D1 + 6) if sw_side >= 0 else 9999
                allow_after_phase = sw_side >= 0
            elif mode == "front":
                if sw_f0 < 0 and (k >= _FRONT_DF0_MAX or (k >= 18 and up >= _FRONT_TH_UP)):
                    sw_f0 = k
                if sw_f0 >= 0 and sw_f1 < 0 and (
                    (k - sw_f0 >= 48) or (k - sw_f0 >= 30 and up >= 0.94 and float(r2[0]) <= _FRONT_TH_R2X_C1F)
                ):
                    sw_f1 = k
                min_hand_k = (sw_f1 + _LV_D1 + 6) if sw_f1 >= 0 else 9999
                allow_after_phase = sw_f1 >= 0
            else:
                min_hand_k = int(cfg_dict.get("min_hand_k", 26))
                allow_after_phase = True

            if allow_after_phase and cz >= 0.22 and up >= 0.89 and oth_now <= 1.5 and min(fl_now, fr_now) >= 28.0:
                ready_streak += 1
            else:
                ready_streak = 0
            if k >= min_hand_k and (
                ready_streak >= 2 or (cz >= 0.23 and up >= 0.90 and oth_now <= 2.0 and min(fl_now, fr_now) >= 15.0)
            ):
                tracker.sync_to_actor(actor)
                actor_active = True
                hand_k = k

        cmd = cmd_stand if in_stand else cmd_recover
        if actor_active:
            tgt = actor(cmd).astype(np.float64)
            assert actor.history is not None
            obs_k = np.concatenate((actor.history.ravel(), cmd, clock_vec)).astype(np.float32)
        else:
            obs_k = tracker.build_obs(cmd)
            if mode == "side":
                if sw_side < 0:
                    des, al = cfg_dict["c1"], _LEFT_AL_C1
                else:
                    pt_s = k - sw_side
                    tail = cfg_dict["tail"]
                    if pt_s < tail[0][0]:
                        _, des, al = tail[0]
                    elif pt_s < tail[0][0] + tail[1][0]:
                        _, des, al = tail[1]
                    else:
                        _, des, al = tail[2]
            elif mode == "front":
                if sw_f0 < 0:
                    des, al = cfg_dict["f0"], _FRONT_AL_F
                elif sw_f1 < 0:
                    des, al = cfg_dict["c1"], _FRONT_AL_C1
                else:
                    pt_s = k - sw_f1
                    tail = cfg_dict["tail"]
                    if pt_s < tail[0][0]:
                        _, des, al = tail[0]
                    elif pt_s < tail[0][0] + tail[1][0]:
                        _, des, al = tail[1]
                    else:
                        _, des, al = tail[2]
            else:
                seq = cfg_dict["seq"]
                dur, des, al = seq[min(ph, len(seq) - 1)]
                pt += 1
                if pt >= dur and ph + 1 < len(seq):
                    ph += 1
                    pt = 0
            tc = np.clip(tc + al * (np.clip(des, slo, shi) - tc), slo, shi)
            tc[BEAK_AXIS] = 0.0
            tgt = tc.copy()
            tracker.advance_prev(tgt)

        obs_list.append(obs_k)
        tgt_list.append(tgt.astype(np.float32))
        prev_rows = len(ct.rows)
        try:
            w.step(tgt, observer=ct)
        except Exception:
            w.reset(qpos=bank["qpos"][idx], qvel=bank["qvel"][idx], hot=hot)
            return None

        cur_q = w.data.qpos[q_adr]
        cur_ex = np.maximum(0.0, np.maximum(j_lo - cur_q, cur_q - j_hi))
        max_ex_nb = np.maximum(max_ex_nb, cur_ex)
        if k >= max_ticks - 20 and nonbeak_mask.any():
            end_ex_nb = max(end_ex_nb, float(cur_ex[nonbeak_mask].max()))
        for row in ct.rows[prev_rows:]:
            hb_s = float(row[1] + row[2])
            if hb_s >= 5.0:
                hb_ever_hit = True
            if not rising and float(row[6]) > tz0 + 0.010:
                rising = True
            if rising:
                if hb_s < 5.0:
                    u_st += 1
                    r_st = 0
                    if u_st >= 10:
                        unloaded = True
                else:
                    r_st += 1
                    u_st = 0
                    if r_st >= 10:
                        reloaded = True

        row = ct.rows[-1]
        v_lin = float(np.linalg.norm(w.data.qvel[:3]))
        if row[7] > 0.985 and cz >= 0.28 and min(row[4], row[5]) >= 10.0 and row[3] <= 1.0 and v_lin <= 0.10:
            stand_streak += 1
            if stand_streak >= 10:
                in_stand = True
        else:
            stand_streak = 0

    if reloaded:
        return None
    if tier < 2 and hb_ever_hit:
        return None
    if tier >= 2 and not rising:
        return None
    if tier == 3 and not unloaded:
        return None
    nonbeak_ex = float(max_ex_nb[nonbeak_mask].max()) if nonbeak_mask.any() else 0.0
    if nonbeak_ex > 0.30 or end_ex_nb > 0.005:
        return None
    up_end = float(w.data.xmat[1].reshape(3, 3)[2, 2])
    cz_end = float(np.sum(w.model.body_mass[1:] * w.data.xipos[1:, 2]) / total_mass)
    last = ct.rows[-1]
    if cz_end < 0.30 or up_end < 0.985 or min(last[4], last[5]) < 35.0 or last[3] > 1.5:
        return None

    return {
        "obs": np.stack(obs_list, axis=0),
        "tgt": np.stack(tgt_list, axis=0),
        "tier": tier,
        "dir_id": dir_id,
        "corner_id": cid,
        "hand_k": hand_k,
    }


def _rollout_one_fixture(idx: int) -> dict[str, Any] | None:
    bank = _WORKER_CACHE["bank"]
    cid = int(bank["corner_id"][idx])
    tier = int(bank["tier"][idx])
    dir_id = int(bank["dir_id"][idx])
    hot = bool(CORNERS[cid][1])
    w: NativeWorld = _WORKER_CACHE["worlds"][cid]

    if tier < 3:
        res = _rollout_with_sequence(idx, "back", {"min_hand_k": 0}, actor_from_start=True)
        if res is not None or tier < 2:
            return res
    w.reset(qpos=bank["qpos"][idx], qvel=bank["qvel"][idx], hot=hot)
    mujoco.mj_forward(w.model, w.data)
    r2 = w.data.xmat[1].reshape(3, 3)[2, :].copy()
    mode, cfg_dict = _unimodal_teacher_mode(dir_id, r2)
    return _rollout_with_sequence(idx, mode, cfg_dict, actor_from_start=False)


def collect_teacher_dataset(
    actor_path: Path,
    policy_json: Path,
    fixtures_path: Path,
    *,
    workers: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Collect verified full-horizon standing demonstrations across Tiers 0..3."""
    bank = load_standup_fixtures(fixtures_path)
    jobs = list(range(len(bank["tier"])))

    obs_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    kept_by_tier = [0, 0, 0, 0]
    kept_by_dir_t3 = [0, 0, 0, 0]

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_collect_worker,
        initargs=(str(actor_path), str(policy_json), str(fixtures_path)),
    ) as pool:
        for res in pool.map(_rollout_one_fixture, jobs):
            if res is None:
                continue
            obs_chunks.append(res["obs"])
            tgt_chunks.append(res["tgt"])
            if res["tier"] == 0:
                for _ in range(2):
                    obs_chunks.append(res["obs"])
                    tgt_chunks.append(res["tgt"])
            elif res["tier"] == 1:
                obs_chunks.append(res["obs"])
                tgt_chunks.append(res["tgt"])
            kept_by_tier[res["tier"]] += 1
            if res["tier"] == 3:
                kept_by_dir_t3[res["dir_id"]] += 1

    if not obs_chunks:
        raise RuntimeError("No successful recovery trajectories collected for BC warmstart!")
    obs_all = np.concatenate(obs_chunks, axis=0)
    tgt_all = np.concatenate(tgt_chunks, axis=0)
    stats = {
        "transitions": int(len(obs_all)),
        "kept_by_tier": kept_by_tier,
        "kept_by_dir_t3": kept_by_dir_t3,
    }
    return obs_all, tgt_all, stats


def fit_bc_warmstart(
    stage_a_resume: Path,
    obs_all: np.ndarray,
    tgt_all: np.ndarray,
    out_dir: Path,
    fixtures_path: Path,
    *,
    epochs: int = 80,
    batch_size: int = 1024,
    bc_lr: float = 3e-4,
    ppo_lr: float = 1.5e-4,
    init_std: float = 0.08,
    critic_warmup_updates: int = 40,
    seed: int = 17,
) -> dict[str, Any]:
    """Fit PPO actor via supervised BC against target trajectories and emit clean resume.pt + ONNX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    world = StandupFastWorld(16, device=device, grouped=False, nconmax=128, njmax=512, seed=seed)
    try:
        task = StandupTask(world, fixtures_path=fixtures_path, episode_s=10.0, action_gain=0.34, seed=seed)
        cfg = PPOConfig(
            total_updates=100,
            horizon=24,
            seed=seed,
            device=device,
            skill="standup",
            phase_hz=0.0,
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            use_rnn=False,
            init_std=init_std,
            min_std=0.05,
            max_std=0.28,
            learning_rate=ppo_lr,
        )
        sample_obs = task.observe()
        ppo = build_v2_ppo(task, cfg, sample_obs)
        ckpt = torch.load(stage_a_resume, map_location="cpu", weights_only=False)
        ppo.load(ckpt["ppo"], load_cfg=None, strict=True)
        ppo.actor.train()

        action_map = UnifiedTargets(
            world.spec,
            skill="standup",
            action_gain=0.34,
            scale=STANDUP_FULL_SCALE,
        ).to(device)

        obs_t = torch.from_numpy(obs_all).to(device=device, dtype=torch.float32)
        tgt_t = torch.from_numpy(tgt_all).to(device=device, dtype=torch.float32)
        prev_pos = action_map.position(obs_t[..., PREVIOUS_TARGET_SLICE])
        desired_t = prev_pos + (tgt_t - prev_pos) / action_map.action_gain
        raw_t = ((desired_t - action_map.center) / action_map.scale).clamp(-0.98, 0.98)

        # Optimize ONLY actor MLP parameters (keep Stage-A obs_normalizer intact).
        mlp_params = list(ppo.actor.mlp.parameters())
        opt = torch.optim.AdamW(mlp_params, lr=bc_lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        n = obs_t.shape[0]
        last_loss = 0.0
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            ep_loss = 0.0
            steps = 0
            for start in range(0, n, batch_size):
                idx_b = perm[start : start + batch_size]
                ob = obs_t[idx_b]
                tg = tgt_t[idx_b]
                rw = raw_t[idx_b]
                with torch.no_grad():
                    ob_norm = ppo.actor.obs_normalizer(ob)
                raw_pred = ppo.actor.mlp(ob_norm)
                tgt_pred = action_map(raw_pred, ob)
                loss_rad = F.smooth_l1_loss(tgt_pred, tg, beta=0.03)
                loss_raw = F.mse_loss(raw_pred, rw)
                loss_beak = raw_pred[:, BEAK_AXIS].square().mean()
                loss = 2.0 * loss_rad + 0.25 * loss_raw + 0.02 * loss_beak
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
                opt.step()
                ep_loss += float(loss.item())
                steps += 1
            sched.step()
            last_loss = ep_loss / max(1, steps)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"[BC] epoch={epoch+1:3d}/{epochs} loss={last_loss:.5f}", flush=True)

        # Calibrate critic on StandupFastWorld while keeping BC actor weights frozen, then
        # rebuild fresh PPO wrapper to clear Adam buffers and set clean initial std/lr.
        actor_sd = copy.deepcopy(ppo.actor.state_dict())
        critic_sd = copy.deepcopy(ppo.critic.state_dict())
    finally:
        world.close()

    if critic_warmup_updates > 0:
        cw_world = StandupFastWorld(1024, device=device, grouped=False, nconmax=128, njmax=512, seed=seed)
        try:
            cw_task = StandupTask(cw_world, fixtures_path=fixtures_path, episode_s=10.0, action_gain=0.34, seed=seed)
            cw_obs = cw_task.observe()
            cw_cfg = dataclasses.replace(cfg, learning_rate=5e-4)
            cw_ppo = build_v2_ppo(cw_task, cw_cfg, cw_obs)
            cw_ppo.actor.load_state_dict(actor_sd)
            cw_ppo.critic.load_state_dict(critic_sd)
            with torch.no_grad():
                cw_ppo.actor.distribution.log_std_param.fill_(math.log(0.05))
            frozen_actor_sd = copy.deepcopy(cw_ppo.actor.state_dict())
            cw_ppo.train_mode()
            for u in range(critic_warmup_updates):
                cw_task.set_progress(0.20 + 0.60 * u / max(1, critic_warmup_updates - 1))
                with torch.no_grad():
                    for _ in range(cfg.horizon):
                        actions = cw_ppo.act(cw_obs)
                        cw_obs, term_obs, rew, done, timeout, _ = cw_task.step(actions)
                        boot = cw_ppo.critic(term_obs).squeeze(-1)
                        cw_ppo.process_env_step(cw_obs, rew + cw_ppo.gamma * boot * timeout, done, {})
                    cw_ppo.compute_returns(cw_obs)
                losses = cw_ppo.update()
                cw_ppo.actor.load_state_dict(frozen_actor_sd)
                if (u + 1) % 10 == 0 or u == 0:
                    print(f"[BC-Critic] update={u+1:2d}/{critic_warmup_updates} vloss={float(losses['value']):.2f}", flush=True)
            critic_sd = copy.deepcopy(cw_ppo.critic.state_dict())
        finally:
            cw_world.close()

    world = StandupFastWorld(16, device=device, grouped=False, nconmax=128, njmax=512, seed=seed)
    try:
        task = StandupTask(world, fixtures_path=fixtures_path, episode_s=10.0, action_gain=0.34, seed=seed)
        sample_obs = task.observe()
        fresh_ppo = build_v2_ppo(task, cfg, sample_obs)
        fresh_ppo.actor.load_state_dict(actor_sd)
        fresh_ppo.critic.load_state_dict(critic_sd)
        with torch.no_grad():
            fresh_ppo.actor.distribution.log_std_param.fill_(math.log(init_std))
        fresh_ppo.learning_rate = ppo_lr

        resume_out = out_dir / "resume.pt"
        torch.save(
            {
                "update": 0,
                "transitions": 0,
                "ppo": fresh_ppo.save(),
                "task": None,
                "lr": float(ppo_lr),
                "entropy_coef": 0.0004,
                "rng": ckpt.get("rng"),
                "elapsed_seconds": 0.0,
                "config": ckpt.get("config"),
            },
            resume_out,
        )

        receipt = export_v2_onnx(
            fresh_ppo.actor,
            action_map,
            out_dir / "actor.onnx",
            sample_obs["actor"],
            skill="standup",
            phase_hz=0.0,
            receipt_path=out_dir / "policy.json",
            checkpoint_path=resume_out,
            checkpoint_update=0,
        )
        return {
            "bc_loss": last_loss,
            "resume_path": str(resume_out),
            "onnx_path": str(out_dir / "actor.onnx"),
            "receipt": receipt,
        }
    finally:
        world.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-a-dir", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--bc-lr", type=float, default=3e-4)
    parser.add_argument("--ppo-lr", type=float, default=1.5e-4)
    parser.add_argument("--init-std", type=float, default=0.08)
    parser.add_argument("--critic-warmup", type=int, default=40)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--save-dataset", type=Path, default=None)
    args = parser.parse_args()

    obs_all, tgt_all, stats = collect_teacher_dataset(
        args.stage_a_dir / "actor.onnx",
        args.stage_a_dir / "policy.json",
        args.fixtures,
        workers=args.workers,
    )
    print(f"[BC] Collected {stats}", flush=True)
    ds_path = args.save_dataset if args.save_dataset is not None else (args.out_dir / "bc_dataset.npz")
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(ds_path, obs=obs_all.astype(np.float32), tgt=tgt_all.astype(np.float32))
    print(f"[BC] Saved dataset to {ds_path} ({obs_all.shape[0]} samples)", flush=True)
    res = fit_bc_warmstart(
        args.stage_a_dir / "resume.pt",
        obs_all,
        tgt_all,
        args.out_dir,
        args.fixtures,
        epochs=args.epochs,
        bc_lr=args.bc_lr,
        ppo_lr=args.ppo_lr,
        init_std=args.init_std,
        critic_warmup_updates=args.critic_warmup,
    )
    print(f"[BC] Fit complete: loss={res['bc_loss']:.5f}, saved {res['resume_path']}", flush=True)


if __name__ == "__main__":
    main()
