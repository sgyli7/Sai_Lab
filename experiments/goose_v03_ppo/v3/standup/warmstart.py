"""V2-to-V3 StandUp teacher distillation & BC warmstart across 12 V3 100 Hz terrains."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from ...plant import load_model, spec_for, write_json
from ...policy import COMMAND_DIM as V2_COMMAND_DIM, MODES as V2_MODES
from ..abi import (
    V3_BEAK_AXIS,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HISTORY,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PREV_ACTION_SLICE,
    V3UnifiedTargets,
    export_v3_onnx,
    make_v3_command,
    make_v3_observation,
    v3_artifacts_root,
    v3_proprio_frame,
)
from ..terrain_arena import (
    ARENA_GRID_COLS,
    ARENA_TILE_SPACING_M,
    V3CPUTerrainWorld,
    V3_TERRAIN_CATEGORIES,
)
from .eval import _local_floor_height_cpu
from .fixtures import DEFAULT_FIXTURES_PATH, generate_eval_standup_cases, load_standup_fixtures
from .task import STAND_COM_ABOVE_FLOOR_M, V3_STANDUP_SCALE

_V2_CLOCK = np.asarray((0.0, 1.0), dtype=np.float32)
_TEACHER_REL = Path("Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/standup/ppo_4dir_noninv_v16/actor_best.onnx")

_WORKER_TEACHER: ort.InferenceSession | None = None
_WORKER_TEACHER_PATH: str | None = None
_WORKER_WORLDS: dict[tuple[str, str], V3CPUTerrainWorld] = {}


def default_teacher_onnx() -> Path:
    """Resolve read-only V2 StandUp teacher ONNX across Win11 / WSL2 workspaces."""
    repo_root = Path(__file__).resolve().parents[4]
    candidates = (
        repo_root / _TEACHER_REL,
        Path.home() / "Projects/Sai_Lab" / _TEACHER_REL,
        Path("/mnt/s/Works/Sai_Labs") / _TEACHER_REL,
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _get_worker_teacher(path_str: str) -> ort.InferenceSession:
    global _WORKER_TEACHER, _WORKER_TEACHER_PATH
    if _WORKER_TEACHER is None or _WORKER_TEACHER_PATH != path_str:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _WORKER_TEACHER = ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])
        _WORKER_TEACHER_PATH = path_str
    return _WORKER_TEACHER


def _get_worker_world(mass: str, tile_id: str) -> V3CPUTerrainWorld:
    key = (mass, tile_id)
    w = _WORKER_WORLDS.get(key)
    if w is None:
        w = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, arena=False, seed=17)
        _WORKER_WORLDS[key] = w
    return w


def _v2_cmd_vec(mode_name: str) -> np.ndarray:
    cmd = np.zeros(V2_COMMAND_DIM, dtype=np.float32)
    cmd[V2_MODES.index(mode_name)] = 1.0
    return cmd


def _rollout_teacher_batch(
    job: tuple[str, list[dict[str, Any]], int, int],
) -> list[dict[str, Any]]:
    teacher_path, items, recover_max_ticks, hold_keep_ticks = job
    sess = _get_worker_teacher(teacher_path)
    in_name = sess.get_inputs()[0].name
    cmd_recover = _v2_cmd_vec("recover")
    cmd_stand = _v2_cmd_vec("stand")
    umap_cache: dict[str, V3UnifiedTargets] = {}

    results: list[dict[str, Any]] = []
    for item in items:
        mass = str(item["mass"])
        tile_id = str(item["tile_id"])
        tier = int(item["tier"])
        q0 = np.asarray(item["qpos"], dtype=np.float64)
        v0 = np.asarray(item["qvel"], dtype=np.float64)

        w = _get_worker_world(mass, tile_id)
        umap = umap_cache.get(mass)
        if umap is None:
            umap = V3UnifiedTargets(w.spec, action_gain=0.28, knee_bend=0.0, scale=V3_STANDUP_SCALE)
            umap_cache[mass] = umap

        w.reset(qpos=q0, qvel=v0)
        s = w.spec
        lo = s.command_ranges[:, 0].astype(np.float32)
        hi = s.command_ranges[:, 1].astype(np.float32)
        hard_lo = s.hard_ranges[:, 0].astype(np.float64)
        hard_hi = s.hard_ranges[:, 1].astype(np.float64)
        neu = s.neutral.astype(np.float32)
        qadr_t = torch.as_tensor(s.qpos_adr, dtype=torch.long)
        vadr_t = torch.as_tensor(s.qvel_adr, dtype=torch.long)
        neut_t = torch.from_numpy(neu)
        clock_t = torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=torch.float32)

        v2_prev = np.zeros(V3_N_JOINTS, dtype=np.float32)
        v3_prev = umap.encode(umap.neutral).numpy().astype(np.float32)
        fc = np.zeros(2, dtype=np.float32)
        v2_hist: np.ndarray | None = None
        v3_hist: np.ndarray | None = None

        in_stand = False
        stand_streak = 0
        hold_done = 0
        recovered = False
        upright_ticks = 0
        stand_ticks = 0
        init_xipos_z = float(w.data.xipos[w.torso_id, 2])
        has_risen = False
        hb_streak = 0
        max_hb_streak = 0

        hist_list: list[np.ndarray] = []
        cmd_list: list[np.ndarray] = []
        scan_list: list[np.ndarray] = []
        tgt_list: list[np.ndarray] = []

        max_ticks = min(60, recover_max_ticks) if tier == 0 else (recover_max_ticks + hold_keep_ticks + 5)
        for tick in range(max_ticks):
            clean_scan = w.query_height_scan(extero_valid=1.0).astype(np.float32)
            floor_z = _local_floor_height_cpu(w, clean_scan)

            d = w.data
            qw, qx, qy, qz = d.qpos[3:7].astype(np.float32)
            grav = np.array(
                [2.0 * (qw * qy - qx * qz), -2.0 * (qw * qx + qy * qz), 2.0 * (qx * qx + qy * qy) - 1.0],
                dtype=np.float32,
            )
            ang = d.qvel[3:6].astype(np.float32)
            qj_rel = d.qpos[s.qpos_adr].astype(np.float32) - neu
            qd_f = d.qvel[s.qvel_adr].astype(np.float32)

            v2_frame = np.concatenate((grav, ang, qj_rel, qd_f, v2_prev))
            v2_hist = np.tile(v2_frame, (4, 1)) if v2_hist is None else np.vstack((v2_hist[1:], v2_frame))
            v2_obs = np.concatenate((v2_hist.ravel(), cmd_stand if in_stand else cmd_recover, _V2_CLOCK))[None, :].astype(np.float32)

            v3_frame = v3_proprio_frame(
                torch.from_numpy(d.qpos.astype(np.float32)),
                torch.from_numpy(d.qvel.astype(np.float32)),
                torch.from_numpy(v3_prev),
                qadr_t,
                vadr_t,
                neut_t,
                gait_clock=clock_t,
                foot_contact=torch.from_numpy(fc),
            ).numpy().astype(np.float32)
            v3_hist = np.tile(v3_frame, (V3_HISTORY, 1)) if v3_hist is None else np.vstack((v3_hist[1:], v3_frame))
            v3_cmd = make_v3_command(target_com_height=STAND_COM_ABOVE_FLOOR_M, mode="stand" if in_stand else "standup")

            raw_tgt = sess.run(None, {in_name: v2_obs})[0][0].astype(np.float64)
            tgt = np.clip(np.clip(raw_tgt, lo, hi), hard_lo, hard_hi)
            tgt[V3_BEAK_AXIS] = 0.0
            if not np.isfinite(tgt).all():
                break

            hist_list.append(v3_hist.ravel().copy())
            cmd_list.append(v3_cmd.copy())
            scan_list.append(clean_scan.copy())
            tgt_list.append(tgt.astype(np.float32))

            out = w.step(tgt)
            if not np.isfinite(out["qpos"]).all() or not np.isfinite(out["qvel"]).all():
                break

            tgt_f32 = tgt.astype(np.float32)
            off = tgt_f32 - neu
            span = np.maximum(np.where(off < 0.0, neu - lo, hi - neu), 1e-8)
            v2_prev = np.clip(off / span, -1.0, 1.0)
            v3_prev = umap.encode(torch.from_numpy(tgt_f32)).numpy().astype(np.float32)
            fc = out["foot_contact"]

            if out["torso_xipos_z_m"] > init_xipos_z + 0.015:
                has_risen = True
            if has_risen:
                for hb_v in out["head_beak_substeps_n"]:
                    hb_streak = hb_streak + 1 if hb_v >= 5.0 else 0
                    max_hb_streak = max(max_hb_streak, hb_streak)

            up = float(out["torso_rot"][2, 2])
            com_h = float(out["torso_com"][2]) - floor_z
            other_n = float(out["other_force_n"])
            foot_supp = float(np.min(np.maximum(out["foot_load"], out["foot_normal"])))
            foot_up_min = float(np.min(out["foot_up"]))
            v_lin = float(np.linalg.norm(w.data.qvel[:3]))
            w_ang = float(np.linalg.norm(w.data.qvel[3:6]))

            upright_ok = up >= 0.90 and com_h >= 0.25 and other_n <= 2.0
            if upright_ok:
                upright_ticks += 1
            stand_ok = (
                upright_ok
                and foot_supp > V3_FOOT_CONTACT_FORCE_THRESHOLD_N
                and foot_up_min >= 0.85
                and float(out["head_beak_force_n"]) <= 2.0
                and v_lin <= 0.25
                and w_ang <= 0.40
            )
            if stand_ok:
                stand_ticks += 1
                stand_streak += 1
            else:
                stand_streak = 0

            if not in_stand:
                if stand_streak >= 25:
                    in_stand = True
                    recovered = True
            else:
                hold_done += 1
                if up < 0.85 or com_h < 0.22:
                    break
                if hold_done >= hold_keep_ticks:
                    break

        n_steps = len(tgt_list)
        if n_steps == 0:
            continue
        hb_clean = max_hb_streak < 5
        keep = False
        if tier == 0:
            keep = (upright_ticks >= int(0.80 * n_steps) and hb_clean) or stand_ticks >= 25
        else:
            keep = bool(recovered or upright_ticks >= 15)
        if not keep:
            continue

        results.append(
            {
                "tier": tier,
                "tile_id": tile_id,
                "mass": mass,
                "hb_clean": bool(hb_clean),
                "recovered": bool(recovered),
                "upright_ticks": int(upright_ticks),
                "hist": np.stack(hist_list, axis=0),
                "cmd": np.stack(cmd_list, axis=0),
                "scan": np.stack(scan_list, axis=0),
                "tgt": np.stack(tgt_list, axis=0),
            }
        )
    return results


def collect_v3_teacher_demos(
    teacher_onnx: Path | str,
    fixtures_path: Path | str,
    out_npz: Path | str,
    *,
    workers: int = 6,
    seed: int = 17,
    recover_max_ticks: int = 300,
    hold_keep_ticks: int = 60,
) -> dict[str, Any]:
    """Roll out V2 teacher across V3 fixtures + extra 6-terrain falls, keeping clean & recovered demos."""
    t_path = Path(teacher_onnx).resolve()
    if not t_path.is_file():
        raise FileNotFoundError(f"V2 teacher ONNX not found: {t_path}")
    bank = load_standup_fixtures(fixtures_path)

    items: list[dict[str, Any]] = []
    n_fix = int(bank["qpos"].shape[0])
    for i in range(n_fix):
        cat_idx = int(bank["tile_idx"][i])
        tile_id = V3_TERRAIN_CATEGORIES[cat_idx]
        ax = float((cat_idx % ARENA_GRID_COLS) * ARENA_TILE_SPACING_M)
        ay = float((cat_idx // ARENA_GRID_COLS) * ARENA_TILE_SPACING_M)
        q = bank["qpos"][i].copy()
        q[0] -= ax
        q[1] -= ay
        items.append(
            {
                "mass": "heavy" if int(bank["mass_id"][i]) == 1 else "light",
                "tile_id": tile_id,
                "tier": int(bank["tier"][i]),
                "qpos": q.astype(np.float32),
                "qvel": bank["qvel"][i].astype(np.float32),
            }
        )

    extra_cases = generate_eval_standup_cases(
        seed=int(seed) + 77,
        categories=("flat_micro", "friction_compliance", "standup_clutter", "slopes_multi", "rough_cobbles", "stairs_varied"),
        masses=("light", "heavy"),
        workers=max(1, int(workers)),
    )
    for c in extra_cases:
        items.append(
            {
                "mass": str(c["mass"]),
                "tile_id": str(c["tile_id"]),
                "tier": 3,
                "qpos": np.asarray(c["qpos"], dtype=np.float32),
                "qvel": np.asarray(c["qvel"], dtype=np.float32),
            }
        )

    w_count = max(1, min(int(workers), len(items)))
    chunks = [items[i::w_count] for i in range(w_count)]
    jobs = [(str(t_path), ch, int(recover_max_ticks), int(hold_keep_ticks)) for ch in chunks if ch]
    if w_count > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=w_count) as ex:
            kept_lists = list(ex.map(_rollout_teacher_batch, jobs))
    else:
        kept_lists = [_rollout_teacher_batch(j) for j in jobs]
    kept = [row for sub in kept_lists for row in sub]

    tier0 = [r for r in kept if r["tier"] == 0]
    clean_rec = [r for r in kept if r["tier"] > 0 and r["hb_clean"]]
    dirty_rec = [r for r in kept if r["tier"] > 0 and not r["hb_clean"]]

    selected: list[dict[str, Any]] = []
    # Cap Tier 0 contribution to <= 40 ticks/traj so recovery trajectories dominate gradient signal
    for r in tier0:
        r_trim = dict(r)
        for k in ("hist", "cmd", "scan", "tgt"):
            r_trim[k] = r[k][:40]
        selected.append(r_trim)
    if len(clean_rec) >= 80:
        selected.extend(clean_rec)
        selected.extend(clean_rec)
        max_dirty = len(clean_rec) // 2
        selected.extend(dirty_rec[:max_dirty])
    else:
        selected.extend(clean_rec)
        selected.extend(dirty_rec)

    if not selected:
        raise RuntimeError("No valid StandUp demonstrations collected from V2 teacher!")

    rng = np.random.default_rng(int(seed) + 503)
    obs_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    for r in selected:
        hist_f = r["hist"]
        cmd_f = r["cmd"]
        scan_c = r["scan"]
        tgt_f = r["tgt"]
        m = tgt_f.shape[0]
        ones = np.ones((m, 1), dtype=np.float32)
        zeros = np.zeros((m, 1), dtype=np.float32)
        noisy_scan = np.clip(scan_c + rng.normal(0.0, 0.01, scan_c.shape), -1.0, 0.6).astype(np.float32)
        zero_scan = np.zeros_like(scan_c, dtype=np.float32)
        obs_perc = np.concatenate((hist_f, cmd_f, ones, noisy_scan), axis=1).astype(np.float32)
        obs_blind = np.concatenate((hist_f, cmd_f, zeros, zero_scan), axis=1).astype(np.float32)
        obs_parts.extend((obs_perc, obs_blind))
        tgt_parts.extend((tgt_f, tgt_f))

    obs_arr = np.concatenate(obs_parts, axis=0).astype(np.float32)
    tgt_arr = np.concatenate(tgt_parts, axis=0).astype(np.float32)
    perm = rng.permutation(obs_arr.shape[0])
    obs_arr = obs_arr[perm]
    tgt_arr = tgt_arr[perm]

    dest = Path(out_npz)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, obs=obs_arr, tgt=tgt_arr)

    summary = {
        "teacher_onnx": str(t_path),
        "input_items": len(items),
        "tier0_kept": len(tier0),
        "recovery_clean_kept": len(clean_rec),
        "recovery_dirty_kept": len(dirty_rec),
        "samples": int(obs_arr.shape[0]),
        "obs_dim": int(obs_arr.shape[1]),
        "dataset_npz": str(dest),
    }
    write_json(dest.with_suffix(".json"), summary)
    print("[BC-COLLECT]", json.dumps(summary, indent=2), flush=True)
    return summary


def train_v3_bc_warmstart(
    bc_npz: Path | str,
    out_dir: Path | str,
    *,
    action_gain: float = 0.28,
    init_std: float = 0.08,
    epochs: int = 25,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 17,
    device: str = "cpu",
) -> dict[str, Any]:
    """Distill V2 teacher dataset into 458-D V3 actor weights (`warmstart_v3.pt` + ONNX)."""
    from rsl_rl.models import MLPModel

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    dev = torch.device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with np.load(Path(bc_npz), allow_pickle=False) as src:
        obs_np = np.asarray(src["obs"], dtype=np.float32)
        tgt_np = np.asarray(src["tgt"], dtype=np.float32)

    obs_t = torch.from_numpy(obs_np).to(dev)
    tgt_t = torch.from_numpy(tgt_np).to(dev)
    if obs_t.shape[1] != V3_OBS_DIM or tgt_t.shape[1] != V3_N_JOINTS:
        raise ValueError(f"Expected ({V3_OBS_DIM}, {V3_N_JOINTS}) BC shapes, got {tuple(obs_t.shape)}, {tuple(tgt_t.shape)}")

    spec = spec_for("light", load_model("light"))
    tgt_map = V3UnifiedTargets(spec, action_gain=float(action_gain), knee_bend=0.0, scale=V3_STANDUP_SCALE).to(dev)

    sample_td = TensorDict({"actor": obs_t[: min(8, obs_t.shape[0])]}, batch_size=[min(8, obs_t.shape[0])])
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": float(init_std), "std_type": "log"}
    actor = MLPModel(
        sample_td,
        {"actor": ["actor"]},
        "actor",
        V3_N_JOINTS,
        hidden_dims=[512, 384, 256],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=dist_cfg,
    ).to(dev)

    # Fit EmpiricalNormalization running mean/var in chunks over the full BC dataset
    actor.train()
    chunk_sz = max(1024, int(batch_size))
    with torch.no_grad():
        for start in range(0, obs_t.shape[0], chunk_sz):
            actor.obs_normalizer.update(obs_t[start : start + chunk_sz])
    actor.obs_normalizer.eval()

    with torch.no_grad():
        prev_pos = tgt_map.position(obs_t[..., V3_PREV_ACTION_SLICE])
        desired_t = prev_pos + (tgt_t - prev_pos) / float(action_gain)
        raw_bc = ((desired_t - tgt_map.center) / tgt_map.scale).clamp(-0.98, 0.98)

    opt = torch.optim.AdamW(actor.mlp.parameters(), lr=float(lr), weight_decay=1e-5)
    n_samples = int(obs_t.shape[0])
    steps_per_ep = max(1, (n_samples + int(batch_size) - 1) // int(batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs) * steps_per_ep), eta_min=1e-5)

    for ep in range(1, int(epochs) + 1):
        perm = torch.randperm(n_samples, device=dev)
        loss_sum = 0.0
        n_b = 0
        for start in range(0, n_samples, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            ob = obs_t[idx]
            tg = tgt_t[idx]
            rw = raw_bc[idx]
            with torch.no_grad():
                ob_norm = actor.obs_normalizer(ob)
            raw_pred = actor.mlp(ob_norm)
            tgt_pred = tgt_map(raw_pred, ob)
            loss = (
                2.0 * F.smooth_l1_loss(tgt_pred, tg, beta=0.03)
                + 0.25 * F.mse_loss(raw_pred, rw)
                + 0.02 * raw_pred[:, V3_BEAK_AXIS].square().mean()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_b += 1
        if ep == 1 or ep % 5 == 0 or ep == int(epochs):
            print(f"[BC {ep:02d}/{int(epochs)}] loss={loss_sum / max(1, n_b):.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)

    actor.eval()
    with torch.no_grad():
        errs = []
        beak_max = 0.0
        for start in range(0, n_samples, 4096):
            ob = obs_t[start : start + 4096]
            tg = tgt_t[start : start + 4096]
            raw_pred = actor(TensorDict({"actor": ob}, batch_size=[ob.shape[0]]), stochastic_output=False)
            tgt_pred = tgt_map(raw_pred, ob)
            errs.append((tgt_pred - tg).abs().mean().item())
            beak_max = max(beak_max, float(tgt_pred[:, V3_BEAK_AXIS].abs().max().item()))
        mean_abs_rad_err = float(np.mean(errs))

    ckpt_path = out / "warmstart_v3.pt"
    onnx_path = out / "warmstart_actor.onnx"
    receipt_path = out / "policy_v3.json"
    meta = {
        "skill": "standup",
        "warmstart_teacher": str(bc_npz),
        "action_gain": float(action_gain),
        "init_std": float(init_std),
        "samples": n_samples,
        "mean_abs_rad_err": mean_abs_rad_err,
        "max_beak_abs": beak_max,
    }
    torch.save({"actor_state_dict": actor.state_dict(), "meta": meta}, ckpt_path)
    export_v3_onnx(actor, tgt_map, onnx_path, obs_t[:8].cpu(), metadata=meta, receipt_path=receipt_path)

    res = {
        "ckpt_path": str(ckpt_path),
        "onnx_path": str(onnx_path),
        "receipt_path": str(receipt_path),
        "mean_abs_rad_err": mean_abs_rad_err,
        "max_beak_abs": beak_max,
    }
    write_json(out / "warmstart_summary.json", res)
    print(f"[BC-DONE] mean_abs_rad_err={mean_abs_rad_err:.4f} rad, max_beak_abs={beak_max:.6f} -> {ckpt_path}", flush=True)
    return res


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", type=Path, default=default_teacher_onnx())
    ap.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES_PATH)
    ap.add_argument("--out-dir", type=Path, default=v3_artifacts_root() / "standup" / "warmstart_v3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--action-gain", type=float, default=0.28)
    ap.add_argument("--init-std", type=float, default=0.08)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-collect", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    bc_npz = out / "bc_dataset_v3.npz"
    if not args.skip_collect or not bc_npz.is_file():
        collect_v3_teacher_demos(args.teacher, args.fixtures, bc_npz, workers=args.workers, seed=args.seed)
    res = train_v3_bc_warmstart(
        bc_npz,
        out,
        action_gain=args.action_gain,
        init_std=args.init_std,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
