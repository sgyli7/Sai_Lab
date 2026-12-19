"""Independent CPU 100 Hz held-out evaluation suite (up to 240 trials + 10s HOLD) for V3 StandUp ONNX."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import shutil
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import torch

from ...plant import write_json, write_npz
from ..abi import (
    V3_BEAK_AXIS,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HISTORY,
    V3_NON_CYCLIC_CLOCK,
    V3_N_JOINTS,
    V3_POLICY_DT,
    V3UnifiedTargets,
    make_v3_command,
    make_v3_observation,
    v3_proprio_frame,
)
from ..common.media_v3 import render_v3_dual_view
from ..terrain_arena import V3_TERRAIN_CATEGORIES, V3CPUTerrainWorld
from .fixtures import EVAL_POSE_FAMILIES, generate_eval_standup_cases

STANDARD_4_TILES: frozenset[str] = frozenset({"flat_micro", "slopes_multi", "stairs_varied", "rough_cobbles"})
SHOWCASE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("flat_micro", "light", "perceptive", "supine"),
    ("flat_micro", "heavy", "blind", "prone"),
    ("slopes_multi", "light", "perceptive", "left"),
    ("stairs_varied", "light", "perceptive", "arbitrary_3d"),
    ("rough_cobbles", "heavy", "perceptive", "supine"),
    ("standup_clutter", "heavy", "blind", "prone"),
)

_WORKER_SESSION: ort.InferenceSession | None = None
_WORKER_ONNX_PATH: str | None = None


def _get_ort_session(onnx_path: str) -> ort.InferenceSession:
    global _WORKER_SESSION, _WORKER_ONNX_PATH
    if _WORKER_SESSION is None or _WORKER_ONNX_PATH != onnx_path:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _WORKER_SESSION = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        _WORKER_ONNX_PATH = onnx_path
    return _WORKER_SESSION


def _local_floor_height_cpu(world: V3CPUTerrainWorld, scan: np.ndarray) -> float:
    grid = scan.reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    patch = grid[3:6, 4:7].reshape(-1)
    valid = patch > -0.95
    if np.any(valid):
        rel = float(np.mean(patch[valid]))
    else:
        fz = min(float(world.data.xipos[b, 2]) for b in world.feet_ids)
        rel = fz - float(world.data.qpos[2]) - 0.032
    return float(world.data.qpos[2]) + rel


def run_standup_trial(
    onnx_path: Path | str,
    case: dict[str, Any],
    *,
    extero_valid: float = 1.0,
    recover_max_s: float = 8.0,
    hold_duration_s: float = 10.0,
    trace_out: Path | str | None = None,
) -> dict[str, Any]:
    """Run one independent 100 Hz CPU trial: arbitrary fall -> standup -> 10s hold."""
    mass = str(case["mass"])
    tile_id = str(case["tile_id"])
    family = str(case["family"])
    sensor_mode = "perceptive" if float(extero_valid) > 0.5 else "blind"

    world = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, hot=False, arena=False, seed=int(case.get("seed", 17)))
    world.reset(tile_id=tile_id, qpos=np.asarray(case["qpos"], dtype=np.float64), qvel=np.asarray(case["qvel"], dtype=np.float64))
    umap = V3UnifiedTargets(world.spec, action_gain=0.35, knee_bend=0.0)
    session = _get_ort_session(str(Path(onnx_path).resolve()))

    qadr_t = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr_t = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    neut_t = torch.as_tensor(world.spec.neutral, dtype=torch.float32)
    clock_t = torch.tensor(V3_NON_CYCLIC_CLOCK, dtype=torch.float32)
    prev_encoded = umap.encode(torch.from_numpy(world.spec.neutral.astype(np.float32))).numpy()
    last_target = world.spec.neutral.astype(np.float32).copy()

    init_xipos_z = float(world.data.xipos[world.torso_id, 2])
    hard_lo, hard_hi = world.spec.hard_ranges.T
    init_q_j = world.data.qpos[world.spec.qpos_adr].copy()
    init_ex_vec = np.maximum(0.0, np.maximum(hard_lo - init_q_j, init_q_j - hard_hi))
    passive_free = init_ex_vec <= 0.001

    history: np.ndarray | None = None
    in_stand_mode = False
    stand_stable_ticks = 0
    hold_ticks = 0
    recover_max_ticks = max(1, round(float(recover_max_s) / V3_POLICY_DT))
    hold_target_ticks = max(1, round(float(hold_duration_s) / V3_POLICY_DT))

    has_risen = False
    hb_streak = 0
    max_hb_streak_after_rise = 0
    max_hb_force_after_rise = 0.0
    self_pen_cleared = True
    min_self_pen_after_clear = 0.0
    init_self_pen = 0.0
    self_pen_worsened = False

    kipup_max_rom_passive = 0.0
    hold_max_rom_all18 = 0.0
    hold_max_delta = 0.0
    max_beak_abs = 0.0
    max_pos_power_w = 0.0
    max_thermal = 0.0
    recover_time_s: float | None = None
    hold_fell = False
    void_fell = False
    nonfinite = False
    hold_up_vals: list[float] = []

    rec_qpos = []
    rec_t = []
    rec_up = []
    rec_h = []
    rec_hb = []
    rec_rom = []
    rec_mode = []

    fc = np.zeros(2, dtype=np.float32)
    max_total_ticks = recover_max_ticks + hold_target_ticks + 5

    for tick in range(max_total_ticks):
        # Update floor & proprioception
        clean_scan = world.query_height_scan(extero_valid=1.0)
        floor_z = _local_floor_height_cpu(world, clean_scan)
        actor_scan = clean_scan if float(extero_valid) > 0.5 else np.zeros_like(clean_scan)

        qpos_t = torch.from_numpy(world.data.qpos.astype(np.float32))
        qvel_t = torch.from_numpy(world.data.qvel.astype(np.float32))
        frame = v3_proprio_frame(
            qpos_t,
            qvel_t,
            torch.from_numpy(prev_encoded.astype(np.float32)),
            qadr_t,
            vadr_t,
            neut_t,
            gait_clock=clock_t,
            foot_contact=torch.from_numpy(fc),
        ).numpy()
        if history is None:
            history = np.tile(frame, (V3_HISTORY, 1))
        else:
            history[:-1] = history[1:].copy()
            history[-1] = frame

        mode_str = "stand" if in_stand_mode else "standup"
        cmd = make_v3_command(target_com_height=0.326, mode=mode_str)
        obs = make_v3_observation(
            torch.from_numpy(history).unsqueeze(0),
            torch.from_numpy(cmd).unsqueeze(0),
            extero_valid=extero_valid,
            height_scan=torch.from_numpy(actor_scan).unsqueeze(0),
        ).numpy()
        targets = session.run(["targets"], {"obs": obs})[0][0].astype(np.float32)

        delta = targets - last_target
        t_delta_max = float(np.max(np.abs(delta)))
        if in_stand_mode:
            hold_max_delta = max(hold_max_delta, t_delta_max)
        last_target = targets.copy()
        prev_encoded = umap.encode(torch.from_numpy(targets)).numpy()
        max_beak_abs = max(max_beak_abs, abs(float(targets[V3_BEAK_AXIS])))

        out = world.step(targets)
        if not np.isfinite(out["qpos"]).all() or not np.isfinite(out["qvel"]).all():
            nonfinite = True
            break

        fc = out["foot_contact"]
        up_z = float(out["torso_rot"][2, 2])
        com_h = float(out["torso_com"][2]) - floor_z
        foot_up_min = float(np.min(out["foot_up"]))
        other_n = float(out["other_force_n"])
        foot_supp_min = float(np.min(np.maximum(out["foot_load"], out["foot_normal"])))
        max_pos_power_w = max(max_pos_power_w, float(out["positive_power_w"]))
        max_thermal = max(max_thermal, float(out["max_thermal"]))

        if tick == 0:
            init_self_pen = float(out["self_penetration_min_m"])
            self_pen_cleared = init_self_pen >= -1e-6

        if out["torso_xipos_z_m"] > init_xipos_z + 0.015:
            has_risen = True
        if has_risen:
            for hb_val in out["head_beak_substeps_n"]:
                max_hb_force_after_rise = max(max_hb_force_after_rise, float(hb_val))
                if hb_val >= 5.0:
                    hb_streak += 1
                    max_hb_streak_after_rise = max(max_hb_streak_after_rise, hb_streak)
                else:
                    hb_streak = 0

        sp_val = float(out["self_penetration_min_m"])
        if self_pen_cleared:
            min_self_pen_after_clear = min(min_self_pen_after_clear, sp_val)
        else:
            if sp_val < init_self_pen - 1e-4:
                self_pen_worsened = True
            if sp_val >= -1e-6:
                self_pen_cleared = True

        q_j = world.data.qpos[world.spec.qpos_adr]
        ex_j = np.maximum(0.0, np.maximum(hard_lo - q_j, q_j - hard_hi))
        passive_rom_step = float(np.max(np.where(passive_free, ex_j, 0.0)))
        if in_stand_mode:
            hold_max_rom_all18 = max(hold_max_rom_all18, float(out["rom_excess_all18"]))
        else:
            kipup_max_rom_passive = max(kipup_max_rom_passive, passive_rom_step)

        if trace_out is not None:
            rec_qpos.append(out["qpos"].astype(np.float32))
            rec_t.append(float((tick + 1) * V3_POLICY_DT))
            rec_up.append(up_z)
            rec_h.append(com_h)
            rec_hb.append(float(out["head_beak_force_n"]))
            rec_rom.append(float(out["rom_excess_all18"]))
            rec_mode.append(0 if in_stand_mode else 2)

        if float(world.data.qpos[2]) < -1.5:
            void_fell = True
            if in_stand_mode:
                hold_fell = True
            break

        v_lin = float(np.linalg.norm(world.data.qvel[:3]))
        w_ang = float(np.linalg.norm(world.data.qvel[3:6]))

        if not in_stand_mode:
            stand_ok = (
                foot_supp_min > V3_FOOT_CONTACT_FORCE_THRESHOLD_N
                and foot_up_min >= 0.85
                and other_n <= 2.0
                and float(out["head_beak_force_n"]) <= 2.0
                and up_z >= 0.90
                and com_h >= 0.25
                and v_lin <= 0.22
                and w_ang <= 0.35
            )
            stand_stable_ticks = stand_stable_ticks + 1 if stand_ok else 0
            if stand_stable_ticks >= 25:
                in_stand_mode = True
                recover_time_s = float((tick + 1) * V3_POLICY_DT)
            elif tick + 1 >= recover_max_ticks:
                break
        else:
            hold_ticks += 1
            hold_up_vals.append(up_z)
            if up_z < 0.85 or com_h < 0.22 or float(world.data.qpos[2]) < -1.5:
                hold_fell = True
                break
            if hold_ticks >= hold_target_ticks:
                break

    if trace_out is not None and rec_t:
        write_npz(
            Path(trace_out),
            time=np.asarray(rec_t, dtype=np.float32),
            qpos=np.stack(rec_qpos, axis=0),
            up_z=np.asarray(rec_up, dtype=np.float32),
            com_above_floor=np.asarray(rec_h, dtype=np.float32),
            head_beak_force_n=np.asarray(rec_hb, dtype=np.float32),
            rom_excess_all18=np.asarray(rec_rom, dtype=np.float32),
            mode_id=np.asarray(rec_mode, dtype=np.int32),
        )

    recovered = recover_time_s is not None and not nonfinite and not void_fell
    held_10s = recovered and (hold_ticks >= hold_target_ticks) and not hold_fell
    hb_ok = max_hb_streak_after_rise < 5
    beak_ok = max_beak_abs == 0.0
    sp_ok = self_pen_cleared and (min_self_pen_after_clear >= -1e-6) and not self_pen_worsened
    hold_rom_ok = hold_max_rom_all18 <= 0.001
    kipup_rom_ok = kipup_max_rom_passive <= 0.025
    power_ok = max_pos_power_w <= 750.0 + 1e-3
    thermal_ok = max_thermal < 0.85
    smooth_ok = hold_max_delta <= 0.15 + 1e-5

    functional_stand_pass = bool(held_10s and hb_ok and beak_ok)
    strict_pass = bool(
        functional_stand_pass
        and sp_ok
        and hold_rom_ok
        and kipup_rom_ok
        and power_ok
        and thermal_ok
        and smooth_ok
    )
    return {
        "mass": mass,
        "tile_id": tile_id,
        "group": "standard_4" if tile_id in STANDARD_4_TILES else "complex_8",
        "sensor_mode": sensor_mode,
        "pose_family": family,
        "recovered": recovered,
        "held_10s": held_10s,
        "recovery_time_s": recover_time_s,
        "mean_hold_up_z": float(np.mean(hold_up_vals)) if hold_up_vals else None,
        "hb_sustained_50ms_ok": hb_ok,
        "max_hb_streak_after_rise": max_hb_streak_after_rise,
        "max_hb_force_after_rise_n": max_hb_force_after_rise,
        "beak_quiet_ok": beak_ok,
        "max_beak_target_abs": max_beak_abs,
        "self_pen_ok": sp_ok,
        "min_self_pen_after_clear_m": min_self_pen_after_clear,
        "kipup_passive_rom_ok": kipup_rom_ok,
        "kipup_max_rom_passive": kipup_max_rom_passive,
        "hold_all18_rom_ok": hold_rom_ok,
        "hold_max_rom_all18": hold_max_rom_all18,
        "power_ok": power_ok,
        "max_pos_power_w": max_pos_power_w,
        "thermal_ok": thermal_ok,
        "max_thermal": max_thermal,
        "hold_smooth_ok": smooth_ok,
        "hold_max_target_delta": hold_max_delta,
        "void_fell": void_fell,
        "nonfinite": nonfinite,
        "functional_stand_pass": functional_stand_pass,
        "strict_pass": strict_pass,
    }


def _eval_worker_job(job: tuple[str, dict[str, Any], float, float, float]) -> dict[str, Any]:
    onnx_path, case, extero_valid, recover_max_s, hold_duration_s = job
    return run_standup_trial(
        onnx_path,
        case,
        extero_valid=extero_valid,
        recover_max_s=recover_max_s,
        hold_duration_s=hold_duration_s,
    )


def _summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    rec_times = [r["recovery_time_s"] for r in rows if r["recovery_time_s"] is not None]
    return {
        "count": n,
        "recovered_rate": sum(1 for r in rows if r["recovered"]) / n,
        "void_fell_rate": sum(1 for r in rows if r.get("void_fell", False)) / n,
        "held_10s_rate": sum(1 for r in rows if r["held_10s"]) / n,
        "functional_stand_rate": sum(1 for r in rows if r["functional_stand_pass"]) / n,
        "strict_pass_rate": sum(1 for r in rows if r["strict_pass"]) / n,
        "hb_ok_rate": sum(1 for r in rows if r["hb_sustained_50ms_ok"]) / n,
        "beak_quiet_rate": sum(1 for r in rows if r["beak_quiet_ok"]) / n,
        "self_pen_ok_rate": sum(1 for r in rows if r["self_pen_ok"]) / n,
        "kipup_rom_ok_rate": sum(1 for r in rows if r["kipup_passive_rom_ok"]) / n,
        "hold_rom_ok_rate": sum(1 for r in rows if r["hold_all18_rom_ok"]) / n,
        "smooth_ok_rate": sum(1 for r in rows if r["hold_smooth_ok"]) / n,
        "power_ok_rate": sum(1 for r in rows if r["power_ok"]) / n,
        "thermal_ok_rate": sum(1 for r in rows if r["thermal_ok"]) / n,
        "median_recovery_s": float(np.median(rec_times)) if rec_times else None,
        "max_hold_rom_all18": max(float(r["hold_max_rom_all18"]) for r in rows),
        "max_kipup_rom_passive": max(float(r["kipup_max_rom_passive"]) for r in rows),
    }


def evaluate_standup_onnx(
    onnx_path: Path | str,
    *,
    out_json: Path | str | None = None,
    categories: Sequence[str] = V3_TERRAIN_CATEGORIES,
    masses: Sequence[str] = ("light", "heavy"),
    families: Sequence[str] = EVAL_POSE_FAMILIES,
    sensor_modes: Sequence[str] = ("perceptive", "blind"),
    seed: int = 9001,
    workers: int = 4,
    recover_max_s: float = 8.0,
    hold_duration_s: float = 10.0,
    render_videos: bool = False,
    videos_only: bool = False,
    media_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run full independent CPU 100 Hz held-out evaluation and optional dual-view EGL showcase videos."""
    onnx_p = Path(onnx_path).resolve()
    eval_cats = tuple(dict.fromkeys(c for c, _, _, _ in SHOWCASE_SPECS)) if videos_only else tuple(categories)
    eval_masses = tuple(dict.fromkeys(m for _, m, _, _ in SHOWCASE_SPECS)) if videos_only else tuple(masses)
    cases = generate_eval_standup_cases(
        seed=seed,
        categories=eval_cats,
        masses=eval_masses,
        families=families,
        workers=workers,
    )
    if videos_only:
        results: list[dict[str, Any]] = []
        render_videos = True
    else:
        jobs: list[tuple[str, dict[str, Any], float, float, float]] = []
        for sm in sensor_modes:
            ev = 1.0 if sm == "perceptive" else 0.0
            for case in cases:
                jobs.append((str(onnx_p), case, ev, float(recover_max_s), float(hold_duration_s)))

        if int(workers) > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs))) as ex:
                results = list(ex.map(_eval_worker_job, jobs))
        else:
            results = [_eval_worker_job(j) for j in jobs]

    summary: dict[str, Any] = {
        "schema": "goose-v3-standup-eval-v1",
        "onnx": str(onnx_p),
        "seed": int(seed),
        "total_trials": len(results),
        "overall": _summarize_group(results),
        "by_group": {
            g: _summarize_group([r for r in results if r["group"] == g])
            for g in ("standard_4", "complex_8")
        },
        "by_sensor_mode": {
            sm: _summarize_group([r for r in results if r["sensor_mode"] == sm])
            for sm in sensor_modes
        },
        "by_mass": {
            m: _summarize_group([r for r in results if r["mass"] == m])
            for m in masses
        },
        "by_pose_family": {
            fam: _summarize_group([r for r in results if r["pose_family"] == fam])
            for fam in families
        },
        "by_category": {
            cat: _summarize_group([r for r in results if r["tile_id"] == cat])
            for cat in categories
        },
        "videos": [],
    }

    if render_videos:
        case_idx = {(c["tile_id"], c["mass"], c["family"]): c for c in cases}
        vdir = Path(media_dir) if media_dir is not None else onnx_p.parent / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        for cat, mass, sm, fam in SHOWCASE_SPECS:
            case = case_idx.get((cat, mass, fam))
            if case is None:
                continue
            ev = 1.0 if sm == "perceptive" else 0.0
            stem = f"standup_{cat}_{mass}_{sm}_{fam}"
            trace_p = vdir / f"{stem}.npz"
            mp4_p = vdir / f"{stem}.mp4"
            trial_res = run_standup_trial(
                onnx_p,
                case,
                extero_valid=ev,
                recover_max_s=recover_max_s,
                hold_duration_s=hold_duration_s,
                trace_out=trace_p,
            )
            if trace_p.is_file():
                if trial_res["strict_pass"]:
                    status_tag = "STRICT PASS"
                elif trial_res["functional_stand_pass"]:
                    status_tag = "FUNC PASS"
                elif trial_res["void_fell"]:
                    status_tag = "FAIL (VOID)"
                elif trial_res["recovered"] and not trial_res["held_10s"]:
                    status_tag = "FAIL (HELD)"
                elif trial_res["held_10s"] and not trial_res["hb_sustained_50ms_ok"]:
                    status_tag = "FAIL (HB)"
                else:
                    status_tag = "FAIL"
                render_v3_dual_view(
                    trace_p,
                    mp4_p,
                    mass=mass,
                    tile_id=cat,
                    sensor_mode=sm,
                    seed=int(case.get("seed", seed)),
                    label=f"StandUp ({fam})",
                    status_tag=status_tag,
                )
                summary["videos"].append({"mp4": str(mp4_p), "trial": trial_res})

    summary["trials"] = results
    if out_json is not None:
        write_json(Path(out_json), summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--categories", nargs="+", default=list(V3_TERRAIN_CATEGORIES))
    ap.add_argument("--masses", nargs="+", default=["light", "heavy"])
    ap.add_argument("--families", nargs="+", default=list(EVAL_POSE_FAMILIES))
    ap.add_argument("--sensor-modes", nargs="+", default=["perceptive", "blind"])
    ap.add_argument("--recover-max-s", type=float, default=8.0)
    ap.add_argument("--hold-s", type=float, default=10.0)
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--videos-only", action="store_true")
    ap.add_argument("--media-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    out_p = args.out or (args.onnx.parent / ("videos_summary.json" if args.videos_only else "eval_standup_v3.json"))
    res = evaluate_standup_onnx(
        args.onnx,
        out_json=out_p,
        categories=args.categories,
        masses=args.masses,
        families=args.families,
        sensor_modes=args.sensor_modes,
        seed=args.seed,
        workers=args.workers,
        recover_max_s=args.recover_max_s,
        hold_duration_s=args.hold_s,
        render_videos=args.render_videos,
        videos_only=args.videos_only,
        media_dir=args.media_dir,
    )
    compact = {
        "onnx": res["onnx"],
        "total_trials": res["total_trials"],
        "overall": res["overall"],
        "by_group": res["by_group"],
        "by_sensor_mode": res["by_sensor_mode"],
        "by_mass": res["by_mass"],
        "by_pose_family": res["by_pose_family"],
        "videos": [v["mp4"] for v in res["videos"]],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
