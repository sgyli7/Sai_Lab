"""CPU 200 Hz run diagnostics, hardware headroom audit, and 48V counterfactual trigger."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ...plant import NativeWorld, POLICY_DT, drive_library, write_json
from ...qualification import CORNERS, Phase, command as qual_command
from ..eval.gait_checks import (
    FastRawTrace,
    build_blind_locomotion_start,
    resolve_scene_for_trial,
    score_run_anti_racewalk,
)
from ..eval.suite import V2Actor


class _Boost48VAnkleDrive:
    """Wrapper removing the 24V 221W leg guard and 5 rad/s ankle_pitch ceiling for counterfactual tests."""

    def __init__(self, base_drive: Any) -> None:
        self._d = base_drive
        self._official = drive_library("light")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._d, name)

    def apply(self, data: Any, target: Any, ff: Any = None) -> Any:
        # Temporarily unlock 48V ankle curve (2x 24V no-load speed) and 450W local caps
        orig_avail = self._d.available
        orig_update = self._d.budget.update

        def boosted_available(speed):
            limits = self._official.BaseDrive.available(self._d, speed)
            for i in self._d.direct:
                c = self._official.direct_curve(self._d.names[i])
                # 48V counterfactual: scale speed axis by 2.0x (10.89 rad/s no-load)
                limits[i] = np.interp(abs(speed[i]), c[:, 0] * 2.0, c[:, 1])
            for i, (rated, rpm, unloaded) in zip(self._d.upper, self._official.OEM.values()):
                limits[i] = np.interp(abs(speed[i]), np.array([0.0, rpm, unloaded]) * np.pi / 30.0, [rated, rated, 0.0])
            env = self._official.Motor(27.0, 9.0, 36.0, 112.0, 48.0)
            limits[self._d.hr] = env.torque_limit(speed[self._d.hr], self._official.PACK_V)
            return limits

        def boosted_budget(pack_v, source_v, motor_v, aux_a, available_a, fault=False):
            _, shared = orig_update(pack_v, source_v, motor_v, aux_a, available_a, fault=fault)
            return np.array([450.0, 450.0]), max(shared, 750.0 * 0.91)

        self._d.available = boosted_available
        self._d.budget.update = boosted_budget
        try:
            return self._d.apply(data, target, ff)
        finally:
            self._d.available = orig_avail
            self._d.budget.update = orig_update


class Clean48VDrive:
    """Symmetric 48V counterfactual wrapper preserving official hip/knee curves while unlocking ankle 2x speed and/or 450W leg bus."""

    def __init__(self, base_drive: Any, *, boost_ankle: bool = True, boost_bus: bool = True) -> None:
        self._d = base_drive
        self._boost_ankle = bool(boost_ankle)
        self._boost_bus = bool(boost_bus)
        self._official = drive_library("light")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._d, name)

    def apply(self, data: Any, target: Any, ff: Any = None) -> Any:
        orig_avail = self._d.available
        orig_update = self._d.budget.update
        orig_pack_a = self._d.available_pack_a

        def wrapped_avail(speed: np.ndarray) -> np.ndarray:
            limits = orig_avail(speed)
            if self._boost_ankle:
                for i in self._d.direct:
                    c = self._official.direct_curve(self._d.names[i])
                    limits[i] = np.interp(abs(speed[i]), c[:, 0] * 2.0, c[:, 1])
            return limits

        def wrapped_budget(pack_v, source_v, motor_v, aux_a, available_a, fault=False):
            mv = np.full(2, 22.40) if self._boost_bus else motor_v
            avail = max(float(available_a), 50.0) if self._boost_bus else available_a
            cap, shared = orig_update(pack_v, source_v, mv, aux_a, avail, fault=fault)
            if self._boost_bus:
                return np.array([450.0, 450.0]), max(shared, 750.0 * 0.91)
            return cap, shared

        self._d.available = wrapped_avail
        self._d.budget.update = wrapped_budget
        if self._boost_bus:
            self._d.available_pack_a = max(float(orig_pack_a), 50.0)
            self._d.motor_v = np.full(2, 22.40)
        try:
            return self._d.apply(data, target, ff)
        finally:
            self._d.available = orig_avail
            self._d.budget.update = orig_update
            self._d.available_pack_a = orig_pack_a


def audit_single_trial(
    actor_path: Path | str,
    *,
    mass: str = "light",
    hot: bool = False,
    scene: str = "flat",
    trial_index: int = 0,
    target_speed: float = 0.70,
    duration: float = 20.0,
    counterfactual_48v: bool = False,
) -> dict[str, Any]:
    """Run one 200 Hz CPU rollout and extract kinematics + 24V hardware limit telemetry."""
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")

    from ...terrain import load_terrain_model

    model = load_terrain_model(mass, scene) if scene != "flat" else None
    world = NativeWorld(mass, hot, model=model)
    if counterfactual_48v:
        world.drive = Clean48VDrive(world.drive, boost_ankle=True, boost_bus=True)
    actor = V2Actor(world, actor_path, expected_skill="run")
    start = build_blind_locomotion_start(world, mass=mass, hot=hot, scene=scene, trial_index=trial_index)
    world.reset(qpos=start["qpos"], qvel=np.zeros(world.model.nv))
    if counterfactual_48v:
        world.drive = Clean48VDrive(world.drive, boost_ankle=True, boost_bus=True)
    actor.reset()

    trace = FastRawTrace(world)
    soles: list[np.ndarray] = []

    def observe(w, pre, rec):
        trace(w, pre, rec)
        soles.append(trace.scratch.site_xpos[trace.sites].copy())

    phase = Phase("run", float(duration), (float(target_speed), 0.0, 0.0), "velocity")
    turns = round(duration / POLICY_DT)
    error = None
    try:
        for _ in range(turns):
            cmd = qual_command(phase, 0.0)
            targets = actor(cmd)
            world.step(targets, observer=observe)
            if any(row["forbidden_force"] > 0.5 for row in trace.rows[-4:]):
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    a = trace.arrays()
    a["sole_position"] = np.asarray(soles)
    run_res = score_run_anti_racewalk(
        a,
        world.spec.mass,
        scene=scene,
        target_speed=target_speed,
        duration=min(duration, float(a["time"][-1] + 0.005)),
        onset=0.0,
        quick=(duration < 30.0),
    )

    q_joints = a["pre_qpos"][:, world.spec.qpos_adr]
    qd_joints = a["qvel"][:, world.spec.qvel_adr]
    knee_deg = np.rad2deg(np.abs(q_joints[:, [9, 15]]))
    hip_pitch_deg = np.rad2deg(q_joints[:, [8, 14]])
    ap_speed = np.abs(qd_joints[:, [10, 16]])
    tau_actual = a["drive_actual_joint_torque"]
    ar_tau = np.abs(tau_actual[:, [11, 17]])
    raw_pos_power = np.asarray(a["drive_positive_joint_power"], dtype=np.float64)
    pos_power = np.sum(raw_pos_power, axis=1) if raw_pos_power.ndim > 1 else raw_pos_power
    leg_gain = np.asarray(a["drive_power_leg_guard_gain"])

    return {
        "id": start["id"],
        "mass": mass,
        "hot": hot,
        "scene": scene,
        "counterfactual_48v": counterfactual_48v,
        "error": error,
        "completed_s": float(a["time"][-1] + 0.005),
        "run_pass": bool(run_res.get("pass")),
        "speed_m_s": run_res.get("speed_m_s"),
        "median_flight_ms": run_res.get("median_flight_ms"),
        "all_nonzero_flight_median_ms": run_res.get("all_nonzero_flight_median_ms"),
        "pct_transfers_flight_ge_20ms": run_res.get("pct_transfers_flight_ge_20ms"),
        "alternating_landing_pct": run_res.get("alternating_landing_pct"),
        "clean_flight_transfer_ratio": run_res.get("clean_flight_transfer_ratio"),
        "spring_mass_stance_pct": run_res.get("spring_mass_stance_pct"),
        "median_compression_mm": run_res.get("median_compression_mm"),
        "median_extension_mm": run_res.get("median_extension_mm"),
        "vaulting_detected": run_res.get("vaulting_detected"),
        "failure_reasons": run_res.get("failure_reasons"),
        "hardware": {
            "knee_max_deg": float(knee_deg.max()),
            "hip_pitch_min_deg": float(hip_pitch_deg.min()),
            "hip_pitch_max_deg": float(hip_pitch_deg.max()),
            "ankle_pitch_speed_p95_rad_s": float(np.percentile(ap_speed, 95)),
            "ankle_pitch_speed_max_rad_s": float(ap_speed.max()),
            "ankle_pitch_over_4_2_frac": float(np.mean(ap_speed > 4.2)),
            "ankle_pitch_over_4_99_frac": float(np.mean(ap_speed > 4.99)),
            "leg_guard_clipped_frac": float(np.mean((leg_gain < 0.999).any(axis=1))),
            "pack_guard_min": float(np.asarray(a.get("drive_power_pack_guard_gain", np.ones(1))).min()),
            "tau_ankle_roll_max_nm": float(ar_tau.max()),
            "tau_ankle_roll_over_2_frac": float(np.mean(ar_tau > 2.0)),
            "positive_power_peak_w": float(pos_power.max()),
            "thermal_max": float(a["drive_thermal"].max()),
        },
    }


def _worker_job(job: tuple) -> dict[str, Any]:
    actor_path, mass, hot, scene, idx, spd, dur, cf48 = job
    return audit_single_trial(
        actor_path,
        mass=mass,
        hot=hot,
        scene=resolve_scene_for_trial(scene, idx),
        trial_index=idx,
        target_speed=spd,
        duration=dur,
        counterfactual_48v=cf48,
    )


def run_counterfactual_audit(
    actor_path: Path | str,
    *,
    trials: int = 8,
    duration: float = 20.0,
    target_speed: float = 0.70,
    scene: str = "flat",
    workers: int = 4,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Compare official 24V ankle hardware vs counterfactual 48V ankle boost across identical blind starts."""
    actor_path = Path(actor_path)
    jobs_24 = [
        (actor_path, mass, hot, scene, idx, target_speed, duration, False)
        for mass, hot in CORNERS
        for idx in range(max(1, trials // 4))
    ]
    jobs_48 = [
        (actor_path, mass, hot, scene, idx, target_speed, duration, True)
        for mass, hot in CORNERS
        for idx in range(max(1, trials // 4))
    ]
    max_w = max(1, min(4, workers))
    with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
        res_24 = list(pool.map(_worker_job, jobs_24))
        res_48 = list(pool.map(_worker_job, jobs_48))

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "passed": sum(1 for r in rows if r["run_pass"]),
            "mean_speed_m_s": float(np.mean([r["speed_m_s"] or 0.0 for r in rows])),
            "mean_median_flight_ms": float(np.mean([r["median_flight_ms"] or 0.0 for r in rows])),
            "mean_pct_ge_20ms": float(np.mean([r["pct_transfers_flight_ge_20ms"] or 0.0 for r in rows])),
            "mean_alternating_pct": float(np.mean([r["alternating_landing_pct"] or 0.0 for r in rows])),
            "mean_spring_pct": float(np.mean([r["spring_mass_stance_pct"] or 0.0 for r in rows])),
            "mean_leg_clip_frac": float(np.mean([r["hardware"]["leg_guard_clipped_frac"] for r in rows])),
            "mean_ap_over_4_99_frac": float(np.mean([r["hardware"]["ankle_pitch_over_4_99_frac"] for r in rows])),
            "mean_knee_max_deg": float(np.mean([r["hardware"]["knee_max_deg"] for r in rows])),
        }

    report = {
        "actor": str(actor_path.resolve()),
        "target_speed_m_s": target_speed,
        "duration_s": duration,
        "official_24v_summary": _agg(res_24),
        "counterfactual_48v_summary": _agg(res_48),
        "official_24v_trials": res_24,
        "counterfactual_48v_trials": res_48,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--target-speed", type=float, default=0.70)
    parser.add_argument("--scene", default="flat")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--counterfactual", action="store_true")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    if args.counterfactual:
        rep = run_counterfactual_audit(
            args.actor,
            trials=args.trials,
            duration=args.duration,
            target_speed=args.target_speed,
            scene=args.scene,
            workers=args.workers,
            out_json=args.out_json,
        )
    else:
        jobs = [
            (args.actor, mass, hot, args.scene, idx, args.target_speed, args.duration, False)
            for mass, hot in CORNERS
            for idx in range(max(1, args.trials // 4))
        ]
        with ProcessPoolExecutor(max_workers=max(1, min(4, args.workers)), mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(_worker_job, jobs))
        rep = {"actor": str(args.actor), "trials": rows}
        if args.out_json:
            write_json(args.out_json, rep)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
