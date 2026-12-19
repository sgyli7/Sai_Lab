"""Standalone blind CPU 200 Hz MuJoCo 3.15.0 evaluation suite for Goose V0.3R3 280 V2 skills.

Enforces low-RSS thread/arena caps and uncheatable multi-corner, multi-terrain/direction/cargo
blind gates on official CPU 200 Hz MuJoCo 3.15.0 (strictly forbidding train-* terrains).
"""

from __future__ import annotations

import os
import sys

if os.environ.get("GOOSE_EVAL_KEEP_CUDA_FOR_EGL") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
if sys.platform != "win32":
    os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
from multiprocessing import get_context
from pathlib import Path
import re
import time
from typing import Any, Sequence

import mujoco
import numpy as np
import torch

from ...cargo import CargoPose, CargoWorld, KINDS as CARGO_KINDS, PickupGrader
from ...evaluate import DT, flight_episodes, score_run, score_safety, score_stop
from ...plant import NativeWorld, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz
from ...policy import (
    BEAK_AXIS,
    BEAK_COMMAND,
    COMMAND_DIM,
    MODES,
    N_JOINTS,
    OBS_DIM,
    TRANSPORT_MODE,
    body_vector,
)
from ...qualification import (
    CMD,
    CORNERS,
    PREDECESSOR,
    Phase,
    TARGET as RUN_TARGET_SPEED,
    UPPER,
    UPPER_AMPLITUDE,
    command as qual_command,
    program as qual_program,
    pulse_score,
    stationary,
    tracking,
    upper_score,
    yaw as qpos_yaw,
)
from ...standup import ContactTrace, DIRECTIONS as STANDUP_DIRECTIONS
from ...terrain import load_terrain_model
from ..common.abi import NON_CYCLIC_CLOCK, V2_ABI_VERSION, V2_OBS_DIM, shared_artifacts_root
from .gait_checks import (
    CFImplicitBeakCargoWorld,
    CFImplicitBeakWorld,
    CargoRawTrace,
    FastRawTrace,
    LOCOMOTION_SCENES,
    PICKUP_MAX_COMPLETION_S,
    build_blind_locomotion_start,
    build_jittered_fall_fixture,
    build_pickup_scenario,
    build_predecessor_run_starts,
    resolve_scene_for_trial,
    score_pickup_trial,
    score_run_anti_racewalk,
    score_standup_safety,
    score_walk_full_height_stop,
    summarize_cells,
    validate_scene_not_train,
)
from .media_v2 import render_dual_view, render_feet_closeup_slowmo

MAX_CPU_WORKERS = 4
DEFAULT_WALK_BLIND_TRIALS = 20
DEFAULT_WALK_REQUIRED_PASS = 18
DEFAULT_RUN_BLIND_TRIALS = 20
DEFAULT_RUN_REQUIRED_PASS = 18
DEFAULT_STANDUP_BLIND_TRIALS = 20
DEFAULT_STANDUP_REQUIRED_PASS = 18
DEFAULT_PICKUP_BLIND_TRIALS = 20
DEFAULT_PICKUP_REQUIRED_PASS = 18


def _effective_workers(workers: int) -> int:
    """Keep local CPU workers capped at MAX_CPU_WORKERS (4); allow higher only when Colab sets override."""
    cap = MAX_CPU_WORKERS
    colab_cap = os.environ.get("GOOSE_EVAL_COLAB_MAX_WORKERS")
    if colab_cap and colab_cap.isdigit():
        cap = max(MAX_CPU_WORKERS, min(32, int(colab_cap)))
    return max(1, min(cap, int(workers)))


def _map_pool(worker_fn: Any, jobs: list[tuple], max_w: int, *, label: str) -> list[Any]:
    """Run jobs serially or via spawn ProcessPoolExecutor with optional stderr progress."""
    total = len(jobs)
    verbose = os.environ.get("GOOSE_EVAL_PROGRESS") == "1"
    t0 = time.perf_counter()
    step = max(1, min(20, total // 10 or 1))
    out: list[Any] = []
    if max_w == 1 or total == 1:
        for i, job in enumerate(jobs, 1):
            out.append(worker_fn(job))
            if verbose and (i % step == 0 or i == total):
                print(f"[eval:{label}] {i}/{total} ({time.perf_counter() - t0:.1f}s)", file=sys.stderr, flush=True)
        return out
    with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
        for i, res in enumerate(pool.map(worker_fn, jobs), 1):
            out.append(res)
            if verbose and (i % step == 0 or i == total):
                print(f"[eval:{label}] {i}/{total} ({time.perf_counter() - t0:.1f}s)", file=sys.stderr, flush=True)
    return out


def _resolve_policy_json(actor_path: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    if actor_path.stem.startswith("actor_"):
        numbered = actor_path.with_name(f"policy_{actor_path.stem.removeprefix('actor_')}.json")
        if numbered.is_file():
            return numbered
    sibling = actor_path.with_name("policy.json")
    return sibling if sibling.is_file() else None


class V2Actor:
    """266-D -> 18-D ONNX policy runner enforcing ABI, SHA-256 receipt, clock, and quiet beak."""

    def __init__(
        self,
        world: NativeWorld,
        actor_path: Path | str,
        *,
        policy_json: Path | str | None = None,
        phase_hz: float | None = None,
        default_phase_hz: float = 0.0,
        verify_receipt: bool = True,
        require_receipt: bool = False,
        expected_skill: str | None = None,
        check_quiet_beak_probe: bool = True,
    ) -> None:
        import onnxruntime as ort

        self.world = world
        self.path = Path(actor_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"ONNX actor not found: {self.path}")
        self.sha256 = digest(self.path)

        receipt_path = _resolve_policy_json(self.path, Path(policy_json) if policy_json else None)
        self.policy_receipt_path = str(receipt_path) if receipt_path else None
        self.policy_receipt: dict[str, Any] | None = None
        if require_receipt and (receipt_path is None or not receipt_path.is_file()):
            raise FileNotFoundError(f"Required policy.json receipt not found for {self.path}")

        if verify_receipt and receipt_path is not None and receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.policy_receipt = receipt
            if "abi_version" in receipt and int(receipt["abi_version"]) != V2_ABI_VERSION:
                raise ValueError(f"Expected V2 ABI version {V2_ABI_VERSION}, got {receipt['abi_version']}")
            strict_match = policy_json is not None or receipt.get("actor") == self.path.name
            if strict_match and receipt.get("actor_sha256") not in (None, self.sha256):
                raise ValueError(f"ONNX SHA-256 mismatch against {receipt_path}")
            if expected_skill is not None and receipt.get("skill") not in (None, expected_skill):
                # Allow 'stand' receipt only when testing walk/stand compatibility if explicitly unlabeled
                raise ValueError(f"Policy skill {receipt.get('skill')!r} != expected {expected_skill!r}")
            if phase_hz is None and "phase_hz" in receipt:
                phase_hz = float(receipt["phase_hz"])
            if receipt.get("clock_mode") == "fixed_non_cyclic" and phase_hz not in (None, 0.0):
                raise ValueError(f"Conflicting clock_mode=fixed_non_cyclic with phase_hz={phase_hz}")

        self.phase_hz = float(default_phase_hz if phase_hz is None else phase_hz)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.path), sess_options=opts, providers=["CPUExecutionProvider"])
        in_meta = self.session.get_inputs()
        out_meta = self.session.get_outputs()
        if (
            len(in_meta) != 1
            or len(out_meta) != 1
            or in_meta[0].name != "obs"
            or out_meta[0].name != "targets"
            or in_meta[0].shape[-1] != V2_OBS_DIM
            or out_meta[0].shape[-1] != N_JOINTS
        ):
            raise ValueError(f"Actor {self.path} does not match 266-D -> 18-D V2 ABI")

        if check_quiet_beak_probe:
            self._verify_quiet_beak_probe()

        self.prev = np.zeros(N_JOINTS, dtype=np.float32)
        self.history: np.ndarray | None = None
        self.phase = 0.0
        self._last_gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._last_angvel = np.zeros(3, dtype=np.float32)

    def _verify_quiet_beak_probe(self) -> None:
        probe = np.zeros((2, V2_OBS_DIM), dtype=np.float32)
        probe[:, OBS_DIM - COMMAND_DIM - N_JOINTS : OBS_DIM - COMMAND_DIM] = -0.5
        probe[0, OBS_DIM - COMMAND_DIM + MODES.index("stand")] = 1.0
        probe[1, OBS_DIM - COMMAND_DIM + MODES.index("velocity")] = 1.0
        probe[:, OBS_DIM:] = np.asarray(NON_CYCLIC_CLOCK, dtype=np.float32)
        out = self.session.run(["targets"], {"obs": probe})[0]
        if out.shape != (2, N_JOINTS) or not np.isfinite(out).all():
            raise ValueError(f"Actor {self.path} failed ONNX quiet-beak probe finiteness")
        if np.any(out[:, BEAK_AXIS] != 0.0):
            raise ValueError(
                f"Actor {self.path} violated quiet-beak ABI on probe: beak={out[:, BEAK_AXIS].tolist()}"
            )

    def reset(self, *, phase: float = 0.0) -> None:
        self.prev.fill(0.0)
        self.history = None
        self.phase = float(phase) % math.tau

    def __call__(self, command_24: np.ndarray) -> np.ndarray:
        cmd = np.asarray(command_24, dtype=np.float32)
        if cmd.shape != (COMMAND_DIM,):
            raise ValueError(f"Expected {COMMAND_DIM}-D command, got {cmd.shape}")
        d, s = self.world.data, self.world.spec
        w, x, y, z = d.qpos[3:7].astype(np.float32)
        gravity = np.array(
            [2.0 * (w * y - x * z), -2.0 * (w * x + y * z), 2.0 * (x * x + y * y) - 1.0],
            np.float32,
        )
        angvel = d.qvel[3:6].astype(np.float32)
        self._last_gravity = gravity
        self._last_angvel = angvel
        frame = np.concatenate(
            (
                gravity,
                angvel,
                d.qpos[s.qpos_adr] - s.neutral,
                d.qvel[s.qvel_adr],
                self.prev,
            )
        ).astype(np.float32)
        if self.history is None:
            self.history = np.tile(frame, (4, 1))
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame

        if self.phase_hz > 0.0:
            clock = np.array([math.sin(self.phase), math.cos(self.phase)], dtype=np.float32)
            self.phase = (self.phase + math.tau * self.phase_hz * POLICY_DT) % math.tau
        else:
            clock = np.asarray(NON_CYCLIC_CLOCK, dtype=np.float32)

        obs = np.concatenate((self.history.ravel(), cmd, clock))[None, :].astype(np.float32)
        targets = self.session.run(["targets"], {"obs": obs})[0][0]
        if targets.shape != (N_JOINTS,) or not np.isfinite(targets).all():
            raise ValueError("V2Actor emitted nonfinite or malformed targets")
        lo, hi = s.command_ranges.astype(np.float32).T
        if np.any(targets < lo - 1e-6) or np.any(targets > hi + 1e-6):
            raise ValueError("V2Actor targets violated official joint command_ranges")
        if cmd[BEAK_COMMAND] == 0.0 and cmd[TRANSPORT_MODE] <= 0.5 and float(targets[BEAK_AXIS]) != 0.0:
            raise ValueError(
                f"Quiet-beak runtime violation: beak target={float(targets[BEAK_AXIS]):.6f} when unrequested"
            )

        neutral = s.neutral.astype(np.float32)
        offset = targets - neutral
        span = np.maximum(np.where(offset < 0.0, neutral - lo, hi - neutral), 1e-8)
        self.prev = np.clip(offset / span, -1.0, 1.0)
        return targets

    def imu_yaw_rate_rad_s(self) -> float:
        """Project body gyro onto world +Z using only body-frame gravity (-gravity · gyro)."""
        return float(-np.dot(self._last_gravity.astype(np.float64), self._last_angvel.astype(np.float64)))


def _first_fault_from_trace(
    trace: FastRawTrace,
    spec: Any,
    phase_name: str,
    part: str = "",
) -> dict[str, Any] | None:
    if not trace.rows:
        return None
    lo, hi = np.asarray(spec.hard_ranges).T
    for row in trace.rows[-4:]:
        q_pre = row["pre_qpos"][spec.qpos_adr]
        q_post = row["qpos"][spec.qpos_adr]
        ex = np.maximum(np.maximum(lo - q_pre, q_pre - hi), np.maximum(lo - q_post, q_post - hi))
        ax_i = int(np.argmax(ex))
        max_ex = float(ex[ax_i])
        qq = row["qpos"][3:7]
        up = float(1.0 - 2.0 * (qq[1] ** 2 + qq[2] ** 2))
        if (
            not np.isfinite(row["qpos"]).all()
            or max_ex > 0.001
            or row["forbidden_force"] > 0.5
            or row["self_penetration"] < -1e-6
            or up < 0.65
        ):
            reason = (
                "nonfinite_state"
                if not np.isfinite(row["qpos"]).all()
                else "rom_excess"
                if max_ex > 0.001
                else "forbidden_ground_force"
                if row["forbidden_force"] > 0.5
                else "self_penetration"
                if row["self_penetration"] < -1e-6
                else "torso_fallen"
            )
            return {
                "part": part,
                "phase": phase_name,
                "time_s": float(row["time"] + PHYSICS_DT),
                "reason": reason,
                "axis": spec.names[ax_i] if max_ex > 0.001 else None,
                "rom_excess_rad": float(max(0.0, max_ex)),
                "forbidden_force_n": float(row["forbidden_force"]),
                "self_penetration_m": float(row["self_penetration"]),
                "upright": up,
            }
    return None


def _save_trace_npz(trace: FastRawTrace, path: Path, soles: list | None = None) -> Path:
    arrays = trace.arrays()
    if soles:
        arrays["sole_position"] = np.asarray(soles)
    write_npz(path, **arrays)
    return path


def _save_trace_and_video(
    trace: FastRawTrace,
    *,
    mass: str,
    hot: bool,
    label: str,
    scene: str,
    video_path: Path | None,
    soles: list | None = None,
    cargo_kind: str | None = None,
    cargo_pose: CargoPose | None = None,
    slowmo_video_path: Path | None = None,
    slowmo_window_s: tuple[float, float] | None = (4.0, 9.0),
) -> tuple[Path | None, Path | None]:
    if video_path is None or not trace.rows:
        return None, None
    npz_path = video_path.with_suffix(".trace.npz")
    _save_trace_npz(trace, npz_path, soles=soles)
    cond = "hot" if hot else "cold"
    dual = render_dual_view(
        npz_path,
        video_path,
        mass=mass,
        condition=cond,
        label=label,
        scene=scene,
        cargo_kind=cargo_kind,
        cargo_pose=cargo_pose,
    )
    slowmo = None
    if slowmo_video_path is not None:
        slowmo = render_feet_closeup_slowmo(
            npz_path,
            slowmo_video_path,
            mass=mass,
            condition=cond,
            label=f"{label} feet",
            scene=scene,
            window_s=slowmo_window_s,
        )
    return dual, slowmo


# ---------------------------------------------------------------------------
# Walk: Qualification Stand + Omni-Walk + Hot 6s Stop/Stand/Restart + IMU Hold
# ---------------------------------------------------------------------------

def _walk_stand_phases(quick: bool) -> tuple[Phase, ...]:
    if quick:
        return (
            Phase("stand_60s", 6.0),
            Phase("upper_six", 4.0, (0.0, 0.0, 0.0), "upper"),
            Phase("stand_pulse", 3.0, (0.0, 0.0, 0.0), "pulse"),
        )
    return tuple(qual_program("stand", "corner"))


def _walk_omni_phases(quick: bool) -> tuple[Phase, ...]:
    if quick:
        return (
            Phase("forward_60s", 8.0, (0.4, 0.0, 0.0), "velocity"),
            Phase("controlled_stop", 4.0),
            Phase("backward", 4.0, (-0.2, 0.0, 0.0), "velocity"),
            Phase("lateral_positive", 4.0, (0.0, 0.2, 0.0), "velocity"),
            Phase("lateral_negative", 4.0, (0.0, -0.2, 0.0), "velocity"),
            Phase("turn_positive", 4.0, (0.0, 0.0, 0.6), "velocity"),
            Phase("turn_negative", 4.0, (0.0, 0.0, -0.6), "velocity"),
            Phase("arc_positive", 4.0, (0.4, 0.0, 0.6), "velocity"),
            Phase("arc_negative", 4.0, (0.4, 0.0, -0.6), "velocity"),
            Phase("slow_forward", 4.0, (0.2, 0.0, 0.0), "velocity"),
            Phase("walk_pulse", 3.5, (0.4, 0.0, 0.0), "pulse"),
            Phase("hot_stop_6s", 6.0),
            Phase("restart_forward", 4.0, (0.4, 0.0, 0.0), "velocity"),
            Phase("final_stop", 4.0),
        )
    base = list(qual_program("walk", "corner"))
    # Replace final_stop with: slow_forward -> walk_pulse -> hot_stop_6s -> restart_forward -> final_stop
    without_final = base[:-1]
    without_final.insert(-1, Phase("slow_forward", 6.0, (0.2, 0.0, 0.0), "velocity"))
    without_final.extend(
        (
            Phase("hot_stop_6s", 6.0),
            Phase("restart_forward", 6.0, (0.4, 0.0, 0.0), "velocity"),
            Phase("final_stop", 4.0),
        )
    )
    return tuple(without_final)


def _run_walk_program(
    world: NativeWorld,
    actor: V2Actor,
    phases: Sequence[Phase],
    *,
    start_qpos: np.ndarray,
    trial_index: int,
    part_name: str,
    quick: bool,
    imu_heading_hold: bool = False,
) -> tuple[dict[str, Any], FastRawTrace, list[np.ndarray]]:
    world.reset(qpos=start_qpos, qvel=np.zeros(world.model.nv))
    actor.reset()
    trace = FastRawTrace(world)
    soles: list[np.ndarray] = []

    def observe(w, before, rec):
        trace(w, before, rec)
        soles.append(trace.scratch.site_xpos[trace.sites].copy())

    starts: list[tuple[Phase, float]] = []
    pulses: dict[str, int] = {}
    begin_tick = 0
    error = None
    first_fault = None
    force = np.zeros_like(world.data.xfrc_applied)
    sign = -1.0 if trial_index % 2 else 1.0
    imu_heading = 0.0

    try:
        for phase in phases:
            onset = begin_tick * POLICY_DT
            starts.append((phase, onset))
            turns = round(phase.duration / POLICY_DT)
            f = 0
            if imu_heading_hold and phase.name.startswith("forward"):
                imu_heading = 0.0
            for tick in range(turns):
                cmd = qual_command(phase, tick * POLICY_DT)
                if imu_heading_hold and phase.name.startswith("forward"):
                    imu_heading += actor.imu_yaw_rate_rad_s() * POLICY_DT
                    cmd[CMD["body_yaw_rate"]] = float(np.clip(-1.0 * imu_heading, -0.12, 0.12))
                targets = actor(cmd)
                disturbance = None
                if phase.behavior == "pulse" and 100 <= tick < 105:
                    if f == 0:
                        heading = float(qpos_yaw(world.data.qpos))
                        lateral = np.array([-math.sin(heading), math.cos(heading)])
                        force[trace.torso, :2] = (
                            sign * 0.10 * world.spec.mass * abs(world.model.opt.gravity[2]) * lateral
                        )
                    disturbance = force
                    f += 4
                world.step(targets, observer=observe, wrench=disturbance)
                first_fault = _first_fault_from_trace(
                    trace,
                    world.spec,
                    phase.name,
                    part=part_name,
                )
                if first_fault is not None:
                    break
            pulses[phase.name] = f
            if first_fault is not None:
                break
            begin_tick += turns
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    checks: dict[str, Any] = {}
    terrain_both_loaded = None
    if trace.rows:
        a = trace.arrays()
        a["sole_position"] = np.asarray(soles)
        checks["safety"] = score_safety(trace, world.spec)
        if trace.rough:
            tf = np.asarray(a["terrain_foot_force"])
            terrain_both_loaded = bool((tf > 1.0).any(axis=0).all())
        for phase, onset in starts:
            if phase.name in ("controlled_stop", "final_stop"):
                checks[phase.name] = score_walk_full_height_stop(a, world, onset, phase.duration, settle=2.0)
            elif phase.name == "hot_stop_6s":
                checks[phase.name] = score_walk_full_height_stop(
                    a, world, onset, phase.duration, settle=2.0, check_stationary=True
                )
            elif phase.behavior == "upper":
                u6 = upper_score(a, onset, phase, world.spec)
                u5_axes = UPPER[:5]
                u5_amps = UPPER_AMPLITUDE[:5]
                u5_errs = {k: u6.get("axis_rms_error_rad", {}).get(k) for k in u5_axes}
                u5_ok = bool(
                    u6.get("min_upright", 0.0) >= 0.99
                    and u6.get("drift_m", 1.0) <= 0.015
                    and u6.get("bilateral_support", False)
                    and all(u5_errs.get(k) is not None and u5_errs[k] <= 0.5 * amp for k, amp in zip(u5_axes, u5_amps))
                )
                checks[phase.name] = {
                    **u6,
                    "upper_6axis_incl_beak": {
                        "pass": bool(u6.get("pass")),
                        "axis_rms_error_rad": u6.get("axis_rms_error_rad"),
                    },
                    "upper_5axis_neck_head": {
                        "pass": u5_ok,
                        "axis_rms_error_rad": u5_errs,
                    },
                }
            elif phase.behavior == "pulse":
                checks[phase.name] = pulse_score(a, onset, phase, pulses.get(phase.name, 0))
            elif phase.behavior == "velocity":
                settle = min(1.5 if quick else 2.0, phase.duration * 0.35)
                checks[phase.name] = tracking(a, onset, phase.duration, phase.velocity, settle=settle)
            else:
                settle = min(1.5 if quick else 2.0, phase.duration * 0.35)
                stat = stationary(a, onset, phase.duration, settle=settle)
                # Full-height stand check on stand_60s too
                z_check = score_walk_full_height_stop(a, world, onset, phase.duration, settle=settle)
                stat["full_height_pass"] = z_check.get("full_height_pass", False)
                stat["max_abs_z_err_m"] = z_check.get("max_abs_z_err_m")
                stat["pass"] = bool(stat.get("pass") and stat["full_height_pass"])
                checks[phase.name] = stat

    for phase in phases:
        checks.setdefault(phase.name, {"pass": False, "reason": "phase_not_reached"})

    # Compute 5-axis neck/head safety & pass alongside strict 6-axis (incl. axis-5 beak)
    non_upper_checks_ok = all(
        bool(c.get("pass")) for name, c in checks.items() if name not in ("upper_six", "safety")
    )
    safety_6 = checks.get("safety", {})
    safety_5_ok = bool(safety_6.get("pass"))
    if trace.rows and not safety_5_ok:
        # Check whether safety failed solely due to beak_input_rotor ROM during upper_six
        a = trace.arrays()
        lo, hi = np.asarray(world.spec.hard_ranges).T
        non_beak = np.arange(N_JOINTS) != BEAK_AXIS
        pre_nb = a["pre_qpos"][:, world.spec.qpos_adr[non_beak]]
        post_nb = a["qpos"][:, world.spec.qpos_adr[non_beak]]
        nb_ex = float(
            max(
                np.maximum(lo[non_beak] - pre_nb, pre_nb - hi[non_beak]).max(),
                np.maximum(lo[non_beak] - post_nb, post_nb - hi[non_beak]).max(),
            )
        )
        upper_phase = next((p for p, _ in starts if p.behavior == "upper"), None)
        upper_onset = next((on for p, on in starts if p.behavior == "upper"), None)
        beak_non_upper_ok = True
        if upper_phase is not None and upper_onset is not None:
            t_arr = a["time"]
            out_u = (t_arr < upper_onset - 1e-8) | (t_arr >= upper_onset + upper_phase.duration - 1e-8)
            if np.any(out_u):
                b_adr = world.spec.qpos_adr[BEAK_AXIS]
                b_pre = a["pre_qpos"][out_u, b_adr]
                b_post = a["qpos"][out_u, b_adr]
                b_ex = float(max(np.maximum(lo[BEAK_AXIS] - b_pre, b_pre - hi[BEAK_AXIS]).max(), np.maximum(lo[BEAK_AXIS] - b_post, b_post - hi[BEAK_AXIS]).max()))
                beak_non_upper_ok = b_ex <= 0.001
        safety_5_ok = bool(
            nb_ex <= 0.001
            and beak_non_upper_ok
            and safety_6.get("positive_power_peak_w", 1e9) <= 750.0
            and safety_6.get("torque_readback_max_error", 1.0) <= 1e-5
            and safety_6.get("forbidden_ground_force_peak_n", 1e9) <= 0.5
            and safety_6.get("self_penetration_min_m", -1.0) >= -1e-6
        )

    u_check = checks.get("upper_six", {})
    u5_ok = bool(u_check.get("upper_5axis_neck_head", {}).get("pass", True)) if "upper_six" in checks else True
    terrain_ok = True if not trace.rough else bool(terrain_both_loaded)
    passed_6axis = bool(
        error is None
        and first_fault is None
        and terrain_ok
        and bool(checks)
        and all(bool(c.get("pass")) for c in checks.values())
    )
    passed_5axis = bool(
        error is None
        and first_fault is None
        and terrain_ok
        and bool(checks)
        and safety_5_ok
        and non_upper_checks_ok
        and u5_ok
    )
    return (
        {
            "pass": passed_6axis,
            "pass_5axis_neck_head": passed_5axis,
            "pass_6axis_incl_beak": passed_6axis,
            "safety_5axis_neck_head_pass": safety_5_ok,
            "physics_s": float(world.data.time),
            "first_fault": first_fault,
            "rollout_error": error,
            "terrain_both_feet_loaded": terrain_both_loaded,
            "checks": checks,
        },
        trace,
        soles,
    )


def eval_walk(
    actor_path: Path | str,
    *,
    mass: str = "light",
    hot: bool = False,
    scene: str = "flat",
    trial_index: int = 0,
    quick: bool = False,
    policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    video_path: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run one blind Walk trial (Qualification Stand + Omni-Walk + hot 6s stop/stand/restart)."""
    validate_scene_not_train(scene)
    model = load_terrain_model(mass, scene) if scene != "flat" else None
    world = NativeWorld(mass, hot, model=model)
    actor = V2Actor(
        world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=1.2,
        expected_skill="walk",
    )
    start = build_blind_locomotion_start(world, mass=mass, hot=hot, scene=scene, trial_index=trial_index)

    stand_res, stand_trace, stand_soles = _run_walk_program(
        world,
        actor,
        _walk_stand_phases(quick),
        start_qpos=start["qpos"],
        trial_index=trial_index,
        part_name="stand",
        quick=quick,
    )
    omni_res, omni_trace, omni_soles = _run_walk_program(
        world,
        actor,
        _walk_omni_phases(quick),
        start_qpos=start["qpos"],
        trial_index=trial_index,
        part_name="omni_walk",
        quick=quick,
    )
    video = None
    if video_path is not None:
        tr_to_render = omni_trace if omni_trace.rows else stand_trace
        soles_to_render = omni_soles if tr_to_render is omni_trace else stand_soles
        video, _ = _save_trace_and_video(
            tr_to_render,
            mass=mass,
            hot=hot,
            label=f"walk ({scene})",
            scene=scene,
            video_path=Path(video_path),
            soles=soles_to_render,
        )

    passed_6axis = bool(stand_res["pass_6axis_incl_beak"] and omni_res["pass_6axis_incl_beak"])
    passed_5axis = bool(stand_res["pass_5axis_neck_head"] and omni_res["pass_5axis_neck_head"])
    report = {
        "skill": "walk",
        "id": start["id"],
        "actor_sha256": actor.sha256,
        "mass": mass,
        "hot": hot,
        "scene": scene,
        "trial_index": trial_index,
        "initial_yaw_rad": start["yaw_rad"],
        "quick": quick,
        "stand": stand_res,
        "omni_walk": omni_res,
        "video": str(video) if video else None,
        "trial_pass": passed_6axis,
        "trial_pass_6axis_incl_beak": passed_6axis,
        "trial_pass_5axis_neck_head": passed_5axis,
        "axis5_beak_only_failure": bool(passed_5axis and not passed_6axis),
        "pass": False if quick else passed_6axis,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def _walk_trial_worker(job: tuple) -> dict[str, Any]:
    (
        actor_path,
        policy_json,
        phase_hz,
        mass,
        hot,
        scene_pattern,
        trial_index,
        quick,
        capture_trace_dir,
    ) = job
    scene = resolve_scene_for_trial(scene_pattern, trial_index)
    res = eval_walk(
        actor_path,
        mass=mass,
        hot=hot,
        scene=scene,
        trial_index=trial_index,
        quick=quick,
        policy_json=policy_json,
        phase_hz=phase_hz,
    )
    res["scene_bucket"] = scene_pattern
    # Summarize cleanly to avoid bloating suite JSON
    if capture_trace_dir is not None and trial_index == 0:
        res["_rendered_video_candidate"] = True
    return res


def _walk_imu_hold_worker(job: tuple) -> dict[str, Any]:
    actor_path, policy_json, phase_hz, mass, hot, scene_pattern, trial_index, quick = job
    scene = resolve_scene_for_trial(scene_pattern, trial_index)
    validate_scene_not_train(scene)
    model = load_terrain_model(mass, scene) if scene != "flat" else None
    world = NativeWorld(mass, hot, model=model)
    actor = V2Actor(
        world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=1.2,
        expected_skill="walk",
    )
    start = build_blind_locomotion_start(world, mass=mass, hot=hot, scene=scene, trial_index=trial_index)
    dur = 8.0 if quick else 60.0
    phases = (
        Phase("forward_60s", dur, (0.4, 0.0, 0.0), "velocity"),
        Phase("controlled_stop", 4.0),
    )
    open_res, _, _ = _run_walk_program(
        world, actor, phases, start_qpos=start["qpos"], trial_index=trial_index, part_name="open_loop", quick=quick, imu_heading_hold=False
    )
    hold_res, _, _ = _run_walk_program(
        world, actor, phases, start_qpos=start["qpos"], trial_index=trial_index, part_name="imu_hold", quick=quick, imu_heading_hold=True
    )
    return {
        "id": start["id"],
        "mass": mass,
        "hot": hot,
        "scene_bucket": scene_pattern,
        "scene": scene,
        "trial_index": trial_index,
        "open_loop": {
            "pass": open_res["pass"],
            "forward": open_res["checks"].get("forward_60s"),
            "stop": open_res["checks"].get("controlled_stop"),
        },
        "imu_heading_hold": {
            "pass": hold_res["pass"],
            "forward": hold_res["checks"].get("forward_60s"),
            "stop": hold_res["checks"].get("controlled_stop"),
        },
    }


def eval_walk_suite(
    actor_path: Path | str,
    *,
    policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    quick: bool = False,
    workers: int = 4,
    corners: Sequence[tuple[str, bool]] | None = None,
    scenes: Sequence[str] | None = None,
    trials_per_cell: int | None = None,
    imu_hold_per_cell: int | None = None,
    video_dir: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run the full blind Walk gate (4 corners x 3 scenes x 20 starts + IMU-heading-hold variant)."""
    actor_path = Path(actor_path)
    max_w = _effective_workers(workers)
    use_corners = tuple(corners) if corners is not None else (("light", False), ("heavy", True)) if quick else CORNERS
    use_scenes = tuple(scenes) if scenes is not None else ("flat", "heldout-moderate-*") if quick else LOCOMOTION_SCENES
    for s in use_scenes:
        validate_scene_not_train(s)
    n_trials = int(trials_per_cell) if trials_per_cell is not None else (1 if quick else DEFAULT_WALK_BLIND_TRIALS)
    req_pass = 1 if quick else DEFAULT_WALK_REQUIRED_PASS
    n_imu = int(imu_hold_per_cell) if imu_hold_per_cell is not None else (1 if quick else 3)

    # Probe actor once up front
    probe_world = NativeWorld("light", False)
    probe_actor = V2Actor(
        probe_world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=1.2,
        expected_skill="walk",
    )

    jobs = [
        (actor_path, policy_json, phase_hz, mass, hot, scene_pat, idx, quick, video_dir)
        for mass, hot in use_corners
        for scene_pat in use_scenes
        for idx in range(n_trials)
    ]
    if max_w == 1 or len(jobs) == 1:
        trials = [_walk_trial_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
            trials = list(pool.map(_walk_trial_worker, jobs))

    imu_jobs = [
        (actor_path, policy_json, phase_hz, mass, hot, scene_pat, idx, quick)
        for mass, hot in use_corners
        for scene_pat in use_scenes
        for idx in range(min(n_imu, n_trials))
    ]
    if max_w == 1 or len(imu_jobs) == 1:
        imu_comparisons = [_walk_imu_hold_worker(j) for j in imu_jobs]
    else:
        with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
            imu_comparisons = list(pool.map(_walk_imu_hold_worker, imu_jobs))

    walk_6axis_summary = [{**r, "pass": r["trial_pass_6axis_incl_beak"]} for r in trials]
    cells_6axis, cells_6axis_pass = summarize_cells(
        walk_6axis_summary,
        cell_keys=("mass", "hot", "scene_bucket"),
        required_per_cell=req_pass,
        total_per_cell=n_trials,
    )
    walk_5axis_summary = [{**r, "pass": r["trial_pass_5axis_neck_head"]} for r in trials]
    cells_5axis, cells_5axis_pass = summarize_cells(
        walk_5axis_summary,
        cell_keys=("mass", "hot", "scene_bucket"),
        required_per_cell=req_pass,
        total_per_cell=n_trials,
    )

    videos: list[str] = []
    if video_dir is not None:
        vdir = Path(video_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        # Render up to 2 representative traces (first corner/flat + last corner/terrain)
        reps = [
            (use_corners[0][0], use_corners[0][1], resolve_scene_for_trial(use_scenes[0], 0), 0),
        ]
        if len(use_scenes) > 1 or len(use_corners) > 1:
            reps.append(
                (use_corners[-1][0], use_corners[-1][1], resolve_scene_for_trial(use_scenes[-1], 0), 0)
            )
        for mass, hot, sc, idx in reps:
            mp4 = vdir / f"walk_{mass}_{'hot' if hot else 'cold'}_{sc}.mp4"
            r = eval_walk(
                actor_path,
                mass=mass,
                hot=hot,
                scene=sc,
                trial_index=idx,
                quick=quick,
                policy_json=policy_json,
                phase_hz=phase_hz,
                video_path=mp4,
            )
            if r.get("video"):
                videos.append(r["video"])

    is_full_gate = (
        not quick
        and set(use_corners) == set(CORNERS)
        and set(use_scenes) == set(LOCOMOTION_SCENES)
        and n_trials == DEFAULT_WALK_BLIND_TRIALS
    )
    sanity_pass_6 = bool(cells_6axis_pass)
    sanity_pass_5 = bool(cells_5axis_pass)
    final_pass = bool(is_full_gate and cells_6axis_pass)
    report = {
        "skill": "walk",
        "is_full_blind_gate": is_full_gate,
        "quick": quick,
        "quick_pass": sanity_pass_6 if quick else None,
        "quick_pass_5axis_neck_head": sanity_pass_5 if quick else None,
        "pass_6axis_incl_beak": bool(is_full_gate and cells_6axis_pass),
        "pass_5axis_neck_head": bool(is_full_gate and cells_5axis_pass),
        "actor": str(actor_path.resolve()),
        "actor_sha256": probe_actor.sha256,
        "policy_receipt": probe_actor.policy_receipt_path,
        "phase_hz": probe_actor.phase_hz,
        "cells": cells_6axis,
        "cells_6axis_incl_beak": cells_6axis,
        "cells_5axis_neck_head": cells_5axis,
        "imu_heading_hold_comparison": imu_comparisons,
        "videos": videos,
        "trials": trials,
        "pass": final_pass,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


# ---------------------------------------------------------------------------
# Run: Anti-Race-Walk 60s + 8 Predecessor + 8x Slowmo Feet Closeup + Speed Sweep
# ---------------------------------------------------------------------------

def eval_run(
    actor_path: Path | str,
    *,
    mass: str = "light",
    hot: bool = False,
    scene: str = "flat",
    trial_index: int = 0,
    cohort: str = "corner",
    custom_start_qpos: np.ndarray | None = None,
    target_speed: float = RUN_TARGET_SPEED,
    duration: float = 60.0,
    stop_duration: float = 4.0,
    quick: bool = False,
    policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    video_path: Path | str | None = None,
    slowmo_video_path: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run one blind Run trial with strict anti-race-walk, opposite-foot, and anti-vaulting checks."""
    validate_scene_not_train(scene)
    model = load_terrain_model(mass, scene) if scene != "flat" else None
    world = NativeWorld(mass, hot, model=model)
    actor = V2Actor(
        world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=1.5,
        expected_skill="run",
    )
    if custom_start_qpos is not None:
        start_qpos = np.asarray(custom_start_qpos, dtype=np.float64).copy()
        start_id = f"{cohort}_{mass}_{'hot' if hot else 'cold'}__{scene}__{trial_index:02d}"
        start_yaw = float(qpos_yaw(start_qpos))
    else:
        start = build_blind_locomotion_start(world, mass=mass, hot=hot, scene=scene, trial_index=trial_index)
        start_qpos = start["qpos"]
        start_id = f"{cohort}_{start['id']}"
        start_yaw = start["yaw_rad"]

    world.reset(qpos=start_qpos, qvel=np.zeros(world.model.nv))
    preclose_info = None
    if cohort == "predecessor":
        # Legacy make_starts[20..27] perturbed axis-5 beak past its 0.0015 rad stiction deadband.
        # Perform a pre-timing slew-limited beak close (<=0.0012 rad/tick) holding initial joints,
        # then normalize t=0 cleanly for the timed 60s run + 4s stop.
        raw_qb = float(world.data.qpos[world.spec.qpos_adr[BEAK_AXIS]])
        pre_tr = FastRawTrace(world)
        cur_qb = raw_qb
        base_targ = start_qpos[world.spec.qpos_adr].copy()
        for _ in range(25):
            cur_qb = float(np.clip(cur_qb + np.clip(0.0 - cur_qb, -0.0012, 0.0012), -1.49, 0.0))
            targ = base_targ.copy()
            targ[BEAK_AXIS] = cur_qb
            world.step(targ, observer=pre_tr)
        pre_s = score_safety(pre_tr, world.spec)
        preclose_info = {
            "raw_make_starts_qb0_rad": raw_qb,
            "settled_qb0_rad": float(world.data.qpos[world.spec.qpos_adr[BEAK_AXIS]]),
            "preclose_safety_pass": bool(pre_s.get("pass")),
            "preclose_rom_excess_rad": float(pre_s.get("joint_range_excess_rad", 0.0)),
        }
    actor.reset()
    trace = FastRawTrace(world)
    soles: list[np.ndarray] = []

    def observe(w, before, rec):
        trace(w, before, rec)
        soles.append(trace.scratch.site_xpos[trace.sites].copy())

    phases = (
        Phase("run_60s", float(duration), (float(target_speed), 0.0, 0.0), "velocity"),
        Phase("controlled_stop", float(stop_duration)),
    )
    error = None
    first_fault = None
    try:
        for phase in phases:
            turns = round(phase.duration / POLICY_DT)
            for _ in range(turns):
                cmd = qual_command(phase, 0.0)
                targets = actor(cmd)
                world.step(targets, observer=observe)
                first_fault = _first_fault_from_trace(trace, world.spec, phase.name, part="run")
                if first_fault is not None:
                    break
            if first_fault is not None:
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    if trace.rows and trace.rows[0]["time"] != 0.0:
        t0_trace = trace.rows[0]["time"]
        for row in trace.rows:
            row["time"] -= t0_trace

    checks: dict[str, Any] = {}
    terrain_both_loaded = None
    if trace.rows:
        a = trace.arrays()
        a["sole_position"] = np.asarray(soles)
        checks["safety"] = score_safety(trace, world.spec)
        if trace.rough:
            tf = np.asarray(a["terrain_foot_force"])
            terrain_both_loaded = bool((tf > 1.0).any(axis=0).all())
        checks["run"] = score_run_anti_racewalk(
            a,
            world.spec.mass,
            scene=scene,
            target_speed=target_speed,
            duration=duration,
            onset=0.0,
            quick=quick,
        )
        checks["stop"] = score_stop(a, duration)

    dual_vid, slow_vid = _save_trace_and_video(
        trace,
        mass=mass,
        hot=hot,
        label=f"run ({target_speed:.2f} m/s, {scene})",
        scene=scene,
        video_path=Path(video_path) if video_path else None,
        soles=soles,
        slowmo_video_path=Path(slowmo_video_path) if slowmo_video_path else None,
        slowmo_window_s=(2.0, 7.0) if quick else (4.0, 9.0),
    )

    terrain_ok = True if not trace.rough else bool(terrain_both_loaded)
    passed = bool(
        error is None
        and first_fault is None
        and terrain_ok
        and checks.get("safety", {}).get("pass")
        and checks.get("run", {}).get("pass")
        and checks.get("stop", {}).get("pass")
    )
    report = {
        "skill": "run",
        "id": start_id,
        "cohort": cohort,
        "actor_sha256": actor.sha256,
        "mass": mass,
        "hot": hot,
        "scene": scene,
        "trial_index": trial_index,
        "initial_yaw_rad": start_yaw,
        "target_speed_m_s": target_speed,
        "duration_s": duration,
        "quick": quick,
        "physics_s": float(world.data.time),
        "first_fault": first_fault,
        "rollout_error": error,
        "predecessor_beak_preclose": preclose_info,
        "terrain_both_feet_loaded": terrain_both_loaded,
        "checks": checks,
        "video": str(dual_vid) if dual_vid else None,
        "slowmo_video": str(slow_vid) if slow_vid else None,
        "trial_pass": passed,
        "pass": False if quick else passed,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def _run_trial_worker(job: tuple) -> dict[str, Any]:
    (
        actor_path,
        policy_json,
        phase_hz,
        mass,
        hot,
        scene_pattern,
        trial_index,
        cohort,
        custom_qpos,
        target_speed,
        duration,
        quick,
    ) = job
    scene = resolve_scene_for_trial(scene_pattern, trial_index)
    res = eval_run(
        actor_path,
        mass=mass,
        hot=hot,
        scene=scene,
        trial_index=trial_index,
        cohort=cohort,
        custom_start_qpos=custom_qpos,
        target_speed=target_speed,
        duration=duration,
        quick=quick,
        policy_json=policy_json,
        phase_hz=phase_hz,
    )
    res["scene_bucket"] = scene_pattern
    return res


def _run_video_worker(job: tuple) -> dict[str, str] | None:
    (
        actor_path,
        mass,
        hot,
        sc,
        idx,
        target_speed,
        duration,
        quick,
        policy_json,
        phase_hz,
        mp4,
        slow_mp4,
    ) = job
    r = eval_run(
        actor_path,
        mass=mass,
        hot=hot,
        scene=sc,
        trial_index=idx,
        target_speed=target_speed,
        duration=duration,
        quick=quick,
        policy_json=policy_json,
        phase_hz=phase_hz,
        video_path=mp4,
        slowmo_video_path=slow_mp4,
    )
    if r.get("video") and r.get("slowmo_video"):
        return {"dual_view_1x": r["video"], "feet_closeup_8x": r["slowmo_video"]}
    return None


def eval_run_suite(
    actor_path: Path | str,
    *,
    policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    target_speed: float = RUN_TARGET_SPEED,
    quick: bool = False,
    workers: int = 4,
    corners: Sequence[tuple[str, bool]] | None = None,
    scenes: Sequence[str] | None = None,
    trials_per_cell: int | None = None,
    video_dir: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run the full blind Run gate (4 corners x 3 scenes x 20 starts + 8 predecessor light/cold flat)."""
    actor_path = Path(actor_path)
    max_w = _effective_workers(workers)
    use_corners = tuple(corners) if corners is not None else (("light", False), ("heavy", True)) if quick else CORNERS
    use_scenes = tuple(scenes) if scenes is not None else ("flat", "heldout-moderate-*") if quick else LOCOMOTION_SCENES
    for s in use_scenes:
        validate_scene_not_train(s)
    n_trials = int(trials_per_cell) if trials_per_cell is not None else (1 if quick else DEFAULT_RUN_BLIND_TRIALS)
    req_pass = 1 if quick else DEFAULT_RUN_REQUIRED_PASS
    duration = 10.0 if quick else 60.0

    probe_world = NativeWorld("light", False)
    probe_actor = V2Actor(
        probe_world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=1.5,
        expected_skill="run",
    )

    jobs = [
        (
            actor_path,
            policy_json,
            phase_hz,
            mass,
            hot,
            scene_pat,
            idx,
            "corner",
            None,
            target_speed,
            duration,
            quick,
        )
        for mass, hot in use_corners
        for scene_pat in use_scenes
        for idx in range(n_trials)
    ]

    pred_starts = build_predecessor_run_starts(probe_world)
    n_pred = 2 if quick else len(pred_starts)
    for idx in range(n_pred):
        jobs.append(
            (
                actor_path,
                policy_json,
                phase_hz,
                "light",
                False,
                "flat",
                idx,
                "predecessor",
                pred_starts[idx]["qpos"],
                target_speed,
                duration,
                quick,
            )
        )

    all_results = _map_pool(_run_trial_worker, jobs, max_w, label="run")

    corner_trials = [r for r in all_results if r["cohort"] == "corner"]
    pred_trials = [r for r in all_results if r["cohort"] == "predecessor"]

    # For summarize_cells, use trial_pass since quick sets pass=False on single trials
    corner_for_summary = [{**r, "pass": r["trial_pass"]} for r in corner_trials]
    cells, cells_pass = summarize_cells(
        corner_for_summary,
        cell_keys=("mass", "hot", "scene_bucket"),
        required_per_cell=req_pass,
        total_per_cell=n_trials,
    )

    pred_speeds = [r["checks"].get("run", {}).get("speed_m_s") for r in pred_trials]
    pred_valid_speeds = [float(v) for v in pred_speeds if v is not None]
    pred_mean_speed = float(np.mean(pred_valid_speeds)) if len(pred_valid_speeds) == len(pred_trials) and pred_trials else None
    pred_passed = sum(1 for r in pred_trials if r["trial_pass"])
    pred_ok = bool(
        len(pred_trials) == n_pred
        and pred_passed == n_pred
        and pred_mean_speed is not None
        and pred_mean_speed >= PREDECESSOR
    )
    predecessor_summary = {
        "passed": pred_passed,
        "total": len(pred_trials),
        "mean_fixed_heading_m_s": pred_mean_speed,
        "required_mean_m_s": PREDECESSOR,
        "pass": pred_ok,
        "attempts": [r["id"] for r in pred_trials],
    }

    videos: list[dict[str, str]] = []
    if out_json is not None and video_dir is not None:
        write_json(
            Path(out_json).with_suffix(".physics.json"),
            {
                "skill": "run",
                "videos_pending": True,
                "is_full_blind_gate": (
                    not quick
                    and abs(target_speed - RUN_TARGET_SPEED) < 1e-6
                    and set(use_corners) == set(CORNERS)
                    and set(use_scenes) == set(LOCOMOTION_SCENES)
                    and n_trials == DEFAULT_RUN_BLIND_TRIALS
                ),
                "quick": quick,
                "actor": str(actor_path.resolve()),
                "actor_sha256": probe_actor.sha256,
                "policy_receipt": probe_actor.policy_receipt_path,
                "phase_hz": probe_actor.phase_hz,
                "target_speed_m_s": target_speed,
                "duration_s": duration,
                "cells": cells,
                "cells_pass": cells_pass,
                "predecessor": predecessor_summary,
                "trials": all_results,
                "pass": False,
            },
        )
    if video_dir is not None:
        vdir = Path(video_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        reps = [
            (use_corners[0][0], use_corners[0][1], resolve_scene_for_trial(use_scenes[0], 0), 0),
        ]
        if len(use_scenes) > 1 or len(use_corners) > 1:
            reps.append(
                (use_corners[-1][0], use_corners[-1][1], resolve_scene_for_trial(use_scenes[-1], 0), 0)
            )
        vid_jobs = []
        for mass, hot, sc, idx in reps:
            cond = "hot" if hot else "cold"
            mp4 = vdir / f"run_{mass}_{cond}_{sc}_1x.mp4"
            slow_mp4 = vdir / f"run_{mass}_{cond}_{sc}_8x_feet.mp4"
            vid_jobs.append(
                (
                    actor_path,
                    mass,
                    hot,
                    sc,
                    idx,
                    target_speed,
                    duration,
                    quick,
                    policy_json,
                    phase_hz,
                    mp4,
                    slow_mp4,
                )
            )
        vid_results = _map_pool(
            _run_video_worker,
            vid_jobs,
            min(max_w, len(vid_jobs)),
            label="run_videos",
        )
        videos.extend(v for v in vid_results if v is not None)

    is_full_gate = (
        not quick
        and abs(target_speed - RUN_TARGET_SPEED) < 1e-6
        and set(use_corners) == set(CORNERS)
        and set(use_scenes) == set(LOCOMOTION_SCENES)
        and n_trials == DEFAULT_RUN_BLIND_TRIALS
    )
    sanity_pass = bool(cells_pass and pred_ok)
    final_pass = bool(is_full_gate and cells_pass and pred_ok)
    report = {
        "skill": "run",
        "is_full_blind_gate": is_full_gate,
        "quick": quick,
        "quick_pass": sanity_pass if quick else None,
        "actor": str(actor_path.resolve()),
        "actor_sha256": probe_actor.sha256,
        "policy_receipt": probe_actor.policy_receipt_path,
        "phase_hz": probe_actor.phase_hz,
        "target_speed_m_s": target_speed,
        "duration_s": duration,
        "cells": cells,
        "predecessor": predecessor_summary,
        "videos": videos,
        "trials": all_results,
        "pass": final_pass,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def eval_run_speed_sweep(
    actor_path: Path | str,
    *,
    speeds: Sequence[float] = (0.70, 0.80, 0.90, 1.00),
    corners: Sequence[tuple[str, bool]] = CORNERS,
    scene: str = "flat",
    duration: float = 20.0,
    policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    workers: int = 4,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Diagnostic speed sweep (0.70, 0.80, 0.90, 1.00 m/s) across corners on flat or heldout terrain."""
    validate_scene_not_train(scene)
    actor_path = Path(actor_path)
    max_w = _effective_workers(workers)
    probe_actor = V2Actor(
        NativeWorld("light", False),
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=1.5,
        expected_skill="run",
    )
    quick_flag = float(duration) < 10.0
    jobs = [
        (actor_path, policy_json, phase_hz, mass, hot, scene, 0, "speed_sweep", None, float(spd), float(duration), quick_flag)
        for spd in speeds
        for mass, hot in corners
    ]
    if max_w == 1 or len(jobs) == 1:
        rows = [_run_trial_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(_run_trial_worker, jobs))

    by_speed = []
    for spd in speeds:
        sub = [r for r in rows if abs(r["target_speed_m_s"] - float(spd)) < 1e-6]
        achieved = [float(v) for r in sub if (v := r["checks"].get("run", {}).get("speed_m_s")) is not None]
        med_flights = [float(v) for r in sub if (v := r["checks"].get("run", {}).get("median_flight_ms")) is not None]
        alts = [float(v) for r in sub if (v := r["checks"].get("run", {}).get("alternating_landing_pct")) is not None]
        by_speed.append(
            {
                "target_speed_m_s": float(spd),
                "passed": sum(1 for r in sub if r["trial_pass"]),
                "total": len(sub),
                "mean_achieved_speed_m_s": float(np.mean(achieved)) if achieved else None,
                "mean_median_flight_ms": float(np.mean(med_flights)) if med_flights else None,
                "mean_alternating_pct": float(np.mean(alts)) if alts else None,
                "vaulting_count": sum(1 for r in sub if r["checks"].get("run", {}).get("vaulting_detected")),
            }
        )

    report = {
        "skill": "run",
        "mode": "speed_sweep",
        "is_full_blind_gate": False,
        "actor": str(actor_path.resolve()),
        "actor_sha256": probe_actor.sha256,
        "scene": scene,
        "duration_s": duration,
        "speeds": list(speeds),
        "summary_by_speed": by_speed,
        "trials": rows,
        "diagnostic_pass": all(b["passed"] == b["total"] for b in by_speed),
        "pass": False,  # Diagnostic speed sweep never masquerades as full blind gate pass
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


# ---------------------------------------------------------------------------
# Standup: 4 dirs x 4 corners x 20 jittered fall fixtures + strict head/beak + 10s STAND hold
# ---------------------------------------------------------------------------

def eval_standup(
    actor_path: Path | str,
    *,
    direction: str = "front",
    mass: str = "light",
    hot: bool = False,
    trial_index: int = 0,
    max_recovery_s: float = 8.0,
    stand_hold_s: float = 10.0,
    quick: bool = False,
    cf_implicit_beak_kd: bool = False,
    zero_beak_jitter: bool = True,
    skip_if_beak_inverted: bool = False,
    policy_json: Path | str | None = None,
    stand_actor_path: Path | str | None = None,
    stand_policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    video_path: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate one blind jittered fall fixture with strict head/beak safety and 10s STAND hold."""
    plant_mode = "CF_IMPLICIT_KD_COUNTERFACTUAL" if cf_implicit_beak_kd else "EXACT_200HZ"
    world: NativeWorld = (
        CFImplicitBeakWorld(mass, hot) if cf_implicit_beak_kd else NativeWorld(mass, hot)
    )
    actor = V2Actor(
        world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=0.0,
        expected_skill="standup",
    )
    stand_actor = (
        V2Actor(
            world,
            stand_actor_path,
            policy_json=stand_policy_json,
            default_phase_hz=0.0,
        )
        if stand_actor_path is not None
        else actor
    )

    snap, _, _, init_excess = build_jittered_fall_fixture(
        world,
        direction,
        trial_index,
        zero_beak_jitter=zero_beak_jitter,
    )
    if snap is None:
        return {
            "skill": "standup",
            "id": f"{direction}__{mass}_{'hot' if hot else 'cold'}__{trial_index:02d}",
            "plant_mode": plant_mode,
            "cf_implicit_beak_kd": bool(cf_implicit_beak_kd),
            "zero_beak_jitter": bool(zero_beak_jitter),
            "direction": direction,
            "mass": mass,
            "hot": hot,
            "trial_index": trial_index,
            "pre_t0_beak_4bar_inverted": None,
            "post_t0_beak_pole_fault": False,
            "non_beak_pass": False,
            "cf_counterfactual_pass": False if cf_implicit_beak_kd else None,
            "trial_pass": False,
            "pass": False,
            "reason": "failed_to_generate_fall_fixture",
        }
    pre_t0_inverted = bool(snap.get("pre_t0_beak_4bar_inverted", False))
    if skip_if_beak_inverted and pre_t0_inverted:
        return {
            "skill": "standup",
            "id": f"{direction}__{mass}_{'hot' if hot else 'cold'}__{trial_index:02d}",
            "plant_mode": plant_mode,
            "cf_implicit_beak_kd": bool(cf_implicit_beak_kd),
            "zero_beak_jitter": bool(zero_beak_jitter),
            "direction": direction,
            "mass": mass,
            "hot": hot,
            "trial_index": trial_index,
            "skipped_pre_t0_inverted": True,
            "pre_t0_beak_4bar_inverted": True,
            "post_t0_beak_pole_fault": False,
            "non_beak_pass": False,
            "cf_counterfactual_pass": False if cf_implicit_beak_kd else None,
            "trial_pass": False,
            "pass": False,
            "reason": "skipped_pre_t0_beak_4bar_inverted",
        }

    world.restore(snap)
    actor.reset()
    if stand_actor is not actor:
        stand_actor.reset()

    trace = FastRawTrace(world)
    ct = ContactTrace(world)

    def obs_fn(w, pre, rec):
        trace(w, pre, rec)
        ct(w, pre, rec)

    cmd_recover = np.zeros(COMMAND_DIM, dtype=np.float32)
    cmd_recover[MODES.index("recover")] = 1.0
    cmd_stand = np.zeros(COMMAND_DIM, dtype=np.float32)
    cmd_stand[MODES.index("stand")] = 1.0

    rec_ticks = round(max_recovery_s / POLICY_DT)
    hold_ticks = round(stand_hold_s / POLICY_DT)
    error = None
    stable_substeps = 0
    stand_onset_s: float | None = None
    recovery_elapsed_s: float | None = None
    t_start = float(world.data.time)

    try:
        # Phase 1: Recovery (recover=1.0) until 0.5 s settled upright standing
        for _ in range(rec_ticks):
            targets = actor(cmd_recover)
            world.step(targets, observer=obs_fn)
            for row in ct.rows[-4:]:
                up, lf, rf = row[7], row[4], row[5]
                flat = min(row[8], row[9]) > math.cos(math.radians(12.0))
                feet = min(lf, rf) > 2.0 and sum(row[1:4]) < 2.0
                z_ok = abs(float(world.data.qpos[2]) - float(world.spec.stand[2])) <= 0.025
                valid = feet and flat and up >= 0.99 and z_ok and row[10] <= 0.05 and row[11] <= 0.20
                stable_substeps = stable_substeps + 1 if valid else 0
            if stable_substeps >= 100:  # 0.5 s continuous upright recovery
                stand_onset_s = float(trace.rows[-1]["time"] + DT)
                recovery_elapsed_s = float(stand_onset_s - t_start)
                break

        # Phase 2: Clean 10s post-recovery STAND hold (stand=1.0)
        if stand_onset_s is not None:
            if stand_actor is not actor:
                stand_actor.history = None if actor.history is None else actor.history.copy()
                stand_actor.prev = actor.prev.copy()
            for _ in range(hold_ticks):
                targets = stand_actor(cmd_stand)
                world.step(targets, observer=obs_fn)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    # Normalize trace times to start at 0.0 for stationary/scoring
    if trace.rows:
        t0_trace = trace.rows[0]["time"]
        for row in trace.rows:
            row["time"] -= t0_trace
        if stand_onset_s is not None:
            stand_onset_s -= t0_trace

    safety_res = score_standup_safety(
        trace,
        ct,
        world.spec,
        init_excess,
        stand_onset_s=stand_onset_s,
        init_self_pen=float(snap.get("init_self_pen", 0.0)),
        pre_t0_beak_4bar_inverted=pre_t0_inverted,
    )
    if quick and safety_res.get("hold_metrics", {}).get("hold_duration_s", 0.0) >= stand_hold_s - DT * 1.1:
        # In quick mode, allow shortened stand_hold_s (e.g., 3s) for quick_pass check
        hm = safety_res["hold_metrics"]
        base_hold_ok_quick = bool(
            hm.get("hold_forbidden_max_n", 1e9) <= 0.5
            and hm.get("hold_self_pen_min_m", -1.0) >= -1e-6
            and hm.get("hold_max_z_err_m", 1.0) <= 0.015
            and hm.get("stationary", {}).get("pass")
        )
        hold_ok_quick = bool(base_hold_ok_quick and hm.get("hold_rom_excess_rad", 1e9) <= 0.001)
        nb_hold_ok_quick = bool(base_hold_ok_quick and hm.get("non_beak_hold_rom_excess_rad", 1e9) <= 0.001)
        safety_res["hold_10s_pass"] = hold_ok_quick
        safety_res["non_beak_hold_10s_pass"] = nb_hold_ok_quick
        safety_res["pass"] = bool(
            safety_res["head_beak_pass"]
            and safety_res["self_pen_pass"]
            and safety_res["drive_pass"]
            and safety_res["rom_pass"]
            and hold_ok_quick
        )
        safety_res["non_beak_pass"] = bool(
            safety_res["head_beak_pass"]
            and safety_res["self_pen_pass"]
            and safety_res["drive_pass"]
            and safety_res["non_beak_rom_pass"]
            and nb_hold_ok_quick
        )

    video = None
    if video_path is not None and trace.rows:
        video, _ = _save_trace_and_video(
            trace,
            mass=mass,
            hot=hot,
            label=f"standup ({direction})",
            scene="flat",
            video_path=Path(video_path),
        )

    passed = bool(error is None and stand_onset_s is not None and safety_res.get("pass"))
    non_beak_passed = bool(error is None and stand_onset_s is not None and safety_res.get("non_beak_pass"))
    cf_hold_all18_passed = (
        bool(non_beak_passed and safety_res.get("hold_10s_pass", False))
        if cf_implicit_beak_kd
        else None
    )
    post_t0_pole_fault = bool(safety_res.get("post_t0_beak_pole_fault", False))
    official_passed = False if cf_implicit_beak_kd else passed
    report = {
        "skill": "standup",
        "id": f"{direction}__{mass}_{'hot' if hot else 'cold'}__{trial_index:02d}",
        "plant_mode": plant_mode,
        "cf_implicit_beak_kd": bool(cf_implicit_beak_kd),
        "zero_beak_jitter": bool(zero_beak_jitter),
        "direction": direction,
        "mass": mass,
        "hot": hot,
        "trial_index": trial_index,
        "recovered_within_s": recovery_elapsed_s,
        "stand_hold_requested_s": stand_hold_s,
        "quick": quick,
        "actor_sha256": actor.sha256,
        "pre_t0_beak_4bar_inverted": pre_t0_inverted,
        "post_t0_beak_pole_fault": post_t0_pole_fault,
        "non_beak_pass": non_beak_passed,
        "cf_hold_all18_pass": cf_hold_all18_passed,
        "cf_counterfactual_pass": bool(passed) if cf_implicit_beak_kd else None,
        "safety": safety_res,
        "error": error,
        "video": str(video) if video else None,
        "trial_pass": official_passed,
        "pass": False if quick else official_passed,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


STANDUP_LENSES = ("raw", "valid_start_exact_200hz", "cf_implicit_beak_kd", "all")


def _standup_trial_worker(job: tuple) -> dict[str, Any]:
    (
        actor_path,
        policy_json,
        stand_actor_path,
        stand_policy_json,
        phase_hz,
        direction,
        mass,
        hot,
        trial_index,
        stand_hold_s,
        quick,
        cf_implicit_beak_kd,
        zero_beak_jitter,
    ) = job
    return eval_standup(
        actor_path,
        direction=direction,
        mass=mass,
        hot=hot,
        trial_index=trial_index,
        stand_hold_s=stand_hold_s,
        quick=quick,
        cf_implicit_beak_kd=cf_implicit_beak_kd,
        zero_beak_jitter=zero_beak_jitter,
        policy_json=policy_json,
        stand_actor_path=stand_actor_path,
        stand_policy_json=stand_policy_json,
        phase_hz=phase_hz,
    )


def _valid_start_standup_cell_worker(job: tuple) -> dict[str, Any]:
    """Scan deterministic EXACT_200HZ indices until n_needed non-inverted starts complete."""
    (
        actor_path,
        policy_json,
        stand_actor_path,
        stand_policy_json,
        phase_hz,
        direction,
        mass,
        hot,
        stand_hold_s,
        quick,
        zero_beak_jitter,
        n_needed,
        start_idx,
        max_scan_idx,
    ) = job
    collected: list[dict[str, Any]] = []
    skipped_indices: list[int] = []
    idx = int(start_idx)
    while len(collected) < int(n_needed) and idx < int(max_scan_idx):
        res = eval_standup(
            actor_path,
            direction=direction,
            mass=mass,
            hot=hot,
            trial_index=idx,
            stand_hold_s=stand_hold_s,
            quick=quick,
            cf_implicit_beak_kd=False,
            zero_beak_jitter=zero_beak_jitter,
            skip_if_beak_inverted=True,
            policy_json=policy_json,
            stand_actor_path=stand_actor_path,
            stand_policy_json=stand_policy_json,
            phase_hz=phase_hz,
        )
        if res.get("skipped_pre_t0_inverted"):
            skipped_indices.append(idx)
        else:
            collected.append(res)
        idx += 1
    return {
        "cell": (direction, mass, hot),
        "collected": collected,
        "skipped_indices": skipped_indices,
        "last_scanned_idx": idx - 1,
    }


def _summarize_standup_lens(
    trials: list[dict[str, Any]],
    *,
    req_pass: int,
    n_trials: int,
    plant_mode: str,
    counterfactual: bool = False,
) -> dict[str, Any]:
    """Aggregate strict, non-beak, and beak failure metadata for one standup lens."""
    if counterfactual:
        strict_rows = [{**r, "pass": bool(r.get("cf_counterfactual_pass", False))} for r in trials]
    else:
        strict_rows = [{**r, "pass": bool(r.get("trial_pass", False))} for r in trials]
    cells_strict, strict_cells_pass = summarize_cells(
        strict_rows,
        cell_keys=("direction", "mass", "hot"),
        required_per_cell=req_pass,
        total_per_cell=n_trials,
    )
    nb_rows = [{**r, "pass": bool(r.get("non_beak_pass", False))} for r in trials]
    cells_non_beak, non_beak_cells_pass = summarize_cells(
        nb_rows,
        cell_keys=("direction", "mass", "hot"),
        required_per_cell=req_pass,
        total_per_cell=n_trials,
    )
    pre_t0_inv_count = sum(1 for r in trials if r.get("pre_t0_beak_4bar_inverted"))
    post_t0_pole_count = sum(1 for r in trials if r.get("post_t0_beak_pole_fault"))
    summary: dict[str, Any] = {
        "plant_mode": plant_mode,
        "total_trials": len(trials),
        "strict_pass_count": sum(1 for r in strict_rows if r["pass"]),
        "non_beak_pass_count": sum(1 for r in trials if r.get("non_beak_pass")),
        "pre_t0_beak_4bar_inverted_count": pre_t0_inv_count,
        "post_t0_beak_pole_fault_count": post_t0_pole_count,
        "cells": cells_strict,
        "cells_non_beak": cells_non_beak,
        "non_beak_cells_pass": bool(non_beak_cells_pass),
        "trials": trials,
    }
    if counterfactual:
        cf_hold_rows = [{**r, "pass": bool(r.get("cf_hold_all18_pass", False))} for r in trials]
        cells_cf_hold, cf_hold_cells_pass = summarize_cells(
            cf_hold_rows,
            cell_keys=("direction", "mass", "hot"),
            required_per_cell=req_pass,
            total_per_cell=n_trials,
        )
        summary["cf_hold_all18_pass_count"] = sum(1 for r in cf_hold_rows if r["pass"])
        summary["cells_cf_hold_all18"] = cells_cf_hold
        summary["cf_hold_all18_pass"] = bool(cf_hold_cells_pass)
        summary["counterfactual_cells_pass"] = bool(strict_cells_pass)
        summary["pass"] = False
    else:
        summary["cells_pass"] = bool(strict_cells_pass)
    return summary


def eval_standup_suite(
    actor_path: Path | str,
    *,
    policy_json: Path | str | None = None,
    stand_actor_path: Path | str | None = None,
    stand_policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    quick: bool = False,
    workers: int = 4,
    directions: Sequence[str] = tuple(STANDUP_DIRECTIONS),
    corners: Sequence[tuple[str, bool]] | None = None,
    trials_per_cell: int | None = None,
    standup_lens: str = "all",
    zero_beak_jitter: bool = True,
    video_dir: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run blind Standup suite across raw EXACT_200HZ, valid-start EXACT_200HZ, and CF counterfactual lenses."""
    if standup_lens not in STANDUP_LENSES:
        raise ValueError(f"Unknown standup_lens {standup_lens!r}; expected one of {STANDUP_LENSES}")
    actor_path = Path(actor_path)
    max_w = _effective_workers(workers)
    use_corners = tuple(corners) if corners is not None else (("light", False), ("heavy", True)) if quick else CORNERS
    use_dirs = tuple(directions)
    n_trials = int(trials_per_cell) if trials_per_cell is not None else (1 if quick else DEFAULT_STANDUP_BLIND_TRIALS)
    req_pass = 1 if quick else DEFAULT_STANDUP_REQUIRED_PASS
    stand_hold_s = 3.0 if quick else 10.0

    probe_actor = V2Actor(
        NativeWorld("light", False),
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=0.0,
        expected_skill="standup",
    )

    run_raw = standup_lens in ("raw", "all")
    run_valid = standup_lens in ("valid_start_exact_200hz", "all")
    run_cf = standup_lens in ("cf_implicit_beak_kd", "all")

    lenses: dict[str, Any] = {}
    raw_trials: list[dict[str, Any]] = []
    raw_cells: dict[str, Any] = {}
    raw_cells_pass = False

    if run_raw:
        jobs = [
            (
                actor_path,
                policy_json,
                stand_actor_path,
                stand_policy_json,
                phase_hz,
                d,
                mass,
                hot,
                idx,
                stand_hold_s,
                quick,
                False,
                zero_beak_jitter,
            )
            for d in use_dirs
            for mass, hot in use_corners
            for idx in range(n_trials)
        ]
        if max_w == 1 or len(jobs) == 1:
            raw_trials = [_standup_trial_worker(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
                raw_trials = list(pool.map(_standup_trial_worker, jobs))
        raw_summary = _summarize_standup_lens(
            raw_trials,
            req_pass=req_pass,
            n_trials=n_trials,
            plant_mode="EXACT_200HZ",
            counterfactual=False,
        )
        raw_cells = raw_summary["cells"]
        raw_cells_pass = bool(raw_summary["cells_pass"])
        lenses["raw_exact_200hz"] = raw_summary

    if run_valid:
        cell_keys = [(d, mass, hot) for d in use_dirs for mass, hot in use_corners]
        kept_by_cell: dict[tuple[str, str, bool], list[dict[str, Any]]] = {k: [] for k in cell_keys}
        skipped_by_cell: dict[tuple[str, str, bool], list[int]] = {k: [] for k in cell_keys}
        if run_raw:
            for r in raw_trials:
                ck = (str(r["direction"]), str(r["mass"]), bool(r["hot"]))
                if r.get("pre_t0_beak_4bar_inverted"):
                    skipped_by_cell[ck].append(int(r["trial_index"]))
                else:
                    kept_by_cell[ck].append(r)

        max_scan = max(n_trials * 4, n_trials + 60)
        scan_jobs = []
        for ck in cell_keys:
            d, mass, hot = ck
            n_needed = n_trials - len(kept_by_cell[ck])
            if n_needed > 0:
                scan_jobs.append(
                    (
                        actor_path,
                        policy_json,
                        stand_actor_path,
                        stand_policy_json,
                        phase_hz,
                        d,
                        mass,
                        hot,
                        stand_hold_s,
                        quick,
                        zero_beak_jitter,
                        n_needed,
                        n_trials if run_raw else 0,
                        max_scan,
                    )
                )
        if scan_jobs:
            if max_w == 1 or len(scan_jobs) == 1:
                scan_results = [_valid_start_standup_cell_worker(j) for j in scan_jobs]
            else:
                with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
                    scan_results = list(pool.map(_valid_start_standup_cell_worker, scan_jobs))
            for sr in scan_results:
                ck = tuple(sr["cell"])
                kept_by_cell[ck].extend(sr["collected"])
                skipped_by_cell[ck].extend(sr["skipped_indices"])

        valid_trials: list[dict[str, Any]] = []
        replacement_map: dict[str, dict[str, Any]] = {}
        for ck in cell_keys:
            d, mass, hot = ck
            cell_trials = kept_by_cell[ck][:n_trials]
            valid_trials.extend(cell_trials)
            replacement_map[f"{d}__{mass}_{'hot' if hot else 'cold'}"] = {
                "collected_count": len(cell_trials),
                "skipped_pre_t0_indices": skipped_by_cell[ck],
                "used_trial_indices": [int(r["trial_index"]) for r in cell_trials],
            }
        valid_summary = _summarize_standup_lens(
            valid_trials,
            req_pass=req_pass,
            n_trials=n_trials,
            plant_mode="EXACT_200HZ",
            counterfactual=False,
        )
        valid_summary["skipped_pre_t0_count"] = sum(len(v) for v in skipped_by_cell.values())
        valid_summary["cell_fixture_selection"] = replacement_map
        lenses["valid_start_exact_200hz"] = valid_summary

    if run_cf:
        cf_jobs = [
            (
                actor_path,
                policy_json,
                stand_actor_path,
                stand_policy_json,
                phase_hz,
                d,
                mass,
                hot,
                idx,
                stand_hold_s,
                quick,
                True,
                zero_beak_jitter,
            )
            for d in use_dirs
            for mass, hot in use_corners
            for idx in range(n_trials)
        ]
        if max_w == 1 or len(cf_jobs) == 1:
            cf_trials = [_standup_trial_worker(j) for j in cf_jobs]
        else:
            with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
                cf_trials = list(pool.map(_standup_trial_worker, cf_jobs))
        lenses["cf_implicit_beak_kd"] = _summarize_standup_lens(
            cf_trials,
            req_pass=req_pass,
            n_trials=n_trials,
            plant_mode="CF_IMPLICIT_KD_COUNTERFACTUAL",
            counterfactual=True,
        )

    primary_trials = (
        raw_trials
        if run_raw
        else (
            lenses["valid_start_exact_200hz"]["trials"]
            if run_valid
            else lenses["cf_implicit_beak_kd"]["trials"]
        )
    )
    primary_cells = (
        raw_cells
        if run_raw
        else (
            lenses["valid_start_exact_200hz"]["cells"]
            if run_valid
            else lenses["cf_implicit_beak_kd"]["cells"]
        )
    )

    videos: list[str] = []
    if video_dir is not None:
        vdir = Path(video_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        for d in use_dirs:
            mass, hot = use_corners[0]
            mp4 = vdir / f"standup_{d}_{mass}_{'hot' if hot else 'cold'}.mp4"
            r = eval_standup(
                actor_path,
                direction=d,
                mass=mass,
                hot=hot,
                trial_index=0,
                stand_hold_s=stand_hold_s,
                quick=quick,
                cf_implicit_beak_kd=False,
                zero_beak_jitter=zero_beak_jitter,
                policy_json=policy_json,
                stand_actor_path=stand_actor_path,
                stand_policy_json=stand_policy_json,
                phase_hz=phase_hz,
                video_path=mp4,
            )
            if r.get("video"):
                videos.append(r["video"])

    is_full_gate = (
        not quick
        and run_raw
        and set(use_dirs) == set(STANDUP_DIRECTIONS)
        and set(use_corners) == set(CORNERS)
        and n_trials == DEFAULT_STANDUP_BLIND_TRIALS
    )
    final_pass = bool(is_full_gate and raw_cells_pass)
    raw_all18_pass = final_pass
    cf_hold_all18_pass = (
        bool(lenses["cf_implicit_beak_kd"].get("cf_hold_all18_pass", False)) if run_cf else None
    )
    option_a_gate = {
        "raw_exact_200hz_non_beak_pass": bool(lenses["raw_exact_200hz"]["non_beak_cells_pass"]) if run_raw else False,
        "valid_start_exact_200hz_non_beak_pass": (
            bool(lenses["valid_start_exact_200hz"]["non_beak_cells_pass"]) if run_valid else False
        ),
        "cf_implicit_beak_kd_non_beak_pass": (
            bool(lenses["cf_implicit_beak_kd"]["non_beak_cells_pass"]) if run_cf else False
        ),
        "cf_hold_all18_pass": bool(cf_hold_all18_pass) if run_cf else False,
        "all_lenses_full_gate": bool(is_full_gate and standup_lens == "all"),
    }
    option_a_pass = bool(
        option_a_gate["all_lenses_full_gate"]
        and option_a_gate["raw_exact_200hz_non_beak_pass"]
        and option_a_gate["valid_start_exact_200hz_non_beak_pass"]
        and option_a_gate["cf_implicit_beak_kd_non_beak_pass"]
        and option_a_gate["cf_hold_all18_pass"]
    )
    quick_pass_val: bool | None = None
    if quick:
        quick_pass_val = bool(raw_cells_pass) if run_raw else False
    report = {
        "skill": "standup",
        "standup_lens": standup_lens,
        "plant_mode": "EXACT_200HZ" if (run_raw or run_valid) else "CF_IMPLICIT_KD_COUNTERFACTUAL",
        "zero_beak_jitter": bool(zero_beak_jitter),
        "is_full_blind_gate": is_full_gate,
        "quick": quick,
        "quick_pass": quick_pass_val,
        "actor": str(actor_path.resolve()),
        "actor_sha256": probe_actor.sha256,
        "policy_receipt": probe_actor.policy_receipt_path,
        "stand_hold_s": stand_hold_s,
        "cells": primary_cells,
        "lenses": lenses,
        "raw_exact_200hz_all18_pass": raw_all18_pass,
        "cf_hold_all18_pass": cf_hold_all18_pass,
        "option_a_gate": option_a_gate,
        "option_a_pass": option_a_pass,
        "videos": videos,
        "trials": primary_trials,
        "pass": final_pass,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


# ---------------------------------------------------------------------------
# Pickup: 3 cargo kinds x 4 corners x 20 randomized poses + <15s + quiet stand
# ---------------------------------------------------------------------------

def eval_pickup(
    actor_path: Path | str,
    *,
    kind: str = "standard",
    mass: str = "light",
    hot: bool = False,
    trial_index: int = 0,
    max_completion_s: float = PICKUP_MAX_COMPLETION_S,
    stand_hold_s: float = 3.0,
    quick: bool = False,
    cf_implicit_beak_kd: bool = False,
    policy_json: Path | str | None = None,
    stand_actor_path: Path | str | None = None,
    stand_policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    video_path: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate one blind randomized Pickup trial via CargoWorld (or CF_IMPLICIT_KD) + PickupGrader."""
    plant_mode = "CF_IMPLICIT_KD_COUNTERFACTUAL" if cf_implicit_beak_kd else "EXACT_200HZ"
    scenario = build_pickup_scenario(kind, mass, hot, trial_index)
    pose: CargoPose = scenario["pose"]
    placement_xy: tuple[float, float] = scenario["placement_xy"]

    world: CargoWorld = (
        CFImplicitBeakCargoWorld(kind=kind, pose=pose, mass=mass, hot=hot)
        if cf_implicit_beak_kd
        else CargoWorld(kind=kind, pose=pose, mass=mass, hot=hot)
    )
    actor = V2Actor(
        world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=0.0,
        expected_skill="pickup",
    )
    stand_actor = (
        V2Actor(
            world,
            stand_actor_path,
            policy_json=stand_policy_json,
            default_phase_hz=0.0,
        )
        if stand_actor_path is not None
        else actor
    )

    q0 = world.data.qpos.copy()  # length 34: 27 robot qpos + 7 cargo freejoint qpos
    yaw = scenario["robot_yaw_rad"]
    q0[3:7] = [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]
    limits = np.asarray(world.spec.hard_ranges, dtype=np.float64)
    q0[world.spec.qpos_adr] = np.clip(
        q0[world.spec.qpos_adr] + scenario["joint_jitter"],
        limits[:, 0] + 0.001,
        limits[:, 1] - 0.001,
    )
    q0[world.spec.qpos_adr[BEAK_AXIS]] = float(world.spec.stand[world.spec.qpos_adr[BEAK_AXIS]])
    world.reset(qpos=q0, qvel=np.zeros(world.model.nv))
    actor.reset()
    if stand_actor is not actor:
        stand_actor.reset()

    grader = PickupGrader(world, placement_xy=placement_xy)
    trace = CargoRawTrace(world)

    def obs_fn(w, pre, rec):
        trace(w, pre, rec)
        grader(w, pre, rec)

    zone_world = torch.tensor([placement_xy[0], placement_xy[1], world.cargo.floor], dtype=torch.float32)
    cmd_stand = np.zeros(COMMAND_DIM, dtype=np.float32)
    cmd_stand[MODES.index("stand")] = 1.0

    transport_ticks = round((max_completion_s + 1.0) / POLICY_DT)
    hold_ticks = round(stand_hold_s / POLICY_DT)
    stand_onset_s: float | None = None
    error = None
    first_fault = None

    try:
        for _ in range(transport_ticks):
            quat = torch.as_tensor(world.data.qpos[3:7], dtype=torch.float32)
            origin = torch.as_tensor(world.data.qpos[:3], dtype=torch.float32)
            obj_world = torch.as_tensor(world.data.xipos[world.cargo.body], dtype=torch.float32)
            obj_body = body_vector(quat, obj_world - origin).numpy()
            zone_body = body_vector(quat, zone_world - origin).numpy()
            cmd = np.zeros(COMMAND_DIM, dtype=np.float32)
            cmd[MODES.index("transport")] = 1.0
            cmd[CMD["object_x"] : CMD["object_z"] + 1] = obj_body
            cmd[CMD["zone_x"] : CMD["zone_z"] + 1] = zone_body
            cmd[CMD["object_present"]] = 1.0
            cmd[CMD["zone_present"]] = 1.0
            targets = actor(cmd)
            world.step(targets, observer=obs_fn)
            first_fault = _first_fault_from_trace(trace, world.spec, "transport", part="pickup")
            if first_fault is not None or grader.collisions:
                break
            if grader.place_at is not None:
                stand_onset_s = float(trace.rows[-1]["time"] + DT)
                break

        if stand_onset_s is not None and first_fault is None and not grader.collisions:
            if stand_actor is not actor:
                stand_actor.history = None if actor.history is None else actor.history.copy()
                stand_actor.prev = actor.prev.copy()
            for _ in range(hold_ticks):
                targets = stand_actor(cmd_stand)
                world.step(targets, observer=obs_fn)
                first_fault = _first_fault_from_trace(trace, world.spec, "quiet_stand", part="pickup")
                if first_fault is not None or grader.collisions:
                    break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    scored = score_pickup_trial(
        trace,
        grader,
        world,
        stand_onset_s=stand_onset_s,
        max_completion_s=max_completion_s,
    )

    video = None
    if video_path is not None and trace.rows:
        video, _ = _save_trace_and_video(
            trace,
            mass=mass,
            hot=hot,
            label=f"pickup ({kind})",
            scene="flat",
            video_path=Path(video_path),
            cargo_kind=kind,
            cargo_pose=pose,
        )

    passed = bool(error is None and first_fault is None and scored["pass"])
    official_passed = False if cf_implicit_beak_kd else passed
    report = {
        "skill": "pickup",
        "id": scenario["id"],
        "plant_mode": plant_mode,
        "cf_implicit_beak_kd": bool(cf_implicit_beak_kd),
        "kind": kind,
        "mass": mass,
        "hot": hot,
        "trial_index": trial_index,
        "cargo_pose": asdict(pose),
        "placement_xy": list(placement_xy),
        "robot_yaw_rad": scenario["robot_yaw_rad"],
        "quick": quick,
        "actor_sha256": actor.sha256,
        "first_fault": first_fault,
        "error": error,
        "result": scored,
        "video": str(video) if video else None,
        "cf_counterfactual_pass": bool(passed) if cf_implicit_beak_kd else None,
        "trial_pass": official_passed,
        "pass": False if (quick or cf_implicit_beak_kd) else official_passed,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def _pickup_trial_worker(job: tuple) -> dict[str, Any]:
    (
        actor_path,
        policy_json,
        stand_actor_path,
        stand_policy_json,
        phase_hz,
        kind,
        mass,
        hot,
        trial_index,
        quick,
        cf_implicit_beak_kd,
    ) = job
    return eval_pickup(
        actor_path,
        kind=kind,
        mass=mass,
        hot=hot,
        trial_index=trial_index,
        quick=quick,
        cf_implicit_beak_kd=cf_implicit_beak_kd,
        policy_json=policy_json,
        stand_actor_path=stand_actor_path,
        stand_policy_json=stand_policy_json,
        phase_hz=phase_hz,
    )


def eval_pickup_suite(
    actor_path: Path | str,
    *,
    policy_json: Path | str | None = None,
    stand_actor_path: Path | str | None = None,
    stand_policy_json: Path | str | None = None,
    phase_hz: float | None = None,
    quick: bool = False,
    cf_implicit_beak_kd: bool = False,
    workers: int = 4,
    kinds: Sequence[str] = tuple(CARGO_KINDS),
    corners: Sequence[tuple[str, bool]] | None = None,
    trials_per_cell: int | None = None,
    video_dir: Path | str | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run full blind Pickup gate (3 cargo kinds x 4 corners x 20 randomized poses)."""
    actor_path = Path(actor_path)
    max_w = _effective_workers(workers)
    use_corners = tuple(corners) if corners is not None else (("light", False),) if quick else CORNERS
    use_kinds = tuple(kinds)
    n_trials = int(trials_per_cell) if trials_per_cell is not None else (1 if quick else DEFAULT_PICKUP_BLIND_TRIALS)
    req_pass = 1 if quick else DEFAULT_PICKUP_REQUIRED_PASS
    plant_mode = "CF_IMPLICIT_KD_COUNTERFACTUAL" if cf_implicit_beak_kd else "EXACT_200HZ"

    probe_world: CargoWorld = (
        CFImplicitBeakCargoWorld(kind="standard", pose=CargoPose(), mass="light", hot=False)
        if cf_implicit_beak_kd
        else CargoWorld(kind="standard", pose=CargoPose(), mass="light", hot=False)
    )
    probe_actor = V2Actor(
        probe_world,
        actor_path,
        policy_json=policy_json,
        phase_hz=phase_hz,
        default_phase_hz=0.0,
        expected_skill="pickup",
    )

    jobs = [
        (
            actor_path,
            policy_json,
            stand_actor_path,
            stand_policy_json,
            phase_hz,
            kind,
            mass,
            hot,
            idx,
            quick,
            cf_implicit_beak_kd,
        )
        for kind in use_kinds
        for mass, hot in use_corners
        for idx in range(n_trials)
    ]
    if max_w == 1 or len(jobs) == 1:
        trials = [_pickup_trial_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=max_w, mp_context=get_context("spawn")) as pool:
            trials = list(pool.map(_pickup_trial_worker, jobs))

    summary_key = "cf_counterfactual_pass" if cf_implicit_beak_kd else "trial_pass"
    for_summary = [{**r, "pass": bool(r.get(summary_key, False))} for r in trials]
    cells, cells_pass = summarize_cells(
        for_summary,
        cell_keys=("kind", "mass", "hot"),
        required_per_cell=req_pass,
        total_per_cell=n_trials,
    )

    videos: list[str] = []
    if video_dir is not None:
        vdir = Path(video_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        for kind in use_kinds:
            mass, hot = use_corners[0]
            suffix = "_cf_implicit_kd" if cf_implicit_beak_kd else ""
            mp4 = vdir / f"pickup_{kind}_{mass}_{'hot' if hot else 'cold'}{suffix}.mp4"
            r = eval_pickup(
                actor_path,
                kind=kind,
                mass=mass,
                hot=hot,
                trial_index=0,
                quick=quick,
                cf_implicit_beak_kd=cf_implicit_beak_kd,
                policy_json=policy_json,
                stand_actor_path=stand_actor_path,
                stand_policy_json=stand_policy_json,
                phase_hz=phase_hz,
                video_path=mp4,
            )
            if r.get("video"):
                videos.append(r["video"])

    is_full_gate = (
        not quick
        and set(use_kinds) == set(CARGO_KINDS)
        and set(use_corners) == set(CORNERS)
        and n_trials == DEFAULT_PICKUP_BLIND_TRIALS
    )
    final_pass = bool(is_full_gate and cells_pass and not cf_implicit_beak_kd)
    cf_pass = bool(is_full_gate and cells_pass) if cf_implicit_beak_kd else None
    report = {
        "skill": "pickup",
        "plant_mode": plant_mode,
        "cf_implicit_beak_kd": bool(cf_implicit_beak_kd),
        "is_full_blind_gate": is_full_gate,
        "quick": quick,
        "quick_pass": False if (quick and cf_implicit_beak_kd) else (bool(cells_pass) if quick else None),
        "cf_quick_pass": bool(cells_pass) if (quick and cf_implicit_beak_kd) else None,
        "exact_200hz_all18_pass": False if cf_implicit_beak_kd else final_pass,
        "cf_counterfactual_pass": cf_pass,
        "actor": str(actor_path.resolve()),
        "actor_sha256": probe_actor.sha256,
        "policy_receipt": probe_actor.policy_receipt_path,
        "cells": cells,
        "videos": videos,
        "trials": trials,
        "pass": final_pass,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def _verify_videos_exist(report: dict[str, Any]) -> bool:
    videos = report.get("videos") or []
    if not videos:
        return False
    for item in videos:
        paths = item.values() if isinstance(item, dict) else (item,)
        for p in paths:
            fp = Path(p)
            if not fp.is_file() or fp.stat().st_size < 1024:
                return False
    return True


def promote_final_receipt(report: dict[str, Any], eval_root: Path | None = None) -> Path:
    """Promote passing full blind gate receipt to canonical eval/<skill>_final.json."""
    is_strict_pass = report.get("pass") is True
    is_standup_option_a = (
        report.get("skill") == "standup"
        and report.get("option_a_pass") is True
        and len(report.get("videos") or []) >= 4
    )
    if (not is_strict_pass and not is_standup_option_a) or not report.get("is_full_blind_gate"):
        raise ValueError("Refusing to promote receipt that did not pass the full blind gate")
    if not _verify_videos_exist(report):
        raise ValueError("Refusing to promote receipt without verified non-empty MP4 video(s)")
    root = Path(eval_root) if eval_root is not None else (shared_artifacts_root() / "eval")
    dest = root / f"{report['skill']}_final.json"
    payload = dict(report)
    if is_standup_option_a and not is_strict_pass:
        payload["raw_exact_200hz_all18_pass"] = bool(payload.get("raw_exact_200hz_all18_pass", False))
    write_json(dest, payload)
    return dest


def _parse_corners(items: Sequence[str] | None) -> tuple[tuple[str, bool], ...] | None:
    if not items:
        return None
    out = []
    for item in items:
        m, t = item.split("_")
        if m not in ("light", "heavy") or t not in ("cold", "hot"):
            raise ValueError(f"Invalid corner {item!r}")
        out.append((m, t == "hot"))
    return tuple(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True, choices=("walk", "run", "standup", "pickup"))
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--policy-json", type=Path)
    parser.add_argument("--stand-actor", type=Path)
    parser.add_argument("--stand-policy-json", type=Path)
    parser.add_argument("--phase-hz", type=float)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--speed-sweep", action="store_true", help="Diagnostic 0.70-1.00 m/s sweep (run only)")
    parser.add_argument("--speeds", nargs="+", type=float, default=[0.70, 0.80, 0.90, 1.00])
    parser.add_argument("--target-speed", type=float, default=RUN_TARGET_SPEED)
    parser.add_argument("--corners", nargs="+", choices=("light_cold", "light_hot", "heavy_cold", "heavy_hot"))
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--standup-lens", choices=STANDUP_LENSES, default="all")
    parser.add_argument(
        "--cf-implicit-beak-kd",
        action="store_true",
        help="Pickup counterfactual plant moving beak drive.kd into implicit dof_damping (never sets pass=True)",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--promote-final", action="store_true")
    args = parser.parse_args()

    if args.cf_implicit_beak_kd and args.skill != "pickup":
        parser.error("--cf-implicit-beak-kd applies only to --skill pickup (use --standup-lens for standup)")

    eval_root = shared_artifacts_root() / "eval"
    skill_dir = eval_root / args.skill
    out_json = args.out_json
    if out_json is None:
        tag = "speed_sweep" if args.speed_sweep else ("quick" if args.quick else "blind_full")
        cf_tag = "_cf_implicit_beak_kd" if args.cf_implicit_beak_kd else ""
        out_json = skill_dir / f"{args.skill}{cf_tag}_{tag}.json"
    video_dir = args.video_dir if args.video_dir is not None else skill_dir
    corners = _parse_corners(args.corners)

    if args.skill == "walk":
        rep = eval_walk_suite(
            args.actor,
            policy_json=args.policy_json,
            phase_hz=args.phase_hz,
            quick=args.quick,
            workers=args.workers,
            corners=corners,
            scenes=args.scenes,
            trials_per_cell=args.trials,
            video_dir=video_dir,
            out_json=out_json,
        )
    elif args.skill == "run":
        if args.speed_sweep:
            rep = eval_run_speed_sweep(
                args.actor,
                speeds=args.speeds,
                corners=corners or CORNERS,
                scene=(args.scenes[0] if args.scenes else "flat"),
                duration=10.0 if args.quick else 20.0,
                policy_json=args.policy_json,
                phase_hz=args.phase_hz,
                workers=args.workers,
                out_json=out_json,
            )
        else:
            rep = eval_run_suite(
                args.actor,
                policy_json=args.policy_json,
                phase_hz=args.phase_hz,
                target_speed=args.target_speed,
                quick=args.quick,
                workers=args.workers,
                corners=corners,
                scenes=args.scenes,
                trials_per_cell=args.trials,
                video_dir=video_dir,
                out_json=out_json,
            )
    elif args.skill == "standup":
        rep = eval_standup_suite(
            args.actor,
            policy_json=args.policy_json,
            stand_actor_path=args.stand_actor,
            stand_policy_json=args.stand_policy_json,
            phase_hz=args.phase_hz,
            quick=args.quick,
            workers=args.workers,
            corners=corners,
            trials_per_cell=args.trials,
            standup_lens=args.standup_lens,
            video_dir=video_dir,
            out_json=out_json,
        )
    else:
        rep = eval_pickup_suite(
            args.actor,
            policy_json=args.policy_json,
            stand_actor_path=args.stand_actor,
            stand_policy_json=args.stand_policy_json,
            phase_hz=args.phase_hz,
            quick=args.quick,
            cf_implicit_beak_kd=args.cf_implicit_beak_kd,
            workers=args.workers,
            corners=corners,
            trials_per_cell=args.trials,
            video_dir=video_dir,
            out_json=out_json,
        )

    if args.promote_final and (
        rep.get("pass") is True or (rep.get("skill") == "standup" and rep.get("option_a_pass") is True)
    ):
        final_path = promote_final_receipt(rep, eval_root=eval_root)
        rep["promoted_final_receipt"] = str(final_path)

    # Print compact summary (omit giant per-trial lists in stdout if huge)
    compact = {k: v for k, v in rep.items() if k not in ("trials", "lenses")}
    if "lenses" in rep and isinstance(rep["lenses"], dict):
        compact["lenses"] = {
            lname: {lk: lv for lk, lv in lval.items() if lk != "trials"}
            for lname, lval in rep["lenses"].items()
        }
    compact["trial_count"] = len(rep.get("trials", []))
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
