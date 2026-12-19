"""Zero-conflict 3C (Camera + Control + Character) custom GLFW MuJoCo teleop for Goose V0.3R3 V2.

HARD ARCHITECTURAL INVARIANT:
- Standalone custom GLFW window + mujoco.MjvScene / MjvCamera / MjvOption / MjrContext /
  mjv_updateScene / mjr_render / mjr_overlay loop.
- NEVER imports or uses MuJoCo's built-in passive viewer so 0% of viewer default hotkeys
  (Space, Tab, A, D, E, Q, C, R, etc.) exist to conflict with gameplay controls.
- Supports both interactive windowed GLFW teleop and deterministic --headless --script
  execution with offscreen EGL 1x game-HUD MP4 export via ffmpeg.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import mujoco
import numpy as np
from PIL import Image

from ...plant import POLICY_DT, write_json
from ...qualification import yaw as qpos_yaw
from ...terrain import ground_height, surface_geom_ids
from .unified_runner import (
    ControlInput,
    SkillRegistry,
    SkillState,
    StepTelemetry,
    UnifiedRuntime,
    add_runtime_args,
    build_runtime_world,
    resolve_skill_registry,
    write_release_manifest,
)

# ---------------------------------------------------------------------------
# C1 — Critically-Damped Non-Bobbing Follow Camera with Anti-Floor-Clip
# ---------------------------------------------------------------------------

CAMERA_MODES = ("chase_follow", "free_orbit", "close_inspection")

CAM_DIST_STAND_WALK = 1.45
CAM_DIST_RUN = 1.80
CAM_DIST_SQUAT_PICKUP = 1.15
CAM_DIST_CLOSE = 0.85

CAM_MIN_DIST = 0.50
CAM_MAX_DIST = 5.00
CAM_FLOOR_CLEARANCE_M = 0.12
CAM_TAU_Z_S = 0.65
CAM_TAU_DIST_S = 0.35
CAM_TAU_YAW_S = 0.35
CAM_TAU_LOOKAHEAD_S = 0.25
CAM_SPRING_OMEGA_XY = 6.5


def _wrap_angle_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def camera_eye_position(cam: mujoco.MjvCamera) -> np.ndarray:
    """Compute world-space eye coordinates [x, y, z] of an MjvCamera in FREE mode."""
    az = math.radians(float(cam.azimuth))
    el = math.radians(float(cam.elevation))
    dist = float(cam.distance)
    forward = np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )
    lookat = np.asarray(cam.lookat, dtype=np.float64)
    return lookat - dist * forward


class FollowCamera:
    """3C game camera: critically-damped XY spring, heavy Z low-pass, anti-floor-clip, mouse orbit/pan/zoom."""

    def __init__(self, *, mode: str = "chase_follow", floor_z: float = -0.001) -> None:
        if mode not in CAMERA_MODES:
            raise ValueError(f"Unknown camera mode {mode!r}; expected one of {CAMERA_MODES}")
        self.mode = mode
        self.floor_z = float(floor_z)
        self.initialized = False

        self.lookat_xy = np.zeros(2, dtype=np.float64)
        self.vel_xy = np.zeros(2, dtype=np.float64)
        self.lookat_z = 0.015
        self.lookahead_xy = np.zeros(2, dtype=np.float64)

        self.distance = CAM_DIST_STAND_WALK
        self.user_zoom_offset = 0.0
        self.base_azimuth_deg = 0.0
        self.orbit_yaw_offset_deg = -15.0  # slight heroic 3/4 rear angle behind goose
        self.elevation_deg = -15.0
        self.pan_offset = np.zeros(3, dtype=np.float64)

        self.mjv_camera = mujoco.MjvCamera()
        self.mjv_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._apply_to_mjv(model=None)

    def reset(self, *, torso_pos: np.ndarray | None = None, yaw_rad: float = 0.0, floor_z: float | None = None) -> None:
        if floor_z is not None:
            self.floor_z = float(floor_z)
        self.vel_xy[:] = 0.0
        self.lookahead_xy[:] = 0.0
        self.user_zoom_offset = 0.0
        self.orbit_yaw_offset_deg = -15.0
        self.elevation_deg = -15.0
        self.pan_offset[:] = 0.0
        self.distance = CAM_DIST_STAND_WALK
        if torso_pos is not None:
            pos = np.asarray(torso_pos, dtype=np.float64)
            self.lookat_xy[:] = pos[:2]
            self.lookat_z = float(pos[2]) + 0.06
            self.base_azimuth_deg = math.degrees(yaw_rad)
            self.initialized = True
        else:
            self.initialized = False
        self._apply_to_mjv(model=None)

    def cycle_mode(self) -> str:
        idx = (CAMERA_MODES.index(self.mode) + 1) % len(CAMERA_MODES)
        self.mode = CAMERA_MODES[idx]
        if self.mode == "chase_follow":
            self.pan_offset[:] = 0.0
        return self.mode

    def set_mode(self, mode: str) -> str:
        if mode not in CAMERA_MODES:
            raise ValueError(f"Unknown camera mode {mode!r}")
        self.mode = mode
        if self.mode == "chase_follow":
            self.pan_offset[:] = 0.0
        return self.mode

    def on_mouse_orbit(self, dx_px: float, dy_px: float) -> None:
        self.orbit_yaw_offset_deg = _wrap_angle_deg(self.orbit_yaw_offset_deg - 0.28 * float(dx_px))
        self.elevation_deg = float(np.clip(self.elevation_deg - 0.22 * float(dy_px), -85.0, 30.0))

    def on_mouse_pan(self, dx_px: float, dy_px: float) -> None:
        az = math.radians(self.base_azimuth_deg + self.orbit_yaw_offset_deg)
        right = np.array([math.sin(az), -math.cos(az), 0.0], dtype=np.float64)
        scale = 0.0020 * self.distance
        self.pan_offset += (-float(dx_px) * scale) * right
        self.pan_offset[2] = float(np.clip(self.pan_offset[2] + float(dy_px) * scale, -0.30, 0.80))

    def on_mouse_scroll(self, yoffset: float) -> None:
        self.user_zoom_offset = float(np.clip(self.user_zoom_offset - 0.14 * float(yoffset), -0.90, 3.00))

    def _target_distance_for_state(self, state: SkillState) -> float:
        if self.mode == "close_inspection":
            base = CAM_DIST_CLOSE
        elif state == SkillState.RUN:
            base = CAM_DIST_RUN
        elif state in (SkillState.BROOD_SQUAT, SkillState.PICKUP):
            base = CAM_DIST_SQUAT_PICKUP
        else:
            base = CAM_DIST_STAND_WALK
        return float(np.clip(base + self.user_zoom_offset, CAM_MIN_DIST, CAM_MAX_DIST))

    def update(
        self,
        torso_com: np.ndarray,
        torso_vel_xy: np.ndarray,
        heading_yaw_rad: float,
        state: SkillState,
        dt: float = POLICY_DT,
        *,
        model: mujoco.MjModel | None = None,
    ) -> mujoco.MjvCamera:
        """Advance critically-damped XY spring, heavy Z low-pass, look-ahead, and anti-floor-clip."""
        com = np.asarray(torso_com, dtype=np.float64)
        vel_xy = np.asarray(torso_vel_xy, dtype=np.float64)
        target_z = float(com[2]) + (0.02 if state == SkillState.BROOD_SQUAT else 0.06)

        if not self.initialized:
            self.lookat_xy[:] = com[:2]
            self.vel_xy[:] = 0.0
            self.lookat_z = target_z
            self.base_azimuth_deg = math.degrees(heading_yaw_rad)
            self.distance = self._target_distance_for_state(state)
            self.initialized = True
        else:
            # Velocity look-ahead (smoothly clamped)
            raw_la = 0.32 * vel_xy
            la_norm = float(np.linalg.norm(raw_la))
            if la_norm > 0.35:
                raw_la *= 0.35 / la_norm
            if self.mode == "close_inspection":
                raw_la *= 0.25
            alpha_la = dt / (CAM_TAU_LOOKAHEAD_S + dt)
            self.lookahead_xy += alpha_la * (raw_la - self.lookahead_xy)

            # Critically-damped spring on XY (zeta = 1.0, exact exponential step)
            target_xy = com[:2] + self.lookahead_xy
            omega = CAM_SPRING_OMEGA_XY
            diff = self.lookat_xy - target_xy
            exp_term = math.exp(-omega * dt)
            new_diff = (diff + (self.vel_xy + omega * diff) * dt) * exp_term
            new_vel = (self.vel_xy - omega * (self.vel_xy + omega * diff) * dt) * exp_term
            self.lookat_xy[:] = target_xy + new_diff
            self.vel_xy[:] = new_vel

            # Heavy vertical low-pass filter (tau_z = 0.65 s) so gait bounce never shakes horizon
            alpha_z = dt / (CAM_TAU_Z_S + dt)
            self.lookat_z += alpha_z * (target_z - self.lookat_z)

            # Smooth distance pullback
            target_dist = self._target_distance_for_state(state)
            alpha_d = dt / (CAM_TAU_DIST_S + dt)
            self.distance += alpha_d * (target_dist - self.distance)

            # Smooth heading yaw follow in chase_follow mode
            if self.mode == "chase_follow":
                desired_az = math.degrees(heading_yaw_rad)
                err = _wrap_angle_deg(desired_az - self.base_azimuth_deg)
                alpha_yaw = dt / (CAM_TAU_YAW_S + dt)
                self.base_azimuth_deg = _wrap_angle_deg(self.base_azimuth_deg + alpha_yaw * err)

        return self._apply_to_mjv(model=model)

    def _apply_to_mjv(self, *, model: mujoco.MjModel | None) -> mujoco.MjvCamera:
        cam = self.mjv_camera
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = _wrap_angle_deg(self.base_azimuth_deg + self.orbit_yaw_offset_deg)
        cam.distance = float(np.clip(self.distance, CAM_MIN_DIST, CAM_MAX_DIST))
        cam.lookat[0] = float(self.lookat_xy[0] + self.pan_offset[0])
        cam.lookat[1] = float(self.lookat_xy[1] + self.pan_offset[1])
        cam.lookat[2] = float(self.lookat_z + self.pan_offset[2])
        cam.elevation = float(np.clip(self.elevation_deg, -85.0, 30.0))

        # Anti-floor-clip: enforce eye_z >= local_floor_z + 0.12 m
        eye = camera_eye_position(cam)
        local_floor = self.floor_z
        if model is not None:
            try:
                if len(surface_geom_ids(model)) > 1:
                    local_floor = max(local_floor, ground_height(model, float(eye[0]), float(eye[1])))
                else:
                    local_floor = float(model.geom_pos[model.geom("ground").id, 2])
            except Exception:
                local_floor = self.floor_z
        min_eye_z = local_floor + CAM_FLOOR_CLEARANCE_M
        if eye[2] < min_eye_z:
            # eye_z = lookat_z - dist * sin(el) >= min_eye_z  =>  sin(el) <= (lookat_z - min_eye_z) / dist
            max_sin_el = (float(cam.lookat[2]) - min_eye_z) / max(float(cam.distance), 1e-6)
            if max_sin_el >= -math.sin(math.radians(85.0)):
                clamped_sin = float(np.clip(max_sin_el, -math.sin(math.radians(85.0)), 1.0))
                cam.elevation = min(float(cam.elevation), math.degrees(math.asin(clamped_sin)))
            else:
                cam.elevation = -85.0
            # Re-verify eye height and raise lookat_z if needed
            eye_post = camera_eye_position(cam)
            if eye_post[2] < min_eye_z:
                cam.lookat[2] += float(min_eye_z - eye_post[2]) + 1e-4

        return cam


# ---------------------------------------------------------------------------
# C2 — Exact Zero-Conflict User Control Map & Input Controller
# ---------------------------------------------------------------------------

WALK_FWD_SPEED = 0.40
WALK_BACK_SPEED = -0.35
RUN_SPRINT_SPEED = 0.75
TURN_RATE_RAD_S = 0.60
SPRINT_TURN_CLAMP_RAD_S = 0.25
STRAFE_SPEED = 0.20

INPUT_BUFFER_S = 0.25

VX_ACCEL_RATE = 2.0   # m/s^2
VX_DECEL_RATE = 3.2   # m/s^2
VY_ACCEL_RATE = 1.6   # m/s^2
WZ_ACCEL_RATE = 3.5   # rad/s^2
NECK_SLEW_RATE = 1.6  # rad/s

MOVEMENT_KEYS = frozenset(("W", "S", "A", "D", "Q", "E"))
NECK_KEYS = frozenset(("LEFT", "RIGHT", "UP", "DOWN", "I", "K", "U", "O"))

# Display order for HUD active-keys badge
_KEY_DISPLAY_ORDER = (
    "SHIFT", "W", "S", "A", "D", "Q", "E", "C", "F", "X", "G", "B",
    "UP", "DOWN", "LEFT", "RIGHT", "I", "K", "U", "O",
)


def _slew_toward(current: float, target: float, max_step: float) -> float:
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + math.copysign(max_step, delta)


class TeleopInputController:
    """Deterministic key-state -> ControlInput mapper implementing exact C2 control semantics."""

    def __init__(self) -> None:
        self.pressed: set[str] = set()
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0

        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self.neck_mid_pitch = 0.0
        self.head_pitch = 0.0
        self.head_roll = 0.0
        self.manual_neck_latched = False

        # Input buffer (~250 ms) for C brood squat + one-shot edge triggers
        self.squat_buffer_s = 0.0
        self._pending_standup = False
        self._pending_fall_push = False
        self._pending_pickup_toggle = False
        self._pending_cam_cycle = False
        self._pending_hud_toggle = False
        self._pending_pause_toggle = False
        self._pending_reset = False
        self._pending_quit = False

    def reset(self) -> None:
        self.pressed.clear()
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self.neck_mid_pitch = 0.0
        self.head_pitch = 0.0
        self.head_roll = 0.0
        self.manual_neck_latched = False
        self.squat_buffer_s = 0.0
        self._pending_standup = False
        self._pending_fall_push = False
        self._pending_pickup_toggle = False
        self._pending_cam_cycle = False
        self._pending_hud_toggle = False
        self._pending_pause_toggle = False
        self._pending_reset = False
        self._pending_quit = False

    def on_focus_change(self, focused: bool) -> None:
        """Clear ALL pressed keys immediately on window focus loss so nothing sticks."""
        if not focused:
            self.pressed.clear()
            self.squat_buffer_s = 0.0

    def on_key_event(self, key: str, is_down: bool, *, is_repeat: bool = False) -> None:
        key = key.upper()
        if is_down:
            self.pressed.add(key)
            if not is_repeat:
                if key == "C":
                    self.squat_buffer_s = INPUT_BUFFER_S
                elif key == "F":
                    self._pending_standup = True
                elif key == "X":
                    self._pending_fall_push = True
                elif key == "G":
                    self._pending_pickup_toggle = True
                elif key == "H":
                    self.neck_yaw = 0.0
                    self.neck_pitch = 0.0
                    self.neck_mid_pitch = 0.0
                    self.head_pitch = 0.0
                    self.head_roll = 0.0
                    self.manual_neck_latched = False
                elif key == "V":
                    self._pending_cam_cycle = True
                elif key == "F1":
                    self._pending_hud_toggle = True
                elif key == "P":
                    self._pending_pause_toggle = True
                elif key == "R":
                    self._pending_reset = True
                elif key == "ESC":
                    self._pending_quit = True
        else:
            self.pressed.discard(key)

    def consume_ui_actions(self) -> dict[str, bool]:
        actions = {
            "cycle_camera": self._pending_cam_cycle,
            "toggle_hud": self._pending_hud_toggle,
            "toggle_pause": self._pending_pause_toggle,
            "reset": self._pending_reset,
            "quit": self._pending_quit,
        }
        self._pending_cam_cycle = False
        self._pending_hud_toggle = False
        self._pending_pause_toggle = False
        self._pending_reset = False
        self._pending_quit = False
        return actions

    def active_keys_label(self) -> str:
        shown = [k for k in _KEY_DISPLAY_ORDER if k in self.pressed]
        return "+".join(shown) if shown else "(idle)"

    def compute_target_velocities(self) -> tuple[float, float, float, bool]:
        """Pure chord mapping with opposing-key cancellation and sprint turn clamp."""
        w = "W" in self.pressed
        s = "S" in self.pressed
        a = "A" in self.pressed
        d = "D" in self.pressed
        q = "Q" in self.pressed
        e = "E" in self.pressed
        shift = "SHIFT" in self.pressed

        # Opposing keys cancel cleanly to 0
        fwd_axis = (1 if w else 0) - (1 if s else 0)
        turn_axis = (1 if a else 0) - (1 if d else 0)  # A = +left turn, D = -right turn
        strafe_axis = (1 if q else 0) - (1 if e else 0)  # Q = +left strafe, E = -right strafe

        sprint = bool(shift and fwd_axis > 0)
        if sprint:
            target_vx = RUN_SPRINT_SPEED
            target_vy = 0.0
            target_wz = float(np.clip(turn_axis * TURN_RATE_RAD_S, -SPRINT_TURN_CLAMP_RAD_S, SPRINT_TURN_CLAMP_RAD_S))
        else:
            target_vx = WALK_FWD_SPEED if fwd_axis > 0 else (WALK_BACK_SPEED if fwd_axis < 0 else 0.0)
            target_vy = float(strafe_axis) * STRAFE_SPEED
            target_wz = float(turn_axis) * TURN_RATE_RAD_S
        return target_vx, target_vy, target_wz, sprint

    def step(self, dt: float = POLICY_DT, *, can_consume_squat: bool = True) -> ControlInput:
        """Advance damped command ramps, input buffers, and 5-axis neck targets for one 50 Hz tick."""
        target_vx, target_vy, target_wz, sprint = self.compute_target_velocities()

        vx_rate = VX_ACCEL_RATE if abs(target_vx) > abs(self.vx) else VX_DECEL_RATE
        self.vx = _slew_toward(self.vx, target_vx, vx_rate * dt)
        self.vy = _slew_toward(self.vy, target_vy, VY_ACCEL_RATE * dt)
        self.wz = _slew_toward(self.wz, target_wz, WZ_ACCEL_RATE * dt)

        # 5-axis neck/head manual control (Arrows + I/K + U/O)
        yaw_in = (1 if "LEFT" in self.pressed else 0) - (1 if "RIGHT" in self.pressed else 0)
        hpitch_in = (1 if "DOWN" in self.pressed else 0) - (1 if "UP" in self.pressed else 0)
        npitch_in = (1 if "K" in self.pressed else 0) - (1 if "I" in self.pressed else 0)
        hroll_in = (1 if "U" in self.pressed else 0) - (1 if "O" in self.pressed else 0)

        any_neck_key = bool(self.pressed & NECK_KEYS)
        if any_neck_key:
            self.manual_neck_latched = True
            self.neck_yaw = float(np.clip(self.neck_yaw + yaw_in * NECK_SLEW_RATE * dt, -0.35, 0.35))
            self.head_pitch = float(np.clip(self.head_pitch + hpitch_in * NECK_SLEW_RATE * dt, -0.35, 0.35))
            self.neck_pitch = float(np.clip(self.neck_pitch + (npitch_in + 0.35 * hpitch_in) * NECK_SLEW_RATE * dt, -0.30, 0.30))
            self.neck_mid_pitch = float(np.clip(self.neck_mid_pitch + 0.70 * npitch_in * NECK_SLEW_RATE * dt, -0.25, 0.18))
            self.head_roll = float(np.clip(self.head_roll + hroll_in * NECK_SLEW_RATE * dt, -0.25, 0.25))

        manual_neck_active = bool(any_neck_key or self.manual_neck_latched)

        # Input buffer for C brood squat (~250 ms)
        req_squat = False
        if self.squat_buffer_s > 0.0:
            if can_consume_squat:
                req_squat = True
                self.squat_buffer_s = 0.0
            else:
                self.squat_buffer_s = max(0.0, self.squat_buffer_s - dt)

        req_standup = self._pending_standup
        req_fall = self._pending_fall_push
        req_pickup = self._pending_pickup_toggle
        self._pending_standup = False
        self._pending_fall_push = False
        self._pending_pickup_toggle = False

        movement_active = bool(
            abs(target_vx) > 1e-6 or abs(target_vy) > 1e-6 or abs(target_wz) > 1e-6
        )

        return ControlInput(
            vx=self.vx,
            vy=self.vy,
            wz=self.wz,
            sprint=sprint,
            movement_active=movement_active,
            request_squat_toggle=req_squat,
            request_standup=req_standup,
            request_fall_push=req_fall,
            request_pickup_toggle=req_pickup,
            manual_neck_active=manual_neck_active,
            neck_yaw=self.neck_yaw,
            neck_pitch=self.neck_pitch,
            neck_mid_pitch=self.neck_mid_pitch,
            head_pitch=self.head_pitch,
            head_roll=self.head_roll,
            beak_probe=("B" in self.pressed),
        )


# ---------------------------------------------------------------------------
# Game HUD Overlay Builder (shared by GLFW Window and Headless EGL MP4)
# ---------------------------------------------------------------------------


def build_hud_overlay(
    tel: StepTelemetry,
    *,
    camera: FollowCamera,
    active_keys: str,
    paused: bool = False,
    full_help: bool = False,
    corner: str = "light_cold",
    scene: str = "flat",
    segment_label: str = "",
) -> tuple[tuple[str, str], tuple[str, str]]:
    """Build (top_left_keys, top_left_vals) and (bottom_left_keys, bottom_left_vals) for mjr_overlay."""
    state_badge = f"{tel.state.value} ({tel.active_skill} {tel.skill_hud_tag})"
    if paused:
        state_badge = f"[PAUSED] {state_badge}"
    left_labels = [
        "SKILL",
        "SPEED",
        "HEIGHT",
        "POWER",
        "KEYS",
        "CARGO",
        "CAMERA",
    ]
    left_vals = [
        state_badge,
        f"{tel.speed_m_s:0.2f} m/s  (vx {tel.body_vx_m_s:+0.2f}, wz {tel.yaw_rate_rad_s:+0.2f})",
        f"z {tel.torso_z_m * 1000.0:+0.1f} mm  (err {tel.z_err_mm:+0.1f} mm, up {tel.up_z:0.3f})",
        f"BAT {tel.battery_pct:0.0f}% ({tel.battery_v:0.1f}V)  |  THERM {tel.thermal_pct:0.1f}%  |  {corner}/{scene}",
        active_keys,
        tel.cargo_state,
        f"{camera.mode}  (dist {camera.mjv_camera.distance:0.2f}m, el {camera.mjv_camera.elevation:+0.0f}deg)",
    ]
    if segment_label:
        left_labels.append("DEMO")
        left_vals.append(segment_label)
    if tel.status_banner:
        left_labels.append("INFO")
        left_vals.append(tel.status_banner)

    if full_help:
        help_labels = [
            "W / S",
            "A / D",
            "Q / E",
            "Shift + W",
            "Chords",
            "C",
            "Arrows / I K / U O",
            "H / B",
            "F / X / G",
            "V / Mouse",
            "F1 / P / R / Esc",
        ]
        help_vals = [
            "Walk Forward (+0.40 m/s) / Backward (-0.35 m/s)",
            "Turn Left (+0.60 rad/s) / Turn Right (-0.60 rad/s)",
            "Strafe Left (+0.20 m/s) / Strafe Right (-0.20 m/s)",
            "Sprint RUN (0.75 m/s)  |  Shift+W+A/D clamped +-0.25 rad/s",
            "W+A, W+D, W+Q, W+E, S+A, S+D, Q/E+A/D (opposing cancel to 0)",
            "Brood Squat toggle (press C or W/A/S/D/Q/E to auto-rise & walk)",
            "5-axis Neck/Head manual override (100% instant over look-into-turn)",
            "Recenter head (H)  |  Safe-guarded beak probe (hold B)",
            "Standup (F)  |  Test lateral fall push (X)  |  Pickup/Place (G)",
            "Cycle camera (V)  |  L-drag orbit, R-drag pan, scroll zoom",
            "Toggle help (F1)  |  Pause (P)  |  Reset (R)  |  Quit (Esc)",
        ]
    else:
        help_labels = ["MOVE", "ACT"]
        help_vals = [
            "W/S Walk | A/D Turn | Q/E Strafe | Shift+W Run | C Squat | Arrows+IK Head | H Center",
            "F Standup | X Fall | G Pickup | B Beak | V Cam | F1 Help | P Pause | R Reset | Esc Quit",
        ]

    return (("\n".join(left_labels), "\n".join(left_vals)), ("\n".join(help_labels), "\n".join(help_vals)))


def _configure_display_scene(model: mujoco.MjModel, opt: mujoco.MjvOption, scene_name: str) -> None:
    """Apply clean opaque visual styling to robot display geoms (physics untouched)."""
    if scene_name != "flat":
        model.stat.extent = 2.0
    for g in range(model.ngeom):
        body_id = int(model.geom_bodyid[g])
        if body_id == 0:
            continue
        name = model.geom(g).name or ""
        body = model.body(body_id).name or ""
        if body.startswith("payload_") or name.startswith("vis_"):
            continue
        # Only recolor robot geoms (keep cargo & visual shells untouched)
        if body == "torso":
            model.geom_rgba[g] = (0.16, 0.42, 0.84, 1.0)
        elif body.startswith("beak") or "bill" in name:
            model.geom_rgba[g] = (0.94, 0.56, 0.14, 1.0)
        elif body.startswith(("neck", "head")):
            model.geom_rgba[g] = (0.88, 0.90, 0.94, 1.0)
        elif "ankle" in body or "shoe" in name or "sole" in name:
            model.geom_rgba[g] = (0.12, 0.68, 0.64, 1.0)
        else:
            model.geom_rgba[g] = (0.72, 0.46, 0.24, 1.0)
    # Show ground/terrain/cargo (groups 0, 1) and full colored robot geometry (group 3); hide duplicate group-2 shells
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[3] = 1


def pause_hud_banner(paused: bool) -> str:
    """Return the centered pause prompt (ASCII '--' so MuJoCo's bitmap font renders cleanly)."""
    return "PAUSED -- Press P to Resume" if paused else ""


def _render_scene_and_hud(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scene: mujoco.MjvScene,
    opt: mujoco.MjvOption,
    cam: mujoco.MjvCamera,
    ctx: mujoco.MjrContext,
    viewport: mujoco.MjrRect,
    top_left: tuple[str, str],
    bottom_left: tuple[str, str],
    *,
    paused: bool = False,
) -> None:
    mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
    mujoco.mjr_render(viewport, scene, ctx)
    mujoco.mjr_overlay(
        mujoco.mjtFont.mjFONT_NORMAL,
        mujoco.mjtGridPos.mjGRID_TOPLEFT,
        viewport,
        top_left[0],
        top_left[1],
        ctx,
    )
    mujoco.mjr_overlay(
        mujoco.mjtFont.mjFONT_NORMAL,
        mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
        viewport,
        bottom_left[0],
        bottom_left[1],
        ctx,
    )
    banner = pause_hud_banner(paused)
    if banner:
        bar_h = min(viewport.height, max(80, int(viewport.height * 0.16)))
        bar_bottom = viewport.bottom + max(0, (viewport.height - bar_h) // 2)
        center_rect = mujoco.MjrRect(viewport.left, bar_bottom, viewport.width, bar_h)
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_BIG,
            mujoco.mjtGridPos.mjGRID_TOP,
            center_rect,
            banner,
            "",
            ctx,
        )


# ---------------------------------------------------------------------------
# Scripted 3C Combo Engine & Headless EGL Offscreen Recorder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScriptSegment:
    name: str
    duration_s: float
    keys: tuple[str, ...] = ()
    edge_keys: tuple[str, ...] = ()
    camera_mode: str | None = None


def default_combo_script() -> tuple[ScriptSegment, ...]:
    """Built-in 3C showcase combo script exercising all locomotion, chords, sprint, stop, squat, neck, and standup."""
    return (
        ScriptSegment("stand_init", 1.5),
        ScriptSegment("walk_forward", 3.0, keys=("W",)),
        ScriptSegment("turn_left_arc", 3.0, keys=("W", "A")),
        ScriptSegment("turn_right_arc", 3.0, keys=("W", "D")),
        ScriptSegment("strafe_left", 2.0, keys=("Q",)),
        ScriptSegment("strafe_right", 2.0, keys=("E",)),
        ScriptSegment("sprint_run", 4.0, keys=("SHIFT", "W")),
        ScriptSegment("stop_brake_full_height", 3.5),
        ScriptSegment("brood_squat_descend_hold", 6.5, edge_keys=("C",)),
        ScriptSegment("brood_squat_rise", 4.6, edge_keys=("C",)),
        ScriptSegment("neck_look_left_up", 1.5, keys=("LEFT", "UP")),
        ScriptSegment("neck_look_right_down", 1.5, keys=("RIGHT", "DOWN")),
        ScriptSegment("neck_recenter", 1.0, edge_keys=("H",)),
        ScriptSegment("standup_recovery_check", 2.5, edge_keys=("F",)),
    )


def load_script(script_spec: str) -> tuple[ScriptSegment, ...]:
    if script_spec == "combo":
        return default_combo_script()
    path = Path(script_spec)
    if not path.is_file():
        raise FileNotFoundError(f"Script file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Script JSON must be a non-empty list of segments: {path}")
    return tuple(
        ScriptSegment(
            name=str(item["name"]),
            duration_s=float(item["duration_s"]),
            keys=tuple(str(k).upper() for k in item.get("keys", ())),
            edge_keys=tuple(str(k).upper() for k in item.get("edge_keys", ())),
            camera_mode=item.get("camera_mode"),
        )
        for item in raw
    )


def run_headless_script(
    runtime: UnifiedRuntime,
    *,
    script: str | Sequence[ScriptSegment] = "combo",
    corner: str = "light_cold",
    scene_name: str = "flat",
    out_json: Path | str | None = None,
    record_mp4: Path | str | None = None,
    auto_exit_s: float | None = None,
    width: int = 960,
    height: int = 540,
    fps: int = 25,
) -> dict[str, Any]:
    """Execute deterministic 50 Hz scripted teleop and optionally record 1x EGL HUD MP4."""
    segments = load_script(script) if isinstance(script, str) else tuple(script)
    runtime.reset()

    floor_z = float(runtime.world.model.geom_pos[runtime.world.model.geom("ground").id, 2])
    camera = FollowCamera(mode="chase_follow", floor_z=floor_z)
    camera.reset(
        torso_pos=runtime.world.data.subtree_com[runtime.world.model.body("torso").id],
        yaw_rad=float(qpos_yaw(runtime.world.data.qpos)),
        floor_z=floor_z,
    )
    controller = TeleopInputController()

    # Optional EGL offscreen renderer + ffmpeg pipe
    gl_ctx: mujoco.GLContext | None = None
    mjv_scene: mujoco.MjvScene | None = None
    mjv_opt: mujoco.MjvOption | None = None
    mjr_ctx: mujoco.MjrContext | None = None
    ff_proc: subprocess.Popen | None = None
    rgb_buf: np.ndarray | None = None
    cover_img: Image.Image | None = None
    rendered_frames = 0
    mp4_path = Path(record_mp4) if record_mp4 is not None else None
    render_stride = max(1, round((1.0 / POLICY_DT) / max(1, int(fps))))

    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        model = runtime.world.model
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
        gl_ctx = mujoco.GLContext(int(width), int(height))
        gl_ctx.make_current()
        mjv_scene = mujoco.MjvScene(model, maxgeom=10000)
        mjv_opt = mujoco.MjvOption()
        _configure_display_scene(model, mjv_opt, scene_name)
        mjr_ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, mjr_ctx)
        rgb_buf = np.empty((int(height), int(width), 3), dtype=np.uint8)
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{int(width)}x{int(height)}", "-r", str(int(fps)),
            "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(mp4_path),
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    max_ticks = None if auto_exit_s is None else max(1, round(float(auto_exit_s) / POLICY_DT))
    qpos_hasher = sha256()
    targets_hasher = sha256()

    step_latencies_ms: list[float] = []
    segment_summaries: list[dict[str, Any]] = []
    states_visited: list[str] = []
    seen_states: set[str] = set()
    fall_ticks = 0
    quiet_beak_violations = 0
    max_blend_delta = 0.0
    max_cam_floor_violation = 0.0
    min_cam_eye_clearance = float("inf")
    total_ticks = 0
    torso_id = int(runtime.world.model.body("torso").id)

    try:
        for seg in segments:
            if max_ticks is not None and total_ticks >= max_ticks:
                break
            seg_ticks = max(1, round(seg.duration_s / POLICY_DT))
            if max_ticks is not None:
                seg_ticks = min(seg_ticks, max_ticks - total_ticks)

            if seg.camera_mode is not None:
                camera.set_mode(seg.camera_mode)

            # Release keys not held in this segment, press new held keys
            controller.pressed.clear()
            for k in seg.keys:
                controller.on_key_event(k, True)
            for ek in seg.edge_keys:
                controller.on_key_event(ek, True)
                controller.on_key_event(ek, False)
            ui_actions = controller.consume_ui_actions()
            if ui_actions["cycle_camera"]:
                camera.cycle_mode()

            seg_min_up = 1.0
            seg_max_speed = 0.0
            seg_min_z = float("inf")
            seg_end_z_err_mm = 0.0
            seg_end_speed = 0.0
            seg_states: list[str] = []
            seg_start_xy = runtime.world.data.qpos[:2].copy()
            seg_start_yaw = float(qpos_yaw(runtime.world.data.qpos))

            for local_i in range(seg_ticks):
                ctrl = controller.step(POLICY_DT)
                tel = runtime.step(ctrl)
                total_ticks += 1

                qpos_hasher.update(np.ascontiguousarray(runtime.world.data.qpos, dtype=np.float64).tobytes())
                targets_hasher.update(np.ascontiguousarray(tel.targets, dtype=np.float32).tobytes())
                step_latencies_ms.append(tel.step_ms)

                if tel.state.value not in seen_states:
                    seen_states.add(tel.state.value)
                    states_visited.append(tel.state.value)
                if not seg_states or seg_states[-1] != tel.state.value:
                    seg_states.append(tel.state.value)

                if tel.fallen:
                    fall_ticks += 1
                if tel.state != SkillState.PICKUP and not ctrl.beak_probe and tel.beak_target_rad != 0.0:
                    quiet_beak_violations += 1
                if tel.blend_remaining > 0:
                    max_blend_delta = max(max_blend_delta, tel.max_target_delta_rad)

                seg_min_up = min(seg_min_up, tel.up_z)
                seg_max_speed = max(seg_max_speed, tel.speed_m_s)
                seg_min_z = min(seg_min_z, tel.torso_z_m)
                seg_end_z_err_mm = tel.z_err_mm
                seg_end_speed = tel.speed_m_s

                cam = camera.update(
                    torso_com=runtime.world.data.subtree_com[torso_id],
                    torso_vel_xy=runtime.world.data.qvel[:2],
                    heading_yaw_rad=float(qpos_yaw(runtime.world.data.qpos)),
                    state=tel.state,
                    dt=POLICY_DT,
                    model=runtime.world.model,
                )
                eye_z = float(camera_eye_position(cam)[2])
                clearance = eye_z - floor_z
                min_cam_eye_clearance = min(min_cam_eye_clearance, clearance)
                if clearance < CAM_FLOOR_CLEARANCE_M - 1e-4:
                    max_cam_floor_violation = max(max_cam_floor_violation, CAM_FLOOR_CLEARANCE_M - clearance)

                if ff_proc is not None and mjr_ctx is not None and mjv_scene is not None and mjv_opt is not None and rgb_buf is not None:
                    if (total_ticks - 1) % render_stride == 0:
                        vp = mujoco.MjrRect(0, 0, int(width), int(height))
                        tl, bl = build_hud_overlay(
                            tel,
                            camera=camera,
                            active_keys=controller.active_keys_label(),
                            corner=corner,
                            scene=scene_name,
                            segment_label=f"{seg.name} ({tel.sim_time_s:05.2f}s)",
                        )
                        _render_scene_and_hud(
                            runtime.world.model,
                            runtime.world.data,
                            mjv_scene,
                            mjv_opt,
                            cam,
                            mjr_ctx,
                            vp,
                            tl,
                            bl,
                        )
                        mujoco.mjr_readPixels(rgb_buf, None, vp, mjr_ctx)
                        frame_rgb = np.ascontiguousarray(rgb_buf[::-1])
                        assert ff_proc.stdin is not None
                        ff_proc.stdin.write(frame_rgb.tobytes())
                        rendered_frames += 1
                        if cover_img is None or (seg.name == "sprint_run" and abs(local_i - seg_ticks // 2) <= render_stride):
                            cover_img = Image.fromarray(frame_rgb)

            seg_end_xy = runtime.world.data.qpos[:2].copy()
            seg_end_yaw = float(qpos_yaw(runtime.world.data.qpos))
            dyaw_rad = math.atan2(math.sin(seg_end_yaw - seg_start_yaw), math.cos(seg_end_yaw - seg_start_yaw))
            segment_summaries.append(
                {
                    "name": seg.name,
                    "ticks": seg_ticks,
                    "duration_s": round(seg_ticks * POLICY_DT, 3),
                    "states": seg_states,
                    "min_up_z": round(seg_min_up, 4),
                    "max_speed_m_s": round(seg_max_speed, 4),
                    "end_speed_m_s": round(seg_end_speed, 4),
                    "min_torso_z_m": round(seg_min_z, 4),
                    "end_z_err_mm": round(seg_end_z_err_mm, 2),
                    "displacement_m": round(float(np.linalg.norm(seg_end_xy - seg_start_xy)), 4),
                    "delta_yaw_deg": round(math.degrees(dyaw_rad), 2),
                }
            )

        if ff_proc is not None:
            assert ff_proc.stdin is not None
            ff_proc.stdin.close()
            rc = ff_proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}")
            if cover_img is not None and mp4_path is not None:
                cover_img.save(mp4_path.with_suffix(".jpg"), quality=92)
    finally:
        if ff_proc is not None and ff_proc.poll() is None:
            ff_proc.kill()
            ff_proc.wait()
        if mjr_ctx is not None:
            mjr_ctx.free()
        if gl_ctx is not None:
            gl_ctx.free()

    lat = np.asarray(step_latencies_ms, dtype=np.float64) if step_latencies_ms else np.zeros(1)
    stop_seg = next((s for s in segment_summaries if "stop" in s["name"]), None)
    stop_full_height_pass = bool(stop_seg is None or abs(stop_seg["end_z_err_mm"]) <= 10.0)

    receipt: dict[str, Any] = {
        "mode": "headless_script",
        "script": script if isinstance(script, str) else "custom_segments",
        "corner": corner,
        "scene": scene_name,
        "total_ticks": total_ticks,
        "sim_duration_s": round(total_ticks * POLICY_DT, 3),
        "falls": int(fall_ticks > 0),
        "fall_ticks": int(fall_ticks),
        "quiet_beak_violations": int(quiet_beak_violations),
        "max_blend_delta_rad": round(max_blend_delta, 6),
        "blend_slew_pass": bool(max_blend_delta <= 0.120001),
        "stop_full_height_pass": stop_full_height_pass,
        "min_cam_eye_clearance_m": round(min_cam_eye_clearance, 4) if math.isfinite(min_cam_eye_clearance) else None,
        "cam_floor_anti_clip_pass": bool(max_cam_floor_violation == 0.0),
        "states_visited": states_visited,
        "latency_ms": {
            "mean": round(float(lat.mean()), 3),
            "p50": round(float(np.percentile(lat, 50)), 3),
            "p95": round(float(np.percentile(lat, 95)), 3),
            "p99": round(float(np.percentile(lat, 99)), 3),
            "max": round(float(lat.max()), 3),
        },
        "determinism": {
            "qpos_sha256": qpos_hasher.hexdigest(),
            "targets_sha256": targets_hasher.hexdigest(),
        },
        "skills": {k: v.to_manifest_dict() for k, v in runtime.registry.skills.items()},
        "video": {
            "path": str(mp4_path.resolve()) if mp4_path is not None else None,
            "rendered_frames": rendered_frames,
            "width": int(width),
            "height": int(height),
            "fps": int(fps),
        }
        if mp4_path is not None
        else None,
        "segments": segment_summaries,
        "events": runtime.events,
        "pass": bool(
            fall_ticks == 0
            and quiet_beak_violations == 0
            and max_blend_delta <= 0.120001
            and stop_full_height_pass
            and max_cam_floor_violation == 0.0
        ),
    }
    if out_json is not None:
        write_json(Path(out_json), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Standalone Zero-Conflict Custom GLFW Interactive Window Loop
# ---------------------------------------------------------------------------


def _build_glfw_keymap(glfw_mod: Any) -> dict[int, str]:
    return {
        glfw_mod.KEY_W: "W",
        glfw_mod.KEY_S: "S",
        glfw_mod.KEY_A: "A",
        glfw_mod.KEY_D: "D",
        glfw_mod.KEY_Q: "Q",
        glfw_mod.KEY_E: "E",
        glfw_mod.KEY_LEFT_SHIFT: "SHIFT",
        glfw_mod.KEY_RIGHT_SHIFT: "SHIFT",
        glfw_mod.KEY_C: "C",
        glfw_mod.KEY_F: "F",
        glfw_mod.KEY_X: "X",
        glfw_mod.KEY_G: "G",
        glfw_mod.KEY_B: "B",
        glfw_mod.KEY_H: "H",
        glfw_mod.KEY_V: "V",
        glfw_mod.KEY_F1: "F1",
        glfw_mod.KEY_P: "P",
        glfw_mod.KEY_R: "R",
        glfw_mod.KEY_ESCAPE: "ESC",
        glfw_mod.KEY_UP: "UP",
        glfw_mod.KEY_DOWN: "DOWN",
        glfw_mod.KEY_LEFT: "LEFT",
        glfw_mod.KEY_RIGHT: "RIGHT",
        glfw_mod.KEY_I: "I",
        glfw_mod.KEY_K: "K",
        glfw_mod.KEY_U: "U",
        glfw_mod.KEY_O: "O",
    }


def run_windowed_teleop(
    runtime: UnifiedRuntime,
    *,
    corner: str = "light_cold",
    scene_name: str = "flat",
    width: int = 1280,
    height: int = 720,
    auto_exit_s: float | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run the zero-conflict custom GLFW interactive 3C MuJoCo teleop window."""
    import glfw

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW window system (check DISPLAY)")

    window = None
    mjr_ctx = None
    try:
        glfw.window_hint(glfw.SAMPLES, 4)
        window = glfw.create_window(
            int(width),
            int(height),
            "Goose V0.3R3 — 3C Zero-Conflict Interactive Teleop",
            None,
            None,
        )
        if window is None:
            raise RuntimeError("glfw.create_window returned None")
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        model = runtime.world.model
        mjv_scene = mujoco.MjvScene(model, maxgeom=10000)
        mjv_opt = mujoco.MjvOption()
        _configure_display_scene(model, mjv_opt, scene_name)
        mjr_ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)

        floor_z = float(model.geom_pos[model.geom("ground").id, 2])
        torso_id = int(model.body("torso").id)
        camera = FollowCamera(mode="chase_follow", floor_z=floor_z)
        camera.reset(
            torso_pos=runtime.world.data.subtree_com[torso_id],
            yaw_rad=float(qpos_yaw(runtime.world.data.qpos)),
            floor_z=floor_z,
        )
        controller = TeleopInputController()
        keymap = _build_glfw_keymap(glfw)

        mouse_state = {
            "left": False,
            "right": False,
            "last_x": 0.0,
            "last_y": 0.0,
            "has_pos": False,
        }

        def key_callback(_win: Any, key: int, _scancode: int, action: int, _mods: int) -> None:
            canonical = keymap.get(key)
            if canonical is None:
                return
            if action == glfw.PRESS:
                controller.on_key_event(canonical, True, is_repeat=False)
            elif action == glfw.REPEAT:
                controller.on_key_event(canonical, True, is_repeat=True)
            elif action == glfw.RELEASE:
                controller.on_key_event(canonical, False, is_repeat=False)

        def mouse_button_callback(win: Any, button: int, action: int, _mods: int) -> None:
            is_press = action == glfw.PRESS
            if button == glfw.MOUSE_BUTTON_LEFT:
                mouse_state["left"] = is_press
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                mouse_state["right"] = is_press
            x, y = glfw.get_cursor_pos(win)
            mouse_state["last_x"] = float(x)
            mouse_state["last_y"] = float(y)
            mouse_state["has_pos"] = True

        def cursor_pos_callback(_win: Any, xpos: float, ypos: float) -> None:
            if not mouse_state["has_pos"]:
                mouse_state["last_x"] = float(xpos)
                mouse_state["last_y"] = float(ypos)
                mouse_state["has_pos"] = True
                return
            dx = float(xpos) - mouse_state["last_x"]
            dy = float(ypos) - mouse_state["last_y"]
            mouse_state["last_x"] = float(xpos)
            mouse_state["last_y"] = float(ypos)
            if mouse_state["left"]:
                camera.on_mouse_orbit(dx, dy)
            elif mouse_state["right"]:
                camera.on_mouse_pan(dx, dy)

        def scroll_callback(_win: Any, _xoffset: float, yoffset: float) -> None:
            camera.on_mouse_scroll(float(yoffset))

        def window_focus_callback(_win: Any, focused: int) -> None:
            is_focused = bool(focused)
            controller.on_focus_change(is_focused)
            if not is_focused:
                mouse_state["left"] = False
                mouse_state["right"] = False

        glfw.set_key_callback(window, key_callback)
        glfw.set_mouse_button_callback(window, mouse_button_callback)
        glfw.set_cursor_pos_callback(window, cursor_pos_callback)
        glfw.set_scroll_callback(window, scroll_callback)
        glfw.set_window_focus_callback(window, window_focus_callback)

        paused = False
        full_help = False
        wall_start = time.perf_counter()
        last_step_wall = wall_start
        accumulator = 0.0
        frames_rendered = 0
        latencies_ms: list[float] = []

        # Perform one initial tick so HUD has live telemetry immediately
        last_tel = runtime.step(ControlInput())
        latencies_ms.append(last_tel.step_ms)

        while not glfw.window_should_close(window):
            now = time.perf_counter()
            if auto_exit_s is not None and (now - wall_start) >= float(auto_exit_s):
                break

            glfw.poll_events()
            ui = controller.consume_ui_actions()
            if ui["quit"]:
                glfw.set_window_should_close(window, True)
                break
            if ui["toggle_pause"]:
                paused = not paused
            if ui["toggle_hud"]:
                full_help = not full_help
            if ui["cycle_camera"]:
                camera.cycle_mode()
            if ui["reset"]:
                runtime.reset()
                controller.reset()
                camera.reset(
                    torso_pos=runtime.world.data.subtree_com[torso_id],
                    yaw_rad=float(qpos_yaw(runtime.world.data.qpos)),
                    floor_z=floor_z,
                )
                last_tel = runtime.step(ControlInput())

            dt_wall = min(0.10, now - last_step_wall)
            last_step_wall = now
            if not paused:
                accumulator += dt_wall
                substeps_done = 0
                while accumulator >= POLICY_DT and substeps_done < 3:
                    ctrl = controller.step(POLICY_DT)
                    last_tel = runtime.step(ctrl)
                    latencies_ms.append(last_tel.step_ms)
                    camera.update(
                        torso_com=runtime.world.data.subtree_com[torso_id],
                        torso_vel_xy=runtime.world.data.qvel[:2],
                        heading_yaw_rad=float(qpos_yaw(runtime.world.data.qpos)),
                        state=last_tel.state,
                        dt=POLICY_DT,
                        model=model,
                    )
                    accumulator -= POLICY_DT
                    substeps_done += 1
            else:
                camera._apply_to_mjv(model=model)

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            if fb_w > 0 and fb_h > 0:
                vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
                tl, bl = build_hud_overlay(
                    last_tel,
                    camera=camera,
                    active_keys=controller.active_keys_label(),
                    paused=paused,
                    full_help=full_help,
                    corner=corner,
                    scene=scene_name,
                )
                _render_scene_and_hud(
                    model,
                    runtime.world.data,
                    mjv_scene,
                    mjv_opt,
                    camera.mjv_camera,
                    mjr_ctx,
                    vp,
                    tl,
                    bl,
                    paused=paused,
                )
                glfw.swap_buffers(window)
                frames_rendered += 1

        elapsed_wall = time.perf_counter() - wall_start
        lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
        summary = {
            "mode": "windowed_glfw",
            "corner": corner,
            "scene": scene_name,
            "wall_s": round(elapsed_wall, 3),
            "ticks": runtime.tick_count,
            "frames_rendered": frames_rendered,
            "final_state": last_tel.state.value,
            "final_up_z": round(last_tel.up_z, 4),
            "latency_ms": {
                "mean": round(float(lat.mean()), 3),
                "p99": round(float(np.percentile(lat, 99)), 3),
                "max": round(float(lat.max()), 3),
            },
            "pass": bool(frames_rendered > 0 and runtime.tick_count > 0),
        }
        if out_json is not None:
            write_json(Path(out_json), summary)
        return summary
    finally:
        if mjr_ctx is not None:
            mjr_ctx.free()
        if window is not None:
            glfw.destroy_window(window)
        glfw.terminate()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Goose V0.3R3 280 V2 — Game-Ready 3C Zero-Conflict Custom GLFW MuJoCo Teleop",
    )
    add_runtime_args(parser)
    parser.add_argument("--headless", action="store_true", help="Run deterministic scripted teleop without X11 window")
    parser.add_argument("--script", type=str, default="combo", help="Headless script ('combo' or path to JSON)")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON telemetry/verification receipt path")
    parser.add_argument("--record-mp4", type=Path, default=None, help="Record 1x game-HUD EGL MP4 (headless mode)")
    parser.add_argument("--auto-exit-s", type=float, default=None, help="Exit cleanly after N seconds")
    parser.add_argument("--width", type=int, default=None, help="Viewport width (default 960 headless / 1280 windowed)")
    parser.add_argument("--height", type=int, default=None, help="Viewport height (default 540 headless / 720 windowed)")
    parser.add_argument("--fps", type=int, default=25, help="Headless MP4 frame rate (default 25)")
    parser.add_argument("--write-manifest", action="store_true", help="Write/refresh release/manifest.json before running")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.headless and args.record_mp4 is not None:
        os.environ.setdefault("MUJOCO_GL", "egl")

    registry = resolve_skill_registry(
        manifest_path=args.manifest,
        use_manifest=not args.no_manifest,
        walk_onnx=args.walk_onnx,
        run_onnx=args.run_onnx,
        standup_onnx=args.standup_onnx,
        pickup_onnx=args.pickup_onnx,
        squat_manifest=args.squat_manifest,
        prefer_stately_walk=args.prefer_stately_walk,
    )
    if args.write_manifest:
        write_release_manifest(registry)

    world = build_runtime_world(
        corner=args.corner,
        scene=args.scene,
        cargo=args.cargo,
        cf_implicit_beak_kd=args.cf_implicit_beak_kd,
    )
    runtime = UnifiedRuntime(
        world,
        registry,
        auto_fall_enabled=not args.no_auto_fall,
    )

    if args.headless:
        w = args.width if args.width is not None else 960
        h = args.height if args.height is not None else 540
        res = run_headless_script(
            runtime,
            script=args.script,
            corner=args.corner,
            scene_name=args.scene,
            out_json=args.out_json,
            record_mp4=args.record_mp4,
            auto_exit_s=args.auto_exit_s,
            width=w,
            height=h,
            fps=args.fps,
        )
        print(
            f"[headless] ticks={res['total_ticks']} falls={res['falls']} "
            f"blend_max={res['max_blend_delta_rad']:.4f}rad "
            f"p99={res['latency_ms']['p99']:.2f}ms pass={res['pass']}",
            flush=True,
        )
        return 0 if res["pass"] else 1

    w = args.width if args.width is not None else 1280
    h = args.height if args.height is not None else 720
    res = run_windowed_teleop(
        runtime,
        corner=args.corner,
        scene_name=args.scene,
        width=w,
        height=h,
        auto_exit_s=args.auto_exit_s,
        out_json=args.out_json,
    )
    print(
        f"[glfw] wall={res['wall_s']}s ticks={res['ticks']} frames={res['frames_rendered']} "
        f"p99={res['latency_ms']['p99']:.2f}ms pass={res['pass']}",
        flush=True,
    )
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
