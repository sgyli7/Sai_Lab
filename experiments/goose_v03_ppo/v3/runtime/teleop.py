"""Zero-conflict 3C + RUA custom GLFW MuJoCo teleop for Goose V0.3R3 V3 (100 Hz implicit-PD).

HARD ARCHITECTURAL INVARIANT:
- Standalone custom GLFW window + mujoco.MjvScene / MjvCamera / MjvOption / MjrContext /
  mjv_updateScene / mjr_render / mjr_overlay loop.
- NEVER imports or uses MuJoCo's built-in passive viewer so 0% of viewer default hotkeys
  (Space, Tab, A, D, E, Q, C, R, etc.) conflict with gameplay controls.
- Pause uses P (HUD displays 'PAUSED -- Press P to Resume' in ASCII so MuJoCo's bitmap
  font renders cleanly without missing-glyph artifacts).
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
import time
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image

from ...plant import write_json
from ..abi import (
    V3_HEIGHT_SCAN_MIN_M,
    V3_POLICY_DT,
    V3_TERRAIN_FLOOR_GROUP,
    V3SafetyConfig,
    V3Telemetry,
)
from ..terrain_arena import (
    FLOOR_Z_BASE,
    V3_ALL_TILES,
    V3_PLAYGROUND_TILES,
    V3_TERRAIN_CATEGORIES,
    V3CPUTerrainWorld,
)
from .dual_runner import (
    DualPolicyCerebellumRunner,
    build_v3_world,
    qpos_yaw_rad,
)

# ---------------------------------------------------------------------------
# C1 — Critically-Damped Non-Bobbing Follow Camera with V3 Terrain Anti-Clip
# ---------------------------------------------------------------------------

CAMERA_MODES = ("chase_follow", "free_orbit", "close_inspection")

CAM_DIST_STAND = 1.45
CAM_DIST_LOCO = 1.65
CAM_DIST_CROUCH = 1.25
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


def _raycast_floor_z(
    model: mujoco.MjModel,
    data: mujoco.MjData | None,
    x: float,
    y: float,
    ref_z: float,
    fallback_z: float = FLOOR_Z_BASE,
) -> float:
    """Query local V3 floor surface Z at (x, y) ignoring overhangs and robot geoms."""
    if data is None:
        return float(fallback_z)
    pnt = np.array([float(x), float(y), float(ref_z) + 2.5], dtype=np.float64)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[V3_TERRAIN_FLOOR_GROUP] = 1
    geomid = np.empty(1, dtype=np.int32)
    dist = float(mujoco.mj_ray(model, data, pnt, ray_dir, geomgroup, True, -1, geomid))
    if dist < 0.0:
        return float(fallback_z)
    return float(pnt[2] - dist)


class V3FollowCamera:
    """3C game camera: critically-damped XY spring, heavy Z low-pass, V3 terrain anti-clip."""

    def __init__(self, *, mode: str = "chase_follow", floor_z: float = FLOOR_Z_BASE) -> None:
        if mode not in CAMERA_MODES:
            raise ValueError(f"Unknown camera mode {mode!r}; expected one of {CAMERA_MODES}")
        self.mode = mode
        self.floor_z = float(floor_z)
        self.initialized = False

        self.lookat_xy = np.zeros(2, dtype=np.float64)
        self.vel_xy = np.zeros(2, dtype=np.float64)
        self.lookat_z = 0.14
        self.lookahead_xy = np.zeros(2, dtype=np.float64)

        self.distance = CAM_DIST_STAND
        self.user_zoom_offset = 0.0
        self.base_azimuth_deg = 0.0
        self.orbit_yaw_offset_deg = -15.0
        self.elevation_deg = -15.0
        self.pan_offset = np.zeros(3, dtype=np.float64)

        self.mjv_camera = mujoco.MjvCamera()
        self.mjv_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._apply_to_mjv(model=None, data=None)

    def reset(
        self,
        *,
        torso_pos: np.ndarray | None = None,
        yaw_rad: float = 0.0,
        floor_z: float | None = None,
    ) -> None:
        if floor_z is not None:
            self.floor_z = float(floor_z)
        self.vel_xy[:] = 0.0
        self.lookahead_xy[:] = 0.0
        self.user_zoom_offset = 0.0
        self.orbit_yaw_offset_deg = -15.0
        self.elevation_deg = -15.0
        self.pan_offset[:] = 0.0
        self.distance = CAM_DIST_STAND
        if torso_pos is not None:
            pos = np.asarray(torso_pos, dtype=np.float64)
            self.lookat_xy[:] = pos[:2]
            self.lookat_z = float(pos[2]) + 0.06
            self.base_azimuth_deg = math.degrees(yaw_rad)
            self.initialized = True
        else:
            self.initialized = False
        self._apply_to_mjv(model=None, data=None)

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

    def _target_distance(self, policy_mode: str, target_com_height: float) -> float:
        if self.mode == "close_inspection":
            base = CAM_DIST_CLOSE
        elif target_com_height < 0.26:
            base = CAM_DIST_CROUCH
        elif policy_mode == "locomotion":
            base = CAM_DIST_LOCO
        else:
            base = CAM_DIST_STAND
        return float(np.clip(base + self.user_zoom_offset, CAM_MIN_DIST, CAM_MAX_DIST))

    def update(
        self,
        torso_com: np.ndarray,
        torso_vel_xy: np.ndarray,
        heading_yaw_rad: float,
        policy_mode: str,
        target_com_height: float = 0.326,
        dt: float = V3_POLICY_DT,
        *,
        model: mujoco.MjModel | None = None,
        data: mujoco.MjData | None = None,
        floor_z: float | None = None,
    ) -> mujoco.MjvCamera:
        """Advance critically-damped XY spring, heavy Z low-pass, and anti-floor-clip."""
        if floor_z is not None:
            self.floor_z = float(floor_z)
        com = np.asarray(torso_com, dtype=np.float64)
        vel_xy = np.asarray(torso_vel_xy, dtype=np.float64)
        target_z = float(com[2]) + (0.02 if target_com_height < 0.26 else 0.06)

        if not self.initialized:
            self.lookat_xy[:] = com[:2]
            self.vel_xy[:] = 0.0
            self.lookat_z = target_z
            self.base_azimuth_deg = math.degrees(heading_yaw_rad)
            self.distance = self._target_distance(policy_mode, target_com_height)
            self.initialized = True
        else:
            raw_la = 0.32 * vel_xy
            la_norm = float(np.linalg.norm(raw_la))
            if la_norm > 0.35:
                raw_la *= 0.35 / la_norm
            if self.mode == "close_inspection":
                raw_la *= 0.25
            alpha_la = dt / (CAM_TAU_LOOKAHEAD_S + dt)
            self.lookahead_xy += alpha_la * (raw_la - self.lookahead_xy)

            target_xy = com[:2] + self.lookahead_xy
            omega = CAM_SPRING_OMEGA_XY
            diff = self.lookat_xy - target_xy
            exp_term = math.exp(-omega * dt)
            new_diff = (diff + (self.vel_xy + omega * diff) * dt) * exp_term
            new_vel = (self.vel_xy - omega * (self.vel_xy + omega * diff) * dt) * exp_term
            self.lookat_xy[:] = target_xy + new_diff
            self.vel_xy[:] = new_vel

            alpha_z = dt / (CAM_TAU_Z_S + dt)
            self.lookat_z += alpha_z * (target_z - self.lookat_z)

            target_dist = self._target_distance(policy_mode, target_com_height)
            alpha_d = dt / (CAM_TAU_DIST_S + dt)
            self.distance += alpha_d * (target_dist - self.distance)

            if self.mode == "chase_follow":
                desired_az = math.degrees(heading_yaw_rad)
                err = _wrap_angle_deg(desired_az - self.base_azimuth_deg)
                alpha_yaw = dt / (CAM_TAU_YAW_S + dt)
                self.base_azimuth_deg = _wrap_angle_deg(self.base_azimuth_deg + alpha_yaw * err)

        return self._apply_to_mjv(model=model, data=data)

    def _apply_to_mjv(
        self,
        *,
        model: mujoco.MjModel | None,
        data: mujoco.MjData | None,
    ) -> mujoco.MjvCamera:
        cam = self.mjv_camera
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = _wrap_angle_deg(self.base_azimuth_deg + self.orbit_yaw_offset_deg)
        cam.distance = float(np.clip(self.distance, CAM_MIN_DIST, CAM_MAX_DIST))
        cam.lookat[0] = float(self.lookat_xy[0] + self.pan_offset[0])
        cam.lookat[1] = float(self.lookat_xy[1] + self.pan_offset[1])
        cam.lookat[2] = float(self.lookat_z + self.pan_offset[2])
        cam.elevation = float(np.clip(self.elevation_deg, -85.0, 30.0))

        eye = camera_eye_position(cam)
        local_floor = self.floor_z
        if model is not None and data is not None:
            local_floor = max(
                local_floor,
                _raycast_floor_z(
                    model,
                    data,
                    float(eye[0]),
                    float(eye[1]),
                    float(cam.lookat[2]),
                    fallback_z=self.floor_z,
                ),
            )
        min_eye_z = local_floor + CAM_FLOOR_CLEARANCE_M
        if eye[2] < min_eye_z:
            max_sin_el = (float(cam.lookat[2]) - min_eye_z) / max(float(cam.distance), 1e-6)
            if max_sin_el >= -math.sin(math.radians(85.0)):
                clamped_sin = float(np.clip(max_sin_el, -math.sin(math.radians(85.0)), 1.0))
                cam.elevation = min(float(cam.elevation), math.degrees(math.asin(clamped_sin)))
            else:
                cam.elevation = -85.0
            eye_post = camera_eye_position(cam)
            if eye_post[2] < min_eye_z:
                cam.lookat[2] += float(min_eye_z - eye_post[2]) + 1e-4

        return cam


# ---------------------------------------------------------------------------
# C2 — V3 Zero-Conflict Control Map, Blind Toggle, Crouch +/- & Terrain Keys
# ---------------------------------------------------------------------------

WALK_FWD_SPEED = 0.45
WALK_BACK_SPEED = -0.35
RUN_SPRINT_SPEED = 0.85
TURN_RATE_RAD_S = 0.60
SPRINT_TURN_CLAMP_RAD_S = 0.25
STRAFE_SPEED = 0.25

VX_ACCEL_RATE = 2.0
VX_DECEL_RATE = 3.2
VY_ACCEL_RATE = 1.6
WZ_ACCEL_RATE = 3.5
NECK_SLEW_RATE = 1.6

NOMINAL_COM_HEIGHT_M = 0.326
CROUCH_PRESET_HEIGHT_M = 0.220
HEIGHT_STEP_M = 0.015
HEIGHT_SLEW_RATE = 0.12
BEAK_OPEN_RAD = -0.45

FALL_PUSH_TICKS = 10
FALL_PUSH_ROLL_TORQUE_NM = 56.0

MOVEMENT_KEYS = frozenset(("W", "S", "A", "D", "Q", "E"))
NECK_KEYS = frozenset(("LEFT", "RIGHT", "UP", "DOWN", "I", "K", "U", "O"))
_KEY_DISPLAY_ORDER = (
    "SHIFT",
    "W",
    "S",
    "A",
    "D",
    "Q",
    "E",
    "PLUS",
    "MINUS",
    "C",
    "7",
    "G",
    "J",
    "B",
    "F",
    "X",
    "T",
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "I",
    "K",
    "U",
    "O",
)

V3_TELEOP_TILES: tuple[str, ...] = V3_TERRAIN_CATEGORIES + V3_PLAYGROUND_TILES

# Note: digit '7' is strictly reserved for [7] Stand Hold (never clobbered by terrain keys).
# All 13 tiles are reachable via clickable [<] Terrain [>] on the Action Dock and [ / ] / T / F2-F4.
TERRAIN_DIRECT_KEYS: dict[str, int] = {
    "1": 0,
    "2": 1,
    "3": 2,
    "4": 3,
    "5": 4,
    "6": 5,
    "8": 7,
    "9": 8,
    "0": 9,
    "F2": 10,
    "F3": 11,
    "F4": 12,
}


def _slew_toward(current: float, target: float, max_step: float) -> float:
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + math.copysign(max_step, delta)


@dataclass
class V3ControlInput:
    """Per-50Hz-tick high-level teleop control vector for DualPolicyCerebellumRunner."""

    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    sprint: bool = False
    crouch: bool = False
    target_com_height: float = NOMINAL_COM_HEIGHT_M
    extero_valid: float = 1.0
    upper_6dof: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    manual_neck_active: bool = False
    beak_open: bool = False
    request_stand_hold: bool = False
    request_pickup_toggle: bool = False
    request_standup: bool = False
    request_fall_push: bool = False
    terrain_delta: int = 0
    terrain_index: int | None = None


class V3TeleopInputController:
    """Zero-conflict key-state -> V3ControlInput mapper (P pause, B blind, C squat, 7 stand hold, G pickup, J beak)."""

    def __init__(
        self,
        *,
        initial_extero_valid: float = 1.0,
        safety: V3SafetyConfig | None = None,
    ) -> None:
        self.safety = safety or V3SafetyConfig()
        self.pressed: set[str] = set()
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.target_com_height = float(self.safety.nominal_com_height_m)
        self.extero_valid = 1.0 if float(initial_extero_valid) > 0.5 else 0.0
        self.crouch_active = False
        self.stand_hold_active = False
        self.pickup_active = False
        self.beak_open = False

        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self.neck_mid_pitch = 0.0
        self.head_pitch = 0.0
        self.head_roll = 0.0
        self.manual_neck_latched = False

        self._pending_stand_hold = False
        self._pending_pickup_toggle = False
        self._pending_standup = False
        self._pending_fall_push = False
        self._pending_cam_cycle = False
        self._pending_hud_toggle = False
        self._pending_pause_toggle = False
        self._pending_reset = False
        self._pending_quit = False
        self._pending_terrain_delta = 0
        self._pending_terrain_index: int | None = None
        self._pending_reload = False

    def reset(self, *, keep_extero: bool = True) -> None:
        saved_extero = self.extero_valid
        self.pressed.clear()
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.target_com_height = float(self.safety.nominal_com_height_m)
        self.extero_valid = saved_extero if keep_extero else 1.0
        self.crouch_active = False
        self.stand_hold_active = False
        self.pickup_active = False
        self.beak_open = False
        self.neck_yaw = 0.0
        self.neck_pitch = 0.0
        self.neck_mid_pitch = 0.0
        self.head_pitch = 0.0
        self.head_roll = 0.0
        self.manual_neck_latched = False
        self._pending_stand_hold = False
        self._pending_pickup_toggle = False
        self._pending_standup = False
        self._pending_fall_push = False
        self._pending_cam_cycle = False
        self._pending_hud_toggle = False
        self._pending_pause_toggle = False
        self._pending_reset = False
        self._pending_quit = False
        self._pending_terrain_delta = 0
        self._pending_terrain_index = None
        self._pending_reload = False

    def on_focus_change(self, focused: bool) -> None:
        """Clear all held keys on focus loss so nothing sticks."""
        if not focused:
            self.pressed.clear()

    def _clamp_height(self, h: float) -> float:
        return float(
            np.clip(h, self.safety.min_com_height_m, self.safety.max_com_height_m)
        )

    def on_key_event(self, key: str, is_down: bool, *, is_repeat: bool = False) -> None:
        key = key.upper()
        if is_down:
            self.pressed.add(key)
            if key in MOVEMENT_KEYS:
                self.stand_hold_active = False
            if not is_repeat:
                if key == "P":
                    self._pending_pause_toggle = True
                elif key == "B":
                    self.extero_valid = 0.0 if self.extero_valid > 0.5 else 1.0
                elif key == "PLUS":
                    self.target_com_height = self._clamp_height(self.target_com_height + HEIGHT_STEP_M)
                    self.crouch_active = bool(self.target_com_height < 0.27)
                elif key == "MINUS":
                    self.target_com_height = self._clamp_height(self.target_com_height - HEIGHT_STEP_M)
                    self.crouch_active = bool(self.target_com_height < 0.27)
                elif key == "C":
                    self.stand_hold_active = False
                    if self.target_com_height > 0.27:
                        self.target_com_height = self._clamp_height(CROUCH_PRESET_HEIGHT_M)
                        self.crouch_active = True
                    else:
                        self.target_com_height = self._clamp_height(self.safety.nominal_com_height_m)
                        self.crouch_active = False
                elif key == "7":
                    # Explicit [7] Stand Hold: bilateral stand distinct from emergency StandUp (F)
                    self._pending_stand_hold = True
                    self.stand_hold_active = True
                    self.crouch_active = False
                    self.pickup_active = False
                    self.beak_open = False
                    self.target_com_height = self._clamp_height(self.safety.nominal_com_height_m)
                    self.vx = 0.0
                    self.vy = 0.0
                    self.wz = 0.0
                elif key == "G":
                    self.stand_hold_active = False
                    self.pickup_active = not self.pickup_active
                    self._pending_pickup_toggle = True
                elif key == "J":
                    self.beak_open = not self.beak_open
                elif key == "F":
                    self._pending_standup = True
                    self.stand_hold_active = False
                    self.crouch_active = False
                    self.pickup_active = False
                    self.beak_open = False
                elif key == "X":
                    self._pending_fall_push = True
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
                elif key == "F5":
                    self._pending_reload = True
                elif key == "R":
                    self._pending_reset = True
                elif key == "ESC":
                    self._pending_quit = True
                elif key in ("T", "NEXT_TERRAIN"):
                    self._pending_terrain_delta += 1
                elif key == "PREV_TERRAIN":
                    self._pending_terrain_delta -= 1
                elif key in TERRAIN_DIRECT_KEYS:
                    self._pending_terrain_index = TERRAIN_DIRECT_KEYS[key]
        else:
            self.pressed.discard(key)

    def consume_ui_actions(self) -> dict[str, Any]:
        actions = {
            "cycle_camera": self._pending_cam_cycle,
            "toggle_hud": self._pending_hud_toggle,
            "toggle_pause": self._pending_pause_toggle,
            "reset": self._pending_reset,
            "quit": self._pending_quit,
            "reload_policies": self._pending_reload,
            "terrain_delta": self._pending_terrain_delta,
            "terrain_index": self._pending_terrain_index,
        }
        self._pending_cam_cycle = False
        self._pending_hud_toggle = False
        self._pending_pause_toggle = False
        self._pending_reset = False
        self._pending_quit = False
        self._pending_reload = False
        self._pending_terrain_delta = 0
        self._pending_terrain_index = None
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

        fwd_axis = (1 if w else 0) - (1 if s else 0)
        turn_axis = (1 if a else 0) - (1 if d else 0)
        strafe_axis = (1 if q else 0) - (1 if e else 0)

        sprint = bool(shift and fwd_axis > 0)
        if sprint:
            target_vx = RUN_SPRINT_SPEED
            target_vy = 0.0
            target_wz = float(
                np.clip(turn_axis * TURN_RATE_RAD_S, -SPRINT_TURN_CLAMP_RAD_S, SPRINT_TURN_CLAMP_RAD_S)
            )
        else:
            target_vx = WALK_FWD_SPEED if fwd_axis > 0 else (WALK_BACK_SPEED if fwd_axis < 0 else 0.0)
            target_vy = float(strafe_axis) * STRAFE_SPEED
            target_wz = float(turn_axis) * TURN_RATE_RAD_S
        return target_vx, target_vy, target_wz, sprint

    def step(self, dt: float = V3_POLICY_DT) -> V3ControlInput:
        """Advance damped velocity ramps, crouch height slew, and 5-axis neck targets."""
        target_vx, target_vy, target_wz, sprint = self.compute_target_velocities()

        vx_rate = VX_ACCEL_RATE if abs(target_vx) > abs(self.vx) else VX_DECEL_RATE
        self.vx = _slew_toward(self.vx, target_vx, vx_rate * dt)
        self.vy = _slew_toward(self.vy, target_vy, VY_ACCEL_RATE * dt)
        self.wz = _slew_toward(self.wz, target_wz, WZ_ACCEL_RATE * dt)

        h_dir = (1 if "PLUS" in self.pressed else 0) - (1 if "MINUS" in self.pressed else 0)
        if h_dir != 0:
            self.target_com_height = self._clamp_height(
                self.target_com_height + h_dir * HEIGHT_SLEW_RATE * dt
            )
            self.crouch_active = bool(self.target_com_height < 0.27)

        if sprint:
            self.stand_hold_active = False
            self.crouch_active = False
            self.pickup_active = False
            self.target_com_height = self._clamp_height(self.safety.nominal_com_height_m)

        yaw_in = (1 if "LEFT" in self.pressed else 0) - (1 if "RIGHT" in self.pressed else 0)
        hpitch_in = (1 if "DOWN" in self.pressed else 0) - (1 if "UP" in self.pressed else 0)
        npitch_in = (1 if "K" in self.pressed else 0) - (1 if "I" in self.pressed else 0)
        hroll_in = (1 if "U" in self.pressed else 0) - (1 if "O" in self.pressed else 0)

        any_neck_key = bool(self.pressed & NECK_KEYS)
        if any_neck_key:
            self.manual_neck_latched = True
            self.neck_yaw = float(np.clip(self.neck_yaw + yaw_in * NECK_SLEW_RATE * dt, -0.35, 0.35))
            self.head_pitch = float(np.clip(self.head_pitch + hpitch_in * NECK_SLEW_RATE * dt, -0.35, 0.35))
            self.neck_pitch = float(
                np.clip(self.neck_pitch + (npitch_in + 0.35 * hpitch_in) * NECK_SLEW_RATE * dt, -0.30, 0.30)
            )
            self.neck_mid_pitch = float(
                np.clip(self.neck_mid_pitch + 0.70 * npitch_in * NECK_SLEW_RATE * dt, -0.25, 0.18)
            )
            self.head_roll = float(np.clip(self.head_roll + hroll_in * NECK_SLEW_RATE * dt, -0.25, 0.25))

        manual_neck_active = bool(any_neck_key or self.manual_neck_latched)
        beak_cmd = float(BEAK_OPEN_RAD) if self.beak_open else 0.0
        upper_6dof = (
            self.neck_yaw if manual_neck_active else 0.0,
            self.neck_pitch if manual_neck_active else 0.0,
            self.neck_mid_pitch if manual_neck_active else 0.0,
            self.head_pitch if manual_neck_active else 0.0,
            self.head_roll if manual_neck_active else 0.0,
            beak_cmd,
        )

        req_stand_hold = self._pending_stand_hold
        req_pickup = self._pending_pickup_toggle
        req_standup = self._pending_standup
        req_fall = self._pending_fall_push
        self._pending_stand_hold = False
        self._pending_pickup_toggle = False
        self._pending_standup = False
        self._pending_fall_push = False

        return V3ControlInput(
            vx=self.vx,
            vy=self.vy,
            vyaw=self.wz,
            sprint=sprint,
            crouch=self.crouch_active,
            target_com_height=self.target_com_height,
            extero_valid=self.extero_valid,
            upper_6dof=upper_6dof,
            manual_neck_active=manual_neck_active,
            beak_open=self.beak_open,
            request_stand_hold=req_stand_hold,
            request_pickup_toggle=req_pickup,
            request_standup=req_standup,
            request_fall_push=req_fall,
        )


# ---------------------------------------------------------------------------
# C3 — MicroDuck-Aligned Clickable On-Screen Action Dock (ASCII + Mouse Hit-Test)
# ---------------------------------------------------------------------------

ACTION_DOCK_BUTTON_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("crouch", "C", "[C] Squat/Rise", "teal"),
    ("stand_hold", "7", "[7] Stand Hold", "teal"),
    ("pickup", "G", "[G] PickUp/Place", "teal"),
    ("beak", "J", "[J] Beak Open/Close", "teal"),
    ("standup", "F", "[F] Emergency StandUp", "amber"),
    ("fall_push", "X", "[X] Push Fall", "red"),
    ("blind", "B", "[B] Blind/Perc", "amber"),
    ("reset", "R", "[R] Reset", "neutral"),
)


@dataclass(frozen=True)
class ActionDockButton:
    """Clickable button rect in framebuffer bottom-left pixel coordinates (matching MjrRect)."""

    action_id: str
    hotkey: str
    label: str
    left: int
    bottom: int
    width: int
    height: int
    accent: str = "neutral"

    def contains(self, fb_x: float, fb_y_bottom: float) -> bool:
        return (
            self.left <= fb_x <= self.left + self.width
            and self.bottom <= fb_y_bottom <= self.bottom + self.height
        )

    def to_mjr_rect(self) -> mujoco.MjrRect:
        return mujoco.MjrRect(int(self.left), int(self.bottom), int(self.width), int(self.height))


def _format_dock_terrain_label(tile_id: str) -> str:
    if tile_id in V3_TELEOP_TILES:
        idx = V3_TELEOP_TILES.index(tile_id) + 1
        prefix = f"{idx}/{len(V3_TELEOP_TILES)} "
    else:
        prefix = ""
    short = tile_id.replace("stepping_stones_beams", "step_stones").replace("friction_compliance", "fric_comp")
    short = short.replace("sensor_actuator_dr", "sensor_dr").replace("open_rough_flat", "open_rough")
    short = short.replace("standup_clutter", "clutter").replace("dynamic_perturb", "dyn_pert")
    raw = f"{prefix}{short}"
    return raw[:18]


class V3ActionDock:
    """MicroDuck-aligned right-side clickable Action Dock using native MuJoCo mjr_rectangle/mjr_text."""

    def __init__(self) -> None:
        self.panel_rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # left, bottom, width, height
        self.buttons: list[ActionDockButton] = []
        self.hovered_id: str | None = None
        self._last_fb_size: tuple[int, int] = (0, 0)
        self._last_tile_id: str = ""

    @staticmethod
    def window_to_fb_bottom_left(
        cx: float,
        cy: float,
        *,
        win_w: int,
        win_h: int,
        fb_w: int,
        fb_h: int,
    ) -> tuple[float, float]:
        """Convert GLFW top-left window cursor coordinates to MuJoCo bottom-left framebuffer coords."""
        sx = float(fb_w) / float(max(1, win_w))
        sy = float(fb_h) / float(max(1, win_h))
        return float(cx) * sx, float(fb_h) - float(cy) * sy

    def layout(
        self,
        fb_width: int,
        fb_height: int,
        *,
        tile_id: str = "flat_micro",
    ) -> tuple[tuple[int, int, int, int], list[ActionDockButton]]:
        """Compute responsive top-right Action Dock panel and clickable button rects."""
        fb_w = max(320, int(fb_width))
        fb_h = max(240, int(fb_height))
        margin = 12
        pad = 8
        dock_w = min(244, max(196, int(fb_w * 0.20)))
        header_h = 22
        row_h = 28 if fb_h >= 540 else 22
        gap = 5 if fb_h >= 540 else 3

        n_rows = 1 + len(ACTION_DOCK_BUTTON_SPECS)  # terrain strip + 8 action buttons
        panel_h = pad * 2 + header_h + gap + n_rows * row_h + (n_rows - 1) * gap
        panel_h = min(panel_h, fb_h - 2 * margin)
        panel_left = max(margin, fb_w - dock_w - margin)
        panel_bottom = max(margin, fb_h - margin - panel_h)
        self.panel_rect = (panel_left, panel_bottom, dock_w, panel_h)

        inner_left = panel_left + pad
        inner_w = max(80, dock_w - 2 * pad)
        cur_top = panel_bottom + panel_h - pad - header_h - gap

        btns: list[ActionDockButton] = []

        # Row 0: Clickable [<] Terrain [>] strip
        row_bottom = cur_top - row_h
        arrow_w = 34
        mid_gap = 4
        mid_w = max(48, inner_w - 2 * arrow_w - 2 * mid_gap)
        terrain_lbl = _format_dock_terrain_label(tile_id)
        btns.append(
            ActionDockButton(
                action_id="terrain_prev",
                hotkey="PREV_TERRAIN",
                label="[<]",
                left=inner_left,
                bottom=row_bottom,
                width=arrow_w,
                height=row_h,
                accent="neutral",
            )
        )
        btns.append(
            ActionDockButton(
                action_id="terrain_label",
                hotkey="NEXT_TERRAIN",
                label=terrain_lbl,
                left=inner_left + arrow_w + mid_gap,
                bottom=row_bottom,
                width=mid_w,
                height=row_h,
                accent="neutral",
            )
        )
        btns.append(
            ActionDockButton(
                action_id="terrain_next",
                hotkey="NEXT_TERRAIN",
                label="[>]",
                left=inner_left + arrow_w + mid_gap + mid_w + mid_gap,
                bottom=row_bottom,
                width=arrow_w,
                height=row_h,
                accent="neutral",
            )
        )
        cur_top = row_bottom - gap

        # Rows 1..8: Action buttons
        for action_id, hotkey, label, accent in ACTION_DOCK_BUTTON_SPECS:
            row_bottom = cur_top - row_h
            btns.append(
                ActionDockButton(
                    action_id=action_id,
                    hotkey=hotkey,
                    label=label,
                    left=inner_left,
                    bottom=row_bottom,
                    width=inner_w,
                    height=row_h,
                    accent=accent,
                )
            )
            cur_top = row_bottom - gap

        self.buttons = btns
        self._last_fb_size = (fb_w, fb_h)
        self._last_tile_id = tile_id
        return self.panel_rect, list(btns)

    def contains_point(self, fb_x: float, fb_y_bottom: float) -> bool:
        pl, pb, pw, ph = self.panel_rect
        if pw > 0 and ph > 0 and (pl <= fb_x <= pl + pw) and (pb <= fb_y_bottom <= pb + ph):
            return True
        return any(btn.contains(fb_x, fb_y_bottom) for btn in self.buttons)

    def hit_test(self, fb_x: float, fb_y_bottom: float) -> ActionDockButton | None:
        for btn in self.buttons:
            if btn.contains(fb_x, fb_y_bottom):
                return btn
        return None

    def set_hover(self, fb_x: float, fb_y_bottom: float) -> str | None:
        btn = self.hit_test(fb_x, fb_y_bottom)
        self.hovered_id = btn.action_id if btn is not None else None
        return self.hovered_id

    def handle_mouse_click(
        self,
        fb_x: float,
        fb_y_bottom: float,
        controller: V3TeleopInputController,
    ) -> ActionDockButton | None:
        """Dispatch matching hotkey on button hit; returns the hit button or None."""
        btn = self.hit_test(fb_x, fb_y_bottom)
        if btn is None:
            return None
        controller.on_key_event(btn.hotkey, True, is_repeat=False)
        controller.on_key_event(btn.hotkey, False, is_repeat=False)
        return btn

    @staticmethod
    def _button_colors(
        btn: ActionDockButton,
        *,
        active: bool,
        hovered: bool,
    ) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float]]:
        if active:
            if btn.accent == "amber":
                fill = (0.72, 0.40, 0.08, 0.94)
                border = (0.98, 0.72, 0.28, 1.0)
            elif btn.accent == "red":
                fill = (0.68, 0.18, 0.18, 0.94)
                border = (0.98, 0.46, 0.46, 1.0)
            else:
                fill = (0.10, 0.48, 0.42, 0.94)
                border = (0.34, 0.90, 0.78, 1.0)
            text_rgb = (1.0, 1.0, 1.0)
        elif hovered:
            fill = (0.24, 0.30, 0.42, 0.94)
            border = (0.58, 0.76, 0.98, 1.0)
            text_rgb = (1.0, 1.0, 1.0)
        else:
            if btn.accent == "red":
                fill = (0.28, 0.14, 0.15, 0.88)
                border = (0.56, 0.28, 0.30, 0.95)
            elif btn.accent == "amber":
                fill = (0.27, 0.20, 0.12, 0.88)
                border = (0.58, 0.42, 0.22, 0.95)
            else:
                fill = (0.14, 0.17, 0.22, 0.88)
                border = (0.34, 0.40, 0.50, 0.95)
            text_rgb = (0.93, 0.95, 0.98)
        return border, fill, text_rgb

    def render(
        self,
        ctx: mujoco.MjrContext,
        viewport: mujoco.MjrRect,
        *,
        tile_id: str,
        states: Mapping[str, bool] | None = None,
    ) -> None:
        """Render the Action Dock backdrop, terrain strip, and 8 clickable buttons."""
        self.layout(viewport.width, viewport.height, tile_id=tile_id)
        active_map = states or {}

        pl, pb, pw, ph = self.panel_rect
        outer_panel = mujoco.MjrRect(pl, pb, pw, ph)
        inner_panel = mujoco.MjrRect(pl + 1, pb + 1, max(1, pw - 2), max(1, ph - 2))
        mujoco.mjr_rectangle(outer_panel, 0.32, 0.40, 0.52, 0.92)
        mujoco.mjr_rectangle(inner_panel, 0.07, 0.09, 0.13, 0.80)

        header_rect = mujoco.MjrRect(pl + 8, pb + ph - 26, max(1, pw - 16), 20)
        mujoco.mjr_rectangle(header_rect, 0.10, 0.14, 0.20, 0.90)
        mujoco.mjr_text(
            mujoco.mjtFont.mjFONT_NORMAL,
            "ACTION DOCK (Click/Key)",
            ctx,
            0.03,
            0.22,
            0.72,
            0.86,
            1.0,
        )

        for btn in self.buttons:
            is_active = bool(active_map.get(btn.action_id, False))
            is_hovered = self.hovered_id == btn.action_id
            border_rgba, fill_rgba, text_rgb = self._button_colors(
                btn,
                active=is_active,
                hovered=is_hovered,
            )
            rect = btn.to_mjr_rect()
            inner = mujoco.MjrRect(
                btn.left + 1,
                btn.bottom + 1,
                max(1, btn.width - 2),
                max(1, btn.height - 2),
            )
            mujoco.mjr_rectangle(rect, *border_rgba)
            mujoco.mjr_rectangle(inner, *fill_rgba)
            x_rel = 0.14 if btn.width <= 40 else 0.04
            mujoco.mjr_text(
                mujoco.mjtFont.mjFONT_NORMAL,
                btn.label,
                ctx,
                x_rel,
                0.28,
                text_rgb[0],
                text_rgb[1],
                text_rgb[2],
            )


# ---------------------------------------------------------------------------
# HUD Overlay & Display Scene Styling
# ---------------------------------------------------------------------------


def pause_hud_banner(paused: bool) -> str:
    """Return the centered pause prompt (ASCII '--' so MuJoCo's bitmap font renders cleanly)."""
    return "PAUSED -- Press P to Resume" if paused else ""


def build_v3_hud_overlay(
    tel: V3Telemetry,
    *,
    camera: V3FollowCamera,
    active_keys: str,
    tile_id: str,
    mass: str = "light",
    paused: bool = False,
    full_help: bool = False,
    segment_label: str = "",
    status_banner: str = "",
) -> tuple[tuple[str, str], tuple[str, str]]:
    """Build (top_left_keys, top_left_vals) and (bottom_left_keys, bottom_left_vals) for mjr_overlay."""
    active_policy = str(tel.extra.get("active_policy", tel.policy_mode))
    loco_tag = "ONNX" if tel.extra.get("locomotion_loaded") else "NEUTRAL_HOLD"
    su_tag = "ONNX" if tel.extra.get("standup_loaded") else "NEUTRAL_HOLD"
    run_tag = "ONNX" if tel.extra.get("run_loaded") else "NONE"
    pickup_tag = "ONNX" if tel.extra.get("pickup_loaded") else "NEUTRAL_HOLD"
    wbc_tag = "ONNX" if tel.extra.get("loco_manip_loaded") else "NONE"
    derate_tag = str(tel.extra.get("derate_level", "NORMAL"))
    goal_status = str(tel.extra.get("goal_status", "IDLE"))
    gait_state = str(tel.extra.get("gait_state", "")).strip()
    active_phase_hz = float(tel.extra.get("active_phase_hz", 0.0))
    actual_speed_mps = float(tel.extra.get("actual_speed_mps", 0.0))

    mode_badge = f"{tel.policy_mode.upper()} -> {active_policy}"
    if tel.auto_standup_active:
        mode_badge = f"AUTO-STANDUP -> {active_policy}"
    if gait_state:
        if gait_state != "STANDUP" and active_phase_hz > 0.0:
            mode_badge = f"{mode_badge} | {gait_state} {active_phase_hz:0.2f}Hz"
        else:
            mode_badge = f"{mode_badge} | {gait_state}"
    if goal_status == "SAFE_HOLD":
        reason = tel.extra.get("hold_reason") or "hold"
        mode_badge = f"[SAFE_HOLD:{reason}] {mode_badge}"
    elif derate_tag != "NORMAL":
        mode_badge = f"[{derate_tag}] {mode_badge}"
    if paused:
        mode_badge = f"[PAUSED] {mode_badge}"

    if tile_id in V3_TERRAIN_CATEGORIES:
        cat_idx_str = f"({V3_TERRAIN_CATEGORIES.index(tile_id) + 1}/{len(V3_TERRAIN_CATEGORIES)})"
    elif tile_id in V3_PLAYGROUND_TILES:
        cat_idx_str = "(playground 24x24m | F4)"
    else:
        cat_idx_str = "(parity)"
    sensor_badge = (
        "PERCEPTIVE (extero_valid=1)"
        if tel.extero_valid > 0.5
        else "BLIND (extero_valid=0)"
    )
    safety_badge = (
        "ALL_SAFE"
        if tel.all_safe
        else "WARN:"
        + ",".join(
            flag
            for flag, ok in (
                ("ROM", tel.rom_ok),
                ("HB", tel.head_beak_ok),
                ("SP", tel.self_penetration_ok),
                ("PWR", tel.power_ok),
                ("THM", tel.thermal_ok),
                ("SMTH", tel.smoothness_ok),
            )
            if not ok
        )
    )

    left_labels = [
        "MODE",
        "MODELS",
        "SENSOR",
        "TERRAIN",
        "CMD",
        "POSE",
        "SAFETY",
        "KEYS",
        "CAMERA",
    ]
    left_vals = [
        mode_badge,
        f"standup={su_tag} | loco={loco_tag} | run={run_tag} | pickup={pickup_tag} | wbc={wbc_tag}",
        sensor_badge,
        f"{tile_id} {cat_idx_str} | mass={mass} | 100Hz/50Hz",
        f"vx={tel.cmd_vx:+0.2f} vy={tel.cmd_vy:+0.2f} vyaw={tel.cmd_vyaw:+0.2f} spd={actual_speed_mps:0.2f}m/s h*={tel.target_com_height:0.3f}m",
        f"up_z={tel.up_z:0.3f} com_h={tel.com_height_m:0.3f}m pwr={tel.positive_power_w:0.1f}W thm={tel.max_thermal * 100.0:0.1f}%",
        safety_badge,
        active_keys,
        f"{camera.mode} (dist {camera.mjv_camera.distance:0.2f}m, el {camera.mjv_camera.elevation:+0.0f}deg)",
    ]
    if segment_label:
        left_labels.append("DEMO")
        left_vals.append(segment_label)
    if status_banner:
        left_labels.append("INFO")
        left_vals.append(status_banner)

    if full_help:
        help_labels = [
            "W / S / A / D / Q / E",
            "Shift + W",
            "+ / - / C",
            "7 / G / J",
            "B",
            "[ / ] / T / F2-F4",
            "F / X",
            "Arrows / I K / U O / H",
            "V / Mouse",
            "P / F1 / F5 / R / Esc",
        ]
        help_vals = [
            "Walk Fwd/Back | Turn Left/Right | Strafe Left/Right",
            "Run / Sprint (0.85 m/s, 1.85 Hz run_v3 handoff)",
            "Crouch Height + / - | C Squat/Rise (loco_manip WBC or loco height)",
            "Stand Hold (7) | PickUp/Place (G) | Beak Open/Close (J)",
            "Toggle Blind / Perceptive (extero_valid 0 <-> 1)",
            "Select V3 Terrain (Action Dock [<][>] or [/]/T/1-6,8-0,F2-F4:OpenRough)",
            "Emergency StandUp (F) | Test Lateral Fall Push (X)",
            "5-axis Neck/Head look | Recenter Head (H)",
            "Cycle Camera (V) | L-drag orbit, R-drag pan, scroll zoom (Dock consumes clicks)",
            "Pause (P) | Help (F1) | Reload ONNX (F5) | Reset (R) | Quit (Esc)",
        ]
    else:
        help_labels = ["MOVE", "V3"]
        help_vals = [
            "W/S Walk | A/D Turn | Q/E Strafe | Shift+W Run | C Squat | 7 StandHold | G PickUp | J Beak",
            "B Blind | [/]/T/F4:OpenRough | F StandUp | X Fall | V Cam | P Pause | F1 Help | R Reset | Esc",
        ]

    return (("\n".join(left_labels), "\n".join(left_vals)), ("\n".join(help_labels), "\n".join(help_vals)))


def _configure_v3_display_scene(model: mujoco.MjModel, opt: mujoco.MjvOption) -> None:
    """Apply clean opaque visual styling to Goose V3 robot geoms and show floor + overhang + robot."""
    model.stat.extent = 2.0
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b == 0 or int(model.body_mocapid[b]) >= 0:
            continue
        model.geom_group[g] = 3
        bname = model.body(b).name or ""
        gname = model.geom(g).name or ""
        if bname == "torso":
            model.geom_rgba[g] = (0.14, 0.40, 0.82, 1.0)
        elif bname.startswith("beak") or "bill" in gname:
            model.geom_rgba[g] = (0.94, 0.56, 0.14, 1.0)
        elif bname.startswith(("neck", "head")):
            model.geom_rgba[g] = (0.88, 0.90, 0.94, 1.0)
        elif "ankle" in bname:
            model.geom_rgba[g] = (0.10, 0.68, 0.65, 1.0)
        else:
            model.geom_rgba[g] = (0.69, 0.43, 0.22, 1.0)
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1  # V3 walkable floor geoms
    opt.geomgroup[3] = 1  # V3 colored robot geoms
    opt.geomgroup[4] = 1  # V3 overhang beams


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
    dock: V3ActionDock | None = None,
    tile_id: str = "flat_micro",
    dock_states: Mapping[str, bool] | None = None,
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
    if dock is not None:
        dock.render(ctx, viewport, tile_id=tile_id, states=dock_states)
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


def _compute_fall_push_wrench(world: V3CPUTerrainWorld, sign: float) -> np.ndarray:
    yaw = qpos_yaw_rad(world.data.qpos)
    cy, sy = math.cos(yaw), math.sin(yaw)
    tx_body = float(sign) * FALL_PUSH_ROLL_TORQUE_NM
    wrench = np.zeros((world.model.nbody, 6), dtype=np.float64)
    wrench[world.torso_id, 3] = cy * tx_body
    wrench[world.torso_id, 4] = sy * tx_body
    return wrench


# ---------------------------------------------------------------------------
# Scripted Headless Runner + Optional Offscreen MP4 Recorder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V3ScriptSegment:
    name: str
    duration_s: float
    keys: tuple[str, ...] = ()
    edge_keys: tuple[str, ...] = ()
    tile_id: str | None = None
    camera_mode: str | None = None


def default_v3_combo_script() -> tuple[V3ScriptSegment, ...]:
    return (
        V3ScriptSegment("stand_perceptive", 1.2),
        V3ScriptSegment("walk_forward", 1.5, keys=("W",)),
        V3ScriptSegment("crouch_lower", 1.2, edge_keys=("C",)),
        V3ScriptSegment("blind_toggle_off", 1.0, edge_keys=("B",)),
        V3ScriptSegment("blind_toggle_on", 1.0, edge_keys=("B",)),
        V3ScriptSegment("rise_nominal", 1.0, edge_keys=("C",)),
    )


def load_v3_script(script_spec: str) -> tuple[V3ScriptSegment, ...]:
    if script_spec == "combo":
        return default_v3_combo_script()
    path = Path(script_spec)
    if not path.is_file():
        raise FileNotFoundError(f"Script file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Script JSON must be a non-empty list: {path}")
    return tuple(
        V3ScriptSegment(
            name=str(item["name"]),
            duration_s=float(item["duration_s"]),
            keys=tuple(str(k).upper() for k in item.get("keys", ())),
            edge_keys=tuple(str(k).upper() for k in item.get("edge_keys", ())),
            tile_id=item.get("tile_id"),
            camera_mode=item.get("camera_mode"),
        )
        for item in raw
    )


def run_v3_headless_script(
    runner: DualPolicyCerebellumRunner,
    world: V3CPUTerrainWorld,
    *,
    script: str | Sequence[V3ScriptSegment] = "combo",
    out_json: Path | str | None = None,
    record_mp4: Path | str | None = None,
    auto_exit_s: float | None = None,
    width: int = 960,
    height: int = 540,
    fps: int = 25,
) -> dict[str, Any]:
    """Run deterministic 50 Hz V3 dual-policy teleop script with optional EGL HUD MP4."""
    segments = load_v3_script(script) if isinstance(script, str) else tuple(script)
    runner.reset()
    world.reset()

    camera = V3FollowCamera(mode="chase_follow", floor_z=FLOOR_Z_BASE)
    camera.reset(
        torso_pos=world.data.subtree_com[world.torso_id],
        yaw_rad=qpos_yaw_rad(world.data.qpos),
        floor_z=FLOOR_Z_BASE,
    )
    controller = V3TeleopInputController(safety=runner.safety)

    gl_ctx: mujoco.GLContext | None = None
    mjv_scene: mujoco.MjvScene | None = None
    mjv_opt: mujoco.MjvOption | None = None
    mjr_ctx: mujoco.MjrContext | None = None
    ff_proc: subprocess.Popen | None = None
    rgb_buf: np.ndarray | None = None
    cover_img: Image.Image | None = None
    rendered_frames = 0
    mp4_path = Path(record_mp4) if record_mp4 is not None else None
    render_stride = max(1, round((1.0 / V3_POLICY_DT) / max(1, int(fps))))

    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        model = world.model
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
        gl_ctx = mujoco.GLContext(int(width), int(height))
        gl_ctx.make_current()
        mjv_scene = mujoco.MjvScene(model, maxgeom=20000)
        mjv_opt = mujoco.MjvOption()
        _configure_v3_display_scene(model, mjv_opt)
        mjr_ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, mjr_ctx)
        rgb_buf = np.empty((int(height), int(width), 3), dtype=np.uint8)
        ff_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{int(width)}x{int(height)}",
            "-r",
            str(int(fps)),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    max_ticks = None if auto_exit_s is None else max(1, round(float(auto_exit_s) / V3_POLICY_DT))
    qpos_hasher = sha256()
    targets_hasher = sha256()
    step_latencies_ms: list[float] = []
    modes_visited: list[str] = []
    policies_used: list[str] = []
    fall_push_remaining = 0
    fall_push_sign = 1.0
    quiet_beak_violations = 0
    all_safe_ticks = 0
    total_ticks = 0

    try:
        for seg in segments:
            if max_ticks is not None and total_ticks >= max_ticks:
                break
            if seg.tile_id is not None and seg.tile_id in world.layout.tile_by_id:
                world.reset(tile_id=seg.tile_id)
                runner.reset()
                camera.reset(
                    torso_pos=world.data.subtree_com[world.torso_id],
                    yaw_rad=qpos_yaw_rad(world.data.qpos),
                )
            if seg.camera_mode is not None:
                camera.set_mode(seg.camera_mode)

            controller.pressed.clear()
            for k in seg.keys:
                controller.on_key_event(k, True)
            for ek in seg.edge_keys:
                controller.on_key_event(ek, True)
                controller.on_key_event(ek, False)
            ui = controller.consume_ui_actions()
            if ui["cycle_camera"]:
                camera.cycle_mode()
            if ui["terrain_index"] is not None:
                target_tile = V3_TELEOP_TILES[int(ui["terrain_index"]) % len(V3_TELEOP_TILES)]
                if target_tile in world.layout.tile_by_id:
                    world.reset(tile_id=target_tile)
                    runner.reset()
                    camera.reset(
                        torso_pos=world.data.subtree_com[world.torso_id],
                        yaw_rad=qpos_yaw_rad(world.data.qpos),
                    )
            elif ui["terrain_delta"] != 0:
                cur_idx = (
                    V3_TELEOP_TILES.index(world.tile_id)
                    if world.tile_id in V3_TELEOP_TILES
                    else 0
                )
                target_tile = V3_TELEOP_TILES[(cur_idx + int(ui["terrain_delta"])) % len(V3_TELEOP_TILES)]
                if target_tile in world.layout.tile_by_id:
                    world.reset(tile_id=target_tile)
                    runner.reset()
                    camera.reset(
                        torso_pos=world.data.subtree_com[world.torso_id],
                        yaw_rad=qpos_yaw_rad(world.data.qpos),
                    )

            seg_ticks = max(1, round(seg.duration_s / V3_POLICY_DT))
            if max_ticks is not None:
                seg_ticks = min(seg_ticks, max_ticks - total_ticks)

            for _ in range(seg_ticks):
                ctrl = controller.step(V3_POLICY_DT)
                if ctrl.request_standup:
                    runner.trigger_standup()
                if ctrl.request_stand_hold:
                    runner.trigger_stand_hold()
                if ctrl.request_fall_push:
                    fall_push_remaining = FALL_PUSH_TICKS
                    fall_push_sign = -fall_push_sign
                wrench = None
                if fall_push_remaining > 0:
                    fall_push_remaining -= 1
                    wrench = _compute_fall_push_wrench(world, fall_push_sign)

                step_skill: str | None = None
                if controller.pickup_active:
                    if runner.has_pickup_policy:
                        step_skill = "pickup"
                    elif runner.has_loco_manip_policy:
                        step_skill = "loco_manip"
                    else:
                        controller.pickup_active = False

                targets, tel, _ = runner.step_world_velocity(
                    world,
                    extero_valid=ctrl.extero_valid,
                    wrench=wrench,
                    vx=ctrl.vx,
                    vy=ctrl.vy,
                    vyaw=ctrl.vyaw,
                    sprint=ctrl.sprint,
                    crouch=ctrl.crouch,
                    stand_hold=ctrl.request_stand_hold,
                    skill=step_skill,
                    target_com_height=ctrl.target_com_height,
                    upper_6dof=ctrl.upper_6dof,
                )
                controller.stand_hold_active = runner.stand_hold_active
                total_ticks += 1
                qpos_hasher.update(np.ascontiguousarray(world.data.qpos, dtype=np.float64).tobytes())
                targets_hasher.update(np.ascontiguousarray(targets, dtype=np.float32).tobytes())
                step_latencies_ms.append(tel.step_ms)
                if tel.policy_mode not in modes_visited:
                    modes_visited.append(tel.policy_mode)
                pol = str(tel.extra.get("active_policy", tel.policy_mode))
                if pol not in policies_used:
                    policies_used.append(pol)
                if ctrl.upper_6dof[5] == 0.0 and tel.beak_target_rad != 0.0:
                    quiet_beak_violations += 1
                if tel.all_safe:
                    all_safe_ticks += 1

                cam = camera.update(
                    torso_com=world.data.subtree_com[world.torso_id],
                    torso_vel_xy=world.data.qvel[:2],
                    heading_yaw_rad=qpos_yaw_rad(world.data.qpos),
                    policy_mode=tel.policy_mode,
                    target_com_height=tel.target_com_height,
                    dt=V3_POLICY_DT,
                    model=world.model,
                    data=world.data,
                    floor_z=float(tel.extra.get("floor_z_m", FLOOR_Z_BASE)),
                )

                if ff_proc is not None and mjr_ctx is not None and mjv_scene is not None and mjv_opt is not None and rgb_buf is not None:
                    if (total_ticks - 1) % render_stride == 0:
                        vp = mujoco.MjrRect(0, 0, int(width), int(height))
                        tl, bl = build_v3_hud_overlay(
                            tel,
                            camera=camera,
                            active_keys=controller.active_keys_label(),
                            tile_id=world.tile_id,
                            mass=world.mass,
                            segment_label=f"{seg.name} ({tel.sim_time_s:05.2f}s)",
                        )
                        _render_scene_and_hud(
                            world.model,
                            world.data,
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
                        if cover_img is None:
                            cover_img = Image.fromarray(frame_rgb)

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
    receipt = {
        "mode": "v3_headless_script",
        "tile_id": world.tile_id,
        "mass": world.mass,
        "total_ticks": total_ticks,
        "all_safe_ticks": all_safe_ticks,
        "quiet_beak_violations": quiet_beak_violations,
        "modes_visited": modes_visited,
        "policies_used": policies_used,
        "latency_ms": {
            "mean": round(float(lat.mean()), 3),
            "p99": round(float(np.percentile(lat, 99)), 3),
            "max": round(float(lat.max()), 3),
        },
        "determinism": {
            "qpos_sha256": qpos_hasher.hexdigest(),
            "targets_sha256": targets_hasher.hexdigest(),
        },
        "rendered_frames": rendered_frames,
        "pass": bool(total_ticks > 0 and quiet_beak_violations == 0 and all_safe_ticks == total_ticks),
    }
    if out_json is not None:
        write_json(Path(out_json), receipt)
    return receipt


# ---------------------------------------------------------------------------
# Standalone Zero-Conflict Custom GLFW Interactive Window Loop
# ---------------------------------------------------------------------------


def _build_glfw_keymap(glfw_mod: Any) -> dict[int, str]:
    keymap = {
        glfw_mod.KEY_W: "W",
        glfw_mod.KEY_S: "S",
        glfw_mod.KEY_A: "A",
        glfw_mod.KEY_D: "D",
        glfw_mod.KEY_Q: "Q",
        glfw_mod.KEY_E: "E",
        glfw_mod.KEY_LEFT_SHIFT: "SHIFT",
        glfw_mod.KEY_RIGHT_SHIFT: "SHIFT",
        glfw_mod.KEY_B: "B",
        glfw_mod.KEY_C: "C",
        glfw_mod.KEY_F: "F",
        glfw_mod.KEY_X: "X",
        glfw_mod.KEY_H: "H",
        glfw_mod.KEY_V: "V",
        glfw_mod.KEY_T: "T",
        glfw_mod.KEY_LEFT_BRACKET: "PREV_TERRAIN",
        glfw_mod.KEY_RIGHT_BRACKET: "NEXT_TERRAIN",
        glfw_mod.KEY_EQUAL: "PLUS",
        glfw_mod.KEY_KP_ADD: "PLUS",
        glfw_mod.KEY_MINUS: "MINUS",
        glfw_mod.KEY_KP_SUBTRACT: "MINUS",
        glfw_mod.KEY_F1: "F1",
        glfw_mod.KEY_F2: "F2",
        glfw_mod.KEY_F3: "F3",
        glfw_mod.KEY_F4: "F4",
        glfw_mod.KEY_F5: "F5",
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
    for opt_key in ("G", "J"):
        key_code = getattr(glfw_mod, f"KEY_{opt_key}", None)
        if key_code is not None:
            keymap[key_code] = opt_key
    for digit in range(10):
        key_code = getattr(glfw_mod, f"KEY_{digit}", None)
        if key_code is not None:
            keymap[key_code] = str(digit)
    return keymap


def run_v3_windowed_teleop(
    runner: DualPolicyCerebellumRunner,
    world: V3CPUTerrainWorld,
    *,
    width: int = 1280,
    height: int = 720,
    initial_extero_valid: float = 1.0,
    auto_exit_s: float | None = None,
    out_json: Path | str | None = None,
) -> dict[str, Any]:
    """Run the custom GLFW interactive V3 100 Hz dual-policy teleop window."""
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
            "Goose V0.3R3 V3 -- 100 Hz Dual-Policy 3C/RUA Teleop",
            None,
            None,
        )
        if window is None:
            raise RuntimeError("glfw.create_window returned None")
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        model = world.model
        mjv_scene = mujoco.MjvScene(model, maxgeom=20000)
        mjv_opt = mujoco.MjvOption()
        _configure_v3_display_scene(model, mjv_opt)
        mjr_ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)

        camera = V3FollowCamera(mode="chase_follow", floor_z=FLOOR_Z_BASE)
        camera.reset(
            torso_pos=world.data.subtree_com[world.torso_id],
            yaw_rad=qpos_yaw_rad(world.data.qpos),
            floor_z=FLOOR_Z_BASE,
        )
        controller = V3TeleopInputController(
            initial_extero_valid=initial_extero_valid,
            safety=runner.safety,
        )
        dock = V3ActionDock()
        fb_w0, fb_h0 = glfw.get_framebuffer_size(window)
        dock.layout(fb_w0 or int(width), fb_h0 or int(height), tile_id=world.tile_id)
        keymap = _build_glfw_keymap(glfw)

        mouse_state = {
            "left": False,
            "right": False,
            "dock_captured": False,
            "last_x": 0.0,
            "last_y": 0.0,
            "has_pos": False,
        }

        def _cursor_to_fb(win: Any, cx: float, cy: float) -> tuple[float, float]:
            win_w, win_h = glfw.get_window_size(win)
            fb_w, fb_h = glfw.get_framebuffer_size(win)
            return dock.window_to_fb_bottom_left(
                cx,
                cy,
                win_w=win_w,
                win_h=win_h,
                fb_w=fb_w,
                fb_h=fb_h,
            )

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
            x, y = glfw.get_cursor_pos(win)
            fb_x, fb_y = _cursor_to_fb(win, float(x), float(y))
            if button == glfw.MOUSE_BUTTON_LEFT:
                if is_press:
                    if dock.contains_point(fb_x, fb_y):
                        mouse_state["dock_captured"] = True
                        mouse_state["left"] = False
                        dock.handle_mouse_click(fb_x, fb_y, controller)
                    else:
                        mouse_state["dock_captured"] = False
                        mouse_state["left"] = True
                else:
                    mouse_state["left"] = False
                    mouse_state["dock_captured"] = False
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                if is_press and dock.contains_point(fb_x, fb_y):
                    mouse_state["dock_captured"] = True
                    mouse_state["right"] = False
                else:
                    mouse_state["right"] = is_press
                    if not is_press:
                        mouse_state["dock_captured"] = False
            mouse_state["last_x"] = float(x)
            mouse_state["last_y"] = float(y)
            mouse_state["has_pos"] = True

        def cursor_pos_callback(win: Any, xpos: float, ypos: float) -> None:
            fb_x, fb_y = _cursor_to_fb(win, float(xpos), float(ypos))
            dock.set_hover(fb_x, fb_y)
            if not mouse_state["has_pos"]:
                mouse_state["last_x"] = float(xpos)
                mouse_state["last_y"] = float(ypos)
                mouse_state["has_pos"] = True
                return
            dx = float(xpos) - mouse_state["last_x"]
            dy = float(ypos) - mouse_state["last_y"]
            mouse_state["last_x"] = float(xpos)
            mouse_state["last_y"] = float(ypos)
            if mouse_state["dock_captured"]:
                return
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
                mouse_state["dock_captured"] = False

        glfw.set_key_callback(window, key_callback)
        glfw.set_mouse_button_callback(window, mouse_button_callback)
        glfw.set_cursor_pos_callback(window, cursor_pos_callback)
        glfw.set_scroll_callback(window, scroll_callback)
        glfw.set_window_focus_callback(window, window_focus_callback)

        paused = False
        full_help = False
        status_banner = ""
        banner_ticks = 0
        fall_push_remaining = 0
        fall_push_sign = 1.0
        wall_start = time.perf_counter()
        last_step_wall = wall_start
        accumulator = 0.0
        frames_rendered = 0
        latencies_ms: list[float] = []

        def _set_banner(msg: str, ticks: int = 125) -> None:
            nonlocal status_banner, banner_ticks
            status_banner = msg
            banner_ticks = ticks

        def _switch_terrain(target_tile: str) -> None:
            nonlocal world, model, mjv_scene, mjr_ctx, last_tel
            if target_tile in world.layout.tile_by_id:
                world.reset(tile_id=target_tile)
            else:
                # Promote single-tile world to full 13-tile teleop arena when cycling terrains
                use_arena = target_tile in V3_TELEOP_TILES
                world = build_v3_world(
                    mass=world.mass,
                    tile_id=target_tile,
                    hot=world.hot,
                    arena=use_arena,
                    categories=V3_TELEOP_TILES if use_arena else None,
                )
                model = world.model
                mjv_scene = mujoco.MjvScene(model, maxgeom=20000)
                _configure_v3_display_scene(model, mjv_opt)
                if mjr_ctx is not None:
                    mjr_ctx.free()
                mjr_ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
            runner.reset()
            camera.reset(
                torso_pos=world.data.subtree_com[world.torso_id],
                yaw_rad=qpos_yaw_rad(world.data.qpos),
                floor_z=FLOOR_Z_BASE,
            )
            _, last_tel, _ = runner.step_world_velocity(
                world,
                extero_valid=controller.extero_valid,
                target_com_height=controller.target_com_height,
            )
            _set_banner(f"Terrain -> {world.tile_id}")

        _, last_tel, _ = runner.step_world_velocity(
            world,
            extero_valid=controller.extero_valid,
            target_com_height=controller.target_com_height,
        )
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
            if ui["reload_policies"]:
                swapped = runner.reload_if_changed()
                _set_banner(f"Reloaded: {swapped}" if swapped else "No ONNX changes detected")
            if ui["terrain_index"] is not None:
                idx = int(ui["terrain_index"]) % len(V3_TELEOP_TILES)
                _switch_terrain(V3_TELEOP_TILES[idx])
            elif ui["terrain_delta"] != 0:
                cur_idx = (
                    V3_TELEOP_TILES.index(world.tile_id)
                    if world.tile_id in V3_TELEOP_TILES
                    else 0
                )
                nxt = (cur_idx + int(ui["terrain_delta"])) % len(V3_TELEOP_TILES)
                _switch_terrain(V3_TELEOP_TILES[nxt])
            if ui["reset"]:
                world.reset()
                runner.reset()
                controller.reset(keep_extero=True)
                camera.reset(
                    torso_pos=world.data.subtree_com[world.torso_id],
                    yaw_rad=qpos_yaw_rad(world.data.qpos),
                    floor_z=FLOOR_Z_BASE,
                )
                _, last_tel, _ = runner.step_world_velocity(
                    world,
                    extero_valid=controller.extero_valid,
                    target_com_height=controller.target_com_height,
                )
                _set_banner(f"Reset on {world.tile_id}")

            dt_wall = min(0.10, now - last_step_wall)
            last_step_wall = now
            if not paused:
                accumulator += dt_wall
                substeps_done = 0
                while accumulator >= V3_POLICY_DT and substeps_done < 3:
                    ctrl = controller.step(V3_POLICY_DT)
                    if ctrl.request_standup:
                        runner.trigger_standup()
                        _set_banner("Emergency STANDUP triggered (F)")
                    if ctrl.request_stand_hold:
                        runner.trigger_stand_hold()
                        _set_banner("STAND HOLD engaged (7)")
                    if ctrl.request_pickup_toggle:
                        if controller.pickup_active:
                            if runner.has_pickup_policy:
                                _set_banner("PickUp/Place ON -> pickup (G)")
                            elif runner.has_loco_manip_policy:
                                _set_banner("PickUp/Place ON -> loco_manip WBC (G)")
                            else:
                                controller.pickup_active = False
                                _set_banner("No pickup/loco_manip ONNX loaded (G)")
                        else:
                            _set_banner("PickUp/Place OFF (G)")
                    if ctrl.request_fall_push:
                        fall_push_remaining = FALL_PUSH_TICKS
                        fall_push_sign = -fall_push_sign
                        _set_banner("Lateral fall push applied (X)")
                    wrench = None
                    if fall_push_remaining > 0:
                        fall_push_remaining -= 1
                        wrench = _compute_fall_push_wrench(world, fall_push_sign)

                    step_skill: str | None = None
                    if controller.pickup_active:
                        if runner.has_pickup_policy:
                            step_skill = "pickup"
                        elif runner.has_loco_manip_policy:
                            step_skill = "loco_manip"
                        else:
                            controller.pickup_active = False

                    _, last_tel, _ = runner.step_world_velocity(
                        world,
                        extero_valid=ctrl.extero_valid,
                        wrench=wrench,
                        vx=ctrl.vx,
                        vy=ctrl.vy,
                        vyaw=ctrl.vyaw,
                        sprint=ctrl.sprint,
                        crouch=ctrl.crouch,
                        stand_hold=ctrl.request_stand_hold,
                        skill=step_skill,
                        target_com_height=ctrl.target_com_height,
                        upper_6dof=ctrl.upper_6dof,
                    )
                    controller.stand_hold_active = runner.stand_hold_active
                    latencies_ms.append(last_tel.step_ms)
                    camera.update(
                        torso_com=world.data.subtree_com[world.torso_id],
                        torso_vel_xy=world.data.qvel[:2],
                        heading_yaw_rad=qpos_yaw_rad(world.data.qpos),
                        policy_mode=last_tel.policy_mode,
                        target_com_height=last_tel.target_com_height,
                        dt=V3_POLICY_DT,
                        model=model,
                        data=world.data,
                        floor_z=float(last_tel.extra.get("floor_z_m", FLOOR_Z_BASE)),
                    )
                    if banner_ticks > 0:
                        banner_ticks -= 1
                        if banner_ticks == 0:
                            status_banner = ""
                    accumulator -= V3_POLICY_DT
                    substeps_done += 1
            else:
                camera._apply_to_mjv(model=model, data=world.data)

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            if fb_w > 0 and fb_h > 0:
                vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
                tl, bl = build_v3_hud_overlay(
                    last_tel,
                    camera=camera,
                    active_keys=controller.active_keys_label(),
                    tile_id=world.tile_id,
                    mass=world.mass,
                    paused=paused,
                    full_help=full_help,
                    status_banner=status_banner,
                )
                dock_states = {
                    "crouch": bool(controller.crouch_active),
                    "stand_hold": bool(runner.stand_hold_active or last_tel.extra.get("gait_state") == "STAND_HOLD"),
                    "pickup": bool(controller.pickup_active),
                    "beak": bool(controller.beak_open),
                    "standup": bool(last_tel.auto_standup_active or last_tel.policy_mode == "standup"),
                    "fall_push": bool(fall_push_remaining > 0),
                    "blind": bool(controller.extero_valid <= 0.5),
                    "reset": False,
                }
                _render_scene_and_hud(
                    model,
                    world.data,
                    mjv_scene,
                    mjv_opt,
                    camera.mjv_camera,
                    mjr_ctx,
                    vp,
                    tl,
                    bl,
                    paused=paused,
                    dock=dock,
                    tile_id=world.tile_id,
                    dock_states=dock_states,
                )
                glfw.swap_buffers(window)
                frames_rendered += 1

        elapsed_wall = time.perf_counter() - wall_start
        lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
        summary = {
            "mode": "v3_windowed_glfw",
            "mass": world.mass,
            "tile_id": world.tile_id,
            "wall_s": round(elapsed_wall, 3),
            "ticks": runner.controller.tick_count,
            "frames_rendered": frames_rendered,
            "final_policy_mode": last_tel.policy_mode,
            "final_active_policy": last_tel.extra.get("active_policy"),
            "final_up_z": round(last_tel.up_z, 4),
            "latency_ms": {
                "mean": round(float(lat.mean()), 3),
                "p99": round(float(np.percentile(lat, 99)), 3),
                "max": round(float(lat.max()), 3),
            },
            "pass": bool(frames_rendered > 0 and runner.controller.tick_count > 0),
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
        description="Goose V0.3R3 280 V3 — 100 Hz Dual-Policy Zero-Conflict Custom GLFW 3C/RUA Teleop",
    )
    parser.add_argument("--mass", choices=("light", "heavy"), default="light", help="Robot mass variant")
    parser.add_argument("--hot", action="store_true", help="Start with warm thermal corner (0.5)")
    parser.add_argument(
        "--tile",
        "--scene",
        dest="tile",
        choices=V3_ALL_TILES,
        default="flat_micro",
        help="Initial V3 terrain category or parity tile",
    )
    parser.add_argument(
        "--single-tile",
        action="store_true",
        help="Compile only the selected tile instead of the 12-category arena",
    )
    parser.add_argument("--blind", action="store_true", help="Start with extero_valid=0.0 (blind)")
    parser.add_argument("--standup-onnx", type=Path, default=None, help="Override standup_v3.onnx path")
    parser.add_argument("--locomotion-onnx", type=Path, default=None, help="Override locomotion_v3.onnx path")
    parser.add_argument("--run-onnx", type=Path, default=None, help="Override run_v3.onnx path")
    parser.add_argument("--pickup-onnx", type=Path, default=None, help="Override pickup_v3.onnx path")
    parser.add_argument("--loco-manip-onnx", type=Path, default=None, help="Override loco_manip_wbc_v3.onnx path")
    parser.add_argument("--jump-onnx", type=Path, default=None, help="Override reserved jump_v3.onnx path")
    parser.add_argument("--artifacts-root", type=Path, default=None, help="Override V3 artifacts root directory")
    parser.add_argument("--no-auto-standup", action="store_true", help="Disable auto-StandUp fall detection")
    parser.add_argument("--headless", action="store_true", help="Run scripted teleop without GLFW window")
    parser.add_argument("--script", type=str, default="combo", help="Headless script ('combo' or JSON path)")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON receipt output path")
    parser.add_argument("--record-mp4", type=Path, default=None, help="Record 1x HUD MP4 in headless mode")
    parser.add_argument("--auto-exit-s", type=float, default=None, help="Exit cleanly after N seconds")
    parser.add_argument("--width", type=int, default=None, help="Viewport width")
    parser.add_argument("--height", type=int, default=None, help="Viewport height")
    parser.add_argument("--fps", type=int, default=25, help="Headless MP4 FPS (default 25)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.headless and args.record_mp4 is not None:
        os.environ.setdefault("MUJOCO_GL", "egl")

    use_arena = (not args.single_tile) and (args.tile in V3_TELEOP_TILES)
    world = build_v3_world(
        mass=args.mass,
        tile_id=args.tile,
        hot=args.hot,
        arena=use_arena,
        categories=V3_TELEOP_TILES if use_arena else None,
    )
    runner = DualPolicyCerebellumRunner(
        spec=world.spec,
        mass=args.mass,
        artifacts_root=args.artifacts_root,
        standup_onnx=args.standup_onnx,
        locomotion_onnx=args.locomotion_onnx,
        run_onnx=args.run_onnx,
        pickup_onnx=args.pickup_onnx,
        loco_manip_onnx=args.loco_manip_onnx,
        jump_onnx=args.jump_onnx,
        auto_standup_enabled=not args.no_auto_standup,
    )

    if args.headless:
        w = args.width if args.width is not None else 960
        h = args.height if args.height is not None else 540
        res = run_v3_headless_script(
            runner,
            world,
            script=args.script,
            out_json=args.out_json,
            record_mp4=args.record_mp4,
            auto_exit_s=args.auto_exit_s,
            width=w,
            height=h,
            fps=args.fps,
        )
        print(
            f"[v3-headless] tile={res['tile_id']} ticks={res['total_ticks']} "
            f"safe={res['all_safe_ticks']}/{res['total_ticks']} "
            f"policies={res['policies_used']} p99={res['latency_ms']['p99']:.2f}ms pass={res['pass']}",
            flush=True,
        )
        return 0 if res["pass"] else 1

    w = args.width if args.width is not None else 1280
    h = args.height if args.height is not None else 720
    res = run_v3_windowed_teleop(
        runner,
        world,
        width=w,
        height=h,
        initial_extero_valid=0.0 if args.blind else 1.0,
        auto_exit_s=args.auto_exit_s,
        out_json=args.out_json,
    )
    print(
        f"[v3-glfw] tile={res['tile_id']} wall={res['wall_s']}s ticks={res['ticks']} "
        f"frames={res['frames_rendered']} policy={res['final_active_policy']} "
        f"p99={res['latency_ms']['p99']:.2f}ms pass={res['pass']}",
        flush=True,
    )
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
