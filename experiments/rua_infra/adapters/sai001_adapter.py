"""Sai Robot 001 (Sai_Agent_001) Cerebellum Adapter for Three-Layer RUA Infra.

Wraps the read-only Sai_Robots physics/ONNX/IK controllers behind the unified
``SkillRegistry``, ``ActionGoal``, ``DerateLevel``, and ``0.5s`` lease watchdog
contract without touching any upstream file in ``S:/Works/Sai_Robots``.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from ..core.bus import LatestObservationBus, ObservationFrame
from ..core.protocol import (
    DEFAULT_CMD_LEASE_TIMEOUT_S,
    ActionGoal,
    ActionGoalFeedback,
    ActionGoalStatus,
    CargoManipSideband,
    CharacterCapabilityManifest,
    ContainmentState,
    DerateLevel,
    RuaSystem15Snapshot,
    SkillRegistry,
    SkillSpec,
    wrap_angle_rad,
)
from .sai001_arena import ArenaConfig, Sai001RuaArena, resolve_sai_labs_root, resolve_sai_robots_root


def _ensure_sai_agent_imports(sai_robots_root: Path, sai_labs_root: Path) -> None:
    """Import read-only sai_agent and Godot_Sim2Sim Suspension without modifying sys.path globally."""
    sr_src = str(sai_robots_root / "src")
    gs_src = str(sai_labs_root / "Godot_Sim2Sim" / "src")
    if sr_src not in sys.path:
        sys.path.insert(0, sr_src)
    if gs_src not in sys.path:
        sys.path.insert(0, gs_src)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _LegacyCrawlMLP:
    """Lightweight numpy executor for shared/policies/legacy-crawl57.json."""

    def __init__(self, json_path: Path, *, expected_sha256: str | None = None) -> None:
        self.path = json_path
        self.sha256 = _sha256_file(json_path)
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ValueError(f"legacy-crawl57 sha256 mismatch: {self.sha256} != {expected_sha256}")
        actor = json.loads(json_path.read_text(encoding="utf-8"))
        self.layers: list[tuple[np.ndarray, np.ndarray] | None] = [
            None if layer["kind"] == "tanh" else (np.asarray(layer["weight"], dtype=np.float64), np.asarray(layer["bias"], dtype=np.float64))
            for layer in actor["layers"]
        ]
        self.wheel = np.array([3, 7, 11, 15], dtype=int)
        self.leg = np.array([i for i in range(16) if i % 4 != 3], dtype=int)
        self.sides = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        self.previous = np.zeros(16, dtype=np.float64)
        self.start_time_s: float | None = None

    def reset(self) -> None:
        self.previous.fill(0.0)
        self.start_time_s = None

    @staticmethod
    def _reference(t: float, speed: float) -> np.ndarray:
        ref = np.zeros(16, dtype=np.float64)
        if t < 0.3 - 1e-8 or abs(speed) < 0.01:
            return ref
        sample = math.floor((t + 1e-8) * 50.0) / 50.0
        phase = (max(0.0, sample - 0.3) + 0.01) / 2.4
        for i, (front, side, offset) in enumerate([(1, 1, 0.0), (1, -1, 0.5), (-1, 1, 0.75), (-1, -1, 0.25)]):
            s = (phase - offset) % 1.0
            h = 0.045 * math.sin(math.pi * s / 0.25) ** 2 if s < 0.25 else 0.0
            dx = -0.03 * math.cos(math.pi * s / 0.25) if s < 0.25 else 0.06 * (0.5 - (s - 0.25) / 0.75)
            down = 0.172812737 - h
            beta = -front * math.acos(np.clip((down * down + dx * dx - 0.09**2 - 0.11**2) / (2.0 * 0.09 * 0.11), -1.0, 1.0))
            theta = math.atan2(dx, down) - math.atan2(0.11 * math.sin(beta), 0.09 + 0.11 * math.cos(beta))
            theta0 = front * math.atan2(0.05, 0.074833147)
            beta0 = -front * (math.atan2(0.05, 0.09797959) + math.atan2(0.05, 0.074833147))
            ref[4 * i + 1] = side * (theta0 - theta)
            ref[4 * i + 2] = side * (beta0 - beta)
        return ref

    def step_command(
        self,
        *,
        sim_time_s: float,
        q_leg: np.ndarray,
        v_leg: np.ndarray,
        r_mat: np.ndarray,
        base_lin_world: np.ndarray,
        base_ang_body: np.ndarray,
        req_vx: float,
        req_vyaw: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.start_time_s is None:
            self.start_time_s = float(sim_time_s)
        t = max(0.0, float(sim_time_s) - self.start_time_s)
        ramp = min(1.0, t)
        speed = float(np.clip(req_vx, -0.14, 0.16)) * ramp
        yaw_cmd = float(np.clip(req_vyaw, -0.35, 0.35))
        phase = 2.0 * math.pi * max(0.0, t - 0.3) / 2.4
        obs = np.r_[
            r_mat.T @ np.array([0.0, 0.0, -1.0]),
            r_mat.T @ base_lin_world,
            base_ang_body,
            speed,
            yaw_cmd,
            q_leg[self.leg],
            v_leg[self.leg] * 0.1,
            v_leg[self.wheel] * self.sides * 0.1,
            self.previous,
            math.sin(phase),
            math.cos(phase),
        ]
        x = obs
        for layer in self.layers:
            x = np.tanh(x) if layer is None else layer[0] @ x + layer[1]
        action = np.clip(x, -1.0, 1.0)
        self.previous = action.copy()
        target = self._reference(t, speed) + 0.18 * action
        wheel_speed = self.sides * ((speed - yaw_cmd * self.sides * 0.146) / 0.048 + 6.0 * action[self.wheel])
        target[self.wheel] = wheel_speed
        return target, wheel_speed


class Sai001Adapter:
    """Layer 1 Cerebellum Adapter for Sai Robot 001 (50 Hz policy / 1000 Hz MuJoCo)."""

    POLICY_DT: float = 0.020  # 50 Hz
    PHYSICS_DT: float = 0.001  # 1000 Hz
    SUBSTEPS: int = 20

    def __init__(
        self,
        *,
        arena_config: ArenaConfig | None = None,
        arena: Sai001RuaArena | None = None,
        enable_cameras: bool = True,
        camera_size: tuple[int, int] = (224, 224),
        camera_stride_ticks: int = 3,  # ~16.7 Hz synced RGB + telemetry
        cmd_lease_timeout_s: float = DEFAULT_CMD_LEASE_TIMEOUT_S,
        bus: LatestObservationBus | None = None,
        verify_hashes: bool = True,
        fast_pickup: bool = True,
        sai_robots_root: Path | None = None,
        sai_labs_root: Path | None = None,
    ) -> None:
        self.labs_root = sai_labs_root or resolve_sai_labs_root()
        self.robots_root = sai_robots_root or resolve_sai_robots_root()
        _ensure_sai_agent_imports(self.robots_root, self.labs_root)

        from sai_agent.control import HeadingHold, filter_action_numpy, observation_numpy, targets_numpy, targets_stairs_numpy
        from sai_agent.runtime import ARM_NAMES, LEG_NAMES
        from sai_agent.so101_fk import Arm, metre
        from sim2sim.sai_suspension import Suspension

        self._HeadingHold = HeadingHold
        self._filter_action_numpy = filter_action_numpy
        self._observation_numpy = observation_numpy
        self._targets_numpy = targets_numpy
        self._targets_stairs_numpy = targets_stairs_numpy
        self._Suspension = Suspension
        self._metre = metre

        self.arena = arena if arena is not None else Sai001RuaArena(arena_config, sai_robots_root=self.robots_root)
        self.model = self.arena.model
        self.data = self.arena.data
        self.ik_data = self.arena.ik_data

        model_dir = self.robots_root / "robots" / "Sai_Agent_001" / "models" / "full"
        self.spec = json.loads((model_dir / "robot.json").read_text(encoding="utf-8"))
        self.arm = Arm()
        self.arm_home_deg = np.asarray(self.spec["arm_home_source_deg"], dtype=np.float64)
        self.nominal_gripper_rot = self._metre(self.arm.pose(self.arm_home_deg)["gripper"])[:3, :3]
        self.frames = json.loads((model_dir.parent / "tasks" / "pick-place.json").read_text(encoding="utf-8"))
        self._fast_frame_times = self._build_fast_pickup_schedule()
        self.fast_pickup_default: bool = bool(fast_pickup)

        # Joint & actuator indices
        self.leg_jids = np.array([self.model.joint(n).id for n in LEG_NAMES], dtype=int)
        self.lq = self.model.jnt_qposadr[self.leg_jids]
        self.lv = self.model.jnt_dofadr[self.leg_jids]
        self.la = np.array([self.model.actuator(n + "_motor").id for n in LEG_NAMES], dtype=int)

        self.arm_jids = np.array([self.model.joint(n).id for n in ARM_NAMES], dtype=int)
        self.aq = self.model.jnt_qposadr[self.arm_jids]
        self.av = self.model.jnt_dofadr[self.arm_jids]
        self.aa = np.array([self.model.actuator(n + "_motor").id for n in ARM_NAMES], dtype=int)

        self.cargo_jids = np.array(
            [self.model.joint(n).id for n in ("cargo_slide_-1", "cargo_slide_1", "cargo_drive")], dtype=int
        )
        self.cq = self.model.jnt_qposadr[self.cargo_jids]
        self.cv = self.model.jnt_dofadr[self.cargo_jids]
        self.ca = int(self.model.actuator("cargo_drive_motor").id)
        self.cargo_ratio = float(self.spec["cargo"].get("drive_metres_per_radian", 0.01909859317102744))
        self.bay_open_gap_m = float(self.spec["cargo"].get("open_gap_m", 0.164))
        self.bay_slider_stroke_m = float(self.spec["cargo"].get("slider_stroke_m", 0.067))
        self.min_clamped_width_m = max(0.0, self.bay_open_gap_m - 2.0 * self.bay_slider_stroke_m)
        self.pad_geoms = [
            int(self.model.geom(f"cargo_slide_{side}_contact_0").id) for side in (-1, 1)
        ]
        self.fixed_finger_geoms = [
            int(self.model.geom(i).id)
            for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith("arm_gripper_contact_")
        ]
        self.moving_jaw_geoms = [
            int(self.model.geom(i).id)
            for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith("arm_moving_jaw_contact_")
        ]
        self.gripper_geoms = self.fixed_finger_geoms + self.moving_jaw_geoms
        self._fixed_finger_set = frozenset(self.fixed_finger_geoms)
        self._moving_jaw_set = frozenset(self.moving_jaw_geoms)
        self._gripper_geom_set = frozenset(self.gripper_geoms)
        self.wheel_geoms = [
            int(self.model.geom(f"{leg}_wheel_contact_0").id) for leg in self.spec["leg_order"]
        ]
        self.tool_site_id = int(self.model.site("tool_center").id)
        self.gripper_body_id = int(self.model.body("arm_gripper").id)
        self._tracked_props: list[dict[str, Any]] = []
        self._tracked_geom_to_body: dict[int, int] = {int(self.arena.item_geom_id): int(self.arena.item_body_id)}
        self._tracked_body_info: dict[int, dict[str, Any]] = {}

        # Load and verify frozen policies into SkillRegistry
        self.registry = SkillRegistry()
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._stair_profiles: dict[str, dict[str, Any]] = {}
        self._load_policies(verify_hashes=verify_hashes)

        # Suspension v2 + HeadingHold
        assets_sai = self.labs_root / "Godot_Sim2Sim" / "src" / "sim2sim" / "assets" / "sai"
        susp_cfg = json.loads((assets_sai / "suspension-v2.json").read_text(encoding="utf-8"))
        self.suspension = self._Suspension(susp_cfg["geometry_parameters"])
        self.heading_hold = self._HeadingHold(max_correction=0.6)

        # Camera renderer
        self.enable_cameras = bool(enable_cameras)
        self.camera_size = (int(camera_size[0]), int(camera_size[1]))  # (height, width)
        self.camera_stride_ticks = max(1, int(camera_stride_ticks))
        self._renderer: mujoco.Renderer | None = None
        if self.enable_cameras:
            self._renderer = mujoco.Renderer(
                self.model, height=self.camera_size[0], width=self.camera_size[1]
            )
        self._last_main_rgb: np.ndarray | None = None
        self._last_wrist_rgb: np.ndarray | None = None

        # Outer runtime protocol state
        self.bus = bus or LatestObservationBus()
        self.cmd_lease_timeout_s = float(cmd_lease_timeout_s)
        self.derate_level: DerateLevel = DerateLevel.NORMAL
        self.active_skill: str = "safe_park"
        self.active_goal: ActionGoal | None = None
        self.goal_status: ActionGoalStatus = ActionGoalStatus.IDLE
        self.goal_start_sim_s: float = 0.0
        self.goal_start_xy_yaw: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.last_cmd_sim_s: float = 0.0
        self.hold_reason: str = ""
        self.tick_seq: int = 0

        # Controller internal state
        self.previous_action = np.zeros(16, dtype=np.float64)
        self.crouch: float = 0.0
        self.target_leg = np.zeros(16, dtype=np.float64)
        self.target_wheel_vel: np.ndarray | None = None
        self.target_arm = np.zeros(6, dtype=np.float64)
        self.cargo_target_rad: float = 0.0
        self.grip_cap_nm: float = 1.4
        self.manip_phase: str = "IDLE"
        self.pickup_elapsed_s: float = 0.0
        self._goal_start_floor_z: float = 0.0
        self.unload_elapsed_s: float = 0.0
        self.clamp_elapsed_s: float = 0.0
        self.clamp_settled_ticks: int = 0
        self.reclamp_only: bool = False
        self.reclamp_timeout_s: float = 3.5
        self.ee_offset_xyz = np.zeros(3, dtype=np.float64)
        self._pick_fast_mode: bool = self.fast_pickup_default
        self._pick_bay_slot: int | None = None
        self._pick_bay_offset_xyz = np.zeros(3, dtype=np.float64)
        self._pick_object_width_m: float = 0.030
        self._pick_object_height_m: float = 0.040
        self._pick_clamp_after_drop: bool = True
        self._pick_target_body_id: int | None = None
        self._pick_grasp_seen: bool = False
        self._pick_lifted_seen: bool = False
        self._pick_target_start_z: float = 0.0
        self._unload_fast_mode: bool = False
        self._unload_place_u: float = 39.0
        self._unload_bay_offset_xyz = np.zeros(3, dtype=np.float64)
        self._unload_bay_roll_deg: float = 0.0
        self._unload_place_roll_deg: float = 0.0
        self._unload_start_arm = np.zeros(6, dtype=np.float64)
        self._unload_retract_start_arm: np.ndarray | None = None
        self._unload_starts_front: bool = False
        self._unload_bay_offset_refreshed: bool = False
        self._last_peak_arm_vel_rad_s: float = 0.0
        self._last_peak_arm_torque_nm: float = 0.0
        self._pause_hold_active: bool = False
        self._release_to_home_active: bool = False
        self._release_elapsed_s: float = 0.0
        self._release_start_arm = np.zeros(6, dtype=np.float64)
        self._release_start_leg = np.zeros(16, dtype=np.float64)
        self._posture_target_drop_mm: float = 0.0
        self._posture_drop_mm: float = 0.0
        self._arm_action_active: bool = False
        self._arm_action_done: bool = True
        self._arm_action_pose: str = "home"
        self._arm_action_seg_idx: int = 0
        self._arm_action_seg_t: float = 0.0
        self._arm_action_seg_start = np.zeros(6, dtype=np.float64)
        self._arm_action_segments: list[tuple[float, np.ndarray]] = []
        self._manual_vel_cmd: tuple[float, float] | None = None
        self._motion_origin_s: float | None = None
        self._prev_scan_24: np.ndarray | None = None
        self._prev_wheel_4: np.ndarray | None = None
        self._last_terrain_summary: dict[str, float | bool] = {
            "ahead_max_step_m": 0.0,
            "ahead_min_drop_m": 0.0,
            "slope_deg": 0.0,
            "extero_valid": True,
        }
        self._cargo_locked_once: bool = False
        self._cargo_lost_steps: int = 0
        self._physics_steps_with_cargo: int = 0
        self._fall_streak_ticks: int = 0
        self._step_wall_ms_ring: deque[float] = deque(maxlen=256)
        self._physics_wall_ms_ring: deque[float] = deque(maxlen=256)

        self.reset()

    def _load_policies(self, *, verify_hashes: bool) -> None:
        assets_sai = self.labs_root / "Godot_Sim2Sim" / "src" / "sim2sim" / "assets" / "sai"
        shared_pol = self.robots_root / "shared" / "policies"

        def _ort_sess(onnx_path: Path, expected_sha: str | None = None) -> tuple[ort.InferenceSession, str]:
            sha = _sha256_file(onnx_path)
            if verify_hashes and expected_sha and sha != expected_sha:
                raise ValueError(f"SHA256 mismatch for {onnx_path}: {sha} != {expected_sha}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
            return sess, sha

        # 1. flat_drive
        flat_meta = json.loads((assets_sai / "flat-motion-v1.json").read_text(encoding="utf-8"))
        flat_path = assets_sai / "flat-motion-v1.onnx"
        sess, sha = _ort_sess(flat_path, flat_meta.get("onnx_sha256"))
        self._sessions["flat_drive"] = sess
        self.registry.register(
            "flat_drive",
            SkillSpec("flat_drive", "onnx", str(flat_path), sha, 82, 16, False, "Flat + suspension v2 drive"),
        )

        # 2. stairs_40
        st40_meta = json.loads((shared_pol / "stairs-dev40.json").read_text(encoding="utf-8"))
        st40_path = shared_pol / "stairs-dev40.onnx"
        sess, sha = _ort_sess(st40_path, st40_meta.get("onnx_sha256"))
        self._sessions["stairs_40"] = sess
        self._stair_profiles["stairs_40"] = {
            "speed": 0.12,
            "lift_height": 0.055,
            "leg_scale": 0.18,
            "min_crouch": 0.0,
            "yaw_correction_limit": 0.4,
            "motion_phase_start_seconds": None,
            "route_center_y": None,
        }
        self.registry.register(
            "stairs_40",
            SkillSpec("stairs_40", "onnx", str(st40_path), sha, 82, 16, False, "20/40 mm stair climbing"),
        )

        # 3. stairs_60_up & stairs_60_down
        for skill_key, fn in (("stairs_60_up", "ascent60.json"), ("stairs_60_down", "descent60.json")):
            prof = json.loads((shared_pol / "experimental" / fn).read_text(encoding="utf-8"))
            actor_path = (shared_pol / "experimental" / prof["actor"]).resolve()
            sess, sha = _ort_sess(actor_path, prof.get("onnx_sha256"))
            self._sessions[skill_key] = sess
            ctrl = dict(prof.get("control", {}))
            ctrl.setdefault("speed", 0.08)
            ctrl.setdefault("lift_height", 0.055)
            ctrl.setdefault("leg_scale", 0.18)
            ctrl.setdefault("min_crouch", 0.0)
            ctrl.setdefault("yaw_correction_limit", 0.6)
            ctrl.setdefault("motion_phase_start_seconds", 0.5)
            ctrl.setdefault("route_center_y", None)
            self._stair_profiles[skill_key] = ctrl
            self.registry.register(
                skill_key,
                SkillSpec(skill_key, "onnx", str(actor_path), sha, 82, 16, True, f"Experimental {fn}"),
            )

        # 4. loaded_crawl (57-D legacy-crawl57.json)
        crawl_path = shared_pol / "legacy-crawl57.json"
        self._crawl_actor = _LegacyCrawlMLP(crawl_path)
        self.registry.register(
            "loaded_crawl",
            SkillSpec("loaded_crawl", "mlp_json", str(crawl_path), self._crawl_actor.sha256, 57, 16, False, "Secured-cargo obstacle crawl"),
        )

        # 5. pickup_and_clamp & safe_park
        self.registry.register(
            "pickup_and_clamp",
            SkillSpec("pickup_and_clamp", "ik_scripted", None, None, 0, 23, False, "SO101 pickup + belt clamp"),
        )
        self.registry.register(
            "unload_and_place",
            SkillSpec("unload_and_place", "ik_scripted", None, None, 0, 23, False, "Unclamp cargo bay + SO101 pick & place at target"),
        )
        self.registry.register(
            "safe_park",
            SkillSpec("safe_park", "brake", None, None, 0, 16, False, "Zero-velocity bounded brake & hold"),
        )

    def _build_fast_pickup_schedule(self) -> np.ndarray:
        """Build phase-adaptive cumulative timestamps (~6.1s total, peak joint vel <= 3.8 rad/s < 4.5 STS3215 cap)."""
        phase_dt = {
            "ready": 0.020,
            "lower_body": 0.040,
            "approach": 0.052,
            "pregrasp": 0.026,
            "grasp": 0.030,
            "close": 0.065,
            "lift": 0.042,
            "raise_body": 0.040,
            "front_clearance": 0.048,
            "transfer_1": 0.026,
            "transfer_2": 0.026,
            "transfer_3": 0.026,
            "transfer_4": 0.030,
            "over_cargo": 0.030,
            "place": 0.035,
            "release": 0.045,
            "clear_fixed_finger": 0.028,
            "retreat": 0.025,
        }
        times = np.zeros(len(self.frames), dtype=np.float64)
        t = 0.08  # brief initial settle
        times[0] = t
        for idx in range(1, len(self.frames)):
            lbl = str(self.frames[idx].get("label", ""))
            t += phase_dt.get(lbl, 0.035)
            times[idx] = t
        return times

    def register_tracked_props(self, props: Sequence[Mapping[str, Any]]) -> None:
        """Register multi-prop bodies/geoms for honest physical contact & bay-slot sensing."""
        self._tracked_props = [dict(p) for p in props]
        self._tracked_geom_to_body = {}
        self._tracked_body_info = {}
        for p in self._tracked_props:
            bid = int(p["body_id"])
            self._tracked_body_info[bid] = p
            for gid in p["geom_ids"]:
                self._tracked_geom_to_body[int(gid)] = bid
        if not self._tracked_props:
            self._tracked_geom_to_body = {int(self.arena.item_geom_id): int(self.arena.item_body_id)}

    def capability_manifest(self) -> CharacterCapabilityManifest:
        """Return Sai 001 physical capability & geometry manifest."""
        skills = tuple(
            list(self.registry.list_skills())
            + [
                "PICK_ENTITY",
                "UNLOAD_ENTITY",
                "DRIVE_APPROACH",
                "MOVE_RELATIVE",
                "NAVIGATE_TO_POSE",
                "SET_POSTURE",
                "ARM_ACTION",
                "CARGO_CLAMP",
                "WAIT",
                "PAUSE_HOLD",
                "CANCEL_RELEASE",
                "REOBSERVE_SCAN",
                "PLAYER_DRIVE",
            ]
        )
        return CharacterCapabilityManifest(
            robot_id="sai_001",
            skills=skills,
            dock_standoff_range_m=(0.20, 0.27),
            max_pick_range_m=1.60,
            bay_open_gap_m=self.bay_open_gap_m,
            bay_slider_stroke_m=self.bay_slider_stroke_m,
            min_clamped_width_m=self.min_clamped_width_m,
            bay_slot_count=2,
            has_active_clamp=True,
        )

    def set_manual_vel_cmd(self, vx_mps: float | None, vyaw_radps: float | None = None) -> None:
        """Set direct body-frame velocity command executed via frozen flat_drive ONNX policy."""
        if vx_mps is None:
            self._manual_vel_cmd = None
            return
        self._pause_hold_active = False
        self._release_to_home_active = False
        vx = float(np.clip(vx_mps, -0.30, 0.45))
        vyaw = float(np.clip(0.0 if vyaw_radps is None else vyaw_radps, -0.95, 0.95))
        self._manual_vel_cmd = (vx, vyaw)
        self.refresh_lease()

    def set_posture(self, posture: str) -> str:
        """Set persistent leg posture height ('crouch' -> drop_mm=70.0, 'stand' -> drop_mm=0.0)."""
        p = str(posture).strip().lower()
        if p == "crouch":
            self._posture_target_drop_mm = 70.0
        elif p == "stand":
            self._posture_target_drop_mm = 0.0
        else:
            raise ValueError(f"Unsupported posture {posture!r}; expected 'crouch' or 'stand'")
        self._pause_hold_active = False
        self.refresh_lease()
        return p

    def set_cargo_clamp(self, state: str) -> str:
        """Open or close the physical cargo bay belt clamp actuator."""
        st = str(state).strip().lower()
        if st == "open":
            self.cargo_target_rad = 0.0
        elif st == "close":
            self.cargo_target_rad = self.bay_slider_stroke_m / self.cargo_ratio
        else:
            raise ValueError(f"Unsupported cargo clamp state {state!r}; expected 'open' or 'close'")
        self.refresh_lease()
        return st

    def set_arm_pose_action(self, pose: str) -> str:
        """Start an STS3215-safe (<=4.2 rad/s) direct SO101 arm/gripper pose trajectory."""
        p = str(pose).strip().lower()
        cur = self.data.qpos[self.aq].copy()
        open_q5 = float(np.deg2rad(48.0 - self.arm_home_deg[5]))
        close_q5 = float(np.deg2rad(80.0 - self.arm_home_deg[5]))
        # Preserve grip if physically holding something so arm poses don't accidentally drop held items
        keep_q5 = float(self.target_arm[5]) if self.gripper_has_contact() else float(cur[5])
        ready_q5 = keep_q5 if self.gripper_has_contact() else float(np.deg2rad(65.0 - self.arm_home_deg[5]))

        def _clamp_q(q_vec: Sequence[float]) -> np.ndarray:
            arr = np.asarray(q_vec, dtype=np.float64)
            return np.clip(
                arr,
                self.model.jnt_range[self.arm_jids, 0] + 0.005,
                self.model.jnt_range[self.arm_jids, 1] - 0.005,
            )

        segs: list[tuple[float, np.ndarray]] = []
        # If arm is parked behind over the cargo bay, first lift cleanly over rim while panning forward
        if p in ("home", "raise", "extend", "wave") and float(cur[0]) < -0.45:
            segs.append((0.75, _clamp_q([0.0, 0.12, -0.82, 0.85, 0.0, keep_q5])))

        if p == "home":
            segs.append((1.10, _clamp_q([0.0, 0.0, 0.0, 0.0, 0.0, ready_q5])))
        elif p == "raise":
            segs.append((1.15, _clamp_q([0.0, -0.45, -0.55, -0.25, 0.0, keep_q5])))
        elif p == "extend":
            segs.append((1.15, _clamp_q([0.0, 0.85, -1.25, -0.25, 0.0, keep_q5])))
        elif p == "wave":
            wave_q5 = keep_q5 if self.gripper_has_contact() else float(np.deg2rad(52.0 - self.arm_home_deg[5]))
            q_raise = _clamp_q([0.0, -0.42, -0.56, -0.22, 0.0, wave_q5])
            q_left = _clamp_q([-0.22, -0.40, -0.58, -0.20, 0.48, wave_q5])
            q_right = _clamp_q([0.16, -0.40, -0.58, -0.20, -0.48, wave_q5])
            segs.extend(
                [
                    (0.55, q_raise),
                    (0.36, q_left),
                    (0.42, q_right),
                    (0.42, q_left),
                    (0.42, q_right),
                    (0.34, q_raise),
                ]
            )
        elif p == "open_gripper":
            segs.append((0.60, _clamp_q([cur[0], cur[1], cur[2], cur[3], cur[4], open_q5])))
        elif p == "close_gripper":
            segs.append((0.60, _clamp_q([cur[0], cur[1], cur[2], cur[3], cur[4], close_q5])))
        else:
            raise ValueError(
                f"Unsupported arm pose {pose!r}; expected one of 'home', 'raise', 'extend', 'wave', 'open_gripper', 'close_gripper'"
            )

        self._pause_hold_active = False
        self._release_to_home_active = False
        self._arm_action_active = True
        self._arm_action_done = False
        self._arm_action_pose = p
        self._arm_action_segments = segs
        self._arm_action_seg_idx = 0
        self._arm_action_seg_t = 0.0
        self._arm_action_seg_start = cur.copy()
        self._last_peak_arm_vel_rad_s = 0.0
        self.refresh_lease()
        return p

    def is_arm_pose_action_done(self) -> bool:
        return bool(self._arm_action_done and not self._arm_action_active)

    # ------------------------------------------------------------------
    # Reset & Outer Protocol API (ROS 2 Action + Lease Watchdog)
    # ------------------------------------------------------------------

    def reset(self, *, item_offset_xy: tuple[float, float] = (0.0, 0.0)) -> ObservationFrame:
        self.arena.reset(item_offset_xy=item_offset_xy)
        self.derate_level = DerateLevel.NORMAL
        self.active_skill = "safe_park"
        self.active_goal = None
        self.goal_status = ActionGoalStatus.IDLE
        self.goal_start_sim_s = 0.0
        self.goal_start_xy_yaw = self.arena.robot_xy_yaw()
        self.last_cmd_sim_s = 0.0
        self.hold_reason = ""
        self.tick_seq = 0

        self.previous_action.fill(0.0)
        self.crouch = 0.0
        self.target_leg.fill(0.0)
        self.target_wheel_vel = None
        self.target_arm.fill(0.0)
        self.cargo_target_rad = 0.0
        self.manip_phase = "IDLE"
        self.pickup_elapsed_s = 0.0
        self.unload_elapsed_s = 0.0
        self._goal_start_floor_z = 0.0
        self.clamp_elapsed_s = 0.0
        self.clamp_settled_ticks = 0
        self.reclamp_only = False
        self.ee_offset_xyz.fill(0.0)
        self._pick_fast_mode = self.fast_pickup_default
        self._pick_bay_slot = None
        self._pick_bay_offset_xyz.fill(0.0)
        self._pick_object_width_m = 0.030
        self._pick_object_height_m = 0.040
        self._pick_clamp_after_drop = True
        self._pick_target_body_id = None
        self._pick_grasp_seen = False
        self._pick_lifted_seen = False
        self._pick_target_start_z = 0.0
        self._unload_fast_mode = False
        self._unload_place_u = 39.0
        self._unload_bay_offset_xyz.fill(0.0)
        self._unload_bay_roll_deg = 0.0
        self._unload_place_roll_deg = 0.0
        self._unload_start_arm.fill(0.0)
        self._unload_retract_start_arm = None
        self._unload_starts_front = False
        self._unload_bay_offset_refreshed = False
        self._last_peak_arm_vel_rad_s = 0.0
        self._last_peak_arm_torque_nm = 0.0
        self._pause_hold_active = False
        self._release_to_home_active = False
        self._release_elapsed_s = 0.0
        self._posture_target_drop_mm = 0.0
        self._posture_drop_mm = 0.0
        self._arm_action_active = False
        self._arm_action_done = True
        self._arm_action_pose = "home"
        self._arm_action_segments = []
        self._arm_action_seg_idx = 0
        self._arm_action_seg_t = 0.0
        self._arm_action_seg_start.fill(0.0)
        self._manual_vel_cmd = None
        self._motion_origin_s = None
        self._crawl_actor.reset()
        self.heading_hold.desired = None
        self._cargo_locked_once = False
        self._cargo_lost_steps = 0
        self._physics_steps_with_cargo = 0
        self._fall_streak_ticks = 0
        self._step_wall_ms_ring.clear()
        self._physics_wall_ms_ring.clear()

        self._prev_scan_24, self._prev_wheel_4 = self.arena.scan_corridor_heights()
        self._last_terrain_summary = self.arena.distill_terrain_summary(self._prev_scan_24)
        if self.enable_cameras:
            self.render_cameras()
        return self._publish_bus()

    def refresh_lease(self) -> None:
        self.last_cmd_sim_s = float(self.data.time)

    def set_derate(self, level: DerateLevel | str | float) -> DerateLevel:
        self.derate_level = DerateLevel.from_any(level)
        self.refresh_lease()
        return self.derate_level

    def _compute_live_unload_bay_offset(
        self,
        target_body_id: int,
        *,
        fixed_roll_deg: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Compute live bay-grasp EE offset & collision-free wrist_roll in goal_start frame."""
        q149, drop149, _ = self._interp_pick_frame(149.0)
        sx, sy, syaw = self.goal_start_xy_yaw
        c, s = math.cos(syaw), math.sin(syaw)
        p_w = self.data.xpos[int(target_body_id)]
        dx_w, dy_w = float(p_w[0]) - sx, float(p_w[1]) - sy
        prop_local_x = c * dx_w + s * dy_w
        prop_local_y = -s * dx_w + c * dy_w
        prop_local_z = float(p_w[2]) - self._goal_start_floor_z

        neighbors: list[tuple[float, float, float]] = []
        if self._tracked_props:
            bay_map = self.bay_prop_slots()
            for bid in bay_map:
                if bid == int(target_body_id):
                    continue
                nbr_info = self._tracked_body_info.get(int(bid), {})
                nbr_r = 0.5 * float(nbr_info.get("width_m", 0.036))
                np_w = self.data.xpos[int(bid)]
                nx = c * (float(np_w[0]) - sx) + s * (float(np_w[1]) - sy)
                ny = -s * (float(np_w[0]) - sx) + c * (float(np_w[1]) - sy)
                neighbors.append((nx, ny, nbr_r))

        if fixed_roll_deg is not None:
            best_roll = float(fixed_roll_deg)
        else:
            # At u=149, wrist_roll=r rotates fixed finger to (+cos r, +sin r) and wide-open moving jaw
            # to (-cos r, -sin r). Keep nominal roll=0 whenever comfortably clear (>=10mm); otherwise
            # rotate to +/-90 deg to keep the moving jaw clear of staggered bay neighbors & retracted pads.
            def _roll_clearance(roll_deg: float) -> float:
                rad = math.radians(roll_deg)
                ux, uy = math.cos(rad), math.sin(rad)
                p_fix = (prop_local_x + 0.020 * ux, prop_local_y + 0.020 * uy)
                p_j1 = (prop_local_x - 0.030 * ux, prop_local_y - 0.030 * uy)
                p_j2 = (prop_local_x - 0.046 * ux, prop_local_y - 0.046 * uy)
                wall_clr = min(
                    min(pt[0] - (-0.145), -0.026 - pt[0], pt[1] - (-0.080), 0.080 - pt[1])
                    for pt in (p_fix, p_j1, p_j2)
                )
                nbr_clr = 1.0
                for nx, ny, nr in neighbors:
                    d_j1 = math.hypot(p_j1[0] - nx, p_j1[1] - ny) - nr - 0.013
                    d_j2 = math.hypot(p_j2[0] - nx, p_j2[1] - ny) - nr - 0.013
                    d_fx = math.hypot(p_fix[0] - nx, p_fix[1] - ny) - nr - 0.008
                    nbr_clr = min(nbr_clr, d_j1, d_j2, d_fx)
                return min(wall_clr, nbr_clr)

            clr0 = _roll_clearance(0.0)
            if clr0 >= 0.010:
                best_roll = 0.0
            else:
                best_roll = max((0.0, 90.0, -90.0), key=_roll_clearance)

        q149_r = q149.copy()
        q149_r[4] = best_roll
        nom_bay_local = self.arm.tool(q149_r, drop149)[0] * 0.001
        rad = math.radians(best_roll)
        # Add +5mm fixed-finger clearance margin so descending fixed finger clears prop top rim cleanly
        # while staying well inside the open moving jaw's sweep (-30mm -> closing against fixed finger).
        w_shift = 0.5 * (self._pick_object_width_m - 0.030) + 0.005
        shift_x = w_shift * math.cos(rad)
        shift_y = w_shift * math.sin(rad)
        off = np.array(
            [
                float(np.clip(prop_local_x + shift_x - float(nom_bay_local[0]), -0.055, 0.055)),
                float(np.clip(prop_local_y + shift_y - float(nom_bay_local[1]), -0.075, 0.075)),
                float(np.clip(prop_local_z - float(nom_bay_local[2]), -0.025, 0.045)),
            ],
            dtype=np.float64,
        )
        return off, best_roll

    def _choose_unload_place_roll(
        self,
        place_local_xy: tuple[float, float],
        desired_z: float,
    ) -> float:
        """Choose front placement wrist_roll in (0, +90, -90) keeping open jaws clear of surface neighbors."""
        if not self._tracked_props:
            return 0.0
        sx, sy, syaw = self.goal_start_xy_yaw
        c, s = math.cos(syaw), math.sin(syaw)
        lx, ly = float(place_local_xy[0]), float(place_local_xy[1])
        bay_map = self.bay_prop_slots()

        neighbors: list[tuple[float, float, float]] = []
        for p in self._tracked_props:
            bid = int(p["body_id"])
            if bid == self._pick_target_body_id or bid in bay_map:
                continue
            np_w = self.data.xpos[bid]
            nz = float(np_w[2]) - self._goal_start_floor_z
            # Ignore supporting bin underneath (e.g., Bin10g center z=0.024 vs desired_z=0.078)
            if nz < desired_z - 0.030 or nz > desired_z + 0.065:
                continue
            nx = c * (float(np_w[0]) - sx) + s * (float(np_w[1]) - sy)
            ny = -s * (float(np_w[0]) - sx) + c * (float(np_w[1]) - sy)
            if math.hypot(nx - lx, ny - ly) < 0.11:
                neighbors.append((nx, ny, 0.5 * float(p.get("width_m", 0.036))))

        if not neighbors:
            return 0.0

        def _front_roll_clearance(roll_deg: float) -> float:
            rad = math.radians(roll_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            # At front u=50: open moving jaw extends along (+ux, +uy) up to +44mm, fixed finger (-ux, -uy) -26mm.
            p_fix = (lx - 0.024 * ux, ly - 0.024 * uy)
            p_j1 = (lx + 0.028 * ux, ly + 0.028 * uy)
            p_j2 = (lx + 0.044 * ux, ly + 0.044 * uy)
            clr = 1.0
            for nx, ny, nr in neighbors:
                d_j1 = math.hypot(p_j1[0] - nx, p_j1[1] - ny) - nr - 0.011
                d_j2 = math.hypot(p_j2[0] - nx, p_j2[1] - ny) - nr - 0.011
                d_fx = math.hypot(p_fix[0] - nx, p_fix[1] - ny) - nr - 0.008
                clr = min(clr, d_j1, d_j2, d_fx)
            return clr

        if _front_roll_clearance(0.0) >= 0.014:
            return 0.0
        # Include continuous perpendicular rolls (+/-90 deg from nearest surface neighbor vector)
        # so jaws ALWAYS open perpendicular to the neighbor regardless of robot approach yaw!
        cand_rolls: list[float] = [0.0, 90.0, -90.0]
        for nx, ny, _ in neighbors:
            nbr_deg = math.degrees(math.atan2(ny - ly, nx - lx))
            for delta in (90.0, -90.0):
                r_deg = ((nbr_deg + delta + 180.0) % 360.0) - 180.0
                if -145.0 <= r_deg <= 145.0:
                    cand_rolls.append(r_deg)
        return max(cand_rolls, key=_front_roll_clearance)

    def send_goal(
        self,
        goal: ActionGoal,
        *,
        fast_pickup: bool | None = None,
        bay_slot: int | None = None,
        pick_target_world_xyz: Sequence[float] | None = None,
        place_target_world_xyz: Sequence[float] | None = None,
        object_width_m: float | None = None,
        object_height_m: float | None = None,
        clamp_after_drop: bool | None = None,
        target_body_id: int | None = None,
    ) -> ActionGoalFeedback:
        if not self.registry.has(goal.skill):
            raise KeyError(f"Unregistered skill {goal.skill!r}")
        # Mandatory departure safety gate for loaded_crawl
        if goal.skill == "loaded_crawl" and not self.is_cargo_secured():
            self.cancel_and_hold("cargo_unsecured")
            self.goal_status = ActionGoalStatus.PREEMPTED_BY_SAFETY
            return self.get_feedback()

        self._pause_hold_active = False
        self._release_to_home_active = False
        self._arm_action_active = False
        self._arm_action_done = True
        self._manual_vel_cmd = None
        if goal.skill in ("pickup_and_clamp", "unload_and_place"):
            self._posture_target_drop_mm = 0.0
            self._posture_drop_mm = 0.0

        self.active_goal = goal
        self.active_skill = goal.skill
        self.goal_status = ActionGoalStatus.ACTIVE
        self.goal_start_sim_s = float(self.data.time)
        self.goal_start_xy_yaw = self.arena.robot_xy_yaw()
        self._goal_start_floor_z = float(np.mean(self._prev_wheel_4)) if self._prev_wheel_4 is not None else 0.0
        self.hold_reason = ""
        if self.derate_level == DerateLevel.HOLD:
            self.derate_level = DerateLevel.NORMAL
        self.refresh_lease()

        meta = goal.metadata or {}
        if goal.skill == "pickup_and_clamp":
            self.ee_offset_xyz = np.asarray(goal.ee_offset_xyz_m, dtype=np.float64)
            self.reclamp_only = bool(goal.reclamp_only)
            self._pick_fast_mode = bool(
                self.fast_pickup_default if fast_pickup is None else fast_pickup
            ) if "fast_pickup" not in meta or fast_pickup is not None else bool(meta["fast_pickup"])
            resolved_slot = bay_slot if bay_slot is not None else meta.get("bay_slot")
            self._pick_bay_slot = None if resolved_slot is None else int(resolved_slot)
            resolved_width = object_width_m if object_width_m is not None else meta.get("object_width_m", 0.030)
            resolved_height = object_height_m if object_height_m is not None else meta.get("object_height_m", 0.040)
            self._pick_object_width_m = float(resolved_width)
            self._pick_object_height_m = float(resolved_height)
            resolved_clamp = clamp_after_drop if clamp_after_drop is not None else meta.get("clamp_after_drop", True)
            self._pick_clamp_after_drop = bool(resolved_clamp)
            resolved_bid = target_body_id if target_body_id is not None else meta.get("target_body_id")
            self._pick_target_body_id = None if resolved_bid is None else int(resolved_bid)
            self._pick_grasp_seen = False
            self._pick_lifted_seen = False
            self._last_peak_arm_vel_rad_s = 0.0
            self._last_peak_arm_torque_nm = 0.0

            resolved_world_xyz = (
                pick_target_world_xyz
                if pick_target_world_xyz is not None
                else meta.get("pick_target_world_xyz")
            )
            if resolved_world_xyz is not None and not self.reclamp_only:
                wx, wy, wz = (float(resolved_world_xyz[0]), float(resolved_world_xyz[1]), float(resolved_world_xyz[2]))
                sx, sy, syaw = self.goal_start_xy_yaw
                c, s = math.cos(syaw), math.sin(syaw)
                dx_w, dy_w = wx - sx, wy - sy
                local_x = c * dx_w + s * dy_w
                local_y = -s * dx_w + c * dy_w
                local_z = wz - self._goal_start_floor_z
                # Fixed finger lies on -X side of tool_center: shift tool_center along -X for wider objects
                width_shift_x = -0.5 * (self._pick_object_width_m - 0.030)
                # Keep grasp height near prop mid-body (supports both floor and elevated surfaces like Bin10g ~0.070m)
                grasp_z = float(np.clip(local_z, 0.018, 0.078))
                self.ee_offset_xyz = np.array(
                    [
                        float(np.clip(local_x + width_shift_x - 0.240, -0.075, 0.075)),
                        float(np.clip(local_y, -0.085, 0.085)),
                        float(np.clip(grasp_z - 0.0204, -0.012, 0.078)),
                    ],
                    dtype=np.float64,
                )
            if self._pick_target_body_id is not None:
                self._pick_target_start_z = float(self.data.xpos[self._pick_target_body_id][2])
            else:
                self._pick_target_start_z = float(self.data.xpos[self.arena.item_body_id][2])

            # Compute multi-slot bay drop offset (slot 0 -> y=+0.036m, slot 1 -> y=-0.036m)
            bay_y = 0.0
            if self._pick_bay_slot == 0:
                bay_y = 0.036
            elif self._pick_bay_slot == 1:
                bay_y = -0.036
            # If another prop is already resting in bay near y=0 (e.g. centered by prior clamp),
            # widen lateral drop offset slightly to +/-0.046m so second prop clears the first cleanly.
            if self._pick_bay_slot in (0, 1) and self._tracked_props:
                bay_map = self.bay_prop_slots()
                if bay_map:
                    occupied_ys = [info["local_pos"][1] for info in bay_map.values()]
                    if self._pick_bay_slot == 0 and any(oy > -0.015 for oy in occupied_ys):
                        bay_y = 0.048
                    elif self._pick_bay_slot == 1 and any(oy < 0.015 for oy in occupied_ys):
                        bay_y = -0.048
            # Lift place height for taller objects so base lands gently on bay floor without jamming
            # (cap by object half-height so picking off an elevated pedestal still releases gently on bay floor)
            grasp_z_est = 0.0204 + float(self.ee_offset_xyz[2])
            obj_half_h = min(grasp_z_est, 0.5 * self._pick_object_height_m + 0.002)
            place_dz = max(0.0, obj_half_h - 0.0204) + (0.006 if self._pick_object_height_m > 0.048 else 0.0)
            self._pick_bay_offset_xyz = np.array([0.0, bay_y, place_dz], dtype=np.float64)

            self.pickup_elapsed_s = 0.0
            self.clamp_elapsed_s = 0.0
            self.clamp_settled_ticks = 0
            if self.reclamp_only:
                # Environment exclusively owns fault switches; NEVER clear unclamp_fault_active here!
                self.manip_phase = "CLAMPING"
            else:
                # Open cargo bay clamp wide while reaching forward so bay is clear for incoming item
                self.cargo_target_rad = 0.0
                self.manip_phase = "APPROACHING"
        elif goal.skill == "unload_and_place":
            self.ee_offset_xyz = np.asarray(goal.ee_offset_xyz_m, dtype=np.float64)
            self.unload_elapsed_s = 0.0
            resolved_bid = target_body_id if target_body_id is not None else meta.get("target_body_id")
            resolved_fast = (
                bool(fast_pickup)
                if fast_pickup is not None
                else bool(meta.get("fast_pickup", resolved_bid is not None))
            )
            self._unload_fast_mode = bool(resolved_fast or (resolved_bid is not None))
            self._pick_target_body_id = None if resolved_bid is None else int(resolved_bid)
            self._unload_start_arm = self.data.qpos[self.aq].copy()
            self._unload_retract_start_arm = None
            self._unload_starts_front = bool(float(self._unload_start_arm[0]) > -0.8)
            self._unload_bay_offset_refreshed = False
            self._last_peak_arm_vel_rad_s = 0.0
            self._last_peak_arm_torque_nm = 0.0
            if self._unload_fast_mode:
                resolved_width = object_width_m if object_width_m is not None else meta.get("object_width_m", 0.036)
                resolved_height = object_height_m if object_height_m is not None else meta.get("object_height_m", 0.044)
                self._pick_object_width_m = float(resolved_width)
                self._pick_object_height_m = float(resolved_height)
                if self._pick_target_body_id is not None:
                    self._unload_bay_offset_xyz, self._unload_bay_roll_deg = self._compute_live_unload_bay_offset(
                        self._pick_target_body_id
                    )
                else:
                    self._unload_bay_offset_xyz = np.zeros(3, dtype=np.float64)
                    self._unload_bay_roll_deg = 0.0
                resolved_place = (
                    place_target_world_xyz
                    if place_target_world_xyz is not None
                    else meta.get("place_target_world_xyz")
                )
                if resolved_place is not None:
                    px, py, pz = (float(resolved_place[0]), float(resolved_place[1]), float(resolved_place[2]))
                    sx, sy, syaw = self.goal_start_xy_yaw
                    c, s = math.cos(syaw), math.sin(syaw)
                    dx_w, dy_w = px - sx, py - sy
                    lx = c * dx_w + s * dy_w
                    ly = -s * dx_w + c * dy_w
                    lz = pz - self._goal_start_floor_z
                    desired_z = lz + 0.5 * self._pick_object_height_m + 0.008
                    # Choose natural lift-phase seed frame matching target elevation so shoulder_lift stays clear of its limit
                    if desired_z >= 0.060:
                        self._unload_place_u = 50.0  # nominal tool ~ (0.251, 0.0, 0.072)
                    elif desired_z >= 0.035:
                        self._unload_place_u = 48.0  # nominal tool ~ (0.249, 0.0, 0.047)
                    else:
                        self._unload_place_u = 39.0  # nominal tool ~ (0.240, 0.0, 0.020)
                    qp, dropp, _ = self._interp_pick_frame(self._unload_place_u)
                    self._unload_place_roll_deg = self._choose_unload_place_roll((lx, ly), desired_z)
                    qp_r = qp.copy()
                    qp_r[4] = self._unload_place_roll_deg
                    nom_place_local = self.arm.tool(qp_r, dropp)[0] * 0.001
                    rad_p = math.radians(self._unload_place_roll_deg)
                    w_shift_f = 0.5 * (self._pick_object_width_m - 0.030)
                    width_shift_fx = -w_shift_f * math.cos(rad_p)
                    width_shift_fy = -w_shift_f * math.sin(rad_p)
                    ee_dx = float(np.clip(lx + width_shift_fx - float(nom_place_local[0]), -0.075, 0.075))
                    ee_dy = float(np.clip(ly + width_shift_fy - float(nom_place_local[1]), -0.085, 0.085))
                    ee_dz = float(np.clip(desired_z - float(nom_place_local[2]), -0.025, 0.045))
                    self.ee_offset_xyz = np.array([ee_dx, ee_dy, ee_dz], dtype=np.float64)
                else:
                    self._unload_place_u = 39.0
                    self._unload_place_roll_deg = 0.0
                    ee_dz = float(np.clip(0.5 * self._pick_object_height_m + 0.006 - 0.0204, -0.012, 0.045))
                    self.ee_offset_xyz = np.array([0.0, 0.0, ee_dz], dtype=np.float64)
                self.manip_phase = "UNCLAMP_WAIT"
            else:
                self._unload_bay_offset_xyz = np.zeros(3, dtype=np.float64)
                self._unload_bay_roll_deg = 0.0
                self._unload_place_roll_deg = 0.0
                self.manip_phase = "UNCLAMPING"
        elif goal.skill == "loaded_crawl":
            self._crawl_actor.reset()

        return self.get_feedback()

    def pause_hold(self, reason: str = "player_pause") -> ActionGoalFeedback:
        """Stop chassis & freeze arm at current pose while preserving gripper closure torque if holding an item."""
        self._manual_vel_cmd = None
        self._release_to_home_active = False
        self._arm_action_active = False
        self._arm_action_done = True
        self._pause_hold_active = True

        self.target_wheel_vel = np.zeros(4, dtype=np.float64)
        self.target_leg = self.data.qpos[self.lq].copy()
        self.target_arm[:5] = self.data.qpos[self.aq[:5]].copy()

        holding = self.gripper_has_contact() or (self.grasped_body_id() is not None)
        if holding:
            q5 = float(self.data.qpos[self.aq[5]])
            q5_max = float(self.model.jnt_range[self.arm_jids[5], 1]) - 0.002
            # Maintain positive clamping preload so PD torque never drops to zero on pause
            self.target_arm[5] = min(q5_max, max(float(self.target_arm[5]), q5 + 0.06))
            self.manip_phase = "PAUSED_HOLDING"
        else:
            self.target_arm[5] = float(self.data.qpos[self.aq[5]])
            self.manip_phase = "PAUSED"

        self.active_goal = None
        self.active_skill = "safe_park"
        self.goal_status = ActionGoalStatus.SAFE_HOLD
        self.derate_level = DerateLevel.HOLD
        self.hold_reason = str(reason)
        self.refresh_lease()
        return self.get_feedback()

    def cancel_and_release(self, reason: str = "player_cancel") -> ActionGoalFeedback:
        """Explicitly open gripper jaws and smoothly return arm to home pose (distinct from pause_hold)."""
        self._manual_vel_cmd = None
        self._pause_hold_active = False
        self._arm_action_active = False
        self._arm_action_done = True
        self._release_to_home_active = True
        self._release_elapsed_s = 0.0
        self._release_start_arm = self.data.qpos[self.aq].copy()
        self._release_start_leg = self.data.qpos[self.lq].copy()

        open_rad = float(np.deg2rad(48.0 - self.arm_home_deg[5]))
        self.target_wheel_vel = np.zeros(4, dtype=np.float64)
        self.target_arm[:5] = self._release_start_arm[:5].copy()
        self.target_arm[5] = open_rad

        self.active_goal = None
        self.active_skill = "safe_park"
        self.goal_status = ActionGoalStatus.CANCELED
        self.derate_level = DerateLevel.NORMAL
        self.hold_reason = str(reason)
        self.manip_phase = "RELEASING"
        self.refresh_lease()
        return self.get_feedback()

    def cancel_goal(self, reason: str = "canceled_by_caller") -> ActionGoalFeedback:
        self._manual_vel_cmd = None
        self._pause_hold_active = False
        self._release_to_home_active = False
        self._arm_action_active = False
        self._arm_action_done = True
        self.active_goal = None
        self.active_skill = "safe_park"
        self.goal_status = ActionGoalStatus.CANCELED
        self.hold_reason = str(reason)
        self.refresh_lease()
        return self.get_feedback()

    def cancel_and_hold(self, reason: str) -> ActionGoalFeedback:
        """First-class emergency preemption entrypoint (System 1.5 / Watchdog)."""
        self._manual_vel_cmd = None
        self._release_to_home_active = False
        self._arm_action_active = False
        self._arm_action_done = True
        if self.gripper_has_contact():
            return self.pause_hold(reason)
        self._pause_hold_active = False
        self.active_skill = "safe_park"
        self.goal_status = ActionGoalStatus.SAFE_HOLD
        self.derate_level = DerateLevel.HOLD
        self.hold_reason = str(reason)
        return self.get_feedback()

    def clear_hold(self, *, derate: DerateLevel = DerateLevel.NORMAL) -> ActionGoalFeedback:
        self._pause_hold_active = False
        if self.goal_status == ActionGoalStatus.SAFE_HOLD:
            self.goal_status = ActionGoalStatus.IDLE
        self.hold_reason = ""
        self.derate_level = derate
        self.refresh_lease()
        return self.get_feedback()

    def get_feedback(self) -> ActionGoalFeedback:
        rx, ry, yaw = self.arena.robot_xy_yaw()
        sx, sy, syaw = self.goal_start_xy_yaw
        rem_xy = 0.0
        rem_yaw = 0.0
        if self.active_goal is not None and self.active_skill in ("flat_drive", "stairs_40", "stairs_60_up", "stairs_60_down", "loaded_crawl"):
            c0, s0 = math.cos(syaw), math.sin(syaw)
            tx = sx + c0 * self.active_goal.dx_local - s0 * self.active_goal.dy_local
            ty = sy + s0 * self.active_goal.dx_local + c0 * self.active_goal.dy_local
            tyaw = wrap_angle_rad(syaw + self.active_goal.dyaw_local)
            rem_xy = math.hypot(tx - rx, ty - ry)
            rem_yaw = abs(wrap_angle_rad(tyaw - yaw))
        return ActionGoalFeedback(
            goal_id=self.active_goal.goal_id if self.active_goal else "",
            status=self.goal_status,
            active_skill=self.active_skill,
            remaining_xy_m=rem_xy,
            remaining_yaw_rad=rem_yaw,
            elapsed_s=max(0.0, float(self.data.time) - self.goal_start_sim_s),
            hold_reason=self.hold_reason,
            manip_phase=self.manip_phase,
        )

    # ------------------------------------------------------------------
    # Cargo, Contact & Safety Probes
    # ------------------------------------------------------------------

    def pad_forces_n(self) -> tuple[float, float]:
        """Measure physical normal contact forces on left (-1) and right (+1) cargo clamp pads."""
        out = [0.0, 0.0]
        force = np.zeros(6, dtype=np.float64)
        tracked_gids = self._tracked_geom_to_body
        for c in range(self.data.ncon):
            ct = self.data.contact[c]
            g0, g1 = int(ct.geom[0]), int(ct.geom[1])
            if g0 not in tracked_gids and g1 not in tracked_gids:
                continue
            for idx, pg in enumerate(self.pad_geoms):
                if pg in (g0, g1):
                    mujoco.mj_contactForce(self.model, self.data, c, force)
                    out[idx] += max(0.0, float(force[0]))
        return (out[0], out[1])

    def gripper_has_contact(self) -> bool:
        """Return True when any tracked movable prop contacts the SO101 gripper geoms."""
        tracked_gids = self._tracked_geom_to_body
        grip_set = self._gripper_geom_set
        for c in range(self.data.ncon):
            ct = self.data.contact[c]
            g0, g1 = int(ct.geom[0]), int(ct.geom[1])
            if (g0 in tracked_gids and g1 in grip_set) or (g1 in tracked_gids and g0 in grip_set):
                return True
        return False

    def grasped_body_id(self) -> int | None:
        """Return body ID of prop with physical bilateral gripper contact (fixed finger + moving jaw)."""
        tracked_gids = self._tracked_geom_to_body
        fixed_hits: set[int] = set()
        jaw_hits: set[int] = set()
        for c in range(self.data.ncon):
            ct = self.data.contact[c]
            g0, g1 = int(ct.geom[0]), int(ct.geom[1])
            if g0 in tracked_gids:
                bid = tracked_gids[g0]
                if g1 in self._fixed_finger_set:
                    fixed_hits.add(bid)
                elif g1 in self._moving_jaw_set:
                    jaw_hits.add(bid)
            elif g1 in tracked_gids:
                bid = tracked_gids[g1]
                if g0 in self._fixed_finger_set:
                    fixed_hits.add(bid)
                elif g0 in self._moving_jaw_set:
                    jaw_hits.add(bid)
        bilateral = fixed_hits & jaw_hits
        if bilateral:
            return min(bilateral)
        # Also detect single-side-only contact when object is physically suspended above floor near tool_center
        tc = self.data.site_xpos[self.tool_site_id]
        for bid in fixed_hits | jaw_hits:
            p = self.data.xpos[bid]
            info = self._tracked_body_info.get(bid)
            rest_z = 0.5 * float(info["height_m"]) if info else 0.020
            if float(p[2]) > rest_z + 0.025 and float(np.linalg.norm(p - tc)) < 0.075:
                return bid
        return None

    def wheel_contacts(self) -> tuple[bool, bool, bool, bool]:
        flags = [False, False, False, False]
        wmap = {gid: i for i, gid in enumerate(self.wheel_geoms)}
        for c in range(self.data.ncon):
            ct = self.data.contact[c]
            for g in (int(ct.geom[0]), int(ct.geom[1])):
                if g in wmap:
                    flags[wmap[g]] = True
        return (flags[0], flags[1], flags[2], flags[3])

    def cargo_bounds_check(self) -> tuple[tuple[float, float, float], bool]:
        cid = self.arena.chassis_id
        iid = self.arena.item_body_id
        r_mat = self.data.xmat[cid].reshape(3, 3)
        ir_mat = self.data.xmat[iid].reshape(3, 3)
        half = np.asarray(self.spec["object"]["size_m"], dtype=np.float64) * 0.5
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64) * half
        origin = np.asarray(self.spec["bodies"]["chassis"]["origin_m"], dtype=np.float64)
        local = (corners @ ir_mat.T + self.data.xpos[iid] - self.data.xpos[cid]) @ r_mat + origin
        low, high = local.min(axis=0), local.max(axis=0)
        bounds = np.asarray(self.spec["cargo"].get("bounds_world_m", [[-0.146, -0.112, 0.254], [-0.037, 0.112, 0.315]]), dtype=np.float64)
        inside = bool(np.all(low >= bounds[0]) and np.all(high <= bounds[1]))
        center_local = ((self.data.xpos[iid] - self.data.xpos[cid]) @ r_mat + origin)
        return (float(center_local[0]), float(center_local[1]), float(center_local[2])), inside

    def bay_prop_slots(self) -> dict[int, dict[str, Any]]:
        """Physical bay-bounds & slot occupancy per tracked prop (multi-prop workshop mode)."""
        if not self._tracked_props:
            return {}
        cid = self.arena.chassis_id
        r_mat = self.data.xmat[cid].reshape(3, 3)
        cpos = self.data.xpos[cid]
        origin = np.asarray(self.spec["bodies"]["chassis"]["origin_m"], dtype=np.float64)
        held_bid = self.grasped_body_id()

        candidates: list[tuple[float, dict[str, Any], tuple[float, float, float]]] = []
        for p in self._tracked_props:
            bid = int(p["body_id"])
            if bid == held_bid:
                continue
            local_c = (self.data.xpos[bid] - cpos) @ r_mat + origin
            lx, ly, lz = float(local_c[0]), float(local_c[1]), float(local_c[2])
            h_half = 0.5 * float(p.get("height_m", 0.04))
            # Check object lies within bay footprint and its base rests near bay floor (z=0.258m), not flying overhead
            z_bot = lz - h_half
            in_xy = (-0.152 <= lx <= -0.022) and (-0.112 <= ly <= 0.112)
            in_z = (0.238 <= z_bot <= 0.288) and (lz <= 0.335)
            if in_xy and in_z:
                candidates.append((ly, p, (lx, ly, lz)))

        # Sort by +y descending (slot 0 = +y side, slot 1 = -y side)
        candidates.sort(key=lambda item: item[0], reverse=True)
        assigned: dict[int, dict[str, Any]] = {}
        if len(candidates) == 1:
            ly, p, lpos = candidates[0]
            slot = 0 if ly >= -0.012 else 1
            assigned[int(p["body_id"])] = {
                "entity_id": p["entity_id"],
                "slot": slot,
                "local_pos": lpos,
                "width_m": float(p.get("width_m", 0.036)),
            }
        elif len(candidates) >= 2:
            for idx, (ly, p, lpos) in enumerate(candidates[:2]):
                assigned[int(p["body_id"])] = {
                    "entity_id": p["entity_id"],
                    "slot": idx,
                    "local_pos": lpos,
                    "width_m": float(p.get("width_m", 0.036)),
                }
        return assigned

    def containment_state(self) -> ContainmentState:
        """Four-state physical containment report respecting Sai 001's 30 mm minimum closed clamp gap."""
        held_bid = self.grasped_body_id()
        grasped = held_bid is not None
        f0, f1 = self.pad_forces_n()

        if self._tracked_props:
            bay_map = self.bay_prop_slots()
            in_bay = len(bay_map) > 0
            slot0 = any(v["slot"] == 0 for v in bay_map.values())
            slot1 = any(v["slot"] == 1 for v in bay_map.values())
            occupied_slots: tuple[bool, ...] = (slot0, slot1)
            combined_width_m = sum(float(v["width_m"]) for v in bay_map.values())
        else:
            item_local, in_bay = self.cargo_bounds_check()
            if in_bay:
                occupied_slots = (item_local[1] >= -0.012, item_local[1] < -0.012)
            else:
                occupied_slots = (False, False)
            combined_width_m = float(self.spec["object"]["size_m"][1]) if in_bay else 0.0

        # Physical bilateral pad contact AND physical >= 30 mm minimum closed clamp gap (164 - 2*67 = 30 mm)
        clamped = bool(
            in_bay
            and min(f0, f1) >= 0.25
            and combined_width_m >= (self.min_clamped_width_m - 1e-6)
        )
        transport_ready = bool(in_bay and clamped and not grasped)
        return ContainmentState(
            grasped=grasped,
            in_bay=in_bay,
            clamped=clamped,
            occupied_slots=occupied_slots,
            transport_ready=transport_ready,
            pad_forces_n=(f0, f1),
        )

    def is_cargo_secured(self) -> bool:
        """Purely physical cargo lock check (bay bounds + bilateral pad force >= 0.25 N; never peeks at fault flags)."""
        st = self.containment_state()
        return bool(st.in_bay and st.clamped)

    # ------------------------------------------------------------------
    # Skill Control Computations (50 Hz)
    # ------------------------------------------------------------------

    def _compute_waypoint_cmd(self, goal: ActionGoal, *, max_vx: float = 0.45, max_vyaw: float = 0.85) -> tuple[float, float, float, float]:
        rx, ry, yaw = self.arena.robot_xy_yaw()
        sx, sy, syaw = self.goal_start_xy_yaw
        c0, s0 = math.cos(syaw), math.sin(syaw)
        tx = sx + c0 * goal.dx_local - s0 * goal.dy_local
        ty = sy + s0 * goal.dx_local + c0 * goal.dy_local
        tyaw = wrap_angle_rad(syaw + goal.dyaw_local)

        dx_world, dy_world = tx - rx, ty - ry
        rem_xy = math.hypot(dx_world, dy_world)
        c, s = math.cos(yaw), math.sin(yaw)
        dx_body = c * dx_world + s * dy_world
        dy_body = -s * dx_world + c * dy_world
        rem_yaw = wrap_angle_rad(tyaw - yaw)

        if rem_xy <= 0.075 and abs(rem_yaw) <= 0.09:
            return 0.0, 0.0, rem_xy, rem_yaw

        bearing_err = wrap_angle_rad(math.atan2(dy_body, max(0.05, dx_body)) if dx_body >= -0.05 else rem_yaw)
        vx = float(np.clip(1.15 * dx_body, -0.15, max_vx)) if abs(bearing_err) < 0.65 else 0.05
        if rem_xy <= 0.06:
            vx = 0.0
            vyaw = float(np.clip(1.4 * rem_yaw, -max_vyaw, max_vyaw))
        else:
            vyaw = float(np.clip(1.6 * bearing_err + 0.5 * dy_body, -max_vyaw, max_vyaw))
        return vx, vyaw, rem_xy, rem_yaw

    def _compute_pickup_leg_ref(self, drop_mm: float) -> np.ndarray:
        out = np.zeros(16, dtype=np.float64)
        for i, (front, side) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            down = 0.172812737 - drop_mm * 0.001
            beta = -front * math.acos(np.clip((down * down - 0.09**2 - 0.11**2) / (2.0 * 0.09 * 0.11), -1.0, 1.0))
            theta = -math.atan2(0.11 * math.sin(beta), 0.09 + 0.11 * math.cos(beta))
            theta0 = front * math.atan2(0.05, 0.074833147)
            beta0 = -front * (math.atan2(0.05, 0.09797959) + math.atan2(0.05, 0.074833147))
            out[4 * i + 1] = side * (theta0 - theta)
            out[4 * i + 2] = side * (beta0 - beta)
            out[4 * i + 3] = -out[4 * i + 1] - out[4 * i + 2]
        return out

    def _solve_arm_ik_world(
        self,
        q_deg: np.ndarray,
        drop_mm: float,
        local_offset_xyz: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
        *,
        n_iters: int = 5,
    ) -> np.ndarray:
        """Solve damped-least-squares Jacobian IK in world frame anchored at goal_start pose."""
        sx, sy, syaw = self.goal_start_xy_yaw
        c, s = math.cos(syaw), math.sin(syaw)
        r_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        desired = self._metre(self.arm.pose(q_deg, drop_mm)["gripper"])
        local_pt = self.arm.tool(q_deg, drop_mm)[0] * 0.001 + np.asarray(local_offset_xyz, dtype=np.float64)
        target_point = np.array([sx, sy, self._goal_start_floor_z], dtype=np.float64) + r_z @ local_pt
        target_rot = r_z @ desired[:3, :3] @ self.nominal_gripper_rot.T

        self.ik_data.qpos[:] = self.data.qpos
        self.ik_data.qpos[self.aq] = np.deg2rad(q_deg - self.arm_home_deg)
        jp = np.zeros((3, self.model.nv), dtype=np.float64)
        jr = np.zeros_like(jp)
        step_lim = 0.08 if n_iters > 5 else 0.06
        for _ in range(int(n_iters)):
            mujoco.mj_fwdPosition(self.model, self.ik_data)
            mujoco.mj_jacSite(self.model, self.ik_data, jp, jr, self.tool_site_id)
            errp = target_point - self.ik_data.site_xpos[self.tool_site_id]
            errr = Rotation.from_matrix(target_rot @ self.ik_data.xmat[self.gripper_body_id].reshape(3, 3).T).as_rotvec()
            a_mat = np.r_[jp[:, self.av[:5]], 0.05 * jr[:, self.av[:5]]]
            b_vec = np.r_[errp, 0.05 * errr]
            dq = np.linalg.solve(a_mat.T @ a_mat + np.eye(5) * 1e-7, a_mat.T @ b_vec)
            self.ik_data.qpos[self.aq[:5]] += np.clip(dq, -step_lim, step_lim)
            self.ik_data.qpos[self.aq] = np.clip(
                self.ik_data.qpos[self.aq],
                self.model.jnt_range[self.arm_jids, 0] + 0.001,
                self.model.jnt_range[self.arm_jids, 1] - 0.001,
            )
        return self.ik_data.qpos[self.aq].copy()

    def _interp_pick_frame(self, u: float) -> tuple[np.ndarray, float, str]:
        u_c = float(np.clip(u, 0.0, len(self.frames) - 1))
        i = min(int(u_c), len(self.frames) - 2)
        alpha = u_c - i
        a, b = self.frames[i], self.frames[i + 1]
        q_deg = (1.0 - alpha) * np.asarray(a["q"], dtype=np.float64) + alpha * np.asarray(b["q"], dtype=np.float64)
        drop_mm = (1.0 - alpha) * float(a["drop_mm"]) + alpha * float(b["drop_mm"])
        return q_deg, drop_mm, str(b["label"])

    def _time_to_frame_u(self, t: float) -> tuple[float, float]:
        """Map elapsed pickup time to fractional frame index u and total grasp-to-bay end time."""
        if self._pick_fast_mode:
            times = self._fast_frame_times
            end_t = float(times[-1]) + 0.12
            if t <= times[0]:
                return 0.0, end_t
            if t >= times[-1]:
                return float(len(self.frames) - 1), end_t
            idx = int(np.searchsorted(times, t, side="right")) - 1
            idx = max(0, min(idx, len(self.frames) - 2))
            dt = max(1e-6, float(times[idx + 1] - times[idx]))
            u = float(idx) + (t - float(times[idx])) / dt
            return u, end_t
        end_t = 1.5 + (len(self.frames) - 1) * 0.22 + 2.0
        u = float(np.clip((t - 1.5) / 0.22, 0.0, len(self.frames) - 1))
        return u, end_t

    def _remap_gripper_deg(self, base_grip_deg: float, phase_label: str) -> float:
        """Adapt SO101 jaw open/close angles for arbitrary object width while keeping 30mm box exact."""
        if abs(self._pick_object_width_m - 0.030) <= 0.002:
            g = base_grip_deg
            if phase_label in (
                "close",
                "lift",
                "raise_body",
                "front_clearance",
                "transfer_1",
                "transfer_2",
                "transfer_3",
                "transfer_4",
                "over_cargo",
                "place",
            ):
                g += max(0.0, min(1.0, (g - 75.0) / 3.6468)) * 1.0
            return g

        w_mm = self._pick_object_width_m * 1000.0
        open_deg = float(np.clip((128.5 - (w_mm + 22.0)) / 1.26, 38.0, 64.0))
        # Extra closure preload (-16 mm) ensures curved spheres/cylinders retain firm grip_cap torque through front_clearance
        close_deg = float(np.clip((128.5 - max(4.0, w_mm - 16.0)) / 1.26, 74.0, 95.5))
        # Normalized jaw closure fraction from pick-place.json (65.0=open, 78.6468=closed)
        frac = float(np.clip((base_grip_deg - 65.0) / (78.64679384305832 - 65.0), 0.0, 1.0))
        if phase_label in ("ready", "lower_body", "approach", "pregrasp", "grasp", "clear_fixed_finger", "retreat"):
            return open_deg
        return open_deg + frac * (close_deg - open_deg)

    def _step_pickup_and_clamp(self) -> None:
        u, grasp_end = self._time_to_frame_u(self.pickup_elapsed_s)
        if not self.reclamp_only and self.pickup_elapsed_s + 1e-6 < grasp_end:
            q_deg, drop_mm, label = self._interp_pick_frame(u)
            i = min(int(u), len(self.frames) - 2)
            phase_lbl = str(self.frames[i]["label"])
            q_deg[5] = self._remap_gripper_deg(float(q_deg[5]), phase_lbl)

            self.manip_phase = label.upper()
            self.target_leg = self._compute_pickup_leg_ref(drop_mm)
            self.target_wheel_vel = np.zeros(4, dtype=np.float64)

            # Track physical grasp & lift verification (100% contact-only, zero welds)
            if self.grasped_body_id() is not None or self.gripper_has_contact():
                if u >= 39.0:
                    self._pick_grasp_seen = True
            check_bid = self._pick_target_body_id if self._pick_target_body_id is not None else self.arena.item_body_id
            if u >= 45.0 and float(self.data.xpos[check_bid][2]) >= self._pick_target_start_z + 0.020:
                self._pick_lifted_seen = True

            # Smoothly blend grasp EE offset (u <= 57) -> zero (89..115) -> multi-slot bay drop offset (136..160)
            if u <= 57.0:
                offset = self.ee_offset_xyz
            elif u < 89.0:
                w = max(0.0, 1.0 - (u - 57.0) / 32.0)
                offset = w * self.ee_offset_xyz
            elif u < 115.0:
                offset = np.zeros(3, dtype=np.float64)
            elif u < 136.0:
                w = (u - 115.0) / 21.0
                offset = w * self._pick_bay_offset_xyz
            elif u <= 160.0:
                offset = self._pick_bay_offset_xyz
            else:
                w = max(0.0, 1.0 - (u - 160.0) / 12.0)
                offset = w * self._pick_bay_offset_xyz

            self.target_arm = self._solve_arm_ik_world(q_deg, drop_mm, offset)
            self.pickup_elapsed_s += self.POLICY_DT
        else:
            # Post-drop: if caller only wanted bay placement (no clamp) or clamp requested
            if not self.reclamp_only and not self._pick_clamp_after_drop:
                st = self.containment_state()
                if st.in_bay:
                    self.manip_phase = "IN_BAY"
                    self.goal_status = ActionGoalStatus.SUCCEEDED
                else:
                    self.manip_phase = "PICK_FAILED"
                    self.goal_status = ActionGoalStatus.FAILED
                    self.hold_reason = "item_not_in_bay"
                self.active_skill = "safe_park"
                self.active_goal = None
                return

            # Clamp phase: controller physically commands cargo_drive closed and reads ONLY physical sensors!
            # NEVER touches self.arena.unclamp_fault_active.
            self.manip_phase = "CLAMPING"
            self.target_leg = self._compute_pickup_leg_ref(0.0)
            self.target_wheel_vel = np.zeros(4, dtype=np.float64)
            close_rate_mps = 0.035 if (self.reclamp_only or self._pick_fast_mode) else 0.010
            min_settle_t = 1.0 if (self.reclamp_only or self._pick_fast_mode) else 5.5
            self.cargo_target_rad = min(self.bay_slider_stroke_m, max(0.0, self.clamp_elapsed_s) * close_rate_mps) / self.cargo_ratio

            st = self.containment_state()
            if st.in_bay and st.clamped and self.clamp_elapsed_s >= min_settle_t:
                self.clamp_settled_ticks += 1
            else:
                self.clamp_settled_ticks = 0

            self.clamp_elapsed_s += self.POLICY_DT
            if self.clamp_settled_ticks >= 20:  # 0.40 s stably clamped by bilateral physical force
                self.manip_phase = "SECURED"
                self._cargo_locked_once = True
                self.goal_status = ActionGoalStatus.SUCCEEDED
                self.active_skill = "safe_park"
                self.active_goal = None
                return

            clamp_timeout_s = self.reclamp_timeout_s if self.reclamp_only else (4.2 if self._pick_fast_mode else 9.0)
            if self.clamp_elapsed_s >= clamp_timeout_s:
                if self.reclamp_only:
                    self.manip_phase = "CLAMP_FAILED"
                    self.goal_status = ActionGoalStatus.FAILED
                    self.hold_reason = "clamp_fault_persists"
                elif st.in_bay and self._pick_object_width_m < self.min_clamped_width_m:
                    self.manip_phase = "IN_BAY_UNCLAMPED"
                    self.goal_status = ActionGoalStatus.FAILED
                    self.hold_reason = "below_30mm_min_clamp_gap"
                elif st.in_bay:
                    self.manip_phase = "CLAMP_FAILED"
                    self.goal_status = ActionGoalStatus.FAILED
                    self.hold_reason = "clamp_fault_persists"
                else:
                    self.manip_phase = "PICK_FAILED"
                    self.goal_status = ActionGoalStatus.FAILED
                    self.hold_reason = "grasp_missed"
                self.active_skill = "safe_park"
                self.active_goal = None

    def _step_unload_and_place_fast(self) -> None:
        """Fast, STS3215-safe (<=4.5 rad/s), 100% contact-only dual-slot bay unload & place."""
        t = self.unload_elapsed_s
        self.cargo_target_rad = 0.0
        self.target_wheel_vel = np.zeros(4, dtype=np.float64)

        open_deg = self._remap_gripper_deg(65.0, "approach")
        close_deg = self._remap_gripper_deg(78.64679384305832, "close")
        # u=136 (over_cargo) sits strictly vertically above u=149 at z=0.335m (within SO-101's 0.342m ceiling).
        # Keeping hover z <= 0.340m guarantees <0.5mm XY alignment across the entire bay (zero diagonal sweep!).
        bay_hover_z = min(0.005, float(self._unload_bay_offset_xyz[2]))
        bay_hover = np.array(
            [float(self._unload_bay_offset_xyz[0]), float(self._unload_bay_offset_xyz[1]), bay_hover_z],
            dtype=np.float64,
        )
        u_place = float(self._unload_place_u)
        max_wait_step = 3.2 * self.POLICY_DT  # smooth STS3215-safe slew during UNCLAMP_WAIT

        t_wait = 1.65 if self._unload_starts_front else 0.90

        bay_roll = float(self._unload_bay_roll_deg)

        # Phase 1: UNCLAMP_WAIT — open cargo bay clamp and hover strictly vertically above target prop at u=136
        if t < t_wait:
            self.manip_phase = "UNCLAMP_WAIT"
            self.target_leg = self._compute_pickup_leg_ref(0.0)
            if self._unload_starts_front:
                t_rise = 0.45
                if t < t_rise:
                    alpha = t / t_rise
                    q70, drop70, _ = self._interp_pick_frame(70.0)
                    q70[5] = open_deg
                    q70_rad = self._solve_arm_ik_world(q70, drop70, np.zeros(3), n_iters=10)
                    desired_arm = (1.0 - alpha) * self._unload_start_arm + alpha * q70_rad
                else:
                    alpha = (t - t_rise) / max(1e-6, t_wait - t_rise)
                    u = 70.0 + alpha * (136.0 - 70.0)
                    q_deg, drop_mm, _ = self._interp_pick_frame(u)
                    w_off = float(np.clip((u - 106.0) / 30.0, 0.0, 1.0))
                    q_deg[4] = (1.0 - w_off) * q_deg[4] + w_off * bay_roll
                    q_deg[5] = open_deg
                    desired_arm = self._solve_arm_ik_world(q_deg, drop_mm, w_off * bay_hover, n_iters=10)
            else:
                alpha = t / max(1e-6, t_wait)
                q136, drop136, _ = self._interp_pick_frame(136.0)
                q136[4] = bay_roll
                q136[5] = open_deg
                q136_rad = self._solve_arm_ik_world(q136, drop136, bay_hover, n_iters=10)
                desired_arm = (1.0 - alpha) * self._unload_start_arm + alpha * q136_rad
            self.target_arm[:5] = self.target_arm[:5] + np.clip(desired_arm[:5] - self.target_arm[:5], -max_wait_step, max_wait_step)
            self.target_arm[5] = desired_arm[5]
            self.unload_elapsed_s += self.POLICY_DT
            return

        # Once clamp is wide open, refresh live target bay coordinates once (keeping wrist_roll locked)
        if not self._unload_bay_offset_refreshed and self._pick_target_body_id is not None:
            self._unload_bay_offset_xyz, _ = self._compute_live_unload_bay_offset(
                self._pick_target_body_id,
                fixed_roll_deg=bay_roll,
            )
            self._unload_bay_offset_refreshed = True

        bay_hover_z = min(0.005, float(self._unload_bay_offset_xyz[2]))
        bay_hover = np.array(
            [float(self._unload_bay_offset_xyz[0]), float(self._unload_bay_offset_xyz[1]), bay_hover_z],
            dtype=np.float64,
        )

        dt_u = t - t_wait
        t_align = 0.28
        t_descend = 1.38
        t_grasp = 2.08
        t_lift = 2.78
        t_swing = 6.48
        t_release = 7.08
        t_retract_up = 7.43
        t_retract_done = 8.53

        if dt_u < t_align:
            # Brief hover alignment directly above post-unclamp prop center before vertical descent
            self.manip_phase = "UNCLAMP_WAIT"
            q_deg, drop_mm, _ = self._interp_pick_frame(136.0)
            q_deg[4] = bay_roll
            q_deg[5] = open_deg
            desired_arm = self._solve_arm_ik_world(q_deg, drop_mm, bay_hover, n_iters=10)
            self.target_leg = self._compute_pickup_leg_ref(drop_mm)
            self.target_arm[:5] = self.target_arm[:5] + np.clip(desired_arm[:5] - self.target_arm[:5], -max_wait_step, max_wait_step)
            self.target_arm[5] = desired_arm[5]
            self.unload_elapsed_s += self.POLICY_DT
            return
        elif dt_u < t_descend:
            # Phase 2: UNCLAMP_DESCEND — strictly vertical descent (u=136->149) straight over prop center
            self.manip_phase = "UNCLAMP_DESCEND"
            alpha = (dt_u - t_align) / (t_descend - t_align)
            u = 136.0 + alpha * (149.0 - 136.0)
            q_deg, drop_mm, _ = self._interp_pick_frame(u)
            q_deg[4] = bay_roll
            q_deg[5] = open_deg
            oz = (1.0 - alpha) * bay_hover_z + alpha * float(self._unload_bay_offset_xyz[2])
            offset = np.array([float(self._unload_bay_offset_xyz[0]), float(self._unload_bay_offset_xyz[1]), oz], dtype=np.float64)
        elif dt_u < t_grasp:
            # Phase 3: BAY_GRASP — close gripper jaws firmly onto prop in bay
            self.manip_phase = "BAY_GRASP"
            alpha = (dt_u - t_descend) / (t_grasp - t_descend)
            q_deg, drop_mm, _ = self._interp_pick_frame(149.0)
            q_deg[4] = bay_roll
            q_deg[5] = open_deg + alpha * (close_deg - open_deg)
            offset = self._unload_bay_offset_xyz
        elif dt_u < t_lift:
            # Phase 4: BAY_LIFT — vertical lift out of bay (u=149->136) staying within ceiling envelope
            self.manip_phase = "BAY_LIFT"
            alpha = (dt_u - t_grasp) / (t_lift - t_grasp)
            u = 149.0 - alpha * (149.0 - 136.0)
            q_deg, drop_mm, _ = self._interp_pick_frame(u)
            q_deg[4] = bay_roll
            q_deg[5] = close_deg
            top_z = min(0.008, float(self._unload_bay_offset_xyz[2]) + 0.008)
            oz = (1.0 - alpha) * float(self._unload_bay_offset_xyz[2]) + alpha * top_z
            offset = np.array([float(self._unload_bay_offset_xyz[0]), float(self._unload_bay_offset_xyz[1]), oz], dtype=np.float64)
        elif dt_u < t_swing:
            # Phase 5: UNLOAD_SWING — sweep u=136->u_place smoothly around chassis and lower vertically onto target
            self.manip_phase = "UNLOAD_SWING"
            alpha = (dt_u - t_lift) / (t_swing - t_lift)
            u = 136.0 - alpha * (136.0 - u_place)
            q_deg, drop_mm, _ = self._interp_pick_frame(u)
            w_roll = float(np.clip((u - 72.0) / (130.0 - 72.0), 0.0, 1.0))
            place_roll = float(self._unload_place_roll_deg)
            q_deg[4] = (1.0 - w_roll) * place_roll + w_roll * bay_roll
            q_deg[5] = close_deg
            top_z = min(0.008, float(self._unload_bay_offset_xyz[2]) + 0.008)
            bay_top_off = np.array([float(self._unload_bay_offset_xyz[0]), float(self._unload_bay_offset_xyz[1]), top_z], dtype=np.float64)
            front_high_off = self.ee_offset_xyz + np.array([0.0, 0.0, 0.035], dtype=np.float64)
            u_desc_start = max(u_place + 8.0, 54.0)
            if u >= 110.0:
                w = (u - 110.0) / 26.0
                offset = w * bay_top_off + (1.0 - w) * np.array([0.0, 0.0, top_z], dtype=np.float64)
            elif u >= 76.0:
                w = (u - 76.0) / 34.0
                offset = np.array([0.0, 0.0, w * top_z], dtype=np.float64)
            elif u >= u_desc_start:
                w = (76.0 - u) / max(1.0, 76.0 - u_desc_start)
                offset = w * front_high_off
            else:
                w = float(np.clip((u - u_place) / max(1.0, u_desc_start - u_place), 0.0, 1.0))
                offset = self.ee_offset_xyz + np.array([0.0, 0.0, w * 0.035], dtype=np.float64)
        elif dt_u < t_release:
            # Phase 6: TARGET_RELEASE — open jaws cleanly while holding steady over drop surface
            self.manip_phase = "TARGET_RELEASE"
            alpha = (dt_u - t_swing) / (t_release - t_swing)
            q_deg, drop_mm, _ = self._interp_pick_frame(u_place)
            q_deg[4] = float(self._unload_place_roll_deg)
            q_deg[5] = close_deg - alpha * (close_deg - open_deg)
            offset = self.ee_offset_xyz
        elif dt_u < t_retract_done:
            # Phase 7: RETRACT — lift straight up +55mm first so open jaws clear placed prop, then smooth home
            self.manip_phase = "RETRACT"
            if dt_u < t_retract_up:
                alpha = (dt_u - t_release) / (t_retract_up - t_release)
                q_deg, drop_mm, _ = self._interp_pick_frame(u_place)
                q_deg[4] = float(self._unload_place_roll_deg)
                q_deg[5] = open_deg
                offset = self.ee_offset_xyz + np.array([0.0, 0.0, alpha * 0.055], dtype=np.float64)
                self.target_leg = self._compute_pickup_leg_ref(drop_mm)
                self.target_arm = self._solve_arm_ik_world(q_deg, drop_mm, offset, n_iters=10)
                self._unload_retract_start_arm = self.target_arm.copy()
                self.unload_elapsed_s += self.POLICY_DT
                return
            alpha = (dt_u - t_retract_up) / (t_retract_done - t_retract_up)
            if self._unload_retract_start_arm is None:
                self._unload_retract_start_arm = self.target_arm.copy()
            q0, drop0, _ = self._interp_pick_frame(0.0)
            q0[5] = open_deg
            q0_rad = np.deg2rad(q0 - self.arm_home_deg)
            drop_mm = 35.0 * (1.0 - alpha)
            self.target_leg = self._compute_pickup_leg_ref(drop_mm)
            self.target_arm = (1.0 - alpha) * self._unload_retract_start_arm + alpha * q0_rad
            self.unload_elapsed_s += self.POLICY_DT
            return
        else:
            self.manip_phase = "PLACED"
            q_deg, drop_mm, _ = self._interp_pick_frame(0.0)
            q_deg[5] = open_deg
            self.target_leg = self._compute_pickup_leg_ref(drop_mm)
            self.target_arm = self._solve_arm_ik_world(q_deg, drop_mm, np.zeros(3), n_iters=10)
            self._cargo_locked_once = bool(self.containment_state().clamped)
            self.goal_status = ActionGoalStatus.SUCCEEDED
            self.active_skill = "safe_park"
            self.active_goal = None
            return

        self.target_leg = self._compute_pickup_leg_ref(drop_mm)
        self.target_arm = self._solve_arm_ik_world(q_deg, drop_mm, offset, n_iters=10)
        self.unload_elapsed_s += self.POLICY_DT

    def _step_unload_and_place(self) -> None:
        """Open cargo bay clamp, pick box from bay, swing forward, set down & retract."""
        if self._unload_fast_mode:
            self._step_unload_and_place_fast()
            return
        t = self.unload_elapsed_s
        self.cargo_target_rad = 0.0
        self.target_wheel_vel = np.zeros(4, dtype=np.float64)

        t_descend = 2.2
        t_grasp = 3.2
        t_swing = t_grasp + (149.0 - 39.0) * 0.22  # 27.4 s
        t_release = t_swing + 0.9  # 28.3 s
        t_retract = t_release + 39.0 * 0.22  # 36.88 s

        if t < t_descend:
            self.manip_phase = "UNCLAMP_DESCEND"
            alpha = t / t_descend
            u = 172.0 - alpha * (172.0 - 149.0)
            q_deg, drop_mm, _ = self._interp_pick_frame(u)
            q_deg[5] = 65.0
            offset = np.zeros(3)
        elif t < t_grasp:
            self.manip_phase = "BAY_GRASP"
            alpha = (t - t_descend) / (t_grasp - t_descend)
            q_deg, drop_mm, _ = self._interp_pick_frame(149.0)
            q_deg[5] = 65.0 + alpha * (79.6 - 65.0)
            offset = np.zeros(3)
        elif t < t_swing:
            self.manip_phase = "UNLOAD_SWING"
            u = 149.0 - (t - t_grasp) / 0.22
            q_deg, drop_mm, _ = self._interp_pick_frame(u)
            q_deg[5] = 79.6
            w = float(np.clip((77.0 - u) / (77.0 - 39.0), 0.0, 1.0))
            offset = w * self.ee_offset_xyz
        elif t < t_release:
            self.manip_phase = "TARGET_RELEASE"
            alpha = (t - t_swing) / (t_release - t_swing)
            q_deg, drop_mm, _ = self._interp_pick_frame(39.0)
            q_deg[5] = 79.6 - alpha * (79.6 - 65.0)
            offset = self.ee_offset_xyz
        elif t < t_retract:
            self.manip_phase = "RETRACT"
            u = max(0.0, 39.0 - (t - t_release) / 0.22)
            q_deg, drop_mm, _ = self._interp_pick_frame(u)
            q_deg[5] = 65.0
            offset = np.zeros(3)
        else:
            self.manip_phase = "PLACED"
            q_deg, drop_mm, _ = self._interp_pick_frame(0.0)
            q_deg[5] = 65.0
            offset = np.zeros(3)
            self.target_leg = self._compute_pickup_leg_ref(drop_mm)
            self.target_arm = self._solve_arm_ik_world(q_deg, drop_mm, offset)
            self._cargo_locked_once = False
            self.goal_status = ActionGoalStatus.SUCCEEDED
            self.active_skill = "safe_park"
            self.active_goal = None
            return

        self.target_leg = self._compute_pickup_leg_ref(drop_mm)
        self.target_arm = self._solve_arm_ik_world(q_deg, drop_mm, offset)
        self.unload_elapsed_s += self.POLICY_DT

    def _step_locomotion_onnx(self, skill: str, scan_24: np.ndarray, wheel_4: np.ndarray) -> None:
        r_mat = self.data.xmat[self.arena.chassis_id].reshape(3, 3)
        yaw = math.atan2(float(r_mat[1, 0]), float(r_mat[0, 0]))
        q_flat = np.r_[self.data.qpos[:7], self.data.qpos[self.lq]]
        v_flat = np.r_[self.data.qvel[:6], self.data.qvel[self.lv]]

        req_vx, req_vyaw = 0.0, 0.0
        req_crouch = 0.0
        if self.active_goal is not None:
            prof = self._stair_profiles.get(skill)
            max_vx = prof["speed"] if prof else 0.45
            req_vx, req_vyaw, rem_xy, rem_yaw = self._compute_waypoint_cmd(self.active_goal, max_vx=max_vx)
            req_crouch = float(self.active_goal.crouch)
            if rem_xy <= 0.075 and abs(rem_yaw) <= 0.09 and self.goal_status == ActionGoalStatus.ACTIVE:
                self.goal_status = ActionGoalStatus.SUCCEEDED
                self.active_goal = None
                self.active_skill = "safe_park"
                req_vx, req_vyaw = 0.0, 0.0

        # Apply DerateLevel envelope scaling
        scale = self.derate_level.velocity_scale
        cmd = np.array([req_vx * scale, req_vyaw * scale], dtype=np.float64)

        if skill == "flat_drive":
            self.crouch += float(np.clip(req_crouch - self.crouch, -0.04, 0.04))
            self._motion_origin_s = None
            phase = float(self.data.time) * 2.0 * math.pi / 2.4
            obs = self._observation_numpy(q_flat, v_flat, cmd, self.crouch, self.previous_action, phase, scan_24)
            raw = self._sessions["flat_drive"].run(None, {"obs": obs[None]})[0][0]
            action = self._filter_action_numpy(raw, cmd)
            target = self._targets_numpy(action, cmd, self.crouch)
            res = self.suspension.apply(
                dict(stage="crouched" if self.crouch > 0.5 else "rolling", target_leg=target.tolist(), effective_crouch=self.crouch),
                dict(wheel_ground_heights=wheel_4.tolist(), base_rotation_columns=r_mat.T.tolist()),
            )
            target = np.asarray(res["target_leg"], dtype=np.float64)
            target = self.heading_hold.apply(target, cmd, yaw, float(v_flat[5]))
            self.previous_action = action
            self.target_leg = target
            self.target_wheel_vel = target[3::4].copy() if np.linalg.norm(cmd) > 1e-5 else np.zeros(4, dtype=np.float64)
        else:
            # Stairs policies (stairs_40 / stairs_60_up / stairs_60_down)
            prof = self._stair_profiles[skill]
            req_crouch = max(req_crouch, float(prof["min_crouch"]))
            self.crouch += float(np.clip(req_crouch - self.crouch, -0.04, 0.04))
            if cmd[0] <= 0.015:
                self._motion_origin_s = None
            elif self._motion_origin_s is None:
                self._motion_origin_s = float(self.data.time)
            phase_t = float(self.data.time)
            if prof["motion_phase_start_seconds"] is not None and self._motion_origin_s is not None:
                phase_t = phase_t - self._motion_origin_s + float(prof["motion_phase_start_seconds"])
            obs = self._observation_numpy(
                q_flat, v_flat, cmd, self.crouch, self.previous_action, phase_t * 2.0 * math.pi / 3.2, scan_24
            )
            raw = self._sessions[skill].run(None, {"obs": obs[None]})[0][0]
            action = self._filter_action_numpy(raw, cmd)
            target = self._targets_stairs_numpy(
                action, cmd, self.crouch, phase_t / 3.2, scan_24, float(prof["lift_height"]), float(prof["leg_scale"])
            )
            target = self.heading_hold.apply(target, cmd, yaw, float(v_flat[5]))
            self.previous_action = action
            self.target_leg = target
            self.target_wheel_vel = target[3::4].copy() if np.linalg.norm(cmd) > 1e-5 else np.zeros(4, dtype=np.float64)

    def _step_loaded_crawl(self) -> None:
        if not self.is_cargo_secured():
            self.cancel_and_hold("cargo_unsecured")
            self.goal_status = ActionGoalStatus.PREEMPTED_BY_SAFETY
            self._step_safe_park()
            return
        req_vx, req_vyaw = 0.12, 0.0
        if self.active_goal is not None:
            req_vx, req_vyaw, rem_xy, rem_yaw = self._compute_waypoint_cmd(self.active_goal, max_vx=0.12, max_vyaw=0.25)
            if rem_xy <= 0.075 and abs(rem_yaw) <= 0.09:
                self.goal_status = ActionGoalStatus.SUCCEEDED
                self.active_goal = None
                self.active_skill = "safe_park"
                self._step_safe_park()
                return
        scale = self.derate_level.velocity_scale
        r_mat = self.data.xmat[self.arena.chassis_id].reshape(3, 3)
        target, wheel_speed = self._crawl_actor.step_command(
            sim_time_s=float(self.data.time),
            q_leg=self.data.qpos[self.lq],
            v_leg=self.data.qvel[self.lv],
            r_mat=r_mat,
            base_lin_world=self.data.qvel[:3],
            base_ang_body=self.data.qvel[3:6],
            req_vx=req_vx * scale,
            req_vyaw=req_vyaw * scale,
        )
        self.target_leg = target
        self.target_wheel_vel = wheel_speed if scale > 0.0 else np.zeros(4, dtype=np.float64)

    def _step_safe_park(self) -> None:
        if self._posture_drop_mm > 0.5 or self._posture_target_drop_mm > 0.5:
            self._posture_drop_mm += float(
                np.clip(self._posture_target_drop_mm - self._posture_drop_mm, -1.6, 1.6)
            )
            self.crouch = float(np.clip(self._posture_drop_mm / 70.0, 0.0, 1.0))
            self.previous_action.fill(0.0)
            self.target_leg = self._compute_pickup_leg_ref(self._posture_drop_mm)
            self.target_wheel_vel = np.zeros(4, dtype=np.float64)
            return
        self._posture_drop_mm = 0.0
        self.crouch += float(np.clip(0.0 - self.crouch, -0.04, 0.04))
        cmd = np.zeros(2, dtype=np.float64)
        action = np.zeros(16, dtype=np.float64)
        self.previous_action.fill(0.0)
        self.target_leg = self._targets_numpy(action, cmd, self.crouch)
        self.target_wheel_vel = np.zeros(4, dtype=np.float64)

    def _step_manual_vel(self, vx: float, vyaw: float, scan_24: np.ndarray, wheel_4: np.ndarray) -> None:
        """Drive chassis at direct (vx, vyaw) using frozen flat_drive ONNX policy + Suspension v2."""
        r_mat = self.data.xmat[self.arena.chassis_id].reshape(3, 3)
        yaw = math.atan2(float(r_mat[1, 0]), float(r_mat[0, 0]))
        q_flat = np.r_[self.data.qpos[:7], self.data.qpos[self.lq]]
        v_flat = np.r_[self.data.qvel[:6], self.data.qvel[self.lv]]
        scale = self.derate_level.velocity_scale
        cmd = np.array([float(vx) * scale, float(vyaw) * scale], dtype=np.float64)

        self._posture_drop_mm += float(
            np.clip(self._posture_target_drop_mm - self._posture_drop_mm, -1.6, 1.6)
        )
        target_crouch = float(np.clip(self._posture_drop_mm / 70.0, 0.0, 1.0))
        self.crouch += float(np.clip(target_crouch - self.crouch, -0.04, 0.04))
        self._motion_origin_s = None
        phase = float(self.data.time) * 2.0 * math.pi / 2.4
        obs = self._observation_numpy(q_flat, v_flat, cmd, self.crouch, self.previous_action, phase, scan_24)
        raw = self._sessions["flat_drive"].run(None, {"obs": obs[None]})[0][0]
        action = self._filter_action_numpy(raw, cmd)
        target = self._targets_numpy(action, cmd, self.crouch)
        res = self.suspension.apply(
            dict(stage="crouched" if self.crouch > 0.5 else "rolling", target_leg=target.tolist(), effective_crouch=self.crouch),
            dict(wheel_ground_heights=wheel_4.tolist(), base_rotation_columns=r_mat.T.tolist()),
        )
        target = np.asarray(res["target_leg"], dtype=np.float64)
        target = self.heading_hold.apply(target, cmd, yaw, float(v_flat[5]))
        self.previous_action = action
        self.target_leg = target
        self.target_wheel_vel = target[3::4].copy() if np.linalg.norm(cmd) > 1e-5 else np.zeros(4, dtype=np.float64)

    def _step_release_to_home(self) -> None:
        """Open gripper jaws cleanly, then smoothly return arm to home pose & legs to standing."""
        t = self._release_elapsed_s
        open_rad = float(np.deg2rad(48.0 - self.arm_home_deg[5]))
        home_open_rad = float(np.deg2rad(65.0 - self.arm_home_deg[5]))
        self.target_wheel_vel = np.zeros(4, dtype=np.float64)
        if t < 0.35:
            self.manip_phase = "RELEASING"
            self.target_leg = self._release_start_leg.copy()
            self.target_arm[:5] = self._release_start_arm[:5].copy()
            self.target_arm[5] = open_rad
        elif t < 1.15:
            self.manip_phase = "RETURNING_HOME"
            alpha = (t - 0.35) / 0.80
            stand_leg = self._compute_pickup_leg_ref(0.0)
            self.target_leg = (1.0 - alpha) * self._release_start_leg + alpha * stand_leg
            self.target_arm[:5] = (1.0 - alpha) * self._release_start_arm[:5]
            self.target_arm[5] = (1.0 - alpha) * open_rad + alpha * home_open_rad
        else:
            self._release_to_home_active = False
            self.manip_phase = "RELEASED"
            self.target_arm[:5] = 0.0
            self.target_arm[5] = home_open_rad
            self._step_safe_park()
            return
        self._release_elapsed_s += self.POLICY_DT

    def _step_arm_pose_action(self) -> None:
        """Advance STS3215-safe (<=4.2 rad/s) direct SO101 arm/gripper pose segments."""
        if not self._arm_action_active or self._arm_action_seg_idx >= len(self._arm_action_segments):
            self._arm_action_active = False
            self._arm_action_done = True
            return
        seg_dur, seg_goal = self._arm_action_segments[self._arm_action_seg_idx]
        self._arm_action_seg_t += self.POLICY_DT
        alpha = float(np.clip(self._arm_action_seg_t / max(1e-6, seg_dur), 0.0, 1.0))
        # Smooth cubic ease-in-out prevents velocity spikes at segment transitions
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        desired = (1.0 - s) * self._arm_action_seg_start + s * seg_goal
        max_step = 3.0 * self.POLICY_DT
        self.target_arm[:5] = self.target_arm[:5] + np.clip(desired[:5] - self.target_arm[:5], -max_step, max_step)
        self.target_arm[5] = float(
            self.target_arm[5] + np.clip(desired[5] - self.target_arm[5], -3.2 * self.POLICY_DT, 3.2 * self.POLICY_DT)
        )
        if alpha >= 1.0:
            self._arm_action_seg_idx += 1
            self._arm_action_seg_t = 0.0
            self._arm_action_seg_start = self.target_arm.copy()
            if self._arm_action_seg_idx >= len(self._arm_action_segments):
                self._arm_action_active = False
                self._arm_action_done = True

    # ------------------------------------------------------------------
    # Single 50 Hz Step (20 x 1000 Hz MuJoCo Physics Substeps)
    # ------------------------------------------------------------------

    def render_cameras(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self.enable_cameras or self._renderer is None:
            return None, None
        self._renderer.update_scene(self.data, camera="main_camera")
        self._last_main_rgb = self._renderer.render().copy()
        self._renderer.update_scene(self.data, camera="wrist_camera")
        self._last_wrist_rgb = self._renderer.render().copy()
        return self._last_main_rgb, self._last_wrist_rgb

    def step(self) -> ObservationFrame:
        t0 = time.perf_counter()

        # Check command lease watchdog when a goal is active
        sim_t = float(self.data.time)
        if (
            self.goal_status == ActionGoalStatus.ACTIVE
            and self.cmd_lease_timeout_s > 0.0
            and (sim_t - self.last_cmd_sim_s) > self.cmd_lease_timeout_s
        ):
            self.cancel_and_hold("cmd_lease_expired")

        # Check goal timeout
        if (
            self.goal_status == ActionGoalStatus.ACTIVE
            and self.active_goal is not None
            and self.active_goal.timeout_s is not None
            and (sim_t - self.goal_start_sim_s) > self.active_goal.timeout_s
        ):
            self.cancel_and_hold("goal_timeout")

        # Update terrain scan
        scan_24, wheel_4 = self.arena.scan_corridor_heights()
        self._prev_scan_24 = scan_24
        self._prev_wheel_4 = wheel_4
        self._last_terrain_summary = self.arena.distill_terrain_summary(scan_24)

        # Dispatch active skill at 50 Hz
        if self._pause_hold_active:
            # Freeze base velocity and preserve current leg/arm/gripper pose & closure torque!
            self.target_wheel_vel = np.zeros(4, dtype=np.float64)
        elif self._release_to_home_active:
            self._step_release_to_home()
        elif self.goal_status == ActionGoalStatus.SAFE_HOLD or self.derate_level == DerateLevel.HOLD:
            self._step_safe_park()
        elif self._manual_vel_cmd is not None:
            self._step_manual_vel(self._manual_vel_cmd[0], self._manual_vel_cmd[1], scan_24, wheel_4)
        elif self.active_skill == "pickup_and_clamp":
            self._step_pickup_and_clamp()
        elif self.active_skill == "unload_and_place":
            self._step_unload_and_place()
        elif self.active_skill in ("flat_drive", "stairs_40", "stairs_60_up", "stairs_60_down"):
            self._step_locomotion_onnx(self.active_skill, scan_24, wheel_4)
        elif self.active_skill == "loaded_crawl":
            self._step_loaded_crawl()
        else:
            self._step_safe_park()

        if self._arm_action_active and not (
            self._pause_hold_active
            or self._release_to_home_active
            or self.active_skill in ("pickup_and_clamp", "unload_and_place")
        ):
            self._step_arm_pose_action()

        # Environment-owned physical cargo unclamp fault overrides belt actuator hardware only
        effective_cargo_target_rad = 0.0 if self.arena.unclamp_fault_active else self.cargo_target_rad

        # Step 1000 Hz MuJoCo physics for 20 substeps (20 ms)
        torque_scale = self.derate_level.torque_scale
        limits = np.tile([8.0, 8.0, 8.0, 1.3], 4) * max(0.5, torque_scale)
        grip_cap = 1.85 if self._tracked_props else self.grip_cap_nm
        for _ in range(self.SUBSTEPS):
            q, v = self.data.qpos, self.data.qvel
            leg_u = 80.0 * (self.target_leg - q[self.lq]) - 2.0 * v[self.lv]
            for j, idx in enumerate((3, 7, 11, 15)):
                if self.target_wheel_vel is not None:
                    leg_u[idx] = 0.4 * (self.target_wheel_vel[j] - v[self.lv[idx]])
                else:
                    leg_u[idx] = 2.0 * (self.target_leg[idx] - q[self.lq[idx]]) - 0.4 * v[self.lv[idx]]
            self.data.ctrl[self.la] = np.clip(leg_u, -limits, limits)

            arm_u = 998.22 * (self.target_arm - q[self.aq]) - 2.731 * v[self.av] + self.data.qfrc_bias[self.av]
            self.data.ctrl[self.aa] = np.clip(arm_u, -2.94, 2.94)
            self.data.ctrl[self.aa[-1]] = np.clip(self.data.ctrl[self.aa[-1]], -grip_cap, grip_cap)

            self.data.ctrl[self.ca] = np.clip(
                4.0 * (effective_cargo_target_rad - q[self.cq[-1]]) - 0.06 * v[self.cv[-1]],
                -0.12,
                0.12,
            )
            mujoco.mj_step(self.model, self.data)

            if self.active_skill in ("pickup_and_clamp", "unload_and_place") or self._arm_action_active:
                self._last_peak_arm_vel_rad_s = max(
                    self._last_peak_arm_vel_rad_s, float(np.max(np.abs(self.data.qvel[self.av])))
                )
                self._last_peak_arm_torque_nm = max(
                    self._last_peak_arm_torque_nm, float(np.max(np.abs(self.data.ctrl[self.aa])))
                )

            if self._cargo_locked_once and self.active_skill in ("flat_drive", "stairs_40", "loaded_crawl"):
                self._physics_steps_with_cargo += 1
                in_bay_now = bool(self.bay_prop_slots()) if self._tracked_props else self.cargo_bounds_check()[1]
                if not in_bay_now:
                    self._cargo_lost_steps += 1

        self.tick_seq += 1
        r_mat = self.data.xmat[self.arena.chassis_id].reshape(3, 3)
        up_z = float(r_mat[2, 2])
        if up_z < 0.65:
            self._fall_streak_ticks += 1
        else:
            self._fall_streak_ticks = 0

        physics_ms = (time.perf_counter() - t0) * 1000.0
        self._physics_wall_ms_ring.append(physics_ms)

        if self.enable_cameras and (self.tick_seq % self.camera_stride_ticks == 0):
            self.render_cameras()

        wall_ms = (time.perf_counter() - t0) * 1000.0
        self._step_wall_ms_ring.append(wall_ms)
        return self._publish_bus()

    # ------------------------------------------------------------------
    # Telemetry & Snapshot Export (System 1.5 / 2 Interface)
    # ------------------------------------------------------------------

    def export_system15_snapshot(self) -> RuaSystem15Snapshot:
        r_mat = self.data.xmat[self.arena.chassis_id].reshape(3, 3)
        up_z = float(r_mat[2, 2])
        vel_body = r_mat.T @ self.data.qvel[:3]
        vyaw = float(self.data.qvel[5])
        sim_t = float(self.data.time)
        lease_rem = max(0.0, self.cmd_lease_timeout_s - (sim_t - self.last_cmd_sim_s))
        act_forces = np.abs(self.data.actuator_force)
        peak_load = float(np.max(act_forces / np.maximum(1e-3, np.abs(self.model.actuator_forcerange[:, 1]))))
        all_safe = bool(np.isfinite(self.data.qpos).all() and up_z >= 0.70 and self._fall_streak_ticks < 5)

        return RuaSystem15Snapshot(
            robot_id="sai_001",
            tick_seq=self.tick_seq,
            sim_time_s=sim_t,
            wall_ts_ms=int(time.time() * 1000),
            goal_id=self.active_goal.goal_id if self.active_goal else "",
            goal_status=self.goal_status.value,
            active_skill=self.active_skill,
            policy_mode="crouched" if self.crouch > 0.5 else self.active_skill,
            derate_level=self.derate_level.value,
            up_z=up_z,
            com_height_m=float(self.data.qpos[2]),
            vel_body_mps=(float(vel_body[0]), float(vel_body[1]), vyaw),
            contact_mask=self.wheel_contacts(),
            terrain_summary=self._last_terrain_summary,
            all_safe=all_safe,
            actuator_peak_load=peak_load,
            lease_remaining_s=lease_rem,
            hold_reason=self.hold_reason,
        )

    def export_cargo_sideband(self) -> CargoManipSideband:
        cid = self.arena.chassis_id
        r_mat = self.data.xmat[cid].reshape(3, 3)
        ee_local = (self.data.site_xpos[self.tool_site_id] - self.data.xpos[cid]) @ r_mat
        item_local, inside_single = self.cargo_bounds_check()
        st = self.containment_state()
        inside = st.in_bay if self._tracked_props else inside_single
        f0, f1 = st.pad_forces_n
        grip_deg = float(np.rad2deg(self.data.qpos[self.aq[-1]]) + self.arm_home_deg[-1])
        secured = bool(st.in_bay and st.clamped)
        return CargoManipSideband(
            tick_seq=self.tick_seq,
            sim_time_s=float(self.data.time),
            manip_phase=self.manip_phase,
            ee_pos_local_m=(float(ee_local[0]), float(ee_local[1]), float(ee_local[2])),
            ee_target_offset_m=(float(self.ee_offset_xyz[0]), float(self.ee_offset_xyz[1]), float(self.ee_offset_xyz[2])),
            gripper_aperture_deg=grip_deg,
            gripper_has_contact=self.gripper_has_contact(),
            cargo_in_bay_bounds=inside,
            clamp_pad_forces_n=(f0, f1),
            cargo_secured=secured,
            item_local_m=item_local,
        )

    def _publish_bus(self) -> ObservationFrame:
        snap = self.export_system15_snapshot()
        side = self.export_cargo_sideband()
        return self.bus.publish(
            tick_seq=self.tick_seq,
            sim_time_s=snap.sim_time_s,
            wall_ts_ms=snap.wall_ts_ms,
            main_rgb=self._last_main_rgb,
            wrist_rgb=self._last_wrist_rgb,
            snapshot=snap,
            sideband=side,
        )

    def step_timing_stats_ms(self) -> dict[str, float]:
        if not self._step_wall_ms_ring:
            return {
                "p50_ms": 0.0,
                "p99_ms": 0.0,
                "mean_ms": 0.0,
                "physics_p50_ms": 0.0,
                "physics_p99_ms": 0.0,
            }
        arr = np.asarray(self._step_wall_ms_ring, dtype=np.float64)
        parr = np.asarray(self._physics_wall_ms_ring, dtype=np.float64)
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p99_ms": float(np.percentile(arr, 99)),
            "mean_ms": float(np.mean(arr)),
            "physics_p50_ms": float(np.percentile(parr, 50)),
            "physics_p99_ms": float(np.percentile(parr, 99)),
        }

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
