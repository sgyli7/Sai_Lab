"""Bidirectional Lossless Bridge between ``rua-core-v1`` and Goose V3 Runtime Protocol.

Allows System 1.5 and System 2 modules built inside ``experiments/rua_infra/`` to
plug cleanly into ``experiments/goose_v03_ppo/v3/runtime/`` once Goose V3 skills
graduate certification, without altering any Goose V3 files.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..core.protocol import (
    ActionGoal,
    CargoManipSideband,
    CharacterCapabilityManifest,
    ContainmentState,
    DerateLevel,
    RuaSystem15Snapshot,
)


def goose_sys15_to_rua_snapshot(state: Mapping[str, Any]) -> RuaSystem15Snapshot:
    """Convert Goose V3 ``goose-v3-sys15-v1`` (23+4 keys) into ``RuaSystem15Snapshot``."""
    vel = state.get("vel_body_mps", [0.0, 0.0, 0.0])
    fc = state.get("foot_contact", [False, False])
    ts = state.get("terrain_summary", {})
    return RuaSystem15Snapshot(
        robot_id="goose_v3",
        tick_seq=int(state.get("tick_seq", 0)),
        sim_time_s=float(state.get("sim_time_s", 0.0)),
        wall_ts_ms=int(state.get("wall_ts_ms", 0)),
        goal_id=str(state.get("goal_id") or ""),
        goal_status=str(state.get("goal_status", "IDLE")),
        active_skill=str(state.get("active_skill", "locomotion")),
        policy_mode=str(state.get("policy_mode", "stand")),
        derate_level=DerateLevel.from_any(state.get("derate_level", "NORMAL")).value,
        up_z=float(state.get("up_z", 1.0)),
        com_height_m=float(state.get("com_height_m", 0.326)),
        vel_body_mps=(float(vel[0]), float(vel[1]), float(vel[2])),
        contact_mask=tuple(bool(x) for x in fc),
        terrain_summary={
            "ahead_max_step_m": float(ts.get("ahead_max_step_m", 0.0)),
            "ahead_min_drop_m": float(ts.get("ahead_min_drop_m", 0.0)),
            "slope_deg": float(ts.get("slope_deg", 0.0)),
            "extero_valid": bool(ts.get("extero_valid", True)),
        },
        all_safe=bool(state.get("all_safe", True)),
        actuator_peak_load=float(state.get("max_thermal", 0.0)),
        lease_remaining_s=float(state.get("lease_remaining_s", 0.5)),
        hold_reason=str(state.get("hold_reason") or ""),
    )


def rua_snapshot_to_goose_sys15(
    snap: RuaSystem15Snapshot,
    *,
    hb_force_n: float = 0.0,
    max_thermal: float | None = None,
    positive_power_w: float = 0.0,
    rom_ok: bool = True,
    self_pen_ok: bool = True,
    fall_streak_ticks: int = 0,
) -> dict[str, Any]:
    """Convert ``RuaSystem15Snapshot`` back to exact 23+4 key ``goose-v3-sys15-v1`` dict."""
    fc = list(snap.contact_mask[:2])
    while len(fc) < 2:
        fc.append(False)
    return {
        "schema_version": "goose-v3-sys15-v1",
        "tick_seq": int(snap.tick_seq),
        "sim_time_s": float(snap.sim_time_s),
        "wall_ts_ms": int(snap.wall_ts_ms),
        "goal_id": snap.goal_id or None,
        "goal_status": snap.goal_status,
        "active_skill": snap.active_skill,
        "policy_mode": snap.policy_mode,
        "derate_level": snap.derate_level,
        "up_z": float(snap.up_z),
        "com_height_m": float(snap.com_height_m),
        "vel_body_mps": [float(v) for v in snap.vel_body_mps],
        "foot_contact": [bool(c) for c in fc],
        "terrain_summary": {
            "ahead_max_step_m": float(snap.terrain_summary["ahead_max_step_m"]),
            "ahead_min_drop_m": float(snap.terrain_summary["ahead_min_drop_m"]),
            "slope_deg": float(snap.terrain_summary["slope_deg"]),
            "extero_valid": bool(snap.terrain_summary["extero_valid"]),
        },
        "all_safe": bool(snap.all_safe),
        "hb_force_n": float(hb_force_n),
        "max_thermal": float(snap.actuator_peak_load if max_thermal is None else max_thermal),
        "positive_power_w": float(positive_power_w),
        "rom_ok": bool(rom_ok),
        "self_pen_ok": bool(self_pen_ok),
        "fall_streak_ticks": int(fall_streak_ticks),
        "lease_remaining_s": float(snap.lease_remaining_s),
        "hold_reason": snap.hold_reason or None,
    }


def goose_loco_manip_to_containment(state: Mapping[str, Any]) -> ContainmentState:
    """Expose honest 4-state containment for Goose V3 (beak grasp only; no cargo bay or clamp)."""
    contact = bool(state.get("beak_pad_contact", False))
    return ContainmentState(
        grasped=contact,
        in_bay=False,
        clamped=None,
        occupied_slots=(),
        transport_ready=contact,
        pad_forces_n=(0.0, 0.0),
    )


def goose_v3_capability_manifest() -> CharacterCapabilityManifest:
    """Honest capability manifest for Goose V3 bipedal beak-grasp embodiment."""
    return CharacterCapabilityManifest(
        robot_id="goose_v3",
        skills=("standup", "locomotion", "pickup", "jump"),
        dock_standoff_range_m=(0.195, 0.295),
        max_pick_range_m=1.20,
        bay_open_gap_m=0.0,
        bay_slider_stroke_m=0.0,
        min_clamped_width_m=0.0,
        bay_slot_count=0,
        has_active_clamp=False,
    )


def goose_loco_manip_to_rua_sideband(state: Mapping[str, Any]) -> CargoManipSideband:
    """Map Goose V3 ``goose-v3-loco-manip-v1`` feedback into ``CargoManipSideband`` honestly.

    Goose V3 grasps via its beak rather than a clamped cargo bay, so beak contact NEVER
    fabricates ``cargo_in_bay_bounds=True``, ``cargo_secured=True``, or synthetic clamp pad forces.
    """
    ee = state.get("beak_ee_pos_local", [0.0, 0.0, 0.0])
    contact = bool(state.get("beak_pad_contact", False))
    raw_item = state.get("item_local_m")
    item_local = (
        (float(raw_item[0]), float(raw_item[1]), float(raw_item[2]))
        if raw_item is not None
        else (0.0, 0.0, 0.0)
    )
    phase = str(state.get("pickup_phase") or ("GRASPED" if contact else "APPROACHING"))
    return CargoManipSideband(
        tick_seq=int(state.get("tick_seq", 0)),
        sim_time_s=float(state.get("sim_time_s", 0.0)),
        manip_phase=phase,
        ee_pos_local_m=(float(ee[0]), float(ee[1]), float(ee[2])),
        ee_target_offset_m=(0.0, 0.0, 0.0),
        gripper_aperture_deg=float(state.get("beak_aperture_rad", 0.0)) * 57.2957795,
        gripper_has_contact=contact,
        cargo_in_bay_bounds=False,
        clamp_pad_forces_n=(0.0, 0.0),
        cargo_secured=False,
        item_local_m=item_local,
    )


def rua_goal_to_goose_action_goal_dict(goal: ActionGoal) -> dict[str, Any]:
    """Translate robot-agnostic ``ActionGoal`` into Goose V3 ``ActionGoal`` kwargs."""
    skill_map = {
        "flat_drive": "locomotion",
        "stairs_40": "locomotion",
        "loaded_crawl": "locomotion",
        "pickup_and_clamp": "loco_manip",
        "safe_park": "locomotion",
    }
    mapped_skill = skill_map.get(goal.skill, goal.skill)
    target_com_height = 0.326 - 0.178 * float(goal.crouch)
    return {
        "skill": mapped_skill,
        "goal_id": goal.goal_id or None,
        "dx_local": float(goal.dx_local),
        "dy_local": float(goal.dy_local),
        "dyaw_local": float(goal.dyaw_local),
        "target_com_height": float(target_com_height),
        "metadata": dict(goal.metadata),
    }


def make_goose_beak_ee_goal_dict(
    target_pos_xyz: Sequence[float],
    *,
    target_pitch_rad: float = 0.25,
    target_yaw_rad: float = 0.0,
    beak_aperture_rad: float = -0.35,
    frame: str = "world_stabilized",
) -> dict[str, Any]:
    """Build payload matching Goose V3 ``BeakEEGoal`` schema."""
    return {
        "target_pos_xyz": [float(target_pos_xyz[i]) for i in range(3)],
        "target_pitch_rad": float(target_pitch_rad),
        "target_yaw_rad": float(target_yaw_rad),
        "beak_aperture_rad": float(beak_aperture_rad),
        "frame": str(frame),
        "grip_torque_limit_nm": 1.6,
    }
