"""Wave 4 verification tests: Layer 3 unload primitive dispatch & zero-drift physical unload_and_place."""

from __future__ import annotations

import math

import numpy as np

from experiments.rua_infra.adapters import ArenaConfig, Sai001Adapter, Sai001WorkshopEnv
from experiments.rua_infra.colab.rollout_miner import seat_cargo_in_bay
from experiments.rua_infra.core import ActionGoal, ActionGoalStatus, MidbrainDecision, System2CommandPrimitive
from experiments.rua_infra.eval_closed_loop import _dispatch_primitive


def test_issue_unload_goal_primitive_and_dispatch() -> None:
    prim = System2CommandPrimitive.issue_unload_goal(
        offset_xyz_m=(0.02, -0.01, 0.0),
        rationale="Place cargo centered on target mat",
    )
    assert prim.primitive == "issue_unload_goal"
    assert prim.args["offset_xyz_m"] == [0.02, -0.01, 0.0]

    adapter = Sai001Adapter(enable_cameras=False, verify_hashes=False)
    try:
        adapter.reset()
        seat_cargo_in_bay(adapter, stow_arm=True)
        _dispatch_primitive(adapter, prim)
        assert adapter.goal_status == ActionGoalStatus.ACTIVE
        assert adapter.active_skill == "unload_and_place"
        assert np.allclose(adapter.ee_offset_xyz, [0.02, -0.01, 0.0], atol=1e-6)
    finally:
        adapter.close()


def test_unload_and_place_after_crawl_no_wheel_backspin() -> None:
    dropoff_xy = (0.74, 0.0)
    adapter = Sai001Adapter(
        arena_config=ArenaConfig(preset="flat_scan", dropoff_xy=dropoff_xy),
        enable_cameras=False,
        cmd_lease_timeout_s=5.0,
        verify_hashes=False,
    )
    try:
        adapter.reset()
        seat_cargo_in_bay(adapter, stow_arm=True)

        # Crawl ~0.50m first so wheel qpos accumulates positive rotation before unloading
        adapter.send_goal(ActionGoal(skill="loaded_crawl", goal_id="crawl_to_mat", dx_local=0.50, timeout_s=15.0))
        for _ in range(450):
            adapter.refresh_lease()
            adapter.step()
            if adapter.goal_status == ActionGoalStatus.SUCCEEDED:
                break
        assert adapter.goal_status == ActionGoalStatus.SUCCEEDED
        assert adapter.is_cargo_secured()

        adapter.cancel_goal("arrived")
        for _ in range(25):
            adapter.refresh_lease()
            adapter.step()

        rx_before, ry_before, yaw_before = adapter.arena.robot_xy_yaw()
        nom_wx = rx_before + 0.240 * math.cos(yaw_before)
        nom_wy = ry_before + 0.240 * math.sin(yaw_before)
        c0, s0 = math.cos(yaw_before), math.sin(yaw_before)
        err_wx, err_wy = dropoff_xy[0] - nom_wx, dropoff_xy[1] - nom_wy
        ee_dx = float(np.clip(c0 * err_wx + s0 * err_wy, -0.10, 0.10))
        ee_dy = float(np.clip(-s0 * err_wx + c0 * err_wy, -0.10, 0.10))

        _dispatch_primitive(
            adapter,
            System2CommandPrimitive.issue_unload_goal(
                offset_xyz_m=(ee_dx, ee_dy, 0.0),
                rationale="Set cargo onto dropoff pad",
            ),
        )
        for _ in range(2200):
            adapter.refresh_lease()
            adapter.step()
            if adapter.goal_status == ActionGoalStatus.SUCCEEDED:
                break
        assert adapter.goal_status == ActionGoalStatus.SUCCEEDED
        assert adapter.manip_phase == "PLACED"

        # Verify 2.0s settle with zero wheel backspin
        for _ in range(100):
            adapter.refresh_lease()
            adapter.step()

        rx_after, ry_after, _ = adapter.arena.robot_xy_yaw()
        assert math.hypot(rx_after - rx_before, ry_after - ry_before) <= 0.05

        item_pos = adapter.data.xpos[adapter.arena.item_body_id].copy()
        dist_to_pad = float(np.linalg.norm(item_pos[:2] - np.asarray(dropoff_xy)))
        item_speed = float(np.linalg.norm(adapter.data.qvel[adapter.arena.item_dof_adr : adapter.arena.item_dof_adr + 3]))
        up_z = float(adapter.data.xmat[adapter.arena.chassis_id].reshape(3, 3)[2, 2])

        assert dist_to_pad <= 0.12, f"Placement error too large: {dist_to_pad:.4f}m"
        assert 0.015 <= float(item_pos[2]) <= 0.045, f"Unexpected final item_z={item_pos[2]:.4f}m"
        assert item_speed < 0.05, f"Box not settled: speed={item_speed:.4f}m/s"
        assert up_z >= 0.90, f"Chassis tilted/unstable: up_z={up_z:.4f}"
    finally:
        adapter.close()


def test_persistent_unclamp_fault_never_cleared_and_pause_hold_preserves_grip() -> None:
    adapter = Sai001Adapter(
        arena_config=ArenaConfig(preset="flat"),
        enable_cameras=False,
        cmd_lease_timeout_s=5.0,
        verify_hashes=False,
    )
    try:
        # 1. Persistent unclamp fault: controller MUST NOT clear fault and MUST fail cleanly (~3.5s)
        adapter.reset()
        seat_cargo_in_bay(adapter, stow_arm=True)
        adapter.arena.inject_unclamp_fault(True)
        adapter.send_goal(ActionGoal(skill="pickup_and_clamp", goal_id="reclamp_persist", reclamp_only=True))
        assert adapter.arena.unclamp_fault_active is True
        for _ in range(250):
            adapter.refresh_lease()
            adapter.step()
            if adapter.goal_status in (ActionGoalStatus.SUCCEEDED, ActionGoalStatus.FAILED):
                break
        assert adapter.arena.unclamp_fault_active is True
        assert adapter.goal_status == ActionGoalStatus.FAILED
        assert adapter.hold_reason == "clamp_fault_persists"
        st = adapter.containment_state()
        assert st.in_bay is True and st.clamped is False and st.transport_ready is False

        # 2. Mid-lift pause_hold preserves grip without dropping, distinct from cancel_and_release
        adapter.reset()
        adapter.send_goal(ActionGoal(skill="pickup_and_clamp", goal_id="pause_vs_release"))
        for _ in range(300):
            adapter.refresh_lease()
            adapter.step()
            if adapter.manip_phase == "FRONT_CLEARANCE":
                break
        adapter.pause_hold("player_pause")
        z_min_hold = 99.0
        for _ in range(75):  # 1.5 s hold
            adapter.step()
            z_min_hold = min(z_min_hold, float(adapter.data.xpos[adapter.arena.item_body_id][2]))
        assert z_min_hold > 0.08
        assert adapter.containment_state().grasped is True

        adapter.cancel_and_release("player_cancel")
        for _ in range(75):
            adapter.step()
        assert float(adapter.data.xpos[adapter.arena.item_body_id][2]) < 0.04
        assert adapter.containment_state().grasped is False
    finally:
        adapter.close()


def test_workshop_env_obs_modes_los_epoch_and_30mm_clamp_gap() -> None:
    env = Sai001WorkshopEnv(
        include_thin_rod=True,
        enable_cameras=True,
        camera_size=(128, 128),
        camera_stride_ticks=5,
    )
    try:
        obs = env.reset()
        assert obs["obs_mode"] == "engine_assisted"
        assert {e.affordance.entity_id for e in obs["entities"]} >= {
            "Bottle6g",
            "Bottle8g",
            "Ball10g",
            "Ball15g",
            "Bin12g",
            "Bin10g",
            "ThinRod18mm",
        }
        assert all(e.visible for e in obs["entities"])

        # Spawn obstacle wall -> mj_ray LOS blocks visibility & hides world pos
        env.spawn_obstacle((0.40, 0.08), (0.10, 0.30, 0.40))
        obs_occ = env.observe("engine_assisted")
        b6_occ = next(e for e in obs_occ["entities"] if e.affordance.entity_id == "Bottle6g")
        assert b6_occ.visible is False
        assert b6_occ.pos_world_m is None
        assert "workshop_obs" in b6_occ.occluded_by
        env.clear_obstacles()

        # Onboard-only mode disables ground-truth prop lookup & flags lower-level privileged terrain
        obs_ob = env.observe("onboard_only")
        assert obs_ob["obs_mode"] == "onboard_only"
        assert obs_ob["lower_level_privileged_terrain"] is True
        assert obs_ob["main_rgb"] is not None and obs_ob["main_depth_m"] is not None
        assert all(e.affordance.entity_id not in ("Bottle6g", "Ball10g") for e in obs_ob["entities"])

        # Epoch & expiry enforcement
        ep = env.bump_task_epoch("unit_test")
        stale = MidbrainDecision(
            task_epoch=ep - 1,
            cmd_seq=1,
            decision_source="test",
            obs_mode="engine_assisted",
            action="PAUSE_HOLD",
            selected_candidate_id=None,
            skill="pause_hold",
        )
        assert env.accept_command(stale) == (False, "stale_epoch_dropped")
        expired = MidbrainDecision(
            task_epoch=ep,
            cmd_seq=2,
            decision_source="test",
            obs_mode="engine_assisted",
            action="PAUSE_HOLD",
            selected_candidate_id=None,
            skill="pause_hold",
            expires_wall_ms=1000,
        )
        assert env.accept_command(expired) == (False, "expired_command")

        # ThinRod18mm (< 30mm minimum closed clamp gap) cannot physically achieve clamped=True
        env.pre_fill_bay(["ThinRod18mm"])
        env.adapter.cargo_target_rad = env.adapter.bay_slider_stroke_m / env.adapter.cargo_ratio
        for _ in range(60):
            obs = env.step()
        assert obs["containment"].in_bay is True
        assert obs["containment"].clamped is False
        assert obs["containment"].transport_ready is False
    finally:
        env.close()


def test_workshop_dual_slot_unload_floor_and_yellow_surface() -> None:
    """Verify 100% contact-only dual-slot UNLOAD_ENTITY to floor and to Bin10g yellow top."""
    env = Sai001WorkshopEnv(include_thin_rod=False, enable_cameras=False)
    try:
        # 1. Dual-slot pre-fill ["Ball10g", "Ball15g"] -> unload Ball10g onto front floor
        env.reset()
        env.pre_fill_bay(["Ball10g", "Ball15g"])
        ep = env.bump_task_epoch("test_unload_floor")
        ok, msg = env.accept_command(
            MidbrainDecision(
                task_epoch=ep,
                cmd_seq=1,
                decision_source="wave4_test",
                obs_mode="engine_assisted",
                action="UNLOAD_ENTITY",
                selected_candidate_id="cand_unload_floor",
                skill="UNLOAD_ENTITY",
                params={"entity_id": "Ball10g"},
            )
        )
        assert ok, f"Floor UNLOAD_ENTITY rejected: {msg}"
        assert "UNLOAD_ENTITY" in env.capability_manifest.skills

        for _ in range(750):
            obs = env.step()
            if obs["goal_status"] in ("SUCCEEDED", "FAILED", "SAFE_HOLD"):
                break
        for _ in range(25):
            obs = env.step()

        gt = env.ground_truth_for_referee()
        assert obs["goal_status"] == "SUCCEEDED", f"Floor unload failed: {obs['hold_reason']}"
        assert gt["props"]["Ball10g"]["in_bay"] is False
        assert gt["props"]["Ball10g"]["height_z"] < 0.06
        assert gt["props"]["Ball15g"]["in_bay"] is True
        assert gt["all_safe"] is True
        assert env.adapter._last_peak_arm_vel_rad_s <= 4.6

        # 2. Reset & pre-fill ["Ball10g", "Ball15g"] -> dock & unload Ball10g onto Bin10g yellow top
        env.reset()
        env.pre_fill_bay(["Ball10g", "Ball15g"])
        bin_spec = next(s for s in env.prop_specs if s.entity_id == "Bin10g")
        assert "yellow_top" in bin_spec.color_tags and "yellow" not in bin_spec.color_tags

        ep2 = env.bump_task_epoch("test_unload_bin10g")
        ok2, msg2 = env.accept_command(
            MidbrainDecision(
                task_epoch=ep2,
                cmd_seq=2,
                decision_source="wave4_test",
                obs_mode="engine_assisted",
                action="UNLOAD_ENTITY",
                selected_candidate_id="cand_unload_bin10g",
                skill="UNLOAD_ENTITY",
                params={
                    "entity_id": "Ball10g",
                    "place_target_entity_id": "Bin10g",
                },
            )
        )
        assert ok2, f"Bin10g UNLOAD_ENTITY rejected: {msg2}"

        for _ in range(1100):
            obs = env.step()
            if obs["goal_status"] in ("SUCCEEDED", "FAILED", "SAFE_HOLD"):
                break
        for _ in range(25):
            obs = env.step()

        gt2 = env.ground_truth_for_referee()
        b10_pos = gt2["props"]["Ball10g"]["pos_world_m"]
        bin_pos = gt2["props"]["Bin10g"]["pos_world_m"]
        dist_xy = math.hypot(b10_pos[0] - bin_pos[0], b10_pos[1] - bin_pos[1])
        assert obs["goal_status"] == "SUCCEEDED", f"Bin10g unload failed: {obs['hold_reason']}"
        assert gt2["props"]["Ball10g"]["in_bay"] is False
        assert dist_xy < 0.14, f"Ball10g landed too far from Bin10g: dist_xy={dist_xy:.3f}m"
        assert gt2["props"]["Ball15g"]["in_bay"] is True
        assert gt2["all_safe"] is True
        assert env.adapter._last_peak_arm_vel_rad_s <= 4.6
    finally:
        env.close()


def test_workshop_general_locomotion_and_actuation_skills() -> None:
    """Verify real MuJoCo physics for MOVE_RELATIVE, NAVIGATE_TO_POSE (fwd/rev), SET_POSTURE, ARM_ACTION, CARGO_CLAMP, WAIT."""
    env = Sai001WorkshopEnv(include_thin_rod=False, enable_cameras=False)

    def _run_cmd(action: str, params: dict, max_ticks: int = 1200) -> tuple[dict, set[str]]:
        ep = env.bump_task_epoch(f"test_{action}")
        ok, msg = env.accept_command(
            MidbrainDecision(
                task_epoch=ep,
                cmd_seq=1,
                decision_source="wave4_general",
                obs_mode="engine_assisted",
                action=action,
                selected_candidate_id=f"cand_{action}",
                skill=action,
                params=params,
            )
        )
        assert ok, f"{action} rejected: {msg}"
        phases: set[str] = set()
        obs = env.observe("engine_assisted")
        phases.add(str(obs["manip_phase"]))
        for _ in range(max_ticks):
            obs = env.step()
            phases.add(str(obs["manip_phase"]))
            if obs["goal_status"] in ("SUCCEEDED", "FAILED", "SAFE_HOLD"):
                break
        return obs, phases

    try:
        obs0 = env.reset()
        manifest_skills = set(env.capability_manifest.skills)
        assert {"MOVE_RELATIVE", "NAVIGATE_TO_POSE", "SET_POSTURE", "ARM_ACTION", "CARGO_CLAMP", "WAIT"} <= manifest_skills
        assert obs0["start_pose_xy_yaw"] == (0.0, 0.0, 0.0)
        assert obs0["workshop_bounds_m"] == (-16.0, 16.0, -16.0, 16.0)
        assert env.MAX_OBSERVE_RANGE_M >= 12.0
        assert env.capability_manifest.max_pick_range_m == 1.60

        # Harmless REPLY_ONLY no-op
        ep_r = env.bump_task_epoch("reply_only")
        assert env.accept_command(
            MidbrainDecision(
                task_epoch=ep_r,
                cmd_seq=1,
                decision_source="wave4_general",
                obs_mode="engine_assisted",
                action="REPLY_ONLY",
                selected_candidate_id=None,
                skill="reply_only",
                user_message="Standing at origin.",
            )
        ) == (True, "reply_only")

        # 1. MOVE_RELATIVE reverse -3.0 m
        obs, phases = _run_cmd("MOVE_RELATIVE", {"distance_m": -3.0}, max_ticks=1400)
        assert obs["goal_status"] == "SUCCEEDED", f"Reverse -3m failed: {obs['hold_reason']}"
        assert "MOVING_BACKWARD" in phases
        rx, ry, _ = obs["robot_pose_xy_yaw"]
        assert rx <= -2.7, f"Expected x <= -2.7m after -3m reverse, got x={rx:.3f}m"
        assert env.ground_truth_for_referee()["all_safe"] is True

        # 2. NAVIGATE_TO_POSE forward back to origin (0, 0, yaw=0)
        obs, phases = _run_cmd(
            "NAVIGATE_TO_POSE",
            {"target_xy": [0.0, 0.0], "target_yaw_rad": 0.0, "reverse": False},
            max_ticks=1400,
        )
        assert obs["goal_status"] == "SUCCEEDED", f"Nav forward to origin failed: {obs['hold_reason']}"
        assert "NAVIGATING" in phases
        rx, ry, yaw = obs["robot_pose_xy_yaw"]
        assert math.hypot(rx, ry) < 0.12, f"Forward nav origin error too large: ({rx:.3f}, {ry:.3f})"
        assert abs(math.atan2(math.sin(yaw), math.cos(yaw))) < 0.14
        assert env.ground_truth_for_referee()["all_safe"] is True

        # 3. NAVIGATE_TO_POSE reverse from (0.9, -0.3) back to origin (0, 0, yaw=0)
        obs, _ = _run_cmd(
            "NAVIGATE_TO_POSE",
            {"target_xy": [0.9, -0.3], "target_yaw_rad": 0.0, "reverse": False},
            max_ticks=1000,
        )
        assert obs["goal_status"] == "SUCCEEDED", f"Setup nav to (0.9,-0.3) failed: {obs['hold_reason']}"
        obs, phases = _run_cmd(
            "NAVIGATE_TO_POSE",
            {"target_xy": [0.0, 0.0], "target_yaw_rad": 0.0, "reverse": True},
            max_ticks=1200,
        )
        assert obs["goal_status"] == "SUCCEEDED", f"Reverse nav to origin failed: {obs['hold_reason']}"
        assert "REVERSING_TO_POSE" in phases
        rx, ry, yaw = obs["robot_pose_xy_yaw"]
        assert math.hypot(rx, ry) < 0.12, f"Reverse nav origin error too large: ({rx:.3f}, {ry:.3f})"
        assert abs(math.atan2(math.sin(yaw), math.cos(yaw))) < 0.14
        assert env.ground_truth_for_referee()["all_safe"] is True

        # 4. MOVE_RELATIVE turn +90 deg
        yaw_before = obs["robot_pose_xy_yaw"][2]
        obs, phases = _run_cmd("MOVE_RELATIVE", {"turn_deg": 90.0}, max_ticks=500)
        assert obs["goal_status"] == "SUCCEEDED", f"Turn +90 deg failed: {obs['hold_reason']}"
        assert "TURNING" in phases
        yaw_after = obs["robot_pose_xy_yaw"][2]
        dyaw = math.atan2(math.sin(yaw_after - yaw_before), math.cos(yaw_after - yaw_before))
        assert abs(dyaw - 0.5 * math.pi) < 0.14, f"Expected ~+90deg turn, got {math.degrees(dyaw):.1f}deg"

        # 5. SET_POSTURE crouch -> persists across idle ticks -> ARM_ACTION("wave") -> SET_POSTURE stand
        z_stand = float(env.data.xpos[env.adapter.arena.chassis_id][2])
        obs, phases = _run_cmd("SET_POSTURE", {"posture": "crouch"}, max_ticks=120)
        assert obs["goal_status"] == "SUCCEEDED"
        assert "POSTURE_CROUCH" in phases
        for _ in range(25):
            env.step()
        z_crouch = float(env.data.xpos[env.adapter.arena.chassis_id][2])
        assert z_crouch < z_stand - 0.045, f"Crouch did not persist: z_stand={z_stand:.3f}, z_crouch={z_crouch:.3f}"

        obs, phases = _run_cmd("ARM_ACTION", {"pose": "wave"}, max_ticks=260)
        assert obs["goal_status"] == "SUCCEEDED"
        assert "ARM_ACTION" in phases
        assert env.adapter._last_peak_arm_vel_rad_s <= 4.2
        # Posture should still be crouched during/after wave
        assert float(env.data.xpos[env.adapter.arena.chassis_id][2]) < z_stand - 0.040

        obs, phases = _run_cmd("SET_POSTURE", {"posture": "stand"}, max_ticks=120)
        assert obs["goal_status"] == "SUCCEEDED"
        assert "POSTURE_STAND" in phases
        for _ in range(25):
            env.step()
        z_restored = float(env.data.xpos[env.adapter.arena.chassis_id][2])
        assert abs(z_restored - z_stand) < 0.025, f"Stand did not restore height: {z_restored:.3f} vs {z_stand:.3f}"

        # 6. CARGO_CLAMP close -> open & WAIT
        obs, phases = _run_cmd("CARGO_CLAMP", {"state": "close"}, max_ticks=120)
        assert obs["goal_status"] == "SUCCEEDED"
        assert "CARGO_CLAMP" in phases
        assert float(env.data.qpos[env.adapter.cq[0]]) > 0.03
        obs, _ = _run_cmd("CARGO_CLAMP", {"state": "open"}, max_ticks=120)
        assert obs["goal_status"] == "SUCCEEDED"
        assert float(env.data.qpos[env.adapter.cq[0]]) < 0.015

        t_before_wait = float(env.data.time)
        obs, phases = _run_cmd("WAIT", {"duration_s": 0.4}, max_ticks=60)
        assert obs["goal_status"] == "SUCCEEDED"
        assert "WAITING" in phases
        assert float(env.data.time) - t_before_wait >= 0.38
        assert env.ground_truth_for_referee()["all_safe"] is True
    finally:
        env.close()


def test_workshop_dual_balls_side_by_side_on_yellow_platform() -> None:
    """Verify dual-ball side-by-side placement on Bin10g (explicit & auto-offset), center-occupied refusal, roll-off check, and elevated pick."""
    env = Sai001WorkshopEnv(include_thin_rod=False, enable_cameras=False)

    def _run_cmd(action: str, params: dict, max_ticks: int = 1200) -> tuple[bool, str, dict]:
        ep = env.bump_task_epoch(f"dual_{action}")
        ok, msg = env.accept_command(
            MidbrainDecision(
                task_epoch=ep,
                cmd_seq=1,
                decision_source="wave4_dual_surface",
                obs_mode="engine_assisted",
                action=action,
                selected_candidate_id=f"cand_{action}",
                skill=action,
                params=params,
            )
        )
        if not ok:
            return ok, msg, env.observe("engine_assisted")
        obs = env.observe("engine_assisted")
        for _ in range(max_ticks):
            obs = env.step()
            if obs["goal_status"] in ("SUCCEEDED", "FAILED", "SAFE_HOLD"):
                break
        return ok, msg, obs

    try:
        # 1. Explicit side-by-side offsets [-0.024, 0.0] and [+0.024, 0.0] on Bin10g
        env.reset()
        env.pre_fill_bay(["Ball10g", "Ball15g"])
        ok1, _, obs1 = _run_cmd(
            "UNLOAD_ENTITY",
            {"entity_id": "Ball10g", "place_target_entity_id": "Bin10g", "place_offset_xy": [-0.024, 0.0]},
        )
        assert ok1 and obs1["goal_status"] == "SUCCEEDED", f"1st ball unload failed: {obs1['hold_reason']}"
        ok2, _, obs2 = _run_cmd(
            "UNLOAD_ENTITY",
            {"entity_id": "Ball15g", "place_target_entity_id": "Bin10g", "place_offset_xy": [0.024, 0.0]},
        )
        assert ok2 and obs2["goal_status"] == "SUCCEEDED", f"2nd ball unload failed: {obs2['hold_reason']}"
        for _ in range(25):
            env.step()
        gt = env.ground_truth_for_referee()
        b10, b15, bn = gt["props"]["Ball10g"], gt["props"]["Ball15g"], gt["props"]["Bin10g"]
        d10 = math.hypot(b10["pos_world_m"][0] - bn["pos_world_m"][0], b10["pos_world_m"][1] - bn["pos_world_m"][1])
        d15 = math.hypot(b15["pos_world_m"][0] - bn["pos_world_m"][0], b15["pos_world_m"][1] - bn["pos_world_m"][1])
        d_balls = math.hypot(b10["pos_world_m"][0] - b15["pos_world_m"][0], b10["pos_world_m"][1] - b15["pos_world_m"][1])
        assert b10["height_z"] >= 0.062 and b15["height_z"] >= 0.062
        assert d10 <= 0.055 and d15 <= 0.055 and d_balls >= 0.034
        assert gt["all_safe"] is True

        # 2. Occupancy-aware auto-offset when placing 2nd ball without explicit place_offset_xy
        env.reset()
        env.pre_fill_bay(["Ball10g", "Ball15g"])
        ok1, _, obs1 = _run_cmd(
            "UNLOAD_ENTITY",
            {"entity_id": "Ball10g", "place_target_entity_id": "Bin10g", "place_offset_xy": [-0.024, 0.0]},
        )
        assert ok1 and obs1["goal_status"] == "SUCCEEDED"
        ok2, _, obs2 = _run_cmd(
            "UNLOAD_ENTITY",
            {"entity_id": "Ball15g", "place_target_entity_id": "Bin10g"},
        )
        assert ok2 and obs2["goal_status"] == "SUCCEEDED", f"Auto-offset 2nd ball failed: {obs2['hold_reason']}"
        gt2 = env.ground_truth_for_referee()
        b10, b15, bn = gt2["props"]["Ball10g"], gt2["props"]["Ball15g"], gt2["props"]["Bin10g"]
        d10 = math.hypot(b10["pos_world_m"][0] - bn["pos_world_m"][0], b10["pos_world_m"][1] - bn["pos_world_m"][1])
        d15 = math.hypot(b15["pos_world_m"][0] - bn["pos_world_m"][0], b15["pos_world_m"][1] - bn["pos_world_m"][1])
        d_balls = math.hypot(b10["pos_world_m"][0] - b15["pos_world_m"][0], b10["pos_world_m"][1] - b15["pos_world_m"][1])
        assert b10["height_z"] >= 0.062 and b15["height_z"] >= 0.062
        assert d10 <= 0.055 and d15 <= 0.055 and d_balls >= 0.034
        assert gt2["all_safe"] is True

        # 3. Occupied-at-center honest failure BEFORE swinging + elevated surface PICK_ENTITY off Bin10g
        env.reset()
        env.pre_fill_bay(["Ball10g", "Ball15g"])
        ok1, _, obs1 = _run_cmd(
            "UNLOAD_ENTITY",
            {"entity_id": "Ball10g", "place_target_entity_id": "Bin10g"},
        )
        assert ok1 and obs1["goal_status"] == "SUCCEEDED"
        ok_occ, msg_occ, obs_occ = _run_cmd(
            "UNLOAD_ENTITY",
            {"entity_id": "Ball15g", "place_target_entity_id": "Bin10g"},
        )
        assert ok_occ is False and msg_occ == "target_surface_occupied_at_center"
        assert obs_occ["goal_status"] == "FAILED" and obs_occ["hold_reason"] == "target_surface_occupied_at_center"
        gt3 = env.ground_truth_for_referee()
        assert gt3["props"]["Ball10g"]["height_z"] >= 0.062 and gt3["props"]["Ball15g"]["in_bay"] is True

        # Pick Ball10g back OFF elevated Bin10g surface (z ~ 0.070m) into free slot 1
        ent_b10 = next(e for e in env.observe("engine_assisted")["entities"] if e.affordance.entity_id == "Ball10g")
        ok_pick, _, obs_pick = _run_cmd(
            "PICK_ENTITY",
            {"entity_id": "Ball10g", "target_pos_world_m": ent_b10.pos_world_m, "object_width_m": 0.036},
        )
        assert ok_pick and obs_pick["goal_status"] == "SUCCEEDED", f"Elevated pick failed: {obs_pick['hold_reason']}"
        assert env.ground_truth_for_referee()["props"]["Ball10g"]["in_bay"] is True

        # 4. Honest roll-off verification during UNLOAD_SETTLING: displacing prop off Bin10g MUST yield FAILED
        env.reset()
        env.pre_fill_bay(["Ball10g"])
        ep_ro = env.bump_task_epoch("roll_off_honesty")
        ok_ro, _ = env.accept_command(
            MidbrainDecision(
                task_epoch=ep_ro,
                cmd_seq=1,
                decision_source="wave4_dual_surface",
                obs_mode="engine_assisted",
                action="UNLOAD_ENTITY",
                selected_candidate_id="cand_ro",
                skill="UNLOAD_ENTITY",
                params={"entity_id": "Ball10g", "place_target_entity_id": "Bin10g"},
            )
        )
        assert ok_ro
        nudged = False
        obs_ro = env.observe("engine_assisted")
        for _ in range(1100):
            obs_ro = env.step()
            if env._ws_phase == "UNLOAD_SETTLING" and not nudged:
                env.move_prop("Ball10g", (1.35, -0.52), update_initial_ref=False)
                nudged = True
            if obs_ro["goal_status"] in ("SUCCEEDED", "FAILED", "SAFE_HOLD"):
                break
        assert nudged is True
        assert obs_ro["goal_status"] == "FAILED"
        assert obs_ro["hold_reason"] == "unload_rolled_off_surface"

        # 5. Live physical dual-pick from empty bay -> side-by-side dual-unload onto Bin10g (no pre_fill_bay!)
        env.reset()
        for eid in ("Ball10g", "Ball15g"):
            ent = next(e for e in env.observe("engine_assisted")["entities"] if e.affordance.entity_id == eid)
            ok_p, _, obs_p = _run_cmd(
                "PICK_ENTITY",
                {"entity_id": eid, "target_pos_world_m": ent.pos_world_m, "object_width_m": 0.036},
                max_ticks=1400,
            )
            assert ok_p and obs_p["goal_status"] == "SUCCEEDED", f"Live pick {eid} failed: {obs_p['hold_reason']}"
        for eid, ox in (("Ball10g", -0.024), ("Ball15g", 0.024)):
            ok_u, _, obs_u = _run_cmd(
                "UNLOAD_ENTITY",
                {"entity_id": eid, "place_target_entity_id": "Bin10g", "place_offset_xy": [ox, 0.0]},
                max_ticks=1400,
            )
            assert ok_u and obs_u["goal_status"] == "SUCCEEDED", f"Live unload {eid} failed: {obs_u['hold_reason']}"
        gt_live = env.ground_truth_for_referee()
        b10, b15, bn = gt_live["props"]["Ball10g"], gt_live["props"]["Ball15g"], gt_live["props"]["Bin10g"]
        d10 = math.hypot(b10["pos_world_m"][0] - bn["pos_world_m"][0], b10["pos_world_m"][1] - bn["pos_world_m"][1])
        d15 = math.hypot(b15["pos_world_m"][0] - bn["pos_world_m"][0], b15["pos_world_m"][1] - bn["pos_world_m"][1])
        d_balls = math.hypot(b10["pos_world_m"][0] - b15["pos_world_m"][0], b10["pos_world_m"][1] - b15["pos_world_m"][1])
        assert b10["height_z"] >= 0.062 and b15["height_z"] >= 0.062
        assert d10 <= 0.055 and d15 <= 0.055 and d_balls >= 0.034 and gt_live["all_safe"] is True

        # 6. Recovery repro: Ball10g perched on Bin10g center + Ball15g knocked to floor (1.34,-0.52) -> full 4-step recovery
        import mujoco

        env.reset()
        r10 = env._props["Ball10g"]
        env.data.qpos[r10["qpos_adr"] : r10["qpos_adr"] + 3] = [1.18, -0.52, 0.0705]
        env.data.qpos[r10["qpos_adr"] + 3 : r10["qpos_adr"] + 7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[r10["dof_adr"] : r10["dof_adr"] + 6] = 0.0
        env.move_prop("Ball15g", (1.34, -0.52), update_initial_ref=True)
        mujoco.mj_forward(env.model, env.data)
        for _ in range(15):
            env.step()
        for act, eid, extra in (
            ("PICK_ENTITY", "Ball10g", {"object_width_m": 0.036}),
            ("UNLOAD_ENTITY", "Ball10g", {"place_target_entity_id": "Bin10g", "place_offset_xy": [-0.024, 0.0]}),
            ("PICK_ENTITY", "Ball15g", {"object_width_m": 0.036}),
            ("UNLOAD_ENTITY", "Ball15g", {"place_target_entity_id": "Bin10g", "place_offset_xy": [0.024, 0.0]}),
        ):
            params = {"entity_id": eid, **extra}
            if act == "PICK_ENTITY":
                ent = next(e for e in env.observe("engine_assisted")["entities"] if e.affordance.entity_id == eid)
                params["target_pos_world_m"] = ent.pos_world_m
            ok_r, _, obs_r = _run_cmd(act, params, max_ticks=1400)
            assert ok_r and obs_r["goal_status"] == "SUCCEEDED", f"Recovery {act}({eid}) failed: {obs_r['hold_reason']}"
        gt_rec = env.ground_truth_for_referee()
        b10, b15, bn = gt_rec["props"]["Ball10g"], gt_rec["props"]["Ball15g"], gt_rec["props"]["Bin10g"]
        d10 = math.hypot(b10["pos_world_m"][0] - bn["pos_world_m"][0], b10["pos_world_m"][1] - bn["pos_world_m"][1])
        d15 = math.hypot(b15["pos_world_m"][0] - bn["pos_world_m"][0], b15["pos_world_m"][1] - bn["pos_world_m"][1])
        d_balls = math.hypot(b10["pos_world_m"][0] - b15["pos_world_m"][0], b10["pos_world_m"][1] - b15["pos_world_m"][1])
        assert b10["height_z"] >= 0.062 and b15["height_z"] >= 0.062
        assert d10 <= 0.055 and d15 <= 0.055 and d_balls >= 0.034 and gt_rec["all_safe"] is True
    finally:
        env.close()
