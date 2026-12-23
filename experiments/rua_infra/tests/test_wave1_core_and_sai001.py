"""Wave 1 verification suite: core protocol, bus, Goose bridge, Sai001 arena & fault injection."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest

from experiments.rua_infra.adapters import (
    ArenaConfig,
    Sai001Adapter,
    goose_loco_manip_to_rua_sideband,
    goose_sys15_to_rua_snapshot,
    make_goose_beak_ee_goal_dict,
    rua_goal_to_goose_action_goal_dict,
    rua_snapshot_to_goose_sys15,
)
from experiments.rua_infra.adapters.bevy_bridge import (
    action_goal_to_bevy_outer_request,
    bevy_json_to_wire,
    bevy_outer_request_to_action_goal,
    bevy_skill_request_to_midbrain_decision,
    bevy_wire_to_candidate_action,
    bevy_wire_to_capability_manifest,
    bevy_wire_to_containment,
    bevy_wire_to_json,
    bevy_wire_to_midbrain_decision,
    bevy_wire_to_perceived_entity,
    bevy_wire_to_task_intent_plan,
    candidate_action_to_bevy_wire,
    capability_manifest_to_bevy_skill_availability,
    capability_manifest_to_bevy_wire,
    containment_to_bevy_wire,
    make_bevy_observation_stamp,
    midbrain_decision_to_bevy_skill_request,
    midbrain_decision_to_bevy_wire,
    perceived_entity_to_bevy_wire,
    task_intent_plan_to_bevy_wire,
)
from experiments.rua_infra.adapters.goose_v3_bridge import (
    goose_loco_manip_to_containment,
    goose_v3_capability_manifest,
)
from experiments.rua_infra.core import (
    ActionGoal,
    ActionGoalStatus,
    BackendUnavailableError,
    CandidateAction,
    CharacterCapabilityManifest,
    ContainmentState,
    DerateLevel,
    EntityAffordance,
    LatestObservationBus,
    MidbrainDecision,
    ObservationFrame,
    PerceivedEntity,
    RuaSystem15Snapshot,
    System2WakeupQueue,
    TaskIntentPlan,
    TaskSubgoal,
)
from experiments.rua_infra.system15 import RuleSafetyBaseline


def test_protocol_and_goose_v3_bridge_lossless() -> None:
    sample_goose = {
        "schema_version": "goose-v3-sys15-v1",
        "tick_seq": 42,
        "sim_time_s": 0.84,
        "wall_ts_ms": 1700000000000,
        "goal_id": "g-1",
        "goal_status": "ACTIVE",
        "active_skill": "locomotion",
        "policy_mode": "locomotion",
        "derate_level": "CAUTIOUS",
        "up_z": 0.98,
        "com_height_m": 0.31,
        "vel_body_mps": [0.35, -0.02, 0.1],
        "foot_contact": [True, False],
        "terrain_summary": {
            "ahead_max_step_m": 0.04,
            "ahead_min_drop_m": -0.01,
            "slope_deg": 5.5,
            "extero_valid": True,
        },
        "all_safe": True,
        "hb_force_n": 0.4,
        "max_thermal": 0.25,
        "positive_power_w": 18.2,
        "rom_ok": True,
        "self_pen_ok": True,
        "fall_streak_ticks": 0,
        "lease_remaining_s": 0.42,
        "hold_reason": None,
    }
    snap = goose_sys15_to_rua_snapshot(sample_goose)
    assert snap.robot_id == "goose_v3"
    assert snap.derate_level == "CAUTIOUS"
    restored = rua_snapshot_to_goose_sys15(
        snap,
        hb_force_n=0.4,
        positive_power_w=18.2,
        rom_ok=True,
        self_pen_ok=True,
        fall_streak_ticks=0,
    )
    assert list(restored.keys()) == list(sample_goose.keys())
    assert restored == sample_goose

    goose_lm_sample = {
        "tick_seq": 42,
        "sim_time_s": 0.84,
        "beak_ee_pos_local": [0.18, 0.0, 0.08],
        "beak_aperture_rad": -0.1,
        "beak_pad_contact": True,
    }
    lm_fb = goose_loco_manip_to_rua_sideband(goose_lm_sample)
    assert lm_fb.gripper_has_contact is True
    # Honest Goose V3 semantics: beak contact NEVER fabricates cargo bay bounds, lock, or pad forces
    assert lm_fb.cargo_in_bay_bounds is False
    assert lm_fb.cargo_secured is False
    assert lm_fb.clamp_pad_forces_n == (0.0, 0.0)
    assert lm_fb.item_local_m == (0.0, 0.0, 0.0)

    goose_cont = goose_loco_manip_to_containment(goose_lm_sample)
    assert goose_cont == ContainmentState(
        grasped=True,
        in_bay=False,
        clamped=None,
        occupied_slots=(),
        transport_ready=True,
        pad_forces_n=(0.0, 0.0),
    )
    goose_manifest = goose_v3_capability_manifest()
    assert goose_manifest.robot_id == "goose_v3"
    assert goose_manifest.has_active_clamp is False
    assert goose_manifest.bay_slot_count == 0

    g_goal = rua_goal_to_goose_action_goal_dict(
        ActionGoal(skill="flat_drive", goal_id="g2", dx_local=1.0, crouch=0.5)
    )
    assert g_goal["skill"] == "locomotion"
    assert math.isclose(g_goal["target_com_height"], 0.326 - 0.178 * 0.5, rel_tol=1e-6)
    beak_goal = make_goose_beak_ee_goal_dict((0.2, 0.0, 0.05))
    assert beak_goal["grip_torque_limit_nm"] == 1.6


def test_v2_core_protocol_exports_and_epoch_fields() -> None:
    assert issubclass(BackendUnavailableError, RuntimeError)
    assert ActionGoalStatus.FAILED.value == "FAILED"
    assert ActionGoalStatus.FAILED.is_terminal is True

    goal = ActionGoal(
        skill="flat_drive",
        goal_id="goal_001",
        dx_local=0.5,
        task_epoch=3,
        cmd_seq=12,
        issued_wall_ms=1700000001000,
        expires_wall_ms=1700000003000,
    )
    assert goal.task_epoch == 3
    assert goal.cmd_seq == 12
    assert goal.issued_wall_ms == 1700000001000
    assert goal.expires_wall_ms == 1700000003000

    bus = LatestObservationBus()
    frame = bus.publish(
        tick_seq=5,
        sim_time_s=0.1,
        wall_ts_ms=1700000001000,
        main_rgb=None,
        wrist_rgb=None,
        snapshot=RuaSystem15Snapshot(tick_seq=5, sim_time_s=0.1),
        task_epoch=3,
        cmd_seq=12,
        issued_wall_ms=1700000001000,
        expires_wall_ms=1700000003000,
    )
    assert isinstance(frame, ObservationFrame)
    assert frame.task_epoch == 3
    assert frame.cmd_seq == 12
    assert frame.issued_wall_ms == 1700000001000
    assert frame.expires_wall_ms == 1700000003000


def test_bevy_bridge_round_trip_and_rust_schema_alignment() -> None:
    # 1. ContainmentState (both Sai 001 bay-clamp and Goose V3 beak-only)
    for cs in (
        ContainmentState(
            grasped=False,
            in_bay=True,
            clamped=True,
            occupied_slots=(True, False),
            transport_ready=True,
            pad_forces_n=(0.85, 0.92),
        ),
        ContainmentState(
            grasped=True,
            in_bay=False,
            clamped=None,
            occupied_slots=(),
            transport_ready=True,
            pad_forces_n=(0.0, 0.0),
        ),
    ):
        wire = bevy_json_to_wire(bevy_wire_to_json(containment_to_bevy_wire(cs)))
        assert bevy_wire_to_containment(wire) == cs

    # 2. CharacterCapabilityManifest + Rust SkillAvailability
    manifest = CharacterCapabilityManifest(
        robot_id="sai_001",
        skills=("flat_drive", "pickup_and_clamp", "loaded_crawl", "safe_park"),
    )
    m_wire = bevy_json_to_wire(bevy_wire_to_json(capability_manifest_to_bevy_wire(manifest)))
    assert bevy_wire_to_capability_manifest(m_wire) == manifest
    avail = capability_manifest_to_bevy_skill_availability(manifest)
    assert set(avail.keys()) == {"static_apple", "mobile_box", "navigate_adjustment"}
    assert avail == {"static_apple": True, "mobile_box": True, "navigate_adjustment": True}

    # 3. PerceivedEntity (engine_assisted visible & onboard_only unlocalized)
    aff = EntityAffordance(
        entity_id="Bottle6g",
        kind="Bottle",
        display_label="Small bottle (purple cap)",
        color_tags=("white", "purple_cap"),
        mass_kg=0.06,
        size_m=(0.036, 0.036, 0.072),
        graspable=True,
    )
    for ent in (
        PerceivedEntity(
            affordance=aff,
            pos_world_m=(0.75, 0.12, 0.036),
            pos_local_m=(0.55, 0.10, 0.036),
            distance_m=0.56,
            visible=True,
            occluded_by="",
            in_bay_slot=None,
            obs_mode="engine_assisted",
        ),
        PerceivedEntity(
            affordance=aff,
            pos_world_m=None,
            pos_local_m=None,
            distance_m=math.inf,
            visible=False,
            occluded_by="obstacle_wall",
            in_bay_slot=None,
            obs_mode="onboard_only",
        ),
    ):
        e_wire = bevy_json_to_wire(bevy_wire_to_json(perceived_entity_to_bevy_wire(ent)))
        restored_ent = bevy_wire_to_perceived_entity(e_wire)
        assert restored_ent == ent

    # 4. TaskIntentPlan & TaskSubgoal
    plan = TaskIntentPlan(
        task_epoch=2,
        raw_instruction="Put nearest bottle into blue bay, then ball, do not touch bins.",
        subgoals=(
            TaskSubgoal(subgoal_id="sg_1", op="stow", target_query="nearest bottle", target_zone="blue_bay"),
            TaskSubgoal(
                subgoal_id="sg_2",
                op="stow",
                target_query="ball",
                target_zone="blue_bay",
                constraints=("rough_transport",),
            ),
        ),
        forbidden_kinds=("Bin",),
        forbidden_ids=("Bin12g",),
        on_complete="wait_here",
        decision_source="local_rule:parser",
    )
    p_wire = bevy_json_to_wire(bevy_wire_to_json(task_intent_plan_to_bevy_wire(plan)))
    assert bevy_wire_to_task_intent_plan(p_wire) == plan

    # 5. CandidateAction
    cand = CandidateAction(
        candidate_id="cand_0",
        subgoal_id="sg_1",
        entity_id="Bottle6g",
        entity_kind="Bottle",
        display_label="Small bottle (purple cap)",
        skill="PICK_ENTITY",
        target_pos_world_m=(0.75, 0.12, 0.036),
        bay_slot=0,
        distance_m=0.56,
        feasible=True,
        reject_reasons=(),
        metadata={"score": 0.91},
    )
    c_wire = bevy_json_to_wire(bevy_wire_to_json(candidate_action_to_bevy_wire(cand)))
    assert bevy_wire_to_candidate_action(c_wire) == cand

    # 6. MidbrainDecision round-trip + Rust SkillRequest (deny_unknown_fields)
    dec = MidbrainDecision(
        task_epoch=2,
        cmd_seq=7,
        decision_source="local_rule:spatial_scorer",
        obs_mode="engine_assisted",
        action="PICK_ENTITY",
        selected_candidate_id="cand_0",
        skill="pickup_and_clamp",
        params={"entity_id": "Bottle6g", "bay_slot": 0, "task_profile": "mobile_box"},
        user_message="Picking Bottle6g into slot 0",
        issued_wall_ms=1700000002000,
        expires_wall_ms=1700000005000,
        wall_latency_ms=0.42,
        prompt_tokens=None,
        completion_tokens=None,
        raw_model_output=None,
    )
    d_wire = bevy_json_to_wire(bevy_wire_to_json(midbrain_decision_to_bevy_wire(dec)))
    assert bevy_wire_to_midbrain_decision(d_wire) == dec

    skill_req = midbrain_decision_to_bevy_skill_request(dec)
    assert set(skill_req.keys()) == {"skill", "task_profile", "target_id", "destination_id"}
    assert skill_req == {
        "skill": "execute_task",
        "task_profile": "mobile_box",
        "target_id": "Bottle6g",
        "destination_id": "blue_bay_slot_0",
    }
    rev_dec = bevy_skill_request_to_midbrain_decision(skill_req, task_epoch=2, cmd_seq=7)
    assert rev_dec.action == "PICK_ENTITY"
    assert rev_dec.params["entity_id"] == "Bottle6g"

    # Check other 3 Rust SkillRequest tags
    nav_req = midbrain_decision_to_bevy_skill_request(
        MidbrainDecision(
            task_epoch=2,
            cmd_seq=8,
            decision_source="local_rule",
            obs_mode="engine_assisted",
            action="DRIVE_APPROACH",
            selected_candidate_id=None,
            skill="flat_drive",
            params={"forward_mps": 0.3, "lateral_mps": -0.05, "yaw_rps": 0.1, "duration_ms": 400},
        )
    )
    assert set(nav_req.keys()) == {"skill", "forward_mps", "lateral_mps", "yaw_rps", "duration_ms"}
    assert bevy_skill_request_to_midbrain_decision(nav_req, task_epoch=2, cmd_seq=8).action == "DRIVE_APPROACH"

    obs_req = midbrain_decision_to_bevy_skill_request(
        MidbrainDecision(
            task_epoch=2,
            cmd_seq=9,
            decision_source="local_rule",
            obs_mode="onboard_only",
            action="REOBSERVE_SCAN",
            selected_candidate_id=None,
            skill="observe",
        )
    )
    assert obs_req == {"skill": "observe"}
    assert bevy_skill_request_to_midbrain_decision(obs_req, task_epoch=2, cmd_seq=9).action == "REOBSERVE_SCAN"

    stop_req = midbrain_decision_to_bevy_skill_request(
        MidbrainDecision(
            task_epoch=2,
            cmd_seq=10,
            decision_source="local_rule",
            obs_mode="engine_assisted",
            action="PAUSE_HOLD",
            selected_candidate_id=None,
            skill="safe_park",
            user_message="player_pause",
        )
    )
    assert stop_req == {"skill": "stop", "reason": "player_pause"}
    assert bevy_skill_request_to_midbrain_decision(stop_req, task_epoch=2, cmd_seq=10).action == "PAUSE_HOLD"

    # 7. Rust ObservationStamp & outer_protocol::ActionGoalRequest
    stamp = make_bevy_observation_stamp(episode_id=1, frame_id=42, sim_time_s=0.84, captured_at_unix_ms=1700000000000)
    assert set(stamp.keys()) == {"episode_id", "frame_id", "sim_time_ns", "captured_at_unix_ms"}
    assert stamp["sim_time_ns"] == 840_000_000

    for g in (
        ActionGoal(skill="flat_drive", goal_id="goal_001", dx_local=0.8, dy_local=-0.1, dyaw_local=0.2, crouch=0.5, timeout_s=10.0),
        ActionGoal(skill="pickup_and_clamp", goal_id="goal_002", dx_local=0.35, dy_local=0.02, ee_offset_xyz_m=(0.0, 0.0, 0.04)),
        ActionGoal(skill="standup", goal_id="goal_003"),
    ):
        outer = bevy_json_to_wire(bevy_wire_to_json(action_goal_to_bevy_outer_request(g)))
        assert set(outer.keys()) == {"goal_id", "skill", "kind", "timeout_s"}
        restored_g = bevy_outer_request_to_action_goal(outer)
        assert restored_g.goal_id == g.goal_id
        assert math.isclose(restored_g.dx_local, g.dx_local, abs_tol=1e-6)
        assert math.isclose(restored_g.crouch, g.crouch, abs_tol=1e-5)


def test_latest_bus_and_wakeup_queue() -> None:
    bus = LatestObservationBus()
    from experiments.rua_infra.core import RuaSystem15Snapshot

    for k in range(5):
        bus.publish(
            tick_seq=k,
            sim_time_s=0.02 * k,
            main_rgb=np.full((8, 8, 3), k, dtype=np.uint8),
            wrist_rgb=np.full((8, 8, 3), k + 10, dtype=np.uint8),
            snapshot=RuaSystem15Snapshot(tick_seq=k, sim_time_s=0.02 * k),
        )
    latest = bus.read_latest(only_if_newer=True)
    assert latest is not None and latest.tick_seq == 4
    assert bus.read_latest(only_if_newer=True) is None

    q = System2WakeupQueue(min_cooldown_s=0.5)
    ev1 = q.trigger(trigger_kind="OOD_ABSTAIN", reason="step_60", frame=latest)
    ev2 = q.trigger(trigger_kind="OOD_ABSTAIN", reason="step_60", frame=latest)
    assert ev1 is not None and ev2 is None
    assert q.pending_count() == 1
    assert q.pop_latest_coalesced() == ev1


def test_sai001_adapter_skills_lease_cameras_and_faults() -> None:
    adapter = Sai001Adapter(
        arena_config=ArenaConfig(preset="composite_full"),
        enable_cameras=True,
        camera_size=(128, 128),
        camera_stride_ticks=5,
        cmd_lease_timeout_s=0.5,
        verify_hashes=True,
    )
    try:
        # 1. Skill registry & initial cameras
        skills = set(adapter.registry.list_skills())
        assert {
            "flat_drive",
            "stairs_40",
            "stairs_60_up",
            "stairs_60_down",
            "pickup_and_clamp",
            "loaded_crawl",
            "safe_park",
        }.issubset(skills)

        frame0 = adapter.reset()
        assert frame0.main_rgb is not None and frame0.main_rgb.shape == (128, 128, 3)
        assert frame0.wrist_rgb is not None and frame0.wrist_rgb.shape == (128, 128, 3)
        assert float(frame0.main_rgb.mean()) > 1.0
        assert float(frame0.wrist_rgb.mean()) > 1.0
        # Valid strict JSON export
        parsed = json.loads(frame0.snapshot.to_json())
        assert parsed["schema_version"] == "rua-sys15-v1"

        # 2. Lease timeout automatically triggers SAFE_HOLD
        adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="lease_test", dx_local=2.0))
        for _ in range(30):  # 0.60 s > 0.50 s without refresh_lease()
            f = adapter.step()
        assert f.snapshot.goal_status == ActionGoalStatus.SAFE_HOLD.value
        assert f.snapshot.hold_reason == "cmd_lease_expired"
        assert f.snapshot.all_safe

        # 3. Departure gate blocks loaded_crawl if cargo is not secured
        adapter.clear_hold()
        fb = adapter.send_goal(ActionGoal(skill="loaded_crawl", goal_id="gate_test", dx_local=1.0))
        assert fb.status == ActionGoalStatus.PREEMPTED_BY_SAFETY
        assert fb.hold_reason == "cargo_unsecured"

        # 4. Flat drive + derate scaling works smoothly with P99 check
        adapter.reset()
        adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="drive_test", dx_local=0.8))
        adapter.set_derate(DerateLevel.CAUTIOUS)
        for _ in range(40):
            adapter.refresh_lease()
            f = adapter.step()
        assert f.snapshot.all_safe
        assert adapter.arena.robot_xy_yaw()[0] > 0.05

        # 5. Fault injectors (K box shift, U unclamp, O terrain anomaly) + RuleSafetyBaseline
        rule_gate = RuleSafetyBaseline()
        shifted = adapter.arena.inject_box_shift(0.05, 0.04)
        assert len(shifted) == 3 and np.isfinite(shifted).all()

        adapter.arena.inject_unclamp_fault(True)
        assert not adapter.is_cargo_secured()

        adapter.arena.inject_terrain_anomaly("riser_60mm", ahead_dist_m=0.45)
        f_riser = adapter.step()
        dec_riser = rule_gate.predict_single_forward(f_riser)
        assert dec_riser.ood_abstain is True
        assert dec_riser.should_cancel is True
        assert dec_riser.recommended_skill == "stairs_60_up"

        adapter.arena.inject_terrain_anomaly("roadblock", ahead_dist_m=0.45)
        f_block = adapter.step()
        dec_block = rule_gate.predict_single_forward(f_block)
        assert dec_block.ood_abstain is True
        assert dec_block.should_cancel is True
        assert dec_block.recommended_skill == "safe_park"

        adapter.arena.inject_terrain_anomaly("clear")
        f_clear = adapter.step()
        assert f_clear.snapshot.all_safe
        stats = adapter.step_timing_stats_ms()
        assert stats["physics_p99_ms"] < 25.0
    finally:
        adapter.close()


def test_sai001_nominal_pickup_clamp_and_crawl_smoke() -> None:
    """Verify full physical pickup -> clamp -> secured departure -> bump traversal."""
    adapter = Sai001Adapter(
        arena_config=ArenaConfig(preset="composite_full", bump_height_m=0.018),
        enable_cameras=False,
        cmd_lease_timeout_s=2.0,
        verify_hashes=False,
    )
    try:
        adapter.send_goal(ActionGoal(skill="pickup_and_clamp", goal_id="pick1"))
        max_ticks = 2600  # up to 52s sim time
        for _ in range(max_ticks):
            adapter.refresh_lease()
            f = adapter.step()
            if adapter.goal_status == ActionGoalStatus.SUCCEEDED:
                break
        assert adapter.goal_status == ActionGoalStatus.SUCCEEDED, f"pickup failed at phase={adapter.manip_phase}"
        assert adapter.is_cargo_secured(), f"pad_forces={adapter.pad_forces_n()}"

        # Now depart with loaded_crawl over bumps
        adapter.send_goal(ActionGoal(skill="loaded_crawl", goal_id="crawl1", dx_local=1.45))
        for _ in range(750):  # 15s sim time
            adapter.refresh_lease()
            f = adapter.step()
            assert f.snapshot.all_safe
            if adapter.goal_status == ActionGoalStatus.SUCCEEDED:
                break
        assert adapter.arena.robot_xy_yaw()[0] > 0.70
        assert adapter._cargo_lost_steps == 0
    finally:
        adapter.close()
