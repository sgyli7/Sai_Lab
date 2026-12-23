"""Engine-Agnostic Bevy JSON Wire Bridge for RUA V2 (`rua-bevy-v2`).

Maps RUA V2 core protocol types (`TaskIntentPlan`, `PerceivedEntity`,
`CandidateAction`, `MidbrainDecision`, `ContainmentState`,
`CharacterCapabilityManifest`, `ActionGoal`) to and from Bevy-compatible JSON
wire dicts aligned with:
- `Bevy_Sim2Sim/crates/modules/task/src/types.rs` (`ObservationStamp`,
  `TaskProfile`, `SkillRequest`, `SkillAvailability`)
- `Bevy_Sim2Sim/crates/modules/robot/src/goose/outer_protocol.rs`
  (`ActionGoalRequest`, `ActionGoalKind`, `PickupGoal`, `DerateLevel`)

Requires zero Rust edits in `Bevy_Sim2Sim`.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

from ..core.protocol import (
    ActionGoal,
    CandidateAction,
    CharacterCapabilityManifest,
    ContainmentState,
    EntityAffordance,
    MidbrainDecision,
    PerceivedEntity,
    TaskIntentPlan,
    TaskSubgoal,
)

BEVY_RUA_V2_SCHEMA_VERSION: str = "rua-bevy-v2"

VALID_BEVY_TASK_PROFILES: frozenset[str] = frozenset({"static_apple", "mobile_box"})


def _opt_vec3(raw: Sequence[float] | None) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    if len(raw) != 3:
        raise ValueError(f"Expected 3-element vector, got length {len(raw)}")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _vec3_list(val: tuple[float, float, float] | None) -> list[float] | None:
    if val is None:
        return None
    return [float(val[0]), float(val[1]), float(val[2])]


def bevy_wire_to_json(payload: Mapping[str, Any]) -> str:
    """Serialize a Bevy wire dict to compact strict JSON (`allow_nan=False`)."""
    return json.dumps(dict(payload), separators=(",", ":"), allow_nan=False)


def bevy_json_to_wire(raw_json: str) -> dict[str, Any]:
    """Parse a Bevy wire JSON string back into a dict."""
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


# ---------------------------------------------------------------------------
# ContainmentState <-> Bevy wire dict
# ---------------------------------------------------------------------------


def containment_to_bevy_wire(state: ContainmentState) -> dict[str, Any]:
    """Serialize ``ContainmentState`` to Bevy-compatible snake_case wire dict."""
    return {
        "schema_version": BEVY_RUA_V2_SCHEMA_VERSION,
        "kind": "containment_state",
        "grasped": bool(state.grasped),
        "in_bay": bool(state.in_bay),
        "clamped": None if state.clamped is None else bool(state.clamped),
        "occupied_slots": [bool(s) for s in state.occupied_slots],
        "transport_ready": bool(state.transport_ready),
        "pad_forces_n": [float(state.pad_forces_n[0]), float(state.pad_forces_n[1])],
    }


def bevy_wire_to_containment(payload: Mapping[str, Any]) -> ContainmentState:
    """Deserialize Bevy wire dict into ``ContainmentState``."""
    pf = payload.get("pad_forces_n", [0.0, 0.0])
    return ContainmentState(
        grasped=bool(payload.get("grasped", False)),
        in_bay=bool(payload.get("in_bay", False)),
        clamped=None if payload.get("clamped") is None else bool(payload["clamped"]),
        occupied_slots=tuple(bool(s) for s in payload.get("occupied_slots", ())),
        transport_ready=bool(payload.get("transport_ready", False)),
        pad_forces_n=(float(pf[0]), float(pf[1])),
    )


# ---------------------------------------------------------------------------
# CharacterCapabilityManifest <-> Bevy wire dict & Rust SkillAvailability
# ---------------------------------------------------------------------------


def capability_manifest_to_bevy_skill_availability(
    manifest: CharacterCapabilityManifest,
) -> dict[str, bool]:
    """Project a capability manifest to exact Rust ``task::types::SkillAvailability`` JSON.

    Strict key set matches ``#[serde(deny_unknown_fields)]`` in ``types.rs``.
    """
    skills = {s.lower() for s in manifest.skills}
    can_pick = bool(
        skills & {"pickup", "pickup_and_clamp", "pick_entity", "static_apple", "mobile_box"}
    )
    can_mobile_box = bool(
        (skills & {"pickup_and_clamp", "loaded_crawl", "mobile_box", "pickup"})
        and (manifest.has_active_clamp or manifest.bay_slot_count > 0 or "pickup" in skills)
    )
    can_nav = bool(
        skills
        & {
            "locomotion",
            "flat_drive",
            "stairs_40",
            "loaded_crawl",
            "drive_approach",
            "navigate_adjustment",
        }
    )
    return {
        "static_apple": can_pick,
        "mobile_box": can_mobile_box,
        "navigate_adjustment": can_nav,
    }


def capability_manifest_to_bevy_wire(manifest: CharacterCapabilityManifest) -> dict[str, Any]:
    """Serialize ``CharacterCapabilityManifest`` to Bevy wire dict with ``skill_availability``."""
    return {
        "schema_version": BEVY_RUA_V2_SCHEMA_VERSION,
        "kind": "character_capability_manifest",
        "robot_id": manifest.robot_id,
        "skills": list(manifest.skills),
        "dock_standoff_range_m": [
            float(manifest.dock_standoff_range_m[0]),
            float(manifest.dock_standoff_range_m[1]),
        ],
        "max_pick_range_m": float(manifest.max_pick_range_m),
        "bay_open_gap_m": float(manifest.bay_open_gap_m),
        "bay_slider_stroke_m": float(manifest.bay_slider_stroke_m),
        "min_clamped_width_m": float(manifest.min_clamped_width_m),
        "bay_slot_count": int(manifest.bay_slot_count),
        "has_active_clamp": bool(manifest.has_active_clamp),
        "skill_availability": capability_manifest_to_bevy_skill_availability(manifest),
    }


def bevy_wire_to_capability_manifest(payload: Mapping[str, Any]) -> CharacterCapabilityManifest:
    """Deserialize Bevy wire dict into ``CharacterCapabilityManifest``."""
    dsr = payload.get("dock_standoff_range_m", [0.20, 0.27])
    return CharacterCapabilityManifest(
        robot_id=str(payload["robot_id"]),
        skills=tuple(str(s) for s in payload.get("skills", ())),
        dock_standoff_range_m=(float(dsr[0]), float(dsr[1])),
        max_pick_range_m=float(payload.get("max_pick_range_m", 1.60)),
        bay_open_gap_m=float(payload.get("bay_open_gap_m", 0.164)),
        bay_slider_stroke_m=float(payload.get("bay_slider_stroke_m", 0.067)),
        min_clamped_width_m=float(payload.get("min_clamped_width_m", 0.030)),
        bay_slot_count=int(payload.get("bay_slot_count", 2)),
        has_active_clamp=bool(payload.get("has_active_clamp", True)),
    )


# ---------------------------------------------------------------------------
# PerceivedEntity <-> Bevy wire dict
# ---------------------------------------------------------------------------


def perceived_entity_to_bevy_wire(entity: PerceivedEntity) -> dict[str, Any]:
    """Serialize ``PerceivedEntity`` (with ``EntityAffordance``) to Bevy wire dict."""
    dist = float(entity.distance_m) if math.isfinite(entity.distance_m) else None
    aff = entity.affordance
    return {
        "schema_version": BEVY_RUA_V2_SCHEMA_VERSION,
        "kind": "perceived_entity",
        "affordance": {
            "entity_id": aff.entity_id,
            "kind": aff.kind,
            "display_label": aff.display_label,
            "color_tags": list(aff.color_tags),
            "mass_kg": float(aff.mass_kg),
            "size_m": [float(aff.size_m[0]), float(aff.size_m[1]), float(aff.size_m[2])],
            "graspable": bool(aff.graspable),
        },
        "pos_world_m": _vec3_list(entity.pos_world_m),
        "pos_local_m": _vec3_list(entity.pos_local_m),
        "distance_m": dist,
        "visible": bool(entity.visible),
        "occluded_by": entity.occluded_by,
        "in_bay_slot": entity.in_bay_slot,
        "obs_mode": entity.obs_mode,
    }


def bevy_wire_to_perceived_entity(payload: Mapping[str, Any]) -> PerceivedEntity:
    """Deserialize Bevy wire dict into ``PerceivedEntity``."""
    aff_d = payload["affordance"]
    sz = aff_d.get("size_m", [0.04, 0.04, 0.04])
    affordance = EntityAffordance(
        entity_id=str(aff_d["entity_id"]),
        kind=str(aff_d["kind"]),
        display_label=str(aff_d.get("display_label", aff_d["entity_id"])),
        color_tags=tuple(str(t) for t in aff_d.get("color_tags", ())),
        mass_kg=float(aff_d.get("mass_kg", 0.05)),
        size_m=(float(sz[0]), float(sz[1]), float(sz[2])),
        graspable=bool(aff_d.get("graspable", True)),
    )
    raw_dist = payload.get("distance_m")
    dist = math.inf if raw_dist is None else float(raw_dist)
    return PerceivedEntity(
        affordance=affordance,
        pos_world_m=_opt_vec3(payload.get("pos_world_m")),
        pos_local_m=_opt_vec3(payload.get("pos_local_m")),
        distance_m=dist,
        visible=bool(payload.get("visible", False)),
        occluded_by=str(payload.get("occluded_by", "")),
        in_bay_slot=None if payload.get("in_bay_slot") is None else int(payload["in_bay_slot"]),
        obs_mode=str(payload.get("obs_mode", "engine_assisted")),
    )


# ---------------------------------------------------------------------------
# TaskIntentPlan <-> Bevy wire dict
# ---------------------------------------------------------------------------


def task_intent_plan_to_bevy_wire(plan: TaskIntentPlan) -> dict[str, Any]:
    """Serialize ``TaskIntentPlan`` (and nested ``TaskSubgoal`` items) to Bevy wire dict."""
    return {
        "schema_version": BEVY_RUA_V2_SCHEMA_VERSION,
        "kind": "task_intent_plan",
        "task_epoch": int(plan.task_epoch),
        "raw_instruction": plan.raw_instruction,
        "subgoals": [
            {
                "subgoal_id": sg.subgoal_id,
                "op": sg.op,
                "target_query": sg.target_query,
                "target_zone": sg.target_zone,
                "constraints": list(sg.constraints),
            }
            for sg in plan.subgoals
        ],
        "forbidden_kinds": list(plan.forbidden_kinds),
        "forbidden_ids": list(plan.forbidden_ids),
        "on_complete": plan.on_complete,
        "decision_source": plan.decision_source,
    }


def bevy_wire_to_task_intent_plan(payload: Mapping[str, Any]) -> TaskIntentPlan:
    """Deserialize Bevy wire dict into ``TaskIntentPlan``."""
    subgoals = tuple(
        TaskSubgoal(
            subgoal_id=str(sg["subgoal_id"]),
            op=str(sg["op"]),
            target_query=str(sg["target_query"]),
            target_zone=str(sg.get("target_zone", "blue_bay")),
            constraints=tuple(str(c) for c in sg.get("constraints", ())),
        )
        for sg in payload.get("subgoals", ())
    )
    return TaskIntentPlan(
        task_epoch=int(payload["task_epoch"]),
        raw_instruction=str(payload.get("raw_instruction", "")),
        subgoals=subgoals,
        forbidden_kinds=tuple(str(k) for k in payload.get("forbidden_kinds", ())),
        forbidden_ids=tuple(str(i) for i in payload.get("forbidden_ids", ())),
        on_complete=str(payload.get("on_complete", "wait_here")),
        decision_source=str(payload.get("decision_source", "local_rule:parser")),
    )


# ---------------------------------------------------------------------------
# CandidateAction <-> Bevy wire dict
# ---------------------------------------------------------------------------


def candidate_action_to_bevy_wire(candidate: CandidateAction) -> dict[str, Any]:
    """Serialize ``CandidateAction`` to Bevy wire dict."""
    dist = float(candidate.distance_m) if math.isfinite(candidate.distance_m) else None
    return {
        "schema_version": BEVY_RUA_V2_SCHEMA_VERSION,
        "kind": "candidate_action",
        "candidate_id": candidate.candidate_id,
        "subgoal_id": candidate.subgoal_id,
        "entity_id": candidate.entity_id,
        "entity_kind": candidate.entity_kind,
        "display_label": candidate.display_label,
        "skill": candidate.skill,
        "target_pos_world_m": _vec3_list(candidate.target_pos_world_m),
        "bay_slot": candidate.bay_slot,
        "distance_m": dist,
        "feasible": bool(candidate.feasible),
        "reject_reasons": list(candidate.reject_reasons),
        "metadata": dict(candidate.metadata),
    }


def bevy_wire_to_candidate_action(payload: Mapping[str, Any]) -> CandidateAction:
    """Deserialize Bevy wire dict into ``CandidateAction``."""
    raw_dist = payload.get("distance_m")
    dist = math.inf if raw_dist is None else float(raw_dist)
    return CandidateAction(
        candidate_id=str(payload["candidate_id"]),
        subgoal_id=str(payload["subgoal_id"]),
        entity_id=str(payload["entity_id"]),
        entity_kind=str(payload["entity_kind"]),
        display_label=str(payload.get("display_label", payload["entity_id"])),
        skill=str(payload["skill"]),
        target_pos_world_m=_opt_vec3(payload.get("target_pos_world_m")),
        bay_slot=None if payload.get("bay_slot") is None else int(payload["bay_slot"]),
        distance_m=dist,
        feasible=bool(payload.get("feasible", False)),
        reject_reasons=tuple(str(r) for r in payload.get("reject_reasons", ())),
        metadata=dict(payload.get("metadata", {})),
    )


# ---------------------------------------------------------------------------
# MidbrainDecision <-> Bevy wire dict & Rust task::types::SkillRequest
# ---------------------------------------------------------------------------


def midbrain_decision_to_bevy_skill_request(decision: MidbrainDecision) -> dict[str, Any]:
    """Translate ``MidbrainDecision`` into exact Rust ``task::types::SkillRequest`` JSON.

    Strictly conforms to ``#[serde(tag = "skill", rename_all = "snake_case", deny_unknown_fields)]``.
    """
    act = decision.action.strip().upper()
    params = decision.params
    if act in ("REOBSERVE_SCAN", "OBSERVE", "CONTINUE"):
        return {"skill": "observe"}
    if act == "PICK_ENTITY":
        raw_profile = str(params.get("task_profile", "mobile_box")).strip().lower()
        profile = raw_profile if raw_profile in VALID_BEVY_TASK_PROFILES else "mobile_box"
        target_id = str(params.get("entity_id") or decision.selected_candidate_id or "")
        dest_id = str(
            params.get("destination_id")
            or (f"blue_bay_slot_{params['bay_slot']}" if params.get("bay_slot") is not None else "blue_bay")
        )
        return {
            "skill": "execute_task",
            "task_profile": profile,
            "target_id": target_id,
            "destination_id": dest_id,
        }
    if act == "DRIVE_APPROACH":
        return {
            "skill": "navigate_adjustment",
            "forward_mps": float(params.get("forward_mps", 0.25)),
            "lateral_mps": float(params.get("lateral_mps", 0.0)),
            "yaw_rps": float(params.get("yaw_rps", 0.0)),
            "duration_ms": int(params.get("duration_ms", 500)),
        }
    # PAUSE_HOLD, CANCEL_RELEASE, ABORT_EXPLAIN, ASK_PLAYER, COMPLETE, or unknown -> Stop
    reason = str(decision.user_message or params.get("reason") or act.lower())
    return {"skill": "stop", "reason": reason}


def bevy_skill_request_to_midbrain_decision(
    req: Mapping[str, Any],
    *,
    task_epoch: int,
    cmd_seq: int,
    obs_mode: str = "engine_assisted",
    decision_source: str = "bevy_wire",
    issued_wall_ms: int = 0,
    expires_wall_ms: int = 0,
) -> MidbrainDecision:
    """Translate a Rust ``task::types::SkillRequest`` dict into a ``MidbrainDecision``."""
    tag = str(req.get("skill", "")).strip().lower()
    if tag == "observe":
        return MidbrainDecision(
            task_epoch=task_epoch,
            cmd_seq=cmd_seq,
            decision_source=decision_source,
            obs_mode=obs_mode,
            action="REOBSERVE_SCAN",
            selected_candidate_id=None,
            skill="observe",
            params={},
            issued_wall_ms=issued_wall_ms,
            expires_wall_ms=expires_wall_ms,
        )
    if tag == "execute_task":
        profile = str(req["task_profile"])
        if profile not in VALID_BEVY_TASK_PROFILES:
            raise ValueError(f"Unsupported Bevy TaskProfile {profile!r}")
        target_id = str(req["target_id"])
        dest_id = str(req["destination_id"])
        return MidbrainDecision(
            task_epoch=task_epoch,
            cmd_seq=cmd_seq,
            decision_source=decision_source,
            obs_mode=obs_mode,
            action="PICK_ENTITY",
            selected_candidate_id=target_id or None,
            skill="execute_task",
            params={
                "task_profile": profile,
                "entity_id": target_id,
                "destination_id": dest_id,
            },
            issued_wall_ms=issued_wall_ms,
            expires_wall_ms=expires_wall_ms,
        )
    if tag == "navigate_adjustment":
        return MidbrainDecision(
            task_epoch=task_epoch,
            cmd_seq=cmd_seq,
            decision_source=decision_source,
            obs_mode=obs_mode,
            action="DRIVE_APPROACH",
            selected_candidate_id=None,
            skill="navigate_adjustment",
            params={
                "forward_mps": float(req["forward_mps"]),
                "lateral_mps": float(req["lateral_mps"]),
                "yaw_rps": float(req["yaw_rps"]),
                "duration_ms": int(req["duration_ms"]),
            },
            issued_wall_ms=issued_wall_ms,
            expires_wall_ms=expires_wall_ms,
        )
    if tag == "stop":
        reason = str(req.get("reason", "stop"))
        return MidbrainDecision(
            task_epoch=task_epoch,
            cmd_seq=cmd_seq,
            decision_source=decision_source,
            obs_mode=obs_mode,
            action="PAUSE_HOLD",
            selected_candidate_id=None,
            skill="stop",
            params={"reason": reason},
            user_message=reason,
            issued_wall_ms=issued_wall_ms,
            expires_wall_ms=expires_wall_ms,
        )
    raise ValueError(f"Unknown Bevy SkillRequest tag {tag!r}")


def midbrain_decision_to_bevy_wire(decision: MidbrainDecision) -> dict[str, Any]:
    """Serialize ``MidbrainDecision`` to lossless Bevy wire dict with embedded ``skill_request``."""
    return {
        "schema_version": BEVY_RUA_V2_SCHEMA_VERSION,
        "kind": "midbrain_decision",
        "task_epoch": int(decision.task_epoch),
        "cmd_seq": int(decision.cmd_seq),
        "decision_source": decision.decision_source,
        "obs_mode": decision.obs_mode,
        "action": decision.action,
        "selected_candidate_id": decision.selected_candidate_id,
        "skill": decision.skill,
        "params": dict(decision.params),
        "user_message": decision.user_message,
        "issued_wall_ms": int(decision.issued_wall_ms),
        "expires_wall_ms": int(decision.expires_wall_ms),
        "wall_latency_ms": float(decision.wall_latency_ms),
        "prompt_tokens": decision.prompt_tokens,
        "completion_tokens": decision.completion_tokens,
        "raw_model_output": decision.raw_model_output,
        "skill_request": midbrain_decision_to_bevy_skill_request(decision),
    }


def bevy_wire_to_midbrain_decision(payload: Mapping[str, Any]) -> MidbrainDecision:
    """Deserialize Bevy wire dict back into ``MidbrainDecision``."""
    return MidbrainDecision(
        task_epoch=int(payload["task_epoch"]),
        cmd_seq=int(payload["cmd_seq"]),
        decision_source=str(payload["decision_source"]),
        obs_mode=str(payload["obs_mode"]),
        action=str(payload["action"]),
        selected_candidate_id=(
            None if payload.get("selected_candidate_id") is None else str(payload["selected_candidate_id"])
        ),
        skill=str(payload["skill"]),
        params=dict(payload.get("params", {})),
        user_message=str(payload.get("user_message", "")),
        issued_wall_ms=int(payload.get("issued_wall_ms", 0)),
        expires_wall_ms=int(payload.get("expires_wall_ms", 0)),
        wall_latency_ms=float(payload.get("wall_latency_ms", 0.0)),
        prompt_tokens=None if payload.get("prompt_tokens") is None else int(payload["prompt_tokens"]),
        completion_tokens=(
            None if payload.get("completion_tokens") is None else int(payload["completion_tokens"])
        ),
        raw_model_output=None if payload.get("raw_model_output") is None else str(payload["raw_model_output"]),
    )


# ---------------------------------------------------------------------------
# Rust ObservationStamp & outer_protocol::ActionGoalRequest helpers
# ---------------------------------------------------------------------------


def make_bevy_observation_stamp(
    *,
    episode_id: int,
    frame_id: int,
    sim_time_s: float,
    captured_at_unix_ms: int,
) -> dict[str, int]:
    """Build exact Rust ``task::types::ObservationStamp`` dict (zero unknown fields)."""
    return {
        "episode_id": max(0, int(episode_id)),
        "frame_id": max(0, int(frame_id)),
        "sim_time_ns": max(0, int(round(float(sim_time_s) * 1e9))),
        "captured_at_unix_ms": max(0, int(captured_at_unix_ms)),
    }


def action_goal_to_bevy_outer_request(goal: ActionGoal) -> dict[str, Any]:
    """Translate ``ActionGoal`` into Rust ``goose::outer_protocol::ActionGoalRequest`` JSON."""
    if goal.skill in ("pickup", "pickup_and_clamp", "unload_and_place"):
        op = "place" if goal.skill == "unload_and_place" else "pick"
        kind: Any = {
            "Pickup": {
                "x_local": float(goal.dx_local),
                "y_local": float(goal.dy_local),
                "z_local": float(goal.ee_offset_xyz_m[2]),
                "yaw_local": float(goal.dyaw_local),
                "operation": op,
                "cargo_kind": str(goal.metadata.get("cargo_kind", "standard")),
                "grasp_toggle": op != "place",
            }
        }
        skill = "pickup"
    elif goal.skill == "standup":
        kind = "Standup"
        skill = "standup"
    else:
        target_com_height = 0.326 - 0.178 * float(goal.crouch) if goal.crouch > 0.0 else None
        kind = {
            "Waypoint": {
                "dx_local": float(goal.dx_local),
                "dy_local": float(goal.dy_local),
                "dyaw_local": float(goal.dyaw_local),
                "target_com_height": target_com_height,
                "upper_6dof": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        }
        skill = "locomotion" if goal.skill in ("flat_drive", "stairs_40", "loaded_crawl", "safe_park") else goal.skill

    return {
        "goal_id": goal.goal_id or None,
        "skill": skill,
        "kind": kind,
        "timeout_s": None if goal.timeout_s is None else float(goal.timeout_s),
    }


def bevy_outer_request_to_action_goal(req: Mapping[str, Any]) -> ActionGoal:
    """Translate Rust ``goose::outer_protocol::ActionGoalRequest`` JSON back into ``ActionGoal``."""
    skill = str(req["skill"])
    goal_id = str(req.get("goal_id") or "")
    timeout_s = None if req.get("timeout_s") is None else float(req["timeout_s"])
    kind = req["kind"]
    if kind == "Standup":
        return ActionGoal(skill="standup", goal_id=goal_id, timeout_s=timeout_s)
    if isinstance(kind, Mapping) and "Waypoint" in kind:
        wp = kind["Waypoint"]
        tch = wp.get("target_com_height")
        crouch = 0.0 if tch is None else max(0.0, min(1.0, (0.326 - float(tch)) / 0.178))
        return ActionGoal(
            skill=skill,
            goal_id=goal_id,
            dx_local=float(wp.get("dx_local", 0.0)),
            dy_local=float(wp.get("dy_local", 0.0)),
            dyaw_local=float(wp.get("dyaw_local", 0.0)),
            crouch=crouch,
            timeout_s=timeout_s,
        )
    if isinstance(kind, Mapping) and "Pickup" in kind:
        pk = kind["Pickup"]
        op = str(pk.get("operation", "pick"))
        mapped_skill = "unload_and_place" if op == "place" else "pickup"
        return ActionGoal(
            skill=mapped_skill,
            goal_id=goal_id,
            dx_local=float(pk.get("x_local", 0.0)),
            dy_local=float(pk.get("y_local", 0.0)),
            dyaw_local=float(pk.get("yaw_local", 0.0)),
            ee_offset_xyz_m=(0.0, 0.0, float(pk.get("z_local", 0.0))),
            timeout_s=timeout_s,
            metadata={"cargo_kind": str(pk.get("cargo_kind", "standard"))},
        )
    raise ValueError(f"Unsupported Bevy ActionGoalKind payload: {kind!r}")


__all__ = [
    "BEVY_RUA_V2_SCHEMA_VERSION",
    "VALID_BEVY_TASK_PROFILES",
    "action_goal_to_bevy_outer_request",
    "bevy_json_to_wire",
    "bevy_outer_request_to_action_goal",
    "bevy_skill_request_to_midbrain_decision",
    "bevy_wire_to_candidate_action",
    "bevy_wire_to_capability_manifest",
    "bevy_wire_to_containment",
    "bevy_wire_to_json",
    "bevy_wire_to_midbrain_decision",
    "bevy_wire_to_perceived_entity",
    "bevy_wire_to_task_intent_plan",
    "candidate_action_to_bevy_wire",
    "capability_manifest_to_bevy_skill_availability",
    "capability_manifest_to_bevy_wire",
    "containment_to_bevy_wire",
    "make_bevy_observation_stamp",
    "midbrain_decision_to_bevy_skill_request",
    "midbrain_decision_to_bevy_wire",
    "perceived_entity_to_bevy_wire",
    "task_intent_plan_to_bevy_wire",
]
