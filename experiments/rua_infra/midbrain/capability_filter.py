"""Physical & Intent Capability Filter for Level 1.5 Midbrain.

Evaluates every perceived entity against the active character's capability
manifest and the current ``TaskIntentPlan`` constraints, producing BOTH
feasible candidates and explicitly rejected candidates (with human- &
machine-readable ``reject_reasons``).

Design principles (`Docs/rua_v2_neo.md` §二–三):
- Zero hardcoded mission scripts or prop-name answers.
- Strictly engine-agnostic: operates solely on ``TaskIntentPlan``, ``obs`` dict
  (containing ``PerceivedEntity`` instances and ``ContainmentState``), and
  ``CharacterCapabilityManifest``.
- Honest physical limits: respects Sai 001's ``164 - 2*67 = 30 mm`` minimum
  closed clamp gap (``manifest.min_clamped_width_m``) and refuses unsafe
  rough-terrain locked transport of narrower items.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..core.protocol import (
    CandidateAction,
    CharacterCapabilityManifest,
    ContainmentState,
    PerceivedEntity,
    TaskIntentPlan,
    TaskSubgoal,
)

# Canonical rejection reason codes
REJECT_NOT_VISIBLE_OCCLUDED = "NOT_VISIBLE_OCCLUDED"
REJECT_FORBIDDEN_BY_INTENT = "FORBIDDEN_BY_INTENT"
REJECT_ALREADY_IN_BAY = "ALREADY_IN_BAY"
REJECT_BAY_FULL = "BAY_FULL"
REJECT_OUT_OF_RANGE = "OUT_OF_RANGE"
REJECT_UNCLAMPABLE_BELOW_30MM = "UNCLAMPABLE_BELOW_30MM"
REJECT_NOT_GRASPABLE = "NOT_GRASPABLE"
REJECT_POSE_UNKNOWN = "POSE_UNKNOWN"
REJECT_NO_APPROACH_SKILL = "NO_APPROACH_SKILL"
REJECT_NOT_IN_BAY = "NOT_IN_BAY"
REJECT_NO_UNLOAD_SKILL = "NO_UNLOAD_SKILL"

_UNLOAD_OPS = frozenset(
    {
        "unload_from_bay",
        "unload",
        "take_out",
        "place_from_bay",
        "unload_entity",
    }
)

_APPROACH_OPS = frozenset(
    {
        "approach_entity",
        "approach",
        "go_to_entity",
        "inspect",
        "drive_approach",
    }
)

_UNLOAD_SKILLS = frozenset(
    {
        "UNLOAD_ENTITY",
        "unload_entity",
        "unload_and_place",
    }
)

_STOW_OPS = frozenset(
    {
        "pick_and_stow",
        "stow",
        "pick",
        "collect",
        "fetch",
        "load",
        "transport",
        "carry",
        "pick_entity",
    }
)

_ROUGH_CONSTRAINT_MARKERS = (
    "rough",
    "locked",
    "clamp",
    "secure_transport",
    "clamped_transport",
    "崎岖",
    "颠簸",
    "锁紧",
    "夹紧",
    "越障",
)

_APPROACH_SKILLS = frozenset(
    {
        "DRIVE_APPROACH",
        "drive_approach",
        "flat_drive",
        "rough_crawl",
        "nav_drive",
        "drive",
    }
)


def _extract_containment(obs: Mapping[str, Any], slot_count: int) -> ContainmentState:
    raw = obs.get("containment")
    if isinstance(raw, ContainmentState):
        return raw
    if isinstance(raw, Mapping):
        occ_raw = raw.get("occupied_slots", (False,) * max(0, slot_count))
        occ = tuple(bool(x) for x in occ_raw)
        pf_raw = raw.get("pad_forces_n", (0.0, 0.0))
        pf = (
            (float(pf_raw[0]), float(pf_raw[1]))
            if isinstance(pf_raw, (list, tuple)) and len(pf_raw) >= 2
            else (0.0, 0.0)
        )
        return ContainmentState(
            grasped=bool(raw.get("grasped", False)),
            in_bay=bool(raw.get("in_bay", False)),
            clamped=raw.get("clamped", None),
            occupied_slots=occ,
            transport_ready=bool(raw.get("transport_ready", False)),
            pad_forces_n=pf,
        )
    return ContainmentState(occupied_slots=(False,) * max(0, slot_count))


def _resolve_occupied_slots(
    containment: ContainmentState,
    entities: Sequence[PerceivedEntity],
    slot_count: int,
) -> tuple[bool, ...]:
    if slot_count <= 0:
        return ()
    slots = [False] * slot_count
    for idx, occ in enumerate(containment.occupied_slots):
        if idx < slot_count and occ:
            slots[idx] = True
    for ent in entities:
        if ent.in_bay_slot is not None and 0 <= int(ent.in_bay_slot) < slot_count:
            slots[int(ent.in_bay_slot)] = True
    return tuple(slots)


def _requires_clamped_transport(subgoal: TaskSubgoal, obs: Mapping[str, Any]) -> bool:
    for c in subgoal.constraints:
        cl = str(c).strip().lower()
        if any(marker in cl for marker in _ROUGH_CONSTRAINT_MARKERS):
            return True
    op_l = str(subgoal.op).strip().lower()
    if any(marker in op_l for marker in ("rough", "locked", "clamp")):
        return True
    if bool(obs.get("rough_terrain", False)):
        return True
    ts = obs.get("terrain_summary")
    if isinstance(ts, Mapping):
        if bool(ts.get("rough_terrain", False)):
            return True
        max_step = float(ts.get("ahead_max_step_m", 0.0) or 0.0)
        slope_deg = abs(float(ts.get("slope_deg", 0.0) or 0.0))
        if max_step >= 0.030 or slope_deg >= 8.0:
            return True
    return False


def _subgoal_uses_bay(subgoal: TaskSubgoal) -> bool:
    op_l = str(subgoal.op).strip().lower()
    if op_l in _UNLOAD_OPS or op_l in _APPROACH_OPS:
        return False
    zone_l = str(subgoal.target_zone).strip().lower()
    if op_l in _STOW_OPS:
        return True
    if any(tok in zone_l for tok in ("bay", "cargo", "货仓", "货舱", "蓝仓", "后备箱", "车斗", "背箱", "储物仓", "储物舱")):
        return True
    return False


def _is_entity_forbidden(ent: PerceivedEntity, plan: TaskIntentPlan) -> bool:
    aff = ent.affordance
    f_ids = {str(x).strip().lower() for x in plan.forbidden_ids if str(x).strip()}
    f_kinds = {str(x).strip().lower() for x in plan.forbidden_kinds if str(x).strip()}
    if aff.entity_id.strip().lower() in f_ids:
        return True
    if aff.kind.strip().lower() in f_kinds:
        return True
    for tag in aff.color_tags:
        if str(tag).strip().lower() in f_kinds:
            return True
    return False


def resolve_forbidden_entity_ids(
    plan: TaskIntentPlan,
    entities: Sequence[PerceivedEntity],
) -> tuple[str, ...]:
    """Return concrete entity IDs currently forbidden by ``plan``."""
    out: list[str] = []
    seen: set[str] = set()
    for fid in plan.forbidden_ids:
        s = str(fid).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    for ent in entities:
        if _is_entity_forbidden(ent, plan):
            eid = ent.affordance.entity_id
            if eid not in seen:
                seen.add(eid)
                out.append(eid)
    return tuple(out)


class CapabilityCandidateGenerator:
    """Generates feasible and rejected ``CandidateAction`` items for a subgoal."""

    def __init__(self, *, max_approach_range_m: float = 16.0) -> None:
        self.max_approach_range_m = float(max_approach_range_m)

    @staticmethod
    def _has_approach_skill(manifest: CharacterCapabilityManifest) -> bool:
        if not manifest.skills:
            return True
        return any(s in _APPROACH_SKILLS or "drive" in s.lower() or "approach" in s.lower() for s in manifest.skills)

    @staticmethod
    def _has_unload_skill(manifest: CharacterCapabilityManifest) -> bool:
        if not manifest.skills:
            return True
        return any(s in _UNLOAD_SKILLS or "unload" in s.lower() for s in manifest.skills)

    def generate(
        self,
        plan: TaskIntentPlan,
        obs: Mapping[str, Any],
        manifest: CharacterCapabilityManifest,
        *,
        subgoal: TaskSubgoal | None = None,
    ) -> list[CandidateAction]:
        """Evaluate every ``PerceivedEntity`` in ``obs`` and emit all candidates.

        Returns both feasible and infeasible candidates so Level 1.5 Midbrain
        and audit logs can explain *why* each entity was selected or pruned.
        """
        active_sg = subgoal
        if active_sg is None:
            if not plan.subgoals:
                return []
            active_sg = plan.subgoals[0]

        raw_entities = obs.get("entities", ())
        entities: list[PerceivedEntity] = [
            e for e in raw_entities if isinstance(e, PerceivedEntity)
        ]
        containment = _extract_containment(obs, manifest.bay_slot_count)
        occupied_slots = _resolve_occupied_slots(containment, entities, manifest.bay_slot_count)
        free_slot: int | None = None
        for idx, is_occ in enumerate(occupied_slots):
            if not is_occ:
                free_slot = idx
                break

        is_unload = str(active_sg.op).strip().lower() in _UNLOAD_OPS
        if is_unload:
            can_unload = self._has_unload_skill(manifest)
            candidates = []
            for raw_idx, ent in enumerate(entities):
                aff = ent.affordance
                min_width_m = min(float(aff.size_m[0]), float(aff.size_m[1]))
                clampable_in_bay = (
                    bool(manifest.has_active_clamp)
                    and (min_width_m >= float(manifest.min_clamped_width_m) - 1e-9)
                )
                unload_rejects: list[str] = []
                if ent.in_bay_slot is None:
                    unload_rejects.append(REJECT_NOT_IN_BAY)
                if _is_entity_forbidden(ent, plan):
                    unload_rejects.append(REJECT_FORBIDDEN_BY_INTENT)
                if not can_unload:
                    unload_rejects.append(REJECT_NO_UNLOAD_SKILL)

                common_meta: dict[str, Any] = {
                    "color_tags": list(aff.color_tags),
                    "mass_kg": float(aff.mass_kg),
                    "size_m": [float(v) for v in aff.size_m],
                    "min_width_m": float(min_width_m),
                    "clampable_in_bay": bool(clampable_in_bay),
                    "requires_clamped_transport": False,
                    "visible": bool(ent.visible),
                    "occluded_by": str(ent.occluded_by),
                    "pos_local_m": [float(v) for v in ent.pos_local_m] if ent.pos_local_m is not None else None,
                    "obs_mode": str(ent.obs_mode),
                    "in_bay_slot": ent.in_bay_slot,
                    "raw_entity_index": raw_idx,
                }
                candidates.append(
                    CandidateAction(
                        candidate_id=f"cand_{active_sg.subgoal_id}_{aff.entity_id}_unload",
                        subgoal_id=active_sg.subgoal_id,
                        entity_id=aff.entity_id,
                        entity_kind=aff.kind,
                        display_label=aff.display_label,
                        skill="UNLOAD_ENTITY",
                        target_pos_world_m=ent.pos_world_m,
                        bay_slot=ent.in_bay_slot,
                        distance_m=float(ent.distance_m),
                        feasible=(len(unload_rejects) == 0),
                        reject_reasons=tuple(unload_rejects),
                        metadata=common_meta,
                    )
                )

            candidates.sort(
                key=lambda c: (
                    0 if c.feasible else 1,
                    0 if c.bay_slot is not None else 1,
                    int(c.bay_slot) if c.bay_slot is not None else 99,
                    c.entity_id,
                )
            )
            return candidates

        is_approach = str(active_sg.op).strip().lower() in _APPROACH_OPS
        if is_approach:
            can_approach = self._has_approach_skill(manifest)
            candidates = []
            for raw_idx, ent in enumerate(entities):
                aff = ent.affordance
                min_width_m = min(float(aff.size_m[0]), float(aff.size_m[1]))
                has_pose = (ent.pos_world_m is not None) or (ent.pos_local_m is not None)
                approach_rejects: list[str] = []
                if not ent.visible:
                    approach_rejects.append(REJECT_NOT_VISIBLE_OCCLUDED)
                if _is_entity_forbidden(ent, plan):
                    approach_rejects.append(REJECT_FORBIDDEN_BY_INTENT)
                if ent.in_bay_slot is not None:
                    approach_rejects.append(REJECT_ALREADY_IN_BAY)
                if ent.visible and not has_pose:
                    approach_rejects.append(REJECT_POSE_UNKNOWN)
                if not can_approach:
                    approach_rejects.append(REJECT_NO_APPROACH_SKILL)
                dist_m = float(ent.distance_m)
                if math.isfinite(dist_m) and dist_m > self.max_approach_range_m:
                    approach_rejects.append(REJECT_OUT_OF_RANGE)

                common_meta = {
                    "color_tags": list(aff.color_tags),
                    "mass_kg": float(aff.mass_kg),
                    "size_m": [float(v) for v in aff.size_m],
                    "min_width_m": float(min_width_m),
                    "clampable_in_bay": bool(
                        manifest.has_active_clamp
                        and (min_width_m >= float(manifest.min_clamped_width_m) - 1e-9)
                    ),
                    "requires_clamped_transport": False,
                    "visible": bool(ent.visible),
                    "occluded_by": str(ent.occluded_by),
                    "pos_local_m": [float(v) for v in ent.pos_local_m] if ent.pos_local_m is not None else None,
                    "obs_mode": str(ent.obs_mode),
                    "in_bay_slot": ent.in_bay_slot,
                    "raw_entity_index": raw_idx,
                }
                candidates.append(
                    CandidateAction(
                        candidate_id=f"cand_{active_sg.subgoal_id}_{aff.entity_id}_approach",
                        subgoal_id=active_sg.subgoal_id,
                        entity_id=aff.entity_id,
                        entity_kind=aff.kind,
                        display_label=aff.display_label,
                        skill="DRIVE_APPROACH",
                        target_pos_world_m=ent.pos_world_m,
                        bay_slot=None,
                        distance_m=dist_m,
                        feasible=(len(approach_rejects) == 0),
                        reject_reasons=tuple(approach_rejects),
                        metadata=common_meta,
                    )
                )

            candidates.sort(
                key=lambda c: (
                    0 if c.feasible else 1,
                    float(c.distance_m),
                    c.entity_id,
                )
            )
            return candidates

        uses_bay = _subgoal_uses_bay(active_sg)
        bay_is_full = uses_bay and manifest.bay_slot_count > 0 and (free_slot is None)
        req_clamped = _requires_clamped_transport(active_sg, obs)
        can_approach = self._has_approach_skill(manifest)

        candidates: list[CandidateAction] = []
        for raw_idx, ent in enumerate(entities):
            aff = ent.affordance
            min_width_m = min(float(aff.size_m[0]), float(aff.size_m[1]))
            clampable_in_bay = (
                bool(manifest.has_active_clamp)
                and (min_width_m >= float(manifest.min_clamped_width_m) - 1e-9)
            )
            has_pose = (ent.pos_world_m is not None) or (ent.pos_local_m is not None)

            base_rejects: list[str] = []
            if not ent.visible:
                base_rejects.append(REJECT_NOT_VISIBLE_OCCLUDED)
            if _is_entity_forbidden(ent, plan):
                base_rejects.append(REJECT_FORBIDDEN_BY_INTENT)
            if ent.in_bay_slot is not None:
                base_rejects.append(REJECT_ALREADY_IN_BAY)
            if not aff.graspable:
                base_rejects.append(REJECT_NOT_GRASPABLE)
            if bay_is_full and ent.in_bay_slot is None:
                base_rejects.append(REJECT_BAY_FULL)
            if req_clamped and manifest.has_active_clamp and (min_width_m < float(manifest.min_clamped_width_m) - 1e-9):
                base_rejects.append(REJECT_UNCLAMPABLE_BELOW_30MM)
            if ent.visible and not has_pose:
                base_rejects.append(REJECT_POSE_UNKNOWN)

            common_meta: dict[str, Any] = {
                "color_tags": list(aff.color_tags),
                "mass_kg": float(aff.mass_kg),
                "size_m": [float(v) for v in aff.size_m],
                "min_width_m": float(min_width_m),
                "clampable_in_bay": bool(clampable_in_bay),
                "requires_clamped_transport": bool(req_clamped),
                "visible": bool(ent.visible),
                "occluded_by": str(ent.occluded_by),
                "pos_local_m": [float(v) for v in ent.pos_local_m] if ent.pos_local_m is not None else None,
                "obs_mode": str(ent.obs_mode),
                "in_bay_slot": ent.in_bay_slot,
                "raw_entity_index": raw_idx,
            }

            dist_m = float(ent.distance_m)
            out_of_pick_range = math.isfinite(dist_m) and (dist_m > float(manifest.max_pick_range_m))

            if out_of_pick_range:
                # 1. Direct PICK_ENTITY is explicitly infeasible (OUT_OF_RANGE)
                pick_rejects = tuple([*base_rejects, REJECT_OUT_OF_RANGE])
                candidates.append(
                    CandidateAction(
                        candidate_id=f"cand_{active_sg.subgoal_id}_{aff.entity_id}_pick",
                        subgoal_id=active_sg.subgoal_id,
                        entity_id=aff.entity_id,
                        entity_kind=aff.kind,
                        display_label=aff.display_label,
                        skill="PICK_ENTITY",
                        target_pos_world_m=ent.pos_world_m,
                        bay_slot=free_slot if uses_bay else None,
                        distance_m=dist_m,
                        feasible=False,
                        reject_reasons=pick_rejects,
                        metadata=dict(common_meta),
                    )
                )

                # 2. DRIVE_APPROACH is feasible if reachable via approach and no other blocker applies
                approach_rejects = list(base_rejects)
                if not can_approach:
                    approach_rejects.append(REJECT_NO_APPROACH_SKILL)
                if dist_m > self.max_approach_range_m:
                    approach_rejects.append(REJECT_OUT_OF_RANGE)

                candidates.append(
                    CandidateAction(
                        candidate_id=f"cand_{active_sg.subgoal_id}_{aff.entity_id}_approach",
                        subgoal_id=active_sg.subgoal_id,
                        entity_id=aff.entity_id,
                        entity_kind=aff.kind,
                        display_label=aff.display_label,
                        skill="DRIVE_APPROACH",
                        target_pos_world_m=ent.pos_world_m,
                        bay_slot=free_slot if uses_bay else None,
                        distance_m=dist_m,
                        feasible=(len(approach_rejects) == 0),
                        reject_reasons=tuple(approach_rejects),
                        metadata=dict(common_meta),
                    )
                )
            else:
                # Within direct pick range -> evaluate PICK_ENTITY
                pick_rejects = tuple(base_rejects)
                candidates.append(
                    CandidateAction(
                        candidate_id=f"cand_{active_sg.subgoal_id}_{aff.entity_id}_pick",
                        subgoal_id=active_sg.subgoal_id,
                        entity_id=aff.entity_id,
                        entity_kind=aff.kind,
                        display_label=aff.display_label,
                        skill="PICK_ENTITY",
                        target_pos_world_m=ent.pos_world_m,
                        bay_slot=free_slot if uses_bay else None,
                        distance_m=dist_m,
                        feasible=(len(pick_rejects) == 0),
                        reject_reasons=pick_rejects,
                        metadata=dict(common_meta),
                    )
                )

        # Deterministic ordering: feasible first, then ascending distance, then entity_id
        candidates.sort(
            key=lambda c: (
                0 if c.feasible else 1,
                0 if c.skill == "PICK_ENTITY" else 1,
                float(c.distance_m),
                c.entity_id,
            )
        )
        return candidates
