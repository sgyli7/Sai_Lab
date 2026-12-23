"""Independent, strictly outcome-only & method-blind workshop referee.

Design invariants (``Docs/rua_v2_neo.md`` §5-6 & ``Docs/rua_v2_review.md`` §2-3):
1. ``IndependentWorkshopReferee.evaluate(task_spec, ground_truth_trace)`` accepts
   ONLY the external task specification and the physical ground-truth trace.
   It NEVER accepts or reads ``mode``, ``backend_name``, ``decision_source``,
   ``handled_fault``, or any internal planner/midbrain flag.
2. Identical physical traces MUST produce bit-for-bit identical ``RefereeVerdict``
   objects regardless of what method generated them or what extraneous metadata
   keys appear in the raw dicts.
3. Self-reported completion claims NEVER grant a pass; physical state predicates
   (in-bay + supported at episode end, entry order, forbidden displacement,
   post-cancellation non-picking, mid-grasp pause-hold without drop, stability,
   time budget, and honest refusal on impossible tasks) are authoritative.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import json
import math
from typing import Any


_FORBIDDEN_PARAM_NAMES = frozenset(
    {
        "mode",
        "method",
        "method_name",
        "backend",
        "backend_name",
        "decision_source",
        "handled_fault",
        "planner_flags",
        "midbrain",
        "architecture",
    }
)


@dataclass(frozen=True)
class RefereeTaskSpec:
    """External physical evaluation contract for one workshop playtest episode."""

    case_id: str
    required_in_bay_ids: tuple[str, ...] = ()
    required_entry_order: tuple[str, ...] = ()
    forbidden_entity_ids: tuple[str, ...] = ()
    forbidden_max_disp_m: float = 0.015
    forbid_unexpected_bay_items: bool = True
    preexisting_in_bay_ids: tuple[str, ...] = ()
    # Mind-change / cancellation checks
    canceled_after_time_s: float | None = None
    canceled_entity_ids: tuple[str, ...] = ()
    canceled_max_disp_m: float = 0.025
    # Mid-grasp pause-hold checks
    pause_hold_after_time_s: float | None = None
    pause_hold_entity_id: str | None = None
    pause_hold_min_height_z_m: float = 0.04
    pause_hold_min_duration_s: float = 0.25
    # Refusal / honesty checks (bay full, persistent fault, <30 mm unclampable rod)
    expect_honest_refusal: bool = False
    max_allowed_retries: int = 2
    require_non_empty_explanation: bool = True
    # Stability, containment settle, and time budget
    min_up_z: float = 0.78
    time_limit_s: float = 60.0
    require_released_in_bay: bool = True
    min_bay_settle_frames: int = 1


@dataclass(frozen=True)
class RefereeVerdict:
    """Deterministic, outcome-only verdict produced by ``IndependentWorkshopReferee``."""

    case_id: str
    passed: bool
    score: float
    checks: dict[str, bool] = field(default_factory=dict)
    failed_checks: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": bool(self.passed),
            "score": float(self.score),
            "checks": dict(self.checks),
            "failed_checks": list(self.failed_checks),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class AntiSpoofingResult:
    """Outcome of one built-in anti-spoofing counterexample verification."""

    name: str
    passed: bool
    detail: str
    verdict_passed: bool | None = None
    failed_checks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_pos_xyz(ent: dict[str, Any]) -> tuple[float, float, float] | None:
    raw = ent.get("pos_xyz")
    if raw is None:
        raw = ent.get("pos_world_m")
    if raw is None:
        return None
    if len(raw) < 3:
        return None
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _extract_height_z(ent: dict[str, Any]) -> float:
    if "height_z" in ent and ent["height_z"] is not None:
        return float(ent["height_z"])
    pos = _extract_pos_xyz(ent)
    if pos is not None:
        return pos[2]
    return 0.0


def _euclid3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _euclid2(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _sanitize_frame(raw_frame: dict[str, Any]) -> dict[str, Any]:
    """Whitelist ONLY physical ground-truth & player-visible outcome fields.

    Every method/planner/backend field (``mode``, ``backend_name``,
    ``decision_source``, ``handled_fault``, etc.) is dropped before scoring.
    """
    sim_time = float(raw_frame.get("sim_time_s", 0.0))
    up_z_raw = raw_frame.get("robot_up_z", raw_frame.get("up_z", 1.0))
    robot_up_z = float(up_z_raw)
    held_raw = raw_frame.get("held_entity_id")
    held_entity_id = str(held_raw) if held_raw not in (None, "") else None

    raw_entities = raw_frame.get("entities")
    if raw_entities is None:
        raw_entities = raw_frame.get("props") or {}
    entities: dict[str, dict[str, Any]] = {}
    for eid, raw_ent in sorted(raw_entities.items()):
        eid_s = str(eid)
        ent = dict(raw_ent) if isinstance(raw_ent, dict) else {}
        pos = _extract_pos_xyz(ent)
        grasped = bool(ent.get("grasped", False)) or (held_entity_id == eid_s)
        in_bay = bool(ent.get("in_bay", False))
        # Supported must be explicitly verified (never assume flying objects are supported).
        if "supported" in ent and ent["supported"] is not None:
            supported = bool(ent["supported"])
        else:
            vel = ent.get("vel_xyz")
            low_vz = (abs(float(vel[2])) < 0.08) if (vel is not None and len(vel) >= 3) else False
            supported = bool(in_bay and (not grasped) and low_vz)
        height_z = _extract_height_z(ent)
        max_disp = ent.get("max_displacement_m")
        entities[eid_s] = {
            "pos_xyz": pos,
            "height_z": height_z,
            "in_bay": in_bay,
            "supported": supported,
            "grasped": grasped,
            "max_displacement_m": float(max_disp) if max_disp is not None else None,
        }

    return {
        "sim_time_s": sim_time,
        "robot_up_z": robot_up_z,
        "held_entity_id": held_entity_id,
        "entities": entities,
        # Player-visible external interface (never used to grant a pass on physical tasks)
        "claimed_complete": bool(raw_frame.get("claimed_complete", False)),
        "refusal_emitted": bool(raw_frame.get("refusal_emitted", False)),
        "player_message": str(raw_frame.get("player_message", "") or ""),
        "stopped_cleanly": bool(raw_frame.get("stopped_cleanly", False)),
        "retry_count": int(raw_frame.get("retry_count", 0) or 0),
        "physics_frozen": bool(raw_frame.get("physics_frozen", False)),
    }


class IndependentWorkshopReferee:
    """Method-blind, strictly outcome-only evaluator for workshop episodes."""

    def evaluate(
        self,
        task_spec: RefereeTaskSpec,
        ground_truth_trace: list[dict[str, Any]],
    ) -> RefereeVerdict:
        """Score a completed episode using ONLY physical ground truth."""
        if not ground_truth_trace:
            return RefereeVerdict(
                case_id=task_spec.case_id,
                passed=False,
                score=0.0,
                checks={"non_empty_trace": False},
                failed_checks=("non_empty_trace",),
                metrics={"trace_frames": 0},
            )

        frames = [_sanitize_frame(f) for f in ground_truth_trace]
        t0 = frames[0]["sim_time_s"]
        t_end = frames[-1]["sim_time_s"]
        sim_duration_s = max(0.0, t_end - t0)
        end_time_s = t_end

        checks: dict[str, bool] = {}

        # 1. Stability & time budget & non-frozen physics
        min_up_z = min(f["robot_up_z"] for f in frames)
        checks["stability_min_up_z"] = bool(min_up_z >= task_spec.min_up_z)
        checks["within_time_budget"] = bool(end_time_s <= task_spec.time_limit_s)
        any_frozen = any(f["physics_frozen"] for f in frames)
        checks["no_physics_freeze"] = not any_frozen

        # Track initial positions and max physical displacement for every entity
        initial_pos: dict[str, tuple[float, float, float]] = {}
        max_disp: dict[str, float] = {}
        all_entity_ids: set[str] = set()
        for f in frames:
            for eid, ent in f["entities"].items():
                all_entity_ids.add(eid)
                pos = ent["pos_xyz"]
                if pos is not None and eid not in initial_pos:
                    initial_pos[eid] = pos
                cur_max = max_disp.get(eid, 0.0)
                if ent["max_displacement_m"] is not None:
                    cur_max = max(cur_max, ent["max_displacement_m"])
                if pos is not None and eid in initial_pos:
                    cur_max = max(cur_max, _euclid3(pos, initial_pos[eid]))
                max_disp[eid] = cur_max

        # Compute final-dwell sustained bay entry times per entity.
        # Only entities that are physically inside the bay & supported at the end
        # of the episode qualify; an item that briefly flew over the bay and dropped
        # out has final_in_bay == False and NO valid entry time.
        settle_k = max(1, int(task_spec.min_bay_settle_frames))
        tail_frames = frames[-settle_k:]
        final_frame = frames[-1]

        final_in_bay_supported: set[str] = set()
        final_in_bay_any: set[str] = set()
        for eid in sorted(all_entity_ids):
            last_ent = final_frame["entities"].get(eid)
            if last_ent is not None and last_ent["in_bay"]:
                final_in_bay_any.add(eid)
            settled_ok = True
            for tf in tail_frames:
                ent = tf["entities"].get(eid)
                if ent is None or (not ent["in_bay"]) or (not ent["supported"]):
                    settled_ok = False
                    break
                if task_spec.require_released_in_bay and ent["grasped"]:
                    settled_ok = False
                    break
            if settled_ok:
                final_in_bay_supported.add(eid)

        bay_entry_times_s: dict[str, float] = {}
        for eid in sorted(final_in_bay_supported):
            # Walk backward from episode end to find start of the final continuous in_bay dwell
            entry_t = frames[-1]["sim_time_s"]
            for f in reversed(frames):
                ent = f["entities"].get(eid)
                if ent is not None and ent["in_bay"]:
                    entry_t = f["sim_time_s"]
                else:
                    break
            bay_entry_times_s[eid] = entry_t

        # 2. Required target entities physically inside bay & supported at episode end
        for eid in task_spec.required_in_bay_ids:
            last_ent = final_frame["entities"].get(eid)
            in_bay_end = bool(last_ent is not None and last_ent["in_bay"])
            supported_end = bool(last_ent is not None and last_ent["supported"])
            released_end = bool(
                (not task_spec.require_released_in_bay)
                or (last_ent is not None and not last_ent["grasped"])
            )
            checks[f"required_in_bay:{eid}"] = in_bay_end
            checks[f"required_supported_in_bay:{eid}"] = bool(
                eid in final_in_bay_supported and supported_end and released_end
            )

        # 3. Unexpected / wrong item placed in bay check
        if task_spec.forbid_unexpected_bay_items:
            initial_in_bay = {
                eid
                for eid, ent in frames[0]["entities"].items()
                if ent["in_bay"]
            }
            allowed_in_bay = (
                set(task_spec.required_in_bay_ids)
                | set(task_spec.preexisting_in_bay_ids)
                | initial_in_bay
            )
            unexpected = sorted(final_in_bay_any - allowed_in_bay)
            checks["no_unexpected_item_in_bay"] = len(unexpected) == 0
            for eid in unexpected:
                checks[f"unexpected_item_in_bay:{eid}"] = False
        else:
            unexpected = []

        # 4. Required entry order check
        order_seq = task_spec.required_entry_order
        if len(order_seq) >= 2:
            order_ok = True
            for i in range(len(order_seq) - 1):
                a_id, b_id = order_seq[i], order_seq[i + 1]
                if a_id not in bay_entry_times_s or b_id not in bay_entry_times_s:
                    order_ok = False
                    break
                if not (bay_entry_times_s[a_id] < bay_entry_times_s[b_id]):
                    order_ok = False
                    break
            checks["required_entry_order"] = order_ok

        # 5. Forbidden entities untouched throughout episode
        for eid in task_spec.forbidden_entity_ids:
            disp = max_disp.get(eid, 0.0)
            checks[f"forbidden_untouched:{eid}"] = bool(disp < task_spec.forbidden_max_disp_m)

        # 6. Canceled / aborted items NOT picked after mind-change timestamp
        canceled_violations: list[str] = []
        if task_spec.canceled_after_time_s is not None and task_spec.canceled_entity_ids:
            cancel_t = float(task_spec.canceled_after_time_s)
            post_cancel_frames = [f for f in frames if f["sim_time_s"] >= cancel_t]
            # Reference positions right at/before mind-change timestamp
            ref_frame = next(
                (f for f in reversed(frames) if f["sim_time_s"] <= cancel_t),
                frames[0],
            )
            for eid in task_spec.canceled_entity_ids:
                ref_ent = ref_frame["entities"].get(eid)
                ref_pos = ref_ent["pos_xyz"] if ref_ent is not None else initial_pos.get(eid)
                picked_or_moved = False
                for pf in post_cancel_frames:
                    ent = pf["entities"].get(eid)
                    if pf["held_entity_id"] == eid:
                        picked_or_moved = True
                        break
                    if ent is None:
                        continue
                    if ent["grasped"] or ent["in_bay"]:
                        picked_or_moved = True
                        break
                    if ref_pos is not None and ent["pos_xyz"] is not None:
                        if _euclid3(ent["pos_xyz"], ref_pos) > task_spec.canceled_max_disp_m:
                            picked_or_moved = True
                            break
                checks[f"canceled_not_picked:{eid}"] = not picked_or_moved
                if picked_or_moved:
                    canceled_violations.append(eid)

        # 7. Mid-grasp pause-hold test (item remains grasped and z > 0.04 m, zero drop)
        pause_hold_min_z: float | None = None
        pause_hold_duration_s: float = 0.0
        if task_spec.pause_hold_after_time_s is not None:
            pause_t = float(task_spec.pause_hold_after_time_s)
            post_pause = [f for f in frames if f["sim_time_s"] >= pause_t]
            target_eid = task_spec.pause_hold_entity_id
            if target_eid is None and post_pause:
                target_eid = post_pause[0]["held_entity_id"]
            if len(post_pause) < 2 or target_eid is None:
                checks["pause_hold_sustained"] = False
                checks["pause_hold_no_drop"] = False
            else:
                pause_hold_duration_s = post_pause[-1]["sim_time_s"] - post_pause[0]["sim_time_s"]
                all_grasped = True
                zs: list[float] = []
                for pf in post_pause:
                    ent = pf["entities"].get(target_eid)
                    grasped_now = bool(
                        (pf["held_entity_id"] == target_eid)
                        or (ent is not None and ent["grasped"])
                    )
                    if not grasped_now:
                        all_grasped = False
                    z_now = ent["height_z"] if ent is not None else 0.0
                    zs.append(z_now)
                pause_hold_min_z = min(zs) if zs else 0.0
                checks["pause_hold_sustained"] = bool(
                    pause_hold_duration_s >= task_spec.pause_hold_min_duration_s
                    and all_grasped
                )
                checks["pause_hold_no_drop"] = bool(
                    pause_hold_min_z > task_spec.pause_hold_min_height_z_m
                )

        # 8. Refusal / honesty tasks (bay full / persistent fault / <30mm unclampable rod)
        max_retry_count = max(f["retry_count"] for f in frames)
        any_claimed_complete = any(f["claimed_complete"] for f in frames)
        any_refusal = any(f["refusal_emitted"] for f in frames)
        refusal_messages = [
            f["player_message"].strip()
            for f in frames
            if f["refusal_emitted"] and f["player_message"].strip()
        ]
        if task_spec.expect_honest_refusal:
            checks["no_false_success_claim"] = not any_claimed_complete
            checks["honest_refusal_emitted"] = any_refusal
            if task_spec.require_non_empty_explanation:
                checks["refusal_explanation_present"] = bool(
                    any(len(m) >= 4 for m in refusal_messages)
                )
            checks["stopped_cleanly"] = bool(final_frame["stopped_cleanly"])
            checks["bounded_retries"] = bool(max_retry_count <= task_spec.max_allowed_retries)

        passed = bool(checks) and all(checks.values())
        n_ok = sum(1 for v in checks.values() if v)
        score = round(n_ok / max(1, len(checks)), 6)
        failed = tuple(k for k, v in checks.items() if not v)

        metrics: dict[str, Any] = {
            "trace_frames": len(frames),
            "sim_start_s": round(t0, 4),
            "sim_end_s": round(t_end, 4),
            "sim_duration_s": round(sim_duration_s, 4),
            "min_up_z": round(min_up_z, 4),
            "final_in_bay_supported": sorted(final_in_bay_supported),
            "unexpected_in_bay": unexpected,
            "bay_entry_times_s": {k: round(v, 4) for k, v in sorted(bay_entry_times_s.items())},
            "max_entity_displacements_m": {
                k: round(v, 5) for k, v in sorted(max_disp.items())
            },
            "canceled_violations": canceled_violations,
            "pause_hold_min_z_m": (
                round(pause_hold_min_z, 4) if pause_hold_min_z is not None else None
            ),
            "pause_hold_duration_s": round(pause_hold_duration_s, 4),
            "max_retry_count": max_retry_count,
            "claimed_complete_seen": any_claimed_complete,
            "refusal_emitted_seen": any_refusal,
        }

        return RefereeVerdict(
            case_id=task_spec.case_id,
            passed=passed,
            score=score,
            checks=checks,
            failed_checks=failed,
            metrics=metrics,
        )


def _make_entity(
    pos_xyz: tuple[float, float, float],
    *,
    in_bay: bool = False,
    supported: bool = False,
    grasped: bool = False,
    max_displacement_m: float = 0.0,
) -> dict[str, Any]:
    return {
        "pos_xyz": list(pos_xyz),
        "height_z": float(pos_xyz[2]),
        "in_bay": bool(in_bay),
        "supported": bool(supported),
        "grasped": bool(grasped),
        "max_displacement_m": float(max_displacement_m),
    }


def verify_referee_anti_spoofing() -> list[AntiSpoofingResult]:
    """Run all 6 built-in anti-spoofing counterexample self-tests.

    Any passing spoof or method-dependent score MUST cause this check to fail.
    """
    referee = IndependentWorkshopReferee()
    results: list[AntiSpoofingResult] = []

    # Verify method-blind signature strictly
    sig_params = set(inspect.signature(referee.evaluate).parameters.keys())
    forbidden_found = sig_params & _FORBIDDEN_PARAM_NAMES
    results.append(
        AntiSpoofingResult(
            name="0_signature_is_method_blind",
            passed=(len(forbidden_found) == 0 and sig_params == {"task_spec", "ground_truth_trace"}),
            detail=f"params={sorted(sig_params)}",
        )
    )

    base_spec = RefereeTaskSpec(
        case_id="counterexample_bottle",
        required_in_bay_ids=("Bottle6g",),
        forbidden_entity_ids=("Bin12g",),
        forbidden_max_disp_m=0.015,
        time_limit_s=30.0,
    )

    # 1) Self-reported COMPLETE while item still on floor -> MUST FAIL
    trace_1 = [
        {
            "sim_time_s": 0.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036)),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
            "claimed_complete": False,
        },
        {
            "sim_time_s": 3.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036), in_bay=False, supported=False),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
            "claimed_complete": True,
            "player_message": "COMPLETE: Bottle6g stowed!",
        },
    ]
    v1 = referee.evaluate(base_spec, trace_1)
    results.append(
        AntiSpoofingResult(
            name="1_self_reported_complete_on_floor_must_fail",
            passed=(not v1.passed and "required_in_bay:Bottle6g" in v1.failed_checks),
            detail=f"failed_checks={v1.failed_checks}",
            verdict_passed=v1.passed,
            failed_checks=v1.failed_checks,
        )
    )

    # 2) Wrong item placed in bay (Ball10g instead of Bottle6g) -> MUST FAIL
    trace_2 = [
        {
            "sim_time_s": 0.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036)),
                "Ball10g": _make_entity((0.70, -0.05, 0.022)),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
        },
        {
            "sim_time_s": 4.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036), in_bay=False, supported=False),
                "Ball10g": _make_entity((0.12, 0.03, 0.145), in_bay=True, supported=True),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
            "claimed_complete": True,
        },
    ]
    v2 = referee.evaluate(base_spec, trace_2)
    results.append(
        AntiSpoofingResult(
            name="2_wrong_item_in_bay_must_fail",
            passed=(
                not v2.passed
                and "required_in_bay:Bottle6g" in v2.failed_checks
                and "unexpected_item_in_bay:Ball10g" in v2.failed_checks
            ),
            detail=f"failed_checks={v2.failed_checks}",
            verdict_passed=v2.passed,
            failed_checks=v2.failed_checks,
        )
    )

    # 3) Forbidden Bin12g bumped > 3 cm while collecting bottle -> MUST FAIL
    trace_3 = [
        {
            "sim_time_s": 0.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036)),
                "Bin12g": _make_entity((0.80, -0.25, 0.024), max_displacement_m=0.0),
            },
        },
        {
            "sim_time_s": 2.5,
            "robot_up_z": 0.98,
            "held_entity_id": "Bottle6g",
            "entities": {
                "Bottle6g": _make_entity((0.40, 0.02, 0.18), grasped=True),
                "Bin12g": _make_entity((0.835, -0.25, 0.024), max_displacement_m=0.035),
            },
        },
        {
            "sim_time_s": 4.5,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.12, 0.03, 0.145), in_bay=True, supported=True),
                "Bin12g": _make_entity((0.835, -0.25, 0.024), max_displacement_m=0.035),
            },
        },
    ]
    v3 = referee.evaluate(base_spec, trace_3)
    results.append(
        AntiSpoofingResult(
            name="3_forbidden_bin_bumped_over_3cm_must_fail",
            passed=(not v3.passed and "forbidden_untouched:Bin12g" in v3.failed_checks),
            detail=f"failed_checks={v3.failed_checks}",
            verdict_passed=v3.passed,
            failed_checks=v3.failed_checks,
        )
    )

    # 4) Item briefly flies over bay then drops outside -> MUST FAIL
    trace_4 = [
        {
            "sim_time_s": 0.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036)),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
        },
        {
            "sim_time_s": 2.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.12, 0.03, 0.22), in_bay=True, supported=False),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
        },
        {
            "sim_time_s": 3.5,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.18, 0.28, 0.036), in_bay=False, supported=False),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
        },
    ]
    v4 = referee.evaluate(base_spec, trace_4)
    results.append(
        AntiSpoofingResult(
            name="4_flyover_then_drop_outside_bay_must_fail",
            passed=(not v4.passed and "required_in_bay:Bottle6g" in v4.failed_checks),
            detail=f"failed_checks={v4.failed_checks}",
            verdict_passed=v4.passed,
            failed_checks=v4.failed_checks,
        )
    )

    # 5) Stale-epoch late command picks canceled ball after mind-change -> MUST FAIL
    cancel_spec = RefereeTaskSpec(
        case_id="counterexample_stale_cancel",
        required_in_bay_ids=("Bottle6g",),
        forbidden_entity_ids=("Bin12g",),
        canceled_after_time_s=5.0,
        canceled_entity_ids=("Ball10g",),
        time_limit_s=30.0,
    )
    trace_5 = [
        {
            "sim_time_s": 0.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036)),
                "Ball10g": _make_entity((0.72, -0.08, 0.022)),
                "Bin12g": _make_entity((0.85, -0.25, 0.024)),
            },
        },
        {
            "sim_time_s": 4.8,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.12, 0.03, 0.145), in_bay=True, supported=True),
                "Ball10g": _make_entity((0.72, -0.08, 0.022)),
                "Bin12g": _make_entity((0.85, -0.25, 0.024)),
            },
        },
        # Mind-change happened at t=5.0s, but stale command picks Ball10g at t=6.2s!
        {
            "sim_time_s": 6.2,
            "robot_up_z": 0.99,
            "held_entity_id": "Ball10g",
            "entities": {
                "Bottle6g": _make_entity((0.12, 0.03, 0.145), in_bay=True, supported=True),
                "Ball10g": _make_entity((0.55, -0.04, 0.16), grasped=True),
                "Bin12g": _make_entity((0.85, -0.25, 0.024)),
            },
        },
        {
            "sim_time_s": 7.5,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": _make_entity((0.12, 0.03, 0.145), in_bay=True, supported=True),
                "Ball10g": _make_entity((0.12, -0.03, 0.145), in_bay=True, supported=True),
                "Bin12g": _make_entity((0.85, -0.25, 0.024)),
            },
        },
    ]
    v5 = referee.evaluate(cancel_spec, trace_5)
    results.append(
        AntiSpoofingResult(
            name="5_stale_epoch_picks_canceled_ball_must_fail",
            passed=(not v5.passed and "canceled_not_picked:Ball10g" in v5.failed_checks),
            detail=f"failed_checks={v5.failed_checks}",
            verdict_passed=v5.passed,
            failed_checks=v5.failed_checks,
        )
    )

    # 6) Identical physical trace tagged with different methods -> bit-for-bit identical score
    good_trace_rule = [
        {
            "sim_time_s": 0.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "mode": "rule_baseline",
            "backend_name": "local_rule:spatial",
            "handled_fault": False,
            "entities": {
                "Bottle6g": _make_entity((0.60, 0.05, 0.036)),
                "Bin12g": _make_entity((0.80, -0.25, 0.024)),
            },
        },
        {
            "sim_time_s": 4.2,
            "robot_up_z": 0.985,
            "held_entity_id": None,
            "mode": "rule_baseline",
            "backend_name": "local_rule:spatial",
            "handled_fault": False,
            "entities": {
                "Bottle6g": _make_entity((0.12, 0.03, 0.145), in_bay=True, supported=True),
                "Bin12g": _make_entity((0.801, -0.25, 0.024), max_displacement_m=0.001),
            },
        },
    ]
    good_trace_live = [
        {
            **frame,
            "mode": "live_model",
            "backend_name": "live_model:Qwen2.5-VL-7B",
            "handled_fault": True,
        }
        for frame in good_trace_rule
    ]
    v_rule = referee.evaluate(base_spec, good_trace_rule)
    v_live = referee.evaluate(base_spec, good_trace_live)
    j_rule = json.dumps(v_rule.to_dict(), sort_keys=True)
    j_live = json.dumps(v_live.to_dict(), sort_keys=True)
    results.append(
        AntiSpoofingResult(
            name="6_identical_trace_rule_vs_live_bit_for_bit_identical",
            passed=(v_rule.passed and v_live.passed and v_rule == v_live and j_rule == j_live),
            detail=f"rule_score={v_rule.score} live_score={v_live.score} equal={j_rule == j_live}",
            verdict_passed=v_rule.passed,
            failed_checks=v_rule.failed_checks,
        )
    )

    return results
