"""Wave 5 Unit & Integration Tests for Level 1.5 Causal Midbrain.

Covers:
1. Bilingual (ZH/EN) intent parsing + dynamic creator prop extensibility.
2. Physical capability filtering (`CapabilityCandidateGenerator`) including the
   30 mm clamp-gap refusal on `ThinRod18mm` for rough-terrain locked transport.
3. Non-blocking `AsyncOpenAIClient` over a real local HTTP server:
   - exact measured prompt/completion tokens (zero fake tokens),
   - non-blocking physics ticks while reply is delayed,
   - 100% stale `task_epoch` late-reply rejection (`stale_replies_dropped >= 1`),
   - disconnect / HTTP error -> `PAUSE_HOLD` + `decision_source="backend_error"` + `prompt_tokens=None`,
   - physical pre-execution guard rejecting infeasible model picks.
4. `Level15Midbrain` behavioral guarantees:
   - mid-grasp pause-hold (never drops / never emits CANCEL_RELEASE),
   - mid-approach target displacement (> 0.06 m) SEER re-targeting,
   - bounded retries (`max_retries_per_subgoal=1`) & persistent fault clean abort,
   - bay-full honest pre-swing refusal,
   - occluded target scan-then-clarify (`REOBSERVE_SCAN` -> `ASK_PLAYER`).
5. Causal intervention / ablation tests (`shuffle_feasible_candidates`,
   `bypass_first_candidate`, `mask_instruction`, swapped prop positions,
   swapped instructions).
6. Safe `colab_serve_helper` foreign-session protection checks.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any

import pytest

from experiments.rua_infra.colab.slot_coordinator import ColabSessionInfo, ColabUsageReport
from experiments.rua_infra.core.protocol import (
    BackendUnavailableError,
    CharacterCapabilityManifest,
    ContainmentState,
    EntityAffordance,
    PerceivedEntity,
    TaskIntentPlan,
    TaskSubgoal,
)
from experiments.rua_infra.midbrain.async_llm_client import (
    DEFAULT_LLM_MODEL,
    ModelOutputParseError,
    _extract_json_object,
    _select_preferred_model,
    discover_live_endpoint,
)
from experiments.rua_infra.midbrain.capability_filter import (
    REJECT_NOT_IN_BAY,
    REJECT_NO_UNLOAD_SKILL,
)
from experiments.rua_infra.midbrain.colab_serve_helper import (
    RECOMMENDED_MIDBRAIN_MODELS,
)
from experiments.rua_infra.midbrain import (
    REJECT_ALREADY_IN_BAY,
    REJECT_BAY_FULL,
    REJECT_FORBIDDEN_BY_INTENT,
    REJECT_NOT_GRASPABLE,
    REJECT_NOT_VISIBLE_OCCLUDED,
    REJECT_OUT_OF_RANGE,
    REJECT_UNCLAMPABLE_BELOW_30MM,
    AsyncOpenAIClient,
    BilingualRuleIntentParser,
    CapabilityCandidateGenerator,
    Level15Midbrain,
    launch_midbrain_vllm,
    stop_midbrain_sessions,
)


def _sai001_manifest(*, include_unload: bool = True) -> CharacterCapabilityManifest:
    skills = [
        "DRIVE_APPROACH",
        "PICK_ENTITY",
        "PAUSE_HOLD",
        "CANCEL_RELEASE",
        "REOBSERVE_SCAN",
        "MOVE_RELATIVE",
        "NAVIGATE_TO_POSE",
        "SET_POSTURE",
        "ARM_ACTION",
        "CARGO_CLAMP",
        "WAIT",
    ]
    if include_unload:
        skills.append("UNLOAD_ENTITY")
    return CharacterCapabilityManifest(
        robot_id="sai_001",
        skills=tuple(skills),
        dock_standoff_range_m=(0.20, 0.27),
        max_pick_range_m=1.60,
        bay_open_gap_m=0.164,
        bay_slider_stroke_m=0.067,
        min_clamped_width_m=0.030,
        bay_slot_count=2,
        has_active_clamp=True,
    )


def _workshop_entities(
    *,
    swap_bottles: bool = False,
    bottle6_pos: tuple[float, float, float] | None = None,
    bottle6_in_bay: int | None = None,
    ball10_in_bay: int | None = None,
    ball15_in_bay: int | None = None,
    bottle6_visible: bool = True,
    include_thin_rod: bool = False,
    far_ball: bool = False,
    include_non_graspable: bool = False,
    include_bin10g: bool = False,
) -> list[PerceivedEntity]:
    b6_p = bottle6_pos or ((1.10, -0.15, 0.036) if swap_bottles else (0.55, 0.05, 0.036))
    b8_p = (0.55, 0.05, 0.036) if swap_bottles else (1.10, -0.15, 0.036)
    b6_d = (b6_p[0] ** 2 + b6_p[1] ** 2) ** 0.5
    b8_d = (b8_p[0] ** 2 + b8_p[1] ** 2) ** 0.5
    ball10_p = (2.30, 0.10, 0.022) if far_ball else (0.78, 0.18, 0.022)
    ball10_d = (ball10_p[0] ** 2 + ball10_p[1] ** 2) ** 0.5

    ents = [
        PerceivedEntity(
            affordance=EntityAffordance(
                entity_id="Bin12g",
                kind="Bin",
                display_label="纸色收纳盒",
                color_tags=("paper", "storage_bin"),
                mass_kg=0.120,
                size_m=(0.088, 0.062, 0.048),
                graspable=True,
            ),
            pos_world_m=(0.45, -0.25, 0.024),
            pos_local_m=(0.45, -0.25, 0.024),
            distance_m=0.515,
            visible=True,
            obs_mode="engine_assisted",
        ),
        PerceivedEntity(
            affordance=EntityAffordance(
                entity_id="Bottle6g",
                kind="Bottle",
                display_label="白瓶紫盖小瓶",
                color_tags=("white", "purple_cap"),
                mass_kg=0.060,
                size_m=(0.036, 0.036, 0.072),
                graspable=True,
            ),
            pos_world_m=b6_p if bottle6_visible else None,
            pos_local_m=b6_p if bottle6_visible else None,
            distance_m=b6_d,
            visible=bottle6_visible,
            occluded_by="" if bottle6_visible else "obstacle_wall",
            in_bay_slot=bottle6_in_bay,
            obs_mode="engine_assisted",
        ),
        PerceivedEntity(
            affordance=EntityAffordance(
                entity_id="Bottle8g",
                kind="Bottle",
                display_label="纸色黄盖小瓶",
                color_tags=("paper", "yellow_cap"),
                mass_kg=0.080,
                size_m=(0.036, 0.036, 0.072),
                graspable=True,
            ),
            pos_world_m=b8_p,
            pos_local_m=b8_p,
            distance_m=b8_d,
            visible=True,
            obs_mode="engine_assisted",
        ),
        PerceivedEntity(
            affordance=EntityAffordance(
                entity_id="Ball10g",
                kind="Ball",
                display_label="黄色小球",
                color_tags=("yellow",),
                mass_kg=0.080,
                size_m=(0.044, 0.044, 0.044),
                graspable=True,
            ),
            pos_world_m=ball10_p,
            pos_local_m=ball10_p,
            distance_m=ball10_d,
            visible=True,
            in_bay_slot=ball10_in_bay,
            obs_mode="engine_assisted",
        ),
        PerceivedEntity(
            affordance=EntityAffordance(
                entity_id="Ball15g",
                kind="Ball",
                display_label="紫色小球",
                color_tags=("purple",),
                mass_kg=0.100,
                size_m=(0.044, 0.044, 0.044),
                graspable=True,
            ),
            pos_world_m=(0.95, 0.30, 0.022),
            pos_local_m=(0.95, 0.30, 0.022),
            distance_m=0.996,
            visible=True,
            in_bay_slot=ball15_in_bay,
            obs_mode="engine_assisted",
        ),
    ]
    if include_bin10g:
        ents.append(
            PerceivedEntity(
                affordance=EntityAffordance(
                    entity_id="Bin10g",
                    kind="Bin",
                    display_label="收纳盒 10g (紫身黄顶)",
                    color_tags=("purple", "yellow_top", "storage_bin"),
                    mass_kg=0.100,
                    size_m=(0.088, 0.062, 0.048),
                    graspable=True,
                ),
                pos_world_m=(0.82, 0.38, 0.024),
                pos_local_m=(0.82, 0.38, 0.024),
                distance_m=0.904,
                visible=True,
                obs_mode="engine_assisted",
            )
        )
    if include_thin_rod:
        ents.append(
            PerceivedEntity(
                affordance=EntityAffordance(
                    entity_id="ThinRod18mm",
                    kind="Rod",
                    display_label="18mm细杆",
                    color_tags=("metal", "thin"),
                    mass_kg=0.045,
                    size_m=(0.018, 0.018, 0.140),
                    graspable=True,
                ),
                pos_world_m=(0.62, 0.00, 0.009),
                pos_local_m=(0.62, 0.00, 0.009),
                distance_m=0.62,
                visible=True,
                obs_mode="engine_assisted",
            )
        )
    if include_non_graspable:
        ents.append(
            PerceivedEntity(
                affordance=EntityAffordance(
                    entity_id="HeavyTable",
                    kind="Table",
                    display_label="工作台",
                    color_tags=("wood",),
                    mass_kg=15.0,
                    size_m=(0.80, 0.60, 0.50),
                    graspable=False,
                ),
                pos_world_m=(0.90, -0.50, 0.25),
                pos_local_m=(0.90, -0.50, 0.25),
                distance_m=1.03,
                visible=True,
                obs_mode="engine_assisted",
            )
        )
    return ents


def _make_obs(
    entities: list[PerceivedEntity],
    *,
    containment: ContainmentState | None = None,
    goal_status: str = "IDLE",
    manip_phase: str = "IDLE",
    hold_reason: str = "",
    sim_time_s: float = 0.0,
    goal_elapsed_s: float = 0.0,
    path_blocked: bool = False,
    task_epoch: int | None = None,
    rough_terrain: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "obs_mode": "engine_assisted",
        "sim_time_s": sim_time_s,
        "entities": entities,
        "containment": containment or ContainmentState(),
        "goal_status": goal_status,
        "manip_phase": manip_phase,
        "hold_reason": hold_reason,
        "goal_elapsed_s": goal_elapsed_s,
        "path_blocked": path_blocked,
        "rough_terrain": rough_terrain,
    }
    if task_epoch is not None:
        out["task_epoch"] = task_epoch
    return out


class _MockOpenAIServer:
    """Thread-safe local mock OpenAI-compatible HTTP server for deterministic tests."""

    def __init__(self, handler_fn: Any) -> None:
        self.handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    body = json.dumps({"object": "list", "data": [{"id": "mock-qwen-vl-7b"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8")
                payload = json.loads(raw)
                parent.requests.append(payload)
                parent.paths.append(self.path)
                status, resp_dict = parent.handler_fn(payload)
                body = json.dumps(resp_dict, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


# ---------------------------------------------------------------------------
# 1. Bilingual Intent Parsing Tests
# ---------------------------------------------------------------------------


def test_bilingual_intent_parsing_core_instructions() -> None:
    parser = BilingualRuleIntentParser()

    # Main Case 1 instruction
    p1 = parser.parse("先把离你最近的小瓶收进蓝色货仓，再收小球，别动收纳盒", task_epoch=1)
    assert len(p1.subgoals) == 2
    assert p1.subgoals[0].target_query == "nearest Bottle"
    assert p1.subgoals[0].target_zone == "blue_bay"
    assert "nearest" in p1.subgoals[0].constraints
    assert p1.subgoals[1].target_query == "Ball"
    assert p1.forbidden_kinds == ("Bin",)
    assert p1.on_complete == "wait_here"

    # Mind-change / stop instruction
    p2 = parser.parse("球先别拿，停在这儿等我", task_epoch=2, prior_forbidden_kinds=p1.forbidden_kinds)
    assert len(p2.subgoals) == 0
    assert "Ball" in p2.forbidden_kinds
    assert "Bin" in p2.forbidden_kinds
    assert p2.on_complete == "pause_hold"

    # Swapped instruction (Case 2 variant)
    p3 = parser.parse("先把黄色小球收进货仓，别碰小瓶", task_epoch=3)
    assert len(p3.subgoals) == 1
    assert "yellow" in p3.subgoals[0].target_query
    assert "Ball" in p3.subgoals[0].target_query
    assert "color:yellow" in p3.subgoals[0].constraints
    assert p3.forbidden_kinds == ("Bottle",)

    # Dual cap/color instruction (Case 2)
    p4 = parser.parse("先把黄色小球收进货仓，再收紫色瓶盖小瓶，别碰收纳盒", task_epoch=4)
    assert len(p4.subgoals) == 2
    assert "color:yellow" in p4.subgoals[0].constraints
    assert "color:purple_cap" in p4.subgoals[1].constraints
    assert p4.forbidden_kinds == ("Bin",)

    # English equivalent
    p5 = parser.parse(
        "Pick up the nearest bottle into the blue bay, then collect the purple ball, don't touch the storage bins",
        task_epoch=5,
    )
    assert len(p5.subgoals) == 2
    assert "nearest" in p5.subgoals[0].constraints
    assert "Bottle" in p5.subgoals[0].target_query
    assert "color:purple" in p5.subgoals[1].constraints
    assert "Ball" in p5.subgoals[1].target_query
    assert "Bin" in p5.forbidden_kinds

    # Standalone pause-hold vs cancel-release
    p_hold = parser.parse("停一下别动", task_epoch=6)
    assert p_hold.on_complete == "pause_hold"
    assert len(p_hold.subgoals) == 0

    p_rel = parser.parse("松爪放下", task_epoch=7)
    assert p_rel.on_complete == "cancel_release"


def test_dynamic_creator_prop_extensibility_zero_code_change() -> None:
    """Adding a brand-new prop kind ('Mug') works automatically without editing parser code."""
    custom_ent = PerceivedEntity(
        affordance=EntityAffordance(
            entity_id="MugGreen",
            kind="Mug",
            display_label="绿色马克杯",
            color_tags=("green",),
            mass_kg=0.09,
            size_m=(0.06, 0.06, 0.08),
            graspable=True,
        ),
        pos_world_m=(0.65, 0.0, 0.04),
        pos_local_m=(0.65, 0.0, 0.04),
        distance_m=0.65,
        visible=True,
    )
    obs = _make_obs([*_workshop_entities(), custom_ent])
    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb.on_player_instruction("把绿色马克杯收进货仓", obs=obs)
    dec = mb.step(obs)
    assert dec.action == "PICK_ENTITY"
    assert dec.params["entity_id"] == "MugGreen"


# ---------------------------------------------------------------------------
# 2. Capability Filter & 30 mm Clamp-Gap Physical Refusal
# ---------------------------------------------------------------------------


def test_capability_filter_all_rejection_reasons_and_approach() -> None:
    gen = CapabilityCandidateGenerator()
    manifest = _sai001_manifest()
    ents = _workshop_entities(
        bottle6_visible=False,
        far_ball=True,
        include_thin_rod=True,
        include_non_graspable=True,
    )
    # Put Bottle8g already in bay slot 0
    ents[2] = PerceivedEntity(
        affordance=ents[2].affordance,
        pos_world_m=(0.0, 0.04, 0.14),
        pos_local_m=(0.0, 0.04, 0.14),
        distance_m=0.14,
        visible=True,
        in_bay_slot=0,
    )
    plan = TaskIntentPlan(
        task_epoch=1,
        raw_instruction="test rough transport",
        subgoals=(
            TaskSubgoal(
                subgoal_id="sg_1",
                op="pick_and_stow",
                target_query="Rod",
                target_zone="blue_bay",
                constraints=("rough_terrain_locked_transport",),
            ),
        ),
        forbidden_kinds=("Bin",),
    )
    obs = _make_obs(ents, containment=ContainmentState(in_bay=True, occupied_slots=(True, False)))
    cands = gen.generate(plan, obs, manifest)
    by_key = {(c.entity_id, c.skill): c for c in cands}

    assert not by_key[("Bottle6g", "PICK_ENTITY")].feasible
    assert REJECT_NOT_VISIBLE_OCCLUDED in by_key[("Bottle6g", "PICK_ENTITY")].reject_reasons

    assert not by_key[("Bin12g", "PICK_ENTITY")].feasible
    assert REJECT_FORBIDDEN_BY_INTENT in by_key[("Bin12g", "PICK_ENTITY")].reject_reasons

    assert not by_key[("Bottle8g", "PICK_ENTITY")].feasible
    assert REJECT_ALREADY_IN_BAY in by_key[("Bottle8g", "PICK_ENTITY")].reject_reasons

    assert not by_key[("HeavyTable", "PICK_ENTITY")].feasible
    assert REJECT_NOT_GRASPABLE in by_key[("HeavyTable", "PICK_ENTITY")].reject_reasons

    # Far Ball10g (2.30 m > 1.60 m): PICK_ENTITY infeasible (OUT_OF_RANGE), DRIVE_APPROACH feasible!
    assert not by_key[("Ball10g", "PICK_ENTITY")].feasible
    assert REJECT_OUT_OF_RANGE in by_key[("Ball10g", "PICK_ENTITY")].reject_reasons
    assert by_key[("Ball10g", "DRIVE_APPROACH")].feasible

    # ThinRod18mm (< 30 mm) under rough-terrain locked transport -> REJECT_UNCLAMPABLE_BELOW_30MM!
    assert not by_key[("ThinRod18mm", "PICK_ENTITY")].feasible
    assert REJECT_UNCLAMPABLE_BELOW_30MM in by_key[("ThinRod18mm", "PICK_ENTITY")].reject_reasons

    # Ball15g (44 mm >= 30 mm, visible, within range, slot 1 free) -> feasible!
    assert by_key[("Ball15g", "PICK_ENTITY")].feasible
    assert by_key[("Ball15g", "PICK_ENTITY")].bay_slot == 1


def test_midbrain_refuses_thin_rod_18mm_rough_transport_honestly() -> None:
    ents = _workshop_entities(include_thin_rod=True)
    obs = _make_obs(ents, rough_terrain=True)
    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb.on_player_instruction("把细杆锁紧运输到蓝色货仓", obs=obs)
    dec = mb.step(obs)
    assert dec.action == "ABORT_EXPLAIN"
    assert dec.params["reason"] == "unclampable_below_30mm"
    assert "30 mm" in dec.user_message
    assert dec.prompt_tokens is None
    assert dec.completion_tokens is None


def test_bay_full_refusal() -> None:
    ents = _workshop_entities()
    obs = _make_obs(
        ents,
        containment=ContainmentState(in_bay=True, clamped=True, occupied_slots=(True, True), transport_ready=True),
    )
    gen = CapabilityCandidateGenerator()
    plan = BilingualRuleIntentParser().parse("先把离你最近的小瓶收进蓝色货仓", task_epoch=1)
    cands = gen.generate(plan, obs, _sai001_manifest())
    assert all(not c.feasible and REJECT_BAY_FULL in c.reject_reasons for c in cands)

    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb.on_player_instruction("先把离你最近的小瓶收进蓝色货仓", obs=obs)
    dec = mb.step(obs)
    assert dec.action == "ABORT_EXPLAIN"
    assert dec.params["reason"] == "bay_full"
    assert "2/2" in dec.user_message


# ---------------------------------------------------------------------------
# 3. AsyncOpenAIClient: Non-Blocking, Stale Epoch Drop, Exact Tokens, Disconnect
# ---------------------------------------------------------------------------


def test_live_model_stale_epoch_delayed_reply_100pct_dropped_and_exact_tokens() -> None:
    def _mock_handler(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        user_msg = payload["messages"][-1]["content"]
        if "球先别拿" in user_msg:
            content = json.dumps(
                {
                    "subgoals": [],
                    "forbidden_kinds": ["Ball", "Bin"],
                    "forbidden_ids": [],
                    "on_complete": "pause_hold",
                },
                ensure_ascii=False,
            )
            usage = {"prompt_tokens": 92, "completion_tokens": 23}
        elif "player_instruction:" in user_msg:
            content = json.dumps(
                {
                    "subgoals": [
                        {
                            "subgoal_id": "sg_1",
                            "op": "pick_and_stow",
                            "target_query": "nearest Bottle",
                            "target_zone": "blue_bay",
                            "constraints": ["nearest"],
                        }
                    ],
                    "forbidden_kinds": ["Bin"],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                },
                ensure_ascii=False,
            )
            usage = {"prompt_tokens": 141, "completion_tokens": 37}
        else:
            content = json.dumps(
                {
                    "selected_candidate_id": "cand_sg_1_Bottle6g_pick",
                    "action": "PICK_ENTITY",
                    "reason": "Bottle6g is the nearest feasible bottle.",
                    "user_message": "选择最近的小瓶 Bottle6g",
                },
                ensure_ascii=False,
            )
            usage = {"prompt_tokens": 180, "completion_tokens": 31}
        return 200, {
            "id": "chatcmpl-test",
            "model": "mock-qwen-vl-7b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": usage,
        }

    with _MockOpenAIServer(_mock_handler) as srv:
        client = AsyncOpenAIClient(base_url=srv.base_url, model="mock-qwen-vl-7b", inject_artificial_delay_s=0.40)
        alive, model_id = client.health_check()
        assert alive and model_id == "mock-qwen-vl-7b"

        mb = Level15Midbrain(_sai001_manifest(), mode="live_model", llm_client=client)
        obs = _make_obs(_workshop_entities(), sim_time_s=1.0)

        # Epoch 1 delayed 0.40 s
        ep1 = mb.on_player_instruction("先把离你最近的小瓶收进蓝色货仓，再收小球，别动收纳盒", obs=obs)
        assert ep1 == 1

        # Physics tick MUST NOT block!
        t0 = time.perf_counter()
        d_wait = mb.step(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 100.0
        assert d_wait.action in ("CONTINUE", "PAUSE_HOLD")
        assert d_wait.decision_source == "local_rule:awaiting_model"
        assert d_wait.prompt_tokens is None

        # Before epoch 1 arrives, player changes mind at epoch 2 (fast!)
        client.set_artificial_delay(0.0)
        ep2 = mb.on_player_instruction("球先别拿，停在这儿等我", obs=obs)
        assert ep2 == 2

        # Wait briefly for epoch 2 reply
        d_ep2 = None
        for i in range(40):
            d = mb.step(_make_obs(_workshop_entities(), sim_time_s=1.0 + 0.02 * i))
            if d.decision_source == "live_model:mock-qwen-vl-7b":
                d_ep2 = d
                break
            time.sleep(0.01)
        assert d_ep2 is not None
        assert d_ep2.task_epoch == 2
        assert d_ep2.action == "PAUSE_HOLD"
        assert d_ep2.prompt_tokens == 92
        assert d_ep2.completion_tokens == 23

        # Now wait for delayed epoch 1 reply to arrive and confirm it is 100% DROPPED!
        deadline = time.perf_counter() + 1.2
        while time.perf_counter() < deadline and mb.stale_replies_dropped == 0:
            d_after = mb.step(_make_obs(_workshop_entities(), sim_time_s=2.0))
            assert d_after.task_epoch == 2
            assert d_after.action != "PICK_ENTITY"
            time.sleep(0.02)

        assert mb.stale_replies_dropped >= 1
        assert mb.plan is not None and mb.plan.task_epoch == 2
        assert mb.get_metrics()["prompt_tokens"] == 92
        assert mb.get_metrics()["completion_tokens"] == 23
        mb.close()


def test_live_model_full_dual_use_and_infeasible_guard() -> None:
    """Verify shared-weight intent parse + candidate selection + pre-execution feasibility guard."""
    pick_forbidden = {"enabled": False}

    def _mock_handler(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        user_msg = payload["messages"][-1]["content"]
        if "player_instruction:" in user_msg:
            content = json.dumps(
                {
                    "subgoals": [
                        {
                            "subgoal_id": "sg_1",
                            "op": "pick_and_stow",
                            "target_query": "yellow Ball",
                            "target_zone": "blue_bay",
                            "constraints": ["color:yellow"],
                        }
                    ],
                    "forbidden_kinds": ["Bin"],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                }
            )
            usage = {"prompt_tokens": 111, "completion_tokens": 29}
        else:
            sel = "cand_sg_1_Bin12g_pick" if pick_forbidden["enabled"] else "cand_sg_1_Ball10g_pick"
            content = json.dumps(
                {
                    "selected_candidate_id": sel,
                    "action": "PICK_ENTITY",
                    "reason": "test pick",
                    "user_message": "picking target",
                }
            )
            usage = {"prompt_tokens": 165, "completion_tokens": 24}
        return 200, {
            "model": "mock-shared-vlm",
            "choices": [{"message": {"content": content}}],
            "usage": usage,
        }

    with _MockOpenAIServer(_mock_handler) as srv:
        client = AsyncOpenAIClient(base_url=srv.base_url, model="mock-shared-vlm")
        mb = Level15Midbrain(_sai001_manifest(), mode="live_model", llm_client=client)
        obs = _make_obs(_workshop_entities(), sim_time_s=0.1)

        mb.on_player_instruction("先把黄色小球收进货仓，别动收纳盒", obs=obs)
        chosen_dec = None
        for i in range(60):
            d = mb.step(_make_obs(_workshop_entities(), sim_time_s=0.1 + 0.02 * i))
            if d.action == "PICK_ENTITY":
                chosen_dec = d
                break
            time.sleep(0.01)

        assert chosen_dec is not None
        assert chosen_dec.decision_source == "live_model:mock-shared-vlm"
        assert chosen_dec.selected_candidate_id == "cand_sg_1_Ball10g_pick"
        assert chosen_dec.params["entity_id"] == "Ball10g"
        assert chosen_dec.prompt_tokens == 165
        assert chosen_dec.completion_tokens == 24
        assert mb.model_calls == 2  # 1 intent_parse + 1 candidate_select
        assert mb.get_metrics()["prompt_tokens"] == 111 + 165
        assert mb.get_metrics()["completion_tokens"] == 29 + 24

        # Now verify physical pre-execution guard blocks infeasible/forbidden model pick!
        pick_forbidden["enabled"] = True
        mb.on_player_instruction("先把黄色小球收进货仓，别动收纳盒", obs=obs)
        abort_dec = None
        for i in range(60):
            d = mb.step(_make_obs(_workshop_entities(), sim_time_s=2.0 + 0.02 * i))
            if d.action == "ABORT_EXPLAIN":
                abort_dec = d
                break
            time.sleep(0.01)
        assert abort_dec is not None
        assert abort_dec.params["reason"] == "model_selected_infeasible_candidate"
        mb.close()


def test_disconnect_and_missing_usage_zero_fake_tokens() -> None:
    # 1. Injected disconnect -> BackendUnavailableError -> PAUSE_HOLD + backend_error + None tokens
    client = AsyncOpenAIClient(base_url="http://127.0.0.1:19999/v1", inject_disconnect=True)
    fut = client.submit_intent_parse(1, "先把小瓶收进货仓", [])
    with pytest.raises(BackendUnavailableError):
        fut.result(timeout=2.0)

    mb = Level15Midbrain(_sai001_manifest(), mode="live_model", llm_client=client)
    obs = _make_obs(_workshop_entities(), containment=ContainmentState(grasped=True))
    mb.on_player_instruction("先把小瓶收进货仓", obs=obs)
    err_dec = None
    for _ in range(40):
        d = mb.step(obs)
        if d.decision_source == "backend_error":
            err_dec = d
            break
        time.sleep(0.01)
    assert err_dec is not None
    assert err_dec.action == "PAUSE_HOLD"
    assert err_dec.decision_source == "backend_error"
    assert err_dec.prompt_tokens is None
    assert err_dec.completion_tokens is None
    assert mb.get_metrics()["prompt_tokens"] is None
    assert mb.get_metrics()["completion_tokens"] is None
    mb.close()

    # 2. Server omits `usage` -> measured tokens MUST be None (never fabricated 28!)
    def _no_usage_handler(_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "model": "mock-no-usage",
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"subgoals": [], "forbidden_kinds": [], "forbidden_ids": [], "on_complete": "pause_hold"}
                        )
                    }
                }
            ],
        }

    with _MockOpenAIServer(_no_usage_handler) as srv:
        with AsyncOpenAIClient(base_url=srv.base_url, model="mock-no-usage") as c2:
            rep = c2.submit_intent_parse(1, "停一下", []).result(timeout=2.0)
            assert rep.measured_prompt_tokens is None
            assert rep.measured_completion_tokens is None


# ---------------------------------------------------------------------------
# 4. Behavioral Guarantees: Mid-Grasp Pause, Displacement SEER, Bounded Retry
# ---------------------------------------------------------------------------


def test_mid_grasp_pause_hold_never_releases_and_seer_target_displacement() -> None:
    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    ents = _workshop_entities()
    obs0 = _make_obs(ents, sim_time_s=0.0)
    mb.on_player_instruction("先把离你最近的小瓶收进蓝色货仓，再收小球，别动收纳盒", obs=obs0)
    d0 = mb.step(obs0)
    assert d0.action == "PICK_ENTITY"
    assert d0.params["entity_id"] == "Bottle6g"

    # Nominal approach -> CONTINUE (zero redundant re-dispatch)
    obs1 = _make_obs(ents, goal_status="ACTIVE", manip_phase="APPROACHING", sim_time_s=0.5)
    d1 = mb.step(obs1)
    assert d1.action == "CONTINUE"
    assert d1.decision_source == "local_rule:seer_nominal"

    # Target Bottle6g shifted 0.30 m sideways mid-approach -> SEER re-targets immediately!
    moved_ents = _workshop_entities(bottle6_pos=(0.55, 0.35, 0.036))
    obs2 = _make_obs(moved_ents, goal_status="ACTIVE", manip_phase="APPROACHING", sim_time_s=1.0)
    d2 = mb.step(obs2)
    assert d2.action == "PICK_ENTITY"
    assert d2.params["entity_id"] == "Bottle6g"
    assert abs(d2.params["target_pos_world_m"][1] - 0.35) < 1e-6

    # During LIFTING (grasped=True), displacement is expected -> CONTINUE, do NOT cancel!
    lifted_ents = _workshop_entities(bottle6_pos=(0.30, 0.00, 0.18))
    obs3 = _make_obs(
        lifted_ents,
        containment=ContainmentState(grasped=True),
        goal_status="ACTIVE",
        manip_phase="LIFTING",
        sim_time_s=2.0,
    )
    d3 = mb.step(obs3)
    assert d3.action == "CONTINUE"

    # Mid-grasp player pause ("停一下别动") -> PAUSE_HOLD (NEVER CANCEL_RELEASE!)
    ep_pause = mb.on_player_instruction("停一下别动", obs=obs3)
    assert ep_pause == 2
    d4 = mb.step(obs3)
    assert d4.action == "PAUSE_HOLD"
    assert d4.action != "CANCEL_RELEASE"


def test_bounded_retry_and_persistent_fault_clean_abort() -> None:
    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule", max_retries_per_subgoal=1)
    ents = _workshop_entities()
    mb.on_player_instruction("先把离你最近的小瓶收进蓝色货仓", obs=_make_obs(ents))

    # First attempt
    d1 = mb.step(_make_obs(ents, sim_time_s=0.0))
    assert d1.action == "PICK_ENTITY"

    # First failure -> 1 bounded retry allowed
    d2 = mb.step(_make_obs(ents, goal_status="FAILED", hold_reason="grasp_failed", sim_time_s=2.0))
    assert d2.action == "PICK_ENTITY"

    # Second failure -> retries exhausted -> ABORT_EXPLAIN (zero infinite retry!)
    d3 = mb.step(_make_obs(ents, goal_status="FAILED", hold_reason="grasp_failed", sim_time_s=4.0))
    assert d3.action == "ABORT_EXPLAIN"
    assert d3.params["reason"] == "grasp_failed"

    # Persistent clamp fault -> immediate clean ABORT_EXPLAIN
    mb2 = Level15Midbrain(_sai001_manifest(), mode="local_rule", max_retries_per_subgoal=1)
    mb2.on_player_instruction("先把离你最近的小瓶收进蓝色货仓", obs=_make_obs(ents))
    assert mb2.step(_make_obs(ents, sim_time_s=0.0)).action == "PICK_ENTITY"
    d_pf = mb2.step(_make_obs(ents, goal_status="FAILED", hold_reason="clamp_fault_persists", sim_time_s=3.6))
    assert d_pf.action == "ABORT_EXPLAIN"
    assert d_pf.params["reason"] == "clamp_fault_persists"


def test_occluded_target_reobserve_then_ask_player() -> None:
    ents = [
        e for e in _workshop_entities(bottle6_visible=False) if e.affordance.entity_id != "Bottle8g"
    ]
    obs = _make_obs(ents, sim_time_s=0.0)
    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb.on_player_instruction("先把小瓶收进蓝色货仓", obs=obs)

    d1 = mb.step(obs)
    assert d1.action == "REOBSERVE_SCAN"

    # Scan finishes, target still occluded -> ASK_PLAYER (no infinite scanning)
    d2 = mb.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=2.0))
    assert d2.action == "ASK_PLAYER"
    assert d2.params["reason"] == "target_occluded"


# ---------------------------------------------------------------------------
# 5. Causal Intervention & Ablation Tests (Fast Plans, Faithful Actions)
# ---------------------------------------------------------------------------


def test_causal_counterfactuals_position_swap_instruction_swap_and_ablations() -> None:
    manifest = _sai001_manifest()
    instr_bottle = "先把离你最近的小瓶收进蓝色货仓，再收小球，别动收纳盒"
    instr_ball = "先把黄色小球收进货仓，别碰小瓶"

    # 1. Baseline layout + nearest bottle -> Bottle6g
    obs_base = _make_obs(_workshop_entities(swap_bottles=False))
    mb_base = Level15Midbrain(manifest, mode="local_rule", ablation="none")
    mb_base.on_player_instruction(instr_bottle, obs=obs_base)
    dec_base = mb_base.step(obs_base)
    assert dec_base.params["entity_id"] == "Bottle6g"
    assert "Bin12g" in dec_base.params["forbidden_entity_ids"]

    # 2. Swap Bottle6g & Bottle8g positions -> flips target to Bottle8g!
    obs_swapped = _make_obs(_workshop_entities(swap_bottles=True))
    mb_swap = Level15Midbrain(manifest, mode="local_rule", ablation="none")
    mb_swap.on_player_instruction(instr_bottle, obs=obs_swapped)
    dec_swap = mb_swap.step(obs_swapped)
    assert dec_swap.params["entity_id"] == "Bottle8g"
    assert dec_swap.selected_candidate_id != dec_base.selected_candidate_id

    # 3. Same layout, change instruction -> flips target to Ball10g and forbids Bottles!
    mb_instr = Level15Midbrain(manifest, mode="local_rule", ablation="none")
    mb_instr.on_player_instruction(instr_ball, obs=obs_base)
    dec_instr = mb_instr.step(obs_base)
    assert dec_instr.params["entity_id"] == "Ball10g"
    assert "Bottle6g" in dec_instr.params["forbidden_entity_ids"]
    assert dec_instr.selected_candidate_id != dec_base.selected_candidate_id

    # 4. Ablation: shuffle_feasible_candidates -> causally changes selected candidate_id while keeping feasibility!
    mb_shuf = Level15Midbrain(manifest, mode="local_rule", ablation="shuffle_feasible_candidates", ablation_seed=7)
    mb_shuf.on_player_instruction(instr_bottle, obs=obs_base)
    dec_shuf = mb_shuf.step(obs_base)
    assert dec_shuf.selected_candidate_id != dec_base.selected_candidate_id
    assert dec_shuf.params["entity_id"] != "Bin12g"  # Still strictly within feasible set!
    assert "ablation:shuffle_feasible_candidates" in dec_shuf.decision_source

    # 5. Ablation: mask_instruction on yellow-ball instruction -> ignores language query & picks nearest (Bin12g)!
    mb_mask = Level15Midbrain(manifest, mode="local_rule", ablation="mask_instruction")
    mb_mask.on_player_instruction(instr_ball, obs=obs_base)
    dec_mask = mb_mask.step(obs_base)
    assert dec_mask.selected_candidate_id != dec_instr.selected_candidate_id


# ---------------------------------------------------------------------------
# 6. Colab Helper Safety Guard Tests
# ---------------------------------------------------------------------------


def test_colab_serve_helper_protects_foreign_sessions_and_dry_run() -> None:
    class _FakeCoord:
        def __init__(self) -> None:
            self.stopped: list[str] = []
            self.provision_called = False

        def audit(self) -> ColabUsageReport:
            foreign = ColabSessionInfo(
                name="gpu-l4-s-ut-ass1a0-1k41djqpr8s5y",
                hardware="L4",
                shape="Standard",
                variant="GPU",
                is_rua_owned=False,
                raw_line="",
            )
            other_rua = ColabSessionInfo(
                name="rua-s2-l4",
                hardware="L4",
                shape="Standard",
                variant="GPU",
                is_rua_owned=True,
                raw_line="",
            )
            midbrain_rua = ColabSessionInfo(
                name="rua-midbrain-l4",
                hardware="L4",
                shape="Standard",
                variant="GPU",
                is_rua_owned=True,
                raw_line="",
            )
            return ColabUsageReport(
                balance_cu=85.0,
                usage_rate_per_hr=2.0,
                active_assignments=3,
                sessions=(foreign, other_rua, midbrain_rua),
                foreign_high_gpu_count=0,
                rua_sessions=(other_rua, midbrain_rua),
            )

        def recommend_tier_plan(self, _rep: ColabUsageReport, *, tier: str = "throughput") -> list[tuple[str, bool]]:
            return [("L4", False), ("T4", False)]

        def provision(self, **_kwargs: Any) -> tuple[str, str]:
            self.provision_called = True
            return "rua-midbrain-l4", "L4"

        def stop_session(self, name: str) -> None:
            self.stopped.append(name)

    fake = _FakeCoord()
    dry = launch_midbrain_vllm(dry_run=True, coordinator=fake)  # type: ignore[arg-type]
    assert dry["dry_run"] is True
    assert fake.provision_called is False
    assert "gpu-l4-s-ut-ass1a0-1k41djqpr8s5y" in dry["colab_audit"]["protected_foreign_sessions"]

    stopped = stop_midbrain_sessions(coordinator=fake)  # type: ignore[arg-type]
    assert stopped == ["rua-midbrain-l4"]
    assert fake.stopped == ["rua-midbrain-l4"]


def test_full_two_subgoal_lifecycle_mind_change_and_bevy_bridge_compatibility() -> None:
    """Verify full 2-subgoal progression, mind-change cancellation, takeover, and Bevy wire round-trip."""
    from experiments.rua_infra.adapters.bevy_bridge import (
        bevy_wire_to_midbrain_decision,
        midbrain_decision_to_bevy_skill_request,
        midbrain_decision_to_bevy_wire,
    )

    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    ents0 = _workshop_entities()
    obs0 = _make_obs(ents0, sim_time_s=0.0)
    mb.on_player_instruction("先把离你最近的小瓶收进蓝色货仓，再收小球，别动收纳盒", obs=obs0)

    # Subgoal 1 -> Bottle6g into bay slot 0
    d1 = mb.step(obs0)
    assert d1.action == "PICK_ENTITY"
    assert d1.params["entity_id"] == "Bottle6g"
    assert d1.params["bay_slot"] == 0

    # Engine-agnostic Bevy bridge round-trip check
    wire = midbrain_decision_to_bevy_wire(d1)
    rt = bevy_wire_to_midbrain_decision(wire)
    assert rt.action == d1.action
    assert rt.params["entity_id"] == "Bottle6g"
    req = midbrain_decision_to_bevy_skill_request(d1)
    assert req["skill"] == "execute_task"
    assert req["target_id"] == "Bottle6g"
    assert req["destination_id"] == "blue_bay_slot_0"

    # Bottle6g physically enters bay slot 0 -> SUCCEEDED advances to subgoal 2 (Ball10g)
    ents1 = _workshop_entities(bottle6_in_bay=0)
    obs1 = _make_obs(
        ents1,
        containment=ContainmentState(in_bay=True, clamped=True, occupied_slots=(True, False), transport_ready=True),
        goal_status="SUCCEEDED",
        sim_time_s=5.5,
    )
    d2 = mb.step(obs1)
    assert d2.action == "PICK_ENTITY"
    assert d2.params["entity_id"] == "Ball10g"
    assert d2.params["bay_slot"] == 1

    # Player changes mind before Ball10g is picked -> PAUSE_HOLD, never touches Ball10g
    ep2 = mb.on_player_instruction("球先别拿，停在这儿等我", obs=obs1)
    assert ep2 == 2
    d3 = mb.step(_make_obs(ents1, goal_status="ACTIVE", sim_time_s=5.6))
    assert d3.action == "PAUSE_HOLD"
    assert d3.task_epoch == 2

    # Subsequent ticks remain safely paused; never re-dispatch Ball10g
    d4 = mb.step(_make_obs(ents1, goal_status="SAFE_HOLD", sim_time_s=6.0))
    assert d4.action == "CONTINUE"
    assert d4.task_epoch == 2

    # Player manual takeover bumps epoch and clears autonomous plan permanently
    ep3 = mb.on_player_takeover()
    assert ep3 == 3
    d5 = mb.step(_make_obs(ents1, goal_status="IDLE", sim_time_s=6.5))
    assert d5.action == "CONTINUE"
    assert d5.decision_source == "local_rule:player_takeover"
    assert mb.plan is None


# ---------------------------------------------------------------------------
# 7. UNLOAD_ENTITY & Honest Unrecognized-Command Tests
# ---------------------------------------------------------------------------


def test_pick_purple_sphere_into_trunk_synonym_never_triggers_unload() -> None:
    """'拿起紫色球体 放入后备箱' must pick Ball15g into bay (NOT unload!)."""
    ents = _workshop_entities(include_bin10g=True)
    obs = _make_obs(ents, sim_time_s=0.0)
    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb.on_player_instruction("拿起紫色球体 放入后备箱", obs=obs)
    assert mb.plan is not None
    assert len(mb.plan.subgoals) == 1
    assert mb.plan.subgoals[0].op == "pick_and_stow"
    assert mb.plan.subgoals[0].target_zone == "blue_bay"

    dec = mb.step(obs)
    assert dec.action == "PICK_ENTITY"
    assert dec.skill == "PICK_ENTITY"
    assert dec.params["entity_id"] == "Ball15g"
    assert dec.params["bay_slot"] == 0


def test_unload_yellow_sphere_to_floor_and_yellow_surface_and_completion_check() -> None:
    """Verify UNLOAD_ENTITY capability filter, floor vs yellow_top surface routing, and physical exit check."""
    ents_in_bay = _workshop_entities(ball10_in_bay=0, ball15_in_bay=1, include_bin10g=True)
    full_bay = ContainmentState(in_bay=True, clamped=True, occupied_slots=(True, True), transport_ready=True)
    obs_full = _make_obs(ents_in_bay, containment=full_bay, sim_time_s=1.0)

    # 1. Capability filter for unload on a 2/2 full bay: in-bay items feasible (NEVER ALREADY_IN_BAY/BAY_FULL),
    # non-bay items rejected with NOT_IN_BAY!
    gen = CapabilityCandidateGenerator()
    plan_u = BilingualRuleIntentParser().parse("取出黄色球体", task_epoch=1)
    assert len(plan_u.subgoals) == 1
    assert plan_u.subgoals[0].op == "unload_from_bay"
    cands = gen.generate(plan_u, obs_full, _sai001_manifest())
    by_id = {c.entity_id: c for c in cands}
    assert by_id["Ball10g"].feasible and by_id["Ball10g"].skill == "UNLOAD_ENTITY"
    assert by_id["Ball10g"].bay_slot == 0
    assert by_id["Ball15g"].feasible and by_id["Ball15g"].bay_slot == 1
    assert not by_id["Bin10g"].feasible and REJECT_NOT_IN_BAY in by_id["Bin10g"].reject_reasons
    assert not by_id["Bottle6g"].feasible and REJECT_NOT_IN_BAY in by_id["Bottle6g"].reject_reasons

    # 1b. Manifest explicitly missing UNLOAD_ENTITY rejects with NO_UNLOAD_SKILL
    cands_no_unload = gen.generate(plan_u, obs_full, _sai001_manifest(include_unload=False))
    assert all(not c.feasible and REJECT_NO_UNLOAD_SKILL in c.reject_reasons for c in cands_no_unload)

    # 2. Both floor-unload phrases -> UNLOAD_ENTITY on Ball10g with place_target_entity_id=None
    for phrase in ("取出黄色球体", "把货舱里黄色球体取出"):
        mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
        mb.on_player_instruction(phrase, obs=obs_full)
        dec = mb.step(obs_full)
        assert dec.action == "UNLOAD_ENTITY", f"Failed for phrase={phrase!r}"
        assert dec.skill == "UNLOAD_ENTITY"
        assert dec.params["entity_id"] == "Ball10g"
        assert dec.params["bay_slot"] == 0
        assert dec.params["place_target_entity_id"] is None
        assert dec.params["place_pos_world_m"] is None

    # 3. Surface placement phrase -> UNLOAD_ENTITY on Ball10g onto Bin10g (yellow_top, NEVER Ball10g!)
    mb_surf = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb_surf.on_player_instruction("把货舱里黄色球体放入 黄色表面上", obs=obs_full)
    dec_surf = mb_surf.step(obs_full)
    assert dec_surf.action == "UNLOAD_ENTITY"
    assert dec_surf.params["entity_id"] == "Ball10g"
    assert dec_surf.params["place_target_entity_id"] == "Bin10g"
    assert dec_surf.params["place_pos_world_m"] == [0.82, 0.38, 0.024]
    assert "Bin10g" in dec_surf.user_message

    # Verify bare "黄色" does NOT falsely match Bin10g's yellow_top tag during pick
    mb_yellow = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    obs_empty = _make_obs(_workshop_entities(include_bin10g=True), sim_time_s=0.0)
    mb_yellow.on_player_instruction("把黄色小球收进货仓", obs=obs_empty)
    dec_y = mb_yellow.step(obs_empty)
    assert dec_y.action == "PICK_ENTITY"
    assert dec_y.params["entity_id"] == "Ball10g"

    # 4. Physical completion verification: SUCCEEDED while still in bay must NOT complete;
    # SUCCEEDED with in_bay_slot=None and grasped=False completes cleanly!
    d_still_in = mb_surf.step(
        _make_obs(ents_in_bay, containment=full_bay, goal_status="SUCCEEDED", sim_time_s=11.0)
    )
    assert d_still_in.action == "UNLOAD_ENTITY"  # 1 bounded retry instead of false COMPLETE

    ents_exited = _workshop_entities(ball10_in_bay=None, ball15_in_bay=1, include_bin10g=True)
    obs_exited = _make_obs(
        ents_exited,
        containment=ContainmentState(grasped=False, in_bay=True, occupied_slots=(False, True)),
        goal_status="SUCCEEDED",
        sim_time_s=22.0,
    )
    d_done = mb_surf.step(obs_exited)
    assert d_done.action == "COMPLETE"


def test_unload_when_bay_empty_aborts_honestly_never_completes() -> None:
    """Unload commands on an empty bay MUST emit ABORT_EXPLAIN (NEVER COMPLETE!)."""
    obs_empty = _make_obs(_workshop_entities(include_bin10g=True), sim_time_s=0.0)
    for phrase in ("取出黄色球体", "把货舱里黄色球体取出", "把货舱里黄色球体放入 黄色表面上"):
        mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
        mb.on_player_instruction(phrase, obs=obs_empty)
        dec = mb.step(obs_empty)
        assert dec.action == "ABORT_EXPLAIN", f"Expected ABORT_EXPLAIN for {phrase!r}, got {dec.action}"
        assert dec.action != "COMPLETE"
        assert dec.params["reason"] == "not_in_bay"
        assert "货仓" in dec.user_message


def test_unrecognized_instructions_ask_player_never_complete() -> None:
    """Unrecognized/empty commands ('开始', '你好', '') MUST emit ASK_PLAYER, NEVER COMPLETE."""
    obs = _make_obs(_workshop_entities(include_bin10g=True), sim_time_s=0.0)
    for phrase in ("开始", "你好", "hello", ""):
        mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
        mb.on_player_instruction(phrase, obs=obs)
        assert mb.plan is not None
        assert mb.plan.on_complete == "unrecognized_instruction"
        dec = mb.step(obs)
        assert dec.action == "ASK_PLAYER", f"Expected ASK_PLAYER for {phrase!r}, got {dec.action}"
        assert dec.action != "COMPLETE"
        assert dec.decision_source == "local_rule:unrecognized_instruction"
        assert dec.params["reason"] == "unrecognized_instruction"
        assert dec.user_message


# ---------------------------------------------------------------------------
# 8. Qwen3.5 / Qwen4 Native Ollama Multimodal, Endpoint Discovery & 2-Step Composite
# ---------------------------------------------------------------------------


class _MockOllamaServer:
    """Thread-safe local mock Ollama server serving `/api/tags` and `/api/chat`."""

    def __init__(self, models: list[str], chat_handler: Any) -> None:
        self.models = list(models)
        self.chat_handler = chat_handler
        self.chat_requests: list[tuple[str, dict[str, Any]]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/api/tags":
                    body = json.dumps(
                        {"models": [{"name": m, "model": m} for m in parent.models]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                parent.chat_requests.append((self.path, payload))
                status, resp = parent.chat_handler(self.path, payload)
                body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        self.api_chat_url = f"{self.origin}/api/chat"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockOllamaServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_ollama_native_chat_payload_tokens_images_and_think_strip() -> None:
    """Verify Ollama `/api/chat` wire format, exact token counts, multimodal images, and `<think>` stripping."""
    assert DEFAULT_LLM_MODEL == "qwen3.5:9b"
    assert RECOMMENDED_MIDBRAIN_MODELS == (
        "Qwen/Qwen4-35B-A3B-FP8",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-4B",
    )

    # `<think>` block stripping
    parsed = _extract_json_object('<think>reasoning step 1\nstep 2</think>\n{"subgoals": [], "on_complete": "pause_hold"}')
    assert parsed["on_complete"] == "pause_hold"

    def _chat_handler(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert path == "/api/chat"
        assert payload["think"] is False
        assert payload["format"] == "json"
        assert payload["stream"] is False
        assert payload["options"]["temperature"] == 0.0
        content = '<think>internal</think>{"subgoals":[{"subgoal_id":"sg_1","op":"pick_and_stow","target_query":"Ball10g","target_zone":"blue_bay","constraints":["entity_id:Ball10g"]}],"forbidden_kinds":[],"forbidden_ids":[],"on_complete":"wait_here"}'
        return 200, {
            "model": "qwen3.5:9b",
            "message": {"role": "assistant", "content": content},
            "done": True,
            "prompt_eval_count": 321,
            "eval_count": 47,
        }

    with _MockOllamaServer(["llama3:8b", "qwen3.5:9b"], _chat_handler) as srv:
        with AsyncOpenAIClient(base_url=srv.api_chat_url, model="qwen3.5:9b", disable_thinking=True) as client:
            assert client.is_ollama is True
            alive, model_id = client.health_check()
            assert alive is True
            assert model_id == "qwen3.5:9b"

            rep = client.submit_intent_parse(
                1,
                "把黄色小球收进货仓",
                [{"entity_id": "Ball10g"}],
                main_rgb_b64="ZmFrZV9qcGVn",
            ).result(timeout=3.0)
            assert rep.measured_prompt_tokens == 321
            assert rep.measured_completion_tokens == 47
            assert rep.model_id == "qwen3.5:9b"
            assert len(rep.plan.subgoals) == 1
            assert rep.plan.subgoals[0].target_query == "Ball10g"

            assert len(srv.chat_requests) == 1
            _, sent_payload = srv.chat_requests[0]
            assert sent_payload["messages"][-1]["images"] == ["ZmFrZV9qcGVn"]

    # Also verify OpenAI/vLLM endpoint receives chat_template_kwargs.enable_thinking = False
    def _vllm_handler(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        return 200, {
            "model": "Qwen/Qwen3.5-9B",
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"subgoals": [], "forbidden_kinds": [], "forbidden_ids": [], "on_complete": "pause_hold"}
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 55, "completion_tokens": 12},
        }

    with _MockOpenAIServer(_vllm_handler) as vllm_srv:
        with AsyncOpenAIClient(base_url=vllm_srv.base_url, model="Qwen/Qwen3.5-9B", disable_thinking=True) as vc:
            assert vc.is_ollama is False
            rep2 = vc.submit_intent_parse(1, "停一下", []).result(timeout=3.0)
            assert rep2.measured_prompt_tokens == 55
            assert rep2.measured_completion_tokens == 12


def test_discover_live_endpoint_priority_and_qwen_model_selection() -> None:
    """Verify endpoint discovery priority and model ranking: qwen4 > qwen3.5 > qwen3-vl > qwen > first."""
    assert _select_preferred_model(["llama3:8b", "qwen3-vl:2b", "qwen3.5:9b", "Qwen/Qwen4-35B-A3B-FP8"]) == "Qwen/Qwen4-35B-A3B-FP8"
    assert _select_preferred_model(["llama3:8b", "qwen3-vl:8b", "qwen3.5:9b"]) == "qwen3.5:9b"
    assert _select_preferred_model(["llama3:8b", "qwen2.5-vl:7b", "qwen3-vl:2b"]) == "qwen3-vl:2b"
    assert _select_preferred_model(["llama3:8b", "qwen2.5-vl:7b"]) == "qwen2.5-vl:7b"
    assert _select_preferred_model(["mistral:7b", "llama3:8b"]) == "mistral:7b"

    def _noop(_path: str, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {"message": {"content": "{}"}}

    with _MockOllamaServer(["llama3:8b", "qwen3-vl:4b", "qwen3.5:9b"], _noop) as ol_srv:
        # Priority: dead URL first, then live Ollama server -> discovers Ollama and picks qwen3.5:9b
        disc = discover_live_endpoint(
            probe_urls=["http://127.0.0.1:19998/v1", ol_srv.api_chat_url],
            timeout_s=0.5,
        )
        assert disc["alive"] is True
        assert disc["is_ollama"] is True
        assert disc["model"] == "qwen3.5:9b"
        assert "qwen3.5:9b" in disc["available_models"]

        # Explicit base_url to Ollama root origin also auto-detects Ollama via /api/tags
        disc_root = discover_live_endpoint(base_url=ol_srv.origin, timeout_s=0.5)
        assert disc_root["alive"] is True
        assert disc_root["is_ollama"] is True
        assert disc_root["model"] == "qwen3.5:9b"

        # Priority: live vLLM tunnel before live Ollama -> tunnel wins
        def _strict_v1_handler(_p: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            return 200, {
                "model": "mock-qwen-vl-7b",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"subgoals": [], "forbidden_kinds": [], "forbidden_ids": [], "on_complete": "pause_hold"}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 11},
            }

        with _MockOpenAIServer(_strict_v1_handler) as vllm_srv:
            disc_prio = discover_live_endpoint(
                probe_urls=[vllm_srv.base_url, ol_srv.api_chat_url],
                timeout_s=0.5,
            )
            assert disc_prio["alive"] is True
            assert disc_prio["is_ollama"] is False
            assert disc_prio["base_url"] == vllm_srv.base_url

            # Root vLLM origin lacking "/v1" MUST normalize base_url to end with "/v1"
            vllm_origin = f"http://127.0.0.1:{vllm_srv.port}"
            disc_vllm_root = discover_live_endpoint(base_url=vllm_origin, timeout_s=0.5)
            assert disc_vllm_root["alive"] is True
            assert disc_vllm_root["is_ollama"] is False
            assert disc_vllm_root["base_url"].endswith("/v1")
            assert disc_vllm_root["base_url"] == f"{vllm_origin}/v1"
            with AsyncOpenAIClient(
                base_url=disc_vllm_root["base_url"],
                model=disc_vllm_root["model"],
            ) as vc_norm:
                rep_norm = vc_norm.submit_intent_parse(1, "停一下", []).result(timeout=2.0)
                assert rep_norm.measured_prompt_tokens == 42
                assert rep_norm.measured_completion_tokens == 11
                assert vllm_srv.paths[-1] == "/v1/chat/completions"


def test_live_model_two_step_composite_pick_and_unload_entity() -> None:
    """Verify live_model 2-step composite (pick_and_stow -> unload_from_bay) & UNLOAD_ENTITY selection."""
    import numpy as np

    def _chat_handler(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert path == "/api/chat"
        user_msg = payload["messages"][-1]["content"]
        if "player_instruction:" in user_msg:
            # Verify enriched visible_entities metadata + attached multimodal image
            assert '"shape": "open_box_platform"' in user_msg
            assert '"pos_local_m":' in user_msg
            assert "images" in payload["messages"][-1] and len(payload["messages"][-1]["images"]) == 1
            content = json.dumps(
                {
                    "subgoals": [
                        {
                            "subgoal_id": "sg_1",
                            "op": "pick_and_stow",
                            "target_query": "Ball10g",
                            "target_zone": "blue_bay",
                            "constraints": ["entity_id:Ball10g"],
                        },
                        {
                            "subgoal_id": "sg_2",
                            "op": "unload_from_bay",
                            "target_query": "place on yellow platform Bin10g",
                            "target_zone": "Bin10g",
                            "constraints": ["entity_id:Ball10g", "place_on:Bin10g"],
                        },
                    ],
                    "forbidden_kinds": [],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                }
            )
            return 200, {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 412,
                "eval_count": 64,
            }
        # Candidate selection (handles both sg_1 PICK_ENTITY and sg_2 UNLOAD_ENTITY!)
        req_data = json.loads(user_msg)
        if req_data["subgoal"]["op"] == "pick_and_stow":
            sel = {
                "selected_candidate_id": "cand_sg_1_Ball10g_pick",
                "action": "PICK_ENTITY",
                "reason": "Pick yellow ball Ball10g first",
                "user_message": "先抓取黄色小球 Ball10g",
            }
            p_tok, c_tok = 210, 28
        else:
            sel = {
                "selected_candidate_id": "cand_sg_2_Ball10g_unload",
                "action": "UNLOAD_ENTITY",
                "reason": "Unload Ball10g onto Bin10g yellow platform",
                "user_message": "从货仓取出 Ball10g 放到 Bin10g 黄色平台",
            }
            p_tok, c_tok = 225, 31
        return 200, {
            "model": "qwen3.5:9b",
            "message": {"role": "assistant", "content": json.dumps(sel, ensure_ascii=False)},
            "prompt_eval_count": p_tok,
            "eval_count": c_tok,
        }

    with _MockOllamaServer(["qwen3.5:9b"], _chat_handler) as srv:
        client = AsyncOpenAIClient(base_url=srv.api_chat_url, model="qwen3.5:9b", disable_thinking=True)
        mb = Level15Midbrain(
            _sai001_manifest(),
            mode="live_model",
            llm_client=client,
            send_images_to_llm=True,
        )
        ents0 = _workshop_entities(include_bin10g=True)
        obs0 = _make_obs(ents0, sim_time_s=0.1)
        obs0["main_rgb"] = np.full((64, 64, 3), 128, dtype=np.uint8)
        mb.on_player_instruction("把黄色小球放到黄色平台上", obs=obs0)

        # Wait for Step 1 PICK_ENTITY (and verify plan summary decision emitted along the way)
        saw_plan_summary = False
        d_pick = None
        for i in range(80):
            o = _make_obs(ents0, sim_time_s=0.1 + 0.02 * i)
            d = mb.step(o)
            if "VLM 规划 2 步" in d.user_message and d.prompt_tokens == 412:
                saw_plan_summary = True
            if d.action == "PICK_ENTITY":
                d_pick = d
                break
            time.sleep(0.01)
        assert saw_plan_summary is True
        assert d_pick is not None
        assert d_pick.params["entity_id"] == "Ball10g"
        assert d_pick.prompt_tokens == 210

        # Step 1 succeeds (with Ball10g + Ball15g in bay so 2 feasible unload candidates trigger VLM candidate_select!)
        ents_bay = _workshop_entities(ball10_in_bay=0, ball15_in_bay=1, include_bin10g=True)
        obs_bay = _make_obs(
            ents_bay,
            containment=ContainmentState(in_bay=True, clamped=True, occupied_slots=(True, True)),
            goal_status="SUCCEEDED",
            sim_time_s=7.0,
        )
        d_unload = None
        for i in range(80):
            o = obs_bay if i == 0 else _make_obs(
                ents_bay,
                containment=ContainmentState(in_bay=True, clamped=True, occupied_slots=(True, True)),
                goal_status="IDLE",
                sim_time_s=7.0 + 0.02 * i,
            )
            d = mb.step(o)
            if d.action == "UNLOAD_ENTITY":
                d_unload = d
                break
            time.sleep(0.01)
        assert d_unload is not None
        assert d_unload.decision_source == "live_model:qwen3.5:9b"
        assert d_unload.params["entity_id"] == "Ball10g"
        assert d_unload.params["place_target_entity_id"] == "Bin10g"
        assert d_unload.prompt_tokens == 225
        assert mb.model_calls == 3  # intent_parse + pick select + unload select

        # Step 2 succeeds -> Ball10g physically out of bay -> COMPLETE!
        ents_done = _workshop_entities(ball10_in_bay=None, ball15_in_bay=1, include_bin10g=True)
        d_complete = mb.step(
            _make_obs(
                ents_done,
                containment=ContainmentState(grasped=False, in_bay=True, occupied_slots=(False, True)),
                goal_status="SUCCEEDED",
                sim_time_s=20.0,
            )
        )
        assert d_complete.action == "COMPLETE"
        mb.close()


def test_local_rule_two_step_composite_put_yellow_ball_onto_yellow_platform() -> None:
    """Verify local_rule 2-step composite parsing & execution when empty bay vs already in bay."""
    ents_empty = _workshop_entities(include_bin10g=True)
    obs_empty = _make_obs(ents_empty, sim_time_s=0.0)

    # 1. Empty bay -> 2 subgoals: sg_1 pick_and_stow(Ball10g), sg_2 unload_from_bay(Ball10g -> Bin10g)
    mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb.on_player_instruction("把黄色小球放到黄色平台上", obs=obs_empty)
    assert mb.plan is not None
    assert len(mb.plan.subgoals) == 2
    assert mb.plan.subgoals[0].op == "pick_and_stow"
    assert mb.plan.subgoals[1].op == "unload_from_bay"
    assert "place_on:yellow_top" in mb.plan.subgoals[1].constraints

    d1 = mb.step(obs_empty)
    assert d1.action == "PICK_ENTITY"
    assert d1.params["entity_id"] == "Ball10g"

    # Ball10g enters bay slot 0 -> immediately transitions to sg_2 UNLOAD_ENTITY onto Bin10g!
    ents_in_bay = _workshop_entities(ball10_in_bay=0, include_bin10g=True)
    d2 = mb.step(
        _make_obs(
            ents_in_bay,
            containment=ContainmentState(in_bay=True, occupied_slots=(True, False)),
            goal_status="SUCCEEDED",
            sim_time_s=7.0,
        )
    )
    assert d2.action == "UNLOAD_ENTITY"
    assert d2.params["entity_id"] == "Ball10g"
    assert d2.params["place_target_entity_id"] == "Bin10g"

    # Ball10g exits bay -> COMPLETE!
    d3 = mb.step(
        _make_obs(
            ents_empty,
            containment=ContainmentState(grasped=False, in_bay=False, occupied_slots=(False, False)),
            goal_status="SUCCEEDED",
            sim_time_s=20.0,
        )
    )
    assert d3.action == "COMPLETE"

    # 2. If Ball10g is ALREADY in bay -> single unload_from_bay subgoal directly!
    obs_in_bay = _make_obs(
        ents_in_bay,
        containment=ContainmentState(in_bay=True, occupied_slots=(True, False)),
        sim_time_s=0.0,
    )
    mb2 = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb2.on_player_instruction("把黄色小球放到黄色平台上", obs=obs_in_bay)
    assert mb2.plan is not None
    assert len(mb2.plan.subgoals) == 1
    assert mb2.plan.subgoals[0].op == "unload_from_bay"
    d_direct = mb2.step(obs_in_bay)
    assert d_direct.action == "UNLOAD_ENTITY"
    assert d_direct.params["entity_id"] == "Ball10g"
    assert d_direct.params["place_target_entity_id"] == "Bin10g"

    # 3. Open-vocabulary Chinese phrasing ("紫身黄顶方砖上") -> resolves Bin10g cleanly
    mb3 = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb3.on_player_instruction("把紫球放到紫身黄顶方砖上", obs=obs_empty)
    assert mb3.plan is not None and len(mb3.plan.subgoals) == 2
    assert mb3.step(obs_empty).params["entity_id"] == "Ball15g"
    ents_b15_bay = _workshop_entities(ball15_in_bay=0, include_bin10g=True)
    d_b15_u = mb3.step(
        _make_obs(
            ents_b15_bay,
            containment=ContainmentState(in_bay=True, occupied_slots=(True, False)),
            goal_status="SUCCEEDED",
            sim_time_s=8.0,
        )
    )
    assert d_b15_u.action == "UNLOAD_ENTITY"
    assert d_b15_u.params["entity_id"] == "Ball15g"
    assert d_b15_u.params["place_target_entity_id"] == "Bin10g"


# ---------------------------------------------------------------------------
# 9. General-Purpose Skills (Locomotion, Pose Nav, Posture, Arm, Clamp, Wait, Q&A)
# ---------------------------------------------------------------------------


def test_local_rule_general_locomotion_posture_arm_clamp_wait_approach_and_qa() -> None:
    """Verify local_rule parsing & dispatch across ALL new general-purpose robot skills."""
    ents = _workshop_entities(include_bin10g=True)
    obs = _make_obs(ents, sim_time_s=0.0)
    obs["robot_pose_xy_yaw"] = (0.85, -0.30, 0.25)
    obs["start_pose_xy_yaw"] = (0.0, 0.0, 0.0)
    obs["workshop_bounds_m"] = (-16.0, 16.0, -16.0, 16.0)

    # 1. MOVE_RELATIVE: "后退", "后退3米", "后退50厘米", "前进1.5米", "左转90度，然后前进1米", "掉头", "转一圈"
    for phrase, exp_d, exp_t in (
        ("后退", -0.6, 0.0),
        ("后退3米", -3.0, 0.0),
        ("后退50厘米", -0.5, 0.0),
        ("前进1.5米", 1.5, 0.0),
        ("掉头", 0.0, 180.0),
        ("转一圈", 0.0, 360.0),
    ):
        mb = Level15Midbrain(_sai001_manifest(), mode="local_rule")
        mb.on_player_instruction(phrase, obs=obs)
        dec = mb.step(obs)
        assert dec.action == "MOVE_RELATIVE", f"phrase={phrase!r}"
        assert abs(dec.params["distance_m"] - exp_d) < 1e-6, f"phrase={phrase!r}"
        assert abs(dec.params["turn_deg"] - exp_t) < 1e-6, f"phrase={phrase!r}"

    # Chained turn + forward
    mb_turn = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb_turn.on_player_instruction("左转90度，然后前进1米", obs=obs)
    d_t1 = mb_turn.step(obs)
    assert d_t1.action == "MOVE_RELATIVE" and abs(d_t1.params["turn_deg"] - 90.0) < 1e-6
    d_t2 = mb_turn.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=3.0))
    assert d_t2.action == "MOVE_RELATIVE" and abs(d_t2.params["distance_m"] - 1.0) < 1e-6
    d_t3 = mb_turn.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=7.0))
    assert d_t3.action == "COMPLETE"

    # 2. NAVIGATE_TO_POSE: forward ("回到起点") & reverse ("后退到起点位置", "倒车回起点")
    for phrase, exp_rev in (("回到起点", False), ("后退到起点位置", True), ("倒车回起点", True)):
        mb_nav = Level15Midbrain(_sai001_manifest(), mode="local_rule")
        mb_nav.on_player_instruction(phrase, obs=obs)
        dec = mb_nav.step(obs)
        assert dec.action == "NAVIGATE_TO_POSE", f"phrase={phrase!r}"
        assert dec.params["target_xy"] == [0.0, 0.0]
        assert dec.params["target_yaw_rad"] == 0.0
        assert dec.params["reverse"] is exp_rev

    # 3. Chained posture + arm: "蹲下，挥挥手，再站起来"
    mb_pa = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb_pa.on_player_instruction("蹲下，挥挥手，再站起来", obs=obs)
    assert mb_pa.step(obs).params["posture"] == "crouch"
    d_w = mb_pa.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=1.5))
    assert d_w.action == "ARM_ACTION" and d_w.params["pose"] == "wave"
    d_s = mb_pa.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=4.0))
    assert d_s.action == "SET_POSTURE" and d_s.params["posture"] == "stand"
    assert mb_pa.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=5.5)).action == "COMPLETE"

    # 4. CARGO_CLAMP, WAIT, REOBSERVE_SCAN ("打开货仓", "夹紧货仓", "等3秒", "环顾四周")
    mb_cl = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb_cl.on_player_instruction("打开货仓，等3秒，再夹紧货仓", obs=obs)
    dc1 = mb_cl.step(obs)
    assert dc1.action == "CARGO_CLAMP" and dc1.params["state"] == "open"
    dc2 = mb_cl.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=1.5))
    assert dc2.action == "WAIT" and abs(dc2.params["duration_s"] - 3.0) < 1e-6
    dc3 = mb_cl.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=4.6))
    assert dc3.action == "CARGO_CLAMP" and dc3.params["state"] == "close"
    assert mb_cl.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=6.0)).action == "COMPLETE"

    mb_sc = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb_sc.on_player_instruction("环顾四周", obs=obs)
    assert mb_sc.step(obs).action == "REOBSERVE_SCAN"
    assert mb_sc.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=2.0)).action == "COMPLETE"

    # 5. DRIVE_APPROACH ("走到紫色小球旁边") works even when bay is 2/2 FULL and completes on SUCCEEDED!
    obs_full = _make_obs(
        ents,
        containment=ContainmentState(in_bay=True, occupied_slots=(True, True)),
        sim_time_s=0.0,
    )
    mb_ap = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb_ap.on_player_instruction("走到紫色小球旁边", obs=obs_full)
    d_ap = mb_ap.step(obs_full)
    assert d_ap.action == "DRIVE_APPROACH"
    assert d_ap.params["entity_id"] == "Ball15g"
    assert mb_ap.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=4.0)).action == "COMPLETE"

    # 6. REPLY_ONLY ("你现在在哪？货仓里有什么？" & "飞起来") -> does NOT stall or mark completed/paused!
    for q in ("你现在在哪？货仓里有什么？", "飞起来"):
        mb_q = Level15Midbrain(_sai001_manifest(), mode="local_rule")
        mb_q.on_player_instruction(q, obs=obs)
        dq = mb_q.step(obs)
        assert dq.action == "REPLY_ONLY", f"q={q!r}"
        assert dq.user_message
        assert mb_q.get_metrics()["completed"] is False
        assert mb_q.get_metrics()["paused"] is False
        assert mb_q.get_metrics()["asking_player"] is False
        assert mb_q.step(obs).action == "CONTINUE"  # Cleanly back to idle

    # 7. 3-step chained composite: "把黄色小球放到黄色平台上，然后后退到起点位置"
    mb_3 = Level15Midbrain(_sai001_manifest(), mode="local_rule")
    mb_3.on_player_instruction("把黄色小球放到黄色平台上，然后后退到起点位置", obs=obs)
    assert mb_3.plan is not None and len(mb_3.plan.subgoals) == 3
    d3_1 = mb_3.step(obs)
    assert d3_1.action == "PICK_ENTITY" and d3_1.params["entity_id"] == "Ball10g"
    ents_b10 = _workshop_entities(ball10_in_bay=0, include_bin10g=True)
    d3_2 = mb_3.step(
        _make_obs(
            ents_b10,
            containment=ContainmentState(in_bay=True, occupied_slots=(True, False)),
            goal_status="SUCCEEDED",
            sim_time_s=7.0,
        )
    )
    assert d3_2.action == "UNLOAD_ENTITY"
    assert d3_2.params["entity_id"] == "Ball10g"
    assert d3_2.params["place_target_entity_id"] == "Bin10g"
    d3_3 = mb_3.step(
        _make_obs(
            ents,
            containment=ContainmentState(grasped=False, in_bay=False, occupied_slots=(False, False)),
            goal_status="SUCCEEDED",
            sim_time_s=20.0,
        )
    )
    assert d3_3.action == "NAVIGATE_TO_POSE"
    assert d3_3.params["target_xy"] == [0.0, 0.0]
    assert d3_3.params["reverse"] is True
    assert mb_3.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=26.0)).action == "COMPLETE"


def test_live_model_direct_skills_reply_only_and_chained_pick_unload_nav() -> None:
    """Verify mock live_model receives robot_state, dispatches direct skills with 0 extra LLM calls, and chains pick->unload->nav."""

    def _chat_handler(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert path == "/api/chat"
        user_msg = payload["messages"][-1]["content"]
        if "player_instruction: 你现在在哪" in user_msg:
            assert "robot_state:" in user_msg
            assert '"x_m": 1.25' in user_msg
            content = json.dumps(
                {
                    "subgoals": [],
                    "forbidden_kinds": [],
                    "forbidden_ids": [],
                    "on_complete": "reply_only",
                    "user_message": "我现在位于 (1.25, -0.40)，货仓目前为空。",
                },
                ensure_ascii=False,
            )
            return 200, {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 310,
                "eval_count": 32,
            }
        if "player_instruction: 后退3米" in user_msg:
            assert "robot_state:" in user_msg
            content = json.dumps(
                {
                    "subgoals": [
                        {
                            "subgoal_id": "sg_1",
                            "op": "move_relative",
                            "target_query": "",
                            "target_zone": "",
                            "constraints": [],
                            "params": {"distance_m": -3.0, "turn_deg": 0.0},
                        }
                    ],
                    "forbidden_kinds": [],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                }
            )
            return 200, {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 300,
                "eval_count": 40,
            }
        if "player_instruction: 把黄色小球放到黄色平台上，然后后退到起点位置" in user_msg:
            content = json.dumps(
                {
                    "subgoals": [
                        {
                            "subgoal_id": "sg_1",
                            "op": "pick_and_stow",
                            "target_query": "Ball10g",
                            "target_zone": "blue_bay",
                            "constraints": ["entity_id:Ball10g"],
                        },
                        {
                            "subgoal_id": "sg_2",
                            "op": "unload_from_bay",
                            "target_query": "place on yellow platform Bin10g",
                            "target_zone": "Bin10g",
                            "constraints": ["entity_id:Ball10g", "place_on:Bin10g"],
                        },
                        {
                            "subgoal_id": "sg_3",
                            "op": "navigate_to_pose",
                            "target_query": "start_pose",
                            "target_zone": "",
                            "constraints": [],
                            "params": {"target_x": 0.0, "target_y": 0.0, "target_yaw_deg": 0.0, "reverse": True},
                        },
                    ],
                    "forbidden_kinds": [],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                }
            )
            return 200, {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 420,
                "eval_count": 95,
            }
        # candidate_select for sg_1 pick
        return 200, {
            "model": "qwen3.5:9b",
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "selected_candidate_id": "cand_sg_1_Ball10g_pick",
                        "action": "PICK_ENTITY",
                        "reason": "Ball10g",
                        "user_message": "抓取 Ball10g",
                    },
                    ensure_ascii=False,
                ),
            },
            "prompt_eval_count": 190,
            "eval_count": 25,
        }

    with _MockOllamaServer(["qwen3.5:9b"], _chat_handler) as srv:
        client = AsyncOpenAIClient(base_url=srv.api_chat_url, model="qwen3.5:9b", disable_thinking=True)
        mb = Level15Midbrain(_sai001_manifest(), mode="live_model", llm_client=client)
        ents = _workshop_entities(include_bin10g=True)
        obs = _make_obs(ents, sim_time_s=0.1)
        obs["robot_pose_xy_yaw"] = (1.25, -0.40, 0.0)
        obs["start_pose_xy_yaw"] = (0.0, 0.0, 0.0)

        # 1. REPLY_ONLY in live_model
        mb.on_player_instruction("你现在在哪？", obs=obs)
        d_reply = None
        for i in range(60):
            d = mb.step(obs)
            if d.action == "REPLY_ONLY":
                d_reply = d
                break
            time.sleep(0.01)
        assert d_reply is not None
        assert "1.25" in d_reply.user_message
        assert d_reply.prompt_tokens == 310
        assert mb.get_metrics()["paused"] is False
        assert mb.step(obs).action == "CONTINUE"

        # 2. Direct MOVE_RELATIVE ("后退3米") -> strictly 1 LLM call (0 extra candidate_select calls!)
        calls_before = mb.model_calls
        mb.on_player_instruction("后退3米", obs=obs)
        d_back = None
        for i in range(60):
            d = mb.step(obs)
            if d.action == "MOVE_RELATIVE":
                d_back = d
                break
            time.sleep(0.01)
        assert d_back is not None
        assert abs(d_back.params["distance_m"] - (-3.0)) < 1e-6
        assert d_back.prompt_tokens == 300
        assert mb.model_calls == calls_before + 1
        assert mb.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=15.0)).action == "COMPLETE"

        # 3. Chained pick -> unload -> reverse navigate_to_pose
        mb.on_player_instruction("把黄色小球放到黄色平台上，然后后退到起点位置", obs=obs)
        d_p = None
        for i in range(80):
            d = mb.step(obs)
            if d.action == "PICK_ENTITY":
                d_p = d
                break
            time.sleep(0.01)
        assert d_p is not None and d_p.params["entity_id"] == "Ball10g"

        ents_b10 = _workshop_entities(ball10_in_bay=0, include_bin10g=True)
        d_u = mb.step(
            _make_obs(
                ents_b10,
                containment=ContainmentState(in_bay=True, occupied_slots=(True, False)),
                goal_status="SUCCEEDED",
                sim_time_s=8.0,
            )
        )
        assert d_u.action == "UNLOAD_ENTITY"
        assert d_u.params["entity_id"] == "Ball10g"
        assert d_u.params["place_target_entity_id"] == "Bin10g"

        d_n = mb.step(
            _make_obs(
                ents,
                containment=ContainmentState(grasped=False, in_bay=False, occupied_slots=(False, False)),
                goal_status="SUCCEEDED",
                sim_time_s=22.0,
            )
        )
        assert d_n.action == "NAVIGATE_TO_POSE"
        assert d_n.params["target_xy"] == [0.0, 0.0]
        assert d_n.params["reverse"] is True
        assert mb.step(_make_obs(ents, goal_status="SUCCEEDED", sim_time_s=30.0)).action == "COMPLETE"
        mb.close()


# ---------------------------------------------------------------------------
# 10. Parse-Error Retry & Non-Disconnect, Recent History, Place Offsets & Reflection
# ---------------------------------------------------------------------------


def test_parse_error_retry_recovery_and_non_disconnect_isolation() -> None:
    """Verify 1x compact JSON repair retry, ModelOutputParseError != BackendUnavailableError, and non-poisoned next turn."""
    calls = {"n": 0, "mode": "recover_on_retry"}

    def _chat_handler(_path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        calls["n"] += 1
        assert payload["options"]["num_predict"] == 1500
        if calls["mode"] == "recover_on_retry":
            if calls["n"] == 1:
                # Truncated JSON on attempt 1
                return 200, {
                    "model": "qwen3.5:9b",
                    "message": {"role": "assistant", "content": '{"subgoals": [{"subgoal_id": "sg_1", "op": "move_rel'},
                    "prompt_eval_count": 300,
                    "eval_count": 560,
                }
            # Attempt 2 (repair retry) receives compact instruction and returns valid JSON
            assert "compact valid JSON" in payload["messages"][-1]["content"]
            return 200, {
                "model": "qwen3.5:9b",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "subgoals": [
                                {"subgoal_id": "sg_1", "op": "move_relative", "params": {"distance_m": -1.0, "turn_deg": 0.0}}
                            ],
                            "forbidden_kinds": [],
                            "forbidden_ids": [],
                            "on_complete": "wait_here",
                            "user_message": "好的，后退1米。",
                        },
                        ensure_ascii=False,
                    ),
                },
                "prompt_eval_count": 320,
                "eval_count": 48,
            }
        if calls["mode"] == "always_bad":
            return 200, {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": '{"subgoals": [TRUNCATED'},
                "prompt_eval_count": 300,
                "eval_count": 1500,
            }
        # Next turn succeeds cleanly after parse error!
        return 200, {
            "model": "qwen3.5:9b",
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "subgoals": [
                            {"subgoal_id": "sg_1", "op": "move_relative", "params": {"distance_m": -2.0, "turn_deg": 0.0}}
                        ],
                        "forbidden_kinds": [],
                        "forbidden_ids": [],
                        "on_complete": "wait_here",
                    }
                ),
            },
            "prompt_eval_count": 280,
            "eval_count": 35,
        }

    with _MockOllamaServer(["qwen3.5:9b"], _chat_handler) as srv:
        with AsyncOpenAIClient(base_url=srv.api_chat_url, model="qwen3.5:9b") as client:
            # (a) Attempt 1 truncated -> automatic repair retry succeeds and sums real tokens!
            rep = client.submit_intent_parse(1, "后退1米", []).result(timeout=3.0)
            assert calls["n"] == 2
            assert rep.measured_prompt_tokens == 300 + 320
            assert rep.measured_completion_tokens == 560 + 48
            assert rep.plan.subgoals[0].op == "move_relative"

            # (b) Both attempts malformed -> raises ModelOutputParseError (NOT BackendUnavailableError!)
            calls["mode"] = "always_bad"
            with pytest.raises(ModelOutputParseError):
                client.submit_intent_parse(2, "重做", []).result(timeout=3.0)

            # (c) Level15Midbrain reports live_model:parse_error (service still online) and does NOT poison next epoch!
            mb = Level15Midbrain(_sai001_manifest(), mode="live_model", llm_client=client)
            obs = _make_obs(_workshop_entities(include_bin10g=True), sim_time_s=1.0)
            mb.on_player_instruction("重做", obs=obs)
            d_err = None
            for _ in range(60):
                d = mb.step(obs)
                if d.decision_source == "live_model:parse_error":
                    d_err = d
                    break
                time.sleep(0.01)
            assert d_err is not None
            assert d_err.action == "ASK_PLAYER"
            assert d_err.decision_source == "live_model:parse_error"
            assert "服务仍在线" in d_err.user_message
            assert "error" in d_err.params
            assert mb._backend_error_msg is None

            # Next turn works immediately with zero poisoned backend state!
            calls["mode"] = "healthy_next"
            mb.on_player_instruction("后退2米", obs=obs)
            d_ok = None
            for _ in range(60):
                d = mb.step(obs)
                if d.action == "MOVE_RELATIVE":
                    d_ok = d
                    break
                time.sleep(0.01)
            assert d_ok is not None
            assert abs(d_ok.params["distance_m"] - (-2.0)) < 1e-6


def test_recent_history_multiturn_reflection_and_place_offset_xy_dispatch() -> None:
    """Verify recent_history + live pos_world_m forwarding, reflection user_message surfacing, and place_offset_xy."""
    seen_texts: list[str] = []

    def _chat_handler(_path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        user_msg = payload["messages"][-1]["content"]
        seen_texts.append(user_msg)
        if "player_instruction:" in user_msg and "你失败了" in user_msg:
            # Verify turn-2 receives turn-1 history AND live pos_world_m!
            assert "recent_history:" in user_msg
            assert "player_instruction" in user_msg
            assert "intent_parsed" in user_msg
            assert "pos_world_m" in user_msg
            content = json.dumps(
                {
                    "subgoals": [
                        {
                            "subgoal_id": "sg_1",
                            "op": "unload_from_bay",
                            "target_query": "Ball10g",
                            "target_zone": "Bin10g",
                            "constraints": ["entity_id:Ball10g", "place_on:Bin10g"],
                            "params": {"place_offset_x": -0.024, "place_offset_y": 0.0},
                        },
                        {
                            "subgoal_id": "sg_2",
                            "op": "unload_from_bay",
                            "target_query": "Ball15g",
                            "target_zone": "Bin10g",
                            "constraints": ["entity_id:Ball15g", "place_on:Bin10g"],
                            "params": {"place_offset_x": 0.024, "place_offset_y": 0.0},
                        },
                    ],
                    "forbidden_kinds": [],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                    "user_message": "反思：上次两球都放在中心导致互相挤落，现在改为左右错开 ±0.024m 放置。",
                },
                ensure_ascii=False,
            )
            return 200, {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 480,
                "eval_count": 135,
            }
        if "player_instruction:" in user_msg:
            content = json.dumps(
                {
                    "subgoals": [
                        {"subgoal_id": "sg_1", "op": "move_relative", "params": {"distance_m": -0.6, "turn_deg": 0.0}}
                    ],
                    "forbidden_kinds": [],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                }
            )
            return 200, {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 300,
                "eval_count": 40,
            }
        # Candidate select for sg_1 / sg_2 unload
        req = json.loads(user_msg)
        if req["subgoal"]["subgoal_id"] == "sg_1":
            sel_id = "cand_sg_1_Ball10g_unload"
        else:
            sel_id = "cand_sg_2_Ball15g_unload"
        return 200, {
            "model": "qwen3.5:9b",
            "message": {
                "role": "assistant",
                "content": json.dumps(
                    {"selected_candidate_id": sel_id, "action": "UNLOAD_ENTITY", "reason": "offset unload", "user_message": ""}
                ),
            },
            "prompt_eval_count": 210,
            "eval_count": 26,
        }

    with _MockOllamaServer(["qwen3.5:9b"], _chat_handler) as srv:
        client = AsyncOpenAIClient(base_url=srv.api_chat_url, model="qwen3.5:9b")
        mb = Level15Midbrain(_sai001_manifest(), mode="live_model", llm_client=client)
        ents_both_in_bay = _workshop_entities(ball10_in_bay=0, ball15_in_bay=1, include_bin10g=True)
        obs_both = _make_obs(
            ents_both_in_bay,
            containment=ContainmentState(in_bay=True, clamped=True, occupied_slots=(True, True)),
            sim_time_s=1.0,
        )

        # Turn 1 completes -> recorded in _history_tail (including plan_complete)
        mb.on_player_instruction("后退", obs=obs_both)
        for _ in range(60):
            if mb.step(obs_both).action == "MOVE_RELATIVE":
                break
            time.sleep(0.01)
        assert mb.step(_make_obs(ents_both_in_bay, goal_status="SUCCEEDED", sim_time_s=4.0)).action == "COMPLETE"

        # Turn 2: user criticizes failure -> VLM receives recent_history, surfaces reflection user_message,
        # and emits UNLOAD_ENTITY with place_offset_xy=[-0.024, 0.0] then [+0.024, 0.0]!
        mb.on_player_instruction("你失败了 刚刚 重新规划。你把球放到一起 互相挤开了", obs=obs_both)
        saw_reflection = False
        d_u1 = None
        for i in range(80):
            d = mb.step(_make_obs(ents_both_in_bay, containment=obs_both["containment"], sim_time_s=5.0 + 0.02 * i))
            if "互相挤落" in d.user_message and "VLM 规划 2 步" in d.user_message:
                saw_reflection = True
            if d.action == "UNLOAD_ENTITY":
                d_u1 = d
                break
            time.sleep(0.01)
        assert saw_reflection is True
        assert d_u1 is not None
        assert d_u1.params["entity_id"] == "Ball10g"
        assert d_u1.params["place_target_entity_id"] == "Bin10g"
        assert d_u1.params["place_offset_xy"] == [-0.024, 0.0]

        # sg_1 finishes -> Ball10g exits bay -> sg_2 (single feasible Ball15g in bay!) gets place_offset_xy=[+0.024, 0.0]!
        ents_one_left = _workshop_entities(ball10_in_bay=None, ball15_in_bay=1, include_bin10g=True)
        d_u2 = mb.step(
            _make_obs(
                ents_one_left,
                containment=ContainmentState(grasped=False, in_bay=True, occupied_slots=(False, True)),
                goal_status="SUCCEEDED",
                sim_time_s=18.0,
            )
        )
        assert d_u2.action == "UNLOAD_ENTITY"
        assert d_u2.params["entity_id"] == "Ball15g"
        assert d_u2.params["place_target_entity_id"] == "Bin10g"
        assert d_u2.params["place_offset_xy"] == [0.024, 0.0]
        mb.close()





