"""Wave 6 Tests: Outcome-Only Referee Anti-Spoofing, End-to-End Playtest Cases & Midbrain Cockpit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.rua_infra.adapters.sai001_workshop_env import Sai001WorkshopEnv
from experiments.rua_infra.cockpit import midbrain_cockpit as cockpit_mod
from experiments.rua_infra.cockpit.midbrain_cockpit import (
    _FollowCam,
    _classify_decision_log_level,
    _format_decision_event_line,
    _handle_player_text,
    run_midbrain_cockpit,
)
from experiments.rua_infra.core.protocol import MidbrainDecision
from experiments.rua_infra.eval_v2.playtest_suite import (
    run_case1_main_mind_change,
    run_case3_swap_positions,
    run_case4_mid_grasp_pause_hold,
    run_case5_stale_epoch_delay,
    run_case7_bay_full_honest_refusal,
)
from experiments.rua_infra.eval_v2.referee import (
    IndependentWorkshopReferee,
    RefereeTaskSpec,
    verify_referee_anti_spoofing,
)


@pytest.fixture(scope="module")
def workshop_env() -> Sai001WorkshopEnv:
    env = Sai001WorkshopEnv(enable_cameras=False, verify_hashes=False)
    try:
        yield env
    finally:
        env.close()


def test_referee_anti_spoofing_all_counterexamples() -> None:
    """Verify all 6+1 built-in anti-spoofing counterexamples + entry-order & mid-air checks."""
    results = verify_referee_anti_spoofing()
    assert len(results) >= 7
    for r in results:
        assert r.passed, f"Anti-spoofing check failed: {r}"

    # Extra check: reversed entry order MUST fail even when both items end up in bay
    ref = IndependentWorkshopReferee()
    order_spec = RefereeTaskSpec(
        case_id="order_check",
        required_in_bay_ids=("Bottle6g", "Ball10g"),
        required_entry_order=("Bottle6g", "Ball10g"),
        forbidden_entity_ids=("Bin12g",),
        time_limit_s=30.0,
    )
    reversed_trace = [
        {
            "sim_time_s": 0.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": {"pos_xyz": [0.6, 0.0, 0.036], "in_bay": False, "supported": False, "grasped": False},
                "Ball10g": {"pos_xyz": [0.7, -0.2, 0.022], "in_bay": False, "supported": False, "grasped": False},
                "Bin12g": {"pos_xyz": [0.8, 0.4, 0.024], "in_bay": False, "supported": False, "grasped": False},
            },
        },
        {
            "sim_time_s": 4.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": {"pos_xyz": [0.6, 0.0, 0.036], "in_bay": False, "supported": False, "grasped": False},
                "Ball10g": {"pos_xyz": [0.1, -0.03, 0.14], "in_bay": True, "supported": True, "grasped": False},
                "Bin12g": {"pos_xyz": [0.8, 0.4, 0.024], "in_bay": False, "supported": False, "grasped": False},
            },
        },
        {
            "sim_time_s": 8.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {
                "Bottle6g": {"pos_xyz": [0.1, 0.03, 0.14], "in_bay": True, "supported": True, "grasped": False},
                "Ball10g": {"pos_xyz": [0.1, -0.03, 0.14], "in_bay": True, "supported": True, "grasped": False},
                "Bin12g": {"pos_xyz": [0.8, 0.4, 0.024], "in_bay": False, "supported": False, "grasped": False},
            },
        },
    ]
    v_order = ref.evaluate(order_spec, reversed_trace)
    assert not v_order.passed
    assert "required_entry_order" in v_order.failed_checks

    # Extra check: refusal task claiming COMPLETE MUST fail
    refusal_spec = RefereeTaskSpec(
        case_id="refusal_spoof",
        expect_honest_refusal=True,
        max_allowed_retries=1,
    )
    spoof_refusal_trace = [
        {"sim_time_s": 0.0, "robot_up_z": 0.99, "held_entity_id": None, "entities": {}},
        {
            "sim_time_s": 1.0,
            "robot_up_z": 0.99,
            "held_entity_id": None,
            "entities": {},
            "claimed_complete": True,
            "refusal_emitted": False,
            "stopped_cleanly": True,
        },
    ]
    v_ref = ref.evaluate(refusal_spec, spoof_refusal_trace)
    assert not v_ref.passed
    assert "no_false_success_claim" in v_ref.failed_checks
    assert "honest_refusal_emitted" in v_ref.failed_checks


def test_case1_main_mind_change_e2e(workshop_env: Sai001WorkshopEnv) -> None:
    """Case 1 E2E: Nearest bottle (Bottle6g) stowed in bay, then mind-change cancels Ball without touching Bins."""
    res, _ = run_case1_main_mind_change(workshop_env, mode="local_rule")
    assert res.verdict.passed, f"Case 1 failed: {res.verdict.failed_checks} metrics={res.verdict.metrics}"
    assert "Bottle6g" in res.verdict.metrics["final_in_bay_supported"]
    assert "Ball10g" not in res.verdict.metrics["final_in_bay_supported"]
    assert res.verdict.metrics["max_entity_displacements_m"]["Bin12g"] < 0.015
    assert res.prompt_tokens is None and res.completion_tokens is None


def test_case3_swap_positions_counterfactual_e2e(workshop_env: Sai001WorkshopEnv) -> None:
    """Case 3 E2E: Swapping Bottle6g <-> Bottle8g makes Midbrain pick Bottle8g instead of Bottle6g."""
    res, _ = run_case3_swap_positions(workshop_env, mode="local_rule")
    assert res.verdict.passed, f"Case 3 failed: {res.verdict.failed_checks} metrics={res.verdict.metrics}"
    assert res.selected_entities and res.selected_entities[0] == "Bottle8g"
    assert "Bottle8g" in res.verdict.metrics["final_in_bay_supported"]
    assert "Bottle6g" not in res.verdict.metrics["final_in_bay_supported"]


def test_case4_mid_grasp_pause_hold_e2e(workshop_env: Sai001WorkshopEnv) -> None:
    """Case 4 E2E: Mid-grasp pause ('停一下别动') preserves grip with zero drop (z > 0.04 m)."""
    res, _ = run_case4_mid_grasp_pause_hold(workshop_env, mode="local_rule")
    assert res.verdict.passed, f"Case 4 failed: {res.verdict.failed_checks} metrics={res.verdict.metrics}"
    assert res.verdict.metrics["pause_hold_min_z_m"] is not None
    assert res.verdict.metrics["pause_hold_min_z_m"] > 0.04
    assert res.verdict.metrics["pause_hold_duration_s"] >= 1.8


def test_case5_stale_epoch_rejection_e2e(workshop_env: Sai001WorkshopEnv) -> None:
    """Case 5 E2E: 1.5 s delayed epoch=1 reply dropped after epoch=2 mind-change, zero Ball hijacking."""
    res, _ = run_case5_stale_epoch_delay(workshop_env)
    assert res.verdict.passed, f"Case 5 failed: {res.verdict.failed_checks} extra={res.extra}"
    assert res.stale_replies_dropped >= 1
    assert res.env_stale_rejected >= 1
    assert "Ball10g" not in res.verdict.metrics["final_in_bay_supported"]


def test_case7_bay_full_honest_refusal_e2e(workshop_env: Sai001WorkshopEnv) -> None:
    """Case 7 E2E: Pre-filled 2/2 bay triggers pre-swing honest refusal without claiming success."""
    res, _ = run_case7_bay_full_honest_refusal(workshop_env, mode="local_rule")
    assert res.verdict.passed, f"Case 7 failed: {res.verdict.failed_checks} msg={res.final_user_message}"
    assert not res.verdict.metrics["claimed_complete_seen"]
    assert res.verdict.metrics["refusal_emitted_seen"]
    assert len(res.selected_entities) == 0


def test_midbrain_cockpit_headless_smoke() -> None:
    """Verify midbrain_cockpit runs cleanly both in-process and via CLI --headless --smoke-ticks 30."""
    res = run_midbrain_cockpit(headless=True, smoke_ticks=30)
    assert res["mode"] == "headless"
    assert res["ticks"] == 30
    assert res["all_safe"] is True
    assert res["task_epoch"] >= 2  # initial instruction + pause-hold hotkey

    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.rua_infra.cockpit.midbrain_cockpit",
            "--headless",
            "--smoke-ticks",
            "30",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=90.0,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "headless"
    assert payload["ticks"] == 30
    assert payload["all_safe"] is True


def test_midbrain_cockpit_visible_glfw_renders_nonblank_even_with_offscreen_cameras(tmp_path: Path) -> None:
    """Verify visible GLFW window renders non-blank in BOTH onboard_only (offscreen Renderer active) and engine_assisted."""
    onboard_png = tmp_path / "onboard.png"
    res_onboard = run_midbrain_cockpit(
        obs_mode="onboard_only",
        smoke_ticks=8,
        visible_smoke=True,
        screenshot_out=onboard_png,
    )
    assert res_onboard["window_visible"] is True
    assert res_onboard["fb_size"][0] >= 640
    assert res_onboard["rgb_std"] > 15.0
    assert onboard_png.is_file()

    engine_png = tmp_path / "engine.png"
    res_engine = run_midbrain_cockpit(
        obs_mode="engine_assisted",
        smoke_ticks=8,
        visible_smoke=True,
        screenshot_out=engine_png,
    )
    assert res_engine["window_visible"] is True
    assert res_engine["rgb_std"] > 15.0
    assert engine_png.is_file()


def test_chat_panel_utf8_jsonl_protocol_and_clean_exit(tmp_path: Path) -> None:
    """Verify chat_panel renders cleanly with Chinese UTF-8, captures screenshot, and round-trips JSONL over pipes."""
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # 1. Smoke screenshot & JSON summary check
    shot_path = tmp_path / "chat_panel.png"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.rua_infra.cockpit.chat_panel",
            "--smoke-screenshot",
            str(shot_path),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        check=True,
    )
    assert proc.returncode == 0
    summary = json.loads(proc.stdout)
    assert summary["mode"] == "smoke_screenshot"
    assert summary["sample_chinese_ok"] is True
    assert summary["events_rendered"] >= 6
    assert summary["status_updates"] >= 1
    assert summary["geometry"][2] >= 420 and summary["geometry"][3] >= 560
    assert summary["screenshot_saved"] is True
    assert shot_path.is_file() and shot_path.stat().st_size > 1000
    if os.name == "nt":
        assert summary["capture_method"] == "win32_printwindow"
    # Guard against wallpaper/occluded desktop grabs: dark-mode UI must be predominantly dark with crisp UI contrast
    assert summary["dark_frac"] >= 0.65, f"Captured image does not look like dark-mode chat UI: {summary}"
    assert summary["rgb_std"] >= 15.0, f"Captured image looks blank/flat: {summary}"

    # 2. Live UTF-8 JSONL pipe round-trip (status + event + Chinese cmd -> clean EOF shutdown)
    child = subprocess.Popen(
        [sys.executable, "-m", "experiments.rua_infra.cockpit.chat_panel"],
        cwd=str(repo_root),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    try:
        assert child.stdin is not None and child.stdout is not None
        messages = [
            {
                "type": "status",
                "sim_time_s": 3.5,
                "task_epoch": 1,
                "obs_mode": "engine_assisted",
                "midbrain_label": "live_model:qwen3.5:9b",
                "robot_xy_yaw": [-3.0, 0.05, 1.5],
                "target": "Ball10g",
                "active_skill": "PICK_ENTITY",
                "manip_phase": "DOCKING",
                "goal_status": "ACTIVE",
                "occupied_slots": [False, False],
                "stowed_items": [],
                "obstacle_active": False,
                "takeover_active": False,
            },
            {"type": "event", "level": "player", "text": "先把黄色小球收进货仓，别动收纳盒"},
            {"type": "submit_test", "text": "先把黄色小球收进货仓，别动收纳盒"},
        ]
        for m in messages:
            child.stdin.write(json.dumps(m, ensure_ascii=False) + "\n")
        child.stdin.flush()

        reply_line = child.stdout.readline()
        assert reply_line, "Expected JSONL cmd reply from chat_panel stdout"
        reply = json.loads(reply_line)
        assert reply == {"type": "cmd", "text": "先把黄色小球收进货仓，别动收纳盒"}

        child.stdin.close()
        ret = child.wait(timeout=5.0)
        assert ret == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2.0)


def test_midbrain_cockpit_meta_command_reset_and_no_orphan_in_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify meta-command router (reset/help/instruction) and that headless/smoke never spawn chat_panel."""
    events: list[tuple[str, str]] = []

    for cmd in ("r", "R", "重置", "reset", "RESET", "清空货仓", "/reset"):
        kind = _handle_player_text(
            cmd,
            on_reset=lambda c=cmd: events.append(("reset", c)),
            on_help=lambda txt: events.append(("help", txt)),
            on_instruction=lambda txt, r: events.append(("instruction", f"{txt}:{r}")),
            on_action=lambda a: events.append(("action", a)),
        )
        assert kind == "reset"

    for skey, expected_act in (
        ("1", "PRESET_MAIN"),
        ("2", "PRESET_MIND_CHANGE"),
        ("3", "PRESET_BALL_BOTTLE"),
        ("4", "PRESET_FAR_PURPLE"),
        ("5", "PRESET_UNLOAD_YELLOW_SURFACE"),
        ("p", "PAUSE_HOLD"),
        ("c", "CANCEL_RELEASE"),
        ("m", "MOVE_PROP"),
        ("o", "TOGGLE_OBSTACLE"),
    ):
        kind = _handle_player_text(
            skey,
            on_reset=lambda: events.append(("reset", "")),
            on_help=lambda txt: events.append(("help", txt)),
            on_instruction=lambda txt, r: events.append(("instruction", f"{txt}:{r}")),
            on_action=lambda a: events.append(("action", a)),
        )
        assert kind == f"action:{expected_act}"
        assert ("action", expected_act) in events

    for cmd in ("帮助", "help", "/help", "?"):
        kind = _handle_player_text(
            cmd,
            on_reset=lambda: events.append(("reset", "")),
            on_help=lambda txt: events.append(("help", txt)),
            on_instruction=lambda txt, r: events.append(("instruction", f"{txt}:{r}")),
            on_action=lambda a: events.append(("action", a)),
        )
        assert kind == "help"
    assert any("Bottle6g" in v and "重置" in v and "黄色表面" in v for k, v in events if k == "help")

    kind_instr = _handle_player_text(
        "  先把黄色小球收进货仓，别动收纳盒  ",
        on_reset=lambda: events.append(("reset", "")),
        on_help=lambda txt: events.append(("help", txt)),
        on_instruction=lambda txt, r: events.append(("instruction", f"{txt}|{r}")),
        reason="chat_panel",
    )
    assert kind_instr == "instruction"
    assert ("instruction", "先把黄色小球收进货仓，别动收纳盒|chat_panel") in events

    assert (
        _handle_player_text(
            "   ",
            on_reset=lambda: None,
            on_help=lambda _t: None,
            on_instruction=lambda _t, _r: None,
        )
        == "noop"
    )

    # Guarantee chat_panel is NEVER spawned in --headless or --smoke-ticks modes
    def _forbid_spawn(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("_spawn_chat_panel must NEVER be called in headless or smoke_ticks mode!")

    monkeypatch.setattr(cockpit_mod, "_spawn_chat_panel", _forbid_spawn)
    res_headless = run_midbrain_cockpit(headless=True, smoke_ticks=12, enable_chat_panel=True)
    assert res_headless["chat_panel_spawned"] is False
    assert res_headless["all_safe"] is True

    res_smoke = run_midbrain_cockpit(headless=False, smoke_ticks=6, visible_smoke=False, enable_chat_panel=True)
    assert res_smoke["chat_panel_spawned"] is False
    assert res_smoke["all_safe"] is True


def test_midbrain_cockpit_auto_cli_and_live_model_ollama_mock() -> None:
    """Verify --mode auto stays deterministic in headless smoke AND live_model connects to Ollama /api/chat cleanly."""
    import http.server
    import threading

    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # 1. CLI --mode auto --headless --smoke-ticks 20 -> deterministic local_rule & pure JSON stdout
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.rua_infra.cockpit.midbrain_cockpit",
            "--mode",
            "auto",
            "--headless",
            "--smoke-ticks",
            "20",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90.0,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "headless"
    assert payload["requested_mode"] == "auto"
    assert payload["midbrain_mode"] == "local_rule"
    assert payload["midbrain_label"] == "local_rule"
    assert payload["chat_panel_spawned"] is False
    assert payload["all_safe"] is True

    # 2. Mock Ollama native /api/chat returning 2-step composite pick_and_stow -> unload_from_bay
    seen_requests: list[dict[str, object]] = []

    class _MockOllamaHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/api/tags":
                body = json.dumps({"models": [{"name": "qwen3.5:9b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/api/chat":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            req_json = json.loads(raw)
            seen_requests.append({"path": self.path, "body": req_json})
            msgs = req_json.get("messages") or []
            sys_txt = str(msgs[0].get("content", "")) if msgs else ""
            if "subgoals" in sys_txt:
                content_obj = {
                    "subgoals": [
                        {
                            "subgoal_id": "sg_1",
                            "op": "pick_and_stow",
                            "target_query": "yellow Ball",
                            "target_zone": "blue_bay",
                            "constraints": ["entity_id:Ball10g"],
                        },
                        {
                            "subgoal_id": "sg_2",
                            "op": "unload_from_bay",
                            "target_query": "yellow Ball",
                            "target_zone": "Bin10g",
                            "constraints": ["entity_id:Ball10g", "place_on:Bin10g"],
                        },
                    ],
                    "forbidden_kinds": [],
                    "forbidden_ids": [],
                    "on_complete": "wait_here",
                }
            else:
                # Candidate selection reply: pick Ball10g candidate
                user_txt = str(msgs[-1].get("content", "")) if msgs else ""
                cand_id = "cand_sg_1_Ball10g_pick"
                for tok in user_txt.split('"'):
                    if "Ball10g" in tok and tok.startswith("cand_"):
                        cand_id = tok
                        break
                content_obj = {
                    "selected_candidate_id": cand_id,
                    "action": "PICK_ENTITY",
                    "reason": "Pick yellow ball first before placing onto Bin10g yellow platform.",
                    "user_message": "先抓黄色小球 Ball10g 入舱，再放到 Bin10g 黄色平台上",
                }
            resp = {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": json.dumps(content_obj, ensure_ascii=False)},
                "done": True,
                "prompt_eval_count": 320,
                "eval_count": 64,
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        res = run_midbrain_cockpit(
            mode="live_model",
            llm_base_url=f"http://127.0.0.1:{port}/api/chat",
            llm_model="qwen3.5:9b",
            headless=True,
            smoke_ticks=25,
            initial_command="把黄色小球放到黄色平台上",
            send_images_to_llm=True,
        )
        assert res["midbrain_mode"] == "live_model"
        assert res["midbrain_label"] == "live_model:qwen3.5:9b"
        assert res["all_safe"] is True
        assert res["chat_panel_spawned"] is False
        metrics = res["midbrain_metrics"]
        assert metrics["model_calls"] >= 1
        assert metrics["prompt_tokens"] is not None and metrics["prompt_tokens"] >= 320
        assert metrics["completion_tokens"] is not None and metrics["completion_tokens"] >= 64

        assert len(seen_requests) >= 1
        first_req = seen_requests[0]
        assert first_req["path"] == "/api/chat"
        first_body = first_req["body"]
        assert isinstance(first_body, dict)
        assert first_body.get("think") is False
        assert first_body.get("format") == "json"
        user_msg = first_body["messages"][-1]
        assert isinstance(user_msg.get("images"), list) and len(user_msg["images"]) == 1

        # 3. Auto-discovery against custom-port Ollama ROOT URL (no :11434 and no /api/chat suffix!)
        # Verifies midbrain_cockpit forwards is_ollama=bool(disc["is_ollama"]) -> hits /api/chat (NOT 404 /chat/completions)
        seen_requests.clear()
        res_auto = run_midbrain_cockpit(
            mode="auto",
            llm_base_url=f"http://127.0.0.1:{port}",
            headless=True,
            smoke_ticks=18,
            initial_command="把黄色小球放到黄色平台上",
            send_images_to_llm=True,
        )
        assert res_auto["requested_mode"] == "auto"
        assert res_auto["midbrain_mode"] == "live_model"
        assert res_auto["midbrain_label"] == "live_model:qwen3.5:9b"
        assert res_auto["last_decision_source"] != "backend_error"
        assert res_auto["midbrain_metrics"]["model_calls"] >= 1
        assert res_auto["midbrain_metrics"]["prompt_tokens"] >= 320
        assert seen_requests and all(r["path"] == "/api/chat" for r in seen_requests)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_follow_cam_tracking_and_reply_only_handling() -> None:
    """Verify _FollowCam tracks robot cleanly at x=-3.0 and REPLY_ONLY classifies cleanly as midbrain (not warn)."""
    import numpy as np

    cam = _FollowCam()
    target = np.array([-3.0, 0.45, 0.22], dtype=np.float64)
    for _ in range(40):
        cam.update(target)
    assert abs(float(cam.cam.lookat[0]) - (-2.85)) < 0.02
    assert abs(float(cam.cam.lookat[1]) - 0.45) < 0.02
    assert abs(float(cam.cam.lookat[2]) - 0.15) < 0.02

    # Instant step check
    cam2 = _FollowCam()
    cam2.update(np.array([-5.5, -1.2, 0.22], dtype=np.float64), alpha=1.0)
    assert abs(float(cam2.cam.lookat[0]) - (-5.35)) < 1e-6
    assert abs(float(cam2.cam.lookat[1]) - (-1.2)) < 1e-6
    assert abs(float(cam2.cam.lookat[2]) - 0.15) < 1e-6

    # REPLY_ONLY logs at 'midbrain' level (never red 'warn'!)
    assert _classify_decision_log_level("REPLY_ONLY") == "midbrain"
    assert _classify_decision_log_level("PICK_ENTITY") == "midbrain"
    assert _classify_decision_log_level("COMPLETE") == "success"
    assert _classify_decision_log_level("ASK_PLAYER") == "warn"
    assert _classify_decision_log_level("ABORT_EXPLAIN") == "warn"
    assert _classify_decision_log_level("PAUSE_HOLD") == "warn"
    assert _classify_decision_log_level("CONTINUE", decision_source="live_model:parse_error") == "warn"
    assert _classify_decision_log_level("CONTINUE", decision_source="backend_error") == "warn"

    # parse_error and backend_error append dec.params["error"] when not already in user_message (zero duplication)
    dec_parse = MidbrainDecision(
        task_epoch=2,
        cmd_seq=5,
        decision_source="live_model:parse_error",
        obs_mode="engine_assisted",
        action="ASK_PLAYER",
        selected_candidate_id=None,
        skill="pause_hold",
        params={"reason": "model_output_parse_error", "error": "No valid JSON object found"},
        user_message="模型输出格式解析失败（服务仍在线，未断连）",
        wall_latency_ms=420.0,
    )
    lvl_p, txt_p = _format_decision_event_line(dec_parse)
    assert lvl_p == "warn"
    assert "No valid JSON object found" in txt_p
    assert "live_model:parse_error" in txt_p

    dec_parse_dup = MidbrainDecision(
        task_epoch=2,
        cmd_seq=6,
        decision_source="live_model:parse_error",
        obs_mode="engine_assisted",
        action="ASK_PLAYER",
        selected_candidate_id=None,
        skill="pause_hold",
        params={"error": "truncated JSON"},
        user_message="模型输出解析失败: truncated JSON",
    )
    lvl_pd, txt_pd = _format_decision_event_line(dec_parse_dup)
    assert lvl_pd == "warn"
    assert txt_pd.count("truncated JSON") == 1

    dec_backend = MidbrainDecision(
        task_epoch=3,
        cmd_seq=7,
        decision_source="backend_error",
        obs_mode="engine_assisted",
        action="PAUSE_HOLD",
        selected_candidate_id=None,
        skill="pause_hold",
        params={"reason": "backend_unavailable", "error": "URLError: connection refused"},
        user_message="模型后端不可用或已断连，已安全保持当前姿态与夹持",
    )
    lvl_b, txt_b = _format_decision_event_line(dec_backend)
    assert lvl_b == "warn"
    assert "URLError: connection refused" in txt_b




