"""Interactive Win11 GLFW Workshop Cockpit for RUA V2 Level 1.5 Midbrain.

Features:
- Live 3rd-person damped follow camera + top-right ``main_camera`` and
  ``wrist_camera`` PiP viewports over ``Sai001WorkshopEnv``.
- Companion Win11 Tkinter Command & Chat Console (``chat_panel.py``) spawned
  automatically in interactive mode (native Chinese IME input, live telemetry
  card, quick-action buttons, color-coded event log — zero PowerShell
  stdout/stdin collision; disable with ``--no-chat-panel``).
- Live 3D floating markers & labels above workshop props (selected target,
  forbidden no-touch props, and neutral props).
- Smooth 1.0x real-time wall-clock pacing in interactive mode.
- Live ASCII telemetry HUD: ``obs_mode``, ``decision_source``, ``task_epoch``,
  ``selected_candidate_id``, ``action``, 4-state containment
  (``grasped / in_bay / slots / clamped / pads``).
- Live playtest hotkeys:
  * 1 / 2 / 3 / 4 : Presets (Bottle->Ball / MindChangeHold / Ball->Bottle / FarPurple)
  * W/S/A/D       : Manual velocity takeover (bumps task_epoch -> old plan cannot hijack)
  * P             : Grip-preserving PAUSE_HOLD (never drops carried prop!)
  * C             : Explicit CANCEL_RELEASE (opens jaws & retracts arm)
  * M             : Move nearest non-bay prop sideways +/-0.28 m (test SEER retargeting)
  * O             : Toggle solid obstacle wall ahead of robot (test LOS occlusion / avoidance)
  * R             : Reset workshop & midbrain
  * Esc           : Exit cleanly
- Supports ``--headless --smoke-ticks 40`` and ``--visible-smoke --smoke-ticks 60 --screenshot-out ...``.
"""

from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
import json
import math
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import mujoco
import numpy as np
from PIL import Image

from ..adapters.sai001_workshop_env import Sai001WorkshopEnv
from ..core.protocol import ContainmentState, MidbrainDecision
from ..midbrain.async_llm_client import (
    AsyncOpenAIClient,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    discover_live_endpoint,
)
from ..midbrain.midbrain_core import Level15Midbrain


_WINDOW_TITLE = "Sai 001 RUA V2 Level 1.5 Midbrain Workshop Cockpit"
_POLICY_DT = 0.02

_DEFAULT_SMOKE_COMMAND = "先把离你最近的小瓶收进蓝色货仓，再收小球，别动收纳盒"
_INTERACTIVE_WELCOME_MSG = (
    "工坊已就绪（货仓 0/2 空闲）！可直接输入中文指令（例如：拿起紫色球体放入后备箱），"
    "或点击上方按钮 [1][3][4][5] 立即演示。"
)

_RESET_META_COMMANDS = frozenset({"r", "reset", "重置", "重新开始", "清空货仓", "/reset"})
_HELP_META_COMMANDS = frozenset({"help", "帮助", "/help", "?", "？"})

_SINGLE_KEY_ACTION_MAP: dict[str, str] = {
    "1": "PRESET_MAIN",
    "2": "PRESET_MIND_CHANGE",
    "3": "PRESET_BALL_BOTTLE",
    "4": "PRESET_FAR_PURPLE",
    "5": "PRESET_UNLOAD_YELLOW_SURFACE",
    "p": "PAUSE_HOLD",
    "c": "CANCEL_RELEASE",
    "m": "MOVE_PROP",
    "o": "TOGGLE_OBSTACLE",
}

_BILINGUAL_HELP_CHEATSHEET = (
    "指令速查 / Command Cheatsheet:\n"
    "• 物件 Props: Bottle6g/8g (白身紫盖/米色黄盖小瓶), Ball10g/15g (黄/紫小球), Bin12g/10g (收纳盒/紫身黄顶)\n"
    "• 移动与姿态 Move/Posture: 后退3米 | 前进1.5米 | 左转90度 | 掉头 | 回到起点 | 后退到起点位置 | 蹲下 | 站起来 | 挥挥手\n"
    "• 抓取与放置 Pick/Place: 收进货仓(后备箱) | 把黄色小球放到黄色平台/黄色表面上 | 取出黄色球体 | 别动收纳盒 | 停一下别动 | 重置(r)\n"
    "• 单键快捷 Shortcuts: 1..5 (预设任务) | p (暂停夹持) | c (松爪) | m (挪动最近物) | o (障碍墙) | r (重置)\n"
    "• 问答 Query: \"你现在在哪？货仓里有什么？\""
)

_PRESET_INSTRUCTIONS: dict[str, tuple[str, str]] = {
    "PRESET_MAIN": ("先把离你最近的小瓶收进蓝色货仓，再收小球，别动收纳盒", "preset_1_main"),
    "PRESET_MIND_CHANGE": ("球先别拿，停在这儿等我", "preset_2_mind_change"),
    "PRESET_BALL_BOTTLE": ("先把黄色小球收进货仓，再收紫色瓶盖小瓶，别碰收纳盒", "preset_3_ball_bottle"),
    "PRESET_FAR_PURPLE": ("去拿离你最远的紫色小球放进蓝色货仓，别动收纳盒", "preset_4_far_purple"),
    "PRESET_UNLOAD_YELLOW_SURFACE": ("把货舱里黄色球体放入黄色表面上", "preset_5_unload_yellow_surface"),
}


def _handle_player_text(
    text: str,
    *,
    on_reset: Callable[[], None],
    on_help: Callable[[str], None],
    on_instruction: Callable[[str, str], None],
    on_action: Callable[[str], None] | None = None,
    reason: str = "player_instruction",
) -> str:
    """Route player chat/CLI text through single-key shortcuts, meta-commands, or Midbrain instructions."""
    clean = str(text).strip()
    if not clean:
        return "noop"
    key = clean.lower()
    if key in _RESET_META_COMMANDS:
        on_reset()
        return "reset"
    if key in _HELP_META_COMMANDS:
        on_help(_BILINGUAL_HELP_CHEATSHEET)
        return "help"
    if key in _SINGLE_KEY_ACTION_MAP:
        act = _SINGLE_KEY_ACTION_MAP[key]
        if on_action is not None:
            on_action(act)
            return f"action:{act}"
        if act in _PRESET_INSTRUCTIONS:
            p_text, p_reason = _PRESET_INSTRUCTIONS[act]
            on_instruction(p_text, p_reason)
            return f"action:{act}"
    on_instruction(clean, reason)
    return "instruction"


def _classify_decision_log_level(action: str, *, decision_source: str = "") -> str:
    """Map MidbrainDecision to chat_panel color level (parse/backend errors -> warn; REPLY_ONLY -> midbrain)."""
    src_l = str(decision_source).strip().lower()
    if "backend_error" in src_l or "parse_error" in src_l:
        return "warn"
    act = str(action).strip().upper()
    if act == "COMPLETE":
        return "success"
    if act in ("ABORT_EXPLAIN", "ASK_PLAYER", "PAUSE_HOLD", "CANCEL_RELEASE"):
        return "warn"
    return "midbrain"


def _format_decision_event_line(dec: MidbrainDecision) -> tuple[str, str]:
    """Format a MidbrainDecision into ``(level, text)`` with measured tokens and explicit error detail."""
    lvl = _classify_decision_log_level(dec.action, decision_source=dec.decision_source)
    perf_suffix = ""
    if (
        dec.decision_source.startswith("live_model:")
        or dec.prompt_tokens is not None
        or dec.completion_tokens is not None
    ):
        tok_part = ""
        if dec.prompt_tokens is not None or dec.completion_tokens is not None:
            pt = dec.prompt_tokens if dec.prompt_tokens is not None else "?"
            ct = dec.completion_tokens if dec.completion_tokens is not None else "?"
            tok_part = f", tok={pt}+{ct}"
        perf_suffix = f" ({dec.wall_latency_ms:.0f}ms{tok_part})"

    msg = str(dec.user_message or "").strip()
    src_l = dec.decision_source.lower()
    if "backend_error" in src_l or "parse_error" in src_l:
        err_raw = str(dec.params.get("error") or "").strip()
        if err_raw:
            err_short = (err_raw[:180] + "...") if len(err_raw) > 180 else err_raw
            if err_short not in msg and err_raw not in msg:
                msg = f"{msg} ({err_short})" if msg else err_short

    if dec.action == "REPLY_ONLY":
        text = f"[{dec.decision_source}]{perf_suffix} {msg or '已收到。'}".strip()
    else:
        text = (
            f"[{dec.decision_source}]{perf_suffix} act={dec.action} cand={dec.selected_candidate_id or '-'} "
            f"{('| ' + msg) if msg else ''}"
        ).strip()
    return lvl, text


class _FollowCam:
    def __init__(self) -> None:
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance = 1.95
        self.cam.azimuth = 134.0
        self.cam.elevation = -26.0
        self.lookat = np.array([0.15, 0.0, 0.15], dtype=np.float64)

    def update(self, target_xyz: np.ndarray, *, alpha: float = 0.14) -> None:
        goal = np.array([float(target_xyz[0]) + 0.15, float(target_xyz[1]), 0.15], dtype=np.float64)
        self.lookat = (1.0 - alpha) * self.lookat + alpha * goal
        self.cam.lookat[:] = self.lookat


def _start_stdin_command_thread(cmd_queue: queue.Queue[str], stop_event: threading.Event) -> threading.Thread:
    """Resilient fallback stdin reader (used ONLY when --no-chat-panel or panel launch fails)."""
    if sys.stdin is not None and hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(errors="replace")
        except Exception:
            pass

    def _reader() -> None:
        while not stop_event.is_set():
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                text = line.strip()
                if text:
                    cmd_queue.put(text)
            except Exception:
                # Never silently kill the reader thread on transient IME/encoding errors!
                time.sleep(0.05)
                continue

    t = threading.Thread(target=_reader, name="midbrain-cockpit-stdin", daemon=True)
    t.start()
    return t


def _start_chat_panel_reader(
    panel_proc: subprocess.Popen[str],
    panel_in_queue: queue.Queue[dict[str, Any]],
    stop_event: threading.Event,
) -> threading.Thread:
    """Daemon thread reading UTF-8 JSONL messages from chat_panel stdout."""

    def _reader() -> None:
        stdout = panel_proc.stdout
        if stdout is None:
            return
        while not stop_event.is_set():
            try:
                line = stdout.readline()
            except Exception:
                time.sleep(0.05)
                continue
            if not line:
                panel_in_queue.put({"type": "panel_closed"})
                break
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
                if isinstance(msg, dict):
                    panel_in_queue.put(msg)
            except Exception:
                continue

    t = threading.Thread(target=_reader, name="midbrain-chat-panel-reader", daemon=True)
    t.start()
    return t


def _spawn_chat_panel(x: int, y: int, width: int, height: int) -> subprocess.Popen[str] | None:
    """Launch separate-process Tkinter Command & Chat Console with strict UTF-8 pipes."""
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        sys.executable,
        "-m",
        "experiments.rua_infra.cockpit.chat_panel",
        "--x",
        str(int(x)),
        "--y",
        str(int(y)),
        "--width",
        str(int(width)),
        "--height",
        str(int(height)),
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        # Brief check that child did not crash immediately on startup
        time.sleep(0.08)
        if proc.poll() is not None:
            try:
                proc.kill()
            except Exception:
                pass
            return None
        return proc
    except Exception:
        return None


def _teardown_chat_panel(proc: subprocess.Popen[str] | None) -> None:
    """Cleanly terminate chat_panel subprocess so zero orphan processes remain."""
    if proc is None:
        return
    try:
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.write(json.dumps({"type": "shutdown"}, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.stdin.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=0.5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except Exception:
                    pass


def _move_nearest_free_prop(env: Sai001WorkshopEnv, obs: dict[str, Any]) -> str | None:
    """Shift the nearest non-bay visible prop sideways by +/-0.28 m in Y."""
    cands = [
        ent
        for ent in obs.get("entities", ())
        if ent.in_bay_slot is None and ent.pos_world_m is not None and math.isfinite(ent.distance_m)
    ]
    if not cands:
        return None
    cands.sort(key=lambda e: float(e.distance_m))
    target = cands[0]
    px, py, _ = target.pos_world_m  # type: ignore[misc]
    dy = 0.28 if py <= 0.15 else -0.28
    env.move_prop(target.affordance.entity_id, (float(px), float(py) + dy))
    return target.affordance.entity_id


def _resolve_selected_entity_id(
    env: Sai001WorkshopEnv,
    obs: dict[str, Any],
    last_dec: MidbrainDecision | None,
    midbrain: Level15Midbrain,
) -> str | None:
    """Identify which prop entity_id is currently targeted by Level 1.5 Midbrain."""
    if last_dec is not None:
        eid = last_dec.params.get("entity_id")
        if eid:
            return str(eid)
        cand_id = last_dec.selected_candidate_id or ""
        if cand_id:
            for spec in env.prop_specs:
                if spec.entity_id in cand_id:
                    return spec.entity_id
    active_tid = obs.get("active_target_id")
    if active_tid:
        return str(active_tid)
    active_exec = getattr(midbrain, "_active_exec", None)
    if active_exec is not None and getattr(active_exec, "entity_id", None):
        return str(active_exec.entity_id)
    return None


def _resolve_place_target_entity_id(
    obs: dict[str, Any],
    last_dec: MidbrainDecision | None,
) -> str | None:
    """Identify destination surface entity_id during UNLOAD_ENTITY (e.g. Bin10g)."""
    if last_dec is not None:
        ptid = last_dec.params.get("place_target_entity_id")
        if ptid:
            return str(ptid)
    obs_ptid = obs.get("place_target_entity_id")
    if obs_ptid:
        return str(obs_ptid)
    return None


def _decorate_workshop_scene(
    scene: mujoco.MjvScene,
    env: Sai001WorkshopEnv,
    obs: dict[str, Any],
    last_dec: MidbrainDecision | None,
    midbrain: Level15Midbrain,
) -> None:
    """Inject floating 3D markers & ASCII labels above live workshop props."""
    selected_eid = _resolve_selected_entity_id(env, obs, last_dec, midbrain)
    place_target_eid = _resolve_place_target_entity_id(obs, last_dec)
    plan = midbrain.plan
    forbidden_kinds = set(plan.forbidden_kinds) if plan is not None else set()
    forbidden_ids = set(plan.forbidden_ids) if plan is not None else set()
    ident_mat = np.eye(3, dtype=np.float64).ravel()

    for spec in env.prop_specs:
        if scene.ngeom >= scene.maxgeom:
            break
        rec = env._props.get(spec.entity_id)
        if rec is None:
            continue
        bid = int(rec["body_id"])
        p = env.data.xpos[bid]
        height = float(spec.size_m[2])
        marker_pos = np.array([float(p[0]), float(p[1]), float(p[2]) + height + 0.06], dtype=np.float64)

        if spec.entity_id == selected_eid:
            radius = 0.022
            rgba = np.array([0.15, 0.95, 0.35, 0.95], dtype=np.float32)
            label = f">> TARGET: {spec.entity_id}"
        elif spec.entity_id == place_target_eid:
            radius = 0.022
            rgba = np.array([1.0, 0.65, 0.12, 0.95], dtype=np.float32)
            label = f">> PLACE ON: {spec.entity_id}"
        elif spec.kind in forbidden_kinds or spec.entity_id in forbidden_ids:
            radius = 0.015
            rgba = np.array([0.95, 0.22, 0.22, 0.85], dtype=np.float32)
            label = f"[NO-TOUCH] {spec.entity_id}"
        else:
            radius = 0.012
            rgba = np.array([0.72, 0.94, 1.00, 0.80], dtype=np.float32)
            label = spec.entity_id

        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            marker_pos,
            ident_mat,
            rgba,
        )
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.label = label
        scene.ngeom += 1


def run_midbrain_cockpit(
    *,
    mode: str = "local_rule",
    obs_mode: str = "engine_assisted",
    include_thin_rod: bool = False,
    initial_command: str | None = None,
    width: int = 1360,
    height: int = 800,
    smoke_ticks: int | None = None,
    headless: bool = False,
    visible_smoke: bool = False,
    screenshot_out: str | Path | None = None,
    enable_chat_panel: bool = True,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    send_images_to_llm: bool = True,
) -> dict[str, Any]:
    req_mode = str(mode).strip().lower()
    if req_mode not in ("auto", "live_model", "local_rule"):
        raise ValueError(f"Unsupported cockpit mode {mode!r}; expected 'auto', 'live_model', or 'local_rule'")

    interactive = (not headless) and (smoke_ticks is None)
    if initial_command is None:
        effective_initial_command = "" if interactive else _DEFAULT_SMOKE_COMMAND
    else:
        effective_initial_command = str(initial_command)

    # Resolve auto / live_model / local_rule backend honestly
    resolved_mode = "local_rule"
    llm_client: AsyncOpenAIClient | None = None
    active_model_name: str | None = None
    midbrain_label = "local_rule"
    auto_fallback_banner: str | None = None

    if req_mode == "auto":
        if (headless or smoke_ticks is not None) and llm_base_url is None:
            resolved_mode = "local_rule"
            midbrain_label = "local_rule"
        else:
            disc = discover_live_endpoint(
                base_url=llm_base_url,
                model=llm_model,
                api_key=llm_api_key,
                timeout_s=1.5,
            )
            if disc.get("alive") and disc.get("base_url"):
                resolved_mode = "live_model"
                active_model_name = str(disc.get("model") or llm_model or DEFAULT_LLM_MODEL)
                llm_client = AsyncOpenAIClient(
                    base_url=str(disc["base_url"]),
                    model=active_model_name,
                    api_key=llm_api_key,
                    timeout_s=60.0,
                    disable_thinking=True,
                    is_ollama=bool(disc.get("is_ollama")),
                )
                midbrain_label = f"live_model:{active_model_name}"
            else:
                resolved_mode = "local_rule"
                midbrain_label = "local_rule"
                auto_fallback_banner = (
                    "未检测到本地 Ollama (11434) 或 Colab 隧道 (18080)，当前运行离线规则基线 local_rule；"
                    "启动 Ollama (qwen3.5:9b / qwen4) 后重开即可自动启用真 VLM 抽象理解。"
                )
    elif req_mode == "live_model":
        resolved_mode = "live_model"
        disc = discover_live_endpoint(
            base_url=llm_base_url,
            model=llm_model,
            api_key=llm_api_key,
            timeout_s=1.5,
        )
        if disc.get("alive") and disc.get("base_url"):
            use_url = str(disc["base_url"])
            use_model = str(disc.get("model") or llm_model or os.environ.get("RUA_LLM_MODEL", DEFAULT_LLM_MODEL))
            use_is_ollama: bool | None = bool(disc.get("is_ollama"))
        else:
            use_url = (
                str(llm_base_url)
                if llm_base_url is not None
                else os.environ.get("RUA_LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
            )
            use_model = str(llm_model or os.environ.get("RUA_LLM_MODEL", DEFAULT_LLM_MODEL))
            use_is_ollama = None
        active_model_name = use_model
        llm_client = AsyncOpenAIClient(
            base_url=use_url,
            model=use_model,
            api_key=llm_api_key,
            timeout_s=60.0,
            disable_thinking=True,
            is_ollama=use_is_ollama,
        )
        midbrain_label = f"live_model:{use_model}"

    # Only enable offscreen MuJoCo cameras when onboard_only RGB+Depth is required;
    # main_camera / wrist_camera PiPs render directly via mjr_render on the GLFW window.
    enable_offscreen_cams = (not headless) and (obs_mode == "onboard_only")

    env = Sai001WorkshopEnv(
        include_thin_rod=include_thin_rod,
        enable_cameras=enable_offscreen_cams,
        camera_size=(128, 128),
        camera_stride_ticks=3,
        verify_hashes=False,
    )
    midbrain = Level15Midbrain(
        env.capability_manifest,
        mode=resolved_mode,
        llm_client=llm_client,
        dock_timeout_s=24.0,
        send_images_to_llm=bool(send_images_to_llm),
    )

    panel_proc: subprocess.Popen[str] | None = None
    panel_active = False
    pending_panel_events: list[tuple[str, str]] = []
    glfw_window_ref: list[Any] = [None]

    def _send_panel_json(payload: dict[str, Any]) -> None:
        nonlocal panel_active
        if not panel_active or panel_proc is None or panel_proc.stdin is None or panel_proc.stdin.closed:
            return
        try:
            panel_proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            panel_proc.stdin.flush()
        except Exception:
            panel_active = False

    def _log_event(msg: str, level: str = "system") -> None:
        if not interactive:
            return
        if panel_active:
            _send_panel_json({"type": "event", "level": level, "text": msg})
        elif enable_chat_panel and panel_proc is None:
            # Buffer startup events emitted before panel spawns
            pending_panel_events.append((level, msg))
        else:
            print(f"[Event] {msg}", flush=True)

    glfw_initialized = False
    try:
        obs = env.reset()
        midbrain.reset()
        last_dec: MidbrainDecision | None = None
        last_cmd_text = ""
        obstacle_active = False
        takeover_active = False
        step_times_ms: list[float] = []

        # Event-diff tracking for clean interactive feed (zero silence across epochs!)
        prev_action: str | None = None
        prev_cand: str | None = None
        prev_logged_epoch: int = -1
        prev_phase: str | None = None
        prev_slots_count: int = 0
        bay_full_hint_emitted_epoch: int = -1
        pending_actions: list[str] = []

        def _do_reset(trigger_label: str = "reset") -> None:
            nonlocal obs, last_dec, obstacle_active, takeover_active
            nonlocal prev_action, prev_cand, prev_logged_epoch, prev_phase, prev_slots_count, bay_full_hint_emitted_epoch
            obs = env.reset()
            midbrain.reset()
            obstacle_active = False
            takeover_active = False
            last_dec = None
            prev_action = None
            prev_cand = None
            prev_logged_epoch = -1
            prev_phase = None
            prev_slots_count = 0
            bay_full_hint_emitted_epoch = -1
            _log_event(f"场景与货仓已重置 ({trigger_label})，可输入新指令 / Workshop & bay reset cleanly.", level="success")

        def _submit_instruction(text: str, *, reason: str = "player_instruction") -> None:
            nonlocal obs, last_cmd_text, takeover_active
            takeover_active = False
            last_cmd_text = str(text)
            new_ep = env.bump_task_epoch(reason)
            # Always capture fresh obs (robot_pose_xy_yaw, start_pose_xy_yaw, containment, workshop_bounds_m)
            obs = env.observe(obs_mode)
            obs_for_llm: dict[str, Any] = dict(obs)
            if resolved_mode == "live_model" and send_images_to_llm:
                try:
                    snap_rgb = env.render_external_frame(width=384, height=240)
                    obs_for_llm["main_rgb"] = snap_rgb
                except Exception:
                    pass
                finally:
                    if glfw_window_ref[0] is not None:
                        try:
                            import glfw as _glfw

                            _glfw.make_context_current(glfw_window_ref[0])
                        except Exception:
                            pass
            midbrain.on_player_instruction(last_cmd_text, obs=obs_for_llm, task_epoch=new_ep)
            _log_event(f"(epoch={new_ep}, {reason}) {last_cmd_text}", level="player")
            if resolved_mode == "live_model":
                _log_event(
                    f"正在调用 VLM ({active_model_name or 'live_model'}) 视觉+语义规划...",
                    level="midbrain",
                )

        def _dispatch_player_text(text: str, *, reason: str = "player_instruction") -> str:
            return _handle_player_text(
                text,
                on_reset=lambda: _do_reset(reason),
                on_help=lambda sheet: _log_event(sheet, level="system"),
                on_instruction=lambda clean, r: _submit_instruction(clean, reason=r),
                on_action=lambda act_name: pending_actions.append(act_name),
                reason=reason,
            )

        def _trigger_pause() -> None:
            nonlocal last_dec, takeover_active
            takeover_active = False
            new_ep = env.bump_task_epoch("hotkey_pause")
            last_dec = midbrain.on_player_pause(reason="hotkey_pause", obs=obs, task_epoch=new_ep)
            env.accept_command(last_dec)
            _log_event(f"[P] PAUSE_HOLD (epoch={new_ep}) 暂停并保持当前姿态与夹持", level="warn")

        def _trigger_cancel_release() -> None:
            nonlocal last_dec, takeover_active
            takeover_active = False
            new_ep = env.bump_task_epoch("hotkey_cancel_release")
            last_dec = midbrain.on_player_cancel_release(reason="hotkey_cancel_release", obs=obs, task_epoch=new_ep)
            env.accept_command(last_dec)
            _log_event(f"[C] CANCEL_RELEASE (epoch={new_ep}) 取消任务并松爪", level="warn")

        def _trigger_manual_drive(vx: float, vyaw: float) -> None:
            nonlocal last_dec, takeover_active
            if not takeover_active:
                new_ep = env.bump_task_epoch("player_takeover")
                midbrain.on_player_takeover(reason="wasd_takeover", task_epoch=new_ep)
                takeover_active = True
                _log_event(f"[WASD] 玩家手动接管 (epoch={new_ep}) / Player manual takeover", level="warn")
            now_ms = int(time.time() * 1000)
            manual_dec = MidbrainDecision(
                task_epoch=env.task_epoch,
                cmd_seq=midbrain._cmd_seq + 1,
                decision_source="player_control:wasd",
                obs_mode=obs_mode,
                action="PLAYER_DRIVE",
                selected_candidate_id=None,
                skill="player_drive",
                params={"vx": float(vx), "vyaw": float(vyaw)},
                user_message="玩家手动接管驾驶 / Player manual WASD takeover",
                issued_wall_ms=now_ms,
                expires_wall_ms=now_ms + 1500,
            )
            last_dec = manual_dec
            env.accept_command(manual_dec)

        def _toggle_obstacle() -> None:
            nonlocal obstacle_active
            if obstacle_active:
                env.clear_obstacles()
                obstacle_active = False
                _log_event("[O] 已移除障碍墙 / Cleared obstacle", level="system")
            else:
                rx, ry, yaw = env.adapter.arena.robot_xy_yaw()
                ox = rx + 0.44 * math.cos(yaw)
                oy = ry + 0.44 * math.sin(yaw)
                env.spawn_obstacle((ox, oy), size_xyz=(0.14, 0.50, 0.36))
                obstacle_active = True
                _log_event(f"[O] 已生成障碍墙 at ({ox:.2f}, {oy:.2f}) / Spawned obstacle", level="warn")

        def _step_once() -> tuple[dict[str, Any], MidbrainDecision]:
            nonlocal obs, last_dec, prev_action, prev_cand, prev_logged_epoch, prev_phase, prev_slots_count, bay_full_hint_emitted_epoch
            t0 = time.perf_counter()
            obs = env.observe(obs_mode)
            dec = midbrain.step(obs)
            last_dec = dec
            if dec.action not in ("CONTINUE", "REPLY_ONLY") and not takeover_active:
                env.accept_command(dec)
            obs = env.step(obs_mode=obs_mode)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

            if interactive:
                epoch_changed_reply = (dec.task_epoch != prev_logged_epoch) and (
                    dec.action != "CONTINUE" or bool(dec.user_message)
                )
                state_changed = (dec.action != prev_action or dec.selected_candidate_id != prev_cand) and (
                    dec.action != "CONTINUE" or prev_action is None
                )
                if epoch_changed_reply or state_changed:
                    lvl, line_txt = _format_decision_event_line(dec)
                    _log_event(line_txt, level=lvl)
                    # Helpful hint whenever Midbrain refuses due to full cargo bay (2/2)
                    reason_txt = str(dec.params.get("reason", ""))
                    msg_txt = dec.user_message or ""
                    if (
                        dec.action in ("ABORT_EXPLAIN", "REFUSE")
                        and bay_full_hint_emitted_epoch != dec.task_epoch
                        and ("bay_full" in reason_txt or "2/2" in msg_txt or "货仓已满" in msg_txt)
                    ):
                        bay_full_hint_emitted_epoch = dec.task_epoch
                        _log_event(
                            '提示：货仓已满(2/2)，点击上方 [重置场景 R] 或输入 "重置" 即可清空并开始新任务。',
                            level="system",
                        )
                    prev_logged_epoch = dec.task_epoch
                    prev_action = dec.action
                    prev_cand = dec.selected_candidate_id
                cur_phase = str(obs.get("manip_phase", "IDLE"))
                if cur_phase != prev_phase:
                    _log_event(
                        f"Phase -> {cur_phase} (skill={obs.get('active_skill')}, target={obs.get('active_target_id') or '-'})",
                        level="phase",
                    )
                    prev_phase = cur_phase
                cont: ContainmentState = obs["containment"]
                occ_cnt = sum(1 for x in cont.occupied_slots if x)
                if occ_cnt != prev_slots_count:
                    stowed_ids = [
                        e.affordance.entity_id
                        for e in obs.get("entities", ())
                        if getattr(e, "in_bay_slot", None) is not None
                    ]
                    if occ_cnt > prev_slots_count:
                        _log_event(f"物件已物理入舱! slots={occ_cnt}/{len(cont.occupied_slots)} items={stowed_ids}", level="success")
                    else:
                        _log_event(f"物件已物理出舱! slots={occ_cnt}/{len(cont.occupied_slots)} items={stowed_ids}", level="success")
                prev_slots_count = occ_cnt

            return obs, dec

        if auto_fallback_banner and interactive:
            _log_event(auto_fallback_banner, level="warn")

        if effective_initial_command:
            _dispatch_player_text(effective_initial_command, reason="cockpit_initial_command")
        elif interactive:
            _log_event(_INTERACTIVE_WELCOME_MSG, level="system")

        if headless:
            n_ticks = int(smoke_ticks or 40)
            moved_entity: str | None = None
            for tk in range(n_ticks):
                if resolved_mode != "live_model":
                    if tk == max(5, n_ticks // 3):
                        moved_entity = _move_nearest_free_prop(env, obs)
                    elif tk == max(10, (2 * n_ticks) // 3):
                        _trigger_pause()
                obs, last_dec = _step_once()
                if resolved_mode == "live_model" and midbrain._has_current_epoch_in_flight():
                    time.sleep(0.015)
            gt = env.ground_truth_for_referee()
            arr = np.asarray(step_times_ms, dtype=np.float64)
            return {
                "mode": "headless",
                "requested_mode": req_mode,
                "midbrain_mode": resolved_mode,
                "midbrain_label": midbrain_label,
                "llm_model": active_model_name,
                "obs_mode": obs_mode,
                "ticks": n_ticks,
                "chat_panel_spawned": False,
                "task_epoch": int(env.task_epoch),
                "last_action": last_dec.action if last_dec else None,
                "last_decision_source": last_dec.decision_source if last_dec else None,
                "moved_entity": moved_entity,
                "step_mean_ms": round(float(np.mean(arr)), 3) if len(arr) else 0.0,
                "step_p95_ms": round(float(np.percentile(arr, 95)), 3) if len(arr) else 0.0,
                "all_safe": bool(gt["all_safe"]),
                "containment": gt["containment"],
                "midbrain_metrics": midbrain.get_metrics(),
            }

        import glfw

        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        glfw_initialized = True

        window = None
        mjr_ctx = None
        cmd_queue: queue.Queue[str] = queue.Queue()
        panel_in_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        stop_threads = threading.Event()
        window_visible = False
        fb_stats: dict[str, Any] = {}

        # Query primary monitor workarea for clean side-by-side placement
        work_x, work_y, work_w, work_h = 0, 0, 1920, 1080
        try:
            mon = glfw.get_primary_monitor()
            if mon is not None:
                wx, wy, ww, wh = glfw.get_monitor_workarea(mon)
                if ww > 0 and wh > 0:
                    work_x, work_y, work_w, work_h = int(wx), int(wy), int(ww), int(wh)
        except Exception:
            pass

        win_w = int(width)
        win_h = int(height)
        win_x = work_x + 20
        win_y = work_y + 44
        panel_w = 480
        if interactive and enable_chat_panel:
            win_w = min(int(width), max(800, work_w - 500))
            win_h = min(int(height), max(600, work_h - 80))
            panel_w = min(480, max(420, work_w - win_w - 48))

        try:
            want_visible = (smoke_ticks is None) or bool(visible_smoke)
            # CRITICAL: mujoco.Renderer / GLContext globally sets VISIBLE=FALSE; reset hints cleanly!
            glfw.default_window_hints()
            glfw.window_hint(glfw.SAMPLES, 4)
            glfw.window_hint(glfw.VISIBLE, glfw.TRUE if want_visible else glfw.FALSE)
            glfw.window_hint(glfw.FOCUSED, glfw.TRUE if want_visible else glfw.FALSE)
            glfw.window_hint(glfw.AUTO_ICONIFY, glfw.FALSE)

            window = glfw.create_window(
                win_w,
                win_h,
                _WINDOW_TITLE,
                None,
                None,
            )
            if window is None:
                raise RuntimeError("glfw.create_window returned None")
            glfw_window_ref[0] = window

            if interactive and enable_chat_panel:
                try:
                    glfw.set_window_pos(window, win_x, win_y)
                except Exception:
                    pass

            if want_visible:
                glfw.show_window(window)
                glfw.focus_window(window)

            window_visible = bool(glfw.get_window_attrib(window, glfw.VISIBLE) == glfw.TRUE)
            if want_visible and not window_visible:
                raise RuntimeError("GLFW window failed to become visible")

            glfw.make_context_current(window)
            glfw.swap_interval(1)

            scene = mujoco.MjvScene(env.model, maxgeom=10000)
            opt = mujoco.MjvOption()
            mjr_ctx = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            follow = _FollowCam()

            if interactive:
                if enable_chat_panel:
                    panel_x = win_x + win_w + 12
                    panel_proc = _spawn_chat_panel(panel_x, win_y, panel_w, win_h)
                    if panel_proc is not None:
                        panel_active = True
                        _start_chat_panel_reader(panel_proc, panel_in_queue, stop_threads)
                        rx0, ry0, yaw0 = obs.get("robot_pose_xy_yaw", (0.0, 0.0, 0.0))
                        _send_panel_json(
                            {
                                "type": "status",
                                "sim_time_s": float(obs["sim_time_s"]),
                                "task_epoch": int(obs["task_epoch"]),
                                "obs_mode": str(obs["obs_mode"]),
                                "midbrain_label": midbrain_label,
                                "robot_xy_yaw": [round(float(rx0), 2), round(float(ry0), 2), round(math.degrees(float(yaw0)), 1)],
                                "target": "-",
                                "active_skill": str(obs.get("active_skill", "idle")),
                                "manip_phase": str(obs.get("manip_phase", "IDLE")),
                                "goal_status": str(obs.get("goal_status", "IDLE")),
                                "occupied_slots": list(obs["containment"].occupied_slots),
                                "stowed_items": [],
                                "obstacle_active": False,
                                "takeover_active": False,
                            }
                        )
                        _send_panel_json(
                            {
                                "type": "event",
                                "level": "system",
                                "text": '指挥对话窗已连接：可直接输入中英文指令，输入 "帮助" 查看速查，输入 "重置" 清空货仓。',
                            }
                        )
                        for lvl, txt in pending_panel_events:
                            _send_panel_json({"type": "event", "level": lvl, "text": txt})
                        pending_panel_events.clear()
                        print(
                            f'[Midbrain Cockpit] 3D Window READY: "{_WINDOW_TITLE}" ({win_w}x{win_h}, VISIBLE=True)\n'
                            f'[Midbrain Cockpit] Command & Chat Panel READY: "RUA V2 指挥对话窗 / Command Console" ({panel_w}x{win_h})\n'
                            "[Midbrain Cockpit] Hotkeys (3D window): [1]Bottle->Ball [2]MindChange [3]Ball->Bottle [4]FarPurple [5]UnloadYel [WASD]Drive [P]Pause [C]Release [M]Move [O]Obstacle [R]Reset [Esc]Quit\n"
                            '[Midbrain Cockpit] 请在右侧【RUA V2 指挥对话窗】中输入中文/英文指令或点击快捷按钮（无需在 PowerShell 输入）。',
                            flush=True,
                        )
                    else:
                        print(
                            f'[Midbrain Cockpit] 3D Window READY: "{_WINDOW_TITLE}" ({win_w}x{win_h}, VISIBLE=True)\n'
                            "[Midbrain Cockpit] Chat panel failed to launch; falling back to terminal stdin.\n"
                            "[Midbrain Cockpit] Hotkeys: [1]Bottle->Ball [2]MindChange [3]Ball->Bottle [4]FarPurple [5]UnloadYel [WASD]Drive [P]Pause [C]Release [M]Move [O]Obstacle [R]Reset [Esc]Quit\n"
                            "[Midbrain Cockpit] Type any Chinese/English instruction and press Enter:",
                            flush=True,
                        )
                        for _lvl, txt in pending_panel_events:
                            print(f"[Event] {txt}", flush=True)
                        pending_panel_events.clear()
                        _start_stdin_command_thread(cmd_queue, stop_threads)
                else:
                    print(
                        f'[Midbrain Cockpit] 3D Window READY: "{_WINDOW_TITLE}" ({win_w}x{win_h}, VISIBLE=True)\n'
                        "[Midbrain Cockpit] Hotkeys: [1]Bottle->Ball [2]MindChange [3]Ball->Bottle [4]FarPurple [5]UnloadYel [WASD]Drive [P]Pause [C]Release [M]Move [O]Obstacle [R]Reset [Esc]Quit\n"
                        "[Midbrain Cockpit] Type any Chinese/English instruction and press Enter (or 'help' / '重置'):",
                        flush=True,
                    )
                    for _lvl, txt in pending_panel_events:
                        print(f"[Event] {txt}", flush=True)
                    pending_panel_events.clear()
                    _start_stdin_command_thread(cmd_queue, stop_threads)

            cam_main = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam_main)
            cam_main.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam_main.fixedcamid = env.main_cam_id

            cam_wrist = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam_wrist)
            cam_wrist.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam_wrist.fixedcamid = env.wrist_cam_id

            mouse = {"left": False, "right": False, "x": 0.0, "y": 0.0, "init": False}
            pressed_keys: set[int] = set()

            def on_key(_win: Any, key: int, _sc: int, action: int, _mods: int) -> None:
                if action == glfw.PRESS:
                    pressed_keys.add(key)
                    if key == glfw.KEY_ESCAPE:
                        glfw.set_window_should_close(window, True)
                    elif key == glfw.KEY_P:
                        pending_actions.append("PAUSE_HOLD")
                    elif key == glfw.KEY_C:
                        pending_actions.append("CANCEL_RELEASE")
                    elif key == glfw.KEY_M:
                        pending_actions.append("MOVE_PROP")
                    elif key == glfw.KEY_O:
                        pending_actions.append("TOGGLE_OBSTACLE")
                    elif key == glfw.KEY_R:
                        pending_actions.append("RESET")
                    elif key == glfw.KEY_1:
                        pending_actions.append("PRESET_MAIN")
                    elif key == glfw.KEY_2:
                        pending_actions.append("PRESET_MIND_CHANGE")
                    elif key == glfw.KEY_3:
                        pending_actions.append("PRESET_BALL_BOTTLE")
                    elif key == glfw.KEY_4:
                        pending_actions.append("PRESET_FAR_PURPLE")
                    elif key == glfw.KEY_5:
                        pending_actions.append("PRESET_UNLOAD_YELLOW_SURFACE")
                elif action == glfw.RELEASE:
                    pressed_keys.discard(key)

            def on_mouse_btn(win: Any, button: int, action: int, _mods: int) -> None:
                is_p = action == glfw.PRESS
                if button == glfw.MOUSE_BUTTON_LEFT:
                    mouse["left"] = is_p
                elif button == glfw.MOUSE_BUTTON_RIGHT:
                    mouse["right"] = is_p
                cx, cy = glfw.get_cursor_pos(win)
                mouse["x"], mouse["y"], mouse["init"] = float(cx), float(cy), True

            def on_cursor(_win: Any, xpos: float, ypos: float) -> None:
                if not mouse["init"]:
                    mouse["x"], mouse["y"], mouse["init"] = xpos, ypos, True
                    return
                dx, dy = xpos - mouse["x"], ypos - mouse["y"]
                mouse["x"], mouse["y"] = xpos, ypos
                if mouse["left"]:
                    follow.cam.azimuth -= 0.25 * dx
                    follow.cam.elevation = float(np.clip(follow.cam.elevation - 0.25 * dy, -85.0, 20.0))
                elif mouse["right"]:
                    follow.cam.distance = float(np.clip(follow.cam.distance * (1.0 + 0.005 * dy), 0.4, 5.5))

            def on_scroll(_win: Any, _dx: float, dy: float) -> None:
                follow.cam.distance = float(np.clip(follow.cam.distance * (0.92 if dy > 0 else 1.08), 0.4, 5.5))

            glfw.set_key_callback(window, on_key)
            glfw.set_mouse_button_callback(window, on_mouse_btn)
            glfw.set_cursor_pos_callback(window, on_cursor)
            glfw.set_scroll_callback(window, on_scroll)

            tk = 0
            last_wall = time.perf_counter()
            last_panel_status_wall = 0.0
            sim_accum = 0.0
            capture_needed = (screenshot_out is not None) or (smoke_ticks is not None)

            while not glfw.window_should_close(window):
                glfw.poll_events()

                # Drain messages from separate-process chat_panel
                while True:
                    try:
                        pmsg = panel_in_queue.get_nowait()
                    except queue.Empty:
                        break
                    ptype = str(pmsg.get("type", "")).strip().lower()
                    if ptype == "cmd":
                        _dispatch_player_text(str(pmsg.get("text", "")), reason="chat_panel")
                    elif ptype == "action":
                        act_name = str(pmsg.get("action", "")).strip().upper()
                        if act_name:
                            pending_actions.append(act_name)
                    elif ptype == "panel_closed":
                        if panel_active:
                            panel_active = False
                            print("[Midbrain Cockpit] Chat panel closed; 3D window stays active (use hotkeys or Esc to quit).", flush=True)

                # Drain fallback CLI text commands (only populated when chat panel is not active)
                while True:
                    try:
                        typed = cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    _dispatch_player_text(typed, reason="cli_text_command")

                # Drain keyboard / quick-button actions
                while pending_actions:
                    act = pending_actions.pop(0)
                    if act == "RESET":
                        _do_reset("hotkey_or_button")
                    elif act == "PAUSE_HOLD":
                        _trigger_pause()
                    elif act == "CANCEL_RELEASE":
                        _trigger_cancel_release()
                    elif act == "MOVE_PROP":
                        moved = _move_nearest_free_prop(env, obs)
                        _log_event(f"[M] 已挪动最近物件: {moved} / Moved nearest prop", level="warn")
                    elif act == "TOGGLE_OBSTACLE":
                        _toggle_obstacle()
                    elif act in _PRESET_INSTRUCTIONS:
                        p_text, p_reason = _PRESET_INSTRUCTIONS[act]
                        _submit_instruction(p_text, reason=p_reason)

                # Manual WASD velocity takeover
                wasd_active = any(k in pressed_keys for k in (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D))
                if wasd_active:
                    vx = (0.35 if glfw.KEY_W in pressed_keys else 0.0) - (0.25 if glfw.KEY_S in pressed_keys else 0.0)
                    vyaw = (0.85 if glfw.KEY_A in pressed_keys else 0.0) - (0.85 if glfw.KEY_D in pressed_keys else 0.0)
                    _trigger_manual_drive(vx, vyaw)
                elif takeover_active:
                    _trigger_manual_drive(0.0, 0.0)

                # Smooth 1.0x real-time pacing in interactive mode; 1 tick/iter in smoke mode
                if smoke_ticks is not None:
                    obs, last_dec = _step_once()
                    tk += 1
                else:
                    now = time.perf_counter()
                    dt_wall = min(0.08, max(0.0, now - last_wall))
                    last_wall = now
                    sim_accum += dt_wall
                    substeps = 0
                    if tk == 0 and sim_accum < _POLICY_DT:
                        obs, last_dec = _step_once()
                        tk += 1
                    else:
                        while sim_accum >= _POLICY_DT and substeps < 2:
                            obs, last_dec = _step_once()
                            tk += 1
                            sim_accum -= _POLICY_DT
                            substeps += 1

                # Push live telemetry card update to chat_panel at ~5 Hz
                if panel_active:
                    now_st = time.perf_counter()
                    if now_st - last_panel_status_wall >= 0.20:
                        last_panel_status_wall = now_st
                        cont_st: ContainmentState = obs["containment"]
                        stowed_ids = [
                            e.affordance.entity_id
                            for e in obs.get("entities", ())
                            if getattr(e, "in_bay_slot", None) is not None
                        ]
                        rx_st, ry_st, yaw_st = obs.get("robot_pose_xy_yaw", (0.0, 0.0, 0.0))
                        _send_panel_json(
                            {
                                "type": "status",
                                "sim_time_s": float(obs["sim_time_s"]),
                                "task_epoch": int(obs["task_epoch"]),
                                "obs_mode": str(obs["obs_mode"]),
                                "midbrain_label": midbrain_label,
                                "robot_xy_yaw": [
                                    round(float(rx_st), 2),
                                    round(float(ry_st), 2),
                                    round(math.degrees(float(yaw_st)), 1),
                                ],
                                "target": _resolve_selected_entity_id(env, obs, last_dec, midbrain) or "-",
                                "active_skill": str(obs.get("active_skill", "idle")),
                                "manip_phase": str(obs.get("manip_phase", "IDLE")),
                                "goal_status": str(obs.get("goal_status", "IDLE")),
                                "occupied_slots": list(cont_st.occupied_slots),
                                "stowed_items": stowed_ids,
                                "obstacle_active": bool(obstacle_active),
                                "takeover_active": bool(takeover_active),
                            }
                        )

                is_final_frame = (smoke_ticks is not None and tk >= smoke_ticks) or bool(glfw.window_should_close(window))

                # CRITICAL: Restore window GL context before EVERY render/overlay/readPixels/swap!
                glfw.make_context_current(window)
                fb_w, fb_h = glfw.get_framebuffer_size(window)
                fb_w, fb_h = max(1, int(fb_w)), max(1, int(fb_h))
                follow.update(env.data.xpos[env.adapter.arena.chassis_id])

                main_vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
                mujoco.mjv_updateScene(env.model, env.data, opt, None, follow.cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                _decorate_workshop_scene(scene, env, obs, last_dec, midbrain)
                mujoco.mjr_render(main_vp, scene, mjr_ctx)

                pip_w, pip_h = max(160, fb_w // 5), max(120, fb_h // 5)
                vp_main_cam = mujoco.MjrRect(fb_w - pip_w - 14, fb_h - pip_h - 14, pip_w, pip_h)
                mujoco.mjv_updateScene(env.model, env.data, opt, None, cam_main, mujoco.mjtCatBit.mjCAT_ALL, scene)
                mujoco.mjr_render(vp_main_cam, scene, mjr_ctx)

                vp_wrist_cam = mujoco.MjrRect(fb_w - pip_w - 14, fb_h - 2 * pip_h - 28, pip_w, pip_h)
                mujoco.mjv_updateScene(env.model, env.data, opt, None, cam_wrist, mujoco.mjtCatBit.mjCAT_ALL, scene)
                mujoco.mjr_render(vp_wrist_cam, scene, mjr_ctx)

                cont: ContainmentState = obs["containment"]
                slots_s = "[" + ",".join("1" if x else "0" for x in cont.occupied_slots) + "]"
                dec_src = last_dec.decision_source if last_dec else "idle"
                dec_act = last_dec.action if last_dec else "IDLE"
                dec_cand = (last_dec.selected_candidate_id or "-") if last_dec else "-"
                rx_h, ry_h, yaw_h = obs.get("robot_pose_xy_yaw", (0.0, 0.0, 0.0))
                hud_left = (
                    f"RUA V2 MIDBRAIN COCKPIT | sim={obs['sim_time_s']:.2f}s | epoch={obs['task_epoch']} | obs={obs['obs_mode']}\n"
                    f"Midbrain : {midbrain_label} | src={dec_src} | act={dec_act} | cand={dec_cand}\n"
                    f"Executor : skill={obs['active_skill']} | phase={obs['manip_phase']} | goal={obs['goal_status']}\n"
                    f"Contain  : grasped={cont.grasped} in_bay={cont.in_bay} slots={slots_s} clamped={cont.clamped} pads={tuple(round(x, 1) for x in cont.pad_forces_n)}N\n"
                    f"Pose     : ({rx_h:+.2f}m, {ry_h:+.2f}m, yaw={math.degrees(yaw_h):+.1f}deg) | Takeover={'WASD' if takeover_active else 'OFF'} | Obs={'ON' if obstacle_active else 'OFF'}"
                )
                hud_bottom = (
                    "[1]Bottle->Ball [2]MindChange [3]Ball->Bottle [4]FarPurple [5]UnloadYel "
                    "[WASD]Drive [P]Pause [C]Release [M]Move [O]Obs [R]Reset [Esc]Quit"
                )
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, main_vp, hud_left, "", mjr_ctx)
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, main_vp, hud_bottom, "", mjr_ctx)
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp_main_cam, "main_camera", "", mjr_ctx)
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp_wrist_cam, "wrist_camera", "", mjr_ctx)

                if is_final_frame and capture_needed:
                    rgb = np.empty((fb_h, fb_w, 3), dtype=np.uint8)
                    mujoco.mjr_readPixels(rgb, None, main_vp, mjr_ctx)
                    rgb = np.flipud(rgb)
                    fb_stats = {
                        "fb_size": [int(fb_w), int(fb_h)],
                        "rgb_mean": round(float(rgb.mean()), 3),
                        "rgb_std": round(float(rgb.std()), 3),
                    }
                    if screenshot_out is not None:
                        shot_p = Path(screenshot_out)
                        shot_p.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(rgb).save(shot_p)

                glfw.swap_buffers(window)
                if smoke_ticks is not None and tk >= smoke_ticks:
                    break

            gt = env.ground_truth_for_referee()
            arr = np.asarray(step_times_ms, dtype=np.float64)
            out: dict[str, Any] = {
                "mode": "glfw_windowed" if smoke_ticks is None else ("glfw_visible_smoke" if visible_smoke else "glfw_smoke"),
                "requested_mode": req_mode,
                "midbrain_mode": resolved_mode,
                "midbrain_label": midbrain_label,
                "llm_model": active_model_name,
                "obs_mode": obs_mode,
                "ticks": tk,
                "window_visible": window_visible,
                "chat_panel_spawned": bool(panel_proc is not None),
                "task_epoch": int(env.task_epoch),
                "last_action": last_dec.action if last_dec else None,
                "last_decision_source": last_dec.decision_source if last_dec else None,
                "step_mean_ms": round(float(np.mean(arr)), 3) if len(arr) else 0.0,
                "step_p95_ms": round(float(np.percentile(arr, 95)), 3) if len(arr) else 0.0,
                "all_safe": bool(gt["all_safe"]),
                "midbrain_metrics": midbrain.get_metrics(),
            }
            out.update(fb_stats)
            if screenshot_out is not None:
                out["screenshot_out"] = str(screenshot_out)
            return out
        finally:
            stop_threads.set()
            _teardown_chat_panel(panel_proc)
            panel_proc = None
            glfw_window_ref[0] = None
            if window is not None:
                try:
                    glfw.make_context_current(window)
                except Exception:
                    pass
            if mjr_ctx is not None:
                mjr_ctx.free()
            if window is not None:
                glfw.destroy_window(window)
    finally:
        _teardown_chat_panel(panel_proc)
        midbrain.close()
        if llm_client is not None:
            llm_client.close()
        env.close()
        if glfw_initialized:
            import glfw

            glfw.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sai 001 RUA V2 Level 1.5 Midbrain Workshop Cockpit")
    parser.add_argument("--mode", choices=("auto", "live_model", "local_rule"), default="auto")
    parser.add_argument("--obs-mode", choices=("engine_assisted", "onboard_only"), default="engine_assisted")
    parser.add_argument("--include-thin-rod", action="store_true")
    parser.add_argument(
        "--initial-command",
        default=None,
        help="Optional initial natural-language instruction (default: empty IDLE in interactive mode, main preset in smoke/headless).",
    )
    parser.add_argument("--llm-url", default=None, help="Explicit OpenAI-compatible or Ollama endpoint URL")
    parser.add_argument("--llm-model", default=None, help="Explicit VLM/LLM model name (e.g. qwen3.5:9b, Qwen/Qwen4-35B-A3B-FP8)")
    parser.add_argument("--llm-api-key", default=None, help="Optional API key for remote OpenAI-compatible endpoint")
    parser.add_argument("--no-vision", action="store_true", help="Disable attaching 384x240 RGB scene image to VLM requests")
    parser.add_argument("--smoke-ticks", type=int, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--visible-smoke", action="store_true")
    parser.add_argument("--screenshot-out", type=Path, default=None)
    parser.add_argument("--no-chat-panel", action="store_true", help="Disable separate Tkinter Command & Chat Console")
    args = parser.parse_args()

    res = run_midbrain_cockpit(
        mode=args.mode,
        obs_mode=args.obs_mode,
        include_thin_rod=args.include_thin_rod,
        initial_command=args.initial_command,
        smoke_ticks=args.smoke_ticks,
        headless=args.headless,
        visible_smoke=args.visible_smoke,
        screenshot_out=args.screenshot_out,
        enable_chat_panel=not args.no_chat_panel,
        llm_base_url=args.llm_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        send_images_to_llm=not args.no_vision,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
