"""Non-blocking Async Multimodal LLM/VLM Client for Level 1.5 Midbrain.

Supports both:
- Local Win11 Ollama native multimodal ``/api/chat`` (e.g. ``qwen3.5:9b``,
  ``qwen4``) with ``think: false``, ``format: "json"``, ``images: [b64]``,
  and exact ``prompt_eval_count`` / ``eval_count`` token telemetry.
- OpenAI-compatible vLLM / SGLang endpoints (e.g. Colab SSH tunnel
  ``http://127.0.0.1:18080/v1``) with ``chat_template_kwargs.enable_thinking=false``
  and standard multimodal ``image_url`` blocks.

Implements shared-weight dual use (`Docs/rua_v2_neo.md` §二):
- ``submit_intent_parse``: parses player natural-language instructions (plus
  workshop RGB snapshot & entity metadata) into a structured ``TaskIntentPlan``
  supporting both single-step pick/unload and 2-step composite pick-and-place.
- ``submit_candidate_select``: selects among feasible ``CandidateAction``
  entries (``PICK_ENTITY``, ``UNLOAD_ENTITY``, ``DRIVE_APPROACH``, etc.).

Strict Integrity Invariants:
- Runs all HTTP calls on a background ``ThreadPoolExecutor`` so the 50 Hz
  physics loop NEVER blocks waiting on network/VLM inference.
- Zero fake tokens: records exact server-reported prompt/completion tokens
  (or ``None`` if omitted).
- Zero silent fallback: on HTTP/network errors or disconnect, raises
  ``BackendUnavailableError`` on the returned ``Future``; on unparseable or
  truncated model JSON (after 1 compact repair retry), raises
  ``ModelOutputParseError`` (distinct from disconnect).
- Deterministic testing hooks: ``inject_artificial_delay_s`` and
  ``inject_disconnect`` support testing non-blocking physics, stale-epoch
  late-reply rejection, and safe-hold on disconnect.
"""

from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import io
import json
import os
import re
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from ..core.protocol import (
    BackendUnavailableError,
    CandidateAction,
    TaskIntentPlan,
    TaskSubgoal,
)

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]


DEFAULT_LLM_BASE_URL = "http://127.0.0.1:18080/v1"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LLM_MODEL = "qwen3.5:9b"


class ModelOutputParseError(RuntimeError):
    """Raised when a live model responded over HTTP but produced unparseable/truncated JSON.

    Kept strictly distinct from ``BackendUnavailableError`` so a JSON format or
    token-truncation hiccup is NEVER misreported as a backend disconnect.
    """

INTENT_PARSE_SYSTEM_PROMPT = (
    "You are the System 2 / Level 1.5 shared-weight multimodal task intent parser for "
    "physical wheeled-legged robot Sai 001 (with 6-DOF arm, gripper, and 2-slot active-clamp "
    "blue cargo bay) on a 40m x 40m workshop floor (safe bounds [-16, 16] m).\n"
    "You receive a Chinese or English player instruction, `robot_state` (live `robot_pose`, "
    "`start_pose`, `workshop_bounds_m`, `cargo_bay`), `visible_entities` (with `entity_id`, "
    "`kind`, `display_label`, `color_tags`, `shape`, `size_m`, `pos_local_m`, `distance_m`, "
    "`in_bay_slot`), and optionally an attached 3D workshop image. Fuse BOTH visual appearance "
    "and metadata to ground open-vocabulary descriptions (e.g. \"黄色平台\"/\"黄色表面\"/"
    "\"紫身黄顶的小方砖\" -> Bin10g; \"黄色球体\" -> Ball10g; \"紫色球体\" -> Ball15g; "
    "\"白瓶紫盖\" -> Bottle6g).\n"
    "Output ONLY a strict JSON object:\n"
    "{\n"
    '  "subgoals": [\n'
    '    {"subgoal_id": "sg_1", "op": "<op>", "target_query": "...", '
    '"target_zone": "...", "constraints": [...], "params": {...}}\n'
    "  ],\n"
    '  "forbidden_kinds": [],\n'
    '  "forbidden_ids": [],\n'
    '  "on_complete": "wait_here | pause_hold | cancel_release | reply_only | unrecognized_instruction",\n'
    '  "user_message": "<optional concise Chinese/English reply>"\n'
    "}\n"
    "ALL supported ops (NEVER return unrecognized_instruction for any of these!):\n"
    '1. "move_relative": relative drive/turn. params: {"distance_m": <float, +forward/-backward; default -0.6 for "后退", +0.6 for "前进">, "turn_deg": <float, +left(CCW)/-right(CW); 180=掉头, 360=转一圈>}.\n'
    '2. "navigate_to_pose": drive to world pose. params: {"target_x": <float>, "target_y": <float>, "target_yaw_deg": <float|null>, "reverse": <bool>}. Use start_pose (0,0,0) for "起点"/"原点"; set reverse=true for "后退到起点位置"/"倒车回起点".\n'
    '3. "approach_entity": drive up and stop beside a visible entity WITHOUT picking. Set target_query & constraints: ["entity_id:<id>"].\n'
    '4. "scan_around": rotate in place to scan the workshop.\n'
    '5. "pick_and_stow": pick a floor entity (in_bay_slot==null) into the blue cargo bay (target_zone="blue_bay", constraints=["entity_id:<id>"]).\n'
    '6. "unload_from_bay": unload an in-bay entity (in_bay_slot!=null) onto floor (target_zone="floor"), a visible entity Y (target_zone="<Y>", constraints=["entity_id:<X>", "place_on:<Y>"]), OR world XY (params={"place_x": <float>, "place_y": <float>}). '
    'Optional params={"place_offset_x": <float m>, "place_offset_y": <float m>} shift the drop point along surface Y\'s local XY axes. '
    'IMPORTANT: When placing MULTIPLE items onto the SAME platform/surface (e.g. Bin10g 88mm x 62mm), ALWAYS assign distinct non-overlapping place_offset_x values (e.g. -0.024 for the 1st item and +0.024 for the 2nd item, in meters!) so they sit side-by-side without knocking each other off! '
    'For floor object X onto surface Y, emit TWO subgoals: sg_1=pick_and_stow(X) then sg_2=unload_from_bay(X -> Y). If X is already in bay, emit ONLY unload_from_bay.\n'
    '7. "set_posture": params: {"posture": "crouch" | "stand"}.\n'
    '8. "arm_action": params: {"pose": "home" | "raise" | "extend" | "wave" | "open_gripper" | "close_gripper"}.\n'
    '9. "cargo_clamp": params: {"state": "open" | "close"}.\n'
    '10. "wait": params: {"duration_s": <float>}.\n'
    "Multi-Turn Reflection, User Criticism & Replanning:\n"
    "- You also receive `recent_history` (prior instructions, plans, completed subgoals, and failures) AND live `pos_world_m` on every entity in `visible_entities` plus the live workshop image.\n"
    '- When the user says "你失败了", "重新规划", "重做", "互相挤开了", "思考失败原因", or criticizes the previous attempt:\n'
    '  (1) NEVER return "unrecognized_instruction"!\n'
    "  (2) Diagnose what went wrong from `recent_history` + live `pos_world_m` + image (e.g., an item rolled off a platform to floor z≈0.02m because two items were both dropped at center offset 0.0).\n"
    '  (3) Write a CONCISE (1–2 sentences!) Chinese/English root-cause explanation in "user_message".\n'
    "  (4) Output corrected multi-step `subgoals` (e.g., pick displaced or centered balls back up and place them on Bin10g with distinct `place_offset_x: -0.024` and `+0.024`).\n"
    "Control, Q&A, and refusal rules:\n"
    '- Pause / stop / mind-change ("停一下别动", "球先别拿，停在这儿等我"): subgoals=[], add canceled kinds to forbidden_kinds, on_complete="pause_hold".\n'
    '- Release/drop ("松爪放下"): subgoals=[], on_complete="cancel_release".\n'
    '- Status questions ("你现在在哪？", "货仓里有什么？") or physically impossible requests ("飞起来"): subgoals=[], on_complete="reply_only", and write a factual Chinese/English answer in "user_message" using robot_state, visible_entities, and image.\n'
    '- ONLY pure empty/gibberish triggers like "开始" -> subgoals=[], on_complete="unrecognized_instruction".\n'
    "Compact examples:\n"
    '- "后退" -> {"subgoals":[{"subgoal_id":"sg_1","op":"move_relative","target_query":"","target_zone":"","constraints":[],"params":{"distance_m":-0.6,"turn_deg":0.0}}],"forbidden_kinds":[],"forbidden_ids":[],"on_complete":"wait_here"}\n'
    '- "后退3米" -> {"subgoals":[{"subgoal_id":"sg_1","op":"move_relative","target_query":"","target_zone":"","constraints":[],"params":{"distance_m":-3.0,"turn_deg":0.0}}],"forbidden_kinds":[],"forbidden_ids":[],"on_complete":"wait_here"}\n'
    '- "回到起点" -> {"subgoals":[{"subgoal_id":"sg_1","op":"navigate_to_pose","target_query":"","target_zone":"","constraints":[],"params":{"target_x":0.0,"target_y":0.0,"target_yaw_deg":0.0,"reverse":false}}],"forbidden_kinds":[],"forbidden_ids":[],"on_complete":"wait_here"}\n'
    '- "后退到起点位置" -> {"subgoals":[{"subgoal_id":"sg_1","op":"navigate_to_pose","target_query":"","target_zone":"","constraints":[],"params":{"target_x":0.0,"target_y":0.0,"target_yaw_deg":0.0,"reverse":true}}],"forbidden_kinds":[],"forbidden_ids":[],"on_complete":"wait_here"}\n'
    '- "左转90度，然后前进1米" -> 2 move_relative subgoals: {"turn_deg":90.0} then {"distance_m":1.0}.\n'
    '- "蹲下，挥挥手，再站起来" -> 3 subgoals: set_posture(crouch), arm_action(wave), set_posture(stand).\n'
    '- "走到紫色小球旁边" -> 1 subgoal: approach_entity(target_query="Ball15g", constraints=["entity_id:Ball15g"]).\n'
    '- "把黄色小球放到黄色平台上，然后后退到起点位置" -> 3 subgoals: pick_and_stow(Ball10g), unload_from_bay(Ball10g -> Bin10g, constraints=["entity_id:Ball10g","place_on:Bin10g"]), navigate_to_pose(target_x=0,target_y=0,target_yaw_deg=0,reverse=true).\n'
    '- "你现在在哪？货仓里有什么？" -> {"subgoals":[],"forbidden_kinds":[],"forbidden_ids":[],"on_complete":"reply_only","user_message":"当前位置约为 (x, y)，货仓状态为 ..."}.\n'
    "Do NOT output markdown or thinking outside the JSON object."
)

CANDIDATE_SELECT_SYSTEM_PROMPT = (
    "You are the Level 1.5 Causal Midbrain for physical robot Sai 001. "
    "Given the current subgoal, a list of pre-filtered candidate actions (with feasible "
    "status and physical reject_reasons), and recent execution history, choose the best "
    "FEASIBLE candidate_id or a safe control action. Output ONLY a strict JSON object:\n"
    "{\n"
    '  "selected_candidate_id": "<candidate_id or null>",\n'
    '  "action": "PICK_ENTITY | UNLOAD_ENTITY | DRIVE_APPROACH | PAUSE_HOLD | REOBSERVE_SCAN | ABORT_EXPLAIN | ASK_PLAYER",\n'
    '  "reason": "<concise explanation>",\n'
    '  "user_message": "<short bilingual or Chinese/English message if explaining/asking>"\n'
    "}\n"
    "NEVER select a candidate with feasible=false. Do NOT output text outside the JSON."
)


@dataclass(frozen=True)
class IntentParseReply:
    """Measured result of an async intent parse call."""

    task_epoch: int
    plan: TaskIntentPlan
    measured_prompt_tokens: int | None
    measured_completion_tokens: int | None
    wall_latency_ms: float
    model_id: str
    raw_output: str
    user_message: str = ""


@dataclass(frozen=True)
class CandidateSelectReply:
    """Measured result of an async candidate selection call."""

    task_epoch: int
    selected_candidate_id: str | None
    action: str
    reason: str
    user_message: str
    measured_prompt_tokens: int | None
    measured_completion_tokens: int | None
    wall_latency_ms: float
    model_id: str
    raw_output: str


def encode_rgb_to_b64_jpeg(rgb: Any | None, *, size: int = 384, quality: int = 82) -> str | None:
    """Encode an HxWx3 uint8 RGB array to a base64 JPEG string, or None."""
    if rgb is None or Image is None:
        return None
    arr = np.asarray(rgb, dtype=np.uint8) if np is not None else rgb
    img = Image.fromarray(arr)
    if size > 0 and (img.width > size or img.height > size):
        img.thumbnail((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _ollama_origin(base_url: str) -> str:
    """Return ``scheme://host[:port]`` origin for an Ollama endpoint URL."""
    raw = str(base_url).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    for suffix in ("/api/chat", "/api/tags", "/api", "/v1"):
        if raw.lower().endswith(suffix):
            return raw[: -len(suffix)].rstrip("/")
    return raw


def _is_ollama_url(base_url: str) -> bool:
    """Heuristically detect Ollama endpoints (port 11434 or native ``/api/*`` path)."""
    raw = str(base_url).strip().lower().rstrip("/")
    if not raw:
        return False
    parsed = urllib.parse.urlsplit(raw)
    if parsed.port == 11434 or ":11434" in raw:
        return True
    path = parsed.path.rstrip("/")
    if path in ("/api", "/api/chat", "/api/tags") or "/api/chat" in path or "/api/tags" in path:
        return True
    return False


def _select_preferred_model(
    available_models: Sequence[str],
    explicit_model: str | None = None,
) -> str | None:
    """Select best model ID: explicit override else ``qwen4* -> qwen3.5* -> qwen3-vl* -> qwen* -> first``."""
    models = [str(m).strip() for m in available_models if str(m).strip()]
    if explicit_model is not None and str(explicit_model).strip():
        want = str(explicit_model).strip()
        for m in models:
            if m.lower() == want.lower():
                return m
        return want
    if not models:
        return None

    priority_checks = (
        lambda ml: "qwen4" in ml,
        lambda ml: "qwen3.5" in ml or "qwen3_5" in ml,
        lambda ml: "qwen3-vl" in ml or "qwen3_vl" in ml or "qwen3vl" in ml,
        lambda ml: "qwen" in ml,
    )
    for pred in priority_checks:
        for m in models:
            if pred(m.lower()):
                return m
    return models[0]


def _probe_ollama_tags(
    origin: str,
    headers: Mapping[str, str],
    timeout_s: float,
) -> tuple[bool, list[str], str | None]:
    url = f"{origin}/api/tags"
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            if resp.status != 200:
                return False, [], f"HTTP {resp.status} from {url}"
            body = json.loads(resp.read().decode("utf-8"))
        models: list[str] = []
        for entry in body.get("models", ()):
            if isinstance(entry, Mapping):
                name = str(entry.get("name") or entry.get("model") or "").strip()
                if name:
                    models.append(name)
        return True, models, None
    except Exception as exc:
        return False, [], f"{url}: {exc}"


def _normalize_openai_v1_base_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL so it ends with ``/v1`` when missing."""
    clean = str(base_url).strip().rstrip("/")
    if not clean.lower().endswith("/v1") and "/v1/" not in clean.lower():
        return f"{clean}/v1"
    return clean


def _probe_openai_models(
    base_url: str,
    headers: Mapping[str, str],
    timeout_s: float,
) -> tuple[bool, list[str], str | None]:
    norm_base = _normalize_openai_v1_base_url(base_url)
    url = f"{norm_base}/models"
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            if resp.status != 200:
                return False, [], f"HTTP {resp.status} from {url}"
            body = json.loads(resp.read().decode("utf-8"))
        models: list[str] = []
        for entry in body.get("data", ()):
            if isinstance(entry, Mapping) and entry.get("id"):
                models.append(str(entry["id"]).strip())
        return True, models, None
    except Exception as exc:
        return False, [], f"{url}: {exc}"


def discover_live_endpoint(
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 1.5,
    *,
    probe_urls: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Probe live VLM endpoints in priority order and auto-select best Qwen model.

    Priority order:
      1. Explicit ``base_url`` or ``RUA_LLM_BASE_URL`` env var
      2. Colab SSH tunnel (``http://127.0.0.1:18080/v1``)
      3. Local Win11 Ollama (``http://127.0.0.1:11434/v1`` + native ``/api/tags``)
    """
    key = api_key if api_key is not None else os.environ.get("RUA_LLM_API_KEY", "")
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    explicit_model = (
        model
        if model is not None
        else (os.environ.get("RUA_LLM_MODEL", "").strip() or None)
    )

    candidates: list[str] = []
    if probe_urls is not None:
        candidates.extend(str(u).strip().rstrip("/") for u in probe_urls if str(u).strip())
    else:
        env_url = os.environ.get("RUA_LLM_BASE_URL", "").strip()
        for raw_u in (base_url, env_url, DEFAULT_LLM_BASE_URL, DEFAULT_OLLAMA_BASE_URL):
            if raw_u and str(raw_u).strip():
                norm = str(raw_u).strip().rstrip("/")
                if norm not in candidates:
                    candidates.append(norm)

    errors: list[str] = []
    for url in candidates:
        origin = _ollama_origin(url)
        ollama_hint = _is_ollama_url(url)

        if ollama_hint:
            alive, models, err = _probe_ollama_tags(origin, headers, timeout_s)
            if alive:
                chosen = _select_preferred_model(models, explicit_model) or DEFAULT_LLM_MODEL
                return {
                    "alive": True,
                    "base_url": url,
                    "model": chosen,
                    "is_ollama": True,
                    "available_models": models,
                    "error": None,
                }
            if err:
                errors.append(err)
            alive_v1, models_v1, err_v1 = _probe_openai_models(f"{origin}/v1", headers, timeout_s)
            if alive_v1:
                chosen = _select_preferred_model(models_v1, explicit_model) or DEFAULT_LLM_MODEL
                return {
                    "alive": True,
                    "base_url": f"{origin}/v1",
                    "model": chosen,
                    "is_ollama": True,
                    "available_models": models_v1,
                    "error": None,
                }
            if err_v1:
                errors.append(err_v1)
        else:
            alive_v1, models_v1, err_v1 = _probe_openai_models(url, headers, timeout_s)
            if alive_v1:
                chosen = _select_preferred_model(models_v1, explicit_model) or DEFAULT_LLM_MODEL
                return {
                    "alive": True,
                    "base_url": _normalize_openai_v1_base_url(url),
                    "model": chosen,
                    "is_ollama": False,
                    "available_models": models_v1,
                    "error": None,
                }
            if err_v1:
                errors.append(err_v1)
            # Also allow an explicit custom-port Ollama server (e.g. local mock server)
            if base_url is not None and url == str(base_url).strip().rstrip("/"):
                alive_ol, models_ol, err_ol = _probe_ollama_tags(origin, headers, timeout_s)
                if alive_ol:
                    chosen = _select_preferred_model(models_ol, explicit_model) or DEFAULT_LLM_MODEL
                    return {
                        "alive": True,
                        "base_url": url,
                        "model": chosen,
                        "is_ollama": True,
                        "available_models": models_ol,
                        "error": None,
                    }
                if err_ol:
                    errors.append(err_ol)

    first_url = candidates[0] if candidates else DEFAULT_LLM_BASE_URL
    return {
        "alive": False,
        "base_url": first_url,
        "model": explicit_model or DEFAULT_LLM_MODEL,
        "is_ollama": _is_ollama_url(first_url),
        "available_models": [],
        "error": "; ".join(errors) if errors else "No candidate endpoints configured",
    }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, stripping ``<think>`` blocks & fences."""
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text), flags=re.IGNORECASE | re.DOTALL).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(txt[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"No valid JSON object found in model output: {raw_text[:200]!r}")


def _extract_measured_tokens(body: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Return exact server-reported tokens, or (None, None) if unavailable."""
    usage = body.get("usage")
    if isinstance(usage, Mapping):
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        prompt_tokens = int(pt) if isinstance(pt, (int, float)) and not isinstance(pt, bool) else None
        completion_tokens = int(ct) if isinstance(ct, (int, float)) and not isinstance(ct, bool) else None
        return prompt_tokens, completion_tokens
    # Ollama native `/api/chat` exact counters
    pe = body.get("prompt_eval_count")
    ec = body.get("eval_count")
    if pe is not None or ec is not None:
        prompt_tokens = int(pe) if isinstance(pe, (int, float)) and not isinstance(pe, bool) else None
        completion_tokens = int(ec) if isinstance(ec, (int, float)) and not isinstance(ec, bool) else None
        return prompt_tokens, completion_tokens
    return None, None


class AsyncOpenAIClient:
    """Background-threaded OpenAI-compatible & native Ollama client for System 2 + Level 1.5."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 15.0,
        max_workers: int = 2,
        disable_thinking: bool = True,
        is_ollama: bool | None = None,
        inject_artificial_delay_s: float = 0.0,
        inject_disconnect: bool = False,
    ) -> None:
        raw_url = (
            base_url
            if base_url is not None
            else os.environ.get("RUA_LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
        )
        self.base_url = str(raw_url).rstrip("/")
        self.api_key = (
            api_key
            if api_key is not None
            else os.environ.get("RUA_LLM_API_KEY", "")
        )
        self.model = (
            model
            if model is not None
            else os.environ.get("RUA_LLM_MODEL", DEFAULT_LLM_MODEL)
        )
        self.timeout_s = float(timeout_s)
        self.disable_thinking = bool(disable_thinking)
        self.is_ollama = bool(is_ollama) if is_ollama is not None else _is_ollama_url(self.base_url)
        self.inject_artificial_delay_s = float(inject_artificial_delay_s)
        self.inject_disconnect = bool(inject_disconnect)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="rua-midbrain-llm",
        )
        self._closed = False

    def __enter__(self) -> AsyncOpenAIClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=False, cancel_futures=True)

    def set_artificial_delay(self, delay_s: float) -> None:
        self.inject_artificial_delay_s = max(0.0, float(delay_s))

    def set_disconnect(self, disconnected: bool) -> None:
        self.inject_disconnect = bool(disconnected)

    def _headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def health_check(self, *, timeout_s: float = 2.0) -> tuple[bool, str | None]:
        """Probe Ollama ``/api/tags`` (when Ollama) or OpenAI ``/v1/models``."""
        if self.inject_disconnect:
            return False, None
        hdrs = self._headers()
        if self.is_ollama:
            origin = _ollama_origin(self.base_url)
            alive, models, _ = _probe_ollama_tags(origin, hdrs, timeout_s)
            if alive:
                return True, _select_preferred_model(models, None)
            alive_v1, models_v1, _ = _probe_openai_models(f"{origin}/v1", hdrs, timeout_s)
            if alive_v1:
                return True, _select_preferred_model(models_v1, None)
            return False, None

        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, headers=hdrs, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                if resp.status != 200:
                    return False, None
                body = json.loads(resp.read().decode("utf-8"))
            data = body.get("data", [])
            first_model = str(data[0]["id"]) if data and isinstance(data[0], Mapping) and "id" in data[0] else None
            return True, first_model
        except Exception:
            return False, None

    def _post_ollama_chat(
        self,
        *,
        system_prompt: str,
        user_text: str,
        main_rgb_b64: str | None,
        max_tokens: int,
        t0: float,
    ) -> tuple[str, int | None, int | None, float, str]:
        user_msg: dict[str, Any] = {"role": "user", "content": user_text}
        if main_rgb_b64:
            user_msg["images"] = [main_rgb_b64]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
            "think": (not self.disable_thinking),
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": int(max_tokens),
            },
        }
        url = f"{_ollama_origin(self.base_url)}/api/chat"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
                body = json.loads(raw_bytes.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:240]
            except Exception:
                pass
            raise BackendUnavailableError(
                f"HTTP {exc.code} from {url}: {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(
                f"Ollama endpoint unreachable or invalid response at {url}: {exc}"
            ) from exc

        wall_latency_ms = (time.perf_counter() - t0) * 1000.0
        try:
            msg = body["message"]
            raw_output = str(msg["content"])
        except Exception as exc:
            raise BackendUnavailableError(
                f"Malformed Ollama /api/chat payload from {url}: {str(body)[:240]}"
            ) from exc

        prompt_tokens, completion_tokens = _extract_measured_tokens(body)
        actual_model = str(body.get("model") or self.model)
        return raw_output, prompt_tokens, completion_tokens, wall_latency_ms, actual_model

    def _post_chat_completions(
        self,
        *,
        system_prompt: str,
        user_text: str,
        main_rgb_b64: str | None = None,
        max_tokens: int = 320,
    ) -> tuple[str, int | None, int | None, float, str]:
        t0 = time.perf_counter()
        delay_s = float(self.inject_artificial_delay_s)
        if delay_s > 0.0:
            time.sleep(delay_s)
        if self.inject_disconnect:
            raise BackendUnavailableError(
                f"Injected disconnect on AsyncOpenAIClient ({self.base_url})"
            )

        if self.is_ollama:
            return self._post_ollama_chat(
                system_prompt=system_prompt,
                user_text=user_text,
                main_rgb_b64=main_rgb_b64,
                max_tokens=max_tokens,
                t0=t0,
            )

        if main_rgb_b64:
            user_content: Any = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{main_rgb_b64}"},
                },
            ]
        else:
            user_content = user_text

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
                body = json.loads(raw_bytes.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:240]
            except Exception:
                pass
            raise BackendUnavailableError(
                f"HTTP {exc.code} from {url}: {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(
                f"LLM endpoint unreachable or invalid response at {url}: {exc}"
            ) from exc

        wall_latency_ms = (time.perf_counter() - t0) * 1000.0
        try:
            choices = body["choices"]
            msg_content = choices[0]["message"]["content"]
            if isinstance(msg_content, list):
                text_parts = [
                    str(part.get("text", ""))
                    for part in msg_content
                    if isinstance(part, Mapping) and part.get("type") == "text"
                ]
                raw_output = "\n".join(text_parts)
            else:
                raw_output = str(msg_content)
        except Exception as exc:
            raise BackendUnavailableError(
                f"Malformed chat completion payload from {url}: {str(body)[:240]}"
            ) from exc

        prompt_tokens, completion_tokens = _extract_measured_tokens(body)
        actual_model = str(body.get("model") or self.model)
        return raw_output, prompt_tokens, completion_tokens, wall_latency_ms, actual_model

    def _run_intent_parse(
        self,
        task_epoch: int,
        instruction: str,
        visible_summary: str | Sequence[Mapping[str, Any]],
        main_rgb_b64: str | None,
        robot_state: Mapping[str, Any] | None = None,
        recent_history: Sequence[Mapping[str, Any]] | None = None,
    ) -> IntentParseReply:
        if isinstance(visible_summary, str):
            vis_text = visible_summary
        else:
            vis_text = json.dumps(list(visible_summary), ensure_ascii=False)
        state_block = (
            f"robot_state: {json.dumps(dict(robot_state), ensure_ascii=False)}\n"
            if robot_state is not None
            else ""
        )
        history_block = (
            f"recent_history: {json.dumps(list(recent_history), ensure_ascii=False)}\n"
            if recent_history
            else ""
        )
        user_text = (
            f"task_epoch: {int(task_epoch)}\n"
            f"player_instruction: {instruction}\n"
            f"{state_block}"
            f"{history_block}"
            f"visible_entities: {vis_text}\n"
            "Return strict JSON matching the schema."
        )
        raw_output, p_tok, c_tok, lat_ms, model_id = self._post_chat_completions(
            system_prompt=INTENT_PARSE_SYSTEM_PROMPT,
            user_text=user_text,
            main_rgb_b64=main_rgb_b64,
            max_tokens=1500,
        )
        try:
            data = _extract_json_object(raw_output)
        except Exception as first_exc:
            # 1 automatic compact JSON repair retry before raising ModelOutputParseError
            repair_text = (
                f"{user_text}\n"
                "Previous output was truncated or not valid JSON. "
                "Output ONLY a compact valid JSON object with a short 1-sentence user_message and concise subgoals."
            )
            raw_output2, p_tok2, c_tok2, lat_ms2, model_id2 = self._post_chat_completions(
                system_prompt=INTENT_PARSE_SYSTEM_PROMPT,
                user_text=repair_text,
                main_rgb_b64=main_rgb_b64,
                max_tokens=1500,
            )
            lat_ms = float(lat_ms) + float(lat_ms2)
            if p_tok is not None or p_tok2 is not None:
                p_tok = (p_tok or 0) + (p_tok2 or 0)
            if c_tok is not None or c_tok2 is not None:
                c_tok = (c_tok or 0) + (c_tok2 or 0)
            raw_output = raw_output2
            model_id = model_id2
            try:
                data = _extract_json_object(raw_output)
            except Exception as second_exc:
                raise ModelOutputParseError(
                    f"Failed to parse TaskIntentPlan JSON from model {model_id} after 1 retry "
                    f"(first={first_exc}; retry={second_exc})"
                ) from second_exc

        _NON_BAY_OPS = frozenset(
            {
                "move_relative",
                "navigate_to_pose",
                "approach_entity",
                "scan_around",
                "set_posture",
                "arm_action",
                "cargo_clamp",
                "wait",
            }
        )
        _KNOWN_PARAM_KEYS = (
            "distance_m",
            "turn_deg",
            "target_x",
            "target_y",
            "target_yaw_deg",
            "target_yaw_rad",
            "reverse",
            "posture",
            "pose",
            "state",
            "duration_s",
            "yaw_sweep_rad",
            "place_x",
            "place_y",
            "place_z",
            "place_offset_x",
            "place_offset_y",
        )

        def _encode_param(k: str, v: Any) -> str:
            if v is None:
                return f"param:{k}=null"
            if isinstance(v, bool):
                return f"param:{k}={'true' if v else 'false'}"
            if isinstance(v, (int, float)):
                return f"param:{k}={v}"
            return f"param:{k}={str(v).strip()}"

        subgoals: list[TaskSubgoal] = []
        for idx, item in enumerate(data.get("subgoals", ()), start=1):
            if not isinstance(item, Mapping):
                continue
            sg_id = str(item.get("subgoal_id") or f"sg_{idx}").strip()
            op = str(item.get("op") or "pick_and_stow").strip()
            op_l = op.lower()
            query = str(item.get("target_query") or "").strip()
            default_zone = (
                ""
                if op_l in _NON_BAY_OPS
                else ("floor" if op_l.startswith("unload") else "blue_bay")
            )
            zone = str(item.get("target_zone") if item.get("target_zone") is not None else default_zone).strip()
            raw_cons = item.get("constraints", ())
            cons_list: list[str] = (
                [str(c).strip() for c in raw_cons if str(c).strip()]
                if isinstance(raw_cons, (list, tuple))
                else []
            )
            # Encode structured `params` dict (and any top-level shorthand param keys) cleanly into constraints
            merged_params: dict[str, Any] = {}
            raw_params = item.get("params")
            if isinstance(raw_params, Mapping):
                for pk, pv in raw_params.items():
                    merged_params[str(pk).strip()] = pv
            for pk in _KNOWN_PARAM_KEYS:
                if pk in item and pk not in merged_params:
                    merged_params[pk] = item[pk]
            # Unpack optional `place_offset_xy: [ox, oy]` convenience list if emitted by VLM
            raw_off_xy = merged_params.pop("place_offset_xy", item.get("place_offset_xy"))
            if isinstance(raw_off_xy, (list, tuple)) and len(raw_off_xy) >= 2:
                merged_params.setdefault("place_offset_x", raw_off_xy[0])
                merged_params.setdefault("place_offset_y", raw_off_xy[1])
            existing_param_keys = {
                c.split("=", 1)[0].split(":", 1)[1].strip()
                for c in cons_list
                if c.startswith("param:") and "=" in c
            }
            for pk, pv in merged_params.items():
                if pk and pk not in existing_param_keys:
                    cons_list.append(_encode_param(pk, pv))

            subgoals.append(
                TaskSubgoal(
                    subgoal_id=sg_id,
                    op=op,
                    target_query=query,
                    target_zone=zone,
                    constraints=tuple(cons_list),
                )
            )

        raw_fk = data.get("forbidden_kinds", ())
        forbidden_kinds = tuple(str(x).strip() for x in raw_fk if str(x).strip()) if isinstance(raw_fk, (list, tuple)) else ()
        raw_fi = data.get("forbidden_ids", ())
        forbidden_ids = tuple(str(x).strip() for x in raw_fi if str(x).strip()) if isinstance(raw_fi, (list, tuple)) else ()
        on_complete = str(data.get("on_complete") or "wait_here").strip()
        user_message = str(data.get("user_message") or "").strip()

        plan = TaskIntentPlan(
            task_epoch=int(task_epoch),
            raw_instruction=str(instruction),
            subgoals=tuple(subgoals),
            forbidden_kinds=forbidden_kinds,
            forbidden_ids=forbidden_ids,
            on_complete=on_complete,
            decision_source=f"live_model:{model_id}",
        )
        return IntentParseReply(
            task_epoch=int(task_epoch),
            plan=plan,
            measured_prompt_tokens=p_tok,
            measured_completion_tokens=c_tok,
            wall_latency_ms=float(lat_ms),
            model_id=model_id,
            raw_output=raw_output,
            user_message=user_message,
        )

    def submit_intent_parse(
        self,
        task_epoch: int,
        instruction: str,
        visible_summary: str | Sequence[Mapping[str, Any]],
        main_rgb_b64: str | None = None,
        robot_state: Mapping[str, Any] | None = None,
        recent_history: Sequence[Mapping[str, Any]] | None = None,
    ) -> Future[IntentParseReply]:
        """Submit non-blocking intent parsing on the background executor."""
        return self._executor.submit(
            self._run_intent_parse,
            int(task_epoch),
            str(instruction),
            visible_summary,
            main_rgb_b64,
            robot_state,
            list(recent_history) if recent_history is not None else None,
        )

    def _run_candidate_select(
        self,
        task_epoch: int,
        subgoal: TaskSubgoal,
        candidates: Sequence[CandidateAction],
        history_tail: Sequence[Mapping[str, Any]],
        main_rgb_b64: str | None,
    ) -> CandidateSelectReply:
        cand_rows = [
            {
                "candidate_id": c.candidate_id,
                "entity_id": c.entity_id,
                "entity_kind": c.entity_kind,
                "display_label": c.display_label,
                "skill": c.skill,
                "distance_m": round(float(c.distance_m), 3) if c.distance_m == c.distance_m else None,
                "bay_slot": c.bay_slot,
                "feasible": bool(c.feasible),
                "reject_reasons": list(c.reject_reasons),
                "color_tags": c.metadata.get("color_tags", []),
                "clampable_in_bay": c.metadata.get("clampable_in_bay"),
            }
            for c in candidates
        ]
        user_payload = {
            "task_epoch": int(task_epoch),
            "subgoal": {
                "subgoal_id": subgoal.subgoal_id,
                "op": subgoal.op,
                "target_query": subgoal.target_query,
                "target_zone": subgoal.target_zone,
                "constraints": list(subgoal.constraints),
            },
            "candidates": cand_rows,
            "history_tail": list(history_tail)[-6:],
        }
        user_text = json.dumps(user_payload, ensure_ascii=False)
        raw_output, p_tok, c_tok, lat_ms, model_id = self._post_chat_completions(
            system_prompt=CANDIDATE_SELECT_SYSTEM_PROMPT,
            user_text=user_text,
            main_rgb_b64=main_rgb_b64,
            max_tokens=400,
        )
        try:
            data = _extract_json_object(raw_output)
        except Exception as first_exc:
            repair_text = (
                f"{user_text}\n"
                "Previous output was not valid JSON. Output ONLY a compact valid JSON object."
            )
            raw_output2, p_tok2, c_tok2, lat_ms2, model_id2 = self._post_chat_completions(
                system_prompt=CANDIDATE_SELECT_SYSTEM_PROMPT,
                user_text=repair_text,
                main_rgb_b64=main_rgb_b64,
                max_tokens=400,
            )
            lat_ms = float(lat_ms) + float(lat_ms2)
            if p_tok is not None or p_tok2 is not None:
                p_tok = (p_tok or 0) + (p_tok2 or 0)
            if c_tok is not None or c_tok2 is not None:
                c_tok = (c_tok or 0) + (c_tok2 or 0)
            raw_output = raw_output2
            model_id = model_id2
            try:
                data = _extract_json_object(raw_output)
            except Exception as second_exc:
                raise ModelOutputParseError(
                    f"Failed to parse CandidateSelect JSON from model {model_id} after 1 retry "
                    f"(first={first_exc}; retry={second_exc})"
                ) from second_exc

        sel_raw = data.get("selected_candidate_id")
        selected_id = str(sel_raw).strip() if sel_raw is not None and str(sel_raw).strip() else None
        default_act = (
            "UNLOAD_ENTITY"
            if (selected_id and subgoal.op.strip().lower().startswith("unload"))
            else ("PICK_ENTITY" if selected_id else "PAUSE_HOLD")
        )
        action = str(data.get("action") or default_act).strip().upper()
        reason = str(data.get("reason") or "").strip()
        user_msg = str(data.get("user_message") or "").strip()
        return CandidateSelectReply(
            task_epoch=int(task_epoch),
            selected_candidate_id=selected_id,
            action=action,
            reason=reason,
            user_message=user_msg,
            measured_prompt_tokens=p_tok,
            measured_completion_tokens=c_tok,
            wall_latency_ms=float(lat_ms),
            model_id=model_id,
            raw_output=raw_output,
        )

    def submit_candidate_select(
        self,
        task_epoch: int,
        subgoal: TaskSubgoal,
        candidates: Sequence[CandidateAction],
        history_tail: Sequence[Mapping[str, Any]] = (),
        main_rgb_b64: str | None = None,
    ) -> Future[CandidateSelectReply]:
        """Submit non-blocking candidate selection on the background executor."""
        return self._executor.submit(
            self._run_candidate_select,
            int(task_epoch),
            subgoal,
            list(candidates),
            list(history_tail),
            main_rgb_b64,
        )
