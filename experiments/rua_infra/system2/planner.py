"""Layer 3 Event-Triggered System 2 Slow Planner.

Architecture invariants:
1. **0 tok/s Nominal**: Never polled on a fixed tick; invoked strictly when
   ``System2WakeupQueue`` emits a ``WakeupEvent`` (OOD_ABSTAIN, SAFE_HOLD,
   GOAL_TERMINAL, or HUMAN_OVERRIDE).
2. **Append-Only Multimodal Prefix Cache**: Preserves exact multimodal user
   message payloads and raw assistant responses in ``_history_turns`` so live
   prefix caching matches the real wire messages, resetting only at mission
   boundaries (``reset_mission()``).
3. **Typed Action Compiler**: System 2 never emits raw motor/control scripts;
   every decision parses into validated ``System2CommandPrimitive`` calls.
4. **Honest Accounting & Zero Leakage**:
   - Offline rule fallback sets ``backend_used="local_rule_fallback"``,
     ``decision_source="local_rule:fallback"``, and ``None`` token counts
     (never fabricates synthetic completion tokens).
   - ``_deterministic_recover`` branches strictly on physical telemetry fields
     (``ahead_max_step_m``, ``cargo_secured``, ``cargo_in_bay_bounds``,
     ``manip_phase``, ``up_z``, ``all_safe``) and NEVER reads scenario or fault
     name strings from ``event.reason``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image

from ..core.bus import WakeupEvent
from ..core.protocol import BackendUnavailableError, DerateLevel, System2CommandPrimitive


@dataclass(frozen=True)
class PlanResult:
    """Output from one System 2 wakeup event with honest backend and token accounting."""

    event_id: int
    trigger_kind: str
    backend_used: str
    latency_ms: float
    prompt_tokens_est: int | None
    completion_tokens_est: int | None
    primitives: tuple[System2CommandPrimitive, ...] = ()
    raw_text: str = ""
    measured_prompt_tokens: int | None = None
    measured_completion_tokens: int | None = None
    decision_source: str = ""


def _encode_rgb_b64_jpeg(rgb: np.ndarray | None, *, size: int = 160) -> str | None:
    if rgb is None:
        return None
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class System2Planner:
    """Event-triggered System 2 planner with append-only multimodal prefix cache & typed compiler."""

    SYSTEM_PROMPT = (
        "You are Layer 3 System 2 Planner for an embodied robot (Sai_001 / Goose_V3). "
        "You are woken ONLY during OOD/SAFE_HOLD anomalies or mission replanning. "
        "NEVER output Python or motor scripts. Output ONLY a JSON list of typed primitives from: "
        "issue_drive_goal(dx_local, dy_local, dyaw_local, skill, crouch, max_derate), "
        "issue_pickup_goal(offset_xyz_m, re_approach), "
        "issue_unload_goal(offset_xyz_m), "
        "issue_reclamp_and_verify(), clear_hold_and_resume(reason)."
    )

    def __init__(
        self,
        *,
        mode: str = "auto",  # "auto" | "colab_tunnel" | "local_llama" | "deterministic"
        colab_endpoint: str = "http://127.0.0.1:18080/v1/chat/completions",
        local_endpoint: str = "http://127.0.0.1:8080/v1/chat/completions",
        model_name: str = "Qwen/Qwen4-35B-A3B",
        timeout_s: float = 12.0,
        require_live_vlm: bool = False,
    ) -> None:
        self.mode = str(mode).strip().lower()
        self.colab_endpoint = colab_endpoint
        self.local_endpoint = local_endpoint
        self.model_name = model_name
        self.timeout_s = float(timeout_s)
        self.require_live_vlm = bool(require_live_vlm)
        self._history_turns: list[dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        self.wakeup_count: int = 0
        self.total_completion_tokens: int = 0
        self.last_plan: PlanResult | None = None

    def reset_mission(self) -> None:
        """Reset prefix state strictly at mission boundaries."""
        self._history_turns = [{"role": "system", "content": self.SYSTEM_PROMPT}]
        self.wakeup_count = 0
        self.total_completion_tokens = 0
        self.last_plan = None

    def _compile_primitives_from_json(self, text: str) -> list[System2CommandPrimitive]:
        start = text.find("[")
        end = text.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("No JSON array found in System 2 output")
        items = json.loads(text[start : end + 1])
        out: list[System2CommandPrimitive] = []
        for item in items:
            p = str(item.get("primitive", "")).strip()
            args = dict(item.get("args", {}))
            rat = str(item.get("rationale", "llm_plan"))
            if p == "issue_drive_goal":
                out.append(
                    System2CommandPrimitive.issue_drive_goal(
                        dx_local=float(args.get("dx_local", 0.5)),
                        dy_local=float(args.get("dy_local", 0.0)),
                        dyaw_local=float(args.get("dyaw_local", 0.0)),
                        skill=str(args.get("skill", "flat_drive")),
                        crouch=float(args.get("crouch", 0.0)),
                        max_derate=DerateLevel.from_any(args.get("max_derate", "CAUTIOUS")),
                        rationale=rat,
                    )
                )
            elif p == "issue_pickup_goal":
                out.append(
                    System2CommandPrimitive.issue_pickup_goal(
                        offset_xyz_m=args.get("offset_xyz_m", [0.0, 0.0, 0.0]),
                        re_approach=bool(args.get("re_approach", False)),
                        rationale=rat,
                    )
                )
            elif p == "issue_unload_goal":
                out.append(
                    System2CommandPrimitive.issue_unload_goal(
                        offset_xyz_m=args.get("offset_xyz_m", [0.0, 0.0, 0.0]),
                        rationale=rat,
                    )
                )
            elif p == "issue_reclamp_and_verify":
                out.append(System2CommandPrimitive.issue_reclamp_and_verify(rationale=rat))
            elif p == "clear_hold_and_resume":
                out.append(
                    System2CommandPrimitive.clear_hold_and_resume(
                        reason=str(args.get("reason", "system2_resume")),
                        rationale=rat,
                    )
                )
        if not out:
            raise ValueError("Empty System 2 primitive list")
        return out

    def _call_openai_endpoint(
        self, endpoint: str, user_content: list[dict[str, Any]]
    ) -> tuple[str, int | None, int | None]:
        payload = {
            "model": self.model_name,
            "messages": [*self._history_turns, {"role": "user", "content": user_content}],
            "temperature": 0.0,
            "max_tokens": 220,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]["content"]
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        raw_p = usage.get("prompt_tokens")
        raw_c = usage.get("completion_tokens")
        return (
            str(msg),
            None if raw_p is None else int(raw_p),
            None if raw_c is None else int(raw_c),
        )

    def _deterministic_recover(self, event: WakeupEvent) -> tuple[list[System2CommandPrimitive], str]:
        """Derive recovery primitives strictly from physical telemetry fields (zero reason-string branching)."""
        snap = event.frame.snapshot
        sb = event.frame.sideband
        ts = snap.terrain_summary
        max_step = float(ts.get("ahead_max_step_m", 0.0))

        # 1. Attitude or hardware safety violation -> hold safely in place
        if (not snap.all_safe) or (snap.up_z < 0.78):
            prims = [
                System2CommandPrimitive.issue_drive_goal(
                    dx_local=0.0,
                    dy_local=0.0,
                    dyaw_local=0.0,
                    skill="safe_park",
                    crouch=0.0,
                    max_derate=DerateLevel.HOLD,
                    rationale="Attitude or safety invariant violated; maintain safe_park hold",
                ),
            ]
            return prims, "local_rule:attitude_hold"

        # 2. Cargo in bay (or clamping/secured phase) without verified bilateral lock -> reclamp & verify
        if (
            sb is not None
            and (sb.cargo_in_bay_bounds or sb.manip_phase in ("SECURED", "CLAMPING"))
            and (not sb.cargo_secured)
        ):
            prims = [
                System2CommandPrimitive.clear_hold_and_resume(
                    reason="system2_reclamp", rationale="Recover loose bay cargo clamp"
                ),
                System2CommandPrimitive.issue_reclamp_and_verify(
                    rationale="Re-engage cargo_drive clamp and verify bilateral pad contact"
                ),
            ]
            return prims, "local_rule:reclamp_cargo"

        # 3. Active pickup with cargo not in bay -> apply measured local target offset & re-pick
        if sb is not None and snap.active_skill == "pickup_and_clamp" and (not sb.cargo_in_bay_bounds):
            dx = float(sb.item_local_m[0]) - 0.240
            dy = float(sb.item_local_m[1]) - 0.0
            prims = [
                System2CommandPrimitive.clear_hold_and_resume(
                    reason="system2_visual_offset_repick", rationale="Apply local target offset"
                ),
                System2CommandPrimitive.issue_pickup_goal(
                    offset_xyz_m=(dx, dy, 0.0),
                    re_approach=False,
                    rationale=f"Compensate target offset dx={dx:.3f}m dy={dy:.3f}m",
                ),
            ]
            return prims, f"local_rule:repick_offset({dx:.3f},{dy:.3f})"

        # 4. Tall obstacle ahead (>= 10 cm step) -> 2-step lateral detour
        if max_step >= 0.10:
            prims = [
                System2CommandPrimitive.clear_hold_and_resume(
                    reason="system2_lateral_detour", rationale="Steer laterally past tall obstacle"
                ),
                System2CommandPrimitive.issue_drive_goal(
                    dx_local=-0.05,
                    dy_local=0.62,
                    dyaw_local=0.0,
                    skill="flat_drive",
                    crouch=0.0,
                    max_derate=DerateLevel.NORMAL,
                    rationale="Step 1: turn and clear obstacle width laterally",
                ),
                System2CommandPrimitive.issue_drive_goal(
                    dx_local=0.80,
                    dy_local=0.62,
                    dyaw_local=-1.25,
                    skill="flat_drive",
                    crouch=0.0,
                    max_derate=DerateLevel.NORMAL,
                    rationale="Step 2: advance forward in clear lane past obstacle",
                ),
            ]
            return prims, "local_rule:lateral_detour"

        # 5. Steep step ahead (>= 48 mm) -> route to stairs_60_up skill
        if max_step >= 0.048:
            prims = [
                System2CommandPrimitive.clear_hold_and_resume(
                    reason="system2_route_stairs60", rationale="Switch skill to stairs_60_up for steep step"
                ),
                System2CommandPrimitive.issue_drive_goal(
                    dx_local=0.90,
                    dy_local=0.0,
                    dyaw_local=0.0,
                    skill="stairs_60_up",
                    crouch=0.0,
                    max_derate=DerateLevel.NORMAL,
                    rationale="Traverse steep step using stairs_60_up profile",
                ),
            ]
            return prims, "local_rule:route_stairs_60_up"

        # 6. Default cautious clearance resume
        prims = [
            System2CommandPrimitive.clear_hold_and_resume(
                reason="system2_cautious_resume", rationale="Nominal cautious resume"
            ),
            System2CommandPrimitive.issue_drive_goal(
                dx_local=0.60,
                dy_local=0.0,
                dyaw_local=0.0,
                skill="flat_drive",
                crouch=0.0,
                max_derate=DerateLevel.CAUTIOUS,
                rationale="Proceed cautiously after telemetry inspection",
            ),
        ]
        return prims, "local_rule:cautious_resume"

    def plan_on_wakeup(self, event: WakeupEvent) -> PlanResult:
        """Execute one event-triggered System 2 planning cycle (append-only multimodal history)."""
        t0 = time.perf_counter()
        self.wakeup_count += 1
        snap = event.frame.snapshot
        sb = event.frame.sideband
        text_summary = (
            f"WAKEUP #{event.event_id} kind={event.trigger_kind} reason={event.reason}\n"
            f"snapshot={snap.to_json()}\n"
            f"sideband={sb.to_json() if sb else 'null'}"
        )
        user_content: list[dict[str, Any]] = [{"type": "text", "text": text_summary}]
        b64_main = _encode_rgb_b64_jpeg(event.frame.main_rgb)
        if b64_main:
            user_content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_main}"}}
            )
        b64_wrist = _encode_rgb_b64_jpeg(event.frame.wrist_rgb)
        if b64_wrist:
            user_content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_wrist}"}}
            )

        endpoints: list[tuple[str, str]] = []
        if self.mode == "colab_tunnel":
            endpoints = [("colab_vllm", self.colab_endpoint)]
        elif self.mode == "local_llama":
            endpoints = [("local_llama", self.local_endpoint)]
        elif self.mode == "auto":
            endpoints = [("colab_vllm", self.colab_endpoint), ("local_llama", self.local_endpoint)]

        backend_used = "local_rule_fallback"
        decision_source = "local_rule:fallback"
        raw_text = ""
        measured_p_toks: int | None = None
        measured_c_toks: int | None = None
        primitives: list[System2CommandPrimitive] = []
        live_called = False
        last_err: Exception | None = None

        for bname, ep in endpoints:
            try:
                raw_text, measured_p_toks, measured_c_toks = self._call_openai_endpoint(ep, user_content)
                primitives = self._compile_primitives_from_json(raw_text)
                backend_used = bname
                decision_source = f"live_model:{bname}:{self.model_name}"
                live_called = True
                break
            except Exception as exc:
                last_err = exc
                continue

        if not primitives:
            if self.require_live_vlm:
                raise BackendUnavailableError(
                    f"Live System 2 VLM required but unavailable (mode={self.mode!r}): {last_err}"
                )
            primitives, raw_text = self._deterministic_recover(event)
            backend_used = "local_rule_fallback"
            decision_source = "local_rule:fallback"
            measured_p_toks = None
            measured_c_toks = None

        # Preserve exact multimodal payload in append-only prefix history for live prefix caching.
        self._history_turns.append({"role": "user", "content": list(user_content)})
        assistant_content = raw_text if live_called else json.dumps([p.__dict__ for p in primitives])
        self._history_turns.append({"role": "assistant", "content": assistant_content})

        if measured_c_toks is not None:
            self.total_completion_tokens += measured_c_toks

        dt_ms = (time.perf_counter() - t0) * 1000.0
        res = PlanResult(
            event_id=event.event_id,
            trigger_kind=event.trigger_kind,
            backend_used=backend_used,
            latency_ms=dt_ms,
            prompt_tokens_est=measured_p_toks,
            completion_tokens_est=measured_c_toks,
            primitives=tuple(primitives),
            raw_text=raw_text,
            measured_prompt_tokens=measured_p_toks,
            measured_completion_tokens=measured_c_toks,
            decision_source=decision_source,
        )
        self.last_plan = res
        return res
