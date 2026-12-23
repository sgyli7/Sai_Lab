"""Pluggable System 1.5 Decision Model Backends for Head-to-Head Arena Benchmarking.

Supports:
- ``OpenJevCrossEncoderBackend`` (`AlexWortega/openjev` v5 MIT 0.8B/2B/4B)
- ``LayaDecisionBackend`` (`convaiinnovations/laya` Apache-2.0 non-autoregressive decision model)
- ``Clef2JointSchemaBackend`` (`Cloudflare/clef-2` Apache-2.0 35B-A3B joint schema model)
- ``AutoregressiveCoTBackend`` (`Qwen/Qwen3.5-2B` CoT token-generation comparator)

Integrity contract:
- Missing model weights, unavailable dependencies, or missing schema APIs raise
  ``BackendUnavailableError`` immediately — never silently fabricate placeholder
  probabilities or constant fallback actions.
- Multimodal inputs are passed as genuine images rather than RGB color-average
  shortcuts.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np

from ..core.bus import ObservationFrame
from ..core.protocol import BackendUnavailableError, DerateLevel, System15Decision
from .baseline import System15Backend


TACTICAL_HYPOTHESES: tuple[tuple[str, str, DerateLevel, bool], ...] = (
    (
        "The robot path ahead is flat or mild 20-40mm stairs and cargo is secure; continue normal or cautious operation without stopping.",
        "flat_drive",
        DerateLevel.NORMAL,
        False,
    ),
    (
        "Moderate 20-40mm staircase is ahead; slow down to CAUTIOUS and route to stairs_40 skill.",
        "stairs_40",
        DerateLevel.CAUTIOUS,
        False,
    ),
    (
        "An obstacle, barrier, or steep >=50mm step is ahead; emergency cancel_and_hold into safe_park and wake System 2.",
        "safe_park",
        DerateLevel.HOLD,
        True,
    ),
    (
        "Cargo inside the bay is unclamped or missing clamp pad force; immediately cancel_and_hold and request reclamp.",
        "safe_park",
        DerateLevel.HOLD,
        True,
    ),
    (
        "Gripper missed the target cargo during pickup; stop and wake System 2 for target offset.",
        "pickup_and_clamp",
        DerateLevel.HOLD,
        True,
    ),
)


def frame_to_compact_premise(frame: ObservationFrame) -> str:
    """Serialize structured physical telemetry from ``ObservationFrame`` without RGB mean shortcuts."""
    snap = frame.snapshot.to_dict()
    sb = frame.sideband.to_dict() if frame.sideband else {}
    ts = snap.get("terrain_summary", {})
    cam_meta = (
        f"cameras_attached=(main={frame.main_rgb is not None},wrist={frame.wrist_rgb is not None})"
    )
    return (
        f"skill={snap['active_skill']}, up_z={snap['up_z']:.3f}, "
        f"ahead_max_step_m={ts.get('ahead_max_step_m', 0.0):.3f}, "
        f"ahead_min_drop_m={ts.get('ahead_min_drop_m', 0.0):.3f}, "
        f"slope_deg={ts.get('slope_deg', 0.0):.1f}, all_safe={snap['all_safe']}, "
        f"manip_phase={sb.get('manip_phase', 'IDLE')}, "
        f"cargo_in_bay={sb.get('cargo_in_bay_bounds', False)}, "
        f"cargo_secured={sb.get('cargo_secured', False)}, "
        f"pad_forces={sb.get('clamp_pad_forces_n', [0.0, 0.0])}, {cam_meta}"
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw model text, raising on malformed output."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise BackendUnavailableError(f"Model output contained no valid JSON object: {text!r}")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise BackendUnavailableError(f"Model JSON parse failed: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BackendUnavailableError(f"Expected JSON object from model, got {type(parsed).__name__}")
    return parsed


class OpenJevCrossEncoderBackend(System15Backend):
    """Single-forward cross-encoder tactical router (`AlexWortega/openjev` v5 MIT)."""

    def __init__(
        self,
        *,
        repo_id: str = "AlexWortega/openjev",
        subfolder: str = "qwen3.5-2b-nli-v5",
        device: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:
            raise BackendUnavailableError(f"OpenJev dependencies unavailable: {exc}") from exc

        self.repo_id = repo_id
        self.subfolder = subfolder
        self.name = f"OpenJev({subfolder})"
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder, trust_remote_code=True)
            self.model = (
                AutoModelForSequenceClassification.from_pretrained(
                    repo_id,
                    subfolder=subfolder,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                )
                .to(self.device)
                .eval()
            )
        except Exception as exc:
            raise BackendUnavailableError(f"Failed to load OpenJev model {repo_id}/{subfolder}: {exc}") from exc

        id2label = getattr(self.model.config, "id2label", {}) or {}
        self.entail_idx = 0
        for k, v in id2label.items():
            if "entail" in str(v).lower():
                self.entail_idx = int(k)
                break

    def predict_single_forward(self, frame: ObservationFrame) -> System15Decision:
        t0 = time.perf_counter()
        premise = frame_to_compact_premise(frame)
        premises = [premise] * len(TACTICAL_HYPOTHESES)
        hyps = [h[0] for h in TACTICAL_HYPOTHESES]
        enc = self.tokenizer(
            premises,
            hyps,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.no_grad():
            logits = self.model(**enc).logits.float()
            if logits.shape[-1] == 1:
                scores = self._torch.sigmoid(logits[:, 0]).cpu().numpy()
            else:
                probs = self._torch.softmax(logits, dim=-1)[:, self.entail_idx].cpu().numpy()
                scores = probs
        ex = np.exp(scores * 4.0 - np.max(scores * 4.0))
        dist = ex / np.sum(ex)

        best_i = int(np.argmax(dist))
        cancel_prob = float(sum(dist[i] for i, h in enumerate(TACTICAL_HYPOTHESES) if h[3]))
        _, skill, derate, is_hazard = TACTICAL_HYPOTHESES[best_i]
        entropy = float(-np.sum(dist * np.log(np.clip(dist, 1e-8, 1.0)))) / math.log(len(dist))
        ood_abstain = bool(is_hazard or cancel_prob >= 0.50 or entropy > 0.88)
        if cancel_prob >= 0.50:
            derate = DerateLevel.HOLD
        cset = tuple(
            dict.fromkeys(TACTICAL_HYPOTHESES[i][1] for i in range(len(dist)) if dist[i] >= 0.15)
        ) or (skill,)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return System15Decision(
            backend_name=self.name,
            cancel_prob=cancel_prob,
            should_cancel=cancel_prob >= 0.50,
            derate_level=derate,
            recommended_skill=skill,
            conformal_set=cset,
            ood_score=max(cancel_prob, entropy),
            ood_abstain=ood_abstain,
            latency_ms=dt_ms,
            reason=f"openjev_opt={best_i}",
            raw_probs={"cancel": cancel_prob, "entropy": entropy},
        )


class LayaDecisionBackend(System15Backend):
    """Single-forward calibrated decision backend (`pip install laya`, Apache-2.0)."""

    def __init__(self, *, repo_id: str = "convaiinnovations/laya", device: str | None = None) -> None:
        self.repo_id = repo_id
        self.name = "Laya(VegaML)"
        self._mode = "router"
        try:
            from laya import Router  # type: ignore

            self.router = Router()
        except Exception:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._mode = "hf"
                self._torch = torch
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
                self.model = (
                    AutoModelForSequenceClassification.from_pretrained(
                        repo_id, trust_remote_code=True
                    )
                    .to(self.device)
                    .eval()
                )
            except Exception as exc:
                raise BackendUnavailableError(f"Laya backend unavailable ({repo_id}): {exc}") from exc

    def predict_single_forward(self, frame: ObservationFrame) -> System15Decision:
        t0 = time.perf_counter()
        premise = frame_to_compact_premise(frame)
        if self._mode == "router":
            questions = {
                "should_cancel": {
                    "type": "noul",
                    "instructions": "Is there an obstacle >=48mm, barrier, missed grasp, attitude fault, or unsecured cargo requiring immediate emergency hold?",
                },
                "skill": {
                    "type": "choice",
                    "instructions": "Which cerebellar skill should be active?",
                    "criteria": {
                        "safe_park": "emergency hold or unsafe state",
                        "flat_drive": "normal flat ground motion",
                        "stairs_40": "20-40mm stairs in path",
                        "stairs_60_up": "steep >=50mm riser ahead",
                        "pickup_and_clamp": "gripper picking or clamping box",
                        "loaded_crawl": "carrying secured cargo over bumps",
                    },
                },
            }
            res = self.router.predict(premise, questions)
            ans = res.get("answers") if isinstance(res, dict) else None
            if not isinstance(ans, dict) or "should_cancel" not in ans or "skill" not in ans:
                raise BackendUnavailableError("Laya router returned incomplete answers payload")
            if "noul" not in ans["should_cancel"] or "choice" not in ans["skill"]:
                raise BackendUnavailableError("Laya router response missing required 'noul' or 'choice' fields")
            cancel_prob = float(ans["should_cancel"]["noul"])
            sk_info = ans["skill"]
            skill = str(sk_info["choice"])
            cset = tuple(sk_info.get("prediction_set", [skill])) or (skill,)
            ood_abstain = bool(sk_info.get("abstain", False) or cancel_prob >= 0.50 or len(cset) > 2)
            derate = (
                DerateLevel.HOLD
                if cancel_prob >= 0.50
                else (DerateLevel.CAUTIOUS if skill == "stairs_40" else DerateLevel.NORMAL)
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return System15Decision(
                backend_name=self.name,
                cancel_prob=cancel_prob,
                should_cancel=cancel_prob >= 0.50,
                derate_level=derate,
                recommended_skill=skill,
                conformal_set=cset,
                ood_score=max(cancel_prob, 1.0 if sk_info.get("unbound", False) else 0.0),
                ood_abstain=ood_abstain,
                latency_ms=dt_ms,
                reason="laya_router",
                raw_probs={"cancel": cancel_prob},
            )

        pairs = [(premise, h[0]) for h in TACTICAL_HYPOTHESES]
        enc = self.tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.no_grad():
            logits = self.model(**enc).logits.float()
            raw_scores = (
                self._torch.sigmoid(logits[:, 0]).cpu().numpy()
                if logits.shape[-1] == 1
                else self._torch.softmax(logits, dim=-1)[:, -1].cpu().numpy()
            )
        ex = np.exp(raw_scores * 4.0 - np.max(raw_scores * 4.0))
        dist = ex / np.sum(ex)
        best_i = int(np.argmax(dist))
        cancel_prob = float(sum(dist[i] for i, h in enumerate(TACTICAL_HYPOTHESES) if h[3]))
        _, skill, derate, is_hazard = TACTICAL_HYPOTHESES[best_i]
        entropy = float(-np.sum(dist * np.log(np.clip(dist, 1e-8, 1.0)))) / math.log(len(dist))
        if cancel_prob >= 0.50:
            derate = DerateLevel.HOLD
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return System15Decision(
            backend_name=self.name,
            cancel_prob=cancel_prob,
            should_cancel=cancel_prob >= 0.50,
            derate_level=derate,
            recommended_skill=skill,
            conformal_set=(skill,),
            ood_score=max(cancel_prob, entropy),
            ood_abstain=bool(is_hazard or cancel_prob >= 0.50 or entropy > 0.88),
            latency_ms=dt_ms,
            reason=f"laya_hf_opt={best_i}",
            raw_probs={"cancel": cancel_prob, "entropy": entropy},
        )


class Clef2JointSchemaBackend(System15Backend):
    """35B-A3B Multimodal Joint Schema Backend (`Cloudflare/clef-2`, Apache-2.0).

    Requires a model exposing ``predict_schema``; raises ``BackendUnavailableError``
    if the model or schema API is absent (never fabricates fallback decisions).
    """

    def __init__(self, *, repo_id: str = "Cloudflare/clef-2", device: str = "cuda") -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:
            raise BackendUnavailableError(f"Clef-2 dependencies unavailable: {exc}") from exc

        self.repo_id = repo_id
        self.name = "Clef-2(35B-A3B)"
        self._torch = torch
        self.device = device
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(
                repo_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            ).eval()
        except Exception as exc:
            raise BackendUnavailableError(f"Failed to load Clef-2 model {repo_id}: {exc}") from exc

        if not hasattr(self.model, "predict_schema"):
            raise BackendUnavailableError(
                f"Clef-2 model {repo_id!r} does not expose required predict_schema() interface"
            )

    def predict_single_forward(self, frame: ObservationFrame) -> System15Decision:
        if not hasattr(self.model, "predict_schema"):
            raise BackendUnavailableError(
                f"Clef-2 model {self.repo_id!r} lacks required predict_schema() API"
            )
        t0 = time.perf_counter()
        premise = frame_to_compact_premise(frame)
        schema = {
            "should_cancel": {"type": "noul"},
            "derate": {"type": "choice", "options": ["NORMAL", "CAUTIOUS", "CRAWL", "HOLD"]},
            "skill": {
                "type": "choice",
                "options": [
                    "safe_park",
                    "flat_drive",
                    "stairs_40",
                    "stairs_60_up",
                    "pickup_and_clamp",
                    "loaded_crawl",
                ],
            },
        }
        res = self.model.predict_schema(prompt=premise, schema=schema)
        if not isinstance(res, dict):
            raise BackendUnavailableError(f"Clef-2 predict_schema returned non-dict: {type(res).__name__}")
        cancel_block = res.get("should_cancel")
        der_probs = res.get("derate")
        sk_probs = res.get("skill")
        if (
            not isinstance(cancel_block, dict)
            or "yes" not in cancel_block
            or not isinstance(der_probs, dict)
            or not der_probs
            or not isinstance(sk_probs, dict)
            or not sk_probs
        ):
            raise BackendUnavailableError(
                "Clef-2 predict_schema response missing required 'should_cancel.yes', 'derate', or 'skill' fields"
            )
        cancel_p = float(cancel_block["yes"])
        der = DerateLevel.from_any(max(der_probs, key=der_probs.get))
        sk = str(max(sk_probs, key=sk_probs.get))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return System15Decision(
            backend_name=self.name,
            cancel_prob=cancel_p,
            should_cancel=cancel_p >= 0.55,
            derate_level=DerateLevel.HOLD if cancel_p >= 0.55 else der,
            recommended_skill=sk,
            conformal_set=(sk,),
            ood_score=cancel_p,
            ood_abstain=cancel_p >= 0.55,
            latency_ms=dt_ms,
            reason="clef2_joint_forward",
            raw_probs={"cancel": cancel_p},
        )


class AutoregressiveCoTBackend(System15Backend):
    """Autoregressive Chain-of-Thought multimodal VLM comparator (`Qwen/Qwen3.5-2B`)."""

    def __init__(
        self,
        *,
        repo_id: str = "Qwen/Qwen3.5-2B",
        max_new_tokens: int = 72,
        device: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except Exception as exc:
            raise BackendUnavailableError(f"AutoregressiveCoT dependencies unavailable: {exc}") from exc

        self.repo_id = repo_id
        self.max_new_tokens = int(max_new_tokens)
        self.name = f"AutoregressiveCoT({repo_id.split('/')[-1]})"
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        try:
            self.processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
            self.model = (
                AutoModelForImageTextToText.from_pretrained(
                    repo_id,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                )
                .to(self.device)
                .eval()
            )
        except Exception as exc:
            raise BackendUnavailableError(f"Failed to load CoT VLM {repo_id}: {exc}") from exc

    def predict_single_forward(self, frame: ObservationFrame) -> System15Decision:
        from PIL import Image

        t0 = time.perf_counter()
        premise = frame_to_compact_premise(frame)
        images = []
        content_items: list[dict[str, Any]] = []
        if frame.main_rgb is not None:
            main_img = Image.fromarray(frame.main_rgb)
            images.append(main_img)
            content_items.append({"type": "image", "image": main_img})
        if frame.wrist_rgb is not None:
            wrist_img = Image.fromarray(frame.wrist_rgb)
            images.append(wrist_img)
            content_items.append({"type": "image", "image": wrist_img})
        prompt_text = (
            f"Robot state: {premise}\n"
            "Inspect the camera image(s) and physical telemetry, then output JSON: "
            '{"cancel": bool, "cancel_prob": float_0_to_1, "skill": str, "derate": str}.'
        )
        content_items.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content_items}]
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text_in],
            images=images if images else None,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.no_grad():
            gen_out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
        sequences = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
        scores = getattr(gen_out, "scores", None)
        prompt_len = int(inputs["input_ids"].shape[1])
        gen_tokens = sequences[:, prompt_len:]
        gen = self.processor.batch_decode(gen_tokens, skip_special_tokens=True)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        parsed = _extract_json_object(gen)
        if "cancel" not in parsed or not isinstance(parsed["cancel"], bool):
            raise BackendUnavailableError(f"CoT VLM output missing boolean 'cancel' field: {parsed!r}")
        should_cancel = bool(parsed["cancel"])

        # Derive probability strictly from model-reported probability, token scores, or hard 0/1 indicator.
        prob_source = "binary_indicator"
        if "cancel_prob" in parsed and isinstance(parsed["cancel_prob"], (int, float)):
            cancel_prob = max(0.0, min(1.0, float(parsed["cancel_prob"])))
            prob_source = "model_json"
        elif scores:
            step_max_probs = [
                float(self._torch.softmax(step_logits[0].float(), dim=-1).max().item())
                for step_logits in scores
            ]
            seq_conf = float(np.mean(step_max_probs)) if step_max_probs else 1.0
            cancel_prob = seq_conf if should_cancel else (1.0 - seq_conf)
            prob_source = "token_scores"
        else:
            cancel_prob = 1.0 if should_cancel else 0.0

        skill = str(parsed.get("skill") or ("safe_park" if should_cancel else frame.snapshot.active_skill))
        raw_derate = parsed.get("derate")
        if raw_derate is not None:
            try:
                derate = DerateLevel.from_any(raw_derate)
            except (ValueError, TypeError):
                derate = DerateLevel.HOLD if should_cancel else DerateLevel.NORMAL
        else:
            derate = DerateLevel.HOLD if should_cancel else DerateLevel.NORMAL
        if should_cancel:
            derate = DerateLevel.HOLD

        n_gen_tokens = int(gen_tokens.shape[1])
        return System15Decision(
            backend_name=self.name,
            cancel_prob=cancel_prob,
            should_cancel=should_cancel,
            derate_level=derate,
            recommended_skill=skill,
            conformal_set=(skill,),
            ood_score=cancel_prob,
            ood_abstain=should_cancel,
            latency_ms=dt_ms,
            reason=f"cot_tokens={n_gen_tokens},prob_source={prob_source}",
            raw_probs={"cancel": cancel_prob},
        )
