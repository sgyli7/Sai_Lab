"""Level 1.5 Causal Midbrain package for RUA V2."""

from __future__ import annotations

from typing import Any

from .async_llm_client import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    AsyncOpenAIClient,
    CandidateSelectReply,
    IntentParseReply,
    encode_rgb_to_b64_jpeg,
)
from .capability_filter import (
    REJECT_ALREADY_IN_BAY,
    REJECT_BAY_FULL,
    REJECT_FORBIDDEN_BY_INTENT,
    REJECT_NO_APPROACH_SKILL,
    REJECT_NOT_GRASPABLE,
    REJECT_NOT_VISIBLE_OCCLUDED,
    REJECT_OUT_OF_RANGE,
    REJECT_POSE_UNKNOWN,
    REJECT_UNCLAMPABLE_BELOW_30MM,
    CapabilityCandidateGenerator,
    resolve_forbidden_entity_ids,
)
from .midbrain_core import (
    VALID_ABLATIONS,
    VALID_MODES,
    BilingualRuleIntentParser,
    Level15Midbrain,
    LocalRuleCandidateScorer,
)

_COLAB_HELPER_EXPORTS = frozenset(
    {
        "MIDBRAIN_SESSION_PREFIX",
        "RECOMMENDED_MIDBRAIN_MODELS",
        "audit_colab_capacity",
        "build_vllm_launch_command",
        "check_endpoint_health",
        "launch_midbrain_vllm",
        "stop_midbrain_sessions",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COLAB_HELPER_EXPORTS:
        from . import colab_serve_helper

        return getattr(colab_serve_helper, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AsyncOpenAIClient",
    "BilingualRuleIntentParser",
    "CandidateSelectReply",
    "CapabilityCandidateGenerator",
    "DEFAULT_LLM_BASE_URL",
    "DEFAULT_LLM_MODEL",
    "IntentParseReply",
    "Level15Midbrain",
    "LocalRuleCandidateScorer",
    "MIDBRAIN_SESSION_PREFIX",
    "RECOMMENDED_MIDBRAIN_MODELS",
    "REJECT_ALREADY_IN_BAY",
    "REJECT_BAY_FULL",
    "REJECT_FORBIDDEN_BY_INTENT",
    "REJECT_NO_APPROACH_SKILL",
    "REJECT_NOT_GRASPABLE",
    "REJECT_NOT_VISIBLE_OCCLUDED",
    "REJECT_OUT_OF_RANGE",
    "REJECT_POSE_UNKNOWN",
    "REJECT_UNCLAMPABLE_BELOW_30MM",
    "VALID_ABLATIONS",
    "VALID_MODES",
    "audit_colab_capacity",
    "build_vllm_launch_command",
    "check_endpoint_health",
    "encode_rgb_to_b64_jpeg",
    "launch_midbrain_vllm",
    "resolve_forbidden_entity_ids",
    "stop_midbrain_sessions",
]
