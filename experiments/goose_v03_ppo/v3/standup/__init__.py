"""Goose V3 100 Hz HoST 12-Terrain Arbitrary-Pose StandUp training, fixtures, and eval suite."""

from .fixtures import (
    DEFAULT_EVAL_FIXTURES_PATH,
    DEFAULT_FIXTURES_PATH,
    EVAL_POSE_FAMILIES,
    POSE_FAMILIES,
    TIER_NAMES,
    generate_eval_standup_cases,
    generate_standup_fixtures,
    load_standup_fixtures,
)
from .task import V3HostStandupTask, V3_STANDUP_SCALE

__all__ = [
    "DEFAULT_EVAL_FIXTURES_PATH",
    "DEFAULT_FIXTURES_PATH",
    "EVAL_POSE_FAMILIES",
    "POSE_FAMILIES",
    "TIER_NAMES",
    "V3HostStandupTask",
    "V3_STANDUP_SCALE",
    "generate_eval_standup_cases",
    "generate_standup_fixtures",
    "load_standup_fixtures",
]
