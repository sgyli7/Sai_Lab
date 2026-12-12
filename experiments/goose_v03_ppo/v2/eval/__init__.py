"""Unified V2 200Hz CPU MuJoCo 3.15.0 blind evaluation suite for walk, run, standup, and pickup."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CargoRawTrace": ".gait_checks",
    "FastRawTrace": ".gait_checks",
    "score_pickup_trial": ".gait_checks",
    "score_run_anti_racewalk": ".gait_checks",
    "score_standup_safety": ".gait_checks",
    "score_walk_full_height_stop": ".gait_checks",
    "validate_scene_not_train": ".gait_checks",
    "render_dual_view": ".media_v2",
    "render_feet_closeup_slowmo": ".media_v2",
    "V2Actor": ".suite",
    "eval_pickup": ".suite",
    "eval_pickup_suite": ".suite",
    "eval_run": ".suite",
    "eval_run_speed_sweep": ".suite",
    "eval_run_suite": ".suite",
    "eval_standup": ".suite",
    "eval_standup_suite": ".suite",
    "eval_walk": ".suite",
    "eval_walk_suite": ".suite",
    "promote_final_receipt": ".suite",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = import_module(mod_name, __name__)
    return getattr(mod, name)
