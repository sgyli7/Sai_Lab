"""Goose V3 100 Hz Multi-Terrain Perceptive Dynamic Running package (`run_v3`)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .task import (
    RUN_ACTION_GAIN,
    RUN_KNEE_BEND,
    RUN_NOMINAL_COM_H,
    RUN_PHASE_HZ,
    RUN_PRIVILEGED_DIM,
    RUN_SPEED_LEVELS,
    V3RunTask,
    V3RunTaskConfig,
    mirror_run_actor_obs,
    mirror_run_privileged_obs,
    run_symmetry_augment,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "RUN_EVAL_CATEGORIES": (".eval", "RUN_EVAL_CATEGORIES"),
    "RUN_EVAL_SPEEDS": (".eval", "RUN_EVAL_SPEEDS"),
    "SMOOTH_AERIAL_TILES": (".eval", "SMOOTH_AERIAL_TILES"),
    "evaluate_v3_run_onnx": (".eval", "evaluate_v3_run_onnx"),
    "run_v3_run_trial": (".eval", "run_v3_run_trial"),
    "score_v3_run_gait": (".eval", "score_v3_run_gait"),
    "collect_v3_run_teacher_demos": (".warmstart", "collect_v3_run_teacher_demos"),
    "default_v2_run_teacher_onnx": (".warmstart", "default_v2_run_teacher_onnx"),
    "initialize_run_extero_columns": (".warmstart", "initialize_run_extero_columns"),
    "train_v3_run_bc_warmstart": (".warmstart", "train_v3_run_bc_warmstart"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = import_module(target[0], __name__)
    return getattr(mod, target[1])


__all__ = [
    "RUN_ACTION_GAIN",
    "RUN_EVAL_CATEGORIES",
    "RUN_EVAL_SPEEDS",
    "RUN_KNEE_BEND",
    "RUN_NOMINAL_COM_H",
    "RUN_PHASE_HZ",
    "RUN_PRIVILEGED_DIM",
    "RUN_SPEED_LEVELS",
    "SMOOTH_AERIAL_TILES",
    "V3RunTask",
    "V3RunTaskConfig",
    "collect_v3_run_teacher_demos",
    "default_v2_run_teacher_onnx",
    "evaluate_v3_run_onnx",
    "initialize_run_extero_columns",
    "mirror_run_actor_obs",
    "mirror_run_privileged_obs",
    "run_symmetry_augment",
    "run_v3_run_trial",
    "score_v3_run_gait",
    "train_v3_run_bc_warmstart",
]
