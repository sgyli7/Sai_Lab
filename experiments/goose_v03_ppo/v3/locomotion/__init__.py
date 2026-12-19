"""Goose V3 100 Hz Unified 12-Terrain Perceptive Locomotion task, trainer, and CPU eval suite."""

from .eval import evaluate_locomotion_onnx
from .task import (
    LOCO_ACTION_GAIN,
    LOCO_KNEE_BEND,
    LOCO_PHASE_HZ,
    LOCO_PRIVILEGED_DIM,
    V3LocomotionTask,
    locomotion_symmetry_augment,
    mirror_locomotion_actor_obs,
    mirror_locomotion_privileged_obs,
)

__all__ = [
    "LOCO_ACTION_GAIN",
    "LOCO_KNEE_BEND",
    "LOCO_PHASE_HZ",
    "LOCO_PRIVILEGED_DIM",
    "V3LocomotionTask",
    "evaluate_locomotion_onnx",
    "locomotion_symmetry_augment",
    "mirror_locomotion_actor_obs",
    "mirror_locomotion_privileged_obs",
]
