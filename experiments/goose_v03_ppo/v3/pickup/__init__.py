"""Goose V3 100 Hz Implicit-PD 3-Cargo Pickup world, task, trainer, and CPU eval suite."""

from .bc_warmstart import generate_v3_bc_dataset, invert_v3_raw_action, train_v3_bc_warmstart
from .eval import build_v3_pickup_scenario, evaluate_pickup_onnx, run_pickup_trial
from .task import (
    TAB_LOCAL_OFFSETS,
    V3_PICKUP_ACTION_GAIN,
    V3_PICKUP_KNEE_BEND,
    V3_PICKUP_PHASE_HZ,
    V3_PICKUP_PRIVILEGED_DIM,
    V3_PICKUP_SCALE,
    V3PickupTask,
    build_pickup_seed_banks,
    compute_pickup_v3_command,
    make_v3_pickup_action_map,
    mirror_pickup_actor_obs,
    mirror_pickup_privileged_obs,
    pickup_symmetry_augment,
)
from .world import V3CPUCargoWorld, V3DualMassCargoWorld, build_v3_cargo_model

__all__ = [
    "TAB_LOCAL_OFFSETS",
    "V3CPUCargoWorld",
    "V3DualMassCargoWorld",
    "V3PickupTask",
    "V3_PICKUP_ACTION_GAIN",
    "V3_PICKUP_KNEE_BEND",
    "V3_PICKUP_PHASE_HZ",
    "V3_PICKUP_PRIVILEGED_DIM",
    "V3_PICKUP_SCALE",
    "build_pickup_seed_banks",
    "build_v3_cargo_model",
    "build_v3_pickup_scenario",
    "compute_pickup_v3_command",
    "evaluate_pickup_onnx",
    "generate_v3_bc_dataset",
    "invert_v3_raw_action",
    "make_v3_pickup_action_map",
    "mirror_pickup_actor_obs",
    "mirror_pickup_privileged_obs",
    "pickup_symmetry_augment",
    "run_pickup_trial",
    "train_v3_bc_warmstart",
]
