"""Import only a verified direct locomotion actor's mean network."""

from pathlib import Path

import torch

from .plant import digest
from .policy import COMMAND_NAMES, N_JOINTS, OBS_DIM

# These older releases precede explicit actor-contract metadata. The archived
# task sources implement the same ordered center, target scales and commands.
LEGACY_TASK_SOURCES = frozenset((
    "e189f5190413fb24bf50acb06d49097f9b46765fd007bf0f00f711211618046b",
    "37dbb594ec84a02db986fba179d681f27cc607c16deb89829a060bada9b984ba",
    "c9895bf33ff78191bc27875b37dc3a95b5801e1f834073dd9545a8c13e9b71c2",
))


def actor_contract(task):
    action = task.action_model
    spec = task.world.spec
    return {
        "observation_count": OBS_DIM, "action_count": N_JOINTS, "command_order": COMMAND_NAMES,
        "joint_order": tuple(spec.names), "absolute_radians": True,
        "neutral_rad": action.neutral.tolist(), "center_rad": action.center.tolist(),
        "scale_rad": action.scale.tolist(), "lower_rad": action.lower.tolist(), "upper_rad": action.upper.tolist(),
        "action_gain": action.action_gain, "knee_bend": task.knee_bend,
    }


def load_initial_mean(actor, path, identity):
    path = Path(path)
    file_sha = digest(path)
    source = torch.load(path, map_location="cpu", weights_only=False)
    if digest(path) != file_sha:
        raise ValueError("Initial actor checkpoint changed during validation")
    prior = source["identity"]
    required = ("stage", "motion_only", "knee_bend", "action_gain", "official_start_fraction",
                "actor_period_s", "physical_period_s", "native_source", "rsl_rl")
    if any(prior.get(field) != identity[field] for field in required):
        raise ValueError("Initial actor source does not match the same native stage, clock or action settings")
    if "actor_contract" in prior:
        if prior["actor_contract"] != identity["actor_contract"]:
            raise ValueError("Initial actor source has a different actor/action contract")
        verification = "explicit actor contract"
    else:
        hashes = prior.get("code_sha256", {})
        if (hashes.get("direct_locomotion.py") not in LEGACY_TASK_SOURCES
            or any(hashes.get(file) != identity["code_sha256"].get(file) for file in ("policy.py", "learn.py"))):
            raise ValueError("Initial actor lacks explicit metadata or an audited legacy direct-generation contract")
        verification = "audited legacy task and fixed observation sources"
    states = source["ppo"]["actor_state_dict"]
    current = actor.state_dict()
    normalization = {key for key in current if key.startswith("obs_normalizer.")}
    if not normalization or normalization != {key for key in states if key.startswith("obs_normalizer.")}:
        raise ValueError("Initial actor observation normalization fields do not match")
    for key in normalization:
        value = current[key].detach().cpu()
        expected_value = states[key]
        if value.dtype != expected_value.dtype or not torch.equal(value, expected_value):
            raise ValueError("Initial actor observation normalization is not the same frozen calibration")
    learned = {key.removeprefix("mlp."): value for key, value in states.items() if key.startswith("mlp.")}
    expected = actor.mlp.state_dict()
    if (learned.keys() != expected.keys() or any(
            value.shape != expected[key].shape or value.dtype != expected[key].dtype
            or not bool(value.isfinite().all()) for key, value in learned.items())):
        raise ValueError("Invalid or incompatible actor mean network")
    actor.mlp.load_state_dict(learned, strict=True)
    return {
        "checkpoint_sha256": file_sha, "source_update": int(source["update"]), "verification": verification,
        "source_task_sha256": prior["code_sha256"]["direct_locomotion.py"],
        "source_stage": prior["stage"], "source_sigma_initial": prior["sigma"],
        "actor_contract": identity["actor_contract"],
        "initial_parameters_loaded": "actor.mlp only",
    }
