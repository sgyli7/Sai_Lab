"""Manifest-bound optional R3 developmental brake actor."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .plant import PHYSICS_DT, POLICY_DT, digest, source_identity
from .policy import COMMAND_NAMES, N_JOINTS, OBS_DIM
from .qualification import onnx_session

AGE_MAX_S = 4.
AGE_TICKS = round(AGE_MAX_S / POLICY_DT)
AGE_TAIL = ["stop_age_div_4s", "stop_age_div_4s_squared"]


class BrakeActor:
    """Accept the live proprioception/history plus elapsed STOP age."""

    def __init__(self, world, manifest: Path):
        manifest = Path(manifest)
        data = json.loads(manifest.read_text())
        try:
            filename = data["actor"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("Brake manifest must reference a named sibling actor")
            actor = manifest.parent / filename
            self.sha = digest(actor)
            contract = data["actor_contract"]
            model = world.spec
            exact = ((contract["lower_rad"], model.command_ranges[:, 0]),
                     (contract["upper_rad"], model.command_ranges[:, 1]),
                     (contract["neutral_rad"], model.neutral))
            if (
                data["skill"] != "brake" or data["actor_sha256"] != self.sha
                or data["braking"]["stage"] != "r3_fast_brake_v1"
                or data["actor_observation_count"] != OBS_DIM+2
                or data["phase_frequency_hz"] is not None
                or data["actor_period_s"] != POLICY_DT or data["physical_period_s"] != PHYSICS_DT
                or data["native_source"][world.mass] != source_identity(world.mass)
                or data["deployment_clock"]["age_max_s"] != AGE_MAX_S
                or data["deployment_clock"]["period_s"] != POLICY_DT
                or data["deployment_clock"]["nominal_phase_required"] is not False
                or contract["observation_count"] != OBS_DIM or contract["action_count"] != N_JOINTS
                or contract["absolute_radians"] is not True
                or tuple(contract["joint_order"]) != tuple(model.names)
                or tuple(contract["command_order"]) != COMMAND_NAMES
                or any(not np.array_equal(np.asarray(a, dtype=np.float32), b.astype(np.float32)) for a, b in exact)
                or data["input"] != {"name": "obs", "size": OBS_DIM+2, "dtype": "float32", "tail": AGE_TAIL}
                or data["output"] != {"name": "targets", "shape": [N_JOINTS], "unit": "absolute radians"}
            ):
                raise ValueError("Brake publication differs from the native STOP age or actuation contract")
        except (KeyError, TypeError) as exc:
            raise ValueError("Incomplete brake publication") from exc

        self.session = onnx_session(actor, self.sha)
        for nodes, name, width in ((self.session.get_inputs(), "obs", OBS_DIM+2),
                                   (self.session.get_outputs(), "targets", N_JOINTS)):
            if (len(nodes) != 1 or nodes[0].name != name or nodes[0].type != "tensor(float)"
                    or len(nodes[0].shape) != 2 or nodes[0].shape[-1] != width):
                raise ValueError("Brake graph differs from the published tensor interface")

    def __call__(self, observation, elapsed_ticks):
        # Same float32 multiply and square as training. The counter continues in
        # the runner so proving a four-second interval needs no actor prediction.
        age = np.float32(min(elapsed_ticks, AGE_TICKS)) * np.float32(POLICY_DT / AGE_MAX_S)
        tail = np.array([[age, age*age]], dtype=np.float32)
        inputs = np.concatenate((observation, tail), axis=1)
        return self.session.run(["targets"], {"obs": inputs})[0][0]
