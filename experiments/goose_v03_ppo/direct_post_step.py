"""Verified native post-contact resets, without a teacher or extra actor inputs."""

from pathlib import Path
import json

import numpy as np
import torch

from .plant import PHYSICS_DT, SUBSTEPS, digest, source_identity
from .policy import BEAK_AXIS, FRAME_DIM, HISTORY, N_JOINTS

RESET_PROBABILITY = .5
CASES = tuple((mass, hot, "flat") for mass in ("light", "heavy") for hot in (False, True))


class PostStepStarts:
    def __init__(self, path):
        path = Path(path)
        receipt_path = path.with_suffix(".json")
        receipt = json.loads(receipt_path.read_text())
        sha = digest(path)
        if (receipt["sha256"] != sha
            or receipt["native_source"] != {mass: source_identity(mass) for mass in ("light", "heavy")}
            or receipt["starts"] != 16 or receipt["one_tick_pose_velocity_and_drive_match"] != 16):
            raise ValueError("Native post-step state receipt does not match all 16 verified R3 resets")
        with np.load(path, allow_pickle=False) as archive:
            states = archive["integration"]
            prior = archive["last_target_rad"]
            history = archive["actor_previous_history"]
            sites = archive["pre_step_support_site_xy"]
            com = archive["pre_step_com_xy"]
            labels = json.loads(archive["records_json"].item())
        fields = (states, prior, history, sites, com)
        expected = ((16, 257), (16, N_JOINTS), (16, HISTORY, FRAME_DIM), (16, 2, 2), (16, 2))
        if (len(labels) != 16 or any(value.shape != shape for value, shape in zip(fields, expected, strict=True))
            or not all(np.isfinite(value).all() for value in fields) or not np.all(prior[:, BEAK_AXIS] == 0.)):
            raise ValueError("Post-step reset tensor geometry or quiet A5 differs from the receipt")
        self.rows = {key: [] for key in CASES}
        for label, state, target, frames, support_xy, com_xy in zip(labels, *fields, strict=True):
            key = (label["mass"], label["hot"], label["scene"])
            tick = label["native_step"]
            if (key not in self.rows or tick < SUBSTEPS or tick % SUBSTEPS
                or abs(state[0]-label["sim_time_s"]) > 1e-9
                or abs(tick*PHYSICS_DT-label["sim_time_s"]) > 1e-9
                or not isinstance(label["drive"], dict)):
                raise ValueError("Post-step state has a different scene, clock or native drive")
            self.rows[key].append({
                "state": {"integration":state.copy(), "drive":label["drive"], "steps":tick,
                          "mass":key[0], "hot":key[1]},
                "target":target.copy(), "history":frames.copy(), "sites":support_xy.copy(), "com":com_xy.copy(),
            })
        if any(len(choices) != 4 for choices in self.rows.values()):
            raise ValueError("Each flat mass/thermal case must have four equally likely states")
        self.identity = {
            "bank_sha256":sha, "receipt_sha256":digest(receipt_path), "probability":RESET_PROBABILITY,
            "support":"flat only", "states_per_mass_and_temperature":4,
        }

    def choose(self, cases, reset, generator):
        selections = {}
        for index in reset.nonzero().flatten().cpu().tolist():
            choices = self.rows.get(tuple(cases[index]))
            if choices and bool(torch.rand((), generator=generator) < RESET_PROBABILITY):
                selections[index] = choices[int(torch.randint(len(choices), (), generator=generator))]
        return selections
