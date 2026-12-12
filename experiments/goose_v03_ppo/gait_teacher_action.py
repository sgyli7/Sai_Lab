"""Single-input access to the existing incremental gait action mapping."""

import json
from time import perf_counter

import numpy as np
import torch

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import replay
from .gait_native_shape_mpc import SMOOTH_RATE
from .gait_retarget import feet
from .incremental import IncrementalActionMap, PREVIOUS_TARGET
from .plant import NativeWorld, OUTPUT, POLICY_DT, SUBSTEPS, contract, digest, write_json
from .policy import BEAK_AXIS, COMMAND_DIM, COMMAND_NAMES, N_JOINTS, OBS_DIM
from .qualification import tracking


class TeacherActionMap:
    """Map one CPU action18 and the actual previously delivered action.

    As in training/export, out-of-range normalized requests saturate and
    outputs are float32. NumPy input returns NumPy, Tensor input returns Tensor.
    """

    def __init__(self, spec, speed=.25):
        names = tuple(contract("light")["joint_order"])
        if (tuple(spec.names) != names or len(names) != N_JOINTS
                or names[BEAK_AXIS] != "beak_input_rotor" or spec.neutral[BEAK_AXIS] != 0.):
            raise ValueError("Native axis order and quiet-beak neutral must match the training contract")
        if not np.isfinite(speed):
            raise ValueError("Expected a finite movement command")
        low, high = torch.tensor(spec.command_ranges, dtype=torch.float32).T
        limits = torch.tensor(SMOOTH_RATE * POLICY_DT, dtype=torch.float32)
        self.mapping = IncrementalActionMap(low, torch.tensor(spec.neutral, dtype=torch.float32), high, limits)
        self.lower, self.upper = low, high
        self.request = torch.zeros(1, COMMAND_DIM, dtype=torch.float32)
        self.request[0, COMMAND_NAMES.index("velocity")] = 1.
        self.request[0, COMMAND_NAMES.index("body_vx")] = speed

    @staticmethod
    def _vector(values):
        if isinstance(values, torch.Tensor) and values.device.type != "cpu":
            raise ValueError("Single-input teacher action calls use CPU tensors")
        x = torch.as_tensor(values, dtype=torch.float32)
        if x.shape not in ((N_JOINTS,), (1, N_JOINTS)) or not bool(torch.isfinite(x).all()):
            raise ValueError("Expected one finite [18] or [1,18] action")
        return x.reshape(1, N_JOINTS)

    def _previous(self, previous_target):
        prior = self._vector(previous_target)
        if (bool((prior < self.lower - 1.e-7).any()) or bool((prior > self.upper + 1.e-7).any())
                or prior[0, BEAK_AXIS] != 0.):
            raise ValueError("Previous action must be a legal absolute target with a quiet beak")
        return self.mapping.encode(prior)

    @staticmethod
    def _output(data, like):
        value = data.reshape(like.shape if hasattr(like, "shape") else np.shape(like))
        return value if isinstance(like, torch.Tensor) else value.detach().numpy()

    def raw_to_target(self, raw, previous_target):
        """Apply the network's normalized increment and return absolute targets."""
        target = self.mapping.apply_increment(self._vector(raw), self._previous(previous_target), self.request)
        return self._output(target, raw)

    def reference_to_raw(self, reference_target, previous_target):
        """Project absolute reference positions to the original normalized action."""
        raw = self.mapping.encode_delta(self._vector(reference_target), self._previous(previous_target))
        return self._output(raw, reference_target)

    def project_reference(self, reference_target, previous_target):
        """Return normalized increment, executable target, and signed projection error."""
        previous = self._previous(previous_target)
        raw = self.mapping.encode_delta(self._vector(reference_target), previous)
        target = self.mapping.apply_increment(raw, previous, self.request)
        raw = self._output(raw, reference_target)
        target = self._output(target, reference_target)
        reference = reference_target if isinstance(reference_target, torch.Tensor) else np.asarray(reference_target)
        return raw, target, target - reference


def preflight():
    original_receipt = OUTPUT / "strategy_audit_20261202/owner_shared_action_preflight.json"
    source = OUTPUT / "gait_orbit_round3/low_sway_native/narrow149_ff/entry_01_preview"
    out = OUTPUT / "gait_joint_cycle_20261202/sol_action_receipt.json"
    torch.set_num_threads(1)
    started = perf_counter()
    expected = json.loads(original_receipt.read_text())
    info = json.loads((source / "decision.json").read_text())
    path = source / "native.npz"
    if digest(path) != expected["source_sha256"]:
        raise RuntimeError("Known physical action trace changed")
    onset, duration = info["entry_native_s"], info["safe_duration_s"]
    cut = round(onset / POLICY_DT)
    with np.load(path) as saved:
        source_actions = saved["targets"]
        source_qpos = saved["qpos"]
    w = NativeWorld()
    shared = TeacherActionMap(w.spec)
    prefix, _ = replay(w, source_actions[:cut])
    state = w.snapshot()
    equal = bool(np.array_equal(prefix.arrays()["qpos"], source_qpos[:cut*SUBSTEPS]))
    if not equal or not score_safety(prefix, w.spec)["pass"]:
        raise RuntimeError("Original actual action prefix changed")

    rows = []
    for mode in ("native_float64", "absolute_float32", "shared_rate_map_float32"):
        w.restore(state)
        trace = RawTrace(w)
        positions, targets, raw_actions = [], [], []
        previous = source_actions[cut-1].astype(np.float32)
        mapping_seconds = 0.
        parity = True

        def observe(world, before, record):
            trace(world, before, record)
            positions.append(feet(trace.scratch, trace.sites)[0])

        for reference in source_actions[cut:]:
            target = reference
            if mode == "absolute_float32":
                target = reference.astype(np.float32)
            elif mode == "shared_rate_map_float32":
                tick_start = perf_counter()
                raw, target, _ = shared.project_reference(reference, previous)
                mapping_seconds += perf_counter() - tick_start
                obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)
                obs[:, PREVIOUS_TARGET] = shared.mapping.encode(torch.from_numpy(previous[None]))
                obs[:, -COMMAND_DIM:] = shared.request
                exported = shared.mapping.from_observation(torch.from_numpy(raw[None]), obs)[0].numpy()
                parity &= bool(np.array_equal(target, exported))
                previous = target.copy()
                raw_actions.append(raw)
            targets.append(target.copy())
            w.step(target, observe)
        data = trace.arrays()
        data["sole_position"] = np.asarray(positions)
        error = np.abs(data["qpos"] - source_qpos[cut*SUBSTEPS:]).max(axis=1)
        changes = np.flatnonzero(error > 1.e-6)
        recorded_targets = np.array(targets)
        diff = recorded_targets - source_actions[cut:]
        row = dict(mode=mode, max_target_difference_rad=float(np.abs(diff).max()),
                   max_absolute_applied_target_rad=float(np.abs(recorded_targets).max()),
                   max_absolute_requested_target_rad=float(np.abs(source_actions[cut:]).max()),
                   first_state_error_over_1e_6_s=float(data["time"][changes[0]] + .005) if len(changes) else None,
                   peak_state_difference=float(error.max()), safety=score_safety(trace,w.spec),
                   motion=tracking(data,onset,duration,(.25,0.,0.),settle=0.))
        if mode == "shared_rate_map_float32":
            row.update(export_mapping_bitwise=parity, mapping_cpu_time_s=mapping_seconds,
                       calls=len(raw_actions), raw_range=[float(np.min(raw_actions)), float(np.max(raw_actions))],
                       target_projection_axis_error_rad=np.abs(diff).max(axis=0).tolist())
            if not parity:
                raise RuntimeError("Teacher helper diverged from export mapping")
        saved = next(r for r in expected["cases"] if r["mode"] == mode)
        for key in ("max_target_difference_rad", "peak_state_difference", "motion", "safety"):
            if row[key] != saved[key]:
                raise RuntimeError(f"Reproduced {mode} disagrees with the pinned receipt field {key}")
        rows.append(row)

    witnesses = rows[-1]["motion"]["walking_support"]["events"]
    if ([r["foot"] for r in witnesses] != ["left", "right"]
            or not all(r["advance_mm"] > 0. for r in witnesses)):
        raise RuntimeError("The shared target command no longer makes both measured forward placements")
    write_json(out, dict(source_sha256=digest(path), exact_no_reset_prefix=equal,
               verified_existing_preflight=digest(original_receipt),
               actual_slew_float32_rad_per_tick=shared.mapping.delta_limit.tolist(),
               cases=rows, elapsed_host_seconds=perf_counter()-started))
    print(out, rows[-1]["mapping_cpu_time_s"], witnesses, flush=True)


if __name__ == "__main__":
    preflight()
