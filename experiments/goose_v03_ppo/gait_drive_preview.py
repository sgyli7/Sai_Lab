"""Preview official R3 joint torque before the next actual 5 ms solve."""

import json
from time import perf_counter

import mujoco as mj
import numpy as np

from .gait_teacher_action import TeacherActionMap
from .plant import NativeWorld, OUTPUT, POLICY_DT, SUBSTEPS, digest, make_drive, write_json
from .policy import N_JOINTS


class DrivePreview:
    """Read the caller's native world, and run only its official send step on a shadow."""

    def __init__(self, world):
        self.world = world
        self.data = mj.MjData(world.model)
        self._drive = make_drive(world.mass, world.model, world.hot)
        self._state = None
        self._step = None

    def _capture(self):
        live = self.world.data
        state = self.world.drive.checkpoint_state()
        if (self._step != self.world.steps or state != self._state
                or live.time != self.data.time
                or not np.array_equal(live.qpos, self.data.qpos)
                or not np.array_equal(live.qvel, self.data.qvel)):
            mj.mj_copyData(self.data, self.world.model, live)
            self._state = state
            self._step = self.world.steps

    @staticmethod
    def _action(value, label):
        if hasattr(value, "detach"):
            value = value.detach().numpy()
        array = np.asarray(value, dtype=np.float64)
        if array.shape not in ((N_JOINTS,), (1, N_JOINTS)) or not np.isfinite(array).all():
            raise ValueError(f"{label} must be one finite 18-axis action")
        return array.reshape(N_JOINTS)

    def _preview(self, absolute_targets):
        target = self._action(absolute_targets, "absolute_targets")
        lo, hi = self.world.spec.command_ranges.T
        if np.any(target < lo - 1.e-7) or np.any(target > hi + 1.e-7):
            raise ValueError("Absolute target exceeds the native command limits")
        shadow = self._drive
        shadow.restore_checkpoint_state(self._state)
        try:
            shadow.apply(self.data, target)
            capacity = np.minimum(shadow._pending["available_peak"], shadow.sent_thermal_cap)
            return self.data.ctrl.astype(np.float64, copy=True), capacity.copy()
        finally:
            # Preview ends before a solve, so there is no readback to observe.
            # Discard only the shadow send receipt, then restore its supply state.
            shadow._pending = None
            shadow.restore_checkpoint_state(self._state)

    def torque(self, absolute_targets):
        """Return the float64 18-axis native sent torque, in N·m."""
        self._capture()
        return self._preview(absolute_targets)[0]

    def linearize_raw(self, action_mapper, previous, raw, span=.18):
        """Return absolute targets, torque, raw-action Jacobian, peak and units."""
        if not np.isfinite(span) or span <= 0.:
            raise ValueError("Raw finite-difference span must be positive and finite")
        self._capture()
        x = self._action(raw, "raw action").astype(np.float32)
        if np.any(np.abs(x) > 1.):
            raise ValueError("Raw action must be in the normalized [-1,1] interval")
        target = action_mapper.raw_to_target(x, previous)
        tau, peak = self._preview(target)
        slope = np.empty((N_JOINTS, N_JOINTS), dtype=np.float64)
        for i in range(N_JOINTS):
            plus, minus = x.copy(), x.copy()
            plus[i] = min(1., x[i] + span)
            minus[i] = max(-1., x[i] - span)
            # Clamping can make head/quiet-beak or saturated target slopes zero.
            width = float(plus[i]) - float(minus[i])
            if width == 0.:
                raise ValueError("Raw finite-difference span is unrepresentable in float32")
            u_plus = action_mapper.raw_to_target(plus, previous)
            u_minus = action_mapper.raw_to_target(minus, previous)
            high, _ = self._preview(u_plus)
            low, _ = self._preview(u_minus)
            slope[:, i] = (high - low) / width
        units = {"target": "rad", "sent_torque": "N*m", "torque_jacobian": "N*m per normalized raw unit",
                 "available_peak": "N*m before coupled supply limits, including thermal cap"}
        return target, tau, slope, peak, units


def preflight():
    start = perf_counter()
    source = OUTPUT / "gait_orbit_round3/low_sway_native/narrow149_ff/entry_01_preview/native.npz"
    with np.load(source) as old:
        commands = old["targets"]
        qraw = old["qpos"]
        vraw = old["qvel"]
    world = NativeWorld()
    map_ = TeacherActionMap(world.spec)
    out = OUTPUT / "gait_whole_body_20261202/sol_drive_preview.json"
    qvel_ankle = world.spec.qvel_adr[[10, 11, 16, 17]]
    high_rate = int(np.argmax(np.abs(vraw[SUBSTEPS-1:-SUBSTEPS:SUBSTEPS, qvel_ankle]).max(axis=1)))+1
    trials = (("neutral", 0, False, False),
              ("standing_settled", 60, False, False),
              ("standing_hot", 60, True, False),
              ("ankle_high_velocity", high_rate, False, False),
              ("ankle_high_velocity_hot", high_rate, True, False),
              ("saturated_at_rest", 60, False, True),
              ("saturated_high_ankle_velocity", high_rate, False, True))
    outcomes = []
    for name, tick, hot, saturate in trials:
        w = NativeWorld("light", hot)
        for target in commands[:tick]:
            w.step(target)
        if tick and (not np.array_equal(w.data.qpos, qraw[tick*SUBSTEPS-1])
                     or not np.array_equal(w.data.qvel, vraw[tick*SUBSTEPS-1])):
            raise RuntimeError(f"Measured prefix did not reproduce for {name}")
        state = w.snapshot()
        ctrl_before = w.data.ctrl.copy()
        actual_before = w.data.actuator_force.copy()
        qvel = w.data.qvel[qvel_ankle].copy()
        target = commands[tick].copy()
        if saturate:
            target = w.spec.command_ranges[
                np.arange(N_JOINTS), np.arange(N_JOINTS) % 2].copy()
            target[5] = 0.
        prior = commands[tick-1] if tick else w.spec.neutral
        raw = map_.reference_to_raw(target, prior)
        p = DrivePreview(w)
        begin = perf_counter()
        sent = p.torque(target)
        requested, tau, derivative, peak, units = p.linearize_raw(map_, prior, raw)
        seconds = perf_counter()-begin
        repeat = p.torque(target)
        final_shadow_state = p._drive.checkpoint_state()
        unaffected = w.snapshot()
        live_exact = (np.array_equal(state["integration"], unaffected["integration"])
                      and state["drive"] == unaffected["drive"] and state["steps"] == unaffected["steps"]
                      and np.array_equal(ctrl_before, w.data.ctrl)
                      and np.array_equal(actual_before, w.data.actuator_force))
        if not (live_exact and state["drive"] == final_shadow_state and np.array_equal(repeat, sent)):
            raise RuntimeError("Preview did not leave supply state untouched")
        checks = []
        for command, predicted in ((target, sent), (requested, tau)):
            w.restore(state)
            delivered = []
            def read_actual(plant, before, record):
                if not delivered:
                    delivered.append((plant.data.ctrl.copy(), plant.data.actuator_force.copy(), record))
            w.step(command, read_actual)
            ctrl, receiver, record = delivered[0]
            exact = bool(np.array_equal(predicted, ctrl) and np.array_equal(predicted, receiver))
            if not exact:
                raise RuntimeError(f"Unexpected first original drive result for {name}")
            checks.append(dict(sent_torque_and_ctrl_exact=exact, measured_available_peak_nm=record["available_peak"].tolist(),
                               peak_abs_delivered_nm=float(np.abs(receiver).max()),
                               peak_abs_pd_request_nm=float(np.abs(record["requested_joint_torque"]).max()),
                               clipped_axes=int(np.count_nonzero(
                                   np.abs(record["requested_joint_torque"]) - np.abs(receiver) > 1.e-5))))
        outcomes.append(dict(case=name, original_source_tick=tick, hot=hot, extreme_legal_target=saturate,
                             measured_ankle_speed_rad_s=qvel.tolist(), live_exact=live_exact,
                             shadow_supply_checkpoint_exact=True, exact_nominal_first_solve=checks[0],
                             exact_linearization_nominal_first_solve=checks[1],
                             max_abs_raw_jacobian=float(np.abs(derivative).max()),
                             raw_quiet_beak_column_exact_zero=bool((derivative[:,5] == 0.).all()),
                             available_peak_nm=peak.tolist(), cpu_time_s=seconds))
    write_json(out,dict(source_sha=digest(source),cases=outcomes,units=units,
        control_period_s=POLICY_DT, comparison_solve_s=.005, elapsed_host_seconds=perf_counter()-start))
    print(out, [(r["case"], round(r["cpu_time_s"], 4)) for r in outcomes], flush=True)


if __name__ == "__main__":
    preflight()
