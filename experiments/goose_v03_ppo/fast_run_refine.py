"""R3 run refinement with verified contact transfers and a deployable relative IMU course loop."""

from __future__ import annotations

import math

import numpy as np
import torch

from .fast_task import (
    CMD, FORBIDDEN_N, PHYSICS_DT, POLICY_DT, ROM_STRICT_RAD, SELF_STRICT_M,
    SUBSTEPS, UPPER_SLOTS, VELOCITY, FastVelocityTask, _finite, _rotate_xy, _yaw,
)
from .policy import FRAME_DIM, HISTORY

YAW_COMMAND = CMD["body_yaw_rate"]
YAW_OBS = HISTORY * FRAME_DIM + YAW_COMMAND
YAW_LIMIT = .12
TRANSFER_WINDOW = round(.080 / PHYSICS_DT)  # Existing native flight_episodes window.
LONG_SHARE = .25
LEAD_TICKS = round(5. / POLICY_DT)
RUN_TICKS = round(60. / POLICY_DT)
HOLD_TICKS = round(6. / POLICY_DT)


def imu_yaw_increment(imu):
    """One left-endpoint interval of ZYX yaw from the preceding body IMU sample."""
    ops = torch if isinstance(imu, torch.Tensor) else np
    gy, gz, wy, wz = (imu[..., i] for i in (1, 2, 4, 5))
    denominator = gy * gy + gz * gz
    valid = ops.isfinite(imu).all(-1) & (denominator >= .04)
    denominator = ops.where(valid, denominator, 1.)
    return ops.where(valid, -POLICY_DT * (gy * wy + gz * wz) / denominator, 0.), valid


def actor_yaw_request(request, estimated, reference):
    """Bounded run yaw rate including the correction, with human rate as feedforward."""
    ops = torch if isinstance(estimated, torch.Tensor) else np
    error = reference - estimated
    correction = ops.arctan2(ops.sin(error), ops.cos(error))
    return ops.clip(request + correction, -YAW_LIMIT, YAW_LIMIT)


class IMUCourseHold:
    """Command-side controller. Supply gravity/gyro from the last 50 Hz observation."""

    def __init__(self):
        self.estimated = 0.
        self.reference = 0.
        self.singular_samples = 0

    def apply(self, command, previous_imu=None, *, segment_start=False):
        command = np.asarray(command, dtype=np.float32)
        filtered = command.copy()
        if previous_imu is not None:
            imu = np.asarray(previous_imu, dtype=np.float64)
            if imu.shape != (6,):
                raise ValueError("Previous IMU must be the three gravity and three body gyro channels")
            increment, valid = imu_yaw_increment(imu)
            self.singular_samples += not bool(valid)
            self.estimated += float(increment)
        if segment_start:
            self.estimated = self.reference = 0.
        user_yaw = float(command[YAW_COMMAND])
        if command[CMD["velocity"]] > .5:
            filtered[YAW_COMMAND] = actor_yaw_request(user_yaw, self.estimated, self.reference)
        self.reference += POLICY_DT * user_yaw
        return filtered


def _smoothstep(value):
    value = value.clamp(0., 1.)
    return value.square() * (3. - 2. * value)


class AlternatingFlight:
    """Chronological native contact proof, with true policy-boundary COM endpoints.

    A new exclusive support consumes the preceding departure, including a
    same-side landing. Multiple clear fragments in the transfer remain one
    event. The 80 ms link window and 0.5 N threshold match the CPU scorer.
    """

    def __init__(self, n, device):
        self.support = torch.full((n,), -1, device=device, dtype=torch.long)
        self.since_support = torch.full_like(self.support, TRANSFER_WINDOW + 1)
        self.since_air = torch.full_like(self.support, TRANSFER_WINDOW + 1)
        self.support_com = torch.zeros((n, 2), device=device)

    @property
    def buffers(self):
        return {key: getattr(self, key) for key in ("support", "since_support", "since_air", "support_com")}

    def reset(self, indices):
        self.support[indices] = -1
        self.since_support[indices] = self.since_air[indices] = TRANSFER_WINDOW + 1
        self.support_com[indices] = 0.

    def update(self, force, clearance, eligible, prior_com, current_com, heading, requested_speed):
        n = force.shape[0]
        events = torch.zeros(n, device=force.device, dtype=torch.long)
        displacement_weight = torch.zeros(n, device=force.device, dtype=force.dtype)
        forward = torch.stack((heading.cos(), heading.sin()), dim=1)
        loaded = force > FORBIDDEN_N
        air = ~loaded.any(2) & (clearance > 0.).all(2)
        single = loaded.sum(2) == 1
        side = loaded[:, :, 1].long()
        for i in range(SUBSTEPS):
            valid = eligible[:, i]
            exclusive = single[:, i] & valid
            # All anchors and displacements use measured COM boundaries.
            fresh = ((self.since_air < TRANSFER_WINDOW) & (self.support != side[:, i])
                     & (self.support >= 0) & exclusive)
            travel = ((current_com - self.support_com) * forward).sum(1).clamp_min(0.)
            # At speed, a full policy interval earns full displacement weight.
            weight = (travel / (POLICY_DT * requested_speed.clamp_min(.10))).clamp_max(1.)
            displacement_weight += torch.where(fresh, weight, 0.)
            events += fresh
            # First airborne sample must be near the originating exclusive
            # support. Subsequent fragments refresh the same pending transfer.
            airborne = air[:, i] & valid
            linked_air = airborne & ((self.since_support < TRANSFER_WINDOW)
                                     | (self.since_air < TRANSFER_WINDOW))
            self.support.copy_(torch.where(exclusive, side[:, i], torch.where(valid, self.support, -1)))
            self.support_com.copy_(torch.where(exclusive[:, None], prior_com, self.support_com))
            self.since_support.copy_(torch.where(
                exclusive, 0, torch.where(valid, (self.since_support + 1).clamp_max(TRANSFER_WINDOW + 1),
                                         TRANSFER_WINDOW + 1)))
            self.since_air.copy_(torch.where(
                linked_air, 0, torch.where(valid & ~exclusive,
                                          (self.since_air + 1).clamp_max(TRANSFER_WINDOW + 1),
                                          TRANSFER_WINDOW + 1)))
        return events, displacement_weight


class RefinedRunTask(FastVelocityTask):
    """Run PPO on the identical native plant and actor ABI, with an IMU-only command adapter."""

    refine_fields = ("imu_estimated", "imu_reference", "long_stage", "long_samples", "stop_anchor")

    def __init__(self, world, skill="run", seed=17):
        if skill != "run":
            raise ValueError("Run refinement requires the run skill")
        n, dev = world.num_envs, world.device
        self.refinement_progress = 0.
        self.imu_estimated = torch.zeros(n, device=dev)
        self.imu_reference = torch.zeros_like(self.imu_estimated)
        self.long_stage = torch.zeros(n, device=dev, dtype=torch.long)
        self.long_samples = torch.zeros(2, device=dev, dtype=torch.long)
        self.stop_anchor = torch.zeros(n, 2, device=dev)
        self.transfer = AlternatingFlight(n, dev)
        super().__init__(world, skill=skill, seed=seed)

    def set_refinement_progress(self, fraction):
        fraction = float(fraction)
        if not 0. <= fraction <= 1.:
            raise ValueError("Run refinement progress must be in [0, 1]")
        self.refinement_progress = fraction

    def refinement_metadata(self):
        return {
            "version": "r3-run-imu-flight-v1",
            "course_controller": {"input": "prior actor gravity and body gyro, original user yaw rate",
                                  "frequency_hz": 1. / POLICY_DT, "gain_per_s": 1.,
                                  "policy_yaw_rate_limit_rad_s": YAW_LIMIT,
                                  "segment_anchor": "relative zero at each segment start"},
            "long_course": {"share_at_reset": LONG_SHARE, "prelude_s": 5., "run_s": 60.,
                            "stop_s": 6., "run_speeds_m_s": [.70, .80],
                            "mass_thermal_corners": "inherited exactly from native world"},
            "flight": {"sole_clearance_m": "strictly positive", "unloaded_force_n": FORBIDDEN_N,
                       "support_association_s": TRANSFER_WINDOW * PHYSICS_DT,
                       "reward_per_event_max": [.16, .32],
                       "speed_weight": "smoothstep between 0.20 and 0.60 m/s with command and net displacement"},
        }

    def _clear_segment(self, indices):
        self.imu_estimated[indices] = self.imu_reference[indices] = 0.
        self.stop_anchor[indices] = self.world.torso_com[indices, :2]
        self.transfer.reset(indices)

    def _sample_segments(self, indices, initial=False):
        if initial:
            self.long_stage[indices] = 0
            long = self._draw(len(indices), 1)[:, 0] < LONG_SHARE
            short, long = indices[~long], indices[long]
            if len(short):
                super()._sample_segments(short, initial=True)
            if len(long):
                self.deadline[long] = LEAD_TICKS + RUN_TICKS + HOLD_TICKS
                self._set_long_segment(long, 1)
        else:
            previous = self.long_stage[indices]
            short = indices[previous == 0]
            if len(short):
                super()._sample_segments(short, initial=False)
            start = indices[previous == 1]
            stop = indices[previous == 2]
            if len(start):
                self._set_long_segment(start, 2)
            if len(stop):
                self._set_long_segment(stop, 3)
        self._clear_segment(indices)

    def _set_long_segment(self, indices, stage):
        self.stop_from_motion[indices] = (self.motion_ticks[indices] >= 20) & (stage == 3)
        self.motion_ticks[indices] = self.settled_ticks[indices] = 0
        self.elapsed[indices] = 0
        self.long_stage[indices] = stage
        self.remaining[indices] = (LEAD_TICKS, RUN_TICKS, HOLD_TICKS)[stage - 1]
        self.desired_yaw[indices] = _finite(_yaw(self.world.qpos[indices, 3:7]))
        self.request[indices] = 0.
        self.upper_enabled[indices] = False
        self.push_force[indices] = 0.
        self.yaw_pulse_ticks[indices] = 0
        if stage == 2:
            bucket = 3 + (self._draw(len(indices), 1)[:, 0] < .5).long()
            self.bucket[indices] = bucket
            self.request[indices, 0] = self.run_speeds[bucket]
            n070 = (bucket == 3).sum()
            self.sampled[3] += n070
            self.sampled[4] += len(indices) - n070
            self.long_samples += torch.stack((n070, len(indices) - n070))
        else:
            self.bucket[indices] = 0
            self.sampled[0] += len(indices)
        if stage == 3:
            self.deadline[indices] = self.age[indices] + HOLD_TICKS

    def actor_obs(self):
        obs = super().actor_obs()
        corrected = actor_yaw_request(self.command[:, YAW_COMMAND], self.imu_estimated, self.imu_reference)
        obs[:, YAW_OBS] = torch.where(self.bucket != 0, corrected, self.command[:, YAW_COMMAND])
        return obs

    @torch.no_grad()
    def step(self, raw):
        self._previous_imu = self.history[:, -1, :6]
        self._prior_com = self.com[:, :2].clone()
        self._policy_yaw = actor_yaw_request(self.command[:, YAW_COMMAND], self.imu_estimated, self.imu_reference)
        result = super().step(raw)
        obs, terminal, reward, done, timeout, stats = result
        reward = reward + torch.where(done & ~timeout, 0., self._stop_adjustment)
        return obs, terminal, reward, done, timeout, stats

    def _contacts(self, loaded, clearance, healthy):
        # Compute contact proof before the base tracking hook, which has the
        # independent course yaw and genuine COM/gyro reward inputs available.
        eligible = ((self.world.rom_excess <= ROM_STRICT_RAD) & (self.world.forbidden <= FORBIDDEN_N)
                    & (self.world.self_pen >= SELF_STRICT_M) & (self.world.substep_overflow == 0)
                    & (healthy & (self.bucket != 0))[:, None])
        force = _finite(self.world.foot_load)
        self._flight_events, self._flight_distance_weight = self.transfer.update(
            force, clearance, eligible, self._prior_com, _finite(self.world.torso_com[:, :2]),
            self.desired_yaw, self.request[:, 0])
        return super()._contacts(loaded, clearance, healthy)

    def _tracking(self, goal, velocity, angular, yaw_error, slip):
        track, progress, traction, linear_error, yaw_rate_error = super()._tracking(
            goal, velocity, angular, yaw_error, slip)
        increment, self._imu_valid = imu_yaw_increment(self._previous_imu)
        self.imu_estimated.add_(increment)
        self.imu_reference.add_(POLICY_DT * goal[:, 2])

        command_speed = goal[:, 0]
        # Give the uphill side of the .70/.80 speed objective useful slope
        # even when the mature Gaussian tracking term is already near zero.
        align = (-yaw_error.square() / .35**2).exp()
        relative_speed = (traction / command_speed.clamp_min(.40)).clamp(-1., 1.)
        track += 2. * relative_speed * align * (command_speed > .01)
        true_forward = _rotate_xy(self.instant_velocity[:, :2], -self.desired_yaw)[:, 0]
        speed_weight = _smoothstep((torch.minimum(velocity[:, 0], true_forward) - .20) / .40)
        request_weight = _smoothstep((command_speed - .40) / .30)
        self._flight_credit = ((.16 + .16 * self.refinement_progress) * speed_weight
                               * request_weight * align * self._flight_distance_weight)
        # Remove only the baseline per-airborne-sample term. Credit for a
        # transfer now arrives on opposite support, after checking its safe prefix.
        old_air = ((_finite(self.world.foot_load) <= FORBIDDEN_N)
                   & (_finite(self.world.clearance) > 0.)).all(2).float().mean(1)
        old_run_speed = (velocity[:, 0] >= .55) & (command_speed >= .55)
        up = _finite(self.world.torso_rot[:, 2, 2]).clamp(0., 1.)
        track += self._flight_credit / POLICY_DT - .95 * old_air * old_run_speed * progress * up

        idle = self.bucket == 0
        stop_time = round(1. / POLICY_DT)
        position = _finite(self.world.torso_com[:, :2])
        self.stop_anchor.copy_(torch.where((idle & (self.elapsed == stop_time))[:, None],
                                           position, self.stop_anchor))
        speed = self.instant_velocity[:, :2].norm(dim=1)
        drift = (position - self.stop_anchor).norm(dim=1)
        held = self.stop_from_motion & (self.elapsed >= stop_time)
        brake = (4. + 3.5 * self.stop_from_motion) * speed.clamp_max(.80)
        self._stop_adjustment = (-POLICY_DT * idle
                                 * (brake + .6 * angular[:, 2].abs().clamp_max(1.)
                                    + .8 * held * (drift / .05).clamp_max(2.)))
        return track, progress, traction, linear_error, yaw_rate_error

    def _stats(self, reward, healthy, active, *args):
        reward = reward + torch.where(healthy, self._stop_adjustment, 0.)
        stats = super()._stats(reward, healthy, active, *args)
        stats.update(
            strict_alternating_flight_events=self._flight_events.sum(),
            rewarded_alternating_flight_events=(self._flight_credit > 0.).sum(),
            alternating_flight_credit_sum=self._flight_credit.sum(),
            stop_refinement_cost_sum=-torch.where(healthy, self._stop_adjustment, 0.).sum(),
            imu_singular_ticks=(~self._imu_valid).sum(),
            imu_yaw_abs_sum_rad_s=torch.where(active, self._policy_yaw.abs(), 0.).sum(),
            imu_saturated_ticks=(active & (self._policy_yaw.abs() >= YAW_LIMIT - 1.e-6)).sum(),
            long_motion_ticks=(self.long_stage == 2).sum(),
            long_stop_ticks=(self.long_stage == 3).sum(),
            long_vx070_sampled=self.long_samples[0].clone(),
            long_vx080_sampled=self.long_samples[1].clone(),
            long_run_completions=(healthy & (self.long_stage == 2) & (self.remaining == 0)).sum(),
            long_stop_completions=(healthy & (self.long_stage == 3) & (self.remaining == 0)).sum(),
        )
        self.long_samples.zero_()
        return stats

    def snapshot(self):
        return {**super().snapshot(), "refinement": {
            "version": self.refinement_metadata()["version"], "progress": self.refinement_progress,
            "task": {key: getattr(self, key).clone() for key in self.refine_fields},
            "transfer": {key: value.clone() for key, value in self.transfer.buffers.items()},
        }}

    def restore(self, state):
        resume = state.get("refinement")
        fields = {key: getattr(self, key) for key in self.refine_fields}
        if resume is not None:
            if resume["version"] != self.refinement_metadata()["version"]:
                raise ValueError("Different run refinement algorithm")
            buffers = {**fields, **self.transfer.buffers}
            values = {**resume["task"], **resume["transfer"]}
            if values.keys() != buffers.keys() or any(
                (value.shape, value.dtype) != (buffers[key].shape, buffers[key].dtype)
                for key, value in values.items()
            ):
                raise ValueError("Invalid run refinement snapshot fields")
        super().restore(state)
        if resume is None:
            self.long_stage.zero_()
            self.long_samples.zero_()
            self._clear_segment(torch.arange(self.world.num_envs, device=self.dev))
            self.set_refinement_progress(0.)
        else:
            self.set_refinement_progress(resume["progress"])
            for key, value in values.items():
                buffers[key].copy_(value)


def cpu_attempt(actor, case, speed, phase, mode, out, *, stand_s=5., run_s=60., stop_s=4.):
    """Paired native CPU replay. The IMU command path reads only prior actor history."""
    from .evaluate import flight_episodes, score_run, score_safety, score_stop
    from .gait_landing_recovery import first_safety_fault
    from .gait_rhythm import terrain_starts
    from .plant import NativeWorld, digest, write_json, write_npz
    from .policy import COMMAND_DIM
    from .terrain import load_terrain_model
    from .v02_method_eval import PoseTrace
    from .v02_run_eval import Runtime, metrics

    mass, temperature = case.split("_")
    hot = temperature == "hot"
    model = load_terrain_model(mass, "flat")
    world = NativeWorld(mass, hot, model=model)
    qpos = world.spec.stand.copy()
    qpos[:3] += terrain_starts([(mass, hot, "flat")])[0]
    world.reset(qpos=qpos, qvel=np.zeros(model.nv))
    runtime = Runtime(world, actor, None, phase)
    hold = IMUCourseHold() if mode == "imu" else None
    trace = PoseTrace(world)
    nstand, nrun, nstop = (round(duration / POLICY_DT) for duration in (stand_s, run_s, stop_s))
    start, end = stand_s, stand_s + run_s
    error = None
    human, policy, targets, estimated, desired, clocks = [], [], [], [], [], []

    for tick in range(nstand + nrun + nstop):
        moving = nstand <= tick < nstand + nrun
        command = np.zeros(COMMAND_DIM, dtype=np.float32)
        command[CMD["velocity"] if moving else CMD["stand"]] = 1.
        if moving:
            command[CMD["body_vx"]] = speed
        previous_imu = None if runtime.history is None else runtime.history[-1, :6]
        applied = (hold.apply(command, previous_imu, segment_start=tick in (nstand, nstand + nrun))
                   if hold else command)
        try:
            target, _, clock = runtime.action("run", applied)
            world.step(target, observer=trace)
            runtime.advance("run")
        except (AssertionError, RuntimeError, ValueError, FloatingPointError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        human.append(command)
        policy.append(applied)
        targets.append(target)
        clocks.append(clock)
        if hold:
            estimated.append(hold.estimated)
            desired.append(hold.reference)

    folder = out / f"{case}_vx{round(100 * speed):03d}_p{phase:.4f}_{mode}"
    folder.mkdir(parents=True, exist_ok=False)
    report = {
        "scope": "one native CPU start per listed corner and phase",
        "case": case, "speed_request_m_s": speed, "mode": mode, "initial_phase_rad": phase,
        "actor_sha256": digest(actor), "initial_qpos": qpos.tolist(),
        "controller": {"enabled": hold is not None, "kp_per_s": 1., "limit_rad_s": YAW_LIMIT,
                       "input": "previous actor gravity/body gyro only",
                       "singular_samples": hold.singular_samples if hold else None},
        "stand_s": stand_s, "run_s": run_s, "stop_s": stop_s, "runtime_error": error,
    }
    if not trace.rows:
        write_json(folder / "report.json", report)
        return report

    arrays = trace.arrays()
    fields = dict(user_commands=np.asarray(human), policy_commands=np.asarray(policy),
                  targets=np.asarray(targets), phase_rad=np.asarray(clocks),
                  estimated_relative_yaw=np.asarray(estimated), user_reference_yaw=np.asarray(desired))
    write_npz(folder / "trace.npz", **arrays, **fields)
    time = arrays["time"]
    fault = first_safety_fault(trace, world.spec)
    upright = 1. - 2. * np.square(arrays["pre_qpos"][:, 4:6]).sum(axis=1)
    fall = np.flatnonzero((upright < .65) | (arrays["com"][:, 2] < .18))
    first_fall = float(time[fall[0]] + PHYSICS_DT) if len(fall) else None
    first_fault = float(fault["solved_time_s"]) if fault else None
    unsafe = min((t for t in (first_fall, first_fault) if t is not None), default=math.inf)
    safe_count = int(np.searchsorted(time + PHYSICS_DT, unsafe - 1.e-9))
    safe = {key: value[:safe_count] for key, value in arrays.items()}
    safe_time = safe_count * PHYSICS_DT
    full_run = run_s >= 60. and safe_time >= end - 1.e-8
    course = metrics(safe, start, run_s, safe_count) if safe_time > start else {}
    flight = flight_episodes(safe, start + 2., min(start + 8., end)) if safe_count else []
    windows = flight_episodes(safe, start + 2., end) if safe_count else []
    native_run = (score_run(safe, speed=speed, min_duration=60., onset=start) if full_run
                  else {"pass": False, "reason": "complete physical 60-second run required"})
    stop = score_stop(safe, end) if safe_time >= end + 4. - 1.e-8 else {
        "pass": False, "reason": "complete safe four-second stop required"}
    report.update(
        trace_sha256=digest(folder / "trace.npz"), first_safety_fault=fault, first_fall_s=first_fall,
        safety=score_safety(trace, world.spec), safe_prefix_s=safe_time,
        fixed_course=course,
        fixed_direction_pass=bool(full_run and not course.get("heading_ever_reversed", True)),
        fixed_speed_pass=bool(full_run and native_run.get("speed_m_s", -math.inf) >= speed),
        first_2_to_8s_alternating_flights=flight,
        sustained_flight_events=len(windows),
        flight_pass=bool(run_s >= 8. and safe_time >= start + 8. - 1.e-8 and len(flight) >= 3),
        official_speed_and_flight=native_run,
        stop=stop,
        full_program_complete=bool(len(targets) == nstand + nrun + nstop and error is None),
    )
    write_json(folder / "report.json", report)
    return report


def main():
    import argparse
    import os
    from pathlib import Path

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    from .plant import write_json

    cases = ("light_cold", "light_hot", "heavy_cold", "heavy_hot")
    parser = argparse.ArgumentParser(description=cpu_attempt.__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    parser.add_argument("--mode", choices=("raw", "imu", "both"), default="both")
    parser.add_argument("--speed", nargs="+", type=float, default=(.70, .80))
    parser.add_argument("--phase", nargs="+", type=float, default=(0.,))
    parser.add_argument("--stand-seconds", type=float, default=5.)
    parser.add_argument("--run-seconds", type=float, default=60.)
    parser.add_argument("--stop-seconds", type=float, default=4.)
    args = parser.parse_args()
    durations = (args.stand_seconds, args.run_seconds, args.stop_seconds)
    if any(not math.isfinite(t) or t <= 0. or abs(t / POLICY_DT - round(t / POLICY_DT)) > 1.e-8
           for t in durations) or args.stop_seconds < 4.:
        parser.error("Durations must be positive multiples of 20 ms, with at least four seconds to stop")
    if (any(not .40 <= speed <= 1. for speed in args.speed)
        or len(set(round(100 * v) for v in args.speed)) != len(args.speed)):
        parser.error("Supply distinct speeds in [.40, 1.00] m/s")
    if (any(not math.isfinite(phase) or not 0. <= phase < math.tau for phase in args.phase)
        or len(set(round(p, 4) for p in args.phase)) != len(args.phase)):
        parser.error("Supply distinct initial phases in [0, 2π) radians")
    args.out.mkdir(parents=True, exist_ok=False)
    modes = ("raw", "imu") if args.mode == "both" else (args.mode,)
    rows = []
    for case in dict.fromkeys(args.cases):
        for speed in args.speed:
            for phase in args.phase:
                for mode in modes:
                    row = cpu_attempt(args.actor, case, speed, phase, mode, args.out,
                                      stand_s=args.stand_seconds, run_s=args.run_seconds,
                                      stop_s=args.stop_seconds)
                    rows.append(row)
                    print(case, speed, phase, mode, "safe_s", row.get("safe_prefix_s"),
                          "course_m_s", row.get("fixed_course", {}).get("fixed_course_speed_m_s"),
                          "flight", row.get("flight_pass"), "stop", row.get("stop", {}).get("pass"),
                          flush=True)
    write_json(args.out / "summary.json", {"scope": "paired native CPU development evidence", "rows": rows})


if __name__ == "__main__":
    main()
