"""R3 velocity curricula over four official drive and contact solves per policy tick."""

import math

import torch
from tensordict import TensorDict

from .direct_locomotion import CMD, DirectTargets, preserve_footprint, resting_center
from .plant import PHYSICS_DT, POLICY_DT, SUBSTEPS, contract, drive_library
from .policy import COMMAND_DIM, FRAME_DIM, HISTORY, observation, student_frame
from .qualification import UPPER, UPPER_AMPLITUDE
from .v02_velocity_baseline import PhaseTargets

WALK_BUCKETS = ("idle", "turn", "forward_backward", "strafe", "combo")
WALK_DIRECTIONS = ("idle", "turn_left", "turn_right", "forward020", "forward040",
                   "backward020", "backward040", "strafe_left", "strafe_right",
                   "arc_left", "arc_right")
RUN_BUCKETS = ("idle", "vx040", "vx055", "vx070", "vx080", "vx085", "vx090", "vx100")
RUN_SPEEDS = (0., .40, .55, .70, .80, .85, .90, 1.)
VELOCITY = slice(CMD["body_vx"], CMD["body_yaw_rate"] + 1)
UPPER_SLOTS = slice(CMD["neck_yaw"], CMD["beak"] + 1)
STOP_HOLD_TICKS = round(4. / POLICY_DT)
ROM_STRICT_RAD = .001
ROM_FAILURE_RAD = .012
FORBIDDEN_N = .5
SELF_STRICT_M = -1.e-6
SELF_FAILURE_M = -.002
EMA_ALPHA = -math.expm1(-POLICY_DT / .20)


def _yaw(quat):
    w, x, y, z = quat.unbind(1)
    return torch.atan2(2. * (w * z + x * y), 1. - 2. * (y.square() + z.square()))


def _rotate_xy(vector, angle):
    c, s = angle.cos(), angle.sin()
    x, y = vector.unbind(1)
    return torch.stack((c * x - s * y, s * x + c * y), dim=1)


def _finite(value):
    return value.nan_to_num(nan=0., posinf=0., neginf=0.)


def _walk_commands(draw, progress):
    """Sample exclusive moving buckets and exact course commands as anchor points."""
    u = draw[:, 0]
    turn_end = .16 + .04 * progress
    straight_end = .54 - .05 * progress
    side_end = .74 - .04 * progress
    bucket = 1 + (u >= turn_end).long() + (u >= straight_end).long() + (u >= side_end).long()
    side = torch.where(draw[:, 1] < .5, -1., 1.)
    turn = side * torch.where(draw[:, 2] < .66, .60, .25 + .35 * draw[:, 3])
    backward = draw[:, 4] < .35
    high = draw[:, 2] < .52
    speed = torch.where(high, .40, .20)
    backward_speed = torch.where(high & (draw[:, 3] < progress * .55), -.40, -.20)
    linear = torch.where(backward, backward_speed, speed)
    lateral = side * torch.where(draw[:, 2] < .72, .20, .08 + .12 * draw[:, 3])
    # Most mixed commands are exact course arcs, with occasional reverse and
    # lateral mixes to distinguish the three independent command channels.
    combo_x = torch.where(draw[:, 4] < .12, -.20, torch.where(draw[:, 4] < .30, .20, .40))
    combo_y = torch.where(draw[:, 5] < .22, .12 * (2. * draw[:, 6] - 1.), 0.)
    combo = bucket == 4
    return torch.stack((linear * (bucket == 2) + combo_x * combo,
                        lateral * (bucket == 3) + combo_y * combo,
                        turn * ((bucket == 1) | combo)), dim=1), bucket


def _run_commands(draw, progress, speed_cap, speeds):
    # Interpolate distributions instead of replacing every slower template at
    # a boundary. The .80 template joins only after .70 has substantial exposure.
    fractions = (0., .25, .50, .75, 1.)
    weights = ((.80, .20, 0., 0.), (.40, .55, .05, 0.), (.22, .43, .35, 0.),
               (.14, .24, .50, .12), (.12, .19, .45, .24))
    stage = min(int(progress * 4), 3)
    blend = (progress - fractions[stage]) * 4.
    law = [a + blend * (b - a) for a, b in zip(weights[stage], weights[stage + 1], strict=True)]
    faster = [speed for speed in RUN_SPEEDS[5:] if speed <= speed_cap]
    extra = .40 * law[3] if faster else 0.
    law[3] -= extra
    law.extend([extra / len(faster)] * len(faster) if faster else [])
    cdf = draw.new_tensor(law).cumsum(0)
    bucket = 1 + (draw[:, :1] >= cdf[:-1]).sum(1)
    yaw = torch.where(draw[:, 1] < .5, -.12, .12)
    yaw = torch.where(draw[:, 2] < .22 + .16 * progress, yaw, 0.)
    return torch.stack((speeds[bucket], torch.zeros_like(yaw), yaw), dim=1), bucket


class FastVelocityTask:
    """Vectorized native task; the actor ABI is unchanged from the R3 walk export."""

    fields = (
        "age", "deadline", "remaining", "elapsed", "bucket", "request", "command",
        "history", "last_target", "phase", "desired_yaw", "com", "instant_velocity",
        "filtered_velocity", "air_ticks", "stance_ticks", "landing_side", "motion_ticks",
        "stop_from_motion", "settled_ticks", "upper_phase", "upper_enabled", "upper_scale",
        "push_start", "push_force", "yaw_pulse_ticks", "sampled", "directions_sampled",
    )

    def __init__(self, world, skill="walk", seed=17):
        if skill not in ("walk", "run"):
            raise ValueError("Expected the walk or run velocity task")
        self.world = world
        self.dev = torch.device(world.device)
        self.skill = skill
        self.buckets = WALK_BUCKETS if skill == "walk" else RUN_BUCKETS
        self.phase_hz = 1.2 if skill == "walk" else 1.5
        self.knee_bend = .30
        self.progress = 0.
        self.run_speed_cap = .80
        self.random = torch.Generator(device=self.dev).manual_seed(seed)
        spec = world.spec
        self.direct_action = DirectTargets(spec, action_gain=.55, knee_bend=self.knee_bend).to(self.dev)
        self.action_model = self.actions = PhaseTargets(self.direct_action).to(self.dev)
        self.stand = self._tensor(spec.stand)
        flex = resting_center(spec, self.knee_bend)
        light_stand = self._tensor(preserve_footprint(spec, "light", flex))
        heavy_stand = self._tensor(preserve_footprint(spec, "heavy", flex))
        light_mass = float(contract("light")["mass_budget"]["total_mass_kg"])
        heavy_mass = float(contract("heavy")["mass_budget"]["total_mass_kg"])
        heavy = (world.masses - heavy_mass).abs() < (world.masses - light_mass).abs()
        self.flex_stand = torch.where(heavy.reshape(-1, 1), heavy_stand, light_stand)
        self.qadr = self._tensor(spec.qpos_adr, torch.long)
        self.vadr = self._tensor(spec.qvel_adr, torch.long)
        self.weight = world.masses.reshape(-1, 1, 1) * 9.81
        self.upper_amplitude = self._tensor(UPPER_AMPLITUDE)
        self.upper_bias = self._tensor([0., 0., 0., 0., 0., -.35])
        self.run_speeds = self._tensor(RUN_SPEEDS)
        drive = drive_library("light")
        self.ankle_edge = self._tensor([drive.direct_curve(f"ankle_{axis}")[-1, 0] * (22. / 24.)
                                        for axis in ("pitch", "roll")] * 2)
        n = world.num_envs
        for field in ("age", "deadline", "remaining", "elapsed", "bucket", "landing_side",
                      "motion_ticks", "settled_ticks", "push_start", "yaw_pulse_ticks"):
            setattr(self, field, torch.zeros(n, device=self.dev, dtype=torch.long))
        for field in ("phase", "desired_yaw", "upper_scale", "push_force"):
            setattr(self, field, torch.zeros(n, device=self.dev))
        self.upper_phase = torch.zeros(n, len(UPPER), device=self.dev)
        self.stop_from_motion = torch.zeros(n, device=self.dev, dtype=torch.bool)
        self.upper_enabled = torch.zeros_like(self.stop_from_motion)
        self.request = torch.zeros(n, 3, device=self.dev)
        self.command = torch.zeros(n, COMMAND_DIM, device=self.dev)
        self.history = torch.zeros(n, HISTORY, FRAME_DIM, device=self.dev)
        self.last_target = self.direct_action.neutral.repeat(n, 1)
        self.com = torch.zeros_like(world.torso_com)
        self.instant_velocity = torch.zeros_like(self.request)
        self.filtered_velocity = torch.zeros(n, 6, device=self.dev)
        self.air_ticks = torch.zeros(n, 2, device=self.dev, dtype=torch.long)
        self.stance_ticks = torch.zeros_like(self.air_ticks)
        self.sampled = torch.zeros(len(self.buckets), device=self.dev, dtype=torch.long)
        self.directions_sampled = torch.zeros(len(WALK_DIRECTIONS), device=self.dev, dtype=torch.long)
        self.reset(torch.ones_like(self.stop_from_motion))
        self._write_command()

    def _tensor(self, value, dtype=torch.float32):
        return torch.tensor(value, device=self.dev, dtype=dtype)

    def _draw(self, count, width):
        return torch.rand(count, width, device=self.dev, generator=self.random)

    def set_progress(self, fraction):
        fraction = float(fraction)
        if not 0. <= fraction <= 1.:
            raise ValueError("Curriculum progress must be in [0, 1]")
        self.progress = fraction

    def set_run_speed_cap(self, speed):
        speed = float(speed)
        if self.skill != "run" or not .80 <= speed <= 1.:
            raise ValueError("Run speed cap must be in [.80, 1.0] m/s on the run task")
        self.run_speed_cap = speed

    def _frame(self):
        world = self.world
        encoded = self.direct_action.position.encode(self.last_target)
        return student_frame(world.qpos, world.qvel, encoded, self.qadr, self.vadr,
                             self.direct_action.neutral)

    def _sample_segments(self, indices, initial=False):
        draw = self._draw(len(indices), 21)
        p = self.progress
        if self.skill == "walk":
            request, bucket = _walk_commands(draw, p)
            idle_exposure = .12 + .13 * p
            upper_fraction = .12 + .20 * p
            pulse_amplitude = .025 + .075 * p
        else:
            request, bucket = _run_commands(draw, p, self.run_speed_cap, self.run_speeds)
            idle_exposure = .14 + .06 * p
            upper_fraction = .06 + .12 * p
            pulse_amplitude = .015 + .045 * p

        # Moving segments average 5.8 s and idle segments 5.9 s. The conditional
        # Bernoulli balances long-run zero-command occupancy, including warm-in.
        after_move = self.bucket[indices] != 0
        idle_after_move = idle_exposure * 5.8 / ((1. - idle_exposure) * 5.9)
        idle = draw[:, 7] < (
            .04 if initial else idle_after_move * after_move
        )
        self.stop_from_motion[indices] = idle & after_move & (self.motion_ticks[indices] >= 20)
        self.motion_ticks[indices] = 0
        self.settled_ticks[indices] = 0
        bucket = torch.where(idle, 0, bucket)
        self.bucket[indices] = bucket
        self.request[indices] = torch.where(idle[:, None], 0., request)
        duration = torch.where(idle, 5.6 + .6 * draw[:, 8], 4.6 + 2.4 * draw[:, 8])
        self.remaining[indices] = (duration / POLICY_DT).round().long()
        self.elapsed[indices] = 0
        self.yaw_pulse_ticks[indices] = ((.8 + draw[:, 10] * .5) / POLICY_DT).round().long()
        self.desired_yaw[indices] = _finite(_yaw(self.world.qpos[indices, 3:7]))
        self.upper_enabled[indices] = draw[:, 9] < upper_fraction
        phase_draw = torch.where(draw[:, 13:14] < .50, draw[:, 10:11], draw[:, 14:20])
        self.upper_phase[indices] = phase_draw * math.tau
        self.upper_scale[indices] = .55 + .45 * p
        self.push_start[indices] = ((1.9 + 1.2 * draw[:, 11]) / POLICY_DT).round().long()
        push = (draw[:, 12] < .10 + .22 * p) & ~idle
        signed_push = torch.where(draw[:, 20] < .5, -1., 1.) * pulse_amplitude
        self.push_force[indices] = push * signed_push * self.weight[indices, 0, 0]
        self.sampled.add_((bucket[:, None] == torch.arange(len(self.buckets), device=self.dev)).sum(0))
        if self.skill == "walk":
            vx, vy, yaw = request.unbind(1)
            codes = torch.stack((torch.zeros_like(bucket), 1 + (yaw < 0).long(),
                                 3 + (vx < 0).long() * 2 + (vx.abs() > .3).long(),
                                 7 + (vy < 0).long(), 9 + (yaw < 0).long()), dim=1)
            direction = codes.gather(1, bucket[:, None])
            self.directions_sampled += (direction == torch.arange(len(WALK_DIRECTIONS),
                                                                  device=self.dev)).sum(0)

    def _write_command(self):
        self.command[:, CMD["stand"]] = self.bucket == 0
        self.command[:, CMD["velocity"]] = self.bucket != 0
        self.command[:, VELOCITY] = self.request
        if self.skill == "run":
            # Two equally long corrective arcs cancel the net yaw request.
            tick = self.elapsed - round(1.2 / POLICY_DT)
            pulse = torch.where(tick < self.yaw_pulse_ticks, 1., -1.)
            use = (tick >= 0) & (tick < 2 * self.yaw_pulse_ticks)
            self.command[:, CMD["body_yaw_rate"]] *= pulse * use
        wave = (self.upper_phase + math.tau * self.elapsed[:, None] * (POLICY_DT / 4.)).sin()
        desired = self.upper_bias + wave * self.upper_amplitude
        self.command[:, UPPER_SLOTS] = desired * (self.upper_scale * self.upper_enabled)[:, None]

    def reset(self, mask):
        indices = mask.nonzero().flatten()
        if not len(indices):
            return
        draw = self._draw(len(indices), 7)
        world = self.world
        flex = draw[:, 0] < .5
        pose = torch.where(flex[:, None], self.flex_stand[indices], self.stand)
        roll, pitch, yaw = ((draw[:, [1, 2, 3]] - .5) * draw.new_tensor([.012, .012, .16])).T
        sr, sp, sy = (roll * .5).sin(), (pitch * .5).sin(), (yaw * .5).sin()
        cr, cp, cy = (roll * .5).cos(), (pitch * .5).cos(), (yaw * .5).cos()
        pose[:, 3:7] = torch.stack((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy), dim=1)
        pose[:, 2] += .001 * draw[:, 4]
        qpos = world.qpos.clone()
        qpos[indices] = pose
        qvel = torch.where(mask[:, None], 0., world.qvel)
        world.reset(mask, qpos, qvel)
        self.last_target[indices] = torch.where(flex[:, None], self.direct_action.center,
                                                self.direct_action.neutral)
        self.age[indices] = 0
        self.deadline[indices] = ((22. + 6. * draw[:, 5]) / POLICY_DT).round().long()
        self.bucket[indices] = 0
        self.phase[indices] = math.tau * draw[:, 6]
        self.com[indices] = world.torso_com[indices]
        self.instant_velocity[indices] = self.filtered_velocity[indices] = 0.
        self.air_ticks[indices] = self.stance_ticks[indices] = 0
        self.landing_side[indices] = -1
        self._sample_segments(indices, initial=True)
        self.history[indices] = self._frame()[indices, None]

    def actor_obs(self):
        phase = torch.stack((self.phase.sin(), self.phase.cos()), dim=1)
        return _finite(torch.cat((observation(self.history, self.command), phase), dim=1))

    def observe(self):
        world = self.world
        feet = (world.foot_pos - world.torso_com[:, None]).flatten(1)
        privileged = torch.cat((world.torso_com[:, 2:3], self.instant_velocity, self.filtered_velocity,
                                feet, world.foot_load[:, -1] / self.weight[:, 0],
                                world.clearance[:, -1], world.thermal), dim=1)
        return TensorDict({"actor": self.actor_obs(), "privileged": _finite(privileged)},
                          batch_size=[world.num_envs])

    def _contacts(self, loaded, clearance, healthy):
        air = ~loaded & (clearance > .002)
        landings = torch.zeros_like(self.air_ticks)
        alternate = torch.zeros_like(self.age)
        for solve in range(SUBSTEPS):
            contact = loaded[:, solve]
            landed = (self.air_ticks >= 6) & contact & healthy[:, None]
            landings += landed
            for side in (0, 1):
                event = landed[:, side] & ~landed[:, 1-side]
                alternate += event & (self.landing_side == 1-side)
                self.landing_side = torch.where(event, side, self.landing_side)
            self.air_ticks = torch.where(air[:, solve], self.air_ticks + 1, 0)
            self.stance_ticks = torch.where(contact, self.stance_ticks + 1, 0)
        return air, landings, alternate

    def _tracking(self, goal, velocity, angular, yaw_error, slip):
        xy, wz = goal[:, :2], goal[:, 2]
        size = xy.norm(dim=1)
        direction = xy / size.clamp_min(.001)[:, None]
        along = (velocity * direction).sum(1)
        excess_slip = (slip - .04).clamp_min(0.)
        traction = along - torch.minimum(along.clamp_min(0.), excess_slip)
        linear_ratio = (traction / size.clamp_min(.10)).clamp(-.7, 1.)
        yaw_ratio = (angular[:, 2] * wz.sign() / wz.abs().clamp_min(.12)).clamp(-.7, 1.)
        xy_on, yaw_on = size > .01, wz.abs() > .01
        linear_std = .25 - .10 * self.progress if self.skill == "walk" else .15
        angular_std = .35 - .10 * self.progress if self.skill == "walk" else .25
        linear_error = (velocity - xy).square().sum(1)
        yaw_square = (angular[:, 2] - wz).square()
        # Subtract the zero-motion tracking score. Tracking, forward credit and
        # contact style then give no reward to a compliant stationary mover.
        linear = 5. * ((-linear_error / linear_std**2).exp() - (-size.square() / linear_std**2).exp())
        turn = 2.5 * ((-yaw_square / angular_std**2).exp() - (-wz.square() / angular_std**2).exp())
        translation_fit = (linear_ratio.clamp_min(0.) * xy_on + ~xy_on)
        turning_fit = (yaw_ratio.clamp_min(0.) * yaw_on + ~yaw_on)
        progress = torch.minimum(translation_fit, turning_fit)
        tracking = linear + turn + 2.7 * linear_ratio * xy_on + 1.65 * yaw_ratio * yaw_on
        # Fixed world direction for straight/sideways commands. Only the
        # requested yaw integrates the frame for commanded arcs and turns.
        alignment = (-yaw_error.square() / .35**2).exp()
        tracking = tracking.clamp_min(0.) * alignment + tracking.clamp_max(0.)
        tracking -= .60 * (yaw_error / .45).square().clamp_max(5.)
        return tracking, progress, traction, linear_error.sqrt(), yaw_square.sqrt()

    @torch.no_grad()
    def step(self, raw):
        world = self.world
        old_target = self.last_target
        invalid_action = ~raw.isfinite().all(1)
        target = self.action_model(_finite(raw), self.actor_obs())
        push_active = (self.elapsed >= self.push_start) & (self.elapsed < self.push_start + 5)
        push = self.push_force * push_active
        yaw = _yaw(world.qpos[:, 3:7])
        push_world = torch.stack((-yaw.sin() * push, yaw.cos() * push, torch.zeros_like(push)), dim=1)
        world.advance(target, push_world=_finite(push_world))
        self.last_target = target

        instant = (world.torso_com - self.com) / POLICY_DT
        self.com.copy_(world.torso_com)
        self.instant_velocity.copy_(_finite(instant))
        angular = world.qvel[:, 3:6]
        yaw_rate = (world.torso_rot[:, 2] * angular).sum(1)
        self.filtered_velocity.lerp_(_finite(torch.cat((instant, angular[:, :2], yaw_rate[:, None]), dim=1)),
                                     EMA_ALPHA)
        goal = self.command[:, VELOCITY]
        self.desired_yaw.add_(POLICY_DT * goal[:, 2])
        yaw_error = _finite(_yaw(world.qpos[:, 3:7]) - self.desired_yaw)
        yaw_error = torch.atan2(yaw_error.sin(), yaw_error.cos())
        velocity = _rotate_xy(self.filtered_velocity[:, :2], -self.desired_yaw)
        actual_forward = _rotate_xy(self.instant_velocity[:, :2], -self.desired_yaw)[:, 0]
        active = self.bucket != 0
        self.phase.add_(math.tau * self.phase_hz * POLICY_DT).remainder_(math.tau)

        up = world.torso_rot[:, 2, 2]
        rom = world.rom_excess.amax(1)
        forbidden = world.forbidden.amax(1)
        self_pen = world.self_pen.amin(1)
        finite = (world.qpos.isfinite().all(1) & world.qvel.isfinite().all(1) & instant.isfinite().all(1)
                  & world.torso_rot.isfinite().all((1, 2)) & world.foot_pos.isfinite().all((1, 2))
                  & world.foot_load.isfinite().all((1, 2)) & world.clearance.isfinite().all((1, 2))
                  & world.slip_speed.isfinite().all((1, 2)) & world.leg_gain.isfinite().all((1, 2))
                  & world.ankle_speed.isfinite().all((1, 2)) & world.thermal.isfinite().all(1)
                  & world.motor_bus_voltage.isfinite().all(1)
                  & rom.isfinite() & forbidden.isfinite() & self_pen.isfinite())
        overflow = world.overflow != 0
        fallen = (up < .65) | (world.torso_com[:, 2] < .18)
        failed = (world.invalid | overflow | invalid_action | ~finite | fallen | (rom > ROM_FAILURE_RAD)
                  | (forbidden > FORBIDDEN_N) | (self_pen < SELF_FAILURE_M))
        healthy = ~failed

        force = _finite(world.foot_load).clamp_min(0.)
        loaded = force > 5.
        bilateral = loaded.all(2).all(1)
        clearance = _finite(world.clearance)
        air, landings, alternate = self._contacts(loaded, clearance, healthy)
        slip = (force * _finite(world.slip_speed).clamp_min(0.)).sum((1, 2)) / force.sum((1, 2)).clamp_min(1.)
        track, progress, traction, linear_error, yaw_rate_error = self._tracking(
            goal, velocity, self.filtered_velocity[:, 3:], yaw_error, slip)
        stalled = (self.stance_ticks > round(.35 / PHYSICS_DT)).all(1)
        walking_air = ((self.air_ticks > .06 / PHYSICS_DT)
                       & (self.air_ticks < .38 / PHYSICS_DT)).float().mean(1)
        phase_swing = self.phase.sin() > 0.
        swing_match = torch.where(phase_swing[:, None], air[:, :, 1] & loaded[:, :, 0],
                                 air[:, :, 0] & loaded[:, :, 1]).float().mean(1)
        flight = ((force <= .5) & (clearance > 0.)).all(2)
        if self.skill == "walk":
            gait = .85 * swing_match + .65 * walking_air
        else:
            at_run_speed = (velocity[:, 0] >= .55) & (goal[:, 0] >= .55)
            gait = .18 * walking_air + .50 * alternate + .95 * flight.float().mean(1) * at_run_speed
        move = track + gait * progress * up.clamp(0., 1.)
        move -= .70 * stalled * (self.elapsed >= round(.4 / POLICY_DT))

        leg_rate = _finite(world.qvel.index_select(1, self.vadr[6:])).square().mean(1)
        speed = self.instant_velocity[:, :2].norm(dim=1)
        angular_speed = _finite(angular).norm(dim=1)
        quiet = (speed < .035) & (angular_speed < .10) & (leg_rate < .55**2)
        stand = (1.45 * bilateral * (-speed.square() / .035**2).exp()
                 - .40 * (~bilateral) - .20 * leg_rate.clamp_max(7.)
                 - .50 * angular_speed.square().clamp_max(3.))
        demonstrated = active & healthy & (progress > .55) & (yaw_error.abs() < .35)
        self.motion_ticks = torch.where(demonstrated, self.motion_ticks + 1, 0)
        settled = ~active & healthy & self.stop_from_motion & bilateral & quiet
        self.settled_ticks = torch.where(settled, self.settled_ticks + 1, 0)
        stop_events = self.settled_ticks == STOP_HOLD_TICKS

        leg_gain = _finite(world.leg_gain).clamp(0., 1.)
        gain_loss = 1. - leg_gain
        load_fraction = (force / self.weight).clamp(0., 1.)
        phase_demand = torch.where(active[:, None, None], .35 + .65 * load_fraction, .05)
        electric_cost = (phase_demand * gain_loss * (.35 + gain_loss)).mean((1, 2))
        ankle_ratio = _finite(world.ankle_speed).abs() / self.ankle_edge
        ankle_margin = ((ankle_ratio - .75) / .25).clamp(0., 2.)
        delta = target - old_target
        delta_cost = (delta[:, 6:] / .10).square().mean(1)
        upper_actual = world.qpos.index_select(1, self.qadr[:len(UPPER)]) - self.direct_action.neutral[:len(UPPER)]
        upper_error = (_finite(upper_actual) - self.command[:, UPPER_SLOTS]).abs()
        upper_cost = (upper_error / self.upper_amplitude).square().mean(1).clamp_max(4.)
        cost = (1.10 * (slip - .012).clamp(0., 1.) + .065 * delta_cost + .85 * electric_cost
                + .16 * ankle_margin.square().mean((1, 2)) + .45 * upper_cost * self.upper_enabled
                + 1.5 * ((rom - ROM_STRICT_RAD) / (ROM_FAILURE_RAD - ROM_STRICT_RAD)).clamp(0., 1.)
                + .90 * ((-self_pen + SELF_STRICT_M) / .00075).clamp(0., 1.))
        upright = .50 * (1. - (1. - up).clamp_min(0.) / .20).clamp(0., 1.)
        reward = torch.where(healthy, POLICY_DT * _finite(torch.where(active, move, stand) + upright - cost), -5.)

        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)
        self.age.add_(1)
        self.remaining.sub_(1)
        self.elapsed.add_(1)
        # A running episode may extend past its nominal deadline to finish the
        # complete braking-and-hold segment, with no reset inside that window.
        timeout = (self.age >= self.deadline) & healthy & (active | (self.remaining <= 0))
        done = failed | timeout
        stats = self._stats(reward, healthy, active, finite & ~invalid_action, overflow, fallen, rom,
                            forbidden, self_pen, timeout, actual_forward, traction, linear_error, yaw_rate_error,
                            yaw_error, slip, landings, alternate, flight, bilateral, quiet,
                            stop_events, gain_loss, ankle_ratio, delta, upper_error, push)
        terminal = self.observe()
        resample = ((self.remaining <= 0) & ~done).nonzero().flatten()
        if len(resample):
            self._sample_segments(resample)
        self.reset(done)
        self._write_command()
        return self.observe(), terminal, reward, done, timeout, stats

    def _stats(self, reward, healthy, active, finite, overflow, fallen, rom, forbidden, self_pen,
               timeout, actual_forward, traction, linear_error, yaw_rate_error, yaw_error, slip, landings,
               alternate, flight, bilateral, quiet, stop_events, gain_loss, ankle_ratio, delta,
               upper_error, push):
        safe_active = healthy & active
        idle = healthy & ~active
        stats = {
            "reward": reward.sum(), "unsafe_ticks": (~healthy).sum(), "timeouts": timeout.sum(),
            "nonfinite_ticks": (~finite).sum(), "overflow_ticks": overflow.sum(), "fall_ticks": fallen.sum(),
            "forbidden_ticks": (forbidden > FORBIDDEN_N).sum(),
            "strict_rom_excess_ticks": (rom > ROM_STRICT_RAD).sum(),
            "self_penetration_ticks": (self_pen < SELF_STRICT_M).sum(),
            "active_ticks": active.sum(), "safe_active_ticks": safe_active.sum(),
            "active_forward_sum_m_s": torch.where(safe_active, actual_forward, 0.).sum(),
            "active_command_progress_sum_m_s": torch.where(safe_active, traction, 0.).sum(),
            "active_error_sum_m_s": torch.where(safe_active, linear_error, 0.).sum(),
            "active_heading_error_sum_rad": torch.where(safe_active, yaw_error.abs(), 0.).sum(),
            "bilateral_stop_ticks": (idle & bilateral & quiet).sum(),
            "stop_after_motion_ticks": (idle & self.stop_from_motion).sum(),
            "stop_4s_events": stop_events.sum(),
            "flight_substeps": (flight & safe_active[:, None]).sum(),
            "left_landings": landings[:, 0].sum(), "right_landings": landings[:, 1].sum(),
            "alternate_landings": alternate.sum(),
            "load_weighted_slip_sum_m_s": slip.sum(),
            "leg_limited_solves": (gain_loss > 1.e-5).sum(),
            "leg_gain_loss_sum": gain_loss.sum(),
            "ankle_edge_solves": (ankle_ratio >= 1.).sum(),
            "push_ticks": (push != 0.).sum(),
            "upper_ticks": (healthy & self.upper_enabled).sum(),
            "rom_rad_max": _finite(rom).max(), "forbidden_n_max": _finite(forbidden).max(),
            "self_pen_m_min": _finite(self_pen).min(),
            "temperature_ratio_max": _finite(self.world.thermal).max(),
            "motor_bus_voltage_v_min": _finite(self.world.motor_bus_voltage).min(),
            "motor_bus_voltage_v_max": _finite(self.world.motor_bus_voltage).max(),
            "target_delta_rad_max": delta.abs().max(), "leg_gain_min": 1. - gain_loss.max(),
            "ankle_speed_ratio_max": ankle_ratio.max(),
        }
        for axis, name in enumerate(UPPER):
            stats[f"upper_{name}_error_squared_sum_rad2"] = torch.where(
                healthy & self.upper_enabled, upper_error[:, axis].square(), 0.).sum()
        samples = self.sampled.clone()
        buckets = self.bucket[:, None] == torch.arange(len(self.buckets), device=self.dev)
        values = torch.stack((torch.ones_like(reward), healthy, torch.where(healthy, linear_error, 0.),
                              torch.where(healthy, actual_forward, 0.),
                              torch.where(healthy, yaw_rate_error, 0.)), dim=1)
        bucket_totals = torch.matmul(buckets.float().T, values)
        for index, (name, totals) in enumerate(zip(self.buckets, bucket_totals.unbind(), strict=True)):
            prefix = f"bucket_{name}"
            ticks, good, motion_error, forward, turn_error = totals.unbind()
            stats[f"{prefix}_ticks"] = ticks
            stats[f"{prefix}_sampled"] = samples[index]
            stats[f"{prefix}_healthy_ticks"] = good
            stats[f"{prefix}_motion_error_sum_m_s"] = motion_error
            stats[f"{prefix}_forward_sum_m_s"] = forward
            stats[f"{prefix}_yaw_error_sum_rad_s"] = turn_error
        if self.skill == "walk":
            for name, count in zip(WALK_DIRECTIONS, self.directions_sampled.clone().unbind(), strict=True):
                stats[f"walk_{name}_sampled"] = count
            self.directions_sampled.zero_()
        self.sampled.zero_()
        return stats

    def snapshot(self):
        return {"world": self.world.snapshot(), "skill": self.skill, "progress": self.progress,
                "run_speed_cap": self.run_speed_cap, "rng": self.random.get_state(),
                **{key: getattr(self, key).clone() for key in self.fields}}

    def restore(self, state):
        if state["skill"] != self.skill:
            raise ValueError("Velocity task differs from the snapshot")
        for key in self.fields:
            value = state[key]
            field = getattr(self, key)
            if value.shape != field.shape or value.dtype != field.dtype:
                raise ValueError(f"Invalid velocity task state for {key}")
        self.set_progress(state["progress"])
        if self.skill == "run":
            self.set_run_speed_cap(state["run_speed_cap"])
        self.world.restore(state["world"])
        self.random.set_state(state["rng"].cpu())
        for key in self.fields:
            getattr(self, key).copy_(state[key])
