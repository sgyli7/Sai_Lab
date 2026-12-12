"""Phase-free locomotion rewards using the native 264-value observation ABI."""

import mujoco as mj
import numpy as np
import torch

from .support_progress import SupportProgress
from tensordict import TensorDict
from torch import nn

from .gait_rhythm import terrain_starts
from .incremental import PREVIOUS_TARGET
from .plant import PHYSICS_DT, POLICY_DT, SUBSTEPS, load_model
from .policy import (ActionMap, BEAK_AXIS, BEAK_COMMAND, COMMAND_DIM, COMMAND_NAMES,
                     FRAME_DIM, HISTORY, N_JOINTS, observation, student_frame)


CMD = {name: index for index, name in enumerate(COMMAND_NAMES)}
EPISODE_TICKS = round(9. / POLICY_DT)
TARGET_SCALE = (.10, .14, .14, .14, .13, .0) + (.28, .37, .46, .62, .40, .27)*2
EXPECTED_ORDER = ("neck_yaw", "neck_pitch", "neck_mid_pitch", "head_pitch", "head_roll",
                  "beak_input_rotor") + tuple(
    f"{side}_{joint}" for side in ("right", "left")
    for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
)


def resting_center(spec, knee_bend):
    if not np.isfinite(knee_bend) or knee_bend < 0.:
        raise ValueError("Expected finite, nonnegative static knee flexion")
    target = spec.neutral.copy()
    target[8:11] += knee_bend*np.array([-.5, 1., -.5])
    target[14:17] -= knee_bend*np.array([-.5, 1., -.5])
    lo, hi = spec.command_ranges.T
    if (np.any(target < lo) or np.any(target > hi)):
        raise ValueError("Resting center exceeds official command range")
    return target


def preserve_footprint(spec, mass, center):
    model = load_model(mass)
    data = mj.MjData(model)
    sites = [model.site(f"{side}_foot_center").id for side in ("left", "right")]
    pose = spec.stand.copy()
    data.qpos[:] = pose
    mj.mj_kinematics(model, data)
    footprints = data.site_xpos[sites].copy()
    pose[spec.qpos_adr] = center
    data.qpos[:] = pose
    mj.mj_kinematics(model, data)
    pose[:3] += (footprints - data.site_xpos[sites]).mean(axis=0)
    data.qpos[:] = pose
    mj.mj_kinematics(model, data)
    if not np.allclose(data.site_xpos[sites], footprints, atol=1e-8, rtol=0.):
        raise RuntimeError("Symmetric flexion could not preserve the shipped stance footprint")
    return pose


def planted_forward_motion(contact, previous_sites, heading):
    sites = contact[..., 3:5]
    velocity = torch.diff(torch.cat((previous_sites[:, None], sites), dim=1), dim=1)/PHYSICS_DT
    projected = (velocity*heading[:, None, None]).sum(-1).clamp_min(0.)
    drift = torch.minimum(projected,contact[..., 6].clamp_min(0.))
    loaded = contact[..., 1] > .5
    # A planted material point can anchor forward travel. A moving support
    # shared by all loaded shoes cannot supply credit for sliding the body.
    minimum = torch.where(loaded,drift,torch.inf).min(dim=2).values
    return torch.where(loaded.any(dim=2),minimum,0.).mean(dim=1)


def signed_velocity_reward(forward, cross, requested, planted_motion):
    traction = forward - torch.minimum(forward.clamp_min(0.),planted_motion)
    excess = (traction-requested).clamp_min(0.)
    return traction, 5.*torch.minimum(traction,requested) - 6.*excess.square() - 1.5*cross.square()


class DirectTargets(nn.Module):
    """Use the training and export observation ABI for smoothed absolute targets."""

    def __init__(self, spec, action_gain=.55, knee_bend=.12):
        super().__init__()
        if tuple(spec.names) != EXPECTED_ORDER or spec.neutral[BEAK_AXIS] != 0.:
            raise ValueError("Direct gait requires the released ordered quiet-beak contract")
        if not 0. < float(action_gain) <= 1.:
            raise ValueError("Action gain must be in (0, 1]")
        lower, upper = torch.tensor(spec.command_ranges, dtype=torch.float32).T
        neutral = torch.tensor(spec.neutral, dtype=torch.float32)
        self.action_gain = float(action_gain)
        self.position = ActionMap(lower, neutral, upper, stable_stance=True)
        self.register_buffer("neutral", neutral)
        self.register_buffer("center", torch.tensor(resting_center(spec,knee_bend),dtype=torch.float32))
        self.register_buffer("lower", lower)
        self.register_buffer("upper", upper)
        self.register_buffer("scale", torch.tensor(TARGET_SCALE, dtype=torch.float32))

    def forward(self, raw, obs):
        action = raw.clamp(-1., 1.)
        desired = (self.center + self.scale*action).maximum(self.lower).minimum(self.upper)
        previous = self.position(obs[..., PREVIOUS_TARGET])
        targets = previous + self.action_gain*(desired-previous)
        enabled = obs[..., -COMMAND_DIM + BEAK_COMMAND] != 0.
        wished_beak = (.40*action[..., BEAK_AXIS]).maximum(self.lower[BEAK_AXIS]).minimum(self.upper[BEAK_AXIS])
        beak = previous[..., BEAK_AXIS] + self.action_gain*(wished_beak-previous[..., BEAK_AXIS])
        beak = torch.where(enabled, beak.clamp(-.40, .40), torch.zeros_like(beak))
        return torch.cat((targets[..., :BEAK_AXIS], beak[..., None], targets[..., BEAK_AXIS+1:]), dim=-1)

    def from_observation(self, raw, obs):
        return self.forward(raw, obs)


class DirectTask:
    """Native reset-and-command schedules, without orbital phase or teacher signals."""

    fields = ("age", "move_start", "move_end", "requested", "history", "command",
              "previous", "last_target", "com", "velocity", "air_count",
              "qualified_air", "unload_progress", "last_landed", "last_unloaded", "entry_heading",
              "previous_foot_sites")

    def __init__(self, world, seed=17, stage="forward", action_gain=.55,
                 knee_bend=.12, official_start_fraction=.25, motion_only=False, discovery_reward=False,
                 support_progress=False, post_step_starts=None, support_lock_metrics=False, alternating_support=False):
        if stage not in ("forward", "omni", "run"):
            raise ValueError("Expected forward, omni or run")
        if alternating_support and not support_progress:
            raise ValueError("Alternating support requires the forward motion-only support-progress mode")
        if post_step_starts is not None and not support_progress:
            raise ValueError("Post-step starts require the forward motion-only support-progress mode")
        if support_progress and (stage != "forward" or not motion_only):
            raise ValueError("Support progress uses the forward motion-only stage")
        if discovery_reward and stage!="forward":
            raise ValueError("The fixed-heading discovery reward uses the forward command stage")
        if not world.measure_support or not world.measure_exact:
            raise ValueError("Direct gait requires support and four exact contact samples")
        if not 0. <= official_start_fraction <= 1.:
            raise ValueError("Expected official start fraction in [0, 1]")
        self.world = world
        self.dev = world.device
        self.stage = stage
        self.knee_bend = float(knee_bend)
        self.official_start_fraction = float(official_start_fraction)
        self.motion_only = bool(motion_only)
        self.discovery_reward = bool(discovery_reward)
        self.random = torch.Generator(device=self.dev).manual_seed(seed)
        self.action_model = DirectTargets(world.spec, action_gain,knee_bend).to(self.dev)
        self.actions = self.action_model
        spec = world.spec
        self.stand = self._to(spec.stand)
        center = resting_center(spec,knee_bend)
        by_mass = {mass:preserve_footprint(spec,mass,center) for mass in {case[0] for case in world.cases}}
        self.flex_stand = self._to([by_mass[case[0]] for case in world.cases])
        self.neutral = self.actions.neutral
        self.qadr = self._to(spec.qpos_adr, torch.long)
        self.vadr = self._to(spec.qvel_adr, torch.long)
        self.hard = self._to(spec.hard_ranges)
        self.spawns = self._to(terrain_starts(world.cases))
        n = world.num_envs
        self.age = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.move_start = torch.zeros_like(self.age)
        self.move_end = torch.zeros_like(self.age)
        self.requested = torch.zeros((n, 3), device=self.dev)
        self.history = torch.zeros((n, HISTORY, FRAME_DIM), device=self.dev)
        self.command = torch.zeros((n, COMMAND_DIM), device=self.dev)
        self.previous = torch.zeros((n, N_JOINTS), device=self.dev)
        self.last_target = self.neutral.repeat(n, 1)
        self.com = torch.zeros_like(world.torso_com)
        self.velocity = torch.zeros((n, 2), device=self.dev)
        self.air_count = torch.zeros((n, 2), dtype=torch.long, device=self.dev)
        self.qualified_air = torch.zeros_like(self.air_count, dtype=torch.bool)
        self.unload_progress = torch.zeros((n, 2), device=self.dev)
        self.last_landed = torch.full_like(self.age, -1)
        self.last_unloaded = torch.zeros_like(self.air_count, dtype=torch.bool)
        self.entry_heading = torch.zeros((n, 2), device=self.dev)
        self.previous_foot_sites = torch.zeros((n,2,2),device=self.dev)
        self.alternating_support = bool(alternating_support)
        self.support_progress = (
            SupportProgress(n,self.dev,alternating=alternating_support) if support_progress else None
        )
        self.post_step_starts = post_step_starts
        self.support_lock_metrics = bool(support_lock_metrics)
        if self.support_lock_metrics and not support_progress:
            raise ValueError("Support lock metrics require confirmed support progress")
        if post_step_starts is not None:
            # Leave reset pose, yaw and task command sampling on the old stream.
            self.post_step_rng = torch.Generator(device="cpu").manual_seed(seed ^ 0x5233A5)
            self.post_step_episode = torch.zeros(n, dtype=torch.bool, device=self.dev)
            self.pending_start_counts = torch.zeros(2, dtype=torch.long, device=self.dev)
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def _to(self, values, dtype=torch.float32):
        return torch.as_tensor(np.asarray(values).copy(), dtype=dtype, device=self.dev)

    def frame(self):
        world = self.world
        return student_frame(world.qpos, world.qvel, self.previous, self.qadr, self.vadr, self.neutral)

    def _update_command(self, mask):
        active = (self.age >= self.move_start) & (self.age < self.move_end)
        self.command[mask] = 0.
        self.command[mask, CMD["stand"]] = (~active[mask]).float()
        self.command[mask, CMD["velocity"]] = active[mask].float()
        self.command[mask, CMD["body_vx"]:CMD["body_yaw_rate"]+1] = (
            self.requested[mask] * active[mask, None])

    def reset(self, mask):
        if not mask.any():
            return
        world = self.world
        sample = torch.rand(mask.sum().item(), 21, device=self.dev, generator=self.random)
        official = sample[:,20] < self.official_start_fraction
        q = torch.where(official[:, None],self.stand,self.flex_stand[mask])
        q[:, :3] += self.spawns[mask]
        yaw = .08*(sample[:, 0]-.5)
        q[:, 3], q[:, 6] = torch.cos(.5*yaw), torch.sin(.5*yaw)
        q[:, self.qadr[6:]] = (q[:, self.qadr[6:]] + .004*(sample[:, 1:13]-.5)).maximum(
            self.hard[6:, 0]).minimum(self.hard[6:, 1])
        poses, rates = world.qpos.clone(), world.qvel.clone()
        poses[mask], rates[mask] = q, 0.
        retained = {field: getattr(world, field)[~mask].clone() for field in world.readback_fields()}
        selected = {}
        if self.post_step_starts is not None:
            selected = self.post_step_starts.choose(world.cases, mask, self.post_step_rng)
            self.post_step_episode[mask] = False
            if selected:
                self.post_step_episode[list(selected)] = True
            self.pending_start_counts[0] += len(selected)
            self.pending_start_counts[1] += mask.sum() - len(selected)
        normal = mask & ~self.post_step_episode if self.post_step_starts is not None else mask
        world.reset(normal, qpos=poses, qvel=rates)
        if selected:
            world.restore_selected({index: record["state"] for index, record in selected.items()})
            # The bank preserves these final-solve coordinates from t-5ms.
            # Restore uses q(t) to recompute other kinematics and qvel(t).
            for index, record in selected.items():
                world.torso_com[index, :2] = self._to(record["com"])
                world.foot_pos[index, :, :2] = self._to(record["sites"])
        for field, values in retained.items():
            getattr(world, field)[~mask] = values
        self.age[mask] = 0
        delayed = (15 + 31*sample[:, 13]).long()
        self.move_start[mask] = torch.where(sample[:, 19] < .60, 0, delayed)
        self.move_end[mask] = self.move_start[mask] + (200 + 100*sample[:, 14]).long()
        self.move_end[mask] = torch.where(sample[:, 15] < .08, self.move_start[mask], self.move_end[mask])
        if self.motion_only:
            self.move_start[mask] = 0
            self.move_end[mask] = EPISODE_TICKS
        s = sample[:, 16:19]
        if self.stage == "forward":
            self.requested[mask] = torch.stack((.16+.24*s[:, 0], torch.zeros_like(s[:, 1]),
                                                torch.zeros_like(s[:, 2])), dim=1)
        elif self.stage == "omni":
            self.requested[mask] = s*self._to([.60, .40, 1.20])-self._to([.20, .20, .60])
        else:
            self.requested[mask] = s*self._to([.23, .16, .40])+self._to([.55, -.08, -.20])
        initial_target = torch.where(official[:, None],self.neutral,self.actions.center)
        self.previous[mask] = self.actions.position.encode(initial_target)
        self.last_target[mask] = initial_target
        for index, record in selected.items():
            target = self._to(record["target"])
            self.previous[index] = self.actions.position.encode(target)
            self.last_target[index] = target
        self.com[mask] = world.torso_com[mask]
        self.velocity[mask] = 0.
        self.air_count[mask] = 0
        self.qualified_air[mask] = False
        self.unload_progress[mask] = 0.
        self.last_landed[mask] = -1
        self.last_unloaded[mask] = False
        forward = world.torso_rot[mask, :2, 0]
        self.entry_heading[mask] = forward/forward.norm(dim=1, keepdim=True).clamp_min(1.e-6)
        self.previous_foot_sites[mask] = world.foot_pos[mask,:,:2]
        if self.support_progress is not None:
            self.support_progress.reset(mask, world.foot_pos[..., :2], world.torso_com[:, :2],
                                        self.entry_heading)
        self._update_command(mask)
        self.history[mask] = self.frame()[mask, None]
        for index, record in selected.items():
            # The saved four frames end at t-1. Keep its last three plus
            # the actual restored t frame with the target issued at t-1.
            self.history[index, :-1] = self._to(record["history"][1:])

    def actor_obs(self):
        return observation(self.history, self.command).nan_to_num()

    def observe(self):
        world = self.world
        relative_feet = (world.foot_pos-world.torso_com[:, None]).flatten(1)
        privileged = torch.cat((world.torso_com[:, 2:3], self.velocity, relative_feet,
                                world.foot_force/100., world.support_metrics, world.thermal), dim=1).nan_to_num()
        return TensorDict({"actor": self.actor_obs(), "privileged": privileged}, batch_size=[world.num_envs])

    def _contact_reward(self, heading, moving, healthy):
        data = self.world.exact_contact
        load = data[..., 1]
        clearance = data[..., 2]
        valid = self.world.exact_clearance_valid
        air = ((load < .5) & (load.flip(-1) > 10.) & valid & (clearance > .005)
               & (moving & healthy)[:, None, None])
        progress = (data[..., 3:5]*heading[:, None, None]).sum(-1)
        contacts = torch.zeros_like(self.age)
        unloads = torch.zeros_like(self.air_count)
        for solve in range(SUBSTEPS):
            airborne = air[:, solve]
            unloaded = ((load[:, solve] < .5) & (load[:, solve].flip(-1) > 10.)
                        & (moving & healthy)[:, None])
            unloads += (unloaded & ~self.last_unloaded).long()
            self.last_unloaded = unloaded
            first = airborne & (self.air_count == 0) & ~self.qualified_air
            self.unload_progress = torch.where(first, progress[:, solve], self.unload_progress)
            self.air_count = torch.where(airborne, self.air_count+1, 0)
            self.qualified_air |= self.air_count >= 4
            landed = load[:, solve] > 5.
            advanced = progress[:, solve]-self.unload_progress > .008
            events = (self.qualified_air & landed & (load[:, solve].flip(-1) > 10.) & advanced
                      & (healthy & moving)[:, None])
            for foot in (0, 1):
                credit = events[:, foot] & (self.last_landed != foot)
                self.last_landed = torch.where(credit, foot, self.last_landed)
                contacts += credit.long()
            self.qualified_air &= ~landed & moving[:, None]
        normal = data[..., 0].clamp_min(0.)
        denominator = normal.sum((1, 2)).clamp_min(1.)
        raw_slip = (normal * data[..., 6]).sum((1, 2))/denominator
        slip = (normal * (data[..., 6]-.012).clamp_min(0.)).sum((1, 2))/denominator
        reward_clearance = (air * (clearance/.030).clamp(0., 1.)).sum(2).mean(1)
        return contacts, reward_clearance, slip, raw_slip, air, unloads

    def step(self, raw):
        """Return next Obs, real terminal Obs, reward, done, timeout, and statistics."""
        world = self.world
        target = self.actions(raw, self.actor_obs()).detach()
        old_target = self.last_target
        world.advance(target)
        self.last_target = target
        self.previous = self.actions.position.encode(target)
        actual_xy = (world.torso_com[:, :2]-self.com[:, :2])/POLICY_DT
        self.com.copy_(world.torso_com)
        self.velocity.copy_(actual_xy.nan_to_num())

        forward = world.torso_rot[:, :2, 0]
        forward = forward/forward.norm(dim=1, keepdim=True).clamp_min(1.e-6)
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=1)
        actual_body = torch.stack(((self.velocity * forward).sum(1), (self.velocity * left).sum(1)), dim=1)
        goal = self.command[:, CMD["body_vx"]:CMD["body_vy"]+1]
        goal_yaw = self.command[:, CMD["body_yaw_rate"]]
        moving = self.command[:, CMD["velocity"]] > .5
        length = goal.norm(dim=1, keepdim=True)
        goal_unit = goal/length.clamp_min(1.e-8)
        direction = forward*goal_unit[:, :1]+left*goal_unit[:, 1:]
        projected = (actual_body*goal_unit).sum(1)

        support = world.support_metrics
        rom = support[:, 5].clamp_min(0.)
        up = world.torso_rot[:, 2, 2]
        failed = (world.invalid | (up < .55) | (support[:, 6] > .5)
                  | (support[:, 7] < -1.e-6) | (rom > .012) | ~torch.isfinite(actual_xy).all(dim=1))
        healthy = ~failed
        gait, clearance, slip, loaded_slip, air, unloads = self._contact_reward(
            direction, moving & (length[:, 0] > .035), healthy)
        speed_tracking = torch.exp(-.5*((actual_body-goal)/.22).square().sum(dim=1))
        still_baseline = torch.exp(-.5*(goal/.22).square().sum(dim=1))
        yaw_rate = (world.torso_rot[:, 2] * world.qvel[:, 3:6]).sum(1)
        turn_tracking = torch.exp(-.5*((yaw_rate-goal_yaw)/.40).square())
        zero_turn_baseline = torch.exp(-.5*(goal_yaw/.40).square())
        velocity_term = 2.2*(speed_tracking-still_baseline) + .35*projected
        slip_scale = 1./(1.+(loaded_slip/.10).square())
        velocity_credit = velocity_term.clamp_min(0.)*slip_scale + velocity_term.clamp_max(0.)
        moving_reward = (velocity_credit
                         + .20*(turn_tracking-zero_turn_baseline) + .12*gait + .04*clearance)
        quality_cost = 1.4*slip + .07*world.qvel[:, 3:6].square().sum(1)
        bilateral = (world.exact_contact[..., 1].min(dim=1).values > 10.).all(1)
        still_reward = 1.30*torch.exp(-.5*(self.velocity/.035).square().sum(1))*bilateral*(up >= .99)
        delta = target-old_target
        quality_cost += .09*(delta/.08).square().mean(1)
        planted = torch.zeros_like(projected)
        traction = projected
        supported_progress = None
        if self.discovery_reward or self.support_progress is not None:
            planted = planted_forward_motion(world.exact_contact,self.previous_foot_sites,self.entry_heading)
            fixed_left = torch.stack((-self.entry_heading[:,1],self.entry_heading[:,0]),dim=1)
            actual = (self.velocity*self.entry_heading).sum(1)
            cross = (self.velocity*fixed_left).sum(1)
            traction,velocity_credit = signed_velocity_reward(actual,cross,goal[:,0],planted)
            if self.support_progress is not None:
                supported_progress = self.support_progress.advance(
                    world.exact_contact, world.exact_clearance_valid, self.entry_heading,
                    world.torso_com[:, :2], healthy, rom <= .001,
                )
                excess = (traction - goal[:, 0]).clamp_min(0.)
                velocity_credit = (5.*supported_progress.velocity_m_s
                                   - 6.*excess.square() - 1.5*cross.square())
            moving_reward = velocity_credit + .02*(turn_tracking-zero_turn_baseline)
            quality_cost = torch.where(moving,.10*quality_cost,quality_cost)
        self.previous_foot_sites.copy_(world.exact_contact[:,-1,:,3:5])
        penalty = quality_cost + 1.5*((rom-.001)/.011).clamp(0., 1.)
        reward = torch.where(healthy, torch.where(moving, moving_reward, still_reward)-penalty, -5.)
        self.history = torch.cat((self.history[:, 1:], self.frame()[:, None]), dim=1)
        self.age += 1
        timeout = (self.age >= EPISODE_TICKS) & healthy
        done = failed | timeout
        active = moving & healthy
        heading_cross = self.entry_heading[:, 0]*forward[:, 1] - self.entry_heading[:, 1]*forward[:, 0]
        yaw_error = torch.atan2(heading_cross, (self.entry_heading*forward).sum(1))
        tilt = torch.acos(up.clamp(-1., 1.))

        def active_sum(values):
            return torch.where(active, values, 0.).sum()

        stats = dict(reward=reward.sum(), unsafe_ticks=failed.sum(), active_ticks=moving.sum(),
                     safe_active_ticks=active.sum(), safe_moving_ticks=active.sum(), healthy_steps=gait.sum(),
                     active_forward_sum_m_s=active_sum(projected),
                     supported_air_substeps=air.sum(), bilateral_stop_ticks=(~moving & healthy & bilateral).sum(),
                     strict_rom_excess_ticks=(rom > .001).sum(), timeouts=timeout.sum(),
                     # Motion sums divide by safe_active_ticks. The raw action
                     # counters cover all 18 inputs, including the gated beak.
                     active_target_delta_squared_sum_rad2=active_sum(delta.square().sum(1)),
                     active_target_delta_joint_samples=active.sum()*N_JOINTS,
                     active_yaw_abs_sum_rad=active_sum(yaw_error.abs()),
                     active_yaw_rate_abs_sum_rad_s=active_sum(yaw_rate.abs()),
                     active_tilt_sum_rad=active_sum(tilt),
                     active_velocity_credit_sum=active_sum(velocity_credit),
                     active_velocity_credit_before_slip_sum=active_sum(velocity_term),
                     active_loaded_slip_sum_m_s=active_sum(loaded_slip),
                     active_planted_forward_motion_sum_m_s=active_sum(planted),
                     active_traction_forward_sum_m_s=active_sum(traction),
                     left_unload_events=unloads[:, 0].sum(), right_unload_events=unloads[:, 1].sum(),
                     active_raw_saturated_axes=active_sum((raw.abs() >= 1.).sum(1)),
                     active_raw_action_axes=active.sum()*N_JOINTS)
        if supported_progress is not None:
            stats.update(support_confirmed_landings=supported_progress.confirmed_contacts.sum(),
                         support_progress_delta_m=(supported_progress.velocity_m_s * POLICY_DT).sum())
        if self.support_lock_metrics:
            displacement = supported_progress.velocity_m_s * POLICY_DT
            locked = self.support_progress.blocked
            stats.update(
                strict_locked_healthy_ticks=(active & locked).sum(),
                forward_credit_eligible_healthy_ticks=(active & ~locked).sum(),
                support_positive_progress_ticks=(active & (displacement > 0.)).sum(),
                support_positive_progress_m=displacement.clamp_min(0.).sum(),
                support_negative_progress_m=displacement.clamp_max(0.).sum(),
            )
        if self.alternating_support:
            totals = self.support_progress.alternation_counts.sum(dim=0)
            for side, label in enumerate(("left", "right")):
                for index, metric in enumerate(self.support_progress.alternation_metrics):
                    stats[f"support_{label}_{metric}"] = totals[side, index]
        if self.post_step_starts is not None or self.alternating_support:
            bank = (self.post_step_episode if self.post_step_starts is not None
                    else torch.zeros_like(active))
            displacement = supported_progress.velocity_m_s * POLICY_DT
            confirmed = supported_progress.confirmed_contacts.sum(dim=1)
            for name, cohort in (("bank", bank), ("normal", ~bank)):
                stats[f"{name}_sampling_ticks"] = cohort.sum()
                stats[f"{name}_safe_moving_ticks"] = (cohort & active).sum()
                stats[f"{name}_confirmed_landings"] = torch.where(cohort, confirmed, 0).sum()
                stats[f"{name}_support_progress_delta_m"] = torch.where(cohort, displacement, 0.).sum()
            stats["support_progress_delta_m"] = (stats["bank_support_progress_delta_m"] +
                                                 stats["normal_support_progress_delta_m"])
        terminal_obs = self.observe()
        self._update_command(~done)
        self.reset(done)
        if self.post_step_starts is not None:
            stats["bank_resets"] = self.pending_start_counts[0].clone()
            stats["normal_resets"] = self.pending_start_counts[1].clone()
            self.pending_start_counts.zero_()
        return self.observe(), terminal_obs, reward, done, timeout, stats

    def snapshot(self):
        state = {"world": self.world.snapshot(), "stage": self.stage, "action_gain": self.actions.action_gain,
                "knee_bend":self.knee_bend, "official_start_fraction":self.official_start_fraction,
                "motion_only":self.motion_only,
                "discovery_reward":self.discovery_reward,
                "rng": self.random.get_state(), **{key: getattr(self, key).clone() for key in self.fields}}
        if self.support_progress is not None:
            state["support_progress"] = self.support_progress.snapshot()
        if self.alternating_support:
            state["alternating_support"] = True
        if self.post_step_starts is not None:
            state["post_step_starts"] = {
                "identity": self.post_step_starts.identity, "rng": self.post_step_rng.get_state(),
                "episode": self.post_step_episode.clone(), "pending_counts": self.pending_start_counts.clone(),
            }
        return state

    def restore(self, state):
        if (state["stage"] != self.stage or state["action_gain"] != self.actions.action_gain
                or state["knee_bend"] != self.knee_bend or state["official_start_fraction"] != self.official_start_fraction
                or state.get("motion_only",False) != self.motion_only):
            raise ValueError("Direct movement curriculum differs from the snapshot")
        if state.get("discovery_reward",False) != self.discovery_reward:
            raise ValueError("Direct motion reward differs from the snapshot")
        if bool(state.get("alternating_support", False)) != self.alternating_support:
            raise ValueError("Direct alternating-support mode differs from the snapshot")
        if ("support_progress" in state) != (self.support_progress is not None):
            raise ValueError("Direct support-progress mode differs from the snapshot")
        prior_starts = state.get("post_step_starts")
        if (prior_starts is None) != (self.post_step_starts is None):
            raise ValueError("Direct post-step start mode differs from the snapshot")
        if prior_starts is not None:
            if prior_starts["identity"] != self.post_step_starts.identity:
                raise ValueError("Direct post-step bank differs from the snapshot")
            self.post_step_rng.set_state(prior_starts["rng"].cpu())
            self.post_step_episode.copy_(prior_starts["episode"])
            self.pending_start_counts.copy_(prior_starts["pending_counts"])
        self.world.restore(state["world"])
        if self.support_progress is not None:
            self.support_progress.restore(state["support_progress"])
        self.random.set_state(state["rng"].cpu())
        for key in self.fields:
            target = getattr(self, key)
            value = state[key]
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Invalid direct-locomotion continuation field: {key}")
            target.copy_(value)
