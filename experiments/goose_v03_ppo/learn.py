"""R3 asymmetric PPO, teacher cloning, and resumable vector rollouts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import math
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from tensordict import TensorDict

from .policy import (
    ABI_VERSION, BEAK_GATE, COMMAND_DIM, COMMAND_NAMES, HISTORY, MODES, N_JOINTS,
    ActionMap, body_vector, export_actor, observation, student_frame,
)

RSL_VERSION = "5.4.2"
TRANSITIONS = 24_576
CHECKPOINT_INTERVAL = 25
CONTROL_DT = 0.02
COM_VELOCITY_ALPHA = -math.expm1(-CONTROL_DT / 0.2)
EPISODE_STEPS = 600
CURRICULA = {
    "stand": (0,),
    "walk": (0, 1),
    "run": (0, 1),
    "squat": (0, 2),
    "recover": (0, 3),
    "transport": (0, 4),
    "mixed": (0, 1, 2, 3, 4),
}


@dataclass(frozen=True)
class Config:
    updates: int = 25
    seed: int = 17
    curriculum: str = "stand"
    bc_epochs: int = 40
    export: bool = True
    transitions: int = TRANSITIONS
    stable_stance: bool = False
    gait_bank_probability: float = 0.75


def array(value, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(value).copy(), device=device, dtype=dtype)


class Task:
    """Command sampling and privileges used exclusively by the trainer."""

    def __init__(self, world, curriculum, reset_bank=None, stable_stance=False,
                 incremental_manifest=None, gait_bank_probability=0.75):
        self.world = world
        self.device = torch.device(world.device)
        self.modes = array(CURRICULA[curriculum], self.device, torch.long)
        self.curriculum = curriculum
        self.num_envs = world.num_envs
        spec = world.spec
        self.qpos_adr = array(spec.qpos_adr, self.device, torch.long)
        self.qvel_adr = array(spec.qvel_adr, self.device, torch.long)
        neutral = array(spec.neutral, self.device)
        lower, upper = array(spec.command_ranges, self.device).T
        self.actions = ActionMap(lower, neutral, upper, stable_stance=stable_stance)
        self.gait_bank = None
        self.squat_hold = False
        self.squat_depth_ramp = False
        self.squat_reference = None
        self.support = None
        if incremental_manifest:
            from .incremental import ACTION_FIELD, CASES, GaitResetBank, IncrementalActionMap

            profile = incremental_manifest.get("profile", "gait")
            self.squat_hold = profile == "squat" and curriculum == "squat"
            if (not stable_stance or reset_bank or not (self.squat_hold or
                (profile == "gait" and curriculum in ("walk", "run")))):
                raise ValueError("Incremental curriculum needs stable stance and its matching bank")
            bank = Path(incremental_manifest["reset_bank"])
            if fingerprint(bank) != incremental_manifest["reset_bank_sha256"]:
                raise ValueError("Incremental reset bank differs from its checked manifest")
            limit = array(incremental_manifest[ACTION_FIELD], self.device)
            self.actions = IncrementalActionMap(lower, neutral, upper, limit)
            self.gait_bank = GaitResetBank(bank, self.device)
            self.gait_bank_probability = gait_bank_probability
            if hasattr(world, "cases"):
                cases = world.cases
            else:
                cases = [(mass, heat == "hot") for row in CASES for mass, heat in (row.split("_"),)
                         for _ in range(self.num_envs // 4)]
            self.gait_case = array(
                [CASES.index(f"{row[0]}_{'hot' if row[1] else 'cold'}") for row in cases],
                self.device, torch.long,
            )
            self.gait_flat = array([len(row) == 2 or row[2] == "flat" for row in cases], self.device, torch.bool)
            if len(self.gait_case) != self.num_envs:
                raise ValueError("Unknown mass and thermal layout for gait reset bank")
            depth_profile = incremental_manifest.get("requested_depth_profile")
            if depth_profile is not None:
                from .squat_depth_probe import DEPTH_PROFILE, depth_lookup

                if not self.squat_hold or not incremental_manifest.get("seed_actor_checkpoint") or depth_profile != DEPTH_PROFILE:
                    raise ValueError("Requested-depth ramp needs its pinned warm initialization profile")
                self.squat_depth_ramp = True
                self.squat_depth_table = depth_lookup(EPISODE_STEPS, self.device)
            if "tracked_reference" in incremental_manifest:
                from .squat_reference import SquatReference

                if not self.squat_hold:
                    raise ValueError("Tracked squat references require the low-hold squat profile")
                self.squat_reference = SquatReference(incremental_manifest["tracked_reference"], self.device)
            support = incremental_manifest.get("support_curriculum")
            if support is not None:
                from .support_curriculum import SupportCurriculum

                if not hasattr(world, "foot_force"):
                    raise ValueError("Support curriculum needs native CPU solved foot loads")
                report = Path(support["report"])
                if fingerprint(report) != support["sha256"]:
                    raise ValueError("Support curriculum calibration differs from its pinned report")
                report_data = json.loads(report.read_text())
                self.support = SupportCurriculum(self.num_envs, self.device, report_data["calibration"])
                with np.load(bank, allow_pickle=False) as data:
                    labels = data["swing"]
                    if labels.shape != (len(self.gait_bank.qpos),) or not np.isin(labels, ("left", "right")).all():
                        raise ValueError("Gait bank is missing a verified initial swing side")
                    self.gait_swing_side = array(labels == "right", self.device, torch.long)


        if hasattr(spec, "hard_ranges"):
            self.hard_ranges = array(spec.hard_ranges, self.device).T
        self.stand = array(spec.stand, self.device)
        self.previous_action = torch.zeros(self.num_envs, N_JOINTS, device=self.device)
        self.command = torch.zeros(self.num_envs, COMMAND_DIM, device=self.device)
        self.age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.command_age = self.age.clone()
        self.task_mode = self.age.clone()
        self.anchor = torch.zeros(self.num_envs, 2, device=self.device)
        self.look_sign = torch.ones(self.num_envs, device=self.device)
        if self.squat_hold:
            self.squat_seeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.squat_look_start = torch.zeros(self.num_envs, device=self.device)
        self.com_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.com_heading = torch.zeros(self.num_envs, 2, device=self.device)
        self.velocity_ema = torch.zeros(self.num_envs, 2, device=self.device)
        self.random = torch.Generator(device=self.device)
        self.bank = None
        self.bank_previous = None
        if reset_bank is not None:
            with np.load(reset_bank, allow_pickle=False) as source:
                positions, velocities = source["qpos"], source["qvel"]
                expected = (world.qpos.shape[1], world.qvel.shape[1])
                if (positions.ndim != 2 or velocities.ndim != 2
                    or positions.shape[0] != velocities.shape[0] or positions.shape[0] == 0
                    or (positions.shape[1], velocities.shape[1]) != expected
                    or not np.isfinite(positions).all() or not np.isfinite(velocities).all()):
                    raise ValueError(f"Invalid reset bank {reset_bank}")
                self.bank = array(positions, self.device), array(velocities, self.device)
                if stable_stance and "previous_targets" in source:
                    previous = source["previous_targets"]
                    if previous.shape != (len(positions), N_JOINTS) or not np.isfinite(previous).all():
                        raise ValueError(f"Invalid previous targets in reset bank {reset_bank}")
                    self.bank_previous = self.actions.encode(array(previous, self.device))
        if curriculum in ("recover", "mixed") and self.bank is None:
            raise ValueError("Recovery curriculum requires a validated --reset-bank")
        if curriculum in ("transport", "mixed") and not hasattr(world, "task_objects"):
            raise ValueError("Transport curriculum requires a world with object and zone state")

    def initialize(self, seed):
        self.random.manual_seed(seed)
        self.history = self.frame()[:, None, :].repeat(1, HISTORY, 1)
        mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.world.reset(
            mask, qpos=self.stand.expand_as(self.world.qpos).clone(),
            qvel=torch.zeros_like(self.world.qvel),
        )
        self.stand_com = self.world.torso_com[:, 2].clone()
        if self.support is not None:
            self.support_neutral_com = self.world.torso_com.clone()
            self.support_neutral_feet = self.world.foot_pos.clone()
        self.reset(mask)

    def frame(self):
        return student_frame(
            self.world.qpos, self.world.qvel, self.previous_action,
            self.qpos_adr, self.qvel_adr, self.actions.neutral,
        ).nan_to_num(0.0, 0.0, 0.0)

    def sample_commands(self, mask):
        count = self.num_envs
        device = self.device
        generator = self.random
        choices = torch.randint(len(self.modes), (count,), device=device, generator=generator)
        mode = self.modes[choices]
        if self.curriculum == "run":
            mode = torch.where(self.age > 0, 1 - self.task_mode, mode)
        if self.curriculum == "squat":
            # A fresh episode can begin with either command. Subsequent commands
            # alternate so every full trajectory trains the descent and the rise.
            mode = torch.where(self.age > 0, 2 - self.task_mode, mode)
        mode = torch.where(mask, mode, self.task_mode)
        self.anchor = torch.where(mask[:, None], self.world.qpos[:, :2], self.anchor)
        draws = torch.rand(count, 5, device=device, generator=generator)
        command = torch.zeros_like(self.command)
        command.scatter_(1, mode[:, None], 1.0)
        moving = mode == 1
        if self.curriculum == "run":
            straight = draws[:, 4] < 0.50
            vx = torch.where(straight, 0.70, 0.55 + 0.23 * draws[:, 0])
            vy = 0.08 * (2 * draws[:, 1] - 1) * ~straight
            yaw_rate = 0.20 * (2 * draws[:, 2] - 1) * ~straight
        else:
            # Include pure forward, side, and turning commands alongside
            # combinations, while retaining coverage through the full bounds.
            stratum = (draws[:, 4] * 5).long()
            vx = (-0.20 + 0.60 * draws[:, 0]) * ((stratum == 0) | (stratum >= 3))
            vy = 0.20 * (2 * draws[:, 1] - 1) * ((stratum == 1) | (stratum >= 3))
            yaw_rate = 0.60 * (2 * draws[:, 2] - 1) * ((stratum == 2) | (stratum >= 3))
        command[:, 5] = vx * moving
        command[:, 6] = vy * moving
        command[:, 7] = yaw_rate * moving
        if self.support is not None and self.curriculum == "walk":
            basic = (torch.rand(count, device=device, generator=generator) < .5) & moving
            command[:, 5:8] = torch.where(basic[:, None], command.new_tensor([.05, 0., 0.]), command[:, 5:8])
        self.look_sign = torch.where(mask, torch.where(draws[:, 3] < 0.5, -1.0, 1.0), self.look_sign)
        command[:, 9] = 0.195 * (mode == 2)
        self.command = torch.where(mask[:, None], command, self.command)
        self.task_mode = mode

    def reset(self, mask):
        self.age.masked_fill_(mask, 0)
        self.sample_commands(mask)
        positions = self.stand.expand_as(self.world.qpos).clone()
        velocities = torch.zeros_like(self.world.qvel)
        if self.bank is not None:
            bank_pos, bank_vel = self.bank
            row = torch.randint(len(bank_pos), (self.num_envs,), device=self.device, generator=self.random)
            use = self.task_mode == 3
            if self.curriculum == "squat":
                use = (self.task_mode == 2) & (
                    torch.rand(self.num_envs, device=self.device, generator=self.random) < 0.30
                )
            if self.curriculum == "stand":
                use = torch.rand(self.num_envs, device=self.device, generator=self.random) < 0.15
            positions = torch.where(use[:, None], bank_pos[row], positions)
            velocities = torch.where(use[:, None], bank_vel[row], velocities)
        if self.gait_bank is not None:
            gait = self.gait_bank
            gait_rows = gait.draw(self.gait_case, self.random)
            probability = torch.rand(self.num_envs, device=self.device, generator=self.random)
            if self.squat_hold:
                gait_use = mask & self.gait_flat & (probability < self.gait_bank_probability)
                self.squat_seeded = torch.where(mask, gait_use, self.squat_seeded)
                yaw_start = gait.previous_targets[gait_rows, 0]
                self.squat_look_start = torch.where(mask, yaw_start * gait_use, self.squat_look_start)
                mode = 2 * gait_use.long()
                initial = torch.zeros_like(self.command).scatter_(1, mode[:, None], 1.)
                initial[:, 8] = self.squat_look_start
                initial[:, 9] = .195 * gait_use
                self.command = torch.where(mask[:, None], initial, self.command)
                self.task_mode = torch.where(mask, mode, self.task_mode)
            else:
                gait_use = mask & self.gait_flat & (self.task_mode == 1) & (probability < self.gait_bank_probability)
            positions = torch.where(gait_use[:, None], gait.qpos[gait_rows], positions)
            velocities = torch.where(gait_use[:, None], gait.qvel[gait_rows], velocities)
            if self.curriculum == "walk" and self.support is None:
                self.command[:, 5:8] = torch.where(
                    gait_use[:, None], self.command.new_tensor([0.4, 0.0, 0.0]), self.command[:, 5:8],
                )
        self.world.reset(mask, qpos=positions, qvel=velocities)
        # Keep the solve-time position for every live row. A batched reset may
        # recompute kinematics even for rows that did not reset.
        self.com_world = torch.where(mask[:, None], self.world.torso_com, self.com_world)
        self.com_heading = torch.where(mask[:, None], self.heading(), self.com_heading)
        self.velocity_ema.masked_fill_(mask[:, None], 0.0)
        self.anchor = torch.where(mask[:, None], self.world.qpos[:, :2], self.anchor)
        self.command_age.masked_fill_(mask, 0)
        self.previous_action.masked_fill_(mask[:, None], 0)
        if self.bank_previous is not None:
            executed = self.actions(self.bank_previous[row], self.command)
            self.previous_action = torch.where((mask & use)[:, None], self.actions.encode(executed), self.previous_action)
        self.history = torch.where(mask[:, None, None], self.frame()[:, None, :], self.history)
        if self.gait_bank is not None:
            self.previous_action = torch.where(
                gait_use[:, None], self.actions.encode(gait.previous_targets[gait_rows]), self.previous_action,
            )
            self.history = torch.where(gait_use[:, None, None], gait.history[gait_rows], self.history)
        if self.support is not None:
            side = torch.randint(2, (self.num_envs,), device=self.device, generator=self.random)
            side = torch.where(gait_use, self.gait_swing_side[gait_rows], side)
            com = torch.where(gait_use[:, None], self.support_neutral_com, self.world.torso_com)
            feet = torch.where(gait_use[:, None, None], self.support_neutral_feet, self.world.foot_pos)
            self.support.reset(mask, com, feet, side)

    def heading(self):
        rotation = getattr(self.world, "torso_rot", None)
        if rotation is None:
            w, x, y, z = self.world.qpos[:, 3:7].unbind(dim=1)
            axis = torch.stack((1 - 2 * (y.square() + z.square()), 2 * (x * y + w * z)), dim=1)
        else:
            axis = rotation.reshape(self.num_envs, 3, 3)[:, :2, 0]
        return torch.nn.functional.normalize(axis, dim=1).nan_to_num(0.0, 0.0, 0.0)

    @staticmethod
    def yaw_projection(world_xy, heading):
        forward = (world_xy * heading).sum(dim=1)
        lateral = world_xy[:, 1] * heading[:, 0] - world_xy[:, 0] * heading[:, 1]
        return torch.stack((forward, lateral), dim=1)

    def completed_com_velocity(self):
        # MuJoCo contact and COM observations both refer to the solve pose,
        # one substep before the integrated joint positions. Cache by solve
        # timestamp, including the one shorter interval immediately after reset.
        com = self.world.torso_com
        heading = self.heading()
        elapsed = torch.where(self.age == 1, CONTROL_DT - 0.005, CONTROL_DT)
        instant = ((com[:, :2] - self.com_world[:, :2]) / elapsed[:, None]).nan_to_num(0.0, 0.0, 0.0)
        self.velocity_ema.lerp_(instant, COM_VELOCITY_ALPHA)
        midpoint = torch.nn.functional.normalize(self.com_heading + heading, dim=1)
        self.com_world = com.clone()
        self.com_heading = heading
        return self.yaw_projection(self.velocity_ema, midpoint)

    def observe(self):
        world = self.world
        command = self.command.clone()
        scene = world.task_objects() if hasattr(world, "task_objects") else None
        if scene is not None:
            object_pos, zone_pos, object_present, zone_present = scene
            quat = world.qpos[:, 3:7]
            origin = world.qpos[:, :3]
            command[:, 16:19] = body_vector(quat, object_pos - origin) * object_present[:, None]
            command[:, 19:22] = body_vector(quat, zone_pos - origin) * zone_present[:, None]
            command[:, 22] = object_present
            command[:, 23] = zone_present
        planar_com = self.yaw_projection(self.velocity_ema, self.com_heading)
        privilege = torch.cat((
            planar_com, world.torso_com[:, 2:3], world.foot_pos.reshape(self.num_envs, -1),
            world.thermal, self.age[:, None] * CONTROL_DT,
            world.invalid[:, None].float(),
        ), dim=-1).nan_to_num(0.0, 0.0, 0.0)
        return TensorDict(
            {"actor": observation(self.history, command), "privileged": privilege},
            batch_size=[self.num_envs], device=self.device,
        )

    def update_squat_depth_request(self):
        squatting = self.task_mode == 2
        rising = (self.task_mode == 0) & (self.age > 80)
        ticks = self.command_age.clamp_max(self.squat_depth_table.shape[1] - 1)
        descent_depth, rise_depth = self.squat_depth_table[:, ticks]
        hold_depth = torch.where(self.squat_seeded, .195, descent_depth)
        self.command[:, 9] = torch.where(squatting, hold_depth, torch.where(rising, rise_depth, 0.))

    def step(self, actions):
        world = self.world
        executed = actions.clamp(-1.0, 1.0)
        if self.gait_bank is not None:
            targets = self.actions.apply_increment(executed, self.previous_action, self.command)
        else:
            targets = self.actions(executed, self.command)
        previous = self.previous_action
        world.advance(targets)
        self.previous_action = self.actions.encode(targets)
        self.age += 1
        self.command_age += 1
        current = self.frame()
        self.history = torch.cat((self.history[:, 1:], current[:, None]), dim=1)
        planar_com = self.completed_com_velocity()
        walking = (self.task_mode == 1) | (self.task_mode == 4)
        squatting = self.task_mode == 2
        recovering = self.task_mode == 3
        up = (-current[:, 2]).clamp(-1, 1)
        height = world.torso_com[:, 2]
        # Squat holds a reduced height. Returning to stand is commanded explicitly.
        objective_depth = .195 * squatting if self.squat_depth_ramp else self.command[:, 9]
        desired_height = self.stand_com - (0.132 / 0.195) * objective_depth
        height_score = torch.exp(-((height - desired_height) / 0.055).square())
        shell_drop = self.stand[2] - world.qpos[:, 2]
        shell_score = torch.exp(-((shell_drop - objective_depth) / 0.045).square())
        stance_displacement = (world.qpos[:, :2] - self.anchor).square().sum(1)
        anchored = torch.exp(-stance_displacement / 0.030**2)
        angular_still = torch.exp(-current[:, 3:5].square().sum(1) / 0.35)
        height_score = torch.where(recovering, (height / self.stand_com).clamp(0, 1), height_score)
        commanded_xy = self.command[:, 5:7]
        commanded_speed_sq = commanded_xy.square().sum(dim=1)
        tracking_error = (planar_com - commanded_xy).square().sum(1)
        tracking = torch.exp(-tracking_error / torch.where(walking, 0.065, 0.035))
        # Keep a useful tracking gradient even when a standing initial actor
        # is far from the requested run pace.
        tracking = torch.where(walking, 0.7 * tracking + 0.3 * (-tracking_error / 0.30).exp(), tracking)
        progress = ((planar_com * commanded_xy).sum(dim=1) / commanded_speed_sq.clamp_min(0.05**2))
        progress = progress.clamp(-0.5, 1.0) * (commanded_speed_sq >= 0.035**2)
        turning = torch.exp(-(current[:, 5] - self.command[:, 7]).square() / 0.20)
        # Standing and supported squats favor quiet joints. Travel keeps velocity tracking dominant.
        effort = current[:, 24:42].square().mean(1)
        smoothness = (self.previous_action - previous).square().mean(1)
        neck_request = self.command[:, 10:16].clone()
        neck_request[:, 0] += self.command[:, 8]
        upper_score = torch.exp(-(current[:, 6:12] - neck_request).square().mean(1) / 0.08)
        nominal_error = (current[:, 6:24]).square().mean(1)
        reward = (
            0.35 + 0.55 * up + 0.60 * height_score + torch.where(walking, 1.85, 0.75) * tracking
            + 0.85 * progress * walking
            + 0.50 * shell_score * squatting + 0.25 * (anchored + angular_still) * (~walking & ~recovering)
            + 0.20 * turning + 0.22 * upper_score - 0.03 * effort - 0.18 * smoothness
            - torch.where(walking | squatting | recovering, 0.025, 0.12) * nominal_error
        )
        if self.squat_hold:
            depth = (shell_drop / .195).clamp(0., 1.)
            rise = ((height - self.stand_com + .132) / .132).clamp(0., 1.)
            head = torch.exp(-(current[:, 6] - neck_request[:, 0]).square() / .08**2)
            after_hold = (self.task_mode == 0) & (self.age > 80)
            reward += .9 * depth * squatting + .9 * rise * after_hold + .35 * head * squatting
        if hasattr(world.spec, "hard_ranges"):
            positions = current[:, 6:24] + self.actions.neutral
            lower, upper = self.hard_ranges
            range_excess = torch.maximum(lower - positions, positions - upper).clamp_min(0.0)
            reward -= 8.0 * range_excess.max(1).values
        if hasattr(world, "forbidden_contact"):
            reward -= 0.75 * world.forbidden_contact.float() * ~recovering
        if hasattr(world, "transport_reward"):
            reward = reward + world.transport_reward() * (self.task_mode == 4)
        fallen = ((up < 0.30) | (height < self.stand_com - 0.21)) & ~recovering
        invalid = world.invalid | ~torch.isfinite(reward)
        if self.support is not None:
            healthy = walking & ~invalid & ~fallen & (up > .90) & (range_excess.max(1).values <= .001)
            support_progress, self.last_support_touchdown = self.support.step(
                world.torso_com, world.foot_pos, world.foot_force, self.com_heading,
                self.command[:, 5], healthy,
            )
            # A verified full safe teacher step earns about one second of tracking reward.
            reward += 24.0 * support_progress
        if self.squat_reference is not None:
            goals, rise_phase = self.squat_reference.goals(
                self.gait_case, self.task_mode, self.age, self.command_age, self.squat_seeded,
            )
            measured = torch.cat((world.qpos.index_select(1, self.qpos_adr[6:]),
                                  height[:, None], shell_drop[:, None]), dim=1)
            ref, joint_error, com_error, shell_error = self.squat_reference.score(measured, goals, rise_phase)
            healthy = ~(invalid | fallen)
            ref = torch.where(healthy, ref, 0.)
            reward += ref
            self.reference_metrics = torch.stack((
                ref.sum(),
                torch.where(rise_phase & healthy, joint_error, 0.).sum(),
                torch.where(rise_phase & healthy, com_error, 0.).sum(),
                torch.where(rise_phase & healthy, shell_error, 0.).sum(),
                (rise_phase & healthy).sum().float(),
            ))
        self.last_invalid = invalid
        self.last_fall = fallen & ~invalid
        terminal = invalid | fallen
        timeout = (self.age >= EPISODE_STEPS) & ~terminal
        reward = torch.where(terminal, -3.0, reward)
        # Save the terminal observation before resetting for correct timeout bootstrap.
        before_reset = self.observe()
        done = terminal | timeout
        if self.curriculum in ("walk", "run", "squat"):
            interval = 200
            if self.curriculum == "run":
                initial_stand = self.age <= 40
                stand_interval = torch.where(initial_stand, 40, 150)
                interval = torch.where(walking, 400, stand_interval)
            if self.curriculum == "squat":
                stand_interval = torch.where(self.age <= 80, 80, 160)
                interval = torch.where(squatting, 300, stand_interval)
                if self.squat_hold:
                    pause = torch.where(self.squat_seeded, 150, 300)
                    stand_interval = torch.where(self.age <= 80, 80, EPISODE_STEPS + 1)
                    interval = torch.where(squatting, pause, stand_interval)
            resample = (self.command_age >= interval) & ~done
            self.sample_commands(resample)
            self.command_age.masked_fill_(resample, 0)
            if self.curriculum == "squat":
                look_time = (self.command_age * CONTROL_DT - 2.5).clamp_min(0.0)
                self.command[:, 8] = (0.262 * self.look_sign * torch.sin(3.0 * look_time)
                                      * (self.task_mode == 2))
                if self.squat_hold:
                    initial_hold = self.squat_seeded & (self.task_mode == 2)
                    held_time = self.command_age * CONTROL_DT
                    blend = (held_time / .50).clamp(0., 1.)
                    wave = .262 * self.look_sign * torch.sin(3.0 * held_time)
                    holding_look = self.squat_look_start * (1.-blend) + wave * blend
                    self.command[:, 8] = torch.where(initial_hold, holding_look, self.command[:, 8])
        self.reset(done)
        if self.squat_depth_ramp:
            self.update_squat_depth_request()
        return self.observe(), before_reset, reward, done, timeout

    def snapshot(self):
        keys = ("history", "command", "age", "command_age", "task_mode", "stand_com", "previous_action",
                "anchor", "look_sign", "com_world", "com_heading", "velocity_ema")
        state = {"world": self.world.snapshot(), "random": self.random.get_state(),
                 **{key: getattr(self, key).clone() for key in keys}}
        if self.support is not None:
            state["support"] = self.support.snapshot()
        if self.squat_hold:
            for field in ("squat_seeded", "squat_look_start"):
                state[field] = getattr(self, field).clone()
        return state

    def restore(self, snapshot):
        self.world.restore(snapshot["world"])
        self.random.set_state(snapshot["random"].cpu())
        if self.support is not None:
            self.support.restore(snapshot["support"])
        for key, value in snapshot.items():
            if key not in ("world", "random", "support"):
                setattr(self, key, value.to(self.device))


def scale_stable_exploration(actor, actions, curriculum):
    span = (actions.delta_limit if hasattr(actions, "delta_limit")
            else torch.maximum(actions.negative_span, actions.positive_span))
    scale = 0.0005 if curriculum == "squat" and hasattr(actions, "delta_limit") else 0.002
    std_rad = torch.full_like(span, scale)
    if not hasattr(actions, "delta_limit"):
        std_rad[6:] = {"walk": 0.006, "run": 0.010}.get(curriculum, 0.002)
    normalized = (std_rad / span).clamp(0.0003, 0.60)
    with torch.no_grad():
        actor.distribution.log_std_param.copy_(normalized.log())


def initialize_scratch_normalizer(actor):
    normalizer = actor.obs_normalizer
    first_frame = torch.tensor(
        [0.10] * 3 + [0.50] * 3 + [0.50] * N_JOINTS
        + [2.0] * N_JOINTS + [0.25] * N_JOINTS,
    )
    command_std = torch.tensor(
        [1.0] * 5 + [0.50, 0.25, 0.50] + [0.25] * 8 + [0.50] * 6 + [1.0, 1.0],
    )
    std = torch.cat((first_frame.repeat(HISTORY), command_std))
    with torch.no_grad():
        normalizer._std.copy_(std)
        normalizer._var.copy_(std.square())
        normalizer._mean[0, 2:HISTORY * len(first_frame):len(first_frame)] = -1.0


def build_ppo(task, config, bc):
    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"Training requires rsl-rl-lib=={RSL_VERSION}")
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    if config.transitions % task.num_envs or config.transitions % 4:
        raise ValueError("Transitions per update must be divisible by both the environment count and 4")
    steps = config.transitions // task.num_envs
    observations = task.observe()
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    kwargs = {"hidden_dims": (512, 256, 128), "activation": "elu", "obs_normalization": True}
    # The wide hip ROM would turn 0.16 normalized exploration into
    # about 26 degrees of first-step noise and collapse the real stand.
    initial_std = 0.035 if bc else (0.055 if config.curriculum in ("stand", "squat") else 0.09)
    actor = MLPModel(
        observations, groups, "actor", N_JOINTS, **kwargs,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": initial_std,
                          "std_type": "log", "std_range": (0.0003 if config.stable_stance else 0.01, 0.60)},
    )
    critic = MLPModel(observations, groups, "critic", 1, **kwargs)
    actor_last_linear = [layer for layer in actor.mlp.modules() if isinstance(layer, torch.nn.Linear)][-1]
    if config.stable_stance:
        torch.nn.init.zeros_(actor_last_linear.weight)
        scale_stable_exploration(actor, task.actions, config.curriculum)
        if not bc:
            initialize_scratch_normalizer(actor)
    else:
        torch.nn.init.uniform_(actor_last_linear.weight, -1e-3, 1e-3)
    torch.nn.init.zeros_(actor_last_linear.bias)
    storage = RolloutStorage(
        "rl", task.num_envs, steps, observations, (N_JOINTS,), str(task.device),
    )
    return PPO(
        actor, critic, storage, num_learning_epochs=5, num_mini_batches=4,
        clip_param=0.2, gamma=0.99, lam=0.95, desired_kl=0.01, entropy_coef=0.004,
        learning_rate=1e-4 if bc else 3e-4, device=str(task.device),
    )


def teacher_data(path, task):
    with np.load(path, allow_pickle=False) as teacher:
        arrays = {key: teacher[key] for key in ("qpos", "qvel", "targets", "command")}
    size = len(arrays["targets"])
    widths = {"qpos": task.world.qpos.shape[1], "qvel": task.world.qvel.shape[1],
              "targets": N_JOINTS, "command": COMMAND_DIM}
    for key, values in arrays.items():
        required = size + int(key in ("qpos", "qvel"))
        if size < 8 or values.shape != (required, widths[key]) or not np.isfinite(values).all():
            raise ValueError(f"Malformed teacher array {key}: {values.shape}")
    command = array(arrays["command"], task.device)
    if not bool(((command[:, :5] == 0) | (command[:, :5] == 1)).all() and
                (command[:, :5].sum(1) == 1).all()):
        raise ValueError("Teacher commands require one active mode")
    targets = array(arrays["targets"], task.device)
    encoded = task.actions.encode(targets)
    if not torch.allclose(task.actions(encoded), targets, atol=1e-5, rtol=1e-5):
        raise ValueError("Teacher targets exceed the R3 plant command contract")
    if task.actions.stable_stance:
        encoded = task.actions.encode(task.actions(encoded, command))
    previous = torch.cat((encoded.new_zeros(1, N_JOINTS), encoded[:-1]))
    frame = student_frame(
        array(arrays["qpos"][:-1], task.device), array(arrays["qvel"][:-1], task.device),
        previous, task.qpos_adr, task.qvel_adr, task.actions.neutral,
    )
    indices = (torch.arange(size, device=task.device)[:, None] -
               torch.arange(HISTORY - 1, -1, -1, device=task.device)[None, :]).clamp_min(0)
    obs = observation(frame[indices], command)
    if task.gait_bank is not None:
        encoded = task.actions.encode_delta(targets, previous)
    return obs, encoded


def clone_teacher(ppo, task, files, epochs):
    if epochs < 1:
        raise ValueError("Behavior cloning requires at least one epoch")
    samples, targets = zip(*(teacher_data(path, task) for path in files), strict=True)
    obs, target = torch.cat(samples), torch.cat(targets)
    first_held = len(obs) - (len(samples[-1]) if len(files) > 1 else max(2, len(obs) // 5))
    training, validation = obs[:first_held], obs[first_held:]
    actor = ppo.actor

    def batch(x):
        return TensorDict({"actor": x}, batch_size=[len(x)], device=task.device)

    actor.update_normalization(batch(training))
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    best_error = float("inf")
    best_state = None
    for _ in range(epochs):
        ids = torch.randperm(len(training), device=task.device)
        for selected in ids.split(256):
            prediction = actor(batch(training[selected]))
            # Optimize radians so narrow and wide channels are scaled by their real motion.
            command = training[selected, -COMMAND_DIM:]
            expected = target[selected]
            if task.gait_bank is not None:
                loss = ((prediction - expected) * task.actions.delta_limit).square().mean()
            else:
                loss = (task.actions(prediction, command) - task.actions(expected, command)).square().mean()
            if task.actions.stable_stance and task.gait_bank is None:
                # Supply a gradient on unilateral joints even when the current
                # raw output lies on the zero-width side of neutral.
                span = torch.where(expected < 0, task.actions.negative_span, task.actions.positive_span)
                span = torch.where(expected == 0,
                                   torch.maximum(task.actions.positive_span, task.actions.negative_span), span)
                loss = loss + 0.10 * ((prediction - expected) * span).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            command = validation[:, -COMMAND_DIM:]
            raw = actor(batch(validation))
            if task.gait_bank is not None:
                prediction = task.actions.from_observation(raw, validation)
                target_q = task.actions.from_observation(target[first_held:], validation)
            else:
                prediction = task.actions(raw, command)
                target_q = task.actions(target[first_held:], command)
            degrees = (prediction - target_q).square().mean().sqrt().rad2deg().item()
        if degrees < best_error:
            best_error = degrees
            best_state = {key: value.clone() for key, value in actor.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Behavior cloning produced no finite candidate")
    actor.load_state_dict(best_state)
    return {"examples": len(training), "held_examples": len(validation),
            "trajectory_holdout": len(files) > 1, "target_rmse_degrees": best_error}


def atomic_save(data, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with staging.open("wb") as handle:
            torch.save(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def fingerprint(path):
    with Path(path).open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(world, config, output, teacher=None, reset_bank=None, resume=None, warm_start=None,
          incremental_manifest=None):
    """Train up to a total update count and atomically checkpoint the full continuation state."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if resume and warm_start:
        raise ValueError("Choose exact resume or actor warm-start")
    if config.updates < 1 or config.transitions < 4:
        raise ValueError("Training needs positive updates and at least four transitions")
    teacher = tuple(teacher or ())
    if not 0 <= config.gait_bank_probability <= 1:
        raise ValueError("Gait bank probability must be in [0, 1]")
    manifest = json.loads(Path(incremental_manifest).read_text()) if incremental_manifest else None
    seed_actor = manifest.get("seed_actor_checkpoint") if manifest else None
    if manifest and manifest.get("profile") == "squat" and (teacher or warm_start):
        raise ValueError("Low-hold squat accepts actor initialization only from its hash-pinned manifest")
    if seed_actor is not None:
        if manifest.get("profile") != "squat" or "tracked_reference" not in manifest:
            raise ValueError("A squat actor seed requires the tracked low-hold squat profile")
        # Exact continuation restores the learned actor/critic/optimizer once.
        # The originally pinned seed is never re-applied on --resume.
        if not resume:
            warm_start = Path(seed_actor["path"])
            if fingerprint(warm_start) != seed_actor["sha256"]:
                raise ValueError("Squat actor seed differs from its pinned checkpoint")

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    task = Task(world, config.curriculum, reset_bank, stable_stance=config.stable_stance,
                incremental_manifest=manifest, gait_bank_probability=config.gait_bank_probability)
    task.initialize(config.seed)
    ppo = build_ppo(task, config, bool(teacher or warm_start))
    contract = {
        "observation_abi": ABI_VERSION, "joint_names": tuple(world.spec.names),
        "frame_layout": ["body_gravity_xyz", "body_gyro_rad_s_xyz",
                         "joint_position_offset_rad", "joint_velocity_rad_s", "previous_normalized_target"],
        "history_depth": HISTORY, "history_order": "oldest_first",
        "command_ranges": np.asarray(world.spec.command_ranges).tolist(),
        "neutral": np.asarray(world.spec.neutral).tolist(),
    }
    if config.stable_stance:
        contract["beak_gate"] = BEAK_GATE
        contract["actor_normalization"] = {
            "mode": "frozen_after_calibration", "epsilon": ppo.actor.obs_normalizer.eps,
        }
    if manifest:
        from .incremental import ACTION_FIELD
        contract[ACTION_FIELD] = manifest[ACTION_FIELD]
    setup = {
        "rsl_rl": RSL_VERSION, "config": asdict(config),
        "num_envs": task.num_envs, "contract": contract,
        "reset_bank_sha256": fingerprint(reset_bank) if reset_bank else None,
        "trainer_sha256": fingerprint(__file__),
        "plant_backend": getattr(world, "backend", type(world).__name__),
    }
    if manifest:
        setup["incremental_manifest_sha256"] = fingerprint(incremental_manifest)
    if seed_actor is not None:
        setup["seed_actor_checkpoint_sha256"] = seed_actor["sha256"]
    iteration = 0
    bc_stats = None
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        previous = checkpoint["setup"]
        applicable = ("seed", "curriculum", "transitions")
        if (any(setup[key] != previous[key] for key in (
                "rsl_rl", "num_envs", "contract", "reset_bank_sha256", "trainer_sha256", "plant_backend"))
            or any(previous["config"][key] != setup["config"][key] for key in applicable)
            or (manifest and (previous.get("incremental_manifest_sha256") != setup["incremental_manifest_sha256"]
                              or previous["config"].get("gait_bank_probability") != config.gait_bank_probability))):
            raise ValueError("Continuation requires the same trainer, plant, contract, seed, curriculum, bank, and batch geometry")
        ppo.load(checkpoint["ppo"], load_cfg=None, strict=True)
        ppo.learning_rate = checkpoint["learning_rate"]
        task.restore(checkpoint["task"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if task.device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["device_rng"], task.device)
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        iteration = checkpoint["iteration"]
        bc_stats = checkpoint["bc"]
        if config.updates <= iteration:
            raise ValueError(f"Resume --updates must exceed checkpoint update {iteration}")
    else:
        if warm_start:
            checkpoint = torch.load(warm_start, map_location="cpu", weights_only=False)
            source_contract = checkpoint["setup"]["contract"]
            reset_readout = False
            if seed_actor is not None:
                provenance = checkpoint.get("provenance", {})
                if (source_contract != contract or checkpoint["setup"]["rsl_rl"] != RSL_VERSION
                    or provenance.get("onnx_sha256") != seed_actor["onnx_sha256"]):
                    raise ValueError("Squat actor seed has a different contract, RSL version or ONNX provenance")
            if source_contract != contract:
                if not manifest or source_contract != {k: v for k, v in contract.items() if k != ACTION_FIELD}:
                    raise ValueError("Warm-start actor has a different observation or target contract")
                reset_readout = True
            ppo.load(checkpoint["ppo"], load_cfg={"actor": True}, strict=True)
            if reset_readout:
                last = [layer for layer in ppo.actor.mlp.modules() if isinstance(layer, torch.nn.Linear)][-1]
                torch.nn.init.zeros_(last.weight)
                torch.nn.init.zeros_(last.bias)
            if config.stable_stance:
                scale_stable_exploration(ppo.actor, task.actions, config.curriculum)
            if seed_actor is not None:
                print(json.dumps({"event": "squat_actor_initialization", "sha256": seed_actor["sha256"],
                                  "normalization_count": int(ppo.actor.obs_normalizer.count)}), flush=True)
        if teacher:
            bc_stats = clone_teacher(ppo, task, teacher, config.bc_epochs)
            bc_stats["teacher_files_sha256"] = {str(path): fingerprint(path) for path in teacher}
            print(json.dumps({"event": "bc", **bc_stats}), flush=True)

    ppo.train_mode()
    if config.stable_stance:
        ppo.actor.obs_normalizer.eval()
    obs = task.observe()
    rollout_steps = ppo.storage.num_transitions_per_env
    start = perf_counter()
    for update in range(iteration + 1, config.updates + 1):
        total_reward = torch.zeros((), device=task.device)
        total_dones = torch.zeros((), device=task.device)
        fault_counts = torch.zeros(3, dtype=torch.long, device=task.device)
        reference_totals = torch.zeros(5, device=task.device)
        with torch.no_grad():
            for _ in range(rollout_steps):
                actions = ppo.act(obs)
                obs, terminal_obs, reward, done, timeout = task.step(actions)
                bootstrap = ppo.critic(terminal_obs).squeeze(-1)
                ppo.process_env_step(obs, reward + ppo.gamma * bootstrap * timeout, done, {})
                total_reward += reward.sum()
                total_dones += done.sum()
                if config.stable_stance:
                    fault_counts += torch.stack((task.last_invalid.sum(), task.last_fall.sum(), timeout.sum()))
                if task.squat_reference is not None:
                    reference_totals += task.reference_metrics
            ppo.compute_returns(obs)
        losses = ppo.update()
        result = {
            "event": "update", "update": update, "transitions": update * config.transitions,
            "mean_reward": total_reward.item() / config.transitions,
            "episodes_ended": int(total_dones.item()), "learning_rate": ppo.learning_rate,
            "seconds": perf_counter() - start, **losses,
        }
        if config.stable_stance:
            result.update(zip(("plant_invalid", "fallen", "timeouts"), fault_counts.tolist(), strict=True))
        if task.squat_reference is not None:
            ref, joint, com, shell, count = reference_totals.tolist()
            denominator = max(count, 1.)
            result.update(reference_reward_mean=ref / config.transitions, reference_rise_steps=int(count),
                          reference_rise_leg_rms_rad=joint / denominator,
                          reference_rise_com_error_m=com / denominator,
                          reference_rise_shell_error_m=shell / denominator)
        if not all(np.isfinite(value) for key, value in result.items() if key != "event"):
            raise RuntimeError(f"Nonfinite PPO result at update {update}: {result}")
        print(json.dumps(result), flush=True)
        with (output / "training.jsonl").open("a") as handle:
            handle.write(json.dumps(result) + "\n")
        if update % CHECKPOINT_INTERVAL == 0 or update == config.updates:
            checkpoint = {
                "setup": setup, "iteration": update, "ppo": ppo.save(),
                "task": task.snapshot(), "learning_rate": ppo.learning_rate, "bc": bc_stats,
                "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(),
                "device_rng": torch.cuda.get_rng_state(task.device) if task.device.type == "cuda" else None,
            }
            path = output / f"update_{update:06d}.pt"
            atomic_save(checkpoint, path)
            print(json.dumps({"event": "checkpoint", "path": str(path)}), flush=True)
    if config.export:
        destination = output / "actor.onnx"
        error = export_actor(ppo.actor, task.actions, destination, obs["actor"])
        deployment = {
            "contract": contract, "command_layout": COMMAND_NAMES, "mode_layout": MODES,
            "control_period_s": CONTROL_DT, "checkpoint_update": config.updates,
            "command_units": {
                "body_vx": "m/s", "body_vy": "m/s", "body_yaw_rate": "rad/s",
                "look_yaw": "rad", "crouch_depth": "m",
                "upper_joint_offsets": "rad", "relative_object_xyz": "m",
                "relative_zone_xyz": "m",
            },
            "onnx_sha256": fingerprint(destination), "onnx_torch_max_abs_rad": error,
        }
        (output / "actor_contract.json").write_text(json.dumps(deployment, indent=2) + "\n")
        print(json.dumps({"event": "onnx", "path": str(destination), **deployment}), flush=True)
    return path


def main():
    from .gpu import VectorWorld

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--curriculum", choices=CURRICULA, default="stand")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--scene")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, action="append")
    parser.add_argument("--bc-epochs", type=int, default=40)
    parser.add_argument("--reset-bank", type=Path)
    parser.add_argument("--incremental-manifest", type=Path)
    parser.add_argument("--gait-bank-probability", type=float, default=0.75)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--stable-stance", action="store_true",
                        help="Protect unrequested A5 and freeze calibrated actor observations")
    args = parser.parse_args()
    config = Config(
        updates=args.updates, seed=args.seed, curriculum=args.curriculum,
        bc_epochs=args.bc_epochs, export=not args.no_export, stable_stance=args.stable_stance,
        gait_bank_probability=args.gait_bank_probability,
    )
    world = VectorWorld(args.num_envs, device=args.device, backend=args.backend, seed=args.seed, scene=args.scene)
    train(world, config, args.output, args.teacher, args.reset_bank, args.resume, args.warm_start,
          incremental_manifest=args.incremental_manifest)


if __name__ == "__main__":
    main()
