"""Forward speed specialist on the unchanged native R3 plant and actor ABI."""

from __future__ import annotations

import math

import torch

from .fast_brake_task import ARCHIVE_FIELDS, ArchivedStarts, Pool, apply_archive_rows, public_to_internal
from .fast_run_refine import YAW_COMMAND, YAW_LIMIT, YAW_OBS, actor_yaw_request, imu_yaw_increment
from .fast_task import (
    CMD, FORBIDDEN_N, PHYSICS_DT, POLICY_DT, ROM_STRICT_RAD, SELF_STRICT_M, SUBSTEPS,
    VELOCITY, FastVelocityTask, _finite, _rotate_xy, _yaw,
)
from .plant import OUTPUT

ROOT = OUTPUT / "fast_gpu_20261203"
SPEEDS = (.60, .70, .80, .90, 1.00)
SUPPORT_N = 10.
SUPPORT_SOLVES = 4
ARCHIVE_SHARE = .90
LONG_SHARE = .04


def load_speed_bank(spec, root=ROOT, parent_path=None):
    """Verify the named walking/running archive, optionally adding the explicit parent."""
    from pathlib import Path

    from .fast_brake_train import archive_items
    from .fast_train import read_publication
    from .plant import digest

    def sources():
        parent = Path(parent_path).resolve(strict=True) if parent_path else None
        for meta, saved in archive_items(Path(root)):
            if parent is not None and Path(meta["checkpoint"]).resolve() == parent:
                parent = None
            yield meta, saved
        if parent is not None:
            receipt = parent.with_name(parent.name.replace("update_", "policy_", 1)).with_suffix(".json")
            publication = read_publication(receipt)
            if publication is None or publication[1] != parent or publication[0]["skill"] != "run":
                raise ValueError("Specialist archive parent must have a verified run publication")
            meta = publication[0]
            saved = torch.load(parent, map_location="cpu", weights_only=False)
            if (saved["update"] != meta["checkpoint_update"] or saved["task"]["skill"] != "run"
                    or digest(parent) != meta["checkpoint_sha256"]):
                raise ValueError("Specialist archive parent changed or has a different skill")
            yield {"skill": "run", "update": saved["update"], "checkpoint": str(parent),
                   "checkpoint_sha256": meta["checkpoint_sha256"], "actor_sha256": meta["actor_sha256"]}, saved

    return ArchivedStarts(sources(), spec)


class ForwardArchive:
    """One mixed-world gather for the prevalidated native reset rows."""

    def __init__(self, bank, dev):
        self.summary = bank.summary()
        pools = [bank.pools[(case, source)] for case in range(4) for source in range(2, 6)]
        states = [pool.state for pool in pools]
        selections, offset = [], 0
        for pool in pools:
            qpos = pool.state["integration"]["qpos"]
            forward = _rotate_xy(pool.state["actor"]["instant_velocity"][:, :2], -_yaw(qpos[:, 3:7]))
            suitable = (forward[:, 0] >= .10) & (forward[:, 0] > forward[:, 1].abs())
            if not suitable.any():
                suitable = forward[:, 0] > 0.
            if not suitable.any():
                raise ValueError("An archive mass/heat and side pool has no real forward support row")
            selections.append(suitable.nonzero().flatten() + offset)
            offset += len(qpos)
        self.counts = torch.tensor([len(ix) for ix in selections], device=dev)
        self.table = torch.nn.utils.rnn.pad_sequence(selections, batch_first=True).to(dev)
        state = {group: {key: torch.cat([obj[group][key] for obj in states]).to(dev)
                         for key in fields} for group, fields in states[0].items()}
        provenance = torch.cat([pool.provenance for pool in pools]).to(dev)
        self.pool = Pool(state, provenance, ())

    def draw(self, case, random):
        category = 2 * (random[:, 0] < .80).long() + (random[:, 1] < .5).long()
        pool = case * 4 + category
        return self.table[pool, (random[:, 2] * self.counts[pool]).long()]


class SupportProgress:
    """Attest alternating load and account for distance only once per transfer.

    Contact timing is counted in solved 5 ms samples. COM coordinates and
    approach/exit speeds use actual adjacent 20 ms readbacks.
    """

    def __init__(self, n, device):
        self.side = torch.full((n,), -1, device=device, dtype=torch.long)
        self.candidate = self.side.clone()
        self.streak = torch.zeros_like(self.side)
        self.elapsed = torch.zeros_like(self.side)
        self.boundary_elapsed = torch.zeros_like(self.side)
        self.anchor = torch.zeros(n, 2, device=device)
        self.slip = torch.zeros(n, device=device)
        self.approach = torch.zeros_like(self.slip)

    @property
    def buffers(self):
        return vars(self)

    def reset(self, indices):
        self.side[indices] = self.candidate[indices] = -1
        self.streak[indices] = self.elapsed[indices] = 0
        self.boundary_elapsed[indices] = 0
        self.anchor[indices] = 0.
        self.slip[indices] = self.approach[indices] = 0.

    def update(self, loads, slips, valid, current_com, previous_velocity,
               current_velocity, heading, requested):
        forward = torch.stack((heading.cos(), heading.sin()), dim=1)
        entering = (previous_velocity * forward).sum(1)
        exiting = (current_velocity * forward).sum(1)
        events = torch.zeros_like(self.side)
        distance = torch.zeros_like(self.slip)
        duration = torch.zeros_like(self.slip)
        slip_total = torch.zeros_like(self.slip)
        losses = torch.zeros_like(self.slip)
        loss_cost = torch.zeros_like(self.slip)
        slip_rate = (loads * (slips - .012).clamp_min(0.)).sum(2) / loads.sum(2).clamp_min(1.)
        dominant = loads.argmax(2)
        confirmation = (loads.amax(2) > SUPPORT_N) & (loads[..., 0] != loads[..., 1]) & valid
        self.boundary_elapsed.add_(1)
        # A new confirmed support anchors its following transfer at a measured
        # COM boundary. There can be at most one new confirmation per 20 ms.
        for i in range(SUBSTEPS):
            support = torch.where(confirmation[:, i], dominant[:, i], -1)
            continuing = (support == self.candidate) & (support >= 0)
            self.streak.copy_(torch.where(support < 0, 0, torch.where(continuing, self.streak + 1, 1)))
            self.approach.copy_(torch.where((support >= 0) & ~continuing, entering, self.approach))
            self.candidate.copy_(support)
            self.elapsed.add_(1)
            self.slip.add_(slip_rate[:, i] * PHYSICS_DT)
            acquired = (self.streak == SUPPORT_SOLVES) & (support != self.side)
            transfer = acquired & (self.side >= 0)
            seconds = self.elapsed * PHYSICS_DT
            # True COM is sampled only at control boundaries. Do not credit
            # more than either the supported or the measured-position window.
            position_seconds = torch.minimum(seconds, self.boundary_elapsed * POLICY_DT)
            signed = ((current_com - self.anchor) * forward).sum(1)
            advance = (signed - self.slip).clamp_min(0.).minimum(requested * position_seconds)
            lost = (self.approach - exiting).clamp_min(0.)
            events += transfer
            distance += torch.where(transfer, advance, 0.)
            duration += torch.where(transfer, seconds, 0.)
            slip_total += torch.where(transfer, self.slip, 0.)
            losses += torch.where(transfer, lost, 0.)
            loss_cost += torch.where(transfer, (lost / requested).clamp_max(1.)
                                      * (advance / requested), 0.)
            self.side.copy_(torch.where(acquired, support, torch.where(valid[:, i], self.side, -1)))
            self.anchor.copy_(torch.where(acquired[:, None], current_com, self.anchor))
            self.elapsed.masked_fill_(acquired | ~valid[:, i], 0)
            self.boundary_elapsed.masked_fill_(acquired | ~valid[:, i], 0)
            self.slip.masked_fill_(acquired | ~valid[:, i], 0.)
        return events, distance, duration, slip_total, losses, loss_cost


class SpeedTask(FastVelocityTask):
    """Only the forward run network trains here; stand and braking are external skills."""

    specialist_fields = ("imu_estimated", "imu_reference", "long_episode", "start_source", "starts_sampled")

    def __init__(self, world, bank, *, speed_min=.60, speed_max=1.0, seed=17):
        low, high = float(speed_min), float(speed_max)
        if not (math.isfinite(low) and math.isfinite(high) and 0. < low <= high):
            raise ValueError("The requested speed interval must be positive, finite and ordered")
        if world.grouped or len(world.groups) != 1 or world.groups[0].identity != bank.group_identity:
            raise ValueError("Use the same mixed FastWorld layout, capacities and native sources as the archive")
        self.speed_min, self.speed_max = low, high
        self.speed_values = tuple(sorted({low, high, *(v for v in SPEEDS if low <= v <= high)}))
        labels = tuple(f"vx{round(100 * v):03d}" for v in self.speed_values)
        if len(set(labels)) != len(self.speed_values):
            raise ValueError("Requested interval endpoints must round to distinct 0.01 m/s speed bins")
        self.speed_buckets = ("idle", *labels)
        self.specialist_progress = 0.
        self._initializing = True
        device = torch.device(world.device)
        n = world.num_envs
        self.archive = ForwardArchive(bank, device)
        self.speed_templates = torch.tensor(self.speed_values, device=device)
        self.case = torch.arange(n, device=device) // (n // 4)
        self._internal = public_to_internal(n).to(device)
        self.imu_estimated = torch.zeros(n, device=device)
        self.imu_reference = torch.zeros_like(self.imu_estimated)
        self.long_episode = torch.zeros(n, device=device, dtype=torch.bool)
        self.start_source = torch.full((n, 3), -1, device=device, dtype=torch.long)
        self.starts_sampled = torch.zeros(2, device=device, dtype=torch.long)
        self.support = SupportProgress(n, device)
        super().__init__(world, skill="run", seed=seed)
        self._initializing = False
        self.buckets = self.speed_buckets
        self.sampled = torch.bincount(self.bucket, minlength=len(self.buckets))
        self.run_speed_cap = self.speed_max

    def set_run_speed_cap(self, speed):
        if float(speed) != self.speed_max:
            raise ValueError("Speed interval belongs to the specialist fork configuration")
        self.run_speed_cap = self.speed_max

    def set_specialist_progress(self, fraction):
        fraction = float(fraction)
        if not 0. <= fraction <= 1.:
            raise ValueError("Speed specialist progress must be in [0, 1]")
        self.specialist_progress = fraction

    def specialist_metadata(self):
        return {
            "recipe": "r3_forward_speed_specialist_v1", "requested_speed_interval_m_s": [self.speed_min, self.speed_max],
            "speed_templates_m_s": self.speed_values, "standing_reset_share": 1. - ARCHIVE_SHARE,
            "archive": self.archive.summary, "archive_run_fraction": .80,
            "archive_reset": "native integration, drive, sensors, history and issued targets copied unchanged",
            "long_episode_share": LONG_SHARE, "short_duration_s": [8., 16.], "long_duration_s": [60., 90.],
            "course_controller": {"previous_body_imu_only": True, "gain_per_s": 1.,
                                  "yaw_request_limit_rad_s": YAW_LIMIT, "fixed_user_course": True},
            "support": {"normal_force_n": SUPPORT_N, "confirmation_substeps": SUPPORT_SOLVES,
                        "credit": "positive fixed-course COM distance less loaded skid, capped by speed times elapsed",
                        "landing_loss": "pre-dominance to confirmed-load actual COM speed loss",
                        "flight_credit": "none; phase is diagnostic"},
        }

    def _sample_segments(self, indices, initial=False):
        draw = self._draw(len(indices), 3)
        # Leave most mass within the established envelope. Every configured
        # speed is sampled and the higher-speed tail grows gradually.
        p = self.specialist_progress
        weights = []
        for speed in self.speed_values:
            if speed <= .60:
                weights.append(.34 - .12 * p)
            elif speed <= .70:
                weights.append(.35 - .06 * p)
            elif speed <= .80:
                weights.append(.24 + .04 * p)
            else:
                weights.append(.07 + .14 * p)
        threshold = draw.new_tensor(weights).cumsum(0)
        sampled = (draw[:, :1] >= threshold[:-1] / threshold[-1]).sum(1)
        self.bucket[indices] = sampled + 1
        self.request[indices] = 0.
        self.request[indices, 0] = self.speed_templates[sampled]
        self.long_episode[indices] = draw[:, 1] < LONG_SHARE
        duration = torch.where(self.long_episode[indices], 60. + 30. * draw[:, 2], 8. + 8. * draw[:, 2])
        self.age[indices] = self.elapsed[indices] = 0
        self.deadline[indices] = self.remaining[indices] = (duration / POLICY_DT).round().long()
        self.desired_yaw[indices] = _finite(_yaw(self.world.qpos[indices, 3:7]))
        self.imu_estimated[indices] = self.imu_reference[indices] = 0.
        self.motion_ticks[indices] = self.settled_ticks[indices] = 0
        self.stop_from_motion[indices] = self.upper_enabled[indices] = False
        self.push_start[indices] = self.yaw_pulse_ticks[indices] = 0
        self.push_force[indices] = 0.
        self.support.reset(indices)
        self.sampled.add_((self.bucket[indices, None] == torch.arange(len(self.sampled),
                                                                      device=self.dev)).sum(0))

    def _write_command(self):
        self.command.zero_()
        self.command[:, CMD["velocity"]] = 1.
        self.command[:, VELOCITY] = self.request

    def reset(self, mask):
        if self._initializing:
            super().reset(mask)
            return
        indices = mask.nonzero().flatten()
        if not len(indices):
            return
        draw = self._draw(len(indices), 4)
        archived = draw[:, 0] < ARCHIVE_SHARE
        stationary = mask.clone()
        stationary[indices] = ~archived
        super().reset(stationary)
        standing = indices[~archived]
        self.start_source[standing] = -1
        self.starts_sampled[0] += len(standing)
        chosen = indices[archived]
        if len(chosen):
            rows = self.archive.draw(self.case[chosen], draw[archived, 1:])
            pool = self.archive.pool
            apply_archive_rows(self.world.groups[0], self._internal[chosen], pool, rows)
            self.world._read()
            for key in ARCHIVE_FIELDS:
                getattr(self, key)[chosen] = pool.state["actor"][key][rows]
            self.start_source[chosen] = pool.provenance[rows]
            self.starts_sampled[1] += len(chosen)
            self.air_ticks[chosen] = self.stance_ticks[chosen] = 0
            self.landing_side[chosen] = -1
            self._sample_segments(chosen)

    def actor_obs(self):
        obs = super().actor_obs()
        obs[:, YAW_OBS] = actor_yaw_request(self.command[:, YAW_COMMAND], self.imu_estimated, self.imu_reference)
        return obs

    @torch.no_grad()
    def step(self, raw):
        self._previous_imu = self.history[:, -1, :6]
        self._prior_velocity = self.instant_velocity[:, :2].clone()
        self._policy_yaw_request = actor_yaw_request(self.command[:, YAW_COMMAND],
                                                   self.imu_estimated, self.imu_reference)
        return super().step(raw)

    def _contacts(self, loaded, clearance, healthy):
        world = self.world
        eligible = ((world.rom_excess <= ROM_STRICT_RAD) & (world.forbidden <= FORBIDDEN_N)
                    & (world.self_pen >= SELF_STRICT_M) & (world.substep_overflow == 0)
                    & healthy[:, None])
        self._transfers = self.support.update(
            _finite(world.foot_load).clamp_min(0.), _finite(world.slip_speed).clamp_min(0.),
            eligible, _finite(world.torso_com[:, :2]), self._prior_velocity,
            self.instant_velocity[:, :2], self.desired_yaw, self.request[:, 0])
        return super()._contacts(loaded, clearance, healthy)

    def _tracking(self, goal, velocity, angular, yaw_error, slip):
        increment, self._imu_valid = imu_yaw_increment(self._previous_imu)
        self.imu_estimated.add_(increment)
        self.imu_reference.add_(goal[:, 2] * POLICY_DT)

        requested = goal[:, 0]
        forward = velocity[:, 0]
        traction = forward - torch.minimum(forward.clamp_min(0.), (slip - .025).clamp_min(0.))
        ratio = (traction / requested).clamp(-1., 1.)
        heading_fit = (-yaw_error.square() / .40**2).exp()
        distance, loss = self._transfers[1], self._transfers[-1]
        # Rates integrate once per tick; the transfer term integrates exactly
        # once per supported distance, independently of how many steps occurred.
        rate = (5.5 * (ratio.clamp_min(0.) * heading_fit + ratio.clamp_max(0.))
                - 1.8 * (velocity[:, 1] / .20).square().clamp_max(4.)
                - .75 * (yaw_error / .50).square().clamp_max(4.)
                - .8 * ((forward - requested).clamp_min(0.) / .20).square().clamp_max(4.)
                + (2.0 * distance / requested * heading_fit - 1.4 * loss) / POLICY_DT)
        error = (velocity - goal[:, :2]).norm(dim=1)
        # The base gait multipliers use progress. Zero leaves all old flight
        # and air-time bonuses disabled while preserving native trace counts.
        return rate, torch.zeros_like(rate), traction, error, (angular[:, 2] - goal[:, 2]).abs()

    def _stats(self, reward, healthy, active, *args):
        stats = super()._stats(reward, healthy, active, *args)
        transfer, distance, seconds, slip, loss, _ = self._transfers
        stats.update(
            support_transfers=transfer.sum(), support_credit_distance_m=distance.sum(),
            support_transfer_seconds=seconds.sum(), support_slip_distance_m=slip.sum(),
            support_landing_speed_loss_m_s=loss.sum(),
            archive_reset_rows=self.starts_sampled[1].clone(),
            stand_reset_rows=self.starts_sampled[0].clone(),
            long_run_ticks=(self.long_episode & healthy).sum(),
            long_run_completed=(self.long_episode & healthy & (self.remaining == 0)).sum(),
            imu_singular_ticks=(~self._imu_valid).sum(),
            imu_saturated_ticks=(self._policy_yaw_request.abs() >= YAW_LIMIT - 1.e-6).sum(),
        )
        self.starts_sampled.zero_()
        world = self.world
        force_loss = 1. - _finite(world.leg_gain).clamp(0., 1.)
        ankle_ratio = _finite(world.ankle_speed).abs() / self.ankle_edge
        columns = torch.stack((healthy.float(), (force_loss > 1.e-5).sum((1, 2)),
                               force_loss.sum((1, 2)), (ankle_ratio >= 1.).sum((1, 2)),
                               transfer.float(), distance), dim=1)
        bins = self.bucket[:, None] == torch.arange(len(self.buckets), device=self.dev)
        totals = bins.float().T @ torch.where(healthy[:, None], columns, 0.)
        for i, label in enumerate(self.buckets[1:], start=1):
            key = f"speed_{label}"
            safe_ticks, limited, loss_sum, edge, contacts, advance = totals[i].unbind()
            stats.update({f"{key}_ticks": stats[f"bucket_{label}_ticks"], f"{key}_safe_ticks": safe_ticks,
                          f"{key}_measured_speed_sum_m_s": stats[f"bucket_{label}_forward_sum_m_s"],
                          f"{key}_leg_limited_solves": limited, f"{key}_gain_loss_sum": loss_sum,
                          f"{key}_ankle_edge_solves": edge, f"{key}_support_transfers": contacts,
                          f"{key}_support_credit_distance_m": advance})
        return stats

    def snapshot(self):
        return {**super().snapshot(), "speed_specialist": {
            "metadata": self.specialist_metadata(), "progress": self.specialist_progress,
            "fields": {name: getattr(self, name).clone() for name in self.specialist_fields},
            "support": {name: value.clone() for name, value in self.support.buffers.items()},
        }}

    def migrate_parent(self, state):
        """Start a new specialist command at the unmodified parent's native boundary."""
        base = {**state, "sampled": torch.zeros_like(self.sampled), "run_speed_cap": self.speed_max}
        super().restore(base)
        self.set_specialist_progress(0.)
        self.starts_sampled.zero_()
        self.start_source.fill_(-1)
        indices = torch.arange(self.world.num_envs, device=self.dev)
        rng = self.random.get_state()
        self._sample_segments(indices)
        self.random.set_state(rng)
        self._write_command()
        return {"native_world": "exact parent integration, drive and sensors",
                "actor": "previous target, four history frames and phase retained exactly",
                "command": "first forward-only request at restored boundary",
                "course": "relative IMU zero and fixed reference at new user command",
                "step_proof": "empty until newly observed physical support; no invented displacement",
                "reset_source": "parent live world; archives on subsequent world resets",
                "task_rng": "restored parent RNG stream unchanged"}

    def restore(self, state):
        saved = state.get("speed_specialist")
        if saved is None:
            return self.migrate_parent(state)
        if saved["metadata"] != self.specialist_metadata():
            raise ValueError("Speed range or archive changed; explicitly fork to change the recipe")
        buffers = {**{name: getattr(self, name) for name in self.specialist_fields}, **self.support.buffers}
        values = {**saved["fields"], **saved["support"]}
        if values.keys() != buffers.keys() or any(
            (value.shape, value.dtype) != (buffers[name].shape, buffers[name].dtype)
            for name, value in values.items()
        ):
            raise ValueError("Incomplete specialist support or course state")
        super().restore(state)
        self.set_specialist_progress(saved["progress"])
        for name, value in values.items():
            buffers[name].copy_(value)
