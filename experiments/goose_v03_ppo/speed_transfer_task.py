"""An incumbent speed fork with one opposite-foot landing-order reward."""

from __future__ import annotations

from pathlib import Path

import torch

from .fast_task import (CMD, FORBIDDEN_N, ROM_STRICT_RAD, SELF_STRICT_M, _finite)
from .plant import PHYSICS_DT, POLICY_DT, SUBSTEPS, digest
from .speed_incumbent import IncumbentTask, STATE as INCUMBENT_STATE

VERSION = "opposite_touchdown_order_v1"
STATE = "transfer_shaping"
SOURCE_SHA256 = digest(Path(__file__))
LOAD_N = .5
CORE_SOLVES = 3
GAP_SCALE_M = .012
GAIN_RATE = .52  # ~0.02 m/s tracking credit at a 0.10 m/s speed error.


class TouchdownOrder:
    """Track a native transfer without adopting an actor phase or joint reference."""

    integer = (
        "old_side", "candidate_side", "candidate_ticks", "phase_age", "first_touch",
        "last_old_load", "overlap_ticks", "dual_load_ticks", "recatch_ticks",
    )
    scalar = ("candidate_peak", "release_gap", "recatch_gap", "recatch_impulse", "dual_impulse", "slip_m")
    boolean = ("swing", "released", "air_pending", "saw_air", "incoming_first", "air_recatch")

    def __init__(self, n, device):
        for field in self.integer:
            setattr(self, field, torch.zeros(n, device=device, dtype=torch.long))
        for field in self.scalar:
            setattr(self, field, torch.zeros(n, device=device))
        for field in self.boolean:
            setattr(self, field, torch.zeros(n, device=device, dtype=torch.bool))
        self.anchor = torch.zeros(n, 2, device=device)
        self.reset(torch.ones(n, device=device, dtype=torch.bool))

    @property
    def buffers(self):
        return vars(self)

    def _clear_event(self, mask):
        for field in ("phase_age", "overlap_ticks", "dual_load_ticks", "recatch_ticks", *self.scalar[1:], *self.boolean):
            getattr(self, field).masked_fill_(mask, 0)
        self.first_touch.masked_fill_(mask, -1)
        self.last_old_load.masked_fill_(mask, -1)

    def reset(self, mask):
        self.old_side.masked_fill_(mask, -1)
        self.candidate_side.masked_fill_(mask, -1)
        self.candidate_ticks.masked_fill_(mask, 0)
        self.candidate_peak.masked_fill_(mask, 0.)
        self.anchor.masked_fill_(mask[:, None], 0.)
        self._clear_event(mask)

    def update(self, force, clearance, slip, valid, com, heading, requested, weight):
        axis = torch.stack((heading.cos(), heading.sin()), dim=1)
        weight = weight.clamp_min(1.)
        speed = requested.clamp_min(.10)
        loaded = force > LOAD_N
        column = loaded[:, :, 1].long()
        single = loaded.sum(2) == 1
        normal = force.amax(2)
        traction_loss = (force * (slip - .012).clamp_min(0.)).sum(2) / force.sum(2).clamp_min(1.)
        result = {name: torch.zeros_like(weight) for name in (
            "events", "opposite_air", "overlap_ms", "overlap_span_ms", "old_recatch", "air_recatch",
            "recatch_ms", "recatch_impulse_bw_s", "recatch_gap_mm", "advance_m", "gain",
            "dual_load_ms", "dual_impulse_bw_s",
        )}
        overlap = torch.zeros((len(force), 5), device=force.device)
        gain_hist = torch.zeros_like(overlap)
        bins = torch.arange(5, device=force.device)
        for i in range(SUBSTEPS):
            good = valid[:, i]
            self.reset(~good)
            side = torch.where(good & single[:, i], column[:, i], -1)
            continues = (side >= 0) & (side == self.candidate_side)
            self.candidate_ticks.copy_(torch.where(side < 0, 0, torch.where(continues, self.candidate_ticks + 1, 1)))
            peak = torch.where(continues, self.candidate_peak.maximum(normal[:, i]), normal[:, i])
            self.candidate_peak.copy_(torch.where(side >= 0, peak, 0.))
            self.candidate_side.copy_(side)
            new_core = ((self.candidate_ticks >= CORE_SOLVES) & (self.candidate_peak > .5 * weight)
                        & (side != self.old_side))

            known = (self.old_side >= 0) & good
            old_left = self.old_side == 0
            f_l, f_r = force[:, i].unbind(1)
            z_l, z_r = clearance[:, i].unbind(1)
            old_f, new_f = torch.where(old_left, f_l, f_r), torch.where(old_left, f_r, f_l)
            old_z, new_z = torch.where(old_left, z_l, z_r), torch.where(old_left, z_r, z_l)
            old_on, new_on = old_f > LOAD_N, new_f > LOAD_N
            self.phase_age += known
            self.slip_m += known * traction_loss[:, i] * PHYSICS_DT
            self.swing |= known & ~new_on & (new_z > 0.)
            engaged = known & self.swing
            self.first_touch.copy_(torch.where(engaged & new_on & (self.first_touch < 0),
                                               self.phase_age, self.first_touch))
            self.last_old_load.copy_(torch.where(engaged & old_on, self.phase_age, self.last_old_load))
            self.overlap_ticks += engaged & old_on & new_on
            self.dual_load_ticks += engaged & (old_f > 5.) & (new_f > 5.)
            self.dual_impulse += engaged * old_on * new_on * torch.minimum(old_f, new_f) / weight * PHYSICS_DT

            # Incoming readiness stays tied to the first old-foot release. An
            # elevated old sole cannot hide an elevated incoming sole.
            gap = new_z.clamp_min(0.) + .5 * (new_z - old_z.clamp_min(0.)).clamp_min(0.)
            releasing = engaged & ~old_on
            self.release_gap.copy_(torch.where(releasing & ~self.released, gap, self.release_gap))
            self.released |= releasing
            true_air = engaged & ~old_on & ~new_on & (old_z > 0.) & (new_z > 0.)
            self.saw_air |= true_air
            self.air_pending |= true_air
            touch = self.air_pending & (old_on | new_on)
            self.incoming_first |= touch & new_on & ~old_on
            self.air_pending &= ~touch

            returning = engaged & self.released & old_on & ~new_on & (new_z > 0.)
            self.recatch_ticks += returning
            self.recatch_impulse += returning * (old_f / weight) * PHYSICS_DT
            self.recatch_gap.copy_(torch.where(returning, self.recatch_gap.maximum(gap), self.recatch_gap))
            self.air_recatch |= returning & self.saw_air

            event = new_core & engaged & self.released
            recatch = self.recatch_ticks > 0
            opposite_air = self.incoming_first & ~self.air_recatch
            readiness = (-self.release_gap / GAP_SCALE_M).exp()
            # Compactly favor an incoming foot ready to land before the old
            # one returns. Duration of simultaneous loading is diagnostic.
            quality = torch.where(opposite_air, 1., .55 * readiness)
            duration = self.recatch_ticks * PHYSICS_DT
            penalty = (.5 * (duration / .040 + self.recatch_impulse / .025)).clamp_max(1.)
            penalty *= .45 * (.5 + .5 * (self.recatch_gap / GAP_SCALE_M).clamp(0., 1.))
            quality -= penalty
            projected = ((com - self.anchor) * axis).sum(1) - self.slip_m
            advance = projected.clamp_min(0.).minimum(speed * self.phase_age * PHYSICS_DT)
            extra = GAIN_RATE * quality * advance / speed

            result["events"] += event
            result["opposite_air"] += event & opposite_air
            result["old_recatch"] += event & recatch
            result["air_recatch"] += event & self.air_recatch
            result["recatch_ms"] += event * duration * 1000.
            result["recatch_impulse_bw_s"] += event * self.recatch_impulse
            result["recatch_gap_mm"] += event * self.recatch_gap * 1000.
            result["advance_m"] += event * advance
            result["gain"] += event * extra
            result["dual_load_ms"] += event * self.dual_load_ticks * (PHYSICS_DT * 1000.)
            result["dual_impulse_bw_s"] += event * self.dual_impulse
            overlap_ms = self.overlap_ticks * (PHYSICS_DT * 1000.)
            result["overlap_ms"] += event * overlap_ms
            span = (self.last_old_load - self.first_touch + 1).clamp_min(0) * (PHYSICS_DT * 1000.)
            result["overlap_span_ms"] += event * span * (self.first_touch >= 0)
            level = (self.overlap_ticks >= 1).long() + (self.overlap_ticks >= 4).long()
            level += (self.overlap_ticks >= 8).long() + (self.overlap_ticks >= 12).long()
            overlap += event[:, None] & (level[:, None] == bins)
            level = (extra >= -.025).long() + (extra >= 0.).long()
            level += (extra >= .025).long() + (extra >= .075).long()
            gain_hist += event[:, None] & (level[:, None] == bins)

            self.anchor.copy_(torch.where(new_core[:, None], com, self.anchor))
            self.old_side.copy_(torch.where(new_core, side, self.old_side))
            self._clear_event(new_core)
        result["overlap_hist"] = overlap
        result["gain_hist"] = gain_hist
        return result


class TransferTask(IncumbentTask):
    """Keep the incumbent recipe and add credit only at confirmed forward transfers."""

    def __init__(self, world, *, recipe, stock_cap, inherited_bins, horizon, seed):
        self.touchdown = TouchdownOrder(world.num_envs, world.device)
        self.course_heading = torch.zeros(world.num_envs, device=world.device)
        super().__init__(world, recipe=recipe, stock_cap=stock_cap, inherited_bins=inherited_bins,
                         horizon=horizon, seed=seed)

    def _sample_segments(self, indices, initial=False):
        super()._sample_segments(indices, initial=initial)
        self.course_heading[indices] = self.desired_yaw[indices]
        reset = torch.zeros_like(self.course_heading, dtype=torch.bool)
        reset[indices] = True
        self.touchdown.reset(reset)

    def _contacts(self, loaded, clearance, healthy):
        w = self.world
        forward = self.command[:, CMD["body_vx"]]
        eligible = (healthy & (forward > .01))[:, None] & (
            (w.rom_excess <= ROM_STRICT_RAD) & (w.forbidden <= FORBIDDEN_N)
            & (w.self_pen >= SELF_STRICT_M) & (w.substep_overflow == 0))
        self.transfer_stats = self.touchdown.update(
            _finite(w.foot_load).clamp_min(0.), clearance, _finite(w.slip_speed).clamp_min(0.), eligible,
            _finite(w.torso_com[:, :2]), self.course_heading, forward, self.weight[:, 0, 0])
        return super()._contacts(loaded, clearance, healthy)

    def _tracking(self, goal, velocity, angular, yaw_error, slip):
        rate, *original = super()._tracking(goal, velocity, angular, yaw_error, slip)
        return rate + self.transfer_stats["gain"] / POLICY_DT, *original

    def _stats(self, reward, healthy, active, *rest):
        stats = super()._stats(reward, healthy, active, *rest)
        row = self.transfer_stats
        stats.update(
            transfer_events=row["events"].sum(), transfer_valid_opposite_air=row["opposite_air"].sum(),
            transfer_overlap_ms_sum=row["overlap_ms"].sum(), transfer_overlap_span_ms_sum=row["overlap_span_ms"].sum(),
            transfer_dual_load_over_5n_ms_sum=row["dual_load_ms"].sum(),
            transfer_dual_load_impulse_bw_s_sum=row["dual_impulse_bw_s"].sum(),
            transfer_old_foot_recatch=row["old_recatch"].sum(), transfer_old_foot_recatch_after_air=row["air_recatch"].sum(),
            transfer_recatch_ms_sum=row["recatch_ms"].sum(),
            transfer_recatch_impulse_bw_s_sum=row["recatch_impulse_bw_s"].sum(),
            transfer_recatch_relative_gap_mm_sum=row["recatch_gap_mm"].sum(),
            transfer_net_progress_m_sum=row["advance_m"].sum(), transfer_gain_sum=row["gain"].sum(),
            transfer_gain_max=row["gain"].max(), transfer_gain_min=row["gain"].min(),
            transfer_gain_positive_ticks=(row["gain"] > 0.).sum(),
            transfer_gain_negative_ticks=(row["gain"] < 0.).sum(),
        )
        for label, count in zip(("0", "5_15", "20_35", "40_55", "60_plus"),
                                row["overlap_hist"].sum(0).unbind(), strict=True):
            stats[f"transfer_overlap_{label}ms_events"] = count
        for label, count in zip(("below_neg025", "neg025_to_zero", "zero_to_025", "025_to_075", "075_plus"),
                                row["gain_hist"].sum(0).unbind(), strict=True):
            stats[f"transfer_gain_{label}_events"] = count
        return stats

    def specialist_metadata(self):
        return {**super().specialist_metadata(), "opposite_touchdown_shaping": {
            "version": VERSION, "source_sha256": SOURCE_SHA256, "max_per_second_reward_rate": GAIN_RATE,
            "overlap": "diagnostic only", "clearance_scale_m": GAP_SCALE_M,
            "measurement": "200 Hz force and clearance, confirmed opposite support, fixed-course true COM advance",
            "old_recatch": "real reloading after old release with incoming sole still elevated; time and impulse loss",
        }}

    def snapshot(self):
        return {**super().snapshot(), STATE: {
            "version": VERSION, "course_heading": self.course_heading.clone(),
            "contact": {name: value.clone() for name, value in self.touchdown.buffers.items()},
        }}

    def migrate_parent(self, state):
        report = super().migrate_parent(state)
        self.course_progress = state[INCUMBENT_STATE]["clock"]
        # Recover the initial desired direction from the original, balanced
        # yaw-rate pulse already integrated at this physical boundary.
        ticks = (self.elapsed - round(1.2 / POLICY_DT)).clamp_min(0)
        used = torch.minimum(ticks, 2 * self.yaw_pulse_ticks)
        signed_ticks = 2 * torch.minimum(used, self.yaw_pulse_ticks) - used
        self.course_heading.copy_(self.desired_yaw - POLICY_DT * signed_ticks * self.request[:, 2])
        self.touchdown.reset(torch.ones_like(self.course_heading, dtype=torch.bool))
        return {**report, "recipe_change": "only add opposite touchdown-order reward",
                "transfer_shaping": "empty proof at the parent boundary; no synthetic support or progress"}

    def restore(self, state):
        if STATE not in state:
            return self.migrate_parent(state)
        saved = state[STATE]
        if saved["version"] != VERSION:
            raise ValueError("Use the same touchdown-order reward for exact resume")
        fields = {"course_heading": self.course_heading, **self.touchdown.buffers}
        stored = {"course_heading": saved["course_heading"], **saved["contact"]}
        if fields.keys() != stored.keys() or any(
            (value.shape, value.dtype) != (stored[key].shape, stored[key].dtype) for key, value in fields.items()
        ):
            raise ValueError("Touchdown-order snapshot fields differ")
        super().restore(state)
        for key, value in fields.items():
            value.copy_(stored[key])
