"""Causal progress bounded by completed native foot-support observations."""

from typing import NamedTuple

import torch

from .plant import POLICY_DT, SUBSTEPS

WINDOW = 24


class Progress(NamedTuple):
    velocity_m_s: torch.Tensor
    displacement_m: torch.Tensor
    confirmed_contacts: torch.Tensor


class SupportProgress:
    """Accumulate independent per-foot touchdown windows without future samples."""

    fields = (
        "initial_support", "secured_support", "initial_com", "position", "blocked",
        "air_solves", "air_run_start", "swing_start", "swing_ready",
        "pending", "dominant_solves", "weight_confirmed",
    )

    alternating_fields = ("landing_sign", "dominant_force", "dominant_moment", "loaded_site",
                          "last_credited_side")
    alternation_metrics = ("credited_forward", "repeated_forward", "credited_backward")

    def __init__(self, num_envs, device, alternating=False):
        self.cursor = 0
        self.alternating = bool(alternating)
        self.initial_support = torch.zeros(num_envs, 2, device=device)
        self.secured_support = torch.zeros_like(self.initial_support)
        self.initial_com = torch.zeros(num_envs, device=device)
        self.position = torch.zeros_like(self.initial_com)
        self.blocked = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.air_solves = torch.zeros(num_envs, 2, dtype=torch.long, device=device)
        self.air_run_start = torch.zeros_like(self.initial_support)
        self.swing_start = torch.zeros_like(self.initial_support)
        self.swing_ready = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
        self.pending = torch.zeros(num_envs, 2, WINDOW, dtype=torch.bool, device=device)
        self.dominant_solves = torch.zeros(num_envs, 2, WINDOW, dtype=torch.long, device=device)
        self.weight_confirmed = torch.zeros_like(self.pending)
        if self.alternating:
            self.fields = self.fields + self.alternating_fields
            self.landing_sign = torch.zeros_like(self.dominant_solves)
            self.dominant_force = torch.zeros(num_envs, 2, WINDOW, device=device)
            self.dominant_moment = torch.zeros_like(self.dominant_force)
            self.loaded_site = torch.zeros_like(self.dominant_force)
            self.last_credited_side = torch.full((num_envs,), -1, dtype=torch.long, device=device)
            self.alternation_counts = torch.zeros(num_envs, 2, 3, dtype=torch.long, device=device)

    def reset(self, mask, foot_xy, com_xy, heading):
        feet = (foot_xy[..., :2] * heading[:, None, :]).sum(dim=-1)
        com = (com_xy[..., :2] * heading).sum(dim=-1)
        for field in self.fields:
            getattr(self, field)[mask] = 0
        self.initial_support[mask] = feet[mask]
        self.secured_support[mask] = feet[mask]
        self.initial_com[mask] = com[mask]
        if self.alternating:
            self.last_credited_side[mask] = -1
            self.alternation_counts[mask] = 0

    def snapshot(self):
        return {"cursor": self.cursor, **{k: getattr(self, k).clone() for k in self.fields}}

    def restore(self, state):
        cursor = state["cursor"]
        if not 0 <= cursor < WINDOW or state.keys() != {"cursor", *self.fields}:
            raise ValueError("Invalid support progress continuation state")
        for field in self.fields:
            target = getattr(self, field)
            value = state[field]
            if target.shape != value.shape or target.dtype != value.dtype:
                raise ValueError(f"Invalid support progress field: {field}")
            target.copy_(value)
        self.cursor = cursor

    @staticmethod
    def per_solve(mask):
        return mask[:, None].expand(-1, SUBSTEPS) if mask.ndim == 1 else mask

    def retain_dominant_site(self, load, x, weight):
        running = self.pending & weight[:, :, None]
        self.dominant_force = torch.where(running, self.dominant_force + load[:, :, None], 0.)
        self.dominant_moment = torch.where(
            running, self.dominant_moment + (load*x)[:, :, None], 0.,
        )
        first_four = (self.dominant_solves == 4) & ~self.weight_confirmed
        self.loaded_site = torch.where(
            first_four, self.dominant_moment / self.dominant_force.clamp_min(1.), self.loaded_site,
        )

    def commit_alternating(self, accepted, slot):
        sign = self.landing_sign[:, :, slot]
        position = self.loaded_site[:, :, slot]
        for side in (0, 1):
            forward = accepted[:, side] & (sign[:, side] == 1)
            backward = accepted[:, side] & (sign[:, side] == -1)
            credited = forward & (self.last_credited_side != side)
            self.last_credited_side = torch.where(credited, side, self.last_credited_side)
            old = self.secured_support[:, side]
            x = position[:, side]
            self.secured_support[:, side] = torch.where(
                credited, x, torch.where(backward, x.minimum(old), old),
            )
            self.alternation_counts[:, side, 0] += credited
            self.alternation_counts[:, side, 1] += forward & ~credited
            self.alternation_counts[:, side, 2] += backward

    def advance(self, exact_contact, clearance_valid, heading, com_xy, healthy, strict_legal):
        """Consume one policy interval and report only newly justified movement.

        Exact contact columns are the established forward-independent telemetry:
        normal/vertical forces, clearance, solved site XYZ and tangential speed.
        """
        legal = self.per_solve(healthy) & self.per_solve(strict_legal)
        force = exact_contact[..., 1]
        clear = exact_contact[..., 2]
        site = (exact_contact[..., 3:5] * heading[:, None, None, :]).sum(dim=-1)
        confirmations = torch.zeros_like(self.swing_ready, dtype=torch.long)
        if self.alternating:
            self.alternation_counts.zero_()

        for solve in range(SUBSTEPS):
            self.blocked |= ~legal[:, solve]
            enabled = ~self.blocked[:, None]
            load = force[:, solve]
            x = site[:, solve]
            other_load = load.flip(-1)
            air = (load < .5) & (other_load > 10.) & clearance_valid[:, solve] & (clear[:, solve] > .005)
            air &= enabled
            new_run = air & (self.air_solves == 0)
            self.air_run_start = torch.where(new_run, x, self.air_run_start)
            self.air_solves = torch.where(air, self.air_solves + 1, 0)
            armed = self.air_solves >= 4
            self.swing_start = torch.where(armed & ~self.swing_ready, self.air_run_start, self.swing_start)
            self.swing_ready |= armed
            landing, weak = load > 5., (load > .5) & (load <= 5.)
            travel, lead = x - self.swing_start, x - x.flip(-1)
            forward = (travel > .005) & (lead >= .005)
            backward = (travel < -.005) & (lead <= -.005)
            candidate = self.swing_ready & landing & (forward | backward) & enabled
            self.swing_ready &= ~landing & ~weak & enabled

            # A ring keeps windows that overlap on the same shoe independent.
            self.pending &= enabled[:, :, None]
            self.pending[:, :, self.cursor] = candidate
            self.dominant_solves[:, :, self.cursor] = 0
            self.weight_confirmed[:, :, self.cursor] = False
            if self.alternating:
                self.landing_sign[:, :, self.cursor] = torch.where(
                    candidate, forward.long() - backward.long(), 0,
                )
                for field in (self.dominant_force, self.dominant_moment, self.loaded_site):
                    field[:, :, self.cursor] = 0.
            weight = (load > 10.) & (load > other_load)
            self.dominant_solves = torch.where(
                self.pending & weight[:, :, None], self.dominant_solves + 1, 0,
            )
            if self.alternating:
                self.retain_dominant_site(load, x, weight)
            self.weight_confirmed |= self.dominant_solves >= 4
            due = (self.cursor + 1) % WINDOW
            accepted = self.pending[:, :, due] & self.weight_confirmed[:, :, due]
            if self.alternating:
                self.commit_alternating(accepted, due)
            else:
                self.secured_support = torch.where(accepted, x, self.secured_support)
            confirmations += accepted
            self.pending[:, :, due] = False
            self.cursor = due

        com = (com_xy[..., :2] * heading).sum(dim=-1) - self.initial_com
        front = (self.secured_support.amax(dim=1) - self.initial_support.amax(dim=1)).clamp_min(0.)
        back = (self.secured_support.amin(dim=1) - self.initial_support.amin(dim=1)).clamp_max(0.)
        next_position = torch.where(self.blocked, self.position, com.maximum(back).minimum(front))
        velocity = (next_position - self.position) / POLICY_DT
        self.position = next_position
        return Progress(velocity, self.position, confirmations)
