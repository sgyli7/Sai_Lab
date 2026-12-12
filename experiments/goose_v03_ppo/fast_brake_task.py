"""Native R3 STOP training from exact archived moving states and free stands."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from tensordict import TensorDict

from .direct_locomotion import CMD, DirectTargets
from .fast_task import FORBIDDEN_N, ROM_STRICT_RAD, SELF_STRICT_M, _finite
from .plant import POLICY_DT, drive_library
from .policy import COMMAND_DIM, FRAME_DIM, HISTORY, observation, student_frame
from .v02_velocity_baseline import PhaseTargets

STOP_TICKS = round(4. / POLICY_DT)
ANCHOR_TICK = round(1. / POLICY_DT)
AGE_TAIL = ["stop_age_div_4s", "stop_age_div_4s_squared"]
AGE_MAX_S = 4.
ARCHIVE_FIELDS = ("history", "last_target", "phase", "com", "instant_velocity", "filtered_velocity")
BANK_GROUPS = ("integration", "driver", "boundary", "sensors")
BANK_ROWS = ("hot", "overflow", "push_invalid")
SOURCES = ("free_stand", "perturbed_stand", "walk_left", "walk_right", "run_left", "run_right")
SPEED_BANDS = (0., .10, .24, .40, .54, .67, .82)


def public_to_internal(count):
    rows = torch.arange(count)
    return 2 * (rows % (count // 2)) + rows // (count // 2)


def stop_age_features(ticks):
    age = ticks.to(dtype=torch.float32).mul(POLICY_DT / AGE_MAX_S).clamp(0., 1.)
    return torch.stack((age, age.square()), dim=-1)


def row_source_layout(count):
    if count < 32 or count % 32:
        raise ValueError("STOP uses a multiple of 32 worlds for equal mass/heat/source allocation")
    # Per mass/heat block, 50% stationary and equal walk/run and left/right starts.
    block = torch.arange(count // 4) % 8
    return torch.tensor([0, 0, 1, 1, 2, 3, 4, 5])[block].repeat(4)


def _groups(group):
    return {**{key: group[key] for key in BANK_GROUPS}, "rows": {key: group[key] for key in BANK_ROWS}}


@dataclass
class Pool:
    state: dict
    provenance: torch.Tensor
    bands: tuple[torch.Tensor, ...]


class ArchivedStarts:
    """Select measured starts without altering the source row or its native drive."""

    def __init__(self, archives, spec):
        self.pools = {}
        self.manifest = []
        self.group_identity = None
        parts = {}
        mapper = DirectTargets(spec, action_gain=.55, knee_bend=.30)
        qadr, vadr = torch.as_tensor(spec.qpos_adr), torch.as_tensor(spec.qvel_adr)
        for number, (meta, checkpoint) in enumerate(archives):
            kind = meta["skill"]
            state = checkpoint["task"]
            world = state["world"]
            group, = world["groups"]
            count = len(state["phase"])
            if world["grouped"] or count % 4 or state["skill"] != kind:
                raise ValueError("Expected archived mixed FastWorld and a matching walk/run skill")
            if self.group_identity is None:
                self.group_identity = group["identity"]
            if self.group_identity != group["identity"]:
                raise ValueError("Archive FastWorld identities disagree")
            rows = public_to_internal(count)
            case = torch.arange(count) // (count//4)
            if not torch.equal(group["hot"][rows], case % 2 == 1):
                raise ValueError("Archived default heat layout changed")
            if state["history"].shape != (count, HISTORY, FRAME_DIM) or state["last_target"].shape != (count, 18):
                raise ValueError("Incomplete archived actor history")
            torch.testing.assert_close(state["com"], group["boundary"]["torso_com"][rows], rtol=0., atol=0.)
            speed = state["instant_velocity"][:, :2].norm(dim=1)
            force = group["sensors"]["foot_load"][rows].clamp_min(0.).mean(dim=1)
            side = force.argmax(dim=1)
            healthy = ~(
                group["driver"]["invalid"][rows] | group["push_invalid"][rows]
                | (group["overflow"][rows] != 0)
                | (group["sensors"]["rom_excess"][rows].amax(1) > ROM_STRICT_RAD)
                | (group["sensors"]["forbidden"][rows].amax(1) > FORBIDDEN_N)
                | (group["sensors"]["self_pen"][rows].amin(1) < SELF_STRICT_M)
                | (group["boundary"]["torso_rot"][rows, 2, 2] < .65)
                | (group["boundary"]["torso_com"][rows, 2] < .18)
                | group["driver"]["pending"][rows]
            )
            moving = (
                (state["bucket"] != 0) & (state["age"] >= 10)
                & (speed >= .035) & (speed <= SPEED_BANDS[-1])
                & (force.max(1).values > 5.) & healthy
            )
            for key in ARCHIVE_FIELDS:
                moving &= state[key].reshape(count, -1).isfinite().all(1)
            for mapping in _groups(group).values():
                for value in mapping.values():
                    moving &= value[rows].reshape(count, -1).isfinite().all(1)
            good = moving.nonzero().flatten()
            internal_good = rows[good]
            newest_frame = student_frame(
                group["integration"]["qpos"][internal_good], group["integration"]["qvel"][internal_good],
                mapper.position.encode(state["last_target"][good]), qadr, vadr, mapper.neutral,
            )
            torch.testing.assert_close(state["history"][good, -1], newest_frame, rtol=0., atol=5e-7)
            torch.testing.assert_close(group["integration"]["ctrl"][internal_good],
                                       group["driver"]["sent"][internal_good], rtol=0., atol=0.)
            for group_case in range(4):
                for foot in range(2):
                    public = (moving & (case == group_case) & (side == foot)).nonzero().flatten()
                    if not len(public):
                        continue
                    internal = rows[public]
                    values = {name: {k: v[internal] for k, v in obj.items()} for name, obj in _groups(group).items()}
                    values["actor"] = {k: state[k][public] for k in ARCHIVE_FIELDS}
                    values["actor"]["speed"] = speed[public]
                    values["actor"]["load_lr_n"] = force[public]
                    source = 2 + (2 if kind == "run" else 0) + foot
                    provenance = torch.stack((torch.full_like(public, number), public, internal), dim=1)
                    parts.setdefault((group_case, source), []).append((values, provenance))
            self.manifest.append(dict(meta, source_rows=int(count), accepted_moving_rows=int(moving.sum())))
        if len(parts) != 16:
            raise ValueError("Each mass/heat group needs measured walk/run starts on each support side")
        for key, values in parts.items():
            states, provenance = zip(*values, strict=True)
            combined = {name: {field: torch.cat([state[name][field] for state in states])
                               for field in fields} for name, fields in states[0].items()}
            velocity = combined["actor"]["speed"]
            bands = tuple((velocity.ge(a) & velocity.le(b) if i == len(SPEED_BANDS)-2 else
                           velocity.ge(a) & velocity.lt(b)).nonzero().flatten()
                          for i, (a, b) in enumerate(zip(SPEED_BANDS[:-1], SPEED_BANDS[1:], strict=True)))
            self.pools[key] = Pool(combined, torch.cat(provenance), tuple(b for b in bands if len(b)))

    def summary(self):
        return {
            "archives": self.manifest,
            "speed_band_boundaries_m_s": SPEED_BANDS,
            "groups": {f"{case}_{SOURCES[source]}": {
                "rows": len(pool.provenance),
                "speed_min_m_s": float(pool.state["actor"]["speed"].min()),
                "speed_max_m_s": float(pool.state["actor"]["speed"].max()),
                "nonempty_speed_band_counts": [len(row) for row in pool.bands],
            } for (case, source), pool in self.pools.items()},
        }

    def to(self, dev):
        for pool in self.pools.values():
            pool.state = {k: {name: value.to(dev) for name, value in v.items()} for k, v in pool.state.items()}
            pool.provenance = pool.provenance.to(dev)
            pool.bands = tuple(x.to(dev) for x in pool.bands)
        return self

    def draw(self, pool, length, generator):
        # Uniform over populated speed bands, then uniform over real rows in that band.
        n = len(pool.bands)
        dev = pool.provenance.device
        bands = torch.randint(n, (length,), device=dev, generator=generator)
        uniform = torch.rand(length, device=dev, generator=generator)
        choice = torch.zeros_like(bands)
        for i, indices in enumerate(pool.bands):
            candidate = indices[(uniform*len(indices)).long()]
            choice.copy_(torch.where(bands == i, candidate, choice))
        return choice


def apply_archive_rows(group, destination, pool, rows):
    """Patch only reset rows, under the actual FastWorld group's stream."""
    with group.stream():
        for name in ("integration", "boundary"):
            for field, tensor in getattr(group, name).items():
                tensor[destination] = pool.state[name][field][rows]
        group.driver.restore({k: v[rows] for k, v in pool.state["driver"].items()}, destination)
        group.default_hot[destination] = pool.state["rows"]["hot"][rows]
        group.counters[destination] = pool.state["rows"]["overflow"][rows]
        group.push_invalid[destination] = pool.state["rows"]["push_invalid"][rows]
        for name in group.sensors.channels:
            getattr(group.sensors, name)[destination] = pool.state["sensors"][name][rows]


def braking_terms(speed, previous_speed, angular, anchor_drift, age, bilateral, leg_rate):
    """Dense speed shaping through the capture step and hold against the 1 s anchor."""
    post = age >= ANCHOR_TICK
    quiet = bilateral & (speed <= .04) & (angular <= .08)
    course = (-3. * (speed/.8).clamp_max(2.) - .8 * (angular/1.5).clamp_max(3.)
              + .55 * ((previous_speed-speed)/.08).clamp(-1., 1.) * ~post)
    hold = (1.6 * bilateral * torch.exp(-speed.square()/.09**2)
            - .45 * leg_rate.clamp_max(4.)
            - 1.8 * post * (anchor_drift/.05).clamp_max(3.))
    return course + hold, quiet


class FastBrakeTask:
    """One stochastic brake actor owns every PPO transition for a four-second episode."""
    skill = "walk"  # The inherited trainer uses the walk optimizer and exploration bounds.
    knee_bend = .30
    phase_hz = 1.2  # Inherited actor provenance only. Nominal phase is excluded from observations.
    fields = ("age", "history", "last_target", "archived_phase", "com", "instant_velocity",
              "filtered_velocity", "anchor", "max_drift", "speed_at_anchor", "quiet_ticks", "provenance")

    def __init__(self, world, bank, seed=17):
        if world.grouped or len(world.groups) != 1 or world.groups[0].identity != bank.group_identity:
            raise ValueError("Brake bank requires the same frozen FastWorld layout and capacities")
        self.world = world
        self.dev = torch.device(world.device)
        self.bank = bank.to(self.dev)
        self.progress = 0.
        self.random = torch.Generator(device=self.dev).manual_seed(seed)
        self.kind = row_source_layout(world.num_envs).to(self.dev)
        self.case = torch.arange(world.num_envs, device=self.dev) // (world.num_envs // 4)
        self._internal = public_to_internal(world.num_envs).to(self.dev)
        spec = world.spec
        self.direct_action = DirectTargets(spec, action_gain=.55, knee_bend=self.knee_bend).to(self.dev)
        self.action_model = PhaseTargets(self.direct_action).to(self.dev)
        self.qadr = torch.as_tensor(spec.qpos_adr, device=self.dev)
        self.vadr = torch.as_tensor(spec.qvel_adr, device=self.dev)
        self.stand = torch.as_tensor(spec.stand, device=self.dev, dtype=torch.float32)
        self.weight = 9.81 * world.masses
        drive = drive_library("light")
        self.ankle_edge = self.stand.new_tensor([drive.direct_curve(f"ankle_{a}")[-1, 0]*(22./24.)
                                                 for a in ("pitch", "roll")] * 2)
        self.age = torch.zeros_like(self.kind)
        self.quiet_ticks = torch.zeros_like(self.age)
        self.history = self.stand.new_zeros((world.num_envs, HISTORY, FRAME_DIM))
        self.last_target = self.direct_action.neutral.repeat(world.num_envs, 1)
        self.archived_phase = self.stand.new_zeros(world.num_envs)
        self.com = world.torso_com.clone()
        self.instant_velocity = torch.zeros_like(self.com)
        self.filtered_velocity = self.stand.new_zeros((world.num_envs, 6))
        self.anchor = self.com[:, :2].clone()
        self.max_drift = torch.zeros_like(self.archived_phase)
        self.speed_at_anchor = torch.zeros_like(self.archived_phase)
        self.provenance = torch.full((world.num_envs, 3), -1, device=self.dev, dtype=torch.long)
        self.command = self.stand.new_zeros((world.num_envs, COMMAND_DIM))
        self.command[:, CMD["stand"]] = 1.
        self.reset(torch.ones_like(self.kind, dtype=torch.bool))

    def set_progress(self, progress):
        self.progress = float(progress)

    def _frame(self):
        return student_frame(self.world.qpos, self.world.qvel, self.direct_action.position.encode(self.last_target),
                             self.qadr, self.vadr, self.direct_action.neutral)

    def reset(self, mask):
        stationary = mask & (self.kind < 2)
        stand_rows = stationary.nonzero().flatten()
        n = len(stand_rows)
        if n:
            pose = self.stand.expand(n, -1).clone()
            draw = torch.rand(n, 3, device=self.dev, generator=self.random)
            perturbed = self.kind[stand_rows] == 1
            roll, pitch, yaw = ((draw-.5) * draw.new_tensor([.026, .026, .16]) * perturbed[:, None]).T
            sr, sp, sy = (roll*.5).sin(), (pitch*.5).sin(), (yaw*.5).sin()
            cr, cp, cy = (roll*.5).cos(), (pitch*.5).cos(), (yaw*.5).cos()
            pose[:, 3:7] = torch.stack((cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                                       cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy), dim=1)
            qpos = self.world.qpos.clone()
            qpos[stand_rows] = pose
            qvel = torch.where(stationary[:, None], 0., self.world.qvel)
            self.world.reset(stationary, qpos, qvel)
            self.last_target[stand_rows] = self.direct_action.neutral
            self.com[stand_rows] = self.world.torso_com[stand_rows]
            self.instant_velocity[stand_rows] = self.filtered_velocity[stand_rows] = 0.
            self.history[stand_rows] = self._frame()[stand_rows, None]
            self.archived_phase[stand_rows] = 0.
            self.provenance[stand_rows] = -1
        moved = False
        for (case, source), pool in self.bank.pools.items():
            destination = (mask & (self.case == case) & (self.kind == source)).nonzero().flatten()
            if not len(destination):
                continue
            rows = self.bank.draw(pool, len(destination), self.random)
            apply_archive_rows(self.world.groups[0], self._internal[destination], pool, rows)
            archive = pool.state["actor"]
            for key in ARCHIVE_FIELDS:
                target = self.archived_phase if key == "phase" else getattr(self, key)
                target[destination] = archive[key][rows]
            self.provenance[destination] = pool.provenance[rows]
            moved = True
        if moved:
            self.world._read()
        self.age[mask] = self.quiet_ticks[mask] = 0
        self.anchor[mask] = self.com[mask, :2]
        self.max_drift[mask] = self.speed_at_anchor[mask] = 0.

    def actor_obs(self):
        return _finite(torch.cat((observation(self.history, self.command), stop_age_features(self.age)), dim=1))

    def observe(self):
        world = self.world
        body = torch.cat((world.torso_com[:, 2:3], self.instant_velocity, self.filtered_velocity,
                          (world.foot_pos - world.torso_com[:, None]).flatten(1),
                          world.foot_load[:, -1] / self.weight[:, None], world.clearance[:, -1], world.thermal,
                          world.torso_com[:, :2] - self.anchor, self.max_drift[:, None],
                          self.speed_at_anchor[:, None]), dim=1)
        return TensorDict({"actor": self.actor_obs(), "privileged": _finite(body)},
                          batch_size=[world.num_envs])

    def step(self, raw):
        world = self.world
        target = self.action_model(_finite(raw), self.actor_obs())
        old_target = self.last_target
        last_speed = self.instant_velocity[:, :2].norm(dim=1)
        world.advance(target)
        self.last_target = target
        instant = (world.torso_com - self.com) / POLICY_DT
        angular = world.qvel[:, 3:6]
        self.com.copy_(world.torso_com)
        self.instant_velocity.copy_(_finite(instant))
        self.filtered_velocity.lerp_(_finite(torch.cat((instant, angular), dim=1)), .10)
        self.age.add_(1)
        anchoring = self.age == ANCHOR_TICK
        speed = self.instant_velocity[:, :2].norm(dim=1)
        self.anchor[anchoring] = self.com[anchoring, :2]
        self.speed_at_anchor[anchoring] = speed[anchoring]
        drift = torch.where(self.age >= ANCHOR_TICK, _finite(self.com[:, :2]-self.anchor).norm(dim=1), 0.)
        self.max_drift.copy_(torch.maximum(drift, self.max_drift))

        up = world.torso_rot[:, 2, 2]
        rom = world.rom_excess.amax(1)
        forbidden = world.forbidden.amax(1)
        self_pen = world.self_pen.amin(1)
        finite = (raw.isfinite().all(1) & world.qpos.isfinite().all(1) & world.qvel.isfinite().all(1)
                  & instant.isfinite().all(1) & up.isfinite() & rom.isfinite()
                  & forbidden.isfinite() & self_pen.isfinite()
                  & world.foot_load.isfinite().all((1, 2)) & world.slip_speed.isfinite().all((1, 2))
                  & world.leg_gain.isfinite().all((1, 2)) & world.ankle_speed.isfinite().all((1, 2))
                  & world.motor_bus_voltage.isfinite().all(1) & world.thermal.isfinite().all(1))
        fallen = (up < .65) | (world.torso_com[:, 2] < .18)
        healthy = ~(world.invalid | (world.overflow != 0) | ~finite | fallen | (rom > ROM_STRICT_RAD)
                    | (forbidden > FORBIDDEN_N) | (self_pen < SELF_STRICT_M))
        force = _finite(world.foot_load).clamp_min(0.)
        bilateral = (force > 5.).all(2).all(1)
        leg_rate = _finite(world.qvel.index_select(1, self.vadr[6:])).square().mean(1)
        rate = _finite(angular).norm(dim=1)
        terms, quiet = braking_terms(speed, last_speed, rate, drift, self.age, bilateral, leg_rate)
        self.quiet_ticks.copy_(torch.where(healthy & quiet, self.quiet_ticks + 1, 0))
        slip = (force * _finite(world.slip_speed).clamp_min(0.)).sum((1, 2)) / force.sum((1, 2)).clamp_min(1.)
        gain_loss = 1. - _finite(world.leg_gain).clamp(0., 1.)
        load_fraction = (force/self.weight[:, None, None]).clamp(0., 1.)
        ankle_ratio = _finite(world.ankle_speed).abs()/self.ankle_edge
        ankle = ((ankle_ratio-.75)/.25).clamp(0., 2.)
        delta = ((target-old_target)[:, 6:] / .10).square().mean(1)
        cost = (1.1*(slip-.012).clamp(0., 1.) + .065*delta + .16*ankle.square().mean((1, 2))
                + .85*((.35+.65*load_fraction)*gain_loss*(.35+gain_loss)).mean((1, 2)))
        reward = torch.where(healthy, POLICY_DT*_finite(terms+.5*up.clamp(0.,1.)-cost), -5.)
        completed = self.age == STOP_TICKS
        passed = healthy & completed & (self.speed_at_anchor <= .04) & (self.max_drift <= .05)
        stood = passed & (self.quiet_ticks >= 25)
        reward += torch.where(stood, 1., 0.)
        done = ~healthy | completed
        timeout = torch.zeros_like(done)  # Finite-horizon STOP has a real terminal outcome.
        self.history = torch.cat((self.history[:, 1:], self._frame()[:, None]), dim=1)
        terminal = self.observe()
        stats = {
            "active_ticks": torch.zeros((), device=self.dev), "unsafe_ticks": (~healthy).sum(),
            "fall_ticks": fallen.sum(), "nonfinite_ticks": (~finite).sum(),
            "overflow_ticks": (world.overflow != 0).sum(), "quiet_ticks": (quiet & healthy).sum(),
            "rom_rad_max": _finite(rom).max(), "forbidden_n_max": _finite(forbidden).max(),
            "self_pen_m_min": _finite(self_pen).min(), "ankle_speed_ratio_max": ankle_ratio.max(),
            "leg_limited_solves": (gain_loss > 1.e-5).sum(), "stop_4s_events": stood.sum(),
        }
        for source, name in enumerate(SOURCES):
            src = self.kind == source
            stats.update({
                f"bucket_{name}_ticks": src.sum(), f"bucket_{name}_healthy_ticks": (src & healthy).sum(),
                f"{name}_starts": ((self.age == 1) & src).sum(), f"{name}_ends": (src & done).sum(),
                f"{name}_four_second_valid": (src & completed & healthy).sum(),
                f"{name}_speed_and_drift_passes": (src & passed).sum(),
                f"{name}_four_second_hold_passes": (src & stood).sum(),
                f"{name}_at_one_s_samples": (src & healthy & anchoring).sum(),
                f"{name}_at_one_s_speed_sum_m_s": torch.where(src & healthy & anchoring, speed, 0.).sum(),
                f"{name}_max_drift_at_complete_sum_m": torch.where(src & completed & healthy, self.max_drift, 0.).sum(),
            })
        self.reset(done)
        return self.observe(), terminal, reward, done, timeout, stats

    def snapshot(self):
        return {"world": self.world.snapshot(), "progress": self.progress, "rng": self.random.get_state(),
                **{key: getattr(self, key).clone() for key in self.fields}}

    def restore(self, state):
        self.world.restore(state["world"])
        self.set_progress(state["progress"])
        self.random.set_state(state["rng"].cpu())
        for k in self.fields:
            destination = getattr(self, k)
            if destination.shape != state[k].shape or destination.dtype != state[k].dtype:
                raise ValueError(f"Incompatible brake field {k}")
            destination.copy_(state[k])
