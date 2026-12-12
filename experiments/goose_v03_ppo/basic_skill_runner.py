"""One-tick entry for manifest-bound stand and finite squat."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from .beak_startup import BeakStartup
from .continuous import Observer, posture
from .dispatch import Command, Dispatcher, Skill, command_vector
from .evaluate import RawTrace
from .gait_landing_recovery import first_safety_fault
from .phase_squat_cycle import BoundedSquat, EXIT_TICKS, RELEASE, STAND_COMMAND, TICKS
from .plant import POLICY_DT, SUBSTEPS
from .live_motion import MOTION, SETTLE_TICKS, MotionRuntime
from .live_brake import AGE_TICKS


@dataclass
class SquatCycle:
    command: Command
    yaw: np.ndarray
    tick: int = 0
    cancellation: str | None = None
    entry_target: np.ndarray | None = None


@dataclass(frozen=True)
class SkillTick:
    tick: int
    skill: Skill
    state: str
    sequence: int | None
    targets: np.ndarray
    fault: dict | None = None


class BasicSkillRunner:
    """Consume queued stand/squat/stop commands and execute one 50 Hz tick.

    A squat command runs once. Negative look yaw chooses the validated reversed
    yaw order. Zero and positive look yaw choose the standard order. The only
    cancellation point is the measured standing boundary after the full cycle.

    An external controller can supply its latest applied targets with the
    same live Observer. An explicitly bound development brake can own STOP
    while the optional walking or running policy is active.
    """

    def __init__(self, world, manifest: Path = RELEASE / "release.json", observer=None,
                 last_sent_targets=None, *, motion_publications=None, brake_manifest=None,
                 beak_startup: bool = True):
        self.world = world
        self.controller = BoundedSquat(manifest)
        self.observer = Observer(world.spec) if observer is None else observer
        self.dispatcher = Dispatcher((Skill.STAND, Skill.SQUAT))
        self.events = []
        self._trace = RawTrace(world)
        self._origin_steps = world.steps
        self._tick = 0
        self._consumed = -1
        self._cycle = None
        self._fault = None
        self._handoff_target = None
        self.beak_startup = BeakStartup(world) if (beak_startup and world.steps == 0) else None
        if last_sent_targets is not None:
            previous = np.asarray(last_sent_targets, dtype=np.float64)
            lo, hi = world.spec.command_ranges.T
            if (observer is None or observer.history is None or world.steps == 0
                    or previous.shape != (18,) or not np.isfinite(previous).all()
                    or np.any(previous < lo - 1e-7) or np.any(previous > hi + 1e-7)
                    or previous[5] != 0.):
                raise ValueError("A handoff needs live observer history and the prior legal quiet target")
            observed = observer.actions.encode(observer.neutral.new_tensor(previous)).numpy()
            if not np.array_equal(observed, observer.previous[0].numpy()):
                raise ValueError("Prior handoff target does not match the live observation history")
            self._handoff_target = previous.copy()
        if brake_manifest is not None and not motion_publications:
            raise ValueError("A brake manifest requires a bound walk or run actor")
        self.motion = (MotionRuntime(world, motion_publications, self._handoff_target,
                                     brake_manifest=brake_manifest)
                       if motion_publications else None)
        if self.motion:
            self.dispatcher = Dispatcher((Skill.STAND, Skill.SQUAT, *self.motion.actors))

    def submit(self, command: Command):
        self.dispatcher.submit(command)

    def _standing(self, physically_held):
        if not physically_held or self.world.steps == 0:
            return False
        if self._trace.rows:
            return bool(np.all([row["foot_force"] > 1. for row in self._trace.rows]))
        # A caller may enter with an already populated live Observer. Use
        # contact forces from the existing solved native state at that boundary.
        feet = self._trace.feet
        loads = np.zeros(2)
        for i, contact in enumerate(self.world.data.contact):
            a, b = map(int, contact.geom)
            if self._trace.floor not in (a, b):
                continue
            other = b if a == self._trace.floor else a
            body = self.world.model.geom_bodyid[other]
            if body not in feet:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(self.world.model, self.world.data, i, force)
            vertical = float(force[:3] @ contact.frame.reshape(3, 3)[:, 2])
            loads[feet.index(body)] += vertical if a == self._trace.floor else -vertical
        return bool((loads > 1.).all())

    def _event(self, state, sequence, reason=None):
        self.events.append(dict(tick=self._tick, state=state, sequence=sequence, reason=reason))

    def _select_cycle(self, decision, stood):
        cycle = self._cycle
        if cycle is not None:
            if cycle.cancellation is None:
                reason = None
                if decision.reason == "stop":
                    reason = "stop"
                elif self._tick >= cycle.command.expiry:
                    reason = "lease expired"
                elif decision.command is not None and decision.skill == Skill.STAND:
                    reason = "stand requested"
                if reason:
                    cycle.cancellation = reason
                    self._event("finishing", cycle.command.sequence, reason)
            return cycle
        cmd = decision.command
        if (decision.skill == Skill.SQUAT and cmd.sequence > self._consumed
                and stood and self.observer.history is not None):
            anchor = self._handoff_target
            if self.motion and self.motion.active == Skill.STOP:
                anchor = self.motion.last_target.copy()
            cycle = SquatCycle(cmd, self.controller.cycle_yaw(-1 if cmd.look_yaw < 0. else 1),
                               entry_target=anchor)
            self._cycle = cycle
            self._consumed = cmd.sequence
            self._event("squat started", cmd.sequence)
        return cycle

    def _motion_target(self, decision):
        runtime = self.motion
        if runtime.active in MOTION and decision.skill not in MOTION and not runtime.pending_stop:
            runtime.pending_stop = True
            runtime.settled = 0
            runtime.brake_ticks = 0
            runtime.stance_ready_ticks = 0
            dispatch_event = next((row for row in reversed(self.dispatcher.events)
                                  if row["tick"] == self._tick
                                  and row["outcome"] in ("stop accepted", "lease expired")), None)
            runtime.stop_sequence = decision.sequence if dispatch_event is None else dispatch_event["sequence"]
            cause = decision.reason if dispatch_event is None else dispatch_event["outcome"]
            self._event("braking", runtime.stop_sequence, cause)
        if runtime.pending_stop:
            if runtime.brake is not None:
                skill = Skill.STOP
            else:
                skill = Skill.WALK if Skill.WALK in runtime.actors else runtime.active
            state, command = "braking", STAND_COMMAND
        else:
            skill = decision.skill if decision.skill in MOTION else Skill.STAND
            state = "moving" if skill in MOTION else "standing"
            if runtime.active == Skill.STOP and skill == Skill.STAND:
                # The brake actor owns the opt-in stopped hold, including an
                # explicit stand request. A stopped brake posture is not a
                # demonstrated start for switching to the standalone idle actor.
                skill, state = Skill.STOP, "holding"
            if skill in MOTION:
                command = command_vector(skill, decision.command)
            elif decision.command is not None and decision.command.upper_targets is not None:
                command = command_vector(Skill.STAND, decision.command)
            else:
                command = STAND_COMMAND
        obs = self.observer.observe(self.world, command)
        fallback = self.controller.idle_targets(obs) if skill == Skill.STAND else None
        return skill, state, runtime.target(obs, skill, fallback)

    def _brake_stance_ready(self):
        runtime = self.motion
        return not (runtime and runtime.active == Skill.STOP
                    and runtime.stance_ready_ticks < SETTLE_TICKS)

    def _observe_brake_stance(self, skill):
        """An idle brake posture can be stopped before it can safely change owner."""
        if skill != Skill.STOP:
            return
        runtime = self.motion
        _, held = posture(self.world)
        velocities = self.world.spec.qvel_adr
        joint_quiet = all(np.abs(row["qvel"][velocities]).max() <= .20 for row in self._trace.rows)
        stance = joint_quiet and self._standing(held)
        runtime.stance_ready_ticks = runtime.stance_ready_ticks + 1 if stance else 0

    def _finish_brake(self, before_com):
        runtime = self.motion
        if not runtime.pending_stop:
            return False
        _, held = posture(self.world)
        qpos = self.world.data.qpos
        upright = float(1.-2.*(qpos[4]**2+qpos[5]**2))
        root_height_error = float(abs(qpos[2]-self.world.spec.stand[2]))
        root_speed = float(np.linalg.norm(self.world.data.qvel[:3]))
        after_com = self.world.data.subtree_com[self._trace.torso, :2]
        speed = float(np.linalg.norm(after_com-before_com)/POLICY_DT)
        angular = float(np.linalg.norm(self.world.data.qvel[3:6]))
        supported = self._standing(True)
        within_speed = speed <= .04 and angular <= .08
        # A balanced shallow crouch can be physically stopped. The original
        # standing geometry and root velocity still gate the squat entry.
        settled = supported and within_speed
        runtime.settled = runtime.settled + 1 if settled else 0
        runtime.stop_evidence = dict(com_speed_m_s=speed, angular_speed_rad_s=angular,
                                     linear_stop_limit_pass=speed <= .04, angular_stop_limit_pass=angular <= .08,
                                     bilateral_support_pass=supported, full_stand_ready=bool(held and supported),
                                     upright_cosine=upright, stand_upright_pass=upright >= .99,
                                     root_speed_m_s=root_speed, stand_root_speed_pass=root_speed <= .015,
                                     stand_root_height_error_m=root_height_error,
                                     stand_root_height_pass=root_height_error <= .015,
                                     consecutive_ticks=runtime.settled)
        if runtime.brake is not None:
            runtime.stop_evidence.update(elapsed_stop_s=runtime.brake_ticks*POLICY_DT,
                                         actor_age_s=min(runtime.brake_ticks, AGE_TICKS)*POLICY_DT,
                                         stance_ready_consecutive_ticks=runtime.stance_ready_ticks)
            if runtime.brake_ticks < AGE_TICKS:
                return False
        if runtime.settled < SETTLE_TICKS:
            return False
        runtime.pending_stop = False
        self._event("stopped", runtime.stop_sequence)
        return True

    def tick(self, measure=None):
        """Execute exactly one command tick on the caller's existing world."""
        if self._fault is not None:
            raise RuntimeError("Basic skill runner stopped at a native safety fault")
        if self.world.steps != self._origin_steps + self._tick*SUBSTEPS:
            raise RuntimeError("Basic skill world was advanced outside the runner")
        fallen, held = posture(self.world)
        decision = self.dispatcher.select(self._tick, fallen, held)
        if fallen or decision.skill is None:
            self._fault = {"reason": decision.reason}
            raise RuntimeError("A safe stand or squat target is unavailable")
        runtime = self.motion
        must_brake = runtime is not None and (runtime.pending_stop or runtime.active in MOTION)
        # Preserve a live squat until its original verified cancellation boundary.
        cycle = self._select_cycle(decision, self._standing(held) and not must_brake and self._brake_stance_ready())
        before_com = self.world.data.subtree_com[self._trace.torso, :2].copy() if runtime else None
        skill, state, seq = Skill.STAND, "standing", None
        if cycle is None and runtime:
            skill, state, targets = self._motion_target(decision)
            seq = runtime.stop_sequence if state in ("braking", "holding") else decision.sequence
        elif cycle is None:
            cmd = (command_vector(Skill.STAND, decision.command)
                   if (decision.command is not None and decision.command.upper_targets is not None)
                   else STAND_COMMAND)
            targets = self.controller.idle_targets(self.observer.observe(self.world, cmd))
        else:
            obs = self.observer.observe(self.world, STAND_COMMAND)
            if cycle.entry_target is None:
                targets = self.controller.cycle_target(self.world, obs, cycle.tick, cycle.yaw)
            else:
                targets = self.controller.cycle_target(self.world, obs, cycle.tick, cycle.yaw,
                                                       entry_target=cycle.entry_target)
            skill = Skill.SQUAT
            state = "finishing" if cycle.cancellation is not None else "squatting"
            seq = cycle.command.sequence

        if runtime:
            lo, hi = self.world.spec.command_ranges.T
            beak_requested = (decision.command is not None and decision.command.upper_targets is not None
                              and decision.command.upper_targets[5] != 0.)
            if (targets.shape != (18,) or not np.isfinite(targets).all()
                    or np.any(targets < lo-1e-7) or np.any(targets > hi+1e-7)
                    or (targets[5] != 0. and not beak_requested)):
                self._fault = {"reason": "invalid actuation target"}
                raise ValueError("Actor target violates the native quiet-beak command contract")
        beak_shaping = False
        if self.beak_startup is not None:
            prior_beak = targets[5]
            targets = self.beak_startup.target(
                targets, self._tick, quiet_stand=(skill == Skill.STAND and state == "standing"))
            beak_shaping = targets[5] != 0. and targets[5] != prior_beak
            if runtime:
                lo, hi = self.world.spec.command_ranges.T
                if np.any(targets < lo-1e-7) or np.any(targets > hi+1e-7):
                    self._fault = {"reason": "invalid actuation target"}
                    raise ValueError("BeakStartup target exceeded command contract")
        beak_requested = (decision.command is not None and decision.command.upper_targets is not None
                          and decision.command.upper_targets[5] != 0.)
        self._trace.rows.clear()

        def observe(world, before, record):
            self._trace(world, before, record)
            if measure is not None:
                measure(world, before, record)

        if beak_shaping or beak_requested:
            self.world.step(targets, observe)
            self.observer.set_previous(targets)
        else:
            self.controller.advance(self.world, self.observer, targets, observe)
        self._handoff_target = None
        if self.world.steps != self._origin_steps + (self._tick+1)*SUBSTEPS:
            raise RuntimeError("Expected four fixed native substeps")
        self._fault = first_safety_fault(self._trace, self.world.spec)
        if runtime:
            runtime.commit(skill, targets)
            if not self._fault:
                self._observe_brake_stance(skill)
            if not self._fault and self._finish_brake(before_com):
                state = "stopped"
                # The last braking target remains the splice anchor for the
                # next actual policy. A new squat uses its verified entry blend.
                if runtime.brake is None:
                    runtime.active = Skill.STAND
                    runtime.blend_tick = 0
                    runtime.anchor = runtime.last_target.copy()
                self._handoff_target = runtime.last_target.copy()
        if cycle is not None:
            cycle.tick += 1
            if not self._fault and cycle.tick == TICKS + EXIT_TICKS:
                _, held = posture(self.world)
                if self._standing(held):
                    state = "canceled" if cycle.cancellation is not None else "completed"
                    self._event(state, seq, cycle.cancellation)
                    self._cycle = None
                else:
                    self._fault = {"reason": "Verified squat did not reach its standing boundary"}
        if self._fault:
            state = "faulted"
            self._event(state, seq, "native safety")
        result = SkillTick(self._tick, skill, state, seq, targets.copy(), self._fault)
        self._tick += 1
        return result
