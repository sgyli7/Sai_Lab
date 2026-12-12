"""Exercise the optional live R3 entry on two native cases and replay issued targets."""

import argparse
from pathlib import Path

import numpy as np

from .basic_skill_runner import BasicSkillRunner, STAND_COMMAND
from .continuous import replay
from .dispatch import Command, Skill
from .live_motion import BLEND_TICKS, MotionPublication, RUN_HZ, WALK_HZ
from .plant import NativeWorld, POLICY_DT, digest, write_json, write_npz


def check_case(mass, hot, publication, out):
    world = NativeWorld(mass, hot)
    runner = BasicSkillRunner(world, motion_publications=publication)
    initial = world.snapshot()
    qpos, qvel = [world.data.qpos.copy()], [world.data.qvel.copy()]
    targets, phases, states = [], [], []
    queued = {
        100: Command(1, 100, 150, Skill.WALK, vx=.4),
        249: Command(2, 249, 151, Skill.RUN, vx=.70),
        600: Command(4, 600, 850, Skill.SQUAT, look_yaw=.20),
    }
    if not hot:
        queued[399] = Command(3, 399, 10, Skill.STOP)
    from .v02_run_eval import Runtime as ReferenceRuntime

    stop_tick = 400 if hot else 399
    reference = ReferenceRuntime(world, publication[Skill.RUN].actor, publication[Skill.WALK].actor, 0.)
    splice = []
    failure = None
    for tick in range(800):
        if tick in queued:
            runner.submit(queued[tick])
        phase = runner.motion.phase
        steps = world.steps
        prior_history = runner.observer.history
        prior_target = runner.observer.previous[0].numpy().copy()
        check_splice = stop_tick <= tick < stop_tick+BLEND_TICKS
        if check_splice:
            if tick == stop_tick:
                reference.active = runner.motion.active
                reference.last_target = runner.motion.last_target.copy()
            reference.history = prior_history[0].numpy().copy()
            reference.previous = prior_target
            reference.phase = phase
            want, weight, ref_phase = reference.action("walk", STAND_COMMAND)
        try:
            current = runner.tick()
        except (RuntimeError, ValueError) as exc:
            phase = "plant" if world.steps != steps else "actor_or_dispatch"
            failure = {"tick": tick, "phase": phase, "reason": str(exc)}
            break
        if check_splice:
            assert current.skill == Skill.WALK and current.state == "braking"
            max_error = float(abs(current.targets-want).max())
            np.testing.assert_allclose(current.targets, want, atol=2e-6, rtol=0.)
            splice.append(dict(tick=tick, blend_weight=weight, phase_rad=ref_phase,
                               target_max_error_rad=max_error))
        targets.append(current.targets.copy())
        phases.append(phase)
        states.append({"tick": tick, "skill": current.skill, "state": current.state,
                       "sequence": current.sequence, "stop_evidence": runner.motion.stop_evidence
                       if current.state in ("braking", "stopped") else None})
        history = runner.observer.history[0].numpy()
        np.testing.assert_array_equal(history[-1, -18:], prior_target)
        if prior_history is not None:
            np.testing.assert_array_equal(history[:-1], prior_history[0, 1:].numpy())
        qpos.append(world.data.qpos.copy())
        qvel.append(world.data.qvel.copy())
        if current.fault:
            failure = {"tick": tick, "phase": "native safety", "reason": current.fault}
            break
    final = world.snapshot()
    result = dict(initial=initial, final=final, qpos=qpos, qvel=qvel,
                  targets=targets, failure=failure)
    cold = replay(NativeWorld(mass, hot), result)
    assert all(cold.values()), cold
    for issued, subsequent in zip(states, phases[1:]):
        hz = RUN_HZ if issued["skill"] == Skill.RUN else WALK_HZ
        expected = (phases[issued["tick"]] + 2*np.pi*hz*POLICY_DT) % (2*np.pi)
        np.testing.assert_allclose(subsequent, expected, rtol=0., atol=1e-12)
    assert final["steps"] - initial["steps"] == 4*len(targets)
    stops = [s["tick"] for s in states if s["state"] == "stopped"]
    squats = [s["tick"] for s in states if s["skill"] == Skill.SQUAT]
    assert not squats or (stops and min(squats) > min(stops))
    out.mkdir(parents=True, exist_ok=True)
    trace = out/"issued.npz"
    write_npz(trace, targets=np.asarray(targets), qpos=np.asarray(qpos), qvel=np.asarray(qvel),
              phase_rad=np.asarray(phases), initial_integration=initial["integration"],
              final_integration=final["integration"])
    brake_rows = [state["stop_evidence"] for state in states if state["stop_evidence"] is not None]
    criteria = ("linear_stop_limit_pass", "angular_stop_limit_pass", "bilateral_support_pass",
                "full_stand_ready", "stand_upright_pass", "stand_root_speed_pass", "stand_root_height_pass")
    return dict(mass=mass, hot=hot, diagnostic_only=True, issued_ticks=len(states), first_fault=failure,
                first_brake_sample=brake_rows[0] if brake_rows else None,
                brake_criteria_failed_ticks={key: sum(not row[key] for row in brake_rows) for key in criteria},
                max_consecutive_settle_ticks=max((row["consecutive_ticks"] for row in brake_rows),default=0),
                walk_brake_reference_splice=splice, cold_replay=cold, trace_sha256=digest(trace), stopped_ticks=stops,
                squat_ticks=len(squats), method="lease expiry" if hot else "explicit STOP",
                events=runner.events, dispatcher_events=runner.dispatcher.events, states=states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in ("walk", "run"):
        parser.add_argument(f"--{mode}-actor", type=Path, required=True)
        parser.add_argument(f"--{mode}-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pubs = {Skill.WALK: MotionPublication(args.walk_actor, args.walk_receipt),
            Skill.RUN: MotionPublication(args.run_actor, args.run_receipt)}
    overview = {skill: {"actor": str(bound.actor.resolve()), "actor_sha256": digest(bound.actor),
                        "release_receipt_sha256": digest(bound.receipt)}
                for skill, bound in pubs.items()}
    for mass, hot in (("light", False), ("heavy", True)):
        label = f"{mass}_{'hot' if hot else 'cold'}"
        panel = check_case(mass, hot, pubs, args.out/label)
        write_json(args.out/label/"report.json", panel)
        overview[label] = {k:v for k,v in panel.items() if k not in ("states", "dispatcher_events")}
    write_json(args.out/"summary.json", overview)


if __name__ == "__main__":
    main()
