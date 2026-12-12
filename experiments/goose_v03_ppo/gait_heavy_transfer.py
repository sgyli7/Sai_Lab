"""Bounded heavy-plant transfer of the verified light four-placement trace."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import (CONTROL_LIMIT, POPULATIONS, SEED, SETTLED_SAMPLES,
                                    TAIL_TICKS, controls, first_safety_fault, measure, replay)
from .gait_retarget import (MANIFEST, Retarget, Variant, anchored_goals, digest, feet,
                            load_reference, measured_step, smooth)
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, write_json, write_npz


OUT = OUTPUT / "gait_heavy_round2"
SOURCE = OUTPUT / "gait_landing_round2/fourth/selected_replay.npz"
LIGHT_STAGE_END = 189
WINDOWS = (145, 175)


def initial_com(world):
    return world.data.subtree_com[world.model.body("torso").id].copy()


def save_replay(name, trace, positions, actions, report):
    write_json(OUT / f"{name}.json", report)
    write_npz(OUT / f"{name}.npz", **trace.arrays(), sole_position=positions, targets=actions)


def direct(hot, actions, light):
    world = NativeWorld("heavy", hot)
    trace = RawTrace(world)
    pos, first_contact = [], []

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        pos.append(p)
        row = trace.rows[-1]
        if row["forbidden_force"] <= .5 or first_contact:
            return
        for i in range(w.data.ncon):
            contact = w.data.contact[i]
            ids = [int(g) for g in contact.geom]
            bodies = [int(w.model.geom_bodyid[g]) for g in ids]
            if 0 not in bodies or any(b in trace.feet for b in bodies):
                continue
            reaction = np.zeros(6)
            mj.mj_contactForce(w.model, w.data, i, reaction)
            first_contact.append(dict(geometry=[mj.mj_id2name(w.model, mj.mjtObj.mjOBJ_GEOM, g)
                                                for g in ids],
                                      positive_normal_n=float(reaction[0])))

    for action in actions:
        world.step(action, observe)
    pos = np.asarray(pos)
    a = trace.arrays()
    stage = LIGHT_STAGE_END * SUBSTEPS
    first_stage = measured_step(pos[:stage], trace.rows[:stage], 1)
    safety = score_safety(trace, world.spec)
    report = dict(mass_kg=world.spec.mass, hot=hot, source_sha=digest(SOURCE),
                  safety=safety, first_fault=first_safety_fault(trace, world.spec),
                  first_forbidden_contacts=first_contact, first_stage=first_stage,
                  stage1_heavy_minus_light_com_mm=((a["com"][stage - 1] - light["com"][stage - 1]) * 1000.).tolist(),
                  stage1_heavy_minus_light_sole_x_mm=((pos[stage - 1, :, 0]
                                                        - light["sole_position"][stage - 1, :, 0]) * 1000.).tolist(),
                  early_com_deltas_mm={str(i * PHYSICS_DT): ((a["com"][i] - light["com"][i]) * 1000.).tolist()
                                       for i in (0, 100, 200, 300, 400, 500, 570)})
    save_replay("direct_hot" if hot else "direct_cold", trace, pos, actions, report)
    return report


def objective(trace, pos, neutral_com, desired, touchdown_x):
    world_foot_center = pos[-SETTLED_SAMPLES:, :, 1].mean(axis=1)
    rows = trace.rows[-SETTLED_SAMPLES:]
    com = np.array([r["com"] for r in rows])
    state = measure(trace, pos, neutral_com)
    state["com_error_mm"] = (1000. * (com.mean(axis=0) - desired["com"])).tolist()
    state["relative_lateral_error_mm"] = float(1000. * abs(
        (com[:, 1] - world_foot_center).mean() - desired["relative_lateral"]))
    state["footprint_retreat_mm"] = (1000. * (touchdown_x - pos[-1, :, 0])).tolist()
    mean_force = np.array([r["foot_force"] for r in rows]).mean(axis=0)
    state["left_load_fraction"] = float(mean_force[0] / mean_force.sum())
    q = np.array([r["qpos"][3:7] for r in rows])
    angular = 2. * np.arccos(np.clip(np.abs(q @ desired["orientation"]), 0., 1.))
    state["mean_torso_error_deg"] = float(np.rad2deg(angular.mean()))
    return state


def rank(state, safety, knots):
    sx, sy, sz = np.abs(state["com_error_mm"])
    support = 1. - state["bilateral_fraction"]
    tilt = max(0., state["max_torso_tilt_deg"] / 12. - 1.)
    speed = max(0., state["max_root_speed_m_s"] / .08 - 1.)
    angular = max(0., state["max_root_angular_rad_s"] / .55 - 1.)
    physical = (8. * support + 2. * (tilt + speed + angular)
                + sx / 20. + sy / 22. + sz / 15.
                + .25 * state["relative_lateral_error_mm"] / 18.
                + .15 * state["mean_torso_error_deg"] / 8.
                + .20 * state["rms_root_speed_m_s"] / .08
                + .20 * state["rms_root_angular_rad_s"] / .55
                + .12 * max(0., state["footprint_retreat_mm"][1]) / 20.
                + .04 * float(np.linalg.norm(knots)))
    violations = (max(0., safety["joint_range_excess_rad"] / .001 - 1.)
                  + max(0., safety["forbidden_ground_force_peak_n"] / .5 - 1.)
                  + max(0., -safety["self_penetration_min_m"] / 1.e-6 - 1.))
    pass_gate = (safety["pass"] and support == tilt == speed == angular == 0.
                 and sx < 20. and sy < 22. and sz < 15. and state["relative_lateral_error_mm"] < 25.)
    return (int(not safety["pass"]), float(violations), float(physical)), bool(pass_gate)


WORK = {}


def initialize(snapshot, baseline, neutral, desired, touchdown_x):
    WORK.update(world=NativeWorld("heavy"), snapshot=snapshot, baseline=baseline,
                neutral=neutral, desired=desired, touchdown=touchdown_x)


def particle(item):
    i, knots = item
    w = WORK["world"]
    w.restore(WORK["snapshot"])
    actions = controls(w, WORK["baseline"], knots)
    tr, pos = replay(w, actions)
    safety = score_safety(tr, w.spec)
    state = objective(tr, pos, WORK["neutral"], WORK["desired"], WORK["touchdown"])
    key, admit = rank(state, safety, knots)
    return dict(index=i, knots_rad=knots.tolist(), key=list(key), admitted=admit, safety=safety, metrics=state)


def optimize(snapshot, baseline, neutral, desired, touchdown_x):
    rng = np.random.default_rng(SEED)
    mean = np.zeros(20)
    deviation = np.full(20, .055)
    candidates = []
    with ProcessPoolExecutor(2, initializer=initialize,
                             initargs=(snapshot, baseline, neutral, desired, touchdown_x)) as pool:
        for size in POPULATIONS:
            values = np.clip(rng.normal(mean, deviation, (size, len(mean))), -CONTROL_LIMIT, CONTROL_LIMIT)
            values[0] = mean
            candidates += list(pool.map(particle, enumerate(values, len(candidates))))
            elite = sorted(candidates, key=lambda p: p["key"])[:8]
            knots = np.array([p["knots_rad"] for p in elite])
            mean = knots.mean(axis=0)
            deviation = np.maximum(.012, .65 * knots.std(axis=0) + .35 * deviation)
    return min(candidates, key=lambda p: (not p["admitted"], p["key"])), candidates


def recover(actions, cutoff, desired):
    world = NativeWorld("heavy")
    neutral = initial_com(world)
    prefix = actions[:cutoff]
    tr, pos = replay(world, prefix)
    prefix_safety = score_safety(tr, world.spec)
    if not prefix_safety["pass"] or min(tr.rows[-1]["foot_force"]) <= 10.:
        raise RuntimeError("World does not reach a safe and loaded post-touchdown takeover")
    start = world.data.time
    n = round(2.875 / PHYSICS_DT)
    touchdown_x = pos[n - 1, :, 0]
    baseline = actions[np.minimum(np.arange(cutoff, cutoff + TAIL_TICKS), LIGHT_STAGE_END - 1)]
    best, particles = optimize(world.snapshot(), baseline, neutral, desired, touchdown_x)
    knots = np.array(best["knots_rad"])
    route = np.vstack((prefix, controls(world, baseline, knots)))
    fresh = NativeWorld("heavy")
    replay_trace, replay_pos = replay(fresh, route)
    safety = score_safety(replay_trace, fresh.spec)
    state = objective(replay_trace, replay_pos, neutral, desired, touchdown_x)
    key, admit = rank(state, safety, knots)
    replay_error = max(float(np.max(np.abs(np.array(v) - np.array(best["metrics"][k]))))
                       for k, v in state.items())
    if replay_error > 1.e-7:
        raise RuntimeError(f"Fresh replay changed candidate metrics by {replay_error}")
    report = dict(admitted=admit, selected=best["index"], key=list(key), takeover_s=start,
                  takeover_force_n=tr.rows[-1]["foot_force"].tolist(), safety=safety, metrics=state,
                  baseline=particles[0], replay_error=replay_error, candidates=len(particles),
                  first_fault=first_safety_fault(replay_trace, fresh.spec))
    name = f"cold_recovery_{cutoff}"
    save_replay(name, replay_trace, replay_pos, route, report)
    write_json(OUT / f"{name}_particles.json", particles)
    print(json.dumps({"recovery": name, **report}), flush=True)
    return report, route


def next_support(recovery, hot, reanchor=True):
    swing = 0
    w = NativeWorld("heavy", hot)
    trace = RawTrace(w)
    rt = Retarget(w, trace)
    sols, actions = [], list(recovery)

    def observe(world, before, record):
        trace(world, before, record)
        soles, _ = feet(trace.scratch, trace.sites)
        sols.append(soles)

    neutral = initial_com(w)
    for u in recovery:
        w.step(u, observe)
    origin = len(trace.rows)
    if not score_safety(trace, w.spec)["pass"]:
        result = dict(hot=hot, error="recovery prefix unsafe", first_fault=first_safety_fault(trace, w.spec))
        save_replay("next_hot" if hot else "next_cold", trace, sols, actions, result)
        return result
    if not reanchor:
        return trace, sols
    rt.update(w.data.qpos)
    anchor_p, anchor_r = feet(rt.scratch, rt.sites)
    anchor_c = rt.scratch.subtree_com[trace.torso].copy()
    cases = json.loads(MANIFEST.read_text())["cases"]
    case = next(c for c in cases if c["case"] == "heavy_cold_left")
    path = Path(case["force_trace"])
    if digest(path) != case["source_sha"] or not case["safety"]["pass"]:
        raise RuntimeError("Heavy left reference does not match manifest")
    source = load_reference(w.model, rt.scratch, trace.sites, trace.torso, path)
    v = Variant("heavy_recovered_live", .45, .08, 3.76, .60, 0)
    incoming = recovery[-1]
    for tick in range(round(v.start / POLICY_DT), round(v.cut / POLICY_DT) + 1):
        p, r, c, weights, elapsed = anchored_goals(source, tick, round(v.start / POLICY_DT),
                                                    anchor_p, anchor_r, anchor_c, swing, v)
        rt.update(w.data.qpos)
        target = source.targets[tick].copy()
        target[rt.legs] += np.clip(v.gain * rt.solve(p, r, c, weights)[6:], -v.limit, v.limit)
        blend = smooth(elapsed / .80)
        target = np.clip(incoming + blend * (target - incoming), *w.spec.command_ranges.T)
        target[w.spec.names.index("beak_input_rotor")] = 0.
        w.step(target, observe)
        actions.append(target.copy())
        if first_safety_fault(trace, w.spec):
            break
    result = dict(hot=hot, next_step_ref_sha=case["source_sha"], safety=score_safety(trace, w.spec),
                  next_step=measured_step(sols[origin:], trace.rows[origin:], swing),
                  com_forward_mm=float(1000. * (trace.rows[-1]["com"][0] - neutral[0])),
                  first_fault=first_safety_fault(trace, w.spec),
                  recovered_pose_com_mm=(1000. * anchor_c).tolist())
    save_replay("next_hot" if hot else "next_cold", trace, sols, actions, result)
    return result


def main():
    with np.load(SOURCE) as source:
        light = {key: source[key] for key in ("targets", "com", "qpos", "sole_position")}
    u = light["targets"]
    heavy = NativeWorld("heavy")
    light_neutral = initial_com(NativeWorld())
    heavy_neutral = initial_com(heavy)
    k = LIGHT_STAGE_END * SUBSTEPS - 1
    desired = dict(com=heavy_neutral + (light["com"][k] - light_neutral),
                   relative_lateral=float(light["com"][k, 1] - light["sole_position"][k, :, 1].mean()),
                   orientation=light["qpos"][k, 3:7])
    if np.any(u[:, heavy.spec.names.index("beak_input_rotor")]):
        raise RuntimeError("Source assumes quiet beak command")
    with ProcessPoolExecutor(2) as pool:
        direct_runs = list(pool.map(partial(direct, actions=u, light=light), (False, True)))
    recovered = [recover(u, cutoff, desired) for cutoff in WINDOWS]
    best, route = min(recovered, key=lambda x: (not x[0]["admitted"], x[0]["key"]))
    next_runs = []
    if best["admitted"]:
        next_runs = [next_support(route, False), next_support(route, True)]
    result = dict(qualified=False, source=str(SOURCE.relative_to(OUTPUT)),
                  desired_heavy_com_mm=(1000. * desired["com"]).tolist(),
                  direct=direct_runs, recoveries=[r for r, _ in recovered], winner=best, next=next_runs)
    write_json(OUT / "decision.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
