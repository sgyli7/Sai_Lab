"""Transfer measured light release increments onto a verified physical preload."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from . import gait_alternate_release as alt
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import TAIL_TICKS, controls, first_safety_fault, measure, replay, search
from .gait_native_release import SOURCE as LIGHT_PRELOAD_SOURCE, TAKEOVER
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT = OUTPUT / "gait_native_release_round2"
OUT = ROOT / "heavy_preload/release"
SEED = 261202661
BASE = np.array([.18, .30, .92, 1., .9, .012, .008, 0., 0., 0.])
LOW = np.array([.10, .06, .55, .5, .5, -.025, -.010, -.025, -.080, -.075])
HIGH = np.array([.34, .72, 1.50, 1.8, 1.5, .095, .070, .035, .080, .075])
WORK = {}


def setup(index, directory=ROOT / "heavy_preload", mass="heavy"):
    source = directory / f"trial_{index:02}.npz"
    world = NativeWorld(mass)
    neutral = world.data.subtree_com[world.model.body("torso").id].copy()
    with np.load(source) as a:
        prefix = a["targets"]
        expected = {k: a[k] for k in ("qpos", "qvel", "foot_force", "clearance")}
    trace, _ = replay(world, prefix)
    a = trace.arrays()
    exact = {k: bool(np.array_equal(a[k], v)) for k, v in expected.items()}
    if not all(exact.values()) or not score_safety(trace, world.spec)["pass"]:
        raise RuntimeError(f"Physical preload changed: {exact}")
    k = round(TAKEOVER / POLICY_DT)
    with np.load(LIGHT_PRELOAD_SOURCE) as light:
        pre = light["targets"][k - 7:k, 6:].copy()
    pre -= pre[0].copy()
    with np.load(ROOT / "recovery/trial_8_selected.npz") as light:
        release = light["targets"][k-1:k + 48, 6:].copy()
    release -= release[0].copy()
    return world, prefix, neutral, pre, release, dict(source_sha=digest(source), prefix_exact=exact,
                                                      start_load_n=a["foot_force"][-1].tolist())


def candidate(world, incoming, pre, release, parms):
    lead_s, lead_gain, tempo, swing_gain, stance_gain, dx, dz, dy, stance_roll, swing_pitch = parms
    trace = RawTrace(world)
    model, spec = world.model, world.spec
    scratch = mj.MjData(model)
    soles, issued = [], []
    swing = np.arange(12, 18)
    fitted = swing[1:]
    jacp = np.empty((3, model.nv))
    jacr = np.empty_like(jacp)
    columns = spec.qvel_adr[fitted]
    lo, hi = spec.command_ranges.T
    tt_pre = np.linspace(0., 1., len(pre))
    tt_release = np.arange(len(release)) * POLICY_DT
    q_anchor = world.data.qpos[spec.qpos_adr[swing[0]]]

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        soles.append(p)

    for tick in range(64):
        elapsed = tick * POLICY_DT
        phase = max(0., (elapsed - lead_s) / tempo)
        lead = np.array([np.interp(smooth(elapsed / lead_s), tt_pre, x) for x in pre.T])
        delta = np.array([np.interp(phase, tt_release, x) for x in release.T])
        target = incoming.copy()
        target[6:] += lead_gain * lead
        target[6:12] += stance_gain * delta[:6]
        target[swing] += swing_gain * delta[6:]
        rise = smooth(phase/.145)
        down = smooth((phase-.145)/.16)
        reach = smooth((phase-.060)/.22)
        target[7] += stance_roll * rise * (1. - .6 * down)
        target[14] += swing_pitch * rise * (1. - down)
        target[swing[0]] += rise * (q_anchor - target[swing[0]])
        if phase > 0.:
            scratch.qpos[:] = world.data.qpos
            mj.mj_kinematics(model, scratch)
            mj.mj_comPos(model, scratch)
            mj.mj_jacSite(model, scratch, jacp, jacr, trace.sites[0])
            matrix = np.vstack((jacp[:, columns], .075 * jacr[:, columns], .052 * np.eye(len(fitted))))
            task = np.r_[dx * reach, dy * rise, dz * rise * (1. - down), np.zeros(3 + len(fitted))]
            target[fitted] += np.clip(np.linalg.lstsq(matrix, task, rcond=None)[0], -.27, .27)
        target = np.clip(target, lo, hi)
        target[5] = 0.
        world.step(target, observe)
        issued.append(target.copy())
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-SUBSTEPS:]
        if first_safety_fault(recent, spec):
            break
    return trace, np.array(soles), np.array(issued)


def assess(trace, soles, spec):
    # Reuse the measured timing/contact gate with left and right channels exchanged.
    swapped = RawTrace.__new__(RawTrace)
    swapped.rows = [dict(r, foot_force=r["foot_force"][::-1], clearance=r["clearance"][::-1])
                    for r in trace.rows]
    result = alt.assess(swapped, soles[:, ::-1], spec)
    result["left_ahead_right_at_touchdown_mm"] = result.pop("right_ahead_left_at_touchdown_mm")
    for key in ("first_touch_force_n", "touchdown_sole_x_mm"):
        if result[key] is not None:
            result[key] = result[key][::-1]
    if result["first_fault"]:
        result["first_fault"]["foot_force_n"].reverse()
    else:
        result["first_fault"] = first_safety_fault(trace, spec)
    return result


def rank(row):
    start = row["stable_contact_start_s"]
    fault = row["first_fault"]
    margin = 1. if fault is None else 0. if start is None else fault["solved_time_s"] - start
    return (not row["eligible_release"], -min(.20, margin) if row["eligible_release"] else 0.,
            -row["safe_clear_s"], -row["airborne_forward_mm"],
            -row["maximum_supported_clearance_mm"] if row["maximum_supported_clearance_mm"] is not None else 1.)


def init(snapshots, incoming, pre, release, mass):
    WORK.update(world=NativeWorld(mass), snapshots=snapshots, incoming=incoming, pre=pre, release=release)


def particle(item):
    i, index, knobs = item
    w = WORK["world"]
    w.restore(WORK["snapshots"][index])
    trace, soles, _ = candidate(w, WORK["incoming"][index], WORK["pre"], WORK["release"], knobs)
    return dict(index=i, source_index=index, parameters=knobs.tolist(), **assess(trace, soles, w.spec))


def optimize(setups, mass="heavy", landing_deadline=None):
    rng = np.random.default_rng(SEED)
    snapshots = {k: s[0].snapshot() for k, s in setups.items()}
    commands = {k: s[1][-1] for k, s in setups.items()}
    indices = tuple(setups)
    pre, release = setups[indices[0]][3:5]
    mean, std = BASE.copy(), .26 * (HIGH - LOW)
    trials = []

    def ordering(row):
        late = landing_deadline is not None and (row["loaded_touchdown_s"] is None
                                                 or row["loaded_touchdown_s"] >= landing_deadline)
        normal = rank(row)
        return (normal[0], late, *normal[1:])

    with ProcessPoolExecutor(2, initializer=init, initargs=(snapshots, commands, pre, release, mass)) as pool:
        for repeat in range(6):
            proposal = np.clip(rng.normal(mean, std, (32, len(mean))), LOW, HIGH)
            proposal[:2] = mean
            tasks = [(len(trials) + i, indices[i % len(indices)], q) for i, q in enumerate(proposal)]
            trials += list(pool.map(particle, tasks))
            elite = sorted(trials, key=ordering)[:8]
            params = np.array([r["parameters"] for r in elite])
            mean = params.mean(axis=0)
            std = np.maximum(.06 * (HIGH - LOW), .67 * params.std(axis=0) + .33 * std)
            print(f"{len(trials)} best={elite[0]['index']} air={elite[0]['safe_clear_s']:.3f} "
                  f"qualified={sum(r['eligible_release'] for r in trials)}", flush=True)
    return sorted(trials, key=ordering)


def recover(prefix, targets, result, neutral, mass="heavy", output=OUT, swing=0):
    cut = result["recovery_cut_substeps"] // SUBSTEPS
    start = np.vstack((prefix, targets[:cut]))
    w = NativeWorld(mass)
    trace, _ = replay(w, start)
    if not score_safety(trace, w.spec)["pass"]:
        raise RuntimeError("Recovery would begin after a native fault")
    loads = trace.rows[-1]["foot_force"].tolist()
    touchdown = np.array(result["touchdown_sole_x_mm"]) / 1000.
    floor = touchdown - .015
    floor[swing] = max(floor[swing], result["swing_origin_x_mm"] / 1000. + .015)
    frame = touchdown, floor
    recorded = targets[np.minimum(np.arange(cut, cut + TAIL_TICKS), len(targets) - 1)]
    blend = smooth((np.arange(TAIL_TICKS)*POLICY_DT - .08) / .22)[:, None]
    baseline = recorded + blend * (targets[cut - 1] - recorded)
    best, particles = search(w.snapshot(), baseline, neutral, frame, 2)
    actions = np.vstack((start, controls(w, baseline, np.array(best["knots_rad"]))))
    fresh = NativeWorld(mass)
    full, sole = replay(fresh, actions)
    verify = measure(full, sole, neutral, frame)
    error = max(float(np.max(np.abs(np.asarray(v) - best["metrics"][k]))) for k, v in verify.items())
    safety = score_safety(full, fresh.spec)
    if error > 1.e-7:
        raise RuntimeError("Full native recovery replay changed from search")
    write_json(output / "recovery_trials.json", particles)
    write_npz(output / "recovery.npz", **full.arrays(), sole_position=sole, targets=actions)
    physical = (safety["pass"] and verify["bilateral_fraction"] == 1.
                and verify["max_torso_tilt_deg"] < 12. and verify["max_root_speed_m_s"] < .08
                and verify["max_root_angular_rad_s"] < .55
                and verify["retreat_from_touchdown_mm"][swing] < 15.)
    return dict(admitted=bool(best["admission"] and safety["pass"]), physical_half_second_pass=bool(physical),
                safety=safety, metrics=verify,
                replay_error=error, first_fault=first_safety_fault(full, fresh.spec),
                takeover_s=w.data.time, takeover_load_n=loads)


def verify_hold(result, mass="heavy", output=OUT):
    path = output / "recovery.npz"
    w = NativeWorld(mass)
    origin = w.data.subtree_com[w.model.body("torso").id, 0]
    with np.load(path) as saved:
        target = saved["targets"]
        route = np.vstack((target, np.repeat(target[-1:], round(2. / POLICY_DT), axis=0)))
        trace, soles = replay(w, route)
        data = trace.arrays()
        exact = {key: bool(np.array_equal(saved[key], data[key][:len(saved[key])]))
                 for key in ("qpos", "qvel", "foot_force", "clearance")}
    if not all(exact.values()):
        raise RuntimeError("Heavy held-command prefix changed after a fresh native replay")
    window = slice(-round(2. / PHYSICS_DT), None)
    q = data["qpos"][window, 3:7]
    speed = np.linalg.norm(data["qvel"][window, :3], axis=1)
    rate = np.linalg.norm(data["qvel"][window, 3:6], axis=1)
    tilt = np.rad2deg(np.arccos(np.clip(1. - 2. * np.square(q[:, 1:3]).sum(axis=1), -1., 1.)))
    loads = data["foot_force"][window].min(axis=0)
    positions = soles[window, :, :2]
    drift = 1000. * np.linalg.norm(positions - positions[0], axis=2).max(axis=0)
    safety = score_safety(trace, w.spec)
    record = dict(exact_replay=exact, source_sha256=digest(path), safety=safety,
                  first_fault=first_safety_fault(trace, w.spec), duration_s=w.data.time,
                  hold_s=2., min_load_n=loads.tolist(), max_tilt_deg=float(tilt.max()),
                  max_root_velocity_m_s=float(speed.max()), max_root_rate_rad_s=float(rate.max()),
                  com_forward_mm=float(1000. * (data["com"][-1, 0] - origin)),
                  final_sole_x_mm=(1000. * soles[-1, :, 0]).tolist(),
                  retreat_from_touchdown_mm=(np.array(result["touchdown_sole_x_mm"])
                                             - 1000. * soles[-1, :, 0]).tolist(),
                  sole_drift_during_hold_mm=drift.tolist())
    write_json(output / "hold_replay.json", record)
    write_npz(output / "hold_replay.npz", **data, sole_position=soles, targets=route)
    return record


def main(mass="heavy", directory=ROOT / "heavy_preload", indices=(1, 2), landing_deadline=None):
    output = directory / "release"
    setups = {k: setup(k, directory, mass) for k in indices}
    trials = optimize(setups, mass, landing_deadline)
    best = trials[0]
    w, prefix, neutral, pre, rel, meta = setups[best["source_index"]]
    trace, soles, targets = candidate(w, prefix[-1], pre, rel, best["parameters"])
    replay_result = assess(trace, soles, w.spec)
    if any(replay_result[k] != best[k] for k in replay_result):
        raise RuntimeError("Selected native release changed after snapshot search")
    route = np.vstack((prefix, targets))
    audit, positions = replay(NativeWorld(mass), route)
    a, b = audit.arrays(), trace.arrays()
    if not all(np.array_equal(a[k][-len(trace.rows):], b[k]) for k in ("qpos", "qvel", "foot_force", "clearance")):
        raise RuntimeError("Fresh full-route replay changed heavy release")
    write_npz(output / "selected_release.npz", **a, sole_position=positions, targets=route)
    write_json(output / "release_trials.json", trials)
    recovery = recover(prefix, targets, replay_result, neutral, mass, output) if best["eligible_release"] else None
    touchdown = best["loaded_touchdown_s"]
    eligible = [row for row in trials if row["eligible_release"]]
    result = dict(source=meta, searched=len(trials), qualifying=sum(t["eligible_release"] for t in trials),
                  selected=best, recovery=recovery,
                  hold=verify_hold(best, mass, output) if recovery and recovery["physical_half_second_pass"] else None,
                  earliest_qualifying_release=min(eligible, key=lambda row: row["loaded_touchdown_s"])
                  if eligible else None,
                  safe_qualified_release_tails=sum(row["release_tail_safe"] for row in eligible),
                  selected_landing_advance_vs_prior_light_s=(10.475 - touchdown if mass == "light"
                                                             and touchdown is not None else None),
                  first_fault_counts=dict(Counter((x["first_fault"]["axis"] or "contact")
                                                  if x["first_fault"] else "none" for x in trials)))
    write_json(output / "decision.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rapid-light", action="store_true")
    args = parser.parse_args()
    if args.rapid_light:
        main("light", ROOT / "rapid_preparation/phase_2.34", (0, 1), 6.)
    else:
        main()
