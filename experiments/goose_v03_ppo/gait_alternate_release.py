"""Native right release from the recovered left-loaded physical state."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import (TAIL_TICKS, controls, first_safety_fault, measure, replay, search)
from .gait_native_release import TAKEOVER
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ROOT = OUTPUT / "gait_native_release_round2"
SOURCE = ROOT / "load_left_advance/trial_01.npz"
REFERENCE = ROOT / "recovery/trial_8_selected.npz"
OUT = ROOT / "alternate"
COUNT = 48
SEED = 26120262
ORIGIN = np.array([1., 1., 1., .020, .010, -.010, .00, .00, .00, .00])
LOW = np.array([.62, .45, .28, -.010, -.012, -.045, -.09, -.10, -.12, -.09])
HIGH = np.array([1.55, 1.80, 1.60, .105, .080, .040, .09, .10, .12, .09])
WORK = {}


def begin(source=SOURCE, mass="light"):
    world = NativeWorld(mass)
    neutral = world.data.subtree_com[world.model.body("torso").id].copy()
    with np.load(source) as a:
        prefix = a["targets"]
        expected = {k: a[k] for k in ("qpos", "qvel", "foot_force", "clearance")}
    trace, _ = replay(world, prefix)
    rows = trace.arrays()
    match = {k: bool(np.array_equal(v, rows[k])) for k, v in expected.items()}
    if not all(match.values()) or not score_safety(trace, world.spec)["pass"]:
        raise RuntimeError(f"Native alternate prefix not exact and safe: {match}")
    with np.load(REFERENCE) as a:
        ref = a["targets"]
    origin = round(TAKEOVER / POLICY_DT)
    relative = ref[origin - 1:origin + COUNT, 6:] - ref[origin - 1, 6:]
    # Sagittal reflection reverses axial X/Z; raw pitch signs switch because
    # native opposing pitch axes already have mirrored anatomical conventions.
    mirror = -np.c_[relative[:, 6:], relative[:, :6]]
    return world, prefix, neutral, mirror, match


def release(world, baseline, mirror, params, yaw_unload=None, fixed_other_targets=None):
    tempo, swing_amp, stance_amp, dx, dz, dy, yaw, hip, ankle, slope = params
    trace = RawTrace(world)
    scratch = mj.MjData(world.model)
    sole, issued = [], []
    spec = world.spec
    right = np.arange(6, 12)
    fitted = right if yaw_unload is None else right[1:]
    qvel = spec.qvel_adr[fitted]
    yaw_axis = right[0]
    yaw_anchor = world.data.qpos[spec.qpos_adr[yaw_axis]]
    jacp = np.empty((3, world.model.nv))
    jacr = np.empty_like(jacp)
    lo, hi = spec.command_ranges.T
    profiles = np.arange(len(mirror)) * POLICY_DT
    stance_trim = np.array([0., hip, slope, 0., 0., ankle])

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        sole.append(p)

    for tick in range(COUNT):
        time = tick * POLICY_DT
        phase = time / tempo
        delta = np.array([np.interp(phase, profiles, row) for row in mirror.T])
        delta[:6] *= swing_amp
        delta[6:] *= stance_amp
        rise = smooth(phase / .16)
        down = smooth((phase - .16) / .16)
        reach = smooth((phase - .065) / .22)
        fade = 1. - .55 * smooth((phase - .30) / .38)
        target = baseline.copy()
        target[6:] += delta
        target[12:] += rise * fade * stance_trim
        scratch.qpos[:] = world.data.qpos
        mj.mj_kinematics(world.model, scratch)
        mj.mj_comPos(world.model, scratch)
        mj.mj_jacSite(world.model, scratch, jacp, jacr, trace.sites[1])
        design = np.vstack((jacp[:, qvel], .075 * jacr[:, qvel], .052 * np.eye(len(fitted))))
        residual = np.r_[dx * reach, -dy * rise * fade, dz * rise * (1. - down),
                         np.zeros(3 + len(fitted))]
        change = np.linalg.lstsq(design, residual, rcond=None)[0]
        target[fitted] += np.clip(change, -.28, .28)
        target[yaw_axis] += yaw * rise
        if yaw_unload is not None:
            horizon, blend_s = yaw_unload
            blend = smooth(time / blend_s)
            neutral_yaw = yaw_anchor - horizon * world.data.qvel[spec.qvel_adr[yaw_axis]]
            target[yaw_axis] += blend * (neutral_yaw - target[yaw_axis])
            if fixed_other_targets is not None and tick < len(fixed_other_targets):
                value = target[yaw_axis]
                target = fixed_other_targets[tick].copy()
                target[yaw_axis] = value
        target = np.clip(target, lo, hi)
        target[5] = 0.
        world.step(target, observe)
        issued.append(target.copy())
        latest = RawTrace.__new__(RawTrace)
        latest.rows = trace.rows[-SUBSTEPS:]
        if first_safety_fault(latest, spec):
            break
    return trace, np.array(sole), np.array(issued)


def assess(trace, sole, spec):
    fault = first_safety_fault(trace, spec)
    n = len(trace.rows) if fault is None else next(
        i for i, r in enumerate(trace.rows) if r["time"] + PHYSICS_DT >= fault["solved_time_s"] - 1.e-8)
    valid = trace.rows[:n]
    f = np.array([r["foot_force"] for r in valid])
    c = np.array([r["clearance"] for r in valid])
    support = f[:, 0] > 10.
    swing = support & (f[:, 1] < .5) & (c[:, 1] > .005)
    spans = np.flatnonzero(np.diff(np.r_[False, swing, False])).reshape(-1, 2)
    a, b = max(spans, key=lambda pair: pair[1] - pair[0]) if len(spans) else (0, 0)
    loaded = support & (f[:, 1] > 5.)
    loaded[:b] = False
    bouts = np.flatnonzero(np.diff(np.r_[False, loaded, False])).reshape(-1, 2)
    touch = next((i for i, j in bouts if b > a), None)
    eligible = [(i, j) for i, j in bouts if b > a and j - i >= 5]
    boundary = None
    loaded_start = None
    for i, j in eligible:
        cut = ((i + 4 + SUBSTEPS - 1) // SUBSTEPS) * SUBSTEPS
        if cut <= j:
            boundary, loaded_start = int(cut), int(i)
            break
    travel = float(1000. * (sole[touch, 1, 0] - sole[a, 1, 0])) if touch is not None else 0.
    ahead = float(1000. * (sole[touch, 1, 0] - sole[touch, 0, 0])) if touch is not None else None
    safe_original = score_safety(trace, spec)["pass"]
    qualified = bool(boundary is not None and (b - a) * PHYSICS_DT >= .04 and travel >= 30.)
    quality = ((b - a) * PHYSICS_DT + .002 * np.clip(travel, -30., 90.)
               + .001 * np.clip(ahead if ahead is not None else -65., -80., 65.))
    height = float(np.max(np.where(support, c[:, 1] - .00008 * f[:, 1], -.1)))
    # Search priority is native safety through the actual landing takeover,
    # then slope and travel. Contact after the takeover is a separate problem.
    key = (int(not qualified), int(boundary is None), int(not safe_original),
           -float(quality if b > a else height), -height)
    return dict(key=key, eligible_release=qualified, release_tail_safe=safe_original,
                safe_clear_s=float((b - a) * PHYSICS_DT),
                maximum_supported_clearance_mm=float(1000. * c[support, 1].max()) if support.any() else None,
                loaded_touchdown_s=valid[touch]["time"] + PHYSICS_DT if touch is not None else None,
                first_touch_force_n=f[touch].tolist() if touch is not None else None,
                min_stance_force_in_air_n=float(f[a:b, 0].min()) if b > a else None,
                swing_origin_x_mm=float(1000. * sole[a, 1, 0]) if b > a else None,
                touchdown_sole_x_mm=(1000. * sole[touch, :, 0]).tolist() if touch is not None else None,
                airborne_forward_mm=travel, right_ahead_left_at_touchdown_mm=ahead,
                recovery_cut_substeps=boundary,
                stable_contact_start_s=valid[loaded_start]["time"]+PHYSICS_DT if loaded_start is not None else None,
                first_fault=fault)


def init(state, baseline, mirror):
    WORK.update(world=NativeWorld(), state=state, baseline=baseline, mirror=mirror)


def particle(item):
    index, params = item
    w = WORK["world"]
    w.restore(WORK["state"])
    trace, sole, _ = release(w, WORK["baseline"], WORK["mirror"], params)
    return dict(index=index, parameters=params.tolist(), **assess(trace, sole, w.spec))


def optimize(world, baseline, mirror):
    rng = np.random.default_rng(SEED)
    mean = ORIGIN.copy()
    deviation = .27 * (HIGH - LOW)
    trials = []
    with ProcessPoolExecutor(2, initializer=init, initargs=(world.snapshot(), baseline, mirror)) as pool:
        for _ in range(6):
            bunch = np.clip(rng.normal(mean, deviation, (32, len(mean))), LOW, HIGH)
            bunch[0] = mean
            trials += list(pool.map(particle, enumerate(bunch, len(trials))))
            elite = sorted(trials, key=lambda a: a["key"])[:8]
            knots = np.array([r["parameters"] for r in elite])
            mean = knots.mean(axis=0)
            deviation = np.maximum(.09 * (HIGH - LOW), .65 * knots.std(axis=0) + .35 * deviation)
            print(json.dumps(dict(trials=len(trials), best=elite[0])), flush=True)
    return sorted(trials, key=lambda a: a["key"])


def save_release(name, prefix, targets, suffix, initial_time):
    route = np.vstack((prefix, targets))
    audit, sole = replay(NativeWorld(), route)
    data = audit.arrays()
    exact = all(np.array_equal(data[k][-len(suffix.rows):], v)
                for k, v in suffix.arrays().items() if k in ("qpos", "qvel", "foot_force", "clearance"))
    if not exact:
        raise RuntimeError("Fresh native replay changed the source trajectory")
    write_npz(OUT / name, **data, sole_position=sole, targets=route, release_started_s=initial_time)


def main():
    world, prefix, neutral, mirror, exact = begin()
    trials = optimize(world, prefix[-1], mirror)
    best = trials[0]
    initial_time = world.data.time
    trace, sole, release_targets = release(world, prefix[-1], mirror, best["parameters"])
    if assess(trace, sole, world.spec) != {k: v for k, v in best.items() if k not in ("index", "parameters")}:
        raise RuntimeError("Alternate release optimization did not replay exactly")
    save_release("selected_release.npz", prefix, release_targets, trace, initial_time)
    write_json(OUT / "release_trials.json", trials)
    longest = max(trials, key=lambda r: r["safe_clear_s"])
    if not best["eligible_release"] and longest["index"] != best["index"]:
        other = NativeWorld()
        replay(other, prefix)
        longest_trace, _, longest_actions = release(other, prefix[-1], mirror, longest["parameters"])
        save_release("longest_clearance.npz", prefix, longest_actions, longest_trace, initial_time)
    recovery = None
    if best["eligible_release"]:
        cut = best["recovery_cut_substeps"] // SUBSTEPS
        through_landing = np.vstack((prefix, release_targets[:cut]))
        fresh = NativeWorld()
        settled_trace, _ = replay(fresh, through_landing)
        recovery_start = score_safety(settled_trace, fresh.spec)
        stored_release = trace.arrays()["qpos"][:cut * SUBSTEPS]
        fresh_qpos = settled_trace.arrays()["qpos"][-cut * SUBSTEPS:]
        if not recovery_start["pass"] or not np.array_equal(stored_release, fresh_qpos):
            raise RuntimeError("Alternate touchdown did not reproduce on fresh neutral prefix")
        first_load = settled_trace.rows[-1]["foot_force"].tolist()
        touchdown = np.array(best["touchdown_sole_x_mm"]) / 1000.
        floor = touchdown - .015
        floor[1] = max(floor[1], best["swing_origin_x_mm"] / 1000. + .015)
        baseline = release_targets[np.minimum(np.arange(cut, cut + TAIL_TICKS), len(release_targets) - 1)]
        chosen, reports = search(fresh.snapshot(), baseline, neutral, (touchdown, floor), 2)
        last = controls(fresh, baseline, np.array(chosen["knots_rad"]))
        route = np.vstack((through_landing, last))
        final = NativeWorld()
        end_trace, end_sole = replay(final, route)
        safety = score_safety(end_trace, final.spec)
        metrics = measure(end_trace, end_sole, neutral, (touchdown, floor))
        err = max(float(np.max(np.abs(np.array(v) - np.array(chosen["metrics"][k])))) for k, v in metrics.items())
        if err > 1.e-7:
            raise RuntimeError("Alternate recovery failed fresh same-world check")
        recovery = dict(admission=bool(chosen["admission"] and safety["pass"]), index=chosen["index"],
                        searched=len(reports), metrics=metrics, safety=safety, flown_takeover_n=first_load,
                        takeover_s=fresh.data.time, exact_search_replay=True,
                        first_fault=first_safety_fault(end_trace, final.spec),
                        final_sole_x_mm=(1000. * end_sole[-1, :, 0]).tolist())
        write_npz(OUT / "selected_recovery.npz", **end_trace.arrays(), sole_position=end_sole, targets=route)
        write_json(OUT / "recovery_trials.json", reports)
    result = dict(prefix_source_sha=digest(SOURCE), mirrored_source_sha=digest(REFERENCE), prefix_exact=exact,
                  selected=best, trials=len(trials), qualifying_releases=sum(r["eligible_release"] for r in trials),
                  longest_clearance=longest,
                  maximum_clearance_mm=max(r["maximum_supported_clearance_mm"] or 0. for r in trials),
                  fault_axis_counts=dict(Counter((r["first_fault"]["axis"] or "contact")
                                                 if r["first_fault"] else "none" for r in trials)),
                  recovery=recovery)
    write_json(OUT / "decision.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
