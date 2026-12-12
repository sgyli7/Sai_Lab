"""Search native leg actions for recovery after the second measured touchdown."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_retarget import digest, feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, write_json, write_npz


SOURCE = OUTPUT / "gait_retarget_round2/independent_review/early_g45_trace.npz"
OUT = OUTPUT / "gait_landing_round2"
PREFIX_TICKS = 308
SECOND_LANDING_S = 6.125
RECORDED_TAIL_END = 348
TAIL_TICKS = 80
SETTLED_SAMPLES = 100
SEED = 261202
POPULATIONS = (32, 32, 32, 32)
CONTROL_LIMIT = .16
WORKER = {}


@dataclass(frozen=True)
class RecoveryCase:
    source: Path = SOURCE
    output: Path = OUT
    prefix_ticks: int = PREFIX_TICKS
    recorded_tail_end: int = RECORDED_TAIL_END
    touchdown_s: float = SECOND_LANDING_S
    retention: bool = False
    swing: int = 0
    swing_start_s: float = 0.


THIRD_CASE = RecoveryCase(OUT / "continuation_live.npz", OUT / "third",
                          505, 547, 10.065, True, 1, 7.760)
FOURTH_CASE = RecoveryCase(OUT / "fourth_live.npz", OUT / "fourth",
                           698, 744, 13.935, True, 0, 11.700)


def replay(world, targets):
    trace = RawTrace(world)
    sole_positions = []

    def observe(w, before, record):
        trace(w, before, record)
        positions, _ = feet(trace.scratch, trace.sites)
        sole_positions.append(positions)

    for target in targets:
        world.step(target, observe)
    return trace, np.array(sole_positions)


def first_safety_fault(trace, spec):
    lo, hi = spec.hard_ranges.T
    for row in trace.rows:
        q = row["qpos"][spec.qpos_adr]
        excess = np.maximum(lo - q, q - hi)
        axis = int(np.argmax(excess))
        if (excess[axis] > .001 or row["forbidden_force"] > .5
                or row["self_penetration"] < -1.e-6):
            return dict(solved_time_s=row["time"] + PHYSICS_DT,
                        axis=spec.names[axis] if excess[axis] > .001 else None,
                        rom_excess_rad=float(max(0., excess[axis])),
                        forbidden_n=row["forbidden_force"], self_m=row["self_penetration"],
                        foot_force_n=row["foot_force"].tolist())
    return None


def measure(trace, positions, initial_com, footprint=None):
    rows = trace.rows[-SETTLED_SAMPLES:]
    force = np.array([r["foot_force"] for r in rows])
    q = np.array([r["qpos"][3:7] for r in rows])
    vel = np.array([r["qvel"][:6] for r in rows])
    com = np.array([r["com"] for r in rows])
    both = np.min(force, axis=1)
    lean = np.rad2deg(np.arccos(np.clip(1. - 2. * np.square(q[:, 1:3]).sum(axis=1), -1., 1.)))
    speed = np.linalg.norm(vel[:, :3], axis=1)
    angular = np.linalg.norm(vel[:, 3:], axis=1)
    feet_settled = positions[-SETTLED_SAMPLES:]
    lateral = com[:, 1] - feet_settled[:, :, 1].mean(axis=1)
    forward = com[:, 0] - initial_com[0]
    feet_drift = np.linalg.norm(feet_settled[-1, :, :2] - feet_settled[0, :, :2], axis=1)
    metrics = dict(bilateral_fraction=float((both > 10.).mean()), minimum_foot_force_n=force.min(axis=0).tolist(),
                max_torso_tilt_deg=float(lean.max()), mean_torso_tilt_deg=float(lean.mean()),
                max_root_speed_m_s=float(speed.max()), rms_root_speed_m_s=float(np.sqrt(np.mean(speed**2))),
                max_root_angular_rad_s=float(angular.max()),
                rms_root_angular_rad_s=float(np.sqrt(np.mean(angular**2))),
                max_com_lateral_offset_mm=float(1000. * np.abs(lateral).max()),
                mean_com_lateral_offset_mm=float(1000. * np.abs(lateral).mean()),
                mean_com_forward_mm=float(1000. * forward.mean()),
                min_com_forward_mm=float(1000. * forward.min()),
                final_com_forward_mm=float(1000. * forward[-1]),
                settled_sole_drift_mm=(1000. * feet_drift).tolist())
    if footprint is not None:
        touchdown, floor = footprint
        retreat = 1000. * (touchdown - feet_settled[-1, :, 0])
        metrics["retreat_from_touchdown_mm"] = retreat.tolist()
        metrics["sole_position_margin_mm"] = (1000. * (feet_settled[-1, :, 0] - floor)).tolist()
    return metrics


def candidate_score(metrics, safety, target_delta):
    g = metrics
    violations = (
        1. - g["bilateral_fraction"],
        max(0., g["max_torso_tilt_deg"] / 12. - 1.),
        max(0., g["max_root_speed_m_s"] / .08 - 1.),
        max(0., g["max_root_angular_rad_s"] / .55 - 1.),
        max(0., g["max_com_lateral_offset_mm"] / 30. - 1.),
        max(0., 1. - g["min_com_forward_mm"] / 5.),
    )
    unsafe = (max(0., safety["joint_range_excess_rad"] / .001 - 1.)
              + max(0., safety["forbidden_ground_force_peak_n"] / .5 - 1.)
              + max(0., -safety["self_penetration_min_m"] / 1.e-6 - 1.))
    cost = (6. * violations[0] + 2. * sum(violations[1:4]) + sum(violations[4:])
            + .15 * g["rms_root_speed_m_s"] / .08 + .15 * g["rms_root_angular_rad_s"] / .55
            + .12 * g["mean_com_lateral_offset_mm"] / 30.
            - .12 * np.clip(g["mean_com_forward_mm"] / 10., -4., 3.)
            + .05 * float(np.linalg.norm(target_delta)))
    if "retreat_from_touchdown_mm" in g:
        retreat = np.maximum(0., g["retreat_from_touchdown_mm"])
        violations += (max(0., -min(g["sole_position_margin_mm"]) / 15.),)
        cost += 2. * violations[-1] + .15 * float(retreat.sum()) / 15.
    score = (int(not safety["pass"]), float(unsafe), float(cost))
    return score, bool(safety["pass"] and not any(violations))


def controls(world, baseline, knots):
    legs = np.array([i for i, name in enumerate(world.spec.names)
                     if name.startswith(("left_", "right_")) and not name.endswith("_yaw")])
    first, last = np.array(knots).reshape(2, len(legs))
    elapsed = np.arange(TAIL_TICKS) * POLICY_DT
    # Zero correction and derivative at takeover. The first knot catches the
    # landing transient, then a second knot settles into stationary support.
    u = smooth(elapsed / .26)[:, None]
    v = smooth((elapsed - .26) / .50)[:, None]
    correction = u * (1. - v) * first + v * last
    targets = baseline.copy()
    lo, hi = world.spec.command_ranges[legs].T
    targets[:, legs] = np.clip(targets[:, legs] + correction, lo, hi)
    return targets


def initialize_worker(snapshot, baseline, initial_com, footprint):
    WORKER.update(world=NativeWorld(snapshot["mass"], snapshot["hot"]), snapshot=snapshot, baseline=baseline,
                  initial_com=initial_com, footprint=footprint)


def evaluate_particle(item):
    index, knots = item
    world = WORKER["world"]
    world.restore(WORKER["snapshot"])
    targets = controls(world, WORKER["baseline"], knots)
    trace, positions = replay(world, targets)
    safety = score_safety(trace, world.spec)
    metrics = measure(trace, positions, WORKER["initial_com"], WORKER["footprint"])
    score, admit = candidate_score(metrics, safety, knots)
    return dict(index=index, knots_rad=knots.tolist(), rank=list(score), metrics=metrics,
                safety=safety, admission=admit)


def search(snapshot, baseline, initial_com, footprint, jobs):
    rng = np.random.default_rng(SEED)
    mean = np.zeros(20)
    deviation = np.full(20, .055)
    reports = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize_worker,
                             initargs=(snapshot, baseline, initial_com, footprint)) as pool:
        for size in POPULATIONS:
            particles = np.clip(rng.normal(mean, deviation, (size, len(mean))),
                                -CONTROL_LIMIT, CONTROL_LIMIT)
            particles[0] = mean
            batch = list(pool.map(evaluate_particle, enumerate(particles, len(reports))))
            reports += batch
            elite = sorted(reports, key=lambda row: row["rank"])[:8]
            knots = np.array([r["knots_rad"] for r in elite])
            mean = knots.mean(axis=0)
            deviation = np.maximum(.012, .65 * knots.std(axis=0) + .35 * deviation)
            best = elite[0]
            print(json.dumps(dict(evaluated=len(reports), best=best["index"], rank=best["rank"],
                                  admission=best["admission"])), flush=True)
    selected = min(reports, key=lambda row: (not row["admission"], row["rank"]))
    return selected, reports


def verify_prefix(targets, expected_qpos):
    world = NativeWorld()
    initial_com = world.data.subtree_com[world.model.body("torso").id].copy()
    trace, _ = replay(world, targets)
    safety = score_safety(trace, world.spec)
    actual_qpos = np.array([r["qpos"] for r in trace.rows])
    error = float(np.max(np.abs(actual_qpos - expected_qpos)))
    last = trace.rows[-1]
    if not safety["pass"] or error > 1.e-10 or np.min(last["foot_force"]) <= 10.:
        raise RuntimeError(f"Prefix lacks exact replay, bilateral load or safety: {error=}, {safety=}")
    return world, initial_com, dict(replay_qpos_max_error=error, safety=safety,
                                   solved_time_s=float(world.data.time),
                                   foot_force_n=last["foot_force"].tolist())


def measure_support_advance(positions, touchdown_s=SECOND_LANDING_S):
    touchdown = positions[round(touchdown_s / PHYSICS_DT) - 1, :, 0]
    initial = positions[0, :, 0]
    settled = positions[-1, :, 0]
    return dict(landing_s=touchdown_s, settled_x_mm=(1000. * settled).tolist(),
                settled_minus_initial_x_mm=(1000. * (settled - initial)).tolist(),
                settled_minus_touchdown_x_mm=(1000. * (settled - touchdown)).tolist())


def main(jobs, case=RecoveryCase()):
    with np.load(case.source) as src:
        original = src["targets"]
        expected_qpos = src["qpos"][:case.prefix_ticks * SUBSTEPS]
        footprint = None
        if case.retention:
            poses = src["sole_position"]
            touchdown = poses[round(case.touchdown_s / PHYSICS_DT) - 1, :, 0]
            floor = touchdown - .015
            start_x = poses[round(case.swing_start_s / PHYSICS_DT), case.swing, 0]
            floor[case.swing] = max(floor[case.swing], start_x + .005)
            footprint = touchdown, floor
    prefix = original[:case.prefix_ticks]
    # Retain the recorded recovery segment, then hold its last baseline target.
    tail = original[np.minimum(np.arange(case.prefix_ticks, case.prefix_ticks + TAIL_TICKS),
                               case.recorded_tail_end - 1)]
    world, initial_com, prefix_evidence = verify_prefix(prefix, expected_qpos)
    snapshot = world.snapshot()
    selected, reports = search(snapshot, tail, initial_com, footprint, jobs)
    best_knots = np.array(selected["knots_rad"])
    best_targets = controls(world, tail, best_knots)
    clean_world = NativeWorld()
    trace, positions = replay(clean_world, np.vstack((prefix, best_targets)))
    safety = score_safety(trace, clean_world.spec)
    metrics = measure(trace, positions, initial_com, footprint)
    score, admit = candidate_score(metrics, safety, best_knots)
    metric_error = max(float(np.max(np.abs(np.array(value) - np.array(selected["metrics"][key]))))
                       for key, value in metrics.items())
    if metric_error > 1.e-7 or admit != selected["admission"]:
        raise RuntimeError(f"Candidate search and from-reset replay disagree: {metric_error=}")
    evidence = dict(admission=admit, search_candidates=len(reports), random_seed=SEED,
                    source=str(case.source.relative_to(OUTPUT)), source_sha256=digest(case.source),
                    prefix=prefix_evidence, recovery_baseline_recorded_until_s=case.recorded_tail_end * POLICY_DT,
                    tail_s=TAIL_TICKS * POLICY_DT, settled_window_s=SETTLED_SAMPLES * PHYSICS_DT,
                    selected_index=selected["index"], rank=list(score), safety=safety, metrics=metrics,
                    safe_particles=sum(r["safety"]["pass"] for r in reports),
                    admitted_particles=sum(r["admission"] for r in reports),
                    baseline_metrics=reports[0]["metrics"],
                    support_advance=measure_support_advance(positions, case.touchdown_s),
                    replay_metrics_max_error=metric_error, first_fault=first_safety_fault(trace, clean_world.spec))
    write_json(case.output / "decision.json", evidence)
    write_json(case.output / "particles.json", reports)
    write_npz(case.output / "selected_replay.npz", **trace.arrays(), sole_position=positions,
              targets=np.vstack((prefix, best_targets)), recovery_base_targets=tail,
              selected_knots_rad=best_knots)
    if admit:
        state = clean_world.snapshot()
        write_npz(case.output / "next_step_snapshot.npz", integration=state.pop("integration"),
                  metadata=json.dumps(state), last_target=best_targets[-1])
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--third", action="store_true")
    stage.add_argument("--fourth", action="store_true")
    args = parser.parse_args()
    case = FOURTH_CASE if args.fourth else THIRD_CASE if args.third else RecoveryCase()
    main(args.jobs, case)
