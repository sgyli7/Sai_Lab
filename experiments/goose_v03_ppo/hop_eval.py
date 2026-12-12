"""Goose R3 two-foot forward hopping replay through the unmodified CPU drive."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace, score_safety
from .plant import ARTIFACTS, PHYSICS_DT, POLICY_DT, XML_SHA, NativeWorld, digest, write_json, write_npz

OUTPUT = ARTIFACTS / "goose_v03r3_hop_20261203/eval_dev"


@dataclass(frozen=True)
class ReviewLimits:
    support_body_weight_fraction: float = .08
    flight_force_n: float = .5
    flight_clearance_m: float = .001
    visible_shoe_peak_m: float = .010
    flight_duration_s: float = .030
    flight_forward_m: float = .010
    max_foot_timing_gap_s: float = .030
    support_search_s: float = .100
    max_interhop_gap_s: float = 1.
    min_consecutive_hops: int = 3
    max_still_speed_m_s: float = .040
    max_still_drift_m: float = .050
    max_episode_lateral_m: float = .35
    min_upright: float = .70


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def _timing(before, after, lo, hi, clock):
    # Reconstruct the first airborne sample of each shoe's uninterrupted release
    # into joint flight and its first subsequent physically grounded sample.
    release = []
    landing = []
    for shoe in range(2):
        start = lo
        while start > before and clock[start - 1, shoe]:
            start -= 1
        end = hi
        while end <= after and clock[end, shoe]:
            end += 1
        release.append(start)
        landing.append(end)
    return release, landing


def hop_events(a, start, stop, body_weight_n, limits=ReviewLimits()):
    """Score common-support, common-flight, common-landing episodes independently."""
    t, f, c, com = (a[key] for key in ("contact_time", "foot_force", "clearance", "com"))
    valid = a["forbidden_force"] <= limits.flight_force_n
    loaded = (f >= body_weight_n * limits.support_body_weight_fraction).all(axis=1) & valid
    physical_air = (f <= limits.flight_force_n) & (c > 0.)
    common_air = physical_air.all(axis=1) & valid
    support = np.flatnonzero(loaded)
    episodes = []
    for lo, hi in _runs(common_air):
        if t[lo] < start - 1.e-8 or t[lo] >= stop - 1.e-8:
            continue
        before_pos = np.searchsorted(support, lo)
        after_pos = np.searchsorted(support, hi)
        failures = []
        release_s = landing_s = None
        release_gap = landing_gap = None
        before = after = None
        if before_pos == 0 or t[lo] - t[support[before_pos - 1]] > limits.support_search_s:
            failures.append("missing nearby loaded double support before flight")
        else:
            before = support[before_pos - 1]
        if after_pos == len(support) or t[support[after_pos]] - t[hi - 1] > limits.support_search_s:
            failures.append("missing nearby loaded double support after flight")
        else:
            after = support[after_pos]
        if before is not None and after is not None:
            release, landing = _timing(before, after, lo, hi, physical_air)
            release_s, landing_s = t[release].tolist(), t[landing].tolist()
            release_gap, landing_gap = abs(release_s[0] - release_s[1]), abs(landing_s[0] - landing_s[1])
            if max(release_gap, landing_gap) > limits.max_foot_timing_gap_s + 1.e-8:
                failures.append("shoe timing exceeds sync window")
            if not valid[before:after + 1].all():
                failures.append("body contacted the ground during hop")
        duration = (hi - lo) * PHYSICS_DT
        segment = c[lo:hi]
        lower_shoe_peak = float(segment.min(axis=1).max())
        clearance_s = max((b - a0 for a0, b in _runs(
            segment.min(axis=1) >= limits.flight_clearance_m)), default=0) * PHYSICS_DT
        flight_dx = float(com[hi - 1, 0] - com[lo, 0])
        hop_dx = float(com[after, 0] - com[before, 0]) if before is not None and after is not None else None
        if duration < limits.flight_duration_s or clearance_s < limits.flight_duration_s:
            failures.append("insufficient sustained common shoe clearance")
        if lower_shoe_peak < limits.visible_shoe_peak_m:
            failures.append("lower shoe did not rise visibly")
        if flight_dx < limits.flight_forward_m or hop_dx is None or hop_dx < limits.flight_forward_m:
            failures.append("insufficient forward COM displacement")
        episodes.append({
            "pass": not failures, "failures": failures,
            "air_start_s": float(t[lo]), "air_end_sample_s": float(t[hi - 1]),
            "both_air_s": duration, "sustained_clearance_s": clearance_s,
            "lower_shoe_peak_m": lower_shoe_peak, "minimum_air_shoe_clearance_m": float(segment.min()),
            "shoe_peak_clearance_m": segment.max(axis=0).tolist(),
            "com_flight_displacement_xyz_m": (com[hi - 1] - com[lo]).tolist(),
            "com_flight_rise_m": float(com[lo:hi, 2].max() - com[lo, 2]),
            "support_to_support_forward_m": hop_dx,
            "double_support_before_s": float(t[before]) if before is not None else None,
            "double_support_after_s": float(t[after]) if after is not None else None,
            "double_support_before_foot_force_n": f[before].tolist() if before is not None else None,
            "double_support_after_foot_force_n": f[after].tolist() if after is not None else None,
            "release_left_right_s": release_s, "landing_left_right_s": landing_s,
            "release_gap_s": release_gap, "landing_gap_s": landing_gap,
            "duplicate_support_pair": False,
        })
    # Brief contact or clearance interruptions inside a single support transfer
    # can fragment flight. A loaded takeoff and landing pair counts at most once.
    pairs = {}
    for event in episodes:
        key = event["double_support_before_s"], event["double_support_after_s"]
        if None not in key:
            pairs.setdefault(key, []).append(event)
    for fragments in pairs.values():
        if len(fragments) == 1:
            continue
        strongest = max(fragments, key=lambda item: (item["pass"], item["sustained_clearance_s"]))
        for event in fragments:
            if event is not strongest:
                event["pass"] = False
                event["duplicate_support_pair"] = True
                event["failures"].append("other flight fragment shares the same loaded support pair")
    return episodes


class HopTrace(RawTrace):
    """Record planted-foot slip using material points at loaded contacts."""

    def __call__(self, world, pre_qpos, record):
        super().__call__(world, pre_qpos, record)
        m, d = self.m, world.data
        point_slip = np.zeros(2)
        weights = np.zeros(2)
        ground_load = np.zeros(2)
        for contact_id in range(d.ncon):
            contact = d.contact[contact_id]
            first, second = map(int, contact.geom)
            if second in self.surfaces:
                first, second = second, first
            body = int(m.geom_bodyid[second])
            if first not in self.surfaces or body not in self.feet:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(m, d, contact_id, wrench)
            load = max(0., wrench[0])
            if load == 0.:
                continue
            ground_load[int(first != self.floor)] += load
            side = self.feet.index(body)
            jacobian = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jacobian, None, contact.pos, body)
            velocity = jacobian @ self.pre_velocity
            point_slip[side] += load * np.linalg.norm(velocity[:2])
            weights[side] += load
        np.divide(point_slip, weights, out=point_slip, where=weights > 0.)
        self.rows[-1]["foot_contact_slip_m_s"] = point_slip
        self.rows[-1]["plane_and_terrain_normal_load_n"] = ground_load
        self.rows[-1]["pre_qvel"] = self.pre_velocity.copy()
        self.rows[-1]["torso_up_world_z"] = float(d.xmat[self.torso, 8])
        self.pre_velocity = d.qvel.copy()


def _still(a, after, before, weight_n, limits):
    t, com = a["contact_time"], a["com"]
    use = (t >= after - 1.e-8) & (t < before - 1.e-8)
    if use.sum() < 2:
        return {"pass": False, "reason": "missing stillness window"}
    sample, time = com[use, :2], t[use]
    speed = float(np.sqrt(np.square(np.gradient(sample, time, axis=0)).sum(axis=1).mean()))
    drift = float(np.linalg.norm(sample - sample[0], axis=1).max())
    support = float((a["foot_force"][use] >= weight_n * limits.support_body_weight_fraction).all(axis=1).mean())
    return {"pass": speed <= limits.max_still_speed_m_s and drift <= limits.max_still_drift_m and support >= .95,
            "rms_speed_m_s": speed, "max_drift_m": drift, "double_support_fraction": support,
            "window_s": [float(time[0]), float(time[-1] + PHYSICS_DT)]}


def review(trace, a, spec, start, stop, planned_end, limits=ReviewLimits()):
    t, com = a["contact_time"], a["com"]
    weight = spec.mass * abs(trace.m.opt.gravity[2])
    active = (t >= start - 1.e-8) & (t < stop - 1.e-8)
    speed = np.gradient(com, PHYSICS_DT, axis=0)
    a["com_velocity_world_m_s"] = speed
    events = hop_events(a, start, stop, weight, limits)
    streaks, streak = [], []
    for episode in events:
        if episode["duplicate_support_pair"]:
            continue
        if streak and (episode["air_start_s"] - streak[-1]["air_start_s"] > limits.max_interhop_gap_s
                       or not episode["pass"]):
            streaks.append(streak)
            streak = []
        if episode["pass"]:
            streak.append(episode)
    if streak:
        streaks.append(streak)
    longest = max(streaks, default=[], key=len)
    active_t, active_com = t[active], com[active]
    dx = None if len(active_com) < 2 else float(active_com[-1, 0] - active_com[0, 0])
    dx_rate = None if dx is None else float(dx / (active_t[-1] - active_t[0]))
    completed = bool(t[-1] + PHYSICS_DT >= planned_end - 1.e-8)
    safety = score_safety(trace, spec)
    fall = bool((a["torso_up_world_z"] < limits.min_upright).any()
                or (a["forbidden_force"] > limits.flight_force_n).any())
    lateral = float(np.abs(com[:, 1] - com[0, 1]).max())
    bounds = lateral > limits.max_episode_lateral_m
    stand = _still(a, max(0., start - 1.), start, weight, limits)
    stand_stop = _still(a, max(stop, planned_end - 2.), planned_end, weight, limits)
    valid_hops = sum(event["pass"] for event in events)
    coverage = bool(longest and longest[0]["air_start_s"] - start <= limits.max_interhop_gap_s
                    and stop - longest[-1]["air_end_sample_s"] <= limits.max_interhop_gap_s)
    return {
        "pass": bool(completed and not fall and not bounds and safety["pass"] and stand["pass"]
                     and stand_stop["pass"] and len(longest) >= limits.min_consecutive_hops
                     and coverage and dx_rate is not None and dx_rate > 0.),
        "scope": "CPU development review", "limits": asdict(limits), "body_weight_n": weight,
        "full_duration": completed, "native_safety": safety, "fall": fall, "lateral_out_of_bounds": bounds,
        "max_lateral_drift_m": lateral, "active_forward_m": dx, "active_forward_m_s": dx_rate,
        "active_com_forward_speed_range_m_s": [float(speed[active, 0].min()), float(speed[active, 0].max())]
        if active.any() else None,
        "stance_contact_slip_path_left_right_m": (PHYSICS_DT * a["foot_contact_slip_m_s"][active].sum(axis=0)).tolist(),
        "stand": stand, "stop": stand_stop, "hop_events": events, "accepted_hops": valid_hops,
        "longest_consecutive_hops": len(longest), "covers_active_window": coverage,
        "longest_consecutive_flight_span_s": (
            longest[-1]["air_end_sample_s"] + PHYSICS_DT - longest[0]["air_start_s"]) if longest else 0.,
        "longest_consecutive_forward_m": (
            float(np.interp(longest[-1]["double_support_after_s"], t, com[:, 0])
                  - np.interp(longest[0]["double_support_before_s"], t, com[:, 0]))) if longest else 0.,
    }


class Actor:
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.metadata = self.session.get_modelmeta().custom_metadata_map
        for key, expected in (("policy_dt_s", POLICY_DT), ("hop_clock_initial_phase_rad", 0.)):
            if key in self.metadata and not np.isclose(float(self.metadata[key]), expected, rtol=0., atol=1.e-9):
                raise ValueError(f"ONNX metadata {key} differs from the native evaluation protocol")
        if self.metadata.get("output_unit", "absolute radians") != "absolute radians":
            raise ValueError("Expected absolute radians in the ONNX output metadata")
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (len(inputs) != 2 or any(x.type != "tensor(float)" or len(x.shape) != 2 for x in inputs)
                or sorted(x.shape[1] for x in inputs) != [3, 63]
                or len(outputs) != 1 or outputs[0].type != "tensor(float)"
                or len(outputs[0].shape) != 2 or outputs[0].shape[1] != 18):
            raise ValueError("Expected float32 ONNX input widths 63 and 3 and one absolute-radian output width 18")
        self.inputs = {x.shape[1]: x.name for x in inputs}

    def __call__(self, observation, command):
        return self.session.run(None, {self.inputs[63]: observation[None], self.inputs[3]: command[None]})[0][0]


def reset_pose(world, perturbation, seed=46031):
    q = world.spec.stand.copy()
    if perturbation:
        rng = np.random.default_rng(seed)
        bounds = world.spec.hard_ranges
        address = world.spec.qpos_adr
        q[address] = np.clip(q[address] + rng.uniform(-.003, .003, len(address)), bounds[:, 0], bounds[:, 1])
        angle = np.deg2rad(.25)
        axis = np.array([1., 1., 0.]) / np.sqrt(2.)
        if seed != 46031:
            direction = rng.uniform(-np.pi, np.pi)
            axis = np.array([np.cos(direction), np.sin(direction), 0.])
        delta = np.r_[np.cos(angle / 2.), np.sin(angle / 2.) * axis]
        rotated = np.zeros(4)
        mujoco.mju_mulQuat(rotated, q[3:7], delta)
        q[3:7] = rotated
    return q


def evaluate_case(actor, args, mass, condition, perturbation):
    from .terrain import load_terrain_model

    world = NativeWorld(mass, hot=condition == "hot", model=load_terrain_model(mass, args.scene))
    if actor is not None and "joint_order" in actor.metadata:
        if tuple(json.loads(actor.metadata["joint_order"])) != world.spec.names:
            raise ValueError("ONNX joint order differs from the official native drive")
    initial = reset_pose(world, perturbation, getattr(args, "start_seed", 46031))
    world.reset(qpos=initial)
    trace = HopTrace(world)
    trace.pre_velocity = world.data.qvel.copy()
    previous = world.spec.neutral.copy()
    targets, observations, commands = [], [], []
    stand_ticks = round(args.stand_seconds / POLICY_DT)
    hop_ticks = round(args.hop_seconds / POLICY_DT)
    stop_ticks = round(args.stop_seconds / POLICY_DT)
    total_ticks = stand_ticks + hop_ticks + stop_ticks
    start = stand_ticks * POLICY_DT
    stop = (stand_ticks + hop_ticks) * POLICY_DT
    error = None
    for tick in range(total_ticks):
        d = world.data
        # mj_step leaves kinematics on the last solve's input pose. The next
        # actor observation uses current qpos without running a forward solve.
        main_rotation = np.empty(9)
        mujoco.mju_quat2Mat(main_rotation, d.qpos[3:7])
        rotation = main_rotation.reshape(3, 3)
        observation = np.concatenate((
            rotation[2], d.qvel[3:6], rotation.T @ d.qvel[:3],
            d.qpos[world.spec.qpos_adr], d.qvel[world.spec.qvel_adr], previous,
        )).astype(np.float32)
        active = stand_ticks <= tick < stand_ticks + hop_ticks
        phase = (tick - stand_ticks) * POLICY_DT * args.clock_hz * 2. * np.pi if active else 0.
        command = np.array([args.speed if active else 0., np.sin(phase), np.cos(phase)], dtype=np.float32)
        target = world.spec.neutral.copy() if actor is None else actor(observation, command)
        try:
            world.step(target, trace)
        except (ValueError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        targets.append(target)
        observations.append(observation)
        commands.append(command)
        previous = target
    scenario = f"{mass}_{condition}_{'perturbed' if perturbation else 'nominal'}"
    destination = args.output / scenario
    result = {"mass": mass, "condition": condition, "perturbed": perturbation, "scene": args.scene,
              "start_seed": getattr(args, "start_seed", 46031) if perturbation else None,
              "source": str(args.onnx.resolve()) if actor else "neutral stand smoke",
              "official_robot_xml_sha256": XML_SHA[mass], "native_mujoco": mujoco.__version__,
              "physics_dt_s": PHYSICS_DT, "policy_dt_s": POLICY_DT, "forward_axis": "world +X",
              "onnx_sha256": args.onnx_sha256, "clock_hz": args.clock_hz, "command_forward_mps": args.speed,
              "initial_qpos": initial.tolist(), "active_interval_s": [start, stop],
              "actor_output_error": error, "no_applied_wrench": True, "resets_during_episode": 0,
              "planned_duration_s": total_ticks * POLICY_DT, "pass": False}
    if trace.rows:
        a = trace.arrays()
        a["contact_time"] = a.pop("time")
        result.update(review(trace, a, world.spec, start, stop, total_ticks * POLICY_DT))
        if args.scene != "flat":
            active = (a["contact_time"] >= start - 1e-8) & (a["contact_time"] < stop - 1e-8)
            load = a["plane_and_terrain_normal_load_n"][active]
            result["terrain_support"] = {"active_substeps": len(load),
                "heightfield_loaded_substeps": int((load[:, 1] > .5).sum()),
                "heightfield_normal_impulse_fraction": float(load[:, 1].sum() / max(load.sum(), 1e-12))}
        result["pass"] = result["pass"] and error is None
        trace_path = destination / "trace.npz"
        # Original qpos samples retain their 5 ms output-state times. Channels
        # with one fewer row describe the solve/input pose at contact_time.
        a["qpos"] = np.r_[initial[None], a["qpos"]]
        write_npz(trace_path, **a, time=np.r_[0., a["contact_time"] + PHYSICS_DT],
                  targets=np.asarray(targets),
                  actor_observations=np.asarray(observations), actor_commands=np.asarray(commands))
        if args.video:
            from .media import render

            try:
                render(trace_path, destination / "review.mp4", mass, condition,
                       f"Goose R3 hop / {scenario.split('_')[-1]}", scene=args.scene)
            except (ValueError, RuntimeError, OSError) as exc:
                result["video_error"] = f"{type(exc).__name__}: {exc}"
    write_json(destination / "metrics.json", result)
    if "hop_events" in result:
        print(f"{scenario}: {result['accepted_hops']}/{len(result['hop_events'])} accepted flights, "
              f"{result['longest_consecutive_hops']} consecutive, forward {result['active_forward_m_s']} m/s, "
              f"stop={result['stop']['pass']}, fall={result['fall']}, pass={result['pass']}", flush=True)
    else:
        print(f"{scenario}: {error}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", type=Path)
    source.add_argument("--smoke-stand", action="store_true")
    parser.add_argument("--clock-hz", type=float)
    parser.add_argument("--speed", type=float)
    parser.add_argument("--mass", choices=("light", "heavy"), action="append")
    parser.add_argument("--condition", choices=("cold", "hot"), action="append")
    parser.add_argument("--start", choices=("nominal", "perturbed", "both"), default="both")
    parser.add_argument("--start-seed", type=int, default=46031)
    parser.add_argument("--scene", default="flat")
    parser.add_argument("--stand-seconds", default=2., type=float)
    parser.add_argument("--hop-seconds", default=8., type=float)
    parser.add_argument("--stop-seconds", default=4., type=float)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    actor = Actor(args.onnx) if args.onnx else None
    args.onnx_sha256 = digest(args.onnx) if args.onnx else None
    metadata = actor.metadata if actor else {}
    if args.clock_hz is None:
        args.clock_hz = metadata.get("hop_clock_hz", metadata.get("clock_hz", 0 if actor else 2.4))
    if args.speed is None:
        args.speed = metadata.get("hop_command_mps", metadata.get("command_forward_mps", 0 if actor else .5))
    args.clock_hz, args.speed = float(args.clock_hz), float(args.speed)
    if not all(np.isfinite(value) and value > 0. for value in (args.clock_hz, args.speed)):
        parser.error("Specify a positive hop clock and command speed via CLI or actor metadata")
    durations = (args.stand_seconds, args.hop_seconds, args.stop_seconds)
    if not all(np.isfinite(v) and v >= .1 and abs(round(v / POLICY_DT) * POLICY_DT - v) < 1.e-8 for v in durations):
        parser.error("Use positive durations on the official 20 ms policy clock")
    variants = args.mass or ["light", "heavy"]
    conditions = args.condition or ["cold", "hot"]
    starts = {"both": (False, True), "nominal": (False,), "perturbed": (True,)}[args.start]
    cases = [evaluate_case(actor, args, mass, condition, perturbed)
             for mass in variants for condition in conditions for perturbed in starts]
    write_json(args.output / "summary.json", {
        "pass": bool(cases) and all(case["pass"] for case in cases),
        "actor_metadata": metadata, "cases": cases,
    })
    if args.smoke_stand and any(case.get("accepted_hops", 0) for case in cases):
        raise SystemExit("Fixed-stand smoke detected a false positive hop")


if __name__ == "__main__":
    main()
