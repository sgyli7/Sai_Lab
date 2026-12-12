"""CPU search for native grasp trajectories from a geometry-seeded approach."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
from scipy.optimize import root, least_squares

from .cargo import CargoPose, CargoWorld, KINDS, PickupGrader
from .plant import write_json


@dataclass(frozen=True)
class Route:
    kind: str
    name: str
    cargo_yaw: float
    yaw_sweep: float
    head_roll: float
    cargo_y: float = 0.


ROUTES = {
    "standard": (Route("standard", "front_tab", 0., 0., 0.),
                 Route("standard", "front_tab_hook_roll", 0., .04, -.24)),
    "blue": (Route("blue", "front_push_edge", 0., -.15, .24),
             Route("blue", "opposite_edge", np.pi, .14, -.27)),
    "red": (Route("red", "handle_root_side", np.pi / 2, .025, .30, .035),
            Route("red", "handle_root_side_roll", -np.pi / 2, -.025, -.36, -.035)),
}

SEED_JOINTS = {
    "neck_pitch": .67083735, "neck_mid_pitch": .13049634,
    "head_pitch": -1.58443006, "beak_input_rotor": -.6,
    "right_hip_pitch": -.78180644, "right_knee_pitch": 1.92701350,
    "right_ankle_pitch": -.00884479, "left_hip_pitch": .78180644,
    "left_knee_pitch": -1.92701350, "left_ankle_pitch": .00884479,
}


def joint_qadr(model, name):
    return int(model.joint(name).qposadr[0])


def close_linkage(model, pose):
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = pose
    joints = [joint_qadr(model, name) for name in ("beak_hinge", "beak_coupler_link")]
    eq = model.equality("beak_distal_pin").id
    anchors = model.eq_data[eq, :6].reshape(2, 3)
    bodies = (model.eq_obj1id[eq], model.eq_obj2id[eq])

    def residual(angles):
        scratch.qpos[joints] = angles
        mujoco.mj_kinematics(model, scratch)
        a, b = (scratch.xpos[bid] + scratch.xmat[bid].reshape(3, 3) @ anchor
                for bid, anchor in zip(bodies, anchors))
        return (a - b)[[0, 2]]

    solution = root(residual, [.18, .65])
    if (not solution.success or np.linalg.norm(residual(solution.x)) > 1e-8
            or not 0 <= solution.x[0] <= .35):
        raise ValueError(f"Cannot close the four-bar on its native assembly branch: {solution.x}")
    pose[joints] = solution.x


def redistributed_neck(model, seed, head_margin):
    """Move the head away from its hard command limit at unchanged bill pose."""
    scratch = mujoco.MjData(model)
    body = model.body("head_roll").id
    scratch.qpos[:] = seed
    mujoco.mj_kinematics(model, scratch)
    old_position = scratch.xpos[body].copy()
    old_x_axis = scratch.xmat[body, 6]
    right_ankle = joint_qadr(model, "right_ankle_pitch")
    left_ankle = joint_qadr(model, "left_ankle_pitch")
    neck, mid, head = [joint_qadr(model, x) for x in ("neck_pitch", "neck_mid_pitch", "head_pitch")]
    initial_pitch = 2 * np.arctan2(seed[5], seed[3])

    def evaluate(offsets):
        pitch, dp, dm = offsets
        scratch.qpos[:] = seed
        scratch.qpos[3] = np.cos((initial_pitch + pitch) / 2)
        scratch.qpos[5] = np.sin((initial_pitch + pitch) / 2)
        scratch.qpos[right_ankle] += pitch
        scratch.qpos[left_ankle] -= pitch
        scratch.qpos[neck] += dp
        scratch.qpos[mid] += dm
        scratch.qpos[head] += head_margin
        mujoco.mj_kinematics(model, scratch)
        return np.append((scratch.xpos[body] - old_position)[[0, 2]], .2 * (scratch.xmat[body, 6] - old_x_axis))

    result = least_squares(evaluate, [0., 0., -head_margin],
                           bounds=([-.12, -.3, -.3], [.12, .29, .068]), gtol=1e-10)
    evaluate(result.x)
    # The whole torso rotation may shift the soles even when their orientation
    # is unchanged. Normalize the initial sole bottom to the frozen floor.
    stance = []
    for side in ("right", "left"):
        gid = model.geom(f"{side}_flat_rounded_sole").id
        mesh = model.mesh(int(model.geom_dataid[gid]))
        start = int(mesh.vertadr[0])
        vertices = model.mesh_vert[start:start + int(mesh.vertnum[0])]
        stance.append((vertices @ scratch.geom_xmat[gid].reshape(3, 3)[2] + scratch.geom_xpos[gid, 2]).min())
    scratch.qpos[2] += model.geom("ground").pos[2] + .00015 - min(stance)
    return scratch.qpos.copy()


def geometry_seed(world, *, setback=.013, lateral=0., height=.04403838, head_margin=0.):
    seed = world.model.qpos0.copy()
    start = joint_qadr(world.model, "root")
    seed[start:start + 7] = [-setback, lateral, .04403838, .84288110, 0., .53809985, 0.]
    for name, value in SEED_JOINTS.items():
        seed[joint_qadr(world.model, name)] = value
    if head_margin:
        seed = redistributed_neck(world.model, seed, head_margin)
    seed[start + 2] += height - .04403838
    close_linkage(world.model, seed)
    return seed


def supported_torque(world):
    """Initial vertical load reactions from the foot positions and torso COM."""
    model, data = world.model, world.data
    tau = data.qfrc_bias.copy()
    com = data.subtree_com[world.cargo.torso]
    feet = [model.body(f"{side}_ankle_roll").id for side in ("right", "left")]
    width = data.xpos[feet[1], 1] - data.xpos[feet[0], 1]
    frac = float(np.clip((com[1] - data.xpos[feet[0], 1]) / width, 0., 1.))
    jac = np.empty((3, model.nv))
    for body, share in zip(feet, (1. - frac, frac)):
        point = np.array([com[0], data.xpos[body, 1], world.cargo.floor])
        mujoco.mj_jac(model, data, jac, None, point, body)
        tau -= jac[2] * world.spec.mass * abs(model.opt.gravity[2]) * share
    return tau[world.spec.qvel_adr]


@dataclass(frozen=True)
class Probe:
    duration_in: float = .18
    duration_close: float = .24
    duration_lift: float = .37
    settle_s: float = .06
    open_target: float = -.6
    neck_in: float = .025
    mid_in: float = -.06
    head_in: float = -.005
    hip_in: float = -.035
    ankle_in: float = .022
    neck_lift: float = -.30
    mid_lift: float = -.17
    head_lift: float = .36
    hip_lift: float = .11
    knee_lift: float = -.28
    ankle_lift: float = -.08
    gravity_offset: float = 1.
    support_offset: float = 1.
    head_margin: float = .06
    lateral: float = 0.
    setback: float = .013
    height: float = .04403838


def blend(start, end, fraction):
    x = np.clip(fraction, 0., 1.)
    return start + (end - start) * (x * x * (3. - 2. * x))


class ScriptedTeacher:
    """The controller only returns joint positions to the frozen drive."""

    def __init__(self, world, route, probe):
        self.world, self.route, self.probe = world, route, probe
        spec = world.spec
        self.names = tuple(spec.names)
        self.qadr = world.drive.qadr
        self.dadr = world.drive.dadr
        self.index = dict(zip(self.names, range(len(self.names))))
        self.ranges = spec.command_ranges
        self.start = world.data.qpos[self.qadr].copy()
        self.near = self.start.copy()
        self.update(self.near, neck_pitch=probe.neck_in, neck_mid_pitch=probe.mid_in,
                    head_pitch=probe.head_in, neck_yaw=route.yaw_sweep,
                    head_roll=route.head_roll, right_hip_pitch=probe.hip_in,
                    left_hip_pitch=-probe.hip_in, right_ankle_pitch=probe.ankle_in,
                    left_ankle_pitch=-probe.ankle_in)
        self.near[self.index["beak_input_rotor"]] = probe.open_target
        self.close = self.near.copy()
        self.close[self.index["beak_input_rotor"]] = 0.
        self.lift = self.close.copy()
        self.update(self.lift, neck_pitch=probe.neck_lift, neck_mid_pitch=probe.mid_lift,
                    head_pitch=probe.head_lift, neck_yaw=-route.yaw_sweep,
                    head_roll=-.7 * route.head_roll, right_hip_pitch=probe.hip_lift,
                    left_hip_pitch=-probe.hip_lift, right_knee_pitch=probe.knee_lift,
                    left_knee_pitch=-probe.knee_lift, right_ankle_pitch=probe.ankle_lift,
                    left_ankle_pitch=-probe.ankle_lift)
        self.release = self.close.copy()
        self.release[self.index["beak_input_rotor"]] = probe.open_target
        j = self.index["beak_input_rotor"]
        self.compensated = np.arange(len(self.names)) != j
        self.support = supported_torque(world) - world.data.qfrc_bias[self.dadr]

    def update(self, pose, **delta):
        for name, offset in delta.items():
            pose[self.index[name]] += offset

    def __call__(self, t):
        p = self.probe
        knots = [(0., self.start), (p.settle_s, self.start),
                 (p.settle_s + p.duration_in, self.near)]
        knots.append((knots[-1][0] + p.duration_close, self.close))
        knots.append((knots[-1][0] + p.duration_lift, self.lift))
        knots.append((knots[-1][0] + 1.15, self.lift))
        knots.append((knots[-1][0] + .55, self.close))
        knots.append((knots[-1][0] + .25, self.release))
        knots.append((knots[-1][0] + 2.10, self.release))
        targets = knots[-1][1].copy()
        for (left_t, left), (right_t, right) in zip(knots, knots[1:]):
            if left_t <= t < right_t:
                targets = blend(left, right, (t-left_t) / (right_t-left_t))
                break
        drive = self.world.drive
        comp = (p.gravity_offset * self.world.data.qfrc_bias[self.dadr] + p.support_offset * self.support) / drive.kp
        targets[self.compensated] += comp[self.compensated]
        return np.clip(targets, self.ranges[:, 0], self.ranges[:, 1])


def fingerprint(world):
    cargo, data = world.cargo, world.data
    points = [face.polygon_world(data) for face in cargo.pads.values()]
    return {
        "cargo_clearance_m": cargo.clearance(world.model, data),
        "cargo_xyz_m": data.xipos[cargo.body].tolist(),
        "working_face_aabbs_m": [[p.min(axis=0).tolist(), p.max(axis=0).tolist()] for p in points],
    }


def run_probe(world, route, probe, duration, trace_samples=False, seed_pose=None, teacher_factory=ScriptedTeacher):
    initial_pose = geometry_seed(world, setback=probe.setback, lateral=probe.lateral,
                                 height=probe.height, head_margin=probe.head_margin) if seed_pose is None else seed_pose
    world.reset(qpos=initial_pose)
    grader = PickupGrader(world)
    teacher = teacher_factory(world, route, probe)
    initial = fingerprint(world)
    initial["robot_cargo_contacts"] = [
        [world.model.geom(c.geom1).name, world.model.geom(c.geom2).name, float(c.dist)]
        for c in world.data.contact if ((c.geom1 in world.cargo.geoms and c.geom2 in world.cargo.robot)
                                        or (c.geom2 in world.cargo.geoms and c.geom1 in world.cargo.robot))]
    updates, physics_trace = [], []
    dt = world.model.opt.timestep
    decimation = round(.02 / dt)
    first_forbidden = None
    peak_joint_nm = np.zeros(len(world.spec.names))
    preloaded = bool(initial["robot_cargo_contacts"])

    def observe(plant, qpos, record):
        np.maximum(peak_joint_nm, np.abs(record["actual_joint_torque"]), out=peak_joint_nm)
        grader(plant, qpos, record)
        if trace_samples:
            physics_trace.append({"time_s": float(plant.data.time),
                                  "qpos_solve": qpos.tolist(), "qpos_end": plant.data.qpos.tolist(),
                                  "qvel_end": plant.data.qvel.tolist(),
                                  "actual_torque_nm": record["actual_joint_torque"].tolist(),
                                  "torso_com_m": plant.data.subtree_com[plant.cargo.torso].tolist(),
                                  **grader.sample})
    for step in range(round(duration / (decimation * dt))):
        time = float(world.data.time)
        targets = teacher(time)
        if trace_samples:
            updates.append({"t": time, "target_rad": targets.tolist(), **fingerprint(world)})
        world.step(targets, observer=observe)
        if not np.isfinite(world.data.qpos).all():
            break
        if grader.collisions and first_forbidden is None:
            first_forbidden = float(world.data.time)
        # Prevent thousands of useless post-fall integrations in failed trials.
        if first_forbidden is not None and world.data.time - first_forbidden > .30:
            break
    return {**grader.result(), "elapsed_s": float(world.data.time), "initial": initial,
            "trace": updates, "physics_trace": physics_trace, "start_type": "geometry_seed", "official_from_stand": False,
            "preloaded": preloaded, "first_forbidden_ground_s": first_forbidden,
            "joint_peak_nm": dict(zip(world.spec.names, peak_joint_nm.tolist()))}


LIMITS = {
    "duration_in": (.06, .40), "duration_close": (.07, .42), "duration_lift": (.14, .70),
    "settle_s": (0., .15), "open_target": (-1.15, -.36), "neck_in": (-.045, .13),
    "mid_in": (-.16, .05), "head_in": (-.07, .14), "hip_in": (-.15, .08),
    "ankle_in": (-.13, .10), "neck_lift": (-.55, -.09), "mid_lift": (-.32, .01),
    "head_lift": (.08, .58), "hip_lift": (-.02, .26), "knee_lift": (-.45, -.06),
    "ankle_lift": (-.24, .11), "gravity_offset": (.55, 1.35),
    "support_offset": (0., 1.3), "head_margin": (0., .095), "lateral": (-.019, .019),
    "setback": (.004, .035), "height": (.041, .049),
}


def proposals(kind, route_index, count, seed, center=None):
    rng = np.random.default_rng(np.random.SeedSequence([seed, KINDS.index(kind), route_index]))
    if center is None:
        center = Probe()
    yield center
    options = asdict(center)
    for i in range(1, count):
        values = {}
        for name, (low, high) in LIMITS.items():
            if i % 5 == 0:
                value = rng.uniform(low, high)
            else:
                deviation = (.22 if i % 2 else .10) * (high - low)
                value = np.clip(rng.normal(options[name], deviation), low, high)
            values[name] = float(value)
        yield Probe(**values)


def rank(result):
    return (not result["preloaded"], result["pickup_place_by_20s"], result["pickup_at"] is not None,
            result["peak_load_hold_s"], result["peak_dual_clearance_m"],
            result["dual_pad_s"], result["cargo_touch_s"],
            not result["forbidden_ground_geoms"], result["elapsed_s"])


def search(kind, route_index, *, rounds, candidates, duration, seed, output, mass, hot):
    route = ROUTES[kind][route_index]
    world = CargoWorld(kind, CargoPose(y=route.cargo_y, yaw=route.cargo_yaw), mass=mass, hot=hot)
    start = monotonic()
    best = None
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for turn in range(rounds):
            center = None if best is None else Probe(**best["probe"])
            for i, probe in enumerate(proposals(kind, route_index, candidates, seed + turn, center)):
                result = run_probe(world, route, probe, duration)
                trial = {"round": turn, "index": i, "route": asdict(route),
                         "mass": mass, "hot": hot, "probe": asdict(probe), "result": result}
                handle.write(json.dumps(trial, allow_nan=False) + "\n")
                handle.flush()
                if best is None or rank(result) > rank(best["result"]):
                    best = trial
                    print(json.dumps({"status": "new_best", **trial}), flush=True)
                if result["pickup_place_by_20s"] and not result["preloaded"]:
                    break
            if best["result"]["pickup_place_by_20s"] and not best["result"]["preloaded"]:
                break
    print(json.dumps({"status": "finished", "wall_s": monotonic()-start, "best": best},
                     allow_nan=False), flush=True)
    return best


def replay_best(input_file, output_file, duration):
    """Re-evaluate the best logged scored trajectory with native force traces."""
    with input_file.open(encoding="utf-8") as handle:
        best = max((json.loads(line) for line in handle), key=lambda row: rank(row["result"]))
    route = Route(**best["route"])
    world = CargoWorld(route.kind, CargoPose(y=route.cargo_y, yaw=route.cargo_yaw),
                       mass=best["mass"], hot=best["hot"])
    result = run_probe(world, route, Probe(**best["probe"]), duration, trace_samples=True)
    for metric in ("peak_clearance_m", "peak_dual_clearance_m", "peak_load_hold_s", "dual_pad_s",
                   "first_forbidden_ground_s", "pickup_at", "place_at", "elapsed_s"):
        if result[metric] != best["result"][metric]:
            raise RuntimeError(f"Exact replay differs for {metric}: {result[metric]} != {best['result'][metric]}")
    write_json(output_file, {**best, "result": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--replay-best", type=Path)
    parser.add_argument("--route", type=int, choices=(0, 1), default=0)
    parser.add_argument("--mass", choices=("light", "heavy"), default="light")
    parser.add_argument("--hot", action="store_true")
    parser.add_argument("--seed", type=int, default=6320)
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--duration", type=float, default=5.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.candidates <= 1024 or not .02 <= args.duration <= 20.:
        parser.error("Use 1–1024 candidates per round and .02–20 simulated seconds")
    if args.replay_best is not None:
        replay_best(args.replay_best, args.output, args.duration)
    else:
        search(args.kind, args.route, rounds=args.rounds, candidates=args.candidates,
               duration=args.duration, seed=args.seed, output=args.output, mass=args.mass, hot=args.hot)


if __name__ == "__main__":
    main()
