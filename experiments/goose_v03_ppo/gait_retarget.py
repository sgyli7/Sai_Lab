"""Native R3 walking probe with contact-anchored foot-frame retargeting."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, write_json, write_npz


OUT = OUTPUT / "gait_retarget_round2"
FIRST = OUTPUT / "gait_narrow_round2/right_20.0_0.4_False.npz"
MANIFEST = OUTPUT / "locomotion_teacher_probe/confirmed/manifest.json"
SIDES = ("left", "right")
MIN_DOUBLE_SUPPORT = 16
FIRST_CUT = 4.4
BLEND_S = .30


@dataclass(frozen=True)
class Variant:
    name: str
    gain: float
    limit: float
    cut: float
    start: float
    width_mm: float
    nominal_pose: bool = False
    com_lead_mm: float = 0.
    roll_brake_s: float = 0.


VARIANTS = (
    Variant("short_g35", .35, .075, 4.4, .60, 0),
    Variant("short_g65", .65, .105, 4.4, .60, 0),
    Variant("full_g35", .35, .075, 4.4, 0, 0),
    Variant("narrow_g55", .55, .100, 4.4, .60, 12),
    Variant("early_g45", .45, .080, 3.75, .60, 0),
    Variant("early_g75", .75, .120, 3.75, .60, 12),
)
NOMINAL_PAIR = (
    Variant("nominal_pair_base", 1., .12, 3.75, .60, 0, True),
    Variant("nominal_pair_lead", 1., .12, 3.75, .60, 0, True, 20),
)


def smooth(value):
    u = np.clip(value, 0., 1.)
    return u * u * (3. - 2. * u)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def kinematics(model, data, qpos):
    data.qpos[:] = qpos
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)


def feet(data, sites):
    return data.site_xpos[sites].copy(), data.site_xmat[sites].reshape(2, 3, 3).copy()


@dataclass
class Reference:
    targets: np.ndarray
    qpos: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    com: np.ndarray
    force: np.ndarray


def load_reference(model, scratch, sites, torso, path):
    with np.load(path) as trace:
        targets = trace["targets"]
        qpos = trace["pre_qpos"][::SUBSTEPS]
        force = trace["force"].reshape(len(targets), SUBSTEPS, 2).mean(axis=1)
    positions, rotations, com = [], [], []
    for q in qpos:
        kinematics(model, scratch, q)
        p, r = feet(scratch, sites)
        positions.append(p)
        rotations.append(r)
        com.append(scratch.subtree_com[torso].copy())
    return Reference(targets, qpos, np.array(positions), np.array(rotations), np.array(com), force)


class Retarget:
    def __init__(self, world, trace):
        self.world = world
        self.model = world.model
        self.scratch = mj.MjData(self.model)
        self.sites = trace.sites
        self.torso = trace.torso
        self.legs = np.array([i for i, n in enumerate(world.spec.names) if n.startswith(SIDES)])
        self.velocity_columns = np.r_[np.arange(6), world.spec.qvel_adr[self.legs]]
        self.regularizer = np.diag(np.r_[np.full(3, .22), np.full(3, .05), np.full(12, .037)])
        self.update(world.data.qpos)

    def update(self, qpos):
        kinematics(self.model, self.scratch, qpos)

    def solve(self, goal_p, goal_r, goal_com, weights, torso_rotation=None):
        model, data = self.model, self.scratch
        residual, jacobian = [], []
        position, rotation = feet(data, self.sites)
        jacp = np.empty((3, model.nv))
        jacr = np.empty_like(jacp)
        quat = np.empty(4)
        angle = np.empty(3)
        for side, site in enumerate(self.sites):
            mj.mj_jacSite(model, data, jacp, jacr, site)
            mj.mju_mat2Quat(quat, (goal_r[side] @ rotation[side].T).ravel())
            mj.mju_quat2Vel(angle, quat, 1.)
            w = weights[side]
            residual.extend((w * (goal_p[side] - position[side]), .075 * w * angle.copy()))
            jacobian.extend((w * jacp[:, self.velocity_columns], .075 * w * jacr[:, self.velocity_columns]))
        mj.mj_jacSubtreeCom(model, data, jacp, self.torso)
        com_weights = np.array([.85, 1.45, .70])
        residual.append(com_weights * (goal_com - data.subtree_com[self.torso]))
        jacobian.append(com_weights[:, None] * jacp[:, self.velocity_columns])
        if torso_rotation is not None:
            current = data.xmat[self.torso].reshape(3, 3)
            mj.mju_mat2Quat(quat, (torso_rotation @ current.T).ravel())
            mj.mju_quat2Vel(angle, quat, 1.)
            mj.mj_jacBody(model, data, None, jacr, self.torso)
            residual.append(.10 * angle.copy())
            jacobian.append(.10 * jacr[:, self.velocity_columns])
        matrix = np.vstack((*jacobian, self.regularizer))
        rhs = np.r_[np.concatenate(residual), np.zeros(len(self.velocity_columns))]
        return np.linalg.lstsq(matrix, rhs, rcond=None)[0]

    def shift_reference(self, reference_pose, source_com, p, r, com, weights, torso_rotation=None):
        q = reference_pose.copy()
        q[:3] += com - source_com
        joints = self.world.spec.qpos_adr[self.legs]
        lo, hi = self.world.spec.hard_ranges[self.legs].T
        velocity = np.zeros(self.model.nv)
        for _ in range(3):
            self.update(q)
            velocity[self.velocity_columns] = self.solve(p, r, com, weights, torso_rotation)
            mj.mj_integratePos(self.model, q, velocity, 1.)
            q[joints] = np.clip(q[joints], lo, hi)
        return q[joints] - reference_pose[joints]


def anchored_goals(ref, index, origin, anchor_p, anchor_r, anchor_com, side, variant):
    stance = 1 - side
    elapsed = (index - origin) * POLICY_DT
    source_time = index * POLICY_DT
    transform = anchor_r @ ref.rotations[origin].transpose(0, 2, 1)
    reference_delta = ref.positions[index] - ref.positions[origin]
    goal_p = anchor_p + np.einsum("nij,nj->ni", transform, reference_delta)
    goal_r = transform @ ref.rotations[index]
    # Keep the stance sole anchored. Transfer reference COM offsets between the
    # two measured soles as reference loading shifts, with a continuous start.
    support = ref.force[index] / max(ref.force[index].sum(), 1.)
    support_initial = ref.force[origin] / max(ref.force[origin].sum(), 1.)
    offsets = anchor_p - ref.positions[origin]
    horizontal_offsets = offsets.copy()
    horizontal_offsets[:, 2] = 0.
    affine_shift = (support - support_initial) @ horizontal_offsets
    goal_com = anchor_com + transform[stance] @ (ref.com[index] - ref.com[origin]) + affine_shift
    goal_com[0] += .001 * variant.com_lead_mm * smooth((source_time - 1.2) / 1.7)
    goal_p[stance] = anchor_p[stance]
    goal_r[stance] = anchor_r[stance]
    inward = smooth((source_time - 2.47) / .32) * (1. - .60 * smooth((source_time - 2.94) / .6))
    goal_p[side, 1] += (2 * side - 1) * .001 * variant.width_mm * inward
    position_weights = .80 + .60 * support
    return goal_p, goal_r, goal_com, position_weights, elapsed


def measured_step(positions, rows, side):
    force = np.array([row["foot_force"] for row in rows])
    clearance = np.array([row["clearance"] for row in rows])
    flight = (force[:, side] < .5) & (clearance[:, side] > .005) & (force[:, 1 - side] > 10.)
    edges = np.flatnonzero(np.diff(np.r_[False, flight, False])).reshape(-1, 2)
    both = (force > 5.).all(axis=1)
    report = dict(swing=SIDES[side], clearance_peak_mm=float(clearance[:, side].max() * 1000),
                  com_dx_mm=float((rows[-1]["com"][0] - rows[0]["com"][0]) * 1000),
                  last_double_support_s=float((len(rows) - 1 - np.flatnonzero(~both)[-1]) * PHYSICS_DT
                                              if (~both).any() else len(rows) * PHYSICS_DT))
    if len(edges):
        lo, hi = max(edges, key=lambda pair: pair[1] - pair[0])
        landing = np.flatnonzero(force[hi:, side] > 5.)
        report.update(unload_s=rows[lo]["time"], air_s=float((hi - lo) * PHYSICS_DT))
        if len(landing):
            i = hi + landing[0]
            advance = float((positions[i][side, 0] - positions[0][side, 0]) * 1000.)
            report.update(touchdown_s=rows[i]["time"], advance_mm=advance,
                          landing_width_mm=float((positions[i][0, 1] - positions[i][1, 1]) * 1000.),
                          genuine_step=bool(advance > 5. and (hi - lo) * PHYSICS_DT >= .020))
    return report


def main(variant):
    world = NativeWorld()
    trace = RawTrace(world)
    retarget = Retarget(world, trace)
    manifest = json.loads(MANIFEST.read_text())
    cases = [next(c for c in manifest["cases"] if c["case"] == "light_cold_" + side) for side in SIDES]
    paths = [Path(case["force_trace"]) for case in cases]
    source_hashes = {str(p.relative_to(OUTPUT)): digest(p) for p in [FIRST, MANIFEST, *paths]}
    for case, path in zip(cases, paths):
        if source_hashes[str(path.relative_to(OUTPUT))] != case["source_sha"] or not case["safety"]["pass"]:
            raise ValueError(f"Reference is not the safety-confirmed source: {path}")
    sources = [load_reference(world.model, retarget.scratch, trace.sites, trace.torso, p) for p in paths]
    with np.load(FIRST) as first:
        first_targets = first["targets"]
    a5 = world.spec.names.index("beak_input_rotor")
    lower, upper = world.spec.command_ranges.T
    hard_lo, hard_hi = world.spec.hard_ranges.T
    roll_axes = np.array([i for i, name in enumerate(world.spec.names)
                          if name.endswith(("hip_roll", "ankle_roll"))])
    positions, rotations, targets, corrections, goals, stages = [], [], [], [], [], []
    first_fault = None

    def observe(w, pre_qpos, record):
        nonlocal first_fault
        trace(w, pre_qpos, record)
        p, r = feet(trace.scratch, trace.sites)
        positions.append(p)
        rotations.append(r)
        sample = trace.rows[-1]
        actual = sample["qpos"][world.spec.qpos_adr]
        excess = np.maximum(hard_lo - actual, actual - hard_hi)
        axis = int(np.argmax(excess))
        if first_fault is None and (excess[axis] > .001 or sample["forbidden_force"] > .5
                                    or sample["self_penetration"] < -1e-6):
            first_fault = dict(time_s=sample["time"] + PHYSICS_DT, stage=len(stages) + 1,
                               axis=world.spec.names[axis] if excess[axis] > .001 else None,
                               rom_rad=float(max(0., excess[axis])),
                               forbidden_n=sample["forbidden_force"], self_m=sample["self_penetration"],
                               foot_force_n=sample["foot_force"].tolist())

    last = first_targets[0].copy()
    for stage, side in enumerate((1, 0, 1, 0)):
        begin = len(trace.rows)
        retarget.update(world.data.qpos)
        anchor_p, anchor_r = feet(retarget.scratch, retarget.sites)
        anchor_com = retarget.scratch.subtree_com[trace.torso].copy()
        origin = round(variant.start / POLICY_DT) if stage else 0
        ref = sources[side]
        incoming = last.copy()
        cut = variant.cut if stage else min(FIRST_CUT, variant.cut)
        tail = 0
        for index in range(origin, len(ref.targets)):
            local_time = index * POLICY_DT
            if stage:
                p, r, com, weights, elapsed = anchored_goals(ref, index, origin, anchor_p, anchor_r,
                                                           anchor_com, side, variant)
                if variant.nominal_pose:
                    shift = retarget.shift_reference(ref.qpos[index], ref.com[index], p, r, com, weights)
                else:
                    retarget.update(world.data.qpos)
                    shift = retarget.solve(p, r, com, weights)[6:]
                correction = np.clip(variant.gain * shift, -variant.limit, variant.limit)
                control = ref.targets[index].copy()
                control[retarget.legs] += correction
                blend = smooth(elapsed / BLEND_S)
                control = (1. - blend) * incoming + blend * control
                correction *= blend
                goal = np.r_[p.ravel(), com]
            else:
                control = first_targets[index].copy()
                correction = np.zeros(len(retarget.legs))
                goal = np.full(9, np.nan)
            if stage and variant.roll_brake_s:
                # Fixed drive still applies its own speed and torque bounds on
                # every substep. This can start braking a fast roll excursion
                # before the position target alone would slow it.
                ap = roll_axes
                q = world.data.qpos[world.spec.qpos_adr[ap]]
                velocity = world.data.qvel[world.spec.qvel_adr[ap]]
                predicted = q + variant.roll_brake_s * velocity
                safe_target = q - .025*np.sign(velocity) - .02*velocity
                desired = control[ap]
                desired = np.where((velocity > 0) & (predicted > hard_hi[ap] - .008),
                                   np.minimum(desired, safe_target), desired)
                desired = np.where((velocity < 0) & (predicted < hard_lo[ap] + .008),
                                   np.maximum(desired, safe_target), desired)
                control[ap] = desired
            control[a5] = 0.
            last = np.clip(control, lower, upper)
            world.step(last, observe)
            targets.append(last.copy())
            corrections.append(correction)
            goals.append(goal)
            if local_time >= cut:
                tail += 1
                latest = trace.rows[-MIN_DOUBLE_SUPPORT:]
                if all((row["foot_force"] > 5.).all() for row in latest) or tail >= 30:
                    break
        report = measured_step(positions[begin:], trace.rows[begin:], side)
        report.update(start_s=trace.rows[begin]["time"],
                      end_s=trace.rows[-1]["time"] + PHYSICS_DT, reference_start_s=origin * POLICY_DT,
                      reference_end_s=index * POLICY_DT, anchor_sole_m=anchor_p.tolist())
        if stage:
            blend_rows = trace.rows[begin:begin + round(BLEND_S / PHYSICS_DT)]
            minimum = np.min([row["foot_force"] for row in blend_rows], axis=0)
            report["blend_foot_force_min_n"] = minimum.tolist()
            report["blend_in_double_support"] = bool((minimum > 5.).all())
        stages.append(report)
        if report["last_double_support_s"] < MIN_DOUBLE_SUPPORT * PHYSICS_DT or first_fault:
            break

    safety = score_safety(trace, world.spec)
    replay = trace.arrays()
    dx = float((replay["com"][-1, 0] - replay["com"][0, 0]) * 1000.)
    genuine = sum(s.get("genuine_step", False) for s in stages)
    safe_prefix = 0
    for stage in stages:
        if (not stage.get("genuine_step", False) or not stage.get("blend_in_double_support", True)
                or stage["last_double_support_s"] < MIN_DOUBLE_SUPPORT * PHYSICS_DT
                or (first_fault is not None and first_fault["stage"] == safe_prefix + 1)):
            break
        safe_prefix += 1
    result = dict(variant=vars(variant), stages=stages, genuine_steps=genuine, safety=safety,
                  safe_prefix_steps=safe_prefix, first_fault=first_fault, com_dx_mm=dx,
                  teacher_admitted=bool(safe_prefix == 4 and safety["pass"] and dx > 0.),
                  sources=source_hashes)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / variant.name
    write_npz(path.with_suffix(".npz"), **replay, sole_position=positions, sole_rotation=rotations,
              targets=targets, joint_correction=corrections, goals=goals)
    write_json(path.with_suffix(".json"), result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--variant", choices=[v.name for v in (*VARIANTS, *NOMINAL_PAIR)])
    selection.add_argument("--nominal-pair", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    selected = (list(NOMINAL_PAIR) if args.nominal_pair else
                [v for v in (*VARIANTS, *NOMINAL_PAIR) if v.name == args.variant]
                if args.variant else list(VARIANTS))
    if args.jobs == 1:
        reports = [main(v) for v in selected]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            reports = list(pool.map(main, selected))
    if args.variant is None:
        output = "decision_nominal_pair.json" if args.nominal_pair else "decision.json"
        write_json(OUT / output, dict(
            teacher_admitted=any(r["teacher_admitted"] for r in reports),
            variants=len(reports),
            best_safe_prefix_steps=max(r["safe_prefix_steps"] for r in reports),
            results=reports,
        ))
