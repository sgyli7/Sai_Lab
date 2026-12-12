"""Return to centered bilateral support after the physical left-foot placement."""

import argparse
import importlib.util
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_retarget import feet
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, write_json, write_npz


SOURCE = OUTPUT / "gait_native_release_round2/recovery/trial_8_selected.npz"
SOLVER = OUTPUT / "contact_id_teacher/controller.py"


def controller_class():
    spec = importlib.util.spec_from_file_location("r3_contact_id_solver", SOLVER)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SOLVER.parent))
    spec.loader.exec_module(module)
    return module.Controller


def elapsed_trajectory(t, span):
    u = min(t / span, 1.)
    return (u**3 * (10. - 15. * u + 6. * u**2),
            30. * u**2 * (1.-u)**2 / span,
            60. * u * (1.-u) * (1.-2.*u) / span**2)


def run(source, controller, duration, share, unwind, requested_left_load=.5,
        forward_shift=0., terminal_pitch=0., yaw_shift=0., vertical_shift=0.,
        hold_upper_command=False, mass="light", hot=False):
    w = NativeWorld(mass, hot)
    tr = RawTrace(w)
    foot_path = []
    issued = []

    def observe(world, before, record):
        tr(world, before, record)
        positions, _ = feet(tr.scratch, tr.sites)
        foot_path.append(positions)

    with np.load(source, allow_pickle=False) as d:
        prefix, expected = d["targets"], d["qpos"]
    for cmd in prefix:
        w.step(cmd, observe)
        issued.append(cmd)
    if not np.array_equal(tr.arrays()["qpos"], expected):
        raise RuntimeError("The source contact trajectory was not reproduced from neutral")
    first = len(tr.rows)
    ctrl = controller(w)
    if hold_upper_command:
        ctrl.posture[:6] = prefix[-1, :6]
    ctrl.use_drive_supply = True
    ctrl.hold_preview = True
    pose_data = mujoco.MjData(w.model)
    pose_data.qpos[:] = w.data.qpos
    mujoco.mj_forward(w.model, pose_data)
    positions, rotations = feet(pose_data, tr.sites)
    anchor = positions.copy()
    ctrl.sole_orientations = rotations.copy()
    initial_com = pose_data.subtree_com[tr.torso].copy()
    support_center_y = requested_left_load * anchor[0, 1] + (1. - requested_left_load) * anchor[1, 1]
    delta = np.array([forward_shift, share * (support_center_y - initial_com[1]), vertical_shift])
    start_rotation = Rotation.from_quat(w.data.qpos[3:7][[1, 2, 3, 0]]).as_euler("xyz")
    ctrl.torso_roll_goal = 0.
    start_load = tr.rows[-1]["foot_force"]
    initial_share = start_load[0] / start_load.sum()
    terminal_roll = (np.clip(-1.65 * (support_center_y - anchor[:, 1].mean()), -.25, .25)
                     if requested_left_load != .5 else 0.)
    fault = None
    power = []
    for k in range(round((duration + 1.) / POLICY_DT)):
        ratio, speed, acceleration = elapsed_trajectory(k * POLICY_DT, duration)
        angles = start_rotation.copy()
        angles[:2] = ((1. - unwind * ratio) * angles[:2]
                      + unwind * ratio * np.array([terminal_roll, terminal_pitch]))
        angles[2] += yaw_shift * ratio
        ctrl.torso_reference = Rotation.from_euler("xyz", angles).as_matrix()
        desired_share = initial_share + ratio * share * (requested_left_load - initial_share)
        goal = (initial_com + delta * ratio, delta * speed, delta * acceleration)
        try:
            target, _, _, _ = ctrl.solve(goal, anchor, np.zeros_like(anchor), desired_share, False)
        except (RuntimeError, ValueError, FloatingPointError) as error:
            fault = {"solver_at_s": k * POLICY_DT, "detail": str(error)}
            break
        w.step(target, observe)
        issued.append(target)
        power.append(float(ctrl.last_power["hold_error"]))
        recent = RawTrace.__new__(RawTrace)
        recent.rows = tr.rows[-4:]
        fault = first_safety_fault(recent, w.spec)
        if fault:
            break
    arrays = tr.arrays()
    positions = np.array(foot_path)
    exact = np.array_equal(arrays["qpos"][:first], expected)
    safety = score_safety(tr, w.spec)
    tail = slice(-100, None)
    angle = 1. - 2. * np.square(arrays["qpos"][tail, 4:6]).sum(1)
    center = arrays["com"][tail, 1] - positions[tail, :, 1].mean(1)
    movement = np.linalg.norm(arrays["qvel"][tail, :3], axis=1)
    final_load = arrays["foot_force"][tail]
    load_share = final_load[:, 0] / np.maximum(final_load.sum(axis=1), 1.)
    yaw_joints = [w.spec.names.index(f"{side}_hip_yaw") for side in ("left", "right")]
    direction = [1., -1.]
    limits = w.spec.hard_ranges[yaw_joints, [0, 1]]
    yaw_room = direction * (arrays["qpos"][tail, :][:, w.spec.qpos_adr[yaw_joints]] - limits)
    valid_recenter = bool(fault is None and safety["pass"] and angle.min() >= .99
                          and abs(center).max() < .02 and movement.max() < .035
                          and final_load.min() > 10.)
    report = {"duration_s": duration, "desired_center_fraction": share, "lean_unwind_fraction": unwind,
              "prefix_exact": exact, "safety": safety, "first_fault": fault, "centered_stable": valid_recenter,
              "requested_left_load_fraction": requested_left_load,
              "requested_forward_shift_m": forward_shift, "terminal_pitch_rad": terminal_pitch,
              "requested_vertical_shift_m": vertical_shift,
              "requested_yaw_shift_rad": yaw_shift,
              "held_incoming_upper_targets": hold_upper_command,
              "final_left_lower_and_right_upper_yaw_margins_rad": yaw_room.min(axis=0).tolist(),
              "minimum_achieved_left_load_fraction_final_half_second": float(load_share.min()),
              "progress_seconds": w.data.time - first * PHYSICS_DT,
              "final_half_second_minimum_upright": float(angle.min()),
              "max_final_lateral_offset_mm": float(1000 * abs(center).max()),
              "max_final_root_speed_m_s": float(movement.max()),
              "minimum_final_half_second_load_n": final_load.min(0).tolist(),
              "final_sole_site_forward_shift_during_recovery_mm": (1000 * (positions[-1, :, 0] - anchor[:, 0])).tolist(),
              "preview_peak_delivered_error_nm": max(power, default=None)}
    return report, dict(**arrays, sole_position=positions, targets=np.array(issued))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT / "gait_native_release_round2/recenter")
    parser.add_argument("--load-left", action="store_true")
    parser.add_argument("--forward-shift", action="store_true", help="Advance COM onto the already forward left shoe")
    parser.add_argument("--fused", action="store_true", help="Transfer directly after landing recovery")
    parser.add_argument("--fused-heading", action="store_true", help="Prepare hip-yaw reserve during the transfer")
    parser.add_argument("--yaw-preparation", action="store_true", help="Move torso yaw while both shoes remain down")
    parser.add_argument("--hold-upper-command", action="store_true", help="Preserve the incoming static upper targets")
    parser.add_argument("--catch-forward", action="store_true", help="Move forward and up after a landed step")
    parser.add_argument("--heavy-preload", action="store_true", help="Move the loaded stance forward before lift")
    parser.add_argument("--rapid-preload", action="store_true", help="Prepare the right stance after a short crouch")
    parser.add_argument("--heavy-second-support", action="store_true",
                        help="Move onto the forward left shoe while reserving hip yaw range")
    parser.add_argument("--mass", choices=("light", "heavy"), default="light")
    parser.add_argument("--hot", action="store_true")
    args = parser.parse_args()
    controller = controller_class()
    results = []
    if args.catch_forward:
        cases = ((1.25, 1., 1., .5, .034, .025, 0., .012), (1.55, 1., 1., .5, .044, .045, 0., .017),
                 (1.7, 1., 1., .5, .054, .040, 0., .026))
    elif args.heavy_second_support:
        cases = ((2.8, 1., 1., .82, .065, .065, -.12), (3., 1., 1., .84, .075, .075, -.12),
                 (3.2, 1., 1., .85, .090, .085, -.12))
    elif args.rapid_preload:
        cases = ((1.25, 1., 1., .21, .022, .045), (1.5, 1., 1., .19, .032, .060),
                 (2., 1., 1., .18, .037, .060))
    elif args.heavy_preload:
        cases = ((1.5, 0., .6, .2, .024, .035), (1.8, 0., .6, .2, .034, .050),
                 (2., 0., .7, .2, .044, .060))
    elif args.yaw_preparation:
        cases = tuple((1.2, 0., 0., .8, 0., 0., yaw) for yaw in (-.055, -.105, -.155))
    elif args.fused_heading:
        cases = ((3., 1., 1., .82, .055, .060, -.105), (2.4, 1., 1., .82, .055, .060, -.105),
                 (2.5, 1., 1., .84, .067, .070, -.105))
    elif args.fused:
        cases = ((2.6, 1., 1., .79, .040, .06), (3., 1., 1., .82, .050, .08),
                 (3.4, 1., 1., .82, .050, .08))
    elif args.load_left and args.forward_shift:
        cases = ((2.5, 1., 1., .79, .035, .06), (2.5, 1., 1., .82, .045, .08),
                 (2.8, 1., 1., .84, .055, .095))
    elif args.load_left:
        cases = ((1.6, 1., 1., .79), (2., 1., 1., .82), (2., 1., 1., .86))
    else:
        cases = ((2., 1., 1.), (3., 1., 1.), (2.2, .8, .7), (2.2, 1., 0.))
    for i, case in enumerate(cases):
        result, arrays = run(args.source, controller, *case, hold_upper_command=args.hold_upper_command,
                             mass=args.mass, hot=args.hot)
        write_npz(args.out / f"trial_{i:02d}.npz", **arrays)
        results.append({"trace": f"trial_{i:02d}.npz", **result})
        print(result, flush=True)
    write_json(args.out / "summary.json", {"source_sha256": digest(args.source),
               "solver_sha256": digest(SOLVER), "mass": args.mass, "hot": args.hot, "cases": results})


if __name__ == "__main__":
    main()
