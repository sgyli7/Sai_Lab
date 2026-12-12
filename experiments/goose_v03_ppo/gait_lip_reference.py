"""Two half-steps of constant-height LIP fitted to the official shoe geometry."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .evaluate import RawTrace
from .gait_retarget import feet, kinematics
from .plant import NativeWorld, OUTPUT, POLICY_DT, XML_SHA, contract, digest, write_json, write_npz


OUT = OUTPUT / "gait_orbit_round3/lip_reference"
HALF_S = .50
SPEED_M_S = .40
COM_HEIGHT_M = .310
SWING_HEIGHT_M = .048
WIDTHS_M = (.23, .28)


def smooth5(t):
    return t**3 * (10. + t * (-15. + 6. * t))


def lip_path(times, sole_origins, sole_rotations, width, ground, heading, gravity, height):
    """Return raw LIP position/velocity and stationary-support foot references."""
    d = HALF_S * SPEED_M_S
    angle = Rotation.from_euler("z", heading).as_matrix()
    omega = np.sqrt(gravity / height)
    phase = np.minimum((times / HALF_S + 1.e-10).astype(int), 1)
    t = times - phase * HALF_S
    centered = omega * (t - HALF_S / 2.)
    half = omega * HALF_S / 2.
    b = (1. - 2. * phase) * width / 2.
    origin_x = float(sole_origins[0, 0])
    x = origin_x + phase * d + .5 * d * np.sinh(centered) / np.sinh(half)
    y = b * (1. - np.cosh(centered) / np.cosh(half))
    z = np.full(len(times), ground + height)
    vx = .5 * d * omega * np.cosh(centered) / np.sinh(half)
    vy = -b * omega * np.sinh(centered) / np.cosh(half)
    progress = np.clip(t / HALF_S, 0., 1.)
    swing = 1 - phase
    placement = np.repeat(sole_origins[None], len(times), axis=0)
    y_sole = np.array([width / 2., -width / 2.])
    for i, (stand, lifted, s) in enumerate(zip(phase, swing, progress, strict=True)):
        placement[i, :, 1] = y_sole
        stance_x = origin_x + stand * d
        placement[i, stand, 0] = stance_x
        placement[i, lifted, 0] = stance_x - d + 2. * d * smooth5(s)
        vertical_progress = min(2. * s, 2. * (1. - s))
        placement[i, lifted, 2] += SWING_HEIGHT_M * smooth5(vertical_progress)
    target_com = np.column_stack((x, y, z)) @ angle.T
    target_velocity = np.column_stack((vx, vy, np.zeros_like(vx))) @ angle.T
    return (target_com, target_velocity, placement @ angle.T,
            np.repeat((angle @ sole_rotations)[None], len(times), axis=0), phase, omega)


class GeometryFit:
    """Fit free-root geometry and actuated legs in an independent model scratch."""

    def __init__(self, world, trace, heading):
        self.model = world.model
        self.spec = world.spec
        self.data = mj.MjData(self.model)
        self.sites = trace.sites
        self.torso = trace.torso
        self.legs = world.spec.qpos_adr[6:]
        self.base = world.spec.stand.copy()
        self.heading = heading
        qlo, qhi = world.spec.hard_ranges[6:].T
        clo, chi = world.spec.command_ranges[6:].T
        qlo, qhi = np.maximum(qlo, clo), np.minimum(qhi, chi)
        self.step_limit = POLICY_DT * np.array([row["speed_limit_rad_s"] for row in contract("light")["joints"][6:]])
        self.lo = np.r_[[-.7, -.9, -.3, -.50, -.55, heading - .50], qlo]
        self.hi = np.r_[[1.2, 1.2, .20, .50, .55, heading + .50], qhi]

    def update(self, values):
        q = self.base.copy()
        q[:3] = values[:3]
        q[3:7] = Rotation.from_euler("xyz", values[3:6]).as_quat()[[3, 0, 1, 2]]
        q[self.legs] = values[6:]
        kinematics(self.model, self.data, q)
        return q

    def initial(self, com_goal):
        zero = self.base.copy()
        kinematics(self.model, self.data, zero)
        offset = self.data.subtree_com[self.torso].copy() - self.base[:3]
        return np.r_[com_goal - offset, [0., 0., self.heading], self.base[self.legs]]

    def fit(self, previous, positions, rotations, com, stance, first, contact_mask=None):
        foot_weight = np.array([1150., 1150.])
        foot_weight[stance] = 1750.
        if contact_mask is not None:
            foot_weight[np.asarray(contact_mask, dtype=bool)] = 1750.

        def residual(candidate):
            self.update(candidate)
            p, r = feet(self.data, self.sites)
            angle = Rotation.from_matrix(rotations.transpose(0, 2, 1) @ r).as_rotvec()
            return np.r_[((p - positions) * foot_weight[:, None]).ravel(),
                         (65. * angle).ravel(),
                         420. * (self.data.subtree_com[self.torso] - com),
                         1.6 * (candidate[3:6] - [0., 0., self.heading]),
                         (1.1 if first else 2.2) * (candidate[6:] - previous[6:])]

        lower, upper = self.lo.copy(), self.hi.copy()
        if not first:
            lower[6:] = np.maximum(lower[6:], previous[6:] - self.step_limit)
            upper[6:] = np.minimum(upper[6:], previous[6:] + self.step_limit)
        result = least_squares(residual, np.clip(previous, lower, upper),
                               bounds=(lower, upper), max_nfev=100, ftol=1.e-10, xtol=1.e-10, gtol=1.e-9)
        q = self.update(result.x)
        positions_actual, rotations_actual = feet(self.data, self.sites)
        return (result.x, q, positions_actual, rotations_actual,
                self.data.subtree_com[self.torso].copy(), result.nfev, result.optimality)


def centered_velocity(model, positions):
    values = np.empty((len(positions), model.nv))
    for i, _ in enumerate(positions):
        lo = max(0, i - 1)
        hi = min(len(positions) - 1, i + 1)
        mj.mj_differentiatePos(model, values[i], (hi - lo) * POLICY_DT, positions[lo], positions[hi])
    return values


def generate(width, heading_deg=0., height=COM_HEIGHT_M, output=OUT):
    world = NativeWorld()
    measured = RawTrace(world)
    official_p, official_r = feet(world.data, measured.sites)
    ground = float(world.data.geom_xpos[measured.floor, 2])
    heading = np.deg2rad(heading_deg)
    times = np.arange(round(2. * HALF_S / POLICY_DT) + 1) * POLICY_DT
    reference_com, reference_velocity, reference_p, reference_r, stance, omega = lip_path(
        times, official_p, official_r, width, ground, heading, abs(world.model.opt.gravity[2]), height)
    solver = GeometryFit(world, measured, heading)
    hint = solver.initial(reference_com[0])
    frames = []
    foot_minimum = []
    for i in range(len(times)):
        solution = solver.fit(hint, reference_p[i], reference_r[i], reference_com[i], stance[i], first=i == 0)
        hint = solution[0]
        frames.append(solution[1:])
        foot_minimum.append([
            min(float((measured.foot_mesh[g] @ solver.data.geom_xmat[g, 6:9]).min()
                      + solver.data.geom_xpos[g, 2] - ground) for g in geoms)
            for geoms in measured.foot_geoms
        ])
    qpos, foot_p, foot_r, com, evaluations, optimality = (np.array(parts) for parts in zip(*frames, strict=True))
    qvel = centered_velocity(world.model, qpos)
    targets = qpos[:, world.spec.qpos_adr]
    rates = qvel[:, world.spec.qvel_adr]
    speed_limits = np.array([row["speed_limit_rad_s"] for row in contract("light")["joints"]])
    hard_lo, hard_hi = world.spec.hard_ranges.T
    command_lo, command_hi = world.spec.command_ranges.T
    hard_clearance = np.minimum(targets - hard_lo, hard_hi - targets)
    command_clearance = np.minimum(targets - command_lo, command_hi - targets)
    speed_clearance = speed_limits - np.abs(rates)
    foot_position_error = np.linalg.norm(foot_p - reference_p, axis=2)
    foot_orientation_error = np.linalg.norm(Rotation.from_matrix(
        (reference_r.transpose(0, 1, 3, 2) @ foot_r).reshape(-1, 3, 3)).as_rotvec(), axis=1).reshape(-1, 2)
    measured_velocity = np.empty_like(com)
    jac = np.empty((3, world.model.nv))
    for i, pose in enumerate(qpos):
        kinematics(world.model, solver.data, pose)
        mj.mj_jacSubtreeCom(world.model, solver.data, jac, measured.torso)
        measured_velocity[i] = jac @ qvel[i]
    path = output / f"width_{round(1000. * width):03}mm.npz"
    write_npz(path, time_s=times, targets=targets, qpos=qpos, qvel=qvel, support_side=stance,
              desired_com_m=reference_com, desired_com_velocity_m_s=reference_velocity,
              desired_sole_position_m=reference_p, desired_sole_rotation=reference_r,
              actual_com_m=com, actual_com_velocity_m_s=measured_velocity,
              actual_sole_position_m=foot_p, actual_sole_rotation=foot_r,
              actual_shoe_clearance_m=foot_minimum, foot_position_error_m=foot_position_error,
              foot_orientation_error_rad=foot_orientation_error, com_error_m=com-reference_com,
              joint_speed_rad_s=rates, actuator_hard_limits_rad=world.spec.hard_ranges,
              actuator_command_limits_rad=world.spec.command_ranges, actuator_speed_limits_rad_s=speed_limits,
              hard_clearance_rad=hard_clearance, command_clearance_rad=command_clearance,
              speed_clearance_rad_s=speed_clearance, ik_evaluations=evaluations, ik_optimality=optimality,
              joint_names=world.spec.names, qpos_addresses=world.spec.qpos_adr,
              qvel_addresses=world.spec.qvel_adr)
    indices = np.arange(len(times))
    stride = int(round(HALF_S / POLICY_DT))
    details = {
        "profile": "geometric constant-height LIP seed",
        "source_model_sha256": XML_SHA["light"],
        "target_width_m": width,
        "actual_boundary_lateral_width_m": (foot_p[::stride, 0] - foot_p[::stride, 1]) @
                                            Rotation.from_euler("z", heading).as_matrix()[:,1],
        "com_height_above_floor_m": height, "gravity_m_s2": abs(float(world.model.opt.gravity[2])),
        "omega_rad_s": float(omega), "half_step_s": HALF_S, "desired_average_speed_m_s": SPEED_M_S,
        "heading_deg": heading_deg, "selected_ground_z_m": ground, "swing_reference_height_m": SWING_HEIGHT_M,
        "reference_boundary_com_m": reference_com[::stride].tolist(),
        "reference_boundary_velocity_m_s": reference_velocity[::stride].tolist(),
        "maximum_stance_position_error_mm": float(1000. * foot_position_error[indices, stance].max()),
        "maximum_swing_position_error_mm": float(1000. * foot_position_error[indices, 1-stance].max()),
        "maximum_sole_orientation_error_deg": float(np.rad2deg(foot_orientation_error.max())),
        "maximum_com_error_mm": float(1000. * np.linalg.norm(com-reference_com, axis=1).max()),
        "maximum_com_velocity_error_m_s": float(np.linalg.norm(measured_velocity-reference_velocity, axis=1).max()),
        "minimum_actual_support_clearance_mm": float(1000. * np.asarray(foot_minimum)[indices, stance].min()),
        "maximum_actual_swing_clearance_mm": float(1000. * np.asarray(foot_minimum)[indices, 1-stance].max()),
        "full_cycle_joint_closure_rms_rad": float(np.sqrt(np.mean((targets[-1] - targets[0])**2))),
        "maximum_speed_excess_rad_s": float(max(0., -speed_clearance.min())),
        "speed_excess_axes": {name: float(-speed_clearance[:, i].min())
                              for i, name in enumerate(world.spec.names) if speed_clearance[:, i].min() < 0.},
        "maximum_hard_limit_excess_rad": float(max(0., -hard_clearance.min())),
        "maximum_command_limit_excess_rad": float(max(0., -command_clearance.min())),
        "path": path.name, "sha256": digest(path), "physical_world_steps": world.steps,
    }
    details["actual_boundary_lateral_width_m"] = details["actual_boundary_lateral_width_m"].tolist()
    write_json(path.with_suffix(".json"), details)
    print(f"{width:.3f}m: stance={details['maximum_stance_position_error_mm']:.3f}mm "
          f"swing={details['maximum_swing_position_error_mm']:.3f}mm COM={details['maximum_com_error_mm']:.3f}mm",
          flush=True)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--heading-deg", type=float, default=0.)
    parser.add_argument("--height-m", type=float, default=COM_HEIGHT_M)
    args = parser.parse_args()
    if not np.isfinite(args.heading_deg) or not .22 <= args.height_m <= .34:
        raise ValueError("Expected finite heading and a feasible .22–.34 m geometric COM height")
    rows = [generate(width, args.heading_deg, args.height_m, args.output) for width in WIDTHS_M]
    write_json(args.output / "manifest.json", {"cases": rows, "control_period_s": POLICY_DT,
               "mass": "light", "total_sampled_duration_s": 2.*HALF_S,
               "pose_fit_bounds": "Intersection of official hard and command ranges; adjacent samples obey nominal actuator rate limits",
               "scope": "Kinematic seed with analytic constant-height LIP reference; no native time integration"})


if __name__ == "__main__":
    main()
