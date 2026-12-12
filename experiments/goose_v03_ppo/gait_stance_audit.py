"""Measure the reachable R3 weight transfer with the two actual sole frames fixed."""

from argparse import ArgumentParser
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json, write_npz
from .squat_phase import measure_state


def prepare(world, actor):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(actor), sess_options=opts, providers=["CPUExecutionProvider"])
    for tick in range(96):
        command = np.array([[tick * POLICY_DT, 0.]], dtype=np.float32)
        encoders = measure_state(world.spec, world.data.qpos, world.data.qvel)
        action, = session.run(["targets"], {"command": command,
                                             "encoders": encoders[None].astype(np.float32)})
        world.step(action[0])
    for _ in range(50):
        world.step(action[0])
    return world.data.qpos.copy(), action[0].astype(float)


def contact_points(world, side):
    m, d = world.model, world.data
    foot = m.body(f"{side}_ankle_roll").id
    ground = m.geom("ground").id
    points = []
    for con in d.contact:
        pair = list(con.geom)
        if ground in pair and m.geom_bodyid[pair[1 - pair.index(ground)]] == foot:
            points.append(con.pos.copy())
    if len(points) < 3:
        raise ValueError(f"Settled source has only {len(points)} contacts under {side} sole")
    return np.asarray(points)


class StanceSolve:
    def __init__(self, world, upper_balance=False):
        self.m = m = world.model
        self.spec = world.spec
        self.base = world.data.qpos.copy()
        self.d = mujoco.MjData(m)
        self.d.qpos[:] = self.base
        self.sites = [m.site(f"{side}_foot_center").id for side in ("left", "right")]
        self.foot_ids = [m.body(f"{side}_ankle_roll").id for side in ("left", "right")]
        self.torso = m.body("torso").id
        self.controlled = np.r_[np.arange(5), np.arange(6, 18)] if upper_balance else np.arange(6, 18)
        self.joints = self.spec.qpos_adr[self.controlled]
        self.euler = Rotation.from_quat(self.base[3:7][[1, 2, 3, 0]]).as_euler("xyz")
        self.evaluate()
        self.foot_origin = self.d.site_xpos[self.sites].copy()
        self.rotations = Rotation.from_matrix(self.d.site_xmat[self.sites].reshape(2, 3, 3).copy())
        self.com0 = self.d.subtree_com[self.torso].copy()
        self.points = [contact_points(world, side) for side in ("left", "right")]

    def evaluate(self, x=None):
        if x is not None:
            d = self.d
            d.qpos[:3] = x[:3]
            d.qpos[3:7] = Rotation.from_euler("xyz", x[3:6]).as_quat()[[3, 0, 1, 2]]
            d.qpos[self.joints] = x[6:]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def geometry(self):
        translation = self.d.site_xpos[self.sites] - self.foot_origin
        current = Rotation.from_matrix(self.d.site_xmat[self.sites].reshape(2, 3, 3).copy())
        rotation = (self.rotations.inv() * current).as_rotvec()
        return translation, rotation

    def contact_forces(self):
        """Test a static wrench with nonnegative normal forces at recorded soles."""
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        jac = np.zeros((3, m.nv))
        columns = []
        for body, points in zip(self.foot_ids, self.points, strict=True):
            for point in points:
                mujoco.mj_jac(m, d, jac, None, point, body)
                columns.append(jac[2].copy())
        matrix = np.asarray(columns).T
        bias = d.qfrc_bias
        force, error = nnls(matrix[:6], bias[:6])
        torque = bias - matrix @ force
        # Map the static torque to the same absolute position-target interface.
        s = self.spec
        target = d.qpos[s.qpos_adr] + torque[s.qvel_adr] / s.kp
        lo, hi = s.command_ranges.T
        return force, float(error), target, bool(np.all((target >= lo) & (target <= hi)))

    def sweep(self, roll_room):
        start = np.r_[self.base[:3], self.euler, self.base[self.joints]]
        xy_motion = np.array([.16, .19, .05])
        orient_room = np.array([roll_room, .08, .005])
        qlo, qhi = self.spec.hard_ranges[self.controlled].T
        bounds = (np.r_[start[:3]-xy_motion, self.euler-orient_room, qlo+.003],
                  np.r_[start[:3]+xy_motion, self.euler+orient_room, qhi-.003])
        seed = np.clip(start, *bounds)
        output, poses, commands = [], [], []
        # CoM x follows the middle of the right support contacts by the time
        # the transfer reaches that sole. Height stays at the actual bend.
        support = np.median(self.points[1], axis=0)
        for part in np.linspace(0., 1., 13):
            com = self.com0 + part * np.r_[support[:2]-self.com0[:2], 0.]

            def error(x):
                self.evaluate(x)
                translation, rotation = self.geometry()
                return np.r_[1200.*translation.ravel(), 110.*rotation.ravel(),
                             250.*(self.d.subtree_com[self.torso] - com),
                             .22*(x[6:] - start[6:])]

            fit = least_squares(error, seed, bounds=bounds, max_nfev=260, ftol=1.e-10)
            self.evaluate(fit.x)
            translation, rotation = self.geometry()
            actual = self.d.subtree_com[self.torso].copy()
            forces, force_error, target, fit_commands = self.contact_forces()
            physical = self.d.qpos.copy()
            points = ConvexHull(self.points[1][:, :2])
            # A positive value means the actual projection is inside the sole.
            margin = -(points.equations[:, :2] @ actual[:2] + points.equations[:, 2]).max()
            excess = max((np.linalg.norm(translation, axis=1).max() - .001),
                         (np.linalg.norm(rotation, axis=1).max() - np.deg2rad(1.)))
            output.append({
                "part": float(part), "requested_com_m": com.tolist(), "com_m": actual.tolist(),
                "foot_error_mm": float(1000. * np.linalg.norm(translation, axis=1).max()),
                "foot_error_deg": float(np.rad2deg(np.linalg.norm(rotation, axis=1).max())),
                "com_error_mm": float(1000. * np.linalg.norm(com-actual)),
                "torso_roll_deg": float(np.rad2deg(fit.x[3])),
                "left_hip_roll_rad": float(physical[self.spec.qpos_adr[self.spec.names.index("left_hip_roll")]]),
                "head_joint_targets_rad": target[:5].tolist(),
                "right_support_margin_mm": float(1000.*margin),
                "normal_forces_n": [float(forces[:len(self.points[0])].sum()),
                                    float(forces[len(self.points[0]):].sum())],
                "static_wrench_residual": force_error, "command_within_contract": fit_commands,
                "geometry_pass": bool(excess <= 0. and np.linalg.norm(com - actual) <= .002),
            })
            poses.append(physical)
            commands.append(target)
            seed = fit.x
        return output, np.array(poses), np.array(commands)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT / "gait_stance_round2")
    args = parser.parse_args()
    report = {"actor_sha256": digest(args.actor),
              "scope": "Kinematic feasibility and static normal-force balance on measured nominal sole frames",
              "cases": {}}
    for mass in ("light", "heavy"):
        world = NativeWorld(mass, False)
        initial, command = prepare(world, args.actor)
        solve = StanceSolve(world)
        for roll in (.002, .20, .38):
            rows, qpos, targets = solve.sweep(roll)
            key = f"{mass}_{roll:g}"
            write_npz(args.output / f"{key}.npz", qpos=qpos, targets=targets, initial=initial,
                      initial_target=command, left_contacts=solve.points[0], right_contacts=solve.points[1])
            report["cases"][key] = rows
            print(key, json.dumps(rows[-1]), flush=True)
    write_json(args.output / "geometry.json", report)


if __name__ == "__main__":
    main()
