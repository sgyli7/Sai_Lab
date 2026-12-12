"""Measure native shoe contact and geometry at their physical solve state."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, SUBSTEPS, digest, write_json, write_npz
from .terrain import load_terrain_model


@dataclass(frozen=True)
class ContactSolve:
    time_s: float
    normal_force_n: np.ndarray
    vertical_force_n: np.ndarray
    clearance_m: np.ndarray
    clearance_measured: np.ndarray
    foot_site_m: np.ndarray
    tangential_speed_m_s: np.ndarray


class ExactContactSensor:
    """Observe solved forces with input-geometry Jacobians and pre-solve velocities."""

    def __init__(self, world, clearance_only_when_unloaded=False):
        # Share the original evaluator's pinned surfaces, geometry IDs and meshes.
        self.geometry = RawTrace(world)
        self.model = world.model
        self.only_unloaded = clearance_only_when_unloaded
        self.foot_side = {body: side for side, body in enumerate(self.geometry.feet)}
        self.force = np.zeros(6)
        self.jacobian = np.zeros((3, self.model.nv))
        self.pre_velocity = np.empty(self.model.nv)
        self.next_time = None
        self.solves = []

    def begin(self, world):
        """Call just before NativeWorld.step, including after a physical reset."""
        if world.model is not self.model:
            raise ValueError("Contact sensor requires the model used at initialization")
        self.pre_velocity[:] = world.data.qvel
        self.next_time = float(world.data.time)
        self.solves.clear()

    def clearance(self, data, side):
        g = self.geometry
        if g.rough:
            points = np.concatenate([
                g.foot_mesh[gid] @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
                for gid in g.foot_geoms[side]
            ])
            return float(np.min(points[:, 2] - g.ground_heights(self.model, points[:, :2])))
        floor = data.geom_xpos[g.floor, 2]
        return min(float((g.foot_mesh[gid] @ data.geom_xmat[gid, 6:9]).min()
                         + data.geom_xpos[gid, 2] - floor) for gid in g.foot_geoms[side])

    def __call__(self, world, _pre_qpos, record):
        time = float(record["time"])
        if self.next_time is None or len(self.solves) >= SUBSTEPS or abs(self.next_time - time) > 1e-9:
            raise RuntimeError("Begin the sensor at the actual state before its four native solves")
        data = world.data
        vertical, normal, weighted = np.zeros((3, 2))
        for index, contact in enumerate(data.contact):
            first, second = map(int, contact.geom)
            if first in self.geometry.surfaces:
                other, direction = second, 1.
            elif second in self.geometry.surfaces:
                other, direction = first, -1.
            else:
                continue
            body = int(self.model.geom_bodyid[other])
            side = self.foot_side.get(body)
            if side is None:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.force)
            basis = contact.frame.reshape(3, 3)
            vertical[side] += direction * (self.force[:3] @ basis)[2]
            reaction = max(0., float(self.force[0]))
            if reaction <= 0.:
                continue
            # Native mj_step keeps these geometry and Jacobian caches at
            # the solve input even though qpos/qvel have been integrated.
            mujoco.mj_jac(self.model, data, self.jacobian, None, contact.pos, body)
            velocity = self.jacobian @ self.pre_velocity
            direction_normal = basis[0]
            tangential = velocity - direction_normal * (direction_normal @ velocity)
            normal[side] += reaction
            weighted[side] += reaction * np.linalg.norm(tangential)

        sites = data.site_xpos[self.geometry.sites].copy()
        measure = np.ones(2, dtype=bool)
        if self.only_unloaded:
            measure = (vertical < .5) & (vertical[::-1] > 10.)
        clearance = np.full(2, np.nan, dtype=np.float64)
        for side in np.flatnonzero(measure):
            clearance[side] = self.clearance(data, side)
        self.solves.append(ContactSolve(
            time, normal, vertical, clearance, measure, sites,
            np.divide(weighted, normal, out=np.zeros_like(weighted), where=normal > 0.),
        ))
        self.pre_velocity[:] = data.qvel
        self.next_time = float(data.time)


def numerical_contact_speed(sensor, world, qpos, qvel):
    """Independent finite-difference check on each loaded body-local contact point."""
    model, data = world.model, world.data
    scratch = sensor.geometry.scratch
    scratch.qpos[:] = qpos
    mujoco.mj_kinematics(model, scratch)
    start_xpos, start_xmat = scratch.xpos.copy(), scratch.xmat.copy().reshape(-1, 3, 3)
    epsilon = 1e-7
    mujoco.mj_integratePos(model, scratch.qpos, qvel, epsilon)
    mujoco.mj_kinematics(model, scratch)
    weighted, total = np.zeros((2, 2))
    for index, contact in enumerate(data.contact):
        g1, g2 = map(int, contact.geom)
        other = g2 if g1 in sensor.geometry.surfaces else g1 if g2 in sensor.geometry.surfaces else None
        if other is None:
            continue
        body = int(model.geom_bodyid[other])
        side = sensor.foot_side.get(body)
        if side is None:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        weight = max(float(force[0]), 0.)
        if weight <= 0.:
            continue
        local = (contact.pos - start_xpos[body]) @ start_xmat[body]
        advanced = scratch.xpos[body] + scratch.xmat[body].reshape(3, 3) @ local
        velocity = (advanced - contact.pos) / epsilon
        surface_normal = contact.frame[:3]
        weighted[side] += weight * np.linalg.norm(velocity - surface_normal * np.dot(surface_normal, velocity))
        total[side] += weight
    return np.divide(weighted, total, out=np.zeros_like(weighted), where=total > 0.), total


def verify(path, terrain, destination):
    with np.load(path, allow_pickle=False) as data:
        targets = data["targets"]
        initial = data["control_qpos"][0]
        qvel = data["control_qvel"][0]
        archived_velocities = data["qvel"]
        original = {key: data[key] for key in ("foot_force", "clearance", "sole_position")}
    world = NativeWorld("light", False, load_terrain_model("light", terrain))
    world.reset(qpos=initial, qvel=qvel)
    sensor = ExactContactSensor(world)
    sparse = ExactContactSensor(world, clearance_only_when_unloaded=True)
    raw = RawTrace(world)
    reports, differences, counterfactual = [], [], []
    first, end = 515, 545

    def observe(w, qpos, record):
        before_v = sensor.pre_velocity.copy()
        raw(w, qpos, record)
        sensor(w, qpos, record)
        sparse(w, qpos, record)
        result = sensor.solves[-1]
        sparse_result = sparse.solves[-1]
        row = raw.rows[-1]
        raw_index = first * SUBSTEPS + len(reports)
        np.testing.assert_array_equal(before_v, archived_velocities[raw_index - 1])
        numerical, expected_normal = numerical_contact_speed(sensor, w, qpos, before_v)
        post, _ = numerical_contact_speed(sensor, w, qpos, w.data.qvel)
        np.testing.assert_array_equal(result.normal_force_n, expected_normal)
        differences.append(np.abs(numerical - result.tangential_speed_m_s))
        counterfactual.append(np.abs(post - numerical))
        np.testing.assert_allclose(result.vertical_force_n, row["foot_force"], rtol=0., atol=1e-12)
        np.testing.assert_allclose(result.clearance_m, row["clearance"], rtol=0., atol=1e-12)
        np.testing.assert_array_equal(result.clearance_m[sparse_result.clearance_measured],
                                      sparse_result.clearance_m[sparse_result.clearance_measured])
        reports.append(result)

    for tick, action in enumerate(targets[:end]):
        if tick >= first:
            sensor.begin(world)
            sparse.begin(world)
            world.step(action, observe)
        else:
            world.step(action)
    expected = {key: value[first*SUBSTEPS:end*SUBSTEPS] for key, value in original.items()}
    actual = {key: np.stack([getattr(row, key) for row in reports])
              for key in ContactSolve.__dataclass_fields__}
    np.testing.assert_allclose(actual["vertical_force_n"], expected["foot_force"], rtol=0., atol=1e-12)
    np.testing.assert_allclose(actual["clearance_m"], expected["clearance"], rtol=0., atol=1e-12)
    np.testing.assert_allclose(actual["foot_site_m"], expected["sole_position"], rtol=0., atol=1e-12)
    max_error = float(np.asarray(differences).max())
    if max_error > 2e-5:
        raise RuntimeError(f"Analytic pre-solve velocity fails independent finite differences: {max_error}")
    write_npz(destination, **actual, finite_difference_speed_error_m_s=differences)
    return {
        "terrain": terrain, "clip_s": [10.30, 10.90], "native_solves": len(reports),
        "source_trace_sha256": digest(path), "source_vertical_force_clearance_and_site_match": True,
        "absolute_normal_contact_load_matches_independent_sum": True,
        "pre_qvel_matches_previous_archived_solve": True,
        "max_finite_difference_speed_error_m_s": max_error,
        "max_post_velocity_counterfactual_difference_m_s": float(np.asarray(counterfactual).max()),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=OUTPUT / "gait_step_ppo_smoke/corrected_extended_eval")
    parser.add_argument("--out", type=Path, default=OUTPUT / "gait_exact_sensor_round2")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [verify(args.source / f"{scene}.npz", scene, args.out / f"{scene}.npz")
             for scene in ("flat", "heldout-moderate-2")]
    write_json(args.out / "report.json", {
        "cases": cases,
        "integration_plan": {
            "activation": "Optional CPU telemetry mode; default native task behavior unchanged",
            "per_action": "Four chronological solves with contact loads, measured-clearance flag, foot site and loaded tangential speed",
            "step_credit": "Require measured complete-shoe clearance followed by positive advance and solved same-foot reload; alternate actual landing sides",
            "startup": "Wait 0.30 s after restoring momentum before scoring forward progress",
            "slip": "Use normal-load-weighted excess tangential speed above 0.012 m/s as a moderate training cost",
        },
    })
    print(cases, flush=True)


if __name__ == "__main__":
    main()
