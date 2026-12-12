"""Reproduce the R3 foot-supported squat using only 50 Hz position targets."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco
import numpy as np

from .plant import NativeWorld, OUTPUT, digest, source_identity, verify_bundle, write_json, write_npz

FOLD = Path("/home/ethan/Projects/Sai_Rotbots/artifacts/goose_v0_2/"
            "v03_r3_280_form_func_001/closeout/b_release/evidence/motion/cpu/fold")
CASES = [(mass, hot) for mass in ("light", "heavy") for hot in (False, True)]


def smoothstep(ratio):
    ratio = np.clip(ratio, 0., 1.)
    return ratio**2 * (3. - 2. * ratio)


def commands(phase):
    look = np.deg2rad(15.) * (
        smoothstep((phase - 4.1) / .5)
        - 2. * smoothstep((phase - 5.05) / .9)
        + smoothstep((phase - 6.6) / .35)
    )
    # Deployment commands contain the requested operation, not the teacher phase.
    command = np.zeros((len(phase), 24), dtype=np.float32)
    command[:, 0] = (phase < 0.) | (phase >= 6.6)
    command[:, 2] = 1. - command[:, 0]
    command[:, 8] = look
    command[:, 9] = .195 * command[:, 2]
    return command


def fold_targets(world, source):
    with np.load(source, allow_pickle=False) as old:
        if len(old["target"]) != 2200 or old["target"].shape != old["ff_nm"].shape:
            raise ValueError("Unexpected old B squat source record")
        for name in ("target", "ff_nm"):
            samples = old[name].reshape(-1, 4, 18)
            if not np.array_equal(samples, np.repeat(samples[:, :1], 4, axis=1)):
                raise ValueError("Old target or feedforward changes inside a 20 ms command")
        lo, hi = world.spec.command_ranges.T
        phase = old["time_s"][::4].copy()
        command = commands(phase)
        targets = np.clip(np.clip(old["target"][::4], lo, hi) + old["ff_nm"][::4] / world.spec.kp, lo, hi)
    targets[:, world.spec.names.index("neck_yaw")] += command[:, 8]
    return phase, np.clip(targets, lo, hi), command


class FoldEvidence:
    def __init__(self, world):
        model = world.model
        self.world = world
        self.floor = model.geom("ground").id
        self.torso = model.body("torso").id
        self.foot = [model.body(f"{side}_ankle_roll").id for side in ("left", "right")]
        self.site = [model.site(f"{side}_foot_center").id for side in ("left", "right")]
        self.head = model.body("head_roll").id
        self.neck_yaw = model.joint("neck_yaw").qposadr[0]
        self.abdomen = [
            g for g in range(model.ngeom)
            if model.geom_bodyid[g] == self.torso and model.geom_contype[g]
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        ]
        self.mesh = []
        for geom in self.abdomen:
            mesh = model.geom_dataid[geom]
            begin = model.mesh_vertadr[mesh]
            self.mesh.append(model.mesh_vert[begin:begin + model.mesh_vertnum[mesh]])
        eq = model.equality("beak_distal_pin").id
        self.pin_bodies = [model.eq_obj1id[eq], model.eq_obj2id[eq]]
        self.pin_local = model.eq_data[eq, :6].reshape(2, 3)
        self.force = np.zeros(6)
        self.rows = []

    def __call__(self, world, before, record):
        m, d, s = world.model, world.data, world.spec
        ground = d.geom_xpos[self.floor, 2]
        pads = np.zeros((2, 2))
        self_collision = 0
        forbidden_force = 0.
        for i, contact in enumerate(d.contact):
            first, second = map(int, contact.geom)
            if self.floor not in (first, second):
                if contact.dist < -1e-6:
                    self_collision += 1
                continue
            other = second if first == self.floor else first
            body = m.geom_bodyid[other]
            mujoco.mj_contactForce(m, d, i, self.force)
            fz = (contact.frame.reshape(3, 3).T @ self.force[:3])[2]
            if first != self.floor:
                fz = -fz
            if body not in self.foot:
                forbidden_force += max(fz, 0.)
                continue
            foot = self.foot.index(body)
            local_x = (contact.pos - d.site_xpos[self.site[foot]]) @ d.xmat[body].reshape(3, 3)[:, 0]
            label = m.geom(other).name
            front = "forefoot" in label or ("heel" not in label and local_x >= 0.)
            pads[foot, int(front)] += fz
        abdomen = min(float(vertices @ d.geom_xmat[g, 6:9] + d.geom_xpos[g, 2] - ground)
                      for g, verts in zip(self.abdomen, self.mesh, strict=True)
                      for vertices in (verts[(verts @ d.geom_xmat[g, 6:9]).argmin()],))
        lo, hi = s.hard_ranges.T
        q = np.stack((before[s.qpos_adr], d.qpos[s.qpos_adr]))
        rom = max(0., (lo - q).max(), (q - hi).max())
        anchor = d.xpos[self.pin_bodies] + np.einsum(
            "ijk,ik->ij", d.xmat[self.pin_bodies].reshape(2, 3, 3), self.pin_local)
        self.rows.append((
            record["time"], s.stand[2] - before[2], d.subtree_com[self.torso, 2] - ground,
            pads.min(), np.rad2deg(np.arccos(np.clip(d.xmat[self.foot, 8], -1., 1.))).max(),
            abdomen, rom, self_collision, forbidden_force, d.xmat[self.torso, 8],
            np.linalg.norm(before[:2] - s.stand[:2]), before[self.neck_yaw],
            np.linalg.norm(anchor[0] - anchor[1]), record["positive_joint_power"],
            record["thermal"].max(),
        ))

    def summarize(self, phase, steps):
        rows = np.array(self.rows)
        time = phase[0] + np.arange(steps) * .005
        if len(rows) != steps or not np.allclose(rows[:, 0], time - phase[0], rtol=0, atol=1e-9):
            raise RuntimeError("Teacher evidence is missing physical substeps")
        hold = (time >= 4.6 - 1e-9) & (time < 6.6 - 1e-9)
        good = (
            (rows[:, 1] >= .190) & (rows[:, 1] <= .200)
            & (rows[:, 2] >= .190) & (rows[:, 2] <= .205)
            & (rows[:, 3] > 1.) & (rows[:, 4] <= 1.) & (rows[:, 5] >= .040)
        )
        stable = ((rows[:, 9] >= .99) & (rows[:, 10] <= .015)
                  & (np.abs(rows[:, 1]) <= .015) & (rows[:, 3] > 1.))
        windows = [
            i for i in np.flatnonzero((time >= 6.6 - 1e-9) & (time <= 9.6 + 1e-9))
            if i + 200 <= len(time) and stable[i:i + 200].all()
        ]
        yaw = np.rad2deg(rows[hold, 11])
        peak = rows.max(axis=0)
        passes = bool(
            (hold & good).sum() == hold.sum() == 400
            and yaw.min() <= -14.5 and yaw.max() >= 14.5
            and peak[6] <= .001 and peak[7] == 0 and peak[8] <= .5
            and peak[12] <= .0005 and peak[13] <= 750.
            and windows and stable[-200:].all()
        )
        return rows, {
            "pass": passes,
            "hold_substeps": int((hold & good).sum()),
            "depth_mm": [1000.*float(f(rows[hold, 1])) for f in (min, max)],
            "com_above_floor_mm": [1000.*float(f(rows[hold, 2])) for f in (min, max)],
            "min_pad_zone_n": float(rows[hold, 3].min()),
            "shoe_tilt_peak_deg": float(rows[hold, 4].max()),
            "abdomen_minimum_clearance_mm": 1000.*float(rows[hold, 5].min()),
            "joint_range_excess_rad": float(peak[6]),
            "self_collision_substeps": int((rows[:, 7] > 0.).sum()),
            "nonfoot_support_max_n": float(peak[8]),
            "neck_yaw_deg": [float(yaw.min()), float(yaw.max())],
            "beak_pin_max_mm": float(1000. * peak[12]),
            "positive_power_peak_w": float(peak[13]),
            "thermal_peak": float(peak[14]),
            "rise_to_stability_s": float(time[windows[0]] - 6.6) if windows else None,
            "last_second_stable": bool(stable[-200:].all()),
        }


def run_fold(directory, mass, hot, quiet_beak=False):
    world = NativeWorld(mass, hot)
    temperature = "hot" if hot else "cold"
    source = FOLD / f"{mass}_{temperature}_fold.npz"
    phase, targets, command = fold_targets(world, source)
    if quiet_beak:
        targets[:, world.spec.names.index("beak_input_rotor")] = world.spec.neutral[5]
    initial = world.snapshot()
    evidence = FoldEvidence(world)
    poses, speeds = [world.data.qpos.copy()], [world.data.qvel.copy()]
    for action in targets:
        world.step(action, evidence)
        poses.append(world.data.qpos.copy())
        speeds.append(world.data.qvel.copy())
    raw, summary = evidence.summarize(phase, world.steps)
    end = world.snapshot()
    replay = NativeWorld(mass, hot)
    replay.restore(initial)
    for action in targets:
        replay.step(action)
    checked = replay.snapshot()
    summary.update({
        "world": f"{mass}_{temperature}", "physics_steps": world.steps,
        "seconds": world.data.time, "actions": len(targets), "quiet_beak": quiet_beak,
        "official_xml_sha256": source_identity(mass)["robot.xml"],
        "source_trace": str(source), "source_trace_sha256": digest(source),
        "replay_identical": bool(np.array_equal(end["integration"], checked["integration"])
                                 and end["drive"] == checked["drive"]),
    })
    trace = directory / f"{mass}_{temperature}.npz"
    write_npz(trace, qpos=poses, qvel=speeds, targets=targets, command=command, phase=phase,
              substeps=raw, initial_integration=initial["integration"], final_integration=end["integration"],
              initial_drive=json.dumps(initial["drive"]), final_drive=json.dumps(end["drive"]))
    write_json(directory / f"{mass}_{temperature}.json", summary)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT / "squat_teacher")
    parser.add_argument("--quiet-beak", action="store_true",
                        help="Keep the unrequested beak rotor at its official neutral target")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "source.json", verify_bundle())
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(run_fold, args.out, mass, hot, args.quiet_beak) for mass, hot in CASES]
        summary = [future.result() for future in results]
    write_json(args.out / "matrix.json", {"teacher": True, "cases": summary,
                                            "passed": sum(row["pass"] and row["replay_identical"]
                                                          for row in summary)})
    for row in summary:
        print(row["world"], row["pass"], row["hold_substeps"], row["rise_to_stability_s"], flush=True)
    if not all(row["pass"] and row["replay_identical"] for row in summary):
        raise SystemExit("Squat teacher failed the official CPU replay")


if __name__ == "__main__":
    main()
