"""CPU batch for phase-based locomotion on the official Goose R3 plant."""

import multiprocessing as mp
from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np

from .evaluate import RawTrace
from .plant import NativeWorld, SUBSTEPS, XML_SHA, digest, load_model, make_drive, spec_for
from .terrain import load_terrain_model, terrain_ids


_SOLVE_SHAPES = {
    "foot_load": (SUBSTEPS, 2),
    "foot_normal": (SUBSTEPS, 2),
    "clearance": (SUBSTEPS, 2),
    "slip_speed": (SUBSTEPS, 2),
    "rom_excess": (SUBSTEPS,),
    "forbidden": (SUBSTEPS,),
    "self_pen": (SUBSTEPS,),
    "leg_gain": (SUBSTEPS, 2),
    "pack_gain": (SUBSTEPS,),
    "substep_com": (SUBSTEPS, 3),
    "substep_quat": (SUBSTEPS, 4),
    "foot_site_speed": (SUBSTEPS, 2),
}


def _cases(count):
    if count < 16 or count % 16:
        raise ValueError("Use a multiple of 16 worlds for equal mass/heat blocks and 50/25/25 terrain")
    per_grade = count // 16
    cases = []
    for group, (mass, hot) in enumerate(
        (mass, hot) for mass in ("light", "heavy") for hot in (False, True)
    ):
        scenes = ["flat"] * (2 * per_grade)
        for level in ("mild", "moderate"):
            cohort = terrain_ids("train", (level,))
            # Rotate small cohorts to avoid repeatedly using the first seed.
            scenes.extend(cohort[(group * per_grade + j) % len(cohort)] for j in range(per_grade))
        cases.extend((mass, hot, scene) for scene in scenes)
    return tuple(cases)


class _SolveReader:
    """Read model geometry and solved constraints before caches are refreshed."""

    def __init__(self, world):
        self.geometry = RawTrace(world)
        self.model = world.model
        self.side = np.full(self.model.ngeom, -1, dtype=np.int8)
        for side, body in enumerate(self.geometry.feet):
            self.side[self.model.geom_bodyid == body] = side
        self.force = np.zeros(6)
        self.jac = np.empty((3, self.model.nv))
        self.pre_vel = np.empty(self.model.nv)
        self.lo, self.hi = world.spec.hard_ranges.T
        self.address = world.spec.qpos_adr
        self.rows = None
        self.substep = 0

    def clear(self, data, rows):
        self.substep = 0
        self.rows = rows
        for value in rows.values():
            value.fill(0)
        rows["substep_quat"][:, 0] = 1.
        self.pre_vel[:] = data.qvel

    def _sole_z(self, data, side):
        g = self.geometry
        return min(
            np.min(g.foot_mesh[geom] @ data.geom_xmat[geom, 6:9]) + data.geom_xpos[geom, 2]
            for geom in g.foot_geoms[side]
        )

    def _clearance(self, data, side):
        g = self.geometry
        if not g.rough:
            return self._sole_z(data, side) - data.geom_xpos[g.floor, 2]
        points = np.concatenate([
            g.foot_mesh[geom] @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            for geom in g.foot_geoms[side]
        ])
        return np.min(points[:, 2] - g.ground_heights(self.model, points[:, :2]))

    def __call__(self, world, pre_pos, record):
        d, m, g = world.data, self.model, self.geometry
        k = self.substep
        rows = self.rows
        rows["substep_com"][k] = d.subtree_com[g.torso]
        rows["substep_quat"][k] = d.xquat[g.torso]
        for side, site in enumerate(g.sites):
            mujoco.mj_jacSite(m, d, self.jac, None, site)
            rows["foot_site_speed"][k, side] = np.linalg.norm(self.jac @ self.pre_vel)
            rows["clearance"][k, side] = self._clearance(d, side)

        load = np.zeros(2)
        normal = np.zeros(2)
        weighted_speed = np.zeros(2)
        speed_weight = np.zeros(2)
        forbidden = 0.
        self_pen = 0.
        for index, contact in enumerate(d.contact):
            if contact.efc_address < 0:
                continue
            first, second = contact.geom
            if first in g.surfaces:
                other, sign = second, 1.
            elif second in g.surfaces:
                other, sign = first, -1.
            else:
                self_pen = min(self_pen, contact.dist)
                continue
            mujoco.mj_contactForce(m, d, index, self.force)
            frame = contact.frame.reshape(3, 3)
            vertical = sign * (self.force[:3] @ frame[:, 2])
            side = int(self.side[other])
            if side < 0:
                forbidden += max(0., vertical)
                continue
            load[side] += vertical
            normal[side] += max(0., self.force[0])
            weight = max(0., vertical)
            if weight > 0.:
                mujoco.mj_jac(m, d, self.jac, None, contact.pos, g.feet[side])
                velocity = self.jac @ self.pre_vel
                n = frame[0]
                tangent = velocity - (velocity @ n) * n
                weighted_speed[side] += weight * np.linalg.norm(tangent)
                speed_weight[side] += weight

        rows["foot_load"][k] = load
        rows["foot_normal"][k] = normal
        rows["slip_speed"][k] = np.divide(
            weighted_speed, speed_weight, out=np.zeros(2), where=speed_weight > 0
        )
        rows["forbidden"][k] = forbidden
        rows["self_pen"][k] = self_pen
        q = np.stack((pre_pos[self.address], d.qpos[self.address]))
        rows["rom_excess"][k] = max(0., (self.lo - q).max(), (q - self.hi).max())
        power = record["power"]
        rows["leg_gain"][k] = power["leg_guard_gain"]
        rows["pack_gain"][k] = power["pack_guard_gain"]
        self.pre_vel[:] = d.qvel
        self.substep += 1

    def boundary(self, world):
        # mj_step leaves position caches at the solve input. Project the final
        # boundary into separate scratch data without touching integration.
        g, d = self.geometry, world.data
        pose = g.scratch
        pose.qpos[:] = d.qpos
        mujoco.mj_kinematics(self.model, pose)
        mujoco.mj_comPos(self.model, pose)
        return {
            "qpos": d.qpos,
            "qvel": d.qvel,
            "torso_com": pose.subtree_com[g.torso].copy(),
            "torso_rot": pose.xmat[g.torso].reshape(3, 3).copy(),
            "foot_pos": pose.site_xpos[g.sites],
            "sole_height": [self._sole_z(pose, side) for side in range(2)],
            "thermal": world.drive.thermal,
            "hot": world.hot,
        }


def _worker(channel, cases):
    try:
        readers = {}
        worlds = []
        invalid = np.zeros(len(cases), dtype=bool)
        solves = [{name: np.zeros(shape, dtype=np.float32) for name, shape in _SOLVE_SHAPES.items()}
                  for _ in cases]
        for i, (mass, hot, scene) in enumerate(cases):
            key = mass, scene
            if key not in readers:
                model = load_model(mass) if scene == "flat" else load_terrain_model(mass, scene)
                world = NativeWorld(mass, hot, model)
                readers[key] = _SolveReader(world)
            else:
                world = NativeWorld(mass, hot, readers[key].model)
            reader = readers[key]
            reader.clear(world.data, solves[i])
            worlds.append((world, reader))

        while True:
            operation, payload = channel.recv()
            if operation == "close":
                return
            if operation == "snapshot":
                if invalid.any():
                    # An official drive failure may leave an incomplete
                    # substep. Reset those worlds before saving a checkpoint.
                    channel.send(("error", "Reset invalid worlds before checkpointing"))
                else:
                    channel.send(("ok", [world.snapshot() for world, _ in worlds]))
                continue
            if operation == "reset":
                for idx, pos, vel, hot in payload:
                    world, reader = worlds[idx]
                    world.reset(pos, vel, hot)
                    invalid[idx] = False
                    reader.clear(world.data, solves[idx])
            elif operation == "restore":
                for idx, state in payload:
                    world, reader = worlds[idx]
                    if invalid[idx]:
                        world.drive = make_drive(world.mass, world.model, state["hot"])
                    world.restore(state)
                    invalid[idx] = False
                    reader.clear(world.data, solves[idx])
            elif operation == "advance":
                for idx, ((world, reader), targets) in enumerate(zip(worlds, payload, strict=True)):
                    if invalid[idx]:
                        continue
                    reader.clear(world.data, solves[idx])
                    try:
                        world.step(targets, reader)
                        invalid[idx] = not all(np.isfinite(value).all()
                                               for value in (world.data.qpos, world.data.qvel))
                    except (ValueError, FloatingPointError, RuntimeError, AssertionError):
                        invalid[idx] = True
            elif operation != "read":
                raise ValueError(f"Unknown native physics operation {operation!r}")

            rows = []
            for idx, (world, reader) in enumerate(worlds):
                rows.append({
                    **reader.boundary(world), **solves[idx], "invalid": invalid[idx],
                    "overflow": np.int32(0), "substep_overflow": np.zeros(SUBSTEPS, dtype=np.int32),
                })
            channel.send(("ok", {name: np.stack([row[name] for row in rows]) for name in rows[0]}))
    except (EOFError, BrokenPipeError):
        return
    except Exception as exc:
        channel.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        channel.close()


class CassieCPUWorld:
    """Official native plant and drive with Torch tensors at each policy boundary."""

    backend = "cassie_cpu"

    def __init__(self, num_envs=128, device="cuda:0", workers=8):
        import torch

        if workers < 1:
            raise ValueError("Use at least one native physics worker")
        self.cases = _cases(num_envs)
        self.num_envs = num_envs
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.scene_sha = digest(Path(__file__).with_name("terrain.py"))
        light, heavy = (load_model(mass) for mass in ("light", "heavy"))
        self.spec = spec_for("light", light)
        heavy_mass = float(heavy.body_subtreemass[heavy.body("torso").id])
        self.masses = torch.tensor([self.spec.mass, heavy_mass], device=self.device,
                                   dtype=torch.float32).repeat_interleave(num_envs // 2)
        worker_count = min(workers, num_envs)
        self.groups = [np.arange(i, num_envs, worker_count) for i in range(worker_count)]
        self.processes = []
        self.channels = []
        self._fields = ()
        context = mp.get_context("spawn")
        try:
            for indices in self.groups:
                parent, child = context.Pipe()
                process = context.Process(target=_worker, daemon=True,
                                          args=(child, [self.cases[j] for j in indices]))
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.processes.append(process)
                self.channels.append(parent)
            self._receive("read", [None] * worker_count)
        except BaseException:
            self.close()
            raise

    def _call(self, operation, payloads):
        if not self.channels:
            raise RuntimeError("Native physics workers are closed")
        try:
            for channel, payload in zip(self.channels, payloads, strict=True):
                channel.send((operation, payload))
            results = [channel.recv() for channel in self.channels]
        except (OSError, EOFError) as exc:
            raise RuntimeError(f"Native physics worker exited during {operation}") from exc
        for status, result in results:
            if status != "ok":
                raise RuntimeError(f"Native physics worker failed during {operation}: {result}")
        return [result for _, result in results]

    def _receive(self, operation, payloads):
        import torch

        output = self._call(operation, payloads)
        self._fields = tuple(output[0])
        for name in self._fields:
            example = output[0][name]
            dtype = np.float32 if example.dtype.kind == "f" else example.dtype
            combined = np.empty((self.num_envs, *example.shape[1:]), dtype=dtype)
            for indices, worker in zip(self.groups, output, strict=True):
                combined[indices] = worker[name]
            setattr(self, name, torch.as_tensor(combined, device=self.device))

    def _numpy(self, value, shape, name):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        if array.shape != shape:
            raise ValueError(f"Expected {name} of shape {shape}, got {array.shape}")
        return array

    def advance(self, targets):
        values = self._numpy(targets, (self.num_envs, len(self.spec.names)), "position targets")
        self._receive("advance", [values[idx] for idx in self.groups])

    def reset(self, selected, qpos=None, qvel=None, hot=None):
        mask = self._numpy(selected, (self.num_envs,), "reset mask")
        if mask.dtype != np.bool_:
            raise ValueError("Reset requires a boolean world mask")
        if not mask.any():
            return
        pos = None if qpos is None else self._numpy(qpos, (self.num_envs, 27), "qpos")
        vel = None if qvel is None else self._numpy(qvel, (self.num_envs, 26), "qvel")
        heat = None if hot is None else self._numpy(hot, (self.num_envs,), "hot")
        if ((pos is not None and not np.isfinite(pos[mask]).all())
                or (vel is not None and not np.isfinite(vel[mask]).all())):
            raise ValueError("Selected reset positions and velocities must be finite")
        self._receive("reset", [
            [(local, None if pos is None else pos[idx], None if vel is None else vel[idx],
              None if heat is None else bool(heat[idx]))
             for local, idx in enumerate(group) if mask[idx]]
            for group in self.groups
        ])

    def restore_selected(self, indices, snapshots=None):
        """Restore raw native integration and drive state into selected worlds."""
        if snapshots is None:
            if not isinstance(indices, Mapping):
                raise TypeError("Supply a snapshot mapping or parallel index and snapshot sequences")
            rows = dict(indices)
        else:
            if hasattr(indices, "detach"):
                indices = indices.detach().cpu().tolist()
            rows = dict(zip(indices, snapshots, strict=True))
        if not rows:
            return
        for idx, state in rows.items():
            if not isinstance(idx, (int, np.integer)) or not 0 <= idx < self.num_envs:
                raise IndexError(f"Unknown native world {idx}")
            if state["mass"] != self.cases[idx][0]:
                raise ValueError(f"Cannot change the mass of world {idx}")
        self._receive("restore", [
            [(local, rows[idx]) for local, idx in enumerate(group) if idx in rows]
            for group in self.groups
        ])

    def snapshot(self):
        outputs = self._call("snapshot", [None] * len(self.groups))
        worlds = [None] * self.num_envs
        for indices, group in zip(self.groups, outputs, strict=True):
            for idx, snapshot in zip(indices, group, strict=True):
                worlds[idx] = snapshot
        return {
            "backend": self.backend,
            "cases": self.cases,
            "scene_sha": self.scene_sha,
            "robot_sha": XML_SHA.copy(),
            "worlds": worlds,
            "last_solve": {name: getattr(self, name).clone() for name in self._fields},
        }

    def restore(self, state):
        if (state["backend"] != self.backend or tuple(state["cases"]) != self.cases
                or state["scene_sha"] != self.scene_sha or state["robot_sha"] != XML_SHA
                or state["last_solve"].keys() != set(self._fields)):
            raise ValueError("Checkpoint belongs to another native plant or terrain layout")
        self.restore_selected(range(self.num_envs), state["worlds"])
        for name, value in state["last_solve"].items():
            setattr(self, name, value.to(self.device).clone())

    def close(self):
        for channel in self.channels:
            try:
                channel.send(("close", None))
            except (OSError, EOFError):
                pass
            finally:
                channel.close()
        for process in self.processes:
            process.join(timeout=.5)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
        self.channels.clear()
        self.processes.clear()
