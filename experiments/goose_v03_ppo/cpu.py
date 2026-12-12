"""Parallel official CPU worlds for PPO and GPU-engine cross-checks."""

import multiprocessing as mp

import mujoco
import numpy as np

from .plant import NativeWorld, PHYSICS_DT, SUBSTEPS


def read_state(world, force=None):
    d, m = world.data, world.model
    torso = m.body("torso").id
    feet = [m.site(f"{side}_foot_center").id for side in ("left", "right")]
    if force is None:
        force = np.zeros(2)
    return d.qpos.copy(), d.qvel.copy(), d.subtree_com[torso].copy(), d.site_xpos[feet].copy(), (
        world.drive.thermal.copy()), force.copy(), d.xmat[torso].reshape(3, 3).copy()


def worker(channel, cases, measure_support=False, measure_impact=False, measure_exact=False):
    models = {}
    worlds = []
    surfaces = []
    for mass, hot, *scene in cases:
        terrain = scene[0] if scene else "flat"
        key = mass, terrain
        if key not in models:
            if terrain == "flat":
                models[key] = NativeWorld(mass, hot).model
            else:
                from .terrain import load_terrain_model
                models[key] = load_terrain_model(mass, terrain)
        world = NativeWorld(mass, hot, models[key])
        worlds.append(world)
        if terrain == "flat":
            surfaces.append({world.model.geom("ground").id})
        else:
            from .terrain import surface_geom_ids
            surfaces.append(surface_geom_ids(world.model))
    if measure_exact:
        from .gait_exact_sensor import ExactContactSensor

        sensors = [ExactContactSensor(world, clearance_only_when_unloaded=True) for world in worlds]
    site_ids = [worlds[0].model.body(f"{side}_ankle_roll").id for side in ("left", "right")]
    foot_sites = [worlds[0].model.site(f"{side}_foot_center").id for side in ("left", "right")]
    torso = worlds[0].model.body("torso").id
    force = np.zeros(6)
    invalid = np.zeros(len(worlds), dtype=bool)
    speed_limit = np.zeros((len(worlds), 18))
    last_error = None
    while True:
        try:
            operation, payload = channel.recv()
        except EOFError:
            return
        if operation == "close":
            return
        try:
            if operation == "snapshot":
                channel.send(("ok", [world.snapshot() for world in worlds]))
                continue
            if operation == "restore":
                for world, state in zip(worlds, payload, strict=True):
                    world.restore(state)
                invalid.fill(False)
            if operation == "restore_selected":
                for idx, state in payload:
                    worlds[idx].restore(state)
                    invalid[idx] = False
            if operation == "reset":
                selected, qp, qv, hot = payload
                for idx in np.flatnonzero(selected):
                    worlds[idx].reset(None if qp is None else qp[idx], None if qv is None else qv[idx],
                                      None if hot is None else hot[idx])
                    invalid[idx] = False
            loads = np.zeros((len(worlds), 2), dtype=np.float32)
            geometry = np.zeros((len(worlds), 8), dtype=np.float32)
            geometry[:, 4] = 1.  # minimum world-up cosine of either shoe
            impact = np.zeros((len(worlds), 2, 2), dtype=np.float64) if measure_impact else None
            if measure_exact:
                exact_contact = np.zeros((len(worlds), SUBSTEPS, 2, 7), dtype=np.float32)
                clearance_valid = np.zeros((len(worlds), SUBSTEPS, 2), dtype=bool)
            if operation in ("advance", "advance_with_force"):
                targets, forces = payload if operation == "advance_with_force" else (payload, None)
                for idx, world in enumerate(worlds):
                    if invalid[idx]:
                        continue
                    lo, hi = world.spec.hard_ranges.T
                    peak = np.zeros(1)
                    detail = geometry[idx]
                    detail[:4] = np.inf
                    m = world.model

                    def track(w, pre, record):
                        post = w.data.qpos[w.spec.qpos_adr]
                        peak[0] = max(peak[0], (lo - post).max(), (post - hi).max())
                        speed_limit[idx] = record["available_peak"]
                        if measure_exact:
                            sensors[idx](w, pre, record)
                        if not (measure_support or measure_impact):
                            return
                        if measure_support:
                            q = pre[w.spec.qpos_adr]
                            peak[0] = max(peak[0], (lo - q).max(), (q - hi).max())
                        d = w.data
                        pad_force = np.zeros((2, 2))
                        forbidden = 0.
                        if measure_impact:
                            shoe_force = np.zeros(2)
                        for j, contact in enumerate(d.contact):
                            first, second = contact.geom
                            if first in surfaces[idx]:
                                other, sign = second, 1.
                            elif second in surfaces[idx]:
                                other, sign = first, -1.
                            else:
                                if measure_support:
                                    detail[7] = min(detail[7], contact.dist)
                                continue
                            mujoco.mj_contactForce(m, d, j, force)
                            fz = sign * (contact.frame.reshape(3, 3).T @ force[:3])[2]
                            body = m.geom_bodyid[other]
                            if body not in site_ids:
                                forbidden += max(fz, 0.)
                                continue
                            f = site_ids.index(body)
                            if measure_impact:
                                shoe_force[f] += fz
                            if not measure_support:
                                continue
                            local_x = (contact.pos - d.site_xpos[foot_sites[f]]) @ d.xmat[body].reshape(3, 3)[:, 0]
                            label = m.geom(other).name
                            front = "forefoot" in label or ("heel" not in label and local_x >= 0.)
                            pad_force[f, int(front)] += fz
                        if measure_support:
                            detail[:4] = np.minimum(detail[:4], pad_force.ravel())
                            detail[4] = min(detail[4], d.xmat[site_ids, 8].min())
                            detail[5] = peak[0]
                            detail[6] = max(detail[6], forbidden)
                        if measure_impact:
                            vertical = shoe_force.clip(min=0.)
                            impact[idx, :, 0] = np.maximum(impact[idx, :, 0], vertical)
                            impact[idx, :, 1] += vertical * PHYSICS_DT

                    try:
                        wrench = None
                        if forces is not None and forces[idx].any():
                            wrench = np.zeros_like(world.data.xfrc_applied)
                            wrench[torso, :3] = forces[idx]
                        if measure_exact:
                            sensors[idx].begin(world)
                        world.step(targets[idx], track, wrench=wrench)
                        if measure_exact:
                            for slot, sample in enumerate(sensors[idx].solves):
                                exact_contact[idx, slot] = np.column_stack((
                                    sample.normal_force_n, sample.vertical_force_n,
                                    np.where(sample.clearance_measured, sample.clearance_m, 0.),
                                    sample.foot_site_m, sample.tangential_speed_m_s,
                                ))
                                clearance_valid[idx, slot] = sample.clearance_measured
                        invalid[idx] = peak[0] > .035 or not all(np.isfinite(v).all() for v in (
                            world.data.qpos, world.data.qvel))
                    except (ValueError, FloatingPointError, RuntimeError, AssertionError) as exc:
                        invalid[idx] = True
                        if measure_support and not np.isfinite(detail[:4]).all():
                            detail[:4] = 0.
                        last_error = f"{type(exc).__name__}: {exc}"
                        continue
                    m, d = world.model, world.data
                    for j, contact in enumerate(d.contact):
                        first, second = contact.geom
                        if first in surfaces[idx]:
                            other = second
                        elif second in surfaces[idx]:
                            other = first
                        else:
                            continue
                        body = m.geom_bodyid[other]
                        if body in site_ids:
                            mujoco.mj_contactForce(m, d, j, force)
                            loads[idx, site_ids.index(body)] += max(0., force[0])
            pieces = [read_state(world, load) for world, load in zip(worlds, loads, strict=True)]
            result = ([np.stack(column) for column in zip(*pieces, strict=True)],
                      invalid, speed_limit, last_error, geometry if measure_support else None)
            if measure_exact:
                result = (*result, impact, exact_contact, clearance_valid)
            elif measure_impact:
                result = (*result, impact)
            channel.send(("ok", result))
        except Exception as exc:
            channel.send(("error", f"{type(exc).__name__}: {exc}"))


class CPUVectorWorld:
    """Official physics and actuation in child processes, with a Torch optimizer."""

    fields = ("qpos", "qvel", "torso_com", "foot_pos", "thermal", "foot_force",
              "torso_rot", "invalid", "available")

    impact_fields = ("foot_impact_peak_n", "foot_impact_impulse_n_s")

    exact_fields = ("exact_contact", "exact_clearance_valid")

    def __init__(self, num_envs, device, cases, workers=8, measure_support=False,
                 measure_impact=False, measure_exact=False):
        import torch

        self.device = torch.device(device)
        self.num_envs = num_envs
        self.cases = cases
        self.measure_support = measure_support
        self.measure_impact = measure_impact
        self.measure_exact = measure_exact
        self.scene_sha = None
        if any(len(case) == 3 for case in cases):
            from . import terrain
            from .plant import digest
            self.scene_sha = digest(terrain.__file__)
        self.spec = NativeWorld("light").spec
        self.groups = np.array_split(np.arange(num_envs), min(workers, num_envs))
        self.processes = []
        self.channels = []
        self.beginning_state = None
        context = mp.get_context("spawn")
        try:
            for ids in self.groups:
                parent, child = context.Pipe()
                process = context.Process(target=worker,
                                          args=(child, [cases[i] for i in ids], measure_support, measure_impact, measure_exact),
                                          daemon=True)
                process.start()
                child.close()
                self.channels.append(parent)
                self.processes.append(process)
            self._receive("read", [None] * len(self.groups))
        except BaseException:
            self.close()
            raise

    def _call(self, operation, values):
        for channel, payload in zip(self.channels, values, strict=True):
            channel.send((operation, payload))
        results = [channel.recv() for channel in self.channels]
        for status, message in results:
            if status != "ok":
                raise RuntimeError(f"CPU physics process: {message}")
        return [result for _, result in results]

    def _receive(self, operation, values):
        import torch

        result = self._call(operation, values)
        fields = ("qpos", "qvel", "torso_com", "foot_pos", "thermal", "foot_force", "torso_rot")
        for name, columns in zip(fields, zip(*(row[0] for row in result), strict=True), strict=True):
            setattr(self, name, torch.as_tensor(np.concatenate(columns), dtype=torch.float32, device=self.device))
        self.invalid = torch.as_tensor(np.concatenate([row[1] for row in result]), device=self.device)
        self.available = torch.as_tensor(np.concatenate([row[2] for row in result]),
                                         dtype=torch.float32, device=self.device)
        self.last_error = next((row[3] for row in result if row[3] is not None), None)
        if self.measure_support:
            self.support_metrics = torch.as_tensor(np.concatenate([row[4] for row in result]),
                                                   dtype=torch.float32, device=self.device)
        if self.measure_impact:
            impact = torch.as_tensor(np.concatenate([row[5] for row in result]),
                                     dtype=torch.float32, device=self.device)
            for index, field in enumerate(self.impact_fields):
                setattr(self, field, impact[:, :, index].contiguous())
        if self.measure_exact:
            self.exact_contact = torch.as_tensor(np.concatenate([row[6] for row in result]), device=self.device)
            self.exact_clearance_valid = torch.as_tensor(np.concatenate([row[7] for row in result]),
                                                         device=self.device)

    def advance(self, targets, forces=None):
        targets = targets.detach().cpu().numpy()
        if forces is None:
            self._receive("advance", [targets[idx] for idx in self.groups])
        else:
            values = forces.detach().cpu().numpy()
            if values.shape != (self.num_envs, 3) or not np.isfinite(values).all():
                raise ValueError("Expected one finite linear force vector per world")
            self._receive("advance_with_force", [(targets[idx], values[idx]) for idx in self.groups])

    def reset(self, mask, qpos=None, qvel=None, hot=None):
        selected = mask.detach().cpu().numpy()
        if not selected.any():
            return
        pos = qpos.detach().cpu().numpy() if qpos is not None else None
        vel = qvel.detach().cpu().numpy() if qvel is not None else None
        heat = hot.detach().cpu().numpy() if hot is not None else None
        self._receive("reset", [(selected[idx], None if pos is None else pos[idx],
                                 None if vel is None else vel[idx],
                                 None if heat is None else heat[idx]) for idx in self.groups])

    def restore_selected(self, rows):
        """Restore only the requested worlds and preserve other solve-time observations."""
        if not rows:
            return
        if any(not 0 <= index < self.num_envs for index in rows):
            raise IndexError("Selected native restore index is out of range")
        groups = [[(local, rows[int(index)]) for local, index in enumerate(indices) if int(index) in rows]
                  for indices in self.groups]
        selected = np.zeros(self.num_envs, dtype=bool)
        selected[list(rows)] = True
        self._preserving_receive("restore_selected", groups, selected)

    def _preserving_receive(self, operation, values, selected):
        import torch

        keep = ~torch.as_tensor(selected, device=self.device)
        fields = self.readback_fields()
        previous = {name: getattr(self, name) for name in fields}
        self._receive(operation, values)
        for name in fields:
            current = getattr(self, name)
            current[keep] = previous[name][keep]

    def readback_fields(self):
        fields = self.fields + (("support_metrics",) if self.measure_support else ())
        if self.measure_impact:
            fields += self.impact_fields
        if self.measure_exact:
            fields += self.exact_fields
        return fields

    def snapshot(self):
        worlds = self._call("snapshot", [None] * len(self.groups))
        fields = self.readback_fields()
        return {"backend": "cpu", "cases": self.cases, "worlds": sum(worlds, []),
                "last_solve": {field: getattr(self, field).clone() for field in fields},
                "scene_sha": self.scene_sha}

    def restore(self, state):
        if state["backend"] != "cpu" or state["cases"] != self.cases or state.get("scene_sha") != self.scene_sha:
            raise ValueError("CPU training checkpoint has a different world layout")
        expected_impact = self.impact_fields if self.measure_impact else ()
        saved_impact = tuple(field for field in self.impact_fields if field in state.get("last_solve", {}))
        expected_exact = self.exact_fields if self.measure_exact else ()
        saved_exact = tuple(field for field in self.exact_fields if field in state.get("last_solve", {}))
        if saved_impact != expected_impact or saved_exact != expected_exact:
            raise ValueError("CPU training checkpoint has a different contact telemetry layout")
        self._receive("restore", [[state["worlds"][j] for j in group] for group in self.groups])
        for name, value in state.get("last_solve", {}).items():
            setattr(self, name, value.to(self.device))

    def close(self):
        for channel in self.channels:
            try:
                channel.send(("close", None))
                channel.close()
            except (OSError, EOFError):
                pass
        for process in self.processes:
            process.join(timeout=.5)
            if process.is_alive():
                process.terminate()
                process.join()
