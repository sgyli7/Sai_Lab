"""Four original-drive fall fixtures and a bounded CPU recovery teacher.

Run as python -m experiments.goose_v03_ppo.standup --out DIRECTORY.
The initial tilt is applied only when building a fixture. Every recovery begins
from its settled plant snapshot, including thermal and transport state.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import mujoco
import numpy as np

DIRECTIONS = {"front": (2, 1), "back": (2, -1), "left": (1, -1), "right": (1, 1)}
DT = 0.005
PER_ROUTE_LIMIT = 2048
# Each row samples native solved forces and the geometry of that same solve.
COLUMNS = (
    "time",
    "head_N",
    "bill_N",
    "other_N",
    "left_N",
    "right_N",
    "torso_com_z",
    "torso_up",
    "left_up",
    "right_up",
    "root_speed",
    "angular_speed",
    "left_x",
    "left_y",
    "right_x",
    "right_y",
)


class ContactTrace:
    def __init__(self, world):
        m = world.model
        self.floor = m.geom("ground").id
        self.torso = m.body("torso").id
        self.feet = [m.body(s + "_ankle_roll").id for s in ("left", "right")]
        self.centers = [m.site(s + "_foot_center").id for s in ("left", "right")]
        self.role = np.full(m.ngeom, 2)
        for g in range(m.ngeom):
            label = m.geom(g).name or ""
            if "bill" in label or "beak" in label:
                self.role[g] = 1
            elif "head" in label:
                self.role[g] = 0
            elif m.geom_bodyid[g] in self.feet:
                self.role[g] = 3 + self.feet.index(m.geom_bodyid[g])
        self.rows = []
        self.buf = np.zeros(6)

    def __call__(self, world, pre_qpos, record):
        m, d = world.model, world.data
        load = np.zeros(5)
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(c.geom1), int(c.geom2)
            if a != self.floor and b != self.floor:
                continue
            mujoco.mj_contactForce(m, d, i, self.buf)
            vertical = self.buf[:3] @ c.frame.reshape(3, 3)[:, 2]
            load[self.role[b if a == self.floor else a]] += max(
                0.0, vertical if a == self.floor else -vertical
            )
        self.rows.append(
            (
                float(d.time),
                *load,
                d.xipos[self.torso, 2],
                d.xmat[self.torso, 8],
                *(d.xmat[b, 8] for b in self.feet),
                np.linalg.norm(d.qvel[:3]),
                np.linalg.norm(d.qvel[3:6]),
                *d.site_xpos[self.centers[0], :2],
                *d.site_xpos[self.centers[1], :2],
            )
        )


def fall_fixture(world, direction):
    axis, sign = DIRECTIONS[direction]
    world.reset()
    stand = np.asarray(world.spec.stand)
    targets = stand[world.spec.qpos_adr] if stand.size != 18 else stand
    q = world.data.qpos.copy()
    half = math.radians(80) / 2
    q[3:7] = 0
    q[3] = math.cos(half)
    q[3 + axis] = sign * math.sin(half)
    # Translate only the initial fixture so the lowest collidable surface starts
    # just above the floor, even when rotating around a low free-joint origin.
    m = world.model
    tmp = mujoco.MjData(m)
    tmp.qpos[:] = q
    mujoco.mj_forward(m, tmp)
    floor = m.geom("ground").id
    gaps = [
        mujoco.mj_geomDistance(m, tmp, floor, g, 5.0, None)
        for g in range(m.ngeom)
        if g != floor
        and (
            (m.geom_contype[g] & m.geom_conaffinity[floor])
            or (m.geom_conaffinity[g] & m.geom_contype[floor])
        )
    ]
    q[2] += 0.010 - min(gaps)
    world.reset(qpos=q, qvel=np.zeros(m.nv))
    trace = ContactTrace(world)
    for _ in range(300):
        world.step(targets, observer=trace)
        if len(trace.rows) < 100:
            continue
        a = np.asarray(trace.rows[-50:])
        if np.all(
            (a[:, 10] < 0.035)
            & (a[:, 11] < 0.18)
            & (a[:, 1:6].sum(axis=1) > 5.0)
            & (a[:, 7] < 0.65)
        ):
            return world.snapshot(), trace, targets.copy()
    return None, trace, targets.copy()


def protected(rows):
    """First sustained active leverage proxy. Hysteresis ignores brief impact."""
    baseline = rows[0][6]
    unloaded = low = high = 0
    for i, row in enumerate(rows):
        force = row[1] + row[2]
        low = low + 1 if force < 2.0 else 0
        if low >= 10:
            unloaded = True
        high = high + 1 if force >= 5.0 else 0
        if high >= 10 and row[6] - baseline > 0.010:
            return (
                i,
                "head_bill_reloaded_during_rise"
                if unloaded
                else "torso_rose_before_head_bill_unload",
            )
    return None


def pose(base, side, amount, tuck, roll):
    q = base.copy()
    for leg, mirror, offset in (("right", 1, 6), ("left", -1, 12)):
        k = amount * (1.0 if leg == side else tuck)
        q[offset + 1] += roll
        q[offset + 2 : offset + 5] += mirror * np.array([-0.57 * k, k, -0.43 * k])
    return q


@lru_cache(maxsize=4)
def fold_reference(mass, hot):
    from .plant import OUTPUT, XML_SHA

    name = f"{mass}_{'hot' if hot else 'cold'}"
    root = OUTPUT / "squat_teacher"
    receipt = json.loads((root / (name + ".json")).read_text())
    if not receipt["pass"] or receipt["official_xml_sha256"] != XML_SHA[mass]:
        raise ValueError("The matched original-drive squat teacher has not passed")
    with np.load(root / (name + ".npz"), allow_pickle=False) as data:
        phase = data["phase"]
        return data["targets"][np.abs(phase - 4.1).argmin()].copy(), data["targets"][
            phase >= 6.6 - 1.0e-9
        ].copy()


def candidate(world, snap, base, direction, route, index):
    world.restore(snap)
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [1373, list(DIRECTIONS).index(direction), int(route == "via_side"), index]
        )
    )
    trace = ContactTrace(world)
    dt_ctrl = 0.02
    start_t = world.data.time
    limits = np.asarray(world.spec.command_ranges)
    if limits.shape != (18, 2):
        raise ValueError("standup expects ordered 18 by 2 command limits")
    side = (
        "left"
        if direction == "left"
        else "right"
        if direction == "right"
        else rng.choice(["left", "right"])
    )
    if route == "via_side":
        side = "left"
    roll = (1 if side == "left" else -1) * rng.uniform(0.06, 0.23)
    tuck = rng.uniform(1.0, 1.85)
    low = pose(base, side, rng.uniform(0.60, 1.10), 1.0, 0.0)
    rise = None
    if index >= 512:
        low, rise = fold_reference(world.mass, world.hot)
    tucked = pose(base, side, tuck, rng.uniform(0.12, 0.55), roll)
    planted = pose(base, side, tuck * 0.76, rng.uniform(0.55, 0.9), -0.35 * roll)
    # A fallen torso needs a broad hip sweep to put a foot below its COM.
    # A crouch with hips constrained to half knee flexion only works upright.
    if index >= 64:
        for stage in (tucked, planted):
            cross = rng.uniform(-0.4, 1.0)
            for offset, mirror in ((6, 1), (12, -1)):
                stage[offset] = rng.uniform(*limits[offset])
                stage[offset + 1] = rng.uniform(*limits[offset + 1])
                stage[offset + 2] = mirror * rng.uniform(-2.5, 0.95)
                stage[offset + 4] = mirror * np.clip(
                    -stage[offset + 2] * mirror - stage[offset + 3] * mirror + cross,
                    -0.91,
                    0.61,
                )
                stage[offset + 5] = rng.uniform(*limits[offset + 5])
    shield = base.copy()
    # Choose neck directions from the native vertical clearance Jacobian.
    # The independent load/rise check still judges the resulting physical motion.
    m, d = world.model, world.data
    jac = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jac, None, m.site("beak_tip").id)
    gradient = jac[2, world.spec.qvel_adr[:5]]
    shield[:5] += (
        rng.uniform(0.30, 0.75) * gradient / max(0.05, np.max(np.abs(gradient)))
    )
    for target in (tucked, planted):
        target[:5] = shield[:5]
    stages = [("unload", shield, rng.uniform(0.16, 0.38))]
    if route == "via_side":
        roll_pose = pose(shield, side, 0.75 * tuck, 0.15, 1.5 * roll)
        if index >= 64:
            # Sweep the upper limb of the leg pair across the ventral face
            # while retracting the intended dependent leg.
            roll_pose[6:12] = tucked[6:12]
            roll_pose[12:18] = planted[12:18]
        stages.append(("roll_to_common_left_side", roll_pose, rng.uniform(0.30, 0.65)))
    stages += [
        ("tuck_and_roll", tucked, rng.uniform(0.30, 0.75)),
        ("plant", planted, rng.uniform(0.3, 0.65)),
        ("flat_low_squat", low, rng.uniform(0.4, 0.9)),
        ("stand", base, 2.7),
    ]
    if rise is not None:
        stages[-1:] = [
            ("replay_fenced_rise", rise[-1], len(rise) * dt_ctrl),
            ("stand", base, 2.4),
        ]
    start = d.qpos[world.spec.qpos_adr].copy()
    squat = False
    stable = 0
    side_attained = False
    first_failure = None
    stand_height = None
    for phase, target, duration in stages:
        last = np.clip(target, limits[:, 0], limits[:, 1])
        n = max(1, math.ceil(duration / dt_ctrl))
        for j in range(n):
            blend = min(1.0, 2.0 * (j + 1) / n)
            blend = blend * blend * (3.0 - 2.0 * blend)
            cmd = (
                rise[min(j, len(rise) - 1)]
                if phase == "replay_fenced_rise"
                else start + blend * (last - start)
            )
            world.step(np.clip(cmd, limits[:, 0], limits[:, 1]), observer=trace)
            for row in trace.rows[-4:]:
                up, lf, rf = row[7], row[4], row[5]
                flat = min(row[8:10]) > math.cos(math.radians(12))
                feet = min(lf, rf) > 2 and sum(row[1:4]) < 2.0
                if phase == "flat_low_squat":
                    knee = abs(d.qpos[world.spec.qpos_adr[9]]) + abs(
                        d.qpos[world.spec.qpos_adr[15]]
                    )
                    squat |= feet and flat and up > 0.92 and knee > 0.75
                    if rise is not None:
                        # The native low-squat witness admits 190–200 mm torso
                        # descent with both loaded, level soles.
                        depth = world.spec.stand[2] - d.qpos[2]
                        squat = bool(
                            0.190 <= depth <= 0.200
                            and feet
                            and min(row[8:10]) >= math.cos(math.radians(1))
                            and up > 0.97
                        )
                if phase == "stand":
                    valid = (
                        feet
                        and flat
                        and up > 0.96
                        and row[10] < 0.10
                        and row[11] < 0.30
                    )
                    valid &= (
                        np.max(np.abs(d.qpos[world.spec.qpos_adr[6:]] - base[6:]))
                        < 0.22
                    )
                    stable = stable + 1 if valid else 0
                    stand_height = row[6] if stable >= 400 else None
            if phase == "roll_to_common_left_side":
                # In left-side-down roll, body +Y points down.
                side_attained |= bool(
                    d.xmat[trace.torso, 7] < -0.65
                    and abs(d.xmat[trace.torso, 8]) < 0.65
                )
        start = last
        if bad := protected(trace.rows):
            first_failure = {"reason": bad[1], "substep": bad[0], "phase": phase}
            break
        if phase == "roll_to_common_left_side" and not side_attained:
            first_failure = {"reason": "common_left_side_not_reached", "phase": phase}
            break
        if phase == "flat_low_squat" and squat:
            # Reuse the independent static-fence geometry and force measurements.
            # Evaluate ten consecutive 20 ms commands wholly within the fence.
            from .teacher import FoldEvidence

            fence = FoldEvidence(world)

            def observe(w, q, r, fence=fence):
                trace(w, q, r)
                fence(w, q, r)

            for _ in range(10):
                world.step(last, observer=observe)
            f = np.asarray(fence.rows)
            squat = bool(
                np.all(
                    (f[:, 1] >= 0.190)
                    & (f[:, 1] <= 0.200)
                    & (f[:, 2] >= 0.190)
                    & (f[:, 2] <= 0.205)
                    & (f[:, 3] > 1.0)
                    & (f[:, 4] <= 1.0)
                    & (f[:, 5] >= 0.040)
                    & (f[:, 6] <= 0.001)
                    & (f[:, 7] == 0)
                    & (f[:, 8] <= 0.5)
                )
            )
        if phase == "flat_low_squat" and not squat:
            first_failure = {
                "reason": "flat_foot_low_squat_not_reached",
                "phase": phase,
            }
            break
    if first_failure is None and (stand_height is None or d.time - start_t > 10.0):
        first_failure = {
            "reason": "two_seconds_standing_within_ten_seconds_not_reached",
            "phase": "stand",
        }
    if first_failure is None:
        # Real one-foot swing/plant followed by quiet stance, with the original
        # actuator drive throughout. Verify swing unload and ground displacement.
        initial = np.array(trace.rows[-1][12:14])
        swing = pose(base, "left", 0.40, 0.0, -0.08)
        swing[14] += 0.2
        unloaded = 0
        lifted = False
        settled = 0
        moved = 0.0
        for phase, target, ticks in (("step", swing, 24), ("stop", base, 75)):
            for j in range(ticks):
                blend = min(1.0, (j + 1) / 8.0)
                world.step(
                    np.clip(
                        start + (target - start) * blend, limits[:, 0], limits[:, 1]
                    ),
                    observer=trace,
                )
                for row in trace.rows[-4:]:
                    if phase == "step":
                        unloaded = unloaded + 1 if row[4] < 1.0 and row[5] > 5.0 else 0
                        lifted |= unloaded >= 4
                    else:
                        settled = (
                            settled + 1
                            if min(row[4:6]) > 2.0
                            and sum(row[1:4]) < 2.0
                            and row[7] > 0.96
                            and row[10] < 0.10
                            and row[11] < 0.30
                            else 0
                        )
                        moved = np.linalg.norm(np.array(row[12:14]) - initial)
            start = target
        if bad := protected(trace.rows):
            first_failure = {"reason": bad[1], "substep": bad[0], "phase": "step_stop"}
        elif not (lifted and moved >= 0.015 and settled >= 100):
            first_failure = {
                "reason": "step_plant_stop_not_verified",
                "phase": "step_stop",
            }
    a = np.asarray(trace.rows)
    return {
        "route": route,
        "index": index,
        "passed": first_failure is None,
        "first_failure": first_failure,
        "squat": bool(squat),
        "stand_2s": stand_height is not None,
        "peak_torso_up": float(a[:, 7].max()),
        "peak_head_bill_N": float(a[:, 1:3].sum(axis=1).max()),
        "endpoint_torso_up": float(a[-1, 7]),
        "duration_s": float(d.time - start_t),
    }, a


def run_direction(world, direction, out, budget, start_index=0):
    if not (
        0 <= start_index <= PER_ROUTE_LIMIT
        and 0 <= budget <= PER_ROUTE_LIMIT - start_index
    ):
        raise ValueError("per-route budget must be 0..2048")
    out = Path(out) / direction
    out.mkdir(parents=True, exist_ok=True)
    snap, trace, base = fall_fixture(world, direction)
    a = np.asarray(trace.rows)
    np.savez_compressed(out / "natural_fall.npz", columns=COLUMNS, trace=a)
    summary = {
        "direction": direction,
        "mass": world.mass,
        "hot": world.hot,
        "settled": snap is not None,
        "first_index": start_index,
        "per_route_budget": budget,
        "columns": list(COLUMNS),
        "force_source": "native solved world vertical floor reaction, N",
        "release": "80 deg tilt, lowest collidable surface 10 mm above ground, stand target",
        "settle_window_s": 0.25,
        "mean_settled_head_bill_N": float(a[-50:, 1:3].sum(axis=1).mean()),
        "fall_final": dict(zip(COLUMNS, a[-1].tolist())),
        "routes": {},
    }
    if snap is not None:
        saved = {key: val for key, val in snap.items() if key != "integration"}
        np.savez_compressed(
            out / "settled_snapshot.npz",
            integration=snap["integration"],
            metadata=json.dumps(saved),
        )
        for route in ("direct", "via_side"):
            count = 0
            best = None
            best_trace = None
            with (
                (out / (route + ".jsonl")).open("w") as stream,
                zipfile.ZipFile(
                    out / (route + "_all_contact_traces.npz"),
                    "w",
                    compression=zipfile.ZIP_DEFLATED,
                    compresslevel=1,
                ) as traces,
            ):
                for index in range(start_index, start_index + budget):
                    row, trajectory = candidate(
                        world, snap, base, direction, route, index
                    )
                    buf = BytesIO()
                    np.save(buf, trajectory, allow_pickle=False)
                    traces.writestr(f"candidate_{index:04d}.npy", buf.getvalue())
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    count += 1
                    score = (
                        row["passed"],
                        row["stand_2s"],
                        row["squat"],
                        row["endpoint_torso_up"],
                    )
                    if best is None or score > best[0]:
                        best = (score, row)
                        best_trace = trajectory
                    if row["passed"]:
                        break
            if best is not None:
                np.savez_compressed(
                    out / (route + "_best.npz"), trace=best_trace, columns=COLUMNS
                )
            summary["routes"][route] = {
                "attempted": count,
                "best": best[1] if best else None,
            }
            if best and best[1]["passed"]:
                break
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    from .plant import NativeWorld

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--direction", choices=[*DIRECTIONS, "all"], default="all")
    parser.add_argument("--mass", choices=["light", "heavy"], default="light")
    parser.add_argument("--per-route", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()
    world = NativeWorld(mass=args.mass)
    for direction in DIRECTIONS if args.direction == "all" else [args.direction]:
        print(
            json.dumps(
                run_direction(
                    world, direction, args.out, args.per_route, args.start_index
                )
            ),
            flush=True,
        )
