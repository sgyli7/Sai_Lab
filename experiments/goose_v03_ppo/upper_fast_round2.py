"""Native upper-six diagnostic with an A5-only position command shaper."""

from argparse import ArgumentParser
from dataclasses import dataclass, asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from .evaluate import RawTrace, score_safety
from .plant import NativeWorld, OUTPUT, POLICY_DT, digest, write_json, write_npz
from .policy import ActionMap, observation, student_frame
from .qualification import CMD, CORNERS, Phase, UPPER, command, onnx_session, upper_score

SETTLE_S = 2.
PHASE = Phase("upper_six", 8., behavior="upper")
LOWER_ACTOR = OUTPUT / "stand_inward_0045/candidate.onnx"


@dataclass(frozen=True)
class Shaper:
    label: str
    fast: float
    guard: float = 0.025
    taper: float = .024
    damping: float = 0.
    offset: float = 0.

    def step(self, request, actual, rate, prior):
        if self.fast == 0.:
            return request
        # Use measured rotor position and last executed target to avoid
        # jumping above the protected slew while the mechanism still lags.
        away = min(-actual, -prior)
        blend = np.clip((away - self.guard) / self.taper, 0., 1.)
        blend *= blend * (3.-2.*blend)
        speed = .075 + (self.fast - .075) * blend
        if self.damping and (request - actual) * rate > 0:
            speed /= 1. + self.damping * abs(rate) * blend
        desired = min(request, self.offset)
        return prior + float(np.clip(desired - prior, -POLICY_DT*speed, POLICY_DT*speed))


VARIANTS = (
    Shaper("original_step", 0.),
    Shaper("slow_constant", .075),
    Shaper("q012_r025", .25, .012), Shaper("q012_r050", .50, .012),
    Shaper("q025_r025", .25, .025), Shaper("q025_r050", .50, .025),
    Shaper("q045_r025", .25, .045), Shaper("q045_r050", .50, .045),
    Shaper("q060_r050", .50, .060), Shaper("q040_r035_d2", .35, .040, .035, 2.),
    Shaper("q025_r065_d1", .65, .025, .035, 1.),
    Shaper("q045_r050_cap", .50, .045, .025, 0., -.075),
)


class ClosedChain:
    def __init__(self, world):
        model = world.model
        self.eq = model.equality("beak_distal_pin").id
        self.body = [model.eq_obj1id[self.eq], model.eq_obj2id[self.eq]]
        self.anchor = model.eq_data[self.eq, :6].reshape(2, 3)
        self.joint = model.joint("beak_hinge").id
        self.rotor = model.joint("beak_input_rotor").id
        self.rows = []

    def __call__(self, world, pre, record):
        model, d = world.model, world.data
        pin = d.xpos[self.body] + np.einsum("ijk,ik->ij", d.xmat[self.body].reshape(2,3,3), self.anchor)
        active = ((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == self.eq))
        passive = d.qpos[model.jnt_qposadr[self.joint]]
        rotor = d.qpos[model.jnt_qposadr[self.rotor]]
        lo, hi = model.jnt_range[self.joint]
        self.rows.append([record["time"], passive, max(lo-passive, passive-hi, 0.), rotor,
                          np.linalg.norm(pin[1]-pin[0]), np.linalg.norm(d.efc_force[active]),
                          d.qvel[model.jnt_dofadr[self.rotor]], record["actual_joint_torque"][5]])


def test(actor, model_path, shaper, mass, hot, destination=None):
    world = NativeWorld(mass, hot)
    s = world.spec
    limits = s.command_ranges
    lo, hi = torch.as_tensor(limits.T, dtype=torch.float32)
    mapping = ActionMap(lo, torch.as_tensor(s.neutral, dtype=torch.float32), hi)
    qadr = torch.from_numpy(s.qpos_adr).long()
    vadr = torch.from_numpy(s.qvel_adr).long()
    raw, chain = RawTrace(world), ClosedChain(world)
    previous = s.neutral.copy()
    history = None
    idle = command(Phase("stand", 2.), 0.)
    commands, requested = [], []

    def observe(world, pre, record):
        raw(world, pre, record)
        chain(world, pre, record)

    ticker = round((SETTLE_S + PHASE.duration) / POLICY_DT)
    for tick in range(ticker):
        t = tick * POLICY_DT - SETTLE_S
        qpos = torch.as_tensor(world.data.qpos.copy()[None], dtype=torch.float32)
        qvel = torch.as_tensor(world.data.qvel.copy()[None], dtype=torch.float32)
        frame = student_frame(qpos, qvel, mapping.encode(torch.as_tensor(previous[None], dtype=torch.float32)),
                              qadr, vadr, mapping.neutral)
        history = frame[:, None].repeat(1,4,1) if history is None else torch.cat((history[:,1:],frame[:,None]),1)
        inputs = observation(history, torch.from_numpy(idle.copy()[None]))
        target = actor.run(["targets"], {"obs": inputs.numpy()})[0][0].astype(np.float64)
        desired = command(PHASE, t) if t >= 0 else idle
        target[:6] = [float(desired[CMD[axis]]) for axis in UPPER]
        if t >= 0.:
            target[5] = shaper.step(target[5], float(world.data.qpos[s.qpos_adr[5]]),
                                    float(world.data.qvel[s.qvel_adr[5]]), previous[5])
        target = np.clip(target, limits[:, 0], limits[:, 1])
        world.step(target, observe)
        previous = target
        commands.append(target.copy())
        requested.append([float(desired[CMD[axis]]) for axis in UPPER])

    a = raw.arrays()
    closed = np.asarray(chain.rows)
    upper = upper_score(a, SETTLE_S, PHASE, s)
    safety = score_safety(raw, s)
    xyz = a["qpos"][:, s.qpos_adr]
    lower_limit, upper_limit = s.hard_ranges.T
    per_axis_excess = np.maximum(lower_limit - xyz, xyz - upper_limit).clip(min=0.)
    failures = ((per_axis_excess.max(1) > .001) | (closed[:, 2] > .001) | (closed[:, 4] > .0005))
    bad = np.flatnonzero(failures)
    first = None
    if bad.size:
        idx = bad[0]
        index = int(per_axis_excess[idx].argmax())
        first = {"t_relative_s": float(a["time"][idx] - SETTLE_S), "worst_actuated_axis": s.names[index] if per_axis_excess[idx, index] > 0. else None,
                 "actuated_excess_rad": float(per_axis_excess[idx, index]), "pin_gap_m": float(closed[idx,4]),
                 "passive_hinge_excess_rad": float(closed[idx,2]), "rotor_actual_rad": float(closed[idx,3]),
                 "pin_constraint_force_n": float(closed[idx,5]), "rotor_speed_rad_s": float(closed[idx,6]),
                 "rotor_torque_nm": float(closed[idx,7])}
    record = {"shaper": asdict(shaper), "mass": mass, "hot": hot, "unchanged_upper_score": upper,
              "safety": safety, "passive_hinge_max_excess_rad": float(closed[:,2].max()),
              "beak_pin_peak_gap_mm": float(closed[:,4].max()*1000.),
              "beak_pin_peak_load_n": float(closed[:,5].max()),
              "rotor_peak_speed_rad_s": float(np.abs(closed[:,6]).max()),
              "rotor_peak_torque_nm": float(np.abs(closed[:,7]).max()),
              "first_joint_or_pin_violation": first,
              "pass": bool(upper["pass"] and safety["pass"] and not failures.any()),
              "actor_sha256": digest(model_path)}
    if destination:
        write_npz(destination, **a, requests=requested, actual_targets=commands, closed_chain=closed)
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, default=LOWER_ACTOR)
    parser.add_argument("--out", type=Path, default=OUTPUT / "upper_fast_round2")
    parser.add_argument("--replay-selection",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    actor = onnx_session(args.actor, digest(args.actor))
    if args.replay_selection:
        import json

        report = json.loads((args.out/"report.json").read_text())
        probes = report["light"]
        if any(row["actor_sha256"] != digest(args.actor) for row in probes):
            raise ValueError("Selection replay needs the same pinned lower actor")
    else:
        probes = []
        report = {"original_request": "qualification upper-six waveform unchanged for scoring",
                  "closed_chain_columns": ["time_s","passive_rad","passive_rom_excess_rad","rotor_rad",
                                           "pin_gap_m","pin_force_n","rotor_speed_rad_s","rotor_torque_nm"],
                  "light": probes}
        for shape in VARIANTS:
            row = test(actor, args.actor, shape, "light", False,
                       args.out / f"light_{shape.label}.npz" if shape in VARIANTS[:2] else None)
            probes.append(row)
            print(shape.label,row["pass"],row["unchanged_upper_score"]["axis_rms_error_rad"]["beak"],
                  row["first_joint_or_pin_violation"], flush=True)
            write_json(args.out/"report.json", report)
    safe = [row for row in probes if row["safety"]["pass"] and
            row["first_joint_or_pin_violation"] is None]
    if not safe:
        return
    passing = [row for row in safe if row["pass"]]
    best = min(passing or safe, key=lambda row:row["unchanged_upper_score"]["axis_rms_error_rad"]["beak"])
    official = []
    report["four_corners"] = official
    report["selection_qualified"] = bool(passing)
    chosen = Shaper(**best["shaper"])
    report["choice"] = asdict(chosen)
    for mass, hot in CORNERS:
        tag = f"{mass}_{'hot' if hot else 'cold'}"
        row = test(actor, args.actor, chosen, mass, hot, args.out/f"selected_{tag}.npz")
        official.append(row)
        print(tag,row["pass"],row["unchanged_upper_score"]["axis_rms_error_rad"]["beak"], flush=True)
        write_json(args.out/"report.json", report)

if __name__ == "__main__":
    main()
