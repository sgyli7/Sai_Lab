"""Fast post-training MuJoCo probe for loco_v3_r3d_final: STAND(vx=0) drift, stair_9cm_ud, gap18_long."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch

from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.policy import ActionMap, body_vector
from experiments.goose_v03_ppo.v3.abi import (
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_FRAME_DIM,
    V3_HISTORY,
    V3_POLICY_DT,
    V3_STAND_ROOT_ABOVE_FLOOR_M,
    V3ImplicitDrive,
    make_v3_command,
    make_v3_observation,
)
from experiments.goose_v03_ppo.v3.terrain_arena import (
    FLOOR_Z_BASE,
    GRADED_LANE_YS,
    build_v3_tile_model,
    query_height_scan_cpu,
)

NEG_Z = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)


def run_probe(
    onnx_path: Path,
    *,
    tile: str,
    mode: str,
    vx: float,
    ticks: int,
    lx: float = 0.0,
    ly: float = 0.0,
    extero: float = 1.0,
    warmup_ticks: int = 25,
) -> dict[str, float | bool | str]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    model, _ = build_v3_tile_model("light", tile, implicit_kd=True)
    data = mujoco.MjData(model)
    sp = spec_for("light", load_model("light"))
    drv = V3ImplicitDrive(model, "light", hot=False, implicit_kd=True)
    lo = torch.tensor(np.maximum(sp.command_ranges[:, 0], sp.hard_ranges[:, 0]), dtype=torch.float32)
    hi = torch.tensor(np.minimum(sp.command_ranges[:, 1], sp.hard_ranges[:, 1]), dtype=torch.float32)
    neu = torch.tensor(sp.neutral, dtype=torch.float32)
    am = ActionMap(lo, neu, hi, stable_stance=True)

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [lx, ly, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[drv.qadr] = sp.neutral
    mujoco.mj_forward(model, data)

    left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll")
    right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll")
    lg = {g for g in range(model.ngeom) if model.geom_bodyid[g] == left_bid}
    rg = {g for g in range(model.ngeom) if model.geom_bodyid[g] == right_bid}
    prev_enc = am.encode(neu).numpy().astype(np.float32)
    hist = np.zeros((V3_HISTORY, V3_FRAME_DIM), dtype=np.float32)
    phase = 0.0
    inited = False

    def step_one(cmd_vx: float, cmd_mode: str) -> tuple[float, float, float, float]:
        nonlocal prev_enc, hist, phase, inited
        qt = torch.tensor(data.qpos[3:7], dtype=torch.float32)
        grav = body_vector(qt, NEG_Z).numpy().astype(np.float32)
        ang = data.qvel[3:6].astype(np.float32)
        qrel = (data.qpos[drv.qadr] - sp.neutral).astype(np.float32)
        qvel = data.qvel[drv.dadr].astype(np.float32)
        lf = 0.0
        rf = 0.0
        cf = np.zeros(6)
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.geom1 in lg or c.geom2 in lg:
                mujoco.mj_contactForce(model, data, ci, cf)
                lf += abs(cf[0])
            if c.geom1 in rg or c.geom2 in rg:
                mujoco.mj_contactForce(model, data, ci, cf)
                rf += abs(cf[0])
        fc = np.array(
            [1.0 if lf > V3_FOOT_CONTACT_FORCE_THRESHOLD_N else 0.0,
             1.0 if rf > V3_FOOT_CONTACT_FORCE_THRESHOLD_N else 0.0],
            dtype=np.float32,
        )
        clk = (
            np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            if cmd_mode == "locomotion"
            else np.array([0.0, 1.0], dtype=np.float32)
        )
        frame = np.concatenate([grav, ang, qrel, qvel, prev_enc, clk, fc]).astype(np.float32)
        if not inited:
            hist[:] = frame[None, :]
            inited = True
        else:
            hist[:-1] = hist[1:]
            hist[-1] = frame
        cmd = np.asarray(make_v3_command(vx=cmd_vx, target_com_height=0.326, mode=cmd_mode), dtype=np.float32)
        scan = query_height_scan_cpu(model, data, extero_valid=extero)
        obs = make_v3_observation(hist, cmd, extero_valid=extero, height_scan=scan).numpy().astype(np.float32)[None, :]
        targets = sess.run(None, {in_name: obs})[0][0]
        prev_enc = am.encode(torch.tensor(targets, dtype=torch.float32)).numpy().astype(np.float32)
        for _ in range(2):
            drv.apply(data, targets)
            mujoco.mj_step(model, data)
            drv.observe(data)
            drv.history.clear()
        if cmd_mode == "locomotion":
            phase = (phase + math.tau * 0.95 * V3_POLICY_DT) % math.tau
        up_z = float(-body_vector(torch.tensor(data.qpos[3:7], dtype=torch.float32), NEG_Z)[2])
        return float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2]), up_z

    for _ in range(warmup_ticks):
        step_one(0.0, "stand")
    x0 = float(data.qpos[0])
    min_up = 1.0
    survived = True
    end_t = ticks
    for t in range(ticks):
        x, y, z, up = step_one(vx, mode)
        min_up = min(min_up, up)
        if up < 0.45 or z < -0.45:
            survived = False
            end_t = t + 1
            break
    return {
        "survived": survived,
        "dur_s": round(end_t * V3_POLICY_DT, 2),
        "dx_m": round(float(data.qpos[0]) - x0, 3),
        "end_vx_mps": round(float(data.qvel[0]), 3),
        "min_up_z": round(min_up, 3),
    }


def run_walk_then_stand_probe(
    onnx_path: Path,
    *,
    walk_ticks: int = 100,
    stop_ticks: int = 125,
    vx: float = 0.45,
) -> dict[str, float | bool]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    model, _ = build_v3_tile_model("light", "flat", implicit_kd=True)
    data = mujoco.MjData(model)
    sp = spec_for("light", load_model("light"))
    drv = V3ImplicitDrive(model, "light", hot=False, implicit_kd=True)
    lo = torch.tensor(np.maximum(sp.command_ranges[:, 0], sp.hard_ranges[:, 0]), dtype=torch.float32)
    hi = torch.tensor(np.minimum(sp.command_ranges[:, 1], sp.hard_ranges[:, 1]), dtype=torch.float32)
    neu = torch.tensor(sp.neutral, dtype=torch.float32)
    am = ActionMap(lo, neu, hi, stable_stance=True)

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, FLOOR_Z_BASE + V3_STAND_ROOT_ABOVE_FLOOR_M]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[drv.qadr] = sp.neutral
    mujoco.mj_forward(model, data)

    left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll")
    right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll")
    lg = {g for g in range(model.ngeom) if model.geom_bodyid[g] == left_bid}
    rg = {g for g in range(model.ngeom) if model.geom_bodyid[g] == right_bid}
    prev_enc = am.encode(neu).numpy().astype(np.float32)
    hist = np.zeros((V3_HISTORY, V3_FRAME_DIM), dtype=np.float32)
    phase = 0.0
    inited = False

    def step_one(cmd_vx: float, cmd_mode: str) -> float:
        nonlocal prev_enc, hist, phase, inited
        qt = torch.tensor(data.qpos[3:7], dtype=torch.float32)
        grav = body_vector(qt, NEG_Z).numpy().astype(np.float32)
        ang = data.qvel[3:6].astype(np.float32)
        qrel = (data.qpos[drv.qadr] - sp.neutral).astype(np.float32)
        qvel = data.qvel[drv.dadr].astype(np.float32)
        lf = 0.0
        rf = 0.0
        cf = np.zeros(6)
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.geom1 in lg or c.geom2 in lg:
                mujoco.mj_contactForce(model, data, ci, cf)
                lf += abs(cf[0])
            if c.geom1 in rg or c.geom2 in rg:
                mujoco.mj_contactForce(model, data, ci, cf)
                rf += abs(cf[0])
        fc = np.array(
            [1.0 if lf > V3_FOOT_CONTACT_FORCE_THRESHOLD_N else 0.0,
             1.0 if rf > V3_FOOT_CONTACT_FORCE_THRESHOLD_N else 0.0],
            dtype=np.float32,
        )
        clk = (
            np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            if cmd_mode == "locomotion"
            else np.array([0.0, 1.0], dtype=np.float32)
        )
        frame = np.concatenate([grav, ang, qrel, qvel, prev_enc, clk, fc]).astype(np.float32)
        if not inited:
            hist[:] = frame[None, :]
            inited = True
        else:
            hist[:-1] = hist[1:]
            hist[-1] = frame
        cmd = np.asarray(make_v3_command(vx=cmd_vx, target_com_height=0.326, mode=cmd_mode), dtype=np.float32)
        scan = query_height_scan_cpu(model, data, extero_valid=1.0)
        obs = make_v3_observation(hist, cmd, extero_valid=1.0, height_scan=scan).numpy().astype(np.float32)[None, :]
        targets = sess.run(None, {in_name: obs})[0][0]
        prev_enc = am.encode(torch.tensor(targets, dtype=torch.float32)).numpy().astype(np.float32)
        for _ in range(2):
            drv.apply(data, targets)
            mujoco.mj_step(model, data)
            drv.observe(data)
            drv.history.clear()
        if cmd_mode == "locomotion":
            phase = (phase + math.tau * 0.95 * V3_POLICY_DT) % math.tau
        return float(-body_vector(torch.tensor(data.qpos[3:7], dtype=torch.float32), NEG_Z)[2])

    min_up = 1.0
    for _ in range(walk_ticks):
        min_up = min(min_up, step_one(vx, "locomotion"))
    walk_end_vx = float(data.qvel[0])
    x_stop0 = float(data.qpos[0])
    survived = True
    for _ in range(stop_ticks):
        up = step_one(0.0, "stand")
        min_up = min(min_up, up)
        if up < 0.45:
            survived = False
            break
    return {
        "survived": survived,
        "walk_end_vx_mps": round(walk_end_vx, 3),
        "stop_dx_m": round(float(data.qpos[0]) - x_stop0, 3),
        "end_vx_mps": round(float(data.qvel[0]), 3),
        "min_up_z": round(min_up, 3),
    }


def main() -> None:
    out_dir = Path(os.environ.get("V3_OUT", "."))
    results: dict[str, object] = {}
    for name in ("best_actor.onnx", "actor.onnx"):
        op = out_dir / name
        if not op.is_file():
            continue
        results[name] = {
            "stand_vx0_3s": run_probe(op, tile="flat", mode="stand", vx=0.0, ticks=150, warmup_ticks=0),
            "walk_then_stand_2p5s": run_walk_then_stand_probe(op),
            "stair_9cm_ud_perc": run_probe(
                op, tile="stairs_graded", mode="locomotion", vx=0.45, ticks=500, lx=-0.18, ly=GRADED_LANE_YS[2]
            ),
            "gap18_long_perc": run_probe(
                op, tile="gaps_graded", mode="locomotion", vx=0.45, ticks=350, lx=-0.95, ly=GRADED_LANE_YS[2]
            ),
        }
    out_json = out_dir / "r3d_mujoco_probes.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
