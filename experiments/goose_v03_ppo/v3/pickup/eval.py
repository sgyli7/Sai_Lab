"""Independent CPU 100 Hz held-out evaluation suite (3 cargo kinds x 4 corners x perceptive/blind) for V3 Pickup ONNX."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Sequence

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
import torch

from ...cargo import CargoPose, KINDS, PickupGrader
from ...plant import write_json, write_npz
from ...policy import body_vector
from ..abi import (
    V3_BEAK_AXIS,
    V3_BEAK_CMD_IDX,
    V3_COMMAND_DIM,
    V3_COMMAND_SLICE,
    V3_HEIGHT_SCAN_DIM,
    V3_HISTORY,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_POLICY_DT,
    V3_PREV_ACTION_SLICE,
    V3UnifiedTargets,
    make_v3_observation,
    v3_proprio_frame,
)
from ..common.media_v3 import _load_font
from .task import (
    TAB_LOCAL_OFFSETS,
    V3_PICKUP_ACTION_GAIN,
    V3_PICKUP_FLOOR_Z,
    V3_PICKUP_KNEE_BEND,
    V3_PICKUP_PHASE_HZ,
    V3_PICKUP_STANDOFF_OFFSET,
    build_pickup_seed_banks,
    compute_pickup_v3_command,
    make_v3_pickup_action_map,
)
from .world import V3CPUCargoWorld, build_v3_cargo_model


def _colorize_pickup_geoms(model: mujoco.MjModel) -> None:
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b == 0 or int(model.body_mocapid[b]) >= 0:
            continue
        bname = model.body(b).name or ""
        if bname.startswith("payload_"):
            continue
        model.geom_group[g] = 3
        if bname == "torso":
            color = (0.14, 0.40, 0.82, 1.0)
        elif bname.startswith(("neck", "head", "beak")):
            color = (0.55, 0.32, 0.76, 1.0)
        elif "ankle" in bname:
            color = (0.10, 0.68, 0.65, 1.0)
        else:
            color = (0.69, 0.43, 0.22, 1.0)
        model.geom_rgba[g] = color

SHOWCASE_SPECS: tuple[tuple[str, str, bool, str], ...] = (
    ("standard", "light", False, "perceptive"),
    ("blue", "light", False, "perceptive"),
    ("red", "heavy", True, "perceptive"),
    ("standard", "heavy", False, "blind"),
    ("blue", "heavy", True, "blind"),
    ("red", "light", False, "perceptive"),
)

_WORKER_SESSION: ort.InferenceSession | None = None
_WORKER_ONNX_PATH: str | None = None


def _get_ort_session(onnx_path: str) -> ort.InferenceSession:
    global _WORKER_SESSION, _WORKER_ONNX_PATH
    if _WORKER_SESSION is None or _WORKER_ONNX_PATH != onnx_path:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _WORKER_SESSION = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        _WORKER_ONNX_PATH = onnx_path
    return _WORKER_SESSION


def _verify_quiet_beak_probe(session: ort.InferenceSession) -> None:
    probe = np.zeros((2, V3_OBS_DIM), dtype=np.float32)
    probe[:, V3_PREV_ACTION_SLICE] = -0.5
    probe[:, V3_COMMAND_SLICE.start + 11] = 1.0  # mode_stand
    probe[1, V3_COMMAND_SLICE.start + V3_BEAK_CMD_IDX] = -0.35
    out = session.run(["targets"], {"obs": probe})[0]
    if out.shape != (2, V3_N_JOINTS) or not np.isfinite(out).all():
        raise RuntimeError("V3 Pickup ONNX probe returned nonfinite or malformed output")
    if float(out[0, V3_BEAK_AXIS]) != 0.0:
        raise RuntimeError(f"Quiet-beak violation when cmd[9]==0.0: beak={out[0, V3_BEAK_AXIS]}")


def build_v3_pickup_scenario(
    kind: str,
    mass: str,
    hot: bool,
    trial_index: int,
    *,
    seed: int = 9001,
) -> dict[str, Any]:
    """Generate a deterministic randomized pickup scenario matching Goose V3 held-out protocol."""
    seed_seq = np.random.SeedSequence([int(seed), KINDS.index(kind), 1 if mass == "heavy" else 0, 1 if hot else 0, int(trial_index)])
    rng = np.random.default_rng(seed_seq)
    robot_yaw = float(rng.uniform(-math.pi, math.pi))
    c_y, s_y = math.cos(robot_yaw), math.sin(robot_yaw)

    d_obj = float(rng.uniform(0.28, 0.54))
    lat_obj = float(rng.uniform(-0.14, 0.14))
    obj_x = d_obj * c_y - lat_obj * s_y
    obj_y = d_obj * s_y + lat_obj * c_y
    cargo_yaw = float(rng.uniform(-math.pi, math.pi))

    d_zone, lat_zone = 0.40, 0.0
    for _ in range(64):
        d_zone = float(rng.uniform(0.24, 0.55))
        lat_zone = float(rng.uniform(-0.32, 0.32))
        if math.hypot(d_zone - d_obj, lat_zone - lat_obj) >= 0.20:
            break
    zone_x = d_zone * c_y - lat_zone * s_y
    zone_y = d_zone * s_y + lat_zone * c_y

    jitter = rng.uniform(-0.008, 0.008, V3_N_JOINTS)
    jitter[V3_BEAK_AXIS] = 0.0
    return {
        "id": f"{kind}__{mass}_{'hot' if hot else 'cold'}__{trial_index:02d}",
        "kind": kind,
        "mass": mass,
        "hot": bool(hot),
        "trial_index": int(trial_index),
        "robot_yaw_rad": robot_yaw,
        "joint_jitter": jitter,
        "pose": CargoPose(x=obj_x, y=obj_y, yaw=cargo_yaw, drop_height=0.0001),
        "placement_xy": (float(zone_x), float(zone_y)),
    }


def _render_pickup_dual_view(
    trace_npz: Path | str,
    output_mp4: Path | str,
    *,
    kind: str,
    mass: str,
    hot: bool,
    sensor_mode: str,
    pose: CargoPose,
    label: str = "Goose V3 Pickup",
    width: int = 480,
    height: int = 480,
    fps: int = 25,
) -> Path:
    trace_path = Path(trace_npz)
    out_mp4 = Path(output_mp4)
    src = np.load(trace_path, allow_pickle=False)
    q = np.asarray(src["qpos"], dtype=np.float64)
    t = np.asarray(src["time"], dtype=np.float64)
    up_arr = np.asarray(src["up_z"], dtype=np.float64) if "up_z" in src else None
    clr_arr = np.asarray(src["cargo_clearance_m"], dtype=np.float64) if "cargo_clearance_m" in src else None
    dz_arr = np.asarray(src["cargo_zone_dist_m"], dtype=np.float64) if "cargo_zone_dist_m" in src else None
    hb_arr = np.asarray(src["head_beak_force_n"], dtype=np.float64) if "head_beak_force_n" in src else None
    rom_arr = np.asarray(src["rom_excess_all18"], dtype=np.float64) if "rom_excess_all18" in src else None

    model = build_v3_cargo_model(kind, mass, pose)
    model.stat.extent = 2.0
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
    _colorize_pickup_geoms(model)

    torso_id = int(model.body("torso").id)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=int(height), width=int(width))
    options = mujoco.MjvOption()
    options.geomgroup[:] = 1

    cams = []
    for az, el, dist in ((90, -14, 1.45), (135, -18, 1.55)):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = az
        cam.elevation = el
        cam.distance = dist
        cams.append(cam)

    font = _load_font(16)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{int(width) * 2}x{int(height)}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    duration = max(1e-3, float(t[-1] - t[0]))
    n_frames = max(1, int(np.ceil(duration * fps - 1e-8)))
    cover = None
    cond = "hot" if hot else "cold"
    try:
        for i in range(n_frames):
            sim_elapsed = min(i / fps, duration)
            j = int(np.clip(np.searchsorted(t, t[0] + sim_elapsed, side="right") - 1, 0, len(t) - 1))
            data.qpos[:] = q[j]
            mujoco.mj_forward(model, data)
            look_z = max(float(data.qpos[2]) + 0.14, float(data.subtree_com[torso_id, 2]) + 0.04)
            panels = []
            for cam in cams:
                cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), look_z]
                renderer.update_scene(data, camera=cam, scene_option=options)
                panels.append(renderer.render().copy())

            img = Image.fromarray(np.concatenate(panels, axis=1))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, int(width) * 2, 46), fill=(10, 14, 20))
            up_v = float(up_arr[j]) if up_arr is not None else float(data.xmat[torso_id, 8])
            clr_v = float(clr_arr[j]) if clr_arr is not None else 0.0
            dz_v = float(dz_arr[j]) if dz_arr is not None else 0.0
            hb_v = float(hb_arr[j]) if hb_arr is not None else 0.0
            rom_v = float(rom_arr[j]) if rom_arr is not None else 0.0
            hud1 = f"{label} | {kind} | {mass}/{cond} | {sensor_mode} | t={sim_elapsed:05.2f}s"
            hud2 = f"up={up_v:+.2f}  clr={clr_v:.3f}m  dz={dz_v:.3f}m  hb={hb_v:4.1f}N  rom={rom_v:.4f}"
            draw.text((10, 4), hud1, font=font, fill="white")
            draw.text((10, 24), hud2, font=font, fill=(170, 225, 255))
            assert proc.stdin is not None
            proc.stdin.write(img.tobytes())
            if cover is None or abs(sim_elapsed - duration * 0.45) < 0.6 / fps:
                cover = img.copy()
        assert proc.stdin is not None
        proc.stdin.close()
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with code {code}")
        if cover is not None:
            cover.save(out_mp4.with_suffix(".jpg"), quality=92)
    finally:
        renderer.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    receipt = {
        "source": str(trace_path.resolve()),
        "source_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "kind": kind,
        "mass": mass,
        "condition": cond,
        "sensor_mode": sensor_mode,
        "label": label,
        "rendered_frames": n_frames,
        "fps": fps,
    }
    out_mp4.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return out_mp4


def run_pickup_trial(
    onnx_path: Path | str,
    kind: str,
    mass: str,
    hot: bool,
    *,
    extero_valid: float = 1.0,
    trial_index: int = 0,
    seed: int = 9001,
    max_completion_s: float = 15.0,
    stand_hold_s: float = 2.5,
    trace_out: Path | str | None = None,
) -> dict[str, Any]:
    """Run one independent 100 Hz CPU held-out Pickup trial (pick + carry + place + quiet stand)."""
    sensor_mode = "perceptive" if float(extero_valid) > 0.5 else "blind"
    scenario = build_v3_pickup_scenario(kind, mass, hot, trial_index, seed=seed)
    pose: CargoPose = scenario["pose"]
    placement_xy: tuple[float, float] = scenario["placement_xy"]

    world = V3CPUCargoWorld(kind=kind, mass=mass, pose=pose, hot=hot, seed=seed + trial_index)
    umap = make_v3_pickup_action_map(world.spec, action_gain=V3_PICKUP_ACTION_GAIN, knee_bend=V3_PICKUP_KNEE_BEND)
    session = _get_ort_session(str(Path(onnx_path).resolve()))
    _verify_quiet_beak_probe(session)

    q0 = world.data.qpos.copy()
    yaw = float(scenario["robot_yaw_rad"])
    q0[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    limits = np.asarray(world.spec.hard_ranges, dtype=np.float64)
    q0[world.spec.qpos_adr] = np.clip(
        q0[world.spec.qpos_adr] + scenario["joint_jitter"],
        limits[:, 0] + 0.001,
        limits[:, 1] - 0.001,
    )
    q0[world.spec.qpos_adr[V3_BEAK_AXIS]] = float(world.spec.stand[world.spec.qpos_adr[V3_BEAK_AXIS]])
    world.reset(qpos=q0, qvel=np.zeros(world.model.nv, dtype=np.float64))

    grader = PickupGrader(world, placement_xy=placement_xy)
    qadr_t = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    vadr_t = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long)
    neut_t = torch.as_tensor(world.spec.neutral, dtype=torch.float32)

    banks = build_pickup_seed_banks()
    standoff_r = float(banks["squat_foot_dist"]) + V3_PICKUP_STANDOFF_OFFSET
    tab_off = torch.tensor(TAB_LOCAL_OFFSETS[KINDS.index(kind)], dtype=torch.float32)
    zone_t = torch.tensor(placement_xy, dtype=torch.float32).unsqueeze(0)
    c_weight_t = torch.tensor([world.cargo.weight], dtype=torch.float32)

    init_np = world.spec.neutral.astype(np.float32)
    prev_encoded = umap.encode(torch.from_numpy(init_np)).numpy()
    last_target = init_np.copy()

    history: np.ndarray | None = None
    phase = 0.0
    fc = np.ones(2, dtype=np.float32)
    picked_up = False
    place_done = False
    squat_committed = False
    release_committed = False

    max_ticks = round((float(max_completion_s) + 1.0 + float(stand_hold_s)) / V3_POLICY_DT)
    hold_ticks_target = round(float(stand_hold_s) / V3_POLICY_DT)
    stand_hold_ticks = 0

    nonfinite = False
    fell = False
    hb_streak = 0
    max_hb_streak = 0
    max_hb_n = 0.0
    min_sp = 0.0
    max_rom_all18 = 0.0
    max_delta = 0.0
    max_beak_abs_quiet = 0.0
    max_power_w = 0.0
    max_thermal = 0.0
    stand_beak_vals: list[float] = []
    stand_up_vals: list[float] = []

    rec_qpos, rec_t, rec_up, rec_clr, rec_dz, rec_hb, rec_rom = [], [], [], [], [], [], []
    last_out: dict[str, Any] | None = None

    for tick in range(max_ticks):
        clean_scan = world.query_height_scan(extero_valid=1.0)
        actor_scan = clean_scan if float(extero_valid) > 0.5 else np.zeros_like(clean_scan)

        root_pos = torch.from_numpy(world.data.qpos[:3].astype(np.float32)).unsqueeze(0)
        root_quat = torch.from_numpy(world.data.qpos[3:7].astype(np.float32)).unsqueeze(0)
        if last_out is None:
            pad_centers, pad_tips = world._pad_positions()
            torso_rot = world.data.xmat[world.torso_id].reshape(3, 3).astype(np.float32)
            torso_com_z = float(world.data.subtree_com[world.torso_id, 2])
            foot_pos = np.stack([world.data.xipos[b] for b in world.feet_ids], axis=0).astype(np.float32)
            cargo_com = world.data.xipos[world.cargo.body].astype(np.float32)
            cargo_pos = world.data.xpos[world.cargo.body].astype(np.float32)
            cargo_rot = world.data.xmat[world.cargo.body].reshape(3, 3).astype(np.float32)
            cargo_clr = float(world.cargo.clearance(world.model, world.data))
            cargo_gf = float(world.cargo.weight)
            dual_now_b = False
        else:
            pad_tips = last_out["pad_tip_pos"]
            torso_rot = last_out["torso_rot"].astype(np.float32)
            torso_com_z = float(last_out["torso_com"][2])
            foot_pos = last_out["foot_pos"].astype(np.float32)
            cargo_com = last_out["cargo_com"].astype(np.float32)
            cargo_pos = last_out["cargo_pos"].astype(np.float32)
            cargo_rot = last_out["cargo_rot"].astype(np.float32)
            cargo_clr = float(last_out["cargo_clearance"])
            cargo_gf = float(last_out["cargo_ground_force_sub"][-1])
            dual_now_b = bool(grader.did_dual)

        tab_world = torch.from_numpy(cargo_pos).unsqueeze(0) + torch.einsum(
            "nij,nj->ni", torch.from_numpy(cargo_rot).unsqueeze(0), tab_off.unsqueeze(0)
        )
        foot_mid_eval = foot_pos[:, :2].mean(axis=0)
        cmd_t, in_loco_t = compute_pickup_v3_command(
            root_pos=root_pos,
            root_quat=root_quat,
            torso_rot=torch.from_numpy(torso_rot).unsqueeze(0),
            torso_com_z=torch.tensor([torso_com_z], dtype=torch.float32),
            foot_mid_xy=torch.from_numpy(foot_mid_eval).unsqueeze(0),
            pad_tip_mid=torch.from_numpy(pad_tips.mean(axis=0)).unsqueeze(0),
            cargo_com=torch.from_numpy(cargo_com).unsqueeze(0),
            tab_world=tab_world,
            cargo_clr=torch.tensor([cargo_clr], dtype=torch.float32),
            cargo_gf=torch.tensor([cargo_gf], dtype=torch.float32),
            cargo_weight=c_weight_t,
            zone_xy=zone_t,
            dual_now=torch.tensor([dual_now_b], dtype=torch.bool),
            picked_up=torch.tensor([picked_up], dtype=torch.bool),
            place_done=torch.tensor([place_done], dtype=torch.bool),
            is_stand_only=torch.tensor([False], dtype=torch.bool),
            standoff_r=standoff_r,
            floor_z=V3_PICKUP_FLOOR_Z,
            body_vel_norm=torch.tensor([float(np.linalg.norm(world.data.qvel[:2]))], dtype=torch.float32),
            squat_committed=torch.tensor([squat_committed], dtype=torch.bool),
            release_committed=torch.tensor([release_committed], dtype=torch.bool),
        )
        cmd_np = cmd_t[0].numpy()
        in_loco = bool(in_loco_t[0].item())
        d_foot_eval = float(np.linalg.norm(cargo_com[:2] - foot_mid_eval))
        if (not picked_up) and (not place_done) and (standoff_r - 0.10 <= d_foot_eval <= standoff_r + 0.16):
            if squat_committed or abs(float(cmd_np[V3_BEAK_CMD_IDX])) > 1e-6:
                squat_committed = True
        else:
            squat_committed = False
        d_zone_eval = float(np.linalg.norm(cargo_com[:2] - np.asarray(placement_xy)))
        if picked_up and (not place_done) and d_zone_eval <= 0.19:
            if release_committed or d_zone_eval <= 0.11:
                release_committed = True
        else:
            release_committed = False

        if in_loco:
            clk = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
            phase = (phase + math.tau * V3_PICKUP_PHASE_HZ * V3_POLICY_DT) % math.tau
        else:
            clk = np.array([0.0, 1.0], dtype=np.float32)

        qpos_t = torch.from_numpy(world.data.qpos[:27].astype(np.float32))
        qvel_t = torch.from_numpy(world.data.qvel[:26].astype(np.float32))
        frame = v3_proprio_frame(
            qpos_t,
            qvel_t,
            torch.from_numpy(prev_encoded.astype(np.float32)),
            qadr_t,
            vadr_t,
            neut_t,
            gait_clock=torch.from_numpy(clk),
            foot_contact=torch.from_numpy(fc),
        ).numpy()
        if history is None:
            history = np.tile(frame, (V3_HISTORY, 1))
        else:
            history[:-1] = history[1:].copy()
            history[-1] = frame

        obs = make_v3_observation(
            torch.from_numpy(history).unsqueeze(0),
            cmd_t,
            extero_valid=extero_valid,
            height_scan=torch.from_numpy(actor_scan).unsqueeze(0),
        ).numpy()
        targets = session.run(["targets"], {"obs": obs})[0][0].astype(np.float32)

        delta = targets - last_target
        max_delta = max(max_delta, float(np.max(np.abs(delta))))
        last_target = targets.copy()
        prev_encoded = umap.encode(torch.from_numpy(targets)).numpy()
        if cmd_np[V3_BEAK_CMD_IDX] == 0.0:
            max_beak_abs_quiet = max(max_beak_abs_quiet, abs(float(targets[V3_BEAK_AXIS])))

        out = world.step(targets, observer=lambda _w, pre, rec: grader(_w, pre, rec))
        last_out = out
        if not np.isfinite(out["qpos"]).all() or not np.isfinite(out["qvel"]).all():
            nonfinite = True
            break

        fc = out["foot_contact"]
        up_z = float(out["torso_rot"][2, 2])
        max_rom_all18 = max(max_rom_all18, float(out["rom_excess_all18"]))
        min_sp = min(min_sp, float(out["self_penetration_min_m"]))
        max_power_w = max(max_power_w, float(out["positive_power_w"]))
        max_thermal = max(max_thermal, float(out["max_thermal"]))
        for hb_v in out["head_beak_substeps_n"]:
            max_hb_n = max(max_hb_n, float(hb_v))
            if hb_v >= 5.0:
                hb_streak += 1
                max_hb_streak = max(max_hb_streak, hb_streak)
            else:
                hb_streak = 0

        if grader.pickup_at is not None:
            picked_up = True
        if grader.place_at is not None and not place_done:
            place_done = True

        dz_now = float(np.linalg.norm(out["cargo_com"][:2] - np.asarray(placement_xy)))
        if trace_out is not None:
            rec_qpos.append(out["qpos"].astype(np.float32))
            rec_t.append(float((tick + 1) * V3_POLICY_DT))
            rec_up.append(up_z)
            rec_clr.append(float(out["cargo_clearance"]))
            rec_dz.append(dz_now)
            rec_hb.append(float(out["head_beak_force_n"]))
            rec_rom.append(float(out["rom_excess_all18"]))

        if up_z < 0.42:
            fell = True
            break
        if place_done:
            stand_hold_ticks += 1
            stand_beak_vals.append(abs(float(out["qpos"][world.spec.qpos_adr[V3_BEAK_AXIS]])))
            stand_up_vals.append(up_z)
            if stand_hold_ticks >= hold_ticks_target:
                break
        elif (tick + 1) * V3_POLICY_DT >= float(max_completion_s) + 1.0:
            break

    if trace_out is not None and rec_t:
        write_npz(
            Path(trace_out),
            time=np.asarray(rec_t, dtype=np.float32),
            qpos=np.stack(rec_qpos, axis=0),
            up_z=np.asarray(rec_up, dtype=np.float32),
            cargo_clearance_m=np.asarray(rec_clr, dtype=np.float32),
            cargo_zone_dist_m=np.asarray(rec_dz, dtype=np.float32),
            head_beak_force_n=np.asarray(rec_hb, dtype=np.float32),
            rom_excess_all18=np.asarray(rec_rom, dtype=np.float32),
        )

    grade = grader.result()
    pickup_at = grade.get("pickup_at")
    place_at = grade.get("place_at")
    completed_under_limit = bool(
        pickup_at is not None and place_at is not None and float(place_at) <= float(max_completion_s)
    )
    final_zone_dist = float(np.linalg.norm(world.data.xipos[world.cargo.body, :2] - np.asarray(placement_xy)))
    quiet_stand_ok = bool(
        place_done
        and stand_hold_ticks >= hold_ticks_target
        and (not stand_up_vals or min(stand_up_vals) >= 0.88)
        and (not stand_beak_vals or max(stand_beak_vals) <= 0.025)
        and final_zone_dist <= 0.065
    )
    no_forbidden_ground = not bool(grade.get("forbidden_ground_geoms"))
    hb_ok = max_hb_streak < 5
    beak_ok = max_beak_abs_quiet == 0.0
    sp_ok = min_sp >= -1e-6
    rom_ok = max_rom_all18 <= 0.001
    smooth_ok = max_delta <= 0.15 + 1e-5
    power_ok = max_power_w <= 750.0 + 1e-3
    thermal_ok = max_thermal < 0.85

    functional_pass = bool((not fell) and (not nonfinite) and completed_under_limit and quiet_stand_ok and hb_ok and beak_ok)
    strict_pass = bool(functional_pass and no_forbidden_ground and rom_ok and sp_ok and smooth_ok and power_ok and thermal_ok)

    return {
        "id": scenario["id"],
        "kind": kind,
        "mass": mass,
        "hot": bool(hot),
        "sensor_mode": sensor_mode,
        "trial_index": int(trial_index),
        "pickup_at_s": pickup_at,
        "place_at_s": place_at,
        "completed_under_limit": completed_under_limit,
        "quiet_stand_ok": quiet_stand_ok,
        "final_cargo_zone_dist_m": final_zone_dist,
        "peak_clearance_m": float(grade.get("peak_clearance_m", 0.0)),
        "no_forbidden_ground": no_forbidden_ground,
        "forbidden_ground_geoms": grade.get("forbidden_ground_geoms", []),
        "hb_sustained_50ms_ok": hb_ok,
        "max_hb_force_n": max_hb_n,
        "beak_quiet_ok": beak_ok,
        "max_beak_abs_quiet_rad": max_beak_abs_quiet,
        "self_pen_ok": sp_ok,
        "min_self_pen_m": min_sp,
        "all18_rom_ok": rom_ok,
        "max_rom_all18": max_rom_all18,
        "smooth_ok": smooth_ok,
        "max_target_delta": max_delta,
        "power_ok": power_ok,
        "max_pos_power_w": max_power_w,
        "thermal_ok": thermal_ok,
        "max_thermal": max_thermal,
        "nonfinite": nonfinite,
        "fell": fell,
        "functional_pass": functional_pass,
        "strict_pass": strict_pass,
    }


def _eval_worker_job(job: tuple[str, str, str, bool, float, int, int, float, float]) -> dict[str, Any]:
    onnx_path, kind, mass, hot, ev, trial_idx, seed, max_comp_s, hold_s = job
    return run_pickup_trial(
        onnx_path,
        kind,
        mass,
        hot,
        extero_valid=ev,
        trial_index=trial_idx,
        seed=seed,
        max_completion_s=max_comp_s,
        stand_hold_s=hold_s,
    )


def _summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    pick_t = [r["pickup_at_s"] for r in rows if r["pickup_at_s"] is not None]
    place_t = [r["place_at_s"] for r in rows if r["place_at_s"] is not None]
    return {
        "count": n,
        "pickup_rate": len(pick_t) / n,
        "place_rate": len(place_t) / n,
        "functional_pass_rate": sum(1 for r in rows if r["functional_pass"]) / n,
        "strict_pass_rate": sum(1 for r in rows if r["strict_pass"]) / n,
        "quiet_stand_rate": sum(1 for r in rows if r["quiet_stand_ok"]) / n,
        "hb_ok_rate": sum(1 for r in rows if r["hb_sustained_50ms_ok"]) / n,
        "beak_quiet_rate": sum(1 for r in rows if r["beak_quiet_ok"]) / n,
        "self_pen_ok_rate": sum(1 for r in rows if r["self_pen_ok"]) / n,
        "rom_ok_rate": sum(1 for r in rows if r["all18_rom_ok"]) / n,
        "smooth_ok_rate": sum(1 for r in rows if r["smooth_ok"]) / n,
        "power_ok_rate": sum(1 for r in rows if r["power_ok"]) / n,
        "thermal_ok_rate": sum(1 for r in rows if r["thermal_ok"]) / n,
        "mean_pickup_s": float(np.mean(pick_t)) if pick_t else None,
        "mean_place_s": float(np.mean(place_t)) if place_t else None,
        "mean_zone_dist_m": float(np.mean([r["final_cargo_zone_dist_m"] for r in rows])),
        "max_rom_all18": max(float(r["max_rom_all18"]) for r in rows),
    }


def evaluate_pickup_onnx(
    onnx_path: Path | str,
    *,
    out_json: Path | str | None = None,
    kinds: Sequence[str] = KINDS,
    masses: Sequence[str] = ("light", "heavy"),
    thermals: Sequence[bool] = (False, True),
    sensor_modes: Sequence[str] = ("perceptive", "blind"),
    trials_per_cell: int = 1,
    seed: int = 9001,
    workers: int = 6,
    max_completion_s: float = 15.0,
    stand_hold_s: float = 2.5,
    render_videos: bool = False,
    videos_only: bool = False,
    media_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run independent CPU 100 Hz held-out evaluation and optional dual-view showcase MP4s."""
    onnx_p = Path(onnx_path).resolve()
    if videos_only:
        results: list[dict[str, Any]] = []
        render_videos = True
    else:
        jobs = [
            (
                str(onnx_p),
                str(kind),
                str(mass),
                bool(hot),
                1.0 if sm == "perceptive" else 0.0,
                int(ti),
                int(seed),
                float(max_completion_s),
                float(stand_hold_s),
            )
            for sm in sensor_modes
            for kind in kinds
            for mass in masses
            for hot in thermals
            for ti in range(int(trials_per_cell))
        ]
        if int(workers) > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs))) as ex:
                results = list(ex.map(_eval_worker_job, jobs))
        else:
            results = [_eval_worker_job(j) for j in jobs]

    summary: dict[str, Any] = {
        "schema": "goose-v3-pickup-eval-v1",
        "onnx": str(onnx_p),
        "seed": int(seed),
        "total_trials": len(results),
        "overall": _summarize_group(results),
        "by_kind": {k: _summarize_group([r for r in results if r["kind"] == k]) for k in kinds},
        "by_mass": {m: _summarize_group([r for r in results if r["mass"] == m]) for m in masses},
        "by_sensor_mode": {sm: _summarize_group([r for r in results if r["sensor_mode"] == sm]) for sm in sensor_modes},
        "videos": [],
    }

    if render_videos:
        vdir = Path(media_dir) if media_dir is not None else onnx_p.parent / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        for kind, mass, hot, sm in SHOWCASE_SPECS:
            ev = 1.0 if sm == "perceptive" else 0.0
            cond = "hot" if hot else "cold"
            stem = f"pickup_{kind}_{mass}_{cond}_{sm}"
            trace_p = vdir / f"{stem}.npz"
            mp4_p = vdir / f"{stem}.mp4"
            scen = build_v3_pickup_scenario(kind, mass, hot, 0, seed=seed)
            trial_res = run_pickup_trial(
                onnx_p,
                kind,
                mass,
                hot,
                extero_valid=ev,
                trial_index=0,
                seed=seed,
                max_completion_s=max_completion_s,
                stand_hold_s=stand_hold_s,
                trace_out=trace_p,
            )
            if trace_p.is_file():
                _render_pickup_dual_view(
                    trace_p,
                    mp4_p,
                    kind=kind,
                    mass=mass,
                    hot=hot,
                    sensor_mode=sm,
                    pose=scen["pose"],
                    label=f"Pickup ({kind})",
                )
                summary["videos"].append({"mp4": str(mp4_p), "trial": trial_res})

    summary["trials"] = results
    if out_json is not None:
        write_json(Path(out_json), summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--kinds", nargs="+", default=list(KINDS))
    ap.add_argument("--masses", nargs="+", default=["light", "heavy"])
    ap.add_argument("--sensor-modes", nargs="+", default=["perceptive", "blind"])
    ap.add_argument("--trials-per-cell", type=int, default=1)
    ap.add_argument("--max-completion-s", type=float, default=15.0)
    ap.add_argument("--stand-hold-s", type=float, default=2.5)
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--videos-only", action="store_true")
    ap.add_argument("--media-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    out_p = args.out or (args.onnx.parent / ("videos_summary.json" if args.videos_only else "eval_pickup_v3.json"))
    res = evaluate_pickup_onnx(
        args.onnx,
        out_json=out_p,
        kinds=args.kinds,
        masses=args.masses,
        sensor_modes=args.sensor_modes,
        trials_per_cell=args.trials_per_cell,
        seed=args.seed,
        workers=args.workers,
        max_completion_s=args.max_completion_s,
        stand_hold_s=args.stand_hold_s,
        render_videos=args.render_videos,
        videos_only=args.videos_only,
        media_dir=args.media_dir,
    )
    compact = {
        "onnx": res["onnx"],
        "total_trials": res["total_trials"],
        "overall": res["overall"],
        "by_kind": res["by_kind"],
        "by_mass": res["by_mass"],
        "by_sensor_mode": res["by_sensor_mode"],
        "videos": [v["mp4"] for v in res["videos"]],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
