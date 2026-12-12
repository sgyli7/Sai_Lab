"""Dual-view 1x and 8x slow-motion (200 Hz -> 25 fps) MuJoCo EGL video renderers for V2 evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...cargo import CargoPose, cargo_model
from ...media import render as media_render
from ...plant import load_model
from ...terrain import load_terrain_model


def _load_font(size: int = 18):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _colorize_robot_geoms(model: mujoco.MjModel) -> None:
    for g in range(model.ngeom):
        name = model.geom(g).name or ""
        if model.geom_bodyid[g] == 0 or name.startswith("vis_"):
            continue
        model.geom_group[g] = 3
        body = model.body(model.geom_bodyid[g]).name or ""
        if body == "torso":
            color = (0.14, 0.40, 0.82, 1.0)
        elif body.startswith(("neck", "head", "beak")):
            color = (0.55, 0.32, 0.76, 1.0)
        elif "ankle" in body:
            color = (0.10, 0.68, 0.65, 1.0)
        else:
            color = (0.69, 0.43, 0.22, 1.0)
        model.geom_rgba[g] = color


def render_dual_view(
    trace_npz: Path | str,
    output_mp4: Path | str,
    *,
    mass: str = "light",
    condition: str = "cold",
    label: str = "V2 eval",
    scene: str = "flat",
    cargo_kind: str | None = None,
    cargo_pose: CargoPose | None = None,
) -> Path:
    """Render 1x side + 3/4 dual-view video using media.py (or cargo-aware EGL renderer)."""
    output_mp4 = Path(output_mp4)
    if cargo_kind is None:
        media_render(Path(trace_npz), output_mp4, mass, condition, label=label, scene=scene)
        return output_mp4

    source = np.load(trace_npz, allow_pickle=False)
    q = np.asarray(source["qpos"])
    t = np.asarray(source["time"], dtype=float)
    model = cargo_model(cargo_kind, mass, cargo_pose or CargoPose())
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=480)
    options = mujoco.MjvOption()
    options.geomgroup[:] = 1
    cams = []
    for az in (90, 135):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = az
        cam.elevation = -12
        cam.distance = 1.45
        cams.append(cam)
    font = _load_font(18)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = 25
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "960x480", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    duration = float(t[-1] - t[0])
    n = max(1, int(np.ceil(duration * fps - 1e-8)))
    cover = None
    try:
        for i in range(n):
            elapsed = min(i / fps, duration)
            j = int(np.clip(np.searchsorted(t, t[0] + elapsed, side="right") - 1, 0, len(t) - 1))
            data.qpos[:] = q[j]
            mujoco.mj_forward(model, data)
            panels = []
            for cam in cams:
                cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.34]
                renderer.update_scene(data, camera=cam, scene_option=options)
                panels.append(renderer.render().copy())
            img = Image.fromarray(np.concatenate(panels, axis=1))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 960, 39), fill=(10, 14, 20))
            draw.text((12, 9), f"{label} / {mass} / {condition} | {elapsed:05.2f} s", font=font, fill="white")
            proc.stdin.write(img.tobytes())
            if cover is None or abs(elapsed - duration * 0.5) < 0.5 / fps:
                cover = img.copy()
        proc.stdin.close()
        code = proc.wait()
        if code:
            raise RuntimeError(f"ffmpeg exited {code}")
        if cover is not None:
            cover.save(output_mp4.with_suffix(".jpg"), quality=92)
    finally:
        renderer.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    receipt = {
        "source": str(Path(trace_npz).resolve()),
        "source_sha256": hashlib.sha256(Path(trace_npz).read_bytes()).hexdigest(),
        "mass": mass,
        "condition": condition,
        "label": label,
        "scene": scene,
        "cargo_kind": cargo_kind,
        "rendered_frames": n,
        "fps": fps,
        "playback_speed": 1.0,
    }
    output_mp4.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return output_mp4


def render_feet_closeup_slowmo(
    trace_npz: Path | str,
    output_mp4: Path | str,
    *,
    mass: str = "light",
    condition: str = "cold",
    label: str = "run feet closeup",
    scene: str = "flat",
    window_s: tuple[float, float] | None = (4.0, 9.0),
    width: int = 480,
    height: int = 480,
) -> Path:
    """Render 8x slow-motion (200 Hz substeps at 25 fps) dual-panel feet-closeup MP4.

    Shows side-view (az=90) and low 3/4-view (az=135) zoomed onto the shoes, with live
    per-5ms-substep left/right contact force (N), sole clearance (mm), and flight badge.
    """
    trace_npz = Path(trace_npz)
    output_mp4 = Path(output_mp4)
    source = np.load(trace_npz, allow_pickle=False)
    q = np.asarray(source["qpos"], dtype=np.float64)
    t = np.asarray(source["time"], dtype=np.float64)
    forces = np.asarray(source["foot_force"], dtype=np.float64)
    clr = np.asarray(source["clearance"], dtype=np.float64)
    soles = np.asarray(source["sole_position"], dtype=np.float64) if "sole_position" in source else None

    if len(t) < 2:
        raise ValueError("Trace too short for 8x slow-motion rendering")
    if window_s is None:
        idx_mask = np.ones(len(t), dtype=bool)
    else:
        t0_rel, t1_rel = float(window_s[0]), float(window_s[1])
        rel = t - t[0]
        if rel[-1] <= t0_rel + 0.1:
            t0_rel = max(0.0, float(rel[-1]) * 0.15)
            t1_rel = min(float(rel[-1]), t0_rel + 5.0)
        idx_mask = (rel >= t0_rel - 1e-9) & (rel <= t1_rel + 1e-9)
        if not np.any(idx_mask):
            idx_mask = np.ones(len(t), dtype=bool)
    indices = np.flatnonzero(idx_mask)

    model = load_model(mass) if scene == "flat" else load_terrain_model(mass, scene)
    if scene != "flat":
        model.stat.extent = 2.0
    _colorize_robot_geoms(model)

    data = mujoco.MjData(model)
    left_site = model.site("left_foot_center").id
    right_site = model.site("right_foot_center").id
    renderer = mujoco.Renderer(model, height=height, width=width)
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[0] = 1
    options.geomgroup[3] = 1

    cams = []
    for az, el, dist in ((90, -4, 0.56), (135, -8, 0.62)):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = az
        cam.elevation = el
        cam.distance = dist
        cams.append(cam)

    font = _load_font(16)
    font_sm = _load_font(14)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = 25  # 200 Hz physics frames played at 25 fps == exact 8x slow-motion
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width * 2}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cover = None
    try:
        for frame_i, j in enumerate(indices):
            data.qpos[:] = q[j]
            mujoco.mj_forward(model, data)
            if soles is not None:
                mid = soles[j].mean(axis=0)
            else:
                mid = 0.5 * (data.site_xpos[left_site] + data.site_xpos[right_site])
            panels = []
            for cam in cams:
                cam.lookat[:] = [float(mid[0]), float(mid[1]), float(mid[2]) + 0.05]
                renderer.update_scene(data, camera=cam, scene_option=options)
                panels.append(renderer.render().copy())

            img = Image.fromarray(np.concatenate(panels, axis=1))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, width * 2, 54), fill=(10, 14, 20))
            fl, fr = float(forces[j, 0]), float(forces[j, 1])
            cl, cr = float(clr[j, 0]) * 1000.0, float(clr[j, 1]) * 1000.0
            air = (max(fl, fr) <= 0.5) and (min(cl, cr) > 5.0)
            draw.text(
                (12, 6),
                f"8x SLOW-MO (200Hz->25fps) | {label} / {mass} / {condition} / {scene} | t={t[j]:06.3f}s",
                font=font,
                fill="white",
            )
            draw.text(
                (12, 29),
                f"L: {fl:5.1f} N  clr={cl:5.1f} mm    |    R: {fr:5.1f} N  clr={cr:5.1f} mm",
                font=font_sm,
                fill=(200, 220, 240),
            )
            if air:
                draw.rectangle((width * 2 - 220, 26, width * 2 - 12, 49), fill=(20, 150, 75))
                draw.text((width * 2 - 210, 29), "BILATERAL FLIGHT >5mm", font=font_sm, fill="white")
                if cover is None:
                    cover = img.copy()
            elif cover is None and frame_i == len(indices) // 2:
                cover = img.copy()
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        code = proc.wait()
        if code:
            raise RuntimeError(f"ffmpeg exited {code}")
        if cover is not None:
            cover.save(output_mp4.with_suffix(".jpg"), quality=92)
    finally:
        renderer.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    receipt = {
        "source": str(trace_npz.resolve()),
        "source_sha256": hashlib.sha256(trace_npz.read_bytes()).hexdigest(),
        "mass": mass,
        "condition": condition,
        "label": label,
        "scene": scene,
        "slowmo_factor": 8,
        "physics_hz": 200,
        "fps": fps,
        "window_s": [float(t[indices[0]]), float(t[indices[-1]])],
        "rendered_frames": int(len(indices)),
    }
    output_mp4.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return output_mp4
