"""Dual-view (side + 3/4) MuJoCo EGL MP4 renderer for Goose V3 12-terrain evaluations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..terrain_arena import build_v3_tile_model


def _load_font(size: int = 16):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _colorize_v3_robot_geoms(model: mujoco.MjModel) -> None:
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b == 0 or int(model.body_mocapid[b]) >= 0:
            continue
        model.geom_group[g] = 3
        bname = model.body(b).name or ""
        if bname == "torso":
            color = (0.14, 0.40, 0.82, 1.0)
        elif bname.startswith(("neck", "head", "beak")):
            color = (0.55, 0.32, 0.76, 1.0)
        elif "ankle" in bname:
            color = (0.10, 0.68, 0.65, 1.0)
        else:
            color = (0.69, 0.43, 0.22, 1.0)
        model.geom_rgba[g] = color


def build_v3_render_model(
    *,
    mass: str = "light",
    tile_id: str = "flat_micro",
    seed: int = 17,
    width: int = 480,
    height: int = 480,
) -> mujoco.MjModel:
    """Build the colorized V3 MuJoCo model used by `render_v3_dual_view` with deterministic tile seed."""
    model, _ = build_v3_tile_model(mass=mass, tile_id=tile_id, seed=int(seed))
    model.stat.extent = 2.0
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
    _colorize_v3_robot_geoms(model)
    return model


def render_v3_dual_view(
    trace_npz: Path | str,
    output_mp4: Path | str,
    *,
    mass: str = "light",
    tile_id: str = "flat_micro",
    sensor_mode: str = "perceptive",
    label: str = "Goose V3",
    status_tag: str = "",
    playback_speed: float = 1.0,
    width: int = 480,
    height: int = 480,
    fps: int = 25,
    seed: int = 17,
) -> Path:
    """Render side (az=90) + 3/4 (az=135) dual-view MP4 over any V3 terrain tile."""
    trace_path = Path(trace_npz)
    out_mp4 = Path(output_mp4)
    src = np.load(trace_path, allow_pickle=False)
    q = np.asarray(src["qpos"], dtype=np.float64)
    t = np.asarray(src["time"], dtype=np.float64)
    up_arr = np.asarray(src["up_z"], dtype=np.float64) if "up_z" in src else None
    com_h_arr = np.asarray(src["com_above_floor"], dtype=np.float64) if "com_above_floor" in src else None
    hb_arr = np.asarray(src["head_beak_force_n"], dtype=np.float64) if "head_beak_force_n" in src else None
    rom_arr = np.asarray(src["rom_excess_all18"], dtype=np.float64) if "rom_excess_all18" in src else None
    mode_arr = np.asarray(src["mode_id"], dtype=np.int32) if "mode_id" in src else None
    mode_names = ("stand", "locomotion", "standup")

    model = build_v3_render_model(mass=mass, tile_id=tile_id, seed=int(seed), width=int(width), height=int(height))

    torso_id = int(model.body("torso").id)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=int(height), width=int(width))
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[1] = 1  # terrain floors
    options.geomgroup[3] = 1  # robot
    options.geomgroup[4] = 1  # overhangs

    cams = []
    for az, el, dist in ((90, -14, 1.55), (135, -18, 1.65)):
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
    video_dur = duration / max(1e-3, float(playback_speed))
    n_frames = max(1, int(np.ceil(video_dur * fps - 1e-8)))
    cover = None
    try:
        for i in range(n_frames):
            sim_elapsed = min((i / fps) * float(playback_speed), duration)
            j = int(np.clip(np.searchsorted(t, t[0] + sim_elapsed, side="right") - 1, 0, len(t) - 1))
            data.qpos[:] = q[j]
            mujoco.mj_forward(model, data)
            look_z = max(float(data.qpos[2]) + 0.14, float(data.subtree_com[torso_id, 2]) + 0.06)
            panels = []
            for cam in cams:
                cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), look_z]
                renderer.update_scene(data, camera=cam, scene_option=options)
                panels.append(renderer.render().copy())

            img = Image.fromarray(np.concatenate(panels, axis=1))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, int(width) * 2, 46), fill=(10, 14, 20))
            m_str = mode_names[int(mode_arr[j])] if (mode_arr is not None and 0 <= int(mode_arr[j]) < 3) else "standup"
            up_v = float(up_arr[j]) if up_arr is not None else float(data.xmat[torso_id, 8])
            h_v = float(com_h_arr[j]) if com_h_arr is not None else float(data.subtree_com[torso_id, 2] - data.qpos[2])
            hb_v = float(hb_arr[j]) if hb_arr is not None else 0.0
            rom_v = float(rom_arr[j]) if rom_arr is not None else 0.0
            hud1 = f"{label} | {tile_id} | {mass} | {sensor_mode} | t={sim_elapsed:05.2f}s"
            if status_tag:
                hud1 = f"{hud1} | {status_tag}"
            hud2 = f"mode={m_str}  up={up_v:+.2f}  h={h_v:.2f}m  z={float(data.qpos[2]):+.2f}m  hb={hb_v:4.1f}N  rom={rom_v:.4f}"
            hud1_fill: Any = (
                (120, 245, 150)
                if ("PASS" in status_tag)
                else ((255, 120, 120) if status_tag else "white")
            )
            draw.text((10, 4), hud1, font=font, fill=hud1_fill)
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
        "mass": mass,
        "tile_id": tile_id,
        "seed": int(seed),
        "sensor_mode": sensor_mode,
        "label": label,
        "status_tag": status_tag,
        "rendered_frames": n_frames,
        "fps": fps,
        "playback_speed": float(playback_speed),
    }
    out_mp4.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return out_mp4
