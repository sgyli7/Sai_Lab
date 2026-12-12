"""Render sampled R3 teacher states with the verified November 30 CAD artwork."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .plant import BUNDLE, OUTPUT, POLICY_DT, digest, load_model, source_identity, write_json

GALLERY_RECEIPT = BUNDLE / "appearance/gallery/render_receipt.json"
GALLERY_SHA = "65a6951b8ce8cbf168f63801d627e090b4c4017a6dec334410b1619d8f49356a"
STUDIO_LAUNCHER = Path.home() / "Softwares/ai-3d-local/scripts/blender.sh"
MASS = "light"
VIEW = "front_three_quarter"


def fingerprint(path):
    return {"path": str(path.resolve()), "sha256": digest(path)}


def checked(ref):
    path = Path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Artwork source fingerprint mismatch for {path}")
    return path


def bind_plan(trace):
    checked({"path": str(GALLERY_RECEIPT), "sha256": GALLERY_SHA})
    receipt = json.loads(GALLERY_RECEIPT.read_text())
    render_plan = checked(receipt["render_plan"])
    renderer = checked(receipt["renderer"])
    plan = json.loads(render_plan.read_text())
    for field in ("meshes", "palette", "studio_shader"):
        checked(plan[field])
    palette = json.loads(Path(plan["palette"]["path"]).read_text())
    cream = next(row for row in palette["schemes"] if row["id"] == "cream")
    model = load_model(MASS)
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)
    origin = np.asarray(json.loads(checked(plan["sources"]["fk"]).read_text())[
        "neutral_runtime_root_offset_m"])
    owners = {model.body(i).name: i for i in range(1, model.nbody)}
    if {row["owner"] for row in plan["objects"]} != owners.keys():
        raise ValueError("Artwork and MuJoCo body coverage differ")
    frame_data = mujoco.MjData(model)

    def transforms(qpos):
        frame_data.qpos[:] = qpos
        mujoco.mj_kinematics(model, frame_data)
        frames = {}
        for owner, i in owners.items():
            matrix = np.eye(4)
            rotation = frame_data.xmat[i].reshape(3, 3) @ neutral.xmat[i].reshape(3, 3).T
            matrix[:3, :3] = rotation
            matrix[:3, 3] = frame_data.xpos[i] - origin - rotation @ (neutral.xpos[i] - origin)
            frames[owner] = matrix.tolist()
        return frames

    # Verify the live articulated model against all 21 body transforms in each original gallery pose.
    for registered in plan["poses"].values():
        for owner, matrix in transforms(registered["qpos"]).items():
            np.testing.assert_allclose(matrix, registered["owner_transforms_m"][owner], atol=1e-14, rtol=0)

    with np.load(trace, allow_pickle=False) as tape:
        q = tape["qpos"]
        raw_phase = tape["phase"]
        phase = np.append(raw_phase, raw_phase[-1] + POLICY_DT)
    if q.shape != (len(phase), model.nq) or not np.isfinite(q).all():
        raise ValueError("Teacher pose/clock contract differs from the pinned model")
    window = np.flatnonzero((phase >= 4.6 - 1e-10) & (phase < 6.6 - 1e-10))
    if not len(window):
        raise ValueError("Teacher trace lacks the registered hold window")
    drop = (model.qpos0[2] - q[:, 2]) * 1000
    low = int(window[np.argmin(np.abs(drop[window] - 197.))])
    samples = {"standing": 0, "brooding_197mm": low, "recovered": len(q) - 1}
    plans = {
        name: {
            "qpos": q[i].tolist(),
            "owner_transforms_m": transforms(q[i]),
            "policy_sample": i,
            "teacher_phase_time_s": float(phase[i]),
            "elapsed_time_s": i * POLICY_DT,
            "root_drop_mm": float(drop[i]),
        }
        for name, i in samples.items()
    }
    plan["sources"]["actual_teacher_trace"] = fingerprint(trace)
    plan["poses"] = plans
    return plan, renderer, {
        "scope": "Recorded teacher pose visualization using exact CAD artwork",
        "original_gallery_receipt": fingerprint(GALLERY_RECEIPT),
        "original_showcase_plan": fingerprint(render_plan),
        "cad_sources": {k: plan["sources"][k] for k in ("step", "occurrence_catalog", "mci")},
        "meshes": plan["meshes"],
        "mesh_groups": len(plan["objects"]),
        "triangles": sum(row["triangle_count"] for row in plan["objects"]),
        "articulated_bodies": len(owners),
        "renderer": fingerprint(renderer),
        "palette": plan["palette"],
        "studio_shader": plan["studio_shader"],
        "finish": cream["id"],
        "theme_hex": plan["showcase_finish"]["theme_hex"]["cream"],
        "teacher_trace": fingerprint(trace),
        "runtime_identity": source_identity(MASS)["robot.xml"],
        "pose_selection": "Initial stand, closest 197 mm root drop in registered hold, final recovered stand",
        "poses": {name: {k: v for k, v in row.items() if k != "owner_transforms_m"}
                  for name, row in plans.items()},
    }


def contact_sheet(output, poses, width):
    names = {"standing": "Initial stand", "brooding_197mm": "Low hold", "recovered": "Recovered stand"}
    label = ImageFont.truetype("DejaVuSans.ttf", 26)
    caption = ImageFont.truetype("DejaVuSans.ttf", 19)
    sheet = Image.new("RGB", (width * len(poses), width + 79), (245, 244, 242))
    draw = ImageDraw.Draw(sheet)
    for i, (name, pose) in enumerate(poses.items()):
        with Image.open(output / f"cream__{name}__{VIEW}.png") as frame:
            if frame.size != (width, width):
                raise ValueError(f"Unexpected render dimensions for {name}")
            sheet.paste(frame.convert("RGB"), (i * width, 0))
        x = i * width + 19
        draw.text((x, width + 10), names[name], fill="#242427", font=label)
        draw.text((x, width + 48), f'{pose["elapsed_time_s"]:.2f} s elapsed'
                  f'  ·  {pose["root_drop_mm"]:.1f} mm root drop', fill="#414146", font=caption)
    destination = output / "goose_r3_teacher_appearance.jpg"
    sheet.save(destination, quality=93, subsampling=0)
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_teacher/light_cold.npz")
    parser.add_argument("--out", type=Path, default=OUTPUT / "appearance_replay")
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    opts = parser.parse_args()
    blender = opts.blender or STUDIO_LAUNCHER
    if not blender.is_file():
        on_path = shutil.which("blender")
        if opts.blender or on_path is None:
            parser.error("Supply the Blender 4.0.2 executable with --blender")
        blender = Path(on_path)
    output = opts.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan, renderer, report = bind_plan(opts.teacher.resolve())
    plan_path = output / "replay_plan.json"
    write_json(plan_path, plan)
    command = [
        str(blender.resolve()), "-b", "--factory-startup", "--python-exit-code", "2", "--python", str(renderer),
        "--", "--plan", str(plan_path), "--registered-review", "--engine", "CYCLES", "--device", "CPU",
        "--output-dir", str(output), "--color", "cream", "--view", VIEW, "--width", str(opts.width),
        "--samples", str(opts.samples), "--threads", str(opts.threads),
    ]
    log_path = output / "render.log"
    start = perf_counter()
    with log_path.open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "OMP_NUM_THREADS": str(opts.threads),
                            "OPENBLAS_NUM_THREADS": str(opts.threads), "CUDA_VISIBLE_DEVICES": ""})
    receipt = json.loads((output / "render_receipt.json").read_text())
    if receipt["engine"] != "CYCLES" or receipt["device"] != "CPU" or len(receipt["images"]) != 3:
        raise ValueError("Expected exactly three CPU Cycles renders")
    for row in receipt["images"]:
        checked(row["image"])
    sheet = contact_sheet(output, report["poses"], opts.width)
    write_json(output / "provenance.json", {
        **report,
        "replay_plan": fingerprint(plan_path),
        "render_receipt": fingerprint(output / "render_receipt.json"),
        "contact_sheet": fingerprint(sheet),
        "render_seconds": perf_counter() - start,
    })
    print(sheet)


if __name__ == "__main__":
    main()
