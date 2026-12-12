"""Seed 17 Cassie-style Goose native evaluation campaign."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
from itertools import product
import json
import math
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import traceback
from uuid import uuid4

from .fast_campaign import atomic_text


SEED = 17
MASSES = ("light", "heavy")
THERMAL = (False, True)
ANCHOR = (.70, 1.60, .050)


def start_cases(split, scene, count):
    """Pair parameters on the same starts and keep scene cohorts independent."""
    if count % 4:
        raise ValueError("Start count must balance the four mass/thermal combinations")
    split_seed = {"dev": 170_000, "holdout": 710_000}[split]
    split_seed += {"flat": 0, "mild": 1_000, "moderate": 2_000}[scene]
    conditions = list(product(MASSES, THERMAL)) * (count // 4)
    return [
        {
            "id": f"{split}:{scene}:{mass}:{'hot' if hot else 'cold'}:{index:02d}",
            "scene": scene if scene == "flat" else f"cassie-{scene}-{split_seed + 20_000 + index}",
            "mass": mass,
            "hot": hot,
            "seed": split_seed + index,
        }
        for index, (mass, hot) in enumerate(conditions)
    ]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def _job(payload):
    actor, start, params, duration, trace = payload
    from .cassie_eval import run_case

    try:
        return run_case(actor, start, *params, duration_s=duration, trace_path=trace)
    except (RuntimeError, ValueError, OSError, FloatingPointError) as exc:
        return {
            **start,
            "safe": False,
            "pass": False,
            "first_failure": f"{type(exc).__name__}: {exc}",
            "error": traceback.format_exc(limit=8),
            "costs": None,
        }


def _independent_replay(trace_path):
    from .cassie_eval import replay_trace

    return replay_trace(trace_path)


def _strict(row, speed):
    return (
        bool(row["safe"])
        and row.get("speed_m_s") is not None
        and abs(row["speed_m_s"] - speed) <= .0500000001
        and row.get("clean_streak", 0) >= 8
    )


class Campaign:
    def __init__(self, actor, output, workers, command):
        self.actor = actor.resolve(strict=True)
        self.output = output
        self.workers = workers
        self.command = command
        self.actor_sha256 = sha256(self.actor)
        self.completed = 0
        self.state = {}
        self.pool = None
        self.run_id = uuid4().hex

    def progress(self, stage, **details):
        now = datetime.now(timezone.utc).isoformat()
        self.state = {
            "seed": SEED,
            "run_id": self.run_id,
            "actor": str(self.actor),
            "actor_sha256": self.actor_sha256,
            "command": self.command,
            "stage": stage,
            "completed_cases": self.completed,
            "updated_at": now,
            **details,
        }
        write_json(self.output / "state.json", self.state)
        print(f"{now} {stage} {self.completed} {details}", flush=True)

    def evaluate_batches(self, stage, groups, duration):
        jobs = [
            (self.actor, start, params, duration, None)
            for _, params, starts in groups
            for start in starts
        ]
        self.progress(stage, cases_in_stage=len(jobs))
        rows = self.pool.map(_job, jobs) if self.pool else map(_job, jobs)
        with (self.output / "cases.jsonl").open("a", encoding="utf8", buffering=1) as receipt:
            for name, params, starts in groups:
                group_rows = []
                for start in starts:
                    row = evaluate_receipt(next(rows), start, params)
                    group_rows.append(row)
                    receipt.write(json.dumps({
                        "actor_sha256": self.actor_sha256,
                        "run_id": self.run_id,
                        "stage": stage,
                        "group": name,
                        "duration_s": duration,
                        **row,
                    }, allow_nan=False) + "\n")
                    self.completed += 1
                self.progress(stage, last_group=name, cases_in_stage=len(jobs))
                yield name, params, group_rows


def evaluate_receipt(result, start, params):
    if any(result.get(key) != start[key] for key in ("id", "scene", "mass", "hot")):
        raise ValueError(f"Native evaluator returned mismatched identity for {start['id']}")
    return {
        **result,
        "start_seed": start["seed"],
        "command_m_s": params[0],
        "frequency_hz": params[1],
        "hint_s": params[2],
        "strict": _strict(result, params[0]),
    }


SPEEDS_MM_S = range(700, 1351, 50)
FREQUENCIES = tuple(f / 10 for f in range(12, 25, 2))
HINTS_S = (.025, .050, .075)
SCENES = ("flat", "mild", "moderate")


def screen_group(params, rows):
    eligible = [row for row in rows if row["strict"]]
    cost_rows = [row["costs"] for row in eligible]
    complete_costs = all(
        isinstance(cost, (tuple, list)) and len(cost) == 4
        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in cost)
        for cost in cost_rows
    )
    return {
        "params": params,
        "strict_passes": len(eligible),
        "trials": len(rows),
        "safe": sum(bool(row["safe"]) for row in rows),
        "cost_means": [math.fsum(values) / len(eligible) for values in zip(*cost_rows)]
        if len(eligible) >= 7 and complete_costs else None,
    }


def rank_screens(rows):
    eligible = [row for row in rows if row["cost_means"] is not None]
    rank_maps = [
        {value: index for index, value in enumerate(sorted(set(values)), start=1)}
        for values in zip(*(row["cost_means"] for row in eligible))
    ]
    ranked = []
    for row in eligible:
        ranks = [ranks[value] for ranks, value in zip(rank_maps, row["cost_means"], strict=True)]
        ranked.append({**row, "ranks": ranks, "rank_total": sum(ranks)})
    return sorted(ranked, key=lambda row: (row["rank_total"], *row["params"][1:]))


def param_name(params):
    speed, frequency, hint = params
    return f"{speed:.3f}-{frequency:.1f}-{round(hint * 1000):02d}"


def midpoint(speeds, admitted):
    if not admitted:
        return None
    higher = [speed for speed in speeds if speed > max(admitted)]
    return (max(admitted) + min(higher)) / 2 if higher else None


def run_grid(campaign):
    speeds = [speed / 1000 for speed in SPEEDS_MM_S]
    flat = start_cases("dev", "flat", 8)
    rough = {scene: start_cases("dev", scene, 8) for scene in SCENES[1:]}

    def flat_screen(speed_list):
        groups = [(param_name(params), params, flat) for params in product(speed_list, FREQUENCIES, HINTS_S)]
        screens = {speed: [] for speed in speed_list}
        for _, params, rows in campaign.evaluate_batches("grid-flat", groups, 12.):
            screens[params[0]].append(screen_group(params, rows))
        return screens

    def rough_screen(screens):
        ranked = {speed: rank_screens(rows) for speed, rows in screens.items()}
        groups = [
            (f"{param_name(row['params'])}:{scene}", row["params"], starts)
            for rows in ranked.values() for row in rows[:3] for scene, starts in rough.items()
        ]
        evaluated = {}
        for name, params, rows in campaign.evaluate_batches("grid-rough", groups, 12.):
            evaluated[name] = screen_group(params, rows)
        accepted = {}
        for speed, rows in ranked.items():
            for row in rows[:3]:
                name = param_name(row["params"])
                if all(evaluated[f"{name}:{scene}"]["strict_passes"] >= 7 for scene in rough):
                    accepted[speed] = row["params"]
                    break
        return ranked, evaluated, accepted

    screens = flat_screen(speeds)
    ranked, evaluated, admitted = rough_screen(screens)
    refined = midpoint(speeds, admitted)
    if refined is not None:
        extra = flat_screen([refined])
        extra_ranked, extra_evaluated, extra_admitted = rough_screen(extra)
        screens.update(extra)
        ranked.update(extra_ranked)
        evaluated.update(extra_evaluated)
        admitted.update(extra_admitted)

    receipt = {
        "seed": SEED,
        "run_id": campaign.run_id,
        "actor_sha256": campaign.actor_sha256,
        "flat": screens,
        "ranked": ranked,
        "rough": evaluated,
        "admitted": admitted,
        "midpoint_evaluated_m_s": refined,
        "best": admitted[max(admitted)] if admitted else None,
        "anchor": admitted.get(.70, ANCHOR),
        "anchor_dev_admitted": .70 in admitted,
    }
    write_json(campaign.output / "grid.json", receipt)
    return receipt


def paired_check(low, high, field, threshold, directions):
    from statistics import median

    deltas = [
        high_row[field] - low_row[field]
        for low_row, high_row in zip(low, high, strict=True)
        if low_row["id"] == high_row["id"] and low_row["safe"] and high_row["safe"]
        and low_row.get(field) is not None and high_row.get(field) is not None
    ]
    delta = median(deltas) if deltas else None
    positive = sum(value > 0 for value in deltas)
    return {
        "deltas": deltas,
        "median_delta": delta,
        "positive_pairs": positive,
        "pass": len(deltas) >= directions and positive >= directions
        and delta is not None and delta >= threshold,
    }


def race_gait_hit(row):
    speed = row.get("speed_m_s")
    return bool(
        row["safe"] and row.get("run_complete") and speed is not None
        and speed >= .70 and row.get("clean_streak", 0) >= 8
    )


def publish_progress(campaign, command, groups, report):
    rows = [(name, row) for name, batch in groups.items() for row in batch]
    complete = [
        row["speed_m_s"] for _, row in rows
        if row.get("run_complete") and row.get("speed_m_s") is not None
    ]
    safe_speeds = [
        row["speed_m_s"] for _, row in rows
        if row["safe"] and row.get("run_complete") and row.get("speed_m_s") is not None
    ]
    partial = sum(
        row.get("speed_m_s") is not None and not row.get("run_complete") for _, row in rows
    )
    hits = [(name, row) for name, row in rows if race_gait_hit(row)]
    hit = min(hits, key=lambda entry: (entry[1]["id"], entry[0]), default=None)
    path = campaign.output / f"{command}.json"
    report.update(
        schema="goose-cassie-screen-v1",
        seed=SEED, duration_s=12.,
        trials=len(rows), safe_count=sum(bool(row["safe"]) for _, row in rows),
        run_complete_count=sum(bool(row.get("run_complete")) for _, row in rows),
        completed_speed_count=len(complete), max_speed_m_s=max(complete, default=None),
        max_safe_speed_m_s=max(safe_speeds, default=None), partial_speeds_excluded=partial,
        max_clean_streak=max((row.get("clean_streak", 0) for _, row in rows), default=0),
        max_safe_clean_streak=max(
            (row.get("clean_streak", 0) for _, row in rows if row["safe"]), default=0,
        ),
        case_results=groups, hit_count=len(hits), first_hit=None,
    )
    if hit is not None:
        group, row = hit
        report["first_hit"] = {"group": group, "case": row}
    write_json(path, report)
    if hit is not None:
        report["first_hit"]["evidence"] = capture_first_hit(campaign, command, group, row)
        write_json(path, report)
    return report


def run_progress(campaign):
    starts = start_cases("dev", "flat", 8)
    rows = {
        name: cases for name, _, cases in campaign.evaluate_batches(
            "progress", [("anchor", (.80, 1.6, .050), starts)], 12.,
        )
    }
    return publish_progress(campaign, "progress", rows, {
        "actor_sha256": campaign.actor_sha256, "run_id": campaign.run_id,
    })


def run_milestone(campaign):
    starts = start_cases("dev", "flat", 8)
    params = {
        "frequency_low": (.80, 1.4, .050),
        "frequency_high": (.80, 1.8, .050),
        "flight_low": (.80, 1.6, .025),
        "flight_high": (.80, 1.6, .075),
    }
    rows = {
        name: cases for name, _, cases in campaign.evaluate_batches(
            "milestone", [(name, pair, starts) for name, pair in params.items()], 12.
        )
    }
    frequency = paired_check(rows["frequency_low"], rows["frequency_high"], "touchdown_hz", .20, 7)
    flight = paired_check(rows["flight_low"], rows["flight_high"], "median_flight_ms", 5., 6)
    report = {
        "actor_sha256": campaign.actor_sha256,
        "run_id": campaign.run_id,
        "frequency": frequency,
        "flight": flight,
        "pass": frequency["pass"] and flight["pass"],
    }
    return publish_progress(campaign, "milestone", rows, report)


def capture_first_hit(campaign, command, group, row):
    start = {key: row[key] for key in ("id", "scene", "mass", "hot")}
    start["seed"] = row["start_seed"]
    params = tuple(row[key] for key in ("command_m_s", "frequency_hz", "hint_s"))
    output = campaign.output / f"{command}_first_hit" / campaign.actor_sha256[:16]
    output.mkdir(parents=True, exist_ok=True)
    trace = output / "trace.npz"
    trace.unlink(missing_ok=True)
    campaign.progress("recording-first-hit", group=group, case_id=start["id"])
    rerun = evaluate_receipt(_job((campaign.actor, start, params, 12., trace)), start, params)
    campaign.completed += 1
    evidence = {
        "result": rerun, "confirmed": race_gait_hit(rerun),
        "trace": str(trace) if trace.is_file() else None,
        "trace_sha256": sha256(trace) if trace.is_file() else None,
    }
    write_json(output / "evidence.json", evidence)
    if not trace.is_file() or not evidence["confirmed"]:
        return evidence
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
            evidence["determinism"] = executor.submit(_independent_replay, trace).result()
    except Exception as exc:
        evidence["determinism"] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
    write_json(output / "evidence.json", evidence)
    camera = output / "side_1x.mp4"
    side = subprocess.run(
        [sys.executable, "-m", "experiments.goose_v03_ppo.media",
         "--trace", str(trace), "--output", str(camera), "--mass", start["mass"],
         "--condition", "hot" if start["hot"] else "cold",
         "--label", "Goose seed 17 | 12 s development screen | 1x"],
        capture_output=True, text=True, check=False,
    )
    evidence["side"] = (
        {"video": str(camera), "receipt": str(camera.with_suffix(".json"))}
        if side.returncode == 0 else {"error": side.stderr[-2000:]}
    )
    try:
        evidence["feet"] = render_first_eight(trace, output, start["mass"])
    except Exception as exc:
        evidence["feet"] = {"error": f"{type(exc).__name__}: {exc}"}
    write_json(output / "evidence.json", evidence)
    return evidence


def render_first_eight(trace_path, output, mass):
    """Render native solved contacts and their input poses, one frame per solve."""
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    from .cassie_eval import score_transfers
    from .plant import PHYSICS_DT, load_model

    model = load_model(mass)
    torso_mass = float(model.body_subtreemass[model.body("torso").id])
    with np.load(trace_path, allow_pickle=False) as source:
        events = score_transfers(source, torso_mass, 10., 22.)["events"]
        chosen = []
        for event in events:
            if event["clean"]:
                chosen.append(event)
                if len(chosen) == 8:
                    break
            else:
                chosen.clear()
        if len(chosen) != 8:
            raise ValueError("Trace has no matching eight consecutive clean transfers")
        time = source["time"]
        lo = int(np.searchsorted(time, chosen[0]["time_s"] - .25))
        hi = int(np.searchsorted(time, chosen[-1]["time_s"] + .18, side="right"))
        samples = tuple(source[key][lo:hi] for key in ("time", "pre_qpos", "foot_force", "clearance"))
    if not np.allclose(np.diff(samples[0]), PHYSICS_DT, atol=1e-8, rtol=0):
        raise ValueError("Expected continuous native samples")
    data = mujoco.MjData(model)
    feet = [model.site(f"{side}_foot_center").id for side in ("left", "right")]
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 90, -4, .70
    width, height, fps = 512, 384, 25
    video = output / "feet_8x_slow.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-threads", "1", str(video)],
        stdin=subprocess.PIPE,
    )
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for now, pose, force, clearance in zip(*samples, strict=True):
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                midpoint = data.site_xpos[feet].mean(axis=0)
                camera.lookat[:] = [midpoint[0], midpoint[1], .095]
                renderer.update_scene(data, camera=camera)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, width, 39), fill=(12, 18, 25))
                draw.text((10, 5), f"First eight clean transfers | 8x slow | {now:.3f} s")
                draw.text(
                    (10, 21),
                    f"L {force[0]:6.1f} N / {clearance[0]*1000:+5.1f} mm   "
                    f"R {force[1]:6.1f} N / {clearance[1]*1000:+5.1f} mm",
                )
                encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed encoding the native contact clip")
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    decoded_frames = int(probe.stdout.strip())
    if decoded_frames != hi - lo:
        raise ValueError("Decoded clip does not contain one frame per native solve")
    receipt = {
        "video": str(video), "video_sha256": sha256(video), "source": str(trace_path),
        "source_sha256": sha256(trace_path), "events": chosen, "native_dt_s": PHYSICS_DT,
        "sample_range": [lo, hi], "decoded_frames": decoded_frames,
        "display_fps": fps, "slowdown": 1 / (PHYSICS_DT * fps),
    }
    write_json(output / "feet_receipt.json", receipt)
    return receipt


def formal_groups(points):
    groups = []
    for point, params in points:
        for scene, mass, hot in product(SCENES, MASSES, THERMAL):
            name = f"{point}:{scene}:{mass}:{'hot' if hot else 'cold'}"
            starts = [
                start for start in start_cases("holdout", scene, 80)
                if start["mass"] == mass and start["hot"] == hot
            ]
            groups.append((name, params, starts))
    return groups


def formal_pass(row):
    return bool(row["pass"] and row["strict"] and row["stop_pass"])


def run_qualification(campaign, grid):
    points = [("anchor", tuple(grid["anchor"]))]
    if grid["best"] is not None and tuple(grid["best"]) != points[0][1]:
        points.append(("best", tuple(grid["best"])))
    groups = formal_groups(points)
    cells = {}
    successful = []
    for name, params, rows in campaign.evaluate_batches("holdout", groups, 60.):
        passed = [row for row in rows if formal_pass(row)]
        cells[name] = {
            "params": params,
            "passed": len(passed),
            "trials": len(rows),
            "pass": len(passed) >= 18,
            "failures": [
                {"id": row["id"], "first_failure": row.get("first_failure")}
                for row in rows if not formal_pass(row)
            ],
        }
        for row in passed:
            if row["scene"] == "flat":
                successful.append((name, params, row))

    point_results = {
        point: {
            "params": params,
            "dev_admitted": point == "best" or grid["anchor_dev_admitted"],
            "pass": all(cell["pass"] for name, cell in cells.items() if name.startswith(point + ":")),
        }
        for point, params in points
    }
    if grid["best"] is not None and tuple(grid["best"]) == points[0][1]:
        point_results["best"] = {**point_results["anchor"], "same_cases_as": "anchor"}

    v01_starts = [
        {"id": f"v01:flat:light:cold:{index:02d}", "scene": "flat", "mass": "light",
         "hot": False, "seed": 910_000 + index}
        for index in range(8)
    ]
    _, _, v01_rows = next(
        campaign.evaluate_batches("v01", [("v01", points[0][1], v01_starts)], 60.)
    )
    v01_speed = [row.get("legacy_speed_m_s") for row in v01_rows]
    v01_complete = sum(bool(row.get("run_complete")) for row in v01_rows)
    v01_mean = (
        math.fsum(v01_speed) / len(v01_rows)
        if v01_complete == len(v01_rows) and all(value is not None for value in v01_speed) else None
    )
    v01_safe = sum(bool(row["safe"]) for row in v01_rows)
    v01_flights = sum(row.get("legacy_alternating_flight_count", 0) >= 3 for row in v01_rows)
    v01 = {
        "trials": len(v01_rows),
        "completed": v01_complete,
        "safe": v01_safe,
        "legacy_flight_passes": v01_flights,
        "cassie_passes": sum(formal_pass(row) for row in v01_rows),
        "mean_speed_m_s": v01_mean,
        "target_mean_m_s": .7241,
        "pass": v01_complete == v01_safe == v01_flights == 8
        and v01_mean is not None and v01_mean >= .7241,
    }
    replay = run_replay(campaign, points, point_results, successful)
    report = {
        "seed": SEED,
        "run_id": campaign.run_id,
        "actor_sha256": campaign.actor_sha256,
        "points": point_results,
        "cells": cells,
        "v01": v01,
        "replay": replay,
    }
    write_json(campaign.output / "qualification.json", report)
    return report


def run_replay(campaign, points, point_results, successful):
    confirmed = [
        entry for entry in successful if point_results[entry[0].split(":", 1)[0]]["pass"]
    ]
    candidates = confirmed or successful
    if candidates:
        name, params, chosen = max(candidates, key=lambda entry: entry[1][0])
        start = {key: chosen[key] for key in ("scene", "mass", "hot")}
        start["seed"] = chosen["start_seed"]
        start["id"] = chosen["id"]
        source = {"group": name, "case_id": chosen["id"], "group_passed": bool(confirmed)}
    else:
        _, params = points[-1]
        start = start_cases("holdout", "flat", 4)[0]
        source = {"case_id": start["id"], "diagnostic": True}

    trace_path = campaign.output / "selected_replay.npz"
    trace_path.unlink(missing_ok=True)
    campaign.progress("selected-replay", source=source)
    result = evaluate_receipt(_job((campaign.actor, start, params, 60., trace_path)), start, params)
    campaign.completed += 1
    replay = {
        "run_id": campaign.run_id,
        "source": source,
        "result": result,
        "trace_path": str(trace_path) if trace_path.is_file() else None,
        "trace_sha256": sha256(trace_path) if trace_path.is_file() else None,
    }
    write_json(campaign.output / "selected_replay.json", replay)
    if not trace_path.is_file():
        return replay
    campaign.progress("independent-action-replay", source=source)
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
            replay["determinism"] = executor.submit(_independent_replay, trace_path).result()
    except Exception as exc:
        replay["determinism"] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
    write_json(campaign.output / "selected_replay.json", replay)
    campaign.progress("rendering-selected-trace", source=source)
    output = campaign.output / "selected_replay.mp4"
    ffmpeg = subprocess.run(
        [sys.executable, "-m", "experiments.goose_v03_ppo.media",
         "--trace", str(trace_path), "--output", str(output), "--mass", start["mass"],
         "--condition", "hot" if start["hot"] else "cold", "--scene", start["scene"],
         "--label", f"Goose seed 17 | {params[0]:.3f} m/s target "
         f"| {'formal run' if formal_pass(result) else 'diagnostic'}"],
        capture_output=True, text=True, check=False,
    )
    replay["media"] = (
        {"video": str(output), "preview": str(output.with_suffix(".jpg")),
         "source_receipt": str(output.with_suffix(".json"))}
        if ffmpeg.returncode == 0 else {"error": ffmpeg.stderr[-2000:]}
    )
    write_json(campaign.output / "selected_replay.json", replay)
    return replay


def load_grid(campaign):
    path = campaign.output / "grid.json"
    if not path.exists():
        return {
            "anchor": ANCHOR,
            "anchor_dev_admitted": False,
            "best": None,
        }
    grid = json.loads(path.read_text())
    if grid.get("actor_sha256") != campaign.actor_sha256 or grid.get("seed") != SEED:
        raise ValueError("Grid receipt belongs to a different actor or experiment seed")
    return grid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("progress", "milestone", "grid", "qualify", "all"))
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    campaign = Campaign(args.actor, output, args.workers, args.command)
    with (output / ".campaign.lock").open("a", encoding="utf8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
            with executor as campaign.pool:
                if args.command == "progress":
                    run_progress(campaign)
                if args.command in ("milestone", "all"):
                    run_milestone(campaign)
                if args.command in ("grid", "all"):
                    run_grid(campaign)
                if args.command in ("qualify", "all"):
                    run_qualification(campaign, load_grid(campaign))
        except (Exception, KeyboardInterrupt) as exc:
            campaign.progress("failed", error=f"{type(exc).__name__}: {exc}")
            raise
        campaign.progress("complete")


if __name__ == "__main__":
    main()
