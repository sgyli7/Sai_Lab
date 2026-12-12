"""Sequential, resumable Goose R3 development training on DGX Spark."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

from .plant import OUTPUT, digest, write_json

MODULE = "experiments.goose_v03_ppo"
STAGES = {
    "squat": (2. / 8., ("squat",)),
    "walk": (4.5 / 8., ("stand", "walk")),
    "run": (1., ("run",)),
}
TARGET_SPEED = {"stand": 0., "walk": .40, "run": .70}
GIB = 1024 ** 3
RESOURCE_INTERVAL = 25.
RANKING_VERSION = 3


def resource_sample():
    sample = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                sample["host_available_bytes"] = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError):
        pass
    try:
        cgroup = next(line.removeprefix("0::") for line in Path("/proc/self/cgroup").read_text()
                      .splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return sample
    root = Path("/sys/fs/cgroup").resolve()
    own = (root / cgroup.lstrip("/")).resolve()
    if not own.is_relative_to(root):
        return sample
    sample["cgroup"] = cgroup
    for key, filename in (("memory_bytes", "memory.current"), ("peak_bytes", "memory.peak"),
                          ("swap_bytes", "memory.swap.current")):
        try:
            sample[key] = int((own / filename).read_text())
        except (OSError, ValueError):
            pass
    try:
        sample["events"] = {key: int(value) for key, value in
                            (line.split() for line in (own / "memory.events").read_text().splitlines())}
    except (OSError, ValueError):
        pass
    return sample


class ResourcePressure(Exception):
    pass


def read(path):
    return json.loads(path.read_text())


def latest(directory):
    files = sorted(directory.glob("update_[0-9][0-9][0-9][0-9][0-9][0-9].pt"))
    return files[-1] if files else None


def update_number(checkpoint):
    return int(checkpoint.stem.removeprefix("update_")) if checkpoint else 0


def export_checkpoint(checkpoint, destination):
    """Rebuild the trained actor on CPU without restoring the training world."""
    import torch
    from tensordict import TensorDict
    from .incremental import ACTION_FIELD, IncrementalActionMap
    from .learn import Config, build_ppo
    from .policy import ActionMap, observation, export_actor

    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = data["task"]
    sample = observation(state["history"][:8], state["command"][:8])
    obs = TensorDict({"actor": sample[:1], "privileged": torch.zeros(1, 1)}, batch_size=[1])
    task = SimpleNamespace(num_envs=1, device=torch.device("cpu"), observe=lambda: obs)
    ppo = build_ppo(task, Config(transitions=4), bc=False)
    ppo.load(data["ppo"], load_cfg={"actor": True}, strict=True)
    contract = data["setup"]["contract"]
    mapper = IncrementalActionMap if ACTION_FIELD in contract else ActionMap
    actions = mapper.from_contract(contract)
    normalization = contract.get("actor_normalization")
    if normalization:
        ppo.actor.obs_normalizer.eps = normalization["epsilon"]
    error = export_actor(ppo.actor, actions, destination, sample)
    write_json(destination.with_suffix(".json"), {
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
        "checkpoint_update": data["iteration"], "contract": contract,
        "onnx_sha256": digest(destination), "onnx_torch_max_abs_rad": error,
    })


def walk_velocity(report):
    """Return the measured two-component commanded walk segment, if recorded."""
    value = (report.get("walk") or {}).get("actual_velocity_m_s")
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(type(component) in (int, float) and isfinite(component) for component in value)):
        return value
    return None


def locomotion_admission(report):
    """Return whether motion evidence is available and passes the added gates."""
    mode = report["mode"]
    if mode not in ("walk", "run"):
        return True, True
    result = report.get(mode) or {}
    gait = ((result.get("walking_support") or {}).get("pass") if mode == "walk"
            else result.get("sustained_flight"))
    scene = (report.get("scene") or {}).get("id", "flat")
    if scene != "flat":
        rough = report.get("rough_supported_physics_steps_during_motion")
        if type(rough) is not int or rough <= 0:
            return False, False
    return type(gait) is bool, gait is True


def score(report):
    """Return a diagnostic screen and an ordered development rank."""
    mode, diag = report["mode"], report["diagnostics"]
    safety = bool(report["safety"]["pass"]) and not report.get("rollout_error")
    upright = diag["min_torso_upright"]
    contact = -diag["max_forbidden_force_n"]
    if mode == "squat":
        squat = report["squat"]
        com = squat.get("com_above_floor_mm", (0., 0.))
        depth = squat.get("depth_mm", (0., 0.))
        yaw = squat.get("neck_yaw_deg", (0., 0.))
        depth_error = max(abs(point - 197.5) for point in com)
        depth_error += max(abs(point - 195.) for point in depth)
        yaw_error = abs(yaw[0] + 15.) + abs(yaw[1] - 15.)
        metrics = (squat.get("hold_substeps", 0), bool(squat.get("last_second_stable")),
                   -depth_error, -yaw_error)
        screen = bool(squat["pass"])
    elif mode == "walk":
        velocity = walk_velocity(report)
        if velocity is None:
            return False, None
        metrics = (-abs(velocity[0] - TARGET_SPEED[mode]), -abs(velocity[1]))
        screen = bool(report["walk"].get("pass") and (report.get("stop") or {}).get("pass"))
    else:
        speed = abs(diag["forward_m_s"] - TARGET_SPEED[mode])
        drift = abs(diag["lateral_m_s"])
        metrics = (-speed, -drift)
        screen = bool(report.get(mode, {}).get("pass"))
        if mode == "stand":
            screen &= upright >= .99
        if mode == "run":
            run = report["run"]
            screen = bool(run["pass"] and report.get("stop", {}).get("pass"))
            measured_speed = run.get("speed_m_s", 0.)
            metrics = (len(run.get("flight_episodes", [])), -abs(measured_speed - TARGET_SPEED[mode]), -drift)
    _, gait_admitted = locomotion_admission(report)
    return safety and screen and gait_admitted, [safety, upright >= .90, contact, *metrics, upright]


def summarize_report(report, mode):
    diagnostic = report.get("diagnostics", {})
    velocity = walk_velocity(report)
    return {
        "mode": mode, "safety": bool(report.get("safety", {}).get("pass")) and not report.get("rollout_error"),
        "error": report.get("rollout_error") or report.get("error"),
        "forward_m_s": diagnostic.get("forward_m_s"),
        "commanded_segment_m_s": ((report.get("run") or {}).get("speed_m_s")
                                   if mode == "run" else velocity[0] if velocity else None),
        "commanded_segment_lateral_m_s": velocity[1] if velocity else None,
        "lateral_m_s": diagnostic.get("lateral_m_s"),
        "upright": diagnostic.get("min_torso_upright"),
        "forbidden_force_n": diagnostic.get("max_forbidden_force_n"),
        "squat_hold_steps": (report.get("squat") or {}).get("hold_substeps"),
        "run_flights": (len((report.get("run") or {}).get("flight_episodes", [])) if mode == "run" else None),
    }


def primary_first(stage, modes, values):
    """Sort paired main-skill cases worst first, followed by regression checks."""
    if stage not in ("walk", "run"):
        return list(values)
    paired = list(zip(modes, values, strict=True))
    return sorted(value for mode, value in paired if mode == stage) + [
        value for mode, value in paired if mode != stage]


def behavior_progress(modes, metrics, screens, stage=None):
    """Track progress in physical increments when applying the stall budget."""
    values = []
    for mode, summary, passed in zip(modes, metrics, screens, strict=True):
        if mode == "squat":
            step = (summary["squat_hold_steps"] or 0) // 40
        elif mode in ("walk", "run"):
            speed = summary["commanded_segment_m_s"]
            step = int(max(0., min(TARGET_SPEED[mode], speed)) / .025) if speed is not None else -1
        else:
            step = 0
        values.append([bool(passed), summary.get("scoreable", True), summary["safety"], step,
                       min(3, summary["run_flights"] or 0)])
    return primary_first(stage, modes, values)


def assess_reports(stage, cases, reports):
    """Score exactly the prescribed flat and terrain reports for a candidate."""
    if not cases or len(cases) != len(reports):
        raise ValueError("Expected one report for every prescribed evaluation case")
    metrics, screens, ranks, promotion_evidence = [], [], [], []
    for (mode, scene), report in zip(cases, reports, strict=True):
        if report.get("mode") != mode or (report.get("scene") or {}).get("id", "flat") != (scene or "flat"):
            raise ValueError(f"Expected {mode} report on {scene or 'flat'}")
        summary = summarize_report(report, mode)
        if scene:
            summary["mode"] += f" ({scene})"
        screen, rank = score(report) if report.get("sample_count") else (False, None)
        summary["scoreable"] = rank is not None
        promotion_evidence.append(locomotion_admission(report)[0])
        screens.append(bool(screen))
        ranks.append(rank)
        metrics.append(summary)
    modes = [mode for mode, _ in cases]
    scoreable = [[rank is not None, rank or []] for rank in ranks]
    selection_eligible = all(rank is not None for mode, rank in zip(modes, ranks, strict=True)
                             if mode == stage or stage not in ("walk", "run"))
    return {"ranking_version": RANKING_VERSION, "rank": ranks, "metrics": metrics,
            "comparison_rank": primary_first(stage, modes, scoreable),
            "behavior_progress": behavior_progress(modes, metrics, screens, stage),
            "selection_eligible": selection_eligible,
            "promotion_evidence_complete": all(promotion_evidence),
            "development_screen": all(screens)}


def candidate_key(result):
    return result["development_screen"], result["comparison_rank"]


def reassess_checkpoint(stage, cases, candidate):
    reports = [read(Path(path)) for path in candidate["reports"]]
    assessed = assess_reports(stage, cases, reports)
    rise = candidate.get("seeded_rise_development") or {}
    if "passed" in rise:
        assessed["behavior_progress"].append([rise["passed"], rise["safe_rise_10mm"]])
    return candidate | assessed


def warm_start_eligible(candidate, allow_safe_regression=False):
    """Use new screen semantics for retained warm-start receipts."""
    if candidate.get("ranking_version") != RANKING_VERSION:
        try:
            reports = [read(Path(path)) for path in candidate["reports"]]
            cases = [(report["mode"], (report.get("scene") or {}).get("id", "flat")) for report in reports]
            assessed = assess_reports(None, cases, reports)
        except (OSError, ValueError, KeyError, TypeError):
            return False
    else:
        assessed = candidate
    return assessed["development_screen"] or (
        allow_safe_regression and assessed.get("promotion_evidence_complete", False)
        and all(rank is not None and rank[0] for rank in assessed["rank"]))


def display_metrics(summary):
    values = [f"{summary['mode']} safety {'pass' if summary['safety'] else 'fail'}"]
    for key, label, fmt in (
        ("forward_m_s", "forward", ".3f"), ("lateral_m_s", "lateral", ".3f"),
        ("upright", "upright", ".3f"), ("forbidden_force_n", "forbidden force N", ".2f"),
        ("squat_hold_steps", "hold steps", "d"), ("run_flights", "flights", "d"),
    ):
        if summary[key] is not None:
            values.append(f"{label} {summary[key]:{fmt}}")
    if summary["error"]:
        values.append(summary["error"])
    return ", ".join(values)


class Round:
    def __init__(self, args, lock_fd):
        self.args = args
        self.lock_fd = lock_fd
        self.receipt = args.output / "round1.json"
        self.budget = args.hours * 3600
        stand_stage = {"stand": (.060, ("stand",))} if args.stand_first else {}
        normal_stages = {**stand_stage, **STAGES}
        if args.defer_squat:
            self.stages = {**stand_stage, "walk": (.3725, STAGES["walk"][1]),
                           "run": (.81, STAGES["run"][1]), "squat": (1., STAGES["squat"][1])}
        else:
            self.stages = normal_stages
        def deadlines(stages):
            return {stage: share * self.budget for stage, (share, _) in stages.items()}

        config = {"budget_seconds": self.budget, "backend": args.backend, "device": args.device,
                  "num_envs": args.num_envs, "seed": args.seed, "teacher": str(args.teacher),
                  "stable_stance": args.stable_stance,
                  "squat_bank": str(args.squat_bank) if args.squat_bank else None,
                  "stage_deadline_seconds": deadlines(self.stages)}
        if args.defer_squat:
            config["defer_squat"] = True
        self.state = read(self.receipt) if self.receipt.exists() else {
            "configuration": config, "elapsed_seconds": 0., "stages": {}, "history": [],
            "qualification": "Development diagnostics only. Held-out qualification is separate.",
        }
        prior = self.state["configuration"]
        terrain = ({"train": args.terrain, "evaluate": args.terrain_eval} if args.terrain else None)
        previous_terrain = prior.get("terrain")
        move = None
        if args.move_bank:
            manifest = args.move_bank
            data = read(manifest)
            bank = Path(data["reset_bank"]).resolve(strict=True)
            bank_sha = digest(bank)
            if data["reset_bank_sha256"] != bank_sha:
                raise ValueError("Incremental reset bank differs from the selected manifest")
            move = {"bank": str(bank), "sha256": bank_sha, "manifest": str(manifest),
                    "manifest_sha256": digest(manifest), "gait_bank_probability": .75}
        previous_move = prior.get("incremental_move")
        squat_incremental = None
        self.squat_requested_ramp = False
        if manifest := args.squat_incremental_manifest:
            data = read(manifest)
            self.squat_requested_ramp = bool(data.get("requested_depth_profile"))
            bank = Path(data["reset_bank"]).resolve(strict=True)
            bank_sha = digest(bank)
            if data.get("profile") != "squat" or bank_sha != data["reset_bank_sha256"]:
                raise ValueError("Incremental squat manifest profile or reset bank identity differs")
            squat_incremental = {"bank": str(bank), "sha256": bank_sha, "manifest": str(manifest),
                                 "manifest_sha256": digest(manifest), "gait_bank_probability": .75}
        previous_squat_incremental = prior.get("incremental_squat")
        legacy = ({"path": str(args.squat_legacy_trainer), "sha256": digest(args.squat_legacy_trainer)}
                  if args.squat_legacy_trainer else None)
        previous_legacy = prior.get("squat_legacy_trainer")
        optional = ("terrain", "incremental_move", "incremental_squat", "squat_legacy_trainer")
        core = {key: value for key, value in prior.items() if key not in optional}
        core.setdefault("stable_stance", False)
        core.setdefault("squat_bank", None)
        defer_now = bool(args.defer_squat and not core.get("defer_squat") and self.receipt.exists())
        if defer_now and core["stage_deadline_seconds"] == deadlines(normal_stages):
            core.update(defer_squat=True, stage_deadline_seconds=config["stage_deadline_seconds"])
        if (core != config or (previous_terrain is not None and previous_terrain != terrain)
            or (previous_move is not None and previous_move != move
                and (not args.replace_move or move is None))
            or (previous_squat_incremental is not None and previous_squat_incremental != squat_incremental
                and (not args.replace_squat or squat_incremental is None))
            or (previous_legacy is not None and previous_legacy != legacy)):
            raise ValueError("Resume with the original options and budget")
        if defer_now:
            squat = self.state["stages"].get("squat", {})
            self.state["squat_deferral"] = {
                "elapsed_seconds": self.state["elapsed_seconds"],
                "previous_status": squat.get("status"), "previous_reason": squat.get("reason"),
                "previous_deadlines": prior["stage_deadline_seconds"],
            }
            if squat.get("status") in ("allocation used", "stalled", "blocked"):
                squat.pop("status", None)
                squat.pop("reason", None)
        self.terrain = terrain
        self.terrain_epoch = (sha256(json.dumps(terrain, sort_keys=True).encode()).hexdigest()[:10]
                              if terrain else None)
        if terrain:
            if previous_terrain is None and self.receipt.exists():
                old_stages = self.state["stages"]
                previous = {stage: old_stages.pop(stage) for stage in ("walk", "run") if stage in old_stages}
                self.state.setdefault("terrain_migrations", []).append({
                    "elapsed_seconds": self.state["elapsed_seconds"],
                    "from": "flat", "to": terrain, "prior_locomotion": previous,
                })
            config["terrain"] = terrain
        self.move = move
        self.move_epoch = (sha256(json.dumps({"terrain": terrain, "move": move},
                                             sort_keys=True).encode()).hexdigest()[:10] if move else None)
        if move:
            if previous_move != move and self.receipt.exists():
                stages = self.state["stages"]
                previous = {stage: stages.pop(stage) for stage in ("walk", "run") if stage in stages}
                self.state.setdefault("move_migrations", []).append({
                    "elapsed_seconds": self.state["elapsed_seconds"],
                    "from": previous_move or "absolute target",
                    "to": move, "prior_locomotion": previous,
                })
            config["incremental_move"] = move
        self.squat_incremental = squat_incremental
        if squat_incremental:
            if previous_squat_incremental != squat_incremental and self.receipt.exists():
                previous = self.state["stages"].pop("squat", {})
                self.state.setdefault("squat_migrations", []).append({
                    "elapsed_seconds": self.state["elapsed_seconds"],
                    "from": previous_squat_incremental or "absolute target",
                    "to": squat_incremental, "prior_squat": previous,
                })
            config["incremental_squat"] = squat_incremental
        self.legacy_trainer = legacy
        if legacy:
            if previous_legacy is None and self.receipt.exists():
                squat = self.state["stages"].get("squat", {})
                if squat.get("status") == "blocked":
                    self.state["previous_squat_blocker"] = squat.pop("reason", None)
                    squat.pop("status")
            config["squat_legacy_trainer"] = legacy
        self.state["configuration"] = config
        self.elapsed = self.state["elapsed_seconds"]
        self.pressure_since = None
        self.oom_kills = None

    def monitor_resources(self, stage):
        sample = resource_sample()
        sample["stage"] = stage
        self.state["resources"] = sample
        with (self.args.output / "resources.jsonl").open("a") as log:
            log.write(json.dumps(sample) + "\n")
        print(json.dumps({"event": "resources", **sample}), flush=True)
        oom = sample.get("events", {}).get("oom_kill")
        if oom is not None:
            if self.oom_kills is not None and oom > self.oom_kills:
                raise ResourcePressure("Training cgroup recorded an OOM kill. Reduce the worker pool before resuming.")
            self.oom_kills = oom
        low_host = sample.get("host_available_bytes", 12 * GIB) < 12 * GIB
        high_own = sample.get("memory_bytes", 0) > 22 * GIB
        now = monotonic()
        if not (low_host or high_own):
            self.pressure_since = None
        elif self.pressure_since is None:
            self.pressure_since = now
        elif now - self.pressure_since >= 2 * RESOURCE_INTERVAL:
            raise ResourcePressure("Memory pressure persisted for 50 seconds. "
                                   "Reduce the worker pool or free host memory before resuming.")

    def directory(self, stage):
        if self.squat_incremental and stage == "squat":
            return self.args.output / f"squat_incremental_{self.squat_incremental['manifest_sha256'][:10]}"
        if self.move and stage in ("walk", "run"):
            return self.args.output / f"{stage}_incremental_{self.move_epoch}"
        if self.terrain and stage in ("walk", "run"):
            return self.args.output / f"{stage}_terrain_{self.terrain_epoch}"
        return self.args.output / stage

    def publish(self, status, elapsed=None, **details):
        self.state.update(status=status, elapsed_seconds=self.elapsed if elapsed is None else elapsed,
                          **details)
        write_json(self.receipt, self.state)
        lines = ["# Goose V0.3 R3 training round", "",
                 f"**{status}** · {self.state['elapsed_seconds'] / 3600:.2f} / {self.budget / 3600:g} hours",
                 "", f"Stage {self.state.get('stage') or '—'}",
                 f"Latest checkpoint {self.state.get('checkpoint') or '—'}",
                 f"Latest CPU report {self.state.get('report') or '—'}",
                 f"Log {self.state.get('log') or '—'}", "",
                 self.state["qualification"], ""]
        if self.args.review_notes:
            lines.extend([f"[Neon review notes]({self.args.review_notes})", ""])
        if self.terrain:
            lines.extend([f"Walk and run training scene: {self.terrain['train']}",
                          f"Separate CPU evaluation: flat and {self.terrain['evaluate']}", ""])
        if self.move:
            lines.extend([f"Incremental locomotion reset bank: {self.move['bank']}",
                          f"Locomotion branch identity: {self.move_epoch}", ""])
        if self.squat_incremental:
            lines.extend([f"Flat squat uses incremental targets: {self.squat_incremental['manifest']}", ""])
        elif self.legacy_trainer:
            lines.extend([f"Flat squat trainer: {self.legacy_trainer['path']}", ""])
        if self.args.defer_squat:
            lines.extend(["Operator deferral moves the remaining squat work after locomotion.", ""])
        if resources := self.state.get("resources"):
            measurements = [f"{label} {resources[key] / GIB:.2f} GiB"
                            for key, label in (("memory_bytes", "round RAM"), ("peak_bytes", "peak"),
                                               ("swap_bytes", "swap"), ("host_available_bytes", "host available"))
                            if key in resources]
            lines.extend([f"Memory at {resources['timestamp_utc']} · {', '.join(measurements)}",
                          "See resources.jsonl for cgroup memory events.", ""])
        for stage in self.stages:
            deadline = self.state["configuration"]["stage_deadline_seconds"][stage]
            result = self.state["stages"].get(stage, {})
            best = result.get("best")
            detail = f" · {result['reason']}" if result.get("reason") else ""
            lines.append(f"- **{stage}** · {result.get('status', 'queued' if not result else 'active')}"
                         f" · cumulative budget {deadline / 3600:.2f} h" + detail)
            if best:
                lines.append(f"  - Best CPU checkpoint at update {best['update']}")
                for summary, report in zip(best["metrics"], best["reports"], strict=True):
                    lines.append(f"  - {display_metrics(summary)}. [CPU report]({report})")
                if rise := best.get("seeded_rise_development"):
                    if report := rise.get("report"):
                        lines.append(f"  - Seeded rise diagnostic {rise['passed']}/{rise['cases']}. [CPU report]({report})")
                    else:
                        lines.append(f"  - Seeded rise diagnostic {rise['error']}")
        if self.state.get("error"):
            lines += ["", self.state["error"]]
        path = self.args.output / "STATUS.md"
        staging = path.with_suffix(".tmp")
        staging.write_text("\n".join(lines) + "\n")
        staging.replace(path)

    def child(self, module, arguments, logfile, stage, timeout, env=None):
        if timeout <= 0:
            return None
        logfile.parent.mkdir(parents=True, exist_ok=True)
        self.monitor_resources(stage)
        start = monotonic()
        status = f"{'Training' if module in ('learn', 'pinned_learner') else 'CPU evaluation'} in progress"
        self.publish(status, stage=stage, log=str(logfile))
        command = [sys.executable, "-u", "-m", f"{MODULE}.{module}", *map(str, arguments)]
        print(json.dumps({"event": "start", "stage": stage, "command": command}), flush=True)
        with logfile.open("ab") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=env, pass_fds=(self.lock_fd,))
            try:
                while True:
                    remaining = timeout - (monotonic() - start)
                    if remaining <= 0:
                        return None
                    try:
                        result = process.wait(timeout=min(remaining, RESOURCE_INTERVAL))
                    except subprocess.TimeoutExpired:
                        self.monitor_resources(stage)
                        checkpoint = latest(self.directory(stage))
                        self.publish(status, elapsed=self.elapsed + monotonic() - start,
                                     checkpoint=str(checkpoint) if checkpoint else None)
                        continue
                    self.monitor_resources(stage)
                    return result
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    except ProcessLookupError:
                        process.wait()
                self.elapsed += monotonic() - start
                self.publish(f"{module} exited", return_code=process.returncode)

    def evaluation_cases(self, modes):
        cases = [(mode, None) for mode in modes]
        if self.terrain:
            cases.extend((mode, self.terrain["evaluate"]) for mode in modes if mode in ("walk", "run"))
        return cases

    def restore_ranking(self, stage, modes, record):
        """Rebuild only the active lineage's incumbent, leaving history intact."""
        if not record or record.get("ranking_version") == RANKING_VERSION:
            return
        directory = self.directory(stage).resolve()
        candidates = {row["checkpoint"]: row for row in self.state["history"]
                      if row["stage"] == stage and Path(row["checkpoint"]).parent.resolve() == directory}
        best = record.get("best")
        if best and Path(best["checkpoint"]).parent.resolve() == directory:
            candidates.setdefault(best["checkpoint"], best)
        cases = self.evaluation_cases(modes)
        viable, skipped = [], []
        progress, stale = [], 0
        for entry in sorted(candidates.values(), key=lambda item: item["update"]):
            try:
                rescored = reassess_checkpoint(stage, cases, entry)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skipped.append({"checkpoint": entry["checkpoint"], "reason": str(exc)})
                continue
            if rescored["selection_eligible"]:
                viable.append(rescored)
            if rescored["behavior_progress"] > progress:
                progress, stale = rescored["behavior_progress"], 0
            else:
                stale += 1
        record.pop("best", None)
        if viable:
            record["best"] = max(viable, key=candidate_key)
        record.update(ranking_version=RANKING_VERSION, behavior_progress=progress, stale=stale,
                      ranking_reassessment={"read": len(viable), "skipped": skipped})

    def evaluate(self, stage, modes, checkpoint):
        destination = checkpoint.parent / "cpu" / checkpoint.stem
        actor = destination / "actor.onnx"
        cpu_env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
                                "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
        if not actor.with_suffix(".json").exists():
            rc = self.child("round1", ["--export-checkpoint", checkpoint, actor],
                            destination / "export.log", stage, self.budget - self.elapsed, cpu_env)
            if rc != 0:
                raise RuntimeError(f"CPU export exited with {rc}. See {destination / 'export.log'}")
        reports, paths = [], []
        cases = self.evaluation_cases(modes)
        for mode, scene in cases:
            out = destination / ("terrain" if scene else "") / mode
            report = out / "report.json"
            if not report.exists():
                duration = {"run": 64.02, "squat": 11}.get(mode, 10)
                arguments = [actor, "--output", out, "--mode", mode, "--duration", duration]
                if mode in ("run", "walk"):
                    stop_at = 60. if mode == "run" else duration - 4.
                    arguments += ["--stop-at", stop_at, "--speed", TARGET_SPEED[mode]]
                if scene:
                    arguments.extend(("--scene", scene))
                if mode == "squat" and self.squat_requested_ramp:
                    arguments.append("--squat-ramp")
                rc = self.child("integrate", arguments, out / "replay.log", stage,
                                self.budget - self.elapsed, cpu_env)
                if rc != 0 and not report.exists():
                    raise RuntimeError(f"CPU {mode} evaluation exited with {rc}. See {out / 'replay.log'}")
            result = read(report)
            reports.append(result)
            paths.append(str(report))
            self.publish("CPU report available", report=str(report))
        try:
            assessment = assess_reports(stage, cases, reports)
        except ValueError as exc:
            raise RuntimeError(f"Invalid CPU evaluation reports: {exc}") from exc
        result = {"update": update_number(checkpoint), "checkpoint": str(checkpoint),
                "actor": str(actor), "reports": paths, **assessment}
        if self.squat_incremental and stage == "squat":
            rise = self.evaluate_seeded_rise(actor, destination, cpu_env)
            result["seeded_rise_development"] = rise
            if "passed" in rise:
                result["behavior_progress"].append([rise["passed"], rise["safe_rise_10mm"]])
        return result

    def evaluate_seeded_rise(self, actor, destination, cpu_env):
        out = destination / "seeded_rise"
        report = out / "rise_report.json"
        if not report.exists():
            rc = self.child("squat_hold_curriculum", ["--rise-actor", actor,
                            "--teacher", self.args.teacher, "--output", out],
                            out / "replay.log", "squat", self.budget - self.elapsed, cpu_env)
            if rc != 0 or not report.exists():
                return {"error": f"Unavailable (exit {rc}). See {out / 'replay.log'}"}
        result = read(report)
        result["qualification"] = "Development only. Starts from recorded deep squat states."
        for case in result["cases"]:
            if "matched_held_out_tick" in case:
                case["seeded_tick"] = case.pop("matched_held_out_tick")
        write_json(report, result)
        advances = [
            int(max(0., min(.195, .195 - case["end_shell_drop_m"])) / .01)
            if case["valid_initial_hold"] and case["first_safety_fault"] is None else 0
            for case in result["cases"]
        ]
        return {"report": str(report), "passed": sum(case["pass"] for case in result["cases"]),
                "cases": len(result["cases"]), "safe_rise_10mm": min(advances, default=0)}

    def train(self, stage, directory, checkpoint, target, timeout, teachers, warm):
        args = ["--num-envs", self.args.num_envs, "--backend", self.args.backend,
                "--device", self.args.device, "--curriculum", stage, "--seed", self.args.seed,
                "--updates", target, "--output", directory, "--no-export"]
        if self.args.stable_stance:
            args.append("--stable-stance")
        if self.terrain and stage in ("walk", "run"):
            args.extend(("--scene", self.terrain["train"]))
        if self.move and stage in ("walk", "run"):
            args.extend(("--incremental-manifest", self.move["manifest"],
                         "--gait-bank-probability", self.move["gait_bank_probability"]))
        incremental_squat = self.squat_incremental if stage == "squat" else None
        if incremental_squat:
            args.extend(("--incremental-manifest", incremental_squat["manifest"],
                         "--gait-bank-probability", incremental_squat["gait_bank_probability"]))
        elif stage == "squat" and self.args.squat_bank:
            args.extend(("--reset-bank", self.args.squat_bank))
        if checkpoint:
            args.extend(("--resume", checkpoint))
        elif stage == "squat" and not incremental_squat:
            for teacher in teachers:
                args.extend(("--teacher", teacher))
        elif warm and not incremental_squat:
            args.extend(("--warm-start", warm))
        module = "learn"
        if self.legacy_trainer and stage == "squat" and not incremental_squat:
            module = "pinned_learner"
            args = ["--trainer", self.legacy_trainer["path"],
                    "--sha256", self.legacy_trainer["sha256"], *args]
        return self.child(module, args, directory / "train.log", stage, timeout)

    def run_stage(self, stage, share, modes, record, teachers, warm):
        directory = self.directory(stage)
        deadline = self.budget * share
        self.restore_ranking(stage, modes, record)
        record["ranking_version"] = RANKING_VERSION
        self.publish("Starting curriculum", stage=stage, checkpoint=None, report=None)
        while True:
            checkpoint = latest(directory)
            update = update_number(checkpoint)
            if checkpoint and update > record.get("last_assessed", 0) and self.budget - self.elapsed > 8:
                result = self.evaluate(stage, modes, checkpoint)
                record["last_assessed"] = update
                self.state["history"].append({"stage": stage, **result})
                best = record.get("best")
                if result["selection_eligible"] and (not best or candidate_key(result) > candidate_key(best)):
                    record["best"] = result
                progress = result["behavior_progress"]
                if progress > record.get("behavior_progress", []):
                    record["behavior_progress"], record["stale"] = progress, 0
                else:
                    record["stale"] = record.get("stale", 0) + 1
                self.publish("Candidate assessed", checkpoint=str(checkpoint))
                if result["development_screen"]:
                    return "screen met"
                if record["stale"] >= 3:
                    return "stalled"
            reserve = min(deadline * .1, 60.)
            if self.elapsed >= deadline - reserve:
                return "allocation used"
            rate = record.get("seconds_per_update")
            if rate:
                span = max(25, min(100, int((deadline - self.elapsed - reserve) / rate / 25) * 25))
            else:
                span = 5 if stage == "stand" and self.args.stable_stance else 25
            start = self.elapsed
            rc = self.train(stage, directory, checkpoint, update + span, deadline - reserve - self.elapsed,
                            teachers, warm)
            checkpoint = latest(directory)
            newer = update_number(checkpoint)
            if newer > update:
                record["seconds_per_update"] = (self.elapsed - start) / (newer - update)
                self.publish("Checkpoint saved", checkpoint=str(checkpoint))
            if rc is None:
                if newer > update:
                    continue
                return "allocation used"
            if rc != 0 or newer <= update:
                if newer > update and self.budget - self.elapsed > 8:
                    result = self.evaluate(stage, modes, checkpoint)
                    record["last_assessed"] = newer
                    best = record.get("best")
                    if result["selection_eligible"] and (not best or candidate_key(result) > candidate_key(best)):
                        record["best"] = result
                    self.state["history"].append({"stage": stage, **result})
                raise RuntimeError(f"Trainer exit {rc}. See {directory / 'train.log'}")

    def run(self, teachers):
        for stage, (_, modes) in self.stages.items():
            self.restore_ranking(stage, modes, self.state["stages"].get(stage, {}))
        self.publish("Round ready", pid=os.getpid(), error=None)
        predecessor = None
        standing = self.state["stages"].get("stand", {}).get("best")
        for stage, (share, modes) in self.stages.items():
            record = self.state["stages"].setdefault(stage, {})
            if "status" not in record:
                warm = None
                if stage in ("walk", "run"):
                    migrations = self.state.get("terrain_migrations", [])
                    prior_flat = (migrations[-1]["prior_locomotion"].get(stage, {}).get("best")
                                  if migrations else None)
                    if self.move:
                        walk = self.state["stages"].get("walk", {}).get("best") if stage == "run" else None
                        candidates = [walk] if walk else []
                    else:
                        candidates = [entry for entry in (prior_flat, predecessor, standing) if entry]
                    eligible = next((entry for entry in candidates
                                     if warm_start_eligible(entry, allow_safe_regression=stage == "run")), None)
                    if eligible:
                        warm = eligible["checkpoint"]
                record["warm_start"] = warm
                try:
                    record["status"] = self.run_stage(stage, share, modes, record, teachers, warm)
                except RuntimeError as exc:
                    record.update(status="blocked", reason=str(exc))
                self.publish("Stage finished")
            predecessor = record.get("best")
            if stage == "stand":
                standing = predecessor
        blockers = [f"{stage} · {record['reason']}" for stage, record in self.state["stages"].items()
                    if record["status"] == "blocked"]
        self.publish("Round finished with blockers" if blockers else "Round finished",
                     error=" | ".join(blockers) or None)
        return int(bool(blockers))


def stop(_number, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8.)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=OUTPUT / "round1")
    parser.add_argument("--teacher", type=Path, default=OUTPUT / "squat_teacher")
    parser.add_argument("--stand-first", action="store_true")
    parser.add_argument("--defer-squat", action="store_true",
                        help="Explicitly preserve squat state and resume it after locomotion")
    parser.add_argument("--stable-stance", action="store_true")
    parser.add_argument("--squat-bank", type=Path)
    parser.add_argument("--squat-incremental-manifest", type=Path,
                        help="Run an isolated incremental squat branch using this pinned reset bank")
    parser.add_argument("--replace-squat", action="store_true",
                        help="Archive the previous squat recipe and use a different pinned manifest")
    parser.add_argument("--squat-legacy-trainer", type=Path,
                        help="Run flat squat with the archived learner used by its checkpoint")
    parser.add_argument("--replace-move", action="store_true",
                        help="Archive the previous locomotion recipe and use a different pinned move manifest")
    parser.add_argument("--move-bank", type=Path,
                        help="Start an isolated incremental walk/run branch with this reset-bank manifest")
    parser.add_argument("--terrain", help="Mixed flat and mild-tile training scene for walk and run")
    parser.add_argument("--terrain-eval", default="heldout-mild-0",
                        help="Independent mild terrain selector for native CPU replay")
    parser.add_argument("--review-notes", type=Path)
    parser.add_argument("--lock", type=Path, default=Path("/tmp/sai_lab_goose_v02_ppo_gpu.lock"))
    parser.add_argument("--export-checkpoint", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.export_checkpoint:
        export_checkpoint(*args.export_checkpoint)
        return 0
    if not 0 < args.hours < float("inf") or args.num_envs < 1 or 24576 % args.num_envs:
        parser.error("positive hours and an environment count dividing 24,576 are required")
    args.output = args.output.resolve()
    args.teacher = args.teacher.resolve()
    if args.squat_bank:
        args.squat_bank = args.squat_bank.resolve(strict=True)
    if args.squat_incremental_manifest:
        if not args.stable_stance:
            parser.error("--squat-incremental-manifest requires --stable-stance")
        args.squat_incremental_manifest = args.squat_incremental_manifest.resolve(strict=True)
    if args.squat_legacy_trainer:
        args.squat_legacy_trainer = args.squat_legacy_trainer.resolve(strict=True)
    if args.move_bank:
        if not args.stable_stance:
            parser.error("--move-bank requires --stable-stance")
        args.move_bank = args.move_bank.resolve(strict=True)
    if args.review_notes:
        args.review_notes = args.review_notes.resolve()
    teachers = [args.teacher / f"{mass}_{temperature}.npz" for temperature in ("cold", "hot")
                for mass in ("light", "heavy")]
    matrix = read(args.teacher / "matrix.json")
    if matrix.get("passed") != len(teachers) or not all(file.is_file() for file in teachers):
        parser.error("the squat teacher needs four validated training trajectories")
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop)
    with args.lock.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"GPU training lock is busy at {args.lock}")
        owner = Round(args, lock.fileno())
        try:
            return owner.run(teachers)
        except ResourcePressure as exc:
            stage = owner.state.get("stage")
            checkpoint = latest(owner.directory(stage)) if stage else None
            owner.publish("Round paused for memory pressure", error=str(exc),
                          checkpoint=str(checkpoint) if checkpoint else None)
            return 75
        except KeyboardInterrupt:
            owner.publish("Round interrupted")
            return 130
        except Exception as exc:
            owner.publish("Round failed", error=str(exc))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
