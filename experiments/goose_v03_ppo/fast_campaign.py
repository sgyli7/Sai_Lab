"""Start or resume the R3 GPU campaign from its latest durable stage."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO / "Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_20261202"
ROOT = ARTIFACTS / "fast_gpu_20261203"
Q1300 = ARTIFACTS / "direct_ppo_20261202/v02_walk_method_r3/update_01300.pt"
Q1300_SHA = "635f1df17a4158ac31262e8987601cfeb591a51ae4375db9702db36a787134f8"
GPU_LOCK = Path("/tmp/sai_lab_goose_v02_ppo_gpu.lock")
UNIT = "goose-r3-fast-walk-100.service"
STAGES = (("walk", 100), ("run", 100), ("walk", 325), ("run", 325))
WORLDS, HORIZON, SCHEDULE = 4096, 24, 325
BATCH = WORLDS * HORIZON
SCHEMA = "goose-v03r3-fast-ppo-v1"
LOCAL_TIME = timezone(timedelta(hours=8))


def read_json(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def atomic_text(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        pending = Path(handle.name)
        try:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
            pending.replace(path)
            folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)
        finally:
            pending.unlink(missing_ok=True)


def publication(path, skill, *, recovery_ok=False, baseline=False, checkpoint_only=False):
    data = read_json(path)
    try:
        index = int(path.stem.rsplit("_", 1)[-1])
        recovery = path.name.startswith("recovery_")
        if recovery and not recovery_ok:
            return None
        if data["checkpoint_update"] != index:
            return None
        if not baseline and (data["schema"], data["skill"], data["worlds"], data["horizon"],
                             data["schedule_updates"], data["transitions_per_update"],
                             data["training_control_steps"]) != (SCHEMA, skill, WORLDS, HORIZON, SCHEDULE,
                                                                   BATCH, index * BATCH):
            return None
        checkpoint_name = f"{'recovery' if recovery else 'update'}_{index:05d}.pt"
        if data["checkpoint"] != checkpoint_name:
            return None
        checkpoint = path.parent / checkpoint_name
        if sha(checkpoint) != data["checkpoint_sha256"] or (baseline and data["checkpoint_sha256"] != Q1300_SHA):
            return None
        actor = None
        if not recovery:
            actor_name = f"actor_{index:05d}.onnx"
            if data["actor"] != actor_name:
                return None
            actor = path.parent / actor_name
            if not checkpoint_only and sha(actor) != data["actor_sha256"]:
                return None
        return {"update": index, "checkpoint": str(checkpoint), "actor": str(actor) if actor else None,
                "checkpoint_sha256": data["checkpoint_sha256"], "actor_sha256": data.get("actor_sha256"),
                "manifest": str(path), "initial_actor": data.get("initial_actor"),
                "recovery_reason": data.get("recovery_reason")}
    except (KeyError, OSError, TypeError, ValueError):
        return None


def milestone(root, skill, update):
    return publication(root / skill / f"policy_{update:05d}.json", skill)


def latest(root, skill, *, recovery_ok=False):
    paths = list((root / skill).glob("policy_*.json"))
    if recovery_ok:
        paths.extend((root / skill).glob("recovery_*.json"))
    for path in sorted(paths, key=lambda p: (p.stem.rsplit("_", 1)[-1], p.name.startswith("policy_")), reverse=True):
        result = publication(path, skill, recovery_ok=recovery_ok, checkpoint_only=recovery_ok)
        if result:
            return result
    return None


def stage_publication(root, skill, target):
    exact = milestone(root, skill, target)
    if exact:
        return exact
    newer = latest(root, skill)
    return newer if newer and newer["update"] >= target else None


def read_rows(root, skill):
    rows = []
    try:
        with (root / skill / "training.jsonl").open("rb") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    update = row["update"]
                    if (not line.endswith(b"\n") or type(update) is not int or update < 1
                        or row["control_steps"] != update * BATCH or (rows and update <= rows[-1]["update"])):
                        break
                    rows.append(row)
                except (KeyError, TypeError, ValueError):
                    break
    except FileNotFoundError:
        pass
    return rows


def unit_state():
    try:
        result = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState", "-p", "SubState",
                                 "-p", "MainPID", "-p", "Result"], text=True, capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}
    if result.returncode:
        return {"error": result.stderr.strip(), "returncode": result.returncode}
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def wait_bootstrap():
    status = unit_state()
    pid = int(status.get("MainPID", "0"))
    if pid:
        print(f"Waiting for {UNIT} PID {pid} to exit", flush=True)
        try:
            descriptor = os.pidfd_open(pid)
        except ProcessLookupError:
            pass
        else:
            try:
                select.select([descriptor], [], [])
            finally:
                os.close(descriptor)


def baseline_source():
    base = publication(Q1300.with_name("policy_01300.json"), "walk", baseline=True)
    if base is None:
        raise RuntimeError(f"Pinned q1300 PT/ONNX pair failed validation: {Q1300}")
    return base


def run_source(root):
    config = read_json(root / "run/training_config.json")
    if config:
        initial = config["initial_actor"]
        path = Path(initial["checkpoint"])
        if sha(path) != initial["sha256"]:
            raise RuntimeError(f"Existing run initializer changed: {path}")
        return {"checkpoint": str(path), "checkpoint_sha256": initial["sha256"], "reason": "existing run lineage"}
    base = baseline_source()
    selection = root / "native_dev/selection.json"
    selected = read_json(selection)
    selected = selected.get("selected", selected)
    try:
        checkpoint = (selection.parent / (selected.get("checkpoint") or selected["pt"])).resolve(strict=True)
        actor = (selection.parent / (selected.get("actor") or selected["onnx"])).resolve(strict=True)
        if checkpoint == Q1300 and actor == Path(base["actor"]):
            return {**base, "selection": str(selection), "reason": "native selection retained q1300"}
        update = int(checkpoint.stem.rsplit("_", 1)[-1])
        chosen = milestone(root, "walk", update) if 1 <= update <= 100 else None
        if (chosen and checkpoint == Path(chosen["checkpoint"]) and actor == Path(chosen["actor"])
            and selected.get("checkpoint_sha256", chosen["checkpoint_sha256"]) == chosen["checkpoint_sha256"]
            and selected.get("actor_sha256", chosen["actor_sha256"]) == chosen["actor_sha256"]):
            return {**chosen, "selection": str(selection), "reason": "verified native-selected fast walk"}
    except (AttributeError, KeyError, TypeError, OSError, ValueError):
        pass
    return {**base, "selection": str(selection), "reason": "q1300 fallback; no verified new policy pair selected"}


def native_evidence(root):
    native = root / "native_dev"
    verified_actors = {}

    def actor_publication(actor):
        path = Path(actor["path"]).resolve(strict=True)
        if path not in verified_actors:
            update = int(path.stem.removeprefix("actor_"))
            if path == Q1300.with_name("actor_01300.onnx"):
                checked = publication(Q1300.with_name("policy_01300.json"), "walk", baseline=True)
            elif path.parent in (root / "walk", root / "run"):
                checked = milestone(root, path.parent.name, update)
            else:
                checked = None
            verified_actors[path] = checked
        checked = verified_actors[path]
        if not checked or Path(checked["actor"]) != path or actor["sha256"] != checked["actor_sha256"]:
            raise ValueError("Native report actor does not match a verified publication")
        return checked

    results = []
    for path in sorted(native.glob("*/summary.json")):
        label = path.parent.name
        if label.startswith("interface_") or (path.parent / "INVALID.json").exists():
            continue
        marker = read_json(native / (label + ".done.json"))
        baseline = label == "review_baseline_q1300_v2"
        if not baseline and marker.get("scored") is not True:
            continue
        summary = read_json(path)
        try:
            rows = summary["cases"]
            actors = summary["actors"]
            published = {skill: actor_publication(actor) for skill, actor in actors.items()}
            if baseline:
                if set(published) != {"walk"} or published["walk"]["checkpoint_sha256"] != Q1300_SHA or len(rows) != 6:
                    continue
            else:
                pinned = marker["publication"]
                same_actor = any(pinned["onnx_path"] == found["actor"]
                                 and pinned["onnx_sha256"] == found["actor_sha256"]
                                 and pinned["pt_path"] == found["checkpoint"]
                                 and pinned["pt_sha256"] == found["checkpoint_sha256"]
                                 and pinned["receipt_path"] == found["manifest"] for found in published.values())
                if (Path(marker["summary_path"]).resolve() != path.resolve() or not same_actor
                    or sha(Path(pinned["receipt_path"])) != pinned["receipt_sha256"]
                    or ("summary_sha256" in marker and sha(path) != marker["summary_sha256"])):
                    continue
            if not rows or any(row.get("error") or row["mode"] not in published
                               or type(row["pass"]) is not bool or type(row["stop"]["pass"]) is not bool
                               or type(row["safety"]["pass"]) is not bool or not row.get("trace_sha256")
                               for row in rows):
                continue
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            continue
        for skill, actor in published.items():
            selected = [row for row in rows if row["mode"] == skill]
            if selected:
                stops = {}
                for row in selected:
                    group = stops.setdefault(row.get("stop_actor", skill), {"attempts": 0, "scored": 0, "passed": 0})
                    group["attempts"] += 1
                    group["scored"] += 1
                    group["passed"] += row["stop"]["pass"] and row["safety"]["pass"]
                results.append({"skill": skill, "actor": actor["actor"], "actor_sha256": actor["actor_sha256"],
                                "report": str(path), "profile": summary.get("profile"),
                                "attempts": len(selected), "passed": sum(row["pass"] for row in selected),
                                "safe_stop_passes": sum(group["passed"] for group in stops.values()),
                                "safe_stop_by_actor": stops})
    return results


def status_for(root, event=None):
    now = datetime.now(LOCAL_TIME)
    state = {"scope": "training campaign and independent native development screens", "root": str(root),
             "updated_at": now.isoformat(), "updated_at_utc": now.astimezone(timezone.utc).isoformat(),
             "bootstrap_unit": unit_state(),
             "plan": [{"skill": skill, "target_update": target, "publication": stage_publication(root, skill, target)}
                      for skill, target in STAGES], "skills": {}, "native_development": native_evidence(root)}
    state["event"] = event if event is not None else read_json(root / "campaign_state.json").get("event")
    if state["event"] and state["event"].get("runner_pid"):
        with_pid = Path(f"/proc/{state['event']['runner_pid']}/cmdline")
        try:
            state["runner_alive"] = b"experiments.goose_v03_ppo.fast_campaign" in with_pid.read_bytes()
        except OSError:
            state["runner_alive"] = False
    for skill in ("walk", "run"):
        rows = read_rows(root, skill)
        current = latest(root, skill, recovery_ok=True)
        published = latest(root, skill)
        update = max(rows[-1]["update"] if rows else 0, current["update"] if current else 0)
        timing_rows = []
        for row in rows:
            timing = row.get("full_iteration_seconds")
            if isinstance(timing, (int, float)) and math.isfinite(timing) and timing > 0.:
                timing_rows.append(timing)
        last_metrics = rows[-1].get("task_metrics", {}) if rows else {}
        state["skills"][skill] = {"completed_updates": update, "new_control_steps": update * BATCH,
                                  "latest_checkpoint": current, "latest_onnx_publication": published,
                                  "timed_updates": len(timing_rows),
                                  "full_iteration_control_steps_per_second": (BATCH * len(timing_rows) / sum(timing_rows)
                                                                              if timing_rows else None),
                                  "latest_training_stop_4s_events": last_metrics.get("stop_4s_events"),
                                  "latest_training_unsafe_ticks": last_metrics.get("unsafe_ticks"),
                                  "latest_training_mean_reward": rows[-1].get("mean_reward") if rows else None}
    state["new_control_steps"] = sum(item["new_control_steps"] for item in state["skills"].values())
    state["durable_control_steps"] = BATCH * sum((item["latest_checkpoint"] or {}).get("update", 0)
                                                for item in state["skills"].values())
    return state


def write_state(root, **event):
    event["runner_pid"] = os.getpid()
    state = status_for(root, event)
    lines = ["# Goose V0.3R3 GPU training campaign", "", f"Updated {state['updated_at']} (UTC+8).", "",
             "Order: walk 100 → run 100 → walk 325 → run 325. Each update samples 98,304 control steps.", "",
             f"New completed control steps: **{state['new_control_steps']:,}**.",
             f"Control steps in durable learner checkpoints: **{state['durable_control_steps']:,}**.", "",
             "| Skill | Completed updates | Latest ONNX update | Full update steps/s | Last training 4 s stop events |",
             "|---|---:|---:|---:|---:|"]
    for skill, item in state["skills"].items():
        onnx_update = (item["latest_onnx_publication"] or {}).get("update", "—")
        rate = item["full_iteration_control_steps_per_second"]
        stop = item["latest_training_stop_4s_events"]
        lines.append(f"| {skill} | {item['completed_updates']} | {onnx_update} | "
                     f"{format(rate, ',.0f') if rate is not None else '—'} | {stop if stop is not None else '—'} |")
    lines.extend(["", "## Independent native development screens", ""])
    if not state["native_development"]:
        lines.append("Awaiting CPU evaluator results.")
    for item in state["native_development"]:
        report = Path(item["report"]).relative_to(root)
        groups = ", ".join(f"{actor} {group['passed']}/{group['scored']} scored"
                           for actor, group in item["safe_stop_by_actor"].items())
        lines.append(f"- {Path(item['actor']).name} ({item['skill']}, {item['actor_sha256'][:12]}) recorded "
                     f"safe stops {groups} across {item['attempts']} attempts in [{report.parent.name}]({report}).")
    lines.extend(["", f"Current event: {event['status']}.", ""])
    for field in ("stage", "detail", "returncode"):
        if field in event:
            lines.append(f"{field.capitalize()}: {event[field]}")
    atomic_text(root / "CAMPAIGN.md", "\n".join(lines) + "\n")
    atomic_text(root / "campaign_state.json", json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return state


def trainer_command(root, skill, target):
    resume = latest(root, skill, recovery_ok=True)
    command = [sys.executable, "-u", "-m", "experiments.goose_v03_ppo.fast_train", "--skill", skill,
               "--output", str(root / skill), "--worlds", str(WORLDS), "--horizon", str(HORIZON),
               "--schedule-updates", str(SCHEDULE), "--updates", str(target)]
    if resume:
        if resume["update"] >= target:
            raise RuntimeError(f"{skill} target {target} has no verified ONNX publication; learner is already at "
                               f"{resume['update']}: {resume['checkpoint']}")
        return [*command, "--resume", resume["checkpoint"]], None
    if skill == "run" and target == 100:
        source = run_source(root)
        return [*command, "--init-checkpoint", source["checkpoint"]], source
    if skill == "walk" and target == 100:
        source = baseline_source()
        return [*command, "--init-checkpoint", source["checkpoint"]], source
    raise RuntimeError(f"No same-stage learner checkpoint for {skill}{target}")


def publish_saved_actor(root, skill, checkpoint):
    """Finish a torn publication from a verified learner state, with no PPO update."""
    import torch
    from tensordict import TensorDict

    from . import fast_train as trainer
    from .direct_locomotion import DirectTargets
    from .plant import NativeWorld

    pt = Path(checkpoint["checkpoint"])
    saved = torch.load(pt, map_location="cpu", weights_only=False)
    ident = saved["identity"]
    if (sha(pt) != checkpoint["checkpoint_sha256"] or saved["update"] != checkpoint["update"]
        or ident["skill"] != skill or ident["transitions_per_update"] != BATCH):
        raise ValueError("The learner checkpoint changed or does not match the stage")
    torch.set_num_threads(1)
    state = saved["task"]
    phase = state["phase"][:8, None]
    observation = torch.cat((state["history"][:8].flatten(1), state["command"][:8], phase.sin(), phase.cos()), dim=1)
    observation.nan_to_num_(nan=0., posinf=0., neginf=0.)
    count = observation.shape[0]
    values = TensorDict({"actor": observation, "privileged": torch.zeros(count, ident["privileged_observation_count"])}, [count])
    spec = NativeWorld("light").spec
    contract = ident["actor_contract"]
    direct = DirectTargets(spec, action_gain=contract["action_gain"], knee_bend=contract["knee_bend"])
    world = SimpleNamespace(num_envs=count, spec=spec)
    task = SimpleNamespace(dev=torch.device("cpu"), skill=skill, phase_hz=ident["phase_frequency_hz"],
                           world=world, direct_action=direct, action_model=trainer.walk.PhaseTargets(direct),
                           observe=lambda: values)
    params = SimpleNamespace(sigma=trainer.OLD_MAX_STD, sigma_min=trainer.MIN_STD, sigma_max=trainer.MAX_STD,
                             lr=ident["ppo"]["learning_rate"])
    ppo = trainer.walk.build(task, params, 1)
    ppo.load(saved["ppo"], {"actor": True}, strict=True)
    output = root / skill
    update = saved["update"]
    suffix = f"{update:05d}"
    with TemporaryDirectory(dir=output, prefix=".publication-") as temp:
        stage = Path(temp)
        trainer.publish(stage, saved, task, ppo)
        receipt = read_json(stage / f"policy_{suffix}.json")
        final_pt = output / receipt["checkpoint"]
        if final_pt != pt:
            linked_pt = stage / "original.pt"
            os.link(pt, linked_pt)
            linked_pt.replace(final_pt)
        (stage / receipt["actor"]).replace(output / receipt["actor"])
        trainer.fsync_directory(output)
        receipt["checkpoint_sha256"] = checkpoint["checkpoint_sha256"]
        trainer.write_json(output / f"policy_{suffix}.json", receipt)
        trainer.fsync_directory(output)
    return final_pt


def run_campaign(root, lock, *, execute=subprocess.run, republish=publish_saved_actor):
    root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "MALLOC_ARENA_MAX"):
        environment.setdefault(key, "2" if key == "MALLOC_ARENA_MAX" else "1")
    environment.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    with (root / ".fast_campaign.lock").open("a") as campaign:
        fcntl.flock(campaign, fcntl.LOCK_EX)
        if all(stage_publication(root, *stage) for stage in STAGES):
            if (read_json(root / "campaign_state.json").get("event") or {}).get("status") != "complete":
                write_state(root, status="complete")
            return 0
        wait_bootstrap()
        for skill, target in STAGES:
            if stage_publication(root, skill, target):
                continue
            stage = f"{skill}{target}"
            print(f"Waiting for shared GPU lock {lock} for {stage}", flush=True)
            with lock.open("a") as ownership:
                fcntl.flock(ownership, fcntl.LOCK_EX)
                if stage_publication(root, skill, target):
                    continue
                try:
                    checkpoint = latest(root, skill, recovery_ok=True)
                    if checkpoint and checkpoint["update"] >= target:
                        write_state(root, status="recovering publication", stage=stage, detail=checkpoint["checkpoint"])
                        republish(root, skill, checkpoint)
                    else:
                        command, initial = trainer_command(root, skill, target)
                        write_state(root, status="training", stage=stage, command=command, initial_actor=initial)
                        print(f"Starting {stage}: {' '.join(command)}", flush=True)
                        result = execute(command, cwd=REPO, env=environment, pass_fds=(ownership.fileno(),), check=False)
                        if result.returncode:
                            write_state(root, status="failed", stage=stage, command=command, returncode=result.returncode,
                                        detail="Trainer stopped; inspect service journal and the latest learner checkpoint.")
                            return result.returncode if result.returncode > 0 else 128 - result.returncode
                    if not stage_publication(root, skill, target):
                        raise RuntimeError(f"Process exited without a verified {stage} PT/ONNX publication")
                except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                    write_state(root, status="failed", stage=stage, detail=str(error))
                    raise
            write_state(root, status="stage complete", stage=stage)
        write_state(root, status="complete")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--gpu-lock", type=Path, default=GPU_LOCK)
    parser.add_argument("--status", action="store_true", help="Read current publications and receipts without starting training")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.status:
        print(json.dumps(status_for(root), indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    try:
        return run_campaign(root, args.gpu_lock)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Campaign stopped: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
