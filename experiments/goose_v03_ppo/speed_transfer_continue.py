"""Continue a selected touchdown-refined run without clearing its live contact state."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import signal

import torch

from . import fast_train as v1, speed_incumbent as incumbent, speed_train as speed
from . import speed_transfer_task as transfer

SOURCE_SHA256 = v1.digest(Path(__file__))


def continuing_task(world, args, options):
    class HotTransfer(transfer.TransferTask):
        def set_specialist_progress(self, _comparison_clock):
            super().set_specialist_progress(options.command_clock)

        def specialist_metadata(self):
            return {**super().specialist_metadata(), "transfer_continuation": {
                "learner_sha256": SOURCE_SHA256, "preserves_live_contact_state": True,
                "actual_speed_course_clock": options.command_clock,
                "command_changes_at": "next original segment sample",
                "runner_progress_scope": "new segment accounting only",
            }}

        def migrate_parent(self, state):
            # TransferTask.migrate_parent initializes an empty tracker for an
            # unrefined parent. A selected refined parent needs exact restore.
            original_counts = state["sampled"]
            extra_bins = len(self.buckets) - len(original_counts)
            if extra_bins < 0:
                raise ValueError("The successor must preserve the published parent's bucket order")
            padded = torch.nn.functional.pad(original_counts, (0, extra_bins))
            course = {**state[incumbent.STATE], "recipe": self.specialist_metadata()}
            super().restore({**state, incumbent.STATE: course, "sampled": padded})
            actual = self.snapshot()
            already_checked = {incumbent.STATE, speed.CARRIER, "sampled", "world", "history", "phase",
                               "last_target", "rng"}
            for key in state.keys() - already_checked:
                if not speed.identical_snapshot(actual[key], state[key]):
                    raise ValueError(f"Hot continuation changed inherited {key}")
            if not speed.identical_snapshot(actual["sampled"], padded):
                raise ValueError("Hot continuation changed existing command counts")
            return {
                "native_state": "exact restore from selected touchdown-refined parent",
                "touchdown_state": "all live contact, recatch and course heading fields retained",
                "transfer_reward": "same frozen implementation",
                "in_flight_commands_unchanged": True,
                "wider_command_scope": "takes effect only at the next original segment sample",
            }

        def step(self, raw):
            obs, terminal, reward, done, timeout, stats = super().step(raw)
            stats["transfer_command_course_clock_max"] = reward.new_tensor(self.course_progress)
            return obs, terminal, reward, done, timeout, stats

    return HotTransfer(world, recipe=options.recipe, stock_cap=options.stock_cap,
                       inherited_bins=options.inherited_bins, horizon=args.horizon, seed=args.seed)


def task_factory(args, options):
    from .fast_world import FastWorld

    world = FastWorld(args.worlds, device="cuda:0", grouped=args.grouped,
                      nconmax=args.nconmax, njmax=args.njmax)
    try:
        task = continuing_task(world, args, options)
        task.last_solve_meter = speed.LastSolveMeter(world)
        return task
    except BaseException:
        world.close()
        raise


def prepare(options):
    parent, _ = speed.read_parent(options.parent)
    task = parent["task"]
    course = task.get(incumbent.STATE, {})
    metadata = course.get("recipe", {})
    segment = task.get(speed.CARRIER, {}).get("segment", {})
    shaping = metadata.get("opposite_touchdown_shaping", {})
    if (task.get(transfer.STATE, {}).get("version") != transfer.VERSION
        or shaping.get("source_sha256") != transfer.SOURCE_SHA256
        or metadata.get("source_sha256") != incumbent.SOURCE_SHA256
        or v1.json_values(metadata) != segment.get("specialist")):
        raise ValueError("Select a published checkpoint with the exact native touchdown reward and live tracker")
    recipe = metadata
    if options.resume:
        saved = v1.resume_checkpoint(options.output.resolve(), options.resume)
        recipe = saved["task"].get(incumbent.STATE, {}).get("recipe", {})
        if recipe.get("transfer_continuation", {}).get("learner_sha256") != SOURCE_SHA256:
            raise ValueError("Use the original selected publication with --parent and a hot continuation with --resume")
    frontier = options.frontier if options.frontier is not None else recipe["frontier"]
    probe = options.probe_speed if options.probe_speed is not None else recipe["probe_speed"]
    options.recipe = incumbent.Recipe(tuple(metadata["anchors"]), frontier, probe, metadata["frontier_share"],
                                      metadata["probe_share"])
    targets, _ = options.recipe.distribution()
    if (not targets or (probe is not None and metadata["probe_share"] <= 0.)
        or any(not math.isfinite(x) or x <= 0. for x in targets)
        or any(a >= b for a, b in zip(targets, targets[1:]))):
        raise ValueError("Order the inherited anchors, frontier and optional higher probe")
    options.command_clock = course["clock"]
    options.stock_cap = task["run_speed_cap"]
    options.inherited_bins = tuple(metadata["bin_speeds_m_s"])
    options.speed_min = segment["speed_min_m_s"]
    options.speed_max = max(segment["speed_max_m_s"], *targets)
    options.bank_root = Path(segment["bank_root"])
    options.schedule_updates = segment["specialist_schedule_updates"]


def train(options, *, make_task=task_factory, stop_requested=lambda: False):
    prepare(options)
    return speed.train(options, make_task=make_task, stop_requested=stop_requested)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path, help="Selected published touchdown-refined PT")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", required=True, type=int, help="Total new updates since the selected parent")
    parser.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    parser.add_argument("--frontier", type=float, help="Override the principal moving speed on the next new segment")
    parser.add_argument("--probe-speed", type=float, help="Override the rarer higher speed on the next new segment")
    options = parser.parse_args(argv)
    if options.updates < 1:
        parser.error("--updates must be positive")
    return options


def main():
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    train(parse_args(), stop_requested=lambda: stopping)


if __name__ == "__main__":
    main()
