"""Compare one touchdown-credit refinement with the same mature q2400 run continuation."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal

from . import fast_train as v1, speed_incumbent as incumbent, speed_train as speed

PARENT_UPDATE = 2400
PARENT_SHA256 = "18470fd27119cddb333902ce79edefe6ea0019a9e5187f753406da955db53d72"
BUDGET = 750
SOURCE_SHA256 = v1.digest(Path(__file__))


def continuing_task(task_type, world, args, options):
    """Bind only the comparison clock and immutable parent recipe to the new task."""

    class ContinuingTransfer(task_type):
        def set_specialist_progress(self, _comparison_clock):
            super().set_specialist_progress(options.command_clock)

        def specialist_metadata(self):
            return {**super().specialist_metadata(), "transfer_comparison": {
                "learner_sha256": SOURCE_SHA256,
                "parent_update": PARENT_UPDATE,
                "matched_control_update": PARENT_UPDATE + BUDGET,
                "new_update_budget": BUDGET,
                "actual_speed_course_clock": options.command_clock,
                "runner_progress_scope": "comparison progress only; the inherited command clock stays mature",
                "first_contact_credit": "empty at the fork; only newly observed physical transfer events can earn credit",
            }}

        def migrate_parent(self, state):
            report = super().migrate_parent(state)
            self.set_specialist_progress(options.command_clock)
            migrated = self.snapshot()
            inherited = state[incumbent.STATE]
            current = migrated[incumbent.STATE]
            if current["clock"] != inherited["clock"] or any(
                current["recipe"].get(key) != value for key, value in inherited["recipe"].items()
            ):
                raise ValueError("Touchdown-credit refinement changed the inherited command distribution")
            for key in state.keys() - {incumbent.STATE, speed.CARRIER, "world", "history", "phase", "last_target", "rng"}:
                if not speed.identical_snapshot(migrated.get(key), state[key]):
                    raise ValueError(f"Touchdown-credit refinement changed inherited task state {key}")
            contact = migrated["transfer_shaping"]["contact"]
            if (any((contact[key] != -1).any() for key in ("old_side", "candidate_side"))
                or any(contact[key].any() for key in ("candidate_ticks", "air_pending", "recatch_ticks"))):
                raise ValueError("New touchdown tracker contained contact credit at the fork")
            return {**report, "in_flight_commands_unchanged": True,
                    "inherited_speed_course_clock": options.command_clock,
                    "new_tracker": "empty until a physical stance, takeoff and first touchdown are observed"}

        def step(self, raw):
            obs, terminal, reward, done, timeout, stats = super().step(raw)
            stats["transfer_command_course_clock_max"] = reward.new_tensor(self.course_progress)
            return obs, terminal, reward, done, timeout, stats

    return ContinuingTransfer(world, recipe=options.recipe, stock_cap=options.stock_cap,
                              inherited_bins=options.inherited_bins, horizon=args.horizon, seed=args.seed)


def task_factory(args, options):
    from .fast_world import FastWorld
    from .speed_transfer_task import TransferTask

    world = FastWorld(args.worlds, device="cuda:0", grouped=args.grouped,
                      nconmax=args.nconmax, njmax=args.njmax)
    try:
        task = continuing_task(TransferTask, world, args, options)
        task.last_solve_meter = speed.LastSolveMeter(world)
        return task
    except BaseException:
        world.close()
        raise


def prepare(options):
    parent, source = speed.read_parent(options.parent)
    if parent["update"] != PARENT_UPDATE or source["checkpoint_sha256"] != PARENT_SHA256:
        raise ValueError("This matched experiment uses the verified winner_frontier q2400 PT and ONNX")
    task = parent["task"]
    course = task[incumbent.STATE]
    segment = task[speed.CARRIER]["segment"]
    recipe = course["recipe"]
    if (course["clock"] != 1. or task["progress"] != 1. or recipe["recipe"] != incumbent.RECIPE_KIND
        or recipe["source_sha256"] != incumbent.SOURCE_SHA256 or v1.json_values(recipe) != segment["specialist"]):
        raise ValueError("The q2400 parent does not match the mature frozen incumbent command recipe")
    options.recipe = incumbent.Recipe(tuple(recipe["anchors"]), recipe["frontier"], recipe["probe_speed"],
                                      recipe["frontier_share"], recipe["probe_share"])
    options.command_clock = course["clock"]
    options.stock_cap = task["run_speed_cap"]
    options.inherited_bins = tuple(recipe["bin_speeds_m_s"])
    options.speed_min = segment["speed_min_m_s"]
    options.speed_max = segment["speed_max_m_s"]
    options.bank_root = Path(segment["bank_root"])
    options.schedule_updates = segment["specialist_schedule_updates"]


def train(options, *, make_task=task_factory, stop_requested=lambda: False):
    if not 1 <= options.updates <= BUDGET:
        raise ValueError(f"Total new updates must be within 1–{BUDGET}")
    prepare(options)
    return speed.train(options, make_task=make_task, stop_requested=stop_requested)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=BUDGET, help="Total new updates from q2400, at most 750")
    parser.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    return parser.parse_args(argv)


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
