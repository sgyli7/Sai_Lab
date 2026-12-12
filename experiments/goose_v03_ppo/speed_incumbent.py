"""Raise the mature run command curriculum using the unchanged native actor and PPO."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import signal

import torch

from . import fast_train as v1, speed_train as speed
from .fast_task import FastVelocityTask, RUN_SPEEDS


STATE = "incumbent_command_course"
RECIPE_KIND = "mature_run_command_curriculum"
SOURCE_SHA256 = v1.digest(Path(__file__))


@dataclass(frozen=True)
class Recipe:
    anchors: tuple[float, float] = (.55, .70)
    frontier: float | None = None
    probe_speed: float | None = None
    frontier_share: float = .30
    probe_share: float = .05

    def distribution(self):
        if self.frontier is None:
            return (), ()
        exploration = self.probe_share if self.probe_speed is not None else 0.
        anchor_share = 1. - self.frontier_share - exploration
        values = (*self.anchors, self.frontier)
        shares = (.30 * anchor_share, .70 * anchor_share, self.frontier_share)
        return (values + (self.probe_speed,), shares + (exploration,)) if self.probe_speed is not None else (values, shares)


class IncumbentTask(FastVelocityTask):
    """Override only the forward request drawn at a native segment boundary."""

    def __init__(self, world, *, recipe, stock_cap, inherited_bins, horizon, seed):
        self.recipe = recipe
        self.course_progress = 0.
        super().__init__(world, skill="run", seed=seed)
        self.set_run_speed_cap(stock_cap)
        self.samples_per_update = horizon * world.num_envs
        requests, shares = recipe.distribution()
        self.bin_speeds = (*inherited_bins, *(value for value in requests if value not in inherited_bins))
        self.buckets = ("idle", *(f"vx{round(100 * value):03d}" for value in self.bin_speeds[1:]))
        if len(set(self.buckets)) != len(self.buckets):
            raise ValueError("Use command speeds with distinct 0.01 m/s bucket names")
        self.template_ids = torch.as_tensor([self.bin_speeds.index(value) for value in requests],
                                            device=self.dev, dtype=torch.long)
        self.templates = self.run_speeds.new_tensor(requests)
        self.thresholds = self.run_speeds.new_tensor(shares).cumsum(0)
        self._segment_random = None
        self.sampled = torch.nn.functional.pad(self.sampled, (0, len(self.buckets) - len(self.sampled)))

    def set_specialist_progress(self, progress):
        self.course_progress = progress

    def _draw(self, count, width):
        draw = super()._draw(count, width)
        if width == 21 and self.recipe.frontier is not None and self.course_progress > 0.:
            self._segment_random = draw[:, 3:5]
        return draw

    def _sample_segments(self, indices, initial=False):
        super()._sample_segments(indices, initial=initial)
        if self.recipe.frontier is None or self.course_progress == 0.:
            return
        draw = self._segment_random
        self._segment_random = None
        previous = self.bucket[indices]
        use_new = (previous != 0) & (draw[:, 0] < self.course_progress)
        template = (draw[:, 1, None] >= self.thresholds[:-1]).sum(1)
        bucket = torch.where(use_new, self.template_ids[template], previous)
        self.bucket[indices] = bucket
        self.request[indices, 0] = torch.where(use_new, self.templates[template], self.request[indices, 0])
        ids = torch.arange(len(self.buckets), device=self.dev)
        corrected_counts = (bucket[:, None] == ids).sum(0) - (previous[:, None] == ids).sum(0)
        self.sampled.add_(corrected_counts)

    def _stats(self, reward, healthy, active, *rest):
        stats = super()._stats(reward, healthy, active, *rest)
        for label in self.buckets[1:]:
            prefix = f"bucket_{label}"
            occupancy = stats[f"{prefix}_ticks"]
            stats[f"speed_{label}_ticks"] = occupancy
            stats[f"speed_{label}_requested_fraction"] = occupancy / self.samples_per_update
            stats[f"speed_{label}_safe_ticks"] = stats[f"{prefix}_healthy_ticks"]
            stats[f"speed_{label}_measured_speed_sum_m_s"] = stats[f"{prefix}_forward_sum_m_s"]
        meter = getattr(self, "last_solve_meter", None)
        if meter is not None:
            stats.update(meter.stats(self, healthy))
        return stats

    def specialist_metadata(self):
        values, shares = self.recipe.distribution()
        return {"recipe": RECIPE_KIND, "source_sha256": SOURCE_SHA256,
                "anchors": list(self.recipe.anchors), "frontier": self.recipe.frontier, "probe_speed": self.recipe.probe_speed,
                "frontier_share": self.recipe.frontier_share, "probe_share": self.recipe.probe_share,
                "mature_stock_cap_m_s": self.run_speed_cap, "bin_speeds_m_s": list(self.bin_speeds),
                "new_moving_command_law": dict(zip(values, shares, strict=True)),
                "curriculum": "mix stock and new moving draws only at the original segment boundary",
                "policy": "unchanged 266 observations, 18 absolute targets and 1.5 Hz phase"}

    def snapshot(self):
        return {**super().snapshot(), STATE: {"recipe": self.specialist_metadata(), "clock": self.course_progress}}

    def migrate_parent(self, state):
        original_width = state["sampled"].numel()
        sample_counts = torch.nn.functional.pad(state["sampled"], (0, len(self.buckets) - original_width))
        super().restore({**state, "sampled": sample_counts})
        self.course_progress = 0.
        for key in ("command", "request", "bucket", "remaining", "deadline", "age", "elapsed",
                    "motion_ticks", "settled_ticks", "desired_yaw", "stop_from_motion"):
            if not speed.identical_snapshot(getattr(self, key), state[key]):
                raise ValueError(f"Incumbent migration changed in-flight task state {key}")
        return {"mature_command": "parent command stays intact until its existing native segment ends",
                "world_and_learner": "native physical state, actor history, target, phase, optimizer and RNG inherited",
                "recipe_change": "new forward-speed command samples only"}

    def restore(self, state):
        saved = state[STATE]
        if saved["recipe"] != self.specialist_metadata():
            raise ValueError("A changed incumbent distribution requires a published --parent and new output")
        super().restore(state)
        self.course_progress = saved["clock"]


def task_factory(args, options):
    from .fast_world import FastWorld

    world = FastWorld(args.worlds, device="cuda:0", grouped=args.grouped,
                      nconmax=args.nconmax, njmax=args.njmax)
    try:
        task = IncumbentTask(world, recipe=options.recipe, stock_cap=options.stock_cap,
                             inherited_bins=options.inherited_bins, horizon=args.horizon, seed=args.seed)
        task.last_solve_meter = speed.LastSolveMeter(world)
        return task
    except BaseException:
        world.close()
        raise


def train(options, *, make_task=task_factory, stop_requested=lambda: False):
    parent, _ = speed.read_parent(options.parent)
    task = parent["task"]
    source = task.get(STATE, {}).get("recipe", {})
    if options.resume:
        saved = v1.resume_checkpoint(options.output.resolve(), options.resume)
        source = saved["task"].get(STATE, {}).get("recipe")
        if not source or source["recipe"] != RECIPE_KIND:
            raise ValueError("Use the incumbent segment checkpoint with --resume")
    selected = {}
    for key, default in Recipe().__dict__.items():
        value = getattr(options, key)
        selected[key] = value if value is not None else source.get(key, default) if options.resume else default
    selected["anchors"] = tuple(selected["anchors"])
    recipe = options.recipe = Recipe(**selected)
    targets, shares = recipe.distribution()
    ordered = targets if targets else recipe.anchors
    if (any(not math.isfinite(value) or value <= 0. for value in ordered)
        or any(a >= b for a, b in zip(ordered, ordered[1:]))
        or any(not math.isfinite(share) or share < 0. for share in (*shares, recipe.frontier_share, recipe.probe_share))
        or not 0. < recipe.frontier_share < 1. or not 0. <= recipe.probe_share < 1.
        or recipe.frontier_share + (recipe.probe_share if recipe.probe_speed is not None else 0.) >= 1.
        or (recipe.probe_speed is not None and (recipe.frontier is None or recipe.probe_share == 0.))):
        raise ValueError("Order the two positive anchors, frontier and optional probe; reserve positive weight for the anchors")
    options.stock_cap = task["run_speed_cap"]
    options.inherited_bins = tuple(task.get(STATE, {}).get("recipe", {}).get("bin_speeds_m_s", RUN_SPEEDS))
    if options.inherited_bins[:len(RUN_SPEEDS)] != RUN_SPEEDS:
        raise ValueError("Inherited incumbent bucket order no longer matches the frozen native task")
    options.speed_min = min((*targets, RUN_SPEEDS[1]))
    options.speed_max = max((*targets, options.stock_cap, *options.inherited_bins[len(RUN_SPEEDS):]))
    options.bank_root = speed.DEFAULT_BANK
    return speed.train(options, make_task=make_task, stop_requested=stop_requested)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", required=True, type=int, help="Total new updates from the parent")
    parser.add_argument("--resume", nargs="?", const="auto", metavar="CHECKPOINT")
    parser.add_argument("--anchors", nargs=2, type=float, metavar=("LOW", "HIGH"))
    parser.add_argument("--frontier", type=float, help="New principal faster speed (m/s)")
    parser.add_argument("--probe-speed", type=float, help="Optional rarer speed above the frontier (m/s)")
    parser.add_argument("--frontier-share", type=float)
    parser.add_argument("--probe-share", type=float)
    parser.add_argument("--schedule-updates", type=int, help="New updates to reach the command law (default 625)")
    options = parser.parse_args(argv)
    if options.updates < 1 or (options.schedule_updates is not None and options.schedule_updates < 1):
        parser.error("Both update counts must be positive")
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
