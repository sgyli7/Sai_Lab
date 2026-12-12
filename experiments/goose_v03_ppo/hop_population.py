"""Export and search the native synchronous-hop pattern on the R3 plant."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .hop_search import HIGH, IDLE, LOW, MEAN, NAMES, pattern, pose_knots
from .plant import ARTIFACTS, NativeWorld, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json


def knots(p):
    _, load, push, depth, stretch, tuck, land, ratio, sweep, reach, toe, lift_toe = p[:, :12].unbind(1)
    knee = torch.stack((land, depth, stretch, tuck, land), dim=1)
    hip_land = -.66 * land + reach
    hip = torch.stack((hip_land, -ratio * depth, -.60 * stretch - sweep, -.67 * tuck + reach, hip_land), dim=1)
    ankle = -(hip + knee) + torch.stack((land * 0. + .02, land * 0. + .01,
                                         -toe, lift_toe, land * 0. + .02), dim=1)
    phase = torch.stack((load * 0., load, load + push, (1. + load + push) * .5,
                         load * 0. + 1.), dim=1)
    return phase, torch.stack((hip, knee, ankle), dim=2)


class Pattern(nn.Module):
    def __init__(self, spec, dtype=torch.float32):
        super().__init__()
        self.register_buffer("idle", torch.as_tensor(IDLE, dtype=dtype))
        self.register_buffer("lower", torch.as_tensor(spec.command_ranges[:, 0], dtype=dtype))
        self.register_buffer("upper", torch.as_tensor(spec.command_ranges[:, 1], dtype=dtype))

    def forward(self, obs, moving, u, p, breaks, vectors):
        i = (u[:, None] >= breaks[:, 1:]).sum(1).clamp(max=3)
        left = breaks.gather(1, i[:, None])[:, 0]
        right = breaks.gather(1, (i + 1)[:, None])[:, 0]
        mix = (u - left) / (right - left)
        mix = mix.square() * (3. - 2. * mix)
        a = vectors.gather(1, i[:, None, None].expand(-1, 1, 3))[:, 0]
        b = vectors.gather(1, (i + 1)[:, None, None].expand(-1, 1, 3))[:, 0]
        hip, knee, ankle = (a + mix[:, None] * (b - a)).unbind(1)
        pitch = torch.atan2(-obs[:, 0], obs[:, 2])
        roll = torch.atan2(obs[:, 1], obs[:, 2])
        hip = hip + (p[:, 14] * (obs[:, 6] - .30)).clamp(-.24, .24)
        ankle = ankle + (p[:, 12] * (p[:, 16] - pitch) - p[:, 13] * obs[:, 4]).clamp(-.60, .60)
        balance = (-.9 * pitch - .09 * obs[:, 4]).clamp(-.30, .30)
        right_sagittal = torch.stack((torch.where(moving, hip, self.idle[8]),
                                       torch.where(moving, knee, self.idle[9]),
                                       torch.where(moving, ankle, self.idle[10] + balance)), dim=1)
        roll_fix = torch.where(moving, (-p[:, 15] * roll - .04 * obs[:, 3]).clamp(-.26, .26),
                               (-.5 * roll - .04 * obs[:, 3]).clamp(-.20, .20))
        len_base = obs.shape[0]
        base = torch.cat((self.idle[:8].expand(len_base, -1), right_sagittal,
                          roll_fix[:, None], self.idle[12:14].expand(len_base, -1),
                          -right_sagittal, roll_fix[:, None]), dim=1)
        previous = obs[:, 45:63]
        gain = torch.where(moving, obs.new_tensor(.80), obs.new_tensor(.26))[:, None]
        return (previous + gain * (base.clamp(self.lower, self.upper) - previous)).clamp(self.lower, self.upper)


class Export(nn.Module):
    def __init__(self, spec, params):
        super().__init__()
        self.pattern = Pattern(spec)
        self.register_buffer("p", torch.as_tensor(params, dtype=torch.float32)[None])
        breaks, vectors = knots(self.p)
        self.register_buffer("breaks", breaks)
        self.register_buffer("vectors", vectors)

    def forward(self, input1, input2):
        phase = (torch.atan2(input2[:, 1], input2[:, 2]) / math.tau).remainder(1.)
        n = input1.shape[0]
        return self.pattern(input1, input2[:, 0] > 0., phase,
                            self.p.expand(n, -1), self.breaks.expand(n, -1), self.vectors.expand(n, -1, -1))


def read_params(path):
    params = np.asarray(json.loads(path.read_text())["params"], dtype=np.float64)
    if (params.shape != MEAN.shape or not np.isfinite(params).all()
            or np.any(params < LOW - 1.e-6) or np.any(params > HIGH + 1.e-6)):
        raise ValueError(f"Expected valid hop_search parameters in {path}")
    return params


def parity(spec, params, path, command):
    import onnxruntime as ort

    rng = np.random.default_rng(719)
    random_params = rng.uniform(LOW, HIGH, (256, len(MEAN)))
    random_params[0] = params
    n = len(random_params)
    obs = rng.normal(0., .4, (n, 63))
    obs[:, 2] = rng.uniform(-1., 1., n)
    moving = rng.random(n) > .25
    phase = rng.uniform(0., 1., n)
    phase[:10] = (0., .25, .5, .75, 1., .99999, .01, .40, .52, .76)
    lower, upper = spec.command_ranges.T
    reference = np.stack([pattern(p, pose_knots(p), u, x, x[45:63], move, lower, upper)
                          for x, move, u, p in zip(obs, moving, phase, random_params, strict=True)])
    p = torch.from_numpy(random_params)
    arg = [torch.from_numpy(x) for x in (obs, moving, phase)]
    torch_result = Pattern(spec, torch.float64)(*arg, p, *knots(p)).numpy()
    torch_error = float(np.max(np.abs(reference - torch_result)))
    engine_options = ort.SessionOptions()
    engine_options.intra_op_num_threads = engine_options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(path), sess_options=engine_options, providers=["CPUExecutionProvider"])
    encoded = np.stack((moving * command, np.sin(math.tau * phase), np.cos(math.tau * phase)), axis=1)
    reference = np.stack([pattern(params, pose_knots(params), u % 1., x, x[45:63], move, lower, upper)
                          for x, move, u in zip(obs, moving, phase, strict=True)])
    onnx_result = runtime.run(None, {"input1": obs.astype("f"), "input2": encoded.astype("f")})[0]
    onnx_error = float(np.max(np.abs(reference - onnx_result)))
    if not (torch_error < 1.e-10 and onnx_error < 1.e-5):
        raise RuntimeError(f"Pattern parity mismatch: Torch {torch_error:g}, ONNX {onnx_error:g}")
    return {"torch_max_error_rad": torch_error, "onnx_max_error_rad": onnx_error}


def export_onnx(params, output, command=.30, spec=None, verify=True):
    import onnx
    from tempfile import TemporaryDirectory

    spec = NativeWorld("light").spec if spec is None else spec
    output.parent.mkdir(parents=True, exist_ok=True)
    actor = Export(spec, params).eval()
    with TemporaryDirectory(prefix=".hop-export-", dir=output.parent) as staging:
        path = Path(staging) / output.name
        example = torch.zeros(2, 63)
        example[:, 2] = 1.
        with torch.inference_mode():
            torch.onnx.export(actor, (example, torch.tensor([[command, 0., 1.], [0., 0., 1.]])), path,
                              input_names=["input1", "input2"], output_names=["targets"], opset_version=17,
                              dynamic_axes={key: {0: "N"} for key in ("input1", "input2", "targets")}, dynamo=False)
        artifact = onnx.load(path)
        onnx.helper.set_model_props(artifact, {
            "hop_clock_hz": str(1. / params[0]), "hop_command_mps": str(command),
            "hop_clock_initial_phase_rad": "0", "policy_dt_s": str(POLICY_DT),
            "joint_order": json.dumps(spec.names), "output_unit": "absolute radians",
            "pattern_params": json.dumps(dict(zip(NAMES, map(float, params), strict=True))),
        })
        onnx.checker.check_model(artifact)
        onnx.save(artifact, path)
        errors = parity(spec, params, path, command) if verify else {}
        path.replace(output)
    return errors



class Rollout:
    """Evaluate one parameter vector in each mass/thermal corner, entirely on device."""

    def __init__(self, world):
        self.world = world
        self.dev = world.device
        self.actor = Pattern(world.spec).to(self.dev)
        self.qadr = torch.as_tensor(world.spec.qpos_adr, device=self.dev)
        self.vadr = torch.as_tensor(world.spec.qvel_adr, device=self.dev)
        self.previous = torch.as_tensor(world.spec.neutral, device=self.dev,
                                        dtype=torch.float32).repeat(world.num_envs, 1)
        n = world.num_envs
        p = torch.as_tensor(MEAN, device=self.dev, dtype=torch.float32).repeat(n, 1)
        breakpoints, vectors = knots(p)
        moving = torch.zeros(n, dtype=torch.bool, device=self.dev)
        phase = torch.zeros(n, device=self.dev)
        for _ in range(round(2. / POLICY_DT)):
            self.previous = self.actor(self.observe(self.previous), moving, phase, p, breakpoints, vectors)
            world.advance(self.previous)
        self.standing = world.snapshot()
        self.origin = world.torso_com[:, :2].clone()
        self.heading = world.torso_rot[:, :2, 0].clone()
        healthy = (~world.invalid & self.previous.isfinite().all(1)
                   & (world.torso_rot[:, 2, 2] > .95) & (world.torso_com[:, 2] > .18))
        if not bool(healthy.all()):
            raise RuntimeError("Standard standing prelude failed in at least one variant")

    def observe(self, previous):
        w = self.world
        rot = w.torso_rot
        local_v = torch.bmm(w.qvel[:, None, :3], rot).squeeze(1)
        return torch.cat((rot[:, 2, :], w.qvel[:, 3:6], local_v, w.qpos[:, self.qadr],
                          w.qvel[:, self.vadr], previous), dim=1).nan_to_num(0., 0., 0.)

    @torch.no_grad()
    def evaluate(self, candidates, cycles, stop_seconds, forward_priority=False):
        w = self.world
        w.restore(self.standing)
        # FastWorld's public order is four contiguous physical corners.
        p = torch.as_tensor(candidates, device=self.dev, dtype=torch.float32).repeat(4, 1)
        points, vectors = knots(p)
        frames = np.rint(candidates[:, 0] * cycles / POLICY_DT)
        moving_ticks = torch.as_tensor(frames, device=self.dev, dtype=torch.long).repeat(4)
        max_ticks = int(frames.max())
        stop_ticks = round(stop_seconds / POLICY_DT)
        previous = self.previous
        z = torch.zeros(w.num_envs, device=self.dev)
        failed = z.bool()
        # Solve-level bilateral flight and touchdown tracking.
        covered = z[:, None].expand(-1, cycles).clone()
        cycle_score = covered.clone()
        all_air = z.clone()
        gap = z.clone()
        flight_x = z.clone()
        exit_x = z.clone()
        recent_both = z + 999.
        landing_wait = z.clone()
        single_solves = z.clone()
        takeoff_cycle = z.long()
        best_air = z.clone()
        best_gap = z.clone()
        best_forward = z.clone()
        forward_move = z.clone()
        current_x = z.clone()
        max_rom = z.clone()
        max_forbidden = z.clone()
        min_self = z.clone()
        safe_steps = z.clone()
        min_up = z + 1.
        max_lateral = z.clone()
        bilateral_push = z.clone()
        imbalance = z.clone()
        rom_cost = z.clone()
        stop_anchor = self.origin.clone()
        stop_drift = z.clone()
        quiet_tail = z.clone()
        speed_at_end = z.clone()

        for tick in range(max_ticks + stop_ticks):
            advancing = (tick < moving_ticks + stop_ticks) & ~failed
            moving = (tick < moving_ticks) & advancing
            phase = (tick * POLICY_DT / p[:, 0]).remainder(1.)
            targets = self.actor(self.observe(previous), moving, phase, p, points, vectors)
            previous = torch.where(advancing[:, None], targets, previous)
            w.advance(previous)

            xy = w.torso_com[:, :2].nan_to_num(0., 0., 0.)
            offset = xy - self.origin
            x_before = current_x
            current_x = (offset * self.heading).sum(1)
            lateral = offset[:, 1] * self.heading[:, 0] - offset[:, 0] * self.heading[:, 1]
            forward_move = torch.where(moving, current_x, forward_move)
            load = w.foot_load.nan_to_num(0., 0., 0.).clamp_min(0.)
            clearance = w.clearance.amin(2).nan_to_num(0., 0., 0.)
            up = w.torso_rot[:, 2, 2].nan_to_num(0., 0., 0.)
            rom = w.rom_excess.amax(1).nan_to_num(1., 1., 1.)
            forbidden = w.forbidden.amax(1).nan_to_num(1.e4, 1.e4, 1.e4)
            self_pen = w.self_pen.amin(1).nan_to_num(-1., -1., -1.)
            unsafe = ((up < .70) | (w.torso_com[:, 2] < .17) | w.invalid
                      | (rom > .035) | (self_pen < -.003) | (forbidden > 2.)
                      | ~w.torso_com.isfinite().all(1))
            failed |= advancing & unsafe
            safe_steps += advancing & ~unsafe
            rom_cost += advancing * (rom - .001).clamp(0., .06)
            max_rom = torch.maximum(max_rom, torch.where(advancing, rom, 0.))
            max_forbidden = torch.maximum(max_forbidden, torch.where(advancing, forbidden, 0.))
            min_self = torch.minimum(min_self, torch.where(advancing, self_pen, 0.))
            min_up = torch.minimum(min_up, torch.where(advancing, up, 1.))
            max_lateral = torch.maximum(max_lateral, advancing * lateral.abs())
            healthy_move = moving & ~unsafe
            normalized = load / (9.81 * w.masses[:, None, None])
            bilateral_push += healthy_move * (2. * normalized.amin(2) - 1.).clamp(0., 2.).mean(1)
            imbalance += healthy_move * ((load > 5.).sum(2) == 1).float().mean(1)
            speed = w.qvel[:, :2].nan_to_num(0., 0., 0.).norm(dim=1)
            late_stop = advancing & (tick >= moving_ticks + max(0, stop_ticks - 25))
            anchor = advancing & (tick == moving_ticks + max(0, stop_ticks - 25))
            stop_anchor = torch.where(anchor[:, None], xy, stop_anchor)
            stop_drift = torch.maximum(stop_drift, late_stop * (xy - stop_anchor).norm(dim=1))
            quiet = (speed < .06) & (up > .95) & (load > 5.).all(2).all(1)
            quiet_tail = torch.where(advancing, torch.where(late_stop & quiet, quiet_tail + 1, 0.), quiet_tail)
            speed_at_end = torch.where(advancing, speed, speed_at_end)
            for slot in range(SUBSTEPS):
                # Interpolate boundary progress only for the displacement metric.
                # Load and clearance come from each actual 200 Hz solve.
                x = torch.lerp(x_before, current_x, slot / SUBSTEPS)
                both = (load[:, slot] > 5.).all(1)
                single = (load[:, slot] > 5.).sum(1) == 1
                airborne = healthy_move & (load[:, slot] <= .5).all(1) & (clearance[:, slot] > 0.)
                fresh = airborne & (all_air == 0.) & (recent_both <= 20.)
                takeoff_cycle = torch.where(fresh, (phase * 0. + tick * POLICY_DT / p[:, 0]).long()
                                            .clamp(max=cycles - 1), takeoff_cycle)
                flight_x = torch.where(fresh, x, flight_x)
                live = (all_air > 0.) | fresh
                in_air = live & airborne & (landing_wait == 0.)
                all_air += in_air
                gap = torch.where(in_air, torch.maximum(gap, clearance[:, slot]), gap)
                exit_x = torch.where(in_air, x, exit_x)
                landing_wait += live & ~in_air
                single_solves += live & ~in_air & single
                touch = healthy_move & live & both & ~in_air & (landing_wait <= 22.)
                displacement = exit_x - flight_x
                duration = all_air * PHYSICS_DT
                weight = normalized[:, slot].sum(1)
                soft = (1. + .35 * (weight - 2.).clamp(0., 6.)).reciprocal()
                synched = (single_solves <= 4.) & (landing_wait <= 12.)
                counted = touch & synched & (duration >= .03) & (gap >= .01) & (displacement >= .01)
                # Shaping gives the optimizer a signal for sub-threshold forward flights.
                quality = (7. * duration.clamp(max=.17) + 30. * gap.clamp(max=.065)
                           + 55. * displacement.clamp(-.045, .15)) * soft
                quality = quality.clamp_min(0.) * torch.where(synched, 1., .35)
                if forward_priority:
                    visible_progress = ((duration/.055).clamp(0.,1.) * (gap/.012).clamp(0.,1.)
                                        * (displacement/.014).clamp(0.,2.5))
                    quality += torch.where(synched, 10.*visible_progress, 0.)
                idx = takeoff_cycle[:, None]
                score = cycle_score.gather(1, idx)[:, 0]
                cycle_score.scatter_(1, idx, torch.where(touch, torch.maximum(score, quality), score)[:, None])
                credit = covered.gather(1, idx)[:, 0]
                covered.scatter_(1, idx, torch.maximum(credit, counted.float())[:, None])
                best_air = torch.maximum(best_air, torch.where(touch & synched, duration, 0.))
                best_gap = torch.maximum(best_gap, torch.where(touch & synched, gap, 0.))
                best_forward = torch.maximum(best_forward, torch.where(touch & synched, displacement, 0.))
                end = touch | (landing_wait > 22.) | ~healthy_move
                all_air = torch.where(end, 0., all_air)
                gap = torch.where(end, 0., gap)
                landing_wait = torch.where(end, 0., landing_wait)
                single_solves = torch.where(end, 0., single_solves)
                recent_both = torch.where(both & healthy_move, 0., recent_both + 1.)

        complete = ~failed
        settle = complete & (quiet_tail >= min(15, stop_ticks)) & (stop_drift < .06)
        full_fraction = safe_steps / (moving_ticks + stop_ticks)
        motion_speed = forward_move / (moving_ticks * POLICY_DT)
        contacts_clean = (max_rom <= .012) & (max_forbidden <= .5) & (min_self >= -.002)
        score = (cycle_score.mean(1) + .50 * cycle_score.amin(1) + 1.7 * covered.mean(1)
                 + 1.25 * motion_speed.clamp(-.5, .65) + .30 * bilateral_push / moving_ticks
                 - .65 * imbalance / moving_ticks + 3. * full_fraction - 2. * failed.float()
                 + .50 * contacts_clean.float() + .65 * settle.float() - 3. * (1. - min_up)
                 - 2. * max_lateral - 4. * stop_drift.clamp(max=.5) - .50 * speed_at_end.clamp(max=2.)
                 - 70. * (max_rom - .001).clamp(max=.06).clamp_min(0.)
                 - 100. * rom_cost / (moving_ticks + stop_ticks)
                 - .20 * max_forbidden.clamp(max=6.) - 100. * (-min_self).clamp(max=.01))
        metrics = torch.stack((score, covered.sum(1), best_air, best_gap, best_forward,
                               motion_speed, max_rom, max_forbidden, min_self, min_up,
                               full_fraction, settle.float(), stop_drift, contacts_clean.float()), dim=1)
        return metrics.reshape(4, len(candidates), -1).cpu().numpy()


STAT_NAMES = ("score", "qualified_cycles", "best_air_s", "best_gap_m", "best_air_dx_m", "mean_dx_mps",
              "max_rom_rad", "max_forbidden_n", "min_self_m", "torso_up_min", "finish_fraction",
              "settled", "stop_drift_m", "contacts_clean")
CORNERS = ("light_cold", "light_hot", "heavy_cold", "heavy_hot")
DEFAULT = ARTIFACTS / "goose_v03r3_hop_20261203" / "population"


def describe(params, scores, index):
    return {"params": params[index].tolist(),
            "robust_score": float(.55 * scores[:, index, 0].mean() + .45 * scores[:, index, 0].min()),
            "corner_metrics": {corner: dict(zip(STAT_NAMES, metrics.tolist(), strict=True))
                               for corner, metrics in zip(CORNERS, scores[:, index], strict=True)}}


def search(args):
    import fcntl
    import signal
    from contextlib import ExitStack
    from time import perf_counter

    from .fast_campaign import GPU_LOCK
    from .fast_world import FastWorld

    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        for path in (GPU_LOCK, args.output / ".population.lock"):
            fd = resources.enter_context(path.open("a"))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                raise RuntimeError(f"Another job holds {path}") from err
        if next(args.output.glob("generation_*.json"), None):
            raise FileExistsError("Choose a fresh output directory. Use --from-policy to seed a continuation.")
        world = FastWorld(args.worlds, nconmax=args.nconmax, njmax=args.njmax)
        resources.callback(world.close)
        torch.set_num_threads(1)
        rollout = Rollout(world)
        initial = MEAN if args.from_policy is None else read_params(args.from_policy)
        mean = initial.copy()
        scale = (HIGH - LOW) * .22 * args.spread
        rng = np.random.default_rng(args.seed)
        champion = mean.copy()
        best = None
        n = args.worlds // 4
        for generation in range(1, args.generations + 1):
            start = perf_counter()
            params = np.clip(mean + scale * rng.standard_normal((n, len(mean))), LOW, HIGH)
            params[:3] = (champion, mean, initial)
            scores = rollout.evaluate(params, args.cycles, args.stop, args.forward_priority)
            if not np.isfinite(scores).all():
                raise RuntimeError("Nonfinite population score")
            score = .55 * scores[:, :, 0].mean(0) + .45 * scores[:, :, 0].min(0)
            rank = np.argsort(-score, kind="stable")
            champion = params[rank[0]].copy()
            elites = params[rank[:max(4, math.ceil(n * args.elite_fraction))]]
            mean = .25 * mean + .75 * elites.mean(0)
            scale = np.maximum((HIGH - LOW) * .013, .30 * scale + .70 * elites.std(0))
            picked = []
            for index in rank:
                if any(np.allclose(params[index], params[prior], atol=1.e-9, rtol=0.) for prior in picked):
                    continue
                picked.append(index)
                if len(picked) == args.export_top:
                    break
            top = []
            for place, index in enumerate(picked, 1):
                stem = f"generation_{generation:03d}_rank_{place:02d}"
                onnx_path = args.output / f"{stem}.onnx"
                row = describe(params, scores, index)
                errors = export_onnx(params[index], onnx_path, args.command_mps, world.spec)
                row.update(actor=onnx_path.name, actor_sha256=digest(onnx_path), **errors)
                top.append(row)
            row = {**top[0], "generation": generation, "names": NAMES, "cycles": args.cycles,
                   "forward_priority": args.forward_priority,
                   "seconds": perf_counter() - start, "stop_s": args.stop, "worlds": args.worlds,
                   "seed_source": str(args.from_policy) if args.from_policy else None,
                   "mean": mean.tolist(), "spread": scale.tolist(), "ranked": top}
            write_json(args.output / f"generation_{generation:03d}.json", row)
            if best is None or row["robust_score"] > best["robust_score"]:
                best = row
                best_path = args.output / "best.onnx"
                export_onnx(champion, best_path, args.command_mps, world.spec)
                write_json(args.output / "best.json", {**best, "actor": best_path.name,
                                                       "actor_sha256": digest(best_path)})
            print(json.dumps({k: row[k] for k in ("generation", "robust_score", "seconds", "actor", "corner_metrics")}),
                  flush=True)
            if stopped:
                break

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--params", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--command-mps", type=float, default=.30)
    gpu = commands.add_parser("search")
    gpu.add_argument("--output", type=Path, default=DEFAULT)
    gpu.add_argument("--from-policy", type=Path)
    gpu.add_argument("--worlds", type=int, choices=(2048, 4096), default=2048)
    gpu.add_argument("--generations", type=int, default=12)
    gpu.add_argument("--cycles", type=int, choices=range(6, 13), default=6)
    gpu.add_argument("--stop", type=float, default=1.5)
    gpu.add_argument("--command-mps", type=float, default=.30)
    gpu.add_argument("--seed", type=int, default=74)
    gpu.add_argument("--spread", type=float, default=.6)
    gpu.add_argument("--elite-fraction", type=float, default=.12)
    gpu.add_argument("--forward-priority", action="store_true")
    gpu.add_argument("--export-top", type=int, default=3)
    gpu.add_argument("--nconmax", type=int, default=64)
    gpu.add_argument("--njmax", type=int, default=320)
    args = parser.parse_args(argv)
    if not math.isfinite(args.command_mps) or args.command_mps <= 0.:
        parser.error("Command speed must be positive and finite")
    if args.command == "search":
        if not (1 <= args.generations and .50 <= args.stop <= 5.
                and .03 <= args.spread <= 2. and .01 <= args.elite_fraction <= .5
                and 1 <= args.export_top <= 16 and min(args.nconmax, args.njmax) > 0):
            parser.error("Invalid generation, stop duration, search spread, elite fraction or export count")
        search(args)
        return
    params = read_params(args.params)
    print(json.dumps(export_onnx(params, args.output, args.command_mps)), flush=True)


if __name__ == "__main__":
    main()
