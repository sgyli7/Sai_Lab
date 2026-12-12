"""Measure R3 sampler throughput and replay actual CPU-authored controls on CUDA."""

from argparse import ArgumentParser
from time import perf_counter

import numpy as np
import torch

from .gpu import VectorWorld
from .plant import OUTPUT, write_json


def pulse(world, steps, action):
    torch.cuda.synchronize()
    start = perf_counter()
    invalid = world.invalid.clone()
    overflow = world.overflow.clone()
    for _ in range(steps):
        world.advance(action)
        invalid |= world.invalid
        overflow |= world.overflow
    torch.cuda.synchronize()
    return steps * world.num_envs / (perf_counter() - start), int(invalid.sum()), int(overflow.max())


def rate(worlds, steps):
    world = VectorWorld(worlds)
    u = torch.zeros((worlds, 18), dtype=torch.float32, device=world.device)
    pulse(world, 4, u)
    throughput, bad, overflow = pulse(world, steps, u)
    return {"worlds": worlds, "policy_steps_per_second": throughput,
            "invalid_worlds": bad, "overflow": overflow}


def native_rate(worlds, steps, scene=None):
    world = VectorWorld(worlds, device="cpu", backend="cpu", workers=min(worlds, 4) if scene else 8,
                        scene=scene)
    try:
        u = torch.zeros((worlds, 18), dtype=torch.float32)
        for _ in range(2):
            world.advance(u)
        begin = perf_counter()
        invalid = world.invalid.clone()
        for _ in range(steps):
            world.advance(u)
            invalid |= world.invalid
        return {"worlds": worlds, "policy_steps_per_second": worlds * steps / (perf_counter() - begin),
                "invalid_worlds": int(invalid.sum()), "workers": len(world.processes),
                "scene": scene, "terrain_worlds": sum(case[2] != "flat" for case in world.cases if len(case) == 3)}
    finally:
        world.close()


def fold():
    worlds = 4
    world = VectorWorld(worlds)
    references = [np.load(OUTPUT / "squat_teacher" / f"{mass}_{heat}.npz")
                  for mass in ("light", "heavy") for heat in ("cold", "hot")]
    targets = torch.as_tensor(np.stack([archive["targets"] for archive in references], axis=1),
                              device=world.device, dtype=torch.float32)
    reference = np.stack([v["qpos"] for v in references], axis=1)
    for archive in references:
        archive.close()
    snapshot = None
    stages = []
    states, com_heights = [world.qpos.cpu().numpy()], []
    invalid = torch.zeros(worlds, dtype=torch.bool, device=world.device)
    overflow = torch.zeros(worlds, dtype=torch.int32, device=world.device)
    for i, u in enumerate(targets):
        if i == 100:
            snapshot = world.snapshot()
        world.advance(u)
        if i == 109:
            expected = world.qpos.clone(), world.qvel.clone(), world.thermal.clone()
        states.append(world.qpos.cpu().numpy())
        com_heights.append(world.torso_com[:, 2].cpu().numpy() + .001)
        invalid |= world.invalid
        overflow |= world.overflow
    world.restore(snapshot)
    for u in targets[100:110]:
        world.advance(u)
    exact = all(torch.equal(a, b) for a, b in zip(
        expected, (world.qpos, world.qvel, world.thermal), strict=True))
    q = np.array(states)
    height = np.array(com_heights)
    hold = slice(270, 370)
    for i in range(worlds):
        stages.append({"mass": ("light", "heavy")[i // 2], "hot": bool(i % 2),
                       "worst_qpos_delta": float(np.abs(q - reference)[:, i].max()),
                       "final_qpos_delta": float(np.abs(q - reference)[-1, i].max()),
                       "fold_com_height_m": [float(height[hold, i].min()), float(height[hold, i].max())],
                       "fold_root_drop_m": [float(.015-q[hold, i, 2].max()),
                                            float(.015-q[hold, i, 2].min())],
                       "invalid": bool(invalid[i]), "overflow": int(overflow[i])})
    return {"cases": stages, "same_process_restore_bit_exact": exact,
            "mode": "Exact CPU teacher action replay, differential source-engine probe"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, nargs="+", default=[32, 128, 512, 1024])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--scene", choices=("terrain",))
    parser.add_argument("--mode", choices=("throughput", "cpu-throughput", "fold"), default="throughput")
    args = parser.parse_args()
    filenames = {"throughput": "gpu_throughput.json", "cpu-throughput": "cpu_throughput.json",
                 "fold": "gpu_fold_probe.json"}
    dest = OUTPUT / ("cpu_terrain_smoke.json" if args.scene else filenames[args.mode])
    if args.mode == "fold":
        report = fold()
    elif args.mode == "cpu-throughput":
        report = {"tested": [native_rate(worlds, args.steps, args.scene) for worlds in args.worlds]}
    else:
        report = {"tested": []}
        for worlds in args.worlds:
            try:
                result = rate(worlds, args.steps)
            except (RuntimeError, torch.OutOfMemoryError) as error:
                result = {"worlds": worlds, "error": str(error)}
            report["tested"].append(result)
            print(result, flush=True)
            write_json(dest, report)
        usable = [row for row in report["tested"] if not row.get("error")
                  and row["invalid_worlds"] == 0 and row["overflow"] == 0]
        fastest = max((row["policy_steps_per_second"] for row in usable), default=0.)
        report["selected_worlds"] = next((row["worlds"] for row in usable
                                          if row["policy_steps_per_second"] >= fastest * .95), None)
    print(report, flush=True)
    write_json(dest, report)


if __name__ == "__main__":
    main()
