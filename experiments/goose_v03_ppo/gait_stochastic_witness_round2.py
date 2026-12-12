"""Deterministic CPU search for actual stochastic PPO gait witnesses."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import torch
from torch.nn import functional as F

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_momentum_eval import STEP
from .gait_momentum import MomentumTargets
from .gait_pace_probe import contacts
from .gait_retarget import feet
from .gait_rhythm import terrain_starts
from .gait_rhythm_eval import RhythmActor, session
from .incremental import float_array, frame
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .policy import ActionMap, HISTORY
from .terrain import ground_heights, load_terrain_model, terrain_identity


ROOT = OUTPUT / "gait_exact_ppo_round2"
ACTOR = ROOT / "actor_00050.onnx"
WEIGHTS = ROOT / "update_00050.pt"
OUT = OUTPUT / "gait_stochastic_witness_round2"
SCENES = ("flat", "heldout-mild-5", "heldout-moderate-6")
SEEDS = tuple(range(261203000, 261203064))
ENTRY = 13.18
DURATION = 6.
SPEED = .18
TICKS = round(DURATION / POLICY_DT)
WORK = {}


class SampledModel:
    """Run the checkpoint MLP and sample before the actual training action map."""

    def __init__(self, state, spec, limits):
        self.mean = state["obs_normalizer._mean"]
        self.denominator = state["obs_normalizer._std"] + .01
        self.layers = [(state[f"mlp.{i}.weight"], state[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
        self.std = state["distribution.log_std_param"].clamp(np.log(.001), np.log(.60)).exp()
        self.action = MomentumTargets(spec, limits)
        self.noise = None
        self.index = 0

    def set_noise(self, noise):
        self.noise = noise
        self.index = 0

    @torch.inference_mode()
    def run(self, outputs, inputs):
        obs = torch.from_numpy(inputs["obs"])
        x = (obs - self.mean) / self.denominator
        for w, b in self.layers[:-1]:
            x = F.elu(F.linear(x, w, b))
        x = F.linear(x, *self.layers[-1])
        if self.noise is not None:
            x = x + self.noise[self.index] * self.std
            self.index += 1
        return [self.action(x, obs).numpy()]


def begin(scene):
    world = NativeWorld("light", False, model=load_terrain_model("light", scene))
    q = world.spec.stand.copy()
    q[:3] += terrain_starts([("light", False, scene)])[0]
    world.reset(qpos=q)
    trace = RawTrace(world)
    soles = []
    lower, upper = float_array(world.spec.command_ranges).T
    encoder = ActionMap(lower, float_array(world.spec.neutral), upper, stable_stance=True)
    qadr, dadr = (torch.as_tensor(a.copy(), dtype=torch.long)
                  for a in (world.spec.qpos_adr, world.spec.qvel_adr))
    acts = []
    past, previous = [], world.spec.neutral.copy()
    with np.load(STEP) as src:
        recorded = src["targets"][:round(ENTRY/POLICY_DT)]

    def observer(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        soles.append(p)

    terrain_height = ground_heights(world.model, world.data.site_xpos[trace.sites,:2])
    for action in recorded:
        past = [*past[-(HISTORY-1):], frame(world, encoder, previous, qadr, dadr)]
        world.step(action, observer)
        acts.append(action.copy())
        previous = action.copy()
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-SUBSTEPS:]
        if first_safety_fault(recent, world.spec):
            break
    fault = first_safety_fault(trace, world.spec)
    entry = dict(safety=score_safety(trace, world.spec), fault=fault,
                 force_n=trace.rows[-1]["foot_force"].tolist(),
                 shoe_ground_z_m=terrain_height.tolist(), initial_qpos=q.tolist(),
                 scene=terrain_identity("light", scene))
    phase = np.pi/2. if entry["force_n"][0] > entry["force_n"][1] else 3.*np.pi/2.
    heading = world.data.xmat[trace.torso].reshape(3, 3)[:2, 0].copy()
    heading /= max(np.linalg.norm(heading), 1.e-12)
    return (world, trace, np.asarray(soles), np.array(acts), np.asarray(past),
            encoder.encode(float_array(previous)).numpy(), phase, heading, entry)


def sample(mode, seed):
    if mode == "G0":
        return None
    rs = np.random.default_rng(seed)
    green = rs.standard_normal((TICKS+2, 18))
    white = green[2:] if mode == "G1" else (green[:-2]+green[1:-1]+green[2:])/np.sqrt(3.)
    return torch.from_numpy(white.astype(np.float32))


def move(world, runtime, heading):
    trace = RawTrace(world)
    sites, actions = [], []

    def observe(w, before, record):
        trace(w, before, record)
        p, _ = feet(trace.scratch, trace.sites)
        sites.append(p)

    for _ in range(TICKS):
        action = runtime.command(world, SPEED)
        world.step(action, observe)
        actions.append(action.copy())
        recent = RawTrace.__new__(RawTrace)
        recent.rows = trace.rows[-SUBSTEPS:]
        if first_safety_fault(recent, world.spec):
            break
    data = trace.arrays()
    fault = first_safety_fault(trace, world.spec)
    usable = len(trace.rows) if fault is None else round((fault["solved_time_s"]-ENTRY)/PHYSICS_DT)-1
    sites = np.array(sites)
    oriented = sites.copy()
    oriented[:,:,0] = sites[:,:,:2] @ heading
    landings = [e for e in contacts(data, oriented, usable)
                if e["clear_start_s"] >= ENTRY+.35 and e["site_forward_unload_to_touchdown_mm"] >= 5.]
    alternating = sum(i == 0 or landings[i-1]["foot"] != l["foot"] for i,l in enumerate(landings))
    segment = data["com"][:usable, :2]
    length = float((segment[-1] - segment[0]) @ heading) if len(segment) else 0.
    safety = score_safety(trace, world.spec)
    final_ok = bool(len(actions) == TICKS and fault is None and safety["pass"])
    result = dict(actions=len(actions), safe_substeps=usable, first_fault=fault, safety=safety,
                  alternating=alternating, landings=landings, com_forward_mm=1000.*length,
                  attempted_6s_final_1s_safe=final_ok)
    return result, trace, sites, np.array(actions)


def actor_for(world, model, past, prev, phase):
    actor = RhythmActor(model, world.spec, phase)
    actor.history = past.copy()
    actor.previous = prev.copy()
    return actor


def initialize(scene):
    torch.set_num_threads(1)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    if state["update"] != 50:
        raise RuntimeError("Expected update 50")
    w, _, _, _, past, prev, phase, heading, entry = begin(scene)
    sampled = SampledModel(state["weights"]["actor_state_dict"], w.spec,
                           state["identity"]["gait_warmstart"]["per_axis_limit_rad"])
    WORK.update(world=w, state=w.snapshot(), actor=session(ACTOR), sampled=sampled,
                past=past, prev=prev, phase=phase, heading=heading, entry=entry)


def explore(item):
    mode, seed = item
    w = WORK["world"]
    w.restore(WORK["state"])
    model = WORK["actor"] if mode == "G0" else WORK["sampled"]
    if mode != "G0":
        model.set_noise(sample(mode, seed))
    runtime = actor_for(w, model, WORK["past"], WORK["prev"], WORK["phase"])
    result, _, _, _ = move(w, runtime, WORK["heading"])
    return dict(mode=mode, seed=seed, **result)


def rank(row):
    return (row["attempted_6s_final_1s_safe"], row["alternating"], row["safe_substeps"], row["com_forward_mm"])


def corroborate(scene, expected, state, limits):
    world, prefix_trace, prefix_positions, prefix, past, prev, phase, heading, entry = begin(scene)
    sampler = SampledModel(state, world.spec, limits)
    mode, seed = expected["mode"], expected["seed"]
    if mode != "G0":
        sampler.set_noise(sample(mode, seed))
    actor = actor_for(world, session(ACTOR) if mode == "G0" else sampler, past, prev, phase)
    result, trace, suffix_positions, actions = move(world, actor, heading)
    if any(result[k] != expected[k] for k in result):
        raise RuntimeError("Fresh policy execution differs from cached-branch result")
    full = np.vstack((prefix, actions))
    world = NativeWorld("light", False, model=load_terrain_model("light", scene))
    world.reset(qpos=entry["initial_qpos"])
    check = RawTrace(world)
    for action in full:
        world.step(action, check)
    prefix_data, tail, actual = prefix_trace.arrays(), trace.arrays(), check.arrays()
    exact = {k: bool(np.array_equal(np.concatenate((prefix_data[k], tail[k]), axis=0), actual[k]))
             for k in ("qpos", "qvel", "foot_force", "actuator_force", "clearance")}
    if not all(exact.values()):
        raise RuntimeError("Independent raw 18-axis replay mismatch")
    file = OUT / scene / f"{mode}_{seed}.npz"
    write_npz(file, **actual, targets=full, sole_position=np.vstack((prefix_positions, suffix_positions)),
              initial_qpos=entry["initial_qpos"])
    return dict(exact_replay=exact, path=file.name, trace_sha=digest(file), **expected)


def main():
    torch.set_num_threads(1)
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    state = checkpoint["weights"]["actor_state_dict"]
    limits = checkpoint["identity"]["gait_warmstart"]["per_axis_limit_rad"]
    import onnx
    from onnx import numpy_helper
    exported = next(t for t in onnx.load(ACTOR).graph.initializer if t.name == "actions.scale")
    if not np.array_equal(numpy_helper.to_array(exported), np.array(limits, dtype=np.float32)):
        raise RuntimeError("Checkpoint action scales differ from the pinned ONNX")
    reports = []
    for scene in SCENES:
        world, _, _, _, past, prev, phase, _, entry = begin(scene)
        if not entry["safety"]["pass"] or entry["fault"] is not None:
            report = dict(scene=scene, entry=entry, tested=0, candidate_count=0)
            write_json(OUT / scene / "summary.json", report)
            reports.append(report)
            continue
        snapshot = world.snapshot()
        sampled = SampledModel(state, world.spec, limits)
        exact = actor_for(world, session(ACTOR), past, prev, phase).command(world, SPEED)
        world.restore(snapshot)
        rebuilt = actor_for(world, sampled, past, prev, phase).command(world, SPEED)
        parity = float(np.max(np.abs(exact-rebuilt)))
        if parity > 2.e-6:
            raise RuntimeError(f"Native sample reconstruction differs from pinned actor by {parity}")
        with ProcessPoolExecutor(2, initializer=initialize, initargs=(scene,)) as pool:
            jobs = [("G0", SEEDS[0]), *((mode, seed) for mode in ("G1","G2") for seed in SEEDS)]
            rows = list(pool.map(explore, jobs, chunksize=2))
        baseline = rows[0]
        possible = [r for r in rows[1:] if r["attempted_6s_final_1s_safe"] and r["alternating"] >= 2
                    and r["alternating"] > baseline["alternating"]]
        best = sorted(possible, key=rank, reverse=True)[:2]
        receipts = [corroborate(scene, r, state, limits) for r in best]
        # If the full gate fails, independently preserve measured pre-fault
        # opposing placements as diagnostics, under the same two-trace budget.
        missing = 2 - len(receipts)
        paired_failures = sorted((r for r in rows[1:] if r["alternating"] >= 2
                                  and not r["attempted_6s_final_1s_safe"]), key=rank, reverse=True)
        diagnostic = [corroborate(scene, r, state, limits) for r in paired_failures[:missing]]
        tally = {}
        for group in ("G0", "G1", "G2"):
            vs = [r for r in rows if r["mode"] == group]
            tally[group] = dict(native_rollouts=len(vs), planned_seeds=len(SEEDS),
                                full_safe=sum(r["attempted_6s_final_1s_safe"] for r in vs),
                                new_alternating_pair=sum(r["alternating"] >= 2 for r in vs),
                                both=sum(r["alternating"] >= 2 and r["attempted_6s_final_1s_safe"] for r in vs),
                                actual_five_mm_landings=sum(len(r["landings"]) for r in vs),
                                first_faults=dict(Counter((r["first_fault"]["axis"] or "contact")
                                                          if r["first_fault"] else "none" for r in vs)),
                                closest=max(vs, key=rank))
        report = dict(scene=scene, entry=entry, tested=len(rows), candidate_count=len(possible),
                      first_target_actor_parity_rad=parity, group=tally, witnesses=receipts,
                      pre_fault_pair_diagnostics=diagnostic)
        write_json(OUT / scene / "trials.json", rows)
        write_json(OUT / scene / "summary.json", report)
        reports.append(report)
        print(json.dumps(report), flush=True)
    scale = np.array(limits, dtype=np.float32)
    normalized = SampledModel(state, NativeWorld().spec, limits).std.numpy()
    write_json(OUT / "decision.json", dict(actor_sha256=digest(ACTOR), checkpoint_sha256=digest(WEIGHTS),
        entry_source_sha256=digest(STEP), source_time_s=ENTRY, command_m_s=SPEED, motion_duration_s=DURATION,
        original_raw_sigma=normalized.tolist(), action_scale_rad=scale.tolist(),
        pre_saturation_sigma_rad=(scale * normalized).tolist(), seeds=list(SEEDS),
        noise=dict(G0="one deterministic rollout per scene represents all identical zero-noise seeds",
                   G1="independent normal before actual action map",
                   G2="three tick moving-average normal with identical marginal variance"),
        scenes=reports, total_witnesses=sum(len(r.get("witnesses", [])) for r in reports)))


if __name__ == "__main__":
    main()
