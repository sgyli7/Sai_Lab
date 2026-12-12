"""PPO residual pilots for bounded native foot placements."""

from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import json

import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from . import cpu, gait_phase, gait_rhythm, gait_rhythm_train, terrain
from .cpu import CPUVectorWorld
from .evaluate import RawTrace, score_safety
from .gait_phase import GaitPhaseActor, rollout
from .gait_rhythm import terrain_starts
from .gait_rhythm_train import PPO_PARAMETERS, checked_device
from .learn import RSL_VERSION, atomic_save
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, digest, source_identity, write_json
from .policy import FRAME_DIM, HISTORY, N_JOINTS, student_frame
from .terrain import load_terrain_model, terrain_identity

CHECKPOINT_VERSION = 1
LEGS = 12
RESIDUAL_RAD = .015
IMPACT_PEAK_N = 450.
IMPACT_IMPULSE_N_S = 3.
CORNERS = tuple((mass, hot) for mass in ("light", "heavy") for hot in (False, True))


@dataclass(frozen=True)
class StepProfile:
    name: str
    parameters: Path
    sha256: str
    start: int
    end: int
    ticks: int
    landing_window: tuple
    impact_ticks: tuple[int, int]
    train_cases: tuple
    eval_cases: tuple
    site_progress_m: float
    trained_side: int = 0
    hip_residual_rad: float = RESIDUAL_RAD


LIGHT_STEP = StepProfile(
    "light_step", OUTPUT / "gait_native_release_round2/phase_actor/parameters.npz",
    "d768ff4c6e6144133187d9d4f0c015a2e189411423d5a9281abc2bcd162f299e",
    499, 625, 855, (("left", 10.28, 10.90),), (516, 533),
    tuple(("light", hot, scene) for hot in (False, True)
          for scene in ("flat", "train-mild-0", "train-moderate-0")),
    (("light", False, "flat"), ("light", False, "heldout-mild-1")), .038,
)

COMMON_STEP = StepProfile(
    "common_step", OUTPUT / "gait_common_step_round2/phase_actor/parameters.npz",
    "ad8d95637d6d6fb9ab78eecc7f900d6cccbd1b62a24ad51f6f5bd080efdcb4e3",
    635, 763, 845, (("left", 13., 13.65),), (650, 678),
    tuple((mass, hot, scene) for i, (mass, hot) in enumerate(CORNERS)
          for scene in ("flat", f"train-{'mild' if hot else 'moderate'}-{i}")),
    tuple((mass, hot, scene) for i, (mass, hot) in enumerate(CORNERS)
          for scene in ("flat", f"heldout-{'mild' if hot else 'moderate'}-{4+i}")), .075,
)

SOFT_COMMON_STEP = replace(
    COMMON_STEP, name="soft_common_step", parameters=OUTPUT / "gait_shared_soft_left_round2/phase_actor/parameters.npz",
    sha256="19f470c32083a1e0c25fbba4e087a62f6fe687f98fb4b3af21a753431ddc5a17",
)


TWO_STEP = StepProfile(
    "two_step", OUTPUT / "gait_two_step_round2/phase_actor/parameters.npz",
    "3a6f087dc114af6ea6cf4af9edcd4381f1f83acaef59a4c27b428309d85c3a66",
    768, 940, 1170, (("left", 10.28, 10.9), ("right", 15.52, 16.2)), (777, 813),
    (("light", False, "flat"), ("light", False, "train-mild-0"),
     ("light", True, "flat"), ("light", True, "train-moderate-0")),
    (("light", False, "flat"), ("light", True, "flat"),
     ("light", False, "heldout-mild-1"), ("light", True, "heldout-moderate-2")), .050,
    trained_side=1, hip_residual_rad=.035,
)


class PreciseCPUWorld(CPUVectorWorld):
    """Preserve the native double encoder readback for the fixed base controller."""

    def _call(self, operation, values):
        result = super()._call(operation, values)
        if operation != "snapshot":
            qpos, qvel = (np.concatenate([row[0][i] for row in result]) for i in (0, 1))
            self.qpos64 = torch.as_tensor(qpos, device=self.device)
            self.qvel64 = torch.as_tensor(qvel, device=self.device)
        return result


def load_base(path, profile=LIGHT_STEP):
    if digest(path) != profile.sha256:
        raise ValueError("The finite gait base differs from the pinned native release parameters")
    with np.load(path, allow_pickle=False) as p:
        if len(p["target_knots"]) != profile.ticks:
            raise ValueError("Unexpected base controller duration")
        if profile in (COMMON_STEP, SOFT_COMMON_STEP, TWO_STEP) and np.any(p["gains"] != 0.):
            raise ValueError("This finite placement profile requires the exact source action stream")
        return GaitPhaseActor(p["target_knots"], p["encoder_knots"], p["ranges"], p["gains"],
                              float(p["tracking_limit_rad"])).eval()


def native_start(case, shift):
    mass, hot, scene = case
    world = NativeWorld(mass, hot, load_terrain_model(mass, scene))
    q = world.spec.stand.copy()
    q[:3] += shift
    world.reset(qpos=q)
    return world


def frame_for(world, q, v, previous):
    qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long, device=q.device)
    vadr = torch.as_tensor(world.spec.qvel_adr, dtype=torch.long, device=q.device)
    return student_frame(q, v, previous, qadr, vadr, q.new_zeros(N_JOINTS))


def features(elapsed, history, start):
    return torch.cat((elapsed - start * POLICY_DT, history.flatten(1)), dim=1).float()


class StepTargets(nn.Module):
    def __init__(self, base, profile=LIGHT_STEP):
        super().__init__()
        self.base = base
        self.start = profile.start
        self.end = profile.end
        span = torch.full((LEGS,), RESIDUAL_RAD, dtype=torch.float64)
        span[[0, 1, 6, 7]] = profile.hip_residual_rad
        self.register_buffer("residual_span", span)

    def forward(self, elapsed, history, raw):
        latest = history[:, -1]
        base = self.base(elapsed, latest[:, 6:42])
        ramp = ((elapsed - self.start * POLICY_DT) / .12).clamp(0., 1.)
        release = ((self.end * POLICY_DT - elapsed) / .65).clamp(0., 1.)
        fade = ramp.square() * (3.-2.*ramp) * release.square() * (3.-2.*release)
        leg = base[:, 6:] + self.residual_span * fade * raw.to(torch.float64).clamp(-1., 1.)
        leg = leg.maximum(self.base.lower[6:]).minimum(self.base.upper[6:])
        return torch.cat((base[:, :6], leg), dim=1)


@torch.no_grad()
def prepare(base, output, profile=LIGHT_STEP):
    shifts = terrain_starts(profile.train_cases)
    bank, reference, receipts = {}, {}, []
    for case, shift in zip(profile.train_cases, shifts, strict=True):
        world = native_start(case, shift)
        spec = world.spec
        past = []
        prior = torch.as_tensor(spec.neutral.copy(), dtype=torch.float64)[None]
        trace = RawTrace(world)
        sites = trace.sites
        for tick in range(profile.start):
            current = frame_for(world, torch.from_numpy(world.data.qpos.copy())[None],
                                torch.from_numpy(world.data.qvel.copy())[None], prior)
            past = [*past[-(HISTORY-1):], current]
            elapsed = torch.tensor([[tick*POLICY_DT]], dtype=torch.float64)
            prior = base(elapsed, current[:, 6:42])
            world.step(prior[0].numpy(), trace)
        safety = score_safety(trace, spec)
        native = trace.arrays()
        if not safety["pass"]:
            raise RuntimeError(f"Unsafe training prefix {case}: {safety}")
        current = frame_for(world, torch.from_numpy(world.data.qpos.copy())[None],
                            torch.from_numpy(world.data.qvel.copy())[None], prior)
        history = torch.cat((*past[-(HISTORY-1):], current)).numpy()
        foot = world.data.site_xpos[sites].copy()
        torso = trace.torso
        qpos, qvel = world.data.qpos.copy(), world.data.qvel.copy()
        metrics = np.r_[native["pads"][-4:].min(axis=0).ravel(),
                        np.cos(np.deg2rad(native["shoe_tilt"][-4:].max())), 0., 0., 0.]
        bank[case] = {
            "state": world.snapshot(), "history": history, "previous": prior[0].numpy().copy(),
            "impact_peak": native["foot_force"][-4:].clip(min=0.).max(axis=0),
            "impact_impulse": native["foot_force"][-4:].clip(min=0.).sum(axis=0) * PHYSICS_DT,
            "last_solve": dict(qpos=qpos, qvel=qvel, torso_com=world.data.subtree_com[torso].copy(),
                foot_pos=foot, thermal=world.drive.thermal.copy(), foot_force=native["foot_force"][-1],
                torso_rot=world.data.xmat[torso].reshape(3,3).copy(), invalid=False,
                available=native["drive_available_peak"][-1], support_metrics=metrics),
        }
        receipt = {"case": case, "prefix_time_s": profile.start * POLICY_DT, "shift_xyz_m": shift.tolist(),
                   "safety": safety, "scene": terrain_identity(case[0],case[2],world.model)}
        receipts.append(receipt)
        if case[2] == "flat":
            goals, heading = [], []
            preview = RawTrace(world)
            for tick in range(profile.start, profile.end):
                current = frame_for(world, torch.from_numpy(world.data.qpos.copy())[None],
                                    torch.from_numpy(world.data.qvel.copy())[None], prior)
                prior = base(torch.tensor([[tick*POLICY_DT]], dtype=torch.float64), current[:, 6:42])
                world.step(prior[0].numpy(), preview)
                goals.append(world.data.site_xpos[sites].copy() - foot)
                heading.append(world.data.xmat[torso, :].reshape(3, 3)[:2, 0].copy())
            reference[case[:2]] = (np.stack(goals), preview.arrays()["foot_force"][3::4], np.stack(heading))
            if not score_safety(preview, spec)["pass"]:
                raise RuntimeError(f"Flat measured reference failed safety: {case}")
    write_json(output/"bank_receipt.json", {"parameters_sha256": profile.sha256, "profile": profile.name, "cases": receipts})
    return bank, reference, receipts


class FirstStepTask:
    def __init__(self, world, controller, bank, reference, profile=LIGHT_STEP):
        self.profile = profile
        self.world, self.dev = world, world.device
        self.controller = controller.to(self.dev)
        self.bank = [bank[case] for case in world.cases]
        self.tick = torch.full((world.num_envs,), profile.start, dtype=torch.long, device=self.dev)
        self.source_history = torch.as_tensor(np.stack([row["history"] for row in self.bank]), device=self.dev)
        self.history = self.source_history.clone()
        self.previous = torch.as_tensor(np.stack([row["previous"] for row in self.bank]), device=self.dev)
        self.origin = torch.as_tensor(np.stack([row["last_solve"]["foot_pos"] for row in self.bank]),
                                      dtype=torch.float32, device=self.dev)
        self.last_foot = self.origin.clone()
        self.rows = torch.arange(world.num_envs, device=self.dev)
        self.reference = [torch.as_tensor(np.stack([reference[case[:2]][i] for case in world.cases]),
                                          dtype=torch.float32, device=self.dev) for i in (0, 1, 2)]
        self.reset(torch.ones_like(self.tick, dtype=torch.bool))

    def reset(self, mask):
        if not bool(mask.any()):
            return
        state = self.world.snapshot()
        for index in mask.nonzero().flatten().cpu().tolist():
            record = self.bank[index]
            state["worlds"][index] = record["state"]
            for key, value in record["last_solve"].items():
                array = state["last_solve"][key]
                array[index] = torch.as_tensor(value, dtype=array.dtype, device=self.dev)
            if self.world.measure_impact:
                for field, sample in zip(self.world.impact_fields, ("impact_peak", "impact_impulse"), strict=True):
                    array = state["last_solve"][field]
                    array[index] = torch.as_tensor(record[sample], dtype=array.dtype, device=self.dev)
        self.world.restore(state)
        self.tick[mask] = self.profile.start
        self.history[mask] = self.source_history[mask]
        self.previous[mask] = self.history[mask,-1,42:]
        self.last_foot[mask] = self.origin[mask]

    def observe(self):
        w = self.world
        elapsed = self.tick[:, None].to(torch.float64) * POLICY_DT
        priv = torch.cat((w.torso_com, (w.foot_pos - self.origin).flatten(1),
                          w.foot_force / 100., w.support_metrics, w.thermal), dim=1).nan_to_num()
        return TensorDict({"actor": features(elapsed, self.history, self.profile.start), "privileged": priv},
                          batch_size=[w.num_envs])

    def step(self, raw):
        w = self.world
        self.previous = self.controller(self.tick[:, None].double()*POLICY_DT, self.history, raw)
        w.advance(self.previous)
        delta = w.foot_pos - self.origin
        expected, load_expected, heading_expected = (x[self.rows, self.tick-self.profile.start]
                                                     for x in self.reference)
        side = self.profile.trained_side
        contact = w.foot_force > 5.
        expected_contact = load_expected > 5.
        match = (contact == expected_contact).float().mean(1)
        site_error = (delta - expected).square().mean(dim=(1,2))
        velocity_z = (w.foot_pos[:,side,2] - self.last_foot[:,side,2]) / POLICY_DT
        # This is only a 50 Hz impact proxy. The evaluation reads all solved substeps.
        impact_proxy = (-velocity_z).clamp(0., 1.) * (w.foot_force[:,side] > 10.)
        excess, forbidden, penetration = w.support_metrics[:,5:8].T
        healthy = (~w.invalid & (excess <= .001) & (forbidden <= .5)
                   & (penetration >= -1e-6) & (w.torso_rot[:,2,2] > .90))
        reward = (1.0 + .70*torch.exp(-site_error/.030**2) + .60*match
                  + .30*(delta[:,side,0]/self.profile.site_progress_m).clamp(0.,1.) - .25*impact_proxy
                  - .10*raw.square().mean(1))
        if self.profile is TWO_STEP:
            measured_heading = torch.nn.functional.normalize(w.torso_rot[:, :2, 0], dim=1)
            expected_heading = torch.nn.functional.normalize(heading_expected, dim=1)
            heading_error = (measured_heading - expected_heading).norm(dim=1)
            reward -= .30 * (heading_error / .10).clamp(0., 2.)
        if w.measure_impact:
            impact_window = (self.tick >= self.profile.impact_ticks[0]) & (self.tick < self.profile.impact_ticks[1])
            shoe_peak = w.foot_impact_peak_n[:, side]
            shoe_impulse = w.foot_impact_impulse_n_s[:, side]
            peak_cost = ((shoe_peak - IMPACT_PEAK_N) / IMPACT_PEAK_N).clamp(0., 3.)
            impulse_cost = ((shoe_impulse - IMPACT_IMPULSE_N_S) / IMPACT_IMPULSE_N_S).clamp(0., 3.)
            low_swing = (delta[:, side, 2] < .03) & ~contact[:, side]
            down_cost = ((-velocity_z - .10) / .25).clamp(0., 2.) * low_swing
            reward -= impact_window * (.80 * peak_cost + .30 * impulse_cost + .20 * down_cost)
        reward = torch.where(healthy, reward, -5.)
        self.last_foot.copy_(w.foot_pos)
        state = frame_for(w,w.qpos64,w.qvel64,self.previous)
        self.history = torch.cat((self.history[:,1:],state[:,None]),dim=1)
        self.tick += 1
        done = ~healthy | (self.tick >= self.profile.end)
        stats = torch.stack((reward.sum(), (~healthy).sum(), site_error.sqrt().sum(), impact_proxy.sum()))
        impact_stats = None
        if w.measure_impact:
            impact_stats = (torch.where(impact_window, shoe_peak, 0.).max(),
                            torch.where(impact_window, shoe_impulse, 0.).sum(),
                            impact_window.sum())
        self.reset(done)
        return self.observe(), reward, done, stats, impact_stats

    state_fields = ("tick", "history", "previous", "last_foot")

    def snapshot(self):
        return {"world": self.world.snapshot(),
                **{field: getattr(self, field).clone() for field in self.state_fields}}

    def restore(self, state):
        self.world.restore(state["world"])
        for field in self.state_fields:
            current = getattr(self, field)
            saved = state[field]
            if current.shape != saved.shape or current.dtype != saved.dtype:
                raise ValueError(f"First-step checkpoint field differs from task ABI: {field}")
            current.copy_(saved)


def ppo_for(task, ticks):
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    obs = task.observe()
    groups = {"actor":["actor"],"critic":["actor","privileged"]}
    opts = dict(hidden_dims=(512,256,128),activation="elu",obs_normalization=True)
    actor = MLPModel(obs,groups,"actor",LEGS,**opts,
                     distribution_cfg={"class_name":"GaussianDistribution","init_std":.10,
                                       "std_type":"log","std_range":(.001,.60)})
    critic = MLPModel(obs,groups,"critic",1,**opts)
    tail = [m for m in actor.mlp.modules() if isinstance(m,nn.Linear)][-1]
    nn.init.zeros_(tail.weight)
    nn.init.zeros_(tail.bias)
    scale = torch.tensor([1.] + ([.10]*3 + [.50]*3 + [.50]*18 + [2.]*18 + [.50]*18)*HISTORY)
    with torch.no_grad():
        actor.obs_normalizer._std.copy_(scale)
        actor.obs_normalizer._var.copy_(scale.square())
        actor.obs_normalizer._mean[0,3::FRAME_DIM] = -1.
    storage = RolloutStorage("rl",task.world.num_envs,ticks,obs,(LEGS,),str(task.dev))
    return PPO(actor,critic,storage,device=str(task.dev),**PPO_PARAMETERS)


class ExportedStep(nn.Module):
    def __init__(self, task, actor):
        super().__init__()
        self.actor = actor.as_jit()
        self.targets = deepcopy(task.controller)

    def forward(self, elapsed, history):
        return self.targets(elapsed,history,self.actor(features(elapsed,history,self.targets.start)))


def export(task, actor, path):
    import onnx
    import onnxruntime as ort

    model = ExportedStep(task, actor).cpu().eval()
    elapsed = task.tick[:4,None].cpu().double()*POLICY_DT
    history = task.history[:4].cpu()
    with NamedTemporaryFile(dir=path.parent,suffix=".onnx",delete=False) as file:
        tmp = Path(file.name)
    try:
        with torch.no_grad():
            torch.onnx.export(model,(elapsed,history),str(tmp),input_names=["elapsed","history"],
                              output_names=["targets"],opset_version=17,dynamo=False,
                              dynamic_axes={field:{0:"batch"} for field in ("elapsed","history","targets")})
            onnx.checker.check_model(str(tmp))
            opts=ort.SessionOptions()
            opts.intra_op_num_threads=opts.inter_op_num_threads=1
            session=ort.InferenceSession(str(tmp),opts,providers=["CPUExecutionProvider"])
            actual=session.run(["targets"],{"elapsed":elapsed.numpy(),"history":history.numpy()})[0]
            expected=model(elapsed,history).numpy()
            np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=1e-7)
            if np.any(actual[:,5] != 0.):
                raise RuntimeError("Exported first-step actor issued a nonzero A5")
        tmp.replace(path)
        return float(abs(actual-expected).max())
    finally:
        tmp.unlink(missing_ok=True)


def training_identity(args, cases, receipts, device, profile):
    dependencies = (__file__, cpu.__file__, gait_phase.__file__, gait_rhythm.__file__,
                    gait_rhythm_train.__file__, terrain.__file__, Path(__file__).with_name("policy.py"),
                    Path(__file__).with_name("plant.py"), Path(__file__).with_name("learn.py"))
    return {
        "parameters_sha256": profile.sha256, "profile": profile.name,
        "source_identity": {mass: source_identity(mass) for mass in sorted({row[0] for row in cases})},
        "script_sha256": {Path(path).name: digest(path) for path in dependencies},
        "rsl_rl": RSL_VERSION, "ppo": PPO_PARAMETERS, "optimizer_device": str(device),
        "workers": args.workers, "transitions_per_update": args.transitions,
        "native_impact": args.native_impact,
        "seed": args.seed, "cases": cases, "spawn_receipts": receipts,
        "control_period_s": POLICY_DT, "physics_period_s": PHYSICS_DT,
        "residual_max_rad": max(RESIDUAL_RAD, profile.hip_residual_rad),
        "trained_side": ("left", "right")[profile.trained_side],
    }


def train(args, profile):
    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"RSL-RL {RSL_VERSION} required")
    torch.manual_seed(args.seed)
    device = checked_device(args.device)
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("This checkpoint predates first-step exact resume; retain it as evidence")
        if not 0 < checkpoint["update"] < args.updates:
            raise ValueError("Requested total updates must exceed the saved update")
    base = load_base(args.parameters or profile.parameters, profile)
    bank, ref, receipts = prepare(base, args.output, profile)
    cases = [profile.train_cases[i % len(profile.train_cases)] for i in range(args.worlds)]
    identity = training_identity(args, cases, receipts, device, profile)
    if checkpoint and checkpoint["identity"] != identity:
        raise ValueError("Resume requires the original native setup, sources, trainer and optimizer settings")
    world = PreciseCPUWorld(args.worlds, device, cases, workers=args.workers,
                               measure_support=True, measure_impact=args.native_impact)
    try:
        task = FirstStepTask(world, StepTargets(base, profile), bank, ref, profile)
        ticks = args.transitions//args.worlds
        ppo = ppo_for(task, ticks)
        first_update, prior_seconds = 1, 0.
        if checkpoint:
            task.restore(checkpoint["task"])
            ppo.load(checkpoint["ppo"], load_cfg=None, strict=True)
            ppo.learning_rate = checkpoint["learning_rate"]
            torch.set_rng_state(checkpoint["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            first_update = checkpoint["update"] + 1
            prior_seconds = checkpoint["seconds"]
        ppo.train_mode()
        ppo.actor.obs_normalizer.eval()
        obs = task.observe()
        started = perf_counter()
        for update in range(first_update, args.updates + 1):
            total = torch.zeros(4, device=device)
            measured_peak = torch.zeros((), device=device)
            measured_impulse = torch.zeros((), device=device)
            impact_ticks = torch.zeros((), device=device)
            with torch.no_grad():
                for _ in range(ticks):
                    action=ppo.act(obs)
                    obs, reward, done, stats, measured = task.step(action)
                    ppo.process_env_step(obs, reward, done, {})
                    total += stats
                    if measured is not None:
                        peak, impulse, count = measured
                        measured_peak = torch.maximum(measured_peak, peak)
                        measured_impulse += impulse
                        impact_ticks += count
                ppo.compute_returns(obs)
            loss=ppo.update()
            reward,unsafe,error,impact=total.tolist()
            row=dict(update=update,transitions=update*args.transitions,mean_reward=reward/args.transitions,
                     unsafe_ticks=int(unsafe),site_rms_m=error/args.transitions,
                     touchdown_speed_proxy=impact/args.transitions, seconds=prior_seconds + perf_counter()-started,
                     learning_rate=ppo.learning_rate, **loss)
            if args.native_impact:
                side = ("left", "right")[profile.trained_side]
                row.update({f"measured_{side}_peak_n": float(measured_peak),
                            f"measured_{side}_impulse_total_n_s": float(measured_impulse),
                            "measured_impact_window_ticks": int(impact_ticks)})
            print(json.dumps(row,allow_nan=False),flush=True)
            with (args.output/"training.jsonl").open("a") as out:
                out.write(json.dumps(row)+"\n")
            if update % 25 == 0 or update == args.updates:
                checkpoint_path=args.output/f"update_{update:05d}.pt"
                actor=args.output/f"actor_{update:05d}.onnx"
                atomic_save({
                    "checkpoint_version": CHECKPOINT_VERSION, "identity": identity,
                    "update": update, "ppo": ppo.save(), "task": task.snapshot(),
                    "learning_rate": ppo.learning_rate, "seconds": row["seconds"],
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                }, checkpoint_path)
                error=export(task,ppo.actor,actor)
                write_json(args.output/"policy.json",{"checkpoint":checkpoint_path.name,"actor":actor.name,
                           "actor_sha256":digest(actor),"parity_rad":error,"training_receipts":receipts,
                           "resume_identity": identity,
                                                      "parameters_sha256":profile.sha256,"profile":profile.name,
                           "mujoco_source":identity["source_identity"],
                           "input":{"elapsed":[1],"history":[HISTORY,FRAME_DIM],"dtype":"float64"},
                           "output":{"targets":[N_JOINTS],"unit":"absolute radians"},
                                                      "residual_max_rad":max(RESIDUAL_RAD,profile.hip_residual_rad),
                           "leg_residual_span_rad":task.controller.residual_span.tolist(),
                           "scope":"Exploratory finite foot placement"})
    finally:
        world.close()


def evaluate(args, profile):
    import onnxruntime as ort

    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    actor=ort.InferenceSession(str(args.evaluate),opts,providers=["CPUExecutionProvider"])
    cases = list(profile.eval_cases)
    if args.extended_eval and profile is LIGHT_STEP:
        cases.extend((("light", True, "flat"), ("light", False, "heldout-moderate-2")))
    checks = []
    for case, shift in zip(cases,terrain_starts(cases),strict=True):
        world=native_start(case,shift)
        previous=torch.as_tensor(world.spec.neutral.copy(),dtype=torch.float64)[None]
        history=None

        def act(tick,_state):
            nonlocal previous,history
            frame=frame_for(world,torch.from_numpy(world.data.qpos.copy())[None],
                            torch.from_numpy(world.data.qvel.copy())[None],previous)
            history=(frame[:,None].repeat(1,HISTORY,1) if history is None else
                     torch.cat((history[:,1:],frame[:,None]),dim=1))
            target=actor.run(["targets"],{"elapsed":np.array([[tick*POLICY_DT]],dtype=np.float64),
                                         "history":history.numpy()})[0]
            previous=torch.from_numpy(target)
            return target[0]

        scene=case[2]
        heat_tag = f"{scene}_hot" if case[1] else scene
        label = f"{case[0]}_{heat_tag}" if profile in (COMMON_STEP, SOFT_COMMON_STEP) else heat_tag
        trace_path = args.output / f"{label}.npz"
        outcome = rollout(world, profile.ticks, act, trace_path, profile.landing_window)
        outcome["case"] = {"mass": case[0], "hot": case[1], "terrain": scene}
        outcome["scene"] = terrain_identity(case[0], scene, world.model)
        # Report native solved forces around touchdown instead of the training proxy.
        with np.load(trace_path, allow_pickle=False) as trace:
            solve_time = trace["time"] + PHYSICS_DT
            foot_force = trace["foot_force"]
            if profile in (COMMON_STEP, SOFT_COMMON_STEP, TWO_STEP):
                tail = slice(-round(2. / PHYSICS_DT), None)
                quaternion = trace["qpos"][tail, 3:7]
                upright = 1. - 2. * np.square(quaternion[:, 1:3]).sum(axis=1)
                load = trace["foot_force"][tail]
                outcome["two_second_settle"] = {
                    "minimum_upright": float(upright.min()),
                    "minimum_foot_force_n": load.min(axis=0).tolist(),
                    "pass": bool(upright.min() >= .99 and (load.min(axis=1) > 10.).all()),
                }
        for event in outcome["landings"]:
            if "touchdown_solved_s" in event:
                onset = event["touchdown_solved_s"]
                side = event["swing"]
                force = foot_force[:, ("left", "right").index(side)]
                samples = force[(solve_time >= onset - 1e-9) & (solve_time < onset + .035 - 1e-9)]
                if len(samples) != round(.035 / PHYSICS_DT):
                    raise RuntimeError("Incomplete physical force window around touchdown")
                event[f"solved_{side}_force_at_touchdown_n"] = float(samples[0])
                event[f"solved_{side}_force_peak_first_35ms_n"] = float(samples.max())
                event[f"solved_{side}_force_impulse_first_35ms_n_s"] = float(samples.sum() * PHYSICS_DT)
                event["solved_force_window_includes_first_touchdown"] = True
        outcome["pass"]=bool(outcome["safety"]["pass"] and
                             all(event.get("genuine_step",False) for event in outcome["landings"]) and
                             outcome["settled"]["bilateral_fraction"]==1. and
                             outcome["settled"]["min_com_forward_mm"]>5. and
                             outcome.get("two_second_settle", {"pass": True})["pass"])
        checks.append(outcome)
        print(label,outcome["pass"],flush=True)
    write_json(args.output/"eval_report.json",{"actor_sha256":digest(args.evaluate),"cases":checks,
               "scope":"Native finite placement diagnostic, full neutral start, no reset bank", "profile":profile.name,
               "touchdown_force_clock": "Solved-time samples, first confirmed swing-foot load over 5 N included",
               "previous_impact_note": "The first pilot used pre-solve sample times against a solved-time onset and skipped the first contact sample."})


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--common-step", action="store_true",
                          help="Use the pinned light/heavy single-left-step profile")
    profiles.add_argument("--soft-common-step", action="store_true",
                          help="Use the verified lower-impact reference for both masses")
    profiles.add_argument("--two-step", action="store_true",
                          help="Use the pinned light-only left/right placement profile")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--extended-eval", action="store_true",
                        help="Also evaluate light-hot flat and heldout-moderate-2")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--native-impact", action="store_true",
                        help="Use solved 5 ms contact peaks and impulse in the first-step reward")
    parser.add_argument("--worlds",type=int)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--transitions",type=int)
    parser.add_argument("--updates",type=int,default=25)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--seed",type=int,default=17)
    args=parser.parse_args()
    profile = (TWO_STEP if args.two_step else SOFT_COMMON_STEP if args.soft_common_step
               else COMMON_STEP if args.common_step else LIGHT_STEP)
    count = len(profile.train_cases)
    args.worlds = count if args.worlds is None else args.worlds
    args.transitions = count * 20 if args.transitions is None else args.transitions
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if args.extended_eval and not args.evaluate:
        parser.error("--extended-eval requires --evaluate")
    if args.evaluate:
        if args.resume:
            parser.error("--evaluate cannot be used with --resume")
        evaluate(args, profile)
        return
    if (args.worlds < count or args.worlds % count or args.workers < 1 or args.updates < 1
        or args.transitions < args.worlds or args.transitions % args.worlds or args.transitions % 4):
        parser.error(f"Use balanced multiples of {count} worlds and a rollout divisible across four PPO minibatches")
    train(args, profile)


if __name__=="__main__":
    main()
