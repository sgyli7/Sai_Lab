"""Controlled transfer of V0.2's walking reward core to the native R3 plant."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from . import direct_locomotion
from .cpu import CPUVectorWorld
from .direct_initial_mean import actor_contract, load_initial_mean
from .direct_locomotion_train import cases_for, identity_for, make_ppo
from .direct_post_step import PostStepStarts
from .gait_rhythm_train import PPO_PARAMETERS, ExportedRhythmActor, checked_device
from .learn import RSL_VERSION, atomic_save, initialize_scratch_normalizer
from .plant import OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json
from .policy import N_JOINTS, OBS_DIM, body_vector
from .qualification import onnx_session

ACTOR_DIM = OBS_DIM + 2
PHASE_HZ = 1.2
TAU = .20
TRANSITIONS = 24_576
ALPHA = -math.expm1(-POLICY_DT / TAU)
BUCKETS = ("idle","turn","forward_backward","strafe","combo")
DEFAULT = OUTPUT / "direct_ppo_20261202"
DEFAULT_MEAN = DEFAULT / "pilot_forward_signed_discovery/update_00025.pt"
DEFAULT_BANK = DEFAULT / "post_step_candidate_states.npz"
WEIGHTS = {
    "linear_tracking":5., "linear_signed_progress":3.,
    "angular_tracking":2.5, "angular_signed_progress":2.,
    "phase_support":2.5, "air_time":2.5, "double_stance_stall":-1.,
    "standing_stillness":-.5, "upright":1.,
}


def sample_omni(draw):
    """V0.2 OmniTurnInPlaceCommand with five mutually exclusive phase-one buckets.

    Standing is an independent draw. The 16/28/20/36% split is conditional on
    non-standing, as in omni_velocity_bucket_masks in the original source.
    """
    standing = draw[:,0] < .02
    u = draw[:,1]
    bucket = torch.where(u < .16,1,torch.where(u < .44,2,torch.where(u < .64,3,4)))
    bucket = torch.where(standing,0,bucket)
    sign = torch.where(draw[:,2] < .50,-1.,1.)
    turn = sign * (.35*.85 + (1.-.35)*.85*draw[:,3])
    forward = torch.where(draw[:,2] < .50,.08 + (.45-.08)*draw[:,3],
                          -.25 + (.25-.08)*draw[:,3])
    strafe = sign * (.06 + (.20-.06)*draw[:,3])
    result = torch.stack((-.25+.70*draw[:,4],-.20+.40*draw[:,5],-.85+1.70*draw[:,6]),dim=1)
    active_only = bucket == 4
    result *= active_only[:,None]
    result[:,0] += forward*(bucket==2)
    result[:,1] += strafe*(bucket==3)
    result[:,2] += turn*(bucket==1)
    return result,bucket,3. + 3.*draw[:,7]


class PhaseTargets(nn.Module):
    """The R3 command map consumes the original 264 values verbatim."""

    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, raw, obs):
        return self.original(raw, obs[..., :OBS_DIM])

    @property
    def position(self):
        return self.original.position

    @property
    def center(self):
        return self.original.center

    @property
    def action_gain(self):
        return self.original.action_gain


def velocity_terms(command, ema):
    """From V0.2 mdp_goose Filtered*Tracking/Progress, at its phase-one constants."""
    xy, wz = command[:, :2], command[:, 2]
    size = xy.norm(dim=1)
    body, ang = ema[:, :2], ema[:, 3:6]
    along = (body * xy / size.clamp_min(1e-4)[:, None]).sum(1)
    return {
        "linear_tracking": torch.exp(-(body-xy).square().sum(1)/.45**2),
        "linear_signed_progress": (along / size.clamp_min(.10)).clamp(-.5,1.) * (size > .02),
        "angular_tracking": torch.exp(-((ang[:,2]-wz).square()+ang[:,:2].square().sum(1))/.55**2),
        "angular_signed_progress": ((ang[:,2] * wz.sign()) / wz.abs().clamp_min(.20)).clamp(-.5,1.)
                                   * (wz.abs() > .05),
    }


def phase_term(phase, loaded, height, moving):
    """V0.2 biped_phase_gait_reward; R3 foot order is left, right."""
    left, right = loaded.unbind(dim=1)
    left_h, right_h = (height/.028).clamp(0.,1.).unbind(dim=1)
    bilateral = left & right
    flight = ~left & ~right
    right_swing = ((~right & left).float() + .8*right_h*left - .4*(right & ~left) - .8*flight)
    left_swing = ((~left & right).float() + .8*left_h*right - .4*(left & ~right) - .8*flight)
    sine = torch.sin(phase)
    move = torch.where(sine > .15,right_swing,torch.where(sine < -.15,left_swing,
                         .4*bilateral.float() - .8*flight))
    idle = .6*bilateral.float() - .5*(~bilateral)
    return torch.where(moving, move, idle)


class V02VelocityTask(direct_locomotion.DirectTask):
    extra_fields = ("phase","ema","ema_ready","air_seconds","contact_seconds",
                    "command_bucket","command_seconds_left","pending_bucket_samples")

    def __init__(self, world, seed, bank, action_gain, knee_bend, official_fraction):
        n = world.num_envs
        dev = world.device
        self.phase_rng = torch.Generator(device=dev).manual_seed(seed ^ 0x1202)
        self.command_rng = torch.Generator(device=dev).manual_seed(seed ^ 0xC202)
        self.command_seconds_left = torch.zeros(n,device=dev)
        self.command_bucket = torch.zeros(n,dtype=torch.long,device=dev)
        self.pending_bucket_samples = torch.zeros(len(BUCKETS),dtype=torch.long,device=dev)
        self.next_phase_side = 0
        self.phase = torch.zeros(n,device=dev)
        self.ema = torch.zeros(n,6,device=dev)
        self.ema_ready = torch.zeros(n,dtype=torch.bool,device=dev)
        self.air_seconds = torch.zeros(n,2,device=dev)
        self.contact_seconds = torch.zeros_like(self.air_seconds)
        super().__init__(world,seed=seed,stage="forward",action_gain=action_gain,knee_bend=knee_bend,
                         official_start_fraction=official_fraction,motion_only=True,support_progress=True,
                         post_step_starts=bank)
        self.direct_action = self.action_model
        self.action_model = self.actions = PhaseTargets(self.direct_action).to(dev)

    def reset(self, mask):
        self.command_seconds_left[mask] = 0.
        super().reset(mask)
        if not bool(mask.any()):
            return
        count = int(mask.sum())
        pattern = (torch.arange(count,device=self.dev) + self.next_phase_side) % 2
        self.next_phase_side = (self.next_phase_side + count) % 2
        order = torch.randperm(count,device=self.dev,generator=self.phase_rng)
        self.phase[mask] = pattern[order] * math.pi
        self.ema[mask] = 0.
        self.ema_ready[mask] = False
        self.air_seconds[mask] = 0.
        self.contact_seconds[mask] = 0.

    def _update_command(self, mask):
        resample = mask & (self.command_seconds_left <= 0.)
        if bool(resample.any()):
            draw = torch.rand(int(resample.sum()),8,device=self.dev,generator=self.command_rng)
            velocity,bucket,duration = sample_omni(draw)
            self.requested[resample] = velocity
            self.command_bucket[resample] = bucket
            self.command_seconds_left[resample] = duration
            self.pending_bucket_samples += torch.bincount(bucket,minlength=len(BUCKETS))
        cmd = direct_locomotion.CMD
        self.command[mask] = 0.
        idle = self.command_bucket[mask] == 0
        self.command[mask,cmd["stand"]] = idle.float()
        self.command[mask,cmd["velocity"]] = (~idle).float()
        self.command[mask,cmd["body_vx"]:cmd["body_yaw_rate"]+1] = self.requested[mask]

    def actor_obs(self):
        original = super().actor_obs()
        return torch.cat((original, self.phase.sin()[:,None], self.phase.cos()[:,None]),dim=1)

    def _contact_reward(self, heading, moving, healthy):
        # Run the original chronological contact diagnostics. Their support
        # certificate is never a gate for the V0.2 velocity reward below.
        diagnostic = super()._contact_reward(heading,moving,healthy)
        _, _, slip, _, _, _ = diagnostic
        w = self.world
        quat = w.qpos[:,3:7]
        angular = w.qvel[:,3:6]
        first = (self.age == 0) & ~self.post_step_episode
        dt = torch.where(first,POLICY_DT-PHYSICS_DT,POLICY_DT)
        velocity_world = (w.torso_com - self.previous_com_sample) / dt[:,None]
        body = body_vector(quat,velocity_world)
        instant = torch.cat((body,angular),dim=1).nan_to_num(0.,0.,0.)
        filtered = (1.-ALPHA)*self.ema + ALPHA*instant
        self.ema = torch.where(self.ema_ready[:,None],filtered,instant)
        self.ema_ready[:] = True

        # BatchDrive.commit advances unconditionally after the actual 20 ms
        # tick. Rewards use this completed phase, then the next policy reads it.
        self.phase = (self.phase + 2.*math.pi*PHASE_HZ*POLICY_DT) % (2.*math.pi)
        self.command_seconds_left -= POLICY_DT
        contact = w.exact_contact[...,1] > .5
        for i in range(SUBSTEPS):
            loaded = contact[:,i]
            self.air_seconds = torch.where(loaded,0.,self.air_seconds + PHYSICS_DT)
            self.contact_seconds = torch.where(loaded,self.contact_seconds + PHYSICS_DT,0.)
        loaded = contact[:,-1]
        height = torch.where(w.exact_clearance_valid[:,-1],
                             w.exact_contact[:,-1,:,2],0.).clamp(0.,.20)
        cmd = self.command[:,direct_locomotion.CMD["body_vx"]:direct_locomotion.CMD["body_yaw_rate"]+1]
        xy_norm, yaw_abs = cmd[:,:2].norm(dim=1), cmd[:,2].abs()
        moving = (xy_norm >= .01) | (yaw_abs >= .01)
        term = velocity_terms(cmd,self.ema)
        term["phase_support"] = phase_term(self.phase,loaded,height,moving)
        # mjlab 1.6 velocity.mdp.rewards.feet_air_time: strict interior duration
        # bounds, per-foot counts during airborne time, not a landing bonus.
        term["air_time"] = ((self.air_seconds > .06) & (self.air_seconds < .38)).sum(1) * (
            xy_norm+yaw_abs > .01)
        stationary = (self.ema[:,:2].norm(dim=1)<.04) & (self.ema[:,5].abs()<.08) & (self.age+1>=20)
        term["double_stance_stall"] = moving & ((self.contact_seconds > .35).all(1) | stationary)
        qd = w.qvel.index_select(1,self.vadr[6:])
        term["standing_stillness"] = (.25*qd.square().mean(1) + 4.*body.square().sum(1)
                                     + .5*angular.square().sum(1) + (~loaded).sum(1)) * ~moving
        gravity = body_vector(quat,quat.new_tensor([0.,0.,-1.]))
        term["upright"] = torch.exp(-gravity[:,:2].square().sum(1)/.20**2) * (gravity[:,2]<0.)

        # R3-only regularization in the same per-second units; use unchanged
        # R3 load-weighted slip, absolute target smoothing and ROM soft cost.
        delta = self.last_target - self.previous_policy_target
        rom = w.support_metrics[:,5]
        quality = 1.4*slip + .07*angular.square().sum(1) + .09*(delta/.08).square().mean(1)
        quality = torch.where(moving,.10*quality,quality)  # same forward-support R3 run
        r3_cost = quality + 1.5*((rom-.001)/.011).clamp(0.,1.)
        rate_reward = sum(WEIGHTS[key]*value for key,value in term.items())
        self.v02_reward = torch.where(healthy, POLICY_DT*(rate_reward-r3_cost), -5.)
        self.v02_metrics = {f"v02_{key}_raw":value.float().sum() for key,value in term.items()}
        self.v02_metrics["r3_physical_regularizer_rate"] = r3_cost.sum()
        return diagnostic

    def step(self, raw):
        self.previous_com_sample = self.com.clone()
        self.previous_policy_target = self.last_target
        occupancy = torch.bincount(self.command_bucket, minlength=len(BUCKETS))
        next_obs, terminal, _, done, timeout, stats = super().step(raw)
        # Parent reward is intentionally discarded. The native reset, episode
        # termination and same-solve diagnostic metrics are retained.
        stats["reward"] = self.v02_reward.sum()
        for i,name in enumerate(BUCKETS):
            stats[f"bucket_{name}_ticks"] = occupancy[i]
            stats[f"bucket_{name}_sampled"] = self.pending_bucket_samples[i].clone()
        self.pending_bucket_samples.zero_()
        return next_obs, terminal, self.v02_reward, done, timeout, {**stats, **self.v02_metrics}

    def snapshot(self):
        return {**super().snapshot(), "v02_phase_rng":self.phase_rng.get_state(),
                "v02_command_rng":self.command_rng.get_state(), "v02_next_phase_side":self.next_phase_side, "v02":{key:getattr(self,key).clone() for key in self.extra_fields}}

    def restore(self, state):
        super().restore(state)
        self.phase_rng.set_state(state["v02_phase_rng"].cpu())
        self.command_rng.set_state(state["v02_command_rng"].cpu())
        self.next_phase_side = state["v02_next_phase_side"]
        for key in self.extra_fields:
            value = state["v02"][key]
            field = getattr(self,key)
            if value.shape != field.shape or value.dtype != field.dtype:
                raise ValueError(f"Invalid V0.2 transfer state: {key}")
            field.copy_(value)


def build(task, args, transition_ticks):
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from .v02_mirror import symmetry_cfg

    obs = task.observe()
    groups = {"actor":["actor"],"critic":["actor","privileged"]}
    common = dict(hidden_dims=(512,256,128),activation="elu",obs_normalization=True)
    actor = MLPModel(obs,groups,"actor",N_JOINTS,**common,distribution_cfg={
        "class_name":"GaussianDistribution","init_std":args.sigma,
        "std_type":"log","std_range":(args.sigma_min,args.sigma_max),
    })
    critic = MLPModel(obs,groups,"critic",1,**common)
    norm = actor.obs_normalizer
    projection = SimpleNamespace(**{key:getattr(norm,key)[...,:OBS_DIM] for key in ("_mean","_std","_var")})
    initialize_scratch_normalizer(SimpleNamespace(obs_normalizer=projection))
    with torch.no_grad():
        norm._std[...,OBS_DIM:].fill_(.7)
        norm._var[...,OBS_DIM:].fill_(.7**2)
    memory = RolloutStorage("rl",task.world.num_envs,transition_ticks,obs,(N_JOINTS,),str(task.dev))
    mirror = symmetry_cfg(task.world.spec, action_units="affine_raw",
                          center=task.direct_action.center, scale=task.direct_action.scale)
    mirror["env"] = task
    return PPO(actor,critic,memory,device=str(task.dev),symmetry_cfg=mirror,
               **{**PPO_PARAMETERS,"learning_rate":args.lr})


def initialize_mean(ppo, task, args, identity):
    # The archived mean is validated in its original 264-D contract. The
    # throwaway verifier does not advance the real training RNG.
    def original_obs():
        values = task.observe()
        return TensorDict({"actor":values["actor"][:,:OBS_DIM],"privileged":values["privileged"]},
                          batch_size=values.batch_size)
    devices = [task.dev.index] if task.dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        verifier = make_ppo(SimpleNamespace(observe=original_obs),task.dev,
                            task.world.num_envs,1,args.sigma,args.lr,args.sigma_min,args.sigma_max)
        provenance = load_initial_mean(verifier.actor,args.initial_actor_mean,identity)
    trained = verifier.actor.mlp.state_dict()
    expanded = ppo.actor.mlp.state_dict()
    resized = []
    for key in expanded:
        if expanded[key].shape == trained[key].shape:
            expanded[key] = trained[key]
        else:
            if (expanded[key].ndim != 2 or trained[key].shape[1] != OBS_DIM
                or expanded[key].shape[1] != ACTOR_DIM):
                raise ValueError(f"Unexpected phase expansion for actor mean field {key}")
            expanded[key].zero_()
            expanded[key][:,:OBS_DIM] = trained[key]
            resized.append(key)
    if len(resized) != 1:
        raise ValueError("The actor phase transfer must extend exactly one input matrix")
    ppo.actor.mlp.load_state_dict(expanded,strict=True)
    with torch.no_grad():
        full = task.observe()
        original = original_obs()
        expected = task.direct_action(verifier.actor(original),original["actor"])
        measured = task.action_model(ppo.actor(full),full["actor"])
        torch.testing.assert_close(measured,expected,rtol=1e-6,atol=1e-7)
        initial_error = float((measured-expected).abs().max())
    return {**provenance,"zero_phase_columns":resized[0],"initial_target_match_max_rad":initial_error}


def export(task, ppo, destination):
    import onnx

    model=ExportedRhythmActor(ppo.actor,task.action_model).cpu().eval()
    obs=task.observe()["actor"][:8].detach().cpu()
    with NamedTemporaryFile(dir=destination.parent,suffix=".onnx",delete=False) as file:
        tmp=Path(file.name)
    try:
        with torch.no_grad():
            torch.onnx.export(model,obs,str(tmp),input_names=["obs"],output_names=["targets"],
                              dynamic_axes={"obs":{0:"batch"},"targets":{0:"batch"}},opset_version=17,dynamo=False)
            onnx.checker.check_model(str(tmp))
            runtime=onnx_session(tmp,digest(tmp))
            worst=0.
            for samples in (obs[:1],torch.cat((obs,obs[:1]))):
                raw,=runtime.run(["targets"],{"obs":samples.numpy()})
                expected=model(samples).numpy()
                np.testing.assert_allclose(raw,expected,atol=2e-6,rtol=1e-5)
                worst=max(worst,float(abs(raw-expected).max()))
        tmp.replace(destination)
        return worst
    finally:
        tmp.unlink(missing_ok=True)

def identity_for_transfer(args, task, bank, transitions):
    from . import v02_mirror

    identity = identity_for(args,task.world,direct_locomotion,transitions,bank)
    identity.update(
        comparison="V0.2 walking core on R3 native physics",
        actor_observation_count=ACTOR_DIM, phase_frequency_hz=PHASE_HZ,
        weights=WEIGHTS, mirror_loss_coefficient=1.,
        command_sampler={
            "standing":.02,"conditional_moving_buckets":[.16,.28,.20,.36],
            "order":BUCKETS,"vx_range":[-.25,.45],"vy_range":[-.20,.20],"yaw_range":[-.85,.85],
            "turn_min_fraction":.35,"pure_forward_backward_min_speed":.08,
            "pure_strafe_min_speed":.06,"duration_s":[3.,6.],"no_command_prefix":True,
        },
        episode_seconds=direct_locomotion.EPISODE_TICKS*POLICY_DT,
        normalization="Fixed R3 physical scales with .7 nominal phase std",
        reward_units="Term weights and R3 regularizers per second, multiplied by .02; R3 failed transition stays -5",
    )
    original = SimpleNamespace(action_model=task.direct_action,world=task.world,knee_bend=task.knee_bend)
    identity["actor_contract"] = actor_contract(original)
    for path in (__file__,v02_mirror.__file__):
        identity["code_sha256"][Path(path).name] = digest(path)
    for filename in ("mdp_goose.py", "task_velocity.py"):
        original = Path(__file__).resolve().parent.parent / "goose_v02_ppo" / filename
        identity["code_sha256"][f"goose_v02_ppo/{filename}"] = digest(original)
    return identity


def train(args, *, transitions_per_update=TRANSITIONS):
    if version("rsl-rl-lib") != RSL_VERSION:
        raise RuntimeError(f"RSL-RL {RSL_VERSION} required")
    if transitions_per_update % args.worlds or transitions_per_update % 4:
        raise ValueError("The rollout must divide evenly into worlds and four PPO minibatches")
    device=checked_device(args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.stage, args.motion_only, args.support_progress, args.discovery_reward = (
        "forward", True, True, False,
    )
    bank=PostStepStarts(args.post_step_starts)
    world=CPUVectorWorld(args.worlds,device,cases_for(args.worlds),workers=args.workers,
                         measure_support=True,measure_exact=True,measure_impact=True)
    try:
        task=V02VelocityTask(world,args.seed,bank,args.action_gain,args.knee_bend,args.official_start_fraction)
        rollout=transitions_per_update//args.worlds
        ppo=build(task,args,rollout)
        identity=identity_for_transfer(args,task,bank,transitions_per_update)
        initial_iteration,elapsed=0,0.
        if args.resume:
            cp=torch.load(args.resume,map_location="cpu",weights_only=False)
            identity["source_mean"]=cp["identity"]["source_mean"]
            if cp["identity"]!=identity or not 0<cp["update"]<args.updates:
                raise ValueError("Exact resume requires the identical source, phase reward, native cases and mode")
            task.restore(cp["task"])
            ppo.load(cp["ppo"],load_cfg=None,strict=True)
            ppo.learning_rate=cp["lr"]
            torch.set_rng_state(cp["torch_rng"])
            if device.type=="cuda":
                torch.cuda.set_rng_state(cp["cuda_rng"],device)
            initial_iteration,elapsed=cp["update"],cp["seconds"]
        else:
            identity["source_mean"]=initialize_mean(ppo,task,args,identity)
        ppo.train_mode()
        ppo.actor.obs_normalizer.eval()
        obs=task.observe()
        start=perf_counter()
        for update in range(initial_iteration+1,args.updates+1):
            totals={}
            with torch.no_grad():
                for _ in range(rollout):
                    action=ppo.act(obs)
                    obs,terminal,reward,done,timeout,stats=task.step(action)
                    bootstrap=ppo.critic(terminal).squeeze(-1)
                    ppo.process_env_step(obs,reward+ppo.gamma*bootstrap*timeout,done,{})
                    for name,value in stats.items():
                        totals[name]=(totals[name]+value if name in totals else value.clone())
                ppo.compute_returns(obs)
            update_loss=ppo.update()
            report={key:float(value) for key,value in totals.items()}
            row=dict(update=update,transitions=update*transitions_per_update,
                     seconds=elapsed+perf_counter()-start,learning_rate=ppo.learning_rate,
                     mean_reward=report["reward"]/transitions_per_update, task_metrics=report,**update_loss)
            line=json.dumps(row,allow_nan=False)
            print(line,flush=True)
            with (args.output/"training.jsonl").open("a") as handle:
                handle.write(line+"\n")
            if update in (25,50,100) or update==args.updates:
                cp_path=args.output/f"update_{update:05d}.pt"
                actor_path=args.output/f"actor_{update:05d}.onnx"
                atomic_save(dict(identity=identity,update=update,ppo=ppo.save(),task=task.snapshot(),
                                 lr=ppo.learning_rate,seconds=row["seconds"],torch_rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None),
                            cp_path)
                parity=export(task,ppo,actor_path)
                write_json(args.output/"policy.json", {
                    **identity,"actor":actor_path.name,"actor_sha256":digest(actor_path),
                    "checkpoint":cp_path.name,"checkpoint_sha256":digest(cp_path),"checkpoint_update":update,
                    "parity_rad":parity,"input":{"name":"obs","size":ACTOR_DIM,"dtype":"float32",
                                                "tail":["sin_nominal_phase","cos_nominal_phase"]},
                    "output":{"name":"targets","shape":[N_JOINTS],"unit":"absolute radians"},
                    "deployment_clock":"Zero at independent start; advance 1.2 Hz once after each 20 ms action, also at idle.",
                    "r3_differences":[
                        "Exact native R3 dynamics, limits, quiet-beak command map and symmetric mass/terrain matrix",
                        "V0.2 instantaneous COM sensor replaced by time-aligned finite difference of native R3 whole COM",
                        "Source contact found and height ray data use final native force >.5N and actual full-shoe gap",
                        "R3 safe-contact certificate remains diagnostic; no gate on forward progress reward",
                        "V0.2 terms above retained; R3 mechanics costs and native termination remain",
                        "9 s native R3 episode cap retained, while V0.2 used 15 s; source command holds 3–6 s",
                        "Source upper-body commands are held quiet for this locomotion comparison",
                    ],
                })
        return cp_path
    finally:
        world.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--post-step-starts",type=Path,default=DEFAULT_BANK)
    parser.add_argument("--initial-actor-mean",type=Path,default=DEFAULT_MEAN)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--worlds",type=int,default=128)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--updates",type=int,default=100)
    parser.add_argument("--sigma",type=float,default=.125)
    parser.add_argument("--sigma-min",type=float,default=.07)
    parser.add_argument("--sigma-max",type=float,default=.135)
    parser.add_argument("--action-gain",type=float,default=.55)
    parser.add_argument("--knee-bend",type=float,default=.30)
    parser.add_argument("--official-start-fraction",type=float,default=.25)
    parser.add_argument("--lr",type=float,default=PPO_PARAMETERS["learning_rate"])
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    if (args.worlds<4 or args.worlds%4 or TRANSITIONS%args.worlds or not 1<=args.workers<=8 or args.updates<1):
        parser.error("Use a multiple of four worlds dividing 24,576, 1–8 workers and a positive update count")
    if (not np.isfinite(args.sigma_max) or not 1e-6<=args.sigma_min<=args.sigma<=args.sigma_max
        or not np.isfinite(args.lr) or args.lr<=0.):
        parser.error("Invalid standard deviation or learning rate")
    train(args)


if __name__ == "__main__":
    main()
