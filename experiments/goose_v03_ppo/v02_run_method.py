"""Continue the native R3 V0.2-method walking line with straight run templates."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import direct_locomotion, v02_velocity_baseline as walk
from .cpu import CPUVectorWorld
from .direct_post_step import PostStepStarts
from .gait_rhythm_train import checked_device
from .learn import RSL_VERSION, atomic_save
from .plant import PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json
from .policy import N_JOINTS, body_vector

ACTOR_DIM = walk.ACTOR_DIM
PHASE_HZ = 1.5
TEMPLATES = (0., .40, .55, .70)
BUCKETS = ("idle", "vx040", "vx055", "vx070")
LR = 5e-5
ENTROPY = .0015
# Resolved p300 reward parameters from run_v3_move023/spend.json, per second.
WEIGHTS = {
    "linear_tracking": 5., "linear_signed_progress": 1.,
    "angular_tracking": 2.5, "angular_signed_progress": .4, "command_stop": 2.5,
    "double_stance_stall": -1., "standing_stillness": -2.5, "upright": 1.,
}
LINEAR_STD = .15
ANGULAR_STD = .25
STOP_STD = .035
UPRIGHT_STD = .40
SOURCE_LEDGER = walk.OUTPUT.parent/"goose_v02_ppo_v2_20261122/run_v3_move023/spend.json"


def motion_terms(command, ema):
    """The five resolved V0.2 motion terms on shared body-frame SI inputs."""
    xy, wz = command[:, :2], command[:, 2]
    speed = xy.norm(dim=1)
    yaw = wz.abs()
    body, angular = ema[:, :2], ema[:, 3:6]
    projected = (body * (xy/speed.clamp_min(1e-4)[:, None])).sum(1)
    yaw_projected = angular[:, 2]*wz.sign()
    stopped = command[:, :3].square().sum(1) < 1e-10
    return {
        "linear_tracking": torch.exp(-(body-xy).square().sum(1)/LINEAR_STD**2),
        "linear_signed_progress": (projected/speed.clamp_min(.10)).clamp(-.5, 1.)*(speed > .02),
        "angular_tracking": torch.exp(-((angular[:, 2]-wz).square()
                                         + angular[:, :2].square().sum(1))/ANGULAR_STD**2),
        "angular_signed_progress": (yaw_projected/yaw.clamp_min(.20)).clamp(-.5, 1.)*(yaw > .05),
        "command_stop": stopped*torch.exp(-body.square().sum(1)/STOP_STD**2),
    }


def stability_terms(command, ema, body, angular, loaded, qd_legs, gravity, contact_seconds, age):
    moving = (command[:, :2].norm(dim=1) >= .01) | (command[:, 2].abs() >= .01)
    stationary = ((ema[:, :2].norm(dim=1) < .04) & (ema[:, 5].abs() < .08) & (age >= 20))
    return {
        "double_stance_stall": moving & ((contact_seconds > .35).all(1) | stationary),
        "standing_stillness": (.25*qd_legs.square().mean(1) + 4.*body.square().sum(1)
                               + .5*angular.square().sum(1) + (~loaded).sum(1))*~moving,
        "upright": torch.exp(-gravity[:, :2].square().sum(1)/UPRIGHT_STD**2)*(gravity[:, 2] < 0.),
    }


class V02RunTask(walk.V02VelocityTask):
    def _update_command(self, mask):
        resample = mask & (self.command_seconds_left <= 0.)
        if bool(resample.any()):
            count = int(resample.sum())
            bucket = torch.randint(len(TEMPLATES), (count,), device=self.dev, generator=self.command_rng)
            draw = torch.rand(count, 2, device=self.dev, generator=self.command_rng)
            self.requested[resample] = 0.
            self.requested[resample, 0] = draw.new_tensor(TEMPLATES)[bucket] * (.95 + .10 * draw[:, 0])
            self.command_bucket[resample] = bucket
            self.command_seconds_left[resample] = 4. + 2. * draw[:, 1]
            self.pending_bucket_samples += torch.bincount(bucket, minlength=len(walk.BUCKETS))
        cmd = direct_locomotion.CMD
        idle = self.command_bucket[mask] == 0
        self.command[mask] = 0.
        self.command[mask, cmd["stand"]] = idle.float()
        self.command[mask, cmd["velocity"]] = (~idle).float()
        self.command[mask, cmd["body_vx"]:cmd["body_yaw_rate"]+1] = self.requested[mask]

    def _contact_reward(self, heading, moving, healthy):
        diagnostic = direct_locomotion.DirectTask._contact_reward(self, heading, moving, healthy)
        w = self.world
        quat, angular = w.qpos[:, 3:7], w.qvel[:, 3:6]
        first = (self.age == 0) & ~self.post_step_episode
        dt = torch.where(first, POLICY_DT-PHYSICS_DT, POLICY_DT)
        body = body_vector(quat, (w.torso_com - self.previous_com_sample) / dt[:, None])
        instant = torch.cat((body, angular), dim=1).nan_to_num(0., 0., 0.)
        filtered = (1.-walk.ALPHA)*self.ema + walk.ALPHA*instant
        self.ema = torch.where(self.ema_ready[:, None], filtered, instant)
        self.ema_ready[:] = True
        self.phase = (self.phase + 2.*math.pi*PHASE_HZ*POLICY_DT) % (2.*math.pi)
        self.command_seconds_left -= POLICY_DT
        contact = w.exact_contact[..., 1] > .5
        for solve in range(SUBSTEPS):
            self.contact_seconds = torch.where(contact[:, solve], self.contact_seconds + PHYSICS_DT, 0.)
        cmd = self.command[:, direct_locomotion.CMD["body_vx"]:direct_locomotion.CMD["body_yaw_rate"]+1]
        moving = cmd[:, 0] > .01
        term = motion_terms(cmd, self.ema)
        qd = w.qvel.index_select(1, self.vadr[6:])
        gravity = body_vector(quat, quat.new_tensor([0., 0., -1.]))
        term.update(stability_terms(cmd, self.ema, body, angular, contact[:, -1], qd, gravity,
                                    self.contact_seconds, self.age+1))

        # Use R3-only actuator/mechanics regularizers with the existing native
        # ranges and fault thresholds. The legacy action/speed units differ.
        delta = self.last_target - self.previous_policy_target
        rom = w.support_metrics[:, 5]
        quality = 1.4*diagnostic[2] + .07*angular.square().sum(1) + .09*(delta/.08).square().mean(1)
        r3_cost = torch.where(moving, .10*quality, quality) + 1.5*((rom-.001)/.011).clamp(0., 1.)
        rate = sum(WEIGHTS[key]*value for key, value in term.items())
        self.v02_reward = torch.where(healthy, POLICY_DT*(rate-r3_cost), -5.)
        self.v02_metrics = {f"v02_{key}_raw": value.float().sum() for key, value in term.items()}
        self.v02_metrics["r3_physical_regularizer_rate"] = r3_cost.sum()
        self.v02_metrics["vx070_requested_sum_m_s"] = (cmd[:, 0]*(self.command_bucket == 3)).sum()
        return diagnostic

    def step(self, raw):
        obs, terminal, reward, done, timeout, stats = super().step(raw)
        samples = {}
        for i, old in enumerate(walk.BUCKETS):
            for suffix in ("ticks", "sampled"):
                value = stats.pop(f"bucket_{old}_{suffix}")
                if i < len(BUCKETS):
                    samples[f"bucket_{BUCKETS[i]}_{suffix}"] = value
        return obs, terminal, reward, done, timeout, {**stats, **samples}


def transfer(ppo, identity, path):
    cp = torch.load(path, map_location="cpu", weights_only=False)
    source = cp["identity"]
    for key in ("native_source", "actor_contract", "actor_observation_count", "actor_period_s",
                "physical_period_s", "sigma_min", "sigma_max", "rsl_rl"):
        if source[key] != identity[key]:
            raise ValueError(f"Incompatible R3 walking checkpoint: {key}")
    if source["comparison"] != "V0.2 walking core on R3 native physics" or source["phase_frequency_hz"] != 1.2:
        raise ValueError("Use a completed checkpoint from this R3 V0.2-method walking line")
    if cp["update"] < 1:
        raise ValueError("Source checkpoint has no completed PPO update")
    # V0.2 train_resume.load_accounted_policy(weights_only=True) copies actor,
    # critic and their normalizers and distribution, keeping fresh optimizer.
    ppo.load(cp["ppo"], load_cfg={"actor": True, "critic": True}, strict=True)
    return {"path": str(path.resolve()), "sha256": digest(path), "walk_updates": cp["update"],
            "walk_control_steps": cp["update"]*source["transitions_per_update"],
            "loaded": ["actor", "critic", "normalizers", "actor_distribution"],
            "source_mean": source["source_mean"], "optimizer": "fresh Adam"}


def train(args, *, transitions_per_update=walk.TRANSITIONS):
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
    world=CPUVectorWorld(args.worlds,device,walk.cases_for(args.worlds),workers=args.workers,
                         measure_support=True,measure_exact=True,measure_impact=True)
    try:
        task=V02RunTask(world,args.seed,bank,args.action_gain,args.knee_bend,args.official_start_fraction)
        rollout=transitions_per_update//args.worlds
        ppo=walk.build(task,args,rollout)
        ppo.schedule, ppo.entropy_coef = "fixed", ENTROPY
        identity=walk.identity_for_transfer(args,task,bank,transitions_per_update)
        identity.update(comparison="V0.2 straight run core on R3 native physics",
                        phase_frequency_hz=PHASE_HZ, phase_use="observation only", weights=WEIGHTS,
                        command_sampler={"templates_m_s":TEMPLATES,"probability":[.25]*4,
                                         "multiplier":[.95,1.05],"duration_s":[4.,6.]},
                        disabled_reward_terms=["biped_phase_gait","cadence_free_alternation","air_time"],
                        resolved_source_reward={"lineage":"V0.2 run_v3_move023 p300",
                            "ledger_sha256":digest(SOURCE_LEDGER), "config":"recipe.run_v3_move023.cfg.rewards",
                            "linear_std_m_s":LINEAR_STD, "angular_std_rad_s":ANGULAR_STD,
                            "stop_std_m_s":STOP_STD, "upright_std":UPRIGHT_STD, "motion_ema_tau_s":walk.TAU},
                        geometry_and_mechanics={
                            "native_equivalents": {
                                "double_stance_stall/standing_stillness": "same formulas; actual native foot force >.5 N and COM finite difference",
                                "upright": "native torso gravity projection",
                                "foot_slip": "native normal-force-weighted tangential contact speed above .012 m/s",
                            },
                            "source_terms_not_transferred": {
                                "foot_clearance/foot_swing_height": "source ray/site target penalties omitted; exact full-shoe clearance and contact remain diagnostic",
                                "bent_knee_leg_pose/upper_pose_tracking/upper_pose_bias": "R3 standing reset, action map and quiet upper-body command replace source joint postures",
                                "action_rate_l2/action_acc_l2/joint_acc_l2/joint_vel_l2/torque_rate_l2":
                                    "R3 physical control-target smoothing and torso-rate cost; official native drive remains authoritative",
                                "rom_margin/speed_margin/thermal_margin/self_collisions/nonfoot_ground/ankle_cup_clearance":
                                    "R3 measured ROM soft cost and native safety with official drive, actuator/thermal and collision boundaries",
                            },
                        })
        identity["ppo"].update(schedule="fixed",entropy_coef=ENTROPY)
        identity["code_sha256"][Path(__file__).name] = digest(__file__)
        v02_root=Path(__file__).resolve().parent.parent/"goose_v02_ppo"
        for filename in ("run_v3_recipe.py", "run_v3_phase.py", "train_resume.py"):
            identity["code_sha256"][f"goose_v02_ppo/{filename}"] = digest(v02_root/filename)
        initial_iteration,elapsed=0,0.
        if args.resume:
            cp=torch.load(args.resume,map_location="cpu",weights_only=False)
            identity["walk_transfer"]=cp["identity"]["walk_transfer"]
            if cp["identity"]!=identity or not 0<cp["update"]<args.updates:
                raise ValueError("Exact resume requires the identical run stage, native cases and mode")
            task.restore(cp["task"])
            ppo.load(cp["ppo"],load_cfg=None,strict=True)
            ppo.learning_rate=cp["lr"]
            torch.set_rng_state(cp["torch_rng"])
            if device.type=="cuda":
                torch.cuda.set_rng_state(cp["cuda_rng"],device)
            initial_iteration,elapsed=cp["update"],cp["seconds"]
        else:
            identity["walk_transfer"]=transfer(ppo,identity,args.walk_checkpoint)
        if identity["walk_transfer"]["walk_updates"] != args.global_start_update:
            raise ValueError("Global start update must match the parent's completed walking update")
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
                     global_update=identity["walk_transfer"]["walk_updates"]+update,
                     global_control_steps=identity["walk_transfer"]["walk_control_steps"]+update*transitions_per_update,
                     seconds=elapsed+perf_counter()-start,learning_rate=ppo.learning_rate,
                     mean_reward=report["reward"]/transitions_per_update, task_metrics=report,**update_loss)
            line=json.dumps(row,allow_nan=False)
            print(line,flush=True)
            with (args.output/"training.jsonl").open("a") as handle:
                handle.write(line+"\n")
            if update % 25 == 0 or update==args.updates:
                cp_path=args.output/f"update_{update:05d}.pt"
                actor_path=args.output/f"actor_{update:05d}.onnx"
                atomic_save(dict(identity=identity,update=update,ppo=ppo.save(),task=task.snapshot(),
                                 lr=ppo.learning_rate,seconds=row["seconds"],
                                 global_control_steps=row["global_control_steps"],global_update=row["global_update"],
                                 torch_rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None),
                            cp_path)
                parity=walk.export(task,ppo,actor_path)
                write_json(args.output/"policy.json", {
                    **identity,"actor":actor_path.name,"actor_sha256":digest(actor_path),
                    "checkpoint":cp_path.name,"checkpoint_sha256":digest(cp_path),"checkpoint_update":update,
                    "parity_rad":parity,"global_control_steps":row["global_control_steps"],
                    "global_update":row["global_update"],"input":{"name":"obs","size":ACTOR_DIM,"dtype":"float32",
                                                "tail":["sin_nominal_phase","cos_nominal_phase"]},
                    "output":{"name":"targets","shape":[N_JOINTS],"unit":"absolute radians"},
                    "deployment_clock":"Zero at independent start; advance 1.5 Hz once after each 20 ms action, also at idle.",
                    "r3_differences":[
                        "Exact native R3 dynamics, limits, quiet-beak command map and symmetric mass/terrain matrix",
                        "V0.2 instantaneous COM sensor replaced by time-aligned finite difference of native R3 whole COM",
                        "Source contact found uses actual native contact force >.5 N",
                        "R3 safe-contact certificate remains diagnostic; no gate on forward progress reward",
                        "Resolved V0.2 p300 run tracking, stability and command-stop terms with existing R3 mechanics costs and native termination",
                        "9 s native R3 episode cap retained; command holds 4–6 s as in V0.2",
                        "Upper-body commands are held quiet; legacy reward curricula and randomization do not replace R3 settings",
                    ],
                })
        return cp_path
    finally:
        world.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--post-step-starts",type=Path,default=walk.DEFAULT_BANK)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--walk-checkpoint",type=Path)
    parser.add_argument("--global-start-update", type=int, required=True)
    origin.add_argument("--resume",type=Path)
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
    parser.set_defaults(lr=LR)
    args=parser.parse_args()
    if (args.worlds<4 or args.worlds%4 or walk.TRANSITIONS%args.worlds or not 1<=args.workers<=8 or args.updates<1):
        parser.error("Use a multiple of four worlds dividing 24,576, 1–8 workers and a positive update count")
    if (not np.isfinite(args.sigma_max) or not 1e-6<=args.sigma_min<=args.sigma<=args.sigma_max
        or not np.isfinite(args.lr) or args.lr<=0.):
        parser.error("Invalid standard deviation or learning rate")
    train(args)


if __name__ == "__main__":
    main()
