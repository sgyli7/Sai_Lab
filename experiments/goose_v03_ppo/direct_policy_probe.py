"""Native CPU counterfactual for direct-PPO mean, actual exploration and zero mean."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from .direct_locomotion import DirectTargets
from .direct_locomotion_train import make_ppo, validate_normalizer
from .evaluate import RawTrace, score_safety
from .gait_cycle_metrics import landing_events
from .gait_landing_recovery import first_safety_fault
from .plant import NativeWorld, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz
from .policy import BEAK_AXIS, COMMAND_DIM, N_JOINTS, OBS_DIM
from .qualification import Actor, CMD

CASES = tuple((mass, hot) for mass in ("light", "heavy") for hot in (False, True))
SPEED = .20


def restore_mean(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    setup = data["identity"]
    empty = TensorDict({"actor": torch.zeros(4, OBS_DIM), "privileged": torch.zeros(4,1)}, batch_size=[4])
    task = SimpleNamespace(observe=lambda: empty)
    ppo = make_ppo(task, torch.device("cpu"), 4, 1, setup["sigma"], sigma_min=setup["sigma_min"],
                   sigma_max=setup["sigma_max"])
    ppo.load(data["ppo"], load_cfg={"actor": True}, strict=True)
    mean = ppo.actor.eval()
    validate_normalizer(mean)
    distribution = mean.distribution
    sigma = distribution.log_std_param.detach().clamp(*distribution.log_std_range).exp()
    if sigma.shape != (N_JOINTS,) or not bool(sigma.isfinite().all()):
        raise ValueError("Checkpoint has an invalid learned sigma")
    return mean, sigma, setup, int(data["update"])


def action_motion(values, origin, names):
    if not len(values):
        return None
    difference = np.abs(np.diff(np.asarray(values), axis=0, prepend=np.asarray(origin)[None]))
    return {
        "absolute_rms_rad_per_20ms": float(np.sqrt(np.mean(difference**2))),
        "absolute_p95_rad_per_20ms": float(np.percentile(difference,95)),
        "peak_rad_per_20ms_by_joint": dict(zip(names, difference.max(axis=0).tolist(), strict=True)),
    }


@torch.no_grad()
def run(case, mode, seed, mean, sigma, setup, path, actor_sha, duration, output):
    mass, hot = case
    world = NativeWorld(mass, hot)
    spec = world.spec
    controller = DirectTargets(spec, action_gain=setup["action_gain"], knee_bend=setup["knee_bend"]).eval()
    deployed = Actor(world, path, actor_sha)
    raw = RawTrace(world)
    positions, issued, sampled, obs_rows = [], [], [], []
    cmd = np.zeros(COMMAND_DIM, dtype=np.float32)
    cmd[CMD["velocity"]] = 1.
    cmd[CMD["body_vx"]] = SPEED
    direction = np.array([1., 0.])
    initial_com = world.data.subtree_com[raw.torso].copy()
    initial = world.data.qpos.copy()
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    first_fault = None
    parity_error = 0.
    runtime_error = None

    def record(plant, before, result):
        raw(plant, before, result)
        positions.append(raw.scratch.site_xpos[raw.sites].copy())

    for _ in range(round(duration / POLICY_DT)):
        expected = deployed(cmd)
        obs = np.concatenate((deployed.history.ravel(), cmd))[None]
        actor_obs = torch.from_numpy(obs)
        means = mean(TensorDict({"actor": actor_obs}, batch_size=[1]))
        torch_mean = controller(means, actor_obs)[0].numpy()
        parity_error = max(parity_error, float(np.abs(expected-torch_mean).max()))
        np.testing.assert_allclose(expected, torch_mean, rtol=1e-5, atol=2e-6)
        if mode == "mean":
            target = expected
            action = means
        else:
            action = (means + sigma*torch.randn(means.shape, generator=generator)
                      if mode == "sampled" else torch.zeros_like(means))
            target = controller(action, actor_obs)[0].numpy()
        lo, hi = spec.command_ranges.T
        if (not np.isfinite(target).all() or target[BEAK_AXIS] != 0.
            or np.any(target < lo - 1e-7) or np.any(target > hi + 1e-7)):
            raise ValueError("Counterfactual left the same legal actuator surface")
        deployed.prev = controller.position.encode(torch.from_numpy(target)).numpy()
        sampled.append(action[0].numpy().copy())
        obs_rows.append(obs[0].copy())
        issued.append(target.copy())
        try:
            world.step(target, record)
        except (RuntimeError, FloatingPointError) as error:
            runtime_error = f"{type(error).__name__}: {error}"
            break
        recent = RawTrace.__new__(RawTrace)
        recent.rows = raw.rows[-SUBSTEPS:]
        first_fault = first_safety_fault(recent, spec)
        if first_fault is not None:
            break
    if not raw.rows:
        raise RuntimeError(f"No native trace in {case}, {mode}: {runtime_error}")
    arrays = raw.arrays()
    time = arrays["time"]
    finished = float(time[-1] + PHYSICS_DT)
    valid_end = first_fault["solved_time_s"] - PHYSICS_DT if first_fault else finished
    safe_idx = np.flatnonzero(time < valid_end - 1e-9)
    if len(safe_idx) > 1:
        lo, hi = safe_idx[0], safe_idx[-1]
        advance = float((arrays["com"][hi, :2] - arrays["com"][lo, :2]) @ direction)
        speed = advance / float(time[hi] - time[lo])
    else:
        advance, speed = None, None
    events = (landing_events(arrays, np.asarray(positions), direction, 0., valid_end)
              if len(safe_idx) > 1 else [])
    proven = [row for row in events if row["qualified"]]
    alternating = sum(a["foot"] != b["foot"] for a, b in zip(proven[:-1], proven[1:]))
    label = f"{mass}_{'hot' if hot else 'cold'}_{mode}" + (f"_{seed}" if seed is not None else "")
    trace = output / f"{label}.npz"
    write_npz(trace, **arrays, sole_position=positions, targets=issued, raw_action=sampled,
              actor_observations=obs_rows, initial_qpos=initial, initial_com=initial_com)
    return {
        "case": case, "control": mode, "seed": seed, "commanded_m_s": SPEED,
        "fixed_heading_com_forward_m_before_fault": advance,
        "fixed_heading_com_speed_m_s_before_fault": speed,
        "genuine_landings": events, "qualified_landings": len(proven), "qualified_alternations": alternating,
        "safety": score_safety(raw,spec), "first_fault": first_fault, "runtime_error": runtime_error,
        "physics_end_s": finished, "completed_requested_duration": len(issued) == round(duration/POLICY_DT)
                       and first_fault is None and runtime_error is None,
        "issued_target_motion":action_motion(issued, spec.neutral, spec.names),
        "measured_joint_motion":action_motion(
            arrays["qpos"][SUBSTEPS-1::SUBSTEPS, spec.qpos_adr], initial[spec.qpos_adr], spec.names),
        "torch_onnx_same_input_max_error_rad":parity_error,
        "trace":str(trace),"trace_sha256":digest(trace),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--actor",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--duration",type=float,default=6.)
    parser.add_argument("--sample-seed",type=int,action="append")
    parser.add_argument("--smoke",action="store_true",help="One light-cold case, 0.12 s and one sample seed")
    args = parser.parse_args()
    if args.smoke:
        args.duration = .12
    if (not np.isfinite(args.duration) or args.duration <= 0. or
        abs(round(args.duration/POLICY_DT)*POLICY_DT-args.duration)>1e-9):
        parser.error("Duration must be a positive multiple of the 20 ms period")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    mean,sigma,setup,update = restore_mean(args.checkpoint)
    actor_sha = digest(args.actor)
    cases = CASES[:1] if args.smoke else CASES
    seeds = args.sample_seed or ([31] if args.smoke else [31,53])
    report = {
        "checkpoint_sha256":digest(args.checkpoint),"actor_sha256":actor_sha,"checkpoint_update":update,
        "command_from_first_tick_m_s":SPEED,"requested_duration_s":args.duration,
        "learned_sigma_in_joint_order":sigma.tolist(),"training_stage":setup["stage"],"cases":[],
        "scope":"CPU matched native counterfactual from the official flat standing state",
    }
    for case in cases:
        for mode, seed in [("mean",None),*(("sampled",v) for v in seeds),("zero",None)]:
            result = run(case,mode,seed,mean,sigma,setup,args.actor,actor_sha,args.duration,args.output)
            report["cases"].append(result)
            print(case,mode,seed,result["qualified_landings"],result["fixed_heading_com_speed_m_s_before_fault"],
                  result["first_fault"],flush=True)
            write_json(args.output/"report.json",report)


if __name__ == "__main__":
    main()
