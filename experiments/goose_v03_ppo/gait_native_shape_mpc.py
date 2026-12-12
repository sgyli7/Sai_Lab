"""Track a low-sway two-foot reference by shooting through exact native dynamics."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_lip_native_baseline import ENTRY, read, yaw
from .gait_pace_probe import contacts
from .gait_retarget import feet, kinematics
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


OUT = OUTPUT / "gait_orbit_round3/low_sway_native"
TRIALS = 24
LEGS = np.arange(6, 18)
MAX_RESIDUAL = np.tile([.13, .19, .24, .22, .20, .20], 2)
SMOOTH_RATE = np.r_[np.full(6, 2.5), np.tile([2., 2.8, 4.5, 4.5, 3.8, 2.8], 2)]


def quintic(t):
    u = np.clip(t, 0., 1.)
    return u**3 * (10. - 15.*u + 6.*u**2)


def connect(delta_position, delta_velocity, t, duration):
    u = min(t / duration, 1.)
    taper = 1. - quintic(u)
    derivative = -30. * u**2 * (1.-u)**2 / duration
    difference = delta_position + t * delta_velocity
    return taper * difference, taper * delta_velocity + derivative * difference


def inverse_feedforward(world, profile, force_path):
    """Map the planned shoe forces to a nominal position command correction."""
    with np.load(force_path,allow_pickle=False) as source:
        if not np.array_equal(source["time_s"],profile["time_s"]):
            raise ValueError("The shoe-force reference and actuator reference use different clocks")
        if not np.array_equal(source["desired_sole_position_m"],profile["desired_sole_position_m"]):
            raise ValueError("The shoe-force and actuator references refer to different footholds")
        cop = source["foot_cop_world_m"].copy()
        force = source["desired_foot_force_n"].copy()
    raw = RawTrace(world)
    model, data, spec = world.model, raw.scratch, world.spec
    qvel = gaussian_filter1d(profile["qvel"][:-1], .9, axis=0, mode="wrap")
    acceleration = (np.roll(qvel,-1,axis=0) - np.roll(qvel,1,axis=0))/(2.*POLICY_DT)
    qvel = np.vstack((qvel,qvel[0]))
    acceleration = np.vstack((acceleration,acceleration[0]))
    torque = np.empty_like(qvel)
    ground = np.zeros_like(qvel)
    zero = np.zeros(3)
    for i, pose in enumerate(profile["qpos"]):
        data.qpos[:] = pose
        data.qvel[:] = qvel[i]
        mj.mj_forward(model,data)
        data.qacc[:] = acceleration[i]
        mj.mj_rne(model,data,1,torque[i])
        torque[i] -= data.qfrc_passive
        for side, body in enumerate(raw.feet):
            mj.mj_applyFT(model,data,force[i,side],zero,cop[i,side],body,ground[i])
    residual = torque - ground
    motor = residual[:,spec.qvel_adr]
    offset = np.zeros_like(profile["targets"])
    offset[:,LEGS] = np.clip((.65*motor[:,LEGS] + spec.kd[LEGS]*qvel[:,spec.qvel_adr[LEGS]]) / spec.kp[LEGS],
                             -.14,.14)
    report = {"source_sha256":digest(force_path),"command_offset_peak_rad":float(np.max(np.abs(offset))),
              "unactuated_force_rms_n":float(np.sqrt(np.mean(np.sum(residual[:,:3]**2,axis=1)))),
              "unactuated_moment_rms_nm":float(np.sqrt(np.mean(np.sum(residual[:,3:6]**2,axis=1)))),
              "peak_joint_torque_by_axis_nm":np.max(np.abs(motor),axis=0).tolist()}
    return offset, report


class Geometry:
    def __init__(self, world):
        self.model = world.model
        raw = RawTrace(world)
        self.data = raw.scratch
        self.torso = raw.torso
        self.sites = raw.sites
        self.jac = np.empty((3, self.model.nv))

    def sample(self, q, v):
        kinematics(self.model, self.data, q)
        p, r = feet(self.data, self.sites)
        center = self.data.subtree_com[self.torso].copy()
        mj.mj_jacSubtreeCom(self.model, self.data, self.jac, self.torso)
        speed = self.jac @ v
        return center, speed, p, r

    def torso_motion(self, velocity, heading_rotation):
        mj.mj_jacBody(self.model, self.data, None, self.jac, self.torso)
        rotation = heading_rotation.T @ self.data.xmat[self.torso].reshape(3,3)
        roll = np.arctan2(rotation[2,1], rotation[2,2])
        pitch = np.arcsin(-np.clip(rotation[2,0], -1., 1.))
        yaw_error = np.arctan2(rotation[1,0], rotation[0,0])
        return np.array([roll,pitch,yaw_error]), heading_rotation.T @ (self.jac @ velocity)


class Reference:
    def __init__(self, profile, state, w, pressure, force_path):
        self.data = profile
        names = ("com_m", "com_velocity_m_s", "sole_position_m", "sole_rotation")
        self.curve = [profile.get(f"desired_{name}", profile[f"actual_{name}"])
                      if pressure else profile[f"actual_{name}"] for name in names]
        self.period = len(profile["time_s"]) - 1
        if not 30 <= self.period <= 100:
            raise ValueError("Reference needs a complete two-step cycle")
        times = profile["time_s"][:self.period + 1]
        if not np.allclose(times, np.arange(self.period + 1) * POLICY_DT, rtol=0., atol=1.e-9):
            raise ValueError("Reference does not use the native policy clock")
        self.heading = state["fixed_heading"]
        self.yaw = float(np.arctan2(self.heading[1], self.heading[0]))
        self.rotation = Rotation.from_euler("z", self.yaw).as_matrix()
        self.initial_target = state["previous_targets"]
        self.dual_entry = state.get("dual_entry", False)
        self.jpos = w.spec.qpos_adr
        self.feedforward, self.feedforward_receipt = (None,None) if force_path is None else inverse_feedforward(w,profile,force_path)
        self.geometry = Geometry(w)
        center, speed, position, _ = self.geometry.sample(w.data.qpos, w.data.qvel)
        if not np.allclose(center, state["world_com"], rtol=0., atol=1.e-8):
            raise RuntimeError("Moving state does not match the native source")
        self.active = int(state["support"])
        if "support_weights" in profile:
            self.weights = profile["support_weights"]
        else:
            self.weights = np.eye(2)[profile["support_side"]]
        near = np.flatnonzero(self.weights[:self.period, self.active] >= .60)
        if self.dual_entry:
            weights = self.weights[:self.period]
            load = weights[:,self.active]
            near = np.flatnonzero((weights.min(axis=1) >= .15) & (load >= .49) & (np.roll(load,-4) > load))
        if len(near) == 0:
            raise ValueError("No physically compatible phase for the initial support")

        def fit(k):
            p, v, f, _ = self.unaligned(k)
            offset = position[self.active] - f[self.active]
            error = np.r_[(f[1-self.active] + offset - position[1-self.active]) / [.08,.06,.035],
                          (p + offset - center) / [.11,.075,.08], (v - speed) / [.4,.32,.24]]
            dq = (profile["targets"][k,LEGS] - w.data.qpos[self.jpos[LEGS]]) / .55
            return float(error @ error + .33 * dq @ dq)

        self.entry = min(near, key=fit)
        c, v, f, _ = self.unaligned(self.entry)
        self.translation = position[self.active] - f[self.active]
        self.delta_com = center - c - self.translation
        self.delta_speed = speed - v
        self.delta_foot = position - f - self.translation
        planned_com = profile.get("desired_com_m",profile["actual_com_m"])
        forward = float(planned_com[-1,0]-planned_com[0,0])
        if forward <= 0.:
            raise ValueError("Periodic reference needs a positive planned displacement")
        self.stride = forward * np.r_[self.heading, 0.]

    def unaligned(self, k):
        center, velocity, position, rotation = self.curve
        return (center[k] @ self.rotation.T, velocity[k] @ self.rotation.T,
                position[k] @ self.rotation.T, self.rotation @ rotation[k])

    def at(self, tick):
        turns, k = divmod(self.entry + tick, self.period)
        com, velocity, feet_goal, rotation = self.unaligned(k)
        translation = self.translation + self.stride * turns
        t = tick * POLICY_DT
        offset, derivative = connect(self.delta_com, self.delta_speed, t, .42 if self.dual_entry else .30)
        planned_weight = self.weights[k]
        # Match the actual stance anchor before walking into the geometric reference.
        adapted_feet = feet_goal + translation + (1.-quintic(t/(.36 if self.dual_entry else .24))) * self.delta_foot
        pose_fade = .30 if self.dual_entry else .22
        nominal = self.data["targets"][k]
        if self.feedforward is not None:
            nominal = nominal + self.feedforward[k]
        pose = self.initial_target + quintic((t + POLICY_DT) / pose_fade) * (nominal-self.initial_target)
        return pose, com + translation + offset, velocity + derivative, adapted_feet, rotation, planned_weight


class Shooting:
    def __init__(self, world, reference, rng, optimise, pressure, smooth_motion=False):
        self.shadow = NativeWorld(model=world.model)
        self.spec = world.spec
        self.reference = reference
        self.trace = RawTrace(self.shadow)
        self.geometry = Geometry(self.shadow)
        self.rng = rng
        self.optimise = optimise
        self.pressure = pressure
        self.smooth_motion = smooth_motion
        self.horizon, self.knots = (18,3) if pressure else (11,2)
        self.next_targets = None
        self.weight = self.spec.mass * abs(world.model.opt.gravity[2])
        self.floor = float(world.data.geom_xpos[self.trace.floor,2])
        p = np.linspace(0., self.knots-1, self.horizon)
        self.interpolation = np.maximum(0., 1. - np.abs(p[:,None] - np.arange(self.knots)))

    def score(self, snapshot, actions, goals, anchor, previous_delta):
        w, trace = self.shadow, self.trace
        w.restore(snapshot)
        trace.rows.clear()
        cost, fault = 0., None
        first = None
        last_delta = previous_delta
        angular_before = None
        if self.smooth_motion:
            self.geometry.sample(w.data.qpos,w.data.qvel)
            _, angular_before = self.geometry.torso_motion(w.data.qvel,self.reference.rotation)
        for i, (target, goal) in enumerate(zip(actions, goals, strict=True)):
            w.step(target, trace)
            if i == 0:
                first = (trace.rows[0]["qpos"], trace.rows[0]["foot_force"])
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-SUBSTEPS:]
            fault = first_safety_fault(recent, self.spec)
            if fault:
                break
            nominal, c_target, v_target, p_target, r_target, support = goal
            c, v, p, r = self.geometry.sample(w.data.qpos, w.data.qvel)
            load = np.mean([s["foot_force"] for s in recent.rows], axis=0) / self.weight
            applied = target - (anchor if i == 0 else actions[i-1])
            c_err = (c - c_target) / [.048,.052,.034]
            v_err = (v - v_target) / [.26,.29,.19]
            p_err = (p - p_target) / [.066,.052,.025]
            r_err = r[:,:,2] - r_target[:,:,2]
            expected_load = support
            if self.pressure or abs(support[0]-support[1]) >= .98:
                expected_load = np.clip(support, .02, .98)
            load_error = np.clip(load, 0., 1.6) - expected_load
            loss = (c_err @ c_err + 1.05 * (v_err @ v_err) + .55*np.sum(p_err**2)
                    + 1.5*np.sum(r_err**2) + .28*np.sum(load_error**2)
                    + .40*(1.-w.data.xmat[self.geometry.torso,8])
                    + 1.6*np.sum(applied**2) + .45*np.sum((target-nominal)**2))
            if self.pressure:
                loaded = np.minimum(np.maximum(load, 0.), expected_load)
                sole_height = np.maximum(recent.rows[-1]["clearance"], 0.)
                clearance_error = (sole_height - np.maximum(p_target[:,2] - self.floor, 0.)) / .027
                q = w.data.qpos[self.spec.qpos_adr[LEGS]]
                dq = w.data.qvel[self.spec.qvel_adr[LEGS]]
                lo, hi = self.spec.hard_ranges[LEGS].T
                extrapolated = q + .045 * dq
                margin = np.maximum.reduce((lo + .018 - extrapolated, extrapolated - hi + .018, np.zeros_like(q)))
                loss += (3.3*np.sum((expected_load-loaded)**2) + .45*np.sum(clearance_error**2)
                         + .6*np.sum(support[:,None]*p_err**2) + 4.*(1.-w.data.xmat[self.geometry.torso,8])
                         + .35*np.sum((margin/.06)**2))
            if self.smooth_motion:
                posture, angular_rate = self.geometry.torso_motion(w.data.qvel,self.reference.rotation)
                angle_error = posture / [.15,.24,.25]
                gyro_error = angular_rate / [.85,1.25,1.00]
                delta_gyro = (angular_rate-angular_before) / [.48,.65,.48]
                command_jitter = (applied-last_delta) / (SMOOTH_RATE * POLICY_DT)
                peak_load = np.max([s["foot_force"] for s in recent.rows]) / self.weight
                loss += (.65*(angle_error @ angle_error) + .88*(gyro_error @ gyro_error)
                         + .21*(delta_gyro @ delta_gyro) + .12*np.mean(command_jitter**2)
                         + .34*max(peak_load-1.7,0.)**2)
                last_delta = applied
                angular_before = angular_rate
            cost += loss
        count = len(trace.rows) if not fault else max(0,round((fault["solved_time_s"]-snapshot["integration"][0])/PHYSICS_DT)-1)
        return (-count, float(cost)), fault, first

    def choose(self, world, tick, last, previous_delta):
        goals = [self.reference.at(tick + j + 1) for j in range(self.horizon)]
        nominal = np.array([goal[0] for goal in goals])
        snapshot = world.snapshot()
        lo, hi = self.spec.command_ranges.T
        best = None
        best_params = None

        def evaluate(action, params=None):
            nonlocal best, best_params
            bounded = np.clip(action,lo,hi)
            if self.smooth_motion:
                prior = last
                delta_limit = SMOOTH_RATE * POLICY_DT
                for i, target in enumerate(bounded):
                    bounded[i] = prior + np.clip(target-prior, -delta_limit, delta_limit)
                    prior = bounded[i]
            score, fault, first = self.score(snapshot, bounded, goals, last, previous_delta)
            if best is None or score < best[0]:
                best = score, fault, first, bounded
                best_params = params
            return score

        evaluate(nominal, np.zeros((self.knots,12)))
        if self.optimise:
            if self.next_targets is not None:
                evaluate(np.vstack((self.next_targets[1:], nominal[-1:])))
            evaluate(np.repeat(last[None], self.horizon, axis=0))
            center = np.zeros((self.knots,12))
            if best_params is None:
                indices = np.rint(np.linspace(0, self.horizon-1, self.knots)).astype(int)
                center = (best[3][indices][:,LEGS] - nominal[indices][:,LEGS]) / MAX_RESIDUAL
            sigma = .50
            for _ in range(2):
                candidates = np.clip(center + sigma*self.rng.normal(size=(TRIALS,self.knots,12)), -1.,1.)
                candidates[0] = np.clip(center,-1.,1.)
                scores = []
                for offsets in candidates:
                    control = nominal.copy()
                    control[:,LEGS] += self.interpolation @ offsets * MAX_RESIDUAL
                    scores.append(evaluate(control, offsets))
                selected = sorted(range(TRIALS),key=scores.__getitem__)[:5]
                center = candidates[selected].mean(0)
                sigma *= .66
        self.next_targets = best[3].copy()
        return best


def read_profile(path):
    with np.load(path, allow_pickle=False) as data:
        return {key:data[key] for key in data.files if key in ("targets", "time_s", "qpos", "qvel", "support_side", "support_weights")
                or key.startswith(("actual_", "desired_"))}


def load_dual_entry(world, source, tick, support):
    end = tick * SUBSTEPS
    with np.load(source, allow_pickle=False) as data:
        if not 0 < tick <= len(data["targets"]):
            raise ValueError("Dual-support tick is outside the original action trail")
        targets = data["targets"][:tick].copy()
        expected = {name: data[name][end-SUBSTEPS:end].copy() for name in ("qpos","qvel")}
    trace, _ = replay(world,targets)
    recent = trace.rows[-SUBSTEPS:]
    exact = all(np.array_equal(np.array([row[name] for row in recent]),values) for name, values in expected.items())
    if not exact or not score_safety(trace,world.spec)["pass"]:
        raise RuntimeError("Static-entry prefix does not match the original, safe physical source")
    if np.array([row["foot_force"] for row in recent]).min() <= 25.:
        raise RuntimeError("Static entry does not have both measured stance loads over 25 N")
    geometry = Geometry(world)
    center, velocity, _, _ = geometry.sample(world.data.qpos,world.data.qvel)
    if np.linalg.norm(velocity[:2]) > .10:
        raise RuntimeError("Static entry exceeds the designated .10 m/s bridge speed")
    forward = Rotation.from_quat(world.data.qpos[[4,5,6,3]]).as_matrix()[:2,0]
    state = {"world_com":center,"support":support,"fixed_heading":forward/np.linalg.norm(forward),
             "previous_targets":targets[-1],"entry":{"speed_m_s":float(np.linalg.norm(velocity[:2]))},
             "dual_entry":True}
    return state, targets, exact


def run(config):
    row, path, out, optimise, pressure, bridge, smooth_motion, force_path, duration = config
    w = NativeWorld()
    if bridge is None:
        states,_ = read()
        state = states[row]
        source = Path(state["source"]["source_path"])
        if digest(source) != state["source"]["source_sha256"]:
            raise RuntimeError("Native entry source hash differs")
        with np.load(source, allow_pickle=False) as data:
            prefix_targets = data["targets"][:state["entry"]["source_tick"]].copy()
        replay(w, prefix_targets)
        exact_initial = np.array_equal(w.snapshot()["integration"],state["integration"])
        if not exact_initial or w.drive.checkpoint_state() != state["snapshot"]["drive"]:
            raise RuntimeError("Native entry changed after cold, stateful replay")
    else:
        source, tick = bridge
        state, prefix_targets, exact_initial = load_dual_entry(w,source,tick,row)
    reference = Reference(read_profile(path), state, w, pressure, force_path)
    plan = Shooting(w,reference,np.random.default_rng(192602+row),optimise,pressure,smooth_motion)
    start = w.data.time
    live = RawTrace(w)
    target = state["previous_targets"].copy()
    previous_delta = target - prefix_targets[-2] if len(prefix_targets) > 1 else np.zeros_like(target)
    actions, positions, previews = [], [], []
    preview_equal = True
    first_unavoidable = None

    def observe(world, before, rec):
        live(world,before,rec)
        positions.append(feet(live.scratch,live.sites)[0])

    total_ticks = max(55,reference.period+5) if duration is None else round(duration/POLICY_DT)
    for tick in range(total_ticks):
        result = plan.choose(w,tick,target,previous_delta)
        score,fault,expected,future = result
        previews.append(dict(tick=tick, safe_ms=int(-score[0]*PHYSICS_DT*1000), fault=fault, tracking_loss=score[1]))
        if -score[0] < SUBSTEPS:
            first_unavoidable = fault
            break
        next_target = future[0].copy()
        previous_delta, target = next_target - target, next_target
        first = len(live.rows)
        w.step(target,observe)
        actions.append(target)
        preview_equal &= all(np.array_equal(live.rows[first][name],value)
                             for name,value in zip(("qpos","foot_force"),expected,strict=True))
        if not preview_equal:
            raise RuntimeError("The selected one-step native preview changed in the live rollout")
    case = out / f"entry_{row:02}_{'preview' if optimise else 'direct'}"
    c,v,_,_ = reference.geometry.sample(w.data.qpos,w.data.qvel)
    duration = w.data.time - start
    events = []
    if live.rows:
        raw = live.arrays()
        marks = np.array(positions)
        projected = marks.copy()
        projected[:,:,0] = marks[:,:,:2] @ reference.heading
        events = contacts(raw,projected,len(marks))
        combined = np.vstack((prefix_targets,actions))
        final_native, soles = replay(NativeWorld(), combined)
        whole = final_native.arrays()
        parity = {name:bool(np.array_equal(whole[name][-len(marks):],raw[name])) for name in
                  ("qpos","qvel","pre_qpos","foot_force","clearance","actuator_force")}
        if not all(parity.values()):
            raise RuntimeError("Uninterrupted official replay differs after native reference tracking")
        write_npz(case/"native.npz", **whole, targets=combined, sole_position=soles)
    else:
        parity = {}
    report = dict(entry_row=row if bridge is None else None, initial_support=("left","right")[reference.active],
                  dual_entry=state.get("dual_entry",False), entry_native_s=start, preview=optimise, exact_initial=exact_initial,
                  pressure_objective=pressure, smooth_motion=smooth_motion, horizon_s=plan.horizon * POLICY_DT,
                  inverse_feedforward=reference.feedforward_receipt,
                  entry_speed_m_s=state["entry"]["speed_m_s"], reference_phase_s=reference.entry*POLICY_DT,
                  safe_duration_s=duration, requested_duration_s=total_ticks*POLICY_DT,
                  stop=first_unavoidable, executed_ticks=len(actions),
                  safety=score_safety(live,w.spec), contact_events=events,
                  fixed_heading_m= float((c-state["world_com"])[:2] @ reference.heading),
                  final_fixed_heading_m_s=float(v[:2] @ reference.heading), all_substep_parity=parity,
                  one_step_preview_parity=bool(preview_equal and actions), reference_sha256=digest(path),
                  source_path=str(source),source_sha256=digest(source),fixed_heading_xy=reference.heading.tolist(),
                  replay_data=str(case/"native.npz") if actions else None)
    write_json(case/"decision.json",{**report, "planner":previews})
    print(row,optimise,round(duration,3),len(events),first_unavoidable,flush=True)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--rows",nargs="+",type=int,choices=(0,5,6),default=(0,5,6))
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    parser.add_argument("--direct-only",action="store_true")
    parser.add_argument("--pressure",action="store_true",help="Track the designed COM and stronger support transfer objective")
    parser.add_argument("--smooth",action="store_true",help="Limit command slew and penalize torso angular movement and foot impacts")
    parser.add_argument("--force-reference",type=Path,help="Foot forces and pressure centers for the same geometric reference")
    parser.add_argument("--static-source",type=Path,help="Original stance-entry tape for a low-speed bridge")
    parser.add_argument("--static-tick",type=int,help="20 ms boundary reached from the beginning of the original tape")
    parser.add_argument("--static-side",choices=("left","right"),help="Selected initial support when starting from both feet")
    parser.add_argument("--duration",type=float,help="Time to continue testing the reference in the original simulator")
    args = parser.parse_args()
    if bool(args.static_source) != bool(args.static_tick):
        parser.error("A static bridge requires both the original tape and its stance tick")
    if args.static_side is not None and args.static_source is None:
        parser.error("A chosen initial support requires the two-foot source")
    if args.duration is not None and (not np.isfinite(args.duration) or not .2 <= args.duration <= 6.):
        parser.error("Test duration must be between 0.2 and 6 seconds")
    bridge = (args.static_source,args.static_tick) if args.static_source else None
    rows = args.rows if bridge is None else (0,1) if args.static_side is None else (("left","right").index(args.static_side),)
    modes = (False,) if args.direct_only else (False,True)
    with ProcessPoolExecutor(args.workers) as workers:
        result = list(workers.map(run,[(row,args.reference,args.output,on,args.pressure,bridge,args.smooth,args.force_reference,
                                       args.duration)
                                       for row in rows for on in modes]))
    write_json(args.output/"decision.json",{"cases":result,"source_entry_sha256":digest(ENTRY/"entries.npz"),
               "scope":"Physical short-horizon tracking from real motion, not walking qualification"})


if __name__ == "__main__":
    main()
