"""Compare joint-only and physical return objectives on one native periodic law."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_retarget import feet, smooth
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


ARCH = OUTPUT / "gait_architecture_round2"
SOURCE = ARCH / "hybrid03.npz"
PREPARED = OUTPUT / "gait_native_release_round2/fused_heading_round2/trial_01.npz"
SWING = OUTPUT / "gait_overtake_round2/nearest_control.npz"
OUT = OUTPUT / "gait_periodic_optimization_round2"
PRELUDE_S = .28
SEED = 261203222
# Transfer time, delay, knee-time factor, roll, sagittal, roll-rate, knee extension,
# commanded speed, sagittal gain, lateral gain, velocity anticipation, swing time.
CENTER = np.array([.58,.02,.85,-.03,-.04,.035,.04,.12,1.55,.18,.12,1.])
LOW = np.array([.26,0.,.55,-.12,-.12,0.,0.,.10,.65,0.,.06,.70])
HIGH = np.array([.72,.08,1.18,.08,.075,.085,.14,.19,2.30,1.25,.19,1.20])
WORK = {}


def reflected(layout, value):
    swap, signs = layout
    return value[swap] * signs


def measured_mirror(world, trace):
    model = world.model
    data = mj.MjData(model)
    data.qpos[:] = world.spec.stand
    mj.mj_forward(model,data)
    names = world.spec.names
    qadr = world.spec.qpos_adr
    joint = [int(np.flatnonzero(model.jnt_qposadr == q)[0]) for q in qadr]
    swap = np.arange(len(names))
    for i, name in enumerate(names):
        if name.startswith(("left_", "right_")):
            side, part = name.split("_",1)
            swap[i] = names.index(("right" if side == "left" else "left") + "_" + part)
    axial = np.array([-1.,1.,-1.])
    polar = np.array([1.,-1.,1.])
    direction = np.array([float((data.xaxis[joint[src]]*axial) @ data.xaxis[joint[dst]])
                          for dst,src in enumerate(swap)])
    if np.any(np.abs(direction) < .999):
        raise RuntimeError("Native joint axes cannot be consistently reflected")
    sign = np.sign(direction)
    if not np.array_equal(sign * sign[swap], np.ones(len(sign))) or not np.array_equal(swap[swap], np.arange(len(swap))):
        raise RuntimeError("Native joint reflection is not an involution")
    nominal, _ = feet(data, trace.sites)
    checks = {}
    for dst in range(6,12):
        src = swap[dst]
        q = world.spec.stand.copy()
        q[qadr[dst]] += .0001
        data.qpos[:] = q
        mj.mj_kinematics(model,data)
        right = (data.site_xpos[trace.sites[1]]-nominal[1]) / .0001
        q = world.spec.stand.copy()
        q[qadr[src]] += .0001 * sign[dst]
        data.qpos[:] = q
        mj.mj_kinematics(model,data)
        left = (data.site_xpos[trace.sites[0]]-nominal[0]) / .0001
        error = np.linalg.norm(left * polar-right)
        if error > 2.e-3:
            raise RuntimeError(f"Native mirrored FK for {names[dst]} disagrees by {error}")
        checks[names[dst]] = float(error)
    return (swap,sign), dict(reflection=dict(zip(names, sign.tolist())), foot_site_jacobian_error_m_per_rad=checks)


def setup(variation=0):
    w = NativeWorld()
    with np.load(PREPARED) as p, np.load(SOURCE) as hybrid, np.load(SWING) as swing:
        original = p["targets"]
        pre = len(original)
        append = round(PRELUDE_S / POLICY_DT) + variation
        route = hybrid["targets"][:pre+append]
        launch = swing["targets"][pre:]
        trace, _ = replay(w, route)
        data = trace.arrays()
        n = pre*SUBSTEPS
        exact = {k: bool(np.array_equal(data[k][:n], p[k]) and np.array_equal(data[k][n:], hybrid[k][:append*SUBSTEPS]))
                 for k in ("qpos","qvel","foot_force","clearance")}
    if not all(exact.values()) or not score_safety(trace,w.spec)["pass"]:
        raise RuntimeError("Measured moving hybrid03 preload did not replay safely")
    layout, checked = measured_mirror(w,trace)
    meta = dict(state_prefix_exact=exact, preload_s=w.data.time,
                preload_load_n=trace.rows[-1]["foot_force"].tolist(), mirrors=checked,
                source_sha=digest(SOURCE), swing_sha=digest(SWING))
    return w, route, launch, original[-1], layout, meta


class PhysicalPhase:
    def __init__(self, world, layout, trace):
        self.world = world
        self.trace = trace
        self.layout = layout
        self.model = world.model
        self.scratch = mj.MjData(self.model)
        self.hips = [self.model.body(f"{name}_hip_yaw").id for name in ("left","right")]
        self.jp = np.empty((3,self.model.nv))
        self.jr = np.empty_like(self.jp)
        self.foot_joint = [world.spec.qvel_adr[12:],world.spec.qvel_adr[6:12]]

    def update(self):
        self.scratch.qpos[:] = self.world.data.qpos
        mj.mj_kinematics(self.model,self.scratch)
        mj.mj_comPos(self.model,self.scratch)

    def frame(self, side):
        p,r = feet(self.scratch,self.trace.sites)
        x = r[side,:,0].copy()
        x[2] = 0.
        x /= max(1.e-8,np.linalg.norm(x))
        return p,r,np.array([x,[-x[1],x[0],0.],[0.,0.,1.]])

    def snapshot(self,swing,load):
        self.update()
        pose, foot_rotation, basis = self.frame(1-swing)
        stand = 1-swing
        sign = np.array([1.,1. if swing == 1 else -1.,1.])
        lateral_sign=sign[1]
        w,s = self.world,self.world.spec
        q,v = w.data.qpos[s.qpos_adr], w.data.qvel[s.qvel_adr]
        if swing == 0:
            q,v = reflected(self.layout,q),reflected(self.layout,v)
        root = basis @ self.scratch.xmat[self.trace.torso].reshape(3,3)
        mj.mj_jacSubtreeCom(self.model,self.scratch,self.jp,self.trace.torso)
        com_v = self.jp @ w.data.qvel
        com = self.scratch.subtree_com[self.trace.torso]
        geom = foot_rotation[stand].T @ foot_rotation[swing]
        quat = np.empty(4)
        angle = np.empty(3)
        mj.mju_mat2Quat(quat,geom.ravel())
        mj.mju_quat2Vel(angle,quat,1.)
        lengths=np.linalg.norm(pose-self.scratch.xpos[self.hips],axis=1)
        return dict(joints=q[6:].tolist(), joint_rate=v[6:].tolist(),
                    com_relative=(sign*(basis@(com-pose[stand]))).tolist(),
                    com_velocity=(sign*(basis@com_v)).tolist(),
                    torso_roll=float(lateral_sign*np.arctan2(root[2,1],root[2,2])),
                    roll_rate=float(lateral_sign*w.data.qvel[3]),
                    foot_relative=(sign*(basis@(pose[swing]-pose[stand]))).tolist(),
                    foot_orientation=(np.array([lateral_sign,1.,lateral_sign])*angle).tolist(),
                    leg_length=lengths[[stand,swing]].tolist(),
                    contact_load=(np.asarray(load)[[stand,swing]] /
                                  (s.mass*abs(self.model.opt.gravity[2]))).tolist())

    def adjust(self,target, correction, gain, load):
        for side,offset in ((0,12),(1,6)):
            mj.mj_jacSite(self.model,self.scratch,self.jp,self.jr,self.trace.sites[side])
            columns=self.foot_joint[side]
            J=np.vstack((self.jp,.085*self.jr))[:,columns]
            d=J.T @ np.linalg.solve(J@J.T+.014**2*np.eye(6),np.r_[correction,0.,0.,0.])
            W=.3+.7*load[side]/max(load.sum(),1.)
            target[offset:offset+6]+=gain*W*np.clip(d,-.34,.34)


def mismatch(begin,end):
    fields = ("joints","joint_rate","com_relative","com_velocity","foot_relative",
              "foot_orientation","leg_length","contact_load","torso_roll","roll_rate")
    return {k: (np.asarray(end[k])-np.asarray(begin[k])).tolist() for k in fields}


def costs(errors):
    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))
    a = rms(errors["joints"])/.17 + .25*rms(errors["joint_rate"])/1.5 + rms(errors["foot_relative"])/.045
    b = (a + 2.*rms(errors["com_relative"][:2])/.040 + rms(errors["com_velocity"][:2])/.12
         + abs(errors["torso_roll"])/.18 + .5*abs(errors["roll_rate"])/1.
         + .4*rms(errors["foot_orientation"])/.20 + rms(errors["leg_length"])/.04
         + .6*rms(errors["contact_load"])/.35)
    return float(a),float(b)


def rollout(world, launch, nominal, layout, warm, initial_load, knobs, requested_halves,
            heading_weight=0., heading_feedback=0., target_filter=None, swing_adjustment=None):
    T, delay, knee_scale, roll_knot, sag_knot, roll_rate, extension, vx, gain, lat, anticipate, speed_factor = knobs
    raw = RawTrace(world)
    phys=PhysicalPhase(world,layout,raw)
    positions, targets, events, boundaries = [],[],[],[]
    swing=1
    mode="swing"
    age0=world.data.time
    start=age0
    previous=warm.copy()
    incoming=warm.copy()
    force=np.asarray(initial_load)
    first=phys.snapshot(swing,force)
    boundaries.append(first)
    start_com=phys.scratch.subtree_com[raw.torso].copy()
    world_source_com=start_com.copy()
    task_forward=phys.scratch.xmat[raw.torso].reshape(3,3)[:,0].copy()
    task_forward[2]=0.
    task_forward/=np.linalg.norm(task_forward)

    def command_frame(stance):
        basis=phys.frame(stance)[2]
        if not heading_weight:
            return basis
        forward=(1.-heading_weight)*basis[0]+heading_weight*task_forward
        forward/=np.linalg.norm(forward)
        return np.array([forward,[-forward[1],forward[0],0.],[0.,0.,1.]])

    side_anchor=command_frame(1-swing)
    canonical=np.array(first["com_relative"])
    canonical_velocity=np.array(first["com_velocity"])
    if heading_weight:
        sole=phys.scratch.site_xpos[raw.sites[1-swing]]
        mj.mj_jacSubtreeCom(world.model,phys.scratch,phys.jp,raw.torso)
        canonical=side_anchor@(start_com-sole)
        canonical_velocity=side_anchor@(phys.jp@world.data.qvel)
    yaw_axes=tuple(world.spec.names.index(f"{side}_hip_yaw") for side in ("left","right"))
    last_swing_start_time=world.data.time
    air=0
    aired=False
    lift_time=None
    lift_location=None
    first_fail=None
    terminal_reason=None

    def observe(w,before,record):
        raw(w,before,record)
        p,_=feet(raw.scratch,raw.sites)
        positions.append(p)

    for _ in range(round(requested_halves*1.5/POLICY_DT)):
        age=world.data.time-age0
        phys.update()
        com=phys.scratch.subtree_com[raw.torso].copy()
        previous_rows=raw.rows[-5:]
        velocity=(com-previous_rows[0]["com"])/POLICY_DT if len(previous_rows)==5 else np.array([.036,0.,0.])
        heading=side_anchor[0]
        left=side_anchor[1]
        if mode=="swing":
            if age>.56:
                terminal_reason="no genuine landing before swing cutoff"
                break
            source=launch[min(len(launch)-1, round(age*speed_factor/POLICY_DT))]
            phase_target=source if swing==1 else reflected(layout,source)
            blend=smooth(age/(.04 if not events else .08))
            command=incoming+blend*(phase_target-incoming)
            # Apply the same moving task law on both halves in the measured stance frame.
            travel=(com-start_com)@heading
            error=np.clip(vx*age-travel+anticipate*(vx-velocity@heading),-.05,.08)
            correction=-heading*error
        else:
            phase_side=1-swing
            goal=nominal if phase_side==1 else reflected(layout,nominal)
            u=smooth((age-delay)/T)
            mid=4.*u*(1.-u)
            command=touch_action+(goal-touch_action)*u
            phase_leg=6 if phase_side==1 else 12
            other=12 if phase_side==1 else 6
            bend=smooth((age-delay)/(T*knee_scale))
            command[phase_leg+2:phase_leg+5]=touch_action[phase_leg+2:phase_leg+5]+bend*(
                goal[phase_leg+2:phase_leg+5]-touch_action[phase_leg+2:phase_leg+5])
            side_sign=1. if phase_side==1 else -1.
            command[phase_leg+3]-=side_sign*extension*mid
            command[phase_leg+2]+=.55*side_sign*extension*mid
            command[phase_leg+4]+=.45*side_sign*extension*mid
            for off,k in ((6,1),(12,-1)):
                command[off+1]+=side_sign*roll_knot*mid
                command[off+5]-=.65*side_sign*roll_knot*mid
                command[off+2]+=k*sag_knot*mid
                command[off+4]-=.65*k*sag_knot*mid
            command[other+1]-=roll_rate*mid*np.clip(world.data.qvel[3],-2.,2.)
            # Double support propels COM and starts the next boundary under
            # the actually loaded foot, never under an imposed model root.
            foot,_,_=phys.frame(swing)
            canon_side=1. if phase_side==1 else -1.
            target=foot[swing]+heading*canonical[0]+canon_side*left*canonical[1]
            progress=smooth(age/(T+delay))
            desired=touch_com+progress*(target-touch_com)
            miss=desired-com
            xerror=np.clip(.66*(miss@heading)+anticipate*(vx-velocity@heading),-.06,.08)
            lateral_error=np.clip(miss@left-anticipate*(velocity@left-canon_side*canonical_velocity[1]),-.07,.07)
            correction=-heading*xerror-left*lat*lateral_error
        phys.adjust(command,correction,gain,force)
        if heading_feedback:
            torso=phys.scratch.xmat[raw.torso].reshape(3,3)
            forward=torso[:,0]
            yaw_error=np.arctan2(forward[0]*task_forward[1]-forward[1]*task_forward[0],
                                 forward[:2]@task_forward[:2])
            yaw_velocity=(torso@world.data.qvel[3:6])[2]
            turn=np.clip(heading_feedback*(yaw_error-.045*yaw_velocity),-.035,.035)
            for side,axis in enumerate(yaw_axes):
                mj.mj_jacSite(world.model,phys.scratch,None,phys.jr,raw.sites[side])
                jac=phys.jr[2,world.spec.qvel_adr[axis]]
                share=np.clip(force[side] / (0.65*world.spec.mass*abs(world.model.opt.gravity[2])),0.,1.)
                command[axis]-=turn*share*jac/(jac*jac+.035)
        command[5]=0.
        command=np.clip(command,*world.spec.command_ranges.T)
        if swing_adjustment is not None and mode == "swing":
            command=swing_adjustment(world,command,swing,age,phys)
        if target_filter is not None:
            command=target_filter(world,command)
        world.step(command,observe)
        targets.append(command.copy())
        previous=command
        recent=RawTrace.__new__(RawTrace)
        recent.rows=raw.rows[-SUBSTEPS:]
        first_fail=first_safety_fault(recent,world.spec)
        force=np.mean([r["foot_force"] for r in recent.rows],axis=0)
        if first_fail:
            terminal_reason="native safety fault"
            break
        if mode=="swing":
            for rawrow,foot in zip(recent.rows,positions[-SUBSTEPS:]):
                f=rawrow["foot_force"]
                active=f[swing]<.5 and rawrow["clearance"][swing]>.005 and f[1-swing]>10.
                if active:
                    if air==0:
                        lift_time=rawrow["time"]+PHYSICS_DT
                        lift_location=foot[swing].copy()
                    air+=1
                    aired=air>=round(.040/PHYSICS_DT)
                elif not aired:
                    air=0
                if aired and f[swing]>5. and f[1-swing]>10.:
                    dx=float((foot[swing]-lift_location)@heading)
                    if dx>.005:
                        events.append(dict(swing=swing,lift_s=lift_time,touch_s=rawrow["time"]+PHYSICS_DT,
                                           forward_mm=1000.*dx, stance_lead_mm=float(1000.*((foot[swing]-foot[1-swing])@heading)),
                                           physical_clear_s=air*PHYSICS_DT, landing_force_n=f.tolist()))
                        mode="transfer"
                        age0=world.data.time
                        touch_action=previous.copy()
                        touch_com=com.copy()
                        break
        elif world.data.time-age0 >= T+delay - 1.e-9:
            if force[swing]<=10.:
                terminal_reason="new support unavailable at relabel boundary"
                break
            swing=1-swing
            next_state=phys.snapshot(swing,force)
            boundaries.append(next_state)
            if len(boundaries)-1==requested_halves:
                terminal_reason="requested halves completed"
                break
            mode="swing"
            age0=world.data.time
            last_swing_start_time=age0
            side_anchor=command_frame(1-swing)
            start_com=phys.scratch.subtree_com[raw.torso].copy()
            incoming=previous.copy()
            air=0
            aired=False
    safety=score_safety(raw,world.spec)
    errors=[mismatch(first,b) for b in boundaries[1:]]
    final=phys.snapshot(1-swing if mode=="transfer" else swing,force)
    provisional=mismatch(first,final)
    score=[costs(e) for e in errors] or [costs(provisional)]
    means=np.mean(score,axis=0)
    # Use the same world direction and integrated configuration at both ends.
    # The support-frame axis rotates independently of the task heading.
    final_pos=phys.scratch.subtree_com[raw.torso]
    delta=final_pos-world_source_com
    distance=float(delta@task_forward)
    task_left=np.array([-task_forward[1],task_forward[0],0.])
    complete=bool(len(boundaries)-1==requested_halves and len(events)>=requested_halves and safety["pass"])
    report=dict(events=events, completed_boundaries=len(boundaries)-1, qualified=complete,
                boundaries=boundaries, boundary_errors=errors, partial_error=provisional,
                A_joint_foot_loss=float(means[0]),B_full_return_loss=float(means[1]), first_fault=first_fail,
                safety=safety, duration_s=float(world.data.time-start),
                fixed_heading_world=task_forward.tolist(), lateral_com_mm=float(delta@task_left*1000.),
                forward_com_mm=float(distance*1000.), average_com_speed_m_s=float(distance/(world.data.time-start)),
                terminal_reason=terminal_reason, last_swing_start_s=last_swing_start_time)
    return report,raw,np.array(positions),np.array(targets)


def initialize():
    world,prefix,launch,nominal,layout,meta=setup()
    WORK.update(world=world,state=world.snapshot(),incoming=prefix[-1],launch=launch,
                nominal=nominal, layout=layout,load=meta["preload_load_n"])


def particle(item):
    index,knobs=item
    w=WORK["world"]
    w.restore(WORK["state"])
    r,*_=rollout(w,WORK["launch"],WORK["nominal"],WORK["layout"],WORK["incoming"],WORK["load"],knobs,2)
    return dict(index=index,parameters=knobs.tolist(),**r)


def rank(row,kind):
    return (not row["qualified"], -row["completed_boundaries"], -len(row["events"]),
            not row["safety"]["pass"], row[kind], -row["duration_s"])


def optimize():
    rng=np.random.default_rng(SEED)
    names=("A_joint_foot_loss","B_full_return_loss")
    rows=[]
    means={name:CENTER.copy() for name in names}
    std={name:.28*(HIGH-LOW) for name in names}
    with ProcessPoolExecutor(2,initializer=initialize) as pool:
        for generation in range(8):
            population=[]
            # Both scores rank the exact same native trajectories, even when
            # elites from each objective help propose the next shared batch.
            z=rng.normal(size=(16,len(CENTER)))
            for name in names:
                candidates=np.clip(means[name]+z*std[name],LOW,HIGH)
                candidates[0]=means[name]
                population.extend(candidates)
            rows+=list(pool.map(particle,enumerate(population,len(rows))))
            for name in names:
                elite=sorted(rows,key=lambda r:rank(r,name))[:10]
                params=np.array([p["parameters"] for p in elite])
                means[name]=params.mean(axis=0)
                std[name]=np.maximum(.065*(HIGH-LOW),.65*params.std(axis=0)+.35*std[name])
            print(f"native={len(rows)} safe2={sum(r['qualified'] for r in rows)} "
                  f"touch2={sum(len(r['events'])>=2 for r in rows)} "
                  f"winners={[min(rows,key=lambda r:rank(r,n))['index'] for n in names]}",flush=True)
    return rows


def confirm(row, name, halves, variation=0):
    w,prefix,launch,nominal,layout,meta=setup(variation)
    result,trace,positions,issued=rollout(w,launch,nominal,layout,prefix[-1],
                                        meta["preload_load_n"],row["parameters"],halves)
    route=np.vstack((prefix,issued))
    actual,sole=replay(NativeWorld(),route)
    a,b=actual.arrays(),trace.arrays()
    exact={k:bool(np.array_equal(a[k][-len(positions):],b[k]))
           for k in ("qpos","qvel","foot_force","actuator_force","clearance")}
    if not all(exact.values()):
        raise RuntimeError("Independent raw native action replay failed")
    path=OUT/f"{name}.npz"
    write_npz(path,**a,targets=route,sole_position=sole)
    return dict(index=row["index"],requested_halves=halves,exact=exact,trace=path.name,
                trace_sha=digest(path),**result)


def main():
    _,_,_,_,_,source=setup()
    rows=optimize()
    names=("A_joint_foot_loss","B_full_return_loss")
    selected={name:min(rows,key=lambda r:rank(r,name)) for name in names}
    verified={name:confirm(row,name,2) for name,row in selected.items()}
    repetition={}
    for name,row in selected.items():
        if row["qualified"]:
            repetition[name]=confirm(row,name+"_repeat",4)
            if repetition[name]["qualified"]:
                repetition[name+"_unused_starts"]=[confirm(row,name+f"_start{i}",4,i) for i in (-1,1)]
    result=dict(source=source,same_native_candidate_pool=True,seed=SEED,physical_trials=len(rows),
                candidates_per_objective=len(rows),
                genuine_by_count=dict(Counter(len(r["events"]) for r in rows)),
                safe_two=sum(r["qualified"] for r in rows), selected=verified,repeated=repetition,
                first_faults=dict(Counter((r["first_fault"]["axis"] or "contact")
                                          if r["first_fault"] else "none" for r in rows)))
    write_json(OUT/"trials.json",rows)
    write_json(OUT/"decision.json",result)
    print(json.dumps(result),flush=True)


def four_trial(row):
    world=WORK["world"]
    world.restore(WORK["state"])
    result,*_=rollout(world,WORK["launch"],WORK["nominal"],WORK["layout"],WORK["incoming"],
                      WORK["load"],row["parameters"],4)
    return dict(index=row["index"],parameters=row["parameters"],**result)


def verify_repetitions():
    original=OUT/"decision.json"
    decision=json.loads(original.read_text())
    safe_two=[r for r in json.loads((OUT/"trials.json").read_text()) if r["qualified"]]
    with ProcessPoolExecutor(2,initializer=initialize) as pool:
        repeats=list(pool.map(four_trial,safe_two,chunksize=2))
    names=("A_joint_foot_loss","B_full_return_loss")
    champion={name:min(repeats,key=lambda r:rank(r,name)) for name in names}
    exact={}
    for name,row in champion.items():
        exact[name]=confirm(row,"repeated_"+name,4)
        if row["qualified"]:
            exact[name+"_unused_starts"]=[confirm(row,name+f"_new_start_{i}",4,i) for i in (-2,2)]
    receipt=dict(frozen_repeated_candidates=len(repeats), no_new_parameter_candidates=True,
                 actual_touches=dict(Counter(len(r["events"]) for r in repeats)),
                 fully_safe_four=sum(r["qualified"] for r in repeats),
                 selection=exact,
                 first_faults=dict(Counter((r["first_fault"]["axis"] or "contact")
                                            if r["first_fault"] else "none" for r in repeats)))
    write_json(OUT/"repeated_trials.json",repeats)
    write_json(OUT/"repeated_decision.json",receipt)
    decision["frozen_repetition_audit"]=receipt
    write_json(original,decision)
    print(json.dumps(receipt),flush=True)


def cold_audit():
    report=json.loads((OUT/"repeated_decision.json").read_text())["selection"]
    receipts={}
    for mode,row in report.items():
        if isinstance(row,list) or not row["qualified"]:
            continue
        path=OUT/row["trace"]
        with np.load(path) as saved:
            targets=saved["targets"]
            raw,sole=replay(NativeWorld(),targets)
            native=raw.arrays()
            exact={k:bool(np.array_equal(saved[k],native[k]))
                   for k in ("qpos","qvel","clearance","foot_force","actuator_force")}
        if not all(exact.values()):
            raise RuntimeError("Cold-process full action replay diverged")
        events=[]
        for event in row["events"]:
            lift=round(event["lift_s"]/PHYSICS_DT)-1
            land=round(event["touch_s"]/PHYSICS_DT)-1
            side=event["swing"]
            events.append(dict(**event,world_x_advance_mm=float(1000.*(sole[land,side,0]-sole[lift,side,0])),
                               world_x_lead_mm=float(1000.*(sole[land,side,0]-sole[land,1-side,0]))))
        receipts[mode]=dict(index=row["index"], exact=exact, events=events,
                            same_world_steps=len(native["time"]),sha256=digest(path))
    write_json(OUT/"cold_replay.json",receipts)
    print(json.dumps(receipts),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat-saved",action="store_true")
    parser.add_argument("--cold-audit",action="store_true")
    args=parser.parse_args()
    if args.cold_audit:
        cold_audit()
    elif args.repeat_saved:
        verify_repetitions()
    else:
        main()
