"""Reach a narrower dual-foot stance by moving one foot in the native world."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_native_shape_mpc import Geometry, load_dual_entry, quintic
from .gait_pace_probe import contacts
from .gait_retarget import Retarget, feet
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


SOURCE = OUTPUT / "gait_narrow_round2/left_20.0_0.4_True.npz"
OUT = OUTPUT / "gait_orbit_round3/narrow_stance_native"
START_TICK = 566
TOTAL_S = 2.10
TARGET_WIDTH = .16
SCALES = np.array([.17,.10,.035,.016,.020,.040,.09,.022])


class Preparation:
    def __init__(self, swing, source, start_tick, align):
        self.world = w = NativeWorld()
        state,self.prefix,_ = load_dual_entry(w,source,start_tick,1-swing)
        self.seed = w.snapshot()
        self.start = w.data.time
        self.swing = swing
        self.stance = 1-swing
        self.initial = self.prefix[-1]
        self.initial_pose = w.data.qpos.copy()
        self.initial_rotation = w.data.xmat[w.model.body("torso").id].reshape(3,3).copy()
        self.align_body = align
        self.heading = np.r_[state["fixed_heading"],0.]
        self.leftward = np.array([-self.heading[1],self.heading[0],0.])
        self.measure = Geometry(w)
        trace = RawTrace(w)
        self.retarget = Retarget(w,trace)
        self.center0,_,self.soles,self.rotations = self.measure.sample(w.data.qpos,w.data.qvel)
        self.floor = float(w.data.geom_xpos[trace.floor,2])
        self.goal = self.soles.copy()
        self.goal[swing] = self.soles[self.stance] + (1-2*swing)*TARGET_WIDTH*self.leftward
        self.goal[:,2] = self.floor
        self.flat = Rotation.from_euler("z",np.arctan2(self.heading[1],self.heading[0])).as_matrix()
        self.lo,self.hi = w.spec.command_ranges.T

    def control(self, time, params):
        shift, swing, lateral, lift, down, lead, toe, center_x = params*SCALES
        shift_time = .59 + shift
        swing_time = .49 + swing
        load = quintic(np.clip(time/shift_time,0.,1.))
        swing_phase = np.clip((time-shift_time)/swing_time,0.,1.)
        land = quintic(swing_phase)
        recover = quintic(np.clip((time-shift_time-swing_time)/.54,0.,1.))
        un = self.swing
        hold = self.stance
        soles = self.soles.copy()
        goal = self.goal[un] + lead*self.heading
        soles[un] += land*(goal-soles[un])
        soles[un,2] += (.024+lift)*np.sin(np.pi*swing_phase)**2
        soles[hold,2] += min(.6,load)*(self.floor-soles[hold,2])
        center = self.center0.copy()
        through = self.soles[hold] + (1.-2*un)*(.033+lateral)*self.leftward
        through += center_x*self.heading
        center[:2] += load*(through[:2]-self.center0[:2])
        center[:2] = (1.-recover)*center[:2] + recover*(.5*(soles[hold]+goal))[:2]
        center[2] -= (.023+down)*load*(1.-.14*recover)
        source = Rotation.from_matrix(self.rotations)
        align = Rotation.from_matrix(self.flat @ self.rotations.transpose(0,2,1))
        blend = np.full(2,.5*load)
        blend[un] = land
        r = (Rotation.from_rotvec(align.as_rotvec()*blend[:,None]) * source).as_matrix()
        tilt = Rotation.from_rotvec([0.,toe*np.sin(np.pi*swing_phase),0.]).as_matrix()
        r[un] = tilt @ r[un]
        weights = np.ones(2)
        weights[hold] += 1.25*load*(1.-recover)
        torso = None
        if self.align_body:
            align_torso = Rotation.from_matrix(self.flat @ self.initial_rotation.T).as_rotvec()
            torso = Rotation.from_rotvec((.35*land+.65*recover)*align_torso).as_matrix() @ self.initial_rotation
        delta = self.retarget.shift_reference(self.initial_pose,self.center0,soles,r,center,weights,torso)
        command = self.initial.copy()
        command[self.retarget.legs] += delta
        return np.clip(command,self.lo,self.hi)

    def run(self, params):
        w = self.world
        w.restore(self.seed)
        trace = RawTrace(w)
        marks,targets = [],[]
        fault = None

        def observe(world,before,record):
            trace(world,before,record)
            marks.append(feet(trace.scratch,trace.sites)[0])

        for i in range(round(TOTAL_S/POLICY_DT)):
            cmd = self.control(i*POLICY_DT,params)
            w.step(cmd,observe)
            targets.append(cmd)
            recent = RawTrace.__new__(RawTrace)
            recent.rows = trace.rows[-SUBSTEPS:]
            fault = first_safety_fault(recent,w.spec)
            if fault:
                break
        raw = trace.arrays()
        safe = score_safety(trace,w.spec)
        sole = np.asarray(marks)
        coordinates = sole.copy()
        coordinates[:,:,0] = -sole @ self.leftward if self.swing==0 else sole @ self.leftward
        safe_count = len(sole) if fault is None else max(0,round((fault["solved_time_s"]-self.start)/PHYSICS_DT)-1)
        landings = [e for e in contacts(raw,coordinates,safe_count) if e["foot"] == ("left","right")[self.swing]]
        best = max(landings,key=lambda e:e["site_forward_unload_to_touchdown_mm"],default=None)
        if best is not None:
            best["inward_delta_mm"] = best.pop("site_forward_unload_to_touchdown_mm")
        center,velocity,feet_end,_ = self.measure.sample(w.data.qpos,w.data.qvel)
        widths = (sole[:,0]-sole[:,1]) @ self.leftward
        width = float((feet_end[0]-feet_end[1]) @ self.leftward)
        angle = np.rad2deg(np.arccos(np.clip(1.-2.*np.sum(raw["qpos"][:,4:6]**2,axis=1),-1.,1.)))
        tail_len = round(.30/PHYSICS_DT)
        quiet = len(sole) >= tail_len and raw["foot_force"][-tail_len:].min() > 25. and np.linalg.norm(velocity[:2]) < .08
        stance_slip = float(np.max(np.linalg.norm(sole[:,self.stance,:2]-self.soles[self.stance,:2],axis=1)))
        max_tilt = max(10., float(angle[0]) + 5.) if self.align_body else 10.
        accepted = bool(safe["pass"] and fault is None and quiet and best and width <= .19 and
                        best["inward_delta_mm"] >= 25. and angle.max() <= max_tilt and
                        angle[-tail_len:].max() <= 10. and stance_slip < .045)
        report = dict(parameters=params.tolist(),swing=("left","right")[self.swing],valid_preparation=accepted,
                      real_inward_landing=best,final_width_m=width,width_range_m=[float(widths.min()),float(widths.max())],
                      initial_width_m=float((self.soles[0]-self.soles[1])@self.leftward),final_dual_settled=bool(quiet),
                      final_speed_m_s=float(np.linalg.norm(velocity[:2])),stance_slip_m=stance_slip,
                      max_torso_tilt_deg=float(angle.max()),maximum_tail_tilt_deg=float(angle[-tail_len:].max()),
                      final_height_m=float(center[2]-self.floor),
                      safety=safe,fault=fault,end_s=w.data.time)
        return report,np.asarray(targets),raw


def init(swing,source,start_tick,align_body):
    global trial
    trial = Preparation(swing,source,start_tick,align_body)


def sample(params):
    return trial.run(params)[0]


def rank(case):
    contact = case["real_inward_landing"]
    advancement = 0. if contact is None else contact["inward_delta_mm"]
    return (case["valid_preparation"],bool(case["safety"]["pass"] and case["final_dual_settled"] and advancement>10.),
            case["safety"]["pass"],min(advancement,80.),-case["max_torso_tilt_deg"],-case["final_width_m"])


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--side",choices=("left","right"),default="left")
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--workers",type=int,choices=range(1,7),default=4)
    ap.add_argument("--source",type=Path,default=SOURCE)
    ap.add_argument("--start-tick",type=int,default=START_TICK)
    ap.add_argument("--align-body",action="store_true")
    args = ap.parse_args()
    side = int(args.side=="right")
    inputs = (side,args.source,args.start_tick,args.align_body)
    init(*inputs)
    rng = np.random.default_rng(11566+side)
    center = np.zeros(len(SCALES))
    spread = np.full(len(SCALES),.66)
    rows = []
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=inputs) as pool:
        for generation in range(5):
            proposals = np.clip(center + spread*rng.normal(size=(26,len(SCALES))),-1.4,1.4)
            proposals[0] = center
            rows.extend(pool.map(sample,proposals,chunksize=1))
            elite = sorted(rows,key=rank,reverse=True)[:6]
            params = np.array([e["parameters"] for e in elite])
            center = params.mean(0)
            spread = np.maximum(.15,.65*params.std(0)+.35*spread)
            write_json(args.out/"progress.json",{"trials":len(rows),"best":elite[0]})
            print(generation+1,len(rows),rank(elite[0]),flush=True)
    best, tail, expected = trial.run(np.asarray(max(rows,key=rank)["parameters"]))
    targets = np.vstack((trial.prefix,tail))
    trace, soles = replay(NativeWorld(),targets)
    raw = trace.arrays()
    parity = {k:bool(np.array_equal(raw[k][-len(expected[k]):],expected[k])) for k in
              ("qpos","qvel","foot_force","clearance","actuator_force")}
    if not all(parity.values()):
        raise RuntimeError("The narrow stance did not reproduce from its original action sequence")
    path = args.out/"native.npz"
    write_npz(path,**raw,sole_position=soles,targets=targets)
    write_json(args.out/"decision.json",{"scope":"The preparation check only, separate from walking qualification",
               "trials":len(rows),"qualified_preparations":sum(r["valid_preparation"] for r in rows),
               "best":best,"full_replay":parity,"source_sha256":digest(args.source),"start_tick":args.start_tick,
               "align_body":args.align_body,"selected_sha256":digest(path)})


if __name__ == "__main__":
    main()
