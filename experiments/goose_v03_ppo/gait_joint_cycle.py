"""Jointly fit two advancing cycles through the official MuJoCo position drive."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_native_shape_mpc import Geometry, quintic
from .gait_periodic_optimization import measured_mirror, reflected
from .gait_retarget import Retarget, feet
from .gait_teacher_action import TeacherActionMap
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


SOURCE = OUTPUT / "gait_orbit_round3/low_sway_native/narrow149_ff/entry_01_preview"
OUT = OUTPUT / "gait_joint_cycle_20261202"
ENTRY = 14.18
READY_STAND = 13.90
FIRST_RIGHT_END = 14.52
START_MOVEMENT = 12.20
SIDES = ("left", "right")
STATE_SCALE = np.r_[[.05,.055,.035], [.22,.18,.17], [.075,.055,.035],
                    [.20,.21,.28], [.9,.9,.85]]
CHECKS = ("pre_qpos", "qpos", "qvel", "foot_force", "actuator_force", "clearance")


def index(time):
    return round(time / POLICY_DT)


class TransferGate:
    """Control transitions observe solved substeps; the final scorer rechecks these."""

    def __init__(self, side):
        self.side = side
        self.air = 0
        self.max_air = 0
        self.touchdown = None
        self.touchdown_lead = None
        self.load = 0
        self.advance = 0.
        self.ready_at = None
        self.first_foot = None

    def observe(self, row, sole, forward):
        side, other = self.side, 1 - self.side
        f = row["foot_force"]
        time_after = row["time"] + PHYSICS_DT
        if f[side] < .5 and f[other] > 10. and row["clearance"][side] > .005:
            if self.air == 0 and self.max_air < 4:
                self.first_foot = sole[side].copy()
            self.air += 1
            self.max_air = max(self.max_air, self.air)
        else:
            self.air = 0
        if self.max_air >= 4 and f[side] > 5. and self.first_foot is not None:
            lead = float((sole[side] - sole[other]) @ forward)
            advance = float((sole[side] - self.first_foot) @ forward)
            if self.touchdown is None:
                self.touchdown = time_after
                self.touchdown_lead = lead
                self.advance = advance
            # Once down, a brief rebound can still be stabilized at an ahead placement.
            supported = (f[side] > max(10.,f[other]) and self.touchdown_lead > .005 and self.advance > .005)
            self.load = self.load + 1 if supported else 0
            if self.load >= 4 and self.ready_at is None:
                self.ready_at = time_after
        else:
            self.load = 0


class JointCycle:
    def __init__(self, speed=.25, entry_s=ENTRY, align_phase=False, align_min_gap=0.):
        torch.set_num_threads(1)
        self.speed = speed
        self.entry_s = entry_s
        self.align_phase = align_phase
        self.align_min_gap = align_min_gap
        self.support = 0 if entry_s == ENTRY else 1
        self.order = (1-self.support,self.support)*2
        self.world = world = NativeWorld()
        self.map = TeacherActionMap(world.spec, speed=speed)
        self.trace_model = RawTrace(world)
        self.kinematics = Retarget(world, self.trace_model)
        self.geometry = Geometry(world)
        notes = json.loads((SOURCE / "decision.json").read_text())
        self.forward = np.r_[notes["fixed_heading_xy"],0.]
        self.lateral = np.array([-self.forward[1],self.forward[0],0.])
        self.axes = np.column_stack((self.forward,self.lateral,[0.,0.,1.]))
        self.flat = float(world.data.geom_xpos[self.trace_model.floor,2])
        self.level = Rotation.from_euler("z", np.arctan2(self.forward[1],self.forward[0])).as_matrix()
        self.source_path = SOURCE / "native.npz"
        with np.load(self.source_path, allow_pickle=False) as record:
            source = record["targets"].copy()
            expected = record["qpos"][:index(START_MOVEMENT)*SUBSTEPS].copy()
        self.original = source
        warm = index(START_MOVEMENT)
        trace,_ = replay(world, source[:warm])
        if not np.array_equal(trace.arrays()["qpos"],expected):
            raise RuntimeError("The natural standing prefix does not match the original native trace")
        sent = [act.copy() for act in source[:warm]]
        for requested in source[warm:index(entry_s)]:
            _, target, _ = self.map.project_reference(requested,sent[-1])
            world.step(target, trace)
            sent.append(target.copy())
        saved = trace.arrays()
        if not score_safety(trace,world.spec)["pass"] or saved["foot_force"][-8:,self.support].mean() <= 20.:
            raise RuntimeError("Mapped native entry does not have measured initial support")
        self.prefix = np.asarray(sent)
        self.entry = world.snapshot()
        self.origin = self.state(self.support)
        layout,_ = measured_mirror(world,self.trace_model)
        self.right = source[index(ENTRY)-1:index(FIRST_RIGHT_END)]
        self.left_sources = (source[index(READY_STAND)-1:index(ENTRY)],
                             np.array([reflected(layout,a) for a in self.right]))

    def state(self, support):
        p,v,sole,rot = self.geometry.sample(self.world.data.qpos,self.world.data.qvel)
        angles, rates = self.geometry.torso_motion(self.world.data.qvel,self.level)
        features = np.r_[(p-sole[support]) @ self.axes, v @ self.axes,
                         (sole[1-support]-sole[support]) @ self.axes, angles, rates]
        return p,v,sole,rot,features

    def control(self, parameters, initial, side, tick, duration, template, gate, catch_phase=False):
        elapsed = tick * POLICY_DT
        progress = np.clip((elapsed+POLICY_DT)/duration,0.,1.)
        k = progress*(len(template)-1)
        a = int(k)
        b = min(a+1,len(template)-1)
        target = ((1.-k+a)*template[a] + (k-a)*template[b]).copy()
        # Independent parameters on the two sides keep the mirrored source an initialization only.
        p0, v0, feet0, rotation0, _ = initial
        feedback, lead, width, lift, lateral, forward = parameters[:6]
        if feedback > 0.:
            start,stop = parameters[31:33] if catch_phase else (.10,.85)
            swing = np.clip((progress-start)/(stop-start),0.,1.)
            planned = feet0.copy()
            stance = 1-side
            if catch_phase:
                # Leave a real fore-aft support margin at the predicted point of contact.
                ahead = float((p0-feet0[stance])@self.forward)
                ahead += stop*duration*np.clip(v0@self.forward,.12,.43)+.047
                lead = np.clip(max(lead,ahead),.045,.21)
            landing = feet0[stance] + lead*self.forward + (1-2*side)*width*self.lateral
            landing[2] = self.flat
            planned[side] += quintic(swing)*(landing-planned[side])
            planned[side,2] += lift*np.sin(np.pi*swing)**2
            if gate.touchdown is not None and gate.touchdown_lead > .005 and gate.advance > .005:
                # The next support is already located by the true physics result.
                _,_,actual,_,_ = self.state(stance)
                planned[side,:2] = actual[side,:2]
                planned[side,2] = self.flat
            offset = feet0[stance] + (1-2*side)*lateral*self.lateral
            center = p0 + (self.speed+forward)*elapsed*self.forward
            center += quintic(progress)*((offset-p0) @ self.lateral)*self.lateral
            if catch_phase:
                center -= max(0.,float((center-landing)@self.forward)-.028)*self.forward
            center[2] = p0[2] + .45*quintic(progress)*(.294-p0[2])
            torso = self.level @ Rotation.from_euler("y",.02).as_matrix()
            weights = np.ones(2)
            weights[stance] = 1.5
            rotation = rotation0.copy()
            rotation[side] = self.level
            self.kinematics.update(self.world.data.qpos)
            d = self.kinematics.solve(planned,rotation,center,weights,torso)
            legs = self.kinematics.legs
            alternative = self.world.data.qpos[self.world.spec.qpos_adr[legs]] + d[6:]
            target[legs] += feedback*np.clip(alternative-target[legs],-.24,.24)
        # Smooth independently fitted takeoff/capture residuals, shared between cycles.
        br = np.asarray(parameters[6:30]).reshape(2,12)
        target[6:] += np.sin(np.pi*progress)*((1.-progress)*br[0]+progress*br[1])
        return target

    def catch_control(self, side, anchor, effort, previous, target_velocity, strength):
        """Use both actual footholds to settle the moving center and torso before the next swing."""
        p,vel,_,_,_ = self.state(side)
        _,_,sole,rotation,_ = anchor
        planted = sole.copy()
        planted[:,2] = self.flat
        p_target = p + self.forward*np.clip(.10*(target_velocity-vel@self.forward),-.045,.042)
        lateral_target = float((.64*sole[side]+.36*sole[1-side])@self.lateral)
        p_target += np.clip(lateral_target-p@self.lateral-.11*(vel@self.lateral),-.07,.07)*self.lateral
        p_target[2] = np.clip(p[2]+.4*(.294-p[2])-.10*vel[2],.245,.322)
        goal_rotations = np.array([Rotation.from_euler("z",Rotation.from_matrix(r).as_euler("xyz")[2]).as_matrix()
                                   for r in rotation])
        weights = np.ones(2)
        weights[side] = 1.45
        self.kinematics.update(self.world.data.qpos)
        shift = self.kinematics.solve(planted,goal_rotations,p_target,weights,self.level)
        legs = self.kinematics.legs
        joint = self.world.data.qpos[self.world.spec.qpos_adr[legs]]
        requested = joint + np.clip(.82*shift[6:]+effort,-.15,.15)
        targets = previous.astype(np.float64,copy=True)
        targets[legs] += strength*(requested-targets[legs])
        return targets

    def run(self, parameters, timing, left_seed, full=False, raw_reference=False):
        world = self.world
        world.restore(self.entry)
        trace = RawTrace(world)
        previous = self.prefix[-1].copy()
        phases, targets, commands, positions = [], [], [], []
        closures, projections = [], []
        boundary = {self.support:self.origin[-1]} if self.entry_s==ENTRY else {}
        fault = None
        gate = None

        def observe(w,before,record):
            trace(w,before,record)
            row = trace.rows[-1]
            sole = feet(trace.scratch,trace.sites)[0]
            positions.append(sole)
            if gate is not None:
                gate.observe(row,sole,self.forward)

        if raw_reference:
            for prior in self.original[index(self.entry_s):]:
                raw,target,error = self.map.project_reference(prior,previous)
                targets.append(target.copy())
                commands.append(raw.copy())
                projections.append(float(np.max(np.abs(error))))
                world.step(target,observe)
                previous = target
        else:
            for number, side in enumerate((*self.order,self.order[0])):
                witness = number == len(self.order)
                duration = parameters[side,0]
                p = parameters[side,1:]
                template = self.right if side==1 else self.left_sources[left_seed]
                origin = self.state(1-side)
                gate = TransferGate(side)
                physical_start = float(world.data.time)
                ticks = round(duration/POLICY_DT)
                upper = 8 if witness else ticks if timing == "fixed" else ticks + 12
                capture_origin = None
                capture_effort = None
                catch_ticks = 0
                steady = False
                phase_offset = np.zeros(18)
                initial_projection = 0.
                initial_saturated = 0
                for t in range(upper):
                    if timing == "capture" and gate.ready_at is not None and not witness:
                        if capture_origin is None:
                            capture_origin = self.state(side)
                            q = self.world.data.qpos[self.world.spec.qpos_adr[6:]]
                            capture_effort = np.clip(previous[6:]-q,-.09,.09)
                        ref = self.catch_control(side,capture_origin,capture_effort,previous,self.speed,p[30])
                        catch_ticks += 1
                    else:
                        ref = self.control(p,origin,side,t,duration,template,gate,timing=="capture")
                        if t == 0:
                            initial_projection = float(np.abs(ref-previous).max())
                            if self.align_phase and initial_projection>=self.align_min_gap:
                                phase_offset = previous-ref
                        if self.align_phase:
                            ref = ref + (1.-quintic((t+1)*POLICY_DT/.14))*phase_offset
                    raw,target,error = self.map.project_reference(ref,previous)
                    if t < 5:
                        initial_saturated += int(np.count_nonzero(np.abs(raw[6:])>=.999))
                    projections.append(float(np.max(np.abs(error))))
                    targets.append(target.copy())
                    commands.append(raw.copy())
                    world.step(target,observe)
                    previous = target
                    recent = RawTrace.__new__(RawTrace)
                    recent.rows = trace.rows[-SUBSTEPS:]
                    fault = first_safety_fault(recent,world.spec)
                    if capture_origin is not None:
                        _,v,_,_,features = self.state(side)
                        steady = bool(np.linalg.norm(features[-3:])<1.5 and abs(v[2])<.15
                                      and abs(v@self.lateral)<.22 and .10<v@self.forward<.46
                                      and sum(row["foot_force"][side]>10. for row in recent.rows)>=3)
                    if (fault or (not witness and timing == 'event' and t >= 5 and gate.ready_at is not None)
                            or (catch_ticks>=3 and steady)):
                        break
                if witness:
                    break
                after = self.state(side)
                phases.append(dict(foot=SIDES[side],start_s=physical_start,end_s=float(world.data.time),
                                   clear_s=gate.max_air*PHYSICS_DT,touchdown_s=gate.touchdown,
                                   advance_m=gate.advance,lead_m=gate.touchdown_lead,transfer_s=gate.ready_at,
                                   catch_ticks=catch_ticks,controlled_outgoing_state=steady,
                                   saturation_count_first_100ms=initial_saturated,
                                   initial_template_gap_rad=initial_projection,
                                   terminal_state=after[-1].tolist()))
                if gate.ready_at is not None:
                    if side in boundary:
                        delta = (after[-1]-boundary[side])/STATE_SCALE
                        closures.append(float(np.sqrt(np.mean(delta**2))))
                    boundary[side] = after[-1]
                if fault or (timing!='fixed' and gate.ready_at is None) or (timing=='capture' and not steady):
                    break

        raw = trace.arrays()
        soles = np.asarray(positions)
        safety = score_safety(trace,world.spec)
        elapsed = float(world.data.time-self.entry_s)
        if fault is not None:
            cutoff = fault["solved_time_s"]-PHYSICS_DT
        else:
            cutoff = float(world.data.time)
        from .gait_cycle_metrics import landing_events

        events = landing_events(raw,soles,self.forward[:2],self.entry_s,cutoff)
        ordered = []
        for e in events:
            if not e["qualified"]:
                continue
            if len(ordered)==len(self.order) or e["foot"]!=SIDES[self.order[len(ordered)]]:
                break
            ordered.append(e)
        center,speed,_,_,_ = self.state(0)
        displacement = center-self.origin[0]
        tilt = np.rad2deg(np.arccos(np.clip(1.-2.*np.square(raw["qpos"][:,4:6]).sum(1),-1.,1.)))
        yaw = Rotation.from_quat(raw["qpos"][:,[4,5,6,3]]).as_euler("xyz",degrees=True)[:,2]
        yaw_range = float(np.ptp(np.unwrap(np.deg2rad(yaw)))*180./np.pi)
        lateral_span = float(np.ptp(raw["com"]@self.lateral))
        compatible = (len(ordered)==4 and safety["pass"] and displacement@self.forward>.16*elapsed
                      and tilt.max()<18. and yaw_range<35. and lateral_span<.085)
        result = dict(timing=timing,left_seed=left_seed,phase_aligned=self.align_phase,
                      align_min_gap_rad=self.align_min_gap,elapsed_s=elapsed,
                      command_projection_max_rad=max(projections),safety=safety,first_fault=fault,
                      foot_events=events,ordered_forward_transfers=len(ordered),ordered_transfer_events=ordered,
                      forward_m=float(displacement@self.forward),lateral_m=float(displacement@self.lateral),
                      end_forward_m_s=float(speed@self.forward),peak_tilt_deg=float(tilt.max()),
                      yaw_peak_to_peak_deg=yaw_range,lateral_peak_to_peak_m=lateral_span,
                      repeat_state_rms=closures,phases=phases,two_cycle_development_pass=bool(compatible))
        if full:
            result["raw_arrays"] = raw
            result["targets"] = np.asarray(targets)
            result["network_raw_actions"] = np.asarray(commands)
        return result


def center_parameters():
    row = np.r_[[.34,.28,.085,.178,.030,.048,0.], np.zeros(24), .48,.10,.85]
    return np.stack((row,row.copy()))


def parameter_window():
    center = center_parameters()
    lo = np.r_[[.24,0.,.045,.129,.016,.018,-.13],np.full(24,-.105),.18,.025,.62]
    hi = np.r_[[.52,.68,.158,.232,.052,.110,.15],np.full(24,.105),.85,.32,.95]
    scale = np.r_[[.050,.18,.033,.029,.013,.026,.075],np.full(24,.041),.18,.075,.09]
    return center,lo,hi,scale


def rank(row):
    # A full transferred foot is the primary outcome. Foot clearance alone cannot win.
    phases = row["phases"]
    partial = sum(min(.020,p["clear_s"]) for p in phases)
    placement = sum(max(-.06,min(.12,p["lead_m"] or 0.)) for p in phases)
    closure = sum(min(4.,value) for value in row["repeat_state_rms"])
    return (row["two_cycle_development_pass"],row["ordered_forward_transfers"],row["safety"]["pass"],
            sum(p["controlled_outgoing_state"] for p in phases),
            partial + .5*placement + .35*row["forward_m"] -.006*row["peak_tilt_deg"]
            -.22*row["lateral_peak_to_peak_m"] -.035*closure -.0025*row["yaw_peak_to_peak_deg"])


def initialize(speed,entry_s,align_phase,align_min_gap):
    global worker
    worker = JointCycle(speed,entry_s,align_phase,align_min_gap)


def evaluate(job):
    p,timing,seed = job
    return (p,timing,seed,worker.run(p,timing,seed))


def archive(cycle, winner, path):
    p,timing,seed,_ = winner
    result = cycle.run(p,timing,seed,full=True)
    targets = np.vstack((cycle.prefix,result.pop("targets")))
    selected = result.pop("raw_arrays")
    raw = result.pop("network_raw_actions")
    w = NativeWorld()
    trace, sole = replay(w,targets)
    arrays = trace.arrays()
    exact = {key:bool(np.array_equal(arrays[key][-len(selected[key]):],selected[key])) for key in CHECKS}
    if not all(exact.values()):
        raise RuntimeError(f"Cold native replay differs: {exact}")
    write_npz(path,**arrays,targets=targets,sole_position=sole,network_raw_actions=raw,
              mapped_action_start_tick=len(cycle.prefix),heading_xy=cycle.forward[:2])
    result.update(native_path=str(path),native_sha256=digest(path),cold_replay_bitwise=exact)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--speed",type=float,default=.25)
    parser.add_argument("--workers",type=int,choices=range(1,7),default=4)
    parser.add_argument("--generations",type=int,choices=range(0,10),default=6)
    parser.add_argument("--samples",type=int,choices=range(12,65),default=24)
    parser.add_argument("--timing",choices=("fixed","event","capture"),default="fixed")
    parser.add_argument("--initial",type=Path,help="A measured pair fit to use as the numerical initialization")
    parser.add_argument("--entry",choices=("moving","standing"),default="moving")
    parser.add_argument("--align-phase",action="store_true",help="Hold target continuity at each measured contact transition")
    parser.add_argument("--align-min-gap",type=float,default=0.,help="Only align reference switches above this radian gap")
    args = parser.parse_args()
    if not np.isfinite(args.align_min_gap) or args.align_min_gap<0.:
        parser.error("The alignment gap must be finite and nonnegative")
    entry_s = ENTRY if args.entry=="moving" else READY_STAND
    cycle = JointCycle(args.speed,entry_s,args.align_phase,args.align_min_gap)
    rng = np.random.default_rng(60014)
    design,lo,hi,spread = parameter_window()
    baseline = cycle.run(design,args.timing,0,raw_reference=True)
    nominal = design.copy()
    nominal[:,1] = 0.
    results = [(nominal,args.timing,seed,cycle.run(nominal,args.timing,seed)) for seed in (0,1)]
    report = dict(scope="Two native cycles from a mapped, uninterrupted standing-to-moving prefix",
                  source_sha256=digest(cycle.source_path), entry_s=entry_s, requested_speed_m_s=args.speed,
                  baseline=baseline, timing=args.timing, first_reference_trials=[row[-1] for row in results],
                  run_command_slew_rad=cycle.map.mapping.delta_limit.tolist(), history=[])
    write_json(args.out/"decision.json",report)
    start = perf_counter()
    mean = design
    if args.initial:
        saved = json.loads(args.initial.read_text())
        fit = np.asarray(saved["selected_parameters"],dtype=float)
        if fit.ndim==2 and fit.shape[0]==2 and 31<=fit.shape[1]<design.shape[1]:
            fit = np.column_stack((fit,design[:,fit.shape[1]:]))
        if fit.shape != design.shape or not np.isfinite(fit).all():
            raise ValueError("Unexpected prepared pair parameter dimensions")
        mean = np.clip(fit,lo,hi)
        trial_start = len(results)
        for seed in (0,1):
            results.append((mean,args.timing,seed,cycle.run(mean,args.timing,seed)))
        report["prepared_trials"] = [row[-1] for row in results[trial_start:]]
    with ProcessPoolExecutor(args.workers,initializer=initialize,
                             initargs=(args.speed,entry_s,args.align_phase,args.align_min_gap)) as pool:
        for gen in range(args.generations):
            candidates = np.clip(mean + rng.normal(size=(args.samples,*mean.shape))*spread,lo,hi)
            candidates[0] = mean
            jobs = [(row,args.timing,i%2) for i,row in enumerate(candidates)]
            results.extend(pool.map(evaluate,jobs,chunksize=1))
            elite = sorted(results,key=lambda row:rank(row[-1]),reverse=True)[:6]
            best = elite[0][-1]
            batch = np.asarray([r[0] for r in elite])
            mean = batch.mean(0)
            spread = np.maximum(.40*parameter_window()[-1],.66*batch.std(0)+.34*spread)
            report["history"].append(dict(generation=gen+1,attempts=len(results),rank=list(rank(best)),best=best))
            write_json(args.out/"decision.json",report)
            print(gen+1,len(results),rank(best),best["first_fault"],flush=True)
            if best["two_cycle_development_pass"]:
                break
    winner = max(results,key=lambda row:rank(row[-1]))
    report.update(selected=archive(cycle,winner,args.out/"selected_native.npz"),
                  selected_parameters=winner[0].tolist(),wall_seconds=perf_counter()-start,
                  complete_turn_attempts=len(results))
    write_json(args.out/"decision.json",report)


if __name__ == "__main__":
    main()
