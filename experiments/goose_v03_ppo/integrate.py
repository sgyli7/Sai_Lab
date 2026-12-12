"""Run an exported ONNX student against the raw CPU world at 50 Hz."""
from __future__ import annotations
import numpy as np
import torch
from .policy import ActionMap, COMMAND_DIM, student_frame, observation
from .scheduler import Scheduler
from .evaluate import RawTrace


class ReplayFailure(RuntimeError):
    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


def replay(world, onnx_path, duration_s, command_fn, observer=None, evidence=None):
    import onnxruntime as ort
    session=ort.InferenceSession(str(onnx_path),providers=['CPUExecutionProvider'])
    s=world.spec
    amap=ActionMap(torch.as_tensor(s.command_ranges[:,0],dtype=torch.float32),
                   torch.as_tensor(s.neutral,dtype=torch.float32),
                   torch.as_tensor(s.command_ranges[:,1],dtype=torch.float32))
    qa=torch.as_tensor(s.qpos_adr,dtype=torch.long)
    va=torch.as_tensor(s.qvel_adr,dtype=torch.long)
    neutral=torch.as_tensor(s.neutral,dtype=torch.float32)
    previous=torch.zeros((1,18)); history=None; targets=np.asarray(s.neutral).copy()
    scheduler=Scheduler(); trace=RawTrace(world) if observer is None else observer
    steps=round(duration_s/scheduler.command_dt)
    if abs(steps*scheduler.command_dt-duration_s)>1e-9: raise ValueError('duration must align with physics clock')
    for _ in range(steps):
        if scheduler.command_due:
            q=torch.as_tensor(world.data.qpos.copy(),dtype=torch.float32)[None]
            v=torch.as_tensor(world.data.qvel.copy(),dtype=torch.float32)[None]
            frame=student_frame(q,v,previous,qa,va,neutral)
            history=frame[:,None,:].repeat(1,4,1) if history is None else torch.cat((history[:,1:],frame[:,None,:]),1)
            cmd=np.asarray(command_fn(scheduler.time,world),dtype=np.float32)
            if cmd.shape!=(COMMAND_DIM,): raise ValueError('command vector has incorrect shape')
            obs=observation(history,torch.from_numpy(cmd)[None]).numpy()
            targets=np.asarray(session.run(['targets'],{'obs':obs})[0][0],dtype=float)
            if targets.shape!=(18,) or not np.isfinite(targets).all(): raise ValueError('invalid policy targets')
            previous=amap.encode(torch.as_tensor(targets,dtype=torch.float32))[None]
        try:
            def observe(w, before, record):
                trace(w,before,record)
                if evidence is not None: evidence(w,before,record)
            world.step(targets,observer=observe)
        except Exception as error:
            raise ReplayFailure(f'{type(error).__name__}: {error}', trace) from error
        scheduler.tick += scheduler.period
    return trace


def main():
    import argparse
    from pathlib import Path
    import mujoco
    from .plant import NativeWorld, write_json, write_npz, digest
    from .policy import COMMAND_NAMES
    from .evaluate import diagnostics, score_run, score_safety, score_stop, score_tracking
    from .qualification import tracking as score_walk
    from .teacher import FoldEvidence, commands as fold_commands
    parser=argparse.ArgumentParser(description='Independent raw CPU student rollout and diagnostics')
    parser.add_argument('actor',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['stand','squat','walk','run'],required=True)
    parser.add_argument('--mass',choices=['light','heavy'],default='light')
    parser.add_argument('--scene',default='flat',help='flat or pinned terrain scene ID')
    parser.add_argument('--hot',action='store_true')
    parser.add_argument('--duration',type=float,default=11.)
    parser.add_argument('--speed',type=float,default=None)
    parser.add_argument('--stop-at',type=float,default=None)
    parser.add_argument('--squat-ramp',action='store_true',help='Use the public quiet squat depth ramp')
    args=parser.parse_args()
    if args.duration <= 0 or (args.stop_at is not None and not 0<=args.stop_at<args.duration):
        parser.error('invalid duration or stop time')
    if args.squat_ramp and args.mode!='squat':
        parser.error('--squat-ramp requires --mode squat')
    if args.squat_ramp:
        from .squat_depth_probe import settled_ramp_commands
    from .terrain import load_terrain_model, surface_geom_ids, terrain_identity
    if args.scene != 'flat' and args.mode not in ('walk','run'):
        parser.error('terrain scenes currently support walk and run diagnostics only')
    model=load_terrain_model(args.mass,args.scene)
    world=NativeWorld(args.mass,args.hot,model=model)
    if args.scene != 'flat':
        from .gait_rhythm import terrain_starts

        initial=world.spec.stand.copy()
        initial[:3]+=terrain_starts([(args.mass,args.hot,args.scene)])[0]
        world.reset(qpos=initial)
    scene=terrain_identity(args.mass,args.scene,model)
    speed=args.speed if args.speed is not None else {'stand':0.,'squat':0.,'walk':.10,'run':.70}[args.mode]
    def command(t,w):
        if args.mode=='squat':
            profile = settled_ramp_commands if args.squat_ramp else fold_commands
            return profile(np.asarray([t-.8]))[0]
        result=np.zeros(len(COMMAND_NAMES),np.float32)
        active=args.mode if args.mode in ('stand','squat') else 'velocity'
        if args.stop_at is not None and t>=args.stop_at: active='stand'
        result[COMMAND_NAMES.index(active)]=1.
        if active=='velocity': result[COMMAND_NAMES.index('body_vx')]=speed
        if active=='squat' and 'crouch_depth' in COMMAND_NAMES: result[COMMAND_NAMES.index('crouch_depth')]=.195
        return result
    failure=None
    fold=FoldEvidence(world) if args.mode=='squat' else None
    foot_sites=[model.site(f'{side}_foot_center').id for side in ('left','right')]
    foot_bodies={model.body(f'{side}_ankle_roll').id for side in ('left','right')}
    rough_surfaces=surface_geom_ids(model)-{model.geom('ground').id}
    force=np.zeros(6)
    soles,rough_support=[],[]

    def evidence(w,before,record):
        if fold is not None:
            fold(w,before,record)
        if args.mode=='walk':
            soles.append(w.data.site_xpos[foot_sites].copy())
        if rough_surfaces:
            loaded=False
            for i,contact in enumerate(w.data.contact):
                first,second=map(int,contact.geom)
                if ((first in rough_surfaces and model.geom_bodyid[second] in foot_bodies)
                        or (second in rough_surfaces and model.geom_bodyid[first] in foot_bodies)):
                    mujoco.mj_contactForce(model,w.data,i,force)
                    loaded |= force[0]>1.
            rough_support.append(bool(loaded))

    try:
        trace=replay(world,args.actor,args.duration,command,evidence=evidence)
    except ReplayFailure as error:
        trace=error.trace
        failure=str(error)
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    if not trace.rows:
        write_json(output/'report.json',{'pass':False,'error':failure,'sample_count':0,
                                       'actor_sha256':digest(args.actor)})
        raise SystemExit(f'Rollout failed before first sample: {failure}')
    arrays=trace.arrays()
    if fold is not None: arrays['fold_evidence']=np.asarray(fold.rows)
    if soles: arrays['sole_position']=np.asarray(soles)
    if rough_support: arrays['rough_supported']=np.asarray(rough_support)
    output.mkdir(parents=True,exist_ok=True)
    write_npz(output/'trace.npz',**arrays)
    result={'actor_sha256':digest(args.actor),'mode':args.mode,'mass':args.mass,'hot':args.hot,'scene':scene,
            'requested_duration_s':args.duration,'requested_speed_m_s':speed,
            'command_period_s':.02,'physics_period_s':.005,'sample_count':len(trace.rows),
            'diagnostics':diagnostics(trace),'safety':score_safety(trace,world.spec),
            'qualification':'diagnostic single attempt; complete held-out matrix required',
            'rollout_error':failure}
    if args.mode=='run': result['run']=score_run(trace,speed=speed)
    if args.mode=='walk':
        motion_time=args.stop_at if args.stop_at is not None else args.duration
        walk=score_walk(arrays,0.,motion_time,(speed,0.,0.))
        if 'steady_command_frame_xy_m_s' in walk:
            walk['actual_velocity_m_s']=walk['steady_command_frame_xy_m_s']
        result['walk']=walk
    if args.mode=='stand':
        q=arrays['qpos'][0,3:7]; yaw=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
        interval=arrays if args.stop_at is None else {k:v[arrays['time']<=args.stop_at] for k,v in arrays.items()}
        result[args.mode]=score_tracking(interval, speed*np.array([np.cos(yaw),np.sin(yaw)]))
    if rough_surfaces:
        motion_time=args.stop_at if args.stop_at is not None else args.duration
        loaded=int(np.count_nonzero(arrays['rough_supported'] & (arrays['time']<motion_time)))
        result['rough_supported_physics_steps_during_motion']=loaded
        result[args.mode]['pass'] &= loaded>0
    if args.mode=='squat':
        result['requested_depth_profile']='ramp' if args.squat_ramp else 'binary'
        if len(fold.rows)>=2200:
            _, result['squat']=fold.summarize(np.array([-.8]),len(fold.rows))
            rows=np.asarray(fold.rows); times=-.8+np.arange(len(rows))*.005
            ids=np.flatnonzero((times>=4.6-1e-9)&(times<6.6-1e-9))
            yaw=np.rad2deg(rows[ids,11]); hi=np.flatnonzero(yaw>=14.5); lo=np.flatnonzero(yaw<=-14.5)
            ordered=bool(len(hi) and len(lo) and hi[0]<lo[-1])
            result['squat']['ordered_positive_then_negative_yaw']=ordered
            result['squat']['pass'] &= ordered
        else: result['squat']={'pass':False,'reason':'incomplete squat and rise program'}
    if args.stop_at is not None: result['stop']=score_stop(trace,args.stop_at)
    write_json(output/'report.json',result)
    print('Report:',output/'report.json',flush=True)
    print('Trace:',output/'trace.npz',flush=True)

if __name__=='__main__':
    main()
