"""Independent native CPU R3 run replay with a 1.5 Hz deployment clock.

The default is 5 s stand, 60 s run, 4 s stop. A short --run-seconds is an
interface diagnostic only. Optional walk/run/walk switches preserve a shared
phase and real target history and blend six controls at each actor boundary.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
from pathlib import Path
import traceback
import numpy as np
from .plant import NativeWorld,POLICY_DT,digest,write_json,write_npz
from .policy import COMMAND_DIM,OBS_DIM
from .qualification import CMD,onnx_session
from .evaluate import flight_episodes,score_safety,score_stop,score_run
from .gait_landing_recovery import first_safety_fault
from .v02_method_eval import PoseTrace

RUN_HZ=1.5;WALK_HZ=1.2;BLEND_TICKS=6
CASES=('light_cold','light_hot','heavy_cold','heavy_hot')

class Runtime:
    def __init__(self,world,run_actor,walk_actor,initial_phase):
        self.world=world;self.run=onnx_session(run_actor,digest(run_actor));self.walk=onnx_session(walk_actor,digest(walk_actor)) if walk_actor else None
        for session in (self.run,self.walk):
            if session is not None:
                i=session.get_inputs()[0];o=session.get_outputs()[0]
                if len(i.shape)!=2 or i.shape[-1]!=OBS_DIM+2 or i.type!='tensor(float)' or o.shape[-1]!=18:
                    raise ValueError('Expected [N,266] float observation and [N,18] targets')
        self.phase=float(initial_phase);self.history=None;self.previous=np.zeros(18,np.float32)
        self.last_target=world.spec.neutral.copy();self.active=None;self.blend_from=None;self.blend_left=0
    def action(self,skill,command):
        if skill not in ('walk','run') or (skill=='walk' and self.walk is None):raise ValueError('Missing selected actor')
        s=self.world.spec;d=self.world.data;w,x,y,z=d.qpos[3:7].astype(np.float32)
        gravity=np.array([2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1],np.float32)
        frame=np.concatenate((gravity,d.qvel[3:6],d.qpos[s.qpos_adr]-s.neutral,d.qvel[s.qvel_adr],self.previous)).astype(np.float32)
        if self.history is None:self.history=np.tile(frame,(4,1))
        else:self.history[:-1]=self.history[1:].copy();self.history[-1]=frame
        obs=np.r_[self.history.ravel(),command,np.float32(np.sin(self.phase)),np.float32(np.cos(self.phase))].astype(np.float32)
        target=(self.run if skill=='run' else self.walk).run(['targets'],{'obs':obs[None]})[0][0]
        if target.shape!=(18,) or not np.isfinite(target).all():raise ValueError('Nonfinite or wrong actor target')
        if self.active is not None and self.active!=skill:
            self.blend_from=self.last_target.copy();self.blend_left=BLEND_TICKS
        self.active=skill;weight=1.
        if self.blend_left:
            u=1.-(self.blend_left-1)/BLEND_TICKS;weight=u*u*(3.-2.*u)
            target=self.blend_from+weight*(target-self.blend_from);self.blend_left-=1
        lo,hi=s.command_ranges.T
        if np.any(target<lo-1e-7) or np.any(target>hi+1e-7):raise ValueError('Actor output outside official command bounds')
        offset=target-s.neutral;self.previous=np.clip(offset/np.maximum(np.where(offset<0,s.neutral-lo,hi-s.neutral),1e-8),-1,1).astype(np.float32)
        self.last_target=np.asarray(target).copy()
        return target,float(weight),float(self.phase)
    def advance(self,skill):
        self.phase=(self.phase+2*np.pi*(WALK_HZ if skill=='walk' else RUN_HZ)*POLICY_DT)%(2*np.pi)


def yaw(q):
    w,x,y,z=np.asarray(q).T
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


def metrics(a,onset,duration,valid):
    t=a['time'][:valid];com=a['com'][:valid,:2];q=a['pre_qpos'][:valid,3:7]
    h=a['head_xmat'][:valid].reshape(-1,3,3)
    if len(t)<2 or t[-1]<onset:return {'reason':'no compliant run samples'}
    entry=int(np.argmin(abs(t-onset)));theta=float(yaw(q[entry]));direction=np.array([np.cos(theta),np.sin(theta)]);left=np.array([-direction[1],direction[0]])
    use=np.flatnonzero((t>=onset+2.-1e-9)&(t<=onset+duration+1e-9))
    active=np.flatnonzero((t>=onset-1e-9)&(t<onset+duration-1e-9));orient=np.unwrap(yaw(q[active]));delta=(orient-theta+np.pi)%(2*np.pi)-np.pi
    drift=(com[active]-com[entry])@left
    out={'heading_at_run_entry_rad':theta,'safe_samples_in_requested_2_to_end_window':len(use),
         'fixed_course_lateral_end_m':float(drift[-1]),'fixed_course_lateral_abs_max_m':float(np.max(abs(drift))),
         'heading_deviation_abs_max_deg':float(np.rad2deg(np.max(abs(delta)))),
         'heading_minimum_forward_alignment':float(np.cos(delta).min()),'heading_ever_reversed':bool(np.any(np.cos(delta)<0.))}
    if len(use)>1:
        dxy=np.diff(com[use],axis=0);dt=t[use[-1]]-t[use[0]]
        torso=np.column_stack((np.cos(yaw(q[use[:-1]])),np.sin(yaw(q[use[:-1]]))))
        head=h[use[:-1],:2,0];head=head/np.maximum(np.linalg.norm(head,axis=1,keepdims=True),1e-12)
        out.update(window_elapsed_s=float(dt),fixed_course_forward_m=float(dxy.sum(axis=0)@direction),
                   fixed_course_speed_m_s=float(dxy.sum(axis=0)@direction/dt),
                   torso_heading_aligned_speed_m_s=float(np.sum(dxy*torso)/dt),
                   head_heading_aligned_speed_m_s=float(np.sum(dxy*head)/dt))
    else:out['reason']='insufficient safe samples after run +2 s'
    return out


def attempt(case,run_actor,walk_actor,course,initial_phase,stand_s,run_s,stop_s,out):
    mass,temp=case.split('_');w=NativeWorld(mass,temp=='hot');runtime=Runtime(w,run_actor,walk_actor,initial_phase);trace=PoseTrace(w)
    cmds=[];targets=[];clocks=[];blend=[];skills=[];error=None;heading0=None
    def observer(world,before,record):trace(world,before,record)
    nstand=round(stand_s/POLICY_DT);nrun=round(run_s/POLICY_DT);nstop=round(stop_s/POLICY_DT)
    for tick in range(nstand+nrun+nstop):
        in_run=nstand<=tick<nstand+nrun;skill=('run' if in_run or walk_actor is None else 'walk')
        if tick==nstand:heading0=float(yaw(w.data.qpos[3:7]))
        cmd=np.zeros(COMMAND_DIM,np.float32);cmd[CMD['velocity'] if in_run else CMD['stand']]=1.
        if in_run:
            cmd[CMD['body_vx']]=.70
            if course=='hold':
                err=heading0-float(yaw(w.data.qpos[3:7]));cmd[CMD['body_yaw_rate']]=np.clip(np.arctan2(np.sin(err),np.cos(err)),-.12,.12)
        try:
            target,weight,phase=runtime.action(skill,cmd);w.step(target,observer=observer)
            targets.append(target.copy());cmds.append(cmd);clocks.append(phase);blend.append(weight);skills.append(1 if skill=='run' else 0);runtime.advance(skill)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}';break
    folder=out/f"{case}_{course}";folder.mkdir(parents=True,exist_ok=True)
    r={'case':case,'course_mode':course,'scope':'single native development run, not full reliability qualification',
       'run_actor_sha256':digest(run_actor),'walk_actor_sha256':digest(walk_actor) if walk_actor else None,
       'program_s':{'stand':stand_s,'run':run_s,'stop':stop_s},'speed_command_m_s':.70,
       'clock':{'initial_phase_rad':initial_phase,'run_hz':RUN_HZ,'walk_hz':WALK_HZ if walk_actor else None,
                'phase_continuous_at_switch':True,'phase_advances_while_idle':True,'blend_ticks':BLEND_TICKS if walk_actor else 0},
       'course_controller':{'enabled':course=='hold','yaw_rate_limit_rad_s':.12 if course=='hold' else 0.,'kp_per_s':1. if course=='hold' else 0.},
       'runtime_error':error,'target_count':len(targets),'requested_targets':nstand+nrun+nstop}
    if not trace.rows:
        write_json(folder/'report.json',r);return r
    a=trace.arrays();a['targets']=np.asarray(targets);a['commands']=np.asarray(cmds);a['phase_rad']=np.asarray(clocks);a['blend_weight']=np.asarray(blend);a['actor_skill']=np.asarray(skills)
    write_npz(folder/'trace.npz',**a);r['trace_sha256']=digest(folder/'trace.npz')
    fault=first_safety_fault(trace,w.spec);r['first_safety_fault']=fault;r['safety']=score_safety(trace,w.spec)
    q=a['pre_qpos'][:,3:7];upright=1.-2.*(q[:,1]**2+q[:,2]**2)
    fall=np.flatnonzero((upright<.65)|(a['com'][:,2]<.18))
    r['first_fall']=({'solved_time_s':float(a['time'][fall[0]]+.005),'upright_cos':float(upright[fall[0]]),
                     'com_height_m':float(a['com'][fall[0],2]),
                     'criterion':'V0.2 native fall criterion: upright <.65 or COM z <.18 m'} if len(fall) else None)
    failure_times=[e['solved_time_s'] for e in (fault,r['first_fall']) if e is not None]
    first_time=min(failure_times) if failure_times else None
    valid=len(a['time']) if first_time is None else int(np.searchsorted(a['time']+.005,first_time-1e-9,side='left'))
    r['safe_prefix_s']=valid*.005;r['recorded_s']=len(a['time'])*.005
    run_end=stand_s+run_s;run_completed=bool(a['time'][-1]>=run_end-.005-1e-8);safe_completed=run_completed and valid*.005>=run_end-1e-8 and error is None
    r['run_window_completed']=run_completed;r['run_window_completed_before_first_safety_fault']=safe_completed
    r['course_metrics_safe_prefix']=metrics(a,stand_s,run_s,valid)
    r['course_metrics_recorded_including_after_fault']=metrics(a,stand_s,run_s,len(a['time'])) if not safe_completed else None
    if run_s>=8. and valid*.005>=stand_s+8.-1e-8:
        subset={k:v[:valid] for k,v in a.items() if k not in ('targets','commands','phase_rad','blend_weight','actor_skill')}
        r['run_first_2_to_8s_flight_episodes']=flight_episodes(subset,stand_s+2,stand_s+8)
    else:r['run_first_2_to_8s_flight_episodes']=[]
    r['formal_60s_speed_and_flight']=score_run(a,speed=.70,min_duration=60.,onset=stand_s) if run_s>=60 and safe_completed else {'pass':False,'reason':'complete safe 60s run window required'}
    if r['formal_60s_speed_and_flight'].get('pass') and r['course_metrics_safe_prefix'].get('heading_ever_reversed'):
        r['formal_60s_speed_and_flight']['pass']=False
        r['formal_60s_speed_and_flight']['reason']='course heading reversed during running'
    r['stop']=score_stop(a,run_end) if stop_s>=4. and error is None else {'pass':False,'reason':'complete four-second stop required'}
    r['stop_eligible']=bool(valid*.005>=run_end+4.-1e-8 and r['stop'].get('pass'))
    r['full_program_complete']=bool(len(targets)==nstand+nrun+nstop and error is None)
    write_json(folder/'report.json',r)
    print(case,course,'complete',r['full_program_complete'],'safe_prefix_s',r['safe_prefix_s'],flush=True)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-actor',type=Path,required=True);p.add_argument('--walk-actor',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--course',choices=('free','hold','both'),default='free');p.add_argument('--phase',choices=('zero','pi'),default='zero')
    p.add_argument('--stand-seconds',type=float,default=5.);p.add_argument('--run-seconds',type=float,default=60.);p.add_argument('--stop-seconds',type=float,default=4.)
    a=p.parse_args()
    for n in (a.stand_seconds,a.run_seconds,a.stop_seconds):
        if not np.isfinite(n) or n<=0 or abs(n/POLICY_DT-round(n/POLICY_DT))>1e-8:p.error('durations must be positive multiples of 20ms')
    if a.stop_seconds<4.:p.error('stop must last at least 4s')
    a.out.mkdir(parents=True,exist_ok=True);courses=('free','hold') if a.course=='both' else (a.course,)
    rows=[]
    for case in a.cases:
        for course in courses:
            try:rows.append(attempt(case,a.run_actor,a.walk_actor,course,0. if a.phase=='zero' else np.pi,a.stand_seconds,a.run_seconds,a.stop_seconds,a.out))
            except Exception as exc:
                failure={'case':case,'course_mode':course,'runtime_error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(limit=8)}
                write_json(a.out/f'{case}_{course}'/'report.json',failure);rows.append(failure)
    write_json(a.out/'summary.json',{'scope':'independent native CPU, one start per corner; diagnostic, not full qualification',
               'run_actor_sha256':digest(a.run_actor),'walk_actor_sha256':digest(a.walk_actor) if a.walk_actor else None,'cases':rows})
if __name__=='__main__':main()
