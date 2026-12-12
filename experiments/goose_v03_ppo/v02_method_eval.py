"""Independent R3 CPU replay of a 266-input software-clock actor.

The clock is a deployment input, not privileged contact feedback.  Results are
single-start development diagnostics, not a full locomotion qualification.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[_key]='1'
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from .plant import POLICY_DT,digest,write_json
from .policy import OBS_DIM
from .qualification import onnx_session
from .evaluate import RawTrace
from .gait_cycle_metrics import landing_events
from . import direct_locomotion_eval as direct
from . import direct_start_eval as bank

FREQUENCY_HZ=1.2
CLOCK_DELTA=2*np.pi*FREQUENCY_HZ*POLICY_DT

class ClockActor:
    initial_phase=0.
    def __init__(self,world,path,sha):
        self.world=world;self.session=onnx_session(path,sha);self.prev=np.zeros(18,np.float32)
        self.history=None;self.start_steps=world.steps;self.phase0=float(self.initial_phase)
    def __call__(self,cmd):
        d=self.world.data;s=self.world.spec;steps=self.world.steps-self.start_steps
        if steps<0 or steps%4:raise ValueError('Clock requires completed 20ms physical steps')
        w,x,y,z=d.qpos[3:7].astype(np.float32)
        gravity=np.array([2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1],np.float32)
        frame=np.concatenate((gravity,d.qvel[3:6],d.qpos[s.qpos_adr]-s.neutral,
                              d.qvel[s.qvel_adr],self.prev)).astype(np.float32)
        if self.history is None:self.history=np.tile(frame,(4,1))
        else:self.history[:-1]=self.history[1:].copy();self.history[-1]=frame
        phi=(self.phase0+(steps//4)*CLOCK_DELTA)%(2*np.pi)
        obs=np.r_[self.history.ravel(),cmd,np.float32(np.sin(phi)),np.float32(np.cos(phi))].astype(np.float32)
        if obs.shape!=(OBS_DIM+2,):raise ValueError('Invalid 266-value actor input')
        targets,=self.session.run(['targets'],{'obs':obs[None]})
        if targets.shape!=(1,18) or not np.isfinite(targets).all():raise ValueError('Invalid absolute-radian targets')
        targets=targets[0];lo,hi=s.command_ranges.astype(np.float32).T;neutral=s.neutral.astype(np.float32)
        offset=targets-neutral;self.prev=np.clip(offset/np.maximum(np.where(offset<0,neutral-lo,hi-neutral),1e-8),-1,1)
        return targets

class PoseTrace(RawTrace):
    def __init__(self,world):
        super().__init__(world);self.head=world.model.body('head_roll').id
    def __call__(self,world,before,record):
        super().__call__(world,before,record)
        self.rows[-1]['head_xmat']=world.data.xmat[self.head].copy()
        self.rows[-1]['torso_xmat']=world.data.xmat[self.torso].copy()


def pose_summary(path,valid):
    with np.load(path,allow_pickle=False) as src:
        head=src['head_xmat'][:valid].reshape(-1,3,3);torso=src['torso_xmat'][:valid].reshape(-1,3,3)
    if not len(head):return None
    def metrics(m):
        yaw=np.unwrap(np.arctan2(m[:,1,0],m[:,0,0]));roll=np.arctan2(m[:,2,1],m[:,2,2])
        return yaw,roll
    hy,hr=metrics(head);ty,tr=metrics(torso);wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi
    return {'head_yaw_change_peak_deg':float(np.rad2deg(np.max(abs(wrap(hy-hy[0]))))),
            'torso_yaw_change_peak_deg':float(np.rad2deg(np.max(abs(wrap(ty-ty[0]))))),
            'head_vs_torso_yaw_peak_deg':float(np.rad2deg(np.max(abs(wrap(hy-ty))))),
            'head_roll_absolute_peak_deg':float(np.rad2deg(np.max(abs(hr)))),
            'torso_roll_absolute_peak_deg':float(np.rad2deg(np.max(abs(tr))))}


def add_stand_details(result,folder,seconds):
    file=folder/'trace.npz'
    if not file.exists():return result
    with np.load(file,allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in ('time','com','pre_qpos','sole_position','foot_force','clearance','forbidden_force','self_penetration')};t=arrays['time'];com=arrays['com'];q=arrays['pre_qpos'];length=len(t)
    fault=result.get('first_safety_fault')
    valid=length if fault is None else int(np.searchsorted(t+.005,fault['solved_time_s']-1e-9,side='left'))
    valid_motion=min(valid,int(round(seconds/.005)))
    result['safe_prefix_samples']=valid;result['pose_metrics_safe_prefix']=pose_summary(file,valid)
    if valid_motion>1:
        yaw=np.arctan2(2*(q[0,3]*q[0,6]+q[0,4]*q[0,5]),1-2*(q[0,5]**2+q[0,6]**2));left=np.array([-np.sin(yaw),np.cos(yaw)])
        result['safe_prefix_com_lateral_displacement_m']=float((com[valid_motion-1,:2]-com[0,:2])@left)
    else:result['safe_prefix_com_lateral_displacement_m']=None
    events=[]
    if valid_motion>1:
        part={k:v[:valid_motion] for k,v in arrays.items()};heading=np.array([np.cos(yaw),np.sin(yaw)])
        for direction,vector in (('forward',heading),('backward',-heading)):
            for event in landing_events(part,part['sole_position'],vector,float(t[0]),float(t[valid_motion-1]+.005)):
                if event['qualified']:
                    event['direction']=direction;events.append(event)
        events.sort(key=lambda e:e['touchdown_index'])
    forward=[e for e in events if e['direction']=='forward']
    result['safe_prefix_forward_by_foot']={foot:sum(e['foot']==foot for e in forward) for foot in ('left','right')}
    result['safe_prefix_forward_alternating_pairs']=sum(events[i]['direction']=='forward' and events[i-1]['direction']=='forward' and events[i]['foot']!=events[i-1]['foot'] for i in range(1,len(events)))
    result['safe_prefix_qualified_directional_events']=events
    return result


def add_bank_details(result,folder):
    file=folder/'trace.npz'
    if file.exists():result['pose_metrics_safe_prefix']=pose_summary(file,result.get('safe_prefix_samples',0))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',choices=('stand','bank','both'),default='stand')
    p.add_argument('--seconds',type=float,default=6.);p.add_argument('--stop',type=float,default=4.)
    p.add_argument('--speed',type=float,default=.2);p.add_argument('--phase',choices=('zero','pi'),default='zero')
    p.add_argument('--cases',nargs='+',choices=direct.CASES,default=list(direct.CASES))
    p.add_argument('--scenes',nargs='+',default=list(direct.SCENES));args=p.parse_args()
    if args.seconds<=2 or args.stop<4 or abs(args.seconds/POLICY_DT-round(args.seconds/POLICY_DT))>1e-8 or abs(args.stop/POLICY_DT-round(args.stop/POLICY_DT))>1e-8:p.error('seconds >2 and stop >=4 must align to 20 ms')
    if args.start in ('bank','both') and args.speed!=.2:p.error('existing bank evaluation is fixed at 0.2 m/s')
    args.out.mkdir(parents=True,exist_ok=True);sha=digest(args.actor);ClockActor.initial_phase=0. if args.phase=='zero' else np.pi
    direct.Actor=ClockActor;direct.RawTrace=PoseTrace;direct.OBS_DIM=OBS_DIM+2
    bank.Actor=ClockActor;bank.RawTrace=PoseTrace;bank.OBS_DIM=OBS_DIM+2
    clock={'frequency_hz':FREQUENCY_HZ,'initial_phase_rad':float(ClockActor.initial_phase),
           'initial_sin_cos':[float(np.sin(ClockActor.initial_phase)),float(np.cos(ClockActor.initial_phase))],
           'period_s':POLICY_DT,'rule':'infer then execute 20 ms, then advance; advances while idle; bank phase reset independently'}
    results=[]
    if args.start in ('stand','both'):
      for case,scene in product(args.cases,args.scenes):
        folder=args.out/f'stand_{case}__{scene}'
        result=direct.safe_attempt((args.actor,sha,folder,case,scene,args.speed,args.seconds,args.stop))
        result['clock']=clock;add_stand_details(result,folder,args.seconds);write_json(folder/'report.json',result);results.append(result)
    if args.start in ('bank','both'):
      receipt=json.loads(bank.DEFAULT_RECEIPT.read_text())
      if digest(bank.DEFAULT_STATES)!=receipt['sha256'] or digest(bank.DEFAULT_SOURCE)!=receipt['source_report_sha256']:
          raise ValueError('Bank/source hash mismatch')
      with np.load(bank.DEFAULT_STATES,allow_pickle=False) as z:
          states={k:z[k].copy() for k in z.files};records=json.loads(str(z['records_json']))
      source=json.loads(bank.DEFAULT_SOURCE.read_text())['cases']
      for i in range(len(records)):
        r=records[i];case=f"{r['mass']}_{'hot' if r['hot'] else 'cold'}"
        if case not in args.cases:continue
        result=bank.one(i,states,records,source,args.actor,sha,args.seconds,args.out/'bank')
        folder=args.out/'bank'/f"{i:02d}_{r['mass']}_{'hot' if r['hot'] else 'cold'}_step{r['native_step']}"
        result['clock']=clock;add_bank_details(result,folder);write_json(folder/'report.json',result);results.append(result)
    write_json(args.out/'summary.json',{'scope':'266-input native CPU development diagnostics; not full qualification',
                  'actor_sha256':sha,'clock':clock,'cases':results})
    print('report',args.out/'summary.json',flush=True)
if __name__=='__main__':main()
