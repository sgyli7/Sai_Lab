"""CPU-only replay of saved real native dynamic starts using a direct ONNX actor.

Saved source right-foot landings are provenance, not newly earned steps. The
actor receives only its saved history, previous target, and fixed command.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import json
from pathlib import Path
import traceback
import numpy as np
from .plant import NativeWorld, POLICY_DT, digest, write_json, write_npz
from .qualification import Actor, CMD
from .policy import COMMAND_DIM, OBS_DIM
from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault
from .gait_cycle_metrics import landing_events

ROOT=Path(__file__).resolve().parents[2]/'Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_20261202/direct_ppo_20261202'
DEFAULT_STATES=ROOT/'post_step_candidate_states.npz'
DEFAULT_RECEIPT=ROOT/'post_step_candidate_states.json'
DEFAULT_SOURCE=ROOT/'pilot_forward_signed_discovery/probe25/report.json'


def encode(target,spec):
    offset=target-spec.neutral;lo,hi=spec.command_ranges.T
    return np.clip(offset/np.maximum(np.where(offset<0,spec.neutral-lo,hi-spec.neutral),1e-8),-1,1).astype(np.float32)


def wrapped(x): return (x+np.pi)%(2*np.pi)-np.pi


def inherited_source(record,source_rows):
    matches=[r for r in source_rows if r.get('trace_sha256')==record['source_trace_sha256']]
    if len(matches)!=1: raise ValueError('Saved source trace does not identify exactly one source rollout')
    row=matches[0];path=Path(row['trace'])
    if digest(path)!=record['source_trace_sha256']: raise ValueError('Source rollout hash mismatch')
    if row['case'] != [record['mass'],record['hot']]: raise ValueError('Source corner mismatch')
    source_events=[e for e in row['genuine_landings'] if e['qualified']]
    if len(source_events)!=1 or source_events[0]['foot']!='right': raise ValueError('Expected one original right-foot source step')
    event=source_events[0];t=float(record['sim_time_s']);
    with np.load(path,allow_pickle=False) as tape:
        raw={key:tape[key] for key in ('time','foot_force','clearance','forbidden_force','self_penetration','sole_position','pre_qpos','qpos')}
    q0=raw['pre_qpos'][0,3:7];heading=np.arctan2(2*(q0[0]*q0[3]+q0[1]*q0[2]),1-2*(q0[2]**2+q0[3]**2))
    verify=landing_events(raw,raw['sole_position'],np.array([np.cos(heading),np.sin(heading)]),0.,float(raw['time'][-1]+.005))
    matching=[e for e in verify if e['qualified'] and e['foot']=='right' and e['touchdown_index']==event['touchdown_index']]
    if len(matching)!=1:raise ValueError('Recorded source landing did not independently requalify from raw evidence')
    srcworld=NativeWorld(record['mass'],record['hot']);lim=srcworld.spec.hard_ranges;ids=srcworld.spec.qpos_adr
    prefix=raw['time']<t-1e-9; lo,hi=lim.T
    source_excess=max(float(np.maximum(lo-raw[k][prefix][:,ids],raw[k][prefix][:,ids]-hi).max()) for k in ('pre_qpos','qpos'))
    if source_excess>.001 or np.any(raw['forbidden_force'][prefix]>.5) or np.any(raw['self_penetration'][prefix]<-1e-6):
        raise ValueError('Source trajectory violates safety before reset')
    if not (event['air_start_s'] < t and event['touchdown_input_s'] < t):
        raise ValueError('Recorded reset precedes expected original source landing')
    return {'foot':'right','source_trace':str(path),'source_trace_sha256':record['source_trace_sha256'],
            'source_unload_s':event['air_start_s'],'source_touchdown_s':event['touchdown_input_s'],
            'source_confirmation_s':event['touchdown_input_s']+.12,'reset_source_time_s':t,
            'source_unload_before_reset':True,'source_touchdown_before_reset':True,
            'source_raw_landing_independently_rechecked':True,'source_safe_before_reset':True,
            'source_prefix_max_joint_excess_rad':max(0.,source_excess),
            'source_confirmation_before_reset':bool(event['touchdown_input_s']+.12 <= t+1e-9),
            'scope':'source trajectory evidence only; continuation has not earned this prior step'}


def add_directional_metrics(result):
    """Keep legacy any-direction fields and expose genuinely forward-only steps."""
    events=[e for e in result.get('safe_prefix_landing_events',[]) if e.get('new_qualified')]
    forward=[e for e in events if e.get('direction')=='forward']
    result['legacy_any_direction_note']='next_opposite_left_qualified and new_alternating_pairs include backward events'
    result['next_left_forward_qualified']=bool(events and events[0]['foot']=='left' and events[0]['direction']=='forward')
    result['new_forward_qualified_by_foot']={side:sum(e['foot']==side for e in forward) for side in ('left','right')}
    result['new_forward_alternating_pairs']=sum(events[i]['direction']=='forward' and events[i-1]['direction']=='forward' and events[i]['foot']!=events[i-1]['foot'] for i in range(1,len(events)))
    result['forward_direction_scope']='Only newly qualified forward landings; inherited source right step excluded.'
    return result


def one(index,states,records,source_rows,actor_path,sha,seconds,out):
    row=records[index];mass,hot=row['mass'],row['hot']; label=f"{index:02d}_{mass}_{'hot' if hot else 'cold'}_step{row['native_step']}"
    folder=out/label;folder.mkdir(parents=True,exist_ok=True)
    result={'index':index,'case':[mass,hot],'source_native_step':row['native_step'],
            'source_time_s':row['sim_time_s'],'actor_sha256':sha,'command_m_s':.2,
            'requested_s':seconds,'scope':'saved dynamic state continuation; not neutral-start or sustained-walking qualification'}
    trace=None;soles=[];actions=[];failure=None
    try:
        result['inherited_source_right_step']=inherited_source(row,source_rows)
        if row['scene']!='flat': raise ValueError('This saved bank requires the matching scene')
        world=NativeWorld(mass,hot)
        snap={'integration':states['integration'][index].copy(),'drive':row['drive'],
              'steps':int(row['native_step']),'mass':mass,'hot':hot}
        world.restore(snap); check=world.snapshot()
        if not np.array_equal(check['integration'],snap['integration']) or check['drive']!=snap['drive']:
            raise ValueError('Integration or official Drive restore mismatch')
        if abs(world.data.time-row['sim_time_s'])>1e-9:raise ValueError('Saved native time mismatch')
        actor=Actor(world,actor_path,sha); inp=actor.session.get_inputs()[0]
        if len(inp.shape)!=2 or inp.shape[-1]!=OBS_DIM or inp.type!='tensor(float)':
            raise ValueError('Expected float32 ONNX obs [N,264]')
        actor.history=states['actor_previous_history'][index].copy()
        actor.prev=encode(states['last_target_rad'][index],world.spec)
        if actor.history.shape!=(4,60):raise ValueError('Wrong saved frame history')
        result['restoration']={'integration_exact':True,'drive_exact':True,'history_shape':list(actor.history.shape),
             'previous_target_rad':states['last_target_rad'][index].tolist(),
             'previous_action_normalized':actor.prev.tolist(),'state_time_s':float(world.data.time)}
        trace=RawTrace(world);start=float(world.data.time);command=np.zeros(COMMAND_DIM,np.float32)
        command[CMD['velocity']]=1.;command[CMD['body_vx']]=.2
        def observer(w,before,record):
            trace(w,before,record);soles.append(trace.scratch.site_xpos[trace.sites].copy())
        for _ in range(round(seconds/POLICY_DT)):
            action=actor(command);world.step(action,observer=observer);actions.append(action.copy())
    except Exception as exc:
        failure=f'{type(exc).__name__}: {exc}';result['traceback']=traceback.format_exc(limit=8)
    result['runtime_error']=failure
    if trace is not None and trace.rows:
        a=trace.arrays();a['time_source_s']=a['time'].copy();a['time']=a['time']-start
        pos=np.asarray(soles);a['sole_position']=pos;a['action_targets']=np.asarray(actions)
        write_npz(folder/'trace.npz',**a);result['trace_sha256']=digest(folder/'trace.npz')
        fault=first_safety_fault(trace,world.spec); result['first_safety_fault']=fault
        if fault:
            result['first_safety_fault_elapsed_s']=float(fault['solved_time_s']-start)
            valid=int(np.searchsorted(a['time_source_s']+.005,fault['solved_time_s']-1e-9,side='left'))
        else: valid=len(a['time'])
        result['safety']=score_safety(trace,world.spec);result['safe_prefix_samples']=valid
        result['safe_prefix_s']=float(valid*.005);result['physics_recorded_s']=float(len(a['time'])*.005)
        if valid>=2:
            t=a['time'][:valid];q=a['pre_qpos'][:valid,3:7];yaw=np.unwrap(np.arctan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2)))
            heading=np.array([np.cos(yaw[0]),np.sin(yaw[0])]);com=a['com'][:valid,:2]; displacement=com[-1]-com[0];duration=t[-1]-t[0]
            roll=np.arctan2(2*(q[:,0]*q[:,1]+q[:,2]*q[:,3]),1-2*(q[:,1]**2+q[:,2]**2));pitch=np.arcsin(np.clip(2*(q[:,0]*q[:,2]-q[:,3]*q[:,1]),-1.,1.))
            steady=np.flatnonzero(t>=min(2.,seconds/3.))
            velocity=float((com[steady[-1]]-com[steady[0]])@heading/(t[steady[-1]]-t[steady[0]])) if len(steady)>1 else None
            result['safe_prefix_motion']={'fixed_heading_com_forward_m':float(displacement@heading),
                'fixed_heading_com_lateral_m':float(displacement@np.array([-heading[1],heading[0]])),
                'fixed_heading_average_speed_m_s':float(displacement@heading/duration) if duration>0 else None,
                'fixed_heading_steady_speed_m_s':velocity,
                'peak_tilt_deg':float(np.rad2deg(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1))).max()),
                'roll_abs_max_deg':float(np.rad2deg(np.abs(roll).max())),
                'pitch_abs_max_deg':float(np.rad2deg(np.abs(pitch).max())),
                'yaw_change_abs_max_deg':float(np.rad2deg(np.abs(wrapped(yaw-yaw[0])).max()))}
            end=float(t[-1]+.005); part={k:v[:valid] for k,v in a.items() if k!='action_targets'}
            classified=[]
            for direction,vec in (('forward',heading),('backward',-heading)):
                for event in landing_events(part,pos[:valid],vec,0.,end):
                    side=0 if event['foot']=='left' else 1;lo=event['air_start_index']
                    # A true newly started swing must first show this foot loaded after restore.
                    loaded_after_reset=bool(lo>0 and np.any(a['foot_force'][:lo,side]>5.))
                    event.update(direction=direction,unload_proven_after_reset=loaded_after_reset,
                                 new_qualified=bool(event['qualified'] and loaded_after_reset))
                    classified.append(event)
            classified.sort(key=lambda e:e['touchdown_index']);result['safe_prefix_landing_events']=classified
            new=[e for e in classified if e['new_qualified']];result['new_qualified_landing_counts']={f'{s}_{d}':sum(e['foot']==s and e['direction']==d for e in new) for s in ('left','right') for d in ('forward','backward')}
            result['next_opposite_left_qualified']=bool(new and new[0]['foot']=='left')
            result['new_alternating_pairs']=sum(new[i]['foot']!=new[i-1]['foot'] for i in range(1,len(new)))
        else:result['safe_prefix_motion']=None;result['new_qualified_landing_counts']={};result['next_opposite_left_qualified']=False
        result['completed_requested_duration']=bool(len(a['time'])==round(seconds/.005) and failure is None)
    else:result['safe_prefix_samples']=0;result['completed_requested_duration']=False
    add_directional_metrics(result)
    write_json(folder/'report.json',result)
    print(label,'safe_s',result.get('safe_prefix_s',0),'new',result.get('new_qualified_landing_counts',{}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--states',type=Path,default=DEFAULT_STATES);p.add_argument('--receipt',type=Path,default=DEFAULT_RECEIPT)
    p.add_argument('--source-report',type=Path,default=DEFAULT_SOURCE);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=6.);args=p.parse_args()
    if args.seconds<=0 or abs(args.seconds/POLICY_DT-round(args.seconds/POLICY_DT))>1e-9:p.error('seconds must align to 20ms')
    receipt=json.loads(args.receipt.read_text());sha=digest(args.states)
    if receipt['sha256']!=sha:raise ValueError('Saved start-state hash does not match receipt')
    if digest(args.source_report)!=receipt['source_report_sha256']:raise ValueError('Source report hash mismatch')
    with np.load(args.states,allow_pickle=False) as s:
        states={k:s[k].copy() for k in s.files};records=json.loads(str(s['records_json']))
    if len(records)!=16 or states['integration'].shape[0]!=16:raise ValueError('Expected 16 saved starts')
    source_rows=json.loads(args.source_report.read_text())['cases'];args.out.mkdir(parents=True,exist_ok=True);actor_sha=digest(args.checkpoint)
    reports=[one(i,states,records,source_rows,args.checkpoint,actor_sha,args.seconds,args.out) for i in range(16)]
    write_json(args.out/'summary.json',{'scope':'16 saved dynamic continuations, one shared source seed; not neutral-start walking or formal reliability',
          'actor_sha256':actor_sha,'state_sha256':sha,'source_report_sha256':digest(args.source_report),
          'inherited_source_step_counted_as_new':False,'requested':16,'completed':len(reports),'cases':reports})
if __name__=='__main__':main()
