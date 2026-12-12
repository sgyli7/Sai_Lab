"""Independent CPU-only development screens for 266-input GPU checkpoints.

Each case starts at the actual native standing pose, with independent runtime
history. This tool does not read or consume sealed starts or certify reliability.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['LIBGL_ALWAYS_SOFTWARE']='1'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import traceback
import numpy as np
from .plant import NativeWorld, POLICY_DT, digest, write_json, write_npz
from .policy import COMMAND_DIM
from .qualification import CMD, tracking
from .evaluate import score_run, score_safety, score_stop
from .gait_landing_recovery import first_safety_fault
from .gait_rhythm import terrain_starts
from .terrain import load_terrain_model, terrain_identity
from .v02_run_eval import Runtime, metrics
from .v02_method_eval import PoseTrace

CASES=('light_cold','light_hot','heavy_cold','heavy_hot')
COMMANDS={'forward_02':(.2,0.,0.), 'forward_04':(.4,0.,0.),
          'side_plus':(0.,.2,0.), 'side_minus':(0.,-.2,0.),
          'turn_plus':(0.,0.,.5), 'turn_minus':(0.,0.,-.5)}


def attempt(job):
    mode,case,scene,name,command,stop_actor,walk,run,out,walk_seconds=job
    folder=Path(out)/mode/case/scene/name/stop_actor
    folder.mkdir(parents=True,exist_ok=False)
    result={'mode':mode,'case':case,'scene':scene,'command':name,'command_vector':command,
            'stop_actor':stop_actor,'scope':'independent original-stand CPU development diagnostic'}
    try:
        mass,temp=case.split('_'); model=load_terrain_model(mass,scene)
        world=NativeWorld(mass,temp=='hot',model=model)
        shift=terrain_starts([(mass,temp=='hot',scene)])[0]
        q=world.spec.stand.copy();q[:3]+=shift;world.reset(qpos=q,qvel=np.zeros(model.nv))
        result.update(scene_identity=terrain_identity(mass,scene,model),initial_qpos=q.tolist())
        runtime=Runtime(world,Path(run or walk),Path(walk) if walk else None,0.)
        trace=PoseTrace(world); soles=[]
        def observer(w,before,record):
            trace(w,before,record)
            soles.append(trace.scratch.site_xpos[trace.sites].copy())
        stand=5.; duration=60. if mode=='run' else walk_seconds; stop=4.
        for tick in range(round((stand+duration+stop)/POLICY_DT)):
            now=tick*POLICY_DT; moving=stand<=now<stand+duration
            actor=('run' if mode=='run' and (now<stand+duration or stop_actor=='run') else 'walk')
            cmd=np.zeros(COMMAND_DIM,np.float32);cmd[CMD['velocity'] if moving else CMD['stand']]=1.
            if moving:
                for key,value in zip(('body_vx','body_vy','body_yaw_rate'),command):cmd[CMD[key]]=value
            target,_,_=runtime.action(actor,cmd);world.step(target,observer=observer);runtime.advance(actor)
        a=trace.arrays();a['sole_position']=np.asarray(soles);write_npz(folder/'trace.npz',**a)
        fault=first_safety_fault(trace,world.spec);up=1.-2.*np.square(a['pre_qpos'][:,4:6]).sum(axis=1)
        fall=np.flatnonzero((up<.65)|(a['com'][:,2]<.18));fall_s=float(a['time'][fall[0]]+.005) if len(fall) else None
        first=min([v for v in (fault['solved_time_s'] if fault else None,fall_s) if v is not None],default=None)
        prefix=len(a['time']) if first is None else int(np.searchsorted(a['time']+.005,first-1e-9,side='left'))
        safe_motion=prefix*.005>=stand+duration-1e-8
        safe_stop=prefix*.005>=stand+duration+stop-1e-8
        result.update(trace=str((folder/'trace.npz').resolve()),trace_sha256=digest(folder/'trace.npz'),
            physics_dt_s=.005,stand_s=stand,motion_s=duration,stop_s=stop,
            first_safety_fault=fault,first_fall_s=fall_s,safe_prefix_s=prefix*.005,
            safety=score_safety(trace,world.spec),course=metrics(a,stand,duration,prefix))
        if mode=='run':
            motion=score_run(a,speed=command[0],onset=stand,min_duration=60.) if safe_motion else {'pass':False,'reason':'incomplete safe 60s motion'}
            if result['course'].get('heading_ever_reversed'):
                motion['pass']=False;motion['reason']='course heading reversed'
        else:
            # Turning has no linear direction; report support tracking without a
            # fabricated walking-direction gait test for a zero vector.
            motion=tracking(a,stand,duration,command,require_steps=bool(command[0] or command[1])) if safe_motion else {'pass':False,'reason':'incomplete safe motion'}
        stop_result=score_stop(a,stand+duration) if safe_stop else {'pass':False,'reason':'incomplete safe stop'}
        result.update(motion=motion,stop=stop_result,pass_=bool(safe_motion and safe_stop and result['safety']['pass'] and motion['pass'] and stop_result['pass']))
        result['pass']=result.pop('pass_')
    except Exception as exc:
        result.update(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(limit=8),**{'pass':False})
    write_json(folder/'report.json',result)
    print('CASE',mode,case,scene,name,stop_actor,'pass',result['pass'],'safe_s',result.get('safe_prefix_s'),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--walk-actor',type=Path);p.add_argument('--run-actor',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--profile',choices=('quick','full'),default='quick')
    p.add_argument('--cases',nargs='+',choices=CASES);p.add_argument('--scenes',nargs='+',choices=('flat','train-mild-0','train-moderate-0'))
    p.add_argument('--workers',type=int,choices=(1,2),default=1);p.add_argument('--walk-seconds',type=float,default=10.)
    p.add_argument('--only',choices=('walk','run','both'),default='both')
    p.add_argument('--media',action='store_true',help='Render one recorded trace per mode, two views, CPU')
    a=p.parse_args()
    if not a.walk_actor and not a.run_actor:p.error('provide at least one actor')
    if a.only=='walk' and not a.walk_actor or a.only=='run' and not a.run_actor:p.error('--only requires its corresponding actor')
    if a.walk_seconds<=2 or abs(a.walk_seconds/POLICY_DT-round(a.walk_seconds/POLICY_DT))>1e-8:p.error('walk-seconds must exceed 2 and align to 20 ms')
    for actor in (a.walk_actor,a.run_actor):
        if actor and not actor.is_file():p.error(f'actor not found: {actor}')
    a.out.mkdir(parents=True,exist_ok=False)
    cases=a.cases or (['light_cold'] if a.profile=='quick' else list(CASES))
    scenes=a.scenes or (['flat'] if a.profile=='quick' else ['flat','train-mild-0','train-moderate-0'])
    jobs=[]
    for case,scene in product(cases,scenes):
        if a.walk_actor and a.only in ('walk','both'):
            for name,cmd in COMMANDS.items():jobs.append(('walk',case,scene,name,cmd,'walk',a.walk_actor,a.run_actor,a.out,a.walk_seconds))
        if a.run_actor and a.only in ('run','both'):
            for speed in (.7,.8):
                for stop_actor in (('run','walk') if a.walk_actor else ('run',)):
                    jobs.append(('run',case,scene,f'forward_{round(speed*100):02}',(speed,0.,0.),stop_actor,a.walk_actor,a.run_actor,a.out,a.walk_seconds))
    if a.workers==1:rows=[attempt(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn')) as pool:rows=list(pool.map(attempt,jobs))
    aggregates={}
    for mode in ('walk','run'):
        selected=[r for r in rows if r['mode']==mode]
        speeds=[r['motion']['speed_m_s'] for r in selected if 'speed_m_s' in r.get('motion',{})]
        errors=[r['motion']['linear_error_m_s'] for r in selected if 'linear_error_m_s' in r.get('motion',{})]
        groups={}
        for name in sorted({r['command'] for r in selected}):
            subset=[r for r in selected if r['command']==name]
            group_speeds=[r['motion']['speed_m_s'] for r in subset if 'speed_m_s' in r.get('motion',{})]
            group_errors=[r['motion']['linear_error_m_s'] for r in subset if 'linear_error_m_s' in r.get('motion',{})]
            yaw_errors=[r['motion']['angular_error_rad_s'] for r in subset if 'angular_error_rad_s' in r.get('motion',{})]
            groups[name]={'attempted':len(subset),'passed':sum(r['pass'] for r in subset),
                'speed_min_m_s':min(group_speeds) if group_speeds else None,
                'speed_mean_m_s':float(np.mean(group_speeds)) if group_speeds else None,
                'linear_error_max_m_s':max(group_errors) if group_errors else None,
                'linear_error_mean_m_s':float(np.mean(group_errors)) if group_errors else None,
                'angular_error_max_rad_s':max(yaw_errors) if yaw_errors else None,
                'angular_error_mean_rad_s':float(np.mean(yaw_errors)) if yaw_errors else None}
        if selected:aggregates[mode]={'attempted':len(selected),'passed':sum(r['pass'] for r in selected),
            'safe_prefix_min_s':min((r.get('safe_prefix_s',0.) for r in selected),default=None),
            'speed_min_m_s':min(speeds) if speeds else None,'speed_mean_m_s':float(np.mean(speeds)) if speeds else None,'speed_samples':len(speeds),
            'linear_error_max_m_s':max(errors) if errors else None,'linear_error_mean_m_s':float(np.mean(errors)) if errors else None,'commands':groups}
    media=[]
    if a.media:
        from .media import render
        for mode in ('walk','run'):
            chosen=next((r for r in rows if r['mode']==mode and r.get('trace')),None)
            if not chosen:continue
            path=a.out/f'{mode}_two_views.mp4';mass,temp=chosen['case'].split('_')
            try:
                render(chosen['trace'],path,mass,temp,label=f'{mode} development',scene=chosen['scene'])
                media.append({'mode':mode,'video':str(path.resolve()),'screenshot':str(path.with_suffix('.jpg').resolve()),'source_trace':chosen['trace']})
            except Exception as e:media.append({'mode':mode,'error':f'{type(e).__name__}: {e}'})
    summary={'schema_version':1,'scope':'independent CPU development screen; not qualification; no sealed starts',
             'profile':a.profile,'actors':{k:{'path':str(v.resolve()),'sha256':digest(v)} for k,v in (('walk',a.walk_actor),('run',a.run_actor)) if v},
             'workers':a.workers,'cases':rows,'aggregate':aggregates,'media':media}
    write_json(a.out/'summary.json',summary);print('SUMMARY',a.out/'summary.json',flush=True)

if __name__=='__main__':main()
