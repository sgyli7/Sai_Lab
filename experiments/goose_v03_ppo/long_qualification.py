"""Build native settled starts and consume independent locomotion batches.

Preparation uses only the official drive and declared perturbations; no actor
is evaluated. Sealed batches must be claimed once before any actor runs.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse, hashlib, json, secrets
from pathlib import Path
import numpy as np
import mujoco
from .plant import NativeWorld,POLICY_DT,digest,write_json,write_npz
from .policy import COMMAND_DIM
from .qualification import CMD, tracking
from .evaluate import RawTrace,score_safety,score_run,score_stop,flight_episodes
from .gait_landing_recovery import first_safety_fault
from .gait_rhythm import terrain_starts
from .terrain import load_terrain_model,terrain_identity
from .v02_run_eval import Runtime,metrics
from .v02_method_eval import PoseTrace
from .direct_locomotion import resting_center,preserve_footprint

CASES=('light_cold','light_hot','heavy_cold','heavy_hot')
SCENES={'development':('flat','train-mild-0','train-moderate-0'),
        'sealed':('flat','heldout-mild-4','heldout-moderate-4')}


def initial_frame(w,previous):
    s=w.spec;d=w.data;wq,x,y,z=d.qpos[3:7].astype(np.float32)
    gravity=np.array([2*(wq*y-x*z),-2*(wq*x+y*z),2*(x*x+y*y)-1],np.float32)
    lo,hi=s.command_ranges.astype(np.float32).T;neutral=s.neutral.astype(np.float32)
    off=previous-neutral;action=np.clip(off/np.maximum(np.where(off<0,neutral-lo,hi-neutral),1e-8),-1,1)
    return np.concatenate((gravity,d.qvel[3:6],d.qpos[s.qpos_adr]-s.neutral,d.qvel[s.qvel_adr],action)).astype(np.float32)


def prepare_one(case,scene,index,seed,out,cohort,posture,profile):
    mass,temp=case.split('_');hot=temp=='hot';model=load_terrain_model(mass,scene);w=NativeWorld(mass,hot,model=model)
    amount={'neutral':0.,'flex012':.12,'flex030':.30}[posture]
    target=resting_center(w.spec,amount)
    q=(w.spec.stand.copy() if posture=='neutral' else preserve_footprint(w.spec,mass,target))
    shift=terrain_starts([(mass,hot,scene)])[0];q[:3]+=shift;w.reset(qpos=q)
    rng=np.random.default_rng(seed);angle=float(rng.uniform(-np.pi,np.pi))
    if profile=='late_bias':
        angle=float((index%4)*np.pi/2+rng.uniform(-.10,.10));frac=float(rng.uniform(.04,.08));onset=float(rng.choice([.90,1.00,1.05,1.10]))
    else:frac=float(rng.uniform(.012,.035));onset=float(rng.choice([.30,.40,.50,.60]))
    force=np.zeros_like(w.data.xfrc_applied);force[model.body('torso').id,:2]=frac*w.spec.mass*abs(model.opt.gravity[2])*np.array([np.cos(angle),np.sin(angle)])
    pulse_count=0
    def wrench(world):
        nonlocal pulse_count
        if onset-1e-9<=world.data.time<onset+.10-1e-9:pulse_count+=1;return force
        return None
    trace=RawTrace(w); history=[];previous=target.copy();error=None;terrain_history=[]
    terrain_geoms=trace.surfaces-{trace.floor}
    def preparation_observer(world,before,record):
        trace(world,before,record);load=np.zeros(2)
        for i in range(world.data.ncon):
            contact=world.data.contact[i];g1,g2=map(int,contact.geom)
            if g1 not in terrain_geoms and g2 not in terrain_geoms:continue
            first=g1 in terrain_geoms;other=g2 if first else g1;body=int(model.geom_bodyid[other])
            if body not in trace.feet:continue
            force6=np.zeros(6);mujoco.mj_contactForce(model,world.data,i,force6)
            fz=(force6[:3]@contact.frame.reshape(3,3))[2]*(1 if first else -1)
            load[trace.feet.index(body)]+=max(0.,float(fz))
        terrain_history.append(load)
    try:
        for _ in range(65):
            history.append(initial_frame(w,previous));history=history[-4:]
            w.step(previous,observer=preparation_observer,wrench=wrench)
    except Exception as e:error=f'{type(e).__name__}: {e}'
    name=f'{case}__{scene}__{cohort}{index:02d}';a=trace.arrays() if trace.rows else None
    result={'id':name,'case':case,'scene':scene,'index':index,'cohort':cohort,'seed':int(seed),'posture':posture,
      'force_fraction_bodyweight':frac,'force_angle_rad':angle,'force_start_s':onset,'force_duration_s':.1,'preparation_profile':profile,
      'force_substeps':pulse_count,'preparation_s':float(w.data.time),'error':error,
      'scene_identity':terrain_identity(mass,scene,model)}
    if a is None or len(history)!=4:
        result.update(valid_start=False,reason='incomplete preparation');write_json(out/(name+'.json'),result);return result
    foot=a['foot_force'][-1];lastq=w.data.qpos.copy();lastv=w.data.qvel.copy();lastrow=trace.rows[-1]
    up=float(1-2*(lastq[4]**2+lastq[5]**2));safety=score_safety(trace,w.spec);fault=first_safety_fault(trace,w.spec)
    snap=w.snapshot();second=NativeWorld(mass,hot,model=model);second.restore(snap)
    # Both branches continue from identical native integration, actuator thermal state and controls.
    w.step(previous);second.step(previous)
    same=bool(np.array_equal(w.snapshot()['integration'],second.snapshot()['integration']) and w.snapshot()['drive']==second.snapshot()['drive'])
    terrain_final=terrain_history[-1] if terrain_history else np.zeros(2)
    terrain_valid=bool(min(terrain_final)>1.) if scene!='flat' else True
    last20=a['pre_qpos'][-20:,3:7];last20_up=1.-2.*(last20[:,1]**2+last20[:,2]**2)
    final_stable=bool(len(last20)==20 and (last20_up>=.99).all() and (a['foot_force'][-20:].min(axis=1)>1.).all()
                      and np.linalg.norm(lastv[:3])<.035 and np.linalg.norm(lastv[3:6])<.18)
    valid=bool(error is None and pulse_count==20 and safety['pass'] and up>=.99 and min(foot)>1. and same and terrain_valid and final_stable)
    result.update(valid_start=valid,final_100ms_support_and_pose_stable=final_stable,final_upright=up,final_foot_force_n=foot.tolist(),final_terrain_foot_force_n=terrain_final.tolist(),
      final_joint_angles=lastq[w.spec.qpos_adr].tolist(),final_joint_velocities=lastv[w.spec.qvel_adr].tolist(),
      root_velocity=lastv[:6].tolist(),preparation_safety=safety,first_fault=fault,one_tick_exact=same)
    namepath=out/(name+'.npz')
    write_npz(namepath,integration=snap['integration'],qpos=lastq,qvel=lastv,previous_target=previous,
              previous_history=np.asarray(history),drive_json=np.asarray(json.dumps(snap['drive'])),
              native_steps=np.asarray(snap['steps']),foot_force=foot,initial_qpos=q,
              preparation_time=a['time'],preparation_qpos=a['qpos'],preparation_pre_qpos=a['pre_qpos'],
              preparation_qvel=a['qvel'],preparation_foot_force=a['foot_force'],
              preparation_clearance=a['clearance'],preparation_forbidden_force=a['forbidden_force'],
              preparation_self_penetration=a['self_penetration'],preparation_thermal=a['drive_thermal'],
              preparation_actual_torque=a['drive_actual_joint_torque'],
              preparation_terrain_force=np.asarray(terrain_history))
    result['state_file']=namepath.name;result['state_sha256']=digest(namepath);write_json(out/(name+'.json'),result)
    return result


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=False);rows=[];scenes=args.scenes or SCENES[args.split]
    if args.split=='sealed' and (args.count!=20 or tuple(args.cases)!=CASES or not scenes or any(x not in SCENES['sealed'] for x in scenes)):
        raise ValueError('A sealed batch requires all corners, permitted independent scenes, and 20 starts each')
    for case in args.cases:
        for scene in scenes:
            for index in range(args.count):
                seed=(secrets.randbits(63) if args.split=='sealed' else 861720+CASES.index(case)*10000+scenes.index(scene)*1000+index)
                r=prepare_one(case,scene,index,seed,args.out,'main',args.posture,args.profile);rows.append(r)
            print('prepared',case,scene,args.count,'valid',sum(x['valid_start'] for x in rows if x['case']==case and x['scene']==scene),flush=True)
    if args.split=='sealed' and args.purpose=='run' and 'flat' in scenes:
        for index in range(8):rows.append(prepare_one('light_cold','flat',index,secrets.randbits(63),args.out,'reference',args.posture,args.profile))
    manifest={'split':args.split,'purpose':args.purpose,'posture':args.posture,'preparation_profile':args.profile,'generator_sha256':digest(Path(__file__)),'scope':'official-drive prepared near-neutral starts; no candidate run',
              'cases':list(args.cases),'scenes':list(scenes),'requested_per_corner':args.count,
              'total':len(rows),'valid_starts':sum(r['valid_start'] for r in rows),
              'states':[{'id':r['id'],'state_file':r.get('state_file'),'state_sha256':r.get('state_sha256'),
                         'valid_start':r['valid_start'],'case':r['case'],'scene':r['scene'],'cohort':r['cohort']} for r in rows]}
    write_json(args.out/'manifest.json',manifest);print('manifest_sha256',digest(args.out/'manifest.json'),flush=True)


def evaluate_one(entry,bank,actor,task,duration,out):
    record=json.loads((bank/(entry['id']+'.json')).read_text());case=entry['case'];scene=entry['scene'];mass,temp=case.split('_')
    result={'id':entry['id'],'case':case,'scene':scene,'task':task,'actor_sha256':digest(actor),
            'start_valid':entry['valid_start'],'state_sha256':entry['state_sha256'],'cohort':entry['cohort'],
            'scope':'one saved native start; no future motion supplied'}
    if not entry['valid_start']:
        result.update(pass_=False,reason='invalid prepared start; retained in denominator');write_json(out/(entry['id']+'.json'),result);return result
    state_path=bank/entry['state_file']
    if digest(state_path)!=entry['state_sha256']:raise ValueError('start hash mismatch')
    with np.load(state_path,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    model=load_terrain_model(mass,scene)
    if terrain_identity(mass,scene,model)!=record['scene_identity']:
        raise ValueError('Compiled scene or source identity differs from sealed preparation')
    w=NativeWorld(mass,temp=='hot',model=model)
    snap={'integration':data['integration'],'drive':json.loads(str(data['drive_json'])),
          'steps':int(data['native_steps']),'mass':mass,'hot':temp=='hot'}
    w.restore(snap); actual=w.snapshot()
    if not np.array_equal(actual['integration'],snap['integration']) or actual['drive']!=snap['drive']:raise ValueError('native restore mismatch')
    runtime=Runtime(w,actor,None,0.);runtime.history=data['previous_history'].copy();prev=data['previous_target']
    lo,hi=w.spec.command_ranges.astype(np.float32).T;neutral=w.spec.neutral.astype(np.float32);d=prev.astype(np.float32)-neutral
    runtime.previous=np.clip(d/np.maximum(np.where(d<0,neutral-lo,hi-neutral),1e-8),-1,1).astype(np.float32)
    runtime.last_target=prev.copy();trace=PoseTrace(w);soles=[];terrain_load=[];t0=float(w.data.time);error=None
    terrain=trace.surfaces-{trace.floor}
    def observer(world,before,rec):
        trace(world,before,rec);soles.append(trace.scratch.site_xpos[trace.sites].copy());f=np.zeros(2)
        for i in range(world.data.ncon):
            c=world.data.contact[i];g1,g2=map(int,c.geom)
            if g1 not in terrain and g2 not in terrain:continue
            first=g1 in terrain;other=g2 if first else g1;body=int(model.geom_bodyid[other])
            if body in trace.feet:
                raw=np.zeros(6);mujoco.mj_contactForce(model,world.data,i,raw);fz=(raw[:3]@c.frame.reshape(3,3))[2]*(1 if first else -1)
                f[trace.feet.index(body)]+=max(0.,float(fz))
        terrain_load.append(f)
    stand=5.;stop=4.;speed=.70 if task=='run' else .4
    for tick in range(round((stand+duration+stop)/POLICY_DT)):
        run=stand<=tick*POLICY_DT<stand+duration
        cmd=np.zeros(COMMAND_DIM,np.float32);cmd[CMD['velocity'] if run else CMD['stand']]=1.
        if run:cmd[CMD['body_vx']]=speed
        try:
            target,_,_=runtime.action('run',cmd);w.step(target,observer=observer)
            runtime.phase=(runtime.phase+2*np.pi*(1.5 if task=='run' else 1.2)*POLICY_DT)%(2*np.pi)
        except Exception as e:error=f'{type(e).__name__}: {e}';break
    if not trace.rows:
        result.update(pass_=False,reason=error);write_json(out/(entry['id']+'.json'),result);return result
    a=trace.arrays();a['time']=a['time']-t0;a['sole_position']=np.asarray(soles);a['terrain_foot_force']=np.asarray(terrain_load)
    fname=entry['id']+'_trace.npz';write_npz(out/fname,**a);fault=first_safety_fault(trace,w.spec)
    q=a['pre_qpos'][:,3:7];up=1-2*(q[:,1]**2+q[:,2]**2);fall=np.flatnonzero((up<.65)|(a['com'][:,2]<.18))
    fall_s=float(a['time'][fall[0]]+.005) if len(fall) else None
    fault_s=float(fault['solved_time_s']-t0) if fault else None
    first=min(x for x in (fall_s,fault_s) if x is not None) if (fall_s is not None or fault_s is not None) else None
    prefix=len(a['time']) if first is None else int(np.searchsorted(a['time']+.005,first-1e-9,side='left'))
    result.update(error=error,first_safety_fault=fault,first_fall_s=fall_s,safe_prefix_s=prefix*.005,safety=score_safety(trace,w.spec),
       terrain_foot_support_n=np.asarray(terrain_load).max(axis=0,initial=0.).tolist(),
       terrain_both_feet_loaded=bool((np.asarray(terrain_load)>1.).any(axis=0).all()) if scene!='flat' else None,
       course_metrics_safe_prefix=metrics(a,stand,duration,prefix),trace=fname,trace_sha256=digest(out/fname))
    completed=prefix*.005>=stand+duration-1e-8 and error is None
    if task=='run':
        result['flight_2_to_8s']=flight_episodes({k:v[:prefix] for k,v in a.items()},stand+2,stand+8) if prefix*.005>=stand+8 else []
        result['motion_score']=score_run(a,speed=.70,onset=stand,min_duration=60.) if duration>=60 and completed else {'pass':False,'reason':'complete safe 60s run required'}
    else:result['motion_score']=tracking(a,stand,duration,(speed,0.,0.)) if completed else {'pass':False,'reason':'incomplete safe motion'}
    result['stop_score']=score_stop(a,stand+duration) if prefix*.005>=stand+duration+4-1e-8 else {'pass':False,'reason':'complete safe stop required'}
    result['pass']=bool(completed and result['safety']['pass'] and result['motion_score']['pass'] and result['stop_score']['pass'] and (scene=='flat' or result['terrain_both_feet_loaded']))
    write_json(out/(entry['id']+'.json'),result);return result


def evaluate(args):
    manifest=json.loads((args.bank/'manifest.json').read_text());sha=digest(args.actor)
    if manifest.get('purpose',args.task)!=args.task:raise ValueError('Batch purpose does not match requested task')
    if manifest['split']=='sealed':
        if not args.manifest_sha256 or args.manifest_sha256!=digest(args.bank/'manifest.json'):
            raise ValueError('sealed batch requires its precommitted --manifest-sha256')
        if not args.consume_sealed:raise ValueError('sealed batch requires --consume-sealed and is consumed by one actor')
        claim=args.bank/'CLAIM.json'
        with claim.open('x') as f:json.dump({'actor_sha256':sha,'task':args.task,'manifest_sha256':digest(args.bank/'manifest.json')},f)
    args.out.mkdir(parents=True,exist_ok=False); rows=[]
    for entry in manifest['states']:
        try:rows.append(evaluate_one(entry,args.bank,args.actor,args.task,args.duration,args.out))
        except Exception as e:
            result={'id':entry['id'],'case':entry['case'],'scene':entry['scene'],'cohort':entry['cohort'],'pass':False,'error':f'{type(e).__name__}: {e}'}
            write_json(args.out/(entry['id']+'.json'),result);rows.append(result)
        print('evaluated',entry['id'],'pass',rows[-1].get('pass',False),flush=True)
    groups=[]
    for case in manifest['cases']:
        for scene in manifest['scenes']:
            selected=[r for r in rows if r['case']==case and r['scene']==scene and r.get('cohort')=='main']
            passed=sum(r.get('pass',False) for r in selected)
            groups.append({'case':case,'scene':scene,'passed':passed,'attempted':len(selected),
                           'required':18,'pass':len(selected)==20 and passed>=18})
    ref=[r for r in rows if r.get('cohort')=='reference']
    speeds=[r.get('motion_score',{}).get('speed_m_s') for r in ref]
    complete_speeds=[x for x in speeds if x is not None]
    mean_speed=float(np.mean(complete_speeds)) if len(complete_speeds)==8 else None
    reference={'attempted':len(ref),'passed':sum(r.get('pass',False) for r in ref),
               'mean_speed_m_s':mean_speed,'minimum_group_mean_speed_m_s':.7241,
               'pass':len(ref)==8 and all(r.get('pass',False) for r in ref) and mean_speed is not None and mean_speed>=.7241} if args.task=='run' and ref else None
    write_json(args.out/'summary.json',{'scope':'development interface test' if manifest['split']=='development' else 'sealed forward-motion and stop batch only; not complete multi-command locomotion qualification',
       'bank_manifest_sha256':digest(args.bank/'manifest.json'),'actor_sha256':sha,'task':args.task,'duration_s':args.duration,
       'count':len(rows),'passed':sum(r.get('pass',False) for r in rows),'groups':groups,'reference':reference,'cases':rows})


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    b=sub.add_parser('prepare');b.add_argument('--split',choices=('development','sealed'),required=True);b.add_argument('--purpose',choices=('walk','run'),default='run');b.add_argument('--posture',choices=('neutral','flex012','flex030'),default='neutral');b.add_argument('--profile',choices=('settled','late_bias'),default='settled');b.add_argument('--out',type=Path,required=True);b.add_argument('--count',type=int,default=20);b.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES));b.add_argument('--scenes',nargs='+')
    e=sub.add_parser('evaluate');e.add_argument('--bank',type=Path,required=True);e.add_argument('--actor',type=Path,required=True);e.add_argument('--task',choices=('walk','run'),required=True);e.add_argument('--duration',type=float,default=60.);e.add_argument('--out',type=Path,required=True);e.add_argument('--consume-sealed',action='store_true');e.add_argument('--manifest-sha256')
    a=p.parse_args()
    if a.mode=='prepare':
        if a.count<1:p.error('count must be positive')
        prepare(a)
    else:
        if a.duration<=0 or abs(a.duration/POLICY_DT-round(a.duration/POLICY_DT))>1e-8:p.error('duration must align with 20 ms')
        evaluate(a)
if __name__=='__main__':main()
