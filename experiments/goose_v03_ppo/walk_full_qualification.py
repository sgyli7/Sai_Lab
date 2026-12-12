"""One-shot full walking course for saved native starts, 266-input ONNX.

A sealed walk bank is shared with the short evaluator via the same exclusive
CLAIM.json. The 60s forward and four-second stop here are that bundle's short
subscores: no second acceptance of the same bank is permitted.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,dataclasses,json,traceback,hashlib
from pathlib import Path
import numpy as np
import mujoco
from .plant import NativeWorld,POLICY_DT,digest,write_json,write_npz
from .qualification import Phase,program,command,tracking,pulse_score,UPPER,UPPER_AMPLITUDE,CMD
from .evaluate import score_safety,score_stop
from .gait_landing_recovery import first_safety_fault
from .terrain import load_terrain_model,terrain_identity
from .v02_run_eval import Runtime
from .v02_method_eval import PoseTrace

HZ=1.2


def course():
    """Retain the existing walk course and add moving upper and both push sides."""
    phases=[]
    for phase in program('walk','corner'):
        if phase.name=='walk_pulse':
            # qualification.program contains only one sign-chosen pulse per trial.
            phases.append(Phase('walk_upper_six',8.,(.4,0.,0.),'upper'))
            phases.append(dataclasses.replace(phase,name='walk_pulse_left'))
            phases.append(dataclasses.replace(phase,name='walk_pulse_right'))
        else:phases.append(phase)
    return tuple(phases)


def protocol():
    base=Path(__file__).resolve().parent
    files=('walk_full_qualification.py','qualification.py','evaluate.py','v02_run_eval.py','terrain.py','plant.py')
    result={'scope':'full walking bundle, independent physical scoring; forward+stop are embedded subscores',
            'course':[dataclasses.asdict(x) for x in course()],
            'sources_sha256':{name:digest(base/name) for name in files},
            'pulse':{'directions':['left','right'],'bodyweight_fraction':.10,'duration_s':.1,'max_recovery_s':2.},
            'upper':'existing qualification upper-axis RMS limits applied while forward tracking; neck_yaw provides small look',
            'clock_hz':HZ,'one_candidate_one_batch':True}
    sha=hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result,sha


def upper_moving_score(a,onset,phase,spec):
    """Original upper-score RMS limits, independently combined with walking."""
    walk=tracking(a,onset,phase.duration,phase.velocity)
    t=a['time']; use=(t>=onset-1e-8)&(t<onset+phase.duration-1e-8)
    if len(t)<2 or t[-1]<onset+phase.duration-.005-1e-8 or not use.any():
        return {'pass':False,'reason':'incomplete moving upper-body phase','walking':walk}
    times=t[use]-onset;requested=np.stack([command(phase,x) for x in times]);errors={}
    for channel in UPPER:
        j=spec.names.index('beak_input_rotor' if channel=='beak' else channel)
        actual=a['pre_qpos'][use,spec.qpos_adr[j]]-spec.neutral[j]
        expected=requested[:,CMD[channel]]
        errors[channel]=float(np.sqrt(np.mean((actual-expected)**2)))
    limits=dict(zip(UPPER,(.5*x for x in UPPER_AMPLITUDE)))
    axis_pass={name:bool(errors[name]<=limits[name]) for name in UPPER}
    return {'pass':bool(walk['pass'] and all(axis_pass.values())), 'walking':walk,
            'axis_rms_error_rad':errors,'axis_rms_limit_rad':limits,'axis_pass':axis_pass,
            'look_check':{'channel':'neck_yaw','rms_error_rad':errors['neck_yaw'],
                          'pass':axis_pass['neck_yaw'],
                          'note':'small look is commanded by existing neck_yaw offset while walking; look_yaw slot remains squat-only'},
            'scoring_source':'qualification.upper_score RMS limits and qualification.tracking; no stationary test'}

class PhysicalFault(RuntimeError):pass


def attempt(entry,bank,actor,sha,out):
    record=json.loads((bank/(entry['id']+'.json')).read_text());case=entry['case'];scene=entry['scene'];mass,temp=case.split('_')
    result={'id':entry['id'],'case':case,'scene':scene,'cohort':entry['cohort'],'actor_sha256':sha,
            'state_sha256':entry['state_sha256'],'start_valid':entry['valid_start'],
            'scope':'full walking course on one native prepared start; not standing upper-body qualification'}
    if not entry['valid_start']:
        result.update({'pass':False,'error':'invalid prepared start retained in denominator'});return result
    path=bank/entry['state_file']
    if digest(path)!=entry['state_sha256']:raise ValueError('start hash mismatch')
    with np.load(path,allow_pickle=False) as z:state={k:z[k].copy() for k in z.files}
    model=load_terrain_model(mass,scene)
    if terrain_identity(mass,scene,model)!=record['scene_identity']:raise ValueError('compiled terrain identity changed')
    w=NativeWorld(mass,temp=='hot',model=model);snap={'integration':state['integration'],'drive':json.loads(str(state['drive_json'])),
       'steps':int(state['native_steps']),'mass':mass,'hot':temp=='hot'}
    w.restore(snap);actual=w.snapshot()
    if not np.array_equal(actual['integration'],snap['integration']) or actual['drive']!=snap['drive']:raise ValueError('native restore mismatch')
    runtime=Runtime(w,actor,None,0.);runtime.history=state['previous_history'].copy();previous=state['previous_target'];s=w.spec
    lo,hi=s.command_ranges.astype(np.float32).T;neutral=s.neutral.astype(np.float32);delta=previous.astype(np.float32)-neutral
    runtime.previous=np.clip(delta/np.maximum(np.where(delta<0,neutral-lo,hi-neutral),1e-8),-1,1).astype(np.float32)
    runtime.last_target=previous.copy();trace=PoseTrace(w);soles=[];terrain_force=[];applied_force=[];actions=[];commands=[];clock=[]
    t0=float(w.data.time);phases=course();onsets={};pulse_counts={};fault=None;error=None;terrain=trace.surfaces-{trace.floor}
    def observe(world,before,rec):
        nonlocal fault
        trace(world,before,rec);soles.append(trace.scratch.site_xpos[trace.sites].copy());applied_force.append(world.data.xfrc_applied[trace.torso,:3].copy());support=np.zeros(2)
        for i in range(world.data.ncon):
            c=world.data.contact[i];g1,g2=map(int,c.geom)
            if g1 not in terrain and g2 not in terrain:continue
            first=g1 in terrain;other=g2 if first else g1;body=int(model.geom_bodyid[other])
            if body in trace.feet:
                raw=np.zeros(6);mujoco.mj_contactForce(model,world.data,i,raw)
                support[trace.feet.index(body)]+=max(0.,float((raw[:3]@c.frame.reshape(3,3))[2]*(1 if first else -1)))
        terrain_force.append(support)
        recent=PoseTrace.__new__(PoseTrace);recent.rows=trace.rows[-1:]
        fault=first_safety_fault(recent,s)
        row=trace.rows[-1];q=row['pre_qpos'][3:7];up=1-2*(q[1]**2+q[2]**2)
        if fault is None and (up<.65 or row['com'][2]<.18):fault={'solved_time_s':float(row['time']+.005),'reason':'V0.2 fall criterion'}
        if fault is not None:raise PhysicalFault('first native physical safety fault')
    onset=0.
    for phase in phases:
        onsets[phase.name]=onset;count=0;force=np.zeros_like(w.data.xfrc_applied)
        for tick in range(round(phase.duration/POLICY_DT)):
            local=tick*POLICY_DT;cmd=command(phase,local)
            pulse=phase.name in ('walk_pulse_left','walk_pulse_right') and 2.-1e-9<=local<2.1-1e-9
            if pulse and count==0:
                q=w.data.qpos[3:7];y=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
                sign=1 if phase.name.endswith('left') else -1
                force[trace.torso,:2]=sign*.10*s.mass*abs(model.opt.gravity[2])*np.array([-np.sin(y),np.cos(y)])
            def wrench(world):
                nonlocal count
                count+=1;return force
            try:
                target,_,angle=runtime.action('run',cmd);actions.append(target.copy());commands.append(cmd.copy());clock.append(angle)
                w.step(target,observer=observe,wrench=wrench if pulse else None)
                runtime.phase=(runtime.phase+2*np.pi*HZ*POLICY_DT)%(2*np.pi)
            except PhysicalFault:break
            except Exception as exc:error=f'{type(exc).__name__}: {exc}';break
        pulse_counts[phase.name]=count
        if fault is not None or error is not None:break
        onset+=phase.duration
    result.update(error=error,first_safety_fault=fault,physical_duration_s=len(trace.rows)*.005,
                  programmed_phases=[dataclasses.asdict(x) for x in phases],pulse_substeps=pulse_counts)
    if not trace.rows:result.update({'pass':False,'reason':'no native physics samples'});return result
    a=trace.arrays();a['time']=a['time']-t0;a['sole_position']=np.asarray(soles);a['terrain_foot_force']=np.asarray(terrain_force)
    a['policy_targets']=np.asarray(actions);a['policy_commands']=np.asarray(commands);a['policy_phase_rad']=np.asarray(clock);a['applied_force_world_n']=np.asarray(applied_force)
    outfile=out/(entry['id']+'_trace.npz');write_npz(outfile,**a);result['trace']=outfile.name;result['trace_sha256']=digest(outfile)
    result['safety']=score_safety(trace,s);result['terrain_both_feet_loaded']=bool((a['terrain_foot_force']>1.).any(axis=0).all()) if scene!='flat' else None
    # First fault sample is diagnostic, never counted as valid behavior.
    valid=len(a['time'])-1 if fault is not None else len(a['time']);safe={k:v[:valid] for k,v in a.items() if k not in ('policy_targets','policy_commands','policy_phase_rad')}
    result['safe_prefix_s']=valid*.005;checks={}
    for phase in phases:
        if phase.name not in onsets:checks[phase.name]={'pass':False,'reason':'phase not reached'};continue
        start=onsets[phase.name]
        if len(safe['time'])<2 or safe['time'][-1]<start+phase.duration-.005-1e-8:
            checks[phase.name]={'pass':False,'reason':'incomplete safe physical phase'}
        elif phase.name in ('controlled_stop','final_stop'):checks[phase.name]=score_stop(safe,start)
        elif phase.behavior=='upper':checks[phase.name]=upper_moving_score(safe,start,phase,s)
        elif phase.behavior=='pulse':checks[phase.name]=pulse_score(safe,start,phase,pulse_counts.get(phase.name,0))
        else:checks[phase.name]=tracking(safe,start,phase.duration,phase.velocity)
    result['checks']=checks
    result['pass']=bool(fault is None and error is None and result['safety']['pass'] and all(x['pass'] for x in checks.values())
                        and (scene=='flat' or result['terrain_both_feet_loaded']))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--actor',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--consume-sealed',action='store_true');p.add_argument('--manifest-sha256')
    p.add_argument('--ids',nargs='+',help='development-only exact start ids');p.add_argument('--protocol-sha256')
    args=p.parse_args();manifest=json.loads((args.bank/'manifest.json').read_text());sha=digest(args.actor);proto,proto_sha=protocol()
    if manifest.get('purpose')!='walk':p.error('expected walk-purpose bank')
    if manifest['split']=='sealed':
        if args.ids:p.error('cannot select starts from a sealed batch')
        if not args.consume_sealed or args.manifest_sha256!=digest(args.bank/'manifest.json') or args.protocol_sha256!=proto_sha:p.error('sealed batch requires matching batch and protocol SHA plus --consume-sealed')
        # Same exclusive claim as long_qualification: one bundle, never a retry.
        with (args.bank/'CLAIM.json').open('x') as f:json.dump({'actor_sha256':sha,'task':'walk_full_bundle','manifest_sha256':args.manifest_sha256,'protocol_sha256':proto_sha},f)
    selected=[e for e in manifest['states'] if not args.ids or e['id'] in args.ids]
    if args.ids and len(selected)!=len(args.ids):p.error('unknown or duplicate development id')
    args.out.mkdir(parents=True,exist_ok=False);write_json(args.out/'protocol.json',{'sha256':proto_sha,'definition':proto});rows=[]
    for entry in selected:
        try:r=attempt(entry,args.bank,args.actor,sha,args.out)
        except Exception as exc:r={'id':entry['id'],'case':entry['case'],'scene':entry['scene'],'cohort':entry['cohort'],'pass':False,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(limit=8)}
        write_json(args.out/(entry['id']+'.json'),r);rows.append(r)
        print(entry['id'],'PASS' if r['pass'] else 'FAIL','safe_s',r.get('safe_prefix_s'),flush=True)
    groups=[]
    for case in manifest['cases']:
        for scene in manifest['scenes']:
            batch=[r for r in rows if r['case']==case and r['scene']==scene and r.get('cohort')=='main'];passed=sum(r['pass'] for r in batch)
            groups.append({'case':case,'scene':scene,'attempted':len(batch),'passed':passed,'required':18,'pass':len(batch)==20 and passed>=18})
    write_json(args.out/'summary.json',{'scope':'full walking course bundle; includes forward/stop, direction, moving upper and both pushes',
       'bank_manifest_sha256':digest(args.bank/'manifest.json'),'actor_sha256':sha,'protocol_sha256':proto_sha,'groups':groups,'cases':rows,
       'walk_pulse_note':'left and right are separate physical phases; no trial retry',
       'course':[dataclasses.asdict(x) for x in course()]})
if __name__=='__main__':main()
