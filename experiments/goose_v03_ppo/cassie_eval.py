"""Native CPU recurrent evaluation. trace_path stores RawTrace/PoseTrace-compatible NPZ.

Time is native 200 Hz; ctrl_targets are 50 Hz and include the complete chain.
Custom scenes cassie-{mild,moderate}-SEED use independent native hfields.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import copy
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
import onnxruntime as ort
import mujoco
from .plant import NativeWorld, POLICY_DT, digest, write_npz, contract
from .continuous import Observer
from .policy import COMMAND_DIM
from .qualification import CMD, onnx_session
from .phase_squat_cycle import BoundedSquat, RELEASE, STAND_COMMAND
from .v02_method_eval import PoseTrace
from .v02_run_eval import yaw
from .evaluate import score_safety, score_stop, flight_episodes
from .gait_landing_recovery import first_safety_fault
from . import terrain

ROOT = Path(__file__).resolve().parents[2]
QUAL = ROOT/'Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_20261202/fast_gpu_20261203/speed_until_0600/qualification'
BINDING_SHA = 'be29fb4212b9c74cf98a624b7ab4ec1609e9a3dece9fa08e0c0f4c73de06cf7d'
WALK_SHA = 'a4251af04db95b37575b00fe304c9216dabc7865b4c487ea8caac830e9eb8238'
BRAKE_SHA = '1bfff987f9f542fb787a9045517d57c4f4328593e83aef11efb6e8cc59e0385e'
DT = .005


def _scene(scene):
    parts = scene.split('-')
    if len(parts)==3 and parts[0]=='cassie' and parts[1] in ('mild','moderate'):
        seed=int(parts[2]); key=f'cassie_{seed}'
        if key in terrain.SEEDS and terrain.SEEDS[key] != (seed,): raise ValueError('terrain seed collision')
        terrain.SEEDS[key]=(seed,)
        return f'{key}-{parts[1]}-0'
    terrain.terrain_case(scene)
    return scene


def _spans(mask):
    edge=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return list(zip(edge[::2],edge[1::2]))



def flight_witness(force, clearance, old_side, start, end):
    """Classify one bounded transfer by first real landing, with no core claim."""
    f=np.asarray(force); c=np.asarray(clearance); x=int(start); y=int(end)
    if not (0<=x<y<len(f)): raise ValueError('invalid witness interval')
    air=(f[x:y+1].max(axis=1)<=.5)&(c[x:y+1].min(axis=1)>0.)
    fragments=_spans(air)
    if not fragments: return {'clean':False,'flight_ms':0.,'reason':'no clear flight'}
    lo,hi=fragments[0]; idx=x+hi
    if idx>y: return {'clean':False,'flight_ms':0.,'reason':'no landing in interval'}
    first=f[idx]>.5
    ok=bool(len(fragments)==1 and first[1-old_side] and not first[old_side])
    return {'clean':ok,'flight_ms':float((hi-lo)*DT*1000) if ok else 0.,
            'reason':'clean' if ok else 'old or simultaneous first landing / fragmented flight'}

def score_transfers(a, mass, onset, end):
    """One opportunity per adjacent stable opposite single-support core.

    A clean flight ends on an exclusive incoming-foot first contact; a return of
    the old foot, simultaneous landing, no clearance or fragmented air fails.
    """
    t=np.asarray(a['time']); f=np.asarray(a['foot_force']); c=np.asarray(a['clearance'])
    valid=(t>=onset-1e-9)&(t<end-1e-9)&(a['forbidden_force']<=.5)&(a['self_penetration']>=-1e-6)
    bouts=[]
    for side in (0,1):
        for x,y in _spans(valid & (f[:,side]>.5) & (f[:,1-side]<=.5)):
            if y-x>=3 and np.max(f[x:y,side])>.5*mass*9.81: bouts.append((x,y,side))
    # Consolidate same-side cores for opportunity counting, but retain the end
    # of the FIRST core: any flight and fallback after it must remain visible.
    core=[]
    for x,y,side in sorted(bouts):
        if core and side==core[-1]['side']:
            core[-1]['end']=y
        else:
            core.append({'start':x,'first_end':y,'end':y,'side':side})
    all_events=[]
    for old,new in zip(core[:-1],core[1:]):
        x=old['first_end']-1; y=new['start']; side=old['side']
        if y<=x: continue
        witness=flight_witness(f,c,side,x,y)
        ok=bool(witness['clean'] and np.all(valid[x:y+1])); flight=witness['flight_ms'] if ok else 0.
        reason=witness['reason'] if np.all(valid[x:y+1]) else 'invalid transfer samples'
        touchdown=y
        contacts=np.flatnonzero(f[x+1:y+1,1-side]>.5)
        if len(contacts): touchdown=x+1+int(contacts[0])
        all_events.append({'time_s':float(t[touchdown]),'old':int(side),'new':int(new['side']),'clean':ok,
                           'flight_ms':float(flight),'reason':reason,
                           'support_start_index':int(old['start']),'support_end_index':int(x),
                           'landing_index':int(touchdown),'next_core_index':int(y)})
    steady=onset+2.; events=[e for e in all_events if steady-1e-9<=e['time_s']<end-1e-9]
    streak=best=0
    for e in events:
        streak=streak+1 if e['clean'] else 0; best=max(best,streak)
    windows=[]
    for k in range(int(max(0,end-steady+1e-9)//6)):
        lo=steady+6*k; es=[e for e in events if lo-1e-9<=e['time_s']<lo+6-1e-9]
        windows.append(sum(e['clean'] for e in es)/len(es) if es else 0.)
    # Opposite-foot exchanges produce two touchdowns per same-foot gait cycle.
    # Use the actual steady measurement interval; report zero when empty.
    cadence=len(events)/(2*(end-steady)) if end>steady else 0.
    return {'events':events,'clean_streak':best,'clean_ratio':sum(e['clean'] for e in events)/len(events) if events else 0.,
            'min_window_ratio':min(windows) if windows else 0.,'windows':windows,
            'touchdown_hz':cadence,
            'median_flight_ms':float(np.median([e['flight_ms'] for e in events])) if events else 0.}



def _support_diagnostics(a, feet, events):
    """Measured COM-to-sole vectors, no inference about mechanical compliance."""
    out=[]; com=np.asarray(a['com']); t=np.asarray(a['time']); forces=np.asarray(a['foot_force'])
    for e in events:
        lo=e['support_start_index']; hi=e['support_end_index']; side=e['old']
        if hi<=lo: continue
        vec=com[lo:hi+1]-feet[lo:hi+1,side]; k=int(np.argmin(vec[:,2]))
        out.append({'landing_index':e['landing_index'],'side':side,'start_s':float(t[lo]),
                    'minimum_s':float(t[lo+k]),'end_s':float(t[hi]),
                    'com_minus_foot_start_m':vec[0].tolist(),'com_minus_foot_min_m':vec[k].tolist(),
                    'com_minus_foot_end_m':vec[-1].tolist(),
                    'compression_m':float(vec[0,2]-vec[k,2]),'extension_m':float(vec[-1,2]-vec[k,2]),
                    'support_peak_force_n':float(forces[lo:hi+1,side].max()),'transfer_clean':e['clean']})
    return out

def _session(path):
    opt=ort.SessionOptions(); opt.intra_op_num_threads=opt.inter_op_num_threads=1
    s=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
    if [(x.name,x.shape,x.type) for x in s.get_inputs()] != [('obs',[1,66],'tensor(float)'),('h_in',[2,1,128],'tensor(float)'),('c_in',[2,1,128],'tensor(float)')]:
        raise ValueError('Expected recurrent obs/h_in/c_in ABI')
    if [x.name for x in s.get_outputs()] != ['targets','h_out','c_out']: raise ValueError('Unexpected recurrent output ABI')
    return s


def _smooth(x):
    x=float(np.clip(x,0.,1.)); return x*x*(3-2*x)



def _derived_rough_coverage(world, trace, coverage, a, onset, stop):
    """Match frozen derived audit: complete field coverage plus actual rough load."""
    z=coverage.arrays(); ids=np.flatnonzero((z['coverage_time']>=onset-1e-9)&(z['coverage_time']<stop-1e-9))
    if len(ids)!=round((stop-onset)/DT) or not len(coverage.fields): return False
    if not z['coverage_inside'][ids].all() or not z['coverage_shoe_mesh_inside'][ids].all(): return False
    if not (z['coverage_terrain_force_n'][ids]>.5).any(): return False
    floor=float(world.model.geom_pos[coverage.floor,2]); points=z['coverage_points'][ids]
    if not (terrain.ground_heights(world.model,points[:,:,:2])>floor+1e-9).all(): return False
    scratch=mujoco.MjData(world.model)
    time_index=np.searchsorted(a['time'],z['coverage_time'][ids]-1e-9)
    for j in time_index:
        scratch.qpos[:]=a['pre_qpos'][j]; mujoco.mj_forward(world.model,scratch)
        for gs in trace.foot_geoms:
            vertices=np.concatenate([trace.foot_mesh[g]@scratch.geom_xmat[g].reshape(3,3).T+scratch.geom_xpos[g] for g in gs])
            if not (terrain.ground_heights(world.model,vertices[:,:2])>floor+1e-9).all(): return False
    return True

def run_case(actor, start, speed, frequency, hint_s, duration_s=60., *, trace_path=None):
    actor=Path(actor)
    if not actor.is_absolute() or not actor.is_file(): raise ValueError('actor must be an existing absolute path')
    if speed<=0 or frequency<=0 or not 0<hint_s<1 or duration_s<=2: raise ValueError('invalid command')
    if abs(duration_s/POLICY_DT-round(duration_s/POLICY_DT))>1e-8: raise ValueError('duration must align to 20 ms')
    mass=start['mass']; hot=bool(start['hot']); scene=start['scene']; scene_id=_scene(scene)
    
    if digest(QUAL/'binding.json')!=BINDING_SHA: raise ValueError('frozen binding changed')
    config=json.loads((QUAL/'binding.json').read_text())
    if digest(Path(config['walk']['actor']))!=WALK_SHA or digest(Path(config['brake']['actor']))!=BRAKE_SHA: raise ValueError('frozen walk/brake mismatch')
    if digest(QUAL/'product_spec.json')!=config['product_spec_sha256']: raise ValueError('frozen product specification changed')
    for source,expected in config['files_sha256'].items():
        if digest(Path(source))!=expected: raise ValueError(f'frozen source changed: {source}')
    product=json.loads((QUAL/'product_spec.json').read_text())
    if digest(Path(product['stand_release']))!=product['stand_release_sha256'] or digest(Path(product['stand_actor']))!=product['stand_actor_sha256']: raise ValueError('frozen stand mismatch')
    model=terrain.load_terrain_model(mass,scene_id); w=NativeWorld(mass,hot,model=model)
    rng=np.random.default_rng(int(start['seed'])); q=w.spec.stand.copy()
    angle=float(rng.uniform(-.08,.08)); q[3:7]=[math.cos(angle/2),0,0,math.sin(angle/2)]
    lo,hi=w.spec.hard_ranges.T
    q[w.spec.qpos_adr]=np.clip(q[w.spec.qpos_adr]+rng.uniform(-.006,.006,18),lo+.001,hi-.001)
    w.reset(qpos=q,qvel=np.zeros(model.nv)); initial=w.snapshot()
    obs=Observer(w.spec); stand=BoundedSquat(RELEASE/'release.json')
    walk=onnx_session(Path(config['walk']['actor']),WALK_SHA); brake=onnx_session(Path(config['brake']['actor']),BRAKE_SHA); run=_session(actor)
    h=np.zeros((2,1,128),np.float32); cell=h.copy(); trace=PoseTrace(w)
    spec=importlib.util.spec_from_file_location('_cassie_terrain_coverage',QUAL/'terrain_coverage.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    coverage=mod.TerrainCoverage(w,float(w.data.time),10.,duration_s)
    foot_height=[]; foot_position=[]
    def observe(world,before,record):
        trace(world,before,record); coverage(world,before,record)
        d=world.data
        foot_height.append([min(float((trace.foot_mesh[g] @ d.geom_xmat[g,6:9]).min()+d.geom_xpos[g,2]) for g in geoms) for geoms in trace.foot_geoms])
        foot_position.append(d.site_xpos[trace.sites].copy())
    phase=0.; heading=0.; heading_start=None; entry_speed=0.; mode='stand'; last=w.spec.neutral.copy(); anchor=last.copy(); blend=0; brake_age=0
    outputs=[]; commands=[]; modes=[]; phases=[]; error=None; fault=None; stop_apex=None; peak=0.; old_sep=None; old_change=0.
    count=round((10+duration_s+6)/POLICY_DT); onset=10.; stop=onset+duration_s
    for tick in range(count):
        t=tick*POLICY_DT
        desired='stand' if t<5 else 'walk' if t<10 else 'run' if t<stop else 'transition'
        try:
            if obs.history is not None:
                _,gy,gz,_,wy,wz=obs.history[0,-1,:6].numpy().astype(float); den=gy*gy+gz*gz
                if den<.04: raise ValueError('IMU yaw integration singular')
                heading-=POLICY_DT*(gy*wy+gz*wz)/den
            cmd=STAND_COMMAND.copy()
            if desired in ('walk','run','transition'):
                cmd=np.zeros(COMMAND_DIM,np.float32);cmd[CMD['velocity']]=1.;cmd[CMD['body_vx']]=.40 if desired=='walk' else speed
            base=obs.observe(w,cmd)
            if tick==500:
                heading_start=heading
                a=trace.arrays(); direction=np.array([math.cos(yaw(w.data.qpos[3:7])),math.sin(yaw(w.data.qpos[3:7]))])
                entry_speed=float((a['com'][-1,:2]-a['com'][-21,:2])@direction/.1)
                # Lower actual shoe clearance selects entry phase; clock stays continuous thereafter.
                delta=float(foot_height[-1][0]-foot_height[-1][1]); phase=.30 if delta<-.005 else .80 if delta>.005 else .05
            if desired=='transition':
                elapsed=t-stop; sep=abs(float(foot_height[-1][0]-foot_height[-1][1])); peak=max(peak,sep)
                change=0. if old_sep is None else sep-old_sep
                apex=old_sep is not None and old_sep>=.005 and old_change>0. and change<=0.
                if stop_apex is None and ((elapsed>=.20 and apex) or elapsed>=.52): stop_apex=t
                old_sep=sep; old_change=change
                if stop_apex is not None: desired='brake';cmd=STAND_COMMAND.copy();base=obs.history.numpy().reshape(1,-1); base=np.concatenate((base,cmd[None]),axis=1)
            if desired=='stand': goal=stand.idle_targets(base)
            elif desired in ('walk','brake'):
                tail=np.array([[math.sin(phase*2*math.pi),math.cos(phase*2*math.pi)]],np.float32) if desired=='walk' else np.array([[min(brake_age,200)/200,(min(brake_age,200)/200)**2]],np.float32)
                goal=(walk if desired=='walk' else brake).run(['targets'],{'obs':np.concatenate((base,tail),axis=1)})[0][0]
            else:
                alpha=_smooth((t-onset)/.60); request=entry_speed+(speed-entry_speed)*alpha
                if desired=='transition': request=speed*(1-_smooth((t-stop)/.20))
                r=(.5+frequency*hint_s)/.9; current_frequency=1.60+(frequency-1.60)*alpha; current_ratio=.40+(r-.40)*alpha
                if desired=='transition':
                    stop_alpha=_smooth((t-stop)/.20); current_frequency=frequency+(1.60-frequency)*stop_alpha; current_ratio=r+(.40-r)*stop_alpha
                yaw_error=math.atan2(math.sin(heading-heading_start),math.cos(heading-heading_start))
                extras=np.array([request,yaw_error,math.sin(2*math.pi*phase),math.cos(2*math.pi*phase),current_frequency,current_ratio],np.float32)
                inp=np.concatenate((obs.history[0,-1].numpy(),extras))[None].astype(np.float32)
                goal,h,cell=run.run(['targets','h_out','c_out'],{'obs':inp,'h_in':h,'c_in':cell});goal=goal[0]
            if desired!=mode:
                if not (mode in ('run','transition') and desired in ('run','transition')): anchor=last.copy();blend=6
                mode=desired
            if blend:
                weight=_smooth((7-blend)/6);goal=anchor+weight*(goal-anchor);blend-=1
            lower,upper=w.spec.command_ranges.T
            if goal.shape!=(18,) or not np.isfinite(goal).all() or np.any(goal<lower-1e-7) or np.any(goal>upper+1e-7): raise ValueError('invalid target')
            w.step(goal,observer=observe); obs.set_previous(goal);last=goal.copy(); outputs.append(goal.copy());commands.append(cmd.copy());modes.append(mode);phases.append(phase)
            if mode=='brake': brake_age+=1
            phase=(phase+POLICY_DT*(current_frequency if mode in ('run','transition') else 1.2))%1.
            view=copy.copy(trace); view.rows=trace.rows[-4:]; fault=first_safety_fault(view,w.spec)
            for row in view.rows:
                qq=row['qpos'][3:7]
                if 1-2*(qq[1]**2+qq[2]**2)<.65 or row['com'][2]<.18: fault={'solved_time_s':float(row['time']+.005),'reason':'fall'};break
            if fault: break
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'; break
    result={'id':str(start['id']),'scene':scene,'mass':mass,'hot':hot,'safe':False,'pass':False,'speed_m_s':None,
            'clean_streak':0,'clean_ratio':0.,'min_window_ratio':0.,'touchdown_hz':0.,'median_flight_ms':0.,'stop_pass':False,'costs':None,'legacy_speed_m_s':None,'run_complete':False,'legacy_alternating_flight_count':0,'first_failure':fault or ({'reason':error} if error else None)}
    if not trace.rows: return result
    a=trace.arrays(); n=len(a['time']); complete=n>=round((stop+6)/DT)
    safety=score_safety(trace,w.spec); result['safe']=bool(complete and safety['pass'] and not error and not fault)
    g=score_transfers(a,float(model.body_subtreemass[model.body('torso').id]),onset,min(stop,float(a['time'][-1]+DT)))
    result.update({k:g[k] for k in ('clean_streak','clean_ratio','min_window_ratio','touchdown_hz','median_flight_ms')})
    support=_support_diagnostics(a,np.asarray(foot_position),g['events'])
    result['support_diagnostics']=support
    bad=next((x for x in g['events'] if not x['clean']),None)
    if bad is not None: bad={**bad,'support':next((d for d in support if d['landing_index']==bad['landing_index']),None)}
    if bad is not None and (result['first_failure'] is None or (fault is not None and bad['time_s'] < fault.get('solved_time_s',float('inf')))): result['first_failure']={'reason':'bad_transfer',**bad}
    use=np.flatnonzero((a['time']>=onset+2-1e-8)&(a['time']<stop-1e-8))
    if len(use)>1 and a['time'][-1]>=stop-DT*1.01:
        theta=float(yaw(a['pre_qpos'][np.searchsorted(a['time'],onset),3:7])); direct=np.array([math.cos(theta),math.sin(theta)])
        xy=np.column_stack([np.interp([onset+2,stop],a['time'],a['com'][:,j]) for j in range(2)])
        dx=float((xy[1]-xy[0])@direct); actual=dx/(stop-onset-2)
        result['speed_m_s']=actual
        power=np.asarray(a['drive_positive_joint_power'])[use]; torque=np.asarray(a['drive_actual_joint_torque'])[use]; vel=a['qvel'][use][:,w.spec.qvel_adr]
        peak=np.maximum(np.asarray(a['drive_available_peak'])[use],1e-6)
        limits=np.array([j['speed_limit_rad_s'] for j in contract(mass)['joints']]);
        m=float(model.body_subtreemass[model.body('torso').id]); result['costs']=([abs(actual-speed),float(power.sum()*DT/(m*9.81*dx)),float(np.mean(np.abs(torque)/peak)),float(np.mean(np.abs(vel)/limits))] if dx>0 else None)
    result['legacy_speed_m_s']=result['speed_m_s']; result['run_complete']=bool(a['time'][-1]>=stop-DT*1.01 and (fault is None or fault.get('solved_time_s',0.)>=stop))
    result['legacy_alternating_flight_count']=len(flight_episodes(a,onset+2,min(onset+8,stop)))
    sr=score_stop(a,stop); result['stop_pass']=bool(sr['pass'])
    cov=coverage.report(float(a['time'][-1]+DT)); covered=scene=='flat' or _derived_rough_coverage(w,trace,coverage,a,onset,stop)
    cov['derived_full_rough_coverage']=bool(covered)
    result['pass']=bool(result['safe'] and result['stop_pass'] and covered and result['speed_m_s'] is not None and result['speed_m_s']>=speed-(0 if abs(speed-.70)<1e-9 else .05) and abs(result['speed_m_s']-speed)<=.05 and g['clean_ratio']>=.8 and g['min_window_ratio']>.5 and g['clean_streak']>=8 and duration_s>=60.)
    if not safety['pass'] and result['first_failure'] is None: result['first_failure']={'reason':'safety','details':safety}
    if result['first_failure'] is not None:
        moment=result['first_failure'].get('solved_time_s',result['first_failure'].get('time_s'))
        if moment is not None:
            sample_time=moment-DT if 'solved_time_s' in result['first_failure'] else moment
            i=min(int(np.searchsorted(a['time'],sample_time-1e-9)),len(a['time'])-1)
            ids=[j for j,n in enumerate(w.spec.names) if 'ankle' in n]
            prior=max(0,i-round(.2/DT)); side=int(np.argmax(a['foot_force'][i])); supports=(a['foot_force'][prior:i+1,side]>.5)&(a['foot_force'][prior:i+1,1-side]<=.5)
            spans=_spans(supports); start_index=prior+spans[-1][0] if spans else prior
            pseudo={'landing_index':i,'old':side,'support_start_index':start_index,'support_end_index':i,'clean':False}
            detail=_support_diagnostics(a,np.asarray(foot_position),[pseudo])
            result['first_failure']['support_telemetry']=detail[0] if detail else None
            result['first_failure']['ankle_telemetry']={'names':[w.spec.names[j] for j in ids], 'torque_nm':a['drive_actual_joint_torque'][i,ids].tolist(), 'qvel_rad_s':a['qvel'][i,w.spec.qvel_adr[ids]].tolist(), 'available_peak_nm':a['drive_available_peak'][i,ids].tolist()}
    result['terrain_coverage']=cov; result['stop']=sr;result['initial_seed']=int(start['seed']);result['actor_sha256']=digest(actor)
    if trace_path is not None:
        a.update(coverage.arrays());a['foot_height_world_m']=np.asarray(foot_height);a['foot_position']=np.asarray(foot_position);a['ctrl_targets']=np.asarray(outputs);a['ctrl_commands']=np.asarray(commands);a['ctrl_modes']=np.asarray(modes);a['ctrl_phase']=np.asarray(phases);a['initial_qpos']=q; a['initial_integration']=initial['integration']; a['initial_drive_json']=np.array(json.dumps(initial['drive'])); a['initial_steps']=np.array(initial['steps']); a['initial_mass']=np.array(mass); a['initial_hot']=np.array(hot); a['scene']=np.array(scene); write_npz(Path(trace_path),**a)
    return result


def replay_trace(trace_path):
    """Restore exact integration/drive state and independently replay saved controls."""
    with np.load(Path(trace_path),allow_pickle=False) as z: a={k:z[k].copy() for k in z.files}
    mass=str(a['initial_mass']); hot=bool(a['initial_hot']); scene=_scene(str(a['scene']))
    world=NativeWorld(mass,hot,model=terrain.load_terrain_model(mass,scene))
    world.restore({'mass':mass,'hot':hot,'integration':a['initial_integration'],
                   'drive':json.loads(str(a['initial_drive_json'])),'steps':int(a['initial_steps'])})
    trace=PoseTrace(world)
    for target in a['ctrl_targets']: world.step(target,observer=trace)
    b=trace.arrays(); fields=('time','qpos','qvel','pre_qpos','foot_force','clearance','com','actuator_force','drive_actual_joint_torque','drive_thermal')
    matches={key:bool(np.array_equal(a[key],b[key])) for key in fields}
    return {'pass':all(matches.values()),'equal':matches,'physics_steps':len(b['time']),
            'control_steps':len(a['ctrl_targets']),'trace_sha256':digest(Path(trace_path))}
