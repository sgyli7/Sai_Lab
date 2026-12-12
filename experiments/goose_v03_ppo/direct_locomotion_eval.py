"""Independent 264-observation direct-ONNX native CPU locomotion diagnostics.

One original standing start per requested mass/temperature/terrain corner. This
is a development screen, not a 20-start held-out release qualification.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import traceback
import numpy as np
import mujoco
from .plant import NativeWorld, POLICY_DT, digest, write_json, write_npz
from .policy import COMMAND_DIM, OBS_DIM
from .qualification import Actor, CMD, tracking
from .evaluate import RawTrace, score_safety, score_stop
from .gait_cycle_metrics import landing_events
from .gait_rhythm import terrain_starts
from .gait_landing_recovery import first_safety_fault
from .terrain import load_terrain_model, terrain_identity

CASES = ('light_cold', 'light_hot', 'heavy_cold', 'heavy_hot')
SCENES = ('flat', 'heldout-mild-0', 'heldout-moderate-0')


def orientation(q):
    w,x,y,z = q.T
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1.,1.))
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    return np.column_stack((roll,pitch,yaw))


def loaded_slip(positions, force):
    """Horizontal site path over consecutive samples loaded above 10 N."""
    displacement=np.linalg.norm(np.diff(positions[:,:,:2],axis=0),axis=2)
    loaded=(force[:-1]>10.) & (force[1:]>10.)
    return {'threshold_n':10.,'path_m_by_foot':(displacement*loaded).sum(axis=0).tolist(),
            'maximum_step_m_by_foot':np.max(np.where(loaded,displacement,0.),axis=0,initial=0.).tolist(),
            'note':'whole foot-center motion while loaded; includes compliant roll, not a material-point slip measurement'}


def attempt(job):
    actor_path,sha,folder,case,scene,speed,seconds,stop=job
    folder.mkdir(parents=True,exist_ok=True)
    mass,temp=case.split('_'); hot=temp=='hot'; trace=None; soles=[]; surface_load=[]; actions=[]; error=None
    contact_anchor=[];foot_origin=[];foot_rotation=[]
    result={'case':case,'scene_id':scene,'actor_sha256':sha,'command_speed_m_s':speed,
            'motion_requested_s':seconds,'stop_requested_s':stop,
            'scope':'single original-stand development diagnostic, not a full qualification'}
    try:
        model=load_terrain_model(mass,scene); world=NativeWorld(mass,hot,model=model)
        shift=terrain_starts([(mass,hot,scene)])[0]
        q=world.spec.stand.copy(); q[:3]+=shift; world.reset(qpos=q,qvel=np.zeros(model.nv))
        result.update(scene=terrain_identity(mass,scene,model),initial_qpos=q.tolist(),
                      terrain_start_shift_m=shift.tolist())
        actor=Actor(world,actor_path,sha)
        spec=actor.session.get_inputs()[0]
        if len(spec.shape)!=2 or spec.shape[-1]!=OBS_DIM or spec.type!='tensor(float)':
            raise ValueError(f'Expected float32 ONNX obs [N,{OBS_DIM}], got {spec.shape} {spec.type}')
        trace=RawTrace(world)
        terrain_ids={g for g in trace.surfaces if g!=trace.floor}
        def observer(w,before,record):
            trace(w,before,record)
            soles.append(trace.scratch.site_xpos[trace.sites].copy())
            load=np.zeros(2); anchor=np.zeros((2,3)); anchor_weight=np.zeros(2)
            origin=w.data.xpos[trace.feet].copy(); rotation=w.data.xmat[trace.feet].reshape(2,3,3).copy()
            for i in range(w.data.ncon):
                c=w.data.contact[i];g1,g2=map(int,c.geom)
                if g1 not in trace.surfaces and g2 not in trace.surfaces: continue
                first=g1 in trace.surfaces; other=g2 if first else g1
                body=int(model.geom_bodyid[other])
                if body not in trace.feet: continue
                wrench=np.zeros(6);mujoco.mj_contactForce(model,w.data,i,wrench)
                vertical=(wrench[:3]@c.frame.reshape(3,3))[2]*(1 if first else -1)
                side=trace.feet.index(body); vertical=max(0.,float(vertical))
                if g1 in terrain_ids or g2 in terrain_ids: load[side]+=vertical
                if vertical>0.:
                    anchor[side]+=vertical*((c.pos-origin[side]) @ rotation[side]);anchor_weight[side]+=vertical
            anchor=np.divide(anchor,anchor_weight[:,None],out=np.zeros_like(anchor),where=anchor_weight[:,None]>0)
            contact_anchor.append(anchor);foot_origin.append(origin);foot_rotation.append(rotation)
            surface_load.append(load)
        ticks=round((seconds+stop)/POLICY_DT)
        if abs(ticks*POLICY_DT-(seconds+stop))>1e-9 or abs(seconds/POLICY_DT-round(seconds/POLICY_DT))>1e-9:
            raise ValueError('motion and total durations must align to 20ms')
        for tick in range(ticks):
            command=np.zeros(COMMAND_DIM,np.float32)
            if tick*POLICY_DT < seconds-1e-9:
                command[CMD['velocity']]=1.;command[CMD['body_vx']]=speed
            else: command[CMD['stand']]=1.
            action=actor(command);world.step(action,observer=observer);actions.append(action.copy())
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        result['error_traceback']=traceback.format_exc(limit=8)
    result['error']=error
    if trace is not None and trace.rows:
        arrays=trace.arrays(); pos=np.asarray(soles); terrain=np.asarray(surface_load)
        arrays['sole_position']=pos; arrays['terrain_foot_force']=terrain
        anchors=np.asarray(contact_anchor); origins=np.asarray(foot_origin);rotations=np.asarray(foot_rotation)
        arrays['foot_contact_anchor_local']=anchors;arrays['foot_body_origin']=origins;arrays['foot_body_rotation']=rotations
        arrays['action_targets']=np.asarray(actions)
        write_npz(folder/'trace.npz',**arrays)
        result['trace_sha256']=digest(folder/'trace.npz')
        t=arrays['time']; q=arrays['pre_qpos']; angles=orientation(q[:,3:7]); initial_heading=float(angles[0,2]); heading=np.array([np.cos(initial_heading),np.sin(initial_heading)])
        use=(t>=min(2.,seconds/3.))&(t<seconds); ids=np.flatnonzero(use)
        motion_complete=t[-1]>=seconds-.005-1e-8
        if len(ids)>1:
            result['fixed_heading_com_speed_m_s']=float((arrays['com'][ids[-1],:2]-arrays['com'][ids[0],:2])@heading/(t[ids[-1]]-t[ids[0]]))
        else:result['fixed_heading_com_speed_m_s']=None
        relative=angles-angles[0]; result['peak_abs_roll_pitch_yaw_deg']=np.rad2deg(np.max(abs(relative),axis=0)).tolist()
        result['peak_abs_roll_pitch_yaw_from_level_deg']=np.rad2deg(np.max(abs(angles),axis=0)).tolist()
        result['loaded_foot_center_motion']=loaded_slip(pos,arrays['foot_force'])
        previous_world=origins[:-1]+np.einsum('nfij,nfj->nfi',rotations[:-1],anchors[:-1])
        current_world=origins[1:]+np.einsum('nfij,nfj->nfi',rotations[1:],anchors[:-1])
        point_movement=np.linalg.norm((current_world-previous_world)[:,:,:2],axis=2)
        loaded=(arrays['foot_force'][:-1]>10.)&(arrays['foot_force'][1:]>10.)
        result['loaded_sole_material_point_motion']={'threshold_n':10.,
            'path_m_by_foot':np.sum(np.where(loaded,point_movement,0.),axis=0).tolist(),
            'maximum_step_m_by_foot':np.max(np.where(loaded,point_movement,0.),axis=0,initial=0.).tolist(),
            'note':'Tracks the preceding solve force-weighted contact point fixed to its foot through the next pre-solve pose; includes compliance.'}
        result['peak_abs_actual_joint_torque_nm']={n:float(v) for n,v in zip(world.spec.names,np.max(np.abs(arrays['drive_actual_joint_torque']),axis=0))}
        result['safety']=score_safety(trace,world.spec); result['first_safety_fault']=first_safety_fault(trace,world.spec)
        result['tracking']=tracking(arrays,0.,seconds,(speed,0.,0.)) if motion_complete else {'pass':False,'reason':'incomplete motion'}
        result['stop']=score_stop(arrays,seconds) if stop>=4. else {'pass':False,'reason':'four-second stop required'}
        result['landing_events']=landing_events(arrays,pos,heading,0.,min(seconds,float(t[-1]+.005))) if len(t)>1 else []
        qualified=[e for e in result['landing_events'] if e['qualified']]
        result['qualified_landings_by_foot']={side:sum(e['foot']==side for e in qualified) for side in ('left','right')}
        fault=result['first_safety_fault']
        safe_end=min(seconds,float(t[-1]+.005),fault['solved_time_s']-.005 if fault else seconds)
        prefix_events=landing_events(arrays,pos,heading,0.,safe_end) if safe_end>.005 and len(t)>1 else []
        prefix_qualified=[event for event in prefix_events if event['qualified']]
        indices=np.flatnonzero(t<safe_end-1.e-9)
        prefix_speed=None
        if len(indices)>1:
            first,last=indices[[0,-1]]
            prefix_speed=float((arrays['com'][last,:2]-arrays['com'][first,:2])@heading/(t[last]-t[first]))
        result['safe_motion_prefix']={
            'duration_s':float(safe_end),'fixed_heading_com_speed_m_s':prefix_speed,
            'qualified_landings_by_foot':{side:sum(event['foot']==side for event in prefix_qualified)
                                          for side in ('left','right')},
        }
        rough_contact=(terrain>1.).any(axis=0) if len(terrain) else np.array([False,False])
        result['terrain_foot_support']={'required':scene!='flat','both_feet_observed_above_1n':bool(rough_contact.all()),
              'peak_n_by_foot':terrain.max(axis=0,initial=0.).tolist(),
              'note':'actual solved terrain-geom contact; original plane remains active'}
        result['unknown_ground_contact_samples']=int(np.count_nonzero(arrays['unknown_ground_contacts']))
        result['completed_s']=float(t[-1]+.005)
        result['development_screen_pass']=bool(error is None and result['safety']['pass'] and result['tracking']['pass']
              and result['stop']['pass'] and all(result['qualified_landings_by_foot'].values())
              and (scene=='flat' or rough_contact.all()))
    else:
        result['completed_s']=0.;result['development_screen_pass']=False
    write_json(folder/'report.json',result)
    print(case,scene,'pass',result['development_screen_pass'],'seconds',result['completed_s'],flush=True)
    return result


def safe_attempt(job):
    try:
        return attempt(job)
    except Exception as exc:
        _,sha,folder,case,scene,speed,seconds,stop=job
        folder.mkdir(parents=True,exist_ok=True)
        result={'case':case,'scene_id':scene,'actor_sha256':sha,'development_screen_pass':False,
                'error':f'{type(exc).__name__}: {exc}','error_traceback':traceback.format_exc(limit=8),
                'scope':'failed development diagnostic; partial trace retained if written'}
        write_json(folder/'report.json',result)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True,help='264-input, absolute-radian output ONNX')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--speed',type=float,default=.2)
    parser.add_argument('--seconds',type=float,default=6.)
    parser.add_argument('--stop',type=float,default=4.)
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    parser.add_argument('--scenes',nargs='+',default=list(SCENES))
    args=parser.parse_args()
    if not np.isfinite([args.speed,args.seconds,args.stop]).all() or args.seconds<=2 or args.stop<4:
        parser.error('finite speed, motion >2s and stop >=4s required')
    if args.checkpoint.suffix.lower()!='.onnx':parser.error('--checkpoint must be exported ONNX')
    args.out.mkdir(parents=True,exist_ok=True);sha=digest(args.checkpoint)
    jobs=[(args.checkpoint,sha,args.out/f'{case}__{scene}',case,scene,args.speed,args.seconds,args.stop)
          for case,scene in product(args.cases,args.scenes)]
    if args.workers==1: results=[safe_attempt(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn')) as pool:results=list(pool.map(safe_attempt,jobs))
    write_json(args.out/'summary.json',{'scope':'development diagnostics only; no 20-start release qualification',
        'actor_sha256':sha,'completed':len(results),'requested':len(jobs),'cases':results})
    print('reports',args.out/'summary.json',flush=True)
if __name__=='__main__':main()
