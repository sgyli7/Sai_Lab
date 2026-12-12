"""Independent native CPU diagnostic on a pinned compiled terrain scene.

This is one scenario, not a held-out reliability matrix or a release claim.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .plant import NativeWorld, POLICY_DT, digest, write_json, write_npz
from .terrain import load_terrain_model, terrain_identity
from .qualification import Actor, CMD
from .policy import COMMAND_DIM
from .evaluate import RawTrace, score_run, score_stop, score_safety, score_tracking


def run(actor, out, terrain_id, mass, hot, task, duration, speed):
    model=load_terrain_model(mass,terrain_id)
    world=NativeWorld(mass,hot,model=model)
    source=terrain_identity(mass,terrain_id,model)
    actor_hash=digest(actor); policy=Actor(world,actor,actor_hash); trace=RawTrace(world)
    # Four seconds after motion are required by the independent stop criterion.
    if abs(duration/POLICY_DT-round(duration/POLICY_DT))>1e-8:
        raise ValueError('Duration must align to 20 ms command period')
    steps=round((duration+4.)/POLICY_DT); failure=None
    for i in range(steps):
        command=np.zeros(COMMAND_DIM,np.float32)
        if i*POLICY_DT<duration:
            command[CMD['velocity']]=1.;command[CMD['body_vx']]=speed
        else:
            command[CMD['stand']]=1.
        try:
            targets=policy(command);world.step(targets,observer=trace)
        except Exception as e:
            failure=f'{type(e).__name__}: {e}';break
        if any(x['forbidden_force']>.5 for x in trace.rows[-4:]):
            failure='forbidden ground support exceeded 0.5 N';break
    out.mkdir(parents=True,exist_ok=True)
    result={'scope':'single terrain diagnostic; not full held-out reliability qualification',
            'terrain':source,'actor_sha256':actor_hash,'mass':mass,'hot':hot,
            'task':task,'speed_command_m_s':speed,'duration_requested_s':duration,
            'completed_s':float(world.data.time),'error':failure,'physics_samples':len(trace.rows)}
    if trace.rows:
        arrays=trace.arrays();write_npz(out/'trace.npz',**arrays)
        result['safety']=score_safety(trace,world.spec)
        result['unknown_ground_contact_samples']=int(np.count_nonzero(arrays['unknown_ground_contacts']))
        result['minimum_sole_clearance_m']=float(arrays['clearance'].min())
        result['stop']=score_stop(arrays,duration)
        if task=='run': result['motion']=score_run(arrays,onset=0.)
        else:
            subset={k:v[arrays['time']<duration] for k,v in arrays.items()}
            heading=float(2*np.arctan2(world.spec.stand[6],world.spec.stand[3]))
            result['motion']=score_tracking(subset,speed*np.array([np.cos(heading),np.sin(heading)]))
    result['pass']=bool(failure is None and result.get('safety',{}).get('pass')
                        and result.get('motion',{}).get('pass') and result.get('stop',{}).get('pass'))
    write_json(out/'report.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scene',default='heldout-mild-0');p.add_argument('--mass',choices=('light','heavy'),default='light')
    p.add_argument('--hot',action='store_true');p.add_argument('--task',choices=('walk','run'),required=True)
    p.add_argument('--duration',type=float,default=60.);p.add_argument('--speed',type=float)
    a=p.parse_args(); speed=a.speed if a.speed is not None else (.4 if a.task=='walk' else .7)
    r=run(a.actor,a.out,a.scene,a.mass,a.hot,a.task,a.duration,speed)
    print(f"{a.out/'report.json'}: {'PASS' if r['pass'] else 'FAIL'} ({r['completed_s']:.2f} s)",flush=True)

if __name__=='__main__': main()
