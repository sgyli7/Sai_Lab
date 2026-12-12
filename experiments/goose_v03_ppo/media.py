"""Render actual MuJoCo states at their recorded times, without retiming."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco
from .plant import PHYSICS_DT, SUBSTEPS, load_model


def render(trace, output, mass, condition, label="Teacher replay", fps=25, width=480, height=480, scene="flat"):
    source=np.load(trace,allow_pickle=False); q=np.asarray(source['qpos'])
    if 'time' in source:
        t=np.asarray(source['time'],float)
    elif 'time_s' in source:
        t=np.asarray(source['time_s'],float)
    elif len(q)==len(source.get('targets',[]))+1:
        t=np.arange(len(q))*.02
    else:
        raise ValueError('Trace requires explicit time or recognizable teacher qpos/targets')
    if ('contact_time' in source and len(q)==SUBSTEPS*len(source.get('targets',[]))+1
            and len(t)>1 and t[0]==t[1]
            and np.array_equal(t[1:],source['contact_time'])):
        # The trace starts at the initial state, then stores integrated poses
        # beside each solve's input time. Render each pose on its output clock.
        t=np.r_[t[0],t[1:]+PHYSICS_DT]
    if q.ndim!=2 or q.shape[1]!=27 or len(t)!=len(q) or np.any(np.diff(t)<=0):
        raise ValueError('Invalid qpos/time trace')
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    # This separately loaded model is used only for display, never simulation.
    if scene == 'flat':
        model=load_model(mass)
    else:
        from .terrain import load_terrain_model
        model=load_terrain_model(mass, scene)
        # The 96 m terrain inflates the automatically computed scene extent,
        # moving MuJoCo's near clipping plane through this close-up subject.
        # Set a display-only extent; geometry and heightfield remain unchanged.
        model.stat.extent = 2.0
    count=0
    for g in range(model.ngeom):
        name=model.geom(g).name or ''
        if model.geom_bodyid[g] == 0 or name.startswith('vis_'): continue
        count+=1; model.geom_group[g]=3
        body=model.body(model.geom_bodyid[g]).name or ''
        if body=='torso': color=(.14,.40,.82,1.)
        elif body.startswith(('neck','head','beak')): color=(.55,.32,.76,1.)
        elif 'ankle' in body: color=(.10,.68,.65,1.)
        else: color=(.69,.43,.22,1.)
        model.geom_rgba[g]=color
    if count!=45: raise ValueError(f'Expected 45 collision geoms, found {count}')
    data=mujoco.MjData(model)
    renderer=mujoco.Renderer(model,height=height,width=width)
    options=mujoco.MjvOption(); options.geomgroup[:]=0; options.geomgroup[0]=1; options.geomgroup[3]=1
    cams=[]
    for az in (90,135):
        cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth=az; cam.elevation=-12; cam.distance=1.45; cams.append(cam)
    try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    except OSError: font=ImageFont.load_default()
    cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width*2}x{height}',
         '-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',str(output)]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    duration=float(t[-1]-t[0]); n=int(np.ceil(duration*fps-1e-8))
    cover=None
    try:
        for i in range(n):
            elapsed=min(i/fps,duration); sample=t[0]+elapsed
            j=int(np.searchsorted(t,sample,side='right')-1); j=np.clip(j,0,len(t)-1)
            # Forward kinematics at the nearest prior source state; never invent dynamics.
            data.qpos[:]=q[j]; mujoco.mj_forward(model,data)
            panels=[]
            for cam in cams:
                cam.lookat[:]=[data.qpos[0],data.qpos[1],.34]
                renderer.update_scene(data,camera=cam,scene_option=options)
                panels.append(renderer.render().copy())
            img=Image.fromarray(np.concatenate(panels,axis=1)); draw=ImageDraw.Draw(img)
            draw.rectangle((0,0,width*2,39),fill=(10,14,20))
            draw.text((12,9),f'{label} / {mass} / {condition}  |  {elapsed:05.2f} s',font=font,fill='white')
            process.stdin.write(img.tobytes())
            if cover is None or abs(elapsed-duration*.5)<.5/fps: cover=img.copy()
        process.stdin.close(); code=process.wait()
        if code: raise RuntimeError(f'ffmpeg exited {code}')
        cover.save(output.with_suffix('.jpg'),quality=92)
    finally:
        renderer.close()
        if process.poll() is None:
            process.kill(); process.wait()
    receipt={'source':str(Path(trace).resolve()),'source_sha256':hashlib.sha256(Path(trace).read_bytes()).hexdigest(),
             'qpos_sha256':hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest(),
             'mass':mass,'condition':condition,'label':label,'scene':scene,'collision_geometries':count,
             'rendered_frames':n,'fps':fps,'source_duration_s':duration}
    output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f'{output} ({n} frames, {duration:.3f} s source)\n{output.with_suffix(".jpg")}\nqpos sha256 {receipt["qpos_sha256"]}',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--trace',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--label',default='Teacher replay'); p.add_argument('--mass',choices=('light','heavy'),required=True); p.add_argument('--condition',choices=('cold','hot'),required=True)
    p.add_argument('--scene',default='flat',help='Pinned terrain id (default: flat)')
    a=p.parse_args(); render(a.trace,a.output,a.mass,a.condition,a.label,scene=a.scene)

if __name__=='__main__': main()
