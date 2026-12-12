"""Independent native MuJoCo trace collection and conservative scoring.

All contacts and drive records are sampled after every actual physics step; foot
clearance is evaluated from the configuration immediately before that solve.
Missing channels fail closed, and every attempt is retained by callers.
"""
from __future__ import annotations
import math
import numpy as np
import mujoco

DT = .005

def _name(model, kind, i):
    return mujoco.mj_id2name(model, kind, i) or ''

def _id(model, kind, name):
    i = mujoco.mj_name2id(model, kind, name)
    if i < 0:
        raise ValueError('missing geometry identifier: ' + name)
    return i

def _yaw(q):
    w,x,y,z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

def _wrap(x):
    return (x + np.pi) % (2*np.pi) - np.pi

class RawTrace:
    """Collect raw solved forces, pre-solve geometry and drive diagnostics."""
    def __init__(self, world):
        self.m = world.model
        self.scratch = mujoco.MjData(self.m)
        self.rows = []
        self.floor = _id(self.m, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
        self.surfaces = frozenset(g for g in range(self.m.ngeom)
                                  if self.m.geom_bodyid[g] == 0 and
                                  (_name(self.m,mujoco.mjtObj.mjOBJ_GEOM,g) == 'ground' or
                                   _name(self.m,mujoco.mjtObj.mjOBJ_GEOM,g).startswith(('terrain_', 'r3_terrain_'))))
        self.rough = len(self.surfaces) > 1
        if self.rough:
            from .terrain import ground_heights, surface_geom_ids
            if self.surfaces != surface_geom_ids(self.m):
                raise ValueError('Ground-height provider does not cover every recognized surface')
            if any(self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_HFIELD
                   for g in self.surfaces if g != self.floor):
                raise ValueError('Ground-height provider only supports pinned heightfields')
            self.ground_heights = ground_heights
        self.feet = [_id(self.m, mujoco.mjtObj.mjOBJ_BODY, s+'_ankle_roll') for s in ('left','right')]
        self.torso = _id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'torso')
        self.sites = [_id(self.m, mujoco.mjtObj.mjOBJ_SITE, s+'_foot_center') for s in ('left','right')]
        self.foot_geoms = [[_id(self.m,mujoco.mjtObj.mjOBJ_GEOM,suffix) for suffix in
                            (s+'_flat_rounded_sole',s+'_shoe_heel',s+'_shoe_forefoot')]
                           for s in ('left','right')]
        self.foot_mesh = {}
        for g in sum(self.foot_geoms, []):
            mesh=self.m.geom_dataid[g]; begin=self.m.mesh_vertadr[mesh]
            self.foot_mesh[g]=self.m.mesh_vert[begin:begin+self.m.mesh_vertnum[mesh]].copy()
        if any(not gs for gs in self.foot_geoms):
            raise ValueError('feet must have geometry')

    def __call__(self, world, pre_qpos, record):
        m,d = self.m,world.data
        self.scratch.qpos[:] = pre_qpos
        mujoco.mj_forward(m,self.scratch)
        pads = np.zeros((2,2)); foot_force = np.zeros(2); forbidden = 0.; self_penetration = 0.
        unknown_ground_force = 0.; unknown_ground_contacts = 0
        for i in range(d.ncon):
            c = d.contact[i]; g1,g2 = map(int,c.geom)
            raw = np.zeros(6); mujoco.mj_contactForce(m,d,i,raw)
            force = raw[:3] @ c.frame.reshape(3,3)
            world1,world2 = m.geom_bodyid[g1] == 0, m.geom_bodyid[g2] == 0
            if g1 not in self.surfaces and g2 not in self.surfaces:
                if world1 or world2:
                    unknown_ground_contacts += 1
                    fz = (1 if world1 else -1) * force[2]
                    unknown_ground_force += max(0.,fz)
                    forbidden += max(0.,fz)
                else:
                    self_penetration = min(self_penetration,float(c.dist))
                continue
            ground_first = g1 in self.surfaces
            other = g2 if ground_first else g1
            fz = (1 if ground_first else -1) * force[2]
            body = int(m.geom_bodyid[other])
            if body not in self.feet:
                forbidden += max(0.,fz); continue
            side = self.feet.index(body); foot_force[side] += fz
            label = _name(m,mujoco.mjtObj.mjOBJ_GEOM,other)
            local_x = (c.pos-d.site_xpos[self.sites[side]]) @ d.xmat[body].reshape(3,3)[:,0]
            front = 'forefoot' in label or ('heel' not in label and local_x >= 0.)
            pads[side,int(front)] += fz
        # Solved-contact geometry and COM are the same pre-step configuration.
        ground=d.geom_xpos[self.floor,2]
        if self.rough:
            clearance=[]
            for gs in self.foot_geoms:
                points=np.concatenate([self.foot_mesh[g] @ d.geom_xmat[g].reshape(3,3).T
                                       + d.geom_xpos[g] for g in gs],axis=0)
                heights=self.ground_heights(m,points[:,:2])
                clearance.append(float(np.min(points[:,2]-heights)))
        else:
            clearance=[min(float((self.foot_mesh[g] @ d.geom_xmat[g,6:9]).min()
                                  +d.geom_xpos[g,2]-ground) for g in gs) for gs in self.foot_geoms]
        tilts=[]
        for b in self.feet:
            up=d.xmat[b].reshape(3,3)[:,2]
            tilts.append(math.degrees(math.acos(float(np.clip(up[2],-1,1)))))
        rec = dict(record) if isinstance(record,dict) else vars(record).copy()
        self.rows.append(dict(time=float(record['time']),qpos=d.qpos.copy(),qvel=d.qvel.copy(),
                              pre_qpos=np.array(pre_qpos,copy=True),pads=pads,foot_force=foot_force,
                              clearance=np.array(clearance),shoe_tilt=np.array(tilts),
                              forbidden_force=forbidden,self_penetration=self_penetration,
                              unknown_ground_force=unknown_ground_force, unknown_ground_contacts=unknown_ground_contacts,drive=rec,
                              actuator_force=d.actuator_force.copy(),com=d.subtree_com[self.torso].copy()))

    def arrays(self):
        if not self.rows: raise ValueError('empty trace')
        out = {k:np.asarray([r[k] for r in self.rows]) for k in self.rows[0] if k != 'drive'}
        for k in self.rows[0]['drive']:
            if k == 'power':
                for subkey in self.rows[0]['drive'][k]:
                    out['drive_power_'+subkey] = np.asarray([r['drive'][k][subkey] for r in self.rows])
            else:
                out['drive_'+k] = np.asarray([r['drive'][k] for r in self.rows])
        return out

def flight_episodes(trace, start=2., end=8., force_threshold=.5, clearance_threshold=0.):
    """Count once per actual transfer between opposite single supports.

    Keep every contiguous clearance fragment. A brief contact or loss of
    geometric clearance inside the same support transfer is not another stride.
    """
    a=trace.arrays() if isinstance(trace,RawTrace) else trace
    t=a['time']; f=a['foot_force']; c=a['clearance']
    valid=(a['forbidden_force']<=force_threshold)&(a['self_penetration']>=-1e-6)
    air=(f.max(axis=1)<=force_threshold)&(c.min(axis=1)>clearance_threshold)&valid
    edges=np.flatnonzero(np.diff(np.r_[False,air,False].astype(int)))
    single=np.where((f[:,0]>force_threshold)&(f[:,1]<=force_threshold),0,
                    np.where((f[:,1]>force_threshold)&(f[:,0]<=force_threshold),1,-1))
    single=np.where(valid,single,-1)
    supported=np.flatnonzero(single>=0)
    switches={}
    for lo,hi in zip(edges[::2],edges[1::2]):
        if lo==0 or hi==len(t) or t[lo]<start-1e-9 or t[hi-1]>end+1e-9: continue
        i=np.searchsorted(supported,lo)
        j=np.searchsorted(supported,hi)
        if i==0 or j==len(supported): continue
        x,y=supported[i-1],supported[j]
        if (single[x]==single[y] or t[lo]-t[x]>.080+1e-9 or t[y]-t[hi-1]>.080+1e-9
                or not valid[x:y+1].all()): continue
        fragment={'start_s':float(t[lo]),'end_s':float(t[hi-1]),'samples':int(hi-lo),
                  'min_clearance_m':float(c[lo:hi].min()),'max_force_n':float(f[lo:hi].max())}
        switches.setdefault((x,y),[]).append(fragment)
    episodes=[]
    for (x,y),fragments in switches.items():
        longest=max(fragments,key=lambda fragment:fragment['samples'])
        episodes.append({**longest,'air_fragments':fragments,'support_before':int(single[x]),
                         'support_after':int(single[y]),'support_before_s':float(t[x]),
                         'support_after_s':float(t[y])})
    return episodes

def score_run(trace, speed=.70, min_duration=60., flights=3, onset=0.):
    a=trace.arrays() if isinstance(trace,RawTrace) else trace
    t=a['time']; q=a['pre_qpos'] if 'pre_qpos' in a else a['qpos']; com=a['com']
    if t[0]>onset+DT or t[-1]<onset+min_duration-DT*1.01:
        return {'pass':False,'reason':'insufficient duration'}
    heading=_yaw(q[np.argmin(abs(t-onset)),3:7]); direction=np.array([math.cos(heading),math.sin(heading)])
    begin=onset+2.; end=onset+min_duration
    xy=np.column_stack([np.interp([begin,end],t,com[:,i]) for i in range(2)])
    velocity=float((xy[1]-xy[0])@direction/(end-begin))
    episodes=flight_episodes(a,onset+2,min(onset+8,end))
    sustained_episodes=flight_episodes(a,begin,end)
    flight_windows=[]
    for start in np.arange(begin,end-1.e-8,6.):
        stop=min(float(start)+6.,end)
        if stop-start<2.-1.e-8:
            continue
        count=sum(start-1.e-8<=episode['start_s']<stop-1.e-8 for episode in sustained_episodes)
        flight_windows.append({'start_s':float(start),'end_s':stop,'alternating_flights':int(count)})
    sustained=bool(flight_windows and all(window['alternating_flights']>0 for window in flight_windows))
    use=(t>=onset)&(t<=end); bad_force=float(a['forbidden_force'][use].max())
    # Later windows describe continuity; the acceptance gate specifies only
    # three true alternating flights in the fixed first 2--8 second window.
    ok=bool(velocity>=speed and len(episodes)>=flights and bad_force<=.5
            and a['self_penetration'][use].min()>=-1e-6)
    return {'pass':ok,'speed_m_s':velocity,'duration_s':float(t[-1]-t[0]+DT),
            'heading_rad':heading,'flight_episodes':episodes,'sustained_flight':sustained,
            'flight_windows':flight_windows,'forbidden_force_peak_n':bad_force}

def score_squat(trace, standing_shell_z, abdomen_clearance=None):
    a=trace.arrays() if isinstance(trace,RawTrace) else trace
    q=a['qpos']; com=a['com'][:,2]; drop=standing_shell_z-q[:,2]
    good=(com>=.190)&(com<=.205)&(drop>=.190)&(drop<=.200)&(a['pads'].min(axis=(1,2))>1)&(a['shoe_tilt'].max(axis=1)<=1)
    if abdomen_clearance is None: good[:]=False
    else: good &= np.asarray(abdomen_clearance)>=.040
    edges=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
    longest=int(max((hi-lo for lo,hi in zip(edges[::2],edges[1::2])),default=0))
    return {'pass':longest>=400 and float(a['forbidden_force'].max())<=.5,
            'longest_valid_substeps':longest,'abdomen_measured':abdomen_clearance is not None,
            'com_height_range_m':[float(com.min()),float(com.max())],
            'shell_drop_range_m':[float(drop.min()),float(drop.max())]}

def score_tracking(trace, command_xy, command_yaw_rate=0., max_position_error=.05, max_rate_error=.1):
    a=trace.arrays() if isinstance(trace,RawTrace) else trace
    q=a.get('pre_qpos',a['qpos']); t=a['time']; cmd=np.asarray(command_xy,float); com=a['com'][:,:2]
    if cmd.shape!=(2,): raise ValueError('command_xy must be length 2')
    if len(t)<3 or t[-1]-t[0]<1.: return {'pass':False,'reason':'insufficient tracking duration'}
    yaw=np.unwrap(np.array([_yaw(v[3:7]) for v in q])); elapsed=t-t[0]
    use=elapsed>=min(2.,(t[-1]-t[0])/2); idx=np.flatnonzero(use)
    duration=t[idx[-1]]-t[idx[0]]
    actual=(com[idx[-1]]-com[idx[0]])/duration
    rate=(yaw[idx[-1]]-yaw[idx[0]])/duration
    speed_error=float(np.linalg.norm(actual-cmd)); yaw_rate_error=float(abs(rate-command_yaw_rate))
    yaw_error=float(np.max(np.abs(_wrap(yaw[idx]-yaw[0]-elapsed[idx]*command_yaw_rate))))
    speed=np.linalg.norm(cmd); disp=com[idx[-1]]-com[idx[0]]
    alignment=float(disp@cmd/(np.linalg.norm(disp)*speed)) if speed>1e-9 and np.linalg.norm(disp)>1e-9 else None
    drift=float(np.max(np.abs((com[idx]-com[idx[0]])@np.array([-cmd[1],cmd[0]])/speed))) if speed>1e-9 else float(np.max(np.linalg.norm(com[idx]-com[idx[0]],axis=1)))
    support=bool(np.all(a['foot_force'][idx].max(axis=1)>.5))
    ok=(speed_error<=max_position_error and yaw_rate_error<=max_rate_error and drift<=.015
        and (alignment is None or alignment>=.99) and support and a['forbidden_force'].max()<=.5
        and a['self_penetration'].min()>=-1e-6)
    return {'pass':bool(ok),'steady_speed_error_m_s':speed_error,'actual_velocity_m_s':actual.tolist(),
            'max_yaw_rate_error_rad_s':yaw_rate_error,'max_wrapped_yaw_error_rad':yaw_error,
            'alignment':alignment,'lateral_drift_m':drift,'continuous_foot_support':support}

def reliability(attempts, required=18, total=20):
    return {'pass':len(attempts)==total and sum(bool(x.get('pass')) for x in attempts)>=required,
            'passed':sum(bool(x.get('pass')) for x in attempts),'total':len(attempts),
            'required':required,'attempts':attempts}

def score_safety(trace, spec):
    """Check all substeps against ROM, official drive power and actuator evidence."""
    if not isinstance(trace, RawTrace) or not trace.rows:
        return {'pass':False,'reason':'raw drive records required'}
    a=trace.arrays()
    pre=a['pre_qpos'][:,spec.qpos_adr]
    post=a['qpos'][:,spec.qpos_adr]
    limits=np.asarray(spec.hard_ranges)
    pre_excess=float(np.maximum(limits[:,0]-pre,pre-limits[:,1]).max())
    post_excess=float(np.maximum(limits[:,0]-post,post-limits[:,1]).max())
    excess=max(pre_excess,post_excess)
    records=[r['drive'] for r in trace.rows]
    required=('actual_joint_torque','positive_joint_power','thermal','available_peak')
    missing=sorted({k for r in records for k in required if k not in r})
    if missing:
        return {'pass':False,'reason':'missing official drive fields','missing':missing,
                'joint_range_excess_rad':float(max(0,excess))}
    power=max(float(np.sum(np.asarray(r['positive_joint_power']))) for r in records)
    finite=(np.isfinite(pre).all() and np.isfinite(post).all()
            and all(np.isfinite(np.asarray(r[k],dtype=float)).all() for r in records for k in required))
    thermal=max(float(np.max(np.asarray(r['thermal']))) for r in records)
    readback=max(float(np.max(np.abs(np.asarray(r['actual_joint_torque'])-row['actuator_force']))) for r,row in zip(records,trace.rows))
    return {'pass':bool(finite and excess<=.001 and power<=750 and readback<=1e-5
                        and a['forbidden_force'].max()<=.5 and a['self_penetration'].min()>=-1e-6),
            'joint_range_excess_rad':float(max(0,excess)),'positive_power_peak_w':power,
            'pre_solve_range_excess_rad':max(0.,pre_excess),'post_solve_range_excess_rad':max(0.,post_excess),
            'thermal_peak':thermal,'torque_readback_max_error':readback,
            'forbidden_ground_force_peak_n':float(a['forbidden_force'].max()),
            'self_penetration_min_m':float(a['self_penetration'].min())}

def make_starts(spec, count=20, split='heldout'):
    """Deterministic, disjoint perturbations of heading and actual joint positions.

    These are proposals, not certified support poses: reset and contact evidence
    must be checked on the live world, and rejected proposals must be recorded.
    """
    if split not in ('development','heldout'): raise ValueError('unknown split')
    rng=np.random.default_rng(92731 if split=='heldout' else 12731)
    limits=np.asarray(spec.hard_ranges); out=[]
    for i in range(count):
        q=np.asarray(spec.stand,dtype=float).copy()
        yaw=rng.uniform(-np.pi,np.pi); q[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
        q[spec.qpos_adr]=np.clip(q[spec.qpos_adr]+rng.uniform(-.012,.012,len(spec.qpos_adr)),
                                 limits[:,0]+.001,limits[:,1]-.001)
        q[0:2]+=rng.uniform(-.01,.01,2)
        out.append({'id':f'{split}-{i:02d}','qpos':q,'heading_rad':float(yaw)})
    return out

def score_stop(trace, stop_time):
    a=trace.arrays() if isinstance(trace,RawTrace) else trace
    t=a['time']; com=a['com'][:,:2]
    if t[0]>stop_time or t[-1]<stop_time+4-DT*1.01:
        return {'pass':False,'reason':'missing full four-second stop observation'}
    velocity=np.gradient(com,t,axis=0); at=stop_time+1
    v=np.array([np.interp(at,t,velocity[:,j]) for j in range(2)])
    origin=np.array([np.interp(at,t,com[:,j]) for j in range(2)])
    selected=(t>=at)&(t<=stop_time+4)
    drift=float(np.linalg.norm(com[selected]-origin,axis=1).max(initial=0.))
    speed=float(np.linalg.norm(v))
    return {'pass':bool(speed<=.04 and drift<=.05),'speed_at_1s_m_s':speed,
            'max_distance_after_1s_m':drift,'observation_s':4.}

def diagnostics(trace):
    a=trace.arrays() if isinstance(trace,RawTrace) else trace
    t=a['time']; q=a['qpos']; q0=q[0]; heading=_yaw(q0[3:7]);
    d=q[-1,:2]-q0[:2]; direction=np.array([np.cos(heading),np.sin(heading)])
    elapsed=max(float(t[-1]-t[0]),DT)
    up=np.array([1-2*(v[1]**2+v[2]**2) for v in q[:,3:7]])
    return {'duration_s':float(t[-1]-t[0]+DT),'forward_m_s':float(d@direction/elapsed),
            'lateral_m_s':float(d@np.array([-direction[1],direction[0]])/elapsed),
            'min_torso_upright':float(up.min()),'min_com_height_m':float(a['com'][:,2].min()),
            'max_forbidden_force_n':float(a['forbidden_force'].max()),
            'flight_episodes_first_6s':flight_episodes(a,t[0],t[0]+6)}
