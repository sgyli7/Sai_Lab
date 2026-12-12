"""Fit a small symmetric feedback policy by shooting through the unmodified native drive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import mujoco
import numpy as np

from .plant import NativeWorld, POLICY_DT, write_json


# Start well inside the official joint ranges, with both soles flat.
IDLE = np.array([0., .015, -.012, 0., 0., 0., 0., 0., -.105, .165, -.058, 0.,
                 0., 0., .105, -.165, .058, 0.])
NAMES = ("period", "load_phase", "push_width", "depth", "stretch", "tuck", "land",
         "hip_load", "push_sweep", "land_reach", "push_toe", "tuck_toe",
         "pitch_gain", "gyro_gain", "velocity_foot", "roll_gain", "pitch_trim")
LOW = np.array([.44,.22,.055,.68,.07,.40,.18,.59,-.27,-.27,-.40,-.25,.08,.005,-.3,.05,-.22])
HIGH = np.array([1.04,.53,.24,1.78,.55,1.65,1.,.90,.55,.40,.65,.28,2.1,.30,.6,1.6,.22])
MEAN = np.array([.72,.40,.12,1.19,.19,.92,.40,.74,.14,.065,.25,.04,.85,.09,.16,.5,.035])


def pose_knots(p):
    period, load, push, depth, stretch, tuck, land, ratio, sweep, reach, toe, lift_toe = p[:12]
    knee = np.array([land, depth, stretch, tuck, land])
    hip = np.array([-.66*land+reach, -ratio*depth, -.60*stretch-sweep, -.67*tuck+reach, -.66*land+reach])
    ankle = -(hip+knee) + np.array([.02, .01, -toe, lift_toe, .02])
    phase = np.array([0., load, load+push, (1.+load+push)*.5, 1.])
    return phase, np.column_stack((hip, knee, ankle))


def pattern(p, knots, u, obs, previous, moving, lower, upper):
    up, gyro, velocity = obs[:3], obs[3:6], obs[6:9]
    pitch = math.atan2(-up[0], up[2])
    roll = math.atan2(up[1], up[2])
    base = IDLE.copy()
    if moving:
        breaks, vectors = knots
        i = min(int(np.searchsorted(breaks[1:], u, side="right")), 3)
        mix = (u-breaks[i])/(breaks[i+1]-breaks[i])
        mix = mix*mix*(3-2*mix)
        hip, knee, ankle = vectors[i] + mix*(vectors[i+1]-vectors[i])
        hip += np.clip(p[14]*(velocity[0]-.30), -.24,.24)
        ankle += np.clip(p[12]*(p[16]-pitch)-p[13]*gyro[1], -.60,.60)
        roll_fix = np.clip(-p[15]*roll-.04*gyro[0], -.26,.26)
        base[[8,9,10]] = (hip,knee,ankle)
        base[[14,15,16]] = -base[[8,9,10]]
        gain = .80
    else:
        balance = np.clip(-.9*pitch-.09*gyro[1],-.30,.30)
        base[10] += balance
        base[16] -= balance
        roll_fix = np.clip(-.5*roll-.04*gyro[0],-.20,.20)
        gain = .26
    base[11] = base[17] = roll_fix
    return np.clip(previous+gain*(np.clip(base,lower,upper)-previous),lower,upper)


def sense(w):
    quat = w.data.qpos[3:7]
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    rot = mat.reshape(3,3)
    return np.r_[rot[2], w.data.qvel[3:6], rot.T@w.data.qvel[:3]]


class NativeSearch:
    def __init__(self, mass="light", hot=False):
        self.world = w = NativeWorld(mass, hot)
        self.lower, self.upper = w.spec.command_ranges.T
        self.body_side = {}
        self.geometries = []
        for side_i, side in enumerate(("left","right")):
            self.body_side[w.model.body(side+"_ankle_roll").id] = side_i
            foot = []
            for suffix in ("flat_rounded_sole","shoe_heel","shoe_forefoot"):
                g = w.model.geom(side+"_"+suffix).id
                mesh = w.model.geom_dataid[g]
                begin = w.model.mesh_vertadr[mesh]
                vertices = w.model.mesh_vert[begin:begin+w.model.mesh_vertnum[mesh]].copy()
                foot.append((g,vertices))
            self.geometries.append(foot)
        self.ground = w.model.geom("ground").id
        previous = w.spec.neutral.copy()
        for _ in range(100):
            previous = pattern(MEAN, None, 0, sense(w), previous, False,self.lower,self.upper)
            w.step(previous)
        self.idle = w.snapshot()
        self.idle_previous = previous.copy()

    def record(self, w, before, drive):
        d,m = w.data,w.model
        force = [0.,0.]
        other = 0.
        penetration = 0.
        for contact in d.contact:
            g1,g2 = map(int,contact.geom)
            adr = contact.efc_address
            if adr < 0: continue
            if g1 != self.ground and g2 != self.ground:
                penetration = min(penetration,contact.dist)
                continue
            geom = g2 if g1 == self.ground else g1
            side = self.body_side.get(m.geom_bodyid[geom])
            load = max(float(d.efc_force[adr]), 0.)
            if side is None: other += load
            else: force[side] += load
        clearance = 0.
        if max(force) <= .5:
            clearance = min(float((v @ d.geom_xmat[g,6:9]).min() + d.geom_xpos[g,2]-d.geom_xpos[self.ground,2])
                            for gs in self.geometries for g,v in gs)
        x,y,z = d.subtree_com[1]
        joint = d.qpos[w.spec.qpos_adr]
        lo,hi = w.spec.hard_ranges.T
        excess = max(0.,np.max(lo-joint),np.max(joint-hi))
        self.rows.append((d.time, x,y,z, *force, clearance, d.xmat[1,8], excess, other, penetration))

    def evaluate(self, p, cycles, stop_s, active_s=None, focus=False):
        w = self.world
        w.restore(self.idle)
        previous = self.idle_previous.copy()
        self.rows = []
        knots = pose_knots(p)
        move_ticks = round((active_s if active_s else cycles*p[0])/POLICY_DT)
        cycles = max(1, round(move_ticks*POLICY_DT/p[0]))
        total = move_ticks + round(stop_s/POLICY_DT)
        for it in range(total):
            moving = it < move_ticks
            previous = pattern(p, knots, (it*POLICY_DT/p[0])%1., sense(w),
                               previous, moving,self.lower,self.upper)
            w.step(previous, self.record)
            r = self.rows[-1]
            if r[7] < .65 or r[3]<.16 or r[9]>5. or r[10]<-.01: break
        a = np.asarray(self.rows)
        active = a[:move_ticks*4]
        air = (active[:,4:6].max(1)<=.5)&(active[:,6]>0)
        cut = np.flatnonzero(np.diff(np.r_[False,air,False].astype(int)))
        flights = []
        for lo, hi in zip(cut[::2],cut[1::2]):
            pre=active[max(0,lo-20):lo,4:6]
            post=active[hi:min(hi+22,len(active)),4:6]
            take=bool(len(pre) and (pre.min(1)>5).any())
            land=bool(len(post) and (post.min(1)>5).any())
            flights.append((lo,hi,(hi-lo)*.005,float(active[lo:hi,6].max()),
                            float(active[hi-1,1]-active[lo,1]),take,land))
        per_cycle=np.zeros(cycles)
        quality=np.zeros(cycles)
        count=0
        for lo,hi,air_s,gap,forward,take,land in flights:
            if not take or not land:continue
            index=min(cycles-1,int(lo*.005/p[0]))
            visible = np.clip(air_s/.055,0.,1.)*np.clip(gap/.013,0.,1.)*np.clip(forward/.018,0.,1.)
            reward=(min(air_s,.17)*5 + min(gap,.065)*27 + 2.1*visible
                    + np.clip(forward,-.045,.15)*58)
            per_cycle[index]=max(per_cycle[index],reward)
            count+=int(air_s>=.03 and gap>=.01 and forward>=.01)
            quality[index]=max(quality[index], min(air_s/.050,1.)*min(gap/.012,1.)
                               *np.clip(forward/.014,0.,2.5))
        upright=a[:,7]
        dx=float(active[-1,1]-active[0,1]); lateral=np.max(np.abs(a[:,2]-a[0,2]))
        extents=np.max(a[:,8]); sev=np.mean(np.minimum(np.maximum(a[:,8]-.0008,0.),.08))
        finish=len(a)/(total*4)
        score=(np.mean(per_cycle) + .45*np.min(per_cycle) + .65*min(count/cycles,1.)
               + 2.5*finish + .65*np.mean(upright) - 2.0*(1.-np.min(upright))
               + 1.4*np.clip(dx/(cycles*p[0]),-.4,.65)-1.5*lateral
               - min(1.8,40*max(0.,extents-.001))-100*sev
               - min(1.,max(0.,-a[:,10].min()-.000001)*800.))
        if stop_s and finish>.99:
            n=min(60,len(a))
            drift=np.linalg.norm(a[-1,1:3]-a[-n,1:3]);score-=min(drift*10,1.5)
        if focus:
            score+=8.0*quality.mean()+3.*np.quantile(quality,.25)+1.5*min(count/cycles,1.)
        best=max(flights,key=lambda e:e[3],default=(0,0,0.,0.,0.,False,False))
        return dict(score=float(score),flights=count,per_cycle=per_cycle.tolist(),
                    forward_flight_quality_per_cycle=quality.tolist(),
                    best_air_s=best[2],best_gap_m=best[3],best_air_dx_m=best[4],
                    max_rom_rad=float(extents), early_stop=bool(len(a)<total*4),dx_m=dx,
                    torso_up_min=float(upright.min()), mean_dx_mps=float(dx/(move_ticks*POLICY_DT)),
                    max_nonfoot_force_n=float(a[:,9].max()),min_self_m=float(a[:,10].min()))


SEARCH = None
HEAVY = None


def init_worker(paired=False):
    global SEARCH, HEAVY
    SEARCH = NativeSearch()
    HEAVY = NativeSearch("heavy", True) if paired else None


def evaluate(args):
    p,cycles,stop,seconds,focus = args
    light=SEARCH.evaluate(p,cycles,stop,seconds,focus)
    if HEAVY is None:
        return light
    heavy=HEAVY.evaluate(p,cycles,stop,seconds,focus)
    result=dict(light)
    result["score"]=.65*min(light["score"],heavy["score"])+.35*(light["score"]+heavy["score"])/2
    for name in ("flights","best_air_s","best_gap_m","best_air_dx_m","mean_dx_mps","torso_up_min","min_self_m"):
        result[name]=min(light[name],heavy[name])
    for name in ("max_rom_rad","max_nonfoot_force_n","early_stop"):
        result[name]=max(light[name],heavy[name])
    result["cases"]={"light_cold":light,"heavy_hot":heavy}
    return result


def fit(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    mean=MEAN.copy()
    scale=(HIGH-LOW)*.22
    if args.from_policy:
        mean=np.asarray(json.loads(args.from_policy.read_text())["params"])
        scale*=args.spread
    elite_p=mean.copy()
    progress=out/"training.jsonl"
    if progress.exists():
        raise FileExistsError(progress)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),
                             initializer=init_worker,initargs=(args.paired,)) as pool:
        for gen in range(1,args.generations+1):
            pop=np.clip(mean + scale*rng.standard_normal((args.population,len(mean))),LOW,HIGH)
            pop[0]=elite_p;pop[1]=mean
            start=time.monotonic()
            rows=list(pool.map(evaluate,((p,args.cycles,args.stop,args.active_s,args.focus) for p in pop),chunksize=1))
            def legal(r):
                return (not r["early_stop"] and r["max_rom_rad"]<=.001 and
                        r["max_nonfoot_force_n"]<=.5 and r["min_self_m"]>=-1.e-6)
            if args.legal_first:
                ranking=sorted(range(len(rows)),key=lambda i:(
                    legal(rows[i]), rows[i]["score"] if legal(rows[i]) else rows[i]["score"] -
                    260*min(.15,rows[i]["max_rom_rad"])-6*rows[i]["early_stop"]),reverse=True)
            else:
                ranking=np.argsort([r["score"] for r in rows])[::-1]
            j=int(ranking[0]); elite_p=pop[j].copy()
            elites=pop[ranking[:max(5,args.population//6)]]
            mean=.25*mean+.75*elites.mean(0)
            scale=np.maximum((HIGH-LOW)*.025,.28*scale+.72*elites.std(0))
            row=dict(generation=gen,search_episodes=gen*args.population,seconds=time.monotonic()-start,
                     params=elite_p.tolist(),names=NAMES,cycles=args.cycles,active_s=args.active_s,
                     stop_s=args.stop,**rows[j])
            write_json(out/f"generation_{gen:03d}.json",row)
            for label,ids in (("legal",[i for i,r in enumerate(rows) if legal(r)]),
                              ("forward",range(len(rows)))):
                if not len(ids):continue
                idx=max(ids,key=lambda i:(rows[i]["flights"],rows[i]["score"]))
                write_json(out/f"{label}_{gen:03d}.json",{"params":pop[idx].tolist(),**rows[idx]})
            with progress.open("a") as stream:stream.write(json.dumps(row)+"\n")
            print(json.dumps({k:row[k] for k in ("generation","score","flights","best_air_s","best_gap_m","mean_dx_mps","max_rom_rad","early_stop","seconds")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--from-policy",type=Path)
    parser.add_argument("--spread",type=float,default=.6)
    parser.add_argument("--seed",type=int,default=74)
    parser.add_argument("--population",type=int,default=48)
    parser.add_argument("--generations",type=int,default=12)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--cycles",type=int,default=4)
    parser.add_argument("--active-s",type=float)
    parser.add_argument("--focus",action="store_true")
    parser.add_argument("--legal-first",action="store_true")
    parser.add_argument("--paired",action="store_true")
    parser.add_argument("--stop",type=float,default=.78)
    fit(parser.parse_args())
