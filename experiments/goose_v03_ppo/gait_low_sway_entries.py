"""Read-only search for actual narrow bilateral slow-standing native states."""

from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np

from .evaluate import RawTrace, score_safety
from .gait_landing_recovery import first_safety_fault, replay
from .gait_retarget import feet, kinematics
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json, write_npz


OUT=OUTPUT/"gait_orbit_round3/low_sway_entry_candidates"
WIDTH=(.20,.235)
MIN_FORCE=25.
MAX_SPEED=.10
MAX_TILT_DEG=1.
CHECK=("qpos","qvel","foot_force","clearance","actuator_force")


def sources():
    roots=("gait_narrow_round2","gait_narrow_periodic_round2",
           "gait_periodic_stop_round2/full_height/static_footprint",
           "gait_common_step_round2/hot_entry/at_actual_feet")
    return [p for root in roots for p in sorted((OUTPUT/root).rglob("*.npz"))
            if "preview" not in p.parts and "pulse" not in p.name]


def world_for(path):
    return NativeWorld("heavy" if path.name.startswith("heavy_") else "light", "hot" in path.name)


def snapshot_evidence(world,raw,q,v):
    m=world.model
    d=raw.scratch
    kinematics(m,d,q)
    sites,rotation=feet(d,raw.sites)
    torso=d.xmat[raw.torso].reshape(3,3)
    forward=torso[:2,0].copy()
    forward/=np.linalg.norm(forward)
    lateral=np.array([-forward[1],forward[0]])
    delta=sites[0]-sites[1]
    body_width=float(delta[:2]@lateral)
    orientation=np.rad2deg(np.arccos(np.clip(rotation[:,2,2],-1.,1.)))
    jac=np.empty((3,m.nv))
    mj.mj_jacSubtreeCom(m,d,jac,raw.torso)
    velocity=jac@v
    return dict(foot_center_m=sites.tolist(),foot_rotation=rotation.tolist(),
                sagittal_spacing_m=float(delta[:2]@forward),lateral_width_m=body_width,
                planar_center_spacing_m=float(np.linalg.norm(delta[:2])),
                sole_tilt_deg=orientation.tolist(),horizontal_speed_m_s=float(np.linalg.norm(velocity[:2])),
                com_velocity_m_s=velocity.tolist(),com_xyz_m=d.subtree_com[raw.torso].tolist(),
                heading_rad=float(np.arctan2(forward[1],forward[0])),torso_up=float(torso[2,2]))


def trim(a,spec):
    q=a["qpos"][:,spec.qpos_adr]
    low,high=spec.hard_ranges.T
    excess=np.maximum(low-q,q-high).max(axis=1)
    invalid=(excess>.001)|(a["forbidden_force"]>.5)|(a["self_penetration"]<-1.e-6)
    indices=np.flatnonzero(invalid)
    return int(indices[0]) if len(indices) else len(q)


def scan_one(path):
    w=world_for(path)
    raw=RawTrace(w)
    with np.load(path) as archive:
        a={k:archive[k] for k in ("time","qpos","qvel","foot_force","forbidden_force","self_penetration")}
        if len(a["qpos"])!=len(archive["targets"])*SUBSTEPS or abs(a["time"][0])>1.e-9:
            return [],dict(path=str(path.relative_to(OUTPUT)),unsupported_recording_format=True)
    n=trim(a,w.spec)
    found=[]
    near=None
    matched_geometry=0
    for i in range(SUBSTEPS-1,n,SUBSTEPS):
        load=a["foot_force"][i-SUBSTEPS+1:i+1]
        if load.min()<=MIN_FORCE:
            continue
        state=snapshot_evidence(w,raw,a["qpos"][i],a["qvel"][i])
        width=state["lateral_width_m"]
        dist=max(WIDTH[0]-width,width-WIDTH[1],0.)
        speed=state["horizontal_speed_m_s"]
        tilt=max(state["sole_tilt_deg"])
        entry=dict(path=str(path.relative_to(OUTPUT)),tick=(i+1)//SUBSTEPS,
                   solved_tap_time_s=float(a["time"][i]+PHYSICS_DT),min_solved_bilateral_n=load.min(axis=0).tolist(),
                   current_force_n=load[-1].tolist(),**state)
        entry["geometry_gap_m"]=dist
        entry["rank_loss"]=100*dist+max(0.,speed-MAX_SPEED)*12.+max(0.,tilt-MAX_TILT_DEG)*.35
        if near is None or entry["rank_loss"]<near["rank_loss"]:
            near=entry
        if dist==0.:
            matched_geometry+=1
            if speed<=MAX_SPEED and tilt<=MAX_TILT_DEG:
                found.append(entry)
    return found,dict(path=str(path.relative_to(OUTPUT)),sha256=digest(path),raw_safe_physics_steps=n,
                      raw_safe_until_s=n*PHYSICS_DT,valid_control_ticks=len(found),
                      bilateral_and_width_samples=matched_geometry,best_miss=near)


def install(path, point):
    w=world_for(path)
    tick=point["tick"]
    n=tick*SUBSTEPS
    with np.load(path) as saved:
        controls=saved["targets"][:tick]
        trace,_=replay(w,controls)
        a=trace.arrays()
        exact={k:bool(np.array_equal(a[k],saved[k][:n])) for k in CHECK}
    if not all(exact.values()) or not score_safety(trace,w.spec)["pass"]:
        return None
    snap=w.snapshot()
    metadata=json.dumps({k:v for k,v in snap.items() if k!="integration"},sort_keys=True)
    file=OUT/f"entry_{point['id']}.npz"
    write_npz(file,integration=snap["integration"],metadata=metadata,previous_targets=controls[-1],
              source_tick=tick,qpos=w.data.qpos,qvel=w.data.qvel,foot_force=a["foot_force"][-1],
              sole_position=point["foot_center_m"],sole_rotation=point["foot_rotation"],
              com_velocity=point["com_velocity_m_s"],world_com=point["com_xyz_m"],
              heading_rad=point["heading_rad"])
    return dict(**point,filename=file.name,sha256=digest(file),exact_original_prefix=exact,
                source_sha=digest(path),safety=score_safety(trace,w.spec))


def verify_miss(point):
    path=OUTPUT/point["path"]
    w=world_for(path)
    with np.load(path) as saved:
        controls=saved["targets"][:point["tick"]]
        traced,_=replay(w,controls)
        data=traced.arrays()
        n=len(data["time"])
        exact={k:bool(np.array_equal(data[k],saved[k][:n])) for k in CHECK}
    return dict(**point,exact_original_prefix=exact,safety=score_safety(traced,w.spec),
                source_sha=digest(path))


def order(p):
    return (p["horizontal_speed_m_s"],max(p["sole_tilt_deg"]),abs(p["lateral_width_m"]-.225))


def main():
    catalog=[]
    hits=[]
    for p in sources():
        rows,report=scan_one(p)
        catalog.append(report)
        hits+=rows
    cases=[]
    rejected=[]
    for point in sorted(hits,key=order):
        if any(row["path"]==point["path"] and abs(row["tick"]-point["tick"])*POLICY_DT<.4 for row in cases):
            continue
        if any(np.linalg.norm(np.asarray(row["foot_center_m"])-point["foot_center_m"])<.010 for row in cases):
            continue
        path=OUTPUT/point["path"]
        result=install(path,dict(id=len(cases),**point))
        if result is None:
            rejected.append(point)
            continue
        cases.append(result)
        if len(cases)==3:
            break
    misses=sorted((r["best_miss"] for r in catalog if r.get("best_miss") is not None),key=lambda x:x["rank_loss"])[:3]
    m=dict(cases=cases,admitted=len(cases), archival_hits=len(hits),inputs=catalog,
           failed_native_prefix_replays=rejected[:3],nearest_geometric_misses=misses,
           nearest_miss_original_prefix=verify_miss(misses[0]) if misses else None,
           criteria=dict(width_m=WIDTH,min_four_substep_load_n=MIN_FORCE,max_horizontal_COM_speed_m_s=MAX_SPEED,
                         max_sole_tilt_deg=MAX_TILT_DEG),
           scope="Read-only archive filtering, from native neutral on level ground")
    write_json(OUT/"decision.json",m)
    print(json.dumps(dict(admitted=len(cases),archive_hits=len(hits),cases=cases,nearest=misses[0] if misses else None)),flush=True)


if __name__=="__main__":
    main()
