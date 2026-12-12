"""Fit the pressure-centered support design to official Goose geometry."""

from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .evaluate import RawTrace
from .gait_lip_reference import GeometryFit, centered_velocity
from .gait_orbit_dynamics import state_error
from .gait_retarget import kinematics
from .plant import NativeWorld, OUTPUT, POLICY_DT, XML_SHA, contract, digest, write_json, write_npz


HERE=OUTPUT/"gait_orbit_round3"
SOURCE=HERE/"lip_support_design/reference_w230_ds200.npz"
OUT=HERE/"cop_geometry"
REQUIRED={
    "time_s":(), "desired_com_m":(3,), "desired_com_velocity_m_s":(3,),
    "desired_sole_position_m":(2,3), "desired_sole_rotation":(2,3,3),
    "load_weights":(2,), "contact_mask":(2,), "support_side":(),
    "foot_cop_world_m":(2,3), "global_cop_m":(3,),
}


def load(path):
    with np.load(path,allow_pickle=False) as raw:
        result={k:raw[k] for k in REQUIRED}
        if "desired_foot_force_n" in raw:
            result["desired_foot_force_n"]=raw["desired_foot_force_n"]
    time=result["time_s"]
    count=len(time)
    if count<3 or (count-1)%2:
        raise ValueError("A support design requires two equal half-step intervals")
    for k,shape in REQUIRED.items():
        if result[k].shape!=(count,*shape) or not np.isfinite(result[k]).all():
            raise ValueError(f"Support design {k} must contain finite {(count,*shape)}")
    planned_force=result.get("desired_foot_force_n")
    if planned_force is not None and (planned_force.shape!=(count,2,3)
                                     or not np.isfinite(planned_force).all()):
        raise ValueError("Planned L/R XYZ foot forces must share the 20 ms reference clock")
    if not np.allclose(time,np.arange(count)*POLICY_DT,atol=1.e-9,rtol=0.):
        raise ValueError("Support design must use the 20 ms clock")
    pressure=result["load_weights"]
    active=result["contact_mask"].astype(bool)
    side=result["support_side"]
    if (pressure.min()<0. or pressure.max()>1. or not np.allclose(pressure.sum(axis=1),1.)
            or np.any((pressure>1.e-8)&~active) or not np.isin(side,(0,1)).all()
            or not active[np.arange(count),side].all()):
        raise ValueError("Invalid planned L/R contact and load schedule")
    foot=result["desired_sole_position_m"]
    same=active[1:]&active[:-1]
    stance_drift=np.linalg.norm(np.diff(foot,axis=0),axis=2)
    if np.any(stance_drift[same]>1.e-8):
        raise ValueError("A support-phase shoe translates in the input design")
    cop=(pressure[:,:,None]*result["foot_cop_world_m"]).sum(axis=1)
    if not np.allclose(cop,result["global_cop_m"],atol=1.e-8,rtol=0.):
        raise ValueError("Individual pressure points do not sum to the given global COP")
    result["contact_mask"]=active
    result["support_weights"]=pressure
    return result


def fit(source, height=None):
    raw=load(source)
    w=NativeWorld()
    trace=RawTrace(w)
    support=raw["support_side"].astype(int)
    masks=raw["contact_mask"]
    desired=raw["desired_com_m"].copy()
    floor=float(w.data.geom_xpos[trace.floor,2])
    count=len(raw["time_s"])
    if height is not None:
        desired[:,2]=floor+height
    desired_foot=raw["desired_sole_position_m"]
    desired_r=raw["desired_sole_rotation"]
    fwd=desired_r[0,support[0],:,0]
    heading=float(np.arctan2(fwd[1],fwd[0]))
    solver=GeometryFit(w,trace,heading)
    reg=solver.initial(desired[0])
    # Roll two periods through the geometry fitter, then publish the second
    # period in the design frame. The first period is only the solver warmup.
    displacement=desired[-1]-desired[0]
    poses,positions,rotations,com,effort,optimality=[],[],[],[],[],[]
    for period in (0,1):
        for k in range(0 if period==0 else 1,len(desired)):
            shift=period*displacement
            reg,q,p,r,c,n,metric=solver.fit(reg,desired_foot[k]+shift,desired_r[k],desired[k]+shift,
                                          support[k],first=period==0 and k==0,contact_mask=masks[k])
            poses.append(q); positions.append(p); rotations.append(r); com.append(c)
            effort.append(n);optimality.append(metric)
    begin=count-1
    q=np.array(poses[begin:])
    q[:,:3]-=displacement
    sole=np.array(positions[begin:])-displacement
    sole_rotation=np.array(rotations[begin:])
    actual_com=np.array(com[begin:])-displacement
    v=centered_velocity(w.model,q)
    actuated=q[:,w.spec.qpos_adr]
    rates=v[:,w.spec.qvel_adr]
    supply=np.array([j["speed_limit_rad_s"] for j in contract("light")["joints"]])
    hard_lo,hard_hi=w.spec.hard_ranges.T
    cmd_lo,cmd_hi=w.spec.command_ranges.T
    hold_kinematics=np.empty_like(actual_com)
    scratch=mj.MjData(w.model)
    jp=np.empty((3,w.model.nv))
    actual_shoe_clearance=[]
    for i,row in enumerate(q):
        kinematics(w.model,scratch,row)
        mj.mj_jacSubtreeCom(w.model,scratch,jp,trace.torso)
        hold_kinematics[i]=jp@v[i]
        actual_shoe_clearance.append([
            min(float((trace.foot_mesh[g] @ scratch.geom_xmat[g,6:9]).min()+scratch.geom_xpos[g,2]-floor)
                for g in foot_geoms)
            for foot_geoms in trace.foot_geoms
        ])
    pose_error=np.linalg.norm(sole-desired_foot,axis=2)
    angle_error=Rotation.from_matrix((desired_r.transpose(0,1,3,2)@sole_rotation).reshape(-1,3,3))
    angle_error=np.linalg.norm(angle_error.as_rotvec(),axis=1).reshape(count,2)
    reference_start=q[0].copy()
    reference_start[:3]+=displacement
    seam=state_error(w.model,q[-1],v[-1],reference_start,v[0])
    desired_end=desired[-1]-desired[0]-displacement
    foot_seam=sole[-1]-sole[0]-displacement
    support_clear=np.asarray(actual_shoe_clearance)
    lateral=np.array([-np.sin(heading),np.cos(heading)])
    period_s=float(raw["time_s"][-1])
    designed_width=float((desired_foot[0,0,:2]-desired_foot[0,1,:2])@lateral)
    design_receipt=source.with_suffix(".json")
    planned=json.loads(design_receipt.read_text()) if design_receipt.exists() else {}
    data=dict(**{k:v for k,v in raw.items() if k not in ("load_weights","desired_com_m")},
              qpos=q,qvel=v,targets=actuated,desired_com_m=desired,
              actual_sole_position_m=sole,actual_sole_rotation=sole_rotation,
              actual_com_m=actual_com,actual_com_velocity_m_s=hold_kinematics,
              actual_shoe_clearance_m=support_clear,foot_position_error_m=pose_error,
              foot_orientation_error_rad=angle_error,com_error_m=actual_com-desired,
              fit_evaluations=np.asarray(effort[begin:]),fit_optimality=np.asarray(optimality[begin:]),
              periodic_translation_m=displacement,periodic_seam_tangent=seam,
              joint_speed_rad_s=rates,actuator_speed_limits_rad_s=supply,
              actuator_hard_limits_rad=w.spec.hard_ranges,actuator_command_limits_rad=w.spec.command_ranges,
              qvel_addresses=w.spec.qvel_adr,qpos_addresses=w.spec.qpos_adr,joint_names=w.spec.names,
              geom_source_sha256=digest(source))
    report=dict(source_sha=digest(source),source_file=source.name,world_steps=w.steps,model_sha=XML_SHA["light"],
                support_weights_ready=True,stance_reference_max_motion_m=0.,
                measured_target_height_m=float(desired[0,2]-floor),samples=count,
                period_s=period_s,half_duration_s=period_s/2.,designed_width_m=designed_width,
                designed_average_speed_m_s=float(displacement[:2]@[np.cos(heading),np.sin(heading)]/period_s),
                designed_double_support_per_half_s=planned.get("ds"),
                designed_inboard_cop_offset_m=planned.get("inner"),
                original_source_COM_height_matched=height is None,
                actual_support_peak_position_error_mm=float(1000.*pose_error[masks].max()),
                actual_swing_peak_position_error_mm=float(1000.*pose_error[~masks].max()),
                actual_support_peak_angle_error_deg=float(np.rad2deg(angle_error[masks].max())),
                minimum_support_geometry_clearance_mm=float(1000.*support_clear[masks].min()),
                largest_geometric_com_error_mm=float(1000.*np.linalg.norm(actual_com-desired,axis=1).max()),
                largest_geometric_COM_velocity_error_m_s=float(np.linalg.norm(
                    hold_kinematics-raw["desired_com_velocity_m_s"],axis=1).max()),
                maximum_hard_excess_rad=float(max(0.,(hard_lo-actuated).max(),(actuated-hard_hi).max())),
                maximum_command_excess_rad=float(max(0.,(cmd_lo-actuated).max(),(actuated-cmd_hi).max())),
                maximum_speed_excess_rad_s=float(max(0.,(np.abs(rates)-supply).max())),
                maximum_supported_episode_fit_iters=int(max(effort)),
                periodic_translation_m=displacement.tolist(),desired_seam_position_mm=(1000.*desired_end).tolist(),
                desired_seam_velocity_m_s=(raw["desired_com_velocity_m_s"][-1]-
                                           raw["desired_com_velocity_m_s"][0]).tolist(),
                measured_seam_root_position_mm=(1000.*seam[:3]).tolist(),
                measured_seam_foot_position_mm=(1000.*foot_seam).tolist(),
                measured_seam_leg_position_rms_rad=float(np.sqrt(np.mean(seam[w.spec.qvel_adr[6:]]**2))),
                measured_seam_leg_velocity_rms_rad_s=float(np.sqrt(np.mean(
                    seam[w.model.nv+w.spec.qvel_adr[6:]]**2))),
                scope="Geometric fit; the planned COP and weights are inputs, not native measured loads")
    return data,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cop-profile",type=Path,default=SOURCE)
    parser.add_argument("--height-m",type=float)
    args=parser.parse_args()
    if args.height_m is not None and not .280<=args.height_m<=.310:
        raise ValueError("Alternative geometric COM height must be .280–.310 m")
    data,report=fit(args.cop_profile,args.height_m)
    prefix="slow_" if report["half_duration_s"]>.50+1.e-8 else ""
    name=f"{prefix}width_{round(1000.*report['designed_width_m']):03}mm"
    if args.height_m is not None:
        name+=f"_height_{round(1000.*args.height_m)}mm"
    path=OUT/f"{name}.npz"
    write_npz(path,**data)
    report.update(path=path.name,sha256=digest(path))
    write_json(path.with_suffix(".json"),report)
    print(report,flush=True)


if __name__=="__main__":
    main()
