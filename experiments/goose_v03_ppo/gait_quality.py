"""Clock-aligned diagnostics for an executed native locomotion action window."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .gait_pace_probe import contacts
from .gait_retarget import kinematics
from .plant import NativeWorld, OUTPUT, PHYSICS_DT, POLICY_DT, SUBSTEPS, digest, write_json


OUT = OUTPUT / "gait_orbit_round3/gait_quality_metrics"


def _stats(x):
    x = np.asarray(x, dtype=float)
    return dict(min=float(x.min()), max=float(x.max()), peak_to_peak=float(np.ptp(x)),
                mean=float(x.mean()), rms=float(np.sqrt(np.mean(x**2))))


def _increment(x):
    x = np.abs(x)
    return dict(p95=float(np.percentile(x, 95)), maximum=float(x.max()))


def _fields(arrays, world):
    time = np.asarray(arrays["time"])
    count = len(time)
    specs = dict(time=(count,), pre_qpos=(count, world.model.nq), qpos=(count, world.model.nq),
                 com=(count, 3), sole_position=(count, 2, 3), foot_force=(count, 2),
                 clearance=(count, 2), actuator_force=(count, 18),
                 drive_actual_joint_torque=(count, 18), drive_target=(count, 18),
                 drive_time=(count,), targets=(count//SUBSTEPS, 18))
    if count < SUBSTEPS or count % SUBSTEPS:
        raise ValueError("Native trace requires completed four-solve control ticks")
    data = {k: np.asarray(arrays[k]) for k in specs}
    for name, shape in specs.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"{name} must be a finite recorded array with shape {shape}")
    ideal = time[0] + np.arange(count) * PHYSICS_DT
    if (not np.allclose(time, ideal, atol=1.e-8, rtol=0.)
            or not np.allclose(data["drive_time"], time, atol=1.e-8, rtol=0.)):
        raise ValueError("RawTrace and drive must share the continuous native 5 ms clock")
    if not np.array_equal(np.repeat(data["targets"], SUBSTEPS, axis=0), data["drive_target"]):
        raise ValueError("Policy commands do not match the absolute targets sent to the native drive")
    if not np.allclose(data["actuator_force"], data["drive_actual_joint_torque"], atol=1.e-5, rtol=0.):
        raise ValueError("Executed actuator-force evidence disagrees with the native drive")
    if not np.array_equal(data["qpos"][:-1], data["pre_qpos"][1:]):
        raise ValueError("Consecutive native poses disagree across a solve boundary")
    return data


def _impact(force, foot, index, size, weight):
    def summary(values):
        if len(values) != size:
            return dict(samples=len(values), complete_35ms=False)
        return dict(samples=len(values), complete_35ms=True, peak_n=float(values.max()),
                    peak_bodyweight=float(values.max()/weight), impulse_ns=float(values.sum()*PHYSICS_DT),
                    impulse_per_bodyweight_s=float(values.sum()*PHYSICS_DT/weight),
                    average_bodyweight=float(values.mean()/weight))

    before = slice(max(0, index-size), index)
    after = slice(index, index+size)
    result = {}
    for key, mask in (("preceding_35ms_excluding_touchdown", before), ("following_35ms_including_touchdown", after)):
        earliest = force[mask]
        result[key] = dict(landed_foot_world_vertical=summary(earliest[:,foot]),
                           both_feet_same_solve_world_vertical=summary(earliest.sum(axis=1)))
    return result


def _foot_summary(events):
    result = {}
    for name in ("left", "right"):
        found = [r for r in events if r["foot"] == name]
        result[name] = dict(
            supported_clearance_events=len(found),
            supported_clearance_duration_s=_stats([r["supported_clear_s"] for r in found]) if found else None,
            maximum_clearance_in_event_m=_stats(
                [r["maximum_sole_clearance_during_supported_air_m"] for r in found]) if found else None,
            signed_advance_at_loaded_touch_mm=_stats(
                [r["site_forward_unload_to_touchdown_mm"] for r in found]) if found else None,
        )
    return result


def measure(arrays, world, start_s, end_s, heading_xy, selected_touchdowns=None):
    """Score one request window [start_s, end_s) in a fixed horizontal frame.

    Touchdowns are identified at their input-solve timestamps, with the
    time after that solve reported separately. Optional selected touchdowns
    are a sequence of (side, solved_time_s), matched to measured witnesses.
    """
    a = _fields(arrays, world)
    t = a["time"]
    start = round((start_s-t[0])/PHYSICS_DT)
    end = round((end_s-t[0])/PHYSICS_DT)
    if (abs(t[0]+start*PHYSICS_DT-start_s)>1.e-8 or abs(t[0]+end*PHYSICS_DT-end_s)>1.e-8
            or not (0 <= start < end <= len(t))):
        raise ValueError("Measurement requires an in-range interval on the native 5 ms lattice")
    h = np.asarray(heading_xy, dtype=np.float64)
    if h.shape != (2,) or not np.isfinite(h).all() or abs(np.linalg.norm(h)-1.)>1.e-8:
        raise ValueError("Expected the fixed unit forward direction in world XY")
    side = np.array([-h[1],h[0]])
    basis = np.eye(3)
    basis[0,:2],basis[1,:2]=h,side

    if not (a["foot_force"][start:end]>0.).any():
        raise ValueError("No actual positive foot load was recorded in the requested interval")
    end_row = a["qpos"][end-1]
    scratch = mj.MjData(world.model)
    kinematics(world.model,scratch,end_row)
    torso = world.model.body("torso").id
    com_end=scratch.subtree_com[torso].copy()
    position = np.vstack((a["com"][start:end],com_end))
    drift = (position[:,:2]-position[0,:2]) @ basis[:2,:2].T
    velocity = np.diff(drift,axis=0)/PHYSICS_DT

    root_poses = np.vstack((a["pre_qpos"][start:end,3:7],end_row[3:7]))
    orientation = Rotation.from_quat(root_poses[:,[1,2,3,0]])
    local = Rotation.from_matrix(basis)*orientation
    angles = local.as_euler("xyz",degrees=True)
    angles[:,2]=np.rad2deg(np.unwrap(np.deg2rad(angles[:,2])))
    angular_world=(orientation[1:]*orientation[:-1].inv()).as_rotvec()/PHYSICS_DT
    angular_task=angular_world@basis.T

    u=a["targets"]
    ticks=t[::SUBSTEPS]
    indices=np.flatnonzero((ticks[1:]>=start_s-1.e-8)&(ticks[1:]<end_s-1.e-8))
    if not len(indices):
        raise ValueError("No consecutive executed 50 Hz policy commands in selected window")
    changes=np.diff(u,axis=0)[indices]
    raw_soles=a["sole_position"].copy()
    raw_soles[:,:,0]=raw_soles[:,:,:2]@h
    witness=[r for r in contacts(a,raw_soles,end)
             if r["clear_start_s"]>=start_s-1.e-8]
    bodyweight=world.spec.mass*abs(float(world.model.opt.gravity[2]))
    for r in witness:
        foot=("left","right").index(r["foot"])
        land=round((r["pre_solve_touchdown_s"]-t[0])/PHYSICS_DT)
        begin=round((r["clear_start_s"]-t[0])/PHYSICS_DT)
        close=begin+round(r["supported_clear_s"]/PHYSICS_DT)
        r.update(solved_touchdown_s=float(t[land]+PHYSICS_DT),
                 touchdown_opposite_load_n=float(a["foot_force"][land,1-foot]),
                 touchdown_landed_foot_load_n=float(a["foot_force"][land,foot]),
                 minimum_sole_clearance_during_supported_air_m=float(a["clearance"][begin:close,foot].min()),
                 maximum_sole_clearance_during_supported_air_m=float(a["clearance"][begin:close,foot].max()),
                 impact=_impact(a["foot_force"],foot,land,round(.035/PHYSICS_DT),bodyweight))
    designated=[]
    if selected_touchdowns is not None:
        for foot, stamp in selected_touchdowns:
            observed=[r for r in witness if r["foot"]==foot and abs(r["solved_touchdown_s"]-stamp)<1.e-7]
            if len(observed)!=1:
                raise ValueError(f"Declared {foot} touchdown at {stamp} did not match executed contact evidence")
            designated.append(observed[0])

    return dict(window=dict(start_input_s=start_s,end_post_s=end_s,substeps=end-start,
                            duration_s=(end-start)*PHYSICS_DT,heading_xy=h.tolist()),
                bodyweight_n=bodyweight, displacement=dict(fixed_forward_m=float(drift[-1,0]),
                    fixed_lateral_m=float(drift[-1,1]), lateral_from_start_m=_stats(drift[:,1])),
                com_velocity=dict(fixed_forward_m_s=_stats(velocity[:,0]),
                                  fixed_lateral_m_s=_stats(velocity[:,1])),
                torso_orientation=dict(convention="torso root only; fixed-task extrinsic xyz Euler, yaw unwrapped",
                    roll_deg=_stats(angles[:,0]),pitch_deg=_stats(angles[:,1]),yaw_deg=_stats(angles[:,2])),
                torso_angular_velocity=dict(convention="world quaternion increments / 5ms projected on fixed task axes",
                    about_forward_rad_s=_stats(angular_task[:,0]),about_left_rad_s=_stats(angular_task[:,1]),
                    about_up_rad_s=_stats(angular_task[:,2])),
                absolute_command_increment_rad=dict(sampled_policy_ticks=len(changes),
                    maximum_axis_per_tick=_increment(np.abs(changes).max(axis=1)),
                    per_axis={name:_increment(changes[:,i]) for i,name in enumerate(world.spec.names)}),
                sole_clearance_m={name:_stats(a["clearance"][start:end,i])
                                  for i,name in enumerate(("left","right"))},
                contact_definition=dict(swing_max_load_n=.5,swing_min_clearance_m=.005,
                    min_opposite_stance_load_n=10., min_landed_load_n=5., min_supported_air_samples=4),
                witnessed_touchdowns=witness,designated_touchdowns=designated,
                witnessed_by_side=_foot_summary(witness),designated_by_side=_foot_summary(designated))


def analyze(path, start_s, end_s, heading_xy, mass="light", selected_touchdowns=None):
    world=NativeWorld(mass)
    with np.load(path,allow_pickle=False) as saved:
        report=measure(saved,world,start_s,end_s,heading_xy,selected_touchdowns)
    report.update(source_path=str(Path(path)),source_sha256=digest(path),world_mass=mass)
    return report


def _known():
    root=OUTPUT/"gait_orbit_round3"
    review=json.loads((root/"support_handoff/independent/review.json").read_text())
    requested=review["speed_measurement"]
    path=root/"support_handoff/selected_native.npz"
    if digest(path)!=review["source_sha256"]:
        raise RuntimeError("Original eight-step witness changed")
    booked=[(r["side"],r["first_loaded_touchdown_post_s"]) for r in review["events"]]
    eight=analyze(path,requested["origin_input_s"],requested["end_post_s"],
                  requested["fixed_entry_heading_xy"],selected_touchdowns=booked)
    write_json(OUT/"eight_step_native.json",eight)
    slow_folder=root/"low_sway_native/static_slow205/entry_00_direct"
    note=json.loads((slow_folder/"decision.json").read_text())
    start=note["entry_native_s"]
    slow=analyze(slow_folder/"native.npz",start,start+note["safe_duration_s"],note["fixed_heading_xy"])
    slow["first_fault_after_saved_safe_window"]=note["stop"]
    write_json(OUT/"static_slow205_nominal.json",slow)
    print(json.dumps({"eight_designated":len(eight["designated_touchdowns"]),
                      "eight_total":len(eight["witnessed_touchdowns"]),
                      "nominal_touchdowns":len(slow["witnessed_touchdowns"])}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--start",type=float)
    parser.add_argument("--end",type=float)
    parser.add_argument("--heading",type=float,nargs=2)
    parser.add_argument("--mass",choices=("light","heavy"),default="light")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.source is None:
        _known()
    else:
        if args.start is None or args.end is None or args.heading is None or args.output is None:
            parser.error("--source requires --start, --end, --heading, and --output")
        write_json(args.output,analyze(args.source,args.start,args.end,args.heading,args.mass))


if __name__=="__main__":
    main()
