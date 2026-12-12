"""Read material evidence from independent CPU hop reviews, one result per commanded cycle."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def cycle_diagnostics(case):
    start, stop = case["active_interval_s"]
    hz = case["clock_hz"]
    complete = int(math.floor((stop - start)*hz + 1e-8))
    cycles = [[] for _ in range(complete)]
    passed = []
    for event in case["hop_events"]:
        if event["duplicate_support_pair"]:
            continue
        if event["pass"]:
            passed.append(event)
        idx = int(math.floor((event["air_start_s"] - start)*hz + 1e-8))
        if 0 <= idx < complete:
            cycles[idx].append(event)
    # Take only the longest actual joint flight in each complete commanded cycle,
    # irrespective of its own score. Empty cycles and failed main arcs break the chain.
    major = [max(events,key=lambda e:(e["both_air_s"],e["lower_shoe_peak_m"])) if events else None for events in cycles]
    linked = [bool(e and e["pass"]) for e in major]
    streak = longest = 0
    for ok in linked:
        streak = streak + 1 if ok else 0
        longest = max(streak,longest)
    def extrema(key, scale=1):
        x = [e[key]*scale for e in passed]
        return [float(np.min(x)),float(np.median(x)),float(np.max(x))] if x else []
    air_dx = [e["com_flight_displacement_xyz_m"][0] for e in passed]
    return dict(
        physically_clean=bool(case["full_duration"] and not case["actor_output_error"] and
            case["native_safety"]["pass"] and not case["fall"] and not case["lateral_out_of_bounds"]),
        original_pass=case["pass"], stand=case["stand"]["pass"], stop=case["stop"]["pass"],
        fall=case["fall"], max_joint_excess_rad=case["native_safety"]["joint_range_excess_rad"],
        forward_m=case["active_forward_m"], forward_m_s=case["active_forward_m_s"],
        lateral_m=case["max_lateral_drift_m"], original_valid_events=len(passed),
        original_longest=case["longest_consecutive_hops"], original_coverage=case["covers_active_window"],
        complete_command_cycles=complete, primary_arc_pass_by_cycle=linked,
        passing_complete_cycles=sum(linked), longest_consecutive_cycles=longest,
        accepted_air_ms_min_med_max=extrema("both_air_s",1000),
        accepted_clearance_mm_min_med_max=extrema("lower_shoe_peak_m",1000),
        accepted_flight_forward_mm_min_med_max=[1000*min(air_dx),1000*float(np.median(air_dx)),1000*max(air_dx)] if air_dx else [],
        stop_rms_m_s=case["stop"]["rms_speed_m_s"], stop_drift_m=case["stop"]["max_drift_m"])


def table(root):
    return {f.parent.relative_to(root).as_posix():cycle_diagnostics(json.loads(f.read_text()))
            for f in sorted(root.rglob("metrics.json"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    data=table(args.directory)
    if args.out:
        args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    for name,c in data.items():
        print(name, "physics",c["physically_clean"],"stop",c["stop"],"full",c["original_pass"],
              "hops",c["original_valid_events"],"cycles",c["longest_consecutive_cycles"],
              "/",c["complete_command_cycles"],"speed",round(c["forward_m_s"],3))
