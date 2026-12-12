"""Independently replay only the initial state and saved absolute targets for a reviewed hop."""
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import RawTrace
from .plant import NativeWorld, digest, write_json
from .terrain import load_terrain_model


def verify(case, receipt, actor):
    results=json.loads((case/"metrics.json").read_text())
    if results["onnx_sha256"]!=digest(actor):
        raise ValueError("Trace and selected actor have different identities")
    mass=results["mass"]
    world=NativeWorld(mass,results["condition"]=="hot",load_terrain_model(mass,results["scene"]))
    world.reset(qpos=np.asarray(results["initial_qpos"]))
    trace=RawTrace(world)
    with np.load(case/"trace.npz") as original:
        for target in original["targets"]:
            world.step(target,trace)
        reproduced=trace.arrays()
        differences={}
        for name in ("pre_qpos","com","foot_force","clearance","actuator_force","drive_thermal"):
            differences[name]=float(np.max(np.abs(reproduced[name]-original[name])))
        differences["post_qpos"]=float(np.max(np.abs(reproduced["qpos"]-original["qpos"][1:])))
        differences["substep_time"]=float(np.max(np.abs(reproduced["time"]-original["contact_time"])))
        count=len(original["targets"])
    if any(v!=0. for v in differences.values()):
        raise RuntimeError(f"Action replay differs: {differences}")
    write_json(receipt,{"actor_sha256":digest(actor),"trace_sha256":digest(case/"trace.npz"),
                         "case_metrics":str((case/"metrics.json").resolve()), "actions":count,
                         "native_steps":len(trace.rows),"max_abs_differences":differences})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=Path,required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    parser.add_argument("--actor",type=Path,required=True)
    args=parser.parse_args()
    verify(args.case,args.receipt,args.actor)
