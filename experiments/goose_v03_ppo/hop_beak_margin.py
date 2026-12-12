"""Deploy a small inward moving beak target on a standalone hopping ONNX."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort


def add_margin(source, output, inward):
    if not 0 < inward <= .02:
        raise ValueError("Expected a small positive position margin in radians")
    model=onnx.load(source)
    old_name=model.graph.output[0].name
    command=next(x.name for x in model.graph.input if x.type.tensor_type.shape.dim[1].dim_value==3)
    props={p.key:p.value for p in model.metadata_props}
    idx=json.loads(props["joint_order"]).index("beak_input_rotor")
    margin=np.zeros((1,18),np.float32)
    # The live motion targets are 80% new and 20% previous. The original
    # zero-speed branch decays its previous beak target at its own rate.
    margin[0,idx]=-.80*inward
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([0],np.int64),"hop_beak_command_column"),
        numpy_helper.from_array(np.array([0.],np.float32),"hop_beak_zero"),
        numpy_helper.from_array(margin,"hop_beak_inward_vector")])
    out="targets_with_beak_margin"
    model.graph.node.extend([
        helper.make_node("Gather",[command,"hop_beak_command_column"],["hop_beak_speed"],axis=1),
        helper.make_node("Greater",["hop_beak_speed","hop_beak_zero"],["hop_beak_active"]),
        helper.make_node("Where",["hop_beak_active","hop_beak_inward_vector","hop_beak_zero"],["hop_beak_delta"]),
        helper.make_node("Add",[old_name,"hop_beak_delta"],[out])])
    model.graph.output[0].name=out
    props.update(beak_inward_target_rad=str(inward),source_actor_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    helper.set_model_props(model,props)
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,output)
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    a,b=[ort.InferenceSession(str(p),options,providers=["CPUExecutionProvider"]) for p in (source,output)]
    rng=np.random.default_rng(102)
    inputs={}
    for info in a.get_inputs():
        value=rng.normal(0,.1,(20,info.shape[1])).astype(np.float32)
        if info.name==command:
            value[:10,0]=0.
            value[10:,0]=.3
        inputs[info.name]=value
    base=a.run(None,inputs)[0]
    adjusted=b.run(None,inputs)[0]
    np.testing.assert_array_equal(base[:10],adjusted[:10])
    np.testing.assert_array_equal(np.delete(base,idx,1),np.delete(adjusted,idx,1))
    np.testing.assert_allclose(base[10:,idx]+margin[0,idx],adjusted[10:,idx],atol=2e-7,rtol=0.)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source",type=Path)
    arg.add_argument("output",type=Path)
    arg.add_argument("--radians",type=float,required=True)
    args=arg.parse_args()
    add_margin(args.source,args.output,args.radians)
