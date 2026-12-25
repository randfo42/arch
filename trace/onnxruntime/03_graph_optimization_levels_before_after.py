import os
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.capi import _pybind_state as C
from onnxruntime.capi.onnxruntime_inference_collection import check_and_normalize_provider_args

rng = np.random.default_rng(0)
weights = {
    "W": (3, 3, 3, 3), "B": (3,), "scale": (3,), "shift": (3,), "mean": (3,), "var": (3,),
    "W2": (3, 3, 3, 3), "b1": (5,), "b2": (5,), "Wm": (48, 5),
}
inits = [numpy_helper.from_array(rng.uniform(0.5, 1.5, s).astype(np.float32), n) for n, s in weights.items()]
inits.append(numpy_helper.from_array(np.full((1, 5), 0.5, np.float16), "w16"))
nodes = [
    helper.make_node("Identity", ["x"], ["x1"]),
    helper.make_node("Conv", ["x1", "W", "B"], ["c"], pads=[1, 1, 1, 1]),
    helper.make_node("BatchNormalization", ["c", "scale", "shift", "mean", "var"], ["bn"]),
    helper.make_node("Relu", ["bn"], ["r"]),
    helper.make_node("Conv", ["r", "W2"], ["c2"], pads=[1, 1, 1, 1]),
    helper.make_node("Add", ["c2", "r"], ["a2"]),
    helper.make_node("Relu", ["a2"], ["r2"]),
    helper.make_node("Flatten", ["r2"], ["f"]),
    helper.make_node("Add", ["b1", "b2"], ["bsum"]),
    helper.make_node("MatMul", ["f", "Wm"], ["mm"]),
    helper.make_node("Add", ["mm", "bsum"], ["y32"]),
    helper.make_node("Cast", ["y32"], ["y16"], to=TensorProto.FLOAT16),
    helper.make_node("Mul", ["y16", "w16"], ["y"]),
]
graph = helper.make_graph(
    nodes, "levels", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 5])], inits,
)
model_bytes = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString()
x = rng.normal(size=(1, 3, 4, 4)).astype(np.float32)
tmp = tempfile.TemporaryDirectory()

# 네이티브: include/onnxruntime/core/session/onnxruntime_c_api.h :: ORT_ENABLE_LAYOUT = 3
assert [int(v) for v in ort.GraphOptimizationLevel.__members__.values()] == [0, 1, 2, 3, 99]
ops, inits_of, outs = {}, {}, {}
for level in ort.GraphOptimizationLevel.__members__.values():
    so = ort.SessionOptions()
    so.log_severity_level = 3
    # 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: "graph_optimization_level"
    so.graph_optimization_level = level
    # 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: "optimized_model_filepath"
    so.optimized_model_filepath = os.path.join(tmp.name, f"opt_{level.name}.onnx")
    sess = ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"])
    saved = onnx.load(so.optimized_model_filepath)
    ops[level.name] = [(n.op_type, n.domain) for n in saved.graph.node]
    inits_of[level.name] = {i.name: i.data_type for i in saved.graph.initializer}
    outs[level.name] = sess.run(None, {"x": x})[0]
    # 따라가기: ort.InferenceSession.get_session_options
    kept = sess.get_session_options()
    assert kept.graph_optimization_level == level and kept.optimized_model_filepath == so.optimized_model_filepath

tail = [("Gemm", ""), ("Mul", ""), ("Cast", "")]
# 네이티브: onnxruntime/core/optimizer/insert_cast_transformer.cc :: InsertCastTransformer::ApplyImpl
assert ops["ORT_DISABLE_ALL"] == [("Cast", ""), ("Identity", ""), ("Conv", ""), ("BatchNormalization", ""), (
    "Relu", ""), ("Conv", ""), ("Add", ""), ("Relu", ""), ("Flatten", ""), ("MatMul", ""), ("Add", ""), ("Add", "")] + tail[1:]
assert inits_of["ORT_DISABLE_ALL"] == {n: (10 if n == "w16" else 1) for n in [*weights, "w16"]}
# 네이티브: onnxruntime/core/optimizer/graph_transformer_utils.cc :: GenerateRewriteRules
# 네이티브: onnxruntime/core/optimizer/identity_elimination.cc :: EliminateIdentity::Apply
# 네이티브: onnxruntime/core/optimizer/conv_bn_fusion.cc :: ConvBNFusion::Apply
# 네이티브: onnxruntime/core/optimizer/constant_folding.cc :: ConstantFolding::ApplyImpl
# 네이티브: onnxruntime/core/optimizer/matmul_add_fusion.cc :: MatMulAddFusion::ApplyImpl
assert ops["ORT_ENABLE_BASIC"] == [("Cast", ""), ("Conv", ""), ("Relu", ""), ("Conv", ""), ("Add", ""), (
    "Relu", ""), ("Flatten", "")] + tail
assert inits_of["ORT_ENABLE_BASIC"] == {
    "ConvBnFusion_BN_B_shift": 1, "ConvBnFusion_W_W": 1, "W2": 1, "Wm": 1, "bsum": 1, "w16": 10}
# 네이티브: onnxruntime/core/optimizer/conv_activation_fusion.cc :: ConvActivationFusion::ConvActivationFusion
assert ops["ORT_ENABLE_EXTENDED"] == [("Cast", ""), ("FusedConv", "com.microsoft"), ("Conv", ""), ("Add", ""), (
    "Relu", ""), ("Flatten", "")] + tail
# 네이티브: onnxruntime/core/optimizer/nhwc_transformer.cc :: NhwcTransformer::ApplyImpl
# 네이티브: onnxruntime/core/optimizer/nhwc_transformer.cc :: bool FloatNhwcWrapperFilter(
layout = [("Transpose", ""), ("NhwcFusedConv", "com.microsoft"), ("NhwcFusedConv", "com.microsoft"), ("Add", ""), (
    "Transpose", ""), ("Relu", ""), ("Flatten", "")] + tail
assert ops["ORT_ENABLE_LAYOUT"] == [("Cast", "")] + layout
assert inits_of["ORT_ENABLE_LAYOUT"] == inits_of["ORT_ENABLE_EXTENDED"] == inits_of["ORT_ENABLE_BASIC"]
# 네이티브: include/onnxruntime/core/optimizer/graph_transformer_level.h :: MaxLevel = Level4
# 네이티브: onnxruntime/core/optimizer/fuse_initializers_transformer.cc :: FuseInitializersTransformer::ApplyImpl
assert ops["ORT_ENABLE_ALL"] == layout
assert inits_of["ORT_ENABLE_ALL"] == {**{k: v for k, v in inits_of["ORT_ENABLE_BASIC"].items() if k != "w16"}, "FusedBack_w16": 1}
for name, out in outs.items():
    assert out.dtype == np.float16 and np.allclose(out, outs["ORT_DISABLE_ALL"], rtol=1e-2), name

so = ort.SessionOptions()
so.log_severity_level = 3
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
so.optimized_model_filepath = os.path.join(tmp.name, "opt_user_disabled.onnx")
user_sess = ort.InferenceSession(
    model_bytes, so, providers=["CPUExecutionProvider"], disabled_optimizers=["ConvActivationFusion"]
)
assert [(n.op_type, n.domain) for n in onnx.load(so.optimized_model_filepath).graph.node] == ops["ORT_ENABLE_BASIC"]

so.optimized_model_filepath = os.path.join(tmp.name, "opt_direct.onnx")
# 따라가기: check_and_normalize_provider_args
providers, provider_options = check_and_normalize_provider_args(
    ["CPUExecutionProvider"], None, C.get_available_providers()
)
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: py::class_<PyInferenceSession>(m, "InferenceSession"
c_sess = C.InferenceSession(so, model_bytes, False, False)
assert not os.path.exists(so.optimized_model_filepath)
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: "initialize_session"
# 네이티브: onnxruntime/core/session/inference_session.cc :: InferenceSession::FilterEnabledOptimizers
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::Initialize()
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::AddPredefinedTransformers(
# 네이티브: onnxruntime/core/optimizer/graph_transformer_utils.cc :: GenerateTransformers(
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::TransformGraph(
# 네이티브: onnxruntime/core/framework/graph_partitioner.cc :: Status GraphPartitioner::Partition
# 네이티브: onnxruntime/core/session/inference_session.cc :: Model::Save(*model_, session_options_.optimized_model_filepath)
c_sess.initialize_session(providers, provider_options, {"ConvActivationFusion"})
assert os.path.exists(so.optimized_model_filepath)
assert [(n.op_type, n.domain) for n in onnx.load(so.optimized_model_filepath).graph.node] == ops["ORT_ENABLE_BASIC"]
assert c_sess.get_providers() == user_sess.get_providers() == ["CPUExecutionProvider"]
assert np.allclose(user_sess.run(None, {"x": x})[0], outs["ORT_ENABLE_EXTENDED"], rtol=1e-2)
tmp.cleanup()
