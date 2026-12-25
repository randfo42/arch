import math, os, tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from onnxruntime.capi import _pybind_state as C
from onnxruntime.capi.onnxruntime_inference_collection import check_and_normalize_provider_args


def make_model(nodes, opsets, elem=TensorProto.FLOAT):
    inputs = [helper.make_tensor_value_info("X", elem, [2, 3]), helper.make_tensor_value_info("W", elem, [3, 3])]
    graph = helper.make_graph(nodes, "g", inputs, [helper.make_tensor_value_info("Y", elem, [2, 3])])
    imports = [helper.make_opsetid(d, v) for d, v in opsets]
    return helper.make_model(graph, opset_imports=imports, ir_version=10).SerializeToString()


contrib_nodes = [
    helper.make_node("FusedMatMul", ["X", "W"], ["M"], domain="com.microsoft", alpha=2.0),
    helper.make_node("Gelu", ["M"], ["G"], domain="com.microsoft"),
    helper.make_node("Relu", ["G"], ["Y"]),
]
model = make_model(contrib_nodes, [("", 17), ("com.microsoft", 1)])
X = (np.arange(6, dtype=np.float32).reshape(2, 3) - 2.5) / 3
W = np.eye(3, dtype=np.float32)
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
(y,) = sess.run(None, {"X": X, "W": W})
gelu = np.vectorize(lambda v: 0.5 * v * (1 + math.erf(v / math.sqrt(2))))
assert np.allclose(y, np.maximum(gelu(2 * X @ W), 0), atol=1e-6) and sess.get_providers() == ["CPUExecutionProvider"]

# 네이티브: onnxruntime/python/onnxruntime_pybind_schema.cc :: get_all_operator_schema
schemas = {(s.domain, s.name, s.since_version): s for s in C.get_all_operator_schema()}
# 네이티브: onnxruntime/core/graph/contrib_ops/contrib_defs.cc :: ONNX_MS_OPERATOR_SET_SCHEMA(Gelu, 1,
assert schemas[("com.microsoft", "Gelu", 1)].file.endswith("onnxruntime/core/graph/contrib_ops/contrib_defs.cc")
assert ("", "Gelu", 20) in schemas and "contrib_defs" not in schemas[("", "Gelu", 20)].file
relu_since = sorted(v for d, n, v in schemas if (d, n) == ("", "Relu"))
assert relu_since == [1, 6, 13, 14] and max(v for v in relu_since if v <= 17) == 14

# 네이티브: onnxruntime/python/onnxruntime_pybind_schema.cc :: get_registered_ep_kernel_defs
cpu_defs = C.get_registered_ep_kernel_defs("CPUExecutionProvider")
kernels = {}
for k in cpu_defs:
    kernels.setdefault((k.domain, k.op_name), set()).add((k.version_range, tuple(k.type_constraints.get("T", ()))))
INF = 2147483647
# 네이티브: onnxruntime/contrib_ops/cpu/cpu_contrib_kernels.cc :: RegisterCpuContribKernels
assert kernels[("com.microsoft", "Gelu")] == {((1, INF), ("tensor(float)",))}
assert kernels[("com.microsoft", "FusedMatMul")] == {((1, INF), ("tensor(float)",)), ((1, INF), ("tensor(double)",))}
assert kernels[("", "Gelu")] == {((20, INF), ("tensor(float)",))}
relu_14 = {types for (lo, hi), types in kernels[("", "Relu")] if lo <= 14 <= hi}
assert ("tensor(int8)",) in relu_14 and ("tensor(int64)",) not in relu_14
assert {k.provider for k in cpu_defs} == {"CPUExecutionProvider"} and C.get_registered_ep_kernel_defs("CoreMLExecutionProvider") == []

no_import = make_model(contrib_nodes, [("", 17)])
with tempfile.TemporaryDirectory() as tmp:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.optimized_model_filepath = os.path.join(tmp, "loaded.onnx")
    # 네이티브: onnxruntime/core/graph/model.cc :: schema_registry->GetLatestOpsetVersions(false)
    sess_no_import = ort.InferenceSession(no_import, so, providers=["CPUExecutionProvider"])
    loaded_imports = {o.domain: o.version for o in onnx.load(so.optimized_model_filepath).opset_import}
assert [o.domain for o in onnx.load_from_string(no_import).opset_import] == [""]
assert loaded_imports[""] == 17 and loaded_imports["com.microsoft"] == 1 and "ai.onnx.ml" in loaded_imports
assert np.array_equal(sess_no_import.run(None, {"X": X, "W": W})[0], y)

# 따라가기: check_and_normalize_provider_args
providers, provider_options = check_and_normalize_provider_args(["CPUExecutionProvider"], None, C.get_available_providers())
# 따라가기: C.get_default_session_options
default_so = C.get_default_session_options()

unknown_op = helper.make_node("MyOp", ["X", "W"], ["Y"], domain="my.domain")
# 네이티브: onnxruntime/core/graph/graph.cc :: checker::check_node(*orig_node_proto, ctx, lsc)
try:
    C.InferenceSession(default_so, make_model([unknown_op], [("", 17)]), False, False)
except C.InvalidGraph as e:
    assert "No opset import for domain 'my.domain'" in str(e)
else:
    raise AssertionError
# 네이티브: onnxruntime/core/graph/graph.cc :: Status Graph::VerifyNodeAndOpMatch
# 네이티브: onnxruntime/core/graph/graph.cc :: SetOpSchemaFromRegistryForNode(node);
# 네이티브: onnxruntime/core/graph/graph.cc :: is not a registered function/op
try:
    C.InferenceSession(default_so, make_model([unknown_op], [("", 17), ("my.domain", 1)]), False, False)
except C.Fail as e:
    assert "my.domain:MyOp(-1) is not a registered function/op" in str(e)
else:
    raise AssertionError

int64_nodes = [helper.make_node("MatMul", ["X", "W"], ["M"]), helper.make_node("Relu", ["M"], ["Y"])]
int64_model = make_model(int64_nodes, [("", 17)], TensorProto.INT64)
c_sess = C.InferenceSession(default_so, int64_model, False, False)
assert [i.type for i in c_sess.inputs_meta] == ["tensor(int64)", "tensor(int64)"]
# 따라가기: C.InferenceSession.initialize_session
# 네이티브: onnxruntime/core/framework/execution_provider.cc :: kernel_lookup.LookUpKernel(node)
# 네이티브: onnxruntime/core/framework/kernel_registry.cc :: Status KernelRegistry::TryFindKernelImpl
# 네이티브: onnxruntime/core/framework/session_state.cc :: VerifyEachNodeIsAssignedToAnEp(graph_, logger_, execution_providers_)
try:
    c_sess.initialize_session(providers, provider_options, set())
except C.NotImplemented as e:
    assert "Could not find an implementation for Relu(14)" in str(e)
else:
    raise AssertionError

ext_so = ort.SessionOptions()
# 따라가기: ort.SessionOptions.register_custom_ops_library
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: "register_custom_ops_library"
# 네이티브: onnxruntime/core/session/abi_session_options.cc :: OrtSessionOptions::RegisterCustomOpsLibrary
for library, fragment in [("/nonexistent/libmyops.dylib", "Failed to load library"), ("/usr/lib/libz.1.dylib", "RegisterCustomOps")]:
    try:
        ext_so.register_custom_ops_library(library)
    except C.Fail as e:
        assert fragment in str(e) and not isinstance(e, RuntimeError)
    else:
        raise AssertionError
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: RegisterCustomOpDomains(sess.get(), so_snapshot.options)
try:
    ort.InferenceSession(make_model([unknown_op], [("", 17), ("my.domain", 1)]), ext_so, providers=providers)
except C.Fail as e:
    assert "is not a registered function/op" in str(e)
else:
    raise AssertionError
