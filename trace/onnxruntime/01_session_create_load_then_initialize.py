import traceback

import numpy as np
from onnx import TensorProto, helper

import onnxruntime as ort
from onnxruntime.capi import _pybind_state as C
from onnxruntime.capi import onnxruntime_inference_collection as oic


def relu_model_bytes(elem_type):
    x_info = helper.make_tensor_value_info("x", elem_type, [2])
    y_info = helper.make_tensor_value_info("y", elem_type, [2])
    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"], name="relu")], "relu_graph", [x_info], [y_info])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10).SerializeToString()


model_bytes = relu_model_bytes(TensorProto.FLOAT)
x = np.array([-1.0, 2.0], dtype=np.float32)
sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
assert sess._model_path is None and sess._model_bytes is model_bytes and sess._sess_options_initial is None

shell = ort.InferenceSession.__new__(ort.InferenceSession)
# 따라가기: oic.Session.__init__
oic.Session.__init__(shell, enable_fallback=True)
assert shell._sess is None and shell._enable_fallback is True and shell._from_model_package is False

# 따라가기: C.get_available_providers
available_providers = C.get_available_providers()
# 따라가기: oic.check_and_normalize_provider_args
providers, provider_options = oic.check_and_normalize_provider_args(["CPUExecutionProvider"], None, available_providers)
assert providers == ["CPUExecutionProvider"] and provider_options == [{}]
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: GetDefaultCPUSessionOptions
# 따라가기: C.get_default_session_options
session_options = C.get_default_session_options()
assert session_options is not C.get_default_session_options()
assert session_options.graph_optimization_level == sess._sess_options.graph_optimization_level
session_options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
session_options.log_severity_level = 4
# 따라가기: ort.InferenceSession._register_ep_custom_ops
ort.InferenceSession._register_ep_custom_ops(shell, session_options, providers, provider_options, available_providers)

# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: py::class_<PyInferenceSession>(m, "InferenceSession"
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: sess->GetSessionHandle()->Load(arg.data(), narrow<int>(arg.size()))
# 네이티브: onnxruntime/core/session/inference_session.cc :: InferenceSession::Load(const void* model_data, int model_data_len)
# 네이티브: onnxruntime/core/graph/model.cc :: Status Model::Load(ModelProto&& model_proto
# 따라가기: C.InferenceSession
loaded = C.InferenceSession(session_options, model_bytes, False, False)
assert [arg.name for arg in loaded.inputs_meta] == ["x"] and loaded.inputs_meta[0].type == "tensor(float)"
assert loaded.model_meta.graph_name == "relu_graph" and loaded.get_providers() == []
# 네이티브: onnxruntime/core/session/inference_session.cc :: InferenceSession::GetInputOutputMemoryInfo
try:
    loaded.input_meminfos
except RuntimeError as e:
    assert str(e) == "Session has not been initialized."
else:
    raise AssertionError
# 네이티브: onnxruntime/core/session/inference_session.cc :: Status InferenceSession::RunImpl(
try:
    loaded.run(["y"], {"x": x}, None)
except C.Fail as e:
    assert type(e) is C.Fail and "Session not initialized." in str(e)
else:
    raise AssertionError

# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: "initialize_session"
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: void InitializeSession(InferenceSession* sess
# 네이티브: onnxruntime/python/onnxruntime_pybind_module.cc :: static void RegisterExecutionProviders(
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::Initialize()
# 네이티브: onnxruntime/core/session/inference_session.cc :: InferenceSession::TransformGraph(onnxruntime::Graph& graph
# 네이티브: onnxruntime/core/framework/graph_partitioner.cc :: Status GraphPartitioner::Partition(
# 네이티브: onnxruntime/core/framework/session_state.cc :: Status SessionState::FinalizeSessionState(
# 네이티브: onnxruntime/core/framework/session_state.cc :: Status SessionState::CreateKernels(
# 따라가기: initialize_session
loaded.initialize_session(providers, provider_options, set())
assert loaded.get_providers() == ["CPUExecutionProvider"] and len(loaded.input_meminfos) == 1
assignment = loaded.get_provider_graph_assignment_info()
assert [(sub.ep_name, [(n.name, n.op_type) for n in sub.get_nodes()]) for sub in assignment] == [
    ("CPUExecutionProvider", [("relu", "Relu")])
]
assert np.array_equal(loaded.run(["y"], {"x": x}, None)[0], np.array([0.0, 2.0], dtype=np.float32))
try:
    loaded.initialize_session(providers, provider_options, set())
except C.Fail as e:
    assert "Execution providers must be registered before the session is initialized." in str(e)
else:
    raise AssertionError

# 따라가기: ort.InferenceSession._bind_session
ort.InferenceSession._bind_session(shell, loaded)
assert shell._sess is loaded and shell._providers == sess._providers == ["CPUExecutionProvider"]
assert shell._provider_options == sess._provider_options == {"CPUExecutionProvider": {}}
assert [a.name for a in shell._inputs_meta] == [a.name for a in sess._inputs_meta] == ["x"]
assert [a.name for a in shell._outputs_meta] == [a.name for a in sess._outputs_meta] == ["y"]
assert shell._model_meta.graph_name == sess._model_meta.graph_name == "relu_graph"
assert np.array_equal(shell._sess.run(["y"], {"x": x}, None)[0], sess.run(None, {"x": x})[0])

# 네이티브: onnxruntime/core/session/inference_session.cc :: "Failed to load model because protobuf parsing failed."
try:
    ort.InferenceSession(b"\x08broken", providers=["CPUExecutionProvider"])
except C.InvalidProtobuf as e:
    failed_frame = traceback.extract_tb(e.__traceback__)[-1]
    # 따라가기: ort.InferenceSession._create_inference_session
    assert failed_frame.name == ort.InferenceSession._create_inference_session.__name__
    assert type(e) is C.InvalidProtobuf and not isinstance(e, (ValueError, RuntimeError))
    assert failed_frame.line.startswith("sess = C.InferenceSession(") and "INVALID_PROTOBUF" in str(e)
else:
    raise AssertionError

no_kernel = C.InferenceSession(session_options, relu_model_bytes(TensorProto.INT16), False, False)
assert no_kernel.inputs_meta[0].type == "tensor(int16)" and no_kernel.get_providers() == []
# 네이티브: onnxruntime/core/framework/session_state.cc :: static Status VerifyEachNodeIsAssignedToAnEp(
# 네이티브: onnxruntime/core/framework/session_state.cc :: "Could not find an implementation for "
try:
    no_kernel.initialize_session(providers, provider_options, set())
except C.NotImplemented as e:
    assert "Could not find an implementation for Relu(14)" in str(e)
else:
    raise AssertionError
