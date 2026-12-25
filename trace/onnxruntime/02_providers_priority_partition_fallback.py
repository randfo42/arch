import contextlib
import io
import warnings

import onnxruntime as ort
from onnx import TensorProto, helper
from onnxruntime.capi import _pybind_state as C
from onnxruntime.capi import onnxruntime_inference_collection as oic

nodes = [
    helper.make_node("Relu", ["X"], ["r"], name="relu"),
    helper.make_node("Erf", ["r"], ["e"], name="erf"),
    helper.make_node("Mul", ["e", "r"], ["Y"], name="mul"),
]
x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
graph = helper.make_graph(nodes, "g", [x_info], [helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
model_bytes = model.SerializeToString()
sess_options = ort.SessionOptions()
sess_options.log_severity_level = 3
sess_options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
providers = ["CUDAExecutionProvider", ("CoreMLExecutionProvider", {"ModelFormat": "NeuralNetwork"})]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    sess = ort.InferenceSession(model_bytes, sess_options, providers=providers)
assert sess.get_providers() == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
assert any("'CUDAExecutionProvider' is not in available provider names" in str(w.message) for w in caught)

# 네이티브: onnxruntime/core/providers/get_execution_providers.cc :: GetAvailableExecutionProviderNames()
available = C.get_available_providers()
assert available == ort.get_available_providers() == ["CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"]
assert "CUDAExecutionProvider" in ort.get_all_providers() and "CUDAExecutionProvider" not in available
# 따라가기: InferenceSession._fallback_providers
assert sess._fallback_providers == ["CPUExecutionProvider"] and sess._enable_fallback is True
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    # 따라가기: oic.check_and_normalize_provider_args
    names, options = oic.check_and_normalize_provider_args(providers, None, available)
assert names == ["CUDAExecutionProvider", "CoreMLExecutionProvider"] and options == [{}, {"ModelFormat": "NeuralNetwork"}]
assert len(caught) == 1
try:
    oic.check_and_normalize_provider_args(providers, [{}, {}], available)
except ValueError as e:
    assert "Only string values for 'providers'" in str(e)
else:
    raise AssertionError

raw = C.InferenceSession(sess_options, model_bytes, False, False)
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: "initialize_session"
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: void InitializeSession(InferenceSession* sess,
# 네이티브: onnxruntime/python/onnxruntime_pybind_module.cc :: static void RegisterExecutionProviders
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: std::unique_ptr<IExecutionProvider> CreateExecutionProviderInstance
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: CreateExecutionProviderFactoryInstance
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::Initialize()
# 네이티브: onnxruntime/core/session/inference_session.cc :: if (!have_cpu_ep)
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::TransformGraph
# 네이티브: onnxruntime/core/framework/graph_partitioner.cc :: Status GraphPartitioner::Partition
# 네이티브: onnxruntime/core/framework/graph_partitioner.cc :: static Status PartitionOnnxFormatModel(
# 네이티브: onnxruntime/core/framework/graph_partitioner.cc :: static Status PartitionOnnxFormatModelImpl
# 네이티브: onnxruntime/core/framework/graph_partitioner.cc :: static Status GetCapabilityForEP
# 네이티브: onnxruntime/core/providers/coreml/coreml_execution_provider.cc :: CoreMLExecutionProvider::GetCapability
# 네이티브: onnxruntime/core/session/inference_session.cc :: CreateEpAssignedSubgraph
raw.initialize_session(names, options, set())
assert raw.get_providers() == sess.get_providers()
assert raw.get_provider_options()["CoreMLExecutionProvider"]["ModelFormat"] == "NeuralNetwork"

# 따라가기: oic.Session.get_provider_graph_assignment_info
subgraphs = sess.get_provider_graph_assignment_info()
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: kOrtSessionOptionsRecordEpGraphAssignmentInfo
raw_subgraphs = raw.get_provider_graph_assignment_info()
assignment = {node.name: (sg.ep_name, node.op_type) for sg in subgraphs for node in sg.get_nodes()}
assert assignment == {
    "relu": ("CoreMLExecutionProvider", "Relu"),
    "erf": ("CPUExecutionProvider", "Erf"),
    "mul": ("CoreMLExecutionProvider", "Mul"),
}
assert [sg.ep_name for sg in raw_subgraphs] == [sg.ep_name for sg in subgraphs]
quiet_options = ort.SessionOptions()
quiet_options.log_severity_level = 3
try:
    ort.InferenceSession(model_bytes, quiet_options, providers=["CPUExecutionProvider"]).get_provider_graph_assignment_info()
except C.Fail as e:
    assert "session.record_ep_graph_assignment_info" in str(e)
else:
    raise AssertionError

old_c_sess = sess._sess
sess.set_providers(["CPUExecutionProvider"])
assert sess._sess is not old_c_sess and sess.get_providers() == ["CPUExecutionProvider"]
# 따라가기: oic.InferenceSession._reset_session
sess._reset_session(["CoreMLExecutionProvider"], None)
assert sess.get_providers() == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
# 따라가기: oic.InferenceSession._create_inference_session
sess._create_inference_session(["CPUExecutionProvider"], None)
assert {sg.ep_name for sg in sess.get_provider_graph_assignment_info()} == {"CPUExecutionProvider"}

bad_providers = [("CoreMLExecutionProvider", {"ModelFormat": "bogus"})]
captured = io.StringIO()
with contextlib.redirect_stdout(captured):
    fallen = ort.InferenceSession(model_bytes, quiet_options, providers=bad_providers)
assert fallen.get_providers() == ["CPUExecutionProvider"] and fallen._enable_fallback is False
assert "Falling back to ['CPUExecutionProvider']" in captured.getvalue()
try:
    ort.InferenceSession(model_bytes, quiet_options, providers=bad_providers, enable_fallback=0)
except RuntimeError as e:
    assert "Invalid value for option ModelFormat: bogus" in str(e)
else:
    raise AssertionError
try:
    # 따라가기: oic.InferenceSession._create_inference_session
    # 네이티브: onnxruntime/core/providers/coreml/coreml_options.cc :: "Invalid value for option "
    fallen._create_inference_session(bad_providers, None)
except RuntimeError as e:
    assert "Invalid value for option ModelFormat" in str(e)
else:
    raise AssertionError
fallen._create_inference_session(fallen._fallback_providers, None)
# 따라가기: oic.Session.disable_fallback
fallen.disable_fallback()
assert fallen._enable_fallback is False and fallen.get_providers() == ["CPUExecutionProvider"]
