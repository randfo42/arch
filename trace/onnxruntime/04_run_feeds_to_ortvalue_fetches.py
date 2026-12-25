import threading

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper
from onnxruntime.capi import _pybind_state as C
from onnxruntime.capi.onnxruntime_inference_collection import OrtValue

x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3])
y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 3])
z_info = helper.make_tensor_value_info("z", TensorProto.FLOAT, ["batch", 3])
nodes = [helper.make_node("Relu", ["x"], ["y"]), helper.make_node("Neg", ["x"], ["z"])]
graph = helper.make_graph(nodes, "relu_neg", [x_info], [y_info, z_info])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
x = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]], dtype=np.float32)
outputs = sess.run(None, {"x": x})

# 따라가기: Session._inputs_meta
x_arg = sess._inputs_meta[0]
assert (x_arg.name, x_arg.type, x_arg.shape) == ("x", "tensor(float)", ["batch", 3])
assert [(o.name, o.shape) for o in sess._outputs_meta] == [("y", ["batch", 3]), ("z", ["batch", 3])]
feed = {"x": x}
# 따라가기: Session._validate_graph_capture_run_api
sess._validate_graph_capture_run_api(None)
assert sess._sess.is_webgpu_graph_capture_enabled() is False
# 따라가기: Session._validate_input
sess._validate_input(list(feed.keys()))
# 따라가기: Session._validate_ortvalue_ownership
sess._validate_ortvalue_ownership(feed.values())
# 따라가기: Session._outputs_meta
output_names = [o.name for o in sess._outputs_meta]
assert output_names == ["y", "z"] and type(sess._sess) is C.InferenceSession
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: .def("run",
# 네이티브: onnxruntime/python/onnxruntime_pybind_mlvalue.cc :: void CreateGenericMLValue
# 네이티브: onnxruntime/core/session/inference_session.cc :: Status InferenceSession::Run(
# 네이티브: onnxruntime/core/session/inference_session.cc :: Status InferenceSession::RunImpl(
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::ValidateInputs(
# 네이티브: onnxruntime/core/framework/utils.cc :: common::Status ExecuteGraph(
# 네이티브: onnxruntime/core/framework/utils.cc :: ExecuteGraphImpl(
# 네이티브: onnxruntime/core/framework/sequential_executor.cc :: onnxruntime::Status ExecuteThePlan(
# 네이티브: onnxruntime/core/framework/stream_execution_context.cc :: void RunSince(
# 네이티브: onnxruntime/core/framework/sequential_executor.cc :: onnxruntime::Status ExecuteKernel(
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: py::object AddTensorAsPyObj(
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: pybind11::array PrimitiveTensorToNumpyOverOrtValue(
raw_outputs = sess._sess.run(output_names, feed, None)
assert type(raw_outputs) is list and all(np.array_equal(a, b) for a, b in zip(raw_outputs, outputs))
assert np.array_equal(outputs[0], np.maximum(x, 0)) and np.array_equal(outputs[1], -x)
assert type(outputs[0].base).__name__ == "PyCapsule" and not outputs[0].flags.owndata
assert outputs[0].ctypes.data != x.ctypes.data and outputs[1].ctypes.data != x.ctypes.data
assert sess.run(None, {"x": np.ones((5, 3), np.float32)})[0].shape == (5, 3)

# 따라가기: OrtValue.ortvalue_from_numpy
x_ortvalue = OrtValue.ortvalue_from_numpy(x)
assert x_ortvalue.data_ptr() == x.ctypes.data and x_ortvalue._numpy_obj is x
assert x_ortvalue.shape() == [2, 3] and x_ortvalue.data_type() == "tensor(float)"
# 따라가기: Session.run_with_ort_values
ort_outputs = sess.run_with_ort_values(None, {"x": x_ortvalue})
# 따라가기: OrtValue._get_c_value
c_feed = {"x": x_ortvalue._get_c_value()}
assert c_feed["x"] is x_ortvalue._ortvalue and type(c_feed["x"]) is C.OrtValue
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: .def("run_with_ort_values"
c_fetches = sess._sess.run_with_ort_values(c_feed, ["y", "z"], None)
assert type(c_fetches) is C.OrtValueVector and len(c_fetches) == 2
wrapped = [OrtValue(v) for v in c_fetches]
assert all(w._numpy_obj is None and w.data_ptr() != x.ctypes.data for w in wrapped)
assert np.array_equal(wrapped[1].numpy(), ort_outputs[1].numpy()) and np.array_equal(ort_outputs[1].numpy(), -x)

# 따라가기: ort.RunOptions
run_options = ort.RunOptions()
run_options.logid = "run-04"
z_only = sess.run(["z"], {"x": x}, run_options)
assert len(z_only) == 1 and np.array_equal(z_only[0], -x) and run_options.logid == "run-04"
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: .def_readwrite("terminate"
run_options.terminate = True
try:
    sess.run(None, {"x": x}, run_options)
except C.Fail as e:
    assert "Exiting due to terminate flag being set to true" in str(e)
else:
    raise AssertionError

try:
    sess.run(None, {"q": x})
except ValueError as e:
    assert type(e) is ValueError and "Required inputs (['x']) are missing" in str(e)
else:
    raise AssertionError
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::ValidateInputsOutputs(
try:
    sess._sess.run(["y"], {"q": x}, None)
except C.InvalidArgument as e:
    assert "Invalid input name: q" in str(e)
else:
    raise AssertionError
# 네이티브: onnxruntime/core/session/inference_session.cc :: static common::Status CheckTypes(
try:
    sess.run(None, {"x": x.astype(np.float64)})
except C.InvalidArgument as e:
    assert "Unexpected input data type. Actual: (tensor(double)) , expected: (tensor(float))" in str(e)
else:
    raise AssertionError
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::CheckShapes(
for bad_x, fragment in [(x[0], "Invalid rank for input: x Got: 1 Expected: 2"), (np.zeros((2, 4), np.float32), "index: 1 Got: 4 Expected: 3")]:
    try:
        sess.run(None, {"x": bad_x})
    except C.InvalidArgument as e:
        assert fragment in str(e)
    else:
        raise AssertionError

results = [None] * 4
threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, sess.run(["y"], {"x": x})[0])) for i in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert all(np.array_equal(r, outputs[0]) and r.ctypes.data != outputs[0].ctypes.data for r in results)
