import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper
from onnxruntime.capi import _pybind_state as C
from onnxruntime.capi.onnxruntime_inference_collection import IOBinding, OrtDevice, Session

graph = helper.make_graph(
    [helper.make_node("Relu", ["x"], ["y"])],
    "relu",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
x = np.array([[-1, 2, -3], [4, -5, 6]], dtype=np.float32)

io = sess.io_binding()
io.bind_cpu_input("x", x)
io.bind_output("y")
sess.run_with_iobinding(io)
y = io.copy_outputs_to_cpu()[0]
assert np.array_equal(y, np.maximum(x, 0)) and np.array_equal(y, sess.run(None, {"x": x})[0])

# 따라가기: Session.io_binding
io2 = Session.io_binding(sess)
assert type(io2) is IOBinding and io2._session is sess._sess
# 네이티브: onnxruntime/python/onnxruntime_pybind_iobinding.cc :: py::class_<SessionIOBinding> session_io_binding(m, "SessionIOBinding")
raw = C.SessionIOBinding(sess._sess)
assert type(io2._iobinding) is type(raw)

# 따라가기: IOBinding.bind_cpu_input
io2.bind_cpu_input("x", x)
# 따라가기: IOBinding._numpy_obj_references
assert io2._numpy_obj_references["x"] is x and io2._bound_inputs == {"x": None}
# 네이티브: onnxruntime/python/onnxruntime_pybind_iobinding.cc :: CreateGenericMLValue(px.second, GetAllocator(), name, arr_on_cpu, &ml_value, true)
# 네이티브: onnxruntime/core/session/IOBinding.cc :: common::Status IOBinding::BindInput
# 네이티브: onnxruntime/core/session/IOBinding.cc :: utils::CopyOneInputAcrossDevices(session_state_, name, ml_value, new_mlvalue)
# 네이티브: onnxruntime/core/framework/utils.cc :: if (CanSourceSatisfyTarget(copy_info.source_device, copy_info.target_device))
raw.bind_input("x", x)

# 따라가기: OrtDevice.make
cpu0 = OrtDevice.make("cpu", 0)
assert cpu0.device_type() == C.OrtDevice.cpu() and cpu0.device_id() == 0
# 따라가기: IOBinding.bind_output
io2.bind_output("y")
# 네이티브: onnxruntime/core/session/IOBinding.cc :: common::Status IOBinding::BindOutput(const std::string& name, OrtDevice device)
raw.bind_output("y", cpu0._get_c_device())

# 따라가기: Session.run_with_iobinding
sess.run_with_iobinding(io2)
# 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: status = sess->GetSessionHandle()->Run(*io_binding.Get());
# 네이티브: onnxruntime/core/session/inference_session.cc :: common::Status InferenceSession::Run(const RunOptions& run_options, IOBinding& io_binding)
sess._sess.run_with_iobinding(raw, None)

# 따라가기: IOBinding.get_outputs
outs = io2.get_outputs()
assert len(outs) == 1 and type(outs[0]) is ort.OrtValue and outs[0].device_name() == "cpu"
ort_alloc_ptr = outs[0].data_ptr()
# 따라가기: IOBinding.copy_outputs_to_cpu
y_copy = io2.copy_outputs_to_cpu()[0]
# 네이티브: onnxruntime/python/onnxruntime_pybind_iobinding.cc :: PrimitiveTensorToNumpyFromDevice(ort_value, &dtm)
y_raw = raw.copy_outputs_to_cpu()[0]
assert np.array_equal(y_raw, y) and np.array_equal(y_copy, y) and y_copy.ctypes.data != ort_alloc_ptr

x[0, 0] = 10.0
sess.run_with_iobinding(io2)
assert io2.get_outputs()[0].data_ptr() == ort_alloc_ptr
assert io2.copy_outputs_to_cpu()[0][0, 0] == 10.0

buf = np.full((2, 3), -7.0, dtype=np.float32)
# 네이티브: onnxruntime/python/onnxruntime_pybind_iobinding.cc :: void BindOutput(SessionIOBinding* io_binding
io2.bind_output("y", "cpu", 0, np.float32, [2, 3], buf.ctypes.data)
sess.run_with_iobinding(io2)
assert io2.get_outputs()[0].data_ptr() == buf.ctypes.data and np.array_equal(buf, np.maximum(x, 0))
try:
    io2.bind_output("y", "cpu", 0, np.float32, None, buf.ctypes.data)
except ValueError as e:
    assert "`element_type` and `shape`" in str(e)
else:
    raise AssertionError

# 따라가기: OrtValue.ortvalue_from_numpy
x_val = ort.OrtValue.ortvalue_from_numpy(x * 2)
out_buf = np.zeros((2, 3), dtype=np.float32)
out_val = ort.OrtValue.ortvalue_from_numpy(out_buf)
assert out_val.data_ptr() == out_buf.ctypes.data
# 따라가기: IOBinding.bind_ortvalue_input
io2.bind_ortvalue_input("x", x_val)
# 따라가기: IOBinding.bind_ortvalue_output
# 네이티브: onnxruntime/core/session/IOBinding.cc :: common::Status IOBinding::BindOutput(const std::string& name, const OrtValue& ml_value)
io2.bind_ortvalue_output("y", out_val)
assert io2._bound_inputs["x"] is x_val and io2._bound_outputs["y"] is out_val
for _ in range(2):
    sess.run_with_iobinding(io2)
assert io2.get_outputs()[0].data_ptr() == out_buf.ctypes.data and np.array_equal(out_buf, np.maximum(x * 2, 0))

try:
    io2.bind_cpu_input("nope", x)
except RuntimeError as e:
    # 네이티브: onnxruntime/python/onnxruntime_pybind_state.cc :: "Failed to find NodeArg with name: "
    assert str(e) == "Failed to find NodeArg with name: nope in the def list"
else:
    raise AssertionError
io2.bind_output("nope")
try:
    sess.run_with_iobinding(io2)
except RuntimeError as e:
    # 네이티브: onnxruntime/core/session/inference_session.cc :: "Invalid output name:"
    assert str(e) == "Error in execution: Invalid output name: nope"
else:
    raise AssertionError

# 따라가기: IOBinding.clear_binding_outputs
# 네이티브: onnxruntime/core/session/IOBinding.cc :: void IOBinding::ClearOutputs()
io2.clear_binding_outputs()
assert io2._bound_outputs == {} and len(io2.get_outputs()) == 0
io2.bind_output("y")
sess.run_with_iobinding(io2)
assert np.array_equal(io2.copy_outputs_to_cpu()[0], np.maximum(x * 2, 0))
