import array
import numpy as np
import torch
source = np.arange(6, dtype=np.float64)
lookups = []
class DecliningProtocols:
    @property
    def __array_struct__(self):
        lookups.append("__array_struct__")
        raise AttributeError
    @property
    def __array_interface__(self):
        lookups.append("__array_interface__")
        raise AttributeError
    def __array__(self, dtype=None, copy=None):
        lookups.append(("__array__", dtype, copy))
        return source
class WithBuffer(DecliningProtocols):
    def __buffer__(self, flags):
        lookups.append("__buffer__")
        return memoryview(source)
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_asarray
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: _array_fromobject_generic
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_CheckFromAny_int
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_FromAny_int
# 네이티브: numpy/_core/src/multiarray/array_coercion.c :: PyArray_DiscoverDTypeAndShape_Recursive
# 네이티브: numpy/_core/src/multiarray/ctors.c :: _array_from_array_like
# 네이티브: numpy/_core/src/multiarray/ctors.c :: _array_from_buffer_3118
from_buffer_first = np.asarray(WithBuffer())
assert lookups == ["__buffer__"] and type(from_buffer_first.base) is memoryview
lookups.clear()
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_FromStructInterface
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_FromInterface
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_FromArrayAttr_int
from_dunder_array = np.asarray(DecliningProtocols())
assert lookups == ["__array_struct__", "__array_interface__", ("__array__", None, None)]
assert from_dunder_array is source

raw = bytearray(b"\x01\x02\x03\x04")
from_view = np.asarray(memoryview(raw))
raw[0] = 9
assert from_view[0] == 9 and from_view.dtype == np.uint8 and from_view.flags.writeable
# 따라가기: np.ndarray.base
assert type(from_view.base) is memoryview and from_view.base.obj is raw
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_frombuffer
# 네이티브: numpy/_core/src/multiarray/ctors.c :: PyArray_FromBuffer
from_frombuffer = np.frombuffer(raw, dtype=np.uint8)
assert type(from_frombuffer.base) is memoryview and from_frombuffer.base.obj is raw and np.shares_memory(from_frombuffer, from_view)
readonly_bytes = np.frombuffer(b"abcd", dtype=np.uint8)
assert readonly_bytes.base == b"abcd" and not readonly_bytes.flags.writeable
from_array_module = np.asarray(ints := array.array("i", [1, 2, 3]))
ints[0] = 7
assert from_array_module[0] == 7 and from_array_module.dtype == np.int32
class InterfaceExporter:
    def __init__(self, owner):
        self.owner = owner
    @property
    def __array_interface__(self):
        return self.owner.__array_interface__
# 따라가기: np.ndarray.__array_interface__
interface = source.__array_interface__
assert {"shape", "typestr", "data", "strides", "version"} <= interface.keys() and interface["shape"] == (6,)
assert interface["typestr"] == "<f8" and interface["version"] == 3
exporter = InterfaceExporter(source)
from_interface = np.asarray(exporter)
assert from_interface.base is exporter and not from_interface.flags.owndata and from_interface.ctypes.data == interface["data"][0]
calls = []
for convert in (lambda o: np.array(o, copy=True), lambda o: np.asarray(o, dtype=np.float32),
                lambda o: np.array(o, copy=False)):
    lookups.clear()
    convert(DecliningProtocols())
    calls.append(lookups[-1])
assert calls == [("__array__", None, True), ("__array__", np.dtype(np.float32), None), ("__array__", None, False)]
assert np.array(DecliningProtocols(), copy=True) is source
assert DecliningProtocols().__array__() is np.asarray(DecliningProtocols())
try:
    np.asarray(DecliningProtocols(), dtype=np.float32, copy=False)
    raise AssertionError("copy=False should fail")
except ValueError as err:
    assert str(err).startswith("Unable to avoid copy while creating an array as requested.")

x = np.arange(4.0)
# 따라가기: np.ndarray.__dlpack__
# 네이티브: numpy/_core/src/multiarray/dlpack.c :: array_dlpack
assert repr(x.__dlpack__()).startswith('<capsule object "dltensor" ')
assert repr(x.__dlpack__(max_version=(1, 0))).startswith('<capsule object "dltensor_versioned" ')
# 따라가기: np.ndarray.__dlpack_device__
# 네이티브: numpy/_core/src/multiarray/dlpack.c :: array_dlpack_device
assert x.__dlpack_device__() == (1, 0)
class DLPackRecorder:
    def __dlpack__(self, **kwargs):
        lookups.append(kwargs)
        return x.__dlpack__(**{k: v for k, v in kwargs.items() if k != "dl_device"})
lookups.clear()
# 네이티브: numpy/_core/src/multiarray/dlpack.c :: from_dlpack
shared = np.from_dlpack(DLPackRecorder())
assert lookups == [{"dl_device": None, "copy": None, "max_version": (1, 0)}]
assert np.shares_memory(shared, x) and repr(shared.base).startswith('<capsule object "numpy_dltensor_versioned" ')
assert not np.shares_memory(np.from_dlpack(x, copy=True), x)
assert np.shares_memory(np.from_dlpack(x, copy=False, device="cpu"), x)
frozen = np.arange(3.0)
frozen.flags.writeable = False
try:
    frozen.__dlpack__()
    raise AssertionError("unversioned export of readonly should fail")
except BufferError as err:
    assert str(err).startswith("Cannot export readonly array")
frozen_import = np.from_dlpack(frozen)
assert not frozen_import.flags.writeable and np.shares_memory(frozen_import, frozen)
tensor = torch.arange(3)
from_torch = np.from_dlpack(tensor)
tensor[0] = 42
assert from_torch[0] == 42
to_torch = torch.from_dlpack(from_torch)
from_torch[1] = 77
assert to_torch[1].item() == 77 and tensor[1].item() == 77
# 네이티브: numpy/_core/src/multiarray/buffer.c :: array_getbuffer
exported = memoryview(source)
assert exported.obj is source and exported.format == "d" and exported.strides == (8,) and not exported.readonly
assert np.asarray(exported).ctypes.data == source.ctypes.data
