import numpy as np
import ray
import ray.cloudpickle
from ray._private import ray_constants
from ray._raylet import (
    Buffer,
    MessagePackSerializedObject,
    Pickle5SerializedObject,
    Pickle5Writer,
    SubBuffer,
    split_buffer,
    unpack_pickle5_buffers,
)

ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)

arr = np.arange(1_000_000, dtype=np.float64)
ref = ray.put(arr)
out = ray.get(ref)
out_again = ray.get(ref)
assert np.array_equal(out, arr)
assert not out.flags.owndata and not out.flags.writeable
assert np.shares_memory(out, out_again) and not np.shares_memory(out, arr)
try:
    out[0] = 1
    write_blocked = False
except ValueError:
    write_blocked = True
assert write_blocked

small = {"k": [1, 2]}
small_ref = ray.put(small)
assert ray.get(small_ref) == small and ray.get(small_ref) is not ray.get(small_ref)

worker = ray._private.worker.global_worker
# 따라가기: Worker.put_object
ref_via_worker = worker.put_object(arr)
assert np.shares_memory(ray.get(ref_via_worker), ray.get(ref_via_worker))
# 따라가기: Worker.get_serialization_context
context = worker.get_serialization_context()
# 따라가기: SerializationContext.serialize
serialized = context.serialize(arr)
assert isinstance(serialized, MessagePackSerializedObject)
assert serialized.metadata == ray_constants.OBJECT_METADATA_TYPE_PYTHON
assert serialized.total_bytes > arr.nbytes and serialized.contained_object_refs == []
assert context.serialize(small).metadata == ray_constants.OBJECT_METADATA_TYPE_CROSS_LANGUAGE
# 따라가기: SerializationContext._serialize_to_msgpack
assert context._serialize_to_msgpack(arr).total_bytes == serialized.total_bytes
# 따라가기: SerializationContext._serialize_to_pickle5
pickle5_obj = context._serialize_to_pickle5(ray_constants.OBJECT_METADATA_TYPE_PYTHON, [arr])
assert isinstance(pickle5_obj, Pickle5SerializedObject)
assert arr.nbytes < pickle5_obj.total_bytes < serialized.total_bytes

writer = Pickle5Writer()
# 따라가기: SerializationContext.set_in_band_serialization
context.set_in_band_serialization()
assert context.is_in_band_serialization()
# 따라가기: Pickle5Writer.buffer_callback
# 네이티브: python/ray/includes/serialization.pxi :: def buffer_callback(self, pickle_buffer)
inband = ray.cloudpickle.dumps([arr], protocol=5, buffer_callback=writer.buffer_callback)
# 따라가기: SerializationContext.set_out_of_band_serialization
context.set_out_of_band_serialization()
# 따라가기: Pickle5Writer.get_total_bytes
assert len(inband) < 1000 and writer.get_total_bytes(inband) == pickle5_obj.total_bytes

# 따라가기: worker.core_worker
# 네이티브: python/ray/_raylet.pyx :: cdef put_serialized_object_and_increment_local_ref
# 네이티브: src/ray/core_worker/core_worker.cc :: Status CoreWorker::CreateOwnedAndIncrementLocalRef
# 네이티브: src/ray/core_worker/store_provider/plasma_store_provider.cc :: Status CoreWorkerPlasmaStoreProvider::Create
# 네이티브: src/ray/object_manager/plasma/client.cc :: Status PlasmaClient::CreateAndSpillIfNeeded
# 네이티브: python/ray/includes/serialization.pxi :: cdef void write_to(self, const uint8_t[:] inband, uint8_t[:] data,
# 네이티브: src/ray/core_worker/core_worker.cc :: Status CoreWorker::SealOwned
ref2 = worker.core_worker.put_object(serialized, pin_object=True, inline_small_object=True, _is_experimental_channel=False)
assert ref2 != ref and np.array_equal(ray.get(ref2), arr)
assert worker.core_worker.object_exists(ref2) and not worker.core_worker.object_exists(ref2, memory_store_only=True)

# 따라가기: Worker.get_objects
[via_worker], _breakpoint = worker.get_objects([ref2])
assert np.array_equal(via_worker, arr) and not via_worker.flags.owndata

# 따라가기: CoreWorker.get_objects
# 네이티브: src/ray/core_worker/core_worker.cc :: Status CoreWorker::Get(
# 네이티브: src/ray/object_manager/plasma/client.cc :: class PlasmaBuffer
[(data, metadata, _transport)] = worker.core_worker.get_objects([ref2], -1)
assert isinstance(data, Buffer) and metadata == ray_constants.OBJECT_METADATA_TYPE_PYTHON
plasma_bytes = np.frombuffer(data, dtype=np.uint8)
assert plasma_bytes.size == serialized.total_bytes and plasma_bytes.flags.writeable

# 따라가기: SerializationContext.deserialize_objects
[via_context] = context.deserialize_objects([(data, metadata, None)], [ref2], {})
# 따라가기: SerializationContext._deserialize_object
via_object = context._deserialize_object(data, metadata, ref2, None)
# 따라가기: SerializationContext._deserialize_msgpack_data
via_msgpack = context._deserialize_msgpack_data(data, metadata.split(b","), None)
# 따라가기: split_buffer
msgpack_view, pickle5_view = split_buffer(data)
# 따라가기: SerializationContext._deserialize_pickle5_data
via_pickle5 = context._deserialize_pickle5_data(pickle5_view, None)
# 따라가기: unpack_pickle5_buffers
in_band, oob_buffers = unpack_pickle5_buffers(pickle5_view)
assert len(oob_buffers) == 1 and isinstance(oob_buffers[0], SubBuffer)
assert memoryview(oob_buffers[0]).readonly and memoryview(oob_buffers[0]).nbytes == arr.nbytes
# 따라가기: ray.cloudpickle.loads
[via_loads] = ray.cloudpickle.loads(in_band, buffers=oob_buffers)

for view in (via_worker, via_context, via_object, via_msgpack, via_pickle5[0], via_loads):
    assert np.array_equal(view, arr) and not view.flags.writeable
    assert isinstance(view.base.base, SubBuffer)
    assert np.shares_memory(view, plasma_bytes)
assert isinstance(out.base.base, SubBuffer)

ray.shutdown()
