import time

import ray
from ray._private import ray_constants
from ray._raylet import MessagePackSerializer, split_buffer
from ray.core.generated.common_pb2 import Address, ErrorType
from ray.exceptions import RayTaskError

ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)


@ray.remote
def slow_square(x):
    time.sleep(1.0)
    return x * x


class BadInput(ValueError):
    pass


@ray.remote
def explode():
    raise BadInput("negative")


ref = slow_square.remote(3)
ready, not_ready = ray.wait([ref], timeout=0)
assert ready == [] and not_ready == [ref]
assert ray.get(ref) == 9

bad = explode.remote()
try:
    ray.get(bad)
except RayTaskError as e:
    user_error = e
assert isinstance(user_error, BadInput) and type(user_error).__name__ == "RayTaskError(BadInput)"

worker = ray._private.worker.global_worker
# 따라가기: ObjectRef.binary
# 네이티브: python/ray/includes/object_ref.pxi :: def binary(self)
assert len(ref.binary()) == 28 and ref.hex() == ref.binary().hex()
# 따라가기: ObjectRef.task_id
# 네이티브: python/ray/includes/object_ref.pxi :: def task_id(self)
assert ref.task_id().binary() == ref.binary()[:24]
# 따라가기: ObjectRef.job_id
assert ref.job_id() == worker.current_job_id
# 따라가기: ObjectRef.owner_address
# 네이티브: python/ray/includes/object_ref.pxi :: def owner_address(self)
owner = Address.FromString(ref.owner_address())
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::GetOwnerAddress
assert worker.core_worker.get_owner_address(ref) == ref.owner_address()
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::GetWorkerID
assert owner.worker_id == worker.core_worker.get_worker_id().binary() == worker.worker_id

# 따라가기: CoreWorker.wait
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::Wait
assert worker.core_worker.wait([ref], 1, 0, True) == ([ref], [])

# 따라가기: Worker.get_objects
values, debugger_breakpoint = worker.get_objects([ref], None)
assert values == [9] and debugger_breakpoint == b""
# 따라가기: CoreWorker.get_objects
# 네이티브: python/ray/_raylet.pyx :: def get_objects
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::Get
serialized = worker.core_worker.get_objects([ref], -1)
data, metadata, transport = serialized[0]
# 따라가기: ray_constants.OBJECT_METADATA_TYPE_CROSS_LANGUAGE
assert metadata == ray_constants.OBJECT_METADATA_TYPE_CROSS_LANGUAGE
# 따라가기: Worker._get_rdt_ids
assert worker._get_rdt_ids(serialized, [ref]) == []
# 따라가기: Worker.deserialize_objects
assert worker.deserialize_objects(serialized, [ref], rdt_objects={}) == [9]
# 따라가기: Worker.get_serialization_context
context = worker.get_serialization_context()
# 따라가기: SerializationContext.deserialize_objects
assert context.deserialize_objects(serialized, [ref], {}) == [9]
# 따라가기: SerializationContext._deserialize_object
assert context._deserialize_object(data, metadata, ref, None) == 9
# 따라가기: SerializationContext._deserialize_msgpack_data
assert context._deserialize_msgpack_data(data, metadata.split(b","), None) == 9
# 네이티브: python/ray/includes/serialization.pxi :: def split_buffer
msgpack_data, pickle5_data = split_buffer(data)
# 네이티브: python/ray/includes/serialization.pxi :: def loads(cls, s, python_deserializer=None)
assert MessagePackSerializer.loads(msgpack_data, None) == 9

# 따라가기: CoreWorker.object_exists
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::Contains
assert worker.core_worker.object_exists(ref, memory_store_only=True)
# 따라가기: ray.experimental.get_object_locations
assert ray.experimental.get_object_locations([ref])[ref]["node_ids"] == []

direct_error = None
# 따라가기: Worker.get_objects
try:
    worker.get_objects([bad], None)
except RayTaskError as e:
    direct_error = e
assert isinstance(direct_error, BadInput) and str(direct_error.cause) == "negative"
err_serialized = worker.core_worker.get_objects([bad], -1)
err_data, err_metadata, _ = err_serialized[0]
assert int(err_metadata) == ErrorType.Value("TASK_EXECUTION_EXCEPTION")
err_value = worker.deserialize_objects(err_serialized, [bad], rdt_objects={})[0]
assert type(err_value) is RayTaskError and not isinstance(err_value, BadInput)
# 따라가기: RayTaskError.as_instanceof_cause
raised = err_value.as_instanceof_cause()
assert type(raised).__name__ == type(user_error).__name__ and isinstance(raised, BadInput)

ray.shutdown()
