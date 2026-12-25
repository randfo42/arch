import time

import numpy as np
import ray
from ray._common.signature import DUMMY_TYPE

ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)


@ray.remote
def make():
    return np.ones(2_000_000, dtype=np.uint8)


@ray.remote
def make_small():
    return 41


@ray.remote
def consume(x):
    time.sleep(1.0)
    return type(x).__name__, int(np.sum(x))


@ray.remote
def consume_nested(arg):
    time.sleep(0.5)
    return isinstance(arg[0], ray.ObjectRef)


y = make.remote()
z = consume.remote(y)
assert ray.get(z) == ("ndarray", 2_000_000)
assert ray.get(consume_nested.remote([y])) is True


def wait_until(cond):
    deadline = time.monotonic() + 10
    while not cond():
        assert time.monotonic() < deadline
        time.sleep(0.05)


worker = ray._private.worker.global_worker
# 따라가기: CoreWorker.get_all_reference_counts
# 네이티브: src/ray/core_worker/reference_counter.cc :: ReferenceCounter::GetAllReferenceCounts
counts = worker.core_worker.get_all_reference_counts
key = y.hex().encode()
wait_until(lambda: counts()[key] == {"local": 1, "submitted": 0})

# 따라가기: ray._common.signature.flatten_args
list_args = ray._common.signature.flatten_args(consume._function_signature, (y,), {})
assert list_args[0] == DUMMY_TYPE and list_args[1] is y
# 따라가기: Worker.get_serialization_context
context = worker.get_serialization_context()
# 따라가기: SerializationContext.serialize
dummy = context.serialize(DUMMY_TYPE)
assert isinstance(dummy, ray._raylet.RawSerializedObject)

# 네이티브: python/ray/_raylet.pyx :: prepare_args_and_increment_put_refs
# 네이티브: python/ray/_raylet.pyx :: new CTaskArgByReference
# 네이티브: src/ray/core_worker/reference_counter.cc :: ReferenceCounter::UpdateSubmittedTaskReferences
z_again = consume.remote(y)
during = counts()[key]
assert ray.wait([z_again], timeout=0)[0] == []
assert during == {"local": 1, "submitted": 1}
assert ray.get(z_again) == ("ndarray", 2_000_000)
# 네이티브: src/ray/core_worker/reference_counter.cc :: ReferenceCounter::UpdateFinishedTaskReferences
wait_until(lambda: counts()[key] == {"local": 1, "submitted": 0})

y_small = make_small.remote()
ray.get(y_small)
small_key = y_small.hex().encode()
z_small = consume.remote(y_small)
# 네이티브: src/ray/core_worker/task_submission/dependency_resolver.cc :: InlineDependencies
# 네이티브: src/ray/core_worker/task_manager.cc :: TaskManager::OnTaskDependenciesInlined
wait_until(lambda: counts()[small_key]["submitted"] == 0)
assert ray.wait([z_small], timeout=0)[0] == []
assert ray.get(z_small) == ("int", 41)

# 따라가기: SerializationContext.serialize
nested = context.serialize([y])
# 따라가기: SerializedObject.contained_object_refs
assert nested.contained_object_refs == [y]
assert nested.total_bytes <= 100 * 1024
# 네이티브: python/ray/_raylet.pyx :: new CTaskArgByValue
z_nested = consume_nested.remote([y])
assert counts()[key] == {"local": 1, "submitted": 1}
assert ray.get(z_nested) is True
wait_until(lambda: counts()[key] == {"local": 1, "submitted": 0})

big = np.ones(2_000_000, dtype=np.uint8)
# 네이티브: src/ray/common/ray_config_def.h :: max_direct_call_object_size
assert context.serialize(big).total_bytes > 100 * 1024
before = set(counts())
# 네이티브: python/ray/_raylet.pyx :: put_serialized_object_and_increment_local_ref
z_big = consume.remote(big)
implicit_put = set(counts()) - before - {z_big.hex().encode()}
assert len(implicit_put) == 1
assert counts()[implicit_put.pop()]["local"] == 0
assert ray.get(z_big) == ("ndarray", 2_000_000)

del nested, list_args, y
# 네이티브: src/ray/core_worker/reference_counter.cc :: ReferenceCounter::RemoveLocalReference
wait_until(lambda: counts().get(key, {"local": 0})["local"] == 0)

ray.shutdown()
