import pickle

import ray
import ray._common.signature
import ray._common.utils
from ray._common import ray_option_utils
from ray._common.serialization import pickle_dumps
from ray._private.function_manager import make_function_table_key
from ray._private.ray_constants import KV_NAMESPACE_FUNCTION_TABLE
from ray._raylet import ObjectRef, PythonFunctionDescriptor
from ray.remote_function import RemoteFunction
from ray.util.placement_group import _configure_placement_group_based_on_context

ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)


@ray.remote
def add(x, y):
    return x + y


ref = add.remote(1, 2)
assert isinstance(ref, ObjectRef)
assert ray.get(ref) == 3

# 따라가기: RemoteFunction
assert isinstance(add, RemoteFunction)
# 따라가기: RemoteFunction._function
assert add._function(1, 2) == 3
# 따라가기: RemoteFunction._default_options
assert add._default_options == {}
env_info = add._serialized_base_runtime_env_info
# 따라가기: RemoteFunction._remote
ref_via_remote = RemoteFunction._remote(
    add, args=(1, 2), kwargs={}, serialized_runtime_env_info=env_info, **add._default_options
)
assert ray.get(ref_via_remote) == 3

worker = ray._private.worker.global_worker
# 따라가기: ray._common.signature.extract_signature
signature = ray._common.signature.extract_signature(add._function)
assert [p.name for p in signature] == [p.name for p in add._function_signature] == ["x", "y"]
# 따라가기: RemoteFunction._last_export_cluster_and_job
assert add._last_export_cluster_and_job == worker.current_cluster_and_job

# 따라가기: PythonFunctionDescriptor.from_function
# 네이티브: python/ray/includes/function_descriptor.pxi :: def from_function(cls, function, function_uuid)
descriptor = PythonFunctionDescriptor.from_function(add._function, add._uuid)
# 따라가기: RemoteFunction._function_descriptor
assert descriptor.function_id == add._function_descriptor.function_id
assert descriptor.function_name == "add"

# 따라가기: pickle_dumps
pickled = pickle_dumps(add._function, "Could not serialize the function add")
# 따라가기: RemoteFunction._pickled_function
assert pickle.loads(add._pickled_function)(1, 2) == pickle.loads(pickled)(1, 2) == 3

# 따라가기: FunctionActorManager.export
worker.function_actor_manager.export(add)
function_id = add._function_descriptor.function_id.binary()
# 따라가기: make_function_table_key
key = make_function_table_key(b"RemoteFunction", worker.current_job_id, function_id)
# 네이티브: python/ray/includes/gcs_client.pxi :: def internal_kv_exists
assert worker.gcs_client.internal_kv_exists(key, KV_NAMESPACE_FUNCTION_TABLE)
# 네이티브: python/ray/includes/gcs_client.pxi :: def internal_kv_get
exported = pickle.loads(worker.gcs_client.internal_kv_get(key, KV_NAMESPACE_FUNCTION_TABLE))
assert exported["function_name"] == add._function_name
assert pickle.loads(exported["function"])(1, 2) == 3

# 따라가기: ray_option_utils.task_options
task_options = {k: v.default_value for k, v in ray_option_utils.task_options.items()}
task_options.pop("max_calls", None)
# 따라가기: ray._common.utils.resources_from_ray_options
resources = ray._common.utils.resources_from_ray_options(task_options)
assert resources == {"CPU": 1}
# 따라가기: _configure_placement_group_based_on_context
placement_group = _configure_placement_group_based_on_context(
    worker.should_capture_child_tasks_in_placement_group,
    task_options["placement_group_bundle_index"], resources, {}, "add",
    placement_group=task_options["placement_group"],
)
assert placement_group.is_empty

# 따라가기: ray._common.signature.flatten_args
list_args = ray._common.signature.flatten_args(add._function_signature, [1, 2], {})
assert list_args[1::2] == [1, 2]
missing_argument = None
try:
    ray._common.signature.flatten_args(add._function_signature, [1], {})
except TypeError as e:
    missing_argument = e
assert "y" in str(missing_argument)

# 따라가기: worker.core_worker.submit_task
# 네이티브: python/ray/_raylet.pyx :: def submit_task
# 네이티브: python/ray/_raylet.pyx :: prepare_args_and_increment_put_refs
# 네이티브: python/ray/_raylet.pyx :: CCoreWorkerProcess.GetCoreWorker().SubmitTask
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::SubmitTask
object_refs = worker.core_worker.submit_task(
    add._language, add._function_descriptor, list_args, "", 1, resources,
    task_options["max_retries"], task_options["retry_exceptions"], None, "DEFAULT",
    worker.debugger_breakpoint, add._serialized_base_runtime_env_info or "{}", -1, 1,
    task_options["enable_task_events"],
    task_options["_labels"],
    task_options["label_selector"],
    task_options["fallback_strategy"],
)
assert len(object_refs) == 1 and isinstance(object_refs[0], ObjectRef)
assert object_refs[0] != ref
assert ray.get(object_refs[0]) == ray.get(ref) == 3

direct_call = None
# 따라가기: RemoteFunction.__call__
try:
    RemoteFunction.__call__(add, 1, 2)
except TypeError as e:
    direct_call = e
assert "add.remote()" in str(direct_call)

ray.shutdown()
