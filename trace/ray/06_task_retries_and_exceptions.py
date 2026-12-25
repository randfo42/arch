import os
import tempfile

import ray
from ray import remote_function
from ray._common import ray_option_utils, signature
from ray._private import ray_constants

ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
attempt_dir = tempfile.mkdtemp()


def bump(name):
    path = os.path.join(attempt_dir, name)
    with open(path, "a") as f:
        f.write("x")
    return os.path.getsize(path)


@ray.remote
def die_once(name):
    n = bump(name)
    if n == 1:
        os._exit(1)
    return n


@ray.remote
def fail_until(name, ok_at):
    n = bump(name)
    if n < ok_at:
        raise ValueError(n)
    return n


assert ray.get(die_once.remote("a")) == 2

try:
    ray.get(fail_until.remote("b", 99))
    raise AssertionError
except ray.exceptions.RayTaskError as e:
    assert isinstance(e, ValueError)
    assert bump("b") == 2

assert ray.get(fail_until.options(retry_exceptions=[ValueError], max_retries=2).remote("c", 3)) == 3

try:
    ray.get(die_once.options(max_retries=0).remote("d"))
    raise AssertionError
except ray.exceptions.WorkerCrashedError:
    assert bump("d") == 2

# 따라가기: RemoteFunction._default_options
assert fail_until._default_options == {}
# 따라가기: ray_option_utils.task_options
table = ray_option_utils.task_options
# 따라가기: ray_constants.DEFAULT_TASK_MAX_RETRIES
assert table["max_retries"].default_value == ray_constants.DEFAULT_TASK_MAX_RETRIES == 3
assert table["retry_exceptions"].default_value is False

# 따라가기: RemoteFunction.options
wrapper = remote_function.RemoteFunction.options(fail_until, retry_exceptions=[ValueError], max_retries=2)
# 따라가기: FuncWrapper.remote
cells = type(wrapper).remote
captured = dict(zip(cells.__code__.co_freevars, (c.cell_contents for c in cells.__closure__)))
updated_options = captured["updated_options"]
assert updated_options["max_retries"] == 2 and updated_options["retry_exceptions"] == [ValueError]

# 따라가기: RemoteFunction._remote
ref = remote_function.RemoteFunction._remote(
    fail_until, args=("e", 3), kwargs={},
    serialized_runtime_env_info=captured["serialized_runtime_env_info"], **updated_options,
)
# 네이티브: src/ray/core_worker/task_submission/normal_task_submitter.cc :: task_manager_.RetryTaskIfPossible
assert ray.get(ref) == 3

worker = ray._private.worker.global_worker
retry_exception_allowlist = tuple(updated_options["retry_exceptions"])
# 따라가기: signature.flatten_args
list_args = signature.flatten_args(fail_until._function_signature, ("f", 3), {})
# 따라가기: CoreWorker.submit_task
# 네이티브: python/ray/_raylet.pyx :: def submit_task
# 네이티브: python/ray/_raylet.pyx :: def serialize_retry_exception_allowlist
refs = worker.core_worker.submit_task(
    fail_until._language, fail_until._function_descriptor, list_args, "", 1, {"CPU": 1},
    2, True, retry_exception_allowlist, "DEFAULT", b"", "{}", -1, 1, True, None, None, None,
)
# 네이티브: python/ray/_raylet.pyx :: cdef c_bool determine_if_retryable
# 네이티브: src/ray/core_worker/task_manager.cc :: bool TaskManager::RetryTaskIfPossible
assert ray.get(refs[0]) == 3

refs = worker.core_worker.submit_task(
    fail_until._language, fail_until._function_descriptor,
    signature.flatten_args(fail_until._function_signature, ("g", 3), {}), "", 1, {"CPU": 1},
    2, True, (KeyError,), "DEFAULT", b"", "{}", -1, 1, True, None, None, None,
)
try:
    ray.get(refs[0])
    raise AssertionError
except ray.exceptions.RayTaskError as e:
    assert isinstance(e, ValueError) and bump("g") == 2

refs = worker.core_worker.submit_task(
    die_once._language, die_once._function_descriptor,
    signature.flatten_args(die_once._function_signature, ("h",), {}), "", 1, {"CPU": 1},
    0, False, None, "DEFAULT", b"", "{}", -1, 1, True, None, None, None,
)
try:
    ray.get(refs[0])
    raise AssertionError
except ray.exceptions.WorkerCrashedError:
    # 네이티브: src/ray/core_worker/task_manager.cc :: bool TaskManager::FailOrRetryPendingTask
    assert bump("h") == 2

for name in os.listdir(attempt_dir):
    os.remove(os.path.join(attempt_dir, name))
os.rmdir(attempt_dir)
ray.shutdown()
