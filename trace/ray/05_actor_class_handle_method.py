import os

import ray
from ray._private.function_manager import make_function_table_key
from ray._private.ray_constants import KV_NAMESPACE_FUNCTION_TABLE
from ray.actor import ActorClass, ActorHandle, ActorMethod, _ActorClassMethodMetadata

ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)


@ray.remote
class Counter:
    def __init__(self):
        self.n = 0

    def incr(self):
        self.n += 1
        return self.n

    def pid(self):
        return os.getpid()


c = Counter.remote()
assert ray.get([c.incr.remote() for _ in range(3)]) == [1, 2, 3]
actor_pid = ray.get(c.pid.remote())
assert actor_pid != os.getpid()
assert ray.get(c.pid.remote()) == actor_pid

# 따라가기: ray.actor.ActorClass
assert isinstance(Counter, ActorClass)
# 따라가기: ray.actor.ActorClass.__ray_metadata__
meta = Counter.__ray_metadata__
# 따라가기: ray.actor._ActorClassMetadata.modified_class
assert hasattr(meta.modified_class, "incr") and meta.class_name == "Counter"
# 따라가기: ray.actor._ActorClassMethodMetadata
assert isinstance(meta.method_meta, _ActorClassMethodMetadata)
assert {"__init__", "incr", "pid"} <= set(meta.method_meta.methods)
# 따라가기: ray.actor.ActorClass._default_options
assert Counter._default_options == {}

try:
    Counter()
except TypeError as e:
    assert "Counter.remote()" in str(e)

worker = ray._private.worker.global_worker
# 따라가기: ray.actor.ActorClass._remote
# 네이티브: python/ray/_raylet.pyx :: def create_actor
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::CreateActor
c2 = Counter._remote(args=[], kwargs={}, **Counter._default_options)
# 따라가기: ray.actor._ActorClassMetadata.last_export_cluster_and_job
assert meta.last_export_cluster_and_job == worker.current_cluster_and_job
# 따라가기: ray._private.function_manager.make_function_table_key
class_key = make_function_table_key(
    b"ActorClass", worker.current_job_id, meta.actor_creation_function_descriptor.function_id.binary()
)
# 네이티브: python/ray/includes/gcs_client.pxi :: def internal_kv_get
assert worker.gcs_client.internal_kv_get(class_key, KV_NAMESPACE_FUNCTION_TABLE) is not None
# 따라가기: ray.actor.ActorHandle._ray_actor_id
actor_id = c2._ray_actor_id
assert isinstance(actor_id, ray.ActorID) and c2._actor_id == actor_id != c._ray_actor_id
# 따라가기: ray.actor.ActorHandle
assert isinstance(c2, ActorHandle)
# 따라가기: ray.actor.ActorHandle._ray_method_signatures
assert {"incr", "pid"} <= set(c2._ray_method_signatures)
# 따라가기: ray.actor.ActorHandle._ray_method_num_returns
assert c2._ray_method_num_returns["incr"] is None
# 따라가기: ray.actor.ActorHandle._method_shells
assert "incr" in c2._method_shells
assert ray.get(c2.incr.remote()) == 1
assert ray.get(c2.pid.remote()) not in (os.getpid(), actor_pid)
# 따라가기: ray._private.state.actors
info = ray._private.state.actors(actor_id.hex())
assert info["State"] == "ALIVE" and info["ActorClassName"] == "Counter"

# 따라가기: ray.actor.ActorHandle.__getattr__
method = ActorHandle.__getattr__(c, "incr")
assert isinstance(method, ActorMethod) and method._actor is c and method._num_returns == 1
# 따라가기: ray.actor._ActorMethodMetadata.bind
assert c._method_shells["incr"].bind(c)._method_name == method._method_name == "incr"
# 따라가기: ray.actor.ActorMethod.remote
ref4 = ActorMethod.remote(method)
# 따라가기: ray.actor.ActorMethod._remote
ref5 = ActorMethod._remote(method, args=[], kwargs={})
# 따라가기: ray.actor.ActorHandle._actor_method_call
ref6 = ActorHandle._actor_method_call(
    c, "incr", args=[], kwargs={}, num_returns=method._num_returns, max_task_retries=0,
    retry_exceptions=False, enable_task_events=method._enable_task_events,
)
# 따라가기: ray.actor.ActorHandle._ray_function_descriptor
descriptor = c._ray_function_descriptor["incr"]
# 네이티브: python/ray/_raylet.pyx :: def submit_actor_task
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::SubmitActorTask
refs7 = worker.core_worker.submit_actor_task(
    c._ray_actor_language, c._ray_actor_id, descriptor, [], "", 1, 0, False, None,
    c._ray_actor_method_cpus, b"", -1, 1, method._enable_task_events, None, None,
    consume_once=False,
)
assert len(refs7) == 1 and isinstance(refs7[0], ray.ObjectRef)
assert ray.get([ref4, ref5, ref6, refs7[0]]) == [4, 5, 6, 7]
assert ray.get(c.pid.remote()) == actor_pid

ray.kill(c)
ray.kill(c2)
ray.shutdown()
