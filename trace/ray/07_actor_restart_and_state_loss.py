import os
import time

import ray
from ray._common import ray_option_utils
from ray._private import state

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


def wait_actor_row(actor, done):
    for _ in range(200):
        row = state.actors(actor._ray_actor_id.hex())
        if done(row):
            return row
        time.sleep(0.05)
    raise TimeoutError(actor)


c = Counter.options(max_restarts=1, max_task_retries=2).remote()
assert [ray.get(c.incr.remote()) for _ in range(3)] == [1, 2, 3]
pid_before = ray.get(c.pid.remote())
# 따라가기: ray._private.worker.kill
# 네이티브: src/ray/gcs/actor/gcs_actor_manager.cc :: GcsActorManager::HandleKillActorViaGcs
# 네이티브: src/ray/gcs/actor/gcs_actor_manager.cc :: GcsActorManager::KillActor
# 네이티브: src/ray/gcs/actor/gcs_actor_manager.cc :: GcsActorManager::OnWorkerDead
# 네이티브: src/ray/gcs/actor/gcs_actor_manager.cc :: GcsActorManager::RestartActor
ray.kill(c, no_restart=False)
row_c = wait_actor_row(c, lambda r: r["State"] == "ALIVE" and r["NumRestarts"] == 1)
assert ray.get(c.incr.remote()) == 1
assert ray.get(c.pid.remote()) != pid_before

# 따라가기: ray.actor._ActorClassMetadata
assert isinstance(Counter.__ray_metadata__, ray.actor._ActorClassMetadata)
# 따라가기: ray.actor.ActorClass._default_options
assert Counter._default_options == {}
# 따라가기: ray.actor.ActorClass.options
wrapper = Counter.options(max_restarts=1, max_task_retries=2)
assert type(wrapper).__name__ == "ActorOptionWrapper"
# 따라가기: ray._common.ray_option_utils.update_options
merged = ray_option_utils.update_options(
    Counter._default_options.copy(), {"max_restarts": 1, "max_task_retries": 2}
)
# 따라가기: ray._common.ray_option_utils.validate_actor_options
ray_option_utils.validate_actor_options(merged, in_options=True)
assert merged == {"max_restarts": 1, "max_task_retries": 2}
# 따라가기: ray._common.ray_option_utils.actor_options
defaults = ray_option_utils.actor_options
# 따라가기: ray._common.ray_option_utils.Option.default_value
assert defaults["max_restarts"].default_value == 0
assert defaults["max_task_retries"].default_value == 0
# 따라가기: ray.actor.ActorClass._remote
# 네이티브: python/ray/_raylet.pyx :: def create_actor
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::CreateActor
e = Counter._remote(args=[], kwargs={}, **merged)
assert ray.get(e.incr.remote()) == 1
# 따라가기: ray.actor.ActorHandle._ray_max_task_retries
assert c._ray_max_task_retries == e._ray_max_task_retries == 2
# 따라가기: ray._private.state.actors
row_c = state.actors(c._ray_actor_id.hex())
assert row_c["NumRestarts"] == 1
assert row_c["Pid"] != pid_before

d = Counter.remote()
assert ray.get(d.incr.remote()) == 1
assert d._ray_max_task_retries == 0
worker = ray._private.worker.global_worker
# 따라가기: ray._raylet.CoreWorker.kill_actor
# 따라가기: ray.actor.ActorHandle._ray_actor_id
# 네이티브: python/ray/_raylet.pyx :: def kill_actor
# 네이티브: src/ray/core_worker/core_worker.cc :: CoreWorker::KillActor
worker.core_worker.kill_actor(d._ray_actor_id, False)
row_d = wait_actor_row(d, lambda r: r["State"] == "DEAD")
assert row_d["NumRestarts"] == 0
assert row_d["DeathCause"].HasField("actor_died_error_context")

# 따라가기: ray.exceptions.ActorDiedError
assert issubclass(ray.exceptions.ActorDiedError, ray.exceptions.RayActorError)
try:
    ray.get(d.incr.remote())
    raise AssertionError("dead actor answered")
except ray.exceptions.ActorDiedError as e:
    assert e.actor_id == d._ray_actor_id.hex()

ray.shutdown()
