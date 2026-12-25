import tempfile

import optuna
from optuna.distributions import distribution_to_json, json_to_distribution
from optuna.exceptions import DuplicatedStudyError, UpdateFinishedTrialError
from optuna.storages import InMemoryStorage, RDBStorage, get_storage
from optuna.storages._cached_storage import _CachedStorage
from optuna.storages._rdb import models
from optuna.storages._rdb.storage import _create_scoped_session
from optuna.study import StudyDirection
from optuna.trial import TrialState

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    x = trial.suggest_float("x", -10, 10)
    trial.report(x, 0)
    return (x - 2) ** 2


tmp = tempfile.TemporaryDirectory()
url = f"sqlite:///{tmp.name}/optuna.db"

study_mem = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
study_mem.optimize(objective, n_trials=3)
study_db = optuna.create_study(storage=url, study_name="shared", sampler=optuna.samplers.TPESampler(seed=0))
study_db.optimize(objective, n_trials=3)
worker2 = optuna.load_study(study_name="shared", storage=url)
worker2.optimize(objective, n_trials=1)

# 따라가기: optuna.storages.get_storage
mem = get_storage(None)
cached = get_storage(url)
# 따라가기: optuna.storages._cached_storage._CachedStorage._backend
backend = cached._backend
assert isinstance(mem, InMemoryStorage) and isinstance(study_mem._storage, InMemoryStorage)
assert isinstance(cached, _CachedStorage) and isinstance(backend, RDBStorage)
assert isinstance(study_db._storage, _CachedStorage) and isinstance(study_db._storage._backend, RDBStorage)
# 따라가기: optuna.storages._rdb.storage._VersionManager.get_current_version
assert backend._version_manager.get_current_version() == backend._version_manager.get_head_version()

src = study_db.trials[0]
dist = src.distributions["x"]

# 따라가기: optuna.storages.InMemoryStorage.create_new_study
mem_study_id = mem.create_new_study([StudyDirection.MINIMIZE], "direct")
# 따라가기: optuna.storages._cached_storage._CachedStorage.create_new_study
db_study_id = cached.create_new_study([StudyDirection.MINIMIZE], "direct")
# 따라가기: optuna.storages.InMemoryStorage.create_new_trial
mem_tid = mem.create_new_trial(mem_study_id)
# 따라가기: optuna.storages._cached_storage._CachedStorage.create_new_trial
db_tid = cached.create_new_trial(db_study_id)
# 따라가기: optuna.storages.InMemoryStorage.set_trial_param
mem.set_trial_param(mem_tid, "x", src.params["x"], dist)
# 따라가기: optuna.storages._cached_storage._CachedStorage.set_trial_param
cached.set_trial_param(db_tid, "x", src.params["x"], dist)
# 따라가기: optuna.storages.InMemoryStorage.set_trial_intermediate_value
mem.set_trial_intermediate_value(mem_tid, 0, src.intermediate_values[0])
# 따라가기: optuna.storages._cached_storage._CachedStorage.set_trial_intermediate_value
cached.set_trial_intermediate_value(db_tid, 0, src.intermediate_values[0])
# 따라가기: optuna.storages.InMemoryStorage.set_trial_state_values
assert mem.set_trial_state_values(mem_tid, TrialState.COMPLETE, [src.value])
# 따라가기: optuna.storages._cached_storage._CachedStorage.set_trial_state_values
assert cached.set_trial_state_values(db_tid, TrialState.COMPLETE, [src.value])
# 따라가기: optuna.storages.InMemoryStorage.get_trial
mem_frozen = mem.get_trial(mem_tid)
# 따라가기: optuna.storages._cached_storage._CachedStorage.get_trial
db_frozen = cached.get_trial(db_tid)
for frozen in (mem_frozen, db_frozen):
    assert (frozen.params, frozen.value, frozen.intermediate_values) == (src.params, src.value, src.intermediate_values)
# 따라가기: optuna.storages.InMemoryStorage.get_all_trials
assert mem.get_all_trials(mem_study_id, deepcopy=False) == [mem_frozen]
# 따라가기: optuna.storages.InMemoryStorage._studies
assert mem._studies[mem_study_id].trials[0] is mem_frozen and mem._trial_id_to_study_id_and_number[mem_tid] == (mem_study_id, 0)
# 따라가기: optuna.storages._cached_storage._CachedStorage.get_all_trials
assert cached.get_all_trials(db_study_id, deepcopy=False) == [db_frozen]
# 따라가기: optuna.storages._cached_storage._CachedStorage._read_trials_from_remote_storage
cached._read_trials_from_remote_storage(db_study_id)
# 따라가기: optuna.storages._cached_storage._StudyInfo.last_finished_trial_id
assert cached._studies[db_study_id].last_finished_trial_id == db_tid
# 따라가기: optuna.storages._rdb.storage._create_scoped_session
with _create_scoped_session(backend.scoped_session) as session:
    # 따라가기: optuna.storages._rdb.models.TrialParamModel
    row = session.query(models.TrialParamModel).filter_by(trial_id=db_tid).one()
    assert row.param_value == src.params["x"] and row.distribution_json == distribution_to_json(dist)
    # 따라가기: optuna.distributions.json_to_distribution
    assert json_to_distribution(row.distribution_json) == dist
    # 따라가기: optuna.storages._rdb.models.TrialValueModel
    assert session.query(models.TrialValueModel).filter_by(trial_id=db_tid).one().value == src.value
    assert session.query(models.TrialModel).filter_by(trial_id=db_tid).one().state == TrialState.COMPLETE
# 따라가기: optuna.study.Study._get_trials
seen_by_worker2 = worker2._get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
assert [t.params for t in seen_by_worker2[:3]] == [t.params for t in study_db.trials[:3]]
assert len(study_db.trials) == len(worker2.trials) == 4
running = study_db.ask()
assert worker2.trials[-1].state == TrialState.RUNNING
# 따라가기: optuna.storages._cached_storage._StudyInfo.unfinished_trial_ids
assert running._trial_id in worker2._storage._studies[worker2._study_id].unfinished_trial_ids
# 따라가기: optuna.storages._cached_storage._CachedStorage._get_cached_trial
assert worker2._storage._get_cached_trial(running._trial_id) is None and worker2._storage._get_cached_trial(src._trial_id) is not None
study_db.tell(running, 1.0)
assert worker2._storage.get_trial(running._trial_id).state == TrialState.COMPLETE
try:
    optuna.create_study(storage=url, study_name="shared")
except DuplicatedStudyError:
    pass
else:
    raise AssertionError
again = optuna.create_study(storage=url, study_name="shared", load_if_exists=True)
assert again._study_id == study_db._study_id and len(again.trials) == 5
try:
    cached.set_trial_state_values(db_tid, TrialState.COMPLETE, [0.0])
except UpdateFinishedTrialError:
    pass
else:
    raise AssertionError
for s in (study_db._storage, worker2._storage, cached, again._storage):
    s._backend.engine.dispose()
tmp.cleanup()
