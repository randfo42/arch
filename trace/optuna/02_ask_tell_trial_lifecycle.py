import math
import warnings

import optuna
from optuna import pruners
from optuna.study._tell import _check_state_and_values
from optuna.study._tell import _check_values_are_feasible
from optuna.study._tell import _get_frozen_trial
from optuna.study._tell import _tell_with_warning
from optuna.trial import TrialState

optuna.logging.set_verbosity(optuna.logging.WARNING)

study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
# 따라가기: optuna.study.Study.ask
trial = study.ask()
x = trial.suggest_float("x", -10, 10)
# 따라가기: optuna.study.Study.tell
done = study.tell(trial, (x - 2) ** 2)

study2 = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
storage = study2._storage

# 따라가기: optuna.study.Study._pop_waiting_trial_id
waiting_id = study2._pop_waiting_trial_id()
assert waiting_id is None

# 따라가기: optuna.storages.InMemoryStorage.create_new_trial
trial_id = storage.create_new_trial(study2._study_id)
# 따라가기: optuna.storages.InMemoryStorage.get_trial
record = storage.get_trial(trial_id)
assert record.state == TrialState.RUNNING and record.params == {} and record.values is None

# 따라가기: optuna.trial.Trial
trial2 = optuna.trial.Trial(study2, trial_id)
# 따라가기: optuna.trial.Trial._cached_frozen_trial
assert trial2._cached_frozen_trial.state == TrialState.RUNNING
# 따라가기: optuna.trial.Trial._relative_params
assert trial2._relative_params is None
# 따라가기: optuna.trial.Trial.relative_search_space
assert trial2.relative_search_space is None
# 따라가기: optuna.trial.Trial._fixed_params
assert trial2._fixed_params == {}

x2 = trial2.suggest_float("x", -10, 10)
assert x2 == x
assert trial2._relative_params == {}
value = (x2 - 2) ** 2

# 따라가기: optuna.study._tell._get_frozen_trial
frozen = _get_frozen_trial(study2, trial2)
assert frozen.state == TrialState.RUNNING and frozen.params == {"x": x2}
# 따라가기: optuna.study._tell._check_state_and_values
_check_state_and_values(None, [value])
# 따라가기: optuna.study._tell._check_values_are_feasible
assert _check_values_are_feasible(study2, [value]) is None
# 따라가기: optuna.pruners._filter_study
filtered = pruners._filter_study(study2, frozen)
# 따라가기: optuna.samplers.TPESampler.after_trial
study2.sampler.after_trial(filtered, frozen, TrialState.COMPLETE, [value])
assert storage.get_trial(trial_id).state == TrialState.RUNNING
# 따라가기: optuna.storages.InMemoryStorage.set_trial_state_values
storage.set_trial_state_values(trial_id, TrialState.COMPLETE, [value])

finished = storage.get_trial(trial_id)
assert finished.state == TrialState.COMPLETE and finished.datetime_complete is not None
assert finished.value == done.value and finished.params == done.params
assert frozen.state == TrialState.RUNNING

try:
    study.tell(trial, 0.0)
except ValueError as e:
    assert "COMPLETE" in str(e)
else:
    raise AssertionError

# 따라가기: optuna.study.Study.enqueue_trial
study2.enqueue_trial({"x": 3.0})
queued = study2.get_trials(deepcopy=False, states=(TrialState.WAITING,))
assert len(queued) == 1
queued_id = queued[0]._trial_id
# 따라가기: optuna.study.Study._pop_waiting_trial_id
popped_id = study2._pop_waiting_trial_id()
assert popped_id == queued_id
assert storage.get_trial(popped_id).state == TrialState.RUNNING
trial3 = optuna.trial.Trial(study2, popped_id)
assert trial3._fixed_params == {"x": 3.0}
assert trial3.suggest_float("x", -10, 10) == 3.0

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    # 따라가기: optuna.study._tell._tell_with_warning
    state, values, message = _tell_with_warning(study2, trial3, math.nan)
assert state == TrialState.FAIL and values is None and message is None
assert any(issubclass(w.category, UserWarning) for w in caught)
assert storage.get_trial(popped_id).state == TrialState.FAIL

trial4 = study2.ask()
pruned = study2.tell(trial4, state=TrialState.PRUNED)
assert pruned.state == TrialState.PRUNED and pruned.values is None

try:
    study2.tell(trial4, state=TrialState.PRUNED)
except ValueError as e:
    assert "PRUNED" in str(e)
else:
    raise AssertionError
