import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.storages import InMemoryStorage
from optuna.study import Study
from optuna.study._optimize import _optimize, _optimize_sequential, _run_trial
from optuna.study._tell import _tell_with_warning
from optuna.trial import TrialState

optuna.logging.set_verbosity(optuna.logging.ERROR)


def objective(trial):
    x = trial.suggest_float("x", -10, 10)
    return (x - 2) ** 2


# 따라가기: optuna.study.study.create_study
study = optuna.create_study()
study.optimize(objective, n_trials=3)

# 따라가기: study._storage
assert isinstance(study._storage, InMemoryStorage)
# 따라가기: study.sampler
assert isinstance(study.sampler, TPESampler)
# 따라가기: study.pruner
assert isinstance(study.pruner, MedianPruner)
assert [t.state for t in study.trials] == [TrialState.COMPLETE] * 3

reference = optuna.create_study(sampler=TPESampler(seed=0))
reference.optimize(objective, n_trials=6)
expected = [t.value for t in reference.trials]

manual = optuna.create_study(sampler=TPESampler(seed=0))
storage = manual._storage
# 따라가기: Study.optimize
Study.optimize(manual, objective, n_trials=1)
assert len(manual.trials) == 1
# 따라가기: optuna.study._optimize._optimize
_optimize(manual, objective, n_trials=1, timeout=None, n_jobs=1, catch=())
assert len(manual.trials) == 2
assert manual._thread_local.in_optimize_loop is False

# 따라가기: optuna.study._optimize._optimize_sequential
_optimize_sequential(manual, objective, 1, None, (), None, False, False, None, None)
assert len(manual.trials) == 3
# 따라가기: manual._thread_local.in_optimize_loop
assert manual._thread_local.in_optimize_loop is True
manual._thread_local.in_optimize_loop = False

# 따라가기: optuna.study._optimize._run_trial
trial_id = _run_trial(manual, objective, ())
# 따라가기: storage.get_trial
frozen = storage.get_trial(trial_id)
assert frozen.number == 3 and frozen.state == TrialState.COMPLETE
assert len(manual.trials) == 4

# 따라가기: Study.ask
trial = manual.ask()
# 따라가기: trial._cached_frozen_trial
assert trial._cached_frozen_trial.state == TrialState.RUNNING
value = objective(trial)
# 따라가기: optuna.study._tell._tell_with_warning
state, values, warning_message = _tell_with_warning(
    study=manual, trial=trial, value_or_values=value, state=None, suppress_warning=True
)
assert state == TrialState.COMPLETE and values == [value] and warning_message is None
hand = storage.get_trial(trial._trial_id)
assert hand.state == frozen.state and list(hand.params) == list(frozen.params) == ["x"]
assert hand.value == value
assert trial._cached_frozen_trial.state == TrialState.RUNNING

trial_id = _run_trial(manual, objective, ())
assert [t.value for t in manual.trials] == expected


def failing(trial):
    trial.suggest_float("x", -10, 10)
    raise ValueError("boom")


try:
    _run_trial(manual, failing, ())
except ValueError as err:
    assert str(err) == "boom"
else:
    raise AssertionError
assert manual.trials[-1].state == TrialState.FAIL and manual.trials[-1].value is None

fail_id = _run_trial(manual, failing, (ValueError,))
assert storage.get_trial(fail_id).state == TrialState.FAIL

try:
    manual.optimize(failing, n_trials=2)
except ValueError:
    assert len(manual.trials) == 9
else:
    raise AssertionError
manual.optimize(failing, n_trials=2, catch=ValueError)
assert [t.state for t in manual.trials[-4:]] == [TrialState.FAIL] * 4

try:
    _optimize(manual, objective, n_trials=1, catch=[ValueError])
except TypeError as err:
    assert "must be a tuple" in str(err)
else:
    raise AssertionError
assert len(manual.trials) == 11
