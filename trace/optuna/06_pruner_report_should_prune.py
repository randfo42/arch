import optuna
from optuna.pruners._percentile import PercentilePruner
from optuna.pruners._percentile import _get_best_intermediate_result_over_steps
from optuna.pruners._percentile import _get_percentile_intermediate_result_over_trials
from optuna.pruners._percentile import _is_first_in_interval_step
from optuna.study._tell import _tell_with_warning
from optuna.trial import TrialState

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    slope = trial.suggest_float("slope", 0.0, 1.0)
    for step in range(10):
        loss = slope + 1.0 / (step + 1)
        trial.report(loss, step)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return loss


def make_study():
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2)
    study = optuna.create_study(pruner=pruner, sampler=optuna.samplers.RandomSampler(seed=0))
    for slope in [0.1, 0.2, 0.3, 0.9]:
        study.enqueue_trial({"slope": slope})
    return study


study = make_study()
study.optimize(objective, n_trials=4)
user_pruned = study.trials[3]
assert [t.state for t in study.trials[:3]] == [TrialState.COMPLETE] * 3
assert user_pruned.state == TrialState.PRUNED and user_pruned.last_step == 2

study2 = make_study()
study2.optimize(objective, n_trials=3)
trial = study2.ask()
slope = trial.suggest_float("slope", 0.0, 1.0)
assert slope == 0.9
storage = study2._storage
pruner = study2.pruner
assert isinstance(pruner, PercentilePruner) and pruner._percentile == 50.0

for step in range(3):
    loss = slope + 1.0 / (step + 1)
    # 따라가기: optuna.storages.InMemoryStorage.set_trial_intermediate_value
    storage.set_trial_intermediate_value(trial._trial_id, step, loss)
    # 따라가기: optuna.trial.Trial._cached_frozen_trial
    trial._cached_frozen_trial.intermediate_values[step] = loss
    assert storage.get_trial(trial._trial_id).intermediate_values[step] == loss
    # 따라가기: optuna.trial.Trial._get_latest_trial
    latest = trial._get_latest_trial()
    if step < 2:
        # 따라가기: optuna.pruners.PercentilePruner._n_warmup_steps
        assert latest.last_step < pruner._n_warmup_steps
        # 따라가기: optuna.pruners.PercentilePruner.prune
        assert pruner.prune(study2, latest) is False

# 따라가기: optuna.study.Study.get_trials
completed = study2.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
assert len(completed) == 3 >= pruner._n_startup_trials
# 따라가기: optuna.pruners._percentile._is_first_in_interval_step
first = _is_first_in_interval_step(
    latest.last_step, latest.intermediate_values.keys(), pruner._n_warmup_steps, pruner._interval_steps
)
assert first is True
# 따라가기: optuna.pruners._percentile._get_best_intermediate_result_over_steps
best = _get_best_intermediate_result_over_steps(latest, study2.direction)
# 따라가기: optuna.pruners._percentile._get_percentile_intermediate_result_over_trials
p = _get_percentile_intermediate_result_over_trials(
    completed, study2.direction, latest.last_step, pruner._percentile, pruner._n_min_trials
)
assert best == 0.9 + 1.0 / 3 and p == 0.2 + 1.0 / 3
decision = bool(best > p)
assert decision is True
assert PercentilePruner.prune(pruner, study2, latest) == decision
# 따라가기: optuna.trial.Trial.should_prune
assert trial.should_prune() == decision

# 따라가기: optuna.study._tell._tell_with_warning
state, values, _ = _tell_with_warning(study2, trial, None, TrialState.PRUNED, suppress_warning=True)
finished = storage.get_trial(trial._trial_id)
assert state == TrialState.PRUNED and values == [finished.intermediate_values[2]]
assert finished.value == user_pruned.value == user_pruned.intermediate_values[2]
assert finished.intermediate_values == user_pruned.intermediate_values

study3 = make_study()
study3.optimize(objective, n_trials=1)
early = study3.ask()
# 따라가기: optuna.trial.Trial.report
early.report(100.0, 5)
completed3 = study3.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
assert len(completed3) < study3.pruner._n_startup_trials
assert study3.pruner.prune(study3, early._get_latest_trial()) is False

try:
    early.report(1.0, -1)
except ValueError as e:
    assert "non-negative" in str(e)
else:
    raise AssertionError

multi = optuna.create_study(directions=["minimize", "minimize"])
mtrial = multi.ask()
for call in (lambda: mtrial.report(1.0, 0), mtrial.should_prune):
    try:
        call()
    except NotImplementedError as e:
        assert "multi-objective" in str(e)
    else:
        raise AssertionError
