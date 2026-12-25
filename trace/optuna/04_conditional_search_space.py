import warnings

import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.exceptions import ExperimentalWarning
from optuna.pruners import _filter_study
from optuna.samplers import TPESampler
from optuna.search_space import IntersectionSearchSpace, _GroupDecomposedSearchSpace
from optuna.search_space.intersection import _calculate

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    clf = trial.suggest_categorical("clf", ["svm", "rf"])
    if clf == "svm":
        c = trial.suggest_float("svm_c", 1e-3, 1e3, log=True)
        return c
    else:
        depth = trial.suggest_int("rf_depth", 2, 16)
        return depth


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=12)
assert caught == []

assert {frozenset(t.params) for t in study.trials} == {
    frozenset({"clf", "svm_c"}),
    frozenset({"clf", "rf_depth"}),
}
sampler = study.sampler
assert sampler._multivariate is None and sampler._group is False
assert sampler._constant_liar is True and sampler._warn_independent_sampling is False
# 따라가기: TPESampler._is_multivariate
assert sampler._is_multivariate(study) is True

twin = optuna.create_study(sampler=TPESampler(seed=0))
twin.optimize(objective, n_trials=12)
assert [t.params for t in twin.trials] == [t.params for t in study.trials]

# 따라가기: optuna.study.Study.ask
trial = study.ask()
twin_trial = twin.ask()
# 따라가기: Trial._relative_params
assert trial._relative_params is None and twin_trial._relative_params is None
# 따라가기: Trial._cached_frozen_trial
frozen = twin_trial._cached_frozen_trial

# 따라가기: optuna.pruners._filter_study
assert _filter_study(twin, frozen) is twin
# 따라가기: TPESampler.infer_relative_search_space
space = twin.sampler.infer_relative_search_space(twin, frozen)
# 따라가기: TPESampler._search_space
assert isinstance(twin.sampler._search_space, IntersectionSearchSpace)
# 따라가기: IntersectionSearchSpace.calculate
assert twin.sampler._search_space.calculate(twin, True) == space
# 따라가기: optuna.search_space.intersection._calculate
inter, next_cached = _calculate(twin._get_trials(deepcopy=False, use_cache=True), True)
assert list(space) == ["clf"] and inter == space and next_cached == frozen.number
assert twin.sampler._search_space._cached_trial_number == frozen.number
# 따라가기: TPESampler.sample_relative
relative = twin.sampler.sample_relative(twin, frozen, space)

# 따라가기: Trial.suggest_categorical
clf = trial.suggest_categorical("clf", ["svm", "rf"])
# 따라가기: Trial.relative_params
assert relative == trial.relative_params == {"clf": clf}
# 따라가기: Trial.relative_search_space
assert trial.relative_search_space == space
# 따라가기: Trial._is_relative_param
assert trial._is_relative_param("clf", trial.distributions["clf"])

if clf == "svm":
    name, dist = "svm_c", FloatDistribution(1e-3, 1e3, log=True)
else:
    name, dist = "rf_depth", IntDistribution(2, 16)
assert not trial._is_relative_param(name, dist)
# 따라가기: TPESampler.sample_independent
independent = twin.sampler.sample_independent(twin, frozen, name, dist)
if clf == "svm":
    value = trial.suggest_float("svm_c", 1e-3, 1e3, log=True)
else:
    value = trial.suggest_int("rf_depth", 2, 16)
assert value == independent

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    group_sampler = TPESampler(seed=0, multivariate=True, group=True)
assert [w.category for w in caught] == [ExperimentalWarning]
grouped = optuna.create_study(sampler=group_sampler)
grouped.optimize(objective, n_trials=12)
group_trial = grouped.ask()
group_clf = group_trial.suggest_categorical("clf", ["svm", "rf"])

assert isinstance(group_sampler._group_decomposed_search_space, _GroupDecomposedSearchSpace)
# 따라가기: _GroupDecomposedSearchSpace.calculate
fresh = group_sampler._group_decomposed_search_space.calculate(grouped, True)
# 따라가기: TPESampler._search_space_group
groups = [frozenset(s) for s in group_sampler._search_space_group.search_spaces]
assert [frozenset(s) for s in fresh.search_spaces] == groups
assert sorted(groups, key=sorted) == [{"clf"}, {"rf_depth"}, {"svm_c"}]
assert set(group_trial.relative_search_space) == {"clf", "rf_depth", "svm_c"}
assert set(group_trial.relative_params) == {"clf", "rf_depth", "svm_c"}
assert group_trial._is_relative_param("svm_c", FloatDistribution(1e-3, 1e3, log=True))
assert group_trial._is_relative_param("rf_depth", IntDistribution(2, 16))
if group_clf == "svm":
    group_value = group_trial.suggest_float("svm_c", 1e-3, 1e3, log=True)
    assert group_value == group_trial.relative_params["svm_c"]
else:
    group_value = group_trial.suggest_int("rf_depth", 2, 16)
    assert group_value == group_trial.relative_params["rf_depth"]
