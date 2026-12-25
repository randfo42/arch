import traceback
import warnings

import optuna
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers import RandomSampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
trial = study.ask()
lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
depth = trial.suggest_int("depth", 2, 10)
opt = trial.suggest_categorical("opt", ["adam", "sgd"])

study2 = optuna.create_study(sampler=RandomSampler(seed=0))
t2 = study2.ask()
# 따라가기: Trial._cached_frozen_trial
assert t2._cached_frozen_trial.params == {} and t2._cached_frozen_trial.distributions == {}
# 따라가기: Trial._relative_params
assert t2._relative_params is None and t2.relative_search_space is None

# 따라가기: optuna.distributions.FloatDistribution
lr_dist = FloatDistribution(1e-4, 1e-1, log=True, step=None)
# 따라가기: Trial._get_latest_trial
latest = t2._get_latest_trial()
assert "lr" not in latest.distributions
# 따라가기: Trial._is_fixed_param
assert not t2._is_fixed_param("lr", lr_dist)
# 따라가기: FloatDistribution.single
assert not lr_dist.single()
# 따라가기: Trial._is_relative_param
assert not t2._is_relative_param("lr", lr_dist)
# 따라가기: Trial.relative_params
assert t2._relative_params == {} == t2.relative_params
# 따라가기: optuna.pruners._filter_study
filtered = optuna.pruners._filter_study(study2, t2._cached_frozen_trial)
# 따라가기: RandomSampler.infer_relative_search_space
space = study2.sampler.infer_relative_search_space(filtered, t2._cached_frozen_trial)
# 따라가기: RandomSampler.sample_relative
rel = study2.sampler.sample_relative(filtered, t2._cached_frozen_trial, space)
assert space == {} == t2.relative_search_space and rel == {}
# 따라가기: RandomSampler.sample_independent
lr2 = study2.sampler.sample_independent(optuna.pruners._filter_study(study2, latest), latest, "lr", lr_dist)
# 따라가기: FloatDistribution.to_internal_repr
lr_internal = lr_dist.to_internal_repr(lr2)
# 따라가기: InMemoryStorage.set_trial_param
study2._storage.set_trial_param(t2._trial_id, "lr", lr_internal, lr_dist)
t2._cached_frozen_trial.distributions["lr"] = lr_dist
t2._cached_frozen_trial.params["lr"] = lr2
assert lr2 == lr

# 따라가기: optuna.distributions.IntDistribution
depth_dist = IntDistribution(2, 10)
# 따라가기: Trial._suggest
depth2 = int(t2._suggest("depth", depth_dist))
assert depth2 == depth
assert t2._relative_params == {} and t2.relative_search_space == {}
# 따라가기: IntDistribution.to_internal_repr
assert depth_dist.to_internal_repr(depth2) == float(depth)

# 따라가기: optuna.distributions.CategoricalDistribution
opt_dist = CategoricalDistribution(choices=["adam", "sgd"])
opt2 = t2._suggest("opt", opt_dist)
assert opt2 == opt
# 따라가기: CategoricalDistribution.to_internal_repr
opt_index = opt_dist.to_internal_repr(opt2)
assert opt_index == ["adam", "sgd"].index(opt)
# 따라가기: CategoricalDistribution.to_external_repr
assert opt_dist.to_external_repr(opt_index) == opt

# 따라가기: InMemoryStorage.get_trial
stored, stored2 = study._storage.get_trial(trial._trial_id), study2._storage.get_trial(t2._trial_id)
assert stored.params == stored2.params == {"lr": lr, "depth": depth, "opt": opt}
assert stored.distributions == stored2.distributions == {"lr": lr_dist, "depth": depth_dist, "opt": opt_dist}
# 따라가기: _StudyInfo.param_distribution
assert study2._storage._studies[study2._study_id].param_distribution == stored.distributions
assert trial._relative_params == {} and t2._cached_frozen_trial.params == trial.params

assert trial.suggest_float("lr", 1e-4, 1e-1, log=True) == lr
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert trial.suggest_float("lr", 1e-3, 1.0, log=True) == lr
assert [w.category for w in caught] == [RuntimeWarning]

try:
    trial.suggest_int("lr", 1, 3)
except ValueError as e:
    same_trial_error = e
assert "different distribution kind" in str(same_trial_error)
# 따라가기: optuna.distributions.check_distribution_compatibility
try:
    optuna.distributions.check_distribution_compatibility(lr_dist, IntDistribution(1, 3))
except ValueError as e:
    assert str(e) == str(same_trial_error)

next_trial = study.ask()
try:
    next_trial.suggest_int("lr", 1, 3)
except ValueError as e:
    cross_trial_error = e
assert str(cross_trial_error) == str(same_trial_error)
same_frames = [f.name for f in traceback.extract_tb(same_trial_error.__traceback__)]
cross_frames = [f.name for f in traceback.extract_tb(cross_trial_error.__traceback__)]
# 따라가기: InMemoryStorage.set_trial_param
assert "set_trial_param" not in same_frames and "set_trial_param" in cross_frames
assert next_trial.params == {} and study._storage.get_trial(next_trial._trial_id).params == {}
