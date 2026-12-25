import numpy as np
import optuna
from optuna.distributions import FloatDistribution
from optuna.samplers import TPESampler
from optuna.samplers._tpe import _truncnorm
from optuna.samplers._tpe.probability_distributions import _BatchedTruncNormDistributions
from optuna.samplers._tpe.sampler import _split_trials, default_gamma, default_weights
from optuna.trial import TrialState

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    x = trial.suggest_float("x", -5, 5)
    y = trial.suggest_float("y", -5, 5)
    return x**2 + y**2


study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=30)

early = optuna.create_study(sampler=TPESampler(seed=1))
early.optimize(objective, n_trials=3)
early_trial = early.ask()
random_state = early.sampler._random_sampler._rng.rng.get_state()
early_x = early_trial.suggest_float("x", -5, 5)
early_space = {"x": FloatDistribution(-5, 5), "y": FloatDistribution(-5, 5)}
# 따라가기: Trial.relative_params
assert early_trial.relative_params == {}
# 따라가기: TPESampler._sample_relative
assert early.sampler._sample_relative(early, early_trial._cached_frozen_trial, early_space) == {}
# 따라가기: TPESampler._random_sampler
early.sampler._random_sampler._rng.rng.set_state(random_state)
# 따라가기: TPESampler.sample_independent
replay_x = early.sampler.sample_independent(
    early, early_trial._cached_frozen_trial, "x", FloatDistribution(-5, 5)
)
assert replay_x == early_x
sampler = study.sampler
trial = study.ask()
# 따라가기: TPESampler._rng
# 따라가기: LazyRandomState.rng
rng_state = sampler._rng.rng.get_state()
x = trial.suggest_float("x", -5, 5)
y = trial.suggest_float("y", -5, 5)
frozen = trial._cached_frozen_trial
# 따라가기: TPESampler.infer_relative_search_space
search_space = sampler.infer_relative_search_space(study, frozen)
# 따라가기: Study._get_trials
finished = study._get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED), use_cache=True)
assert len(finished) == 30 >= sampler._n_startup_trials
sampler._rng.rng.set_state(rng_state)
# 따라가기: TPESampler.sample_relative
assert sampler.sample_relative(study, frozen, search_space) == {"x": x, "y": y}
sampler._rng.rng.set_state(rng_state)
# 따라가기: TPESampler._sample
assert sampler._sample(study, frozen, search_space) == {"x": x, "y": y}

# 따라가기: TPESampler._constant_liar
assert sampler._constant_liar
states = [TrialState.COMPLETE, TrialState.PRUNED, TrialState.RUNNING]
trials = study._get_trials(deepcopy=False, states=states, use_cache=False)
assert trials[-1].number == frozen.number and trials[-1].state == TrialState.RUNNING
trials = [t for t in trials if t.number != frozen.number]

# 따라가기: default_gamma
n_below = default_gamma(len(trials))
assert n_below == 3
# 따라가기: _split_trials
below, above = _split_trials(study, trials, n_below)
assert (len(below), len(above)) == (3, 27)
assert max(t.value for t in below) <= min(t.value for t in above)

# 따라가기: TPESampler._build_parzen_estimator
mpe_below = sampler._build_parzen_estimator(study, search_space, below, handle_below=True)
mpe_above = sampler._build_parzen_estimator(study, search_space, above, handle_below=False)
# 따라가기: _ParzenEstimator._mixture_distribution
mixture_below = mpe_below._mixture_distribution
assert np.allclose(mixture_below.weights, np.ones(4) / 4)
expected_above = np.append(default_weights(27), 1.0)
assert np.allclose(mpe_above._mixture_distribution.weights, expected_above / expected_above.sum())
kernels_x = mixture_below.distributions[0]
assert isinstance(kernels_x, _BatchedTruncNormDistributions)
assert np.allclose(kernels_x.mu, [t.params["x"] for t in below] + [0.0])
assert kernels_x.sigma[-1] == 10.0

sampler._rng.rng.set_state(rng_state)
# 따라가기: _MixtureOfProductDistribution.sample
raw = mixture_below.sample(sampler._rng.rng, sampler._n_ei_candidates)
# 따라가기: _ParzenEstimator._untransform
samples = mpe_below._untransform(raw)
assert samples["x"].shape == (24,) and np.all(np.abs(samples["x"]) <= 5)

# 따라가기: TPESampler._compute_acquisition_func
acq = sampler._compute_acquisition_func(samples, mpe_below, mpe_above)
# 따라가기: _ParzenEstimator._transform
# 따라가기: _MixtureOfProductDistribution.log_pdf
log_below = mixture_below.log_pdf(mpe_below._transform(samples))
# 따라가기: _ParzenEstimator.log_pdf
log_above = mpe_above.log_pdf(samples)
assert np.array_equal(acq, log_below - log_above)
mu = np.stack([d.mu for d in mixture_below.distributions], axis=1)
sigma = np.stack([d.sigma for d in mixture_below.distributions], axis=1)
point = np.array([samples["x"][0], samples["y"][0]])
# 따라가기: optuna.samplers._tpe._truncnorm.logpdf
per_kernel = _truncnorm.logpdf(point, a=(-5 - mu) / sigma, b=(5 - mu) / sigma, loc=mu, scale=sigma)
manual = np.log(np.sum(mixture_below.weights * np.exp(per_kernel.sum(axis=1))))
assert np.isclose(manual, log_below[0])

# 따라가기: TPESampler._compare
best = TPESampler._compare(samples, acq)
assert best["x"] == samples["x"][np.argmax(acq)]
# 따라가기: BaseDistribution.to_external_repr
best = {name: dist.to_external_repr(best[name]) for name, dist in search_space.items()}
assert best == {"x": x, "y": y} == trial.params

# 따라가기: Trial._relative_params
assert trial._relative_params == best
assert "tpe:relative_params:0" in study._storage.get_trial(trial._trial_id).system_attrs
