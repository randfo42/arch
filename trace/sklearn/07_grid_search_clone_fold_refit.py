import numpy as np
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.callback._callback_support import CallbackSupportMixin
from sklearn.linear_model import Ridge
from sklearn.metrics._scorer import _PassthroughScorer
from sklearn.model_selection import GridSearchCV, ParameterGrid, check_cv
from sklearn.model_selection._search import BaseSearchCV
from sklearn.model_selection._validation import _fit_and_score, _score
from sklearn.utils.metaestimators import _safe_split

rng = np.random.RandomState(0)
X = rng.randn(30, 3)
y = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.randn(30)
param_grid = {"alpha": [0.1, 1.0, 10.0]}

search = GridSearchCV(Ridge(), param_grid, cv=3)
search.fit(X, y)
y_pred = search.predict(X)
best = search.best_params_
results = search.cv_results_

owner = GridSearchCV(Ridge(), param_grid, cv=3)
# 따라가기: BaseSearchCV._get_scorers
scorers, refit_metric = owner._get_scorers()
assert isinstance(scorers, _PassthroughScorer) and refit_metric == "score"
# 따라가기: CallbackSupportMixin._init_callback_context
root_ctx = CallbackSupportMixin._init_callback_context(owner, max_subtasks=1 + (owner.refit is not False))
# 따라가기: BaseSearchCV._get_routed_params_for_fit
routed_params = owner._get_routed_params_for_fit({})
# 따라가기: check_cv
cv = check_cv(owner.cv, y, classifier=is_classifier(owner.estimator))
n_splits = cv.get_n_splits(X, y)
assert type(cv).__name__ == "KFold" and n_splits == search.n_splits_ == 3
# 따라가기: clone
base_estimator = clone(owner.estimator)

# 따라가기: ParameterGrid
expected_candidates = list(ParameterGrid(param_grid))
assert expected_candidates == results["params"]
cv_splits = list(cv.split(X, y))
test_scores = np.empty((len(expected_candidates), n_splits))
seen_candidates = []


def evaluate_candidates(candidate_params, cv=None, more_results=None, callback_ctx=None):
    seen_candidates.extend(candidate_params)
    assert callback_ctx.task_name == "search" and callback_ctx.parent is root_ctx
    task_id = 0
    for cand_idx, parameters in enumerate(candidate_params):
        for split_idx, (train, test) in enumerate(cv_splits):
            fold_estimator = clone(base_estimator)
            # 따라가기: _fit_and_score
            out = _fit_and_score(
                fold_estimator, X, y,
                scorer=scorers, train=train, test=test, verbose=0,
                parameters=parameters, fit_params=routed_params.estimator.fit,
                score_params=routed_params.scorer.score,
                return_n_test_samples=True, return_times=True, return_parameters=False,
                split_progress=(split_idx, n_splits), candidate_progress=(cand_idx, len(candidate_params)),
                error_score=owner.error_score, caller=owner,
                callback_ctx=callback_ctx.subcontext(task_name="candidate-split-evaluation", task_id=task_id),
                callback_params=routed_params.callback,
            )
            task_id += 1
            assert out["fit_error"] is None and out["n_test_samples"] == len(test)
            test_scores[cand_idx, split_idx] = out["test_scores"]
            assert fold_estimator.alpha == parameters["alpha"] and hasattr(fold_estimator, "coef_")
            assert not hasattr(base_estimator, "coef_")
            # 따라가기: _safe_split
            X_test, y_test = _safe_split(fold_estimator, X, y, test, train)
            # 따라가기: _score
            assert out["test_scores"] == _score(fold_estimator, X_test, y_test, scorers, {}, owner.error_score)


owner.n_splits_ = n_splits
# 따라가기: GridSearchCV._run_search
owner._run_search(evaluate_candidates, callback_ctx=root_ctx)
assert seen_candidates == expected_candidates

assert np.allclose(test_scores.mean(axis=1), results["mean_test_score"])
for split_idx in range(n_splits):
    assert np.allclose(test_scores[:, split_idx], results[f"split{split_idx}_test_score"])

# 따라가기: BaseSearchCV._select_best_index
best_index = BaseSearchCV._select_best_index(True, refit_metric, results)
assert best_index == search.best_index_ == np.argmax(test_scores.mean(axis=1))
assert results["rank_test_score"][best_index] == 1
assert search.best_score_ == results["mean_test_score"][best_index]
assert best == expected_candidates[best_index]

# 따라가기: BaseEstimator.set_params
refit_estimator = clone(base_estimator).set_params(**clone(best, safe=False))
refit_estimator.fit(X, y)
# 따라가기: search.best_estimator_
best_estimator = search.best_estimator_
assert np.array_equal(refit_estimator.coef_, best_estimator.coef_)
assert best_estimator is not search.estimator
assert not hasattr(search.estimator, "coef_")
assert isinstance(search.scorer_, _PassthroughScorer)
assert np.array_equal(y_pred, best_estimator.predict(X))

no_refit = GridSearchCV(Ridge(), param_grid, cv=3, refit=False).fit(X, y)
assert no_refit.best_params_ == best and not hasattr(no_refit, "best_estimator_")
try:
    no_refit.predict(X)
except AttributeError as e:
    assert str(e) == "This 'GridSearchCV' has no attribute 'predict'"
    assert isinstance(e.__cause__, AttributeError) and "refit=False" in str(e.__cause__)
    assert not hasattr(no_refit, "predict")
else:
    raise AssertionError
