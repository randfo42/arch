import numpy as np
from sklearn import base
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import metaestimators

X = np.arange(20.0).reshape(10, 2)
y = 2.0 * X[:, 0] + 1.0
fitted = Ridge(alpha=2.0).fit(X, y)
fresh = clone(fitted)
assert hasattr(fitted, "coef_") and not hasattr(fresh, "coef_")
assert fresh is not fitted and fresh.get_params() == fitted.get_params()

# 따라가기: base.clone
fresh1 = base.clone(fitted)
# 따라가기: BaseEstimator.__sklearn_clone__
fresh2 = BaseEstimator.__sklearn_clone__(fitted)
# 따라가기: base._clone_parametrized
fresh3 = base._clone_parametrized(fitted)
# 따라가기: BaseEstimator.get_params
init_params = fitted.get_params(deep=False)
assert sorted(init_params) == sorted(Ridge._get_param_names())
new_object_params = {name: base.clone(param, safe=False) for name, param in init_params.items()}
assert new_object_params == init_params
klass = type(fitted)
fresh4 = klass(**new_object_params)
params_set = fresh4.get_params(deep=False)
assert all(new_object_params[name] is params_set[name] for name in new_object_params)
unfitted_state = {k: v for k, v in vars(fitted).items() if not k.endswith("_")}
for copy_ in (fresh1, fresh2, fresh3, fresh4):
    assert type(copy_) is Ridge and vars(copy_) == vars(fresh) == unfitted_state

alphas = np.array([1.0, 3.0])
per_target = Ridge(alpha=alphas)
per_target_copy = clone(per_target)
assert per_target_copy.alpha is not alphas and np.array_equal(per_target_copy.alpha, alphas)
alphas_copy = base.clone(alphas, safe=False)
assert alphas_copy is not alphas and np.array_equal(alphas_copy, alphas)

inner = Pipeline([("ridge", Ridge(alpha=0.5))])
pipe = Pipeline([("scale", StandardScaler().set_output(transform="pandas")), ("inner", inner)])
pipe.fit(X, y)
pipe_copy = clone(pipe)
# 따라가기: Pipeline.get_params
pipe_params = Pipeline.get_params(pipe, deep=False)
# 따라가기: metaestimators._BaseComposition._get_params
assert metaestimators._BaseComposition._get_params(pipe, "steps", deep=False) == pipe_params
steps_copy = base._clone_parametrized(pipe_params["steps"], safe=False)
assert type(steps_copy) is list and all(type(step) is tuple for step in steps_copy)
for (name, est), (name_copy, est_copy), (name_c, est_c) in zip(pipe.steps, steps_copy, pipe_copy.steps):
    assert name == name_copy == name_c
    assert est_copy is not est and est_c is not est and type(est_c) is type(est)
inner_copy = pipe_copy.named_steps["inner"]
assert inner_copy is not inner and inner_copy.steps[0][1] is not inner.steps[0][1]
assert inner_copy.steps[0][1].alpha == 0.5 and not hasattr(inner_copy.steps[0][1], "coef_")
scale, scale_copy = pipe.named_steps["scale"], pipe_copy.named_steps["scale"]
assert hasattr(scale, "mean_") and not hasattr(scale_copy, "mean_")
# 따라가기: base._clone_parametrized
output_config_copy = base._clone_parametrized(scale)._sklearn_output_config
assert scale_copy._sklearn_output_config == output_config_copy
assert output_config_copy == {"transform": "pandas"} and output_config_copy is not scale._sklearn_output_config

try:
    clone(object())
except TypeError as e:
    assert "does not implement a 'get_params' method" in str(e)
else:
    raise AssertionError


class DoublingAlpha(BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha) * 2


class CopyingCols(BaseEstimator):
    def __init__(self, cols=None):
        self.cols = list(cols or [])


for bad_estimator, bad_name in ((DoublingAlpha(alpha=2.0), "alpha"), (CopyingCols(cols=[0, 1]), "cols")):
    try:
        clone(bad_estimator)
    except RuntimeError as e:
        assert "either does not set or modifies parameter %s" % bad_name in str(e)
    else:
        raise AssertionError
