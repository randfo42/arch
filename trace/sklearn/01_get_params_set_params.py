import inspect

from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge
from sklearn.linear_model._ridge import _BaseRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.metaestimators import _BaseComposition

est = Ridge(alpha=2.0)
params = est.get_params()
returned = est.set_params(alpha=0.5)

fresh = Ridge.__new__(Ridge)
# 따라가기: Ridge.__init__
Ridge.__init__(fresh, alpha=2.0)
fresh_base = Ridge.__new__(Ridge)
# 따라가기: _BaseRidge.__init__
_BaseRidge.__init__(fresh_base, alpha=2.0)
assert vars(fresh_base) == vars(fresh)
stored = vars(fresh)
assert stored == {**params, "alpha": 2.0}
assert not [name for name in stored if name.endswith("_")]

# 따라가기: BaseEstimator.get_params
params1 = BaseEstimator.get_params(Ridge(alpha=2.0), deep=True)
# 따라가기: BaseEstimator._get_param_names
param_names = Ridge._get_param_names()
init_signature = inspect.signature(Ridge.__init__)
assert param_names == sorted(p for p in init_signature.parameters if p != "self")
assert params1 == params and sorted(params) == param_names

assert returned is est and est.alpha == 0.5
key, delim, sub_key = next(iter({"alpha": 0.5})).partition("__")
assert (key, delim, sub_key) == ("alpha", "", "")
manual = Ridge(alpha=2.0)
setattr(manual, key, 0.5)
assert manual.get_params() == est.get_params()

pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
pipe_params = pipe.get_params(deep=True)
pipe_returned = pipe.set_params(model__alpha=3.0)

fresh_pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
# 따라가기: Pipeline.get_params
pipe_params0 = Pipeline.get_params(fresh_pipe, deep=True)
# 따라가기: _BaseComposition._get_params
pipe_params1 = _BaseComposition._get_params(fresh_pipe, "steps", deep=True)
# 따라가기: BaseEstimator.get_params
own_params = BaseEstimator.get_params(fresh_pipe, deep=True)
assert pipe_params0 == pipe_params1
assert sorted(own_params) == Pipeline._get_param_names()
assert set(pipe_params) == set(pipe_params1)
assert pipe_params["model"] is pipe.steps[1][1]
assert pipe_params["model__alpha"] == 1.0 and "scale__with_mean" in pipe_params
assert set(own_params) | {"scale", "model"} <= set(pipe_params)

assert pipe_returned is pipe
inner_model = pipe.named_steps["model"]
assert inner_model.alpha == 3.0
pipe2 = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
# 따라가기: Pipeline.set_params
Pipeline.set_params(pipe2, model__alpha=3.0)
pipe3 = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
# 따라가기: _BaseComposition._set_params
_BaseComposition._set_params(pipe3, "steps", model__alpha=3.0)
pipe3b = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
# 따라가기: BaseEstimator.set_params
BaseEstimator.set_params(pipe3b, model__alpha=3.0)
pipe4 = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
valid_params = pipe4.get_params(deep=True)
key, delim, sub_key = next(iter({"model__alpha": 3.0})).partition("__")
assert (key, delim, sub_key) == ("model", "__", "alpha")
nested_target = valid_params[key]
# 따라가기: BaseEstimator.set_params
BaseEstimator.set_params(nested_target, **{sub_key: 3.0})
assert pipe4.steps[1][1] is nested_target
for done in (pipe2, pipe3, pipe3b, pipe4):
    assert done.get_params()["model__alpha"] == 3.0

replacement = Ridge(alpha=7.0)
pipe.set_params(model=replacement)
assert pipe.steps[1][1] is replacement and inner_model.alpha == 3.0
pipe5 = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
old_steps = pipe5.steps
# 따라가기: _BaseComposition._replace_estimator
_BaseComposition._replace_estimator(pipe5, "steps", "model", replacement)
assert pipe5.steps is not old_steps and pipe5.steps[1] == ("model", replacement)

try:
    est.set_params(nope=1)
except ValueError as e:
    assert "Invalid parameter 'nope'" in str(e)
    assert repr(Ridge._get_param_names()) in str(e)
else:
    raise AssertionError


class VarArgsEstimator(BaseEstimator):
    def __init__(self, *args):
        self.args = args


varargs_est = VarArgsEstimator(1, 2)
try:
    varargs_est.get_params()
except RuntimeError as e:
    assert "no varargs" in str(e)
else:
    raise AssertionError
