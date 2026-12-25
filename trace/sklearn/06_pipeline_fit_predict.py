import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.callback._callback_support import CallbackSupportMixin
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.pipeline import (
    Pipeline, _final_estimator_has, _fit_transform_one, _fit_transform_one_with_callbacks,
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils._available_if import _AvailableIfDescriptor
from sklearn.utils._metadata_requests import _routing_enabled
from sklearn.utils.validation import check_is_fitted, check_memory

rng = np.random.RandomState(0)
X_train, y_train, X_test = rng.rand(30, 3), rng.rand(30), rng.rand(5, 3)
scaler, ridge = StandardScaler(), Ridge()
pipe = Pipeline([("scale", scaler), ("model", ridge)])
steps_as_given = pipe.steps
assert pipe.named_steps.scale is scaler and not hasattr(scaler, "mean_")
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

assert pipe.steps is not steps_as_given and pipe.steps == steps_as_given
assert pipe.steps[0][1] is scaler and hasattr(scaler, "mean_")
assert pipe.steps[1][1] is ridge and hasattr(ridge, "coef_")

fresh = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
# 따라가기: BaseEstimator._validate_params
BaseEstimator._validate_params(fresh)
# 따라가기: CallbackSupportMixin._init_callback_context
callback_ctx = CallbackSupportMixin._init_callback_context(fresh, max_subtasks=len(fresh.steps))
# 따라가기: _routing_enabled
assert _routing_enabled() is False
# 따라가기: Pipeline._check_method_params
routed_params = fresh._check_method_params(method="fit", props={})
assert routed_params["scale"]["fit_transform"] == {} and routed_params["model"]["fit"] == {}
# 따라가기: Pipeline._fit
Xt_fit = fresh._fit(X_train, y_train, routed_params, raw_params={}, callback_ctx=callback_ctx)
assert not hasattr(fresh._final_estimator, "coef_")

# 따라가기: check_memory
memory = check_memory(fresh.memory)
assert memory.location is None
fit_transform_one_cached = memory.cache(
    _fit_transform_one_with_callbacks, ignore=["caller", "callback_ctx", "callback_params"]
)
# 따라가기: Pipeline._iter
fit_stages = list(fresh._iter(with_final=False, filter_passthrough=False))
assert [(idx, name) for idx, name, _ in fit_stages] == [(0, "scale")]
# 따라가기: Pipeline._get_metadata_for_step
step_params = fresh._get_metadata_for_step(
    step_idx=0, step_params=routed_params["scale"], all_params={}
)
assert step_params is routed_params["scale"]
manual_scaler = StandardScaler()
# 따라가기: _fit_transform_one
Xt_manual, fitted_scaler = _fit_transform_one(
    manual_scaler, X_train, y_train, None, message_clsname="Pipeline", message=None,
    params=step_params,
)
assert fitted_scaler is manual_scaler
# 따라가기: TransformerMixin.fit_transform
Xt_mixin = TransformerMixin.fit_transform(StandardScaler(), X_train, y_train)
assert np.allclose(Xt_fit, Xt_manual) and np.allclose(Xt_fit, Xt_mixin)
# 따라가기: Pipeline._final_estimator
fresh._final_estimator.fit(Xt_fit, y_train, **routed_params["model"]["fit"])
assert np.allclose(fresh.predict(X_test), y_pred)

predict_descriptor = Pipeline.__dict__["predict"]
# 따라가기: _AvailableIfDescriptor
assert isinstance(predict_descriptor, _AvailableIfDescriptor)
# 따라가기: _AvailableIfDescriptor.__get__
bound_predict = predict_descriptor.__get__(pipe, Pipeline)
# 따라가기: _AvailableIfDescriptor._check
predict_descriptor._check(pipe, owner=Pipeline)
# 따라가기: _final_estimator_has
assert predict_descriptor.check.__code__ is _final_estimator_has("predict").__code__
assert predict_descriptor.check(pipe) is True
# 따라가기: check_is_fitted
check_is_fitted(pipe)
# 따라가기: Pipeline.__sklearn_is_fitted__
assert pipe.__sklearn_is_fitted__() is True
Xt = X_test
for idx, name, transformer in pipe._iter(with_final=False):
    Xt = transformer.transform(Xt)
assert (idx, name, transformer) == (0, "scale", scaler)
y_manual = pipe.steps[-1][1].predict(Xt)
assert np.array_equal(y_manual, y_pred) and np.array_equal(bound_predict(X_test), y_pred)

transform_only = Pipeline([("scale", StandardScaler()), ("scale_again", StandardScaler())])
assert not hasattr(transform_only, "predict")
assert hasattr(transform_only, "transform")

with_skip = Pipeline([("skip", "passthrough"), ("scale", StandardScaler()), ("model", Ridge())])
assert [name for _, name, _ in with_skip._iter(with_final=False)] == ["scale"]
assert [name for _, name, _ in with_skip._iter(with_final=False, filter_passthrough=False)] == ["skip", "scale"]
assert np.allclose(with_skip.fit(X_train, y_train).predict(X_test), y_pred)

ridge_in_middle = Pipeline([("model", Ridge()), ("scale", StandardScaler())])
try:
    ridge_in_middle.fit(X_train, y_train)
except TypeError as e:
    assert "All intermediate steps should be transformers" in str(e)
else:
    raise AssertionError

unfitted = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
try:
    unfitted.predict(X_test)
except NotFittedError as e:
    assert "is not fitted yet" in str(e)
else:
    raise AssertionError
