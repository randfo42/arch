import numpy as np
from sklearn import base
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler
from sklearn.utils import _param_validation, validation

X = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
scaler = StandardScaler()
init_only_state = dict(vars(scaler))
scaler.fit(X)
X_scaled = scaler.transform(X)

assert init_only_state == {"with_mean": True, "with_std": True, "copy": True}
bad_scaler = StandardScaler(with_mean="yes")
assert vars(bad_scaler)["with_mean"] == "yes"
try:
    bad_scaler.fit(X)
except _param_validation.InvalidParameterError as e:
    assert "'with_mean' parameter of StandardScaler must be an instance of 'bool'" in str(e)
else:
    raise AssertionError
assert not hasattr(bad_scaler, "mean_")

# 따라가기: StandardScaler._parameter_constraints
constraints = StandardScaler._parameter_constraints
assert constraints == {"copy": ["boolean"], "with_mean": ["boolean"], "with_std": ["boolean"]}

fit_wrapper = StandardScaler.fit
# 따라가기: base._fit_context
assert fit_wrapper.__code__.co_qualname == base._fit_context.__name__ + ".<locals>.decorator.<locals>.wrapper"
assert fit_wrapper.__code__.co_filename == base.__file__
assert fit_wrapper.__code__.co_freevars == ("fit_method", "prefer_skip_nested_validation")
# 따라가기: StandardScaler.fit
inner_fit = StandardScaler.fit.__wrapped__
assert inner_fit.__code__.co_qualname == "StandardScaler.fit"
assert fit_wrapper.__closure__[0].cell_contents is inner_fit
assert fit_wrapper.__closure__[1].cell_contents is True

# 따라가기: base.get_config
assert base.get_config()["skip_parameter_validation"] is False
# 따라가기: base.BaseEstimator._validate_params
base.BaseEstimator._validate_params(StandardScaler())
# 따라가기: base.BaseEstimator.get_params
ctor_params = base.BaseEstimator.get_params(scaler, deep=False)
assert ctor_params == init_only_state
# 따라가기: _param_validation.validate_parameter_constraints
_param_validation.validate_parameter_constraints(constraints, ctor_params, caller_name="StandardScaler")
try:
    _param_validation.validate_parameter_constraints(
        constraints, bad_scaler.get_params(deep=False), caller_name="StandardScaler"
    )
except _param_validation.InvalidParameterError as e:
    assert "'with_mean' parameter of StandardScaler" in str(e)
else:
    raise AssertionError

manual = StandardScaler()
# 따라가기: StandardScaler._reset
manual._reset()
assert vars(manual) == init_only_state
# 따라가기: StandardScaler._partial_fit
returned = manual._partial_fit(X, None, None, "fit")
assert returned is manual
for name in ("mean_", "var_", "scale_", "n_features_in_", "n_samples_seen_"):
    assert name in vars(manual) and name not in init_only_state
assert np.array_equal(manual.mean_, scaler.mean_) and manual.mean_.tolist() == [3.0, 6.0]
assert np.array_equal(manual.scale_, scaler.scale_)
assert manual.n_features_in_ == scaler.n_features_in_ == 2
assert manual.n_samples_seen_ == scaler.n_samples_seen_ == 3
manual._reset()
assert "scale_" not in vars(manual) and "mean_" not in vars(manual)
assert "n_features_in_" in vars(manual)
assert inner_fit(StandardScaler(), X).mean_.tolist() == scaler.mean_.tolist()

# 따라가기: validation.check_is_fitted
validation.check_is_fitted(scaler)
# 따라가기: validation.get_tags
assert validation.get_tags(scaler).requires_fit is True
# 따라가기: validation._is_fitted
assert validation._is_fitted(scaler) is True
assert validation._is_fitted(StandardScaler()) is False
assert not hasattr(scaler, "__sklearn_is_fitted__")
fitted_attrs = [v for v in vars(scaler) if v.endswith("_") and not v.startswith("__")]
assert sorted(fitted_attrs) == ["mean_", "n_features_in_", "n_samples_seen_", "scale_", "var_"]
assert np.allclose(X_scaled, (X - scaler.mean_) / scaler.scale_)

fake_fitted = StandardScaler()
fake_fitted.anything_ = None
assert validation._is_fitted(fake_fitted) is True
validation.check_is_fitted(fake_fitted)

unfitted = StandardScaler()
for call in (lambda: unfitted.transform(X), lambda: validation.check_is_fitted(unfitted)):
    try:
        call()
    except NotFittedError as e:
        assert str(e).startswith("This StandardScaler instance is not fitted yet.")
        assert isinstance(e, (ValueError, AttributeError))
    else:
        raise AssertionError
