import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, _ridge
from sklearn.utils import validation
from sklearn.utils._array_api import get_namespace

X = pd.DataFrame({"area": [50, 60, 80, 100], "rooms": [1, 2, 3, 3]})
y = [1.0, 1.5, 2.2, 2.9]
X_new = pd.DataFrame({"area": [70], "rooms": [2]})
model = Ridge().fit(X, y)
y_pred = model.predict(X_new)

unfitted = Ridge()
assert not hasattr(unfitted, "n_features_in_") and not hasattr(unfitted, "feature_names_in_")
# 따라가기: _ridge._get_valid_accept_sparse
accept_sparse = _ridge._get_valid_accept_sparse(False, unfitted.solver)
ridge_fit_params = dict(
    accept_sparse=accept_sparse, dtype=[np.float64, np.float32],
    force_writeable=True, multi_output=True, y_numeric=True,
)
# 따라가기: validation.validate_data
X_valid, y_valid = validation.validate_data(unfitted, X, y, reset=True, **ridge_fit_params)
assert unfitted.n_features_in_ == model.n_features_in_ == 2
assert unfitted.feature_names_in_.tolist() == model.feature_names_in_.tolist() == ["area", "rooms"]

step = Ridge()
# 따라가기: validation._check_feature_names
validation._check_feature_names(step, X, reset=True)
assert step.feature_names_in_.tolist() == ["area", "rooms"] and not hasattr(step, "n_features_in_")
# 따라가기: validation.get_tags
tags = validation.get_tags(step)
assert tags.target_tags.required
# 따라가기: validation.check_X_y
X_checked, y_checked = validation.check_X_y(X, y, estimator=step, **ridge_fit_params)
ridge_X_params = {k: v for k, v in ridge_fit_params.items() if k not in ("multi_output", "y_numeric")}
# 따라가기: validation.check_array
X_arr = validation.check_array(X, estimator=step, input_name="X", **ridge_X_params)
assert X.dtypes.tolist() == [np.int64, np.int64]
assert type(X_arr) is np.ndarray and X_arr.dtype == np.float64 and X_arr.shape == (4, 2)
# 따라가기: get_namespace
xp, _ = get_namespace(X_arr)
assert xp is not np
# 따라가기: validation._assert_all_finite
validation._assert_all_finite(X_arr, input_name="X", estimator_name="Ridge", allow_nan=False)
# 따라가기: validation._check_y
y_arr = validation._check_y(y, multi_output=True, y_numeric=True, estimator=step)
assert y_arr.dtype == np.float64 and y_arr.shape == (4,)
# 따라가기: validation.check_consistent_length
validation.check_consistent_length(X_arr, y_arr)
# 따라가기: validation._check_n_features
validation._check_n_features(step, X_arr, reset=True)
assert step.n_features_in_ == model.n_features_in_
for X_step, y_step in ((X_valid, y_valid), (X_checked, y_checked), (X_arr, y_arr)):
    assert np.array_equal(X_step, X.to_numpy(dtype=np.float64)) and X_step.dtype == np.float64
    assert np.array_equal(y_step, np.asarray(y))

# 따라가기: validation.check_is_fitted
validation.check_is_fitted(model)
X_new_arr = validation.validate_data(model, X_new, accept_sparse=["csr", "csc", "coo"], reset=False)
assert X_new_arr.dtype == np.int64 and X_new_arr.shape == (1, model.n_features_in_)
assert np.allclose(X_new_arr @ model.coef_ + model.intercept_, y_pred)

X_nan = X.astype(np.float64)
X_nan.loc[0, "area"] = np.nan
try:
    Ridge().fit(X_nan, y)
except ValueError as e:
    assert "Input X contains NaN" in str(e)
else:
    raise AssertionError
X_nan_arr = X_nan.to_numpy()
assert not xp.isfinite(xp.sum(X_nan_arr))
try:
    # 따라가기: validation._assert_all_finite_element_wise
    validation._assert_all_finite_element_wise(X_nan_arr, xp=xp, allow_nan=False, input_name="X")
except ValueError as e:
    assert "Input X contains NaN" in str(e)
else:
    raise AssertionError

try:
    Ridge().fit([50, 60, 80, 100], y)
except ValueError as e:
    assert "Expected 2D array, got 1D array instead" in str(e)
else:
    raise AssertionError

model_from_lists = Ridge().fit(X.to_numpy().tolist(), y)
assert model_from_lists.n_features_in_ == 2 and not hasattr(model_from_lists, "feature_names_in_")
try:
    model_from_lists.predict([[70, 2, 1]])
except ValueError as e:
    assert "X has 3 features, but Ridge is expecting 2 features as input" in str(e)
else:
    raise AssertionError

try:
    model.predict(pd.DataFrame({"area": [70], "floors": [2]}))
except ValueError as e:
    assert "Feature names unseen at fit time:\n- floors" in str(e)
else:
    raise AssertionError
try:
    model.predict(X_new[["rooms", "area"]])
except ValueError as e:
    assert "Feature names must be in the same order as they were in fit" in str(e)
else:
    raise AssertionError
