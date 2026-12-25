import ctypes
import json

import numpy as np
import xgboost as xgb
from xgboost import core, training
from xgboost._data_utils import array_interface, from_array_interface

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)
dtrain = xgb.DMatrix(X, label=y)
params = {"objective": "binary:logistic", "max_depth": 2, "base_score": 0.5}


def logistic_obj(predt, dtrain):
    label = dtrain.get_label()
    prob = 1.0 / (1.0 + np.exp(-predt))
    return prob - label, prob * (1.0 - prob)


booster = xgb.train(params, dtrain, num_boost_round=2, obj=logistic_obj)
expected_prob = booster.predict(dtrain)

# 따라가기: training.train
assert np.array_equal(training.train(params, dtrain, 2, obj=logistic_obj).predict(dtrain), expected_prob)
# 따라가기: core.Booster
manual = core.Booster(params, [dtrain])
manual_ctypes = core.Booster(params, [dtrain])
assert isinstance(manual.handle, ctypes.c_void_p) and manual.num_boosted_rounds() == 0
# 따라가기: core.Booster.update
manual.update(dtrain, iteration=0, fobj=logistic_obj)
manual_ctypes.update(dtrain, iteration=0, fobj=logistic_obj)
assert manual.num_boosted_rounds() == manual_ctypes.num_boosted_rounds() == 1

# 따라가기: core.Booster.predict
margin = manual.predict(dtrain, output_margin=True, training=True)
assert margin.dtype == np.float32 and margin.shape == (dtrain.num_row(),)
# 따라가기: core.DMatrix.get_label
label = dtrain.get_label()
# 따라가기: core.DMatrix._get_info
assert np.array_equal(dtrain._get_info("label"), label)
c_sdata = ctypes.c_char_p()
# 네이티브: src/c_api/c_api.cc :: XGDMatrixGetInfoRef
core._check_call(core._LIB.XGDMatrixGetInfoRef(dtrain.handle, core.c_str("label"), ctypes.byref(c_sdata)))
label_from_c = from_array_interface(json.loads(c_sdata.value))
assert np.array_equal(label_from_c, y) and np.array_equal(label_from_c, label)
grad, hess = logistic_obj(margin, dtrain)
assert grad.shape == hess.shape == (dtrain.num_row(),)

# 따라가기: core.Booster.boost
manual.boost(dtrain, iteration=1, grad=grad, hess=hess)
assert np.array_equal(manual.predict(dtrain), expected_prob)

# 따라가기: core.Booster._assign_dmatrix_features
manual_ctypes._assign_dmatrix_features(dtrain)
n_samples = dtrain.num_row()
# 따라가기: core._grad_arrinf
grad_inf, hess_inf = core._grad_arrinf(grad, n_samples), core._grad_arrinf(hess, n_samples)
# 따라가기: array_interface
assert grad_inf == array_interface(grad) and json.loads(hess_inf)["shape"] == [n_samples]
assert json.loads(grad_inf)["data"][0] == grad.__array_interface__["data"][0]
# 네이티브: src/c_api/c_api.cc :: XGBoosterTrainOneIter
# 네이티브: src/learner.cc :: BoostOneIter
# 네이티브: src/gbm/gbtree.cc :: GBTree::DoBoost
core._check_call(core._LIB.XGBoosterTrainOneIter(manual_ctypes.handle, dtrain.handle, 1, grad_inf, hess_inf))
assert manual_ctypes.num_boosted_rounds() == 2
assert np.array_equal(manual_ctypes.predict(dtrain), expected_prob)

final_margin = booster.predict(dtrain, output_margin=True)
# 네이티브: src/objective/logistic_obj.cc :: PredTransform
assert np.allclose(1.0 / (1.0 + np.exp(-final_margin)), expected_prob)

builtin = core.Booster(params, [dtrain])
for i in range(2):
    # 네이티브: src/c_api/c_api.cc :: XGBoosterUpdateOneIter
    # 네이티브: src/learner.cc :: GetGradient
    # 네이티브: src/objective/logistic_obj.h :: LogisticGradient
    builtin.update(dtrain, iteration=i)
builtin_prob = builtin.predict(dtrain)
assert np.array_equal(xgb.train(params, dtrain, 2).predict(dtrain), builtin_prob)
assert np.allclose(builtin_prob, expected_prob, atol=1e-6)


def base_score_of(bst):
    return float(json.loads(bst.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))


params_no_base = {"objective": "binary:logistic", "max_depth": 2}
# 네이티브: src/learner.cc :: kUseDefaultIntercept
custom_no_base = xgb.train(params_no_base, dtrain, 2, obj=logistic_obj)
# 네이티브: src/learner.cc :: kEstimateIntercept
builtin_no_base = xgb.train(params_no_base, dtrain, 2)
assert base_score_of(custom_no_base) == 0.5
assert base_score_of(builtin_no_base) != 0.5
assert not np.allclose(custom_no_base.predict(dtrain), builtin_no_base.predict(dtrain), atol=1e-6)

column_grad = grad.reshape(-1, 1)
wide_hess = np.repeat(hess.reshape(-1, 1), 2, axis=1)
try:
    manual.boost(dtrain, iteration=2, grad=column_grad, hess=wide_hess)
except core.XGBoostError as e:
    assert "Mismatched shape between the gradient and hessian" in str(e)
else:
    raise AssertionError
try:
    manual.boost(dtrain, iteration=2, grad=grad.tolist(), hess=hess)
except TypeError as e:
    assert "Expecting `np.ndarray` or `cupy.ndarray` for gradient and hessian" in str(e)
else:
    raise AssertionError
assert manual.num_boosted_rounds() == 2
