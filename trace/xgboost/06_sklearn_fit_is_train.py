import ctypes
import json

import numpy as np
import xgboost as xgb
from sklearn.exceptions import NotFittedError
from xgboost import core, sklearn
from xgboost._c_api import make_jcargs
from xgboost._data_utils import _ensure_np_dtype, array_interface
from xgboost.sklearn import XGBClassifier, XGBModel

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 4)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(int)
# 따라가기: XGBClassifier.fit
clf = xgb.XGBClassifier(n_estimators=3, max_depth=2, learning_rate=0.5).fit(X, y, eval_set=[(X, y)], verbose=False)
# 따라가기: XGBClassifier.predict_proba
proba = clf.predict_proba(X)

unfitted = xgb.XGBClassifier(n_estimators=3, max_depth=2, learning_rate=0.5)
assert not hasattr(unfitted, "_Booster") and unfitted.objective == "binary:logistic" and unfitted.tree_method is None

classes = np.unique(np.asarray(y))
# 따라가기: XGBModel.__sklearn_is_fitted__
assert not unfitted.__sklearn_is_fitted__() and clf.__sklearn_is_fitted__()
n_classes = len(classes)
assert clf.n_classes_ == n_classes == 2 and np.array_equal(clf.classes_, classes)
# 따라가기: XGBModel.get_xgb_params
params = unfitted.get_xgb_params()
assert params["objective"] == "binary:logistic" and params["max_depth"] == 2 and params["learning_rate"] == 0.5
assert "n_estimators" not in params and "callbacks" not in params and params["tree_method"] is None
# 따라가기: XGBModel._configure_fit
model, metric, params = unfitted._configure_fit(None, params)
assert model is None and metric is None
# 따라가기: sklearn.get_model_categories
model, feature_types = sklearn.get_model_categories(X, model, unfitted.feature_types)
assert feature_types is None
eval_set = [(X, y)]
# 따라가기: sklearn._can_use_qdm
assert sklearn._can_use_qdm(unfitted.tree_method, unfitted.device) and unfitted.booster != "gblinear"
# 따라가기: sklearn._wrap_evaluation_matrices
# 따라가기: XGBModel._create_dmatrix
train_dmatrix, evals = sklearn._wrap_evaluation_matrices(
    missing=unfitted.missing,
    X=X,
    y=y,
    group=None,
    qid=None,
    sample_weight=None,
    base_margin=None,
    feature_weights=unfitted.feature_weights,
    eval_set=eval_set,
    sample_weight_eval_set=None,
    base_margin_eval_set=None,
    eval_group=None,
    eval_qid=None,
    create_dmatrix=unfitted._create_dmatrix,
    enable_categorical=unfitted.enable_categorical,
    feature_types=feature_types,
)
assert type(train_dmatrix) is xgb.QuantileDMatrix
assert evals == [(train_dmatrix, "validation_0")]
evals_result = {}
# 따라가기: XGBModel.get_num_boosting_rounds
num_boost_round = unfitted.get_num_boosting_rounds()
assert num_boost_round == 3
# 따라가기: xgboost.training.train
booster = xgb.train(params, train_dmatrix, num_boost_round, evals=evals, evals_result=evals_result, verbose_eval=False, callbacks=unfitted.callbacks)
assert type(booster) is core.Booster and booster.num_boosted_rounds() == 3
# 따라가기: XGBModel._set_evaluation_result
unfitted._set_evaluation_result(evals_result)
assert unfitted.evals_result_ == clf.evals_result_ and len(clf.evals_result_["validation_0"]["logloss"]) == 3

# 따라가기: XGBModel.get_booster
assert clf.get_booster() is clf._Booster and type(clf._Booster) is core.Booster
config = json.loads(clf.get_booster().save_config())
assert config["learner"]["objective"]["name"] == "binary:logistic" == clf.objective
assert config["learner"]["gradient_booster"]["gbtree_train_param"]["tree_method"] == "auto"
assert config["learner"]["gradient_booster"]["gbtree_train_param"]["updater"] == "grow_quantile_histmaker"

# 따라가기: XGBModel.predict
assert np.array_equal(XGBModel.predict(clf, X), proba[:, 1])
# 따라가기: XGBModel._get_iteration_range
iteration_range = clf._get_iteration_range(None)
assert iteration_range == (0, 0)
# 따라가기: XGBModel._can_use_inplace_predict
assert clf._can_use_inplace_predict()
# 따라가기: core.Booster.inplace_predict
class_one = clf.get_booster().inplace_predict(X, iteration_range=iteration_range, predict_type="value", missing=clf.missing)
assert class_one.shape == (64,)
# 따라가기: _c_api.make_jcargs
args = make_jcargs(type=0, training=False, iteration_begin=0, iteration_end=0, missing=clf.missing, strict_shape=False, cache_id=0)
data, _ = _ensure_np_dtype(X, X.dtype)
preds = ctypes.POINTER(ctypes.c_float)()
shape = ctypes.POINTER(core.c_bst_ulong)()
dims = core.c_bst_ulong()
# 네이티브: src/c_api/c_api.cc :: XGBoosterPredictFromDense
# 네이티브: src/learner.cc :: InplacePredict
# 네이티브: src/gbm/gbtree.cc :: GBTree::InplacePredict
# 네이티브: src/predictor/cpu_predictor.cc :: InplacePredictCPU
core._check_call(core._LIB.XGBoosterPredictFromDense(clf.get_booster().handle, array_interface(data), args, ctypes.c_void_p(), ctypes.byref(shape), ctypes.byref(dims), ctypes.byref(preds)))
# 따라가기: core._prediction_output
class_one_native = core._prediction_output(shape, dims, preds, False)
assert np.array_equal(class_one_native, class_one) and np.array_equal(booster.inplace_predict(X), class_one)
# 따라가기: sklearn._cls_predict_proba
proba_direct = sklearn._cls_predict_proba(clf.n_classes_, class_one_native, np.vstack)
assert proba_direct.shape == (64, 2) and np.array_equal(proba_direct[:, 0], 1.0 - class_one)
assert np.array_equal(proba_direct, proba) and np.array_equal(XGBClassifier.predict_proba(clf, X), proba)

assert issubclass(NotFittedError, AttributeError)
assert XGBModel._get_iteration_range(unfitted, None) == (0, 0)
fresh = xgb.XGBClassifier()
try:
    fresh.predict(X)
except NotFittedError as e:
    assert "need to call fit or load_model beforehand" in str(e)
else:
    raise AssertionError
