import ctypes
import json

import numpy as np
import xgboost as xgb
from xgboost import callback, core, training

rng = np.random.default_rng(0)
X = rng.normal(size=(64, 4)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)
feature_names = ["age", "income", "tenure", "visits"]
dtrain = xgb.DMatrix(X, label=y, feature_names=feature_names)
params = {"objective": "binary:logistic", "max_depth": 2}
booster = xgb.train(params, dtrain, num_boost_round=3)
assert booster.num_boosted_rounds() == 3 and len(booster.get_dump()) == 3

# 따라가기: training.train
assert xgb.train is training.train
# 따라가기: core.Booster
manual = core.Booster.__new__(core.Booster)
manual.handle = ctypes.c_void_p()
dmats = core.c_array(ctypes.c_void_p, [dtrain.handle])
# 네이티브: src/c_api/c_api.cc :: XGBoosterCreate
core._check_call(core._LIB.XGBoosterCreate(dmats, core.c_bst_ulong(1), ctypes.byref(manual.handle)))
assert isinstance(manual.handle, ctypes.c_void_p) and manual.handle.value is not None
# 따라가기: Booster._assign_dmatrix_features
manual._assign_dmatrix_features(dtrain)
assert manual.feature_names == dtrain.feature_names == feature_names
# 따라가기: core._configure_metrics
params_processed = core._configure_metrics(params.copy())
# 따라가기: Booster._configure_constraints
params_processed = manual._configure_constraints(params_processed)
assert isinstance(params_processed, list)
params_processed.append(("validate_parameters", True))
# 따라가기: Booster._prepare_parameters
prepared = core.Booster._prepare_parameters(params_processed)
assert prepared == [("objective", "binary:logistic"), ("max_depth", "2"), ("validate_parameters", "True")]
# 따라가기: core.make_jcargs
params_json = core.make_jcargs(params=prepared)
assert json.loads(params_json) == {"params": [list(kv) for kv in prepared]}
# 네이티브: src/c_api/c_api.cc :: XGBoosterSetParams
core._check_call(core._LIB.XGBoosterSetParams(manual.handle, params_json))
assert manual.num_boosted_rounds() == 0
try:
    manual.get_dump()
except core.XGBoostError as e:
    assert "feature_names.size() == n_features (4 vs. 0)" in str(e)
else:
    raise AssertionError

# 따라가기: callback.EvaluationMonitor
# 따라가기: callback.CallbackContainer
cb_container = callback.CallbackContainer([callback.EvaluationMonitor(period=1)], metric=None, output_margin=False)
# 따라가기: CallbackContainer.before_training
manual = cb_container.before_training(manual)
evals = []
for i in range(2):
    # 따라가기: CallbackContainer.before_iteration
    assert cb_container.before_iteration(manual, i, dtrain, evals) is False
    # 따라가기: Booster.update
    manual.update(dtrain, iteration=i)
    # 따라가기: CallbackContainer.after_iteration
    assert cb_container.after_iteration(manual, i, dtrain, evals) is False
    assert manual.num_boosted_rounds() == len(manual.get_dump()) == i + 1

last_round = 2
assert cb_container.before_iteration(manual, last_round, dtrain, evals) is False
manual._assign_dmatrix_features(dtrain)
# 네이티브: src/c_api/c_api.cc :: XGBoosterUpdateOneIter
# 네이티브: src/learner.cc :: UpdateOneIter
# 네이티브: src/learner.cc :: PredictRaw
# 네이티브: src/learner.cc :: obj_->GetGradient
# 네이티브: src/objective/logistic_obj.cc :: GetGradient
# 네이티브: src/learner.cc :: gbm_->DoBoost
# 네이티브: src/gbm/gbtree.cc :: GBTree::DoBoost
# 네이티브: src/gbm/gbtree.cc :: GBTree::BoostNewTrees
# 네이티브: src/gbm/gbtree.cc :: up->Update
# 네이티브: src/tree/updater_quantile_hist.cc :: QuantileHistMaker
# 네이티브: src/tree/updater_quantile_hist.cc :: UpdateTree
# 네이티브: src/gbm/gbtree.cc :: PredictFromLeafIdsKernel
# 네이티브: src/gbm/gbtree.cc :: GBTree::CommitModel
core._check_call(core._LIB.XGBoosterUpdateOneIter(manual.handle, ctypes.c_int(last_round), dtrain.handle))
assert manual.num_boosted_rounds() == len(manual.get_dump()) == 3
assert cb_container.after_iteration(manual, last_round, dtrain, evals) is False
assert cb_container.history == {}
# 따라가기: CallbackContainer.after_training
manual = cb_container.after_training(manual)
# 따라가기: Booster.reset
# 네이티브: src/c_api/c_api.cc :: XGBoosterReset
manual = manual.reset()

learner_config = json.loads(manual.save_config())["learner"]
gbtree_train_param = learner_config["gradient_booster"]["gbtree_train_param"]
assert gbtree_train_param["tree_method"] == "auto" and gbtree_train_param["updater_seq"] == "grow_quantile_histmaker"
assert learner_config["objective"]["name"] == "binary:logistic"
assert manual.get_dump() == booster.get_dump()
assert np.array_equal(manual.predict(dtrain), booster.predict(dtrain))
assert manual.num_boosted_rounds() == booster.num_boosted_rounds() == 3
