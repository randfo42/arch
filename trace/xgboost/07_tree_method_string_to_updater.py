import ctypes
import json
import warnings

import numpy as np
import xgboost as xgb
from xgboost import _c_api, core

assert xgb.build_info()["USE_CUDA"] is False
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 4))
y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(float)
dtrain = xgb.DMatrix(X, label=y)
expected_updaters = {
    "hist": ["grow_quantile_histmaker"],
    "approx": ["grow_histmaker"],
    "exact": ["grow_colmaker", "prune"],
}
root_splits = {}
for tm, updater_names in expected_updaters.items():
    params = {"tree_method": tm, "device": "cpu", "objective": "binary:logistic", "max_depth": 2}
    booster = xgb.train(params, dtrain, 1)
    config = json.loads(booster.save_config())

    manual = core.Booster.__new__(core.Booster)
    manual.handle = ctypes.c_void_p()
    dmats = core.c_array(ctypes.c_void_p, [dtrain.handle])
    # 네이티브: src/c_api/c_api.cc :: XGBoosterCreate
    core._check_call(core._LIB.XGBoosterCreate(dmats, core.c_bst_ulong(1), ctypes.byref(manual.handle)))
    # 따라가기: core.Booster._assign_dmatrix_features
    manual._assign_dmatrix_features(dtrain)
    # 따라가기: core._configure_metrics
    processed = core._configure_metrics(params.copy())
    # 따라가기: core.Booster._configure_constraints
    processed = manual._configure_constraints(processed)
    assert processed == list(params.items())
    processed.append(("validate_parameters", True))
    # 따라가기: core.Booster._prepare_parameters
    prepared = core.Booster._prepare_parameters(processed)
    assert ("max_depth", "2") in prepared and all(type(value) is str for _, value in prepared)
    # 따라가기: _c_api.make_jcargs
    payload = _c_api.make_jcargs(params=prepared)
    assert json.loads(payload) == {"params": [[key, value] for key, value in prepared]}
    # 네이티브: src/c_api/c_api.cc :: XGBoosterSetParams
    # 네이티브: src/learner.cc :: UpdateAndGetUsedParameters(&ctx_, config_args)
    # 네이티브: include/xgboost/context.h :: this->SetDeviceOrdinal(kwargs)
    # 네이티브: src/learner.cc :: ConfigureGBM
    # 네이티브: src/gbm/gbtree.cc :: GBTree::Configure
    # 네이티브: src/gbm/gbtree.cc :: MapTreeMethodToUpdaters
    # 네이티브: src/tree/tree_updater.cc :: TreeUpdater::Create
    core._check_call(core._LIB.XGBoosterSetParams(manual.handle, payload))
    before_training = json.loads(manual.save_config())["learner"]["gradient_booster"]
    assert before_training["gbtree_train_param"]["updater_seq"] == ",".join(updater_names)
    assert [up["name"] for up in before_training["updater"]] == updater_names

    # 따라가기: core.Booster.update
    manual.update(dtrain, 0)
    # 따라가기: core.Booster.reset
    manual.reset()
    json_string = ctypes.c_char_p()
    length = core.c_bst_ulong()
    # 네이티브: src/c_api/c_api.cc :: XGBoosterSaveJsonConfig
    # 네이티브: src/gbm/gbtree.cc :: GBTree::SaveConfig
    core._check_call(core._LIB.XGBoosterSaveJsonConfig(manual.handle, ctypes.byref(length), ctypes.byref(json_string)))
    manual_config = json.loads(json_string.value.decode())
    assert length.value == len(json_string.value)

    learner = config["learner"]
    gbtree_train_param = learner["gradient_booster"]["gbtree_train_param"]
    assert gbtree_train_param["tree_method"] == tm
    assert gbtree_train_param["updater"] == gbtree_train_param["updater_seq"] == ",".join(updater_names)
    assert [up["name"] for up in learner["gradient_booster"]["updater"]] == updater_names
    assert learner["generic_param"]["device"] == "cpu" and learner["objective"]["name"] == "binary:logistic"
    assert manual_config["learner"]["gradient_booster"] == learner["gradient_booster"]
    assert manual.get_dump() == booster.get_dump()
    root = json.loads(booster.get_dump(dump_format="json")[0])
    root_splits[tm] = (root["split"], root["split_condition"])

# 네이티브: src/tree/updater_quantile_hist.cc :: XGBOOST_REGISTER_TREE_UPDATER(QuantileHistMaker, "grow_quantile_histmaker")
# 네이티브: src/tree/updater_approx.cc :: XGBOOST_REGISTER_TREE_UPDATER(GlobalHistMaker, "grow_histmaker")
# 네이티브: src/tree/updater_colmaker.cc :: XGBOOST_REGISTER_TREE_UPDATER(ColMaker, "grow_colmaker")
# 네이티브: src/tree/updater_prune.cc :: XGBOOST_REGISTER_TREE_UPDATER(TreePruner, "prune")
assert {feature for feature, _ in root_splits.values()} == {"f0"}
assert root_splits["hist"][1] == root_splits["approx"][1] != root_splits["exact"][1]

qdm = xgb.QuantileDMatrix(X, label=y)
try:
    # 네이티브: src/tree/updater_colmaker.cc :: LazyGetColumnDensity
    # 네이티브: src/data/quantile_dmatrix.h :: InvalidTreeMethod
    xgb.train({"tree_method": "exact", "device": "cpu"}, qdm, 1)
except xgb.core.XGBoostError as e:
    assert "Only `hist` tree method can use `QuantileDMatrix`." in str(e)
else:
    raise AssertionError

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    # 네이티브: src/context.cc :: CUDAOrdinal
    # 네이티브: src/context.cc :: Device is changed from GPU to CPU
    cuda_booster = xgb.train({"tree_method": "hist", "device": "cuda"}, dtrain, 1)
assert any("Device is changed from GPU to CPU" in str(w.message) for w in caught)
cuda_learner = json.loads(cuda_booster.save_config())["learner"]
assert cuda_learner["generic_param"]["device"] == "cpu"
assert cuda_learner["gradient_booster"]["gbtree_train_param"]["updater_seq"] == "grow_quantile_histmaker"
