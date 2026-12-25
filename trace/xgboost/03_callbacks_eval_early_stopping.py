import ctypes

import numpy as np
import xgboost as xgb
from xgboost import callback, core, training

rng = np.random.default_rng(0)
X_train = rng.normal(size=(300, 4)).astype(np.float32)
y_train = (X_train[:, 0] > 0).astype(np.float32)
X_valid = rng.normal(size=(200, 4)).astype(np.float32)
y_valid_noise = rng.integers(0, 2, size=200).astype(np.float32)
dtrain = xgb.DMatrix(X_train, label=y_train)
dvalid = xgb.DMatrix(X_valid, label=y_valid_noise)
params = {"objective": "binary:logistic", "max_depth": 4, "eta": 1.0, "eval_metric": "logloss"}
N, k = 50, 3
evals = [(dtrain, "train"), (dvalid, "valid")]
history = {}
# 따라가기: training.train
booster = xgb.train(params, dtrain, num_boost_round=N, evals=evals, early_stopping_rounds=k, evals_result=history, verbose_eval=False)
stopped_rounds = booster.num_boosted_rounds()
assert stopped_rounds < N and booster.best_iteration == stopped_rounds - 1 - k
assert booster.attributes() == {"best_iteration": str(booster.best_iteration), "best_score": str(booster.best_score)}

bst = xgb.Booster(params, [dtrain] + [d[0] for d in evals])
# 따라가기: callback.EarlyStopping
early_stop = callback.EarlyStopping(rounds=k, maximize=None)
# 따라가기: callback.CallbackContainer
cb_container = callback.CallbackContainer([early_stop], metric=None, output_margin=False)
# 따라가기: CallbackContainer.before_training
bst = cb_container.before_training(bst)
assert early_stop.starting_round == 0 and early_stop.current_rounds == 0 and early_stop.stopping_history == {}
for i in range(N):
    # 따라가기: CallbackContainer.before_iteration
    if cb_container.before_iteration(bst, i, dtrain, evals):
        break
    bst.update(dtrain, iteration=i)
    # 따라가기: CallbackContainer.after_iteration
    if cb_container.after_iteration(bst, i, dtrain, evals):
        break
# 따라가기: CallbackContainer.after_training
bst = cb_container.after_training(bst)
evals_result = {}
evals_result.update(cb_container.history)
# 따라가기: Booster.reset
bst = bst.reset()
assert bst.num_boosted_rounds() == stopped_rounds and evals_result == history
assert bst.best_iteration == booster.best_iteration and bst.best_score == booster.best_score

bst2 = xgb.Booster(params, [dtrain] + [d[0] for d in evals])
early_stop2 = callback.EarlyStopping(rounds=k)
cb_container2 = callback.CallbackContainer([early_stop2], metric=None, output_margin=False)
bst2 = cb_container2.before_training(bst2)
raw_strings = []
for i in range(N):
    if cb_container2.before_iteration(bst2, i, dtrain, evals):
        break
    bst2.update(dtrain, iteration=i)
    assert isinstance(bst2.handle, ctypes.c_void_p)
    dmats = core.c_array(ctypes.c_void_p, [d[0].handle for d in evals])
    evnames = core.c_array(ctypes.c_char_p, [core.c_str(d[1]) for d in evals])
    msg = ctypes.c_char_p()
    # 네이티브: src/c_api/c_api.cc :: XGBoosterEvalOneIter
    # 네이티브: src/learner.cc :: EvalOneIter
    core._check_call(core._LIB.XGBoosterEvalOneIter(bst2.handle, ctypes.c_int(i), dmats, evnames, core.c_bst_ulong(len(evals)), ctypes.byref(msg)))
    score = msg.value.decode()
    raw_strings.append(score)
    # 따라가기: core._parse_eval_str
    metric_score = core._parse_eval_str(score)
    assert [name for name, _ in metric_score] == ["train-logloss", "valid-logloss"]
    # 따라가기: CallbackContainer._update_history
    cb_container2._update_history(metric_score, i)
    # 따라가기: cb_container2.history
    assert cb_container2.history["valid"]["logloss"][-1] == metric_score[1][1]
    # 따라가기: EarlyStopping.after_iteration
    should_stop = any(c.after_iteration(bst2, i, cb_container2.history) for c in cb_container2.callbacks)
    # 따라가기: EarlyStopping.current_rounds
    assert early_stop2.current_rounds == i - int(bst2.attr("best_iteration"))
    if should_stop:
        break
bst2 = cb_container2.after_training(bst2).reset()
assert raw_strings[0].startswith("[0]\ttrain-logloss:") and "\tvalid-logloss:" in raw_strings[0]
assert len(raw_strings) == stopped_rounds and dict(cb_container2.history) == history
# 따라가기: EarlyStopping.stopping_history
assert early_stop2.stopping_history == {"valid": {"logloss": history["valid"]["logloss"]}}
# 따라가기: EarlyStopping.best_scores
assert early_stop2.best_scores == {"valid": {"logloss": [booster.best_score]}}
assert early_stop2.current_rounds == k and early_stop2.maximize is False
# 따라가기: Booster.attributes
assert bst2.attributes() == booster.attributes()
best_valid = min(history["valid"]["logloss"])
assert history["valid"]["logloss"].index(best_valid) == booster.best_iteration

empty_eval = bst2.eval_set([], 0)
assert empty_eval == "[0]" and core._parse_eval_str(empty_eval) == []
try:
    xgb.train(params, dtrain, num_boost_round=N, early_stopping_rounds=k, verbose_eval=False)
except ValueError as e:
    assert "Must have at least 1 validation dataset for early stopping." in str(e)
else:
    raise AssertionError
