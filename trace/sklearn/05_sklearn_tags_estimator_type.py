import traceback

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, MultiOutputMixin, RegressorMixin
from sklearn.base import is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.linear_model._ridge import _BaseRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import ClassifierTags, InputTags, RegressorTags, Tags, TargetTags, get_tags
from sklearn.utils.validation import _is_fitted, check_is_fitted

clf = LogisticRegression()
reg = Ridge()
clf_is_classifier = is_classifier(clf)
reg_is_regressor = is_regressor(reg)
clf_tags = get_tags(clf)
assert clf_is_classifier and reg_is_regressor
assert not is_classifier(reg) and not is_regressor(clf)

# 따라가기: get_tags
assert get_tags(clf).estimator_type == "classifier"
clf_tag_owners = [c.__name__ for c in type(clf).__mro__ if "__sklearn_tags__" in vars(c)]
assert clf_tag_owners == ["LogisticRegression", "ClassifierMixin", "BaseEstimator"]
# 따라가기: LogisticRegression.__sklearn_tags__
lr_level = LogisticRegression.__sklearn_tags__(clf)
# 따라가기: ClassifierMixin.__sklearn_tags__
mixin_level = ClassifierMixin.__sklearn_tags__(clf)
# 따라가기: BaseEstimator.__sklearn_tags__
base_level = BaseEstimator.__sklearn_tags__(clf)
assert base_level == Tags(estimator_type=None, target_tags=TargetTags(required=False))
assert base_level.classifier_tags is None and base_level.requires_fit
assert base_level.input_tags == InputTags() and base_level.input_tags.two_d_array
assert mixin_level.estimator_type == "classifier" and mixin_level.target_tags.required
assert mixin_level.classifier_tags == ClassifierTags(multi_class=True)
assert not mixin_level.input_tags.sparse and lr_level.input_tags.sparse
assert lr_level == clf_tags
assert get_tags(LogisticRegression(solver="liblinear")).classifier_tags.multi_class is False

reg_tag_owners = [c.__name__ for c in type(reg).__mro__ if "__sklearn_tags__" in vars(c)]
assert reg_tag_owners == ["MultiOutputMixin", "RegressorMixin", "_BaseRidge", "BaseEstimator"]
# 따라가기: MultiOutputMixin.__sklearn_tags__
multi_level = MultiOutputMixin.__sklearn_tags__(reg)
# 따라가기: RegressorMixin.__sklearn_tags__
regmix_level = RegressorMixin.__sklearn_tags__(reg)
# 따라가기: _BaseRidge.__sklearn_tags__
ridge_level = _BaseRidge.__sklearn_tags__(reg)
assert ridge_level.estimator_type is None and ridge_level.input_tags.sparse
assert regmix_level.estimator_type == "regressor" and regmix_level.regressor_tags == RegressorTags()
assert not regmix_level.target_tags.multi_output and multi_level.target_tags.multi_output
assert multi_level == get_tags(reg)

try:
    check_is_fitted(clf)
except NotFittedError as e:
    assert "LogisticRegression instance is not fitted yet" in str(e)
else:
    raise AssertionError
# 따라가기: Tags.requires_fit
assert clf_tags.requires_fit and not _is_fitted(clf)


class FixedRule(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.requires_fit = False
        return tags


rule = FixedRule()
assert check_is_fitted(rule) is None and not _is_fitted(rule)
assert is_classifier(rule) and get_tags(rule).requires_fit is False

pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
assert is_classifier(pipe) and not isinstance(pipe, ClassifierMixin)
# 따라가기: Pipeline.__sklearn_tags__
pipe_tags = pipe.__sklearn_tags__()
assert pipe_tags.estimator_type == "classifier"
assert pipe_tags.classifier_tags == clf_tags.classifier_tags
assert pipe_tags.target_tags.multi_output == clf_tags.target_tags.multi_output
assert pipe_tags.input_tags.sparse is False and get_tags(StandardScaler(with_mean=False)).input_tags.sparse


class MeanDuck:
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


X = np.arange(12.0).reshape(6, 2)
y = np.arange(6.0)
duck_pipe = Pipeline([("scale", StandardScaler()), ("duck", MeanDuck())])
duck_pipe.fit(X, y)
assert duck_pipe.steps[-1][1].mean_ == 2.5 and hasattr(duck_pipe.steps[0][1], "mean_")
duck_pipe_tags = get_tags(duck_pipe)
assert duck_pipe_tags.estimator_type is None and not is_classifier(duck_pipe)

try:
    # 따라가기: Pipeline.predict
    duck_pipe.predict(X)
except AttributeError as e:
    assert "'MeanDuck' object has no attribute '__sklearn_tags__'" in str(e)
    assert "Make sure to inherit from `BaseEstimator`" in str(e)
    raised_path = [frame.name for frame in traceback.extract_tb(e.__traceback__)]
    assert raised_path[-6:] == [
        "predict", "check_is_fitted", "_is_fitted", "__sklearn_is_fitted__", "check_is_fitted", "get_tags",
    ]
else:
    raise AssertionError
