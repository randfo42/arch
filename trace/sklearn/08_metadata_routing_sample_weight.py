import numpy as np
import sklearn
from sklearn import config_context
from sklearn.base import clone
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, _fit_transform_one
from sklearn.preprocessing import StandardScaler
from sklearn.utils import Bunch
from sklearn.utils._metadata_requests import MetadataRequest, MetadataRouter, MethodMetadataRequest, RequestMethod
from sklearn.utils._metadata_requests import _MetadataRequester, _routing_enabled, get_routing_for_object, process_routing

rng = np.random.RandomState(0)
X = rng.rand(30, 3) * [1.0, 10.0, 100.0]
y = X @ [1.0, 0.2, 0.03] + rng.rand(30)
w = rng.rand(30) + 0.5

with config_context(enable_metadata_routing=True):
    scaler, ridge = StandardScaler().set_fit_request(sample_weight=False), Ridge().set_fit_request(sample_weight=True)
    pipe = Pipeline([("scale", scaler), ("model", ridge)])
    pipe.fit(X, y, sample_weight=w)

    # 따라가기: _MetadataRequester.__init_subclass__
    assert Ridge.__init_subclass__.__func__ is _MetadataRequester.__dict__["__init_subclass__"].__func__
    set_fit_descriptor = Ridge.__dict__["set_fit_request"]
    assert isinstance(set_fit_descriptor, RequestMethod) and set_fit_descriptor.keys == ["sample_weight"]
    assert "set_fit_request" not in _MetadataRequester.__dict__
    # 따라가기: _MetadataRequester._get_class_level_metadata_request_values
    assert Ridge._get_class_level_metadata_request_values("fit") == {"sample_weight": None}
    # 따라가기: RequestMethod.__get__
    bound_setter = set_fit_descriptor.__get__(ridge, Ridge)
    assert bound_setter.__name__ == "set_fit_request" and bound_setter(sample_weight=True) is ridge
    # 따라가기: ridge._metadata_request
    ridge_request = ridge._metadata_request
    assert isinstance(ridge_request, MetadataRequest) and isinstance(ridge_request.fit, MethodMetadataRequest)
    assert (ridge_request.fit.requests, scaler._metadata_request.fit.requests) == ({"sample_weight": True}, {"sample_weight": False})

    assert _routing_enabled()
    # 따라가기: Pipeline._check_method_params
    routed_in_fit = pipe._check_method_params(method="fit", props={"sample_weight": w})
    # 따라가기: process_routing
    routed = process_routing(pipe, "fit", sample_weight=w)
    # 따라가기: get_routing_for_object
    router = get_routing_for_object(pipe)
    # 따라가기: Pipeline.get_metadata_routing
    raw_router = pipe.get_metadata_routing()
    assert isinstance(router, MetadataRouter) and router is not raw_router
    # 따라가기: MetadataRouter._route_mappings
    assert list(router._route_mappings) == ["callback", "scale", "model"]
    assert ("fit", "fit_transform") in [(p.caller, p.callee) for p in router._route_mappings["scale"].mapping]
    model_request = router._route_mappings["model"].router
    # 따라가기: _MetadataRequester.get_metadata_routing
    ridge_routing = ridge.get_metadata_routing()
    # 따라가기: _MetadataRequester._get_metadata_request
    assert ridge._get_metadata_request().fit.requests == ridge_routing.fit.requests == model_request.fit.requests
    # 따라가기: MetadataRouter.validate_metadata
    router.validate_metadata(method="fit", params={"sample_weight": w})
    # 따라가기: MetadataRouter.route_params
    routed_manual = router.route_params(caller="fit", params={"sample_weight": w})
    # 따라가기: MethodMetadataRequest._route_params
    model_fit_params = model_request.fit._route_params(params={"sample_weight": w}, parent=pipe, caller="fit")
    assert model_fit_params["sample_weight"] is w
    for r in (routed_in_fit, routed, routed_manual):
        assert isinstance(r, Bunch) and r["model"]["fit"]["sample_weight"] is w
        assert r["scale"]["fit_transform"] == {} and r["model"]["transform"] == {}

    # 따라가기: _fit_transform_one
    Xt, fitted_scaler = _fit_transform_one(scaler, X, y, None, params=routed["scale"])
    assert fitted_scaler is scaler and np.allclose(scaler.mean_, X.mean(axis=0))
    hand_ridge = Ridge().fit(Xt, y, **routed["model"]["fit"])
    assert np.allclose(hand_ridge.coef_, ridge.coef_)
    assert not np.allclose(Ridge().fit(Xt, y).coef_, ridge.coef_)

    unset_pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
    assert sklearn.get_config()["enable_metadata_auto_requests"] is True
    assert get_routing_for_object(unset_pipe)._route_mappings["model"].router.fit.requests == {"sample_weight": True}

    with config_context(enable_metadata_auto_requests=False):
        assert Ridge().get_metadata_routing().fit.requests == {"sample_weight": None}
        unset_router = get_routing_for_object(unset_pipe)
        unset_router.validate_metadata(method="fit", params={"sample_weight": w})
        # 따라가기: MetadataRouter.route_params
        for unset_call in (lambda: unset_pipe.fit(X, y, sample_weight=w), lambda: unset_router.route_params(caller="fit", params={"sample_weight": w})):
            try:
                unset_call()
            except UnsetMetadataPassedError as e:
                assert "StandardScaler.fit_transform, which is used within Pipeline.fit" in str(e) and isinstance(e, ValueError)
            else:
                raise AssertionError

    nobody_pipe = Pipeline([("scale", clone(scaler)), ("model", Ridge().set_fit_request(sample_weight=False))])
    nobody_router = get_routing_for_object(nobody_pipe)
    # 따라가기: MetadataRouter.validate_metadata
    for nobody_call in (lambda: nobody_pipe.fit(X, y, sample_weight=w), lambda: nobody_router.validate_metadata(method="fit", params={"sample_weight": w})):
        try:
            nobody_call()
        except TypeError as e:
            assert "Pipeline.fit got unexpected argument(s) {'sample_weight'}" in str(e)
        else:
            raise AssertionError

assert not _routing_enabled()
prefixed_pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
prefixed_pipe.fit(X, y, model__sample_weight=w)
routed_off = prefixed_pipe._check_method_params(method="fit", props={"model__sample_weight": w})
assert routed_off["model"]["fit"]["sample_weight"] is w and routed_off["scale"]["fit_transform"] == {}
assert np.allclose(prefixed_pipe.named_steps["model"].coef_, ridge.coef_)
try:
    prefixed_pipe.fit(X, y, sample_weight=w)
except ValueError as e:
    assert "stepname__parameter" in str(e)
else:
    raise AssertionError
try:
    Ridge().set_fit_request(sample_weight=True)
except RuntimeError as e:
    assert "only available when metadata routing is enabled" in str(e)
else:
    raise AssertionError
assert sklearn.get_config()["enable_metadata_routing"] is False
