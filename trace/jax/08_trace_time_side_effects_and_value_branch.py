import jax
import jax.numpy as jnp
from jax._src import api_util, core, pjit
from jax._src import flattree as ft
from jax._src.interpreters import partial_eval as pe
from jax._src.lax.control_flow import conditionals
from jax._src.lax.control_flow.common import _merge_common_consts

SCALE = 2.0
LOG = []

@jax.jit
def scale(x):
    LOG.append(SCALE)
    return x * SCALE

x = jnp.float32(3.0)
first = scale(x)
SCALE = 5.0
# 네이티브: jaxlib/pjit.cc :: PjitFunction::Call
second = scale(x)
assert float(first) == float(second) == 6.0 and LOG == [2.0]
# 따라가기: pjit._infer_params
params, args_flat = pjit._infer_params(scale._fun, scale._jit_info, (x,), {})
baked = params.params["jaxpr"].eqns[0]
assert baked.primitive.name == "mul" and isinstance(baked.invars[1], core.Literal)
assert float(baked.invars[1].val) == 2.0 and LOG == [2.0]
assert scale.trace(x).jaxpr.eqns[0].invars[1].val == 2.0 and LOG == [2.0]
avals = ft.flatten(((x,), {})).map(core.typeof)
ji = scale._jit_info
jit_avals = ft.flatten_static_argnums_argnames_and_return_various_trees((x,), {}, ji.static_argnums, ji.static_argnames)[0].update((core.shaped_abstractify(x),))
dbg = api_util.debug_info("jit", scale._fun, (x,), {}, static_argnums=ji.static_argnums, static_argnames=ji.static_argnames, sourceinfo=ji.fun_sourceinfo, signature=ji.fun_signature)
# 따라가기: pe.trace_to_jaxpr
assert pe.trace_to_jaxpr(scale._fun, jit_avals, dbg)[0] is params.params["jaxpr"] and LOG == [2.0]
# 따라가기: pe.trace_to_jaxpr_nocache
retraced, _ = pe.trace_to_jaxpr_nocache(scale._fun, jit_avals, dbg)
assert float(retraced.eqns[0].invars[1].val) == 5.0 and LOG == [2.0, 5.0]
assert float(scale(jnp.ones(2))[0]) == 5.0 and LOG == [2.0, 5.0, 5.0]
assert float(scale(x)) == 6.0

@jax.jit
def branchy(x):
    if x > 0:
        return x * 2.0
    return -x

try:
    branchy(x)
    raise AssertionError
except jax.errors.TracerBoolConversionError as err:
    assert isinstance(err, jax.errors.ConcretizationTypeError) and isinstance(err, TypeError)

caught = []

def probe(v):
    pred = v > 0
    assert isinstance(pred, core.Tracer) and type(pred.aval) is core.ShapedArray
    try:
        # 따라가기: core.Tracer.__bool__
        core.Tracer.__bool__(pred)
    except jax.errors.TracerBoolConversionError as err:
        caught.append(err)
    # 따라가기: core.is_concrete
    assert core.is_concrete(pred) is False
    # 따라가기: core.check_bool_conversion
    core.check_bool_conversion(pred)
    try:
        core.check_bool_conversion(jnp.stack([pred, pred]))
        raise AssertionError
    except ValueError as err:
        assert "more than one element" in str(err)
    try:
        # 따라가기: core.ShapedArray._bool
        pred.aval._bool(pred)
    except jax.errors.TracerBoolConversionError as err:
        caught.append(err)
    return v

jax.make_jaxpr(probe)(x)
assert len(caught) == 2
# 따라가기: core.concretization_function_error
assert core.ShapedArray._bool.__code__ is core.concretization_function_error(bool).__code__

def true_fn(v):
    return v * 2.0

def false_fn(v):
    return -v

@jax.jit
def selected(x):
    return jax.lax.cond(x > 0, true_fn, false_fn, x)

closed = jax.make_jaxpr(selected)(x)
cond_eqn = closed.jaxpr.eqns[0].params["jaxpr"].eqns[-1]
false_branch, true_branch = cond_eqn.params["branches"]
assert cond_eqn.primitive is conditionals.cond_p and len(cond_eqn.params["branches"]) == 2
assert [e.primitive.name for e in true_branch.eqns] == ["mul"]
assert [e.primitive.name for e in false_branch.eqns] == ["neg"]
assert float(selected(x)) == 6.0 and float(selected(-x)) == 3.0

# 따라가기: conditionals.cond
assert jax.lax.cond is conditionals.cond
# 따라가기: pe.trace_to_jaxpr
true_jaxpr, _ = pe.trace_to_jaxpr(true_fn, avals, api_util.debug_info("cond", true_fn, (x,), {}))
# 따라가기: pe.separate_consts
true_jaxpr, true_consts = pe.separate_consts(true_jaxpr)
false_jaxpr, _ = pe.trace_to_jaxpr(false_fn, avals, api_util.debug_info("cond", false_fn, (x,), {}))
false_jaxpr, false_consts = pe.separate_consts(false_jaxpr)
# 따라가기: _merge_common_consts
(true_jaxpr, false_jaxpr), consts = _merge_common_consts((true_jaxpr, false_jaxpr), (true_consts, false_consts))
assert consts == [] and str(true_jaxpr) == str(true_branch) and str(false_jaxpr) == str(false_branch)
# 따라가기: jax.lax.convert_element_type
index = jax.lax.convert_element_type(x > 0, jnp.int32)
# 따라가기: conditionals.cond_p
(direct,) = conditionals.cond_p.bind(index, x, branches=(false_jaxpr, true_jaxpr))
assert float(direct) == float(selected(x)) == 6.0
