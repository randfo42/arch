import jax
import jax.numpy as jnp
from jax import lax
from jax._src import api, api_util, core, pjit, source_info_util, stages
from jax._src import flattree as ft
from jax._src.interpreters import partial_eval as pe


def f(x):
    return jnp.sin(x) * x


x = jnp.arange(3.0)
jaxpr = jax.make_jaxpr(f)(x)

# 따라가기: jax._src.api.make_jaxpr
make_jaxpr_f = api.make_jaxpr(f)
assert str(make_jaxpr_f(x)) == str(jaxpr)

# 따라가기: jax._src.api.jit
# 네이티브: jaxlib/pjit.cc :: "pjit",
jitted = api.jit(f)
assert type(jitted).trace is pjit.jit_trace
# 따라가기: pjit.jit_trace
traced = pjit.jit_trace(jitted, x)
# 따라가기: stages.Traced
assert isinstance(traced, stages.Traced)
assert str(traced.jaxpr) == str(jaxpr)

# 따라가기: pjit._infer_params
params, args_flat = pjit._infer_params(jitted._fun, jitted._jit_info, (x,), {})
assert params.params["jaxpr"] is traced.jaxpr
assert params.in_avals == (core.typeof(x),)

# 따라가기: api_util.debug_info
dbg = api_util.debug_info("jit", f, (x,), {})
assert jaxpr.jaxpr.debug_info.traced_for == dbg.traced_for == "jit"
in_avals = ft.flatten(((core.typeof(x),), {}))
# 따라가기: pe.trace_to_jaxpr
cached, _ = pe.trace_to_jaxpr(f, in_avals, dbg)
# 따라가기: pe.trace_to_jaxpr_nocache
retraced, out_avals = pe.trace_to_jaxpr_nocache(f, in_avals, dbg)
assert str(cached) == str(retraced) == str(jaxpr)

# 따라가기: core.trace_ctx
assert isinstance(core.trace_ctx.trace, core.EvalTrace)
# 따라가기: pe.DynamicJaxprTrace
outer = pe.DynamicJaxprTrace(dbg, parent_trace=core.trace_ctx.trace)
# 따라가기: pe.DynamicJaxprTrace.new_arg
tracer = outer.new_arg(core.typeof(x), source_info=source_info_util.current())
assert isinstance(tracer, pe.DynamicJaxprTracer) and isinstance(tracer, core.Tracer)
assert tracer.aval == jaxpr.in_avals[0] and tracer._trace is outer

# 따라가기: core.set_current_trace
with core.set_current_trace(outer):
    assert core.trace_ctx.trace is outer
    sin_fun = jnp.sin._fun
    # 따라가기: pjit._infer_params
    sin_params, sin_args = pjit._infer_params(sin_fun, jnp.sin._jit_info, (tracer,), {})
    sin_jaxpr = sin_params.params["jaxpr"]
    assert [e.primitive for e in sin_jaxpr.eqns] == [lax.sin_p]
    sin_dbg = api_util.debug_info("jit", sin_fun, (tracer,), {})
    inner = pe.DynamicJaxprTrace(sin_dbg, parent_trace=core.trace_ctx.trace)
    inner_arg = inner.new_arg(tracer.aval, source_info=source_info_util.current())
    with core.set_current_trace(inner):
        # 따라가기: core.Primitive.bind
        inner_out = lax.sin_p.bind(inner_arg, accuracy=None)
    # 따라가기: pe.custom_staging_rules
    assert lax.sin_p not in pe.custom_staging_rules
    # 따라가기: pe.JaxprStackFrame.tracing_eqns
    assert [e.primitive for e in inner.frame.tracing_eqns] == [lax.sin_p]
    assert outer.frame.tracing_eqns == [] and inner_out._trace is inner

    # 따라가기: core.trace_state_clean
    assert not core.trace_state_clean()
    assert pe.custom_staging_rules[pjit.jit_p] is pjit.pjit_staging_rule
    # 따라가기: api.Inline.JAX_EARLY
    assert sin_params.params["inline"] is api.Inline.JAX_EARLY
    # 따라가기: pjit.jit_p
    (sin_out,) = pjit.jit_p.bind(*sin_args, **sin_params.params)
    assert [e.primitive.name for e in outer.frame.tracing_eqns] == ["sin"]

    mul_jit = jnp.multiply._func
    mul_params, mul_args = pjit._infer_params(mul_jit._fun, mul_jit._jit_info, (sin_out, tracer), {})
    assert [e.primitive for e in mul_params.params["jaxpr"].eqns] == [lax.mul_p]
    src = source_info_util.current()
    # 따라가기: pjit.pjit_staging_rule
    (mul_out,) = pjit.pjit_staging_rule(outer, src, *mul_args, **mul_params.params)
    assert [e.primitive.name for e in outer.frame.tracing_eqns] == ["sin", "mul"]
assert isinstance(mul_out, pe.DynamicJaxprTracer) and mul_out.aval == jaxpr.out_avals[0]

# 따라가기: core.DebugInfo.set_result_paths
out_dbg = dbg.set_result_paths(mul_out)
# 따라가기: pe.JaxprStackFrame.to_jaxpr
handmade, consts = outer.frame.to_jaxpr(outer, [mul_out], out_dbg, source_info_util.current())
assert str(handmade) == str(jaxpr) and consts == []

# 따라가기: core.Jaxpr.eqns
sin_eqn, mul_eqn = jaxpr.eqns
assert sin_eqn.primitive is lax.sin_p and mul_eqn.primitive is lax.mul_p
# 따라가기: core.Jaxpr.invars
assert sin_eqn.invars[0] is jaxpr.invars[0] and mul_eqn.invars[1] is jaxpr.invars[0]
# 따라가기: core.JaxprEqn.outvars
assert mul_eqn.invars[0] is sin_eqn.outvars[0] and jaxpr.outvars[0] is mul_eqn.outvars[0]

(replayed,) = jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, x)
assert jnp.array_equal(replayed, f(x))


def branchy(x):
    return x if x.sum() > 0 else -x


try:
    jax.make_jaxpr(branchy)(x)
    raise AssertionError
# 따라가기: jax.errors.TracerBoolConversionError
except jax.errors.TracerBoolConversionError as e:
    assert isinstance(e, jax.errors.ConcretizationTypeError)
