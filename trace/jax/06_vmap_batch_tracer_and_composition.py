import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import api, core, pjit, tree_util
from jax._src.interpreters import ad, batching
from jax._src.lax import lax as lax_internal

w = jnp.arange(3.0)

def f(x):
    return jnp.dot(w, jnp.sin(x))

xs = jnp.arange(12.0).reshape(4, 3)
ys = jax.vmap(f)(xs)
expected = np.sin(np.asarray(xs)) @ np.asarray(w)
assert ys.shape == (4,) and np.allclose(ys, expected)

# 따라가기: api._vmap
vf = api._vmap(f)
assert np.allclose(vf(xs), ys)
# 따라가기: tree_util.tree_flatten
# 따라가기: batching.is_vmappable
args_flat, in_tree = tree_util.tree_flatten(((xs,), {}), is_leaf=batching.is_vmappable)
in_axes_flat = [0]
assert len(args_flat) == 1 and args_flat[0] is xs
# 따라가기: api._mapped_axis_size
axis_size = api._mapped_axis_size(f, in_tree, args_flat, in_axes_flat, "vmap")
# 따라가기: api._mapped_axis_spec
assert axis_size == 4 and api._mapped_axis_spec(args_flat, in_axes_flat) is None
# 따라가기: batching.AxisData
axis_data = batching.AxisData(core.no_axis_name, axis_size, None, None)
# 따라가기: batching.batch
out_flat, out_dims = batching.batch(lambda x: [f(x)], axis_data, in_axes_flat, [0])(*args_flat)
assert out_dims == (0,) and np.allclose(out_flat[0], ys)

# 따라가기: core.take_current_trace
with core.take_current_trace() as parent_trace:
    # 따라가기: batching.BatchTrace
    trace = batching.BatchTrace(parent_trace, core.TraceTag(), axis_data)
assert isinstance(parent_trace, core.EvalTrace) and trace.parent_trace is parent_trace
with core.set_current_trace(parent_trace):
    # 따라가기: batching.to_elt
    x_t = batching.to_elt(trace, None, xs, 0)
# 따라가기: batching.BatchTracer
assert isinstance(x_t, batching.BatchTracer) and x_t.val is xs and x_t.batch_dim == 0
assert x_t.aval.shape == (3,)
sin_params = jnp.sin.trace(xs[0])._params
# 따라가기: core.set_current_trace
# 따라가기: core.extend_axis_env_nd
with core.set_current_trace(trace), core.extend_axis_env_nd([(axis_data.name, axis_size)]):
    y_t = f(x_t)
    # 따라가기: core.Primitive.bind
    (s_t,) = pjit.jit_p.bind(x_t, **sin_params)
    # 따라가기: core.Primitive.bind_with_trace
    (s_t2,) = pjit.jit_p.bind_with_trace(trace, (x_t,), (x_t.aval,), sin_params)
    # 따라가기: batching.BatchTrace.process_primitive
    (s_t3,) = trace.process_primitive(pjit.jit_p, (x_t,), sin_params)
assert isinstance(s_t, batching.BatchTracer) and s_t.batch_dim == 0 and s_t.val.shape == (4, 3)
assert s_t2.batch_dim == s_t3.batch_dim == 0 and np.allclose(s_t2.val, s_t.val) and np.allclose(s_t3.val, s_t.val)

# 따라가기: batching.fancy_primitive_batchers
# 따라가기: pjit._pjit_batcher
assert batching.fancy_primitive_batchers[pjit.jit_p] is pjit._pjit_batcher
# 따라가기: batching.batch_jaxpr2
sin_jaxpr_b, sin_axes_out = batching.batch_jaxpr2(sin_params["jaxpr"], axis_data, (0,))
assert [e.primitive for e in sin_jaxpr_b.eqns] == [lax.sin_p] and sin_axes_out == (0,)
assert sin_params["jaxpr"].in_avals[0].shape == (3,) and sin_jaxpr_b.in_avals[0].shape == (4, 3)
sin_rule = batching.fancy_primitive_batchers[lax.sin_p]
# 따라가기: batching.vectorized_batcher
assert sin_rule.func is batching.vectorized_batcher and sin_rule.args == (lax.sin_p,)
s_val, s_dim = sin_rule(axis_data, (xs,), (0,), **sin_jaxpr_b.eqns[0].params)
assert s_dim == 0 and np.allclose(s_val, np.sin(np.asarray(xs)))

dot_eqn = jax.make_jaxpr(f)(xs[0]).eqns[1]
assert dot_eqn.primitive is lax.dot_general_p
dot_rule = batching.fancy_primitive_batchers[lax.dot_general_p]
# 따라가기: lax_internal._dot_batch_rule
assert dot_rule.func is lax_internal._dot_batch_rule
d_val, d_dim = dot_rule(axis_data, (w, s_val), (None, 0), **dot_eqn.params)
assert d_dim == 0 and np.allclose(d_val, ys)

# 따라가기: batching.BatchTrace.to_batch_info
y_val, y_dim = trace.to_batch_info(y_t)
assert isinstance(y_t, batching.BatchTracer) and y_dim == 0 and np.allclose(y_val, ys)
# 따라가기: batching.from_elt
moved, inferred = batching.from_elt(trace, axis_size, None, False, 0, y_t, 0)
# 따라가기: batching.matchaxis
assert moved is y_val and inferred == 0 and batching.matchaxis(axis_data, y_dim, 0, y_val) is y_val

# 따라가기: jax.make_jaxpr
batched = jax.make_jaxpr(jax.vmap(f))(xs)
prims = [e.primitive for e in batched.eqns]
assert prims == [lax.sin_p, lax.dot_general_p] and not {lax.while_p, lax.scan_p} & set(prims)
assert dot_eqn.params["dimension_numbers"] == (((0,), (0,)), ((), ()))
assert batched.eqns[1].params["dimension_numbers"] == (((0,), (1,)), ((), ()))

seen = []

def f_probe(x):
    seen.append(x)
    return f(x)

per_example = jax.vmap(jax.grad(f_probe))(xs)
row_by_row = jnp.stack([jax.grad(f)(x) for x in xs])
assert np.allclose(per_example, row_by_row)
assert np.allclose(per_example, np.cos(np.asarray(xs)) * np.asarray(w))
lin_t = seen[0]
# 따라가기: ad.LinearizeTracer
# 따라가기: ad.LinearizeTrace
assert isinstance(lin_t, ad.LinearizeTracer) and isinstance(lin_t._trace, ad.LinearizeTrace)
assert isinstance(lin_t._trace.parent_trace, batching.BatchTrace)
assert isinstance(lin_t._trace.parent_trace.parent_trace, core.EvalTrace)
assert isinstance(lin_t.primal, batching.BatchTracer) and lin_t.primal.batch_dim == 0
grad_prims = {e.primitive for e in jax.make_jaxpr(jax.vmap(jax.grad(f)))(xs).eqns}
assert lax.cos_p in grad_prims and not {lax.while_p, lax.scan_p} & grad_prims
