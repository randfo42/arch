import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core, dispatch, tree_util
from jax._src.interpreters import ad
from jax._src.lax import lax, slicing
from jax._src.numpy import array_methods, indexing
from jax._src.ops import scatter

x = jnp.arange(4.0)
y = x.at[0].set(10.0)
assert np.array_equal(x, [0.0, 1.0, 2.0, 3.0]) and np.array_equal(y, [10.0, 1.0, 2.0, 3.0])
assert y is not x and y.unsafe_buffer_pointer() != x.unsafe_buffer_pointer()

# 따라가기: x.at
helper = x.at
# 따라가기: array_methods._IndexUpdateHelper
assert type(helper) is array_methods._IndexUpdateHelper and helper.array is x
# 따라가기: array_methods._IndexUpdateHelper.__getitem__
ref = array_methods._IndexUpdateHelper.__getitem__(helper, 0)
assert type(ref) is array_methods._IndexUpdateRef and ref.index == 0
# 따라가기: array_methods._IndexUpdateRef.set
y1 = array_methods._IndexUpdateRef.set(ref, 10.0)

# 따라가기: scatter._scatter_update
y2 = scatter._scatter_update(x, 0, 10.0, slicing.scatter, indices_are_sorted=False,
                             unique_indices=False, mode=None, normalize_indices=True)
# 따라가기: indexing.NDIndexer.from_raw_indices
# 따라가기: indexing.NDIndexer.expand_bool_indices
indexer = indexing.NDIndexer.from_raw_indices(0, x.shape).expand_bool_indices()
# 따라가기: tree_util.tree_flatten
dynamic_idx, treedef = tree_util.tree_flatten(indexer)
# 따라가기: scatter._scatter_impl
y3 = scatter._scatter_impl(x, jnp.asarray(10.0), tuple(dynamic_idx), scatter_op=slicing.scatter,
                           treedef=treedef, indices_are_sorted=False, unique_indices=False,
                           mode=None, normalize_indices=True)

# 따라가기: tree_util.tree_unflatten
general_indexer = tree_util.tree_unflatten(treedef, tuple(dynamic_idx))
# 따라가기: indexing.NDIndexer.to_gather
gi = general_indexer.to_gather(core.typeof(x).sharding, normalize_indices=True)
assert tuple(gi.slice_shape) == () and np.array_equal(gi.gather_indices, [0])
assert gi.dnums.collapsed_slice_dims == (0,) and gi.dnums.start_index_map == (0,)
updates = jnp.broadcast_to(jnp.asarray(10.0), tuple(gi.slice_shape))
# 따라가기: slicing.ScatterDimensionNumbers
dnums = slicing.ScatterDimensionNumbers(
    update_window_dims=gi.dnums.offset_dims, inserted_window_dims=gi.dnums.collapsed_slice_dims,
    scatter_dims_to_operand_dims=gi.dnums.start_index_map,
    operand_batching_dims=gi.dnums.operand_batching_dims,
    scatter_indices_batching_dims=gi.dnums.start_indices_batching_dims)
# 따라가기: slicing.scatter
y4 = slicing.scatter(x, gi.gather_indices, updates, dnums, indices_are_sorted=gi.indices_are_sorted,
                     unique_indices=gi.unique_indices, mode=None)

args = (x, gi.gather_indices, updates)
params = dict(update_jaxpr=None, update_consts=(), dimension_numbers=dnums,
              indices_are_sorted=gi.indices_are_sorted, unique_indices=gi.unique_indices,
              mode=slicing.GatherScatterMode.from_any(None), out_sharding=None)
# 따라가기: slicing.scatter_p
# 따라가기: core.Primitive.bind
y5 = slicing.scatter_p.bind(*args, **params)
# 따라가기: core.trace_ctx
eval_trace = core.trace_ctx.trace
assert type(eval_trace) is core.EvalTrace
# 따라가기: core.Primitive.bind_with_trace
y6 = slicing.scatter_p.bind_with_trace(eval_trace, list(args), [core.typeof(a) for a in args], params)
# 따라가기: core.EvalTrace.process_primitive
y6p = core.EvalTrace.process_primitive(eval_trace, slicing.scatter_p, list(args), params)
# 따라가기: core.Primitive.impl
assert slicing.scatter_p.impl.func is dispatch.apply_primitive
y7 = slicing.scatter_p.impl(*args, **params)
# 따라가기: dispatch.apply_primitive
y8 = dispatch.apply_primitive(slicing.scatter_p, *args, **params)
# 따라가기: dispatch.xla_primitive_callable
# 네이티브: jaxlib/strong_lru_cache.cc :: StrongLRUCache
prim_jit = dispatch.xla_primitive_callable(slicing.scatter_p, **params)
assert prim_jit is dispatch.xla_primitive_callable(slicing.scatter_p, **params)
# 네이티브: jaxlib/pjit.cc :: PjitFunction_tp_vectorcall
# 네이티브: jaxlib/pjit.cc :: PjitFunction::Call
y9 = prim_jit(*args)
# 따라가기: lax._convert_element_type
y10 = lax._convert_element_type(y9, x.dtype, False)
for out in (y1, y2, y3, y4, y5, y6, y6p, y7, y8, y9, y10):
    assert np.array_equal(out, y) and out.dtype == y.dtype
assert np.array_equal(x, [0.0, 1.0, 2.0, 3.0])

closed = jax.make_jaxpr(lambda x: x.at[0].set(10.0))(x)
# 따라가기: closed.jaxpr.eqns
assert [e.primitive.name for e in closed.jaxpr.eqns] == ["broadcast_in_dim", "scatter"]
assert closed.jaxpr.eqns[-1].primitive is slicing.scatter_p
# 따라가기: ad.primitive_jvps
assert slicing.scatter_p in ad.primitive_jvps and slicing.scatter_p in ad.primitive_transposes
assert np.array_equal(jax.jit(lambda x: x.at[0].set(10.0))(x), y)
assert np.array_equal(jax.grad(lambda x: x.at[0].set(10.0).sum())(x), [0.0, 1.0, 1.0, 1.0])

# 따라가기: array_methods._unimplemented_setitem
assert type(x).__setitem__ is array_methods._unimplemented_setitem
try:
    x[0] = 10.0
    raise AssertionError
except TypeError as e:
    assert "JAX arrays are immutable" in str(e) and "x.at[idx].set(y)" in str(e)
assert np.array_equal(x, [0.0, 1.0, 2.0, 3.0])
