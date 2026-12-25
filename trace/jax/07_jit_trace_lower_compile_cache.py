import jax
import jax.numpy as jnp
from jax._src import api_util, compiler, core, pjit, stages, tree_util
from jax._src import flattree as ft
from jax._src.interpreters import mlir, pxla
from jax._src.interpreters import partial_eval as pe
from jax._src.lib import jax_jit

calls = []

def f(x):
    calls.append(x)
    return jnp.sin(x) * 2.0 + 1.0

x = jnp.arange(4.0, dtype=jnp.float32)
jf = jax.jit(f)
y = jf(x)
# 네이티브: jaxlib/pjit.cc :: PjitFunction::Call
# 네이티브: jaxlib/pjit.cc :: ComputeCallSignature
y_again = jf(x)
y_new_values = jf(x + 1.0)
# 네이티브: jaxlib/pjit.cc :: _cache_size
assert len(calls) == 1 and jf._cache_size() == 1
# 따라가기: core.Tracer
assert isinstance(calls[0], core.Tracer) and calls[0].aval == core.ShapedArray((4,), jnp.float32)
assert jnp.allclose(y, y_again) and jnp.allclose(y_new_values, jnp.sin(x + 1.0) * 2.0 + 1.0)
y8, y_int = jf(jnp.arange(8.0, dtype=jnp.float32)), jf(jnp.arange(4, dtype=jnp.int32))
assert len(calls) == 3 and jf._cache_size() == 3
x5 = jnp.ones((5,), jnp.float32)
y5 = jf(x5)
assert len(calls) == 4 and jf._cache_size() == 4
traced = jf.trace(x5)
lowered = traced.lower()
compiled = lowered.compile()
assert isinstance(compiled, stages.Compiled) and jnp.allclose(compiled(x5), y5) and len(calls) == 4

# 따라가기: jf._jit_info
ji = jf._jit_info
# 따라가기: pjit.jit_trace
assert type(jf).trace is pjit.jit_trace and jf._fun is f
# 따라가기: pjit._infer_params
p, args_flat = pjit._infer_params(f, ji, (x5,), {})
jaxpr = p.params["jaxpr"]
assert traced.jaxpr is jaxpr and len(calls) == 4
# 따라가기: pjit.get_ctx_mesh
ctx_mesh = pjit.get_ctx_mesh(ji.use_resource_env)
# 네이티브: jaxlib/jax_jit.cc :: ParseArguments
signature, dynargs = jax_jit.parse_arguments((x5,), (), (), ji.static_argnums, ji.static_argnames, tree_util.tracing_registry)
# 따라가기: pjit._infer_input_type
avals = pjit._infer_input_type(f, None, dynargs)
# 따라가기: core.shaped_abstractify
assert avals == (core.ShapedArray((5,), jnp.float32),) and avals[0] == core.shaped_abstractify(x5)
# 따라가기: pjit._infer_params_cached
# 네이티브: jaxlib/weakref_lru_cache.cc :: WeakrefLRUCache
entry = pjit._infer_params_cached(f, ji, signature, avals, ctx_mesh)
assert entry.pjit_params is p
dbg = api_util.debug_info("jit", f, (x5,), {}, static_argnums=ji.static_argnums, static_argnames=ji.static_argnames, sourceinfo=ji.fun_sourceinfo, signature=ji.fun_signature)
# 따라가기: pjit._trace_for_jit
assert pjit._trace_for_jit(f, ji, ctx_mesh, dbg, avals, (x5,), {}).params["jaxpr"] is jaxpr and len(calls) == 4
args_ft = ft.flatten_static_argnums_argnames_and_return_various_trees((x5,), {}, ji.static_argnums, ji.static_argnames)[0]
avals_ft = args_ft.update(avals)
# 따라가기: pe.trace_to_jaxpr
assert pe.trace_to_jaxpr(f, avals_ft, dbg)[0] is jaxpr and len(calls) == 4
# 따라가기: pe.trace_to_jaxpr_nocache
retraced, _ = pe.trace_to_jaxpr_nocache(f, avals_ft, dbg)
assert retraced is not jaxpr and len(calls) == 5 and calls[-1].aval == avals[0]
# 따라가기: core.Jaxpr.eqns
assert [eqn.primitive.name for eqn in jaxpr.eqns] == ["sin", "mul", "add"] == [e.primitive.name for e in retraced.eqns]
# 따라가기: pjit._run_python_pjit
outs, out_flat, out_tree, _, _, executable, _, const_args = pjit._run_python_pjit(p, args_flat, f, (x5,), {})
assert executable is compiled._executable and jnp.allclose(outs, y5)
params = p.params
# 따라가기: pjit._pjit_call_impl_python
assert pjit._pjit_call_impl_python(*args_flat, **params)[1] is executable
# 따라가기: pjit.convert_to_metaty
arg_types = [pjit.convert_to_metaty(a) for a in args_flat]
# 따라가기: pjit._resolve_and_lower
computation = pjit._resolve_and_lower(arg_types, **params, lowering_platforms=None, lowering_parameters=mlir.LoweringParameters(), pgle_profiler=None)
# 따라가기: pxla.MeshComputation
assert isinstance(computation, pxla.MeshComputation) and computation is lowered._lowering and "stablehlo.sine" in lowered.as_text()
# 따라가기: pjit._finalize_lojax
fin = pjit._finalize_lojax(arg_types, jaxpr, params["in_shardings"], params["out_shardings"], params["in_layouts"], params["out_layouts"], params["donated_invars"], params["keep_unused"])
# 따라가기: pjit._pjit_lower
assert computation is pjit._pjit_lower(
    fin.jaxpr, fin.in_shardings, fin.out_shardings, fin.in_layouts, fin.out_layouts, fin.donated_invars, ctx_mesh,
    params["name"], params["inline"], params["compiler_options_kvs"], all_args_info=fin._all_args_info, kept_var_idx=fin.kept_var_idx,
    inout_aliases=fin.inout_aliases, mut=fin.mut, lowering_platforms=None, lowering_parameters=mlir.LoweringParameters(), pgle_profiler=None)

# 따라가기: pxla.MeshComputation.compile
assert computation.compile() is executable
ca, hlo, devs = computation.compile_args, computation._hlo, computation._device_list
allow_in, allow_out = pxla.get_prop_to_input_output(ca["in_shardings"], ca["out_shardings"], 0)
# 따라가기: pxla._cached_compilation
xla_exe = pxla._cached_compilation(hlo, computation._name, ca["tuple_args"], allow_in, allow_out, tuple(ca["host_callbacks"]), ca["backend"], devs, computation._compiler_options_kvs, None)
assert xla_exe is executable.xla_executable
# 따라가기: pxla.create_compile_options
opts = pxla.create_compile_options(hlo, ca["tuple_args"], allow_in, allow_out, ca["backend"], devs, {})
# 따라가기: compiler.compile_or_get_cached
recompiled = compiler.compile_or_get_cached(ca["backend"], hlo, opts, [], devs)
# 따라가기: compiler.backend_compile_and_load
fresh = compiler.backend_compile_and_load(ca["backend"], hlo, devs, opts, [])
# 네이티브: jaxlib/py_client.cc :: PyClient::CompileAndLoad
raw = ca["backend"].compile_and_load(hlo, executable_devices=devs, compile_options=opts)
assert type(raw) is type(fresh) is type(recompiled) is type(xla_exe) and recompiled is not xla_exe
# 따라가기: pxla.ExecuteReplicated.in_handler
in_bufs = executable.unsafe_call.in_handler(args_flat)
# 네이티브: jaxlib/py_executable.cc :: PyLoadedExecutable::ExecuteSharded
results = executable.xla_executable.execute_sharded(in_bufs)
out_direct = results.consume_with_handlers(executable.unsafe_call.out_handler.handlers)
assert jnp.allclose(out_direct[0], out_flat[0]) and jnp.allclose(out_flat[0], jnp.sin(x5) * 2.0 + 1.0)
# 따라가기: pjit._get_fastpath_data
fast = pjit._get_fastpath_data(executable, out_tree, args_flat, out_flat, jaxpr.effects, None, const_args)
assert isinstance(fast, pxla.MeshExecutableFastpathData) and fast.xla_executable is xla_exe
with jax.no_tracing(True):
    assert jnp.allclose(jf(x5), y5)
    try:
        jf(jnp.ones((6,), jnp.float32))
        raise AssertionError
    except RuntimeError as err:
        assert "no_tracing" in str(err) and len(calls) == 5 and jf._cache_size() == 4
