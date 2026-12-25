import jax
import jax.numpy as jnp
import numpy as np
from jax._src import api, pjit, flattree as ft
from jax._src.interpreters import ad
from jax._src.lax import lax


def loss(w):
    return jnp.sum(jnp.sin(w) * w)


w = jnp.arange(3.0)
g = jax.grad(loss)(w)
t = jnp.ones(3)
y, y_dot = jax.jvp(loss, (w,), (t,))
val, f_vjp = jax.vjp(loss, w)
expected = np.cos(np.arange(3.0)) * np.arange(3.0) + np.sin(np.arange(3.0))
assert np.allclose(g, expected, atol=1e-6)
assert np.allclose(y_dot, jnp.vdot(g, t)) and np.allclose(f_vjp(1.0)[0], g)

# 따라가기: api.grad
g0 = api.grad(loss)(w)
# 따라가기: api.value_and_grad
ans, g1 = api.value_and_grad(loss)(w)
assert jax.grad is api.grad and jax.vjp is api.vjp
# 따라가기: api.vjp
ans2, f_vjp2 = api.vjp(loss, w)
assert type(f_vjp2) is api.VJP and np.allclose(ans2, ans) and np.allclose(g0, g)

# 따라가기: ad.linearize
out_primals, out_zeros, lin_jaxpr, residuals, structured_res = ad.linearize(
    loss, ft.flatten((w,)), is_vjp=True)
assert out_zeros == [False] and np.allclose(out_primals.unflatten(), ans)
# 따라가기: ad.LinearizeTrace.process_primitive
assert "primitive_linearizations" in ad.LinearizeTrace.process_primitive.__code__.co_names
# 따라가기: lin_jaxpr.eqns
node_names = [eqn.params["name"] for eqn in lin_jaxpr.eqns]
assert node_names == ["sin", "multiply", "_reduce_sum"]
# 따라가기: ad.vjp_node
assert all(eqn.primitive is ad.vjp_node(pjit.jit_p) for eqn in lin_jaxpr.eqns)
assert len(residuals) == 3 and len(lin_jaxpr.invars) == 4

# 따라가기: ad.primitive_linearizations
# 따라가기: pjit._pjit_linearize
assert ad.primitive_linearizations[pjit.jit_p] is pjit._pjit_linearize
sin_jaxpr = jnp.sin.trace(w).jaxpr
# 따라가기: ad.linearize_jaxpr
fwd_jaxpr, fwd_out_ty, nzs_out, fwds, tangent_jaxpr = ad.linearize_jaxpr(
    sin_jaxpr, [True], is_vjp=True)
assert [e.primitive for e in fwd_jaxpr.eqns] == [lax.sin_p, lax.cos_p]
assert [e.primitive for e in tangent_jaxpr.eqns] == [lax.mul_p]
assert [e.primitive for e in lin_jaxpr.eqns[0].params["jaxpr"].eqns] == [lax.mul_p]

# 따라가기: lax._sin_lin
assert ad.primitive_linearizations[lax.sin_p] is lax._sin_lin
sin_w, nz, cos_w, _, sin_linearized = lax._sin_lin(True, [True], w, accuracy=None)
assert nz and np.allclose(sin_linearized(cos_w, None, t), jnp.cos(w))

assert lax.mul_p not in ad.primitive_linearizations
# 따라가기: ad.fallback_linearize_rule
mul_out, mul_nz, mul_res, _, mul_linearized = ad.fallback_linearize_rule(
    lax.mul_p, True, [True, True], sin_w, w)
assert np.allclose(mul_out, sin_w * w)
# 따라가기: ad.linearize_from_jvp
assert mul_linearized.__qualname__ == "linearize_from_jvp.<locals>.linearized"
assert np.allclose(mul_res[0], w) and np.allclose(mul_res[1], sin_w)
# 따라가기: ad.primitive_jvps
# 따라가기: ad.standard_jvp
assert ad.primitive_jvps[lax.mul_p].func is ad.standard_jvp

# 따라가기: lax._one_vjp
one = lax._one_vjp(ans)
assert one == 1.0
# 따라가기: ad.ValAccum
w_ct = ad.ValAccum(lin_jaxpr.invars[-1].aval.to_ct_aval())
# 따라가기: ad.backward_pass3
logs = ad.backward_pass3(lin_jaxpr, True, residuals, [w_ct], [one])
g2 = w_ct.freeze()
assert logs == {} and np.allclose(g2, g) and np.allclose(g1, g)

# 따라가기: ad.fancy_transposes
# 따라가기: pjit._pjit_transpose_fancy
assert ad.fancy_transposes[lin_jaxpr.eqns[-1].primitive] is pjit._pjit_transpose_fancy
# 따라가기: ad.get_primitive_transpose
sum_transpose = ad.get_primitive_transpose(lax.reduce_sum_p)
# 따라가기: lax._reduce_sum_transpose_rule
assert sum_transpose.args[0] is lax._reduce_sum_transpose_rule
# 따라가기: ad.UndefinedPrimal
ct_prod, = sum_transpose(one, ad.UndefinedPrimal(jax.typeof(w)), axes=(0,), out_sharding=None)
assert np.allclose(ct_prod, jnp.ones(3))
# 따라가기: ad.fancy_bilinear_transpose
assert ad.fancy_transposes[lax.mul_p].func is ad.fancy_bilinear_transpose
assert np.allclose(ct_prod * cos_w * w + ct_prod * sin_w, g)

# 따라가기: ad.JVPTrace.process_primitive
assert "primitive_jvps" in ad.JVPTrace.process_primitive.__code__.co_names
sin_jvp = ad.primitive_jvps[lax.sin_p]
sin_y, sin_y_dot = sin_jvp((w,), (t,), accuracy=None)
assert np.allclose(sin_y, sin_w) and np.allclose(sin_y_dot, cos_w)

try:
    jax.grad(lambda v: jnp.sin(v) * v)(w)
except TypeError as e:
    assert "Gradient only defined for scalar-output functions" in str(e)
else:
    raise AssertionError
