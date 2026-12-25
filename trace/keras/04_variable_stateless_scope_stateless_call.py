import os

os.environ["KERAS_BACKEND"] = "jax"

import jax
import jax.numpy as jnp
import numpy as np
import keras
from keras.src.layers.layer import CallSpec
from keras.src.layers.layer import Layer
from keras.src.ops.operation import Operation
from keras.src.layers.core.dense import Dense
from keras.src.layers.normalization.batch_normalization import BatchNormalization
from keras.src.backend.common import global_state
from keras.src.backend.common.variables import Variable
from keras.src.backend.common.stateless_scope import StatelessScope
from keras.src.backend.common.stateless_scope import get_stateless_scope
from keras.src.backend.common.stateless_scope import in_stateless_scope

keras.utils.set_random_seed(0)
model = keras.Sequential([keras.Input((3,)), keras.layers.Dense(4), keras.layers.BatchNormalization()])
dense, bn = model.layers
x = np.random.RandomState(0).randn(8, 3).astype("float32")
trainable_variables = [v.value for v in model.trainable_variables]
non_trainable_variables = [v.value for v in model.non_trainable_variables]

outputs, non_trainable = model.stateless_call(trainable_variables, non_trainable_variables, x, training=True)

assert np.all(np.asarray(bn.moving_mean._value) == 0)
assert not np.allclose(non_trainable[0], 0)

mapping = list(zip(model.trainable_variables, trainable_variables))
mapping += list(zip(model.non_trainable_variables, non_trainable_variables))
kwargs = {"training": True}
# 따라가기: CallSpec
call_spec = CallSpec(model._call_signature, model._call_context_args, (x,), kwargs)
# 따라가기: Layer._get_call_context
call_context = Layer._get_call_context(model)
# 따라가기: Layer._resolve_and_populate_arg
Layer._resolve_and_populate_arg(model, "training", call_spec, call_context, kwargs)
assert call_context.training is True and kwargs == {"training": True}
# 따라가기: StatelessScope
scope = StatelessScope(state_mapping=mapping, collect_losses=False)
assert set(scope.state_mapping) == {id(v) for v in model.variables}
assert not in_stateless_scope()
# 따라가기: StatelessScope.__enter__
StatelessScope.__enter__(scope)
# 따라가기: global_state.get_global_attribute
assert global_state.get_global_attribute("stateless_scope") is scope
# 따라가기: in_stateless_scope
# 따라가기: get_stateless_scope
assert in_stateless_scope() and get_stateless_scope() is scope
# 따라가기: Operation._dispatch_call
outputs2 = Operation._dispatch_call(model, x, **kwargs)
# 따라가기: Variable.value
kernel_seen = Variable.value.fget(dense.kernel)
# 따라가기: StatelessScope.get_current_value
assert kernel_seen is scope.get_current_value(dense.kernel)
assert scope.get_current_value(bn.moving_mean) is not non_trainable_variables[0]
# 따라가기: StatelessScope.__exit__
StatelessScope.__exit__(scope, None, None, None)
assert not in_stateless_scope()
# 따라가기: Layer._maybe_reset_call_context
Layer._maybe_reset_call_context(model)
assert global_state.get_global_attribute("current_call_ctx") is None
non_trainable2 = [scope.get_current_value(v) for v in model.non_trainable_variables]
assert np.allclose(outputs2, outputs)
assert all(np.allclose(a, b) for a, b in zip(non_trainable2, non_trainable))
assert np.all(np.asarray(bn.moving_mean._value) == 0)

with StatelessScope(state_mapping=mapping) as scope3:
    # 따라가기: Dense.call
    h = Dense.call(dense, x)
    # 따라가기: BatchNormalization.call
    y = BatchNormalization.call(bn, h, training=True)
assert np.allclose(y, outputs)
assert np.allclose(scope3.get_current_value(bn.moving_variance), non_trainable[1])

with StatelessScope() as scope4:
    # 따라가기: Variable.assign
    assigned = Variable.assign(bn.moving_mean, jnp.ones(4))
    assert np.allclose(bn.moving_mean.value, 1)
    # 따라가기: StatelessScope.state_mapping
    assert scope4.state_mapping[id(bn.moving_mean)] is assigned
assert scope4.get_current_value(bn.moving_mean) is assigned
assert np.all(np.asarray(bn.moving_mean._value) == 0)

doubled = [t * 2 for t in trainable_variables]
outputs_doubled, _ = model.stateless_call(doubled, non_trainable_variables, x, training=True)
kernel2, bias2, gamma2, beta2 = (np.asarray(t) for t in doubled)
h2 = x @ kernel2 + bias2
expected = (h2 - h2.mean(0)) / np.sqrt(h2.var(0) + bn.epsilon) * gamma2 + beta2
assert np.allclose(outputs_doubled, expected, atol=1e-4)
assert not np.allclose(outputs_doubled, outputs)


target = np.random.RandomState(1).randn(8, 4).astype("float32")


def loss_fn(tv, ntv):
    out, new_ntv = model.stateless_call(tv, ntv, x, training=True)
    return jnp.mean((out - target) ** 2), new_ntv


grads, jit_non_trainable = jax.jit(jax.grad(loss_fn, has_aux=True))(trainable_variables, non_trainable_variables)
assert [g.shape for g in grads] == [v.shape for v in model.trainable_variables]
assert all(np.abs(np.asarray(grads[i])).sum() > 1e-3 for i in (0, 2, 3))
assert np.allclose(grads[1], 0, atol=1e-5)
assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(jit_non_trainable, non_trainable))
assert np.all(np.asarray(bn.moving_mean._value) == 0)

try:
    model.stateless_call(trainable_variables[:-1], non_trainable_variables, x)
    raise AssertionError
except ValueError as e:
    assert "trainable_variables" in str(e) and "corresponding 1:1" in str(e)
