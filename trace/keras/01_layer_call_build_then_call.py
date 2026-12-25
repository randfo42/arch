import os

os.environ["KERAS_BACKEND"] = "jax"

import numpy as np
import keras
from keras.src.layers.layer import Layer, CallSpec, get_shapes_dict
from keras.src.layers.core.dense import Dense
from keras.src.ops.operation import Operation
from keras.src.backend.jax.ops.core import Variable, convert_to_tensor
from keras.src.ops.numpy import matmul, add
from keras.src.activations.activations import relu
from keras.src.backend.jax.ops import numpy as jax_numpy
from keras.src.backend.jax.ops import nn as jax_nn

x = np.linspace(-1.0, 1.0, 8).reshape(2, 4)
layer = keras.layers.Dense(3, activation="relu")
assert layer.built is False and layer.weights == []
try:
    layer.kernel
    raise AssertionError
except AttributeError as e:
    assert "build the layer" in str(e)
y = layer(x)

assert layer.built is True
assert layer.weights == [layer._kernel, layer.bias]
assert tuple(layer._kernel.shape) == (x.shape[-1], 3)
assert layer.path == layer.name
assert layer._kernel.path == f"{layer.name}/kernel"
assert layer.bias.path == f"{layer.name}/bias"
assert isinstance(layer._kernel, Variable)
assert x.dtype == np.float64 and y.dtype == "float32" and y.shape == (2, 3)

layer2 = keras.layers.Dense(3, activation="relu")
# 따라가기: Layer.__new__
assert layer2.build.__code__.co_qualname == f"{Layer.__new__.__qualname__}.<locals>.build_wrapper"
# 따라가기: Dense.build
assert layer2.build.__wrapped__.__func__ is Dense.build
# 따라가기: Layer.__call__
y0 = Layer.__call__(keras.layers.Dense(3, activation="relu"), x)
assert y0.shape == y.shape and y0.dtype == y.dtype

# 따라가기: keras.src.dtype_policies.dtype_policy.DTypePolicy.convert_input
xt = layer2.dtype_policy.convert_input(x, layer2.autocast, layer2.input_dtype)
assert xt.dtype == "float32"
assert type(xt) is type(convert_to_tensor(x))
# 따라가기: CallSpec
call_spec = CallSpec(layer2._call_signature, layer2._call_context_args, (xt,), {})
# 따라가기: Layer._assert_input_compatibility
layer2._assert_input_compatibility(call_spec.first_arg)
# 따라가기: Layer._maybe_build
Layer._maybe_build(layer2, call_spec)
assert layer2.built is True and tuple(layer2._kernel.shape) == (4, 3)

layer3 = keras.layers.Dense(3, activation="relu")
call_spec3 = CallSpec(layer3._call_signature, layer3._call_context_args, (xt,), {})
# 따라가기: Layer._open_name_scope
with layer3._open_name_scope():
    assert layer3.built is False
    # 따라가기: Layer._build_from_call_spec
    Layer._build_from_call_spec(layer3, call_spec3)
    # 따라가기: get_shapes_dict
    assert get_shapes_dict(call_spec3) == {"inputs_shape": (2, 4)}

assert layer3.built is True
assert layer3.path == layer3.name
assert layer3._kernel.path == f"{layer3.name}/kernel"
# 따라가기: keras.src.backend.jax.ops.core.Variable
assert isinstance(layer3._kernel, Variable) and layer3._kernel.trainable
# 따라가기: layer3._trainable_variables
assert layer3._trainable_variables == [layer3._kernel, layer3.bias]
assert tuple(layer3._kernel.shape) == (4, 3) and tuple(layer3.bias.shape) == (3,)
assert not np.allclose(layer3._kernel.numpy(), layer._kernel.numpy())

kernel_before = layer3._kernel
Layer._maybe_build(layer3, call_spec3)
assert layer3._kernel is kernel_before and layer3.weights == [kernel_before, layer3.bias]
layer3._kernel.assign(layer._kernel.value)
layer3.bias.assign(layer.bias.value)

# 따라가기: Operation.__call__
y_op = Operation.__call__(layer3, xt)
# 따라가기: Dense.call
y_call = Dense.call(layer3, xt)
# 따라가기: Dense.kernel
kernel = layer3.kernel
# 따라가기: matmul
h_ops = matmul(xt, kernel)
# 따라가기: jax_numpy.matmul
h = jax_numpy.matmul(xt, kernel)
assert np.allclose(h, h_ops)
# 따라가기: add
h_ops = add(h, layer3.bias)
# 따라가기: jax_numpy.add
h = jax_numpy.add(h, layer3.bias)
assert np.allclose(h, h_ops)
assert layer3.activation is relu
# 따라가기: relu
out_ops = relu(h)
# 따라가기: jax_nn.relu
out = jax_nn.relu(h)
assert np.allclose(out, out_ops)

assert np.allclose(y, y_op) and np.allclose(y, y_call) and np.allclose(y, out)
y2 = layer3(x)
assert np.allclose(y, y2)
assert layer3.weights[0] is kernel_before
