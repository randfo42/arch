import os

os.environ["KERAS_BACKEND"] = "jax"

import jax
import jax.numpy as jnp
import numpy as np

import keras
import keras.src.backend
import keras.src.backend.jax
from keras.src.backend.common.keras_tensor import KerasTensor
from keras.src.backend.common.keras_tensor import any_symbolic_tensors
from keras.src.backend.config import backend
from keras.src.ops import nn as ops_nn
from keras.src.ops import numpy as ops_numpy
from keras.src.ops.node import Node
from keras.src.ops.numpy import Matmul
from keras.src.ops.operation import Operation
from keras.src.ops.operation_utils import compute_matmul_output_shape

a = np.arange(6, dtype="float32").reshape(2, 3) - 2.0
b = np.ones((3, 4), dtype="float32")
out = keras.ops.matmul(a, b)
act = keras.ops.relu(out)

x = keras.Input(shape=(3,))
y = keras.ops.matmul(x, b)

# 따라가기: keras.src.ops.numpy.matmul
assert keras.ops.matmul is ops_numpy.matmul
# 따라가기: keras.src.backend.config.backend
# 따라가기: keras.src.backend.ops
assert keras.src.backend.ops.__name__ == f"keras.src.backend.{backend()}.ops"
assert keras.src.backend.ops is keras.src.backend.jax.ops
# 따라가기: keras.src.backend.Variable
assert keras.src.backend.Variable is keras.src.backend.jax.Variable

# 따라가기: keras.src.backend.common.keras_tensor.any_symbolic_tensors
assert any_symbolic_tensors((a, b)) is False
# 따라가기: keras.src.backend.jax.ops.numpy.matmul
eager1 = keras.src.backend.ops.numpy.matmul(a, b)
# 따라가기: keras.src.backend.jax.ops.core.convert_to_tensor
a_j = keras.src.backend.jax.ops.core.convert_to_tensor(a)
b_j = keras.src.backend.jax.ops.core.convert_to_tensor(b)
# 따라가기: jax.numpy.matmul
eager2 = jnp.matmul(a_j, b_j, preferred_element_type=None)
assert isinstance(out, jax.Array) and type(out) is type(eager2)
assert np.array_equal(out, eager1) and np.array_equal(out, eager2)

# 따라가기: keras.src.ops.nn.relu
assert keras.ops.relu is ops_nn.relu
# 따라가기: keras.src.backend.jax.ops.nn.relu
act1 = keras.src.backend.ops.nn.relu(out)
# 따라가기: jax.nn.relu
act2 = jax.nn.relu(keras.src.backend.jax.ops.core.convert_to_tensor(out))
assert np.array_equal(act, act1) and np.array_equal(act, act2)

assert any_symbolic_tensors((x, b)) is True
# 따라가기: keras.src.ops.numpy.Matmul
# 따라가기: keras.src.ops.operation.Operation.symbolic_call
y2 = Operation.symbolic_call(Matmul(), x, b)
assert isinstance(y2, KerasTensor) and type(y2._keras_history.operation) is Matmul

op = Matmul()
# 따라가기: keras.src.ops.numpy.Matmul.compute_output_spec
spec = Matmul.compute_output_spec(op, x, b)
assert isinstance(spec, KerasTensor) and not hasattr(spec, "_keras_history")
# 따라가기: keras.src.ops.node.Node
node = Node(operation=op, call_args=(x, b), call_kwargs={}, outputs=spec)
assert op._inbound_nodes == [node] and spec._keras_history.operation is op

assert isinstance(y, KerasTensor) and type(y._keras_history.operation) is Matmul
assert y.shape == y2.shape == spec.shape == (None, 4)
assert y.dtype == y2.dtype == spec.dtype == "float32"
assert y._keras_history.operation._inbound_nodes[0].input_tensors[0] is x

try:
    np.asarray(y)
    raise AssertionError
except ValueError as e:
    user_err = str(e)

try:
    # 따라가기: keras.src.backend.common.keras_tensor.KerasTensor.__array__
    KerasTensor.__array__(y)
    raise AssertionError
except ValueError as e:
    assert str(e) == user_err and "cannot convert it to a NumPy array" in user_err

try:
    keras.ops.matmul(x, np.ones((4, 4), dtype="float32"))
    raise AssertionError
except ValueError as e:
    user_err = str(e)

try:
    # 따라가기: keras.src.ops.operation_utils.compute_matmul_output_shape
    compute_matmul_output_shape(x.shape, (4, 4))
    raise AssertionError
except ValueError as e:
    assert str(e) == user_err and "Inner dimensions" in user_err
