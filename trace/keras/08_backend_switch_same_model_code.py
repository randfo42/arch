import os

os.environ["KERAS_BACKEND"] = "jax"
os.environ["KERAS_TORCH_DEVICE"] = "cpu"

import sys
import warnings
import numpy as np
import keras

rng = np.random.default_rng(0)
x = rng.standard_normal((4, 3)).astype("float32")
b = rng.standard_normal((3, 2)).astype("float32")
weights = [rng.standard_normal(s).astype("float32") for s in [(3,), (3, 2), (2,)]]

def build_and_run(keras, weights, x):
    class Gate(keras.layers.Layer):
        def build(self, input_shape):
            self.w = self.add_weight(shape=(input_shape[-1],), initializer="ones")

        def call(self, x):
            return keras.ops.tanh(keras.ops.matmul(x, keras.ops.diag(self.w)))

    inputs = keras.Input(shape=(3,))
    model = keras.Model(inputs, keras.layers.Dense(2)(Gate()(inputs)))
    model.set_weights(weights)
    return model, model(x)

model, y = build_and_run(keras, weights, x)
product = keras.ops.matmul(x, b)
json_backends = []

def check_ops(keras, name, backend_variable, backend_numpy, product):
    from keras.src import backend
    from keras.src.backend import config
    from keras.src.backend.common.variables import Variable as KerasVariable
    from keras.src.ops import numpy as keras_numpy
    json_backends.append(config._config.get("backend"))
    # 따라가기: keras.src.backend.config._BACKEND
    assert config._BACKEND == os.environ["KERAS_BACKEND"] == name
    # 따라가기: keras.src.backend.config.backend
    assert config.backend() == keras.backend.backend() == name
    # 따라가기: keras.src.backend.Variable
    assert backend.Variable is backend_variable is keras.Variable and issubclass(backend_variable, KerasVariable)
    assert backend_variable.__module__ == "keras.src.backend"
    # 따라가기: keras.src.ops.numpy.matmul
    assert keras.ops.matmul is keras_numpy.matmul and np.allclose(keras_numpy.matmul(x, b), product)
    # 따라가기: keras.src.backend.ops.numpy.matmul
    assert backend.ops.numpy is backend_numpy and np.allclose(backend.ops.numpy.matmul(x, b), product)

def check_model(keras, name, backend_layer, backend_trainer, model, y, tensor_type):
    from keras.src.layers.layer import BackendLayer
    from keras.src.models.model import Trainer
    # 따라가기: keras.src.layers.layer.BackendLayer
    assert BackendLayer is backend_layer and keras.layers.Layer.__mro__[1] is backend_layer
    assert backend_layer.__module__ == f"keras.src.backend.{name}.layer"
    # 따라가기: keras.src.models.model.Trainer
    assert Trainer is backend_trainer and keras.Model.__mro__[1] is backend_trainer
    assert backend_trainer.__module__ == f"keras.src.backend.{name}.trainer"
    assert all(type(v) is keras.Variable for v in model.weights) and isinstance(y, tensor_type)
    return keras.ops.convert_to_numpy(y)

import jax
import keras.src.backend.jax.ops.numpy as jax_numpy
from keras.src.backend.jax.layer import JaxLayer
from keras.src.backend.jax.ops.core import Variable as JaxVariable
from keras.src.backend.jax.trainer import Trainer as JaxTrainer

check_ops(keras, "jax", JaxVariable, jax_numpy, product)
# 따라가기: keras.src.backend.jax.ops.numpy.matmul
assert isinstance(jax_numpy.matmul(x, b), jax.Array) and np.allclose(jax_numpy.matmul(x, b), product)
y_jax = check_model(keras, "jax", JaxLayer, JaxTrainer, model, y, jax.Array)

jax_keras = keras
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    # 따라가기: keras.src.utils.backend_utils.set_backend
    keras.config.set_backend("torch")
import keras
model, y = build_and_run(keras, weights, x)
product = keras.ops.matmul(x, b)
assert any("set_backend` is dangerous" in str(w.message) for w in caught)
assert sys.modules["keras"] is keras is not jax_keras and jax_keras.backend.backend() == "jax"

import torch
import keras.src.backend.torch.ops.numpy as torch_numpy
from keras.src.backend.torch.layer import TorchLayer
from keras.src.backend.torch.ops.core import Variable as TorchVariable
from keras.src.backend.torch.trainer import Trainer as TorchTrainer

check_ops(keras, "torch", TorchVariable, torch_numpy, product)
# 따라가기: keras.src.backend.torch.ops.numpy.matmul
assert isinstance(torch_numpy.matmul(x, b), torch.Tensor) and np.allclose(torch_numpy.matmul(x, b), product)
y_torch = check_model(keras, "torch", TorchLayer, TorchTrainer, model, y, torch.Tensor)
assert issubclass(TorchLayer, torch.nn.Module)

with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    # 따라가기: keras.src.utils.backend_utils.set_backend
    keras.config.set_backend("tensorflow")
import keras
model, y = build_and_run(keras, weights, x)
product = keras.ops.matmul(x, b)

import tensorflow as tf
import keras.src.backend.tensorflow.ops.numpy as tf_numpy
from keras.src.backend.tensorflow.layer import TFLayer
from keras.src.backend.tensorflow.ops.core import Variable as TFVariable
from keras.src.backend.tensorflow.trainer import Trainer as TFTrainer

check_ops(keras, "tensorflow", TFVariable, tf_numpy, product)
# 따라가기: keras.src.backend.tensorflow.ops.numpy.matmul
assert isinstance(tf_numpy.matmul(x, b), tf.Tensor) and np.allclose(tf_numpy.matmul(x, b), product)
y_tf = check_model(keras, "tensorflow", TFLayer, TFTrainer, model, y, tf.Tensor)
assert issubclass(TFLayer, tf.__internal__.tracking.AutoTrackable)

assert len(set(json_backends)) == 1
assert y_jax.shape == y_torch.shape == y_tf.shape == (4, 2)
assert np.allclose(y_jax, y_torch, atol=1e-6) and np.allclose(y_jax, y_tf, atol=1e-6)
