import os

os.environ["KERAS_BACKEND"] = "torch"
os.environ["KERAS_TORCH_DEVICE"] = "cpu"

import numpy as np
import torch

import keras
from keras.src.backend.torch.layer import TorchLayer
from keras.src.backend.torch.optimizers.torch_sgd import SGD as TorchSGD
from keras.src.backend.torch.trainer import Trainer as TorchTrainer
from keras.src.backend.torch.trainer import TorchEpochIterator
from keras.src.callbacks.history import History
from keras.src.layers.layer import Layer
from keras.src.models.model import Model
from keras.src.trainers.compile_utils import CompileLoss
from keras.src.trainers.data_adapters import data_adapter_utils
from keras.src.trainers.data_adapters.array_data_adapter import ArrayDataAdapter

rng = np.random.default_rng(0)
x = rng.random((4, 3), dtype=np.float32)
y = rng.random((4, 1), dtype=np.float32)


def new_model():
    return keras.Sequential([keras.Input((3,)), keras.layers.Dense(1)])


model = new_model()
initial_weights = model.get_weights()
try:
    model.fit(x, y, batch_size=2, epochs=1, shuffle=False, verbose=0)
    raise AssertionError("fit without compile must fail")
except ValueError as e:
    assert "You must call `compile()`" in str(e)

model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")
history = model.fit(x, y, batch_size=2, epochs=1, shuffle=False, verbose=0)

assert TorchTrainer in Model.__mro__
assert Model.__mro__.index(TorchTrainer) < Model.__mro__.index(Layer)
assert TorchLayer in Model.__mro__ and isinstance(model, torch.nn.Module)
# 따라가기: keras.src.backend.torch.ops.core.Variable.value
assert isinstance(model.layers[0].kernel.value, torch.nn.Parameter)
# 따라가기: keras.src.trainers.trainer.BaseTrainer._compile_loss
assert isinstance(model._compile_loss, CompileLoss)
assert isinstance(model.optimizer, TorchSGD)
# 따라가기: keras.src.backend.torch.trainer.Trainer.train_function
assert model.train_function.__qualname__.startswith("Trainer.make_train_function")
assert isinstance(history, History) and history is model.history


def compiled_copy():
    m = new_model()
    m.set_weights(initial_weights)
    m.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")
    return m


model2 = compiled_copy()
it2 = TorchEpochIterator(x=x, y=y, batch_size=2, shuffle=False, steps_per_execution=1)
assert isinstance(it2.data_adapter, ArrayDataAdapter)
# 따라가기: keras.src.trainers.trainer.BaseTrainer._symbolic_build
model2._symbolic_build(iterator=it2)
it2.reset()
# 따라가기: keras.src.backend.torch.trainer.Trainer.make_train_function
model2.make_train_function()
model2.reset_metrics()
model2.train()
for begin_step, end_step, data in it2:
    assert isinstance(data, list) and len(data) == 1
    # 따라가기: keras.src.backend.torch.trainer.Trainer.train_step
    logs2 = TorchTrainer.train_step(model2, data[0])

model3 = compiled_copy()
it3 = TorchEpochIterator(x=x, y=y, batch_size=2, shuffle=False, steps_per_execution=1)
model3._symbolic_build(iterator=it3)
it3.reset()
model3.reset_metrics()
model3.train()
assert not model3.run_eagerly and not model3.jit_compile
for begin_step, end_step, data in it3:
    # 따라가기: keras.src.trainers.data_adapters.data_adapter_utils.unpack_x_y_sample_weight
    xb, yb, sw = data_adapter_utils.unpack_x_y_sample_weight(data[0])
    # 따라가기: keras.src.layers.layer.Layer.__call__
    y_pred = Layer.__call__(model3, xb, training=True)
    # 따라가기: torch.nn.Module.zero_grad
    torch.nn.Module.zero_grad(model3)
    # 따라가기: keras.src.trainers.trainer.BaseTrainer._compute_loss
    loss = model3._compute_loss(x=xb, y=yb, y_pred=y_pred, sample_weight=sw, training=True)
    # 따라가기: keras.src.metrics.reduction_metrics.Mean.update_state
    model3._loss_tracker.update_state(loss.detach(), sample_weight=xb.shape[0])
    # 따라가기: keras.src.optimizers.base_optimizer.BaseOptimizer.scale_loss
    loss = model3.optimizer.scale_loss(loss)
    trainable_weights = model3.trainable_weights[:]
    # 따라가기: torch.Tensor.backward
    loss.backward()
    gradients = [v.value.grad for v in trainable_weights]
    assert all(isinstance(g, torch.Tensor) for g in gradients)
    with torch.no_grad():
        # 따라가기: keras.src.optimizers.base_optimizer.BaseOptimizer.apply
        model3.optimizer.apply(gradients, trainable_weights)
    # 따라가기: keras.src.trainers.trainer.BaseTrainer.compute_metrics
    logs3 = model3.compute_metrics(xb, yb, y_pred, sample_weight=sw)

fit_loss = history.history["loss"][0]
assert np.isclose(float(logs2["loss"]), fit_loss) and np.isclose(float(logs3["loss"]), fit_loss)
for w_fit, w2, w3 in zip(model.get_weights(), model2.get_weights(), model3.get_weights()):
    assert np.array_equal(w_fit, w2) and np.array_equal(w_fit, w3)
assert not np.array_equal(initial_weights[0], model.get_weights()[0])
assert model.optimizer.iterations.numpy() == model3.optimizer.iterations.numpy() == 2
