import inspect
import os

os.environ["KERAS_BACKEND"] = "jax"

import jax
import numpy as np

import keras
from keras.src.backend.jax.trainer import JAXEpochIterator, Trainer
from keras.src.trainers.data_adapters import data_adapter_utils

x = np.arange(8, dtype="float32").reshape(4, 2) / 8.0
y = np.array([[1.0], [0.0], [2.0], [1.0]], dtype="float32")


def make_model():
    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")
    return model


model = make_model()
history = model.fit(x, y, batch_size=2, epochs=1, shuffle=False, verbose=0)

model2 = make_model()
init_weights = [np.array(w) for w in model2.get_weights()]
assert Trainer in type(model2).__mro__
assert Trainer.__module__ == "keras.src.backend.jax.trainer"

# 따라가기: keras.src.backend.jax.trainer.Trainer.fit
assert type(model2).fit is Trainer.fit
# 따라가기: keras.src.backend.jax.trainer.Trainer._maybe_symbolic_build
Trainer._maybe_symbolic_build(model2, iterator=JAXEpochIterator(x=x, y=y, batch_size=2, shuffle=False))
# 따라가기: keras.src.optimizers.base_optimizer.BaseOptimizer.built
assert model2.optimizer.built and len(model2.optimizer.variables) == 2

# 따라가기: keras.src.backend.jax.trainer.Trainer.make_train_function
Trainer.make_train_function(model2)
# 따라가기: keras.src.trainers.trainer.BaseTrainer.jit_compile
assert model2.jit_compile
# 따라가기: keras.src.backend.jax.trainer.Trainer.train_function
jitted_step = inspect.getclosurevars(model2.train_function).nonlocals["step_function"]
assert hasattr(jitted_step, "lower")

# 따라가기: keras.src.trainers.trainer.BaseTrainer.reset_metrics
model2.reset_metrics()
# 따라가기: keras.src.backend.jax.trainer.Trainer._get_jax_state
state = Trainer._get_jax_state(
    model2,
    trainable_variables=True,
    non_trainable_variables=True,
    optimizer_variables=True,
    metrics_variables=True,
    purge_model_variables=True,
)
trainable_variables, non_trainable_variables, optimizer_variables, metrics_variables = state
assert all(isinstance(v, jax.Array) for v in trainable_variables)
assert len(metrics_variables) == len(model2.metrics_variables) == 2
all_vars = model2.variables + model2.optimizer.variables + model2.metrics_variables
# 따라가기: keras.src.backend.common.variables.Variable._value
assert all(v._value is None for v in all_vars)

data = (x[:2], y[:2])
# 따라가기: keras.src.trainers.data_adapters.data_adapter_utils.unpack_x_y_sample_weight
xb, yb, sw = data_adapter_utils.unpack_x_y_sample_weight(data)
# 따라가기: jax.value_and_grad
grad_fn = jax.value_and_grad(model2.compute_loss_and_updates, has_aux=True)
(loss, aux), grads = grad_fn(
    trainable_variables, non_trainable_variables, metrics_variables,
    xb, yb, sw, training=True, optimizer_variables=optimizer_variables,
)
# 따라가기: keras.src.backend.jax.trainer.Trainer.compute_loss_and_updates
loss1, aux1 = Trainer.compute_loss_and_updates(
    model2, trainable_variables, non_trainable_variables, metrics_variables,
    xb, yb, sw, training=True, optimizer_variables=optimizer_variables,
)
# 따라가기: keras.src.layers.layer.Layer.stateless_call
y_pred0, _, losses0 = model2.stateless_call(
    trainable_variables, non_trainable_variables, xb, return_losses=True, training=True
)
assert losses0 == [] and model2._call_has_training_arg
# 따라가기: keras.src.trainers.trainer.BaseTrainer.stateless_compute_loss
loss0, _ = model2.stateless_compute_loss(
    trainable_variables, non_trainable_variables, metrics_variables,
    x=xb, y=yb, y_pred=y_pred0, sample_weight=sw, training=True,
)
unscaled_loss, y_pred1, non_trainable_variables, metrics_variables = aux
assert np.allclose(loss, loss1) and np.allclose(loss, loss0)
assert np.allclose(y_pred1, y_pred0) and np.allclose(aux1[1], y_pred0)
# 따라가기: keras.src.optimizers.base_optimizer.BaseOptimizer.stateless_apply
trainable_variables, optimizer_variables = model2.optimizer.stateless_apply(
    optimizer_variables, grads, trainable_variables
)
# 따라가기: keras.src.backend.jax.trainer.Trainer._update_metrics_variables
logs, metrics_variables = model2._update_metrics_variables(
    metrics_variables, unscaled_loss, xb, yb, y_pred1, sw
)
state = (trainable_variables, non_trainable_variables, optimizer_variables, metrics_variables)

# 따라가기: keras.src.backend.jax.trainer.Trainer.train_step
logs, state = Trainer.train_step(model2, state, (x[2:], y[2:]))
assert int(state[2][0]) == 2
assert all(v._value is None for v in all_vars)
assert not np.allclose(state[0][0], init_weights[0])

model2._jax_state = dict(
    zip(["trainable_variables", "non_trainable_variables", "optimizer_variables", "metrics_variables"], state)
)
model2._jax_state_synced = False
# 따라가기: keras.src.backend.jax.trainer.Trainer.state_sync
Trainer.state_sync(model2)
assert model2._jax_state_synced and int(model2.optimizer.iterations.value) == 2
assert all(v._value is not None for v in all_vars)
for w2, w1 in zip(model2.get_weights(), model.get_weights()):
    assert np.allclose(w2, w1, atol=1e-6)
# 따라가기: keras.src.trainers.trainer.BaseTrainer._loss_tracker
assert np.allclose(float(model2._loss_tracker.result()), history.history["loss"][0], atol=1e-6)
assert np.allclose(float(logs["loss"]), history.history["loss"][0], atol=1e-6)
