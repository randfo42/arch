import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np
import tensorflow as tf
import keras
from keras.src.models.model import Model
from keras.src.backend.tensorflow.trainer import Trainer, TFEpochIterator
from keras.src.trainers.trainer import BaseTrainer
from keras.src.callbacks.callback_list import CallbackList

traced_eagerly = []
class StepModel(keras.Model):
    def train_step(self, data):
        traced_eagerly.append(tf.executing_eagerly())
        x, y = data
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(x=x, y=y, y_pred=y_pred)
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply(gradients, self.trainable_variables)
        for m in self.metrics:
            if m.name == "loss":
                m.update_state(loss)
            else:
                m.update_state(y, y_pred)
        return {m.name: m.result() for m in self.metrics}

class NoTrackerModel(keras.Model):
    def train_step(self, data):
        x, y = data
        with tf.GradientTape() as tape:
            loss = self.compute_loss(x=x, y=y, y_pred=self(x, training=True))
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply(grads, self.trainable_variables)
        return {m.name: m.result() for m in self.metrics}

def make(cls, metrics=("mae",), **compile_kwargs):
    keras.utils.set_random_seed(0)
    traced_eagerly.clear()
    model = cls(inp := keras.Input((3,)), keras.layers.Dense(1)(inp))
    model.compile(optimizer="sgd", loss="mse", metrics=metrics and list(metrics), jit_compile=False, **compile_kwargs)
    return model
x = np.arange(24, dtype="float32").reshape(8, 3) / 10
y = x.sum(axis=1, keepdims=True)
model = make(StepModel)
history = model.fit(x, y, epochs=1, batch_size=2, shuffle=False, verbose=0)

# 따라가기: Trainer.fit
assert Trainer in StepModel.__mro__ and Model.fit is Trainer.fit and StepModel.train_step is not Trainer.train_step
assert traced_eagerly == [False, False] and model.run_eagerly is False and model.jit_compile is False
# 따라가기: Trainer._make_function
assert model.train_function.__qualname__ == "Trainer._make_function.<locals>.function"
cells = model.train_function.__code__.co_freevars
# 따라가기: model.train_function
step_fn = model.train_function.__closure__[cells.index("one_step_on_data")].cell_contents.__wrapped__
assert isinstance(step_fn, tf.types.experimental.PolymorphicFunction) and step_fn.experimental_get_tracing_count() == 2

replay = make(StepModel)
# 따라가기: TFEpochIterator
epoch_iterator = TFEpochIterator(x=x, y=y, batch_size=2, shuffle=False, distribute_strategy=replay.distribute_strategy)
# 따라가기: Trainer._maybe_symbolic_build
assert replay.train_function is None and replay._distribute_strategy is None and replay._maybe_symbolic_build(iterator=epoch_iterator) is None
epoch_iterator.reset()
# 따라가기: CallbackList
callbacks = CallbackList(None, add_history=True, add_progbar=False, verbose=0, epochs=1, steps=epoch_iterator.num_batches, model=replay)
# 따라가기: Trainer.make_train_function
replay.make_train_function()
callbacks.on_train_begin()
# 따라가기: BaseTrainer.reset_metrics
BaseTrainer.reset_metrics(replay)
callbacks.on_epoch_begin(0)
# 따라가기: TFEpochIterator.catch_stop_iteration
with epoch_iterator.catch_stop_iteration():
    for begin_step, end_step, iterator in epoch_iterator:
        callbacks.on_train_batch_begin(begin_step)
        # 따라가기: replay.train_function
        logs = replay.train_function(iterator)
        callbacks.on_train_batch_end(end_step, logs)
# 따라가기: BaseTrainer._get_metrics_result_or_logs
epoch_logs = dict(BaseTrainer._get_metrics_result_or_logs(replay, logs))
callbacks.on_epoch_end(0, epoch_logs)
callbacks.on_train_end(logs=epoch_logs)
assert traced_eagerly == [False, False] and (begin_step, end_step) == (3, 3)
assert isinstance(replay.history, keras.callbacks.History) and replay.history.history == history.history
assert all(np.allclose(a, b) for a, b in zip(replay.get_weights(), model.get_weights()))

eager_steps = make(StepModel)
for i in range(0, 8, 2):
    # 따라가기: StepModel.train_step
    step_logs = eager_steps.train_step((tf.constant(x[i:i + 2]), tf.constant(y[i:i + 2])))
assert traced_eagerly == [True] * 4 and np.isclose(step_logs["loss"], history.history["loss"][0])
assert all(np.allclose(a, b) for a, b in zip(eager_steps.get_weights(), model.get_weights()))

default = make(keras.Model)
default_history = default.fit(x, y, epochs=1, batch_size=2, shuffle=False, verbose=0)
# 따라가기: Trainer.train_step
assert default.train_step.__func__ is Trainer.train_step
assert np.allclose(default_history.history["loss"], history.history["loss"])
assert all(np.allclose(a, b) for a, b in zip(default.get_weights(), model.get_weights()))

model.train_function = None
traced_eagerly.clear()
model.fit(x, y, epochs=1, batch_size=2, shuffle=False, verbose=0)
retraced = model.train_function.__closure__[cells.index("one_step_on_data")].cell_contents.__wrapped__
assert retraced is not step_fn and retraced.experimental_get_tracing_count() == 1 and traced_eagerly == [False]

eager = make(StepModel, run_eagerly=True)
eager.fit(x, y, epochs=1, batch_size=2, shuffle=False, verbose=0)
eager_fn = eager.train_function.__closure__[cells.index("one_step_on_data")].cell_contents.__wrapped__
assert not isinstance(eager_fn, tf.types.experimental.PolymorphicFunction) and traced_eagerly == [True] * 4

no_tracker = make(NoTrackerModel, metrics=None)
assert no_tracker.fit(x, y, epochs=1, batch_size=2, shuffle=False, verbose=0).history == {"loss": [0.0]}
try:
    make(NoTrackerModel).fit(x, y, epochs=1, batch_size=2, shuffle=False, verbose=0)
    raise AssertionError
except ValueError as e:
    assert "has not yet been built" in str(e)
