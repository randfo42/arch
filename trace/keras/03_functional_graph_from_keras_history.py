import os
import traceback

os.environ["KERAS_BACKEND"] = "jax"

import numpy as np
import keras
from keras.src.backend.common.keras_tensor import KerasTensor, any_symbolic_tensors
from keras.src.layers.core.dense import Dense
from keras.src.layers.core.input_layer import InputLayer
from keras.src.layers.layer import Layer
from keras.src.models.functional import Functional
from keras.src.models.model import Model, functional_init_arguments
from keras.src.models.sequential import Sequential
from keras.src.ops.function import Function, map_graph
from keras.src.ops.node import KerasHistory, Node

x = np.random.default_rng(0).random((3, 4)).astype("float32")
inputs = keras.Input((4,))
dense1 = keras.layers.Dense(8, activation="relu")
h = dense1(inputs)
dense2 = keras.layers.Dense(2)
outputs = dense2(h)
model = keras.Model(inputs, outputs)
y = model(x)
seq = keras.Sequential([keras.Input((4,)), keras.layers.Dense(2)])
ys = seq(x)
lazy = keras.Sequential([keras.layers.Dense(2)])
lazy_before = (lazy.built, lazy._functional)
y_lazy = lazy(x)

# 따라가기: keras.src.backend.common.keras_tensor.KerasTensor
# 따라가기: keras.src.ops.node.KerasHistory
assert isinstance(inputs, KerasTensor) and isinstance(inputs._keras_history, KerasHistory)
input_layer, node_index, tensor_index = inputs._keras_history
# 따라가기: keras.src.ops.operation.Operation._inbound_nodes
input_node = input_layer._inbound_nodes[node_index]
assert isinstance(input_layer, InputLayer) and input_node.is_input and input_node.outputs[tensor_index] is inputs

probe = keras.layers.Dense(8, activation="relu")
# 따라가기: keras.src.layers.core.dense.Dense.build
probe.build(inputs.shape)
# 따라가기: keras.src.backend.common.keras_tensor.any_symbolic_tensors
assert any_symbolic_tensors((inputs,))
# 따라가기: keras.src.layers.layer.Layer.symbolic_call
spec = Layer.symbolic_call(probe, inputs)
# 따라가기: keras.src.layers.layer.Layer.compute_output_spec
assert Layer.compute_output_spec(probe, inputs).shape == spec.shape == h.shape and not hasattr(spec, "_keras_history")
# 따라가기: keras.src.ops.node.Node
probe_node = Node(probe, call_args=(inputs,), call_kwargs={}, outputs=spec)
assert spec._keras_history == KerasHistory(probe, 0, 0)
assert probe_node in input_layer._outbound_nodes

chain = []
t = outputs
while True:
    op, ni, ti = t._keras_history
    chain.append(op)
    node = op._inbound_nodes[ni]
    if node.is_input:
        break
    t = node.input_tensors[0]
assert chain == [dense2, dense1, input_layer] and t is inputs

# 따라가기: keras.src.models.model.Model.__new__
assert type(Model.__new__(Model, inputs, outputs)) is Functional
# 따라가기: keras.src.models.model.functional_init_arguments
assert functional_init_arguments((inputs, outputs), {})
assert type(model) is Functional and isinstance(model, Model) and isinstance(model, Function)
# 따라가기: keras.src.ops.function.map_graph
nodes, nodes_by_depth, operations, ops_by_depth = map_graph([inputs], [outputs])
# 따라가기: keras.src.ops.function.Function._nodes_by_depth
assert model._nodes_by_depth == nodes_by_depth
assert {d: [n.operation for n in ns] for d, ns in nodes_by_depth.items()} == {0: [dense2], 1: [dense1], 2: [input_layer]}
# 따라가기: keras.src.ops.function.Function._operations
assert model._operations == operations == [input_layer, dense1, dense2]

stray = keras.Input((4,))
try:
    keras.Model(stray, outputs)
    raise AssertionError
except ValueError as e:
    assert "is not connected to `inputs`" in str(e)
    # 따라가기: keras.src.ops.function.Function._run_through_graph
    assert [f.name for f in traceback.extract_tb(e.__traceback__)[-2:]] == ["__init__", "_run_through_graph"]

# 따라가기: keras.src.models.functional.Functional.call
y1 = Functional.call(model, x)
# 따라가기: keras.src.models.functional.Functional._standardize_inputs
std = model._standardize_inputs(x)
# 따라가기: keras.src.ops.function.Function._run_through_graph
y2 = Function._run_through_graph(model, std)

tensor_dict = {id(inputs): std[0]}
for depth in sorted(model._nodes_by_depth, reverse=True):
    for node in model._nodes_by_depth[depth]:
        if node.is_input:
            continue
        # 따라가기: keras.src.ops.symbolic_arguments.SymbolicArguments.fill_in
        args, kwargs = node.arguments.fill_in(tensor_dict)
        # 따라가기: keras.src.layers.layer.Layer.__call__
        out = Layer.__call__(node.operation, *args, **kwargs)
        tensor_dict[id(node.outputs[0])] = out
y3 = tensor_dict[id(outputs)]
# 따라가기: keras.src.layers.core.dense.Dense.call
y4 = Dense.call(dense2, Dense.call(dense1, std[0]))
for yi in (y1, y2, y3, y4):
    assert np.allclose(np.asarray(y), np.asarray(yi))

# 따라가기: keras.src.models.sequential.Sequential._functional
assert seq.built and type(seq._functional) is Functional
# 따라가기: keras.src.models.sequential.Sequential.built
assert lazy_before == (False, None) and lazy.built and type(lazy._functional) is Functional
assert isinstance(lazy._layers[0], InputLayer) and lazy._layers[0].batch_shape == x.shape
# 따라가기: keras.src.models.sequential.Sequential.call
ys1 = Sequential.call(seq, x)
# 따라가기: keras.src.models.functional.Functional.call
ys2 = Functional.call(seq._functional, x)
assert np.allclose(np.asarray(ys), np.asarray(ys1)) and np.allclose(np.asarray(ys), np.asarray(ys2))
assert np.allclose(np.asarray(y_lazy), np.asarray(Sequential.call(lazy, x)))
