import jax
import jax.numpy as jnp
from jax._src import api, flattree, tree, tree_util
from jax._src.lib import pytree

params = {"w": jnp.ones(3), "b": (jnp.zeros(2), [jnp.full(1, 2.0), None])}

def fn(x):
    return x * 2

doubled = jax.tree.map(fn, params)

# 따라가기: tree.map
assert jax.tree.map is tree.map
# 따라가기: tree_util.tree_map
direct = tree_util.tree_map(fn, params)
# 따라가기: tree_util.tree_flatten
leaves, treedef = tree_util.tree_flatten(params)
# 따라가기: tree_util.default_registry
# 네이티브: jaxlib/pytree.cc :: pytree.def("default_registry"
assert tree_util.default_registry is pytree.default_registry()
# 네이티브: jaxlib/pytree.cc :: PyTreeDef::FlattenImpl
leaves_c, treedef_c = tree_util.default_registry.flatten(params)
assert treedef_c == treedef and all(a is b for a, b in zip(leaves, leaves_c))
# 따라가기: treedef.num_leaves
assert treedef.num_leaves == len(leaves) == 3
assert [x.shape for x in leaves] == [(2,), (1,), (3,)]
# 네이티브: jaxlib/pytree.cc :: PyTreeDef::Unflatten
rebuilt = treedef.unflatten(fn(x) for x in leaves)
assert rebuilt["b"][1][1] is None and doubled["b"][1][1] is None
assert jax.tree.structure(rebuilt) == jax.tree.structure(doubled) == jax.tree.structure(direct) == treedef
assert all(bool((a == b).all()) for a, b in zip(jax.tree.leaves(rebuilt), jax.tree.leaves(doubled)))

# 네이티브: jaxlib/pytree.cc :: PyTreeKind::kNone
assert tree_util.default_registry.flatten(None)[1].num_leaves == 0
# 따라가기: tree_util.none_leaf_registry
none_leaves, none_treedef = tree_util.none_leaf_registry.flatten(params)
assert none_treedef.num_leaves == 4 and none_leaves[2] is None

class Box:
    def __init__(self, a, n):
        self.a = a
        self.n = n

def loss(box):
    return jnp.sum(box.a * box.n)

box = Box(jnp.ones(2), 3)
box_leaves, box_treedef = tree_util.tree_flatten(box)
# 따라가기: tree_util.treedef_is_leaf
assert box_leaves == [box] and tree_util.treedef_is_leaf(box_treedef)
try:
    jax.tree.map(fn, box)
    raise AssertionError
except TypeError as err:
    assert "Box" in str(err)
try:
    jax.grad(loss)(box)
    raise AssertionError
except TypeError as err:
    assert "Box" in str(err) and "not a valid JAX type" in str(err)

calls = []

def box_flatten(b):
    calls.append("flatten")
    return (b.a,), b.n

def box_unflatten(n, children):
    calls.append("unflatten")
    return Box(children[0], n)

# 따라가기: tree_util.register_pytree_node
# 네이티브: jaxlib/pytree.cc :: PyTreeRegistry::Register
tree_util.register_pytree_node(Box, box_flatten, box_unflatten)
# 따라가기: tree_util._all_registries
assert all(reg.flatten(box)[1].num_leaves == 1 for reg in tree_util._all_registries)
calls.clear()

mapped = jax.tree.map(fn, box)
assert calls == ["flatten", "unflatten"] and type(mapped) is Box and mapped.n == 3
calls.clear()
# 네이티브: jaxlib/pytree.cc :: PyTreeRegistry::Registration::ToIterable
box_leaves, box_treedef = tree_util.default_registry.flatten(box)
assert calls == ["flatten"] and box_leaves[0] is box.a and box_treedef.node_data() == (Box, 3)
# 네이티브: jaxlib/pytree.cc :: node.custom->from_iterable
mapped_direct = box_treedef.unflatten([fn(box.a)])
assert calls == ["flatten", "unflatten"] and bool((mapped_direct.a == mapped.a).all())

calls.clear()
grads = jax.grad(loss)(box)
assert type(grads) is Box and grads.n == 3 and bool((grads.a == 3.0).all())
assert calls[:2] == ["flatten", "flatten"] and "unflatten" in calls
# 따라가기: api.value_and_grad
value, grads_vg = api.value_and_grad(loss)(box)
assert float(value) == 6.0 and type(grads_vg) is Box
# 따라가기: api.vjp
out, box_vjp = api.vjp(loss, box)
(grads_vjp,) = box_vjp(jnp.ones(()))
assert type(grads_vjp) is Box and bool((grads_vjp.a == grads.a).all())
# 따라가기: flattree.flatten
primals_ft = flattree.flatten((box,))
# 따라가기: tree_util.tracing_registry
assert primals_ft.tree == tree_util.tracing_registry.flatten((box,))[1]
assert len(primals_ft) == 1 and list(primals_ft)[0] is box.a
# 따라가기: primals_ft.unflatten
(box_again,) = primals_ft.unflatten()
assert type(box_again) is Box and box_again.n == 3 and box_again.a is box.a

try:
    tree_util.register_pytree_node(Box, box_flatten, box_unflatten)
    raise AssertionError
except ValueError as err:
    assert "Duplicate custom PyTreeDef type registration" in str(err)
