import numpy as np

a = np.arange(12).reshape(3, 4)
v = a[1:, ::2]
c = a[[0, 2]]
m = a[a > 5]

# 따라가기: np.ndarray.__getitem__
# 네이티브: numpy/_core/src/multiarray/mapping.c :: array_as_mapping
# 네이티브: numpy/_core/src/multiarray/mapping.c :: array_subscript
# 네이티브: numpy/_core/src/multiarray/mapping.c :: prepare_index
# 네이티브: numpy/_core/src/multiarray/mapping.c :: get_view_from_index
v_step = np.ndarray.__getitem__(a, (slice(1, None), slice(None, None, 2)))
# 네이티브: numpy/_core/src/multiarray/mapping.c :: PyArray_MapIterNew
c_step = np.ndarray.__getitem__(a, [0, 2])
# 네이티브: numpy/_core/src/multiarray/mapping.c :: array_boolean_subscript
m_step = np.ndarray.__getitem__(a, a > 5)
assert np.array_equal(v_step, v) and np.array_equal(c_step, c) and np.array_equal(m_step, m)

owner = a.base
# 따라가기: v.base
assert v.base is owner and a.base is owner and owner.flags.owndata
assert c.base is None and c.flags.owndata
assert m.base is None and m.flags.owndata
assert not v.flags.owndata

# 따라가기: v.strides
assert v.strides == (a.strides[0], 2 * a.strides[1])
view_offset = v.__array_interface__["data"][0] - a.__array_interface__["data"][0]
assert view_offset == 1 * a.strides[0] + 0 * a.strides[1]
assert v[0, 0] == a.ravel()[view_offset // a.itemsize]

# 따라가기: numpy._core.multiarray.shares_memory
assert np.shares_memory(v, a) and not np.shares_memory(c, a) and not np.shares_memory(m, a)
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_shares_memory
# 네이티브: numpy/_core/src/common/mem_overlap.c :: solve_may_share_memory
assert np.shares_memory._implementation(v, a) is True
col0, col1 = a[:, 0], a[:, 1]
# 따라가기: numpy._core.multiarray.may_share_memory
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_may_share_memory
assert np.may_share_memory(col0, col1) and not np.shares_memory(col0, col1)

v[0, 0] = -1
assert a[1, 0] == -1
c[0, 0] = -2
assert a[0, 0] == 0

g = np.arange(12).reshape(3, 4)
g[[0, 2]] = 0
h = np.arange(12).reshape(3, 4)
# 따라가기: np.ndarray.__setitem__
# 네이티브: numpy/_core/src/multiarray/mapping.c :: array_assign_subscript
np.ndarray.__setitem__(h, [0, 2], 0)
assert np.array_equal(g, h) and (g[[0, 2]] == 0).all() and (g[1] == [4, 5, 6, 7]).all()
k = np.arange(12).reshape(3, 4)
k[[0, 2]][0] = 99
assert np.array_equal(k, np.arange(12).reshape(3, 4))

# 따라가기: np.ndarray.ravel
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_ravel
# 네이티브: numpy/_core/src/multiarray/shape.c :: PyArray_Ravel
assert a.ravel().base is owner
# 네이티브: numpy/_core/src/multiarray/shape.c :: PyArray_Flatten
assert not v.flags.c_contiguous and v.ravel().base is None
# 따라가기: np.ndarray.flatten
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_flatten
assert a.flatten().base is None and not np.shares_memory(a.flatten(), a)

# 따라가기: np.ndarray.reshape
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_reshape
# 네이티브: numpy/_core/src/multiarray/shape.c :: _reshape_with_copy_arg
# 네이티브: numpy/_core/src/multiarray/shape.c :: _attempt_nocopy_reshape
v_flat = v.reshape(-1)
assert v_flat.base is owner and v_flat.strides == (2 * a.itemsize,)
s = a[:, :3]
s_flat = s.reshape(-1)
assert s_flat.base is not owner and not np.shares_memory(s_flat, a)
try:
    s.reshape(-1, copy=False)
    raise AssertionError
except ValueError as e:
    assert "Unable to avoid creating a copy while reshaping." in str(e)

# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_asarray
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: _array_fromobject_generic
assert np.asarray(a) is a
# 네이티브: numpy/_core/src/multiarray/multiarraymodule.c :: array_array
a_copied = np.array(a)
assert a_copied is not a and a_copied.base is None and not np.shares_memory(a_copied, a)

# 따라가기: np.ndarray.view
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_view
# 네이티브: numpy/_core/src/multiarray/convert.c :: PyArray_View
w = a.view(np.int32)
assert w.shape == (3, 8) and w.strides == (a.strides[0], 4) and w.dtype == np.int32
assert np.shares_memory(w, a) and w.__array_interface__["data"][0] == a.__array_interface__["data"][0]

# 따라가기: np.ndarray.copy
# 네이티브: numpy/_core/src/multiarray/methods.c :: array_copy
# 네이티브: numpy/_core/src/multiarray/convert.c :: PyArray_NewCopy
v_copied = v.copy()
assert v_copied.base is None and v_copied.flags.c_contiguous and v_copied.strides == (2 * a.itemsize, a.itemsize)
assert np.array_equal(v_copied, v) and not np.shares_memory(v_copied, a)
