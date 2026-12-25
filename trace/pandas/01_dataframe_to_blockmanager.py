import numpy as np
import pandas as pd
import pandas.core.common as com
from pandas._libs.internals import BlockPlacement
from pandas.core.indexes.base import Index, ensure_index, maybe_sequence_to_range
from pandas.core.internals import blocks as blocks_mod
from pandas.core.internals import construction, managers

data = {"a": [1, 2], "b": [1.5, 2.5], "c": [3, 4], "s": ["x", "y"]}
df = pd.DataFrame(data)

# 따라가기: pandas.core.internals.construction.dict_to_mgr
mgr_from_dict = construction.dict_to_mgr(data, None, None, dtype=None, copy=True)
# 따라가기: pandas.core.indexes.base.maybe_sequence_to_range
keys = maybe_sequence_to_range(list(data.keys()))
columns = Index(keys)
# 따라가기: pandas.core.common.maybe_iterable_to_list
raw_arrays = [com.maybe_iterable_to_list(data[k]) for k in keys]

# 따라가기: pandas.core.internals.construction.arrays_to_mgr
mgr_from_arrays = construction.arrays_to_mgr(raw_arrays, columns, None, consolidate=True)
# 따라가기: pandas.core.internals.construction._extract_index
index = construction._extract_index(raw_arrays)
# 따라가기: pandas.core.internals.construction._homogenize
arrays, refs = construction._homogenize(raw_arrays, index, None)
assert [type(x).__name__ for x in arrays] == ["ndarray", "ndarray", "ndarray", "ArrowStringArray"]
assert [x.ndim for x in arrays] == [1, 1, 1, 1]
axes = [ensure_index(columns), index]

# 따라가기: pandas.core.internals.managers.create_block_manager_from_column_arrays
mgr_from_columns = managers.create_block_manager_from_column_arrays(arrays, axes, consolidate=True, refs=refs)
# 따라가기: pandas.core.internals.managers._form_blocks
formed = managers._form_blocks(arrays, True, refs)
assert [type(b).__name__ for b in formed] == ["NumpyBlock", "NumpyBlock", "ExtensionBlock"]

int_group = [(0, arrays[0]), (2, arrays[2])]
# 따라가기: pandas.core.internals.blocks.get_block_type
block_type = blocks_mod.get_block_type(arrays[0].dtype)
assert block_type is blocks_mod.NumpyBlock
# 따라가기: pandas.core.internals.managers._stack_arrays
stacked, placement = managers._stack_arrays(int_group, arrays[0].dtype)
assert stacked.shape == (2, 2)
assert list(placement) == [0, 2]
assert stacked.tolist() == [[1, 2], [3, 4]]
# 네이티브: pandas/_libs/internals.pyx :: cdef class BlockPlacement
bp = BlockPlacement(placement)
# 네이티브: pandas/_libs/internals.pyx :: cdef class Block
int_block = block_type(stacked, placement=bp, ndim=2)
assert int_block.mgr_locs.as_array.tolist() == [0, 2]

# 네이티브: pandas/_libs/internals.pyx :: cdef class BlockManager
mgr = managers.BlockManager(formed, axes, verify_integrity=False)
# 따라가기: pandas.core.internals.managers.BlockManager._consolidate_inplace
mgr._consolidate_inplace()
# 따라가기: pandas.core.internals.managers.BlockManager.is_consolidated
assert mgr.is_consolidated()
assert len(mgr.blocks) == 3
assert mgr._blknos is None

# 따라가기: pandas.DataFrame._mgr
real = df._mgr
# 따라가기: pandas.core.internals.managers.BlockManager.blocks
blocks = real.blocks
assert [str(b.dtype) for b in blocks] == ["int64", "float64", "str"]
assert [b.values.shape for b in blocks[:2]] == [(2, 2), (1, 2)]
assert np.array_equal(blocks[0].values, int_block.values)
# 따라가기: pandas.core.internals.blocks.Block.mgr_locs
locs = [b.mgr_locs.as_array.tolist() for b in blocks]
assert locs == [[0, 2], [1], [3]]

# 따라가기: pandas.core.internals.managers.BaseBlockManager.blknos
# 네이티브: pandas/_libs/internals.pyx :: cpdef _rebuild_blknos_and_blklocs
blknos = real.blknos
# 따라가기: pandas.core.internals.managers.BaseBlockManager.blklocs
blklocs = real.blklocs
assert blknos.tolist() == [0, 1, 0, 2]
assert blklocs.tolist() == [0, 0, 1, 0]
col_c = blocks[blknos[2]].values[blklocs[2]]
assert col_c.tolist() == df["c"].tolist()

# 따라가기: pandas.core.internals.managers.BaseBlockManager.axes
assert list(real.axes[0]) == ["a", "b", "c", "s"]
assert list(real.axes[1]) == [0, 1]
assert real.shape == (4, 2)
assert df.shape == (2, 4)

for m in (mgr_from_dict, mgr_from_arrays, mgr_from_columns, mgr):
    assert m.blknos.tolist() == blknos.tolist()
    assert [b.mgr_locs.as_array.tolist() for b in m.blocks] == locs
