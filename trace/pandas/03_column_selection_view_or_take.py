import numpy as np
import pandas as pd
from pandas._libs import internals as libinternals
from pandas._libs import lib
from pandas.core.array_algos.take import _get_take_nd_function, take_nd
from pandas.core.frame import DataFrame
from pandas.core.generic import NDFrame
from pandas.core.indexes.base import Index
from pandas.core.internals.blocks import Block
from pandas.core.internals.managers import BaseBlockManager, BlockManager

df = pd.DataFrame(np.arange(20.0).reshape(5, 4), columns=list("abcd"))
s = df["a"]
ab = df[["a", "b"]]
ca = df[["c", "a"]]
cab = df[["c", "a", "b"]]

# 따라가기: df._mgr.blocks
blk = df._mgr.blocks[0]
assert len(df._mgr.blocks) == 1 and blk.mgr_locs.as_slice == slice(0, 4, 1)

# 따라가기: DataFrame._get_item
s1 = DataFrame._get_item(df, "a")
# 따라가기: DataFrame._ixs
s2 = DataFrame._ixs(df, 0, axis=1)
# 따라가기: BlockManager.iget
single_mgr = BlockManager.iget(df._mgr, 0)
# 따라가기: Block.iget
col_a = Block.iget(blk, 0)
assert np.shares_memory(col_a, blk.values) and np.shares_memory(s._values, blk.values)
# 따라가기: BlockValuesRefs.has_reference
assert single_mgr._block.refs is blk.refs and blk.refs.has_reference()
assert s.equals(s1) and s.equals(s2)

# 따라가기: Index._get_indexer_strict
keyarr, idx_ab = Index._get_indexer_strict(df.columns, ["a", "b"], "columns")
# 따라가기: NDFrame.take
ab1 = NDFrame.take(df, idx_ab, axis=1)
# 따라가기: BaseBlockManager.take
mgr_ab = BaseBlockManager.take(df._mgr, idx_ab, axis=0)
# 따라가기: BaseBlockManager.reindex_indexer
mgr_ab2 = BaseBlockManager.reindex_indexer(
    df._mgr, df._mgr.axes[0].take(idx_ab), idx_ab, axis=0, allow_dups=True
)
# 따라가기: BaseBlockManager._slice_take_blocks_ax0
blocks_ab = list(BaseBlockManager._slice_take_blocks_ax0(df._mgr, idx_ab, fill_value=None))
# 따라가기: take_nd
blknos_ab = take_nd(df._mgr.blknos, idx_ab, fill_value=-1, allow_fill=True)
blklocs_ab = take_nd(df._mgr.blklocs, idx_ab, fill_value=-1, allow_fill=True)
# 네이티브: pandas/_libs/internals.pyx :: def get_blkno_placements
[(blkno, locs_ab)] = libinternals.get_blkno_placements(blknos_ab, group=True)
taker_ab = blklocs_ab[locs_ab.indexer]
# 네이티브: pandas/_libs/lib.pyx :: def maybe_indices_to_slice
sl_ab = lib.maybe_indices_to_slice(taker_ab, max(len(locs_ab), taker_ab.max() + 1))
assert blkno == 0 and sl_ab == slice(0, 2, 1)
# 따라가기: Block.getitem_block_columns
nb_ab = Block.getitem_block_columns(blk, sl_ab, new_mgr_locs=locs_ab)
assert np.shares_memory(nb_ab.values, blk.values) and nb_ab.refs is blk.refs
assert ab._mgr.blocks[0].refs is blk.refs and np.shares_memory(ab._mgr.blocks[0].values, blk.values)
assert ab._mgr.blocks[0].mgr_locs.as_slice == slice(0, 2, 1)
assert ab.equals(ab1) and ab.equals(df._constructor_from_mgr(mgr_ab, axes=mgr_ab.axes))
assert all(np.array_equal(b.values, nb_ab.values) for b in (*mgr_ab2.blocks, *blocks_ab))

_, idx_ca = Index._get_indexer_strict(df.columns, ["c", "a"], "columns")
blknos_ca = take_nd(df._mgr.blknos, idx_ca, fill_value=-1, allow_fill=True)
blklocs_ca = take_nd(df._mgr.blklocs, idx_ca, fill_value=-1, allow_fill=True)
[(_, locs_ca)] = libinternals.get_blkno_placements(blknos_ca, group=True)
taker_ca = blklocs_ca[locs_ca.indexer]
# 네이티브: pandas/_libs/lib.pyx :: def maybe_indices_to_slice
sl_ca = lib.maybe_indices_to_slice(taker_ca, max(len(locs_ca), taker_ca.max() + 1))
assert sl_ca == slice(2, None, -2)
assert ca._mgr.blocks[0].refs is blk.refs and np.shares_memory(ca._mgr.blocks[0].values, blk.values)
assert not ca._mgr.blocks[0].values.flags.c_contiguous

_, idx_cab = Index._get_indexer_strict(df.columns, ["c", "a", "b"], "columns")
blknos_cab = take_nd(df._mgr.blknos, idx_cab, fill_value=-1, allow_fill=True)
blklocs_cab = take_nd(df._mgr.blklocs, idx_cab, fill_value=-1, allow_fill=True)
[(_, locs_cab)] = libinternals.get_blkno_placements(blknos_cab, group=True)
taker_cab = blklocs_cab[locs_cab.indexer]
# 네이티브: pandas/_libs/lib.pyx :: def maybe_indices_to_slice
not_slice = lib.maybe_indices_to_slice(taker_cab, max(len(locs_cab), taker_cab.max() + 1))
assert isinstance(not_slice, np.ndarray) and not_slice.tolist() == [2, 0, 1]
# 따라가기: Block.take_nd
nb_cab = Block.take_nd(blk, not_slice, axis=0, new_mgr_locs=locs_cab)
# 따라가기: _get_take_nd_function
take_func = _get_take_nd_function(2, blk.dtype, blk.dtype, axis=0)
# 네이티브: pandas/_libs/algos_take_helper.pxi.in :: def take_2d_axis0_{{name}}_{{dest}}
assert take_func.__name__ == "take_2d_axis0_float64_float64"
assert not np.shares_memory(nb_cab.values, blk.values) and nb_cab.refs is not blk.refs
cab_blk = cab._mgr.blocks[0]
assert not np.shares_memory(cab_blk.values, blk.values) and cab_blk.refs is not blk.refs
assert not cab_blk.refs.has_reference() and cab_blk.mgr_locs.as_slice == slice(0, 3, 1)
assert np.array_equal(cab_blk.values, nb_cab.values)
