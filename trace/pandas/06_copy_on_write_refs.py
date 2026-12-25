import warnings

import numpy as np
import pandas as pd
from pandas._libs.internals import BlockValuesRefs
from pandas.errors import ChainedAssignmentError


def make():
    return pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})


df = make()
view = df["a"]
view.iloc[0] = 99
assert df.loc[0, "a"] == 1
assert view.iloc[0] == 99

df_share = make()
# 따라가기: pandas.DataFrame._mgr
parent_mgr = df_share._mgr
parent_blk = parent_mgr.blocks[0]
# 따라가기: pandas.core.internals.blocks.Block.refs
refs = parent_blk.refs
assert isinstance(refs, BlockValuesRefs)
# 네이티브: pandas/_libs/internals.pyx :: def has_reference
assert not refs.has_reference()
# 따라가기: pandas.core.internals.managers.BlockManager.iget
# 네이티브: pandas/_libs/internals.pyx :: cpdef add_reference
child_mgr = parent_mgr.iget(0)
child_blk = child_mgr.blocks[0]
assert child_blk.refs is refs
# 네이티브: pandas/_libs/internals.pyx :: public list referenced_blocks
assert [r() for r in refs.referenced_blocks] == [parent_blk, child_blk]
assert refs.has_reference()
assert np.shares_memory(child_blk.values, parent_blk.values)
view_share = df_share["a"]
assert view_share._mgr.blocks[0].refs is refs
assert np.shares_memory(view_share._mgr.blocks[0].values, parent_blk.values)

df_idx = make()
view_idx = df_idx["a"]
# 따라가기: pandas.core.indexing._iLocIndexer._setitem_with_indexer
view_idx.iloc._setitem_with_indexer(0, 99, "iloc")
assert df_idx.loc[0, "a"] == 1
assert view_idx.tolist() == view.tolist()

df_mgr = make()
view_mgr = df_mgr["a"]
smgr = view_mgr._mgr
# 따라가기: pandas.core.internals.managers.SingleBlockManager._has_no_reference
assert not smgr._has_no_reference(0)
# 따라가기: pandas.core.internals.managers.BaseBlockManager.setitem
new_smgr = smgr.setitem(0, 99)
assert new_smgr is not smgr
assert new_smgr.blocks[0].values.tolist() == view.tolist()
assert not np.shares_memory(new_smgr.blocks[0].values, df_mgr._mgr.blocks[0].values)
assert df_mgr.loc[0, "a"] == 1

df_copy = make()
view_copy = df_copy["a"]
shared_refs = view_copy._mgr.blocks[0].refs
# 따라가기: pandas.core.internals.managers.BaseBlockManager.copy
# 따라가기: pandas.core.internals.blocks.Block.copy
copied = view_copy._mgr.copy(deep=True)
assert copied.blocks[0].refs is not shared_refs
assert copied._has_no_reference(0)
assert not np.shares_memory(copied.blocks[0].values, df_copy._mgr.blocks[0].values)
# 따라가기: pandas.core.internals.managers.BaseBlockManager.apply
written = copied.apply("setitem", indexer=0, value=99)
assert written.blocks[0].values.tolist() == view.tolist()
assert df_copy.loc[0, "a"] == 1

solo = pd.Series([1, 2, 3])
before = solo._mgr.blocks[0].values
assert solo._mgr._has_no_reference(0)
solo.iloc[0] = 99
assert np.shares_memory(solo._mgr.blocks[0].values, before)
assert before[0] == 99

assert issubclass(ChainedAssignmentError, Warning)
df_chain = make()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    df_chain["a"][0] = 1000
assert [w.category for w in caught] == [ChainedAssignmentError]
assert df_chain.loc[0, "a"] == 1
df_inplace = make()
tmp = df_inplace["a"]
# 따라가기: pandas.core.internals.managers.SingleBlockManager.setitem_inplace
tmp._mgr.setitem_inplace(0, 1000)
assert tmp.iloc[0] == 1000
assert df_inplace.loc[0, "a"] == 1

df_one = make()
# 따라가기: pandas.DataFrame.to_numpy
arr_one = df_one.to_numpy()
assert not arr_one.flags.writeable
raised = False
try:
    arr_one[0, 0] = 5
except ValueError:
    raised = True
assert raised
assert df_one.loc[0, "a"] == 1
ser_arr = df_one["a"].to_numpy()
assert not ser_arr.flags.writeable
df_two = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
assert len(df_two._mgr.blocks) == 2
arr_two = df_two.to_numpy()
assert arr_two.flags.writeable
arr_two[0, 0] = 5
assert df_two.loc[0, "a"] == 1
