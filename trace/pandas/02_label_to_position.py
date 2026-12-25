import numpy as np
import pandas as pd
from pandas._libs import hashtable as libhashtable
from pandas._libs import index as libindex
from pandas.core.array_algos.take import take_nd
from pandas.core.indexing import _LocIndexer

data = {"v": [1.5, 2.5, 3.5], "w": [1, 2, 3]}
df = pd.DataFrame(data, index=[10, 20, 30])
value = df.loc[20, "v"]
rows = df.loc[[30, 10]]

fresh = pd.DataFrame(data, index=[10, 20, 30])
assert "_engine" not in fresh.index._cache

# 따라가기: IndexingMixin.loc
loc = fresh.loc
assert type(loc) is _LocIndexer
# 따라가기: _LocIndexer._is_scalar_access
assert loc._is_scalar_access((20, "v"))
# 따라가기: Index._engine
engine = fresh.index._engine
assert type(engine) is libindex.Int64Engine
assert engine.is_monotonic_increasing and engine.is_unique
assert not engine.over_size_threshold
# 따라가기: IndexEngine.is_mapping_populated
assert not engine.is_mapping_populated and engine.mapping is None

# 따라가기: DataFrame._get_value
assert fresh._get_value(20, "v") == value
assert isinstance(engine.mapping, libhashtable.Int64HashTable)
# 따라가기: DataFrame._get_item
series = fresh._get_item("v")
# 따라가기: Index.get_loc
row = fresh.index.get_loc(20)
# 따라가기: Index._maybe_cast_indexer
casted = fresh.index._maybe_cast_indexer(20)
# 네이티브: pandas/_libs/index.pyx :: cpdef get_loc(self, object val)
assert engine.get_loc(casted) == row == 1
# 네이티브: pandas/_libs/hashtable_class_helper.pxi.in :: cpdef get_item(self, {{dtype}}_t val)
assert engine.mapping.get_item(casted) == row
# 따라가기: Series._values
assert series._values[row] == value

try:
    df.loc[99, "v"]
except KeyError as err:
    assert err.args == (99,)
try:
    engine.get_loc(99)
except KeyError as err:
    assert err.args == (99,)

size = libindex._SIZE_CUTOFF
big = pd.DataFrame({"v": np.arange(size, dtype=float)}, index=np.arange(size) * 2)
assert big.loc[40, "v"] == 20.0
big_engine = big.index._engine
assert big_engine.over_size_threshold and big_engine.is_monotonic_increasing
# 네이티브: pandas/_libs/index.pyx :: loc = self._searchsorted_left(val)
assert big_engine.get_loc(40) == 20
assert not big_engine.is_mapping_populated

key = [30, 10]
# 따라가기: _LocIndexer._getitem_iterable
assert loc._getitem_iterable(key, axis=0).equals(rows)
# 따라가기: _LocIndexer._get_listlike_indexer
keyarr, positions = loc._get_listlike_indexer(key, 0)
assert positions.tolist() == [2, 0]
# 따라가기: Index._get_indexer_strict
assert fresh.index._get_indexer_strict(key, "index")[1].tolist() == [2, 0]
target = pd.Index(np.asarray(key))
# 따라가기: Index.get_indexer
assert fresh.index.get_indexer(target).tolist() == [2, 0]
# 따라가기: Index._get_engine_target
target_values = target._get_engine_target()
# 네이티브: pandas/_libs/index.pyx :: def get_indexer(self, ndarray values)
assert engine.get_indexer(target_values).tolist() == [2, 0]
# 네이티브: pandas/_libs/hashtable_class_helper.pxi.in :: def lookup(self, const {{dtype}}_t[:] values
assert engine.mapping.lookup(target_values).tolist() == [2, 0]
missing = fresh.index.get_indexer(pd.Index([30, 99]))
assert missing.tolist() == [2, -1]
# 따라가기: Index._raise_if_missing
try:
    fresh.index._raise_if_missing(pd.Index([30, 99]), missing, "index")
except KeyError as err:
    assert "99" in str(err)
try:
    df.loc[[30, 99]]
except KeyError as err:
    assert "99" in str(err)
# 따라가기: Index.take
assert fresh.index.take(positions).equals(keyarr)

# 따라가기: NDFrame._reindex_with_indexers
picked = fresh._reindex_with_indexers({0: [keyarr, positions]}, allow_dups=True)
assert picked.equals(rows)
# 따라가기: BaseBlockManager.reindex_indexer
new_mgr = fresh._mgr.reindex_indexer(keyarr, positions, axis=1, allow_dups=True)
v_block = fresh._mgr.blocks[0]
# 따라가기: Block.take_nd
assert v_block.take_nd(positions, axis=1).values.tolist() == [[3.5, 1.5]]
# 따라가기: take_nd
# 네이티브: pandas/_libs/algos_take_helper.pxi.in :: def take_2d_axis0_{{name}}_{{dest}}
taken = take_nd(v_block.values, positions, axis=1)
assert taken.tolist() == new_mgr.blocks[0].values.tolist() == [[3.5, 1.5]]
assert rows["v"].tolist() == [3.5, 1.5]
