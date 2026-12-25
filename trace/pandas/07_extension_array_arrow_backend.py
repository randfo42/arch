import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pandas._libs import lib
from pandas._libs import missing as libmissing
from pandas._libs.internals import BlockPlacement
from pandas.core import construction
from pandas.core.array_algos import masked_reductions
from pandas.core.arrays import numeric
from pandas.core.arrays.integer import IntegerArray
from pandas.core.arrays.string_ import StringDtype
from pandas.core.arrays.string_arrow import ArrowStringArray
from pandas.core.dtypes.cast import construct_1d_object_array_from_listlike
from pandas.core.internals import blocks as blocks_mod
from pandas.core.internals.managers import SingleBlockManager
from pandas.core.strings.accessor import StringMethods

data = ["apple", "kiwi", None]
s = pd.Series(data)
upper = s.str.upper()
ints = pd.array([1, None, 3], dtype="Int64")
total = ints.sum()

# 따라가기: pandas.core.construction.sanitize_array
sanitized = construction.sanitize_array(data, s.index)
# 따라가기: pandas.core.dtypes.cast.construct_1d_object_array_from_listlike
objs = construct_1d_object_array_from_listlike(list(data))
assert objs.dtype == object
# 네이티브: pandas/_libs/lib.pyx :: def maybe_convert_objects
converted = lib.maybe_convert_objects(objs, convert_non_numeric=True, dtype_if_all_nat=np.dtype("M8[s]"))
assert type(converted) is ArrowStringArray
# 따라가기: pandas.core.arrays.string_.StringDtype
dtype = StringDtype(na_value=np.nan)
# 따라가기: pandas.core.arrays.string_.StringDtype.construct_array_type
array_cls = dtype.construct_array_type()
assert array_cls is ArrowStringArray
# 따라가기: pandas.core.arrays.string_arrow.ArrowStringArray._from_sequence
from_seq = array_cls._from_sequence(objs, dtype=dtype)
# 네이티브: pandas/_libs/lib.pyx :: cpdef ndarray[object] ensure_string_array
strs = lib.ensure_string_array(objs, copy=False)
pa_arr = pa.array(strs, type=pa.large_string(), from_pandas=True)
# 따라가기: pandas.core.arrays.string_arrow.ArrowStringArray
arr = ArrowStringArray(pa_arr, dtype=dtype)
assert arr.equals(from_seq) and arr.equals(converted) and arr.equals(sanitized)

# 네이티브: pandas/_libs/internals.pyx :: cdef class BlockPlacement
bp = BlockPlacement(slice(0, len(s.index)))
# 따라가기: pandas.core.internals.blocks.new_block
block = blocks_mod.new_block(arr, placement=bp, ndim=1)
assert type(block) is blocks_mod.ExtensionBlock
mgr = SingleBlockManager(block, s.index)

# 따라가기: pandas.Series._mgr
real_block = s._mgr.blocks[0]
assert type(real_block) is blocks_mod.ExtensionBlock
assert type(real_block.values) is ArrowStringArray
# 따라가기: pandas.core.arrays.arrow.array.ArrowExtensionArray._pa_array
chunked = s.array._pa_array
assert isinstance(chunked, pa.ChunkedArray)
assert chunked.type == pa.large_string()
assert chunked.null_count == 1
# 따라가기: pandas.core.arrays.string_.StringDtype.storage
assert s.dtype.storage == "pyarrow"
# 따라가기: pandas.core.arrays.string_.StringDtype.na_value
assert s.dtype.na_value is np.nan
assert mgr.blocks[0].values.equals(real_block.values)

# 따라가기: pandas.Series.str
accessor = s.str
assert type(accessor) is StringMethods
# 따라가기: pandas.core.strings.accessor.StringMethods.upper
upper_again = accessor.upper()
# 따라가기: pandas.core.arrays._arrow_string_mixins.ArrowStringArrayMixin._str_upper
upper_arr = accessor._data.array._str_upper()
assert type(upper_arr) is ArrowStringArray
upper_pa = pc.utf8_upper(s.array._pa_array)
# 따라가기: pandas.core.arrays.string_arrow.ArrowStringArray._from_pyarrow_array
wrapped = s.array._from_pyarrow_array(upper_pa)
assert wrapped.equals(upper_arr)
# 따라가기: pandas.core.strings.accessor.StringMethods._wrap_result
upper_series = accessor._wrap_result(upper_arr)
assert upper_series.equals(upper) and upper_again.equals(upper)
assert upper.tolist()[:2] == ["APPLE", "KIWI"] and upper.isna().tolist() == [False, False, True]
assert type(upper._mgr.blocks[0]) is blocks_mod.ExtensionBlock

# 따라가기: pandas.core.arrays.integer.IntegerDtype.construct_array_type
int_cls = ints.dtype.construct_array_type()
assert int_cls is IntegerArray
# 따라가기: pandas.core.arrays.masked.BaseMaskedArray._from_sequence
int_from_seq = int_cls._from_sequence([1, None, 3], dtype=ints.dtype)
# 따라가기: pandas.core.arrays.numeric._coerce_to_data_and_mask
values, mask = numeric._coerce_to_data_and_mask([1, None, 3], ints.dtype, False, ints.dtype.__class__)
obj_values = np.asarray([1, None, 3])
# 네이티브: pandas/_libs/lib.pyx :: def infer_dtype
assert lib.infer_dtype(obj_values, skipna=True) == "integer"
# 네이티브: pandas/_libs/missing.pyx :: def is_numeric_na
assert libmissing.is_numeric_na(obj_values).tolist() == [False, True, False]
# 따라가기: pandas.core.arrays.masked.BaseMaskedArray._data
assert ints._data.dtype == np.int64 and ints._data[[0, 2]].tolist() == [1, 3]
# 따라가기: pandas.core.arrays.masked.BaseMaskedArray._mask
assert ints._mask.tolist() == mask.tolist() == [False, True, False]
assert int_from_seq.equals(ints)

# 따라가기: pandas.core.arrays.masked.BaseMaskedArray.sum
assert ints.sum() == total == 4
# 따라가기: pandas.core.array_algos.masked_reductions.sum
raw = masked_reductions.sum(ints._data, ints._mask, skipna=True, min_count=0, axis=0)
# 따라가기: pandas.core.array_algos.masked_reductions._reductions
raw2 = masked_reductions._reductions(np.sum, ints._data, ints._mask, skipna=True, min_count=0, axis=0)
assert raw == raw2 == np.sum(ints._data, where=~ints._mask)
# 따라가기: pandas.core.arrays.masked.BaseMaskedArray._wrap_min_count_reduction_result
result = ints._wrap_min_count_reduction_result("sum", raw, skipna=True, min_count=0, axis=0)
assert result == total
assert ints.sum(min_count=3) is pd.NA
