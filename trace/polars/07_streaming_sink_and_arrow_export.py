import os
import sys
import tempfile

import polars as pl
from polars._dependencies import _LazyModule
from polars._utils.wrap import wrap_df, wrap_ldf
from polars.dataframe.frame import pa
from polars.io.cloud.credential_provider._builder import _init_credential_provider_builder
from polars.io.partition import _SinkOptions
from polars.lazyframe.engine import _AutoEngine, _LocalEngine
from polars.lazyframe.engine_config import _select_engine
from polars.lazyframe.opt_flags import DEFAULT_QUERY_OPT_FLAGS
from polars.lazyframe.sink_plan import _sink_parquet_plan, _to_sink_target

tmp = tempfile.TemporaryDirectory()
src = os.path.join(tmp.name, "src.parquet")
dst = os.path.join(tmp.name, "dst.parquet")
pl.DataFrame({"g": ["a", "b", "a", "c", "b"], "v": [1, 2, 3, 4, 5]}).write_parquet(src)

query = pl.scan_parquet(src).filter(pl.col("v") > 1).group_by("g").agg(pl.col("v").sum())
# 따라가기: pl.LazyFrame.sink_parquet
returned = query.sink_parquet(dst)
assert returned is None and os.path.exists(dst)
assert "pyarrow" not in sys.modules and "pandas" not in sys.modules
assert isinstance(pa, _LazyModule)
# 따라가기: pl.DataFrame.to_pandas
pdf = pl.read_parquet(dst).to_pandas()
assert "pyarrow" in sys.modules and "pandas" in sys.modules
expected = pl.read_parquet(dst).sort("g")
assert expected.rows() == [("a", 3), ("b", 7), ("c", 4)]

dst2 = os.path.join(tmp.name, "dst2.parquet")
# 따라가기: _select_engine
engine = _select_engine("auto")
assert isinstance(engine, _AutoEngine) and engine.name == "auto"
# 따라가기: _LocalEngine.sink_parquet
assert type(engine).sink_parquet is _LocalEngine.sink_parquet
# 따라가기: _sink_parquet_plan
assert _LocalEngine.sink_parquet.__globals__["_sink_parquet_plan"] is _sink_parquet_plan
# 따라가기: _init_credential_provider_builder
cred = _init_credential_provider_builder("auto", dst2, None, "sink_parquet")
assert cred is None
# 따라가기: _to_sink_target
target = _to_sink_target(dst2)
# 따라가기: _SinkOptions
sink_options = _SinkOptions(mkdir=False, maintain_order=True, credential_provider=cred)
stats = {"min": True, "max": True, "distinct_count": False, "null_count": True}
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn sink_parquet(
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn sink(
sink_pyldf = query._ldf.sink_parquet(
    target=target,
    sink_options=sink_options,
    compression="zstd",
    compression_level=None,
    statistics=stats,
    row_group_size=None,
    data_page_size=None,
    metadata=None,
    arrow_schema=None,
    encryption=None,
)
# 따라가기: wrap_ldf
sink_lf = wrap_ldf(sink_pyldf)
assert not os.path.exists(dst2)
assert sink_lf.explain().startswith("SINK (file)")
assert sink_lf.explain() == query.sink_parquet(dst2, lazy=True).explain()
assert not os.path.exists(dst2)
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn to_dot_streaming_phys
# 네이티브: crates/polars-lazy/src/dot.rs :: pub fn to_dot_streaming_phys
# 네이티브: crates/polars-stream/src/skeleton.rs :: pub fn visualize_physical_plan(
# 네이티브: crates/polars-stream/src/physical_plan/fmt.rs :: ("parquet-sink".to_string()
phys_dot = sink_lf._ldf.to_dot_streaming_phys(True)
assert "parquet-sink" in phys_dot and "group-by" in phys_dot and "multi-scan[parquet]" in phys_dot

# 따라가기: _LocalEngine.collect
assert type(engine).collect is _LocalEngine.collect
# 따라가기: _LocalEngine._with_monitoring
opts = engine._with_monitoring(DEFAULT_QUERY_OPT_FLAGS)
assert opts._pyoptflags.eager is False
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn with_optimizations
ldf = sink_lf._ldf.with_optimizations(opts._pyoptflags)
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn collect(
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn collect_with_engine
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: let mut ir_plan = self.to_alp_optimized()
# 네이티브: crates/polars-stream/src/skeleton.rs :: pub fn run_query(
out_pydf = ldf.collect(engine.name, None)
# 따라가기: wrap_df
assert wrap_df(out_pydf).shape == (0, 0)
assert pl.read_parquet(dst2).sort("g").equals(expected)

try:
    sink_lf.sink_parquet(os.path.join(tmp.name, "dst3.parquet"), lazy=True)
    raise AssertionError
except pl.exceptions.InvalidOperationError:
    pass

df = pl.read_parquet(dst)
# 따라가기: pl.DataFrame.to_arrow
arrow_table = df.to_arrow()
# 따라가기: df._df
# 네이티브: crates/polars-python/src/dataframe/export.rs :: pub fn to_arrow(
# 네이티브: crates/polars-python/src/interop/arrow/to_py.rs :: pub(crate) fn to_py_rb(
record_batches = df._df.to_arrow(False)
assert type(record_batches[0]).__name__ == "RecordBatch"
# 따라가기: pa.Table.from_batches
table = pa.Table.from_batches(record_batches)
assert table.equals(arrow_table)
v_ptr = df["v"]._s.as_single_ptr()
assert table.column("v").chunks[0].buffers()[1].address == v_ptr

# 따라가기: pl.DataFrame._to_pandas_without_object_columns
assert df._to_pandas_without_object_columns(df, use_pyarrow_extension_array=False).equals(pdf)
# 네이티브: crates/polars-python/src/dataframe/export.rs :: pub fn to_pandas(&self, py: Python)
pandas_batches = df._df.to_pandas()
# 따라가기: pa.Table.to_pandas
pdf_hand = pa.Table.from_batches(pandas_batches).to_pandas(date_as_object=False)
assert pdf_hand.equals(pdf)
tmp.cleanup()
