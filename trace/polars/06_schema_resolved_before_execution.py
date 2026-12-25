import os
import tempfile

import pandas as pd
import polars as pl
import polars._plr as plr
from polars._utils.construction.series import _construct_series_with_fallbacks, sequence_to_pyseries
from polars.datatypes.constructor import py_type_to_constructor

tmp_dir = tempfile.mkdtemp()
path = os.path.join(tmp_dir, "sales.parquet")
pl.DataFrame({"amount": [1, 2, 3], "name": ["a", "b", "c"]}).write_parquet(path)


def build_query():
    return pl.scan_parquet(path).with_columns(
        doubled=pl.col("amount") * 2,
        halved=pl.col("amount") / 2,
        narrow=pl.col("amount").cast(pl.Int32),
        upper=pl.col("name").str.to_uppercase(),
        n_chars=pl.col("name").str.len_chars(),
    )


lf = build_query()
schema = lf.collect_schema()

assert schema == pl.Schema(
    {"amount": pl.Int64, "name": pl.String, "doubled": pl.Int64, "halved": pl.Float64,
     "narrow": pl.Int32, "upper": pl.String, "n_chars": pl.UInt32}
)

# 따라가기: pl.LazyFrame.collect_schema
schema1 = pl.LazyFrame.collect_schema(build_query())
# 따라가기: _ldf
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn collect_schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>
# 네이티브: crates/polars-lazy/src/frame/cached_arenas.rs :: pub fn collect_schema(&mut self) -> PolarsResult<SchemaRef>
# 네이티브: crates/polars-plan/src/plans/conversion/dsl_to_ir/mod.rs :: pub fn to_alp(
raw = build_query()._ldf.collect_schema()
# 네이티브: crates/polars-lazy/src/frame/cached_arenas.rs :: // We have got arenas and don't need to convert the DSL.
assert lf._ldf.collect_schema() == raw
assert type(lf._ldf) is plr.PyLazyFrame and type(raw) is dict
assert raw["halved"] == pl.Float64 and raw["n_chars"] == pl.UInt32
schema2 = pl.Schema.__new__(pl.Schema)
# 따라가기: pl.Schema.__init__
pl.Schema.__init__(schema2, raw, check_dtypes=False)
assert schema == schema1 == schema2
assert list(schema2) == ["amount", "name", "doubled", "halved", "narrow", "upper", "n_chars"]
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn describe_plan(&self, py: Python)
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn describe_plan(&self)
# 네이티브: crates/polars-plan/src/plans/conversion/dsl_to_ir/mod.rs :: DslPlan::HStack {
plan_text = lf._ldf.describe_plan()
assert plan_text == lf.explain(optimized=False)
assert plan_text.lstrip().startswith("WITH_COLUMNS")
assert 'col("amount").strict_cast(Int32).alias("narrow")' in plan_text

df = pl.DataFrame({"amount": [1, 2, 3], "name": ["a", "b", "c"]})
try:
    # 네이티브: crates/polars-plan/src/plans/conversion/dsl_to_ir/expr_to_ir.rs :: ctx.schema.try_index_of(name)?;
    # 네이티브: crates/polars-schema/src/schema.rs :: pub fn column_not_found_err(&self, name: &str) -> PolarsError
    # 네이티브: crates/polars-error/src/lib.rs :: ColumnNotFound(ErrString),
    # 네이티브: crates/polars-python/src/error.rs :: PolarsError::ColumnNotFound(name) => ColumnNotFoundError::new_err(name.to_string()),
    df.lazy().select(pl.col("amuont")).collect_schema()
    raise AssertionError
except pl.exceptions.ColumnNotFoundError as e:
    assert 'unable to find column "amuont"' in str(e) and '"amount"' in str(e)

bad_arith = df.lazy().select(pl.col("name") * 2)
try:
    # 네이티브: crates/polars-plan/src/plans/conversion/stack_opt.rs :: if let Some(rule) = &mut self.coerce {
    # 네이티브: crates/polars-plan/src/plans/conversion/type_coercion/mod.rs :: } => return process_binary(expr_arena, schema, node_left, op, node_right),
    # 네이티브: crates/polars-plan/src/plans/conversion/type_coercion/binary.rs :: pub(super) fn coerced_binop_dtype(
    bad_arith.collect_schema()
    raise AssertionError
except pl.exceptions.InvalidOperationError as e:
    assert "arithmetic on dtypes str and dyn int is not allowed" in str(e)
try:
    bad_arith._ldf.collect_schema()
    raise AssertionError
except pl.exceptions.InvalidOperationError:
    pass

s = pl.Series([1, None, 3])

assert s.dtype == pl.Int64 and s.null_count() == 1
assert pd.Series([1, None, 3]).dtype == "float64"

s1 = pl.Series.__new__(pl.Series)
# 따라가기: pl.Series.__init__
pl.Series.__init__(s1, [1, None, 3])
assert s1.equals(s)
# 따라가기: sequence_to_pyseries
py_s = sequence_to_pyseries("", [1, None, 3])
# 따라가기: py_type_to_constructor
constructor = py_type_to_constructor(int)
assert constructor == plr.PySeries.new_opt_i64
# 따라가기: _construct_series_with_fallbacks
py_s2 = _construct_series_with_fallbacks(constructor, "", [1, None, 3], None, strict=True)
# 네이티브: crates/polars-python/src/series/construction.rs :: init_method_opt!(new_opt_i64, Int64Type, i64);
py_s3 = plr.PySeries.new_opt_i64("", [1, None, 3], True)
hand = pl.Series.__new__(pl.Series)
# 따라가기: pl.Series._s
hand._s = py_s3
assert hand.equals(s)
assert py_s.to_list() == py_s2.to_list() == py_s3.to_list() == [1, None, 3]

validity, values = s.to_arrow().buffers()
assert validity is not None and validity.to_pybytes()[0] & 0b111 == 0b101
assert len(values.to_pybytes()) == 3 * 8
assert s.is_null().to_list() == [False, True, False]

floats = pl.Series([1.0, float("nan"), None])
assert floats.is_nan().to_list() == [False, True, None]
assert floats.is_null().to_list() == [False, False, True]
assert floats.null_count() == 1

os.remove(path)
os.rmdir(tmp_dir)
