import polars as pl
from polars._utils.parse.expr import parse_into_list_of_expressions
from polars._utils.wrap import wrap_expr, wrap_ldf
from polars.exceptions import ColumnNotFoundError
from polars.lazyframe.frame import LazyFrame

df = pl.DataFrame({"g": ["x", "y", "x"], "a": [1, 2, 3]})
lf = df.lazy().filter(pl.col("a") > 1).select("g", (pl.col("a") * 2).alias("b"))

# 따라가기: pl.DataFrame.lazy
lf_scan = pl.DataFrame.lazy(df)
# 따라가기: df._df
# 네이티브: crates/polars-python/src/dataframe/general.rs :: pub fn lazy(&self) -> PyLazyFrame
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: impl IntoLazy for DataFrame
# 네이티브: crates/polars-plan/src/dsl/builder_dsl.rs :: pub fn from_existing_df
pyldf_scan = df._df.lazy()
# 따라가기: wrap_ldf
lf0 = wrap_ldf(pyldf_scan)
# 따라가기: LazyFrame._from_pyldf
assert LazyFrame._from_pyldf(pyldf_scan)._ldf is pyldf_scan
assert lf0._ldf is pyldf_scan
# 따라가기: LazyFrame.explain
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn describe_plan
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn describe_plan(&self)
# 네이티브: crates/polars-plan/src/plans/conversion/dsl_to_ir/mod.rs :: pub fn to_alp_impl
# 네이티브: crates/polars-plan/src/plans/ir/format.rs :: DF {}; PROJECT{} {}/{} COLUMNS
plan0 = lf0.explain(optimized=False)
assert plan0 == 'DF ["g", "a"]; PROJECT */2 COLUMNS'
assert lf_scan.explain(optimized=False) == plan0

predicate = pl.col("a") > 1
# 따라가기: LazyFrame.filter
lf_filtered_api = lf0.filter(predicate)
# 따라가기: LazyFrame._filter
lf_filtered_impl = lf0._filter(predicates=(predicate,), constraints={}, invert=False)
# 따라가기: parse_into_list_of_expressions
filter_pyexprs = parse_into_list_of_expressions(predicate)
assert len(filter_pyexprs) == 1
# 따라가기: wrap_expr
combined_predicate = wrap_expr(filter_pyexprs[0])
assert combined_predicate.meta.eq(predicate)
# 따라가기: combined_predicate._pyexpr
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn filter(&self, predicate: PyExpr) -> Self
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn filter(self, predicate: Expr) -> Self
# 네이티브: crates/polars-plan/src/dsl/builder_dsl.rs :: pub fn filter(self, predicate: Expr) -> Self
pyldf_filtered = lf0._ldf.filter(combined_predicate._pyexpr)
lf1 = LazyFrame._from_pyldf(pyldf_filtered)
# 네이티브: crates/polars-plan/src/plans/ir/format.rs :: FILTER {predicate}
plan1 = lf1.explain(optimized=False)
assert plan1 == 'FILTER col("a") > 1\nFROM\n  DF ["g", "a"]; PROJECT */2 COLUMNS'
assert lf_filtered_api.explain(optimized=False) == plan1
assert lf_filtered_impl.explain(optimized=False) == plan1
assert lf0.explain(optimized=False) == plan0

doubled = (pl.col("a") * 2).alias("b")
# 따라가기: LazyFrame.select
lf_selected_api = lf1.select("g", doubled)
# 따라가기: parse_into_list_of_expressions
select_pyexprs = parse_into_list_of_expressions("g", doubled)
assert wrap_expr(select_pyexprs[0]).meta.eq(pl.col("g"))
assert wrap_expr(select_pyexprs[1]).meta.output_name() == "b"
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn select(&self, exprs: Vec<PyExpr>) -> Self
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn select<E: AsRef<[Expr]>>
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: fn select_impl
# 네이티브: crates/polars-plan/src/dsl/builder_dsl.rs :: pub fn project
pyldf_selected = lf1._ldf.select(select_pyexprs)
lf2 = LazyFrame._from_pyldf(pyldf_selected)
# 네이티브: crates/polars-plan/src/plans/ir/format.rs :: SELECT {exprs}
plan2 = lf2.explain(optimized=False)
assert plan2 == (
    'SELECT [col("g"), (col("a") * 2).alias("b")]\n'
    '  FILTER col("a") > 1\n'
    "  FROM\n"
    '    DF ["g", "a"]; PROJECT */2 COLUMNS'
)
assert lf_selected_api.explain(optimized=False) == plan2
assert lf1.explain(optimized=False) == plan1
assert lf0.explain(optimized=False) == plan0

assert lf.explain(optimized=False) == plan2
# 따라가기: LazyFrame.serialize
# 네이티브: crates/polars-python/src/lazyframe/serde.rs :: fn serialize_binary
assert lf2.serialize() == lf.serialize()

lf_bad = lf0.filter(pl.col("missing") > 1)
try:
    lf_bad.collect_schema()
    raised = False
except ColumnNotFoundError:
    raised = True
assert raised

assert lf.collect().sort("b").to_dict(as_series=False) == {"g": ["y", "x"], "b": [4, 6]}
assert lf2.collect().sort("b").equals(lf.collect().sort("b"))
