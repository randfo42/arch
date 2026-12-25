import polars as pl
from polars._utils.wrap import wrap_df, wrap_ldf
from polars.dataframe.group_by import GroupBy
from polars.lazyframe.engine import InMemoryEngine, _LocalEngine
from polars.lazyframe.engine_config import _eager_engine
from polars.lazyframe.group_by import LazyGroupBy
from polars.lazyframe.opt_flags import QueryOptFlags

df = pl.DataFrame({"g": ["x", "y", "x", "y"], "a": [1, 2, 3, 4]})
out = df.select((pl.col("a") * 2).alias("b"))
agg = df.group_by("g").agg(pl.col("a").sum())

expr = (pl.col("a") * 2).alias("b")
# 따라가기: pl.DataFrame.select
assert df.select(expr).equals(out)
# 따라가기: pl.DataFrame.lazy
# 네이티브: crates/polars-python/src/dataframe/general.rs :: pub fn lazy
lf = wrap_ldf(df._df.lazy())
# 따라가기: pl.LazyFrame.select
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn select
lf_sel = wrap_ldf(lf._ldf.select([expr._pyexpr]))
assert "SELECT" in lf_sel.explain(optimized=False)

# 네이티브: crates/polars-python/src/lazyframe/optflags.rs :: pub fn default
flags = QueryOptFlags()
# 네이티브: crates/polars-python/src/lazyframe/optflags.rs :: pub fn no_optimizations
flags.no_optimizations()
# 네이티브: crates/polars-python/src/lazyframe/optflags.rs :: set_eager
flags._pyoptflags.eager = True
# 따라가기: QueryOptFlags.simplify_expression
flags.simplify_expression = True
# 따라가기: QueryOptFlags._eager
eager_flags = QueryOptFlags._eager()
assert str(flags) == str(eager_flags)

lazy_default = QueryOptFlags()
assert (lazy_default._pyoptflags.eager, eager_flags._pyoptflags.eager) == (False, True)
assert (lazy_default.projection_pushdown, eager_flags.projection_pushdown) == (True, False)
assert (lazy_default.predicate_pushdown, eager_flags.predicate_pushdown) == (True, False)
assert (lazy_default.comm_subexpr_elim, eager_flags.comm_subexpr_elim) == (True, False)
assert (lazy_default.simplify_expression, eager_flags.simplify_expression) == (True, True)

# 따라가기: pl.LazyFrame._collect_eager
assert lf_sel._collect_eager(optimizations=flags).equals(out)
# 따라가기: _eager_engine
engine = _eager_engine()
assert type(engine) is InMemoryEngine and isinstance(engine, _LocalEngine)
assert engine.name == "in-memory"
# 따라가기: _LocalEngine.collect
assert engine.collect(lf_sel, optimizations=flags, background=False).equals(out)
# 따라가기: _LocalEngine._with_monitoring
run_flags = engine._with_monitoring(flags)
assert run_flags._pyoptflags.eager is True and run_flags._pyoptflags.query_monitoring is False
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn with_optimizations
ldf = lf_sel._ldf.with_optimizations(run_flags._pyoptflags)
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn collect
# 따라가기: wrap_df
out_steps = wrap_df(ldf.collect(engine.name, None))
assert out_steps.equals(out)

# 따라가기: pl.DataFrame.group_by
gb = df.group_by("g")
gb_fresh = GroupBy.__new__(GroupBy)
# 따라가기: GroupBy.__init__
GroupBy.__init__(gb_fresh, df, "g", maintain_order=False, predicates=None)
assert gb_fresh.df is df and gb_fresh.by == gb.by == ("g",)
assert gb_fresh.maintain_order is gb.maintain_order is False and gb_fresh.predicates is None
# 따라가기: GroupBy.agg
assert gb.agg(pl.col("a").sum()).sort("g").equals(agg.sort("g"))
# 따라가기: GroupBy._lgb
assert isinstance(gb._lgb(), LazyGroupBy)
lf_g = wrap_ldf(gb.df._df.lazy())
# 따라가기: pl.LazyFrame.group_by
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn group_by
lgb = LazyGroupBy(lf_g._ldf.group_by([pl.col("g")._pyexpr], gb.maintain_order))
# 따라가기: LazyGroupBy.agg
# 네이티브: crates/polars-python/src/lazygroupby.rs :: fn agg
lf_agg = wrap_ldf(lgb.lgb.agg([pl.col("a").sum()._pyexpr]))
assert "AGGREGATE" in lf_agg.explain(optimized=False)
# 따라가기: pl.LazyFrame._collect_eager
agg_steps = lf_agg._collect_eager(optimizations=QueryOptFlags._eager())
assert agg_steps.sort("g").equals(agg.sort("g"))
assert agg.sort("g")["a"].to_list() == [4, 6]

# 따라가기: pl.Series.sum
# 네이티브: crates/polars-python/src/series/aggregation.rs :: fn sum
series_total_without_lazy = df["a"]._s.sum()
assert series_total_without_lazy == df["a"].sum() == 10
