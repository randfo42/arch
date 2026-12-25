import os
import tempfile

import polars as pl
import polars._plr as plr
from polars._utils.wrap import wrap_df
from polars.lazyframe.engine import InMemoryEngine, StreamingEngine, _AutoEngine, _LocalEngine
from polars.lazyframe.engine_config import _engine_from_name, _select_engine
from polars.lazyframe.opt_flags import DEFAULT_QUERY_OPT_FLAGS, QueryOptFlags

df = pl.DataFrame({"g": ["a", "b", "a", "c", "b"], "x": [1, 2, 3, 4, 5]})
lf = df.lazy().filter(pl.col("x") > 1).group_by("g").agg(pl.col("x").sum())
# 따라가기: LazyFrame.collect
out = lf.collect()

expected = pl.DataFrame({"g": ["a", "b", "c"], "x": [3, 7, 4]})
assert out.sort("g").equals(expected)

assert os.environ.get("POLARS_ENGINE_AFFINITY") is None
# 따라가기: engine_config._select_engine
engine_ = _select_engine("auto")
# 네이티브: crates/polars-python/src/functions/utils.rs :: fn py_get_engine_affinity
affinity = plr.get_engine_affinity()
assert affinity == "auto"
# 따라가기: engine_config._engine_from_name
assert _engine_from_name(affinity) is engine_
assert type(engine_) is _AutoEngine
assert engine_.name == "auto"

# 따라가기: _LocalEngine.collect
assert type(engine_).collect is _LocalEngine.collect
# 따라가기: _LocalEngine._post_opt_callback
callback = engine_._post_opt_callback(
    background=False, eager=DEFAULT_QUERY_OPT_FLAGS._pyoptflags.eager
)
assert callback is None
# 따라가기: _LocalEngine._with_monitoring
optimizations = engine_._with_monitoring(DEFAULT_QUERY_OPT_FLAGS)
assert optimizations._pyoptflags.query_monitoring is False
# 따라가기: QueryOptFlags.__copy__
assert DEFAULT_QUERY_OPT_FLAGS.__copy__()._pyoptflags.eager is False
assert optimizations._pyoptflags.eager is False

# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn with_optimizations
ldf = lf._ldf.with_optimizations(optimizations._pyoptflags)
assert ldf.describe_optimized_plan() == lf.explain()

# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn collect(
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn collect_with_engine
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: if self.opt_state.eager() {
pydf = ldf.collect(engine_.name, callback)
assert type(pydf) is plr.PyDataFrame

# 따라가기: wrap_df
out_direct = wrap_df(pydf)
assert out_direct.sort("g").equals(out.sort("g"))
# 따라가기: DataFrame._from_pydf
assert pl.DataFrame._from_pydf(pydf)._df is pydf

# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn describe_plan(&self, py: Python)
# 네이티브: crates/polars-plan/src/plans/conversion/dsl_to_ir/mod.rs :: pub fn to_alp(
dsl_plan = lf.explain(optimized=False)
assert dsl_plan.index("FILTER") < dsl_plan.index("DF")
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn describe_optimized_plan(&self, py: Python)
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: pub fn to_alp_optimized
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: fn optimize_with_scratch
# 네이티브: crates/polars-plan/src/plans/optimizer/mod.rs :: pub fn optimize(
optimized_plan = lf.explain()
assert optimized_plan.splitlines()[0].startswith("AGGREGATE")
assert "PROJECT */2 COLUMNS" in optimized_plan
assert lf.explain(engine="streaming") == optimized_plan

# 네이티브: crates/polars-stream/src/skeleton.rs :: pub fn run_query(
out_streaming = lf.collect(engine="streaming")
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: fn run_in_memory_query
out_in_memory = lf.collect(engine="in-memory")
assert out_streaming.sort("g").equals(expected)
assert out_in_memory.sort("g").equals(expected)

assert type(_select_engine("in-memory")) is InMemoryEngine
assert type(_select_engine("streaming")) is StreamingEngine
assert _select_engine("cpu") is _select_engine("in-memory")
assert isinstance(_select_engine("streaming"), _LocalEngine)

eager_flags = QueryOptFlags._eager()
assert eager_flags._pyoptflags.eager is True
eager_ldf = lf._ldf.with_optimizations(eager_flags._pyoptflags)
assert wrap_df(eager_ldf.collect("auto", None)).sort("g").equals(expected)


def stream_engine_ran(pyldf):
    log_path = os.path.join(tempfile.gettempdir(), f"polars_trace_03_{os.getpid()}.log")
    saved = os.dup(2)
    with open(log_path, "w") as log:
        os.dup2(log.fileno(), 2)
        try:
            with pl.Config(verbose=True):
                pyldf.collect("auto", None)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
    with open(log_path) as log:
        text = log.read()
    os.remove(log_path)
    return "polars-stream: running" in text


# 네이티브: crates/polars-lazy/src/frame/mod.rs :: Engine::Streaming
assert stream_engine_ran(ldf) is True
# 네이티브: crates/polars-lazy/src/frame/mod.rs :: Engine::InMemory
assert stream_engine_ran(eager_ldf) is False

try:
    _select_engine("gpu-ish")
except ValueError as e:
    assert "Invalid engine argument" in str(e)
else:
    raise AssertionError
