import os
import tempfile

import polars as pl
from polars._plr import PyLazyFrame
from polars.io.parquet.functions import scan_parquet
from polars.lazyframe.engine_config import _select_engine
from polars.lazyframe.opt_flags import DEFAULT_QUERY_OPT_FLAGS, QueryOptFlags

tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "events.parquet")
n = 1000
cols = {"ts": range(n), "user": [f"u{i % 7}" for i in range(n)], "amount": [i * 1.5 for i in range(n)]}
cols.update({c: range(n) for c in "abcde"})

# 따라가기: scan_parquet
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn new_from_parquet(
# 네이티브: crates/polars-plan/src/dsl/builder_dsl.rs :: pub fn scan_parquet(
lazy_before_file = scan_parquet(path)
assert type(lazy_before_file._ldf) is PyLazyFrame
try:
    lazy_before_file.collect_schema()
    raise AssertionError
except FileNotFoundError:
    pass

pl.DataFrame(cols).write_parquet(path, row_group_size=100)
# 따라가기: LazyFrame.collect_schema
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn collect_schema<'py>
# 네이티브: crates/polars-plan/src/plans/conversion/dsl_to_ir/scans.rs :: pub(super) async fn parquet_file_info(
assert lazy_before_file.collect_schema().names() == ["ts", "user", "amount", "a", "b", "c", "d", "e"]

lf = pl.scan_parquet(path).filter(pl.col("ts") > 900).select("user", "amount")
plan = lf.explain()
out = lf.collect()

# 따라가기: LazyFrame.explain
naive_text = pl.LazyFrame.explain(lf, optimized=False)
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn describe_plan(&self, py: Python)
# 네이티브: crates/polars-plan/src/plans/conversion/dsl_to_ir/mod.rs :: pub fn to_alp(
naive = lf._ldf.describe_plan()
assert naive == naive_text
assert naive.startswith('SELECT [col("user"), col("amount")]\n  FILTER col("ts") > 900\n  FROM')
assert "PROJECT */8 COLUMNS" in naive and "SELECTION" not in naive

# 따라가기: _select_engine
engine_ = _select_engine("auto")
# 따라가기: QueryOptFlags.__copy__
flags = DEFAULT_QUERY_OPT_FLAGS.__copy__()
assert flags.predicate_pushdown and flags.projection_pushdown
flags._pyoptflags.streaming = engine_.plan_engine == "streaming"
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn with_optimizations(&self, optflags: PyOptFlags)
ldf = lf._ldf.with_optimizations(flags._pyoptflags)
# 네이티브: crates/polars-python/src/lazyframe/general.rs :: fn describe_optimized_plan(&self, py: Python)
# 네이티브: crates/polars-plan/src/plans/optimizer/mod.rs :: pub fn optimize(
# 네이티브: crates/polars-plan/src/plans/optimizer/predicate_pushdown/mod.rs :: pub struct PredicatePushDown
# 네이티브: crates/polars-plan/src/plans/optimizer/projection_pushdown/mod.rs :: pub fn projection_pushdown(
# 네이티브: crates/polars-plan/src/plans/ir/format.rs :: SELECTION: {predicate}
optimized = ldf.describe_optimized_plan()
assert optimized == plan
assert "FILTER" not in optimized and "SELECT [" not in optimized
assert optimized.startswith('simple π 2/2 ["user", "amount"]\n  Parquet SCAN')
assert "PROJECT 3/8 COLUMNS" in optimized and 'SELECTION: col("ts") > 900' in optimized

# 따라가기: QueryOptFlags
no_pred = QueryOptFlags(predicate_pushdown=False)
no_proj = QueryOptFlags(projection_pushdown=False)
plan_no_pred = lf.explain(optimizations=no_pred)
plan_no_proj = lf.explain(optimizations=no_proj)
assert 'FILTER (col("ts") > 900)' in plan_no_pred and "SELECTION" not in plan_no_pred
assert "PROJECT 3/8 COLUMNS" in plan_no_pred
assert "PROJECT */8 COLUMNS" in plan_no_proj and 'SELECTION: col("ts") > 900' in plan_no_proj

expected = out.sort("amount")
assert out.shape == (99, 2) and out.columns == ["user", "amount"]
for opt in (no_pred, no_proj, QueryOptFlags.none()):
    assert lf.collect(optimizations=opt).sort("amount").equals(expected)


def reader_log(opt):
    log_path = os.path.join(tmp, "stderr.log")
    saved = os.dup(2)
    with open(log_path, "w") as log:
        os.dup2(log.fileno(), 2)
        try:
            with pl.Config(verbose=True):
                lf.collect(optimizations=opt)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
    with open(log_path) as log:
        return [line for line in log.read().splitlines() if line.startswith("[ParquetFileReader]: ")]


# 네이티브: crates/polars-stream/src/nodes/io_sources/parquet/statistics.rs :: pub(super) async fn calculate_row_group_pred_pushdown_skip_mask(
log_default = reader_log(DEFAULT_QUERY_OPT_FLAGS)
log_no_pred = reader_log(no_pred)
assert "[ParquetFileReader]: Predicate pushdown: reading 1 / 10 row groups" in log_default
assert not any("Predicate pushdown" in line for line in log_no_pred)
assert any(line.startswith("[ParquetFileReader]: project: 3 / 8") for line in log_default)
assert any(line.startswith("[ParquetFileReader]: project: 8 / 8") for line in reader_log(no_proj))

for name in os.listdir(tmp):
    os.remove(os.path.join(tmp, name))
os.rmdir(tmp)
