import gc

import polars as pl
import polars._plr as plr
from polars._utils.parse.expr import parse_into_expression
from polars._utils.wrap import wrap_expr
from polars.functions.col import Col, _create_col
from polars.functions.lit import lit

frames_before = [o for o in gc.get_objects() if isinstance(o, pl.DataFrame)]

expr = (pl.col("a") * 2 + 1).alias("b")

frames_after = [o for o in gc.get_objects() if isinstance(o, pl.DataFrame)]
assert len(frames_after) == len(frames_before)

# 따라가기: Col.__call__
col_a = Col.__call__(pl.col, "a")
# 따라가기: _create_col
col_a2 = _create_col("a")
# 네이티브: crates/polars-python/src/functions/lazy.rs :: pub fn col(name: &str) -> PyExpr
# 네이티브: crates/polars-plan/src/dsl/functions/selectors.rs :: pub fn col<S>(name: S) -> Expr
py_col = plr.col("a")
assert type(py_col) is plr.PyExpr
# 따라가기: wrap_expr
col_expr = wrap_expr(py_col)
# 따라가기: pl.Expr._from_pyexpr
col_expr2 = pl.Expr._from_pyexpr(py_col)
assert col_expr2._pyexpr is py_col
assert col_a.meta.eq(col_expr) and col_a2.meta.eq(col_expr2)
assert col_expr.meta.is_column()

# 따라가기: pl.Expr.__mul__
mul_expr = pl.Expr.__mul__(col_expr, 2)
# 따라가기: parse_into_expression
two_pyexpr = parse_into_expression(2)
# 따라가기: lit
two_expr = lit(2)
# 네이티브: crates/polars-python/src/functions/lazy.rs :: pub fn lit(value: &Bound<'_, PyAny>, allow_object: bool, is_scalar: bool)
two_py = plr.lit(2, False, is_scalar=True)
assert two_expr.meta.eq(wrap_expr(two_py)) and wrap_expr(two_pyexpr).meta.is_literal()
assert str(wrap_expr(two_py)) == "dyn int: 2"
# 네이티브: crates/polars-python/src/expr/general.rs :: fn __mul__(&self, rhs: Self)
# 네이티브: crates/polars-plan/src/dsl/arity.rs :: pub fn binary_expr(l: Expr, op: Operator, r: Expr) -> Expr
mul_py = col_expr._pyexpr * two_py
mul_hand = wrap_expr(mul_py)
assert mul_hand.meta.eq(mul_expr)
assert str(mul_hand) == '[(col("a")) * (dyn int: 2)]'

# 따라가기: pl.Expr.__add__
add_expr = pl.Expr.__add__(mul_hand, 1)
one_py = parse_into_expression(1, str_as_lit=True)
# 네이티브: crates/polars-python/src/expr/general.rs :: fn __add__(&self, rhs: Self)
add_py = mul_hand._pyexpr + one_py
add_hand = wrap_expr(add_py)
assert add_hand.meta.eq(add_expr)

# 따라가기: pl.Expr.alias
alias_expr = pl.Expr.alias(add_hand, "b")
# 네이티브: crates/polars-python/src/expr/general.rs :: fn alias(&self, name: &str) -> Self
# 네이티브: crates/polars-plan/src/dsl/mod.rs :: Expr::Alias(Arc::new(self), name.into())
alias_py = add_hand._pyexpr.alias("b")
hand = wrap_expr(alias_py)

assert hand.meta.eq(expr) and alias_expr.meta.eq(expr)
assert str(hand) == str(expr) == '[([(col("a")) * (dyn int: 2)]) + (dyn int: 1)].alias("b")'
assert hand.meta.serialize(format="json") == expr.meta.serialize(format="json")
assert expr.meta.root_names() == ["a"]
assert expr.meta.output_name() == "b"
assert "binary: *" in expr.meta.tree_format(return_as_string=True)
# 네이티브: crates/polars-python/src/expr/serde.rs :: fn serialize_json(&self, py_f: Py<PyAny>)
# 네이티브: crates/polars-plan/src/dsl/expr/mod.rs :: pub enum Expr
tree_json = expr.meta.serialize(format="json")
assert tree_json.startswith('{"Alias":[{"BinaryExpr":')
assert '{"Column":"a"}' in tree_json and '"op":"Multiply"' in tree_json
# 따라가기: polars.expr.meta.ExprMetaNameSpace.undo_aliases
assert expr.meta.undo_aliases().meta.eq(add_expr)
# 따라가기: polars.expr.meta.ExprMetaNameSpace.pop
popped = expr.meta.pop()
assert len(popped) == 1 and popped[0].meta.eq(add_hand)

df1 = pl.DataFrame({"a": [1, 2, 3]})
df2 = pl.DataFrame({"a": [10.0, 20.0], "g": ["x", "y"]})
out1 = df1.select(expr)
out2 = df2.select(expr)
assert out1.columns == out2.columns == ["b"]
assert out1["b"].to_list() == [3, 5, 7]
assert out2["b"].to_list() == [21.0, 41.0]
assert out1.schema["b"] == pl.Int64 and out2.schema["b"] == pl.Float64
assert str(expr) == str(hand)

try:
    pl.DataFrame({"x": [1]}).select(expr)
    raise AssertionError
except pl.exceptions.ColumnNotFoundError:
    pass
