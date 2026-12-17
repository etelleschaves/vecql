"""Comprehensive tests for vectorized expression evaluation, 3VL, and zone-map pruning."""

from __future__ import annotations

import random
from datetime import datetime

import duckdb
import numpy as np
import pyarrow as pa
import pytest

from vecql.ast import (
    AggregateCall,
    Between,
    BinaryOp,
    CaseWhen,
    Cast,
    ColumnRef,
    Expr,
    FuncCall,
    InList,
    IsNull,
    Like,
    Literal,
    OrderByItem,
    Star,
    UnaryOp,
    WindowCall,
)
from vecql.expr import (
    can_prune_row_group,
    eval_expr,
    eval_filter,
    parse_timestamp_us,
    referenced_bare_columns,
    referenced_columns,
)
from vecql.types import ColumnVector, DataChunk, DataType, ExecutionError, ZoneMap


def _make_chunk(**cols: tuple[list, DataType]) -> DataChunk:
    vectors = {name: ColumnVector.from_pylist(vals, dt) for name, (vals, dt) in cols.items()}
    return DataChunk(columns=vectors, column_names=list(cols.keys()))


def _make_dict_str_vec(values: list[str | None]) -> ColumnVector:
    arr = pa.array(values, type=pa.string()).dictionary_encode()
    vec = ColumnVector.from_arrow(arr, DataType.STRING)
    assert vec.is_dict_encoded
    return vec


# ---------------------------------------------------------------------------
# 1. Literals, ColumnRef, and Selection Vectors
# ---------------------------------------------------------------------------


def test_literals_and_column_ref_case_insensitive_and_qualified() -> None:
    chunk = _make_chunk(
        Amount=([10, 20, None], DataType.INT64),
        Name=(["alice", "bob", "carol"], DataType.STRING),
    )
    assert eval_expr(Literal(42), chunk).to_pylist() == [42, 42, 42]
    assert eval_expr(Literal(3.5), chunk).to_pylist() == [3.5, 3.5, 3.5]
    assert eval_expr(Literal(True), chunk).to_pylist() == [True, True, True]
    assert eval_expr(Literal("hi"), chunk).to_pylist() == ["hi", "hi", "hi"]
    null_vec = eval_expr(Literal(None), chunk)
    assert null_vec.to_pylist() == [None, None, None]

    # Case-insensitive and qualified lookup
    assert eval_expr(ColumnRef("amount"), chunk).to_pylist() == [10, 20, None]
    assert eval_expr(ColumnRef("AMOUNT", table="orders"), chunk).to_pylist() == [10, 20, None]

    # Bare column matching uniquely suffixed qualified column in joined chunk
    joined = _make_chunk(**{"t1.id": ([1, 2], DataType.INT64), "t2.val": ([9, 8], DataType.INT64)})
    assert eval_expr(ColumnRef("id"), joined).to_pylist() == [1, 2]
    assert eval_expr(ColumnRef("val"), joined).to_pylist() == [9, 8]


def test_selection_vector_and_late_materialization() -> None:
    chunk = _make_chunk(
        x=([1, 2, 3, 4, 5, None], DataType.INT64),
        y=([10, 20, 30, 40, 50, 60], DataType.INT64),
    )
    # First filter: x >= 2 -> indices [1, 2, 3, 4] (NULL row 5 excluded)
    f1 = eval_filter(BinaryOp(">=", ColumnRef("x"), Literal(2)), chunk)
    assert f1.selection is not None
    assert f1.num_rows == 4
    # Zero-copy check: underlying array buffer is shared
    assert f1.columns["x"].data is chunk.columns["x"].data
    assert f1.columns["y"].data is chunk.columns["y"].data

    # Evaluate expression on selected chunk -> length == num_rows == 4
    res = eval_expr(BinaryOp("+", ColumnRef("x"), ColumnRef("y")), f1)
    assert len(res) == 4
    assert res.to_pylist() == [22, 33, 44, 55]

    # Chained filter: y <= 40 -> composes selection to [1, 2, 3]
    f2 = eval_filter(BinaryOp("<=", ColumnRef("y"), Literal(40)), f1)
    assert f2.num_rows == 3
    assert f2.columns["x"].data is chunk.columns["x"].data
    assert f2.to_dicts() == [
        {"x": 2, "y": 20},
        {"x": 3, "y": 30},
        {"x": 4, "y": 40},
    ]

    # Filter matching 0 rows -> empty selection
    f3 = eval_filter(BinaryOp(">", ColumnRef("x"), Literal(100)), f2)
    assert f3.num_rows == 0
    empty_expr = eval_expr(BinaryOp("+", ColumnRef("x"), Literal(1)), f3)
    assert len(empty_expr) == 0
    assert empty_expr.dtype is DataType.INT64


# ---------------------------------------------------------------------------
# 2. Full 3VL Truth Tables (NOT, AND, OR)
# ---------------------------------------------------------------------------


def test_3vl_truth_tables() -> None:
    # All 9 combinations of (T, F, N) x (T, F, N)
    a_vals = [True, True, True, False, False, False, None, None, None]
    b_vals = [True, False, None, True, False, None, True, False, None]
    chunk = _make_chunk(a=(a_vals, DataType.BOOL), b=(b_vals, DataType.BOOL))

    and_res = eval_expr(BinaryOp("AND", ColumnRef("a"), ColumnRef("b")), chunk)
    assert and_res.dtype is DataType.BOOL
    assert and_res.to_pylist() == [
        True,
        False,
        None,
        False,
        False,
        False,
        None,
        False,
        None,
    ]

    or_res = eval_expr(BinaryOp("OR", ColumnRef("a"), ColumnRef("b")), chunk)
    assert or_res.dtype is DataType.BOOL
    assert or_res.to_pylist() == [
        True,
        True,
        True,
        True,
        False,
        None,
        True,
        None,
        None,
    ]

    not_res = eval_expr(UnaryOp("NOT", ColumnRef("a")), chunk)
    assert not_res.dtype is DataType.BOOL
    assert not_res.to_pylist() == [False, False, False, True, True, True, None, None, None]

    # Untyped NULL literal in 3VL
    assert eval_expr(BinaryOp("AND", Literal(False), Literal(None)), chunk).to_pylist() == [False] * 9
    assert eval_expr(BinaryOp("AND", Literal(True), Literal(None)), chunk).to_pylist() == [None] * 9
    assert eval_expr(BinaryOp("OR", Literal(True), Literal(None)), chunk).to_pylist() == [True] * 9
    assert eval_expr(BinaryOp("OR", Literal(False), Literal(None)), chunk).to_pylist() == [None] * 9
    assert eval_expr(UnaryOp("NOT", Literal(None)), chunk).to_pylist() == [None] * 9


# ---------------------------------------------------------------------------
# 3. Arithmetic, Division by Zero, Modulo, String Concat
# ---------------------------------------------------------------------------


def test_arithmetic_promotion_div_zero_and_modulo() -> None:
    chunk = _make_chunk(
        i=([10, -7, 7, 5, None], DataType.INT64),
        j=([4, 3, -3, 0, 2], DataType.INT64),
        f=([2.5, 1.0, 2.0, 0.0, 4.0], DataType.FLOAT64),
    )

    add_ii = eval_expr(BinaryOp("+", ColumnRef("i"), ColumnRef("j")), chunk)
    assert add_ii.dtype is DataType.INT64
    assert add_ii.to_pylist() == [14, -4, 4, 5, None]

    add_if = eval_expr(BinaryOp("+", ColumnRef("i"), ColumnRef("f")), chunk)
    assert add_if.dtype is DataType.FLOAT64
    assert add_if.to_pylist() == [12.5, -6.0, 9.0, 5.0, None]

    mul_if = eval_expr(BinaryOp("*", ColumnRef("i"), ColumnRef("f")), chunk)
    assert mul_if.dtype is DataType.FLOAT64
    assert mul_if.to_pylist() == [25.0, -7.0, 14.0, 0.0, None]

    # Division always FLOAT64; division by zero -> NULL
    div_ij = eval_expr(BinaryOp("/", ColumnRef("i"), ColumnRef("j")), chunk)
    assert div_ij.dtype is DataType.FLOAT64
    vals = div_ij.to_pylist()
    assert vals[0] == pytest.approx(2.5)
    assert vals[1] == pytest.approx(-7.0 / 3.0)
    assert vals[2] == pytest.approx(-7.0 / 3.0)
    assert vals[3] is None
    assert vals[4] is None

    # Modulo: SQL truncation toward zero (-7 % 3 == -1, 7 % -3 == 1), mod 0 -> NULL
    mod_ij = eval_expr(BinaryOp("%", ColumnRef("i"), ColumnRef("j")), chunk)
    assert mod_ij.dtype is DataType.INT64
    assert mod_ij.to_pylist() == [2, -1, 1, None, None]

    # Unary minus / plus
    assert eval_expr(UnaryOp("-", ColumnRef("i")), chunk).to_pylist() == [-10, 7, -7, -5, None]
    assert eval_expr(UnaryOp("+", ColumnRef("i")), chunk).to_pylist() == [10, -7, 7, 5, None]


def test_string_concat_flat_and_dict() -> None:
    dict_col = _make_dict_str_vec(["foo", "bar", None, "foo"])
    chunk = DataChunk(
        columns={
            "d": dict_col,
            "s": ColumnVector.from_pylist(["1", "2", "3", None], DataType.STRING),
            "n": ColumnVector.from_pylist([10, 20, 30, 40], DataType.INT64),
        },
        column_names=["d", "s", "n"],
    )
    # Dict + constant preserves dict encoding
    r1 = eval_expr(BinaryOp("||", ColumnRef("d"), Literal("_end")), chunk)
    assert r1.is_dict_encoded
    assert r1.to_pylist() == ["foo_end", "bar_end", None, "foo_end"]

    # Constant + dict preserves dict encoding
    r2 = eval_expr(BinaryOp("||", Literal("pre_"), ColumnRef("d")), chunk)
    assert r2.is_dict_encoded
    assert r2.to_pylist() == ["pre_foo", "pre_bar", None, "pre_foo"]

    # Column || column with NULLs
    r3 = eval_expr(BinaryOp("||", ColumnRef("d"), ColumnRef("s")), chunk)
    assert r3.to_pylist() == ["foo1", "bar2", None, None]

    # String || int coercion
    r4 = eval_expr(BinaryOp("||", ColumnRef("s"), ColumnRef("n")), chunk)
    assert r4.to_pylist() == ["110", "220", "330", None]


# ---------------------------------------------------------------------------
# 4. Comparisons (Numeric, Dict-Encoded String, Timestamp vs ISO String)
# ---------------------------------------------------------------------------


def test_dict_string_comparisons_without_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    dict_col = _make_dict_str_vec(["banana", "apple", None, "cherry", "apple"])
    chunk = DataChunk(columns={"fruit": dict_col}, column_names=["fruit"])

    # Ensure decode() is NEVER called during dict-vs-constant comparisons
    def _fail_decode(self: ColumnVector) -> ColumnVector:
        raise AssertionError("decode() should not be called for dict-vs-constant comparison")

    monkeypatch.setattr(ColumnVector, "decode", _fail_decode)

    eq = eval_expr(BinaryOp("=", ColumnRef("fruit"), Literal("apple")), chunk)
    ne = eval_expr(BinaryOp("!=", ColumnRef("fruit"), Literal("apple")), chunk)
    lt = eval_expr(BinaryOp("<", ColumnRef("fruit"), Literal("banana")), chunk)
    ge = eval_expr(BinaryOp(">=", ColumnRef("fruit"), Literal("banana")), chunk)
    # Reversed operand order: 'banana' <= fruit
    rev = eval_expr(BinaryOp("<=", Literal("banana"), ColumnRef("fruit")), chunk)
    miss = eval_expr(BinaryOp("=", ColumnRef("fruit"), Literal("missing")), chunk)

    monkeypatch.undo()
    assert eq.to_pylist() == [False, True, None, False, True]
    assert ne.to_pylist() == [True, False, None, True, False]
    assert lt.to_pylist() == [False, True, None, False, True]
    assert ge.to_pylist() == [True, False, None, True, False]
    assert rev.to_pylist() == [True, False, None, True, False]
    assert miss.to_pylist() == [False, False, None, False, False]


def test_timestamp_comparison_with_iso_strings() -> None:
    ts_vals = [
        parse_timestamp_us("2024-01-14 23:59:59"),
        parse_timestamp_us("2024-01-15 00:00:00"),
        parse_timestamp_us("2024-01-15 10:30:00"),
        None,
    ]
    chunk = _make_chunk(tpep_pickup_datetime=(ts_vals, DataType.TIMESTAMP))

    r1 = eval_expr(
        BinaryOp(">=", ColumnRef("tpep_pickup_datetime"), Literal("2024-01-15")),
        chunk,
    )
    assert r1.to_pylist() == [False, True, True, None]

    r2 = eval_expr(
        BinaryOp("<", Literal("2024-01-15 10:00:00"), ColumnRef("tpep_pickup_datetime")),
        chunk,
    )
    assert r2.to_pylist() == [False, False, True, None]


# ---------------------------------------------------------------------------
# 5. IS NULL, IN / NOT IN with 3VL, BETWEEN
# ---------------------------------------------------------------------------


def test_is_null_always_non_null_bool() -> None:
    chunk = _make_chunk(x=([1, None, 3, None], DataType.INT64))
    r_null = eval_expr(IsNull(ColumnRef("x"), negated=False), chunk)
    r_not = eval_expr(IsNull(ColumnRef("x"), negated=True), chunk)
    assert r_null.null_mask is None
    assert r_not.null_mask is None
    assert r_null.to_pylist() == [False, True, False, True]
    assert r_not.to_pylist() == [True, False, True, False]


def test_in_list_strict_3vl_and_dict() -> None:
    chunk = _make_chunk(
        x=([1, 2, None, -1], DataType.INT64),
        y=([1, 9, 5, -1], DataType.INT64),
    )

    # 1 IN (1, NULL) -> TRUE; 2 IN (1, NULL) -> NULL; NULL IN (1, NULL) -> NULL
    r_in_null = eval_expr(
        InList(ColumnRef("x"), (Literal(1), Literal(None)), negated=False), chunk
    )
    assert r_in_null.to_pylist() == [True, None, None, None]

    # 1 NOT IN (1, NULL) -> FALSE; 2 NOT IN (1, NULL) -> NULL; NULL NOT IN (1, NULL) -> NULL
    r_not_in_null = eval_expr(
        InList(ColumnRef("x"), (Literal(1), Literal(None)), negated=True), chunk
    )
    assert r_not_in_null.to_pylist() == [False, None, None, None]

    # No NULL in list + negative literal via UnaryOp
    r_in_neg = eval_expr(
        InList(ColumnRef("x"), (Literal(1), UnaryOp("-", Literal(1))), negated=False), chunk
    )
    assert r_in_neg.to_pylist() == [True, False, None, True]

    r_not_in = eval_expr(
        InList(ColumnRef("x"), (Literal(1), Literal(3)), negated=True), chunk
    )
    assert r_not_in.to_pylist() == [False, True, None, True]

    # Non-literal expression in IN list: x IN (y, NULL)
    r_dyn = eval_expr(
        InList(ColumnRef("x"), (ColumnRef("y"), Literal(None)), negated=False), chunk
    )
    assert r_dyn.to_pylist() == [True, None, None, True]

    # Empty IN list
    assert eval_expr(InList(ColumnRef("x"), (), negated=False), chunk).to_pylist() == [False] * 4
    assert eval_expr(InList(ColumnRef("x"), (), negated=True), chunk).to_pylist() == [True] * 4

    # Dictionary-encoded string IN list
    dchunk = DataChunk(
        columns={"c": _make_dict_str_vec(["a", "b", "c", None])},
        column_names=["c"],
    )
    assert eval_expr(
        InList(ColumnRef("c"), (Literal("a"), Literal("c")), negated=False), dchunk
    ).to_pylist() == [True, False, True, None]
    assert eval_expr(
        InList(ColumnRef("c"), (Literal("a"), Literal(None)), negated=True), dchunk
    ).to_pylist() == [False, None, None, None]


def test_between_with_3vl_nulls() -> None:
    chunk = _make_chunk(x=([5, 15, 25, None], DataType.INT64))
    assert eval_expr(
        Between(ColumnRef("x"), Literal(10), Literal(20), negated=False), chunk
    ).to_pylist() == [False, True, False, None]
    assert eval_expr(
        Between(ColumnRef("x"), Literal(10), Literal(20), negated=True), chunk
    ).to_pylist() == [True, False, True, None]

    # 5 BETWEEN 10 AND NULL -> (5 >= 10) AND (5 <= NULL) = FALSE AND NULL = FALSE!
    # 15 BETWEEN 10 AND NULL -> TRUE AND NULL = NULL!
    assert eval_expr(
        Between(ColumnRef("x"), Literal(10), Literal(None), negated=False), chunk
    ).to_pylist() == [False, None, None, None]
    assert eval_expr(
        Between(ColumnRef("x"), Literal(10), Literal(None), negated=True), chunk
    ).to_pylist() == [True, None, None, None]


# ---------------------------------------------------------------------------
# 6. LIKE / ILIKE
# ---------------------------------------------------------------------------


def test_like_fast_paths_regex_and_dict() -> None:
    vals = ["Hello World", "hello", "World", "a.b[0]", "line1\nline2", None]
    chunk = DataChunk(
        columns={
            "s": ColumnVector.from_pylist(vals, DataType.STRING),
            "d": _make_dict_str_vec(vals),
            "p": ColumnVector.from_pylist(["Hello%", "%llo", "W____", "a.b%", "%line2", "%"], DataType.STRING),
        },
        column_names=["s", "d", "p"],
    )

    # Prefix, suffix, substring, exact, wildcard-only, regex-char escape, single-char '_', newline
    assert eval_expr(Like(ColumnRef("s"), Literal("Hello%")), chunk).to_pylist() == [
        True, False, False, False, False, None
    ]
    assert eval_expr(Like(ColumnRef("s"), Literal("hello%"), case_insensitive=True), chunk).to_pylist() == [
        True, True, False, False, False, None
    ]
    assert eval_expr(Like(ColumnRef("s"), Literal("%World")), chunk).to_pylist() == [
        True, False, True, False, False, None
    ]
    assert eval_expr(Like(ColumnRef("s"), Literal("%llo%")), chunk).to_pylist() == [
        True, True, False, False, False, None
    ]
    assert eval_expr(Like(ColumnRef("s"), Literal("a.b[0]")), chunk).to_pylist() == [
        False, False, False, True, False, None
    ]
    assert eval_expr(Like(ColumnRef("s"), Literal("_____")), chunk).to_pylist() == [
        False, True, True, False, False, None
    ]
    assert eval_expr(Like(ColumnRef("s"), Literal("line1_line2")), chunk).to_pylist() == [
        False, False, False, False, True, None
    ]
    assert eval_expr(Like(ColumnRef("s"), Literal("%")), chunk).to_pylist() == [
        True, True, True, True, True, None
    ]
    assert eval_expr(Like(ColumnRef("d"), Literal("%world%"), case_insensitive=True, negated=True), chunk).to_pylist() == [
        False, True, False, True, True, None
    ]
    # Dynamic column pattern
    assert eval_expr(Like(ColumnRef("s"), ColumnRef("p")), chunk).to_pylist() == [
        True, True, True, True, True, None
    ]


# ---------------------------------------------------------------------------
# 7. CASE WHEN
# ---------------------------------------------------------------------------


def test_case_when_priority_null_condition_and_promotion() -> None:
    chunk = _make_chunk(x=([1, 5, 10, 20, None], DataType.INT64))

    # Earlier WHEN wins (x=20 matches both >15 and >5); NULL condition treated as False; INT64+FLOAT64 -> FLOAT64
    expr = CaseWhen(
        whens=(
            (BinaryOp(">", ColumnRef("x"), Literal(15)), Literal(100.5)),
            (BinaryOp(">", ColumnRef("x"), Literal(5)), Literal(50)),
            (Literal(None), Literal(999)),
        ),
        else_expr=Literal(0),
    )
    res = eval_expr(expr, chunk)
    assert res.dtype is DataType.FLOAT64
    assert res.to_pylist() == [0.0, 0.0, 50.0, 100.5, 0.0]

    # Missing ELSE -> NULL for unmatched rows; untyped NULL branch does not break STRING dtype
    expr_no_else = CaseWhen(
        whens=(
            (BinaryOp("=", ColumnRef("x"), Literal(1)), Literal(None)),
            (BinaryOp("=", ColumnRef("x"), Literal(10)), Literal("ten")),
        ),
        else_expr=None,
    )
    res2 = eval_expr(expr_no_else, chunk)
    assert res2.dtype is DataType.STRING
    assert res2.to_pylist() == [None, None, "ten", None, None]


# ---------------------------------------------------------------------------
# 8. CAST
# ---------------------------------------------------------------------------


def test_cast_all_types_and_iso_timestamps() -> None:
    chunk = _make_chunk(
        i=([1, 0, -3, None], DataType.INT64),
        f=([1.5, 2.5, -1.9, None], DataType.FLOAT64),
        s=(["42", "-7", "0", None], DataType.STRING),
        ts_str=(
            ["2024-01-15", "2024-01-15 10:00:00", "2024-01-15T10:00:00.123456Z", None],
            DataType.STRING,
        ),
        b_str=(["true", "FALSE", "1", None], DataType.STRING),
    )

    assert eval_expr(Cast(ColumnRef("i"), DataType.FLOAT64), chunk).to_pylist() == [1.0, 0.0, -3.0, None]
    assert eval_expr(Cast(ColumnRef("i"), DataType.BOOL), chunk).to_pylist() == [True, False, True, None]
    assert eval_expr(Cast(ColumnRef("i"), DataType.STRING), chunk).to_pylist() == ["1", "0", "-3", None]
    assert eval_expr(Cast(ColumnRef("f"), DataType.INT64), chunk).to_pylist() == [2, 2, -2, None]
    assert eval_expr(Cast(ColumnRef("s"), DataType.INT64), chunk).to_pylist() == [42, -7, 0, None]
    assert eval_expr(Cast(ColumnRef("s"), DataType.FLOAT64), chunk).to_pylist() == [42.0, -7.0, 0.0, None]
    assert eval_expr(Cast(ColumnRef("b_str"), DataType.BOOL), chunk).to_pylist() == [True, False, True, None]

    ts_vec = eval_expr(Cast(ColumnRef("ts_str"), DataType.TIMESTAMP), chunk)
    assert ts_vec.dtype is DataType.TIMESTAMP
    assert ts_vec.to_pylist() == [
        parse_timestamp_us("2024-01-15 00:00:00"),
        parse_timestamp_us("2024-01-15 10:00:00"),
        parse_timestamp_us("2024-01-15 10:00:00.123456"),
        None,
    ]
    # Round-trip TIMESTAMP -> STRING
    ts_back = eval_expr(Cast(Cast(ColumnRef("ts_str"), DataType.TIMESTAMP), DataType.STRING), chunk)
    assert ts_back.to_pylist() == [
        "2024-01-15 00:00:00",
        "2024-01-15 10:00:00",
        "2024-01-15 10:00:00.123456",
        None,
    ]

    # Invalid string cast raises ExecutionError
    bad_chunk = _make_chunk(s=(["not_a_number"], DataType.STRING))
    with pytest.raises(ExecutionError):
        eval_expr(Cast(ColumnRef("s"), DataType.INT64), bad_chunk)


# ---------------------------------------------------------------------------
# 9. Scalar Functions (COALESCE, NULLIF, Math, String, EXTRACT, DATE_TRUNC)
# ---------------------------------------------------------------------------


def test_coalesce_nullif_and_math_funcs() -> None:
    chunk = _make_chunk(
        a=([None, 2, None, 4], DataType.INT64),
        b=([10.5, 2.0, None, 9.0], DataType.FLOAT64),
        v=([-2.5, 2.5, 2.345, None], DataType.FLOAT64),
    )

    c_res = eval_expr(FuncCall("COALESCE", (Literal(None), ColumnRef("a"), ColumnRef("b"), Literal(0))), chunk)
    assert c_res.dtype is DataType.FLOAT64
    assert c_res.to_pylist() == [10.5, 2.0, 0.0, 4.0]

    nf_res = eval_expr(FuncCall("NULLIF", (ColumnRef("a"), Literal(2))), chunk)
    assert nf_res.to_pylist() == [None, None, None, 4]

    assert eval_expr(FuncCall("ABS", (ColumnRef("v"),)), chunk).to_pylist() == [2.5, 2.5, 2.345, None]
    assert eval_expr(FuncCall("ROUND", (ColumnRef("v"),)), chunk).to_pylist() == [-3.0, 3.0, 2.0, None]
    assert eval_expr(FuncCall("ROUND", (ColumnRef("v"), Literal(2))), chunk).to_pylist() == [-2.5, 2.5, 2.35, None]
    assert eval_expr(FuncCall("FLOOR", (ColumnRef("v"),)), chunk).to_pylist() == [-3.0, 2.0, 2.0, None]
    assert eval_expr(FuncCall("CEIL", (ColumnRef("v"),)), chunk).to_pylist() == [-2.0, 3.0, 3.0, None]
    assert eval_expr(FuncCall("CEILING", (ColumnRef("v"),)), chunk).to_pylist() == [-2.0, 3.0, 3.0, None]


def test_string_funcs_and_substr_1_indexed() -> None:
    chunk = DataChunk(
        columns={
            "s": ColumnVector.from_pylist(["AbCdEf", "hello", "", None], DataType.STRING),
            "d": _make_dict_str_vec(["AbCdEf", "hello", "", None]),
        },
        column_names=["s", "d"],
    )
    for col in ("s", "d"):
        assert eval_expr(FuncCall("LOWER", (ColumnRef(col),)), chunk).to_pylist() == [
            "abcdef", "hello", "", None
        ]
        assert eval_expr(FuncCall("UPPER", (ColumnRef(col),)), chunk).to_pylist() == [
            "ABCDEF", "HELLO", "", None
        ]
        assert eval_expr(FuncCall("LENGTH", (ColumnRef(col),)), chunk).to_pylist() == [6, 5, 0, None]
        # 1-indexed SUBSTR / SUBSTRING
        assert eval_expr(FuncCall("SUBSTR", (ColumnRef(col), Literal(1), Literal(3))), chunk).to_pylist() == [
            "AbC", "hel", "", None
        ]
        assert eval_expr(FuncCall("SUBSTRING", (ColumnRef(col), Literal(2))), chunk).to_pylist() == [
            "bCdEf", "ello", "", None
        ]
        assert eval_expr(FuncCall("SUBSTR", (ColumnRef(col), Literal(-2))), chunk).to_pylist() == [
            "Ef", "lo", "", None
        ]
        assert eval_expr(FuncCall("SUBSTR", (ColumnRef(col), Literal(0), Literal(3))), chunk).to_pylist() == [
            "Ab", "he", "", None
        ]


def test_extract_and_date_trunc_match_duckdb() -> None:
    iso_timestamps = [
        "1969-12-31 23:45:12",
        "1970-01-01 00:00:00",
        "2024-01-14 08:05:09",  # Sunday
        "2024-01-15 14:30:45",  # Monday
        "2024-05-17 23:59:59",  # Friday, Q2
        "2024-12-31 12:00:00",
        None,
    ]
    ts_us = [None if s is None else parse_timestamp_us(s) for s in iso_timestamps]
    chunk = _make_chunk(ts=(ts_us, DataType.TIMESTAMP))

    con = duckdb.connect()
    con.execute("CREATE TABLE t (ts TIMESTAMP)")
    for s in iso_timestamps:
        con.execute("INSERT INTO t VALUES (?)", [s])

    for part in ("YEAR", "MONTH", "DAY", "HOUR", "MINUTE", "SECOND", "DOW", "ISODOW", "DOY", "QUARTER"):
        got = eval_expr(FuncCall("EXTRACT", (Literal(part), ColumnRef("ts"))), chunk).to_pylist()
        expected = [row[0] for row in con.execute(f"SELECT EXTRACT({part} FROM ts) FROM t").fetchall()]
        assert got == expected, f"Mismatch for EXTRACT({part}): {got} != {expected}"

    for part in ("year", "quarter", "month", "week", "day", "hour", "minute", "second"):
        got_us = eval_expr(FuncCall("DATE_TRUNC", (Literal(part), ColumnRef("ts"))), chunk).to_pylist()
        expected_dt = [row[0] for row in con.execute(f"SELECT DATE_TRUNC('{part}', ts) FROM t").fetchall()]
        expected_us = [None if dt is None else parse_timestamp_us(dt) for dt in expected_dt]
        assert got_us == expected_us, f"Mismatch for DATE_TRUNC('{part}')"


# ---------------------------------------------------------------------------
# 10. Zone-Map Pruning Precision & Soundness
# ---------------------------------------------------------------------------


def test_zone_map_pruning_precision_all_ops() -> None:
    zms = {
        "Amount": ZoneMap(min_val=10, max_val=20, null_count=2, row_count=100),
        "ConstCol": ZoneMap(min_val=5, max_val=5, null_count=0, row_count=100),
        "AllNull": ZoneMap(min_val=None, max_val=None, null_count=100, row_count=100),
        "NoNull": ZoneMap(min_val=1, max_val=50, null_count=0, row_count=100),
        "Pickup_TS": ZoneMap(
            min_val=parse_timestamp_us("2024-01-10 00:00:00"),
            max_val=parse_timestamp_us("2024-01-20 00:00:00"),
            null_count=0,
            row_count=100,
        ),
        "Dt_TS": ZoneMap(
            min_val=datetime(2024, 1, 10, 0, 0, 0),
            max_val=datetime(2024, 1, 20, 0, 0, 0),
            null_count=0,
            row_count=100,
        ),
    }

    # Equality & inequality (case-insensitive & qualified)
    assert can_prune_row_group([BinaryOp("=", ColumnRef("amount"), Literal(9))], zms) is True
    assert can_prune_row_group([BinaryOp("=", ColumnRef("amount"), Literal(21))], zms) is True
    assert can_prune_row_group([BinaryOp("=", ColumnRef("amount", "t"), Literal(10))], zms) is False
    assert can_prune_row_group([BinaryOp("=", ColumnRef("amount"), Literal(20))], zms) is False
    assert can_prune_row_group([BinaryOp("!=", ColumnRef("constcol"), Literal(5))], zms) is True
    assert can_prune_row_group([BinaryOp("!=", ColumnRef("amount"), Literal(10))], zms) is False

    # Range comparisons & reversed operands
    assert can_prune_row_group([BinaryOp("<", ColumnRef("amount"), Literal(10))], zms) is True
    assert can_prune_row_group([BinaryOp("<", ColumnRef("amount"), Literal(11))], zms) is False
    assert can_prune_row_group([BinaryOp("<=", ColumnRef("amount"), Literal(9))], zms) is True
    assert can_prune_row_group([BinaryOp("<=", ColumnRef("amount"), Literal(10))], zms) is False
    assert can_prune_row_group([BinaryOp(">", ColumnRef("amount"), Literal(20))], zms) is True
    assert can_prune_row_group([BinaryOp(">", ColumnRef("amount"), Literal(19))], zms) is False
    assert can_prune_row_group([BinaryOp(">=", ColumnRef("amount"), Literal(21))], zms) is True
    assert can_prune_row_group([BinaryOp(">=", ColumnRef("amount"), Literal(20))], zms) is False
    assert can_prune_row_group([BinaryOp(">", Literal(10), ColumnRef("amount"))], zms) is True  # 10 > amount -> amount < 10
    assert can_prune_row_group([BinaryOp("<", ColumnRef("amount"), UnaryOp("-", Literal(5)))], zms) is True

    # BETWEEN / NOT BETWEEN
    assert can_prune_row_group([Between(ColumnRef("amount"), Literal(1), Literal(9))], zms) is True
    assert can_prune_row_group([Between(ColumnRef("amount"), Literal(21), Literal(30))], zms) is True
    assert can_prune_row_group([Between(ColumnRef("amount"), Literal(15), Literal(25))], zms) is False
    assert can_prune_row_group([Between(ColumnRef("amount"), Literal(5), Literal(25), negated=True)], zms) is True
    assert can_prune_row_group([Between(ColumnRef("amount"), Literal(12), Literal(25), negated=True)], zms) is False

    # IN / NOT IN
    assert can_prune_row_group([InList(ColumnRef("amount"), (Literal(1), Literal(5), Literal(25)))], zms) is True
    assert can_prune_row_group([InList(ColumnRef("amount"), (Literal(1), Literal(15), Literal(25)))], zms) is False
    assert can_prune_row_group([InList(ColumnRef("constcol"), (Literal(5), Literal(6)), negated=True)], zms) is True
    assert can_prune_row_group([InList(ColumnRef("amount"), (Literal(1), Literal(None)), negated=True)], zms) is True

    # IS NULL / IS NOT NULL
    assert can_prune_row_group([IsNull(ColumnRef("nonull"), negated=False)], zms) is True
    assert can_prune_row_group([IsNull(ColumnRef("amount"), negated=False)], zms) is False
    assert can_prune_row_group([IsNull(ColumnRef("allnull"), negated=True)], zms) is True
    assert can_prune_row_group([IsNull(ColumnRef("allnull"), negated=False)], zms) is False
    assert can_prune_row_group([BinaryOp("=", ColumnRef("allnull"), Literal(1))], zms) is True

    # AND / OR / NOT
    p_prune = BinaryOp(">", ColumnRef("amount"), Literal(100))
    p_keep = BinaryOp("=", ColumnRef("amount"), Literal(15))
    assert can_prune_row_group([BinaryOp("AND", p_prune, p_keep)], zms) is True
    assert can_prune_row_group([BinaryOp("OR", p_prune, p_keep)], zms) is False
    assert can_prune_row_group([BinaryOp("OR", p_prune, BinaryOp("<", ColumnRef("amount"), Literal(5)))], zms) is True
    assert can_prune_row_group([UnaryOp("NOT", BinaryOp(">=", ColumnRef("amount"), Literal(10)))], zms) is True

    # Timestamp zone maps with ISO string literals (both int64 us and datetime zone maps)
    for col_name in ("pickup_ts", "dt_ts"):
        assert can_prune_row_group([BinaryOp(">=", ColumnRef(col_name), Literal("2024-01-21"))], zms) is True
        assert can_prune_row_group([BinaryOp(">=", ColumnRef(col_name), Literal("2024-01-15"))], zms) is False
        assert can_prune_row_group([BinaryOp("<", ColumnRef(col_name), Literal("2024-01-10"))], zms) is True
        assert can_prune_row_group(
            [Between(ColumnRef(col_name), Literal("2024-01-15 00:00:00"), Literal("2024-01-15"))],
            zms,
        ) is False

    # Empty predicate list / unknown column never prunes
    assert can_prune_row_group([], zms) is False
    assert can_prune_row_group([BinaryOp("=", ColumnRef("unknown"), Literal(1))], zms) is False


def test_zone_map_pruning_soundness_randomized() -> None:
    """Randomized soundness oracle: if can_prune_row_group returns True, eval_filter MUST return 0 rows."""
    rng = random.Random(20240115)

    for _ in range(60):
        n = rng.randint(1, 30)
        mode = rng.choice(["mixed", "all_null", "no_null", "constant"])
        if mode == "all_null":
            xs: list[int | None] = [None] * n
        elif mode == "constant":
            v = rng.randint(-10, 10)
            xs = [v if rng.random() > 0.2 else None for _ in range(n)]
            if all(x is None for x in xs):
                xs[0] = v
        elif mode == "no_null":
            xs = [rng.randint(-10, 10) for _ in range(n)]
        else:
            xs = [None if rng.random() < 0.3 else rng.randint(-10, 10) for _ in range(n)]

        ys = [None if rng.random() < 0.3 else rng.randint(-10, 10) for _ in range(n)]
        chunk = _make_chunk(x=(xs, DataType.INT64), y=(ys, DataType.INT64))

        def _zm(vals: list[int | None]) -> ZoneMap:
            non_null = [v for v in vals if v is not None]
            return ZoneMap(
                min_val=min(non_null) if non_null else None,
                max_val=max(non_null) if non_null else None,
                null_count=len(vals) - len(non_null),
                row_count=len(vals),
            )

        zms = {"x": _zm(xs), "y": _zm(ys)}

        def _rand_atom() -> Expr:
            col = ColumnRef(rng.choice(["x", "y"]))
            kind = rng.choice(["cmp", "between", "in", "isnull"])
            if kind == "cmp":
                op = rng.choice(["=", "!=", "<", "<=", ">", ">="])
                lit = Literal(None if rng.random() < 0.15 else rng.randint(-15, 15))
                return BinaryOp(op, col, lit) if rng.random() < 0.7 else BinaryOp(op, lit, col)
            if kind == "between":
                lo = Literal(None if rng.random() < 0.15 else rng.randint(-15, 15))
                hi = Literal(None if rng.random() < 0.15 else rng.randint(-15, 15))
                return Between(col, lo, hi, negated=rng.random() < 0.5)
            if kind == "in":
                items = tuple(
                    Literal(None if rng.random() < 0.2 else rng.randint(-15, 15))
                    for _ in range(rng.randint(0, 4))
                )
                return InList(col, items, negated=rng.random() < 0.5)
            return IsNull(col, negated=rng.random() < 0.5)

        for _ in range(25):
            a = _rand_atom()
            b = _rand_atom()
            pred = rng.choice(
                [
                    a,
                    UnaryOp("NOT", a),
                    BinaryOp("AND", a, b),
                    BinaryOp("OR", a, b),
                    UnaryOp("NOT", BinaryOp("AND", a, b)),
                    UnaryOp("NOT", BinaryOp("OR", a, b)),
                ]
            )
            pruned = can_prune_row_group([pred], zms)
            if pruned:
                actual_rows = eval_filter(pred, chunk).num_rows
                assert actual_rows == 0, f"UNSOUND PRUNE! pred={pred}, zms={zms}, actual_rows={actual_rows}"


# ---------------------------------------------------------------------------
# 11. referenced_columns & referenced_bare_columns
# ---------------------------------------------------------------------------


def test_referenced_columns() -> None:
    expr = CaseWhen(
        whens=(
            (
                BinaryOp(
                    "AND",
                    Between(ColumnRef("a", "t1"), Literal(1), ColumnRef("b")),
                    InList(ColumnRef("c", "t2"), (Literal(1), ColumnRef("d"))),
                ),
                FuncCall("EXTRACT", (ColumnRef("YEAR"), ColumnRef("ts", "t1"))),
            ),
            (
                Like(ColumnRef("s"), Literal("%x%")),
                WindowCall(
                    func="SUM",
                    args=(ColumnRef("w"),),
                    partition_by=(ColumnRef("p", "t2"),),
                    order_by=(OrderByItem(ColumnRef("o")),),
                ),
            ),
        ),
        else_expr=AggregateCall("COUNT", (Star(), ColumnRef("agg"))),
    )
    assert referenced_columns(expr) == {
        "t1.a",
        "b",
        "t2.c",
        "d",
        "t1.ts",
        "s",
        "w",
        "t2.p",
        "o",
        "agg",
    }
    assert referenced_bare_columns(expr) == {
        "a",
        "b",
        "c",
        "d",
        "ts",
        "s",
        "w",
        "p",
        "o",
        "agg",
    }


def test_edge_cases_empty_dict_nan_zonemap_and_large_vectorized_batch() -> None:
    # All-null dictionary-encoded column (empty dictionary)
    all_null_dict = ColumnVector(
        dtype=DataType.STRING,
        data=np.zeros(3, dtype=np.int32),
        null_mask=np.ones(3, dtype=np.bool_),
        dictionary=np.empty(0, dtype=object),
    )
    chunk = DataChunk(columns={"d": all_null_dict}, column_names=["d"])
    assert eval_expr(BinaryOp("=", ColumnRef("d"), Literal("x")), chunk).to_pylist() == [None, None, None]
    assert eval_expr(BinaryOp("<", ColumnRef("d"), Literal("x")), chunk).to_pylist() == [None, None, None]
    assert eval_expr(Like(ColumnRef("d"), Literal("x%")), chunk).to_pylist() == [None, None, None]
    assert eval_expr(InList(ColumnRef("d"), (Literal("x"),)), chunk).to_pylist() == [None, None, None]
    assert eval_expr(FuncCall("LENGTH", (ColumnRef("d"),)), chunk).to_pylist() == [None, None, None]

    # NaN in zone map must never prune
    nan_zm = {"f": ZoneMap(min_val=float("nan"), max_val=10.0, null_count=0, row_count=10)}
    assert can_prune_row_group([BinaryOp("=", ColumnRef("f"), Literal(999.0))], nan_zm) is False

    # Dynamic SUBSTR and ROUND with column args
    dyn = _make_chunk(
        s=(["abcdef", "hello", None], DataType.STRING),
        st=([2, 1, 1], DataType.INT64),
        ln=([3, 2, 2], DataType.INT64),
        x=([1.2345, 9.8765, None], DataType.FLOAT64),
        d=([2, 1, 2], DataType.INT64),
    )
    assert eval_expr(FuncCall("SUBSTR", (ColumnRef("s"), ColumnRef("st"), ColumnRef("ln"))), dyn).to_pylist() == [
        "bcd", "he", None
    ]
    assert eval_expr(FuncCall("ROUND", (ColumnRef("x"), ColumnRef("d"))), dyn).to_pylist() == [
        1.23, 9.9, None
    ]

    # Vectorized 100k-row batch filter + arithmetic + EXTRACT
    n = 100_000
    arr_x = np.arange(n, dtype=np.int64)
    arr_ts = parse_timestamp_us("2024-01-01 00:00:00") + arr_x * 60_000_000  # 1 min steps
    big = DataChunk(
        columns={
            "x": ColumnVector(DataType.INT64, arr_x),
            "ts": ColumnVector(DataType.TIMESTAMP, arr_ts),
        },
        column_names=["x", "ts"],
    )
    filtered = eval_filter(
        BinaryOp(
            "AND",
            BinaryOp(">=", ColumnRef("x"), Literal(1000)),
            BinaryOp("<", ColumnRef("x"), Literal(2000)),
        ),
        big,
    )
    assert filtered.num_rows == 1000
    hrs = eval_expr(FuncCall("EXTRACT", (Literal("HOUR"), ColumnRef("ts"))), filtered)
    assert len(hrs) == 1000
    assert hrs.dtype is DataType.INT64
    assert hrs.data[0] == (1000 // 60) % 24

