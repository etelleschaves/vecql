"""Unit and performance tests for the vectorized hash join operator."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
import pytest

from vecql.ast import BinaryOp, ColumnRef, Expr, Literal
from vecql.join import execute_hash_join, hash_key_columns
from vecql.types import (
    ColumnSchema,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
    TableSchema,
)


def _mini_eval(expr: Expr, chunk: DataChunk) -> ColumnVector:
    """Minimal self-contained expression evaluator for unit testing join.py independently."""
    if isinstance(expr, ColumnRef):
        return chunk.get_column(expr.qualified)
    if isinstance(expr, Literal):
        dt = expr.dtype or DataType.INT64
        return ColumnVector.constant(expr.value, dt, chunk.num_rows)
    if isinstance(expr, BinaryOp):
        lv = _mini_eval(expr.left, chunk)
        rv = _mini_eval(expr.right, chunk)
        l_null = lv.is_null()
        r_null = rv.is_null()
        out_null = l_null | r_null

        if expr.op == "AND":
            l_val = lv.data.astype(np.bool_, copy=False)
            r_val = rv.data.astype(np.bool_, copy=False)
            l_false = (~l_null) & (~l_val)
            r_false = (~r_null) & (~r_val)
            res = l_val & r_val
            null_m = out_null & (~(l_false | r_false))
            return ColumnVector(DataType.BOOL, res, null_mask=null_m)

        if expr.op == "OR":
            l_val = lv.data.astype(np.bool_, copy=False)
            r_val = rv.data.astype(np.bool_, copy=False)
            l_true = (~l_null) & l_val
            r_true = (~r_null) & r_val
            res = l_true | r_true
            null_m = out_null & (~res)
            return ColumnVector(DataType.BOOL, res, null_mask=null_m)

        ld = lv.decode().data
        rd = rv.decode().data
        if expr.op == "+":
            dt = DataType.FLOAT64 if (lv.dtype is DataType.FLOAT64 or rv.dtype is DataType.FLOAT64) else DataType.INT64
            return ColumnVector(dt, (ld + rd).astype(dt.numpy_dtype), null_mask=out_null)
        if expr.op == "=":
            return ColumnVector(DataType.BOOL, np.asarray(ld == rd, dtype=np.bool_), null_mask=out_null)
        if expr.op == "!=":
            return ColumnVector(DataType.BOOL, np.asarray(ld != rd, dtype=np.bool_), null_mask=out_null)
        if expr.op == "<":
            return ColumnVector(DataType.BOOL, np.asarray(ld < rd, dtype=np.bool_), null_mask=out_null)
        if expr.op == "<=":
            return ColumnVector(DataType.BOOL, np.asarray(ld <= rd, dtype=np.bool_), null_mask=out_null)
        if expr.op == ">":
            return ColumnVector(DataType.BOOL, np.asarray(ld > rd, dtype=np.bool_), null_mask=out_null)
        if expr.op == ">=":
            return ColumnVector(DataType.BOOL, np.asarray(ld >= rd, dtype=np.bool_), null_mask=out_null)
    raise NotImplementedError(f"Unsupported expr in _mini_eval: {expr}")


def _make_chunk(spec: dict[str, tuple[DataType, list[Any]]]) -> DataChunk:
    cols = {name: ColumnVector.from_pylist(vals, dt) for name, (dt, vals) in spec.items()}
    return DataChunk(columns=cols, column_names=list(spec.keys()))


def _collect_rows(chunks: list[DataChunk]) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for c in chunks:
        rows.extend(c.to_rows())
    return rows


# ---------------------------------------------------------------------------
# hash_key_columns tests
# ---------------------------------------------------------------------------


def test_hash_key_columns_null_mask_and_determinism() -> None:
    v1 = ColumnVector.from_pylist([1, None, 3, 1], DataType.INT64)
    v2 = ColumnVector.from_pylist(["a", "b", None, "a"], DataType.STRING)

    hashes, valid = hash_key_columns([v1, v2])
    assert hashes.dtype == np.uint64
    assert valid.dtype == np.bool_
    assert valid.tolist() == [True, False, False, True]
    assert hashes[0] == hashes[3]
    assert hashes[1] == 0
    assert hashes[2] == 0


def test_hash_key_columns_cross_type_numeric_and_signed_zero() -> None:
    vi = ColumnVector.from_pylist([-42, 0, 1, 1000], DataType.INT64)
    vf = ColumnVector.from_pylist([-42.0, -0.0, 1.0, 1000.0], DataType.FLOAT64)

    hi, mi = hash_key_columns([vi])
    hf, mf = hash_key_columns([vf])
    assert mi.all() and mf.all()
    assert np.array_equal(hi, hf)


def test_hash_key_columns_dict_encoded_matches_flat_string() -> None:
    flat = ColumnVector.from_pylist(["Manhattan", None, "Queens", "Manhattan"], DataType.STRING)
    dict_vec = ColumnVector(
        dtype=DataType.STRING,
        data=np.array([1, 0, 2, 1], dtype=np.int32),
        null_mask=np.array([False, True, False, False], dtype=np.bool_),
        dictionary=np.array(["Bronx", "Manhattan", "Queens"], dtype=object),
    )

    h_flat, m_flat = hash_key_columns([flat])
    h_dict, m_dict = hash_key_columns([dict_vec])
    assert np.array_equal(m_flat, m_dict)
    assert np.array_equal(h_flat, h_dict)


def test_hash_key_columns_order_sensitive_and_edge_cases() -> None:
    a = ColumnVector.from_pylist([1, 2], DataType.INT64)
    b = ColumnVector.from_pylist([2, 1], DataType.INT64)
    hab, _ = hash_key_columns([a, b])
    assert hab[0] != hab[1]

    empty_h, empty_m = hash_key_columns([])
    assert len(empty_h) == 0 and len(empty_m) == 0

    zero_v = ColumnVector.from_pylist([], DataType.INT64)
    zh, zm = hash_key_columns([zero_v])
    assert len(zh) == 0 and len(zm) == 0

    with pytest.raises(ExecutionError):
        hash_key_columns([a, ColumnVector.from_pylist([1], DataType.INT64)])


# ---------------------------------------------------------------------------
# INNER join tests (build_side="right" and build_side="left")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build_side", ["right", "left"])
def test_inner_join_both_build_sides_same_schema_and_rows(build_side: str) -> None:
    left_c1 = _make_chunk({"id": (DataType.INT64, [1, 2, 3]), "lval": (DataType.STRING, ["a", "b", "c"])})
    left_c2 = _make_chunk({"id": (DataType.INT64, [2, 4, None]), "lval": (DataType.STRING, ["b2", "d", "n"])})
    right_c1 = _make_chunk({"id": (DataType.INT64, [2, 3, None]), "rval": (DataType.INT64, [20, 30, 99])})
    right_c2 = _make_chunk({"id": (DataType.INT64, [5, 2]), "rval": (DataType.INT64, [50, 200])})

    stats = OperatorStats(operator="HashJoin")
    out = list(
        execute_hash_join(
            [left_c1, left_c2],
            [right_c1, right_c2],
            join_type="INNER",
            left_keys=[ColumnRef("id")],
            right_keys=[ColumnRef("id")],
            build_side=build_side,
            left_prefix="l",
            right_prefix="r",
            eval_fn=_mini_eval,
            stats=stats,
        )
    )

    assert len(out) > 0
    assert out[0].column_names == ["id", "lval", "r.id", "rval"]
    rows = _collect_rows(out)
    expected = [
        (2, "b", 2, 20),
        (2, "b", 2, 200),
        (3, "c", 3, 30),
        (2, "b2", 2, 20),
        (2, "b2", 2, 200),
    ]
    assert Counter(rows) == Counter(expected)
    assert stats.extra["build_side"] == build_side
    assert stats.extra["build_rows"] == (5 if build_side == "right" else 6)
    assert stats.rows_in == 11
    assert stats.rows_out == 5
    assert stats.chunks_out == len(out)
    assert stats.elapsed_ms >= 0.0


def test_inner_join_default_collision_naming_without_prefix() -> None:
    left = _make_chunk({"k": (DataType.INT64, [1, 2]), "x": (DataType.INT64, [10, 20])})
    right = _make_chunk({"k": (DataType.INT64, [1]), "x": (DataType.INT64, [100])})

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            eval_fn=_mini_eval,
        )
    )
    assert out[0].column_names == ["k", "x", "__right_k", "__right_x"]
    assert _collect_rows(out) == [(1, 10, 1, 100)]


def test_inner_join_with_selection_vector_chunks() -> None:
    left_full = _make_chunk({"id": (DataType.INT64, [1, 2, 3, 4]), "v": (DataType.INT64, [10, 20, 30, 40])})
    left_sel = left_full.select(np.array([1, 3], dtype=np.int32))  # ids 2, 4
    right_full = _make_chunk({"id": (DataType.INT64, [1, 2, 4, 5]), "w": (DataType.INT64, [100, 200, 400, 500])})
    right_sel = right_full.select(np.array([0, 2], dtype=np.int32))  # ids 1, 4

    out = list(
        execute_hash_join(
            [left_sel],
            [right_sel],
            join_type="INNER",
            left_keys=[ColumnRef("id")],
            right_keys=[ColumnRef("id")],
            right_prefix="r",
            eval_fn=_mini_eval,
        )
    )
    assert _collect_rows(out) == [(4, 40, 4, 400)]


# ---------------------------------------------------------------------------
# LEFT and RIGHT join tests
# ---------------------------------------------------------------------------


def test_left_join_unmatched_and_null_keys() -> None:
    left = _make_chunk({"id": (DataType.INT64, [1, 2, None, 3]), "lv": (DataType.STRING, ["a", "b", "c", "d"])})
    right = _make_chunk({"rid": (DataType.INT64, [2, 2, None, 9]), "rv": (DataType.FLOAT64, [2.5, 3.5, 0.0, 9.0])})

    stats = OperatorStats(operator="HashJoin")
    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="LEFT",
            left_keys=[ColumnRef("id")],
            right_keys=[ColumnRef("rid")],
            build_side="left",  # LEFT must override to build on right
            eval_fn=_mini_eval,
            stats=stats,
        )
    )
    assert stats.extra["build_side"] == "right"
    assert out[0].column_names == ["id", "lv", "rid", "rv"]
    rows = _collect_rows(out)
    expected = [
        (2, "b", 2, 2.5),
        (2, "b", 2, 3.5),
        (1, "a", None, None),
        (None, "c", None, None),
        (3, "d", None, None),
    ]
    assert Counter(rows) == Counter(expected)


def test_right_join_output_column_order_and_unmatched() -> None:
    left = _make_chunk({"lid": (DataType.INT64, [1, 2, None]), "lv": (DataType.STRING, ["a", "b", "n"])})
    right = _make_chunk({"rid": (DataType.INT64, [2, 3, None]), "rv": (DataType.INT64, [20, 30, 40])})

    stats = OperatorStats(operator="HashJoin")
    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="RIGHT",
            left_keys=[ColumnRef("lid")],
            right_keys=[ColumnRef("rid")],
            build_side="right",  # RIGHT must override to build on left
            eval_fn=_mini_eval,
            stats=stats,
        )
    )
    assert stats.extra["build_side"] == "left"
    assert out[0].column_names == ["lid", "lv", "rid", "rv"]
    rows = _collect_rows(out)
    expected = [
        (2, "b", 2, 20),
        (None, None, 3, 30),
        (None, None, None, 40),
    ]
    assert Counter(rows) == Counter(expected)


# ---------------------------------------------------------------------------
# SEMI, ANTI, and CROSS join tests
# ---------------------------------------------------------------------------


def test_semi_join_deduplicates_and_ignores_nulls() -> None:
    left = _make_chunk({"k": (DataType.INT64, [1, 2, 3, None]), "v": (DataType.STRING, ["a", "b", "c", "n"])})
    right = _make_chunk({"k": (DataType.INT64, [2, 2, 2, None, 9]), "rv": (DataType.INT64, [1, 2, 3, 4, 5])})

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="SEMI",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            eval_fn=_mini_eval,
        )
    )
    assert out[0].column_names == ["k", "v"]
    assert _collect_rows(out) == [(2, "b")]


def test_anti_join_includes_null_keys_and_unmatched() -> None:
    left = _make_chunk({"k": (DataType.INT64, [1, 2, 3, None]), "v": (DataType.STRING, ["a", "b", "c", "n"])})
    right = _make_chunk({"k": (DataType.INT64, [2, 2, None])})

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="ANTI",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            eval_fn=_mini_eval,
        )
    )
    assert out[0].column_names == ["k", "v"]
    assert Counter(_collect_rows(out)) == Counter([(1, "a"), (3, "c"), (None, "n")])


@pytest.mark.parametrize("build_side", ["right", "left"])
def test_cross_join_bounded_chunks(build_side: str) -> None:
    left = _make_chunk({"a": (DataType.INT64, [1, 2, 3])})
    right = _make_chunk({"b": (DataType.STRING, ["x", "y", "z", "w"])})

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="CROSS",
            left_keys=[],
            right_keys=[],
            build_side=build_side,
            chunk_size=5,
        )
    )
    assert all(c.num_rows <= 5 for c in out)
    assert out[0].column_names == ["a", "b"]
    expected = [(a, b) for a in [1, 2, 3] for b in ["x", "y", "z", "w"]]
    assert Counter(_collect_rows(out)) == Counter(expected)


# ---------------------------------------------------------------------------
# Multi-key, cross-type numeric, dictionary-string, and fanout tests
# ---------------------------------------------------------------------------


def test_multi_key_join_with_partial_nulls() -> None:
    left = _make_chunk(
        {
            "k1": (DataType.INT64, [1, 1, 2, 1, None]),
            "k2": (DataType.STRING, ["x", "y", "x", None, "x"]),
            "lv": (DataType.INT64, [10, 20, 30, 40, 50]),
        }
    )
    right = _make_chunk(
        {
            "rk1": (DataType.INT64, [1, 1, 2, 1, None]),
            "rk2": (DataType.STRING, ["x", "z", "x", None, "x"]),
            "rv": (DataType.INT64, [100, 200, 300, 400, 500]),
        }
    )

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("k1"), ColumnRef("k2")],
            right_keys=[ColumnRef("rk1"), ColumnRef("rk2")],
            eval_fn=_mini_eval,
        )
    )
    rows = _collect_rows(out)
    assert Counter(rows) == Counter([(1, "x", 10, 1, "x", 100), (2, "x", 30, 2, "x", 300)])


@pytest.mark.parametrize("build_side", ["right", "left"])
def test_cross_type_int64_float64_key_promotion(build_side: str) -> None:
    left = _make_chunk({"k": (DataType.INT64, [1, 2, 3, -5]), "lv": (DataType.STRING, ["a", "b", "c", "d"])})
    right = _make_chunk({"rk": (DataType.FLOAT64, [1.0, 2.5, 3.0, -5.0, float("nan")]), "rv": (DataType.INT64, [10, 25, 30, -50, 0])})

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("rk")],
            build_side=build_side,
            eval_fn=_mini_eval,
        )
    )
    rows = _collect_rows(out)
    expected = [
        (1, "a", 1.0, 10),
        (3, "c", 3.0, 30),
        (-5, "d", -5.0, -50),
    ]
    assert Counter(rows) == Counter(expected)


def test_dict_encoded_string_join() -> None:
    left_vec = ColumnVector(
        dtype=DataType.STRING,
        data=np.array([0, 1, 2, 0], dtype=np.int32),
        null_mask=np.array([False, False, True, False], dtype=np.bool_),
        dictionary=np.array(["Manhattan", "Brooklyn", "Queens"], dtype=object),
    )
    left = DataChunk(
        columns={"borough": left_vec, "trips": ColumnVector.from_pylist([10, 20, 30, 40], DataType.INT64)},
        column_names=["borough", "trips"],
    )
    right_vec = ColumnVector(
        dtype=DataType.STRING,
        data=np.array([1, 0], dtype=np.int32),
        dictionary=np.array(["Brooklyn", "Manhattan"], dtype=object),
    )
    right = DataChunk(
        columns={"bname": right_vec, "code": ColumnVector.from_pylist([100, 200], DataType.INT64)},
        column_names=["bname", "code"],
    )

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("borough")],
            right_keys=[ColumnRef("bname")],
            eval_fn=_mini_eval,
        )
    )
    expected = [
        ("Manhattan", 10, "Manhattan", 100),
        ("Brooklyn", 20, "Brooklyn", 200),
        ("Manhattan", 40, "Manhattan", 100),
    ]
    assert Counter(_collect_rows(out)) == Counter(expected)


def test_one_to_many_and_many_to_many_bounded_chunk_size() -> None:
    # 20 left rows with key 1 x 50 right rows with key 1 = 1000 matches, chunk_size=64
    left = _make_chunk(
        {
            "k": (DataType.INT64, [1] * 20 + [2] * 5),
            "lid": (DataType.INT64, list(range(25))),
        }
    )
    right = _make_chunk(
        {
            "k": (DataType.INT64, [1] * 50 + [2] * 3),
            "rid": (DataType.INT64, list(range(53))),
        }
    )

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            right_prefix="r",
            chunk_size=64,
            eval_fn=_mini_eval,
        )
    )
    assert all(0 < c.num_rows <= 64 for c in out)
    rows = _collect_rows(out)
    assert len(rows) == 20 * 50 + 5 * 3


def test_single_skewed_probe_row_exceeding_expand_limit() -> None:
    # Single probe row matching 1500 build rows with small chunk_size=128
    left = _make_chunk({"k": (DataType.INT64, [7])})
    right = _make_chunk({"k": (DataType.INT64, [7] * 1500), "idx": (DataType.INT64, list(range(1500)))})

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            right_prefix="r",
            chunk_size=128,
            eval_fn=_mini_eval,
        )
    )
    assert all(0 < c.num_rows <= 128 for c in out)
    rows = _collect_rows(out)
    assert len(rows) == 1500
    assert sorted(r[2] for r in rows) == list(range(1500))


# ---------------------------------------------------------------------------
# Empty input tests
# ---------------------------------------------------------------------------


def test_empty_inputs_all_join_types() -> None:
    left_schema = TableSchema((ColumnSchema("id", DataType.INT64), ColumnSchema("lv", DataType.STRING)))
    right_schema = TableSchema((ColumnSchema("id", DataType.INT64), ColumnSchema("rv", DataType.FLOAT64)))

    left_nonempty = _make_chunk({"id": (DataType.INT64, [1, 2]), "lv": (DataType.STRING, ["a", "b"])})
    right_nonempty = _make_chunk({"id": (DataType.INT64, [1, 2]), "rv": (DataType.FLOAT64, [1.5, 2.5])})
    left_empty = DataChunk.empty(left_schema)
    right_empty = DataChunk.empty(right_schema)

    # Empty right side
    for jt in ("INNER", "SEMI", "CROSS"):
        out = list(
            execute_hash_join(
                [left_nonempty],
                [right_empty],
                join_type=jt,
                left_keys=[] if jt == "CROSS" else [ColumnRef("id")],
                right_keys=[] if jt == "CROSS" else [ColumnRef("id")],
                eval_fn=_mini_eval,
            )
        )
        assert out == []

    left_out = list(
        execute_hash_join(
            [left_nonempty],
            [right_empty],
            join_type="LEFT",
            left_keys=[ColumnRef("id")],
            right_keys=[ColumnRef("id")],
            right_prefix="r",
            eval_fn=_mini_eval,
        )
    )
    assert left_out[0].column_names == ["id", "lv", "r.id", "rv"]
    assert _collect_rows(left_out) == [(1, "a", None, None), (2, "b", None, None)]

    anti_out = list(
        execute_hash_join(
            [left_nonempty],
            [right_empty],
            join_type="ANTI",
            left_keys=[ColumnRef("id")],
            right_keys=[ColumnRef("id")],
            eval_fn=_mini_eval,
        )
    )
    assert _collect_rows(anti_out) == [(1, "a"), (2, "b")]

    # Empty left side
    for jt in ("INNER", "LEFT", "SEMI", "ANTI", "CROSS"):
        out = list(
            execute_hash_join(
                [left_empty],
                [right_nonempty],
                join_type=jt,
                left_keys=[] if jt == "CROSS" else [ColumnRef("id")],
                right_keys=[] if jt == "CROSS" else [ColumnRef("id")],
                eval_fn=_mini_eval,
            )
        )
        assert out == []

    right_out = list(
        execute_hash_join(
            [left_empty],
            [right_nonempty],
            join_type="RIGHT",
            left_keys=[ColumnRef("id")],
            right_keys=[ColumnRef("id")],
            right_prefix="r",
            eval_fn=_mini_eval,
        )
    )
    assert right_out[0].column_names == ["id", "lv", "r.id", "rv"]
    assert _collect_rows(right_out) == [(None, None, 1, 1.5), (None, None, 2, 2.5)]


# ---------------------------------------------------------------------------
# Residual condition tests
# ---------------------------------------------------------------------------


def test_residual_condition_left_join_emits_null_when_all_candidates_fail() -> None:
    left = _make_chunk(
        {
            "k": (DataType.INT64, [1, 2, 3]),
            "lval": (DataType.INT64, [10, 10, 10]),
        }
    )
    right = _make_chunk(
        {
            "k": (DataType.INT64, [1, 1, 2, 2]),
            "rval": (DataType.INT64, [5, 20, 5, None]),
        }
    )
    # lval < rval:
    # - k=1: candidates (10, 5) fails, (10, 20) passes -> emit (1, 10, 1, 20)
    # - k=2: candidates (10, 5) fails, (10, NULL) fails -> ALL fail -> emit (2, 10, None, None)!
    # - k=3: no equi-match -> emit (3, 10, None, None)
    cond = BinaryOp("<", ColumnRef("lval"), ColumnRef("rval"))

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="LEFT",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            residual_condition=cond,
            right_prefix="r",
            eval_fn=_mini_eval,
        )
    )
    rows = _collect_rows(out)
    expected = [
        (1, 10, 1, 20),
        (2, 10, None, None),
        (3, 10, None, None),
    ]
    assert Counter(rows) == Counter(expected)


def test_residual_condition_right_semi_anti_and_qualified_names() -> None:
    left = _make_chunk({"k": (DataType.INT64, [1, 2]), "val": (DataType.INT64, [10, 50])})
    right = _make_chunk({"k": (DataType.INT64, [1, 1, 2]), "val": (DataType.INT64, [5, 20, 100])})
    # Qualified collision reference: l.val < r.val
    cond = BinaryOp("<", ColumnRef("val", "l"), ColumnRef("val", "r"))

    # SEMI: both k=1 (10 < 20) and k=2 (50 < 100) match once
    semi = list(
        execute_hash_join(
            [left],
            [right],
            join_type="SEMI",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            residual_condition=cond,
            left_prefix="l",
            right_prefix="r",
            eval_fn=_mini_eval,
        )
    )
    assert Counter(_collect_rows(semi)) == Counter([(1, 10), (2, 50)])

    # ANTI with flipped predicate l.val > r.val:
    # k=1 matches (10 > 5) so excluded; k=2 fails (50 > 100 is False) so INCLUDED!
    cond_gt = BinaryOp(">", ColumnRef("val", "l"), ColumnRef("val", "r"))
    anti = list(
        execute_hash_join(
            [left],
            [right],
            join_type="ANTI",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            residual_condition=cond_gt,
            left_prefix="l",
            right_prefix="r",
            eval_fn=_mini_eval,
        )
    )
    assert _collect_rows(anti) == [(2, 50)]

    # RIGHT with l.val > r.val:
    # right row (1, 5) matches left (1, 10); right rows (1, 20) and (2, 100) fail -> NULL on left!
    right_res = list(
        execute_hash_join(
            [left],
            [right],
            join_type="RIGHT",
            left_keys=[ColumnRef("k")],
            right_keys=[ColumnRef("k")],
            residual_condition=cond_gt,
            left_prefix="l",
            right_prefix="r",
            eval_fn=_mini_eval,
        )
    )
    expected_right = [
        (1, 10, 1, 5),
        (None, None, 1, 20),
        (None, None, 2, 100),
    ]
    assert Counter(_collect_rows(right_res)) == Counter(expected_right)


def test_cross_join_with_residual_condition() -> None:
    left = _make_chunk({"a": (DataType.INT64, [1, 2, 3])})
    right = _make_chunk({"b": (DataType.INT64, [2, 3])})
    cond = BinaryOp("<", ColumnRef("a"), ColumnRef("b"))

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="CROSS",
            left_keys=[],
            right_keys=[],
            residual_condition=cond,
            eval_fn=_mini_eval,
        )
    )
    assert Counter(_collect_rows(out)) == Counter([(1, 2), (1, 3), (2, 3)])


def test_forced_hash_collision_filtered_by_exact_key_equality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vecql.join as join_mod

    # Force every key to collide on the exact same 64-bit hash value
    monkeypatch.setattr(
        join_mod,
        "_mix64",
        lambda x: np.full(len(x), 0x123456789ABCDEF0, dtype=np.uint64),
    )

    left = _make_chunk(
        {
            "k1": (DataType.INT64, [1, 2, 3]),
            "k2": (DataType.STRING, ["a", "b", "c"]),
        }
    )
    right = _make_chunk(
        {
            "rk1": (DataType.INT64, [1, 2, 2]),
            "rk2": (DataType.STRING, ["z", "b", "c"]),
        }
    )

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("k1"), ColumnRef("k2")],
            right_keys=[ColumnRef("rk1"), ColumnRef("rk2")],
            eval_fn=_mini_eval,
        )
    )
    assert _collect_rows(out) == [(2, "b", 2, "b")]


def test_timestamp_and_bool_join_keys_and_validation_errors() -> None:
    left = _make_chunk(
        {
            "ts": (DataType.TIMESTAMP, [1_000_000, 2_000_000, None]),
            "flag": (DataType.BOOL, [True, False, True]),
        }
    )
    right = _make_chunk(
        {
            "rts": (DataType.TIMESTAMP, [1_000_000, 2_000_000]),
            "rflag": (DataType.BOOL, [True, True]),
        }
    )

    out = list(
        execute_hash_join(
            [left],
            [right],
            join_type="INNER",
            left_keys=[ColumnRef("ts"), ColumnRef("flag")],
            right_keys=[ColumnRef("rts"), ColumnRef("rflag")],
            eval_fn=_mini_eval,
        )
    )
    assert _collect_rows(out) == [(1_000_000, True, 1_000_000, True)]

    with pytest.raises(ExecutionError):
        list(
            execute_hash_join(
                [left], [right], join_type="FULL", left_keys=[], right_keys=[], eval_fn=_mini_eval
            )
        )
    with pytest.raises(ExecutionError):
        list(
            execute_hash_join(
                [left],
                [right],
                join_type="INNER",
                left_keys=[ColumnRef("ts")],
                right_keys=[],
                eval_fn=_mini_eval,
            )
        )
    with pytest.raises(ExecutionError):
        list(
            execute_hash_join(
                [left],
                [right],
                join_type="INNER",
                left_keys=[ColumnRef("ts")],
                right_keys=[ColumnRef("rts")],
                build_side="middle",
                eval_fn=_mini_eval,
            )
        )
    with pytest.raises(ExecutionError):
        list(
            execute_hash_join(
                [left],
                [right],
                join_type="INNER",
                left_keys=[ColumnRef("ts")],
                right_keys=[ColumnRef("rts")],
                chunk_size=0,
                eval_fn=_mini_eval,
            )
        )


def test_empty_iterables_zero_chunks_and_all_null_build_keys() -> None:
    left = _make_chunk({"id": (DataType.INT64, [1, 2])})
    right_all_null = _make_chunk({"rid": (DataType.INT64, [None, None]), "rv": (DataType.INT64, [10, 20])})

    # Zero-chunk iterables
    assert list(execute_hash_join([], [left], "INNER", [ColumnRef("id")], [ColumnRef("id")], eval_fn=_mini_eval)) == []
    assert list(execute_hash_join([left], [], "INNER", [ColumnRef("id")], [ColumnRef("id")], eval_fn=_mini_eval)) == []
    assert _collect_rows(
        list(execute_hash_join([left], [], "ANTI", [ColumnRef("id")], [ColumnRef("id")], eval_fn=_mini_eval))
    ) == [(1,), (2,)]

    # All-NULL build keys: INNER/SEMI yield nothing, LEFT yields NULL right, ANTI yields all left
    assert list(execute_hash_join([left], [right_all_null], "INNER", [ColumnRef("id")], [ColumnRef("rid")], eval_fn=_mini_eval)) == []
    assert list(execute_hash_join([left], [right_all_null], "SEMI", [ColumnRef("id")], [ColumnRef("rid")], eval_fn=_mini_eval)) == []
    assert _collect_rows(
        list(execute_hash_join([left], [right_all_null], "LEFT", [ColumnRef("id")], [ColumnRef("rid")], eval_fn=_mini_eval))
    ) == [(1, None, None), (2, None, None)]
    assert _collect_rows(
        list(execute_hash_join([left], [right_all_null], "ANTI", [ColumnRef("id")], [ColumnRef("rid")], eval_fn=_mini_eval))
    ) == [(1,), (2,)]


# ---------------------------------------------------------------------------
# Performance sanity test (100K rows < 0.5s)
# ---------------------------------------------------------------------------


def test_100k_star_schema_join_performance() -> None:
    rng = np.random.default_rng(42)
    n_fact = 100_000
    n_dim = 265

    # Build fact table in 4096-row chunks (simulating Parquet row-group batches)
    fact_keys = rng.integers(1, n_dim + 1, size=n_fact, dtype=np.int64)
    fact_amounts = rng.uniform(5.0, 100.0, size=n_fact).astype(np.float64)
    fact_chunks = [
        DataChunk(
            columns={
                "PULocationID": ColumnVector(DataType.INT64, fact_keys[i : i + 4096]),
                "fare_amount": ColumnVector(DataType.FLOAT64, fact_amounts[i : i + 4096]),
            },
            column_names=["PULocationID", "fare_amount"],
        )
        for i in range(0, n_fact, 4096)
    ]

    dim_ids = np.arange(1, n_dim + 1, dtype=np.int64)
    dim_zones = np.array([f"Zone_{i}" for i in range(1, n_dim + 1)], dtype=object)
    dim_chunk = DataChunk(
        columns={
            "LocationID": ColumnVector(DataType.INT64, dim_ids),
            "Zone": ColumnVector(DataType.STRING, dim_zones),
        },
        column_names=["LocationID", "Zone"],
    )

    stats = OperatorStats(operator="HashJoin")
    t0 = time.perf_counter()
    out_chunks = list(
        execute_hash_join(
            fact_chunks,
            [dim_chunk],
            join_type="INNER",
            left_keys=[ColumnRef("PULocationID")],
            right_keys=[ColumnRef("LocationID")],
            build_side="right",
            eval_fn=_mini_eval,
            stats=stats,
        )
    )
    elapsed = time.perf_counter() - t0

    total_rows = sum(c.num_rows for c in out_chunks)
    assert total_rows == n_fact
    assert stats.rows_out == n_fact
    assert stats.rows_in == n_fact + n_dim
    assert elapsed < 0.5, f"100K star-schema join took {elapsed:.3f}s (expected < 0.5s)"

    # Also test 100K x 100K 1-to-1 join (< 0.5s)
    perm = rng.permutation(n_fact).astype(np.int64)
    left_100k = DataChunk(
        columns={
            "id": ColumnVector(DataType.INT64, np.arange(n_fact, dtype=np.int64)),
            "v": ColumnVector(DataType.INT64, np.arange(n_fact, dtype=np.int64) * 2),
        },
        column_names=["id", "v"],
    )
    right_100k = DataChunk(
        columns={
            "rid": ColumnVector(DataType.INT64, perm),
            "w": ColumnVector(DataType.INT64, perm + 10),
        },
        column_names=["rid", "w"],
    )

    t1 = time.perf_counter()
    out_100k = list(
        execute_hash_join(
            [left_100k],
            [right_100k],
            join_type="INNER",
            left_keys=[ColumnRef("id")],
            right_keys=[ColumnRef("rid")],
            build_side="right",
            eval_fn=_mini_eval,
        )
    )
    elapsed_100k = time.perf_counter() - t1
    assert sum(c.num_rows for c in out_100k) == n_fact
    assert elapsed_100k < 0.5, f"100K x 100K join took {elapsed_100k:.3f}s (expected < 0.5s)"
