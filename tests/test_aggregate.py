"""Thorough unit, property, parallel-merge, and performance tests for vecql.aggregate."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from vecql.aggregate import HashAggregateOperator, PartialAggState, execute_distinct
from vecql.ast import AggregateCall, BinaryOp, ColumnRef, Expr, Literal, Star
from vecql.types import (
    DEFAULT_CHUNK_SIZE,
    ColumnSchema,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
    TableSchema,
)


def _lite_eval(expr: Expr, chunk: DataChunk) -> ColumnVector:
    """Lightweight standalone expression evaluator (no dependency on vecql.expr)."""
    if isinstance(expr, ColumnRef):
        return chunk.get_column(expr.name)
    if isinstance(expr, Literal):
        dt = expr.dtype or DataType.INT64
        return ColumnVector.constant(expr.value, dt, chunk.num_rows)
    if isinstance(expr, BinaryOp):
        left = _lite_eval(expr.left, chunk)
        right = _lite_eval(expr.right, chunk)
        nm = None
        if left.null_mask is not None or right.null_mask is not None:
            nm = left.is_null() | right.is_null()
        if expr.op == "+":
            if left.dtype is DataType.FLOAT64 or right.dtype is DataType.FLOAT64:
                return ColumnVector(
                    DataType.FLOAT64,
                    left.data.astype(np.float64) + right.data.astype(np.float64),
                    null_mask=nm,
                )
            return ColumnVector(DataType.INT64, left.data + right.data, null_mask=nm)
        if expr.op == "*":
            if left.dtype is DataType.FLOAT64 or right.dtype is DataType.FLOAT64:
                return ColumnVector(
                    DataType.FLOAT64,
                    left.data.astype(np.float64) * right.data.astype(np.float64),
                    null_mask=nm,
                )
            return ColumnVector(DataType.INT64, left.data * right.data, null_mask=nm)
    raise NotImplementedError(f"Unsupported expr in _lite_eval: {expr}")


def _make_chunk(cols: dict[str, tuple[list[Any], DataType]]) -> DataChunk:
    col_vecs = {name: ColumnVector.from_pylist(vals, dt) for name, (vals, dt) in cols.items()}
    return DataChunk(columns=col_vecs, column_names=list(cols.keys()))


def _dict_string_vec(
    dictionary: list[str], codes: list[int], nulls: list[bool] | None = None
) -> ColumnVector:
    return ColumnVector(
        dtype=DataType.STRING,
        data=np.array(codes, dtype=np.int32),
        null_mask=np.array(nulls, dtype=np.bool_) if nulls is not None else None,
        dictionary=np.array(dictionary, dtype=object),
    )


def _rows_by_key(chunk: DataChunk, key_cols: list[str]) -> dict[tuple[Any, ...], dict[str, Any]]:
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in chunk.to_dicts():
        k = tuple(row[c] for c in key_cols)
        assert k not in out, f"Duplicate group key {k}"
        out[k] = row
    return out


# ---------------------------------------------------------------------------
# 1. Ungrouped aggregation tests
# ---------------------------------------------------------------------------


def test_ungrouped_all_aggregates_and_types() -> None:
    c1 = _make_chunk(
        {
            "i": ([10, 20, None, 20], DataType.INT64),
            "f": ([1.5, None, 2.5, 4.0], DataType.FLOAT64),
            "s": (["banana", None, "apple", "cherry"], DataType.STRING),
            "b": ([True, False, None, True], DataType.BOOL),
            "ts": ([1000, 3000, 2000, None], DataType.TIMESTAMP),
        }
    )
    c2 = _make_chunk(
        {
            "i": ([30, 10], DataType.INT64),
            "f": ([2.0, None], DataType.FLOAT64),
            "s": (["", "zebra"], DataType.STRING),
            "b": ([True, None], DataType.BOOL),
            "ts": ([500, 4000], DataType.TIMESTAMP),
        }
    )

    aggs = [
        (AggregateCall("COUNT", (Star(),)), "cnt_star"),
        (AggregateCall("COUNT", ()), "cnt_empty_args"),
        (AggregateCall("COUNT", (ColumnRef("i"),)), "cnt_i"),
        (AggregateCall("COUNT", (ColumnRef("i"),), distinct=True), "cnt_dist_i"),
        (AggregateCall("SUM", (ColumnRef("i"),)), "sum_i"),
        (AggregateCall("SUM", (ColumnRef("f"),)), "sum_f"),
        (AggregateCall("AVG", (ColumnRef("i"),)), "avg_i"),
        (AggregateCall("MIN", (ColumnRef("i"),)), "min_i"),
        (AggregateCall("MAX", (ColumnRef("i"),)), "max_i"),
        (AggregateCall("MIN", (ColumnRef("f"),)), "min_f"),
        (AggregateCall("MAX", (ColumnRef("f"),)), "max_f"),
        (AggregateCall("MIN", (ColumnRef("s"),)), "min_s"),
        (AggregateCall("MAX", (ColumnRef("s"),)), "max_s"),
        (AggregateCall("MIN", (ColumnRef("b"),)), "min_b"),
        (AggregateCall("MAX", (ColumnRef("b"),)), "max_b"),
        (AggregateCall("MIN", (ColumnRef("ts"),)), "min_ts"),
        (AggregateCall("MAX", (ColumnRef("ts"),)), "max_ts"),
        (AggregateCall("STDDEV", (ColumnRef("i"),)), "std_i"),
    ]
    stats = OperatorStats(operator="HashAggregate")
    op = HashAggregateOperator([], aggs, eval_fn=_lite_eval)
    res = DataChunk.concat(list(op.execute([c1, c2], stats=stats)))

    assert res.num_rows == 1
    assert stats.rows_in == 6
    assert stats.rows_out == 1
    assert stats.chunks_out == 1

    # Check exact DataTypes
    assert res.columns["cnt_star"].dtype is DataType.INT64
    assert res.columns["cnt_i"].dtype is DataType.INT64
    assert res.columns["cnt_dist_i"].dtype is DataType.INT64
    assert res.columns["sum_i"].dtype is DataType.INT64
    assert res.columns["sum_f"].dtype is DataType.FLOAT64
    assert res.columns["avg_i"].dtype is DataType.FLOAT64
    assert res.columns["min_i"].dtype is DataType.INT64
    assert res.columns["min_f"].dtype is DataType.FLOAT64
    assert res.columns["min_s"].dtype is DataType.STRING
    assert res.columns["min_b"].dtype is DataType.BOOL
    assert res.columns["min_ts"].dtype is DataType.TIMESTAMP
    assert res.columns["std_i"].dtype is DataType.FLOAT64

    row = res.to_dicts()[0]
    assert row["cnt_star"] == 6
    assert row["cnt_empty_args"] == 6
    assert row["cnt_i"] == 5
    assert row["cnt_dist_i"] == 3  # {10, 20, 30}
    assert row["sum_i"] == 90
    assert row["sum_f"] == pytest.approx(10.0)
    assert row["avg_i"] == pytest.approx(18.0)
    assert row["min_i"] == 10
    assert row["max_i"] == 30
    assert row["min_f"] == pytest.approx(1.5)
    assert row["max_f"] == pytest.approx(4.0)
    assert row["min_s"] == ""  # empty string < "apple"
    assert row["max_s"] == "zebra"
    assert row["min_b"] is False
    assert row["max_b"] is True
    assert row["min_ts"] == 500
    assert row["max_ts"] == 4000
    expected_std = float(np.std([10, 20, 20, 30, 10], ddof=1))
    assert row["std_i"] == pytest.approx(expected_std, rel=1e-12)


def test_ungrouped_all_null_values() -> None:
    chunk = _make_chunk(
        {
            "x": ([None, None, None], DataType.INT64),
            "y": ([None, None, None], DataType.FLOAT64),
            "s": ([None, None, None], DataType.STRING),
        }
    )
    aggs = [
        (AggregateCall("COUNT", (Star(),)), "cnt_star"),
        (AggregateCall("COUNT", (ColumnRef("x"),)), "cnt_x"),
        (AggregateCall("COUNT", (ColumnRef("x"),), distinct=True), "cnt_dist_x"),
        (AggregateCall("SUM", (ColumnRef("x"),)), "sum_x"),
        (AggregateCall("SUM", (ColumnRef("y"),)), "sum_y"),
        (AggregateCall("AVG", (ColumnRef("x"),)), "avg_x"),
        (AggregateCall("MIN", (ColumnRef("s"),)), "min_s"),
        (AggregateCall("MAX", (ColumnRef("s"),)), "max_s"),
        (AggregateCall("STDDEV", (ColumnRef("y"),)), "std_y"),
    ]
    op = HashAggregateOperator([], aggs, eval_fn=_lite_eval)
    res = DataChunk.concat(list(op.execute([chunk])))
    assert res.num_rows == 1
    row = res.to_dicts()[0]
    assert row["cnt_star"] == 3
    assert row["cnt_x"] == 0
    assert row["cnt_dist_x"] == 0
    assert row["sum_x"] is None
    assert row["sum_y"] is None
    assert row["avg_x"] is None
    assert row["min_s"] is None
    assert row["max_s"] is None
    assert row["std_y"] is None
    assert res.columns["sum_x"].dtype is DataType.INT64
    assert res.columns["sum_y"].dtype is DataType.FLOAT64
    assert res.columns["min_s"].dtype is DataType.STRING


def test_empty_input_ungrouped_vs_grouped() -> None:
    schema = TableSchema(
        (
            ColumnSchema("g", DataType.STRING),
            ColumnSchema("x", DataType.INT64),
            ColumnSchema("y", DataType.FLOAT64),
        )
    )
    empty_chunk = DataChunk.empty(schema)
    aggs = [
        (AggregateCall("COUNT", (Star(),)), "cnt_star"),
        (AggregateCall("COUNT", (ColumnRef("x"),)), "cnt_x"),
        (AggregateCall("COUNT", (ColumnRef("x"),), distinct=True), "cnt_dist"),
        (AggregateCall("SUM", (ColumnRef("x"),)), "sum_x"),
        (AggregateCall("SUM", (ColumnRef("y"),)), "sum_y"),
        (AggregateCall("AVG", (ColumnRef("x"),)), "avg_x"),
        (AggregateCall("MIN", (ColumnRef("x"),)), "min_x"),
        (AggregateCall("MAX", (ColumnRef("y"),)), "max_y"),
        (AggregateCall("STDDEV", (ColumnRef("x"),)), "std_x"),
    ]

    # Ungrouped with 0-row schema chunk -> emits 1 row with preserved types
    op_ungrouped = HashAggregateOperator([], aggs, eval_fn=_lite_eval)
    res_empty_schema = DataChunk.concat(list(op_ungrouped.execute([empty_chunk])))
    assert res_empty_schema.num_rows == 1
    row = res_empty_schema.to_dicts()[0]
    assert row["cnt_star"] == 0
    assert row["cnt_x"] == 0
    assert row["cnt_dist"] == 0
    assert row["sum_x"] is None
    assert row["sum_y"] is None
    assert row["avg_x"] is None
    assert row["min_x"] is None
    assert row["max_x"] if "max_x" in row else row["max_y"] is None
    assert row["std_x"] is None
    assert res_empty_schema.columns["sum_x"].dtype is DataType.INT64
    assert res_empty_schema.columns["sum_y"].dtype is DataType.FLOAT64

    # Ungrouped with truly zero chunks -> still emits 1 row!
    res_no_chunks = DataChunk.concat(list(op_ungrouped.execute([])))
    assert res_no_chunks.num_rows == 1
    row2 = res_no_chunks.to_dicts()[0]
    assert row2["cnt_star"] == 0
    assert row2["cnt_x"] == 0
    assert row2["cnt_dist"] == 0
    assert row2["sum_x"] is None
    assert row2["avg_x"] is None
    assert row2["std_x"] is None

    # Grouped with 0-row schema chunk -> emits 0 rows with schema preserved
    op_grouped = HashAggregateOperator(
        [(ColumnRef("g"), "g")], aggs, eval_fn=_lite_eval
    )
    res_g_empty = DataChunk.concat(list(op_grouped.execute([empty_chunk])))
    assert res_g_empty.num_rows == 0
    assert res_g_empty.column_names[0] == "g"
    assert res_g_empty.columns["g"].dtype is DataType.STRING
    assert res_g_empty.columns["sum_y"].dtype is DataType.FLOAT64

    # Grouped with zero chunks -> emits 0 rows
    res_g_none = DataChunk.concat(list(op_grouped.execute([])))
    assert res_g_none.num_rows == 0


# ---------------------------------------------------------------------------
# 2. Grouped aggregation, NULL keys, multi-key, dict strings, selection vectors
# ---------------------------------------------------------------------------


def test_grouped_single_key_with_null_group_and_edge_cases() -> None:
    chunk = _make_chunk(
        {
            "g": ([None, "a", None, "a", "b", "c", ""], DataType.STRING),
            "v": ([10, 5, 20, None, None, 7, 100], DataType.INT64),
            "f": ([1.0, 2.0, 3.0, 2.0, None, 5.0, 5.0], DataType.FLOAT64),
            "s": (["z", "m", "a", None, None, "", "q"], DataType.STRING),
        }
    )
    aggs = [
        (AggregateCall("COUNT", (Star(),)), "cnt_star"),
        (AggregateCall("COUNT", (ColumnRef("v"),)), "cnt_v"),
        (AggregateCall("COUNT", (ColumnRef("f"),), distinct=True), "cnt_dist_f"),
        (AggregateCall("SUM", (ColumnRef("v"),)), "sum_v"),
        (AggregateCall("AVG", (ColumnRef("v"),)), "avg_v"),
        (AggregateCall("MIN", (ColumnRef("s"),)), "min_s"),
        (AggregateCall("MAX", (ColumnRef("s"),)), "max_s"),
        (AggregateCall("STDDEV", (ColumnRef("f"),)), "std_f"),
    ]
    op = HashAggregateOperator([(ColumnRef("g"), "g")], aggs, eval_fn=_lite_eval)
    res = DataChunk.concat(list(op.execute([chunk])))
    by_g = _rows_by_key(res, ["g"])

    assert set(by_g.keys()) == {(None,), ("a",), ("b",), ("c",), ("",)}

    # NULL group key grouped together
    assert by_g[(None,)]["cnt_star"] == 2
    assert by_g[(None,)]["cnt_v"] == 2
    assert by_g[(None,)]["sum_v"] == 30
    assert by_g[(None,)]["avg_v"] == pytest.approx(15.0)
    assert by_g[(None,)]["min_s"] == "a"
    assert by_g[(None,)]["max_s"] == "z"
    assert by_g[(None,)]["std_f"] == pytest.approx(float(np.std([1.0, 3.0], ddof=1)))

    # Group 'a': two identical floats [2.0, 2.0] -> stddev == 0.0, count(distinct f) == 1
    assert by_g[("a",)]["cnt_star"] == 2
    assert by_g[("a",)]["cnt_v"] == 1
    assert by_g[("a",)]["cnt_dist_f"] == 1
    assert by_g[("a",)]["sum_v"] == 5
    assert by_g[("a",)]["std_f"] == pytest.approx(0.0)

    # Group 'b': all NULL values -> COUNT(*) == 1, COUNT(v) == 0, others NULL
    assert by_g[("b",)]["cnt_star"] == 1
    assert by_g[("b",)]["cnt_v"] == 0
    assert by_g[("b",)]["cnt_dist_f"] == 0
    assert by_g[("b",)]["sum_v"] is None
    assert by_g[("b",)]["avg_v"] is None
    assert by_g[("b",)]["min_s"] is None
    assert by_g[("b",)]["max_s"] is None
    assert by_g[("b",)]["std_f"] is None

    # Group 'c': single non-null value -> STDDEV is NULL, min/max string is ""
    assert by_g[("c",)]["std_f"] is None
    assert by_g[("c",)]["min_s"] == ""
    assert by_g[("c",)]["max_s"] == ""

    # Empty string group "" is distinct from NULL group
    assert by_g[("",)]["sum_v"] == 100


def test_grouped_multi_key_with_nulls_and_types() -> None:
    c1 = _make_chunk(
        {
            "k1": ([1, 1, None, None, 1, None, 0], DataType.INT64),
            "k2": ([None, "x", "x", None, None, None, None], DataType.STRING),
            "k3": ([True, False, None, True, True, True, False], DataType.BOOL),
            "val": ([10, 20, 30, 40, 50, 60, 70], DataType.INT64),
        }
    )
    c2 = _make_chunk(
        {
            "k1": ([1, None, 1], DataType.INT64),
            "k2": ([None, None, "x"], DataType.STRING),
            "k3": ([True, True, False], DataType.BOOL),
            "val": ([5, 100, 80], DataType.INT64),
        }
    )
    op = HashAggregateOperator(
        group_by=[(ColumnRef("k1"), "k1"), (ColumnRef("k2"), "k2"), (ColumnRef("k3"), "k3")],
        aggregates=[
            (AggregateCall("COUNT", (Star(),)), "cnt"),
            (AggregateCall("SUM", (ColumnRef("val"),)), "s"),
        ],
        eval_fn=_lite_eval,
    )
    res = DataChunk.concat(list(op.execute([c1, c2])))
    by_k = _rows_by_key(res, ["k1", "k2", "k3"])

    assert by_k[(1, None, True)] == {"k1": 1, "k2": None, "k3": True, "cnt": 3, "s": 65}
    assert by_k[(1, "x", False)] == {"k1": 1, "k2": "x", "k3": False, "cnt": 2, "s": 100}
    assert by_k[(None, "x", None)] == {"k1": None, "k2": "x", "k3": None, "cnt": 1, "s": 30}
    assert by_k[(None, None, True)] == {"k1": None, "k2": None, "k3": True, "cnt": 3, "s": 200}
    assert by_k[(0, None, False)] == {"k1": 0, "k2": None, "k3": False, "cnt": 1, "s": 70}
    assert len(by_k) == 5


def test_dict_encoded_strings_across_different_dictionaries() -> None:
    # Chunk 1 and Chunk 2 have different dictionary orderings for the same strings!
    c1 = DataChunk(
        columns={
            "region": _dict_string_vec(["us", "eu"], [0, 1, 0, 1], nulls=[False, False, True, False]),
            "item": _dict_string_vec(["pear", "apple"], [0, 1, 0, 0], nulls=[False, False, False, True]),
        },
        column_names=["region", "item"],
    )
    c2 = DataChunk(
        columns={
            "region": _dict_string_vec(["eu", "apac", "us"], [0, 2, 1, 0], nulls=[False, False, False, True]),
            "item": _dict_string_vec(["zebra", "apple", "mango"], [0, 1, 2, 1]),
        },
        column_names=["region", "item"],
    )
    op = HashAggregateOperator(
        group_by=[(ColumnRef("region"), "region")],
        aggregates=[
            (AggregateCall("COUNT", (Star(),)), "cnt"),
            (AggregateCall("COUNT", (ColumnRef("item"),), distinct=True), "dist_items"),
            (AggregateCall("MIN", (ColumnRef("item"),)), "min_item"),
            (AggregateCall("MAX", (ColumnRef("item"),)), "max_item"),
        ],
        eval_fn=_lite_eval,
    )
    res = DataChunk.concat(list(op.execute([c1, c2])))
    by_r = _rows_by_key(res, ["region"])

    # us: c1[0] ('pear'), c2[1] ('apple')
    assert by_r[("us",)] == {
        "region": "us",
        "cnt": 2,
        "dist_items": 2,
        "min_item": "apple",
        "max_item": "pear",
    }
    # eu: c1[1] ('apple'), c1[3] (NULL), c2[0] ('zebra')
    assert by_r[("eu",)] == {
        "region": "eu",
        "cnt": 3,
        "dist_items": 2,
        "min_item": "apple",
        "max_item": "zebra",
    }
    # apac: c2[2] ('mango')
    assert by_r[("apac",)] == {
        "region": "apac",
        "cnt": 1,
        "dist_items": 1,
        "min_item": "mango",
        "max_item": "mango",
    }
    # NULL region: c1[2] ('pear'), c2[3] ('apple')
    assert by_r[(None,)] == {
        "region": None,
        "cnt": 2,
        "dist_items": 2,
        "min_item": "apple",
        "max_item": "pear",
    }


def test_selection_vector_and_expression_group_by() -> None:
    base = _make_chunk(
        {
            "g": ([1, 2, 1, 2, 3], DataType.INT64),
            "x": ([10, 20, 30, 40, 50], DataType.INT64),
        }
    )
    # Only logical rows [0, 2, 3]
    filtered = base.select(np.array([0, 2, 3], dtype=np.int32))
    op = HashAggregateOperator(
        group_by=[(ColumnRef("g"), "g")],
        aggregates=[
            (AggregateCall("SUM", (BinaryOp("*", ColumnRef("x"), Literal(2, DataType.INT64)),)), "sum_2x"),
            (AggregateCall("COUNT", (Star(),)), "cnt"),
        ],
        eval_fn=_lite_eval,
    )
    res = DataChunk.concat(list(op.execute([filtered])))
    by_g = _rows_by_key(res, ["g"])
    assert by_g == {
        (1,): {"g": 1, "sum_2x": 80, "cnt": 2},
        (2,): {"g": 2, "sum_2x": 80, "cnt": 1},
    }


def test_wide_int64_range_fallback_and_many_group_keys() -> None:
    # Triggers direct-table -> dict fallback when span exceeds 65536
    c1 = _make_chunk({"k": ([1, 2, 3], DataType.INT64), "v": ([10, 20, 30], DataType.INT64)})
    c2 = _make_chunk(
        {
            "k": ([1, 10**12, -(10**12)], DataType.INT64),
            "v": ([5, 100, 200], DataType.INT64),
        }
    )
    op = HashAggregateOperator(
        group_by=[(ColumnRef("k"), "k")],
        aggregates=[(AggregateCall("SUM", (ColumnRef("v"),)), "s")],
        eval_fn=_lite_eval,
    )
    res = DataChunk.concat(list(op.execute([c1, c2])))
    by_k = _rows_by_key(res, ["k"])
    assert by_k[(1,)]["s"] == 15
    assert by_k[(2,)]["s"] == 20
    assert by_k[(3,)]["s"] == 30
    assert by_k[(10**12,)]["s"] == 100
    assert by_k[(-(10**12),)]["s"] == 200

    # Triggers > 6 keys tuple fallback
    cols = {f"k{j}": ([j, j, j + 1], DataType.INT64) for j in range(8)}
    cols["v"] = ([1, 2, 3], DataType.INT64)
    c_many = _make_chunk(cols)
    op_many = HashAggregateOperator(
        group_by=[(ColumnRef(f"k{j}"), f"k{j}") for j in range(8)],
        aggregates=[(AggregateCall("SUM", (ColumnRef("v"),)), "s")],
        eval_fn=_lite_eval,
    )
    res_many = DataChunk.concat(list(op_many.execute([c_many])))
    assert res_many.num_rows == 2
    assert sorted(res_many.columns["s"].to_pylist()) == [3, 3]


def test_float_negative_zero_grouping_and_large_group_output_chunking() -> None:
    c = DataChunk(
        columns={
            "f": ColumnVector(DataType.FLOAT64, np.array([-0.0, 0.0, -0.0, 1.5], dtype=np.float64)),
            "v": ColumnVector(DataType.INT64, np.array([1, 2, 3, 4], dtype=np.int64)),
        },
        column_names=["f", "v"],
    )
    op = HashAggregateOperator(
        group_by=[(ColumnRef("f"), "f")],
        aggregates=[(AggregateCall("SUM", (ColumnRef("v"),)), "s")],
        eval_fn=_lite_eval,
    )
    res = DataChunk.concat(list(op.execute([c])))
    by_f = _rows_by_key(res, ["f"])
    assert len(by_f) == 2
    assert by_f[(0.0,)]["s"] == 6
    assert by_f[(1.5,)]["s"] == 4

    # Output chunking when groups > DEFAULT_CHUNK_SIZE
    n_groups = DEFAULT_CHUNK_SIZE + 500
    big_keys = np.arange(n_groups, dtype=np.int64)
    big_chunk = DataChunk(
        columns={"k": ColumnVector(DataType.INT64, big_keys)},
        column_names=["k"],
    )
    op_big = HashAggregateOperator(
        group_by=[(ColumnRef("k"), "k")],
        aggregates=[(AggregateCall("COUNT", (Star(),)), "cnt")],
        eval_fn=_lite_eval,
    )
    stats = OperatorStats(operator="HashAggregate")
    out_chunks = list(op_big.execute([big_chunk], stats=stats))
    assert len(out_chunks) == 2
    assert out_chunks[0].num_rows == DEFAULT_CHUNK_SIZE
    assert out_chunks[1].num_rows == 500
    assert stats.rows_out == n_groups
    assert stats.chunks_out == 2


# ---------------------------------------------------------------------------
# 3. Two-phase parallel merge (PartialAggState.merge_all) & STDDEV accuracy
# ---------------------------------------------------------------------------


def test_stddev_parallel_merge_accuracy_vs_numpy() -> None:
    rng = np.random.default_rng(42)
    # Include large mean offset (1e9) to test numerical stability of Chan's formula!
    groups_data: dict[int, np.ndarray] = {
        0: 1e9 + rng.normal(0.0, 2.5, size=1000),
        1: rng.normal(-500.0, 123.45, size=500),
        2: np.array([42.0, 42.0, 42.0, 42.0]),  # zero variance
        3: np.array([7.5]),  # count == 1 -> NULL
        4: np.array([1.0, 100.0]),  # count == 2
    }

    # Build shuffled dataset with NULLs mixed in, split across 7 uneven worker partitions
    g_list: list[int | None] = []
    v_list: list[float | None] = []
    for g, arr in groups_data.items():
        for x in arr.tolist():
            g_list.append(g)
            v_list.append(x)
        g_list.append(g)
        v_list.append(None)
    # Add an all-NULL-values group and a NULL-key group
    g_list.extend([5, 5, None, None, None])
    v_list.extend([None, None, 10.0, 20.0, 30.0])

    perm = rng.permutation(len(g_list))
    g_shuf = [g_list[i] for i in perm]
    v_shuf = [v_list[i] for i in perm]

    # Split into uneven partitions (including 1-row chunks and an empty worker!)
    splits = [0, 1, 3, 20, 250, 700, 1100, len(g_shuf)]
    chunks = [
        _make_chunk(
            {
                "g": (g_shuf[splits[i] : splits[i + 1]], DataType.INT64),
                "v": (v_shuf[splits[i] : splits[i + 1]], DataType.FLOAT64),
            }
        )
        for i in range(len(splits) - 1)
    ]

    op = HashAggregateOperator(
        group_by=[(ColumnRef("g"), "g")],
        aggregates=[
            (AggregateCall("STDDEV", (ColumnRef("v"),)), "std_v"),
            (AggregateCall("STDDEV_SAMP", (ColumnRef("v"),)), "std_samp"),
            (AggregateCall("AVG", (ColumnRef("v"),)), "avg_v"),
            (AggregateCall("COUNT", (ColumnRef("v"),)), "cnt_v"),
        ],
        eval_fn=_lite_eval,
    )

    # Worker states (include an empty state that never saw any chunk!)
    states: list[PartialAggState] = [op.create_partial_state()]
    for ch in chunks:
        st = op.create_partial_state()
        st.update(ch)
        states.append(st)

    merged = PartialAggState.merge_all(states)
    res_parallel = merged.finalize()
    by_g = _rows_by_key(res_parallel, ["g"])

    for g, arr in groups_data.items():
        if len(arr) < 2:
            assert by_g[(g,)]["std_v"] is None
            assert by_g[(g,)]["std_samp"] is None
        else:
            expected_std = float(np.std(arr, ddof=1))
            # Group 0 has 1e9 mean offset (float64 ULP ~1e-7); normal groups match to 1e-12
            tol = 1e-7 if g == 0 else 1e-12
            assert by_g[(g,)]["std_v"] == pytest.approx(expected_std, rel=tol, abs=tol)
            assert by_g[(g,)]["std_samp"] == pytest.approx(expected_std, rel=tol, abs=tol)
        assert by_g[(g,)]["avg_v"] == pytest.approx(float(np.mean(arr)), rel=1e-11)
        assert by_g[(g,)]["cnt_v"] == len(arr)

    assert by_g[(5,)]["std_v"] is None
    assert by_g[(5,)]["cnt_v"] == 0
    assert by_g[(None,)]["std_v"] == pytest.approx(float(np.std([10.0, 20.0, 30.0], ddof=1)))


def test_two_phase_merge_all_equivalence_with_single_pass() -> None:
    rng = np.random.default_rng(123)
    n = 5000
    k1_vals = [None if x == 0 else int(x) for x in rng.integers(0, 12, size=n)]
    k2_pool = [None, "alpha", "beta", "gamma", ""]
    k2_vals = [k2_pool[i] for i in rng.integers(0, len(k2_pool), size=n)]
    i_vals = [None if r < 0.15 else int(v) for r, v in zip(rng.random(n), rng.integers(-50, 50, size=n))]
    f_vals = [None if r < 0.1 else float(v) for r, v in zip(rng.random(n), rng.normal(100.0, 15.0, size=n))]
    s_pool = [None, "x", "yy", "zzz", "a", ""]
    s_vals = [s_pool[i] for i in rng.integers(0, len(s_pool), size=n)]
    b_vals = [None if r < 0.2 else bool(v) for r, v in zip(rng.random(n), rng.integers(0, 2, size=n))]
    ts_vals = [None if r < 0.2 else int(v) for r, v in zip(rng.random(n), rng.integers(1_000_000, 2_000_000, size=n))]

    chunk_size = 500
    chunks = [
        _make_chunk(
            {
                "k1": (k1_vals[i : i + chunk_size], DataType.INT64),
                "k2": (k2_vals[i : i + chunk_size], DataType.STRING),
                "i": (i_vals[i : i + chunk_size], DataType.INT64),
                "f": (f_vals[i : i + chunk_size], DataType.FLOAT64),
                "s": (s_vals[i : i + chunk_size], DataType.STRING),
                "b": (b_vals[i : i + chunk_size], DataType.BOOL),
                "ts": (ts_vals[i : i + chunk_size], DataType.TIMESTAMP),
            }
        )
        for i in range(0, n, chunk_size)
    ]

    aggs = [
        (AggregateCall("COUNT", (Star(),)), "cnt_star"),
        (AggregateCall("COUNT", (ColumnRef("i"),)), "cnt_i"),
        (AggregateCall("COUNT", (ColumnRef("i"),), distinct=True), "cnt_dist_i"),
        (AggregateCall("COUNT", (ColumnRef("s"),), distinct=True), "cnt_dist_s"),
        (AggregateCall("SUM", (ColumnRef("i"),)), "sum_i"),
        (AggregateCall("SUM", (ColumnRef("f"),)), "sum_f"),
        (AggregateCall("AVG", (ColumnRef("i"),)), "avg_i"),
        (AggregateCall("MIN", (ColumnRef("i"),)), "min_i"),
        (AggregateCall("MAX", (ColumnRef("i"),)), "max_i"),
        (AggregateCall("MIN", (ColumnRef("s"),)), "min_s"),
        (AggregateCall("MAX", (ColumnRef("s"),)), "max_s"),
        (AggregateCall("MIN", (ColumnRef("b"),)), "min_b"),
        (AggregateCall("MAX", (ColumnRef("b"),)), "max_b"),
        (AggregateCall("MIN", (ColumnRef("ts"),)), "min_ts"),
        (AggregateCall("MAX", (ColumnRef("ts"),)), "max_ts"),
        (AggregateCall("STDDEV", (ColumnRef("f"),)), "std_f"),
    ]

    # Grouped comparison: single-pass vs 4 parallel workers (+ 1 idle worker)
    op_grouped = HashAggregateOperator(
        group_by=[(ColumnRef("k1"), "k1"), (ColumnRef("k2"), "k2")],
        aggregates=aggs,
        eval_fn=_lite_eval,
    )
    single_res = DataChunk.concat(list(op_grouped.execute(chunks)))
    single_map = _rows_by_key(single_res, ["k1", "k2"])

    workers = [op_grouped.create_partial_state() for _ in range(5)]
    for idx, ch in enumerate(chunks):
        workers[idx % 4].update(ch)
    # workers[4] intentionally untouched!
    merged_res = PartialAggState.merge_all(workers).finalize()
    merged_map = _rows_by_key(merged_res, ["k1", "k2"])

    assert set(single_map.keys()) == set(merged_map.keys())
    float_cols = {"sum_f", "avg_i", "std_f"}
    for key in single_map:
        for col_name in single_map[key]:
            v1 = single_map[key][col_name]
            v2 = merged_map[key][col_name]
            if v1 is None or v2 is None:
                assert v1 is v2, f"Mismatch for {key}.{col_name}: {v1} vs {v2}"
            elif col_name in float_cols:
                assert v1 == pytest.approx(v2, rel=1e-10, abs=1e-10), f"{key}.{col_name}"
            else:
                assert v1 == v2, f"Mismatch for {key}.{col_name}: {v1} vs {v2}"

    # Ungrouped comparison: single-pass vs 4 parallel workers (+ 1 idle worker)
    op_ungrouped = HashAggregateOperator([], aggs, eval_fn=_lite_eval)
    u_single = DataChunk.concat(list(op_ungrouped.execute(chunks))).to_dicts()[0]
    u_workers = [op_ungrouped.create_partial_state() for _ in range(5)]
    for idx, ch in enumerate(chunks):
        u_workers[idx % 4].update(ch)
    u_merged = PartialAggState.merge_all(u_workers).finalize().to_dicts()[0]

    for col_name in u_single:
        v1, v2 = u_single[col_name], u_merged[col_name]
        if col_name in float_cols:
            assert v1 == pytest.approx(v2, rel=1e-10, abs=1e-10)
        else:
            assert v1 == v2


def test_differential_against_duckdb() -> None:
    duckdb = pytest.importorskip("duckdb")
    rng = np.random.default_rng(7)
    n = 1500
    g_pool = [None, "north", "south", "east", "west", ""]
    g = [g_pool[i] for i in rng.integers(0, len(g_pool), size=n)]
    cat = [None if x == 0 else int(x) for x in rng.integers(0, 5, size=n)]
    x = [None if r < 0.2 else int(v) for r, v in zip(rng.random(n), rng.integers(-20, 20, size=n))]
    y = [None if r < 0.15 else float(v) for r, v in zip(rng.random(n), rng.normal(50.0, 10.0, size=n))]

    tbl = pa.table(
        {
            "g": pa.array(g, type=pa.string()),
            "cat": pa.array(cat, type=pa.int64()),
            "x": pa.array(x, type=pa.int64()),
            "y": pa.array(y, type=pa.float64()),
        }
    )

    con = duckdb.connect()
    con.register("t", tbl)
    duck_rows = con.execute(
        """
        SELECT g, cat,
               COUNT(*) AS c_star,
               COUNT(x) AS c_x,
               COUNT(DISTINCT x) AS cd_x,
               SUM(x) AS s_x,
               SUM(y) AS s_y,
               AVG(x) AS a_x,
               MIN(x) AS min_x,
               MAX(x) AS max_x,
               STDDEV(y) AS std_y
        FROM t
        GROUP BY g, cat
        """
    ).fetchall()
    duck_map = {(r[0], r[1]): r[2:] for r in duck_rows}

    chunk = DataChunk.from_arrow(tbl)
    chunks = [chunk.slice(i, min(300, n - i)) for i in range(0, n, 300)]
    op = HashAggregateOperator(
        group_by=[(ColumnRef("g"), "g"), (ColumnRef("cat"), "cat")],
        aggregates=[
            (AggregateCall("COUNT", (Star(),)), "c_star"),
            (AggregateCall("COUNT", (ColumnRef("x"),)), "c_x"),
            (AggregateCall("COUNT", (ColumnRef("x"),), distinct=True), "cd_x"),
            (AggregateCall("SUM", (ColumnRef("x"),)), "s_x"),
            (AggregateCall("SUM", (ColumnRef("y"),)), "s_y"),
            (AggregateCall("AVG", (ColumnRef("x"),)), "a_x"),
            (AggregateCall("MIN", (ColumnRef("x"),)), "min_x"),
            (AggregateCall("MAX", (ColumnRef("x"),)), "max_x"),
            (AggregateCall("STDDEV", (ColumnRef("y"),)), "std_y"),
        ],
        eval_fn=_lite_eval,
    )
    vec_res = DataChunk.concat(list(op.execute(chunks)))
    vec_map = _rows_by_key(vec_res, ["g", "cat"])

    assert set(vec_map.keys()) == set(duck_map.keys())
    for key, d_vals in duck_map.items():
        v_row = vec_map[key]
        assert v_row["c_star"] == d_vals[0]
        assert v_row["c_x"] == d_vals[1]
        assert v_row["cd_x"] == d_vals[2]
        assert v_row["s_x"] == d_vals[3]
        assert v_row["s_y"] == pytest.approx(d_vals[4], rel=1e-10) if d_vals[4] is not None else v_row["s_y"] is None
        assert v_row["a_x"] == pytest.approx(d_vals[5], rel=1e-10) if d_vals[5] is not None else v_row["a_x"] is None
        assert v_row["min_x"] == d_vals[6]
        assert v_row["max_x"] == d_vals[7]
        if d_vals[8] is None or (isinstance(d_vals[8], float) and math.isnan(d_vals[8])):
            assert v_row["std_y"] is None
        else:
            assert v_row["std_y"] == pytest.approx(d_vals[8], rel=1e-10)


# ---------------------------------------------------------------------------
# 4. execute_distinct tests
# ---------------------------------------------------------------------------


def test_execute_distinct_null_equality_and_multi_chunk() -> None:
    c1 = _make_chunk(
        {
            "a": ([None, 1, None, 1, 1, 0], DataType.INT64),
            "b": ([None, None, None, None, "x", None], DataType.STRING),
        }
    )
    c2 = _make_chunk(
        {
            "a": ([None, 1, 2, 1], DataType.INT64),
            "b": ([None, "x", "", ""], DataType.STRING),
        }
    )
    stats = OperatorStats(operator="Distinct")
    out_chunks = list(execute_distinct([c1, c2], stats=stats))
    res = DataChunk.concat(out_chunks)

    assert stats.rows_in == 10
    assert stats.rows_out == 6
    assert res.to_rows() == [
        (None, None),
        (1, None),
        (1, "x"),
        (0, None),
        (2, ""),
        (1, ""),
    ]


def test_execute_distinct_single_col_dict_strings_and_empty() -> None:
    c1 = DataChunk(
        columns={"s": _dict_string_vec(["a", "b"], [0, 1, 0], nulls=[False, False, True])},
        column_names=["s"],
    )
    c2 = DataChunk(
        columns={"s": _dict_string_vec(["b", "c", "a"], [0, 1, 2, 0], nulls=[False, False, False, True])},
        column_names=["s"],
    )
    res = DataChunk.concat(list(execute_distinct([c1, c2])))
    assert res.to_rows() == [("a",), ("b",), (None,), ("c",)]

    # Empty chunk preserves schema
    schema = TableSchema((ColumnSchema("x", DataType.INT64), ColumnSchema("y", DataType.STRING)))
    empty = DataChunk.empty(schema)
    res_empty = DataChunk.concat(list(execute_distinct([empty])))
    assert res_empty.num_rows == 0
    assert res_empty.column_names == ["x", "y"]

    # Selection vector support
    base = _make_chunk({"x": ([1, 2, 1, 3, 2], DataType.INT64)})
    sel = base.select(np.array([0, 2, 4], dtype=np.int32))
    res_sel = DataChunk.concat(list(execute_distinct([sel])))
    assert res_sel.to_rows() == [(1,), (2,)]


# ---------------------------------------------------------------------------
# 5. Error handling & 200K-row speed check
# ---------------------------------------------------------------------------


def test_error_cases() -> None:
    op_bad = HashAggregateOperator(
        [], [(AggregateCall("MEDIAN", (ColumnRef("x"),)), "m")], eval_fn=_lite_eval
    )
    with pytest.raises(ExecutionError):
        list(op_bad.execute([]))

    with pytest.raises(ValueError):
        PartialAggState.merge_all([])


def test_200k_rows_performance() -> None:
    rng = np.random.default_rng(99)
    n = 200_000
    keys = rng.integers(0, 1_000, size=n, dtype=np.int64)
    vals_i = rng.integers(0, 10_000, size=n, dtype=np.int64)
    vals_f = rng.normal(50.0, 10.0, size=n).astype(np.float64)

    # Split into standard 4096-row vectorized chunks
    chunks = [
        DataChunk(
            columns={
                "k": ColumnVector(DataType.INT64, keys[i : i + DEFAULT_CHUNK_SIZE]),
                "vi": ColumnVector(DataType.INT64, vals_i[i : i + DEFAULT_CHUNK_SIZE]),
                "vf": ColumnVector(DataType.FLOAT64, vals_f[i : i + DEFAULT_CHUNK_SIZE]),
            },
            column_names=["k", "vi", "vf"],
        )
        for i in range(0, n, DEFAULT_CHUNK_SIZE)
    ]

    op = HashAggregateOperator(
        group_by=[(ColumnRef("k"), "k")],
        aggregates=[
            (AggregateCall("COUNT", (Star(),)), "cnt"),
            (AggregateCall("SUM", (ColumnRef("vi"),)), "sum_i"),
            (AggregateCall("AVG", (ColumnRef("vf"),)), "avg_f"),
            (AggregateCall("MIN", (ColumnRef("vi"),)), "min_i"),
            (AggregateCall("MAX", (ColumnRef("vf"),)), "max_f"),
            (AggregateCall("STDDEV", (ColumnRef("vf"),)), "std_f"),
        ],
        eval_fn=_lite_eval,
    )

    t0 = time.perf_counter()
    res = DataChunk.concat(list(op.execute(chunks)))
    elapsed = time.perf_counter() - t0

    assert res.num_rows == 1_000
    assert int(np.sum(res.columns["cnt"].data)) == n
    assert elapsed < 0.5, f"200K-row grouped aggregation took {elapsed:.3f}s (limit 0.5s)"
