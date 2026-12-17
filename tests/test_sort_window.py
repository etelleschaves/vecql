"""Unit and differential tests for vectorized sort, Top-N, and window operators."""

from __future__ import annotations

import math
import time
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pytest

from vecql.ast import ColumnRef, Expr, Literal, OrderByItem, Star, WindowCall
from vecql.sort_window import (
    compute_sort_order,
    execute_sort,
    execute_topn,
    execute_window,
)
from vecql.types import (
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
)


def _eval_simple(expr: Expr, chunk: DataChunk) -> ColumnVector:
    """Minimal standalone expression evaluator (ColumnRef & Literal) for isolated tests."""
    mat = chunk.materialize() if chunk.selection is not None else chunk
    if isinstance(expr, ColumnRef):
        return mat.get_column(expr.qualified if expr.table else expr.name)
    if isinstance(expr, Literal):
        dt = expr.dtype or DataType.INT64
        return ColumnVector.constant(expr.value, dt, mat.num_rows)
    raise NotImplementedError(f"Unsupported expr in test evaluator: {expr}")


def _collect_rows(chunks: list[DataChunk]) -> list[tuple[Any, ...]]:
    if not chunks:
        return []
    return DataChunk.concat(chunks).to_rows()


def _make_dict_string_vec(values: list[str | None]) -> ColumnVector:
    arr = pa.array(values, type=pa.string()).dictionary_encode()
    return ColumnVector.from_arrow(arr)


def _assert_rows_close(
    got: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    tol: float = 1e-9,
) -> None:
    assert len(got) == len(expected), f"row count mismatch: {len(got)} vs {len(expected)}"
    for i, (r1, r2) in enumerate(zip(got, expected)):
        assert len(r1) == len(r2), f"row {i} width mismatch"
        for j, (v1, v2) in enumerate(zip(r1, r2)):
            if v1 is None or v2 is None:
                assert v1 is None and v2 is None, f"row {i} col {j}: {v1!r} != {v2!r}"
            elif isinstance(v1, float) and isinstance(v2, float):
                if math.isnan(v1) or math.isnan(v2):
                    assert math.isnan(v1) and math.isnan(v2), f"row {i} col {j}: {v1} vs {v2}"
                else:
                    assert math.isclose(v1, v2, rel_tol=tol, abs_tol=tol), (
                        f"row {i} col {j}: {v1} != {v2}"
                    )
            else:
                assert v1 == v2, f"row {i} col {j}: {v1!r} != {v2!r}"


def _duckdb_order_sql(items: list[OrderByItem]) -> str:
    parts: list[str] = []
    for item in items:
        assert isinstance(item.expr, ColumnRef)
        s = item.expr.name
        s += " ASC" if item.ascending else " DESC"
        if item.nulls_first is True:
            s += " NULLS FIRST"
        elif item.nulls_first is False:
            s += " NULLS LAST"
        parts.append(s)
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Sort & NULL Ordering Tests (Differential vs DuckDB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("nulls_first", [None, True, False])
def test_sort_null_ordering_matches_duckdb(ascending: bool, nulls_first: bool | None) -> None:
    vals = [10, None, -5, 3, None, 10, 0]
    chunk = DataChunk(columns={"x": ColumnVector.from_pylist(vals, DataType.INT64)})
    order_by = [OrderByItem(ColumnRef("x"), ascending=ascending, nulls_first=nulls_first)]

    got = _collect_rows(list(execute_sort([chunk], order_by, eval_fn=_eval_simple)))

    tbl = pa.table({"x": pa.array(vals, type=pa.int64())})
    con = duckdb.connect()
    con.register("t", tbl)
    expected = con.sql(f"SELECT x FROM t ORDER BY {_duckdb_order_sql(order_by)}").fetchall()
    assert got == expected


def test_sort_int64_extremes() -> None:
    i64_min = -(2**63)
    i64_max = 2**63 - 1
    vals = [0, i64_max, i64_min, -1, 1, None]
    chunk = DataChunk(columns={"x": ColumnVector.from_pylist(vals, DataType.INT64)})

    asc = _collect_rows(
        list(execute_sort([chunk], [OrderByItem(ColumnRef("x"), ascending=True)], eval_fn=_eval_simple))
    )
    assert asc == [(i64_min,), (-1,), (0,), (1,), (i64_max,), (None,)]

    desc = _collect_rows(
        list(execute_sort([chunk], [OrderByItem(ColumnRef("x"), ascending=False)], eval_fn=_eval_simple))
    )
    assert desc == [(i64_max,), (1,), (0,), (-1,), (i64_min,), (None,)]


def test_sort_float64_special_values_matches_duckdb() -> None:
    vals = [1.5, float("nan"), -2.0, None, float("inf"), float("-inf"), -0.0, 0.0]
    chunk = DataChunk(columns={"x": ColumnVector.from_pylist(vals, DataType.FLOAT64)})
    tbl = pa.table({"x": pa.array(vals, type=pa.float64())})
    con = duckdb.connect()
    con.register("t", tbl)

    for ascending in (True, False):
        for nulls_first in (None, True, False):
            order_by = [OrderByItem(ColumnRef("x"), ascending=ascending, nulls_first=nulls_first)]
            got = _collect_rows(list(execute_sort([chunk], order_by, eval_fn=_eval_simple)))
            expected = con.sql(f"SELECT x FROM t ORDER BY {_duckdb_order_sql(order_by)}").fetchall()
            _assert_rows_close(got, expected)


def test_sort_strings_flat_and_dict_encoded() -> None:
    vals = ["banana", None, "apple", "cherry", "apple", None, ""]
    flat_chunk = DataChunk(columns={"s": ColumnVector.from_pylist(vals, DataType.STRING)})
    dict_chunk = DataChunk(columns={"s": _make_dict_string_vec(vals)})
    assert dict_chunk.columns["s"].is_dict_encoded

    tbl = pa.table({"s": pa.array(vals, type=pa.string())})
    con = duckdb.connect()
    con.register("t", tbl)

    for ascending in (True, False):
        for nulls_first in (None, True, False):
            order_by = [OrderByItem(ColumnRef("s"), ascending=ascending, nulls_first=nulls_first)]
            expected = con.sql(f"SELECT s FROM t ORDER BY {_duckdb_order_sql(order_by)}").fetchall()
            got_flat = _collect_rows(list(execute_sort([flat_chunk], order_by, eval_fn=_eval_simple)))
            got_dict = _collect_rows(list(execute_sort([dict_chunk], order_by, eval_fn=_eval_simple)))
            assert got_flat == expected
            assert got_dict == expected


def test_sort_multi_key_mixed_types_matches_duckdb() -> None:
    chunk = DataChunk(
        columns={
            "cat": _make_dict_string_vec(["b", "a", None, "a", "b", None, "a"]),
            "flag": ColumnVector.from_pylist([True, False, True, True, False, False, True], DataType.BOOL),
            "ts": ColumnVector.from_pylist([300, 100, 200, None, 100, 200, 50], DataType.TIMESTAMP),
            "score": ColumnVector.from_pylist([1.5, 2.5, 1.0, 2.5, 3.0, None, 2.5], DataType.FLOAT64),
            "id": ColumnVector.from_pylist([0, 1, 2, 3, 4, 5, 6], DataType.INT64),
        }
    )
    order_by = [
        OrderByItem(ColumnRef("cat"), ascending=True, nulls_first=True),
        OrderByItem(ColumnRef("flag"), ascending=False),
        OrderByItem(ColumnRef("ts"), ascending=True, nulls_first=False),
        OrderByItem(ColumnRef("score"), ascending=False, nulls_first=True),
        OrderByItem(ColumnRef("id"), ascending=True),
    ]

    # Split into 2 chunks and test small output chunk_size
    c1 = chunk.slice(0, 3)
    c2 = chunk.slice(3, 4)
    stats = OperatorStats(operator="Sort")
    out_chunks = list(execute_sort([c1, c2], order_by, eval_fn=_eval_simple, chunk_size=2, stats=stats))
    assert [c.num_rows for c in out_chunks] == [2, 2, 2, 1]
    assert stats.rows_in == 7
    assert stats.rows_out == 7
    assert stats.chunks_out == 4
    assert stats.elapsed_ms >= 0.0

    got = _collect_rows(out_chunks)

    con = duckdb.connect()
    con.register("t", chunk.to_arrow())
    expected = con.sql(
        f"SELECT cat, flag, epoch_us(ts) AS ts, score, id FROM t ORDER BY {_duckdb_order_sql(order_by)}"
    ).fetchall()
    assert got == expected


def test_sort_stability_and_selection_vector() -> None:
    chunk = DataChunk(
        columns={
            "k": ColumnVector.from_pylist([2, 1, 2, 1, 2, 1], DataType.INT64),
            "seq": ColumnVector.from_pylist([0, 1, 2, 3, 4, 5], DataType.INT64),
        }
    )
    selected = chunk.select(np.array([0, 2, 3, 4, 5], dtype=np.int32))
    order = compute_sort_order(selected, [OrderByItem(ColumnRef("k"))], _eval_simple)
    assert order.tolist() == [2, 4, 0, 1, 3]

    got = _collect_rows(
        list(execute_sort([selected], [OrderByItem(ColumnRef("k"))], eval_fn=_eval_simple))
    )
    assert got == [(1, 3), (1, 5), (2, 0), (2, 2), (2, 4)]


def test_compute_sort_order_edge_cases() -> None:
    empty = DataChunk(columns={"x": ColumnVector.from_pylist([], DataType.INT64)})
    assert len(compute_sort_order(empty, [OrderByItem(ColumnRef("x"))], _eval_simple)) == 0

    one = DataChunk(columns={"x": ColumnVector.from_pylist([42], DataType.INT64)})
    assert compute_sort_order(one, [OrderByItem(ColumnRef("x"))], _eval_simple).tolist() == [0]

    three = DataChunk(columns={"x": ColumnVector.from_pylist([3, 1, 2], DataType.INT64)})
    assert compute_sort_order(three, [], _eval_simple).tolist() == [0, 1, 2]
    assert list(execute_sort([empty], [OrderByItem(ColumnRef("x"))], eval_fn=_eval_simple)) == []


# ---------------------------------------------------------------------------
# Top-N Tests (Equivalence with Sort + Limit/Offset, Edge Cases & Benchmark)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("nulls_first", [None, True, False])
@pytest.mark.parametrize("limit,offset", [(5, 0), (5, 3), (1, 0), (100, 0), (5, 50), (0, 2)])
def test_topn_single_key_int64_equivalence_with_sort(
    ascending: bool,
    nulls_first: bool | None,
    limit: int,
    offset: int,
) -> None:
    rng = np.random.default_rng(123)
    n = 45
    vals: list[int | None] = [
        None if rng.random() < 0.2 else int(rng.integers(-5, 6)) for _ in range(n)
    ]
    full = DataChunk(
        columns={
            "k": ColumnVector.from_pylist(vals, DataType.INT64),
            "row_id": ColumnVector.from_pylist(list(range(n)), DataType.INT64),
        }
    )
    chunks = [full.slice(i, min(7, n - i)) for i in range(0, n, 7)]
    order_by = [OrderByItem(ColumnRef("k"), ascending=ascending, nulls_first=nulls_first)]

    stats = OperatorStats(operator="TopN")
    topn_rows = _collect_rows(
        list(
            execute_topn(
                chunks,
                order_by,
                limit=limit,
                offset=offset,
                eval_fn=_eval_simple,
                chunk_size=3,
                stats=stats,
            )
        )
    )
    sort_rows = _collect_rows(list(execute_sort(chunks, order_by, eval_fn=_eval_simple)))
    expected = sort_rows[offset : offset + limit] if limit > 0 else []
    assert topn_rows == expected
    if limit > 0:
        assert stats.extra.get("algorithm") == "argpartition"
        assert stats.rows_in == n
        assert stats.rows_out == len(expected)


def test_topn_single_key_float_timestamp_bool() -> None:
    chunk = DataChunk(
        columns={
            "f": ColumnVector.from_pylist(
                [3.5, float("nan"), None, -1.2, 0.0, float("-inf"), 3.5, None],
                DataType.FLOAT64,
            ),
            "ts": ColumnVector.from_pylist([500, 100, None, 200, 100, 900, 50, None], DataType.TIMESTAMP),
            "b": ColumnVector.from_pylist([True, False, None, True, False, False, True, None], DataType.BOOL),
            "id": ColumnVector.from_pylist(list(range(8)), DataType.INT64),
        }
    )
    chunks = [chunk.slice(0, 3), chunk.slice(3, 3), chunk.slice(6, 2)]

    for col in ("f", "ts", "b"):
        for asc in (True, False):
            for nf in (None, True, False):
                order_by = [OrderByItem(ColumnRef(col), ascending=asc, nulls_first=nf)]
                got = _collect_rows(
                    list(execute_topn(chunks, order_by, limit=4, offset=1, eval_fn=_eval_simple))
                )
                exp = _collect_rows(list(execute_sort(chunks, order_by, eval_fn=_eval_simple)))[1:5]
                _assert_rows_close(got, exp)


def test_topn_string_and_multi_key_equivalence() -> None:
    rng = np.random.default_rng(7)
    n = 60
    vocab = ["alpha", "beta", "gamma", "delta", None]
    s_vals = [vocab[int(rng.integers(0, len(vocab)))] for _ in range(n)]
    x_vals = [None if rng.random() < 0.15 else int(rng.integers(0, 8)) for _ in range(n)]
    full = DataChunk(
        columns={
            "s": _make_dict_string_vec(s_vals),
            "x": ColumnVector.from_pylist(x_vals, DataType.INT64),
            "id": ColumnVector.from_pylist(list(range(n)), DataType.INT64),
        }
    )
    chunks = [full.slice(i, min(11, n - i)) for i in range(0, n, 11)]

    # Single string key (exercises fallback with correct stats.rows_in!)
    s_stats = OperatorStats(operator="TopN-String")
    s_order = [OrderByItem(ColumnRef("s"), ascending=False, nulls_first=True)]
    got_s = _collect_rows(
        list(
            execute_topn(
                chunks, s_order, limit=10, offset=2, eval_fn=_eval_simple, stats=s_stats
            )
        )
    )
    exp_s = _collect_rows(list(execute_sort(chunks, s_order, eval_fn=_eval_simple)))[2:12]
    assert got_s == exp_s
    assert s_stats.rows_in == n
    assert s_stats.rows_out == 10

    # Multi-key Top-N
    m_order = [
        OrderByItem(ColumnRef("s"), ascending=True, nulls_first=False),
        OrderByItem(ColumnRef("x"), ascending=False, nulls_first=True),
    ]
    got_m = _collect_rows(
        list(execute_topn(chunks, m_order, limit=12, offset=4, eval_fn=_eval_simple))
    )
    exp_m = _collect_rows(list(execute_sort(chunks, m_order, eval_fn=_eval_simple)))[4:16]
    assert got_m == exp_m


def test_topn_adversarial_descending_stream_and_unordered() -> None:
    # Strictly decreasing stream: every new chunk beats previous cutoff!
    n = 500
    full = DataChunk(
        columns={
            "x": ColumnVector.from_pylist(list(range(n, 0, -1)), DataType.INT64),
            "id": ColumnVector.from_pylist(list(range(n)), DataType.INT64),
        }
    )
    chunks = [full.slice(i, min(50, n - i)) for i in range(0, n, 50)]
    order_by = [OrderByItem(ColumnRef("x"), ascending=True)]

    got = _collect_rows(list(execute_topn(chunks, order_by, limit=10, offset=5, eval_fn=_eval_simple)))
    exp = _collect_rows(list(execute_sort(chunks, order_by, eval_fn=_eval_simple)))[5:15]
    assert got == exp

    # Unordered Top-N
    unord = _collect_rows(list(execute_topn(chunks, [], limit=5, offset=3, eval_fn=_eval_simple)))
    assert unord == [(497, 3), (496, 4), (495, 5), (494, 6), (493, 7)]

    # Empty input
    assert list(execute_topn([], order_by, limit=5, eval_fn=_eval_simple)) == []


def test_topn_100k_benchmark_and_equivalence() -> None:
    rng = np.random.default_rng(2025)
    n = 100_000
    k = 20
    vals = rng.integers(-10_000_000, 10_000_000, size=n, dtype=np.int64)
    ids = np.arange(n, dtype=np.int64)
    full = DataChunk(
        columns={
            "val": ColumnVector(dtype=DataType.INT64, data=vals),
            "id": ColumnVector(dtype=DataType.INT64, data=ids),
        }
    )
    chunks = [full.slice(i, min(4096, n - i)) for i in range(0, n, 4096)]
    order_by = [OrderByItem(ColumnRef("val"), ascending=False)]

    stats = OperatorStats(operator="TopN-100K")
    t0 = time.perf_counter()
    topn_res = _collect_rows(
        list(execute_topn(chunks, order_by, limit=k, eval_fn=_eval_simple, stats=stats))
    )
    topn_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sort_res = _collect_rows(list(execute_sort(chunks, order_by, eval_fn=_eval_simple)))[:k]
    sort_ms = (time.perf_counter() - t1) * 1000.0

    assert topn_res == sort_res
    assert stats.extra.get("algorithm") == "argpartition"
    assert stats.rows_in == n
    assert stats.rows_out == k
    # Sanity check: 100K streaming argpartition Top-20 should be fast (well under 500ms)
    # and faster than full sort
    assert topn_ms < 500.0, f"Top-N 100K took too long: {topn_ms:.2f} ms (sort: {sort_ms:.2f} ms)"
    assert topn_ms < sort_ms, f"Expected Top-N ({topn_ms:.2f}ms) < Sort ({sort_ms:.2f}ms)"


# ---------------------------------------------------------------------------
# Window Function Tests (Differential vs DuckDB)
# ---------------------------------------------------------------------------


def test_window_ranking_functions_matches_duckdb() -> None:
    chunk = DataChunk(
        columns={
            "id": ColumnVector.from_pylist([0, 1, 2, 3, 4, 5, 6, 7], DataType.INT64),
            "grp": ColumnVector.from_pylist(["a", "a", "a", "a", "b", "b", None, None], DataType.STRING),
            "score": ColumnVector.from_pylist([10, 10, 20, None, 5, 5, 1, None], DataType.INT64),
        }
    )
    part = (ColumnRef("grp"),)
    ord_ = (OrderByItem(ColumnRef("score"), ascending=True),)

    windows = [
        (WindowCall("ROW_NUMBER", (), part, ord_), "rn"),
        (WindowCall("RANK", (), part, ord_), "rk"),
        (WindowCall("DENSE_RANK", (), part, ord_), "drk"),
        # Without ORDER BY
        (WindowCall("ROW_NUMBER", (), part, ()), "rn_no_ord"),
        (WindowCall("RANK", (), part, ()), "rk_no_ord"),
        (WindowCall("DENSE_RANK", (), part, ()), "drk_no_ord"),
        # Global (no PARTITION BY, with ORDER BY)
        (WindowCall("RANK", (), (), (OrderByItem(ColumnRef("score"), ascending=False, nulls_first=True),)), "global_rk"),
        (WindowCall("DENSE_RANK", (), (), (OrderByItem(ColumnRef("score"), ascending=False, nulls_first=True),)), "global_drk"),
    ]

    out = DataChunk.concat(list(execute_window([chunk], windows, eval_fn=_eval_simple)))
    got = out.to_rows()

    con = duckdb.connect()
    con.register("t", chunk.to_arrow())
    expected = con.sql(
        """
        SELECT
            id, grp, score,
            ROW_NUMBER() OVER (PARTITION BY grp ORDER BY score ASC),
            RANK() OVER (PARTITION BY grp ORDER BY score ASC),
            DENSE_RANK() OVER (PARTITION BY grp ORDER BY score ASC),
            ROW_NUMBER() OVER (PARTITION BY grp),
            RANK() OVER (PARTITION BY grp),
            DENSE_RANK() OVER (PARTITION BY grp),
            RANK() OVER (ORDER BY score DESC NULLS FIRST),
            DENSE_RANK() OVER (ORDER BY score DESC NULLS FIRST)
        FROM t
        ORDER BY id
        """
    ).fetchall()
    # Compare deterministic columns (excluding ROW_NUMBER over ties which may permute within peer group)
    # Wait: since our sort is stable and input is ordered by id, let's check all deterministic cols:
    assert len(got) == len(expected)
    for r_got, r_exp in zip(got, expected):
        # id, grp, score, rk, drk, rk_no_ord, drk_no_ord, global_rk, global_drk are 100% deterministic
        assert r_got[0:3] == r_exp[0:3]
        assert r_got[4] == r_exp[4]  # rk
        assert r_got[5] == r_exp[5]  # drk
        assert r_got[7] == r_exp[7]  # rk_no_ord
        assert r_got[8] == r_exp[8]  # drk_no_ord
        assert r_got[9] == r_exp[9]  # global_rk
        assert r_got[10] == r_exp[10]  # global_drk
    # Check ROW_NUMBER assigns a valid permutation 1..part_size within each partition
    by_grp: dict[Any, list[int]] = {}
    for row in got:
        by_grp.setdefault(row[1], []).append(row[3])
    for g, rns in by_grp.items():
        assert sorted(rns) == list(range(1, len(rns) + 1)), f"Invalid ROW_NUMBER for {g}: {rns}"


def test_window_running_aggregates_with_peers_matches_duckdb() -> None:
    chunk = DataChunk(
        columns={
            "id": ColumnVector.from_pylist(list(range(10)), DataType.INT64),
            "p": ColumnVector.from_pylist(["x", "x", "x", "x", "x", "y", "y", None, None, None], DataType.STRING),
            "k": ColumnVector.from_pylist([1, 1, 2, None, None, 10, 20, 5, 5, 8], DataType.INT64),
            "v": ColumnVector.from_pylist([10, None, 20, 5, 7, None, None, 3, 4, None], DataType.INT64),
            "f": ColumnVector.from_pylist([1.5, 2.5, None, 4.0, 6.0, None, None, 0.5, 1.5, 2.0], DataType.FLOAT64),
            "s": _make_dict_string_vec(["dog", "cat", None, "ant", "zebra", None, None, "m", "a", "z"]),
        }
    )
    part = (ColumnRef("p"),)
    ord_ = (OrderByItem(ColumnRef("k"), ascending=True),)

    windows = [
        (WindowCall("SUM", (ColumnRef("v"),), part, ord_), "run_sum_v"),
        (WindowCall("AVG", (ColumnRef("v"),), part, ord_), "run_avg_v"),
        (WindowCall("MIN", (ColumnRef("v"),), part, ord_), "run_min_v"),
        (WindowCall("MAX", (ColumnRef("v"),), part, ord_), "run_max_v"),
        (WindowCall("COUNT", (ColumnRef("v"),), part, ord_), "run_cnt_v"),
        (WindowCall("COUNT", (Star(),), part, ord_), "run_cnt_star"),
        (WindowCall("SUM", (ColumnRef("f"),), part, ord_), "run_sum_f"),
        (WindowCall("MIN", (ColumnRef("s"),), part, ord_), "run_min_s"),
        (WindowCall("MAX", (ColumnRef("s"),), part, ord_), "run_max_s"),
    ]

    # Feed as multiple chunks with small output chunk_size
    in_chunks = [chunk.slice(0, 4), chunk.slice(4, 3), chunk.slice(7, 3)]
    stats = OperatorStats(operator="Window")
    out_chunks = list(execute_window(in_chunks, windows, eval_fn=_eval_simple, chunk_size=4, stats=stats))
    assert stats.rows_in == 10
    assert stats.rows_out == 10
    assert stats.chunks_out == 3
    got = _collect_rows(out_chunks)

    con = duckdb.connect()
    con.register("t", chunk.to_arrow())
    expected = con.sql(
        """
        SELECT
            id, p, k, v, f, s,
            SUM(v) OVER (PARTITION BY p ORDER BY k ASC),
            AVG(v) OVER (PARTITION BY p ORDER BY k ASC),
            MIN(v) OVER (PARTITION BY p ORDER BY k ASC),
            MAX(v) OVER (PARTITION BY p ORDER BY k ASC),
            COUNT(v) OVER (PARTITION BY p ORDER BY k ASC),
            COUNT(*) OVER (PARTITION BY p ORDER BY k ASC),
            SUM(f) OVER (PARTITION BY p ORDER BY k ASC),
            MIN(s) OVER (PARTITION BY p ORDER BY k ASC),
            MAX(s) OVER (PARTITION BY p ORDER BY k ASC)
        FROM t
        ORDER BY id
        """
    ).fetchall()
    _assert_rows_close(got, expected)


def test_window_whole_partition_aggregates_and_all_nulls_matches_duckdb() -> None:
    chunk = DataChunk(
        columns={
            "id": ColumnVector.from_pylist([0, 1, 2, 3, 4, 5], DataType.INT64),
            "p": ColumnVector.from_pylist([1, 1, 2, 2, None, None], DataType.INT64),
            "v": ColumnVector.from_pylist([None, None, 10, 30, 5, None], DataType.INT64),
            "b": ColumnVector.from_pylist([None, None, True, False, True, True], DataType.BOOL),
            "f": ColumnVector.from_pylist([None, None, 1.0, float("nan"), -2.5, 3.5], DataType.FLOAT64),
        }
    )
    part = (ColumnRef("p"),)
    windows = [
        (WindowCall("SUM", (ColumnRef("v"),), part, ()), "sum_v"),
        (WindowCall("AVG", (ColumnRef("v"),), part, ()), "avg_v"),
        (WindowCall("MIN", (ColumnRef("v"),), part, ()), "min_v"),
        (WindowCall("MAX", (ColumnRef("v"),), part, ()), "max_v"),
        (WindowCall("COUNT", (ColumnRef("v"),), part, ()), "cnt_v"),
        (WindowCall("COUNT", (), part, ()), "cnt_star"),
        (WindowCall("MIN", (ColumnRef("b"),), part, ()), "min_b"),
        (WindowCall("MAX", (ColumnRef("b"),), part, ()), "max_b"),
        (WindowCall("MIN", (ColumnRef("f"),), part, ()), "min_f"),
        (WindowCall("MAX", (ColumnRef("f"),), part, ()), "max_f"),
        # Global whole-table aggregate (no PARTITION BY, no ORDER BY)
        (WindowCall("SUM", (ColumnRef("v"),), (), ()), "global_sum_v"),
    ]

    got = _collect_rows(list(execute_window([chunk], windows, eval_fn=_eval_simple)))

    con = duckdb.connect()
    con.register("t", chunk.to_arrow())
    expected = con.sql(
        """
        SELECT
            id, p, v, b, f,
            SUM(v) OVER (PARTITION BY p),
            AVG(v) OVER (PARTITION BY p),
            MIN(v) OVER (PARTITION BY p),
            MAX(v) OVER (PARTITION BY p),
            COUNT(v) OVER (PARTITION BY p),
            COUNT(*) OVER (PARTITION BY p),
            MIN(b) OVER (PARTITION BY p),
            MAX(b) OVER (PARTITION BY p),
            MIN(f) OVER (PARTITION BY p),
            MAX(f) OVER (PARTITION BY p),
            SUM(v) OVER ()
        FROM t
        ORDER BY id
        """
    ).fetchall()
    _assert_rows_close(got, expected)


def test_window_multiple_different_specs_preserve_alignment() -> None:
    chunk = DataChunk(
        columns={
            "id": ColumnVector.from_pylist([0, 1, 2, 3, 4, 5], DataType.INT64),
            "dept": ColumnVector.from_pylist(["eng", "sales", "eng", "sales", "eng", "sales"], DataType.STRING),
            "loc": ColumnVector.from_pylist(["us", "us", "eu", "eu", "us", "eu"], DataType.STRING),
            "sal": ColumnVector.from_pylist([100, 80, 120, 90, 100, 110], DataType.INT64),
        }
    )
    windows = [
        (
            WindowCall("SUM", (ColumnRef("sal"),), (ColumnRef("dept"),), (OrderByItem(ColumnRef("sal")),)),
            "dept_run_sum",
        ),
        (
            WindowCall("RANK", (), (ColumnRef("loc"),), (OrderByItem(ColumnRef("sal"), ascending=False),)),
            "loc_sal_rank",
        ),
        (
            WindowCall("AVG", (ColumnRef("sal"),), (ColumnRef("dept"), ColumnRef("loc")), ()),
            "dept_loc_avg",
        ),
    ]
    got = _collect_rows(list(execute_window([chunk], windows, eval_fn=_eval_simple)))

    con = duckdb.connect()
    con.register("t", chunk.to_arrow())
    expected = con.sql(
        """
        SELECT
            id, dept, loc, sal,
            SUM(sal) OVER (PARTITION BY dept ORDER BY sal ASC),
            RANK() OVER (PARTITION BY loc ORDER BY sal DESC),
            AVG(sal) OVER (PARTITION BY dept, loc)
        FROM t
        ORDER BY id
        """
    ).fetchall()
    _assert_rows_close(got, expected)


def test_window_float_no_cross_partition_cancellation() -> None:
    # Partition 0 has 1e16; Partition 1 has 1.0 and 2.0.
    # Naive global cumsum subtraction would lose precision (1e16 + 1.0 - 1e16 == 0.0).
    chunk = DataChunk(
        columns={
            "p": ColumnVector.from_pylist([0, 1, 1], DataType.INT64),
            "k": ColumnVector.from_pylist([1, 1, 2], DataType.INT64),
            "v": ColumnVector.from_pylist([1e16, 1.0, 2.0], DataType.FLOAT64),
        }
    )
    windows = [
        (
            WindowCall("SUM", (ColumnRef("v"),), (ColumnRef("p"),), (OrderByItem(ColumnRef("k")),)),
            "run_sum",
        )
    ]
    got = _collect_rows(list(execute_window([chunk], windows, eval_fn=_eval_simple)))
    assert got == [(0, 1, 1e16, 1e16), (1, 1, 1.0, 1.0), (1, 2, 2.0, 3.0)]


def test_window_edge_cases_and_errors() -> None:
    empty = DataChunk(columns={"x": ColumnVector.from_pylist([], DataType.INT64)})
    assert list(execute_window([empty], [(WindowCall("ROW_NUMBER"), "rn")], eval_fn=_eval_simple)) == []

    chunk = DataChunk(columns={"x": ColumnVector.from_pylist([1, 2], DataType.INT64)})
    # No windows -> passthrough
    assert _collect_rows(list(execute_window([chunk], [], eval_fn=_eval_simple))) == [(1,), (2,)]

    # Single-row chunk & all-null flat string MIN/MAX & TIMESTAMP MIN/MAX
    one = DataChunk(
        columns={
            "s": ColumnVector.from_pylist([None], DataType.STRING),
            "ts": ColumnVector.from_pylist([1_700_000_000_000_000], DataType.TIMESTAMP),
        }
    )
    res_one = _collect_rows(
        list(
            execute_window(
                [one],
                [
                    (WindowCall("MIN", (ColumnRef("s"),), (), ()), "min_s"),
                    (WindowCall("MAX", (ColumnRef("s"),), (), ()), "max_s"),
                    (WindowCall("MIN", (ColumnRef("ts"),), (), (OrderByItem(ColumnRef("ts")),)), "min_ts"),
                    (WindowCall("ROW_NUMBER", (), (), (OrderByItem(ColumnRef("ts")),)), "rn"),
                    (WindowCall("RANK", (), (), (OrderByItem(ColumnRef("ts")),)), "rk"),
                    (WindowCall("DENSE_RANK", (), (), (OrderByItem(ColumnRef("ts")),)), "drk"),
                ],
                eval_fn=_eval_simple,
            )
        )
    )
    assert res_one == [(None, 1_700_000_000_000_000, None, None, 1_700_000_000_000_000, 1, 1, 1)]

    with pytest.raises(ExecutionError):
        list(execute_window([chunk], [(WindowCall("UNKNOWN_FN"), "u")], eval_fn=_eval_simple))

    with pytest.raises(ExecutionError):
        list(execute_window([chunk], [(WindowCall("SUM", ()), "s")], eval_fn=_eval_simple))

    with pytest.raises(ExecutionError):
        list(execute_topn([chunk], [], limit=-1, eval_fn=_eval_simple))

    with pytest.raises(ExecutionError):
        list(execute_topn([chunk], [], limit=1, offset=-1, eval_fn=_eval_simple))

    with pytest.raises(ExecutionError):
        list(execute_sort([chunk], [], chunk_size=0, eval_fn=_eval_simple))


def test_topn_all_null_first_chunk_and_selection_vector() -> None:
    c1 = DataChunk(
        columns={
            "x": ColumnVector.from_pylist([None, None, None, None], DataType.INT64),
            "id": ColumnVector.from_pylist([0, 1, 2, 3], DataType.INT64),
        }
    )
    c2_raw = DataChunk(
        columns={
            "x": ColumnVector.from_pylist([99, 5, 2, None, 1, 7], DataType.INT64),
            "id": ColumnVector.from_pylist([10, 11, 12, 13, 14, 15], DataType.INT64),
        }
    )
    c2 = c2_raw.select(np.array([1, 2, 3, 4], dtype=np.int32))  # [5, 2, None, 1]

    for nulls_first in (False, True):
        order_by = [OrderByItem(ColumnRef("x"), ascending=True, nulls_first=nulls_first)]
        got = _collect_rows(
            list(execute_topn([c1, c2], order_by, limit=3, eval_fn=_eval_simple))
        )
        exp = _collect_rows(list(execute_sort([c1, c2], order_by, eval_fn=_eval_simple)))[:3]
        assert got == exp


def test_window_multi_key_order_by_matches_duckdb() -> None:
    chunk = DataChunk(
        columns={
            "id": ColumnVector.from_pylist(list(range(8)), DataType.INT64),
            "p": ColumnVector.from_pylist([1, 1, 1, 1, 2, 2, 2, 2], DataType.INT64),
            "k1": ColumnVector.from_pylist([1, 1, 1, 2, 1, 1, 2, 2], DataType.INT64),
            "k2": ColumnVector.from_pylist([10, 10, 20, 5, None, None, 3, 3], DataType.INT64),
            "v": ColumnVector.from_pylist([1, 2, 3, 4, 10, 20, 30, 40], DataType.INT64),
        }
    )
    # Apply a selection vector before passing into execute_window
    sel = chunk.select(np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32))
    ord_ = (
        OrderByItem(ColumnRef("k1"), ascending=True),
        OrderByItem(ColumnRef("k2"), ascending=False, nulls_first=True),
    )
    windows = [
        (WindowCall("RANK", (), (ColumnRef("p"),), ord_), "rk"),
        (WindowCall("DENSE_RANK", (), (ColumnRef("p"),), ord_), "drk"),
        (WindowCall("SUM", (ColumnRef("v"),), (ColumnRef("p"),), ord_), "run_sum"),
    ]
    got = _collect_rows(list(execute_window([sel], windows, eval_fn=_eval_simple)))

    con = duckdb.connect()
    con.register("t", chunk.to_arrow())
    expected = con.sql(
        """
        SELECT
            id, p, k1, k2, v,
            RANK() OVER (PARTITION BY p ORDER BY k1 ASC, k2 DESC NULLS FIRST),
            DENSE_RANK() OVER (PARTITION BY p ORDER BY k1 ASC, k2 DESC NULLS FIRST),
            SUM(v) OVER (PARTITION BY p ORDER BY k1 ASC, k2 DESC NULLS FIRST)
        FROM t
        ORDER BY id
        """
    ).fetchall()
    assert got == expected
