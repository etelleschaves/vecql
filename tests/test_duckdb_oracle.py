"""Tests for DuckDB differential SQL oracle, result comparator, and Hypothesis query fuzzer."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vecql.oracle import (
    NAN,
    DuckDBOracle,
    compare_results,
    generate_random_queries,
    make_star_schema_tables,
    normalize_value,
)

# ---------------------------------------------------------------------------
# Unit tests for normalize_value
# ---------------------------------------------------------------------------


class TestNormalizeValue:
    def test_primitives_and_numpy(self) -> None:
        assert normalize_value(None) is None

        b_true = normalize_value(True)
        b_false = normalize_value(np.bool_(False))
        assert b_true is True and type(b_true) is bool
        assert b_false is False and type(b_false) is bool

        i_val = normalize_value(np.int64(42))
        assert i_val == 42 and type(i_val) is int

        assert normalize_value("hello") == "hello"
        assert normalize_value(b"bytes-ok") == "bytes-ok"
        assert normalize_value(pa.scalar(99, type=pa.int64())) == 99
        assert normalize_value(pa.scalar(None, type=pa.int64())) is None

    def test_floats_nan_inf_and_neg_zero(self) -> None:
        assert normalize_value(1.23456789, float_digits=6) == 1.234568
        assert normalize_value(np.float64(1.23456789), float_digits=3) == 1.235

        z = normalize_value(-0.0)
        assert z == 0.0 and not math.copysign(1.0, z) < 0

        assert normalize_value(float("inf")) == float("inf")
        assert normalize_value(float("-inf")) == float("-inf")

        n1 = normalize_value(float("nan"))
        n2 = normalize_value(np.float64("nan"))
        n3 = normalize_value(Decimal("NaN"))
        assert math.isnan(n1)
        assert n1 == n2 == n3 == NAN
        assert n1 != None  # noqa: E711
        assert n1 != "NaN"
        assert n1 != 0.0

    def test_decimal_and_datetime(self) -> None:
        assert normalize_value(Decimal("123")) == 123
        assert type(normalize_value(Decimal("123"))) is int
        assert normalize_value(Decimal("12.3456789"), float_digits=4) == 12.3457

        dt_naive = datetime(2024, 1, 1, 12, 30, 45, 123456)
        dt_utc = datetime(2024, 1, 1, 12, 30, 45, 123456, tzinfo=timezone.utc)
        expected_us = pa.array([dt_naive], type=pa.timestamp("us")).cast(pa.int64())[0].as_py()
        assert normalize_value(dt_naive) == expected_us
        assert normalize_value(dt_utc) == expected_us
        assert normalize_value(np.datetime64("2024-01-01T12:30:45.123456")) == expected_us
        assert normalize_value(np.datetime64("NaT", "us")) is None

        d = date(1969, 12, 31)
        expected_date_us = pa.array([d], type=pa.date32()).cast(pa.timestamp("us")).cast(pa.int64())[0].as_py()
        assert normalize_value(d) == expected_date_us


# ---------------------------------------------------------------------------
# Unit tests for compare_results
# ---------------------------------------------------------------------------


class TestCompareResults:
    def test_exact_match_ordered_and_empty(self) -> None:
        assert compare_results([], [], ordered=True) == (True, "OK")
        assert compare_results([], [], ordered=False) == (True, "OK")

        dt = datetime(2024, 6, 15, 8, 0, 0)
        dt_us = normalize_value(dt)
        vecql_rows = [
            (1, "alpha", True, 3.5, None, dt_us),
            (2, "beta", False, float("nan"), 10, None),
        ]
        duckdb_rows = [
            (1, "alpha", True, 3.5, None, dt),
            (2, "beta", False, float("nan"), Decimal("10"), None),
        ]
        assert compare_results(vecql_rows, duckdb_rows, ordered=True) == (True, "OK")
        assert compare_results(vecql_rows, duckdb_rows, ordered=False) == (True, "OK")

    def test_unordered_multiset_and_duplicates(self) -> None:
        v_rows = [(2, None, "b"), (1, 10, "a"), (None, 5, None), (1, 10, "a")]
        d_rows = [(None, 5, None), (1, 10, "a"), (2, None, "b"), (1, 10, "a")]
        assert compare_results(v_rows, d_rows, ordered=False) == (True, "OK")

        ok_ord, msg_ord = compare_results(v_rows, d_rows, ordered=True)
        assert not ok_ord
        assert "Ordered" in msg_ord

        # Multiplicity difference must fail
        ok_dup, msg_dup = compare_results(
            [(1, "a"), (1, "a"), (2, "b")],
            [(1, "a"), (2, "b"), (2, "b")],
            ordered=False,
        )
        assert not ok_dup
        assert "mismatch" in msg_dup.lower()

    def test_float_tolerance(self) -> None:
        # Within absolute tolerance (|b| < 1 -> max(1.0, |b|) = 1.0)
        assert compare_results([(0.5 + 9e-6,)], [(0.5,)], float_tol=1e-5) == (True, "OK")
        # Outside tolerance
        ok, msg = compare_results([(0.5 + 2e-5,)], [(0.5,)], float_tol=1e-5)
        assert not ok
        assert "col 0" in msg

        # Within relative tolerance (|b| = 1e6 -> allowed diff = 10.0)
        assert compare_results([(1_000_005.0,)], [(1_000_000.0,)], float_tol=1e-5) == (True, "OK")
        ok_big, _ = compare_results([(1_000_020.0,)], [(1_000_000.0,)], float_tol=1e-5)
        assert not ok_big

        # Unordered rows with tiny float jitter on primary sort column
        v_jitter = [(1.0000001, "a"), (1.0, "b")]
        d_jitter = [(1.0, "a"), (1.0000001, "b")]
        assert compare_results(v_jitter, d_jitter, ordered=False, float_tol=1e-5) == (True, "OK")

        # Inf signs
        assert compare_results([(float("inf"),)], [(float("inf"),)]) == (True, "OK")
        ok_inf, _ = compare_results([(float("inf"),)], [(float("-inf"),)])
        assert not ok_inf

    def test_null_and_type_strictness(self) -> None:
        # NULL never matches falsy values or NaN
        for non_null in (0, 0.0, False, "", float("nan")):
            ok, msg = compare_results([(None,)], [(non_null,)])
            assert not ok, f"NULL should not match {non_null!r}"
            assert "mismatch" in msg.lower()

        # bool must never match int (even though True == 1 in Python)
        ok_t, _ = compare_results([(True,)], [(1,)])
        ok_f, _ = compare_results([(False,)], [(0,)])
        assert not ok_t
        assert not ok_f

        # int vs str must fail
        ok_s, _ = compare_results([(1,)], [("1",)])
        assert not ok_s

    def test_row_and_column_count_mismatch(self) -> None:
        ok_r, msg_r = compare_results([(1,)], [(1,), (2,)])
        assert not ok_r
        assert "Row count mismatch" in msg_r
        assert "vecql=1" in msg_r and "duckdb=2" in msg_r

        ok_c, msg_c = compare_results([(1, 2)], [(1, 2, 3)])
        assert not ok_c
        assert "Column count mismatch" in msg_c


# ---------------------------------------------------------------------------
# Tests for generate_random_queries + live DuckDB execution
# ---------------------------------------------------------------------------


class TestGenerateRandomQueries:
    def test_determinism_and_feature_coverage(self) -> None:
        assert generate_random_queries(seed=42, count=0) == []

        q1 = generate_random_queries(seed=42, count=50)
        q2 = generate_random_queries(seed=42, count=50)
        q3 = generate_random_queries(seed=99, count=50)

        assert len(q1) == 50
        assert q1 == q2
        assert q1 != q3

        all_sql = "\n".join(sql for sql, _ in q1)
        required_tokens = [
            "WHERE",
            "AND",
            "OR",
            "NOT",
            "IS NULL",
            "IS NOT NULL",
            "BETWEEN",
            "IN (",
            "LIKE",
            "CASE WHEN",
            "COALESCE",
            "GROUP BY",
            "COUNT(*)",
            "COUNT(",
            "SUM(",
            "AVG(",
            "MIN(",
            "MAX(",
            "HAVING",
            "INNER JOIN",
            "LEFT JOIN",
            "ORDER BY",
            "ASC",
            "DESC",
            "LIMIT",
            "OFFSET",
            "DISTINCT",
            "ROW_NUMBER()",
            "RANK()",
            "OVER (PARTITION BY",
        ]
        for token in required_tokens:
            assert token in all_sql, f"Generated queries missing required SQL construct: {token!r}"

        ordered_flags = {is_ordered for _, is_ordered in q1}
        assert ordered_flags == {True, False}

    @pytest.mark.parametrize("seed,count", [(42, 70), (7, 35)])
    def test_every_generated_query_executes_cleanly_on_duckdb(self, seed: int, count: int) -> None:
        facts, dims = make_star_schema_tables(seed=seed)
        conn = duckdb.connect(":memory:")
        try:
            conn.register("facts", facts)
            conn.register("dims", dims)

            queries = generate_random_queries(seed=seed, count=count)
            assert len(queries) == count

            for idx, (sql, is_ordered) in enumerate(queries):
                rows = conn.execute(sql).fetchall()
                ok, msg = compare_results(rows, rows, ordered=is_ordered)
                assert ok, f"Query #{idx} failed self-comparison ({msg}): {sql}"
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Unit tests for DuckDBOracle harness (runs even before vecql.engine exists)
# ---------------------------------------------------------------------------


class _FakeVecQLDatabase:
    """DuckDB-backed stub mimicking `vecql.engine.Database` to verify DuckDBOracle plumbing."""

    def __init__(self, corrupt_unoptimized: bool = False, corrupt_optimized: bool = False) -> None:
        self._conn = duckdb.connect(":memory:")
        self.calls: list[tuple[str, bool, int]] = []
        self.corrupt_unoptimized = corrupt_unoptimized
        self.corrupt_optimized = corrupt_optimized

    def register_arrow(self, name: str, table: pa.Table) -> None:
        self._conn.register(name, table)

    def register_parquet(self, name: str, path: str | Path) -> None:
        escaped = str(path).replace("'", "''")
        self._conn.execute(
            f'CREATE OR REPLACE VIEW "{name}" AS SELECT * FROM read_parquet(\'{escaped}\')'
        )

    def query(self, sql: str, optimize: bool = True, threads: int = 1) -> list[tuple[Any, ...]]:
        self.calls.append((sql, optimize, threads))
        rows = self._conn.execute(sql).fetchall()
        if optimize and self.corrupt_optimized:
            return rows + [(-999,)]
        if (not optimize) and self.corrupt_unoptimized:
            return rows[:-1] if rows else [(-999,)]
        return rows


class TestDuckDBOracleUnit:
    def test_arrow_and_parquet_registration_and_modes(self, tmp_path: Path) -> None:
        facts, dims = make_star_schema_tables(seed=11, num_facts=40, num_dims=5)
        parquet_path = tmp_path / "dims.parquet"
        pq.write_table(dims, parquet_path, row_group_size=4)

        fake_db = _FakeVecQLDatabase()
        with DuckDBOracle(db=fake_db) as oracle:
            oracle.register_arrow("facts", facts)
            oracle.register_parquet("dims", parquet_path)

            sql = (
                "SELECT f.id, f.val, d.region FROM facts f "
                "LEFT JOIN dims d ON f.grp = d.grp ORDER BY f.id ASC LIMIT 10"
            )
            ok, msg = oracle.assert_equivalent(sql, ordered=True, check_unoptimized=True, threads=2)
            assert (ok, msg) == (True, "OK")
            assert fake_db.calls == [(sql, True, 2), (sql, False, 1)]

            fake_db.calls.clear()
            ok2, msg2 = oracle.assert_equivalent(sql, ordered=True, check_unoptimized=False, threads=4)
            assert (ok2, msg2) == (True, "OK")
            assert fake_db.calls == [(sql, True, 4)]

    def test_detects_optimized_and_unoptimized_mismatch(self) -> None:
        tbl = pa.table({"a": [1, 2, 3]})

        with DuckDBOracle(db=_FakeVecQLDatabase(corrupt_optimized=True)) as oracle:
            oracle.register_arrow("t", tbl)
            ok, msg = oracle.check_equivalent("SELECT a FROM t")
            assert not ok and "optimize=True" in msg
            with pytest.raises(AssertionError, match="optimize=True"):
                oracle.assert_equivalent("SELECT a FROM t")

        with DuckDBOracle(db=_FakeVecQLDatabase(corrupt_unoptimized=True)) as oracle:
            oracle.register_arrow("t", tbl)
            ok, msg = oracle.check_equivalent("SELECT a FROM t", check_unoptimized=True)
            assert not ok and "optimize=False" in msg
            with pytest.raises(AssertionError, match="optimize=False"):
                oracle.assert_equivalent("SELECT a FROM t", check_unoptimized=True)


# ---------------------------------------------------------------------------
# Full DuckDBOracle + Hypothesis differential test suite (runs post-merge)
# ---------------------------------------------------------------------------


@st.composite
def _nullable_facts_table(draw: st.DrawFn) -> pa.Table:
    n = draw(st.integers(min_value=1, max_value=40))
    ids = list(range(1, n + 1))
    grps = draw(st.lists(st.one_of(st.none(), st.integers(min_value=1, max_value=6)), min_size=n, max_size=n))
    vals = draw(st.lists(st.one_of(st.none(), st.integers(min_value=-50, max_value=50)), min_size=n, max_size=n))
    scores = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=n,
            max_size=n,
        )
    )
    flags = draw(st.lists(st.one_of(st.none(), st.booleans()), min_size=n, max_size=n))
    tags = draw(
        st.lists(
            st.one_of(st.none(), st.sampled_from(["alpha", "apex", "beta", "gamma", "delta"])),
            min_size=n,
            max_size=n,
        )
    )
    return pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "grp": pa.array(grps, type=pa.int64()),
            "val": pa.array(vals, type=pa.int64()),
            "score": pa.array(scores, type=pa.float64()),
            "flag": pa.array(flags, type=pa.bool_()),
            "tag": pa.array(tags, type=pa.string()),
        }
    )


@st.composite
def _nullable_dims_table(draw: st.DrawFn) -> pa.Table:
    # Unique non-null keys 1..k plus optional NULL key so joins remain 1-to-many without key duplication
    k = draw(st.integers(min_value=1, max_value=5))
    include_null = draw(st.booleans())
    grps: list[int | None] = list(range(1, k + 1)) + ([None] if include_null else [])
    m = len(grps)
    regions = draw(
        st.lists(
            st.one_of(st.none(), st.sampled_from(["north", "south", "east", "west"])),
            min_size=m,
            max_size=m,
        )
    )
    weights = draw(
        st.lists(
            st.one_of(
                st.none(),
                st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=m,
            max_size=m,
        )
    )
    return pa.table(
        {
            "grp": pa.array(grps, type=pa.int64()),
            "region": pa.array(regions, type=pa.string()),
            "weight": pa.array(weights, type=pa.float64()),
        }
    )


class TestDuckDBOracleDifferential:
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def _require_engine(cls) -> None:
        pytest.importorskip("vecql.engine")

    def test_full_sqlancer_suite_arrow(self) -> None:
        facts, dims = make_star_schema_tables(seed=42, num_facts=200, num_dims=12)
        with DuckDBOracle() as oracle:
            oracle.register_arrow("facts", facts)
            oracle.register_arrow("dims", dims)
            for sql, is_ordered in generate_random_queries(seed=42, count=50):
                oracle.assert_equivalent(
                    sql,
                    ordered=is_ordered,
                    check_unoptimized=True,
                    threads=2,
                )

    def test_parquet_multi_row_group_zone_map_equivalence(self, tmp_path: Path) -> None:
        facts, dims = make_star_schema_tables(seed=101, num_facts=160, num_dims=10)
        facts_pq = tmp_path / "facts.parquet"
        dims_pq = tmp_path / "dims.parquet"
        pq.write_table(facts, facts_pq, row_group_size=32)
        pq.write_table(dims, dims_pq, row_group_size=4)

        with DuckDBOracle() as oracle:
            oracle.register_parquet("facts", facts_pq)
            oracle.register_parquet("dims", dims_pq)
            for sql, is_ordered in generate_random_queries(seed=101, count=21):
                oracle.assert_equivalent(
                    sql,
                    ordered=is_ordered,
                    check_unoptimized=True,
                    threads=2,
                )

    @settings(max_examples=20, deadline=None)
    @given(facts=_nullable_facts_table())
    def test_hypothesis_3vl_expressions_and_distinct(self, facts: pa.Table) -> None:
        with DuckDBOracle() as oracle:
            oracle.register_arrow("facts", facts)
            queries = [
                (
                    "SELECT id, val, CASE WHEN val > 10 THEN 'hi' WHEN val IS NULL THEN 'null' ELSE 'lo' END AS b, "
                    "COALESCE(val, 0) * 2 - 5 AS adj FROM facts "
                    "WHERE (val BETWEEN -20 AND 30 OR flag = TRUE) AND NOT (tag LIKE 'b%')",
                    False,
                ),
                (
                    "SELECT DISTINCT grp, flag, COALESCE(tag, 'none') AS t FROM facts "
                    "WHERE val IS NOT NULL OR score IS NULL",
                    False,
                ),
            ]
            for sql, is_ordered in queries:
                oracle.assert_equivalent(sql, ordered=is_ordered, check_unoptimized=True, threads=2)

    @settings(max_examples=20, deadline=None)
    @given(facts=_nullable_facts_table())
    def test_hypothesis_groupby_aggregates_and_having(self, facts: pa.Table) -> None:
        with DuckDBOracle() as oracle:
            oracle.register_arrow("facts", facts)
            sql = (
                "SELECT grp, COUNT(*) AS cnt, COUNT(val) AS cnt_v, SUM(val) AS sum_v, "
                "AVG(score) AS avg_s, MIN(val) AS min_v, MAX(val) AS max_v "
                "FROM facts GROUP BY grp HAVING COUNT(*) >= 1"
            )
            oracle.assert_equivalent(sql, ordered=False, check_unoptimized=True, threads=2)

    @settings(max_examples=20, deadline=None)
    @given(facts=_nullable_facts_table(), dims=_nullable_dims_table())
    def test_hypothesis_inner_and_left_joins(self, facts: pa.Table, dims: pa.Table) -> None:
        with DuckDBOracle() as oracle:
            oracle.register_arrow("facts", facts)
            oracle.register_arrow("dims", dims)

            inner_sql = (
                "SELECT f.id, f.grp, f.val, d.region, d.weight "
                "FROM facts f INNER JOIN dims d ON f.grp = d.grp "
                "WHERE (f.val IS NOT NULL) AND (d.weight > 1.0 OR d.region IS NULL)"
            )
            left_sql = (
                "SELECT f.id, f.grp, COALESCE(d.region, 'unmatched') AS reg, "
                "COALESCE(f.val, 0) * 2 AS v2 "
                "FROM facts f LEFT JOIN dims d ON f.grp = d.grp "
                "WHERE f.flag = TRUE OR f.flag IS NULL"
            )
            oracle.assert_equivalent(inner_sql, ordered=False, check_unoptimized=True, threads=2)
            oracle.assert_equivalent(left_sql, ordered=False, check_unoptimized=True, threads=2)

    @settings(max_examples=20, deadline=None)
    @given(
        facts=_nullable_facts_table(),
        limit=st.integers(min_value=1, max_value=15),
        offset=st.integers(min_value=0, max_value=10),
    )
    def test_hypothesis_orderby_limit_and_window(
        self, facts: pa.Table, limit: int, offset: int
    ) -> None:
        with DuckDBOracle() as oracle:
            oracle.register_arrow("facts", facts)

            topn_sql = (
                f"SELECT id, COALESCE(val, 0) AS eff_val, tag FROM facts "
                f"ORDER BY eff_val DESC, id ASC LIMIT {limit} OFFSET {offset}"
            )
            win_sql = (
                "SELECT id, grp, val, "
                "ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id ASC) AS rn, "
                "RANK() OVER (PARTITION BY grp ORDER BY COALESCE(val, -999) ASC) AS rnk, "
                "SUM(val) OVER (PARTITION BY grp) AS grp_sum "
                "FROM facts ORDER BY id ASC"
            )
            oracle.assert_equivalent(topn_sql, ordered=True, check_unoptimized=True, threads=2)
            oracle.assert_equivalent(win_sql, ordered=True, check_unoptimized=True, threads=2)

    @settings(max_examples=15, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=10_000))
    def test_hypothesis_random_query_fuzzer(self, seed: int) -> None:
        facts, dims = make_star_schema_tables(seed=seed, num_facts=80, num_dims=8)
        with DuckDBOracle() as oracle:
            oracle.register_arrow("facts", facts)
            oracle.register_arrow("dims", dims)
            for sql, is_ordered in generate_random_queries(seed=seed, count=7):
                oracle.assert_equivalent(sql, ordered=is_ordered, check_unoptimized=True, threads=2)
