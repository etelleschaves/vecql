"""DuckDB differential SQL oracle and deterministic SQLancer-style query fuzzer.

Provides:
- `normalize_value`: canonical scalar normalization across vecql, PyArrow, NumPy, and DuckDB.
- `compare_results`: strict ordered and unordered multiset comparison with NULL/type checks
  and relative/absolute float tolerance.
- `DuckDBOracle`: side-by-side execution harness comparing `vecql` (optimized + unoptimized)
  against in-memory `duckdb` on identical Arrow tables and Parquet files.
- `generate_random_queries`: deterministic SQLancer-style analytical query generator over a
  nullable 2-table star schema (`facts` + `dims`).
"""

from __future__ import annotations

import inspect
import math
import random
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import numpy as np
import pyarrow as pa

from vecql.types import DataChunk

if TYPE_CHECKING:
    from vecql.engine import Database

_EPOCH_DT = datetime(1970, 1, 1)
_EPOCH_DATE = date(1970, 1, 1)


class _CanonicalNaN(float):
    """Float NaN subclass that compares equal to any NaN and is hashable."""

    def __new__(cls) -> _CanonicalNaN:
        return super().__new__(cls, "nan")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, (float, np.floating)) and math.isnan(float(other))

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return hash("__vecql_canonical_nan__")

    def __repr__(self) -> str:
        return "NaN"


NAN = _CanonicalNaN()


def _unwrap_scalar(val: Any) -> Any:
    """Unwrap PyArrow scalars and convert raw engine types without rounding floats."""
    if isinstance(val, pa.Scalar):
        val = val.as_py()

    if val is None:
        return None

    # Check bool BEFORE int because bool is a subclass of int in Python.
    if isinstance(val, (bool, np.bool_)):
        return bool(val)

    if isinstance(val, datetime):
        dt = val.astimezone(timezone.utc).replace(tzinfo=None) if val.tzinfo is not None else val
        delta = dt - _EPOCH_DT
        return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds

    if isinstance(val, date):
        return (val - _EPOCH_DATE).days * 86_400_000_000

    if isinstance(val, np.datetime64):
        if np.isnat(val):
            return None
        return int(val.astype("datetime64[us]").astype(np.int64))

    if isinstance(val, (int, np.integer)):
        return int(val)

    if isinstance(val, Decimal):
        if val.is_nan():
            return NAN
        if val.is_infinite():
            return float(val)
        exponent = val.as_tuple().exponent
        if isinstance(exponent, int) and exponent >= 0:
            return int(val)
        fval = float(val)
        return 0.0 if fval == 0.0 else fval

    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isnan(fval):
            return NAN
        if fval == 0.0:
            return 0.0
        return fval

    if isinstance(val, str):
        return val

    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val).decode("utf-8", errors="replace")

    return val


def normalize_value(val: Any, float_digits: int = 6) -> Any:
    """Normalize a scalar value for cross-engine comparison.

    - `None` -> `None`
    - `bool` / `np.bool_` -> `bool`
    - `datetime` / `date` / `np.datetime64` -> `int` microseconds since Unix epoch
    - `int` / `np.integer` -> `int`
    - `float` / `np.floating` / `Decimal` -> `NAN` for NaN, `±inf` unchanged,
      or rounded `float` (with `-0.0` canonicalized to `0.0`)
    - `str` -> `str`
    """
    unwrapped = _unwrap_scalar(val)
    if unwrapped is None or isinstance(unwrapped, (bool, int, str)):
        return unwrapped
    if isinstance(unwrapped, float):
        if math.isnan(unwrapped):
            return NAN
        if math.isinf(unwrapped):
            return unwrapped
        rounded = round(unwrapped, float_digits)
        return 0.0 if rounded == 0.0 else rounded
    return unwrapped


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _values_equal(a: Any, b: Any, float_tol: float) -> bool:
    """Strictly compare two unwrapped scalar values."""
    if a is None or b is None:
        return a is None and b is None

    # bool must match bool exclusively (never int 0/1).
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b

    # str must match str exclusively.
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b

    # Both int -> exact integer equality.
    if isinstance(a, int) and isinstance(b, int):
        return a == b

    # Numeric comparison when at least one side is float.
    if _is_number(a) and _is_number(b):
        fa = float(a)
        fb = float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) <= float_tol * max(1.0, abs(fb))

    return bool(type(a) is type(b) and a == b)


def _rows_equal(row_a: tuple[Any, ...], row_b: tuple[Any, ...], float_tol: float) -> bool:
    if len(row_a) != len(row_b):
        return False
    return all(_values_equal(a, b, float_tol) for a, b in zip(row_a, row_b))


def _canonical_value_key(val: Any, round_digits: int | None) -> tuple[int, int, Any]:
    """NULL-safe, totally-ordered sort key for multiset comparison."""
    if val is None:
        return (0, 0, 0)
    if isinstance(val, bool):
        return (1, 0, int(val))
    if isinstance(val, (int, float)):
        if isinstance(val, float):
            if math.isnan(val):
                return (2, 2, 0.0)
            if math.isinf(val):
                return (2, 1 if val > 0 else -1, 0.0)
        if round_digits is not None:
            rounded = round(float(val), round_digits)
            if rounded == 0.0:
                rounded = 0.0
            return (2, 0, rounded)
        return (2, 0, val)
    if isinstance(val, str):
        return (3, 0, val)
    return (4, 0, repr(val))


def _canonical_row_key(row: tuple[Any, ...], round_digits: int | None) -> tuple[tuple[int, int, Any], ...]:
    return tuple(_canonical_value_key(v, round_digits) for v in row)


def _find_first_diffs(
    v_rows: list[tuple[Any, ...]],
    d_rows: list[tuple[Any, ...]],
    float_tol: float,
    max_diffs: int = 5,
) -> list[str]:
    diffs: list[str] = []
    for row_idx, (vr, dr) in enumerate(zip(v_rows, d_rows)):
        if len(vr) != len(dr):
            diffs.append(
                f"row {row_idx}: column count mismatch vecql={len(vr)} vs duckdb={len(dr)} "
                f"(vecql={vr!r}, duckdb={dr!r})"
            )
        else:
            for col_idx, (va, db) in enumerate(zip(vr, dr)):
                if not _values_equal(va, db, float_tol):
                    diffs.append(
                        f"row {row_idx} col {col_idx}: vecql={va!r} ({type(va).__name__}) "
                        f"!= duckdb={db!r} ({type(db).__name__}) "
                        f"[full row vecql={vr!r}, duckdb={dr!r}]"
                    )
                    break
        if len(diffs) >= max_diffs:
            break
    return diffs


def compare_results(
    vecql_rows: list[tuple[Any, ...]],
    duckdb_rows: list[tuple[Any, ...]],
    ordered: bool = False,
    float_tol: float = 1e-5,
) -> tuple[bool, str]:
    """Compare query results from vecql and DuckDB.

    Strictly checks row count, column count, NULL equivalence, exact int/bool/string
    equality, and float tolerance `abs(a - b) <= float_tol * max(1.0, abs(b))`.
    When `ordered=False`, compares rows as multisets using a NULL-safe canonical sort key
    and pairwise float-tolerant comparison.
    """
    v_norm = [tuple(_unwrap_scalar(v) for v in row) for row in vecql_rows]
    d_norm = [tuple(_unwrap_scalar(v) for v in row) for row in duckdb_rows]

    if len(v_norm) != len(d_norm):
        return (
            False,
            f"Row count mismatch: vecql={len(v_norm)}, duckdb={len(d_norm)}. "
            f"Sample vecql={v_norm[:3]!r}; sample duckdb={d_norm[:3]!r}",
        )

    if not v_norm:
        return True, "OK"

    expected_cols = len(d_norm[0])
    for idx, row in enumerate(d_norm):
        if len(row) != expected_cols:
            return (
                False,
                f"Inconsistent duckdb column count at row {idx}: got {len(row)}, expected {expected_cols}",
            )
    for idx, row in enumerate(v_norm):
        if len(row) != expected_cols:
            return (
                False,
                f"Column count mismatch at row {idx}: vecql has {len(row)} cols, "
                f"duckdb has {expected_cols} cols (vecql={row!r}, duckdb={d_norm[idx]!r})",
            )

    if ordered:
        diffs = _find_first_diffs(v_norm, d_norm, float_tol)
        if not diffs:
            return True, "OK"
        return False, "Ordered result mismatch:\n  " + "\n  ".join(diffs)

    # Unordered multiset comparison: try exact canonical sort first, then quantized sort
    # (which aligns secondary columns when floats differ by tiny FP noise within float_tol).
    v_exact = sorted(v_norm, key=lambda r: _canonical_row_key(r, None))
    d_exact = sorted(d_norm, key=lambda r: _canonical_row_key(r, None))
    exact_diffs = _find_first_diffs(v_exact, d_exact, float_tol)
    if not exact_diffs:
        return True, "OK"

    if float_tol > 0:
        tol_digits = max(0, -int(math.floor(math.log10(float_tol))) - 1)
        for digits in (tol_digits, tol_digits + 1):
            v_q = sorted(v_norm, key=lambda r: _canonical_row_key(r, digits))
            d_q = sorted(d_norm, key=lambda r: _canonical_row_key(r, digits))
            if not _find_first_diffs(v_q, d_q, float_tol, max_diffs=1):
                return True, "OK"

    return False, "Unordered multiset mismatch:\n  " + "\n  ".join(exact_diffs)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _extract_rows(result: Any) -> list[tuple[Any, ...]]:
    """Convert any vecql execution result shape into `list[tuple[Any, ...]]`."""
    if isinstance(result, DataChunk):
        return result.to_rows()
    if isinstance(result, pa.Table):
        if result.num_rows == 0:
            return []
        cols = [col.to_pylist() for col in result.columns]
        return list(zip(*cols))
    if hasattr(result, "to_rows") and callable(result.to_rows):
        return list(result.to_rows())
    if hasattr(result, "fetchall") and callable(result.fetchall):
        return [tuple(r) for r in result.fetchall()]
    if hasattr(result, "rows"):
        rows_attr = result.rows
        rows = rows_attr() if callable(rows_attr) else rows_attr
        return [tuple(r) for r in rows]
    if hasattr(result, "chunk") and isinstance(result.chunk, DataChunk):
        return result.chunk.to_rows()
    if hasattr(result, "to_arrow") and callable(result.to_arrow):
        return _extract_rows(result.to_arrow())
    return [tuple(r) for r in result]


class DuckDBOracle:
    """Differential test oracle comparing `vecql.engine.Database` against in-memory DuckDB."""

    def __init__(
        self,
        db: Database | Any | None = None,
        duckdb_conn: duckdb.DuckDBPyConnection | None = None,
        float_tol: float = 1e-5,
    ) -> None:
        if db is None:
            from vecql.engine import Database as VecQLDatabase

            self.db: Any = VecQLDatabase()
        else:
            self.db = db
        self.conn: duckdb.DuckDBPyConnection = (
            duckdb_conn if duckdb_conn is not None else duckdb.connect(":memory:")
        )
        self.float_tol = float_tol
        self._arrow_tables: dict[str, pa.Table] = {}

    def close(self) -> None:
        """Close the underlying in-memory DuckDB connection."""
        self.conn.close()

    def __enter__(self) -> DuckDBOracle:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def register_arrow(self, name: str, table: pa.Table) -> None:
        """Register the exact same Arrow table into both vecql and DuckDB."""
        self._arrow_tables[name] = table
        if hasattr(self.db, "register_arrow"):
            self.db.register_arrow(name, table)
        elif hasattr(self.db, "register"):
            self.db.register(name, table)
        else:
            raise AttributeError("vecql database object has no register_arrow or register method")
        self.conn.register(name, table)

    def register_parquet(self, name: str, path: str | Path) -> None:
        """Register the exact same Parquet file into both vecql and DuckDB."""
        path_str = str(Path(path))
        if hasattr(self.db, "register_parquet"):
            self.db.register_parquet(name, path_str)
        elif hasattr(self.db, "register"):
            self.db.register(name, path_str)
        else:
            raise AttributeError("vecql database object has no register_parquet or register method")
        escaped_path = path_str.replace("'", "''")
        self.conn.execute(
            f"CREATE OR REPLACE VIEW {_quote_ident(name)} AS SELECT * FROM read_parquet('{escaped_path}')"
        )

    def _run_vecql(self, sql: str, optimize: bool = True, threads: int = 1) -> list[tuple[Any, ...]]:
        fn = None
        for attr in ("query", "execute"):
            cand = getattr(self.db, attr, None)
            if callable(cand):
                sig = inspect.signature(cand)
                if "optimize" in sig.parameters:
                    fn = cand
                    break
                if fn is None:
                    fn = cand
        if fn is None:
            raise AttributeError("vecql database object has no query or execute method")

        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw or "optimize" in sig.parameters:
            kwargs["optimize"] = optimize
        if has_var_kw or "threads" in sig.parameters:
            kwargs["threads"] = threads

        res = fn(sql, **kwargs)
        return _extract_rows(res)

    def _run_duckdb(self, sql: str) -> list[tuple[Any, ...]]:
        return self.conn.execute(sql).fetchall()

    def check_equivalent(
        self,
        sql: str,
        ordered: bool = False,
        check_unoptimized: bool = True,
        threads: int = 1,
    ) -> tuple[bool, str]:
        """Execute `sql` on DuckDB and vecql (optimized + optionally unoptimized) and compare."""
        duckdb_rows = self._run_duckdb(sql)
        opt_rows = self._run_vecql(sql, optimize=True, threads=threads)

        ok, msg = compare_results(opt_rows, duckdb_rows, ordered=ordered, float_tol=self.float_tol)
        if not ok:
            return (
                False,
                f"vecql(optimize=True, threads={threads}) != duckdb for SQL:\n{sql}\n{msg}",
            )

        if check_unoptimized:
            unopt_rows = self._run_vecql(sql, optimize=False, threads=1)
            ok_u, msg_u = compare_results(
                unopt_rows, duckdb_rows, ordered=ordered, float_tol=self.float_tol
            )
            if not ok_u:
                return (
                    False,
                    f"vecql(optimize=False, threads=1) != duckdb for SQL:\n{sql}\n{msg_u}",
                )

        return True, "OK"

    def assert_equivalent(
        self,
        sql: str,
        ordered: bool = False,
        check_unoptimized: bool = True,
        threads: int = 1,
    ) -> tuple[bool, str]:
        """Execute `sql` on DuckDB and vecql (optimized + unoptimized), asserting all match."""
        ok, msg = self.check_equivalent(
            sql,
            ordered=ordered,
            check_unoptimized=check_unoptimized,
            threads=threads,
        )
        if not ok:
            raise AssertionError(msg)
        return ok, msg


# ---------------------------------------------------------------------------
# Deterministic SQLancer-style analytical query generator
# ---------------------------------------------------------------------------

_TAGS = ("alpha", "apex", "beta", "berry", "gamma", "delta", "omega")
_REGIONS = ("north", "south", "east", "west")
_LIKE_PATTERNS = ("a%", "%a", "%e%", "b___", "____a", "%r%", "g%")


def make_star_schema_tables(
    seed: int = 42,
    num_facts: int = 200,
    num_dims: int = 12,
) -> tuple[pa.Table, pa.Table]:
    """Build deterministic nullable `facts` and `dims` Arrow tables for the query fuzzer.

    Schema:
    - `facts(id INT64, grp INT64, val INT64, score FLOAT64, flag BOOL, tag STRING)`
    - `dims(grp INT64, region STRING, weight FLOAT64)`
    """
    rng = random.Random(seed)

    # dims: unique grp values 1..num_dims plus one NULL grp row to exercise 3VL join semantics
    dim_grps: list[int | None] = list(range(1, num_dims + 1)) + [None]
    dim_regions: list[str | None] = [
        None if rng.random() < 0.2 else rng.choice(_REGIONS) for _ in dim_grps
    ]
    dim_weights: list[float | None] = [
        None if rng.random() < 0.2 else round(rng.uniform(0.5, 5.0), 2) for _ in dim_grps
    ]
    dims = pa.table(
        {
            "grp": pa.array(dim_grps, type=pa.int64()),
            "region": pa.array(dim_regions, type=pa.string()),
            "weight": pa.array(dim_weights, type=pa.float64()),
        }
    )

    # facts: id is 1..num_facts (non-null unique), other columns contain NULLs.
    # grp includes values beyond num_dims to ensure LEFT JOIN emits NULL-padded rows.
    fact_ids = list(range(1, num_facts + 1))
    fact_grps: list[int | None] = [
        None if rng.random() < 0.15 else rng.randint(1, num_dims + 3) for _ in fact_ids
    ]
    fact_vals: list[int | None] = [
        None if rng.random() < 0.18 else rng.randint(-30, 100) for _ in fact_ids
    ]
    fact_scores: list[float | None] = [
        None if rng.random() < 0.18 else round(rng.uniform(-20.0, 100.0), 2) for _ in fact_ids
    ]
    fact_flags: list[bool | None] = [
        None if rng.random() < 0.2 else rng.choice((True, False)) for _ in fact_ids
    ]
    fact_tags: list[str | None] = [
        None if rng.random() < 0.18 else rng.choice(_TAGS) for _ in fact_ids
    ]

    facts = pa.table(
        {
            "id": pa.array(fact_ids, type=pa.int64()),
            "grp": pa.array(fact_grps, type=pa.int64()),
            "val": pa.array(fact_vals, type=pa.int64()),
            "score": pa.array(fact_scores, type=pa.float64()),
            "flag": pa.array(fact_flags, type=pa.bool_()),
            "tag": pa.array(fact_tags, type=pa.string()),
        }
    )
    return facts, dims


def _rand_atomic_pred(rng: random.Random, prefix: str = "") -> str:
    p = f"{prefix}." if prefix else ""
    kind = rng.randint(0, 8)
    if kind == 0:
        op = rng.choice(("=", "!=", "<", "<=", ">", ">="))
        return f"{p}val {op} {rng.randint(-15, 75)}"
    if kind == 1:
        op = rng.choice(("<", "<=", ">", ">="))
        return f"{p}score {op} {round(rng.uniform(-10.0, 80.0), 1)}"
    if kind == 2:
        return f"{p}flag = {rng.choice(('TRUE', 'FALSE'))}"
    if kind == 3:
        col = rng.choice(("val", "score", "flag", "tag", "grp"))
        null_op = rng.choice(("IS NULL", "IS NOT NULL"))
        return f"{p}{col} {null_op}"
    if kind == 4:
        lo = rng.randint(-20, 40)
        hi = lo + rng.randint(5, 50)
        neg = rng.choice(("", "NOT "))
        return f"{p}val {neg}BETWEEN {lo} AND {hi}"
    if kind == 5:
        vals = sorted(rng.sample(range(1, 13), k=rng.randint(2, 4)))
        neg = rng.choice(("", "NOT "))
        return f"{p}grp {neg}IN ({', '.join(str(v) for v in vals)})"
    if kind == 6:
        chosen = rng.sample(_TAGS, k=rng.randint(2, 3))
        neg = rng.choice(("", "NOT "))
        quoted = ", ".join(f"'{t}'" for t in chosen)
        return f"{p}tag {neg}IN ({quoted})"
    if kind == 7:
        pat = rng.choice(_LIKE_PATTERNS)
        neg = rng.choice(("", "NOT "))
        return f"{p}tag {neg}LIKE '{pat}'"
    return f"{p}id >= {rng.randint(1, 40)}"


def _rand_3vl_predicate(rng: random.Random, prefix: str = "", ensure_feature: str | None = None) -> str:
    p = f"{prefix}." if prefix else ""
    parts: list[str] = []

    if ensure_feature == "BETWEEN":
        lo = rng.randint(-10, 30)
        hi = lo + rng.randint(10, 40)
        parts.append(f"{p}val BETWEEN {lo} AND {hi}")
    elif ensure_feature == "IN":
        chosen = rng.sample(_TAGS, k=3)
        parts.append(f"{p}tag IN ({', '.join(repr(t) for t in chosen)})")
    elif ensure_feature == "LIKE":
        parts.append(f"{p}tag LIKE '{rng.choice(_LIKE_PATTERNS)}'")
    elif ensure_feature == "IS_NULL":
        col = rng.choice(("val", "score", "tag", "flag"))
        parts.append(f"{p}{col} IS NULL")
    elif ensure_feature == "IS_NOT_NULL":
        col = rng.choice(("val", "score", "tag", "flag"))
        parts.append(f"{p}{col} IS NOT NULL")
    else:
        parts.append(_rand_atomic_pred(rng, prefix))

    parts.append(_rand_atomic_pred(rng, prefix))
    if rng.random() < 0.5:
        parts.append(_rand_atomic_pred(rng, prefix))

    expr = f"({parts[0]})"
    for idx, nxt in enumerate(parts[1:]):
        if idx == 0 and ensure_feature == "NOT":
            expr = f"(NOT ({parts[0]})) AND ({nxt})"
        else:
            comb = rng.choice(("AND", "OR"))
            if rng.random() < 0.3:
                nxt = f"NOT ({nxt})"
            expr = f"({expr} {comb} ({nxt}))"
    return expr


def _gen_3vl_where_query(rng: random.Random, variant: int) -> tuple[str, bool]:
    features = ("BETWEEN", "IN", "LIKE", "IS_NULL", "IS_NOT_NULL", "NOT")
    feat = features[variant % len(features)]
    pred = _rand_3vl_predicate(rng, ensure_feature=feat)
    cols = rng.choice(
        (
            "id, grp, val, score, flag, tag",
            "id, val, tag, flag",
            "id, grp, score, tag",
        )
    )
    sql = f"SELECT {cols} FROM facts WHERE {pred}"
    return sql, False


def _gen_expr_query(rng: random.Random, variant: int) -> tuple[str, bool]:
    k1 = rng.randint(2, 5)
    k2 = rng.randint(1, 20)
    thresh_hi = rng.randint(30, 70)
    thresh_lo = rng.randint(-10, 20)

    case_expr = rng.choice(
        (
            f"CASE WHEN val > {thresh_hi} THEN 'high' WHEN val >= {thresh_lo} THEN 'mid' ELSE 'low' END AS bucket",
            f"CASE WHEN flag = TRUE AND val IS NOT NULL THEN val * {k1} + {k2} ELSE 0 END AS adj_val",
            "CASE WHEN score IS NULL THEN -1.0 WHEN score > 50.0 THEN score + 10.0 ELSE score - 5.0 END AS adj_score",
        )
    )
    coalesce_expr = rng.choice(
        (
            f"COALESCE(val, 0) * {k1} - {k2} AS norm_val",
            "COALESCE(score, 0.0) + COALESCE(val, 0) * 2 AS blended",
            "COALESCE(tag, 'missing') AS safe_tag",
        )
    )
    arith_expr = rng.choice(
        (
            f"(val + {k2}) * {k1} - val AS calc_v",
            "score * 2.0 + 1.5 - score AS calc_s",
            f"val * 3 - {k2} + id AS calc_id",
        )
    )
    where_clause = f" WHERE {_rand_3vl_predicate(rng)}" if variant % 2 == 0 else ""
    sql = f"SELECT id, {case_expr}, {coalesce_expr}, {arith_expr} FROM facts{where_clause}"
    return sql, False


def _gen_groupby_query(rng: random.Random, variant: int) -> tuple[str, bool]:
    group_cols = rng.choice(("grp", "flag", "tag", "grp, flag"))
    agg_sets = (
        "COUNT(*) AS cnt, COUNT(val) AS cnt_val, SUM(val) AS sum_val, AVG(score) AS avg_score",
        "COUNT(*) AS cnt, MIN(val) AS min_val, MAX(val) AS max_val, SUM(score) AS sum_score",
        "COUNT(*) AS cnt, COUNT(tag) AS cnt_tag, AVG(val) AS avg_val, MIN(score) AS min_s, MAX(score) AS max_s",
    )
    aggs = agg_sets[variant % len(agg_sets)]

    where_clause = f" WHERE {_rand_atomic_pred(rng)}" if rng.random() < 0.6 else ""
    having_choices = (
        f" HAVING COUNT(*) >= {rng.randint(1, 5)}",
        f" HAVING COUNT(val) >= {rng.randint(1, 4)} AND SUM(val) > {rng.randint(-50, 50)}",
        f" HAVING AVG(score) > {round(rng.uniform(0.0, 40.0), 1)}",
        "",
    )
    # Guarantee HAVING appears regularly
    having_clause = having_choices[variant % 3] if variant % 4 != 3 else ""
    sql = f"SELECT {group_cols}, {aggs} FROM facts{where_clause} GROUP BY {group_cols}{having_clause}"
    return sql, False


def _gen_join_query(rng: random.Random, variant: int) -> tuple[str, bool]:
    join_type = "INNER JOIN" if variant % 2 == 0 else "LEFT JOIN"
    left_pred = _rand_atomic_pred(rng, prefix="f")
    right_pred_options = (
        f"d.weight > {round(rng.uniform(0.5, 3.0), 1)}",
        f"d.region = '{rng.choice(_REGIONS)}'",
        "d.region IS NOT NULL",
        "d.weight IS NULL",
    )
    right_pred = rng.choice(right_pred_options)

    if join_type == "LEFT JOIN" and variant % 4 == 1:
        # Preserve unmatched LEFT JOIN rows in some variants via OR d.region IS NULL
        where_clause = f"({left_pred}) AND (({right_pred}) OR d.region IS NULL)"
    else:
        where_clause = f"({left_pred}) AND ({right_pred})"

    if variant % 3 == 2:
        # Joined aggregation
        sql = (
            f"SELECT d.region, COUNT(*) AS cnt, SUM(f.val) AS total_val, "
            f"AVG(f.score * COALESCE(d.weight, 1.0)) AS weighted_score "
            f"FROM facts f {join_type} dims d ON f.grp = d.grp "
            f"WHERE {where_clause} "
            f"GROUP BY d.region"
        )
    else:
        sql = (
            f"SELECT f.id, f.grp, f.val, d.region, COALESCE(d.weight, 1.0) AS w "
            f"FROM facts f {join_type} dims d ON f.grp = d.grp "
            f"WHERE {where_clause}"
        )
    return sql, False


def _gen_orderby_limit_query(rng: random.Random, variant: int) -> tuple[str, bool]:
    limit = rng.randint(5, 25)
    offset = rng.randint(0, 10)
    direction = "ASC" if variant % 2 == 0 else "DESC"

    # Use non-null sort expression (via WHERE IS NOT NULL or COALESCE) plus unique `id ASC`
    # tie-breaker so row order is 100% deterministic across engines regardless of DESC NULL default.
    mode = variant % 4
    if mode == 0:
        sql = (
            f"SELECT id, val, score, tag FROM facts "
            f"WHERE val IS NOT NULL "
            f"ORDER BY val {direction}, id ASC LIMIT {limit} OFFSET {offset}"
        )
    elif mode == 1:
        sql = (
            f"SELECT id, COALESCE(score, 0.0) AS eff_score, val FROM facts "
            f"ORDER BY eff_score {direction}, id ASC LIMIT {limit} OFFSET {offset}"
        )
    elif mode == 2:
        sql = (
            f"SELECT grp, COUNT(*) AS cnt, SUM(val) AS sum_val FROM facts "
            f"WHERE grp IS NOT NULL "
            f"GROUP BY grp "
            f"ORDER BY cnt {direction}, grp ASC LIMIT {min(limit, 8)} OFFSET {min(offset, 3)}"
        )
    else:
        sql = (
            f"SELECT f.id, f.val, d.region FROM facts f "
            f"INNER JOIN dims d ON f.grp = d.grp "
            f"WHERE f.val IS NOT NULL "
            f"ORDER BY f.val {direction}, f.id ASC LIMIT {limit} OFFSET {offset}"
        )
    return sql, True


def _gen_distinct_query(rng: random.Random, variant: int) -> tuple[str, bool]:
    mode = variant % 4
    if mode == 0:
        cols = rng.choice(("grp, flag", "tag, flag", "grp, tag"))
        sql = f"SELECT DISTINCT {cols} FROM facts WHERE {_rand_atomic_pred(rng)}"
        return sql, False
    if mode == 1:
        where_clause = f" WHERE {_rand_atomic_pred(rng)}" if rng.random() < 0.6 else ""
        sql = f"SELECT DISTINCT tag, COALESCE(flag, FALSE) AS eff_flag FROM facts{where_clause}"
        return sql, False
    if mode == 2:
        sql = (
            "SELECT DISTINCT d.region, f.flag FROM facts f "
            "LEFT JOIN dims d ON f.grp = d.grp "
            f"WHERE {_rand_atomic_pred(rng, prefix='f')}"
        )
        return sql, False
    col2 = rng.choice(("tag", "flag"))
    sql = (
        f"SELECT DISTINCT grp, {col2} FROM facts "
        f"WHERE grp IS NOT NULL AND {col2} IS NOT NULL "
        f"ORDER BY grp ASC, {col2} ASC"
    )
    return sql, True


def _gen_window_query(rng: random.Random, variant: int) -> tuple[str, bool]:
    mode = variant % 4
    part_col = rng.choice(("grp", "tag", "flag"))
    if mode == 0:
        direction = rng.choice(("ASC", "DESC"))
        where_clause = f" WHERE {_rand_atomic_pred(rng)}" if rng.random() < 0.5 else ""
        sql = (
            f"SELECT id, {part_col}, val, "
            f"ROW_NUMBER() OVER (PARTITION BY {part_col} ORDER BY id {direction}) AS rn "
            f"FROM facts{where_clause}"
        )
        return sql, False
    if mode == 1:
        sql = (
            f"SELECT id, {part_col}, val, "
            f"RANK() OVER (PARTITION BY {part_col} ORDER BY val ASC) AS rnk "
            "FROM facts WHERE val IS NOT NULL"
        )
        return sql, False
    if mode == 2:
        agg_col = rng.choice(("val", "score"))
        where_clause = f" WHERE {_rand_atomic_pred(rng)}" if rng.random() < 0.5 else ""
        sql = (
            f"SELECT id, {part_col}, {agg_col}, "
            f"SUM({agg_col}) OVER (PARTITION BY {part_col}) AS part_sum "
            f"FROM facts{where_clause}"
        )
        return sql, False
    order_dir = rng.choice(("ASC", "DESC"))
    sql = (
        f"SELECT id, {part_col}, val, score, "
        f"ROW_NUMBER() OVER (PARTITION BY {part_col} ORDER BY COALESCE(val, 0) ASC, id ASC) AS rn, "
        f"SUM(score) OVER (PARTITION BY {part_col}) AS part_score_sum "
        "FROM facts "
        f"WHERE {part_col} IS NOT NULL "
        f"ORDER BY id {order_dir}"
    )
    return sql, True


def generate_random_queries(seed: int = 42, count: int = 50) -> list[tuple[str, bool]]:
    """Deterministic SQLancer-style generator producing diverse valid analytical SQL queries.

    Targets the 2-table nullable star schema:
      - `facts(id, grp, val, score, flag, tag)`
      - `dims(grp, region, weight)`

    Returns a list of `(sql, is_ordered)` pairs covering 3VL WHERE predicates,
    CASE/COALESCE/arithmetic, GROUP BY + aggregates + HAVING, INNER/LEFT JOIN,
    ORDER BY ... ASC/DESC LIMIT K OFFSET M, DISTINCT, and WINDOW functions.
    """
    if count <= 0:
        return []

    rng = random.Random(seed)
    generators = (
        _gen_3vl_where_query,
        _gen_expr_query,
        _gen_groupby_query,
        _gen_join_query,
        _gen_orderby_limit_query,
        _gen_distinct_query,
        _gen_window_query,
    )

    queries: list[tuple[str, bool]] = []
    for i in range(count):
        gen_idx = i % len(generators)
        variant = i // len(generators)
        sql, is_ordered = generators[gen_idx](rng, variant)
        queries.append((sql, is_ordered))
    return queries


__all__ = [
    "NAN",
    "DuckDBOracle",
    "compare_results",
    "generate_random_queries",
    "make_star_schema_tables",
    "normalize_value",
]
