"""NYC Taxi OLAP benchmark suite, DuckDB/SQLite comparison, and SVG chart renderer."""

from __future__ import annotations

import inspect
import json
import math
import os
import platform
import sqlite3
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

from vecql.types import DataChunk, QueryProfile

DEFAULT_TRIPS_FILENAME = "yellow_tripdata_2024-01.parquet"
DEFAULT_ZONES_FILENAME = "taxi_zone_lookup.csv"

# Subset of columns referenced across BENCHMARK_QUERIES (keeps SQLite ingestion fast).
BENCHMARK_TRIP_COLUMNS: tuple[str, ...] = (
    "VendorID",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "tip_amount",
    "total_amount",
)


@dataclass(frozen=True)
class BenchmarkQuery:
    """Definition of a single SQL-standard OLAP benchmark query."""

    id: str
    name: str
    description: str
    sql: str
    ordered: bool = True

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self) -> tuple[str, ...]:
        return ("id", "name", "description", "sql", "ordered")

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    BenchmarkQuery(
        id="Q1_zonemap_jfk",
        name="JFK Zone-Map Scan",
        description="Selective filter on PULocationID = 132 (JFK Airport) with GROUP BY aggregation.",
        sql=(
            "SELECT payment_type, COUNT(*) AS trips, SUM(total_amount) AS revenue, "
            "AVG(tip_amount) AS avg_tip "
            "FROM trips "
            "WHERE PULocationID = 132 AND fare_amount > 0 "
            "GROUP BY payment_type "
            "ORDER BY trips DESC"
        ),
        ordered=True,
    ),
    BenchmarkQuery(
        id="Q2_groupby_having",
        name="Multi-Key GroupBy + Having",
        description="Full-scan multi-key GROUP BY on VendorID and payment_type with HAVING filter.",
        sql=(
            "SELECT VendorID, payment_type, COUNT(*) AS n, SUM(fare_amount) AS fare_sum, "
            "AVG(trip_distance) AS avg_dist "
            "FROM trips "
            "WHERE trip_distance > 0 AND total_amount > 0 "
            "GROUP BY VendorID, payment_type "
            "HAVING COUNT(*) > 1000 "
            "ORDER BY n DESC"
        ),
        ordered=True,
    ),
    BenchmarkQuery(
        id="Q3_star_join",
        name="Star-Schema Hash Join",
        description="Fact-dimension INNER JOIN between trips and taxi zones aggregated by Borough.",
        sql=(
            "SELECT zones.Borough, COUNT(*) AS trips, SUM(trips.total_amount) AS total_rev, "
            "AVG(trips.tip_amount) AS avg_tip "
            "FROM trips "
            "INNER JOIN zones ON trips.PULocationID = zones.LocationID "
            "WHERE trips.total_amount > 0 "
            "GROUP BY zones.Borough "
            "ORDER BY total_rev DESC"
        ),
        ordered=True,
    ),
    BenchmarkQuery(
        id="Q4_topn_fares",
        name="Top-N Fares Fusion",
        description="Filtered ORDER BY total_amount DESC, trip_distance DESC with LIMIT 25.",
        sql=(
            "SELECT PULocationID, DOLocationID, trip_distance, fare_amount, tip_amount, total_amount "
            "FROM trips "
            "WHERE trip_distance > 0 AND total_amount > 0 AND total_amount < 500 "
            "ORDER BY total_amount DESC, trip_distance DESC "
            "LIMIT 25"
        ),
        ordered=True,
    ),
    BenchmarkQuery(
        id="Q5_case_buckets",
        name="CASE Buckets + Distinct",
        description="CTE with branchless CASE WHEN distance buckets and COUNT(DISTINCT PULocationID).",
        sql=(
            "WITH bucketed AS ("
            "SELECT CASE "
            "WHEN trip_distance < 2 THEN 'short' "
            "WHEN trip_distance < 10 THEN 'medium' "
            "ELSE 'long' END AS bucket, "
            "PULocationID, fare_amount "
            "FROM trips "
            "WHERE trip_distance >= 0 AND fare_amount > 0"
            ") "
            "SELECT bucket, COUNT(*) AS trips, COUNT(DISTINCT PULocationID) AS pickup_zones, "
            "AVG(fare_amount) AS avg_fare "
            "FROM bucketed "
            "GROUP BY bucket "
            "ORDER BY trips DESC"
        ),
        ordered=True,
    ),
    BenchmarkQuery(
        id="Q6_window_rank",
        name="Window Top Zones / Borough",
        description="CTE join + aggregation followed by ROW_NUMBER() OVER (PARTITION BY Borough).",
        sql=(
            "WITH zone_rev AS ("
            "SELECT zones.Borough, zones.Zone, COUNT(*) AS trips, SUM(trips.total_amount) AS revenue "
            "FROM trips "
            "INNER JOIN zones ON trips.PULocationID = zones.LocationID "
            "WHERE trips.total_amount > 0 "
            "GROUP BY zones.Borough, zones.Zone"
            ") "
            "SELECT Borough, Zone, trips, revenue, "
            "ROW_NUMBER() OVER (PARTITION BY Borough ORDER BY revenue DESC) AS borough_rank "
            "FROM zone_rev "
            "ORDER BY Borough ASC, borough_rank ASC "
            "LIMIT 25"
        ),
        ordered=True,
    ),
    BenchmarkQuery(
        id="Q7_selective_range_join",
        name="Range Zone-Map + Join",
        description="Selective BETWEEN 132 AND 138 range scan (zone-map prunable) joined with zones.",
        sql=(
            "SELECT zones.Zone, COUNT(*) AS trips, AVG(trips.total_amount) AS avg_total, "
            "MAX(trips.tip_amount) AS max_tip "
            "FROM trips "
            "INNER JOIN zones ON trips.PULocationID = zones.LocationID "
            "WHERE trips.PULocationID BETWEEN 132 AND 138 AND trips.passenger_count >= 2 "
            "GROUP BY zones.Zone "
            "ORDER BY trips DESC"
        ),
        ordered=True,
    ),
]


def _geomean(values: list[float]) -> float | None:
    positive = [v for v in values if v is not None and math.isfinite(v) and v > 0]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def _time_median_ms(fn: Callable[[], Any], repeats: int) -> tuple[float, list[float], Any]:
    """Run `fn` `repeats` times and return `(median_ms, all_runs_ms, last_result)`."""
    n = max(1, int(repeats))
    runs_ms: list[float] = []
    last_result: Any = None
    for _ in range(n):
        t0 = time.perf_counter()
        last_result = fn()
        runs_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(runs_ms)), runs_ms, last_result


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn` forwarding only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def _convert_parquet_to_vql(
    parquet_path: Path,
    vql_path: Path,
    row_group_size: int = 65536,
    sort_by: str | None = "PULocationID",
) -> dict[str, Any]:
    """Convert a Parquet file into a sorted `.vql` columnar file via `vecql.storage`."""
    from vecql import storage  # lazy import so SVG/unit tests work independently

    vql_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if hasattr(storage, "VqlWriter") and hasattr(storage.VqlWriter, "write"):
        source = (
            storage.ParquetTable(parquet_path)
            if hasattr(storage, "ParquetTable")
            else pq.read_table(parquet_path)
        )
        _call_with_supported_kwargs(
            storage.VqlWriter.write,
            source,
            vql_path,
            row_group_size=row_group_size,
            sort_by=sort_by,
        )
    elif hasattr(storage, "convert_parquet_to_vql"):
        _call_with_supported_kwargs(
            storage.convert_parquet_to_vql,
            parquet_path,
            vql_path,
            row_group_size=row_group_size,
            sort_by=sort_by,
        )
    elif hasattr(storage, "write_vql"):
        table = pq.read_table(parquet_path)
        sig = inspect.signature(storage.write_vql)
        if sort_by and "sort_by" not in sig.parameters:
            table = table.sort_by([(sort_by, "ascending")])
        _call_with_supported_kwargs(
            storage.write_vql,
            table,
            vql_path,
            row_group_size=row_group_size,
            sort_by=sort_by,
        )
    else:
        raise RuntimeError(
            "vecql.storage does not expose VqlWriter.write, convert_parquet_to_vql, or write_vql"
        )

    convert_ms = (time.perf_counter() - t0) * 1000.0
    pf = pq.ParquetFile(parquet_path)
    row_count = int(pf.metadata.num_rows)
    row_groups = _read_vql_row_group_count(vql_path, fallback=math.ceil(row_count / row_group_size))

    return {
        "parquet_bytes": parquet_path.stat().st_size,
        "vql_bytes": vql_path.stat().st_size,
        "row_count": row_count,
        "row_groups": row_groups,
        "convert_ms": convert_ms,
    }


def _read_vql_row_group_count(vql_path: Path, fallback: int = 0) -> int:
    """Best-effort inspection of `.vql` row group count via `vecql.storage`."""
    try:
        from vecql import storage

        for reader_name in ("VqlTable", "VQLReader", "VQLTable", "VQLSource", "read_vql_meta"):
            obj = getattr(storage, reader_name, None)
            if obj is None:
                continue
            instance = obj(vql_path)
            for attr in ("num_row_groups", "row_group_count"):
                val = getattr(instance, attr, None)
                if isinstance(val, int):
                    return val
            for attr in ("row_groups", "row_group_metas"):
                val = getattr(instance, attr, None)
                if val is not None:
                    return len(val)
    except Exception:
        pass
    return fallback


def _create_engine(threads: int = 4, optimize: bool = True) -> Any:
    """Instantiate the vecql query engine (`Database`)."""
    from vecql import engine as engine_mod

    for cls_name in ("Database", "Engine", "VecQLEngine", "QueryEngine", "Session"):
        cls = getattr(engine_mod, cls_name, None)
        if cls is not None:
            return _call_with_supported_kwargs(cls, threads=threads, optimize=optimize)
    raise RuntimeError("vecql.engine does not expose Database or Engine")


def _register_table(engine: Any, name: str, path: Path) -> None:
    """Register a `.vql`, `.parquet`, or `.csv` file with a vecql Engine."""
    suffix = path.suffix.lower()
    if suffix == ".vql" and hasattr(engine, "register_vql"):
        engine.register_vql(name, path)
        return
    if suffix == ".parquet" and hasattr(engine, "register_parquet"):
        engine.register_parquet(name, path)
        return
    if suffix == ".csv" and hasattr(engine, "register_csv"):
        engine.register_csv(name, path)
        return
    if hasattr(engine, "register_file"):
        engine.register_file(name, path)
        return
    if hasattr(engine, "register_table"):
        engine.register_table(name, path)
        return
    if hasattr(engine, "register"):
        engine.register(name, path)
        return
    raise RuntimeError(f"Engine {type(engine).__name__} has no supported table registration method")


def _execute_vecql(
    engine: Any,
    sql: str,
    *,
    optimize: bool,
    threads: int,
) -> tuple[DataChunk, QueryProfile | None]:
    """Execute SQL on a vecql engine and unpack `(DataChunk, QueryProfile | None)`."""
    exec_fn = getattr(engine, "execute", None) or getattr(engine, "query", None)
    if exec_fn is None:
        raise RuntimeError(f"Engine {type(engine).__name__} has no execute/query method")

    if hasattr(engine, "optimize"):
        try:
            engine.optimize = optimize
        except Exception:
            pass
    if hasattr(engine, "threads"):
        try:
            engine.threads = threads
        except Exception:
            pass

    raw = _call_with_supported_kwargs(exec_fn, sql, optimize=optimize, threads=threads)

    profile: QueryProfile | None = None
    chunk: DataChunk

    if isinstance(raw, tuple) and len(raw) == 2:
        first, second = raw
        chunk = first if isinstance(first, DataChunk) else _coerce_to_chunk(first)
        if isinstance(second, QueryProfile):
            profile = second
    elif isinstance(raw, DataChunk):
        chunk = raw
        maybe_profile = getattr(engine, "last_profile", None)
        if isinstance(maybe_profile, QueryProfile):
            profile = maybe_profile
    else:
        maybe_profile = getattr(raw, "profile", None) or getattr(engine, "last_profile", None)
        if isinstance(maybe_profile, QueryProfile):
            profile = maybe_profile
        if hasattr(raw, "chunk") and isinstance(raw.chunk, DataChunk):
            chunk = raw.chunk
        elif hasattr(raw, "data") and isinstance(raw.data, DataChunk):
            chunk = raw.data
        else:
            chunk = _coerce_to_chunk(raw)

    return chunk, profile


def _coerce_to_chunk(obj: Any) -> DataChunk:
    if isinstance(obj, DataChunk):
        return obj
    if isinstance(obj, pa.Table):
        return DataChunk.from_arrow(obj)
    if hasattr(obj, "to_arrow"):
        return DataChunk.from_arrow(obj.to_arrow())
    raise TypeError(f"Cannot convert {type(obj).__name__} to DataChunk")


def _verify_with_oracle(
    vecql_chunk: DataChunk,
    duckdb_rows: list[tuple[Any, ...]],
    *,
    ordered: bool,
) -> tuple[bool, str]:
    """Verify exact result equivalence using `vecql.oracle.compare_results`."""
    from vecql.oracle import compare_results

    sig = inspect.signature(compare_results)
    params = list(sig.parameters.keys())
    kwargs: dict[str, Any] = {}
    if "ordered" in params:
        kwargs["ordered"] = ordered

    res = compare_results(vecql_chunk.to_rows(), duckdb_rows, **kwargs)

    if isinstance(res, bool):
        return res, "exact match" if res else "mismatch"
    if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], bool):
        detail = str(res[1]) if len(res) > 1 else ("exact match" if res[0] else "mismatch")
        return res[0], detail

    for attr in ("matched", "equal", "is_equal", "ok", "passed", "success"):
        if hasattr(res, attr):
            matched = bool(getattr(res, attr))
            detail = (
                getattr(res, "message", None)
                or getattr(res, "diff", None)
                or getattr(res, "reason", None)
                or ("exact match" if matched else "mismatch")
            )
            return matched, str(detail)

    matched = bool(res)
    return matched, "exact match" if matched else str(res)


def _load_sqlite_db(
    parquet_path: Path,
    zones_path: Path,
    sqlite_limit: int | None = None,
) -> tuple[sqlite3.Connection, float, int]:
    """Load trips (benchmark columns) and zones into an in-memory SQLite3 database."""
    t0 = time.perf_counter()
    trips_table = pq.read_table(parquet_path, columns=list(BENCHMARK_TRIP_COLUMNS))
    if sqlite_limit is not None and sqlite_limit < trips_table.num_rows:
        trips_table = trips_table.slice(0, sqlite_limit)
    zones_table = pa_csv.read_csv(zones_path)

    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute(
        """
        CREATE TABLE trips (
            VendorID INTEGER,
            passenger_count REAL,
            trip_distance REAL,
            PULocationID INTEGER,
            DOLocationID INTEGER,
            payment_type INTEGER,
            fare_amount REAL,
            tip_amount REAL,
            total_amount REAL
        )
        """
    )

    batch_size = 100_000
    num_cols = len(BENCHMARK_TRIP_COLUMNS)
    insert_trips_sql = f"INSERT INTO trips VALUES ({','.join('?' for _ in range(num_cols))})"
    for start in range(0, trips_table.num_rows, batch_size):
        sl = trips_table.slice(start, batch_size)
        py_cols = [sl.column(i).to_pylist() for i in range(num_cols)]
        conn.executemany(insert_trips_sql, zip(*py_cols))

    conn.execute(
        """
        CREATE TABLE zones (
            LocationID INTEGER,
            Borough TEXT,
            Zone TEXT,
            service_zone TEXT
        )
        """
    )
    zone_cols = [zones_table.column(i).to_pylist() for i in range(zones_table.num_columns)]
    conn.executemany("INSERT INTO zones VALUES (?,?,?,?)", zip(*zone_cols))
    conn.commit()

    load_ms = (time.perf_counter() - t0) * 1000.0
    return conn, load_ms, int(trips_table.num_rows)


def run_nyc_taxi_benchmark(
    data_dir: Path,
    out_dir: Path,
    threads: int = 4,
    repeats: int = 3,
    sqlite_limit: int | None = None,
) -> dict[str, Any]:
    """Run the 7-query NYC Yellow Taxi OLAP benchmark across vecql, SQLite3, and DuckDB.

    Writes `nyc_taxi_benchmark.json` and `olap_benchmark.svg` into `out_dir` and returns
    the structured report dictionary.
    """
    import duckdb

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = data_dir / DEFAULT_TRIPS_FILENAME
    zones_path = data_dir / DEFAULT_ZONES_FILENAME
    if not parquet_path.exists():
        raise FileNotFoundError(f"NYC Taxi parquet not found: {parquet_path}")
    if not zones_path.exists():
        raise FileNotFoundError(f"NYC Taxi zones CSV not found: {zones_path}")

    row_group_size = 65536
    sort_by = "PULocationID"
    vql_path = out_dir / "yellow_tripdata_2024-01.vql"

    conv_info = _convert_parquet_to_vql(
        parquet_path=parquet_path,
        vql_path=vql_path,
        row_group_size=row_group_size,
        sort_by=sort_by,
    )
    zones_table = pa_csv.read_csv(zones_path)

    # Set up vecql Database (reusing registered .vql and .csv sources across modes).
    db = _create_engine(threads=threads, optimize=True)
    _register_table(db, "trips", vql_path)
    _register_table(db, "zones", zones_path)

    # Set up SQLite3 baseline (ingestion timed separately from query latency).
    sqlite_conn, sqlite_ingest_ms, sqlite_row_count = _load_sqlite_db(
        parquet_path=parquet_path,
        zones_path=zones_path,
        sqlite_limit=sqlite_limit,
    )

    # Set up DuckDB oracle + performance baseline.
    duck_conn = duckdb.connect()
    duck_conn.execute(f"PRAGMA threads={max(1, int(threads))}")
    parquet_sql_path = str(parquet_path).replace("'", "''")
    zones_sql_path = str(zones_path).replace("'", "''")
    duck_conn.execute(
        f"CREATE TABLE trips AS SELECT * FROM read_parquet('{parquet_sql_path}')"
    )
    duck_conn.execute(
        f"CREATE TABLE zones AS SELECT * FROM read_csv_auto('{zones_sql_path}')"
    )

    query_results: list[dict[str, Any]] = []
    try:
        for q in BENCHMARK_QUERIES:
            unopt_ms, _, _ = _time_median_ms(
                lambda sql=q.sql: _execute_vecql(db, sql, optimize=False, threads=1),
                repeats=repeats,
            )
            opt_1t_ms, _, _ = _time_median_ms(
                lambda sql=q.sql: _execute_vecql(db, sql, optimize=True, threads=1),
                repeats=repeats,
            )
            opt_mt_ms, _, (mt_chunk, mt_profile) = _time_median_ms(
                lambda sql=q.sql: _execute_vecql(db, sql, optimize=True, threads=threads),
                repeats=repeats,
            )
            sqlite_ms, _, _ = _time_median_ms(
                lambda sql=q.sql: sqlite_conn.execute(sql).fetchall(),
                repeats=repeats,
            )
            duck_ms, _, duck_rows = _time_median_ms(
                lambda sql=q.sql: duck_conn.execute(sql).fetchall(),
                repeats=repeats,
            )

            exact_match, oracle_detail = _verify_with_oracle(
                mt_chunk,
                duck_rows,
                ordered=q.ordered,
            )

            rg_total = mt_profile.row_groups_total if mt_profile is not None else 0
            rg_pruned = mt_profile.row_groups_pruned if mt_profile is not None else 0
            if rg_total == 0:
                rg_total = conv_info["row_groups"]
            prune_rate_pct = (100.0 * rg_pruned / rg_total) if rg_total > 0 else 0.0

            speedup_vs_unopt = unopt_ms / opt_mt_ms if opt_mt_ms > 0 else 0.0
            speedup_vs_sqlite = sqlite_ms / opt_mt_ms if opt_mt_ms > 0 else 0.0
            ratio_vs_duckdb = opt_mt_ms / duck_ms if duck_ms > 0 else 0.0

            query_results.append(
                {
                    "id": q.id,
                    "name": q.name,
                    "description": q.description,
                    "sql": q.sql,
                    "ordered": q.ordered,
                    "rows_returned": int(mt_chunk.num_rows),
                    "vecql_unopt_ms": round(unopt_ms, 3),
                    "vecql_opt_1t_ms": round(opt_1t_ms, 3),
                    "vecql_opt_mt_ms": round(opt_mt_ms, 3),
                    "sqlite3_ms": round(sqlite_ms, 3),
                    "duckdb_ms": round(duck_ms, 3),
                    "row_groups_total": int(rg_total),
                    "row_groups_pruned": int(rg_pruned),
                    "prune_rate_pct": round(prune_rate_pct, 2),
                    "speedup_vs_unopt": round(speedup_vs_unopt, 3),
                    "speedup_vs_sqlite": round(speedup_vs_sqlite, 3),
                    "ratio_vs_duckdb": round(ratio_vs_duckdb, 3),
                    "duckdb_exact_match": bool(exact_match),
                    "oracle_detail": oracle_detail,
                }
            )
    finally:
        sqlite_conn.close()
        duck_conn.close()

    exact_matches = sum(1 for r in query_results if r["duckdb_exact_match"])
    prune_rates = [r["prune_rate_pct"] for r in query_results if r["row_groups_pruned"] > 0]
    geomean_vs_unopt = _geomean([r["speedup_vs_unopt"] for r in query_results]) or 0.0
    geomean_vs_sqlite = _geomean([r["speedup_vs_sqlite"] for r in query_results]) or 0.0
    geomean_vs_duckdb = _geomean([r["ratio_vs_duckdb"] for r in query_results]) or 0.0

    parquet_bytes = conv_info["parquet_bytes"]
    vql_bytes = conv_info["vql_bytes"]
    report: dict[str, Any] = {
        "metadata": {
            "dataset": "NYC TLC Yellow Taxi Trip Records (2024-01)",
            "trips_file": parquet_path.name,
            "zones_file": zones_path.name,
            "vql_file": vql_path.name,
            "row_count": conv_info["row_count"],
            "sqlite_row_count": sqlite_row_count,
            "zones_row_count": int(zones_table.num_rows),
            "row_group_size": row_group_size,
            "sort_by": sort_by,
            "row_groups_total": conv_info["row_groups"],
            "parquet_size_bytes": parquet_bytes,
            "vql_size_bytes": vql_bytes,
            "vql_vs_parquet_ratio": round(vql_bytes / parquet_bytes, 4) if parquet_bytes else 0.0,
            "vql_convert_ms": round(conv_info["convert_ms"], 2),
            "sqlite_ingest_ms": round(sqlite_ingest_ms, 2),
            "threads": int(threads),
            "repeats": int(repeats),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count() or 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "queries": query_results,
        "summary": {
            "queries_total": len(query_results),
            "duckdb_exact_matches": exact_matches,
            "all_exact_match": exact_matches == len(query_results),
            "geomean_speedup_vs_unopt": round(geomean_vs_unopt, 3),
            "geomean_speedup_vs_sqlite": round(geomean_vs_sqlite, 3),
            "geomean_ratio_vs_duckdb": round(geomean_vs_duckdb, 3),
            "max_prune_rate_pct": round(max(prune_rates), 2) if prune_rates else 0.0,
            "selective_prune_rate_pct": (
                round(sum(prune_rates) / len(prune_rates), 2) if prune_rates else 0.0
            ),
            "total_vecql_opt_mt_ms": round(sum(r["vecql_opt_mt_ms"] for r in query_results), 3),
            "total_vecql_unopt_ms": round(sum(r["vecql_unopt_ms"] for r in query_results), 3),
            "total_sqlite3_ms": round(sum(r["sqlite3_ms"] for r in query_results), 3),
            "total_duckdb_ms": round(sum(r["duckdb_ms"] for r in query_results), 3),
        },
    }

    json_path = out_dir / "nyc_taxi_benchmark.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    svg_path = out_dir / "olap_benchmark.svg"
    render_benchmark_svg(report, svg_path)

    return report


def _format_row_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _format_bytes_mb(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "0 MB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _format_ms(ms: float) -> str:
    if ms < 1.0:
        return f"{ms:.2f} ms"
    if ms < 10.0:
        return f"{ms:.1f} ms"
    if ms < 1000.0:
        return f"{ms:.0f} ms"
    return f"{ms:,.0f} ms"


def render_benchmark_svg(report: dict[str, Any], out_path: Path) -> Path:
    """Render a zero-dependency publication-quality SVG benchmark chart.

    Designed with a high-contrast light card canvas so it renders cleanly on both
    light and dark GitHub README themes.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = report.get("metadata", {})
    queries = list(report.get("queries", []))
    summary = report.get("summary", {})

    row_count = int(meta.get("row_count", 0))
    threads = int(meta.get("threads", 4))
    repeats = int(meta.get("repeats", 3))
    row_groups_total = int(meta.get("row_groups_total", 0))
    parquet_bytes = int(meta.get("parquet_size_bytes", 0))
    vql_bytes = int(meta.get("vql_size_bytes", 0))

    total_queries = int(summary.get("queries_total", len(queries)))
    exact_matches = int(
        summary.get(
            "duckdb_exact_matches",
            sum(1 for q in queries if q.get("duckdb_exact_match", False)),
        )
    )
    all_exact = exact_matches == total_queries and total_queries > 0

    geomean_sqlite = summary.get("geomean_speedup_vs_sqlite")
    if geomean_sqlite is None:
        geomean_sqlite = _geomean([float(q.get("speedup_vs_sqlite", 0)) for q in queries]) or 0.0
    geomean_unopt = summary.get("geomean_speedup_vs_unopt")
    if geomean_unopt is None:
        geomean_unopt = _geomean([float(q.get("speedup_vs_unopt", 0)) for q in queries]) or 0.0
    max_prune = float(
        summary.get(
            "max_prune_rate_pct",
            max((float(q.get("prune_rate_pct", 0.0)) for q in queries), default=0.0),
        )
    )

    series_spec = [
        ("vecql_opt_mt_ms", f"vecql (opt {threads}T)", "#2563eb"),
        ("vecql_unopt_ms", "vecql (unopt 1T)", "#93c5fd"),
        ("sqlite3_ms", "SQLite3", "#f97316"),
        ("duckdb_ms", "DuckDB", "#10b981"),
    ]

    # Collect positive latencies to compute log10 axis range.
    all_vals = [
        float(q.get(key, 0.0))
        for q in queries
        for key, _, _ in series_spec
        if float(q.get(key, 0.0)) > 0
    ]
    min_val = min(all_vals) if all_vals else 1.0
    max_val = max(all_vals) if all_vals else 1000.0

    log_min = math.floor(math.log10(max(min_val, 0.1)))
    log_min = min(log_min, 0)  # Anchor at <= 1 ms so bars always start cleanly
    log_max = math.ceil(math.log10(max(max_val * 1.4, 10.0)))
    if log_max <= log_min:
        log_max = log_min + 2

    # Layout geometry
    width = 1120
    margin_x = 32
    label_col_w = 248
    chart_left = margin_x + label_col_w
    chart_right = width - margin_x - 108
    chart_w = chart_right - chart_left

    header_h = 84
    kpi_h = 74
    legend_h = 36
    chart_top = header_h + kpi_h + legend_h + 18

    bar_h = 14
    bar_gap = 4
    group_h = len(series_spec) * bar_h + (len(series_spec) - 1) * bar_gap
    row_pad_y = 18
    row_step = group_h + row_pad_y
    chart_h = max(1, len(queries)) * row_step + 16
    footer_h = 46
    height = chart_top + chart_h + footer_h

    def x_for_ms(ms: float) -> float:
        clamped = max(ms, 10.0**log_min)
        frac = (math.log10(clamped) - log_min) / (log_max - log_min)
        frac = max(0.0, min(1.0, frac))
        return chart_left + frac * chart_w

    font_stack = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    mono_stack = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="vecql NYC Taxi OLAP Benchmark Results">'
        ),
        "  <defs>",
        "    <style>",
        f"      .title {{ font: 700 21px {font_stack}; fill: #0f172a; }}",
        f"      .subtitle {{ font: 400 12.5px {font_stack}; fill: #475569; }}",
        f"      .kpi-label {{ font: 600 10.5px {font_stack}; fill: #64748b; letter-spacing: 0.04em; }}",
        f"      .kpi-val {{ font: 700 19px {font_stack}; fill: #0f172a; }}",
        f"      .kpi-val-ok {{ font: 700 19px {font_stack}; fill: #059669; }}",
        f"      .kpi-val-warn {{ font: 700 19px {font_stack}; fill: #d97706; }}",
        f"      .kpi-sub {{ font: 400 11px {font_stack}; fill: #64748b; }}",
        f"      .legend {{ font: 600 12px {font_stack}; fill: #334155; }}",
        f"      .q-id {{ font: 700 12px {mono_stack}; fill: #0f172a; }}",
        f"      .q-name {{ font: 500 11.5px {font_stack}; fill: #475569; }}",
        f"      .badge-text {{ font: 600 10px {font_stack}; }}",
        f"      .axis {{ font: 500 11px {mono_stack}; fill: #64748b; }}",
        f"      .val-label {{ font: 600 11px {mono_stack}; fill: #334155; }}",
        f"      .val-primary {{ font: 700 11px {mono_stack}; fill: #1d4ed8; }}",
        f"      .footer {{ font: 400 11px {font_stack}; fill: #64748b; }}",
        "    </style>",
        "  </defs>",
        # Card background (high contrast on both dark and light themes)
        (
            f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" '
            f'rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>'
        ),
        # Subtle top accent bar
        (
            f'  <rect x="1" y="1" width="{width - 2}" height="5" '
            f'rx="2" fill="#2563eb"/>'
        ),
    ]

    # Header
    row_str = _format_row_count(row_count) if row_count > 0 else "NYC Taxi"
    title_text = f"vecql OLAP Benchmark — NYC Yellow Taxi ({row_str} Trips)"
    subtitle_parts = [
        "Median query latency (ms, log scale)",
        "lower is better",
        f"{threads} threads",
        f"{repeats}x repeats",
    ]
    if row_groups_total > 0:
        subtitle_parts.append(f"{row_groups_total} sorted .vql row groups")
    subtitle_text = " · ".join(subtitle_parts)

    lines.append(f'  <text x="{margin_x}" y="38" class="title">{escape(title_text)}</text>')
    lines.append(
        f'  <text x="{margin_x}" y="60" class="subtitle">{escape(subtitle_text)}</text>'
    )

    # Top KPI summary badges (4 equal cards)
    kpi_y = 76
    kpi_gap = 14
    kpi_w = (width - 2 * margin_x - 3 * kpi_gap) / 4.0

    size_sub = (
        f"{_format_bytes_mb(parquet_bytes)} .parquet → {_format_bytes_mb(vql_bytes)} .vql"
        if parquet_bytes > 0 and vql_bytes > 0
        else "Real NYC TLC 2024-01 data"
    )
    oracle_label = f"{exact_matches}/{total_queries} Exact" if total_queries else "N/A"
    oracle_cls = "kpi-val-ok" if all_exact else "kpi-val-warn"
    prune_val = f"{max_prune:.1f}% skipped" if max_prune > 0 else "0.0%"
    speedup_val = f"{geomean_sqlite:.1f}x vs SQLite" if geomean_sqlite > 0 else "N/A"
    speedup_sub = (
        f"{geomean_unopt:.1f}x geo-mean vs unopt vecql" if geomean_unopt > 0 else "Vectorized + pruned"
    )

    kpis = [
        ("DATASET", f"{row_str} trips" if row_count else "NYC TLC", size_sub, "kpi-val"),
        (
            "DUCKDB ORACLE",
            oracle_label,
            "100% row-level verification" if all_exact else "Check mismatches",
            oracle_cls,
        ),
        (
            "ZONE-MAP PRUNING",
            prune_val,
            "Max row groups skipped on selective queries",
            "kpi-val",
        ),
        ("GEO-MEAN SPEEDUP", speedup_val, speedup_sub, "kpi-val"),
    ]

    for idx, (k_label, k_val, k_sub, val_cls) in enumerate(kpis):
        kx = margin_x + idx * (kpi_w + kpi_gap)
        lines.append(
            f'  <rect x="{kx:.1f}" y="{kpi_y}" width="{kpi_w:.1f}" height="{kpi_h}" '
            f'rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{kx + 14:.1f}" y="{kpi_y + 20}" class="kpi-label">{escape(k_label)}</text>'
        )
        lines.append(
            f'  <text x="{kx + 14:.1f}" y="{kpi_y + 44}" class="{val_cls}">{escape(k_val)}</text>'
        )
        lines.append(
            f'  <text x="{kx + 14:.1f}" y="{kpi_y + 62}" class="kpi-sub">{escape(k_sub)}</text>'
        )

    # Legend row
    legend_y = kpi_y + kpi_h + 26
    lx = chart_left
    for _, label, color in series_spec:
        lines.append(
            f'  <rect x="{lx:.1f}" y="{legend_y - 10}" width="12" height="12" rx="3" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{lx + 18:.1f}" y="{legend_y}" class="legend">{escape(label)}</text>'
        )
        lx += 28 + len(label) * 7.6

    # Vertical log10 gridlines + axis ticks
    grid_bottom = chart_top + chart_h - 14
    for exp in range(log_min, log_max + 1):
        tick_val = 10.0**exp
        tx = x_for_ms(tick_val)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{chart_top - 6}" x2="{tx:.1f}" y2="{grid_bottom}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        tick_lbl = f"{int(tick_val):,} ms" if tick_val >= 1 else f"{tick_val:g} ms"
        lines.append(
            f'  <text x="{tx:.1f}" y="{grid_bottom + 16}" text-anchor="middle" class="axis">'
            f"{escape(tick_lbl)}</text>"
        )

    # Baseline vertical axis
    lines.append(
        f'  <line x1="{chart_left}" y1="{chart_top - 6}" x2="{chart_left}" y2="{grid_bottom}" '
        f'stroke="#cbd5e1" stroke-width="1.2"/>'
    )

    # Query groups & horizontal bars
    for qi, q in enumerate(queries):
        gy = chart_top + qi * row_step

        # Subtle alternating band
        if qi % 2 == 1:
            lines.append(
                f'  <rect x="{margin_x}" y="{gy - 7}" width="{width - 2 * margin_x}" '
                f'height="{row_step - 2}" rx="6" fill="#f8fafc"/>'
            )

        q_id = str(q.get("id", f"Q{qi + 1}"))
        short_id = q_id.split("_", 1)[0]
        q_name = str(q.get("name", q_id))
        prune_pct = float(q.get("prune_rate_pct", 0.0))
        rg_pruned = int(q.get("row_groups_pruned", 0))
        matched = bool(q.get("duckdb_exact_match", False))

        lines.append(
            f'  <text x="{margin_x + 8}" y="{gy + 15}" class="q-id">{escape(short_id)}</text>'
        )
        lines.append(
            f'  <text x="{margin_x + 42}" y="{gy + 15}" class="q-name">{escape(q_name)}</text>'
        )

        # Inline metadata badges under the query name
        bx = margin_x + 8
        by = gy + 26
        if matched:
            badge_w = 68
            lines.append(
                f'  <rect x="{bx}" y="{by}" width="{badge_w}" height="17" rx="8.5" fill="#dcfce7"/>'
            )
            lines.append(
                f'  <text x="{bx + 8}" y="{by + 12}" class="badge-text" fill="#166534">'
                "✓ DuckDB</text>"
            )
            bx += badge_w + 6
        if rg_pruned > 0 and prune_pct > 0:
            prune_txt = f"{prune_pct:.0f}% pruned"
            p_w = max(68, len(prune_txt) * 6 + 14)
            lines.append(
                f'  <rect x="{bx}" y="{by}" width="{p_w}" height="17" rx="8.5" fill="#dbeafe"/>'
            )
            lines.append(
                f'  <text x="{bx + 8}" y="{by + 12}" class="badge-text" fill="#1d4ed8">'
                f"{escape(prune_txt)}</text>"
            )

        # Bars for the 4 engine configurations
        speedup_sq = float(q.get("speedup_vs_sqlite", 0.0))
        for si, (key, _, color) in enumerate(series_spec):
            val = float(q.get(key, 0.0))
            by_bar = gy + si * (bar_h + bar_gap)
            bar_end = x_for_ms(val) if val > 0 else chart_left + 2
            bar_w = max(3.0, bar_end - chart_left)
            lines.append(
                f'  <rect x="{chart_left}" y="{by_bar}" width="{bar_w:.1f}" height="{bar_h}" '
                f'rx="3" fill="{color}"/>'
            )
            lbl = _format_ms(val) if val > 0 else "n/a"
            if si == 0 and speedup_sq >= 1.1:
                lbl = f"{lbl} ({speedup_sq:.1f}x vs SQLite)"
            lbl_cls = "val-primary" if si == 0 else "val-label"
            lines.append(
                f'  <text x="{chart_left + bar_w + 6:.1f}" y="{by_bar + 11}" class="{lbl_cls}">'
                f"{escape(lbl)}</text>"
            )

    # Footer
    footer_y = height - 16
    plat = str(meta.get("platform", ""))
    py_ver = str(meta.get("python_version", ""))
    footer_left = "vecql · Vectorized columnar OLAP engine · Zone-map pruning + morsel parallelism"
    footer_right = f"Python {py_ver}" + (f" · {plat}" if plat else "")
    lines.append(
        f'  <text x="{margin_x}" y="{footer_y}" class="footer">{escape(footer_left)}</text>'
    )
    if footer_right.strip():
        lines.append(
            f'  <text x="{width - margin_x}" y="{footer_y}" text-anchor="end" class="footer">'
            f"{escape(footer_right)}</text>"
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
