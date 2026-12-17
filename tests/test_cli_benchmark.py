"""Unit tests for NYC Taxi OLAP benchmark queries, SVG renderer, and CLI."""

from __future__ import annotations

import math
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from vecql import __version__
from vecql.benchmark import BENCHMARK_QUERIES, render_benchmark_svg
from vecql.cli import app

runner = CliRunner()


def _make_synthetic_nyc_tables() -> tuple[pa.Table, pa.Table]:
    """Create small synthetic trips (1,600 rows) and zones tables matching NYC TLC schema."""
    n = 1600
    pu_cycle = [132, 132, 132, 138, 138, 134, 161, 236, 48, 79]
    do_cycle = [236, 161, 132, 48, 265, 138, 79, 134, 161, 236]

    vendor_ids = [2 if i < 1250 else 1 for i in range(n)]
    payment_types = [1 if i < 1150 else (2 if i < 1450 else 4) for i in range(n)]
    passenger_counts = [float((i % 4) + 1) for i in range(n)]
    trip_distances = [
        round(0.8 + (i % 5) * 0.2, 2)
        if i % 10 < 5
        else (round(3.5 + (i % 6) * 0.9, 2) if i % 10 < 8 else round(11.5 + (i % 8) * 1.4, 2))
        for i in range(n)
    ]
    pu_ids = [pu_cycle[i % len(pu_cycle)] for i in range(n)]
    do_ids = [do_cycle[i % len(do_cycle)] for i in range(n)]
    fare_amounts = [round(10.0 + (i % 50) * 2.5 + i * 0.01, 2) for i in range(n)]
    tip_amounts = [round((i % 15) * 1.25 + (i % 7) * 0.03, 2) for i in range(n)]
    # Strictly unique total_amount < 500 to guarantee deterministic Top-N ordering
    total_amounts = [round(12.0 + (i * 0.29), 3) for i in range(n)]

    trips = pa.table(
        {
            "VendorID": pa.array(vendor_ids, type=pa.int64()),
            "passenger_count": pa.array(passenger_counts, type=pa.float64()),
            "trip_distance": pa.array(trip_distances, type=pa.float64()),
            "PULocationID": pa.array(pu_ids, type=pa.int64()),
            "DOLocationID": pa.array(do_ids, type=pa.int64()),
            "payment_type": pa.array(payment_types, type=pa.int64()),
            "fare_amount": pa.array(fare_amounts, type=pa.float64()),
            "tip_amount": pa.array(tip_amounts, type=pa.float64()),
            "total_amount": pa.array(total_amounts, type=pa.float64()),
        }
    )

    zones = pa.table(
        {
            "LocationID": pa.array([48, 79, 132, 134, 138, 161, 236, 265], type=pa.int64()),
            "Borough": pa.array(
                [
                    "Manhattan",
                    "Manhattan",
                    "Queens",
                    "Queens",
                    "Queens",
                    "Manhattan",
                    "Manhattan",
                    "Unknown",
                ],
                type=pa.string(),
            ),
            "Zone": pa.array(
                [
                    "Clinton East",
                    "East Village",
                    "JFK Airport",
                    "Kew Gardens",
                    "LaGuardia Airport",
                    "Midtown Center",
                    "Upper East Side North",
                    "Outside of NYC",
                ],
                type=pa.string(),
            ),
            "service_zone": pa.array(
                [
                    "Yellow Zone",
                    "Yellow Zone",
                    "Airports",
                    "Boro Zone",
                    "Airports",
                    "Yellow Zone",
                    "Yellow Zone",
                    "N/A",
                ],
                type=pa.string(),
            ),
        }
    )
    return trips, zones


def _rows_approx_equal(
    left: list[tuple[Any, ...]],
    right: list[tuple[Any, ...]],
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> bool:
    if len(left) != len(right):
        return False
    for r1, r2 in zip(left, right):
        if len(r1) != len(r2):
            return False
        for v1, v2 in zip(r1, r2):
            if v1 is None or v2 is None:
                if v1 is not v2:
                    return False
            elif isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                if not math.isclose(float(v1), float(v2), rel_tol=rtol, abs_tol=atol):
                    return False
            elif v1 != v2:
                return False
    return True


def _sample_report() -> dict[str, Any]:
    latencies = [
        (12.4, 165.0, 66.3, 4.9, 46, 42, 91.3),
        (84.2, 412.0, 837.9, 6.6, 46, 0, 0.0),
        (96.5, 490.0, 796.0, 7.4, 46, 0, 0.0),
        (38.1, 280.0, 147.1, 4.6, 46, 0, 0.0),
        (110.3, 520.0, 800.4, 11.9, 46, 0, 0.0),
        (118.7, 610.0, 1440.6, 11.4, 46, 0, 0.0),
        (18.6, 210.0, 73.5, 2.9, 46, 40, 86.96),
    ]
    query_entries = []
    for q, (mt, unopt, sq, dk, rg_tot, rg_pruned, prune_pct) in zip(BENCHMARK_QUERIES, latencies):
        query_entries.append(
            {
                "id": q.id,
                "name": q.name,
                "description": q.description,
                "sql": q.sql,
                "ordered": q.ordered,
                "rows_returned": 10,
                "vecql_unopt_ms": unopt,
                "vecql_opt_1t_ms": round(mt * 2.1, 2),
                "vecql_opt_mt_ms": mt,
                "sqlite3_ms": sq,
                "duckdb_ms": dk,
                "row_groups_total": rg_tot,
                "row_groups_pruned": rg_pruned,
                "prune_rate_pct": prune_pct,
                "speedup_vs_unopt": round(unopt / mt, 2),
                "speedup_vs_sqlite": round(sq / mt, 2),
                "ratio_vs_duckdb": round(mt / dk, 2),
                "duckdb_exact_match": True,
                "oracle_detail": "exact match",
            }
        )

    return {
        "metadata": {
            "dataset": "NYC TLC Yellow Taxi Trip Records (2024-01)",
            "row_count": 2_964_624,
            "row_groups_total": 46,
            "parquet_size_bytes": 49_961_641,
            "vql_size_bytes": 44_200_000,
            "threads": 4,
            "repeats": 3,
            "platform": "TestOS",
            "python_version": "3.11.9",
        },
        "queries": query_entries,
        "summary": {
            "queries_total": len(query_entries),
            "duckdb_exact_matches": len(query_entries),
            "all_exact_match": True,
            "geomean_speedup_vs_unopt": 6.42,
            "geomean_speedup_vs_sqlite": 6.85,
            "geomean_ratio_vs_duckdb": 8.21,
            "max_prune_rate_pct": 91.3,
        },
    }


def test_benchmark_queries_metadata_structure() -> None:
    assert len(BENCHMARK_QUERIES) == 7
    ids = [q.id for q in BENCHMARK_QUERIES]
    assert len(set(ids)) == 7
    for q in BENCHMARK_QUERIES:
        assert q.id and q.name and q.description and q.sql
        assert isinstance(q.ordered, bool)
        # Dict-style access compatibility
        assert q["id"] == q.id
        assert q["sql"] == q.sql
        assert "ordered" in q
        d = q.to_dict()
        assert set(d.keys()) == {"id", "name", "description", "sql", "ordered"}


def test_benchmark_queries_run_identically_on_duckdb_and_sqlite() -> None:
    trips, zones = _make_synthetic_nyc_tables()

    # Load into DuckDB
    dcon = duckdb.connect()
    dcon.register("trips", trips)
    dcon.register("zones", zones)

    # Load into SQLite3
    scon = sqlite3.connect(":memory:")
    scon.execute(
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
    trip_cols = [trips.column(i).to_pylist() for i in range(trips.num_columns)]
    scon.executemany("INSERT INTO trips VALUES (?,?,?,?,?,?,?,?,?)", zip(*trip_cols))

    scon.execute(
        """
        CREATE TABLE zones (
            LocationID INTEGER,
            Borough TEXT,
            Zone TEXT,
            service_zone TEXT
        )
        """
    )
    zone_cols = [zones.column(i).to_pylist() for i in range(zones.num_columns)]
    scon.executemany("INSERT INTO zones VALUES (?,?,?,?)", zip(*zone_cols))
    scon.commit()

    try:
        for q in BENCHMARK_QUERIES:
            duck_rows = dcon.execute(q.sql).fetchall()
            sqlite_rows = scon.execute(q.sql).fetchall()
            assert len(duck_rows) > 0, f"{q.id} returned 0 rows on synthetic dataset"
            assert _rows_approx_equal(duck_rows, sqlite_rows), (
                f"DuckDB vs SQLite mismatch on {q.id}:\n"
                f"  DuckDB: {duck_rows[:5]}\n"
                f"  SQLite: {sqlite_rows[:5]}"
            )
    finally:
        dcon.close()
        scon.close()


def test_render_benchmark_svg_valid_xml_and_metrics(tmp_path: Path) -> None:
    report = _sample_report()
    out_svg = tmp_path / "olap_benchmark.svg"

    returned = render_benchmark_svg(report, out_svg)
    assert returned == out_svg
    assert out_svg.exists()

    svg_text = out_svg.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")

    # Key labels, badges, and metrics are rendered
    assert "2.96M" in svg_text
    assert "7/7 Exact" in svg_text
    assert "91.3% skipped" in svg_text
    assert "6.8x vs SQLite" in svg_text or "6.9x vs SQLite" in svg_text
    assert "vecql (opt 4T)" in svg_text
    assert "vecql (unopt 1T)" in svg_text
    assert "SQLite3" in svg_text
    assert "DuckDB" in svg_text
    for q in BENCHMARK_QUERIES:
        assert q.id.split("_", 1)[0] in svg_text
        assert q.name in svg_text


def test_render_benchmark_svg_escapes_xml_and_handles_edge_values(tmp_path: Path) -> None:
    report = {
        "metadata": {"row_count": 500, "threads": 2, "repeats": 1},
        "queries": [
            {
                "id": "Q1_special",
                "name": "A < B & C > D",
                "vecql_opt_mt_ms": 0.05,
                "vecql_unopt_ms": 0.25,
                "sqlite3_ms": 1.2,
                "duckdb_ms": 0.02,
                "row_groups_total": 4,
                "row_groups_pruned": 3,
                "prune_rate_pct": 75.0,
                "speedup_vs_sqlite": 24.0,
                "speedup_vs_unopt": 5.0,
                "duckdb_exact_match": False,
            }
        ],
        "summary": {
            "queries_total": 1,
            "duckdb_exact_matches": 0,
            "all_exact_match": False,
            "geomean_speedup_vs_sqlite": 24.0,
            "geomean_speedup_vs_unopt": 5.0,
            "max_prune_rate_pct": 75.0,
        },
    }
    svg_path = render_benchmark_svg(report, tmp_path / "edge.svg")
    svg_text = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert "A &lt; B &amp; C &gt; D" in svg_text
    assert "0/1 Exact" in svg_text


def test_cli_version_and_help() -> None:
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert __version__ in res.stdout

    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in ("version", "info", "convert", "query", "explain", "shell", "benchmark"):
        assert cmd in help_res.stdout


@pytest.mark.parametrize(
    "cmd", ["version", "info", "convert", "query", "explain", "shell", "benchmark"]
)
def test_cli_subcommand_help(cmd: str) -> None:
    res = runner.invoke(app, [cmd, "--help"])
    assert res.exit_code == 0


def test_cli_info_parquet_and_csv(tmp_path: Path) -> None:
    trips, zones = _make_synthetic_nyc_tables()
    pq_path = tmp_path / "trips.parquet"
    csv_path = tmp_path / "zones.csv"
    pq.write_table(trips, pq_path)
    pa_csv.write_csv(zones, csv_path)

    res_pq = runner.invoke(app, ["info", str(pq_path)])
    assert res_pq.exit_code == 0
    assert "Parquet" in res_pq.stdout
    assert "PULocationID" in res_pq.stdout

    res_csv = runner.invoke(app, ["info", str(csv_path)])
    assert res_csv.exit_code == 0
    assert "CSV" in res_csv.stdout
    assert "Borough" in res_csv.stdout

    res_missing = runner.invoke(app, ["info", str(tmp_path / "missing.vql")])
    assert res_missing.exit_code != 0


def test_cli_query_rejects_bad_table_spec() -> None:
    res = runner.invoke(app, ["query", "SELECT 1", "--table", "not_a_valid_spec"])
    assert res.exit_code != 0


def test_cli_benchmark_command_forwards_args(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(
        data_dir: Path,
        out_dir: Path,
        threads: int = 4,
        repeats: int = 3,
        sqlite_limit: int | None = None,
    ) -> dict[str, Any]:
        captured.update(
            {
                "data_dir": data_dir,
                "out_dir": out_dir,
                "threads": threads,
                "repeats": repeats,
                "sqlite_limit": sqlite_limit,
            }
        )
        return _sample_report()

    monkeypatch.setattr("vecql.cli.run_nyc_taxi_benchmark", fake_run)
    res = runner.invoke(
        app,
        [
            "benchmark",
            "--data-dir",
            str(tmp_path / "data"),
            "--out-dir",
            str(tmp_path / "out"),
            "--threads",
            "2",
            "--repeats",
            "1",
        ],
        env={"COLUMNS": "140"},
    )
    assert res.exit_code == 0
    assert captured["threads"] == 2
    assert captured["repeats"] == 1
    assert "7/7" in res.stdout
    assert "Q1_zonemap_jfk" in res.stdout


def test_no_hardcoded_personal_paths() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "vecql"
    for rel in ("benchmark.py", "cli.py"):
        content = (root / rel).read_text(encoding="utf-8")
        assert "/Users/" not in content
        assert "/home/" not in content
