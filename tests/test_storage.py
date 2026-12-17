"""Comprehensive tests for vecql.storage backends, zone maps, and the .vql binary format."""

from __future__ import annotations

import builtins
import concurrent.futures
import datetime
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vecql.storage import (
    MAGIC,
    CsvTable,
    EncodingType,
    MemoryTable,
    ParquetTable,
    TableSource,
    VqlTable,
    VqlWriter,
    compute_zone_map,
)
from vecql.types import (
    ColumnSchema,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    PlanError,
    TableSchema,
)


def _collect_dicts(
    source: TableSource,
    columns: list[str] | None = None,
    row_group_ids: list[int] | None = None,
    chunk_size: int = 4096,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chunk in source.iter_chunks(
        columns=columns, row_group_ids=row_group_ids, chunk_size=chunk_size
    ):
        rows.extend(chunk.to_dicts())
    return rows


# ---------------------------------------------------------------------------
# MemoryTable tests
# ---------------------------------------------------------------------------


class TestMemoryTable:
    def test_from_arrow_row_groups_and_zone_maps(self) -> None:
        ts_vals = [
            datetime.datetime(2024, 1, 1) + datetime.timedelta(hours=i) for i in range(10)
        ]
        table = pa.table(
            {
                "id": pa.array([10, 20, 30, None, 50, 60, 70, 80, 90, 100], type=pa.int64()),
                "score": pa.array([1.5, 2.5, None, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5]),
                "flag": pa.array([True, False, True, None, False, True, True, True, True, True]),
                "name": pa.array(["b", "a", "c", None, "e", "z", "m", "n", "o", "p"]),
                "ts": pa.array(ts_vals, type=pa.timestamp("us")),
            }
        )
        mt = MemoryTable.from_arrow(table, row_group_size=4)
        assert mt.num_rows == 10
        assert len(mt.row_groups) == 3
        assert [rg.row_count for rg in mt.row_groups] == [4, 4, 2]

        rg0 = mt.row_groups[0]
        assert rg0.zone_maps["id"].min_val == 10
        assert rg0.zone_maps["id"].max_val == 30
        assert rg0.zone_maps["id"].null_count == 1
        assert rg0.zone_maps["id"].row_count == 4
        assert rg0.zone_maps["score"].min_val == 1.5
        assert rg0.zone_maps["score"].max_val == 4.5
        assert rg0.zone_maps["flag"].min_val is False
        assert rg0.zone_maps["flag"].max_val is True
        assert rg0.zone_maps["name"].min_val == "a"
        assert rg0.zone_maps["name"].max_val == "c"
        assert isinstance(rg0.zone_maps["ts"].min_val, int)
        assert rg0.zone_maps["ts"].min_val < rg0.zone_maps["ts"].max_val

        # RG 2 has all-True bools
        assert mt.row_groups[2].zone_maps["flag"].min_val is True
        assert mt.row_groups[2].zone_maps["flag"].max_val is True

        # Round-trip via iter_chunks with small chunk_size
        chunks = list(mt.iter_chunks(chunk_size=3))
        assert sum(c.num_rows for c in chunks) == 10
        assert all(c.num_rows <= 3 for c in chunks)

    def test_from_dict_inferred_and_explicit_schema(self) -> None:
        mt_inferred = MemoryTable.from_dict(
            {"a": [1, 2, 3, 4, 5], "b": ["x", None, "z", "y", "w"]},
            row_group_size=2,
        )
        assert mt_inferred.num_rows == 5
        assert len(mt_inferred.row_groups) == 3
        assert mt_inferred.schema.get("a").dtype is DataType.INT64  # type: ignore[union-attr]
        assert mt_inferred.schema.get("b").dtype is DataType.STRING  # type: ignore[union-attr]

        schema = TableSchema(
            (
                ColumnSchema("ID", DataType.INT64),
                ColumnSchema("created_at", DataType.TIMESTAMP),
            )
        )
        d0 = datetime.datetime(2024, 1, 1, 0, 0, 0)
        d1 = datetime.date(2024, 1, 2)
        mt_explicit = MemoryTable.from_dict(
            {"id": [1, 2, None], "created_at": [d0, d1, None]},
            schema=schema,
            row_group_size=2,
        )
        assert mt_explicit.num_rows == 3
        rows = _collect_dicts(mt_explicit)
        assert rows[0]["ID"] == 1
        assert rows[1]["created_at"] - rows[0]["created_at"] == 86_400 * 1_000_000
        assert rows[2] == {"ID": None, "created_at": None}

    def test_from_chunks_with_selection_and_empty(self) -> None:
        schema = TableSchema(
            (ColumnSchema("x", DataType.INT64), ColumnSchema("s", DataType.STRING))
        )
        c1 = DataChunk(
            columns={
                "x": ColumnVector.from_pylist([10, 20, 30, 40], DataType.INT64),
                "s": ColumnVector.from_pylist(["a", "b", "c", "d"], DataType.STRING),
            }
        ).select(np.array([1, 3], dtype=np.int32))
        c_empty = DataChunk.empty(schema)
        c2 = DataChunk(
            columns={
                "x": ColumnVector.from_pylist([50], DataType.INT64),
                "s": ColumnVector.from_pylist(["e"], DataType.STRING),
            }
        )
        mt = MemoryTable.from_chunks([c1, c_empty, c2], schema)
        assert mt.num_rows == 3
        assert len(mt.row_groups) == 2
        assert mt.row_groups[0].zone_maps["x"].min_val == 20
        assert mt.row_groups[0].zone_maps["x"].max_val == 40
        assert _collect_dicts(mt) == [
            {"x": 20, "s": "b"},
            {"x": 40, "s": "d"},
            {"x": 50, "s": "e"},
        ]

    def test_column_resolution_ordering_empty_projection_and_errors(self) -> None:
        mt = MemoryTable.from_dict({"Alpha": [1, 2, 3], "Beta": ["x", "y", "z"], "Gamma": [9.0, 8.0, 7.0]})
        # Case-insensitive & preserves requested order
        chunks = list(mt.iter_chunks(columns=["gamma", "ALPHA"]))
        assert len(chunks) == 1
        assert chunks[0].column_names == ["Gamma", "Alpha"]
        assert chunks[0].to_dicts() == [
            {"Gamma": 9.0, "Alpha": 1},
            {"Gamma": 8.0, "Alpha": 2},
            {"Gamma": 7.0, "Alpha": 3},
        ]

        # columns == [] (COUNT(*) pattern) yields accurate chunk.num_rows
        count_chunks = list(mt.iter_chunks(columns=[], chunk_size=2))
        assert [c.num_rows for c in count_chunks] == [2, 1]
        assert sum(c.num_rows for c in count_chunks) == 3

        # row_group_ids == [] yields nothing
        assert list(mt.iter_chunks(row_group_ids=[])) == []

        # Unknown column raises PlanError
        with pytest.raises(PlanError):
            list(mt.iter_chunks(columns=["does_not_exist"]))

        # Out-of-range row group raises ExecutionError
        with pytest.raises(ExecutionError):
            list(mt.iter_chunks(row_group_ids=[99]))

        # Invalid chunk_size
        with pytest.raises(ValueError):
            list(mt.iter_chunks(chunk_size=0))

    def test_empty_table(self) -> None:
        empty_arrow = pa.table({"a": pa.array([], type=pa.int64()), "b": pa.array([], type=pa.string())})
        mt = MemoryTable.from_arrow(empty_arrow)
        assert mt.num_rows == 0
        assert mt.row_groups == []
        assert list(mt.iter_chunks()) == []
        assert mt.to_arrow().num_rows == 0
        assert mt.to_arrow().column_names == ["a", "b"]


# ---------------------------------------------------------------------------
# ParquetTable tests
# ---------------------------------------------------------------------------


class TestParquetTable:
    def test_zone_maps_including_timestamps_and_dates(self, tmp_path: Path) -> None:
        pq_path = tmp_path / "events.parquet"
        t0 = datetime.datetime(2024, 1, 1, 0, 0, 0)
        t1 = datetime.datetime(2024, 1, 2, 12, 30, 0, 123456)
        t2 = datetime.datetime(2024, 6, 1, 0, 0, 0)
        t3 = datetime.datetime(2024, 12, 31, 23, 59, 59)

        tbl = pa.table(
            {
                "id": pa.array([1, 2, 3, 4, 100, 200, 300, 400], type=pa.int64()),
                "val": pa.array([1.0, 2.0, None, 4.0, 50.0, 60.0, 70.0, 80.0], type=pa.float64()),
                "cat": pa.array(["b", "a", "c", "b", "x", "z", "y", "x"], type=pa.string()),
                "ok": pa.array([False, False, False, False, True, True, None, True], type=pa.bool_()),
                "ts_us": pa.array([t0, t1, None, t1, t2, t3, t2, t3], type=pa.timestamp("us")),
                "ts_ms": pa.array(
                    [t0, datetime.datetime(2024, 1, 2, 12, 30, 0), None, t0, t2, t3, t2, t3],
                    type=pa.timestamp("ms"),
                ),
                "ts_tz": pa.array(
                    [
                        t0.replace(tzinfo=datetime.timezone.utc),
                        t1.replace(tzinfo=datetime.timezone.utc),
                        None,
                        t0.replace(tzinfo=datetime.timezone.utc),
                        t2.replace(tzinfo=datetime.timezone.utc),
                        t3.replace(tzinfo=datetime.timezone.utc),
                        t2.replace(tzinfo=datetime.timezone.utc),
                        t3.replace(tzinfo=datetime.timezone.utc),
                    ],
                    type=pa.timestamp("us", tz="UTC"),
                ),
                "day": pa.array(
                    [
                        datetime.date(2024, 1, 1),
                        datetime.date(2024, 1, 5),
                        None,
                        datetime.date(2024, 1, 2),
                        datetime.date(2024, 6, 1),
                        datetime.date(2024, 6, 10),
                        datetime.date(2024, 6, 2),
                        datetime.date(2024, 6, 3),
                    ],
                    type=pa.date32(),
                ),
                "all_null": pa.array([None] * 8, type=pa.int64()),
            }
        )
        pq.write_table(tbl, pq_path, row_group_size=4)

        pt = ParquetTable(pq_path)
        assert pt.num_rows == 8
        assert len(pt.row_groups) == 2

        rg0, rg1 = pt.row_groups
        assert rg0.row_count == 4
        assert rg1.row_count == 4
        assert rg0.zone_maps["id"].min_val == 1
        assert rg0.zone_maps["id"].max_val == 4
        assert rg1.zone_maps["id"].min_val == 100
        assert rg1.zone_maps["id"].max_val == 400
        assert rg0.zone_maps["val"].null_count == 1
        assert rg0.zone_maps["cat"].min_val == "a"
        assert rg0.zone_maps["cat"].max_val == "c"
        assert rg0.zone_maps["ok"].min_val is False
        assert rg0.zone_maps["ok"].max_val is False
        assert rg1.zone_maps["ok"].min_val is True
        assert rg1.zone_maps["ok"].max_val is True
        assert rg0.zone_maps["all_null"].all_null is True
        assert rg0.zone_maps["all_null"].min_val is None

        # Verify normalized timestamp zone maps EXACTLY match read int64 microsecond values
        rg0_chunks = list(pt.iter_chunks(columns=["ts_us", "ts_ms", "ts_tz", "day"], row_group_ids=[0]))
        rg0_combined = DataChunk.concat(rg0_chunks)
        for col in ("ts_us", "ts_ms", "ts_tz", "day"):
            vals = [v for v in rg0_combined.get_column(col).to_pylist() if v is not None]
            assert isinstance(rg0.zone_maps[col].min_val, int)
            assert isinstance(rg0.zone_maps[col].max_val, int)
            assert rg0.zone_maps[col].min_val == min(vals)
            assert rg0.zone_maps[col].max_val == max(vals)

    def test_projection_row_group_pruning_and_chunking(self, tmp_path: Path) -> None:
        pq_path = tmp_path / "multi_rg.parquet"
        tbl = pa.table(
            {
                "k": list(range(30)),
                "v": [f"val_{i}" for i in range(30)],
                "w": [float(i) * 0.5 for i in range(30)],
            }
        )
        pq.write_table(tbl, pq_path, row_group_size=10)
        pt = ParquetTable(pq_path)
        assert len(pt.row_groups) == 3

        # Read only row group 1 and columns ["W", "k"] with chunk_size=4
        chunks = list(pt.iter_chunks(columns=["W", "k"], row_group_ids=[1], chunk_size=4))
        assert [c.num_rows for c in chunks] == [4, 4, 2]
        assert chunks[0].column_names == ["w", "k"]
        rows = [r for c in chunks for r in c.to_dicts()]
        assert rows == [{"w": float(i) * 0.5, "k": i} for i in range(10, 20)]

        # Empty projection (COUNT(*))
        count_chunks = list(pt.iter_chunks(columns=[], row_group_ids=[0, 2], chunk_size=7))
        assert sum(c.num_rows for c in count_chunks) == 20

        # Empty row_group_ids
        assert list(pt.iter_chunks(row_group_ids=[])) == []


# ---------------------------------------------------------------------------
# CsvTable tests
# ---------------------------------------------------------------------------


class TestCsvTable:
    def test_csv_loading_zone_maps_and_pruning(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "orders.csv"
        lines = ["order_id,region,amount,active"]
        for i in range(25):
            region = ["US", "EU", "APAC"][i % 3]
            amt = "" if i == 5 else f"{(i + 1) * 10.5:.1f}"
            active = "true" if i % 2 == 0 else "false"
            lines.append(f"{i},{region},{amt},{active}")
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        ct = CsvTable(csv_path, row_group_size=10)
        assert ct.num_rows == 25
        assert len(ct.row_groups) == 3
        assert ct.row_groups[0].zone_maps["order_id"].min_val == 0
        assert ct.row_groups[0].zone_maps["order_id"].max_val == 9
        assert ct.row_groups[0].zone_maps["amount"].null_count == 1
        assert ct.row_groups[2].zone_maps["order_id"].min_val == 20
        assert ct.row_groups[2].zone_maps["order_id"].max_val == 24

        rows = _collect_dicts(ct, columns=["REGION", "order_id"], row_group_ids=[2], chunk_size=3)
        assert len(rows) == 5
        assert rows[0] == {"region": "APAC", "order_id": 20}
        assert rows[-1] == {"region": "US", "order_id": 24}

    def test_empty_csv_header_only(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "empty.csv"
        csv_path.write_text("a,b\n", encoding="utf-8")
        ct = CsvTable(csv_path)
        assert ct.num_rows == 0
        assert ct.row_groups == []
        assert list(ct.iter_chunks()) == []


# ---------------------------------------------------------------------------
# Native .vql format tests: all 4 encodings, nulls, corruption, pruning, sort_by
# ---------------------------------------------------------------------------


class TestVqlFormat:
    def test_all_four_encodings_selection_and_roundtrip(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        n = 500

        # 1. DICTIONARY: low-cardinality STRING (distinct_ratio = 4/500 = 0.008 < 0.5)
        dict_strings = [["US", "EU", "APAC", "LATAM"][i % 4] for i in range(n)]
        # 2. DELTA_INT: monotonic INT64 & TIMESTAMP, plus small-jitter INT64
        mono_ids = list(range(10_000, 10_000 + n * 3, 3))
        desc_ids = list(range(50_000, 50_000 - n * 2, -2))
        jitter_ints = [1_000_000 + int(rng.integers(-25, 26)) for _ in range(n)]
        base_ts = datetime.datetime(2024, 1, 1)
        ts_series = [base_ts + datetime.timedelta(seconds=i * 5) for i in range(n)]
        # 3. RLE: run count < 0.4 * n
        rle_ints = [100] * 150 + [200] * 200 + [300] * 150
        rle_bools = [True] * 250 + [False] * 250
        rle_floats = [3.14] * 300 + [2.71] * 200
        # 4. PLAIN: high-cardinality STRING, random FLOAT64, wide random INT64
        plain_strings = [f"unique_user_{i}_🚀" for i in range(n)]
        plain_floats = rng.uniform(-1e6, 1e6, size=n).tolist()
        plain_ints = rng.integers(-10**12, 10**12, size=n, dtype=np.int64).tolist()

        table = pa.table(
            {
                "dict_str": pa.array(dict_strings, type=pa.string()),
                "mono_id": pa.array(mono_ids, type=pa.int64()),
                "desc_id": pa.array(desc_ids, type=pa.int64()),
                "jitter_int": pa.array(jitter_ints, type=pa.int64()),
                "ts": pa.array(ts_series, type=pa.timestamp("us")),
                "rle_int": pa.array(rle_ints, type=pa.int64()),
                "rle_bool": pa.array(rle_bools, type=pa.bool_()),
                "rle_float": pa.array(rle_floats, type=pa.float64()),
                "plain_str": pa.array(plain_strings, type=pa.string()),
                "plain_float": pa.array(plain_floats, type=pa.float64()),
                "plain_int": pa.array(plain_ints, type=pa.int64()),
            }
        )

        vql_path = tmp_path / "encodings.vql"
        metas = VqlWriter.write(table, vql_path, row_group_size=1000)
        assert len(metas) == 1

        # Verify magic bytes at start and end of file
        raw = vql_path.read_bytes()
        assert raw[:4] == MAGIC
        assert raw[-4:] == MAGIC

        vt = VqlTable(vql_path)
        assert vt.num_rows == n
        assert len(vt.row_groups) == 1

        # Verify every expected EncodingType was selected!
        assert vt.column_encoding(0, "dict_str") is EncodingType.DICTIONARY
        assert vt.column_encoding(0, "mono_id") is EncodingType.DELTA_INT
        assert vt.column_encoding(0, "desc_id") is EncodingType.DELTA_INT
        assert vt.column_encoding(0, "jitter_int") is EncodingType.DELTA_INT
        assert vt.column_encoding(0, "ts") is EncodingType.DELTA_INT
        assert vt.column_encoding(0, "rle_int") is EncodingType.RLE
        assert vt.column_encoding(0, "rle_bool") is EncodingType.RLE
        assert vt.column_encoding(0, "rle_float") is EncodingType.RLE
        assert vt.column_encoding(0, "plain_str") is EncodingType.PLAIN
        assert vt.column_encoding(0, "plain_float") is EncodingType.PLAIN
        assert vt.column_encoding(0, "plain_int") is EncodingType.PLAIN

        # Verify DICTIONARY string is decoded LAZILY into ColumnVector(..., dictionary=...)
        dict_chunks = list(vt.iter_chunks(columns=["dict_str"], chunk_size=128))
        for ch in dict_chunks:
            vec = ch.get_column("dict_str")
            assert vec.is_dict_encoded is True
            assert vec.dictionary is not None
            assert len(vec.dictionary) == 4

        # Verify exact round-trip of all columns
        result_table = vt.to_arrow()
        assert result_table.num_rows == n
        assert result_table.column("dict_str").to_pylist() == dict_strings
        assert result_table.column("mono_id").to_pylist() == mono_ids
        assert result_table.column("desc_id").to_pylist() == desc_ids
        assert result_table.column("jitter_int").to_pylist() == jitter_ints
        assert result_table.column("ts").to_pylist() == ts_series
        assert result_table.column("rle_int").to_pylist() == rle_ints
        assert result_table.column("rle_bool").to_pylist() == rle_bools
        assert result_table.column("rle_float").to_pylist() == rle_floats
        assert result_table.column("plain_str").to_pylist() == plain_strings
        assert result_table.column("plain_float").to_pylist() == plain_floats
        assert result_table.column("plain_int").to_pylist() == plain_ints

    @pytest.mark.parametrize("n", [1, 7, 8, 9, 15, 16, 17, 65])
    def test_null_bitmaps_across_all_types_and_encodings(self, tmp_path: Path, n: int) -> None:
        """Stress-test np.packbits/np.unpackbits for boundary lengths and nulls in every encoding."""
        dict_s = [None if i % 3 == 0 else ("A" if i % 2 == 0 else "B") for i in range(n)]
        plain_s = [None if i % 4 == 0 else f"str_{i}_é\x00x" for i in range(n)]
        delta_i = [None if i in (0, n // 2, n - 1) else 1000 + i * 7 for i in range(n)]
        rle_i = [None if i % 5 == 0 else (42 if i < n // 2 else 99) for i in range(n)]
        rle_b = [None if i == 0 else (i < n // 2) for i in range(n)]
        flt = [None if i % 3 == 1 else float(i) * 1.25 for i in range(n)]
        all_null_i = [None] * n
        all_null_s = [None] * n

        tbl = pa.table(
            {
                "dict_s": pa.array(dict_s, type=pa.string()),
                "plain_s": pa.array(plain_s, type=pa.string()),
                "delta_i": pa.array(delta_i, type=pa.int64()),
                "rle_i": pa.array(rle_i, type=pa.int64()),
                "rle_b": pa.array(rle_b, type=pa.bool_()),
                "flt": pa.array(flt, type=pa.float64()),
                "all_null_i": pa.array(all_null_i, type=pa.int64()),
                "all_null_s": pa.array(all_null_s, type=pa.string()),
            }
        )
        vql_path = tmp_path / f"nulls_{n}.vql"
        VqlWriter.write(tbl, vql_path, row_group_size=1024)
        vt = VqlTable(vql_path)
        out = vt.to_arrow()

        assert out.column("dict_s").to_pylist() == dict_s
        assert out.column("plain_s").to_pylist() == plain_s
        assert out.column("delta_i").to_pylist() == delta_i
        assert out.column("rle_i").to_pylist() == rle_i
        assert out.column("rle_b").to_pylist() == rle_b
        assert out.column("flt").to_pylist() == flt
        assert out.column("all_null_i").to_pylist() == all_null_i
        assert out.column("all_null_s").to_pylist() == all_null_s
        assert vt.row_groups[0].zone_maps["all_null_i"].all_null is True
        assert vt.row_groups[0].zone_maps["all_null_s"].all_null is True

    def test_extreme_int64_and_special_floats_roundtrip(self, tmp_path: Path) -> None:
        """Extreme int64 values that would overflow signed subtraction and NaN/Inf floats."""
        int_vals = [-(2**63), 2**63 - 1, -(2**63), 2**63 - 1, 0, -1, 1]
        flt_vals = [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 1.5, None]
        tbl = pa.table(
            {
                "extreme_i": pa.array(int_vals, type=pa.int64()),
                "special_f": pa.array(flt_vals, type=pa.float64()),
            }
        )
        vql_path = tmp_path / "extreme.vql"
        VqlWriter.write(tbl, vql_path)
        vt = VqlTable(vql_path)

        # Overflow prevented DELTA_INT -> fell back to PLAIN cleanly
        assert vt.column_encoding(0, "extreme_i") is EncodingType.PLAIN
        # Non-finite floats produce conservative None zone map bounds
        assert vt.row_groups[0].zone_maps["special_f"].min_val is None
        assert vt.row_groups[0].zone_maps["special_f"].max_val is None

        out = vt.to_arrow()
        assert out.column("extreme_i").to_pylist() == int_vals
        out_f = out.column("special_f").to_pylist()
        assert math.isnan(out_f[0])
        assert out_f[1] == float("inf")
        assert out_f[2] == float("-inf")
        assert out_f[3] == 0.0
        assert out_f[5] == 1.5
        assert out_f[6] is None

    def test_empty_table_vql_roundtrip(self, tmp_path: Path) -> None:
        tbl = pa.table(
            {
                "id": pa.array([], type=pa.int64()),
                "label": pa.array([], type=pa.string()),
            }
        )
        vql_path = tmp_path / "empty.vql"
        metas = VqlWriter.write(tbl, vql_path)
        assert metas == []

        vt = VqlTable(vql_path)
        assert vt.num_rows == 0
        assert vt.row_groups == []
        assert vt.schema.names == ["id", "label"]
        assert list(vt.iter_chunks()) == []
        assert vt.to_arrow().num_rows == 0

    def test_crc32_and_magic_corruption_detection(self, tmp_path: Path) -> None:
        tbl = pa.table(
            {
                "a": list(range(100)),
                "b": [f"row_{i}" for i in range(100)],
            }
        )
        good_path = tmp_path / "good.vql"
        VqlWriter.write(tbl, good_path, row_group_size=50)
        good_bytes = good_path.read_bytes()

        # 1. Corrupt leading magic
        bad_head = tmp_path / "bad_head.vql"
        bad_head.write_bytes(b"XXXX" + good_bytes[4:])
        with pytest.raises(ExecutionError, match="header magic"):
            VqlTable(bad_head)

        # 2. Corrupt trailing magic
        bad_tail = tmp_path / "bad_tail.vql"
        bad_tail.write_bytes(good_bytes[:-4] + b"YYYY")
        with pytest.raises(ExecutionError, match="trailing magic"):
            VqlTable(bad_tail)

        # 3. Truncated file
        short_file = tmp_path / "short.vql"
        short_file.write_bytes(b"VQL1short")
        with pytest.raises(ExecutionError, match="too short"):
            VqlTable(short_file)

        # 4. Corrupt footer JSON byte -> footer CRC32 mismatch
        footer_len = struct.unpack("<Q", good_bytes[-16:-8])[0]
        footer_start = len(good_bytes) - 16 - footer_len
        corrupted_footer = bytearray(good_bytes)
        corrupted_footer[footer_start + 5] ^= 0xFF
        bad_footer = tmp_path / "bad_footer.vql"
        bad_footer.write_bytes(bytes(corrupted_footer))
        with pytest.raises(ExecutionError, match="CRC32"):
            VqlTable(bad_footer)

        # 5. Corrupt column block byte -> per-column CRC32 mismatch on read
        vt_good = VqlTable(good_path)
        col_a_off, col_a_len = vt_good.column_byte_range(0, "a")
        corrupted_col = bytearray(good_bytes)
        corrupted_col[col_a_off + col_a_len // 2] ^= 0xFF
        bad_col = tmp_path / "bad_col.vql"
        bad_col.write_bytes(bytes(corrupted_col))

        vt_bad = VqlTable(bad_col)  # Footer is still intact!
        with pytest.raises(ExecutionError, match="CRC32"):
            list(vt_bad.iter_chunks(columns=["a"], row_group_ids=[0]))

    def test_true_projection_and_row_group_io_pruning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prove unrequested columns and pruned row groups are NEVER read from disk."""
        n = 400
        tbl = pa.table(
            {
                "c0": list(range(n)),
                "c1": [f"payload_{i}_" + ("x" * 64) for i in range(n)],
                "c2": [float(i) * 1.1 for i in range(n)],
                "c3": [["red", "green", "blue"][i % 3] for i in range(n)],
                "c4": [i % 2 == 0 for i in range(n)],
            }
        )
        vql_path = tmp_path / "pruning.vql"
        VqlWriter.write(tbl, vql_path, row_group_size=100)
        vt = VqlTable(vql_path)
        assert len(vt.row_groups) == 4

        # Part 1: Spy on file reads during iter_chunks(columns=["c3"], row_group_ids=[2])
        expected_off, expected_len = vt.column_byte_range(2, "c3")
        read_log: list[tuple[int, int]] = []
        real_open = builtins.open

        class _TrackingFile:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __enter__(self) -> _TrackingFile:
                self._inner.__enter__()
                return self

            def __exit__(self, *args: Any) -> Any:
                return self._inner.__exit__(*args)

            def seek(self, offset: int, whence: int = 0) -> int:
                return self._inner.seek(offset, whence)

            def read(self, size: int = -1) -> bytes:
                pos = self._inner.tell()
                data = self._inner.read(size)
                read_log.append((pos, len(data)))
                return data

        def tracking_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            fh = real_open(file, mode, *args, **kwargs)
            if Path(file) == vql_path and "b" in mode:
                return _TrackingFile(fh)
            return fh

        monkeypatch.setattr(builtins, "open", tracking_open)
        chunks = list(vt.iter_chunks(columns=["C3"], row_group_ids=[2], chunk_size=30))
        monkeypatch.undo()

        assert read_log == [(expected_off, expected_len)]
        assert sum(c.num_rows for c in chunks) == 100
        assert chunks[0].column_names == ["c3"]
        total_file_size = vql_path.stat().st_size
        assert expected_len < total_file_size // 10

        # Part 2: Corrupt c1 in ALL row groups AND corrupt c0 in RG 1..3;
        # reading ONLY (columns=["c0"], row_group_ids=[0]) must still succeed!
        corrupted = bytearray(vql_path.read_bytes())
        for rg_id in range(4):
            off, length = vt.column_byte_range(rg_id, "c1")
            corrupted[off + length // 2] ^= 0xFF
        for rg_id in (1, 2, 3):
            off, length = vt.column_byte_range(rg_id, "c0")
            corrupted[off + length // 2] ^= 0xFF

        corrupted_path = tmp_path / "partial_corrupt.vql"
        corrupted_path.write_bytes(bytes(corrupted))
        vt_corrupt = VqlTable(corrupted_path)

        # Uncorrupted slice succeeds
        ok_rows = _collect_dicts(vt_corrupt, columns=["c0"], row_group_ids=[0])
        assert [r["c0"] for r in ok_rows] == list(range(100))

        # Corrupted column raises ExecutionError
        with pytest.raises(ExecutionError, match="CRC32"):
            list(vt_corrupt.iter_chunks(columns=["c1"], row_group_ids=[0]))

        # Corrupted row group raises ExecutionError
        with pytest.raises(ExecutionError, match="CRC32"):
            list(vt_corrupt.iter_chunks(columns=["c0"], row_group_ids=[1]))

    def test_sort_by_tightens_zone_maps_and_handles_table_source(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(123)
        n = 400
        vals = rng.permutation(n).tolist()
        cats = [["east", "west", "north", "south"][v % 4] for v in vals]

        unsorted_table = pa.table(
            {
                "val": pa.array(vals, type=pa.int64()),
                "cat": pa.array(cats, type=pa.string()),
            }
        )

        unsorted_path = tmp_path / "unsorted.vql"
        sorted_path = tmp_path / "sorted.vql"

        unsorted_rgs = VqlWriter.write(unsorted_table, unsorted_path, row_group_size=100)
        sorted_rgs = VqlWriter.write(
            MemoryTable.from_arrow(unsorted_table, row_group_size=100),
            sorted_path,
            row_group_size=100,
            sort_by="VAL",  # case-insensitive sort_by!
        )

        # Unsorted row groups have overlapping ranges
        assert unsorted_rgs[0].zone_maps["val"].max_val > unsorted_rgs[1].zone_maps["val"].min_val

        # Sorted row groups have strictly disjoint, tight ranges: [0..99], [100..199], [200..299], [300..399]
        assert len(sorted_rgs) == 4
        for idx, rg in enumerate(sorted_rgs):
            assert rg.zone_maps["val"].min_val == idx * 100
            assert rg.zone_maps["val"].max_val == idx * 100 + 99

        # Sorted column also compresses with DELTA_INT
        vt_sorted = VqlTable(sorted_path)
        for rg_id in range(4):
            assert vt_sorted.column_encoding(rg_id, "val") is EncodingType.DELTA_INT
        assert vt_sorted.to_arrow().column("val").to_pylist() == list(range(n))

        # Test sort_by on a dictionary-encoded Arrow column
        dict_tbl = pa.table(
            {
                "k": pa.array(["c", "a", "b", None, "a"]).dictionary_encode(),
                "v": [1, 2, 3, 4, 5],
            }
        )
        dict_sorted_path = tmp_path / "dict_sorted.vql"
        VqlWriter.write(dict_tbl, dict_sorted_path, row_group_size=2, sort_by="k")
        vt_dict = VqlTable(dict_sorted_path)
        assert vt_dict.to_arrow().column("k").to_pylist() == ["a", "a", "b", "c", None]

    def test_vql_writer_from_parquet_and_csv_sources(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "src.csv"
        csv_path.write_text("id,name,score\n3,charlie,9.5\n1,alice,8.0\n2,bob,7.5\n", encoding="utf-8")
        ct = CsvTable(csv_path)

        vql_path = tmp_path / "from_csv.vql"
        VqlWriter.write(ct, vql_path, sort_by="id")
        vt = VqlTable(vql_path)
        assert _collect_dicts(vt) == [
            {"id": 1, "name": "alice", "score": 8.0},
            {"id": 2, "name": "bob", "score": 7.5},
            {"id": 3, "name": "charlie", "score": 9.5},
        ]

    def test_concurrent_morsel_reads_vql_and_parquet(self, tmp_path: Path) -> None:
        """Multiple threads scanning different row groups concurrently must be thread-safe."""
        n = 800
        tbl = pa.table(
            {
                "id": list(range(n)),
                "tag": [["t0", "t1", "t2", "t3"][i % 4] for i in range(n)],
            }
        )
        vql_path = tmp_path / "parallel.vql"
        pq_path = tmp_path / "parallel.parquet"
        VqlWriter.write(tbl, vql_path, row_group_size=100)
        pq.write_table(tbl, pq_path, row_group_size=100)

        for source in (VqlTable(vql_path), ParquetTable(pq_path)):
            def read_rg(rg_id: int, src: TableSource = source) -> list[int]:
                out: list[int] = []
                for chunk in src.iter_chunks(columns=["id"], row_group_ids=[rg_id], chunk_size=33):
                    out.extend(chunk.get_column("id").to_pylist())
                return out

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(read_rg, range(8)))
            for rg_id, ids in enumerate(results):
                assert ids == list(range(rg_id * 100, (rg_id + 1) * 100))

    def test_compute_zone_map_dict_encoded_vector(self) -> None:
        vec = ColumnVector(
            dtype=DataType.STRING,
            data=np.array([2, 0, 1, 2], dtype=np.int32),
            null_mask=np.array([False, True, False, False], dtype=np.bool_),
            dictionary=np.array(["aaa", "mmm", "zzz"], dtype=object),
        )
        # Note: index 0 ("aaa") is only at a NULL row, so min_val must be "mmm", NOT "aaa"!
        zm = compute_zone_map(vec)
        assert zm.min_val == "mmm"
        assert zm.max_val == "zzz"
        assert zm.null_count == 1
        assert zm.row_count == 4
