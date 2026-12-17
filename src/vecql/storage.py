"""Columnar storage backends, zone maps, and the native .vql binary columnar format."""

from __future__ import annotations

import datetime
import json
import math
import struct
import threading
import zlib
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

from vecql.types import (
    DEFAULT_CHUNK_SIZE,
    ColumnSchema,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    PlanError,
    RowGroupMeta,
    TableSchema,
    ZoneMap,
)

MAGIC = b"VQL1"
_VQL_FORMAT_VERSION = 1
_TRAILER_STRUCT = struct.Struct("<QI4s")
_EPOCH_DATETIME = datetime.datetime(1970, 1, 1)
_EPOCH_DATE = datetime.date(1970, 1, 1)

__all__ = [
    "MAGIC",
    "EncodingType",
    "TableSource",
    "MemoryTable",
    "ParquetTable",
    "CsvTable",
    "VqlWriter",
    "VqlTable",
    "compute_zone_map",
]


class EncodingType(str, Enum):
    """Columnar block encodings supported by the native .vql format."""

    PLAIN = "PLAIN"
    DICTIONARY = "DICTIONARY"
    RLE = "RLE"
    DELTA_INT = "DELTA_INT"


def _normalize_timestamp_value(value: Any) -> int:
    """Convert a Python datetime, date, or integer to int64 microseconds since Unix epoch."""
    if isinstance(value, datetime.datetime):
        dt = value
        if dt.tzinfo is not None:
            dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        delta = dt - _EPOCH_DATETIME
        return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    if isinstance(value, datetime.date):
        return (value - _EPOCH_DATE).days * 86_400 * 1_000_000
    return int(value)


def _normalize_stat_value(value: Any, dtype: DataType) -> Any:
    """Normalize a zone-map statistic bound to the canonical Python type for `dtype`."""
    if value is None:
        return None
    if dtype is DataType.INT64:
        return int(value)
    if dtype is DataType.TIMESTAMP:
        return _normalize_timestamp_value(value)
    if dtype is DataType.FLOAT64:
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if dtype is DataType.BOOL:
        return bool(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def compute_zone_map(vec: ColumnVector) -> ZoneMap:
    """Compute min/max/null_count zone-map statistics for a ColumnVector."""
    row_count = len(vec)
    if row_count == 0:
        return ZoneMap(min_val=None, max_val=None, null_count=0, row_count=0)

    if vec.null_mask is not None:
        null_count = int(np.count_nonzero(vec.null_mask))
        if null_count >= row_count:
            return ZoneMap(min_val=None, max_val=None, null_count=null_count, row_count=row_count)
        non_null = ~vec.null_mask
    else:
        null_count = 0
        non_null = None

    dtype = vec.dtype
    if dtype in (DataType.INT64, DataType.TIMESTAMP):
        valid = vec.data[non_null] if non_null is not None else vec.data
        return ZoneMap(
            min_val=int(np.min(valid)),
            max_val=int(np.max(valid)),
            null_count=null_count,
            row_count=row_count,
        )

    if dtype is DataType.FLOAT64:
        valid = vec.data[non_null] if non_null is not None else vec.data
        if bool(np.any(~np.isfinite(valid))):
            return ZoneMap(min_val=None, max_val=None, null_count=null_count, row_count=row_count)
        return ZoneMap(
            min_val=float(np.min(valid)),
            max_val=float(np.max(valid)),
            null_count=null_count,
            row_count=row_count,
        )

    if dtype is DataType.BOOL:
        valid = vec.data[non_null] if non_null is not None else vec.data
        return ZoneMap(
            min_val=bool(np.min(valid)),
            max_val=bool(np.max(valid)),
            null_count=null_count,
            row_count=row_count,
        )

    # STRING
    if vec.dictionary is not None:
        if len(vec.dictionary) == 0:
            return ZoneMap(min_val=None, max_val=None, null_count=null_count, row_count=row_count)
        codes = vec.data[non_null] if non_null is not None else vec.data
        used_codes = np.unique(codes)
        used_vals = vec.dictionary[used_codes].tolist()
        return ZoneMap(
            min_val=min(used_vals),
            max_val=max(used_vals),
            null_count=null_count,
            row_count=row_count,
        )

    valid_list = (vec.data[non_null] if non_null is not None else vec.data).tolist()
    return ZoneMap(
        min_val=min(valid_list),
        max_val=max(valid_list),
        null_count=null_count,
        row_count=row_count,
    )


class TableSource(ABC):
    """Abstract base class for columnar table storage backends."""

    @property
    @abstractmethod
    def schema(self) -> TableSchema:
        """Schema of the table."""

    @property
    @abstractmethod
    def num_rows(self) -> int:
        """Total number of rows across all row groups."""

    @property
    @abstractmethod
    def row_groups(self) -> list[RowGroupMeta]:
        """Metadata and zone maps for each row group."""

    @abstractmethod
    def iter_chunks(
        self,
        columns: list[str] | None = None,
        row_group_ids: list[int] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Iterator[DataChunk]:
        """Yield DataChunks for the requested columns and row groups."""

    def _resolve_columns(self, columns: list[str] | None) -> list[str]:
        """Resolve requested columns case-insensitively while preserving requested order.

        When `columns == []` (e.g., COUNT(*) with no column references), returns the first
        schema column so yielded chunks have an accurate `chunk.num_rows`.
        """
        if columns is None:
            return list(self.schema.names)
        if len(columns) == 0:
            return list(self.schema.names[:1])
        seen: set[str] = set()
        resolved: list[str] = []
        for col in columns:
            canonical = self.schema.resolve_name(col)
            if canonical not in seen:
                seen.add(canonical)
                resolved.append(canonical)
        return resolved

    def _resolve_row_group_ids(self, row_group_ids: list[int] | None) -> list[int]:
        """Validate and normalize requested row group IDs."""
        total = len(self.row_groups)
        if row_group_ids is None:
            return list(range(total))
        validated: list[int] = []
        for rg_id in row_group_ids:
            if rg_id < 0 or rg_id >= total:
                raise ExecutionError(
                    f"Row group id {rg_id} out of range [0, {total})"
                )
            validated.append(rg_id)
        return validated

    def to_arrow(self) -> pa.Table:
        """Materialize the entire table as a PyArrow Table."""
        pa_schema = pa.schema(
            [pa.field(c.name, c.dtype.to_arrow(), nullable=c.nullable) for c in self.schema.columns]
        )
        chunks = list(self.iter_chunks())
        if not chunks:
            empty_arrays = [pa.array([], type=f.type) for f in pa_schema]
            return pa.Table.from_arrays(empty_arrays, schema=pa_schema)
        combined = DataChunk.concat(chunks, schema=self.schema)
        arrays = [combined.columns[c.name].to_arrow() for c in self.schema.columns]
        return pa.Table.from_arrays(arrays, schema=pa_schema)


class MemoryTable(TableSource):
    """In-memory columnar table partitioned into row groups with per-column zone maps."""

    def __init__(self, schema: TableSchema, chunks: list[DataChunk]) -> None:
        self._schema = schema
        self._rg_chunks: list[DataChunk] = []
        self._row_groups: list[RowGroupMeta] = []
        total_rows = 0

        for chunk in chunks:
            mat = chunk.materialize()
            n = mat.num_rows
            if n == 0:
                continue
            cols: dict[str, ColumnVector] = {}
            zms: dict[str, ZoneMap] = {}
            for col_schema in schema.columns:
                vec = mat.get_column(col_schema.name)
                cols[col_schema.name] = vec
                zms[col_schema.name] = compute_zone_map(vec)
            rg_id = len(self._rg_chunks)
            self._rg_chunks.append(DataChunk(columns=cols, column_names=list(schema.names)))
            self._row_groups.append(
                RowGroupMeta(row_group_id=rg_id, row_count=n, zone_maps=zms)
            )
            total_rows += n

        self._num_rows = total_rows

    @property
    def schema(self) -> TableSchema:
        return self._schema

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def row_groups(self) -> list[RowGroupMeta]:
        return list(self._row_groups)

    def iter_chunks(
        self,
        columns: list[str] | None = None,
        row_group_ids: list[int] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Iterator[DataChunk]:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        resolved_cols = self._resolve_columns(columns)
        rg_ids = self._resolve_row_group_ids(row_group_ids)
        if not resolved_cols or not rg_ids:
            return

        for rg_id in rg_ids:
            rg_chunk = self._rg_chunks[rg_id]
            n = rg_chunk.num_rows
            for offset in range(0, n, chunk_size):
                length = min(chunk_size, n - offset)
                cols = {
                    name: rg_chunk.columns[name].slice(offset, length)
                    for name in resolved_cols
                }
                yield DataChunk(columns=cols, column_names=list(resolved_cols))

    @classmethod
    def from_arrow(cls, table: pa.Table, row_group_size: int = 65536) -> MemoryTable:
        if row_group_size <= 0:
            raise ValueError(f"row_group_size must be positive, got {row_group_size}")
        schema = TableSchema.from_arrow(table.schema)
        if table.num_rows == 0:
            return cls(schema, [])

        rg_chunks: list[DataChunk] = []
        for offset in range(0, table.num_rows, row_group_size):
            sub = table.slice(offset, min(row_group_size, table.num_rows - offset))
            cols = {
                col.name: ColumnVector.from_arrow(sub.column(i), dtype=col.dtype)
                for i, col in enumerate(schema.columns)
            }
            rg_chunks.append(DataChunk(columns=cols, column_names=list(schema.names)))
        return cls(schema, rg_chunks)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, list[Any]],
        schema: TableSchema | None = None,
        row_group_size: int = 65536,
    ) -> MemoryTable:
        if row_group_size <= 0:
            raise ValueError(f"row_group_size must be positive, got {row_group_size}")
        if not data:
            return cls(schema or TableSchema(()), [])

        lengths = {len(v) for v in data.values()}
        if len(lengths) > 1:
            raise ValueError(f"All columns must have the same length, got lengths {sorted(lengths)}")
        n = next(iter(lengths))

        if schema is None:
            pa_table = pa.table(data)
            return cls.from_arrow(pa_table, row_group_size=row_group_size)

        if n == 0:
            return cls(schema, [])

        lower_data = {k.lower(): v for k, v in data.items()}
        full_cols: dict[str, ColumnVector] = {}
        for col in schema.columns:
            raw_vals = data.get(col.name)
            if raw_vals is None:
                raw_vals = lower_data.get(col.name.lower())
            if raw_vals is None:
                raise PlanError(f"Missing column '{col.name}' in input dictionary")
            if col.dtype is DataType.TIMESTAMP:
                raw_vals = [
                    None if v is None else _normalize_timestamp_value(v) for v in raw_vals
                ]
            full_cols[col.name] = ColumnVector.from_pylist(raw_vals, col.dtype)

        rg_chunks: list[DataChunk] = []
        for offset in range(0, n, row_group_size):
            length = min(row_group_size, n - offset)
            cols = {
                col.name: full_cols[col.name].slice(offset, length)
                for col in schema.columns
            }
            rg_chunks.append(DataChunk(columns=cols, column_names=list(schema.names)))
        return cls(schema, rg_chunks)

    @classmethod
    def from_chunks(cls, chunks: list[DataChunk], schema: TableSchema) -> MemoryTable:
        return cls(schema, chunks)


class ParquetTable(TableSource):
    """Parquet-backed TableSource with real row-group statistics, projection, and pruning."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._local = threading.local()
        pf = self._get_parquet_file()
        self._schema = TableSchema.from_arrow(pf.schema_arrow)
        self._num_rows = int(pf.metadata.num_rows)
        self._row_groups = self._extract_row_groups(pf)

    def _get_parquet_file(self) -> pq.ParquetFile:
        pf: pq.ParquetFile | None = getattr(self._local, "pf", None)
        if pf is None:
            pf = pq.ParquetFile(self._path)
            self._local.pf = pf
        return pf

    def _extract_row_groups(self, pf: pq.ParquetFile) -> list[RowGroupMeta]:
        meta = pf.metadata
        row_groups: list[RowGroupMeta] = []
        for rg_idx in range(meta.num_row_groups):
            rg_meta = meta.row_group(rg_idx)
            row_count = int(rg_meta.num_rows)
            col_meta_map = {
                rg_meta.column(j).path_in_schema: rg_meta.column(j)
                for j in range(rg_meta.num_columns)
            }
            zone_maps: dict[str, ZoneMap] = {}
            byte_offset = 0
            if rg_meta.num_columns > 0:
                first_col = rg_meta.column(0)
                byte_offset = int(first_col.data_page_offset or first_col.file_offset or 0)

            for col_schema in self._schema.columns:
                cmeta = col_meta_map.get(col_schema.name)
                if cmeta is None or cmeta.statistics is None:
                    zone_maps[col_schema.name] = ZoneMap(
                        min_val=None,
                        max_val=None,
                        null_count=0,
                        row_count=row_count,
                    )
                    continue

                stats = cmeta.statistics
                null_count = int(stats.null_count) if stats.has_null_count else 0
                if stats.has_min_max and stats.min is not None and stats.max is not None:
                    min_val = _normalize_stat_value(stats.min, col_schema.dtype)
                    max_val = _normalize_stat_value(stats.max, col_schema.dtype)
                    if min_val is None or max_val is None:
                        min_val = None
                        max_val = None
                else:
                    min_val = None
                    max_val = None

                zone_maps[col_schema.name] = ZoneMap(
                    min_val=min_val,
                    max_val=max_val,
                    null_count=null_count,
                    row_count=row_count,
                )

            row_groups.append(
                RowGroupMeta(
                    row_group_id=rg_idx,
                    row_count=row_count,
                    zone_maps=zone_maps,
                    byte_offset=byte_offset,
                    byte_length=int(rg_meta.total_byte_size),
                )
            )
        return row_groups

    @property
    def path(self) -> Path:
        return self._path

    @property
    def schema(self) -> TableSchema:
        return self._schema

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def row_groups(self) -> list[RowGroupMeta]:
        return list(self._row_groups)

    def iter_chunks(
        self,
        columns: list[str] | None = None,
        row_group_ids: list[int] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Iterator[DataChunk]:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        resolved_cols = self._resolve_columns(columns)
        rg_ids = self._resolve_row_group_ids(row_group_ids)
        if not resolved_cols or not rg_ids:
            return

        pf = self._get_parquet_file()
        dtype_map = {c.name: c.dtype for c in self._schema.columns}

        for rg_id in rg_ids:
            table = pf.read_row_group(rg_id, columns=resolved_cols)
            n = table.num_rows
            if n == 0:
                continue
            rg_vecs = {
                name: ColumnVector.from_arrow(table.column(name), dtype=dtype_map[name])
                for name in resolved_cols
            }
            for offset in range(0, n, chunk_size):
                length = min(chunk_size, n - offset)
                cols = {name: rg_vecs[name].slice(offset, length) for name in resolved_cols}
                yield DataChunk(columns=cols, column_names=list(resolved_cols))


class CsvTable(TableSource):
    """CSV-backed TableSource loaded via pyarrow.csv into an in-memory MemoryTable with zone maps."""

    def __init__(self, path: str | Path, row_group_size: int = 65536) -> None:
        self._path = Path(path)
        table = pa_csv.read_csv(self._path)
        self._mem = MemoryTable.from_arrow(table, row_group_size=row_group_size)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def schema(self) -> TableSchema:
        return self._mem.schema

    @property
    def num_rows(self) -> int:
        return self._mem.num_rows

    @property
    def row_groups(self) -> list[RowGroupMeta]:
        return self._mem.row_groups

    def iter_chunks(
        self,
        columns: list[str] | None = None,
        row_group_ids: list[int] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Iterator[DataChunk]:
        return self._mem.iter_chunks(
            columns=columns,
            row_group_ids=row_group_ids,
            chunk_size=chunk_size,
        )


# ---------------------------------------------------------------------------
# Native .vql encoding / decoding helpers
# ---------------------------------------------------------------------------


def _forward_fill_nulls(data: np.ndarray, null_mask: np.ndarray | None) -> np.ndarray:
    """Replace null positions with adjacent non-null values to keep runs/deltas smooth."""
    if null_mask is None or len(data) == 0:
        return data
    if bool(np.all(null_mask)):
        return data
    valid_idx = np.flatnonzero(~null_mask)
    first_valid = int(valid_idx[0])
    idx = np.where(~null_mask, np.arange(len(data), dtype=np.intp), 0)
    np.maximum.accumulate(idx, out=idx)
    idx[:first_valid] = first_valid
    return data[idx]


def _encode_strings_buffer(strings: list[str]) -> bytes:
    """Encode a list of Python strings as [u32 lengths][concatenated UTF-8 bytes]."""
    encoded = [s.encode("utf-8") for s in strings]
    lengths = np.fromiter((len(b) for b in encoded), dtype="<u4", count=len(encoded))
    return lengths.tobytes() + b"".join(encoded)


def _decode_strings_buffer(
    buf: memoryview, count: int, offset: int = 0
) -> tuple[list[str], int]:
    """Decode `count` strings starting at `offset`; returns (strings, new_offset)."""
    lengths_bytes = count * 4
    if offset + lengths_bytes > len(buf):
        raise ExecutionError("Corrupted .vql string payload: truncated length table")
    lengths = np.frombuffer(buf, dtype="<u4", count=count, offset=offset)
    pos = offset + lengths_bytes
    total_str_bytes = int(lengths.sum())
    if pos + total_str_bytes > len(buf):
        raise ExecutionError("Corrupted .vql string payload: truncated UTF-8 data")
    raw_bytes = bytes(buf[pos : pos + total_str_bytes])
    strings: list[str] = []
    cursor = 0
    try:
        for length in lengths.tolist():
            end = cursor + length
            strings.append(raw_bytes[cursor:end].decode("utf-8"))
            cursor = end
    except UnicodeDecodeError as exc:
        raise ExecutionError(f"Corrupted .vql UTF-8 string data: {exc}") from exc
    return strings, pos + total_str_bytes


def _try_encode_dictionary_string(vec: ColumnVector) -> bytes | None:
    """Encode a STRING ColumnVector with DICTIONARY if distinct_ratio < 0.5."""
    n = len(vec)
    if n < 2:
        return None
    if vec.null_mask is not None and bool(np.all(vec.null_mask)):
        return None

    if vec.dictionary is not None:
        if len(vec.dictionary) == 0:
            return None
        non_null_codes = vec.data[~vec.null_mask] if vec.null_mask is not None else vec.data
        used_codes = np.unique(non_null_codes)
        if 2 * len(used_codes) >= n:
            return None
        dict_strings = [str(s) for s in vec.dictionary[used_codes].tolist()]
        safe_codes = np.where(vec.null_mask, used_codes[0], vec.data) if vec.null_mask is not None else vec.data
        codes = np.searchsorted(used_codes, safe_codes).astype("<u4", copy=False)
        if vec.null_mask is not None:
            codes = codes.copy()
            codes[vec.null_mask] = 0
    else:
        str_to_code: dict[str, int] = {}
        dict_strings = []
        codes = np.empty(n, dtype="<u4")
        raw_vals = vec.data.tolist()
        if vec.null_mask is not None:
            for i, (val, is_n) in enumerate(zip(raw_vals, vec.null_mask.tolist())):
                if is_n:
                    codes[i] = 0
                    continue
                code = str_to_code.get(val)
                if code is None:
                    code = len(dict_strings)
                    if 2 * (code + 1) >= n:
                        return None
                    str_to_code[val] = code
                    dict_strings.append(val)
                codes[i] = code
        else:
            for i, val in enumerate(raw_vals):
                code = str_to_code.get(val)
                if code is None:
                    code = len(dict_strings)
                    if 2 * (code + 1) >= n:
                        return None
                    str_to_code[val] = code
                    dict_strings.append(val)
                codes[i] = code

    if not dict_strings or 2 * len(dict_strings) >= n:
        return None

    header = struct.pack("<I", len(dict_strings))
    dict_bytes = _encode_strings_buffer(dict_strings)
    return header + dict_bytes + codes.tobytes()


def _try_encode_rle_fixed(vals: np.ndarray, dtype: DataType) -> bytes | None:
    """Encode a fixed-width numpy array with RLE if run_count < 0.4 * n."""
    n = len(vals)
    if n < 2:
        return None
    cmp = vals.view(np.uint64) if dtype is DataType.FLOAT64 else vals
    change = np.empty(n, dtype=np.bool_)
    change[0] = True
    change[1:] = cmp[1:] != cmp[:-1]
    run_starts = np.flatnonzero(change)
    num_runs = int(len(run_starts))
    if num_runs >= 0.4 * n:
        return None

    run_lengths = np.diff(np.append(run_starts, n)).astype("<u4")
    run_values = vals[run_starts]
    if dtype in (DataType.INT64, DataType.TIMESTAMP):
        val_bytes = run_values.astype("<i8", copy=False).tobytes()
    elif dtype is DataType.FLOAT64:
        val_bytes = run_values.astype("<f8", copy=False).tobytes()
    elif dtype is DataType.BOOL:
        val_bytes = run_values.astype(np.uint8, copy=False).tobytes()
    else:
        raise ExecutionError(f"Unsupported fixed RLE dtype: {dtype}")

    return struct.pack("<I", num_runs) + run_lengths.tobytes() + val_bytes


def _try_encode_delta_int(vals: np.ndarray) -> bytes | None:
    """Encode an int64 array with DELTA_INT if monotonic or delta range is small."""
    n = len(vals)
    if n < 2:
        return None
    i64 = vals.astype(np.int64, copy=False)
    a = i64[1:].view(np.uint64)
    b = i64[:-1].view(np.uint64)
    diff_u = np.subtract(a, b)
    # Signed 64-bit subtraction overflow check
    if bool(np.any(((a ^ b) & (a ^ diff_u)) >> np.uint64(63))):
        return None
    deltas = diff_u.view(np.int64)

    is_monotonic = bool(np.all(deltas >= 0)) or bool(np.all(deltas <= 0))
    if not is_monotonic:
        d_min = int(deltas.min())
        d_max = int(deltas.max())
        delta_range = d_max - d_min
        max_abs_delta = max(abs(d_min), abs(d_max))
        val_range = int(i64.max()) - int(i64.min())
        small_delta = delta_range <= 65535 and (
            max_abs_delta <= 4096 or (val_range > 0 and delta_range < val_range // 2)
        )
        if not small_delta:
            return None

    out = np.empty(n, dtype="<i8")
    out[0] = i64[0]
    out[1:] = deltas
    return out.tobytes()


def _encode_plain(vec: ColumnVector) -> bytes:
    """Encode a ColumnVector with PLAIN raw typed bytes."""
    n = len(vec)
    if n == 0:
        return b""
    dtype = vec.dtype
    if dtype in (DataType.INT64, DataType.TIMESTAMP):
        return vec.data.astype("<i8", copy=False).tobytes()
    if dtype is DataType.FLOAT64:
        return vec.data.astype("<f8", copy=False).tobytes()
    if dtype is DataType.BOOL:
        return vec.data.astype(np.uint8, copy=False).tobytes()
    flat = vec.decode()
    return _encode_strings_buffer([str(s) for s in flat.data.tolist()])


def _encode_column_block(vec: ColumnVector) -> tuple[EncodingType, bytes]:
    """Select the best encoding and build the binary block (null bitmap + zlib payload)."""
    dtype = vec.dtype
    n = len(vec)

    encoding: EncodingType
    raw_payload: bytes

    if n < 2:
        encoding = EncodingType.PLAIN
        raw_payload = _encode_plain(vec)
    elif dtype is DataType.STRING:
        dict_payload = _try_encode_dictionary_string(vec)
        if dict_payload is not None:
            encoding = EncodingType.DICTIONARY
            raw_payload = dict_payload
        else:
            encoding = EncodingType.PLAIN
            raw_payload = _encode_plain(vec)
    else:
        filled = _forward_fill_nulls(vec.data, vec.null_mask)
        rle_payload = _try_encode_rle_fixed(filled, dtype)
        if rle_payload is not None:
            encoding = EncodingType.RLE
            raw_payload = rle_payload
        elif dtype in (DataType.INT64, DataType.TIMESTAMP):
            delta_payload = _try_encode_delta_int(filled)
            if delta_payload is not None:
                encoding = EncodingType.DELTA_INT
                raw_payload = delta_payload
            else:
                encoding = EncodingType.PLAIN
                raw_payload = _encode_plain(vec)
        else:
            encoding = EncodingType.PLAIN
            raw_payload = _encode_plain(vec)

    compressed_payload = zlib.compress(raw_payload, level=3)
    if vec.null_mask is not None and bool(np.any(vec.null_mask)):
        packed_nulls = np.packbits(vec.null_mask).tobytes()
        block_bytes = (
            struct.pack("<BI", 1, len(packed_nulls))
            + packed_nulls
            + struct.pack("<I", len(compressed_payload))
            + compressed_payload
        )
    else:
        block_bytes = (
            struct.pack("<BI", 0, len(compressed_payload))
            + compressed_payload
        )
    return encoding, block_bytes


def _decode_column_block(
    block_bytes: bytes,
    dtype: DataType,
    encoding: EncodingType,
    row_count: int,
) -> ColumnVector:
    """Decode a verified binary column block into a ColumnVector."""
    view = memoryview(block_bytes)
    if len(view) < 5:
        raise ExecutionError("Corrupted .vql column block: header truncated")

    has_nulls = view[0]
    pos = 1
    null_mask: np.ndarray | None = None
    if has_nulls == 1:
        if pos + 4 > len(view):
            raise ExecutionError("Corrupted .vql column block: truncated null bitmap length")
        (bitmap_len,) = struct.unpack_from("<I", view, pos)
        pos += 4
        if pos + bitmap_len > len(view):
            raise ExecutionError("Corrupted .vql column block: truncated null bitmap")
        packed = np.frombuffer(view[pos : pos + bitmap_len], dtype=np.uint8)
        unpacked = np.unpackbits(packed)
        if len(unpacked) < row_count:
            raise ExecutionError("Corrupted .vql column block: null bitmap too short")
        null_mask = unpacked[:row_count].astype(np.bool_, copy=True)
        pos += bitmap_len
    elif has_nulls != 0:
        raise ExecutionError(f"Corrupted .vql column block: invalid null flag {has_nulls}")

    if pos + 4 > len(view):
        raise ExecutionError("Corrupted .vql column block: truncated payload length")
    (payload_len,) = struct.unpack_from("<I", view, pos)
    pos += 4
    if pos + payload_len != len(view):
        raise ExecutionError("Corrupted .vql column block: payload length mismatch")

    try:
        raw = zlib.decompress(view[pos : pos + payload_len])
    except zlib.error as exc:
        raise ExecutionError(f"Corrupted .vql column payload (zlib): {exc}") from exc

    raw_view = memoryview(raw)

    if encoding is EncodingType.PLAIN:
        return _decode_plain(raw_view, dtype, row_count, null_mask)
    if encoding is EncodingType.DICTIONARY:
        return _decode_dictionary(raw_view, dtype, row_count, null_mask)
    if encoding is EncodingType.DELTA_INT:
        return _decode_delta_int(raw_view, dtype, row_count, null_mask)
    if encoding is EncodingType.RLE:
        return _decode_rle(raw_view, dtype, row_count, null_mask)
    raise ExecutionError(f"Unknown encoding type: {encoding}")


def _decode_plain(
    raw: memoryview, dtype: DataType, row_count: int, null_mask: np.ndarray | None
) -> ColumnVector:
    if row_count == 0:
        return ColumnVector(dtype=dtype, data=np.empty(0, dtype=dtype.numpy_dtype))
    if dtype in (DataType.INT64, DataType.TIMESTAMP):
        if len(raw) != row_count * 8:
            raise ExecutionError("Corrupted .vql PLAIN int64 payload length")
        data = np.frombuffer(raw, dtype="<i8").astype(np.int64, copy=True)
        return ColumnVector(dtype=dtype, data=data, null_mask=null_mask)
    if dtype is DataType.FLOAT64:
        if len(raw) != row_count * 8:
            raise ExecutionError("Corrupted .vql PLAIN float64 payload length")
        data = np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True)
        return ColumnVector(dtype=dtype, data=data, null_mask=null_mask)
    if dtype is DataType.BOOL:
        if len(raw) != row_count:
            raise ExecutionError("Corrupted .vql PLAIN bool payload length")
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.bool_, copy=True)
        return ColumnVector(dtype=dtype, data=data, null_mask=null_mask)
    strings, end_pos = _decode_strings_buffer(raw, row_count, offset=0)
    if end_pos != len(raw):
        raise ExecutionError("Corrupted .vql PLAIN string payload: trailing bytes")
    arr = np.empty(row_count, dtype=object)
    arr[:] = strings
    return ColumnVector(dtype=DataType.STRING, data=arr, null_mask=null_mask)


def _decode_dictionary(
    raw: memoryview, dtype: DataType, row_count: int, null_mask: np.ndarray | None
) -> ColumnVector:
    if dtype is not DataType.STRING:
        raise ExecutionError(f"DICTIONARY encoding is only supported for STRING, got {dtype}")
    if len(raw) < 4:
        raise ExecutionError("Corrupted .vql DICTIONARY payload: truncated header")
    (dict_len,) = struct.unpack_from("<I", raw, 0)
    dict_strings, codes_offset = _decode_strings_buffer(raw, dict_len, offset=4)
    expected_codes_bytes = row_count * 4
    if codes_offset + expected_codes_bytes != len(raw):
        raise ExecutionError("Corrupted .vql DICTIONARY payload: codes length mismatch")
    raw_codes = np.frombuffer(raw, dtype="<u4", count=row_count, offset=codes_offset)
    code_dtype = np.int32 if dict_len <= 0x7FFFFFFF else np.int64
    codes = raw_codes.astype(code_dtype, copy=True)
    dict_arr = np.empty(dict_len, dtype=object)
    if dict_len > 0:
        dict_arr[:] = dict_strings
    return ColumnVector(
        dtype=DataType.STRING,
        data=codes,
        null_mask=null_mask,
        dictionary=dict_arr,
    )


def _decode_delta_int(
    raw: memoryview, dtype: DataType, row_count: int, null_mask: np.ndarray | None
) -> ColumnVector:
    if dtype not in (DataType.INT64, DataType.TIMESTAMP):
        raise ExecutionError(f"DELTA_INT encoding is only supported for INT64/TIMESTAMP, got {dtype}")
    if row_count == 0:
        return ColumnVector(dtype=dtype, data=np.empty(0, dtype=np.int64))
    if len(raw) != row_count * 8:
        raise ExecutionError("Corrupted .vql DELTA_INT payload length")
    data = np.frombuffer(raw, dtype="<i8").astype(np.int64, copy=True)
    if row_count > 1:
        np.cumsum(data, out=data)
    return ColumnVector(dtype=dtype, data=data, null_mask=null_mask)


def _decode_rle(
    raw: memoryview, dtype: DataType, row_count: int, null_mask: np.ndarray | None
) -> ColumnVector:
    if len(raw) < 4:
        raise ExecutionError("Corrupted .vql RLE payload: truncated header")
    (num_runs,) = struct.unpack_from("<I", raw, 0)
    lengths_end = 4 + num_runs * 4
    if lengths_end > len(raw):
        raise ExecutionError("Corrupted .vql RLE payload: truncated run lengths")
    run_lengths = np.frombuffer(raw, dtype="<u4", count=num_runs, offset=4)
    if int(run_lengths.sum()) != row_count:
        raise ExecutionError(
            f"Corrupted .vql RLE payload: run length sum {int(run_lengths.sum())} != {row_count}"
        )

    vals_buf = raw[lengths_end:]
    if dtype in (DataType.INT64, DataType.TIMESTAMP):
        if len(vals_buf) != num_runs * 8:
            raise ExecutionError("Corrupted .vql RLE int64 values length")
        run_values = np.frombuffer(vals_buf, dtype="<i8").astype(np.int64, copy=False)
    elif dtype is DataType.FLOAT64:
        if len(vals_buf) != num_runs * 8:
            raise ExecutionError("Corrupted .vql RLE float64 values length")
        run_values = np.frombuffer(vals_buf, dtype="<f8").astype(np.float64, copy=False)
    elif dtype is DataType.BOOL:
        if len(vals_buf) != num_runs:
            raise ExecutionError("Corrupted .vql RLE bool values length")
        run_values = np.frombuffer(vals_buf, dtype=np.uint8).astype(np.bool_, copy=False)
    else:
        strings, end_pos = _decode_strings_buffer(vals_buf, num_runs, offset=0)
        if end_pos != len(vals_buf):
            raise ExecutionError("Corrupted .vql RLE string values: trailing bytes")
        run_values = np.empty(num_runs, dtype=object)
        if num_runs > 0:
            run_values[:] = strings

    data = np.repeat(run_values, run_lengths)
    return ColumnVector(dtype=dtype, data=data, null_mask=null_mask)


# ---------------------------------------------------------------------------
# VqlWriter & VqlTable
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _VqlColumnBlockMeta:
    offset: int
    length: int
    encoding: EncodingType
    crc32: int
    zone_map: ZoneMap


@dataclass(frozen=True)
class _VqlRowGroupIndex:
    row_group_id: int
    row_count: int
    byte_offset: int
    byte_length: int
    columns: dict[str, _VqlColumnBlockMeta]


class VqlWriter:
    """Writer for the native .vql binary columnar format."""

    @staticmethod
    def write(
        source: pa.Table | TableSource,
        path: str | Path,
        row_group_size: int = 65536,
        sort_by: str | None = None,
    ) -> list[RowGroupMeta]:
        if row_group_size <= 0:
            raise ValueError(f"row_group_size must be positive, got {row_group_size}")

        if isinstance(source, TableSource):
            table = source.to_arrow()
            schema = source.schema
        elif isinstance(source, pa.Table):
            table = source
            schema = TableSchema.from_arrow(table.schema)
        else:
            raise TypeError(f"Expected pyarrow.Table or TableSource, got {type(source).__name__}")

        if sort_by is not None:
            sort_col = schema.resolve_name(sort_by)
            if table.num_rows > 1:
                field_idx = table.schema.get_field_index(sort_col)
                col_type = table.schema.field(field_idx).type
                if pa.types.is_dictionary(col_type):
                    decoded_col = table.column(field_idx).cast(col_type.value_type)
                    table = table.set_column(field_idx, sort_col, decoded_col)
                table = table.sort_by([(sort_col, "ascending")])

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        row_groups_meta: list[RowGroupMeta] = []
        footer_row_groups: list[dict[str, Any]] = []

        with open(out_path, "wb") as fh:
            fh.write(MAGIC)

            num_rows = table.num_rows
            rg_id = 0
            for offset in range(0, num_rows, row_group_size):
                sub = table.slice(offset, min(row_group_size, num_rows - offset))
                rg_row_count = sub.num_rows
                rg_start = fh.tell()
                rg_zone_maps: dict[str, ZoneMap] = {}
                footer_cols: dict[str, dict[str, Any]] = {}

                for col_schema in schema.columns:
                    vec = ColumnVector.from_arrow(sub.column(col_schema.name), dtype=col_schema.dtype)
                    zm = compute_zone_map(vec)
                    rg_zone_maps[col_schema.name] = zm

                    encoding, block_bytes = _encode_column_block(vec)
                    col_crc = zlib.crc32(block_bytes) & 0xFFFFFFFF
                    col_offset = fh.tell()
                    fh.write(block_bytes)

                    footer_cols[col_schema.name] = {
                        "offset": col_offset,
                        "length": len(block_bytes),
                        "encoding": encoding.value,
                        "crc32": col_crc,
                        "zone_map": {
                            "min_val": zm.min_val,
                            "max_val": zm.max_val,
                            "null_count": zm.null_count,
                            "row_count": zm.row_count,
                        },
                    }

                rg_length = fh.tell() - rg_start
                row_groups_meta.append(
                    RowGroupMeta(
                        row_group_id=rg_id,
                        row_count=rg_row_count,
                        zone_maps=rg_zone_maps,
                        byte_offset=rg_start,
                        byte_length=rg_length,
                    )
                )
                footer_row_groups.append(
                    {
                        "row_group_id": rg_id,
                        "row_count": rg_row_count,
                        "byte_offset": rg_start,
                        "byte_length": rg_length,
                        "columns": footer_cols,
                    }
                )
                rg_id += 1

            footer_obj = {
                "version": _VQL_FORMAT_VERSION,
                "num_rows": num_rows,
                "schema": [
                    {
                        "name": c.name,
                        "dtype": c.dtype.value,
                        "nullable": c.nullable,
                    }
                    for c in schema.columns
                ],
                "row_groups": footer_row_groups,
            }
            footer_bytes = json.dumps(
                footer_obj, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            footer_crc = zlib.crc32(footer_bytes) & 0xFFFFFFFF

            fh.write(footer_bytes)
            fh.write(_TRAILER_STRUCT.pack(len(footer_bytes), footer_crc, MAGIC))

        return row_groups_meta


class VqlTable(TableSource):
    """Reader for native .vql columnar files with CRC32 validation and byte-range projection."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._schema, self._num_rows, self._rg_indices, self._row_groups = self._load_footer()

    def _load_footer(
        self,
    ) -> tuple[TableSchema, int, list[_VqlRowGroupIndex], list[RowGroupMeta]]:
        try:
            with open(self._path, "rb") as fh:
                fh.seek(0, 2)
                file_size = fh.tell()
                min_size = len(MAGIC) + _TRAILER_STRUCT.size
                if file_size < min_size:
                    raise ExecutionError(
                        f"Invalid .vql file '{self._path}': file too short ({file_size} bytes)"
                    )

                fh.seek(0)
                head_magic = fh.read(len(MAGIC))
                if head_magic != MAGIC:
                    raise ExecutionError(
                        f"Invalid .vql file '{self._path}': bad header magic {head_magic!r}"
                    )

                fh.seek(file_size - _TRAILER_STRUCT.size)
                trailer = fh.read(_TRAILER_STRUCT.size)
                footer_len, footer_crc, tail_magic = _TRAILER_STRUCT.unpack(trailer)
                if tail_magic != MAGIC:
                    raise ExecutionError(
                        f"Invalid .vql file '{self._path}': bad trailing magic {tail_magic!r}"
                    )

                max_footer_len = file_size - len(MAGIC) - _TRAILER_STRUCT.size
                if footer_len > max_footer_len:
                    raise ExecutionError(
                        f"Invalid .vql file '{self._path}': footer length {footer_len} exceeds file size"
                    )

                footer_offset = file_size - _TRAILER_STRUCT.size - footer_len
                fh.seek(footer_offset)
                footer_bytes = fh.read(footer_len)
        except OSError as exc:
            raise ExecutionError(f"Failed to read .vql file '{self._path}': {exc}") from exc

        actual_crc = zlib.crc32(footer_bytes) & 0xFFFFFFFF
        if actual_crc != footer_crc:
            raise ExecutionError(
                f"Corrupted .vql footer in '{self._path}': "
                f"CRC32 mismatch (expected {footer_crc:#010x}, got {actual_crc:#010x})"
            )

        try:
            footer = json.loads(footer_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExecutionError(f"Corrupted .vql footer JSON in '{self._path}': {exc}") from exc

        try:
            cols_schema = tuple(
                ColumnSchema(
                    name=str(c["name"]),
                    dtype=DataType(c["dtype"]),
                    nullable=bool(c.get("nullable", True)),
                )
                for c in footer["schema"]
            )
            schema = TableSchema(cols_schema)
            num_rows = int(footer["num_rows"])
            dtype_map = {c.name: c.dtype for c in schema.columns}

            rg_indices: list[_VqlRowGroupIndex] = []
            rg_metas: list[RowGroupMeta] = []
            for rg_entry in footer["row_groups"]:
                rg_id = int(rg_entry["row_group_id"])
                rg_rows = int(rg_entry["row_count"])
                rg_offset = int(rg_entry["byte_offset"])
                rg_len = int(rg_entry["byte_length"])
                col_blocks: dict[str, _VqlColumnBlockMeta] = {}
                zone_maps: dict[str, ZoneMap] = {}
                for col_name, col_entry in rg_entry["columns"].items():
                    dtype = dtype_map[col_name]
                    zm_raw = col_entry["zone_map"]
                    zm = ZoneMap(
                        min_val=_normalize_stat_value(zm_raw["min_val"], dtype),
                        max_val=_normalize_stat_value(zm_raw["max_val"], dtype),
                        null_count=int(zm_raw["null_count"]),
                        row_count=int(zm_raw["row_count"]),
                    )
                    zone_maps[col_name] = zm
                    col_blocks[col_name] = _VqlColumnBlockMeta(
                        offset=int(col_entry["offset"]),
                        length=int(col_entry["length"]),
                        encoding=EncodingType(col_entry["encoding"]),
                        crc32=int(col_entry["crc32"]),
                        zone_map=zm,
                    )

                rg_indices.append(
                    _VqlRowGroupIndex(
                        row_group_id=rg_id,
                        row_count=rg_rows,
                        byte_offset=rg_offset,
                        byte_length=rg_len,
                        columns=col_blocks,
                    )
                )
                rg_metas.append(
                    RowGroupMeta(
                        row_group_id=rg_id,
                        row_count=rg_rows,
                        zone_maps=zone_maps,
                        byte_offset=rg_offset,
                        byte_length=rg_len,
                    )
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise ExecutionError(
                f"Corrupted .vql footer metadata in '{self._path}': {exc}"
            ) from exc

        return schema, num_rows, rg_indices, rg_metas

    @property
    def path(self) -> Path:
        return self._path

    @property
    def schema(self) -> TableSchema:
        return self._schema

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def row_groups(self) -> list[RowGroupMeta]:
        return list(self._row_groups)

    def column_encoding(self, row_group_id: int, column: str) -> EncodingType:
        """Return the EncodingType used for `(row_group_id, column)`."""
        if row_group_id < 0 or row_group_id >= len(self._rg_indices):
            raise ExecutionError(f"Row group id {row_group_id} out of range")
        canonical = self._schema.resolve_name(column)
        return self._rg_indices[row_group_id].columns[canonical].encoding

    def column_byte_range(self, row_group_id: int, column: str) -> tuple[int, int]:
        """Return `(offset, length)` on disk for `(row_group_id, column)`."""
        if row_group_id < 0 or row_group_id >= len(self._rg_indices):
            raise ExecutionError(f"Row group id {row_group_id} out of range")
        canonical = self._schema.resolve_name(column)
        meta = self._rg_indices[row_group_id].columns[canonical]
        return meta.offset, meta.length

    def iter_chunks(
        self,
        columns: list[str] | None = None,
        row_group_ids: list[int] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Iterator[DataChunk]:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        resolved_cols = self._resolve_columns(columns)
        rg_ids = self._resolve_row_group_ids(row_group_ids)
        if not resolved_cols or not rg_ids:
            return

        dtype_map = {c.name: c.dtype for c in self._schema.columns}

        with open(self._path, "rb") as fh:
            for rg_id in rg_ids:
                rg_idx = self._rg_indices[rg_id]
                n = rg_idx.row_count
                if n == 0:
                    continue

                rg_vecs: dict[str, ColumnVector] = {}
                for col_name in resolved_cols:
                    block_meta = rg_idx.columns[col_name]
                    fh.seek(block_meta.offset)
                    block_bytes = fh.read(block_meta.length)
                    if len(block_bytes) != block_meta.length:
                        raise ExecutionError(
                            f"Truncated .vql column block '{col_name}' in row group {rg_id}"
                        )
                    actual_crc = zlib.crc32(block_bytes) & 0xFFFFFFFF
                    if actual_crc != block_meta.crc32:
                        raise ExecutionError(
                            f"Corrupted .vql column '{col_name}' in row group {rg_id}: "
                            f"CRC32 mismatch (expected {block_meta.crc32:#010x}, got {actual_crc:#010x})"
                        )
                    rg_vecs[col_name] = _decode_column_block(
                        block_bytes=block_bytes,
                        dtype=dtype_map[col_name],
                        encoding=block_meta.encoding,
                        row_count=n,
                    )

                for offset in range(0, n, chunk_size):
                    length = min(chunk_size, n - offset)
                    cols = {name: rg_vecs[name].slice(offset, length) for name in resolved_cols}
                    yield DataChunk(columns=cols, column_names=list(resolved_cols))
