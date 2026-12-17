"""Core columnar data structures, schema definitions, zone maps, and profiling types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pyarrow as pa

DEFAULT_CHUNK_SIZE = 4096


class VecQLError(Exception):
    """Base error for vecql."""


class ParseError(VecQLError):
    """SQL lexing or parsing error."""


class PlanError(VecQLError):
    """Logical/physical planning or binding error."""


class ExecutionError(VecQLError):
    """Runtime query execution error."""


class DataType(str, Enum):
    """Supported scalar column types."""

    INT64 = "INT64"
    FLOAT64 = "FLOAT64"
    BOOL = "BOOL"
    STRING = "STRING"
    TIMESTAMP = "TIMESTAMP"  # stored as int64 microseconds since Unix epoch

    @property
    def numpy_dtype(self) -> np.dtype[Any]:
        if self in (DataType.INT64, DataType.TIMESTAMP):
            return np.dtype(np.int64)
        if self is DataType.FLOAT64:
            return np.dtype(np.float64)
        if self is DataType.BOOL:
            return np.dtype(np.bool_)
        return np.dtype(object)

    @property
    def is_numeric(self) -> bool:
        return self in (DataType.INT64, DataType.FLOAT64)

    @classmethod
    def from_arrow(cls, pa_type: pa.DataType) -> DataType:
        if pa.types.is_boolean(pa_type):
            return cls.BOOL
        if pa.types.is_integer(pa_type):
            return cls.INT64
        if pa.types.is_floating(pa_type) or pa.types.is_decimal(pa_type):
            return cls.FLOAT64
        if pa.types.is_timestamp(pa_type) or pa.types.is_date(pa_type):
            return cls.TIMESTAMP
        if pa.types.is_dictionary(pa_type):
            return cls.from_arrow(pa_type.value_type)
        return cls.STRING

    def to_arrow(self) -> pa.DataType:
        if self is DataType.INT64:
            return pa.int64()
        if self is DataType.FLOAT64:
            return pa.float64()
        if self is DataType.BOOL:
            return pa.bool_()
        if self is DataType.TIMESTAMP:
            return pa.timestamp("us")
        return pa.string()


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    dtype: DataType
    nullable: bool = True


@dataclass(frozen=True)
class TableSchema:
    columns: tuple[ColumnSchema, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            object.__setattr__(self, "columns", tuple(self.columns))

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.columns]

    def get(self, name: str) -> ColumnSchema | None:
        lower = name.lower()
        for col in self.columns:
            if col.name.lower() == lower:
                return col
        return None

    def resolve_name(self, name: str) -> str:
        col = self.get(name)
        if col is None:
            raise PlanError(f"Unknown column '{name}'. Available: {self.names}")
        return col.name

    def subset(self, names: list[str]) -> TableSchema:
        return TableSchema(tuple(self.get(n) for n in names if self.get(n) is not None))  # type: ignore[arg-type]

    @classmethod
    def from_arrow(cls, schema: pa.Schema) -> TableSchema:
        return cls(
            tuple(
                ColumnSchema(f.name, DataType.from_arrow(f.type), f.nullable)
                for f in schema
            )
        )


@dataclass
class ColumnVector:
    """Contiguous columnar vector with explicit boolean null mask (`True` means NULL).

    For dictionary-encoded strings, `dictionary` holds unique string values (1D object ndarray)
    and `data` holds integer codes (`int32` / `int64`) into `dictionary`.
    """

    dtype: DataType
    data: np.ndarray
    null_mask: np.ndarray | None = None
    dictionary: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.null_mask is not None:
            if self.null_mask.dtype != np.bool_:
                self.null_mask = self.null_mask.astype(np.bool_, copy=False)
            if not np.any(self.null_mask):
                self.null_mask = None

    def __len__(self) -> int:
        return int(len(self.data))

    @property
    def has_nulls(self) -> bool:
        return self.null_mask is not None and bool(np.any(self.null_mask))

    @property
    def is_dict_encoded(self) -> bool:
        return self.dictionary is not None

    def is_null(self) -> np.ndarray:
        if self.null_mask is None:
            return np.zeros(len(self.data), dtype=np.bool_)
        return self.null_mask

    def non_null_mask(self) -> np.ndarray:
        if self.null_mask is None:
            return np.ones(len(self.data), dtype=np.bool_)
        return ~self.null_mask

    def decode(self) -> ColumnVector:
        """Return a flat (non-dictionary-encoded) vector."""
        if self.dictionary is None:
            return self
        if len(self.data) == 0:
            return ColumnVector(
                dtype=self.dtype,
                data=np.empty(0, dtype=object),
                null_mask=None,
            )
        safe_codes = np.where(self.is_null(), 0, self.data) if self.null_mask is not None else self.data
        if len(self.dictionary) == 0:
            vals = np.full(len(self.data), None, dtype=object)
        else:
            vals = self.dictionary[safe_codes]
        return ColumnVector(dtype=self.dtype, data=vals, null_mask=self.null_mask)

    def take(self, indices: np.ndarray) -> ColumnVector:
        """Gather elements by integer index array."""
        idx = np.asarray(indices, dtype=np.intp)
        new_data = self.data[idx]
        new_null = self.null_mask[idx] if self.null_mask is not None else None
        return ColumnVector(
            dtype=self.dtype,
            data=new_data,
            null_mask=new_null,
            dictionary=self.dictionary,
        )

    def slice(self, offset: int, length: int) -> ColumnVector:
        end = offset + length
        new_data = self.data[offset:end]
        new_null = self.null_mask[offset:end] if self.null_mask is not None else None
        return ColumnVector(
            dtype=self.dtype,
            data=new_data,
            null_mask=new_null,
            dictionary=self.dictionary,
        )

    def to_pylist(self) -> list[Any]:
        vec = self.decode()
        n = len(vec.data)
        if n == 0:
            return []
        raw = vec.data.tolist()
        if vec.null_mask is None:
            return raw
        mask = vec.null_mask.tolist()
        return [None if is_n else v for v, is_n in zip(raw, mask)]

    def to_arrow(self) -> pa.Array:
        vec = self.decode()
        mask = vec.null_mask
        if vec.dtype is DataType.STRING:
            return pa.array(vec.to_pylist(), type=pa.string())
        if vec.dtype is DataType.TIMESTAMP:
            arr = pa.array(vec.data.astype(np.int64, copy=False), mask=mask, type=pa.int64())
            return arr.cast(pa.timestamp("us"))
        return pa.array(vec.data, mask=mask, type=vec.dtype.to_arrow())

    @classmethod
    def from_arrow(cls, arr: pa.Array | pa.ChunkedArray, dtype: DataType | None = None) -> ColumnVector:
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks() if arr.num_chunks > 0 else pa.array([], type=arr.type)
        inferred = dtype or DataType.from_arrow(arr.type)
        n = len(arr)
        if n == 0:
            return cls(dtype=inferred, data=np.empty(0, dtype=inferred.numpy_dtype))

        null_mask: np.ndarray | None = None
        if arr.null_count > 0:
            null_mask = arr.is_null().to_numpy(zero_copy_only=False).astype(np.bool_, copy=False)

        if inferred is DataType.INT64:
            filled = arr.cast(pa.int64()).fill_null(0) if arr.null_count > 0 else arr.cast(pa.int64())
            data = filled.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            return cls(dtype=inferred, data=data, null_mask=null_mask)

        if inferred is DataType.FLOAT64:
            casted = arr.cast(pa.float64())
            filled = casted.fill_null(0.0) if arr.null_count > 0 else casted
            data = filled.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            return cls(dtype=inferred, data=data, null_mask=null_mask)

        if inferred is DataType.BOOL:
            casted = arr.cast(pa.bool_())
            filled = casted.fill_null(False) if arr.null_count > 0 else casted
            data = filled.to_numpy(zero_copy_only=False).astype(np.bool_, copy=False)
            return cls(dtype=inferred, data=data, null_mask=null_mask)

        if inferred is DataType.TIMESTAMP:
            if pa.types.is_date(arr.type):
                ts_arr = arr.cast(pa.timestamp("us"))
            elif pa.types.is_timestamp(arr.type):
                ts_arr = arr.cast(pa.timestamp("us", tz=None)) if arr.type.tz is not None else arr.cast(pa.timestamp("us"))
            else:
                ts_arr = arr.cast(pa.int64())
            int_arr = ts_arr.cast(pa.int64())
            filled = int_arr.fill_null(0) if arr.null_count > 0 else int_arr
            data = filled.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            return cls(dtype=inferred, data=data, null_mask=null_mask)

        # STRING (preserve dictionary encoding when Arrow provides it)
        if pa.types.is_dictionary(arr.type):
            dict_vals = np.array(arr.dictionary.cast(pa.string()).to_pylist(), dtype=object)
            idx_arr = arr.indices.cast(pa.int32())
            codes = (idx_arr.fill_null(0) if arr.null_count > 0 else idx_arr).to_numpy(
                zero_copy_only=False
            ).astype(np.int32, copy=False)
            return cls(dtype=DataType.STRING, data=codes, null_mask=null_mask, dictionary=dict_vals)

        str_arr = arr.cast(pa.string())
        py_vals = str_arr.to_pylist()
        data = np.array(["" if v is None else v for v in py_vals], dtype=object)
        return cls(dtype=DataType.STRING, data=data, null_mask=null_mask)

    @classmethod
    def from_pylist(cls, values: list[Any], dtype: DataType) -> ColumnVector:
        n = len(values)
        if n == 0:
            return cls(dtype=dtype, data=np.empty(0, dtype=dtype.numpy_dtype))
        mask = np.array([v is None for v in values], dtype=np.bool_)
        has_n = bool(np.any(mask))
        null_mask = mask if has_n else None
        if dtype in (DataType.INT64, DataType.TIMESTAMP):
            data = np.array([0 if v is None else int(v) for v in values], dtype=np.int64)
        elif dtype is DataType.FLOAT64:
            data = np.array([0.0 if v is None else float(v) for v in values], dtype=np.float64)
        elif dtype is DataType.BOOL:
            data = np.array([False if v is None else bool(v) for v in values], dtype=np.bool_)
        else:
            data = np.array(["" if v is None else str(v) for v in values], dtype=object)
        return cls(dtype=dtype, data=data, null_mask=null_mask)

    @classmethod
    def constant(cls, value: Any, dtype: DataType, length: int) -> ColumnVector:
        if value is None:
            fill: Any = 0 if dtype in (DataType.INT64, DataType.TIMESTAMP) else (
                0.0 if dtype is DataType.FLOAT64 else (False if dtype is DataType.BOOL else "")
            )
            return cls(
                dtype=dtype,
                data=np.full(length, fill, dtype=dtype.numpy_dtype),
                null_mask=np.ones(length, dtype=np.bool_),
            )
        if dtype is DataType.STRING:
            arr = np.empty(length, dtype=object)
            arr[:] = str(value)
            return cls(dtype=dtype, data=arr)
        return cls(dtype=dtype, data=np.full(length, value, dtype=dtype.numpy_dtype))

    @classmethod
    def concat(cls, vectors: list[ColumnVector], dtype: DataType | None = None) -> ColumnVector:
        if not vectors:
            dt = dtype or DataType.INT64
            return cls(dtype=dt, data=np.empty(0, dtype=dt.numpy_dtype))
        if len(vectors) == 1:
            return vectors[0]
        dt = dtype or vectors[0].dtype
        # Decode if dictionaries differ across chunks
        use_dict = all(v.dictionary is not None for v in vectors)
        if use_dict:
            first_dict = vectors[0].dictionary
            if not all(
                v.dictionary is not None
                and len(v.dictionary) == len(first_dict)  # type: ignore[arg-type]
                and bool(np.array_equal(v.dictionary, first_dict))
                for v in vectors[1:]
            ):
                use_dict = False
        work = vectors if use_dict else [v.decode() for v in vectors]
        data = np.concatenate([v.data for v in work])
        any_nulls = any(v.null_mask is not None for v in work)
        null_mask = (
            np.concatenate([v.is_null() for v in work]) if any_nulls else None
        )
        return cls(
            dtype=dt,
            data=data,
            null_mask=null_mask,
            dictionary=vectors[0].dictionary if use_dict else None,
        )


@dataclass
class DataChunk:
    """Vectorized batch of equal-length columns with an optional SelectionVector.

    When `selection` is set (1D int32/int64 indices), the logical rows of this chunk
    are `col[selection]` without copying the underlying buffers (late materialization).
    """

    columns: dict[str, ColumnVector]
    column_names: list[str] = field(default_factory=list)
    selection: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.column_names:
            self.column_names = list(self.columns.keys())
        self._lower_map: dict[str, str] = {name.lower(): name for name in self.column_names}

    @property
    def raw_rows(self) -> int:
        if not self.column_names:
            return 0
        return len(self.columns[self.column_names[0]])

    @property
    def num_rows(self) -> int:
        if self.selection is not None:
            return int(len(self.selection))
        return self.raw_rows

    def get_column(self, name: str) -> ColumnVector:
        if name in self.columns:
            return self.columns[name]
        key = self._lower_map.get(name.lower())
        if key is not None:
            return self.columns[key]
        # Support qualified table.column fallback by suffix
        if "." in name:
            short = name.split(".", 1)[1].lower()
            key2 = self._lower_map.get(short)
            if key2 is not None:
                return self.columns[key2]
        raise ExecutionError(f"Column '{name}' not found in chunk. Available: {self.column_names}")

    def select(self, indices: np.ndarray) -> DataChunk:
        """Apply a selection vector lazily (composing with any existing selection)."""
        idx = np.asarray(indices, dtype=np.int32)
        if self.selection is not None:
            new_sel = self.selection[idx]
        else:
            new_sel = idx
        return DataChunk(
            columns=self.columns,
            column_names=list(self.column_names),
            selection=new_sel,
        )

    def materialize(self) -> DataChunk:
        """Compact chunk by applying selection vector to every column."""
        if self.selection is None:
            return self
        sel = self.selection
        new_cols = {name: self.columns[name].take(sel) for name in self.column_names}
        return DataChunk(columns=new_cols, column_names=list(self.column_names), selection=None)

    def slice(self, offset: int, length: int) -> DataChunk:
        if self.selection is not None:
            return DataChunk(
                columns=self.columns,
                column_names=list(self.column_names),
                selection=self.selection[offset : offset + length],
            )
        new_cols = {
            name: self.columns[name].slice(offset, length) for name in self.column_names
        }
        return DataChunk(columns=new_cols, column_names=list(self.column_names))

    def to_arrow(self) -> pa.Table:
        mat = self.materialize()
        arrays = [mat.columns[name].to_arrow() for name in mat.column_names]
        return pa.table(arrays, names=mat.column_names)

    def to_dicts(self) -> list[dict[str, Any]]:
        mat = self.materialize()
        if mat.num_rows == 0:
            return []
        cols = {name: mat.columns[name].to_pylist() for name in mat.column_names}
        return [
            {name: cols[name][i] for name in mat.column_names}
            for i in range(mat.num_rows)
        ]

    def to_rows(self) -> list[tuple[Any, ...]]:
        mat = self.materialize()
        if mat.num_rows == 0:
            return []
        lists = [mat.columns[name].to_pylist() for name in mat.column_names]
        return list(zip(*lists))

    @classmethod
    def empty(cls, schema: TableSchema) -> DataChunk:
        cols = {
            c.name: ColumnVector(dtype=c.dtype, data=np.empty(0, dtype=c.dtype.numpy_dtype))
            for c in schema.columns
        }
        return cls(columns=cols, column_names=[c.name for c in schema.columns])

    @classmethod
    def from_arrow(cls, batch: pa.Table | pa.RecordBatch) -> DataChunk:
        names = list(batch.schema.names)
        cols = {name: ColumnVector.from_arrow(batch.column(i)) for i, name in enumerate(names)}
        return cls(columns=cols, column_names=names)

    @classmethod
    def concat(cls, chunks: list[DataChunk], schema: TableSchema | None = None) -> DataChunk:
        non_empty = [c.materialize() for c in chunks if c.num_rows > 0]
        if not non_empty:
            if schema is not None:
                return cls.empty(schema)
            if chunks:
                first = chunks[0].materialize()
                return cls(
                    columns={
                        n: ColumnVector(
                            dtype=first.columns[n].dtype,
                            data=np.empty(0, dtype=first.columns[n].dtype.numpy_dtype),
                        )
                        for n in first.column_names
                    },
                    column_names=list(first.column_names),
                )
            return cls(columns={}, column_names=[])
        if len(non_empty) == 1:
            return non_empty[0]
        names = non_empty[0].column_names
        cols = {
            name: ColumnVector.concat([c.columns[name] for c in non_empty])
            for name in names
        }
        return cls(columns=cols, column_names=list(names))


@dataclass(frozen=True)
class ZoneMap:
    """Min/max/null statistics for one column within a row group."""

    min_val: Any
    max_val: Any
    null_count: int
    row_count: int

    @property
    def all_null(self) -> bool:
        return self.null_count >= self.row_count

    @property
    def has_nulls(self) -> bool:
        return self.null_count > 0


@dataclass(frozen=True)
class RowGroupMeta:
    row_group_id: int
    row_count: int
    zone_maps: dict[str, ZoneMap]
    byte_offset: int = 0
    byte_length: int = 0


@dataclass
class OperatorStats:
    operator: str
    rows_in: int = 0
    rows_out: int = 0
    chunks_out: int = 0
    elapsed_ms: float = 0.0
    row_groups_total: int = 0
    row_groups_pruned: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryProfile:
    sql: str
    total_ms: float = 0.0
    parse_ms: float = 0.0
    plan_ms: float = 0.0
    exec_ms: float = 0.0
    optimized: bool = True
    threads: int = 1
    operators: list[OperatorStats] = field(default_factory=list)

    @property
    def row_groups_total(self) -> int:
        return sum(op.row_groups_total for op in self.operators)

    @property
    def row_groups_pruned(self) -> int:
        return sum(op.row_groups_pruned for op in self.operators)
