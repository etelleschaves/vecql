"""Vectorized hash aggregation (two-phase parallel mergeable) and DISTINCT execution."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np

from vecql.ast import AggregateCall, Expr, Star
from vecql.types import (
    DEFAULT_CHUNK_SIZE,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
)

_INT64_MAX = int(np.iinfo(np.int64).max)
_INT64_MIN = int(np.iinfo(np.int64).min)
_DIRECT_TABLE_MAX_SPAN = 65_536


def _default_eval_expr(expr: Expr, chunk: DataChunk) -> ColumnVector:
    """Lazily import vecql.expr.eval_expr so aggregate can be tested standalone."""
    from vecql.expr import eval_expr

    return eval_expr(expr, chunk)


def _default_fill(dtype: DataType) -> Any:
    if dtype in (DataType.INT64, DataType.TIMESTAMP):
        return 0
    if dtype is DataType.FLOAT64:
        return 0.0
    if dtype is DataType.BOOL:
        return False
    return ""


def _empty_vector(dtype: DataType) -> ColumnVector:
    return ColumnVector(dtype=dtype, data=np.empty(0, dtype=dtype.numpy_dtype))


def _is_count_star(agg: AggregateCall) -> bool:
    return agg.name.upper() == "COUNT" and (
        len(agg.args) == 0 or isinstance(agg.args[0], Star)
    )


def _chan_combine_scalar(
    c_a: int,
    mean_a: float,
    m2_a: float,
    c_b: int,
    mean_b: float,
    m2_b: float,
) -> tuple[int, float, float]:
    """Combine two Welford/Chan moment tuples (count, mean, m2) exactly."""
    if c_b == 0:
        return c_a, mean_a, m2_a
    if c_a == 0:
        return c_b, mean_b, m2_b
    c_new = c_a + c_b
    delta = mean_b - mean_a
    mean_new = mean_a + delta * (c_b / c_new)
    m2_new = m2_a + m2_b + (delta * delta) * (float(c_a) * float(c_b) / float(c_new))
    return c_new, mean_new, m2_new


def _chan_combine_vectorized(
    c_a: np.ndarray,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    c_b: np.ndarray,
    mean_b: np.ndarray,
    m2_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Chan parallel moment merge for touched group arrays (all c_b > 0)."""
    empty_a = c_a == 0
    ca_f = c_a.astype(np.float64)
    cb_f = c_b.astype(np.float64)
    cn_f = ca_f + cb_f
    delta = mean_b - mean_a
    # Safe denominator: cn_f >= 1.0 since c_b > 0
    mean_merged = mean_a + delta * (cb_f / cn_f)
    m2_merged = m2_a + m2_b + (delta * delta) * (ca_f * cb_f / cn_f)

    c_new = np.where(empty_a, c_b, c_a + c_b)
    mean_new = np.where(empty_a, mean_b, mean_merged)
    m2_new = np.where(empty_a, m2_b, m2_merged)
    return c_new, mean_new, m2_new


class _ColumnCoder:
    """Vectorized encoder mapping a column's values to 1-based int64 codes (0 == NULL).

    Codes are stable across chunks within the same table instance.
    """

    def __init__(self, dtype: DataType) -> None:
        self.dtype = dtype
        self._next_code: int = 1
        self._val_to_code: dict[Any, int] = {}
        self._nan_code: int | None = None
        # Direct-mapped table fast path for bounded integer/timestamp keys
        self._direct_mode: bool = dtype in (DataType.INT64, DataType.TIMESTAMP)
        self._direct_offset: int = 0
        self._direct_table: np.ndarray | None = None
        # Dictionary-encoded string cache for repeated Arrow/Parquet dictionaries
        self._last_dict: np.ndarray | None = None
        self._last_dict_codes: np.ndarray | None = None

    @property
    def max_code(self) -> int:
        if self.dtype is DataType.BOOL:
            return 2
        return self._next_code - 1

    def _fallback_from_direct(self) -> None:
        """Migrate entries from the direct-mapped array into _val_to_code."""
        if self._direct_table is not None:
            nz = np.flatnonzero(self._direct_table)
            offset = self._direct_offset
            codes = self._direct_table[nz]
            for idx, code in zip(nz.tolist(), codes.tolist()):
                self._val_to_code[idx + offset] = code
            self._direct_table = None
        self._direct_mode = False

    def _encode_int_direct(self, vals: np.ndarray) -> np.ndarray | None:
        v_min = int(vals.min())
        v_max = int(vals.max())
        if self._direct_table is None:
            span = v_max - v_min + 1
            if span > _DIRECT_TABLE_MAX_SPAN:
                self._direct_mode = False
                return None
            # Allocate with modest headroom if range is small
            pad = min(256, max(0, _DIRECT_TABLE_MAX_SPAN - span) // 2)
            self._direct_offset = v_min
            self._direct_table = np.zeros(span + pad, dtype=np.int64)
        else:
            offset = self._direct_offset
            size = len(self._direct_table)
            if v_min < offset or v_max >= offset + size:
                new_min = min(offset, v_min)
                new_max = max(offset + size - 1, v_max)
                new_span = new_max - new_min + 1
                if new_span > _DIRECT_TABLE_MAX_SPAN:
                    self._fallback_from_direct()
                    return None
                new_table = np.zeros(new_span, dtype=np.int64)
                shift = offset - new_min
                new_table[shift : shift + size] = self._direct_table
                self._direct_offset = new_min
                self._direct_table = new_table

        table = self._direct_table
        rel = vals - self._direct_offset
        codes = table[rel]
        missing = codes == 0
        if np.any(missing):
            new_rel = np.unique(rel[missing])
            n_new = len(new_rel)
            new_codes = np.arange(self._next_code, self._next_code + n_new, dtype=np.int64)
            self._next_code += n_new
            table[new_rel] = new_codes
            codes = table[rel]
        return codes

    def _encode_via_dict(self, vals: np.ndarray, *, is_float: bool = False) -> np.ndarray:
        uniq, inv = np.unique(vals, return_inverse=True)
        uniq_codes = np.empty(len(uniq), dtype=np.int64)
        v2c = self._val_to_code
        nxt = self._next_code
        if is_float:
            for i, v in enumerate(uniq.tolist()):
                if math.isnan(v):
                    if self._nan_code is None:
                        self._nan_code = nxt
                        nxt += 1
                    uniq_codes[i] = self._nan_code
                else:
                    code = v2c.get(v)
                    if code is None:
                        code = nxt
                        v2c[v] = code
                        nxt += 1
                    uniq_codes[i] = code
        else:
            for i, v in enumerate(uniq.tolist()):
                code = v2c.get(v)
                if code is None:
                    code = nxt
                    v2c[v] = code
                    nxt += 1
                uniq_codes[i] = code
        self._next_code = nxt
        return uniq_codes[inv]

    def _encode_dict_string(self, vec: ColumnVector, non_null_mask: np.ndarray | None) -> np.ndarray:
        assert vec.dictionary is not None
        raw_codes = vec.data
        if vec.dictionary is self._last_dict and self._last_dict_codes is not None:
            dict_codes = self._last_dict_codes
        else:
            dict_len = len(vec.dictionary)
            dict_codes = np.empty(dict_len, dtype=np.int64)
            v2c = self._val_to_code
            nxt = self._next_code
            for i, s in enumerate(vec.dictionary.tolist()):
                code = v2c.get(s)
                if code is None:
                    code = nxt
                    v2c[s] = code
                    nxt += 1
                dict_codes[i] = code
            self._next_code = nxt
            self._last_dict = vec.dictionary
            self._last_dict_codes = dict_codes

        if non_null_mask is None:
            return dict_codes[raw_codes]
        out = np.zeros(len(raw_codes), dtype=np.int64)
        out[non_null_mask] = dict_codes[raw_codes[non_null_mask]]
        return out

    def encode(self, vec: ColumnVector) -> np.ndarray:
        n = len(vec)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        if self.dtype is DataType.BOOL:
            codes = vec.data.astype(np.int64) + 1
            if vec.null_mask is not None:
                codes = np.where(vec.null_mask, 0, codes)
            return codes

        null_mask = vec.null_mask
        if null_mask is not None:
            non_null = ~null_mask
            if not np.any(non_null):
                return np.zeros(n, dtype=np.int64)
        else:
            non_null = None

        if self.dtype is DataType.STRING and vec.dictionary is not None:
            return self._encode_dict_string(vec, non_null)

        vals = vec.data if non_null is None else vec.data[non_null]

        if self.dtype in (DataType.INT64, DataType.TIMESTAMP):
            vals_i64 = vals.astype(np.int64, copy=False)
            nn_codes: np.ndarray | None = None
            if self._direct_mode:
                nn_codes = self._encode_int_direct(vals_i64)
            if nn_codes is None:
                nn_codes = self._encode_via_dict(vals_i64)
        elif self.dtype is DataType.FLOAT64:
            vals_f64 = vals.astype(np.float64, copy=False)
            # Canonicalize -0.0 -> +0.0 per SQL equality semantics
            vals_f64 = np.where(vals_f64 == 0.0, 0.0, vals_f64)
            nn_codes = self._encode_via_dict(vals_f64, is_float=True)
        else:
            # Flat STRING (object array)
            nn_codes = self._encode_via_dict(vals)

        if non_null is None:
            return nn_codes
        out = np.zeros(n, dtype=np.int64)
        out[non_null] = nn_codes
        return out


class _GroupKeyTable:
    """Vectorized hash/lookup table mapping K key columns to contiguous int64 group IDs.

    Preserves SQL NULL grouping semantics (NULL == NULL for GROUP BY / DISTINCT)
    and stores canonical group key arrays for fast finalization and parallel merge.
    """

    def __init__(self, num_keys: int) -> None:
        self.num_keys = num_keys
        self.dtypes: list[DataType | None] = [None] * num_keys
        self._coders: list[_ColumnCoder | None] = [None] * num_keys
        self._num_groups: int = 0
        self._capacity: int = 0
        self._key_data: list[np.ndarray | None] = [None] * num_keys
        self._key_null: list[np.ndarray | None] = [None] * num_keys

        # Single-key direct code -> gid lookup array
        self._code_to_gid: np.ndarray = np.empty(0, dtype=np.int64)

        # Multi-key mapping (bit-packed fast path + general tuple fallback)
        self._bits: int = (62 // num_keys) if num_keys >= 2 else 0
        self._bit_limit: int = (1 << self._bits) if self._bits > 0 else 0
        self._use_packed: bool = 2 <= num_keys <= 6
        self._packed_to_gid: dict[int, int] = {}
        self._tuple_to_gid: dict[tuple[int, ...], int] = {}

    @property
    def num_groups(self) -> int:
        return self._num_groups

    def observe_dtypes(self, dtypes: list[DataType | None]) -> None:
        for j, dt in enumerate(dtypes):
            if dt is not None and self.dtypes[j] is None:
                self.dtypes[j] = dt
                self._coders[j] = _ColumnCoder(dt)

    def _ensure_key_capacity(self, required: int) -> None:
        if required <= self._capacity:
            return
        new_cap = max(64, self._capacity * 2, required)
        for j in range(self.num_keys):
            dt = self.dtypes[j]
            assert dt is not None
            new_data = np.empty(new_cap, dtype=dt.numpy_dtype)
            if dt is DataType.STRING:
                new_data[:] = ""
            new_null = np.zeros(new_cap, dtype=np.bool_)
            if self._key_data[j] is not None and self._num_groups > 0:
                new_data[: self._num_groups] = self._key_data[j][: self._num_groups]
                assert self._key_null[j] is not None
                new_null[: self._num_groups] = self._key_null[j][: self._num_groups]
            self._key_data[j] = new_data
            self._key_null[j] = new_null
        self._capacity = new_cap

    def _append_new_keys(
        self, key_vecs: list[ColumnVector], new_row_indices: np.ndarray, start_gid: int
    ) -> None:
        n_new = len(new_row_indices)
        if n_new == 0:
            return
        end_gid = start_gid + n_new
        self._ensure_key_capacity(end_gid)
        for j, vec in enumerate(key_vecs):
            kd = self._key_data[j]
            kn = self._key_null[j]
            assert kd is not None and kn is not None
            if vec.null_mask is not None:
                nm = vec.null_mask[new_row_indices]
                kn[start_gid:end_gid] = nm
            else:
                nm = None
                kn[start_gid:end_gid] = False

            if vec.dictionary is not None:
                raw_codes = vec.data[new_row_indices]
                if nm is not None:
                    safe = np.where(nm, 0, raw_codes)
                    vals = vec.dictionary[safe] if len(vec.dictionary) > 0 else np.full(n_new, "", dtype=object)
                    vals = np.where(nm, "", vals)
                else:
                    vals = vec.dictionary[raw_codes]
                kd[start_gid:end_gid] = vals
            else:
                vals = vec.data[new_row_indices]
                if vec.dtype is DataType.FLOAT64:
                    vals = np.where(vals == 0.0, 0.0, vals)
                if nm is not None:
                    vals = np.where(nm, _default_fill(vec.dtype), vals)
                kd[start_gid:end_gid] = vals

    def _migrate_packed_to_tuple(self) -> None:
        if not self._use_packed:
            return
        bits = self._bits
        mask = (1 << bits) - 1
        k = self.num_keys
        t2g = self._tuple_to_gid
        for p, gid in self._packed_to_gid.items():
            tup = tuple((p >> (bits * (k - 1 - j))) & mask for j in range(k))
            t2g[tup] = gid
        self._packed_to_gid.clear()
        self._use_packed = False

    def map_keys(self, key_vecs: list[ColumnVector]) -> tuple[np.ndarray, np.ndarray]:
        """Map chunk key columns to contiguous global group IDs.

        Returns `(group_ids, new_row_indices)` where `new_row_indices` contains the
        first chunk row index for each newly added group, in first-seen order.
        """
        for j, vec in enumerate(key_vecs):
            if self.dtypes[j] is None:
                self.dtypes[j] = vec.dtype
                self._coders[j] = _ColumnCoder(vec.dtype)

        n = len(key_vecs[0]) if key_vecs else 0
        if n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

        if self.num_keys == 1:
            return self._map_single_key(key_vecs)
        return self._map_multi_key(key_vecs)

    def _map_single_key(self, key_vecs: list[ColumnVector]) -> tuple[np.ndarray, np.ndarray]:
        coder = self._coders[0]
        assert coder is not None
        codes = coder.encode(key_vecs[0])
        needed = coder.max_code + 1
        if needed > len(self._code_to_gid):
            new_len = max(64, len(self._code_to_gid) * 2, needed)
            new_arr = np.full(new_len, -1, dtype=np.int64)
            if len(self._code_to_gid) > 0:
                new_arr[: len(self._code_to_gid)] = self._code_to_gid
            self._code_to_gid = new_arr

        gids = self._code_to_gid[codes]
        unseen = gids == -1
        if not np.any(unseen):
            return gids, np.empty(0, dtype=np.int64)

        unseen_pos = np.flatnonzero(unseen)
        unseen_codes = codes[unseen_pos]
        uniq_codes, first_rel = np.unique(unseen_codes, return_index=True)
        # Preserve first-seen order
        order = np.argsort(first_rel, kind="mergesort")
        uniq_codes = uniq_codes[order]
        new_row_indices = unseen_pos[first_rel[order]]

        start_gid = self._num_groups
        n_new = len(uniq_codes)
        new_gids = np.arange(start_gid, start_gid + n_new, dtype=np.int64)
        self._code_to_gid[uniq_codes] = new_gids
        gids[unseen_pos] = self._code_to_gid[unseen_codes]

        self._append_new_keys(key_vecs, new_row_indices, start_gid)
        self._num_groups = start_gid + n_new
        return gids, new_row_indices

    def _map_multi_key(self, key_vecs: list[ColumnVector]) -> tuple[np.ndarray, np.ndarray]:
        codes_list: list[np.ndarray] = []
        for j, vec in enumerate(key_vecs):
            coder = self._coders[j]
            assert coder is not None
            codes_list.append(coder.encode(vec))

        if self._use_packed and any(
            self._coders[j].max_code >= self._bit_limit  # type: ignore[union-attr]
            for j in range(self.num_keys)
        ):
            self._migrate_packed_to_tuple()

        if self._use_packed:
            bits = self._bits
            packed = codes_list[0].copy()
            for c in codes_list[1:]:
                packed = (packed << bits) | c

            chunk_uniq, first_idx, inv = np.unique(
                packed, return_index=True, return_inverse=True
            )
            p2g = self._packed_to_gid
            uniq_gids = np.empty(len(chunk_uniq), dtype=np.int64)
            new_pairs: list[tuple[int, int, int]] = []  # (first_row_idx, uniq_pos, packed_val)
            for u_pos, (p_val, row_i) in enumerate(zip(chunk_uniq.tolist(), first_idx.tolist())):
                gid = p2g.get(p_val)
                if gid is None:
                    new_pairs.append((row_i, u_pos, p_val))
                else:
                    uniq_gids[u_pos] = gid

            if not new_pairs:
                return uniq_gids[inv], np.empty(0, dtype=np.int64)

            new_pairs.sort(key=lambda x: x[0])
            start_gid = self._num_groups
            new_row_indices = np.empty(len(new_pairs), dtype=np.int64)
            for offset, (row_i, u_pos, p_val) in enumerate(new_pairs):
                gid = start_gid + offset
                p2g[p_val] = gid
                uniq_gids[u_pos] = gid
                new_row_indices[offset] = row_i

            self._append_new_keys(key_vecs, new_row_indices, start_gid)
            self._num_groups = start_gid + len(new_pairs)
            return uniq_gids[inv], new_row_indices

        # General multi-key fallback via structured void view (handles arbitrary K & cardinality)
        mat = np.ascontiguousarray(np.column_stack(codes_list), dtype=np.int64)
        void_dtype = np.dtype((np.void, mat.dtype.itemsize * self.num_keys))
        void_view = mat.view(void_dtype).ravel()
        _, first_idx, inv = np.unique(void_view, return_index=True, return_inverse=True)
        uniq_rows = mat[first_idx]

        t2g = self._tuple_to_gid
        uniq_gids = np.empty(len(first_idx), dtype=np.int64)
        new_tuples: list[tuple[int, int, tuple[int, ...]]] = []
        for u_pos, (row_vals, row_i) in enumerate(zip(uniq_rows.tolist(), first_idx.tolist())):
            tup = tuple(row_vals)
            gid = t2g.get(tup)
            if gid is None:
                new_tuples.append((row_i, u_pos, tup))
            else:
                uniq_gids[u_pos] = gid

        if not new_tuples:
            return uniq_gids[inv], np.empty(0, dtype=np.int64)

        new_tuples.sort(key=lambda x: x[0])
        start_gid = self._num_groups
        new_row_indices = np.empty(len(new_tuples), dtype=np.int64)
        for offset, (row_i, u_pos, tup) in enumerate(new_tuples):
            gid = start_gid + offset
            t2g[tup] = gid
            uniq_gids[u_pos] = gid
            new_row_indices[offset] = row_i

        self._append_new_keys(key_vecs, new_row_indices, start_gid)
        self._num_groups = start_gid + len(new_tuples)
        return uniq_gids[inv], new_row_indices

    def key_vectors(self) -> list[ColumnVector]:
        n = self._num_groups
        out: list[ColumnVector] = []
        for j in range(self.num_keys):
            dt = self.dtypes[j] or DataType.INT64
            if n == 0 or self._key_data[j] is None:
                out.append(_empty_vector(dt))
            else:
                kd = self._key_data[j]
                kn = self._key_null[j]
                assert kd is not None and kn is not None
                out.append(
                    ColumnVector(
                        dtype=dt,
                        data=kd[:n].copy(),
                        null_mask=kn[:n].copy(),
                    )
                )
        return out


# ---------------------------------------------------------------------------
# Vectorized Accumulators (supporting both ungrouped scalar & grouped array modes)
# ---------------------------------------------------------------------------


class _Accumulator:
    """Base accumulator for a single AggregateCall."""

    def __init__(self, call: AggregateCall, grouped: bool) -> None:
        self.call = call
        self.func = call.name.upper()
        self.grouped = grouped
        self.input_dtype: DataType | None = None
        self._capacity: int = 0

    def observe_dtype(self, dtype: DataType | None) -> None:
        if dtype is not None and self.input_dtype is None:
            self.input_dtype = dtype

    def ensure_capacity(self, num_groups: int) -> None:
        """Ensure internal grouped arrays hold at least `num_groups` slots."""

    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        raise NotImplementedError

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        raise NotImplementedError

    def merge_ungrouped(self, other: _Accumulator) -> None:
        raise NotImplementedError

    def merge_grouped(
        self, other: _Accumulator, target_gids: np.ndarray, other_num_groups: int
    ) -> None:
        raise NotImplementedError

    def finalize_ungrouped(self) -> ColumnVector:
        raise NotImplementedError

    def finalize_grouped(self, num_groups: int) -> ColumnVector:
        raise NotImplementedError


class _CountStarAcc(_Accumulator):
    def __init__(self, call: AggregateCall, grouped: bool) -> None:
        super().__init__(call, grouped)
        self.count: int = 0
        self.counts: np.ndarray = np.empty(0, dtype=np.int64)

    def ensure_capacity(self, num_groups: int) -> None:
        if num_groups <= self._capacity:
            return
        new_cap = max(64, self._capacity * 2, num_groups)
        new_arr = np.zeros(new_cap, dtype=np.int64)
        if self._capacity > 0:
            new_arr[: self._capacity] = self.counts
        self.counts = new_arr
        self._capacity = new_cap

    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        self.count += num_rows

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        if len(gids) == 0:
            return
        self.ensure_capacity(num_groups)
        self.counts[:num_groups] += np.bincount(gids, minlength=num_groups)

    def merge_ungrouped(self, other: _Accumulator) -> None:
        assert isinstance(other, _CountStarAcc)
        self.count += other.count

    def merge_grouped(
        self, other: _Accumulator, target_gids: np.ndarray, other_num_groups: int
    ) -> None:
        assert isinstance(other, _CountStarAcc)
        if other_num_groups == 0:
            return
        self.counts[target_gids] += other.counts[:other_num_groups]

    def finalize_ungrouped(self) -> ColumnVector:
        return ColumnVector(DataType.INT64, np.array([self.count], dtype=np.int64))

    def finalize_grouped(self, num_groups: int) -> ColumnVector:
        if num_groups == 0:
            return _empty_vector(DataType.INT64)
        return ColumnVector(DataType.INT64, self.counts[:num_groups].copy())


class _CountAcc(_CountStarAcc):
    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if num_rows == 0:
            return
        if vec.null_mask is None:
            self.count += num_rows
        else:
            self.count += num_rows - int(np.count_nonzero(vec.null_mask))

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if len(gids) == 0:
            return
        self.ensure_capacity(num_groups)
        if vec.null_mask is None:
            self.counts[:num_groups] += np.bincount(gids, minlength=num_groups)
        else:
            valid_gids = gids[~vec.null_mask]
            if len(valid_gids) > 0:
                self.counts[:num_groups] += np.bincount(valid_gids, minlength=num_groups)


class _SumAcc(_Accumulator):
    def __init__(self, call: AggregateCall, grouped: bool) -> None:
        super().__init__(call, grouped)
        self.count: int = 0
        self.sum_int: int = 0
        self.sum_float: float = 0.0
        self.counts: np.ndarray = np.empty(0, dtype=np.int64)
        self.sums: np.ndarray | None = None

    @property
    def _out_dtype(self) -> DataType:
        if self.input_dtype is DataType.FLOAT64:
            return DataType.FLOAT64
        if self.input_dtype in (DataType.INT64, DataType.BOOL):
            return DataType.INT64
        # Fallback if completely empty with no schema chunk observed
        return DataType.INT64

    def _init_sums_array(self, cap: int) -> np.ndarray:
        if self._out_dtype is DataType.FLOAT64:
            return np.zeros(cap, dtype=np.float64)
        return np.zeros(cap, dtype=np.int64)

    def ensure_capacity(self, num_groups: int) -> None:
        if num_groups <= self._capacity and (self.sums is not None or self.input_dtype is None):
            return
        new_cap = self._capacity if num_groups <= self._capacity else max(64, self._capacity * 2, num_groups)
        if new_cap > self._capacity:
            new_counts = np.zeros(new_cap, dtype=np.int64)
            if self._capacity > 0:
                new_counts[: self._capacity] = self.counts
            self.counts = new_counts
        if self.input_dtype is not None:
            new_sums = self._init_sums_array(new_cap)
            if self.sums is not None and len(self.sums) > 0:
                new_sums[: len(self.sums)] = self.sums
            self.sums = new_sums
        self._capacity = new_cap

    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if num_rows == 0:
            return
        if vec.null_mask is None:
            vals = vec.data
            n_valid = num_rows
        else:
            valid = ~vec.null_mask
            n_valid = int(np.count_nonzero(valid))
            if n_valid == 0:
                return
            vals = vec.data[valid]
        self.count += n_valid
        if self._out_dtype is DataType.FLOAT64:
            self.sum_float += float(np.sum(vals, dtype=np.float64))
        else:
            self.sum_int += int(np.sum(vals, dtype=np.int64))

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        self.ensure_capacity(num_groups)
        if len(gids) == 0:
            return
        if vec.null_mask is None:
            valid_gids = gids
            valid_vals = vec.data
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return
            valid_gids = gids[valid]
            valid_vals = vec.data[valid]

        assert self.sums is not None
        self.counts[:num_groups] += np.bincount(valid_gids, minlength=num_groups)
        if self._out_dtype is DataType.FLOAT64:
            vals_f64 = valid_vals.astype(np.float64, copy=False)
            self.sums[:num_groups] += np.bincount(
                valid_gids, weights=vals_f64, minlength=num_groups
            )
        else:
            vals_i64 = valid_vals.astype(np.int64, copy=False)
            np.add.at(self.sums, valid_gids, vals_i64)

    def merge_ungrouped(self, other: _Accumulator) -> None:
        assert isinstance(other, _SumAcc)
        self.observe_dtype(other.input_dtype)
        if other.count == 0:
            return
        self.count += other.count
        if self._out_dtype is DataType.FLOAT64:
            self.sum_float += other.sum_float
        else:
            self.sum_int += other.sum_int

    def merge_grouped(
        self, other: _Accumulator, target_gids: np.ndarray, other_num_groups: int
    ) -> None:
        assert isinstance(other, _SumAcc)
        self.observe_dtype(other.input_dtype)
        if other_num_groups == 0 or other.sums is None:
            return
        self.ensure_capacity(int(target_gids.max()) + 1)
        assert self.sums is not None
        o_cnt = other.counts[:other_num_groups]
        valid = o_cnt > 0
        if not np.any(valid):
            return
        t_v = target_gids[valid]
        self.counts[t_v] += o_cnt[valid]
        self.sums[t_v] += other.sums[:other_num_groups][valid]

    def finalize_ungrouped(self) -> ColumnVector:
        dt = self._out_dtype
        if self.count == 0:
            return ColumnVector.constant(None, dt, 1)
        if dt is DataType.FLOAT64:
            return ColumnVector(dt, np.array([self.sum_float], dtype=np.float64))
        return ColumnVector(dt, np.array([self.sum_int], dtype=np.int64))

    def finalize_grouped(self, num_groups: int) -> ColumnVector:
        dt = self._out_dtype
        if num_groups == 0:
            return _empty_vector(dt)
        self.ensure_capacity(num_groups)
        cnt = self.counts[:num_groups]
        null_mask = cnt == 0
        if self.sums is None:
            vals = np.zeros(num_groups, dtype=dt.numpy_dtype)
        else:
            vals = self.sums[:num_groups].copy()
        return ColumnVector(dt, vals, null_mask=null_mask)


class _AvgAcc(_Accumulator):
    def __init__(self, call: AggregateCall, grouped: bool) -> None:
        super().__init__(call, grouped)
        self.count: int = 0
        self.total: float = 0.0
        self.counts: np.ndarray = np.empty(0, dtype=np.int64)
        self.totals: np.ndarray = np.empty(0, dtype=np.float64)

    def ensure_capacity(self, num_groups: int) -> None:
        if num_groups <= self._capacity:
            return
        new_cap = max(64, self._capacity * 2, num_groups)
        new_counts = np.zeros(new_cap, dtype=np.int64)
        new_totals = np.zeros(new_cap, dtype=np.float64)
        if self._capacity > 0:
            new_counts[: self._capacity] = self.counts
            new_totals[: self._capacity] = self.totals
        self.counts = new_counts
        self.totals = new_totals
        self._capacity = new_cap

    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if num_rows == 0:
            return
        if vec.null_mask is None:
            vals = vec.data
            n_valid = num_rows
        else:
            valid = ~vec.null_mask
            n_valid = int(np.count_nonzero(valid))
            if n_valid == 0:
                return
            vals = vec.data[valid]
        self.count += n_valid
        self.total += float(np.sum(vals, dtype=np.float64))

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if len(gids) == 0:
            return
        self.ensure_capacity(num_groups)
        if vec.null_mask is None:
            valid_gids = gids
            valid_vals = vec.data
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return
            valid_gids = gids[valid]
            valid_vals = vec.data[valid]
        vals_f64 = valid_vals.astype(np.float64, copy=False)
        self.counts[:num_groups] += np.bincount(valid_gids, minlength=num_groups)
        self.totals[:num_groups] += np.bincount(
            valid_gids, weights=vals_f64, minlength=num_groups
        )

    def merge_ungrouped(self, other: _Accumulator) -> None:
        assert isinstance(other, _AvgAcc)
        self.observe_dtype(other.input_dtype)
        self.count += other.count
        self.total += other.total

    def merge_grouped(
        self, other: _Accumulator, target_gids: np.ndarray, other_num_groups: int
    ) -> None:
        assert isinstance(other, _AvgAcc)
        self.observe_dtype(other.input_dtype)
        if other_num_groups == 0:
            return
        o_cnt = other.counts[:other_num_groups]
        valid = o_cnt > 0
        if not np.any(valid):
            return
        t_v = target_gids[valid]
        self.counts[t_v] += o_cnt[valid]
        self.totals[t_v] += other.totals[:other_num_groups][valid]

    def finalize_ungrouped(self) -> ColumnVector:
        if self.count == 0:
            return ColumnVector.constant(None, DataType.FLOAT64, 1)
        return ColumnVector(
            DataType.FLOAT64, np.array([self.total / self.count], dtype=np.float64)
        )

    def finalize_grouped(self, num_groups: int) -> ColumnVector:
        if num_groups == 0:
            return _empty_vector(DataType.FLOAT64)
        self.ensure_capacity(num_groups)
        cnt = self.counts[:num_groups]
        null_mask = cnt == 0
        safe_cnt = np.where(null_mask, 1, cnt).astype(np.float64)
        out = np.where(null_mask, 0.0, self.totals[:num_groups] / safe_cnt)
        return ColumnVector(DataType.FLOAT64, out, null_mask=null_mask)


class _MinMaxAcc(_Accumulator):
    def __init__(self, call: AggregateCall, grouped: bool, *, is_max: bool) -> None:
        super().__init__(call, grouped)
        self.is_max = is_max
        self.has_scalar: bool = False
        self.scalar_val: Any = None
        self.has_val: np.ndarray = np.empty(0, dtype=np.bool_)
        self.vals: np.ndarray | None = None

    def _identity_fill(self, dt: DataType) -> Any:
        if dt in (DataType.INT64, DataType.TIMESTAMP):
            return _INT64_MIN if self.is_max else _INT64_MAX
        if dt is DataType.FLOAT64:
            return -np.inf if self.is_max else np.inf
        if dt is DataType.BOOL:
            return False if self.is_max else True
        return None

    def ensure_capacity(self, num_groups: int) -> None:
        if num_groups <= self._capacity and (self.vals is not None or self.input_dtype is None):
            return
        new_cap = self._capacity if num_groups <= self._capacity else max(64, self._capacity * 2, num_groups)
        if new_cap > self._capacity:
            new_has = np.zeros(new_cap, dtype=np.bool_)
            if self._capacity > 0:
                new_has[: self._capacity] = self.has_val
            self.has_val = new_has
        if self.input_dtype is not None:
            new_vals = np.full(
                new_cap,
                self._identity_fill(self.input_dtype),
                dtype=self.input_dtype.numpy_dtype,
            )
            if self.vals is not None and len(self.vals) > 0:
                new_vals[: len(self.vals)] = self.vals
            self.vals = new_vals
        self._capacity = new_cap

    def _combine_scalar(self, candidate: Any) -> None:
        if not self.has_scalar:
            self.scalar_val = candidate
            self.has_scalar = True
        elif self.is_max:
            if candidate > self.scalar_val:
                self.scalar_val = candidate
        else:
            if candidate < self.scalar_val:
                self.scalar_val = candidate

    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if num_rows == 0:
            return
        if vec.null_mask is None:
            valid = None
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return

        if vec.dtype is DataType.STRING:
            if vec.dictionary is not None:
                codes = vec.data if valid is None else vec.data[valid]
                present = np.unique(codes)
                cands = vec.dictionary[present].tolist()
            else:
                vals = vec.data if valid is None else vec.data[valid]
                cands = vals.tolist()
            cand = max(cands) if self.is_max else min(cands)
            self._combine_scalar(cand)
            return

        vals = vec.data if valid is None else vec.data[valid]
        cand_np = np.max(vals) if self.is_max else np.min(vals)
        if vec.dtype in (DataType.INT64, DataType.TIMESTAMP):
            self._combine_scalar(int(cand_np))
        elif vec.dtype is DataType.FLOAT64:
            self._combine_scalar(float(cand_np))
        else:
            self._combine_scalar(bool(cand_np))

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        self.ensure_capacity(num_groups)
        if len(gids) == 0:
            return

        if vec.null_mask is None:
            valid_gids = gids
            valid_data = vec.data
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return
            valid_gids = gids[valid]
            valid_data = vec.data[valid]

        assert self.vals is not None

        if vec.dtype is DataType.STRING:
            self._update_grouped_string(vec, valid_data, valid_gids, num_groups)
            return

        if vec.dtype in (DataType.INT64, DataType.TIMESTAMP):
            v = valid_data.astype(np.int64, copy=False)
        elif vec.dtype is DataType.FLOAT64:
            v = valid_data.astype(np.float64, copy=False)
        else:
            v = valid_data.astype(np.bool_, copy=False)

        if self.is_max:
            np.maximum.at(self.vals, valid_gids, v)
        else:
            np.minimum.at(self.vals, valid_gids, v)
        self.has_val[valid_gids] = True

    def _update_grouped_string(
        self,
        vec: ColumnVector,
        valid_data: np.ndarray,
        valid_gids: np.ndarray,
        num_groups: int,
    ) -> None:
        assert self.vals is not None
        if vec.dictionary is not None:
            # Rank dictionary entries lexicographically once per chunk
            dict_arr = vec.dictionary
            order = np.argsort(dict_arr)
            sorted_strs = dict_arr[order]
            inv_rank = np.empty(len(dict_arr), dtype=np.int64)
            inv_rank[order] = np.arange(len(dict_arr), dtype=np.int64)
            ranks = inv_rank[valid_data]
        else:
            # np.unique returns lexicographically sorted unique strings + integer ranks
            sorted_strs, ranks = np.unique(valid_data, return_inverse=True)

        n_strs = len(sorted_strs)
        if self.is_max:
            chunk_rank = np.full(num_groups, -1, dtype=np.int64)
            np.maximum.at(chunk_rank, valid_gids, ranks)
            touched = np.flatnonzero(chunk_rank >= 0)
        else:
            chunk_rank = np.full(num_groups, n_strs, dtype=np.int64)
            np.minimum.at(chunk_rank, valid_gids, ranks)
            touched = np.flatnonzero(chunk_rank < n_strs)

        # Only iterate over touched groups (never per-row)
        cands = sorted_strs[chunk_rank[touched]].tolist()
        acc_vals = self.vals
        acc_has = self.has_val
        is_max = self.is_max
        for g, cand in zip(touched.tolist(), cands):
            if not acc_has[g]:
                acc_vals[g] = cand
                acc_has[g] = True
            elif is_max:
                if cand > acc_vals[g]:
                    acc_vals[g] = cand
            else:
                if cand < acc_vals[g]:
                    acc_vals[g] = cand

    def merge_ungrouped(self, other: _Accumulator) -> None:
        assert isinstance(other, _MinMaxAcc)
        self.observe_dtype(other.input_dtype)
        if other.has_scalar:
            self._combine_scalar(other.scalar_val)

    def merge_grouped(
        self, other: _Accumulator, target_gids: np.ndarray, other_num_groups: int
    ) -> None:
        assert isinstance(other, _MinMaxAcc)
        self.observe_dtype(other.input_dtype)
        if other_num_groups == 0 or other.vals is None:
            return
        self.ensure_capacity(int(target_gids.max()) + 1)
        assert self.vals is not None
        o_has = other.has_val[:other_num_groups]
        if not np.any(o_has):
            return

        if self.input_dtype is DataType.STRING:
            valid_idx = np.flatnonzero(o_has)
            acc_vals = self.vals
            acc_has = self.has_val
            o_vals = other.vals[valid_idx].tolist()
            dsts = target_gids[valid_idx].tolist()
            is_max = self.is_max
            for dst, cand in zip(dsts, o_vals):
                if not acc_has[dst]:
                    acc_vals[dst] = cand
                    acc_has[dst] = True
                elif is_max:
                    if cand > acc_vals[dst]:
                        acc_vals[dst] = cand
                else:
                    if cand < acc_vals[dst]:
                        acc_vals[dst] = cand
            return

        t_v = target_gids[o_has]
        o_v = other.vals[:other_num_groups][o_has]
        if self.is_max:
            self.vals[t_v] = np.maximum(self.vals[t_v], o_v)
        else:
            self.vals[t_v] = np.minimum(self.vals[t_v], o_v)
        self.has_val[t_v] = True

    def finalize_ungrouped(self) -> ColumnVector:
        dt = self.input_dtype or DataType.INT64
        if not self.has_scalar:
            return ColumnVector.constant(None, dt, 1)
        if dt is DataType.STRING:
            arr = np.empty(1, dtype=object)
            arr[0] = self.scalar_val
            return ColumnVector(dt, arr)
        return ColumnVector(dt, np.array([self.scalar_val], dtype=dt.numpy_dtype))

    def finalize_grouped(self, num_groups: int) -> ColumnVector:
        dt = self.input_dtype or DataType.INT64
        if num_groups == 0:
            return _empty_vector(dt)
        self.ensure_capacity(num_groups)
        null_mask = ~self.has_val[:num_groups]
        if self.vals is None:
            out = np.full(num_groups, _default_fill(dt), dtype=dt.numpy_dtype)
        else:
            out = self.vals[:num_groups].copy()
            if np.any(null_mask):
                out[null_mask] = _default_fill(dt)
        return ColumnVector(dt, out, null_mask=null_mask)


class _StddevAcc(_Accumulator):
    """Sample standard deviation (ddof=1) using exact mergeable Welford/Chan moments."""

    def __init__(self, call: AggregateCall, grouped: bool) -> None:
        super().__init__(call, grouped)
        # Ungrouped moments
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        # Grouped moments
        self.counts: np.ndarray = np.empty(0, dtype=np.int64)
        self.means: np.ndarray = np.empty(0, dtype=np.float64)
        self.m2s: np.ndarray = np.empty(0, dtype=np.float64)

    def ensure_capacity(self, num_groups: int) -> None:
        if num_groups <= self._capacity:
            return
        new_cap = max(64, self._capacity * 2, num_groups)
        new_counts = np.zeros(new_cap, dtype=np.int64)
        new_means = np.zeros(new_cap, dtype=np.float64)
        new_m2s = np.zeros(new_cap, dtype=np.float64)
        if self._capacity > 0:
            new_counts[: self._capacity] = self.counts
            new_means[: self._capacity] = self.means
            new_m2s[: self._capacity] = self.m2s
        self.counts = new_counts
        self.means = new_means
        self.m2s = new_m2s
        self._capacity = new_cap

    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if num_rows == 0:
            return
        if vec.null_mask is None:
            vals = vec.data.astype(np.float64, copy=False)
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return
            vals = vec.data[valid].astype(np.float64, copy=False)

        c_b = len(vals)
        mean_b = float(np.mean(vals))
        diff = vals - mean_b
        m2_b = float(np.dot(diff, diff))
        self.count, self.mean, self.m2 = _chan_combine_scalar(
            self.count, self.mean, self.m2, c_b, mean_b, m2_b
        )

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if len(gids) == 0:
            return
        self.ensure_capacity(num_groups)
        if vec.null_mask is None:
            valid_gids = gids
            valid_vals = vec.data.astype(np.float64, copy=False)
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return
            valid_gids = gids[valid]
            valid_vals = vec.data[valid].astype(np.float64, copy=False)

        c_b = np.bincount(valid_gids, minlength=num_groups)
        touched = np.flatnonzero(c_b > 0)
        sum_b = np.bincount(valid_gids, weights=valid_vals, minlength=num_groups)
        mean_b = np.zeros(num_groups, dtype=np.float64)
        mean_b[touched] = sum_b[touched] / c_b[touched]
        diff = valid_vals - mean_b[valid_gids]
        m2_b = np.bincount(valid_gids, weights=diff * diff, minlength=num_groups)

        c_new, mean_new, m2_new = _chan_combine_vectorized(
            self.counts[touched],
            self.means[touched],
            self.m2s[touched],
            c_b[touched],
            mean_b[touched],
            m2_b[touched],
        )
        self.counts[touched] = c_new
        self.means[touched] = mean_new
        self.m2s[touched] = m2_new

    def merge_ungrouped(self, other: _Accumulator) -> None:
        assert isinstance(other, _StddevAcc)
        self.observe_dtype(other.input_dtype)
        self.count, self.mean, self.m2 = _chan_combine_scalar(
            self.count, self.mean, self.m2, other.count, other.mean, other.m2
        )

    def merge_grouped(
        self, other: _Accumulator, target_gids: np.ndarray, other_num_groups: int
    ) -> None:
        assert isinstance(other, _StddevAcc)
        self.observe_dtype(other.input_dtype)
        if other_num_groups == 0:
            return
        o_cnt = other.counts[:other_num_groups]
        valid = o_cnt > 0
        if not np.any(valid):
            return
        t_v = target_gids[valid]
        c_new, mean_new, m2_new = _chan_combine_vectorized(
            self.counts[t_v],
            self.means[t_v],
            self.m2s[t_v],
            o_cnt[valid],
            other.means[:other_num_groups][valid],
            other.m2s[:other_num_groups][valid],
        )
        self.counts[t_v] = c_new
        self.means[t_v] = mean_new
        self.m2s[t_v] = m2_new

    def finalize_ungrouped(self) -> ColumnVector:
        if self.count < 2:
            return ColumnVector.constant(None, DataType.FLOAT64, 1)
        val = math.sqrt(max(self.m2 / (self.count - 1), 0.0))
        return ColumnVector(DataType.FLOAT64, np.array([val], dtype=np.float64))

    def finalize_grouped(self, num_groups: int) -> ColumnVector:
        if num_groups == 0:
            return _empty_vector(DataType.FLOAT64)
        self.ensure_capacity(num_groups)
        cnt = self.counts[:num_groups]
        null_mask = cnt < 2
        denom = np.where(null_mask, 1.0, (cnt - 1).astype(np.float64))
        var = np.maximum(self.m2s[:num_groups] / denom, 0.0)
        out = np.where(null_mask, 0.0, np.sqrt(var))
        return ColumnVector(DataType.FLOAT64, out, null_mask=null_mask)


class _DistinctAggAcc(_Accumulator):
    """Distinct-aware accumulator supporting COUNT/SUM/AVG/STDDEV(DISTINCT expr)."""

    def __init__(self, call: AggregateCall, grouped: bool) -> None:
        super().__init__(call, grouped)
        self.scalar_set: set[Any] = set()
        self.sets: list[set[Any]] = []

    def ensure_capacity(self, num_groups: int) -> None:
        deficit = num_groups - len(self.sets)
        if deficit > 0:
            self.sets.extend(set() for _ in range(deficit))
            self._capacity = len(self.sets)

    def _out_dtype(self) -> DataType:
        if self.func == "COUNT":
            return DataType.INT64
        if self.func in ("AVG", "STDDEV", "STDDEV_SAMP"):
            return DataType.FLOAT64
        if self.func == "SUM":
            if self.input_dtype is DataType.FLOAT64:
                return DataType.FLOAT64
            return DataType.INT64
        return self.input_dtype or DataType.INT64

    def update_ungrouped(self, vec: ColumnVector | None, num_rows: int) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        if num_rows == 0:
            return
        if vec.null_mask is None:
            valid = None
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return

        if vec.dictionary is not None:
            codes = vec.data if valid is None else vec.data[valid]
            present = np.unique(codes)
            self.scalar_set.update(vec.dictionary[present].tolist())
            return

        vals = vec.data if valid is None else vec.data[valid]
        if vec.dtype is DataType.FLOAT64:
            vals = np.where(vals == 0.0, 0.0, vals)
        self.scalar_set.update(np.unique(vals).tolist())

    def update_grouped(
        self, vec: ColumnVector | None, gids: np.ndarray, num_groups: int
    ) -> None:
        assert vec is not None
        self.observe_dtype(vec.dtype)
        self.ensure_capacity(num_groups)
        if len(gids) == 0:
            return

        if vec.null_mask is None:
            valid_gids = gids
            valid_data = vec.data
        else:
            valid = ~vec.null_mask
            if not np.any(valid):
                return
            valid_gids = gids[valid]
            valid_data = vec.data[valid]

        # Sort by group ID so each touched group's values are a contiguous slice (no per-row loop)
        order = np.argsort(valid_gids, kind="mergesort")
        s_gids = valid_gids[order]
        s_vals = valid_data[order]
        if vec.dtype is DataType.FLOAT64:
            s_vals = np.where(s_vals == 0.0, 0.0, s_vals)

        boundaries = np.flatnonzero(np.diff(s_gids)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(s_gids)]))
        group_ids_unique = s_gids[starts].tolist()
        sets = self.sets

        if vec.dictionary is not None:
            dict_arr = vec.dictionary
            for g, st, en in zip(group_ids_unique, starts.tolist(), ends.tolist()):
                sets[g].update(dict_arr[np.unique(s_vals[st:en])].tolist())
        else:
            for g, st, en in zip(group_ids_unique, starts.tolist(), ends.tolist()):
                sets[g].update(s_vals[st:en].tolist())

    def merge_ungrouped(self, other: _Accumulator) -> None:
        assert isinstance(other, _DistinctAggAcc)
        self.observe_dtype(other.input_dtype)
        self.scalar_set.update(other.scalar_set)

    def merge_grouped(
        self, other: _Accumulator, target_gids: np.ndarray, other_num_groups: int
    ) -> None:
        assert isinstance(other, _DistinctAggAcc)
        self.observe_dtype(other.input_dtype)
        if other_num_groups == 0:
            return
        self.ensure_capacity(int(target_gids.max()) + 1)
        sets = self.sets
        for src, dst in enumerate(target_gids.tolist()):
            if other.sets[src]:
                sets[dst].update(other.sets[src])

    def _eval_set(self, s: set[Any]) -> Any:
        if self.func == "COUNT":
            return len(s)
        if not s:
            return None
        if self.func == "SUM":
            if self._out_dtype() is DataType.FLOAT64:
                return float(sum(s))
            return int(sum(s))
        if self.func == "AVG":
            return float(sum(s)) / len(s)
        if self.func in ("STDDEV", "STDDEV_SAMP"):
            if len(s) < 2:
                return None
            arr = np.array(list(s), dtype=np.float64)
            return float(np.std(arr, ddof=1))
        raise ExecutionError(f"Unsupported DISTINCT aggregate: {self.func}")

    def finalize_ungrouped(self) -> ColumnVector:
        dt = self._out_dtype()
        val = self._eval_set(self.scalar_set)
        return ColumnVector.from_pylist([val], dt)

    def finalize_grouped(self, num_groups: int) -> ColumnVector:
        dt = self._out_dtype()
        if num_groups == 0:
            return _empty_vector(dt)
        self.ensure_capacity(num_groups)
        if self.func == "COUNT":
            arr = np.fromiter(
                (len(self.sets[i]) for i in range(num_groups)),
                dtype=np.int64,
                count=num_groups,
            )
            return ColumnVector(DataType.INT64, arr)
        vals = [self._eval_set(self.sets[i]) for i in range(num_groups)]
        return ColumnVector.from_pylist(vals, dt)


def _make_accumulator(call: AggregateCall, grouped: bool) -> _Accumulator:
    func = call.name.upper()
    if _is_count_star(call):
        return _CountStarAcc(call, grouped)
    if func == "COUNT":
        if call.distinct:
            return _DistinctAggAcc(call, grouped)
        return _CountAcc(call, grouped)
    if func == "SUM":
        if call.distinct:
            return _DistinctAggAcc(call, grouped)
        return _SumAcc(call, grouped)
    if func == "AVG":
        if call.distinct:
            return _DistinctAggAcc(call, grouped)
        return _AvgAcc(call, grouped)
    if func == "MIN":
        return _MinMaxAcc(call, grouped, is_max=False)
    if func == "MAX":
        return _MinMaxAcc(call, grouped, is_max=True)
    if func in ("STDDEV", "STDDEV_SAMP"):
        if call.distinct:
            return _DistinctAggAcc(call, grouped)
        return _StddevAcc(call, grouped)
    raise ExecutionError(f"Unsupported aggregate function: '{call.name}'")


# ---------------------------------------------------------------------------
# Public API: PartialAggState, HashAggregateOperator, execute_distinct
# ---------------------------------------------------------------------------


class PartialAggState:
    """Thread-local partial aggregation state supporting exact two-phase parallel merge."""

    def __init__(
        self,
        group_by: list[tuple[Expr, str]],
        aggregates: list[tuple[AggregateCall, str]],
        eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
    ) -> None:
        self.group_by = list(group_by)
        self.aggregates = list(aggregates)
        self._eval_fn: Callable[[Expr, DataChunk], ColumnVector] = eval_fn or _default_eval_expr
        self._grouped: bool = len(self.group_by) > 0
        self._group_table: _GroupKeyTable | None = (
            _GroupKeyTable(len(self.group_by)) if self._grouped else None
        )
        self._accumulators: list[_Accumulator] = [
            _make_accumulator(agg_call, self._grouped) for agg_call, _ in self.aggregates
        ]
        self._rows_seen: int = 0

    @property
    def rows_seen(self) -> int:
        return self._rows_seen

    @property
    def num_groups(self) -> int:
        if self._group_table is not None:
            return self._group_table.num_groups
        return 1

    def _eval_cached(
        self, expr: Expr, chunk: DataChunk, cache: dict[Expr, ColumnVector]
    ) -> ColumnVector:
        try:
            vec = cache.get(expr)
        except TypeError:
            return self._eval_fn(expr, chunk)
        if vec is not None:
            return vec
        vec = self._eval_fn(expr, chunk)
        try:
            cache[expr] = vec
        except TypeError:
            pass
        return vec

    def update(self, chunk: DataChunk) -> None:
        """Fold one vectorized DataChunk into this partial aggregation state."""
        if chunk.selection is not None:
            chunk = chunk.materialize()

        n = chunk.num_rows
        eval_cache: dict[Expr, ColumnVector] = {}

        if n == 0:
            # Probe column dtypes on 0-row schema chunks so empty output preserves types
            if self._group_table is not None:
                for j, (expr, _) in enumerate(self.group_by):
                    if self._group_table.dtypes[j] is None:
                        try:
                            vec = self._eval_cached(expr, chunk, eval_cache)
                            self._group_table.observe_dtypes(
                                [vec.dtype if k == j else None for k in range(len(self.group_by))]
                            )
                        except Exception:
                            pass
            for acc, (call, _) in zip(self._accumulators, self.aggregates):
                if not _is_count_star(call) and acc.input_dtype is None:
                    try:
                        vec = self._eval_cached(call.args[0], chunk, eval_cache)
                        acc.observe_dtype(vec.dtype)
                    except Exception:
                        pass
            return

        self._rows_seen += n

        if not self._grouped:
            for acc, (call, _) in zip(self._accumulators, self.aggregates):
                if _is_count_star(call):
                    acc.update_ungrouped(None, n)
                else:
                    vec = self._eval_cached(call.args[0], chunk, eval_cache)
                    acc.update_ungrouped(vec, n)
            return

        assert self._group_table is not None
        key_vecs = [self._eval_cached(expr, chunk, eval_cache) for expr, _ in self.group_by]
        gids, _ = self._group_table.map_keys(key_vecs)
        num_groups = self._group_table.num_groups

        for acc, (call, _) in zip(self._accumulators, self.aggregates):
            if _is_count_star(call):
                acc.update_grouped(None, gids, num_groups)
            else:
                vec = self._eval_cached(call.args[0], chunk, eval_cache)
                acc.update_grouped(vec, gids, num_groups)

    @classmethod
    def merge_all(cls, states: list[PartialAggState]) -> PartialAggState:
        """Combine multiple thread-local PartialAggStates into a single exact state."""
        if not states:
            raise ValueError("PartialAggState.merge_all requires at least one state")
        if len(states) == 1:
            return states[0]

        template = states[0]
        merged = cls(
            group_by=template.group_by,
            aggregates=template.aggregates,
            eval_fn=template._eval_fn,
        )

        # Propagate observed dtypes across all states (including 0-row schema-only states)
        for st in states:
            merged._rows_seen += st._rows_seen
            if merged._group_table is not None and st._group_table is not None:
                merged._group_table.observe_dtypes(st._group_table.dtypes)
            for m_acc, s_acc in zip(merged._accumulators, st._accumulators):
                m_acc.observe_dtype(s_acc.input_dtype)

        if not merged._grouped:
            for st in states:
                if st._rows_seen == 0:
                    continue
                for m_acc, s_acc in zip(merged._accumulators, st._accumulators):
                    m_acc.merge_ungrouped(s_acc)
            return merged

        assert merged._group_table is not None
        for st in states:
            assert st._group_table is not None
            other_n = st._group_table.num_groups
            if other_n == 0:
                continue
            key_vecs = st._group_table.key_vectors()
            target_gids, _ = merged._group_table.map_keys(key_vecs)
            total_groups = merged._group_table.num_groups
            for m_acc, s_acc in zip(merged._accumulators, st._accumulators):
                m_acc.ensure_capacity(total_groups)
                m_acc.merge_grouped(s_acc, target_gids, other_n)

        return merged

    def finalize(self) -> DataChunk:
        """Materialize final output DataChunk (keys followed by aggregates)."""
        columns: dict[str, ColumnVector] = {}
        column_names: list[str] = []

        if not self._grouped:
            for acc, (_, out_name) in zip(self._accumulators, self.aggregates):
                columns[out_name] = acc.finalize_ungrouped()
                column_names.append(out_name)
            return DataChunk(columns=columns, column_names=column_names)

        assert self._group_table is not None
        num_groups = self._group_table.num_groups
        key_vecs = self._group_table.key_vectors()
        for (_, out_name), vec in zip(self.group_by, key_vecs):
            columns[out_name] = vec
            column_names.append(out_name)

        for acc, (_, out_name) in zip(self._accumulators, self.aggregates):
            columns[out_name] = acc.finalize_grouped(num_groups)
            column_names.append(out_name)

        return DataChunk(columns=columns, column_names=column_names)


class HashAggregateOperator:
    """Vectorized Hash Aggregation operator with two-phase parallel merge support."""

    def __init__(
        self,
        group_by: list[tuple[Expr, str]],
        aggregates: list[tuple[AggregateCall, str]],
        eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
    ) -> None:
        self.group_by = list(group_by)
        self.aggregates = list(aggregates)
        self._eval_fn = eval_fn

    def create_partial_state(self) -> PartialAggState:
        return PartialAggState(
            group_by=self.group_by,
            aggregates=self.aggregates,
            eval_fn=self._eval_fn,
        )

    def execute(
        self,
        chunks: Iterable[DataChunk],
        stats: OperatorStats | None = None,
    ) -> Iterator[DataChunk]:
        t0 = time.perf_counter()
        state = self.create_partial_state()
        rows_in = 0
        for chunk in chunks:
            rows_in += chunk.num_rows
            state.update(chunk)

        result = state.finalize()
        total_rows = result.num_rows
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if stats is not None:
            stats.rows_in += rows_in
            stats.elapsed_ms += elapsed_ms
            stats.extra["groups"] = state.num_groups

        if total_rows == 0:
            if stats is not None:
                stats.chunks_out += 1
            yield result
            return

        if total_rows <= DEFAULT_CHUNK_SIZE:
            if stats is not None:
                stats.rows_out += total_rows
                stats.chunks_out += 1
            yield result
            return

        for offset in range(0, total_rows, DEFAULT_CHUNK_SIZE):
            length = min(DEFAULT_CHUNK_SIZE, total_rows - offset)
            out_chunk = result.slice(offset, length)
            if stats is not None:
                stats.rows_out += out_chunk.num_rows
                stats.chunks_out += 1
            yield out_chunk


def execute_distinct(
    chunks: Iterable[DataChunk],
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk]:
    """Vectorized streaming DISTINCT preserving SQL NULL equality."""
    group_table: _GroupKeyTable | None = None
    first_empty_chunk: DataChunk | None = None
    emitted_any = False

    for chunk in chunks:
        t0 = time.perf_counter()
        if chunk.selection is not None:
            chunk = chunk.materialize()
        n = chunk.num_rows
        if stats is not None:
            stats.rows_in += n

        if group_table is None:
            if not chunk.column_names:
                if stats is not None:
                    stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                continue
            group_table = _GroupKeyTable(len(chunk.column_names))

        if n == 0:
            if first_empty_chunk is None:
                first_empty_chunk = chunk
            if stats is not None:
                stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            continue

        key_vecs = [chunk.columns[name] for name in chunk.column_names]
        _, new_row_indices = group_table.map_keys(key_vecs)

        if len(new_row_indices) == 0:
            if stats is not None:
                stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            continue

        if len(new_row_indices) == n:
            out_chunk = chunk
        else:
            out_chunk = chunk.select(new_row_indices).materialize()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if stats is not None:
            stats.rows_out += out_chunk.num_rows
            stats.chunks_out += 1
            stats.elapsed_ms += elapsed_ms
        emitted_any = True
        yield out_chunk

    if not emitted_any and first_empty_chunk is not None:
        if stats is not None:
            stats.chunks_out += 1
        yield first_empty_chunk
