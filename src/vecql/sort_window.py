"""Vectorized Sort, bounded Top-N (argpartition), and Window operators."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from vecql.ast import Expr, OrderByItem, Star, WindowCall
from vecql.types import (
    DEFAULT_CHUNK_SIZE,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
)

__all__ = [
    "SortOperator",
    "TopNOperator",
    "WindowOperator",
    "compute_sort_order",
    "execute_sort",
    "execute_topn",
    "execute_window",
]

_SIGN_BIT = np.uint64(0x8000000000000000)
# Float64 order-preserving uint64 encoding reserves:
#   0x0000000000000000  -> sentinel strictly < -inf (for MAX null fill)
#   0xFFFFFFFFFFFFFFFE  -> canonical NaN (> +inf, matching DuckDB)
#   0xFFFFFFFFFFFFFFFF  -> sentinel strictly > NaN (for MIN null fill)
_FLOAT_NAN_U64 = np.uint64(0xFFFFFFFFFFFFFFFE)
_U64_MIN_SENTINEL = np.uint64(0xFFFFFFFFFFFFFFFF)
_U64_MAX_SENTINEL = np.uint64(0x0000000000000000)

_SINGLE_KEY_FAST_TYPES = frozenset(
    {DataType.INT64, DataType.FLOAT64, DataType.TIMESTAMP, DataType.BOOL}
)


def _resolve_eval_fn(
    eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None,
) -> Callable[[Expr, DataChunk], ColumnVector]:
    """Return provided evaluator or lazily import `vecql.expr.eval_expr`."""
    if eval_fn is not None:
        return eval_fn
    from vecql.expr import eval_expr

    return eval_expr


def _effective_nulls_first(item: OrderByItem) -> bool:
    """Resolve DuckDB NULL ordering default.

    In DuckDB, both `ASC` and `DESC` default to `NULLS LAST` when unspecified.
    """
    if item.nulls_first is not None:
        return item.nulls_first
    return False


def _encode_int64_uint64(data: np.ndarray) -> np.ndarray:
    """Map signed int64 array to order-preserving uint64 (no overflow on INT64_MIN)."""
    return data.astype(np.int64, copy=False).view(np.uint64) ^ _SIGN_BIT


def _encode_float64_uint64(data: np.ndarray) -> np.ndarray:
    """Map float64 array to order-preserving uint64 matching DuckDB semantics.

    Ordering: -inf < negative < (-0.0 == +0.0) < positive < +inf < NaN.
    All NaNs (regardless of sign/payload) map to `_FLOAT_NAN_U64`.
    """
    clean = data.astype(np.float64, copy=False) + 0.0  # normalizes -0.0 -> +0.0
    bits = clean.view(np.uint64)
    is_neg = (bits & _SIGN_BIT) != 0
    encoded = np.where(is_neg, ~bits, bits ^ _SIGN_BIT)
    if np.any(np.isnan(clean)):
        encoded = np.where(np.isnan(clean), _FLOAT_NAN_U64, encoded)
    return encoded


def _decode_float64_uint64(encoded: np.ndarray) -> np.ndarray:
    """Inverse of `_encode_float64_uint64`."""
    is_pos = (encoded & _SIGN_BIT) != 0
    bits = np.where(is_pos, encoded ^ _SIGN_BIT, ~encoded)
    vals = bits.view(np.float64)
    if np.any(encoded == _FLOAT_NAN_U64):
        vals = np.where(encoded == _FLOAT_NAN_U64, np.nan, vals)
    return vals


def _encode_string_ranks(vec: ColumnVector) -> tuple[np.ndarray, np.ndarray]:
    """Rank-encode non-null string entries into dense ascending int64 codes.

    Returns `(ranks, unique_values)` where `ranks` has length `len(vec)` (with 0 at null
    positions) and `unique_values` is the sorted 1D object array of unique non-null strings.
    """
    n = len(vec)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=object)

    null_mask = vec.null_mask

    if vec.is_dict_encoded and vec.dictionary is not None:
        dictionary = vec.dictionary
        if len(dictionary) == 0:
            return np.zeros(n, dtype=np.int64), np.empty(0, dtype=object)
        # Defensively replace any None entry in the dictionary before np.unique
        dict_clean = np.array(
            ["" if v is None else str(v) for v in dictionary.tolist()],
            dtype=object,
        )
        uniq, dict_ranks = np.unique(dict_clean, return_inverse=True)
        codes = vec.data
        if null_mask is not None:
            safe_codes = np.where(null_mask, 0, codes)
            ranks = dict_ranks[safe_codes].astype(np.int64, copy=False)
            ranks = np.where(null_mask, np.int64(0), ranks)
        else:
            ranks = dict_ranks[codes].astype(np.int64, copy=False)
        return ranks, uniq

    if null_mask is None:
        uniq, inv = np.unique(vec.data, return_inverse=True)
        return inv.astype(np.int64, copy=False), uniq

    non_null_mask = ~null_mask
    if not np.any(non_null_mask):
        return np.zeros(n, dtype=np.int64), np.empty(0, dtype=object)

    non_null_vals = vec.data[non_null_mask]
    uniq, inv = np.unique(non_null_vals, return_inverse=True)
    ranks = np.zeros(n, dtype=np.int64)
    ranks[non_null_mask] = inv.astype(np.int64, copy=False)
    return ranks, uniq


def _encode_sort_key_components(
    vec: ColumnVector,
    ascending: bool,
    nulls_first: bool,
) -> list[np.ndarray]:
    """Encode a single sort column into 1 or 2 ascending-sortable 1D arrays.

    Returns `[null_rank, value_key]` if `vec.has_nulls`, else `[value_key]`.
    All returned arrays are sorted ascending by `np.lexsort` / `np.argsort`.
    Equal values (including NULLs, -0.0/+0.0, NaNs) always receive identical codes.
    """
    n = len(vec)
    null_mask = vec.null_mask
    has_nulls = null_mask is not None

    if vec.dtype in (DataType.INT64, DataType.TIMESTAMP):
        u = _encode_int64_uint64(vec.data)
        val_key = u if ascending else ~u
        if has_nulls:
            val_key = np.where(null_mask, np.uint64(0), val_key)
    elif vec.dtype is DataType.FLOAT64:
        u = _encode_float64_uint64(vec.data)
        val_key = u if ascending else ~u
        if has_nulls:
            val_key = np.where(null_mask, np.uint64(0), val_key)
    elif vec.dtype is DataType.BOOL:
        b = vec.data.astype(np.uint8, copy=False)
        val_key = b if ascending else (np.uint8(1) - b)
        if has_nulls:
            val_key = np.where(null_mask, np.uint8(0), val_key)
    elif vec.dtype is DataType.STRING:
        ranks, _ = _encode_string_ranks(vec)
        val_key = ranks if ascending else -ranks
        if has_nulls:
            val_key = np.where(null_mask, np.int64(0), val_key)
    else:
        raise ExecutionError(f"Unsupported sort key dtype: {vec.dtype}")

    if not has_nulls:
        return [val_key]

    assert null_mask is not None
    # null_rank: 0 sorts before 1
    if nulls_first:
        null_rank = (~null_mask).astype(np.uint8, copy=False)
    else:
        null_rank = null_mask.astype(np.uint8, copy=False)
    if len(null_rank) != n:
        raise ExecutionError("Null mask length does not match vector length")
    return [null_rank, val_key]


def _encode_single_fast_key(
    vec: ColumnVector,
    ascending: bool,
    nulls_first: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Encode a single numeric/timestamp/bool vector into globally comparable `(null_rank, u64)`.

    Returns `(null_rank: uint8, key: uint64, has_nulls: bool)`.
    """
    n = len(vec)
    null_mask = vec.null_mask
    has_nulls = null_mask is not None

    if vec.dtype in (DataType.INT64, DataType.TIMESTAMP):
        u = _encode_int64_uint64(vec.data)
        key = u if ascending else ~u
    elif vec.dtype is DataType.FLOAT64:
        u = _encode_float64_uint64(vec.data)
        key = u if ascending else ~u
    elif vec.dtype is DataType.BOOL:
        u = vec.data.astype(np.uint64, copy=False)
        key = u if ascending else (np.uint64(1) - u)
    else:
        raise ExecutionError(f"Type {vec.dtype} does not support single-key fast encoding")

    if has_nulls:
        assert null_mask is not None
        key = np.where(null_mask, np.uint64(0), key)
        null_rank = (~null_mask if nulls_first else null_mask).astype(np.uint8, copy=False)
    else:
        fill = np.uint8(1) if nulls_first else np.uint8(0)
        null_rank = np.full(n, fill, dtype=np.uint8)
    return null_rank, key, has_nulls


def compute_sort_order(
    chunk: DataChunk,
    order_by: list[OrderByItem],
    eval_fn: Callable[[Expr, DataChunk], ColumnVector],
) -> np.ndarray:
    """Compute stable row permutation indices sorting `chunk` according to `order_by`."""
    mat = chunk.materialize() if chunk.selection is not None else chunk
    n = mat.num_rows
    if n == 0:
        return np.empty(0, dtype=np.intp)
    if not order_by:
        return np.arange(n, dtype=np.intp)

    keys: list[np.ndarray] = []
    for item in order_by:
        vec = eval_fn(item.expr, mat)
        nulls_first = _effective_nulls_first(item)
        keys.extend(_encode_sort_key_components(vec, item.ascending, nulls_first))

    if n == 1:
        return np.array([0], dtype=np.intp)
    if len(keys) == 1:
        return np.argsort(keys[0], kind="stable").astype(np.intp, copy=False)
    # np.lexsort uses the LAST key as the primary sort key
    return np.lexsort(tuple(reversed(keys))).astype(np.intp, copy=False)


def _take_chunk(chunk: DataChunk, indices: np.ndarray) -> DataChunk:
    """Materialize a new DataChunk by gathering `indices` from every column."""
    idx = np.asarray(indices, dtype=np.intp)
    return DataChunk(
        columns={name: chunk.columns[name].take(idx) for name in chunk.column_names},
        column_names=list(chunk.column_names),
    )


def _yield_sliced(
    chunk: DataChunk,
    chunk_size: int,
    stats: OperatorStats | None,
) -> Iterator[DataChunk]:
    """Yield `chunk` in slices of at most `chunk_size` rows, updating stats."""
    n = chunk.num_rows
    for start in range(0, n, chunk_size):
        length = min(chunk_size, n - start)
        out = chunk.slice(start, length)
        if stats is not None:
            stats.rows_out += out.num_rows
            stats.chunks_out += 1
        yield out


def _argpartition_top_k_uint64(u: np.ndarray, k: int) -> np.ndarray:
    """Return stably sorted indices of the `k` smallest elements in uint64 array `u`.

    Uses `np.argpartition` for `O(N + K log K)` complexity while guaranteeing exact
    tie-breaking equivalence with `np.argsort(u, kind="stable")[:k]`.
    """
    n = len(u)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp)
    if k >= n:
        return np.argsort(u, kind="stable").astype(np.intp, copy=False)

    part = np.argpartition(u, k - 1)
    thresh = u[part[k - 1]]
    lt = np.flatnonzero(u < thresh)
    rem = k - len(lt)
    if rem > 0:
        eq = np.flatnonzero(u == thresh)[:rem]
        top_idx = np.concatenate((lt, eq))
    else:
        top_idx = lt
    order = np.argsort(u[top_idx], kind="stable")
    return top_idx[order].astype(np.intp, copy=False)


def _select_top_k_single_key(
    null_rank: np.ndarray,
    key: np.ndarray,
    k: int,
    nulls_first: bool,
    has_nulls: bool,
) -> np.ndarray:
    """Return stably sorted indices of the top `k` rows for a single `(null_rank, key)`."""
    n = len(key)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp)

    if not has_nulls:
        return _argpartition_top_k_uint64(key, k)

    zero_idx = np.flatnonzero(null_rank == 0)
    n0 = len(zero_idx)

    if n0 >= k:
        if nulls_first:
            # rank 0 are NULLs, all equal -> first k in original order
            return zero_idx[:k].astype(np.intp, copy=False)
        sel = _argpartition_top_k_uint64(key[zero_idx], k)
        return zero_idx[sel].astype(np.intp, copy=False)

    # Need all of zero_idx plus rem = min(k - n0, n1) from one_idx
    if n0 > 0:
        if nulls_first:
            first_part = zero_idx.astype(np.intp, copy=False)
        else:
            first_part = zero_idx[np.argsort(key[zero_idx], kind="stable")].astype(
                np.intp, copy=False
            )
    else:
        first_part = np.empty(0, dtype=np.intp)

    one_idx = np.flatnonzero(null_rank == 1)
    rem = min(k - n0, len(one_idx))
    if rem <= 0:
        return first_part

    if nulls_first:
        # rank 1 are non-nulls
        sel = _argpartition_top_k_uint64(key[one_idx], rem)
        second_part = one_idx[sel].astype(np.intp, copy=False)
    else:
        # rank 1 are NULLs, all equal -> first rem in original order
        second_part = one_idx[:rem].astype(np.intp, copy=False)

    if len(first_part) == 0:
        return second_part
    return np.concatenate((first_part, second_part))


class SortOperator:
    """Vectorized full sort using rank encoding + `np.lexsort`."""

    def __init__(
        self,
        order_by: list[OrderByItem],
        eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        stats: OperatorStats | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ExecutionError(f"chunk_size must be positive, got {chunk_size}")
        self.order_by = list(order_by)
        self.eval_fn = _resolve_eval_fn(eval_fn)
        self.chunk_size = chunk_size
        self.stats = stats

    def execute(self, chunks: Iterable[DataChunk]) -> Iterator[DataChunk]:
        t0 = time.perf_counter()
        collected: list[DataChunk] = []
        rows_in = 0
        for chunk in chunks:
            mat = chunk.materialize() if chunk.selection is not None else chunk
            if mat.num_rows > 0:
                rows_in += mat.num_rows
                collected.append(mat)

        if self.stats is not None:
            self.stats.rows_in += rows_in

        if not collected:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return

        full = DataChunk.concat(collected)
        order = compute_sort_order(full, self.order_by, self.eval_fn)
        n = len(order)

        if self.stats is not None:
            self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0

        for start in range(0, n, self.chunk_size):
            t_slice = time.perf_counter()
            idx = order[start : start + self.chunk_size]
            out = _take_chunk(full, idx)
            if self.stats is not None:
                self.stats.rows_out += out.num_rows
                self.stats.chunks_out += 1
                self.stats.elapsed_ms += (time.perf_counter() - t_slice) * 1000.0
            yield out


class TopNOperator:
    """Bounded streaming Top-N operator with `np.argpartition` single-key fast path."""

    def __init__(
        self,
        order_by: list[OrderByItem],
        limit: int,
        offset: int = 0,
        eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        stats: OperatorStats | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ExecutionError(f"chunk_size must be positive, got {chunk_size}")
        if limit < 0:
            raise ExecutionError(f"LIMIT must be non-negative, got {limit}")
        if offset < 0:
            raise ExecutionError(f"OFFSET must be non-negative, got {offset}")
        self.order_by = list(order_by)
        self.limit = limit
        self.offset = offset
        self.eval_fn = _resolve_eval_fn(eval_fn)
        self.chunk_size = chunk_size
        self.stats = stats

    def execute(self, chunks: Iterable[DataChunk]) -> Iterator[DataChunk]:
        t0 = time.perf_counter()
        if self.limit == 0:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return

        k = self.limit + self.offset

        if not self.order_by:
            yield from self._execute_unordered(chunks, k, t0)
            return

        if len(self.order_by) == 1:
            yield from self._execute_single_or_fallback(chunks, k, t0)
            return

        yield from self._execute_multi_key(chunks, k, t0)

    def _execute_unordered(
        self,
        chunks: Iterable[DataChunk],
        k: int,
        t0: float,
    ) -> Iterator[DataChunk]:
        collected: list[DataChunk] = []
        taken = 0
        rows_in = 0
        for chunk in chunks:
            mat = chunk.materialize() if chunk.selection is not None else chunk
            if mat.num_rows == 0:
                continue
            rows_in += mat.num_rows
            need = k - taken
            if need <= 0:
                break
            if mat.num_rows > need:
                collected.append(mat.slice(0, need))
                taken += need
                break
            collected.append(mat)
            taken += mat.num_rows

        if self.stats is not None:
            self.stats.rows_in += rows_in

        if not collected or taken <= self.offset:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return

        full = DataChunk.concat(collected)
        result = full.slice(self.offset, min(self.limit, full.num_rows - self.offset))
        if self.stats is not None:
            self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        yield from _yield_sliced(result, self.chunk_size, self.stats)

    def _execute_single_or_fallback(
        self,
        chunks: Iterable[DataChunk],
        k: int,
        t0: float,
    ) -> Iterator[DataChunk]:
        item = self.order_by[0]
        nulls_first = _effective_nulls_first(item)
        it = iter(chunks)

        # Find first non-empty chunk to inspect key dtype
        first_chunk: DataChunk | None = None
        rows_in = 0
        for chunk in it:
            mat = chunk.materialize() if chunk.selection is not None else chunk
            if mat.num_rows > 0:
                rows_in += mat.num_rows
                first_chunk = mat
                break

        if first_chunk is None:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return

        first_key_vec = self.eval_fn(item.expr, first_chunk)
        if first_key_vec.dtype not in _SINGLE_KEY_FAST_TYPES:
            # Delegate strings to bounded multi-key path (passing first_chunk back)
            def _replay() -> Iterator[DataChunk]:
                yield first_chunk
                yield from it

            yield from self._execute_multi_key(_replay(), k, t0)
            return

        if self.stats is not None:
            self.stats.extra["algorithm"] = "argpartition"

        # Fast path: globally comparable (null_rank, u64) with argpartition + cutoff pruning
        nr0, u0, has_n0 = _encode_single_fast_key(first_key_vec, item.ascending, nulls_first)
        sel0 = _select_top_k_single_key(nr0, u0, k, nulls_first, has_n0)
        acc = _take_chunk(first_chunk, sel0)
        acc_nr = nr0[sel0]
        acc_u = u0[sel0]
        acc_has_nulls = has_n0 and bool(
            np.any(acc_nr == (0 if nulls_first else 1))
        )

        for chunk in it:
            mat = chunk.materialize() if chunk.selection is not None else chunk
            if mat.num_rows == 0:
                continue
            rows_in += mat.num_rows

            key_vec = self.eval_fn(item.expr, mat)
            c_nr, c_u, c_has_nulls = _encode_single_fast_key(
                key_vec, item.ascending, nulls_first
            )

            if len(acc_u) == k:
                # Earlier rows in acc win ties, so a new row can only enter if strictly better
                cut_nr = acc_nr[-1]
                cut_u = acc_u[-1]
                if not acc_has_nulls and not c_has_nulls:
                    beats = c_u < cut_u
                else:
                    beats = (c_nr < cut_nr) | ((c_nr == cut_nr) & (c_u < cut_u))
                if not np.any(beats):
                    continue
                cand = np.flatnonzero(beats)
                if len(cand) > k:
                    # Prune candidate indices to top k BEFORE gathering payload columns
                    sub = _select_top_k_single_key(
                        c_nr[cand], c_u[cand], k, nulls_first, c_has_nulls
                    )
                    cand = cand[sub]
                cand_chunk = _take_chunk(mat, cand)
                c_nr = c_nr[cand]
                c_u = c_u[cand]
            else:
                if mat.num_rows > k:
                    sub = _select_top_k_single_key(c_nr, c_u, k, nulls_first, c_has_nulls)
                    cand_chunk = _take_chunk(mat, sub)
                    c_nr = c_nr[sub]
                    c_u = c_u[sub]
                else:
                    cand_chunk = mat

            merged = DataChunk.concat([acc, cand_chunk])
            m_nr = np.concatenate((acc_nr, c_nr))
            m_u = np.concatenate((acc_u, c_u))
            m_has_nulls = acc_has_nulls or c_has_nulls
            sel = _select_top_k_single_key(m_nr, m_u, k, nulls_first, m_has_nulls)
            acc = _take_chunk(merged, sel)
            acc_nr = m_nr[sel]
            acc_u = m_u[sel]
            acc_has_nulls = m_has_nulls and bool(
                np.any(acc_nr == (0 if nulls_first else 1))
            )

        if self.stats is not None:
            self.stats.rows_in += rows_in

        if acc.num_rows <= self.offset:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return

        result = acc.slice(self.offset, min(self.limit, acc.num_rows - self.offset))
        if self.stats is not None:
            self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        yield from _yield_sliced(result, self.chunk_size, self.stats)

    def _execute_multi_key(
        self,
        chunks: Iterable[DataChunk],
        k: int,
        t0: float,
    ) -> Iterator[DataChunk]:
        if self.stats is not None:
            self.stats.extra["algorithm"] = "multi_key"

        acc: DataChunk | None = None
        pending: list[DataChunk] = []
        pending_rows = 0
        flush_threshold = max(2 * k, self.chunk_size)
        rows_in = 0

        def _compact() -> None:
            nonlocal acc, pending, pending_rows
            parts = ([acc] if acc is not None else []) + pending
            pending = []
            pending_rows = 0
            if not parts:
                return
            merged = DataChunk.concat(parts)
            order = compute_sort_order(merged, self.order_by, self.eval_fn)
            if len(order) > k:
                order = order[:k]
            acc = _take_chunk(merged, order)

        for chunk in chunks:
            mat = chunk.materialize() if chunk.selection is not None else chunk
            if mat.num_rows == 0:
                continue
            rows_in += mat.num_rows
            if mat.num_rows > k:
                order = compute_sort_order(mat, self.order_by, self.eval_fn)[:k]
                mat = _take_chunk(mat, order)
            pending.append(mat)
            pending_rows += mat.num_rows
            if pending_rows + (acc.num_rows if acc is not None else 0) >= flush_threshold:
                _compact()

        if pending:
            _compact()

        if self.stats is not None:
            self.stats.rows_in += rows_in

        if acc is None or acc.num_rows <= self.offset:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return

        result = acc.slice(self.offset, min(self.limit, acc.num_rows - self.offset))
        if self.stats is not None:
            self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        yield from _yield_sliced(result, self.chunk_size, self.stats)


@dataclass
class _WindowPartitioning:
    """Cached partition/order layout for windows sharing the same (PARTITION BY, ORDER BY)."""

    perm: np.ndarray
    has_order_by: bool
    part_starts: np.ndarray
    part_ends: np.ndarray
    part_id: np.ndarray
    peer_starts: np.ndarray
    peer_ends: np.ndarray
    peer_id: np.ndarray
    part_peer_starts: np.ndarray
    part_peer_ends: np.ndarray


def _build_window_partitioning(
    chunk: DataChunk,
    partition_by: tuple[Expr, ...],
    order_by: tuple[OrderByItem, ...],
    eval_fn: Callable[[Expr, DataChunk], ColumnVector],
) -> _WindowPartitioning:
    n = chunk.num_rows
    part_keys: list[np.ndarray] = []
    for p_expr in partition_by:
        vec = eval_fn(p_expr, chunk)
        part_keys.extend(_encode_sort_key_components(vec, ascending=True, nulls_first=False))

    order_keys: list[np.ndarray] = []
    for item in order_by:
        vec = eval_fn(item.expr, chunk)
        nulls_first = _effective_nulls_first(item)
        order_keys.extend(_encode_sort_key_components(vec, item.ascending, nulls_first))

    all_keys = part_keys + order_keys
    if not all_keys or n <= 1:
        perm = np.arange(n, dtype=np.intp)
    elif len(all_keys) == 1:
        perm = np.argsort(all_keys[0], kind="stable").astype(np.intp, copy=False)
    else:
        perm = np.lexsort(tuple(reversed(all_keys))).astype(np.intp, copy=False)

    # Partition boundaries in sorted order
    if not part_keys or n <= 1:
        part_diff = np.zeros(max(n - 1, 0), dtype=np.bool_)
        part_starts = np.array([0], dtype=np.intp) if n > 0 else np.empty(0, dtype=np.intp)
        part_ends = np.array([n], dtype=np.intp) if n > 0 else np.empty(0, dtype=np.intp)
        part_id = np.zeros(n, dtype=np.intp)
    else:
        part_diff = np.zeros(n - 1, dtype=np.bool_)
        for arr in part_keys:
            arr_s = arr[perm]
            part_diff |= arr_s[1:] != arr_s[:-1]
        splits = np.flatnonzero(part_diff) + 1
        part_starts = np.concatenate((np.array([0], dtype=np.intp), splits))
        part_ends = np.concatenate((splits, np.array([n], dtype=np.intp)))
        is_part_start = np.zeros(n, dtype=np.bool_)
        is_part_start[part_starts] = True
        part_id = (np.cumsum(is_part_start) - 1).astype(np.intp, copy=False)

    # Peer group boundaries in sorted order
    has_order_by = len(order_by) > 0
    if not has_order_by:
        peer_starts = part_starts
        peer_ends = part_ends
        peer_id = part_id
        num_parts = len(part_starts)
        part_peer_starts = np.arange(num_parts, dtype=np.intp)
        part_peer_ends = part_peer_starts + 1
    elif n <= 1:
        peer_starts = part_starts
        peer_ends = part_ends
        peer_id = part_id
        num_parts = len(part_starts)
        part_peer_starts = np.arange(num_parts, dtype=np.intp)
        part_peer_ends = part_peer_starts + 1
    else:
        peer_diff = part_diff.copy()
        for arr in order_keys:
            arr_s = arr[perm]
            peer_diff |= arr_s[1:] != arr_s[:-1]
        p_splits = np.flatnonzero(peer_diff) + 1
        peer_starts = np.concatenate((np.array([0], dtype=np.intp), p_splits))
        peer_ends = np.concatenate((p_splits, np.array([n], dtype=np.intp)))
        is_peer_start = np.zeros(n, dtype=np.bool_)
        is_peer_start[peer_starts] = True
        peer_id = (np.cumsum(is_peer_start) - 1).astype(np.intp, copy=False)
        part_peer_starts = peer_id[part_starts]
        part_peer_ends = np.concatenate(
            (part_peer_starts[1:], np.array([len(peer_starts)], dtype=np.intp))
        )

    return _WindowPartitioning(
        perm=perm,
        has_order_by=has_order_by,
        part_starts=part_starts,
        part_ends=part_ends,
        part_id=part_id,
        peer_starts=peer_starts,
        peer_ends=peer_ends,
        peer_id=peer_id,
        part_peer_starts=part_peer_starts,
        part_peer_ends=part_peer_ends,
    )


def _scatter_vector(
    sorted_data: np.ndarray,
    sorted_nulls: np.ndarray | None,
    perm: np.ndarray,
    dtype: DataType,
) -> ColumnVector:
    """Scatter sorted-order results back to original input row order."""
    n = len(perm)
    out_data = np.empty(n, dtype=sorted_data.dtype)
    out_data[perm] = sorted_data
    out_nulls: np.ndarray | None = None
    if sorted_nulls is not None and bool(np.any(sorted_nulls)):
        out_nulls = np.empty(n, dtype=np.bool_)
        out_nulls[perm] = sorted_nulls
    return ColumnVector(dtype=dtype, data=out_data, null_mask=out_nulls)


def _segmented_peer_accumulate(
    peer_vals: np.ndarray,
    ufunc: np.ufunc,
    part_peer_starts: np.ndarray,
    part_peer_ends: np.ndarray,
) -> np.ndarray:
    """Apply `ufunc.accumulate` independently within each partition in peer space."""
    if len(part_peer_starts) <= 1:
        return ufunc.accumulate(peer_vals)
    out = peer_vals.copy()
    multi = np.flatnonzero((part_peer_ends - part_peer_starts) > 1)
    for idx in multi:
        s = int(part_peer_starts[idx])
        e = int(part_peer_ends[idx])
        out[s:e] = ufunc.accumulate(peer_vals[s:e])
    return out


def _eval_window_call(
    chunk: DataChunk,
    win_call: WindowCall,
    part: _WindowPartitioning,
    eval_fn: Callable[[Expr, DataChunk], ColumnVector],
) -> ColumnVector:
    n = chunk.num_rows
    func = win_call.func.upper()
    perm = part.perm

    if func == "ROW_NUMBER":
        row_nums = np.arange(n, dtype=np.int64) - part.part_starts[part.part_id] + 1
        return _scatter_vector(row_nums, None, perm, DataType.INT64)

    if func == "RANK":
        if not part.has_order_by:
            return ColumnVector(dtype=DataType.INT64, data=np.ones(n, dtype=np.int64))
        ranks = (part.peer_starts[part.peer_id] - part.part_starts[part.part_id] + 1).astype(
            np.int64, copy=False
        )
        return _scatter_vector(ranks, None, perm, DataType.INT64)

    if func == "DENSE_RANK":
        if not part.has_order_by:
            return ColumnVector(dtype=DataType.INT64, data=np.ones(n, dtype=np.int64))
        part_base_peer = part.peer_id[part.part_starts]
        dranks = (part.peer_id - part_base_peer[part.part_id] + 1).astype(
            np.int64, copy=False
        )
        return _scatter_vector(dranks, None, perm, DataType.INT64)

    if func == "COUNT":
        is_star = len(win_call.args) == 0 or isinstance(win_call.args[0], Star)
        if is_star:
            if not part.has_order_by:
                counts = (part.part_ends - part.part_starts)[part.part_id].astype(
                    np.int64, copy=False
                )
            else:
                counts = (
                    part.peer_ends[part.peer_id] - part.part_starts[part.part_id]
                ).astype(np.int64, copy=False)
            return _scatter_vector(counts, None, perm, DataType.INT64)

        val_vec = eval_fn(win_call.args[0], chunk)
        valid_s = val_vec.non_null_mask()[perm].astype(np.int64, copy=False)
        if not part.has_order_by:
            part_cnts = np.add.reduceat(valid_s, part.part_starts)
            counts = part_cnts[part.part_id]
        else:
            cs = np.empty(n + 1, dtype=np.int64)
            cs[0] = 0
            np.cumsum(valid_s, out=cs[1:])
            counts = cs[part.peer_ends[part.peer_id]] - cs[part.part_starts[part.part_id]]
        return _scatter_vector(counts, None, perm, DataType.INT64)

    if func in ("SUM", "AVG"):
        if len(win_call.args) != 1:
            raise ExecutionError(f"{func} window function requires exactly 1 argument")
        val_vec = eval_fn(win_call.args[0], chunk)
        if val_vec.dtype not in (DataType.INT64, DataType.FLOAT64, DataType.BOOL):
            raise ExecutionError(f"{func} window function does not support {val_vec.dtype}")

        want_float = func == "AVG" or val_vec.dtype is DataType.FLOAT64
        out_dtype = DataType.FLOAT64 if want_float else DataType.INT64
        np_dt = np.float64 if want_float else np.int64

        valid_s = val_vec.non_null_mask()[perm]
        raw_s = val_vec.data[perm].astype(np_dt, copy=False)
        clean_s = np.where(valid_s, raw_s, np_dt(0))
        valid_i64 = valid_s.astype(np.int64, copy=False)

        if not part.has_order_by:
            part_sums = np.add.reduceat(clean_s, part.part_starts)
            part_cnts = np.add.reduceat(valid_i64, part.part_starts)
            sums_s = part_sums[part.part_id]
            cnts_s = part_cnts[part.part_id]
        else:
            cnt_cs = np.empty(n + 1, dtype=np.int64)
            cnt_cs[0] = 0
            np.cumsum(valid_i64, out=cnt_cs[1:])
            cnts_s = (
                cnt_cs[part.peer_ends[part.peer_id]] - cnt_cs[part.part_starts[part.part_id]]
            )

            if not want_float:
                sum_cs = np.empty(n + 1, dtype=np.int64)
                sum_cs[0] = 0
                np.cumsum(clean_s, out=sum_cs[1:])
                sums_s = (
                    sum_cs[part.peer_ends[part.peer_id]]
                    - sum_cs[part.part_starts[part.part_id]]
                )
            else:
                # Per-partition cumsum in peer space prevents cross-partition float cancellation
                peer_sums = np.add.reduceat(clean_s, part.peer_starts)
                acc_peer = _segmented_peer_accumulate(
                    peer_sums, np.add, part.part_peer_starts, part.part_peer_ends
                )
                sums_s = acc_peer[part.peer_id]

        nulls_s = cnts_s == 0
        if func == "SUM":
            res_s = np.where(nulls_s, np_dt(0), sums_s)
            return _scatter_vector(res_s, nulls_s, perm, out_dtype)

        safe_cnts = np.where(nulls_s, np.int64(1), cnts_s)
        avg_s = np.where(nulls_s, 0.0, sums_s / safe_cnts)
        return _scatter_vector(avg_s, nulls_s, perm, DataType.FLOAT64)

    if func in ("MIN", "MAX"):
        if len(win_call.args) != 1:
            raise ExecutionError(f"{func} window function requires exactly 1 argument")
        val_vec = eval_fn(win_call.args[0], chunk)
        return _eval_window_minmax(val_vec, is_min=(func == "MIN"), part=part)

    raise ExecutionError(f"Unsupported window function: {win_call.func}")


def _eval_window_minmax(
    val_vec: ColumnVector,
    is_min: bool,
    part: _WindowPartitioning,
) -> ColumnVector:
    n = len(val_vec)
    perm = part.perm
    valid_s = val_vec.non_null_mask()[perm]
    valid_i64 = valid_s.astype(np.int64, copy=False)
    ufunc = np.minimum if is_min else np.maximum

    if not part.has_order_by:
        cnts_s = np.add.reduceat(valid_i64, part.part_starts)[part.part_id]
    else:
        cnt_cs = np.empty(n + 1, dtype=np.int64)
        cnt_cs[0] = 0
        np.cumsum(valid_i64, out=cnt_cs[1:])
        cnts_s = (
            cnt_cs[part.peer_ends[part.peer_id]] - cnt_cs[part.part_starts[part.part_id]]
        )
    nulls_s = cnts_s == 0

    def _run_reduce_or_running(filled: np.ndarray) -> np.ndarray:
        if not part.has_order_by:
            return ufunc.reduceat(filled, part.part_starts)[part.part_id]
        peer_vals = ufunc.reduceat(filled, part.peer_starts)
        acc_peer = _segmented_peer_accumulate(
            peer_vals, ufunc, part.part_peer_starts, part.part_peer_ends
        )
        return acc_peer[part.peer_id]

    if val_vec.dtype in (DataType.INT64, DataType.TIMESTAMP):
        raw_s = val_vec.data[perm].astype(np.int64, copy=False)
        sentinel = np.iinfo(np.int64).max if is_min else np.iinfo(np.int64).min
        filled = np.where(valid_s, raw_s, np.int64(sentinel))
        res_s = _run_reduce_or_running(filled)
        res_s = np.where(nulls_s, np.int64(0), res_s)
        return _scatter_vector(res_s, nulls_s, perm, val_vec.dtype)

    if val_vec.dtype is DataType.FLOAT64:
        raw_s = val_vec.data[perm].astype(np.float64, copy=False)
        u_s = _encode_float64_uint64(raw_s)
        sentinel_u = _U64_MIN_SENTINEL if is_min else _U64_MAX_SENTINEL
        filled_u = np.where(valid_s, u_s, sentinel_u)
        res_u = _run_reduce_or_running(filled_u)
        res_f = _decode_float64_uint64(res_u)
        res_f = np.where(nulls_s, 0.0, res_f)
        return _scatter_vector(res_f, nulls_s, perm, DataType.FLOAT64)

    if val_vec.dtype is DataType.BOOL:
        raw_s = val_vec.data[perm].astype(np.bool_, copy=False)
        sentinel_b = True if is_min else False
        filled_b = np.where(valid_s, raw_s, sentinel_b)
        res_b = _run_reduce_or_running(filled_b)
        res_b = np.where(nulls_s, False, res_b)
        return _scatter_vector(res_b, nulls_s, perm, DataType.BOOL)

    if val_vec.dtype is DataType.STRING:
        ranks, uniq = _encode_string_ranks(val_vec)
        if len(uniq) == 0:
            return ColumnVector.constant(None, DataType.STRING, n)
        ranks_s = ranks[perm]
        sentinel_r = np.int64(len(uniq)) if is_min else np.int64(-1)
        filled_r = np.where(valid_s, ranks_s, sentinel_r)
        res_r = _run_reduce_or_running(filled_r)
        safe_r = np.where(nulls_s, np.int64(0), res_r)
        res_str = uniq[safe_r]
        if bool(np.any(nulls_s)):
            res_str = np.where(nulls_s, "", res_str)
        return _scatter_vector(res_str, nulls_s, perm, DataType.STRING)

    raise ExecutionError(f"MIN/MAX window function does not support {val_vec.dtype}")


class WindowOperator:
    """Vectorized window function operator supporting PARTITION BY, ORDER BY, and peer frames."""

    def __init__(
        self,
        windows: list[tuple[WindowCall, str]],
        eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        stats: OperatorStats | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ExecutionError(f"chunk_size must be positive, got {chunk_size}")
        self.windows = list(windows)
        self.eval_fn = _resolve_eval_fn(eval_fn)
        self.chunk_size = chunk_size
        self.stats = stats

    def execute(self, chunks: Iterable[DataChunk]) -> Iterator[DataChunk]:
        t0 = time.perf_counter()
        collected: list[DataChunk] = []
        rows_in = 0
        for chunk in chunks:
            mat = chunk.materialize() if chunk.selection is not None else chunk
            if mat.num_rows > 0:
                rows_in += mat.num_rows
                collected.append(mat)

        if self.stats is not None:
            self.stats.rows_in += rows_in

        if not collected:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            return

        full = DataChunk.concat(collected)
        if not self.windows:
            if self.stats is not None:
                self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            yield from _yield_sliced(full, self.chunk_size, self.stats)
            return

        out_cols = dict(full.columns)
        out_names = list(full.column_names)
        cache: dict[tuple[tuple[Expr, ...], tuple[OrderByItem, ...]], _WindowPartitioning] = {}

        for win_call, output_name in self.windows:
            p_by = tuple(win_call.partition_by)
            o_by = tuple(win_call.order_by)
            spec_key = (p_by, o_by)
            try:
                part = cache.get(spec_key)
            except TypeError:
                part = None
                spec_key = None  # type: ignore[assignment]
            if part is None:
                part = _build_window_partitioning(full, p_by, o_by, self.eval_fn)
                if spec_key is not None:
                    cache[spec_key] = part
            vec = _eval_window_call(full, win_call, part, self.eval_fn)
            if output_name not in out_cols:
                out_names.append(output_name)
            out_cols[output_name] = vec

        result = DataChunk(columns=out_cols, column_names=out_names)
        if self.stats is not None:
            self.stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
        yield from _yield_sliced(result, self.chunk_size, self.stats)


def execute_sort(
    chunks: Iterable[DataChunk],
    order_by: list[OrderByItem],
    eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk]:
    """Execute a vectorized sort over input chunks."""
    return SortOperator(
        order_by=order_by,
        eval_fn=eval_fn,
        chunk_size=chunk_size,
        stats=stats,
    ).execute(chunks)


def execute_topn(
    chunks: Iterable[DataChunk],
    order_by: list[OrderByItem],
    limit: int,
    offset: int = 0,
    eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk]:
    """Execute a bounded streaming Top-N over input chunks."""
    return TopNOperator(
        order_by=order_by,
        limit=limit,
        offset=offset,
        eval_fn=eval_fn,
        chunk_size=chunk_size,
        stats=stats,
    ).execute(chunks)


def execute_window(
    chunks: Iterable[DataChunk],
    windows: list[tuple[WindowCall, str]],
    eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk]:
    """Execute one or more window functions and append their output columns."""
    return WindowOperator(
        windows=windows,
        eval_fn=eval_fn,
        chunk_size=chunk_size,
        stats=stats,
    ).execute(chunks)
