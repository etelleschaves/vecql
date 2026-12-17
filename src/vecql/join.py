"""Vectorized hash join operator with build-side selection and CSR bucketed hash table."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from vecql.ast import Expr
from vecql.types import (
    DEFAULT_CHUNK_SIZE,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
)

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_SPLITMIX_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C2 = np.uint64(0x94D049BB133111EB)
_COMBINE_MAGIC = np.uint64(0x9E3779B97F4A7C15)
_SAFE_FLOAT_INT_LIMIT = 4611686018427387904.0  # 2**62 (exact in float64 & fits in int64)

_SUPPORTED_JOIN_TYPES = frozenset({"INNER", "LEFT", "RIGHT", "SEMI", "ANTI", "CROSS"})


def _normalize_join_type(join_type: str) -> str:
    jt = join_type.upper().strip()
    aliases = {
        "INNER JOIN": "INNER",
        "LEFT OUTER": "LEFT",
        "LEFT JOIN": "LEFT",
        "LEFT OUTER JOIN": "LEFT",
        "RIGHT OUTER": "RIGHT",
        "RIGHT JOIN": "RIGHT",
        "RIGHT OUTER JOIN": "RIGHT",
        "LEFT SEMI": "SEMI",
        "LEFT ANTI": "ANTI",
        "CROSS JOIN": "CROSS",
    }
    jt = aliases.get(jt, jt)
    if jt not in _SUPPORTED_JOIN_TYPES:
        raise ExecutionError(
            f"Unsupported join type '{join_type}'. Supported: {sorted(_SUPPORTED_JOIN_TYPES)}"
        )
    return jt


def _mix64(x: np.ndarray) -> np.ndarray:
    """Vectorized splitmix64 finalizer producing well-distributed uint64 hashes."""
    with np.errstate(over="ignore"):
        h = np.array(x, dtype=np.uint64, copy=True)
        h ^= h >> np.uint64(30)
        h *= _SPLITMIX_C1
        h ^= h >> np.uint64(27)
        h *= _SPLITMIX_C2
        h ^= h >> np.uint64(31)
    return h


def _hash_string_array(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    py_vals = arr.tolist()
    raw = np.fromiter(
        (hash(v) & _U64_MASK for v in py_vals),
        dtype=np.uint64,
        count=n,
    )
    return _mix64(raw)


def _hash_single_vector(vec: ColumnVector) -> np.ndarray:
    n = len(vec)
    if n == 0:
        return np.empty(0, dtype=np.uint64)

    if vec.dtype in (DataType.INT64, DataType.TIMESTAMP):
        raw = vec.data.astype(np.int64, copy=False).view(np.uint64)
        return _mix64(raw)

    if vec.dtype is DataType.FLOAT64:
        f = vec.data.astype(np.float64, copy=False)
        # Normalize -0.0 to +0.0 so -0.0 and +0.0 hash identically.
        f_norm = np.where(f == 0.0, 0.0, f)
        raw_u64 = f_norm.view(np.uint64)
        # Hash exact integer float64 values using their int64 bit representation so
        # INT64(1) and FLOAT64(1.0) hash identically without needing a separate cast.
        is_exact_int = (
            np.isfinite(f_norm)
            & (np.trunc(f_norm) == f_norm)
            & (f_norm >= -_SAFE_FLOAT_INT_LIMIT)
            & (f_norm <= _SAFE_FLOAT_INT_LIMIT)
        )
        if np.any(is_exact_int):
            safe_f = np.where(is_exact_int, f_norm, 0.0)
            int_u64 = safe_f.astype(np.int64).view(np.uint64)
            bits = np.where(is_exact_int, int_u64, raw_u64)
        else:
            bits = raw_u64
        return _mix64(bits)

    if vec.dtype is DataType.BOOL:
        return _mix64(vec.data.astype(np.uint64, copy=False))

    # STRING (preserve dictionary encoding when available to hash unique entries once)
    if vec.dictionary is not None:
        dict_len = len(vec.dictionary)
        if dict_len == 0:
            return np.zeros(n, dtype=np.uint64)
        dict_hashes = _hash_string_array(vec.dictionary)
        codes = vec.data
        if vec.null_mask is not None:
            codes = np.where(vec.null_mask, 0, codes)
        return dict_hashes[codes]

    return _hash_string_array(vec.data)


def hash_key_columns(vectors: list[ColumnVector]) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized 64-bit hashes and a combined non-null validity mask.

    Returns `(hashes_uint64, valid_mask_bool)` where `valid_mask[i]` is `False`
    if ANY join key column is NULL on row `i` (enforcing SQL `NULL != NULL`).
    """
    if not vectors:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.bool_)

    n = len(vectors[0])
    for vec in vectors[1:]:
        if len(vec) != n:
            raise ExecutionError(
                f"Join key vectors have mismatched lengths: {n} vs {len(vec)}"
            )

    if n == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.bool_)

    valid_mask = np.ones(n, dtype=np.bool_)
    any_nulls = False
    for vec in vectors:
        if vec.null_mask is not None:
            valid_mask &= ~vec.null_mask
            any_nulls = True

    combined = _hash_single_vector(vectors[0])
    for vec in vectors[1:]:
        h = _hash_single_vector(vec)
        with np.errstate(over="ignore"):
            combined = _mix64(
                combined
                ^ (
                    h
                    + _COMBINE_MAGIC
                    + (combined << np.uint64(6))
                    + (combined >> np.uint64(2))
                )
            )

    if any_nulls:
        combined = np.where(valid_mask, combined, np.uint64(0))

    return combined, valid_mask


@dataclass
class _CSRHashTable:
    """Vectorized CSR-bucketed hash table built purely with NumPy array ops."""

    num_buckets: int
    mask: np.uint64
    bucket_offsets: np.ndarray  # int32[num_buckets + 1]
    bucket_counts: np.ndarray  # int32[num_buckets]
    sorted_build_rows: np.ndarray  # int32[n_valid]
    sorted_build_hashes: np.ndarray  # uint64[n_valid]
    key_vectors: list[ColumnVector]
    n_valid: int


def _build_hash_table(key_vectors: list[ColumnVector]) -> _CSRHashTable:
    hashes, valid_mask = hash_key_columns(key_vectors)
    n_total = len(hashes)
    if n_total == 0:
        return _CSRHashTable(
            num_buckets=0,
            mask=np.uint64(0),
            bucket_offsets=np.zeros(1, dtype=np.int32),
            bucket_counts=np.zeros(0, dtype=np.int32),
            sorted_build_rows=np.empty(0, dtype=np.int32),
            sorted_build_hashes=np.empty(0, dtype=np.uint64),
            key_vectors=key_vectors,
            n_valid=0,
        )

    if bool(np.all(valid_mask)):
        valid_rows = np.arange(n_total, dtype=np.int32)
        valid_hashes = hashes
    else:
        valid_rows = np.flatnonzero(valid_mask).astype(np.int32)
        valid_hashes = hashes[valid_rows]

    n_valid = len(valid_rows)
    if n_valid == 0:
        return _CSRHashTable(
            num_buckets=0,
            mask=np.uint64(0),
            bucket_offsets=np.zeros(1, dtype=np.int32),
            bucket_counts=np.zeros(0, dtype=np.int32),
            sorted_build_rows=np.empty(0, dtype=np.int32),
            sorted_build_hashes=np.empty(0, dtype=np.uint64),
            key_vectors=key_vectors,
            n_valid=0,
        )

    # Power-of-2 bucket count >= 2 * n_valid for low collision rate (load factor <= 0.5)
    num_buckets = 1 << max(4, (n_valid * 2 - 1).bit_length())
    mask = np.uint64(num_buckets - 1)
    slots = (valid_hashes & mask).astype(np.int32)

    order = np.argsort(slots, kind="stable")
    sorted_slots = slots[order]
    sorted_build_rows = valid_rows[order]
    sorted_build_hashes = valid_hashes[order]

    bucket_counts = np.bincount(sorted_slots, minlength=num_buckets).astype(np.int32, copy=False)
    bucket_offsets = np.empty(num_buckets + 1, dtype=np.int32)
    bucket_offsets[0] = 0
    np.cumsum(bucket_counts, out=bucket_offsets[1:])

    return _CSRHashTable(
        num_buckets=num_buckets,
        mask=mask,
        bucket_offsets=bucket_offsets,
        bucket_counts=bucket_counts,
        sorted_build_rows=sorted_build_rows,
        sorted_build_hashes=sorted_build_hashes,
        key_vectors=key_vectors,
        n_valid=n_valid,
    )


def _promote_to_float64(vec: ColumnVector) -> ColumnVector:
    if vec.dtype is DataType.FLOAT64:
        return vec
    return ColumnVector(
        dtype=DataType.FLOAT64,
        data=vec.data.astype(np.float64),
        null_mask=vec.null_mask,
    )


def _gather_string_values(vec: ColumnVector, idx: np.ndarray) -> np.ndarray:
    if vec.dictionary is not None:
        return vec.dictionary[vec.data[idx]]
    return vec.data[idx]


def _key_pair_equal(
    probe_vec: ColumnVector,
    cand_probe: np.ndarray,
    build_vec: ColumnVector,
    cand_build: np.ndarray,
) -> np.ndarray:
    if len(cand_probe) == 0:
        return np.empty(0, dtype=np.bool_)

    p_dt = probe_vec.dtype
    b_dt = build_vec.dtype

    if p_dt is b_dt:
        if p_dt is DataType.STRING:
            if (
                probe_vec.dictionary is not None
                and build_vec.dictionary is not None
                and probe_vec.dictionary is build_vec.dictionary
            ):
                return np.asarray(
                    probe_vec.data[cand_probe] == build_vec.data[cand_build],
                    dtype=np.bool_,
                )
            p_vals = _gather_string_values(probe_vec, cand_probe)
            b_vals = _gather_string_values(build_vec, cand_build)
            return np.asarray(p_vals == b_vals, dtype=np.bool_)
        return np.asarray(
            probe_vec.data[cand_probe] == build_vec.data[cand_build],
            dtype=np.bool_,
        )

    # Cross-type INT64 / FLOAT64 numeric key promotion
    if p_dt.is_numeric and b_dt.is_numeric:
        p_vals = probe_vec.data[cand_probe].astype(np.float64, copy=False)
        b_vals = build_vec.data[cand_build].astype(np.float64, copy=False)
        return np.asarray(p_vals == b_vals, dtype=np.bool_)

    return np.zeros(len(cand_probe), dtype=np.bool_)


def _filter_candidate_matches(
    cand_probe: np.ndarray,
    cand_build: np.ndarray,
    cand_build_hashes: np.ndarray,
    probe_hashes: np.ndarray,
    probe_keys: list[ColumnVector],
    build_keys: list[ColumnVector],
) -> tuple[np.ndarray, np.ndarray]:
    if len(cand_probe) == 0:
        return cand_probe, cand_build

    # Fast 64-bit hash verification before comparing key payloads
    h_eq = probe_hashes[cand_probe] == cand_build_hashes
    if not bool(np.all(h_eq)):
        cand_probe = cand_probe[h_eq]
        cand_build = cand_build[h_eq]
        if len(cand_probe) == 0:
            return cand_probe, cand_build

    # Vectorized exact key equality across all key columns
    for p_vec, b_vec in zip(probe_keys, build_keys):
        eq = _key_pair_equal(p_vec, cand_probe, b_vec, cand_build)
        if not bool(np.all(eq)):
            cand_probe = cand_probe[eq]
            cand_build = cand_build[eq]
            if len(cand_probe) == 0:
                return cand_probe, cand_build

    return cand_probe, cand_build


def _iter_probe_candidate_batches(
    ht: _CSRHashTable,
    probe_hashes: np.ndarray,
    probe_valid: np.ndarray,
    batch_limit: int,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield bounded `(cand_probe, cand_build, cand_build_hashes)` batches."""
    if ht.n_valid == 0 or len(probe_hashes) == 0:
        return

    if bool(np.all(probe_valid)):
        valid_probe_idx = np.arange(len(probe_hashes), dtype=np.int32)
        valid_probe_hashes = probe_hashes
    else:
        valid_probe_idx = np.flatnonzero(probe_valid).astype(np.int32)
        if len(valid_probe_idx) == 0:
            return
        valid_probe_hashes = probe_hashes[valid_probe_idx]

    p_slots = (valid_probe_hashes & ht.mask).astype(np.int32)
    counts = ht.bucket_counts[p_slots]
    hit_mask = counts > 0
    if not bool(np.any(hit_mask)):
        return

    hit_probe = valid_probe_idx[hit_mask]
    hit_starts = ht.bucket_offsets[p_slots[hit_mask]]
    hit_counts = counts[hit_mask]

    max_count = int(hit_counts.max())
    # Fast path for 1-to-1 / unique build buckets (star-schema hot path)
    if max_count == 1:
        n_hits = len(hit_probe)
        for off in range(0, n_hits, batch_limit):
            end = min(off + batch_limit, n_hits)
            csr_pos = hit_starts[off:end]
            yield (
                hit_probe[off:end],
                ht.sorted_build_rows[csr_pos],
                ht.sorted_build_hashes[csr_pos],
            )
        return

    # General 1-to-many / many-to-many expansion in bounded batches
    n_hits = len(hit_probe)
    cum = np.cumsum(hit_counts, dtype=np.int64)
    pos = 0
    while pos < n_hits:
        c0 = int(hit_counts[pos])
        if c0 >= batch_limit:
            # Single probe row has a huge bucket: stream its CSR slice in bounded chunks
            p_row = int(hit_probe[pos])
            s0 = int(hit_starts[pos])
            for inner_off in range(0, c0, batch_limit):
                sub_len = min(batch_limit, c0 - inner_off)
                csr_pos = np.arange(s0 + inner_off, s0 + inner_off + sub_len, dtype=np.int32)
                yield (
                    np.full(sub_len, p_row, dtype=np.int32),
                    ht.sorted_build_rows[csr_pos],
                    ht.sorted_build_hashes[csr_pos],
                )
            pos += 1
            continue

        base_cum = int(cum[pos - 1]) if pos > 0 else 0
        target = base_cum + batch_limit
        end = int(np.searchsorted(cum, target, side="right"))
        if end <= pos:
            end = pos + 1

        sub_probe = hit_probe[pos:end]
        sub_starts = hit_starts[pos:end]
        sub_counts = hit_counts[pos:end]
        total = int(cum[end - 1]) - base_cum

        group_offsets = np.cumsum(sub_counts, dtype=np.int64) - sub_counts
        cand_probe = np.repeat(sub_probe, sub_counts)
        base = np.repeat(sub_starts.astype(np.int64) - group_offsets, sub_counts)
        csr_pos = base + np.arange(total, dtype=np.int64)

        yield (
            cand_probe,
            ht.sorted_build_rows[csr_pos],
            ht.sorted_build_hashes[csr_pos],
        )
        pos = end


def _resolve_output_names(
    left_names: list[str],
    right_names: list[str],
    right_prefix: str | None = None,
) -> tuple[list[str], list[str]]:
    """Keep left column names as-is; disambiguate colliding right column names."""
    out_left = list(left_names)
    seen_lower = {name.lower() for name in out_left}
    out_right: list[str] = []
    for name in right_names:
        if name.lower() not in seen_lower:
            candidate = name
        else:
            candidate = f"{right_prefix}.{name}" if right_prefix else f"__right_{name}"
            if candidate.lower() in seen_lower:
                suffix = 2
                while f"{candidate}_{suffix}".lower() in seen_lower:
                    suffix += 1
                candidate = f"{candidate}_{suffix}"
        seen_lower.add(candidate.lower())
        out_right.append(candidate)
    return out_left, out_right


def _assemble_joined_chunk(
    left_chunk: DataChunk,
    left_idx: np.ndarray | None,
    right_chunk: DataChunk,
    right_idx: np.ndarray | None,
    out_left_names: list[str],
    out_right_names: list[str],
    include_right: bool = True,
) -> DataChunk:
    n = len(left_idx) if left_idx is not None else (len(right_idx) if right_idx is not None else 0)
    cols: dict[str, ColumnVector] = {}
    col_names: list[str] = []

    for src_name, dst_name in zip(left_chunk.column_names, out_left_names):
        src_col = left_chunk.columns[src_name]
        cols[dst_name] = (
            ColumnVector.constant(None, src_col.dtype, n)
            if left_idx is None
            else src_col.take(left_idx)
        )
        col_names.append(dst_name)

    if include_right:
        for src_name, dst_name in zip(right_chunk.column_names, out_right_names):
            src_col = right_chunk.columns[src_name]
            cols[dst_name] = (
                ColumnVector.constant(None, src_col.dtype, n)
                if right_idx is None
                else src_col.take(right_idx)
            )
            col_names.append(dst_name)

    return DataChunk(columns=cols, column_names=col_names)


def _eval_predicate_mask(
    predicate: Expr,
    chunk: DataChunk,
    eval_fn: Callable[[Expr, DataChunk], ColumnVector],
) -> np.ndarray:
    vec = eval_fn(predicate, chunk)
    mask = vec.data.astype(np.bool_, copy=False)
    if vec.null_mask is not None:
        mask = mask & ~vec.null_mask
    return mask


def _get_eval_fn(
    eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None,
) -> Callable[[Expr, DataChunk], ColumnVector]:
    if eval_fn is not None:
        return eval_fn
    from vecql.expr import eval_expr

    return eval_expr


def execute_hash_join(
    left_chunks: Iterable[DataChunk],
    right_chunks: Iterable[DataChunk],
    join_type: str,
    left_keys: list[Expr],
    right_keys: list[Expr],
    residual_condition: Expr | None = None,
    build_side: str = "right",
    left_prefix: str | None = None,
    right_prefix: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    eval_fn: Callable[[Expr, DataChunk], ColumnVector] | None = None,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk]:
    """Execute a vectorized hash join (INNER, LEFT, RIGHT, SEMI, ANTI, CROSS).

    Always outputs columns in `(left_cols..., right_cols...)` order (or `left_cols`
    only for `SEMI` and `ANTI`), regardless of `build_side`.
    """
    jt = _normalize_join_type(join_type)
    if chunk_size <= 0:
        raise ExecutionError(f"chunk_size must be positive, got {chunk_size}")
    if len(left_keys) != len(right_keys):
        raise ExecutionError(
            f"Mismatched join key counts: {len(left_keys)} left vs {len(right_keys)} right"
        )
    if build_side not in ("left", "right"):
        raise ExecutionError(f"build_side must be 'left' or 'right', got '{build_side}'")

    # Determine effective build side based on join semantics
    if jt in ("LEFT", "SEMI", "ANTI"):
        effective_build = "right"
    elif jt == "RIGHT":
        effective_build = "left"
    else:
        # INNER and CROSS respect caller's build_side choice
        effective_build = build_side

    # Mark left_prefix as used for interface symmetry (left retains unqualified names)
    _ = left_prefix

    work_sec = 0.0
    t_step = time.perf_counter()
    rows_in = 0
    rows_out = 0
    chunks_out = 0
    build_rows = 0

    try:
        if effective_build == "right":
            build_iter, probe_iter = right_chunks, left_chunks
            build_key_exprs, probe_key_exprs = right_keys, left_keys
        else:
            build_iter, probe_iter = left_chunks, right_chunks
            build_key_exprs, probe_key_exprs = left_keys, right_keys

        # Materialize the build side into a single contiguous DataChunk
        build_chunk_list = list(build_iter)
        build_chunk = DataChunk.concat(build_chunk_list)
        build_rows = build_chunk.num_rows
        rows_in += build_rows

        is_equi = jt != "CROSS" and len(build_key_exprs) > 0
        resolved_eval: Callable[[Expr, DataChunk], ColumnVector] | None = eval_fn

        ht: _CSRHashTable | None = None
        if is_equi and build_rows > 0:
            resolved_eval = _get_eval_fn(resolved_eval)
            build_key_vecs = [resolved_eval(expr, build_chunk) for expr in build_key_exprs]
            ht = _build_hash_table(build_key_vecs)

        # Fast short-circuit when build side cannot produce any matches
        build_empty_for_match = build_rows == 0 or (is_equi and (ht is None or ht.n_valid == 0))
        if build_empty_for_match and jt in ("INNER", "SEMI", "CROSS"):
            return

        # Precompute naming state once the first probe chunk gives us its schema
        out_left_names: list[str] | None = None
        out_right_names: list[str] | None = None
        cross_type_checked = False
        expand_limit = max(chunk_size * 4, 65536)

        for raw_probe in probe_iter:
            probe_chunk = raw_probe.materialize()
            p_rows = probe_chunk.num_rows
            if p_rows == 0:
                continue
            rows_in += p_rows

            if out_left_names is None or out_right_names is None:
                if effective_build == "right":
                    out_left_names, out_right_names = _resolve_output_names(
                        probe_chunk.column_names,
                        build_chunk.column_names,
                        right_prefix=right_prefix,
                    )
                else:
                    out_left_names, out_right_names = _resolve_output_names(
                        build_chunk.column_names,
                        probe_chunk.column_names,
                        right_prefix=right_prefix,
                    )

            # Empty build side handling for LEFT, RIGHT, and ANTI
            if build_empty_for_match:
                for off in range(0, p_rows, chunk_size):
                    sub_len = min(chunk_size, p_rows - off)
                    sub_idx = np.arange(off, off + sub_len, dtype=np.int32)
                    if jt == "ANTI":
                        out_chunk = _assemble_joined_chunk(
                            probe_chunk,
                            sub_idx,
                            build_chunk,
                            None,
                            out_left_names,
                            out_right_names,
                            include_right=False,
                        )
                    elif jt == "LEFT":
                        out_chunk = _assemble_joined_chunk(
                            probe_chunk,
                            sub_idx,
                            build_chunk,
                            None,
                            out_left_names,
                            out_right_names,
                            include_right=True,
                        )
                    else:  # RIGHT (build=left is empty, probe=right)
                        out_chunk = _assemble_joined_chunk(
                            build_chunk,
                            None,
                            probe_chunk,
                            sub_idx,
                            out_left_names,
                            out_right_names,
                            include_right=True,
                        )
                    rows_out += out_chunk.num_rows
                    chunks_out += 1
                    work_sec += time.perf_counter() - t_step
                    yield out_chunk
                    t_step = time.perf_counter()
                continue

            # Track which probe rows found at least one valid match (for LEFT/RIGHT/SEMI/ANTI)
            track_matched = jt in ("LEFT", "RIGHT", "SEMI", "ANTI")
            matched_probe = np.zeros(p_rows, dtype=np.bool_) if track_matched else None

            if is_equi:
                assert ht is not None
                resolved_eval = _get_eval_fn(resolved_eval)
                probe_key_vecs = [resolved_eval(expr, probe_chunk) for expr in probe_key_exprs]

                # Handle INT64/FLOAT64 cross-type key promotion cleanly (even beyond 2**62)
                if not cross_type_checked:
                    cross_type_checked = True
                    needs_promote = [
                        b_vec.dtype is DataType.INT64 and p_vec.dtype is DataType.FLOAT64
                        for b_vec, p_vec in zip(ht.key_vectors, probe_key_vecs)
                    ]
                    if any(needs_promote):
                        promoted_build = [
                            _promote_to_float64(v) if prom else v
                            for v, prom in zip(ht.key_vectors, needs_promote)
                        ]
                        ht = _build_hash_table(promoted_build)

                if any(
                    b_vec.dtype is DataType.FLOAT64 and p_vec.dtype is DataType.INT64
                    for b_vec, p_vec in zip(ht.key_vectors, probe_key_vecs)
                ):
                    probe_key_vecs = [
                        _promote_to_float64(p_vec)
                        if (b_vec.dtype is DataType.FLOAT64 and p_vec.dtype is DataType.INT64)
                        else p_vec
                        for b_vec, p_vec in zip(ht.key_vectors, probe_key_vecs)
                    ]

                probe_hashes, probe_valid = hash_key_columns(probe_key_vecs)

                cand_iter: Iterator[tuple[np.ndarray, np.ndarray]] = (
                    _filter_candidate_matches(
                        cp, cb, cbh, probe_hashes, probe_key_vecs, ht.key_vectors
                    )
                    for cp, cb, cbh in _iter_probe_candidate_batches(
                        ht, probe_hashes, probe_valid, expand_limit
                    )
                )
            else:
                # CROSS join or non-equi join (empty key lists): bounded Cartesian batches
                def _cartesian_batches(
                    n_p: int = p_rows, n_b: int = build_rows, step: int = chunk_size
                ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
                    total_pairs = n_p * n_b
                    for start in range(0, total_pairs, step):
                        end = min(start + step, total_pairs)
                        flat = np.arange(start, end, dtype=np.int64)
                        yield (flat // n_b).astype(np.int32), (flat % n_b).astype(np.int32)

                cand_iter = _cartesian_batches()

            for cand_probe, cand_build in cand_iter:
                if len(cand_probe) == 0:
                    continue

                # For SEMI/ANTI without residual condition, no need to materialize right cols
                if jt in ("SEMI", "ANTI") and residual_condition is None:
                    assert matched_probe is not None
                    matched_probe[cand_probe] = True
                    continue

                # Skip probe rows already matched for SEMI/ANTI with residual condition
                if jt in ("SEMI", "ANTI") and matched_probe is not None:
                    unseen = ~matched_probe[cand_probe]
                    if not bool(np.any(unseen)):
                        continue
                    cand_probe = cand_probe[unseen]
                    cand_build = cand_build[unseen]

                n_cand = len(cand_probe)
                for off in range(0, n_cand, chunk_size):
                    end = min(off + chunk_size, n_cand)
                    sub_p = cand_probe[off:end]
                    sub_b = cand_build[off:end]

                    if effective_build == "right":
                        l_chunk, l_idx = probe_chunk, sub_p
                        r_chunk, r_idx = build_chunk, sub_b
                    else:
                        l_chunk, l_idx = build_chunk, sub_b
                        r_chunk, r_idx = probe_chunk, sub_p

                    out_chunk = _assemble_joined_chunk(
                        l_chunk,
                        l_idx,
                        r_chunk,
                        r_idx,
                        out_left_names,
                        out_right_names,
                        include_right=True,
                    )

                    if residual_condition is not None:
                        resolved_eval = _get_eval_fn(resolved_eval)
                        pred_mask = _eval_predicate_mask(
                            residual_condition, out_chunk, resolved_eval
                        )
                        keep_idx = np.flatnonzero(pred_mask).astype(np.int32)
                        if len(keep_idx) == 0:
                            continue
                        if matched_probe is not None:
                            matched_probe[sub_p[keep_idx]] = True
                        if jt in ("SEMI", "ANTI"):
                            continue
                        if len(keep_idx) < out_chunk.num_rows:
                            out_chunk = out_chunk.select(keep_idx).materialize()
                    else:
                        if matched_probe is not None:
                            matched_probe[sub_p] = True

                    rows_out += out_chunk.num_rows
                    chunks_out += 1
                    work_sec += time.perf_counter() - t_step
                    yield out_chunk
                    t_step = time.perf_counter()

            # Emit SEMI / ANTI results or unmatched LEFT / RIGHT rows for this probe chunk
            if jt == "SEMI":
                assert matched_probe is not None
                emit_idx = np.flatnonzero(matched_probe).astype(np.int32)
                for off in range(0, len(emit_idx), chunk_size):
                    sub_idx = emit_idx[off : off + chunk_size]
                    out_chunk = _assemble_joined_chunk(
                        probe_chunk,
                        sub_idx,
                        build_chunk,
                        None,
                        out_left_names,
                        out_right_names,
                        include_right=False,
                    )
                    rows_out += out_chunk.num_rows
                    chunks_out += 1
                    work_sec += time.perf_counter() - t_step
                    yield out_chunk
                    t_step = time.perf_counter()
            elif jt == "ANTI":
                assert matched_probe is not None
                emit_idx = np.flatnonzero(~matched_probe).astype(np.int32)
                for off in range(0, len(emit_idx), chunk_size):
                    sub_idx = emit_idx[off : off + chunk_size]
                    out_chunk = _assemble_joined_chunk(
                        probe_chunk,
                        sub_idx,
                        build_chunk,
                        None,
                        out_left_names,
                        out_right_names,
                        include_right=False,
                    )
                    rows_out += out_chunk.num_rows
                    chunks_out += 1
                    work_sec += time.perf_counter() - t_step
                    yield out_chunk
                    t_step = time.perf_counter()
            elif jt in ("LEFT", "RIGHT"):
                assert matched_probe is not None
                unmatched = np.flatnonzero(~matched_probe).astype(np.int32)
                for off in range(0, len(unmatched), chunk_size):
                    sub_idx = unmatched[off : off + chunk_size]
                    if jt == "LEFT":
                        out_chunk = _assemble_joined_chunk(
                            probe_chunk,
                            sub_idx,
                            build_chunk,
                            None,
                            out_left_names,
                            out_right_names,
                            include_right=True,
                        )
                    else:  # RIGHT
                        out_chunk = _assemble_joined_chunk(
                            build_chunk,
                            None,
                            probe_chunk,
                            sub_idx,
                            out_left_names,
                            out_right_names,
                            include_right=True,
                        )
                    rows_out += out_chunk.num_rows
                    chunks_out += 1
                    work_sec += time.perf_counter() - t_step
                    yield out_chunk
                    t_step = time.perf_counter()
    finally:
        work_sec += time.perf_counter() - t_step
        if stats is not None:
            stats.rows_in += rows_in
            stats.rows_out += rows_out
            stats.chunks_out += chunks_out
            stats.elapsed_ms += work_sec * 1000.0
            stats.extra["build_side"] = effective_build
            stats.extra["build_rows"] = build_rows
