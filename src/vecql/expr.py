"""Vectorized expression evaluator, 3-valued logic (3VL), and zone-map pruner."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timezone
from typing import Any

import numpy as np

from vecql.ast import (
    AggregateCall,
    Between,
    BinaryOp,
    CaseWhen,
    Cast,
    ColumnRef,
    Expr,
    FuncCall,
    InList,
    IsNull,
    Like,
    Literal,
    Star,
    UnaryOp,
    WindowCall,
)
from vecql.types import ColumnVector, DataChunk, DataType, ExecutionError, ZoneMap

__all__ = [
    "eval_expr",
    "eval_filter",
    "can_prune_row_group",
    "referenced_columns",
    "referenced_bare_columns",
    "parse_timestamp_us",
]

_EPOCH_NAIVE = datetime(1970, 1, 1)
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)

_CMP_OPS = frozenset({"=", "!=", "<>", "<", "<=", ">", ">="})
_ARITH_OPS = frozenset({"+", "-", "*", "/", "%"})
_FLIP_CMP: dict[str, str] = {
    "=": "=",
    "!=": "!=",
    "<>": "!=",
    "<": ">",
    "<=": ">=",
    ">": "<",
    ">=": "<=",
}
_NEGATE_CMP: dict[str, str] = {
    "=": "!=",
    "!=": "=",
    "<>": "=",
    "<": ">=",
    "<=": ">",
    ">": "<=",
    ">=": "<",
}
_TRUE_STRINGS = frozenset({"true", "t", "1", "yes", "y", "on"})
_FALSE_STRINGS = frozenset({"false", "f", "0", "no", "n", "off"})


def parse_timestamp_us(value: Any) -> int:
    """Convert an ISO date/datetime string, datetime, date, datetime64, or int into int64 microseconds since Unix epoch."""
    if isinstance(value, bool):
        raise ExecutionError(f"Cannot convert boolean '{value}' to TIMESTAMP")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, np.datetime64):
        return int(value.astype("datetime64[us]").astype(np.int64))
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            delta = value.astimezone(timezone.utc) - _EPOCH_UTC
        else:
            delta = value - _EPOCH_NAIVE
        return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    if isinstance(value, date):
        delta = datetime(value.year, value.month, value.day) - _EPOCH_NAIVE
        return delta.days * 86_400 * 1_000_000
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ExecutionError("Cannot parse empty string as TIMESTAMP")
        # Normalize trailing fractional seconds > 6 digits if present
        norm = s
        if norm.endswith(("Z", "z")):
            norm = norm[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(norm)
            return parse_timestamp_us(dt)
        except ValueError:
            # Handle >6 fractional digits (e.g. nanoseconds) by truncating to microseconds
            m = re.match(
                r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})\.(\d+)([+-]\d{2}:?\d{2})?$",
                norm,
            )
            if m:
                frac = m.group(2)[:6].ljust(6, "0")
                tz_part = m.group(3) or ""
                dt = datetime.fromisoformat(f"{m.group(1)}.{frac}{tz_part}")
                return parse_timestamp_us(dt)
            try:
                return int(np.datetime64(s, "us").astype(np.int64))
            except Exception as exc:
                raise ExecutionError(f"Cannot parse '{value}' as TIMESTAMP") from exc
    raise ExecutionError(f"Cannot convert value of type {type(value).__name__} to TIMESTAMP")


def _format_timestamp_us(us: int) -> str:
    """Format int64 microseconds since epoch as SQL/DuckDB ISO timestamp string."""
    sec, rem_us = divmod(int(us), 1_000_000)
    # Pure arithmetic from epoch (UTC/naive, platform-independent even for negative timestamps)
    days, rem_sec = divmod(sec, 86_400)
    dt = datetime.fromordinal(_EPOCH_NAIVE.toordinal() + days)
    hours, rem_sec = divmod(rem_sec, 3600)
    minutes, seconds = divmod(rem_sec, 60)
    base = f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d} {hours:02d}:{minutes:02d}:{seconds:02d}"
    if rem_us == 0:
        return base
    frac = f"{rem_us:06d}".rstrip("0")
    return f"{base}.{frac}"


def _looks_like_iso_timestamp(s: str) -> bool:
    """Heuristic for implicit string-to-timestamp parsing (requires YYYY-MM-DD shape)."""
    s = s.strip()
    return len(s) >= 10 and s[4] == "-" and s[7] == "-" and s[:4].isdigit()


def _is_untyped_null(expr: Expr) -> bool:
    return isinstance(expr, Literal) and expr.value is None and expr.dtype is None


def _combine_nulls(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    if a is None:
        return b
    if b is None:
        return a
    return a | b


def _default_fill(dtype: DataType) -> Any:
    if dtype in (DataType.INT64, DataType.TIMESTAMP):
        return 0
    if dtype is DataType.FLOAT64:
        return 0.0
    if dtype is DataType.BOOL:
        return False
    return ""


def _infer_literal_dtype(value: Any) -> DataType:
    if isinstance(value, bool):
        return DataType.BOOL
    if isinstance(value, (int, np.integer)):
        return DataType.INT64
    if isinstance(value, (float, np.floating)):
        return DataType.FLOAT64
    if isinstance(value, (datetime, date, np.datetime64)):
        return DataType.TIMESTAMP
    return DataType.STRING


def _common_dtype(types: list[DataType]) -> DataType:
    """Determine common promoted DataType across non-untyped-NULL branches."""
    if not types:
        return DataType.INT64
    unique = set(types)
    if len(unique) == 1:
        return types[0]
    if unique == {DataType.INT64, DataType.FLOAT64}:
        return DataType.FLOAT64
    if unique == {DataType.TIMESTAMP, DataType.STRING}:
        return DataType.TIMESTAMP
    if unique == {DataType.TIMESTAMP, DataType.INT64}:
        return DataType.TIMESTAMP
    if DataType.STRING in unique:
        return DataType.STRING
    if DataType.FLOAT64 in unique and unique.issubset({DataType.INT64, DataType.FLOAT64, DataType.BOOL}):
        return DataType.FLOAT64
    if unique == {DataType.INT64, DataType.BOOL}:
        return DataType.INT64
    raise ExecutionError(f"Incompatible types: {[t.value for t in types]}")


def _ensure_flat_string_data(vec: ColumnVector) -> np.ndarray:
    """Return a 1D object array of Python strings (never containing None)."""
    flat = vec.decode()
    if flat.null_mask is None:
        return flat.data
    if len(flat.data) == 0:
        return flat.data
    # Guard against decode() placing None when dictionary was empty
    if np.any(flat.null_mask):
        return np.where(flat.null_mask, "", flat.data)
    return flat.data


def _cast_vector(vec: ColumnVector, target: DataType) -> ColumnVector:
    """Cast a ColumnVector to `target` DataType, preserving nulls."""
    if vec.dtype is target:
        return vec
    n = len(vec)
    if n == 0:
        return ColumnVector(dtype=target, data=np.empty(0, dtype=target.numpy_dtype))
    if vec.null_mask is not None and bool(np.all(vec.null_mask)):
        return ColumnVector.constant(None, target, n)

    mask = vec.null_mask

    if target is DataType.INT64:
        if vec.dtype is DataType.FLOAT64:
            safe = np.where(mask, 0.0, vec.data) if mask is not None else vec.data
            data = np.rint(safe).astype(np.int64)
            return ColumnVector(DataType.INT64, data, mask)
        if vec.dtype is DataType.BOOL:
            return ColumnVector(DataType.INT64, vec.data.astype(np.int64), mask)
        if vec.dtype is DataType.TIMESTAMP:
            return ColumnVector(DataType.INT64, vec.data.astype(np.int64, copy=False), mask)
        if vec.dtype is DataType.STRING:
            return _cast_string_to_numeric(vec, DataType.INT64)

    if target is DataType.FLOAT64:
        if vec.dtype in (DataType.INT64, DataType.BOOL, DataType.TIMESTAMP):
            return ColumnVector(DataType.FLOAT64, vec.data.astype(np.float64), mask)
        if vec.dtype is DataType.STRING:
            return _cast_string_to_numeric(vec, DataType.FLOAT64)

    if target is DataType.BOOL:
        if vec.dtype in (DataType.INT64, DataType.FLOAT64, DataType.TIMESTAMP):
            return ColumnVector(DataType.BOOL, (vec.data != 0).astype(np.bool_), mask)
        if vec.dtype is DataType.STRING:
            return _cast_string_to_bool(vec)

    if target is DataType.TIMESTAMP:
        if vec.dtype is DataType.INT64:
            return ColumnVector(DataType.TIMESTAMP, vec.data.astype(np.int64, copy=False), mask)
        if vec.dtype is DataType.STRING:
            return _cast_string_to_timestamp(vec)

    if target is DataType.STRING:
        if vec.dtype is DataType.INT64:
            raw = vec.data.tolist()
            if mask is None:
                arr = np.array([str(x) for x in raw], dtype=object)
            else:
                m_list = mask.tolist()
                arr = np.array(["" if is_n else str(x) for x, is_n in zip(raw, m_list)], dtype=object)
            return ColumnVector(DataType.STRING, arr, mask)
        if vec.dtype is DataType.FLOAT64:
            raw = vec.data.tolist()
            if mask is None:
                arr = np.array([str(x) for x in raw], dtype=object)
            else:
                m_list = mask.tolist()
                arr = np.array(["" if is_n else str(x) for x, is_n in zip(raw, m_list)], dtype=object)
            return ColumnVector(DataType.STRING, arr, mask)
        if vec.dtype is DataType.BOOL:
            arr = np.where(vec.data, "true", "false").astype(object)
            if mask is not None:
                arr = np.where(mask, "", arr)
            return ColumnVector(DataType.STRING, arr, mask)
        if vec.dtype is DataType.TIMESTAMP:
            raw = vec.data.tolist()
            if mask is None:
                arr = np.array([_format_timestamp_us(x) for x in raw], dtype=object)
            else:
                m_list = mask.tolist()
                arr = np.array(
                    ["" if is_n else _format_timestamp_us(x) for x, is_n in zip(raw, m_list)],
                    dtype=object,
                )
            return ColumnVector(DataType.STRING, arr, mask)

    raise ExecutionError(f"Unsupported cast from {vec.dtype.value} to {target.value}")


def _parse_int_str(s: str) -> int:
    st = s.strip()
    try:
        return int(st)
    except ValueError as exc:
        raise ExecutionError(f"Cannot cast string '{s}' to INT64") from exc


def _parse_float_str(s: str) -> float:
    st = s.strip()
    try:
        return float(st)
    except ValueError as exc:
        raise ExecutionError(f"Cannot cast string '{s}' to FLOAT64") from exc


def _parse_bool_str(s: str) -> bool:
    st = s.strip().lower()
    if st in _TRUE_STRINGS:
        return True
    if st in _FALSE_STRINGS:
        return False
    raise ExecutionError(f"Cannot cast string '{s}' to BOOL")


def _cast_string_to_numeric(vec: ColumnVector, target: DataType) -> ColumnVector:
    mask = vec.null_mask
    is_int = target is DataType.INT64
    np_dt = np.int64 if is_int else np.float64
    parser = _parse_int_str if is_int else _parse_float_str
    zero = 0 if is_int else 0.0

    if vec.is_dict_encoded:
        assert vec.dictionary is not None
        if len(vec.dictionary) == 0:
            return ColumnVector.constant(None, target, len(vec))
        # Only parse dictionary entries referenced by non-null rows
        non_null_codes = vec.data[~mask] if mask is not None else vec.data
        used_codes = np.unique(non_null_codes)
        parsed_dict = np.full(len(vec.dictionary), zero, dtype=np_dt)
        for code in used_codes.tolist():
            parsed_dict[code] = parser(str(vec.dictionary[code]))
        safe_codes = np.where(mask, 0, vec.data) if mask is not None else vec.data
        return ColumnVector(target, parsed_dict[safe_codes], mask)

    raw = vec.data.tolist()
    if mask is None:
        arr = np.array([parser(str(x)) for x in raw], dtype=np_dt)
    else:
        m_list = mask.tolist()
        arr = np.array([zero if is_n else parser(str(x)) for x, is_n in zip(raw, m_list)], dtype=np_dt)
    return ColumnVector(target, arr, mask)


def _cast_string_to_bool(vec: ColumnVector) -> ColumnVector:
    mask = vec.null_mask
    if vec.is_dict_encoded:
        assert vec.dictionary is not None
        if len(vec.dictionary) == 0:
            return ColumnVector.constant(None, DataType.BOOL, len(vec))
        non_null_codes = vec.data[~mask] if mask is not None else vec.data
        used_codes = np.unique(non_null_codes)
        parsed_dict = np.zeros(len(vec.dictionary), dtype=np.bool_)
        for code in used_codes.tolist():
            parsed_dict[code] = _parse_bool_str(str(vec.dictionary[code]))
        safe_codes = np.where(mask, 0, vec.data) if mask is not None else vec.data
        return ColumnVector(DataType.BOOL, parsed_dict[safe_codes], mask)

    raw = vec.data.tolist()
    if mask is None:
        arr = np.array([_parse_bool_str(str(x)) for x in raw], dtype=np.bool_)
    else:
        m_list = mask.tolist()
        arr = np.array(
            [False if is_n else _parse_bool_str(str(x)) for x, is_n in zip(raw, m_list)],
            dtype=np.bool_,
        )
    return ColumnVector(DataType.BOOL, arr, mask)


def _cast_string_to_timestamp(vec: ColumnVector) -> ColumnVector:
    mask = vec.null_mask
    if vec.is_dict_encoded:
        assert vec.dictionary is not None
        if len(vec.dictionary) == 0:
            return ColumnVector.constant(None, DataType.TIMESTAMP, len(vec))
        non_null_codes = vec.data[~mask] if mask is not None else vec.data
        used_codes = np.unique(non_null_codes)
        parsed_dict = np.zeros(len(vec.dictionary), dtype=np.int64)
        for code in used_codes.tolist():
            parsed_dict[code] = parse_timestamp_us(str(vec.dictionary[code]))
        safe_codes = np.where(mask, 0, vec.data) if mask is not None else vec.data
        return ColumnVector(DataType.TIMESTAMP, parsed_dict[safe_codes], mask)

    raw = vec.data.tolist()
    if mask is None:
        arr = np.array([parse_timestamp_us(str(x)) for x in raw], dtype=np.int64)
    else:
        m_list = mask.tolist()
        arr = np.array(
            [0 if is_n else parse_timestamp_us(str(x)) for x, is_n in zip(raw, m_list)],
            dtype=np.int64,
        )
    return ColumnVector(DataType.TIMESTAMP, arr, mask)


def _coerce_bool(vec: ColumnVector, expr: Expr) -> ColumnVector:
    if vec.dtype is DataType.BOOL:
        return vec
    if _is_untyped_null(expr) or (vec.null_mask is not None and bool(np.all(vec.null_mask))):
        return ColumnVector.constant(None, DataType.BOOL, len(vec))
    return _cast_vector(vec, DataType.BOOL)


def _apply_cmp(op: str, left: Any, right: Any) -> np.ndarray:
    if op == "=":
        return np.asarray(left == right, dtype=np.bool_)
    if op in ("!=", "<>"):
        return np.asarray(left != right, dtype=np.bool_)
    if op == "<":
        return np.asarray(left < right, dtype=np.bool_)
    if op == "<=":
        return np.asarray(left <= right, dtype=np.bool_)
    if op == ">":
        return np.asarray(left > right, dtype=np.bool_)
    if op == ">=":
        return np.asarray(left >= right, dtype=np.bool_)
    raise ExecutionError(f"Unsupported comparison operator '{op}'")


def _eval_and(l_vec: ColumnVector, r_vec: ColumnVector) -> ColumnVector:
    l_null = l_vec.is_null()
    r_null = r_vec.is_null()
    l_val = l_vec.data.astype(np.bool_, copy=False)
    r_val = r_vec.data.astype(np.bool_, copy=False)
    l_true = (~l_null) & l_val
    l_false = (~l_null) & (~l_val)
    r_true = (~r_null) & r_val
    r_false = (~r_null) & (~r_val)
    res_data = l_true & r_true
    res_null = ~(l_false | r_false) & (l_null | r_null)
    return ColumnVector(DataType.BOOL, res_data, res_null if bool(np.any(res_null)) else None)


def _eval_or(l_vec: ColumnVector, r_vec: ColumnVector) -> ColumnVector:
    l_null = l_vec.is_null()
    r_null = r_vec.is_null()
    l_val = l_vec.data.astype(np.bool_, copy=False)
    r_val = r_vec.data.astype(np.bool_, copy=False)
    l_true = (~l_null) & l_val
    r_true = (~r_null) & r_val
    res_data = l_true | r_true
    res_null = ~(l_true | r_true) & (l_null | r_null)
    return ColumnVector(DataType.BOOL, res_data, res_null if bool(np.any(res_null)) else None)


def _eval_not(vec: ColumnVector) -> ColumnVector:
    return ColumnVector(
        DataType.BOOL,
        ~vec.data.astype(np.bool_, copy=False),
        vec.null_mask,
    )


def _eval_dict_str_cmp_const(vec: ColumnVector, op: str, const_str: str) -> ColumnVector:
    """Compare dictionary-encoded STRING vector against a constant string without decoding."""
    n = len(vec)
    assert vec.dictionary is not None
    if n == 0:
        return ColumnVector(DataType.BOOL, np.empty(0, dtype=np.bool_))
    if len(vec.dictionary) == 0:
        return ColumnVector.constant(None, DataType.BOOL, n)

    d = vec.dictionary
    codes = vec.data
    mask = vec.null_mask

    if op in ("=", "!=", "<>"):
        matches = np.flatnonzero(d == const_str)
        if len(matches) == 0:
            res_data = np.zeros(n, dtype=np.bool_) if op == "=" else np.ones(n, dtype=np.bool_)
        elif len(matches) == 1:
            res_data = (codes == matches[0]) if op == "=" else (codes != matches[0])
        else:
            in_m = np.isin(codes, matches)
            res_data = in_m if op == "=" else ~in_m
        return ColumnVector(DataType.BOOL, res_data, mask)

    # Ordering comparison on the small dictionary, then integer gather
    dict_cmp = _apply_cmp(op, d, const_str)
    safe_codes = np.where(mask, 0, codes) if mask is not None else codes
    return ColumnVector(DataType.BOOL, dict_cmp[safe_codes], mask)


def _eval_compare_vectors(
    op: str,
    l_vec: ColumnVector,
    r_vec: ColumnVector,
    l_expr: Expr,
    r_expr: Expr,
) -> ColumnVector:
    """Compare two ColumnVectors with SQL null propagation and type alignment."""
    n = len(l_vec)
    if op == "<>":
        op = "!="

    if n == 0:
        return ColumnVector(DataType.BOOL, np.empty(0, dtype=np.bool_))

    if _is_untyped_null(l_expr) or _is_untyped_null(r_expr):
        return ColumnVector.constant(None, DataType.BOOL, n)

    res_null = _combine_nulls(l_vec.null_mask, r_vec.null_mask)
    if res_null is not None and bool(np.all(res_null)):
        return ColumnVector.constant(None, DataType.BOOL, n)

    # Fast path: dictionary-encoded STRING vs constant STRING literal
    if (
        l_vec.dtype is DataType.STRING
        and l_vec.is_dict_encoded
        and isinstance(r_expr, Literal)
        and r_expr.value is not None
        and r_vec.dtype is DataType.STRING
    ):
        return _eval_dict_str_cmp_const(l_vec, op, str(r_expr.value))

    if (
        r_vec.dtype is DataType.STRING
        and r_vec.is_dict_encoded
        and isinstance(l_expr, Literal)
        and l_expr.value is not None
        and l_vec.dtype is DataType.STRING
    ):
        return _eval_dict_str_cmp_const(r_vec, _FLIP_CMP[op], str(l_expr.value))

    # TIMESTAMP vs STRING (ISO timestamp literal or string column)
    if l_vec.dtype is DataType.TIMESTAMP and r_vec.dtype is DataType.STRING:
        if isinstance(r_expr, Literal) and r_expr.value is not None:
            ts_scalar = parse_timestamp_us(r_expr.value)
            res_data = _apply_cmp(op, l_vec.data, ts_scalar)
            return ColumnVector(DataType.BOOL, res_data, res_null)
        r_vec = _cast_string_to_timestamp(r_vec)
    elif l_vec.dtype is DataType.STRING and r_vec.dtype is DataType.TIMESTAMP:
        if isinstance(l_expr, Literal) and l_expr.value is not None:
            ts_scalar = parse_timestamp_us(l_expr.value)
            res_data = _apply_cmp(op, ts_scalar, r_vec.data)
            return ColumnVector(DataType.BOOL, res_data, res_null)
        l_vec = _cast_string_to_timestamp(l_vec)

    # Numeric promotion: INT64 vs FLOAT64 -> FLOAT64
    if l_vec.dtype is DataType.INT64 and r_vec.dtype is DataType.FLOAT64:
        l_arr: Any = l_vec.data.astype(np.float64)
        r_arr: Any = r_vec.data
    elif l_vec.dtype is DataType.FLOAT64 and r_vec.dtype is DataType.INT64:
        l_arr = l_vec.data
        r_arr = r_vec.data.astype(np.float64)
    elif l_vec.dtype is DataType.STRING and r_vec.dtype is DataType.STRING:
        if isinstance(r_expr, Literal) and r_expr.value is not None:
            l_arr = _ensure_flat_string_data(l_vec)
            r_arr = str(r_expr.value)
        elif isinstance(l_expr, Literal) and l_expr.value is not None:
            l_arr = str(l_expr.value)
            r_arr = _ensure_flat_string_data(r_vec)
        else:
            l_arr = _ensure_flat_string_data(l_vec)
            r_arr = _ensure_flat_string_data(r_vec)
    elif l_vec.dtype is r_vec.dtype:
        l_arr = l_vec.data
        r_arr = r_vec.data
    elif {l_vec.dtype, r_vec.dtype} == {DataType.TIMESTAMP, DataType.INT64}:
        l_arr = l_vec.data
        r_arr = r_vec.data
    else:
        raise ExecutionError(
            f"Cannot compare {l_vec.dtype.value} and {r_vec.dtype.value} with '{op}'"
        )

    res_data = _apply_cmp(op, l_arr, r_arr)
    return ColumnVector(DataType.BOOL, res_data, res_null)


def _eval_arithmetic(
    op: str,
    l_vec: ColumnVector,
    r_vec: ColumnVector,
    l_expr: Expr,
    r_expr: Expr,
) -> ColumnVector:
    n = len(l_vec)
    l_untyped = _is_untyped_null(l_expr)
    r_untyped = _is_untyped_null(r_expr)

    if op == "/":
        out_dtype = DataType.FLOAT64
    elif l_untyped and r_untyped:
        out_dtype = DataType.INT64
    elif l_untyped:
        out_dtype = r_vec.dtype if r_vec.dtype.is_numeric else DataType.FLOAT64
    elif r_untyped:
        out_dtype = l_vec.dtype if l_vec.dtype.is_numeric else DataType.FLOAT64
    elif l_vec.dtype is DataType.FLOAT64 or r_vec.dtype is DataType.FLOAT64:
        out_dtype = DataType.FLOAT64
    elif l_vec.dtype is DataType.INT64 and r_vec.dtype is DataType.INT64:
        out_dtype = DataType.INT64
    elif op == "-" and l_vec.dtype is DataType.TIMESTAMP and r_vec.dtype is DataType.TIMESTAMP:
        out_dtype = DataType.INT64
    else:
        raise ExecutionError(
            f"Arithmetic operator '{op}' unsupported for {l_vec.dtype.value} and {r_vec.dtype.value}"
        )

    if n == 0:
        return ColumnVector(out_dtype, np.empty(0, dtype=out_dtype.numpy_dtype))

    res_null = _combine_nulls(l_vec.null_mask, r_vec.null_mask)
    if l_untyped or r_untyped or (res_null is not None and bool(np.all(res_null))):
        return ColumnVector.constant(None, out_dtype, n)

    if out_dtype is DataType.FLOAT64:
        l_arr = l_vec.data.astype(np.float64, copy=False)
        r_arr = r_vec.data.astype(np.float64, copy=False)
    else:
        l_arr = l_vec.data.astype(np.int64, copy=False)
        r_arr = r_vec.data.astype(np.int64, copy=False)

    if op == "+":
        return ColumnVector(out_dtype, l_arr + r_arr, res_null)
    if op == "-":
        return ColumnVector(out_dtype, l_arr - r_arr, res_null)
    if op == "*":
        return ColumnVector(out_dtype, l_arr * r_arr, res_null)
    if op == "/":
        zero_mask = r_arr == 0.0
        safe_r = np.where(zero_mask, 1.0, r_arr)
        final_null = _combine_nulls(res_null, zero_mask if bool(np.any(zero_mask)) else None)
        res_data = l_arr / safe_r
        if final_null is not None:
            res_data = np.where(final_null, 0.0, res_data)
        return ColumnVector(DataType.FLOAT64, res_data, final_null)
    if op == "%":
        zero_val = 0.0 if out_dtype is DataType.FLOAT64 else 0
        one_val = 1.0 if out_dtype is DataType.FLOAT64 else 1
        zero_mask = r_arr == zero_val
        safe_r = np.where(zero_mask, one_val, r_arr)
        final_null = _combine_nulls(res_null, zero_mask if bool(np.any(zero_mask)) else None)
        # SQL/DuckDB modulo truncates toward zero (C fmod semantics)
        if out_dtype is DataType.INT64:
            res_data = np.fmod(l_arr, safe_r).astype(np.int64, copy=False)
        else:
            res_data = np.fmod(l_arr, safe_r)
        if final_null is not None:
            res_data = np.where(final_null, zero_val, res_data)
        return ColumnVector(out_dtype, res_data, final_null)

    raise ExecutionError(f"Unsupported arithmetic operator '{op}'")


def _eval_concat(
    l_vec: ColumnVector,
    r_vec: ColumnVector,
    l_expr: Expr,
    r_expr: Expr,
) -> ColumnVector:
    n = len(l_vec)
    if n == 0:
        return ColumnVector(DataType.STRING, np.empty(0, dtype=object))
    res_null = _combine_nulls(l_vec.null_mask, r_vec.null_mask)
    if _is_untyped_null(l_expr) or _is_untyped_null(r_expr) or (res_null is not None and bool(np.all(res_null))):
        return ColumnVector.constant(None, DataType.STRING, n)

    if l_vec.dtype is not DataType.STRING:
        l_vec = _cast_vector(l_vec, DataType.STRING)
    if r_vec.dtype is not DataType.STRING:
        r_vec = _cast_vector(r_vec, DataType.STRING)

    # Dictionary-preserving fast path when concatenating dict column with constant string
    if l_vec.is_dict_encoded and isinstance(r_expr, Literal) and r_expr.value is not None:
        assert l_vec.dictionary is not None
        suffix = str(r_expr.value)
        new_dict = np.array([f"{s}{suffix}" for s in l_vec.dictionary.tolist()], dtype=object)
        return ColumnVector(DataType.STRING, l_vec.data, res_null, dictionary=new_dict)

    if r_vec.is_dict_encoded and isinstance(l_expr, Literal) and l_expr.value is not None:
        assert r_vec.dictionary is not None
        prefix = str(l_expr.value)
        new_dict = np.array([f"{prefix}{s}" for s in r_vec.dictionary.tolist()], dtype=object)
        return ColumnVector(DataType.STRING, r_vec.data, res_null, dictionary=new_dict)

    l_list = _ensure_flat_string_data(l_vec).tolist()
    r_list = _ensure_flat_string_data(r_vec).tolist()
    data = np.array([a + b for a, b in zip(l_list, r_list)], dtype=object)
    return ColumnVector(DataType.STRING, data, res_null)


def _sql_like_to_regex(pattern: str, case_insensitive: bool) -> re.Pattern[str]:
    parts: list[str] = [r"\A"]
    for ch in pattern:
        if ch == "%":
            parts.append(".*")
        elif ch == "_":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    parts.append(r"\Z")
    flags = re.DOTALL | (re.IGNORECASE if case_insensitive else 0)
    return re.compile("".join(parts), flags)


def _match_like_strings(
    strings: list[str], pattern: str, case_insensitive: bool
) -> np.ndarray:
    """Match a list of strings against a constant SQL LIKE pattern with fast paths."""
    if not strings:
        return np.empty(0, dtype=np.bool_)

    if "_" not in pattern:
        pat = pattern.lower() if case_insensitive else pattern
        # Collapse consecutive '%'
        collapsed = re.sub(r"%+", "%", pat)
        if collapsed == "%":
            return np.ones(len(strings), dtype=np.bool_)
        if "%" not in collapsed:
            if case_insensitive:
                return np.array([s.lower() == collapsed for s in strings], dtype=np.bool_)
            return np.array([s == collapsed for s in strings], dtype=np.bool_)
        if collapsed.endswith("%") and "%" not in collapsed[:-1]:
            prefix = collapsed[:-1]
            if case_insensitive:
                return np.array([s.lower().startswith(prefix) for s in strings], dtype=np.bool_)
            return np.array([s.startswith(prefix) for s in strings], dtype=np.bool_)
        if collapsed.startswith("%") and "%" not in collapsed[1:]:
            suffix = collapsed[1:]
            if case_insensitive:
                return np.array([s.lower().endswith(suffix) for s in strings], dtype=np.bool_)
            return np.array([s.endswith(suffix) for s in strings], dtype=np.bool_)
        if collapsed.startswith("%") and collapsed.endswith("%") and "%" not in collapsed[1:-1]:
            sub = collapsed[1:-1]
            if case_insensitive:
                return np.array([sub in s.lower() for s in strings], dtype=np.bool_)
            return np.array([sub in s for s in strings], dtype=np.bool_)

    regex = _sql_like_to_regex(pattern, case_insensitive)
    return np.array([regex.match(s) is not None for s in strings], dtype=np.bool_)


def _eval_like(
    expr: Like, chunk: DataChunk, col_cache: dict[str, ColumnVector]
) -> ColumnVector:
    n = chunk.num_rows
    if n == 0:
        return ColumnVector(DataType.BOOL, np.empty(0, dtype=np.bool_))

    lhs = _eval_expr_impl(expr.expr, chunk, col_cache)
    if _is_untyped_null(expr.expr) or (lhs.null_mask is not None and bool(np.all(lhs.null_mask))):
        return ColumnVector.constant(None, DataType.BOOL, n)
    if lhs.dtype is not DataType.STRING:
        lhs = _cast_vector(lhs, DataType.STRING)

    # Constant pattern fast path
    if isinstance(expr.pattern, Literal):
        if expr.pattern.value is None:
            return ColumnVector.constant(None, DataType.BOOL, n)
        pat = str(expr.pattern.value)
        if lhs.is_dict_encoded:
            assert lhs.dictionary is not None
            if len(lhs.dictionary) == 0:
                return ColumnVector.constant(None, DataType.BOOL, n)
            dict_res = _match_like_strings(lhs.dictionary.tolist(), pat, expr.case_insensitive)
            safe_codes = np.where(lhs.null_mask, 0, lhs.data) if lhs.null_mask is not None else lhs.data
            matched = dict_res[safe_codes]
        else:
            matched = _match_like_strings(
                _ensure_flat_string_data(lhs).tolist(), pat, expr.case_insensitive
            )
        if expr.negated:
            matched = ~matched
        return ColumnVector(DataType.BOOL, matched, lhs.null_mask)

    # Dynamic pattern expression
    pat_vec = _eval_expr_impl(expr.pattern, chunk, col_cache)
    res_null = _combine_nulls(lhs.null_mask, pat_vec.null_mask)
    if res_null is not None and bool(np.all(res_null)):
        return ColumnVector.constant(None, DataType.BOOL, n)
    if pat_vec.dtype is not DataType.STRING:
        pat_vec = _cast_vector(pat_vec, DataType.STRING)

    s_list = _ensure_flat_string_data(lhs).tolist()
    p_list = _ensure_flat_string_data(pat_vec).tolist()
    regex_cache: dict[str, re.Pattern[str]] = {}
    out = np.zeros(n, dtype=np.bool_)
    null_list = res_null.tolist() if res_null is not None else None
    for i, (s_val, p_val) in enumerate(zip(s_list, p_list)):
        if null_list is not None and null_list[i]:
            continue
        rgx = regex_cache.get(p_val)
        if rgx is None:
            rgx = _sql_like_to_regex(p_val, expr.case_insensitive)
            regex_cache[p_val] = rgx
        out[i] = rgx.match(s_val) is not None
    if expr.negated:
        out = ~out
    return ColumnVector(DataType.BOOL, out, res_null)


def _eval_in_list(
    expr: InList, chunk: DataChunk, col_cache: dict[str, ColumnVector]
) -> ColumnVector:
    n = chunk.num_rows
    if n == 0:
        return ColumnVector(DataType.BOOL, np.empty(0, dtype=np.bool_))

    if len(expr.values) == 0:
        return ColumnVector.constant(expr.negated, DataType.BOOL, n)

    lhs = _eval_expr_impl(expr.expr, chunk, col_cache)
    if _is_untyped_null(expr.expr) or (lhs.null_mask is not None and bool(np.all(lhs.null_mask))):
        return ColumnVector.constant(None, DataType.BOOL, n)

    # Fast vectorized np.isin path when all list items are constant expressions
    const_items = [_extract_constant(v) for v in expr.values]
    if all(ok for ok, _, _ in const_items):
        has_null_in_list = False
        raw_vals: list[Any] = []
        has_float_lit = False
        for _, val, _ in const_items:
            if val is None:
                has_null_in_list = True
            else:
                if isinstance(val, (float, np.floating)) and not isinstance(val, bool):
                    has_float_lit = True
                raw_vals.append(val)

        lhs_null = lhs.is_null()

        if not raw_vals:
            # All items in list were NULL -> every row evaluates to NULL
            return ColumnVector.constant(None, DataType.BOOL, n)

        if lhs.dtype is DataType.STRING and lhs.is_dict_encoded:
            assert lhs.dictionary is not None
            if len(lhs.dictionary) == 0:
                return ColumnVector.constant(None, DataType.BOOL, n)
            str_set = {str(v) for v in raw_vals}
            dict_matched = np.array([s in str_set for s in lhs.dictionary.tolist()], dtype=np.bool_)
            safe_codes = np.where(lhs.null_mask, 0, lhs.data) if lhs.null_mask is not None else lhs.data
            matched = (~lhs_null) & dict_matched[safe_codes]
        elif lhs.dtype is DataType.STRING:
            str_vals = np.empty(len(raw_vals), dtype=object)
            for idx, v in enumerate(raw_vals):
                str_vals[idx] = str(v)
            flat_data = _ensure_flat_string_data(lhs)
            matched = (~lhs_null) & np.isin(flat_data, str_vals)
        elif lhs.dtype is DataType.TIMESTAMP:
            ts_vals = np.array([parse_timestamp_us(v) for v in raw_vals], dtype=np.int64)
            matched = (~lhs_null) & np.isin(lhs.data, ts_vals)
        elif lhs.dtype is DataType.INT64 and has_float_lit:
            lhs_f = lhs.data.astype(np.float64)
            rhs_f = np.array([float(v) for v in raw_vals], dtype=np.float64)
            matched = (~lhs_null) & np.isin(lhs_f, rhs_f)
        elif lhs.dtype is DataType.INT64:
            rhs_i = np.array([int(v) for v in raw_vals], dtype=np.int64)
            matched = (~lhs_null) & np.isin(lhs.data, rhs_i)
        elif lhs.dtype is DataType.FLOAT64:
            rhs_f = np.array([float(v) for v in raw_vals], dtype=np.float64)
            matched = (~lhs_null) & np.isin(lhs.data, rhs_f)
        elif lhs.dtype is DataType.BOOL:
            rhs_b = np.array([bool(v) for v in raw_vals], dtype=np.bool_)
            matched = (~lhs_null) & np.isin(lhs.data, rhs_b)
        else:
            raise ExecutionError(f"Unsupported type {lhs.dtype.value} in IN list")

        # Strict SQL 3VL:
        # - lhs IS NULL -> NULL
        # - matched -> TRUE (even if list contains NULL!)
        # - not matched and list has NULL -> NULL
        # - not matched and list has no NULL -> FALSE
        res_null = lhs_null | ((~matched) & has_null_in_list)
        res_data = ~matched if expr.negated else matched
        return ColumnVector(
            DataType.BOOL, res_data, res_null if bool(np.any(res_null)) else None
        )

    # General path with non-literal expressions in the IN list
    acc: ColumnVector | None = None
    for item in expr.values:
        rhs = _eval_expr_impl(item, chunk, col_cache)
        eq = _eval_compare_vectors("=", lhs, rhs, expr.expr, item)
        acc = eq if acc is None else _eval_or(acc, eq)
    assert acc is not None
    return _eval_not(acc) if expr.negated else acc


def _eval_between(
    expr: Between, chunk: DataChunk, col_cache: dict[str, ColumnVector]
) -> ColumnVector:
    val = _eval_expr_impl(expr.expr, chunk, col_cache)
    lo = _eval_expr_impl(expr.low, chunk, col_cache)
    hi = _eval_expr_impl(expr.high, chunk, col_cache)
    ge = _eval_compare_vectors(">=", val, lo, expr.expr, expr.low)
    le = _eval_compare_vectors("<=", val, hi, expr.expr, expr.high)
    res = _eval_and(ge, le)
    return _eval_not(res) if expr.negated else res


def _eval_case_when(
    expr: CaseWhen, chunk: DataChunk, col_cache: dict[str, ColumnVector]
) -> ColumnVector:
    n = chunk.num_rows
    # Evaluate all result expressions up front so output dtype is consistent across chunks
    then_vecs: list[tuple[Expr, ColumnVector]] = [
        (then_e, _eval_expr_impl(then_e, chunk, col_cache)) for _, then_e in expr.whens
    ]
    else_vec: ColumnVector | None = (
        _eval_expr_impl(expr.else_expr, chunk, col_cache) if expr.else_expr is not None else None
    )

    branch_types: list[DataType] = []
    for then_e, tv in then_vecs:
        if not _is_untyped_null(then_e):
            branch_types.append(tv.dtype)
    if expr.else_expr is not None and else_vec is not None and not _is_untyped_null(expr.else_expr):
        branch_types.append(else_vec.dtype)

    target_dtype = _common_dtype(branch_types)

    if n == 0:
        return ColumnVector(target_dtype, np.empty(0, dtype=target_dtype.numpy_dtype))

    matched = np.zeros(n, dtype=np.bool_)
    out_data = np.full(n, _default_fill(target_dtype), dtype=target_dtype.numpy_dtype)
    out_null = np.ones(n, dtype=np.bool_)

    for (cond_e, then_e), (_, tv) in zip(expr.whens, then_vecs):
        cond_raw = _eval_expr_impl(cond_e, chunk, col_cache)
        cond_bool = _coerce_bool(cond_raw, cond_e)
        cond_true = (~cond_bool.is_null()) & cond_bool.data.astype(np.bool_, copy=False)
        take = (~matched) & cond_true
        if bool(np.any(take)):
            coerced = _coerce_branch(tv, then_e, target_dtype)
            out_data = np.where(take, coerced.data, out_data)
            out_null = np.where(take, coerced.is_null(), out_null)
            matched = matched | take
            if bool(np.all(matched)):
                break

    if expr.else_expr is not None and else_vec is not None and not bool(np.all(matched)):
        rem = ~matched
        coerced_else = _coerce_branch(else_vec, expr.else_expr, target_dtype)
        out_data = np.where(rem, coerced_else.data, out_data)
        out_null = np.where(rem, coerced_else.is_null(), out_null)

    return ColumnVector(target_dtype, out_data, out_null if bool(np.any(out_null)) else None)


def _coerce_branch(vec: ColumnVector, expr: Expr, target: DataType) -> ColumnVector:
    if _is_untyped_null(expr):
        return ColumnVector.constant(None, target, len(vec))
    coerced = _cast_vector(vec, target) if vec.dtype is not target else vec
    if coerced.dtype is DataType.STRING:
        return ColumnVector(DataType.STRING, _ensure_flat_string_data(coerced), coerced.null_mask)
    return coerced


def _extract_part_name(arg: Expr) -> str:
    if isinstance(arg, Literal) and isinstance(arg.value, str):
        return arg.value.strip().upper()
    if isinstance(arg, ColumnRef):
        return arg.name.strip().upper()
    raise ExecutionError(f"Expected string/identifier date part, got {arg!r}")


def _eval_extract(part: str, ts_vec: ColumnVector) -> ColumnVector:
    n = len(ts_vec)
    if n == 0:
        return ColumnVector(DataType.INT64, np.empty(0, dtype=np.int64))
    if ts_vec.null_mask is not None and bool(np.all(ts_vec.null_mask)):
        return ColumnVector.constant(None, DataType.INT64, n)
    if ts_vec.dtype is DataType.STRING:
        ts_vec = _cast_string_to_timestamp(ts_vec)
    elif ts_vec.dtype is not DataType.TIMESTAMP:
        raise ExecutionError(f"EXTRACT requires TIMESTAMP input, got {ts_vec.dtype.value}")

    mask = ts_vec.null_mask
    raw_us = np.where(mask, 0, ts_vec.data) if mask is not None else ts_vec.data
    ts_us = raw_us.astype("datetime64[us]")

    if part in ("YEAR", "YEARS"):
        res = ts_us.astype("datetime64[Y]").astype(np.int64) + 1970
    elif part in ("MONTH", "MONTHS"):
        res = (ts_us.astype("datetime64[M]").astype(np.int64) % 12) + 1
    elif part in ("DAY", "DAYS"):
        res = (ts_us.astype("datetime64[D]") - ts_us.astype("datetime64[M]").astype("datetime64[D]")).astype(
            np.int64
        ) + 1
    elif part in ("HOUR", "HOURS"):
        res = (ts_us.astype("datetime64[h]") - ts_us.astype("datetime64[D]").astype("datetime64[h]")).astype(
            np.int64
        )
    elif part in ("MINUTE", "MINUTES"):
        res = (ts_us.astype("datetime64[m]") - ts_us.astype("datetime64[h]").astype("datetime64[m]")).astype(
            np.int64
        )
    elif part in ("SECOND", "SECONDS"):
        res = (ts_us.astype("datetime64[s]") - ts_us.astype("datetime64[m]").astype("datetime64[s]")).astype(
            np.int64
        )
    elif part == "DOW":
        # Sunday = 0, Monday = 1, ..., Saturday = 6 (1970-01-01 was Thursday = 4)
        res = (ts_us.astype("datetime64[D]").astype(np.int64) + 4) % 7
    elif part == "ISODOW":
        # Monday = 1, ..., Sunday = 7
        res = ((ts_us.astype("datetime64[D]").astype(np.int64) + 3) % 7) + 1
    elif part == "DOY":
        res = (ts_us.astype("datetime64[D]") - ts_us.astype("datetime64[Y]").astype("datetime64[D]")).astype(
            np.int64
        ) + 1
    elif part == "QUARTER":
        month = (ts_us.astype("datetime64[M]").astype(np.int64) % 12) + 1
        res = ((month - 1) // 3) + 1
    elif part == "EPOCH":
        res = raw_us // 1_000_000
    else:
        raise ExecutionError(f"Unsupported EXTRACT part '{part}'")

    return ColumnVector(DataType.INT64, res.astype(np.int64, copy=False), mask)


def _eval_date_trunc(part: str, ts_vec: ColumnVector) -> ColumnVector:
    n = len(ts_vec)
    if n == 0:
        return ColumnVector(DataType.TIMESTAMP, np.empty(0, dtype=np.int64))
    if ts_vec.null_mask is not None and bool(np.all(ts_vec.null_mask)):
        return ColumnVector.constant(None, DataType.TIMESTAMP, n)
    if ts_vec.dtype is DataType.STRING:
        ts_vec = _cast_string_to_timestamp(ts_vec)
    elif ts_vec.dtype is not DataType.TIMESTAMP:
        raise ExecutionError(f"DATE_TRUNC requires TIMESTAMP input, got {ts_vec.dtype.value}")

    mask = ts_vec.null_mask
    raw_us = np.where(mask, 0, ts_vec.data) if mask is not None else ts_vec.data
    ts_us = raw_us.astype("datetime64[us]")

    if part in ("YEAR", "YEARS"):
        res = ts_us.astype("datetime64[Y]").astype("datetime64[us]").astype(np.int64)
    elif part in ("QUARTER", "QUARTERS"):
        months = ts_us.astype("datetime64[M]").astype(np.int64)
        q_months = (months // 3) * 3
        res = q_months.astype("datetime64[M]").astype("datetime64[us]").astype(np.int64)
    elif part in ("MONTH", "MONTHS"):
        res = ts_us.astype("datetime64[M]").astype("datetime64[us]").astype(np.int64)
    elif part in ("WEEK", "WEEKS"):
        days = ts_us.astype("datetime64[D]").astype(np.int64)
        dow_mon = (days + 3) % 7  # Monday = 0, ..., Sunday = 6
        res = (days - dow_mon).astype("datetime64[D]").astype("datetime64[us]").astype(np.int64)
    elif part in ("DAY", "DAYS"):
        res = ts_us.astype("datetime64[D]").astype("datetime64[us]").astype(np.int64)
    elif part in ("HOUR", "HOURS"):
        res = ts_us.astype("datetime64[h]").astype("datetime64[us]").astype(np.int64)
    elif part in ("MINUTE", "MINUTES"):
        res = ts_us.astype("datetime64[m]").astype("datetime64[us]").astype(np.int64)
    elif part in ("SECOND", "SECONDS"):
        res = ts_us.astype("datetime64[s]").astype("datetime64[us]").astype(np.int64)
    else:
        raise ExecutionError(f"Unsupported DATE_TRUNC part '{part}'")

    return ColumnVector(DataType.TIMESTAMP, res.astype(np.int64, copy=False), mask)


def _substr_one(s: str, start: int, length: int | None) -> str:
    if length is not None and length <= 0:
        return ""
    str_len = len(s)
    if start > 0:
        idx0 = start - 1
    elif start < 0:
        idx0 = str_len + start
    else:
        idx0 = -1
    if length is None:
        return s[max(0, idx0) :]
    end = idx0 + length
    if end <= 0:
        return ""
    return s[max(0, idx0) : end]


def _round_half_away_from_zero(arr: np.ndarray, digits: int | np.ndarray) -> np.ndarray:
    """SQL/DuckDB ROUND: half away from zero, vectorized."""
    if isinstance(digits, int):
        if digits == 0:
            return np.trunc(arr + np.copysign(0.5, arr))
        if digits > 0:
            scale = 10.0**digits
            scaled = arr * scale
            return np.trunc(scaled + np.copysign(0.5, scaled)) / scale
        scale = 10.0 ** (-digits)
        scaled = arr / scale
        return np.trunc(scaled + np.copysign(0.5, scaled)) * scale

    scale = np.power(10.0, digits.astype(np.float64))
    scaled = arr * scale
    return np.trunc(scaled + np.copysign(0.5, scaled)) / scale


def _eval_func_call(
    expr: FuncCall, chunk: DataChunk, col_cache: dict[str, ColumnVector]
) -> ColumnVector:
    name = expr.name.upper()
    args = expr.args
    n = chunk.num_rows

    if name == "COALESCE":
        if not args:
            raise ExecutionError("COALESCE requires at least 1 argument")
        evals = [(a, _eval_expr_impl(a, chunk, col_cache)) for a in args]
        types = [v.dtype for a, v in evals if not _is_untyped_null(a)]
        target = _common_dtype(types)
        if n == 0:
            return ColumnVector(target, np.empty(0, dtype=target.numpy_dtype))
        out_data = np.full(n, _default_fill(target), dtype=target.numpy_dtype)
        out_null = np.ones(n, dtype=np.bool_)
        for a, v in evals:
            coerced = _coerce_branch(v, a, target)
            take = out_null & (~coerced.is_null())
            if bool(np.any(take)):
                out_data = np.where(take, coerced.data, out_data)
                out_null = out_null & coerced.is_null()
                if not bool(np.any(out_null)):
                    break
        return ColumnVector(target, out_data, out_null if bool(np.any(out_null)) else None)

    if name == "NULLIF":
        if len(args) != 2:
            raise ExecutionError("NULLIF requires exactly 2 arguments")
        va = _eval_expr_impl(args[0], chunk, col_cache)
        vb = _eval_expr_impl(args[1], chunk, col_cache)
        if n == 0:
            return ColumnVector(va.dtype, np.empty(0, dtype=va.dtype.numpy_dtype))
        eq = _eval_compare_vectors("=", va, vb, args[0], args[1])
        is_eq = (~eq.is_null()) & eq.data
        res_null = _combine_nulls(va.null_mask, is_eq if bool(np.any(is_eq)) else None)
        return ColumnVector(va.dtype, va.data, res_null, dictionary=va.dictionary)

    if name == "ABS":
        if len(args) != 1:
            raise ExecutionError("ABS requires exactly 1 argument")
        v = _eval_expr_impl(args[0], chunk, col_cache)
        if n == 0:
            return ColumnVector(v.dtype, np.empty(0, dtype=v.dtype.numpy_dtype))
        if _is_untyped_null(args[0]):
            return ColumnVector.constant(None, DataType.INT64, n)
        if not v.dtype.is_numeric:
            raise ExecutionError(f"ABS requires numeric input, got {v.dtype.value}")
        return ColumnVector(v.dtype, np.abs(v.data), v.null_mask)

    if name == "ROUND":
        if len(args) not in (1, 2):
            raise ExecutionError("ROUND requires 1 or 2 arguments")
        v = _eval_expr_impl(args[0], chunk, col_cache)
        if _is_untyped_null(args[0]):
            return ColumnVector.constant(None, DataType.FLOAT64, n)
        if not v.dtype.is_numeric:
            raise ExecutionError(f"ROUND requires numeric input, got {v.dtype.value}")
        if n == 0:
            return ColumnVector(v.dtype, np.empty(0, dtype=v.dtype.numpy_dtype))

        if len(args) == 1:
            if v.dtype is DataType.INT64:
                return v
            safe = np.where(v.null_mask, 0.0, v.data) if v.null_mask is not None else v.data
            return ColumnVector(DataType.FLOAT64, _round_half_away_from_zero(safe, 0), v.null_mask)

        d_expr = args[1]
        if isinstance(d_expr, Literal):
            if d_expr.value is None:
                return ColumnVector.constant(None, v.dtype, n)
            digits = int(d_expr.value)
            if v.dtype is DataType.INT64 and digits >= 0:
                return v
            arr_f = v.data.astype(np.float64, copy=False)
            safe = np.where(v.null_mask, 0.0, arr_f) if v.null_mask is not None else arr_f
            res_f = _round_half_away_from_zero(safe, digits)
            if v.dtype is DataType.INT64:
                return ColumnVector(DataType.INT64, res_f.astype(np.int64), v.null_mask)
            return ColumnVector(DataType.FLOAT64, res_f, v.null_mask)

        # Negative literal via UnaryOp("-", Literal(k))
        if (
            isinstance(d_expr, UnaryOp)
            and d_expr.op == "-"
            and isinstance(d_expr.operand, Literal)
            and d_expr.operand.value is not None
        ):
            digits = -int(d_expr.operand.value)
            arr_f = v.data.astype(np.float64, copy=False)
            safe = np.where(v.null_mask, 0.0, arr_f) if v.null_mask is not None else arr_f
            res_f = _round_half_away_from_zero(safe, digits)
            if v.dtype is DataType.INT64:
                return ColumnVector(DataType.INT64, res_f.astype(np.int64), v.null_mask)
            return ColumnVector(DataType.FLOAT64, res_f, v.null_mask)

        d_vec = _eval_expr_impl(d_expr, chunk, col_cache)
        res_null = _combine_nulls(v.null_mask, d_vec.null_mask)
        if res_null is not None and bool(np.all(res_null)):
            return ColumnVector.constant(None, v.dtype, n)
        d_int = d_vec.data.astype(np.int64, copy=False)
        safe_d = np.where(d_vec.null_mask, 0, d_int) if d_vec.null_mask is not None else d_int
        arr_f = v.data.astype(np.float64, copy=False)
        safe_v = np.where(v.null_mask, 0.0, arr_f) if v.null_mask is not None else arr_f
        res_f = _round_half_away_from_zero(safe_v, safe_d)
        if v.dtype is DataType.INT64:
            return ColumnVector(DataType.INT64, res_f.astype(np.int64), res_null)
        return ColumnVector(DataType.FLOAT64, res_f, res_null)

    if name == "FLOOR":
        if len(args) != 1:
            raise ExecutionError("FLOOR requires exactly 1 argument")
        v = _eval_expr_impl(args[0], chunk, col_cache)
        if _is_untyped_null(args[0]):
            return ColumnVector.constant(None, DataType.FLOAT64, n)
        if not v.dtype.is_numeric:
            raise ExecutionError(f"FLOOR requires numeric input, got {v.dtype.value}")
        if v.dtype is DataType.INT64:
            return v
        return ColumnVector(DataType.FLOAT64, np.floor(v.data), v.null_mask)

    if name in ("CEIL", "CEILING"):
        if len(args) != 1:
            raise ExecutionError(f"{name} requires exactly 1 argument")
        v = _eval_expr_impl(args[0], chunk, col_cache)
        if _is_untyped_null(args[0]):
            return ColumnVector.constant(None, DataType.FLOAT64, n)
        if not v.dtype.is_numeric:
            raise ExecutionError(f"{name} requires numeric input, got {v.dtype.value}")
        if v.dtype is DataType.INT64:
            return v
        return ColumnVector(DataType.FLOAT64, np.ceil(v.data), v.null_mask)

    if name in ("LOWER", "UPPER"):
        if len(args) != 1:
            raise ExecutionError(f"{name} requires exactly 1 argument")
        v = _eval_expr_impl(args[0], chunk, col_cache)
        if n == 0:
            return ColumnVector(DataType.STRING, np.empty(0, dtype=object))
        if _is_untyped_null(args[0]) or (v.null_mask is not None and bool(np.all(v.null_mask))):
            return ColumnVector.constant(None, DataType.STRING, n)
        if v.dtype is not DataType.STRING:
            v = _cast_vector(v, DataType.STRING)
        is_lower = name == "LOWER"
        if v.is_dict_encoded:
            assert v.dictionary is not None
            new_dict = np.array(
                [s.lower() if is_lower else s.upper() for s in v.dictionary.tolist()],
                dtype=object,
            )
            return ColumnVector(DataType.STRING, v.data, v.null_mask, dictionary=new_dict)
        raw = _ensure_flat_string_data(v).tolist()
        arr = np.array([s.lower() if is_lower else s.upper() for s in raw], dtype=object)
        return ColumnVector(DataType.STRING, arr, v.null_mask)

    if name in ("LENGTH", "LEN", "CHAR_LENGTH", "CHARACTER_LENGTH"):
        if len(args) != 1:
            raise ExecutionError(f"{name} requires exactly 1 argument")
        v = _eval_expr_impl(args[0], chunk, col_cache)
        if n == 0:
            return ColumnVector(DataType.INT64, np.empty(0, dtype=np.int64))
        if _is_untyped_null(args[0]) or (v.null_mask is not None and bool(np.all(v.null_mask))):
            return ColumnVector.constant(None, DataType.INT64, n)
        if v.dtype is not DataType.STRING:
            v = _cast_vector(v, DataType.STRING)
        if v.is_dict_encoded:
            assert v.dictionary is not None
            if len(v.dictionary) == 0:
                return ColumnVector.constant(None, DataType.INT64, n)
            dict_lens = np.array([len(s) for s in v.dictionary.tolist()], dtype=np.int64)
            safe_codes = np.where(v.null_mask, 0, v.data) if v.null_mask is not None else v.data
            return ColumnVector(DataType.INT64, dict_lens[safe_codes], v.null_mask)
        raw = _ensure_flat_string_data(v).tolist()
        arr = np.array([len(s) for s in raw], dtype=np.int64)
        return ColumnVector(DataType.INT64, arr, v.null_mask)

    if name in ("SUBSTR", "SUBSTRING"):
        if len(args) not in (2, 3):
            raise ExecutionError(f"{name} requires 2 or 3 arguments")
        if n == 0:
            return ColumnVector(DataType.STRING, np.empty(0, dtype=object))
        s_vec = _eval_expr_impl(args[0], chunk, col_cache)
        if _is_untyped_null(args[0]) or (s_vec.null_mask is not None and bool(np.all(s_vec.null_mask))):
            return ColumnVector.constant(None, DataType.STRING, n)
        if s_vec.dtype is not DataType.STRING:
            s_vec = _cast_vector(s_vec, DataType.STRING)

        ok_start, start_const, _ = _extract_constant(args[1])
        ok_len = True
        len_const: int | None = None
        if len(args) == 3:
            ok_len, raw_len_const, _ = _extract_constant(args[2])
            if ok_len:
                if raw_len_const is None:
                    return ColumnVector.constant(None, DataType.STRING, n)
                len_const = int(raw_len_const)

        if ok_start and ok_len:
            if start_const is None:
                return ColumnVector.constant(None, DataType.STRING, n)
            st_i = int(start_const)
            if s_vec.is_dict_encoded:
                assert s_vec.dictionary is not None
                new_dict = np.array(
                    [_substr_one(s, st_i, len_const) for s in s_vec.dictionary.tolist()],
                    dtype=object,
                )
                return ColumnVector(DataType.STRING, s_vec.data, s_vec.null_mask, dictionary=new_dict)
            raw = _ensure_flat_string_data(s_vec).tolist()
            arr = np.array([_substr_one(s, st_i, len_const) for s in raw], dtype=object)
            return ColumnVector(DataType.STRING, arr, s_vec.null_mask)

        # Dynamic start / length columns
        st_vec = _eval_expr_impl(args[1], chunk, col_cache)
        res_null = _combine_nulls(s_vec.null_mask, st_vec.null_mask)
        len_vec: ColumnVector | None = None
        if len(args) == 3:
            len_vec = _eval_expr_impl(args[2], chunk, col_cache)
            res_null = _combine_nulls(res_null, len_vec.null_mask)
        if res_null is not None and bool(np.all(res_null)):
            return ColumnVector.constant(None, DataType.STRING, n)

        s_list = _ensure_flat_string_data(s_vec).tolist()
        st_list = st_vec.data.astype(np.int64, copy=False).tolist()
        if len_vec is None:
            out = [_substr_one(s, st, None) for s, st in zip(s_list, st_list)]
        else:
            ln_list = len_vec.data.astype(np.int64, copy=False).tolist()
            out = [_substr_one(s, st, ln) for s, st, ln in zip(s_list, st_list, ln_list)]
        return ColumnVector(DataType.STRING, np.array(out, dtype=object), res_null)

    if name in ("EXTRACT", "DATE_PART"):
        if len(args) != 2:
            raise ExecutionError(f"{name} requires exactly 2 arguments")
        part = _extract_part_name(args[0])
        ts_vec = _eval_expr_impl(args[1], chunk, col_cache)
        if _is_untyped_null(args[1]):
            return ColumnVector.constant(None, DataType.INT64, n)
        return _eval_extract(part, ts_vec)

    if name in ("YEAR", "MONTH", "DAY", "HOUR", "MINUTE", "SECOND", "DOW", "QUARTER"):
        if len(args) != 1:
            raise ExecutionError(f"{name} requires exactly 1 argument")
        ts_vec = _eval_expr_impl(args[0], chunk, col_cache)
        if _is_untyped_null(args[0]):
            return ColumnVector.constant(None, DataType.INT64, n)
        return _eval_extract(name, ts_vec)

    if name == "DATE_TRUNC":
        if len(args) != 2:
            raise ExecutionError("DATE_TRUNC requires exactly 2 arguments")
        part = _extract_part_name(args[0])
        ts_vec = _eval_expr_impl(args[1], chunk, col_cache)
        if _is_untyped_null(args[1]):
            return ColumnVector.constant(None, DataType.TIMESTAMP, n)
        return _eval_date_trunc(part, ts_vec)

    raise ExecutionError(f"Unsupported function '{expr.name}'")


def _resolve_column(ref: ColumnRef, chunk: DataChunk) -> ColumnVector:
    try:
        return chunk.get_column(ref.qualified)
    except ExecutionError:
        if ref.table is None:
            # Support matching bare column name against a uniquely suffixed 't.col' in joined chunks
            target = ref.name.lower()
            matches = [
                name
                for name in chunk.column_names
                if "." in name and name.split(".", 1)[1].lower() == target
            ]
            if len(matches) == 1:
                return chunk.columns[matches[0]]
        raise


def _eval_expr_impl(
    expr: Expr, chunk: DataChunk, col_cache: dict[str, ColumnVector]
) -> ColumnVector:
    n = chunk.num_rows

    if isinstance(expr, Literal):
        if expr.value is None:
            dt = expr.dtype or DataType.INT64
            return ColumnVector.constant(None, dt, n)
        dt = expr.dtype or _infer_literal_dtype(expr.value)
        val = parse_timestamp_us(expr.value) if dt is DataType.TIMESTAMP else expr.value
        return ColumnVector.constant(val, dt, n)

    if isinstance(expr, ColumnRef):
        cache_key = expr.qualified.lower()
        cached = col_cache.get(cache_key)
        if cached is not None:
            return cached
        col = _resolve_column(expr, chunk)
        if chunk.selection is not None:
            col = col.take(chunk.selection)
        col_cache[cache_key] = col
        return col

    if isinstance(expr, UnaryOp):
        op = expr.op.upper()
        val = _eval_expr_impl(expr.operand, chunk, col_cache)
        if op == "NOT":
            return _eval_not(_coerce_bool(val, expr.operand))
        if op == "-":
            if _is_untyped_null(expr.operand):
                return ColumnVector.constant(None, DataType.INT64, n)
            if not val.dtype.is_numeric:
                raise ExecutionError(f"Unary '-' unsupported for {val.dtype.value}")
            return ColumnVector(val.dtype, -val.data, val.null_mask)
        if op == "+":
            if _is_untyped_null(expr.operand):
                return ColumnVector.constant(None, DataType.INT64, n)
            if not val.dtype.is_numeric:
                raise ExecutionError(f"Unary '+' unsupported for {val.dtype.value}")
            return val
        raise ExecutionError(f"Unsupported unary operator '{expr.op}'")

    if isinstance(expr, BinaryOp):
        op = expr.op.upper()
        l_vec = _eval_expr_impl(expr.left, chunk, col_cache)
        r_vec = _eval_expr_impl(expr.right, chunk, col_cache)
        if op == "AND":
            return _eval_and(_coerce_bool(l_vec, expr.left), _coerce_bool(r_vec, expr.right))
        if op == "OR":
            return _eval_or(_coerce_bool(l_vec, expr.left), _coerce_bool(r_vec, expr.right))
        if op == "||":
            return _eval_concat(l_vec, r_vec, expr.left, expr.right)
        if op in _ARITH_OPS:
            return _eval_arithmetic(op, l_vec, r_vec, expr.left, expr.right)
        if op in _CMP_OPS:
            return _eval_compare_vectors(op, l_vec, r_vec, expr.left, expr.right)
        raise ExecutionError(f"Unsupported binary operator '{expr.op}'")

    if isinstance(expr, IsNull):
        val = _eval_expr_impl(expr.expr, chunk, col_cache)
        mask = val.is_null()
        res = (~mask) if expr.negated else mask
        return ColumnVector(DataType.BOOL, res.astype(np.bool_, copy=False), null_mask=None)

    if isinstance(expr, InList):
        return _eval_in_list(expr, chunk, col_cache)

    if isinstance(expr, Between):
        return _eval_between(expr, chunk, col_cache)

    if isinstance(expr, Like):
        return _eval_like(expr, chunk, col_cache)

    if isinstance(expr, CaseWhen):
        return _eval_case_when(expr, chunk, col_cache)

    if isinstance(expr, Cast):
        val = _eval_expr_impl(expr.expr, chunk, col_cache)
        if _is_untyped_null(expr.expr):
            return ColumnVector.constant(None, expr.target_type, n)
        return _cast_vector(val, expr.target_type)

    if isinstance(expr, FuncCall):
        return _eval_func_call(expr, chunk, col_cache)

    raise ExecutionError(f"Cannot evaluate expression node of type {type(expr).__name__}")


def eval_expr(expr: Expr, chunk: DataChunk) -> ColumnVector:
    """Evaluate an AST expression against a DataChunk (respecting chunk.selection)."""
    return _eval_expr_impl(expr, chunk, {})


def eval_filter(predicate: Expr, chunk: DataChunk) -> DataChunk:
    """Filter a DataChunk lazily using a selection vector (zero-copy late materialization)."""
    res = eval_expr(predicate, chunk)
    bool_res = _coerce_bool(res, predicate)
    mask = (~bool_res.is_null()) & bool_res.data.astype(np.bool_, copy=False)
    indices = np.flatnonzero(mask)
    return chunk.select(indices)


# ---------------------------------------------------------------------------
# Zone-Map Pruning (soundness-critical: NEVER falsely prune a matching RG)
# ---------------------------------------------------------------------------


def _extract_constant(expr: Expr) -> tuple[bool, Any, DataType | None]:
    """Return (is_constant, value, dtype) for simple constant AST expressions."""
    if isinstance(expr, Literal):
        if expr.value is None:
            return True, None, expr.dtype
        dt = expr.dtype or _infer_literal_dtype(expr.value)
        val = parse_timestamp_us(expr.value) if dt is DataType.TIMESTAMP else expr.value
        return True, val, dt

    if isinstance(expr, UnaryOp):
        ok, val, dt = _extract_constant(expr.operand)
        if not ok:
            return False, None, None
        op = expr.op.upper()
        if val is None:
            return True, None, dt
        if op == "-" and isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
            return True, -val, dt
        if op == "+" and isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
            return True, +val, dt
        if op == "NOT" and isinstance(val, bool):
            return True, not val, DataType.BOOL
        return False, None, None

    if isinstance(expr, Cast):
        ok, val, _ = _extract_constant(expr.expr)
        if not ok:
            return False, None, None
        if val is None:
            return True, None, expr.target_type
        try:
            if expr.target_type is DataType.INT64:
                if isinstance(val, str):
                    return True, _parse_int_str(val), DataType.INT64
                if isinstance(val, (float, np.floating)):
                    return True, int(np.rint(val)), DataType.INT64
                return True, int(val), DataType.INT64
            if expr.target_type is DataType.FLOAT64:
                if isinstance(val, str):
                    return True, _parse_float_str(val), DataType.FLOAT64
                return True, float(val), DataType.FLOAT64
            if expr.target_type is DataType.BOOL:
                if isinstance(val, str):
                    return True, _parse_bool_str(val), DataType.BOOL
                return True, bool(val), DataType.BOOL
            if expr.target_type is DataType.TIMESTAMP:
                return True, parse_timestamp_us(val), DataType.TIMESTAMP
            if expr.target_type is DataType.STRING:
                return True, str(val), DataType.STRING
        except Exception:
            return False, None, None

    return False, None, None


def _is_nan(val: Any) -> bool:
    return isinstance(val, (float, np.floating)) and math.isnan(float(val))


def _align_zone_bounds_and_val(
    lo: Any, hi: Any, val: Any, val_dtype: DataType | None
) -> tuple[bool, Any, Any, Any]:
    """Align zone map (lo, hi) and literal `val` to a safely comparable domain.

    Returns (comparable, aligned_lo, aligned_hi, aligned_val).
    Never raises; returns (False, ...) if types cannot be compared soundly.
    """
    if lo is None or hi is None or val is None:
        return False, None, None, None
    if _is_nan(lo) or _is_nan(hi) or _is_nan(val):
        return False, None, None, None

    # Handle datetime / date / np.datetime64 zone maps
    if isinstance(lo, (datetime, date, np.datetime64)) or isinstance(
        hi, (datetime, date, np.datetime64)
    ):
        try:
            return True, parse_timestamp_us(lo), parse_timestamp_us(hi), parse_timestamp_us(val)
        except ExecutionError:
            return False, None, None, None

    # Bool zone maps
    if isinstance(lo, (bool, np.bool_)) and isinstance(hi, (bool, np.bool_)):
        if isinstance(val, (bool, np.bool_)):
            return True, bool(lo), bool(hi), bool(val)
        return False, None, None, None

    # Int/float zone maps (including TIMESTAMP stored as int64 microseconds!)
    if (
        isinstance(lo, (int, float, np.integer, np.floating))
        and not isinstance(lo, (bool, np.bool_))
        and isinstance(hi, (int, float, np.integer, np.floating))
        and not isinstance(hi, (bool, np.bool_))
    ):
        if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
            val, (bool, np.bool_)
        ):
            return True, lo, hi, val
        if isinstance(val, (datetime, date, np.datetime64)):
            try:
                return True, lo, hi, parse_timestamp_us(val)
            except ExecutionError:
                return False, None, None, None
        if isinstance(val, str) and (val_dtype is DataType.TIMESTAMP or _looks_like_iso_timestamp(val)):
            try:
                return True, lo, hi, parse_timestamp_us(val)
            except ExecutionError:
                return False, None, None, None
        return False, None, None, None

    # String zone maps
    if isinstance(lo, str) and isinstance(hi, str):
        if isinstance(val, str):
            return True, lo, hi, val
        return False, None, None, None

    return False, None, None, None


def _lookup_zone_map(col: ColumnRef, zm_lower: dict[str, ZoneMap]) -> ZoneMap | None:
    zm = zm_lower.get(col.qualified.lower())
    if zm is not None:
        return zm
    if col.table is not None:
        return zm_lower.get(col.name.lower())
    return None


def _can_prune_cmp_col_const(
    op: str, col: ColumnRef, val: Any, val_dtype: DataType | None, zm_lower: dict[str, ZoneMap]
) -> bool:
    if op == "<>":
        op = "!="
    # Any comparison with NULL literal yields NULL -> 0 rows pass WHERE
    if val is None:
        return True

    zm = _lookup_zone_map(col, zm_lower)
    if zm is None:
        return False
    if zm.row_count <= 0 or zm.all_null:
        return True

    ok, lo, hi, v = _align_zone_bounds_and_val(zm.min_val, zm.max_val, val, val_dtype)
    if not ok:
        return False

    if op == "=":
        return bool(v < lo or v > hi)
    if op == "!=":
        return bool(lo == v and hi == v)
    if op == "<":
        return bool(lo >= v)
    if op == "<=":
        return bool(lo > v)
    if op == ">":
        return bool(hi <= v)
    if op == ">=":
        return bool(hi < v)
    return False


def _push_not_down(expr: Expr) -> Expr | None:
    """Rewrite `NOT expr` into an equivalent 3VL expression without top-level NOT, or None."""
    if isinstance(expr, Literal):
        if expr.value is None:
            return expr
        if isinstance(expr.value, bool):
            return Literal(not expr.value, DataType.BOOL)
        return None
    if isinstance(expr, UnaryOp) and expr.op.upper() == "NOT":
        return expr.operand
    if isinstance(expr, IsNull):
        return IsNull(expr.expr, negated=not expr.negated)
    if isinstance(expr, Between):
        return Between(expr.expr, expr.low, expr.high, negated=not expr.negated)
    if isinstance(expr, InList):
        return InList(expr.expr, expr.values, negated=not expr.negated)
    if isinstance(expr, BinaryOp):
        op = expr.op.upper()
        if op in _NEGATE_CMP:
            return BinaryOp(_NEGATE_CMP[op], expr.left, expr.right)
        if op == "AND":
            return BinaryOp("OR", UnaryOp("NOT", expr.left), UnaryOp("NOT", expr.right))
        if op == "OR":
            return BinaryOp("AND", UnaryOp("NOT", expr.left), UnaryOp("NOT", expr.right))
    return None


def _can_prune_expr(pred: Expr, zm_lower: dict[str, ZoneMap]) -> bool:
    if isinstance(pred, Literal):
        return pred.value is False or pred.value is None

    if isinstance(pred, UnaryOp):
        if pred.op.upper() == "NOT":
            rewritten = _push_not_down(pred.operand)
            if rewritten is not None:
                return _can_prune_expr(rewritten, zm_lower)
        return False

    if isinstance(pred, BinaryOp):
        op = pred.op.upper()
        if op == "AND":
            return _can_prune_expr(pred.left, zm_lower) or _can_prune_expr(pred.right, zm_lower)
        if op == "OR":
            return _can_prune_expr(pred.left, zm_lower) and _can_prune_expr(pred.right, zm_lower)
        if op in _CMP_OPS:
            if isinstance(pred.left, ColumnRef):
                ok, val, dt = _extract_constant(pred.right)
                if ok:
                    return _can_prune_cmp_col_const(op, pred.left, val, dt, zm_lower)
            if isinstance(pred.right, ColumnRef):
                ok, val, dt = _extract_constant(pred.left)
                if ok:
                    return _can_prune_cmp_col_const(_FLIP_CMP[op], pred.right, val, dt, zm_lower)
            # Constant vs constant comparison (e.g. 1 = 2)
            ok_l, val_l, dt_l = _extract_constant(pred.left)
            ok_r, val_r, dt_r = _extract_constant(pred.right)
            if ok_l and ok_r:
                if val_l is None or val_r is None:
                    return True
                ok_a, a_l, _, a_r = _align_zone_bounds_and_val(val_l, val_l, val_r, dt_r)
                if ok_a:
                    return not bool(_apply_cmp(op if op != "<>" else "!=", a_l, a_r))
        return False

    if isinstance(pred, IsNull):
        if isinstance(pred.expr, ColumnRef):
            zm = _lookup_zone_map(pred.expr, zm_lower)
            if zm is None:
                return False
            if zm.row_count <= 0:
                return True
            if pred.negated:
                # IS NOT NULL -> prune iff all rows are NULL
                return zm.all_null
            # IS NULL -> prune iff zero rows are NULL
            return zm.null_count == 0
        return False

    if isinstance(pred, Between):
        if not isinstance(pred.expr, ColumnRef):
            return False
        if not pred.negated:
            ge_prune = _can_prune_expr(BinaryOp(">=", pred.expr, pred.low), zm_lower)
            le_prune = _can_prune_expr(BinaryOp("<=", pred.expr, pred.high), zm_lower)
            if ge_prune or le_prune:
                return True
            # Also prune impossible range low > high (aligned in the column's domain)
            zm = _lookup_zone_map(pred.expr, zm_lower)
            ok_lo, val_lo, dt_lo = _extract_constant(pred.low)
            ok_hi, val_hi, dt_hi = _extract_constant(pred.high)
            if (
                zm is not None
                and ok_lo
                and ok_hi
                and val_lo is not None
                and val_hi is not None
            ):
                ok_a1, _, _, a_lo = _align_zone_bounds_and_val(zm.min_val, zm.max_val, val_lo, dt_lo)
                ok_a2, _, _, a_hi = _align_zone_bounds_and_val(zm.min_val, zm.max_val, val_hi, dt_hi)
                if ok_a1 and ok_a2 and a_lo > a_hi:
                    return True
            return False
        # NOT BETWEEN is 3VL-equivalent to (expr < low) OR (expr > high)
        lt_prune = _can_prune_expr(BinaryOp("<", pred.expr, pred.low), zm_lower)
        gt_prune = _can_prune_expr(BinaryOp(">", pred.expr, pred.high), zm_lower)
        return lt_prune and gt_prune

    if isinstance(pred, InList):
        if len(pred.values) == 0:
            return not pred.negated
        if not isinstance(pred.expr, ColumnRef):
            return False
        if not pred.negated:
            # col IN (v1, ..., vk) <-> (col = v1) OR ... OR (col = vk)
            # Prune only if EVERY value in the list is guaranteed not to match
            for item in pred.values:
                ok, val, dt = _extract_constant(item)
                if not ok:
                    return False
                if not _can_prune_cmp_col_const("=", pred.expr, val, dt, zm_lower):
                    return False
            return True
        # col NOT IN (v1, ..., vk) <-> (col != v1) AND ... AND (col != vk)
        # Prune if ANY value makes (col != vi) guaranteed impossible (including NULL!)
        for item in pred.values:
            ok, val, dt = _extract_constant(item)
            if ok and _can_prune_cmp_col_const("!=", pred.expr, val, dt, zm_lower):
                return True
        return False

    if isinstance(pred, Like):
        if isinstance(pred.expr, ColumnRef):
            zm = _lookup_zone_map(pred.expr, zm_lower)
            if zm is not None and (zm.row_count <= 0 or zm.all_null):
                return True
            ok, val, _ = _extract_constant(pred.pattern)
            if ok and val is None:
                return True
        return False

    return False


def can_prune_row_group(predicates: list[Expr], zone_maps: dict[str, ZoneMap]) -> bool:
    """Return True iff the row group is GUARANTEED to have 0 rows matching ALL predicates."""
    if not predicates:
        return False
    zm_lower = {k.lower(): v for k, v in zone_maps.items()}
    return any(_can_prune_expr(pred, zm_lower) for pred in predicates)


# ---------------------------------------------------------------------------
# Column Reference Extraction
# ---------------------------------------------------------------------------


def _collect_columns(expr: Expr, out: set[str], bare: bool) -> None:
    if isinstance(expr, ColumnRef):
        out.add(expr.name if bare else expr.qualified)
    elif isinstance(expr, (Literal, Star)):
        return
    elif isinstance(expr, UnaryOp):
        _collect_columns(expr.operand, out, bare)
    elif isinstance(expr, BinaryOp):
        _collect_columns(expr.left, out, bare)
        _collect_columns(expr.right, out, bare)
    elif isinstance(expr, IsNull):
        _collect_columns(expr.expr, out, bare)
    elif isinstance(expr, InList):
        _collect_columns(expr.expr, out, bare)
        for v in expr.values:
            _collect_columns(v, out, bare)
    elif isinstance(expr, Between):
        _collect_columns(expr.expr, out, bare)
        _collect_columns(expr.low, out, bare)
        _collect_columns(expr.high, out, bare)
    elif isinstance(expr, Like):
        _collect_columns(expr.expr, out, bare)
        _collect_columns(expr.pattern, out, bare)
    elif isinstance(expr, CaseWhen):
        for cond, res in expr.whens:
            _collect_columns(cond, out, bare)
            _collect_columns(res, out, bare)
        if expr.else_expr is not None:
            _collect_columns(expr.else_expr, out, bare)
    elif isinstance(expr, Cast):
        _collect_columns(expr.expr, out, bare)
    elif isinstance(expr, FuncCall):
        start_idx = (
            1
            if expr.name.upper() in ("EXTRACT", "DATE_PART", "DATE_TRUNC")
            and len(expr.args) == 2
            and isinstance(expr.args[0], ColumnRef)
            else 0
        )
        for a in expr.args[start_idx:]:
            _collect_columns(a, out, bare)
    elif isinstance(expr, AggregateCall):
        for a in expr.args:
            _collect_columns(a, out, bare)
    elif isinstance(expr, WindowCall):
        for a in expr.args:
            _collect_columns(a, out, bare)
        for p in expr.partition_by:
            _collect_columns(p, out, bare)
        for o in expr.order_by:
            _collect_columns(o.expr, out, bare)


def referenced_columns(expr: Expr) -> set[str]:
    """Return the set of all referenced column names (using `col.qualified`)."""
    out: set[str] = set()
    _collect_columns(expr, out, bare=False)
    return out


def referenced_bare_columns(expr: Expr) -> set[str]:
    """Return the set of all referenced bare column names (using `col.name`)."""
    out: set[str] = set()
    _collect_columns(expr, out, bare=True)
    return out
