"""Parallel morsel-driven query execution engine and in-memory table catalog."""

from __future__ import annotations

import inspect
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import pyarrow as pa

from vecql.ast import ExplainStmt, Expr, SelectStmt, Star
from vecql.plan import (
    AggregateNode,
    DistinctNode,
    FilterNode,
    JoinNode,
    LimitNode,
    PlanNode,
    ProjectNode,
    ScanNode,
    SortNode,
    TopNNode,
    WindowNode,
)
from vecql.types import (
    DEFAULT_CHUNK_SIZE,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
    QueryProfile,
    RowGroupMeta,
    TableSchema,
)

__all__ = ["QueryResult", "Database"]

_T = TypeVar("_T")


class _CaseInsensitiveDict(dict[str, _T]):
    """Dictionary with case-insensitive string key lookup (stores lowercase keys)."""

    def __init__(self, items: dict[str, _T] | None = None) -> None:
        super().__init__()
        if items:
            for key, value in items.items():
                self[key] = value

    def __setitem__(self, key: str, value: _T) -> None:
        super().__setitem__(key.lower(), value)

    def __getitem__(self, key: str) -> _T:
        return super().__getitem__(key.lower())

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return super().__contains__(key.lower())
        return False

    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key.lower(), default)


# ---------------------------------------------------------------------------
# Lazy sibling-module delegates (allows isolated testing & clean decoupling)
# ---------------------------------------------------------------------------


def _parse_sql(sql: str) -> SelectStmt | ExplainStmt:
    from vecql.parser import parse_sql

    return parse_sql(sql)


def _memory_table_from_arrow(table: pa.Table) -> Any:
    from vecql.storage import MemoryTable

    return MemoryTable.from_arrow(table)


def _memory_table_from_dict(data: dict[str, list[Any]]) -> Any:
    from vecql.storage import MemoryTable

    return MemoryTable.from_dict(data)


def _open_parquet_table(path: str | Path) -> Any:
    from vecql.storage import ParquetTable

    return ParquetTable(path)


def _open_vql_table(path: str | Path) -> Any:
    from vecql.storage import VqlTable

    return VqlTable(path)


def _open_csv_table(path: str | Path) -> Any:
    from vecql.storage import CsvTable

    return CsvTable(path)


def _eval_expr(expr: Expr, chunk: DataChunk) -> ColumnVector:
    from vecql.expr import eval_expr

    return eval_expr(expr, chunk)


def _eval_filter(predicate: Expr, chunk: DataChunk) -> DataChunk:
    from vecql.expr import eval_filter

    return eval_filter(predicate, chunk)


def _can_prune_row_group(predicates: list[Expr], zone_maps: dict[str, Any]) -> bool:
    from vecql.expr import can_prune_row_group

    return can_prune_row_group(predicates, zone_maps)


def _build_logical_plan(
    stmt: SelectStmt,
    catalog_schemas: dict[str, TableSchema],
    table_row_counts: dict[str, int],
) -> PlanNode:
    from vecql.optimizer import build_logical_plan

    return build_logical_plan(stmt, catalog_schemas, table_row_counts)


def _optimize_plan(plan: PlanNode, table_row_counts: dict[str, int]) -> PlanNode:
    from vecql.optimizer import optimize_plan

    return optimize_plan(plan, table_row_counts)


def _format_plan(plan: PlanNode, stats: Any = None) -> str:
    from vecql.optimizer import format_plan

    return format_plan(plan, stats=stats)


_DEFAULT_FORMAT_PLAN = _format_plan


def _execute_hash_join(
    left_chunks: Iterator[DataChunk],
    right_chunks: Iterator[DataChunk],
    join_type: str,
    left_keys: list[Expr],
    right_keys: list[Expr],
    residual_condition: Expr | None = None,
    build_side: str = "right",
    left_prefix: str | None = None,
    right_prefix: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    eval_fn: Any = None,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk]:
    from vecql.join import execute_hash_join

    return execute_hash_join(
        left_chunks=left_chunks,
        right_chunks=right_chunks,
        join_type=join_type,
        left_keys=left_keys,
        right_keys=right_keys,
        residual_condition=residual_condition,
        build_side=build_side,
        left_prefix=left_prefix,
        right_prefix=right_prefix,
        chunk_size=chunk_size,
        eval_fn=eval_fn,
        stats=stats,
    )


def _create_hash_aggregate(
    group_by: list[tuple[Expr, str]],
    aggregates: list[tuple[Any, str]],
    eval_fn: Any = None,
) -> Any:
    from vecql.aggregate import HashAggregateOperator

    return HashAggregateOperator(group_by, aggregates, eval_fn=eval_fn)


def _merge_partial_agg_states(states: list[Any]) -> DataChunk:
    if states:
        merged = type(states[0]).merge_all(states)
        return merged.finalize()
    from vecql.aggregate import PartialAggState

    return PartialAggState.merge_all(states).finalize()


def _execute_distinct(
    chunks: Iterator[DataChunk],
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk] | DataChunk:
    from vecql.aggregate import execute_distinct

    return execute_distinct(chunks, stats=stats)


def _execute_sort(
    chunks: Iterator[DataChunk],
    order_by: list[Any],
    eval_fn: Any = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk] | DataChunk:
    from vecql.sort_window import execute_sort

    return execute_sort(
        chunks,
        order_by,
        eval_fn=eval_fn,
        chunk_size=chunk_size,
        stats=stats,
    )


def _execute_topn(
    chunks: Iterator[DataChunk],
    order_by: list[Any],
    limit: int,
    offset: int = 0,
    eval_fn: Any = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk] | DataChunk:
    from vecql.sort_window import execute_topn

    return execute_topn(
        chunks,
        order_by,
        limit,
        offset=offset,
        eval_fn=eval_fn,
        chunk_size=chunk_size,
        stats=stats,
    )


def _execute_window(
    chunks: Iterator[DataChunk],
    windows: list[tuple[Any, str]],
    eval_fn: Any = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    stats: OperatorStats | None = None,
) -> Iterator[DataChunk] | DataChunk:
    from vecql.sort_window import execute_window

    return execute_window(
        chunks,
        windows,
        eval_fn=eval_fn,
        chunk_size=chunk_size,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_table_schema(table: Any) -> TableSchema:
    schema_attr = getattr(table, "schema", None)
    if callable(schema_attr):
        return schema_attr()
    if isinstance(schema_attr, TableSchema):
        return schema_attr
    raise ExecutionError(f"Table source {type(table).__name__} does not expose a TableSchema")


def _get_row_groups(table: Any) -> list[RowGroupMeta]:
    rgs_attr = getattr(table, "row_groups", None)
    if callable(rgs_attr):
        return list(rgs_attr())
    if rgs_attr is not None:
        return list(rgs_attr)
    return []


def _get_table_row_count(table: Any) -> int:
    for attr in ("num_rows", "row_count"):
        val = getattr(table, attr, None)
        if val is not None:
            return int(val() if callable(val) else val)
    return sum(rg.row_count for rg in _get_row_groups(table))


def _partition_morsels(row_group_ids: list[int], num_workers: int) -> list[list[int]]:
    """Partition row-group IDs into balanced contiguous slices for worker threads."""
    if not row_group_ids:
        return []
    workers = max(1, min(num_workers, len(row_group_ids)))
    base, rem = divmod(len(row_group_ids), workers)
    partitions: list[list[int]] = []
    idx = 0
    for w in range(workers):
        size = base + (1 if w < rem else 0)
        partitions.append(row_group_ids[idx : idx + size])
        idx += size
    return partitions


def _extract_scan_pipeline(
    node: PlanNode,
) -> tuple[ScanNode, list[FilterNode | ProjectNode]] | None:
    """Return `(scan_node, ops_bottom_up)` if `node` is `[FilterNode|ProjectNode]* -> ScanNode`."""
    ops: list[FilterNode | ProjectNode] = []
    cur: PlanNode = node
    while isinstance(cur, (FilterNode, ProjectNode)):
        ops.append(cur)
        cur = cur.child
    if isinstance(cur, ScanNode):
        ops.reverse()
        return cur, ops
    return None


def _infer_table_prefix(node: PlanNode) -> str | None:
    """Infer table alias/name prefix for join qualification from a child plan subtree."""
    if isinstance(node, ScanNode):
        return node.alias or node.table_name
    if isinstance(node, (FilterNode, LimitNode, SortNode, TopNNode, DistinctNode)):
        return _infer_table_prefix(node.child)
    return None


def _iter_chunks(result: DataChunk | Iterable[DataChunk]) -> Iterator[DataChunk]:
    if isinstance(result, DataChunk):
        yield result
    else:
        yield from result


def _close_iterator(it: Any) -> None:
    close_fn = getattr(it, "close", None)
    if callable(close_fn):
        close_fn()


def _update_partial_state(state: Any, chunk: DataChunk) -> None:
    if hasattr(state, "update"):
        state.update(chunk)
    elif hasattr(state, "consume"):
        state.consume(chunk)
    elif hasattr(state, "add"):
        state.add(chunk)
    elif hasattr(state, "accumulate"):
        state.accumulate(chunk)
    else:
        raise ExecutionError(f"PartialAggState {type(state).__name__} has no update method")


def _eval_project_chunk(
    expressions: list[tuple[Expr, str]],
    chunk: DataChunk,
) -> DataChunk:
    """Evaluate a ProjectNode's expression list against a single DataChunk."""
    out_cols: dict[str, ColumnVector] = {}
    out_names: list[str] = []

    for expr, out_name in expressions:
        if isinstance(expr, Star):
            prefix = f"{expr.table.lower()}." if expr.table else None
            for col_name in chunk.column_names:
                if prefix is None or col_name.lower().startswith(prefix):
                    vec = chunk.columns[col_name]
                    if chunk.selection is not None:
                        vec = vec.take(chunk.selection)
                    out_cols[col_name] = vec
                    out_names.append(col_name)
            continue

        vec = _eval_expr(expr, chunk)
        if (
            chunk.selection is not None
            and len(vec) != chunk.num_rows
            and len(vec) == chunk.raw_rows
        ):
            vec = vec.take(chunk.selection)
        out_cols[out_name] = vec
        out_names.append(out_name)

    return DataChunk(columns=out_cols, column_names=out_names)


def _inspect_format_plan_annotation() -> str:
    target: Any = _format_plan
    if target is _DEFAULT_FORMAT_PLAN:
        try:
            from vecql.optimizer import format_plan as real_format_plan

            target = real_format_plan
        except Exception:
            return ""
    try:
        sig = inspect.signature(target)
        param = sig.parameters.get("stats")
        if param is not None and param.annotation is not inspect.Parameter.empty:
            return str(param.annotation).lower()
    except (TypeError, ValueError):
        return ""
    return ""


def _format_plan_with_stats(
    plan: PlanNode,
    profile: QueryProfile | None = None,
    stats_by_id: dict[int, OperatorStats] | None = None,
) -> str:
    """Format a query plan, adapting to whatever `stats` shape `format_plan` accepts."""
    if profile is None and stats_by_id is None:
        return _format_plan(plan)

    ann = _inspect_format_plan_annotation()

    ops_list = profile.operators if profile is not None else []
    by_name = {op.operator: op for op in ops_list}

    if "queryprofile" in ann:
        candidates: list[Any] = [profile, stats_by_id, ops_list, by_name]
    elif "list" in ann or "sequence" in ann:
        candidates = [ops_list, stats_by_id, profile, by_name]
    elif "dict[str" in ann:
        candidates = [by_name, stats_by_id, ops_list, profile]
    else:
        candidates = [stats_by_id, ops_list, profile, by_name]

    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return _format_plan(plan, stats=candidate)
        except (TypeError, AttributeError, KeyError):
            continue

    return _format_plan(plan)


def _format_cell(value: Any) -> str:
    if value is None:
        return "NULL"
    return str(value)


# ---------------------------------------------------------------------------
# Public API: QueryResult & Database
# ---------------------------------------------------------------------------


@dataclass
class QueryResult:
    """Materialized result of a SQL query alongside execution profile and plan."""

    chunk: DataChunk
    profile: QueryProfile
    plan_text: str = ""

    @property
    def num_rows(self) -> int:
        return self.chunk.num_rows

    @property
    def columns(self) -> list[str]:
        return list(self.chunk.column_names)

    def to_dicts(self) -> list[dict[str, Any]]:
        return self.chunk.to_dicts()

    def to_rows(self) -> list[tuple[Any, ...]]:
        return self.chunk.to_rows()

    def to_arrow(self) -> pa.Table:
        return self.chunk.to_arrow()

    def pretty_table(self, max_rows: int = 20) -> str:
        """Render a clean ASCII table preview of up to `max_rows` rows."""
        cols = self.columns
        total_rows = self.num_rows
        if not cols:
            return f"({total_rows} {'row' if total_rows == 1 else 'rows'})"

        display_count = min(max(0, max_rows), total_rows)
        preview_chunk = self.chunk.slice(0, display_count) if display_count > 0 else None
        raw_rows = preview_chunk.to_rows() if preview_chunk is not None else []

        right_align = [
            self.chunk.columns[c].dtype in (DataType.INT64, DataType.FLOAT64)
            for c in cols
        ]

        # Split multiline cells so box alignment stays intact (e.g. EXPLAIN results)
        formatted_rows: list[list[list[str]]] = []
        widths = [len(c) for c in cols]
        for row in raw_rows:
            cell_lines_per_col: list[list[str]] = []
            for i, val in enumerate(row):
                text = _format_cell(val)
                lines = text.splitlines() or [""]
                for line in lines:
                    if len(line) > widths[i]:
                        widths[i] = len(line)
                cell_lines_per_col.append(lines)
            formatted_rows.append(cell_lines_per_col)

        sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        header = "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"

        out_lines = [sep, header, sep]
        for cell_lines_per_col in formatted_rows:
            row_height = max(len(lines) for lines in cell_lines_per_col)
            for line_idx in range(row_height):
                cells: list[str] = []
                for col_idx, lines in enumerate(cell_lines_per_col):
                    val_str = lines[line_idx] if line_idx < len(lines) else ""
                    if right_align[col_idx]:
                        cells.append(val_str.rjust(widths[col_idx]))
                    else:
                        cells.append(val_str.ljust(widths[col_idx]))
                out_lines.append("| " + " | ".join(cells) + " |")
        if formatted_rows:
            out_lines.append(sep)

        if display_count < total_rows:
            out_lines.append(f"(showing {display_count} of {total_rows} rows)")
        else:
            unit = "row" if total_rows == 1 else "rows"
            out_lines.append(f"({total_rows} {unit})")

        return "\n".join(out_lines)


class Database:
    """In-memory SQL catalog and morsel-driven vectorized query execution engine."""

    def __init__(self) -> None:
        self._tables: dict[str, Any] = {}

    def register(
        self,
        name: str,
        source: Any,
    ) -> None:
        """Register a TableSource, PyArrow Table, or column-dict under a case-insensitive name."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Table name must be a non-empty string")
        key = name.strip().lower()

        if isinstance(source, pa.Table):
            table_source = _memory_table_from_arrow(source)
        elif isinstance(source, dict):
            table_source = _memory_table_from_dict(source)
        elif hasattr(source, "schema") and hasattr(source, "iter_chunks"):
            table_source = source
        else:
            raise TypeError(
                f"Unsupported table source type '{type(source).__name__}'. "
                "Expected TableSource, pyarrow.Table, or dict[str, list[Any]]."
            )

        self._tables[key] = table_source

    def register_parquet(self, name: str, path: str | Path) -> None:
        self.register(name, _open_parquet_table(path))

    def register_vql(self, name: str, path: str | Path) -> None:
        self.register(name, _open_vql_table(path))

    def register_csv(self, name: str, path: str | Path) -> None:
        self.register(name, _open_csv_table(path))

    def tables(self) -> dict[str, Any]:
        return dict(self._tables)

    def _get_table(self, name: str) -> Any:
        key = name.lower()
        if key not in self._tables:
            available = sorted(self._tables.keys())
            raise ExecutionError(f"Unknown table '{name}'. Registered tables: {available}")
        return self._tables[key]

    def _catalog_metadata(self) -> tuple[_CaseInsensitiveDict[TableSchema], _CaseInsensitiveDict[int]]:
        schemas: _CaseInsensitiveDict[TableSchema] = _CaseInsensitiveDict()
        row_counts: _CaseInsensitiveDict[int] = _CaseInsensitiveDict()
        for name, table in self._tables.items():
            schemas[name] = _get_table_schema(table)
            row_counts[name] = _get_table_row_count(table)
        return schemas, row_counts

    def _build_and_optimize_plan(self, stmt: SelectStmt, optimize: bool = True) -> PlanNode:
        schemas, row_counts = self._catalog_metadata()
        plan = _build_logical_plan(stmt, schemas, row_counts)
        if optimize:
            plan = _optimize_plan(plan, row_counts)
        return plan

    def execute(
        self,
        sql: str,
        optimize: bool = True,
        threads: int = 1,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> QueryResult:
        """Parse, plan, optionally optimize, and execute a SQL query."""
        if threads < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

        t_total = time.perf_counter()

        t_parse = time.perf_counter()
        stmt = _parse_sql(sql)
        parse_ms = (time.perf_counter() - t_parse) * 1000.0

        if isinstance(stmt, ExplainStmt):
            return self._execute_explain_stmt(
                sql=sql,
                stmt=stmt,
                optimize=optimize,
                threads=threads,
                chunk_size=chunk_size,
                parse_ms=parse_ms,
                t_total=t_total,
            )

        t_plan = time.perf_counter()
        plan = self._build_and_optimize_plan(stmt, optimize=optimize)
        plan_ms = (time.perf_counter() - t_plan) * 1000.0

        profile = QueryProfile(
            sql=sql,
            parse_ms=parse_ms,
            plan_ms=plan_ms,
            optimized=optimize,
            threads=threads,
        )
        stats_by_id: dict[int, OperatorStats] = {}

        t_exec = time.perf_counter()
        chunks = list(
            self._exec_node(
                plan,
                profile=profile,
                stats_by_id=stats_by_id,
                threads=threads,
                chunk_size=chunk_size,
            )
        )
        result_chunk = DataChunk.concat(chunks)
        profile.exec_ms = (time.perf_counter() - t_exec) * 1000.0
        profile.total_ms = (time.perf_counter() - t_total) * 1000.0

        plan_text = _format_plan_with_stats(plan, profile=profile, stats_by_id=stats_by_id)
        return QueryResult(chunk=result_chunk, profile=profile, plan_text=plan_text)

    def _execute_explain_stmt(
        self,
        sql: str,
        stmt: ExplainStmt,
        optimize: bool,
        threads: int,
        chunk_size: int,
        parse_ms: float,
        t_total: float,
    ) -> QueryResult:
        t_plan = time.perf_counter()
        plan = self._build_and_optimize_plan(stmt.query, optimize=optimize)
        plan_ms = (time.perf_counter() - t_plan) * 1000.0

        profile = QueryProfile(
            sql=sql,
            parse_ms=parse_ms,
            plan_ms=plan_ms,
            optimized=optimize,
            threads=threads,
        )
        stats_by_id: dict[int, OperatorStats] = {}

        if stmt.analyze:
            t_exec = time.perf_counter()
            for _ in self._exec_node(
                plan,
                profile=profile,
                stats_by_id=stats_by_id,
                threads=threads,
                chunk_size=chunk_size,
            ):
                pass
            profile.exec_ms = (time.perf_counter() - t_exec) * 1000.0
            plan_text = _format_plan_with_stats(plan, profile=profile, stats_by_id=stats_by_id)
        else:
            profile.exec_ms = 0.0
            plan_text = _format_plan(plan)

        profile.total_ms = (time.perf_counter() - t_total) * 1000.0

        plan_vec = ColumnVector.from_pylist([plan_text], DataType.STRING)
        plan_chunk = DataChunk(columns={"plan": plan_vec}, column_names=["plan"])
        return QueryResult(chunk=plan_chunk, profile=profile, plan_text=plan_text)

    def explain(
        self,
        sql: str,
        analyze: bool = False,
        optimize: bool = True,
        threads: int = 1,
    ) -> str:
        """Return the formatted query plan (and runtime stats if `analyze=True`)."""
        if threads < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")

        stmt = _parse_sql(sql)
        if isinstance(stmt, ExplainStmt):
            select_stmt = stmt.query
            do_analyze = analyze or stmt.analyze
        else:
            select_stmt = stmt
            do_analyze = analyze

        plan = self._build_and_optimize_plan(select_stmt, optimize=optimize)
        if not do_analyze:
            return _format_plan(plan)

        profile = QueryProfile(sql=sql, optimized=optimize, threads=threads)
        stats_by_id: dict[int, OperatorStats] = {}
        t_exec = time.perf_counter()
        for _ in self._exec_node(
            plan,
            profile=profile,
            stats_by_id=stats_by_id,
            threads=threads,
            chunk_size=DEFAULT_CHUNK_SIZE,
        ):
            pass
        profile.exec_ms = (time.perf_counter() - t_exec) * 1000.0
        profile.total_ms = profile.exec_ms
        return _format_plan_with_stats(plan, profile=profile, stats_by_id=stats_by_id)

    # -----------------------------------------------------------------------
    # PlanNode execution dispatch
    # -----------------------------------------------------------------------

    def _register_stats(
        self,
        node: PlanNode,
        operator_name: str,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
    ) -> OperatorStats:
        stats = OperatorStats(operator=operator_name)
        profile.operators.append(stats)
        stats_by_id[id(node)] = stats
        return stats

    def _exec_node(
        self,
        node: PlanNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        if isinstance(node, ScanNode):
            return self._exec_scan(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, FilterNode):
            if threads > 1:
                pipeline = _extract_scan_pipeline(node)
                if pipeline is not None:
                    return self._exec_parallel_scan_pipeline(
                        pipeline[0],
                        pipeline[1],
                        profile=profile,
                        stats_by_id=stats_by_id,
                        threads=threads,
                        chunk_size=chunk_size,
                    )
            return self._exec_filter(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, ProjectNode):
            if threads > 1 and node.child is not None:
                pipeline = _extract_scan_pipeline(node)
                if pipeline is not None:
                    return self._exec_parallel_scan_pipeline(
                        pipeline[0],
                        pipeline[1],
                        profile=profile,
                        stats_by_id=stats_by_id,
                        threads=threads,
                        chunk_size=chunk_size,
                    )
            return self._exec_project(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, JoinNode):
            return self._exec_join(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, AggregateNode):
            return self._exec_aggregate(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, DistinctNode):
            return self._exec_distinct(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, WindowNode):
            return self._exec_window(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, SortNode):
            return self._exec_sort(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, TopNNode):
            return self._exec_topn(node, profile, stats_by_id, threads, chunk_size)
        if isinstance(node, LimitNode):
            return self._exec_limit(node, profile, stats_by_id, threads, chunk_size)
        raise ExecutionError(f"Unsupported plan node: {type(node).__name__}")

    # -----------------------------------------------------------------------
    # ScanNode (with zone-map pruning & optional morsel parallelism)
    # -----------------------------------------------------------------------

    def _prune_row_groups(
        self,
        table: Any,
        filters: list[Expr],
    ) -> tuple[list[RowGroupMeta], list[int], int]:
        row_groups = _get_row_groups(table)
        kept_rgs: list[int] = []
        pruned_count = 0
        for rg in row_groups:
            if filters and _can_prune_row_group(filters, rg.zone_maps):
                pruned_count += 1
            else:
                kept_rgs.append(rg.row_group_id)
        return row_groups, kept_rgs, pruned_count

    def _scan_schema(self, table: Any, columns: list[str] | None) -> TableSchema:
        full_schema = _get_table_schema(table)
        if columns is None:
            return full_schema
        return full_schema.subset(columns)

    def _exec_scan(
        self,
        node: ScanNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        label = (
            f"Scan({node.table_name} AS {node.alias})"
            if node.alias
            else f"Scan({node.table_name})"
        )
        stats = self._register_stats(node, label, profile, stats_by_id)
        table = self._get_table(node.table_name)
        scan_schema = self._scan_schema(table, node.columns)

        t_prune = time.perf_counter()
        row_groups, kept_rgs, pruned_count = self._prune_row_groups(table, node.filters)
        stats.row_groups_total = len(row_groups)
        stats.row_groups_pruned = pruned_count
        stats.elapsed_ms += (time.perf_counter() - t_prune) * 1000.0

        if row_groups and not kept_rgs:
            yield DataChunk.empty(scan_schema)
            return

        if threads > 1 and len(kept_rgs) >= 2:
            yield from self._scan_morsels_parallel(
                table=table,
                node=node,
                kept_rgs=kept_rgs,
                scan_schema=scan_schema,
                stats=stats,
                threads=threads,
                chunk_size=chunk_size,
            )
            return

        rg_arg = kept_rgs if row_groups else None
        chunk_iter = iter(
            table.iter_chunks(
                columns=node.columns,
                row_group_ids=rg_arg,
                chunk_size=chunk_size,
            )
        )
        emitted_any = False
        try:
            while True:
                t0 = time.perf_counter()
                try:
                    chunk = next(chunk_iter)
                except StopIteration:
                    stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    break
                stats.rows_in += chunk.num_rows
                for pred in node.filters:
                    chunk = _eval_filter(pred, chunk)
                    if chunk.num_rows == 0:
                        break
                stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                if chunk.num_rows > 0:
                    stats.rows_out += chunk.num_rows
                    stats.chunks_out += 1
                    emitted_any = True
                    yield chunk
        finally:
            _close_iterator(chunk_iter)

        if not emitted_any:
            yield DataChunk.empty(scan_schema)

    def _scan_morsels_parallel(
        self,
        table: Any,
        node: ScanNode,
        kept_rgs: list[int],
        scan_schema: TableSchema,
        stats: OperatorStats,
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        partitions = _partition_morsels(kept_rgs, threads)
        stats.extra["morsel_workers"] = len(partitions)
        stats.extra["parallel"] = True

        def _worker(rg_slice: list[int]) -> tuple[list[DataChunk], int, int]:
            local_chunks: list[DataChunk] = []
            w_rows_in = 0
            w_rows_out = 0
            for chunk in table.iter_chunks(
                columns=node.columns,
                row_group_ids=rg_slice,
                chunk_size=chunk_size,
            ):
                w_rows_in += chunk.num_rows
                for pred in node.filters:
                    chunk = _eval_filter(pred, chunk)
                    if chunk.num_rows == 0:
                        break
                if chunk.num_rows > 0:
                    w_rows_out += chunk.num_rows
                    local_chunks.append(chunk)
            return local_chunks, w_rows_in, w_rows_out

        t0 = time.perf_counter()
        emitted_any = False
        with ThreadPoolExecutor(max_workers=len(partitions)) as pool:
            futures = [pool.submit(_worker, part) for part in partitions]
            try:
                for fut in futures:
                    local_chunks, w_in, w_out = fut.result()
                    stats.rows_in += w_in
                    stats.rows_out += w_out
                    stats.chunks_out += len(local_chunks)
                    stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    for chunk in local_chunks:
                        emitted_any = True
                        yield chunk
                    t0 = time.perf_counter()
            finally:
                for fut in futures:
                    fut.cancel()

        if not emitted_any:
            yield DataChunk.empty(scan_schema)

    def _exec_parallel_scan_pipeline(
        self,
        scan_node: ScanNode,
        ops_bottom_up: list[FilterNode | ProjectNode],
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        """Run `[FilterNode|ProjectNode]* -> ScanNode` in parallel across row-group morsels."""
        table = self._get_table(scan_node.table_name)
        row_groups, kept_rgs, pruned_count = self._prune_row_groups(table, scan_node.filters)

        if len(kept_rgs) < 2:
            # Fall back to standard sequential execution when fewer than 2 kept row groups
            top_node = ops_bottom_up[-1]
            if isinstance(top_node, FilterNode):
                yield from self._exec_filter(top_node, profile, stats_by_id, 1, chunk_size)
            else:
                yield from self._exec_project(top_node, profile, stats_by_id, 1, chunk_size)
            return

        # Register operator stats in top-down pre-order to match sequential traversal
        ops_top_down = list(reversed(ops_bottom_up))
        op_stats_top_down = [
            self._register_stats(
                op,
                "Filter" if isinstance(op, FilterNode) else "Project",
                profile,
                stats_by_id,
            )
            for op in ops_top_down
        ]
        op_stats_bottom_up = list(reversed(op_stats_top_down))

        scan_label = (
            f"Scan({scan_node.table_name} AS {scan_node.alias})"
            if scan_node.alias
            else f"Scan({scan_node.table_name})"
        )
        scan_stats = self._register_stats(scan_node, scan_label, profile, stats_by_id)
        scan_stats.row_groups_total = len(row_groups)
        scan_stats.row_groups_pruned = pruned_count

        partitions = _partition_morsels(kept_rgs, threads)
        scan_stats.extra["morsel_workers"] = len(partitions)
        scan_stats.extra["parallel"] = True

        def _worker(
            rg_slice: list[int],
        ) -> tuple[list[DataChunk], int, int, int, list[int], list[int], list[int]]:
            local_chunks: list[DataChunk] = []
            w_scan_in = 0
            w_scan_out = 0
            w_scan_chunks = 0
            w_op_in = [0] * len(ops_bottom_up)
            w_op_out = [0] * len(ops_bottom_up)
            w_op_chunks = [0] * len(ops_bottom_up)

            for chunk in table.iter_chunks(
                columns=scan_node.columns,
                row_group_ids=rg_slice,
                chunk_size=chunk_size,
            ):
                w_scan_in += chunk.num_rows
                for pred in scan_node.filters:
                    chunk = _eval_filter(pred, chunk)
                    if chunk.num_rows == 0:
                        break
                if chunk.num_rows == 0:
                    continue
                w_scan_out += chunk.num_rows
                w_scan_chunks += 1

                for i, op in enumerate(ops_bottom_up):
                    w_op_in[i] += chunk.num_rows
                    if isinstance(op, FilterNode):
                        chunk = _eval_filter(op.predicate, chunk)
                    else:
                        chunk = _eval_project_chunk(op.expressions, chunk)
                    if chunk.num_rows == 0:
                        break
                    w_op_out[i] += chunk.num_rows
                    w_op_chunks[i] += 1

                if chunk.num_rows > 0:
                    local_chunks.append(chunk)

            return (
                local_chunks,
                w_scan_in,
                w_scan_out,
                w_scan_chunks,
                w_op_in,
                w_op_out,
                w_op_chunks,
            )

        t0 = time.perf_counter()
        emitted_any = False
        with ThreadPoolExecutor(max_workers=len(partitions)) as pool:
            futures = [pool.submit(_worker, part) for part in partitions]
            try:
                for fut in futures:
                    (
                        local_chunks,
                        w_scan_in,
                        w_scan_out,
                        w_scan_chunks,
                        w_op_in,
                        w_op_out,
                        w_op_chunks,
                    ) = fut.result()
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    scan_stats.rows_in += w_scan_in
                    scan_stats.rows_out += w_scan_out
                    scan_stats.chunks_out += w_scan_chunks
                    scan_stats.elapsed_ms += elapsed
                    for i, st in enumerate(op_stats_bottom_up):
                        st.rows_in += w_op_in[i]
                        st.rows_out += w_op_out[i]
                        st.chunks_out += w_op_chunks[i]
                        st.extra["parallel"] = True
                    for chunk in local_chunks:
                        emitted_any = True
                        yield chunk
                    t0 = time.perf_counter()
            finally:
                for fut in futures:
                    fut.cancel()

        if not emitted_any:
            empty_chunk = DataChunk.empty(self._scan_schema(table, scan_node.columns))
            for op in ops_bottom_up:
                if isinstance(op, ProjectNode):
                    empty_chunk = _eval_project_chunk(op.expressions, empty_chunk)
            yield empty_chunk

    # -----------------------------------------------------------------------
    # FilterNode & ProjectNode
    # -----------------------------------------------------------------------

    def _exec_filter(
        self,
        node: FilterNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        stats = self._register_stats(node, "Filter", profile, stats_by_id)
        child_iter = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)
        emitted_any = False
        empty_template: DataChunk | None = None
        try:
            for chunk in child_iter:
                stats.rows_in += chunk.num_rows
                if chunk.num_rows == 0:
                    empty_template = chunk
                    continue
                t0 = time.perf_counter()
                filtered = _eval_filter(node.predicate, chunk)
                stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                if filtered.num_rows > 0:
                    stats.rows_out += filtered.num_rows
                    stats.chunks_out += 1
                    emitted_any = True
                    yield filtered
                else:
                    empty_template = filtered
        finally:
            _close_iterator(child_iter)

        if not emitted_any and empty_template is not None:
            yield empty_template.slice(0, 0).materialize()

    def _exec_project(
        self,
        node: ProjectNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        stats = self._register_stats(node, "Project", profile, stats_by_id)

        if node.child is None:
            dummy = DataChunk(
                columns={"__one__": ColumnVector.constant(1, DataType.INT64, 1)},
                column_names=["__one__"],
            )
            t0 = time.perf_counter()
            out = _eval_project_chunk(node.expressions, dummy)
            stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
            stats.rows_in = 1
            stats.rows_out = out.num_rows
            stats.chunks_out = 1 if out.num_rows > 0 else 0
            yield out
            return

        child_iter = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)
        emitted_any = False
        empty_template: DataChunk | None = None
        try:
            for chunk in child_iter:
                stats.rows_in += chunk.num_rows
                t0 = time.perf_counter()
                out = _eval_project_chunk(node.expressions, chunk)
                stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                if out.num_rows > 0:
                    stats.rows_out += out.num_rows
                    stats.chunks_out += 1
                    emitted_any = True
                    yield out
                else:
                    empty_template = out
        finally:
            _close_iterator(child_iter)

        if not emitted_any and empty_template is not None:
            yield empty_template

    # -----------------------------------------------------------------------
    # JoinNode
    # -----------------------------------------------------------------------

    def _exec_join(
        self,
        node: JoinNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        stats = self._register_stats(node, f"HashJoin({node.join_type})", profile, stats_by_id)
        left_prefix = _infer_table_prefix(node.left)
        right_prefix = _infer_table_prefix(node.right)
        left_chunks = self._exec_node(node.left, profile, stats_by_id, threads, chunk_size)
        right_chunks = self._exec_node(node.right, profile, stats_by_id, threads, chunk_size)

        t0 = time.perf_counter()
        out_iter = _execute_hash_join(
            left_chunks=left_chunks,
            right_chunks=right_chunks,
            join_type=node.join_type,
            left_keys=node.left_keys,
            right_keys=node.right_keys,
            residual_condition=node.residual_condition,
            build_side=node.build_side,
            left_prefix=left_prefix,
            right_prefix=right_prefix,
            chunk_size=chunk_size,
            eval_fn=_eval_expr,
            stats=stats,
        )
        own_rows_out = 0
        own_chunks_out = 0
        try:
            for chunk in _iter_chunks(out_iter):
                if chunk.num_rows > 0:
                    own_rows_out += chunk.num_rows
                    own_chunks_out += 1
                yield chunk
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if stats.rows_out == 0 and own_rows_out > 0:
                stats.rows_out = own_rows_out
            if stats.chunks_out == 0 and own_chunks_out > 0:
                stats.chunks_out = own_chunks_out
            if stats.elapsed_ms == 0.0:
                stats.elapsed_ms = elapsed_ms

    # -----------------------------------------------------------------------
    # AggregateNode (with Morsel-Driven Parallel Thread-Local PartialAggState)
    # -----------------------------------------------------------------------

    def _exec_aggregate(
        self,
        node: AggregateNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        if threads > 1:
            pipeline = _extract_scan_pipeline(node.child)
            if pipeline is not None:
                scan_node, ops_bottom_up = pipeline
                table = self._get_table(scan_node.table_name)
                row_groups, kept_rgs, pruned_count = self._prune_row_groups(
                    table, scan_node.filters
                )
                if len(kept_rgs) >= 2:
                    yield from self._exec_parallel_aggregate(
                        agg_node=node,
                        scan_node=scan_node,
                        ops_bottom_up=ops_bottom_up,
                        table=table,
                        row_groups=row_groups,
                        kept_rgs=kept_rgs,
                        pruned_count=pruned_count,
                        profile=profile,
                        stats_by_id=stats_by_id,
                        threads=threads,
                        chunk_size=chunk_size,
                    )
                    return

        stats = self._register_stats(node, "HashAggregate", profile, stats_by_id)
        agg_op = _create_hash_aggregate(node.group_by, node.aggregates, eval_fn=_eval_expr)
        child_chunks = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)

        t0 = time.perf_counter()
        out = agg_op.execute(child_chunks, stats=stats)
        own_rows_out = 0
        own_chunks_out = 0
        for chunk in _iter_chunks(out):
            if chunk.num_rows > 0:
                own_rows_out += chunk.num_rows
                own_chunks_out += 1
            yield chunk
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if stats.rows_out == 0 and own_rows_out > 0:
            stats.rows_out = own_rows_out
        if stats.chunks_out == 0 and own_chunks_out > 0:
            stats.chunks_out = own_chunks_out
        if stats.elapsed_ms == 0.0:
            stats.elapsed_ms = elapsed_ms

    def _exec_parallel_aggregate(
        self,
        agg_node: AggregateNode,
        scan_node: ScanNode,
        ops_bottom_up: list[FilterNode | ProjectNode],
        table: Any,
        row_groups: list[RowGroupMeta],
        kept_rgs: list[int],
        pruned_count: int,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        """Morsel-driven parallel aggregation with thread-local PartialAggState merge."""
        agg_stats = self._register_stats(agg_node, "HashAggregate", profile, stats_by_id)

        ops_top_down = list(reversed(ops_bottom_up))
        op_stats_top_down = [
            self._register_stats(
                op,
                "Filter" if isinstance(op, FilterNode) else "Project",
                profile,
                stats_by_id,
            )
            for op in ops_top_down
        ]
        op_stats_bottom_up = list(reversed(op_stats_top_down))

        scan_label = (
            f"Scan({scan_node.table_name} AS {scan_node.alias})"
            if scan_node.alias
            else f"Scan({scan_node.table_name})"
        )
        scan_stats = self._register_stats(scan_node, scan_label, profile, stats_by_id)
        scan_stats.row_groups_total = len(row_groups)
        scan_stats.row_groups_pruned = pruned_count

        agg_op = _create_hash_aggregate(agg_node.group_by, agg_node.aggregates, eval_fn=_eval_expr)
        partitions = _partition_morsels(kept_rgs, threads)

        agg_stats.extra["parallel"] = True
        agg_stats.extra["morsel_workers"] = len(partitions)
        scan_stats.extra["parallel"] = True
        scan_stats.extra["morsel_workers"] = len(partitions)

        def _worker(
            rg_slice: list[int],
        ) -> tuple[Any, int, int, int, list[int], list[int], list[int], int]:
            state = agg_op.create_partial_state()
            w_scan_in = 0
            w_scan_out = 0
            w_scan_chunks = 0
            w_op_in = [0] * len(ops_bottom_up)
            w_op_out = [0] * len(ops_bottom_up)
            w_op_chunks = [0] * len(ops_bottom_up)
            w_agg_in = 0

            for chunk in table.iter_chunks(
                columns=scan_node.columns,
                row_group_ids=rg_slice,
                chunk_size=chunk_size,
            ):
                w_scan_in += chunk.num_rows
                for pred in scan_node.filters:
                    chunk = _eval_filter(pred, chunk)
                    if chunk.num_rows == 0:
                        break
                if chunk.num_rows == 0:
                    continue
                w_scan_out += chunk.num_rows
                w_scan_chunks += 1

                for i, op in enumerate(ops_bottom_up):
                    w_op_in[i] += chunk.num_rows
                    if isinstance(op, FilterNode):
                        chunk = _eval_filter(op.predicate, chunk)
                    else:
                        chunk = _eval_project_chunk(op.expressions, chunk)
                    if chunk.num_rows == 0:
                        break
                    w_op_out[i] += chunk.num_rows
                    w_op_chunks[i] += 1

                if chunk.num_rows > 0:
                    w_agg_in += chunk.num_rows
                    _update_partial_state(state, chunk)

            return (
                state,
                w_scan_in,
                w_scan_out,
                w_scan_chunks,
                w_op_in,
                w_op_out,
                w_op_chunks,
                w_agg_in,
            )

        t0 = time.perf_counter()
        states: list[Any] = []
        with ThreadPoolExecutor(max_workers=len(partitions)) as pool:
            futures = [pool.submit(_worker, part) for part in partitions]
            for fut in futures:
                (
                    state,
                    w_scan_in,
                    w_scan_out,
                    w_scan_chunks,
                    w_op_in,
                    w_op_out,
                    w_op_chunks,
                    w_agg_in,
                ) = fut.result()
                states.append(state)
                scan_stats.rows_in += w_scan_in
                scan_stats.rows_out += w_scan_out
                scan_stats.chunks_out += w_scan_chunks
                for i, st in enumerate(op_stats_bottom_up):
                    st.rows_in += w_op_in[i]
                    st.rows_out += w_op_out[i]
                    st.chunks_out += w_op_chunks[i]
                    st.extra["parallel"] = True
                agg_stats.rows_in += w_agg_in

        result_chunk = _merge_partial_agg_states(states)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        agg_stats.elapsed_ms = elapsed_ms
        agg_stats.rows_out = result_chunk.num_rows
        agg_stats.chunks_out = 1 if result_chunk.num_rows > 0 else 0
        yield result_chunk

    # -----------------------------------------------------------------------
    # DistinctNode, WindowNode, SortNode, TopNNode, LimitNode
    # -----------------------------------------------------------------------

    def _exec_distinct(
        self,
        node: DistinctNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        stats = self._register_stats(node, "Distinct", profile, stats_by_id)
        child_chunks = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)
        t0 = time.perf_counter()
        out = _execute_distinct(child_chunks, stats=stats)
        own_rows_out = 0
        own_chunks_out = 0
        for chunk in _iter_chunks(out):
            if chunk.num_rows > 0:
                own_rows_out += chunk.num_rows
                own_chunks_out += 1
            yield chunk
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if stats.rows_out == 0 and own_rows_out > 0:
            stats.rows_out = own_rows_out
        if stats.chunks_out == 0 and own_chunks_out > 0:
            stats.chunks_out = own_chunks_out
        if stats.elapsed_ms == 0.0:
            stats.elapsed_ms = elapsed_ms

    def _exec_window(
        self,
        node: WindowNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        stats = self._register_stats(node, "Window", profile, stats_by_id)
        child_chunks = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)
        t0 = time.perf_counter()
        out = _execute_window(
            child_chunks,
            node.windows,
            eval_fn=_eval_expr,
            chunk_size=chunk_size,
            stats=stats,
        )
        own_rows_out = 0
        own_chunks_out = 0
        for chunk in _iter_chunks(out):
            if chunk.num_rows > 0:
                own_rows_out += chunk.num_rows
                own_chunks_out += 1
            yield chunk
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if stats.rows_out == 0 and own_rows_out > 0:
            stats.rows_out = own_rows_out
        if stats.chunks_out == 0 and own_chunks_out > 0:
            stats.chunks_out = own_chunks_out
        if stats.elapsed_ms == 0.0:
            stats.elapsed_ms = elapsed_ms

    def _exec_sort(
        self,
        node: SortNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        stats = self._register_stats(node, "Sort", profile, stats_by_id)
        child_chunks = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)
        t0 = time.perf_counter()
        out = _execute_sort(
            child_chunks,
            node.order_by,
            eval_fn=_eval_expr,
            chunk_size=chunk_size,
            stats=stats,
        )
        own_rows_out = 0
        own_chunks_out = 0
        for chunk in _iter_chunks(out):
            if chunk.num_rows > 0:
                own_rows_out += chunk.num_rows
                own_chunks_out += 1
            yield chunk
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if stats.rows_out == 0 and own_rows_out > 0:
            stats.rows_out = own_rows_out
        if stats.chunks_out == 0 and own_chunks_out > 0:
            stats.chunks_out = own_chunks_out
        if stats.elapsed_ms == 0.0:
            stats.elapsed_ms = elapsed_ms

    def _exec_topn(
        self,
        node: TopNNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        stats = self._register_stats(node, f"TopN(limit={node.limit})", profile, stats_by_id)
        child_chunks = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)
        t0 = time.perf_counter()
        out = _execute_topn(
            child_chunks,
            node.order_by,
            limit=node.limit,
            offset=node.offset,
            eval_fn=_eval_expr,
            chunk_size=chunk_size,
            stats=stats,
        )
        own_rows_out = 0
        own_chunks_out = 0
        for chunk in _iter_chunks(out):
            if chunk.num_rows > 0:
                own_rows_out += chunk.num_rows
                own_chunks_out += 1
            yield chunk
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if stats.rows_out == 0 and own_rows_out > 0:
            stats.rows_out = own_rows_out
        if stats.chunks_out == 0 and own_chunks_out > 0:
            stats.chunks_out = own_chunks_out
        if stats.elapsed_ms == 0.0:
            stats.elapsed_ms = elapsed_ms

    def _exec_limit(
        self,
        node: LimitNode,
        profile: QueryProfile,
        stats_by_id: dict[int, OperatorStats],
        threads: int,
        chunk_size: int,
    ) -> Iterator[DataChunk]:
        label = f"Limit(limit={node.limit}, offset={node.offset})"
        stats = self._register_stats(node, label, profile, stats_by_id)
        offset = max(0, node.offset)
        limit = node.limit

        child_iter = self._exec_node(node.child, profile, stats_by_id, threads, chunk_size)
        skipped = 0
        emitted = 0
        empty_template: DataChunk | None = None

        try:
            if limit is not None and limit <= 0:
                t0 = time.perf_counter()
                for chunk in child_iter:
                    empty_template = chunk.slice(0, 0)
                    break
                stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                if empty_template is not None:
                    yield empty_template.materialize()
                return

            for chunk in child_iter:
                t0 = time.perf_counter()
                stats.rows_in += chunk.num_rows
                if chunk.num_rows == 0:
                    empty_template = chunk
                    stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    continue

                start = 0
                if skipped < offset:
                    to_skip = min(offset - skipped, chunk.num_rows)
                    skipped += to_skip
                    start = to_skip
                    if start >= chunk.num_rows:
                        empty_template = chunk.slice(0, 0)
                        stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                        continue

                avail = chunk.num_rows - start
                take = min(avail, limit - emitted) if limit is not None else avail
                if take > 0:
                    out = (
                        chunk
                        if (start == 0 and take == chunk.num_rows)
                        else chunk.slice(start, take)
                    )
                    emitted += out.num_rows
                    stats.rows_out += out.num_rows
                    stats.chunks_out += 1
                    stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0
                    yield out
                else:
                    stats.elapsed_ms += (time.perf_counter() - t0) * 1000.0

                if limit is not None and emitted >= limit:
                    break
        finally:
            _close_iterator(child_iter)

        if emitted == 0 and empty_template is not None:
            yield empty_template.slice(0, 0).materialize()
