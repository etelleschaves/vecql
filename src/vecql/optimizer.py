"""Logical planner, rule/cost-based query optimizer, and plan tree formatter for vecql.

Note on ScanNode.filters semantics:
    Pushed-down predicates attached to ``ScanNode.filters`` are BOTH used for
    zone-map row-group pruning AND evaluated as row-level filters inside the
    scan operator. Therefore, once a predicate is pushed onto ``ScanNode.filters``,
    no duplicate ``FilterNode`` is kept above that ``ScanNode``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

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
    JoinClause,
    Like,
    Literal,
    OrderByItem,
    SelectItem,
    SelectStmt,
    Star,
    SubqueryRef,
    TableExpr,
    TableRef,
    UnaryOp,
    WindowCall,
)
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
from vecql.types import DataType, OperatorStats, PlanError, TableSchema

__all__ = [
    "build_logical_plan",
    "optimize_plan",
    "format_plan",
    "default_expr_name",
    "collect_columns",
]

_VALID_JOIN_TYPES = {"INNER", "LEFT", "RIGHT", "FULL", "SEMI", "ANTI", "CROSS"}

_NEGATED_CMP_OPS: dict[str, str] = {
    "=": "!=",
    "!=": "=",
    "<": ">=",
    "<=": ">",
    ">": "<=",
    ">=": "<",
}


# ---------------------------------------------------------------------------
# AST utilities (self-contained, zero runtime dependency on expression module)
# ---------------------------------------------------------------------------


def collect_columns(expr: Expr) -> set[str]:
    """Return the set of column references (qualified when table is set) in ``expr``."""
    return {ref.qualified for ref in _collect_column_refs(expr)}


def _collect_column_refs(expr: Expr) -> set[ColumnRef]:
    """Collect all ``ColumnRef`` nodes appearing anywhere inside ``expr``."""
    refs: set[ColumnRef] = set()

    def walk(node: Expr) -> None:
        if isinstance(node, ColumnRef):
            refs.add(node)
        elif isinstance(node, (Literal, Star)):
            return
        elif isinstance(node, UnaryOp):
            walk(node.operand)
        elif isinstance(node, BinaryOp):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, IsNull):
            walk(node.expr)
        elif isinstance(node, InList):
            walk(node.expr)
            for v in node.values:
                walk(v)
        elif isinstance(node, Between):
            walk(node.expr)
            walk(node.low)
            walk(node.high)
        elif isinstance(node, Like):
            walk(node.expr)
            walk(node.pattern)
        elif isinstance(node, CaseWhen):
            for cond, val in node.whens:
                walk(cond)
                walk(val)
            if node.else_expr is not None:
                walk(node.else_expr)
        elif isinstance(node, Cast):
            walk(node.expr)
        elif isinstance(node, FuncCall):
            for arg in node.args:
                walk(arg)
        elif isinstance(node, AggregateCall):
            for arg in node.args:
                walk(arg)
        elif isinstance(node, WindowCall):
            for arg in node.args:
                walk(arg)
            for part in node.partition_by:
                walk(part)
            for item in node.order_by:
                walk(item.expr)

    walk(expr)
    return refs


def default_expr_name(expr: Expr) -> str:
    """Generate a deterministic, human-readable default output column name for ``expr``."""
    if isinstance(expr, ColumnRef):
        return expr.name
    if isinstance(expr, Literal):
        if expr.value is None:
            return "NULL"
        if isinstance(expr.value, bool):
            return "true" if expr.value else "false"
        return str(expr.value)
    if isinstance(expr, Star):
        return f"{expr.table}.*" if expr.table else "*"
    if isinstance(expr, UnaryOp):
        inner = default_expr_name(expr.operand)
        if expr.op.upper() == "NOT":
            return f"NOT {inner}"
        return f"{expr.op}{inner}"
    if isinstance(expr, BinaryOp):
        return f"{default_expr_name(expr.left)} {expr.op} {default_expr_name(expr.right)}"
    if isinstance(expr, IsNull):
        suffix = "IS NOT NULL" if expr.negated else "IS NULL"
        return f"{default_expr_name(expr.expr)} {suffix}"
    if isinstance(expr, InList):
        op = "NOT IN" if expr.negated else "IN"
        vals = ", ".join(default_expr_name(v) for v in expr.values)
        return f"{default_expr_name(expr.expr)} {op} ({vals})"
    if isinstance(expr, Between):
        op = "NOT BETWEEN" if expr.negated else "BETWEEN"
        return (
            f"{default_expr_name(expr.expr)} {op} "
            f"{default_expr_name(expr.low)} AND {default_expr_name(expr.high)}"
        )
    if isinstance(expr, Like):
        kw = "ILIKE" if expr.case_insensitive else "LIKE"
        if expr.negated:
            kw = f"NOT {kw}"
        return f"{default_expr_name(expr.expr)} {kw} {default_expr_name(expr.pattern)}"
    if isinstance(expr, CaseWhen):
        return "case"
    if isinstance(expr, Cast):
        return f"CAST({default_expr_name(expr.expr)} AS {expr.target_type.value})"
    if isinstance(expr, FuncCall):
        args = ", ".join(default_expr_name(a) for a in expr.args)
        return f"{expr.name.lower()}({args})"
    if isinstance(expr, AggregateCall):
        if not expr.args or (len(expr.args) == 1 and isinstance(expr.args[0], Star)):
            return f"{expr.name.lower()}(*)"
        prefix = "distinct " if expr.distinct else ""
        args = ", ".join(default_expr_name(a) for a in expr.args)
        return f"{expr.name.lower()}({prefix}{args})"
    if isinstance(expr, WindowCall):
        args = ", ".join(default_expr_name(a) for a in expr.args)
        return f"{expr.func.lower()}({args})"
    return "expr"


def _contains_aggregate(expr: Expr) -> bool:
    if isinstance(expr, AggregateCall):
        return True
    if isinstance(expr, UnaryOp):
        return _contains_aggregate(expr.operand)
    if isinstance(expr, BinaryOp):
        return _contains_aggregate(expr.left) or _contains_aggregate(expr.right)
    if isinstance(expr, IsNull):
        return _contains_aggregate(expr.expr)
    if isinstance(expr, InList):
        return _contains_aggregate(expr.expr) or any(_contains_aggregate(v) for v in expr.values)
    if isinstance(expr, Between):
        return (
            _contains_aggregate(expr.expr)
            or _contains_aggregate(expr.low)
            or _contains_aggregate(expr.high)
        )
    if isinstance(expr, Like):
        return _contains_aggregate(expr.expr) or _contains_aggregate(expr.pattern)
    if isinstance(expr, CaseWhen):
        return any(
            _contains_aggregate(c) or _contains_aggregate(v) for c, v in expr.whens
        ) or (expr.else_expr is not None and _contains_aggregate(expr.else_expr))
    if isinstance(expr, Cast):
        return _contains_aggregate(expr.expr)
    if isinstance(expr, FuncCall):
        return any(_contains_aggregate(a) for a in expr.args)
    if isinstance(expr, WindowCall):
        return (
            any(_contains_aggregate(a) for a in expr.args)
            or any(_contains_aggregate(p) for p in expr.partition_by)
            or any(_contains_aggregate(o.expr) for o in expr.order_by)
        )
    return False


def _contains_window(expr: Expr) -> bool:
    if isinstance(expr, WindowCall):
        return True
    if isinstance(expr, UnaryOp):
        return _contains_window(expr.operand)
    if isinstance(expr, BinaryOp):
        return _contains_window(expr.left) or _contains_window(expr.right)
    if isinstance(expr, IsNull):
        return _contains_window(expr.expr)
    if isinstance(expr, InList):
        return _contains_window(expr.expr) or any(_contains_window(v) for v in expr.values)
    if isinstance(expr, Between):
        return (
            _contains_window(expr.expr)
            or _contains_window(expr.low)
            or _contains_window(expr.high)
        )
    if isinstance(expr, Like):
        return _contains_window(expr.expr) or _contains_window(expr.pattern)
    if isinstance(expr, CaseWhen):
        return any(_contains_window(c) or _contains_window(v) for c, v in expr.whens) or (
            expr.else_expr is not None and _contains_window(expr.else_expr)
        )
    if isinstance(expr, Cast):
        return _contains_window(expr.expr)
    if isinstance(expr, FuncCall):
        return any(_contains_window(a) for a in expr.args)
    if isinstance(expr, AggregateCall):
        return any(_contains_window(a) for a in expr.args)
    return False


def _collect_aggregates(expr: Expr, out: list[AggregateCall]) -> None:
    """Collect ``AggregateCall`` nodes in deterministic left-to-right order."""
    if isinstance(expr, AggregateCall):
        out.append(expr)
        return
    if isinstance(expr, UnaryOp):
        _collect_aggregates(expr.operand, out)
    elif isinstance(expr, BinaryOp):
        _collect_aggregates(expr.left, out)
        _collect_aggregates(expr.right, out)
    elif isinstance(expr, IsNull):
        _collect_aggregates(expr.expr, out)
    elif isinstance(expr, InList):
        _collect_aggregates(expr.expr, out)
        for v in expr.values:
            _collect_aggregates(v, out)
    elif isinstance(expr, Between):
        _collect_aggregates(expr.expr, out)
        _collect_aggregates(expr.low, out)
        _collect_aggregates(expr.high, out)
    elif isinstance(expr, Like):
        _collect_aggregates(expr.expr, out)
        _collect_aggregates(expr.pattern, out)
    elif isinstance(expr, CaseWhen):
        for cond, val in expr.whens:
            _collect_aggregates(cond, out)
            _collect_aggregates(val, out)
        if expr.else_expr is not None:
            _collect_aggregates(expr.else_expr, out)
    elif isinstance(expr, Cast):
        _collect_aggregates(expr.expr, out)
    elif isinstance(expr, FuncCall):
        for a in expr.args:
            _collect_aggregates(a, out)
    elif isinstance(expr, WindowCall):
        for a in expr.args:
            _collect_aggregates(a, out)
        for p in expr.partition_by:
            _collect_aggregates(p, out)
        for o in expr.order_by:
            _collect_aggregates(o.expr, out)


def _collect_windows(expr: Expr, out: list[WindowCall]) -> None:
    """Collect ``WindowCall`` nodes in deterministic left-to-right order."""
    if isinstance(expr, WindowCall):
        out.append(expr)
        return
    if isinstance(expr, UnaryOp):
        _collect_windows(expr.operand, out)
    elif isinstance(expr, BinaryOp):
        _collect_windows(expr.left, out)
        _collect_windows(expr.right, out)
    elif isinstance(expr, IsNull):
        _collect_windows(expr.expr, out)
    elif isinstance(expr, InList):
        _collect_windows(expr.expr, out)
        for v in expr.values:
            _collect_windows(v, out)
    elif isinstance(expr, Between):
        _collect_windows(expr.expr, out)
        _collect_windows(expr.low, out)
        _collect_windows(expr.high, out)
    elif isinstance(expr, Like):
        _collect_windows(expr.expr, out)
        _collect_windows(expr.pattern, out)
    elif isinstance(expr, CaseWhen):
        for cond, val in expr.whens:
            _collect_windows(cond, out)
            _collect_windows(val, out)
        if expr.else_expr is not None:
            _collect_windows(expr.else_expr, out)
    elif isinstance(expr, Cast):
        _collect_windows(expr.expr, out)
    elif isinstance(expr, FuncCall):
        for a in expr.args:
            _collect_windows(a, out)


def _transform_expr(expr: Expr, fn: Any) -> Expr:
    """Recursively rewrite an expression top-down; ``fn`` returns a replacement or None to recurse."""
    replaced = fn(expr)
    if replaced is not None:
        return replaced
    if isinstance(expr, (Literal, ColumnRef, Star)):
        return expr
    if isinstance(expr, UnaryOp):
        return UnaryOp(expr.op, _transform_expr(expr.operand, fn))
    if isinstance(expr, BinaryOp):
        return BinaryOp(
            expr.op,
            _transform_expr(expr.left, fn),
            _transform_expr(expr.right, fn),
        )
    if isinstance(expr, IsNull):
        return IsNull(_transform_expr(expr.expr, fn), expr.negated)
    if isinstance(expr, InList):
        return InList(
            _transform_expr(expr.expr, fn),
            tuple(_transform_expr(v, fn) for v in expr.values),
            expr.negated,
        )
    if isinstance(expr, Between):
        return Between(
            _transform_expr(expr.expr, fn),
            _transform_expr(expr.low, fn),
            _transform_expr(expr.high, fn),
            expr.negated,
        )
    if isinstance(expr, Like):
        return Like(
            _transform_expr(expr.expr, fn),
            _transform_expr(expr.pattern, fn),
            expr.case_insensitive,
            expr.negated,
        )
    if isinstance(expr, CaseWhen):
        return CaseWhen(
            tuple(
                (_transform_expr(c, fn), _transform_expr(v, fn))
                for c, v in expr.whens
            ),
            _transform_expr(expr.else_expr, fn) if expr.else_expr is not None else None,
        )
    if isinstance(expr, Cast):
        return Cast(_transform_expr(expr.expr, fn), expr.target_type)
    if isinstance(expr, FuncCall):
        return FuncCall(expr.name, tuple(_transform_expr(a, fn) for a in expr.args))
    if isinstance(expr, AggregateCall):
        return AggregateCall(
            expr.name,
            tuple(_transform_expr(a, fn) for a in expr.args),
            expr.distinct,
        )
    if isinstance(expr, WindowCall):
        return WindowCall(
            expr.func,
            tuple(_transform_expr(a, fn) for a in expr.args),
            tuple(_transform_expr(p, fn) for p in expr.partition_by),
            tuple(
                OrderByItem(_transform_expr(o.expr, fn), o.ascending, o.nulls_first)
                for o in expr.order_by
            ),
        )
    return expr


def _split_conjuncts(expr: Expr) -> list[Expr]:
    """Flatten nested ``AND`` expressions into a list of individual predicates."""
    if isinstance(expr, BinaryOp) and expr.op.upper() == "AND":
        return _split_conjuncts(expr.left) + _split_conjuncts(expr.right)
    return [expr]


def _combine_conjuncts(preds: list[Expr]) -> Expr | None:
    """Combine a list of predicates with left-associated ``AND``."""
    if not preds:
        return None
    acc = preds[0]
    for p in preds[1:]:
        acc = BinaryOp("AND", acc, p)
    return acc


def _make_unique_name(base: str, used: set[str]) -> str:
    if base.lower() not in used:
        used.add(base.lower())
        return base
    idx = 1
    while f"{base}_{idx}".lower() in used:
        idx += 1
    name = f"{base}_{idx}"
    used.add(name.lower())
    return name


# ---------------------------------------------------------------------------
# Logical Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BoundColumn:
    """Internal column provenance tracked during logical planning."""

    output_name: str
    base_name: str
    table: str | None = None


def _lookup_catalog(
    table_name: str, catalog_schemas: dict[str, TableSchema]
) -> tuple[str, TableSchema]:
    if table_name in catalog_schemas:
        return table_name, catalog_schemas[table_name]
    lower = table_name.lower()
    for name, schema in catalog_schemas.items():
        if name.lower() == lower:
            return name, schema
    raise PlanError(
        f"Unknown table '{table_name}'. Available tables: {sorted(catalog_schemas.keys())}"
    )


def _lookup_row_count(
    table_name: str, table_row_counts: dict[str, int] | None
) -> int | None:
    if not table_row_counts:
        return None
    if table_name in table_row_counts:
        return table_row_counts[table_name]
    lower = table_name.lower()
    for name, count in table_row_counts.items():
        if name.lower() == lower:
            return count
    return None


def build_logical_plan(
    stmt: SelectStmt,
    catalog_schemas: dict[str, TableSchema],
    table_row_counts: dict[str, int] | None = None,
) -> PlanNode:
    """Build an unoptimized logical ``PlanNode`` tree from a parsed ``SelectStmt``."""
    plan, _ = _build_select_plan(stmt, catalog_schemas, table_row_counts, cte_defs={})
    return plan


def _build_select_plan(
    stmt: SelectStmt,
    catalog_schemas: dict[str, TableSchema],
    table_row_counts: dict[str, int] | None,
    cte_defs: dict[str, tuple[SelectStmt, dict[str, tuple[SelectStmt, Any]]]],
) -> tuple[PlanNode, list[_BoundColumn]]:
    # 1. Register CTEs incrementally so later CTEs can reference earlier ones.
    local_ctes = dict(cte_defs)
    for cte in stmt.ctes:
        cte_key = cte.name.lower()
        # Capture CTE scope visible to this CTE (earlier CTEs only).
        local_ctes[cte_key] = (cte.query, dict(local_ctes))

    if stmt.from_table is None:
        raise PlanError("SELECT statement requires a FROM clause")

    if stmt.limit is not None and stmt.limit < 0:
        raise PlanError(f"LIMIT must be non-negative, got {stmt.limit}")
    if stmt.offset < 0:
        raise PlanError(f"OFFSET must be non-negative, got {stmt.offset}")

    # 2. Resolve FROM and JOINs.
    plan, input_cols = _build_table_expr(
        stmt.from_table, catalog_schemas, table_row_counts, local_ctes
    )
    for jc in stmt.joins:
        plan, input_cols = _build_join(
            plan, input_cols, jc, catalog_schemas, table_row_counts, local_ctes
        )

    # 3. WHERE filter.
    if stmt.where is not None:
        if _contains_aggregate(stmt.where):
            raise PlanError("Aggregate functions are not allowed in WHERE clause")
        if _contains_window(stmt.where):
            raise PlanError("Window functions are not allowed in WHERE clause")
        plan = FilterNode(child=plan, predicate=stmt.where)

    # Build a helper map of SELECT aliases for GROUP BY / HAVING / ORDER BY resolution.
    select_alias_exprs: dict[str, Expr] = {}
    for item in stmt.items:
        if item.alias is not None:
            select_alias_exprs[item.alias.lower()] = item.expr

    # 4. Aggregation (GROUP BY / AggregateCall / HAVING).
    has_agg = (
        bool(stmt.group_by)
        or stmt.having is not None
        or any(_contains_aggregate(item.expr) for item in stmt.items)
        or any(_contains_aggregate(o.expr) for o in stmt.order_by)
    )

    working_items: list[SelectItem] = list(stmt.items)
    working_order_by: list[OrderByItem] = list(stmt.order_by)
    current_cols: list[_BoundColumn] = list(input_cols)

    if has_agg:
        plan, current_cols, working_items, working_order_by = _build_aggregation(
            plan=plan,
            input_cols=input_cols,
            stmt=stmt,
            select_alias_exprs=select_alias_exprs,
        )

    # 5. Window functions.
    windows_found: list[WindowCall] = []
    for item in working_items:
        _collect_windows(item.expr, windows_found)
    for ob in working_order_by:
        _collect_windows(ob.expr, windows_found)

    if windows_found:
        used_names = {c.output_name.lower() for c in current_cols}
        win_map: dict[WindowCall, str] = {}
        window_list: list[tuple[WindowCall, str]] = []
        for w in windows_found:
            if w not in win_map:
                w_name = _make_unique_name(default_expr_name(w), used_names)
                win_map[w] = w_name
                window_list.append((w, w_name))

        plan = WindowNode(child=plan, windows=window_list)
        for _, w_name in window_list:
            current_cols.append(_BoundColumn(output_name=w_name, base_name=w_name, table=None))

        def _replace_win(e: Expr) -> Expr | None:
            if isinstance(e, WindowCall) and e in win_map:
                return ColumnRef(win_map[e])
            return None

        working_items = [
            SelectItem(_transform_expr(it.expr, _replace_win), it.alias)
            for it in working_items
        ]
        working_order_by = [
            OrderByItem(_transform_expr(ob.expr, _replace_win), ob.ascending, ob.nulls_first)
            for ob in working_order_by
        ]

    # 6. Expand SELECT items (including * and table.*).
    proj_expressions, output_cols = _expand_select_items(working_items, current_cols)

    # 7. DISTINCT, ORDER BY, LIMIT / OFFSET.
    has_limit = stmt.limit is not None or stmt.offset > 0
    if not working_order_by:
        plan = ProjectNode(child=plan, expressions=proj_expressions)
        if stmt.distinct:
            plan = DistinctNode(child=plan)
        if has_limit:
            plan = LimitNode(child=plan, limit=stmt.limit, offset=stmt.offset)
        return plan, output_cols

    # Determine whether ORDER BY can run after ProjectNode (preferred so Limit+Sort fuse cleanly)
    # or must run before ProjectNode (when referencing pre-projection columns not in SELECT).
    post_proj_order = _try_bind_order_by_post_project(
        working_order_by, proj_expressions, output_cols
    )

    if post_proj_order is not None:
        plan = ProjectNode(child=plan, expressions=proj_expressions)
        if stmt.distinct:
            plan = DistinctNode(child=plan)
        plan = SortNode(child=plan, order_by=post_proj_order)
        if has_limit:
            plan = LimitNode(child=plan, limit=stmt.limit, offset=stmt.offset)
        return plan, output_cols

    # Pre-projection ORDER BY (e.g., SELECT a FROM t ORDER BY b DESC LIMIT 5).
    if stmt.distinct:
        raise PlanError("ORDER BY expressions must appear in SELECT list when DISTINCT is used")

    pre_proj_order = _bind_order_by_pre_project(working_order_by, proj_expressions)
    plan = SortNode(child=plan, order_by=pre_proj_order)
    if has_limit:
        plan = LimitNode(child=plan, limit=stmt.limit, offset=stmt.offset)
    plan = ProjectNode(child=plan, expressions=proj_expressions)
    return plan, output_cols


def _build_table_expr(
    table_expr: TableExpr,
    catalog_schemas: dict[str, TableSchema],
    table_row_counts: dict[str, int] | None,
    cte_defs: dict[str, tuple[SelectStmt, Any]],
) -> tuple[PlanNode, list[_BoundColumn]]:
    if isinstance(table_expr, TableRef):
        cte_key = table_expr.name.lower()
        if cte_key in cte_defs:
            cte_stmt, cte_scope = cte_defs[cte_key]
            cte_plan, cte_cols = _build_select_plan(
                cte_stmt, catalog_schemas, table_row_counts, cte_scope
            )
            eff_alias = table_expr.alias or table_expr.name
            if isinstance(cte_plan, ScanNode):
                cte_plan.alias = eff_alias
            else:
                setattr(cte_plan, "_alias", eff_alias)
            bound = [
                _BoundColumn(
                    output_name=c.output_name,
                    base_name=c.base_name,
                    table=eff_alias,
                )
                for c in cte_cols
            ]
            return cte_plan, bound

        actual_name, schema = _lookup_catalog(table_expr.name, catalog_schemas)
        est_rows = _lookup_row_count(actual_name, table_row_counts)
        scan = ScanNode(
            table_name=actual_name,
            alias=table_expr.alias,
            columns=None,
            filters=[],
            estimated_rows=est_rows,
        )
        # Store schema column order as non-field metadata for optimizer passes.
        setattr(scan, "_schema_columns", list(schema.names))
        eff_table = table_expr.alias or actual_name
        bound = [
            _BoundColumn(output_name=c.name, base_name=c.name, table=eff_table)
            for c in schema.columns
        ]
        return scan, bound

    if isinstance(table_expr, SubqueryRef):
        sub_plan, sub_cols = _build_select_plan(
            table_expr.query, catalog_schemas, table_row_counts, cte_defs
        )
        if isinstance(sub_plan, ScanNode):
            sub_plan.alias = table_expr.alias
        else:
            setattr(sub_plan, "_alias", table_expr.alias)
        bound = [
            _BoundColumn(
                output_name=c.output_name,
                base_name=c.base_name,
                table=table_expr.alias,
            )
            for c in sub_cols
        ]
        return sub_plan, bound

    raise PlanError(f"Unsupported table expression: {type(table_expr).__name__}")


def _classify_join_expr(
    expr: Expr,
    left_cols: list[_BoundColumn],
    right_cols: list[_BoundColumn],
) -> str:
    """Classify an expression's column references as 'const', 'left', 'right', or 'both'."""
    refs = _collect_column_refs(expr)
    if not refs:
        return "const"

    uses_left = False
    uses_right = False

    for ref in refs:
        if ref.table is not None:
            t_low = ref.table.lower()
            n_low = ref.name.lower()
            in_left = any(
                c.table is not None
                and c.table.lower() == t_low
                and c.base_name.lower() == n_low
                for c in left_cols
            )
            in_right = any(
                c.table is not None
                and c.table.lower() == t_low
                and c.base_name.lower() == n_low
                for c in right_cols
            )
        else:
            n_low = ref.name.lower()
            in_left = any(c.base_name.lower() == n_low for c in left_cols)
            in_right = any(c.base_name.lower() == n_low for c in right_cols)

        if not in_left and not in_right:
            raise PlanError(f"Unknown column '{ref.qualified}' in JOIN condition")
        if in_left and in_right:
            raise PlanError(f"Ambiguous column '{ref.qualified}' in JOIN condition")

        uses_left = uses_left or in_left
        uses_right = uses_right or in_right

    if uses_left and uses_right:
        return "both"
    if uses_left:
        return "left"
    if uses_right:
        return "right"
    return "const"


def _build_join(
    left_plan: PlanNode,
    left_cols: list[_BoundColumn],
    jc: JoinClause,
    catalog_schemas: dict[str, TableSchema],
    table_row_counts: dict[str, int] | None,
    cte_defs: dict[str, tuple[SelectStmt, Any]],
) -> tuple[PlanNode, list[_BoundColumn]]:
    join_type = jc.join_type.upper()
    if join_type not in _VALID_JOIN_TYPES:
        raise PlanError(f"Unsupported join type '{jc.join_type}'")

    right_plan, right_cols = _build_table_expr(
        jc.right, catalog_schemas, table_row_counts, cte_defs
    )

    left_keys: list[Expr] = []
    right_keys: list[Expr] = []
    residuals: list[Expr] = []

    if join_type == "CROSS":
        if jc.on is not None:
            raise PlanError("CROSS JOIN cannot specify an ON condition")
    else:
        if jc.on is None:
            raise PlanError(f"{join_type} JOIN requires an ON condition")
        if _contains_aggregate(jc.on) or _contains_window(jc.on):
            raise PlanError("Aggregate or window functions are not allowed in JOIN ON clause")

        for term in _split_conjuncts(jc.on):
            if isinstance(term, BinaryOp) and term.op == "=":
                l_side = _classify_join_expr(term.left, left_cols, right_cols)
                r_side = _classify_join_expr(term.right, left_cols, right_cols)
                if l_side == "left" and r_side == "right":
                    left_keys.append(term.left)
                    right_keys.append(term.right)
                elif l_side == "right" and r_side == "left":
                    left_keys.append(term.right)
                    right_keys.append(term.left)
                else:
                    residuals.append(term)
            else:
                # Validate all column references in non-equi join conditions.
                _classify_join_expr(term, left_cols, right_cols)
                residuals.append(term)

    join_node = JoinNode(
        left=left_plan,
        right=right_plan,
        join_type=join_type,
        left_keys=left_keys,
        right_keys=right_keys,
        residual_condition=_combine_conjuncts(residuals),
        build_side="right",
    )

    if join_type in ("SEMI", "ANTI"):
        combined_cols = list(left_cols)
    else:
        combined_cols = list(left_cols) + list(right_cols)

    return join_node, combined_cols


def _build_aggregation(
    plan: PlanNode,
    input_cols: list[_BoundColumn],
    stmt: SelectStmt,
    select_alias_exprs: dict[str, Expr],
) -> tuple[PlanNode, list[_BoundColumn], list[SelectItem], list[OrderByItem]]:
    input_col_names = {c.base_name.lower() for c in input_cols}
    used_names: set[str] = set()

    group_by_list: list[tuple[Expr, str]] = []
    group_expr_map: dict[Expr, str] = {}
    group_col_ref_map: list[tuple[ColumnRef, str]] = []

    # Resolve GROUP BY expressions (supporting SELECT aliases and 1-based ordinals).
    for g_raw in stmt.group_by:
        g_expr = g_raw
        if (
            isinstance(g_raw, Literal)
            and isinstance(g_raw.value, int)
            and not isinstance(g_raw.value, bool)
            and 1 <= g_raw.value <= len(stmt.items)
        ):
            candidate = stmt.items[g_raw.value - 1].expr
            if not _contains_aggregate(candidate) and not _contains_window(candidate):
                g_expr = candidate
        elif (
            isinstance(g_raw, ColumnRef)
            and g_raw.table is None
            and g_raw.name.lower() not in input_col_names
            and g_raw.name.lower() in select_alias_exprs
        ):
            candidate = select_alias_exprs[g_raw.name.lower()]
            if not _contains_aggregate(candidate) and not _contains_window(candidate):
                g_expr = candidate

        if _contains_aggregate(g_expr) or _contains_window(g_expr):
            raise PlanError("Aggregate or window functions are not allowed in GROUP BY")

        base_name = default_expr_name(g_expr)
        if base_name.lower() in used_names and isinstance(g_expr, ColumnRef) and g_expr.table:
            base_name = g_expr.qualified
        g_name = _make_unique_name(base_name, used_names)

        group_by_list.append((g_expr, g_name))
        group_expr_map[g_expr] = g_name
        if isinstance(g_expr, ColumnRef):
            group_col_ref_map.append((g_expr, g_name))

    # Expand SELECT aliases in HAVING before collecting aggregates.
    having_expr = stmt.having
    if having_expr is not None:
        having_expr = _expand_aliases_for_having(having_expr, select_alias_exprs, used_names)

    # Collect & deduplicate all AggregateCalls from SELECT, HAVING, and ORDER BY.
    raw_aggs: list[AggregateCall] = []
    for item in stmt.items:
        _collect_aggregates(item.expr, raw_aggs)
    if having_expr is not None:
        _collect_aggregates(having_expr, raw_aggs)
    for ob in stmt.order_by:
        _collect_aggregates(ob.expr, raw_aggs)

    agg_map: dict[AggregateCall, str] = {}
    agg_list: list[tuple[AggregateCall, str]] = []
    for agg in raw_aggs:
        if agg not in agg_map:
            agg_name = _make_unique_name(default_expr_name(agg), used_names)
            agg_map[agg] = agg_name
            agg_list.append((agg, agg_name))

    agg_node = AggregateNode(child=plan, group_by=group_by_list, aggregates=agg_list)
    plan = agg_node

    def _rewrite_post_agg(expr: Expr) -> Expr:
        def _repl(e: Expr) -> Expr | None:
            if isinstance(e, AggregateCall) and e in agg_map:
                return ColumnRef(agg_map[e])
            if e in group_expr_map:
                return ColumnRef(group_expr_map[e])
            if isinstance(e, ColumnRef):
                # Match case-insensitively against group-by ColumnRefs.
                matches: list[str] = []
                for g_ref, g_name in group_col_ref_map:
                    if e.table is not None and g_ref.table is not None:
                        if (
                            e.table.lower() == g_ref.table.lower()
                            and e.name.lower() == g_ref.name.lower()
                        ):
                            return ColumnRef(g_name)
                    elif e.name.lower() == g_ref.name.lower():
                        matches.append(g_name)
                if len(matches) == 1:
                    return ColumnRef(matches[0])
            return None

        return _transform_expr(expr, _repl)

    # Apply HAVING filter after AggregateNode.
    if having_expr is not None:
        if _contains_window(having_expr):
            raise PlanError("Window functions are not allowed in HAVING clause")
        rewritten_having = _rewrite_post_agg(having_expr)
        plan = FilterNode(child=plan, predicate=rewritten_having)

    # Rewrite SELECT items and ORDER BY items against AggregateNode output.
    rewritten_items: list[SelectItem] = []
    for item in stmt.items:
        if isinstance(item.expr, Star):
            rewritten_items.append(item)
        else:
            rewritten_items.append(SelectItem(_rewrite_post_agg(item.expr), item.alias))

    rewritten_order_by = [
        OrderByItem(_rewrite_post_agg(ob.expr), ob.ascending, ob.nulls_first)
        for ob in stmt.order_by
    ]

    agg_out_cols = [
        _BoundColumn(output_name=name, base_name=name, table=None)
        for _, name in group_by_list
    ] + [
        _BoundColumn(output_name=name, base_name=name, table=None)
        for _, name in agg_list
    ]
    return plan, agg_out_cols, rewritten_items, rewritten_order_by


def _expand_aliases_for_having(
    having: Expr,
    select_alias_exprs: dict[str, Expr],
    group_names: set[str],
) -> Expr:
    def _repl(e: Expr) -> Expr | None:
        if (
            isinstance(e, ColumnRef)
            and e.table is None
            and e.name.lower() not in group_names
            and e.name.lower() in select_alias_exprs
        ):
            return select_alias_exprs[e.name.lower()]
        return None

    return _transform_expr(having, _repl)


def _expand_select_items(
    items: list[SelectItem],
    current_cols: list[_BoundColumn],
) -> tuple[list[tuple[Expr, str]], list[_BoundColumn]]:
    proj: list[tuple[Expr, str]] = []
    out_cols: list[_BoundColumn] = []

    distinct_tables = {c.table.lower() for c in current_cols if c.table is not None}
    multi_table = len(distinct_tables) > 1
    used_out_names: set[str] = set()

    for item in items:
        if isinstance(item.expr, Star):
            if item.expr.table is not None:
                t_low = item.expr.table.lower()
                matched = [
                    c for c in current_cols if c.table is not None and c.table.lower() == t_low
                ]
                if not matched:
                    raise PlanError(f"Unknown table or alias '{item.expr.table}' in '{item.expr.table}.*'")
            else:
                matched = list(current_cols)

            # Count base_name occurrences among matched cols to detect collisions.
            base_counts: dict[str, int] = {}
            for c in matched:
                k = c.base_name.lower()
                base_counts[k] = base_counts.get(k, 0) + 1

            for c in matched:
                ref = ColumnRef(c.base_name, c.table) if (multi_table and c.table) else ColumnRef(c.output_name)
                candidate = (
                    f"{c.table}.{c.base_name}"
                    if base_counts[c.base_name.lower()] > 1 and c.table is not None
                    else c.base_name
                )
                out_name = _make_unique_name(candidate, used_out_names)
                proj.append((ref, out_name))
                out_cols.append(_BoundColumn(output_name=out_name, base_name=out_name, table=c.table))
        else:
            out_name = item.alias if item.alias is not None else default_expr_name(item.expr)
            used_out_names.add(out_name.lower())
            proj.append((item.expr, out_name))
            out_cols.append(_BoundColumn(output_name=out_name, base_name=out_name, table=None))

    return proj, out_cols


def _try_bind_order_by_post_project(
    order_by: list[OrderByItem],
    proj_expressions: list[tuple[Expr, str]],
    output_cols: list[_BoundColumn],
) -> list[OrderByItem] | None:
    """Rewrite ORDER BY items to reference ProjectNode outputs if all columns are available."""
    out_names_lower = {name.lower(): name for _, name in proj_expressions}
    expr_to_out: dict[Expr, str] = {}
    colref_to_out: list[tuple[ColumnRef, str]] = []
    for expr, name in proj_expressions:
        expr_to_out.setdefault(expr, name)
        if isinstance(expr, ColumnRef):
            colref_to_out.append((expr, name))

    bound_items: list[OrderByItem] = []

    for ob in order_by:
        raw_expr = ob.expr

        # 1-based ordinal (e.g., ORDER BY 1 DESC).
        if (
            isinstance(raw_expr, Literal)
            and isinstance(raw_expr.value, int)
            and not isinstance(raw_expr.value, bool)
            and 1 <= raw_expr.value <= len(proj_expressions)
        ):
            target_name = proj_expressions[raw_expr.value - 1][1]
            bound_items.append(OrderByItem(ColumnRef(target_name), ob.ascending, ob.nulls_first))
            continue

        def _repl(e: Expr) -> Expr | None:
            # First check bare ColumnRef against explicit output names/aliases.
            if isinstance(e, ColumnRef) and e.table is None:
                if e.name.lower() in out_names_lower:
                    return ColumnRef(out_names_lower[e.name.lower()])
            # Check exact expression match against projected expressions.
            if e in expr_to_out:
                return ColumnRef(expr_to_out[e])
            # Check qualified ColumnRef matching a projected ColumnRef.
            if isinstance(e, ColumnRef):
                for c_ref, out_name in colref_to_out:
                    if e.table is not None and c_ref.table is not None:
                        if (
                            e.table.lower() == c_ref.table.lower()
                            and e.name.lower() == c_ref.name.lower()
                        ):
                            return ColumnRef(out_name)
                    elif e.name.lower() == c_ref.name.lower():
                        return ColumnRef(out_name)
            return None

        rewritten = _transform_expr(raw_expr, _repl)

        # Verify every remaining ColumnRef exists in ProjectNode output.
        remaining_refs = _collect_column_refs(rewritten)
        for ref in remaining_refs:
            if ref.table is not None or ref.name.lower() not in out_names_lower:
                return None

        bound_items.append(OrderByItem(rewritten, ob.ascending, ob.nulls_first))

    return bound_items


def _bind_order_by_pre_project(
    order_by: list[OrderByItem],
    proj_expressions: list[tuple[Expr, str]],
) -> list[OrderByItem]:
    """Expand SELECT aliases / ordinals in ORDER BY so it can execute before ProjectNode."""
    alias_map: dict[str, Expr] = {name.lower(): expr for expr, name in proj_expressions}
    bound: list[OrderByItem] = []

    for ob in order_by:
        raw_expr = ob.expr
        if (
            isinstance(raw_expr, Literal)
            and isinstance(raw_expr.value, int)
            and not isinstance(raw_expr.value, bool)
            and 1 <= raw_expr.value <= len(proj_expressions)
        ):
            target_expr = proj_expressions[raw_expr.value - 1][0]
            bound.append(OrderByItem(target_expr, ob.ascending, ob.nulls_first))
            continue

        def _repl(e: Expr) -> Expr | None:
            if isinstance(e, ColumnRef) and e.table is None and e.name.lower() in alias_map:
                return alias_map[e.name.lower()]
            return None

        bound.append(OrderByItem(_transform_expr(raw_expr, _repl), ob.ascending, ob.nulls_first))

    return bound


# ---------------------------------------------------------------------------
# Query Optimizer (5-pass pipeline)
# ---------------------------------------------------------------------------


def optimize_plan(
    plan: PlanNode,
    table_row_counts: dict[str, int] | None = None,
) -> PlanNode:
    """Apply rule-based and cost-based optimization passes without mutating ``plan``.

    Passes:
        1. Constant Folding & Boolean Simplification
        2. Predicate Pushdown (including across projects/joins and into ScanNode.filters)
        3. Projection Pruning (top-down column liveness -> ScanNode.columns)
        4. Cost-Based Join Build-Side Selection
        5. Top-N Fusion (LimitNode(SortNode) -> TopNNode)
    """
    opt = copy.deepcopy(plan)
    opt = _pass_constant_folding(opt)
    opt = _pass_predicate_pushdown(opt)
    opt = _pass_projection_pruning(opt)
    opt = _pass_cost_based_join(opt, table_row_counts)
    opt = _pass_topn_fusion(opt)
    return opt


# ---- Pass 1: Constant Folding & Boolean Simplification ----


def _is_bool_lit(expr: Expr, expected: bool) -> bool:
    return isinstance(expr, Literal) and isinstance(expr.value, bool) and expr.value is expected


def _is_null_lit(expr: Expr) -> bool:
    return isinstance(expr, Literal) and expr.value is None


def _is_num_lit(expr: Expr) -> bool:
    return (
        isinstance(expr, Literal)
        and isinstance(expr.value, (int, float))
        and not isinstance(expr.value, bool)
    )


def _fold_expr(expr: Expr) -> Expr:
    """Bottom-up constant folding and boolean simplification on an expression."""
    if isinstance(expr, (Literal, ColumnRef, Star)):
        return expr

    if isinstance(expr, UnaryOp):
        op = expr.op.upper()
        operand = _fold_expr(expr.operand)

        if op == "NOT":
            if _is_bool_lit(operand, True):
                return Literal(False, DataType.BOOL)
            if _is_bool_lit(operand, False):
                return Literal(True, DataType.BOOL)
            if _is_null_lit(operand):
                return Literal(None, DataType.BOOL)
            if isinstance(operand, UnaryOp) and operand.op.upper() == "NOT":
                return operand.operand
            if isinstance(operand, BinaryOp):
                if operand.op in _NEGATED_CMP_OPS:
                    return BinaryOp(_NEGATED_CMP_OPS[operand.op], operand.left, operand.right)
                if operand.op.upper() == "AND":
                    return _fold_expr(
                        BinaryOp(
                            "OR",
                            _fold_expr(UnaryOp("NOT", operand.left)),
                            _fold_expr(UnaryOp("NOT", operand.right)),
                        )
                    )
                if operand.op.upper() == "OR":
                    return _fold_expr(
                        BinaryOp(
                            "AND",
                            _fold_expr(UnaryOp("NOT", operand.left)),
                            _fold_expr(UnaryOp("NOT", operand.right)),
                        )
                    )
            if isinstance(operand, IsNull):
                return IsNull(operand.expr, not operand.negated)
            if isinstance(operand, InList):
                return InList(operand.expr, operand.values, not operand.negated)
            if isinstance(operand, Between):
                return Between(operand.expr, operand.low, operand.high, not operand.negated)
            if isinstance(operand, Like):
                return Like(operand.expr, operand.pattern, operand.case_insensitive, not operand.negated)
            return UnaryOp("NOT", operand)

        if op == "+":
            return operand
        if op == "-":
            if _is_null_lit(operand):
                return Literal(None, operand.dtype)
            if _is_num_lit(operand):
                val = -operand.value
                dt = DataType.FLOAT64 if isinstance(val, float) else DataType.INT64
                return Literal(val, dt)
            if isinstance(operand, UnaryOp) and operand.op == "-":
                return operand.operand
            return UnaryOp("-", operand)

        return UnaryOp(expr.op, operand)

    if isinstance(expr, BinaryOp):
        op = expr.op.upper()
        left = _fold_expr(expr.left)
        right = _fold_expr(expr.right)

        # Boolean short-circuit / identities (sound under SQL 3-valued logic).
        if op == "AND":
            if _is_bool_lit(left, False) or _is_bool_lit(right, False):
                return Literal(False, DataType.BOOL)
            if _is_bool_lit(left, True):
                return right
            if _is_bool_lit(right, True):
                return left
            return BinaryOp("AND", left, right)

        if op == "OR":
            if _is_bool_lit(left, True) or _is_bool_lit(right, True):
                return Literal(True, DataType.BOOL)
            if _is_bool_lit(left, False):
                return right
            if _is_bool_lit(right, False):
                return left
            return BinaryOp("OR", left, right)

        # Arithmetic constant folding.
        if op in ("+", "-", "*", "/", "%"):
            if _is_null_lit(left) or _is_null_lit(right):
                return Literal(None, None)
            if _is_num_lit(left) and _is_num_lit(right):
                lv, rv = left.value, right.value
                if op == "+":
                    res = lv + rv
                    return Literal(res, DataType.FLOAT64 if isinstance(res, float) else DataType.INT64)
                if op == "-":
                    res = lv - rv
                    return Literal(res, DataType.FLOAT64 if isinstance(res, float) else DataType.INT64)
                if op == "*":
                    res = lv * rv
                    return Literal(res, DataType.FLOAT64 if isinstance(res, float) else DataType.INT64)
                if op == "/" and rv != 0:
                    res = lv / rv
                    return Literal(float(res), DataType.FLOAT64)
                if op == "%" and rv != 0 and isinstance(lv, int) and isinstance(rv, int) and lv >= 0 and rv > 0:
                    return Literal(lv % rv, DataType.INT64)
            return BinaryOp(op, left, right)

        # String concatenation folding.
        if op == "||":
            if _is_null_lit(left) or _is_null_lit(right):
                return Literal(None, DataType.STRING)
            if isinstance(left, Literal) and isinstance(right, Literal):
                if isinstance(left.value, str) and isinstance(right.value, str):
                    return Literal(left.value + right.value, DataType.STRING)
            return BinaryOp("||", left, right)

        # Comparison constant folding.
        if op in ("=", "!=", "<", "<=", ">", ">="):
            if _is_null_lit(left) or _is_null_lit(right):
                return Literal(None, DataType.BOOL)
            if isinstance(left, Literal) and isinstance(right, Literal):
                lv, rv = left.value, right.value
                comparable = (
                    (_is_num_lit(left) and _is_num_lit(right))
                    or (isinstance(lv, str) and isinstance(rv, str))
                    or (isinstance(lv, bool) and isinstance(rv, bool))
                )
                if comparable:
                    if op == "=":
                        return Literal(lv == rv, DataType.BOOL)
                    if op == "!=":
                        return Literal(lv != rv, DataType.BOOL)
                    if op == "<":
                        return Literal(lv < rv, DataType.BOOL)
                    if op == "<=":
                        return Literal(lv <= rv, DataType.BOOL)
                    if op == ">":
                        return Literal(lv > rv, DataType.BOOL)
                    if op == ">=":
                        return Literal(lv >= rv, DataType.BOOL)
            return BinaryOp(op, left, right)

        return BinaryOp(expr.op, left, right)

    if isinstance(expr, IsNull):
        inner = _fold_expr(expr.expr)
        if isinstance(inner, Literal):
            is_null = inner.value is None
            return Literal((not is_null) if expr.negated else is_null, DataType.BOOL)
        return IsNull(inner, expr.negated)

    if isinstance(expr, InList):
        return InList(
            _fold_expr(expr.expr),
            tuple(_fold_expr(v) for v in expr.values),
            expr.negated,
        )

    if isinstance(expr, Between):
        return Between(
            _fold_expr(expr.expr),
            _fold_expr(expr.low),
            _fold_expr(expr.high),
            expr.negated,
        )

    if isinstance(expr, Like):
        return Like(
            _fold_expr(expr.expr),
            _fold_expr(expr.pattern),
            expr.case_insensitive,
            expr.negated,
        )

    if isinstance(expr, CaseWhen):
        new_whens: list[tuple[Expr, Expr]] = []
        for cond, val in expr.whens:
            fc = _fold_expr(cond)
            fv = _fold_expr(val)
            if _is_bool_lit(fc, False) or _is_null_lit(fc):
                continue
            if _is_bool_lit(fc, True):
                if not new_whens:
                    return fv
                new_whens.append((fc, fv))
                break
            new_whens.append((fc, fv))
        new_else = _fold_expr(expr.else_expr) if expr.else_expr is not None else None
        if not new_whens:
            return new_else if new_else is not None else Literal(None, None)
        return CaseWhen(tuple(new_whens), new_else)

    if isinstance(expr, Cast):
        inner = _fold_expr(expr.expr)
        if isinstance(inner, Literal):
            if inner.value is None:
                return Literal(None, expr.target_type)
            try:
                if expr.target_type is DataType.INT64:
                    return Literal(int(inner.value), DataType.INT64)
                if expr.target_type is DataType.FLOAT64:
                    return Literal(float(inner.value), DataType.FLOAT64)
                if expr.target_type is DataType.STRING:
                    return Literal(str(inner.value), DataType.STRING)
                if expr.target_type is DataType.BOOL:
                    if isinstance(inner.value, bool):
                        return Literal(inner.value, DataType.BOOL)
                    if isinstance(inner.value, (int, float)):
                        return Literal(bool(inner.value), DataType.BOOL)
            except (ValueError, TypeError):
                pass
        return Cast(inner, expr.target_type)

    if isinstance(expr, FuncCall):
        return FuncCall(expr.name, tuple(_fold_expr(a) for a in expr.args))

    if isinstance(expr, AggregateCall):
        return AggregateCall(expr.name, tuple(_fold_expr(a) for a in expr.args), expr.distinct)

    if isinstance(expr, WindowCall):
        return WindowCall(
            expr.func,
            tuple(_fold_expr(a) for a in expr.args),
            tuple(_fold_expr(p) for p in expr.partition_by),
            tuple(OrderByItem(_fold_expr(o.expr), o.ascending, o.nulls_first) for o in expr.order_by),
        )

    return expr


def _pass_constant_folding(node: PlanNode) -> PlanNode:
    if isinstance(node, ScanNode):
        new_filters: list[Expr] = []
        for f in node.filters:
            folded = _fold_expr(f)
            if not _is_bool_lit(folded, True):
                new_filters.append(folded)
        node.filters = new_filters
        return node

    if isinstance(node, FilterNode):
        node.child = _pass_constant_folding(node.child)
        node.predicate = _fold_expr(node.predicate)
        if _is_bool_lit(node.predicate, True):
            return node.child
        return node

    if isinstance(node, ProjectNode):
        node.child = _pass_constant_folding(node.child)
        node.expressions = [(_fold_expr(e), name) for e, name in node.expressions]
        return node

    if isinstance(node, JoinNode):
        node.left = _pass_constant_folding(node.left)
        node.right = _pass_constant_folding(node.right)
        node.left_keys = [_fold_expr(k) for k in node.left_keys]
        node.right_keys = [_fold_expr(k) for k in node.right_keys]
        if node.residual_condition is not None:
            folded_res = _fold_expr(node.residual_condition)
            node.residual_condition = None if _is_bool_lit(folded_res, True) else folded_res
        return node

    if isinstance(node, AggregateNode):
        node.child = _pass_constant_folding(node.child)
        node.group_by = [(_fold_expr(e), n) for e, n in node.group_by]
        node.aggregates = [
            (_fold_expr(agg), n)  # type: ignore[misc]
            for agg, n in node.aggregates
        ]
        return node

    if isinstance(node, WindowNode):
        node.child = _pass_constant_folding(node.child)
        node.windows = [
            (_fold_expr(w), n)  # type: ignore[misc]
            for w, n in node.windows
        ]
        return node

    if isinstance(node, DistinctNode):
        node.child = _pass_constant_folding(node.child)
        return node

    if isinstance(node, SortNode):
        node.child = _pass_constant_folding(node.child)
        node.order_by = [
            OrderByItem(_fold_expr(o.expr), o.ascending, o.nulls_first) for o in node.order_by
        ]
        return node

    if isinstance(node, TopNNode):
        node.child = _pass_constant_folding(node.child)
        node.order_by = [
            OrderByItem(_fold_expr(o.expr), o.ascending, o.nulls_first) for o in node.order_by
        ]
        return node

    if isinstance(node, LimitNode):
        node.child = _pass_constant_folding(node.child)
        return node

    return node


# ---- Pass 2: Predicate Pushdown ----


def _subtree_table_aliases(node: PlanNode) -> set[str]:
    """Return all visible table/alias names exposed by ``node`` (lowercased)."""
    alias = getattr(node, "_alias", None)
    if isinstance(alias, str):
        return {alias.lower()}
    if isinstance(node, ScanNode):
        if node.alias:
            return {node.alias.lower()}
        return {node.table_name.lower()}
    if isinstance(node, JoinNode):
        if node.join_type.upper() in ("SEMI", "ANTI"):
            return _subtree_table_aliases(node.left)
        return _subtree_table_aliases(node.left) | _subtree_table_aliases(node.right)
    if isinstance(node, (FilterNode, ProjectNode, AggregateNode, WindowNode, DistinctNode, SortNode, TopNNode, LimitNode)):
        return _subtree_table_aliases(node.child)
    return set()


def _subtree_known_columns(node: PlanNode) -> set[str] | None:
    """Return lowercased output column names of ``node``, or None if unknown."""
    if isinstance(node, ScanNode):
        if node.columns is not None:
            return {c.lower() for c in node.columns}
        schema_cols = getattr(node, "_schema_columns", None)
        if schema_cols is not None:
            return {c.lower() for c in schema_cols}
        return None
    if isinstance(node, ProjectNode):
        return {name.lower() for _, name in node.expressions}
    if isinstance(node, AggregateNode):
        return {n.lower() for _, n in node.group_by} | {n.lower() for _, n in node.aggregates}
    if isinstance(node, WindowNode):
        child_cols = _subtree_known_columns(node.child)
        if child_cols is None:
            return None
        return child_cols | {n.lower() for _, n in node.windows}
    if isinstance(node, JoinNode):
        left_cols = _subtree_known_columns(node.left)
        if node.join_type.upper() in ("SEMI", "ANTI"):
            return left_cols
        right_cols = _subtree_known_columns(node.right)
        if left_cols is None or right_cols is None:
            return None
        return left_cols | right_cols
    if isinstance(node, (FilterNode, DistinctNode, SortNode, TopNNode, LimitNode)):
        return _subtree_known_columns(node.child)
    return None


def _route_col_ref(ref: ColumnRef, left: PlanNode, right: PlanNode) -> str:
    """Determine which side of a JoinNode ``ref`` belongs to: 'left', 'right', 'both', or 'unknown'."""
    if ref.table is not None:
        t_low = ref.table.lower()
        left_aliases = _subtree_table_aliases(left)
        right_aliases = _subtree_table_aliases(right)
        in_left = t_low in left_aliases
        in_right = t_low in right_aliases
        if in_left and not in_right:
            return "left"
        if in_right and not in_left:
            return "right"
        if in_left and in_right:
            return "both"
        return "unknown"

    left_cols = _subtree_known_columns(left)
    right_cols = _subtree_known_columns(right)
    n_low = ref.name.lower()
    if left_cols is not None and right_cols is not None:
        in_l = n_low in left_cols
        in_r = n_low in right_cols
        if in_l and not in_r:
            return "left"
        if in_r and not in_l:
            return "right"
        if in_l and in_r:
            return "both"
        return "unknown"
    return "unknown"


def _classify_predicate_for_join(pred: Expr, left: PlanNode, right: PlanNode) -> str:
    """Classify predicate as 'const', 'left', 'right', or 'both' relative to join inputs."""
    refs = _collect_column_refs(pred)
    if not refs:
        return "const"
    sides: set[str] = set()
    for ref in refs:
        side = _route_col_ref(ref, left, right)
        if side in ("both", "unknown"):
            return "both"
        sides.add(side)
    if sides == {"left"}:
        return "left"
    if sides == {"right"}:
        return "right"
    return "both"


def _strip_scan_qualifier(expr: Expr, scan: ScanNode) -> Expr:
    """Remove table/alias qualifiers on ColumnRefs pushed into a ScanNode."""
    valid_tables = {scan.table_name.lower()}
    if scan.alias:
        valid_tables.add(scan.alias.lower())

    schema_cols: list[str] | None = getattr(scan, "_schema_columns", None)
    canonical_map = {c.lower(): c for c in schema_cols} if schema_cols else {}

    def _repl(e: Expr) -> Expr | None:
        if isinstance(e, ColumnRef):
            if e.table is None or e.table.lower() in valid_tables:
                canon = canonical_map.get(e.name.lower(), e.name)
                return ColumnRef(canon, None)
        return None

    return _transform_expr(expr, _repl)


def _pass_predicate_pushdown(node: PlanNode) -> PlanNode:
    return _push_predicates(node, [])


def _push_predicates(node: PlanNode, incoming: list[Expr]) -> PlanNode:
    # Flatten incoming predicates and drop tautologies.
    preds: list[Expr] = []
    for p in incoming:
        for c in _split_conjuncts(_fold_expr(p)):
            if not _is_bool_lit(c, True):
                preds.append(c)

    if isinstance(node, FilterNode):
        own = [c for c in _split_conjuncts(_fold_expr(node.predicate)) if not _is_bool_lit(c, True)]
        return _push_predicates(node.child, preds + own)

    if isinstance(node, ScanNode):
        for p in preds:
            stripped = _strip_scan_qualifier(p, node)
            if stripped not in node.filters:
                node.filters.append(stripped)
        return node

    if isinstance(node, ProjectNode):
        proj_map: dict[str, Expr] = {name.lower(): expr for expr, name in node.expressions}
        node_alias: str | None = getattr(node, "_alias", None)

        push_down: list[Expr] = []
        stay_above: list[Expr] = []

        for p in preds:
            refs = _collect_column_refs(p)
            can_push = True
            for ref in refs:
                if ref.table is not None:
                    if node_alias is not None and ref.table.lower() == node_alias.lower():
                        lookup = ref.name.lower()
                    elif ref.qualified.lower() in proj_map:
                        lookup = ref.qualified.lower()
                    else:
                        can_push = False
                        break
                else:
                    lookup = ref.name.lower()

                if lookup not in proj_map:
                    can_push = False
                    break
                target = proj_map[lookup]
                if _contains_aggregate(target) or _contains_window(target):
                    can_push = False
                    break

            if can_push:
                def _remap(e: Expr) -> Expr | None:
                    if isinstance(e, ColumnRef):
                        if e.table is not None and node_alias is not None and e.table.lower() == node_alias.lower():
                            return proj_map[e.name.lower()]
                        if e.table is not None and e.qualified.lower() in proj_map:
                            return proj_map[e.qualified.lower()]
                        if e.table is None and e.name.lower() in proj_map:
                            return proj_map[e.name.lower()]
                    return None

                remapped = _fold_expr(_transform_expr(p, _remap))
                if not _is_bool_lit(remapped, True):
                    push_down.extend(_split_conjuncts(remapped))
            else:
                stay_above.append(p)

        node.child = _push_predicates(node.child, push_down)
        if stay_above:
            return FilterNode(child=node, predicate=_combine_conjuncts(stay_above))  # type: ignore[arg-type]
        return node

    if isinstance(node, JoinNode):
        join_type = node.join_type.upper()
        push_left: list[Expr] = []
        push_right: list[Expr] = []
        stay_above: list[Expr] = []

        # For INNER/CROSS joins, single-side residual_condition terms can also be pushed down.
        if join_type in ("INNER", "CROSS") and node.residual_condition is not None:
            new_residuals: list[Expr] = []
            for term in _split_conjuncts(node.residual_condition):
                side = _classify_predicate_for_join(term, node.left, node.right)
                if side == "left":
                    push_left.append(term)
                elif side == "right":
                    push_right.append(term)
                else:
                    new_residuals.append(term)
            node.residual_condition = _combine_conjuncts(new_residuals)

        for p in preds:
            side = _classify_predicate_for_join(p, node.left, node.right)
            if join_type in ("INNER", "CROSS"):
                if side == "left":
                    push_left.append(p)
                elif side == "right":
                    push_right.append(p)
                else:
                    stay_above.append(p)
            elif join_type in ("LEFT", "SEMI", "ANTI"):
                # Never push right-side predicates into left or past outer join!
                if side == "left":
                    push_left.append(p)
                else:
                    stay_above.append(p)
            elif join_type == "RIGHT":
                if side == "right":
                    push_right.append(p)
                else:
                    stay_above.append(p)
            else:
                # FULL outer join: cannot safely push either side's WHERE predicates.
                stay_above.append(p)

        node.left = _push_predicates(node.left, push_left)
        node.right = _push_predicates(node.right, push_right)
        if stay_above:
            return FilterNode(child=node, predicate=_combine_conjuncts(stay_above))  # type: ignore[arg-type]
        return node

    if isinstance(node, AggregateNode):
        # Push HAVING predicates that only reference GROUP BY columns (non-empty group_by).
        group_map: dict[str, Expr] = {name.lower(): expr for expr, name in node.group_by}
        push_down = []
        stay_above = []

        for p in preds:
            refs = _collect_column_refs(p)
            if (
                node.group_by
                and refs
                and all(r.table is None and r.name.lower() in group_map for r in refs)
            ):
                def _remap_group(e: Expr) -> Expr | None:
                    if isinstance(e, ColumnRef) and e.table is None and e.name.lower() in group_map:
                        return group_map[e.name.lower()]
                    return None

                remapped = _fold_expr(_transform_expr(p, _remap_group))
                if not _is_bool_lit(remapped, True):
                    push_down.extend(_split_conjuncts(remapped))
            else:
                stay_above.append(p)

        node.child = _push_predicates(node.child, push_down)
        if stay_above:
            return FilterNode(child=node, predicate=_combine_conjuncts(stay_above))  # type: ignore[arg-type]
        return node

    if isinstance(node, DistinctNode):
        node.child = _push_predicates(node.child, preds)
        return node

    if isinstance(node, SortNode):
        node.child = _push_predicates(node.child, preds)
        return node

    if isinstance(node, (WindowNode, LimitNode, TopNNode)):
        # Do not push predicates across window functions or limits.
        node.child = _push_predicates(node.child, [])
        if preds:
            return FilterNode(child=node, predicate=_combine_conjuncts(preds))  # type: ignore[arg-type]
        return node

    if preds:
        return FilterNode(child=node, predicate=_combine_conjuncts(preds))  # type: ignore[arg-type]
    return node


# ---- Pass 3: Projection Pruning ----


def _pass_projection_pruning(node: PlanNode) -> PlanNode:
    return _prune_projections(node, needed=None)


def _prune_projections(node: PlanNode, needed: set[ColumnRef] | None) -> PlanNode:
    if isinstance(node, ScanNode):
        if needed is None:
            return node

        valid_tables = {node.table_name.lower()}
        if node.alias:
            valid_tables.add(node.alias.lower())

        required_lower: dict[str, str] = {}
        for ref in needed:
            if ref.table is None or ref.table.lower() in valid_tables:
                required_lower.setdefault(ref.name.lower(), ref.name)
        for flt in node.filters:
            for ref in _collect_column_refs(flt):
                if ref.table is None or ref.table.lower() in valid_tables:
                    required_lower.setdefault(ref.name.lower(), ref.name)

        known_cols: list[str] | None = getattr(node, "_schema_columns", None) or node.columns
        if known_cols is not None:
            pruned = [c for c in known_cols if c.lower() in required_lower]
            if not pruned and known_cols:
                # Keep at least 1 column for queries like COUNT(*) that need 0 columns.
                pruned = [known_cols[0]]
            node.columns = pruned
        elif required_lower:
            node.columns = sorted(required_lower.values())
        return node

    if isinstance(node, ProjectNode):
        if needed is None:
            active_exprs = list(node.expressions)
        else:
            needed_names = {r.name.lower() for r in needed}
            needed_qualified = {r.qualified.lower() for r in needed}
            active_exprs = [
                (e, name)
                for e, name in node.expressions
                if name.lower() in needed_names or name.lower() in needed_qualified
            ]
            if not active_exprs and node.expressions:
                # Keep at least 1 column so DataChunk.raw_rows remains accurate.
                active_exprs = [node.expressions[0]]
            node.expressions = active_exprs

        child_needed: set[ColumnRef] = set()
        for expr, _ in active_exprs:
            child_needed |= _collect_column_refs(expr)
        node.child = _prune_projections(node.child, child_needed)
        return node

    if isinstance(node, AggregateNode):
        child_needed = set()
        for expr, _ in node.group_by:
            child_needed |= _collect_column_refs(expr)
        for agg, _ in node.aggregates:
            child_needed |= _collect_column_refs(agg)
        node.child = _prune_projections(node.child, child_needed)
        return node

    if isinstance(node, WindowNode):
        if needed is None:
            child_needed = None
        else:
            win_names = {name.lower() for _, name in node.windows}
            child_needed = {r for r in needed if r.name.lower() not in win_names}
            for w, _ in node.windows:
                child_needed |= _collect_column_refs(w)
        node.child = _prune_projections(node.child, child_needed)
        return node

    if isinstance(node, FilterNode):
        child_needed = None if needed is None else (set(needed) | _collect_column_refs(node.predicate))
        node.child = _prune_projections(node.child, child_needed)
        return node

    if isinstance(node, (SortNode, TopNNode)):
        if needed is None:
            child_needed = None
        else:
            child_needed = set(needed)
            for ob in node.order_by:
                child_needed |= _collect_column_refs(ob.expr)
        node.child = _prune_projections(node.child, child_needed)
        return node

    if isinstance(node, LimitNode):
        node.child = _prune_projections(node.child, needed)
        return node

    if isinstance(node, DistinctNode):
        # DISTINCT depends on all columns emitted by its child.
        node.child = _prune_projections(node.child, None)
        return node

    if isinstance(node, JoinNode):
        join_type = node.join_type.upper()
        if needed is None:
            if join_type in ("SEMI", "ANTI"):
                right_needed: set[ColumnRef] = set()
                for k in node.right_keys:
                    right_needed |= _collect_column_refs(k)
                if node.residual_condition is not None:
                    for ref in _collect_column_refs(node.residual_condition):
                        side = _route_col_ref(ref, node.left, node.right)
                        if side in ("right", "both", "unknown"):
                            right_needed.add(ref)
                node.left = _prune_projections(node.left, None)
                node.right = _prune_projections(node.right, right_needed)
            else:
                node.left = _prune_projections(node.left, None)
                node.right = _prune_projections(node.right, None)
            return node

        left_needed: set[ColumnRef] = set()
        right_needed = set()

        for k in node.left_keys:
            left_needed |= _collect_column_refs(k)
        for k in node.right_keys:
            right_needed |= _collect_column_refs(k)

        if node.residual_condition is not None:
            for ref in _collect_column_refs(node.residual_condition):
                side = _route_col_ref(ref, node.left, node.right)
                if side == "left":
                    left_needed.add(ref)
                elif side == "right":
                    right_needed.add(ref)
                else:
                    left_needed.add(ref)
                    right_needed.add(ref)

        for ref in needed:
            if join_type in ("SEMI", "ANTI"):
                left_needed.add(ref)
            else:
                side = _route_col_ref(ref, node.left, node.right)
                if side == "left":
                    left_needed.add(ref)
                elif side == "right":
                    right_needed.add(ref)
                else:
                    left_needed.add(ref)
                    right_needed.add(ref)

        node.left = _prune_projections(node.left, left_needed)
        node.right = _prune_projections(node.right, right_needed)
        return node

    return node


# ---- Pass 4: Cost-Based Join Build-Side Selection ----


def _predicate_selectivity(expr: Expr) -> float:
    """Heuristic selectivity estimator in [0.0, 1.0] for cost-based optimization."""
    if _is_bool_lit(expr, True):
        return 1.0
    if _is_bool_lit(expr, False) or _is_null_lit(expr):
        return 0.0
    if isinstance(expr, UnaryOp) and expr.op.upper() == "NOT":
        return max(0.0, min(1.0, 1.0 - _predicate_selectivity(expr.operand)))
    if isinstance(expr, BinaryOp):
        op = expr.op.upper()
        if op == "AND":
            return _predicate_selectivity(expr.left) * _predicate_selectivity(expr.right)
        if op == "OR":
            sl = _predicate_selectivity(expr.left)
            sr = _predicate_selectivity(expr.right)
            return min(1.0, sl + sr - sl * sr)
        if op == "=":
            return 0.1
        if op == "!=":
            return 0.9
        if op in ("<", "<=", ">", ">="):
            return 0.33
    if isinstance(expr, Between):
        return 0.75 if expr.negated else 0.25
    if isinstance(expr, InList):
        sel = min(0.8, 0.1 * max(1, len(expr.values)))
        return (1.0 - sel) if expr.negated else sel
    if isinstance(expr, IsNull):
        return 0.95 if expr.negated else 0.05
    if isinstance(expr, Like):
        return 0.8 if expr.negated else 0.2
    return 0.5


def _pass_cost_based_join(
    node: PlanNode,
    table_row_counts: dict[str, int] | None,
) -> PlanNode:
    _estimate_and_select_build(node, table_row_counts)
    return node


def _estimate_and_select_build(
    node: PlanNode,
    table_row_counts: dict[str, int] | None,
) -> int:
    if isinstance(node, ScanNode):
        rc = _lookup_row_count(node.table_name, table_row_counts)
        if rc is not None:
            base = rc
        elif node.estimated_rows is not None:
            base = node.estimated_rows
        else:
            base = 1000

        sel = 1.0
        for f in node.filters:
            sel *= _predicate_selectivity(f)
        if sel == 0.0 or base == 0:
            est = 0
        else:
            est = max(1, int(round(base * sel)))
        node.estimated_rows = est
        return est

    if isinstance(node, FilterNode):
        child_est = _estimate_and_select_build(node.child, table_row_counts)
        sel = _predicate_selectivity(node.predicate)
        if sel == 0.0 or child_est == 0:
            est = 0
        else:
            est = max(1, int(round(child_est * sel)))
        node.estimated_rows = est
        return est

    if isinstance(node, (ProjectNode, WindowNode, SortNode)):
        est = _estimate_and_select_build(node.child, table_row_counts)
        node.estimated_rows = est
        return est

    if isinstance(node, DistinctNode):
        child_est = _estimate_and_select_build(node.child, table_row_counts)
        est = max(1, int(round(child_est * 0.7))) if child_est > 0 else 0
        node.estimated_rows = est
        return est

    if isinstance(node, AggregateNode):
        child_est = _estimate_and_select_build(node.child, table_row_counts)
        if not node.group_by:
            est = 1
        else:
            est = max(1, int(round(child_est * 0.2))) if child_est > 0 else 0
        node.estimated_rows = est
        return est

    if isinstance(node, (LimitNode, TopNNode)):
        child_est = _estimate_and_select_build(node.child, table_row_counts)
        avail = max(0, child_est - node.offset)
        est = min(avail, node.limit) if node.limit is not None else avail
        node.estimated_rows = est
        return est

    if isinstance(node, JoinNode):
        left_est = _estimate_and_select_build(node.left, table_row_counts)
        right_est = _estimate_and_select_build(node.right, table_row_counts)
        join_type = node.join_type.upper()

        if join_type == "INNER":
            node.build_side = "left" if left_est < right_est else "right"

        if join_type == "CROSS":
            est = left_est * right_est
        elif join_type in ("SEMI", "ANTI"):
            est = max(1, int(round(left_est * 0.5))) if left_est > 0 else 0
        elif join_type == "LEFT":
            est = left_est
        elif join_type == "RIGHT":
            est = right_est
        elif join_type == "FULL":
            est = max(left_est, right_est)
        else:  # INNER
            if left_est == 0 or right_est == 0:
                est = 0
            else:
                est = max(1, int(round(min(left_est, right_est) * 0.5)))

        if node.residual_condition is not None and est > 0:
            sel = _predicate_selectivity(node.residual_condition)
            est = 0 if sel == 0.0 else max(1, int(round(est * sel)))

        node.estimated_rows = est
        return est

    return node.estimated_rows if node.estimated_rows is not None else 1000


# ---- Pass 5: Top-N Fusion ----


def _pass_topn_fusion(node: PlanNode) -> PlanNode:
    if isinstance(node, LimitNode):
        node.child = _pass_topn_fusion(node.child)
        if node.limit is not None and isinstance(node.child, SortNode):
            sort_node = node.child
            return TopNNode(
                child=sort_node.child,
                order_by=list(sort_node.order_by),
                limit=node.limit,
                offset=node.offset,
                estimated_rows=node.estimated_rows,
            )
        return node

    if isinstance(node, JoinNode):
        node.left = _pass_topn_fusion(node.left)
        node.right = _pass_topn_fusion(node.right)
        return node

    if isinstance(
        node,
        (FilterNode, ProjectNode, AggregateNode, DistinctNode, WindowNode, SortNode, TopNNode),
    ):
        node.child = _pass_topn_fusion(node.child)
        return node

    return node


# ---------------------------------------------------------------------------
# Plan Formatter (EXPLAIN / EXPLAIN ANALYZE)
# ---------------------------------------------------------------------------


def _format_expr(expr: Expr, top_level: bool = True) -> str:
    if isinstance(expr, Literal):
        if expr.value is None:
            return "NULL"
        if isinstance(expr.value, bool):
            return "TRUE" if expr.value else "FALSE"
        if isinstance(expr.value, str):
            return f"'{expr.value}'"
        return str(expr.value)
    if isinstance(expr, ColumnRef):
        return expr.qualified
    if isinstance(expr, Star):
        return f"{expr.table}.*" if expr.table else "*"
    if isinstance(expr, UnaryOp):
        inner = _format_expr(expr.operand, top_level=False)
        if expr.op.upper() == "NOT":
            return f"NOT {inner}"
        return f"{expr.op}{inner}"
    if isinstance(expr, BinaryOp):
        left = _format_expr(expr.left, top_level=False)
        right = _format_expr(expr.right, top_level=False)
        s = f"{left} {expr.op} {right}"
        return s if top_level else f"({s})"
    if isinstance(expr, IsNull):
        suffix = "IS NOT NULL" if expr.negated else "IS NULL"
        return f"{_format_expr(expr.expr, False)} {suffix}"
    if isinstance(expr, InList):
        op = "NOT IN" if expr.negated else "IN"
        vals = ", ".join(_format_expr(v, False) for v in expr.values)
        return f"{_format_expr(expr.expr, False)} {op} ({vals})"
    if isinstance(expr, Between):
        op = "NOT BETWEEN" if expr.negated else "BETWEEN"
        return (
            f"{_format_expr(expr.expr, False)} {op} "
            f"{_format_expr(expr.low, False)} AND {_format_expr(expr.high, False)}"
        )
    if isinstance(expr, Like):
        kw = "ILIKE" if expr.case_insensitive else "LIKE"
        if expr.negated:
            kw = f"NOT {kw}"
        return f"{_format_expr(expr.expr, False)} {kw} {_format_expr(expr.pattern, False)}"
    if isinstance(expr, CaseWhen):
        parts = [
            f"WHEN {_format_expr(c)} THEN {_format_expr(v)}" for c, v in expr.whens
        ]
        if expr.else_expr is not None:
            parts.append(f"ELSE {_format_expr(expr.else_expr)}")
        return f"CASE {' '.join(parts)} END"
    if isinstance(expr, Cast):
        return f"CAST({_format_expr(expr.expr)} AS {expr.target_type.value})"
    if isinstance(expr, FuncCall):
        args = ", ".join(_format_expr(a) for a in expr.args)
        return f"{expr.name}({args})"
    if isinstance(expr, AggregateCall):
        if not expr.args or (len(expr.args) == 1 and isinstance(expr.args[0], Star)):
            return f"{expr.name}(*)"
        prefix = "DISTINCT " if expr.distinct else ""
        args = ", ".join(_format_expr(a) for a in expr.args)
        return f"{expr.name}({prefix}{args})"
    if isinstance(expr, WindowCall):
        args = ", ".join(_format_expr(a) for a in expr.args)
        over_parts: list[str] = []
        if expr.partition_by:
            over_parts.append(
                "PARTITION BY " + ", ".join(_format_expr(p) for p in expr.partition_by)
            )
        if expr.order_by:
            over_parts.append(
                "ORDER BY " + ", ".join(_format_order_item(o) for o in expr.order_by)
            )
        return f"{expr.func}({args}) OVER ({' '.join(over_parts)})"
    return repr(expr)


def _format_order_item(item: OrderByItem) -> str:
    direction = "ASC" if item.ascending else "DESC"
    nulls = ""
    if item.nulls_first is True:
        nulls = " NULLS FIRST"
    elif item.nulls_first is False:
        nulls = " NULLS LAST"
    return f"{_format_expr(item.expr)} {direction}{nulls}"


def _node_operator_tags(node: PlanNode) -> set[str]:
    cls_name = type(node).__name__.lower()
    if isinstance(node, ScanNode):
        tags = {"scan", "scannode", f"scan({node.table_name.lower()})"}
        if node.alias:
            tags.add(f"scan({node.alias.lower()})")
        return tags
    if isinstance(node, FilterNode):
        return {"filter", "filternode"}
    if isinstance(node, ProjectNode):
        return {"project", "projection", "projectnode"}
    if isinstance(node, JoinNode):
        return {"join", "hashjoin", "joinnode", "crossjoin"}
    if isinstance(node, AggregateNode):
        return {"aggregate", "hashaggregate", "aggregatenode", "agg"}
    if isinstance(node, DistinctNode):
        return {"distinct", "distinctnode"}
    if isinstance(node, WindowNode):
        return {"window", "windownode"}
    if isinstance(node, SortNode):
        return {"sort", "sortnode"}
    if isinstance(node, TopNNode):
        return {"topn", "topnnode", "top-n"}
    if isinstance(node, LimitNode):
        return {"limit", "limitnode"}
    return {cls_name}


def _stat_matches_node(stat: OperatorStats, node: PlanNode) -> bool:
    op_low = stat.operator.strip().lower()
    tags = _node_operator_tags(node)
    if op_low in tags:
        return True
    # Match prefix like "Scan(orders)" or "HashJoin(INNER)"
    base = op_low.split("(", 1)[0].split(" ", 1)[0]
    if base in tags:
        if isinstance(node, ScanNode) and "(" in op_low:
            inner = op_low.split("(", 1)[1].rstrip(")")
            return inner in {node.table_name.lower(), (node.alias or "").lower()}
        return True
    return False


def _match_stats_to_nodes(
    plan: PlanNode, stats: list[OperatorStats] | None
) -> dict[int, OperatorStats]:
    if not stats:
        return {}

    preorder: list[PlanNode] = []
    postorder: list[PlanNode] = []

    def _walk(n: PlanNode) -> None:
        preorder.append(n)
        for c in n.children():
            _walk(c)
        postorder.append(n)

    _walk(plan)

    if len(stats) == len(preorder) and all(
        _stat_matches_node(s, n) for s, n in zip(stats, preorder)
    ):
        return {id(n): s for n, s in zip(preorder, stats)}

    if len(stats) == len(postorder) and all(
        _stat_matches_node(s, n) for s, n in zip(stats, postorder)
    ):
        return {id(n): s for n, s in zip(postorder, stats)}

    # Greedy matching fallback.
    matched: dict[int, OperatorStats] = {}
    used_indices: set[int] = set()
    for n in preorder:
        for idx, s in enumerate(stats):
            if idx not in used_indices and _stat_matches_node(s, n):
                matched[id(n)] = s
                used_indices.add(idx)
                break
    return matched


def _format_node_label(node: PlanNode, stat: OperatorStats | None) -> str:
    parts: list[str] = []

    if isinstance(node, ScanNode):
        target = f"{node.table_name} AS {node.alias}" if node.alias else node.table_name
        parts.append(f"Scan {target}")
        if node.columns is not None:
            schema_cols: list[str] | None = getattr(node, "_schema_columns", None)
            if schema_cols is not None:
                parts.append(
                    f"cols={len(node.columns)}/{len(schema_cols)} [{', '.join(node.columns)}]"
                )
            else:
                parts.append(f"cols={len(node.columns)} [{', '.join(node.columns)}]")
        else:
            parts.append("cols=ALL")
        if node.filters:
            flts = ", ".join(_format_expr(f) for f in node.filters)
            parts.append(f"filters=[{flts}]")
    elif isinstance(node, FilterNode):
        parts.append(f"Filter ({_format_expr(node.predicate)})")
    elif isinstance(node, ProjectNode):
        cols = ", ".join(name for _, name in node.expressions)
        parts.append(f"Project [{cols}]")
    elif isinstance(node, JoinNode):
        parts.append(f"Join ({node.join_type}, build={node.build_side})")
        if node.left_keys or node.right_keys:
            pairs = ", ".join(
                f"{_format_expr(lk)} = {_format_expr(rk)}"
                for lk, rk in zip(node.left_keys, node.right_keys)
            )
            parts.append(f"keys=[{pairs}]")
        if node.residual_condition is not None:
            parts.append(f"residual=({_format_expr(node.residual_condition)})")
    elif isinstance(node, AggregateNode):
        gb = ", ".join(f"{_format_expr(e)}" for e, _ in node.group_by)
        aggs = ", ".join(f"{_format_expr(a)} AS {n}" for a, n in node.aggregates)
        parts.append(f"Aggregate group_by=[{gb}] aggs=[{aggs}]")
    elif isinstance(node, DistinctNode):
        parts.append("Distinct")
    elif isinstance(node, WindowNode):
        wins = ", ".join(f"{_format_expr(w)} AS {n}" for w, n in node.windows)
        parts.append(f"Window [{wins}]")
    elif isinstance(node, SortNode):
        items = ", ".join(_format_order_item(o) for o in node.order_by)
        parts.append(f"Sort [{items}]")
    elif isinstance(node, TopNNode):
        off = f", offset={node.offset}" if node.offset else ""
        items = ", ".join(_format_order_item(o) for o in node.order_by)
        parts.append(f"TopN (limit={node.limit}{off}) [{items}]")
    elif isinstance(node, LimitNode):
        off = f", offset={node.offset}" if node.offset else ""
        parts.append(f"Limit (limit={node.limit}{off})")
    else:
        parts.append(type(node).__name__)

    if node.estimated_rows is not None and stat is None:
        parts.append(f"est_rows={node.estimated_rows}")

    label = " ".join(parts)

    if stat is not None:
        stat_bits = [
            f"rows={stat.rows_in} -> {stat.rows_out}",
            f"time={stat.elapsed_ms:.2f}ms",
        ]
        if stat.row_groups_total > 0:
            stat_bits.append(f"row_groups_pruned={stat.row_groups_pruned}/{stat.row_groups_total}")
        label = f"{label} | {', '.join(stat_bits)}"

    return label


def format_plan(
    plan: PlanNode,
    stats: list[OperatorStats] | None = None,
) -> str:
    """Render ``plan`` as a human-readable Unicode tree, optionally annotated with runtime stats."""
    stat_map = _match_stats_to_nodes(plan, stats)
    lines: list[str] = []

    def _render(node: PlanNode, prefix: str, is_last: bool, is_root: bool) -> None:
        connector = "" if is_root else ("└── " if is_last else "├── ")
        lines.append(f"{prefix}{connector}{_format_node_label(node, stat_map.get(id(node)))}")
        children = node.children()
        child_prefix = "" if is_root else (prefix + ("    " if is_last else "│   "))
        for idx, child in enumerate(children):
            _render(child, child_prefix, idx == len(children) - 1, is_root=False)

    _render(plan, prefix="", is_last=True, is_root=True)
    return "\n".join(lines)
