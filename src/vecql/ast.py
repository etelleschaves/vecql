"""Typed SQL Abstract Syntax Tree (AST) dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vecql.types import DataType


class Expr:
    """Base class for all SQL expression AST nodes."""


@dataclass(frozen=True)
class Literal(Expr):
    value: Any
    dtype: DataType | None = None  # None when NULL literal


@dataclass(frozen=True)
class ColumnRef(Expr):
    name: str
    table: str | None = None

    @property
    def qualified(self) -> str:
        return f"{self.table}.{self.name}" if self.table else self.name


@dataclass(frozen=True)
class Star(Expr):
    table: str | None = None


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # "-", "+", "NOT"
    operand: Expr


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str  # "+", "-", "*", "/", "%", "||", "=", "!=", "<", "<=", ">", ">=", "AND", "OR"
    left: Expr
    right: Expr


@dataclass(frozen=True)
class IsNull(Expr):
    expr: Expr
    negated: bool = False  # True for IS NOT NULL


@dataclass(frozen=True)
class InList(Expr):
    expr: Expr
    values: tuple[Expr, ...]
    negated: bool = False


@dataclass(frozen=True)
class Between(Expr):
    expr: Expr
    low: Expr
    high: Expr
    negated: bool = False


@dataclass(frozen=True)
class Like(Expr):
    expr: Expr
    pattern: Expr
    case_insensitive: bool = False
    negated: bool = False


@dataclass(frozen=True)
class CaseWhen(Expr):
    whens: tuple[tuple[Expr, Expr], ...]
    else_expr: Expr | None = None


@dataclass(frozen=True)
class Cast(Expr):
    expr: Expr
    target_type: DataType


@dataclass(frozen=True)
class FuncCall(Expr):
    name: str  # upper-cased function name
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class AggregateCall(Expr):
    name: str  # COUNT, SUM, AVG, MIN, MAX, STDDEV
    args: tuple[Expr, ...]  # empty or (Star(),) for COUNT(*)
    distinct: bool = False


@dataclass(frozen=True)
class OrderByItem:
    expr: Expr
    ascending: bool = True
    nulls_first: bool | None = None  # None -> DuckDB default (ASC: NULLS LAST, DESC: NULLS FIRST)


@dataclass(frozen=True)
class WindowCall(Expr):
    func: str  # ROW_NUMBER, RANK, DENSE_RANK, SUM, AVG, MIN, MAX, COUNT
    args: tuple[Expr, ...] = ()
    partition_by: tuple[Expr, ...] = ()
    order_by: tuple[OrderByItem, ...] = ()


@dataclass(frozen=True)
class SelectItem:
    expr: Expr
    alias: str | None = None


class TableExpr:
    """Base class for FROM / JOIN table sources."""


@dataclass(frozen=True)
class TableRef(TableExpr):
    name: str
    alias: str | None = None


@dataclass(frozen=True)
class SubqueryRef(TableExpr):
    query: SelectStmt
    alias: str


@dataclass(frozen=True)
class JoinClause:
    join_type: str  # INNER, LEFT, RIGHT, FULL, SEMI, ANTI, CROSS
    right: TableExpr
    on: Expr | None = None


@dataclass(frozen=True)
class CTE:
    name: str
    query: SelectStmt


@dataclass(frozen=True)
class SelectStmt:
    items: tuple[SelectItem, ...]
    from_table: TableExpr | None = None
    joins: tuple[JoinClause, ...] = ()
    where: Expr | None = None
    group_by: tuple[Expr, ...] = ()
    having: Expr | None = None
    order_by: tuple[OrderByItem, ...] = ()
    limit: int | None = None
    offset: int = 0
    distinct: bool = False
    ctes: tuple[CTE, ...] = ()


@dataclass(frozen=True)
class ExplainStmt:
    query: SelectStmt
    analyze: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
