"""Logical query plan tree definitions shared between planner, optimizer, and executor."""

from __future__ import annotations

from dataclasses import dataclass, field

from vecql.ast import AggregateCall, Expr, OrderByItem, WindowCall


@dataclass
class PlanNode:
    """Base class for all logical/physical plan nodes."""

    estimated_rows: int | None = field(default=None, kw_only=True)

    def children(self) -> list[PlanNode]:
        return []


@dataclass
class ScanNode(PlanNode):
    table_name: str
    alias: str | None = None
    columns: list[str] | None = None  # None = all columns; list = pruned projection
    filters: list[Expr] = field(default_factory=list)  # pushed-down predicates for zone-map pruning


@dataclass
class FilterNode(PlanNode):
    child: PlanNode
    predicate: Expr

    def children(self) -> list[PlanNode]:
        return [self.child]


@dataclass
class ProjectNode(PlanNode):
    child: PlanNode
    expressions: list[tuple[Expr, str]]  # (expr, output_column_name)

    def children(self) -> list[PlanNode]:
        return [self.child]


@dataclass
class JoinNode(PlanNode):
    left: PlanNode
    right: PlanNode
    join_type: str  # INNER, LEFT, RIGHT, SEMI, ANTI, CROSS
    left_keys: list[Expr] = field(default_factory=list)
    right_keys: list[Expr] = field(default_factory=list)
    residual_condition: Expr | None = None
    build_side: str = "right"  # "left" or "right" (chosen by cost-based optimizer)

    def children(self) -> list[PlanNode]:
        return [self.left, self.right]


@dataclass
class AggregateNode(PlanNode):
    child: PlanNode
    group_by: list[tuple[Expr, str]]  # (expr, output_name)
    aggregates: list[tuple[AggregateCall, str]]  # (agg_call, output_name)

    def children(self) -> list[PlanNode]:
        return [self.child]


@dataclass
class DistinctNode(PlanNode):
    child: PlanNode

    def children(self) -> list[PlanNode]:
        return [self.child]


@dataclass
class WindowNode(PlanNode):
    child: PlanNode
    windows: list[tuple[WindowCall, str]]  # (window_call, output_name)

    def children(self) -> list[PlanNode]:
        return [self.child]


@dataclass
class SortNode(PlanNode):
    child: PlanNode
    order_by: list[OrderByItem]

    def children(self) -> list[PlanNode]:
        return [self.child]


@dataclass
class TopNNode(PlanNode):
    child: PlanNode
    order_by: list[OrderByItem]
    limit: int
    offset: int = 0

    def children(self) -> list[PlanNode]:
        return [self.child]


@dataclass
class LimitNode(PlanNode):
    child: PlanNode
    limit: int | None
    offset: int = 0

    def children(self) -> list[PlanNode]:
        return [self.child]
