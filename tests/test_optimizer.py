"""Comprehensive tests for vecql logical planner, query optimizer, and plan formatter."""

from __future__ import annotations

import copy

import pytest

from vecql.ast import (
    CTE,
    AggregateCall,
    Between,
    BinaryOp,
    CaseWhen,
    Cast,
    ColumnRef,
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
    TableRef,
    UnaryOp,
    WindowCall,
)
from vecql.optimizer import (
    build_logical_plan,
    collect_columns,
    default_expr_name,
    format_plan,
    optimize_plan,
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
from vecql.types import ColumnSchema, DataType, OperatorStats, PlanError, TableSchema


@pytest.fixture
def catalog() -> dict[str, TableSchema]:
    return {
        "orders": TableSchema(
            (
                ColumnSchema("id", DataType.INT64),
                ColumnSchema("user_id", DataType.INT64),
                ColumnSchema("amount", DataType.FLOAT64),
                ColumnSchema("status", DataType.STRING),
                ColumnSchema("region", DataType.STRING),
                ColumnSchema("created_at", DataType.TIMESTAMP),
            )
        ),
        "users": TableSchema(
            (
                ColumnSchema("id", DataType.INT64),
                ColumnSchema("name", DataType.STRING),
                ColumnSchema("country", DataType.STRING),
                ColumnSchema("tier", DataType.STRING),
            )
        ),
        "products": TableSchema(
            (
                ColumnSchema("id", DataType.INT64),
                ColumnSchema("sku", DataType.STRING),
                ColumnSchema("price", DataType.FLOAT64),
            )
        ),
    }


def _find_nodes(root: PlanNode, cls: type[PlanNode]) -> list[PlanNode]:
    found: list[PlanNode] = []

    def walk(n: PlanNode) -> None:
        if isinstance(n, cls):
            found.append(n)
        for c in n.children():
            walk(c)

    walk(root)
    return found


# ---------------------------------------------------------------------------
# AST helper tests
# ---------------------------------------------------------------------------


class TestAstHelpers:
    def test_collect_columns_covers_all_expr_types(self) -> None:
        expr = BinaryOp(
            "AND",
            BinaryOp("+", ColumnRef("a"), ColumnRef("b", "t")),
            CaseWhen(
                whens=(
                    (IsNull(ColumnRef("c")), Literal(1, DataType.INT64)),
                    (
                        Between(ColumnRef("d"), Literal(1), ColumnRef("e")),
                        InList(ColumnRef("f"), (ColumnRef("g"), Literal(2))),
                    ),
                ),
                else_expr=Like(
                    Cast(FuncCall("LOWER", (ColumnRef("h"),)), DataType.STRING),
                    ColumnRef("pat"),
                ),
            ),
        )
        cols = collect_columns(expr)
        assert cols == {"a", "t.b", "c", "d", "e", "f", "g", "h", "pat"}

    def test_collect_columns_aggregate_and_window(self) -> None:
        agg = AggregateCall("SUM", (BinaryOp("*", ColumnRef("price"), ColumnRef("qty")),))
        assert collect_columns(agg) == {"price", "qty"}

        count_star = AggregateCall("COUNT", (Star(),))
        assert collect_columns(count_star) == set()

        win = WindowCall(
            func="SUM",
            args=(ColumnRef("amount"),),
            partition_by=(ColumnRef("region"),),
            order_by=(OrderByItem(ColumnRef("ts")),),
        )
        assert collect_columns(win) == {"amount", "region", "ts"}

    def test_default_expr_name(self) -> None:
        assert default_expr_name(ColumnRef("amount", "o")) == "amount"
        assert default_expr_name(AggregateCall("COUNT", (Star(),))) == "count(*)"
        assert default_expr_name(AggregateCall("SUM", (ColumnRef("amount"),))) == "sum(amount)"
        assert (
            default_expr_name(AggregateCall("COUNT", (ColumnRef("id"),), distinct=True))
            == "count(distinct id)"
        )
        assert default_expr_name(WindowCall("ROW_NUMBER")) == "row_number()"
        assert default_expr_name(Literal(None)) == "NULL"
        assert default_expr_name(Literal(True, DataType.BOOL)) == "true"


# ---------------------------------------------------------------------------
# Logical Planner tests
# ---------------------------------------------------------------------------


class TestLogicalPlanner:
    def test_simple_select_star_expands_columns(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(items=(SelectItem(Star()),), from_table=TableRef("users"))
        plan = build_logical_plan(stmt, catalog, table_row_counts={"users": 500})
        assert isinstance(plan, ProjectNode)
        assert [name for _, name in plan.expressions] == ["id", "name", "country", "tier"]
        assert isinstance(plan.child, ScanNode)
        assert plan.child.table_name == "users"
        assert plan.child.estimated_rows == 500
        assert plan.child.columns is None

    def test_unknown_table_raises_plan_error(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(items=(SelectItem(Star()),), from_table=TableRef("nonexistent"))
        with pytest.raises(PlanError, match="Unknown table"):
            build_logical_plan(stmt, catalog)

    def test_missing_from_raises_plan_error(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(items=(SelectItem(Literal(1, DataType.INT64)),))
        with pytest.raises(PlanError, match="FROM"):
            build_logical_plan(stmt, catalog)

    def test_invalid_join_raises_plan_error(self, catalog: dict[str, TableSchema]) -> None:
        # INNER JOIN without ON
        stmt = SelectStmt(
            items=(SelectItem(Star()),),
            from_table=TableRef("orders"),
            joins=(JoinClause("INNER", TableRef("users"), on=None),),
        )
        with pytest.raises(PlanError, match="ON condition"):
            build_logical_plan(stmt, catalog)

        # CROSS JOIN with ON
        stmt_cross = SelectStmt(
            items=(SelectItem(Star()),),
            from_table=TableRef("orders"),
            joins=(
                JoinClause(
                    "CROSS",
                    TableRef("users"),
                    on=BinaryOp("=", ColumnRef("user_id", "orders"), ColumnRef("id", "users")),
                ),
            ),
        )
        with pytest.raises(PlanError, match="CROSS JOIN"):
            build_logical_plan(stmt_cross, catalog)

        # Unknown join type
        stmt_bad = SelectStmt(
            items=(SelectItem(Star()),),
            from_table=TableRef("orders"),
            joins=(JoinClause("NATURAL", TableRef("users"), on=Literal(True, DataType.BOOL)),),
        )
        with pytest.raises(PlanError, match="Unsupported join type"):
            build_logical_plan(stmt_bad, catalog)

    def test_join_equi_key_extraction_and_residual(self, catalog: dict[str, TableSchema]) -> None:
        # Note reversed order in ON: u.id = o.user_id, plus non-equi o.amount > 50 AND u.tier != 'free'
        on_expr = BinaryOp(
            "AND",
            BinaryOp("=", ColumnRef("id", "u"), ColumnRef("user_id", "o")),
            BinaryOp(
                "AND",
                BinaryOp(">", ColumnRef("amount", "o"), Literal(50, DataType.INT64)),
                BinaryOp("!=", ColumnRef("tier", "u"), Literal("free", DataType.STRING)),
            ),
        )
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o"), "order_id"), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(JoinClause("INNER", TableRef("users", alias="u"), on=on_expr),),
        )
        plan = build_logical_plan(stmt, catalog)
        assert isinstance(plan, ProjectNode)
        join = plan.child
        assert isinstance(join, JoinNode)
        assert join.join_type == "INNER"
        # Reversed ON operands should be normalized to left_keys=[o.user_id], right_keys=[u.id].
        assert join.left_keys == [ColumnRef("user_id", "o")]
        assert join.right_keys == [ColumnRef("id", "u")]
        assert join.residual_condition is not None

    def test_table_star_expansion_in_join(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(
            items=(SelectItem(Star("u")), SelectItem(ColumnRef("amount", "o"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
        )
        plan = build_logical_plan(stmt, catalog)
        assert isinstance(plan, ProjectNode)
        assert [name for _, name in plan.expressions] == ["id", "name", "country", "tier", "amount"]

    def test_aggregation_deduplication_having_and_order_by(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        sum_amt = AggregateCall("SUM", (ColumnRef("amount"),))
        stmt = SelectStmt(
            items=(
                SelectItem(ColumnRef("region")),
                SelectItem(sum_amt, alias="total"),
                SelectItem(
                    BinaryOp("/", sum_amt, AggregateCall("COUNT", (Star(),))),
                    alias="avg_amt",
                ),
            ),
            from_table=TableRef("orders"),
            group_by=(ColumnRef("region"),),
            having=BinaryOp(">", sum_amt, Literal(1000.0, DataType.FLOAT64)),
            order_by=(OrderByItem(sum_amt, ascending=False),),
            limit=5,
        )
        plan = build_logical_plan(stmt, catalog)

        # LimitNode -> SortNode -> ProjectNode -> FilterNode(HAVING) -> AggregateNode -> ScanNode
        assert isinstance(plan, LimitNode)
        assert plan.limit == 5
        assert isinstance(plan.child, SortNode)
        # ORDER BY SUM(amount) should rewrite cleanly to the projected alias "total".
        assert plan.child.order_by == [OrderByItem(ColumnRef("total"), ascending=False)]
        proj = plan.child.child
        assert isinstance(proj, ProjectNode)
        having_flt = proj.child
        assert isinstance(having_flt, FilterNode)
        agg = having_flt.child
        assert isinstance(agg, AggregateNode)
        # SUM(amount) appeared in SELECT twice, HAVING, and ORDER BY -> deduplicated to 1!
        assert len(agg.aggregates) == 2
        assert agg.aggregates[0][0] == sum_amt
        assert agg.aggregates[1][0] == AggregateCall("COUNT", (Star(),))

    def test_order_by_pre_projection_column_not_in_select(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        # SELECT id FROM orders ORDER BY amount DESC LIMIT 3
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id")),),
            from_table=TableRef("orders"),
            order_by=(OrderByItem(ColumnRef("amount"), ascending=False),),
            limit=3,
        )
        plan = build_logical_plan(stmt, catalog)
        # Sort + Limit run before Project so `amount` is still available and output only has `id`.
        assert isinstance(plan, ProjectNode)
        assert [name for _, name in plan.expressions] == ["id"]
        assert isinstance(plan.child, LimitNode)
        assert isinstance(plan.child.child, SortNode)
        assert plan.child.child.order_by == [OrderByItem(ColumnRef("amount"), ascending=False)]

        opt = optimize_plan(plan)
        assert isinstance(opt, ProjectNode)
        assert isinstance(opt.child, TopNNode)
        scans = _find_nodes(opt, ScanNode)
        assert len(scans) == 1
        assert scans[0].columns == ["id", "amount"]

    def test_window_function_planning(self, catalog: dict[str, TableSchema]) -> None:
        win_rn = WindowCall(
            func="ROW_NUMBER",
            partition_by=(ColumnRef("region"),),
            order_by=(OrderByItem(ColumnRef("amount"), ascending=False),),
        )
        stmt = SelectStmt(
            items=(
                SelectItem(ColumnRef("id")),
                SelectItem(ColumnRef("region")),
                SelectItem(win_rn, alias="rn"),
            ),
            from_table=TableRef("orders"),
        )
        plan = build_logical_plan(stmt, catalog)
        assert isinstance(plan, ProjectNode)
        assert isinstance(plan.child, WindowNode)
        assert len(plan.child.windows) == 1
        win_call, win_col = plan.child.windows[0]
        assert win_call == win_rn
        assert plan.expressions[2] == (ColumnRef(win_col), "rn")

    def test_cte_and_chained_cte_resolution(self, catalog: dict[str, TableSchema]) -> None:
        cte1 = CTE(
            name="high_orders",
            query=SelectStmt(
                items=(SelectItem(ColumnRef("id")), SelectItem(ColumnRef("user_id")), SelectItem(ColumnRef("amount"))),
                from_table=TableRef("orders"),
                where=BinaryOp(">", ColumnRef("amount"), Literal(100, DataType.INT64)),
            ),
        )
        cte2 = CTE(
            name="vip_orders",
            query=SelectStmt(
                items=(SelectItem(ColumnRef("id", "ho")), SelectItem(ColumnRef("user_id", "ho"))),
                from_table=TableRef("high_orders", alias="ho"),
                where=BinaryOp(">", ColumnRef("amount", "ho"), Literal(500, DataType.INT64)),
            ),
        )
        stmt = SelectStmt(
            ctes=(cte1, cte2),
            items=(SelectItem(ColumnRef("id", "v")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("vip_orders", alias="v"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "v"), ColumnRef("id", "u")),
                ),
            ),
        )
        plan = build_logical_plan(stmt, catalog)
        opt = optimize_plan(plan, table_row_counts={"orders": 100_000, "users": 1_000})
        scans = {s.table_name: s for s in _find_nodes(opt, ScanNode)}
        assert set(scans.keys()) == {"orders", "users"}
        # Both CTE filters (amount > 100 and amount > 500) push all the way to orders ScanNode!
        assert len(scans["orders"].filters) == 2
        assert scans["orders"].columns == ["id", "user_id", "amount"]
        assert scans["users"].columns == ["id", "name"]

    def test_subquery_in_from_and_distinct(self, catalog: dict[str, TableSchema]) -> None:
        sub = SelectStmt(
            items=(SelectItem(ColumnRef("region")), SelectItem(ColumnRef("amount"))),
            from_table=TableRef("orders"),
        )
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("region", "sub")),),
            from_table=SubqueryRef(sub, alias="sub"),
            where=BinaryOp(">", ColumnRef("amount", "sub"), Literal(25, DataType.INT64)),
            distinct=True,
        )
        plan = build_logical_plan(stmt, catalog)
        assert isinstance(plan, DistinctNode)
        opt = optimize_plan(plan)
        scans = _find_nodes(opt, ScanNode)
        assert len(scans) == 1
        assert scans[0].filters == [BinaryOp(">", ColumnRef("amount"), Literal(25, DataType.INT64))]
        assert scans[0].columns == ["amount", "region"]


# ---------------------------------------------------------------------------
# Optimizer Pass tests
# ---------------------------------------------------------------------------


class TestOptimizerPasses:
    def test_optimize_plan_does_not_mutate_input(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id")),),
            from_table=TableRef("orders"),
            where=BinaryOp(
                "AND",
                Literal(True, DataType.BOOL),
                BinaryOp(">", ColumnRef("amount"), BinaryOp("+", Literal(10), Literal(20))),
            ),
            order_by=(OrderByItem(ColumnRef("id")),),
            limit=10,
        )
        original = build_logical_plan(stmt, catalog, table_row_counts={"orders": 5000})
        snapshot = copy.deepcopy(original)

        optimized = optimize_plan(original, table_row_counts={"orders": 5000})

        assert original == snapshot
        assert optimized != original
        assert isinstance(optimized, TopNNode)

    def test_pass1_constant_folding_and_boolean_simplification(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        # (1 + 2 * 3) -> 7, TRUE AND NOT (amount < 10) -> amount >= 10
        # FALSE OR (NOT (status = 'bad')) -> status != 'bad'
        pred = BinaryOp(
            "AND",
            BinaryOp(
                "AND",
                Literal(True, DataType.BOOL),
                UnaryOp("NOT", BinaryOp("<", ColumnRef("amount"), Literal(10, DataType.INT64))),
            ),
            BinaryOp(
                "OR",
                Literal(False, DataType.BOOL),
                UnaryOp("NOT", BinaryOp("=", ColumnRef("status"), Literal("bad", DataType.STRING))),
            ),
        )
        stmt = SelectStmt(
            items=(
                SelectItem(
                    BinaryOp(
                        "+",
                        Literal(1, DataType.INT64),
                        BinaryOp("*", Literal(2, DataType.INT64), Literal(3, DataType.INT64)),
                    ),
                    alias="seven",
                ),
                SelectItem(ColumnRef("id")),
            ),
            from_table=TableRef("orders"),
            where=pred,
        )
        plan = build_logical_plan(stmt, catalog)
        opt = optimize_plan(plan)

        assert isinstance(opt, ProjectNode)
        assert opt.expressions[0] == (Literal(7, DataType.INT64), "seven")

        scan = opt.child
        assert isinstance(scan, ScanNode)
        assert BinaryOp(">=", ColumnRef("amount"), Literal(10, DataType.INT64)) in scan.filters
        assert BinaryOp("!=", ColumnRef("status"), Literal("bad", DataType.STRING)) in scan.filters

    def test_pass1_false_and_true_or_short_circuit(self, catalog: dict[str, TableSchema]) -> None:
        # TRUE OR (amount > 5) -> TRUE -> FilterNode eliminated completely!
        stmt_true = SelectStmt(
            items=(SelectItem(ColumnRef("id")),),
            from_table=TableRef("orders"),
            where=BinaryOp(
                "OR",
                Literal(True, DataType.BOOL),
                BinaryOp(">", ColumnRef("amount"), Literal(5, DataType.INT64)),
            ),
        )
        opt_true = optimize_plan(build_logical_plan(stmt_true, catalog))
        assert isinstance(opt_true, ProjectNode)
        assert isinstance(opt_true.child, ScanNode)
        assert opt_true.child.filters == []

        # FALSE AND (amount > 5) -> FALSE
        stmt_false = SelectStmt(
            items=(SelectItem(ColumnRef("id")),),
            from_table=TableRef("orders"),
            where=BinaryOp(
                "AND",
                Literal(False, DataType.BOOL),
                BinaryOp(">", ColumnRef("amount"), Literal(5, DataType.INT64)),
            ),
        )
        opt_false = optimize_plan(build_logical_plan(stmt_false, catalog))
        scans = _find_nodes(opt_false, ScanNode)
        assert scans[0].filters == [Literal(False, DataType.BOOL)]

    def test_pass2_predicate_pushdown_across_project_alias(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        inner = ProjectNode(
            child=ScanNode("orders"),
            expressions=[
                (ColumnRef("id"), "id"),
                (BinaryOp("*", ColumnRef("amount"), Literal(2, DataType.INT64)), "doubled"),
            ],
        )
        plan = FilterNode(
            child=inner,
            predicate=BinaryOp(">", ColumnRef("doubled"), Literal(200, DataType.INT64)),
        )
        opt = optimize_plan(plan)
        assert isinstance(opt, ProjectNode)
        assert isinstance(opt.child, ScanNode)
        assert opt.child.filters == [
            BinaryOp(
                ">",
                BinaryOp("*", ColumnRef("amount"), Literal(2, DataType.INT64)),
                Literal(200, DataType.INT64),
            )
        ]

    def test_pass2_predicate_pushdown_inner_join_both_sides(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
            where=BinaryOp(
                "AND",
                BinaryOp(">", ColumnRef("amount", "o"), Literal(100, DataType.INT64)),
                BinaryOp(
                    "AND",
                    BinaryOp("=", ColumnRef("country", "u"), Literal("US", DataType.STRING)),
                    BinaryOp(">", ColumnRef("amount", "o"), ColumnRef("id", "u")),
                ),
            ),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        assert isinstance(opt, ProjectNode)
        # Cross-table predicate o.amount > u.id stays above JoinNode.
        assert isinstance(opt.child, FilterNode)
        assert opt.child.predicate == BinaryOp(">", ColumnRef("amount", "o"), ColumnRef("id", "u"))

        join = opt.child.child
        assert isinstance(join, JoinNode)
        assert isinstance(join.left, ScanNode)
        assert isinstance(join.right, ScanNode)
        assert join.left.filters == [BinaryOp(">", ColumnRef("amount"), Literal(100, DataType.INT64))]
        assert join.right.filters == [
            BinaryOp("=", ColumnRef("country"), Literal("US", DataType.STRING))
        ]

    def test_pass2_predicate_pushdown_left_join_respects_outer_semantics(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "LEFT",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
            where=BinaryOp(
                "AND",
                BinaryOp(">", ColumnRef("amount", "o"), Literal(50, DataType.INT64)),
                IsNull(ColumnRef("country", "u"), negated=False),
            ),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        assert isinstance(opt, ProjectNode)
        # Right-side predicate (u.country IS NULL) MUST NOT be pushed into right or left!
        assert isinstance(opt.child, FilterNode)
        assert opt.child.predicate == IsNull(ColumnRef("country", "u"), negated=False)

        join = opt.child.child
        assert isinstance(join, JoinNode)
        assert isinstance(join.left, ScanNode)
        assert isinstance(join.right, ScanNode)
        # Left-only predicate pushed to left ScanNode.
        assert join.left.filters == [BinaryOp(">", ColumnRef("amount"), Literal(50, DataType.INT64))]
        # Right ScanNode has NO pushed predicates.
        assert join.right.filters == []

    def test_pass2_having_group_key_pushes_below_aggregate(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        stmt = SelectStmt(
            items=(
                SelectItem(ColumnRef("region")),
                SelectItem(AggregateCall("SUM", (ColumnRef("amount"),)), alias="total"),
            ),
            from_table=TableRef("orders"),
            group_by=(ColumnRef("region"),),
            having=BinaryOp(
                "AND",
                BinaryOp("=", ColumnRef("region"), Literal("US", DataType.STRING)),
                BinaryOp(">", AggregateCall("SUM", (ColumnRef("amount"),)), Literal(500)),
            ),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        assert isinstance(opt, ProjectNode)
        assert isinstance(opt.child, FilterNode)
        assert opt.child.predicate == BinaryOp(">", ColumnRef("sum(amount)"), Literal(500))
        agg = opt.child.child
        assert isinstance(agg, AggregateNode)
        assert isinstance(agg.child, ScanNode)
        assert agg.child.filters == [BinaryOp("=", ColumnRef("region"), Literal("US", DataType.STRING))]

    def test_pass3_projection_pruning_and_count_star_keeps_one_column(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        # Regular query: only 2 of 6 columns needed (1 projected + 1 in filter).
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id")),),
            from_table=TableRef("orders"),
            where=BinaryOp(">", ColumnRef("amount"), Literal(10, DataType.INT64)),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        scan = _find_nodes(opt, ScanNode)[0]
        assert scan.columns == ["id", "amount"]

        # COUNT(*): requires 0 columns -> keeps at least 1 column!
        stmt_cnt = SelectStmt(
            items=(SelectItem(AggregateCall("COUNT", (Star(),)), alias="cnt"),),
            from_table=TableRef("orders"),
        )
        opt_cnt = optimize_plan(build_logical_plan(stmt_cnt, catalog))
        scan_cnt = _find_nodes(opt_cnt, ScanNode)[0]
        assert scan_cnt.columns is not None
        assert len(scan_cnt.columns) == 1
        assert scan_cnt.columns == ["id"]

    def test_pass4_cost_based_join_build_side_selection(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
        )
        # Right smaller -> build_side = "right"
        opt_right = optimize_plan(
            build_logical_plan(stmt, catalog),
            table_row_counts={"orders": 1_000_000, "users": 5_000},
        )
        join_r = _find_nodes(opt_right, JoinNode)[0]
        assert join_r.build_side == "right"

        # Left smaller -> build_side = "left"
        opt_left = optimize_plan(
            build_logical_plan(stmt, catalog),
            table_row_counts={"orders": 200, "users": 500_000},
        )
        join_l = _find_nodes(opt_left, JoinNode)[0]
        assert join_l.build_side == "left"

        # Filter selectivity flips build_side: equal base sizes, left has equality filter (0.1x)
        stmt_filtered = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
            where=BinaryOp("=", ColumnRef("status", "o"), Literal("refunded", DataType.STRING)),
        )
        opt_flt = optimize_plan(
            build_logical_plan(stmt_filtered, catalog),
            table_row_counts={"orders": 50_000, "users": 50_000},
        )
        join_f = _find_nodes(opt_flt, JoinNode)[0]
        assert join_f.build_side == "left"

        # LEFT JOIN never flips build_side to "left"
        stmt_left_join = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "LEFT",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
        )
        opt_lj = optimize_plan(
            build_logical_plan(stmt_left_join, catalog),
            table_row_counts={"orders": 10, "users": 1_000_000},
        )
        join_lj = _find_nodes(opt_lj, JoinNode)[0]
        assert join_lj.build_side == "right"

    def test_pass5_topn_fusion(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id")), SelectItem(ColumnRef("amount"))),
            from_table=TableRef("orders"),
            order_by=(OrderByItem(ColumnRef("amount"), ascending=False),),
            limit=10,
            offset=5,
        )
        logical = build_logical_plan(stmt, catalog)
        assert isinstance(logical, LimitNode)
        assert isinstance(logical.child, SortNode)

        opt = optimize_plan(logical)
        assert isinstance(opt, TopNNode)
        assert opt.limit == 10
        assert opt.offset == 5
        assert opt.order_by == [OrderByItem(ColumnRef("amount"), ascending=False)]
        assert isinstance(opt.child, ProjectNode)

        # OFFSET without LIMIT must NOT fuse into TopNNode
        stmt_offset_only = SelectStmt(
            items=(SelectItem(ColumnRef("id")),),
            from_table=TableRef("orders"),
            order_by=(OrderByItem(ColumnRef("id")),),
            limit=None,
            offset=5,
        )
        opt_off = optimize_plan(build_logical_plan(stmt_offset_only, catalog))
        assert isinstance(opt_off, LimitNode)
        assert isinstance(opt_off.child, SortNode)


# ---------------------------------------------------------------------------
# Plan Formatter tests
# ---------------------------------------------------------------------------


class TestFormatPlan:
    def test_format_plan_shows_all_optimizer_annotations(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
            where=BinaryOp(">", ColumnRef("amount", "o"), Literal(100, DataType.INT64)),
            order_by=(OrderByItem(ColumnRef("id", "o"), ascending=False),),
            limit=20,
        )
        opt = optimize_plan(
            build_logical_plan(stmt, catalog),
            table_row_counts={"orders": 100_000, "users": 1_000},
        )
        rendered = format_plan(opt)
        assert "TopN (limit=20)" in rendered
        assert "Join (INNER, build=right)" in rendered
        assert "o.user_id = u.id" in rendered
        assert "Scan orders AS o" in rendered
        assert "cols=3/6" in rendered
        assert "filters=[amount > 100]" in rendered
        assert "Scan users AS u" in rendered
        assert "cols=2/4" in rendered
        assert "├── " in rendered
        assert "└── " in rendered

    def test_format_plan_with_runtime_stats(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id")),),
            from_table=TableRef("orders"),
            where=BinaryOp(">", ColumnRef("amount"), Literal(500, DataType.INT64)),
            order_by=(OrderByItem(ColumnRef("id"), ascending=True),),
            limit=5,
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        stats = [
            OperatorStats(operator="TopN", rows_in=120, rows_out=5, elapsed_ms=0.35),
            OperatorStats(operator="Project", rows_in=120, rows_out=120, elapsed_ms=0.12),
            OperatorStats(
                operator="Scan(orders)",
                rows_in=10000,
                rows_out=120,
                elapsed_ms=2.50,
                row_groups_total=10,
                row_groups_pruned=7,
            ),
        ]
        rendered = format_plan(opt, stats=stats)
        assert "rows=120 -> 5" in rendered
        assert "time=0.35ms" in rendered
        assert "rows=10000 -> 120" in rendered
        assert "time=2.50ms" in rendered
        assert "row_groups_pruned=7/10" in rendered

    def test_format_plan_with_postorder_stats_and_window_agg(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        win = WindowCall(
            func="RANK",
            order_by=(OrderByItem(AggregateCall("SUM", (ColumnRef("amount"),)), ascending=False),),
        )
        stmt = SelectStmt(
            items=(
                SelectItem(ColumnRef("region")),
                SelectItem(AggregateCall("SUM", (ColumnRef("amount"),)), alias="total"),
                SelectItem(win, alias="rnk"),
            ),
            from_table=TableRef("orders"),
            group_by=(ColumnRef("region"),),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        # Post-order (bottom-up execution order): Scan -> Aggregate -> Window -> Project
        stats = [
            OperatorStats(
                operator="ScanNode",
                rows_in=5000,
                rows_out=5000,
                elapsed_ms=1.0,
                row_groups_total=5,
                row_groups_pruned=0,
            ),
            OperatorStats(operator="AggregateNode", rows_in=5000, rows_out=4, elapsed_ms=0.8),
            OperatorStats(operator="WindowNode", rows_in=4, rows_out=4, elapsed_ms=0.2),
            OperatorStats(operator="ProjectNode", rows_in=4, rows_out=4, elapsed_ms=0.05),
        ]
        rendered = format_plan(opt, stats=stats)
        assert "Project [region, total, rnk] | rows=4 -> 4" in rendered
        assert "Window [" in rendered
        assert "Aggregate group_by=[region]" in rendered
        assert "row_groups_pruned=0/5" in rendered


class TestAdvancedScenarios:
    def test_self_join_pushdown_and_pruning(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id", "a"), "a_id"), SelectItem(ColumnRef("name", "b"))),
            from_table=TableRef("users", alias="a"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="b"),
                    on=BinaryOp("=", ColumnRef("id", "a"), ColumnRef("id", "b")),
                ),
            ),
            where=BinaryOp(
                "AND",
                BinaryOp("=", ColumnRef("country", "a"), Literal("US", DataType.STRING)),
                BinaryOp("=", ColumnRef("tier", "b"), Literal("pro", DataType.STRING)),
            ),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        join = _find_nodes(opt, JoinNode)[0]
        assert isinstance(join.left, ScanNode)
        assert isinstance(join.right, ScanNode)
        assert join.left.alias == "a"
        assert join.right.alias == "b"
        assert join.left.filters == [BinaryOp("=", ColumnRef("country"), Literal("US", DataType.STRING))]
        assert join.right.filters == [BinaryOp("=", ColumnRef("tier"), Literal("pro", DataType.STRING))]
        assert join.left.columns == ["id", "country"]
        assert join.right.columns == ["id", "name", "tier"]

    def test_three_way_join_predicate_pushdown(self, catalog: dict[str, TableSchema]) -> None:
        stmt = SelectStmt(
            items=(
                SelectItem(ColumnRef("id", "o")),
                SelectItem(ColumnRef("name", "u")),
                SelectItem(ColumnRef("sku", "p")),
            ),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "INNER",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
                JoinClause(
                    "INNER",
                    TableRef("products", alias="p"),
                    on=BinaryOp("=", ColumnRef("id", "o"), ColumnRef("id", "p")),
                ),
            ),
            where=BinaryOp(
                "AND",
                BinaryOp(">", ColumnRef("amount", "o"), Literal(100, DataType.INT64)),
                BinaryOp(
                    "AND",
                    BinaryOp("=", ColumnRef("country", "u"), Literal("DE", DataType.STRING)),
                    BinaryOp("<", ColumnRef("price", "p"), Literal(50.0, DataType.FLOAT64)),
                ),
            ),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        scans = {s.table_name: s for s in _find_nodes(opt, ScanNode)}
        assert scans["orders"].filters == [BinaryOp(">", ColumnRef("amount"), Literal(100, DataType.INT64))]
        assert scans["users"].filters == [BinaryOp("=", ColumnRef("country"), Literal("DE", DataType.STRING))]
        assert scans["products"].filters == [BinaryOp("<", ColumnRef("price"), Literal(50.0, DataType.FLOAT64))]
        assert _find_nodes(opt, FilterNode) == []

    def test_filter_does_not_push_past_window_or_limit(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        # CTE with ROW_NUMBER() and outer WHERE rn <= 3: filter MUST stay above WindowNode.
        win_cte = CTE(
            name="ranked",
            query=SelectStmt(
                items=(
                    SelectItem(ColumnRef("id")),
                    SelectItem(
                        WindowCall(
                            func="ROW_NUMBER",
                            partition_by=(ColumnRef("region"),),
                            order_by=(OrderByItem(ColumnRef("amount"), ascending=False),),
                        ),
                        alias="rn",
                    ),
                ),
                from_table=TableRef("orders"),
                where=BinaryOp(">", ColumnRef("amount"), Literal(0, DataType.INT64)),
            ),
        )
        stmt = SelectStmt(
            ctes=(win_cte,),
            items=(SelectItem(ColumnRef("id", "r")), SelectItem(ColumnRef("rn", "r"))),
            from_table=TableRef("ranked", alias="r"),
            where=BinaryOp("<=", ColumnRef("rn", "r"), Literal(3, DataType.INT64)),
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        # Outer rn <= 3 stops above WindowNode; inner amount > 0 still pushes into ScanNode.
        filters = _find_nodes(opt, FilterNode)
        assert len(filters) == 1
        assert isinstance(filters[0].child, WindowNode)
        scan = _find_nodes(opt, ScanNode)[0]
        assert scan.filters == [BinaryOp(">", ColumnRef("amount"), Literal(0, DataType.INT64))]

        # CTE with LIMIT: outer filter must NOT push below LimitNode.
        lim_cte = CTE(
            name="top10",
            query=SelectStmt(
                items=(SelectItem(ColumnRef("id")), SelectItem(ColumnRef("amount"))),
                from_table=TableRef("orders"),
                limit=10,
            ),
        )
        stmt_lim = SelectStmt(
            ctes=(lim_cte,),
            items=(SelectItem(ColumnRef("id", "t")),),
            from_table=TableRef("top10", alias="t"),
            where=BinaryOp(">", ColumnRef("amount", "t"), Literal(50, DataType.INT64)),
        )
        opt_lim = optimize_plan(build_logical_plan(stmt_lim, catalog))
        lim_filters = _find_nodes(opt_lim, FilterNode)
        assert len(lim_filters) == 1
        assert isinstance(lim_filters[0].child, LimitNode)
        assert _find_nodes(opt_lim, ScanNode)[0].filters == []

    def test_de_morgan_and_case_folding(self, catalog: dict[str, TableSchema]) -> None:
        # NOT (region = 'A' OR amount < 10) -> (region != 'A') AND (amount >= 10)
        pred = UnaryOp(
            "NOT",
            BinaryOp(
                "OR",
                BinaryOp("=", ColumnRef("region"), Literal("A", DataType.STRING)),
                BinaryOp("<", ColumnRef("amount"), Literal(10, DataType.INT64)),
            ),
        )
        case_expr = CaseWhen(
            whens=(
                (Literal(False, DataType.BOOL), Literal(1, DataType.INT64)),
                (Literal(True, DataType.BOOL), Literal(42, DataType.INT64)),
            ),
            else_expr=Literal(99, DataType.INT64),
        )
        stmt = SelectStmt(
            items=(SelectItem(ColumnRef("id")), SelectItem(case_expr, alias="ans")),
            from_table=TableRef("orders"),
            where=pred,
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        assert isinstance(opt, ProjectNode)
        assert opt.expressions[1] == (Literal(42, DataType.INT64), "ans")
        scan = opt.child
        assert isinstance(scan, ScanNode)
        assert BinaryOp("!=", ColumnRef("region"), Literal("A", DataType.STRING)) in scan.filters
        assert BinaryOp(">=", ColumnRef("amount"), Literal(10, DataType.INT64)) in scan.filters

    def test_right_and_full_outer_join_pushdown_safety(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        where = BinaryOp(
            "AND",
            BinaryOp(">", ColumnRef("amount", "o"), Literal(10, DataType.INT64)),
            BinaryOp("=", ColumnRef("country", "u"), Literal("US", DataType.STRING)),
        )
        # RIGHT JOIN: right-only pushes to right, left-only stays above.
        stmt_right = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "RIGHT",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
            where=where,
        )
        opt_r = optimize_plan(build_logical_plan(stmt_right, catalog))
        join_r = _find_nodes(opt_r, JoinNode)[0]
        assert isinstance(join_r.left, ScanNode) and join_r.left.filters == []
        assert isinstance(join_r.right, ScanNode) and len(join_r.right.filters) == 1
        assert len(_find_nodes(opt_r, FilterNode)) == 1

        # FULL JOIN: neither side pushes below join.
        stmt_full = SelectStmt(
            items=(SelectItem(ColumnRef("id", "o")), SelectItem(ColumnRef("name", "u"))),
            from_table=TableRef("orders", alias="o"),
            joins=(
                JoinClause(
                    "FULL",
                    TableRef("users", alias="u"),
                    on=BinaryOp("=", ColumnRef("user_id", "o"), ColumnRef("id", "u")),
                ),
            ),
            where=where,
        )
        opt_f = optimize_plan(build_logical_plan(stmt_full, catalog))
        join_f = _find_nodes(opt_f, JoinNode)[0]
        assert isinstance(join_f.left, ScanNode) and join_f.left.filters == []
        assert isinstance(join_f.right, ScanNode) and join_f.right.filters == []
        assert len(_find_nodes(opt_f, FilterNode)) == 1

    def test_group_by_and_having_with_select_aliases(
        self, catalog: dict[str, TableSchema]
    ) -> None:
        stmt = SelectStmt(
            items=(
                SelectItem(ColumnRef("region"), alias="reg"),
                SelectItem(AggregateCall("SUM", (ColumnRef("amount"),)), alias="total"),
            ),
            from_table=TableRef("orders"),
            group_by=(ColumnRef("reg"),),
            having=BinaryOp(">", ColumnRef("total"), Literal(100, DataType.INT64)),
            order_by=(OrderByItem(ColumnRef("total"), ascending=False),),
            limit=3,
        )
        opt = optimize_plan(build_logical_plan(stmt, catalog))
        assert isinstance(opt, TopNNode)
        assert opt.order_by == [OrderByItem(ColumnRef("total"), ascending=False)]
        agg = _find_nodes(opt, AggregateNode)[0]
        assert agg.group_by == [(ColumnRef("region"), "region")]
        assert len(agg.aggregates) == 1
        scan = _find_nodes(opt, ScanNode)[0]
        assert scan.columns == ["amount", "region"]

    def test_project_with_aggregate_blocks_pushdown(self) -> None:
        # Hand-constructed plan where ProjectNode directly contains an AggregateCall:
        # Pass 2 must NOT push filter referencing that alias below ProjectNode.
        proj = ProjectNode(
            child=ScanNode("orders"),
            expressions=[
                (ColumnRef("region"), "region"),
                (AggregateCall("SUM", (ColumnRef("amount"),)), "total"),
            ],
        )
        plan = FilterNode(
            child=proj,
            predicate=BinaryOp(">", ColumnRef("total"), Literal(100, DataType.INT64)),
        )
        opt = optimize_plan(plan)
        assert isinstance(opt, FilterNode)
        assert isinstance(opt.child, ProjectNode)
        assert isinstance(opt.child.child, ScanNode)
        assert opt.child.child.filters == []

