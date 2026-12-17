"""Unit tests for the morsel-driven parallel execution engine and catalog."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from vecql import engine
from vecql.ast import (
    AggregateCall,
    BinaryOp,
    ColumnRef,
    ExplainStmt,
    Expr,
    Literal,
    OrderByItem,
    SelectItem,
    SelectStmt,
    Star,
    WindowCall,
)
from vecql.engine import (
    Database,
    QueryResult,
    _extract_scan_pipeline,
    _infer_table_prefix,
    _partition_morsels,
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
from vecql.types import (
    ColumnSchema,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
    QueryProfile,
    RowGroupMeta,
    TableSchema,
    ZoneMap,
)

# ---------------------------------------------------------------------------
# Lightweight in-memory TableSource & expression/operator stubs for isolated tests
# ---------------------------------------------------------------------------


class MockTableSource:
    """Multi-row-group TableSource with ZoneMaps and call tracking."""

    def __init__(self, row_group_chunks: list[DataChunk]) -> None:
        self._rg_chunks = row_group_chunks
        self.requested_row_groups: list[list[int] | None] = []
        self.requested_columns: list[list[str] | None] = []
        self._lock = threading.Lock()

        if row_group_chunks:
            first = row_group_chunks[0]
            self.schema = TableSchema(
                tuple(
                    ColumnSchema(name, first.columns[name].dtype)
                    for name in first.column_names
                )
            )
        else:
            self.schema = TableSchema(())

        self.row_groups: list[RowGroupMeta] = []
        for rg_id, chunk in enumerate(row_group_chunks):
            zmaps: dict[str, ZoneMap] = {}
            for name in chunk.column_names:
                vals = [v for v in chunk.columns[name].to_pylist() if v is not None]
                null_count = chunk.num_rows - len(vals)
                zmaps[name] = ZoneMap(
                    min_val=min(vals) if vals else None,
                    max_val=max(vals) if vals else None,
                    null_count=null_count,
                    row_count=chunk.num_rows,
                )
            self.row_groups.append(
                RowGroupMeta(
                    row_group_id=rg_id,
                    row_count=chunk.num_rows,
                    zone_maps=zmaps,
                )
            )

    @property
    def num_rows(self) -> int:
        return sum(rg.row_count for rg in self.row_groups)

    def iter_chunks(
        self,
        columns: list[str] | None = None,
        row_group_ids: list[int] | None = None,
        chunk_size: int = 4096,
    ) -> Iterator[DataChunk]:
        with self._lock:
            self.requested_row_groups.append(
                list(row_group_ids) if row_group_ids is not None else None
            )
            self.requested_columns.append(list(columns) if columns is not None else None)

        rg_ids = (
            row_group_ids
            if row_group_ids is not None
            else list(range(len(self._rg_chunks)))
        )
        for rg_id in rg_ids:
            chunk = self._rg_chunks[rg_id]
            if columns is not None:
                cols = {c: chunk.get_column(c) for c in columns}
                chunk = DataChunk(columns=cols, column_names=list(columns))
            offset = 0
            while offset < chunk.num_rows:
                yield chunk.slice(offset, min(chunk_size, chunk.num_rows - offset))
                offset += chunk_size


def _make_chunk(data: dict[str, tuple[DataType, list[Any]]]) -> DataChunk:
    cols = {
        name: ColumnVector.from_pylist(vals, dtype)
        for name, (dtype, vals) in data.items()
    }
    return DataChunk(columns=cols, column_names=list(data.keys()))


def _stub_eval_expr(expr: Expr, chunk: DataChunk) -> ColumnVector:
    """Minimal vectorized expression evaluator for isolated engine tests."""
    if isinstance(expr, ColumnRef):
        vec = chunk.get_column(expr.qualified)
        return vec.take(chunk.selection) if chunk.selection is not None else vec
    if isinstance(expr, Literal):
        dtype = expr.dtype
        if dtype is None:
            dtype = DataType.INT64
        return ColumnVector.constant(expr.value, dtype, chunk.num_rows)
    if isinstance(expr, BinaryOp):
        left = _stub_eval_expr(expr.left, chunk)
        right = _stub_eval_expr(expr.right, chunk)
        if expr.op == "+":
            return ColumnVector(
                dtype=left.dtype,
                data=left.data + right.data,
            )
        if expr.op == "*":
            return ColumnVector(
                dtype=left.dtype,
                data=left.data * right.data,
            )
        if expr.op == ">":
            return ColumnVector(dtype=DataType.BOOL, data=(left.data > right.data))
        if expr.op == ">=":
            return ColumnVector(dtype=DataType.BOOL, data=(left.data >= right.data))
        if expr.op == "<":
            return ColumnVector(dtype=DataType.BOOL, data=(left.data < right.data))
        if expr.op == "=":
            return ColumnVector(dtype=DataType.BOOL, data=(left.data == right.data))
        if expr.op == "AND":
            return ColumnVector(dtype=DataType.BOOL, data=(left.data & right.data))
    raise NotImplementedError(f"Unsupported stub expr: {expr}")


def _stub_eval_filter(predicate: Expr, chunk: DataChunk) -> DataChunk:
    """Zero-copy selection-vector filter stub."""
    mask_vec = _stub_eval_expr(predicate, chunk)
    indices = np.flatnonzero(mask_vec.data & mask_vec.non_null_mask())
    return chunk.select(indices)


def _stub_can_prune_row_group(
    predicates: list[Expr],
    zone_maps: dict[str, ZoneMap],
) -> bool:
    """Prune row group when `col > lit` or `col >= lit` or `col < lit` cannot match."""
    for pred in predicates:
        if (
            isinstance(pred, BinaryOp)
            and isinstance(pred.left, ColumnRef)
            and isinstance(pred.right, Literal)
        ):
            zm = zone_maps.get(pred.left.name)
            if zm is None or zm.all_null:
                continue
            val = pred.right.value
            if pred.op == ">" and zm.max_val <= val:
                return True
            if pred.op == ">=" and zm.max_val < val:
                return True
            if pred.op == "<" and zm.min_val >= val:
                return True
            if pred.op == "=" and (val < zm.min_val or val > zm.max_val):
                return True
    return False


class StubPartialAggState:
    """Thread-local partial aggregation state supporting GROUP BY + SUM/COUNT."""

    def __init__(
        self,
        group_by: list[tuple[Expr, str]],
        aggregates: list[tuple[AggregateCall, str]],
        eval_fn: Any,
    ) -> None:
        self.group_by = group_by
        self.aggregates = aggregates
        self.eval_fn = eval_fn
        self.groups: dict[tuple[Any, ...], list[int]] = {}
        self.thread_id = threading.get_ident()
        self.updates = 0

    def update(self, chunk: DataChunk) -> None:
        self.updates += 1
        n = chunk.num_rows
        if n == 0:
            return
        key_cols = [self.eval_fn(expr, chunk).to_pylist() for expr, _ in self.group_by]
        agg_cols = [
            (
                call.name.upper(),
                None
                if (not call.args or isinstance(call.args[0], Star))
                else self.eval_fn(call.args[0], chunk).to_pylist(),
            )
            for call, _ in self.aggregates
        ]
        for row_idx in range(n):
            key = tuple(col[row_idx] for col in key_cols)
            acc = self.groups.get(key)
            if acc is None:
                acc = [0] * len(self.aggregates)
                self.groups[key] = acc
            for i, (fn_name, vals) in enumerate(agg_cols):
                if fn_name == "COUNT":
                    if vals is None or vals[row_idx] is not None:
                        acc[i] += 1
                elif fn_name == "SUM":
                    if vals is not None and vals[row_idx] is not None:
                        acc[i] += int(vals[row_idx])

    @classmethod
    def merge_all(cls, states: list[StubPartialAggState]) -> StubPartialAggState:
        first = states[0]
        merged = cls(first.group_by, first.aggregates, first.eval_fn)
        for st in states:
            for key, acc in st.groups.items():
                if key not in merged.groups:
                    merged.groups[key] = list(acc)
                else:
                    for i in range(len(acc)):
                        merged.groups[key][i] += acc[i]
        return merged

    def finalize(self) -> DataChunk:
        if not self.group_by and not self.groups:
            # Global aggregation over 0 rows
            out_cols: dict[str, ColumnVector] = {}
            names: list[str] = []
            for call, out_name in self.aggregates:
                val = 0 if call.name.upper() == "COUNT" else None
                out_cols[out_name] = ColumnVector.from_pylist([val], DataType.INT64)
                names.append(out_name)
            return DataChunk(columns=out_cols, column_names=names)

        sorted_keys = sorted(self.groups.keys())
        out_cols = {}
        names = []
        for idx, (_, out_name) in enumerate(self.group_by):
            vals = [k[idx] for k in sorted_keys]
            dtype = (
                DataType.STRING
                if vals and isinstance(vals[0], str)
                else DataType.INT64
            )
            out_cols[out_name] = ColumnVector.from_pylist(vals, dtype)
            names.append(out_name)
        for idx, (_, out_name) in enumerate(self.aggregates):
            vals = [self.groups[k][idx] for k in sorted_keys]
            out_cols[out_name] = ColumnVector.from_pylist(vals, DataType.INT64)
            names.append(out_name)
        return DataChunk(columns=out_cols, column_names=names)


class StubHashAggregateOperator:
    def __init__(
        self,
        group_by: list[tuple[Expr, str]],
        aggregates: list[tuple[AggregateCall, str]],
        eval_fn: Any = None,
    ) -> None:
        self.group_by = group_by
        self.aggregates = aggregates
        self.eval_fn = eval_fn or _stub_eval_expr
        self.partial_states_created: list[StubPartialAggState] = []

    def create_partial_state(self) -> StubPartialAggState:
        st = StubPartialAggState(self.group_by, self.aggregates, self.eval_fn)
        self.partial_states_created.append(st)
        return st

    def execute(
        self,
        chunks: Iterator[DataChunk],
        stats: OperatorStats | None = None,
    ) -> DataChunk:
        state = self.create_partial_state()
        for chunk in chunks:
            if stats is not None:
                stats.rows_in += chunk.num_rows
            state.update(chunk)
        return state.finalize()


def _stub_format_plan(plan: PlanNode, stats: Any = None) -> str:
    lines: list[str] = []

    def walk(node: PlanNode, depth: int) -> None:
        indent = "  " * depth
        label = type(node).__name__
        if isinstance(node, ScanNode):
            label = f"Scan({node.table_name})"
        if isinstance(stats, dict) and id(node) in stats:
            st: OperatorStats = stats[id(node)]
            extra = (
                f" rgs={st.row_groups_total - st.row_groups_pruned}/{st.row_groups_total}"
                if st.row_groups_total > 0
                else ""
            )
            lines.append(f"{indent}{label} [rows_out={st.rows_out}{extra}]")
        else:
            lines.append(f"{indent}{label}")
        for child in node.children():
            if child is not None:
                walk(child, depth + 1)

    walk(plan, 0)
    return "\n".join(lines)


@pytest.fixture
def patch_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_eval_expr", _stub_eval_expr)
    monkeypatch.setattr(engine, "_eval_filter", _stub_eval_filter)
    monkeypatch.setattr(engine, "_can_prune_row_group", _stub_can_prune_row_group)
    monkeypatch.setattr(engine, "_format_plan", _stub_format_plan)
    monkeypatch.setattr(
        engine,
        "_create_hash_aggregate",
        lambda group_by, aggregates, eval_fn=None: StubHashAggregateOperator(
            group_by, aggregates, eval_fn=eval_fn
        ),
    )


def _sample_multi_rg_table() -> MockTableSource:
    """Four row groups with non-overlapping `id` ranges for zone-map & morsel tests."""
    rg0 = _make_chunk(
        {
            "id": (DataType.INT64, [1, 2, 3]),
            "dept": (DataType.STRING, ["eng", "sales", "eng"]),
            "amount": (DataType.INT64, [10, 20, 30]),
        }
    )
    rg1 = _make_chunk(
        {
            "id": (DataType.INT64, [11, 12, 13]),
            "dept": (DataType.STRING, ["sales", "hr", "eng"]),
            "amount": (DataType.INT64, [40, 50, 60]),
        }
    )
    rg2 = _make_chunk(
        {
            "id": (DataType.INT64, [21, 22, 23]),
            "dept": (DataType.STRING, ["hr", "eng", "sales"]),
            "amount": (DataType.INT64, [70, 80, 90]),
        }
    )
    rg3 = _make_chunk(
        {
            "id": (DataType.INT64, [31, 32, 33]),
            "dept": (DataType.STRING, ["eng", "hr", "sales"]),
            "amount": (DataType.INT64, [100, 110, 120]),
        }
    )
    return MockTableSource([rg0, rg1, rg2, rg3])


# ---------------------------------------------------------------------------
# 1. QueryResult tests
# ---------------------------------------------------------------------------


class TestQueryResult:
    def test_basic_accessors_and_conversions(self) -> None:
        chunk = _make_chunk(
            {
                "id": (DataType.INT64, [1, 2, 3]),
                "name": (DataType.STRING, ["alice", None, "charlie"]),
                "score": (DataType.FLOAT64, [9.5, 8.0, 7.25]),
            }
        )
        profile = QueryProfile(sql="SELECT * FROM t")
        res = QueryResult(chunk=chunk, profile=profile, plan_text="Scan(t)")

        assert res.num_rows == 3
        assert res.columns == ["id", "name", "score"]
        assert res.to_rows() == [
            (1, "alice", 9.5),
            (2, None, 8.0),
            (3, "charlie", 7.25),
        ]
        assert res.to_dicts() == [
            {"id": 1, "name": "alice", "score": 9.5},
            {"id": 2, "name": None, "score": 8.0},
            {"id": 3, "name": "charlie", "score": 7.25},
        ]
        arrow_tbl = res.to_arrow()
        assert isinstance(arrow_tbl, pa.Table)
        assert arrow_tbl.column_names == ["id", "name", "score"]
        assert arrow_tbl.num_rows == 3
        assert res.plan_text == "Scan(t)"

    def test_pretty_table_formatting_and_truncation(self) -> None:
        chunk = _make_chunk(
            {
                "id": (DataType.INT64, [1, 2, 3, 4]),
                "name": (DataType.STRING, ["alice", None, "charlie", "dave"]),
            }
        )
        res = QueryResult(chunk=chunk, profile=QueryProfile(sql="SELECT * FROM t"))

        full = res.pretty_table(max_rows=10)
        assert "alice" in full
        assert "NULL" in full
        assert "dave" in full
        assert "(4 rows)" in full

        truncated = res.pretty_table(max_rows=2)
        assert "alice" in truncated
        assert "NULL" in truncated
        assert "charlie" not in truncated
        assert "(showing 2 of 4 rows)" in truncated

    def test_pretty_table_edge_cases(self) -> None:
        # Empty with columns
        empty_cols = DataChunk.empty(
            TableSchema((ColumnSchema("a", DataType.INT64), ColumnSchema("b", DataType.STRING)))
        )
        res_empty = QueryResult(chunk=empty_cols, profile=QueryProfile(sql=""))
        txt = res_empty.pretty_table()
        assert "| a | b |" in txt
        assert "(0 rows)" in txt

        # Empty without columns
        res_no_cols = QueryResult(
            chunk=DataChunk(columns={}, column_names=[]),
            profile=QueryProfile(sql=""),
        )
        assert res_no_cols.pretty_table() == "(0 rows)"

        # Single row + multiline cell (like EXPLAIN output)
        multiline = _make_chunk({"plan": (DataType.STRING, ["Project\n  Scan(t)"])})
        res_ml = QueryResult(chunk=multiline, profile=QueryProfile(sql="EXPLAIN"))
        ml_txt = res_ml.pretty_table()
        assert "Project" in ml_txt
        assert "  Scan(t)" in ml_txt
        assert "(1 row)" in ml_txt


# ---------------------------------------------------------------------------
# 2. Database registration & catalog tests
# ---------------------------------------------------------------------------


class TestDatabaseRegistration:
    def test_case_insensitive_registry(self) -> None:
        db = Database()
        src1 = _sample_multi_rg_table()
        src2 = _sample_multi_rg_table()

        db.register("Orders", src1)
        assert "orders" in db.tables()
        assert db._get_table("ORDERS") is src1
        assert db._get_table("orders") is src1

        # Re-registering with different case overwrites cleanly
        db.register("ORDERS", src2)
        assert len(db.tables()) == 1
        assert db._get_table("Orders") is src2

        # tables() returns a defensive copy
        snapshot = db.tables()
        snapshot["injected"] = src1
        assert "injected" not in db.tables()

    def test_register_arrow_dict_and_file_helpers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded: list[tuple[str, Any]] = []
        dummy_src = _sample_multi_rg_table()

        def fake_from_arrow(tbl: pa.Table) -> MockTableSource:
            recorded.append(("arrow", tbl))
            return dummy_src

        def fake_from_dict(data: dict[str, list[Any]]) -> MockTableSource:
            recorded.append(("dict", data))
            return dummy_src

        def fake_parquet(path: str | Path) -> MockTableSource:
            recorded.append(("parquet", path))
            return dummy_src

        def fake_vql(path: str | Path) -> MockTableSource:
            recorded.append(("vql", path))
            return dummy_src

        def fake_csv(path: str | Path) -> MockTableSource:
            recorded.append(("csv", path))
            return dummy_src

        monkeypatch.setattr(engine, "_memory_table_from_arrow", fake_from_arrow)
        monkeypatch.setattr(engine, "_memory_table_from_dict", fake_from_dict)
        monkeypatch.setattr(engine, "_open_parquet_table", fake_parquet)
        monkeypatch.setattr(engine, "_open_vql_table", fake_vql)
        monkeypatch.setattr(engine, "_open_csv_table", fake_csv)

        db = Database()
        pa_tbl = pa.table({"x": [1, 2]})
        db.register("FromArrow", pa_tbl)
        db.register("FromDict", {"x": [1, 2]})
        db.register_parquet("Pq", "/tmp/a.parquet")
        db.register_vql("Vql", Path("/tmp/a.vql"))
        db.register_csv("Csv", "/tmp/a.csv")

        assert set(db.tables().keys()) == {"fromarrow", "fromdict", "pq", "vql", "csv"}
        assert [tag for tag, _ in recorded] == ["arrow", "dict", "parquet", "vql", "csv"]

    def test_registration_and_parameter_validation(self) -> None:
        db = Database()
        with pytest.raises(ValueError):
            db.register("   ", _sample_multi_rg_table())
        with pytest.raises(TypeError):
            db.register("bad", 12345)
        with pytest.raises(ExecutionError):
            db._get_table("nonexistent")
        with pytest.raises(ValueError):
            db.execute("SELECT 1", threads=0)
        with pytest.raises(ValueError):
            db.execute("SELECT 1", chunk_size=0)
        with pytest.raises(ValueError):
            db.explain("SELECT 1", threads=0)


# ---------------------------------------------------------------------------
# 3. Helper unit tests (morsel partitioning, pipeline detection, prefixes)
# ---------------------------------------------------------------------------


class TestEngineHelpers:
    def test_partition_morsels(self) -> None:
        assert _partition_morsels([], 4) == []
        assert _partition_morsels([0, 1, 2], 1) == [[0, 1, 2]]
        assert _partition_morsels([0, 1, 2], 8) == [[0], [1], [2]]
        assert _partition_morsels([0, 1, 2, 3, 4], 2) == [[0, 1, 2], [3, 4]]
        assert _partition_morsels([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 4) == [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7],
            [8, 9],
        ]

    def test_extract_scan_pipeline(self) -> None:
        scan = ScanNode(table_name="t")
        flt = FilterNode(child=scan, predicate=Literal(True, DataType.BOOL))
        proj = ProjectNode(child=flt, expressions=[(ColumnRef("id"), "id")])

        assert _extract_scan_pipeline(scan) == (scan, [])
        assert _extract_scan_pipeline(flt) == (scan, [flt])
        assert _extract_scan_pipeline(proj) == (scan, [flt, proj])

        join = JoinNode(left=scan, right=ScanNode(table_name="u"), join_type="INNER")
        assert _extract_scan_pipeline(join) is None
        assert _extract_scan_pipeline(SortNode(child=scan, order_by=[])) is None

    def test_infer_table_prefix(self) -> None:
        assert _infer_table_prefix(ScanNode(table_name="users")) == "users"
        assert _infer_table_prefix(ScanNode(table_name="users", alias="u")) == "u"
        flt = FilterNode(
            child=ScanNode(table_name="orders", alias="o"),
            predicate=Literal(True, DataType.BOOL),
        )
        assert _infer_table_prefix(flt) == "o"
        join = JoinNode(
            left=ScanNode(table_name="a"),
            right=ScanNode(table_name="b"),
            join_type="INNER",
        )
        assert _infer_table_prefix(join) is None


# ---------------------------------------------------------------------------
# 4. ScanNode, FilterNode, ProjectNode, LimitNode execution tests
# ---------------------------------------------------------------------------


class TestCoreOperators:
    def test_scan_zone_map_pruning_and_stats(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        # Predicate `id > 20` prunes rg0 (max=3) and rg1 (max=13), keeps rg2 & rg3
        pred = BinaryOp(">", ColumnRef("id"), Literal(20, DataType.INT64))
        plan = ScanNode(table_name="sales", columns=["id", "amount"], filters=[pred])

        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        res = db.execute("SELECT id, amount FROM sales WHERE id > 20", threads=1)
        assert res.columns == ["id", "amount"]
        assert res.to_rows() == [
            (21, 70),
            (22, 80),
            (23, 90),
            (31, 100),
            (32, 110),
            (33, 120),
        ]
        # Verify pruned row groups were never scanned
        assert table.requested_row_groups == [[2, 3]]
        assert table.requested_columns == [["id", "amount"]]
        assert res.profile.row_groups_total == 4
        assert res.profile.row_groups_pruned == 2
        assert res.profile.operators[0].rows_in == 6
        assert res.profile.operators[0].rows_out == 6

    def test_scan_all_row_groups_pruned_preserves_schema(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        pred = BinaryOp(">", ColumnRef("id"), Literal(999, DataType.INT64))
        plan = ScanNode(table_name="sales", columns=["id", "dept"], filters=[pred])

        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        res = db.execute("SELECT id, dept FROM sales WHERE id > 999")
        assert res.num_rows == 0
        assert res.columns == ["id", "dept"]
        assert table.requested_row_groups == []  # Never called iter_chunks!
        assert res.profile.row_groups_total == 4
        assert res.profile.row_groups_pruned == 4

    def test_scan_zero_copy_selection_and_project_qualified_alias(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        # Verify FilterNode / ScanNode passes selection vector lazily before ProjectNode
        seen_selections: list[bool] = []
        orig_eval_expr = _stub_eval_expr

        def spy_eval_expr(expr: Expr, chunk: DataChunk) -> ColumnVector:
            if isinstance(expr, ColumnRef) and expr.table == "s":
                seen_selections.append(chunk.selection is not None)
            return orig_eval_expr(expr, chunk)

        monkeypatch.setattr(engine, "_eval_expr", spy_eval_expr)

        scan = ScanNode(
            table_name="sales",
            alias="s",
            filters=[BinaryOp(">", ColumnRef("amount"), Literal(100, DataType.INT64))],
        )
        proj = ProjectNode(
            child=scan,
            expressions=[
                (ColumnRef("id", table="s"), "sale_id"),
                (
                    BinaryOp("*", ColumnRef("amount", table="s"), Literal(2, DataType.INT64)),
                    "double_amt",
                ),
            ],
        )

        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: proj)
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        res = db.execute("SELECT s.id AS sale_id, s.amount * 2 AS double_amt FROM sales s")
        assert res.columns == ["sale_id", "double_amt"]
        assert res.to_rows() == [(32, 220), (33, 240)]
        # Selection vector remained lazy (not materialized) when reaching ProjectNode
        assert seen_selections and all(seen_selections)

    def test_project_star_and_childless(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        # Star expansion in ProjectNode
        plan_star = ProjectNode(
            child=LimitNode(child=ScanNode(table_name="sales"), limit=2),
            expressions=[(Star(), "*")],
        )
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan_star)
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)
        res_star = db.execute("SELECT * FROM sales LIMIT 2")
        assert res_star.columns == ["id", "dept", "amount"]
        assert res_star.num_rows == 2

        # Childless ProjectNode (e.g. SELECT 1 + 2 AS three)
        plan_const = ProjectNode(
            child=None,  # type: ignore[arg-type]
            expressions=[
                (BinaryOp("+", Literal(1, DataType.INT64), Literal(2, DataType.INT64)), "three")
            ],
        )
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan_const)
        res_const = db.execute("SELECT 1 + 2 AS three")
        assert res_const.to_dicts() == [{"three": 3}]

    def test_limit_node_offset_chunk_boundaries_and_early_stop(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        # 4 row groups of 3 rows each (12 rows total), chunk_size=2 -> 8 tiny chunks
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        # Case 1: offset=2, limit=4 across chunk boundaries
        plan = LimitNode(
            child=ScanNode(table_name="sales", columns=["id"]),
            limit=4,
            offset=2,
        )
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)
        res = db.execute("SELECT id FROM sales LIMIT 4 OFFSET 2", chunk_size=2)
        assert res.to_rows() == [(3,), (11,), (12,), (13,)]

        # Case 2: verify early termination does not scan later chunks
        pulled_chunks = 0

        class CountingTable(MockTableSource):
            def iter_chunks(
                self,
                columns: list[str] | None = None,
                row_group_ids: list[int] | None = None,
                chunk_size: int = 4096,
            ) -> Iterator[DataChunk]:
                nonlocal pulled_chunks
                for c in super().iter_chunks(columns, row_group_ids, chunk_size):
                    pulled_chunks += 1
                    yield c

        counting = CountingTable(table._rg_chunks)
        db.register("counting", counting)
        plan_early = LimitNode(child=ScanNode(table_name="counting", columns=["id"]), limit=2)
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan_early)
        res_early = db.execute("SELECT id FROM counting LIMIT 2", chunk_size=3)
        assert res_early.to_rows() == [(1,), (2,)]
        assert pulled_chunks == 1  # Stopped after first row group!

        # Case 3: limit=0 preserves schema
        pulled_chunks = 0
        plan_zero = LimitNode(child=ScanNode(table_name="counting", columns=["id", "dept"]), limit=0)
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan_zero)
        res_zero = db.execute("SELECT id, dept FROM counting LIMIT 0", chunk_size=3)
        assert res_zero.num_rows == 0
        assert res_zero.columns == ["id", "dept"]
        assert pulled_chunks == 1

        # Case 4: offset > total rows preserves schema
        plan_past = LimitNode(child=ScanNode(table_name="sales", columns=["id"]), limit=5, offset=99)
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan_past)
        res_past = db.execute("SELECT id FROM sales LIMIT 5 OFFSET 99")
        assert res_past.num_rows == 0
        assert res_past.columns == ["id"]

        # Case 5: offset with limit=None
        plan_offset_only = LimitNode(
            child=ScanNode(table_name="sales", columns=["id"]),
            limit=None,
            offset=10,
        )
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan_offset_only)
        res_off = db.execute("SELECT id FROM sales OFFSET 10")
        assert res_off.to_rows() == [(32,), (33,)]


# ---------------------------------------------------------------------------
# 5. Morsel-Driven Parallel Pipeline tests
# ---------------------------------------------------------------------------


class TestMorselParallelExecution:
    def test_parallel_aggregate_matches_single_threaded_with_filter_project_and_pruning(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        created_ops: list[StubHashAggregateOperator] = []

        def make_agg(group_by: Any, aggregates: Any, eval_fn: Any = None) -> StubHashAggregateOperator:
            op = StubHashAggregateOperator(group_by, aggregates, eval_fn=eval_fn)
            created_ops.append(op)
            return op

        monkeypatch.setattr(engine, "_create_hash_aggregate", make_agg)

        # Pipeline: Aggregate -> Project -> Filter -> Scan (with pushed filter pruning rg0!)
        def make_plan() -> AggregateNode:
            scan = ScanNode(
                table_name="sales",
                filters=[BinaryOp(">", ColumnRef("id"), Literal(10, DataType.INT64))],
            )
            flt = FilterNode(
                child=scan,
                predicate=BinaryOp(">", ColumnRef("amount"), Literal(45, DataType.INT64)),
            )
            proj = ProjectNode(
                child=flt,
                expressions=[
                    (ColumnRef("dept"), "dept"),
                    (BinaryOp("*", ColumnRef("amount"), Literal(2, DataType.INT64)), "amt2"),
                ],
            )
            return AggregateNode(
                child=proj,
                group_by=[(ColumnRef("dept"), "dept")],
                aggregates=[
                    (AggregateCall("SUM", (ColumnRef("amt2"),)), "total_amt2"),
                    (AggregateCall("COUNT", (Star(),)), "cnt"),
                ],
            )

        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: make_plan())
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        res_single = db.execute("SELECT dept, SUM(amount*2), COUNT(*) FROM sales GROUP BY dept", threads=1)
        table.requested_row_groups.clear()

        res_parallel = db.execute("SELECT dept, SUM(amount*2), COUNT(*) FROM sales GROUP BY dept", threads=4)

        assert res_parallel.to_dicts() == res_single.to_dicts()
        assert res_parallel.to_dicts() == [
            {"dept": "eng", "total_amt2": (60 + 80 + 100) * 2, "cnt": 3},
            {"dept": "hr", "total_amt2": (50 + 70 + 110) * 2, "cnt": 3},
            {"dept": "sales", "total_amt2": (90 + 120) * 2, "cnt": 2},
        ]

        # 3 kept row groups ([1, 2, 3]) across threads=4 -> 3 workers ([1], [2], [3])
        assert sorted(table.requested_row_groups) == [[1], [2], [3]]
        assert len(created_ops[-1].partial_states_created) == 3
        assert res_parallel.profile.threads == 4
        assert res_parallel.profile.row_groups_total == 4
        assert res_parallel.profile.row_groups_pruned == 1

        agg_stats = res_parallel.profile.operators[0]
        assert agg_stats.operator == "HashAggregate"
        assert agg_stats.extra["parallel"] is True
        assert agg_stats.extra["morsel_workers"] == 3
        assert agg_stats.rows_in == 8
        assert agg_stats.rows_out == 3

    def test_parallel_scan_and_fused_filter_project_pipeline(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        # Direct ScanNode with threads=2 (4 RGs -> [[0, 1], [2, 3]])
        scan_plan = ScanNode(
            table_name="sales",
            columns=["id", "amount"],
            filters=[BinaryOp(">", ColumnRef("amount"), Literal(25, DataType.INT64))],
        )
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: scan_plan)
        r1 = db.execute("SELECT id, amount FROM sales WHERE amount > 25", threads=1)
        table.requested_row_groups.clear()
        r2 = db.execute("SELECT id, amount FROM sales WHERE amount > 25", threads=2)
        assert r2.to_rows() == r1.to_rows()
        assert sorted(table.requested_row_groups) == [[0, 1], [2, 3]]
        assert r2.profile.operators[0].extra["parallel"] is True
        assert r2.profile.operators[0].extra["morsel_workers"] == 2

        # Fused ProjectNode -> FilterNode -> ScanNode with threads=4
        def make_fused() -> ProjectNode:
            return ProjectNode(
                child=FilterNode(
                    child=ScanNode(table_name="sales"),
                    predicate=BinaryOp(">=", ColumnRef("amount"), Literal(50, DataType.INT64)),
                ),
                expressions=[
                    (ColumnRef("id"), "id"),
                    (BinaryOp("+", ColumnRef("amount"), Literal(1, DataType.INT64)), "amt_plus_1"),
                ],
            )

        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: make_fused())
        p1 = db.execute("SELECT id, amount + 1 FROM sales WHERE amount >= 50", threads=1)
        table.requested_row_groups.clear()
        p4 = db.execute("SELECT id, amount + 1 FROM sales WHERE amount >= 50", threads=4)
        assert p4.to_rows() == p1.to_rows()
        assert sorted(table.requested_row_groups) == [[0], [1], [2], [3]]

    def test_parallel_aggregate_falls_back_when_fewer_than_two_kept_rgs(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        # Predicate prunes rg0, rg1, rg2 -> only rg3 kept (< 2)
        plan = AggregateNode(
            child=ScanNode(
                table_name="sales",
                filters=[BinaryOp(">", ColumnRef("id"), Literal(30, DataType.INT64))],
            ),
            group_by=[],
            aggregates=[(AggregateCall("SUM", (ColumnRef("amount"),)), "total")],
        )
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        res = db.execute("SELECT SUM(amount) FROM sales WHERE id > 30", threads=4)
        assert res.to_dicts() == [{"total": 330}]
        assert res.profile.row_groups_total == 4
        assert res.profile.row_groups_pruned == 3
        assert "parallel" not in res.profile.operators[0].extra


# ---------------------------------------------------------------------------
# 6. JoinNode, DistinctNode, WindowNode, SortNode, TopNNode dispatch tests
# ---------------------------------------------------------------------------


class TestOperatorDispatch:
    def test_join_passes_prefixes_and_arguments(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        db = Database()
        db.register(
            "users",
            MockTableSource(
                [_make_chunk({"id": (DataType.INT64, [1, 2]), "name": (DataType.STRING, ["a", "b"])})]
            ),
        )
        db.register(
            "orders",
            MockTableSource(
                [_make_chunk({"uid": (DataType.INT64, [1]), "amt": (DataType.INT64, [99])})]
            ),
        )

        captured: dict[str, Any] = {}

        def fake_join(**kwargs: Any) -> Iterator[DataChunk]:
            captured.update(kwargs)
            left_all = list(kwargs["left_chunks"])
            right_all = list(kwargs["right_chunks"])
            assert len(left_all) == 1 and len(right_all) == 1
            yield _make_chunk(
                {
                    "u.id": (DataType.INT64, [1]),
                    "o.amt": (DataType.INT64, [99]),
                }
            )

        monkeypatch.setattr(engine, "_execute_hash_join", fake_join)
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        plan = JoinNode(
            left=FilterNode(
                child=ScanNode(table_name="users", alias="u"),
                predicate=BinaryOp(">", ColumnRef("id"), Literal(0, DataType.INT64)),
            ),
            right=ScanNode(table_name="orders", alias="o"),
            join_type="LEFT",
            left_keys=[ColumnRef("id", table="u")],
            right_keys=[ColumnRef("uid", table="o")],
            build_side="right",
        )
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)

        res = db.execute("SELECT * FROM users u LEFT JOIN orders o ON u.id = o.uid")
        assert res.to_dicts() == [{"u.id": 1, "o.amt": 99}]
        assert captured["left_prefix"] == "u"
        assert captured["right_prefix"] == "o"
        assert captured["join_type"] == "LEFT"
        assert captured["build_side"] == "right"
        assert captured["eval_fn"] is _stub_eval_expr
        assert isinstance(captured["stats"], OperatorStats)
        assert captured["stats"].rows_out == 1

    def test_distinct_window_sort_topn_dispatch(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        db = Database()
        db.register(
            "t",
            MockTableSource([_make_chunk({"x": (DataType.INT64, [3, 1, 2, 1])})]),
        )
        calls: list[str] = []

        def fake_distinct(chunks: Iterator[DataChunk], stats: Any = None) -> Iterator[DataChunk]:
            calls.append("distinct")
            c = DataChunk.concat(list(chunks))
            vals = list(dict.fromkeys(c.get_column("x").to_pylist()))
            yield _make_chunk({"x": (DataType.INT64, vals)})

        def fake_window(
            chunks: Iterator[DataChunk],
            windows: Any,
            eval_fn: Any = None,
            chunk_size: int = 4096,
            stats: Any = None,
        ) -> Iterator[DataChunk]:
            calls.append("window")
            c = DataChunk.concat(list(chunks))
            xs = c.get_column("x").to_pylist()
            yield _make_chunk(
                {
                    "x": (DataType.INT64, xs),
                    "rn": (DataType.INT64, list(range(1, len(xs) + 1))),
                }
            )

        def fake_sort(
            chunks: Iterator[DataChunk],
            order_by: Any,
            eval_fn: Any = None,
            chunk_size: int = 4096,
            stats: Any = None,
        ) -> Iterator[DataChunk]:
            calls.append("sort")
            c = DataChunk.concat(list(chunks))
            rows = sorted(c.to_rows(), key=lambda r: r[0])
            yield _make_chunk(
                {
                    "x": (DataType.INT64, [r[0] for r in rows]),
                    "rn": (DataType.INT64, [r[1] for r in rows]),
                }
            )

        def fake_topn(
            chunks: Iterator[DataChunk],
            order_by: Any,
            limit: int,
            offset: int = 0,
            eval_fn: Any = None,
            chunk_size: int = 4096,
            stats: Any = None,
        ) -> Iterator[DataChunk]:
            calls.append(f"topn:{limit}:{offset}")
            c = DataChunk.concat(list(chunks))
            yield c.slice(offset, limit)

        monkeypatch.setattr(engine, "_execute_distinct", fake_distinct)
        monkeypatch.setattr(engine, "_execute_window", fake_window)
        monkeypatch.setattr(engine, "_execute_sort", fake_sort)
        monkeypatch.setattr(engine, "_execute_topn", fake_topn)
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        plan = TopNNode(
            child=SortNode(
                child=WindowNode(
                    child=DistinctNode(child=ScanNode(table_name="t")),
                    windows=[(WindowCall("ROW_NUMBER"), "rn")],
                ),
                order_by=[OrderByItem(ColumnRef("x"))],
            ),
            order_by=[OrderByItem(ColumnRef("x"))],
            limit=2,
            offset=1,
        )
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)

        res = db.execute("SELECT DISTINCT x, ROW_NUMBER() OVER () AS rn FROM t ORDER BY x LIMIT 2 OFFSET 1")
        assert calls == ["topn:2:1", "sort", "window", "distinct"]
        assert res.to_rows() == [(2, 3), (3, 1)]
        assert [op.operator for op in res.profile.operators] == [
            "TopN(limit=2)",
            "Sort",
            "Window",
            "Distinct",
            "Scan(t)",
        ]

    def test_unsupported_plan_node_raises(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        @dataclass
        class CustomNode(PlanNode):
            pass

        db = Database()
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: CustomNode())
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        with pytest.raises(ExecutionError, match="Unsupported plan node"):
            db.execute("SELECT 1")


# ---------------------------------------------------------------------------
# 7. ExplainStmt, Database.explain(), optimize flag, and QueryProfile tests
# ---------------------------------------------------------------------------


class TestExplainAndProfiling:
    def test_execute_explain_and_explain_analyze(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        inner_stmt = SelectStmt(items=(SelectItem(Star()),))
        plan = ScanNode(
            table_name="sales",
            filters=[BinaryOp(">", ColumnRef("id"), Literal(20, DataType.INT64))],
        )

        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)
        monkeypatch.setattr(engine, "_optimize_plan", lambda p, r: p)

        # EXPLAIN (analyze=False): must NOT scan table
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: ExplainStmt(query=inner_stmt, analyze=False))
        res_plain = db.execute("EXPLAIN SELECT * FROM sales WHERE id > 20")
        assert res_plain.columns == ["plan"]
        assert res_plain.num_rows == 1
        assert "Scan(sales)" in res_plain.to_dicts()[0]["plan"]
        assert res_plain.plan_text == res_plain.to_dicts()[0]["plan"]
        assert res_plain.profile.exec_ms == 0.0
        assert table.requested_row_groups == []

        # EXPLAIN ANALYZE: MUST execute and embed stats
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: ExplainStmt(query=inner_stmt, analyze=True))
        res_analyze = db.execute("EXPLAIN ANALYZE SELECT * FROM sales WHERE id > 20")
        assert res_analyze.columns == ["plan"]
        assert res_analyze.num_rows == 1
        assert "rows_out=6" in res_analyze.plan_text
        assert "rgs=2/4" in res_analyze.plan_text
        assert res_analyze.profile.row_groups_total == 4
        assert res_analyze.profile.row_groups_pruned == 2
        assert table.requested_row_groups == [[2, 3]]

    def test_explain_method_and_optimize_flag(
        self, monkeypatch: pytest.MonkeyPatch, patch_stubs: None
    ) -> None:
        table = _sample_multi_rg_table()
        db = Database()
        db.register("sales", table)

        opt_calls = 0

        def spy_optimize(p: PlanNode, row_counts: dict[str, int]) -> PlanNode:
            nonlocal opt_calls
            opt_calls += 1
            return p

        plan = ScanNode(table_name="sales", columns=["id"])
        monkeypatch.setattr(engine, "_parse_sql", lambda sql: SelectStmt(items=()))
        monkeypatch.setattr(engine, "_build_logical_plan", lambda s, c, r: plan)
        monkeypatch.setattr(engine, "_optimize_plan", spy_optimize)

        txt_no_opt = db.explain("SELECT id FROM sales", analyze=False, optimize=False)
        assert "Scan(sales)" in txt_no_opt
        assert opt_calls == 0

        txt_opt = db.explain("SELECT id FROM sales", analyze=True, optimize=True)
        assert "rows_out=12" in txt_opt
        assert opt_calls == 1

        # Also test execute(..., optimize=False) profile fields
        res = db.execute("SELECT id FROM sales", optimize=False)
        assert res.profile.optimized is False
        assert res.profile.parse_ms >= 0.0
        assert res.profile.plan_ms >= 0.0
        assert res.profile.exec_ms >= 0.0
        assert res.profile.total_ms >= 0.0
        assert opt_calls == 1
