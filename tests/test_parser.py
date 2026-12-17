"""Comprehensive unit tests for the vecql SQL lexer and parser."""

from __future__ import annotations

import pytest

from vecql.ast import (
    CTE,
    AggregateCall,
    Between,
    BinaryOp,
    CaseWhen,
    Cast,
    ColumnRef,
    ExplainStmt,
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
from vecql.parser import Token, parse_expr, parse_sql, tokenize
from vecql.types import DataType, ParseError

# ======================================================================
# Lexer tests
# ======================================================================


class TestLexer:
    def test_keywords_and_identifiers(self) -> None:
        tokens = tokenize("select a, Foo_Bar, \"select\", \"my \"\"col\"\"\" from tbl")
        assert [(t.kind, t.value) for t in tokens] == [
            ("KEYWORD", "SELECT"),
            ("IDENT", "a"),
            ("PUNCT", ","),
            ("IDENT", "Foo_Bar"),
            ("PUNCT", ","),
            ("IDENT", "select"),
            ("PUNCT", ","),
            ("IDENT", 'my "col"'),
            ("KEYWORD", "FROM"),
            ("IDENT", "tbl"),
        ]

    def test_numbers_and_scientific_notation(self) -> None:
        tokens = tokenize("0 42 3.14 .5 10. 1e-3 1E+5 2.5e10 .5e-2")
        assert [(t.kind, t.value) for t in tokens] == [
            ("INT", "0"),
            ("INT", "42"),
            ("FLOAT", "3.14"),
            ("FLOAT", ".5"),
            ("FLOAT", "10."),
            ("FLOAT", "1e-3"),
            ("FLOAT", "1E+5"),
            ("FLOAT", "2.5e10"),
            ("FLOAT", ".5e-2"),
        ]

    def test_strings_and_escaping(self) -> None:
        tokens = tokenize("'' 'hello' 'it''s ok' '''' 'line1\nline2'")
        assert [(t.kind, t.value) for t in tokens] == [
            ("STRING", ""),
            ("STRING", "hello"),
            ("STRING", "it's ok"),
            ("STRING", "'"),
            ("STRING", "line1\nline2"),
        ]

    def test_all_operators_and_punctuation(self) -> None:
        tokens = tokenize("= != <> < <= > >= + - * / % || ( ) , . ;")
        assert [(t.kind, t.value) for t in tokens] == [
            ("OP", "="),
            ("OP", "!="),
            ("OP", "<>"),
            ("OP", "<"),
            ("OP", "<="),
            ("OP", ">"),
            ("OP", ">="),
            ("OP", "+"),
            ("OP", "-"),
            ("OP", "*"),
            ("OP", "/"),
            ("OP", "%"),
            ("OP", "||"),
            ("PUNCT", "("),
            ("PUNCT", ")"),
            ("PUNCT", ","),
            ("PUNCT", "."),
            ("PUNCT", ";"),
        ]

    def test_comments_and_locations(self) -> None:
        sql = (
            "-- leading comment\n"
            "SELECT /* inline */ a,\n"
            "/* multi\n"
            "   line */ b -- trailing comment"
        )
        tokens = tokenize(sql)
        assert tokens == [
            Token("KEYWORD", "SELECT", 2, 1),
            Token("IDENT", "a", 2, 21),
            Token("PUNCT", ",", 2, 22),
            Token("IDENT", "b", 4, 12),
        ]

    def test_crlf_line_tracking(self) -> None:
        tokens = tokenize("SELECT\r\n  x\r\nFROM t")
        assert [(t.value, t.line, t.col) for t in tokens] == [
            ("SELECT", 1, 1),
            ("x", 2, 3),
            ("FROM", 3, 1),
            ("t", 3, 6),
        ]

    @pytest.mark.parametrize(
        "bad_sql,expected_loc",
        [
            ("SELECT 'unterminated", "line 1, col 8"),
            ("SELECT /* never closed", "line 1, col 8"),
            ('SELECT "unterminated', "line 1, col 8"),
            ('SELECT ""', "line 1, col 8"),
            ("SELECT 1e", "line 1, col 8"),
            ("SELECT 1e+", "line 1, col 8"),
            ("SELECT 123abc", "line 1, col 8"),
            ("SELECT 1.2.3", "line 1, col 8"),
            ("SELECT @x", "line 1, col 8"),
            ("SELECT a | b", "line 1, col 10"),
            ("SELECT a ! b", "line 1, col 10"),
            ("SELECT 1\n  #bad", "line 2, col 3"),
        ],
    )
    def test_lexer_errors_include_line_col(self, bad_sql: str, expected_loc: str) -> None:
        with pytest.raises(ParseError, match=expected_loc):
            tokenize(bad_sql)


# ======================================================================
# Expression parser tests
# ======================================================================


class TestExpressions:
    def test_literals(self) -> None:
        assert parse_expr("42") == Literal(42, DataType.INT64)
        assert parse_expr("3.14") == Literal(3.14, DataType.FLOAT64)
        assert parse_expr("1e-3") == Literal(1e-3, DataType.FLOAT64)
        assert parse_expr("'hello''world'") == Literal("hello'world", DataType.STRING)
        assert parse_expr("TRUE") == Literal(True, DataType.BOOL)
        assert parse_expr("false") == Literal(False, DataType.BOOL)
        assert parse_expr("NULL") == Literal(None, None)

    def test_column_refs(self) -> None:
        assert parse_expr("amount") == ColumnRef("amount")
        assert parse_expr("orders.amount") == ColumnRef("amount", table="orders")
        assert parse_expr('"select"') == ColumnRef("select")
        assert parse_expr('"t"."my col"') == ColumnRef("my col", table="t")

    def test_arithmetic_precedence_and_associativity(self) -> None:
        assert parse_expr("1 + 2 * 3") == BinaryOp(
            "+",
            Literal(1, DataType.INT64),
            BinaryOp("*", Literal(2, DataType.INT64), Literal(3, DataType.INT64)),
        )
        assert parse_expr("(1 + 2) * 3") == BinaryOp(
            "*",
            BinaryOp("+", Literal(1, DataType.INT64), Literal(2, DataType.INT64)),
            Literal(3, DataType.INT64),
        )
        assert parse_expr("10 - 3 - 2") == BinaryOp(
            "-",
            BinaryOp("-", Literal(10, DataType.INT64), Literal(3, DataType.INT64)),
            Literal(2, DataType.INT64),
        )
        assert parse_expr("24 / 6 % 3") == BinaryOp(
            "%",
            BinaryOp("/", Literal(24, DataType.INT64), Literal(6, DataType.INT64)),
            Literal(3, DataType.INT64),
        )
        assert parse_expr("'a' || 'b' || 'c'") == BinaryOp(
            "||",
            BinaryOp("||", Literal("a", DataType.STRING), Literal("b", DataType.STRING)),
            Literal("c", DataType.STRING),
        )

    def test_unary_operators(self) -> None:
        assert parse_expr("-5") == UnaryOp("-", Literal(5, DataType.INT64))
        assert parse_expr("+x") == UnaryOp("+", ColumnRef("x"))
        assert parse_expr("-a * b") == BinaryOp(
            "*", UnaryOp("-", ColumnRef("a")), ColumnRef("b")
        )
        assert parse_expr("-(a + b)") == UnaryOp(
            "-", BinaryOp("+", ColumnRef("a"), ColumnRef("b"))
        )

    def test_boolean_and_comparison_precedence(self) -> None:
        assert parse_expr("a OR b AND c") == BinaryOp(
            "OR",
            ColumnRef("a"),
            BinaryOp("AND", ColumnRef("b"), ColumnRef("c")),
        )
        assert parse_expr("NOT a = 1 AND b <> 2") == BinaryOp(
            "AND",
            UnaryOp("NOT", BinaryOp("=", ColumnRef("a"), Literal(1, DataType.INT64))),
            BinaryOp("!=", ColumnRef("b"), Literal(2, DataType.INT64)),
        )
        assert parse_expr("NOT NOT flag") == UnaryOp(
            "NOT", UnaryOp("NOT", ColumnRef("flag"))
        )
        assert parse_expr("x != 1") == BinaryOp("!=", ColumnRef("x"), Literal(1, DataType.INT64))
        assert parse_expr("x < 1") == BinaryOp("<", ColumnRef("x"), Literal(1, DataType.INT64))
        assert parse_expr("x <= 1") == BinaryOp("<=", ColumnRef("x"), Literal(1, DataType.INT64))
        assert parse_expr("x > 1") == BinaryOp(">", ColumnRef("x"), Literal(1, DataType.INT64))
        assert parse_expr("x >= 1") == BinaryOp(">=", ColumnRef("x"), Literal(1, DataType.INT64))

    def test_predicates_is_null_in_between_like(self) -> None:
        assert parse_expr("x IS NULL") == IsNull(ColumnRef("x"), negated=False)
        assert parse_expr("x IS NOT NULL") == IsNull(ColumnRef("x"), negated=True)

        assert parse_expr("x IN (1, 2, 3)") == InList(
            ColumnRef("x"),
            (
                Literal(1, DataType.INT64),
                Literal(2, DataType.INT64),
                Literal(3, DataType.INT64),
            ),
            negated=False,
        )
        assert parse_expr("x NOT IN ('a', 'b')") == InList(
            ColumnRef("x"),
            (Literal("a", DataType.STRING), Literal("b", DataType.STRING)),
            negated=True,
        )

        # BETWEEN must bind its AND before outer boolean AND
        assert parse_expr("x BETWEEN 1 + 1 AND 2 * 5 AND y = 3") == BinaryOp(
            "AND",
            Between(
                ColumnRef("x"),
                BinaryOp("+", Literal(1, DataType.INT64), Literal(1, DataType.INT64)),
                BinaryOp("*", Literal(2, DataType.INT64), Literal(5, DataType.INT64)),
                negated=False,
            ),
            BinaryOp("=", ColumnRef("y"), Literal(3, DataType.INT64)),
        )
        assert parse_expr("x NOT BETWEEN 10 AND 20") == Between(
            ColumnRef("x"),
            Literal(10, DataType.INT64),
            Literal(20, DataType.INT64),
            negated=True,
        )

        assert parse_expr("name LIKE 'foo' || '%'") == Like(
            ColumnRef("name"),
            BinaryOp("||", Literal("foo", DataType.STRING), Literal("%", DataType.STRING)),
            case_insensitive=False,
            negated=False,
        )
        assert parse_expr("name NOT LIKE '%bar'") == Like(
            ColumnRef("name"),
            Literal("%bar", DataType.STRING),
            case_insensitive=False,
            negated=True,
        )
        assert parse_expr("name ILIKE 'abc%'") == Like(
            ColumnRef("name"),
            Literal("abc%", DataType.STRING),
            case_insensitive=True,
            negated=False,
        )
        assert parse_expr("name NOT ILIKE '%xyz%'") == Like(
            ColumnRef("name"),
            Literal("%xyz%", DataType.STRING),
            case_insensitive=True,
            negated=True,
        )

    def test_case_searched_and_simple(self) -> None:
        searched = parse_expr(
            "CASE WHEN x > 0 THEN 'pos' WHEN x < 0 THEN 'neg' ELSE 'zero' END"
        )
        assert searched == CaseWhen(
            whens=(
                (
                    BinaryOp(">", ColumnRef("x"), Literal(0, DataType.INT64)),
                    Literal("pos", DataType.STRING),
                ),
                (
                    BinaryOp("<", ColumnRef("x"), Literal(0, DataType.INT64)),
                    Literal("neg", DataType.STRING),
                ),
            ),
            else_expr=Literal("zero", DataType.STRING),
        )

        no_else = parse_expr("CASE WHEN flag THEN 1 END")
        assert no_else == CaseWhen(
            whens=((ColumnRef("flag"), Literal(1, DataType.INT64)),),
            else_expr=None,
        )

        # Simple CASE normalized to searched CASE
        simple = parse_expr("CASE status WHEN 'open' THEN 1 WHEN 'closed' THEN 0 ELSE -1 END")
        assert simple == CaseWhen(
            whens=(
                (
                    BinaryOp("=", ColumnRef("status"), Literal("open", DataType.STRING)),
                    Literal(1, DataType.INT64),
                ),
                (
                    BinaryOp("=", ColumnRef("status"), Literal("closed", DataType.STRING)),
                    Literal(0, DataType.INT64),
                ),
            ),
            else_expr=UnaryOp("-", Literal(1, DataType.INT64)),
        )

        # Nested CASE and prefix NOT on predicates
        nested = parse_expr(
            "CASE WHEN NOT x IN (1, 2) THEN CASE WHEN y IS NULL THEN 0 ELSE 1 END END"
        )
        assert nested == CaseWhen(
            whens=(
                (
                    UnaryOp(
                        "NOT",
                        InList(
                            ColumnRef("x"),
                            (Literal(1, DataType.INT64), Literal(2, DataType.INT64)),
                            negated=False,
                        ),
                    ),
                    CaseWhen(
                        whens=((IsNull(ColumnRef("y"), negated=False), Literal(0, DataType.INT64)),),
                        else_expr=Literal(1, DataType.INT64),
                    ),
                ),
            ),
            else_expr=None,
        )

    @pytest.mark.parametrize(
        "type_name,expected_dtype",
        [
            ("INT", DataType.INT64),
            ("INTEGER", DataType.INT64),
            ("BIGINT", DataType.INT64),
            ("int64", DataType.INT64),
            ("DOUBLE", DataType.FLOAT64),
            ("FLOAT", DataType.FLOAT64),
            ("float64", DataType.FLOAT64),
            ("BOOL", DataType.BOOL),
            ("boolean", DataType.BOOL),
            ("VARCHAR", DataType.STRING),
            ("TEXT", DataType.STRING),
            ("string", DataType.STRING),
            ("VARCHAR(255)", DataType.STRING),
            ("DOUBLE PRECISION", DataType.FLOAT64),
            ("TIMESTAMP", DataType.TIMESTAMP),
        ],
    )
    def test_cast_types(self, type_name: str, expected_dtype: DataType) -> None:
        assert parse_expr(f"CAST(x AS {type_name})") == Cast(ColumnRef("x"), expected_dtype)

    def test_extract(self) -> None:
        assert parse_expr("EXTRACT(year FROM created_at)") == FuncCall(
            "EXTRACT",
            (Literal("YEAR", DataType.STRING), ColumnRef("created_at")),
        )
        assert parse_expr("extract(EPOCH from ts)") == FuncCall(
            "EXTRACT",
            (Literal("EPOCH", DataType.STRING), ColumnRef("ts")),
        )

    def test_aggregates(self) -> None:
        assert parse_expr("COUNT(*)") == AggregateCall("COUNT", (Star(),), distinct=False)
        assert parse_expr("COUNT(DISTINCT user_id)") == AggregateCall(
            "COUNT", (ColumnRef("user_id"),), distinct=True
        )
        assert parse_expr("sum(price * qty)") == AggregateCall(
            "SUM",
            (BinaryOp("*", ColumnRef("price"), ColumnRef("qty")),),
            distinct=False,
        )
        assert parse_expr("AVG(x)") == AggregateCall("AVG", (ColumnRef("x"),))
        assert parse_expr("MIN(x)") == AggregateCall("MIN", (ColumnRef("x"),))
        assert parse_expr("MAX(x)") == AggregateCall("MAX", (ColumnRef("x"),))
        assert parse_expr("STDDEV(x)") == AggregateCall("STDDEV", (ColumnRef("x"),))
        assert parse_expr("stddev_samp(x)") == AggregateCall("STDDEV", (ColumnRef("x"),))

    def test_window_calls(self) -> None:
        assert parse_expr(
            "ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC NULLS LAST)"
        ) == WindowCall(
            func="ROW_NUMBER",
            args=(),
            partition_by=(ColumnRef("dept"),),
            order_by=(OrderByItem(ColumnRef("salary"), ascending=False, nulls_first=False),),
        )
        assert parse_expr("RANK() OVER (ORDER BY score ASC NULLS FIRST)") == WindowCall(
            func="RANK",
            args=(),
            partition_by=(),
            order_by=(OrderByItem(ColumnRef("score"), ascending=True, nulls_first=True),),
        )
        assert parse_expr("DENSE_RANK() OVER (PARTITION BY a, b ORDER BY c)") == WindowCall(
            func="DENSE_RANK",
            args=(),
            partition_by=(ColumnRef("a"), ColumnRef("b")),
            order_by=(OrderByItem(ColumnRef("c"), ascending=True, nulls_first=None),),
        )
        # Aggregate function followed by OVER produces WindowCall
        assert parse_expr("SUM(amount) OVER (PARTITION BY region)") == WindowCall(
            func="SUM",
            args=(ColumnRef("amount"),),
            partition_by=(ColumnRef("region"),),
            order_by=(),
        )
        assert parse_expr("COUNT(*) OVER ()") == WindowCall(
            func="COUNT",
            args=(Star(),),
            partition_by=(),
            order_by=(),
        )
        for fn in ("AVG", "MIN", "MAX"):
            assert parse_expr(f"{fn}(v) OVER (ORDER BY id)") == WindowCall(
                func=fn,
                args=(ColumnRef("v"),),
                partition_by=(),
                order_by=(OrderByItem(ColumnRef("id"), ascending=True, nulls_first=None),),
            )

    def test_scalar_functions(self) -> None:
        assert parse_expr("coalesce(a, b, 0)") == FuncCall(
            "COALESCE",
            (ColumnRef("a"), ColumnRef("b"), Literal(0, DataType.INT64)),
        )
        assert parse_expr("UPPER(SUBSTR(name, 1, 3))") == FuncCall(
            "UPPER",
            (
                FuncCall(
                    "SUBSTR",
                    (
                        ColumnRef("name"),
                        Literal(1, DataType.INT64),
                        Literal(3, DataType.INT64),
                    ),
                ),
            ),
        )
        assert parse_expr("LEFT(code, 2)") == FuncCall(
            "LEFT", (ColumnRef("code"), Literal(2, DataType.INT64))
        )
        assert parse_expr("RIGHT(code, 2)") == FuncCall(
            "RIGHT", (ColumnRef("code"), Literal(2, DataType.INT64))
        )
        assert parse_expr("ROUND(ABS(x), 2)") == FuncCall(
            "ROUND",
            (FuncCall("ABS", (ColumnRef("x"),)), Literal(2, DataType.INT64)),
        )
        assert parse_expr("salary - AVG(salary) OVER (PARTITION BY dept)") == BinaryOp(
            "-",
            ColumnRef("salary"),
            WindowCall(
                func="AVG",
                args=(ColumnRef("salary"),),
                partition_by=(ColumnRef("dept"),),
                order_by=(),
            ),
        )


# ======================================================================
# Statement parser tests
# ======================================================================


class TestSelectStatements:
    def test_select_without_from(self) -> None:
        stmt = parse_sql("SELECT 1 + 2 AS three;")
        assert stmt == SelectStmt(
            items=(
                SelectItem(
                    BinaryOp("+", Literal(1, DataType.INT64), Literal(2, DataType.INT64)),
                    alias="three",
                ),
            )
        )

    def test_select_distinct_stars_and_aliases(self) -> None:
        stmt = parse_sql("SELECT DISTINCT *, t.*, a AS col_a, b col_b FROM my_table t")
        assert stmt == SelectStmt(
            distinct=True,
            items=(
                SelectItem(Star(), None),
                SelectItem(Star("t"), None),
                SelectItem(ColumnRef("a"), "col_a"),
                SelectItem(ColumnRef("b"), "col_b"),
            ),
            from_table=TableRef("my_table", alias="t"),
        )

    def test_subquery_in_from(self) -> None:
        stmt = parse_sql(
            "SELECT s.x FROM (SELECT a AS x FROM t WHERE a > 0) AS s"
        )
        assert isinstance(stmt, SelectStmt)
        assert stmt.from_table == SubqueryRef(
            query=SelectStmt(
                items=(SelectItem(ColumnRef("a"), "x"),),
                from_table=TableRef("t"),
                where=BinaryOp(">", ColumnRef("a"), Literal(0, DataType.INT64)),
            ),
            alias="s",
        )

        # Bare alias without AS
        stmt2 = parse_sql("SELECT s.x FROM (SELECT 1 x) s")
        assert isinstance(stmt2, SelectStmt)
        assert isinstance(stmt2.from_table, SubqueryRef)
        assert stmt2.from_table.alias == "s"

    @pytest.mark.parametrize(
        "join_sql,expected_type,has_on",
        [
            ("JOIN b ON a.id = b.id", "INNER", True),
            ("INNER JOIN b ON a.id = b.id", "INNER", True),
            ("LEFT JOIN b ON a.id = b.id", "LEFT", True),
            ("LEFT OUTER JOIN b ON a.id = b.id", "LEFT", True),
            ("RIGHT JOIN b ON a.id = b.id", "RIGHT", True),
            ("RIGHT OUTER JOIN b ON a.id = b.id", "RIGHT", True),
            ("FULL JOIN b ON a.id = b.id", "FULL", True),
            ("FULL OUTER JOIN b ON a.id = b.id", "FULL", True),
            ("LEFT SEMI JOIN b ON a.id = b.id", "SEMI", True),
            ("SEMI JOIN b ON a.id = b.id", "SEMI", True),
            ("LEFT ANTI JOIN b ON a.id = b.id", "ANTI", True),
            ("ANTI JOIN b ON a.id = b.id", "ANTI", True),
            ("CROSS JOIN b", "CROSS", False),
        ],
    )
    def test_all_join_types(
        self, join_sql: str, expected_type: str, has_on: bool
    ) -> None:
        stmt = parse_sql(f"SELECT * FROM a {join_sql}")
        assert isinstance(stmt, SelectStmt)
        assert len(stmt.joins) == 1
        j = stmt.joins[0]
        assert j.join_type == expected_type
        assert j.right == TableRef("b")
        if has_on:
            assert j.on == BinaryOp(
                "=", ColumnRef("id", "a"), ColumnRef("id", "b")
            )
        else:
            assert j.on is None

    def test_chained_joins_and_comma_join(self) -> None:
        stmt = parse_sql(
            "SELECT * FROM a, b LEFT JOIN (SELECT id FROM c) sub ON b.id = sub.id"
        )
        assert isinstance(stmt, SelectStmt)
        assert stmt.from_table == TableRef("a")
        assert len(stmt.joins) == 2
        assert stmt.joins[0] == JoinClause("CROSS", TableRef("b"), None)
        assert stmt.joins[1].join_type == "LEFT"
        assert isinstance(stmt.joins[1].right, SubqueryRef)
        assert stmt.joins[1].right.alias == "sub"

    def test_group_having_order_limit_offset(self) -> None:
        sql = """
        SELECT region, COUNT(*) AS cnt, SUM(amount) total
        FROM orders
        WHERE status = 'paid'
        GROUP BY region
        HAVING COUNT(*) >= 5
        ORDER BY total DESC NULLS LAST, region ASC NULLS FIRST
        LIMIT 10 OFFSET 20
        """
        stmt = parse_sql(sql)
        assert stmt == SelectStmt(
            items=(
                SelectItem(ColumnRef("region"), None),
                SelectItem(AggregateCall("COUNT", (Star(),)), "cnt"),
                SelectItem(AggregateCall("SUM", (ColumnRef("amount"),)), "total"),
            ),
            from_table=TableRef("orders"),
            where=BinaryOp("=", ColumnRef("status"), Literal("paid", DataType.STRING)),
            group_by=(ColumnRef("region"),),
            having=BinaryOp(
                ">=",
                AggregateCall("COUNT", (Star(),)),
                Literal(5, DataType.INT64),
            ),
            order_by=(
                OrderByItem(ColumnRef("total"), ascending=False, nulls_first=False),
                OrderByItem(ColumnRef("region"), ascending=True, nulls_first=True),
            ),
            limit=10,
            offset=20,
        )

    def test_offset_before_limit_and_zero_limit(self) -> None:
        stmt = parse_sql("SELECT x FROM t OFFSET 5 LIMIT 0")
        assert isinstance(stmt, SelectStmt)
        assert stmt.limit == 0
        assert stmt.offset == 5

    def test_ctes_and_explain(self) -> None:
        sql = """
        EXPLAIN ANALYZE
        WITH
            active AS (SELECT id, dept, salary FROM emp WHERE active = TRUE),
            ranked AS (
                SELECT id, dept, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC) AS rn
                FROM active
            )
        SELECT id, dept FROM ranked WHERE rn = 1
        """
        stmt = parse_sql(sql)
        assert isinstance(stmt, ExplainStmt)
        assert stmt.analyze is True
        q = stmt.query
        assert len(q.ctes) == 2
        assert q.ctes[0] == CTE(
            name="active",
            query=SelectStmt(
                items=(
                    SelectItem(ColumnRef("id")),
                    SelectItem(ColumnRef("dept")),
                    SelectItem(ColumnRef("salary")),
                ),
                from_table=TableRef("emp"),
                where=BinaryOp("=", ColumnRef("active"), Literal(True, DataType.BOOL)),
            ),
        )
        assert q.ctes[1].name == "ranked"
        assert isinstance(q.ctes[1].query.items[2].expr, WindowCall)
        assert q.from_table == TableRef("ranked")

    def test_explain_without_analyze(self) -> None:
        stmt = parse_sql("EXPLAIN SELECT * FROM t")
        assert isinstance(stmt, ExplainStmt)
        assert stmt.analyze is False
        assert stmt.query == SelectStmt(
            items=(SelectItem(Star()),),
            from_table=TableRef("t"),
        )


# ======================================================================
# Error cases
# ======================================================================


class TestParserErrors:
    @pytest.mark.parametrize(
        "bad_sql",
        [
            "",
            "   -- only a comment\n /* and block */ ",
            "FROM t",
            "SELECT FROM t",
            "SELECT a, FROM t",
            "SELECT * FROM",
            "SELECT * FROM (SELECT 1)",
            "SELECT * FROM a JOIN b",
            "SELECT * FROM a LEFT JOIN b",
            "SELECT * FROM a CROSS JOIN b ON a.id = b.id",
            "SELECT * FROM t WHERE x IN ()",
            "SELECT * FROM t WHERE x IS 1",
            "SELECT * FROM t WHERE x BETWEEN 1",
            "SELECT CASE END FROM t",
            "SELECT CASE WHEN a = 1 THEN 2 FROM t",
            "SELECT CAST(x AS UNKNOWN_TYPE) FROM t",
            "SELECT EXTRACT(YEAR x) FROM t",
            "SELECT ROW_NUMBER() FROM t",
            "SELECT ROW_NUMBER(x) OVER () FROM t",
            "SELECT SUM() OVER () FROM t",
            "SELECT COUNT(DISTINCT x) OVER () FROM t",
            "SELECT ABS(x) OVER () FROM t",
            "SELECT SUM(*) FROM t",
            "SELECT SUM() FROM t",
            "SELECT ABS(DISTINCT x) FROM t",
            "SELECT * FROM t GROUP x",
            "SELECT * FROM t ORDER x",
            "SELECT * FROM t ORDER BY x NULLS MIDDLE",
            "SELECT * FROM t LIMIT -5",
            "SELECT * FROM t LIMIT 1.5",
            "SELECT * FROM t LIMIT 1 LIMIT 2",
            "SELECT * FROM t OFFSET 1 OFFSET 2",
            "SELECT * FROM t; SELECT 1",
            "WITH a AS () SELECT * FROM a",
        ],
    )
    def test_invalid_sql_raises_parse_error_with_location(self, bad_sql: str) -> None:
        with pytest.raises(ParseError, match=r"line \d+, col \d+"):
            parse_sql(bad_sql)

    @pytest.mark.parametrize(
        "bad_expr",
        [
            "",
            "1 +",
            "(1 + 2",
            "1 2",
            "x IN ()",
            "CAST(1 AS )",
        ],
    )
    def test_invalid_expr_raises_parse_error(self, bad_expr: str) -> None:
        with pytest.raises(ParseError, match=r"line \d+, col \d+"):
            parse_expr(bad_expr)
