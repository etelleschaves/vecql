"""Recursive-descent and precedence-climbing SQL lexer and parser for vecql."""

from __future__ import annotations

from dataclasses import dataclass

from vecql.ast import (
    CTE,
    AggregateCall,
    Between,
    BinaryOp,
    CaseWhen,
    Cast,
    ColumnRef,
    ExplainStmt,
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
from vecql.types import DataType, ParseError

__all__ = [
    "Token",
    "tokenize",
    "parse_sql",
    "parse_expr",
]

# Keywords recognized by the lexer as KEYWORD tokens (stored upper-cased).
KEYWORDS: frozenset[str] = frozenset(
    {
        "SELECT",
        "DISTINCT",
        "FROM",
        "WHERE",
        "GROUP",
        "BY",
        "HAVING",
        "ORDER",
        "ASC",
        "DESC",
        "NULLS",
        "FIRST",
        "LAST",
        "LIMIT",
        "OFFSET",
        "AS",
        "WITH",
        "EXPLAIN",
        "ANALYZE",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "FULL",
        "OUTER",
        "CROSS",
        "SEMI",
        "ANTI",
        "ON",
        "AND",
        "OR",
        "NOT",
        "IS",
        "NULL",
        "TRUE",
        "FALSE",
        "IN",
        "BETWEEN",
        "LIKE",
        "ILIKE",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "CAST",
        "EXTRACT",
        "OVER",
        "PARTITION",
        "UNION",
        "INTERSECT",
        "EXCEPT",
    }
)

# Keywords that cannot be used as bare (unquoted) aliases or unquoted column/table names.
RESERVED_KEYWORDS: frozenset[str] = frozenset(
    {
        "SELECT",
        "DISTINCT",
        "FROM",
        "WHERE",
        "GROUP",
        "BY",
        "HAVING",
        "ORDER",
        "ASC",
        "DESC",
        "LIMIT",
        "OFFSET",
        "AS",
        "WITH",
        "EXPLAIN",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "FULL",
        "OUTER",
        "CROSS",
        "SEMI",
        "ANTI",
        "ON",
        "AND",
        "OR",
        "NOT",
        "IS",
        "NULL",
        "TRUE",
        "FALSE",
        "IN",
        "BETWEEN",
        "LIKE",
        "ILIKE",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "CAST",
        "OVER",
        "PARTITION",
        "UNION",
        "INTERSECT",
        "EXCEPT",
    }
)

AGGREGATE_FUNCS: dict[str, str] = {
    "COUNT": "COUNT",
    "SUM": "SUM",
    "AVG": "AVG",
    "MIN": "MIN",
    "MAX": "MAX",
    "STDDEV": "STDDEV",
    "STDDEV_SAMP": "STDDEV",
}

WINDOW_ONLY_FUNCS: frozenset[str] = frozenset({"ROW_NUMBER", "RANK", "DENSE_RANK"})

WINDOW_FUNCS: frozenset[str] = frozenset(
    {"ROW_NUMBER", "RANK", "DENSE_RANK", "SUM", "AVG", "MIN", "MAX", "COUNT"}
)

CAST_TYPE_MAP: dict[str, DataType] = {
    "INT": DataType.INT64,
    "INTEGER": DataType.INT64,
    "BIGINT": DataType.INT64,
    "INT64": DataType.INT64,
    "DOUBLE": DataType.FLOAT64,
    "FLOAT": DataType.FLOAT64,
    "FLOAT64": DataType.FLOAT64,
    "BOOL": DataType.BOOL,
    "BOOLEAN": DataType.BOOL,
    "VARCHAR": DataType.STRING,
    "TEXT": DataType.STRING,
    "STRING": DataType.STRING,
    "TIMESTAMP": DataType.TIMESTAMP,
}

TWO_CHAR_OPS: frozenset[str] = frozenset({"!=", "<>", "<=", ">=", "||"})
ONE_CHAR_OPS: frozenset[str] = frozenset({"=", "<", ">", "+", "-", "*", "/", "%"})
PUNCT_CHARS: frozenset[str] = frozenset({"(", ")", ",", ".", ";"})


@dataclass(frozen=True)
class Token:
    """Single lexical token with 1-based source location."""

    kind: str  # "KEYWORD", "IDENT", "INT", "FLOAT", "STRING", "OP", "PUNCT", "EOF"
    value: str
    line: int
    col: int


def tokenize(sql: str) -> list[Token]:
    """Tokenize a SQL string into a list of `Token` objects.

    Raises `ParseError` with line and column information on lexical errors.
    """
    tokens: list[Token] = []
    n = len(sql)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = sql[i]

        # Whitespace
        if ch in (" ", "\t", "\r", "\n"):
            if ch == "\n":
                line += 1
                col = 1
            elif ch == "\r":
                if i + 1 < n and sql[i + 1] == "\n":
                    i += 1
                line += 1
                col = 1
            else:
                col += 1
            i += 1
            continue

        # Single-line comment: -- ...
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            col += 2
            while i < n and sql[i] not in ("\n", "\r"):
                i += 1
                col += 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            start_line, start_col = line, col
            i += 2
            col += 2
            closed = False
            while i < n:
                if sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    i += 2
                    col += 2
                    closed = True
                    break
                if sql[i] == "\n":
                    line += 1
                    col = 1
                    i += 1
                elif sql[i] == "\r":
                    if i + 1 < n and sql[i + 1] == "\n":
                        i += 1
                    line += 1
                    col = 1
                    i += 1
                else:
                    i += 1
                    col += 1
            if not closed:
                raise ParseError(
                    f"Unterminated block comment at line {start_line}, col {start_col}"
                )
            continue

        # Single-quoted string literal with '' escaping
        if ch == "'":
            start_line, start_col = line, col
            i += 1
            col += 1
            chars: list[str] = []
            closed = False
            while i < n:
                c = sql[i]
                if c == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        chars.append("'")
                        i += 2
                        col += 2
                    else:
                        i += 1
                        col += 1
                        closed = True
                        break
                elif c == "\n":
                    chars.append(c)
                    line += 1
                    col = 1
                    i += 1
                elif c == "\r":
                    if i + 1 < n and sql[i + 1] == "\n":
                        chars.append("\r\n")
                        i += 2
                    else:
                        chars.append(c)
                        i += 1
                    line += 1
                    col = 1
                else:
                    chars.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise ParseError(
                    f"Unterminated string literal at line {start_line}, col {start_col}"
                )
            tokens.append(Token("STRING", "".join(chars), start_line, start_col))
            continue

        # Double-quoted identifier with "" escaping
        if ch == '"':
            start_line, start_col = line, col
            i += 1
            col += 1
            chars = []
            closed = False
            while i < n:
                c = sql[i]
                if c == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        chars.append('"')
                        i += 2
                        col += 2
                    else:
                        i += 1
                        col += 1
                        closed = True
                        break
                elif c in ("\n", "\r"):
                    raise ParseError(
                        f"Unterminated quoted identifier at line {start_line}, col {start_col}"
                    )
                else:
                    chars.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise ParseError(
                    f"Unterminated quoted identifier at line {start_line}, col {start_col}"
                )
            ident = "".join(chars)
            if not ident:
                raise ParseError(
                    f"Empty quoted identifier at line {start_line}, col {start_col}"
                )
            tokens.append(Token("IDENT", ident, start_line, start_col))
            continue

        # Numeric literal: integer or float (including leading dot .5 and scientific notation 1e-3)
        if ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            start = i
            start_line, start_col = line, col
            is_float = False

            while i < n and sql[i].isdigit():
                i += 1
                col += 1

            if i < n and sql[i] == ".":
                is_float = True
                i += 1
                col += 1
                while i < n and sql[i].isdigit():
                    i += 1
                    col += 1

            if i < n and sql[i] in ("e", "E"):
                is_float = True
                i += 1
                col += 1
                if i < n and sql[i] in ("+", "-"):
                    i += 1
                    col += 1
                exp_start = i
                while i < n and sql[i].isdigit():
                    i += 1
                    col += 1
                if i == exp_start:
                    raise ParseError(
                        f"Invalid scientific notation in number literal at line {start_line}, col {start_col}"
                    )

            # Reject trailing dot (e.g. 1.2.3) or immediately attached identifier chars (e.g. 123abc)
            if i < n and (sql[i].isalpha() or sql[i] == "_" or sql[i] == "."):
                raise ParseError(
                    f"Invalid numeric literal at line {start_line}, col {start_col}"
                )

            lexeme = sql[start:i]
            tokens.append(Token("FLOAT" if is_float else "INT", lexeme, start_line, start_col))
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start = i
            start_line, start_col = line, col
            i += 1
            col += 1
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
                col += 1
            word = sql[start:i]
            upper = word.upper()
            if upper in KEYWORDS:
                tokens.append(Token("KEYWORD", upper, start_line, start_col))
            else:
                tokens.append(Token("IDENT", word, start_line, start_col))
            continue

        # Two-character operators
        if i + 1 < n and sql[i : i + 2] in TWO_CHAR_OPS:
            tokens.append(Token("OP", sql[i : i + 2], line, col))
            i += 2
            col += 2
            continue

        # One-character operators
        if ch in ONE_CHAR_OPS:
            tokens.append(Token("OP", ch, line, col))
            i += 1
            col += 1
            continue

        # Punctuation
        if ch in PUNCT_CHARS:
            tokens.append(Token("PUNCT", ch, line, col))
            i += 1
            col += 1
            continue

        raise ParseError(f"Unexpected character {ch!r} at line {line}, col {col}")

    return tokens


class _Parser:
    """Recursive-descent + precedence-climbing SQL parser."""

    def __init__(self, tokens: list[Token]) -> None:
        if tokens:
            last = tokens[-1]
            eof = Token("EOF", "", last.line, last.col + max(len(last.value), 1))
        else:
            eof = Token("EOF", "", 1, 1)
        self._tokens = [*tokens, eof]
        self._pos = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _error(self, message: str, tok: Token | None = None) -> ParseError:
        t = tok or self._peek()
        return ParseError(f"{message} at line {t.line}, col {t.col}")

    def _is_kw(self, kw: str, offset: int = 0) -> bool:
        t = self._peek(offset)
        return t.kind == "KEYWORD" and t.value == kw

    def _match_kw(self, kw: str) -> bool:
        if self._is_kw(kw):
            self._advance()
            return True
        return False

    def _expect_kw(self, kw: str) -> Token:
        t = self._peek()
        if t.kind == "KEYWORD" and t.value == kw:
            return self._advance()
        raise self._error(f"Expected keyword {kw}, got {t.value or t.kind!r}", t)

    def _is_punct(self, ch: str, offset: int = 0) -> bool:
        t = self._peek(offset)
        return t.kind == "PUNCT" and t.value == ch

    def _match_punct(self, ch: str) -> bool:
        if self._is_punct(ch):
            self._advance()
            return True
        return False

    def _expect_punct(self, ch: str) -> Token:
        t = self._peek()
        if t.kind == "PUNCT" and t.value == ch:
            return self._advance()
        raise self._error(f"Expected {ch!r}, got {t.value or t.kind!r}", t)

    def _is_op(self, op: str, offset: int = 0) -> bool:
        t = self._peek(offset)
        return t.kind == "OP" and t.value == op

    def _can_be_ident(self, tok: Token) -> bool:
        if tok.kind == "IDENT":
            return True
        if tok.kind == "KEYWORD" and tok.value not in RESERVED_KEYWORDS:
            return True
        return False

    def _expect_ident(self, context: str = "identifier") -> str:
        t = self._peek()
        if self._can_be_ident(t):
            self._advance()
            return t.value
        raise self._error(f"Expected {context}, got {t.value or t.kind!r}", t)

    # ------------------------------------------------------------------
    # Top-level statements
    # ------------------------------------------------------------------

    def parse_statement(self) -> SelectStmt | ExplainStmt:
        if self._peek().kind == "EOF":
            raise self._error("Empty SQL input")

        if self._match_kw("EXPLAIN"):
            analyze = self._match_kw("ANALYZE")
            stmt: SelectStmt | ExplainStmt = ExplainStmt(
                query=self._parse_select_stmt(),
                analyze=analyze,
            )
        else:
            stmt = self._parse_select_stmt()

        self._match_punct(";")
        if self._peek().kind != "EOF":
            t = self._peek()
            raise self._error(f"Unexpected token {t.value!r}", t)
        return stmt

    def _parse_select_stmt(self) -> SelectStmt:
        ctes: list[CTE] = []
        if self._match_kw("WITH"):
            while True:
                cte_name = self._expect_ident("CTE name")
                self._expect_kw("AS")
                self._expect_punct("(")
                cte_query = self._parse_select_stmt()
                self._expect_punct(")")
                ctes.append(CTE(name=cte_name, query=cte_query))
                if not self._match_punct(","):
                    break

        self._expect_kw("SELECT")
        distinct = self._match_kw("DISTINCT")

        items: list[SelectItem] = []
        while True:
            items.append(self._parse_select_item())
            if not self._match_punct(","):
                break

        from_table: TableExpr | None = None
        joins: list[JoinClause] = []
        if self._match_kw("FROM"):
            from_table = self._parse_table_expr()
            while True:
                if self._match_punct(","):
                    right = self._parse_table_expr()
                    joins.append(JoinClause(join_type="CROSS", right=right, on=None))
                elif self._is_join_start():
                    joins.append(self._parse_join_clause())
                else:
                    break

        where: Expr | None = None
        if self._match_kw("WHERE"):
            where = self.parse_expr()

        group_by: list[Expr] = []
        if self._match_kw("GROUP"):
            self._expect_kw("BY")
            while True:
                group_by.append(self.parse_expr())
                if not self._match_punct(","):
                    break

        having: Expr | None = None
        if self._match_kw("HAVING"):
            having = self.parse_expr()

        order_by: list[OrderByItem] = []
        if self._match_kw("ORDER"):
            self._expect_kw("BY")
            order_by = self._parse_order_by_list()

        limit: int | None = None
        offset = 0
        seen_limit = False
        seen_offset = False
        while True:
            if self._is_kw("LIMIT"):
                if seen_limit:
                    raise self._error("Duplicate LIMIT clause")
                self._advance()
                limit = self._parse_non_negative_int("LIMIT")
                seen_limit = True
            elif self._is_kw("OFFSET"):
                if seen_offset:
                    raise self._error("Duplicate OFFSET clause")
                self._advance()
                offset = self._parse_non_negative_int("OFFSET")
                seen_offset = True
            else:
                break

        return SelectStmt(
            items=tuple(items),
            from_table=from_table,
            joins=tuple(joins),
            where=where,
            group_by=tuple(group_by),
            having=having,
            order_by=tuple(order_by),
            limit=limit,
            offset=offset,
            distinct=distinct,
            ctes=tuple(ctes),
        )

    def _parse_non_negative_int(self, clause: str) -> int:
        t = self._peek()
        if t.kind != "INT":
            raise self._error(f"{clause} expects a non-negative integer, got {t.value or t.kind!r}", t)
        self._advance()
        return int(t.value)

    def _parse_select_item(self) -> SelectItem:
        # Unqualified *
        if self._is_op("*"):
            self._advance()
            return SelectItem(expr=Star(), alias=None)

        # Qualified table.*
        if (
            self._can_be_ident(self._peek(0))
            and self._is_punct(".", 1)
            and self._is_op("*", 2)
        ):
            table = self._advance().value
            self._advance()  # .
            self._advance()  # *
            return SelectItem(expr=Star(table=table), alias=None)

        expr = self.parse_expr()
        alias: str | None = None
        if self._match_kw("AS"):
            alias = self._expect_ident("column alias")
        elif self._can_be_ident(self._peek()):
            alias = self._advance().value

        return SelectItem(expr=expr, alias=alias)

    # ------------------------------------------------------------------
    # FROM / JOIN
    # ------------------------------------------------------------------

    def _parse_table_expr(self) -> TableExpr:
        if self._match_punct("("):
            sub_query = self._parse_select_stmt()
            self._expect_punct(")")
            self._match_kw("AS")
            alias = self._expect_ident("subquery alias")
            return SubqueryRef(query=sub_query, alias=alias)

        name = self._expect_ident("table name")
        alias_opt: str | None = None
        if self._match_kw("AS"):
            alias_opt = self._expect_ident("table alias")
        elif self._can_be_ident(self._peek()):
            alias_opt = self._advance().value
        return TableRef(name=name, alias=alias_opt)

    def _is_join_start(self) -> bool:
        t = self._peek()
        return t.kind == "KEYWORD" and t.value in (
            "JOIN",
            "INNER",
            "LEFT",
            "RIGHT",
            "FULL",
            "CROSS",
            "SEMI",
            "ANTI",
        )

    def _parse_join_clause(self) -> JoinClause:
        join_type: str
        if self._match_kw("JOIN"):
            join_type = "INNER"
        elif self._match_kw("INNER"):
            self._expect_kw("JOIN")
            join_type = "INNER"
        elif self._match_kw("LEFT"):
            if self._match_kw("SEMI"):
                self._expect_kw("JOIN")
                join_type = "SEMI"
            elif self._match_kw("ANTI"):
                self._expect_kw("JOIN")
                join_type = "ANTI"
            else:
                self._match_kw("OUTER")
                self._expect_kw("JOIN")
                join_type = "LEFT"
        elif self._match_kw("RIGHT"):
            self._match_kw("OUTER")
            self._expect_kw("JOIN")
            join_type = "RIGHT"
        elif self._match_kw("FULL"):
            self._match_kw("OUTER")
            self._expect_kw("JOIN")
            join_type = "FULL"
        elif self._match_kw("SEMI"):
            self._expect_kw("JOIN")
            join_type = "SEMI"
        elif self._match_kw("ANTI"):
            self._expect_kw("JOIN")
            join_type = "ANTI"
        elif self._match_kw("CROSS"):
            self._expect_kw("JOIN")
            join_type = "CROSS"
        else:
            raise self._error("Expected JOIN clause")

        right = self._parse_table_expr()

        on_expr: Expr | None = None
        if self._match_kw("ON"):
            if join_type == "CROSS":
                raise self._error("CROSS JOIN cannot have an ON clause")
            on_expr = self.parse_expr()
        elif join_type != "CROSS":
            raise self._error(f"{join_type} JOIN requires an ON clause")

        return JoinClause(join_type=join_type, right=right, on=on_expr)

    # ------------------------------------------------------------------
    # ORDER BY
    # ------------------------------------------------------------------

    def _parse_order_by_list(self) -> list[OrderByItem]:
        items: list[OrderByItem] = []
        while True:
            expr = self.parse_expr()
            ascending = True
            if self._match_kw("ASC"):
                ascending = True
            elif self._match_kw("DESC"):
                ascending = False

            nulls_first: bool | None = None
            if self._match_kw("NULLS"):
                if self._match_kw("FIRST"):
                    nulls_first = True
                elif self._match_kw("LAST"):
                    nulls_first = False
                else:
                    raise self._error("Expected FIRST or LAST after NULLS")

            items.append(OrderByItem(expr=expr, ascending=ascending, nulls_first=nulls_first))
            if not self._match_punct(","):
                break
        return items

    # ------------------------------------------------------------------
    # Expressions (precedence climbing / stratified descent)
    # ------------------------------------------------------------------

    def parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self._match_kw("OR"):
            right = self._parse_and()
            left = BinaryOp(op="OR", left=left, right=right)
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_not()
        while self._match_kw("AND"):
            right = self._parse_not()
            left = BinaryOp(op="AND", left=left, right=right)
        return left

    def _parse_not(self) -> Expr:
        if self._match_kw("NOT"):
            return UnaryOp(op="NOT", operand=self._parse_not())
        return self._parse_comparison()

    def _parse_comparison(self) -> Expr:
        expr = self._parse_additive()

        while True:
            # IS [NOT] NULL
            if self._match_kw("IS"):
                negated = self._match_kw("NOT")
                self._expect_kw("NULL")
                expr = IsNull(expr=expr, negated=negated)
                continue

            # NOT IN / NOT BETWEEN / NOT LIKE / NOT ILIKE
            if self._is_kw("NOT") and (
                self._is_kw("IN", 1)
                or self._is_kw("BETWEEN", 1)
                or self._is_kw("LIKE", 1)
                or self._is_kw("ILIKE", 1)
            ):
                self._advance()  # NOT
                expr = self._parse_predicate_suffix(expr, negated=True)
                continue

            # IN / BETWEEN / LIKE / ILIKE
            if (
                self._is_kw("IN")
                or self._is_kw("BETWEEN")
                or self._is_kw("LIKE")
                or self._is_kw("ILIKE")
            ):
                expr = self._parse_predicate_suffix(expr, negated=False)
                continue

            # Comparison operators: =, !=, <>, <, <=, >, >=
            t = self._peek()
            if t.kind == "OP" and t.value in ("=", "!=", "<>", "<", "<=", ">", ">="):
                self._advance()
                op = "!=" if t.value == "<>" else t.value
                right = self._parse_additive()
                expr = BinaryOp(op=op, left=expr, right=right)
                continue

            break

        return expr

    def _parse_predicate_suffix(self, expr: Expr, *, negated: bool) -> Expr:
        if self._match_kw("IN"):
            self._expect_punct("(")
            if self._is_punct(")"):
                raise self._error("IN list cannot be empty")
            values: list[Expr] = []
            while True:
                values.append(self.parse_expr())
                if not self._match_punct(","):
                    break
            self._expect_punct(")")
            return InList(expr=expr, values=tuple(values), negated=negated)

        if self._match_kw("BETWEEN"):
            low = self._parse_additive()
            self._expect_kw("AND")
            high = self._parse_additive()
            return Between(expr=expr, low=low, high=high, negated=negated)

        if self._match_kw("LIKE"):
            pattern = self._parse_additive()
            return Like(expr=expr, pattern=pattern, case_insensitive=False, negated=negated)

        if self._match_kw("ILIKE"):
            pattern = self._parse_additive()
            return Like(expr=expr, pattern=pattern, case_insensitive=True, negated=negated)

        raise self._error("Expected predicate operator")

    def _parse_additive(self) -> Expr:
        left = self._parse_multiplicative()
        while True:
            t = self._peek()
            if t.kind == "OP" and t.value in ("+", "-", "||"):
                self._advance()
                right = self._parse_multiplicative()
                left = BinaryOp(op=t.value, left=left, right=right)
            else:
                break
        return left

    def _parse_multiplicative(self) -> Expr:
        left = self._parse_unary()
        while True:
            t = self._peek()
            if t.kind == "OP" and t.value in ("*", "/", "%"):
                self._advance()
                right = self._parse_unary()
                left = BinaryOp(op=t.value, left=left, right=right)
            else:
                break
        return left

    def _parse_unary(self) -> Expr:
        t = self._peek()
        if t.kind == "OP" and t.value in ("-", "+"):
            self._advance()
            return UnaryOp(op=t.value, operand=self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        t = self._peek()

        # Numeric literals
        if t.kind == "INT":
            self._advance()
            return Literal(value=int(t.value), dtype=DataType.INT64)
        if t.kind == "FLOAT":
            self._advance()
            return Literal(value=float(t.value), dtype=DataType.FLOAT64)

        # String literal
        if t.kind == "STRING":
            self._advance()
            return Literal(value=t.value, dtype=DataType.STRING)

        # Boolean and NULL literals
        if self._match_kw("TRUE"):
            return Literal(value=True, dtype=DataType.BOOL)
        if self._match_kw("FALSE"):
            return Literal(value=False, dtype=DataType.BOOL)
        if self._match_kw("NULL"):
            return Literal(value=None, dtype=None)

        # Parenthesized expression
        if self._match_punct("("):
            inner = self.parse_expr()
            self._expect_punct(")")
            return inner

        # CASE expression
        if self._match_kw("CASE"):
            return self._parse_case()

        # CAST(expr AS type)
        if self._match_kw("CAST"):
            return self._parse_cast()

        # EXTRACT(part FROM expr)
        if self._is_kw("EXTRACT") and self._is_punct("(", 1):
            return self._parse_extract()

        # Function call (including LEFT(...)/RIGHT(...) string funcs when followed by '(')
        if (
            self._can_be_ident(t)
            or (t.kind == "KEYWORD" and t.value in ("LEFT", "RIGHT"))
        ) and self._is_punct("(", 1):
            return self._parse_call()

        # Column reference: col or table.col
        if self._can_be_ident(t):
            first = self._advance().value
            if self._match_punct("."):
                col_tok = self._peek()
                if col_tok.kind in ("IDENT", "KEYWORD"):
                    self._advance()
                    return ColumnRef(name=col_tok.value, table=first)
                raise self._error(
                    f"Expected column name after '.', got {col_tok.value or col_tok.kind!r}",
                    col_tok,
                )
            return ColumnRef(name=first, table=None)

        raise self._error(f"Unexpected token {t.value or t.kind!r} in expression", t)

    def _parse_case(self) -> CaseWhen:
        operand: Expr | None = None
        if not self._is_kw("WHEN"):
            operand = self.parse_expr()

        whens: list[tuple[Expr, Expr]] = []
        while self._match_kw("WHEN"):
            cond = self.parse_expr()
            if operand is not None:
                cond = BinaryOp(op="=", left=operand, right=cond)
            self._expect_kw("THEN")
            result = self.parse_expr()
            whens.append((cond, result))

        if not whens:
            raise self._error("CASE expression requires at least one WHEN clause")

        else_expr: Expr | None = None
        if self._match_kw("ELSE"):
            else_expr = self.parse_expr()

        self._expect_kw("END")
        return CaseWhen(whens=tuple(whens), else_expr=else_expr)

    def _parse_cast(self) -> Cast:
        self._expect_punct("(")
        expr = self.parse_expr()
        self._expect_kw("AS")
        type_tok = self._peek()
        if type_tok.kind not in ("IDENT", "KEYWORD"):
            raise self._error(
                f"Expected target type in CAST, got {type_tok.value or type_tok.kind!r}",
                type_tok,
            )
        type_name = type_tok.value.upper()
        target = CAST_TYPE_MAP.get(type_name)
        if target is None:
            raise self._error(f"Unsupported CAST target type {type_tok.value!r}", type_tok)
        self._advance()
        if (
            type_name == "DOUBLE"
            and self._peek().kind == "IDENT"
            and self._peek().value.upper() == "PRECISION"
        ):
            self._advance()
        elif type_name == "VARCHAR" and self._match_punct("("):
            self._parse_non_negative_int("VARCHAR length")
            self._expect_punct(")")
        self._expect_punct(")")
        return Cast(expr=expr, target_type=target)

    def _parse_extract(self) -> FuncCall:
        self._advance()  # EXTRACT
        self._expect_punct("(")
        part_tok = self._peek()
        if part_tok.kind not in ("IDENT", "KEYWORD"):
            raise self._error(
                f"Expected date/time part in EXTRACT, got {part_tok.value or part_tok.kind!r}",
                part_tok,
            )
        self._advance()
        self._expect_kw("FROM")
        expr = self.parse_expr()
        self._expect_punct(")")
        return FuncCall(
            name="EXTRACT",
            args=(Literal(value=part_tok.value.upper(), dtype=DataType.STRING), expr),
        )

    def _parse_call(self) -> Expr:
        name_tok = self._advance()
        func_name = name_tok.value.upper()
        self._expect_punct("(")

        distinct = False
        args: list[Expr] = []

        if not self._is_punct(")"):
            if self._is_op("*") and self._is_punct(")", 1):
                if func_name != "COUNT":
                    raise self._error(f"'{func_name}(*)' is not supported", name_tok)
                self._advance()  # *
                args.append(Star())
            else:
                if self._match_kw("DISTINCT"):
                    distinct = True
                while True:
                    args.append(self.parse_expr())
                    if not self._match_punct(","):
                        break

        self._expect_punct(")")

        # Window call: func(...) OVER ([PARTITION BY ...] [ORDER BY ...])
        if self._match_kw("OVER"):
            if func_name not in WINDOW_FUNCS:
                raise self._error(f"Unsupported window function {func_name!r}", name_tok)
            if distinct:
                raise self._error(
                    f"DISTINCT is not supported in window function {func_name!r}",
                    name_tok,
                )
            if func_name in WINDOW_ONLY_FUNCS and args:
                raise self._error(
                    f"Window function {func_name} takes no arguments",
                    name_tok,
                )
            if func_name not in WINDOW_ONLY_FUNCS and not args:
                raise self._error(
                    f"Window function {func_name} requires at least one argument",
                    name_tok,
                )
            self._expect_punct("(")
            partition_by: list[Expr] = []
            order_by: list[OrderByItem] = []

            if self._match_kw("PARTITION"):
                self._expect_kw("BY")
                while True:
                    partition_by.append(self.parse_expr())
                    if not self._match_punct(","):
                        break

            if self._match_kw("ORDER"):
                self._expect_kw("BY")
                order_by = self._parse_order_by_list()

            self._expect_punct(")")
            return WindowCall(
                func=func_name,
                args=tuple(args),
                partition_by=tuple(partition_by),
                order_by=tuple(order_by),
            )

        if func_name in WINDOW_ONLY_FUNCS:
            raise self._error(f"Window function {func_name} requires an OVER clause", name_tok)

        if func_name in AGGREGATE_FUNCS:
            if not args:
                raise self._error(
                    f"Aggregate function {func_name} requires at least one argument",
                    name_tok,
                )
            return AggregateCall(
                name=AGGREGATE_FUNCS[func_name],
                args=tuple(args),
                distinct=distinct,
            )

        if distinct:
            raise self._error(
                f"DISTINCT is only supported in aggregate functions, not {func_name!r}",
                name_tok,
            )
        return FuncCall(name=func_name, args=tuple(args))


def parse_sql(sql: str) -> SelectStmt | ExplainStmt:
    """Parse a SQL SELECT or EXPLAIN statement into an AST node."""
    tokens = tokenize(sql)
    parser = _Parser(tokens)
    return parser.parse_statement()


def parse_expr(sql: str) -> Expr:
    """Parse a standalone SQL expression into an `Expr` AST node."""
    tokens = tokenize(sql)
    parser = _Parser(tokens)
    if parser._peek().kind == "EOF":
        raise ParseError("Empty expression at line 1, col 1")
    expr = parser.parse_expr()
    if parser._peek().kind != "EOF":
        t = parser._peek()
        raise ParseError(f"Unexpected token {t.value!r} at line {t.line}, col {t.col}")
    return expr
