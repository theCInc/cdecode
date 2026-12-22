"""Safe Semantic Invariant DSL lexer, recursive-descent AST parser, and dependency analyzer.

Supports cross-field arithmetic, aggregate functions (`sum`, `count`, `min`, `max`),
logical implication (`=>` / `when ... then ...`), relational comparisons, `approx(a, b, tol)`,
`unique($.items[*].sku)`, membership (`in`), and string/date comparisons — with zero `eval()` or `exec()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cdecode.core.errors import SemanticInvariantError


class Expr:
    """Base immutable semantic invariant AST expression node."""


@dataclass(frozen=True, slots=True)
class LiteralExpr(Expr):
    value: Any


@dataclass(frozen=True, slots=True)
class ListExpr(Expr):
    elements: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class PathExpr(Expr):
    path: str

    @property
    def has_wildcard(self) -> bool:
        return "[*]" in self.path


@dataclass(frozen=True, slots=True)
class UnaryExpr(Expr):
    op: str  # '-' | 'not'
    operand: Expr


@dataclass(frozen=True, slots=True)
class BinaryExpr(Expr):
    op: str  # '+' | '-' | '*' | '/' | '%' | '==' | '!=' | '<' | '<=' | '>' | '>=' | 'in' | 'and' | 'or' | '=>'
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class CallExpr(Expr):
    func: str  # 'sum' | 'count' | 'min' | 'max' | 'abs' | 'round' | 'len' | 'approx' | 'unique'
    args: tuple[Expr, ...]


ALLOWED_FUNCTIONS = frozenset(
    {"sum", "count", "min", "max", "abs", "round", "len", "approx", "unique", "startswith", "endswith"}
)


def extract_referenced_paths(expr: Expr) -> tuple[str, ...]:
    """Return unique JSONPaths referenced by `expr` in deterministic AST traversal order."""
    seen: list[str] = []

    def _visit(node: Expr) -> None:
        if isinstance(node, PathExpr):
            if node.path not in seen:
                seen.append(node.path)
        elif isinstance(node, ListExpr):
            for el in node.elements:
                _visit(el)
        elif isinstance(node, UnaryExpr):
            _visit(node.operand)
        elif isinstance(node, BinaryExpr):
            _visit(node.left)
            _visit(node.right)
        elif isinstance(node, CallExpr):
            for arg in node.args:
                _visit(arg)

    _visit(expr)
    return tuple(seen)


@dataclass(frozen=True, slots=True)
class _DslTok:
    kind: str
    val: Any
    pos: int


class _DslLexer:
    def __init__(self, src: str) -> None:
        self.src = src
        self.n = len(src)
        self.pos = 0

    def tokenize(self) -> list[_DslTok]:
        toks: list[_DslTok] = []
        s = self.src
        n = self.n
        while self.pos < n:
            ch = s[self.pos]
            if ch in " \t\r\n":
                self.pos += 1
                continue

            p = self.pos
            # JSONPath starting with '$'
            if ch == "$":
                self.pos += 1
                while self.pos < n:
                    c2 = s[self.pos]
                    if c2.isalnum() or c2 in "._":
                        self.pos += 1
                    elif c2 == "[":
                        end_b = s.find("]", self.pos)
                        if end_b < 0:
                            raise SemanticInvariantError(f"Unclosed '[' in JSONPath at index {p}")
                        self.pos = end_b + 1
                    else:
                        break
                toks.append(_DslTok("PATH", s[p : self.pos], p))
                continue

            # Two-character operators
            two = s[p : p + 2]
            if two in ("==", "!=", "<=", ">=", "=>", "&&", "||"):
                self.pos += 2
                mapped = "and" if two == "&&" else ("or" if two == "||" else two)
                kind = "LOGIC" if mapped in ("and", "or", "=>") else "CMP"
                toks.append(_DslTok(kind, mapped, p))
                continue

            if ch in ("<", ">"):
                self.pos += 1
                toks.append(_DslTok("CMP", ch, p))
                continue

            if ch in "+-*/%":
                self.pos += 1
                toks.append(_DslTok("ARITH", ch, p))
                continue

            if ch in "()[],":
                self.pos += 1
                toks.append(_DslTok(ch, ch, p))
                continue

            if ch in ('"', "'"):
                quote = ch
                self.pos += 1
                buf: list[str] = []
                closed = False
                while self.pos < n:
                    c2 = s[self.pos]
                    self.pos += 1
                    if c2 == quote:
                        closed = True
                        break
                    if c2 == "\\" and self.pos < n:
                        esc = s[self.pos]
                        self.pos += 1
                        buf.append({"n": "\n", "t": "\t", "r": "\r"}.get(esc, esc))
                    else:
                        buf.append(c2)
                if not closed:
                    raise SemanticInvariantError(f"Unclosed string literal at index {p}")
                toks.append(_DslTok("STR", "".join(buf), p))
                continue

            if ch.isdigit():
                while self.pos < n and (s[self.pos].isdigit() or s[self.pos] in ".eE"):
                    if s[self.pos] in "eE" and self.pos + 1 < n and s[self.pos + 1] in "+-":
                        self.pos += 2
                    else:
                        self.pos += 1
                num_txt = s[p : self.pos]
                try:
                    num_val: int | float = int(num_txt) if ("." not in num_txt and "e" not in num_txt.lower()) else float(num_txt)
                except ValueError as exc:
                    raise SemanticInvariantError(f"Malformed number '{num_txt}' at index {p}") from exc
                toks.append(_DslTok("NUM", num_val, p))
                continue

            if ch.isalpha() or ch == "_":
                while self.pos < n and (s[self.pos].isalnum() or s[self.pos] == "_"):
                    self.pos += 1
                word = s[p : self.pos]
                if word in ("true", "True"):
                    toks.append(_DslTok("BOOL", True, p))
                elif word in ("false", "False"):
                    toks.append(_DslTok("BOOL", False, p))
                elif word in ("null", "None"):
                    toks.append(_DslTok("NULL", None, p))
                elif word in ("and", "or", "not", "in", "when", "then", "implies"):
                    toks.append(_DslTok("KW", word, p))
                else:
                    toks.append(_DslTok("IDENT", word, p))
                continue

            raise SemanticInvariantError(f"Unexpected character '{ch}' in invariant expression at index {p}")

        toks.append(_DslTok("EOF", None, self.pos))
        return toks


class _DslParser:
    """Precedence-climbing recursive-descent parser for semantic invariants."""

    def __init__(self, tokens: list[_DslTok]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _cur(self) -> _DslTok:
        return self.tokens[self.pos]

    def parse(self) -> Expr:
        expr = self._parse_implication()
        if self._cur().kind != "EOF":
            raise SemanticInvariantError(
                f"Unexpected trailing token '{self._cur().val}' at index {self._cur().pos}"
            )
        return expr

    def _parse_implication(self) -> Expr:
        if self._cur().kind == "KW" and self._cur().val == "when":
            self.pos += 1
            cond = self._parse_or()
            if not (self._cur().kind == "KW" and self._cur().val == "then"):
                raise SemanticInvariantError("Expected 'then' matching 'when' in invariant")
            self.pos += 1
            conseq = self._parse_implication()
            return BinaryExpr(op="=>", left=cond, right=conseq)

        left = self._parse_or()
        if (self._cur().kind == "LOGIC" and self._cur().val == "=>") or (
            self._cur().kind == "KW" and self._cur().val == "implies"
        ):
            self.pos += 1
            right = self._parse_implication()
            return BinaryExpr(op="=>", left=left, right=right)
        return left

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while (self._cur().kind == "LOGIC" and self._cur().val == "or") or (
            self._cur().kind == "KW" and self._cur().val == "or"
        ):
            self.pos += 1
            left = BinaryExpr(op="or", left=left, right=self._parse_and())
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_not()
        while (self._cur().kind == "LOGIC" and self._cur().val == "and") or (
            self._cur().kind == "KW" and self._cur().val == "and"
        ):
            self.pos += 1
            left = BinaryExpr(op="and", left=left, right=self._parse_not())
        return left

    def _parse_not(self) -> Expr:
        if self._cur().kind == "KW" and self._cur().val == "not":
            self.pos += 1
            return UnaryExpr(op="not", operand=self._parse_not())
        return self._parse_comparison()

    def _parse_comparison(self) -> Expr:
        left = self._parse_additive()
        if self._cur().kind == "CMP":
            op = str(self._cur().val)
            self.pos += 1
            return BinaryExpr(op=op, left=left, right=self._parse_additive())
        if self._cur().kind == "KW" and self._cur().val == "in":
            self.pos += 1
            return BinaryExpr(op="in", left=left, right=self._parse_additive())
        if self._cur().kind == "KW" and self._cur().val == "not":
            if self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1].kind == "KW" and self.tokens[self.pos + 1].val == "in":
                self.pos += 2
                return UnaryExpr(op="not", operand=BinaryExpr(op="in", left=left, right=self._parse_additive()))
        return left

    def _parse_additive(self) -> Expr:
        left = self._parse_multiplicative()
        while self._cur().kind == "ARITH" and self._cur().val in ("+", "-"):
            op = str(self._cur().val)
            self.pos += 1
            left = BinaryExpr(op=op, left=left, right=self._parse_multiplicative())
        return left

    def _parse_multiplicative(self) -> Expr:
        left = self._parse_unary()
        while self._cur().kind == "ARITH" and self._cur().val in ("*", "/", "%"):
            op = str(self._cur().val)
            self.pos += 1
            left = BinaryExpr(op=op, left=left, right=self._parse_unary())
        return left

    def _parse_unary(self) -> Expr:
        if self._cur().kind == "ARITH" and self._cur().val == "-":
            self.pos += 1
            return UnaryExpr(op="-", operand=self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        tok = self._cur()
        if tok.kind in ("NUM", "STR", "BOOL", "NULL"):
            self.pos += 1
            return LiteralExpr(tok.val)

        if tok.kind == "PATH":
            self.pos += 1
            return PathExpr(str(tok.val))

        if tok.kind == "(":
            self.pos += 1
            inner = self._parse_implication()
            if self._cur().kind != ")":
                raise SemanticInvariantError(f"Unclosed '(' starting at index {tok.pos}")
            self.pos += 1
            return inner

        if tok.kind == "[":
            self.pos += 1
            items: list[Expr] = []
            if self._cur().kind != "]":
                items.append(self._parse_implication())
                while self._cur().kind == ",":
                    self.pos += 1
                    items.append(self._parse_implication())
            if self._cur().kind != "]":
                raise SemanticInvariantError(f"Unclosed '[' list literal starting at index {tok.pos}")
            self.pos += 1
            return ListExpr(tuple(items))

        if tok.kind == "IDENT":
            fn = str(tok.val)
            if fn not in ALLOWED_FUNCTIONS:
                raise SemanticInvariantError(f"Unknown function '{fn}' at index {tok.pos}")
            self.pos += 1
            if self._cur().kind != "(":
                raise SemanticInvariantError(f"Expected '(' after function '{fn}' at index {tok.pos}")
            self.pos += 1
            args: list[Expr] = []
            if self._cur().kind != ")":
                args.append(self._parse_implication())
                while self._cur().kind == ",":
                    self.pos += 1
                    args.append(self._parse_implication())
            if self._cur().kind != ")":
                raise SemanticInvariantError(f"Unclosed argument list for '{fn}(' at index {tok.pos}")
            self.pos += 1
            return CallExpr(func=fn, args=tuple(args))

        raise SemanticInvariantError(
            f"Unexpected token {tok.kind} ('{tok.val}') at index {tok.pos}"
        )


def parse_invariant(expression: str) -> Expr:
    """Parse a semantic invariant DSL string into a validated immutable AST."""
    tokens = _DslLexer(expression).tokenize()
    return _DslParser(tokens).parse()
