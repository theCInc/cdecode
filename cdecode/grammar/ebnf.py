"""Context-Free Grammar (EBNF / GBNF) parser, normalizer, and static analyzer.

Compiles human-readable EBNF grammars with embedded byte/UTF-8 regular expression
terminals `/.../` and string literals `"..."` into normalized BNF productions backed
by minimized `ByteDFA` terminal scanners.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from cdecode.automata.dfa import ByteDFA, compile_ast_to_dfa, compile_regex
from cdecode.automata.regex_ast import make_literal_bytes
from cdecode.core.errors import GrammarSyntaxError


@dataclass(frozen=True, slots=True)
class NonTerminal:
    """Reference to a grammar nonterminal symbol."""

    name: str

    def __repr__(self) -> str:
        return f"NT({self.name})"


@dataclass(frozen=True, slots=True)
class Terminal:
    """Reference to an interned minimized ByteDFA terminal scanner."""

    term_id: int
    label: str

    def __repr__(self) -> str:
        return f"Term({self.term_id}:{self.label})"


Symbol = NonTerminal | Terminal


@dataclass(frozen=True, slots=True)
class Production:
    """Normalized BNF production rule `lhs ::= rhs_0 rhs_1 ... rhs_{k-1}`."""

    prod_id: int
    lhs: str
    rhs: tuple[Symbol, ...]


@dataclass
class Grammar:
    """Normalized context-free grammar with precomputed static analysis tables."""

    start_symbol: str
    productions: tuple[Production, ...]
    terminals: tuple[ByteDFA, ...]
    terminal_labels: tuple[str, ...]
    rules_by_lhs: dict[str, tuple[Production, ...]] = field(init=False)
    nullable: frozenset[str] = field(init=False)
    productive: frozenset[str] = field(init=False)
    reachable: frozenset[str] = field(init=False)
    first_bytes: dict[str, frozenset[int]] = field(init=False)
    suffix_nullable: dict[tuple[int, int], bool] = field(init=False)

    def __post_init__(self) -> None:
        by_lhs: dict[str, list[Production]] = {}
        for p in self.productions:
            by_lhs.setdefault(p.lhs, []).append(p)
        self.rules_by_lhs = {k: tuple(v) for k, v in by_lhs.items()}

        if self.start_symbol not in self.rules_by_lhs:
            raise GrammarSyntaxError(
                f"Start symbol '{self.start_symbol}' has no defining production rules",
                rule=self.start_symbol,
            )

        # Verify all referenced nonterminals exist
        for p in self.productions:
            for sym in p.rhs:
                if isinstance(sym, NonTerminal) and sym.name not in self.rules_by_lhs:
                    raise GrammarSyntaxError(
                        f"Undefined nonterminal '{sym.name}' referenced in rule '{p.lhs}'",
                        rule=p.lhs,
                    )

        self.nullable = self._compute_nullable()
        self.productive = self._compute_productive()
        if self.start_symbol not in self.productive:
            raise GrammarSyntaxError(
                f"Start symbol '{self.start_symbol}' generates the empty language (no productive derivation)",
                rule=self.start_symbol,
            )
        self.reachable = self._compute_reachable()
        self.first_bytes = self._compute_first_bytes()
        self.suffix_nullable = self._compute_suffix_nullable()

    def _is_symbol_nullable(self, sym: Symbol, null_nts: set[str]) -> bool:
        if isinstance(sym, NonTerminal):
            return sym.name in null_nts
        dfa = self.terminals[sym.term_id]
        return dfa.is_accepting(dfa.initial_state())

    def _is_symbol_productive(self, sym: Symbol, prod_nts: set[str]) -> bool:
        if isinstance(sym, NonTerminal):
            return sym.name in prod_nts
        return not self.terminals[sym.term_id].is_empty()

    def _compute_nullable(self) -> frozenset[str]:
        null_nts: set[str] = set()
        changed = True
        while changed:
            changed = False
            for p in self.productions:
                if p.lhs not in null_nts and all(self._is_symbol_nullable(s, null_nts) for s in p.rhs):
                    null_nts.add(p.lhs)
                    changed = True
        return frozenset(null_nts)

    def _compute_productive(self) -> frozenset[str]:
        prod_nts: set[str] = set()
        changed = True
        while changed:
            changed = False
            for p in self.productions:
                if p.lhs not in prod_nts and all(self._is_symbol_productive(s, prod_nts) for s in p.rhs):
                    prod_nts.add(p.lhs)
                    changed = True
        return frozenset(prod_nts)

    def _compute_reachable(self) -> frozenset[str]:
        reach: set[str] = {self.start_symbol}
        stack = [self.start_symbol]
        while stack:
            nt = stack.pop()
            for p in self.rules_by_lhs.get(nt, ()):
                for s in p.rhs:
                    if isinstance(s, NonTerminal) and s.name not in reach:
                        reach.add(s.name)
                        stack.append(s.name)
        return frozenset(reach)

    def _compute_first_bytes(self) -> dict[str, frozenset[int]]:
        fb: dict[str, set[int]] = {nt: set() for nt in self.rules_by_lhs}
        term_first = [
            dfa.valid_next_bytes(dfa.initial_state()) for dfa in self.terminals
        ]
        null_set = set(self.nullable)

        changed = True
        while changed:
            changed = False
            for p in self.productions:
                if p.lhs not in self.productive:
                    continue
                if not all(self._is_symbol_productive(s, set(self.productive)) for s in p.rhs):
                    continue
                target = fb[p.lhs]
                before = len(target)
                for s in p.rhs:
                    if isinstance(s, Terminal):
                        target.update(term_first[s.term_id])
                    else:
                        target.update(fb[s.name])
                    if not self._is_symbol_nullable(s, null_set):
                        break
                if len(target) > before:
                    changed = True
        return {k: frozenset(v) for k, v in fb.items()}

    def _compute_suffix_nullable(self) -> dict[tuple[int, int], bool]:
        """Precompute whether rhs[dot:] is nullable for every (prod_id, dot) pair."""
        null_set = set(self.nullable)
        table: dict[tuple[int, int], bool] = {}
        for p in self.productions:
            k = len(p.rhs)
            table[(p.prod_id, k)] = True
            cur = True
            for dot in range(k - 1, -1, -1):
                cur = cur and self._is_symbol_nullable(p.rhs[dot], null_set)
                table[(p.prod_id, dot)] = cur
        return table


class GrammarBuilder:
    """Programmatic builder for normalized Context-Free Grammars with DFA terminal interning."""

    def __init__(self, start_symbol: str = "root") -> None:
        self.start_symbol = start_symbol
        self._terminals: list[ByteDFA] = []
        self._terminal_labels: list[str] = []
        self._literal_cache: dict[bytes, Terminal] = {}
        self._regex_cache: dict[tuple[str, bool, bool], Terminal] = {}
        self._raw_rules: list[tuple[str, tuple[Symbol, ...]]] = []
        self._synth_counter = 0

    def fresh_nonterminal(self, prefix: str = "_g") -> NonTerminal:
        self._synth_counter += 1
        return NonTerminal(f"{prefix}_{self._synth_counter}")

    def terminal_dfa(self, dfa: ByteDFA, label: str = "<dfa>") -> Terminal:
        tid = len(self._terminals)
        self._terminals.append(dfa)
        self._terminal_labels.append(label)
        return Terminal(term_id=tid, label=label)

    def literal(self, value: bytes | str) -> Terminal:
        raw = value.encode("utf-8") if isinstance(value, str) else value
        cached = self._literal_cache.get(raw)
        if cached is not None:
            return cached
        dfa = compile_ast_to_dfa(make_literal_bytes(raw))
        label = repr(raw.decode("utf-8", errors="replace"))
        term = self.terminal_dfa(dfa, label=label)
        self._literal_cache[raw] = term
        return term

    def regex(self, pattern: str, *, dotall: bool = False, extended: bool = False) -> Terminal:
        key = (pattern, dotall, extended)
        cached = self._regex_cache.get(key)
        if cached is not None:
            return cached
        dfa = compile_regex(pattern, dotall=dotall, extended=extended)
        term = self.terminal_dfa(dfa, label=f"/{pattern}/")
        self._regex_cache[key] = term
        return term

    def add_rule(self, lhs: str | NonTerminal, rhs: Sequence[Symbol]) -> None:
        name = lhs.name if isinstance(lhs, NonTerminal) else lhs
        self._raw_rules.append((name, tuple(rhs)))

    def make_optional(self, seq: Sequence[Symbol]) -> NonTerminal:
        nt = self.fresh_nonterminal("_opt")
        self.add_rule(nt, ())
        self.add_rule(nt, seq)
        return nt

    def make_star(self, seq: Sequence[Symbol]) -> NonTerminal:
        """Right-recursive Kleene star `nt ::= seq nt | epsilon` (O(1) stack via TCO)."""
        nt = self.fresh_nonterminal("_star")
        self.add_rule(nt, ())
        self.add_rule(nt, tuple(seq) + (nt,))
        return nt

    def make_plus(self, seq: Sequence[Symbol]) -> NonTerminal:
        """Right-recursive Kleene plus `nt ::= seq star_nt`."""
        star_nt = self.make_star(seq)
        nt = self.fresh_nonterminal("_plus")
        self.add_rule(nt, tuple(seq) + (star_nt,))
        return nt

    def build(self) -> Grammar:
        prods = tuple(
            Production(prod_id=idx, lhs=lhs, rhs=rhs)
            for idx, (lhs, rhs) in enumerate(self._raw_rules)
        )
        return Grammar(
            start_symbol=self.start_symbol,
            productions=prods,
            terminals=tuple(self._terminals),
            terminal_labels=tuple(self._terminal_labels),
        )


# --- EBNF / GBNF Parser ---


@dataclass(frozen=True, slots=True)
class _Tok:
    kind: str
    value: str
    line: int
    col: int


class _EBNFLexer:
    """Tokenizer for EBNF / GBNF grammar definitions."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0
        self.line = 1
        self.col = 1

    def _advance(self, count: int = 1) -> None:
        for _ in range(count):
            if self.pos < self.n:
                if self.text[self.pos] == "\n":
                    self.line += 1
                    self.col = 1
                else:
                    self.col += 1
                self.pos += 1

    def tokenize(self) -> list[_Tok]:
        tokens: list[_Tok] = []
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch in " \t\r":
                self._advance()
                continue
            if ch == "\n":
                tokens.append(_Tok("NEWLINE", "\n", self.line, self.col))
                self._advance()
                continue
            if ch == "#" or self.text[self.pos : self.pos + 2] == "//":
                while self.pos < self.n and self.text[self.pos] != "\n":
                    self._advance()
                continue
            if self.text[self.pos : self.pos + 2] == "/*":
                start_l, start_c = self.line, self.col
                self._advance(2)
                while self.pos < self.n and self.text[self.pos : self.pos + 2] != "*/":
                    self._advance()
                if self.pos >= self.n:
                    raise GrammarSyntaxError("Unclosed block comment '/*'", line=start_l, column=start_c)
                self._advance(2)
                continue

            l, c = self.line, self.col
            if self.text[self.pos : self.pos + 3] == "::=":
                self._advance(3)
                tokens.append(_Tok("ASSIGN", "::=", l, c))
                continue
            if self.text[self.pos : self.pos + 2] == "->":
                self._advance(2)
                tokens.append(_Tok("ASSIGN", "->", l, c))
                continue
            if ch == "=":
                self._advance()
                tokens.append(_Tok("ASSIGN", "=", l, c))
                continue

            single = {
                "|": "PIPE",
                ";": "SEMI",
                "(": "LPAREN",
                ")": "RPAREN",
                "[": "LBRACK",
                "]": "RBRACK",
                "{": "LBRACE",
                "}": "RBRACE",
                "*": "STAR",
                "+": "PLUS",
                "?": "QMARK",
            }
            if ch in single:
                # Careful: `[a-z]` in GBNF vs `[ optional ]` in EBNF!
                # We treat `/.../` as regex terminals, `"..."` / `'...'` as string literals,
                # and `[ ... ]` as EBNF optional group!
                self._advance()
                tokens.append(_Tok(single[ch], ch, l, c))
                continue

            if ch in ('"', "'"):
                lit = self._read_quoted_literal(ch)
                tokens.append(_Tok("LITERAL", lit, l, c))
                continue

            if ch == "/":
                rx = self._read_regex_literal()
                tokens.append(_Tok("REGEX", rx, l, c))
                continue

            if ch.isalpha() or ch == "_":
                start = self.pos
                while self.pos < self.n and (self.text[self.pos].isalnum() or self.text[self.pos] in "_-"):
                    self._advance()
                tokens.append(_Tok("IDENT", self.text[start : self.pos], l, c))
                continue

            raise GrammarSyntaxError(f"Unexpected character '{ch}' in grammar", line=l, column=c)

        tokens.append(_Tok("EOF", "", self.line, self.col))
        return tokens

    def _read_quoted_literal(self, quote: str) -> str:
        start_l, start_c = self.line, self.col
        self._advance()  # opening quote
        buf: list[str] = []
        escapes = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "0": "\0"}
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch == quote:
                self._advance()
                return "".join(buf)
            if ch == "\\":
                self._advance()
                if self.pos >= self.n:
                    raise GrammarSyntaxError("Trailing escape in string literal", line=start_l, column=start_c)
                esc = self.text[self.pos]
                self._advance()
                if esc in escapes:
                    buf.append(escapes[esc])
                elif esc == "x":
                    hx = self.text[self.pos : self.pos + 2]
                    if len(hx) != 2:
                        raise GrammarSyntaxError("Invalid \\xHH escape", line=self.line, column=self.col)
                    self._advance(2)
                    buf.append(chr(int(hx, 16)))
                elif esc == "u":
                    hx = self.text[self.pos : self.pos + 4]
                    if len(hx) != 4:
                        raise GrammarSyntaxError("Invalid \\uHHHH escape", line=self.line, column=self.col)
                    self._advance(4)
                    buf.append(chr(int(hx, 16)))
                else:
                    buf.append(esc)
            else:
                buf.append(ch)
                self._advance()
        raise GrammarSyntaxError("Unclosed string literal", line=start_l, column=start_c)

    def _read_regex_literal(self) -> str:
        start_l, start_c = self.line, self.col
        self._advance()  # consume opening '/'
        buf: list[str] = []
        in_class = False
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch == "\n":
                raise GrammarSyntaxError("Unclosed regex literal '/.../' before newline", line=start_l, column=start_c)
            if ch == "\\":
                if self.pos + 1 >= self.n:
                    raise GrammarSyntaxError("Trailing backslash in regex literal", line=start_l, column=start_c)
                nxt = self.text[self.pos + 1]
                if nxt == "/":
                    buf.append("/")
                else:
                    buf.append("\\")
                    buf.append(nxt)
                self._advance(2)
                continue
            if ch == "[" and not in_class:
                in_class = True
                buf.append(ch)
                self._advance()
                continue
            if ch == "]" and in_class:
                in_class = False
                buf.append(ch)
                self._advance()
                continue
            if ch == "/" and not in_class:
                self._advance()
                return "".join(buf)
            buf.append(ch)
            self._advance()
        raise GrammarSyntaxError("Unclosed regex literal '/.../'", line=start_l, column=start_c)


class _EBNFParser:
    """Recursive-descent parser compiling EBNF rules into a GrammarBuilder."""

    def __init__(self, tokens: list[_Tok], start_symbol: str | None = None) -> None:
        self.tokens = tokens
        self.pos = 0
        self.explicit_start = start_symbol
        self.builder = GrammarBuilder(start_symbol or "root")
        self.first_rule_name: str | None = None

    def _cur(self) -> _Tok:
        return self.tokens[self.pos]

    def _skip_newlines(self) -> None:
        while self._cur().kind == "NEWLINE":
            self.pos += 1

    def _is_rule_head_at(self, idx: int) -> bool:
        if idx >= len(self.tokens) or self.tokens[idx].kind != "IDENT":
            return False
        j = idx + 1
        while j < len(self.tokens) and self.tokens[j].kind == "NEWLINE":
            j += 1
        return j < len(self.tokens) and self.tokens[j].kind == "ASSIGN"

    def parse(self) -> Grammar:
        self._skip_newlines()
        if self._cur().kind == "EOF":
            raise GrammarSyntaxError("Empty grammar specification", line=1, column=1)

        while self._cur().kind != "EOF":
            self._parse_rule()
            self._skip_newlines()

        if self.explicit_start is not None:
            self.builder.start_symbol = self.explicit_start
        elif self.first_rule_name is not None:
            self.builder.start_symbol = self.first_rule_name

        return self.builder.build()

    def _parse_rule(self) -> None:
        tok = self._cur()
        if tok.kind != "IDENT":
            raise GrammarSyntaxError(
                f"Expected rule identifier, got {tok.kind} ('{tok.value}')",
                line=tok.line,
                column=tok.col,
            )
        lhs = tok.value
        if self.first_rule_name is None:
            self.first_rule_name = lhs
        self.pos += 1
        self._skip_newlines()

        assign = self._cur()
        if assign.kind != "ASSIGN":
            raise GrammarSyntaxError(
                f"Expected '::=' after rule name '{lhs}', got '{assign.value}'",
                line=assign.line,
                column=assign.col,
                rule=lhs,
            )
        self.pos += 1
        self._skip_newlines()

        alts = self._parse_alternatives(lhs, inside_group=False)
        for alt in alts:
            self.builder.add_rule(lhs, alt)

        if self._cur().kind == "SEMI":
            self.pos += 1

    def _parse_alternatives(self, rule_ctx: str, *, inside_group: bool) -> list[list[Symbol]]:
        alts = [self._parse_sequence(rule_ctx, inside_group=inside_group)]
        while True:
            saved = self.pos
            self._skip_newlines()
            if self._cur().kind == "PIPE":
                self.pos += 1
                self._skip_newlines()
                alts.append(self._parse_sequence(rule_ctx, inside_group=inside_group))
            else:
                self.pos = saved
                break
        return alts

    def _at_sequence_end(self, *, inside_group: bool) -> bool:
        k = self._cur().kind
        if k in ("EOF", "PIPE", "SEMI", "RPAREN", "RBRACK", "RBRACE"):
            return True
        if k == "NEWLINE":
            # Look ahead past newlines: if EOF, SEMI, RPAREN, PIPE, or start of next rule -> end!
            j = self.pos
            while j < len(self.tokens) and self.tokens[j].kind == "NEWLINE":
                j += 1
            nxt_k = self.tokens[j].kind
            if nxt_k in ("EOF", "PIPE", "SEMI", "RPAREN", "RBRACK", "RBRACE"):
                return True
            if not inside_group and self._is_rule_head_at(j):
                return True
        if not inside_group and self._is_rule_head_at(self.pos):
            return True
        return False

    def _parse_sequence(self, rule_ctx: str, *, inside_group: bool) -> list[Symbol]:
        seq: list[Symbol] = []
        while not self._at_sequence_end(inside_group=inside_group):
            if self._cur().kind == "NEWLINE":
                self.pos += 1
                continue
            seq.append(self._parse_postfix(rule_ctx))
        return seq

    def _parse_postfix(self, rule_ctx: str) -> Symbol:
        atom = self._parse_atom(rule_ctx)
        while self._cur().kind in ("STAR", "PLUS", "QMARK"):
            op = self._cur().kind
            self.pos += 1
            if op == "STAR":
                atom = self.builder.make_star([atom])
            elif op == "PLUS":
                atom = self.builder.make_plus([atom])
            else:
                atom = self.builder.make_optional([atom])
        return atom

    def _parse_atom(self, rule_ctx: str) -> Symbol:
        tok = self._cur()
        if tok.kind == "LITERAL":
            self.pos += 1
            return self.builder.literal(tok.value)
        if tok.kind == "REGEX":
            self.pos += 1
            return self.builder.regex(tok.value, extended=True)
        if tok.kind == "IDENT":
            self.pos += 1
            if tok.value in ("eps", "epsilon", "empty") and tok.value != rule_ctx:
                # Only treat 'epsilon' as empty if not defined as a rule; easier: use "" for empty!
                pass
            return NonTerminal(tok.value)
        if tok.kind == "LPAREN":
            self.pos += 1
            self._skip_newlines()
            alts = self._parse_alternatives(rule_ctx, inside_group=True)
            self._skip_newlines()
            if self._cur().kind != "RPAREN":
                raise GrammarSyntaxError("Unclosed '(' in rule", line=tok.line, column=tok.col, rule=rule_ctx)
            self.pos += 1
            if len(alts) == 1 and len(alts[0]) == 1:
                return alts[0][0]
            nt = self.builder.fresh_nonterminal("_grp")
            for alt in alts:
                self.builder.add_rule(nt, alt)
            return nt
        if tok.kind == "LBRACK":
            self.pos += 1
            self._skip_newlines()
            alts = self._parse_alternatives(rule_ctx, inside_group=True)
            self._skip_newlines()
            if self._cur().kind != "RBRACK":
                raise GrammarSyntaxError("Unclosed '[' optional group", line=tok.line, column=tok.col, rule=rule_ctx)
            self.pos += 1
            nt = self.builder.fresh_nonterminal("_opt")
            self.builder.add_rule(nt, ())
            for alt in alts:
                self.builder.add_rule(nt, alt)
            return nt
        if tok.kind == "LBRACE":
            self.pos += 1
            self._skip_newlines()
            alts = self._parse_alternatives(rule_ctx, inside_group=True)
            self._skip_newlines()
            if self._cur().kind != "RBRACE":
                raise GrammarSyntaxError("Unclosed '{' repetition group", line=tok.line, column=tok.col, rule=rule_ctx)
            self.pos += 1
            grp_nt = self.builder.fresh_nonterminal("_rep_body")
            for alt in alts:
                self.builder.add_rule(grp_nt, alt)
            return self.builder.make_star([grp_nt])

        raise GrammarSyntaxError(
            f"Unexpected token {tok.kind} ('{tok.value}') in rule '{rule_ctx}'",
            line=tok.line,
            column=tok.col,
            rule=rule_ctx,
        )


def parse_ebnf(text: str, *, start_symbol: str | None = None) -> Grammar:
    """Parse an EBNF / GBNF grammar specification into a statically validated Grammar."""
    tokens = _EBNFLexer(text).tokenize()
    return _EBNFParser(tokens, start_symbol=start_symbol).parse()
