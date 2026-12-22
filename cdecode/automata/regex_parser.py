"""Recursive-descent parser for Unicode and byte-level extended regular expressions."""

from __future__ import annotations

from cdecode.automata.regex_ast import (
    Complement,
    Intersect,
    RegexNode,
    make_concat,
    make_repeat,
    make_star,
    make_union,
    sequences_to_regex_ast,
)
from cdecode.automata.utf8 import (
    MAX_UNICODE_CP,
    complement_codepoint_intervals,
    merge_intervals,
    unicode_ranges_to_utf8_sequences,
)
from cdecode.core.errors import RegexSyntaxError

_DIGIT_INTERVALS = [(ord("0"), ord("9"))]
_WORD_INTERVALS = [
    (ord("0"), ord("9")),
    (ord("A"), ord("Z")),
    (ord("_"), ord("_")),
    (ord("a"), ord("z")),
]
_SPACE_INTERVALS = [
    (0x09, 0x0D),  # \t \n \v \f \r
    (0x20, 0x20),  # space
]


def _cp_intervals_to_ast(intervals: list[tuple[int, int]]) -> RegexNode:
    seqs = unicode_ranges_to_utf8_sequences(intervals)
    return sequences_to_regex_ast(seqs)


class RegexParser:
    """Recursive-descent parser producing canonical UTF-8 byte-level RegexNode ASTs.

    Grammar precedence (lowest to highest):
      1. Alternation:  expr := inter ('|' inter)*
      2. Intersection: inter := concat ('&' concat)*       [when extended=True]
      3. Concat:       concat := prefix*
      4. Prefix:       prefix := '~' prefix | postfix      [when extended=True]
      5. Postfix:      postfix := atom ('*' | '+' | '?' | '{m,n}')*
      6. Atom:         literal | '.' | escape | '[...]' | '(' expr ')' | '(?:' expr ')'
    """

    def __init__(
        self,
        pattern: str,
        *,
        dotall: bool = False,
        extended: bool = False,
        strip_anchors: bool = True,
    ) -> None:
        self.raw_pattern = pattern
        if strip_anchors:
            cleaned = pattern
            if cleaned.startswith("^"):
                cleaned = cleaned[1:]
            if cleaned.endswith("$") and not self._is_escaped_tail(cleaned):
                cleaned = cleaned[:-1]
            self.pattern = cleaned
        else:
            self.pattern = pattern
        self.n = len(self.pattern)
        self.pos = 0
        self.dotall = dotall
        self.extended = extended

    @staticmethod
    def _is_escaped_tail(s: str) -> bool:
        backslashes = 0
        idx = len(s) - 2
        while idx >= 0 and s[idx] == "\\":
            backslashes += 1
            idx -= 1
        return (backslashes % 2) == 1

    def _err(self, msg: str, pos: int | None = None) -> RegexSyntaxError:
        return RegexSyntaxError(msg, pattern=self.raw_pattern, position=self.pos if pos is None else pos)

    def _peek(self) -> str:
        return self.pattern[self.pos] if self.pos < self.n else ""

    def parse(self) -> RegexNode:
        node = self._parse_union()
        if self.pos < self.n:
            raise self._err(f"Unexpected token '{self._peek()}'")
        return node

    def _parse_union(self) -> RegexNode:
        branches = [self._parse_intersection()]
        while self._peek() == "|":
            self.pos += 1
            branches.append(self._parse_intersection())
        return make_union(branches)

    def _parse_intersection(self) -> RegexNode:
        left = self._parse_complement()
        while self.extended and self._peek() == "&":
            self.pos += 1
            right = self._parse_complement()
            left = Intersect(left=left, right=right)
        return left

    def _parse_complement(self) -> RegexNode:
        if self.extended and self._peek() == "~":
            self.pos += 1
            return Complement(child=self._parse_complement(), utf8_only=True)
        return self._parse_concat()

    def _parse_concat(self) -> RegexNode:
        stop_chars = {"|", ")"}
        if self.extended:
            stop_chars.add("&")
        parts: list[RegexNode] = []
        while self.pos < self.n and self._peek() not in stop_chars:
            parts.append(self._parse_postfix())
        return make_concat(parts)

    def _parse_postfix(self) -> RegexNode:
        node = self._parse_atom()
        while self.pos < self.n:
            ch = self._peek()
            if ch == "*":
                self.pos += 1
                self._consume_optional_lazy_modifier()
                node = make_star(node)
            elif ch == "+":
                self.pos += 1
                self._consume_optional_lazy_modifier()
                node = make_repeat(node, 1, None)
            elif ch == "?":
                self.pos += 1
                self._consume_optional_lazy_modifier()
                node = make_repeat(node, 0, 1)
            elif ch == "{":
                min_rep, max_rep = self._parse_braced_quantifier()
                self._consume_optional_lazy_modifier()
                node = make_repeat(node, min_rep, max_rep)
            else:
                break
        return node

    def _consume_optional_lazy_modifier(self) -> None:
        # Non-greedy '?' modifier does not change full-string formal language membership
        if self._peek() == "?":
            self.pos += 1

    def _parse_braced_quantifier(self) -> tuple[int, int | None]:
        start_pos = self.pos
        self.pos += 1  # consume '{'
        min_str = self._read_digits()
        if not min_str:
            raise self._err("Expected integer lower bound in '{m,n}' quantifier", start_pos)
        min_rep = int(min_str)
        max_rep: int | None = min_rep
        if self._peek() == ",":
            self.pos += 1
            if self._peek() == "}":
                max_rep = None
            else:
                max_str = self._read_digits()
                if not max_str:
                    raise self._err("Expected integer upper bound or '}' in quantifier", self.pos)
                max_rep = int(max_str)
        if self._peek() != "}":
            raise self._err("Unclosed '{m,n}' quantifier", start_pos)
        self.pos += 1
        if max_rep is not None and max_rep < min_rep:
            raise self._err(f"Quantifier upper bound {max_rep} < lower bound {min_rep}", start_pos)
        if (max_rep is not None and max_rep > 2048) or min_rep > 2048:
            raise self._err("Quantifier bound exceeds maximum safe expansion limit (2048)", start_pos)
        return min_rep, max_rep

    def _read_digits(self) -> str:
        start = self.pos
        while self.pos < self.n and self.pattern[self.pos].isdigit():
            self.pos += 1
        return self.pattern[start : self.pos]

    def _parse_atom(self) -> RegexNode:
        ch = self._peek()
        if not ch:
            raise self._err("Unexpected end of pattern")
        if ch in {"*", "+", "?", "{"}:
            raise self._err(f"Dangling quantifier '{ch}' with no preceding atom")

        if ch == "(":
            start = self.pos
            self.pos += 1
            if self.pattern[self.pos : self.pos + 2] == "?:":
                self.pos += 2
            elif self._peek() == "?":
                raise self._err("Unsupported group extension '(?...)'", start)
            inner = self._parse_union()
            if self._peek() != ")":
                raise self._err("Unclosed '(' group", start)
            self.pos += 1
            return inner

        if ch == "[":
            return self._parse_char_class()

        if ch == ".":
            self.pos += 1
            if self.dotall:
                return _cp_intervals_to_ast([(0, MAX_UNICODE_CP)])
            return _cp_intervals_to_ast([(0, 0x09), (0x0B, MAX_UNICODE_CP)])

        if ch == "\\":
            intervals = self._parse_escape_intervals()
            return _cp_intervals_to_ast(intervals)

        self.pos += 1
        cp = ord(ch)
        return _cp_intervals_to_ast([(cp, cp)])

    def _parse_char_class(self) -> RegexNode:
        start = self.pos
        self.pos += 1  # consume '['
        negated = False
        if self._peek() == "^":
            negated = True
            self.pos += 1

        intervals: list[tuple[int, int]] = []
        first = True
        while self.pos < self.n:
            ch = self._peek()
            if ch == "]" and not first:
                self.pos += 1
                merged = merge_intervals(intervals)
                if negated:
                    merged = complement_codepoint_intervals(merged)
                return _cp_intervals_to_ast(merged)

            first = False
            lo_intervals, single_cp = self._parse_class_item()
            if single_cp is not None and self._peek() == "-" and (self.pos + 1 < self.n and self.pattern[self.pos + 1] != "]"):
                dash_pos = self.pos
                self.pos += 1  # consume '-'
                _, hi_cp = self._parse_class_item()
                if hi_cp is None:
                    raise self._err("Character class range endpoint cannot be a multi-range shorthand", dash_pos)
                if single_cp > hi_cp:
                    raise self._err(f"Out-of-order character range U+{single_cp:04X}-U+{hi_cp:04X}", dash_pos)
                intervals.append((single_cp, hi_cp))
            else:
                intervals.extend(lo_intervals)

        raise self._err("Unclosed '[' character class", start)

    def _parse_class_item(self) -> tuple[list[tuple[int, int]], int | None]:
        if self._peek() == "\\":
            ivs = self._parse_escape_intervals(in_char_class=True)
            if len(ivs) == 1 and ivs[0][0] == ivs[0][1]:
                return ivs, ivs[0][0]
            return ivs, None
        ch = self._peek()
        self.pos += 1
        cp = ord(ch)
        return [(cp, cp)], cp

    def _parse_escape_intervals(self, *, in_char_class: bool = False) -> list[tuple[int, int]]:
        esc_pos = self.pos
        self.pos += 1  # consume '\'
        if self.pos >= self.n:
            raise self._err("Trailing backslash at end of regex", esc_pos)
        ch = self.pattern[self.pos]
        self.pos += 1

        if ch == "d":
            return list(_DIGIT_INTERVALS)
        if ch == "D":
            return complement_codepoint_intervals(list(_DIGIT_INTERVALS))
        if ch == "w":
            return list(_WORD_INTERVALS)
        if ch == "W":
            return complement_codepoint_intervals(list(_WORD_INTERVALS))
        if ch == "s":
            return list(_SPACE_INTERVALS)
        if ch == "S":
            return complement_codepoint_intervals(list(_SPACE_INTERVALS))

        simple_escapes = {
            "n": 0x0A,
            "r": 0x0D,
            "t": 0x09,
            "f": 0x0C,
            "v": 0x0B,
            "0": 0x00,
        }
        if ch in simple_escapes:
            cp = simple_escapes[ch]
            return [(cp, cp)]
        if ch == "b" and in_char_class:
            return [(0x08, 0x08)]

        if ch == "x":
            hex_str = self.pattern[self.pos : self.pos + 2]
            if len(hex_str) != 2 or not all(c in "0123456789abcdefABCDEF" for c in hex_str):
                raise self._err("Expected two hex digits after '\\x'", esc_pos)
            self.pos += 2
            cp = int(hex_str, 16)
            return [(cp, cp)]

        if ch == "u":
            hex_str = self.pattern[self.pos : self.pos + 4]
            if len(hex_str) != 4 or not all(c in "0123456789abcdefABCDEF" for c in hex_str):
                raise self._err("Expected four hex digits after '\\u'", esc_pos)
            self.pos += 4
            cp = int(hex_str, 16)
            return [(cp, cp)]

        if ch == "U":
            hex_str = self.pattern[self.pos : self.pos + 8]
            if len(hex_str) != 8 or not all(c in "0123456789abcdefABCDEF" for c in hex_str):
                raise self._err("Expected eight hex digits after '\\U'", esc_pos)
            self.pos += 8
            cp = int(hex_str, 16)
            if cp > MAX_UNICODE_CP:
                raise self._err(f"Unicode codepoint U+{cp:X} exceeds U+10FFFF", esc_pos)
            return [(cp, cp)]

        # Escaped metacharacter or punctuation literal
        cp = ord(ch)
        return [(cp, cp)]


def parse_regex(
    pattern: str,
    *,
    dotall: bool = False,
    extended: bool = False,
    strip_anchors: bool = True,
) -> RegexNode:
    """Parse a regular expression string into a canonical UTF-8 byte-level AST."""
    return RegexParser(
        pattern,
        dotall=dotall,
        extended=extended,
        strip_anchors=strip_anchors,
    ).parse()
