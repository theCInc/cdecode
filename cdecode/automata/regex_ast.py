"""Canonical byte-level regular expression AST with algebraic simplification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from cdecode.automata.utf8 import ByteSequenceRange, merge_intervals


class RegexNode:
    """Base immutable node for byte-level regular expressions."""

    def is_nullable(self) -> bool:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class EmptySet(RegexNode):
    """Language accepting zero strings (emptyset)."""

    def is_nullable(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class Epsilon(RegexNode):
    """Language accepting only the empty byte string b''."""

    def is_nullable(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class ByteClass(RegexNode):
    """Disjoint sorted union of closed byte intervals [(lo, hi), ...] with 0 <= lo <= hi <= 255."""

    ranges: tuple[tuple[int, int], ...]

    def is_nullable(self) -> bool:
        return False

    def matches_byte(self, b: int) -> bool:
        for lo, hi in self.ranges:
            if lo <= b <= hi:
                return True
            if b < lo:
                return False
        return False


@dataclass(frozen=True, slots=True)
class Concat(RegexNode):
    """Ordered concatenation r_1 . r_2 ... r_k (k >= 2)."""

    parts: tuple[RegexNode, ...]

    def is_nullable(self) -> bool:
        return all(p.is_nullable() for p in self.parts)


@dataclass(frozen=True, slots=True)
class Union(RegexNode):
    """Set union r_1 | r_2 | ... | r_k (k >= 2)."""

    options: tuple[RegexNode, ...]

    def is_nullable(self) -> bool:
        return any(o.is_nullable() for o in self.options)


@dataclass(frozen=True, slots=True)
class Star(RegexNode):
    """Kleene closure r*."""

    child: RegexNode

    def is_nullable(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class Repeat(RegexNode):
    """Bounded quantifier r{min_rep, max_rep} where max_rep=None means unbounded."""

    child: RegexNode
    min_rep: int
    max_rep: int | None

    def is_nullable(self) -> bool:
        return self.min_rep == 0 or self.child.is_nullable()


@dataclass(frozen=True, slots=True)
class Intersect(RegexNode):
    """Extended regular expression intersection r_1 & r_2 (compiled via DFA product)."""

    left: RegexNode
    right: RegexNode

    def is_nullable(self) -> bool:
        return self.left.is_nullable() and self.right.is_nullable()


@dataclass(frozen=True, slots=True)
class Complement(RegexNode):
    """Extended regular expression byte-level or UTF-8 complement ~r (compiled via DFA complement)."""

    child: RegexNode
    utf8_only: bool = True

    def is_nullable(self) -> bool:
        return not self.child.is_nullable()


EMPTY_SET = EmptySet()
EPSILON = Epsilon()
ANY_BYTE = ByteClass(((0, 255),))


def make_byte_class(intervals: Iterable[tuple[int, int]]) -> RegexNode:
    clamped = [(max(0, lo), min(255, hi)) for lo, hi in intervals if max(0, lo) <= min(255, hi)]
    merged = merge_intervals(clamped)
    if not merged:
        return EMPTY_SET
    return ByteClass(tuple(merged))


def make_literal_bytes(data: bytes) -> RegexNode:
    if not data:
        return EPSILON
    if len(data) == 1:
        b = data[0]
        return ByteClass(((b, b),))
    return make_concat([ByteClass(((b, b),)) for b in data])


def make_concat(parts: Sequence[RegexNode]) -> RegexNode:
    flat: list[RegexNode] = []
    for p in parts:
        if isinstance(p, EmptySet):
            return EMPTY_SET
        if isinstance(p, Epsilon):
            continue
        if isinstance(p, Concat):
            flat.extend(p.parts)
        else:
            flat.append(p)
    if not flat:
        return EPSILON
    if len(flat) == 1:
        return flat[0]
    return Concat(tuple(flat))


def make_union(options: Sequence[RegexNode]) -> RegexNode:
    flat: list[RegexNode] = []
    byte_intervals: list[tuple[int, int]] = []
    seen: set[RegexNode] = set()

    def _collect(node: RegexNode) -> None:
        if isinstance(node, EmptySet):
            return
        if isinstance(node, Union):
            for sub in node.options:
                _collect(sub)
            return
        if isinstance(node, ByteClass):
            byte_intervals.extend(node.ranges)
            return
        if node not in seen:
            seen.add(node)
            flat.append(node)

    for opt in options:
        _collect(opt)

    if byte_intervals:
        bc = make_byte_class(byte_intervals)
        if not isinstance(bc, EmptySet) and bc not in seen:
            flat.insert(0, bc)

    if not flat:
        return EMPTY_SET
    if len(flat) == 1:
        return flat[0]
    return Union(tuple(flat))


def make_star(child: RegexNode) -> RegexNode:
    if isinstance(child, (EmptySet, Epsilon)):
        return EPSILON
    if isinstance(child, Star):
        return child
    return Star(child)


def make_repeat(child: RegexNode, min_rep: int, max_rep: int | None) -> RegexNode:
    if min_rep < 0 or (max_rep is not None and max_rep < min_rep):
        raise ValueError(f"Invalid repeat bounds {{{min_rep},{max_rep}}}")
    if max_rep == 0:
        return EPSILON
    if isinstance(child, Epsilon):
        return EPSILON
    if isinstance(child, EmptySet):
        return EPSILON if min_rep == 0 else EMPTY_SET
    if min_rep == 0 and max_rep is None:
        return make_star(child)
    if min_rep == 1 and max_rep == 1:
        return child
    return Repeat(child=child, min_rep=min_rep, max_rep=max_rep)


def sequences_to_regex_ast(sequences: Sequence[ByteSequenceRange]) -> RegexNode:
    """Convert a list of byte-range sequences (e.g., UTF-8 or bounded integers) into a RegexNode."""
    branches: list[RegexNode] = []
    for seq in sequences:
        parts = [make_byte_class([pair]) for pair in seq]
        branches.append(make_concat(parts))
    return make_union(branches)
