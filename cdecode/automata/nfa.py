"""Thompson byte-interval NFA and disjoint byte-minterm alphabet partitioner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from cdecode.automata.regex_ast import (
    ByteClass,
    Concat,
    EmptySet,
    Epsilon,
    RegexNode,
    Repeat,
    Star,
    Union,
)


@dataclass(slots=True)
class ByteNFA:
    """Non-deterministic finite automaton over closed byte intervals [lo, hi] in 0..255."""

    num_states: int = 0
    start_state: int = 0
    accept_states: set[int] = field(default_factory=set)
    eps_edges: list[list[int]] = field(default_factory=list)
    range_edges: list[list[tuple[int, int, int]]] = field(default_factory=list)

    def new_state(self) -> int:
        sid = self.num_states
        self.num_states += 1
        self.eps_edges.append([])
        self.range_edges.append([])
        return sid

    def add_epsilon(self, src: int, dst: int) -> None:
        self.eps_edges[src].append(dst)

    def add_range(self, src: int, lo: int, hi: int, dst: int) -> None:
        if lo <= hi:
            self.range_edges[src].append((lo, hi, dst))

    def epsilon_closure(self, states: Sequence[int] | frozenset[int]) -> frozenset[int]:
        visited = set(states)
        stack = list(states)
        eps = self.eps_edges
        while stack:
            s = stack.pop()
            for nxt in eps[s]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return frozenset(visited)

    def compute_minterms(self) -> tuple[list[tuple[int, int]], list[int]]:
        """Partition 0..255 into minimal disjoint byte equivalence classes [lo, hi].

        Returns:
          - `minterms`: sorted list of disjoint intervals [(lo, hi), ...] covering 0..255
          - `byte_to_class`: length-256 lookup mapping each byte b -> minterm index c
        """
        boundaries: set[int] = {0, 256}
        for edge_list in self.range_edges:
            for lo, hi, _ in edge_list:
                boundaries.add(lo)
                boundaries.add(hi + 1)

        sorted_b = sorted(boundaries)
        minterms: list[tuple[int, int]] = []
        byte_to_class = [0] * 256
        for idx in range(len(sorted_b) - 1):
            lo = sorted_b[idx]
            hi = sorted_b[idx + 1] - 1
            minterms.append((lo, hi))
            for b in range(lo, hi + 1):
                byte_to_class[b] = idx
        return minterms, byte_to_class


def build_thompson_nfa(node: RegexNode) -> ByteNFA:
    """Compile a basic (non-Intersect / non-Complement) RegexNode into a ByteNFA."""
    nfa = ByteNFA()

    def _compile(ast_node: RegexNode) -> tuple[int, int]:
        if isinstance(ast_node, EmptySet):
            s = nfa.new_state()
            e = nfa.new_state()
            return s, e

        if isinstance(ast_node, Epsilon):
            s = nfa.new_state()
            e = nfa.new_state()
            nfa.add_epsilon(s, e)
            return s, e

        if isinstance(ast_node, ByteClass):
            s = nfa.new_state()
            e = nfa.new_state()
            for lo, hi in ast_node.ranges:
                nfa.add_range(s, lo, hi, e)
            return s, e

        if isinstance(ast_node, Concat):
            first_s, prev_e = _compile(ast_node.parts[0])
            for part in ast_node.parts[1:]:
                nxt_s, nxt_e = _compile(part)
                nfa.add_epsilon(prev_e, nxt_s)
                prev_e = nxt_e
            return first_s, prev_e

        if isinstance(ast_node, Union):
            s = nfa.new_state()
            e = nfa.new_state()
            for opt in ast_node.options:
                opt_s, opt_e = _compile(opt)
                nfa.add_epsilon(s, opt_s)
                nfa.add_epsilon(opt_e, e)
            return s, e

        if isinstance(ast_node, Star):
            s = nfa.new_state()
            e = nfa.new_state()
            cs, ce = _compile(ast_node.child)
            nfa.add_epsilon(s, e)
            nfa.add_epsilon(s, cs)
            nfa.add_epsilon(ce, cs)
            nfa.add_epsilon(ce, e)
            return s, e

        if isinstance(ast_node, Repeat):
            if ast_node.max_rep == 0:
                s = nfa.new_state()
                e = nfa.new_state()
                nfa.add_epsilon(s, e)
                return s, e

            s = nfa.new_state()
            cursor = s
            # Required min_rep copies
            for _ in range(ast_node.min_rep):
                cs, ce = _compile(ast_node.child)
                nfa.add_epsilon(cursor, cs)
                cursor = ce

            if ast_node.max_rep is None:
                # Trailing Kleene star
                star_e = nfa.new_state()
                cs, ce = _compile(ast_node.child)
                nfa.add_epsilon(cursor, star_e)
                nfa.add_epsilon(cursor, cs)
                nfa.add_epsilon(ce, cs)
                nfa.add_epsilon(ce, star_e)
                return s, star_e

            rem = ast_node.max_rep - ast_node.min_rep
            if rem == 0:
                return s, cursor

            final_e = nfa.new_state()
            nfa.add_epsilon(cursor, final_e)
            for _ in range(rem):
                cs, ce = _compile(ast_node.child)
                nfa.add_epsilon(cursor, cs)
                nfa.add_epsilon(ce, final_e)
                cursor = ce
            return s, final_e

        raise TypeError(f"Extended AST node {type(ast_node).__name__} must be compiled via DFA algebra")

    start, accept = _compile(node)
    nfa.start_state = start
    nfa.accept_states = {accept}
    return nfa
