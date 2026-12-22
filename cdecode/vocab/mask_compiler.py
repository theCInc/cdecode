"""Adaptive Vocabulary Mask Compiler intersecting ByteDFAs/PDAs with Euler-ordered Tries."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

from cdecode.automata.dfa import DEAD_STATE
from cdecode.core.bitset import VocabBitset
from cdecode.core.types import GrammarConstraint, TokenizerProtocol
from cdecode.vocab.trie import TrieNode, VocabularyTrie


@dataclass(slots=True)
class MaskCompileMetrics:
    """Cumulative runtime telemetry for a MaskCompiler instance."""

    cache_hits: int = 0
    cache_misses: int = 0
    subtree_fast_paths: int = 0
    nodes_visited: int = 0
    total_compile_us: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return (self.cache_hits / total) if total > 0 else 0.0


class MaskCompiler:
    """Compiles and caches valid-token `VocabBitset` masks for grammar states.

    Combines three speedups:
      1. **State-ID Memoization**: recurring grammar states (such as TCO array/object loops)
         hit `_mask_cache[state]` in ~100 nanoseconds.
      2. **Active-Byte Branch Pruning**: at each trie node, only child edges in
         `grammar.valid_next_bytes(state)` are explored, pruning dead token prefixes immediately.
      3. **Euler-Tour Universal-Sink Fast-Path**: whenever `grammar` enters a universal byte
         sink state (e.g., unconstrained interior or `.*` tail), the entire remaining trie
         subtree `[node.euler_in, node.euler_out)` is enabled in a single O(1) bit-shift.
    """

    def __init__(
        self,
        constraint: GrammarConstraint,
        trie: VocabularyTrie,
        *,
        max_cache_entries: int = 65_536,
    ) -> None:
        self.constraint = constraint
        self.trie = trie
        self.max_cache_entries = max_cache_entries
        self._mask_cache: dict[Any, VocabBitset] = {}
        self._token_step_cache: dict[tuple[Any, int], Any] = {}
        self._lock = threading.RLock()
        self.metrics = MaskCompileMetrics()
        self._has_universal_check = hasattr(constraint, "is_universal_byte_sink")
        self._has_self_loop_mask = hasattr(constraint, "self_loop_byte_mask")

    @classmethod
    def from_tokenizer(
        cls,
        constraint: GrammarConstraint,
        tokenizer: TokenizerProtocol,
        *,
        excluded_token_ids: frozenset[int] = frozenset(),
    ) -> MaskCompiler:
        trie = VocabularyTrie.from_tokenizer(tokenizer, excluded_token_ids=excluded_token_ids)
        return cls(constraint, trie)

    def valid_token_mask(self, state: Any) -> tuple[VocabBitset, float]:
        """Return `(valid_vocab_bitset, compile_latency_microseconds)` for `state`."""
        with self._lock:
            cached = self._mask_cache.get(state)
            if cached is not None:
                self.metrics.cache_hits += 1
                return cached, 0.0

            t0 = time.perf_counter()
            self.metrics.cache_misses += 1

            if self.constraint.is_dead(state):
                empty = VocabBitset.empty(self.trie.vocab_size)
                elapsed_us = (time.perf_counter() - t0) * 1e6
                self.metrics.total_compile_us += elapsed_us
                return empty, elapsed_us

            include_eos = self.constraint.is_accepting(state)
            euler_bits = self._walk_trie(self.trie.root, state)
            bitset = self.trie.euler_bits_to_vocab_bitset(euler_bits, include_eos=include_eos)

            if len(self._mask_cache) < self.max_cache_entries:
                self._mask_cache[state] = bitset

            elapsed_us = (time.perf_counter() - t0) * 1e6
            self.metrics.total_compile_us += elapsed_us
            return bitset, elapsed_us

    def _walk_trie(self, root: TrieNode, start_state: Any) -> int:
        constraint = self.constraint
        has_univ = self._has_universal_check
        euler_bits = 0
        nodes_visited = 0
        fast_paths = 0

        if has_univ and constraint.is_universal_byte_sink(start_state):  # type: ignore[attr-defined]
            self.metrics.subtree_fast_paths += 1
            return (1 << self.trie.euler_size) - 1

        stack: list[tuple[TrieNode, Any]] = [(root, start_state)]
        while stack:
            node, q = stack.pop()
            nodes_visited += 1
            if not node.children:
                continue

            valid_bytes = constraint.valid_next_bytes(q)
            if not valid_bytes:
                continue

            # Iterate smaller of node.children and valid_bytes
            if len(node.children) <= len(valid_bytes):
                candidate_items = [
                    (b, child) for b, child in node.children.items() if b in valid_bytes
                ]
            else:
                candidate_items = [
                    (b, node.children[b]) for b in valid_bytes if b in node.children
                ]

            for _, child in candidate_items:
                edge = child.edge_bytes
                nxt_q = q
                alive = True
                for b_step in edge:
                    nxt_q = constraint.advance_byte(nxt_q, b_step)
                    if constraint.is_dead(nxt_q):
                        alive = False
                        break
                if not alive:
                    continue

                if (has_univ and constraint.is_universal_byte_sink(nxt_q)) or (  # type: ignore[attr-defined]
                    self._has_self_loop_mask
                    and child.euler_out > child.euler_in
                    and (child.subtree_byte_mask & ~constraint.self_loop_byte_mask(nxt_q)) == 0  # type: ignore[attr-defined]
                ):
                    span = child.euler_out - child.euler_in
                    if span > 0:
                        euler_bits |= ((1 << span) - 1) << child.euler_in
                    fast_paths += 1
                    continue

                if child.token_ids:
                    cnt = len(child.token_ids)
                    euler_bits |= ((1 << cnt) - 1) << child.euler_in

                if child.children:
                    stack.append((child, nxt_q))

        self.metrics.nodes_visited += nodes_visited
        self.metrics.subtree_fast_paths += fast_paths
        return euler_bits

    def advance_token(self, state: Any, token_id: int) -> Any:
        """Advance `constraint` across all bytes of `token_id` with O(1) transition caching."""
        with self._lock:
            if token_id == self.trie.eos_token_id:
                return state if self.constraint.is_accepting(state) else DEAD_STATE
            key = (state, token_id)
            cached = self._token_step_cache.get(key)
            if cached is not None:
                return cached
            t_bytes = self.trie.token_bytes(token_id)
            nxt = self.constraint.advance_bytes(state, t_bytes)
            if len(self._token_step_cache) < self.max_cache_entries * 4:
                self._token_step_cache[key] = nxt
            return nxt

    def compute_jump_forward_tokens(
        self,
        state: Any,
        *,
        max_bytes: int = 64,
        avoid_boundary_split: bool = True,
    ) -> tuple[list[int], Any]:
        """Fuse deterministic forced grammar bytes into vocabulary tokens without sampling calls.

        When `avoid_boundary_split=True`, withholds the final forced token if its bytes form a
        strict prefix of a longer vocabulary token that could legitimately continue across the
        upcoming branching byte, avoiding subword tokenization skew at decision boundaries.
        """
        forced = self.constraint.forced_bytes(state, max_len=max_bytes)
        if not forced:
            return [], state

        tokens: list[int] = []
        spans: list[bytes] = []
        pos = 0
        n = len(forced)
        while pos < n:
            tid, matched_len = self.trie.longest_prefix_token(forced[pos:])
            if tid is None or matched_len <= 0:
                break
            tokens.append(tid)
            spans.append(forced[pos : pos + matched_len])
            pos += matched_len

        if not tokens:
            return [], state

        if avoid_boundary_split:
            # Pop trailing token if it matched right up to the branch point `pos == n`
            # AND could merge into a longer BPE token with a valid next branching byte!
            if pos == n and self.trie.has_strict_super_token(spans[-1]):
                tokens.pop()
                spans.pop()

        cur = state
        for tid in tokens:
            cur = self.advance_token(cur, tid)
        return tokens, cur

    def brute_force_reference_mask(self, state: Any) -> VocabBitset:
        """Exact O(|V| * L) per-token simulation oracle used to verify Euler-trie masks in tests."""
        if self.constraint.is_dead(state):
            return VocabBitset.empty(self.trie.vocab_size)
        valid_ids: list[int] = []
        if self.constraint.is_accepting(state) and 0 <= self.trie.eos_token_id < self.trie.vocab_size:
            valid_ids.append(self.trie.eos_token_id)

        for tid in range(self.trie.vocab_size):
            if tid in self.trie.excluded_token_ids:
                continue
            b_seq = self.trie.token_bytes(tid)
            if not b_seq:
                continue
            nxt = self.constraint.advance_bytes(state, b_seq)
            if not self.constraint.is_dead(nxt):
                valid_ids.append(tid)
        return VocabBitset.from_token_ids(self.trie.vocab_size, valid_ids)
