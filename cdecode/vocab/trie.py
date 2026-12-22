"""Euler-tour ordered Byte-Level Radix/Prefix Trie for O(1) subtree vocabulary masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from cdecode.core.bitset import VocabBitset
from cdecode.core.types import TokenizerProtocol


@dataclass(slots=True)
class TrieNode:
    """Node in a compressed byte-edge vocabulary trie with Euler-tour interval bounds."""

    edge_bytes: bytes = b""
    token_ids: tuple[int, ...] = ()
    children: dict[int, TrieNode] = field(default_factory=dict)
    euler_in: int = 0
    euler_out: int = 0
    subtree_byte_mask: int = 0


class VocabularyTrie:
    """Radix-compressed byte trie over a tokenizer vocabulary with 8-bit LUT bitset remapping.

    Assigns every token occurrence in DFS order a contiguous index in `[0, num_indexed_tokens)`,
    recording `[euler_in, euler_out)` on each `TrieNode`. Setting an entire trie subtree
    takes a single big-int shift (`set_range(euler_in, euler_out)`), and remapping from
    Euler order back to native token IDs uses a precomputed 256-entry byte-chunk lookup table.
    """

    def __init__(
        self,
        vocab_bytes: Mapping[int, bytes],
        *,
        vocab_size: int,
        eos_token_id: int,
        excluded_token_ids: frozenset[int] = frozenset(),
    ) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.excluded_token_ids = excluded_token_ids | {eos_token_id}
        self._token_to_bytes: dict[int, bytes] = dict(vocab_bytes)
        self.empty_token_ids: tuple[int, ...] = ()

        # 1. Build uncompressed character trie first, then compress single-child chains
        raw_root: dict[str, object] = {"tids": [], "kids": {}}
        empty_tids: list[int] = []

        for tid in sorted(vocab_bytes.keys()):
            if tid in self.excluded_token_ids or not (0 <= tid < vocab_size):
                continue
            b_seq = vocab_bytes[tid]
            if not b_seq:
                empty_tids.append(tid)
                continue
            cur = raw_root
            for b in b_seq:
                kids = cur["kids"]  # type: ignore[index]
                nxt = kids.get(b)  # type: ignore[union-attr]
                if nxt is None:
                    nxt = {"tids": [], "kids": {}}
                    kids[b] = nxt  # type: ignore[index]
                cur = nxt
            cur["tids"].append(tid)  # type: ignore[union-attr]

        self.empty_token_ids = tuple(empty_tids)
        self.root: TrieNode = self._compress_node(b"", raw_root)

        # 2. Euler-tour DFS numbering over leaf/interior token IDs
        euler_order: list[int] = []
        self._assign_euler(self.root, euler_order)
        self.euler_size = len(euler_order)
        self.euler_to_vocab_id: tuple[int, ...] = tuple(euler_order)

        # 3. Precompute 8-bit chunk LUT: _chunk_lut[c][byte_mask] -> native vocab bit-int
        num_chunks = (self.euler_size + 7) // 8
        chunk_lut: list[tuple[int, ...]] = []
        for c in range(num_chunks):
            base = c * 8
            width = min(8, self.euler_size - base)
            single_bits = [1 << euler_order[base + k] for k in range(width)]
            table = [0] * 256
            for mask in range(1, 1 << width):
                lsb = mask & -mask
                bit_pos = lsb.bit_length() - 1
                table[mask] = table[mask ^ lsb] | single_bits[bit_pos]
            chunk_lut.append(tuple(table))
        self._chunk_lut: tuple[tuple[int, ...], ...] = tuple(chunk_lut)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: TokenizerProtocol,
        *,
        excluded_token_ids: frozenset[int] = frozenset(),
    ) -> VocabularyTrie:
        return cls(
            tokenizer.vocab_bytes_map(),
            vocab_size=tokenizer.vocab_size,
            eos_token_id=tokenizer.eos_token_id,
            excluded_token_ids=excluded_token_ids,
        )

    def _compress_node(self, edge: bytes, raw: dict[str, object]) -> TrieNode:
        cur_edge = bytearray(edge)
        cur = raw
        # Merge linear chains with no intermediate tokens and exactly 1 child
        while cur_edge and not cur["tids"] and len(cur["kids"]) == 1:  # type: ignore[arg-type]
            only_b, only_child = next(iter(cur["kids"].items()))  # type: ignore[union-attr]
            cur_edge.append(only_b)
            cur = only_child

        node = TrieNode(
            edge_bytes=bytes(cur_edge),
            token_ids=tuple(cur["tids"]),  # type: ignore[arg-type]
        )
        for b in sorted(cur["kids"].keys()):  # type: ignore[union-attr]
            child_raw = cur["kids"][b]  # type: ignore[index]
            node.children[b] = self._compress_node(bytes([b]), child_raw)
        return node

    def _assign_euler(self, node: TrieNode, order: list[int]) -> int:
        node.euler_in = len(order)
        for tid in node.token_ids:
            order.append(tid)
        descendant_bytes = 0
        for b in sorted(node.children.keys()):
            child = node.children[b]
            edge_mask = 0
            for eb in child.edge_bytes:
                edge_mask |= 1 << eb
            child_sub = self._assign_euler(child, order)
            descendant_bytes |= edge_mask | child_sub
        node.euler_out = len(order)
        node.subtree_byte_mask = descendant_bytes
        return descendant_bytes

    def euler_bits_to_vocab_bitset(self, euler_bits: int, *, include_eos: bool = False) -> VocabBitset:
        """Convert an Euler-ordered integer bitmask to native vocabulary ID space via 8-bit LUTs."""
        native_bits = 0
        if euler_bits:
            n_bytes = (euler_bits.bit_length() + 7) // 8
            raw_bytes = euler_bits.to_bytes(n_bytes, byteorder="little", signed=False)
            lut = self._chunk_lut
            limit = min(n_bytes, len(lut))
            for idx in range(limit):
                b_val = raw_bytes[idx]
                if b_val:
                    native_bits |= lut[idx][b_val]
        if include_eos and 0 <= self.eos_token_id < self.vocab_size:
            native_bits |= 1 << self.eos_token_id
        return VocabBitset(self.vocab_size, native_bits)

    def token_bytes(self, token_id: int) -> bytes:
        return self._token_to_bytes.get(token_id, b"")

    def longest_prefix_token(self, data: bytes) -> tuple[int | None, int]:
        """Find the longest single vocabulary token matching a non-empty prefix of `data`.

        Returns `(token_id, matched_byte_len)` or `(None, 0)` if no token matches.
        """
        if not data:
            return None, 0

        cur = self.root
        pos = 0
        best_tid: int | None = None
        best_len = 0
        n = len(data)

        while pos < n:
            first_b = data[pos]
            child = cur.children.get(first_b)
            if child is None:
                break
            edge = child.edge_bytes
            m = len(edge)
            if pos + m > n or data[pos : pos + m] != edge:
                break
            pos += m
            if child.token_ids:
                best_tid = child.token_ids[0]
                best_len = pos
            cur = child

        return best_tid, best_len

    def has_strict_super_token(self, prefix: bytes) -> bool:
        """Return True if `prefix` is a strict byte prefix of at least one longer token in the trie."""
        if not prefix:
            return bool(self.root.children)
        cur = self.root
        pos = 0
        n = len(prefix)
        while pos < n:
            child = cur.children.get(prefix[pos])
            if child is None:
                return False
            edge = child.edge_bytes
            m = len(edge)
            rem = n - pos
            if rem < m:
                return edge[:rem] == prefix[pos:]
            if edge != prefix[pos : pos + m]:
                return False
            pos += m
            cur = child
        return bool(cur.children)

    def tokens_starting_with_or_prefix_of(self, target_prefix: bytes) -> VocabBitset:
        """Return all tokens `t` whose bytes `b` are compatible with `target_prefix`:
        either `b` is a non-empty prefix of `target_prefix`, or `b.startswith(target_prefix)`.
        Used during prompt token healing!
        """
        if not target_prefix:
            return self.euler_bits_to_vocab_bitset((1 << self.euler_size) - 1)

        euler_bits = 0
        cur = self.root
        pos = 0
        n = len(target_prefix)

        while pos < n:
            child = cur.children.get(target_prefix[pos])
            if child is None:
                return self.euler_bits_to_vocab_bitset(euler_bits)
            edge = child.edge_bytes
            m = len(edge)
            rem = n - pos
            if rem < m:
                if edge[:rem] == target_prefix[pos:]:
                    span = child.euler_out - child.euler_in
                    if span > 0:
                        euler_bits |= ((1 << span) - 1) << child.euler_in
                return self.euler_bits_to_vocab_bitset(euler_bits)
            if edge != target_prefix[pos : pos + m]:
                return self.euler_bits_to_vocab_bitset(euler_bits)
            pos += m
            if pos < n and child.token_ids:
                # `child` is a strict prefix of `target_prefix`
                count_here = len(child.token_ids)
                euler_bits |= ((1 << count_here) - 1) << child.euler_in
            cur = child

        # Now `pos == n`: every token at or below `cur` starts with `target_prefix`!
        span = cur.euler_out - cur.euler_in
        if span > 0:
            euler_bits |= ((1 << span) - 1) << cur.euler_in
        return self.euler_bits_to_vocab_bitset(euler_bits)
