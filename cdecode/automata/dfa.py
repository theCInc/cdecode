"""Hopcroft-minimized byte-level deterministic finite automata and boolean language algebra."""

from __future__ import annotations

from array import array
from collections import deque
from typing import Iterable, Sequence

from cdecode.automata.nfa import ByteNFA, build_thompson_nfa
from cdecode.automata.regex_ast import (
    Complement,
    Concat,
    EmptySet,
    Epsilon,
    Intersect,
    RegexNode,
    Repeat,
    Star,
    Union,
    sequences_to_regex_ast,
)
from cdecode.automata.regex_parser import parse_regex
from cdecode.automata.utf8 import MAX_UNICODE_CP, compile_integer_range_sequences, unicode_ranges_to_utf8_sequences

DEAD_STATE = -1


class ByteDFA:
    """Pruned, Hopcroft-minimized deterministic finite automaton over bytes 0..255.

    Invariants maintained after `_prune_and_minimize`:
      1. `DEAD_STATE = -1` represents all non-co-reachable configurations.
      2. If `num_states == 0` (`start_state == -1`), the accepted language is empty.
      3. Every live state `0 <= q < num_states` is BOTH reachable from `start_state`
         AND co-reachable to at least one state in `accept_states`! Therefore, during
         autoregressive token masking, `advance_byte(q, b) != -1` guarantees that a
         valid completion string exists without any runtime lookahead search.
      4. `transitions` is a flat C-backed `array('i')` of length `num_states * 256`
         allowing O(1) byte stepping via `transitions[(q << 8) | b]`.
    """

    __slots__ = (
        "num_states",
        "start_state",
        "accept_states",
        "transitions",
        "_valid_bytes_cache",
        "_universal_states",
        "_self_loop_masks",
    )

    def __init__(
        self,
        num_states: int,
        start_state: int,
        accept_states: frozenset[int],
        transitions: array,
    ) -> None:
        self.num_states = num_states
        self.start_state = start_state
        self.accept_states = accept_states
        self.transitions = transitions
        self._valid_bytes_cache: dict[int, frozenset[int]] = {}
        self._self_loop_masks: tuple[int, ...] = self._compute_self_loop_masks()
        self._universal_states: frozenset[int] = frozenset(
            q for q in self.accept_states if self._self_loop_masks[q] == ((1 << 256) - 1)
        )

    def _compute_self_loop_masks(self) -> tuple[int, ...]:
        """For each live state q, compute a 256-bit mask of bytes b where delta(q, b) == q."""
        masks: list[int] = []
        tr = self.transitions
        for q in range(self.num_states):
            base = q << 8
            m = 0
            for b in range(256):
                if tr[base + b] == q:
                    m |= 1 << b
            masks.append(m)
        return tuple(masks)

    def self_loop_byte_mask(self, state: int) -> int:
        """Return 256-bit integer mask of bytes `b` that self-loop `advance_byte(state, b) == state`."""
        if 0 <= state < self.num_states:
            return self._self_loop_masks[state]
        return 0

    @classmethod
    def empty_language(cls) -> ByteDFA:
        return cls(0, DEAD_STATE, frozenset(), array("i"))

    @classmethod
    def epsilon_language(cls) -> ByteDFA:
        tr = array("i", [DEAD_STATE] * 256)
        return cls(1, 0, frozenset({0}), tr)

    @classmethod
    def universal_bytes_language(cls) -> ByteDFA:
        tr = array("i", [0] * 256)
        return cls(1, 0, frozenset({0}), tr)

    @classmethod
    def universal_utf8_language(cls) -> ByteDFA:
        single_cp = sequences_to_regex_ast(unicode_ranges_to_utf8_sequences([(0, MAX_UNICODE_CP)]))
        return compile_ast_to_dfa(Star(single_cp))

    # --- GrammarConstraint Protocol ---

    def initial_state(self) -> int:
        return self.start_state

    def is_empty(self) -> bool:
        return self.start_state == DEAD_STATE or self.num_states == 0

    def is_accepting(self, state: int) -> bool:
        return state in self.accept_states

    def is_dead(self, state: int) -> bool:
        return state < 0 or state >= self.num_states

    def is_universal_byte_sink(self, state: int) -> bool:
        """True if `state` accepts b'' and loops to itself on every byte 0..255."""
        return state in self._universal_states

    def advance_byte(self, state: int, byte_val: int) -> int:
        if state < 0 or state >= self.num_states:
            return DEAD_STATE
        return self.transitions[(state << 8) + byte_val]

    def advance_bytes(self, state: int, data: bytes) -> int:
        q = state
        if q < 0 or q >= self.num_states:
            return DEAD_STATE
        tr = self.transitions
        for b in data:
            q = tr[(q << 8) + b]
            if q < 0:
                return DEAD_STATE
        return q

    def accepts(self, data: bytes | str) -> bool:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        end = self.advance_bytes(self.start_state, raw)
        return end in self.accept_states

    def valid_next_bytes(self, state: int) -> frozenset[int]:
        if state < 0 or state >= self.num_states:
            return frozenset()
        cached = self._valid_bytes_cache.get(state)
        if cached is not None:
            return cached
        tr = self.transitions
        base = state << 8
        valid = frozenset(b for b in range(256) if tr[base + b] >= 0)
        self._valid_bytes_cache[state] = valid
        return valid

    def forced_bytes(self, state: int, max_len: int = 64) -> bytes:
        """Return deterministic continuation bytes from `state` while out-degree == 1 and not accepting.

        We stop at accepting states unless out-degree == 0 so we never skip a legitimate
        early end-of-input choice (e.g., `"1"` vs `"10"`).
        """
        if state < 0 or state >= self.num_states:
            return b""
        out = bytearray()
        q = state
        visited: set[int] = set()
        while len(out) < max_len and q not in visited and q not in self.accept_states:
            visited.add(q)
            valid = self.valid_next_bytes(q)
            if len(valid) != 1:
                break
            only_b = next(iter(valid))
            out.append(only_b)
            q = self.transitions[(q << 8) + only_b]
        return bytes(out)

    def shortest_witness(self, from_state: int | None = None) -> bytes | None:
        """Find the lexicographically shortest byte sequence accepted from `from_state` via BFS."""
        start = self.start_state if from_state is None else from_state
        if start < 0 or start >= self.num_states:
            return None
        if start in self.accept_states:
            return b""

        parent: dict[int, tuple[int, int]] = {}
        visited = {start}
        queue: deque[int] = deque([start])
        tr = self.transitions

        while queue:
            q = queue.popleft()
            base = q << 8
            for b in range(256):
                nxt = tr[base + b]
                if nxt >= 0 and nxt not in visited:
                    parent[nxt] = (q, b)
                    if nxt in self.accept_states:
                        path = bytearray()
                        cur = nxt
                        while cur != start:
                            prev, byte_taken = parent[cur]
                            path.append(byte_taken)
                            cur = prev
                        path.reverse()
                        return bytes(path)
                    visited.add(nxt)
                    queue.append(nxt)
        return None

    # --- Boolean Set Algebra ---

    def complement(self, *, utf8_only: bool = True) -> ByteDFA:
        """Return the language complement Sigma* \\ L(self) (or UTF8* \\ L(self) when utf8_only=True)."""
        if utf8_only:
            return ByteDFA.universal_utf8_language().difference(self)
        # Complete the DFA with an explicit sink state `sink = num_states`
        n_total = self.num_states + 1
        sink = self.num_states
        start = sink if self.start_state < 0 else self.start_state
        tr = array("i", [sink] * (n_total * 256))
        for q in range(self.num_states):
            base = q << 8
            for b in range(256):
                nxt = self.transitions[base + b]
                tr[base + b] = sink if nxt < 0 else nxt
        comp_accept = frozenset(q for q in range(n_total) if q not in self.accept_states)
        return _prune_and_minimize_raw_dfa(n_total, start, comp_accept, tr)

    def intersect(self, other: ByteDFA) -> ByteDFA:
        if self.is_empty() or other.is_empty():
            return ByteDFA.empty_language()
        return _product_dfa(self, other, mode="intersect")

    def union(self, other: ByteDFA) -> ByteDFA:
        if self.is_empty():
            return other
        if other.is_empty():
            return self
        return _product_dfa(self, other, mode="union")

    def difference(self, other: ByteDFA) -> ByteDFA:
        if self.is_empty():
            return ByteDFA.empty_language()
        if other.is_empty():
            return self
        return _product_dfa(self, other, mode="difference")

    def is_subset_of(self, other: ByteDFA) -> bool:
        """Exact language inclusion check L(self) <= L(other) via emptiness of L(self) \\ L(other)."""
        return self.difference(other).is_empty()

    def equals_language(self, other: ByteDFA) -> bool:
        """Exact formal language equivalence L(self) == L(other)."""
        return self.difference(other).is_empty() and other.difference(self).is_empty()

    def __repr__(self) -> str:
        return f"ByteDFA(states={self.num_states}, accepts={len(self.accept_states)})"


def _compute_dfa_minterms(num_states: int, transitions: array) -> tuple[list[int], list[int]]:
    """Collapse 256 byte columns into identical transition-column equivalence classes."""
    col_to_class: dict[tuple[int, ...], int] = {}
    rep_bytes: list[int] = []
    byte_to_class = [0] * 256
    for b in range(256):
        col = tuple(transitions[(q << 8) + b] for q in range(num_states))
        cid = col_to_class.get(col)
        if cid is None:
            cid = len(rep_bytes)
            col_to_class[col] = cid
            rep_bytes.append(b)
        byte_to_class[b] = cid
    return rep_bytes, byte_to_class


def _prune_and_minimize_raw_dfa(
    num_states: int,
    start_state: int,
    accept_states: frozenset[int],
    transitions: array,
) -> ByteDFA:
    """Prune unreachable and dead states, then run Hopcroft's O(K * N log N) minimization."""
    if num_states == 0 or start_state < 0 or not accept_states:
        return ByteDFA.empty_language()

    # 1. Forward reachability from start_state
    forward: set[int] = {start_state}
    q_fwd: deque[int] = deque([start_state])
    rev_adj: list[list[int]] = [[] for _ in range(num_states)]

    while q_fwd:
        u = q_fwd.popleft()
        base = u << 8
        seen_neighbors: set[int] = set()
        for b in range(256):
            v = transitions[base + b]
            if v >= 0:
                if v not in seen_neighbors:
                    seen_neighbors.add(v)
                    rev_adj[v].append(u)
                if v not in forward:
                    forward.add(v)
                    q_fwd.append(v)

    live_accepts = accept_states & forward
    if not live_accepts:
        return ByteDFA.empty_language()

    # 2. Backward co-reachability from live_accepts
    live: set[int] = set(live_accepts)
    q_rev: deque[int] = deque(live_accepts)
    while q_rev:
        v = q_rev.popleft()
        for u in rev_adj[v]:
            if u in forward and u not in live:
                live.add(u)
                q_rev.append(u)

    if start_state not in live:
        return ByteDFA.empty_language()

    # Remap live states to 0..m-1; add explicit temporary sink `m` for total Hopcroft transitions
    live_sorted = sorted(live)
    old_to_live = {old: idx for idx, old in enumerate(live_sorted)}
    m = len(live_sorted)
    sink = m
    total_n = m + 1

    compact_tr = array("i", [sink] * (total_n * 256))
    for old_q, new_q in old_to_live.items():
        old_base = old_q << 8
        new_base = new_q << 8
        for b in range(256):
            nxt_old = transitions[old_base + b]
            nxt_new = old_to_live.get(nxt_old, sink)
            compact_tr[new_base + b] = nxt_new

    new_start = old_to_live[start_state]
    new_accepts = {old_to_live[q] for q in live_accepts}

    # 3. Compress 256 bytes into identical transition columns (minterms)
    rep_bytes, byte_to_class = _compute_dfa_minterms(total_n, compact_tr)
    num_classes = len(rep_bytes)

    # Precompute inverse transitions per minterm: inv[c][target] = list of source states
    inv: list[list[list[int]]] = [[[] for _ in range(total_n)] for _ in range(num_classes)]
    for q in range(total_n):
        base = q << 8
        for cid, rb in enumerate(rep_bytes):
            tgt = compact_tr[base + rb]
            inv[cid][tgt].append(q)

    # 4. Hopcroft's Partition Refinement
    non_accepts = set(range(total_n)) - new_accepts
    partitions: list[set[int]] = [set(new_accepts)]
    if non_accepts:
        partitions.append(non_accepts)

    state_to_block = [0] * total_n
    for bid, block in enumerate(partitions):
        for q in block:
            state_to_block[q] = bid

    worklist: deque[tuple[int, int]] = deque()
    in_worklist: set[tuple[int, int]] = set()
    initial_split_bid = 0 if (len(partitions) == 1 or len(partitions[0]) <= len(partitions[1])) else 1
    for cid in range(num_classes):
        key = (initial_split_bid, cid)
        worklist.append(key)
        in_worklist.add(key)

    while worklist:
        splitter_bid, cid = worklist.popleft()
        in_worklist.discard((splitter_bid, cid))
        splitter_states = list(partitions[splitter_bid])

        # Collect predecessors reaching `splitter` on class `cid`, grouped by current block
        affected_blocks: dict[int, list[int]] = {}
        inv_c = inv[cid]
        for target_q in splitter_states:
            for pred_q in inv_c[target_q]:
                pbid = state_to_block[pred_q]
                lst = affected_blocks.get(pbid)
                if lst is None:
                    affected_blocks[pbid] = [pred_q]
                else:
                    lst.append(pred_q)

        for pbid, hit_states in affected_blocks.items():
            block = partitions[pbid]
            if len(hit_states) == len(block):
                continue  # No split
            hit_set = set(hit_states)
            rem_set = block - hit_set
            # Keep larger piece in place `pbid`, move smaller piece to `new_bid`
            if len(hit_set) > len(rem_set):
                hit_set, rem_set = rem_set, hit_set

            partitions[pbid] = rem_set
            new_bid = len(partitions)
            partitions.append(hit_set)
            for q in hit_set:
                state_to_block[q] = new_bid

            for c2 in range(num_classes):
                if (pbid, c2) in in_worklist:
                    worklist.append((new_bid, c2))
                    in_worklist.add((new_bid, c2))
                else:
                    smaller = new_bid  # hit_set was guaranteed <= rem_set
                    worklist.append((smaller, c2))
                    in_worklist.add((smaller, c2))

    # 5. Drop the sink equivalence block and order states canonically via BFS from start block
    sink_block = state_to_block[sink]
    start_block = state_to_block[new_start]
    if start_block == sink_block:
        return ByteDFA.empty_language()

    block_rep = [next(iter(b)) for b in partitions]
    bfs_order: list[int] = [start_block]
    seen_blocks = {start_block, sink_block}
    q_bfs: deque[int] = deque([start_block])

    while q_bfs:
        bid = q_bfs.popleft()
        rep_q = block_rep[bid]
        base = rep_q << 8
        for rb in rep_bytes:
            nxt_bid = state_to_block[compact_tr[base + rb]]
            if nxt_bid not in seen_blocks:
                seen_blocks.add(nxt_bid)
                bfs_order.append(nxt_bid)
                q_bfs.append(nxt_bid)

    block_to_final = {bid: idx for idx, bid in enumerate(bfs_order)}
    final_n = len(bfs_order)
    final_tr = array("i", [DEAD_STATE] * (final_n * 256))
    final_accepts: set[int] = set()

    for bid, final_q in block_to_final.items():
        rep_q = block_rep[bid]
        if rep_q in new_accepts:
            final_accepts.add(final_q)
        rep_base = rep_q << 8
        out_base = final_q << 8
        class_targets = [
            block_to_final.get(state_to_block[compact_tr[rep_base + rb]], DEAD_STATE)
            for rb in rep_bytes
        ]
        for b in range(256):
            final_tr[out_base + b] = class_targets[byte_to_class[b]]

    return ByteDFA(
        num_states=final_n,
        start_state=0,
        accept_states=frozenset(final_accepts),
        transitions=final_tr,
    )


def _product_dfa(left: ByteDFA, right: ByteDFA, *, mode: str) -> ByteDFA:
    """Lazy reachable cartesian product construction over two ByteDFAs."""
    start_pair = (left.start_state, right.start_state)
    pair_to_id: dict[tuple[int, int], int] = {start_pair: 0}
    pairs: list[tuple[int, int]] = [start_pair]
    rows: list[list[int]] = []
    accepts: set[int] = set()

    # Compress joint minterms across both DFAs for fast inner loop
    col_map: dict[tuple[int, int], int] = {}
    rep_bytes: list[int] = []
    byte_to_cid = [0] * 256
    # Actually per-byte on live states is super fast when using joint column signatures
    left_reps, left_b2c = (
        _compute_dfa_minterms(left.num_states, left.transitions)
        if left.num_states > 0
        else ([0], [0] * 256)
    )
    right_reps, right_b2c = (
        _compute_dfa_minterms(right.num_states, right.transitions)
        if right.num_states > 0
        else ([0], [0] * 256)
    )
    for b in range(256):
        sig = (left_b2c[b], right_b2c[b])
        cid = col_map.get(sig)
        if cid is None:
            cid = len(rep_bytes)
            col_map[sig] = cid
            rep_bytes.append(b)
        byte_to_cid[b] = cid

    ltr = left.transitions
    rtr = right.transitions
    ln = left.num_states
    rn = right.num_states
    lacc = left.accept_states
    racc = right.accept_states

    idx = 0
    while idx < len(pairs):
        q1, q2 = pairs[idx]
        in_l = 0 <= q1 < ln and (q1 in lacc)
        in_r = 0 <= q2 < rn and (q2 in racc)
        if (
            (mode == "intersect" and in_l and in_r)
            or (mode == "union" and (in_l or in_r))
            or (mode == "difference" and in_l and not in_r)
        ):
            accepts.add(idx)

        row_by_cid = [DEAD_STATE] * len(rep_bytes)
        for cid, rb in enumerate(rep_bytes):
            n1 = ltr[(q1 << 8) + rb] if 0 <= q1 < ln else DEAD_STATE
            n2 = rtr[(q2 << 8) + rb] if 0 <= q2 < rn else DEAD_STATE

            if mode == "intersect" and (n1 < 0 or n2 < 0):
                continue
            if mode == "difference" and n1 < 0:
                continue
            if mode == "union" and n1 < 0 and n2 < 0:
                continue

            npair = (n1, n2)
            nid = pair_to_id.get(npair)
            if nid is None:
                nid = len(pairs)
                pair_to_id[npair] = nid
                pairs.append(npair)
            row_by_cid[cid] = nid

        rows.append(row_by_cid)
        idx += 1

    total = len(pairs)
    flat_tr = array("i", [DEAD_STATE] * (total * 256))
    for q, row_by_cid in enumerate(rows):
        base = q << 8
        for b in range(256):
            flat_tr[base + b] = row_by_cid[byte_to_cid[b]]

    return _prune_and_minimize_raw_dfa(total, 0, frozenset(accepts), flat_tr)


def nfa_to_minimized_dfa(nfa: ByteNFA) -> ByteDFA:
    """Determinize a ByteNFA via minterm-compressed subset construction, then minimize."""
    if nfa.num_states == 0 or not nfa.accept_states:
        return ByteDFA.empty_language()

    minterms, byte_to_class = nfa.compute_minterms()
    num_classes = len(minterms)

    # Precompute direct non-epsilon transitions per NFA state and minterm representative byte
    state_class_moves: list[list[list[int]]] = [
        [[] for _ in range(num_classes)] for _ in range(nfa.num_states)
    ]
    for s in range(nfa.num_states):
        for lo, hi, dst in nfa.range_edges[s]:
            for cid, (m_lo, m_hi) in enumerate(minterms):
                if lo <= m_lo and m_hi <= hi:
                    state_class_moves[s][cid].append(dst)

    start_set = nfa.epsilon_closure([nfa.start_state])
    if not start_set:
        return ByteDFA.empty_language()

    subset_to_id: dict[frozenset[int], int] = {start_set: 0}
    subsets: list[frozenset[int]] = [start_set]
    class_rows: list[list[int]] = []
    dfa_accepts: set[int] = set()
    nfa_acc = nfa.accept_states
    eps_cache: dict[frozenset[int], frozenset[int]] = {}

    idx = 0
    while idx < len(subsets):
        cur = subsets[idx]
        if any(s in nfa_acc for s in cur):
            dfa_accepts.add(idx)

        row = [DEAD_STATE] * num_classes
        for cid in range(num_classes):
            raw_targets: set[int] = set()
            for s in cur:
                raw_targets.update(state_class_moves[s][cid])
            if not raw_targets:
                continue
            key = frozenset(raw_targets)
            closed = eps_cache.get(key)
            if closed is None:
                closed = nfa.epsilon_closure(key)
                eps_cache[key] = closed
            did = subset_to_id.get(closed)
            if did is None:
                did = len(subsets)
                subset_to_id[closed] = did
                subsets.append(closed)
            row[cid] = did

        class_rows.append(row)
        idx += 1

    num_dfa = len(subsets)
    flat_tr = array("i", [DEAD_STATE] * (num_dfa * 256))
    for q, row in enumerate(class_rows):
        base = q << 8
        for b in range(256):
            flat_tr[base + b] = row[byte_to_class[b]]

    return _prune_and_minimize_raw_dfa(num_dfa, 0, frozenset(dfa_accepts), flat_tr)


def _contains_extended_ops(node: RegexNode) -> bool:
    if isinstance(node, (Intersect, Complement)):
        return True
    if isinstance(node, Concat):
        return any(_contains_extended_ops(p) for p in node.parts)
    if isinstance(node, Union):
        return any(_contains_extended_ops(o) for o in node.options)
    if isinstance(node, (Star, Repeat)):
        return _contains_extended_ops(node.child)
    return False


def _concat_dfas(dfas: Sequence[ByteDFA]) -> ByteDFA:
    """Concatenate compiled ByteDFAs by converting back to a glued ByteNFA and minimizing."""
    if not dfas:
        return ByteDFA.epsilon_language()
    if any(d.is_empty() for d in dfas):
        return ByteDFA.empty_language()
    if len(dfas) == 1:
        return dfas[0]

    nfa = ByteNFA()
    offsets: list[int] = []
    for d in dfas:
        offsets.append(nfa.num_states)
        for _ in range(d.num_states):
            nfa.new_state()
        for q in range(d.num_states):
            base = q << 8
            # Group contiguous bytes pointing to same target state into single [lo, hi] edge
            run_start = 0
            run_tgt = d.transitions[base]
            for b in range(1, 257):
                tgt = d.transitions[base + b] if b < 256 else -2
                if tgt != run_tgt:
                    if run_tgt >= 0:
                        nfa.add_range(offsets[-1] + q, run_start, b - 1, offsets[-1] + run_tgt)
                    run_start = b
                    run_tgt = tgt

    for i in range(len(dfas) - 1):
        nxt_start = offsets[i + 1] + dfas[i + 1].start_state
        for acc_q in dfas[i].accept_states:
            nfa.add_epsilon(offsets[i] + acc_q, nxt_start)

    nfa.start_state = offsets[0] + dfas[0].start_state
    nfa.accept_states = {offsets[-1] + q for q in dfas[-1].accept_states}
    return nfa_to_minimized_dfa(nfa)


def _star_dfa(dfa: ByteDFA) -> ByteDFA:
    if dfa.is_empty():
        return ByteDFA.epsilon_language()
    nfa = ByteNFA()
    root = nfa.new_state()
    offset = nfa.num_states
    for _ in range(dfa.num_states):
        nfa.new_state()
    for q in range(dfa.num_states):
        base = q << 8
        run_start = 0
        run_tgt = dfa.transitions[base]
        for b in range(1, 257):
            tgt = dfa.transitions[base + b] if b < 256 else -2
            if tgt != run_tgt:
                if run_tgt >= 0:
                    nfa.add_range(offset + q, run_start, b - 1, offset + run_tgt)
                run_start = b
                run_tgt = tgt
    nfa.add_epsilon(root, offset + dfa.start_state)
    for acc_q in dfa.accept_states:
        nfa.add_epsilon(offset + acc_q, root)
    nfa.start_state = root
    nfa.accept_states = {root}
    return nfa_to_minimized_dfa(nfa)


def compile_ast_to_dfa(node: RegexNode) -> ByteDFA:
    """Compile any RegexNode (including Intersect & Complement) into a minimized ByteDFA."""
    if not _contains_extended_ops(node):
        return nfa_to_minimized_dfa(build_thompson_nfa(node))

    if isinstance(node, EmptySet):
        return ByteDFA.empty_language()
    if isinstance(node, Epsilon):
        return ByteDFA.epsilon_language()
    if isinstance(node, Intersect):
        return compile_ast_to_dfa(node.left).intersect(compile_ast_to_dfa(node.right))
    if isinstance(node, Complement):
        return compile_ast_to_dfa(node.child).complement(utf8_only=node.utf8_only)
    if isinstance(node, Union):
        cur = ByteDFA.empty_language()
        for opt in node.options:
            cur = cur.union(compile_ast_to_dfa(opt))
        return cur
    if isinstance(node, Concat):
        return _concat_dfas([compile_ast_to_dfa(p) for p in node.parts])
    if isinstance(node, Star):
        return _star_dfa(compile_ast_to_dfa(node.child))
    if isinstance(node, Repeat):
        sub = compile_ast_to_dfa(node.child)
        req = _concat_dfas([sub] * node.min_rep) if node.min_rep > 0 else ByteDFA.epsilon_language()
        if node.max_rep is None:
            return _concat_dfas([req, _star_dfa(sub)])
        opt = sub.union(ByteDFA.epsilon_language())
        rem = node.max_rep - node.min_rep
        if rem <= 0:
            return req
        return _concat_dfas([req] + [opt] * rem)
    return nfa_to_minimized_dfa(build_thompson_nfa(node))


def compile_regex(
    pattern: str,
    *,
    dotall: bool = False,
    extended: bool = False,
    strip_anchors: bool = True,
) -> ByteDFA:
    """Parse and compile a regex pattern into a minimal dead-end-free ByteDFA."""
    ast = parse_regex(pattern, dotall=dotall, extended=extended, strip_anchors=strip_anchors)
    return compile_ast_to_dfa(ast)


def compile_integer_range_dfa(min_val: int, max_val: int) -> ByteDFA:
    """Compile a signed integer range [min_val, max_val] directly into an exact ByteDFA."""
    seqs = compile_integer_range_sequences(min_val, max_val)
    if not seqs:
        return ByteDFA.empty_language()
    return compile_ast_to_dfa(sequences_to_regex_ast(seqs))


def compile_enum_literals_dfa(literals: Iterable[bytes | str]) -> ByteDFA:
    """Compile a finite set of exact string or byte literals into a minimal ByteDFA."""
    from cdecode.automata.regex_ast import make_literal_bytes, make_union

    nodes = [
        make_literal_bytes(lit.encode("utf-8") if isinstance(lit, str) else lit)
        for lit in literals
    ]
    if not nodes:
        return ByteDFA.empty_language()
    return compile_ast_to_dfa(make_union(nodes))
