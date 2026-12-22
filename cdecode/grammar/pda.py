"""Hash-consed byte-level Pushdown Automaton with embedded DFA terminals and Tail-Call Elimination.

Executes arbitrary Context-Free Grammars byte-by-byte in amortized O(1) lookup time via:
  1. Embedded minimized `ByteDFA` terminal states inside active PDA threads.
  2. Tail-Call Elimination (TCO) so right-recursive / Kleene-star lists (e.g., 10,000-element
     JSON arrays or object property sequences) consume O(1) constant call-stack depth and
     reuse identical integer state IDs across every list element.
  3. Cycle-guarded left-recursion expansion with bounded stack depth.
  4. Integer hash-consing of active thread sets so vocabulary bitset masks can be cached
     directly by `state_id: int`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from cdecode.automata.dfa import DEAD_STATE
from cdecode.grammar.ebnf import Grammar, NonTerminal, Terminal

Frame = tuple[int, int]  # (prod_id, return_dot_after_callee)
CallStack = tuple[Frame, ...]

ACCEPT_SENTINEL_PROD = -1


@dataclass(frozen=True, slots=True)
class PDAThread:
    """A single active terminal-positioned configuration in the pushdown machine.

    Invariant: After epsilon/prediction closure, every live thread sits EITHER:
      - At `ACCEPT_SENTINEL` (`term_id == -1`, meaning input so far derives `start_symbol`), OR
      - Positioned inside `grammar.terminals[term_id]` at live `dfa_state >= 0`, with `stack`
        recording remaining non-tail return frames `(prod_id, next_dot)`.
    """

    term_id: int
    dfa_state: int
    stack: CallStack


ACCEPT_THREAD = PDAThread(term_id=-1, dfa_state=0, stack=())


class GrammarConstraintMachine:
    """Memoized byte-level pushdown state machine implementing `GrammarConstraint`."""

    def __init__(self, grammar: Grammar, *, max_stack_depth: int = 96) -> None:
        self.grammar = grammar
        self.max_stack_depth = max_stack_depth

        self._state_to_id: dict[frozenset[PDAThread], int] = {}
        self._id_to_state: list[frozenset[PDAThread]] = []
        self._accepting_ids: set[int] = set()
        self._byte_trans_cache: dict[tuple[int, int], int] = {}
        self._valid_bytes_cache: dict[int, frozenset[int]] = {}
        self._forced_bytes_cache: dict[int, bytes] = {}
        self._self_loop_mask_cache: dict[int, int] = {}

        # Intern dead state as -1 (handled out-of-band) and compute initial state 0
        init_threads = self._expand_nonterminal(grammar.start_symbol, stack=())
        self._initial_state_id = self._intern_state(init_threads)

    @property
    def num_interned_states(self) -> int:
        return len(self._id_to_state)

    def _intern_state(self, threads: frozenset[PDAThread]) -> int:
        if not threads:
            return DEAD_STATE
        existing = self._state_to_id.get(threads)
        if existing is not None:
            return existing
        sid = len(self._id_to_state)
        self._state_to_id[threads] = sid
        self._id_to_state.append(threads)
        if ACCEPT_THREAD in threads:
            self._accepting_ids.add(sid)
        return sid

    def _expand_nonterminal(self, nt_name: str, stack: CallStack) -> frozenset[PDAThread]:
        out: set[PDAThread] = set()
        seen_nt_stacks: set[tuple[str, CallStack]] = set()
        seen_pos_stacks: set[tuple[int, int, CallStack]] = set()
        self._enter_nonterminal(nt_name, stack, out, seen_nt_stacks, seen_pos_stacks)
        return frozenset(out)

    def _enter_nonterminal(
        self,
        nt_name: str,
        stack: CallStack,
        out: set[PDAThread],
        seen_nt: set[tuple[str, CallStack]],
        seen_pos: set[tuple[int, int, CallStack]],
    ) -> None:
        if nt_name not in self.grammar.productive:
            return
        key = (nt_name, stack)
        if key in seen_nt:
            return
        seen_nt.add(key)

        for prod in self.grammar.rules_by_lhs.get(nt_name, ()):
            self._advance_production_dot(prod.prod_id, 0, stack, out, seen_nt, seen_pos)

    def _advance_production_dot(
        self,
        prod_id: int,
        dot: int,
        stack: CallStack,
        out: set[PDAThread],
        seen_nt: set[tuple[str, CallStack]],
        seen_pos: set[tuple[int, int, CallStack]],
    ) -> None:
        pos_key = (prod_id, dot, stack)
        if pos_key in seen_pos:
            return
        seen_pos.add(pos_key)

        prod = self.grammar.productions[prod_id]
        rhs = prod.rhs
        k = len(rhs)

        if dot >= k:
            # Completed production: pop top return frame or emit ACCEPT_THREAD
            if not stack:
                out.add(ACCEPT_THREAD)
                return
            caller_prod_id, caller_next_dot = stack[-1]
            popped_stack = stack[:-1]
            self._advance_production_dot(
                caller_prod_id, caller_next_dot, popped_stack, out, seen_nt, seen_pos
            )
            return

        sym = rhs[dot]
        next_dot = dot + 1
        is_tail = next_dot == k
        rest_is_nullable = self.grammar.suffix_nullable[(prod_id, next_dot)]

        if isinstance(sym, Terminal):
            dfa = self.grammar.terminals[sym.term_id]
            if dfa.is_empty():
                return
            q0 = dfa.initial_state()

            # Compute continuation stack once this terminal finishes matching:
            # If `is_tail`, we perform Tail-Call Elimination (no frame pushed!).
            term_stack: CallStack
            if is_tail:
                term_stack = stack
            else:
                if len(stack) >= self.max_stack_depth:
                    return
                term_stack = stack + ((prod_id, next_dot),)

            # If q0 already has outgoing byte transitions, park an active terminal thread at q0
            if dfa.valid_next_bytes(q0):
                out.add(PDAThread(term_id=sym.term_id, dfa_state=q0, stack=term_stack))
                # Also if rest_is_nullable and NOT is_tail, we CANNOT drop the non-empty branch
                # of the suffix, so `term_stack` keeping `(prod_id, next_dot)` is exact; when
                # `is_tail` is False but `rest_is_nullable` is True, could `next_dot` be skipped
                # for TCO? Only if `rest` has NO non-empty derivations; keeping frame when
                # `not is_tail` is already O(1) because right-recursion puts recursive NT at `k-1` (`is_tail=True`)!

            # If the terminal DFA itself accepts epsilon at q0, also epsilon-advance past `sym`!
            if dfa.is_accepting(q0):
                self._advance_production_dot(prod_id, next_dot, stack, out, seen_nt, seen_pos)
            return

        # `sym` is a NonTerminal
        assert isinstance(sym, NonTerminal)
        if sym.name not in self.grammar.productive:
            return

        # Branch A: If `sym` is nullable, explore skipping `sym` directly without consuming bytes
        if sym.name in self.grammar.nullable:
            self._advance_production_dot(prod_id, next_dot, stack, out, seen_nt, seen_pos)

        # Branch B: Enter `sym` to consume >= 1 byte
        if is_tail:
            # Exact Tail-Call Elimination: reuse `stack` without growing depth!
            self._enter_nonterminal(sym.name, stack, out, seen_nt, seen_pos)
        else:
            # Note: if `rest_is_nullable` AND `rhs[next_dot:]` can also skip straight to end,
            # pushing `(prod_id, next_dot)` handles BOTH nullable exit and non-empty suffix
            # once `sym` completes. Guard stack depth against pathological non-tail left recursion:
            if len(stack) >= self.max_stack_depth:
                if rest_is_nullable:
                    self._enter_nonterminal(sym.name, stack, out, seen_nt, seen_pos)
                return
            pushed = stack + ((prod_id, next_dot),)
            self._enter_nonterminal(sym.name, pushed, out, seen_nt, seen_pos)

    def _complete_stack(
        self,
        stack: CallStack,
        out: set[PDAThread],
        seen_nt: set[tuple[str, CallStack]],
        seen_pos: set[tuple[int, int, CallStack]],
    ) -> None:
        if not stack:
            out.add(ACCEPT_THREAD)
            return
        caller_prod_id, caller_next_dot = stack[-1]
        self._advance_production_dot(
            caller_prod_id, caller_next_dot, stack[:-1], out, seen_nt, seen_pos
        )

    # --- GrammarConstraint Protocol ---

    def initial_state(self) -> int:
        return self._initial_state_id

    def is_accepting(self, state: int) -> bool:
        return state in self._accepting_ids

    def is_dead(self, state: int) -> bool:
        return state < 0 or state >= len(self._id_to_state)

    def self_loop_byte_mask(self, state: int) -> int:
        """Return a conservative 256-bit mask of bytes `b` guaranteed to keep `state` alive & self-looping.

        Safe sufficient condition: if ANY active thread `(term_id, dfa_state, stack)` in `state`
        has `dfa.self_loop_byte_mask(dfa_state) != 0` and is NOT accepting on those bytes in a way
        that drops the thread, every byte `b` in that thread's DFA self-loop mask is guaranteed to
        keep that thread at `(term_id, dfa_state, stack)` inside `advance_byte(state, b)` — which
        guarantees `advance_bytes(state, w)` is NOT dead for ANY string `w` over those bytes!
        """
        if state < 0 or state >= len(self._id_to_state):
            return 0
        cached = self._self_loop_mask_cache.get(state)
        if cached is not None:
            return cached
        union_self_loops = 0
        terms = self.grammar.terminals
        for th in self._id_to_state[state]:
            if th.term_id >= 0:
                union_self_loops |= terms[th.term_id].self_loop_byte_mask(th.dfa_state)
        self._self_loop_mask_cache[state] = union_self_loops
        return union_self_loops

    def is_universal_byte_sink(self, state: int) -> bool:
        """True if any active thread is in a universal byte-sink DFA state with empty return stack."""
        if state < 0 or state >= len(self._id_to_state):
            return False
        if state not in self._accepting_ids:
            return False
        terms = self.grammar.terminals
        for th in self._id_to_state[state]:
            if th.term_id >= 0 and not th.stack and terms[th.term_id].is_universal_byte_sink(th.dfa_state):
                return True
        return False

    def advance_byte(self, state: int, byte_val: int) -> int:
        if state < 0 or state >= len(self._id_to_state):
            return DEAD_STATE
        key = (state, byte_val)
        cached = self._byte_trans_cache.get(key)
        if cached is not None:
            return cached

        threads = self._id_to_state[state]
        terms = self.grammar.terminals
        next_threads: set[PDAThread] = set()
        seen_nt: set[tuple[str, CallStack]] = set()
        seen_pos: set[tuple[int, int, CallStack]] = set()

        for th in threads:
            if th.term_id < 0:
                continue  # ACCEPT_THREAD cannot consume further bytes
            dfa = terms[th.term_id]
            nxt_q = dfa.advance_byte(th.dfa_state, byte_val)
            if nxt_q < 0:
                continue
            if dfa.valid_next_bytes(nxt_q):
                next_threads.add(PDAThread(term_id=th.term_id, dfa_state=nxt_q, stack=th.stack))
            if dfa.is_accepting(nxt_q):
                self._complete_stack(th.stack, next_threads, seen_nt, seen_pos)

        nxt_id = self._intern_state(frozenset(next_threads))
        self._byte_trans_cache[key] = nxt_id
        return nxt_id

    def advance_bytes(self, state: int, data: bytes) -> int:
        cur = state
        for b in data:
            if cur < 0:
                return DEAD_STATE
            cur = self.advance_byte(cur, b)
        return cur

    def accepts(self, data: bytes | str) -> bool:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        end_state = self.advance_bytes(self._initial_state_id, raw)
        return end_state in self._accepting_ids

    def valid_next_bytes(self, state: int) -> frozenset[int]:
        if state < 0 or state >= len(self._id_to_state):
            return frozenset()
        cached = self._valid_bytes_cache.get(state)
        if cached is not None:
            return cached
        terms = self.grammar.terminals
        valid: set[int] = set()
        for th in self._id_to_state[state]:
            if th.term_id >= 0:
                valid.update(terms[th.term_id].valid_next_bytes(th.dfa_state))
        res = frozenset(valid)
        self._valid_bytes_cache[state] = res
        return res

    def forced_bytes(self, state: int, max_len: int = 64) -> bytes:
        """Extract longest deterministic single-byte continuation path before branch or accept."""
        if state < 0 or state >= len(self._id_to_state):
            return b""
        cached = self._forced_bytes_cache.get(state)
        if cached is not None and max_len == 64:
            return cached

        out = bytearray()
        cur = state
        visited: set[int] = set()
        while len(out) < max_len and cur >= 0 and cur not in visited and cur not in self._accepting_ids:
            visited.add(cur)
            valid = self.valid_next_bytes(cur)
            if len(valid) != 1:
                break
            only_b = next(iter(valid))
            out.append(only_b)
            cur = self.advance_byte(cur, only_b)

        res = bytes(out)
        if max_len == 64:
            self._forced_bytes_cache[state] = res
        return res

    def prewarm_states(self, sample_inputs: Iterable[bytes | str] = ()) -> int:
        """Optionally pre-populate byte transition caches over representative sample strings."""
        for s in sample_inputs:
            self.advance_bytes(self._initial_state_id, s.encode("utf-8") if isinstance(s, str) else s)
        return self.num_interned_states

    def __repr__(self) -> str:
        return (
            f"GrammarConstraintMachine(start='{self.grammar.start_symbol}', "
            f"rules={len(self.grammar.productions)}, interned_states={self.num_interned_states})"
        )


def compile_ebnf(text: str, *, start_symbol: str | None = None, max_stack_depth: int = 96) -> GrammarConstraintMachine:
    """Parse an EBNF / GBNF grammar string and compile it into a `GrammarConstraintMachine`."""
    from cdecode.grammar.ebnf import parse_ebnf

    grammar = parse_ebnf(text, start_symbol=start_symbol)
    return GrammarConstraintMachine(grammar, max_stack_depth=max_stack_depth)
