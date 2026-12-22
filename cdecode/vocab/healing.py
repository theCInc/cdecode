"""Prompt Token Healing across BPE subword boundaries at constrained generation handoff."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from cdecode.automata.dfa import DEAD_STATE
from cdecode.core.types import GrammarConstraint, TokenizerProtocol
from cdecode.vocab.trie import VocabularyTrie


@dataclass(frozen=True, slots=True)
class HealingPlan:
    """Result of analyzing the boundary between a prompt and a constrained continuation."""

    trimmed_prompt_ids: tuple[int, ...]
    backed_up_token_ids: tuple[int, ...]
    required_prefix_bytes: bytes

    @property
    def is_active(self) -> bool:
        return len(self.required_prefix_bytes) > 0


@dataclass(frozen=True, slots=True)
class HealedGrammarState:
    """Composite state `(healed_offset, inner_grammar_state)` during prefix token healing.

    While `healed_offset < len(prefix_bytes)`, consumed bytes must match `prefix_bytes[offset]`
    without advancing `inner_state` (because those bytes belonged to the prompt!).
    Once `healed_offset == len(prefix_bytes)`, bytes advance `inner_state` directly.
    """

    healed_offset: int
    inner_state: Any


class PrefixHealedConstraint:
    """Wraps a `GrammarConstraint` to enforce exact regeneration of backed-up prompt bytes
    before seamlessly transitioning into the target constraint's `initial_state()`.
    """

    def __init__(self, inner: GrammarConstraint, prefix_bytes: bytes) -> None:
        self.inner = inner
        self.prefix_bytes = prefix_bytes
        self.prefix_len = len(prefix_bytes)

    def initial_state(self) -> Any:
        if self.prefix_len == 0:
            return self.inner.initial_state()
        return HealedGrammarState(healed_offset=0, inner_state=self.inner.initial_state())

    def unwrap_if_healed(self, state: Any) -> Any:
        if isinstance(state, HealedGrammarState) and state.healed_offset >= self.prefix_len:
            return state.inner_state
        return state

    def is_accepting(self, state: Any) -> bool:
        if isinstance(state, HealedGrammarState):
            if state.healed_offset < self.prefix_len:
                return False
            return self.inner.is_accepting(state.inner_state)
        return self.inner.is_accepting(state)

    def is_dead(self, state: Any) -> bool:
        if state == DEAD_STATE:
            return True
        if isinstance(state, HealedGrammarState):
            return state.healed_offset < 0 or self.inner.is_dead(state.inner_state)
        return self.inner.is_dead(state)

    def is_universal_byte_sink(self, state: Any) -> bool:
        if isinstance(state, HealedGrammarState):
            if state.healed_offset < self.prefix_len:
                return False
            state = state.inner_state
        if hasattr(self.inner, "is_universal_byte_sink"):
            return bool(self.inner.is_universal_byte_sink(state))  # type: ignore[attr-defined]
        return False

    def advance_byte(self, state: Any, byte_val: int) -> Any:
        if self.is_dead(state):
            return DEAD_STATE
        if isinstance(state, HealedGrammarState):
            if state.healed_offset < self.prefix_len:
                if byte_val != self.prefix_bytes[state.healed_offset]:
                    return DEAD_STATE
                nxt_off = state.healed_offset + 1
                if nxt_off >= self.prefix_len:
                    return state.inner_state
                return HealedGrammarState(healed_offset=nxt_off, inner_state=state.inner_state)
            return self.inner.advance_byte(state.inner_state, byte_val)
        return self.inner.advance_byte(state, byte_val)

    def advance_bytes(self, state: Any, data: bytes) -> Any:
        cur = state
        for b in data:
            if self.is_dead(cur):
                return DEAD_STATE
            cur = self.advance_byte(cur, b)
        return cur

    def valid_next_bytes(self, state: Any) -> frozenset[int]:
        if self.is_dead(state):
            return frozenset()
        if isinstance(state, HealedGrammarState):
            if state.healed_offset < self.prefix_len:
                return frozenset({self.prefix_bytes[state.healed_offset]})
            return self.inner.valid_next_bytes(state.inner_state)
        return self.inner.valid_next_bytes(state)

    def forced_bytes(self, state: Any, max_len: int = 64) -> bytes:
        if self.is_dead(state):
            return b""
        if isinstance(state, HealedGrammarState):
            rem_prefix = self.prefix_bytes[state.healed_offset :]
            if len(rem_prefix) >= max_len:
                return rem_prefix[:max_len]
            inner_forced = self.inner.forced_bytes(state.inner_state, max_len=max_len - len(rem_prefix))
            return rem_prefix + inner_forced
        return self.inner.forced_bytes(state, max_len=max_len)


def plan_prompt_token_healing(
    prompt_ids: Sequence[int],
    tokenizer: TokenizerProtocol,
    trie: VocabularyTrie,
    constraint: GrammarConstraint,
    *,
    max_backup_tokens: int = 2,
) -> HealingPlan:
    """Inspect the trailing tokens of `prompt_ids` and determine whether backing up allows a
    longer merged BPE token across the prompt-generation boundary.

    Only backs up when:
      1. `len(prompt_ids) >= 2` (never empties the entire context prompt to 0 tokens), AND
      2. There exists at least one valid first byte `b` of `constraint.initial_state()` such
         that `trailing_prompt_bytes + bytes([b])` is a prefix of a single vocabulary token!
    """
    n = len(prompt_ids)
    if n < 2 or max_backup_tokens <= 0:
        return HealingPlan(tuple(prompt_ids), (), b"")

    init_q = constraint.initial_state()
    valid_first_bytes = constraint.valid_next_bytes(init_q)
    if not valid_first_bytes:
        return HealingPlan(tuple(prompt_ids), (), b"")

    best_k = 0
    max_k = min(max_backup_tokens, n - 1)
    for k in range(1, max_k + 1):
        tail_ids = prompt_ids[n - k :]
        tail_bytes = b"".join(tokenizer.token_bytes(tid) for tid in tail_ids)
        if not tail_bytes or len(tail_bytes) > 24:
            continue
        can_merge_across_boundary = any(
            trie.longest_prefix_token(tail_bytes + bytes([b]))[1] > len(tail_bytes)
            or trie.has_strict_super_token(tail_bytes + bytes([b]))
            for b in valid_first_bytes
        )
        if can_merge_across_boundary:
            best_k = k

    if best_k == 0:
        return HealingPlan(tuple(prompt_ids), (), b"")

    backed = tuple(prompt_ids[n - best_k :])
    req_bytes = b"".join(tokenizer.token_bytes(tid) for tid in backed)
    return HealingPlan(
        trimmed_prompt_ids=tuple(prompt_ids[: n - best_k]),
        backed_up_token_ids=backed,
        required_prefix_bytes=req_bytes,
    )
