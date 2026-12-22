"""Conflict-Directed AST Checkpoint Backtracker with Tabu Token Banning & KV-Cache Sync."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from cdecode.core.bitset import VocabBitset
from cdecode.semantics.interval_solver import InvariantViolation
from cdecode.semantics.streaming_json import ObserverSnapshot


@dataclass
class FieldCheckpoint:
    """Saved decoder state right before sampling the first token of a JSON field value."""

    field_path: str
    step_index: int
    kv_seq_len: int
    grammar_state: Any
    observer_snapshot: ObserverSnapshot
    step_trace_len: int
    log_mass_sum: float
    banned_first_tokens: set[int] = field(default_factory=set)

    def matches_dependency(self, dep_pattern: str) -> bool:
        if self.field_path == dep_pattern:
            return True
        wildcarded = re.sub(r"\[\d+\]", "[*]", self.field_path)
        return wildcarded == dep_pattern


class SemanticBacktrackController:
    """Manages field-boundary checkpoints and conflict-directed backjumping on invariant violation."""

    def __init__(self, *, max_backtracks: int = 8) -> None:
        self.max_backtracks = max_backtracks
        self.attempts_used: int = 0
        self._checkpoints: list[FieldCheckpoint] = []

    @property
    def checkpoints(self) -> Sequence[FieldCheckpoint]:
        return self._checkpoints

    def record_checkpoint(
        self,
        *,
        field_path: str,
        step_index: int,
        kv_seq_len: int,
        grammar_state: Any,
        observer_snapshot: ObserverSnapshot,
        step_trace_len: int,
        log_mass_sum: float,
    ) -> FieldCheckpoint:
        # Avoid duplicate checkpoint at the exact same `(field_path, step_index)`
        if self._checkpoints and self._checkpoints[-1].step_index == step_index:
            return self._checkpoints[-1]
        cp = FieldCheckpoint(
            field_path=field_path,
            step_index=step_index,
            kv_seq_len=kv_seq_len,
            grammar_state=grammar_state,
            observer_snapshot=observer_snapshot,
            step_trace_len=step_trace_len,
            log_mass_sum=log_mass_sum,
        )
        self._checkpoints.append(cp)
        return cp

    def active_tabu_mask(self, step_index: int, vocab_size: int) -> VocabBitset | None:
        """If `step_index` sits at a checkpoint with banned tokens, return an allow-bitset excluding them."""
        for cp in reversed(self._checkpoints):
            if cp.step_index == step_index and cp.banned_first_tokens:
                allow = VocabBitset.full(vocab_size)
                for tid in cp.banned_first_tokens:
                    allow.clear_bit(tid)
                return allow
            if cp.step_index < step_index:
                break
        return None

    def select_backjump_target(
        self,
        violation: InvariantViolation,
        generated_tokens: Sequence[int],
        valid_mask_fn: Any,
    ) -> tuple[FieldCheckpoint, int] | None:
        """Select the latest culprit checkpoint that still has >= 1 unbanned valid token choice.

        Implements Conflict-Directed Backjumping:
          1. Prefer checkpoints whose `field_path` appears in `violation.involved_paths`.
          2. Check from most recent to oldest: ban the token `generated_tokens[cp.step_index]`
             that was chosen at `cp.step_index`.
          3. If `valid_mask_fn(cp.grammar_state)` minus `cp.banned_first_tokens` is non-empty,
             prune all newer checkpoints after `cp` and return `(cp, banned_tid)`.
          4. If exhausted (`0` remaining tokens at `cp`), continue backjumping to the previous
             involved checkpoint!
        """
        if self.attempts_used >= self.max_backtracks or not self._checkpoints:
            return None

        # Rank candidate checkpoint indices: involved dependencies first (newest->oldest), then any fallback
        involved_indices: list[int] = []
        fallback_indices: list[int] = []
        for idx in range(len(self._checkpoints) - 1, -1, -1):
            cp = self._checkpoints[idx]
            if cp.step_index >= len(generated_tokens):
                continue
            if any(cp.matches_dependency(dep) for dep in violation.involved_paths):
                involved_indices.append(idx)
            else:
                fallback_indices.append(idx)

        for idx in involved_indices + fallback_indices:
            cp = self._checkpoints[idx]
            offending_tid = generated_tokens[cp.step_index]
            base_mask, _ = valid_mask_fn(cp.grammar_state)
            remaining = base_mask.copy()
            for b_tid in cp.banned_first_tokens:
                remaining.clear_bit(b_tid)
            remaining.clear_bit(offending_tid)

            if not remaining.is_empty():
                cp.banned_first_tokens.add(offending_tid)
                # Drop all checkpoints strictly newer than `idx` (their tabus depended on `offending_tid`)
                del self._checkpoints[idx + 1 :]
                self.attempts_used += 1
                return cp, offending_tid

        return None
