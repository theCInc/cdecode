"""Standard Mask-Compiled Constrained Decoder with Jump-Forward, Dynamic Affine Solving,
and Conflict-Directed AST Checkpoint Backtracking."""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

from cdecode.automata.dfa import compile_enum_literals_dfa
from cdecode.calibration.conformal import SplitConformalCalibrator
from cdecode.calibration.provenance import align_fields_and_certify
from cdecode.core.bitset import VocabBitset
from cdecode.core.errors import (
    DecodeBudgetExceededError,
    SemanticInvariantError,
    UnsatisfiableConstraintError,
)
from cdecode.core.math_ops import (
    DeterministicRNG,
    compute_masked_distribution,
    filter_and_renormalize_probs,
    sample_categorical,
)
from cdecode.core.types import (
    BacktrackEvent,
    DecodeConfig,
    DecodeMode,
    DecodeResult,
    DecodeStepTrace,
    GrammarConstraint,
    TokenizerProtocol,
    TruthValue,
)
from cdecode.lm.transformer import LanguageModel
from cdecode.semantics.backtracker import SemanticBacktrackController
from cdecode.semantics.interval_solver import SemanticInvariantSolver
from cdecode.semantics.streaming_json import StreamingJsonObserver
from cdecode.vocab.healing import PrefixHealedConstraint, plan_prompt_token_healing
from cdecode.vocab.mask_compiler import MaskCompiler


class StandardConstrainedDecoder:
    """Autoregressive constrained decoder combining Euler-trie masking, jump-forward token fusion,
    token healing, live semantic domain solving, and KV-synchronized AST backtracking."""

    def __init__(
        self,
        lm: LanguageModel,
        tokenizer: TokenizerProtocol,
        constraint: GrammarConstraint,
        *,
        mask_compiler: MaskCompiler | None = None,
        semantic_solver: SemanticInvariantSolver | None = None,
        calibrator: SplitConformalCalibrator | None = None,
        schema_digest: str | None = None,
    ) -> None:
        self.lm = lm
        self.tokenizer = tokenizer
        self.base_constraint = constraint
        self.base_mask_compiler = mask_compiler or MaskCompiler.from_tokenizer(constraint, tokenizer)
        self.semantic_solver = semantic_solver
        self.calibrator = calibrator
        self.schema_digest = schema_digest

    def decode(
        self,
        prompt: str | Sequence[int] = "",
        *,
        config: DecodeConfig | None = None,
    ) -> DecodeResult:
        cfg = config or DecodeConfig(mode=DecodeMode.STANDARD)
        t_start = time.perf_counter()
        rng = DeterministicRNG(cfg.sampling.seed)

        raw_prompt_ids = (
            self.tokenizer.encode(prompt) if isinstance(prompt, str) else [int(x) for x in prompt]
        )

        # 1. Optional Prompt Token Healing at prompt-generation boundary
        healed_prefix_len_bytes = 0
        healed_backed_tokens = 0
        active_mc = self.base_mask_compiler
        if cfg.enable_token_healing and raw_prompt_ids:
            plan = plan_prompt_token_healing(
                raw_prompt_ids,
                self.tokenizer,
                self.base_mask_compiler.trie,
                self.base_constraint,
            )
            if plan.is_active:
                prompt_ids = list(plan.trimmed_prompt_ids)
                healed_prefix_len_bytes = len(plan.required_prefix_bytes)
                healed_backed_tokens = len(plan.backed_up_token_ids)
                healed_constraint = PrefixHealedConstraint(
                    self.base_constraint, plan.required_prefix_bytes
                )
                active_mc = MaskCompiler(healed_constraint, self.base_mask_compiler.trie)
            else:
                prompt_ids = raw_prompt_ids
        else:
            prompt_ids = raw_prompt_ids

        cache = self.lm.new_cache()
        logits = self.lm.prefill(prompt_ids, cache)
        lm_calls = 1

        state = active_mc.constraint.initial_state()
        observer = StreamingJsonObserver()
        backtracker = SemanticBacktrackController(max_backtracks=cfg.max_semantic_backtracks)

        generated_ids: list[int] = []
        logits_history: list[Any] = []
        step_traces: list[DecodeStepTrace] = []
        backtrack_events: list[BacktrackEvent] = []
        jump_forward_count = 0
        log_mass_sum = 0.0
        healed_bytes_consumed = 0

        # Active dynamic literal constraint `(remaining_dfa, dfa_state)` when affine solver narrows a field!
        active_literal_dfa: tuple[Any, int] | None = None

        while len(generated_ids) < cfg.max_new_tokens:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if elapsed_ms > cfg.max_time_ms:
                raise DecodeBudgetExceededError(
                    f"Decoding exceeded time budget ({elapsed_ms:.1f}ms > {cfg.max_time_ms:.1f}ms)",
                    max_tokens=cfg.max_new_tokens,
                    elapsed_ms=elapsed_ms,
                )

            step_idx = len(generated_ids)

            # Check if observer is poised at the start of a new JSON field value for dynamic domain narrowing
            awaiting_path = observer.is_awaiting_value_start() if healed_bytes_consumed >= healed_prefix_len_bytes else None
            if awaiting_path is not None and self.semantic_solver is not None and self.semantic_solver.invariants:
                derived = self.semantic_solver.derive_domain_for_path(observer, awaiting_path)
                if derived is not None and derived.exact_wire_literals:
                    lit_dfa = compile_enum_literals_dfa(derived.exact_wire_literals)
                    if not lit_dfa.is_empty():
                        active_literal_dfa = (lit_dfa, lit_dfa.initial_state())

            # 2. Deterministic Jump-Forward Token Fusion (only when not inside a dynamic literal or tabu checkpoint)
            has_tabu = backtracker.active_tabu_mask(step_idx, self.tokenizer.vocab_size) is not None
            if cfg.enable_jump_forward and active_literal_dfa is None and not has_tabu:
                jf_tokens, jf_next_state = active_mc.compute_jump_forward_tokens(state)
                if len(jf_tokens) >= 2 and step_idx + len(jf_tokens) <= cfg.max_new_tokens:
                    # First forced token's pre-mask acceptance mass is directly measurable from current `logits`!
                    first_mask = VocabBitset.from_token_ids(self.tokenizer.vocab_size, [jf_tokens[0]])
                    first_dist = compute_masked_distribution(logits, first_mask, temperature=1.0)
                    block_logits = self.lm.verify_block(jf_tokens, cache)
                    lm_calls += 1

                    for local_i, j_tid in enumerate(jf_tokens):
                        cur_s_idx = len(generated_ids)
                        t_bytes = self.tokenizer.token_bytes(j_tid)
                        if local_i == 0:
                            d_stats = first_dist
                            saved_l = logits
                        else:
                            m_single = VocabBitset.from_token_ids(self.tokenizer.vocab_size, [j_tid])
                            saved_l = block_logits[local_i - 1]
                            d_stats = compute_masked_distribution(saved_l, m_single, temperature=1.0)

                        logits_history.append(saved_l)
                        generated_ids.append(j_tid)
                        log_mass_sum += d_stats.log_acceptance_mass
                        healed_bytes_consumed, post_heal_bytes = self._strip_healed_prefix(
                            t_bytes, healed_bytes_consumed, healed_prefix_len_bytes
                        )
                        cur_path = observer.current_path
                        if post_heal_bytes:
                            observer.feed_token(cur_s_idx, post_heal_bytes)

                        if cfg.record_step_traces:
                            step_traces.append(
                                DecodeStepTrace(
                                    step=cur_s_idx,
                                    token_id=j_tid,
                                    token_bytes=post_heal_bytes,
                                    is_forced_structural=True,
                                    is_jump_forward=True,
                                    valid_vocab_count=1,
                                    pre_mask_acceptance_mass=d_stats.acceptance_mass,
                                    raw_token_logprob=d_stats.raw_logprobs[j_tid],
                                    masked_token_logprob=0.0,
                                    masked_entropy=0.0,
                                    top1_top2_margin=1.0,
                                    json_path=cur_path,
                                    mask_compile_us=0.0,
                                )
                            )

                    jump_forward_count += len(jf_tokens)
                    state = jf_next_state
                    logits = block_logits[-1]
                    continue

            # 3. Standard Masked Token Step
            mask, compile_us = active_mc.valid_token_mask(state)
            tabu_allow = backtracker.active_tabu_mask(step_idx, self.tokenizer.vocab_size)
            if tabu_allow is not None:
                mask = mask & tabu_allow

            if active_literal_dfa is not None:
                lit_dfa, lit_q = active_literal_dfa
                narrowed = self._filter_mask_with_value_dfa(mask, state, active_mc, lit_dfa, lit_q)
                if not narrowed.is_empty():
                    mask = narrowed
                else:
                    active_literal_dfa = None

            if mask.is_empty():
                preview = self.tokenizer.decode(generated_ids[-16:])
                raise UnsatisfiableConstraintError(
                    "No valid tokens remain under grammar and semantic constraints",
                    step=step_idx,
                    prefix_preview=preview,
                )

            valid_cnt = mask.count()
            if (
                valid_cnt > 1
                and healed_bytes_consumed >= healed_prefix_len_bytes
                and self.semantic_solver is not None
                and self.semantic_solver.invariants
            ):
                backtracker.record_checkpoint(
                    field_path=observer.current_path,
                    step_index=step_idx,
                    kv_seq_len=cache.seq_len,
                    grammar_state=state,
                    observer_snapshot=observer.snapshot(),
                    step_trace_len=len(step_traces),
                    log_mass_sum=log_mass_sum,
                )
            dist = compute_masked_distribution(
                logits,
                mask,
                temperature=0.0 if cfg.sampling.greedy else cfg.sampling.temperature,
            )
            filtered_probs = filter_and_renormalize_probs(dist.masked_probs, cfg.sampling)
            chosen_tid = sample_categorical(filtered_probs, rng)

            if chosen_tid == self.tokenizer.eos_token_id:
                observer.flush_eof()
                if self.semantic_solver is not None:
                    tv, viols = self.semantic_solver.check_partial(observer)
                    if tv == TruthValue.VIOLATED and viols:
                        rewound = self._attempt_backtrack(
                            viols[0],
                            backtracker,
                            active_mc,
                            cache,
                            observer,
                            generated_ids,
                            logits_history,
                            step_traces,
                            backtrack_events,
                        )
                        if rewound is not None:
                            state, logits, log_mass_sum = rewound
                            active_literal_dfa = None
                            continue
                        raise SemanticInvariantError(
                            viols[0].reason,
                            invariant_name=viols[0].invariant_name,
                            backtracks_attempted=backtracker.attempts_used,
                        )
                break

            t_bytes = self.tokenizer.token_bytes(chosen_tid)
            is_forced = valid_cnt == 1 or len(active_mc.constraint.valid_next_bytes(state)) <= 1
            logits_history.append(logits)
            generated_ids.append(chosen_tid)
            log_mass_sum += dist.log_acceptance_mass

            # Advance dynamic literal DFA if active
            if active_literal_dfa is not None:
                lit_dfa, lit_q = active_literal_dfa
                active_literal_dfa = self._advance_value_dfa(lit_dfa, lit_q, t_bytes)

            healed_bytes_consumed, post_heal_bytes = self._strip_healed_prefix(
                t_bytes, healed_bytes_consumed, healed_prefix_len_bytes
            )
            cur_path = observer.current_path
            newly_completed = observer.feed_token(step_idx, post_heal_bytes) if post_heal_bytes else []

            if cfg.record_step_traces:
                step_traces.append(
                    DecodeStepTrace(
                        step=step_idx,
                        token_id=chosen_tid,
                        token_bytes=post_heal_bytes,
                        is_forced_structural=is_forced,
                        is_jump_forward=False,
                        valid_vocab_count=valid_cnt,
                        pre_mask_acceptance_mass=dist.acceptance_mass,
                        raw_token_logprob=dist.raw_logprobs[chosen_tid],
                        masked_token_logprob=dist.masked_logprobs[chosen_tid],
                        masked_entropy=dist.masked_entropy,
                        top1_top2_margin=dist.top1_top2_margin,
                        json_path=cur_path,
                        mask_compile_us=compile_us,
                    )
                )

            state = active_mc.advance_token(state, chosen_tid)

            # 4. Eager Kleene Mid-Stream Semantic Check whenever >= 1 field completed!
            if newly_completed and self.semantic_solver is not None:
                tv, viols = self.semantic_solver.check_partial(observer)
                if tv == TruthValue.VIOLATED and viols:
                    rewound = self._attempt_backtrack(
                        viols[0],
                        backtracker,
                        active_mc,
                        cache,
                        observer,
                        generated_ids,
                        logits_history,
                        step_traces,
                        backtrack_events,
                    )
                    if rewound is not None:
                        state, logits, log_mass_sum = rewound
                        active_literal_dfa = None
                        continue
                    raise SemanticInvariantError(
                        viols[0].reason,
                        invariant_name=viols[0].invariant_name,
                        backtracks_attempted=backtracker.attempts_used,
                    )

            # If grammar is accepting and has ZERO outgoing byte continuations (e.g. closed root `}`), stop immediately!
            if active_mc.constraint.is_accepting(state) and not active_mc.constraint.valid_next_bytes(state):
                observer.flush_eof()
                if self.semantic_solver is not None:
                    tv, viols = self.semantic_solver.check_partial(observer)
                    if tv == TruthValue.VIOLATED and viols:
                        rewound = self._attempt_backtrack(
                            viols[0],
                            backtracker,
                            active_mc,
                            cache,
                            observer,
                            generated_ids,
                            logits_history,
                            step_traces,
                            backtrack_events,
                        )
                        if rewound is not None:
                            state, logits, log_mass_sum = rewound
                            active_literal_dfa = None
                            continue
                        raise SemanticInvariantError(
                            viols[0].reason,
                            invariant_name=viols[0].invariant_name,
                            backtracks_attempted=backtracker.attempts_used,
                        )
                break

            logits = self.lm.step(chosen_tid, cache)
            lm_calls += 1

        # Assemble final payload (excluding any regenerated healed prompt prefix bytes!)
        full_gen_bytes = self.tokenizer.decode_bytes(generated_ids)
        output_bytes = full_gen_bytes[healed_prefix_len_bytes:]
        output_text = output_bytes.decode("utf-8", errors="replace")

        observer.flush_eof()
        grammar_ok = active_mc.constraint.is_accepting(state)
        semantics_ok = True
        if self.semantic_solver is not None:
            final_tv, _ = self.semantic_solver.check_partial(observer)
            semantics_ok = final_tv != TruthValue.VIOLATED

        parsed_json: Any = None
        try:
            parsed_json = json.loads(output_text)
        except Exception:
            parsed_json = None

        field_prov, cert = align_fields_and_certify(
            observer, step_traces, calibrator=self.calibrator
        )

        total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        masses = [tr.pre_mask_acceptance_mass for tr in step_traces]
        mean_mass = (sum(masses) / len(masses)) if masses else 1.0

        return DecodeResult(
            text=output_text,
            raw_bytes=output_bytes,
            token_ids=tuple(generated_ids),
            parsed_json=parsed_json,
            is_valid_grammar=grammar_ok,
            is_valid_semantics=semantics_ok,
            mode=DecodeMode.STANDARD,
            total_steps=len(generated_ids),
            lm_forward_calls=lm_calls,
            jump_forward_tokens=jump_forward_count,
            healed_prefix_tokens=healed_backed_tokens,
            elapsed_ms=total_elapsed_ms,
            mean_acceptance_mass=mean_mass,
            log_grammar_mass_sum=log_mass_sum,
            step_traces=tuple(step_traces),
            backtracks=tuple(backtrack_events),
            field_provenance=field_prov,
            conformal_certificate=cert,
            schema_version_digest=self.schema_digest,
        )

    @staticmethod
    def _strip_healed_prefix(
        token_bytes: bytes,
        consumed_so_far: int,
        healed_target_len: int,
    ) -> tuple[int, bytes]:
        if consumed_so_far >= healed_target_len:
            return consumed_so_far, token_bytes
        need = healed_target_len - consumed_so_far
        if len(token_bytes) <= need:
            return consumed_so_far + len(token_bytes), b""
        return healed_target_len, token_bytes[need:]

    def _filter_mask_with_value_dfa(
        self,
        base_mask: VocabBitset,
        grammar_state: Any,
        mc: MaskCompiler,
        val_dfa: Any,
        val_q: int,
    ) -> VocabBitset:
        """Keep tokens in `base_mask` whose value-prefix bytes stay alive in `val_dfa`,
        and once a JSON delimiter `,`, `}`, `]`, or whitespace appears, `val_dfa` is accepting!"""
        allowed: list[int] = []
        delims = {0x20, 0x09, 0x0A, 0x0D, ord(","), ord("}"), ord("]")}
        for tid in base_mask.iter_set_ids():
            if tid == self.tokenizer.eos_token_id:
                if val_dfa.is_accepting(val_q) and mc.constraint.is_accepting(grammar_state):
                    allowed.append(tid)
                continue
            tb = self.tokenizer.token_bytes(tid)
            q = val_q
            ok = True
            for b in tb:
                if b in delims:
                    if not val_dfa.is_accepting(q):
                        ok = False
                    break
                q = val_dfa.advance_byte(q, b)
                if q < 0:
                    ok = False
                    break
            if ok:
                allowed.append(tid)
        return VocabBitset.from_token_ids(self.tokenizer.vocab_size, allowed)

    @staticmethod
    def _advance_value_dfa(val_dfa: Any, val_q: int, token_bytes: bytes) -> tuple[Any, int] | None:
        delims = {0x20, 0x09, 0x0A, 0x0D, ord(","), ord("}"), ord("]")}
        q = val_q
        for b in token_bytes:
            if b in delims:
                return None
            q = val_dfa.advance_byte(q, b)
            if q < 0:
                return None
        return (val_dfa, q)

    def _attempt_backtrack(
        self,
        violation: Any,
        backtracker: SemanticBacktrackController,
        mc: MaskCompiler,
        cache: Any,
        observer: StreamingJsonObserver,
        generated_ids: list[int],
        logits_history: list[Any],
        step_traces: list[DecodeStepTrace],
        backtrack_events: list[BacktrackEvent],
    ) -> tuple[Any, Any, float] | None:
        selected = backtracker.select_backjump_target(
            violation, generated_ids, mc.valid_token_mask
        )
        if selected is None:
            return None
        cp, banned_tid = selected
        from_step = len(generated_ids)
        target_step = cp.step_index

        saved_logits = logits_history[target_step]
        del generated_ids[target_step:]
        del logits_history[target_step:]
        del step_traces[cp.step_trace_len :]
        cache.truncate(cp.kv_seq_len)
        observer.restore(cp.observer_snapshot)

        backtrack_events.append(
            BacktrackEvent(
                attempt=backtracker.attempts_used,
                invariant_name=violation.invariant_name,
                reason=violation.reason,
                culprit_path=cp.field_path,
                rolled_back_from_step=from_step,
                rolled_back_to_step=target_step,
                banned_token_id=banned_tid,
            )
        )
        return cp.grammar_state, saved_logits, cp.log_mass_sum
