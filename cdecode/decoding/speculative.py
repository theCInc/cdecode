"""Grammar-Guided Speculative Constrained Decoding with Exact Masked Rejection Sampling.

Implements multi-token draft proposal over grammar-masked distributions `q_tilde` paired
with single-pass batched target verification `verify_block([K, V])` and exact residual
resampling `norm(max(0, p_tilde - q_tilde))` so the output sequence distribution is
provably identical to single-step constrained decoding from `target_lm`.
"""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

from cdecode.calibration.conformal import SplitConformalCalibrator
from cdecode.calibration.provenance import align_fields_and_certify
from cdecode.core.bitset import VocabBitset
from cdecode.core.errors import DecodeBudgetExceededError, UnsatisfiableConstraintError
from cdecode.core.math_ops import (
    DeterministicRNG,
    compute_masked_distribution,
    filter_and_renormalize_probs,
    sample_categorical,
)
from cdecode.core.types import (
    DecodeConfig,
    DecodeMode,
    DecodeResult,
    DecodeStepTrace,
    GrammarConstraint,
    SpeculativeStats,
    TokenizerProtocol,
)
from cdecode.lm.adapters import PromptLookupDrafter
from cdecode.lm.transformer import LanguageModel
from cdecode.semantics.streaming_json import StreamingJsonObserver
from cdecode.vocab.mask_compiler import MaskCompiler


class SpeculativeConstrainedDecoder:
    """Speculative draft-and-verify decoder preserving exact grammar-masked target distributions."""

    def __init__(
        self,
        target_lm: LanguageModel,
        tokenizer: TokenizerProtocol,
        constraint: GrammarConstraint,
        *,
        draft_lm: LanguageModel | None = None,
        mask_compiler: MaskCompiler | None = None,
        calibrator: SplitConformalCalibrator | None = None,
        schema_digest: str | None = None,
    ) -> None:
        self.target_lm = target_lm
        self.draft_lm = draft_lm
        self.tokenizer = tokenizer
        self.constraint = constraint
        self.mask_compiler = mask_compiler or MaskCompiler.from_tokenizer(constraint, tokenizer)
        self.calibrator = calibrator
        self.schema_digest = schema_digest

    def decode(
        self,
        prompt: str | Sequence[int] = "",
        *,
        config: DecodeConfig | None = None,
    ) -> DecodeResult:
        cfg = config or DecodeConfig(mode=DecodeMode.SPECULATIVE)
        t_start = time.perf_counter()
        rng = DeterministicRNG(cfg.sampling.seed)
        k_draft = max(1, cfg.speculative_draft_k)

        prompt_ids = (
            self.tokenizer.encode(prompt) if isinstance(prompt, str) else [int(x) for x in prompt]
        )

        target_cache = self.target_lm.new_cache()
        current_target_logits: Any = self.target_lm.prefill(prompt_ids, target_cache)
        pending_target_tokens: list[int] = []
        target_calls = 1

        draft_cache: Any = None
        current_draft_logits: Any = None
        pld: PromptLookupDrafter | None = None
        if self.draft_lm is not None:
            draft_cache = self.draft_lm.new_cache()
            current_draft_logits = self.draft_lm.prefill(prompt_ids, draft_cache)
        else:
            pld = PromptLookupDrafter(prompt_ids)

        mc = self.mask_compiler
        state = mc.constraint.initial_state()
        observer = StreamingJsonObserver()

        generated_ids: list[int] = []
        step_traces: list[DecodeStepTrace] = []
        log_mass_sum = 0.0

        draft_rounds = 0
        draft_proposed = 0
        draft_accepted = 0
        bonus_emitted = 0
        jump_forward_tokens = 0
        finished = False

        while not finished and len(generated_ids) < cfg.max_new_tokens:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if elapsed_ms > cfg.max_time_ms:
                raise DecodeBudgetExceededError(
                    f"Speculative decoding exceeded time budget ({elapsed_ms:.1f}ms)",
                    max_tokens=cfg.max_new_tokens,
                    elapsed_ms=elapsed_ms,
                )

            # 1. Deterministic Jump-Forward fusion before drafting
            if cfg.enable_jump_forward:
                jf_ids, jf_next_state = mc.compute_jump_forward_tokens(state)
                if len(jf_ids) >= 2 and len(generated_ids) + len(jf_ids) <= cfg.max_new_tokens:
                    feed_ids = pending_target_tokens + jf_ids
                    t_block = self.target_lm.verify_block(feed_ids, target_cache)
                    target_calls += 1
                    p_off = len(pending_target_tokens)
                    if p_off > 0:
                        current_target_logits = t_block[p_off - 1]
                        pending_target_tokens.clear()
                    first_mask = VocabBitset.from_token_ids(self.tokenizer.vocab_size, [jf_ids[0]])
                    first_dist = compute_masked_distribution(current_target_logits, first_mask, temperature=1.0)
                    jf_t_block = t_block[p_off:]
                    if self.draft_lm is not None:
                        d_block = self.draft_lm.verify_block(jf_ids, draft_cache)
                        current_draft_logits = d_block[-1]

                    for idx, j_tid in enumerate(jf_ids):
                        s_idx = len(generated_ids)
                        tb = self.tokenizer.token_bytes(j_tid)
                        if idx == 0:
                            d_st = first_dist
                        else:
                            m1 = VocabBitset.from_token_ids(self.tokenizer.vocab_size, [j_tid])
                            d_st = compute_masked_distribution(jf_t_block[idx - 1], m1, temperature=1.0)
                        generated_ids.append(j_tid)
                        log_mass_sum += d_st.log_acceptance_mass
                        c_path = observer.current_path
                        observer.feed_token(s_idx, tb)
                        if cfg.record_step_traces:
                            step_traces.append(
                                DecodeStepTrace(
                                    step=s_idx,
                                    token_id=j_tid,
                                    token_bytes=tb,
                                    is_forced_structural=True,
                                    is_jump_forward=True,
                                    valid_vocab_count=1,
                                    pre_mask_acceptance_mass=d_st.acceptance_mass,
                                    raw_token_logprob=d_st.raw_logprobs[j_tid],
                                    masked_token_logprob=0.0,
                                    masked_entropy=0.0,
                                    top1_top2_margin=1.0,
                                    json_path=c_path,
                                    mask_compile_us=0.0,
                                )
                            )
                    jump_forward_tokens += len(jf_ids)
                    state = jf_next_state
                    current_target_logits = jf_t_block[-1]
                    if mc.constraint.is_accepting(state) and not mc.constraint.valid_next_bytes(state):
                        break
                    continue

            # 2. Draft up to `budget_k` grammar-valid tokens
            budget_k = min(k_draft, cfg.max_new_tokens - len(generated_ids))
            draft_tokens: list[int] = []
            draft_states_before: list[Any] = []
            draft_masks: list[VocabBitset] = []
            draft_compile_us: list[float] = []
            draft_q_probs: list[list[float]] = []

            base_target_kv_len = target_cache.seq_len
            base_draft_kv_len = draft_cache.seq_len if draft_cache is not None else 0
            saved_draft_entry_logits = current_draft_logits

            sim_state = state
            sim_draft_logits = current_draft_logits
            sim_context = prompt_ids + generated_ids

            for d_step in range(budget_k):
                if mc.constraint.is_accepting(sim_state) and not mc.constraint.valid_next_bytes(sim_state):
                    break
                mask, comp_us = mc.valid_token_mask(sim_state)
                if mask.is_empty():
                    if d_step == 0:
                        raise UnsatisfiableConstraintError(
                            "Empty grammar mask at start of speculative round",
                            step=len(generated_ids),
                        )
                    break

                if self.draft_lm is not None:
                    q_raw_logits = sim_draft_logits
                else:
                    assert pld is not None
                    q_raw_logits = pld.propose_logit_bias(sim_context, self.tokenizer.vocab_size)

                q_dist = compute_masked_distribution(
                    q_raw_logits,
                    mask,
                    temperature=0.0 if cfg.sampling.greedy else cfg.sampling.temperature,
                )
                q_tilde = filter_and_renormalize_probs(q_dist.masked_probs, cfg.sampling)
                d_tid = sample_categorical(q_tilde, rng)

                draft_tokens.append(d_tid)
                draft_states_before.append(sim_state)
                draft_masks.append(mask)
                draft_compile_us.append(comp_us)
                draft_q_probs.append(q_tilde)

                if d_tid == self.tokenizer.eos_token_id:
                    break

                sim_state = mc.advance_token(sim_state, d_tid)
                sim_context = sim_context + [d_tid]
                if self.draft_lm is not None and d_step + 1 < budget_k:
                    sim_draft_logits = self.draft_lm.step(d_tid, draft_cache)

            if not draft_tokens:
                break

            draft_rounds += 1
            m = len(draft_tokens)
            draft_proposed += m

            # 3. Single fused batched target verification forward pass!
            # Fuses any deferred `pending_target_tokens` (from the prior round's rejected/bonus token)
            # together with `non_eos_draft` into ONE `verify_block` call — guaranteeing <= 1 target
            # forward call per round even under 0% draft acceptance!
            non_eos_draft = [t for t in draft_tokens if t != self.tokenizer.eos_token_id]
            p_off = len(pending_target_tokens)
            verify_input = pending_target_tokens + non_eos_draft
            target_block_logits: list[Any] = []
            if verify_input:
                raw_block = self.target_lm.verify_block(verify_input, target_cache)
                target_calls += 1
                if p_off > 0:
                    current_target_logits = raw_block[p_off - 1]
                    base_target_kv_len += p_off
                    pending_target_tokens.clear()
                target_block_logits = raw_block[p_off:]

            # `target_logits_at[j]` gives target logits predicting `draft_tokens[j]`
            def _target_logits_for_pos(j: int) -> Any:
                return current_target_logits if j == 0 else target_block_logits[j - 1]

            # 4. Exact Leviathan-Kalman-Matias Masked Rejection Sampling
            all_accepted = True
            for j in range(m):
                d_tid = draft_tokens[j]
                s_before = draft_states_before[j]
                mask_j = draft_masks[j]
                q_tilde = draft_q_probs[j]
                t_logits_j = _target_logits_for_pos(j)

                p_dist = compute_masked_distribution(
                    t_logits_j,
                    mask_j,
                    temperature=0.0 if cfg.sampling.greedy else cfg.sampling.temperature,
                )
                p_tilde = filter_and_renormalize_probs(p_dist.masked_probs, cfg.sampling)

                q_val = q_tilde[d_tid]
                p_val = p_tilde[d_tid]
                accept_prob = 1.0 if p_val >= q_val else (p_val / max(q_val, 1e-30))
                u = 0.0 if cfg.sampling.greedy else rng.uniform()

                if u <= accept_prob:
                    draft_accepted += 1
                    if d_tid == self.tokenizer.eos_token_id:
                        finished = True
                        all_accepted = False  # No bonus token after EOS
                        break

                    self._commit_accepted_token(
                        token_id=d_tid,
                        state_before=s_before,
                        mask=mask_j,
                        p_dist=p_dist,
                        compile_us=draft_compile_us[j],
                        observer=observer,
                        generated_ids=generated_ids,
                        step_traces=step_traces,
                        record_traces=cfg.record_step_traces,
                    )
                    log_mass_sum += p_dist.log_acceptance_mass
                    state = mc.advance_token(s_before, d_tid)
                else:
                    # Rejected at index `j`! Sample exact residual `norm(max(0, p_tilde - q_tilde))`
                    all_accepted = False
                    residual = [max(0.0, p_tilde[v] - q_tilde[v]) for v in range(self.tokenizer.vocab_size)]
                    res_sum = sum(residual)
                    if res_sum > 1e-15:
                        inv_r = 1.0 / res_sum
                        res_probs = [r * inv_r for r in residual]
                    else:
                        res_probs = p_tilde
                    corr_tid = sample_categorical(res_probs, rng)

                    # Synchronize target & draft KV caches back to `base_target_kv_len + j`
                    target_cache.truncate(base_target_kv_len + j)
                    if self.draft_lm is not None:
                        draft_cache.truncate(base_draft_kv_len)
                        replay_ids = draft_tokens[:j]
                        if corr_tid != self.tokenizer.eos_token_id:
                            replay_ids.append(corr_tid)
                        if replay_ids:
                            d_outs = self.draft_lm.verify_block(replay_ids, draft_cache)
                            current_draft_logits = d_outs[-1]
                        else:
                            current_draft_logits = saved_draft_entry_logits

                    if corr_tid == self.tokenizer.eos_token_id:
                        finished = True
                        break

                    self._commit_accepted_token(
                        token_id=corr_tid,
                        state_before=s_before,
                        mask=mask_j,
                        p_dist=p_dist,
                        compile_us=draft_compile_us[j],
                        observer=observer,
                        generated_ids=generated_ids,
                        step_traces=step_traces,
                        record_traces=cfg.record_step_traces,
                    )
                    log_mass_sum += p_dist.log_acceptance_mass
                    state = mc.advance_token(s_before, corr_tid)

                    if mc.constraint.is_accepting(state) and not mc.constraint.valid_next_bytes(state):
                        finished = True
                        break

                    # Defer feeding `corr_tid` to `target_lm` until next round's fused `verify_block`!
                    pending_target_tokens = [corr_tid]
                    break

            # 5. Bonus Token when all `m` non-EOS draft tokens were accepted!
            if all_accepted and not finished:
                if mc.constraint.is_accepting(state) and not mc.constraint.valid_next_bytes(state):
                    finished = True
                    break

                if self.draft_lm is not None:
                    current_draft_logits = self.draft_lm.step(draft_tokens[-1], draft_cache)

                if len(generated_ids) >= cfg.max_new_tokens:
                    break

                bonus_logits = target_block_logits[-1]
                bonus_mask, b_comp_us = mc.valid_token_mask(state)
                if bonus_mask.is_empty():
                    raise UnsatisfiableConstraintError(
                        "Empty grammar mask at bonus token position", step=len(generated_ids)
                    )
                b_dist = compute_masked_distribution(
                    bonus_logits,
                    bonus_mask,
                    temperature=0.0 if cfg.sampling.greedy else cfg.sampling.temperature,
                )
                b_probs = filter_and_renormalize_probs(b_dist.masked_probs, cfg.sampling)
                bonus_tid = sample_categorical(b_probs, rng)

                if bonus_tid == self.tokenizer.eos_token_id:
                    finished = True
                    break

                bonus_emitted += 1
                self._commit_accepted_token(
                    token_id=bonus_tid,
                    state_before=state,
                    mask=bonus_mask,
                    p_dist=b_dist,
                    compile_us=b_comp_us,
                    observer=observer,
                    generated_ids=generated_ids,
                    step_traces=step_traces,
                    record_traces=cfg.record_step_traces,
                )
                log_mass_sum += b_dist.log_acceptance_mass
                state = mc.advance_token(state, bonus_tid)

                if mc.constraint.is_accepting(state) and not mc.constraint.valid_next_bytes(state):
                    finished = True
                    break

                if len(generated_ids) < cfg.max_new_tokens:
                    pending_target_tokens = [bonus_tid]
                    if self.draft_lm is not None:
                        current_draft_logits = self.draft_lm.step(bonus_tid, draft_cache)

        output_bytes = self.tokenizer.decode_bytes(generated_ids)
        output_text = output_bytes.decode("utf-8", errors="replace")
        observer.flush_eof()
        grammar_ok = mc.constraint.is_accepting(state)

        parsed_json: Any = None
        try:
            parsed_json = json.loads(output_text)
        except Exception:
            parsed_json = None

        field_prov, cert = align_fields_and_certify(observer, step_traces, calibrator=self.calibrator)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        masses = [tr.pre_mask_acceptance_mass for tr in step_traces]
        mean_mass = (sum(masses) / len(masses)) if masses else 1.0

        spec_stats = SpeculativeStats(
            draft_rounds=draft_rounds,
            draft_tokens_proposed=draft_proposed,
            draft_tokens_accepted=draft_accepted,
            bonus_tokens_emitted=bonus_emitted,
            target_forward_calls=target_calls,
            jump_forward_tokens=jump_forward_tokens,
        )

        return DecodeResult(
            text=output_text,
            raw_bytes=output_bytes,
            token_ids=tuple(generated_ids),
            parsed_json=parsed_json,
            is_valid_grammar=grammar_ok,
            is_valid_semantics=True,
            mode=DecodeMode.SPECULATIVE,
            total_steps=len(generated_ids),
            lm_forward_calls=target_calls,
            jump_forward_tokens=jump_forward_tokens,
            healed_prefix_tokens=0,
            elapsed_ms=elapsed_ms,
            mean_acceptance_mass=mean_mass,
            log_grammar_mass_sum=log_mass_sum,
            step_traces=tuple(step_traces),
            field_provenance=field_prov,
            conformal_certificate=cert,
            speculative_stats=spec_stats,
            schema_version_digest=self.schema_digest,
        )

    def _commit_accepted_token(
        self,
        *,
        token_id: int,
        state_before: Any,
        mask: VocabBitset,
        p_dist: Any,
        compile_us: float,
        observer: StreamingJsonObserver,
        generated_ids: list[int],
        step_traces: list[DecodeStepTrace],
        record_traces: bool,
    ) -> None:
        s_idx = len(generated_ids)
        tb = self.tokenizer.token_bytes(token_id)
        valid_cnt = mask.count()
        is_forced = valid_cnt == 1 or len(self.mask_compiler.constraint.valid_next_bytes(state_before)) <= 1
        c_path = observer.current_path
        generated_ids.append(token_id)
        observer.feed_token(s_idx, tb)
        if record_traces:
            step_traces.append(
                DecodeStepTrace(
                    step=s_idx,
                    token_id=token_id,
                    token_bytes=tb,
                    is_forced_structural=is_forced,
                    is_jump_forward=False,
                    valid_vocab_count=valid_cnt,
                    pre_mask_acceptance_mass=p_dist.acceptance_mass,
                    raw_token_logprob=p_dist.raw_logprobs[token_id],
                    masked_token_logprob=p_dist.masked_logprobs[token_id],
                    masked_entropy=p_dist.masked_entropy,
                    top1_top2_margin=p_dist.top1_top2_margin,
                    json_path=c_path,
                    mask_compile_us=compile_us,
                )
            )
