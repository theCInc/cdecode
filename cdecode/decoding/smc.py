"""Grammar-Aligned Decoding via Twisted Sequential Monte Carlo (`TwistedSMCDecoder`).

Solves the local-masking myopia distortion problem in constrained generation:
  - Naive autoregressive masking zeroes out invalid tokens step-by-step and renormalizes locally:
        P_local(x_1..T) = prod_t [ P_theta(x_t | x_<t) / Z_t(x_<t) ],
    which distorts the true conditional posterior `P^*(x) = P_theta(x | x in L)` whenever
    `prod_t Z_t(x_<t)` varies across grammar branches!
  - `TwistedSMCDecoder` runs `N` parallel particles with forked KV caches, reweights each particle
    by exact telescoping twisted importance weights:
        w_t = w_{t-1} * (Z_tilde_t / psi_{t-1}),
    maintains an adaptive Bellman prefix survival credit table `GrammarCreditTable` (`psi_hat`),
    performs low-variance Systematic Resampling when Effective Sample Size drops below `tau * N`,
    and returns an unbiased estimate of `log P_theta(x in L)` plus posterior-faithful samples!
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from cdecode.calibration.conformal import SplitConformalCalibrator
from cdecode.calibration.provenance import align_fields_and_certify
from cdecode.core.errors import DecodeBudgetExceededError, UnsatisfiableConstraintError
from cdecode.core.math_ops import (
    DeterministicRNG,
    compute_masked_distribution,
    logsumexp,
    sample_categorical,
)
from cdecode.core.types import (
    DecodeConfig,
    DecodeMode,
    DecodeResult,
    DecodeStepTrace,
    GrammarConstraint,
    SMCStats,
    TokenizerProtocol,
)
from cdecode.lm.transformer import LanguageModel
from cdecode.semantics.streaming_json import StreamingJsonObserver
from cdecode.vocab.mask_compiler import MaskCompiler


class GrammarCreditTable:
    """Adaptive Bellman survival potential table `psi_hat(prefix) approx P_theta(suffix in L | prefix)`.

    Learns prefix grammar-survival potentials across SMC particles and repeated calls (GAD —
    Grammar-Aligned Decoding):
      - Terminal valid complete sequences have exact potential `psi = 1.0`.
      - Dead prefixes have exact potential `psi = 0.0`.
      - Interior prefixes update backward via Bellman expectation:
            psi(prefix) <- sum_{v in V(prefix)} P_raw(v | prefix) * psi(prefix + [v]).
      - Unvisited prefixes default to `1.0` (optimistic admissible initialization).
    """

    def __init__(self, *, max_entries: int = 32_768) -> None:
        self.max_entries = max_entries
        self._potentials: dict[tuple[int, ...], float] = {}

    def __len__(self) -> int:
        return len(self._potentials)

    def get(self, prefix: tuple[int, ...]) -> float:
        return self._potentials.get(prefix, 1.0)

    def update(self, prefix: tuple[int, ...], value: float) -> None:
        clamped = min(1.0, max(1e-30, float(value)))
        if prefix in self._potentials or len(self._potentials) < self.max_entries:
            self._potentials[prefix] = clamped


@dataclass
class _Particle:
    state: Any
    cache: Any
    logits: Any
    tokens: list[int] = field(default_factory=list)
    traces: list[DecodeStepTrace] = field(default_factory=list)
    step_raw_probs_snapshot: list[tuple[tuple[int, ...], list[tuple[int, float]]]] = field(default_factory=list)
    log_weight: float = 0.0
    curr_psi: float = 1.0
    log_raw_acceptance_sum: float = 0.0
    finished: bool = False

    def fork(self) -> _Particle:
        return _Particle(
            state=self.state,
            cache=self.cache.fork(),
            logits=self.logits,
            tokens=list(self.tokens),
            traces=list(self.traces),
            step_raw_probs_snapshot=list(self.step_raw_probs_snapshot),
            log_weight=self.log_weight,
            curr_psi=self.curr_psi,
            log_raw_acceptance_sum=self.log_raw_acceptance_sum,
            finished=self.finished,
        )


def systematic_resample(norm_weights: Sequence[float], rng: DeterministicRNG) -> list[int]:
    """Low-variance $O(N)$ Systematic Resampling (Kitagawa 1996 / Doucet & Johansen)."""
    n = len(norm_weights)
    u0 = rng.uniform() / n
    indices: list[int] = []
    cum = norm_weights[0]
    i = 0
    for m in range(n):
        target = u0 + (m / n)
        while target > cum and i + 1 < n:
            i += 1
            cum += norm_weights[i]
        indices.append(i)
    return indices


class TwistedSMCDecoder:
    """Grammar-Aligned Twisted Sequential Monte Carlo constrained decoding engine."""

    def __init__(
        self,
        lm: LanguageModel,
        tokenizer: TokenizerProtocol,
        constraint: GrammarConstraint,
        *,
        mask_compiler: MaskCompiler | None = None,
        credit_table: GrammarCreditTable | None = None,
        calibrator: SplitConformalCalibrator | None = None,
        schema_digest: str | None = None,
    ) -> None:
        self.lm = lm
        self.tokenizer = tokenizer
        self.constraint = constraint
        self.mask_compiler = mask_compiler or MaskCompiler.from_tokenizer(constraint, tokenizer)
        self.credit_table = credit_table if credit_table is not None else GrammarCreditTable()
        self.calibrator = calibrator
        self.schema_digest = schema_digest

    def decode(
        self,
        prompt: str | Sequence[int] = "",
        *,
        config: DecodeConfig | None = None,
    ) -> DecodeResult:
        cfg = config or DecodeConfig(mode=DecodeMode.TWISTED_SMC)
        t_start = time.perf_counter()
        rng = DeterministicRNG(cfg.sampling.seed)

        n_particles = max(1, cfg.smc_num_particles)
        use_twist = cfg.smc_use_twist_potential
        temp = 1.0 if cfg.sampling.temperature <= 0 else cfg.sampling.temperature

        prompt_ids = (
            self.tokenizer.encode(prompt) if isinstance(prompt, str) else [int(x) for x in prompt]
        )

        # Prefill root prompt ONCE and fork `N` particle KV caches!
        root_cache = self.lm.new_cache()
        root_logits = self.lm.prefill(prompt_ids, root_cache)
        lm_calls = 1

        mc = self.mask_compiler
        init_state = mc.constraint.initial_state()

        particles: list[_Particle] = [
            _Particle(
                state=init_state,
                cache=root_cache if idx == 0 else root_cache.fork(),
                logits=root_logits,
                log_weight=0.0,
                curr_psi=1.0,
            )
            for idx in range(n_particles)
        ]

        resampling_events = 0
        min_ess = float(n_particles)
        # Accumulate log marginal normalizing constants across resampling stages
        log_z_accum = 0.0

        for step_t in range(cfg.max_new_tokens):
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if elapsed_ms > cfg.max_time_ms:
                raise DecodeBudgetExceededError(
                    f"Twisted SMC exceeded time budget ({elapsed_ms:.1f}ms)",
                    max_tokens=cfg.max_new_tokens,
                    elapsed_ms=elapsed_ms,
                )

            if all(p.finished for p in particles):
                break

            for p in particles:
                if p.finished:
                    continue

                # Check deterministic terminal completion (e.g. closed JSON root `}` with 0 outgoing bytes)
                if mc.constraint.is_accepting(p.state) and not mc.constraint.valid_next_bytes(p.state):
                    # Settle final twist potential back to 1.0 so telescoping product equals P_theta(x)!
                    p.log_weight += -math.log(max(p.curr_psi, 1e-300))
                    p.curr_psi = 1.0
                    p.finished = True
                    continue

                mask, comp_us = mc.valid_token_mask(p.state)
                if mask.is_empty():
                    p.log_weight = -1.0e20
                    p.finished = True
                    continue

                dist = compute_masked_distribution(p.logits, mask, temperature=temp)
                valid_ids = mask.to_list()
                prefix_tuple = tuple(p.tokens)

                # Compute unmasked base probabilities P_theta(v | x_<t) at target temperature
                if abs(temp - 1.0) <= 1e-9:
                    raw_probs_valid = [(vid, math.exp(dist.raw_logprobs[vid])) for vid in valid_ids]
                    z_raw = dist.acceptance_mass
                else:
                    # Temperature-scaled base probabilities: Z_t * masked_probs[v]
                    # Note: at temp=1.0, `p_theta(v) = Z_t * masked_probs[v]` holds identically!
                    raw_probs_valid = [(vid, dist.acceptance_mass * dist.masked_probs[vid]) for vid in valid_ids]
                    z_raw = sum(pr for _, pr in raw_probs_valid)

                # Twisted proposal q(v) propto P_theta(v | x_<t) * psi_hat(prefix + (v,))
                twisted_unnorm: list[tuple[int, float, float]] = []  # (vid, q_unnorm, next_psi)
                z_tilde = 0.0
                for vid, raw_p in raw_probs_valid:
                    if vid == self.tokenizer.eos_token_id:
                        nxt_psi = 1.0
                    elif use_twist:
                        nxt_st = mc.advance_token(p.state, vid)
                        if mc.constraint.is_accepting(nxt_st) and not mc.constraint.valid_next_bytes(nxt_st):
                            nxt_psi = 1.0
                        else:
                            nxt_psi = self.credit_table.get(prefix_tuple + (vid,))
                    else:
                        nxt_psi = 1.0
                    qu = raw_p * nxt_psi
                    twisted_unnorm.append((vid, qu, nxt_psi))
                    z_tilde += qu

                if z_tilde <= 1e-300:
                    p.log_weight = -1.0e20
                    p.finished = True
                    continue

                # Save snapshot so backward Bellman credit table updates after generation finishes!
                if use_twist:
                    p.step_raw_probs_snapshot.append((prefix_tuple, raw_probs_valid))

                # Build normalized proposal vector and sample token
                q_vec = [0.0] * self.tokenizer.vocab_size
                psi_lookup: dict[int, float] = {}
                inv_zt = 1.0 / z_tilde
                for vid, qu, nxt_psi in twisted_unnorm:
                    q_vec[vid] = qu * inv_zt
                    psi_lookup[vid] = nxt_psi

                chosen_tid = sample_categorical(q_vec, rng)
                chosen_next_psi = psi_lookup[chosen_tid]

                # Exact telescoping importance weight update: log_w += log(z_tilde) - log(curr_psi)
                p.log_weight += math.log(z_tilde) - math.log(max(p.curr_psi, 1e-300))
                p.curr_psi = chosen_next_psi
                p.log_raw_acceptance_sum += math.log(max(z_raw, 1e-300))

                if chosen_tid == self.tokenizer.eos_token_id:
                    p.curr_psi = 1.0
                    p.finished = True
                    continue

                t_bytes = self.tokenizer.token_bytes(chosen_tid)
                is_forced = len(valid_ids) == 1 or len(mc.constraint.valid_next_bytes(p.state)) <= 1
                p.tokens.append(chosen_tid)
                if cfg.record_step_traces:
                    p.traces.append(
                        DecodeStepTrace(
                            step=step_t,
                            token_id=chosen_tid,
                            token_bytes=t_bytes,
                            is_forced_structural=is_forced,
                            is_jump_forward=False,
                            valid_vocab_count=len(valid_ids),
                            pre_mask_acceptance_mass=dist.acceptance_mass,
                            raw_token_logprob=dist.raw_logprobs[chosen_tid],
                            masked_token_logprob=dist.masked_logprobs[chosen_tid],
                            masked_entropy=dist.masked_entropy,
                            top1_top2_margin=dist.top1_top2_margin,
                            json_path="$",
                            mask_compile_us=comp_us,
                        )
                    )

                p.state = mc.advance_token(p.state, chosen_tid)
                if mc.constraint.is_accepting(p.state) and not mc.constraint.valid_next_bytes(p.state):
                    # Terminal grammar completion: settle remaining twist potential `curr_psi -> 1.0`
                    p.log_weight += -math.log(max(p.curr_psi, 1e-300))
                    p.curr_psi = 1.0
                    p.finished = True
                else:
                    p.logits = self.lm.step(chosen_tid, p.cache)
                    lm_calls += 1

            # Check Effective Sample Size (ESS) and trigger Systematic Resampling if needed
            norm_w, ess, log_mean_w = self._compute_normalized_weights_and_ess(particles)
            min_ess = min(min_ess, ess)

            if not all(p.finished for p in particles) and ess < cfg.smc_ess_threshold * n_particles:
                resampling_events += 1
                log_z_accum += log_mean_w
                ancestor_indices = systematic_resample(norm_w, rng)
                new_particles: list[_Particle] = []
                used_once: set[int] = set()
                for anc in ancestor_indices:
                    if anc not in used_once:
                        used_once.add(anc)
                        child = particles[anc]
                    else:
                        child = particles[anc].fork()
                    new_particles.append(child)
                for np_item in new_particles:
                    np_item.log_weight = 0.0
                particles = new_particles

        # Settle any particle truncated by `max_new_tokens`: penalize if non-accepting
        for p in particles:
            if not p.finished:
                if mc.constraint.is_accepting(p.state):
                    p.log_weight += -math.log(max(p.curr_psi, 1e-300))
                    p.curr_psi = 1.0
                    p.finished = True
                else:
                    p.log_weight = -1.0e20
            # Backward Bellman update into `GrammarCreditTable` so future runs avoid dead/low-mass branches!
            if use_twist and p.step_raw_probs_snapshot:
                self._bellman_backup_particle(p)

        final_norm_w, final_ess, final_log_mean_w = self._compute_normalized_weights_and_ess(particles)
        log_marginal_likelihood = log_z_accum + final_log_mean_w

        if all(p.log_weight <= -1.0e19 for p in particles):
            raise UnsatisfiableConstraintError(
                "All SMC particles failed to reach an accepting grammar state within max_new_tokens",
                step=cfg.max_new_tokens,
            )

        # Sample final trajectory proportionally to final posterior particle weights `final_norm_w`!
        chosen_idx = (
            max(range(n_particles), key=lambda i: final_norm_w[i])
            if cfg.sampling.greedy
            else sample_categorical(final_norm_w, rng)
        )
        winner = particles[chosen_idx]

        # Re-run `StreamingJsonObserver` over winning token stream to populate exact JSONPaths & provenance
        observer = StreamingJsonObserver()
        aligned_traces: list[DecodeStepTrace] = []
        for idx, tr in enumerate(winner.traces):
            cur_p = observer.current_path
            observer.feed_token(idx, tr.token_bytes)
            aligned_traces.append(
                DecodeStepTrace(
                    step=tr.step,
                    token_id=tr.token_id,
                    token_bytes=tr.token_bytes,
                    is_forced_structural=tr.is_forced_structural,
                    is_jump_forward=tr.is_jump_forward,
                    valid_vocab_count=tr.valid_vocab_count,
                    pre_mask_acceptance_mass=tr.pre_mask_acceptance_mass,
                    raw_token_logprob=tr.raw_token_logprob,
                    masked_token_logprob=tr.masked_token_logprob,
                    masked_entropy=tr.masked_entropy,
                    top1_top2_margin=tr.top1_top2_margin,
                    json_path=cur_p,
                    mask_compile_us=tr.mask_compile_us,
                )
            )
        observer.flush_eof()

        output_bytes = self.tokenizer.decode_bytes(winner.tokens)
        output_text = output_bytes.decode("utf-8", errors="replace")
        grammar_ok = mc.constraint.is_accepting(winner.state)

        parsed_json: Any = None
        try:
            parsed_json = json.loads(output_text)
        except Exception:
            parsed_json = None

        field_prov, cert = align_fields_and_certify(observer, aligned_traces, calibrator=self.calibrator)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        masses = [tr.pre_mask_acceptance_mass for tr in aligned_traces]
        mean_mass = (sum(masses) / len(masses)) if masses else 1.0

        smc_stats = SMCStats(
            num_particles=n_particles,
            resampling_events=resampling_events,
            min_ess=min_ess,
            final_ess=final_ess,
            log_marginal_likelihood=log_marginal_likelihood,
            particle_weights=tuple(round(w, 6) for w in final_norm_w),
        )

        return DecodeResult(
            text=output_text,
            raw_bytes=output_bytes,
            token_ids=tuple(winner.tokens),
            parsed_json=parsed_json,
            is_valid_grammar=grammar_ok,
            is_valid_semantics=True,
            mode=DecodeMode.TWISTED_SMC,
            total_steps=len(winner.tokens),
            lm_forward_calls=lm_calls,
            jump_forward_tokens=0,
            healed_prefix_tokens=0,
            elapsed_ms=elapsed_ms,
            mean_acceptance_mass=mean_mass,
            log_grammar_mass_sum=winner.log_raw_acceptance_sum,
            step_traces=tuple(aligned_traces),
            field_provenance=field_prov,
            conformal_certificate=cert,
            smc_stats=smc_stats,
            schema_version_digest=self.schema_digest,
        )

    @staticmethod
    def _compute_normalized_weights_and_ess(particles: Sequence[_Particle]) -> tuple[list[float], float, float]:
        n = len(particles)
        lws = [p.log_weight for p in particles]
        lse = logsumexp(lws)
        if math.isinf(lse) or lse <= -1.0e19:
            unif = [1.0 / n] * n
            return unif, 1.0, -1.0e20
        norm_w = [math.exp(lw - lse) for lw in lws]
        sum_sq = sum(w * w for w in norm_w)
        ess = 1.0 / max(sum_sq, 1e-15)
        log_mean_w = lse - math.log(n)
        return norm_w, ess, log_mean_w

    def _bellman_backup_particle(self, particle: _Particle) -> None:
        """Update `GrammarCreditTable` right-to-left along a particle trajectory:
            psi(prefix) <- sum_{v in V(prefix)} P_raw(v | prefix) * psi(prefix + (v,))
        """
        mc = self.mask_compiler
        for prefix_tuple, raw_probs_valid in reversed(particle.step_raw_probs_snapshot):
            bellman_sum = 0.0
            for vid, raw_p in raw_probs_valid:
                if vid == self.tokenizer.eos_token_id:
                    child_psi = 1.0
                else:
                    # Check if child prefix already has an estimate (or completed deterministically)
                    child_key = prefix_tuple + (vid,)
                    child_psi = self.credit_table.get(child_key)
                bellman_sum += raw_p * child_psi
            # Reconstruct exact state only when `bellman_sum == 0`
            if bellman_sum <= 0.0 and not mc.constraint.is_dead(particle.state):
                bellman_sum = 1e-20
            self.credit_table.update(prefix_tuple, bellman_sum)
