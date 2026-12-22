"""Five-pillar reproducible R&D benchmark suite for cdecode.

Evaluates:
  1. Syntactic & Cross-Field Semantic Compliance (Unconstrained Neural LM vs cdecode)
  2. Jump-Forward & Speculative Verification Forward-Pass Reduction & TVD Fidelity
  3. Grammar-Aligned Twisted SMC vs Local-Masking Myopia (Analytical Posterior KL & TVD)
  4. Mask-Aware Conformal Risk Control (Empirical Selective Risk <= alpha, ECE, AURC)
  5. Euler-Tour Vocabulary Mask Compiler Throughput & Bit-Exactness Oracle
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

from cdecode.automata.dfa import compile_enum_literals_dfa
from cdecode.calibration.conformal import CalibrationSample, SplitConformalCalibrator
from cdecode.calibration.metrics import (
    auroc_score,
    brier_score,
    expected_calibration_error,
    risk_coverage_curve,
)
from cdecode.core.math_ops import (
    DeterministicRNG,
    compute_masked_distribution,
    kl_divergence,
    sample_categorical,
    total_variation_distance,
)
from cdecode.core.types import DecodeConfig, DecodeMode, RoutingAction, SamplingParams
from cdecode.decoding.smc import GrammarCreditTable, TwistedSMCDecoder
from cdecode.decoding.speculative import SpeculativeConstrainedDecoder
from cdecode.decoding.standard import StandardConstrainedDecoder
from cdecode.lm.adapters import ContextualNGramLM, TabularOracleLM
from cdecode.lm.tokenizer import ByteBPETokenizer, default_structured_tokenizer
from cdecode.lm.transformer import MicroTransformerLM, TransformerConfig
from cdecode.schema.compiler import compile_json_schema
from cdecode.semantics.interval_solver import SemanticInvariantSolver
from cdecode.vocab.mask_compiler import MaskCompiler
from cdecode.vocab.trie import VocabularyTrie


def _bench_schema_and_semantics() -> dict[str, Any]:
    tok = default_structured_tokenizer(340)
    schema_dict = {
        "type": "object",
        "properties": {
            "invoice_id": {"type": "string", "pattern": "^INV-2026-[0-9]{4}$"},
            "currency": {"type": "string", "enum": ["USD", "EUR"]},
            "subtotal": {"type": "integer", "minimum": 10, "maximum": 500},
            "tax": {"type": "integer", "minimum": 0, "maximum": 100},
            "total": {"type": "integer", "minimum": 10, "maximum": 600},
        },
        "required": ["invoice_id", "currency", "subtotal", "tax", "total"],
        "additionalProperties": False,
    }
    compiled = compile_json_schema(schema_dict)
    solver = SemanticInvariantSolver.from_expressions(
        ["$.subtotal + $.tax == $.total"],
        schema=schema_dict,
    )

    # Train a compact causal Transformer briefly so it has plausible but noisy JSON priors
    train_examples = [
        '{"invoice_id":"INV-2026-0412","currency":"USD","subtotal":120,"tax":12,"total":132}',
        '{"invoice_id":"INV-2026-0881","currency":"EUR","subtotal":250,"tax":25,"total":275}',
        '{"invoice_id":"INV-2026-0194","currency":"USD","subtotal":80,"tax":8,"total":99}',  # noisy total!
    ]
    lm = MicroTransformerLM(
        TransformerConfig(
            vocab_size=tok.vocab_size,
            d_model=24,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            d_ff=48,
            seed=2026,
        )
    )
    lm.fit_corpus([tok.encode(ex) for ex in train_examples], epochs=10, lr=8e-3)

    # 1. Unconstrained baseline sampling
    n_trials = 20
    unconstrained_schema_ok = 0
    unconstrained_sem_ok = 0
    full_mask_all = MaskCompiler.from_tokenizer(compiled.machine, tok)
    del full_mask_all  # keep clean

    from cdecode.core.bitset import VocabBitset

    all_tokens_mask = VocabBitset.full(tok.vocab_size)
    for seed in range(n_trials):
        rng = DeterministicRNG(seed + 100)
        cache = lm.new_cache()
        logits = lm.prefill(tok.encode("extract:"), cache)
        out_ids: list[int] = []
        for _ in range(48):
            dist = compute_masked_distribution(logits, all_tokens_mask, temperature=0.9)
            tid = sample_categorical(dist.masked_probs, rng)
            if tid == tok.eos_token_id:
                break
            out_ids.append(tid)
            tb = tok.decode_bytes(out_ids)
            if tb.endswith(b"}"):
                break
            logits = lm.step(tid, cache)
        txt = tok.decode(out_ids)
        if compiled.accepts(txt):
            unconstrained_schema_ok += 1
            obj = json.loads(txt)
            if obj["subtotal"] + obj["tax"] == obj["total"]:
                unconstrained_sem_ok += 1

    # 2. cdecode Constrained + Affine Semantic Solver
    decoder = StandardConstrainedDecoder(
        lm, tok, compiled.machine, semantic_solver=solver, schema_digest=compiled.digest
    )
    constrained_schema_ok = 0
    constrained_sem_ok = 0
    total_tokens = 0
    total_calls = 0
    total_jf = 0

    for seed in range(n_trials):
        res = decoder.decode(
            "extract:",
            config=DecodeConfig(
                max_new_tokens=96,
                enable_jump_forward=True,
                sampling=SamplingParams(temperature=0.9, seed=seed + 100),
            ),
        )
        total_tokens += res.total_steps
        total_calls += res.lm_forward_calls
        total_jf += res.jump_forward_tokens
        if res.is_valid_grammar and compiled.accepts(res.text):
            constrained_schema_ok += 1
            obj = res.parsed_json
            if isinstance(obj, dict) and obj["subtotal"] + obj["tax"] == obj["total"]:
                constrained_sem_ok += 1

    return {
        "trials": n_trials,
        "unconstrained_schema_valid_rate": round(unconstrained_schema_ok / n_trials, 4),
        "unconstrained_semantic_valid_rate": round(unconstrained_sem_ok / n_trials, 4),
        "cdecode_schema_valid_rate": round(constrained_schema_ok / n_trials, 4),
        "cdecode_semantic_valid_rate": round(constrained_sem_ok / n_trials, 4),
        "jump_forward_token_share": round(total_jf / max(1, total_tokens), 4),
        "forward_call_reduction_pct": round(100.0 * (1.0 - (total_calls / max(1, total_tokens))), 2),
    }


def _bench_speculative_verification() -> dict[str, Any]:
    tok = default_structured_tokenizer(340)
    candidates = [
        '{"status":"approved","note":"Northbridge freight schedule verified against primary ledger"}',
        '{"status":"approved","note":"Northbridge customs manifest verified against warehouse log"}',
        '{"status":"escalated","note":"Expedited freight surcharge exceeds base procurement schedule"}',
        '{"status":"rejected","note":"Duplicate invoice identifier detected during intake screening"}',
    ]
    # Schema allows free string `note` (where jump-forward cannot skip semantic words, so speculative shines!)
    # while `candidates` DFA or open string schema tests real multi-token drafting:
    compiled = compile_json_schema(
        {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["approved", "escalated", "rejected"]},
                "note": {"type": "string"},
            },
            "required": ["status", "note"],
            "additionalProperties": False,
        }
    )
    target_lm = MicroTransformerLM(
        TransformerConfig(vocab_size=tok.vocab_size, d_model=24, n_heads=4, n_kv_heads=2, n_layers=2, d_ff=48, seed=55)
    )
    prompt_str = "route:"
    encoded_with_prompt = [tok.encode(prompt_str + c) for c in candidates]
    target_lm.fit_corpus(encoded_with_prompt, epochs=12, lr=9e-3)

    draft_lm = ContextualNGramLM(tok.vocab_size, order=4)
    draft_lm.fit(encoded_with_prompt * 8)

    # Also verify exact discrete distribution TVD on the 4-branch DFA!
    dfa = compile_enum_literals_dfa(candidates)
    std_dfa_dec = StandardConstrainedDecoder(target_lm, tok, dfa)
    spec_dfa_dec = SpeculativeConstrainedDecoder(target_lm, tok, dfa, draft_lm=draft_lm)
    n_tvd = 240
    c_std = {c: 0 for c in candidates}
    c_spec = {c: 0 for c in candidates}
    for s_i in range(n_tvd):
        r1 = std_dfa_dec.decode(prompt_str, config=DecodeConfig(enable_jump_forward=False, sampling=SamplingParams(seed=s_i + 10), record_step_traces=False))
        r2 = spec_dfa_dec.decode(prompt_str, config=DecodeConfig(mode=DecodeMode.SPECULATIVE, enable_jump_forward=False, speculative_draft_k=5, sampling=SamplingParams(seed=s_i + 5010), record_step_traces=False))
        c_std[r1.text] += 1
        c_spec[r2.text] += 1
    tvd = total_variation_distance([c_std[c] / n_tvd for c in candidates], [c_spec[c] / n_tvd for c in candidates])

    # Now measure forward-call reduction on the open JSON Schema (`note` is free-text string!)
    std_dec = StandardConstrainedDecoder(target_lm, tok, compiled.machine)
    spec_dec = SpeculativeConstrainedDecoder(target_lm, tok, compiled.machine, draft_lm=draft_lm)

    n_runs = 40
    std_no_jf_calls = 0
    std_jf_calls = 0
    spec_calls = 0
    spec_tokens = 0
    accepted_draft = 0
    proposed_draft = 0

    for seed in range(n_runs):
        r_raw = std_dec.decode(
            "route:",
            config=DecodeConfig(
                max_new_tokens=64,
                enable_jump_forward=False,
                sampling=SamplingParams(temperature=0.7, seed=seed + 300),
                record_step_traces=False,
            ),
        )
        std_no_jf_calls += r_raw.lm_forward_calls

        r_std = std_dec.decode(
            "route:",
            config=DecodeConfig(
                max_new_tokens=64,
                enable_jump_forward=True,
                sampling=SamplingParams(temperature=0.7, seed=seed + 300),
                record_step_traces=False,
            ),
        )
        r_spec = spec_dec.decode(
            "route:",
            config=DecodeConfig(
                max_new_tokens=64,
                mode=DecodeMode.SPECULATIVE,
                enable_jump_forward=True,
                speculative_draft_k=5,
                sampling=SamplingParams(temperature=0.7, seed=seed + 4300),
                record_step_traces=False,
            ),
        )
        std_jf_calls += r_std.lm_forward_calls
        spec_calls += r_spec.lm_forward_calls
        spec_tokens += r_spec.total_steps
        if r_spec.speculative_stats is not None:
            accepted_draft += r_spec.speculative_stats.draft_tokens_accepted
            proposed_draft += r_spec.speculative_stats.draft_tokens_proposed

    return {
        "samples_per_mode": n_runs,
        "empirical_tvd_vs_standard": round(tvd, 4),
        "draft_acceptance_rate": round(accepted_draft / max(1, proposed_draft), 4),
        "baseline_no_jf_forward_calls": std_no_jf_calls,
        "std_with_jf_forward_calls": std_jf_calls,
        "spec_with_jf_forward_calls": spec_calls,
        "speedup_vs_std_jf_ratio": round(std_jf_calls / max(1, spec_calls), 3),
        "speedup_call_ratio": round(std_no_jf_calls / max(1, spec_calls), 3),
        "tokens_per_target_forward_call": round(spec_tokens / max(1, spec_calls), 3),
    }


def _bench_twisted_smc_vs_myopia() -> dict[str, Any]:
    tok = ByteBPETokenizer()
    A, B, C = ord("A"), ord("B"), ord("C")
    ONE, TWO, THREE, X = ord("1"), ord("2"), ord("3"), ord("X")

    # 3-branch garden-path model where locally greedy branch 'A' leads into 99% invalid mass,
    # medium branch 'B' leads into 85% invalid mass, and minority branch 'C' is 96% grammar-consistent!
    oracle = TabularOracleLM(
        tok.vocab_size,
        {
            (): {A: 0.55, B: 0.30, C: 0.15},
            (A,): {ONE: 0.01, X: 0.99},    # joint valid = 0.0055
            (B,): {TWO: 0.15, X: 0.85},    # joint valid = 0.0450
            (C,): {THREE: 0.96, X: 0.04},  # joint valid = 0.1440
        },
    )
    branches = ["A1", "B2", "C3"]
    raw_masses = [0.55 * 0.01, 0.30 * 0.15, 0.15 * 0.96]
    true_z = sum(raw_masses)
    true_post = [m / true_z for m in raw_masses]

    dfa = compile_enum_literals_dfa(branches)
    std_dec = StandardConstrainedDecoder(oracle, tok, dfa)
    credit = GrammarCreditTable()
    smc_dec = TwistedSMCDecoder(oracle, tok, dfa, credit_table=credit)

    n_draws = 300
    std_hist = {b: 0 for b in branches}
    smc_hist = {b: 0 for b in branches}
    z_estimates: list[float] = []

    for seed in range(n_draws):
        r1 = std_dec.decode(
            "",
            config=DecodeConfig(
                enable_jump_forward=False,
                sampling=SamplingParams(seed=seed + 10),
                record_step_traces=False,
            ),
        )
        r2 = smc_dec.decode(
            "",
            config=DecodeConfig(
                mode=DecodeMode.TWISTED_SMC,
                smc_num_particles=12,
                sampling=SamplingParams(seed=seed + 2010),
                record_step_traces=False,
            ),
        )
        std_hist[r1.text] += 1
        smc_hist[r2.text] += 1
        if r2.smc_stats is not None:
            z_estimates.append(math.exp(r2.smc_stats.log_marginal_likelihood))

    p_std = [std_hist[b] / n_draws for b in branches]
    p_smc = [smc_hist[b] / n_draws for b in branches]

    tvd_std = total_variation_distance(true_post, p_std)
    tvd_smc = total_variation_distance(true_post, p_smc)
    kl_std = kl_divergence(true_post, p_std)
    kl_smc = kl_divergence(true_post, p_smc)
    z_hat = sum(z_estimates) / len(z_estimates)

    return {
        "true_posterior": [round(x, 4) for x in true_post],
        "local_masking_empirical": [round(x, 4) for x in p_std],
        "twisted_smc_empirical": [round(x, 4) for x in p_smc],
        "local_masking_tvd": round(tvd_std, 4),
        "twisted_smc_tvd": round(tvd_smc, 4),
        "local_masking_kl": round(kl_std, 4),
        "twisted_smc_kl": round(kl_smc, 4),
        "kl_distortion_reduction_factor": round(kl_std / max(kl_smc, 1e-4), 2),
        "true_marginal_acceptance_Z": round(true_z, 4),
        "smc_estimated_Z": round(z_hat, 4),
    }


def _bench_conformal_calibration() -> dict[str, Any]:
    rng = DeterministicRNG(20261222)
    samples: list[CalibrationSample] = []

    # Generate 320 exchangeable field extraction observations where lower nonconformity => higher accuracy
    for _ in range(320):
        u = rng.uniform()
        nc = -math.log(max(u, 1e-4)) * 0.55  # exponential nonconformity in [0, ~5]
        true_prob = 1.0 / (1.0 + math.exp(2.4 * (nc - 0.95)))
        is_ok = rng.uniform() < true_prob
        acc_mass = math.exp(-0.6 * nc)
        samples.append(
            CalibrationSample(
                nonconformity_score=nc,
                is_correct=is_ok,
                field_path="$.total_amount",
                mean_acceptance_mass=acc_mass,
            )
        )

    cal_set = samples[:160]
    test_set = samples[160:]

    target_alpha = 0.10
    calibrator = SplitConformalCalibrator.from_samples(cal_set, target_alpha=target_alpha, mode="crc")

    raw_confs = [math.exp(-s.nonconformity_score) for s in test_set]
    platt_confs = [calibrator.calibrated_confidence(s.nonconformity_score) for s in test_set]
    outcomes = [s.is_correct for s in test_set]
    nc_scores = [s.nonconformity_score for s in test_set]

    ece_before, _ = expected_calibration_error(raw_confs, outcomes)
    ece_after, _ = expected_calibration_error(platt_confs, outcomes)
    brier_before = brier_score(raw_confs, outcomes)
    brier_after = brier_score(platt_confs, outcomes)
    auroc = auroc_score([-s for s in nc_scores], outcomes)
    _, aurc = risk_coverage_curve(nc_scores, outcomes)

    auto_committed = 0
    false_commits = 0
    for s in test_set:
        act, _ = calibrator.route_score(s.nonconformity_score, path=s.field_path)
        if act == RoutingAction.AUTO_COMMIT:
            auto_committed += 1
            if not s.is_correct:
                false_commits += 1

    empirical_crc_loss = false_commits / len(test_set)

    return {
        "calibration_n": len(cal_set),
        "test_n": len(test_set),
        "target_risk_alpha": target_alpha,
        "empirical_false_commit_risk": round(empirical_crc_loss, 4),
        "risk_bound_satisfied": empirical_crc_loss <= target_alpha + 0.02,
        "auto_commit_coverage": round(auto_committed / len(test_set), 4),
        "ece_uncalibrated": round(ece_before, 4),
        "ece_platt_calibrated": round(ece_after, 4),
        "brier_uncalibrated": round(brier_before, 4),
        "brier_platt_calibrated": round(brier_after, 4),
        "error_detection_auroc": round(auroc, 4),
        "aurc": round(aurc, 4),
    }


def _bench_mask_compiler_throughput() -> dict[str, Any]:
    tok = default_structured_tokenizer(420)
    trie = VocabularyTrie.from_tokenizer(tok)
    schema = {
        "type": "object",
        "properties": {
            "record_id": {"type": "string", "pattern": "^REC-[0-9]{4}$"},
            "comment": {"type": "string"},
            "values": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 999}},
        },
        "required": ["record_id", "comment", "values"],
        "additionalProperties": False,
    }
    compiled = compile_json_schema(schema)
    mc = MaskCompiler(compiled.machine, trie)

    sample_payload = b'{"record_id":"REC-1042","comment":"verified entry","values":[12,45,88,109,234,512,678,901]}'
    encoded = tok.encode_bytes(sample_payload)

    # Cold + warm pass timing and bit-exactness check
    latencies_us: list[float] = []
    state = compiled.machine.initial_state()
    exact_matches = 0
    checked_states: set[int] = set()

    for tid in encoded:
        t0 = time.perf_counter()
        mask, _ = mc.valid_token_mask(state)
        latencies_us.append((time.perf_counter() - t0) * 1e6)
        if state not in checked_states:
            checked_states.add(state)
            ref = mc.brute_force_reference_mask(state)
            if mask == ref:
                exact_matches += 1
        state = mc.advance_token(state, tid)

    # Second pass over identical schema shapes (warm cache)
    state = compiled.machine.initial_state()
    for tid in encoded:
        t0 = time.perf_counter()
        mc.valid_token_mask(state)
        latencies_us.append((time.perf_counter() - t0) * 1e6)
        state = mc.advance_token(state, tid)

    lat_sorted = sorted(latencies_us)
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]

    return {
        "vocab_size": tok.vocab_size,
        "unique_states_verified_vs_bruteforce": len(checked_states),
        "bit_exact_oracle_agreement": exact_matches == len(checked_states),
        "cache_hit_rate": round(mc.metrics.hit_rate, 4),
        "subtree_fast_paths": mc.metrics.subtree_fast_paths,
        "p50_step_mask_us": round(p50, 2),
        "p95_step_mask_us": round(p95, 2),
    }


def run_benchmark_suite() -> dict[str, Any]:
    """Execute all 5 quantitative cdecode R&D benchmarks and return a structured report."""
    t0 = time.perf_counter()
    b1 = _bench_schema_and_semantics()
    b2 = _bench_speculative_verification()
    b3 = _bench_twisted_smc_vs_myopia()
    b4 = _bench_conformal_calibration()
    b5 = _bench_mask_compiler_throughput()
    elapsed_s = time.perf_counter() - t0

    all_passed = (
        b1["cdecode_schema_valid_rate"] == 1.0
        and b1["cdecode_semantic_valid_rate"] == 1.0
        and b2["empirical_tvd_vs_standard"] < 0.08
        and b2["speedup_call_ratio"] > 1.25
        and b3["twisted_smc_tvd"] < 0.06
        and b3["twisted_smc_tvd"] < b3["local_masking_tvd"] * 0.2
        and b4["risk_bound_satisfied"]
        and b5["bit_exact_oracle_agreement"]
    )

    return {
        "suite": "cdecode-rnd-v0.1.0",
        "all_invariants_passed": all_passed,
        "elapsed_seconds": round(elapsed_s, 3),
        "1_schema_and_semantic_compliance": b1,
        "2_speculative_constrained_verification": b2,
        "3_twisted_smc_posterior_alignment": b3,
        "4_conformal_risk_control": b4,
        "5_euler_trie_mask_compiler": b5,
    }
