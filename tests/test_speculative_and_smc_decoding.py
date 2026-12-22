"""Mathematical invariant tests for Speculative Constrained Decoding and Twisted SMC."""

from __future__ import annotations

import math
import unittest

from cdecode.automata import compile_enum_literals_dfa
from cdecode.core import (
    DecodeConfig,
    DecodeMode,
    SamplingParams,
    total_variation_distance,
)
from cdecode.decoding import (
    GrammarCreditTable,
    SpeculativeConstrainedDecoder,
    StandardConstrainedDecoder,
    TwistedSMCDecoder,
)
from cdecode.lm import (
    ByteBPETokenizer,
    ContextualNGramLM,
    TabularOracleLM,
    default_structured_tokenizer,
)
from cdecode.schema import compile_json_schema


class TestSpeculativeAndTwistedSMCTheorems(unittest.TestCase):
    def test_speculative_exact_distribution_and_worst_case_call_bound(self) -> None:
        tok = default_structured_tokenizer(320)
        options = [
            '{"tier":"core","region":"eu"}',
            '{"tier":"core","region":"us"}',
            '{"tier":"prime","region":"ap"}',
            '{"tier":"prime","region":"eu"}',
        ]
        dfa = compile_enum_literals_dfa(options)

        target_lm = ContextualNGramLM(tok.vocab_size, order=3)
        target_lm.fit([tok.encode(o) for o in options] * 4)

        # Matched drafter
        good_draft = ContextualNGramLM(tok.vocab_size, order=3)
        good_draft.fit([tok.encode(o) for o in options] * 4)

        std_dec = StandardConstrainedDecoder(target_lm, tok, dfa)
        spec_good = SpeculativeConstrainedDecoder(target_lm, tok, dfa, draft_lm=good_draft)

        n_samples = 450
        c_std = {o: 0 for o in options}
        c_spec = {o: 0 for o in options}
        std_calls = 0
        spec_calls = 0

        for seed in range(n_samples):
            r_s = std_dec.decode(
                "cfg:",
                config=DecodeConfig(
                    enable_jump_forward=False,
                    sampling=SamplingParams(seed=seed + 10),
                    record_step_traces=False,
                ),
            )
            r_p = spec_good.decode(
                "cfg:",
                config=DecodeConfig(
                    mode=DecodeMode.SPECULATIVE,
                    enable_jump_forward=False,
                    speculative_draft_k=5,
                    sampling=SamplingParams(seed=seed + 8010),
                    record_step_traces=False,
                ),
            )
            c_std[r_s.text] += 1
            c_spec[r_p.text] += 1
            std_calls += r_s.lm_forward_calls
            spec_calls += r_p.lm_forward_calls

        tvd = total_variation_distance(
            [c_std[o] / n_samples for o in options],
            [c_spec[o] / n_samples for o in options],
        )
        self.assertLess(tvd, 0.06)
        self.assertLess(spec_calls, std_calls * 0.55)

        # Adversarial mismatched drafter + zero-weight PLD drafter must NEVER exceed `total_steps + 1` calls!
        bad_draft = ContextualNGramLM(tok.vocab_size, order=2, smoothing=5.0)
        spec_bad = SpeculativeConstrainedDecoder(target_lm, tok, dfa, draft_lm=bad_draft)
        r_bad = spec_bad.decode(
            "cfg:",
            config=DecodeConfig(
                mode=DecodeMode.SPECULATIVE,
                enable_jump_forward=False,
                speculative_draft_k=4,
                sampling=SamplingParams(seed=99),
            ),
        )
        self.assertTrue(r_bad.is_valid_grammar)
        self.assertLessEqual(r_bad.lm_forward_calls, r_bad.total_steps + 1)

        # Zero-weight PromptLookupDrafter fallback (`draft_lm=None`)
        cs = compile_json_schema(
            {
                "type": "object",
                "properties": {"vendor": {"type": "string", "enum": ["Northbridge", "Apex"]}},
                "required": ["vendor"],
                "additionalProperties": False,
            }
        )
        spec_pld = SpeculativeConstrainedDecoder(target_lm, tok, cs.machine, draft_lm=None)
        r_pld = spec_pld.decode(
            'Input notice from "Northbridge"}',
            config=DecodeConfig(mode=DecodeMode.SPECULATIVE, sampling=SamplingParams(seed=5)),
        )
        self.assertTrue(r_pld.is_valid_grammar)

    def test_twisted_smc_overcomes_garden_path_myopia_and_estimates_marginal_z(self) -> None:
        tok = ByteBPETokenizer()
        A, B, ONE, TWO, X = ord("A"), ord("B"), ord("1"), ord("2"), ord("X")

        # True valid probabilities: P_theta("A1") = 0.70 * 0.01 = 0.007, P_theta("B2") = 0.30 * 0.90 = 0.270
        # Exact Z = 0.277; P*("B2" | valid) = 0.270 / 0.277 = 97.47%!
        # Local masking picks "A1" 70% of the time (100% under greedy)!
        oracle = TabularOracleLM(
            tok.vocab_size,
            {
                (): {A: 0.70, B: 0.30},
                (A,): {ONE: 0.01, X: 0.99},
                (B,): {TWO: 0.90, X: 0.10},
            },
        )
        dfa = compile_enum_literals_dfa(["A1", "B2"])
        true_z = 0.277
        true_post = [0.007 / true_z, 0.270 / true_z]

        std_dec = StandardConstrainedDecoder(oracle, tok, dfa)
        greedy_std = std_dec.decode("", config=DecodeConfig(sampling=SamplingParams(greedy=True)))
        self.assertEqual(greedy_std.text, "A1")  # Demonstrates greedy myopia trap!

        credit = GrammarCreditTable()
        smc_dec = TwistedSMCDecoder(oracle, tok, dfa, credit_table=credit)
        counts = {"A1": 0, "B2": 0}
        z_hats: list[float] = []

        n_trials = 250
        for seed in range(n_trials):
            res = smc_dec.decode(
                "",
                config=DecodeConfig(
                    mode=DecodeMode.TWISTED_SMC,
                    smc_num_particles=10,
                    sampling=SamplingParams(seed=seed + 700),
                    record_step_traces=(seed == 0),
                ),
            )
            self.assertTrue(res.is_valid_grammar)
            counts[res.text] += 1
            assert res.smc_stats is not None
            z_hats.append(math.exp(res.smc_stats.log_marginal_likelihood))

        emp_post = [counts["A1"] / n_trials, counts["B2"] / n_trials]
        self.assertLess(total_variation_distance(emp_post, true_post), 0.04)
        self.assertAlmostEqual(sum(z_hats) / len(z_hats), true_z, delta=0.02)
        # Verify Bellman credit table learned low survival potential for garden-path prefix (A,)
        self.assertLess(credit.get((A,)), 0.05)
        self.assertGreater(credit.get((B,)), 0.80)


if __name__ == "__main__":
    unittest.main()
