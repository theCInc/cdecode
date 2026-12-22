"""Unit tests for ByteBPETokenizer, Euler-tour MaskCompiler bit-exactness, and Prompt Token Healing."""

from __future__ import annotations

import unittest

from cdecode.core import DecodeConfig, SamplingParams
from cdecode.decoding import StandardConstrainedDecoder
from cdecode.grammar import compile_ebnf
from cdecode.lm import (
    ByteBPETokenizer,
    ContextualNGramLM,
    default_structured_tokenizer,
)
from cdecode.schema import compile_json_schema
from cdecode.vocab import (
    MaskCompiler,
    PrefixHealedConstraint,
    VocabularyTrie,
    plan_prompt_token_healing,
)


class TestVocabTrieMaskOracleAndHealing(unittest.TestCase):
    def test_bpe_lossless_roundtrip_and_serialization(self) -> None:
        tok = default_structured_tokenizer(350)
        samples = [
            '{"invoice_id":"INV-2026-0412","amount":14820.50,"currency":"USD"}',
            "Multilingual UTF-8: café · Zürich · 東京 · 🚀",
            "Line1\n\tLine2\\escaped\"quotes\"",
        ]
        for s in samples:
            ids = tok.encode(s)
            self.assertLess(len(ids), len(s.encode("utf-8")))
            self.assertEqual(tok.decode(ids), s)

        raw_binary = bytes(range(256))
        self.assertEqual(tok.decode_bytes(tok.encode_bytes(raw_binary)), raw_binary)

        cloned = ByteBPETokenizer.from_json(tok.to_json())
        self.assertEqual(cloned.vocab_size, tok.vocab_size)
        self.assertEqual(cloned.encode(samples[0]), tok.encode(samples[0]))

    def test_euler_trie_mask_compiler_matches_bruteforce_oracle_bit_for_bit(self) -> None:
        tok = default_structured_tokenizer(380)
        cs = compile_json_schema(
            {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "pattern": "^INV-[0-9]{3}$"},
                    "note": {"type": "string"},
                    "nums": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 50}},
                },
                "required": ["id", "note", "nums"],
                "additionalProperties": False,
            }
        )
        mc = MaskCompiler.from_tokenizer(cs.machine, tok)
        trace_payload = b'{"id":"INV-108","note":"free string exercising self-loop subtree fast paths!","nums":[0,7,42]}'
        token_seq = tok.encode_bytes(trace_payload)

        state = cs.machine.initial_state()
        for step_i, tid in enumerate(token_seq):
            fast_mask, _ = mc.valid_token_mask(state)
            ref_mask = mc.brute_force_reference_mask(state)
            self.assertEqual(
                fast_mask,
                ref_mask,
                f"Euler-trie mask diverged from brute-force oracle at step {step_i} (state={state})",
            )
            self.assertIn(tid, fast_mask)
            state = mc.advance_token(state, tid)

        # Final accepting state mask must also match brute-force oracle (including EOS!)
        final_fast, _ = mc.valid_token_mask(state)
        self.assertEqual(final_fast, mc.brute_force_reference_mask(state))
        self.assertIn(tok.eos_token_id, final_fast)
        self.assertGreater(mc.metrics.subtree_fast_paths, 0)

    def test_universal_sink_grammar_subtree_fast_path(self) -> None:
        tok = default_structured_tokenizer(340)
        g = compile_ebnf('root ::= "LOG:" /[\\x20-\\x7e]*/')
        mc = MaskCompiler.from_tokenizer(g, tok)
        s0 = g.initial_state()
        self.assertEqual(mc.valid_token_mask(s0)[0], mc.brute_force_reference_mask(s0))
        s1 = g.advance_bytes(s0, b"LOG:hello")
        self.assertEqual(mc.valid_token_mask(s1)[0], mc.brute_force_reference_mask(s1))
        self.assertGreater(mc.metrics.subtree_fast_paths, 0)

    def test_prompt_token_healing_across_subword_boundary(self) -> None:
        # Train a BPE tokenizer with a single merged token for `"invoice_id"`
        tok = ByteBPETokenizer.train_from_texts(
            ['{"invoice_id":"INV-01"}'] * 10,
            target_vocab_size=300,
        )
        trie = VocabularyTrie.from_tokenizer(tok)
        # Suppose user prompt ends mid-token with `{"invoice` and grammar expects `_id":"INV-01"}`!
        continuation_grammar = compile_ebnf('root ::= "_id\\":\\"INV-" /[0-9]{2}/ "\\"" "}"')
        prompt_ids = tok.encode('Prefix {"invoice')

        plan = plan_prompt_token_healing(prompt_ids, tok, trie, continuation_grammar)
        self.assertTrue(plan.is_active)
        self.assertTrue(b"invoice".endswith(plan.required_prefix_bytes) or plan.required_prefix_bytes.endswith(b"invoice"))

        healed = PrefixHealedConstraint(continuation_grammar, plan.required_prefix_bytes)
        self.assertTrue(healed.advance_bytes(healed.initial_state(), plan.required_prefix_bytes + b'_id":"INV-42"}') >= 0)

        # End-to-end decoder run with healing active must return ONLY the post-prompt continuation!
        ng = ContextualNGramLM(tok.vocab_size, order=3)
        ng.fit([tok.encode('Prefix {"invoice_id":"INV-42"}')] * 5)
        dec = StandardConstrainedDecoder(ng, tok, continuation_grammar)
        res = dec.decode(
            prompt_ids,
            config=DecodeConfig(enable_token_healing=True, sampling=SamplingParams(greedy=True)),
        )
        self.assertTrue(res.is_valid_grammar)
        self.assertEqual(res.text, '_id":"INV-42"}')
        self.assertGreaterEqual(res.healed_prefix_tokens, 1)


if __name__ == "__main__":
    unittest.main()
