"""Property-based & pure-Python fallback verification tests for cdecode."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from cdecode import (
    ContextualNGramLM,
    DecodeConfig,
    DecodeMode,
    DeterministicRNG,
    SamplingParams,
    SemanticInvariantSolver,
    SpeculativeConstrainedDecoder,
    StandardConstrainedDecoder,
    TwistedSMCDecoder,
    compile_integer_range_dfa,
    compile_json_schema,
    compile_multiple_of_integer_dfa,
    compile_regex,
    default_structured_tokenizer,
)
import cdecode.core.math_ops as math_ops


class TestPurePythonFallbackAndProperties(unittest.TestCase):
    def test_pure_python_no_numpy_end_to_end_across_all_three_decoding_modes(self) -> None:
        """Simulate a machine where `numpy` is NOT installed (`HAS_NUMPY = False`) and verify
        standard, speculative, and twisted SMC constrained decoding all run purely on stdlib!"""
        tok = default_structured_tokenizer(330)
        ng = ContextualNGramLM(tok.vocab_size, order=3)
        ng.fit([tok.encode('{"sku":"SKU-104","qty":15,"subtotal":150}')] * 6)

        schema = {
            "type": "object",
            "properties": {
                "sku": {"type": "string", "pattern": "^SKU-[0-9]{3}$"},
                "qty": {"type": "integer", "minimum": 1, "maximum": 50},
                "subtotal": {"type": "integer", "minimum": 10, "maximum": 5000},
            },
            "required": ["sku", "qty", "subtotal"],
            "additionalProperties": False,
        }
        compiled = compile_json_schema(schema)
        solver = SemanticInvariantSolver.from_expressions(["$.qty * 10 == $.subtotal"], schema=schema)

        with patch.object(math_ops, "HAS_NUMPY", False):
            res_std = StandardConstrainedDecoder(ng, tok, compiled.machine, semantic_solver=solver).decode(
                "", config=DecodeConfig(sampling=SamplingParams(seed=3))
            )
            self.assertTrue(res_std.is_valid_grammar and res_std.is_valid_semantics)
            self.assertEqual(res_std.parsed_json["qty"] * 10, res_std.parsed_json["subtotal"])

            res_spec = SpeculativeConstrainedDecoder(ng, tok, compiled.machine, draft_lm=ng).decode(
                "", config=DecodeConfig(mode=DecodeMode.SPECULATIVE, sampling=SamplingParams(seed=5))
            )
            self.assertTrue(res_spec.is_valid_grammar)

            res_smc = TwistedSMCDecoder(ng, tok, compiled.machine).decode(
                "", config=DecodeConfig(mode=DecodeMode.TWISTED_SMC, smc_num_particles=4, sampling=SamplingParams(seed=9))
            )
            self.assertTrue(res_smc.is_valid_grammar)

    def test_property_modular_divisibility_dfa_matches_integer_arithmetic(self) -> None:
        for mod in (3, 5, 7, 12, 25):
            dfa_mod = compile_multiple_of_integer_dfa(mod)
            dfa_range = compile_integer_range_dfa(-200, 200)
            dfa = dfa_range.intersect(dfa_mod)
            for v in range(-220, 221):
                expected = (-200 <= v <= 200) and (abs(v) % mod == 0)
                self.assertEqual(
                    dfa.accepts(str(v)),
                    expected,
                    f"mod={mod}, v={v} mismatch",
                )

    def test_property_random_json_schema_generations_always_parse_and_validate(self) -> None:
        tok = default_structured_tokenizer(340)
        ng = ContextualNGramLM(tok.vocab_size, order=2)
        ng.fit([tok.encode('{"flag":true,"ratio":1.25,"tags":["ai"],"meta":{"k1":3}}')] * 2)
        schema = {
            "type": "object",
            "properties": {
                "flag": {"type": ["boolean", "null"]},
                "ratio": {"type": "number", "minimum": 0.5, "maximum": 4.5},
                "tags": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": 3,
                    "items": {"type": "string", "enum": ["ai", "ml", "vpc"]},
                },
                "meta": {
                    "type": "object",
                    "additionalProperties": {"type": "integer", "minimum": 1, "maximum": 9},
                },
            },
            "required": ["flag", "ratio", "tags", "meta"],
            "additionalProperties": False,
        }
        cs = compile_json_schema(schema, allow_whitespace=True)
        dec = StandardConstrainedDecoder(ng, tok, cs.machine)
        for seed in range(25):
            res = dec.decode(
                "",
                config=DecodeConfig(
                    max_new_tokens=160,
                    sampling=SamplingParams(temperature=1.1, seed=seed + 500),
                ),
            )
            self.assertTrue(res.is_valid_grammar, res.text)
            obj = json.loads(res.text)
            self.assertIn(obj["flag"], (True, False, None))
            self.assertGreaterEqual(obj["ratio"], 0.5)
            self.assertLessEqual(obj["ratio"], 4.5)
            self.assertLessEqual(len(obj["tags"]), 3)
            self.assertTrue(all(t in ("ai", "ml", "vpc") for t in obj["tags"]))

    def test_property_regex_algebra_identities(self) -> None:
        rng = DeterministicRNG(2026)
        a = compile_regex(r"[a-c]{1,4}")
        b = compile_regex(r"[b-d]{2,5}")
        c = compile_regex(r".*b.*")

        # Distributivity: A & (B | C) == (A & B) | (A & C)
        left = a.intersect(b.union(c))
        right = (a.intersect(b)).union(a.intersect(c))
        self.assertTrue(left.equals_language(right))

        # Partition identity: (A & B) | (A \ B) == A
        reconstructed = (a.intersect(b)).union(a.difference(b))
        self.assertTrue(reconstructed.equals_language(a))

        # Spot-check random strings over 'a'..'e'
        alphabet = "abcde"
        for _ in range(100):
            length = rng.integers(0, 7)
            s = "".join(alphabet[rng.integers(0, 5)] for _ in range(length))
            self.assertEqual(left.accepts(s), a.accepts(s) and (b.accepts(s) or c.accepts(s)))


if __name__ == "__main__":
    unittest.main()
