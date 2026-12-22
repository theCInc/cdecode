"""Unit tests for streaming JSON AST observer, semantic invariant DSL, Kleene solver, and backjumping."""

from __future__ import annotations

import unittest

from cdecode.core import (
    DecodeConfig,
    SamplingParams,
    SemanticInvariantError,
    TruthValue,
)
from cdecode.decoding import StandardConstrainedDecoder
from cdecode.lm import (
    ContextualNGramLM,
    MicroTransformerLM,
    TransformerConfig,
    default_structured_tokenizer,
)
from cdecode.schema import compile_json_schema
from cdecode.semantics import (
    SemanticInvariantSolver,
    StreamingJsonObserver,
    parse_invariant,
)


class TestSemanticsAndBackjumping(unittest.TestCase):
    def test_streaming_json_observer_snapshots_and_wildcards(self) -> None:
        obs = StreamingJsonObserver()
        obs.feed_token(0, b'{"vendor":"North\\"bridge","items":[')
        snap = obs.snapshot()

        obs.feed_token(1, b'{"sku":"A","amt":120},{"sku":"B","amt":80}],"active":true}')
        self.assertTrue(obs.root_finished)
        self.assertEqual(obs.completed_fields["$.vendor"].value, 'North"bridge')
        self.assertEqual(obs.completed_fields["$.active"].value, True)

        vals, done = obs.resolve_wildcard("$.items[*].amt")
        self.assertTrue(done)
        self.assertEqual(vals, [120, 80])

        # Restore mid-array snapshot and diverge cleanly
        obs.restore(snap)
        self.assertFalse(obs.root_finished)
        vals_open, done_open = obs.resolve_wildcard("$.items[*].amt")
        self.assertFalse(done_open)
        self.assertEqual(vals_open, [])

        obs.feed_token(1, b'{"sku":"C","amt":50}],"active":false}')
        self.assertTrue(obs.root_finished)
        self.assertEqual(obs.resolve_wildcard("$.items[*].amt"), ([50], True))

    def test_kleene_early_midstream_refutation_and_unique_predicate(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "budget": {"type": "number", "minimum": 0},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "cost": {"type": "number", "minimum": 0},
                        },
                        "required": ["sku", "cost"],
                    },
                },
            },
            "required": ["budget", "items"],
        }
        solver = SemanticInvariantSolver.from_expressions(
            [
                "sum($.items[*].cost) <= $.budget",
                "unique($.items[*].sku)",
            ],
            schema=schema,
        )

        # 1. Partial sum of non-negative item costs exceeds `budget` BEFORE `$.items` even closes!
        obs = StreamingJsonObserver()
        obs.feed_token(0, b'{"budget":100,"items":[{"sku":"S1","cost":60}')
        tv1, _ = solver.check_partial(obs)
        self.assertEqual(tv1, TruthValue.UNKNOWN)

        obs.feed_token(1, b',{"sku":"S2","cost":55}')  # 60 + 55 = 115 > 100 while array still open!
        tv2, viols2 = solver.check_partial(obs)
        self.assertEqual(tv2, TruthValue.VIOLATED)
        self.assertEqual(len(viols2), 1)

        # 2. Duplicate SKU detected immediately on second item!
        obs_dup = StreamingJsonObserver()
        obs_dup.feed_token(0, b'{"budget":500,"items":[{"sku":"S1","cost":10},{"sku":"S1","cost":20}')
        tv_dup, viols_dup = solver.check_partial(obs_dup)
        self.assertEqual(tv_dup, TruthValue.VIOLATED)
        self.assertIn("unique", viols_dup[0].expression)

    def test_implication_approx_and_affine_domain_derivation(self) -> None:
        solver = SemanticInvariantSolver.from_expressions(
            [
                'when $.currency == "JPY" then $.total % 1 == 0',
                "approx($.subtotal + $.tax - $.discount, $.total, 0.01)",
            ]
        )
        obs = StreamingJsonObserver()
        obs.feed_token(0, b'{"currency":"USD","subtotal":200.0,"tax":18.5,"discount":10.0,"total":')
        self.assertEqual(obs.is_awaiting_value_start(), "$.total")

        derived = solver.derive_domain_for_path(obs, "$.total")
        self.assertIsNotNone(derived)
        assert derived is not None
        self.assertTrue(derived.interval.contains(208.5))

        obs.feed_token(1, b"208.5}")
        tv, _ = solver.check_partial(obs)
        self.assertEqual(tv, TruthValue.SAT)

        # Syntax & unknown function rejection
        with self.assertRaises(SemanticInvariantError):
            parse_invariant("eval($.total)")
        with self.assertRaises(SemanticInvariantError):
            parse_invariant("$.a == ")

    def test_conflict_directed_ast_backjumping_end_to_end(self) -> None:
        tok = default_structured_tokenizer(330)
        cs = compile_json_schema(
            {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "enum": ["basic", "enterprise"]},
                    "seats": {"type": "integer", "enum": [50, 100]},
                },
                "required": ["tier", "seats"],
                "additionalProperties": False,
            }
        )
        # Rule: `basic` tier allows at most 25 seats -> NEITHER 50 nor 100 works under `basic`,
        # forcing conflict-directed backjump from `$.seats` back to `$.tier` == `"enterprise"`!
        solver = SemanticInvariantSolver.from_expressions(
            ['$.tier == "basic" => $.seats <= 25']
        )

        lm = MicroTransformerLM(
            TransformerConfig(vocab_size=tok.vocab_size, d_model=16, n_heads=2, n_kv_heads=2, n_layers=1, d_ff=32, seed=11)
        )
        # Bias model heavily toward the infeasible `{"tier":"basic","seats":50}` branch
        lm.fit_corpus([tok.encode('{"tier":"basic","seats":50}')] * 6, epochs=8, lr=1e-2)

        dec = StandardConstrainedDecoder(lm, tok, cs.machine, semantic_solver=solver)
        res = dec.decode(
            "",
            config=DecodeConfig(sampling=SamplingParams(greedy=True), max_semantic_backtracks=8),
        )
        self.assertTrue(res.is_valid_grammar)
        self.assertTrue(res.is_valid_semantics)
        self.assertEqual(res.parsed_json["tier"], "enterprise")
        self.assertGreaterEqual(len(res.backtracks), 2)

        # Unsatisfiable invariant under zero backtrack budget must raise SemanticInvariantError
        ng_bad = ContextualNGramLM(tok.vocab_size, order=3)
        ng_bad.fit([tok.encode('{"tier":"basic","seats":50}')] * 5)
        dec_no_bt = StandardConstrainedDecoder(ng_bad, tok, cs.machine, semantic_solver=solver)
        with self.assertRaises(SemanticInvariantError):
            dec_no_bt.decode("", config=DecodeConfig(sampling=SamplingParams(greedy=True), max_semantic_backtracks=0))


if __name__ == "__main__":
    unittest.main()
