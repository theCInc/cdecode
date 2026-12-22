"""Unit and algebraic property tests for UTF-8 range compilation and Hopcroft-minimized ByteDFAs."""

from __future__ import annotations

import re
import unittest

from cdecode.automata import (
    ByteDFA,
    compile_enum_literals_dfa,
    compile_integer_range_dfa,
    compile_regex,
)
from cdecode.core import RegexSyntaxError


class TestUtf8AndBoundedIntegerAutomata(unittest.TestCase):
    def test_multibyte_utf8_codepoints_and_negated_classes(self) -> None:
        dfa = compile_regex(r"^(?:café|東京|🚀)-[a-z]{2,4}$")
        for valid in ("café-ab", "東京-xyz", "🚀-go"):
            self.assertTrue(dfa.accepts(valid), valid)
        for invalid in ("cafe-ab", "東京-x", "🚀-toolong", "🚀-12"):
            self.assertFalse(dfa.accepts(invalid), invalid)

        # Negated character class must exclude ASCII quotes/digits while allowing full multi-byte UTF-8
        neg = compile_regex(r"^[^0-9\"\\]+$")
        self.assertTrue(neg.accepts("αβγ-漢字-🌍"))
        self.assertFalse(neg.accepts("abc7def"))
        self.assertFalse(neg.accepts('quote"here'))
        # Invalid raw non-UTF-8 byte 0xFF must be rejected by UTF-8 negated class
        self.assertFalse(neg.accepts(b"\xff\xfe"))

    def test_bounded_integer_dfa_exhaustive_intervals(self) -> None:
        intervals = [(-145, 235), (0, 0), (-50, -7), (8, 8), (95, 1005)]
        for lo, hi in intervals:
            dfa = compile_integer_range_dfa(lo, hi)
            for val in range(lo - 25, hi + 26):
                expected = lo <= val <= hi
                self.assertEqual(
                    dfa.accepts(str(val)),
                    expected,
                    f"Range [{lo}, {hi}] failed on {val}",
                )
            # Reject non-canonical JSON integer encodings
            for non_canon in ("-0", "00", "01", "+5", " 5", "5 "):
                self.assertFalse(dfa.accepts(non_canon), f"Accepted non-canonical '{non_canon}'")

    def test_extended_regex_boolean_algebra_and_de_morgan(self) -> None:
        # De Morgan identity over Sigma_UTF8*: ~(A | B) == (~A) & (~B)
        lhs = compile_regex(r"~(foo.*|.*bar)", extended=True)
        rhs = compile_regex(r"(~foo.*)&(~.*bar)", extended=True)
        self.assertTrue(lhs.equals_language(rhs))

        constrained_slug = compile_regex(r"[a-z0-9-]{4,12}&~.*--.*&~-.*&~.*-", extended=True)
        self.assertTrue(constrained_slug.accepts("core-v2"))
        self.assertFalse(constrained_slug.accepts("bad--slug"))
        self.assertFalse(constrained_slug.accepts("-leading"))
        self.assertFalse(constrained_slug.accepts("trailing-"))

    def test_hopcroft_minimization_inclusion_witness_and_forced_prefix(self) -> None:
        # Equivalent patterns written redundantly must minimize to identical state counts!
        d1 = compile_regex(r"a+b")
        d2 = compile_regex(r"aa*b|ab")
        self.assertTrue(d1.equals_language(d2))
        self.assertEqual(d1.num_states, d2.num_states)

        sub = compile_regex(r"INV-2026-[0-9]{4}")
        sup = compile_regex(r"INV-[0-9]{4}-[0-9]{4}")
        self.assertTrue(sub.is_subset_of(sup))
        self.assertFalse(sup.is_subset_of(sub))

        diff = sup.difference(sub)
        witness = diff.shortest_witness()
        self.assertIsNotNone(witness)
        assert witness is not None
        w_str = witness.decode("utf-8")
        self.assertIsNotNone(re.fullmatch(r"INV-[0-9]{4}-[0-9]{4}", w_str))
        self.assertIsNone(re.fullmatch(r"INV-2026-[0-9]{4}", w_str))

        self.assertEqual(sub.forced_bytes(sub.initial_state()), b"INV-2026-")

    def test_dead_end_freedom_invariant_and_syntax_errors(self) -> None:
        dfa = compile_enum_literals_dfa(["approved", "awaiting_review", "archived"])
        for q in range(dfa.num_states):
            # Every live state must reach an accepting state (`shortest_witness != None`)
            self.assertIsNotNone(dfa.shortest_witness(from_state=q))

        self.assertTrue(ByteDFA.empty_language().is_empty())
        self.assertTrue(ByteDFA.epsilon_language().accepts(b""))
        self.assertFalse(ByteDFA.epsilon_language().accepts(b"a"))

        for bad_pat in (r"[z-a]", r"(abc", r"*abc", r"a{5,2}", r"\x1"):
            with self.assertRaises(RegexSyntaxError):
                compile_regex(bad_pat)


if __name__ == "__main__":
    unittest.main()
