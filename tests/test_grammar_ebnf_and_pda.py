"""Unit tests for EBNF context-free grammars, recursive pushdown automata, and TCO invariance."""

from __future__ import annotations

import unittest

from cdecode.core import GrammarSyntaxError
from cdecode.grammar import compile_ebnf, parse_ebnf


class TestEbnfAndPushdownMachine(unittest.TestCase):
    def test_recursive_arithmetic_and_balanced_structures(self) -> None:
        machine = compile_ebnf(
            """
            # Recursive arithmetic expression grammar
            expr   ::= term (("+" | "-") term)*
            term   ::= factor (("*" | "/") factor)*
            factor ::= /[0-9]+/ | "(" expr ")" | "-" factor
            """
        )
        for valid in ("42", "1+2*3", "(10+20)/(5-2)", "-7*(3+(-4))"):
            self.assertTrue(machine.accepts(valid), valid)
        for invalid in ("", "1+", "(1+2", "1+2)", "()", "1*/2"):
            self.assertFalse(machine.accepts(invalid), invalid)

    def test_sql_subquery_dsl_and_forced_prefix_extraction(self) -> None:
        sql_machine = compile_ebnf(
            """
            query  ::= "SELECT " cols " FROM " ident [" WHERE " cond] ";"
            cols   ::= col ("," " "? col)*
            col    ::= ident | ("SUM(" | "COUNT(") ident ")"
            cond   ::= ident " = " ("'" /[a-z0-9_-]+/ "'" | /[0-9]+/)
                     | ident " IN (" query_no_semi ")"
            query_no_semi ::= "SELECT " ident " FROM " ident [" WHERE " cond]
            ident  ::= /[a-z][a-z0-9_]*/
            """
        )
        self.assertEqual(sql_machine.forced_bytes(sql_machine.initial_state()), b"SELECT ")
        self.assertTrue(sql_machine.accepts("SELECT account_id, SUM(amount) FROM ledger WHERE status = 'posted';"))
        self.assertTrue(
            sql_machine.accepts(
                "SELECT id FROM orders WHERE vendor_id IN (SELECT id FROM vendors WHERE tier = 1);"
            )
        )
        self.assertFalse(sql_machine.accepts("SELECT FROM ledger;"))
        self.assertFalse(sql_machine.accepts("DROP TABLE ledger;"))

    def test_tail_call_elimination_constant_state_space(self) -> None:
        list_machine = compile_ebnf(
            """
            root ::= "[" [items] "]"
            items ::= /[a-z]{2}/ ("," /[a-z]{2}/)*
            """
        )
        short_list = "[" + ",".join(["ab"] * 4) + "]"
        long_list = "[" + ",".join(["cd"] * 220) + "]"
        self.assertTrue(list_machine.accepts(short_list))
        states_short = list_machine.num_interned_states
        self.assertTrue(list_machine.accepts(long_list))
        states_long = list_machine.num_interned_states
        self.assertEqual(states_short, states_long)

    def test_left_recursive_grammar_cycle_guard_and_error_diagnostics(self) -> None:
        # Left-recursive rule `expr ::= expr "+" num | num` must not hang in infinite prediction loop!
        lr_machine = compile_ebnf(
            """
            expr ::= expr "+" /[0-9]+/ | /[0-9]+/
            """,
            max_stack_depth=16,
        )
        self.assertTrue(lr_machine.accepts("1+2+3"))
        self.assertFalse(lr_machine.accepts("1+"))

        # Undefined nonterminal
        with self.assertRaises(GrammarSyntaxError):
            parse_ebnf('root ::= "ok" missing_rule')

        # Unproductive pure cycle (`a ::= b`, `b ::= a`) -> empty start language!
        with self.assertRaises(GrammarSyntaxError):
            parse_ebnf("a ::= b\nb ::= a")


if __name__ == "__main__":
    unittest.main()
