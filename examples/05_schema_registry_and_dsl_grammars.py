"""Example 05: Immutable SchemaRegistry Compatibility Analysis & Custom SQL EBNF Decoding."""

from __future__ import annotations

from pathlib import Path

from cdecode import (
    ContextualNGramLM,
    DecodeConfig,
    SamplingParams,
    SchemaRegistry,
    StandardConstrainedDecoder,
    check_output_schema_compatibility,
    compile_ebnf,
    default_structured_tokenizer,
)


def main() -> None:
    registry = SchemaRegistry()
    v1 = {
        "type": "object",
        "properties": {
            "ticket_id": {"type": "string", "pattern": "^TKT-[0-9]{4}$"},
            "priority": {"type": "integer", "minimum": 1, "maximum": 5},
        },
        "required": ["ticket_id", "priority"],
        "additionalProperties": False,
    }
    rec = registry.register("support_ticket", "1.0.0", v1)
    print(f"Registered support_ticket@1.0.0 -> {rec.digest}")

    v2_breaking = {
        "type": "object",
        "properties": {
            "ticket_id": {"type": "string", "pattern": "^(?:TKT|INC)-[0-9]{4}$"},
            "priority": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        "required": ["ticket_id", "priority"],
        "additionalProperties": False,
    }
    report = check_output_schema_compatibility(v1, v2_breaking)
    print("Upgrade v1.0.0 -> v2.0.0 compatible?", report.is_backward_compatible)
    for msg in report.breaking_changes:
        print("  Breaking:", msg)
    assert not report.is_backward_compatible

    # Custom EBNF Analytical SQL Grammar
    ebnf_path = Path(__file__).resolve().parent / "grammars" / "ledger_sql.ebnf"
    sql_machine = compile_ebnf(ebnf_path.read_text(encoding="utf-8"))
    tok = default_structured_tokenizer(340)
    ng = ContextualNGramLM(tok.vocab_size, order=4)
    ng.fit([tok.encode("SELECT vendor_id, SUM(amount) FROM invoices WHERE status = 'approved' GROUP BY vendor_id LIMIT 25;")] * 6)

    sql_res = StandardConstrainedDecoder(ng, tok, sql_machine).decode(
        "", config=DecodeConfig(sampling=SamplingParams(greedy=True))
    )
    assert sql_res.is_valid_grammar
    print("Constrained SQL Tool Call:", sql_res.text)


if __name__ == "__main__":
    main()
