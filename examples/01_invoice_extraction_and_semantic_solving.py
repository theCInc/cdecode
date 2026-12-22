"""Example 01: Structured Invoice Extraction with Live Semantic Solving & AST Backjumping."""

from __future__ import annotations

import json
from pathlib import Path

from cdecode import (
    DecodeConfig,
    MicroTransformerLM,
    SamplingParams,
    SemanticInvariantSolver,
    StandardConstrainedDecoder,
    TransformerConfig,
    compile_json_schema,
    default_structured_tokenizer,
)


def main() -> None:
    schema_path = Path(__file__).resolve().parent / "schemas" / "ap_invoice_v1.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    compiled = compile_json_schema(schema)

    invariants = [
        "$.issue_date <= $.due_date",
        "unique($.line_items[*].sku)",
        "sum($.line_items[*].amount) + $.tax == $.total_amount",
    ]
    solver = SemanticInvariantSolver.from_expressions(invariants, schema=schema)

    tok = default_structured_tokenizer(360)
    lm = MicroTransformerLM(
        TransformerConfig(vocab_size=tok.vocab_size, d_model=24, n_heads=4, n_kv_heads=2, n_layers=2, d_ff=48, seed=19)
    )
    # Train on a noisy invoice record whose total (999) violates `sum(items) + tax == total`
    noisy_sample = (
        '{"invoice_id":"INV-2026-0412","vendor_name":"Northbridge Logistics Ltd.","currency":"USD",'
        '"issue_date":"2026-03-01","due_date":"2026-03-31",'
        '"line_items":[{"sku":"SKU-101","quantity":2,"amount":400},{"sku":"SKU-204","quantity":1,"amount":150}],'
        '"tax":44,"total_amount":999}'
    )
    lm.fit_corpus([tok.encode(noisy_sample)] * 5, epochs=10, lr=8e-3)

    decoder = StandardConstrainedDecoder(
        lm,
        tok,
        compiled.machine,
        semantic_solver=solver,
        schema_digest=compiled.digest,
    )
    res = decoder.decode(
        "extract_ap_invoice:",
        config=DecodeConfig(
            max_new_tokens=160,
            enable_jump_forward=True,
            sampling=SamplingParams(greedy=True),
        ),
    )

    assert res.is_valid_grammar and res.is_valid_semantics
    obj = res.parsed_json
    assert sum(item["amount"] for item in obj["line_items"]) + obj["tax"] == obj["total_amount"]
    print("Decoded & Verified JSON:", json.dumps(obj, indent=2))
    print(f"Tokens={res.total_steps} | LM Forward Calls={res.lm_forward_calls} | Jump-Forward={res.jump_forward_tokens}")


if __name__ == "__main__":
    main()
