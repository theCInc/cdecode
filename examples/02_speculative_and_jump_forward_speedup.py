"""Example 02: Jump-Forward Token Fusion & Grammar-Guided Speculative Verification."""

from __future__ import annotations

from cdecode import (
    ContextualNGramLM,
    DecodeConfig,
    DecodeMode,
    MicroTransformerLM,
    SamplingParams,
    SpeculativeConstrainedDecoder,
    StandardConstrainedDecoder,
    TransformerConfig,
    compile_json_schema,
    default_structured_tokenizer,
)


def main() -> None:
    schema = {
        "type": "object",
        "properties": {
            "workflow": {"type": "string", "const": "vendor_risk_review"},
            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
            "summary": {"type": "string"},
        },
        "required": ["workflow", "severity", "summary"],
        "additionalProperties": False,
    }
    compiled = compile_json_schema(schema)
    tok = default_structured_tokenizer(350)

    prompt = "summarize:"
    corpus = [
        prompt + '{"workflow":"vendor_risk_review","severity":"high","summary":"Single-region port concentration and SLA revision"}',
        prompt + '{"workflow":"vendor_risk_review","severity":"low","summary":"Quarterly delivery schedule verified within tolerance"}',
    ]
    encoded = [tok.encode(c) for c in corpus]

    target_lm = MicroTransformerLM(
        TransformerConfig(vocab_size=tok.vocab_size, d_model=24, n_heads=4, n_kv_heads=2, n_layers=2, d_ff=48, seed=77)
    )
    target_lm.fit_corpus(encoded, epochs=12, lr=9e-3)

    draft_lm = ContextualNGramLM(tok.vocab_size, order=4)
    draft_lm.fit(encoded * 6)

    std_dec = StandardConstrainedDecoder(target_lm, tok, compiled.machine)
    spec_dec = SpeculativeConstrainedDecoder(target_lm, tok, compiled.machine, draft_lm=draft_lm)

    r_no_jf = std_dec.decode(prompt, config=DecodeConfig(enable_jump_forward=False, sampling=SamplingParams(temperature=0.2, seed=4)))
    r_jf = std_dec.decode(prompt, config=DecodeConfig(enable_jump_forward=True, sampling=SamplingParams(temperature=0.2, seed=4)))
    r_spec = spec_dec.decode(
        prompt,
        config=DecodeConfig(
            mode=DecodeMode.SPECULATIVE,
            enable_jump_forward=True,
            speculative_draft_k=5,
            sampling=SamplingParams(temperature=0.2, seed=4),
        ),
    )

    assert r_no_jf.is_valid_grammar and r_jf.is_valid_grammar and r_spec.is_valid_grammar
    print(f"Baseline (no jump-forward): tokens={r_no_jf.total_steps}, target_calls={r_no_jf.lm_forward_calls}")
    print(f"Standard + Jump-Forward:    tokens={r_jf.total_steps}, target_calls={r_jf.lm_forward_calls}")
    print(f"Speculative + Jump-Forward: tokens={r_spec.total_steps}, target_calls={r_spec.lm_forward_calls}")
    print("Sample speculative output: ", r_spec.text)


if __name__ == "__main__":
    main()
