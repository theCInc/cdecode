"""Example 04: Mask-Aware Field Provenance & Conformal Risk Control (CRC) Escalation."""

from __future__ import annotations

import math

from cdecode import (
    CalibrationSample,
    ContextualNGramLM,
    DecodeConfig,
    DeterministicRNG,
    RoutingAction,
    SamplingParams,
    SplitConformalCalibrator,
    StandardConstrainedDecoder,
    compile_json_schema,
    default_structured_tokenizer,
)


def main() -> None:
    rng = DeterministicRNG(42)
    cal_samples = []
    for _ in range(150):
        nc = -math.log(max(rng.uniform(), 1e-4)) * 0.5
        is_ok = rng.uniform() < (1.0 / (1.0 + math.exp(2.6 * (nc - 0.85))))
        cal_samples.append(CalibrationSample(nonconformity_score=nc, is_correct=is_ok, field_path="$.amount"))

    calibrator = SplitConformalCalibrator.from_samples(cal_samples, target_alpha=0.10, mode="crc")

    schema = compile_json_schema(
        {
            "type": "object",
            "properties": {
                "currency": {"type": "string", "const": "USD"},
                "amount": {"type": "integer", "enum": [1250, 4800, 9200]},
            },
            "required": ["currency", "amount"],
            "additionalProperties": False,
        }
    )
    tok = default_structured_tokenizer(330)

    # 1. Confident in-domain model -> AUTO_COMMIT
    confident_lm = ContextualNGramLM(tok.vocab_size, order=4)
    confident_lm.fit([tok.encode('{"currency":"USD","amount":1250}')] * 12)
    res_hi = StandardConstrainedDecoder(confident_lm, tok, schema.machine, calibrator=calibrator).decode(
        "", config=DecodeConfig(sampling=SamplingParams(greedy=True))
    )

    # 2. Coerced out-of-domain model (wants to emit prose, forced into JSON schema!) -> ESCALATE
    coerced_lm = ContextualNGramLM(tok.vocab_size, order=4)
    coerced_lm.fit([tok.encode("Unrelated freeform email text with zero JSON structure")] * 12)
    res_lo = StandardConstrainedDecoder(coerced_lm, tok, schema.machine, calibrator=calibrator).decode(
        "", config=DecodeConfig(sampling=SamplingParams(greedy=True))
    )

    assert res_hi.conformal_certificate is not None and res_lo.conformal_certificate is not None
    print(
        f"Confident model: {res_hi.text} -> action={res_hi.conformal_certificate.action.value} "
        f"(nc={res_hi.conformal_certificate.record_nonconformity:.3f} <= {calibrator.global_threshold:.3f})"
    )
    print(
        f"Coerced model:   {res_lo.text} -> action={res_lo.conformal_certificate.action.value} "
        f"(nc={res_lo.conformal_certificate.record_nonconformity:.3f} >  {calibrator.global_threshold:.3f})"
    )
    assert res_hi.conformal_certificate.action == RoutingAction.AUTO_COMMIT
    assert res_lo.conformal_certificate.action != RoutingAction.AUTO_COMMIT


if __name__ == "__main__":
    main()
