"""Command-Line Interface for cdecode (`python3 -m cdecode ...`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from cdecode.automata.dfa import compile_enum_literals_dfa, compile_regex
from cdecode.benchmarks.suite import run_benchmark_suite
from cdecode.calibration.conformal import CalibrationSample, SplitConformalCalibrator
from cdecode.core.bitset import HAS_NUMPY
from cdecode.core.errors import CDecodeError
from cdecode.core.types import DecodeConfig, DecodeMode, SamplingParams
from cdecode.decoding.smc import GrammarCreditTable, TwistedSMCDecoder
from cdecode.decoding.speculative import SpeculativeConstrainedDecoder
from cdecode.decoding.standard import StandardConstrainedDecoder
from cdecode.grammar.pda import compile_ebnf
from cdecode.lm.adapters import ContextualNGramLM, TabularOracleLM
from cdecode.lm.tokenizer import ByteBPETokenizer, default_structured_tokenizer
from cdecode.lm.transformer import MicroTransformerLM, TransformerConfig
from cdecode.schema.compiler import compile_json_schema
from cdecode.schema.registry import check_output_schema_compatibility
from cdecode.semantics.interval_solver import SemanticInvariantSolver
from cdecode.server.http_api import create_http_server


def _load_json_or_file(arg: str) -> dict[str, Any]:
    if os.path.isfile(arg):
        with open(arg, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(arg)


def _load_text_or_file(arg: str) -> str:
    if os.path.isfile(arg):
        with open(arg, encoding="utf-8") as f:
            return f.read()
    return arg


def _build_default_lm(tok: ByteBPETokenizer) -> Any:
    if HAS_NUMPY:
        return MicroTransformerLM(
            TransformerConfig(
                vocab_size=tok.vocab_size,
                d_model=24,
                n_heads=4,
                n_kv_heads=2,
                n_layers=2,
                d_ff=48,
                seed=42,
            )
        )
    return ContextualNGramLM(tok.vocab_size, order=3)


def _cmd_demo() -> int:
    print("=== cdecode v0.1.0 — Structured Constrained Decoding & Calibration Showcase ===")
    tok = default_structured_tokenizer(340)
    lm = _build_default_lm(tok)

    schema = {
        "type": "object",
        "properties": {
            "invoice_id": {"type": "string", "pattern": "^INV-2026-[0-9]{4}$"},
            "vendor": {"type": "string", "enum": ["Northbridge", "Apex"]},
            "issue_date": {"type": "string", "enum": ["2026-04-15", "2026-02-10"]},
            "due_date": {"type": "string", "enum": ["2026-03-01", "2026-03-15"]},
            "subtotal": {"type": "integer", "minimum": 100, "maximum": 500},
            "tax": {"type": "integer", "minimum": 10, "maximum": 80},
            "total": {"type": "integer", "minimum": 110, "maximum": 580},
        },
        "required": ["invoice_id", "vendor", "issue_date", "due_date", "subtotal", "tax", "total"],
        "additionalProperties": False,
    }
    compiled = compile_json_schema(schema)
    invariants = [
        "$.issue_date <= $.due_date",
        "$.subtotal + $.tax == $.total",
    ]
    solver = SemanticInvariantSolver.from_expressions(invariants, schema=schema)

    if HAS_NUMPY and isinstance(lm, MicroTransformerLM):
        # Train LM toward an initially invalid date combination ("2026-04-15" > "2026-03-01") to showcase live backjumping + affine total derivation!
        bad_prior = '{"invoice_id":"INV-2026-0412","vendor":"Northbridge","issue_date":"2026-04-15","due_date":"2026-03-01","subtotal":240,"tax":24,"total":999}'
        lm.fit_corpus([tok.encode(bad_prior)] * 5, epochs=8, lr=9e-3)

    cal_samples = [
        CalibrationSample(nonconformity_score=0.15 * i, is_correct=(i < 16), field_path="$", mean_acceptance_mass=0.8)
        for i in range(1, 22)
    ]
    calibrator = SplitConformalCalibrator.from_samples(cal_samples, target_alpha=0.15, mode="crc")

    decoder = StandardConstrainedDecoder(
        lm,
        tok,
        compiled.machine,
        semantic_solver=solver,
        calibrator=calibrator,
        schema_digest=compiled.digest,
    )
    res = decoder.decode(
        "extract:",
        config=DecodeConfig(
            sampling=SamplingParams(greedy=True),
            enable_jump_forward=True,
            max_semantic_backtracks=8,
        ),
    )

    print(f"\n[1] Constrained + Affine-Solved + Backjumped Output (digest={res.schema_version_digest[:20]}...):")
    print("   ", res.text)
    print(
        f"    steps={res.total_steps} | lm_calls={res.lm_forward_calls} | "
        f"jump_forward={res.jump_forward_tokens} | backtracks={len(res.backtracks)} | "
        f"grammar_ok={res.is_valid_grammar} | semantics_ok={res.is_valid_semantics}"
    )
    if res.conformal_certificate is not None:
        c = res.conformal_certificate
        print(
            f"    conformal: action={c.action.value} | confidence={c.record_confidence:.3f} | "
            f"nonconformity={c.record_nonconformity:.3f} <= q_hat={c.threshold_q_hat:.3f}"
        )

    # [2] Speculative Verification
    draft = ContextualNGramLM(tok.vocab_size, order=3)
    draft.fit([tok.encode(res.text)] * 4)
    spec_dec = SpeculativeConstrainedDecoder(lm, tok, compiled.machine, draft_lm=draft)
    spec_res = spec_dec.decode(
        "extract:",
        config=DecodeConfig(
            mode=DecodeMode.SPECULATIVE,
            speculative_draft_k=5,
            sampling=SamplingParams(seed=7),
        ),
    )
    st = spec_res.speculative_stats
    assert st is not None
    print(
        f"\n[2] Grammar-Guided Speculative Verification:"
        f"\n    tokens={spec_res.total_steps} | target_calls={spec_res.lm_forward_calls} "
        f"({st.tokens_per_target_call:.2f} tok/call) | draft_accept_rate={st.acceptance_rate:.1%}"
    )

    # [3] Twisted SMC overcoming local-masking myopia
    byte_tok = ByteBPETokenizer()
    A, B, ONE, TWO, X = ord("A"), ord("B"), ord("1"), ord("2"), ord("X")
    oracle = TabularOracleLM(
        byte_tok.vocab_size,
        {(): {A: 0.65, B: 0.35}, (A,): {ONE: 0.01, X: 0.99}, (B,): {TWO: 0.96, X: 0.04}},
    )
    g_ab = compile_enum_literals_dfa(["A1", "B2"])
    smc = TwistedSMCDecoder(oracle, byte_tok, g_ab, credit_table=GrammarCreditTable())
    wins = {"A1": 0, "B2": 0}
    for s_i in range(60):
        r_smc = smc.decode("", config=DecodeConfig(mode=DecodeMode.TWISTED_SMC, smc_num_particles=10, sampling=SamplingParams(seed=s_i), record_step_traces=False))
        wins[r_smc.text] += 1
    true_b2 = (0.35 * 0.96) / (0.65 * 0.01 + 0.35 * 0.96)
    print(
        f"\n[3] Grammar-Aligned Twisted SMC (Garden-Path Posterior Recovery):"
        f"\n    True P*(B2)={true_b2:.1%} | Greedy Local-Masking P(B2)=0.0% (picks A1!) | Twisted SMC P(B2)={wins['B2']/60:.1%}"
    )
    return 0


def _cmd_bench(as_json: bool) -> int:
    report = run_benchmark_suite()
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"cdecode R&D Benchmark Suite ({report['suite']}) — elapsed {report['elapsed_seconds']}s")
        print(f"Overall Pass: {report['all_invariants_passed']}")
        for key in (
            "1_schema_and_semantic_compliance",
            "2_speculative_constrained_verification",
            "3_twisted_smc_posterior_alignment",
            "4_conformal_risk_control",
            "5_euler_trie_mask_compiler",
        ):
            print(f"\n[{key}]")
            for k, v in report[key].items():
                print(f"  {k}: {v}")
    return 0 if report["all_invariants_passed"] else 2


def _cmd_regex_inspect(pattern: str, extended: bool, as_json: bool) -> int:
    dfa = compile_regex(pattern, extended=extended)
    witness = dfa.shortest_witness()
    forced = dfa.forced_bytes(dfa.initial_state())
    info = {
        "pattern": pattern,
        "extended": extended,
        "num_states": dfa.num_states,
        "num_accept_states": len(dfa.accept_states),
        "is_empty": dfa.is_empty(),
        "forced_prefix": forced.decode("utf-8", errors="replace"),
        "shortest_witness": witness.decode("utf-8", errors="replace") if witness is not None else None,
    }
    if as_json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        for k, v in info.items():
            print(f"{k}: {v}")
    return 0


def _cmd_schema_compile(schema_arg: str, sample: bool, as_json: bool) -> int:
    schema = _load_json_or_file(schema_arg)
    compiled = compile_json_schema(schema)
    out: dict[str, Any] = {
        "digest": compiled.digest,
        "productions": len(compiled.grammar.productions),
        "terminals": len(compiled.grammar.terminals),
        "forced_prefix": compiled.machine.forced_bytes(compiled.machine.initial_state()).decode("utf-8", errors="replace"),
    }
    if sample:
        tok = default_structured_tokenizer(340)
        lm = _build_default_lm(tok)
        dec = StandardConstrainedDecoder(lm, tok, compiled.machine, schema_digest=compiled.digest)
        res = dec.decode("", config=DecodeConfig(sampling=SamplingParams(seed=42)))
        out["sample_output"] = res.parsed_json if res.parsed_json is not None else res.text
        out["sample_valid"] = res.is_valid_grammar
    if as_json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        for k, v in out.items():
            print(f"{k}: {v}")
    return 0


def _cmd_schema_diff(old_arg: str, new_arg: str, as_json: bool) -> int:
    old_s = _load_json_or_file(old_arg)
    new_s = _load_json_or_file(new_arg)
    rep = check_output_schema_compatibility(old_s, new_s)
    if as_json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(f"backward_compatible: {rep.is_backward_compatible}")
        for b in rep.breaking_changes:
            print(f"  [BREAKING] {b}")
        for nb in rep.non_breaking_changes:
            print(f"  [SAFE]     {nb}")
    return 0 if rep.is_backward_compatible else 2


def _cmd_decode(args: argparse.Namespace) -> int:
    tok = default_structured_tokenizer(340)
    lm = _build_default_lm(tok)

    raw_schema: dict[str, Any] | None = None
    digest: str | None = None
    if args.schema is not None:
        raw_schema = _load_json_or_file(args.schema)
        compiled = compile_json_schema(raw_schema)
        constraint: Any = compiled.machine
        digest = compiled.digest
    else:
        ebnf_txt = _load_text_or_file(args.ebnf)
        constraint = compile_ebnf(ebnf_txt)

    solver = (
        SemanticInvariantSolver.from_expressions(args.invariant, schema=raw_schema)
        if args.invariant
        else None
    )
    mode = DecodeMode(args.mode)
    cfg = DecodeConfig(
        max_new_tokens=args.max_tokens,
        mode=mode,
        sampling=SamplingParams(
            temperature=args.temperature,
            seed=args.seed,
            greedy=args.greedy,
        ),
    )

    if mode == DecodeMode.SPECULATIVE and not solver:
        draft = ContextualNGramLM(tok.vocab_size, order=3)
        res = SpeculativeConstrainedDecoder(
            lm, tok, constraint, draft_lm=draft, schema_digest=digest
        ).decode(args.prompt, config=cfg)
    elif mode == DecodeMode.TWISTED_SMC and not solver:
        res = TwistedSMCDecoder(
            lm, tok, constraint, schema_digest=digest
        ).decode(args.prompt, config=cfg)
    else:
        res = StandardConstrainedDecoder(
            lm, tok, constraint, semantic_solver=solver, schema_digest=digest
        ).decode(args.prompt, config=cfg)

    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(res.text)
    return 0 if (res.is_valid_grammar and res.is_valid_semantics) else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cdecode",
        description="Grammar-compiled constrained decoding, speculative verification, semantic solving, Twisted SMC, and conformal calibration.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run an end-to-end constrained decoding & calibration showcase")

    p_bench = sub.add_parser("bench", help="Run the 5-pillar quantitative R&D benchmark suite")
    p_bench.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")

    p_rx = sub.add_parser("regex-inspect", help="Compile and inspect a byte/UTF-8 regular expression DFA")
    p_rx.add_argument("pattern", help="Regular expression pattern")
    p_rx.add_argument("--extended", action="store_true", help="Enable '&' intersection and '~' complement")
    p_rx.add_argument("--json", action="store_true", help="Emit JSON output")

    p_sc = sub.add_parser("schema-compile", help="Compile a JSON Schema Draft 2020-12 file or inline JSON")
    p_sc.add_argument("schema", help="Path to schema.json or inline JSON object")
    p_sc.add_argument("--sample", action="store_true", help="Generate a sample schema-valid record")
    p_sc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_sd = sub.add_parser("schema-diff", help="Verify output backward compatibility between two JSON Schemas")
    p_sd.add_argument("old_schema", help="Path or JSON of existing consumer schema")
    p_sd.add_argument("new_schema", help="Path or JSON of candidate producer schema")
    p_sd.add_argument("--json", action="store_true", help="Emit JSON output")

    p_dec = sub.add_parser("decode", help="Run constrained generation under a JSON Schema or EBNF grammar")
    grp = p_dec.add_mutually_exclusive_group(required=True)
    grp.add_argument("--schema", help="JSON Schema file path or inline JSON string")
    grp.add_argument("--ebnf", help="EBNF grammar file path or inline grammar text")
    p_dec.add_argument("--invariant", action="append", default=[], help="Semantic invariant DSL rule (repeatable)")
    p_dec.add_argument("--mode", choices=["standard", "speculative", "smc"], default="standard")
    p_dec.add_argument("--prompt", default="", help="Input prompt prefix")
    p_dec.add_argument("--max-tokens", type=int, default=128)
    p_dec.add_argument("--temperature", type=float, default=0.8)
    p_dec.add_argument("--seed", type=int, default=42)
    p_dec.add_argument("--greedy", action="store_true")
    p_dec.add_argument("--json", action="store_true", help="Emit full DecodeResult JSON envelope")

    p_srv = sub.add_parser("serve", help="Start the C-Platform HTTP/JSON constrained decoding sidecar")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8790)
    p_srv.add_argument("--token", default=None, help="Optional Bearer token required on /v1/* endpoints")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return _cmd_demo()
        if args.command == "bench":
            return _cmd_bench(args.json)
        if args.command == "regex-inspect":
            return _cmd_regex_inspect(args.pattern, args.extended, args.json)
        if args.command == "schema-compile":
            return _cmd_schema_compile(args.schema, args.sample, args.json)
        if args.command == "schema-diff":
            return _cmd_schema_diff(args.old_schema, args.new_schema, args.json)
        if args.command == "decode":
            return _cmd_decode(args)
        if args.command == "serve":
            srv = create_http_server(args.host, args.port, auth_token=args.token)
            print(f"cdecode HTTP API listening on http://{args.host}:{args.port}")
            try:
                srv.serve_forever()
            except KeyboardInterrupt:  # pragma: no cover
                pass
            finally:
                srv.server_close()
            return 0
    except CDecodeError as exc:
        print(json.dumps(exc.to_dict()), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
