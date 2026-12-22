# cdecode

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

**Grammar-compiled constrained decoding, speculative token verification, incremental semantic constraint solving, grammar-aligned Twisted SMC, and conformal field calibration for structured AI generation.**

Zero required runtime dependencies (pure Python 3.11+ standard library, with automatic vectorized NumPy tensor and bitmask acceleration when `numpy` is present).

Built by [C Inc.](https://cinc.ci) — licensed under [`MITNC-1.0`](LICENSE) (`MIT + NO CLAUDE`).

---

## Why `cdecode`?

First-generation constrained-decoding libraries enforce context-free syntax by zeroing out grammar-invalid logits one token at a time. In production AI systems, local syntax masking leaves four core failure modes unsolved:

1. **The Syntax–Semantics Gap** — JSON payloads that parse cleanly against a JSON Schema while violating cross-field accounting, temporal, or uniqueness invariants (`sum($.line_items[*].amount) + $.tax == $.total_amount`, `$.issue_date <= $.due_date`, `unique($.line_items[*].sku)`).
2. **Local-Masking Posterior Distortion (Garden-Path Myopia)** — Step-by-step renormalization $P_\theta(x_t \mid x_{<t}, x_t \in V_t)$ distorts the global conditional distribution $P_\theta(x \mid x \in \mathcal{L})$, frequently steering generation into high-prior prefixes whose valid completions have near-zero probability mass.
3. **Mask-Induced Mis-Calibration** — Zeroing invalid tokens forces structural punctuation and schema keys to probability `1.0`, corrupting naive token-logprob confidence scores and hiding cases where the grammar coerced an unwilling model.
4. **Throughput & Schema Drift at Concurrency** — Re-scanning large subword vocabularies per step, calling full target forward passes on deterministic structural tokens, and shipping schema edits without formal backward-compatibility checks.

`cdecode` unifies **byte-level automata theory**, **Euler-tour vocabulary radix tries**, **incremental Kleene interval constraint solving with KV-synchronized AST backjumping**, **fused grammar-masked speculative verification**, **Grammar-Aligned Twisted Sequential Monte Carlo**, and **distribution-free Conformal Risk Control (CRC)** inside a single self-contained engine.

---

## Architecture

```mermaid
flowchart LR
  S["JSON Schema 2020-12 / EBNF / Extended Regex"] --> DFA["UTF-8 & Hopcroft ByteDFA + TCO Pushdown Machine"]
  V["Byte-Level BPE Vocabulary"] --> Trie["Euler-Tour Radix Trie (256-Bit Self-Loop Subtree Skip)"]
  DFA --> MC["MaskCompiler (8-Bit LUT Bitsets)"]
  Trie --> MC
  MC --> Dec["Standard + Jump-Forward | Speculative Verify | Twisted SMC"]
  Dec --> Sem["Kleene Interval Propagator + Affine Solver + Sub-Token Backjumper"]
  Sem -- "Tabu Mask + KVCache.truncate()" --> Dec
  Dec --> CRC["Mask-Aware Provenance & Conformal Risk Control"]
  CRC --> Out["Typed Record + Routing Certificate (AUTO_COMMIT | ESCALATE_REVIEW)"]
```

---

## Core Capabilities

- **Dead-End-Free Hopcroft `ByteDFA` & Extended Regex Algebra (`cdecode.automata`)** — Russ Cox UTF-8 scalar range decomposition (`U+0000..U+10FFFF` excluding surrogates), exact signed decimal integer & fractional range DFAs, byte-column minterm compression, Hopcroft $O(K N \log N)$ minimization with backward co-reachability pruning (guaranteeing zero dead ends at decode time), and full boolean set algebra (`&` intersection, `~` complement, `.difference()`, `.is_subset_of()`, lexicographic BFS `.shortest_witness()`).
- **Tail-Call Eliminated Pushdown CFGs & JSON Schema Draft 2020-12 Compiler (`cdecode.grammar`, `cdecode.schema`)** — Embeds minimized terminal DFAs inside hash-consed pushdown threads with exact Tail-Call Elimination ($O(1)$ constant stack depth and state reuse across arbitrary-length arrays), 1-pass RFC-8259 JSON string wire-escape DFA transduction, $k$-state modular `multipleOf` DFAs, $O(m)$ linear optional-property chains, `anyOf`/`oneOf`/`allOf`, recursive `$defs`/`$ref`, and `SchemaRegistry` with formal DFA counterexample compatibility checking.
- **Euler-Tour Vocabulary Radix Trie & Prompt Token Healing (`cdecode.vocab`)** — Numbers vocabulary tokens in DFS Euler order `[euler_in, euler_out)` with 8-bit chunk LUT remapping, skips entire subtrees in $O(1)$ via 256-bit DFA self-loop masks (`subtree_byte_mask & ~self_loop_byte_mask == 0`), fuses deterministic structural paths via jump-forward tokenization, and heals split BPE tokens across prompt boundaries.
- **Kleene Interval Propagator, Dynamic Affine Solver & Conflict-Directed Backjumper (`cdecode.semantics`)** — Tracks streaming JSONPaths and byte/token spans byte-by-byte; refutes violated sum/date/uniqueness invariants mid-generation before arrays close; algebraically solves affine equalities (`$.subtotal + $.tax == $.total`) before decoding the target field; and rewinds sub-token decision checkpoints with tabu masks and `KVCache.truncate()`.
- **Fused Grammar-Masked Speculative Verification (`cdecode.decoding.speculative`)** — Fuses deferred correction/bonus tokens with $K$ grammar-masked draft tokens (`ContextualNGramLM`, small neural drafter, or zero-weight `PromptLookupDrafter`) into a single `verify_block` forward pass under exact Leviathan-Kalman-Matias residual resampling.
- **Grammar-Aligned Twisted Sequential Monte Carlo (`cdecode.decoding.smc`)** — Runs $N$ forked-KV particle trajectories reweighted by telescoping twisted potentials $w_t = w_{t-1} (\tilde{Z}_t / \hat{\psi}_{t-1})$ with low-variance Systematic Resampling and backward Bellman updates (`GrammarCreditTable`), recovering the true posterior $P_\theta(x \mid x \in \mathcal{L})$ and an unbiased marginal likelihood estimate $\hat{Z}$.
- **Mask-Aware Conformal Risk Control & Drift Detection (`cdecode.calibration`)** — Separates forced structural tokens from free semantic decision tokens, tracks pre-mask grammar acceptance mass $Z_t$ to detect schema coercion, fits IRLS Platt confidence scalers, certifies finite-sample selective false-commit risk $\mathbb{E}[\text{Loss}] \le \alpha$ via Angelopoulos Conformal Risk Control, and monitors production shift via two-sample Kolmogorov-Smirnov tests.
- **Built-in Differentiable Causal Transformer & Production Adapters (`cdecode.lm`, `cdecode.server`)** — Includes a lossless `ByteBPETokenizer`, forkable/truncatable `KVCache`, RoPE + RMSNorm + Grouped-Query Attention + SwiGLU `MicroTransformerLM` (with finite-difference-verified analytical backpropagation), `HuggingFaceLogitsProcessorBridge` (for `transformers` / `vLLM`), `OpenAICompatibleHTTPAdapter`, `ConstrainedBatchEngine` (with in-flight idempotency coalescing), CLI, and HTTP/JSON sidecar server.

---

## Installation

```bash
git clone https://github.com/theCInc/cdecode.git
cd cdecode
pip install -e ".[accel]"   # or `pip install -e .` for zero-dependency stdlib mode
```

Run directly from a fresh checkout with Python 3.11+:

```bash
python3 -m cdecode demo
python3 -m cdecode bench
```

---

## Quickstart

### 1. JSON Schema + Cross-Field Semantic Invariants + Jump-Forward

```python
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

schema = {
    "type": "object",
    "properties": {
        "invoice_id": {"type": "string", "pattern": "^INV-2026-[0-9]{4}$"},
        "issue_date": {"type": "string", "format": "date"},
        "due_date": {"type": "string", "format": "date"},
        "subtotal": {"type": "integer", "minimum": 10, "maximum": 5000},
        "tax": {"type": "integer", "minimum": 0, "maximum": 1000},
        "total": {"type": "integer", "minimum": 10, "maximum": 6000},
    },
    "required": ["invoice_id", "issue_date", "due_date", "subtotal", "tax", "total"],
    "additionalProperties": False,
}

compiled = compile_json_schema(schema)
solver = SemanticInvariantSolver.from_expressions(
    ["$.issue_date <= $.due_date", "$.subtotal + $.tax == $.total"],
    schema=schema,
)

tok = default_structured_tokenizer()
lm = MicroTransformerLM(TransformerConfig(vocab_size=tok.vocab_size))
decoder = StandardConstrainedDecoder(lm, tok, compiled.machine, semantic_solver=solver)

result = decoder.decode("extract:", config=DecodeConfig(sampling=SamplingParams(seed=42)))
assert result.is_valid_grammar and result.is_valid_semantics
print(result.parsed_json)
```

### 2. Grammar-Aligned Twisted SMC (Eliminating Local-Masking Myopia)

```python
from cdecode import (
    ByteBPETokenizer,
    DecodeConfig,
    DecodeMode,
    SamplingParams,
    TabularOracleLM,
    TwistedSMCDecoder,
    compile_enum_literals_dfa,
)

tok = ByteBPETokenizer()
A, B, ONE, TWO, X = ord("A"), ord("B"), ord("1"), ord("2"), ord("X")
# "A" looks higher-probability locally (0.65 vs 0.35), but 99% of "A"'s continuations are invalid ("X").
# True posterior P*(B2 | valid) = (0.35 * 0.95) / (0.65 * 0.01 + 0.35 * 0.95) = 98.08%.
oracle = TabularOracleLM(tok.vocab_size, {(): {A: 0.65, B: 0.35}, (A,): {ONE: 0.01, X: 0.99}, (B,): {TWO: 0.95, X: 0.05}})
grammar = compile_enum_literals_dfa(["A1", "B2"])

smc = TwistedSMCDecoder(oracle, tok, grammar)
res = smc.decode("", config=DecodeConfig(mode=DecodeMode.TWISTED_SMC, smc_num_particles=12, sampling=SamplingParams(seed=7)))
print(res.text, "log_Z_hat=", round(res.smc_stats.log_marginal_likelihood, 4))
```

### 3. Formal Schema Upgrade Compatibility Check (with Counterexample Witness)

```python
from cdecode import check_output_schema_compatibility

v1 = {"type": "object", "properties": {"id": {"type": "string", "pattern": "^INV-[0-9]{4}$"}}, "required": ["id"]}
v2 = {"type": "object", "properties": {"id": {"type": "string", "pattern": "^(?:INV|ORD)-[0-9]{4}$"}}, "required": ["id"]}

report = check_output_schema_compatibility(v1, v2)
print(report.is_backward_compatible)  # False
print(report.breaking_changes[0])     # Counterexample 'ORD-0000' synthesized via Hopcroft DFA difference
```

### 4. Drop-In HuggingFace `transformers` / `vLLM` Bridge

```python
from cdecode import HuggingFaceLogitsProcessorBridge, MaskCompiler, compile_json_schema

compiled = compile_json_schema({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
processor = HuggingFaceLogitsProcessorBridge(MaskCompiler.from_tokenizer(compiled.machine, tokenizer))
# Pass `logits_processor=[processor]` to `model.generate(...)`
```

---

## Reproducible R&D Benchmark Suite

Measured locally on Python 3.12 + NumPy 1.26 (`python3 -m cdecode bench`):

| Benchmark Pillar | Baseline / Unconstrained | `cdecode` Result | Key Verification Metric |
| --- | --- | --- | --- |
| **1. Schema & Cross-Field Invariant Compliance** | `0.0%` syntactic / `0.0%` semantic | **`100.0%` syntactic & `100.0%` semantic** | `41.2%` forward-call reduction (`54.8%` jump-forward tokens) |
| **2. Fused Speculative Constrained Verification** | `2,238` target forward calls (`1,801` w/ jump-forward) | **`906` target forward calls (`2.47x` speedup)** | `2.42` tokens/target call; `TVD = 0.0542` vs. exact target |
| **3. Grammar-Aligned Twisted SMC (12 particles)** | Local-masking `TVD = 0.5804`, `KL = 0.9660` | **`TVD = 0.0196`, `KL = 0.0037` (`258.5x` lower KL)** | Marginal $\hat{Z} = 0.1942$ vs. analytical $Z = 0.1945$ |
| **4. Split-Conformal Risk Control ($\alpha = 0.10$)** | Uncalibrated `ECE = 0.1135` | **Empirical false-commit risk `0.1000 <= 0.10`** | `65.6%` auto-commit coverage; Platt `ECE = 0.0564`, `AUROC = 0.8108` |
| **5. Euler-Trie Mask Compiler + Self-Loop Skip** | Brute-force $O(\|V\|)$ per-token DFA scan | **`100%` bit-for-bit oracle agreement** | `0.64 µs` p50 lookup; `246` $O(1)$ subtree skips; `72.2%` cache hit rate |

> **Methodology note:** `cdecode bench` is a deterministic, self-contained in-repo R&D verification suite running real neural (`MicroTransformerLM`), n-gram, and exact analytical-oracle experiments on CPU. Wall-clock speedups on 7B–70B GPU models depend on target-to-draft parameter ratios, batch concurrency, and schema structural density.

---

## CLI & HTTP API Reference

```bash
cdecode demo                                              # End-to-end showcase across all 5 subsystems
cdecode bench [--json]                                    # Run the 5-pillar quantitative benchmark suite
cdecode regex-inspect "[a-z0-9-]{4,12}&~.*--.*" --extended # Inspect Hopcroft DFA states, forced prefix & witness
cdecode schema-compile examples/schemas/ap_invoice_v1.json --sample
cdecode schema-diff old_schema.json new_schema.json       # Formal backward-compatibility & witness check
cdecode decode --schema examples/schemas/ap_invoice_v1.json \
  --invariant "sum($.line_items[*].amount) + $.tax == $.total_amount" --json
cdecode serve --host 127.0.0.1 --port 8790 --token "$CDECODE_TOKEN"
```

HTTP sidecar endpoints (`cdecode serve`):
- `GET /healthz` — Liveness & calibration state
- `GET /v1/metrics` — Latency percentiles (`p50`/`p95`/`p99`), idempotency hits, mask cache hit rate
- `GET /v1/schemas` / `POST /v1/schemas/register` — Version-pinned `SchemaRegistry` management
- `POST /v1/schemas/compatibility` — Structural & DFA counterexample compatibility check
- `POST /v1/regex/inspect` — Extended regular expression DFA inspection
- `POST /v1/calibrate` — Fit `SplitConformalCalibrator` thresholds on labeled traces
- `POST /v1/decode` — Constrained generation (`standard`, `speculative`, `smc`) with invariants & conformal certificates

---

## Tests & Runnable Examples

```bash
python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 examples/01_invoice_extraction_and_semantic_solving.py
PYTHONPATH=. python3 examples/02_speculative_and_jump_forward_speedup.py
PYTHONPATH=. python3 examples/03_twisted_smc_vs_local_myopia.py
PYTHONPATH=. python3 examples/04_conformal_risk_control_and_escalation.py
PYTHONPATH=. python3 examples/05_schema_registry_and_dsl_grammars.py
```

---

## Documentation & Security

See [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md).
To report a security vulnerability privately, email **security@cinc.ci**.

## License

MIT + NO CLAUDE License ([`MITNC-1.0`](LICENSE), SPDX: `LicenseRef-MITNC-1.0`) — Copyright (c) 2026 [C Inc.](https://cinc.ci). Permissive MIT-style terms for everyone except Anthropic, PBC (see [`the-shop/mitnc`](https://github.com/the-shop/mitnc)). Source-available, not OSI-approved open source.
