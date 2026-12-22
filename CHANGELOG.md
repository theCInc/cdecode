# Changelog

All notable changes to `cdecode` are documented in this file.

## [0.1.0] - 2026-12-22

### Added
- **Byte-Level Automata (`cdecode.automata`)**: Russ Cox UTF-8 scalar range decomposition, exact signed integer range DFAs, byte-column minterm subset construction, dead-end-free Hopcroft $O(K N \log N)$ minimization, and extended regular expression boolean algebra (`&` intersection, `~` complement, `is_subset_of`, BFS `shortest_witness`).
- **Pushdown CFGs & JSON Schema Compiler (`cdecode.grammar`, `cdecode.schema`)**: EBNF/GBNF parser, hash-consed terminal-embedded PDA with Tail-Call Elimination ($O(1)$ stack across arbitrary-length arrays/objects), RFC-8259 JSON string wire-escape DFA transducer, modular `multipleOf` DFAs, $O(m)$ linear optional-property chains, recursive `$defs`/`$ref`, and `SchemaRegistry` with formal DFA counterexample compatibility analysis.
- **Vocabulary Radix Trie & Token Healing (`cdecode.vocab`)**: Euler-tour ordered byte radix trie, 8-bit chunk LUT bitset remapping, 256-bit DFA self-loop $O(1)$ subtree skipping, deterministic jump-forward token fusion, and subword prompt token healing.
- **Incremental Semantic Constraint Solver (`cdecode.semantics`)**: Streaming byte-level JSON observer, safe cross-field invariant DSL (`sum`, `count`, `min`, `max`, `approx`, `unique`, `=>`), 3-valued Kleene interval early refutation, dynamic affine equality domain solving, and conflict-directed sub-token AST backjumping with KV-cache rollback.
- **Decoding Runtimes (`cdecode.decoding`)**: `StandardConstrainedDecoder`, fused single-pass `SpeculativeConstrainedDecoder` (exact masked Leviathan rejection sampling), `TwistedSMCDecoder` with `GrammarCreditTable` Bellman survival potentials, and thread-safe `ConstrainedBatchEngine` with in-flight idempotency coalescing.
- **Conformal Calibration (`cdecode.calibration`)**: Mask-aware token-to-field provenance (separating forced structural tokens from semantic decision tokens), Angelopoulos Conformal Risk Control (CRC), IRLS Platt confidence scaling, and two-sample Kolmogorov-Smirnov pre-mask acceptance-mass drift detection.
- **Language Models, Adapters, CLI & HTTP Sidecar (`cdecode.lm`, `cdecode.cli`, `cdecode.server`)**: Lossless `ByteBPETokenizer`, forkable/truncatable `KVCache`, RoPE + RMSNorm + GQA + SwiGLU `MicroTransformerLM` with analytical backpropagation, `ContextualNGramLM`, `PromptLookupDrafter`, `HuggingFaceLogitsProcessorBridge`, `OpenAICompatibleHTTPAdapter`, `cdecode` CLI, and `ThreadingHTTPServer` `/v1/*` API.
