# `cdecode` Architecture & Mathematical Foundations

`cdecode` is an applied AI systems and formal-methods engine developed by [C Inc.](https://cinc.ci) for **distribution-faithful, semantically verified, and conformally calibrated structured generation**.

Existing constrained-decoding runtimes enforce context-free syntax by zeroing invalid vocabulary logits step-by-step. In production software, pure local syntax masking leaves four fundamental failure modes unresolved:

1. **Subword Boundary & Mask Compilation Overhead** — Intersecting multi-byte BPE tokens with Unicode regular expressions and recursive JSON Schemas at 128k+ vocabulary scale.
2. **The Syntax–Semantics Gap** — Payloads that satisfy JSON Schema syntax while violating cross-field accounting, temporal, or uniqueness invariants (`sum(items[*].amount) + tax == total`, `issue_date <= due_date`, `unique(items[*].sku)`).
3. **Local-Masking Posterior Distortion (Garden-Path Myopia)** — Greedy renormalization $p_\theta(x_t \mid x_{<t}, x_t \in V_t)$ distorts the true global conditional distribution $P_\theta(x \mid x \in \mathcal{L})$ whenever future grammar survival mass varies across branches.
4. **Mask-Induced Mis-Calibration** — Zeroing invalid tokens inflates post-mask probabilities on forced structural tokens to `1.0`, breaking naive log-probability confidence thresholds.

---

## System Pipeline

```mermaid
flowchart TD
  Schema["JSON Schema Draft 2020-12 / EBNF / Extended Regex"] --> UTF8["Russ Cox UTF-8 & Bounded Integer Range Decomposer"]
  UTF8 --> DFA["Minterm Subset Construction & Hopcroft O(K N log N) ByteDFA"]
  DFA --> PDA["Hash-Consed Pushdown Automaton (Tail-Call Eliminated)"]
  Vocab["Byte-Level BPE Vocabulary"] --> Trie["Euler-Tour Radix Trie + 256-Bit Subtree Byte Masks"]
  PDA --> MC["MaskCompiler (8-Bit LUT Bitset Remap + O(1) Self-Loop Subtree Skip)"]
  Trie --> MC

  MC --> Dec["Decoding Runtime"]
  subgraph Engines["Decoding Engines"]
    Std["Standard + Jump-Forward Token Fusion"]
    Spec["Fused Leviathan Grammar-Masked Speculative Verification"]
    SMC["Grammar-Aligned Twisted SMC + Bellman Credit Table"]
  end
  Dec --> Engines

  Engines --> Obs["StreamingJsonObserver (Live JSONPath & Byte/Token Spans)"]
  Obs --> Sem["Kleene 3-Valued Interval Propagator & Affine Equality Solver"]
  Sem -- "VIOLATED -> Conflict-Directed Backjump + KV-Cache Truncate" --> Std
  Sem -- "Derived Singleton Domain" --> Std

  Obs --> Prov["Mask-Aware Provenance & Split-Conformal Risk Controller (CRC)"]
  Prov --> Out["DecodeResult (AUTO_COMMIT | ESCALATE_REVIEW | ABSTAIN_RETRY)"]
```

---

## 1. Byte-Level Automata, UTF-8 Decomposition & Boolean Language Algebra (`cdecode/automata`)

- **UTF-8 Scalar Range Decomposition (`utf8.py`)**: Unicode character classes `[cp_lo, cp_hi]` are split across UTF-8 byte-width boundaries (`1..4` bytes, automatically excluding UTF-16 surrogates `U+D800..U+DFFF`) and recursively partitioned along 6-bit continuation blocks (`0x80..0xBF`) into minimal cartesian byte-interval products.
- **Exact Signed Integer & Modular Arithmetic DFAs (`utf8.py`, `schema/compiler.py`)**: JSON Schema `integer` bounds `[minimum, maximum]` compile directly into canonical RFC-8259 decimal digit automata (rejecting leading zeros and `-0`). `multipleOf: k` compiles into an exact $k$-state modular remainder automaton $\delta(r, d) = (10r + d) \bmod k$, intersected with the range DFA via lazy product construction.
- **Dead-End-Free Hopcroft Minimization (`dfa.py`)**: Every compiled `ByteDFA` runs forward reachability, backward co-reachability from `accept_states`, byte-column minterm compression, and Hopcroft's $O(K \cdot N \log N)$ partition refinement. Consequently, **every surviving state `q >= 0` is guaranteed co-reachable to an accepting state**: `advance_byte(q, b) != -1` guarantees a valid completion exists with zero runtime lookahead search.
- **Extended Boolean Operations**: `ByteDFA` is closed under `.intersect()`, `.union()`, `.difference()`, `.complement(utf8_only=True)`, `.is_subset_of()`, and `.shortest_witness()` (lexicographic BFS), powering both extended regexes (`&`, `~`) and formal schema compatibility verification.

---

## 2. Tail-Call Eliminated Pushdown CFGs & $O(m)$ JSON Schema Compilation (`cdecode/grammar`, `cdecode/schema`)

- **Terminal-Embedded PDA (`grammar/pda.py`)**: Normalized BNF rules embed compiled `ByteDFA` terminals directly inside active `PDAThread(term_id, dfa_state, stack)` items. Right-recursive positions (`next_dot == len(rhs)`) perform **exact Tail-Call Elimination (TCO)**, keeping call-stack depth $O(1)$ across arbitrarily long JSON arrays and object chains so `state_id` integer hashes repeat identically after every comma.
- **RFC-8259 JSON String Wire-Escape Transducer (`escape_raw_dfa_to_json_wire_string_dfa`)**: User `pattern` and `format` DFAs are defined over logical unescaped UTF-8 strings, whereas JSON wire bytes require escaping `"`, `\`, and `0x00..0x1F`. Our 1-pass NFA transducer maps every raw byte edge onto its exact escaped JSON wire representation (`\"`, `\\`, `\n`, `\u00XX`) wrapped in quotes `0x22`, then minimizes via Hopcroft.
- **Linear $O(m)$ Optional-Property Chains**: An object with $m$ properties (some required, some optional) compiles into a 2-track linear chain `(track_empty[i], track_nonempty[i])` of size $2m$ rules rather than $2^m$ subsets, guaranteeing valid comma placement without exponential state blowup.
- **Formal Schema Evolution (`SchemaRegistry` & `check_output_schema_compatibility`)**: Compares producer upgrades `old_schema -> new_schema` structurally and checks string regex/format domains via exact DFA inclusion $L(\text{new}) \subseteq L(\text{old}) \iff L(\text{new}) \setminus L(\text{old}) = \emptyset$. When a change widens output strings, `shortest_witness()` synthesizes a concrete counterexample payload.

---

## 3. Euler-Tour Vocabulary Radix Trie & 256-Bit Self-Loop Subtree Skipping (`cdecode/vocab`)

- **DFS Euler-Tour Bit-Slicing (`trie.py`)**: Vocabulary tokens are inserted into a radix-compressed byte trie and numbered in DFS order `[euler_in, euler_out)`. Each `TrieNode` also precomputes a 256-bit `subtree_byte_mask` recording all bytes present anywhere in its descendant edges.
- **$O(1)$ Self-Loop Subtree Theorem (`mask_compiler.py`)**: Each automaton state $q$ exposes a 256-bit `self_loop_byte_mask(q)` of bytes $b$ satisfying $\delta(q, b) = q$. Whenever `(child.subtree_byte_mask & ~constraint.self_loop_byte_mask(nxt_q)) == 0`, every descendant token in `child` is guaranteed to leave the automaton in live state `nxt_q`; the entire subtree is enabled via `euler_bits |= ((1 << span) - 1) << child.euler_in` without visiting descendant nodes.
- **8-Bit Chunk LUT Remapping**: Precomputed 256-entry lookup tables per byte chunk remap Euler-ordered integer bitmasks back to native token IDs in microseconds in pure Python.

---

## 4. Kleene Interval Propagation, Dynamic Affine Solving & Sub-Token Backjumping (`cdecode/semantics`)

- **Streaming AST & Span Observer (`streaming_json.py`)**: Tracks active `current_path` (`$.line_items[1].amount`), completed scalar/container values, exact byte/token spans, and open vs. closed containers with $O(1)$ immutable `snapshot()` / `restore()`.
- **Three-Valued Kleene Interval Logic (`interval_solver.py`)**: Evaluates invariants over partially generated objects (`SAT`, `VIOLATED`, `UNKNOWN`). Open arrays of non-negative schema fields propagate lower bounds `[partial_sum, +inf)`, refuting budget/cap violations mid-array before remaining items are generated.
- **Dynamic Affine Equality Narrowing**: Before entering an unemitted numeric field `x` (`is_awaiting_value_start()`), if all sibling dependencies of an affine invariant $a x + b = 0$ are already concrete, `derive_domain_for_path` probes $x \in \{0, 1, 2\}$ to verify linearity and injects an exact literal DFA for `-b / a`.
- **Conflict-Directed Sub-Token Backjumping (`backtracker.py`)**: Records checkpoints at semantic branching steps (`valid_vocab_count > 1`) tagged by JSONPath. When an invariant is refuted, the controller selects the latest dependent checkpoint with unbanned alternatives (jumping past exhausted downstream fields to upstream root-cause fields), bans the offending token in a tabu mask, restores the JSON observer, and calls `KVCache.truncate(cp.kv_seq_len)`.

---

## 5. Speculative Verification & Grammar-Aligned Twisted SMC (`cdecode/decoding`)

### Fused Grammar-Masked Speculative Verification (`speculative.py`)
Draft tokens $d_0, \dots, d_{m-1}$ are sampled from masked draft distributions $\tilde{q}_j$. Any deferred correction/bonus token from the preceding round is prepended to `verify_input = [pending_tok, d_0, ..., d_{m-1}]` and evaluated in **one** batched `target_lm.verify_block` forward pass (guaranteeing $\le 1$ target call per round even under $0\%$ acceptance). At step $j$, $d_j$ is accepted with probability $\min(1, \tilde{p}_j(d_j)/\tilde{q}_j(d_j))$; on rejection, a replacement token is drawn from $\text{norm}(\max(0, \tilde{p}_j - \tilde{q}_j))$ and `target_cache.truncate(...)` rolls back cleanly. The marginal emission distribution equals $\tilde{p}_j$ identically.

### Grammar-Aligned Twisted SMC (`smc.py`)
Maintains $N$ particles with forked KV caches (`KVCache.fork()`). Given prefix survival twist potential $\hat{\psi}(\text{prefix}) \in (0, 1]$ (with $\hat{\psi}(\emptyset) = 1$ and $\hat{\psi}(\text{COMPLETE}) = 1$), step $t$ proposes from:
$$q_t(v \mid x_{<t}) = \frac{P_\theta(v \mid x_{<t}) \, \hat{\psi}(x_{<t} \circ v)}{\tilde{Z}_t(x_{<t})}, \qquad \tilde{Z}_t(x_{<t}) = \sum_{v \in V(s_{t-1})} P_\theta(v \mid x_{<t}) \, \hat{\psi}(x_{<t} \circ v)$$
and updates incremental importance weights by $\log w_t = \log w_{t-1} + \log \tilde{Z}_t - \log \hat{\psi}(x_{<t})$. Telescoping across $t = 1 \dots T$ cancels all interior $\hat{\psi}$ factors, yielding exact target weight $P_\theta(x_{1:T}) \cdot \mathbf{1}[x_{1:T} \in \mathcal{L}]$ and an unbiased marginal acceptance estimator $\hat{Z} \approx P_\theta(x \in \mathcal{L})$. `GrammarCreditTable` updates $\hat{\psi}$ backward via Bellman expectation across particles.

---

## 6. Mask-Aware Conformal Risk Control (`cdecode/calibration`)

- **Forced vs. Semantic Separation (`provenance.py`)**: Tokens where `valid_vocab_count == 1` (forced keys, punctuation, constant enums) are excluded from semantic entropy and post-mask surprise, while pre-mask acceptance mass $Z_t = \sum_{v \in V_t} P_{\text{raw}}(v \mid x_{<t})$ captures **grammar coercion** when a model is forced into a schema against its raw distribution.
- **Conformal Risk Control (`conformal.py`)**: For monotone selective false-commit loss $\ell_i(\lambda) = \mathbf{1}[s_i \le \lambda \land \neg y_i]$, selects $\hat{\lambda} = \sup\{\lambda : (\sum_{i=1}^n \ell_i(\lambda) + 1)/(n + 1) \le \alpha\}$, certifying finite-sample selective false-commit risk $\mathbb{E}[\ell_{n+1}(\hat{\lambda})] \le \alpha$ under exchangeability.
