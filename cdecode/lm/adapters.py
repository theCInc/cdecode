"""Language model adapters: Contextual N-Gram LM, Tabular Exact-Oracle LM, Prompt-Lookup Drafter,
HuggingFace/vLLM LogitsProcessor bridge, and OpenAI-compatible HTTP client."""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from cdecode.core.bitset import HAS_NUMPY
from cdecode.core.types import GrammarConstraint, TokenizerProtocol
from cdecode.vocab.mask_compiler import MaskCompiler

if HAS_NUMPY:
    import numpy as _np
else:  # pragma: no cover
    _np = None  # type: ignore[assignment]


@dataclass
class SequenceHistoryCache:
    """Lightweight forkable/truncatable token-history cache for N-gram and Tabular LMs."""

    tokens: list[int] = field(default_factory=list)

    @property
    def seq_len(self) -> int:
        return len(self.tokens)

    def truncate(self, new_seq_len: int) -> None:
        del self.tokens[max(0, int(new_seq_len)) :]

    def fork(self) -> SequenceHistoryCache:
        return SequenceHistoryCache(tokens=list(self.tokens))


class ContextualNGramLM:
    """Fast interpolated variable-order `(1..order)` token LanguageModel.

    Works with zero external dependencies (both NumPy and pure-Python modes), trains in
    under 2 milliseconds on structured examples, and serves as an effective speculative
    draft model `q` or standalone lightweight runtime model.
    """

    def __init__(self, vocab_size: int, *, order: int = 4, smoothing: float = 0.02) -> None:
        self._vocab_size = vocab_size
        self.order = max(1, order)
        self.smoothing = smoothing
        self._counts: dict[tuple[int, ...], dict[int, float]] = {}
        self._totals: dict[tuple[int, ...], float] = {}
        self._unigram: list[float] = [1.0 / vocab_size] * vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def new_cache(self) -> SequenceHistoryCache:
        return SequenceHistoryCache()

    def fit(self, sequences: Sequence[Sequence[int]], *, weight: float = 1.0) -> None:
        uni_counts = [self.smoothing] * self._vocab_size
        for seq in sequences:
            n = len(seq)
            for idx, target in enumerate(seq):
                if 0 <= target < self._vocab_size:
                    uni_counts[target] += weight
                for ctx_len in range(1, self.order):
                    if idx >= ctx_len:
                        ctx = tuple(seq[idx - ctx_len : idx])
                        bucket = self._counts.setdefault(ctx, {})
                        bucket[target] = bucket.get(target, 0.0) + weight
                        self._totals[ctx] = self._totals.get(ctx, 0.0) + weight
        u_sum = sum(uni_counts)
        self._unigram = [c / u_sum for c in uni_counts]

    def _logits_for_history(self, history: Sequence[int]) -> list[float]:
        # Interpolate back from longest available context to unigram prior
        probs = [0.08 * p for p in self._unigram]
        mass_used = 0.08
        rem_budget = 0.92
        max_ctx = min(len(history), self.order - 1)

        for ctx_len in range(max_ctx, 0, -1):
            ctx = tuple(history[-ctx_len:])
            bucket = self._counts.get(ctx)
            if bucket is None:
                continue
            tot = self._totals[ctx]
            w = rem_budget * 0.72 if ctx_len > 1 else rem_budget
            inv_tot = w / tot
            for tid, cnt in bucket.items():
                probs[tid] += cnt * inv_tot
            mass_used += w
            rem_budget = max(0.0, 1.0 - mass_used)

        if rem_budget > 1e-9:
            for tid in range(self._vocab_size):
                probs[tid] += rem_budget * self._unigram[tid]

        return [math.log(max(p, 1e-18)) for p in probs]

    def prefill(self, token_ids: Sequence[int], cache: SequenceHistoryCache) -> list[float]:
        cache.tokens = list(token_ids)
        return self._logits_for_history(cache.tokens)

    def step(self, token_id: int, cache: SequenceHistoryCache) -> list[float]:
        cache.tokens.append(token_id)
        return self._logits_for_history(cache.tokens)

    def verify_block(self, token_ids: Sequence[int], cache: SequenceHistoryCache) -> list[list[float]]:
        out: list[list[float]] = []
        for tid in token_ids:
            out.append(self.step(tid, cache))
        return out


class TabularOracleLM:
    """Exact programmable conditional-distribution LM for mathematical posterior verification.

    Allows specifying exact next-token log-probabilities conditioned on generated prefix tuples
    `(generated_tokens_after_prompt) -> dict[token_id, prob]`, enabling closed-form ground-truth
    posterior comparison for Twisted SMC and speculative rejection sampling theorems.
    """

    def __init__(
        self,
        vocab_size: int,
        transitions: Mapping[tuple[int, ...], Mapping[int, float]],
        *,
        prompt_len: int = 0,
        default_prob: float = 1e-6,
    ) -> None:
        self._vocab_size = vocab_size
        self.transitions: dict[tuple[int, ...], dict[int, float]] = {
            tuple(k): dict(v) for k, v in transitions.items()
        }
        self.prompt_len = prompt_len
        self.default_prob = default_prob
        self.forward_calls = 0

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def new_cache(self) -> SequenceHistoryCache:
        return SequenceHistoryCache()

    def _logits(self, all_tokens: Sequence[int]) -> list[float]:
        gen_prefix = tuple(all_tokens[self.prompt_len :])
        row = self.transitions.get(gen_prefix)
        logits = [math.log(self.default_prob)] * self._vocab_size
        if row is not None:
            for tid, prob in row.items():
                logits[tid] = math.log(max(prob, 1e-30))
        return logits

    def prefill(self, token_ids: Sequence[int], cache: SequenceHistoryCache) -> list[float]:
        self.forward_calls += 1
        self.prompt_len = len(token_ids)
        cache.tokens = list(token_ids)
        return self._logits(cache.tokens)

    def step(self, token_id: int, cache: SequenceHistoryCache) -> list[float]:
        self.forward_calls += 1
        cache.tokens.append(token_id)
        return self._logits(cache.tokens)

    def verify_block(self, token_ids: Sequence[int], cache: SequenceHistoryCache) -> list[list[float]]:
        self.forward_calls += 1
        out: list[list[float]] = []
        for tid in token_ids:
            cache.tokens.append(tid)
            out.append(self._logits(cache.tokens))
        return out


class PromptLookupDrafter:
    """Zero-weight Prompt-Lookup + Grammar Fast-Forward speculative drafter.

    Proposes up to `k` grammar-valid tokens by matching trailing context n-grams `(n=3, 2, 1)`
    against the input prompt and falling back to grammar-forced structural continuations.
    Particularly effective on grounded document extraction where entity strings appear in the prompt.
    """

    def __init__(self, prompt_tokens: Sequence[int], *, peaked_logit: float = 8.0) -> None:
        self.prompt_tokens = tuple(prompt_tokens)
        self.peaked_logit = peaked_logit

    def propose_logit_bias(self, recent_tokens: Sequence[int], vocab_size: int) -> list[float]:
        logits = [0.0] * vocab_size
        p = self.prompt_tokens
        np_len = len(p)
        for n in (3, 2, 1):
            if len(recent_tokens) < n or np_len <= n:
                continue
            needle = tuple(recent_tokens[-n:])
            # Scan backwards so most recent occurrence wins
            for i in range(np_len - n - 1, -1, -1):
                if p[i : i + n] == needle:
                    cand = p[i + n]
                    if 0 <= cand < vocab_size:
                        logits[cand] = self.peaked_logit
                        return logits
        return logits


class HuggingFaceLogitsProcessorBridge:
    """Drop-in stateful logits processor compatible with HuggingFace `transformers` and `vLLM`.

    Usage with `transformers`:
        processor = HuggingFaceLogitsProcessorBridge.from_schema(schema, tokenizer_adapter)
        model.generate(input_ids, logits_processor=[processor])
    """

    def __init__(self, mask_compiler: MaskCompiler) -> None:
        self.mask_compiler = mask_compiler
        self._state = mask_compiler.constraint.initial_state()
        self._last_seq_len: int | None = None

    def reset(self) -> None:
        self._state = self.mask_compiler.constraint.initial_state()
        self._last_seq_len = None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        # Extract 1D token sequence (supports batch_size=1 torch.Tensor, np.ndarray, or list)
        seq = input_ids[0] if (hasattr(input_ids, "__len__") and len(input_ids) > 0 and hasattr(input_ids[0], "__len__")) else input_ids
        seq_list = [int(x) for x in seq]

        if self._last_seq_len is None:
            self._last_seq_len = len(seq_list)
        elif len(seq_list) > self._last_seq_len:
            for tid in seq_list[self._last_seq_len :]:
                self._state = self.mask_compiler.advance_token(self._state, tid)
            self._last_seq_len = len(seq_list)

        bitset, _ = self.mask_compiler.valid_token_mask(self._state)

        # Duck-type PyTorch Tensor, NumPy ndarray, or Python list without importing torch
        cls_mod = type(scores).__module__
        if "torch" in cls_mod:  # pragma: no cover
            bool_list = bitset.to_bool_list()
            import torch  # type: ignore[import-not-found]

            mask_t = torch.tensor(bool_list, dtype=torch.bool, device=scores.device)
            if scores.ndim == 2:
                return scores.masked_fill(~mask_t.unsqueeze(0), float("-inf"))
            return scores.masked_fill(~mask_t, float("-inf"))

        if HAS_NUMPY and isinstance(scores, _np.ndarray):
            np_mask = bitset.to_numpy_mask()
            if scores.ndim == 2:
                return _np.where(np_mask[None, :], scores, -_np.inf)
            return _np.where(np_mask, scores, -_np.inf)

        neg_inf = float("-inf")
        return [float(s) if bitset.contains(i) else neg_inf for i, s in enumerate(scores)]


class OpenAICompatibleHTTPAdapter:
    """Zero-dependency HTTP client for OpenAI-compatible `/v1/completions` servers with `logit_bias`."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        transport: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._transport = transport

    def next_token_with_mask(
        self,
        prompt: str,
        allowed_token_ids: Sequence[int],
        *,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Request 1 constrained token using positive `logit_bias` over `allowed_token_ids`."""
        bias = {str(tid): 100.0 for tid in list(allowed_token_ids)[:300]}
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": temperature,
            "logprobs": 5,
            "logit_bias": bias,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/v1/completions"
        if self._transport is not None:
            return self._transport(url, payload, headers)

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
