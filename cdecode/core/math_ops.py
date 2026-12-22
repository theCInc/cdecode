"""Numerically stable probability distributions, masked sampling, and deterministic PRNG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from cdecode.core.bitset import HAS_NUMPY, VocabBitset
from cdecode.core.errors import UnsatisfiableConstraintError, VocabularyMismatchError
from cdecode.core.types import SamplingParams

if HAS_NUMPY:
    import numpy as _np
else:  # pragma: no cover
    _np = None  # type: ignore[assignment]

NEG_INF = -1.0e30


class DeterministicRNG:
    """Portable 64-bit SplitMix64 pseudorandom generator with identical cross-backend draws.

    Using our own SplitMix64 stream ensures deterministic reproducibility regardless of
    whether NumPy or pure-Python execution is active.
    """

    __slots__ = ("_state",)

    def __init__(self, seed: int | None = 42) -> None:
        base = 0x9E3779B97F4A7C15 if seed is None else int(seed)
        self._state: int = base & 0xFFFFFFFFFFFFFFFF

    def clone(self) -> DeterministicRNG:
        rng = DeterministicRNG(0)
        rng._state = self._state
        return rng

    def fork(self, salt: int) -> DeterministicRNG:
        mixed = (self._state ^ ((salt + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        rng = DeterministicRNG(mixed)
        rng.next_u64()
        return rng

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def uniform(self) -> float:
        """Return a uniform float in (0, 1) excluding exact 0.0 and 1.0."""
        u53 = self.next_u64() >> 11
        return (u53 + 0.5) / (1 << 53)

    def integers(self, low: int, high_exclusive: int) -> int:
        span = high_exclusive - low
        if span <= 0:
            raise ValueError(f"Invalid integer range [{low}, {high_exclusive})")
        return low + (self.next_u64() % span)


@dataclass(frozen=True, slots=True)
class MaskedDistributionStats:
    """Exact pre-mask and post-mask probability metrics at a single decoding step."""

    raw_logprobs: list[float]
    masked_probs: list[float]
    masked_logprobs: list[float]
    acceptance_mass: float
    log_acceptance_mass: float
    masked_entropy: float
    top1_prob: float
    top2_prob: float

    @property
    def top1_top2_margin(self) -> float:
        return max(0.0, self.top1_prob - self.top2_prob)


def logsumexp(values: Sequence[float]) -> float:
    if not values:
        return -math.inf
    m = max(values)
    if math.isinf(m) and m < 0:
        return -math.inf
    acc = sum(math.exp(v - m) for v in values)
    return m + math.log(acc)


def softmax_list(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) if x > NEG_INF * 0.5 else 0.0 for x in logits]
    s = sum(exps)
    if s <= 0.0:
        n = len(logits)
        return [1.0 / n] * n
    inv = 1.0 / s
    return [e * inv for e in exps]


def log_softmax_list(logits: Sequence[float]) -> list[float]:
    lse = logsumexp(logits)
    if math.isinf(lse):
        return [-math.inf] * len(logits)
    return [x - lse for x in logits]


def shannon_entropy(probs: Sequence[float]) -> float:
    ent = 0.0
    for p in probs:
        if p > 1e-15:
            ent -= p * math.log(p)
    return max(0.0, ent)


def total_variation_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Compute TVD(P, Q) = 0.5 * sum_x |P(x) - Q(x)|."""
    if len(p) != len(q):
        raise ValueError(f"Distribution length mismatch: {len(p)} vs {len(q)}")
    return 0.5 * sum(abs(pi - qi) for pi, qi in zip(p, q))


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    """Compute KL(P || Q) = sum_x P(x) log(P(x) / Q(x))."""
    if len(p) != len(q):
        raise ValueError(f"Distribution length mismatch: {len(p)} vs {len(q)}")
    acc = 0.0
    for pi, qi in zip(p, q):
        if pi > eps:
            acc += pi * math.log(pi / max(qi, eps))
    return max(0.0, acc)


def jensen_shannon_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def compute_masked_distribution(
    logits: Any,
    mask: VocabBitset,
    *,
    temperature: float = 1.0,
    use_numpy: bool | None = None,
) -> MaskedDistributionStats:
    """Compute exact pre-mask acceptance mass Z_t and post-mask probability distribution.

    Crucially, `acceptance_mass` Z_t = sum_{v in mask} P_raw(v) is computed at the model's
    native temperature=1.0 BEFORE masking, measuring how naturally the underlying language
    model agreed with the grammar constraint at step t.
    """
    if mask.is_empty():
        raise UnsatisfiableConstraintError("Grammar mask allows zero tokens at current decoding step")

    active_numpy = HAS_NUMPY if use_numpy is None else (use_numpy and HAS_NUMPY)

    if active_numpy:
        arr = _np.asarray(logits, dtype=_np.float64)
        if arr.ndim != 1 or arr.shape[0] != mask.vocab_size:
            raise VocabularyMismatchError(
                f"Logit shape {arr.shape} does not match vocab_size={mask.vocab_size}",
                expected_size=mask.vocab_size,
                actual_size=int(arr.shape[0]) if arr.ndim >= 1 else 0,
            )
        raw_max = float(_np.max(arr))
        raw_exp = _np.exp(arr - raw_max)
        raw_sum = float(_np.sum(raw_exp))
        raw_lse = raw_max + math.log(raw_sum)
        raw_logprobs_arr = arr - raw_lse

        np_mask = mask.to_numpy_mask()
        valid_raw_exp = _np.where(np_mask, raw_exp, 0.0)
        valid_raw_sum = float(_np.sum(valid_raw_exp))
        acceptance_mass = min(1.0, max(1e-300, valid_raw_sum / raw_sum))
        log_acc_mass = math.log(acceptance_mass)

        if temperature <= 1e-8:
            masked_vals = _np.where(np_mask, arr, -_np.inf)
            best_idx = int(_np.argmax(masked_vals))
            m_probs = [0.0] * mask.vocab_size
            m_probs[best_idx] = 1.0
            m_logprobs = [NEG_INF] * mask.vocab_size
            m_logprobs[best_idx] = 0.0
            return MaskedDistributionStats(
                raw_logprobs=raw_logprobs_arr.tolist(),
                masked_probs=m_probs,
                masked_logprobs=m_logprobs,
                acceptance_mass=acceptance_mass,
                log_acceptance_mass=log_acc_mass,
                masked_entropy=0.0,
                top1_prob=1.0,
                top2_prob=0.0,
            )

        scaled = arr / temperature
        masked_scaled = _np.where(np_mask, scaled, -_np.inf)
        m_max = float(_np.max(masked_scaled))
        m_exp = _np.where(np_mask, _np.exp(masked_scaled - m_max), 0.0)
        m_sum = float(_np.sum(m_exp))
        m_probs_arr = m_exp / m_sum
        m_lse = m_max + math.log(m_sum)
        m_logprobs_arr = _np.where(np_mask, scaled - m_lse, NEG_INF)

        nz = m_probs_arr[m_probs_arr > 1e-15]
        ent = float(-_np.sum(nz * _np.log(nz))) if nz.size > 0 else 0.0

        if mask.vocab_size >= 2:
            part = _np.partition(m_probs_arr, -2)[-2:]
            top2, top1 = float(min(part[0], part[1])), float(max(part[0], part[1]))
        else:
            top1, top2 = float(m_probs_arr[0]), 0.0

        return MaskedDistributionStats(
            raw_logprobs=raw_logprobs_arr.tolist(),
            masked_probs=m_probs_arr.tolist(),
            masked_logprobs=m_logprobs_arr.tolist(),
            acceptance_mass=acceptance_mass,
            log_acceptance_mass=log_acc_mass,
            masked_entropy=max(0.0, ent),
            top1_prob=top1,
            top2_prob=top2,
        )

    # Pure-Python exact reference path
    logit_list = [float(x) for x in logits]
    if len(logit_list) != mask.vocab_size:
        raise VocabularyMismatchError(
            f"Logit length {len(logit_list)} != vocab_size={mask.vocab_size}",
            expected_size=mask.vocab_size,
            actual_size=len(logit_list),
        )
    raw_lse = logsumexp(logit_list)
    raw_logprobs = [x - raw_lse for x in logit_list]

    valid_ids = mask.to_list()
    valid_raw_lse = logsumexp([logit_list[i] for i in valid_ids])
    log_acc = min(0.0, valid_raw_lse - raw_lse)
    acc_mass = math.exp(log_acc)

    if temperature <= 1e-8:
        best_id = max(valid_ids, key=lambda idx: (logit_list[idx], -idx))
        m_probs = [0.0] * mask.vocab_size
        m_probs[best_id] = 1.0
        m_logprobs = [NEG_INF] * mask.vocab_size
        m_logprobs[best_id] = 0.0
        return MaskedDistributionStats(
            raw_logprobs=raw_logprobs,
            masked_probs=m_probs,
            masked_logprobs=m_logprobs,
            acceptance_mass=acc_mass,
            log_acceptance_mass=log_acc,
            masked_entropy=0.0,
            top1_prob=1.0,
            top2_prob=0.0,
        )

    inv_t = 1.0 / temperature
    scaled_valid = {i: logit_list[i] * inv_t for i in valid_ids}
    m_lse = logsumexp(list(scaled_valid.values()))

    m_probs = [0.0] * mask.vocab_size
    m_logprobs = [NEG_INF] * mask.vocab_size
    top1 = 0.0
    top2 = 0.0
    for i, sv in scaled_valid.items():
        lp = sv - m_lse
        p = math.exp(lp)
        m_logprobs[i] = lp
        m_probs[i] = p
        if p >= top1:
            top2 = top1
            top1 = p
        elif p > top2:
            top2 = p

    ent = shannon_entropy([m_probs[i] for i in valid_ids])
    return MaskedDistributionStats(
        raw_logprobs=raw_logprobs,
        masked_probs=m_probs,
        masked_logprobs=m_logprobs,
        acceptance_mass=acc_mass,
        log_acceptance_mass=log_acc,
        masked_entropy=ent,
        top1_prob=top1,
        top2_prob=top2,
    )


def filter_and_renormalize_probs(
    masked_probs: Sequence[float],
    params: SamplingParams,
) -> list[float]:
    """Apply top-k, top-p (nucleus), and min-p truncation to an already-masked distribution."""
    n = len(masked_probs)
    if params.greedy or params.temperature <= 1e-8:
        best = max(range(n), key=lambda i: (masked_probs[i], -i))
        out = [0.0] * n
        out[best] = 1.0
        return out

    nonzero = [(i, p) for i, p in enumerate(masked_probs) if p > 0.0]
    if not nonzero:
        raise UnsatisfiableConstraintError("Cannot sample from an all-zero masked distribution")
    if len(nonzero) == 1:
        out = [0.0] * n
        out[nonzero[0][0]] = 1.0
        return out

    # Sort descending by probability, tie-breaking deterministically by lowest token ID
    nonzero.sort(key=lambda item: (-item[1], item[0]))
    max_p = nonzero[0][1]

    if params.min_p > 0.0:
        thresh = params.min_p * max_p
        filtered = [item for item in nonzero if item[1] >= thresh]
        nonzero = filtered if filtered else [nonzero[0]]

    if params.top_k > 0 and len(nonzero) > params.top_k:
        nonzero = nonzero[: params.top_k]

    if params.top_p < 1.0 and len(nonzero) > 1:
        cum = 0.0
        kept: list[tuple[int, float]] = []
        for idx, p in nonzero:
            kept.append((idx, p))
            cum += p
            if cum >= params.top_p:
                break
        nonzero = kept

    total = sum(p for _, p in nonzero)
    inv = 1.0 / total
    out = [0.0] * n
    for idx, p in nonzero:
        out[idx] = p * inv
    return out


def sample_categorical(probs: Sequence[float], rng: DeterministicRNG) -> int:
    """Inverse-CDF categorical draw over normalized probability vector."""
    u = rng.uniform()
    cum = 0.0
    last_nonzero = 0
    for idx, p in enumerate(probs):
        if p > 0.0:
            last_nonzero = idx
            cum += p
            if u <= cum:
                return idx
    return last_nonzero
