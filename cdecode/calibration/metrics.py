"""Calibration diagnostics, Risk-Coverage curves, IRLS Platt scaling, and KS drift detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def brier_score(confidences: Sequence[float], outcomes: Sequence[bool | int]) -> float:
    """Mean squared calibration error 1/N * sum_i (p_i - y_i)^2."""
    n = len(confidences)
    if n == 0 or n != len(outcomes):
        raise ValueError("confidences and outcomes must have equal non-zero length")
    return sum((float(c) - (1.0 if y else 0.0)) ** 2 for c, y in zip(confidences, outcomes)) / n


def expected_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[bool | int],
    *,
    num_bins: int = 10,
) -> tuple[float, float]:
    """Compute `(ECE, MCE)` across `num_bins` equal-width confidence bins in `[0, 1]`."""
    n = len(confidences)
    if n == 0 or n != len(outcomes):
        raise ValueError("confidences and outcomes must have equal non-zero length")
    if num_bins <= 0:
        raise ValueError("num_bins must be >= 1")

    bin_counts = [0] * num_bins
    bin_conf_sum = [0.0] * num_bins
    bin_acc_sum = [0.0] * num_bins

    for conf, y in zip(confidences, outcomes):
        c = min(1.0, max(0.0, float(conf)))
        b = min(num_bins - 1, int(c * num_bins))
        bin_counts[b] += 1
        bin_conf_sum[b] += c
        bin_acc_sum[b] += 1.0 if y else 0.0

    ece = 0.0
    mce = 0.0
    for b in range(num_bins):
        cnt = bin_counts[b]
        if cnt == 0:
            continue
        avg_conf = bin_conf_sum[b] / cnt
        avg_acc = bin_acc_sum[b] / cnt
        gap = abs(avg_conf - avg_acc)
        ece += (cnt / n) * gap
        if gap > mce:
            mce = gap

    return ece, mce


def auroc_score(scores: Sequence[float], labels: Sequence[bool | int]) -> float:
    """Exact Mann-Whitney U / trapezoidal AUROC with average-rank tie handling."""
    n = len(scores)
    if n == 0 or n != len(labels):
        raise ValueError("scores and labels must have equal non-zero length")

    pairs = sorted((float(s), 1 if y else 0) for s, y in zip(scores, labels))
    n_pos = sum(y for _, y in pairs)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Assign 1-based average ranks to tied groups
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) * 0.5
    return u_stat / (n_pos * n_neg)


def risk_coverage_curve(
    nonconformity_scores: Sequence[float],
    is_correct: Sequence[bool | int],
) -> tuple[list[tuple[float, float]], float]:
    """Compute `(curve_points, AURC)` where each point is `(coverage, selective_error_rate)`.

    Sorting items from lowest nonconformity (most confident) to highest nonconformity:
    at prefix k = 1..N, coverage = k / N and selective_risk = errors_in_prefix / k.
    Lower AURC indicates superior selective abstention ranking.
    """
    n = len(nonconformity_scores)
    if n == 0 or n != len(is_correct):
        raise ValueError("nonconformity_scores and is_correct must have equal non-zero length")

    ordered = sorted(zip(nonconformity_scores, is_correct), key=lambda pair: float(pair[0]))
    curve: list[tuple[float, float]] = []
    errors = 0
    aurc = 0.0
    prev_cov = 0.0
    prev_risk = 0.0

    for idx, (_, ok) in enumerate(ordered, start=1):
        if not ok:
            errors += 1
        cov = idx / n
        sel_risk = errors / idx
        curve.append((cov, sel_risk))
        if idx == 1:
            aurc += cov * sel_risk
        else:
            aurc += 0.5 * (prev_risk + sel_risk) * (cov - prev_cov)
        prev_cov = cov
        prev_risk = sel_risk

    return curve, aurc


@dataclass
class PlattScaler:
    """1D L2-regularized logistic calibrator fitted via damped Newton-Raphson (IRLS).

    Maps raw nonconformity score `s >= 0` to calibrated correctness probability
    `p_hat = sigmoid(weight * (-s) + bias)` where monotonically negative slope ensures
    higher nonconformity never yields higher calibrated confidence.
    """

    weight: float = 1.0
    bias: float = 0.8
    l2_reg: float = 1e-2

    def predict_proba(self, nonconformity_score: float) -> float:
        return _sigmoid(self.weight * (-float(nonconformity_score)) + self.bias)

    def fit(self, nonconformity_scores: Sequence[float], is_correct: Sequence[bool | int], *, max_iter: int = 40) -> PlattScaler:
        n = len(nonconformity_scores)
        if n < 4 or n != len(is_correct):
            return self

        xs = [-float(s) for s in nonconformity_scores]
        ys = [1.0 if ok else 0.0 for ok in is_correct]

        w = 1.0
        b = 0.0
        reg = self.l2_reg

        for _ in range(max_iter):
            g_w = reg * w
            g_b = 0.0
            h_ww = reg
            h_wb = 0.0
            h_bb = 1e-6

            for x, y in zip(xs, ys):
                p = _sigmoid(w * x + b)
                diff = p - y
                v = max(p * (1.0 - p), 1e-8)
                g_w += diff * x
                g_b += diff
                h_ww += v * x * x
                h_wb += v * x
                h_bb += v

            det = h_ww * h_bb - h_wb * h_wb
            if abs(det) < 1e-14:
                break
            dw = (h_bb * g_w - h_wb * g_b) / det
            db = (-h_wb * g_w + h_ww * g_b) / det
            w = max(0.05, w - dw)  # Enforce monotone ordering wrt nonconformity
            b -= db
            if abs(dw) + abs(db) < 1e-7:
                break

        self.weight = w
        self.bias = b
        return self


class AcceptanceMassDriftMonitor:
    """Two-sample Kolmogorov-Smirnov drift detector over pre-mask grammar acceptance mass Z_t."""

    def __init__(self, reference_masses: Sequence[float], *, alert_p_threshold: float = 0.01) -> None:
        self.reference_sorted = sorted(float(x) for x in reference_masses)
        self.alert_p_threshold = alert_p_threshold

    def test_window(self, window_masses: Sequence[float]) -> tuple[float, float, bool]:
        """Return `(ks_statistic_D, asymptotic_p_value, is_drift_alert)` against reference baseline."""
        n1 = len(self.reference_sorted)
        n2 = len(window_masses)
        if n1 < 5 or n2 < 5:
            return 0.0, 1.0, False

        w_sorted = sorted(float(x) for x in window_masses)
        i = 0
        j = 0
        d_max = 0.0
        while i < n1 and j < n2:
            v1 = self.reference_sorted[i]
            v2 = w_sorted[j]
            if v1 <= v2:
                i += 1
            if v2 <= v1:
                j += 1
            cdf1 = i / n1
            cdf2 = j / n2
            gap = abs(cdf1 - cdf2)
            if gap > d_max:
                d_max = gap

        n_eff = math.sqrt((n1 * n2) / (n1 + n2))
        lam = (n_eff + 0.12 + 0.11 / n_eff) * d_max
        if lam <= 1e-8:
            return d_max, 1.0, False

        # Kolmogorov distribution survival series 2 * sum_{k=1..40} (-1)^{k-1} exp(-2 k^2 lam^2)
        acc = 0.0
        for k in range(1, 40):
            term = math.exp(-2.0 * (k * k) * (lam * lam))
            acc += term if (k % 2 == 1) else -term
            if term < 1e-14:
                break
        p_val = min(1.0, max(0.0, 2.0 * acc))
        return d_max, p_val, (p_val < self.alert_p_threshold)
