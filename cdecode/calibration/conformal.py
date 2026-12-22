"""Distribution-Free Split-Conformal Prediction & Conformal Risk Control (CRC) for JSON Fields.

Implements:
  1. Finite-sample Split-Conformal quantile calibration `ceil((n + 1)(1 - alpha)) / n`.
  2. Angelopoulos et al. Conformal Risk Control (CRC) guaranteeing bounded selective false-commit
     risk `E[Loss(lambda_hat)] <= alpha` on auto-committed structured fields and records.
  3. Per-JSONPath stratified risk budgets (e.g., `$.total_amount` at `alpha=0.02`, default `0.10`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from cdecode.calibration.metrics import AcceptanceMassDriftMonitor, PlattScaler
from cdecode.core.errors import CalibrationError
from cdecode.core.types import ConformalCertificate, FieldProvenance, RoutingAction


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    """Labeled calibration observation from a historical constrained decoding trace."""

    nonconformity_score: float
    is_correct: bool
    field_path: str = "$"
    mean_acceptance_mass: float = 1.0


def split_conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Compute exact finite-sample split-conformal threshold `q_hat` at miscoverage level `alpha`.

    For `n = len(scores)` exchangeable scores, returns the `ceil((n + 1) * (1 - alpha))`-th
    smallest score (or `+inf` if `(n + 1)(1 - alpha) > n`).
    """
    if not (0.0 < alpha < 1.0):
        raise CalibrationError(f"Conformal risk level alpha must be in (0, 1), got {alpha}", alpha=alpha)
    n = len(scores)
    if n == 0:
        raise CalibrationError("Cannot compute conformal quantile on empty calibration set", sample_count=0, alpha=alpha)

    ordered = sorted(float(s) for s in scores)
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return math.inf
    if rank <= 1:
        return ordered[0]
    return ordered[rank - 1]


def conformal_risk_control_threshold(
    nonconformity_scores: Sequence[float],
    is_correct: Sequence[bool | int],
    alpha: float,
) -> float:
    """Angelopoulos et al. Conformal Risk Control (CRC) threshold `lambda_hat`.

    Consider the monotone bounded selective false-commit loss:
        L_i(lambda) = 1  if (score_i <= lambda and not is_correct_i) else 0.
    Notice `L_i(lambda)` is non-decreasing in `lambda` and bounded in `[0, 1]` with `B = 1`.
    CRC selects:
        lambda_hat = sup { lambda : (sum_{i=1}^n L_i(lambda) + 1) / (n + 1) <= alpha }.
    By CRC Theorem 1, `E[L_{n+1}(lambda_hat)] <= alpha` holds in finite samples!
    """
    if not (0.0 < alpha < 1.0):
        raise CalibrationError(f"Target risk alpha must be in (0, 1), got {alpha}", alpha=alpha)
    n = len(nonconformity_scores)
    if n == 0 or n != len(is_correct):
        raise CalibrationError(
            "nonconformity_scores and is_correct must have equal non-zero length",
            sample_count=n,
            alpha=alpha,
        )

    # Budget on allowable false commits in calibration set: (errors + 1) / (n + 1) <= alpha
    max_allowed_errors = math.floor(alpha * (n + 1) - 1.0 + 1e-12)
    if max_allowed_errors < 0:
        # Sample size n too small to certify risk alpha even with 0 errors (need (n + 1)*alpha >= 1)
        return -math.inf

    pairs = sorted(
        ((float(s), bool(ok)) for s, ok in zip(nonconformity_scores, is_correct)),
        key=lambda item: item[0],
    )

    cum_errors = 0
    best_lambda = -math.inf
    i = 0
    while i < n:
        cur_s = pairs[i][0]
        j = i
        while j < n and pairs[j][0] == cur_s:
            if not pairs[j][1]:
                cum_errors += 1
            j += 1
        if cum_errors <= max_allowed_errors:
            best_lambda = cur_s
        else:
            # Since `cum_errors` just exceeded `max_allowed_errors` at `cur_s`, any threshold
            # strictly below `cur_s` (e.g., midpoint or `nextafter`) keeps errors <= max_allowed_errors
            if i == 0:
                return cur_s - 1e-9
            return 0.5 * (best_lambda + cur_s)
        i = j

    return math.inf


def normalize_field_path_pattern(path: str) -> str:
    """Normalize concrete array indices `$.items[3].price` to `$.items[*].price`."""
    return re.sub(r"\[\d+\]", "[*]", path)


@dataclass
class SplitConformalCalibrator:
    """Field-aware Conformal Risk Controller + Platt Confidence Scaler + Drift Monitor."""

    target_alpha: float = 0.10
    mode: str = "crc"  # 'crc' (Conformal Risk Control) | 'quantile' (Split-Conformal Quantile)
    field_alphas: dict[str, float] = field(default_factory=dict)
    abstain_multiplier: float = 2.25

    _global_threshold: float = field(default=math.inf, init=False)
    _field_thresholds: dict[str, float] = field(default_factory=dict, init=False)
    _calibration_size: int = field(default=0, init=False)
    _platt: PlattScaler = field(default_factory=PlattScaler, init=False)
    _drift_monitor: AcceptanceMassDriftMonitor | None = field(default=None, init=False)
    _recent_masses: list[float] = field(default_factory=list, init=False)
    _is_fitted: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.target_alpha < 1.0):
            raise CalibrationError(f"target_alpha must be in (0, 1), got {self.target_alpha}", alpha=self.target_alpha)
        if self.mode not in ("crc", "quantile"):
            raise CalibrationError(f"Unsupported conformal mode '{self.mode}'")

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def global_threshold(self) -> float:
        return self._global_threshold

    @property
    def calibration_size(self) -> int:
        return self._calibration_size

    def _compute_thresh(self, samples: Sequence[CalibrationSample], alpha: float) -> float:
        scores = [s.nonconformity_score for s in samples]
        oks = [s.is_correct for s in samples]
        if self.mode == "crc":
            return conformal_risk_control_threshold(scores, oks, alpha)
        # Split-conformal quantile over ALL samples (or correct samples for true-class coverage)
        correct_scores = [s.nonconformity_score for s in samples if s.is_correct]
        pool = correct_scores if correct_scores else scores
        return split_conformal_quantile(pool, alpha)

    def fit(self, samples: Sequence[CalibrationSample]) -> SplitConformalCalibrator:
        if len(samples) < 3:
            raise CalibrationError(
                f"Need at least 3 calibration samples, got {len(samples)}",
                sample_count=len(samples),
                alpha=self.target_alpha,
            )

        self._calibration_size = len(samples)
        self._global_threshold = self._compute_thresh(samples, self.target_alpha)
        self._platt.fit(
            [s.nonconformity_score for s in samples],
            [s.is_correct for s in samples],
        )

        # Fit stratified per-path thresholds wherever sufficient path samples exist (>= 10)
        by_path: dict[str, list[CalibrationSample]] = {}
        for s in samples:
            norm_p = normalize_field_path_pattern(s.field_path)
            by_path.setdefault(norm_p, []).append(s)

        self._field_thresholds.clear()
        for norm_p, group in by_path.items():
            p_alpha = self.field_alphas.get(norm_p, self.target_alpha)
            min_needed = max(8, math.ceil(1.0 / p_alpha))
            if len(group) >= min_needed:
                self._field_thresholds[norm_p] = self._compute_thresh(group, p_alpha)

        masses = [s.mean_acceptance_mass for s in samples]
        if len(masses) >= 8:
            self._drift_monitor = AcceptanceMassDriftMonitor(masses)

        self._is_fitted = True
        return self

    def threshold_for_path(self, path: str) -> float:
        if not self._is_fitted:
            return math.inf
        norm_p = normalize_field_path_pattern(path)
        if norm_p in self._field_thresholds:
            return self._field_thresholds[norm_p]
        if norm_p in self.field_alphas:
            # Scale global threshold conservatively if custom alpha requested without dedicated stratum
            ratio = self.field_alphas[norm_p] / self.target_alpha
            return self._global_threshold * min(1.5, max(0.25, ratio))
        return self._global_threshold

    def calibrated_confidence(self, nonconformity_score: float) -> float:
        return self._platt.predict_proba(nonconformity_score)

    def route_score(self, nonconformity_score: float, *, path: str = "$") -> tuple[RoutingAction, float]:
        q_hat = self.threshold_for_path(path)
        if not self._is_fitted or math.isinf(q_hat) and q_hat > 0:
            return RoutingAction.AUTO_COMMIT, q_hat
        if nonconformity_score <= q_hat:
            return RoutingAction.AUTO_COMMIT, q_hat
        if q_hat > 0 and nonconformity_score > q_hat * self.abstain_multiplier:
            return RoutingAction.ABSTAIN_RETRY, q_hat
        return RoutingAction.ESCALATE_REVIEW, q_hat

    def certify_record(
        self,
        fields: Sequence[FieldProvenance],
        *,
        record_mean_acceptance_mass: float = 1.0,
    ) -> ConformalCertificate:
        if not self._is_fitted:
            raise CalibrationError("SplitConformalCalibrator must be fitted before certifying records")

        if fields:
            record_nc = max(fp.nonconformity_score for fp in fields)
            escalated = tuple(fp.path for fp in fields if fp.routing_action != RoutingAction.AUTO_COMMIT)
        else:
            record_nc = max(0.0, -math.log(max(record_mean_acceptance_mass, 1e-12)))
            escalated = ()

        rec_conf = self.calibrated_confidence(record_nc)
        if any(fp.routing_action == RoutingAction.ABSTAIN_RETRY for fp in fields):
            action = RoutingAction.ABSTAIN_RETRY
        elif escalated or record_nc > self._global_threshold:
            action = RoutingAction.ESCALATE_REVIEW
        else:
            action = RoutingAction.AUTO_COMMIT

        drift_p: float | None = None
        drift_alert = False
        if self._drift_monitor is not None:
            self._recent_masses.append(record_mean_acceptance_mass)
            if len(self._recent_masses) > 64:
                del self._recent_masses[:-64]
            if len(self._recent_masses) >= 10:
                _, drift_p, drift_alert = self._drift_monitor.test_window(self._recent_masses)

        return ConformalCertificate(
            target_alpha=self.target_alpha,
            calibration_set_size=self._calibration_size,
            threshold_q_hat=self._global_threshold,
            record_nonconformity=record_nc,
            record_confidence=rec_conf,
            action=action,
            escalated_fields=escalated,
            drift_p_value=drift_p,
            drift_alert=drift_alert,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "is_fitted": self._is_fitted,
            "mode": self.mode,
            "target_alpha": self.target_alpha,
            "calibration_size": self._calibration_size,
            "global_threshold": self._global_threshold,
            "field_thresholds": dict(self._field_thresholds),
            "platt_weight": self._platt.weight,
            "platt_bias": self._platt.bias,
        }

    @classmethod
    def from_samples(
        cls,
        samples: Sequence[CalibrationSample],
        *,
        target_alpha: float = 0.10,
        mode: str = "crc",
        field_alphas: Mapping[str, float] | None = None,
    ) -> SplitConformalCalibrator:
        cal = cls(target_alpha=target_alpha, mode=mode, field_alphas=dict(field_alphas or {}))
        return cal.fit(samples)
