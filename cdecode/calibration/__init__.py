"""Mask-aware field calibration, Conformal Risk Control (CRC), and token provenance."""

from cdecode.calibration.conformal import (
    CalibrationSample,
    SplitConformalCalibrator,
    conformal_risk_control_threshold,
    normalize_field_path_pattern,
    split_conformal_quantile,
)
from cdecode.calibration.metrics import (
    AcceptanceMassDriftMonitor,
    PlattScaler,
    auroc_score,
    brier_score,
    expected_calibration_error,
    risk_coverage_curve,
)
from cdecode.calibration.provenance import (
    align_fields_and_certify,
    compute_mask_aware_nonconformity,
)

__all__ = [
    "AcceptanceMassDriftMonitor",
    "CalibrationSample",
    "PlattScaler",
    "SplitConformalCalibrator",
    "align_fields_and_certify",
    "auroc_score",
    "brier_score",
    "compute_mask_aware_nonconformity",
    "conformal_risk_control_threshold",
    "expected_calibration_error",
    "normalize_field_path_pattern",
    "risk_coverage_curve",
    "split_conformal_quantile",
]
