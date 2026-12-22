"""Mask-Aware Token-to-Field Provenance Alignment and Nonconformity Scoring."""

from __future__ import annotations

import math
from typing import Sequence

from cdecode.calibration.conformal import SplitConformalCalibrator
from cdecode.core.types import (
    ConformalCertificate,
    DecodeStepTrace,
    FieldProvenance,
    RoutingAction,
)
from cdecode.semantics.streaming_json import StreamingJsonObserver


def compute_mask_aware_nonconformity(
    *,
    mean_semantic_logprob: float,
    min_semantic_logprob: float,
    min_acceptance_mass: float,
    mean_semantic_entropy: float,
) -> float:
    """Compute a non-negative mask-aware field nonconformity score `s >= 0`.

    Combines three orthogonal uncertainty signals exclusively over free semantic tokens:
      1. Post-mask surprise (`-0.5 * mean_logprob - 0.2 * min_logprob`): model uncertainty
         among grammar-valid alternatives (e.g., `"120"` vs `"150"`).
      2. Pre-mask coercion penalty (`-0.35 * log(min_acceptance_mass)`): detects when the
         grammar mask forced the model away from tokens it strongly preferred prior to masking!
      3. Predictive entropy (`0.20 * mean_semantic_entropy`): dispersion of valid token mass.
    """
    nll_mean = max(0.0, -mean_semantic_logprob)
    nll_min = max(0.0, -min_semantic_logprob)
    coercion = max(0.0, -math.log(max(min_acceptance_mass, 1e-12)))
    ent = max(0.0, mean_semantic_entropy)
    return 0.40 * nll_mean + 0.15 * nll_min + 0.30 * coercion + 0.15 * ent


def align_fields_and_certify(
    observer: StreamingJsonObserver,
    step_traces: Sequence[DecodeStepTrace],
    *,
    calibrator: SplitConformalCalibrator | None = None,
) -> tuple[tuple[FieldProvenance, ...], ConformalCertificate | None]:
    """Align completed scalar JSON fields against per-step traces and attach conformal decisions."""
    if not observer.completed_fields:
        return (), None

    # Pre-compute cumulative byte ranges for each trace step so multi-field tokens align accurately
    trace_byte_ranges: list[tuple[int, int, DecodeStepTrace]] = []
    b_cursor = 0
    for tr in step_traces:
        b_end = b_cursor + len(tr.token_bytes)
        trace_byte_ranges.append((b_cursor, b_end, tr))
        b_cursor = b_end

    provenances: list[FieldProvenance] = []
    # Sort scalar fields in document byte-offset appearance order
    scalar_fields = sorted(
        (cf for cf in observer.completed_fields.values() if cf.is_scalar),
        key=lambda cf: (cf.byte_span.start, cf.path),
    )

    for cf in scalar_fields:
        f_start = cf.byte_span.start
        f_end = cf.byte_span.end
        overlapping: list[DecodeStepTrace] = []
        for t_lo, t_hi, tr in trace_byte_ranges:
            if t_hi <= f_start:
                continue
            if t_lo >= f_end:
                break
            overlapping.append(tr)

        sem_traces = [tr for tr in overlapping if not tr.is_forced_structural]
        forced_cnt = len(overlapping) - len(sem_traces)

        if sem_traces:
            sem_lps = [tr.masked_token_logprob for tr in sem_traces]
            acc_masses = [tr.pre_mask_acceptance_mass for tr in sem_traces]
            sem_ents = [tr.masked_entropy for tr in sem_traces]
            mean_lp = sum(sem_lps) / len(sem_lps)
            min_lp = min(sem_lps)
            mean_acc = sum(acc_masses) / len(acc_masses)
            min_acc = min(acc_masses)
            mean_ent = sum(sem_ents) / len(sem_ents)
            nc_score = compute_mask_aware_nonconformity(
                mean_semantic_logprob=mean_lp,
                min_semantic_logprob=min_lp,
                min_acceptance_mass=min_acc,
                mean_semantic_entropy=mean_ent,
            )
        else:
            # Fully deterministic schema-forced constant field (e.g., `const: "USD"`) -> 0 semantic entropy
            mean_lp = 0.0
            min_lp = 0.0
            acc_masses = [tr.pre_mask_acceptance_mass for tr in overlapping] or [1.0]
            mean_acc = sum(acc_masses) / len(acc_masses)
            min_acc = min(acc_masses)
            mean_ent = 0.0
            nc_score = 0.15 * max(0.0, -math.log(max(min_acc, 1e-12)))

        if calibrator is not None and calibrator.is_fitted:
            conf = calibrator.calibrated_confidence(nc_score)
            action, q_thresh = calibrator.route_score(nc_score, path=cf.path)
            thresh_opt: float | None = q_thresh
        else:
            conf = math.exp(-min(nc_score, 50.0))
            action = RoutingAction.AUTO_COMMIT
            thresh_opt = None

        provenances.append(
            FieldProvenance(
                path=cf.path,
                value=cf.value,
                byte_span=cf.byte_span,
                token_span=cf.token_span,
                semantic_token_count=len(sem_traces),
                forced_token_count=forced_cnt,
                mean_semantic_logprob=mean_lp,
                min_semantic_logprob=min_lp,
                mean_acceptance_mass=mean_acc,
                min_acceptance_mass=min_acc,
                mean_semantic_entropy=mean_ent,
                nonconformity_score=nc_score,
                calibrated_confidence=conf,
                conformal_threshold=thresh_opt,
                routing_action=action,
            )
        )

    prov_tuple = tuple(provenances)
    cert: ConformalCertificate | None = None
    if calibrator is not None and calibrator.is_fitted:
        all_masses = [tr.pre_mask_acceptance_mass for tr in step_traces] or [1.0]
        rec_mean_mass = sum(all_masses) / len(all_masses)
        cert = calibrator.certify_record(prov_tuple, record_mean_acceptance_mass=rec_mean_mass)

    return prov_tuple, cert
