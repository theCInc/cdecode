"""Unit tests for Conformal Risk Control (CRC), Platt scaling, KS drift detection, and provenance."""

from __future__ import annotations

import math
import unittest

from cdecode.calibration import (
    AcceptanceMassDriftMonitor,
    CalibrationSample,
    PlattScaler,
    SplitConformalCalibrator,
    auroc_score,
    brier_score,
    conformal_risk_control_threshold,
    expected_calibration_error,
    risk_coverage_curve,
    split_conformal_quantile,
)
from cdecode.core import (
    CalibrationError,
    DecodeConfig,
    DeterministicRNG,
    RoutingAction,
    SamplingParams,
)
from cdecode.decoding import StandardConstrainedDecoder
from cdecode.lm import ContextualNGramLM, default_structured_tokenizer
from cdecode.schema import compile_json_schema


class TestConformalCalibrationAndProvenance(unittest.TestCase):
    def test_finite_sample_conformal_risk_control_guarantee(self) -> None:
        rng = DeterministicRNG(888)
        all_samples: list[CalibrationSample] = []
        for _ in range(400):
            nc = -math.log(max(rng.uniform(), 1e-4)) * 0.6
            p_ok = 1.0 / (1.0 + math.exp(2.5 * (nc - 0.90)))
            ok = rng.uniform() < p_ok
            all_samples.append(
                CalibrationSample(
                    nonconformity_score=nc,
                    is_correct=ok,
                    field_path="$.amount",
                    mean_acceptance_mass=math.exp(-0.5 * nc),
                )
            )

        cal_data = all_samples[:200]
        test_data = all_samples[200:]

        target_alpha = 0.12
        cal = SplitConformalCalibrator.from_samples(cal_data, target_alpha=target_alpha, mode="crc")
        self.assertTrue(cal.is_fitted)

        false_commits = 0
        auto_commits = 0
        for s in test_data:
            action, _ = cal.route_score(s.nonconformity_score, path=s.field_path)
            if action == RoutingAction.AUTO_COMMIT:
                auto_commits += 1
                if not s.is_correct:
                    false_commits += 1

        empirical_risk = false_commits / len(test_data)
        self.assertLessEqual(empirical_risk, target_alpha + 0.03)
        self.assertGreater(auto_commits, 50)

        # Quantile mode & validation errors
        q_val = split_conformal_quantile([0.1, 0.2, 0.3, 0.4, 0.5], alpha=0.2)
        self.assertGreaterEqual(q_val, 0.4)
        crc_val = conformal_risk_control_threshold([0.1, 0.2, 0.8, 0.9], [True, True, False, False], alpha=0.4)
        self.assertGreaterEqual(crc_val, 0.2)

        with self.assertRaises(CalibrationError):
            split_conformal_quantile([], 0.1)
        with self.assertRaises(CalibrationError):
            SplitConformalCalibrator(target_alpha=1.5)

    def test_platt_ece_auroc_aurc_and_ks_drift_monitor(self) -> None:
        scores = [0.05, 0.12, 0.20, 0.35, 0.65, 0.90, 1.30, 1.80]
        labels = [True, True, True, True, False, True, False, False]

        auroc = auroc_score([-s for s in scores], labels)
        self.assertGreater(auroc, 0.80)

        curve, aurc = risk_coverage_curve(scores, labels)
        self.assertEqual(len(curve), len(scores))
        self.assertLess(aurc, 0.25)

        raw_conf = [math.exp(-2.5 * s) for s in scores]
        scaler = PlattScaler().fit(scores, labels)
        cal_conf = [scaler.predict_proba(s) for s in scores]
        self.assertLessEqual(brier_score(cal_conf, labels), brier_score(raw_conf, labels) + 0.05)
        ece, mce = expected_calibration_error(cal_conf, labels, num_bins=4)
        self.assertGreaterEqual(mce, ece)

        # KS two-sample drift detector
        ref = [0.85 + 0.01 * (i % 10) for i in range(40)]
        mon = AcceptanceMassDriftMonitor(ref, alert_p_threshold=0.01)
        _, p_same, alert_same = mon.test_window([0.85 + 0.01 * ((i + 3) % 10) for i in range(25)])
        self.assertFalse(alert_same)
        self.assertGreater(p_same, 0.10)

        _, p_drift, alert_drift = mon.test_window([0.20 + 0.01 * (i % 10) for i in range(25)])
        self.assertTrue(alert_drift)
        self.assertLess(p_drift, 0.001)

    def test_end_to_end_field_provenance_separates_forced_vs_semantic_tokens(self) -> None:
        tok = default_structured_tokenizer(330)
        cs = compile_json_schema(
            {
                "type": "object",
                "properties": {
                    "fixed_currency": {"type": "string", "const": "USD"},
                    "amount": {"type": "integer", "enum": [100, 250, 500]},
                },
                "required": ["fixed_currency", "amount"],
                "additionalProperties": False,
            }
        )
        ng = ContextualNGramLM(tok.vocab_size, order=3)
        ng.fit([tok.encode('{"fixed_currency":"USD","amount":250}')] * 5)

        cal = SplitConformalCalibrator.from_samples(
            [CalibrationSample(0.1 * i, i < 12) for i in range(1, 16)],
            target_alpha=0.20,
        )
        dec = StandardConstrainedDecoder(ng, tok, cs.machine, calibrator=cal)
        res = dec.decode("", config=DecodeConfig(sampling=SamplingParams(seed=3)))

        self.assertEqual(len(res.field_provenance), 2)
        by_path = {fp.path: fp for fp in res.field_provenance}
        self.assertEqual(by_path["$.fixed_currency"].semantic_token_count, 0)
        self.assertGreaterEqual(by_path["$.amount"].semantic_token_count, 1)
        self.assertIsNotNone(res.conformal_certificate)


if __name__ == "__main__":
    unittest.main()
