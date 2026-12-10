"""Dedicated unit tests for squall_shift_guard extreme logit stability and gust isolation."""

from __future__ import annotations

import math
import unittest

from pilot_tide_accum.berth_tide_ingest import CandidateStatus, TideBerthCandidate
from pilot_tide_accum.draft_margin_norm.types import ScaledFeatureRow
from pilot_tide_accum.squall_shift_guard import SquallGuardPolicy, SquallShiftGuard


def _scaled_row(
    vessel_id: str,
    base_logit: float,
    gust_knots: float = 10.0,
    tide_drift_m: float = 0.1,
    draft_margin_z: float = 0.0,
    active_mask: bool = True,
    sector: str = "NORTH_CH",
) -> ScaledFeatureRow:
    cand = TideBerthCandidate(
        vessel_id=vessel_id,
        berth_id=f"B-{vessel_id}",
        pilot_id="P-01",
        tide_window_id="TW-01",
        channel_sector=sector,
        event_epoch_s=1_759_999_000,
        draft_margin_m=2.0,
        current_velocity_kn=1.0,
        tug_readiness=0.8,
        pilot_recency_score=0.7,
        rank_label=0.6,
        base_logit=base_logit,
        gust_knots=gust_knots,
        tide_drift_m=tide_drift_m,
        active_mask=active_mask,
        mask_weight=1.0 if active_mask else 0.0,
        status=CandidateStatus.ACTIVE if active_mask else CandidateStatus.EMPTY_BERTH,
    )
    return ScaledFeatureRow(
        candidate=cand,
        draft_margin_z=draft_margin_z,
        current_velocity_z=0.0,
        tug_readiness_z=0.0,
        pilot_recency_z=0.0,
        active_mask=active_mask,
        mask_weight=1.0 if active_mask else 0.0,
    )


class TestSquallShiftGuard(unittest.TestCase):
    """Covers extreme-logit overflow/underflow protection, squall isolation, and sector summaries."""

    def setUp(self) -> None:
        self.guard = SquallShiftGuard()
        self.policy = SquallGuardPolicy(epoch_version=1, max_gust_knots=32.0, max_tide_drift_m=0.85)

    def test_extreme_positive_logits_avoid_overflow_and_sum_to_one(self) -> None:
        rows = [
            _scaled_row("V1", base_logit=1200.0),
            _scaled_row("V2", base_logit=1199.0),
            _scaled_row("V3", base_logit=1198.0),
        ]
        report = self.guard.evaluate(rows, policy=self.policy)
        self.assertEqual(report.active_eligible, 3)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)
        self.assertTrue(all(math.isfinite(w.attention_weight) for w in report.weights))
        by_id = {w.vessel_id: w.attention_weight for w in report.weights}
        self.assertGreater(by_id["V1"], by_id["V2"])
        self.assertGreater(by_id["V2"], by_id["V3"])

    def test_extreme_negative_logits_avoid_underflow_nan(self) -> None:
        rows = [
            _scaled_row("V1", base_logit=-1200.0),
            _scaled_row("V2", base_logit=-1200.0),
            _scaled_row("V3", base_logit=-1202.0),
        ]
        report = self.guard.evaluate(rows, policy=self.policy)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)
        self.assertTrue(all(math.isfinite(w.attention_weight) for w in report.weights))
        by_id = {w.vessel_id: w.attention_weight for w in report.weights}
        self.assertAlmostEqual(by_id["V1"], by_id["V2"], places=12)
        self.assertGreater(by_id["V1"], by_id["V3"])

    def test_squall_gust_and_tide_drift_quarantined_with_zero_weight(self) -> None:
        rows = [
            _scaled_row("V-SAFE", base_logit=1.0, gust_knots=15.0, tide_drift_m=0.1),
            _scaled_row("V-GUST", base_logit=900.0, gust_knots=41.5, tide_drift_m=0.2),
            _scaled_row("V-DRIFT", base_logit=900.0, gust_knots=12.0, tide_drift_m=-1.25),
        ]
        report = self.guard.evaluate(rows, policy=self.policy)
        self.assertEqual(report.active_eligible, 1)
        self.assertEqual(report.isolated_count, 2)
        self.assertEqual(len(report.alerts), 2)
        by_id = {w.vessel_id: w for w in report.weights}
        self.assertAlmostEqual(by_id["V-SAFE"].attention_weight, 1.0, places=12)
        self.assertEqual(by_id["V-GUST"].attention_weight, 0.0)
        self.assertTrue(by_id["V-GUST"].isolated)
        self.assertEqual(by_id["V-DRIFT"].attention_weight, 0.0)
        self.assertIn("tide_drift", by_id["V-DRIFT"].isolation_reason)

    def test_masked_candidates_receive_zero_weight_even_with_huge_logit(self) -> None:
        rows = [
            _scaled_row("V-ACT", base_logit=-5.0, active_mask=True),
            _scaled_row("V-PAD", base_logit=9999.0, active_mask=False),
        ]
        report = self.guard.evaluate(rows, policy=self.policy)
        self.assertEqual(report.masked_count, 1)
        by_id = {w.vessel_id: w for w in report.weights}
        self.assertEqual(by_id["V-PAD"].attention_weight, 0.0)
        self.assertAlmostEqual(by_id["V-ACT"].attention_weight, 1.0, places=12)

    def test_all_isolated_window_returns_zero_sum_safely(self) -> None:
        rows = [
            _scaled_row("V1", base_logit=2.0, gust_knots=45.0),
            _scaled_row("V2", base_logit=3.0, tide_drift_m=1.5),
        ]
        report = self.guard.evaluate(rows, policy=self.policy)
        self.assertEqual(report.active_eligible, 0)
        self.assertEqual(report.weight_sum, 0.0)
        self.assertTrue(all(w.attention_weight == 0.0 for w in report.weights))

    def test_filter_eligible_rows_excludes_isolated_and_masked(self) -> None:
        rows = [
            _scaled_row("V-OK", base_logit=1.0),
            _scaled_row("V-GUST", base_logit=1.0, gust_knots=39.0),
            _scaled_row("V-MASK", base_logit=1.0, active_mask=False),
        ]
        report = self.guard.evaluate(rows, policy=self.policy)
        eligible = self.guard.filter_eligible_rows(rows, report)
        self.assertEqual([r.candidate.vessel_id for r in eligible], ["V-OK"])

    def test_summarize_sector_risk_aggregates_mass_per_sector(self) -> None:
        rows = [
            _scaled_row("V1", base_logit=2.0, sector="NORTH_CH"),
            _scaled_row("V2", base_logit=2.0, sector="DEEP_BASIN"),
            _scaled_row("V3", base_logit=2.0, gust_knots=40.0, sector="DEEP_BASIN"),
        ]
        report = self.guard.evaluate(rows, policy=self.policy)
        summary = self.guard.summarize_sector_risk(report)
        self.assertAlmostEqual(summary["NORTH_CH"]["weight_mass"], 0.5, places=12)
        self.assertAlmostEqual(summary["DEEP_BASIN"]["weight_mass"], 0.5, places=12)
        self.assertEqual(summary["DEEP_BASIN"]["isolated"], 1.0)


if __name__ == "__main__":
    unittest.main()
