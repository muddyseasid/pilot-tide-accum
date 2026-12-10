"""Dedicated unit tests for draft_margin_norm shifted moments and masked scaling."""

from __future__ import annotations

import math
import unittest

from pilot_tide_accum.berth_tide_ingest import CandidateStatus, TideBerthCandidate
from pilot_tide_accum.draft_margin_norm import DraftMarginNormalizer, NormPolicy


def _make_cand(
    vessel_id: str,
    draft_margin_m: float,
    current_velocity_kn: float = 1.5,
    tug_readiness: float = 0.8,
    pilot_recency_score: float = 0.7,
    active_mask: bool = True,
    mask_weight: float = 1.0,
) -> TideBerthCandidate:
    return TideBerthCandidate(
        vessel_id=vessel_id,
        berth_id=f"B-{vessel_id}",
        pilot_id="P-01",
        tide_window_id="TW-01",
        channel_sector="NORTH_CH",
        event_epoch_s=1_759_999_000,
        draft_margin_m=draft_margin_m,
        current_velocity_kn=current_velocity_kn,
        tug_readiness=tug_readiness,
        pilot_recency_score=pilot_recency_score,
        rank_label=0.5,
        base_logit=0.5,
        active_mask=active_mask,
        mask_weight=mask_weight,
        status=CandidateStatus.ACTIVE if active_mask else CandidateStatus.EMPTY_BERTH,
    )


class TestDraftMarginNorm(unittest.TestCase):
    """Covers high-baseline cancellation safety, zero-variance/empty guards, and associative merging."""

    def setUp(self) -> None:
        self.norm = DraftMarginNormalizer(NormPolicy())

    def test_high_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        base = 1e9
        offsets = [0.125, 0.25, 0.375, 0.5]
        records = [_make_cand(f"V{i}", base + val) for i, val in enumerate(offsets)]
        stats = self.norm.collect_stats(records)
        expected_var = 0.01953125
        self.assertAlmostEqual(stats.draft_margin.variance, expected_var, places=12)
        self.assertAlmostEqual(stats.draft_margin.std, math.sqrt(expected_var), places=12)
        rows = self.norm.transform(records, stats)
        z_vals = [r.draft_margin_z for r in rows]
        self.assertAlmostEqual(sum(z_vals), 0.0, places=12)
        self.assertAlmostEqual(z_vals[-1], -z_vals[0], places=12)

    def test_zero_variance_feature_guarded_without_nan(self) -> None:
        records = [_make_cand(f"V{i}", 1e8 + 2.5, current_velocity_kn=1.8) for i in range(4)]
        stats = self.norm.collect_stats(records)
        self.assertTrue(stats.draft_margin.zero_variance_fallback)
        self.assertIn("draft_margin", stats.zero_variance_features)
        rows = self.norm.transform(records, stats)
        for row in rows:
            self.assertEqual(row.draft_margin_z, 0.0)
            self.assertEqual(row.current_velocity_z, 0.0)
            self.assertTrue(all(math.isfinite(x) for x in row.feature_vector()))

    def test_empty_tidal_window_returns_safe_fallback(self) -> None:
        masked_only = [
            _make_cand("PAD1", 9999.0, active_mask=False, mask_weight=0.0),
            _make_cand("PAD2", -500.0, active_mask=False, mask_weight=0.0),
        ]
        stats = self.norm.collect_stats(masked_only)
        self.assertTrue(stats.has_empty_window)
        self.assertEqual(stats.active_count, 0)
        self.assertEqual(stats.masked_count, 2)
        rows = self.norm.transform(masked_only, stats)
        self.assertTrue(all(row.feature_vector() == (0.0, 0.0, 0.0, 0.0) for row in rows))

    def test_masked_and_padding_rows_have_strictly_zero_contribution(self) -> None:
        active_rows = [
            _make_cand("V1", 10.0, 1.0, 0.6, 0.4),
            _make_cand("V2", 12.0, 2.0, 0.8, 0.6),
            _make_cand("V3", 14.0, 3.0, 1.0, 0.8),
        ]
        with_padding = active_rows + [
            _make_cand("PAD-EXTREME", 1e12, 9999.0, 999.0, -999.0, active_mask=False, mask_weight=0.0),
            _make_cand("PAD-ZERO", -1e9, -500.0, 0.0, 0.0, active_mask=True, mask_weight=0.0),
        ]
        stats_clean = self.norm.collect_stats(active_rows)
        stats_padded = self.norm.collect_stats(with_padding)
        self.assertEqual(stats_clean.draft_margin.mean, stats_padded.draft_margin.mean)
        self.assertEqual(stats_clean.draft_margin.variance, stats_padded.draft_margin.variance)
        self.assertEqual(stats_clean.current_velocity.variance, stats_padded.current_velocity.variance)
        scaled = self.norm.transform(with_padding, stats_padded)
        self.assertEqual(scaled[-1].feature_vector(), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(scaled[-2].feature_vector(), (0.0, 0.0, 0.0, 0.0))

    def test_associative_merge_matches_single_and_full_batch_stats(self) -> None:
        base = 1e8
        records = [
            _make_cand(f"V{i}", base + 0.15 * i + 0.03 * (i % 3), 0.7 + 0.25 * i, 0.5 + 0.05 * i, 0.3 + 0.07 * i)
            for i in range(9)
        ]
        full_stats = self.norm.collect_stats(records, epoch_version=3)
        single_shards = [self.norm.collect_stats([rec], epoch_version=3) for rec in records]
        merged_single = self.norm.merge_stats(single_shards)
        merged_micro = self.norm.merge_stats(
            [self.norm.collect_stats(records[i : i + 3], epoch_version=3) for i in range(0, 9, 3)]
        )
        self.assertAlmostEqual(full_stats.draft_margin.mean, merged_single.draft_margin.mean, places=12)
        self.assertAlmostEqual(full_stats.draft_margin.variance, merged_single.draft_margin.variance, places=12)
        self.assertAlmostEqual(full_stats.draft_margin.variance, merged_micro.draft_margin.variance, places=12)
        self.assertAlmostEqual(full_stats.current_velocity.variance, merged_single.current_velocity.variance, places=12)

    def test_merge_stats_rejects_mismatched_epoch_versions(self) -> None:
        s1 = self.norm.collect_stats([_make_cand("V1", 2.0)], epoch_version=1)
        s2 = self.norm.collect_stats([_make_cand("V2", 3.0)], epoch_version=2)
        with self.assertRaises(ValueError):
            self.norm.merge_stats([s1, s2])

    def test_zscore_clipping_bounds_extreme_active_outlier(self) -> None:
        tight_norm = DraftMarginNormalizer(NormPolicy(clip_zscore=2.5))
        records = [_make_cand(f"V{i}", 1.0) for i in range(12)] + [_make_cand("OUT", 500.0)]
        stats = tight_norm.collect_stats(records)
        rows = tight_norm.transform(records, stats)
        self.assertLessEqual(rows[-1].draft_margin_z, 2.5)
        self.assertGreaterEqual(rows[-1].draft_margin_z, -2.5)


if __name__ == "__main__":
    unittest.main()
