"""Dedicated unit tests for berth_tide_ingest causal fencing, masking, and ordering."""

from __future__ import annotations

import math
import random
import unittest

from pilot_tide_accum.berth_tide_ingest import (
    BerthTideIngestor,
    CandidateStatus,
    IngestPolicy,
    TideBerthCandidate,
)


def _sample_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "vessel_id": "MV-HARBOR-01",
        "berth_id": "B-N01",
        "pilot_id": "PILOT-101",
        "tide_window_id": "TW-AM-01",
        "channel_sector": "NORTH_CH",
        "event_epoch_s": 1_759_999_000,
        "draft_margin_m": 2.45,
        "current_velocity_kn": 1.3,
        "tug_readiness": 0.9,
        "pilot_recency_score": 0.8,
        "rank_label": 0.85,
        "base_logit": 1.2,
    }
    base.update(overrides)
    return base


class TestBerthTideIngest(unittest.TestCase):
    """Covers causal watermark fencing, closed/empty/sentinel masks, and canonical ordering."""

    def setUp(self) -> None:
        self.ingestor = BerthTideIngestor()
        self.policy = IngestPolicy(
            epoch_version=2,
            watermark_epoch_s=1_760_000_000,
            closed_sectors=frozenset({"ICE_LOCK"}),
        )

    def test_causal_watermark_fences_future_records(self) -> None:
        rows = [
            _sample_row(vessel_id="MV-PAST", event_epoch_s=1_759_999_900),
            _sample_row(vessel_id="MV-EDGE", event_epoch_s=1_760_000_000),
            _sample_row(vessel_id="MV-FUTURE", event_epoch_s=1_760_000_001),
        ]
        batch = self.ingestor.ingest("b-wm", rows, policy=self.policy)
        self.assertEqual(batch.audit.active_count, 2)
        self.assertEqual(batch.audit.fenced_future, 1)
        self.assertTrue(self.ingestor.verify_causal_fence(batch, self.policy.watermark_epoch_s))
        active_ids = {r.vessel_id for r in batch.records if r.active_mask}
        self.assertEqual(active_ids, {"MV-PAST", "MV-EDGE"})

    def test_closed_berth_and_sector_receive_zero_mask_weight(self) -> None:
        rows = [
            _sample_row(vessel_id="MV-OPEN", berth_closed=False),
            _sample_row(vessel_id="MV-CLOSED-B", berth_closed=True),
            _sample_row(vessel_id="MV-CLOSED-SEC", channel_sector="ICE_LOCK"),
        ]
        batch = self.ingestor.ingest("b-closed", rows, policy=self.policy)
        self.assertEqual(batch.audit.active_count, 1)
        self.assertEqual(batch.audit.masked_closed, 2)
        for rec in batch.records:
            if rec.vessel_id != "MV-OPEN":
                self.assertFalse(rec.active_mask)
                self.assertEqual(rec.mask_weight, 0.0)
                self.assertEqual(rec.status, CandidateStatus.CLOSED_CHANNEL)

    def test_padding_and_empty_berth_isolated_with_zero_weight(self) -> None:
        rows = [
            _sample_row(vessel_id="MV-REAL"),
            _sample_row(vessel_id="", berth_id="", is_padding=True, draft_margin_m=999.0),
            _sample_row(vessel_id="MV-NOB", berth_id="", draft_margin_m=123.0),
        ]
        batch = self.ingestor.ingest("b-pad", rows, policy=self.policy)
        self.assertEqual(batch.audit.active_count, 1)
        self.assertEqual(batch.audit.masked_padding, 2)
        padded = [r for r in batch.records if not r.active_mask]
        self.assertTrue(all(r.mask_weight == 0.0 and r.status == CandidateStatus.EMPTY_BERTH for r in padded))

    def test_sentinel_draft_and_non_finite_values_sanitized_and_masked(self) -> None:
        rows = [
            _sample_row(vessel_id="MV-VALID"),
            _sample_row(vessel_id="MV-SENTINEL", draft_margin_m=-999.0),
            _sample_row(vessel_id="MV-NAN", current_velocity_kn=float("nan")),
        ]
        batch = self.ingestor.ingest("b-sent", rows, policy=self.policy)
        self.assertEqual(batch.audit.active_count, 1)
        self.assertEqual(batch.audit.masked_sentinel, 2)
        for rec in batch.records:
            self.assertTrue(math.isfinite(rec.draft_margin_m))
            self.assertTrue(math.isfinite(rec.current_velocity_kn))

    def test_permutation_invariant_deduplication_and_canonical_digest(self) -> None:
        rows = [
            _sample_row(vessel_id="MV-A", berth_id="B-01", pilot_id="P-01", base_logit=1.1),
            _sample_row(vessel_id="MV-A", berth_id="B-01", pilot_id="P-02", base_logit=2.5),
            _sample_row(vessel_id="MV-B", berth_id="B-02", pilot_id="P-03", channel_sector="DEEP_BASIN"),
            _sample_row(vessel_id="MV-C", berth_id="B-03", pilot_id="P-04", tide_window_id="TW-AM-02"),
        ]
        batch_a = self.ingestor.ingest("b-orig", rows, policy=self.policy)
        shuffled = list(rows)
        random.Random(77).shuffle(shuffled)
        batch_b = self.ingestor.ingest("b-shuf", shuffled, policy=self.policy)
        self.assertEqual(batch_a.audit.deduplicated, 1)
        self.assertEqual(batch_a.audit.canonical_digest, batch_b.audit.canonical_digest)
        self.assertEqual(
            [r.sort_key() for r in batch_a.records],
            [r.sort_key() for r in batch_b.records],
        )

    def test_split_by_sector_preserves_all_records_deterministically(self) -> None:
        rows = [
            _sample_row(vessel_id="MV-1", channel_sector="NORTH_CH"),
            _sample_row(vessel_id="MV-2", channel_sector="DEEP_BASIN"),
            _sample_row(vessel_id="MV-3", channel_sector="NORTH_CH"),
        ]
        batch = self.ingestor.ingest("b-split", rows, policy=self.policy)
        by_sec = self.ingestor.split_by_sector(batch)
        self.assertEqual(list(by_sec.keys()), ["DEEP_BASIN", "NORTH_CH"])
        self.assertEqual(len(by_sec["NORTH_CH"]), 2)
        self.assertEqual(len(by_sec["DEEP_BASIN"]), 1)

    def test_batch_size_limit_and_invalid_entry_rejected(self) -> None:
        tight = IngestPolicy(max_batch_size=2)
        with self.assertRaises(ValueError):
            self.ingestor.ingest(
                "b-big",
                [_sample_row(vessel_id=f"MV-{i}") for i in range(3)],
                policy=tight,
            )
        with self.assertRaises(TypeError):
            self.ingestor.ingest("b-bad", [TideBerthCandidate.from_mapping(_sample_row()), 42])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
