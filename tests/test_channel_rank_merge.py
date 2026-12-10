"""Dedicated unit tests for channel_rank_merge quantized 5-mode parity and retraction."""

from __future__ import annotations

import random
import unittest

from pilot_tide_accum.berth_tide_ingest import CandidateStatus, TideBerthCandidate
from pilot_tide_accum.channel_rank_merge import ChannelRankMerger
from pilot_tide_accum.draft_margin_norm import DraftMarginNormalizer


def _build_rows(count: int = 12):
    rng = random.Random(42)
    cands = []
    sectors = ("NORTH_CH", "DEEP_BASIN", "EAST_FAIRWAY")
    for idx in range(count):
        cands.append(
            TideBerthCandidate(
                vessel_id=f"MV-{idx:03d}",
                berth_id=f"B-{idx:02d}",
                pilot_id=f"P-{idx % 4}",
                tide_window_id=f"TW-{idx % 2}",
                channel_sector=sectors[idx % 3],
                event_epoch_s=1_759_999_000 + idx * 10,
                draft_margin_m=1e8 + round(rng.uniform(0.5, 4.0), 5),
                current_velocity_kn=round(rng.uniform(0.5, 3.0), 5),
                tug_readiness=round(rng.uniform(0.6, 1.0), 5),
                pilot_recency_score=round(rng.uniform(0.2, 0.9), 5),
                rank_label=round(rng.uniform(0.1, 0.9), 5),
                base_logit=round(rng.uniform(-3.0, 3.0), 5),
            )
        )
    norm = DraftMarginNormalizer()
    stats = norm.collect_stats(cands, epoch_version=1)
    return norm.transform(cands, stats)


class TestChannelRankMerge(unittest.TestCase):
    """Verifies 24-digit Decimal quantized shard reduction, permutation parity, and exact retraction."""

    def setUp(self) -> None:
        self.merger = ChannelRankMerger()
        self.rows = _build_rows(12)

    def test_single_micro_full_shuffled_sharded_exact_equivalence(self) -> None:
        full_shard = self.merger.summarize_shard("full", self.rows, epoch_version=1)
        full_res = self.merger.merge_shards([full_shard])

        single_shards = [
            self.merger.summarize_shard(f"s-{i}", [row], epoch_version=1)
            for i, row in enumerate(self.rows)
        ]
        single_res = self.merger.merge_shards(single_shards)

        micro_shards = [
            self.merger.summarize_shard(f"m-{i}", self.rows[i : i + 3], epoch_version=1)
            for i in range(0, len(self.rows), 3)
        ]
        micro_res = self.merger.merge_shards(micro_shards)

        shuffled = list(self.rows)
        random.Random(108).shuffle(shuffled)
        shuf_res = self.merger.merge_shards([self.merger.summarize_shard("shuf", shuffled, epoch_version=1)])

        by_sec: dict[str, list] = {}
        for row in self.rows:
            by_sec.setdefault(row.candidate.channel_sector, []).append(row)
        sec_res = self.merger.merge_shards(
            [self.merger.summarize_shard(sec, grp, epoch_version=1) for sec, grp in by_sec.items()]
        )

        for candidate_res in (single_res, micro_res, shuf_res, sec_res):
            delta = self.merger.parity_delta(full_res, candidate_res)
            self.assertEqual(delta["max_grad_delta"], 0.0)
            self.assertEqual(delta["loss_delta"], 0.0)
            self.assertTrue(delta["order_exact_match"])
            self.assertTrue(delta["digest_exact_match"])

    def test_late_shard_retraction_leaves_zero_residual_drift(self) -> None:
        shard_a = self.merger.summarize_shard("sec-a", self.rows[:4], epoch_version=1)
        shard_b = self.merger.summarize_shard("sec-b", self.rows[4:8], epoch_version=1)
        shard_c = self.merger.summarize_shard("sec-c", self.rows[8:], epoch_version=1)
        merged_all = self.merger.merge_shards([shard_a, shard_b, shard_c])

        after_retract, receipt = self.merger.retract_shard(merged_all, shard_b)
        expected = self.merger.merge_shards([shard_a, shard_c])
        delta = self.merger.parity_delta(after_retract, expected)

        self.assertEqual(receipt.retracted_shard_id, "sec-b")
        self.assertEqual(receipt.removed_entries, 4)
        self.assertEqual(receipt.remaining_active, 8)
        self.assertEqual(delta["max_grad_delta"], 0.0)
        self.assertEqual(delta["loss_delta"], 0.0)
        self.assertTrue(delta["digest_exact_match"])

    def test_masked_and_isolated_candidates_excluded_from_gradients_and_roster(self) -> None:
        extra_masked = TideBerthCandidate(
            vessel_id="MV-MASKED",
            berth_id="B-99",
            pilot_id="P-9",
            tide_window_id="TW-0",
            channel_sector="NORTH_CH",
            event_epoch_s=1_759_999_000,
            draft_margin_m=100.0,
            current_velocity_kn=5.0,
            tug_readiness=0.0,
            pilot_recency_score=0.0,
            rank_label=1.0,
            base_logit=500.0,
            active_mask=False,
            mask_weight=0.0,
            status=CandidateStatus.CLOSED_CHANNEL,
        )
        norm = DraftMarginNormalizer()
        stats = norm.collect_stats([r.candidate for r in self.rows], epoch_version=1)
        with_masked = norm.transform([r.candidate for r in self.rows] + [extra_masked], stats)

        clean_res = self.merger.merge_shards([self.merger.summarize_shard("c", self.rows)])
        masked_res = self.merger.merge_shards([self.merger.summarize_shard("m", with_masked)])
        self.assertEqual(clean_res.canonical_digest, masked_res.canonical_digest)

        iso_key = self.rows[0].candidate.canonical_key()
        iso_shard = self.merger.summarize_shard("iso", self.rows, isolated_keys=frozenset({iso_key}))
        self.assertEqual(iso_shard.active_count, len(self.rows) - 1)
        self.assertNotIn(iso_key, {e.canonical_key() for e in iso_shard.entries})

    def test_merge_shards_rejects_mixed_epochs(self) -> None:
        s1 = self.merger.summarize_shard("a", self.rows[:3], epoch_version=1)
        s2 = self.merger.summarize_shard("b", self.rows[3:6], epoch_version=2)
        with self.assertRaises(ValueError):
            self.merger.merge_shards([s1, s2])

    def test_retract_missing_shard_raises_key_error(self) -> None:
        s1 = self.merger.summarize_shard("a", self.rows[:4], epoch_version=1)
        s2 = self.merger.summarize_shard("b", self.rows[4:8], epoch_version=1)
        merged = self.merger.merge_shards([s1])
        with self.assertRaises(KeyError):
            self.merger.retract_shard(merged, s2)

    def test_empty_shard_merge_produces_zero_accumulators(self) -> None:
        empty = self.merger.merge_shards([])
        self.assertEqual(empty.gradient_accum.active_count, 0)
        self.assertEqual(empty.gradient_accum.mean_gradients, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(empty.ranked_roster, ())

    def test_deterministic_tie_break_on_equal_scores(self) -> None:
        zero_weights = (0.0, 0.0, 0.0, 0.0)
        zero_logit_cands = [
            TideBerthCandidate(
                vessel_id=vid,
                berth_id="B-01",
                pilot_id="P-01",
                tide_window_id="TW-01",
                channel_sector="NORTH_CH",
                event_epoch_s=1_759_999_000,
                draft_margin_m=2.0,
                current_velocity_kn=1.0,
                tug_readiness=0.8,
                pilot_recency_score=0.5,
                rank_label=0.5,
                base_logit=0.0,
            )
            for vid in ("MV-C", "MV-A", "MV-B")
        ]
        norm = DraftMarginNormalizer()
        rows = norm.transform(zero_logit_cands, norm.collect_stats(zero_logit_cands))
        merged = self.merger.merge_shards([self.merger.summarize_shard("tie", rows, weights=zero_weights)])
        self.assertEqual([e.vessel_id for e in merged.ranked_roster], ["MV-A", "MV-B", "MV-C"])


if __name__ == "__main__":
    unittest.main()
