"""Dedicated unit tests for pilot_epoch_store SQLite WAL locking, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from pilot_tide_accum.channel_rank_merge.types import (
    MergedRankResult,
    RankGradientAccum,
    RankedBerthEntry,
)
from pilot_tide_accum.pilot_epoch_store import (
    PilotEpochRule,
    PilotEpochStore,
    VersionConflictError,
)
from pilot_tide_accum.roster_weight_step.types import FeatureWeights


def _dummy_merged(epoch: int = 1, digest: str = "abc123") -> MergedRankResult:
    accum = RankGradientAccum(
        epoch_version=epoch,
        active_count=4,
        mean_gradients=(0.1, -0.05, 0.02, 0.01),
        grad_sum_q=("0.4", "-0.2", "0.08", "0.04"),
        mean_loss=0.05,
        loss_sum_q="0.2",
        mean_score=0.6,
        score_sum_q="2.4",
    )
    entry = RankedBerthEntry(
        vessel_id="MV-01",
        berth_id="B-01",
        pilot_id="P-01",
        tide_window_id="TW-01",
        channel_sector="NORTH_CH",
        score=0.6,
        score_q="0.6",
        residual=0.1,
        residual_q="0.1",
    )
    return MergedRankResult(
        epoch_version=epoch,
        shard_ids=("s1",),
        gradient_accum=accum,
        ranked_roster=(entry,),
        canonical_digest=digest,
    )


class TestPilotEpochStore(unittest.TestCase):
    """Covers SQLite WAL mode, optimistic locking, idempotent commits, retraction, and rollback."""

    def test_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "epochs.sqlite3"
            with PilotEpochStore(db_path=db_file) as store:
                active = store.get_active_epoch()
                self.assertEqual(active.epoch_version, 1)
                mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")

    def test_publish_epoch_enforces_optimistic_lock_revision(self) -> None:
        with PilotEpochStore(":memory:") as store:
            v1 = store.get_active_epoch()
            v2_rule = PilotEpochRule(
                epoch_version=2,
                rev=0,
                watermark_epoch_s=1_760_001_000,
                max_gust_knots=28.0,
                max_tide_drift_m=0.7,
                learning_rate=0.03,
                max_grad_norm=2.0,
                closed_sectors=("OUTER_ANCHOR",),
                is_active=True,
                notes="Tighten squall guard",
            )
            created = store.publish_epoch(v2_rule, expected_active_rev=v1.rev)
            self.assertEqual(created.epoch_version, 2)
            self.assertEqual(created.rev, v1.rev + 1)

            stale_v3 = PilotEpochRule(
                epoch_version=3,
                rev=0,
                watermark_epoch_s=1_760_002_000,
                max_gust_knots=25.0,
                max_tide_drift_m=0.6,
                learning_rate=0.02,
                max_grad_norm=2.0,
                closed_sectors=(),
                is_active=True,
            )
            with self.assertRaises(VersionConflictError):
                store.publish_epoch(stale_v3, expected_active_rev=v1.rev)

    def test_idempotent_batch_commit_replay_returns_existing_record(self) -> None:
        with PilotEpochStore(":memory:") as store:
            merged = _dummy_merged(epoch=1, digest="dig-1")
            w1 = FeatureWeights(epoch_version=1, step_index=1)
            rec1, replay1 = store.record_commit("batch-001", merged, w1, isolated_count=1)
            self.assertFalse(replay1)
            self.assertEqual(rec1.status, "COMMITTED")

            w2 = FeatureWeights(epoch_version=1, step_index=99)
            rec2, replay2 = store.record_commit("batch-001", merged, w2, isolated_count=9)
            self.assertTrue(replay2)
            self.assertEqual(rec2.weights.step_index, 1)
            self.assertEqual(rec2.isolated_count, 1)

    def test_retract_commit_updates_status_and_digest(self) -> None:
        with PilotEpochStore(":memory:") as store:
            merged = _dummy_merged(epoch=1, digest="dig-initial")
            store.record_commit("batch-ret", merged, FeatureWeights(epoch_version=1, step_index=1), 0)
            retracted = store.retract_commit("batch-ret", epoch_version=1, updated_digest="dig-after")
            self.assertEqual(retracted.status, "RETRACTED")
            self.assertEqual(retracted.canonical_digest, "dig-after")

    def test_rollback_epoch_reactivates_target_and_counts_invalidated_commits(self) -> None:
        with PilotEpochStore(":memory:") as store:
            v1 = store.get_active_epoch()
            store.record_commit("b-v1", _dummy_merged(1, "d1"), FeatureWeights(1, 1), 0)
            v2 = store.publish_epoch(
                PilotEpochRule(2, 0, 1_760_005_000, 26.0, 0.7, 0.04, 2.0, (), True, "v2"),
                expected_active_rev=v1.rev,
            )
            store.record_commit("b-v2-a", _dummy_merged(2, "d2a"), FeatureWeights(2, 1), 0)
            store.record_commit("b-v2-b", _dummy_merged(2, "d2b"), FeatureWeights(2, 2), 0)

            receipt = store.rollback_epoch(target_version=1, expected_rev=v2.rev)
            self.assertEqual(receipt.previous_version, 2)
            self.assertEqual(receipt.target_version, 1)
            self.assertEqual(receipt.invalidated_commits, 2)
            self.assertEqual(store.get_active_epoch().epoch_version, 1)
            self.assertEqual(store.get_active_epoch().rev, v2.rev + 1)

    def test_rollback_with_stale_rev_or_unknown_target_fails(self) -> None:
        with PilotEpochStore(":memory:") as store:
            with self.assertRaises(VersionConflictError):
                store.rollback_epoch(target_version=1, expected_rev=999)
            with self.assertRaises(KeyError):
                store.rollback_epoch(target_version=77)

    def test_rolling_snapshots_bounded_by_max_snapshots(self) -> None:
        with PilotEpochStore(":memory:", max_snapshots=5) as store:
            for idx in range(10):
                store.record_commit(
                    f"b-{idx}",
                    _dummy_merged(1, f"dig-{idx}"),
                    FeatureWeights(1, idx + 1),
                    0,
                )
            cnt = store._conn.execute("SELECT COUNT(*) FROM roster_snapshots").fetchone()[0]
            self.assertEqual(cnt, 5)
            latest = store.latest_snapshot(epoch_version=1)
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.batch_id, "b-9")


if __name__ == "__main__":
    unittest.main()
