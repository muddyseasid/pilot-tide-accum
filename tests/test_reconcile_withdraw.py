"""Acceptance tests for late-shard withdrawal API, rollback void marking, concurrency-safe
full recompute, restart-stable reconciliation, multi-channel inventory, and retention policy."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from pilot_tide_accum.channel_rank_merge import ChannelRankMerger
from pilot_tide_accum.channel_rank_merge.types import (
    MergedRankResult,
    RankGradientAccum,
    RankedBerthEntry,
)
from pilot_tide_accum.cli import main as cli_main
from pilot_tide_accum.http_api import PilotageRouter
from pilot_tide_accum.orchestrator import PilotTideOrchestrator
from pilot_tide_accum.pilot_epoch_store import (
    PilotEpochRule,
    PilotEpochStore,
    WithdrawalRecord,
)
from pilot_tide_accum.reconcile_audit import RosterReconciler, shard_from_commit
from pilot_tide_accum.roster_weight_step import FeatureWeights
from pilot_tide_accum.tide_order_bench import SyntheticBatchSpec


def _candidates(orch: PilotTideOrchestrator, count: int, seed: int):
    return orch.benchmarker.generate_synthetic_candidates(
        SyntheticBatchSpec(active_count=count, seed=seed)
    )


def _three_batch_orch(db_path: str = ":memory:") -> PilotTideOrchestrator:
    orch = PilotTideOrchestrator(db_path=db_path)
    orch.submit_roster_batch("B1", _candidates(orch, 12, 101), micro_batch_size=4)
    orch.submit_roster_batch("B2", _candidates(orch, 12, 202), micro_batch_size=4)
    orch.submit_roster_batch("B3", _candidates(orch, 12, 303), micro_batch_size=4)
    return orch


def _dummy_merged(epoch: int = 1, digest: str = "abc123") -> MergedRankResult:
    accum = RankGradientAccum(
        epoch_version=epoch, active_count=4,
        mean_gradients=(0.1, -0.05, 0.02, 0.01),
        grad_sum_q=("0.4", "-0.2", "0.08", "0.04"),
        mean_loss=0.05, loss_sum_q="0.2", mean_score=0.6, score_sum_q="2.4",
    )
    entry = RankedBerthEntry(
        vessel_id="MV-01", berth_id="B-01", pilot_id="P-01", tide_window_id="TW-01",
        channel_sector="NORTH_CH", score=0.6, score_q="0.6", residual=0.1, residual_q="0.1",
    )
    return MergedRankResult(epoch, ("s1",), accum, (entry,), digest)


class TestWithdrawAndExactRecompute(unittest.TestCase):
    """Clause 1 & 3: the scheduling interface can withdraw an old shard and the result equals
    a full recompute over the remaining schedules (ranking digest and weight trajectory)."""

    def test_withdraw_batch_recomputes_ranking_and_weights_like_remaining_full_batch(self) -> None:
        orch = _three_batch_orch()
        try:
            before = orch.reconcile()
            self.assertEqual(before["conclusion"], "BALANCED")
            self.assertEqual(before["ledger"]["effective_commits"], 3)

            receipt = orch.withdraw_batch("B2", reason="vessel-rescheduled", requested_by="op-li")
            self.assertEqual(receipt["conclusion"], "MATCHED")
            self.assertTrue(receipt["verification"]["all_ok"])
            self.assertEqual(receipt["batch_id"], "B2")
            self.assertEqual(receipt["removed_active_count"], receipt["commit"]["active_count"])
            self.assertGreater(receipt["remaining_active_count"], 0)

            # Independent oracle: exact quantized merge of the remaining ledger shards.
            remaining = orch.store.list_effective_commits(1)
            self.assertEqual([c.batch_id for c in remaining], ["B1", "B3"])
            oracle = ChannelRankMerger().merge_shards([shard_from_commit(c) for c in remaining])
            self.assertEqual(oracle.canonical_digest, receipt["after_digest"])

            state = orch.get_state()
            self.assertEqual(state["canonical_projection"]["canonical_digest"], receipt["after_digest"])
            report = orch.reconcile()
            self.assertEqual(report["conclusion"], "BALANCED")
            self.assertTrue(report["ledger"]["live_matches_recompute"])
            self.assertEqual(report["retracted_batch_ids"], ["B2"])
            self.assertEqual(report["summary"]["canonical_digest"], receipt["after_digest"])

            audit = orch.get_audit(limit=20)
            statuses = {c["batch_id"]: c["status"] for c in audit["commits"]}
            self.assertEqual(statuses["B2"], "RETRACTED")
            self.assertEqual(audit["ledger_summary"]["retracted_count"], 1)
        finally:
            orch.close()

    def test_withdraw_is_idempotent_and_keeps_same_conclusion(self) -> None:
        orch = _three_batch_orch()
        try:
            first = orch.withdraw_batch("B2", withdrawal_id="WDR-fixed-B2")
            second = orch.withdraw_batch("B2", withdrawal_id="WDR-fixed-B2")
            self.assertFalse(first["idempotent_replay"])
            self.assertTrue(second["idempotent_replay"])
            self.assertEqual(second["withdrawal_id"], first["withdrawal_id"])
            self.assertEqual(second["report_digest"], first["report_digest"])
            # Only one durable withdrawal row and one RETRACTED transition.
            self.assertEqual(len(orch.store.list_withdrawals()), 1)
        finally:
            orch.close()

    def test_withdraw_unknown_batch_raises_key_error(self) -> None:
        orch = PilotTideOrchestrator()
        try:
            with self.assertRaises(KeyError):
                orch.withdraw_batch("NO-SUCH-BATCH")
        finally:
            orch.close()

    def test_withdraw_rejects_blank_batch_id(self) -> None:
        orch = PilotTideOrchestrator()
        try:
            with self.assertRaises(ValueError):
                orch.withdraw_batch("   ")
        finally:
            orch.close()


class TestWithdrawHttpInterface(unittest.TestCase):
    """The duty officer reaches withdrawal through the pilotage HTTP interface and aliases."""

    def setUp(self) -> None:
        self.orch = _three_batch_orch()
        self.router = PilotageRouter(self.orch)

    def tearDown(self) -> None:
        self.orch.close()

    def test_routes_advertise_withdraw_and_reconcile(self) -> None:
        _, routes = self.router.dispatch("GET", "/routes")
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/pilotage/withdraw", paths)
        self.assertIn("/api/v1/pilotage/reconcile", paths)
        self.assertIn("/api/v1/pilotage/inventory", paths)
        self.assertIn("/api/v1/pilotage/retention", paths)

    def test_post_withdraw_endpoint_returns_matched_receipt(self) -> None:
        body = json.dumps({"batch_id": "B2", "reason": "reschedule", "requested_by": "duty"}).encode()
        status, payload = self.router.dispatch("POST", "/api/v1/pilotage/withdraw", body)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["conclusion"], "MATCHED")
        self.assertEqual(payload["status"], "RETRACTED")

        status, report = self.router.dispatch(
            "GET", "/api/v1/pilotage/reconcile?withdrawal_id=" + payload["withdrawal_id"]
        )
        self.assertEqual(status, 200)
        self.assertEqual(report["conclusion"], "MATCHED")
        self.assertEqual(report["report_digest"], payload["report_digest"])

    def test_withdraw_aliases_and_path_style_all_work(self) -> None:
        for path, batch in (
            ("/api/v1/pilotage/retract", "B1"),
            ("/api/v1/pilotage/rosters/withdraw", "B3"),
            ("/api/v1/pilotage/rosters/B1/withdraw", None),  # batch embedded in path
        ):
            if batch is not None:
                body = json.dumps({"batch_id": batch}).encode()
            else:
                body = b"{}"
            status, payload = self.router.dispatch("POST", path, body)
            self.assertEqual(status, 200, (path, payload))
            self.assertEqual(payload["conclusion"], "MATCHED")

    def test_withdraw_missing_batch_is_400_and_unknown_is_404(self) -> None:
        status, payload = self.router.dispatch(
            "POST", "/api/v1/pilotage/withdraw", json.dumps({}).encode()
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"], "invalid_request")

        status, payload = self.router.dispatch(
            "POST", "/api/v1/pilotage/withdraw", json.dumps({"batch_id": "ghost"}).encode()
        )
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"], "resource_not_found")

    def test_get_reconcile_and_inventory_and_retention(self) -> None:
        s, rec = self.router.dispatch("GET", "/api/v1/pilotage/reconcile?limit=5")
        self.assertEqual(s, 200)
        self.assertIn("voided_batches", rec)
        self.assertIn("retention", rec)
        self.assertTrue(rec["retention"]["basis"])

        s, inv = self.router.dispatch("GET", "/api/v1/pilotage/inventory")
        self.assertEqual(s, 200)
        self.assertEqual(inv["channel_count"], 4)
        self.assertGreater(inv["scanned_entries"], 0)
        self.assertTrue(inv["streaming"])

        s, inv_alias = self.router.dispatch("GET", "/api/v1/pilotage/channels/inventory")
        self.assertEqual(s, 200)
        self.assertEqual(inv_alias["scanned_entries"], inv["scanned_entries"])

        s, ret = self.router.dispatch("GET", "/api/v1/pilotage/retention")
        self.assertEqual(s, 200)
        self.assertEqual(ret["policy"]["retention_days"], 7.0)
        self.assertTrue(ret["basis"])

    def test_delete_roster_item_withdraws_and_get_on_item_is_405(self) -> None:
        status, payload = self.router.dispatch("DELETE", "/api/v1/pilotage/rosters/B1")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["conclusion"], "MATCHED")
        status, payload = self.router.dispatch("GET", "/api/v1/pilotage/rosters/B2")
        self.assertEqual(status, 405)
        self.assertEqual(payload["error"], "method_not_allowed")

    def test_python_method_and_module_aliases_resolve(self) -> None:
        from pilot_tide_accum.reconcile import RosterReconciler as RR1
        from pilot_tide_accum.reconciliation import RosterReconciler as RR2
        from pilot_tide_accum.roster_reconcile import RosterReconciler as RR3
        from pilot_tide_accum.reconcile_audit import Reconciler, LedgerReconciler

        self.assertIs(RR1, RR2)
        self.assertIs(RR2, RR3)
        self.assertIs(Reconciler, RosterReconciler)
        self.assertIs(LedgerReconciler, RosterReconciler)
        self.assertTrue(callable(self.orch.retract_batch))
        self.assertTrue(callable(self.orch.withdraw_shard))
        self.assertTrue(callable(self.orch.run_reconciliation))
        self.assertTrue(callable(self.orch.channel_inventory))
        # The aliased orchestrator method performs the same withdrawal.
        result = self.orch.retract_batch("B3")
        self.assertEqual(result["conclusion"], "MATCHED")


class TestRollbackVoidMarking(unittest.TestCase):
    """Clauses 2 & 4: rollback marks later batches VOIDED and reconciliation flags them."""

    def test_store_rollback_persists_void_status(self) -> None:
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
            self.assertEqual(receipt.invalidated_commits, 2)
            self.assertEqual(set(receipt.voided_batch_ids), {"b-v2-a", "b-v2-b"})
            for bid in ("b-v2-a", "b-v2-b"):
                rec = store.get_commit(bid, 2)
                self.assertEqual(rec.status, "VOIDED")
                self.assertTrue(rec.is_voided)
                self.assertIn("rollback", rec.void_reason)
                self.assertIsNotNone(rec.voided_at_s)
            self.assertEqual(store.get_commit("b-v1", 1).status, "COMMITTED")

    def test_orchestrator_rollback_then_reconcile_marks_voided_batches(self) -> None:
        orch = PilotTideOrchestrator()
        try:
            v1_rev = orch.store.get_active_epoch().rev
            orch.submit_roster_batch("E1-KEEP", _candidates(orch, 10, 7), micro_batch_size=4)
            orch.publish_epoch(
                epoch_version=2, watermark_epoch_s=1_760_005_000, max_gust_knots=25.0,
                expected_rev=v1_rev, notes="gale rollout",
            )
            orch.submit_roster_batch("E2-VOID-A", _candidates(orch, 10, 8), micro_batch_size=4)
            orch.submit_roster_batch("E2-VOID-B", _candidates(orch, 10, 9), micro_batch_size=4)

            rb = orch.rollback_epoch(target_version=1)
            self.assertEqual(rb["target_version"], 1)
            self.assertEqual(set(rb["voided_batch_ids"]), {"E2-VOID-A", "E2-VOID-B"})
            self.assertEqual(len(rb["voided_batches"]), 2)
            self.assertTrue(all(b["status"] == "VOIDED" and b["voided"] for b in rb["voided_batches"]))

            report = orch.reconcile()
            self.assertEqual(report["conclusion"], "BALANCED")
            self.assertEqual(report["ledger"]["voided_count"], 2)
            self.assertEqual(set(report["voided_batch_ids"]), {"E2-VOID-A", "E2-VOID-B"})
            voided = {b["batch_id"]: b for b in report["voided_batches"]}
            self.assertTrue(voided["E2-VOID-A"]["voided"])
            self.assertIn("epoch_rollback_to_1", voided["E2-VOID-A"]["void_reason"])
            # The active epoch-1 projection contains only the surviving E1 batch.
            self.assertEqual(report["summary"]["effective_batch_count"], 1)
            self.assertEqual(
                [c.batch_id for c in orch.store.list_effective_commits(1)],
                ["E1-KEEP"],
            )
            self.assertEqual(report["projection"]["shard_ids"], ["ledger:E1-KEEP"])
            audit = orch.get_audit()
            self.assertEqual(audit["ledger_summary"]["voided_count"], 2)
            self.assertIn("E2-VOID-A", audit["ledger_summary"]["voided_batch_ids"])

            # Withdrawing a VOIDED batch is a 409 state conflict through the HTTP layer.
            router = PilotageRouter(orch)
            status, payload = router.dispatch(
                "POST", "/api/v1/pilotage/withdraw",
                json.dumps({"batch_id": "E2-VOID-A", "epoch_version": 2}).encode(),
            )
            self.assertEqual(status, 409)
            self.assertEqual(payload["error"], "batch_state_conflict")
        finally:
            orch.close()

    def test_http_rollback_response_carries_void_markers(self) -> None:
        orch = PilotTideOrchestrator()
        try:
            router = PilotageRouter(orch)
            rev = orch.store.get_active_epoch().rev
            s, _ = router.dispatch(
                "POST", "/api/v1/pilotage/rollback",
                json.dumps({"target_version": 2, "expected_rev": rev}).encode(),
            )
            # Version 2 does not exist yet -> 404 (nothing to roll back to).
            self.assertEqual(s, 404)

            orch.publish_epoch(epoch_version=2, watermark_epoch_s=1_760_005_000, expected_rev=rev)
            orch.submit_roster_batch("V2-B", _candidates(orch, 8, 5), micro_batch_size=4)
            s, rb = router.dispatch(
                "POST", "/api/v1/pilotage/rollback", json.dumps({"target_version": 1}).encode()
            )
            self.assertEqual(s, 200, rb)
            self.assertEqual(rb["voided_batch_ids"], ["V2-B"])
            s, rec = router.dispatch("GET", "/api/v1/pilotage/reconcile")
            self.assertEqual(s, 200)
            self.assertEqual(rec["voided_batch_ids"], ["V2-B"])
            self.assertEqual(rec["conclusion"], "BALANCED")
        finally:
            orch.close()


class TestConcurrencyLinearization(unittest.TestCase):
    """Clause 3: concurrent withdrawal + rule publication is serializable to one of the two
    serial full-recompute orders; concurrent distinct withdrawals keep the ledger consistent."""

    PUBLISH = dict(
        epoch_version=2, watermark_epoch_s=1_760_001_000, max_gust_knots=26.0,
        max_tide_drift_m=0.7, learning_rate=0.03, max_grad_norm=2.0, notes="race-rule",
    )

    @staticmethod
    def _signature(orch: PilotTideOrchestrator):
        state = orch.get_state()
        rep1 = orch.reconcile(epoch_version=1)
        weights = rep1["projection"]["weights"]
        return (
            state["active_epoch"]["epoch_version"],
            tuple(round(state["weights"][k], 12) for k in
                  ("draft_margin", "current_velocity", "tug_readiness", "pilot_recency")),
            state["weights"]["step_index"],
            state["canonical_projection"]["canonical_digest"],
            rep1["projection"]["canonical_digest"],
            tuple(round(weights[k], 12) for k in
                  ("draft_margin", "current_velocity", "tug_readiness", "pilot_recency")),
        )

    def _serial_reference(self, withdraw_first: bool):
        orch = _three_batch_orch()
        if withdraw_first:
            orch.withdraw_batch("B2", epoch_version=1)
            orch.publish_epoch(**self.PUBLISH)
        else:
            orch.publish_epoch(**self.PUBLISH)
            orch.withdraw_batch("B2", epoch_version=1)
        sig = self._signature(orch)
        orch.close()
        return sig

    def test_race_withdraw_and_publish_matches_a_serial_order(self) -> None:
        sig_wp = self._serial_reference(True)
        sig_pw = self._serial_reference(False)
        self.assertNotEqual(sig_wp, sig_pw)

        for _ in range(8):
            orch = _three_batch_orch()
            barrier = threading.Barrier(2)
            errors: list[str] = []

            def do_withdraw() -> None:
                try:
                    barrier.wait(timeout=5)
                    orch.withdraw_batch("B2", epoch_version=1, reason="race")
                except Exception as exc:  # pragma: no cover - recorded for assertion
                    errors.append(repr(exc))

            def do_publish() -> None:
                try:
                    barrier.wait(timeout=5)
                    orch.publish_epoch(**self.PUBLISH)
                except Exception as exc:  # pragma: no cover - recorded for assertion
                    errors.append(repr(exc))

            threads = [threading.Thread(target=do_withdraw), threading.Thread(target=do_publish)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            self.assertFalse(errors, errors)
            sig = self._signature(orch)
            report = orch.reconcile()
            self.assertIn(sig, (sig_wp, sig_pw))
            self.assertEqual(report["conclusion"], "BALANCED")
            self.assertTrue(report["ledger"]["live_matches_recompute"])
            orch.close()

    def test_concurrent_distinct_withdrawals_and_readers_stay_consistent(self) -> None:
        orch = _three_batch_orch()
        try:
            orch.submit_roster_batch("B4", _candidates(orch, 8, 44), micro_batch_size=4)
            orch.submit_roster_batch("B5", _candidates(orch, 8, 55), micro_batch_size=4)
            errors: list[str] = []
            barrier = threading.Barrier(6)

            def withdrawer(batch_id: str) -> None:
                try:
                    barrier.wait(timeout=5)
                    orch.withdraw_batch(batch_id, epoch_version=1)
                except Exception as exc:  # pragma: no cover
                    errors.append(f"{batch_id}:{exc!r}")

            def reader() -> None:
                try:
                    barrier.wait(timeout=5)
                    for _ in range(4):
                        orch.get_state()
                        orch.reconcile()
                        orch.inventory_channels(epoch_version=1)
                except Exception as exc:  # pragma: no cover
                    errors.append(f"reader:{exc!r}")

            threads = [threading.Thread(target=withdrawer, args=(b,)) for b in ("B2", "B3", "B4", "B5")]
            threads += [threading.Thread(target=reader), threading.Thread(target=reader)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)
            self.assertFalse(errors, errors)

            report = orch.reconcile()
            self.assertEqual(report["conclusion"], "BALANCED")
            self.assertTrue(report["ledger"]["live_matches_recompute"])
            self.assertEqual([c.batch_id for c in orch.store.list_effective_commits(1)], ["B1"])
            self.assertEqual(set(report["retracted_batch_ids"]), {"B2", "B3", "B4", "B5"})
        finally:
            orch.close()


class TestRestartConsistency(unittest.TestCase):
    """Clause 6: the same withdrawal's reconciliation conclusion is identical after restart."""

    def test_withdrawal_conclusion_and_state_survive_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "port.sqlite3")
            orch1 = _three_batch_orch(db_path)
            receipt = orch1.withdraw_batch("B2", withdrawal_id="WDR-restart-001")
            wid_report_1 = orch1.reconcile(withdrawal_id="WDR-restart-001")
            by_batch_1 = orch1.reconcile(batch_id="B2", epoch_version=1)
            global_1 = orch1.reconcile()
            state_1 = json.dumps(orch1.get_state()["weights"], sort_keys=True)
            digest_1 = receipt["report_digest"]
            orch1.close()

            # Reopen the same SQLite file with a brand-new orchestrator (process restart equivalent).
            orch2 = PilotTideOrchestrator(db_path=db_path)
            try:
                wid_report_2 = orch2.reconcile(withdrawal_id="WDR-restart-001")
                by_batch_2 = orch2.reconcile(batch_id="B2", epoch_version=1)
                global_2 = orch2.reconcile()
                state_2 = json.dumps(orch2.get_state()["weights"], sort_keys=True)

                self.assertEqual(wid_report_2["conclusion"], "MATCHED")
                self.assertEqual(wid_report_2["report_digest"], digest_1)
                self.assertEqual(wid_report_2["report_digest"], wid_report_1["report_digest"])
                self.assertEqual(
                    wid_report_2["verification"], wid_report_1["verification"]
                )
                self.assertEqual(by_batch_2["report_digest"], by_batch_1["report_digest"])
                self.assertEqual(global_2["report_digest"], global_1["report_digest"])
                self.assertEqual(state_2, state_1)
                self.assertEqual(global_2["conclusion"], "BALANCED")
                self.assertTrue(global_2["ledger"]["live_matches_recompute"])

                # The HTTP layer over the reopened process yields the same conclusion.
                router = PilotageRouter(orch2)
                status, http_report = router.dispatch(
                    "GET", "/api/v1/pilotage/reconcile?withdrawal_id=WDR-restart-001"
                )
                self.assertEqual(status, 200)
                self.assertEqual(http_report["report_digest"], digest_1)
                self.assertEqual(http_report["conclusion"], "MATCHED")

                # The durable withdrawal row is visible through the store facade.
                record = orch2.store.get_withdrawal("WDR-restart-001")
                self.assertIsNotNone(record)
                assert record is not None
                self.assertEqual(record.batch_id, "B2")
                self.assertEqual(record.conclusion, "MATCHED")
            finally:
                orch2.close()


class TestChannelInventoryPerformance(unittest.TestCase):
    """Clause 5: multi-channel inventory is a streaming O(N) scan with bounded peak memory."""

    def test_inventory_covers_all_channels_with_bounded_memory(self) -> None:
        orch = PilotTideOrchestrator()
        try:
            for idx, seed in enumerate((61, 62, 63, 64, 65, 66)):
                orch.submit_roster_batch(f"INV-{idx}", _candidates(orch, 40, seed), micro_batch_size=10)
            report = orch.inventory_channels()
            self.assertEqual(report["channel_count"], 4)
            self.assertEqual(report["scanned_commits"], 6)
            # Every persisted active entry is counted exactly once across channels.
            expected_entries = sum(
                len(c.rank_payload["entries"])
                for c in orch.store.list_all_commits()
                if c.status == "COMMITTED" and c.rank_payload
            )
            self.assertEqual(report["scanned_entries"], expected_entries)
            self.assertGreater(report["elapsed_ms"], 0.0)
            self.assertLess(report["elapsed_ms"], 10_000.0)
            # Streaming per-row aggregation keeps Python peak working set well below a generous bound.
            self.assertLess(report["peak_memory_kb"], 65_536.0)
            sectors = {row["channel_sector"] for row in report["channels"]}
            self.assertEqual(sectors, {"NORTH_CH", "DEEP_BASIN", "EAST_FAIRWAY", "OUTER_ANCHOR"})
            for row in report["channels"]:
                self.assertGreater(row["entry_count"], 0)
                self.assertIsNotNone(row["score_max_q"])
                self.assertLessEqual(len(row["top_entries"]), 8)
        finally:
            orch.close()


class TestSnapshotRetentionPolicy(unittest.TestCase):
    """Clause 7: the system decides a retention duration and justifies every disposition in reconcile."""

    def test_default_policy_uses_seven_day_review_window_with_basis(self) -> None:
        orch = _three_batch_orch()
        try:
            plan = orch.plan_snapshot_retention()
            self.assertEqual(plan["policy"]["retention_days"], 7.0)
            self.assertEqual(plan["retention_seconds"], 7 * 86400)
            self.assertTrue(any("7" in basis for basis in plan["basis"]))
            self.assertEqual(plan["expired_count"], 0)  # freshly created snapshots
            self.assertEqual(plan["kept_count"], 3)
            self.assertEqual(len(plan["decisions"]), 3)
            self.assertTrue(all(d["reason"] for d in plan["decisions"]))

            report = orch.reconcile()
            self.assertIn("retention", report)
            self.assertTrue(report["retention"]["basis"])
            self.assertTrue(report["basis"])
        finally:
            orch.close()

    def test_aged_snapshots_expire_and_apply_deletes_them_with_reasons(self) -> None:
        orch = _three_batch_orch()
        try:
            old_now = 2_000_000_000  # far beyond the real 2026 creation timestamps
            dry = orch.plan_snapshot_retention(now_s=old_now, review_window_s=3600)
            self.assertEqual(dry["total_snapshots"], 3)
            self.assertEqual(dry["expired_count"], 3)
            self.assertEqual(dry["kept_count"], 0)
            self.assertFalse(dry["applied"])
            self.assertEqual(len(orch.store.list_snapshots()), 3)  # dry-run deletes nothing
            self.assertTrue(all(d["decision"] == "expire_after_review_window" for d in dry["decisions"]))
            self.assertTrue(all("保留时长" in d["reason"] for d in dry["decisions"]))

            applied = orch.plan_snapshot_retention(
                now_s=old_now, review_window_s=3600, apply=True
            )
            self.assertTrue(applied["applied"])
            self.assertEqual(len(applied["deleted_snapshot_ids"]), 3)
            self.assertEqual(orch.store.list_snapshots(), ())
        finally:
            orch.close()

    def test_withdrawal_review_protects_recently_withdrawn_batch_snapshot(self) -> None:
        with PilotEpochStore(":memory:", max_snapshots=64) as store:
            merger = ChannelRankMerger()
            reconciler = RosterReconciler(store, merger)
            store.record_commit(
                "OLD-B", _dummy_merged(1, "dig-old"), FeatureWeights(1, 1), 0, now_s=1_000_000
            )
            withdrawal = WithdrawalRecord(
                withdrawal_id="WDR-protect", batch_id="OLD-B", epoch_version=1,
                reason="reschedule", requested_by="op", created_at_s=1_000_100,
                before_status="COMMITTED", before_digest="dig-old", after_digest="dig-empty",
                removed_active_count=4, remaining_active_count=0, conclusion="MATCHED",
                report_digest="rpt", payload={},
            )
            store.apply_withdrawal(withdrawal, "dig-empty", now_s=1_000_100)

            # Snapshot age 200s exceeds the 150s window, but the withdrawal is only 100s old.
            plan = reconciler.plan_retention(now_s=1_000_200, review_window_s=150)
            decision = plan.decisions[0]
            self.assertEqual(decision.decision, "keep_withdrawal_review")
            self.assertEqual(plan.expired_count, 0)
            self.assertIn("OLD-B", plan.protected_withdrawal_batches)

            # Beyond the withdrawal review window the same snapshot is eligible for expiry.
            old_plan = reconciler.plan_retention(now_s=1_000_200_000, review_window_s=150)
            self.assertEqual(old_plan.decisions[0].decision, "expire_after_review_window")

    def test_reconcile_apply_retention_via_http_deletes_expired(self) -> None:
        orch = _three_batch_orch()
        try:
            router = PilotageRouter(orch)
            status, report = router.dispatch(
                "GET",
                "/api/v1/pilotage/reconcile?now_s=2000000000&retention_seconds=3600&apply_retention=true",
            )
            self.assertEqual(status, 200, report)
            self.assertEqual(report["retention"]["expired_count"], 3)
            self.assertEqual(len(report["retention"]["deleted_snapshot_ids"]), 3)
            self.assertEqual(orch.store.list_snapshots(), ())
            # Reconciliation itself stays balanced because the ledger is the source of truth.
            self.assertEqual(report["conclusion"], "BALANCED")
        finally:
            orch.close()


class TestCliNewCommands(unittest.TestCase):
    """CLI diagnostics for withdraw/reconcile/retention against a file-backed database."""

    def test_cli_demo_then_withdraw_then_reconcile_and_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "cli.sqlite3")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code_demo = cli_main(["demo", "--items", "16", "--micro-batch", "4",
                                     "--seed", "9919", "--db", db_path])
            self.assertEqual(code_demo, 0)
            demo_payload = json.loads(buf.getvalue())
            self.assertTrue(demo_payload["batch_parity_passed"])

            # Inventory while the demo batch is still an effective multi-channel roster.
            buf = io.StringIO()
            with redirect_stdout(buf):
                code_inv = cli_main(["inventory", "--db", db_path])
            self.assertEqual(code_inv, 0)
            inv_payload = json.loads(buf.getvalue())
            self.assertEqual(inv_payload["channel_count"], 4)
            self.assertGreater(inv_payload["scanned_entries"], 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                code_w = cli_main([
                    "withdraw", "--batch-id", "demo-tide-9919", "--epoch", "1",
                    "--db", db_path, "--reason", "cli-reschedule",
                ])
            self.assertEqual(code_w, 0, buf.getvalue())
            w_payload = json.loads(buf.getvalue())
            self.assertEqual(w_payload["conclusion"], "MATCHED")

            buf = io.StringIO()
            with redirect_stdout(buf):
                code_r = cli_main(["reconcile", "--db", db_path])
            self.assertEqual(code_r, 0, buf.getvalue())
            r_payload = json.loads(buf.getvalue())
            self.assertEqual(r_payload["conclusion"], "BALANCED")
            self.assertEqual(r_payload["retracted_batch_ids"], ["demo-tide-9919"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                code_ret = cli_main(["retention", "--db", db_path])
            self.assertEqual(code_ret, 0)
            ret_payload = json.loads(buf.getvalue())
            self.assertTrue(ret_payload["basis"])

            # After withdrawal the effective inventory scan is empty but the command still succeeds.
            buf = io.StringIO()
            with redirect_stdout(buf):
                code_inv2 = cli_main(["inventory", "--db", db_path])
            self.assertEqual(code_inv2, 0)
            self.assertEqual(json.loads(buf.getvalue())["scanned_entries"], 0)


if __name__ == "__main__":
    unittest.main()
