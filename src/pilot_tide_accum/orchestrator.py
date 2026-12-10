"""Top-level pipeline orchestrator propagating active tidal epochs across all eight modules."""

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Any, Mapping, Sequence

from pilot_tide_accum.berth_tide_ingest import BerthTideIngestor, IngestPolicy, TideBerthCandidate
from pilot_tide_accum.channel_rank_merge import ChannelRankMerger, MergedRankResult, SectorShardSummary
from pilot_tide_accum.draft_margin_norm import DraftMarginNormalizer
from pilot_tide_accum.pilot_epoch_store import (
    PilotEpochRule,
    PilotEpochStore,
    VersionConflictError,
)
from pilot_tide_accum.reconcile_audit import (
    DEFAULT_REVIEW_WINDOW_S,
    RosterReconciler,
    build_batch_withdrawal,
    rank_payload_from_merged,
    rebuild_epoch_projection,
    verify_withdrawal_payload,
)
from pilot_tide_accum.roster_weight_step import FeatureWeights, RosterWeightStepper, WeightSchedule
from pilot_tide_accum.squall_shift_guard import DriftAlert, SquallGuardPolicy, SquallShiftGuard
from pilot_tide_accum.tide_order_bench import SyntheticBatchSpec, TideOrderBenchmarker


class PilotTideOrchestrator:
    """Coordinates ingestion, normalization, squall isolation, rank merge, weight steps, persistence,
    late-shard withdrawal, rollback void marking, reconciliation, inventory, and snapshot retention."""

    def __init__(
        self,
        db_path: str = ":memory:",
        max_snapshots: int = 64,
        snapshot_review_window_s: int = DEFAULT_REVIEW_WINDOW_S,
    ) -> None:
        self._lock = threading.RLock()
        self._store = PilotEpochStore(db_path=db_path, max_snapshots=max_snapshots)
        self._ingestor = BerthTideIngestor()
        self._normalizer = DraftMarginNormalizer()
        self._guard = SquallShiftGuard()
        self._merger = ChannelRankMerger()
        self._benchmarker = TideOrderBenchmarker()
        self._reconciler = RosterReconciler(self._store, self._merger)
        self._review_window_s = int(snapshot_review_window_s)

        active_rule = self._store.get_active_epoch()
        # Canonical serving state is always derived from the durable ledger, so a reopened process
        # reaches exactly the same ranking/weights as the process that handled the mutations.
        projection = rebuild_epoch_projection(self._store, self._merger, active_rule.epoch_version)
        self._stepper = projection.stepper
        self._active_projection = projection
        self._recent_alerts: deque[DriftAlert] = deque(maxlen=48)
        self._recent_merges: dict[tuple[str, int], tuple[MergedRankResult, dict[str, SectorShardSummary]]] = {}
        self._merge_order: deque[tuple[str, int]] = deque(maxlen=16)

    @staticmethod
    def _ingest_policy_from_rule(rule: PilotEpochRule) -> IngestPolicy:
        return IngestPolicy(rule.epoch_version, rule.watermark_epoch_s, closed_sectors=frozenset(rule.closed_sectors))

    @staticmethod
    def _squall_policy_from_rule(rule: PilotEpochRule) -> SquallGuardPolicy:
        return SquallGuardPolicy(rule.epoch_version, rule.max_gust_knots, rule.max_tide_drift_m)

    @staticmethod
    def _schedule_from_rule(rule: PilotEpochRule) -> WeightSchedule:
        return WeightSchedule(base_lr=rule.learning_rate, max_grad_norm=rule.max_grad_norm)

    @property
    def store(self) -> PilotEpochStore:
        return self._store

    @property
    def merger(self) -> ChannelRankMerger:
        return self._merger

    @property
    def reconciler(self) -> RosterReconciler:
        return self._reconciler

    @property
    def benchmarker(self) -> TideOrderBenchmarker:
        return self._benchmarker

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _refresh_canonical_projection(self) -> Any:
        """Rebuild the active epoch's ranking and weights from the ledger and install the stepper."""
        active_rule = self._store.get_active_epoch()
        projection = rebuild_epoch_projection(self._store, self._merger, active_rule.epoch_version)
        self._active_projection = projection
        self._stepper = projection.stepper
        return projection

    def _find_existing_commit(self, batch_id: str, epoch_version: int) -> dict[str, Any] | None:
        try:
            return self._store.get_commit(batch_id, epoch_version).to_dict()
        except KeyError:
            return None

    def submit_roster_batch(
        self,
        batch_id: str,
        raw_candidates: Sequence[TideBerthCandidate | Mapping[str, Any]],
        micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Run a tidal roster candidate batch through the active rule epoch idempotently."""
        if not batch_id or not batch_id.strip():
            raise ValueError("batch_id must be a non-empty string")
        clean_id = batch_id.strip()

        with self._lock:
            rule = self._store.get_active_epoch()
            existing = self._find_existing_commit(clean_id, rule.epoch_version)
            if existing is not None:
                return {
                    "batch_id": clean_id, "epoch_version": rule.epoch_version,
                    "idempotent_replay": True, "commit": existing,
                    "weights": self._stepper.weights.to_dict(),
                }

            i_pol = self._ingest_policy_from_rule(rule)
            s_pol = self._squall_policy_from_rule(rule)
            sched = self._schedule_from_rule(rule)
            raw_list = list(raw_candidates)
            if micro_batch_size is not None and micro_batch_size > 0 and len(raw_list) > micro_batch_size:
                parts = [raw_list[i : i + micro_batch_size] for i in range(0, len(raw_list), micro_batch_size)]
            else:
                parts = [raw_list]

            norm_batches = [self._ingestor.ingest(f"{clean_id}#p{i}", p, policy=i_pol) for i, p in enumerate(parts)]
            merged_stats = self._normalizer.merge_stats(
                self._normalizer.collect_stats(b.records, epoch_version=rule.epoch_version) for b in norm_batches
            )
            scaled_parts = [(b.batch_id, self._normalizer.transform(b.records, merged_stats)) for b in norm_batches]
            all_scaled = [row for _, rows in scaled_parts for row in rows]
            squall_rep = self._guard.evaluate(all_scaled, policy=s_pol)
            self._recent_alerts.extend(squall_rep.alerts)

            cur_w = self._stepper.weights.as_tuple()
            iso_keys = squall_rep.isolated_keys()
            shards = [
                self._merger.summarize_shard(pid, rows, weights=cur_w, epoch_version=rule.epoch_version, isolated_keys=iso_keys)
                for pid, rows in scaled_parts
            ]
            merged_rank = self._merger.merge_shards(shards)
            step_res = self._stepper.step_single(merged_rank.gradient_accum, squall_report=squall_rep, schedule=sched)

            rank_payload = rank_payload_from_merged(merged_rank)
            commit_rec, was_replay = self._store.record_commit(
                clean_id, merged_rank, step_res.updated_weights, squall_rep.isolated_count,
                rank_payload=rank_payload,
            )

            cache_key = (clean_id, rule.epoch_version)
            if len(self._merge_order) == self._merge_order.maxlen:
                self._recent_merges.pop(self._merge_order.popleft(), None)
            self._merge_order.append(cache_key)
            self._recent_merges[cache_key] = (merged_rank, {s.shard_id: s for s in shards})

            # Make the live serving projection the exact ledger-wide full recompute.
            self._refresh_canonical_projection()

            return {
                "batch_id": clean_id, "epoch_version": rule.epoch_version, "idempotent_replay": was_replay,
                "active_count": merged_rank.gradient_accum.active_count,
                "masked_count": sum(b.audit.masked_closed + b.audit.masked_padding + b.audit.masked_sentinel for b in norm_batches),
                "fenced_future": sum(b.audit.fenced_future for b in norm_batches),
                "isolated_count": squall_rep.isolated_count, "weight_sum": squall_rep.weight_sum,
                "canonical_digest": merged_rank.canonical_digest,
                "mean_gradients": list(merged_rank.gradient_accum.mean_gradients),
                "mean_loss": merged_rank.gradient_accum.mean_loss,
                "top_roster": [entry.to_dict() for entry in merged_rank.ranked_roster[:6]],
                "weights": step_res.updated_weights.to_dict(),
                "step_diagnostics": {
                    "effective_lr": step_res.diagnostics.effective_lr,
                    "raw_grad_norm": step_res.diagnostics.raw_grad_norm,
                    "clipped_grad_norm": step_res.diagnostics.clipped_grad_norm,
                    "was_clipped": step_res.diagnostics.was_clipped,
                },
                "commit": commit_rec.to_dict(),
            }

    def publish_epoch(
        self,
        epoch_version: int,
        watermark_epoch_s: int,
        max_gust_knots: float = 30.0,
        max_tide_drift_m: float = 0.75,
        learning_rate: float = 0.04,
        max_grad_norm: float = 2.0,
        closed_sectors: Sequence[str] = (),
        expected_rev: int | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Publish and activate a new tidal rule epoch while purging stale accumulators."""
        with self._lock:
            # Carry the current canonical weight values into the new epoch with a fresh step index,
            # exactly as the epoch-switch guard did; the seed is persisted for restart replay.
            current = self._stepper.weights
            seed = FeatureWeights(
                epoch_version=epoch_version, step_index=0,
                draft_margin=current.draft_margin, current_velocity=current.current_velocity,
                tug_readiness=current.tug_readiness, pilot_recency=current.pilot_recency,
            )
            rule = PilotEpochRule(
                epoch_version, 0, watermark_epoch_s, max_gust_knots, max_tide_drift_m,
                learning_rate, max_grad_norm, tuple(closed_sectors), True, notes,
            )
            created = self._store.publish_epoch(rule, expected_active_rev=expected_rev, seed_weights=seed)
            purged = self._stepper.switch_epoch(created.epoch_version, restored_weights=seed)
            self._refresh_canonical_projection()
            return {
                "active_epoch": created.to_dict(),
                "stale_samples_purged": purged,
                "weights": self._stepper.weights.to_dict(),
                "canonical_digest": self._active_projection.merged.canonical_digest,
            }

    def rollback_epoch(self, target_version: int, expected_rev: int | None = None) -> dict[str, Any]:
        """Roll back active tidal rule version; later committed batches are marked VOIDED."""
        with self._lock:
            receipt = self._store.rollback_epoch(target_version, expected_rev=expected_rev)
            purged = self._stepper.buffer.active_count
            self._stepper.switch_epoch(target_version)
            projection = self._refresh_canonical_projection()

            voided_batches = [
                self._store.get_commit(batch_id, epoch).to_dict()
                for batch_id, epoch in zip(receipt.voided_batch_ids, receipt.voided_batch_epochs)
            ]
            return {
                "previous_version": receipt.previous_version,
                "target_version": receipt.target_version,
                "new_rev": receipt.new_rev,
                "invalidated_commits": receipt.invalidated_commits,
                "voided_batch_ids": list(receipt.voided_batch_ids),
                "voided_batches": voided_batches,
                "invalidated_batch_ids": list(receipt.voided_batch_ids),
                "invalidated_batches": voided_batches,
                "stale_samples_purged": purged,
                "active_epoch": self._store.get_active_epoch().to_dict(),
                "weights": self._stepper.weights.to_dict(),
                "canonical_digest": projection.merged.canonical_digest,
            }

    def withdraw_batch(
        self,
        batch_id: str,
        epoch_version: int | None = None,
        reason: str = "",
        requested_by: str = "",
        withdrawal_id: str | None = None,
        now_s: int | None = None,
    ) -> dict[str, Any]:
        """Withdraw one old batch/shard from the scheduling interface after a schedule reschedule.

        The withdrawal is computed as an exact full recompute over the remaining COMMITTED batches
        of the epoch, persisted atomically with its reconciliation conclusion, and the active
        serving projection (ranking + weights) is rebuilt from the ledger under the same lock that
        serializes epoch publication.
        """
        if not batch_id or not str(batch_id).strip():
            raise ValueError("batch_id must be a non-empty string")
        clean_id = str(batch_id).strip()
        now = int(time.time() if now_s is None else now_s)

        with self._lock:
            active_rule = self._store.get_active_epoch()
            target_epoch = active_rule.epoch_version if epoch_version is None else int(epoch_version)

            existing = self._store.get_withdrawal_by_batch(clean_id, target_epoch)
            if existing is not None and (withdrawal_id is None or withdrawal_id == existing.withdrawal_id):
                checks = verify_withdrawal_payload(existing)
                return {
                    "withdrawal_id": existing.withdrawal_id,
                    "batch_id": existing.batch_id,
                    "epoch_version": existing.epoch_version,
                    "status": "RETRACTED",
                    "idempotent_replay": True,
                    "reason": existing.reason,
                    "requested_by": existing.requested_by,
                    "created_at_s": existing.created_at_s,
                    "before_digest": existing.before_digest,
                    "after_digest": existing.after_digest,
                    "removed_active_count": existing.removed_active_count,
                    "remaining_active_count": existing.remaining_active_count,
                    "conclusion": existing.conclusion,
                    "report_digest": existing.report_digest,
                    "verification": checks,
                }

            record, after_digest, before, after = build_batch_withdrawal(
                self._store, self._merger,
                batch_id=clean_id, epoch_version=target_epoch,
                reason=reason, requested_by=requested_by,
                withdrawal_id=withdrawal_id, now_s=now,
            )
            commit_rec = self._store.apply_withdrawal(record, after_digest, now)

            active_after = self._store.get_active_epoch().epoch_version
            if target_epoch == active_after:
                self._refresh_canonical_projection()
                live_weights = self._stepper.weights.to_dict()
                live_digest = self._active_projection.merged.canonical_digest
            else:
                live_weights = after.weights.to_dict()
                live_digest = after.merged.canonical_digest

            checks = verify_withdrawal_payload(record)
            return {
                "withdrawal_id": record.withdrawal_id,
                "batch_id": record.batch_id,
                "epoch_version": record.epoch_version,
                "status": commit_rec.status,
                "idempotent_replay": False,
                "reason": record.reason,
                "requested_by": record.requested_by,
                "created_at_s": record.created_at_s,
                "before_digest": record.before_digest,
                "after_digest": record.after_digest,
                "removed_active_count": record.removed_active_count,
                "remaining_active_count": record.remaining_active_count,
                "conclusion": record.conclusion,
                "report_digest": record.report_digest,
                "verification": checks,
                "canonical_digest": live_digest,
                "weights": live_weights,
                "remaining_top_roster": [
                    {**e.to_dict(), "score_q": e.score_q}
                    for e in after.merged.ranked_roster[:20]
                ],
                "commit": commit_rec.to_dict(),
            }

    def reconcile(
        self,
        withdrawal_id: str | None = None,
        batch_id: str | None = None,
        epoch_version: int | None = None,
        now_s: int | None = None,
        apply_retention: bool = False,
        retention_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Run ledger reconciliation with voided-batch markers and retention basis."""
        with self._lock:
            window = self._review_window_s if retention_seconds is None else int(retention_seconds)
            live_digest: str | None = None
            live_weights = None
            active_epoch = self._store.get_active_epoch().epoch_version
            if epoch_version is None or int(epoch_version) == active_epoch:
                projection = getattr(self, "_active_projection", None)
                if projection is not None and (epoch_version is None or int(epoch_version) == projection.epoch_version):
                    live_digest = projection.merged.canonical_digest
                    live_weights = self._stepper.weights
            report = self._reconciler.reconcile(
                withdrawal_id=withdrawal_id,
                batch_id=batch_id,
                epoch_version=epoch_version,
                now_s=now_s,
                apply_retention=apply_retention,
                retention_seconds=window,
                live_digest=live_digest,
                live_weights=live_weights,
            )
            return report.to_dict()

    def inventory_channels(self, epoch_version: int | None = None) -> dict[str, Any]:
        """Streaming multi-channel inventory with elapsed time and tracemalloc peak metrics."""
        with self._lock:
            return self._reconciler.inventory_channels(epoch_version=epoch_version).to_dict()

    def plan_snapshot_retention(
        self,
        now_s: int | None = None,
        review_window_s: int | None = None,
        apply: bool = False,
        keep_recent_count: int | None = None,
    ) -> dict[str, Any]:
        """Decide old-leaderboard retention duration and return the per-snapshot basis."""
        with self._lock:
            window = self._review_window_s if review_window_s is None else int(review_window_s)
            return self._reconciler.plan_retention(
                now_s=now_s, review_window_s=window, apply=apply,
                keep_recent_count=keep_recent_count,
            ).to_dict()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            active_rule = self._store.get_active_epoch()
            snap = self._store.latest_snapshot(epoch_version=active_rule.epoch_version)
            buf = self._stepper.buffer
            projection = getattr(self, "_active_projection", None)
            return {
                "active_epoch": active_rule.to_dict(),
                "weights": self._stepper.weights.to_dict(),
                "pending_buffer": {
                    "epoch_version": buf.epoch_version, "active_count": buf.active_count,
                    "micro_batches": buf.micro_batches, "isolated_count": buf.isolated_count,
                },
                "latest_snapshot": None if snap is None else snap.to_dict(),
                "canonical_projection": None if projection is None else {
                    "epoch_version": projection.merged.epoch_version,
                    "canonical_digest": projection.merged.canonical_digest,
                    "active_count": projection.merged.gradient_accum.active_count,
                    "grad_sum_q": list(projection.merged.gradient_accum.grad_sum_q),
                    "top_roster": [
                        {**e.to_dict(), "score_q": e.score_q}
                        for e in projection.merged.ranked_roster[:8]
                    ],
                },
            }

    def get_audit(self, limit: int = 20) -> dict[str, Any]:
        with self._lock:
            epochs = [rule.to_dict() for rule in self._store.list_epochs()]
            commits = [rec.to_dict() for rec in self._store.list_commits(limit=limit)]
            alerts = [alert.to_dict() for alert in list(self._recent_alerts)[-limit:]]
            all_commits = self._store.list_all_commits()
            status_counts: dict[str, int] = {}
            for rec in all_commits:
                status_counts[rec.status] = status_counts.get(rec.status, 0) + 1
            voided_records = [rec for rec in all_commits if rec.status == "VOIDED"]
            voided = [rec.to_dict() for rec in voided_records]
            retention = self._reconciler.plan_retention()
            return {
                "active_epoch_version": self._store.get_active_epoch().epoch_version,
                "epoch_count": len(epochs), "epochs": epochs,
                "commits": commits, "recent_squall_alerts": alerts,
                "ledger_summary": {
                    "status_counts": status_counts,
                    "voided_count": len(voided_records),
                    "invalidated_count": len(voided_records),
                    "voided_batch_ids": [rec.batch_id for rec in voided_records],
                    "invalidated_batch_ids": [rec.batch_id for rec in voided_records],
                    "retracted_count": status_counts.get("RETRACTED", 0),
                    "withdrawal_count": len(self._store.list_withdrawals(limit=10000)),
                },
                "voided_batches": voided,
                "invalidated_batches": voided,
                "retention": retention.to_dict(),
            }

    def run_fault_replay(self, seed: int = 9919) -> dict[str, Any]:
        """Execute five-mode parity, late retraction, optimistic lock, rollback, withdrawal, and replay."""
        spec = SyntheticBatchSpec(active_count=28, seed=seed)
        raw = self._benchmarker.generate_synthetic_candidates(spec)
        parity = self._benchmarker.run_five_way_parity(raw, micro_batch_size=4)

        i_pol = IngestPolicy(epoch_version=1, watermark_epoch_s=spec.watermark_epoch_s)
        norm = self._normalizer.normalize_batch(self._ingestor.ingest("retract-check", raw, policy=i_pol))
        by_sec: dict[str, list[Any]] = {}
        for row in norm.rows:
            by_sec.setdefault(row.candidate.channel_sector, []).append(row)
        shards = [self._merger.summarize_shard(sec, rows, epoch_version=1) for sec, rows in sorted(by_sec.items())]
        after_ret, receipt = self._merger.retract_shard(self._merger.merge_shards(shards), shards[0])
        ret_delta = self._merger.parity_delta(after_ret, self._merger.merge_shards(shards[1:]))

        sandbox = PilotTideOrchestrator(db_path=":memory:")
        withdrawal_report: dict[str, Any] = {}
        reconciliation_report: dict[str, Any] = {}
        inventory_report: dict[str, Any] = {}
        retention_report: dict[str, Any] = {}
        withdrawal_result: dict[str, Any] = {}
        try:
            first_sub = sandbox.submit_roster_batch("fault-b1", raw[:16])
            replay_sub = sandbox.submit_roster_batch("fault-b1", raw[:16])
            v1_rev = sandbox.store.get_active_epoch().rev
            sandbox.publish_epoch(2, spec.watermark_epoch_s + 1800, max_gust_knots=26.0, expected_rev=v1_rev)
            lock_conflict_caught = False
            try:
                sandbox.publish_epoch(3, spec.watermark_epoch_s + 3600, expected_rev=v1_rev)
            except VersionConflictError:
                lock_conflict_caught = True
            sandbox.submit_roster_batch("fault-b2", raw[16:])
            rb = sandbox.rollback_epoch(target_version=1)
            # Multi-channel inventory is taken over the remaining epoch-1 committed roster.
            inventory_report = sandbox.inventory_channels(epoch_version=1)
            withdrawal_result = sandbox.withdraw_batch(
                "fault-b1", epoch_version=1, reason="schedule-reschedule-old-shard",
                requested_by="duty-officer",
            )
            withdrawal_report = sandbox.reconcile(withdrawal_id=withdrawal_result["withdrawal_id"])
            reconciliation_report = sandbox.reconcile()
            retention_report = sandbox.plan_snapshot_retention()
        finally:
            sandbox.close()

        voided_ids = set(rb.get("voided_batch_ids", []))
        all_passed = (
            parity.passed and ret_delta["max_grad_delta"] == 0.0 and ret_delta["digest_exact_match"]
            and replay_sub["idempotent_replay"] and lock_conflict_caught and rb["target_version"] == 1
            and rb["invalidated_commits"] == 1 and "fault-b2" in voided_ids
            and withdrawal_result.get("conclusion") == "MATCHED"
            and withdrawal_report.get("conclusion") == "MATCHED"
            and reconciliation_report.get("conclusion") == "BALANCED"
            and reconciliation_report["ledger"]["voided_count"] == 1
            and reconciliation_report["ledger"]["live_matches_recompute"] is True
            and inventory_report["scanned_entries"] > 0 and inventory_report["channel_count"] >= 1
            and bool(retention_report.get("basis"))
        )
        return {
            "passed": all_passed,
            "five_way_parity": parity.to_dict(),
            "late_retraction": {
                "retracted_shard": receipt.retracted_shard_id, "removed_entries": receipt.removed_entries,
                "remaining_active": receipt.remaining_active, "max_grad_delta": ret_delta["max_grad_delta"],
                "digest_exact_match": ret_delta["digest_exact_match"],
            },
            "version_and_idempotency": {
                "initial_replay_flag": first_sub["idempotent_replay"],
                "second_replay_flag": replay_sub["idempotent_replay"],
                "optimistic_lock_enforced": lock_conflict_caught,
                "rollback_target_version": rb["target_version"],
                "rollback_invalidated_commits": rb["invalidated_commits"],
                "rollback_voided_batch_ids": rb["voided_batch_ids"],
            },
            "withdrawal_reconciliation": {
                "withdrawal_id": withdrawal_result.get("withdrawal_id"),
                "conclusion": withdrawal_result.get("conclusion"),
                "report_digest": withdrawal_result.get("report_digest"),
                "verification": withdrawal_result.get("verification"),
                "withdrawal_report_conclusion": withdrawal_report.get("conclusion"),
                "global_conclusion": reconciliation_report.get("conclusion"),
                "global_report_digest": reconciliation_report.get("report_digest"),
                "voided_batches_marked": reconciliation_report.get("voided_batch_ids"),
                "live_matches_recompute": reconciliation_report["ledger"]["live_matches_recompute"],
                "inventory": inventory_report,
                "retention_basis": retention_report.get("basis"),
                "retention": {
                    "retention_days": retention_report.get("policy", {}).get("retention_days"),
                    "expired_count": retention_report.get("expired_count"),
                    "kept_count": retention_report.get("kept_count"),
                },
            },
        }

    # Compatibility aliases for operationally common naming of the same capabilities.
    retract_batch = withdraw_batch
    withdraw_shard = withdraw_batch
    run_reconciliation = reconcile
    reconcile_ledger = reconcile
    channel_inventory = inventory_channels
    retention_report = plan_snapshot_retention
