"""Top-level pipeline orchestrator propagating active tidal epochs across all seven modules."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from pilot_tide_accum.berth_tide_ingest import BerthTideIngestor, IngestPolicy, TideBerthCandidate
from pilot_tide_accum.channel_rank_merge import ChannelRankMerger, MergedRankResult, SectorShardSummary
from pilot_tide_accum.draft_margin_norm import DraftMarginNormalizer
from pilot_tide_accum.pilot_epoch_store import PilotEpochRule, PilotEpochStore, VersionConflictError
from pilot_tide_accum.roster_weight_step import FeatureWeights, RosterWeightStepper, WeightSchedule
from pilot_tide_accum.squall_shift_guard import DriftAlert, SquallGuardPolicy, SquallShiftGuard
from pilot_tide_accum.tide_order_bench import SyntheticBatchSpec, TideOrderBenchmarker


class PilotTideOrchestrator:
    """Coordinates ingestion, normalization, squall isolation, rank merge, weight steps, and persistence."""

    def __init__(self, db_path: str | Path = ":memory:", max_snapshots: int = 64) -> None:
        self._lock = threading.RLock()
        self._store = PilotEpochStore(db_path=db_path, max_snapshots=max_snapshots)
        self._ingestor = BerthTideIngestor()
        self._normalizer = DraftMarginNormalizer()
        self._guard = SquallShiftGuard()
        self._merger = ChannelRankMerger()
        self._benchmarker = TideOrderBenchmarker()

        active_rule = self._store.get_active_epoch()
        snap = self._store.latest_snapshot(epoch_version=active_rule.epoch_version)
        init_w = snap.weights if snap is not None else FeatureWeights(epoch_version=active_rule.epoch_version)
        self._stepper = RosterWeightStepper(initial_weights=init_w, schedule=self._schedule_from_rule(active_rule))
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
    def benchmarker(self) -> TideOrderBenchmarker:
        return self._benchmarker

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _find_existing_commit(self, batch_id: str, epoch_version: int) -> dict[str, Any] | None:
        for commit in self._store.list_commits(limit=128):
            if commit.batch_id == batch_id and commit.epoch_version == epoch_version:
                return commit.to_dict()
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
            commit_rec, was_replay = self._store.record_commit(
                clean_id, merged_rank, step_res.updated_weights, squall_rep.isolated_count
            )

            cache_key = (clean_id, rule.epoch_version)
            if len(self._merge_order) == self._merge_order.maxlen:
                self._recent_merges.pop(self._merge_order.popleft(), None)
            self._merge_order.append(cache_key)
            self._recent_merges[cache_key] = (merged_rank, {s.shard_id: s for s in shards})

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
            rule = PilotEpochRule(
                epoch_version, 0, watermark_epoch_s, max_gust_knots, max_tide_drift_m,
                learning_rate, max_grad_norm, tuple(closed_sectors), True, notes,
            )
            created = self._store.publish_epoch(rule, expected_active_rev=expected_rev)
            purged = self._stepper.switch_epoch(created.epoch_version)
            return {
                "active_epoch": created.to_dict(),
                "stale_samples_purged": purged,
                "weights": self._stepper.weights.to_dict(),
            }

    def rollback_epoch(self, target_version: int, expected_rev: int | None = None) -> dict[str, Any]:
        """Roll back active tidal rule version and isolate stale downstream accumulators."""
        with self._lock:
            receipt = self._store.rollback_epoch(target_version, expected_rev=expected_rev)
            snap = self._store.latest_snapshot(epoch_version=target_version)
            restored_w = snap.weights if snap is not None else FeatureWeights(epoch_version=target_version)
            purged = self._stepper.switch_epoch(target_version, restored_weights=restored_w)
            return {
                "previous_version": receipt.previous_version,
                "target_version": receipt.target_version,
                "new_rev": receipt.new_rev,
                "invalidated_commits": receipt.invalidated_commits,
                "stale_samples_purged": purged,
                "active_epoch": self._store.get_active_epoch().to_dict(),
                "weights": self._stepper.weights.to_dict(),
            }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            active_rule = self._store.get_active_epoch()
            snap = self._store.latest_snapshot(epoch_version=active_rule.epoch_version)
            buf = self._stepper.buffer
            return {
                "active_epoch": active_rule.to_dict(),
                "weights": self._stepper.weights.to_dict(),
                "pending_buffer": {
                    "epoch_version": buf.epoch_version, "active_count": buf.active_count,
                    "micro_batches": buf.micro_batches, "isolated_count": buf.isolated_count,
                },
                "latest_snapshot": None if snap is None else snap.to_dict(),
            }

    def get_audit(self, limit: int = 20) -> dict[str, Any]:
        with self._lock:
            epochs = [rule.to_dict() for rule in self._store.list_epochs()]
            commits = [rec.to_dict() for rec in self._store.list_commits(limit=limit)]
            alerts = [alert.to_dict() for alert in list(self._recent_alerts)[-limit:]]
            return {
                "active_epoch_version": self._store.get_active_epoch().epoch_version,
                "epoch_count": len(epochs), "epochs": epochs,
                "commits": commits, "recent_squall_alerts": alerts,
            }

    def run_fault_replay(self, seed: int = 9919) -> dict[str, Any]:
        """Execute five-mode parity, late retraction, optimistic lock, and rollback fault replay."""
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
        finally:
            sandbox.close()

        all_passed = (
            parity.passed and ret_delta["max_grad_delta"] == 0.0 and ret_delta["digest_exact_match"]
            and replay_sub["idempotent_replay"] and lock_conflict_caught and rb["target_version"] == 1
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
            },
        }
