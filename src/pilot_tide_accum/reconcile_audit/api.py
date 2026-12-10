"""Ledger reconciliation: exact remaining-schedule recompute, withdrawal verification,
bounded-memory multi-channel inventory, and age/count-aware old-leaderboard retention."""

from __future__ import annotations

import hashlib
import heapq
import json
import time
import tracemalloc
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Any, Mapping, Sequence

from pilot_tide_accum.channel_rank_merge.api import ChannelRankMerger, _roster_digest
from pilot_tide_accum.channel_rank_merge.types import (
    MergedRankResult,
    RankGradientAccum,
    RankedBerthEntry,
    SectorShardSummary,
)
from pilot_tide_accum.pilot_epoch_store.api import PilotEpochStore
from pilot_tide_accum.pilot_epoch_store.types import (
    BerthCommitRecord,
    PilotEpochRule,
    WithdrawalRecord,
)
from pilot_tide_accum.reconcile_audit.types import (
    CONCLUSION_BALANCED,
    CONCLUSION_MATCHED,
    CONCLUSION_MISMATCH,
    DECISION_EXPIRE,
    DECISION_KEEP_RECENT,
    DECISION_KEEP_WINDOW,
    DECISION_KEEP_WITHDRAWAL,
    ChannelInventoryReport,
    ChannelInventoryRow,
    ReconciliationReport,
    SnapshotRetentionDecision,
    SnapshotRetentionPlan,
)
from pilot_tide_accum.roster_weight_step.api import RosterWeightStepper
from pilot_tide_accum.roster_weight_step.types import FeatureWeights, WeightSchedule

QUANT_24 = Decimal("1E-24")
DEFAULT_REVIEW_WINDOW_S = 7 * 24 * 3600
_INVENTORY_TOP_K = 8

# Statuses that denote batches invalidated by a tidal-rule rollback. The canonical written value
# is VOIDED; the extra tokens are accepted when reading ledgers produced by other builds.
VOIDED_STATUSES: tuple[str, ...] = ("VOIDED", "INVALIDATED", "ROLLED_BACK")
RETRACTED_STATUSES: tuple[str, ...] = ("RETRACTED", "WITHDRAWN")


def is_voided_status(status: str) -> bool:
    """Classify a ledger status as rollback-voided."""
    return str(status).upper() in VOIDED_STATUSES


def is_retracted_status(status: str) -> bool:
    """Classify a ledger status as a late-schedule withdrawal."""
    return str(status).upper() in RETRACTED_STATUSES


def _q24(value: Decimal) -> Decimal:
    return value.quantize(QUANT_24, rounding=ROUND_HALF_EVEN)


def canonical_digest(payload: Mapping[str, Any]) -> str:
    """Stable SHA-256 digest over canonical JSON (timestamps must be excluded by callers)."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def entry_q_dict(entry: RankedBerthEntry) -> dict[str, Any]:
    """Serialize a ranked entry together with its 24-digit quantized score strings."""
    data = entry.to_dict()
    data["score_q"] = entry.score_q
    data["residual_q"] = entry.residual_q
    return data


def rank_payload_from_merged(merged: MergedRankResult) -> dict[str, Any]:
    """Build the durable per-batch rank payload needed for restart-safe exact recompute."""
    return {
        "loss_sum_q": merged.gradient_accum.loss_sum_q,
        "score_sum_q": merged.gradient_accum.score_sum_q,
        "entries": [entry_q_dict(e) for e in merged.ranked_roster],
    }


def entry_from_payload(raw: Mapping[str, Any]) -> RankedBerthEntry:
    """Rebuild a ranked entry from its persisted payload representation."""
    return RankedBerthEntry(
        vessel_id=str(raw["vessel_id"]),
        berth_id=str(raw["berth_id"]),
        pilot_id=str(raw.get("pilot_id", "")),
        tide_window_id=str(raw["tide_window_id"]),
        channel_sector=str(raw.get("channel_sector", "UNKNOWN")),
        score=float(raw.get("score", 0.0)),
        score_q=str(raw.get("score_q", raw.get("score", "0"))),
        residual=float(raw.get("residual", 0.0)),
        residual_q=str(raw.get("residual_q", raw.get("residual", "0"))),
    )


def shard_from_commit(commit: BerthCommitRecord) -> SectorShardSummary:
    """Reconstruct one batch shard contribution from its durable ledger record."""
    payload = commit.rank_payload or {}
    entries = tuple(entry_from_payload(e) for e in payload.get("entries", ()))
    zero = "0".join(("0",)) * 0 or "0"
    return SectorShardSummary(
        shard_id=f"ledger:{commit.batch_id}",
        epoch_version=commit.epoch_version,
        active_count=commit.active_count,
        masked_count=0,
        grad_sum_q=commit.grad_sum_q,
        loss_sum_q=str(commit.loss_sum_q or payload.get("loss_sum_q") or zero),
        score_sum_q=str(commit.score_sum_q or payload.get("score_sum_q") or zero),
        entries=entries,
    )


@dataclass(frozen=True)
class EpochProjection:
    """Canonical recomputed projection of one epoch's remaining effective batches."""

    epoch_version: int
    merged: MergedRankResult
    weights: FeatureWeights
    stepper: RosterWeightStepper
    commits: tuple[BerthCommitRecord, ...]
    seed_weights: FeatureWeights


def replay_weights(
    rule: PilotEpochRule,
    commits: Sequence[BerthCommitRecord],
    seed_weights: FeatureWeights | None = None,
) -> tuple[FeatureWeights, RosterWeightStepper]:
    """Replay the deterministic quantized weight steps of remaining commits from the epoch seed."""
    seed = seed_weights or rule.seed_weights or FeatureWeights(epoch_version=rule.epoch_version)
    if seed.epoch_version != rule.epoch_version:
        seed = FeatureWeights(
            epoch_version=rule.epoch_version, step_index=seed.step_index,
            draft_margin=seed.draft_margin, current_velocity=seed.current_velocity,
            tug_readiness=seed.tug_readiness, pilot_recency=seed.pilot_recency,
        )
    schedule = WeightSchedule(base_lr=rule.learning_rate, max_grad_norm=rule.max_grad_norm)
    stepper = RosterWeightStepper(initial_weights=seed, schedule=schedule)
    for commit in commits:
        accum = RankGradientAccum(
            epoch_version=rule.epoch_version,
            active_count=commit.active_count,
            mean_gradients=(0.0, 0.0, 0.0, 0.0),
            grad_sum_q=commit.grad_sum_q,
            mean_loss=0.0,
            loss_sum_q=str(commit.loss_sum_q or "0"),
            mean_score=0.0,
            score_sum_q=str(commit.score_sum_q or "0"),
        )
        stepper.step_single(accum)
    return stepper.weights, stepper


def rebuild_epoch_projection(
    store: PilotEpochStore,
    merger: ChannelRankMerger,
    epoch_version: int,
) -> EpochProjection:
    """Full batch recompute of ranking and weights over an epoch's remaining COMMITTED batches."""
    rule = store.get_epoch(epoch_version)
    commits = store.list_effective_commits(epoch_version)
    shards = [shard_from_commit(commit) for commit in commits]
    merged = merger.merge_shards(shards) if shards else merger.empty_result(epoch_version)
    weights, stepper = replay_weights(rule, commits)
    return EpochProjection(
        epoch_version=epoch_version, merged=merged, weights=weights, stepper=stepper,
        commits=commits, seed_weights=rule.seed_weights or FeatureWeights(epoch_version=epoch_version),
    )


def _quant_tuple(values: Sequence[str]) -> tuple[Decimal, ...]:
    return tuple(Decimal(str(v)) for v in values)


def build_batch_withdrawal(
    store: PilotEpochStore,
    merger: ChannelRankMerger,
    *,
    batch_id: str,
    epoch_version: int,
    reason: str = "",
    requested_by: str = "",
    withdrawal_id: str | None = None,
    now_s: int | None = None,
) -> tuple[WithdrawalRecord, str, EpochProjection, EpochProjection]:
    """Compute the exact before/after recompute and construct the durable withdrawal receipt.

    The after projection is a full recompute (quantized merge + weight replay) over every
    remaining COMMITTED batch of the epoch, so the returned digest is exactly what a
    from-scratch recomputation over the remaining ship schedules yields.
    """
    now = int(time.time() if now_s is None else now_s)
    target = store.get_commit(batch_id, epoch_version)
    if target.status == "VOIDED":
        from pilot_tide_accum.pilot_epoch_store.types import CommitStateConflictError

        raise CommitStateConflictError(
            f"Batch {batch_id} was voided by an epoch rollback and cannot be withdrawn"
        )
    if target.status != "COMMITTED":
        from pilot_tide_accum.pilot_epoch_store.types import CommitStateConflictError

        raise CommitStateConflictError(f"Batch {batch_id} is not in COMMITTED state ({target.status})")

    before = rebuild_epoch_projection(store, merger, epoch_version)
    remaining = tuple(c for c in before.commits if c.batch_id != batch_id)
    rule = store.get_epoch(epoch_version)
    remaining_shards = [shard_from_commit(c) for c in remaining]
    after_merged = (
        merger.merge_shards(remaining_shards) if remaining_shards else merger.empty_result(epoch_version)
    )
    after_weights, after_stepper = replay_weights(rule, remaining)
    after = EpochProjection(
        epoch_version=epoch_version, merged=after_merged, weights=after_weights,
        stepper=after_stepper, commits=remaining, seed_weights=before.seed_weights,
    )

    withdrawn_shard = shard_from_commit(target)
    bundle = {
        "before_active_count": before.merged.gradient_accum.active_count,
        "withdrawn_active_count": target.active_count,
        "after_active_count": after.merged.gradient_accum.active_count,
        "before_grad_sum_q": list(before.merged.gradient_accum.grad_sum_q),
        "withdrawn_grad_sum_q": list(withdrawn_shard.grad_sum_q),
        "after_grad_sum_q": list(after.merged.gradient_accum.grad_sum_q),
        "before_loss_sum_q": before.merged.gradient_accum.loss_sum_q,
        "withdrawn_loss_sum_q": withdrawn_shard.loss_sum_q,
        "after_loss_sum_q": after.merged.gradient_accum.loss_sum_q,
        "before_score_sum_q": before.merged.gradient_accum.score_sum_q,
        "withdrawn_score_sum_q": withdrawn_shard.score_sum_q,
        "after_score_sum_q": after.merged.gradient_accum.score_sum_q,
        "after_roster": [entry_q_dict(e) for e in after.merged.ranked_roster],
        "remaining_batch_ids": [c.batch_id for c in remaining],
    }

    wid = withdrawal_id or f"WDR-E{epoch_version}-{batch_id}"
    provisional = WithdrawalRecord(
        withdrawal_id=wid,
        batch_id=batch_id,
        epoch_version=epoch_version,
        reason=reason,
        requested_by=requested_by,
        created_at_s=now,
        before_status=target.status,
        before_digest=before.merged.canonical_digest,
        after_digest=after.merged.canonical_digest,
        removed_active_count=target.active_count,
        remaining_active_count=after.merged.gradient_accum.active_count,
        conclusion=CONCLUSION_MATCHED,
        report_digest="",
        payload=bundle,
    )
    checks = verify_withdrawal_payload(provisional)
    if not checks["all_ok"]:
        raise RuntimeError(f"Withdrawal recompute failed arithmetic verification: {checks}")
    report_digest = withdrawal_report_digest(provisional, checks)
    record = WithdrawalRecord(
        withdrawal_id=wid,
        batch_id=batch_id,
        epoch_version=epoch_version,
        reason=reason,
        requested_by=requested_by,
        created_at_s=now,
        before_status=target.status,
        before_digest=before.merged.canonical_digest,
        after_digest=after.merged.canonical_digest,
        removed_active_count=target.active_count,
        remaining_active_count=after.merged.gradient_accum.active_count,
        conclusion=CONCLUSION_MATCHED,
        report_digest=report_digest,
        payload=bundle,
    )
    return record, after.merged.canonical_digest, before, after


def _quant_tuple(values: Sequence[str]) -> tuple[Decimal, ...]:
    return tuple(Decimal(str(v)) for v in values)


def verify_withdrawal_payload(record: WithdrawalRecord) -> dict[str, Any]:
    """Independently re-check before - withdrawn == after and the stored roster digest."""
    bundle = record.payload or {}
    checks: dict[str, Any] = {}

    def _dec(value: Any) -> Decimal:
        return Decimal(str(value))

    with localcontext() as ctx:
        ctx.prec = 34
        before_grad = _quant_tuple(bundle.get("before_grad_sum_q", []))
        withdrawn_grad = _quant_tuple(bundle.get("withdrawn_grad_sum_q", []))
        after_grad = _quant_tuple(bundle.get("after_grad_sum_q", []))
        grad_balanced = len(before_grad) == 4 and len(withdrawn_grad) == 4 and len(after_grad) == 4
        if grad_balanced:
            grad_balanced = all(
                _q24(before_grad[i] - withdrawn_grad[i]) == _q24(after_grad[i]) for i in range(4)
            )
        checks["grad_sum_q_balanced"] = bool(grad_balanced)

        for field_name in ("loss_sum_q", "score_sum_q"):
            try:
                balanced = (
                    _q24(_dec(bundle[f"before_{field_name}"]) - _dec(bundle[f"withdrawn_{field_name}"]))
                    == _q24(_dec(bundle[f"after_{field_name}"]))
                )
            except (KeyError, TypeError, ArithmeticError):
                balanced = False
            checks[f"{field_name}_balanced"] = bool(balanced)

        checks["active_count_balanced"] = (
            int(bundle.get("before_active_count", -1))
            - int(bundle.get("withdrawn_active_count", 0))
            == int(bundle.get("after_active_count", -2))
            == record.remaining_active_count
        )

        roster_raw = bundle.get("after_roster", [])
        entries = [entry_from_payload(e) for e in roster_raw]
        digest_grad = tuple(str(_q24(Decimal(v))) for v in after_grad)
        digest_loss = str(_q24(_dec(bundle.get("after_loss_sum_q", "0"))))
        recomputed_digest = (
            _roster_digest(record.epoch_version, digest_grad, digest_loss, entries)
            if digest_grad else record.after_digest
        )
        checks["digest_verified"] = recomputed_digest == record.after_digest

    checks["all_ok"] = all(
        bool(v) for k, v in checks.items()
        if k.endswith("balanced") or k == "digest_verified"
    )
    return checks


def withdrawal_report_digest(record: WithdrawalRecord, checks: Mapping[str, Any]) -> str:
    """Stable conclusion digest; identical before and after process restart."""
    fingerprint = {
        "withdrawal_id": record.withdrawal_id,
        "batch_id": record.batch_id,
        "epoch_version": record.epoch_version,
        "before_digest": record.before_digest,
        "after_digest": record.after_digest,
        "removed_active_count": record.removed_active_count,
        "remaining_active_count": record.remaining_active_count,
        "checks": {k: bool(v) for k, v in checks.items()},
    }
    return canonical_digest(fingerprint)


class RosterReconciler:
    """Stateless-ish reconciliation/inventory/retention engine backed by the SQLite ledger."""

    def __init__(self, store: PilotEpochStore, merger: ChannelRankMerger | None = None) -> None:
        self._store = store
        self._merger = merger or ChannelRankMerger()

    # ------------------------------------------------------------------ projection
    def rebuild(self, epoch_version: int) -> EpochProjection:
        """Recompute the canonical ranking and weights for one epoch's remaining batches."""
        return rebuild_epoch_projection(self._store, self._merger, epoch_version)

    # ------------------------------------------------------------------ reconciliation
    def reconcile(
        self,
        withdrawal_id: str | None = None,
        batch_id: str | None = None,
        epoch_version: int | None = None,
        now_s: int | None = None,
        apply_retention: bool = False,
        retention_seconds: int | None = None,
        live_digest: str | None = None,
        live_weights: FeatureWeights | None = None,
    ) -> ReconciliationReport:
        """Produce the deterministic reconciliation document, marking voided/retracted batches."""
        now = int(time.time() if now_s is None else now_s)
        epochs = self._store.list_epochs()
        commits = self._store.list_all_commits()
        withdrawals = self._store.list_withdrawals(limit=10000)
        active_rule = self._store.get_active_epoch()

        target_epoch = active_rule.epoch_version
        if epoch_version is not None:
            target_epoch = int(epoch_version)
            self._store.get_epoch(target_epoch)

        # Focused reconciliation for one persisted withdrawal: restart-stable conclusion.
        if withdrawal_id is not None or batch_id is not None:
            record = self._find_withdrawal_record(withdrawal_id, batch_id, target_epoch)
            checks = verify_withdrawal_payload(record)
            expected_digest = withdrawal_report_digest(record, checks)
            conclusion = CONCLUSION_MATCHED if checks["all_ok"] and expected_digest == record.report_digest else CONCLUSION_MISMATCH
            matched = conclusion == CONCLUSION_MATCHED
            payload = {
                "mode": "withdrawal",
                "generated_at_s": now,
                "active_epoch_version": active_rule.epoch_version,
                "epoch_version": record.epoch_version,
                "withdrawal_id": record.withdrawal_id,
                "batch_id": record.batch_id,
                "conclusion": conclusion,
                "status": conclusion.lower(),
                "ok": matched,
                "consistent": matched,
                "balanced": matched,
                "passed": matched,
                "report_digest": record.report_digest,
                "recomputed_report_digest": expected_digest,
                "digest_matches_persisted": expected_digest == record.report_digest,
                "verification": checks,
                "withdrawal": record.to_dict(include_payload=True),
                "retention": self.plan_retention(
                    now_s=now, review_window_s=retention_seconds, apply=False
                ).to_dict(),
            }
            return ReconciliationReport(conclusion, record.report_digest, payload)

        projection = self.rebuild(target_epoch)

        by_epoch: dict[int, dict[str, int]] = {}
        for commit in commits:
            bucket = by_epoch.setdefault(commit.epoch_version, {"COMMITTED": 0, "RETRACTED": 0, "VOIDED": 0})
            bucket[commit.status] = bucket.get(commit.status, 0) + 1

        voided = [c for c in commits if is_voided_status(c.status)]
        retracted = [c for c in commits if is_retracted_status(c.status)]

        withdrawal_checks: list[dict[str, Any]] = []
        all_withdrawals_ok = True
        for record in withdrawals:
            checks = verify_withdrawal_payload(record)
            digest_ok = withdrawal_report_digest(record, checks) == record.report_digest
            ok = bool(checks["all_ok"] and digest_ok)
            all_withdrawals_ok = all_withdrawals_ok and ok
            withdrawal_checks.append(
                {
                    "withdrawal_id": record.withdrawal_id,
                    "batch_id": record.batch_id,
                    "epoch_version": record.epoch_version,
                    "conclusion": record.conclusion,
                    "verified": ok,
                    "checks": checks,
                }
            )

        live_matches = None
        if live_digest is not None:
            digest_match = live_digest == projection.merged.canonical_digest
            weights_match = live_weights is None or tuple(
                round(a, 12) for a in live_weights.as_tuple()
            ) == tuple(round(a, 12) for a in projection.weights.as_tuple())
            live_matches = bool(digest_match and weights_match)

        retention_plan = self.plan_retention(
            now_s=now, review_window_s=retention_seconds, apply=apply_retention
        )

        aggregate_grad = list(projection.merged.gradient_accum.grad_sum_q)
        fingerprint = {
            "active_epoch": active_rule.epoch_version,
            "target_epoch": target_epoch,
            "epochs": [
                {
                    "version": r.epoch_version, "rev": r.rev, "is_active": r.is_active,
                    "counts": by_epoch.get(r.epoch_version, {}),
                }
                for r in epochs
            ],
            "commits": [
                {
                    "batch_id": c.batch_id, "epoch_version": c.epoch_version, "status": c.status,
                    "active_count": c.active_count, "digest": c.canonical_digest,
                    "grad_sum_q": list(c.grad_sum_q), "created_at_s": c.created_at_s,
                }
                for c in commits
            ],
            "withdrawals": [
                {"id": w.withdrawal_id, "batch": w.batch_id, "epoch": w.epoch_version,
                 "conclusion": w.conclusion, "digest": w.report_digest}
                for w in withdrawals
            ],
            "projection": {
                "digest": projection.merged.canonical_digest,
                "active_count": projection.merged.gradient_accum.active_count,
                "grad_sum_q": aggregate_grad,
                "weights": projection.weights.to_dict(),
            },
        }
        report_digest = canonical_digest(fingerprint)

        ledger_balanced = all_withdrawals_ok and (live_matches is not False)
        conclusion = CONCLUSION_BALANCED if ledger_balanced else CONCLUSION_MISMATCH
        balanced = conclusion == CONCLUSION_BALANCED
        voided_dicts = [c.to_dict() for c in voided]
        voided_ids = [c.batch_id for c in voided]
        retracted_dicts = [c.to_dict() for c in retracted]
        retracted_ids = [c.batch_id for c in retracted]

        epoch_docs = []
        for rule in epochs:
            epoch_voided = [
                c.to_dict() for c in voided if c.epoch_version == rule.epoch_version
            ]
            epoch_docs.append(
                {
                    **rule.to_dict(),
                    "commit_counts": by_epoch.get(rule.epoch_version, {}),
                    "voided_batch_ids": [c.batch_id for c in voided if c.epoch_version == rule.epoch_version],
                    "voided_batches": epoch_voided,
                    "invalidated_batch_ids": [c.batch_id for c in voided if c.epoch_version == rule.epoch_version],
                    "invalidated_batches": epoch_voided,
                }
            )

        payload = {
            "mode": "ledger",
            "generated_at_s": now,
            "conclusion": conclusion,
            "status": conclusion.lower(),
            "ok": balanced,
            "consistent": balanced,
            "balanced": balanced,
            "passed": balanced,
            "report_digest": report_digest,
            "active_epoch_version": active_rule.epoch_version,
            "epoch_version": target_epoch,
            "ledger": {
                "epoch_count": len(epochs),
                "commit_total": len(commits),
                "effective_commits": len(projection.commits),
                "retracted_count": len(retracted),
                "voided_count": len(voided),
                "invalidated_count": len(voided),
                "withdrawal_count": len(withdrawals),
                "all_withdrawals_verified": all_withdrawals_ok,
                "live_matches_recompute": live_matches,
            },
            "summary": {
                "active_epoch_version": target_epoch,
                "effective_batch_count": len(projection.commits),
                "active_candidate_count": projection.merged.gradient_accum.active_count,
                "channel_count": len({e.channel_sector for e in projection.merged.ranked_roster}),
                "effective_grad_sum_q": aggregate_grad,
                "effective_loss_sum_q": projection.merged.gradient_accum.loss_sum_q,
                "effective_score_sum_q": projection.merged.gradient_accum.score_sum_q,
                "canonical_digest": projection.merged.canonical_digest,
            },
            "epochs": epoch_docs,
            "voided_batches": voided_dicts,
            "voided_batch_ids": voided_ids,
            "invalidated_batches": voided_dicts,
            "invalidated_batch_ids": voided_ids,
            "retracted_batches": retracted_dicts,
            "retracted_batch_ids": retracted_ids,
            "withdrawals": [
                {**w.to_dict(include_payload=False), "verification": next(
                    (x for x in withdrawal_checks if x["withdrawal_id"] == w.withdrawal_id), None
                )}
                for w in withdrawals
            ],
            "withdrawal_checks": withdrawal_checks,
            "projection": {
                "epoch_version": target_epoch,
                "canonical_digest": projection.merged.canonical_digest,
                "active_count": projection.merged.gradient_accum.active_count,
                "grad_sum_q": list(projection.merged.gradient_accum.grad_sum_q),
                "loss_sum_q": projection.merged.gradient_accum.loss_sum_q,
                "score_sum_q": projection.merged.gradient_accum.score_sum_q,
                "mean_gradients": list(projection.merged.gradient_accum.mean_gradients),
                "weights": projection.weights.to_dict(),
                "shard_ids": list(projection.merged.shard_ids),
                "top_roster": [entry_q_dict(e) for e in projection.merged.ranked_roster[:20]],
            },
            "retention": retention_plan.to_dict(),
            "basis": self._reconciliation_basis(voided, retracted, withdrawals, retention_plan),
        }
        return ReconciliationReport(conclusion, report_digest, payload)

    def _find_withdrawal_record(
        self,
        withdrawal_id: str | None,
        batch_id: str | None,
        epoch_version: int,
    ) -> WithdrawalRecord:
        if withdrawal_id:
            record = self._store.get_withdrawal(str(withdrawal_id))
            if record is None:
                raise KeyError(f"Withdrawal {withdrawal_id} not found")
            return record
        if not batch_id:
            raise ValueError("withdrawal_id or batch_id is required for a withdrawal reconciliation")
        record = self._store.get_withdrawal_by_batch(str(batch_id), epoch_version)
        if record is None:
            # Fall back across epochs when the caller omitted the epoch explicitly.
            for candidate in self._store.list_withdrawals(limit=10000):
                if candidate.batch_id == str(batch_id):
                    return candidate
        if record is None:
            raise KeyError(f"No withdrawal record found for batch {batch_id}")
        return record

    @staticmethod
    def _reconciliation_basis(
        voided: Sequence[BerthCommitRecord],
        retracted: Sequence[BerthCommitRecord],
        withdrawals: Sequence[WithdrawalRecord],
        retention: SnapshotRetentionPlan,
    ) -> list[str]:
        """Human/operator-readable evidence explaining every reconciliation disposition."""
        basis: list[str] = [
            f"对账以 berth_commits 账本为准：仅 status='COMMITTED' 的批次计入当前有效榜单；"
            f"RETRACTED={len(retracted)} 笔（改期撤回），VOIDED={len(voided)} 笔（潮汐规则回滚作废），"
            f"withdrawal_records={len(withdrawals)} 笔撤回均带可重放结论摘要。",
            "榜单名次与四维权重由剩余有效批次的 24 位定点量化贡献整批重算，"
            "量化十进制加减满足交换律/结合律，撤回扣减与合并剩余分片的 digest 精确一致（零漂移）。",
            f"旧榜保留策略：系统决定的保留时长为迟来复核窗口 review_window_s={retention.review_window_s}s "
            f"（{retention.retention_days:.2f} 天），按年龄淘汰；写入侧另有最新 recent_count={retention.recent_count} 条的存储上限；"
            f"对账时共 {retention.total_snapshots} 条旧榜，保留 {retention.kept_count} 条、"
            f"到期可清理 {retention.expired_count} 条，逐条依据见 retention.decisions。",
        ]
        if voided:
            ids = ", ".join(c.batch_id for c in voided[:10])
            basis.append(f"回滚作废批次已显式标记 VOIDED 并从有效合计剔除：{ids}" + (" ..." if len(voided) > 10 else ""))
        return basis

    # ------------------------------------------------------------------ inventory
    def inventory_channels(self, epoch_version: int | None = None) -> ChannelInventoryReport:
        """Stream all rank payloads once and aggregate per navigation channel with bounded state."""
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t_start = time.perf_counter()

        aggregates: dict[str, dict[str, Any]] = {}
        scanned_commits = 0
        scanned_entries = 0
        try:
            for row in self._store.iter_inventory_payloads(epoch_version=epoch_version):
                scanned_commits += 1
                entries = row["payload"].get("entries", ())
                sectors_in_batch = {
                    str(raw_entry.get("channel_sector", "UNKNOWN")) for raw_entry in entries
                }
                for sector in sectors_in_batch:
                    agg = aggregates.get(sector)
                    if agg is None:
                        agg = {
                            "batch_count": 0, "entry_count": 0,
                            "score_sum": _q24(Decimal("0")),
                            "min": None, "max": None, "top_heap": [],
                        }
                        aggregates[sector] = agg
                    agg["batch_count"] += 1
                for raw_entry in entries:  # one payload row at a time
                    scanned_entries += 1
                    sector = str(raw_entry.get("channel_sector", "UNKNOWN"))
                    agg = aggregates[sector]
                    agg["entry_count"] += 1
                    score = Decimal(str(raw_entry.get("score_q", raw_entry.get("score", "0"))))
                    score_q = _q24(score)
                    agg["score_sum"] = _q24(agg["score_sum"] + score_q)
                    agg["min"] = score_q if agg["min"] is None else min(agg["min"], score_q)
                    agg["max"] = score_q if agg["max"] is None else max(agg["max"], score_q)
                    entry_doc = entry_q_dict(entry_from_payload(raw_entry))
                    heap_item = (
                        float(score_q), raw_entry.get("vessel_id", ""),
                        raw_entry.get("berth_id", ""), raw_entry.get("tide_window_id", ""), entry_doc,
                    )
                    heap = agg["top_heap"]
                    if len(heap) < _INVENTORY_TOP_K:
                        heapq.heappush(heap, heap_item)
                    elif heap_item[0] > heap[0][0]:
                        heapq.heapreplace(heap, heap_item)
        finally:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()

        # batch_count is counted per payload whose first entry belongs to the sector; a batch may
        # span several sectors (micro parts are mixed), so count distinct (batch, sector) below via
        # a second lightweight pass is avoided: instead count sector appearances per payload here.
        rows: list[ChannelInventoryRow] = []
        for sector in sorted(aggregates):
            agg = aggregates[sector]
            top = [item[4] for item in sorted(agg["top_heap"], key=lambda it: (-it[0], it[1], it[2], it[3]))]
            rows.append(
                ChannelInventoryRow(
                    channel_sector=sector,
                    batch_count=agg["batch_count"],
                    entry_count=agg["entry_count"],
                    score_sum_q=str(agg["score_sum"]),
                    score_min_q=str(agg["min"]) if agg["min"] is not None else None,
                    score_max_q=str(agg["max"]) if agg["max"] is not None else None,
                    top_entries=tuple(top),
                )
            )
        return ChannelInventoryReport(
            epoch_version=epoch_version, scanned_commits=scanned_commits,
            scanned_entries=scanned_entries, channels=tuple(rows),
            elapsed_ms=elapsed_ms, peak_memory_kb=peak_bytes / 1024.0,
            items_per_sec=scanned_entries / max(elapsed_ms / 1000.0, 1e-6),
        )

    # ------------------------------------------------------------------ retention
    def plan_retention(
        self,
        now_s: int | None = None,
        review_window_s: int | None = None,
        recent_count: int | None = None,
        apply: bool = False,
        keep_recent_count: int | None = None,
    ) -> SnapshotRetentionPlan:
        """Decide how long old leaderboards are kept and record the basis for every snapshot.

        The retention *duration* is the late-review window: snapshots younger than the window are
        kept; snapshots tied to a withdrawal inside its review window are protected; older rows are
        expired. The store's count cap (``max_snapshots``, default 64) is the separate write-time
        storage bound. An explicit ``keep_recent_count`` acts as an additional age-independent floor
        for the newest checkpoints.
        """
        now = int(time.time() if now_s is None else now_s)
        window = int(DEFAULT_REVIEW_WINDOW_S if review_window_s is None else review_window_s)
        cap = int(self._store.max_snapshots if recent_count is None else recent_count)
        cap = max(1, cap)
        floor = 0 if keep_recent_count is None else max(0, int(keep_recent_count))

        snapshots = self._store.list_snapshots()
        floor_ids = {s.snapshot_id for s in snapshots[-floor:]} if floor > 0 else set()
        withdrawals = self._store.list_withdrawals(limit=10000)
        latest_withdrawal: dict[tuple[str, int], WithdrawalRecord] = {}
        for record in withdrawals:
            key = (record.batch_id, record.epoch_version)
            if key not in latest_withdrawal or record.created_at_s > latest_withdrawal[key].created_at_s:
                latest_withdrawal[key] = record

        decisions: list[SnapshotRetentionDecision] = []
        expired_ids: list[int] = []
        protected_batches: set[str] = set()
        kept = 0
        for snap in snapshots:
            age = max(0, now - snap.created_at_s)
            key = (snap.batch_id, snap.epoch_version)
            wdr = latest_withdrawal.get(key)
            withdrawal_age = None if wdr is None else max(0, now - wdr.created_at_s)
            if snap.snapshot_id in floor_ids:
                decision, reason = DECISION_KEEP_RECENT, (
                    f"keep_recent: 显式保留最新 {floor} 条榜单窗口内的快照（snapshot_id={snap.snapshot_id}）"
                )
                action = "kept"
                kept += 1
            elif wdr is not None and withdrawal_age is not None and withdrawal_age <= window:
                decision, reason = DECISION_KEEP_WITHDRAWAL, (
                    f"keep_withdrawal_review: 批次 {snap.batch_id} 的撤回（{wdr.withdrawal_id}）"
                    f"发生于 {withdrawal_age}s 前，仍在迟来复核窗口 {window}s 内，旧榜作为复核依据保留"
                )
                action = "kept"
                protected_batches.add(snap.batch_id)
                kept += 1
            elif age <= window:
                decision, reason = DECISION_KEEP_WINDOW, (
                    f"keep_within_review_window: 榜龄 {age}s <= 保留时长 {window}s"
                    f"（约 {window / 86400.0:.2f} 天），覆盖改期后的迟到复核，暂不清理"
                )
                action = "kept"
                kept += 1
            else:
                decision, reason = DECISION_EXPIRE, (
                    f"expire_after_review_window: 榜龄 {age}s 超过系统决定的旧榜保留时长 {window}s"
                    f"（约 {window / 86400.0:.2f} 天），且无窗口内撤回保护；清理以控制存储，"
                    "撤回结论与量化贡献已持久化于账本，复核可重算"
                )
                action = "deleted" if apply else "would_delete"
                expired_ids.append(snap.snapshot_id)
            decisions.append(
                SnapshotRetentionDecision(
                    snapshot_id=snap.snapshot_id, batch_id=snap.batch_id,
                    epoch_version=snap.epoch_version, created_at_s=snap.created_at_s, age_s=age,
                    decision=decision, action=action, reason=reason,
                )
            )

        deleted: tuple[int, ...] = ()
        applied = False
        if apply and expired_ids:
            removed = self._store.delete_snapshots(expired_ids)
            deleted = tuple(expired_ids[:removed]) if removed < len(expired_ids) else tuple(expired_ids)
            applied = True

        basis = (
            f"保留时长决策（系统给出的依据）：旧榜保留时长取迟来复核窗口 review_window_s={window}s"
            f"（约 {window / 86400.0:.2f} 天，默认 7 天），覆盖船期改期后值班员撤旧分片与复核的最长滞后；"
            "全留旧榜会线性占用存储，早删又会耽误迟到复核，因此按该窗口做年龄淘汰而非永久全留。",
            f"存储有界兜底：写入时 roster_snapshots 按 snapshot_id 仅保留最新 cap={cap} 条"
            "（SPEC 第 2 节默认 64 条），与年龄策略共同保证空间与查询开销有界。",
            "撤回保护：若快照对应批次存在窗口内的撤回记录，即使榜龄超过窗口也保留至撤回复核窗口结束；"
            "撤回的对账结论、前后 digest 与剩余榜单载荷已持久化在 withdrawal_records/berth_commits，"
            "不依赖快照本身存活。",
            f"本次盘点 {len(snapshots)} 条旧榜：按上述依据保留 {kept} 条，到期 {len(expired_ids)} 条"
            f"{'，已删除 ' + str(len(deleted)) + ' 条' if applied else '（dry-run，仅给出处置依据，未删除）'}。",
        )
        return SnapshotRetentionPlan(
            now_s=now, review_window_s=window, recent_count=cap,
            retention_seconds=window, retention_days=window / 86400.0,
            basis=basis, total_snapshots=len(snapshots), kept_count=kept,
            expired_count=len(expired_ids),
            protected_withdrawal_batches=tuple(sorted(protected_batches)),
            decisions=tuple(decisions), deleted_snapshot_ids=deleted, applied=applied,
        )

    # Method aliases for operationally common names.
    scan_channels = inventory_channels
    channel_inventory = inventory_channels
    reconcile_ledger = reconcile

    def apply_snapshot_retention(
        self,
        now_s: int | None = None,
        review_window_s: int | None = None,
        keep_recent_count: int | None = None,
    ) -> SnapshotRetentionPlan:
        """Convenience wrapper that plans and applies age-based snapshot cleanup."""
        return self.plan_retention(
            now_s=now_s, review_window_s=review_window_s, apply=True,
            keep_recent_count=keep_recent_count,
        )


# Short aliases for callers that prefer the domain-neutral reconciler names.
Reconciler = RosterReconciler
LedgerReconciler = RosterReconciler
ReconciliationService = RosterReconciler
AuditReconciler = RosterReconciler
ChannelInventoryScanner = RosterReconciler
