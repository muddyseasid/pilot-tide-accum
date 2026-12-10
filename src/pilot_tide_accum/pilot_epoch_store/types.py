"""Contracts and exceptions for versioned tidal rule epochs and commit ledgers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from pilot_tide_accum.roster_weight_step.types import FeatureWeights


class VersionConflictError(RuntimeError):
    """Raised when an optimistic-locking revision check fails during epoch mutation."""


class CommitStateConflictError(RuntimeError):
    """Raised when a ledger batch cannot transition (e.g. withdrawing a rollback-voided batch)."""


@dataclass(frozen=True)
class PilotEpochRule:
    """Versioned tidal clearance, squall isolation, and optimizer configuration."""

    epoch_version: int
    rev: int
    watermark_epoch_s: int
    max_gust_knots: float
    max_tide_drift_m: float
    learning_rate: float
    max_grad_norm: float
    closed_sectors: tuple[str, ...]
    is_active: bool
    notes: str = ""
    seed_weights: FeatureWeights | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize rule metadata for API state and audit responses."""
        return {
            "epoch_version": self.epoch_version,
            "rev": self.rev,
            "watermark_epoch_s": self.watermark_epoch_s,
            "max_gust_knots": self.max_gust_knots,
            "max_tide_drift_m": self.max_tide_drift_m,
            "learning_rate": self.learning_rate,
            "max_grad_norm": self.max_grad_norm,
            "closed_sectors": list(self.closed_sectors),
            "is_active": self.is_active,
            "notes": self.notes,
            "seed_weights": None if self.seed_weights is None else self.seed_weights.to_dict(),
        }


@dataclass(frozen=True)
class BerthCommitRecord:
    """Idempotent ledger entry recording one committed or retracted roster batch."""

    batch_id: str
    epoch_version: int
    status: str
    active_count: int
    isolated_count: int
    canonical_digest: str
    grad_sum_q: tuple[str, str, str, str]
    weights: FeatureWeights
    created_at_s: int
    loss_sum_q: str | None = None
    score_sum_q: str | None = None
    rank_payload: dict[str, Any] | None = field(default=None, compare=False)
    voided_at_s: int | None = None
    void_reason: str = ""
    withdrawn_at_s: int | None = None
    withdrawal_id: str | None = None

    @property
    def is_voided(self) -> bool:
        """True when the batch was invalidated by a tidal-rule rollback."""
        return self.status == "VOIDED"

    @property
    def is_retracted(self) -> bool:
        """True when the batch was withdrawn after a late schedule change."""
        return self.status == "RETRACTED"

    def to_dict(self, *, include_payload: bool = False) -> dict[str, Any]:
        """Serialize commit record for operational audits."""
        payload: dict[str, Any] = {
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "status": self.status,
            "active_count": self.active_count,
            "isolated_count": self.isolated_count,
            "canonical_digest": self.canonical_digest,
            "grad_sum_q": list(self.grad_sum_q),
            "weights": self.weights.to_dict(),
            "created_at_s": self.created_at_s,
            "loss_sum_q": self.loss_sum_q,
            "score_sum_q": self.score_sum_q,
            "voided": self.is_voided,
            "voided_at_s": self.voided_at_s,
            "void_reason": self.void_reason,
            "retracted": self.is_retracted,
            "withdrawn_at_s": self.withdrawn_at_s,
            "withdrawal_id": self.withdrawal_id,
        }
        if include_payload and self.rank_payload is not None:
            payload["rank_payload"] = self.rank_payload
        return payload


@dataclass(frozen=True)
class WithdrawalRecord:
    """Durable receipt for one late-schedule shard withdrawal and its reconciliation conclusion."""

    withdrawal_id: str
    batch_id: str
    epoch_version: int
    reason: str
    requested_by: str
    created_at_s: int
    before_status: str
    before_digest: str
    after_digest: str
    removed_active_count: int
    remaining_active_count: int
    conclusion: str
    report_digest: str
    payload: dict[str, Any] = field(default_factory=dict, compare=False)

    def to_dict(self, *, include_payload: bool = True) -> dict[str, Any]:
        """Serialize withdrawal receipt for API responses and restart replay."""
        data: dict[str, Any] = {
            "withdrawal_id": self.withdrawal_id,
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "reason": self.reason,
            "requested_by": self.requested_by,
            "created_at_s": self.created_at_s,
            "before_status": self.before_status,
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
            "removed_active_count": self.removed_active_count,
            "remaining_active_count": self.remaining_active_count,
            "conclusion": self.conclusion,
            "report_digest": self.report_digest,
        }
        if include_payload:
            data["reconciliation_payload"] = self.payload
        return data


@dataclass(frozen=True)
class RosterSnapshot:
    """Rolling checkpoint capturing top reranked candidates and active weights."""

    snapshot_id: int
    batch_id: str
    epoch_version: int
    step_index: int
    canonical_digest: str
    top_roster: tuple[dict[str, Any], ...]
    weights: FeatureWeights
    created_at_s: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot for JSON checkpoint queries."""
        return {
            "snapshot_id": self.snapshot_id,
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "step_index": self.step_index,
            "canonical_digest": self.canonical_digest,
            "top_roster": list(self.top_roster),
            "weights": self.weights.to_dict(),
            "created_at_s": self.created_at_s,
        }


@dataclass(frozen=True)
class RollbackReceipt:
    """Audit receipt returned after atomically rolling back to a prior rule epoch."""

    previous_version: int
    target_version: int
    new_rev: int
    invalidated_commits: int
    voided_batch_ids: tuple[str, ...] = ()
    voided_batch_epochs: tuple[int, ...] = ()
