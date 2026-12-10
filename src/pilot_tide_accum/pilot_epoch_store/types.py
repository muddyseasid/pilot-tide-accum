"""Contracts and exceptions for versioned tidal rule epochs and commit ledgers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pilot_tide_accum.roster_weight_step.types import FeatureWeights


class VersionConflictError(RuntimeError):
    """Raised when an optimistic-locking revision check fails during epoch mutation."""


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

    def to_dict(self) -> dict[str, Any]:
        """Serialize commit record for operational audits."""
        return {
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "status": self.status,
            "active_count": self.active_count,
            "isolated_count": self.isolated_count,
            "canonical_digest": self.canonical_digest,
            "grad_sum_q": list(self.grad_sum_q),
            "weights": self.weights.to_dict(),
            "created_at_s": self.created_at_s,
        }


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
        }


@dataclass(frozen=True)
class RollbackReceipt:
    """Audit receipt returned after atomically rolling back to a prior rule epoch."""

    previous_version: int
    target_version: int
    new_rev: int
    invalidated_commits: int
