"""Contracts for ledger reconciliation, multi-channel inventory, and snapshot retention."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


CONCLUSION_BALANCED = "BALANCED"
CONCLUSION_MATCHED = "MATCHED"
CONCLUSION_MISMATCH = "MISMATCH"

DECISION_KEEP_RECENT = "keep_recent"
DECISION_KEEP_WINDOW = "keep_within_review_window"
DECISION_KEEP_WITHDRAWAL = "keep_withdrawal_review"
DECISION_EXPIRE = "expire_after_review_window"


@dataclass(frozen=True)
class ChannelInventoryRow:
    """Streaming aggregate for one navigation channel sector."""

    channel_sector: str
    batch_count: int
    entry_count: int
    score_sum_q: str
    score_min_q: str | None
    score_max_q: str | None
    top_entries: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize one channel inventory row."""
        return {
            "channel_sector": self.channel_sector,
            "batch_count": self.batch_count,
            "entry_count": self.entry_count,
            "score_sum_q": self.score_sum_q,
            "score_min_q": self.score_min_q,
            "score_max_q": self.score_max_q,
            "top_entries": list(self.top_entries),
        }


@dataclass(frozen=True)
class ChannelInventoryReport:
    """Multi-channel inventory scan with streaming time and tracemalloc peak metrics."""

    epoch_version: int | None
    scanned_commits: int
    scanned_entries: int
    channels: tuple[ChannelInventoryRow, ...]
    elapsed_ms: float
    peak_memory_kb: float
    items_per_sec: float
    streaming: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize the inventory report for HTTP/CLI diagnostics."""
        return {
            "epoch_version": self.epoch_version,
            "scanned_commits": self.scanned_commits,
            "scanned_entries": self.scanned_entries,
            "channel_count": len(self.channels),
            "channels": [row.to_dict() for row in self.channels],
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "items_per_sec": round(self.items_per_sec, 2),
            "streaming": self.streaming,
        }


@dataclass(frozen=True)
class SnapshotRetentionDecision:
    """Per-snapshot keep/delete decision with its auditable basis."""

    snapshot_id: int
    batch_id: str
    epoch_version: int
    created_at_s: int
    age_s: int
    decision: str
    action: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize one retention decision."""
        return {
            "snapshot_id": self.snapshot_id,
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "created_at_s": self.created_at_s,
            "age_s": self.age_s,
            "decision": self.decision,
            "action": self.action,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SnapshotRetentionPlan:
    """Decided old-leaderboard retention horizon plus every snapshot's disposition."""

    now_s: int
    review_window_s: int
    recent_count: int
    retention_seconds: int
    retention_days: float
    basis: tuple[str, ...]
    total_snapshots: int
    kept_count: int
    expired_count: int
    protected_withdrawal_batches: tuple[str, ...]
    decisions: tuple[SnapshotRetentionDecision, ...]
    deleted_snapshot_ids: tuple[int, ...] = ()
    applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the retention policy, its basis, and decisions."""
        return {
            "now_s": self.now_s,
            "retention_seconds": self.retention_seconds,
            "retention_days": self.retention_days,
            "policy": {
                "review_window_s": self.review_window_s,
                "review_window_days": round(self.review_window_s / 86400.0, 3),
                "recent_count": self.recent_count,
                "retention_seconds": self.retention_seconds,
                "retention_days": self.retention_days,
                "delete_expired_on_apply": True,
            },
            "retention_horizon": {
                "seconds": self.retention_seconds,
                "days": self.retention_days,
                "rule": "snapshots younger than the late-review window are retained; "
                        "the newest recent_count checkpoints are always retained; "
                        "snapshots tied to a withdrawal inside its review window are protected",
            },
            "basis": list(self.basis),
            "total_snapshots": self.total_snapshots,
            "kept_count": self.kept_count,
            "expired_count": self.expired_count,
            "protected_withdrawal_batches": list(self.protected_withdrawal_batches),
            "decisions": [d.to_dict() for d in self.decisions],
            "deleted_snapshot_ids": list(self.deleted_snapshot_ids),
            "applied": self.applied,
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Deterministic reconciliation conclusion over the commit/withdrawal ledger."""

    conclusion: str
    report_digest: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the full JSON-serializable reconciliation document."""
        return dict(self.payload)

    def __getitem__(self, key: str) -> Any:
        """Mapping-style access (``report["conclusion"]``) for callers that prefer dicts."""
        return self.payload[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Mapping-style ``get`` delegating to the serialized document."""
        return self.payload.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self.payload

    def keys(self):
        return self.payload.keys()
