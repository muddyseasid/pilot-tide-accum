"""Compatibility facade for the reconciliation subsystem.

The canonical implementation lives in :mod:`pilot_tide_accum.reconcile_audit`; this module
re-exports its public surface so callers can use ``from pilot_tide_accum.reconciliation
import RosterReconciler``.
"""

from pilot_tide_accum.reconcile_audit import (  # noqa: F401
    CONCLUSION_BALANCED,
    CONCLUSION_MATCHED,
    CONCLUSION_MISMATCH,
    ChannelInventoryReport,
    EpochProjection,
    LedgerReconciler,
    Reconciler,
    ReconciliationReport,
    RosterReconciler,
    SnapshotRetentionPlan,
    build_batch_withdrawal,
    canonical_digest,
    rebuild_epoch_projection,
    verify_withdrawal_payload,
    withdrawal_report_digest,
)

__all__ = [
    "CONCLUSION_BALANCED",
    "CONCLUSION_MATCHED",
    "CONCLUSION_MISMATCH",
    "ChannelInventoryReport",
    "EpochProjection",
    "LedgerReconciler",
    "Reconciler",
    "ReconciliationReport",
    "RosterReconciler",
    "SnapshotRetentionPlan",
    "build_batch_withdrawal",
    "canonical_digest",
    "rebuild_epoch_projection",
    "verify_withdrawal_payload",
    "withdrawal_report_digest",
]
