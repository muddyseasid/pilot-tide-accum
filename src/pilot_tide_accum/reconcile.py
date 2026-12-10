"""Top-level facade for the ledger reconciliation subsystem.

The implementation lives in :mod:`pilot_tide_accum.reconcile_audit`; this module gives
callers a stable short import path (e.g. ``from pilot_tide_accum.reconcile import
RosterReconciler``) alongside the HTTP ``/api/v1/pilotage/reconcile`` endpoint.
"""

from pilot_tide_accum.reconcile_audit.api import (
    DEFAULT_REVIEW_WINDOW_S,
    AuditReconciler,
    EpochProjection,
    LedgerReconciler,
    ReconciliationService,
    Reconciler,
    RosterReconciler,
    build_batch_withdrawal,
    canonical_digest,
    rebuild_epoch_projection,
    verify_withdrawal_payload,
    withdrawal_report_digest,
)
from pilot_tide_accum.reconcile_audit.types import (
    CONCLUSION_BALANCED,
    CONCLUSION_MATCHED,
    CONCLUSION_MISMATCH,
    ChannelInventoryReport,
    ReconciliationReport,
    SnapshotRetentionPlan,
)

__all__ = [
    "DEFAULT_REVIEW_WINDOW_S",
    "AuditReconciler",
    "CONCLUSION_BALANCED",
    "CONCLUSION_MATCHED",
    "CONCLUSION_MISMATCH",
    "ChannelInventoryReport",
    "EpochProjection",
    "LedgerReconciler",
    "ReconciliationService",
    "Reconciler",
    "RosterReconciler",
    "ReconciliationReport",
    "SnapshotRetentionPlan",
    "build_batch_withdrawal",
    "canonical_digest",
    "rebuild_epoch_projection",
    "verify_withdrawal_payload",
    "withdrawal_report_digest",
]
