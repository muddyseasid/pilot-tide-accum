"""SQLite WAL store for tidal rule epochs, idempotent batch commits, withdrawals, and rollback."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import threading
import time
from collections.abc import Sequence
from typing import Any, Iterator

from pilot_tide_accum.channel_rank_merge.types import MergedRankResult
from pilot_tide_accum.pilot_epoch_store.types import (
    BerthCommitRecord,
    CommitStateConflictError,
    PilotEpochRule,
    RollbackReceipt,
    RosterSnapshot,
    WithdrawalRecord,
    VersionConflictError,
)
from pilot_tide_accum.roster_weight_step.types import FeatureWeights

_SCHEMA_STMTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS pilot_epochs ("
    "epoch_version INTEGER PRIMARY KEY, rev INTEGER NOT NULL, watermark_epoch_s INTEGER NOT NULL, "
    "max_gust_knots REAL NOT NULL, max_tide_drift_m REAL NOT NULL, learning_rate REAL NOT NULL, "
    "max_grad_norm REAL NOT NULL, closed_sectors_json TEXT NOT NULL, is_active INTEGER NOT NULL, "
    "notes TEXT NOT NULL DEFAULT '', seed_weights_json TEXT)",
    "CREATE TABLE IF NOT EXISTS berth_commits ("
    "batch_id TEXT NOT NULL, epoch_version INTEGER NOT NULL, status TEXT NOT NULL, "
    "active_count INTEGER NOT NULL, isolated_count INTEGER NOT NULL, canonical_digest TEXT NOT NULL, "
    "grad_sum_json TEXT NOT NULL, weights_json TEXT NOT NULL, created_at_s INTEGER NOT NULL, "
    "loss_sum_q TEXT, score_sum_q TEXT, rank_payload_json TEXT, "
    "voided_at_s INTEGER, void_reason TEXT NOT NULL DEFAULT '', "
    "withdrawn_at_s INTEGER, withdrawal_id TEXT, "
    "PRIMARY KEY (batch_id, epoch_version))",
    "CREATE TABLE IF NOT EXISTS roster_snapshots ("
    "snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, epoch_version INTEGER NOT NULL, "
    "step_index INTEGER NOT NULL, canonical_digest TEXT NOT NULL, top_roster_json TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, created_at_s INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS withdrawal_records ("
    "withdrawal_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, epoch_version INTEGER NOT NULL, "
    "reason TEXT NOT NULL DEFAULT '', requested_by TEXT NOT NULL DEFAULT '', created_at_s INTEGER NOT NULL, "
    "before_status TEXT NOT NULL, before_digest TEXT NOT NULL, after_digest TEXT NOT NULL, "
    "removed_active_count INTEGER NOT NULL, remaining_active_count INTEGER NOT NULL, "
    "conclusion TEXT NOT NULL, report_digest TEXT NOT NULL, payload_json TEXT NOT NULL DEFAULT '{}')",
    "CREATE INDEX IF NOT EXISTS idx_commits_epoch_status ON berth_commits(epoch_version, status)",
    "CREATE INDEX IF NOT EXISTS idx_commits_created ON berth_commits(created_at_s)",
    "CREATE INDEX IF NOT EXISTS idx_snapshots_created ON roster_snapshots(created_at_s)",
    "CREATE INDEX IF NOT EXISTS idx_withdrawals_batch ON withdrawal_records(batch_id, epoch_version)",
)

# Columns added after the initial snapshot; applied idempotently to file databases created earlier.
_MIGRATION_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("pilot_epochs", "seed_weights_json", "TEXT"),
    ("berth_commits", "loss_sum_q", "TEXT"),
    ("berth_commits", "score_sum_q", "TEXT"),
    ("berth_commits", "rank_payload_json", "TEXT"),
    ("berth_commits", "voided_at_s", "INTEGER"),
    ("berth_commits", "void_reason", "TEXT NOT NULL DEFAULT ''"),
    ("berth_commits", "withdrawn_at_s", "INTEGER"),
    ("berth_commits", "withdrawal_id", "TEXT"),
)


class PilotEpochStore:
    """Thread-safe SQLite WAL persistence for pilotage rule versions and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:", max_snapshots: int = 64) -> None:
        self._db_path = str(db_path)
        self._max_snapshots = max(4, max_snapshots)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._initialize_schema()

    @property
    def max_snapshots(self) -> int:
        """Hard rolling count bound for roster checkpoint storage."""
        return self._max_snapshots

    def _initialize_schema(self) -> None:
        with self._immediate_tx() as cur:
            for stmt in _SCHEMA_STMTS:
                cur.execute(stmt)
            self._migrate_columns(cur)
            if cur.execute("SELECT COUNT(*) FROM pilot_epochs").fetchone()[0] == 0:
                seed_weights = FeatureWeights(epoch_version=1).to_dict()
                cur.execute(
                    "INSERT INTO pilot_epochs "
                    "(epoch_version, rev, watermark_epoch_s, max_gust_knots, max_tide_drift_m, "
                    "learning_rate, max_grad_norm, closed_sectors_json, is_active, notes, seed_weights_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                    (1, 1, 1_760_000_000, 32.0, 0.85, 0.05, 2.5, "[]", "Baseline tidal schedule",
                     json.dumps(seed_weights, sort_keys=True)),
                )

    @staticmethod
    def _migrate_columns(cur: sqlite3.Cursor) -> None:
        for table, column, decl in _MIGRATION_COLUMNS:
            existing = {row[1] for row in cur.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in existing:
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                yield cur
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
            finally:
                cur.close()

    @staticmethod
    def _row_to_epoch(row: sqlite3.Row) -> PilotEpochRule:
        seed_raw = row["seed_weights_json"] if "seed_weights_json" in row.keys() else None
        return PilotEpochRule(
            epoch_version=int(row["epoch_version"]),
            rev=int(row["rev"]),
            watermark_epoch_s=int(row["watermark_epoch_s"]),
            max_gust_knots=float(row["max_gust_knots"]),
            max_tide_drift_m=float(row["max_tide_drift_m"]),
            learning_rate=float(row["learning_rate"]),
            max_grad_norm=float(row["max_grad_norm"]),
            closed_sectors=tuple(json.loads(row["closed_sectors_json"])),
            is_active=bool(row["is_active"]),
            notes=str(row["notes"]),
            seed_weights=FeatureWeights.from_dict(json.loads(seed_raw)) if seed_raw else None,
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> BerthCommitRecord:
        g = json.loads(row["grad_sum_json"])
        keys = row.keys()
        payload_raw = row["rank_payload_json"] if "rank_payload_json" in keys else None
        return BerthCommitRecord(
            batch_id=str(row["batch_id"]),
            epoch_version=int(row["epoch_version"]),
            status=str(row["status"]),
            active_count=int(row["active_count"]),
            isolated_count=int(row["isolated_count"]),
            canonical_digest=str(row["canonical_digest"]),
            grad_sum_q=(str(g[0]), str(g[1]), str(g[2]), str(g[3])),
            weights=FeatureWeights.from_dict(json.loads(row["weights_json"])),
            created_at_s=int(row["created_at_s"]),
            loss_sum_q=(str(row["loss_sum_q"]) if "loss_sum_q" in keys and row["loss_sum_q"] is not None else None),
            score_sum_q=(str(row["score_sum_q"]) if "score_sum_q" in keys and row["score_sum_q"] is not None else None),
            rank_payload=json.loads(payload_raw) if payload_raw else None,
            voided_at_s=(int(row["voided_at_s"]) if "voided_at_s" in keys and row["voided_at_s"] is not None else None),
            void_reason=(str(row["void_reason"]) if "void_reason" in keys and row["void_reason"] else ""),
            withdrawn_at_s=(int(row["withdrawn_at_s"]) if "withdrawn_at_s" in keys and row["withdrawn_at_s"] is not None else None),
            withdrawal_id=(str(row["withdrawal_id"]) if "withdrawal_id" in keys and row["withdrawal_id"] is not None else None),
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> RosterSnapshot:
        keys = row.keys()
        return RosterSnapshot(
            snapshot_id=int(row["snapshot_id"]),
            batch_id=str(row["batch_id"]),
            epoch_version=int(row["epoch_version"]),
            step_index=int(row["step_index"]),
            canonical_digest=str(row["canonical_digest"]),
            top_roster=tuple(json.loads(row["top_roster_json"])),
            weights=FeatureWeights.from_dict(json.loads(row["weights_json"])),
            created_at_s=int(row["created_at_s"]) if "created_at_s" in keys else 0,
        )

    @staticmethod
    def _row_to_withdrawal(row: sqlite3.Row) -> WithdrawalRecord:
        return WithdrawalRecord(
            withdrawal_id=str(row["withdrawal_id"]),
            batch_id=str(row["batch_id"]),
            epoch_version=int(row["epoch_version"]),
            reason=str(row["reason"]),
            requested_by=str(row["requested_by"]),
            created_at_s=int(row["created_at_s"]),
            before_status=str(row["before_status"]),
            before_digest=str(row["before_digest"]),
            after_digest=str(row["after_digest"]),
            removed_active_count=int(row["removed_active_count"]),
            remaining_active_count=int(row["remaining_active_count"]),
            conclusion=str(row["conclusion"]),
            report_digest=str(row["report_digest"]),
            payload=json.loads(row["payload_json"] or "{}"),
        )

    def get_active_epoch(self) -> PilotEpochRule:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pilot_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No active tidal epoch found in pilot_epochs")
            return self._row_to_epoch(row)

    def get_epoch(self, epoch_version: int) -> PilotEpochRule:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pilot_epochs WHERE epoch_version = ?", (epoch_version,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown tidal epoch version: {epoch_version}")
            return self._row_to_epoch(row)

    def list_epochs(self) -> tuple[PilotEpochRule, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM pilot_epochs ORDER BY epoch_version ASC").fetchall()
            return tuple(self._row_to_epoch(r) for r in rows)

    def publish_epoch(
        self,
        rule: PilotEpochRule,
        expected_active_rev: int | None = None,
        seed_weights: FeatureWeights | None = None,
    ) -> PilotEpochRule:
        """Atomically publish and activate a new tidal rule version with optimistic locking."""
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT epoch_version, rev FROM pilot_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active is None:
                raise RuntimeError("No active epoch to transition from")
            if expected_active_rev is not None and int(active["rev"]) != expected_active_rev:
                raise VersionConflictError(f"Expected rev {expected_active_rev}, active rev is {active['rev']}")
            if cur.execute("SELECT 1 FROM pilot_epochs WHERE epoch_version = ?", (rule.epoch_version,)).fetchone():
                raise VersionConflictError(f"Epoch version {rule.epoch_version} already exists")
            next_rev = int(active["rev"]) + 1
            cur.execute("UPDATE pilot_epochs SET is_active = 0 WHERE is_active = 1")
            seed_json = json.dumps(seed_weights.to_dict(), sort_keys=True) if seed_weights is not None else None
            cur.execute(
                "INSERT INTO pilot_epochs "
                "(epoch_version, rev, watermark_epoch_s, max_gust_knots, max_tide_drift_m, "
                "learning_rate, max_grad_norm, closed_sectors_json, is_active, notes, seed_weights_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                (
                    rule.epoch_version, next_rev, rule.watermark_epoch_s, rule.max_gust_knots,
                    rule.max_tide_drift_m, rule.learning_rate, rule.max_grad_norm,
                    json.dumps(list(rule.closed_sectors)), rule.notes, seed_json,
                ),
            )
            created = cur.execute("SELECT * FROM pilot_epochs WHERE epoch_version = ?", (rule.epoch_version,)).fetchone()
            return self._row_to_epoch(created)

    def record_commit(
        self,
        batch_id: str,
        merged: MergedRankResult,
        weights: FeatureWeights,
        isolated_count: int,
        top_k: int = 8,
        rank_payload: dict[str, Any] | None = None,
        now_s: int | None = None,
    ) -> tuple[BerthCommitRecord, bool]:
        """Idempotently persist a roster batch commit and bounded rolling snapshot."""
        now = int(time.time() if now_s is None else now_s)
        with self._immediate_tx() as cur:
            existing = cur.execute(
                "SELECT * FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (batch_id, merged.epoch_version),
            ).fetchone()
            if existing is not None:
                return self._row_to_commit(existing), True

            grad_json = json.dumps(list(merged.gradient_accum.grad_sum_q))
            weights_json = json.dumps(weights.to_dict(), sort_keys=True)
            payload_json = json.dumps(rank_payload, sort_keys=True, separators=(",", ":")) if rank_payload is not None else None
            cur.execute(
                "INSERT INTO berth_commits ("
                "batch_id, epoch_version, status, active_count, isolated_count, canonical_digest, "
                "grad_sum_json, weights_json, created_at_s, loss_sum_q, score_sum_q, rank_payload_json"
                ") VALUES (?, ?, 'COMMITTED', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id, merged.epoch_version, merged.gradient_accum.active_count,
                    isolated_count, merged.canonical_digest, grad_json, weights_json, now,
                    merged.gradient_accum.loss_sum_q, merged.gradient_accum.score_sum_q, payload_json,
                ),
            )
            top_entries = [entry.to_dict() for entry in merged.ranked_roster[:top_k]]
            cur.execute(
                "INSERT INTO roster_snapshots (batch_id, epoch_version, step_index, canonical_digest, "
                "top_roster_json, weights_json, created_at_s) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id, merged.epoch_version, weights.step_index,
                    merged.canonical_digest, json.dumps(top_entries), weights_json, now,
                ),
            )
            cur.execute(
                "DELETE FROM roster_snapshots WHERE snapshot_id NOT IN "
                "(SELECT snapshot_id FROM roster_snapshots ORDER BY snapshot_id DESC LIMIT ?)",
                (self._max_snapshots,),
            )
            created = cur.execute(
                "SELECT * FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (batch_id, merged.epoch_version),
            ).fetchone()
            return self._row_to_commit(created), False

    def get_commit(self, batch_id: str, epoch_version: int) -> BerthCommitRecord:
        """Fetch one ledger commit by its composite primary key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (batch_id, epoch_version),
            ).fetchone()
            if row is None:
                raise KeyError(f"Commit ({batch_id}, epoch={epoch_version}) not found")
            return self._row_to_commit(row)

    def retract_commit(self, batch_id: str, epoch_version: int, updated_digest: str) -> BerthCommitRecord:
        """Mark a committed roster batch as RETRACTED after late-schedule cancellation."""
        with self._immediate_tx() as cur:
            if cur.execute(
                "SELECT 1 FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (batch_id, epoch_version),
            ).fetchone() is None:
                raise KeyError(f"Commit ({batch_id}, epoch={epoch_version}) not found")
            cur.execute(
                "UPDATE berth_commits SET status = 'RETRACTED', canonical_digest = ? "
                "WHERE batch_id = ? AND epoch_version = ?",
                (updated_digest, batch_id, epoch_version),
            )
            updated = cur.execute(
                "SELECT * FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (batch_id, epoch_version),
            ).fetchone()
            return self._row_to_commit(updated)

    def apply_withdrawal(self, withdrawal: WithdrawalRecord, updated_digest: str, now_s: int) -> BerthCommitRecord:
        """Atomically transition one commit to RETRACTED and append its durable withdrawal receipt."""
        with self._immediate_tx() as cur:
            row = cur.execute(
                "SELECT status FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (withdrawal.batch_id, withdrawal.epoch_version),
            ).fetchone()
            if row is None:
                raise KeyError(
                    f"Commit ({withdrawal.batch_id}, epoch={withdrawal.epoch_version}) not found"
                )
            if str(row["status"]) == "VOIDED":
                raise CommitStateConflictError(
                    f"Batch {withdrawal.batch_id} was voided by an epoch rollback and cannot be withdrawn"
                )
            if str(row["status"]) == "RETRACTED":
                raise CommitStateConflictError(
                    f"Batch {withdrawal.batch_id} is already retracted"
                )
            cur.execute(
                "UPDATE berth_commits SET status = 'RETRACTED', canonical_digest = ?, "
                "withdrawn_at_s = ?, withdrawal_id = ? "
                "WHERE batch_id = ? AND epoch_version = ?",
                (updated_digest, int(now_s), withdrawal.withdrawal_id,
                 withdrawal.batch_id, withdrawal.epoch_version),
            )
            cur.execute(
                "INSERT INTO withdrawal_records (withdrawal_id, batch_id, epoch_version, reason, "
                "requested_by, created_at_s, before_status, before_digest, after_digest, "
                "removed_active_count, remaining_active_count, conclusion, report_digest, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    withdrawal.withdrawal_id, withdrawal.batch_id, withdrawal.epoch_version,
                    withdrawal.reason, withdrawal.requested_by, withdrawal.created_at_s,
                    withdrawal.before_status, withdrawal.before_digest, withdrawal.after_digest,
                    withdrawal.removed_active_count, withdrawal.remaining_active_count,
                    withdrawal.conclusion, withdrawal.report_digest,
                    json.dumps(withdrawal.payload, sort_keys=True, separators=(",", ":")),
                ),
            )
            updated = cur.execute(
                "SELECT * FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (withdrawal.batch_id, withdrawal.epoch_version),
            ).fetchone()
            return self._row_to_commit(updated)

    def get_withdrawal(self, withdrawal_id: str) -> WithdrawalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM withdrawal_records WHERE withdrawal_id = ?", (withdrawal_id,)
            ).fetchone()
            return None if row is None else self._row_to_withdrawal(row)

    def get_withdrawal_by_batch(self, batch_id: str, epoch_version: int) -> WithdrawalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM withdrawal_records WHERE batch_id = ? AND epoch_version = ? "
                "ORDER BY created_at_s DESC, rowid DESC LIMIT 1",
                (batch_id, epoch_version),
            ).fetchone()
            return None if row is None else self._row_to_withdrawal(row)

    def list_withdrawals(self, limit: int = 200) -> tuple[WithdrawalRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM withdrawal_records ORDER BY created_at_s DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
            return tuple(self._row_to_withdrawal(r) for r in rows)

    def rollback_epoch(self, target_version: int, expected_rev: int | None = None) -> RollbackReceipt:
        """Atomically reactivate an earlier epoch and mark every later COMMITTED batch VOIDED."""
        now_s = int(time.time())
        void_reason = f"epoch_rollback_to_{target_version}"
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT epoch_version, rev FROM pilot_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active is None:
                raise RuntimeError("No active epoch found")
            if expected_rev is not None and int(active["rev"]) != expected_rev:
                raise VersionConflictError(f"Rollback conflict: expected rev {expected_rev}, active is {active['rev']}")
            if cur.execute("SELECT 1 FROM pilot_epochs WHERE epoch_version = ?", (target_version,)).fetchone() is None:
                raise KeyError(f"Target rollback epoch {target_version} does not exist")
            prev_version = int(active["epoch_version"])
            new_rev = int(active["rev"]) + 1

            pending = cur.execute(
                "SELECT batch_id, epoch_version FROM berth_commits "
                "WHERE epoch_version > ? AND status = 'COMMITTED' ORDER BY rowid",
                (target_version,),
            ).fetchall()
            voided_ids = tuple(str(r["batch_id"]) for r in pending)
            voided_epochs = tuple(int(r["epoch_version"]) for r in pending)

            cur.execute("UPDATE pilot_epochs SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE pilot_epochs SET is_active = 1, rev = ? WHERE epoch_version = ?", (new_rev, target_version))
            cur.execute(
                "UPDATE berth_commits SET status = 'VOIDED', voided_at_s = ?, void_reason = ? "
                "WHERE epoch_version > ? AND status = 'COMMITTED'",
                (now_s, void_reason, target_version),
            )
            inv_cnt = int(cur.rowcount) if cur.rowcount is not None and cur.rowcount >= 0 else len(voided_ids)
            return RollbackReceipt(
                previous_version=prev_version, target_version=target_version, new_rev=new_rev,
                invalidated_commits=inv_cnt, voided_batch_ids=voided_ids, voided_batch_epochs=voided_epochs,
            )

    def latest_snapshot(self, epoch_version: int | None = None) -> RosterSnapshot | None:
        with self._lock:
            if epoch_version is None:
                row = self._conn.execute("SELECT * FROM roster_snapshots ORDER BY snapshot_id DESC LIMIT 1").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM roster_snapshots WHERE epoch_version = ? ORDER BY snapshot_id DESC LIMIT 1",
                    (epoch_version,),
                ).fetchone()
            return None if row is None else self._row_to_snapshot(row)

    def list_snapshots(self) -> tuple[RosterSnapshot, ...]:
        """Return all checkpoint rows in insertion order (the table itself is count-bounded)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM roster_snapshots ORDER BY snapshot_id ASC"
            ).fetchall()
            return tuple(self._row_to_snapshot(r) for r in rows)

    def delete_snapshots(self, snapshot_ids: Sequence[int]) -> int:
        """Delete the given checkpoint ids in one transaction; return the number removed."""
        ids = tuple(int(i) for i in snapshot_ids)
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._immediate_tx() as cur:
            cur.execute(f"DELETE FROM roster_snapshots WHERE snapshot_id IN ({placeholders})", ids)
            return int(cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(ids))

    def list_commits(self, limit: int = 32) -> tuple[BerthCommitRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM berth_commits ORDER BY created_at_s DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
            return tuple(self._row_to_commit(r) for r in rows)

    def list_all_commits(self) -> tuple[BerthCommitRecord, ...]:
        """Return every ledger row in durable insertion order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM berth_commits ORDER BY rowid ASC"
            ).fetchall()
            return tuple(self._row_to_commit(r) for r in rows)

    def list_effective_commits(self, epoch_version: int) -> tuple[BerthCommitRecord, ...]:
        """Return COMMITTED batches of one epoch in submission order (the recompute input set)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM berth_commits WHERE epoch_version = ? AND status = 'COMMITTED' ORDER BY rowid ASC",
                (epoch_version,),
            ).fetchall()
            return tuple(self._row_to_commit(r) for r in rows)

    def list_commits_by_status(self, status: str) -> tuple[BerthCommitRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM berth_commits WHERE status = ? ORDER BY rowid ASC", (status,)
            ).fetchall()
            return tuple(self._row_to_commit(r) for r in rows)

    def iter_inventory_payloads(
        self,
        epoch_version: int | None = None,
        status: str = "COMMITTED",
    ) -> Iterator[dict[str, Any]]:
        """Stream commit rank payloads one row at a time for bounded-memory channel inventory."""
        with self._lock:
            if epoch_version is None:
                cur = self._conn.execute(
                    "SELECT batch_id, epoch_version, created_at_s, rank_payload_json "
                    "FROM berth_commits WHERE status = ? AND rank_payload_json IS NOT NULL ORDER BY rowid ASC",
                    (status,),
                )
            else:
                cur = self._conn.execute(
                    "SELECT batch_id, epoch_version, created_at_s, rank_payload_json "
                    "FROM berth_commits WHERE status = ? AND epoch_version = ? "
                    "AND rank_payload_json IS NOT NULL ORDER BY rowid ASC",
                    (status, epoch_version),
                )
            try:
                for row in cur:
                    yield {
                        "batch_id": str(row["batch_id"]),
                        "epoch_version": int(row["epoch_version"]),
                        "created_at_s": int(row["created_at_s"]),
                        "payload": json.loads(row["rank_payload_json"]),
                    }
            finally:
                cur.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # Operational alias for the retention purge path.
    purge_snapshots = delete_snapshots

    def __enter__(self) -> PilotEpochStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
