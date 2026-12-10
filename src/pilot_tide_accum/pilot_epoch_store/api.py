"""SQLite WAL store for tidal rule epochs, idempotent batch commits, and rollback."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterator

from pilot_tide_accum.channel_rank_merge.types import MergedRankResult
from pilot_tide_accum.pilot_epoch_store.types import (
    BerthCommitRecord,
    PilotEpochRule,
    RollbackReceipt,
    RosterSnapshot,
    VersionConflictError,
)
from pilot_tide_accum.roster_weight_step.types import FeatureWeights

_SCHEMA_STMTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS pilot_epochs ("
    "epoch_version INTEGER PRIMARY KEY, rev INTEGER NOT NULL, watermark_epoch_s INTEGER NOT NULL, "
    "max_gust_knots REAL NOT NULL, max_tide_drift_m REAL NOT NULL, learning_rate REAL NOT NULL, "
    "max_grad_norm REAL NOT NULL, closed_sectors_json TEXT NOT NULL, is_active INTEGER NOT NULL, "
    "notes TEXT NOT NULL DEFAULT '')",
    "CREATE TABLE IF NOT EXISTS berth_commits ("
    "batch_id TEXT NOT NULL, epoch_version INTEGER NOT NULL, status TEXT NOT NULL, "
    "active_count INTEGER NOT NULL, isolated_count INTEGER NOT NULL, canonical_digest TEXT NOT NULL, "
    "grad_sum_json TEXT NOT NULL, weights_json TEXT NOT NULL, created_at_s INTEGER NOT NULL, "
    "PRIMARY KEY (batch_id, epoch_version))",
    "CREATE TABLE IF NOT EXISTS roster_snapshots ("
    "snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, epoch_version INTEGER NOT NULL, "
    "step_index INTEGER NOT NULL, canonical_digest TEXT NOT NULL, top_roster_json TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, created_at_s INTEGER NOT NULL)",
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

    def _initialize_schema(self) -> None:
        with self._immediate_tx() as cur:
            for stmt in _SCHEMA_STMTS:
                cur.execute(stmt)
            if cur.execute("SELECT COUNT(*) FROM pilot_epochs").fetchone()[0] == 0:
                cur.execute(
                    "INSERT INTO pilot_epochs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (1, 1, 1_760_000_000, 32.0, 0.85, 0.05, 2.5, "[]", 1, "Baseline tidal schedule"),
                )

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
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> BerthCommitRecord:
        g = json.loads(row["grad_sum_json"])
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
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> RosterSnapshot:
        return RosterSnapshot(
            snapshot_id=int(row["snapshot_id"]),
            batch_id=str(row["batch_id"]),
            epoch_version=int(row["epoch_version"]),
            step_index=int(row["step_index"]),
            canonical_digest=str(row["canonical_digest"]),
            top_roster=tuple(json.loads(row["top_roster_json"])),
            weights=FeatureWeights.from_dict(json.loads(row["weights_json"])),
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

    def publish_epoch(self, rule: PilotEpochRule, expected_active_rev: int | None = None) -> PilotEpochRule:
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
            cur.execute(
                "INSERT INTO pilot_epochs VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    rule.epoch_version, next_rev, rule.watermark_epoch_s, rule.max_gust_knots,
                    rule.max_tide_drift_m, rule.learning_rate, rule.max_grad_norm,
                    json.dumps(list(rule.closed_sectors)), rule.notes,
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
    ) -> tuple[BerthCommitRecord, bool]:
        """Idempotently persist a roster batch commit and bounded rolling snapshot."""
        now_s = int(time.time())
        with self._immediate_tx() as cur:
            existing = cur.execute(
                "SELECT * FROM berth_commits WHERE batch_id = ? AND epoch_version = ?",
                (batch_id, merged.epoch_version),
            ).fetchone()
            if existing is not None:
                return self._row_to_commit(existing), True

            grad_json = json.dumps(list(merged.gradient_accum.grad_sum_q))
            weights_json = json.dumps(weights.to_dict(), sort_keys=True)
            cur.execute(
                "INSERT INTO berth_commits VALUES (?, ?, 'COMMITTED', ?, ?, ?, ?, ?, ?)",
                (
                    batch_id, merged.epoch_version, merged.gradient_accum.active_count,
                    isolated_count, merged.canonical_digest, grad_json, weights_json, now_s,
                ),
            )
            top_entries = [entry.to_dict() for entry in merged.ranked_roster[:top_k]]
            cur.execute(
                "INSERT INTO roster_snapshots (batch_id, epoch_version, step_index, canonical_digest, "
                "top_roster_json, weights_json, created_at_s) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id, merged.epoch_version, weights.step_index,
                    merged.canonical_digest, json.dumps(top_entries), weights_json, now_s,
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

    def rollback_epoch(self, target_version: int, expected_rev: int | None = None) -> RollbackReceipt:
        """Atomically reactivate an earlier tidal rule epoch with optimistic lock verification."""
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
            cur.execute("UPDATE pilot_epochs SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE pilot_epochs SET is_active = 1, rev = ? WHERE epoch_version = ?", (new_rev, target_version))
            inv_cnt = int(
                cur.execute(
                    "SELECT COUNT(*) FROM berth_commits WHERE epoch_version > ? AND status = 'COMMITTED'",
                    (target_version,),
                ).fetchone()[0]
            )
            return RollbackReceipt(prev_version, target_version, new_rev, inv_cnt)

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

    def list_commits(self, limit: int = 32) -> tuple[BerthCommitRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM berth_commits ORDER BY created_at_s DESC, batch_id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
            return tuple(self._row_to_commit(r) for r in rows)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> PilotEpochStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
