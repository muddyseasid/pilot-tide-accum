"""Command-line interface for demo, streaming benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from pilot_tide_accum.http_api import build_http_server
from pilot_tide_accum.orchestrator import PilotTideOrchestrator
from pilot_tide_accum.tide_order_bench import SyntheticBatchSpec


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pilot-tide-accum",
        description="Port pilotage tidal berthing micro-batch rank accumulation and parity CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run full tidal berthing pipeline on synthetic schedules")
    demo_p.add_argument("--items", type=int, default=32, help="Number of active vessel candidates")
    demo_p.add_argument("--micro-batch", type=int, default=8, help="Micro-batch partition size")
    demo_p.add_argument("--seed", type=int, default=9919, help="Deterministic RNG seed")
    demo_p.add_argument("--db", type=str, default=":memory:", help="SQLite path or :memory:")

    bench_p = sub.add_parser("bench", help="Run O(N) streaming throughput and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Total streaming candidates")
    bench_p.add_argument("--batches", type=int, default=10, help="Target batch count")
    bench_p.add_argument("--seed", type=int, default=9919, help="Deterministic RNG seed")

    replay_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, late retraction, optimistic lock, and epoch rollback",
    )
    replay_p.add_argument("--seed", type=int, default=9919, help="Deterministic RNG seed")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db",
        type=str,
        default=os.environ.get("PILOT_TIDE_DB", ":memory:"),
        help="SQLite database file path or :memory:",
    )

    withdraw_p = sub.add_parser("withdraw", help="Withdraw a late-rescheduled batch/shard")
    withdraw_p.add_argument("--batch-id", required=True, help="Committed batch id to withdraw")
    withdraw_p.add_argument("--epoch", type=int, default=None, help="Epoch version (default: active)")
    withdraw_p.add_argument("--reason", type=str, default="schedule-reschedule", help="Withdrawal reason")
    withdraw_p.add_argument("--requested-by", type=str, default="duty-officer", help="Operator identity")
    withdraw_p.add_argument("--withdrawal-id", type=str, default=None, help="Optional stable withdrawal id")
    withdraw_p.add_argument("--now", type=int, default=None, help="Override clock seconds (tests/replay)")
    withdraw_p.add_argument("--db", type=str, default=os.environ.get("PILOT_TIDE_DB", ":memory:"))

    reconcile_p = sub.add_parser("reconcile", help="Ledger reconciliation with void markers and retention basis")
    reconcile_p.add_argument("--withdrawal-id", type=str, default=None)
    reconcile_p.add_argument("--batch-id", type=str, default=None)
    reconcile_p.add_argument("--epoch", type=int, default=None)
    reconcile_p.add_argument("--now", type=int, default=None)
    reconcile_p.add_argument("--retention-seconds", type=int, default=None)
    reconcile_p.add_argument("--apply-retention", action="store_true", help="Delete expired snapshots")
    reconcile_p.add_argument("--db", type=str, default=os.environ.get("PILOT_TIDE_DB", ":memory:"))

    inventory_p = sub.add_parser("inventory", help="Streaming multi-channel inventory with memory metrics")
    inventory_p.add_argument("--epoch", type=int, default=None)
    inventory_p.add_argument("--db", type=str, default=os.environ.get("PILOT_TIDE_DB", ":memory:"))

    retention_p = sub.add_parser("retention", help="Show or apply old leaderboard retention policy")
    retention_p.add_argument("--now", type=int, default=None)
    retention_p.add_argument("--review-window-seconds", type=int, default=None)
    retention_p.add_argument("--apply", action="store_true", help="Actually delete expired snapshots")
    retention_p.add_argument("--db", type=str, default=os.environ.get("PILOT_TIDE_DB", ":memory:"))
    return parser


def run_demo_command(items: int, micro_batch: int, seed: int, db_path: str) -> dict[str, object]:
    """Execute end-to-end synthetic roster submission plus five-mode parity verification."""
    orch = PilotTideOrchestrator(db_path=db_path)
    try:
        spec = SyntheticBatchSpec(active_count=max(4, items), seed=seed)
        raw = orch.benchmarker.generate_synthetic_candidates(spec)
        submit_res = orch.submit_roster_batch(
            batch_id=f"demo-tide-{seed}",
            raw_candidates=raw,
            micro_batch_size=max(1, micro_batch),
        )
        parity = orch.benchmarker.run_five_way_parity(raw, micro_batch_size=max(1, micro_batch))
        state = orch.get_state()
        return {
            "mode": "demo",
            "active_epoch_version": state["active_epoch"]["epoch_version"],
            "watermark_epoch_s": state["active_epoch"]["watermark_epoch_s"],
            "active_count": submit_res["active_count"],
            "masked_count": submit_res["masked_count"],
            "fenced_future": submit_res["fenced_future"],
            "isolated_count": submit_res["isolated_count"],
            "checkpoint_digest": submit_res["canonical_digest"],
            "batch_parity_passed": parity.passed,
            "batch_parity_max_delta": parity.max_overall_delta,
            "weights": submit_res["weights"],
            "top_roster": submit_res["top_roster"][:3],
        }
    finally:
        orch.close()


def run_bench_command(items: int, batches: int, seed: int) -> dict[str, object]:
    """Execute O(N) streaming throughput and tracemalloc peak memory benchmark."""
    orch = PilotTideOrchestrator(db_path=":memory:")
    try:
        safe_batches = max(1, batches)
        batch_size = max(1, (max(1, items) + safe_batches - 1) // safe_batches)
        metrics = orch.benchmarker.run_streaming_benchmark(
            total_items=max(1, items),
            batch_size=batch_size,
            seed=seed,
        )
        return {"mode": "bench", "metrics": metrics.to_dict()}
    finally:
        orch.close()


def run_fault_replay_command(seed: int) -> dict[str, object]:
    """Execute fault-replay parity, late retraction, lock conflict, and rollback checks."""
    orch = PilotTideOrchestrator(db_path=":memory:")
    try:
        report = orch.run_fault_replay(seed=seed)
        return {"mode": "fault-replay", **report}
    finally:
        orch.close()


def run_withdraw_command(
    db_path: str, batch_id: str, epoch: int | None, reason: str,
    requested_by: str, withdrawal_id: str | None, now_s: int | None,
) -> dict[str, object]:
    """Withdraw one old batch/shard and print its restart-stable reconciliation receipt."""
    orch = PilotTideOrchestrator(db_path=db_path)
    try:
        return orch.withdraw_batch(
            batch_id=batch_id, epoch_version=epoch, reason=reason,
            requested_by=requested_by, withdrawal_id=withdrawal_id, now_s=now_s,
        )
    finally:
        orch.close()


def run_reconcile_command(
    db_path: str, withdrawal_id: str | None, batch_id: str | None, epoch: int | None,
    now_s: int | None, retention_seconds: int | None, apply_retention: bool,
) -> dict[str, object]:
    """Run the deterministic ledger reconciliation report."""
    orch = PilotTideOrchestrator(db_path=db_path)
    try:
        return orch.reconcile(
            withdrawal_id=withdrawal_id, batch_id=batch_id, epoch_version=epoch,
            now_s=now_s, apply_retention=apply_retention, retention_seconds=retention_seconds,
        )
    finally:
        orch.close()


def run_inventory_command(db_path: str, epoch: int | None) -> dict[str, object]:
    """Run the streaming multi-channel inventory scan."""
    orch = PilotTideOrchestrator(db_path=db_path)
    try:
        return orch.inventory_channels(epoch_version=epoch)
    finally:
        orch.close()


def run_retention_command(db_path: str, now_s: int | None, review_window_s: int | None, apply: bool) -> dict[str, object]:
    """Plan or apply the old-leaderboard retention policy with its basis."""
    orch = PilotTideOrchestrator(db_path=db_path)
    try:
        return orch.plan_snapshot_retention(now_s=now_s, review_window_s=review_window_s, apply=apply)
    finally:
        orch.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning POSIX exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo_command(args.items, args.micro_batch, args.seed, args.db)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["batch_parity_passed"] else 1

    if args.command == "bench":
        payload = run_bench_command(args.items, args.batches, args.seed)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        payload = run_fault_replay_command(args.seed)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["passed"] else 1

    if args.command == "withdraw":
        payload = run_withdraw_command(
            db_path=args.db, batch_id=args.batch_id, epoch=args.epoch,
            reason=args.reason, requested_by=args.requested_by,
            withdrawal_id=args.withdrawal_id, now_s=args.now,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload.get("conclusion") == "MATCHED" else 1

    if args.command == "reconcile":
        payload = run_reconcile_command(
            db_path=args.db, withdrawal_id=args.withdrawal_id, batch_id=args.batch_id,
            epoch=args.epoch, now_s=args.now, retention_seconds=args.retention_seconds,
            apply_retention=args.apply_retention,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload.get("consistent") else 1

    if args.command == "inventory":
        payload = run_inventory_command(db_path=args.db, epoch=args.epoch)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "retention":
        payload = run_retention_command(
            db_path=args.db, now_s=args.now,
            review_window_s=args.review_window_seconds, apply=args.apply,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "serve":
        orch = PilotTideOrchestrator(db_path=args.db)
        server = build_http_server(args.host, args.port, orch)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            orch.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
