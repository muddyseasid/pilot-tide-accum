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
