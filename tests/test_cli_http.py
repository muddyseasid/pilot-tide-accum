"""End-to-end tests for CLI subcommands and pure-stdlib HTTP API routing."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from pilot_tide_accum.cli import main as cli_main
from pilot_tide_accum.http_api import PilotageRouter, build_http_server
from pilot_tide_accum.orchestrator import PilotTideOrchestrator
from pilot_tide_accum.tide_order_bench import SyntheticBatchSpec


class TestCliAndHttpApi(unittest.TestCase):
    """Verifies CLI demo/bench/fault-replay and HTTP /healthz, /routes, domain endpoints, and 404."""

    def test_cli_demo_returns_structured_parity_summary(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo", "--items", "16", "--micro-batch", "4", "--seed", "9919"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertTrue(payload["batch_parity_passed"])
        self.assertLessEqual(payload["batch_parity_max_delta"], 1e-12)
        self.assertEqual(payload["active_epoch_version"], 1)

    def test_cli_bench_outputs_throughput_and_memory_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "100", "--batches", "5", "--seed", "9919"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "bench")
        self.assertEqual(payload["metrics"]["total_items"], 100)
        self.assertGreater(payload["metrics"]["items_per_sec"], 0.0)
        self.assertGreater(payload["metrics"]["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_and_fuzz_alias_pass(self) -> None:
        for cmd in ("fault-replay", "fuzz"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli_main([cmd, "--seed", "9919"])
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["late_retraction"]["max_grad_delta"], 0.0)
            self.assertTrue(payload["version_and_idempotency"]["optimistic_lock_enforced"])

    def test_http_healthz_routes_and_unknown_404(self) -> None:
        orch = PilotTideOrchestrator(db_path=":memory:")
        try:
            router = PilotageRouter(orch)
            status_h, health = router.dispatch("GET", "/healthz")
            self.assertEqual(status_h, 200)
            self.assertEqual(health["status"], "ok")

            status_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/pilotage/rosters", paths)
            self.assertIn("/api/v1/pilotage/state", paths)
            self.assertIn("/api/v1/pilotage/audit", paths)
            self.assertIn("/api/v1/pilotage/rollback", paths)

            status_404, err = router.dispatch("GET", "/api/v1/pilotage/nonexistent")
            self.assertEqual(status_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            orch.close()

    def test_http_roster_submit_state_and_audit_flow(self) -> None:
        orch = PilotTideOrchestrator(db_path=":memory:")
        try:
            router = PilotageRouter(orch)
            raw = orch.benchmarker.generate_synthetic_candidates(SyntheticBatchSpec(active_count=12, seed=99))
            body = json.dumps(
                {
                    "batch_id": "http-b1",
                    "micro_batch_size": 4,
                    "candidates": [c.to_dict() for c in raw],
                }
            ).encode("utf-8")

            s1, res1 = router.dispatch("POST", "/api/v1/pilotage/rosters", body)
            self.assertEqual(s1, 200)
            self.assertFalse(res1["idempotent_replay"])
            self.assertGreater(res1["active_count"], 0)

            s2, res2 = router.dispatch("POST", "/api/v1/pilotage/rosters", body)
            self.assertEqual(s2, 200)
            self.assertTrue(res2["idempotent_replay"])

            s_state, state = router.dispatch("GET", "/api/v1/pilotage/state")
            self.assertEqual(s_state, 200)
            self.assertEqual(state["weights"]["step_index"], 1)
            self.assertIsNotNone(state["latest_snapshot"])

            s_audit, audit = router.dispatch("GET", "/api/v1/pilotage/audit?limit=10")
            self.assertEqual(s_audit, 200)
            self.assertEqual(len(audit["commits"]), 1)
        finally:
            orch.close()

    def test_http_rollback_endpoint_and_conflict_handling(self) -> None:
        orch = PilotTideOrchestrator(db_path=":memory:")
        try:
            router = PilotageRouter(orch)
            v1_rev = orch.store.get_active_epoch().rev
            orch.publish_epoch(
                epoch_version=2,
                watermark_epoch_s=1_760_005_000,
                max_gust_knots=25.0,
                expected_rev=v1_rev,
                notes="Gale warning",
            )
            bad_rb = json.dumps({"target_version": 1, "expected_rev": 999}).encode("utf-8")
            s_conflict, conflict_payload = router.dispatch("POST", "/api/v1/pilotage/rollback", bad_rb)
            self.assertEqual(s_conflict, 409)
            self.assertEqual(conflict_payload["error"], "version_conflict")

            good_rb = json.dumps({"target_version": 1}).encode("utf-8")
            s_ok, ok_payload = router.dispatch("POST", "/api/v1/pilotage/rollback", good_rb)
            self.assertEqual(s_ok, 200)
            self.assertEqual(ok_payload["target_version"], 1)
            self.assertEqual(ok_payload["active_epoch"]["epoch_version"], 1)
        finally:
            orch.close()

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        orch = PilotTideOrchestrator(db_path=":memory:")
        server = build_http_server("127.0.0.1", 0, orch, quiet=True)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            orch.close()


if __name__ == "__main__":
    unittest.main()
