"""Pure-stdlib ThreadingHTTPServer and testable router for the pilotage HTTP API."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from pilot_tide_accum.orchestrator import PilotTideOrchestrator
from pilot_tide_accum.pilot_epoch_store import VersionConflictError

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active tidal epoch"},
    {"method": "GET", "path": "/routes", "description": "List available pilotage HTTP endpoints"},
    {
        "method": "POST",
        "path": "/api/v1/pilotage/rosters",
        "description": "Submit a tidal berth roster candidate batch for quantized rank accumulation",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/state",
        "description": "Inspect active tidal epoch rule, feature weights, and latest checkpoint",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/audit",
        "description": "Query epoch history, idempotent commit ledger, and squall isolation alerts",
    },
    {
        "method": "POST",
        "path": "/api/v1/pilotage/rollback",
        "description": "Atomically roll back active tidal rule epoch and isolate stale accumulators",
    },
)


class PilotageRouter:
    """In-process HTTP request dispatcher decoupled from socket transport for fast testing."""

    def __init__(self, orchestrator: PilotTideOrchestrator) -> None:
        self._orchestrator = orchestrator

    @staticmethod
    def _decode_json_body(body: bytes | None) -> dict[str, Any]:
        if not body:
            return {}
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request payload must be an object")
        return parsed

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP request and return (status_code, json_payload)."""
        parsed_url = urlparse(raw_path)
        path = parsed_url.path.rstrip("/") or "/"
        query = parse_qs(parsed_url.query)
        upper_method = method.upper()

        known_paths = {entry["path"] for entry in ROUTE_TABLE}
        if path not in known_paths:
            return 404, {"error": "not_found", "path": path}

        try:
            if path == "/healthz":
                if upper_method != "GET":
                    return 405, {"error": "method_not_allowed", "allowed": ["GET"]}
                state = self._orchestrator.get_state()
                return 200, {
                    "status": "ok",
                    "service": "pilot-tide-accum",
                    "active_epoch_version": state["active_epoch"]["epoch_version"],
                    "step_index": state["weights"]["step_index"],
                }

            if path == "/routes":
                if upper_method != "GET":
                    return 405, {"error": "method_not_allowed", "allowed": ["GET"]}
                return 200, {"routes": list(ROUTE_TABLE)}

            if path == "/api/v1/pilotage/state":
                if upper_method != "GET":
                    return 405, {"error": "method_not_allowed", "allowed": ["GET"]}
                return 200, self._orchestrator.get_state()

            if path == "/api/v1/pilotage/audit":
                if upper_method != "GET":
                    return 405, {"error": "method_not_allowed", "allowed": ["GET"]}
                limit_raw = query.get("limit", ["20"])[0]
                limit = max(1, min(200, int(limit_raw)))
                return 200, self._orchestrator.get_audit(limit=limit)

            if path == "/api/v1/pilotage/rosters":
                if upper_method != "POST":
                    return 405, {"error": "method_not_allowed", "allowed": ["POST"]}
                payload = self._decode_json_body(body)
                batch_id = str(payload.get("batch_id", "")).strip()
                candidates = payload.get("candidates")
                if not batch_id or not isinstance(candidates, list):
                    return 400, {
                        "error": "invalid_request",
                        "detail": "Payload requires non-empty 'batch_id' and list 'candidates'",
                    }
                micro_size = payload.get("micro_batch_size")
                micro_int = None if micro_size is None else int(micro_size)
                result = self._orchestrator.submit_roster_batch(
                    batch_id=batch_id,
                    raw_candidates=candidates,
                    micro_batch_size=micro_int,
                )
                return 200, result

            if path == "/api/v1/pilotage/rollback":
                if upper_method != "POST":
                    return 405, {"error": "method_not_allowed", "allowed": ["POST"]}
                payload = self._decode_json_body(body)
                if "target_version" not in payload:
                    return 400, {
                        "error": "invalid_request",
                        "detail": "Payload requires integer 'target_version'",
                    }
                target_version = int(payload["target_version"])
                expected_rev = (
                    None if payload.get("expected_rev") is None else int(payload["expected_rev"])
                )
                receipt = self._orchestrator.rollback_epoch(
                    target_version=target_version,
                    expected_rev=expected_rev,
                )
                return 200, receipt

        except VersionConflictError as exc:
            return 409, {"error": "version_conflict", "detail": str(exc)}
        except KeyError as exc:
            return 404, {"error": "resource_not_found", "detail": str(exc)}
        except (TypeError, ValueError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

        return 404, {"error": "not_found", "path": path}


def build_http_server(
    host: str,
    port: int,
    orchestrator: PilotTideOrchestrator,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer backed by PilotageRouter."""
    router = PilotageRouter(orchestrator)

    class _PilotageHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None
            status, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

    return ThreadingHTTPServer((host, port), _PilotageHandler)
