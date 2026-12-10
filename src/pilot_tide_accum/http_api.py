"""Pure-stdlib ThreadingHTTPServer and testable router for the pilotage HTTP API."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from pilot_tide_accum.orchestrator import PilotTideOrchestrator
from pilot_tide_accum.pilot_epoch_store import CommitStateConflictError, VersionConflictError

API_PREFIX = "/api/v1/pilotage"
_ROSTER_ACTION_RE = re.compile(rf"^{re.escape(API_PREFIX)}/rosters/(?P<batch_id>[^/]+)/(?P<action>withdraw|retract)$")
_ROSTER_ITEM_RE = re.compile(rf"^{re.escape(API_PREFIX)}/rosters/(?P<batch_id>[^/]+)$")

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active tidal epoch"},
    {"method": "GET", "path": "/routes", "description": "List available pilotage HTTP endpoints"},
    {
        "method": "POST",
        "path": "/api/v1/pilotage/rosters",
        "description": "Submit a tidal berth roster candidate batch for quantized rank accumulation",
    },
    {
        "method": "POST",
        "path": "/api/v1/pilotage/withdraw",
        "description": "Withdraw a late-rescheduled batch/shard and recompute remaining ranking and weights",
    },
    {
        "method": "POST",
        "path": "/api/v1/pilotage/retract",
        "description": "Alias of /withdraw for late shard retraction",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/state",
        "description": "Inspect active tidal epoch rule, feature weights, and latest checkpoint",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/audit",
        "description": "Query epoch history, idempotent commit ledger, void markers, and squall alerts",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/reconcile",
        "description": "Ledger reconciliation with voided-batch marking, withdrawal conclusions, and retention basis",
    },
    {
        "method": "POST",
        "path": "/api/v1/pilotage/reconcile",
        "description": "Run reconciliation (optionally applying snapshot retention) with a JSON body",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/inventory",
        "description": "Streaming multi-channel inventory with elapsed time and peak memory metrics",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/channels/inventory",
        "description": "Alias of /inventory: streaming per-navigation-channel inventory",
    },
    {
        "method": "DELETE",
        "path": "/api/v1/pilotage/rosters/<batch_id>",
        "description": "Withdraw one committed roster batch/shard via RESTful DELETE",
    },
    {
        "method": "GET",
        "path": "/api/v1/pilotage/retention",
        "description": "Old leaderboard retention horizon and per-snapshot keep/delete basis",
    },
    {
        "method": "POST",
        "path": "/api/v1/pilotage/retention",
        "description": "Plan or apply old leaderboard retention policy",
    },
    {
        "method": "POST",
        "path": "/api/v1/pilotage/rollback",
        "description": "Atomically roll back active tidal rule epoch and mark later batches VOIDED",
    },
)

_WITHDRAW_PATHS = {
    f"{API_PREFIX}/withdraw",
    f"{API_PREFIX}/retract",
    f"{API_PREFIX}/rosters/withdraw",
    f"{API_PREFIX}/rosters/retract",
}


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

    @staticmethod
    def _query_int(query: dict[str, list[str]], key: str) -> int | None:
        raw = query.get(key, [None])[0]
        if raw is None or str(raw).strip() == "":
            return None
        return int(raw)

    @staticmethod
    def _query_bool(query: dict[str, list[str]], key: str, default: bool = False) -> bool:
        raw = query.get(key, [None])[0]
        if raw is None:
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "on", "apply"}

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

        known_paths = {entry["path"] for entry in ROUTE_TABLE} | _WITHDRAW_PATHS
        action_match = _ROSTER_ACTION_RE.match(path)
        roster_item_match = _ROSTER_ITEM_RE.match(path)
        if path not in known_paths and action_match is None and roster_item_match is None:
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

            if path == f"{API_PREFIX}/state":
                if upper_method != "GET":
                    return 405, {"error": "method_not_allowed", "allowed": ["GET"]}
                return 200, self._orchestrator.get_state()

            if path == f"{API_PREFIX}/audit":
                if upper_method != "GET":
                    return 405, {"error": "method_not_allowed", "allowed": ["GET"]}
                limit_raw = query.get("limit", ["20"])[0]
                limit = max(1, min(200, int(limit_raw)))
                return 200, self._orchestrator.get_audit(limit=limit)

            if path == f"{API_PREFIX}/rosters":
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

            if roster_item_match is not None and path != f"{API_PREFIX}/rosters":
                item_batch = roster_item_match.group("batch_id")
                if upper_method == "DELETE":
                    result = self._orchestrator.withdraw_batch(batch_id=item_batch)
                    return 200, result
                # Item-shaped paths that are not withdrawal aliases only support DELETE.
                if path not in _WITHDRAW_PATHS and action_match is None:
                    return 405, {"error": "method_not_allowed", "allowed": ["DELETE"]}

            if path in _WITHDRAW_PATHS or action_match is not None:
                if upper_method != "POST":
                    return 405, {"error": "method_not_allowed", "allowed": ["POST"]}
                payload = self._decode_json_body(body)
                if action_match is not None:
                    batch_id = action_match.group("batch_id")
                    payload.setdefault("batch_id", batch_id)
                batch_id = str(payload.get("batch_id", "")).strip()
                if not batch_id:
                    return 400, {
                        "error": "invalid_request",
                        "detail": "Payload requires non-empty 'batch_id' (or use /rosters/<batch_id>/withdraw)",
                    }
                epoch_value = payload.get("epoch_version", payload.get("epoch"))
                epoch_version = None if epoch_value is None else int(epoch_value)
                result = self._orchestrator.withdraw_batch(
                    batch_id=batch_id,
                    epoch_version=epoch_version,
                    reason=str(payload.get("reason", "")),
                    requested_by=str(payload.get("requested_by", payload.get("operator", ""))),
                    withdrawal_id=(
                        None if payload.get("withdrawal_id") is None
                        else str(payload.get("withdrawal_id"))
                    ),
                    now_s=(None if payload.get("now_s") is None else int(payload["now_s"])),
                )
                return 200, result

            if path == f"{API_PREFIX}/reconcile":
                if upper_method not in {"GET", "POST"}:
                    return 405, {"error": "method_not_allowed", "allowed": ["GET", "POST"]}
                payload = self._decode_json_body(body) if upper_method == "POST" else {}
                withdrawal_id = payload.get("withdrawal_id") or query.get("withdrawal_id", [None])[0]
                batch_id = payload.get("batch_id") or query.get("batch_id", [None])[0]
                epoch_raw = payload.get("epoch_version", payload.get("epoch"))
                if epoch_raw is None:
                    epoch_raw = query.get("epoch_version", query.get("epoch", [None]))[0]
                epoch_version = None if epoch_raw is None or str(epoch_raw) == "" else int(epoch_raw)
                now_raw = payload.get("now_s")
                if now_raw is None:
                    now_raw = query.get("now_s", [None])[0]
                now_s = None if now_raw is None or str(now_raw) == "" else int(now_raw)
                apply_retention = bool(payload.get("apply_retention", payload.get("apply", False)))
                if not apply_retention:
                    apply_retention = self._query_bool(query, "apply_retention", self._query_bool(query, "apply"))
                window_raw = payload.get("retention_seconds", payload.get("review_window_s"))
                if window_raw is None:
                    window_raw = query.get("retention_seconds", query.get("review_window_s", [None]))[0]
                retention_seconds = None if window_raw is None or str(window_raw) == "" else int(window_raw)
                report = self._orchestrator.reconcile(
                    withdrawal_id=str(withdrawal_id) if withdrawal_id else None,
                    batch_id=str(batch_id) if batch_id else None,
                    epoch_version=epoch_version,
                    now_s=now_s,
                    apply_retention=apply_retention,
                    retention_seconds=retention_seconds,
                )
                return 200, report

            if path in (f"{API_PREFIX}/inventory", f"{API_PREFIX}/channels/inventory"):
                if upper_method not in {"GET", "POST"}:
                    return 405, {"error": "method_not_allowed", "allowed": ["GET", "POST"]}
                payload = self._decode_json_body(body) if upper_method == "POST" else {}
                epoch_raw = payload.get("epoch_version", payload.get("epoch")) or query.get(
                    "epoch_version", query.get("epoch", [None])
                )[0]
                epoch_version = None if epoch_raw is None or str(epoch_raw) == "" else int(epoch_raw)
                return 200, self._orchestrator.inventory_channels(epoch_version=epoch_version)

            if path == f"{API_PREFIX}/retention":
                if upper_method not in {"GET", "POST"}:
                    return 405, {"error": "method_not_allowed", "allowed": ["GET", "POST"]}
                payload = self._decode_json_body(body) if upper_method == "POST" else {}
                now_raw = payload.get("now_s") or query.get("now_s", [None])[0]
                now_s = None if now_raw is None or str(now_raw) == "" else int(now_raw)
                window_raw = payload.get("review_window_s", payload.get("retention_seconds"))
                if window_raw is None:
                    window_raw = query.get("review_window_s", query.get("retention_seconds", [None]))[0]
                window = None if window_raw is None or str(window_raw) == "" else int(window_raw)
                floor_raw = payload.get("keep_recent_count") or query.get("keep_recent", [None])[0]
                keep_recent = None if floor_raw is None or str(floor_raw) == "" else int(floor_raw)
                apply = bool(payload.get("apply", payload.get("apply_retention", False)))
                if not apply:
                    apply = self._query_bool(query, "apply", self._query_bool(query, "apply_retention"))
                return 200, self._orchestrator.plan_snapshot_retention(
                    now_s=now_s, review_window_s=window, apply=apply, keep_recent_count=keep_recent
                )

            if path == f"{API_PREFIX}/rollback":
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
        except CommitStateConflictError as exc:
            return 409, {"error": "batch_state_conflict", "detail": str(exc)}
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

        def do_DELETE(self) -> None:  # noqa: N802
            self._handle("DELETE")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

    return ThreadingHTTPServer((host, port), _PilotageHandler)
