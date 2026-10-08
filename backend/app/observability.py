"""Low-overhead request tracing and Prometheus-compatible service metrics.

The module deliberately has no optional runtime dependency.  It keeps the API
observable in the local Windows deployment while exposing the same scrape
contract that a production Prometheus/OpenTelemetry collector can consume.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = b"x-request-id"
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_DURATION_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
request_id_context: ContextVar[str] = ContextVar("request_id", default="-")
_LOGGER = logging.getLogger("gdsagent.observability")


class JsonLogFormatter(logging.Formatter):
    """Emit one JSON object per line without leaking request bodies."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id_context.get()),
        }
        for key in ("method", "route", "status_code", "duration_ms", "client"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_observability_logging() -> None:
    logger = logging.getLogger("gdsagent.access")
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class ApiMetrics:
    """Thread-safe in-process HTTP RED metrics.

    Counters reset when the API process restarts, which is the expected
    Prometheus process-metric contract. Durable business facts remain in the
    application repositories and are exported separately below.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._durations: Counter[tuple[str, str, float]] = Counter()
        self._duration_sum: Counter[tuple[str, str]] = Counter()
        self._duration_count: Counter[tuple[str, str]] = Counter()
        self._active = 0

    def begin(self) -> None:
        with self._lock:
            self._active += 1

    def end(self, method: str, route: str, status_code: int, duration: float) -> None:
        safe_duration = max(0.0, float(duration))
        with self._lock:
            self._active = max(0, self._active - 1)
            self._requests[(method, route, status_code)] += 1
            self._duration_sum[(method, route)] += safe_duration
            self._duration_count[(method, route)] += 1
            for bucket in _DURATION_BUCKETS:
                if safe_duration <= bucket:
                    self._durations[(method, route, bucket)] += 1

    def render(self) -> str:
        with self._lock:
            requests = dict(self._requests)
            durations = dict(self._durations)
            duration_sum = dict(self._duration_sum)
            duration_count = dict(self._duration_count)
            active = self._active
        lines = [
            "# HELP gdsagent_http_requests_total Total HTTP requests.",
            "# TYPE gdsagent_http_requests_total counter",
        ]
        for (method, route, status), value in sorted(requests.items()):
            lines.append(
                f'gdsagent_http_requests_total{{method="{_escape(method)}",route="{_escape(route)}",status="{status}"}} {value}'
            )
        lines.extend([
            "# HELP gdsagent_http_request_duration_seconds HTTP request latency.",
            "# TYPE gdsagent_http_request_duration_seconds histogram",
        ])
        keys = sorted(duration_count)
        for method, route in keys:
            for bucket in _DURATION_BUCKETS:
                value = durations.get((method, route, bucket), 0)
                lines.append(
                    f'gdsagent_http_request_duration_seconds_bucket{{method="{_escape(method)}",route="{_escape(route)}",le="{bucket:g}"}} {value}'
                )
            count = duration_count[(method, route)]
            lines.append(
                f'gdsagent_http_request_duration_seconds_bucket{{method="{_escape(method)}",route="{_escape(route)}",le="+Inf"}} {count}'
            )
            lines.append(
                f'gdsagent_http_request_duration_seconds_sum{{method="{_escape(method)}",route="{_escape(route)}"}} {duration_sum[(method, route)]:.9f}'
            )
            lines.append(
                f'gdsagent_http_request_duration_seconds_count{{method="{_escape(method)}",route="{_escape(route)}"}} {count}'
            )
        lines.extend([
            "# HELP gdsagent_http_requests_active Requests currently being served.",
            "# TYPE gdsagent_http_requests_active gauge",
            f"gdsagent_http_requests_active {active}",
        ])
        return "\n".join(lines) + "\n"


api_metrics = ApiMetrics()


class ObservabilityMiddleware:
    """Attach a correlation id, access log and bounded-cardinality metrics."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.logger = logging.getLogger("gdsagent.access")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = _request_id(scope)
        token = request_id_context.set(request_id)
        method = str(scope.get("method") or "UNKNOWN")
        started = time.perf_counter()
        status_code = 500
        api_metrics.begin()

        async def send_with_observability(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = list(message.get("headers", []))
                if not any(name.lower() == REQUEST_ID_HEADER for name, _value in headers):
                    headers.append((REQUEST_ID_HEADER, request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        error: BaseException | None = None
        try:
            await self.app(scope, receive, send_with_observability)
        except BaseException as exc:
            error = exc
            raise
        finally:
            duration = time.perf_counter() - started
            route_obj = scope.get("route")
            route = str(getattr(route_obj, "path", None) or "__unmatched__")
            api_metrics.end(method, route, status_code, duration)
            client = scope.get("client")
            extra = {
                "request_id": request_id,
                "method": method,
                "route": route,
                "status_code": status_code,
                "duration_ms": round(duration * 1000, 3),
                "client": client[0] if client else None,
            }
            if error is None:
                self.logger.info("request completed", extra=extra)
            else:
                self.logger.error(
                    "request failed",
                    extra=extra,
                    exc_info=(type(error), error, error.__traceback__),
                )
            request_id_context.reset(token)


def metrics_response() -> PlainTextResponse:
    return PlainTextResponse(
        api_metrics.render() + _domain_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


def _domain_metrics() -> str:
    """Export low-cardinality durable Agent facts at scrape time."""
    try:
        from backend.app.stores import (
            experiment_store,
            training_agent_run_store,
            training_job_store,
        )

        families = {
            "gdsagent_agent_runs": training_agent_run_store,
            "gdsagent_training_jobs": training_job_store,
            "gdsagent_experiments": experiment_store,
        }
    except Exception:  # noqa: BLE001
        _LOGGER.warning("failed to read durable domain metrics for /metrics", exc_info=True)
        return "# HELP gdsagent_domain_metrics_available Whether durable domain metrics could be read.\n# TYPE gdsagent_domain_metrics_available gauge\ngdsagent_domain_metrics_available 0\n"
    lines = [
        "# HELP gdsagent_domain_metrics_available Whether durable domain metrics could be read.",
        "# TYPE gdsagent_domain_metrics_available gauge",
        "gdsagent_domain_metrics_available 1",
    ]
    for metric, repository in families.items():
        aggregate = getattr(repository, "status_counts", None)
        counts = (
            aggregate()
            if callable(aggregate)
            else Counter(str(getattr(item, "status", "unknown")) for item in repository.list())
        )
        lines.append(f"# HELP {metric} Durable records by current status.")
        lines.append(f"# TYPE {metric} gauge")
        for status, value in sorted(counts.items()):
            lines.append(f'{metric}{{status="{_escape(status)}"}} {value}')
    return "\n".join(lines) + "\n"


def _request_id(scope: Scope) -> str:
    for name, value in scope.get("headers", []):
        if name.lower() != REQUEST_ID_HEADER:
            continue
        candidate = value.decode("ascii", errors="ignore").strip()
        if _REQUEST_ID_PATTERN.fullmatch(candidate):
            return candidate
    return uuid4().hex


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
