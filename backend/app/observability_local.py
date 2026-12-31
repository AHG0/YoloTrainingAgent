"""Keyless local sink for agent traces and evaluation scores.

One JSON document per deterministic trace id, following the project's existing
"one file per record" store convention. No API keys, no external collector, and
no Langfuse SDK import are required; saved traces can be replayed to Langfuse
later with the evaluation CLI.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.config import PROJECT_ROOT, settings

SAFE_TRACE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def infer_score_type(value: float | str | bool) -> str:
    if isinstance(value, bool):
        return "BOOLEAN"
    if isinstance(value, (int, float)):
        return "NUMERIC"
    return "CATEGORICAL"


class LocalSpan:
    """Minimal span interface compatible with ``span.update(...)`` call sites."""

    def __init__(
        self,
        sink: LocalTraceSink,
        trace_id: str,
        observation_id: str,
        *,
        readonly: bool = False,
    ) -> None:
        self._sink = sink
        self._trace_id = trace_id
        self._observation_id = observation_id
        self._readonly = readonly

    @property
    def observation_id(self) -> str:
        return self._observation_id

    def update(self, **fields: Any) -> None:
        if self._readonly:
            return

        def mutate(document: dict[str, Any]) -> None:
            target = self._find(document)
            if target is None:
                return
            for key, value in fields.items():
                if value is not None:
                    target[key] = value

        self._sink._mutate(self._trace_id, mutate)

    def _find(self, document: dict[str, Any]) -> dict[str, Any] | None:
        return next(
            (
                item
                for item in document["observations"]
                if item.get("observation_id") == self._observation_id
            ),
            None,
        )

    def __enter__(self) -> LocalSpan:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._readonly:
            return None

        def mutate(document: dict[str, Any]) -> None:
            target = self._find(document)
            if target is None:
                return
            target["finished_at"] = _now_iso()
            if exc_type is not None:
                target["level"] = "ERROR"
                target["status_message"] = f"{exc_type.__name__}: {exc}"

        self._sink._mutate(self._trace_id, mutate)
        return None


class LocalTraceSink:
    """Thread-safe, idempotent JSON-file-per-trace evaluation sink."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        configured = Path(settings.local_trace_dir)
        return configured if configured.is_absolute() else PROJECT_ROOT / configured

    def _path(self, trace_id: str) -> Path:
        if not SAFE_TRACE_ID.fullmatch(trace_id):
            raise ValueError(f"unsafe trace_id: {trace_id!r}")
        return self.root / f"{trace_id}.json"

    def _load(self, trace_id: str) -> dict[str, Any]:
        path = self._path(trace_id)
        if not path.exists():
            timestamp = _now_iso()
            return {
                "trace_id": trace_id,
                "created_at": timestamp,
                "updated_at": timestamp,
                "observations": [],
                "scores": {},
            }
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, trace_id: str, document: dict[str, Any]) -> None:
        path = self._path(trace_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        document["updated_at"] = _now_iso()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(document, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(tmp, path)

    def _mutate(self, trace_id: str, fn: Callable[[dict[str, Any]], Any]) -> Any:
        with self._lock:
            document = self._load(trace_id)
            result = fn(document)
            self._write(trace_id, document)
            return result

    def open_observation(
        self,
        name: str,
        *,
        as_type: str = "span",
        trace_id: str,
        input: Any = None,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        version: str | None = None,
        model: str | None = None,
        parent_observation_id: str | None = None,
    ) -> LocalSpan:
        is_replay = bool(metadata and metadata.get("source") == "replay")
        fingerprint = (
            json.dumps(
                [name, as_type, input, output, metadata, version, model],
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            if is_replay else None
        )
        observation_id = uuid.uuid4().hex[:12]
        observation: dict[str, Any] = {
            "observation_id": observation_id,
            "name": name,
            "as_type": as_type,
            "started_at": _now_iso(),
        }
        for key, value in (
            ("input", input),
            ("output", output),
            ("metadata", metadata),
            ("version", version),
            ("model", model),
            ("parent_observation_id", parent_observation_id),
        ):
            if value is not None:
                observation[key] = value
        if fingerprint is not None:
            observation["_replay_fingerprint"] = fingerprint

        def mutate(document: dict[str, Any]) -> str:
            if fingerprint is not None:
                existing = next(
                    (
                        item
                        for item in document["observations"]
                        if item.get("_replay_fingerprint") == fingerprint
                    ),
                    None,
                )
                if existing is not None:
                    return str(existing["observation_id"])
            document["observations"].append(observation)
            return observation_id

        resolved_id = self._mutate(trace_id, mutate)
        return LocalSpan(self, trace_id, resolved_id, readonly=resolved_id != observation_id)

    def record_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float | str | bool,
        data_type: str | None = None,
        comment: str | None = None,
        score_id: str | None = None,
    ) -> None:
        resolved_id = score_id or f"{trace_id}-{name}"

        def mutate(document: dict[str, Any]) -> None:
            document["scores"][resolved_id] = {
                "score_id": resolved_id,
                "name": name,
                "value": value,
                "data_type": data_type or infer_score_type(value),
                **({"comment": comment} if comment else {}),
                "timestamp": _now_iso(),
            }

        self._mutate(trace_id, mutate)

    def root_observation_id(self, trace_id: str) -> str | None:
        """Return the root observation id of an existing trace, if any."""
        if not self._path(trace_id).exists():
            return None
        with self._lock:
            document = self._load(trace_id)
        return next(
            (
                str(item["observation_id"])
                for item in document["observations"]
                if item.get("parent_observation_id") is None
            ),
            None,
        )

    def read_traces(self) -> list[dict[str, Any]]:
        root = self.root
        if not root.exists():
            return []
        traces: list[dict[str, Any]] = []
        for path in sorted(root.glob("*.json")):
            try:
                traces.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return traces

    def summary(self) -> dict[str, Any]:
        traces = self.read_traces()
        observations = [item for trace in traces for item in trace.get("observations", [])]
        score_groups: dict[str, list[Any]] = defaultdict(list)
        for trace in traces:
            for score in trace.get("scores", {}).values():
                score_groups[score["name"]].append(score["value"])

        scores_by_name: dict[str, dict[str, Any]] = {}
        for name, values in score_groups.items():
            entry: dict[str, Any] = {"count": len(values)}
            if all(isinstance(value, bool) for value in values):
                entry["true_rate"] = sum(values) / len(values)
            elif all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                entry.update({
                    "mean": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                })
            else:
                entry["value_counts"] = dict(Counter(str(value) for value in values))
            scores_by_name[name] = entry

        return {
            "trace_dir": str(self.root),
            "trace_count": len(traces),
            "observation_count": len(observations),
            "observations_by_type": dict(Counter(item.get("as_type", "span") for item in observations)),
            "error_observations": sum(1 for item in observations if item.get("level") == "ERROR"),
            "score_count": sum(len(values) for values in score_groups.values()),
            "scores_by_name": scores_by_name,
        }


local_trace_sink = LocalTraceSink()
