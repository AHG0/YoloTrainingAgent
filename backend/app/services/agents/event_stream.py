"""Redis-backed, reconnectable event stream for persistent Agent planning."""
from __future__ import annotations

import json
from typing import Any

from redis import Redis

from backend.app.core.config import settings
from backend.app.core.time import now_iso

EVENT_TTL_SECONDS = 24 * 60 * 60


class AgentEventBroker:
    """Append-only per-run event log with cursor reads.

    Redis lists retain events across browser and API restarts. A subscriber
    supplies its last list index, so reconnecting does not consume or lose
    events as a pub/sub channel would.
    """

    def __init__(self, client: Redis | None = None) -> None:
        self.client = client or Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )

    @staticmethod
    def key(run_id: str) -> str:
        return f"gdsagent:training-agent-events:{run_id}"

    def publish(self, run_id: str, event: str, data: dict[str, Any]) -> None:
        payload = json.dumps(
            {"event": event, "data": data, "created_at": now_iso()},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        pipeline = self.client.pipeline(transaction=False)
        pipeline.rpush(self.key(run_id), payload)
        pipeline.expire(self.key(run_id), EVENT_TTL_SECONDS)
        pipeline.execute()

    def read(self, run_id: str, cursor: int) -> tuple[list[dict[str, Any]], int]:
        rows = self.client.lrange(self.key(run_id), cursor, -1)
        events: list[dict[str, Any]] = []
        for offset, row in enumerate(rows):
            try:
                value = json.loads(row)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(value, dict) and isinstance(value.get("event"), str):
                value["_cursor"] = cursor + offset + 1
                events.append(value)
        return events, cursor + len(rows)

    def clear(self, run_id: str) -> None:
        self.client.delete(self.key(run_id))
