"""Project-wide timezone helpers for Asia/Shanghai timestamps."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

BEIJING_TIMEZONE = ZoneInfo("Asia/Shanghai")


def now_beijing() -> datetime:
    return datetime.now(BEIJING_TIMEZONE)


def now_iso() -> str:
    return now_beijing().isoformat()


def now_compact() -> str:
    return now_beijing().strftime("%Y%m%d_%H%M%S")


def timestamp_iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, BEIJING_TIMEZONE).isoformat()
