"""Audit persistence.

参考 auto-label-project 把每个 sample metadata 落盘到 data/processed/metadata/<sample_id>.json
的做法，把每次 agent 分析的完整审计写成一份 JSON，供：
- 离线评估 (eval_cases.json 的扩展)
- 误报回溯
- prompt/model 版本对比
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditStore:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def write(self, analysis_id: str, payload: dict[str, Any]) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,199}", analysis_id):
            raise ValueError(f"unsafe analysis_id: {analysis_id!r}")
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {
            "written_at": datetime.now(timezone.utc).isoformat(),
            "analysis_id": analysis_id,
            **payload,
        }
        target = self.directory / f"{analysis_id}.json"
        temporary = self.directory / f".{analysis_id}.{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return target
