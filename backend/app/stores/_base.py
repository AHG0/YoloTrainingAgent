"""Reusable JSON-file-per-record store."""
from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
SAFE_ITEM_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,199}$")


class JsonFileStore(Generic[T]):
    """A thread-safe JSON-file-per-record store.

    设计为"一条记录一份 JSON"：
    - 调试友好（可直接 cat）
    - 删除/补数据简单
    - 并发安全靠粗粒度互斥锁（写入频率低）
    """

    def __init__(
        self,
        directory: str | Path,
        model_cls: type[T],
        id_attr: str,
    ) -> None:
        self.directory = Path(directory)
        self.model_cls = model_cls
        self.id_attr = id_attr
        self._lock = threading.Lock()

    def _path(self, item_id: str) -> Path:
        if not SAFE_ITEM_ID.fullmatch(item_id):
            raise ValueError(f"unsafe {self.id_attr}: {item_id!r}")
        return self.directory / f"{item_id}.json"

    def list(self, predicate: Callable[[T], bool] | None = None) -> list[T]:
        if not self.directory.exists():
            return []
        items: list[T] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                item = self.model_cls.model_validate(payload)
            except Exception:
                # 单条坏数据不应阻塞整体浏览，跳过并继续
                continue
            if predicate is None or predicate(item):
                items.append(item)
        return items

    def get(self, item_id: str) -> T | None:
        try:
            path = self._path(item_id)
        except ValueError:
            return None
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return self.model_cls.model_validate(payload)

    def upsert(self, item: T) -> T:
        item_id = getattr(item, self.id_attr)
        if not item_id:
            raise ValueError(f"{self.model_cls.__name__}.{self.id_attr} cannot be empty")
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            target = self._path(item_id)
            temporary = self.directory / f".{item_id}.{uuid.uuid4().hex}.tmp"
            try:
                temporary.write_text(
                    json.dumps(item.model_dump(mode="json"), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        return item

    def delete(self, item_id: str) -> bool:
        with self._lock:
            try:
                path = self._path(item_id)
            except ValueError:
                return False
            if not path.exists():
                return False
            path.unlink()
        return True

    def count(self, predicate: Callable[[T], bool] | None = None) -> int:
        return len(self.list(predicate=predicate))

    def latest(self, limit: int = 20) -> list[T]:
        items = self.list()
        return sorted(
            items,
            key=lambda item: str(
                getattr(item, "updated_at", None) or getattr(item, "created_at", "")
            ),
            reverse=True,
        )[:limit]

    def find_first(self, predicate: Callable[[T], bool]) -> T | None:
        for item in self.list():
            if predicate(item):
                return item
        return None

    def upsert_many(self, items: list[T]) -> list[T]:
        for item in items:
            self._path(getattr(item, self.id_attr))
        return [self.upsert(item) for item in items]

    def raw_path(self, item_id: str) -> Path:
        return self._path(item_id)

    def root(self) -> Path:
        return self.directory


def shared_storage_root() -> Path:
    """Read from config registry, fallback to data/agent_shared."""
    try:
        from backend.app.core.model_registry import get_model_registry

        policy: dict[str, Any] = get_model_registry().policy("storage", {})
        directory = policy.get("shared_root") or "data/agent_shared"
    except Exception:
        directory = "data/agent_shared"
    path = Path(directory).expanduser()
    if path.is_absolute():
        return path

    # Store locations must not depend on the shell directory used to start
    # FastAPI or Celery.  A relative path otherwise gives the API and worker
    # different source-of-truth directories when one is started from
    # ``backend/`` and the other from the repository root.
    from backend.app.core.config import PROJECT_ROOT

    return (PROJECT_ROOT / path).resolve()
