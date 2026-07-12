from __future__ import annotations

from typing import Literal

from fastapi import APIRouter

from backend.app.models.autolabel import ReviewRecord
from backend.app.stores import review_store

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.get("", response_model=list[ReviewRecord])
def list_reviews(
    reason: str | None = None,
    status: Literal["pending", "approved", "rejected", "amended", "all"] = "pending",
) -> list[ReviewRecord]:
    records = review_store.list() if status == "all" else review_store.list(predicate=lambda r: r.status == status)
    if reason:
        records = [record for record in records if record.reason == reason]
    return records
