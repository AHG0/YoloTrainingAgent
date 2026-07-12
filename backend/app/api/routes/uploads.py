from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

router = APIRouter(prefix="/uploads", tags=["uploads"])
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_FILES = 100


class UploadedImageRecord(BaseModel):
    sample_id: str
    filename: str
    image_uri: str
    size_bytes: int
    status: str
    message: str | None = None


class UploadBatchResponse(BaseModel):
    batch_id: str
    total_count: int
    success_count: int
    failed_count: int
    images: list[UploadedImageRecord]
    created_at: str


@router.post("/images", response_model=UploadBatchResponse)
async def upload_images(files: list[UploadFile] = File(...)) -> UploadBatchResponse:
    if not files or len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"upload requires 1-{MAX_UPLOAD_FILES} image files")
    batch_id = f"upload_{uuid4().hex[:12]}"
    upload_root = Path("data/uploads") / batch_id
    upload_root.mkdir(parents=True, exist_ok=True)
    records: list[UploadedImageRecord] = []

    for file in files:
        sample_id = f"sample_{uuid4().hex[:12]}"
        suffix = Path(file.filename or "image").suffix.lower()
        safe_name = f"{sample_id}{suffix or '.jpg'}"
        target = upload_root / safe_name
        try:
            if suffix not in ALLOWED_IMAGE_SUFFIXES:
                raise ValueError(f"unsupported image type: {suffix or '(none)'}")
            content = await file.read()
            if not content:
                raise ValueError("image file is empty")
            if len(content) > MAX_IMAGE_BYTES:
                raise ValueError(f"image exceeds {MAX_IMAGE_BYTES} bytes")
            target.write_bytes(content)
            records.append(
                UploadedImageRecord(
                    sample_id=sample_id,
                    filename=file.filename or safe_name,
                    image_uri=f"/uploads/{batch_id}/{safe_name}",
                    size_bytes=len(content),
                    status="stored",
                )
            )
        except Exception as exc:  # pragma: no cover - defensive per-file isolation
            records.append(
                UploadedImageRecord(
                    sample_id=sample_id,
                    filename=file.filename or safe_name,
                    image_uri="",
                    size_bytes=0,
                    status="failed",
                    message=str(exc),
                )
            )

    success_count = sum(1 for item in records if item.status == "stored")
    return UploadBatchResponse(
        batch_id=batch_id,
        total_count=len(records),
        success_count=success_count,
        failed_count=len(records) - success_count,
        images=records,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
