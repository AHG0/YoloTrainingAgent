from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.time import now_iso
from backend.app.services.upload_service import save_upload_limited, validate_image_file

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
    upload_root = PROJECT_ROOT / "data" / "uploads" / batch_id
    records: list[UploadedImageRecord] = []

    for file in files:
        sample_id = f"sample_{uuid4().hex[:12]}"
        suffix = Path(file.filename or "image").suffix.lower()
        safe_name = f"{sample_id}{suffix or '.jpg'}"
        target = upload_root / safe_name
        try:
            if suffix not in ALLOWED_IMAGE_SUFFIXES:
                raise ValueError(f"unsupported image type: {suffix or '(none)'}")
            size_bytes = await save_upload_limited(
                file,
                target,
                max_bytes=MAX_IMAGE_BYTES,
            )
            try:
                validate_image_file(target)
            except ValueError:
                target.unlink(missing_ok=True)
                raise
            records.append(
                UploadedImageRecord(
                    sample_id=sample_id,
                    filename=file.filename or safe_name,
                    image_uri=f"/uploads/{batch_id}/{safe_name}",
                    size_bytes=size_bytes,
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
        finally:
            # Unsupported extensions never reach the streaming helper, so the
            # route remains responsible for closing every UploadFile.
            await file.close()

    success_count = sum(1 for item in records if item.status == "stored")
    return UploadBatchResponse(
        batch_id=batch_id,
        total_count=len(records),
        success_count=success_count,
        failed_count=len(records) - success_count,
        images=records,
        created_at=now_iso(),
    )
