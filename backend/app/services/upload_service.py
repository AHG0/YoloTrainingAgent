"""Bounded streaming helpers shared by image-upload endpoints."""
from __future__ import annotations

from pathlib import Path

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "GIF", "BMP", "WEBP"}


async def save_upload_limited(
    upload: UploadFile,
    target: Path,
    *,
    max_bytes: int,
    chunk_size: int = 1024 * 1024,
) -> int:
    """Stream an upload to disk and remove partial files on every failure."""
    target.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with target.open("wb") as output:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"image exceeds {max_bytes} bytes")
                output.write(chunk)
        if total == 0:
            raise ValueError("Image file is empty")
        return total
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def validate_image_file(path: Path) -> None:
    """Verify actual image bytes instead of trusting a filename extension."""
    try:
        with Image.open(path) as image:
            image.verify()
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError(f"unsupported image format: {image.format or 'unknown'}")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("uploaded file is not a valid image") from exc
