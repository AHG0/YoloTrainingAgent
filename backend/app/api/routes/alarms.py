from fastapi import APIRouter, HTTPException

from backend.app.models.alarm import Alarm
from backend.app.services.alarm_store import alarm_store
from pathlib import Path
from uuid import uuid4
from fastapi import File, UploadFile


router = APIRouter(prefix="/alarms", tags=["alarms"])
MAX_IMAGE_BYTES = 20 * 1024 * 1024


@router.get("", response_model=list[Alarm])
def list_alarms() -> list[Alarm]:
    return alarm_store.list_alarms()


@router.get("/{alarm_id}", response_model=Alarm)
def get_alarm(alarm_id: str) -> Alarm:
    alarm = alarm_store.get_alarm(alarm_id)
    if alarm is None:
        raise HTTPException(status_code=404, detail="Alarm not found")
    return alarm

@router.post("/import", response_model=Alarm)
def import_alarm(alarm: Alarm) -> Alarm:
    return alarm_store.import_alarm(alarm)

@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)) -> dict[str, str]:
    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(file.filename or  "").suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"):
        raise HTTPException(status_code=400, detail="Invalid file type")

    file_name = f"{uuid4().hex}{suffix}"
    target_path = upload_dir / file_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Image file is empty")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_IMAGE_BYTES} bytes")
    target_path.write_bytes(content)

    return {
        "image_url": f"/uploads/{file_name}",
        "filename": file_name,
    }
