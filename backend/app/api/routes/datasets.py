"""Datasets 路由 (Phase 0)。

POST /api/datasets/snapshot         冻结当前 sample 池为 DatasetVersion
GET  /api/datasets                  列出所有 DatasetVersion
GET  /api/datasets/{id}             查看单个
POST /api/datasets/{id}/export      导出成 Ultralytics YOLO 目录（兼容旧接口）
POST /api/datasets/{id}/export-yolo 导出成 Ultralytics YOLO 目录
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.models.dataset import DatasetVersion
from backend.app.services.datasets import (
    ExternalYoloDatasetRequest,
    SnapshotRequest,
    export_dataset,
    register_external_yolo_dataset,
    snapshot_dataset,
)
from backend.app.stores import dataset_version_store

router = APIRouter(prefix="/datasets", tags=["datasets"])


class SnapshotPayload(BaseModel):
    task: str = "person_detect"
    classes: list[str] = Field(default_factory=list)
    val_ratio: float = Field(default=0.2, ge=0, le=0.5)
    holdout_ratio: float = Field(default=0.1, ge=0, le=0.3)
    notes: str = ""
    parent_dataset_id: str | None = None
    sample_ids: list[str] | None = None
    require_human_for_holdout: bool = True


class ExportPayload(BaseModel):
    export_root: str | None = None


class ExternalYoloPayload(BaseModel):
    dataset_id: str = "ds_public_water_leak_v4"
    task: str = "water_leak"
    data_yaml_path: str = settings.public_water_leak_data_yaml
    source_uri: str | None = settings.public_water_leak_yolo_root
    classes: list[str] = Field(default_factory=list)
    notes: str = "registered external YOLO dataset"
    purpose: str = "training"
    is_holdout_locked: bool = False


@router.post("/snapshot", response_model=DatasetVersion)
def snapshot(payload: SnapshotPayload) -> DatasetVersion:
    try:
        return snapshot_dataset(
            SnapshotRequest(
                task=payload.task,
                classes=payload.classes,
                val_ratio=payload.val_ratio,
                holdout_ratio=payload.holdout_ratio,
                notes=payload.notes,
                parent_dataset_id=payload.parent_dataset_id,
                sample_ids=payload.sample_ids,
                require_human_for_holdout=payload.require_human_for_holdout,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/external-yolo", response_model=DatasetVersion)
def register_external_yolo(payload: ExternalYoloPayload) -> DatasetVersion:
    try:
        return register_external_yolo_dataset(
            ExternalYoloDatasetRequest(
                dataset_id=payload.dataset_id,
                task=payload.task,
                data_yaml_path=payload.data_yaml_path,
                source_uri=payload.source_uri,
                classes=payload.classes,
                notes=payload.notes,
                purpose=payload.purpose,
                is_holdout_locked=payload.is_holdout_locked,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("", response_model=list[DatasetVersion])
def list_datasets(task: str | None = None) -> list[DatasetVersion]:
    items = dataset_version_store.list()
    if task:
        items = [it for it in items if it.task == task]
    return sorted(items, key=lambda v: v.created_at, reverse=True)


@router.get("/{dataset_id}", response_model=DatasetVersion)
def get_dataset(dataset_id: str) -> DatasetVersion:
    dv = dataset_version_store.get(dataset_id)
    if dv is None:
        raise HTTPException(status_code=404, detail=f"dataset not found: {dataset_id}")
    return dv


def _export_response(dataset_id: str, payload: ExportPayload | None = None) -> dict[str, Any]:
    try:
        result = export_dataset(
            dataset_id,
            export_root=(payload.export_root if payload else None),
        )
    except ValueError as exc:
        detail = str(exc)
        status_code = 404 if "not found" in detail else 400
        raise HTTPException(status_code=status_code, detail=detail)
    return {
        "dataset_id": result.dataset_id,
        "export_root": result.export_root,
        "train_count": result.train_count,
        "val_count": result.val_count,
        "classes": result.classes,
        "missing_images": result.missing_images,
        "skipped_no_box": result.skipped_no_box,
        "skipped_qc_failed": result.skipped_qc_failed,
        "warnings": result.warnings,
    }


@router.post("/{dataset_id}/export")
def export(dataset_id: str, payload: ExportPayload | None = None) -> dict[str, Any]:
    return _export_response(dataset_id, payload)


@router.post("/{dataset_id}/export-yolo")
def export_yolo(dataset_id: str, payload: ExportPayload | None = None) -> dict[str, Any]:
    return _export_response(dataset_id, payload)
