"""Minimal runnable example for DatasetVersion snapshot + YOLO export.

Run:
    cd D:\Projects\GDSAgent
    .\.venv\Scripts\python.exe scripts\smoke_dataset_yolo_export.py

This script uses isolated temp stores and does not modify data/agent_shared.
"""
from __future__ import annotations

import tempfile
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.models.autolabel import (
    AutoLabelSample,
    BoxXYXY,
    ImageAsset,
    LabelObject,
    QualityCheck,
    ReviewRecord,
)
from backend.app.services.datasets import dataset_service
from backend.app.services.datasets.dataset_service import SnapshotRequest, export_dataset, snapshot_dataset
from backend.app.stores.autolabel_store import AutoLabelSampleStore
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.review_store import ReviewStore


def _write_image(project_root: Path, sample_id: str, color: tuple[int, int, int]) -> str:
    target = project_root / "data" / "uploads" / f"{sample_id}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 480), color).save(target)
    return str(target)


def _make_sample(project_root: Path, sample_id: str, *, manual: bool = False) -> AutoLabelSample:
    return AutoLabelSample(
        sample_id=sample_id,
        image_asset=ImageAsset(
            image_id=f"{sample_id}_img",
            image_uri=_write_image(project_root, sample_id, (80, 120, 160)),
            width=640,
            height=480,
        ),
        objects=[
            LabelObject(
                object_id=f"{sample_id}_obj_1",
                object_type="person",
                geometry_source="manual" if manual else "detector",
                box=BoxXYXY(x1=100, y1=80, x2=320, y2=420),
                quality_check=QualityCheck(qc_status="passed"),
            )
        ],
    )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="gdsagent_dataset_smoke_") as tmp:
        root = Path(tmp)
        sample_store = AutoLabelSampleStore(directory=root / "stores" / "samples")
        dataset_store = DatasetVersionStore(directory=root / "stores" / "datasets")
        review_store = ReviewStore(directory=root / "stores" / "reviews")

        dataset_service.autolabel_sample_store = sample_store
        dataset_service.dataset_version_store = dataset_store
        dataset_service.review_store = review_store

        sample_store.upsert(_make_sample(root, "sample_train_001"))
        sample_store.upsert(_make_sample(root, "sample_holdout_001", manual=True))
        review_store.upsert(
            ReviewRecord(
                review_id="review_holdout_001",
                sample_id="sample_holdout_001",
                batch_id="smoke_batch",
                reason="manual holdout seed",
                status="approved",
            )
        )

        dataset = snapshot_dataset(
            SnapshotRequest(
                task="person_detect",
                classes=["person"],
                val_ratio=0.2,
                holdout_ratio=0.1,
                notes="smoke dataset snapshot",
            )
        )
        export = export_dataset(dataset.dataset_id, export_root=root / "exports")

        print("[smoke] dataset_id:", dataset.dataset_id)
        print("[smoke] manifest_hash:", dataset.manifest_hash)
        print("[smoke] split:", dataset.split.model_dump())
        print("[smoke] export_root:", export.export_root)
        print("[smoke] data.yaml:", Path(export.export_root) / "data.yaml")
        print("[smoke] train_count:", export.train_count)
        print("[smoke] val_count:", export.val_count)
        print("[smoke] warnings:", export.warnings)


if __name__ == "__main__":
    main()
