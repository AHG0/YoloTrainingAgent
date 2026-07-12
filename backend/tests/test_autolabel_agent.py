"""Autolabel agent dry-run end-to-end test."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from backend.app.models.autolabel import ManifestRow
from backend.app.services.agents.autolabel_agent import run_autolabel_agent
import backend.app.services.agents.autolabel_agent as autolabel_module
from backend.app.stores.autolabel_store import AutoLabelSampleStore
from backend.app.stores.batch_run_store import BatchRunStore
from backend.app.stores.review_store import ReviewStore


def _make_row(sample_id: str) -> ManifestRow:
    return ManifestRow(
        sample_id=sample_id,
        image_id=f"{sample_id}_img",
        image_uri=f"/uploads/{sample_id}.jpg",
        source_type="manual_upload",
        task_mode="direct",
        task_key="ppe_person",
        object_type="person",
        width=1280,
        height=720,
    )


def test_autolabel_dry_run_writes_samples_and_batch_run(tmp_path: Path) -> None:
    sample_store = AutoLabelSampleStore(directory=tmp_path / "samples")
    batch_store = BatchRunStore(directory=tmp_path / "batches")
    rev_store = ReviewStore(directory=tmp_path / "reviews")

    export_root = tmp_path / "exports"
    crop_root = tmp_path / "crops"
    policy = {
        "default_task_key": "ppe_person",
        "default_object_type": "person",
        "crop_dir": str(crop_root),
        "labelstudio_export_root": str(export_root),
        "qc": {
            "min_object_count": 1,
            "max_unknown_label_ratio": 0.5,
            "flag_low_vlm_confidence_below": 0.3,
        },
        "classification": {"enabled": True},
        "dry_run": True,
    }
    with (
        patch.object(autolabel_module, "autolabel_sample_store", sample_store),
        patch.object(autolabel_module, "batch_run_store", batch_store),
        patch.object(autolabel_module, "review_store", rev_store),
        patch.object(autolabel_module, "_AUTOLABEL_POLICY", policy),
    ):
        batch = run_autolabel_agent(
            manifest=[_make_row("dry_001"), _make_row("dry_002")],
            dry_run=True,
        )

    assert batch.total_rows == 2
    # dry-run 必生成 1 个 box，且 confidence=0.55 高于 0.3 阈值，但 unknown 标签 < 0.5 ⇒ 应 OK
    assert batch.ok_count + batch.qc_failed_count == 2
    assert sample_store.get("dry_001") is not None
    assert sample_store.get("dry_002") is not None

    export_path = Path(batch.export_uri or "")
    assert export_path.exists()
    assert export_path.read_text(encoding="utf-8").startswith("[")


def test_autolabel_review_enqueued_when_below_threshold(tmp_path: Path) -> None:
    sample_store = AutoLabelSampleStore(directory=tmp_path / "samples")
    batch_store = BatchRunStore(directory=tmp_path / "batches")
    rev_store = ReviewStore(directory=tmp_path / "reviews")

    # 提高 low confidence 阈值，让 dry-run 的 0.55 必然被打 flag
    policy = {
        "default_task_key": "ppe_person",
        "default_object_type": "person",
        "crop_dir": str(tmp_path / "crops"),
        "labelstudio_export_root": str(tmp_path / "exports"),
        "qc": {
            "min_object_count": 1,
            "max_unknown_label_ratio": 0.5,
            "flag_low_vlm_confidence_below": 0.9,
        },
        "classification": {"enabled": True},
        "dry_run": True,
    }
    with (
        patch.object(autolabel_module, "autolabel_sample_store", sample_store),
        patch.object(autolabel_module, "batch_run_store", batch_store),
        patch.object(autolabel_module, "review_store", rev_store),
        patch.object(autolabel_module, "_AUTOLABEL_POLICY", policy),
    ):
        batch = run_autolabel_agent(
            manifest=[_make_row("flag_001")],
            dry_run=True,
        )

    assert batch.qc_failed_count >= 1
    pending = rev_store.pending()
    assert len(pending) == 1
    assert pending[0].sample_id == "flag_001"
    assert "low_vlm_confidence" in pending[0].issue_flags
