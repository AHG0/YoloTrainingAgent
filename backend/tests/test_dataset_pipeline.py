"""Phase 0 测试：DatasetVersion + YOLO 导出器 + snapshot 服务。"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.routes import datasets as datasets_route
from backend.app.main import app
from backend.app.models.autolabel import (
    AutoLabelSample,
    BoxXYXY,
    ImageAsset,
    LabelObject,
    QualityCheck,
    ReviewRecord,
)
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.services.datasets import dataset_service as ds_module
from backend.app.services.datasets.dataset_service import (
    SnapshotRequest,
    _stable_bucket,
    export_dataset,
    snapshot_dataset,
)
from backend.app.services.exporters import export_dataset_to_yolo
from backend.app.stores.autolabel_store import AutoLabelSampleStore
from backend.app.stores.dataset_version_store import DatasetVersionStore
from backend.app.stores.review_store import ReviewStore


def _write_image(project_root: Path, sample_id: str) -> Path:
    target = project_root / "data" / "uploads" / f"{sample_id}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"fake-image")
    return target


def test_snapshot_api_does_not_access_undefined_payload_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = DatasetVersion(dataset_id="ds_snapshot_api", sample_count=1, classes=["person"])
    captured: list[SnapshotRequest] = []
    monkeypatch.setattr(datasets_route, "snapshot_dataset", lambda request: captured.append(request) or expected)

    response = TestClient(app).post("/api/datasets/snapshot", json={"task": "person_detect", "classes": ["person"]})

    assert response.status_code == 200
    assert response.json()["dataset_id"] == expected.dataset_id
    assert captured[0].task == "person_detect"


def test_external_yolo_api_forwards_holdout_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = DatasetVersion(
        dataset_id="holdout_external", task="water_leak", source_type="external_yolo",
        purpose="holdout", sample_count=10, classes=["leak"], is_holdout_locked=True,
    )
    captured = []
    monkeypatch.setattr(datasets_route, "register_external_yolo_dataset", lambda request: captured.append(request) or expected)

    response = TestClient(app).post("/api/datasets/external-yolo", json={
        "dataset_id": "holdout_external", "task": "water_leak", "data_yaml_path": "holdout.yaml",
        "classes": ["leak"], "purpose": "holdout", "is_holdout_locked": True,
    })

    assert response.status_code == 200
    assert captured[0].purpose == "holdout"
    assert captured[0].is_holdout_locked is True


def test_external_yolo_api_redacts_blind_release_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    blind = DatasetVersion(
        dataset_id="release_blind",
        task="water_leak",
        source_type="external_yolo",
        purpose="holdout",
        source_uri="D:/secret/release",
        data_yaml_path="D:/secret/release/data.yaml",
        sample_count=10,
        classes=["water_leak"],
        is_holdout_locked=True,
        evaluation_role="release",
        blind=True,
        notes="secret provenance",
    )
    monkeypatch.setattr(
        datasets_route,
        "register_external_yolo_dataset",
        lambda _request: blind,
    )

    response = TestClient(app).post(
        "/api/datasets/external-yolo",
        json={
            "dataset_id": blind.dataset_id,
            "task": blind.task,
            "data_yaml_path": blind.data_yaml_path,
            "purpose": "holdout",
            "evaluation_role": "release",
            "is_holdout_locked": True,
            "blind": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["source_uri"] is None
    assert payload["data_yaml_path"] is None
    assert payload["notes"] == "Blind release holdout; sample paths and identifiers are hidden."


def _make_sample(
    sample_id: str,
    object_type: str = "person",
    qc_status: str = "passed",
    width: int = 640,
    height: int = 480,
) -> AutoLabelSample:
    return AutoLabelSample(
        sample_id=sample_id,
        image_asset=ImageAsset(
            image_id=f"{sample_id}_img",
            image_uri=f"data/uploads/{sample_id}.jpg",
            width=width,
            height=height,
        ),
        objects=[
            LabelObject(
                object_id=f"{sample_id}_obj_1",
                object_type=object_type,
                box=BoxXYXY(x1=100, y1=100, x2=300, y2=300),
                quality_check=QualityCheck(qc_status=qc_status),  # type: ignore[arg-type]
            )
        ],
    )


def test_yolo_exporter_writes_data_yaml_and_labels(tmp_path: Path) -> None:
    samples = [
        _make_sample("s_001"),
        _make_sample("s_002", object_type="head"),
    ]
    dv = DatasetVersion(
        dataset_id="ds_test_001",
        task="person_detect",
        sample_count=2,
        classes=["person", "head"],
        split=DatasetSplit(train_sample_ids=["s_001"], val_sample_ids=["s_002"]),
    )

    for sample in samples:
        _write_image(tmp_path, sample.sample_id)

    result = export_dataset_to_yolo(dv, samples, tmp_path / "exports", project_root=tmp_path)

    out = tmp_path / "exports" / "ds_test_001"
    assert (out / "data.yaml").exists()
    assert (out / "labels" / "train" / "s_001.txt").exists()
    assert (out / "labels" / "val" / "s_002.txt").exists()
    assert result.train_count == 1
    assert result.val_count == 1
    assert "person" in result.classes and "head" in result.classes

    label_text = (out / "labels" / "train" / "s_001.txt").read_text()
    parts = label_text.strip().split()
    assert len(parts) == 5
    assert parts[0] == "0"
    cx, cy, w, h = (float(x) for x in parts[1:])
    assert 0.0 < cx < 1.0 and 0.0 < cy < 1.0
    assert 0.0 < w < 1.0 and 0.0 < h < 1.0


def test_yolo_exporter_skips_qc_failed_and_no_box(tmp_path: Path) -> None:
    sample_no_box = AutoLabelSample(
        sample_id="empty",
        image_asset=ImageAsset(
            image_id="i", image_uri="data/uploads/empty.jpg", width=640, height=480
        ),
        objects=[],
    )
    sample_qc_failed = _make_sample("bad", qc_status="failed")
    sample_ok = _make_sample("ok")

    dv = DatasetVersion(
        dataset_id="ds_skip",
        task="person_detect",
        sample_count=3,
        classes=["person"],
        split=DatasetSplit(
            train_sample_ids=["empty", "bad", "ok"], val_sample_ids=[]
        ),
    )
    _write_image(tmp_path, "empty")
    _write_image(tmp_path, "bad")
    _write_image(tmp_path, "ok")

    result = export_dataset_to_yolo(
        dv,
        [sample_no_box, sample_qc_failed, sample_ok],
        tmp_path / "exports",
        project_root=tmp_path,
    )
    assert result.train_count == 2
    assert "empty" not in result.skipped_no_box
    assert "bad" in result.skipped_qc_failed
    assert (tmp_path / "exports" / "ds_skip" / "labels" / "train" / "empty.txt").read_text() == ""


def test_yolo_exporter_skips_missing_image_with_warning(tmp_path: Path) -> None:
    sample = _make_sample("missing")
    dv = DatasetVersion(
        dataset_id="ds_missing",
        task="person_detect",
        sample_count=1,
        classes=["person"],
        split=DatasetSplit(train_sample_ids=["missing"]),
    )

    result = export_dataset_to_yolo(dv, [sample], tmp_path / "exports", project_root=tmp_path)

    assert result.train_count == 0
    assert sample.image_asset.image_uri in result.missing_images
    assert result.warnings
    out = tmp_path / "exports" / "ds_missing"
    assert not (out / "images" / "train" / "missing.jpg").exists()
    assert not (out / "labels" / "train" / "missing.txt").exists()


def test_yolo_exporter_clips_bbox_to_image_bounds(tmp_path: Path) -> None:
    sample = _make_sample("clip")
    sample.objects[0].box = BoxXYXY(x1=-50, y1=-20, x2=700, y2=600)
    _write_image(tmp_path, "clip")
    dv = DatasetVersion(
        dataset_id="ds_clip",
        task="person_detect",
        sample_count=1,
        classes=["person"],
        split=DatasetSplit(train_sample_ids=["clip"]),
    )

    export_dataset_to_yolo(dv, [sample], tmp_path / "exports", project_root=tmp_path)

    label_text = (tmp_path / "exports" / "ds_clip" / "labels" / "train" / "clip.txt").read_text()
    _, cx, cy, w, h = label_text.strip().split()
    assert float(cx) == 0.5
    assert float(cy) == 0.5
    assert float(w) == 1.0
    assert float(h) == 1.0


def test_yolo_exporter_rejects_unknown_class(tmp_path: Path) -> None:
    sample = _make_sample("unknown", object_type="head")
    _write_image(tmp_path, "unknown")
    dv = DatasetVersion(
        dataset_id="ds_unknown",
        task="person_detect",
        sample_count=1,
        classes=["person"],
        split=DatasetSplit(train_sample_ids=["unknown"]),
    )

    with pytest.raises(ValueError, match="not declared"):
        export_dataset_to_yolo(dv, [sample], tmp_path / "exports", project_root=tmp_path)


def test_stable_bucket_deterministic() -> None:
    """切分依赖 _stable_bucket 跨平台一致。"""
    a1 = _stable_bucket("sample_001")
    a2 = _stable_bucket("sample_001")
    assert a1 == a2
    assert 0 <= a1 < 100


def test_snapshot_dataset_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """snapshot_dataset 必须用临时 store，不污染 data/agent_shared/。"""
    samples_store = AutoLabelSampleStore(directory=tmp_path / "samples")
    versions_store = DatasetVersionStore(directory=tmp_path / "versions")
    reviews_store = ReviewStore(directory=tmp_path / "reviews")

    for i in range(20):
        samples_store.upsert(_make_sample(f"s_{i:03d}"))

    monkeypatch.setattr(ds_module, "autolabel_sample_store", samples_store)
    monkeypatch.setattr(ds_module, "dataset_version_store", versions_store)
    monkeypatch.setattr(ds_module, "review_store", reviews_store)

    dv = snapshot_dataset(
        SnapshotRequest(
            task="person_detect",
            classes=["person"],
            val_ratio=0.2,
            holdout_ratio=0.0,  # 简化测试：不要求人审
            notes="unit-test",
        )
    )

    assert dv.dataset_id.startswith("ds_person_detect_")
    assert dv.sample_count == 20
    total = (
        len(dv.split.train_sample_ids)
        + len(dv.split.val_sample_ids)
        + len(dv.split.holdout_sample_ids)
    )
    assert total == 20
    assert dv.manifest_hash != ""
    assert versions_store.get(dv.dataset_id) is not None


def test_snapshot_includes_approved_even_if_qc_failed_and_holdout_manual_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples_store = AutoLabelSampleStore(directory=tmp_path / "samples")
    versions_store = DatasetVersionStore(directory=tmp_path / "versions")
    reviews_store = ReviewStore(directory=tmp_path / "reviews")

    manual = _make_sample("manual_000", qc_status="failed")
    manual.objects[0].geometry_source = "manual"
    auto = _make_sample("auto_001", qc_status="passed")
    auto.objects[0].geometry_source = "detector"
    samples_store.upsert(manual)
    samples_store.upsert(auto)
    reviews_store.upsert(
        ReviewRecord(
            review_id="rv_manual",
            sample_id="manual_000",
            batch_id="batch",
            reason="unit",
            status="approved",
        )
    )

    monkeypatch.setattr(ds_module, "autolabel_sample_store", samples_store)
    monkeypatch.setattr(ds_module, "dataset_version_store", versions_store)
    monkeypatch.setattr(ds_module, "review_store", reviews_store)

    dv = snapshot_dataset(
        SnapshotRequest(
            task="person_detect",
            classes=["person"],
            val_ratio=0.0,
            holdout_ratio=1.0,
            require_human_for_holdout=True,
        )
    )

    assert dv.sample_count == 2
    assert dv.is_holdout_locked is True
    assert dv.split.holdout_sample_ids == ["manual_000"]
    assert "auto_001" in dv.split.train_sample_ids


def test_snapshot_inherits_locked_parent_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples_store = AutoLabelSampleStore(directory=tmp_path / "samples")
    versions_store = DatasetVersionStore(directory=tmp_path / "versions")
    reviews_store = ReviewStore(directory=tmp_path / "reviews")

    for sid in ("manual_001", "manual_002", "auto_001"):
        sample = _make_sample(sid)
        sample.objects[0].geometry_source = "manual" if sid.startswith("manual") else "detector"
        samples_store.upsert(sample)
        if sid.startswith("manual"):
            reviews_store.upsert(
                ReviewRecord(
                    review_id=f"rv_{sid}",
                    sample_id=sid,
                    batch_id="batch",
                    reason="unit",
                    status="approved",
                )
            )

    parent = DatasetVersion(
        dataset_id="parent",
        task="person_detect",
        sample_count=3,
        classes=["person"],
        split=DatasetSplit(train_sample_ids=["auto_001"], holdout_sample_ids=["manual_001"]),
        is_holdout_locked=True,
    )
    versions_store.upsert(parent)

    monkeypatch.setattr(ds_module, "autolabel_sample_store", samples_store)
    monkeypatch.setattr(ds_module, "dataset_version_store", versions_store)
    monkeypatch.setattr(ds_module, "review_store", reviews_store)

    dv = snapshot_dataset(
        SnapshotRequest(
            task="person_detect",
            classes=["person"],
            parent_dataset_id="parent",
            val_ratio=0.0,
            holdout_ratio=1.0,
        )
    )

    assert dv.split.holdout_sample_ids == ["manual_001"]
    assert "manual_001" not in dv.split.train_sample_ids


def test_snapshot_then_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    samples_store = AutoLabelSampleStore(directory=tmp_path / "samples")
    versions_store = DatasetVersionStore(directory=tmp_path / "versions")
    reviews_store = ReviewStore(directory=tmp_path / "reviews")

    for i in range(10):
        samples_store.upsert(_make_sample(f"s_{i:03d}"))

    monkeypatch.setattr(ds_module, "autolabel_sample_store", samples_store)
    monkeypatch.setattr(ds_module, "dataset_version_store", versions_store)
    monkeypatch.setattr(ds_module, "review_store", reviews_store)

    dv = snapshot_dataset(
        SnapshotRequest(
            task="person_detect", classes=["person"], val_ratio=0.3, holdout_ratio=0.0
        )
    )
    result = export_dataset(dv.dataset_id, export_root=tmp_path / "exports")

    assert result.train_count + result.val_count == 0
    assert result.missing_images
    assert (Path(result.export_root) / "data.yaml").exists()


def test_snapshot_rejects_empty_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    samples_store = AutoLabelSampleStore(directory=tmp_path / "samples")
    versions_store = DatasetVersionStore(directory=tmp_path / "versions")
    reviews_store = ReviewStore(directory=tmp_path / "reviews")
    monkeypatch.setattr(ds_module, "autolabel_sample_store", samples_store)
    monkeypatch.setattr(ds_module, "dataset_version_store", versions_store)
    monkeypatch.setattr(ds_module, "review_store", reviews_store)

    with pytest.raises(ValueError, match="no usable samples"):
        snapshot_dataset(SnapshotRequest(task="person_detect"))


def test_datasets_export_yolo_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    versions_store = DatasetVersionStore(directory=tmp_path / "versions")
    dv = DatasetVersion(
        dataset_id="ds_route",
        task="person_detect",
        sample_count=0,
        classes=["person"],
        split=DatasetSplit(),
    )
    versions_store.upsert(dv)
    monkeypatch.setattr(datasets_route, "dataset_version_store", versions_store)
    monkeypatch.setattr(datasets_route, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ds_module, "dataset_version_store", versions_store)
    monkeypatch.setattr(ds_module, "autolabel_sample_store", AutoLabelSampleStore(directory=tmp_path / "samples"))

    client = TestClient(app)
    response = client.post(
        "/api/datasets/ds_route/export-yolo",
        json={"export_root": str(tmp_path / "data" / "agent_shared" / "dataset_exports")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_id"] == "ds_route"
    assert "warnings" in payload
