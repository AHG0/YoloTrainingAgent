from __future__ import annotations

from pathlib import Path

from backend.app.models.dataset import DatasetVersion
from backend.app.services.agents.dataset_quality import inspect_dataset_quality


def _dataset(data_yaml: Path | None) -> DatasetVersion:
    return DatasetVersion(
        dataset_id="quality_ds",
        task="water_leak",
        source_type="external_yolo",
        sample_count=2,
        classes=["leak"],
        data_yaml_path=str(data_yaml) if data_yaml else None,
    )


def test_quality_profile_detects_invalid_rows_and_small_objects(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images"
    labels = tmp_path / "train" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"image-a")
    (images / "b.jpg").write_bytes(b"image-b")
    (labels / "a.txt").write_text("0 0.5 0.5 0.05 0.05\n", encoding="utf-8")
    (labels / "b.txt").write_text("3 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: train/images\nnames: [leak]\n", encoding="utf-8")

    profile = inspect_dataset_quality(_dataset(data_yaml))

    assert profile["status"] == "blocked"
    assert profile["annotation_count"] == 1
    assert profile["invalid_annotation_rows"] == 1
    assert profile["small_object_ratio"] == 1.0
    assert profile["blocking_issues"]


def test_quality_profile_degrades_safely_when_yaml_is_unavailable() -> None:
    profile = inspect_dataset_quality(_dataset(None))

    assert profile["status"] == "metadata_only"
    assert profile["quality_score"] == 75
    assert profile["blocking_issues"] == []


def test_quality_profile_blocks_yaml_without_resolvable_images(tmp_path: Path) -> None:
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: missing/images\nnames: [leak]\n", encoding="utf-8")

    profile = inspect_dataset_quality(_dataset(data_yaml))

    assert profile["status"] == "blocked"
    assert profile["quality_score"] == 0
    assert "no image files" in profile["blocking_issues"][0]


def test_quality_profile_reports_declared_class_without_annotations(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "a.jpg").write_bytes(b"image")
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nnames: [leak, person]\n", encoding="utf-8")
    dataset = _dataset(data_yaml).model_copy(update={"classes": ["leak", "person"]})

    profile = inspect_dataset_quality(dataset)

    assert profile["status"] == "inspected"
    assert profile["class_distribution"] == {"leak": 1, "person": 0}
    assert profile["unobserved_classes"] == ["person"]
    assert any("without annotations" in warning for warning in profile["warnings"])
