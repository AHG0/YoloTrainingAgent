from __future__ import annotations

from pathlib import Path

import yaml

from backend.app.services.datasets import dataset_service as ds_module
from backend.app.services.datasets.dataset_service import (
    ExternalYoloDatasetRequest,
    register_external_yolo_dataset,
)
from backend.app.services.trainer import trainer_runner
from backend.app.stores.dataset_version_store import DatasetVersionStore


def _touch_images(directory: Path, count: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        (directory / f"img_{idx:03d}.jpg").write_bytes(b"fake")


def test_register_external_yolo_dataset_writes_training_ready_data_yaml(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = tmp_path / "water leakage.v4i.yolo26"
    _touch_images(dataset_root / "train" / "images", 2)
    _touch_images(dataset_root / "valid" / "images", 1)
    _touch_images(dataset_root / "test" / "images", 1)
    source_yaml = dataset_root / "data.yaml"
    source_yaml.write_text(
        "\n".join(
            [
                "train: ../train/images",
                "val: ../valid/images",
                "test: ../test/images",
                "nc: 1",
                "names: ['Standing Water']",
            ]
        ),
        encoding="utf-8",
    )

    versions = DatasetVersionStore(directory=tmp_path / "versions")
    monkeypatch.setattr(ds_module, "dataset_version_store", versions)
    monkeypatch.setattr(trainer_runner, "dataset_version_store", versions)

    dv = register_external_yolo_dataset(
        ExternalYoloDatasetRequest(
            dataset_id="ds_public_water_leak_v4",
            task="water_leak",
            data_yaml_path=str(source_yaml),
            source_uri=str(dataset_root),
            notes="public Roboflow water leakage dataset",
        ),
        managed_root=tmp_path / "managed_external",
    )

    assert dv.source_type == "external_yolo"
    assert dv.source_uri == str(dataset_root)
    assert dv.classes == ["Standing Water"]
    assert dv.sample_count == 4
    assert dv.data_yaml_path is not None

    normalized_yaml = Path(dv.data_yaml_path)
    assert normalized_yaml.exists()
    parsed = yaml.safe_load(normalized_yaml.read_text(encoding="utf-8"))
    assert Path(parsed["train"]).exists()
    assert Path(parsed["val"]).exists()
    assert Path(parsed["test"]).exists()
    assert Path(parsed["train"]).resolve() == (dataset_root / "train" / "images").resolve()

    assert trainer_runner._resolve_data_yaml(dv.dataset_id) == normalized_yaml


def test_external_dataset_counts_shared_release_split_once(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "frozen_release"
    _touch_images(dataset_root / "images" / "test", 3)
    source_yaml = tmp_path / "holdout_specs" / "data.yaml"
    source_yaml.parent.mkdir(parents=True)
    source_yaml.write_text(
        "\n".join([
            f"path: {dataset_root.as_posix()}",
            "train: images/test",
            "val: images/test",
            "names: ['water_leak']",
        ]),
        encoding="utf-8",
    )
    versions = DatasetVersionStore(directory=tmp_path / "versions")
    monkeypatch.setattr(ds_module, "dataset_version_store", versions)

    version = register_external_yolo_dataset(
        ExternalYoloDatasetRequest(
            dataset_id="ds_release_blind_v1",
            task="water_leak",
            data_yaml_path=str(source_yaml),
            purpose="holdout",
            is_holdout_locked=True,
            evaluation_role="release",
            blind=True,
        ),
        managed_root=tmp_path / "managed_external",
    )

    assert version.sample_count == 3
