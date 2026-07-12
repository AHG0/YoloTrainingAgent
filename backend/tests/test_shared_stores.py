"""Stores test: 验证 JsonFileStore 的 upsert/get/list/predicate/delete + 坏文件容错。"""
from __future__ import annotations

from pathlib import Path

from backend.app.models.autolabel import (
    AutoLabelSample,
    ImageAsset,
)
from backend.app.models.model_eval import ErrorCase
from backend.app.stores._base import JsonFileStore
from backend.app.stores.autolabel_store import AutoLabelSampleStore
from backend.app.stores.error_case_store import ErrorCaseStore


def _make_sample(sample_id: str) -> AutoLabelSample:
    return AutoLabelSample(
        sample_id=sample_id,
        image_asset=ImageAsset(
            image_id=f"{sample_id}_img",
            image_uri=f"data/uploads/{sample_id}.jpg",
            width=640,
            height=480,
            source_type="manual_upload",
        ),
    )


def _make_error_case(case_id: str, version_id: str, alarm_type: str = "person_detect") -> ErrorCase:
    return ErrorCase(
        case_id=case_id,
        version_id=version_id,
        alarm_type=alarm_type,
        camera_area="A1",
        error_type="false_positive",
    )


def test_upsert_then_get_roundtrip(tmp_path: Path) -> None:
    store = AutoLabelSampleStore(directory=tmp_path / "samples")
    sample = _make_sample("s_001")
    store.upsert(sample)

    loaded = store.get("s_001")
    assert loaded is not None
    assert loaded.sample_id == "s_001"
    assert loaded.image_asset.width == 640


def test_list_predicate_and_count(tmp_path: Path) -> None:
    store = ErrorCaseStore(directory=tmp_path / "errors")
    store.upsert(_make_error_case("e_001", "v1"))
    store.upsert(_make_error_case("e_002", "v1"))
    store.upsert(_make_error_case("e_003", "v2", alarm_type="water_leak"))

    v1_items = store.by_version("v1")
    assert {item.case_id for item in v1_items} == {"e_001", "e_002"}
    assert store.count(predicate=lambda c: c.alarm_type == "water_leak") == 1


def test_delete_removes_file(tmp_path: Path) -> None:
    store = AutoLabelSampleStore(directory=tmp_path / "samples")
    store.upsert(_make_sample("to_delete"))
    assert store.delete("to_delete") is True
    assert store.get("to_delete") is None
    assert store.delete("to_delete") is False  # idempotent


def test_corrupt_file_is_skipped_during_list(tmp_path: Path) -> None:
    directory = tmp_path / "samples"
    directory.mkdir(parents=True)
    store = AutoLabelSampleStore(directory=directory)
    store.upsert(_make_sample("ok_sample"))

    # 写一份故意坏的 JSON
    (directory / "broken.json").write_text("{ not valid json", encoding="utf-8")

    items = store.list()
    assert [item.sample_id for item in items] == ["ok_sample"]


def test_empty_id_rejected(tmp_path: Path) -> None:
    store: JsonFileStore[ErrorCase] = ErrorCaseStore(directory=tmp_path / "errors")
    item = _make_error_case("", "v1")
    try:
        store.upsert(item)
    except ValueError as exc:
        assert "case_id" in str(exc) or "id_attr" in str(exc).lower() or "cannot be empty" in str(exc)
    else:
        raise AssertionError("expected ValueError for empty id")


def test_path_traversal_id_rejected(tmp_path: Path) -> None:
    store = ErrorCaseStore(directory=tmp_path / "errors")
    item = _make_error_case("../outside", "v1")

    try:
        store.upsert(item)
    except ValueError as exc:
        assert "unsafe" in str(exc)
    else:
        raise AssertionError("expected unsafe item id to be rejected")

    assert not (tmp_path / "outside.json").exists()
