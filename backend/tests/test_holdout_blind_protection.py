"""盲测发布集（blind release holdout）泄漏防护专项测试。

README 承诺：发布集的路径、样本 ID 和内部说明在注册响应及普通查询 API 中都会被脱敏，
发布 Holdout 不进入规划上下文，盲测只读取冻结候选与 blind=true 的发布集。

本文件把这条安全承诺固化为可执行断言，覆盖两类防线：
1. 表示层脱敏：`_public_dataset()` 覆盖到的注册/列表/详情端点；
2. 执行层拦截：导出端点不得把 blind 集内容复制到磁盘（脱敏之外的第二道防线）。

第 2 类是本轮新发现的缺口——表示层已脱敏，但导出 API 仍可直接导出盲测集内容，
使盲测“盲”的属性失效。相关用例在修复前应为 FAIL，用于证明缺陷真实存在。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import backend.app.api.routes.datasets as datasets_routes
from backend.app.main import app
from backend.app.models.dataset import DatasetSplit, DatasetVersion
from backend.app.services.datasets import BlindHoldoutExportDenied

client = TestClient(app)

_SECRET_YAML = "D:/secret/release_holdout/data.yaml"
_SECRET_URI = "D:/secret/release_holdout/images"
_SECRET_NOTES = "内部说明：2026 发布盲测集，含 300 张困难样本与人工复核结论"


def _blind_dataset() -> DatasetVersion:
    """发布盲测集：evaluation_role=release 且 blind=true（模型层强制绑定）。"""
    return DatasetVersion(
        dataset_id="ds_release_blind",
        task="water_leak",
        source_type="external_yolo",
        purpose="holdout",
        evaluation_role="release",
        blind=True,
        is_holdout_locked=True,
        data_yaml_path=_SECRET_YAML,
        source_uri=_SECRET_URI,
        notes=_SECRET_NOTES,
        sample_count=2,
        split=DatasetSplit(train_sample_ids=["s1"], val_sample_ids=["s2"]),
    )


def _plain_dataset() -> DatasetVersion:
    """普通训练数据集，不应被脱敏。"""
    return DatasetVersion(
        dataset_id="ds_training_v1",
        task="water_leak",
        source_type="external_yolo",
        purpose="training",
        evaluation_role="none",
        blind=False,
        data_yaml_path="D:/datasets/training/data.yaml",
        source_uri="D:/datasets/training/images",
        notes="常规训练集",
        sample_count=2,
        split=DatasetSplit(train_sample_ids=["t1"], val_sample_ids=["t2"]),
    )


class _FakeStore:
    def __init__(self, items: list[DatasetVersion]) -> None:
        self._items = {item.dataset_id: item for item in items}

    def get(self, dataset_id: str) -> DatasetVersion | None:
        return self._items.get(dataset_id)

    def list(self) -> list[DatasetVersion]:
        return list(self._items.values())


@pytest.fixture()
def install_store(monkeypatch):
    def _install(*items: DatasetVersion) -> None:
        monkeypatch.setattr(datasets_routes, "dataset_version_store", _FakeStore(list(items)))

    return _install


def _fake_export(monkeypatch, calls: list, known: set[str] | None = None) -> None:
    """替换真实导出实现：只记录调用，不触碰磁盘。

    ``known`` 非空时模拟真实实现的 not-found 行为，用于验证 404 分支。
    """
    def _run(dataset_id: str, export_root=None):
        if known is not None and dataset_id not in known:
            raise ValueError(f"dataset_version not found: {dataset_id}")
        calls.append({"dataset_id": dataset_id, "export_root": export_root})
        return SimpleNamespace(
            dataset_id=dataset_id,
            export_root=str(export_root or "managed"),
            train_count=1,
            val_count=1,
            classes=["water_leak"],
            missing_images=[],
            skipped_no_box=0,
            skipped_qc_failed=0,
            warnings=[],
        )

    monkeypatch.setattr(datasets_routes, "export_dataset", _run)


# ---------------------------------------------------------------------------
# 表示层脱敏
# ---------------------------------------------------------------------------

def test_register_response_masks_blind_holdout(monkeypatch, install_store) -> None:
    install_store()
    captured: dict = {}

    def _fake_register(request):
        captured["request"] = request
        return _blind_dataset()

    monkeypatch.setattr(datasets_routes, "register_external_yolo_dataset", _fake_register)

    response = client.post(
        "/api/datasets/external-yolo",
        json={
            "dataset_id": "ds_release_blind",
            "data_yaml_path": _SECRET_YAML,
            "source_uri": _SECRET_URI,
            "evaluation_role": "release",
            "blind": True,
            "purpose": "holdout",
            "is_holdout_locked": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["source_uri"] is None, "盲测集存储路径被泄漏到注册响应"
    assert payload["data_yaml_path"] is None, "盲测集 data.yaml 路径被泄漏到注册响应"
    assert _SECRET_NOTES not in str(payload), "盲测集内部说明被泄漏到注册响应"
    assert payload["split"] == {"train_sample_ids": [], "val_sample_ids": [], "holdout_sample_ids": []}
    assert payload["blind"] is True


def test_register_response_keeps_plain_dataset(monkeypatch, install_store) -> None:
    install_store()
    monkeypatch.setattr(
        datasets_routes, "register_external_yolo_dataset", lambda request: _plain_dataset()
    )

    response = client.post(
        "/api/datasets/external-yolo",
        json={"dataset_id": "ds_training_v1", "data_yaml_path": "D:/datasets/training/data.yaml"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["data_yaml_path"] == "D:/datasets/training/data.yaml"
    assert payload["notes"] == "常规训练集"


def test_list_datasets_masks_blind_entry(install_store) -> None:
    install_store(_blind_dataset(), _plain_dataset())

    payload = client.get("/api/datasets").json()
    by_id = {item["dataset_id"]: item for item in payload}

    assert by_id["ds_release_blind"]["source_uri"] is None
    assert by_id["ds_release_blind"]["data_yaml_path"] is None
    assert by_id["ds_release_blind"]["split"]["train_sample_ids"] == []
    # 普通数据集不受影响
    assert by_id["ds_training_v1"]["data_yaml_path"] == "D:/datasets/training/data.yaml"


def test_get_dataset_masks_blind_entry(install_store) -> None:
    install_store(_blind_dataset())

    payload = client.get("/api/datasets/ds_release_blind").json()

    assert payload["source_uri"] is None
    assert payload["data_yaml_path"] is None
    assert _SECRET_NOTES not in str(payload["notes"])
    assert payload["split"] == {"train_sample_ids": [], "val_sample_ids": [], "holdout_sample_ids": []}


def test_get_dataset_keeps_plain_entry(install_store) -> None:
    install_store(_plain_dataset())

    payload = client.get("/api/datasets/ds_training_v1").json()

    assert payload["data_yaml_path"] == "D:/datasets/training/data.yaml"
    assert payload["source_uri"] == "D:/datasets/training/images"


# ---------------------------------------------------------------------------
# 执行层拦截：导出不得绕过脱敏
# ---------------------------------------------------------------------------

def test_export_dataset_service_refuses_blind_holdout(monkeypatch) -> None:
    """服务层是根本防线：任何调用方（含未来新增 API）都不得导出盲测集。"""
    import backend.app.services.datasets.dataset_service as dataset_service

    monkeypatch.setattr(
        dataset_service, "dataset_version_store", _FakeStore([_blind_dataset()])
    )

    with pytest.raises(BlindHoldoutExportDenied, match="blind release holdout"):
        dataset_service.export_dataset("ds_release_blind")


@pytest.mark.parametrize("endpoint", ["export", "export-yolo"])
def test_export_endpoint_maps_denial_to_403(monkeypatch, install_store, endpoint) -> None:
    """API 层：服务层拒绝必须映射为 403，而不是被当成普通参数错误。"""
    install_store(_blind_dataset())

    def _deny(dataset_id, export_root=None):
        raise BlindHoldoutExportDenied(dataset_id)

    monkeypatch.setattr(datasets_routes, "export_dataset", _deny)

    response = client.post(f"/api/datasets/ds_release_blind/{endpoint}", json=None)

    assert response.status_code == 403
    assert "blind release holdout" in response.json()["detail"]


def test_export_allows_plain_dataset(monkeypatch, install_store) -> None:
    """回归保护：普通数据集仍然可以正常导出。"""
    install_store(_plain_dataset())
    calls: list = []
    _fake_export(monkeypatch, calls)

    response = client.post("/api/datasets/ds_training_v1/export", json=None)

    assert response.status_code == 200
    assert len(calls) == 1
    assert calls[0]["dataset_id"] == "ds_training_v1"


def test_export_unknown_dataset_returns_404(monkeypatch, install_store) -> None:
    install_store()
    calls: list = []
    _fake_export(monkeypatch, calls, known=set())

    response = client.post("/api/datasets/ds_missing/export", json=None)

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# 模型层约束回归
# ---------------------------------------------------------------------------

def test_release_role_requires_blind() -> None:
    with pytest.raises(ValueError, match="must be blind"):
        DatasetVersion(
            dataset_id="ds_bad",
            task="water_leak",
            source_type="external_yolo",
            purpose="holdout",
            evaluation_role="release",
            blind=False,
            is_holdout_locked=True,
        )


def test_blind_reserved_for_release_role() -> None:
    with pytest.raises(ValueError, match="reserved for release holdout"):
        DatasetVersion(
            dataset_id="ds_bad2",
            task="water_leak",
            source_type="external_yolo",
            purpose="holdout",
            evaluation_role="development",
            blind=True,
            is_holdout_locked=True,
        )


def test_holdout_purpose_requires_lock() -> None:
    with pytest.raises(ValueError, match="is_holdout_locked"):
        DatasetVersion(
            dataset_id="ds_bad3",
            task="water_leak",
            source_type="external_yolo",
            purpose="holdout",
            evaluation_role="none",
            is_holdout_locked=False,
        )
