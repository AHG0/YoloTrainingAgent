from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.api.routes import model_eval as model_eval_route
from backend.app.main import app
from backend.app.stores.model_version_store import ModelVersionStore

client = TestClient(app)


def test_bulk_error_cases_reject_unknown_model_version(tmp_path, monkeypatch) -> None:
    versions = ModelVersionStore(directory=tmp_path / "versions")
    monkeypatch.setattr(model_eval_route, "model_version_store", versions)

    response = client.post(
        "/api/model-eval/errors/bulk",
        json=[{
            "case_id": "case_unknown",
            "version_id": "missing_version",
            "alarm_type": "water_leak",
            "camera_area": "A1",
            "error_type": "false_positive",
        }],
    )

    assert response.status_code == 400
    assert "missing_version" in response.json()["detail"]


def test_upload_images_rejects_non_image_extension() -> None:
    response = client.post(
        "/api/uploads/images",
        files=[("files", ("payload.txt", b"not an image", "text/plain"))],
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success_count"] == 0
    assert payload["failed_count"] == 1
    assert "unsupported image type" in payload["images"][0]["message"]


def test_upload_images_rejects_non_image_bytes_with_image_extension() -> None:
    response = client.post(
        "/api/uploads/images",
        files=[("files", ("disguised.png", b"<script>alert(1)</script>", "image/png"))],
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success_count"] == 0
    assert payload["failed_count"] == 1
    assert "not a valid image" in payload["images"][0]["message"]


def test_alarm_image_upload_rejects_empty_file() -> None:
    response = client.post(
        "/api/alarms/upload-image",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Image file is empty"


def test_trainer_rejects_zero_epochs_before_enqueue() -> None:
    response = client.post(
        "/api/trainer/jobs",
        json={"dataset_id": "does_not_matter", "epochs": 0},
    )

    assert response.status_code == 422
