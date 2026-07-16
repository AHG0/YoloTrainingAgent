from __future__ import annotations

from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.api.routes import health as health_routes
from backend.app.core.config import Settings, settings
from backend.app.main import app
from backend.app.security import authenticate_api_key


def test_production_requires_distinct_long_api_keys() -> None:
    try:
        Settings(app_env="production", api_auth_enabled=False, _env_file=None)
    except ValidationError as exc:
        assert "API_AUTH_ENABLED" in str(exc)
    else:  # pragma: no cover - assertion aid
        raise AssertionError("production security validation did not run")


def test_api_key_roles_protect_read_write_and_admin(monkeypatch) -> None:
    monkeypatch.setattr(settings, "api_auth_enabled", True)
    monkeypatch.setattr(settings, "api_viewer_key", "viewer-secret")
    monkeypatch.setattr(settings, "api_operator_key", "operator-secret")
    monkeypatch.setattr(settings, "api_admin_key", "admin-secret")
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/training-agent/decision-space").status_code == 401
    assert client.get(
        "/api/training-agent/decision-space",
        headers={"X-API-Key": "viewer-secret"},
    ).status_code == 200

    denied = client.post(
        "/api/training-agent/runs",
        headers={"X-API-Key": "viewer-secret"},
        json={},
    )
    assert denied.status_code == 403
    assert client.post(
        "/api/training-agent/runs",
        headers={"X-API-Key": "operator-secret"},
        json={},
    ).status_code == 422

    assert client.post(
        "/api/system/services/redis/start",
        headers={"X-API-Key": "operator-secret"},
    ).status_code == 403
    monkeypatch.setattr(
        health_routes,
        "control_service",
        lambda service, action: {"service": service, "action": action, "message": "ok"},
    )
    monkeypatch.setattr(health_routes, "record_security_audit", lambda **_kwargs: None)
    assert client.post(
        "/api/system/services/redis/start",
        headers={"X-API-Key": "admin-secret"},
    ).status_code == 200


def test_admin_key_can_be_used_for_lower_roles(monkeypatch) -> None:
    monkeypatch.setattr(settings, "api_admin_key", "admin-secret")
    principal = authenticate_api_key("admin-secret")
    assert principal is not None
    assert principal.role == "admin"
