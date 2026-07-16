from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_request_id_is_generated_and_echoed() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/health")
    request_id = response.headers.get("x-request-id")
    assert response.status_code == 200
    assert request_id
    assert len(request_id) <= 128


def test_valid_caller_request_id_is_preserved() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/health", headers={"X-Request-ID": "run.audit-123"})
    assert response.headers["x-request-id"] == "run.audit-123"


def test_invalid_request_id_is_replaced() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/health", headers={"X-Request-ID": "bad id with spaces"})
    assert response.headers["x-request-id"] != "bad id with spaces"


def test_metrics_export_http_and_domain_families() -> None:
    with TestClient(create_app()) as client:
        client.get("/api/health")
        response = client.get("/metrics")
    assert response.status_code == 200
    assert "gdsagent_http_requests_total" in response.text
    assert 'route="/api/health"' in response.text
    assert "gdsagent_domain_metrics_available 1" in response.text
    assert "gdsagent_training_jobs" in response.text
