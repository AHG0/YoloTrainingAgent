from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app.api.routes import health as health_routes
from backend.app.main import app


def test_health_check() -> None:
    client = TestClient(app)

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readiness_check() -> None:
    client = TestClient(app)
    response = client.get("/api/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert all(response.json()["checks"].values())


def _service(key: str, *, healthy: bool = True, state: str = "online") -> dict:
    return health_routes._service_result(
        key,
        key,
        state=state,
        healthy=healthy,
        detail=f"{key} detail",
        latency_ms=1,
    )


def test_required_services_status_reports_complete_readiness(monkeypatch) -> None:
    monkeypatch.setattr(health_routes, "_probe_redis", lambda: _service("redis"))
    monkeypatch.setattr(health_routes, "_probe_celery", lambda: _service("celery"))
    monkeypatch.setattr(health_routes, "_probe_ollama", lambda: _service("ollama"))
    monkeypatch.setattr(health_routes, "_probe_training_runtime", lambda: _service("runtime"))
    monkeypatch.setattr(health_routes, "_probe_storage", lambda: _service("storage"))

    response = TestClient(app).get("/api/system/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["planning_ready"] is True
    assert payload["training_ready"] is True
    assert payload["autonomous_training_ready"] is True
    assert payload["healthy_count"] == payload["total_count"] == 6
    assert {item["key"] for item in payload["services"]} == {
        "api",
        "redis",
        "celery",
        "ollama",
        "runtime",
        "storage",
    }


def test_required_services_status_skips_celery_when_redis_is_offline(monkeypatch) -> None:
    monkeypatch.setattr(
        health_routes,
        "_probe_redis",
        lambda: _service("redis", healthy=False, state="offline"),
    )

    def should_not_probe_celery() -> dict:
        raise AssertionError("Celery must not be probed while Redis is offline")

    monkeypatch.setattr(health_routes, "_probe_celery", should_not_probe_celery)
    monkeypatch.setattr(health_routes, "_probe_ollama", lambda: _service("ollama"))
    monkeypatch.setattr(health_routes, "_probe_training_runtime", lambda: _service("runtime"))
    monkeypatch.setattr(health_routes, "_probe_storage", lambda: _service("storage"))

    response = TestClient(app).get("/api/system/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["planning_ready"] is True
    assert payload["training_ready"] is False
    assert payload["autonomous_training_ready"] is False
    celery = next(item for item in payload["services"] if item["key"] == "celery")
    assert celery["state"] == "offline"
    assert "Redis" in celery["detail"]


def test_local_service_control_endpoint(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_control(service: str, action: str) -> dict[str, str]:
        calls.append((service, action))
        return {"service": service, "action": action, "message": "ok"}

    monkeypatch.setattr(health_routes, "control_service", fake_control)

    response = TestClient(app).post("/api/system/services/redis/start")

    assert response.status_code == 200
    assert response.json() == {"service": "redis", "action": "start", "message": "ok"}
    assert calls == [("redis", "start")]


def test_service_control_conflict_is_returned_to_dashboard(monkeypatch) -> None:
    def fake_control(_service: str, _action: str) -> dict[str, str]:
        raise health_routes.ServiceControlError("training is active", status_code=409)

    monkeypatch.setattr(health_routes, "control_service", fake_control)

    response = TestClient(app).post("/api/system/services/celery/stop")

    assert response.status_code == 409
    assert response.json()["detail"] == "training is active"


def test_system_overview_does_not_block_on_cold_service_probes(monkeypatch) -> None:
    submitted: list[object] = []

    class FakeExecutor:
        def submit(self, callback):
            submitted.append(callback)

    monkeypatch.setattr(health_routes, "_PROBE_EXECUTOR", FakeExecutor())
    monkeypatch.setattr(health_routes, "_SYSTEM_STATUS_CACHE", None)
    monkeypatch.setattr(health_routes, "_SYSTEM_STATUS_REFRESHING", False)
    monkeypatch.setattr(health_routes, "_RUNTIME_CACHE", None)
    monkeypatch.setattr(health_routes, "_RUNTIME_REFRESHING", False)

    response = TestClient(app).get("/api/system/overview")

    assert response.status_code == 200
    payload = response.json()
    assert payload["system_status"] is None
    assert isinstance(payload["agent_runs"], list)
    assert isinstance(payload["experiments"], list)
    assert isinstance(payload["datasets"], list)
    assert isinstance(payload["jobs"], list)
    assert payload["loaded_at"]
    assert len(submitted) == 2


def test_system_overview_reuses_cached_service_status(monkeypatch) -> None:
    cached = {"status": "ready", "services": []}
    monkeypatch.setattr(health_routes, "_SYSTEM_STATUS_CACHE", (health_routes.monotonic(), cached))
    monkeypatch.setattr(health_routes, "_SYSTEM_STATUS_REFRESHING", False)
    monkeypatch.setattr(health_routes, "_RUNTIME_CACHE", (health_routes.monotonic(), {"cuda_available": True}))

    response = TestClient(app).get("/api/system/overview")

    assert response.status_code == 200
    assert response.json()["system_status"] == cached


def test_overview_summary_uses_all_domain_records_and_terminal_denominators() -> None:
    calls = [
        SimpleNamespace(tool="select_dataset", outcome="succeeded"),
        SimpleNamespace(tool="select_dataset", outcome="failed"),
        SimpleNamespace(tool="submit_training", outcome="skipped"),
    ]
    runs = [
        SimpleNamespace(status="completed", tool_calls=calls, job_id="job-ok", experiment_id="exp-ok"),
        SimpleNamespace(status="completed", tool_calls=[], job_id="job-missing", experiment_id="exp-missing"),
        SimpleNamespace(status="failed", tool_calls=[], job_id=None, experiment_id=None),
        SimpleNamespace(status="submitted", tool_calls=[], job_id=None, experiment_id=None),
    ]
    jobs = [
        SimpleNamespace(job_id="job-ok", status="succeeded", task="water_leak", progress={}, weights_path="best.pt", elapsed_ms=1200),
        SimpleNamespace(job_id="job-failed", status="failed", task="water_leak", progress={"epoch": 3, "resume_available": True}, weights_path=None, elapsed_ms=300),
        SimpleNamespace(job_id="job-running", status="running", task="person_detect", progress={}, weights_path=None, elapsed_ms=0),
    ]
    experiments = [
        SimpleNamespace(experiment_id="exp-ok", job_id="job-ok", status="succeeded", improved=True, decision="keep"),
        SimpleNamespace(experiment_id="exp-orphan", job_id="job-missing", status="rejected", improved=False, decision="reject"),
        SimpleNamespace(experiment_id="exp-baseline", job_id=None, status="succeeded", improved=None, decision="keep"),
        SimpleNamespace(experiment_id="exp-running", job_id=None, status="running", improved=None, decision="pending"),
    ]
    datasets = [
        SimpleNamespace(task="water_leak", purpose="training", sample_count=100, is_holdout_locked=False),
        SimpleNamespace(task="water_leak", purpose="holdout", sample_count=20, is_holdout_locked=True),
        SimpleNamespace(task="person_detect", purpose="training", sample_count=0, is_holdout_locked=False),
    ]

    summary = health_routes._overview_summary(runs, experiments, datasets, jobs)

    assert summary["agent_runs"]["workflow_success_rate"] == 0.6667
    assert summary["agent_runs"]["verified_training_completed"] == 1
    assert summary["agent_runs"]["verified_training_terminal"] == 1
    assert summary["agent_runs"]["verified_training_success_rate"] == 1.0
    assert {key: summary["tool_calls"][key] for key in (
        "total", "succeeded", "failed", "skipped", "reliability_rate"
    )} == {"total": 3, "succeeded": 1, "failed": 1, "skipped": 1, "reliability_rate": 0.5}
    assert summary["tool_calls"]["by_tool"]["select_dataset"] == {
        "total": 2, "succeeded": 1, "failed": 1, "skipped": 0, "reliability_rate": 0.5,
    }
    assert summary["jobs"]["success_rate"] == 0.5
    assert summary["jobs"]["submission_failures"] == 0
    assert summary["jobs"]["training_failures"] == 1
    assert summary["jobs"]["resumable"] == 1
    assert summary["jobs"]["weights_produced"] == 1
    assert summary["jobs"]["average_success_duration_ms"] == 1200
    assert summary["jobs"]["by_task"]["water_leak"]["total"] == 2
    assert summary["experiments"]["terminal"] == 3
    assert summary["experiments"]["comparable"] == 2
    assert summary["experiments"]["improved"] == 1
    assert summary["experiments"]["retained"] == 2
    assert summary["experiments"]["cold_start_baselines"] == 1
    assert summary["experiments"]["improvement_rate"] == 0.5
    assert summary["experiments"]["retention_rate"] == 0.6667
    assert summary["datasets"]["training_ready_versions"] == 1
    assert summary["datasets"]["training_ready_samples"] == 100
    assert summary["datasets"]["locked_holdouts"] == 1
    assert summary["record_integrity"] == {
        "runs_with_job_ref": 2,
        "missing_job_refs": 1,
        "runs_with_experiment_ref": 2,
        "missing_experiment_refs": 1,
        "experiments_with_job_ref": 2,
        "missing_experiment_job_refs": 1,
    }
