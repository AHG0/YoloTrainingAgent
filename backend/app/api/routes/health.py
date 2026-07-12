from pathlib import Path

from fastapi import APIRouter, Response, status

from backend.app.core.config import PROJECT_ROOT, settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "env": settings.app_env}


@router.get("/ready")
def readiness_check(response: Response) -> dict[str, object]:
    checks = {
        "data_directory": (PROJECT_ROOT / "data").is_dir(),
        "config_file": (PROJECT_ROOT / "configs" / "agent.yaml").is_file(),
    }
    ready = all(checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ready" if ready else "not_ready", "checks": checks}
