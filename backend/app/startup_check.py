"""Fast, side-effect-light backend startup validation.

The Windows launcher calls this module before Uvicorn.  Normal startup avoids
importing every API route twice; ``--full`` remains available for deployment
checks that need to prove the complete ASGI application can be constructed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

from backend.app.core.config import PROJECT_ROOT, Settings, settings

REQUIRED_MODULES = ("fastapi", "uvicorn", "pydantic", "sqlalchemy", "celery")
REQUIRED_PATHS = ("configs/agent.yaml", "configs/training_decision_space.yaml", "data")


def _probe_database(database_url: str) -> None:
    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5} if database_url.startswith("mysql+") else {},
    )
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    finally:
        engine.dispose()


def _probe_json_storage(data_root: Path) -> None:
    if not data_root.is_dir():
        raise FileNotFoundError(f"data directory does not exist: {data_root}")
    with tempfile.NamedTemporaryFile(prefix=".startup-", dir=data_root, delete=True):
        pass


def collect_startup_report(
    config: Settings = settings,
    *,
    project_root: Path = PROJECT_ROOT,
    full_import: bool = False,
    database_probe: Callable[[str], None] = _probe_database,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for module_name in REQUIRED_MODULES:
        available = importlib.util.find_spec(module_name) is not None
        checks[f"module:{module_name}"] = {"ok": available}
        if not available:
            errors.append(f"required Python module is unavailable: {module_name}")

    for relative_path in REQUIRED_PATHS:
        path = project_root / relative_path
        available = path.is_dir() if relative_path == "data" else path.is_file()
        checks[f"path:{relative_path}"] = {"ok": available, "path": str(path)}
        if not available:
            errors.append(f"required project path is missing: {path}")

    backend = config.storage_backend.strip().lower()
    try:
        if backend == "json":
            _probe_json_storage(project_root / "data")
        elif backend in {"mysql", "sqlalchemy"}:
            database_probe(config.database_url)
        else:
            raise ValueError(f"unsupported STORAGE_BACKEND: {config.storage_backend!r}")
        checks["persistence"] = {"ok": True, "backend": backend}
    except Exception as exc:
        checks["persistence"] = {
            "ok": False,
            "backend": backend,
            "error": f"{exc.__class__.__name__}: {exc}",
        }
        errors.append(f"persistence preflight failed: {exc}")

    if full_import and not errors:
        try:
            from backend.app.main import app

            checks["asgi_application"] = {"ok": bool(app.title), "title": app.title}
        except Exception as exc:
            checks["asgi_application"] = {
                "ok": False,
                "error": f"{exc.__class__.__name__}: {exc}",
            }
            errors.append(f"ASGI application import failed: {exc}")

    return {
        "status": "ready" if not errors else "failed",
        "app": config.app_name,
        "environment": config.app_env,
        "storage_backend": backend,
        "full_import": full_import,
        "checks": checks,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate backend startup requirements.")
    parser.add_argument("--full", action="store_true", help="also construct the complete FastAPI application")
    arguments = parser.parse_args()
    report = collect_startup_report(full_import=arguments.full)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
