from __future__ import annotations

from pathlib import Path

from backend.app.core.config import Settings
from backend.app.startup_check import collect_startup_report


def _project_layout(root: Path) -> None:
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "agent.yaml").write_text("agents: {}\n", encoding="utf-8")
    (root / "configs" / "training_decision_space.yaml").write_text("version: test\n", encoding="utf-8")
    (root / "data").mkdir()


def test_startup_report_accepts_writable_json_layout(tmp_path: Path) -> None:
    _project_layout(tmp_path)

    report = collect_startup_report(
        Settings(storage_backend="json"),
        project_root=tmp_path,
    )

    assert report["status"] == "ready"
    assert report["checks"]["persistence"]["ok"] is True
    assert report["full_import"] is False


def test_startup_report_explains_missing_required_config(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()

    report = collect_startup_report(
        Settings(storage_backend="json"),
        project_root=tmp_path,
    )

    assert report["status"] == "failed"
    assert any("agent.yaml" in error for error in report["errors"])


def test_startup_report_probes_configured_database(tmp_path: Path) -> None:
    _project_layout(tmp_path)
    probed: list[str] = []
    config = Settings(
        storage_backend="mysql",
        database_url="mysql+pymysql://user:secret@db.example/gdsagent",
    )

    report = collect_startup_report(
        config,
        project_root=tmp_path,
        database_probe=lambda url: probed.append(url),
    )

    assert report["status"] == "ready"
    assert probed == [config.database_url]
