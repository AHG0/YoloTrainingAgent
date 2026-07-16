from __future__ import annotations

import csv
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.core.time import now_compact, timestamp_iso
from backend.app.models.autolabel import BatchRun, BatchSampleSummary
from backend.app.stores import batch_run_store


def _now_compact() -> str:
    return now_compact()


def _tail(text: str, limit: int = 4000) -> str:
    value = (text or "").strip()
    if len(value) <= limit:
        return value
    return value[-limit:]


@dataclass(frozen=True)
class ExternalAutolabelToolConfig:
    project_root: Path
    config_path: Path
    batch_script: Path
    default_raw_images: Path | None = None
    default_raw_videos: Path | None = None
    default_dry_run_models: bool = False
    powershell_executable: str = "powershell"
    python_executable: Path | None = None

    @classmethod
    def from_settings(cls) -> "ExternalAutolabelToolConfig":
        project_root = Path(settings.autolabel_tool_project_root)
        python_executable = (
            Path(settings.autolabel_tool_python_executable)
            if settings.autolabel_tool_python_executable
            else None
        )
        return cls(
            project_root=project_root,
            config_path=_resolve_tool_path(project_root, settings.autolabel_tool_config_path),
            batch_script=_resolve_tool_path(project_root, settings.autolabel_tool_batch_script),
            default_raw_images=(
                Path(settings.autolabel_tool_default_raw_images)
                if settings.autolabel_tool_default_raw_images
                else None
            ),
            default_raw_videos=(
                Path(settings.autolabel_tool_default_raw_videos)
                if settings.autolabel_tool_default_raw_videos
                else None
            ),
            default_dry_run_models=settings.autolabel_tool_dry_run_models,
            powershell_executable=settings.autolabel_tool_powershell,
            python_executable=python_executable,
        )


class ExternalAutolabelRequest(BaseModel):
    batch_name: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}$",
    )
    run_root: str | None = None
    raw_images: str | None = None
    raw_videos: str | None = None
    video_frame_stride: int | None = Field(default=None, ge=1)
    video_max_frames: int | None = Field(default=None, ge=1, le=1_000_000)
    batch_size: int | None = Field(default=None, ge=1, le=4096)
    workers: int | None = Field(default=None, ge=1, le=32)
    dry_run_models: bool = False
    no_classify: bool = False
    update_export_status: bool = True
    timeout_seconds: int | None = Field(default=None, ge=1, le=86_400)


class ExternalAutolabelResult(BaseModel):
    batch_name: str
    returncode: int
    command: list[str]
    cwd: str
    stdout_tail: str = ""
    stderr_tail: str = ""
    run_root: str
    manifest_path: str
    metadata_dir: str
    labelstudio_json: str


def _read_manifest_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _read_labelstudio_count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return 0
    return len(payload) if isinstance(payload, list) else 0


def _external_artifact_paths(run_root: Path) -> dict[str, str]:
    return {
        "run_root": str(run_root),
        "image_sequence": str(run_root / "image_sequence"),
        "manifest": str(run_root / "manifest.csv"),
        "metadata": str(run_root / "processed" / "metadata"),
        "exports": str(run_root / "exports"),
        "labelstudio_json": str(run_root / "exports" / "labelstudio_import.json"),
    }


def _build_external_batch_run(
    *,
    batch_name: str,
    run_root: Path,
    returncode: int = 0,
    stdout_tail: str = "",
    stderr_tail: str = "",
) -> BatchRun:
    manifest_path = run_root / "manifest.csv"
    labelstudio_json = run_root / "exports" / "labelstudio_import.json"
    rows = _read_manifest_rows(manifest_path)
    total_rows = len(rows)
    exported_count = _read_labelstudio_count(labelstudio_json)
    has_error = returncode != 0
    ok_count = exported_count if not has_error else 0
    no_box_count = max(0, total_rows - ok_count) if not has_error else 0

    samples = [
        BatchSampleSummary(
            sample_id=row.get("sample_id") or row.get("image_id") or f"{batch_name}_{idx}",
            status="ok" if idx < ok_count else ("json_error" if has_error else "no_box"),
            object_count=1 if idx < ok_count else 0,
            issue_flags=[] if idx < ok_count else (["external_tool_failed"] if has_error else ["no_exported_label"]),
        )
        for idx, row in enumerate(rows[:200])
    ]

    started_at = timestamp_iso(run_root.stat().st_mtime) if run_root.exists() else _now_compact()
    return BatchRun(
        batch_id=batch_name,
        pipeline_id="external_autolabel_tool",
        pipeline_version="auto-label-project",
        started_at=started_at,
        finished_at=started_at,
        total_rows=total_rows,
        ok_count=ok_count,
        no_box_count=no_box_count,
        json_error_count=1 if has_error else 0,
        samples=samples,
        config_snapshot={
            "tool_project_root": settings.autolabel_tool_project_root,
            "source": "external_autolabel_tool",
        },
        export_uri=str(labelstudio_json) if labelstudio_json.exists() else None,
        artifact_paths=_external_artifact_paths(run_root),
        qc_report={
            "total_rows": total_rows,
            "exported_rows": exported_count,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        },
    )


def sync_external_autolabel_runs(limit: int | None = None) -> list[BatchRun]:
    cfg = ExternalAutolabelToolConfig.from_settings()
    runs_root = cfg.project_root / "data" / "runs"
    if not runs_root.exists():
        return []
    run_dirs = [path for path in runs_root.iterdir() if path.is_dir()]
    run_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    if limit is not None:
        run_dirs = run_dirs[:limit]

    synced: list[BatchRun] = []
    for run_root in run_dirs:
        batch = _build_external_batch_run(batch_name=run_root.name, run_root=run_root)
        synced.append(batch_run_store.upsert(batch))
    return synced


def _resolve_tool_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _require_existing(path: Path, label: str) -> None:
    if not path.exists():
        raise ValueError(f"{label} not found: {path}")


def _subprocess_env(config: ExternalAutolabelToolConfig) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    if config.python_executable is not None:
        _require_existing(config.python_executable, "auto-label Python executable")
        python_dir = str(config.python_executable.parent)
        current_path = env.get("PATH", "")
        env["PATH"] = python_dir if not current_path else f"{python_dir}{os.pathsep}{current_path}"
    return env


def build_external_autolabel_command(
    request: ExternalAutolabelRequest,
    *,
    config: ExternalAutolabelToolConfig | None = None,
) -> tuple[list[str], Path]:
    cfg = config or ExternalAutolabelToolConfig.from_settings()
    _require_existing(cfg.project_root, "auto-label-project root")
    _require_existing(cfg.batch_script, "auto-label batch script")
    _require_existing(cfg.config_path, "auto-label config")

    batch_name = request.batch_name or f"gds_leak_{_now_compact()}"
    raw_images = Path(request.raw_images) if request.raw_images else cfg.default_raw_images
    raw_videos = Path(request.raw_videos) if request.raw_videos else cfg.default_raw_videos
    if raw_images is not None:
        _require_existing(raw_images, "raw images path")
    if raw_videos is not None:
        _require_existing(raw_videos, "raw videos path")

    command = [
        cfg.powershell_executable,
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(cfg.batch_script),
        "-Config",
        str(cfg.config_path),
        "-BatchName",
        batch_name,
    ]
    if request.run_root:
        command += ["-RunRoot", str(_expected_run_root(request, cfg.project_root, batch_name))]
    if raw_images is not None:
        command += ["-RawImages", str(raw_images)]
    if raw_videos is not None:
        command += ["-RawVideos", str(raw_videos)]
    if raw_videos is not None and request.video_frame_stride is not None:
        command += ["-VideoFrameStride", str(request.video_frame_stride)]
    if raw_videos is not None and request.video_max_frames is not None:
        command += ["-VideoMaxFrames", str(request.video_max_frames)]
    if request.batch_size is not None:
        command += ["-BatchSize", str(request.batch_size)]
    if request.workers is not None:
        command += ["-Workers", str(request.workers)]
    if request.dry_run_models or cfg.default_dry_run_models:
        command.append("-DryRunModels")
    if request.no_classify:
        command.append("-NoClassify")
    if request.update_export_status:
        command.append("-UpdateExportStatus")
    return command, cfg.project_root


def _expected_run_root(
    request: ExternalAutolabelRequest,
    project_root: Path,
    batch_name: str,
) -> Path:
    allowed_root = (project_root / "data" / "runs").resolve()
    if request.run_root:
        run_root = Path(request.run_root)
        resolved = (run_root if run_root.is_absolute() else project_root / run_root).resolve()
    else:
        resolved = (allowed_root / batch_name).resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(f"run_root must stay under {allowed_root}") from exc
    return resolved


def run_external_autolabel(
    request: ExternalAutolabelRequest,
    *,
    config: ExternalAutolabelToolConfig | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> ExternalAutolabelResult:
    should_persist = config is None
    cfg = config or ExternalAutolabelToolConfig.from_settings()
    command, cwd = build_external_autolabel_command(request, config=cfg)
    batch_name = command[command.index("-BatchName") + 1]
    completed = runner(
        command,
        cwd=str(cwd),
        env=_subprocess_env(cfg),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        shell=False,
        check=False,
        timeout=request.timeout_seconds,
    )
    run_root = _expected_run_root(request, cwd, batch_name)
    result = ExternalAutolabelResult(
        batch_name=batch_name,
        returncode=int(completed.returncode),
        command=command,
        cwd=str(cwd),
        stdout_tail=_tail(completed.stdout or ""),
        stderr_tail=_tail(completed.stderr or ""),
        run_root=str(run_root),
        manifest_path=str(run_root / "manifest.csv"),
        metadata_dir=str(run_root / "processed" / "metadata"),
        labelstudio_json=str(run_root / "exports" / "labelstudio_import.json"),
    )
    if should_persist:
        batch_run_store.upsert(
            _build_external_batch_run(
                batch_name=batch_name,
                run_root=run_root,
                returncode=int(completed.returncode),
                stdout_tail=result.stdout_tail,
                stderr_tail=result.stderr_tail,
            )
        )
    return result
