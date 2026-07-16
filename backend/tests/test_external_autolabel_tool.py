from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backend.app.services.agents.external_autolabel_tool import (
    ExternalAutolabelRequest,
    ExternalAutolabelToolConfig,
    build_external_autolabel_command,
    run_external_autolabel,
)


def _make_tool_root(tmp_path: Path) -> Path:
    root = tmp_path / "auto-label-project"
    (root / "scripts").mkdir(parents=True)
    (root / "configs").mkdir(parents=True)
    (root / "scripts" / "run_batch.ps1").write_text("# test", encoding="utf-8")
    (root / "configs" / "autolabel.yaml").write_text("pipeline_id: test", encoding="utf-8")
    return root


def test_external_autolabel_command_defaults_to_real_models(tmp_path: Path) -> None:
    root = _make_tool_root(tmp_path)
    raw_images = tmp_path / "leak_packages"
    raw_images.mkdir()
    config = ExternalAutolabelToolConfig(
        project_root=root,
        config_path=root / "configs" / "autolabel.yaml",
        batch_script=root / "scripts" / "run_batch.ps1",
        default_raw_images=raw_images,
    )

    command, cwd = build_external_autolabel_command(
        ExternalAutolabelRequest(
            batch_name="gds_leak_real",
            batch_size=8,
            workers=2,
        ),
        config=config,
    )

    assert cwd == root
    assert "-DryRunModels" not in command
    assert command[:4] == ["powershell", "-ExecutionPolicy", "Bypass", "-File"]
    assert str(root / "scripts" / "run_batch.ps1") in command
    assert command[command.index("-RawImages") + 1] == str(raw_images)
    assert command[command.index("-BatchSize") + 1] == "8"
    assert command[command.index("-Workers") + 1] == "2"
    assert "-VideoFrameStride" not in command


def test_external_autolabel_only_passes_video_options_when_videos_are_used(tmp_path: Path) -> None:
    root = _make_tool_root(tmp_path)
    raw_images = tmp_path / "raw_images"
    raw_videos = tmp_path / "raw_videos"
    raw_images.mkdir()
    raw_videos.mkdir()
    config = ExternalAutolabelToolConfig(
        project_root=root,
        config_path=root / "configs" / "autolabel.yaml",
        batch_script=root / "scripts" / "run_batch.ps1",
        default_raw_images=raw_images,
    )

    image_only, _cwd = build_external_autolabel_command(
        ExternalAutolabelRequest(
            batch_name="images_only",
            raw_images=str(raw_images),
            video_frame_stride=30,
        ),
        config=config,
    )
    with_video, _cwd = build_external_autolabel_command(
        ExternalAutolabelRequest(
            batch_name="with_video",
            raw_images=str(raw_images),
            raw_videos=str(raw_videos),
            video_frame_stride=30,
            video_max_frames=10,
        ),
        config=config,
    )

    assert "-VideoFrameStride" not in image_only
    assert with_video[with_video.index("-VideoFrameStride") + 1] == "30"
    assert with_video[with_video.index("-VideoMaxFrames") + 1] == "10"


def test_external_autolabel_can_explicitly_enable_dry_run_models(tmp_path: Path) -> None:
    root = _make_tool_root(tmp_path)
    raw_images = tmp_path / "raw_images"
    raw_images.mkdir()
    config = ExternalAutolabelToolConfig(
        project_root=root,
        config_path=root / "configs" / "autolabel.yaml",
        batch_script=root / "scripts" / "run_batch.ps1",
        default_raw_images=raw_images,
    )

    command, _cwd = build_external_autolabel_command(
        ExternalAutolabelRequest(batch_name="gds_dry_check", dry_run_models=True),
        config=config,
    )

    assert "-DryRunModels" in command


def test_run_external_autolabel_uses_subprocess_without_shell(tmp_path: Path) -> None:
    root = _make_tool_root(tmp_path)
    raw_images = tmp_path / "raw_images"
    raw_images.mkdir()
    config = ExternalAutolabelToolConfig(
        project_root=root,
        config_path=root / "configs" / "autolabel.yaml",
        batch_script=root / "scripts" / "run_batch.ps1",
        default_raw_images=raw_images,
    )
    calls: list[dict] = []

    def fake_runner(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, 0, stdout="ok\n", stderr="")

    result = run_external_autolabel(
        ExternalAutolabelRequest(batch_name="gds_real", batch_size=4),
        config=config,
        runner=fake_runner,
    )

    assert result.returncode == 0
    assert result.stdout_tail == "ok"
    assert calls[0]["cwd"] == str(root)
    assert calls[0]["shell"] is False
    assert "-DryRunModels" not in calls[0]["command"]


def test_run_external_autolabel_prefers_configured_python_on_path(tmp_path: Path) -> None:
    root = _make_tool_root(tmp_path)
    raw_images = tmp_path / "raw_images"
    raw_images.mkdir()
    python_dir = tmp_path / "python311"
    python_dir.mkdir()
    python_executable = python_dir / "python.exe"
    python_executable.write_text("", encoding="utf-8")
    config = ExternalAutolabelToolConfig(
        project_root=root,
        config_path=root / "configs" / "autolabel.yaml",
        batch_script=root / "scripts" / "run_batch.ps1",
        default_raw_images=raw_images,
        python_executable=python_executable,
    )
    calls: list[dict] = []

    def fake_runner(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, 0, stdout="ok\n", stderr="")

    run_external_autolabel(
        ExternalAutolabelRequest(batch_name="gds_real"),
        config=config,
        runner=fake_runner,
    )

    env_path = calls[0]["env"]["PATH"]
    assert env_path.split(";")[0] == str(python_dir)


def test_external_autolabel_rejects_run_root_outside_managed_runs(tmp_path: Path) -> None:
    root = _make_tool_root(tmp_path)
    raw_images = tmp_path / "raw_images"
    raw_images.mkdir()
    config = ExternalAutolabelToolConfig(
        project_root=root,
        config_path=root / "configs" / "autolabel.yaml",
        batch_script=root / "scripts" / "run_batch.ps1",
        default_raw_images=raw_images,
    )

    with pytest.raises(ValueError, match="run_root must stay under"):
        build_external_autolabel_command(
            ExternalAutolabelRequest(
                batch_name="escape",
                run_root=str(tmp_path / "outside"),
            ),
            config=config,
        )
