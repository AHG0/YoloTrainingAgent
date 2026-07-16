from __future__ import annotations

import pytest

from backend.app.services import system_control


def test_start_celery_requires_redis(monkeypatch) -> None:
    monkeypatch.setattr(system_control, "_redis_online", lambda: False)

    with pytest.raises(system_control.ServiceControlError, match="先启动 Redis") as exc_info:
        system_control._start_celery()

    assert exc_info.value.status_code == 409


def test_start_celery_only_starts_missing_control_worker(monkeypatch) -> None:
    settings = system_control.settings
    state = {
        settings.agent_control_task_queue: False,
        settings.trainer_task_queue: True,
        settings.evaluation_task_queue: True,
    }
    started: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(system_control, "_redis_online", lambda: True)
    monkeypatch.setattr(system_control, "_celery_queue_availability", lambda: state.copy())

    def start_process(name: str, command: list[str]) -> int:
        started.append((name, command))
        state[settings.agent_control_task_queue] = True
        return 123

    monkeypatch.setattr(system_control, "_start_managed_process", start_process)
    monkeypatch.setattr(system_control, "_wait_until", lambda check, expected, timeout=8: check() is expected)

    message = system_control._start_celery()

    assert message == "Celery 控制 Worker已启动"
    assert [name for name, _command in started] == ["celery-control"]
    assert f"--queues={settings.agent_control_task_queue}" in started[0][1]


def test_start_celery_rejects_partial_gpu_worker(monkeypatch) -> None:
    settings = system_control.settings
    monkeypatch.setattr(system_control, "_redis_online", lambda: True)
    monkeypatch.setattr(
        system_control,
        "_celery_queue_availability",
        lambda: {
            settings.agent_control_task_queue: True,
            settings.trainer_task_queue: True,
            settings.evaluation_task_queue: False,
        },
    )

    with pytest.raises(system_control.ServiceControlError, match="GPU Worker 只监听了部分队列") as exc_info:
        system_control._start_celery()

    assert exc_info.value.status_code == 409


def test_stop_redis_rejects_active_training_jobs(monkeypatch) -> None:
    monkeypatch.setattr(system_control, "_redis_online", lambda: True)
    monkeypatch.setattr(system_control, "_active_celery_jobs", lambda: ["job_running"])

    with pytest.raises(system_control.ServiceControlError, match="禁止停止 Redis") as exc_info:
        system_control._stop_redis()

    assert exc_info.value.status_code == 409


def test_stop_celery_rejects_active_training_jobs(monkeypatch) -> None:
    monkeypatch.setattr(system_control, "_active_celery_jobs", lambda: ["job_running"])

    with pytest.raises(system_control.ServiceControlError, match="禁止停止 Celery") as exc_info:
        system_control._stop_celery()

    assert exc_info.value.status_code == 409
