from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Literal

import httpx

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.stores import training_job_store

ServiceKey = Literal["redis", "celery", "ollama"]
ServiceAction = Literal["start", "stop"]

_CONTROL_ROOT = PROJECT_ROOT / "data" / "agent_shared" / "service_manager"
_ACTION_LOCK = Lock()


class ServiceControlError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def control_service(service: ServiceKey, action: ServiceAction) -> dict[str, str]:
    with _ACTION_LOCK:
        handler = {
            ("redis", "start"): _start_redis,
            ("redis", "stop"): _stop_redis,
            ("celery", "start"): _start_celery,
            ("celery", "stop"): _stop_celery,
            ("ollama", "start"): _start_ollama,
            ("ollama", "stop"): _stop_ollama,
        }[(service, action)]
        message = handler()
        return {"service": service, "action": action, "message": message}


def _hidden_process_kwargs() -> dict[str, int]:
    if os.name != "nt":
        return {}
    return {"creationflags": subprocess.CREATE_NO_WINDOW}


def _run(command: list[str], *, timeout: float = 60) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            **_hidden_process_kwargs(),
        )
    except FileNotFoundError as exc:
        raise ServiceControlError(f"找不到命令：{command[0]}", status_code=503) from exc
    except subprocess.TimeoutExpired as exc:
        raise ServiceControlError(f"服务命令执行超时：{command[0]}", status_code=504) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "unknown error").strip().replace("\n", " ")
        raise ServiceControlError(
            f"服务命令执行失败：{detail[:300]}",
            status_code=503,
        )
    return result


def _docker_command() -> str:
    command = shutil.which("docker")
    if not command:
        raise ServiceControlError("未找到 Docker，请先安装并启动 Docker Desktop", status_code=503)
    return command


def _redis_online() -> bool:
    try:
        from redis import Redis
        from redis.backoff import NoBackoff
        from redis.retry import Retry

        client = Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=0.3,
            socket_timeout=0.3,
            retry=Retry(NoBackoff(), 0),
        )
        try:
            return bool(client.ping())
        finally:
            client.close()
    except Exception:
        return False


def _celery_online() -> bool:
    return all(_celery_queue_availability().values())


def _celery_queue_availability() -> dict[str, bool]:
    required = {
        settings.agent_control_task_queue: False,
        settings.trainer_task_queue: False,
        settings.evaluation_task_queue: False,
    }
    if not _redis_online():
        return required
    from backend.app.services.trainer.trainer_service import celery_queue_availability

    return {queue: bool(celery_queue_availability().get(queue)) for queue in required}


def _ollama_online() -> bool:
    try:
        with httpx.Client(timeout=0.5, trust_env=False) as client:
            response = client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
        return response.is_success
    except Exception:
        return False


def _wait_until(check, expected: bool, timeout: float = 8) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if bool(check()) is expected:
            return True
        time.sleep(0.4)
    return bool(check()) is expected


def _active_celery_jobs() -> list[str]:
    from backend.app.services.trainer.trainer_service import active_celery_jobs

    pending = [
        item.job_id
        for item in training_job_store.list(
            lambda job: job.execution_backend == "celery" and job.status == "pending"
        )
    ]
    active = [job.job_id for job, _state in active_celery_jobs()]
    return list(dict.fromkeys([*pending, *active]))


def _start_redis() -> str:
    if _redis_online():
        return "Redis 已经开启"
    _run([_docker_command(), "compose", "up", "-d", "redis"], timeout=90)
    if not _wait_until(_redis_online, True):
        raise ServiceControlError("Redis 容器已提交启动，但健康检查仍未通过", status_code=503)
    return "Redis 已启动"


def _stop_redis() -> str:
    if not _redis_online():
        return "Redis 已经停止"
    jobs = _active_celery_jobs()
    if jobs:
        raise ServiceControlError(
            f"仍有 {len(jobs)} 个训练任务处于运行或排队状态，禁止停止 Redis",
            status_code=409,
        )
    if _celery_online():
        raise ServiceControlError("请先停止 Celery Worker，再停止 Redis", status_code=409)
    _run([_docker_command(), "compose", "stop", "redis"], timeout=60)
    if not _wait_until(_redis_online, False):
        raise ServiceControlError("Redis 停止命令已执行，但端口仍可连接", status_code=503)
    return "Redis 已停止"


def _service_log(name: str) -> tuple[Path, Path]:
    _CONTROL_ROOT.mkdir(parents=True, exist_ok=True)
    return _CONTROL_ROOT / f"{name}.log", _CONTROL_ROOT / f"{name}.pid"


def _start_managed_process(name: str, command: list[str]) -> int:
    log_path, pid_path = _service_log(name)
    with log_path.open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            **_hidden_process_kwargs(),
        )
    pid_path.write_text(str(process.pid), encoding="utf-8")
    return process.pid


def _project_python() -> str:
    """Use the project runtime for workers even if FastAPI was started incorrectly."""
    candidates = (
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "bin" / "python",
    )
    return str(next((path for path in candidates if path.is_file()), Path(sys.executable)))


def _read_managed_pid(name: str) -> int | None:
    _log_path, pid_path = _service_log(name)
    try:
        return int(pid_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _clear_managed_pid(name: str) -> None:
    _log_path, pid_path = _service_log(name)
    try:
        pid_path.unlink(missing_ok=True)
    except OSError:
        pass


def _terminate_managed_process(name: str) -> bool:
    pid = _read_managed_pid(name)
    if pid is None:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        _clear_managed_pid(name)
        return False
    _clear_managed_pid(name)
    return True


def _start_celery() -> str:
    if not _redis_online():
        raise ServiceControlError("请先启动 Redis", status_code=409)
    availability = _celery_queue_availability()
    if all(availability.values()):
        return "Celery Worker 已经开启"
    trainer_ready = availability[settings.trainer_task_queue]
    evaluation_ready = availability[settings.evaluation_task_queue]
    if trainer_ready != evaluation_ready:
        raise ServiceControlError(
            "GPU Worker 只监听了部分队列。请先停止旧 Worker，再由系统同时启动训练与评估队列，"
            "避免同一张 GPU 被两个进程并发占用",
            status_code=409,
        )

    started: list[str] = []
    if not availability[settings.agent_control_task_queue]:
        _start_managed_process(
            "celery-control",
            [
                _project_python(),
                "-m",
                "celery",
                "-A",
                "backend.app.tasks.celery_app.celery_app",
                "worker",
                "--loglevel=INFO",
                f"--queues={settings.agent_control_task_queue}",
                "--pool=threads",
                "--concurrency=4",
                "--hostname=gdsagent-control@%h",
            ],
        )
        started.append("celery-control")
    if not trainer_ready:
        _start_managed_process(
            "celery-gpu",
            [
                _project_python(),
                "-m",
                "celery",
                "-A",
                "backend.app.tasks.celery_app.celery_app",
                "worker",
                "--loglevel=INFO",
                f"--queues={settings.trainer_task_queue},{settings.evaluation_task_queue}",
                "--pool=solo",
                "--concurrency=1",
                "--hostname=gdsagent-gpu@%h",
            ],
        )
        started.append("celery-gpu")
    # Importing PyTorch and probing CUDA is intentionally part of the worker
    # boot contract. On Windows that cold-start can exceed the previous
    # 12-second UI timeout even on a healthy GPU runtime, causing the service
    # manager to kill a worker just before it becomes ready.
    if not _wait_until(_celery_online, True, timeout=45):
        for process_name in started:
            _terminate_managed_process(process_name)
        raise ServiceControlError(
            "Celery Worker 已启动进程，但必需队列尚未全部就绪："
            f"{settings.agent_control_task_queue}、{settings.trainer_task_queue}、"
            f"{settings.evaluation_task_queue}",
            status_code=503,
        )
    labels = {
        "celery-control": "控制 Worker",
        "celery-gpu": "GPU Worker",
    }
    return f"Celery {'、'.join(labels[name] for name in started)}已启动"


def _stop_celery() -> str:
    jobs = _active_celery_jobs()
    if jobs:
        raise ServiceControlError(
            f"仍有 {len(jobs)} 个训练任务处于运行或排队状态，禁止停止 Celery Worker",
            status_code=409,
        )
    if not _celery_online():
        _terminate_managed_process("celery-control")
        _terminate_managed_process("celery-gpu")
        _terminate_managed_process("celery")
        return "Celery Worker 已经停止"
    try:
        from backend.app.tasks.celery_app import celery_app

        celery_app.control.broadcast("shutdown")
    except Exception as exc:
        terminated = any((
            _terminate_managed_process("celery-control"),
            _terminate_managed_process("celery-gpu"),
            _terminate_managed_process("celery"),
        ))
        if not terminated:
            raise ServiceControlError(f"无法通知 Celery Worker 停止：{exc}", status_code=503) from exc
    if not _wait_until(_celery_online, False, timeout=8):
        _terminate_managed_process("celery-control")
        _terminate_managed_process("celery-gpu")
        _terminate_managed_process("celery")
    if _celery_online():
        raise ServiceControlError("Celery Worker 未能停止，请检查外部启动的 Worker", status_code=503)
    _clear_managed_pid("celery-control")
    _clear_managed_pid("celery-gpu")
    _clear_managed_pid("celery")
    return "Celery Worker 已停止"


def _start_ollama() -> str:
    if _ollama_online():
        return "Ollama 已经开启"
    command = shutil.which("ollama")
    if not command:
        raise ServiceControlError("未找到 Ollama，请先安装 Ollama", status_code=503)
    _start_managed_process("ollama", [command, "serve"])
    if not _wait_until(_ollama_online, True, timeout=12):
        _terminate_managed_process("ollama")
        raise ServiceControlError("Ollama 进程已启动，但 11434 接口仍不可用", status_code=503)
    return "Ollama 已启动"


def _stop_ollama() -> str:
    if not _ollama_online():
        _terminate_managed_process("ollama")
        return "Ollama 已经停止"
    terminated = _terminate_managed_process("ollama")
    if not terminated:
        if os.name == "nt":
            _run(["taskkill", "/IM", "ollama.exe", "/T", "/F"], timeout=15)
        else:
            _run(["pkill", "-f", "ollama serve"], timeout=15)
    if not _wait_until(_ollama_online, False):
        raise ServiceControlError("Ollama 停止命令已执行，但接口仍可访问", status_code=503)
    _clear_managed_pid("ollama")
    return "Ollama 已停止"
