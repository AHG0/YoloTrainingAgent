from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import monotonic, perf_counter
from typing import Any, Literal

import httpx
from fastapi import APIRouter, HTTPException, Request, Response, status

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.time import now_iso
from backend.app.security import Principal, record_security_audit
from backend.app.services.system_control import ServiceControlError, control_service
from backend.app.stores import (
    core_repositories,
    dataset_version_store,
    experiment_store,
    training_agent_run_store,
    training_job_store,
)

router = APIRouter(tags=["health"])
_PROBE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="health-probe")
_SYSTEM_STATUS_TTL_SECONDS = 15.0
_SYSTEM_STATUS_LOCK = Lock()
_SYSTEM_STATUS_CACHE: tuple[float, dict[str, Any]] | None = None
_SYSTEM_STATUS_REFRESHING = False
_RUNTIME_TTL_SECONDS = 30.0
_RUNTIME_CACHE: tuple[float, dict[str, Any]] | None = None
_RUNTIME_REFRESHING = False
_OVERVIEW_SUMMARY_LOCK = Lock()
_OVERVIEW_SUMMARY_CACHE: tuple[float, dict[str, Any]] | None = None
_OVERVIEW_SUMMARY_REFRESHING = False


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "env": settings.app_env}


@router.get("/ready")
def readiness_check(response: Response) -> dict[str, object]:
    checks = {
        "data_directory": (PROJECT_ROOT / "data").is_dir(),
        "config_file": (PROJECT_ROOT / "configs" / "agent.yaml").is_file(),
    }
    if settings.storage_backend.lower() == "mysql":
        checks["mysql"] = bool(_probe_database()["healthy"])
    ready = all(checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ready" if ready else "not_ready", "checks": checks}


def _service_result(
    key: str,
    name: str,
    *,
    state: str,
    healthy: bool,
    detail: str,
    latency_ms: int | None = None,
    running: bool | None = None,
    controllable: bool = False,
) -> dict[str, Any]:
    return {
        "key": key,
        "name": name,
        "state": state,
        "healthy": healthy,
        "required": True,
        "running": healthy if running is None else running,
        "controllable": controllable,
        "detail": detail,
        "latency_ms": latency_ms,
    }


def _error_detail(exc: Exception) -> str:
    message = str(exc).strip().replace("\n", " ")
    return f"{exc.__class__.__name__}: {message[:160]}" if message else exc.__class__.__name__


def _probe_storage() -> dict[str, Any]:
    data_ready = (PROJECT_ROOT / "data").is_dir()
    config_ready = (PROJECT_ROOT / "configs" / "agent.yaml").is_file()
    healthy = data_ready and config_ready
    missing = [
        label
        for label, ready in (("data 目录", data_ready), ("agent.yaml", config_ready))
        if not ready
    ]
    detail = "数据目录与系统配置可用" if healthy else f"缺少：{'、'.join(missing)}"
    return _service_result(
        "storage",
        "数据与配置",
        state="online" if healthy else "offline",
        healthy=healthy,
        detail=detail,
    )


def _probe_redis() -> dict[str, Any]:
    started = perf_counter()
    try:
        from redis import Redis

        timeout = max(0.2, settings.trainer_queue_probe_timeout_seconds)
        client = Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=timeout,
            socket_timeout=timeout,
        )
        try:
            healthy = bool(client.ping())
        finally:
            client.close()
        return _service_result(
            "redis",
            "任务队列（Redis）",
            state="online" if healthy else "offline",
            healthy=healthy,
            detail="任务队列与结果存储可连接" if healthy else "Redis 连接检查未通过",
            latency_ms=round((perf_counter() - started) * 1000),
            controllable=True,
        )
    except Exception as exc:
        return _service_result(
            "redis",
            "任务队列（Redis）",
            state="offline",
            healthy=False,
            detail=_error_detail(exc),
            latency_ms=round((perf_counter() - started) * 1000),
            controllable=True,
        )


def _probe_celery() -> dict[str, Any]:
    started = perf_counter()
    try:
        from backend.app.services.trainer.trainer_service import (
            active_celery_jobs,
            celery_queue_availability,
        )

        availability = celery_queue_availability()
        missing = [queue for queue, ready in availability.items() if not ready]
        running_jobs = active_celery_jobs()
        if not missing:
            return _service_result(
                "celery",
                "训练执行器",
                state="busy" if running_jobs else "online",
                healthy=True,
                detail=(
                    f"正在执行 {len(running_jobs)} 个训练任务；控制与 GPU 队列均可用"
                    if running_jobs
                    else "控制、训练与评估队列均已就绪"
                ),
                latency_ms=round((perf_counter() - started) * 1000),
                controllable=True,
            )

        return _service_result(
            "celery",
            "训练执行器",
            state="degraded" if any(availability.values()) else "offline",
            healthy=False,
            detail=f"缺少队列执行进程：{'、'.join(sorted(missing))}",
            latency_ms=round((perf_counter() - started) * 1000),
            controllable=True,
        )
    except Exception as exc:
        return _service_result(
            "celery",
            "训练执行器",
            state="offline",
            healthy=False,
            detail=_error_detail(exc),
            latency_ms=round((perf_counter() - started) * 1000),
            controllable=True,
        )


def _probe_ollama() -> dict[str, Any]:
    started = perf_counter()
    model = settings.training_agent_llm_model
    try:
        with httpx.Client(
            timeout=max(0.5, settings.trainer_queue_probe_timeout_seconds),
            trust_env=False,
        ) as client:
            response = client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
        response.raise_for_status()
        payload = response.json()
        models = {
            str(item.get("name") or item.get("model"))
            for item in payload.get("models", [])
            if isinstance(item, dict) and (item.get("name") or item.get("model"))
        }
        model_ready = model in models
        return _service_result(
            "ollama",
            "模型服务（Ollama）",
            state="online" if model_ready else "degraded",
            healthy=model_ready,
            running=True,
            controllable=True,
            detail=(
                f"规划模型 {model} 已就绪"
                if model_ready
                else f"Ollama 已开启，但缺少规划模型 {model}"
            ),
            latency_ms=round((perf_counter() - started) * 1000),
        )
    except Exception as exc:
        return _service_result(
            "ollama",
            "模型服务（Ollama）",
            state="offline",
            healthy=False,
            detail=_error_detail(exc),
            latency_ms=round((perf_counter() - started) * 1000),
            running=False,
            controllable=True,
        )


def _probe_training_runtime() -> dict[str, Any]:
    started = perf_counter()
    try:
        from backend.app.services.trainer.trainer_runner import runtime_snapshot

        runtime = runtime_snapshot()
        ultralytics_ready = bool(runtime.get("ultralytics_installed"))
        cuda_ready = bool(runtime.get("cuda_available"))
        healthy = ultralytics_ready and (cuda_ready or not settings.trainer_require_gpu)
        if not ultralytics_ready:
            detail = "Ultralytics 未安装"
        elif settings.trainer_require_gpu and not cuda_ready:
            detail = "项目要求 GPU，但 CUDA 当前不可用"
        elif cuda_ready:
            device = runtime.get("cuda_device_name") or runtime.get("recommended_device") or "CUDA"
            memory = runtime.get("cuda_total_memory_gb")
            detail = f"{device}{f' · {memory} GB' if memory else ''}"
        else:
            detail = "CPU 训练运行时可用"
        return _service_result(
            "runtime",
            "GPU 训练环境",
            state="online" if healthy else "offline",
            healthy=healthy,
            detail=detail,
            latency_ms=round((perf_counter() - started) * 1000),
        )
    except Exception as exc:
        return _service_result(
            "runtime",
            "GPU 训练环境",
            state="offline",
            healthy=False,
            detail=_error_detail(exc),
            latency_ms=round((perf_counter() - started) * 1000),
        )


def _probe_database() -> dict[str, Any]:
    started = perf_counter()
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 2},
        )
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        finally:
            engine.dispose()
        return _service_result(
            "database",
            "记录数据库（MySQL）",
            state="online",
            healthy=True,
            detail="训练、实验与执行记录可读写",
            latency_ms=round((perf_counter() - started) * 1000),
        )
    except Exception as exc:
        return _service_result(
            "database",
            "记录数据库（MySQL）",
            state="offline",
            healthy=False,
            detail=_error_detail(exc),
            latency_ms=round((perf_counter() - started) * 1000),
        )


def _probe_required_services() -> dict[str, Any]:
    """Run the comparatively expensive dependency probes once."""
    redis_future = _PROBE_EXECUTOR.submit(_probe_redis)
    ollama_future = _PROBE_EXECUTOR.submit(_probe_ollama)
    runtime_future = _PROBE_EXECUTOR.submit(_probe_training_runtime)
    storage_future = _PROBE_EXECUTOR.submit(_probe_storage)
    database_future = (
        _PROBE_EXECUTOR.submit(_probe_database)
        if settings.storage_backend.lower() == "mysql"
        else None
    )
    redis_status = redis_future.result()
    celery_status = (
        _probe_celery()
        if redis_status["healthy"]
        else _service_result(
            "celery",
            "训练执行器",
            state="offline",
            healthy=False,
            detail="Redis 未连接，跳过 Worker 探测",
            controllable=True,
        )
    )
    services = [
        _service_result(
            "api",
            "后端接口",
            state="online",
            healthy=True,
            detail="后端接口可访问",
            latency_ms=0,
        ),
        redis_status,
        celery_status,
        ollama_future.result(),
        runtime_future.result(),
        storage_future.result(),
    ]
    if database_future is not None:
        services.append(database_future.result())
    healthy = {item["key"]: bool(item["healthy"]) for item in services}
    persistence_keys = ("database",) if database_future is not None else ()
    planning_ready = all(healthy.get(key, False) for key in ("api", "ollama", "storage", *persistence_keys))
    training_ready = all(
        healthy.get(key, False)
        for key in ("api", "redis", "celery", "runtime", "storage", *persistence_keys)
    )
    autonomous_training_ready = planning_ready and training_ready
    return {
        "status": "ready" if autonomous_training_ready else "degraded",
        "planning_ready": planning_ready,
        "training_ready": training_ready,
        "autonomous_training_ready": autonomous_training_ready,
        "healthy_count": sum(healthy.values()),
        "total_count": len(services),
        "checked_at": now_iso(),
        "services": services,
    }


def _store_system_status(payload: dict[str, Any]) -> dict[str, Any]:
    global _SYSTEM_STATUS_CACHE
    with _SYSTEM_STATUS_LOCK:
        _SYSTEM_STATUS_CACHE = (monotonic(), payload)
    return payload


def _refresh_system_status_in_background() -> None:
    global _SYSTEM_STATUS_REFRESHING
    try:
        _store_system_status(_probe_required_services())
    finally:
        with _SYSTEM_STATUS_LOCK:
            _SYSTEM_STATUS_REFRESHING = False


def _cached_system_status(*, allow_stale: bool, refresh_async: bool) -> dict[str, Any] | None:
    global _SYSTEM_STATUS_REFRESHING
    now = monotonic()
    with _SYSTEM_STATUS_LOCK:
        cached = _SYSTEM_STATUS_CACHE
        fresh = cached is not None and now - cached[0] < _SYSTEM_STATUS_TTL_SECONDS
        if fresh:
            return cached[1]
        stale = cached[1] if cached is not None and allow_stale else None
        if refresh_async and not _SYSTEM_STATUS_REFRESHING:
            _SYSTEM_STATUS_REFRESHING = True
            _PROBE_EXECUTOR.submit(_refresh_system_status_in_background)
        return stale


def _refresh_runtime_in_background() -> None:
    global _RUNTIME_CACHE, _RUNTIME_REFRESHING
    try:
        from backend.app.services.trainer.trainer_runner import runtime_snapshot

        snapshot = runtime_snapshot()
        with _SYSTEM_STATUS_LOCK:
            _RUNTIME_CACHE = (monotonic(), snapshot)
    finally:
        with _SYSTEM_STATUS_LOCK:
            _RUNTIME_REFRESHING = False


def _cached_runtime_snapshot() -> dict[str, Any] | None:
    global _RUNTIME_REFRESHING
    now = monotonic()
    with _SYSTEM_STATUS_LOCK:
        cached = _RUNTIME_CACHE
        if cached is not None and now - cached[0] < _RUNTIME_TTL_SECONDS:
            return cached[1]
        stale = cached[1] if cached is not None else None
        if not _RUNTIME_REFRESHING:
            _RUNTIME_REFRESHING = True
            _PROBE_EXECUTOR.submit(_refresh_runtime_in_background)
        return stale


@router.get("/system/status")
def required_services_status(refresh: bool = True) -> dict[str, Any]:
    """Return stable cached status for navigation, or explicitly refresh it."""
    if not refresh:
        cached = _cached_system_status(allow_stale=True, refresh_async=True)
        if cached is not None:
            return cached
    return _store_system_status(_probe_required_services())


def _status_counts(items: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.status] = counts.get(item.status, 0) + 1
    return counts


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _overview_summary(
    agent_runs: list[Any], experiments: list[Any], datasets: list[Any], jobs: list[Any]
) -> dict[str, Any]:
    terminal_runs = [item for item in agent_runs if item.status in {"completed", "failed"}]
    completed_runs = [item for item in terminal_runs if item.status == "completed"]
    terminal_execute_runs = [
        item for item in terminal_runs
        if getattr(getattr(item, "request", None), "mode", "execute") == "execute"
    ]
    jobs_by_id = {item.job_id: item for item in jobs}
    experiment_ids = {item.experiment_id for item in experiments}
    terminal_training_job_ids = {
        item.job_id for item in jobs
        if item.status in {"succeeded", "failed", "cancelled"}
        and (
            item.status == "succeeded"
            or bool(getattr(item, "started_at", None))
            or int(item.progress.get("epoch") or 0) > 0
        )
    }
    verified_training_terminal_runs = [
        item for item in terminal_execute_runs
        if item.job_id and item.job_id in terminal_training_job_ids
    ]
    verified_training_runs = [
        item for item in terminal_execute_runs
        if item.status == "completed"
        if item.job_id and item.job_id in jobs_by_id and jobs_by_id[item.job_id].status == "succeeded"
    ]
    calls = [call for run in agent_runs for call in run.tool_calls]
    successful_calls = [call for call in calls if call.outcome == "succeeded"]
    failed_calls = [call for call in calls if call.outcome == "failed"]
    skipped_calls = [call for call in calls if call.outcome == "skipped"]
    llm_planner_runs = [
        item for item in agent_runs
        if bool(getattr(getattr(item, "request", None), "use_llm_planner", False))
    ]
    planner_decisions = [item for item in llm_planner_runs if item.plan is not None]
    native_decisions = [
        item for item in planner_decisions
        if item.plan.planner_trace.get("protocol") == "native_tool_calling"
        and not item.plan.planner_trace.get("recovery_kind")
    ]
    recovered_decisions = [
        item for item in planner_decisions
        if bool(item.plan.planner_trace.get("recovery_kind"))
        or "recovery" in str(item.plan.planner_trace.get("protocol") or "")
        or "recovery" in item.plan.planner
    ]
    contract_decisions = [
        item for item in planner_decisions
        if item not in native_decisions and item not in recovered_decisions
    ]
    structured_reviews = [
        item for item in llm_planner_runs
        if any(call.tool == "finalize_training_analysis" and call.outcome == "succeeded" for call in item.tool_calls)
    ]
    deterministic_reviews = [
        item for item in llm_planner_runs
        if any(call.tool == "deterministic_training_analysis" and call.outcome == "succeeded" for call in item.tool_calls)
    ]
    calls_by_tool: dict[str, dict[str, Any]] = {}
    for call in calls:
        # A skipped protocol path is audit evidence, not an executed tool.
        # Keep it in the global skipped count but exclude it from per-tool
        # reliability charts and denominators.
        if call.outcome == "skipped":
            continue
        bucket = calls_by_tool.setdefault(
            call.tool, {"total": 0, "succeeded": 0, "failed": 0, "skipped": 0}
        )
        bucket["total"] += 1
        bucket[call.outcome] += 1
    for bucket in calls_by_tool.values():
        bucket["reliability_rate"] = _rate(
            bucket["succeeded"], bucket["succeeded"] + bucket["failed"]
        )

    terminal_jobs = [item for item in jobs if item.status in {"succeeded", "failed", "cancelled"}]
    terminal_training_jobs = [item for item in terminal_jobs if item.job_id in terminal_training_job_ids]
    submission_failures = [item for item in terminal_jobs if item.job_id not in terminal_training_job_ids]
    training_failures = [item for item in terminal_training_jobs if item.status != "succeeded"]
    successful_jobs = [item for item in terminal_jobs if item.status == "succeeded"]
    resumable_jobs = [
        item for item in jobs
        if item.status == "failed" and (
            item.progress.get("resume_available") is True
            or (
                PROJECT_ROOT / "data" / "agent_shared" / "training_jobs" / "runs"
                / item.job_id / "weights" / "last.pt"
            ).is_file()
        )
    ]
    job_tasks: dict[str, dict[str, Any]] = {}
    for job in jobs:
        task = job_tasks.setdefault(job.task, {"total": 0, "by_status": {}})
        task["total"] += 1
        task["by_status"][job.status] = task["by_status"].get(job.status, 0) + 1

    terminal_experiments = [
        item for item in experiments if item.status in {"succeeded", "failed", "rejected"}
    ]
    # A cold-start experiment has no comparable baseline. It can be retained
    # as the first baseline (decision=keep, improved=None), but reporting it as
    # an "improvement" inflates the autonomous optimization rate. Keep the two
    # concepts separate so dashboard evidence remains auditable.
    comparable_experiments = [
        item for item in terminal_experiments if item.improved is not None
    ]
    improved_experiments = [
        item for item in comparable_experiments if item.improved is True
    ]
    retained_experiments = [
        item for item in terminal_experiments if item.decision == "keep"
    ]

    training_ready = [
        item for item in datasets if item.purpose != "holdout" and item.sample_count > 0
    ]
    dataset_tasks: dict[str, dict[str, int]] = {}
    for dataset in datasets:
        task = dataset_tasks.setdefault(
            dataset.task,
            {"versions": 0, "training_ready_versions": 0, "training_ready_samples": 0},
        )
        task["versions"] += 1
        if dataset.purpose != "holdout" and dataset.sample_count > 0:
            task["training_ready_versions"] += 1
            task["training_ready_samples"] += dataset.sample_count

    return {
        "agent_runs": {
            "total": len(agent_runs),
            "by_status": _status_counts(agent_runs),
            "terminal": len(terminal_runs),
            "completed": len(completed_runs),
            "success_rate": _rate(len(completed_runs), len(terminal_runs)),
            "workflow_success_rate": _rate(len(completed_runs), len(terminal_runs)),
            "verified_training_completed": len(verified_training_runs),
            "verified_training_terminal": len(verified_training_terminal_runs),
            "verified_training_success_rate": _rate(
                len(verified_training_runs), len(verified_training_terminal_runs)
            ),
        },
        "tool_calls": {
            "total": len(calls),
            "succeeded": len(successful_calls),
            "failed": len(failed_calls),
            "skipped": len(skipped_calls),
            "reliability_rate": _rate(len(successful_calls), len(successful_calls) + len(failed_calls)),
            "by_tool": calls_by_tool,
        },
        "agent_protocol": {
            "planner_attempts": len(llm_planner_runs),
            "validated_decisions": len(planner_decisions),
            "decision_success_rate": _rate(len(planner_decisions), len(llm_planner_runs)),
            "native_tool_decisions": len(native_decisions),
            "native_tool_rate": _rate(len(native_decisions), len(planner_decisions)),
            "contract_decisions": len(contract_decisions),
            "recovered_decisions": len(recovered_decisions),
            "recovery_rate": _rate(len(recovered_decisions), len(planner_decisions)),
            "structured_result_reviews": len(structured_reviews),
            "deterministic_result_reviews": len(deterministic_reviews),
            "degraded_review_rate": _rate(
                len(deterministic_reviews),
                len(structured_reviews) + len(deterministic_reviews),
            ),
        },
        "jobs": {
            "total": len(jobs),
            "by_status": _status_counts(jobs),
            "terminal": len(terminal_jobs),
            "training_terminal": len(terminal_training_jobs),
            "succeeded": len(successful_jobs),
            "success_rate": _rate(len(successful_jobs), len(terminal_training_jobs)),
            "submission_failures": len(submission_failures),
            "training_failures": len(training_failures),
            "active": sum(item.status in {"pending", "running"} for item in jobs),
            "resumable": len(resumable_jobs),
            "weights_produced": sum(bool(item.weights_path) for item in jobs),
            "average_success_duration_ms": round(
                sum(item.elapsed_ms for item in successful_jobs) / len(successful_jobs)
            ) if successful_jobs else 0,
            "by_task": job_tasks,
        },
        "experiments": {
            "total": len(experiments),
            "by_status": _status_counts(experiments),
            "terminal": len(terminal_experiments),
            "comparable": len(comparable_experiments),
            "improved": len(improved_experiments),
            "retained": len(retained_experiments),
            "cold_start_baselines": sum(
                item.improved is None and item.decision == "keep"
                for item in terminal_experiments
            ),
            "improvement_rate": _rate(len(improved_experiments), len(comparable_experiments)),
            "retention_rate": _rate(len(retained_experiments), len(terminal_experiments)),
        },
        "datasets": {
            "total_versions": len(datasets),
            "training_ready_versions": len(training_ready),
            "training_ready_samples": sum(item.sample_count for item in training_ready),
            "holdout_versions": sum(item.purpose == "holdout" for item in datasets),
            "locked_holdouts": sum(
                item.purpose == "holdout" and item.is_holdout_locked for item in datasets
            ),
            "by_task": dataset_tasks,
        },
        "record_integrity": {
            "runs_with_job_ref": sum(bool(item.job_id) for item in agent_runs),
            "missing_job_refs": sum(
                bool(item.job_id) and item.job_id not in jobs_by_id for item in agent_runs
            ),
            "runs_with_experiment_ref": sum(bool(item.experiment_id) for item in agent_runs),
            "missing_experiment_refs": sum(
                bool(item.experiment_id) and item.experiment_id not in experiment_ids
                for item in agent_runs
            ),
            "experiments_with_job_ref": sum(bool(item.job_id) for item in experiments),
            "missing_experiment_job_refs": sum(
                bool(item.job_id) and item.job_id not in jobs_by_id for item in experiments
            ),
        },
    }


def _compact_agent_run(item: Any) -> dict[str, Any]:
    payload = item.model_dump(mode="json")
    payload["tool_calls"] = [
        {"tool": call.tool, "arguments": {}, "outcome": call.outcome, "summary": ""}
        for call in item.tool_calls
    ]
    plan = payload.get("plan")
    if isinstance(plan, dict) and isinstance(plan.get("planner_trace"), dict):
        plan["planner_trace"] = {
            key: value for key, value in plan["planner_trace"].items()
            if key not in {"raw_response", "validated_proposal", "candidate_datasets", "structured_experiment_memory"}
        }
    return payload


def _merge_sql_dashboard_facts(
    summary: dict[str, Any],
    facts: dict[str, Any],
) -> dict[str, Any]:
    for section, values in facts.items():
        if section in summary and isinstance(values, dict):
            summary[section].update(values)
    tool_calls = summary["tool_calls"]
    executed = int(tool_calls["succeeded"]) + int(tool_calls["failed"])
    tool_calls["reliability_rate"] = _rate(int(tool_calls["succeeded"]), executed)
    experiments = summary["experiments"]
    terminal_experiments = sum(
        int(experiments["by_status"].get(status, 0))
        for status in ("succeeded", "failed", "rejected")
    )
    experiments["terminal"] = terminal_experiments
    experiments["retention_rate"] = _rate(int(experiments["retained"]), terminal_experiments)
    return summary


def _compute_overview_summary() -> dict[str, Any]:
    summary = _overview_summary(
        training_agent_run_store.list(),
        experiment_store.list(),
        dataset_version_store.list(),
        training_job_store.list(),
    )
    if core_repositories is not None:
        summary = _merge_sql_dashboard_facts(summary, core_repositories.dashboard_facts())
    summary["generated_at"] = now_iso()
    return summary


def _refresh_overview_summary() -> None:
    global _OVERVIEW_SUMMARY_CACHE, _OVERVIEW_SUMMARY_REFRESHING
    try:
        summary = _compute_overview_summary()
        with _OVERVIEW_SUMMARY_LOCK:
            _OVERVIEW_SUMMARY_CACHE = (monotonic(), summary)
    finally:
        with _OVERVIEW_SUMMARY_LOCK:
            _OVERVIEW_SUMMARY_REFRESHING = False


def _cached_overview_summary() -> tuple[dict[str, Any], float]:
    global _OVERVIEW_SUMMARY_REFRESHING
    now = monotonic()
    with _OVERVIEW_SUMMARY_LOCK:
        cached = _OVERVIEW_SUMMARY_CACHE
        if cached and now - cached[0] <= settings.dashboard_cache_ttl_seconds:
            return cached[1], max(0.0, now - cached[0])
        if cached:
            if not _OVERVIEW_SUMMARY_REFRESHING:
                _OVERVIEW_SUMMARY_REFRESHING = True
                _PROBE_EXECUTOR.submit(_refresh_overview_summary)
            # Stale-while-revalidate keeps dashboard navigation instant. The
            # response exposes the age so the UI never presents it as live.
            return cached[1], max(0.0, now - cached[0])

    _refresh_overview_summary()
    with _OVERVIEW_SUMMARY_LOCK:
        cached = _OVERVIEW_SUMMARY_CACHE
        if cached is None:  # pragma: no cover - defensive guard
            raise RuntimeError("dashboard summary cache did not initialize")
        return cached[1], 0.0


@router.get("/system/overview")
def system_overview() -> dict[str, Any]:
    """Return all dashboard data without blocking on dependency probes.

    A cold health snapshot is populated in the background. Subsequent overview
    requests receive the cached snapshot, while operational records are always
    read directly from their stores.
    """
    agent_runs = training_agent_run_store.latest(30)
    experiments = experiment_store.latest(50)
    datasets = dataset_version_store.latest(200)
    jobs = training_job_store.latest(30)
    summary, summary_age_seconds = _cached_overview_summary()
    return {
        "agent_runs": [_compact_agent_run(item) for item in agent_runs],
        "experiments": [item.model_dump(mode="json") for item in experiments],
        "datasets": [item.model_dump(mode="json") for item in datasets],
        "jobs": [item.model_dump(mode="json") for item in jobs],
        "runtime": _cached_runtime_snapshot(),
        "system_status": _cached_system_status(allow_stale=True, refresh_async=True),
        "summary": summary,
        "summary_age_seconds": round(summary_age_seconds, 3),
        "loaded_at": now_iso(),
    }


def _is_local_request(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in {"127.0.0.1", "::1", "localhost", "testclient"}


@router.post("/system/services/{service_key}/{action}")
def manage_required_service(
    service_key: Literal["redis", "celery", "ollama"],
    action: Literal["start", "stop"],
    request: Request,
) -> dict[str, str]:
    global _SYSTEM_STATUS_CACHE
    if not _is_local_request(request):
        raise HTTPException(status_code=403, detail="服务启停仅允许从本机操作")
    try:
        result = control_service(service_key, action)
        principal = getattr(
            request.state,
            "principal",
            Principal(role="admin", actor_id="local-development"),
        )
        record_security_audit(
            event_type=f"system_service.{action}",
            aggregate_id=service_key,
            principal=principal,
            payload={"service": service_key, "action": action, "result": result},
        )
        with _SYSTEM_STATUS_LOCK:
            _SYSTEM_STATUS_CACHE = None
        return result
    except ServiceControlError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
