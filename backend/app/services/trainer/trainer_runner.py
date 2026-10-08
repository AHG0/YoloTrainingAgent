"""YOLO training runner used by the Celery Trainer Agent.

The runner is synchronous by design. FastAPI creates a TrainingJob and Celery
calls this module inside a worker process. Tests may still call it directly.
"""

# ─────────────────────────────────────────────────────────────────────────────
# 【模块定位】真正的 YOLO 训练执行体（在 Celery worker 进程里跑）。
#
# 【为什么设计成同步（synchronous by design）】
#   训练是 CPU/GPU 密集的长任务，worker 里用同步代码最简单也最可控：
#   没有事件循环、没有协程调度干扰 CUDA 上下文，
#   也便于用 --pool=solo 独占显卡。异步化在这里没有收益，只有风险。
#
# 【失败必须"响亮"】
#   Ultralytics 没装 / data.yaml 缺失，都直接抛错，绝不静默降级成"假装训练"。
#   同理，设备不可用时的处理由 validate_training_device 在**入队前**拦下，
#   避免排了半小时队才发现没 GPU。
#
# 【取消是协作式的】
#   训练过程中检查分布式取消标记，命中则抛 TrainingCancelled。
#   不用 SIGKILL 硬杀，是为了让 job 有机会落 final 状态与日志。
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import csv
import json
import logging
import math
import os
import shutil
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.time import now_iso
from backend.app.models.training import TrainingJob
from backend.app.stores import dataset_version_store

_LOGGER = logging.getLogger("gdsagent.trainer")


class TrainingCancelled(RuntimeError):
    """Raised by the persistence fence when an operator cancels a live job."""


def _ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401

        return True
    except Exception:
        return False


def _torch_cuda_state() -> tuple[bool, int]:
    try:
        import torch  # type: ignore

        available = bool(torch.cuda.is_available())
        count = int(torch.cuda.device_count()) if available else 0
        return available, count
    except Exception:
        return False, 0


# 【中文】设备解析与回退。逐条分支都返回 (设备, 回退说明)，
# 说明文本会被写进日志——**回退必须留下痕迹**。
# 若静默从 GPU 回退到 CPU，一次训练可能从 20 分钟变成几小时，
# 用户只会觉得"系统很慢"，永远查不到根因。
# 是否允许回退由上层 validate_training_device 依据
# TRAINER_REQUIRE_GPU 决定；本函数只负责如实解析。
def _resolve_device(requested: str | None) -> tuple[str, str | None]:
    raw = (requested or "").strip().lower()
    cuda_available, cuda_count = _torch_cuda_state()

    if raw in {"", "auto", "gpu"}:
        if cuda_available and cuda_count > 0:
            return "0", "device=auto resolved to '0' (cuda detected)"
        return "cpu", "device=auto resolved to 'cpu' (no cuda available)"
    if raw == "cpu":
        return "cpu", None
    if raw == "mps":
        return "mps", None
    if raw == "cuda":
        if cuda_available and cuda_count > 0:
            return "0", "device=cuda resolved to '0'"
        return "cpu", "device=cuda requested but no cuda available; fell back to 'cpu'"
    if raw.startswith("cuda:"):
        idx = raw.split(":", 1)[1]
        if cuda_available and idx.isdigit() and int(idx) < cuda_count:
            return idx, f"device={requested} resolved to '{idx}'"
        return "cpu", f"device={requested} not available; fell back to 'cpu'"
    parts = [part.strip() for part in raw.split(",")]
    if parts and all(part and part.isdigit() for part in parts):
        indices = [int(part) for part in parts]
        if cuda_available and all(index < cuda_count for index in indices):
            return ",".join(parts), None
        return "cpu", (
            f"device={requested} requested unavailable CUDA indices; "
            f"cuda_available={cuda_available}, cuda_device_count={cuda_count}; "
            "no cuda available for the full selection; fell back to 'cpu'"
        )
    return "cpu", f"device={requested} unrecognized; fell back to 'cpu'"


# 【中文】入队前的设备校验：fail-fast，绝不"排了队才发现没 GPU"。
# 关键策略开关 TRAINER_REQUIRE_GPU：
#   开启时，只要解析结果不是 CUDA 设备就直接抛错——
#   **不允许悄悄回退 CPU**。这条很重要：YOLO 训练在 CPU 上要跑几十小时，
#   若允许静默回退，用户会以为任务在正常跑，实际是在空烧时间。
#   显式失败虽然难看，但能让问题在第一时间暴露。
def validate_training_device(requested: str | None) -> str:
    """Resolve a device and fail before enqueueing a job that cannot run."""
    resolved, _note = _resolve_device(requested)
    if settings.trainer_require_gpu:
        cuda_available, cuda_count = _torch_cuda_state()
        is_cuda_selection = resolved not in {"cpu", "mps"}
        if not cuda_available or cuda_count <= 0 or not is_cuda_selection:
            raise ValueError(
                "GPU training is required but CUDA is unavailable or the requested device is invalid. "
                f"requested_device={requested!r}, resolved_device={resolved!r}, "
                f"cuda_available={cuda_available}, cuda_device_count={cuda_count}."
            )
    return resolved


def _resolve_data_yaml(dataset_id: str) -> Path | None:
    dv = dataset_version_store.get(dataset_id)
    if dv is not None and dv.data_yaml_path:
        registered = Path(dv.data_yaml_path)
        if not registered.is_absolute():
            registered = (PROJECT_ROOT / registered).resolve()
        if registered.exists():
            return registered
    candidate = PROJECT_ROOT / "data" / "agent_shared" / "dataset_exports" / dataset_id / "data.yaml"
    return candidate if candidate.exists() else None


def _training_jobs_base_dir() -> Path:
    return PROJECT_ROOT / "data" / "agent_shared" / "training_jobs"


def _ensure_dirs(job: TrainingJob) -> tuple[Path, Path]:
    base = _training_jobs_base_dir()
    log_dir = base / "logs"
    weights_dir = base / "weights"
    log_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{job.job_id}.log", weights_dir / f"{job.job_id}.pt"


def _artifact_dir(job: TrainingJob) -> Path:
    artifact_dir = _training_jobs_base_dir() / "artifacts" / job.job_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir


def _append_log(log_path: Path, message: str) -> None:
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{now_iso()}] {message}\n")


def _write_metrics(metrics_path: Path, job: TrainingJob, metrics: dict[str, float]) -> None:
    payload = {
        "job_id": job.job_id,
        "dataset_id": job.dataset_id,
        "metrics": metrics,
        "hyper_params": job.hyper_params.model_dump(),
        "created_at": now_iso(),
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_metrics_from_results_csv(results_csv: Path) -> tuple[dict[str, float], int | None]:
    if not results_csv.exists():
        return {}, None
    try:
        with results_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return {}, None
    if not rows:
        return {}, None
    last = rows[-1]
    metrics: dict[str, float] = {}
    for key, value in last.items():
        if key is None:
            continue
        try:
            parsed = float(value)
            if math.isfinite(parsed):
                metrics[key.strip()] = parsed
        except (TypeError, ValueError):
            continue
    epoch_value = metrics.get("epoch")
    last_epoch = int(epoch_value) if epoch_value is not None else None
    return metrics, last_epoch


# 【中文】实时进度上报器（挂 Ultralytics 回调）。
# 核心是**节流（throttled）**：Ultralytics 每个 batch 都会触发回调，
# 一个 epoch 可能上千次。若每次都落库，数据库写入会拖慢训练本身，
# 甚至让 GPU 等 IO。因此按时间窗口聚合后再回写。
# 另一个细节：persistence_degraded 标记——
# 落库失败时不让训练中断，只标记持久化降级，
# 因为训练本身（几小时 GPU）比进度记录重要得多。
class _LiveProgressReporter:
    """Persist throttled batch-level progress from Ultralytics callbacks."""

    def __init__(self, job: TrainingJob, log_path: Path, on_update: Callable[[TrainingJob], None] | None) -> None:
        self.job = job
        self.log_path = log_path
        self.on_update = on_update
        self.last_update = 0.0
        self.last_stage: str | None = None
        self.epoch_index = 0
        self.logged_epochs: set[int] = set()
        self.stage_batch_counts: dict[tuple[int, str], int] = {}
        self.persistence_degraded = False
        self.best_metric = float("-inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0

    @staticmethod
    def _length(value: object) -> int | None:
        try:
            return len(value)  # type: ignore[arg-type]
        except (TypeError, AttributeError):
            return None

    def update(
        self,
        stage: str,
        source: object,
        *,
        force: bool = False,
        advance_batch: bool = False,
    ) -> None:
        now = time.monotonic()
        trainer = getattr(source, "trainer", None) or source
        source_epoch = getattr(trainer, "epoch", None)
        if source_epoch is not None:
            self.epoch_index = max(0, int(source_epoch or 0))
        epoch_index = self.epoch_index
        counter_key = (epoch_index, stage)
        if advance_batch:
            self.stage_batch_counts[counter_key] = self.stage_batch_counts.get(counter_key, 0) + 1
        if not force and stage == self.last_stage and now - self.last_update < 2.0:
            return

        current_epoch = min(epoch_index + 1, self.job.hyper_params.epochs)
        reported_batch_index = getattr(source, "batch_i", getattr(trainer, "batch_idx", None))
        if reported_batch_index is None:
            batch = self.stage_batch_counts.get(counter_key, 0)
        else:
            batch = int(reported_batch_index or 0) + 1
        loader = getattr(source, "dataloader", None)
        if loader is None:
            loader = getattr(trainer, "train_loader", None)
        batches = self._length(loader)
        batch = min(batch, batches) if batches else batch
        batch_fraction = min(1.0, batch / batches) if batches else 0.0
        if stage == "training":
            phase_fraction = batch_fraction * 0.85
        elif stage == "validating":
            phase_fraction = 0.85 + batch_fraction * 0.15
        elif stage in {"training_epoch_complete", "epoch_complete"}:
            phase_fraction = 1.0
        else:
            phase_fraction = 0.0
        overall = min(99.0, ((epoch_index + phase_fraction) / max(self.job.hyper_params.epochs, 1)) * 100.0)

        completed_epochs = current_epoch if stage == "epoch_complete" else epoch_index
        progress = {
            **self.job.progress,
            "stage": stage,
            # ``epoch`` is the number of fully completed epochs. Keeping this
            # one-based at epoch boundaries makes persisted checkpoint progress
            # and the resumed UI agree with Ultralytics results.csv.
            "epoch": completed_epochs,
            "current_epoch": current_epoch,
            "epochs": self.job.hyper_params.epochs,
            "batch": batch,
            "batches": batches,
            "percent": round(overall, 2),
        }
        metrics = getattr(trainer, "metrics", None)
        if isinstance(metrics, dict):
            normalized_metrics: dict[str, float] = {}
            for key, value in metrics.items():
                try:
                    parsed = float(value)
                    if math.isfinite(parsed):
                        normalized_metrics[str(key)] = parsed
                except (TypeError, ValueError):
                    continue
            progress.update(normalized_metrics)
            if normalized_metrics:
                self.job.result_metrics = normalized_metrics
        if stage == "epoch_complete":
            current_metric = progress.get("metrics/mAP50-95(B)")
            if current_metric is None:
                current_metric = progress.get("fitness")
            if current_metric is not None and float(current_metric) > self.best_metric:
                self.best_metric = float(current_metric)
                self.best_epoch = current_epoch
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            progress.update({
                "best_epoch": self.best_epoch,
                "best_metric": None if self.best_metric == float("-inf") else self.best_metric,
                "epochs_without_improvement": self.epochs_without_improvement,
                "early_stopping_patience": self.job.hyper_params.patience,
            })
        self.job.progress = progress
        self.last_update = now
        self.last_stage = stage
        if stage == "epoch_complete" and current_epoch not in self.logged_epochs:
            self.logged_epochs.add(current_epoch)
            _append_log(
                self.log_path,
                (
                    f"progress epoch={current_epoch}/{self.job.hyper_params.epochs} "
                    f"precision={progress.get('metrics/precision(B)', '-')} "
                    f"recall={progress.get('metrics/recall(B)', '-')} "
                    f"mAP50={progress.get('metrics/mAP50(B)', '-')} "
                    f"mAP50-95={progress.get('metrics/mAP50-95(B)', '-')}"
                ),
            )
        if self.on_update is not None:
            try:
                self.on_update(self.job)
                self.persistence_degraded = False
            except TrainingCancelled:
                # Cancellation is a control-plane terminal signal, not a
                # transient persistence outage. Propagate it into Ultralytics
                # so the GPU loop stops at the next progress callback.
                raise
            except Exception as exc:
                # Do not emit the same database outage every two seconds. One
                # warning preserves the evidence while keeping the training log
                # focused on epoch results.
                if not self.persistence_degraded:
                    _append_log(self.log_path, f"WARN: failed to persist live progress: {exc}")
                    self.persistence_degraded = True


def _run_ultralytics(
    job: TrainingJob,
    data_yaml: Path,
    log_path: Path,
    artifact_dir: Path,
    weights_path: Path,
    on_update: Callable[[TrainingJob], None] | None = None,
) -> dict[str, float]:
    from ultralytics import YOLO  # type: ignore

    artifact_dir.mkdir(parents=True, exist_ok=True)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import cv2  # type: ignore

        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        _LOGGER.debug("cv2 unavailable; skip setting opencv thread limit")

    hp = job.hyper_params
    resolved_device, device_note = _resolve_device(hp.device)
    if settings.trainer_require_gpu and resolved_device in {"cpu", "mps"}:
        cuda_available, cuda_count = _torch_cuda_state()
        raise RuntimeError(
            "GPU training is required but CUDA is unavailable or the requested device is invalid. "
            f"requested_device={hp.device!r}, cuda_available={cuda_available}, "
            f"cuda_device_count={cuda_count}. Check the NVIDIA driver and CUDA-enabled PyTorch."
        )
    if device_note:
        _append_log(log_path, device_note)
    _append_log(
        log_path,
        (
            f"start ultralytics base={hp.base_weights} data={data_yaml} "
            f"epochs={hp.epochs} imgsz={hp.imgsz} batch={hp.batch} device={resolved_device}"
        ),
    )

    train_extra = dict(hp.extra)
    # Windows uses spawn for DataLoader workers. Each child imports the full
    # CUDA runtime and can fail with WinError 1455 on normal desktop page-file
    # limits. Celery already isolates the training process, so loading data in
    # that process is the safe default. Users may still explicitly override it.
    train_extra.setdefault("workers", 0 if os.name == "nt" else 4)
    # Ultralytics optimizer=auto ignores lr0. Use a stable explicit optimizer so
    # the Agent's audited learning-rate decision is the value actually trained.
    train_extra.setdefault("optimizer", "SGD")
    resume_from = job.progress.get("resume_from")
    resume_path = Path(str(resume_from)) if resume_from else None
    initial_path = Path(job.initial_weights_path) if job.initial_weights_path else None
    model_source = resume_path or initial_path or Path(hp.base_weights)
    job.effective_train_args = {
        "model_source": str(model_source),
        "initialization_mode": (
            "checkpoint_resume" if resume_path is not None
            else "champion_warm_start" if initial_path is not None
            else "registered_base_weights"
        ),
        "parent_experiment_id": job.parent_experiment_id,
        "data": str(data_yaml.resolve()),
        "epochs": hp.epochs,
        "imgsz": hp.imgsz,
        "batch": hp.batch,
        "lr0": hp.lr0,
        "patience": hp.patience,
        "device": resolved_device,
        "seed": hp.seed,
        "optimizer": train_extra["optimizer"],
        "workers": train_extra["workers"],
        "resume": resume_path is not None,
        "extra_train_args": dict(train_extra),
    }
    _append_log(
        log_path,
        f"effective optimizer={train_extra['optimizer']} lr0={hp.lr0} workers={train_extra['workers']}",
    )
    if on_update is not None:
        on_update(job)

    project_dir = (_training_jobs_base_dir() / "runs").resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    expected_save_dir = project_dir / job.job_id
    if resume_path is not None and not resume_path.exists():
        raise RuntimeError(f"resume checkpoint not found: {resume_path}")
    if initial_path is not None and not initial_path.exists():
        raise RuntimeError(f"champion initialization weights not found: {initial_path}")
    model = YOLO(str(model_source))
    reporter = _LiveProgressReporter(job, log_path, on_update)
    add_callback = getattr(model, "add_callback", None)
    if callable(add_callback):
        add_callback("on_train_start", lambda trainer: reporter.update("initializing", trainer, force=True))
        add_callback("on_train_batch_end", lambda trainer: reporter.update("training", trainer, advance_batch=True))
        add_callback("on_train_epoch_end", lambda trainer: reporter.update("training_epoch_complete", trainer, force=True))
        add_callback("on_val_start", lambda validator: reporter.update("validating", validator, force=True))
        add_callback("on_val_batch_end", lambda validator: reporter.update("validating", validator, advance_batch=True))
        add_callback("on_fit_epoch_end", lambda trainer: reporter.update("epoch_complete", trainer, force=True))
        add_callback("on_train_end", lambda trainer: reporter.update("finalizing", trainer, force=True))
    if resume_path is not None:
        _append_log(log_path, f"resume ultralytics checkpoint={resume_path}")
        results = model.train(resume=True, device=resolved_device, workers=train_extra["workers"])
    else:
        results = model.train(
            data=str(data_yaml.resolve()),
            epochs=hp.epochs,
            imgsz=hp.imgsz,
            batch=hp.batch,
            lr0=hp.lr0,
            patience=hp.patience,
            device=resolved_device,
            seed=hp.seed,
            project=str(project_dir),
            name=job.job_id,
            exist_ok=True,
            verbose=False,
            **train_extra,
        )

    save_dir = Path(getattr(results, "save_dir", expected_save_dir))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    if best_pt.exists():
        shutil.copyfile(best_pt, artifact_dir / "best.pt")
        shutil.copyfile(best_pt, weights_path)
        _append_log(log_path, f"copied best.pt to {weights_path}")
    else:
        raise RuntimeError(f"training finished without a best.pt artifact under {save_dir}")
    if last_pt.exists():
        shutil.copyfile(last_pt, artifact_dir / "last.pt")
    else:
        _append_log(log_path, f"WARN: last.pt not found under {save_dir}")

    metrics: dict[str, float] = {}
    rdict = getattr(results, "results_dict", None)
    if isinstance(rdict, dict):
        for key, value in rdict.items():
            try:
                parsed = float(value)
                if math.isfinite(parsed):
                    metrics[str(key)] = parsed
            except (TypeError, ValueError):
                continue
    if not metrics:
        metrics, _ = _extract_metrics_from_results_csv(save_dir / "results.csv")
    if not metrics:
        raise RuntimeError(f"training finished without finite evaluation metrics under {save_dir}")
    return metrics


# 【中文】训练主入口（worker 内执行）。
# 前置 fail-fast 三连：Ultralytics 未装 → 抛错；data.yaml 缺失 → 抛错；
# 设备不可用 → 上层已拦。宁可任务立刻失败，也不跑一个注定无意义的训练。
# 进度更新通过 on_update 回调回写 job（由调用方决定落库时机），
# 这样 runner 不依赖任何具体存储实现，测试里可以直接传 lambda。
# 断点恢复：resume_from 存在时从上次 epoch 继续，progress 阶段标为 resuming。
def run_training_job(
    job: TrainingJob,
    on_update: Callable[[TrainingJob], None],
) -> TrainingJob:
    log_path, weights_path = _ensure_dirs(job)
    artifact_dir = _artifact_dir(job)
    metrics_path = artifact_dir / "metrics.json"

    previous_elapsed_ms = max(0, job.elapsed_ms)
    job.log_path = str(log_path)
    job.artifact_uri = str(artifact_dir)
    job.metrics_path = str(metrics_path)
    job.status = "running"
    if not job.started_at:
        job.started_at = now_iso()
    job.finished_at = None
    job.error = None
    job.error_message = None
    resume_from = job.progress.get("resume_from")
    previous_epoch = int(job.progress.get("epoch", 0) or 0)
    job.progress = {
        "stage": "resuming" if resume_from else "running",
        "epoch": previous_epoch if resume_from else 0,
        "epochs": job.hyper_params.epochs,
        **({"resume_from": resume_from} if resume_from else {}),
    }
    on_update(job)

    started = time.monotonic()
    try:
        if not _ultralytics_available():
            raise RuntimeError("Ultralytics is not installed; real YOLO training cannot start")
        data_yaml = _resolve_data_yaml(job.dataset_id)
        if data_yaml is None:
            raise RuntimeError(
                f"data.yaml not found; please POST /api/datasets/{job.dataset_id}/export-yolo first"
            )
        metrics = _run_ultralytics(job, data_yaml, log_path, artifact_dir, weights_path, on_update)

        csv_metrics, completed_epochs = _extract_metrics_from_results_csv(
            _training_jobs_base_dir() / "runs" / job.job_id / "results.csv"
        )
        if csv_metrics:
            # results.csv is the durable per-epoch source of truth and includes
            # losses/LR fields that the final Ultralytics result may omit.
            metrics = {**metrics, **csv_metrics}

        if not weights_path.is_file() or weights_path.stat().st_size <= 0:
            raise RuntimeError(f"training did not produce a usable weights artifact: {weights_path}")
        job.weights_path = str(weights_path)
        job.result_metrics = metrics
        _write_metrics(metrics_path, job, metrics)
        job.status = "succeeded"
        job.progress = {
            "stage": "finished",
            "epoch": completed_epochs or job.hyper_params.epochs,
            "current_epoch": completed_epochs or job.hyper_params.epochs,
            "epochs": job.hyper_params.epochs,
            "percent": 100.0,
            "early_stopped": bool(
                completed_epochs is not None and completed_epochs < job.hyper_params.epochs
            ),
            **{
                key: job.progress[key]
                for key in (
                    "best_epoch", "best_metric", "epochs_without_improvement",
                    "early_stopping_patience",
                )
                if key in job.progress
            },
        }
        _append_log(log_path, f"job succeeded metrics={json.dumps(metrics)}")
    except Exception as exc:
        progress_before_failure = dict(job.progress)
        run_dir = _training_jobs_base_dir() / "runs" / job.job_id
        checkpoint = run_dir / "weights" / "last.pt"
        csv_metrics, completed_epochs = _extract_metrics_from_results_csv(run_dir / "results.csv")
        if csv_metrics:
            job.result_metrics = csv_metrics
        failure_epoch = max(
            int(progress_before_failure.get("epoch", 0) or 0),
            completed_epochs or 0,
        )
        job.status = "failed"
        job.error = f"{exc.__class__.__name__}: {exc}"
        job.error_message = job.error
        job.progress = {
            "stage": "failed",
            "epoch": failure_epoch,
            "current_epoch": max(
                failure_epoch,
                int(progress_before_failure.get("current_epoch", failure_epoch) or failure_epoch),
            ),
            "epochs": job.hyper_params.epochs,
            "resume_available": checkpoint.is_file(),
        }
        _append_log(log_path, "TRACEBACK:\n" + traceback.format_exc())
    finally:
        job.elapsed_ms = previous_elapsed_ms + int((time.monotonic() - started) * 1000)
        job.finished_at = now_iso()
        on_update(job)
    return job


def is_ultralytics_installed() -> bool:
    return _ultralytics_available()


def runtime_snapshot() -> dict[str, object]:
    cuda_available, cuda_count = _torch_cuda_state()
    snapshot: dict[str, object] = {
        "ultralytics_installed": _ultralytics_available(),
        "gpu_required": settings.trainer_require_gpu,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_count,
        "recommended_device": "0" if cuda_available else "cpu",
    }
    if cuda_available:
        try:
            import torch  # type: ignore

            properties = torch.cuda.get_device_properties(0)
            snapshot["cuda_device_name"] = properties.name
            snapshot["cuda_total_memory_gb"] = round(properties.total_memory / (1024 ** 3), 2)
        except Exception:  # noqa: BLE001
            _LOGGER.debug("failed to read cuda device properties", exc_info=True)
    return snapshot
