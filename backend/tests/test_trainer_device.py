"""trainer_runner._resolve_device 解析逻辑单元测试。

覆盖：
  - 无 CUDA 环境下 auto/gpu/"" → cpu，并附带 note
  - 有 CUDA 环境下 auto/gpu → "0"
  - cuda:N / 数字索引 / cpu / mps / 非法字符串 全部能输出合法值
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.models.training import TrainingHyperParams
from backend.app.services.trainer import trainer_runner


@pytest.fixture
def no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer_runner, "_torch_cuda_state", lambda: (False, 0))


@pytest.fixture
def cuda_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer_runner, "_torch_cuda_state", lambda: (True, 2))


@pytest.mark.parametrize("inp", ["", None, "auto", "gpu", "GPU", "Auto"])
def test_auto_falls_back_to_cpu_without_cuda(no_cuda: None, inp: str | None) -> None:
    device, note = trainer_runner._resolve_device(inp)
    assert device == "cpu"
    assert note is not None and "no cuda" in note


@pytest.mark.parametrize("inp", ["auto", "gpu", "", None])
def test_auto_picks_first_cuda_when_available(cuda_2: None, inp: str | None) -> None:
    device, note = trainer_runner._resolve_device(inp)
    assert device == "0"
    assert note is not None and "cuda" in note


def test_explicit_cpu_passes_through(cuda_2: None) -> None:
    device, note = trainer_runner._resolve_device("cpu")
    assert device == "cpu"
    assert note is None


def test_cuda_alias_resolves_to_zero(cuda_2: None) -> None:
    assert trainer_runner._resolve_device("cuda")[0] == "0"
    assert trainer_runner._resolve_device("cuda:1")[0] == "1"


def test_cuda_index_out_of_range_falls_back(cuda_2: None) -> None:
    device, note = trainer_runner._resolve_device("cuda:5")
    assert device == "cpu"
    assert note is not None and "fell back" in note


def test_numeric_passthrough_when_cuda_present(cuda_2: None) -> None:
    assert trainer_runner._resolve_device("0,1")[0] == "0,1"


def test_numeric_falls_back_without_cuda(no_cuda: None) -> None:
    device, note = trainer_runner._resolve_device("0")
    assert device == "cpu"
    assert note is not None and "no cuda available" in note


def test_unknown_value_falls_back(no_cuda: None) -> None:
    device, note = trainer_runner._resolve_device("magic-gpu")
    assert device == "cpu"
    assert note is not None and "unrecognized" in note


def test_runtime_snapshot_shape() -> None:
    snap = trainer_runner.runtime_snapshot()
    for key in (
        "ultralytics_installed",
        "cuda_available",
        "cuda_device_count",
        "recommended_device",
    ):
        assert key in snap
    assert snap["recommended_device"] in {"cpu", "0"}


def test_windows_training_defaults_to_zero_dataloader_workers(monkeypatch, tmp_path) -> None:
    captured = {}

    class FakeResult:
        save_dir = tmp_path / "run"
        results_dict = {"metrics/mAP50(B)": 0.1}

    class FakeYOLO:
        def __init__(self, _weights):
            pass

        def train(self, **kwargs):
            captured.update(kwargs)
            weights = FakeResult.save_dir / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"best")
            (weights / "last.pt").write_bytes(b"last")
            return FakeResult()

    monkeypatch.setattr(trainer_runner.os, "name", "nt")
    monkeypatch.setattr(trainer_runner, "_resolve_device", lambda _requested: ("0", None))
    monkeypatch.setattr(trainer_runner.settings, "trainer_require_gpu", False)
    monkeypatch.setitem(__import__("sys").modules, "ultralytics", type("U", (), {"YOLO": FakeYOLO}))
    job = __import__("backend.app.models.training", fromlist=["TrainingJob"]).TrainingJob(
        job_id="workers_default", dataset_id="ds", hyper_params={"epochs": 1, "device": "0"}
    )

    trainer_runner._run_ultralytics(job, tmp_path / "data.yaml", tmp_path / "train.log", tmp_path / "artifacts", tmp_path / "weights.pt")

    assert captured["workers"] == 0
    assert captured["optimizer"] == "SGD"
    assert job.effective_train_args["optimizer"] == "SGD"
    assert job.effective_train_args["lr0"] == job.hyper_params.lr0


def test_live_progress_reporter_persists_training_and_validation_batches(tmp_path) -> None:
    job = __import__("backend.app.models.training", fromlist=["TrainingJob"]).TrainingJob(
        job_id="live_progress", dataset_id="ds", hyper_params={"epochs": 10}
    )
    updates = []
    reporter = trainer_runner._LiveProgressReporter(job, tmp_path / "train.log", lambda item: updates.append(item.model_copy(deep=True)))
    trainer = type("Trainer", (), {"epoch": 2, "batch_idx": 49, "train_loader": list(range(100)), "metrics": {}})()
    validator = type("Validator", (), {"batch_i": 19, "dataloader": list(range(20))})()

    reporter.update("training", trainer, force=True)
    training_percent = job.progress["percent"]
    reporter.update("validating", validator, force=True)

    assert updates[0].progress["current_epoch"] == 3
    assert updates[0].progress["batch"] == 50
    assert job.progress["stage"] == "validating"
    assert job.progress["current_epoch"] == 3
    assert job.progress["percent"] > training_percent

    trainer.metrics = {
        "metrics/precision(B)": 0.6,
        "metrics/recall(B)": 0.5,
        "metrics/mAP50(B)": 0.55,
        "metrics/mAP50-95(B)": 0.35,
    }
    reporter.update("epoch_complete", trainer, force=True)
    reporter.update("epoch_complete", trainer, force=True)

    assert job.progress["epoch"] == 3
    result_lines = [line for line in (tmp_path / "train.log").read_text(encoding="utf-8").splitlines() if "progress epoch=" in line]
    assert len(result_lines) == 1
    assert "epoch=3/10" in result_lines[0]
    assert job.result_metrics["metrics/mAP50(B)"] == pytest.approx(0.55)


def test_live_progress_reporter_counts_batches_when_ultralytics_does_not_expose_index(
    tmp_path, monkeypatch,
) -> None:
    job = __import__("backend.app.models.training", fromlist=["TrainingJob"]).TrainingJob(
        job_id="implicit_batch_progress", dataset_id="ds", hyper_params={"epochs": 2}
    )
    reporter = trainer_runner._LiveProgressReporter(job, tmp_path / "train.log", lambda _item: None)
    trainer = type("Trainer", (), {"epoch": 0, "train_loader": list(range(10)), "metrics": {}})()
    ticks = iter([0.0, 0.1, 2.1, 2.2, 4.2])
    monkeypatch.setattr(trainer_runner.time, "monotonic", lambda: next(ticks))

    for _ in range(5):
        reporter.update("training", trainer, advance_batch=True)

    assert job.progress["batch"] == 5
    assert job.progress["batches"] == 10
    assert job.progress["percent"] == pytest.approx(21.25)


def test_training_hyperparameters_validate_assignment() -> None:
    job = __import__("backend.app.models.training", fromlist=["TrainingJob"]).TrainingJob(
        job_id="validated", dataset_id="ds"
    )

    with pytest.raises(ValidationError):
        job.hyper_params.epochs = 0

    with pytest.raises(ValidationError):
        job.hyper_params.batch = -1


def test_hyperparameter_extra_rejects_reserved_yolo_arguments() -> None:
    with pytest.raises(ValueError, match="reserved YOLO train arguments"):
        TrainingHyperParams(extra={"device": "cpu", "project": "outside"})

    hp = TrainingHyperParams(extra={"close_mosaic": 10, "workers": 4})
    assert hp.extra["workers"] == 4
