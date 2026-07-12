from __future__ import annotations

from backend.app.db.training_job_repository import create_sqlite_training_repo
from backend.app.models.training import TrainingHyperParams, TrainingJob


def test_sqlalchemy_training_job_repository_upserts_and_updates_status() -> None:
    repo = create_sqlite_training_repo()
    job = TrainingJob(
        job_id="job_sqlalchemy_001",
        dataset_id="ds_unit",
        dry_run=True,
        hyper_params=TrainingHyperParams(epochs=1),
    )

    repo.upsert(job)
    running = repo.update_status(
        "job_sqlalchemy_001",
        status="running",
        progress={"stage": "running", "epoch": 0, "epochs": 1},
    )

    assert running.status == "running"
    assert running.progress["stage"] == "running"

    running.status = "succeeded"
    running.artifact_uri = "data/agent_shared/training_jobs/artifacts/job_sqlalchemy_001"
    running.result_metrics = {"map50": 0.42}
    repo.upsert(running)

    persisted = repo.get("job_sqlalchemy_001")
    assert persisted is not None
    assert persisted.status == "succeeded"
    assert persisted.hyper_params.epochs == 1
    assert persisted.result_metrics["map50"] == 0.42
    assert repo.latest(limit=1)[0].job_id == "job_sqlalchemy_001"
