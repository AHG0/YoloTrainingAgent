# Phase 2 Async Trainer Agent

## Goal

Training is submitted through FastAPI but executed by a Celery worker. FastAPI only creates and queries `TrainingJob`; the worker performs YOLO training and writes logs, artifacts, metrics, and terminal status.

## API

```text
POST /api/trainer/jobs
GET  /api/trainer/jobs/{job_id}
GET  /api/trainer/jobs/{job_id}/logs
POST /api/trainer/jobs/{job_id}/promote
```

`POST /api/trainer/jobs` accepts:

```json
{
  "dataset_id": "ds_xxx",
  "base_model": "yolov8n.pt",
  "epochs": 50,
  "imgsz": 640,
  "batch": 16,
  "device": "auto",
  "dry_run": false
}
```

The legacy `hyper_params` payload remains supported.

## State Machine

```text
pending -> running -> succeeded
pending -> running -> failed
pending -> running -> cancelled
```

`cancelled` is now part of the model contract. The cancel API is not exposed yet.

## Worker Flow

1. API validates `DatasetVersion`.
2. API creates `TrainingJob(status=pending)`.
3. API dispatches `train_yolo_task(job_id)` to Celery.
4. Worker loads the job from the store.
5. Worker sets `status=running`, writes `log_path`, `artifact_uri`, `metrics_path`.
6. Worker resolves the YOLO `data.yaml`.
7. Worker runs Ultralytics YOLO or dry-run.
8. Worker writes:
   - `data/agent_shared/training_jobs/logs/{job_id}.log`
   - `data/agent_shared/training_jobs/artifacts/{job_id}/best.pt`
   - `data/agent_shared/training_jobs/artifacts/{job_id}/last.pt`
   - `data/agent_shared/training_jobs/artifacts/{job_id}/metrics.json`
   - compatibility copy: `data/agent_shared/training_jobs/weights/{job_id}.pt`
9. Worker sets `status=succeeded` or `failed`.

## Failure Handling

- Redis enqueue failure marks the job as `failed` and the API returns 503.
- YOLO exceptions are persisted as `error_message` and traceback is appended to the job log.
- Missing `data.yaml` fails the job with an actionable message to export YOLO first.
- Dry-run writes fake artifacts and metrics but `dry_run=true` is stored.
- Dry-run jobs cannot be promoted to `production`.

## Local Run

```powershell
docker compose up --build redis api worker
```

Or run components separately:

```powershell
uvicorn backend.app.main:app --reload
celery -A backend.app.tasks.celery_app.celery_app worker --loglevel=INFO --queues=trainer --pool=solo
```

## Verification

```text
python -m pytest backend\tests\test_trainer_agent.py  -> 10 passed
python -m pytest backend\tests                        -> 94 passed
npm run build                                         -> passed
```

## Notes

The current implementation still uses the project JSON store. The service and task layers isolate all status updates behind store calls, so migrating `TrainingJob` to SQLAlchemy/PostgreSQL later should not change route or worker contracts.
