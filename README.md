# GDSAgent

GDSAgent is a constrained, auditable, and recoverable autonomous YOLO experimentation system.

- `backend/` provides FastAPI APIs for constrained Agent planning, Celery YOLO training, experiment tracking, checkpoint recovery, model assets, and locked-holdout evaluation.
- `frontend/` provides a Vite + React operations console for the training Agent, system overview, model assets, and release evaluation.
- `configs/training_decision_space.yaml` defines the Agent's allowed models and bounded hyperparameter space.
- Runtime datasets, weights, logs, and experiment records remain local and are excluded from Git.

## Quick Start

Install/synchronize dependencies once:

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd frontend
npm ci
```

### Backend

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

### Frontend

```powershell
cd D:\Projects\GDSAgent\frontend
npm run dev
```

Open `http://localhost:5173`.

The Vite development server proxies `/api`, `/uploads`, and `/data` to the backend.
Override the backend only when needed with `VITE_API_BASE_URL`.

### Verification

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m pytest -q
cd frontend
npm run build
```

Liveness: `GET http://127.0.0.1:8000/api/health`

Readiness: `GET http://127.0.0.1:8000/api/ready`

### Container deployment

```powershell
cd D:\Projects\GDSAgent
docker compose up --build
```

Open `http://localhost:5173`. The frontend is served by Nginx and proxies API and
asset requests internally; Redis, API, and the Celery worker run as separate services.

## Local multimodal VLM (visual_inspect)

The agent has a `visual_inspect` LangGraph node that runs a small local
multimodal model against the alarm image and feeds the "second opinion"
into the main reasoning LLM. The default model is `moondream` (~1.7 GB,
CPU-friendly). To pull and probe it via Ollama:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/pull_vlm.ps1
# or pick a stronger one
powershell -ExecutionPolicy Bypass -File scripts/pull_vlm.ps1 -Model llava-phi3
```

Switch active model via either:

- edit `configs/agent.yaml` -> `vlms.active_visual_inspector` to one of
  `ollama_moondream` / `ollama_llava_phi3` / `ollama_llava_7b`, or
- set env `VLM_MODEL_KEY=ollama_llava_phi3` before running uvicorn.

Disable entirely by setting `policies.visual_inspect.enabled: false`.

## API

Visual alarm agent:

- `GET  /api/health`
- `GET  /api/alarms`
- `GET  /api/alarms/{alarm_id}`
- `POST /api/agent/analyze`
- `POST /api/agent/analyze/stream`
- `POST /api/agent/analyze/batch`

Auto-label agent (shared foundation):

- `POST /api/autolabel/run`
- `GET  /api/autolabel/batches` / `/api/autolabel/batches/{batch_id}`
- `GET  /api/autolabel/samples` / `/api/autolabel/samples/{sample_id}`
- `GET  /api/autolabel/reviews?status=pending`
- `POST /api/autolabel/reviews/{review_id}/decide`

Dataset version & YOLO export:

- `POST /api/datasets/snapshot`
- `GET  /api/datasets`
- `GET  /api/datasets/{dataset_id}`
- `POST /api/datasets/{dataset_id}/export-yolo`

Async Trainer Agent:

- `POST /api/trainer/jobs`
- `GET  /api/trainer/jobs/{job_id}`
- `GET  /api/trainer/jobs/{job_id}/logs`
- `POST /api/trainer/jobs/{job_id}/promote`

Autonomous training Agent (native LLM tool calling):

- `POST /api/training-agent/runs` (`mode=plan|execute`)
- `POST /api/training-agent/runs/stream`
- `GET  /api/training-agent/runs`
- `GET  /api/training-agent/runs/{run_id}`
- `GET  /api/training-agent/experiments`
- `GET  /api/training-agent/experiments/{experiment_id}`
- `GET  /api/training-agent/experiments/best`

The Agent must inspect dataset versions and runtime capacity before it can call
the final planning or training tool. Approved weights, epoch/batch limits, image
size, task compatibility, and promotion boundaries are enforced server-side.

Autonomous YOLO Training Agent:

- `POST /api/training-agent/runs` plans or executes a training run
- `GET  /api/training-agent/runs` lists persisted agent decisions
- `GET  /api/training-agent/runs/{run_id}?refresh=true` refreshes status and analyzes metrics

The training agent selects a compatible DatasetVersion, validates dataset readiness and runtime capabilities, clamps generated hyperparameters, exports YOLO data when needed, submits the existing Trainer task, and produces a structured result diagnosis. Tool decisions are recorded on every run.

By default, the planner uses the local Ollama model configured by `TRAINING_AGENT_LLM_MODEL` (`qwen3:4b`). The model proposes a dataset and hyperparameters, but deterministic validation enforces the dataset allowlist, YOLO weight allowlist, image-size divisibility, and user limits. Invalid output or an unavailable Ollama service automatically falls back to the deterministic planner. The planner uses `keep_alive=0` so its GPU memory is released before YOLO training.

For an 8 GB GPU, use a Q4 model such as `qwen3:8b` for occasional planning or a 3B/4B model for lower latency. Do not keep the planner loaded while YOLO is training. Verify that the Python environment has a CUDA-enabled PyTorch build with `python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"`; an NVIDIA GPU alone is not sufficient.

Plan without starting training:

```powershell
$body = @{
  task = "water_leak"
  objective = "balance precision and recall"
  mode = "plan"
  dry_run = $true
  constraints = @{ max_epochs = 80; max_batch = 16; device = "auto"; seed = 0 }
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/training-agent/runs `
  -ContentType "application/json" -Body $body
```

Change `mode` to `execute` to export the selected dataset and enqueue YOLO training. Redis and the Celery worker must be running for execute mode.

Run API + Redis + Celery worker:

```powershell
docker compose up --build redis api worker
```

Model version & error analysis agent:

- `POST /api/model-eval/versions`
- `POST /api/model-eval/metrics`
- `POST /api/model-eval/errors` / `/api/model-eval/errors/bulk`
- `GET  /api/model-eval/versions` / `/api/model-eval/metrics` / `/api/model-eval/errors`
- `POST /api/model-eval/runs`
- `GET  /api/model-eval/reports/{report_id}`
- `POST /api/model-eval/reports`

Active sampler:

- `POST /api/active-sampler/run`
- `GET  /api/active-sampler/results`
- `GET  /api/reviews?reason=active_learning`

Agent trace:

- `GET /api/trace/runs`
- `GET /api/trace/runs/{run_id}`
- `GET /api/trace/runs/{run_id}/tools`
- `GET /api/trace/runs/{run_id}/artifacts`

Pipeline orchestrator:

- `POST /api/pipeline/runs`
- `GET  /api/pipeline/runs/{run_id}`
- `GET  /api/pipeline/runs/{run_id}/audits`
- `POST /api/pipeline/runs/{run_id}/resume`
- `POST /api/pipeline/runs/{run_id}/retry`
- `GET  /api/pipeline/runs/{run_id}/stream`

See `docs/agent_architecture.md` for the shared-foundation layout.
