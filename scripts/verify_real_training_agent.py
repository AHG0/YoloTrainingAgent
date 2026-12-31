"""Run one bounded, real YOLO training-Agent acceptance test."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.models.training_agent import TrainingAgentConstraints, TrainingAgentRequest
from backend.app.services.agents.training_agent import run_training_agent
from backend.app.services.trainer import trainer_runner, trainer_service


def synchronous_submit(request):
    return trainer_service.submit_job(request, runner=trainer_runner.run_training_job)


def main() -> None:
    request = TrainingAgentRequest(
        task="water_leak",
        objective="Run a minimal real acceptance training and verify YOLO artifacts and metrics.",
        dataset_id="ds_water_leak_real_acceptance",
        mode="execute",
        approval_policy="auto",
        dry_run=False,
        use_llm_planner=True,
        constraints=TrainingAgentConstraints(
            max_epochs=1,
            max_batch=2,
            device="cpu",
            seed=0,
        ),
    )
    run = run_training_agent(request, submitter=synchronous_submit)
    output = Path("data/agent_shared/training_jobs/real_agent_acceptance.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    print(json.dumps({
        "run_id": run.run_id,
        "status": run.status,
        "job_id": run.job_id,
        "planner": run.plan.planner if run.plan else None,
        "model": run.plan.hyper_params.base_weights if run.plan else None,
        "error": run.error,
        "output": str(output),
    }, ensure_ascii=False))
    if run.status != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
