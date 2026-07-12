# Autonomous YOLO Training Agent

The training Agent uses Ollama native tool calling rather than treating a JSON
planning response as a tool invocation.

## Planning and execution

1. `list_dataset_versions` returns only training-ready versions for the task.
2. `inspect_training_runtime` returns Ultralytics and CUDA capacity.
3. The LLM selects the dataset, YOLO generation/size, and hyperparameters.
4. In plan mode it calls `finalize_training_plan`; in execute mode it calls
   `submit_yolo_training`.
5. Server-side validation enforces the dataset task, YOLO allowlist, epoch and
   batch budgets, image-size alignment, seed, and separate promotion review.
6. Celery executes the persisted job and writes logs, weights, and metrics.
7. At terminal status the result-review Agent calls `inspect_training_result`
   and then `finalize_training_analysis`.

## Phase 1 experiment intelligence

Execute mode now requires a locked holdout DatasetVersion. Before submission,
the Agent must call `list_training_history` in addition to dataset and runtime
inspection. Each execution creates a structured `ExperimentRecord` containing:

- experiment/run/job IDs and dataset lineage;
- locked holdout identity;
- explicit hypothesis and changed parameter fields;
- training configuration, metrics, metric deltas, and keep/reject decision;
- round/epoch budget, minimum useful improvement, and stop reason.

The first successful experiment establishes a baseline. Follow-up experiments
must change exactly one parameter group relative to the selected best baseline.
Submission is rejected before any training side effect when the holdout is not
locked, the round or total-epoch budget is exhausted, or more than one parameter
group changes. A candidate is kept only when the primary metric improves by at
least `min_improvement`; otherwise it is rejected with a structured stop reason.

History APIs:

```text
GET /api/training-agent/experiments
GET /api/training-agent/experiments/{experiment_id}
GET /api/training-agent/experiments/best?task=...&dataset_lineage_root=...&metric=map50_95
```

The current allowlist is YOLOv8 n/s/m and YOLO11 n/s/m. Extend
`_APPROVED_YOLO_WEIGHTS` only after the corresponding weights and runtime have
been qualified.

## Model compatibility

The default training model is `qwen3:8b`. On the validated local Ollama setup,
`qwen3:4b` described calls in ordinary text but did not emit protocol-level
tool calls. A failed native loop is recorded and falls back to the deterministic
planner; it never bypasses the server-side policy checks.

## Example

```json
POST /api/training-agent/runs
{
  "task": "water_leak",
  "objective": "maximize recall without excessive false alarms",
  "mode": "execute",
  "dry_run": true,
  "use_llm_planner": true,
  "constraints": {
    "max_epochs": 20,
    "max_batch": 4,
    "device": "auto",
    "seed": 0
  }
}
```
