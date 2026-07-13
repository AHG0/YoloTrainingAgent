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
7. A successful training job is evaluated independently on the immutable
   holdout. Training-validation metrics are retained as diagnostics but never
   drive the experiment keep/reject decision.
8. The campaign controller either stops on a configured condition or launches
   the next round with the remaining epoch budget and the best comparable
   holdout experiment as its baseline.

## Phase 1 experiment intelligence

Execute mode now requires a locked holdout DatasetVersion. Before submission,
the Agent must call `list_training_history` in addition to dataset and runtime
inspection. Each execution creates a structured `ExperimentRecord` containing:

- experiment/run/job IDs and dataset lineage;
- locked holdout identity;
- explicit hypothesis and changed parameter fields;
- training configuration, metrics, metric deltas, and keep/reject decision;
- round/epoch budget, minimum useful improvement, and stop reason.

The first successful locked-holdout evaluation establishes a baseline.
Follow-up rounds may change a coherent full configuration, but every field must
remain inside the versioned decision space and the remaining campaign budget.
Submission is rejected before any training side effect when the holdout is not
locked or the round/total-epoch budget is exhausted. A candidate is kept only
when the primary holdout metric improves by at least `min_improvement`;
otherwise it is rejected with a structured stop reason.

## Holdout evaluation and campaign states

```text
training -> evaluating_locked_holdout -> keep/reject
                                      -> stop
                                      -> next round -> training
```

- External holdout-only datasets merge all declared train/val/test image
  directories into one evaluation split without modifying the source YAML.
- Internal frozen holdout IDs are exported only to
  `data/agent_shared/holdout_exports`; they are not added to training exports.
- Ultralytics validation runs with `workers=0` so it is safe inside a Windows
  Celery worker.
- `ExperimentRecord.evidence.metric_source` must equal `locked_holdout` for an
  experiment to be eligible as a baseline.
- Each completed round stores separate `training_metrics` and
  `holdout_metrics`, the evaluated image count, per-class evidence, and either
  `next_run_id` or `campaign_stop_reason`.
- Campaign advancement is idempotent. A duplicate Celery delivery reuses an
  existing later round instead of submitting another training job.
- Automatic iteration stops at the round budget, at the total epoch budget,
  after two consecutive rounds below the minimum improvement, or on any
  training/evaluation/submission error.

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
