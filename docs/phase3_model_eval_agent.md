# Phase 3 Model Eval Agent

## Goal

Evaluate a newly trained YOLO model on a fixed holdout dataset, compare it with a base model, mine false positive / false negative cases, and produce a deployment gate decision:

```text
allow | needs_review | reject
```

## API

```text
POST /api/model-eval/runs
GET  /api/model-eval/reports/{report_id}
GET  /api/model-eval/errors?report_id=xxx
```

`POST /api/model-eval/runs`:

```json
{
  "candidate_model_id": "v_candidate",
  "base_model_id": "v_base",
  "holdout_dataset_id": "ds_holdout",
  "critical_classes": ["leak"]
}
```

## Backend Modules

| Module | Responsibility |
|---|---|
| `backend/app/services/model_eval/eval_service.py` | Main orchestration: validate inputs, run base/candidate evaluation, persist metrics, errors, report |
| `backend/app/services/model_eval/eval_runner.py` | Ultralytics YOLO validation runner and prediction/label loading |
| `backend/app/services/model_eval/error_extractor.py` | Greedy IoU matching, false positive and false negative extraction |
| `backend/app/services/model_eval/deployment_gate.py` | Release gate rules and `allow/reject/needs_review` decision |
| `backend/app/stores/model_eval_report_store.py` | JSON-backed report persistence, ready to migrate to SQLAlchemy repository |

## Metrics

The service writes `EvalMetric` for both base and candidate:

- `map50`
- `map50_95`
- `precision`
- `recall`
- `extra.per_class[class].precision`
- `extra.per_class[class].recall`
- `extra.raw`

## Error Cases

Candidate error cases are persisted with `report_id`:

- `false_positive`: prediction not matched to any GT box with same class and IoU >= 0.5
- `false_negative`: GT box not matched by any candidate prediction

Each `ErrorCase` includes:

- `report_id`
- `sample_id`
- `predicted_label`
- `predicted_confidence`
- `ground_truth_label`
- `bbox`
- `image_url`

## Deployment Gate

Rules:

1. Reject or review if candidate `mAP50-95` drops more than `0.01` against base.
2. Reject or review if any critical class recall drops more than `0.02`.
3. Reject or review if candidate false negatives increase beyond the threshold:
   - review threshold: `max(3, base_fn * 0.2)`
   - reject threshold: `max(5, base_fn * 0.5)`

Decision mapping:

```text
no risk              -> allow
risk                 -> needs_review
severe risk          -> reject
```

For compatibility with the older Model Eval report card, `deployment_suggestion.decision` maps:

```text
allow        -> promote
needs_review -> hold
reject       -> rollback
```

## Frontend Display Suggestions

Model analysis page should expose these fields:

- Decision badge: `deployment_decision`
- Gate reasons: `gate_reasons`
- Metric comparison table:
  - base/candidate `map50`, `map50_95`, `precision`, `recall`
  - `version_comparison.metric_deltas`
- Per-class table:
  - `candidate_metric.extra.per_class`
  - base vs candidate recall diff for critical classes
- Error case table:
  - `GET /api/model-eval/errors?report_id=xxx`
  - columns: `error_type`, `sample_id`, `predicted_label`, `ground_truth_label`, `confidence`, `bbox`
- Action panel:
  - `deployment_suggestion.next_actions`

## Verification

```text
python -m pytest backend\tests\test_model_eval_phase3.py             -> 3 passed
python -m pytest backend\tests\test_model_eval_agent.py backend\tests\test_model_eval_phase3.py -> 6 passed
python -m pytest backend\tests                                      -> 98 passed
npm run build                                                       -> passed
```
