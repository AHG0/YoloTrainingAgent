# Phase 4 Active Sampler

## Goal

Select the next highest-value unlabeled images for human review by combining:

- model uncertainty
- similarity to historical error clusters
- embedding diversity
- business priority

Selected samples are written to the Review Queue as `ReviewRecord(reason="active_learning")`.

## API

```text
POST /api/active-sampler/run
GET  /api/active-sampler/results
GET  /api/reviews?reason=active_learning
```

`POST /api/active-sampler/run`:

```json
{
  "unlabeled_images": [
    {
      "sample_id": "img_001",
      "image_uri": "/data/unlabeled/img_001.jpg",
      "predictions": [{"label": "leak", "confidence": 0.45}],
      "business_tags": ["high_risk_zone"],
      "metadata": {"camera_id": "A-01"}
    }
  ],
  "error_cluster_embeddings": {
    "cluster_fn_001": [1.0, 0.0]
  },
  "business_priority_tags": {
    "high_risk_zone": 1.0
  },
  "top_k": 20
}
```

## Scoring

```text
priority_score =
0.4 * uncertainty_score
+ 0.3 * error_similarity_score
+ 0.2 * diversity_score
+ 0.1 * business_priority_score
```

### uncertainty_score

Detection confidence in `[0.3, 0.6]` is prioritized. The score peaks at `0.45` and fades toward `0.3` and `0.6`.

### error_similarity_score

Cosine similarity between candidate image embedding and provided error cluster embeddings. The highest matching cluster is saved as `related_error_cluster_id`.

### diversity_score

Greedy selection with embedding de-duplication:

- first selected candidate gets `1.0`
- later candidates get `1 - max_similarity_to_selected`

This avoids selecting many near-duplicate images from the same scene.

### business_priority_score

Uses configured `business_priority_tags`, e.g. `high_risk_zone: 1.0`.

## Backend Modules

| Module | Responsibility |
|---|---|
| `backend/app/services/active_sampler/sampler_service.py` | Orchestrates scoring, greedy diversity selection, and ReviewRecord writes |
| `backend/app/services/active_sampler/scoring.py` | Pure scoring functions |
| `backend/app/services/active_sampler/embedding_provider.py` | `EmbeddingProvider` abstraction plus deterministic `HashEmbeddingProvider` |
| `backend/app/models/active_sampler.py` | Candidate, prediction, recommendation, and run schemas |
| `backend/app/stores/active_sampler_store.py` | Stores sampler runs |
| `backend/app/api/routes/active_sampler.py` | Active sampler API |
| `backend/app/api/routes/reviews.py` | Top-level reviews query API |

## ReviewRecord Fields

Active learning records include:

- `sample_id`
- `priority`
- `reason = active_learning`
- `priority_score`
- `sampler_version`
- `related_error_cluster_id`
- `issue_flags[0]`: human-readable recommendation reason

## Frontend Display Suggestions

Recommended fields for an Active Learning page or Review Queue column:

- `priority`
- `priority_score`
- `issue_flags[0]` as recommendation reason
- `sampler_version`
- `related_error_cluster_id`
- score breakdown from `ActiveSamplerRun.recommendations[].scores`
  - `uncertainty_score`
  - `error_similarity_score`
  - `diversity_score`
  - `business_priority_score`

## Verification

```text
python -m pytest backend\tests\test_active_sampler.py  -> 2 passed
python -m pytest backend\tests                         -> 100 passed
npm run build                                          -> passed
```
