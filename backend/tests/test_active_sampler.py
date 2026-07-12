from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.api.routes import active_sampler as active_route
from backend.app.api.routes import reviews as reviews_route
from backend.app.main import create_app
from backend.app.stores.active_sampler_store import ActiveSamplerRunStore
from backend.app.services.active_sampler.embedding_provider import EmbeddingProvider
from backend.app.services.active_sampler.sampler_service import (
    ActiveSamplerRequest,
    CandidateImage,
    ModelPrediction,
    run_active_sampler,
)
from backend.app.stores.review_store import ReviewStore


class FixedEmbeddingProvider(EmbeddingProvider):
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed_images(self, image_uris: dict[str, str]) -> dict[str, list[float]]:
        return {sample_id: self.vectors[sample_id] for sample_id in image_uris}


def _candidate(sample_id: str, image_uri: str, confidence: float, zone: str = "normal") -> CandidateImage:
    return CandidateImage(
        sample_id=sample_id,
        image_uri=image_uri,
        predictions=[ModelPrediction(label="leak", confidence=confidence)],
        business_tags=[zone],
    )


def test_active_sampler_scores_uncertainty_similarity_diversity_and_writes_reviews(
    tmp_path, monkeypatch
) -> None:
    review_store = ReviewStore(directory=tmp_path / "reviews")
    monkeypatch.setattr("backend.app.services.active_sampler.sampler_service.review_store", review_store)

    provider = FixedEmbeddingProvider(
        {
            "s_mid_similar": [1.0, 0.0],
            "s_high_conf": [0.2, 0.9],
            "s_duplicate_scene": [0.98, 0.02],
            "s_business": [0.0, 1.0],
        }
    )
    request = ActiveSamplerRequest(
        unlabeled_images=[
            _candidate("s_mid_similar", "/data/a.jpg", 0.45),
            _candidate("s_high_conf", "/data/b.jpg", 0.92),
            _candidate("s_duplicate_scene", "/data/c.jpg", 0.48),
            _candidate("s_business", "/data/d.jpg", 0.40, zone="high_risk_zone"),
        ],
        error_cluster_embeddings={"cluster_fn_001": [1.0, 0.0]},
        business_priority_tags={"high_risk_zone": 1.0},
        top_k=3,
    )

    result = run_active_sampler(request, embedding_provider=provider)

    assert result.sampler_version == "active_sampler_v1"
    assert len(result.recommendations) == 3
    assert result.recommendations[0].sample_id == "s_mid_similar"
    assert result.recommendations[0].related_error_cluster_id == "cluster_fn_001"
    assert result.recommendations[0].scores["uncertainty_score"] > 0.9
    assert result.recommendations[0].scores["error_similarity_score"] > 0.9
    assert "uncertain detection" in result.recommendations[0].reason

    review_records = review_store.list()
    assert len(review_records) == 3
    assert all(record.reason == "active_learning" for record in review_records)
    assert all(record.priority_score is not None for record in review_records)
    assert review_records[0].sampler_version == "active_sampler_v1"


def test_active_sampler_api_and_reviews_reason_filter(tmp_path, monkeypatch) -> None:
    review_store = ReviewStore(directory=tmp_path / "reviews")
    sampler_store = ActiveSamplerRunStore(directory=tmp_path / "sampler_runs")
    monkeypatch.setattr("backend.app.services.active_sampler.sampler_service.review_store", review_store)
    monkeypatch.setattr("backend.app.services.active_sampler.sampler_service.active_sampler_run_store", sampler_store)
    monkeypatch.setattr(active_route, "active_sampler_run_store", sampler_store)
    monkeypatch.setattr(reviews_route, "review_store", review_store)

    client = TestClient(create_app())
    response = client.post(
        "/api/active-sampler/run",
        json={
            "unlabeled_images": [
                {
                    "sample_id": "s_api",
                    "image_uri": "/data/api.jpg",
                    "predictions": [{"label": "leak", "confidence": 0.5}],
                    "business_tags": ["high_risk_zone"],
                }
            ],
            "error_cluster_embeddings": {"cluster_1": [1.0, 0.0]},
            "business_priority_tags": {"high_risk_zone": 1.0},
            "top_k": 1,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["recommendations"][0]["sample_id"] == "s_api"

    results = client.get("/api/active-sampler/results")
    assert results.status_code == 200
    assert results.json()[0]["run_id"] == body["run_id"]

    reviews = client.get("/api/reviews?reason=active_learning")
    assert reviews.status_code == 200
    assert reviews.json()[0]["sample_id"] == "s_api"
