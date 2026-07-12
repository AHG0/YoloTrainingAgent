from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

from backend.app.models.active_sampler import (
    ActiveSamplerRun,
    CandidateImage,
    ModelPrediction,
    SampleRecommendation,
)
from backend.app.models.autolabel import ReviewRecord
from backend.app.services.active_sampler.embedding_provider import EmbeddingProvider, HashEmbeddingProvider
from backend.app.services.active_sampler.scoring import (
    business_priority_score,
    diversity_score,
    error_similarity_score,
    uncertainty_score,
    weighted_priority_score,
)
from backend.app.stores import active_sampler_run_store, review_store


SAMPLER_VERSION = "active_sampler_v1"


class ActiveSamplerRequest(BaseModel):
    unlabeled_images: list[CandidateImage] = Field(default_factory=list)
    error_cluster_embeddings: dict[str, list[float]] = Field(default_factory=dict)
    business_priority_tags: dict[str, float] = Field(default_factory=dict)
    top_k: int = Field(default=20, ge=1, le=500)
    sampler_version: str = SAMPLER_VERSION


def _run_id() -> str:
    return f"as_{uuid.uuid4().hex[:12]}"


def _priority(score: float) -> str:
    if score >= 0.65:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"


def _reason(scores: dict[str, float], cluster_id: str | None, candidate: CandidateImage) -> str:
    parts: list[str] = []
    if scores["uncertainty_score"] >= 0.5:
        parts.append("uncertain detection confidence in 0.3-0.6")
    if scores["error_similarity_score"] >= 0.7 and cluster_id:
        parts.append(f"visually similar to error cluster {cluster_id}")
    if scores["diversity_score"] >= 0.5:
        parts.append("adds scene diversity")
    if scores["business_priority_score"] > 0:
        parts.append(f"business priority tags: {', '.join(candidate.business_tags)}")
    return "; ".join(parts) or "selected by active sampler score"


def run_active_sampler(
    request: ActiveSamplerRequest,
    *,
    embedding_provider: EmbeddingProvider | None = None,
) -> ActiveSamplerRun:
    provider = embedding_provider or HashEmbeddingProvider()
    image_uris = {item.sample_id: item.image_uri for item in request.unlabeled_images}
    embeddings = provider.embed_images(image_uris)

    selected_embeddings: list[list[float]] = []
    remaining = list(request.unlabeled_images)
    recommendations: list[SampleRecommendation] = []

    while remaining and len(recommendations) < request.top_k:
        ranked: list[tuple[float, SampleRecommendation, CandidateImage, list[float]]] = []
        for candidate in remaining:
            embedding = embeddings.get(candidate.sample_id, [])
            u_score = uncertainty_score(candidate)
            e_score, cluster_id = error_similarity_score(embedding, request.error_cluster_embeddings)
            d_score = diversity_score(embedding, selected_embeddings)
            b_score = business_priority_score(candidate, request.business_priority_tags)
            score = weighted_priority_score(
                uncertainty=u_score,
                error_similarity=e_score,
                diversity=d_score,
                business_priority=b_score,
            )
            scores = {
                "uncertainty_score": u_score,
                "error_similarity_score": e_score,
                "diversity_score": d_score,
                "business_priority_score": b_score,
            }
            rec = SampleRecommendation(
                sample_id=candidate.sample_id,
                image_uri=candidate.image_uri,
                priority=_priority(score),
                reason=_reason(scores, cluster_id, candidate),
                priority_score=score,
                sampler_version=request.sampler_version,
                related_error_cluster_id=cluster_id,
                scores=scores,
            )
            ranked.append((score, rec, candidate, embedding))
        ranked.sort(key=lambda item: item[0], reverse=True)
        _, best_rec, best_candidate, best_embedding = ranked[0]
        recommendations.append(best_rec)
        selected_embeddings.append(best_embedding)
        remaining = [item for item in remaining if item.sample_id != best_candidate.sample_id]

    run = ActiveSamplerRun(
        run_id=_run_id(),
        sampler_version=request.sampler_version,
        recommendations=recommendations,
        input_count=len(request.unlabeled_images),
    )
    created_ids: list[str] = []
    for rec in recommendations:
        review = ReviewRecord(
            review_id=f"review_{run.run_id}_{rec.sample_id}",
            sample_id=rec.sample_id,
            batch_id=run.run_id,
            priority=rec.priority,  # type: ignore[arg-type]
            reason="active_learning",
            priority_score=rec.priority_score,
            sampler_version=rec.sampler_version,
            related_error_cluster_id=rec.related_error_cluster_id,
            issue_flags=[rec.reason],
        )
        review_store.upsert(review)
        created_ids.append(review.review_id)
    run.created_review_ids = created_ids
    active_sampler_run_store.upsert(run)
    return run


__all__ = [
    "ActiveSamplerRequest",
    "CandidateImage",
    "ModelPrediction",
    "run_active_sampler",
]
