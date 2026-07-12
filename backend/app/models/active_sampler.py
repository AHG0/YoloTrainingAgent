from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelPrediction(BaseModel):
    label: str
    confidence: float
    bbox: list[float] | None = None


class CandidateImage(BaseModel):
    sample_id: str
    image_uri: str
    predictions: list[ModelPrediction] = Field(default_factory=list)
    business_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class SampleRecommendation(BaseModel):
    sample_id: str
    image_uri: str
    priority: str
    reason: str
    priority_score: float
    sampler_version: str
    related_error_cluster_id: str | None = None
    scores: dict[str, float] = Field(default_factory=dict)


class ActiveSamplerRun(BaseModel):
    run_id: str
    sampler_version: str = "active_sampler_v1"
    recommendations: list[SampleRecommendation] = Field(default_factory=list)
    created_review_ids: list[str] = Field(default_factory=list)
    input_count: int = 0
    created_at: str = Field(default_factory=_now_iso)
