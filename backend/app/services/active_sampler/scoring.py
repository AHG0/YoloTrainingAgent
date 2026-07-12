from __future__ import annotations

import math

from backend.app.models.active_sampler import CandidateImage


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    dot = sum(a[i] * b[i] for i in range(n))
    norm_a = math.sqrt(sum(a[i] * a[i] for i in range(n)))
    norm_b = math.sqrt(sum(b[i] * b[i] for i in range(n)))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def uncertainty_score(candidate: CandidateImage) -> float:
    if not candidate.predictions:
        return 0.1
    best = 0.0
    for pred in candidate.predictions:
        conf = pred.confidence
        if 0.3 <= conf <= 0.6:
            # Peak at 0.45, fades to 0 at 0.3 and 0.6.
            score = 1.0 - min(abs(conf - 0.45) / 0.15, 1.0)
        else:
            score = 0.0
        best = max(best, score)
    return round(best, 6)


def error_similarity_score(
    embedding: list[float],
    cluster_embeddings: dict[str, list[float]],
) -> tuple[float, str | None]:
    best_score = 0.0
    best_cluster: str | None = None
    for cluster_id, cluster_vec in cluster_embeddings.items():
        score = cosine_similarity(embedding, cluster_vec)
        if score > best_score:
            best_score = score
            best_cluster = cluster_id
    return round(best_score, 6), best_cluster


def diversity_score(embedding: list[float], selected_embeddings: list[list[float]]) -> float:
    if not selected_embeddings:
        return 1.0
    max_similarity = max(cosine_similarity(embedding, selected) for selected in selected_embeddings)
    return round(max(0.0, 1.0 - max_similarity), 6)


def business_priority_score(candidate: CandidateImage, business_priority_tags: dict[str, float]) -> float:
    if not candidate.business_tags:
        return 0.0
    return round(max((business_priority_tags.get(tag, 0.0) for tag in candidate.business_tags), default=0.0), 6)


def weighted_priority_score(
    *,
    uncertainty: float,
    error_similarity: float,
    diversity: float,
    business_priority: float,
) -> float:
    return round(
        0.4 * uncertainty
        + 0.3 * error_similarity
        + 0.2 * diversity
        + 0.1 * business_priority,
        6,
    )
