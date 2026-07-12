from __future__ import annotations

import hashlib
from typing import Protocol


class EmbeddingProvider(Protocol):
    def embed_images(self, image_uris: dict[str, str]) -> dict[str, list[float]]:
        """Return image embeddings keyed by sample_id."""


class HashEmbeddingProvider:
    """Deterministic lightweight provider used until CLIP/DINOv2 is wired in."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def embed_images(self, image_uris: dict[str, str]) -> dict[str, list[float]]:
        vectors: dict[str, list[float]] = {}
        for sample_id, uri in image_uris.items():
            digest = hashlib.sha256(f"{sample_id}:{uri}".encode("utf-8")).digest()
            values = [digest[i] / 255.0 for i in range(self.dim)]
            vectors[sample_id] = values
        return vectors
