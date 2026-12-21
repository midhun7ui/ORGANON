"""
ORGANON - Cross-Encoder Reranker

Reranks candidate chunks using Sentence Transformers CrossEncoder models.
"""

import asyncio
import importlib
import math
from collections.abc import Sequence
from typing import Any

from core.exceptions import ConfigurationError, ProviderError, ValidationError
from core.retrieval.rerankers.base import Reranker
from core.vectorstores.base import VectorSearchResult


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranker backed by sentence_transformers.CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        normalize_logits: bool = True,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ConfigurationError("CrossEncoder model_name must be a non-empty string.")
        if not isinstance(device, str) or not device.strip():
            raise ConfigurationError("CrossEncoder device must be a non-empty string.")
        if not isinstance(normalize_logits, bool):
            raise ConfigurationError("CrossEncoder normalize_logits must be a boolean.")

        self.model_name = model_name
        self.device = device
        self.normalize_logits = normalize_logits
        self.model: Any | None = None

    @staticmethod
    def _import_cross_encoder() -> Any:
        try:
            module = importlib.import_module("sentence_transformers")
            return module.CrossEncoder
        except (ImportError, AttributeError) as exc:
            raise ConfigurationError(
                "sentence-transformers with CrossEncoder is required for CrossEncoderReranker."
            ) from exc

    async def connect(self) -> None:
        """Load the CrossEncoder model."""

        if self.model is not None:
            return

        cross_encoder_cls = self._import_cross_encoder()
        self.model = await asyncio.to_thread(
            cross_encoder_cls,
            self.model_name,
            device=self.device,
        )

    async def close(self) -> None:
        """Release the loaded model."""

        self.model = None

    async def rerank(
        self,
        query: str,
        results: Sequence[VectorSearchResult],
        top_n: int | None = None,
    ) -> list[VectorSearchResult]:
        """Score query-document pairs and return sorted results."""

        if self.model is None:
            raise ProviderError("CrossEncoderReranker is not connected.")
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("Query must be a non-empty string.")
        if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0):
            raise ValidationError("top_n must be a positive integer.")
        if not results:
            return []

        pairs = [(query, item.document) for item in results]
        raw_scores = await asyncio.to_thread(self.model.predict, pairs)

        def _normalize(value: float) -> float:
            if not self.normalize_logits:
                return float(value)
            clamped = max(-50.0, min(50.0, float(value)))
            return 1.0 / (1.0 + math.exp(-clamped))

        reranked = [
            VectorSearchResult(
                id=item.id,
                document=item.document,
                score=_normalize(score),
                metadata=dict(item.metadata),
            )
            for item, score in zip(results, raw_scores)
        ]

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_n] if top_n is not None else reranked
