"""
ORGANON - Lexical Overlap Reranker

Zero-dependency reranker combining query term coverage, phrase boost, and base score.
"""

import re
from collections.abc import Sequence

from core.exceptions import ConfigurationError, ValidationError
from core.retrieval.rerankers.base import Reranker
from core.vectorstores.base import VectorSearchResult


class LexicalOverlapReranker(Reranker):
    """Reranks candidates using lexical term coverage and phrase matching."""

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

    def __init__(self, base_weight: float = 0.5) -> None:
        if (
            isinstance(base_weight, bool)
            or not isinstance(base_weight, (int, float))
            or not 0.0 <= float(base_weight) <= 1.0
        ):
            raise ConfigurationError("base_weight must be between 0.0 and 1.0.")

        self.base_weight = float(base_weight)

    @classmethod
    def _tokenize(cls, text: str) -> set[str]:
        return set(cls._TOKEN_RE.findall(text.lower()))

    async def rerank(
        self,
        query: str,
        results: Sequence[VectorSearchResult],
        top_n: int | None = None,
    ) -> list[VectorSearchResult]:
        """Rerank retrieved candidates using lexical overlap and base score."""

        if not isinstance(query, str) or not query.strip():
            raise ValidationError("Query must be a non-empty string.")
        if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0):
            raise ValidationError("top_n must be a positive integer.")
        if not results:
            return []

        query_tokens = self._tokenize(query)
        normalized_query = " ".join(query.lower().split())

        scores = [item.score for item in results]
        min_score = min(scores)
        max_score = max(scores)
        span = max_score - min_score

        reranked: list[VectorSearchResult] = []
        for item in results:
            norm_base = (
                (item.score - min_score) / span
                if span > 0
                else min(1.0, max(0.0, float(item.score)))
            )
            doc_tokens = self._tokenize(item.document)
            coverage = (
                len(query_tokens & doc_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
            phrase_boost = 0.15 if normalized_query and normalized_query in item.document.lower() else 0.0
            lexical_score = min(1.0, coverage + phrase_boost)
            combined = (self.base_weight * norm_base) + ((1.0 - self.base_weight) * lexical_score)

            reranked.append(
                VectorSearchResult(
                    id=item.id,
                    document=item.document,
                    score=combined,
                    metadata=dict(item.metadata),
                )
            )

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_n] if top_n is not None else reranked
