"""
ORGANON - Result Fusion

Combines ranked candidate lists from multiple retrieval strategies.
"""

from collections.abc import Sequence

from core.exceptions import ValidationError
from core.vectorstores.base import VectorSearchResult


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[VectorSearchResult]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[VectorSearchResult]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValidationError("RRF constant k must be a positive integer.")

    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
        raise ValidationError("top_k must be a positive integer.")

    fused_scores: dict[str, float] = {}
    best_results: dict[str, VectorSearchResult] = {}

    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            fused_scores[result.id] = fused_scores.get(result.id, 0.0) + (1.0 / (k + rank))
            existing = best_results.get(result.id)
            if existing is None or result.score > existing.score:
                best_results[result.id] = result

    merged = [
        VectorSearchResult(
            id=doc_id,
            document=best_results[doc_id].document,
            score=score,
            metadata=dict(best_results[doc_id].metadata),
        )
        for doc_id, score in fused_scores.items()
    ]

    merged.sort(key=lambda item: item.score, reverse=True)
    return merged[:top_k] if top_k is not None else merged


def weighted_score_fusion(
    result_lists: Sequence[Sequence[VectorSearchResult]],
    *,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[VectorSearchResult]:
    """Fuse multiple result lists using min-max normalized weighted scores."""

    if not result_lists:
        return []

    resolved_weights = list(weights) if weights is not None else [1.0] * len(result_lists)
    if len(resolved_weights) != len(result_lists):
        raise ValidationError("weights length must match result_lists length.")

    fused_scores: dict[str, float] = {}
    best_results: dict[str, VectorSearchResult] = {}

    for results, weight in zip(result_lists, resolved_weights):
        if not results or weight == 0:
            continue

        scores = [item.score for item in results]
        min_score = min(scores)
        max_score = max(scores)
        span = max_score - min_score

        for result in results:
            norm = (result.score - min_score) / span if span > 0 else 1.0
            fused_scores[result.id] = fused_scores.get(result.id, 0.0) + (weight * norm)
            existing = best_results.get(result.id)
            if existing is None or result.score > existing.score:
                best_results[result.id] = result

    merged = [
        VectorSearchResult(
            id=doc_id,
            document=best_results[doc_id].document,
            score=score,
            metadata=dict(best_results[doc_id].metadata),
        )
        for doc_id, score in fused_scores.items()
    ]

    merged.sort(key=lambda item: item.score, reverse=True)
    return merged[:top_k] if top_k is not None else merged
