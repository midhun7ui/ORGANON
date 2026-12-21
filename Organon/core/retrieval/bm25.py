"""
ORGANON - Sparse BM25 Retriever

Provides tenant-isolated BM25 keyword search over indexed document chunks.
"""

import math
import re
from collections import Counter
from typing import Any

from core.exceptions import ConfigurationError, ValidationError
from core.retrieval.base import Retriever
from core.vectorstores.base import VectorSearchResult


class BM25Retriever(Retriever):
    """In-memory tenant-isolated BM25Okapi sparse retriever."""

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or k1 <= 0:
            raise ConfigurationError("BM25 k1 must be a positive number.")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not 0.0 <= float(b) <= 1.0:
            raise ConfigurationError("BM25 b must be between 0.0 and 1.0.")

        self.k1 = float(k1)
        self.b = float(b)
        self._tenants: dict[str, dict[str, tuple[str, dict[str, Any], Counter[str]]]] = {}

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        return cls._TOKEN_RE.findall(text.lower())

    @classmethod
    def _matches_filters(
        cls,
        metadata: dict[str, Any],
        filters: dict[str, Any] | None,
    ) -> bool:
        if not filters:
            return True

        for key, expected in filters.items():
            if key == "$and" and isinstance(expected, list):
                if not all(cls._matches_filters(metadata, sub) for sub in expected):
                    return False
            elif metadata.get(key) != expected:
                return False
        return True

    async def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        tenant_id: str,
    ) -> None:
        """Index or update sparse documents within a tenant."""

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")
        if len(ids) != len(documents):
            raise ValidationError("ids and documents must have matching lengths.")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValidationError("metadatas must match ids length.")

        tenant_store = self._tenants.setdefault(tenant_id, {})
        meta_list = metadatas if metadatas is not None else [{} for _ in ids]

        for doc_id, text, meta in zip(ids, documents, meta_list):
            tokens = Counter(self._tokenize(text))
            tenant_store[doc_id] = (text, dict(meta), tokens)

    async def delete(self, ids: list[str], *, tenant_id: str) -> None:
        """Delete sparse entries scoped to a tenant."""

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")

        tenant_store = self._tenants.get(tenant_id)
        if not tenant_store:
            return

        for doc_id in ids:
            tenant_store.pop(doc_id, None)

    async def retrieve(
        self,
        query: str,
        *,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Score matching tenant chunks using BM25Okapi."""

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")

        tenant_store = self._tenants.get(tenant_id)
        if not tenant_store:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        candidates = [
            (doc_id, text, meta, tf_counter)
            for doc_id, (text, meta, tf_counter) in tenant_store.items()
            if self._matches_filters(meta, filters)
        ]

        if not candidates:
            return []

        num_docs = len(candidates)
        doc_lengths = [sum(tf.values()) for _, _, _, tf in candidates]
        avg_dl = sum(doc_lengths) / num_docs if num_docs else 0.0
        if avg_dl == 0.0:
            return []

        doc_freqs: dict[str, int] = {}
        unique_query_tokens = set(query_tokens)
        for token in unique_query_tokens:
            doc_freqs[token] = sum(1 for _, _, _, tf in candidates if tf.get(token, 0) > 0)

        scored: list[VectorSearchResult] = []
        for (doc_id, text, meta, tf_counter), dl in zip(candidates, doc_lengths):
            score = 0.0
            for token in query_tokens:
                tf = tf_counter.get(token, 0)
                if tf == 0:
                    continue
                df = doc_freqs[token]
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                scored.append(
                    VectorSearchResult(
                        id=doc_id,
                        document=text,
                        score=score,
                        metadata=dict(meta),
                    )
                )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
