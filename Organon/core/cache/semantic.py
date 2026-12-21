"""
ORGANON - Semantic Query Cache

Caches RAG QueryResults by embedding cosine similarity within strict tenant,
principal-authorization, filter, and active-version boundaries.
"""

import hashlib
import json
import math
import time
from typing import Any

from core.cache.base import CacheProvider
from core.engine.security_context import SecurityContext
from core.exceptions import ConfigurationError
from core.generation.base import TokenUsage
from core.generation.models import QueryResult
from core.retrieval.models import Citation
from core.vectorstores.base import VectorSearchResult


class SemanticCache:
    """Tenant- and permission-scoped semantic cache backed by CacheProvider."""

    def __init__(
        self,
        cache_provider: CacheProvider,
        *,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 300,
        max_entries_per_bucket: int = 50,
    ) -> None:
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not 0.0 < float(similarity_threshold) <= 1.0
        ):
            raise ConfigurationError(
                "similarity_threshold must be in (0.0, 1.0]."
            )
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
            raise ConfigurationError("ttl_seconds must be a positive integer.")
        if (
            isinstance(max_entries_per_bucket, bool)
            or not isinstance(max_entries_per_bucket, int)
            or max_entries_per_bucket <= 0
        ):
            raise ConfigurationError(
                "max_entries_per_bucket must be a positive integer."
            )

        self.cache_provider = cache_provider
        self.similarity_threshold = float(similarity_threshold)
        self.ttl_seconds = ttl_seconds
        self.max_entries_per_bucket = max_entries_per_bucket

    @staticmethod
    def build_principal_scope(
        security_context: SecurityContext,
        *,
        include_user_id: bool,
    ) -> str:
        """Build an authorization scope digest for cache key isolation."""

        payload = {
            "user_id": security_context.user_id if include_user_id else None,
            "roles": sorted(security_context.roles),
            "permissions": sorted(security_context.permissions),
        }
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def build_filters_hash(filters: dict[str, Any] | None) -> str:
        raw = json.dumps(filters or {}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        if len(vec_a) != len(vec_b) or not vec_a:
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        mag_a = math.sqrt(sum(a * a for a in vec_a))
        mag_b = math.sqrt(sum(b * b for b in vec_b))
        if mag_a == 0.0 or mag_b == 0.0:
            return 0.0
        return dot / (mag_a * mag_b)

    @staticmethod
    def _serialize_result(result: QueryResult) -> dict[str, Any]:
        return {
            "answer": result.answer,
            "sufficient_context": result.sufficient_context,
            "model": result.model,
            "warnings": list(result.warnings),
            "insufficiency_reason": result.insufficiency_reason,
            "retrieval_count": result.retrieval_count,
            "top_score": result.top_score,
            "usage": (
                {
                    "prompt_tokens": result.usage.prompt_tokens,
                    "completion_tokens": result.usage.completion_tokens,
                    "total_tokens": result.usage.total_tokens,
                }
                if result.usage is not None
                else None
            ),
            "citations": [
                {
                    "index": c.index,
                    "document_id": c.document_id,
                    "score": c.score,
                    "version_id": c.version_id,
                    "chunk_index": c.chunk_index,
                    "source": c.source,
                    "section_title": c.section_title,
                }
                for c in result.citations
            ],
            "retrieved_chunks": [
                {
                    "id": chunk.id,
                    "document": chunk.document,
                    "score": chunk.score,
                    "metadata": dict(chunk.metadata),
                }
                for chunk in result.retrieved_chunks
            ],
        }

    @staticmethod
    def _deserialize_result(data: dict[str, Any]) -> QueryResult:
        usage_raw = data.get("usage")
        usage = TokenUsage(**usage_raw) if isinstance(usage_raw, dict) else None
        citations = [Citation(**c) for c in data.get("citations", [])]
        chunks = [VectorSearchResult(**chunk) for chunk in data.get("retrieved_chunks", [])]

        return QueryResult(
            answer=data["answer"],
            citations=citations,
            retrieved_chunks=chunks,
            sufficient_context=bool(data.get("sufficient_context", False)),
            model=data.get("model"),
            usage=usage,
            warnings=list(data.get("warnings", [])),
            insufficiency_reason=data.get("insufficiency_reason"),
            retrieval_count=int(data.get("retrieval_count", 0)),
            top_score=float(data.get("top_score", 0.0)),
        )

    async def _get_epoch(self, tenant_id: str) -> int:
        epoch = await self.cache_provider.get("semcache:epoch", tenant_id=tenant_id)
        return int(epoch) if isinstance(epoch, int) else 0

    async def _bucket_key(
        self,
        *,
        tenant_id: str,
        principal_scope: str,
        filters: dict[str, Any] | None,
        top_k: int,
    ) -> str:
        epoch = await self._get_epoch(tenant_id)
        filters_hash = self.build_filters_hash(filters)
        return f"semcache:v{epoch}:{principal_scope}:{top_k}:{filters_hash}"

    async def lookup(
        self,
        query_vector: list[float],
        *,
        tenant_id: str,
        principal_scope: str,
        filters: dict[str, Any] | None,
        top_k: int,
    ) -> QueryResult | None:
        """Find the closest non-expired cached QueryResult above similarity_threshold."""

        bucket_key = await self._bucket_key(
            tenant_id=tenant_id,
            principal_scope=principal_scope,
            filters=filters,
            top_k=top_k,
        )
        raw_bucket = await self.cache_provider.get(bucket_key, tenant_id=tenant_id)
        if not isinstance(raw_bucket, list) or not raw_bucket:
            return None

        now = time.time()
        best_score = -1.0
        best_entry: dict[str, Any] | None = None

        for entry in raw_bucket:
            if not isinstance(entry, dict):
                continue
            expires_at = entry.get("expires_at")
            if isinstance(expires_at, (int, float)) and now >= float(expires_at):
                continue
            vec = entry.get("query_vector")
            if not isinstance(vec, list):
                continue
            score = self._cosine_similarity(query_vector, vec)
            if score >= self.similarity_threshold and score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is None:
            return None

        return self._deserialize_result(best_entry["result"])

    async def store(
        self,
        query_vector: list[float],
        result: QueryResult,
        *,
        tenant_id: str,
        principal_scope: str,
        filters: dict[str, Any] | None,
        top_k: int,
    ) -> None:
        """Store a QueryResult in the tenant- and permission-scoped semantic cache."""

        bucket_key = await self._bucket_key(
            tenant_id=tenant_id,
            principal_scope=principal_scope,
            filters=filters,
            top_k=top_k,
        )
        existing = await self.cache_provider.get(bucket_key, tenant_id=tenant_id)
        now = time.time()
        entries = [
            entry
            for entry in (existing if isinstance(existing, list) else [])
            if isinstance(entry, dict)
            and (
                not isinstance(entry.get("expires_at"), (int, float))
                or now < float(entry["expires_at"])
            )
        ]

        entries.append(
            {
                "query_vector": [float(v) for v in query_vector],
                "result": self._serialize_result(result),
                "expires_at": now + self.ttl_seconds,
            }
        )

        if len(entries) > self.max_entries_per_bucket:
            entries = entries[-self.max_entries_per_bucket :]

        await self.cache_provider.set(
            bucket_key,
            entries,
            tenant_id=tenant_id,
            ttl_seconds=self.ttl_seconds,
        )

    async def invalidate_tenant(self, tenant_id: str) -> None:
        """Invalidate all semantic cache entries for a tenant in O(1)."""

        epoch = await self._get_epoch(tenant_id)
        await self.cache_provider.set(
            "semcache:epoch",
            epoch + 1,
            tenant_id=tenant_id,
            ttl_seconds=None,
        )
