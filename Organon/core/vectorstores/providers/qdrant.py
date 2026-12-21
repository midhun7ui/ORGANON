"""
ORGANON - Qdrant Vector Store Provider

Implements VectorStore against Qdrant's async HTTP REST API with tenant isolation.
"""

from typing import Any

import httpx

from core.exceptions import ConfigurationError, ProviderError
from core.vectorstores.base import VectorSearchResult, VectorStore
from core.vectorstores.validation import (
    extract_clean_metadata,
    make_tenant_point_uuid,
    prepare_secured_metadatas,
    validate_search_inputs,
    validate_tenant_id,
    validate_upsert_inputs,
)


class QdrantVectorStore(VectorStore):
    """Qdrant REST implementation of ORGANON's VectorStore interface."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "organon",
        api_key: str | None = None,
        timeout: float = 15.0,
        vector_size: int | None = None,
    ) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ConfigurationError("Qdrant url must be a non-empty string.")
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ConfigurationError("Qdrant collection_name must be a non-empty string.")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigurationError("Qdrant api_key must be a non-empty string or None.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("Qdrant timeout must be a positive number.")
        if vector_size is not None and (
            isinstance(vector_size, bool) or not isinstance(vector_size, int) or vector_size <= 0
        ):
            raise ConfigurationError("Qdrant vector_size must be a positive integer.")

        self.url = url.rstrip("/")
        self.collection_name = collection_name.strip()
        self.api_key = api_key
        self.timeout = float(timeout)
        self.vector_size = vector_size
        self.client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        """Initialize the Qdrant HTTP client and ensure collection exists when sized."""

        if self.client is not None:
            return

        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["api-key"] = self.api_key

        self.client = httpx.AsyncClient(
            base_url=self.url,
            headers=headers,
            timeout=self.timeout,
        )

        if self.vector_size is not None:
            await self._ensure_collection(self.vector_size)

    async def close(self) -> None:
        """Close the Qdrant HTTP client."""

        if self.client is None:
            return
        await self.client.aclose()
        self.client = None

    async def _ensure_collection(self, size: int) -> None:
        assert self.client is not None
        try:
            resp = await self.client.get(f"/collections/{self.collection_name}")
            if resp.status_code == 404:
                create_resp = await self.client.put(
                    f"/collections/{self.collection_name}",
                    json={"vectors": {"size": size, "distance": "Cosine"}},
                )
                create_resp.raise_for_status()
            else:
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Qdrant collection initialization failed: {exc}") from exc

    @staticmethod
    def _build_filter(
        tenant_id: str,
        filters: dict[str, Any] | None,
    ) -> dict[str, Any]:
        must_clauses: list[dict[str, Any]] = [
            {"key": "tenant_id", "match": {"value": tenant_id}}
        ]
        if filters:
            for key, value in filters.items():
                if key == "$and" and isinstance(value, list):
                    for sub in value:
                        if isinstance(sub, dict):
                            for sub_k, sub_v in sub.items():
                                must_clauses.append(
                                    {"key": sub_k, "match": {"value": sub_v}}
                                )
                else:
                    must_clauses.append({"key": key, "match": {"value": value}})
        return {"must": must_clauses}

    async def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        tenant_id: str,
    ) -> None:
        """Insert or update vectors inside the tenant boundary."""

        if self.client is None:
            raise RuntimeError("QdrantVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        validate_upsert_inputs(
            ids=ids,
            vectors=vectors,
            documents=documents,
            metadatas=metadatas,
        )

        if not ids:
            return

        if self.vector_size is None:
            self.vector_size = len(vectors[0])
            await self._ensure_collection(self.vector_size)

        secured = prepare_secured_metadatas(ids, metadatas, tenant_id=tenant_id)
        points = []
        for doc_id, vec, doc_text, meta in zip(ids, vectors, documents, secured):
            payload = dict(meta)
            payload["organon_document_text"] = doc_text
            points.append(
                {
                    "id": make_tenant_point_uuid(tenant_id, doc_id),
                    "vector": vec,
                    "payload": payload,
                }
            )

        try:
            resp = await self.client.put(
                f"/collections/{self.collection_name}/points?wait=true",
                json={"points": points},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Qdrant upsert failed: {exc}") from exc

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Search tenant-scoped vectors in Qdrant."""

        if self.client is None:
            raise RuntimeError("QdrantVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        validate_search_inputs(query_vector=query_vector, top_k=top_k, filters=filters)

        payload = {
            "vector": query_vector,
            "limit": top_k,
            "with_payload": True,
            "filter": self._build_filter(tenant_id, filters),
        }

        try:
            resp = await self.client.post(
                f"/collections/{self.collection_name}/points/search",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"Qdrant search failed: {exc}") from exc

        results: list[VectorSearchResult] = []
        for hit in data.get("result", []):
            original_id, doc_text, clean_meta = extract_clean_metadata(
                hit.get("payload"),
                fallback_id=str(hit.get("id", "")),
            )
            results.append(
                VectorSearchResult(
                    id=original_id,
                    document=doc_text,
                    score=float(hit.get("score", 0.0)),
                    metadata=clean_meta,
                )
            )
        return results

    async def delete(
        self,
        ids: list[str],
        *,
        tenant_id: str,
    ) -> None:
        """Delete tenant-scoped vectors from Qdrant."""

        if self.client is None:
            raise RuntimeError("QdrantVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        if not ids:
            return

        point_ids = [make_tenant_point_uuid(tenant_id, doc_id) for doc_id in ids]
        payload = {
            "filter": {
                "must": [
                    {"key": "tenant_id", "match": {"value": tenant_id}},
                    {"has_id": point_ids},
                ]
            }
        }

        try:
            resp = await self.client.post(
                f"/collections/{self.collection_name}/points/delete?wait=true",
                json=payload,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Qdrant delete failed: {exc}") from exc
