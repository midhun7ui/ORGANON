"""
ORGANON - Pinecone Vector Store Provider

Implements VectorStore against Pinecone's async HTTP data-plane API.
"""

from typing import Any

import httpx

from core.exceptions import ConfigurationError, ProviderError
from core.vectorstores.base import VectorSearchResult, VectorStore
from core.vectorstores.validation import (
    extract_clean_metadata,
    prepare_secured_metadatas,
    validate_search_inputs,
    validate_tenant_id,
    validate_upsert_inputs,
)


class PineconeVectorStore(VectorStore):
    """Pinecone REST implementation of ORGANON's VectorStore interface."""

    def __init__(
        self,
        index_host: str,
        api_key: str,
        timeout: float = 15.0,
    ) -> None:
        if not isinstance(index_host, str) or not index_host.strip():
            raise ConfigurationError("Pinecone index_host must be a non-empty string.")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ConfigurationError("Pinecone api_key must be a non-empty string.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("Pinecone timeout must be a positive number.")

        normalized_host = index_host.strip().rstrip("/")
        if not normalized_host.startswith(("http://", "https://")):
            normalized_host = f"https://{normalized_host}"

        self.index_host = normalized_host
        self.api_key = api_key
        self.timeout = float(timeout)
        self.client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        """Initialize the Pinecone async HTTP client."""

        if self.client is not None:
            return

        self.client = httpx.AsyncClient(
            base_url=self.index_host,
            headers={
                "Api-Key": self.api_key,
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )

    async def close(self) -> None:
        """Close the Pinecone async HTTP client."""

        if self.client is None:
            return
        await self.client.aclose()
        self.client = None

    async def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        tenant_id: str,
    ) -> None:
        """Upsert vectors into the tenant-isolated Pinecone namespace."""

        if self.client is None:
            raise RuntimeError("PineconeVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        validate_upsert_inputs(
            ids=ids,
            vectors=vectors,
            documents=documents,
            metadatas=metadatas,
        )

        if not ids:
            return

        secured = prepare_secured_metadatas(ids, metadatas, tenant_id=tenant_id)
        records = []
        for doc_id, vec, doc_text, meta in zip(ids, vectors, documents, secured):
            record_meta = dict(meta)
            record_meta["organon_document_text"] = doc_text
            records.append(
                {
                    "id": doc_id,
                    "values": vec,
                    "metadata": record_meta,
                }
            )

        try:
            resp = await self.client.post(
                "/vectors/upsert",
                json={"vectors": records, "namespace": tenant_id},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Pinecone upsert failed: {exc}") from exc

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Query vectors inside the tenant namespace with mandatory tenant filtering."""

        if self.client is None:
            raise RuntimeError("PineconeVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        validate_search_inputs(query_vector=query_vector, top_k=top_k, filters=filters)

        tenant_filter: dict[str, Any] = {"tenant_id": {"$eq": tenant_id}}
        secured_filter = (
            {"$and": [tenant_filter, filters]} if filters else tenant_filter
        )

        payload = {
            "namespace": tenant_id,
            "vector": query_vector,
            "topK": top_k,
            "includeMetadata": True,
            "filter": secured_filter,
        }

        try:
            resp = await self.client.post("/query", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"Pinecone query failed: {exc}") from exc

        results: list[VectorSearchResult] = []
        for match in data.get("matches", []):
            original_id, doc_text, clean_meta = extract_clean_metadata(
                match.get("metadata"),
                fallback_id=str(match.get("id", "")),
            )
            results.append(
                VectorSearchResult(
                    id=original_id,
                    document=doc_text,
                    score=float(match.get("score", 0.0)),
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
        """Delete vectors only within the tenant's namespace."""

        if self.client is None:
            raise RuntimeError("PineconeVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        if not ids:
            return

        try:
            resp = await self.client.post(
                "/vectors/delete",
                json={"ids": ids, "namespace": tenant_id},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Pinecone delete failed: {exc}") from exc
