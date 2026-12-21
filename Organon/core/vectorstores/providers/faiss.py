"""
ORGANON - FAISS Vector Store Provider

Local tenant-isolated vector store backed by optional 'faiss' and 'numpy'.
"""

import asyncio
import importlib
from typing import Any

import numpy as np

from core.exceptions import ConfigurationError
from core.vectorstores.base import VectorSearchResult, VectorStore
from core.vectorstores.validation import (
    extract_clean_metadata,
    prepare_secured_metadatas,
    validate_search_inputs,
    validate_tenant_id,
    validate_upsert_inputs,
)


class FAISSVectorStore(VectorStore):
    """Tenant-isolated local FAISS vector store using normalized inner-product search."""

    def __init__(self) -> None:
        self._faiss: Any | None = None
        self._connected = False
        self._lock = asyncio.Lock()
        self._tenants: dict[str, dict[str, tuple[list[float], str, dict[str, Any]]]] = {}
        self._indexes: dict[str, tuple[Any, list[str]]] = {}

    @staticmethod
    def _import_faiss() -> Any:
        try:
            return importlib.import_module("faiss")
        except ImportError as exc:
            raise ConfigurationError(
                "Optional dependency 'faiss-cpu' is required for FAISSVectorStore."
            ) from exc

    @staticmethod
    def _normalize_matrix(vectors: list[list[float]]) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return arr / norms

    def _rebuild_tenant_index(self, tenant_id: str) -> None:
        records = self._tenants.get(tenant_id, {})
        if not records:
            self._indexes.pop(tenant_id, None)
            return

        ordered_ids = list(records.keys())
        vectors = [records[doc_id][0] for doc_id in ordered_ids]
        matrix = self._normalize_matrix(vectors)
        index = self._faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._indexes[tenant_id] = (index, ordered_ids)

    @classmethod
    def _matches_filters(cls, meta: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        for key, expected in filters.items():
            if key == "$and" and isinstance(expected, list):
                if not all(cls._matches_filters(meta, sub) for sub in expected):
                    return False
            elif meta.get(key) != expected:
                return False
        return True

    async def connect(self) -> None:
        """Load the FAISS module and initialize state."""

        if self._connected:
            return
        self._faiss = self._import_faiss()
        self._connected = True

    async def close(self) -> None:
        """Release in-memory FAISS indexes."""

        self._indexes.clear()
        self._tenants.clear()
        self._connected = False

    async def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        tenant_id: str,
    ) -> None:
        """Insert or update vectors inside the tenant's FAISS partition."""

        if not self._connected or self._faiss is None:
            raise RuntimeError("FAISSVectorStore is not connected.")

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

        async with self._lock:
            tenant_records = self._tenants.setdefault(tenant_id, {})
            for doc_id, vec, doc_text, meta in zip(ids, vectors, documents, secured):
                payload = dict(meta)
                payload["organon_document_text"] = doc_text
                tenant_records[doc_id] = ([float(v) for v in vec], doc_text, payload)

            self._rebuild_tenant_index(tenant_id)

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Search cosine-normalized vectors within a single tenant."""

        if not self._connected or self._faiss is None:
            raise RuntimeError("FAISSVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        validate_search_inputs(query_vector=query_vector, top_k=top_k, filters=filters)

        async with self._lock:
            if tenant_id not in self._indexes:
                return []

            index, ordered_ids = self._indexes[tenant_id]
            tenant_records = self._tenants[tenant_id]
            query_mat = self._normalize_matrix([query_vector])
            search_k = len(ordered_ids) if filters else min(top_k, len(ordered_ids))
            scores, indices = index.search(query_mat, search_k)

            results: list[VectorSearchResult] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(ordered_ids):
                    continue
                doc_id = ordered_ids[idx]
                _, _, payload = tenant_records[doc_id]
                if not self._matches_filters(payload, filters):
                    continue
                original_id, doc_text, clean_meta = extract_clean_metadata(
                    payload,
                    fallback_id=doc_id,
                )
                results.append(
                    VectorSearchResult(
                        id=original_id,
                        document=doc_text,
                        score=float(score),
                        metadata=clean_meta,
                    )
                )
                if len(results) >= top_k:
                    break

            return results

    async def delete(
        self,
        ids: list[str],
        *,
        tenant_id: str,
    ) -> None:
        """Delete vectors from the tenant's FAISS partition."""

        if not self._connected or self._faiss is None:
            raise RuntimeError("FAISSVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        if not ids:
            return

        async with self._lock:
            tenant_records = self._tenants.get(tenant_id)
            if not tenant_records:
                return
            for doc_id in ids:
                tenant_records.pop(doc_id, None)
            self._rebuild_tenant_index(tenant_id)
