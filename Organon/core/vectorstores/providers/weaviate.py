"""
ORGANON - Weaviate Vector Store Provider

Implements VectorStore against Weaviate's async REST/GraphQL API.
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


class WeaviateVectorStore(VectorStore):
    """Weaviate REST/GraphQL implementation of ORGANON's VectorStore interface."""

    def __init__(
        self,
        url: str = "http://localhost:8080",
        class_name: str = "OrganonDocument",
        api_key: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ConfigurationError("Weaviate url must be a non-empty string.")
        if not isinstance(class_name, str) or not class_name.strip():
            raise ConfigurationError("Weaviate class_name must be a non-empty string.")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigurationError("Weaviate api_key must be a non-empty string or None.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("Weaviate timeout must be a positive number.")

        self.url = url.rstrip("/")
        self.class_name = class_name.strip()
        self.api_key = api_key
        self.timeout = float(timeout)
        self.client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        """Initialize the Weaviate async HTTP client."""

        if self.client is not None:
            return

        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self.client = httpx.AsyncClient(
            base_url=self.url,
            headers=headers,
            timeout=self.timeout,
        )

    async def close(self) -> None:
        """Close the Weaviate async HTTP client."""

        if self.client is None:
            return
        await self.client.aclose()
        self.client = None

    @staticmethod
    def _build_where_operand(key: str, value: Any) -> dict[str, Any]:
        if isinstance(value, bool):
            return {"path": [key], "operator": "Equal", "valueBoolean": value}
        if isinstance(value, int):
            return {"path": [key], "operator": "Equal", "valueInt": value}
        if isinstance(value, float):
            return {"path": [key], "operator": "Equal", "valueNumber": value}
        return {"path": [key], "operator": "Equal", "valueText": str(value)}

    @classmethod
    def _build_where_filter(
        cls,
        tenant_id: str,
        filters: dict[str, Any] | None,
    ) -> dict[str, Any]:
        operands = [cls._build_where_operand("tenant_id", tenant_id)]
        if filters:
            for key, value in filters.items():
                if key == "$and" and isinstance(value, list):
                    for sub in value:
                        if isinstance(sub, dict):
                            for sub_k, sub_v in sub.items():
                                operands.append(cls._build_where_operand(sub_k, sub_v))
                else:
                    operands.append(cls._build_where_operand(key, value))
        if len(operands) == 1:
            return operands[0]
        return {"operator": "And", "operands": operands}

    async def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        tenant_id: str,
    ) -> None:
        """Batch-upsert tenant-isolated objects into Weaviate."""

        if self.client is None:
            raise RuntimeError("WeaviateVectorStore is not connected.")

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
        objects = []
        for doc_id, vec, doc_text, meta in zip(ids, vectors, documents, secured):
            props = dict(meta)
            props["organon_document_text"] = doc_text
            objects.append(
                {
                    "class": self.class_name,
                    "id": make_tenant_point_uuid(tenant_id, doc_id),
                    "vector": vec,
                    "properties": props,
                }
            )

        try:
            resp = await self.client.post("/v1/batch/objects", json={"objects": objects})
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Weaviate upsert failed: {exc}") from exc

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        tenant_id: str,
    ) -> list[VectorSearchResult]:
        """Search tenant-scoped objects via Weaviate GraphQL nearVector."""

        if self.client is None:
            raise RuntimeError("WeaviateVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        validate_search_inputs(query_vector=query_vector, top_k=top_k, filters=filters)

        extra_fields = []
        if filters:
            for key in filters:
                if key != "$and" and key.isidentifier():
                    extra_fields.append(key)

        fields_str = " ".join(
            ["tenant_id", "organon_document_id", "organon_document_text", *extra_fields]
        )

        query_body = {
            "query": (
                f"{{ Get {{ {self.class_name}("
                f"nearVector: {{ vector: {query_vector!r} }}, "
                f"limit: {top_k}, "
                f"where: {self._format_graphql(self._build_where_filter(tenant_id, filters))}"
                f") {{ {fields_str} _additional {{ id distance certainty }} }} }} }}"
            )
        }

        try:
            resp = await self.client.post("/v1/graphql", json=query_body)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"Weaviate search failed: {exc}") from exc

        rows = (
            data.get("data", {})
            .get("Get", {})
            .get(self.class_name, [])
        )

        results: list[VectorSearchResult] = []
        for row in rows:
            additional = row.pop("_additional", {}) if isinstance(row, dict) else {}
            original_id, doc_text, clean_meta = extract_clean_metadata(
                row,
                fallback_id=str(additional.get("id", "")),
            )
            if "certainty" in additional and additional["certainty"] is not None:
                score = float(additional["certainty"])
            else:
                score = 1.0 - float(additional.get("distance", 1.0))

            results.append(
                VectorSearchResult(
                    id=original_id,
                    document=doc_text,
                    score=score,
                    metadata=clean_meta,
                )
            )
        return results

    @classmethod
    def _format_graphql(cls, value: Any) -> str:
        if isinstance(value, dict):
            inner = ", ".join(f"{k}: {cls._format_graphql(v)}" for k, v in value.items())
            return f"{{ {inner} }}"
        if isinstance(value, list):
            return "[" + ", ".join(cls._format_graphql(v) for v in value) + "]"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return str(value)
        escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    async def delete(
        self,
        ids: list[str],
        *,
        tenant_id: str,
    ) -> None:
        """Delete tenant-scoped objects from Weaviate."""

        if self.client is None:
            raise RuntimeError("WeaviateVectorStore is not connected.")

        validate_tenant_id(tenant_id)
        if not ids:
            return

        payload = {
            "match": {
                "class": self.class_name,
                "where": {
                    "operator": "And",
                    "operands": [
                        self._build_where_operand("tenant_id", tenant_id),
                        {
                            "path": ["organon_document_id"],
                            "operator": "ContainsAny",
                            "valueTextArray": ids,
                        },
                    ],
                },
            }
        }

        try:
            resp = await self.client.request("DELETE", "/v1/batch/objects", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Weaviate delete failed: {exc}") from exc
