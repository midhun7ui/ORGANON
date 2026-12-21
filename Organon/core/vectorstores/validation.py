"""
ORGANON - Vector Store Validation

Provides shared validation for vector store operations.
"""

import math
import uuid
from typing import Any

from core.exceptions import SecurityError
from core.validation import validate_metadata

RESERVED_VECTOR_METADATA_FIELDS = frozenset(
    {
        "tenant_id",
        "organon_document_id",
        "organon_document_text",
    }
)


def validate_tenant_id(tenant_id: str) -> None:
    """Reject missing or blank tenant identifiers."""

    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id cannot be empty.")


def make_tenant_point_uuid(tenant_id: str, document_id: str) -> str:
    """Generate a deterministic UUID scoped to a tenant and document ID."""

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"organon:{len(tenant_id)}:{tenant_id}:{document_id}",
        )
    )


def prepare_secured_metadatas(
    ids: list[str],
    metadatas: list[dict[str, Any]] | None,
    *,
    tenant_id: str,
) -> list[dict[str, Any]]:
    """Reject reserved metadata keys and attach trusted tenant/document IDs."""

    document_metadatas = metadatas if metadatas is not None else [{} for _ in ids]
    secured_metadatas: list[dict[str, Any]] = []

    for doc_id, metadata in zip(ids, document_metadatas):
        reserved = RESERVED_VECTOR_METADATA_FIELDS.intersection(metadata.keys())
        if reserved:
            raise SecurityError(f"Metadata contains reserved fields: {reserved}")

        secured = dict(metadata)
        secured["tenant_id"] = tenant_id
        secured["organon_document_id"] = doc_id
        secured_metadatas.append(secured)

    return secured_metadatas


def extract_clean_metadata(
    payload: dict[str, Any] | None,
    *,
    fallback_id: str,
) -> tuple[str, str, dict[str, Any]]:
    """Extract (document_id, document_text, clean_metadata) from a stored payload."""

    meta = dict(payload or {})
    original_id = str(meta.pop("organon_document_id", fallback_id))
    document_text = str(meta.pop("organon_document_text", ""))
    return original_id, document_text, meta


def validate_upsert_inputs(
    ids: list[str],
    vectors: list[list[float]],
    documents: list[str],
    metadatas: list[dict] | None = None,
) -> None:
    """Validate inputs before inserting or updating documents."""

    # Validate input lengths.
    if not (len(ids) == len(vectors) == len(documents)):
        raise ValueError("IDs, vectors, and documents must have matching lengths.")

    if metadatas is not None and len(metadatas) != len(ids):
        raise ValueError("Metadata count must match the number of IDs.")

    # Validate document IDs.
    for doc_id in ids:
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("Document IDs must be non-empty strings.")

    if len(ids) != len(set(ids)):
        raise ValueError("Document IDs must be unique within an upsert batch.")

    # Validate embedding vectors.
    for vector in vectors:
        if not vector:
            raise ValueError("Vectors must not be empty.")

        for value in vector:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError("Vector values must be finite numbers.")

    # All vectors must have equal dimensions.
    if vectors:
        expected_dimension = len(vectors[0])

        for vector in vectors:
            if len(vector) != expected_dimension:
                raise ValueError("All vectors must have the same dimensions.")

    # Validate document content.
    for document in documents:
        if not isinstance(document, str) or not document.strip():
            raise ValueError("Documents must be non-empty strings.")

    # Validate metadata.
    if metadatas is not None:
        for metadata in metadatas:
            if not isinstance(metadata, dict):
                raise ValueError("Each metadata entry must be a dictionary.")

            for key, value in metadata.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Metadata keys must be non-empty strings.")

                if isinstance(value, bool):
                    continue

                if isinstance(value, int):
                    continue

                if isinstance(value, float):
                    if not math.isfinite(value):
                        raise ValueError("Metadata float values must be finite.")
                    continue

                if isinstance(value, str):
                    continue

                raise ValueError(f"Unsupported metadata value type for key '{key}'.")

    validate_metadata(metadatas)


def validate_search_inputs(
    query_vector: list[float],
    top_k: int = 5,
    filters: dict | None = None,
) -> None:
    """Validate inputs before performing vector similarity search."""

    # Query vectors must not be empty.
    if not query_vector:
        raise ValueError("Query vector must not be empty.")

    # Query vector values must be finite numbers.
    for value in query_vector:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("Query vector values must be finite numbers.")

    # top_k must be a positive integer.
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Filters must be a dictionary when provided.
    if filters is not None and not isinstance(filters, dict):
        raise ValueError("Filters must be a dictionary.")
