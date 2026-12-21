"""
ORGANON - Ingestion Models

Defines structured input and result models for document ingestion.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IngestionItem:
    """Represents a single document ingestion request in a batch."""

    source: str | Path
    document_id: str
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("Document ID must be a non-empty string.")
        if self.metadata is not None and not isinstance(self.metadata, dict):
            raise ValueError("Metadata must be a dictionary or None.")


@dataclass(frozen=True)
class IngestionResult:
    """Structured result returned by the ORGANON ingestion pipeline."""

    document_id: str
    tenant_id: str
    version_id: str | None
    version_number: int | None
    status: str
    chunk_count: int
    content_hash: str | None = None
    redacted_count: int = 0
    security_flagged: bool = False
    error: str | None = None


@dataclass(frozen=True)
class BatchIngestionResult:
    """Aggregated outcome for a parallel batch ingestion run."""

    total: int
    succeeded: int
    failed: int
    results: list[IngestionResult] = field(default_factory=list)
