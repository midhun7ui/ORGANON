"""
ORGANON - Evaluation & Feedback Models

Defines inputs, metric scores, evaluation reports, and user feedback records.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from core.exceptions import ValidationError
from core.retrieval.models import Citation
from core.vectorstores.base import VectorSearchResult


@dataclass(frozen=True)
class EvaluationCase:
    """Single RAG query/answer/context sample to evaluate."""

    query: str
    answer: str
    retrieved_chunks: list[VectorSearchResult] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    expected_answer: str | None = None
    expected_document_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MetricScore:
    """Individual evaluation metric result."""

    name: str
    score: float
    passed: bool
    details: str = ""


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregated evaluation outcome across all configured evaluators."""

    overall_score: float
    metrics: list[MetricScore] = field(default_factory=list)
    passed: bool = False
    evaluated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class UserFeedback:
    """Tenant-scoped user feedback on a generated RAG response."""

    query: str
    answer: str
    rating: int
    tenant_id: str
    user_id: str
    comment: str | None = None
    citations: tuple[Citation, ...] = ()
    feedback_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValidationError("Feedback query must be a non-empty string.")
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValidationError("Feedback answer must be a non-empty string.")
        if not isinstance(self.tenant_id, str) or not self.tenant_id.strip():
            raise ValidationError("Feedback tenant_id must be a non-empty string.")
        if not isinstance(self.user_id, str) or not self.user_id.strip():
            raise ValidationError("Feedback user_id must be a non-empty string.")
        if isinstance(self.rating, bool) or not isinstance(self.rating, int):
            raise ValidationError("Feedback rating must be an integer.")
        if self.rating not in {-1, 1, 2, 3, 4, 5}:
            raise ValidationError("Feedback rating must be -1 (thumbs down) or 1..5.")
