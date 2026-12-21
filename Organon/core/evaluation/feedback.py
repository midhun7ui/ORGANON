"""
ORGANON - User Feedback Store

Collects and summarizes tenant-isolated user ratings on RAG responses.
"""

import asyncio
from typing import Any

from core.evaluation.models import UserFeedback
from core.exceptions import ValidationError


class InMemoryFeedbackStore:
    """Tenant-isolated async store for user feedback on RAG answers."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._records: dict[str, list[UserFeedback]] = {}

    async def submit(self, feedback: UserFeedback) -> UserFeedback:
        """Persist a validated UserFeedback entry under its tenant."""

        if not isinstance(feedback, UserFeedback):
            raise ValidationError("Expected a UserFeedback instance.")

        async with self._lock:
            self._records.setdefault(feedback.tenant_id, []).append(feedback)
        return feedback

    async def list_for_tenant(
        self,
        tenant_id: str,
        *,
        limit: int = 50,
    ) -> list[UserFeedback]:
        """List newest feedback entries belonging to a tenant."""

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValidationError("limit must be a positive integer.")

        async with self._lock:
            items = list(reversed(self._records.get(tenant_id, [])))
        return items[:limit]

    async def summary(self, tenant_id: str) -> dict[str, Any]:
        """Compute aggregate feedback counts and average rating for a tenant."""

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")

        async with self._lock:
            items = list(self._records.get(tenant_id, []))

        if not items:
            return {
                "count": 0,
                "average_rating": 0.0,
                "positive_count": 0,
                "negative_count": 0,
            }

        positive = sum(1 for item in items if item.rating >= 3 or item.rating == 1)
        negative = sum(1 for item in items if item.rating in {-1, 2})
        avg = round(sum(item.rating for item in items) / len(items), 4)
        return {
            "count": len(items),
            "average_rating": avg,
            "positive_count": positive,
            "negative_count": negative,
        }
