"""
ORGANON - Security Audit Logging

Records structured authentication and authorization decisions without exposing secrets.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from core.observability.logging.base import Logger


@dataclass(frozen=True)
class SecurityAuditEvent:
    """Structured audit record for an authentication or authorization decision."""

    event_type: str
    decision: str
    action: str | None = None
    user_id: str | None = None
    tenant_id: str | None = None
    resource_type: str | None = None
    resource_ids: tuple[str, ...] = ()
    reason: str | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_context(self) -> dict[str, Any]:
        """Serialize into a structured log context dictionary."""

        payload: dict[str, Any] = {
            "event": f"security_audit.{self.event_type}",
            "decision": self.decision,
            "timestamp": self.timestamp.isoformat(),
        }
        if self.action is not None:
            payload["action"] = self.action
        if self.user_id is not None:
            payload["user_id"] = self.user_id
        if self.tenant_id is not None:
            payload["tenant_id"] = self.tenant_id
        if self.resource_type is not None:
            payload["resource_type"] = self.resource_type
        if self.resource_ids:
            payload["resource_ids"] = list(self.resource_ids)
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload


class SecurityAuditLogger:
    """Emits security audit events to a configured Logger and optional ring buffer."""

    def __init__(
        self,
        logger: Logger | None = None,
        *,
        retain_in_memory: bool = True,
        max_retained_events: int = 1000,
    ) -> None:
        self.logger = logger
        self.retain_in_memory = retain_in_memory
        self._events: deque[SecurityAuditEvent] = deque(maxlen=max_retained_events)

    @property
    def events(self) -> list[SecurityAuditEvent]:
        """Return retained audit events in chronological order."""

        return list(self._events)

    def record(self, event: SecurityAuditEvent) -> None:
        """Record an audit event without interrupting core execution if logging fails."""

        if self.retain_in_memory:
            self._events.append(event)

        if self.logger is None:
            return

        try:
            level = "info" if event.decision == "allow" else "warning"
            log_method = getattr(self.logger, level)
            log_method(
                f"Security audit: {event.event_type} -> {event.decision}",
                context=event.to_context(),
            )
        except Exception:
            pass
