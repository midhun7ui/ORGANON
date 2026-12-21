"""
ORGANON - Langfuse Tracing Integration (Optional)

Exports ORGANON traces and spans to Langfuse's ingestion API via httpx.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import httpx

from core.exceptions import ConfigurationError
from core.observability.tracing.base import Span, Tracer


class LangfuseSpan(Span):
    """Represents a buffered span destined for Langfuse ingestion."""

    def __init__(
        self,
        name: str,
        *,
        trace_id: str,
        parent_observation_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.trace_id = trace_id
        self.span_id = uuid4().hex
        self.parent_observation_id = parent_observation_id
        self.attributes = dict(attributes) if attributes else {}
        self.status = "ok"
        self.exception_type: str | None = None
        self.start_time = datetime.now(timezone.utc)
        self.end_time: datetime | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def record_exception(self, exception: Exception) -> None:
        self.exception_type = type(exception).__name__

    def set_status(self, status: str) -> None:
        self.status = status

    def end(self) -> None:
        if self.end_time is not None:
            return
        self.end_time = datetime.now(timezone.utc)

    def to_ingestion_event(self) -> dict[str, Any]:
        metadata = dict(self.attributes)
        if self.exception_type is not None:
            metadata["exception_type"] = self.exception_type

        body: dict[str, Any] = {
            "id": self.span_id,
            "traceId": self.trace_id,
            "name": self.name,
            "startTime": self.start_time.isoformat(),
            "endTime": (self.end_time or datetime.now(timezone.utc)).isoformat(),
            "metadata": metadata,
            "level": "ERROR" if self.status == "error" else "DEFAULT",
        }
        if self.parent_observation_id is not None:
            body["parentObservationId"] = self.parent_observation_id

        return {
            "id": uuid4().hex,
            "type": "span-create",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "body": body,
        }


class LangfuseTracer(Tracer):
    """Optional Langfuse tracer exporting spans over HTTP ingestion API."""

    def __init__(
        self,
        public_key: str,
        secret_key: str,
        host: str = "https://cloud.langfuse.com",
        timeout: float = 5.0,
    ) -> None:
        if not isinstance(public_key, str) or not public_key.strip():
            raise ConfigurationError("Langfuse public_key must be a non-empty string.")
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise ConfigurationError("Langfuse secret_key must be a non-empty string.")
        if not isinstance(host, str) or not host.strip():
            raise ConfigurationError("Langfuse host must be a non-empty string.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("Langfuse timeout must be a positive number.")

        self.public_key = public_key.strip()
        self.secret_key = secret_key.strip()
        self.host = host.rstrip("/")
        self.timeout = float(timeout)
        self._current_span: ContextVar[LangfuseSpan | None] = ContextVar(
            "organon_langfuse_span",
            default=None,
        )
        self._pending_events: list[dict[str, Any]] = []
        self._recorded_trace_ids: set[str] = set()
        self.client = httpx.Client(
            base_url=self.host,
            auth=(self.public_key, self.secret_key),
            headers={"Content-Type": "application/json"},
            timeout=self.timeout,
        )

    def start_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> LangfuseSpan:
        parent = self._current_span.get()
        trace_id = parent.trace_id if parent else uuid4().hex
        if trace_id not in self._recorded_trace_ids:
            self._recorded_trace_ids.add(trace_id)
            self._pending_events.append(
                {
                    "id": uuid4().hex,
                    "type": "trace-create",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "body": {
                        "id": trace_id,
                        "name": name,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                }
            )
        return LangfuseSpan(
            name=name,
            trace_id=trace_id,
            parent_observation_id=parent.span_id if parent else None,
            attributes=attributes,
        )

    @contextmanager
    def start_as_current_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[LangfuseSpan]:
        span = self.start_span(name=name, attributes=attributes)
        token = self._current_span.set(span)
        try:
            with span:
                yield span
        finally:
            self._current_span.reset(token)
            self._pending_events.append(span.to_ingestion_event())

    def flush(self) -> int:
        """Send buffered trace and span events to Langfuse."""

        if not self._pending_events:
            return 0

        batch = list(self._pending_events)
        response = self.client.post("/api/public/ingestion", json={"batch": batch})
        response.raise_for_status()
        self._pending_events.clear()
        return len(batch)

    def close(self) -> None:
        """Flush buffered events (best effort) and close HTTP client."""

        try:
            self.flush()
        except Exception:
            pass
        finally:
            self.client.close()
