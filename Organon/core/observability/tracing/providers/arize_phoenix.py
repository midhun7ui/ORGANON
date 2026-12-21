"""
ORGANON - Arize Phoenix Tracing Integration (Optional)

Exports OpenInference-compatible OTLP/HTTP trace spans to Arize Phoenix.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import time_ns
from typing import Any
from uuid import uuid4

import httpx

from core.exceptions import ConfigurationError
from core.observability.tracing.base import Span, Tracer


class ArizePhoenixSpan(Span):
    """Represents an OpenInference-annotated span exported to Arize Phoenix."""

    _SPAN_KIND_MAP = {
        "rag_query": "CHAIN",
        "rag_stream_query": "CHAIN",
        "document_retrieval": "RETRIEVER",
        "document_ingestion": "CHAIN",
        "pipeline_ingestion": "CHAIN",
        "batch_pipeline_ingestion": "CHAIN",
    }

    def __init__(
        self,
        name: str,
        *,
        trace_id: str,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.trace_id = trace_id
        self.span_id = uuid4().hex[:16]
        self.parent_span_id = parent_span_id
        self.attributes = dict(attributes) if attributes else {}
        self.attributes.setdefault(
            "openinference.span.kind",
            self._SPAN_KIND_MAP.get(name, "CHAIN"),
        )
        self.status = "OK"
        self.exception_type: str | None = None
        self.start_time_ns = time_ns()
        self.end_time_ns: int | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def record_exception(self, exception: Exception) -> None:
        self.exception_type = type(exception).__name__

    def set_status(self, status: str) -> None:
        self.status = "ERROR" if status.lower() == "error" else "OK"

    def end(self) -> None:
        if self.end_time_ns is not None:
            return
        self.end_time_ns = time_ns()

    def to_otlp_span(self) -> dict[str, Any]:
        attrs = [
            {"key": str(k), "value": {"stringValue": str(v)}}
            for k, v in self.attributes.items()
        ]
        if self.exception_type is not None:
            attrs.append(
                {"key": "exception.type", "value": {"stringValue": self.exception_type}}
            )

        span_dict: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "startTimeUnixNano": str(self.start_time_ns),
            "endTimeUnixNano": str(self.end_time_ns or time_ns()),
            "attributes": attrs,
            "status": {"code": 2 if self.status == "ERROR" else 1},
        }
        if self.parent_span_id is not None:
            span_dict["parentSpanId"] = self.parent_span_id
        return span_dict


class ArizePhoenixTracer(Tracer):
    """Optional Arize Phoenix tracer exporting OTLP/HTTP JSON spans."""

    def __init__(
        self,
        endpoint: str = "http://localhost:6006",
        project_name: str = "organon",
        api_key: str | None = None,
        timeout: float = 5.0,
    ) -> None:
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ConfigurationError("Arize Phoenix endpoint must be a non-empty string.")
        if not isinstance(project_name, str) or not project_name.strip():
            raise ConfigurationError("Arize Phoenix project_name must be a non-empty string.")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigurationError("Arize Phoenix api_key must be a non-empty string or None.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("Arize Phoenix timeout must be a positive number.")

        self.endpoint = endpoint.rstrip("/")
        self.project_name = project_name.strip()
        self.api_key = api_key
        self.timeout = float(timeout)
        self._current_span: ContextVar[ArizePhoenixSpan | None] = ContextVar(
            "organon_phoenix_span",
            default=None,
        )
        self._pending_spans: list[dict[str, Any]] = []

        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self.client = httpx.Client(
            base_url=self.endpoint,
            headers=headers,
            timeout=self.timeout,
        )

    def start_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> ArizePhoenixSpan:
        parent = self._current_span.get()
        trace_id = parent.trace_id if parent else uuid4().hex
        return ArizePhoenixSpan(
            name=name,
            trace_id=trace_id,
            parent_span_id=parent.span_id if parent else None,
            attributes=attributes,
        )

    @contextmanager
    def start_as_current_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[ArizePhoenixSpan]:
        span = self.start_span(name=name, attributes=attributes)
        token = self._current_span.set(span)
        try:
            with span:
                yield span
        finally:
            self._current_span.reset(token)
            self._pending_spans.append(span.to_otlp_span())

    def flush(self) -> int:
        """Export buffered spans to Arize Phoenix's OTLP/HTTP trace collector."""

        if not self._pending_spans:
            return 0

        spans = list(self._pending_spans)
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "openinference.project.name",
                                "value": {"stringValue": self.project_name},
                            },
                            {
                                "key": "service.name",
                                "value": {"stringValue": "organon"},
                            },
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "organon"},
                            "spans": spans,
                        }
                    ],
                }
            ]
        }
        response = self.client.post("/v1/traces", json=payload)
        response.raise_for_status()
        self._pending_spans.clear()
        return len(spans)

    def close(self) -> None:
        """Flush buffered spans (best effort) and close HTTP client."""

        try:
            self.flush()
        except Exception:
            pass
        finally:
            self.client.close()
