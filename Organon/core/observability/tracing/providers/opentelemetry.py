"""
ORGANON - OpenTelemetry Tracing Provider

Implements ORGANON's Tracer and Span interfaces on top of OpenTelemetry.
"""

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from core.exceptions import ConfigurationError
from core.observability.tracing.base import Span, Tracer


class OpenTelemetrySpan(Span):
    """Wraps an OpenTelemetry Span behind ORGANON's Span contract."""

    def __init__(self, otel_span: Any, status_code_cls: Any) -> None:
        self._span = otel_span
        self._status_code = status_code_cls
        self._ended = False

    def set_attribute(self, key: str, value: Any) -> None:
        if isinstance(value, (str, bool, int, float)):
            self._span.set_attribute(key, value)
        elif isinstance(value, (list, tuple)):
            self._span.set_attribute(key, [str(v) for v in value])
        else:
            self._span.set_attribute(key, str(value))

    def record_exception(self, exception: Exception) -> None:
        self._span.set_attribute("exception.type", type(exception).__name__)

    def set_status(self, status: str) -> None:
        lower = status.lower()
        if lower == "error":
            self._span.set_status(self._status_code.ERROR)
        elif lower == "ok":
            self._span.set_status(self._status_code.OK)

    def end(self) -> None:
        if self._ended:
            return
        self._ended = True
        self._span.end()


class OpenTelemetryTracer(Tracer):
    """OpenTelemetry-backed Tracer implementation for ORGANON."""

    def __init__(
        self,
        service_name: str = "organon",
        tracer_provider: Any | None = None,
        span_exporter: Any | None = None,
    ) -> None:
        if not isinstance(service_name, str) or not service_name.strip():
            raise ConfigurationError("OpenTelemetry service_name must be a non-empty string.")

        self.service_name = service_name.strip()
        otel_trace, sdk_trace, sdk_export, resource_mod, status_mod = self._import_otel()
        self._otel_trace = otel_trace
        self._status_code = status_mod.StatusCode
        self._owns_provider = tracer_provider is None

        if tracer_provider is not None:
            self._provider = tracer_provider
        else:
            resource = resource_mod.Resource.create({"service.name": self.service_name})
            self._provider = sdk_trace.TracerProvider(resource=resource)
            if span_exporter is not None:
                self._provider.add_span_processor(
                    sdk_export.SimpleSpanProcessor(span_exporter)
                )

        self._tracer = self._provider.get_tracer("organon", "1.0.0")

    @staticmethod
    def _import_otel() -> tuple[Any, Any, Any, Any, Any]:
        try:
            otel_trace = importlib.import_module("opentelemetry.trace")
            sdk_trace = importlib.import_module("opentelemetry.sdk.trace")
            sdk_export = importlib.import_module("opentelemetry.sdk.trace.export")
            resource_mod = importlib.import_module("opentelemetry.sdk.resources")
            status_mod = importlib.import_module("opentelemetry.trace.status")
            return otel_trace, sdk_trace, sdk_export, resource_mod, status_mod
        except ImportError as exc:
            raise ConfigurationError(
                "opentelemetry-api and opentelemetry-sdk are required for OpenTelemetryTracer."
            ) from exc

    @staticmethod
    def _sanitize_attributes(attributes: dict[str, Any] | None) -> dict[str, Any]:
        if not attributes:
            return {}
        clean: dict[str, Any] = {}
        for k, v in attributes.items():
            if isinstance(v, (str, bool, int, float)):
                clean[k] = v
            elif isinstance(v, (list, tuple)):
                clean[k] = [str(item) for item in v]
            else:
                clean[k] = str(v)
        return clean

    def start_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> OpenTelemetrySpan:
        otel_span = self._tracer.start_span(
            name=name,
            attributes=self._sanitize_attributes(attributes),
        )
        return OpenTelemetrySpan(otel_span, self._status_code)

    @contextmanager
    def start_as_current_span(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[OpenTelemetrySpan]:
        otel_span = self._tracer.start_span(
            name=name,
            attributes=self._sanitize_attributes(attributes),
        )
        wrapped = OpenTelemetrySpan(otel_span, self._status_code)
        with self._otel_trace.use_span(otel_span, end_on_exit=False):
            with wrapped:
                yield wrapped

    def close(self) -> None:
        """Flush and shut down an owned OpenTelemetry TracerProvider."""

        if self._owns_provider and hasattr(self._provider, "shutdown"):
            self._provider.shutdown()
