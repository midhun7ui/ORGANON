"""
ORGANON - Tracing Provider Registration

Registers built-in tracing providers.
"""

from core.observability.tracing.providers.arize_phoenix import ArizePhoenixTracer
from core.observability.tracing.providers.langfuse import LangfuseTracer
from core.observability.tracing.providers.opentelemetry import OpenTelemetryTracer
from core.observability.tracing.providers.standard import StandardTracer
from core.registry import Registry


def register_tracing_providers(registry: Registry) -> None:
    """Register built-in and optional tracing providers."""

    registry.register(
        category="tracing",
        name="standard",
        provider=StandardTracer,
    )
    registry.register(
        category="tracing",
        name="opentelemetry",
        provider=OpenTelemetryTracer,
    )
    registry.register(
        category="tracing",
        name="langfuse",
        provider=LangfuseTracer,
    )
    registry.register(
        category="tracing",
        name="arize_phoenix",
        provider=ArizePhoenixTracer,
    )
    registry.register(
        category="tracing",
        name="phoenix",
        provider=ArizePhoenixTracer,
    )