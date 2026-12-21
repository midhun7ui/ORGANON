"""
ORGANON - Metrics Provider Registration

Registers built-in metrics providers.
"""

from core.observability.metrics.providers.standard import StandardMetricsProvider
from core.registry import Registry


def register_metrics_providers(registry: Registry) -> None:
    """Register built-in metrics providers."""

    registry.register(
        category="metrics",
        name="standard",
        provider=StandardMetricsProvider,
    )
