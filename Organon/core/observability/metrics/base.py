"""
ORGANON - Metrics Provider Interface

Defines the provider-independent metrics collection contract.
"""

from abc import ABC, abstractmethod


class MetricsProvider(ABC):
    """Abstract interface for ORGANON metrics providers."""

    @abstractmethod
    def increment(
        self,
        name: str,
        value: float = 1.0,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Increment a counter metric."""
        pass

    @abstractmethod
    def record_histogram(
        self,
        name: str,
        value: float,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record a distribution/latency sample."""
        pass

    @abstractmethod
    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Set a point-in-time gauge value."""
        pass

    def close(self) -> None:
        """Release metrics provider resources when required."""
        pass
