"""
ORGANON - Standard Metrics Provider

Thread-safe, dependency-free in-memory metrics implementation.
"""

import threading
from typing import Any

from core.observability.metrics.base import MetricsProvider


class StandardMetricsProvider(MetricsProvider):
    """In-memory counters, gauges, and histogram summaries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = {}

    @staticmethod
    def _normalize_key(
        name: str,
        tags: dict[str, str] | None,
    ) -> tuple[str, tuple[tuple[str, str], ...]]:
        normalized_tags = tuple(sorted((str(k), str(v)) for k, v in (tags or {}).items()))
        return (name, normalized_tags)

    def increment(
        self,
        name: str,
        value: float = 1.0,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        key = self._normalize_key(name, tags)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + float(value)

    def record_histogram(
        self,
        name: str,
        value: float,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        key = self._normalize_key(name, tags)
        with self._lock:
            self._histograms.setdefault(key, []).append(float(value))

    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        key = self._normalize_key(name, tags)
        with self._lock:
            self._gauges[key] = float(value)

    def snapshot(self) -> dict[str, Any]:
        """Return a structured snapshot of all recorded metrics."""

        with self._lock:
            counters = {
                f"{name}{dict(tags) if tags else ''}": val
                for (name, tags), val in self._counters.items()
            }
            gauges = {
                f"{name}{dict(tags) if tags else ''}": val
                for (name, tags), val in self._gauges.items()
            }
            histograms = {}
            for (name, tags), values in self._histograms.items():
                label = f"{name}{dict(tags) if tags else ''}"
                histograms[label] = {
                    "count": len(values),
                    "sum": sum(values),
                    "min": min(values),
                    "max": max(values),
                    "avg": sum(values) / len(values),
                }
            return {
                "counters": counters,
                "gauges": gauges,
                "histograms": histograms,
            }

    def close(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
