"""
ORGANON - Telemetry, Cost Tracking & Security Anomaly Detection

Provides token cost estimation and sliding-window security anomaly detection.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass

from core.exceptions import ConfigurationError
from core.generation.base import TokenUsage


@dataclass(frozen=True)
class ModelPricing:
    """Per-1K-token USD pricing for a language model."""

    prompt_per_1k_usd: float
    completion_per_1k_usd: float


class CostEstimator:
    """Estimates LLM generation costs from normalized TokenUsage."""

    DEFAULT_PRICING: dict[str, ModelPricing] = {
        "gpt-4o-mini": ModelPricing(0.00015, 0.00060),
        "gpt-4o": ModelPricing(0.00250, 0.01000),
        "claude-3-5-sonnet-latest": ModelPricing(0.00300, 0.01500),
        "claude-3-5-haiku-latest": ModelPricing(0.00080, 0.00400),
        "mistral-small-latest": ModelPricing(0.00020, 0.00060),
        "mistral-large-latest": ModelPricing(0.00200, 0.00600),
    }

    def __init__(
        self,
        custom_pricing: dict[str, ModelPricing] | None = None,
    ) -> None:
        self._pricing = dict(self.DEFAULT_PRICING)
        if custom_pricing:
            self._pricing.update(custom_pricing)

    def estimate_usd(self, model: str | None, usage: TokenUsage | None) -> float:
        """Compute estimated USD cost, returning 0.0 for unknown/local models."""

        if not model or usage is None:
            return 0.0

        pricing = self._pricing.get(model)
        if pricing is None:
            return 0.0

        prompt_cost = (usage.prompt_tokens / 1000.0) * pricing.prompt_per_1k_usd
        completion_cost = (
            usage.completion_tokens / 1000.0
        ) * pricing.completion_per_1k_usd
        return round(prompt_cost + completion_cost, 8)


@dataclass(frozen=True)
class SecurityAnomalyAlert:
    """Emitted when suspicious failure/injection activity crosses a threshold."""

    event_kind: str
    scope_key: str
    count_in_window: int
    threshold: int
    window_seconds: float


class SecurityAnomalyDetector:
    """Sliding-window detector for auth failures and prompt-injection bursts."""

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        threshold: int = 5,
    ) -> None:
        if isinstance(window_seconds, bool) or not isinstance(window_seconds, (int, float)) or window_seconds <= 0:
            raise ConfigurationError("window_seconds must be a positive number.")
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold <= 0:
            raise ConfigurationError("threshold must be a positive integer.")

        self.window_seconds = float(window_seconds)
        self.threshold = threshold
        self._lock = threading.Lock()
        self._events: dict[tuple[str, str], deque[float]] = {}

    def record(
        self,
        event_kind: str,
        *,
        scope_key: str = "global",
    ) -> SecurityAnomalyAlert | None:
        """Record a security signal and return an alert if threshold is reached."""

        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket_key = (event_kind, scope_key)

        with self._lock:
            timestamps = self._events.setdefault(bucket_key, deque())
            while timestamps and timestamps[0] < cutoff:
                timestamps.popleft()
            timestamps.append(now)
            count = len(timestamps)

        if count >= self.threshold:
            return SecurityAnomalyAlert(
                event_kind=event_kind,
                scope_key=scope_key,
                count_in_window=count,
                threshold=self.threshold,
                window_seconds=self.window_seconds,
            )
        return None
