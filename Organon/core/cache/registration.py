"""
ORGANON - Cache Provider Registration

Registers built-in cache providers with the ORGANON registry.
"""

from typing import Any

from core.cache.base import CacheProvider
from core.cache.providers.in_memory import InMemoryCacheProvider
from core.cache.providers.redis import RedisCacheProvider
from core.registry import Registry


def register_cache_providers(registry: Registry) -> None:
    """Register built-in cache providers."""

    registry.register(
        category="cache",
        name="in_memory",
        provider=InMemoryCacheProvider,
    )
    registry.register(
        category="cache",
        name="redis",
        provider=RedisCacheProvider,
    )


def create_cache_provider(
    registry: Registry,
    provider: str,
    config: dict[str, Any] | None = None,
) -> CacheProvider:
    """Instantiate a registered cache provider."""

    factory = registry.get("cache", provider)
    return factory(**(config or {}))
