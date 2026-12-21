"""
ORGANON - Redis Cache Provider

Tenant-isolated Redis cache backed by optional 'redis.asyncio'.
"""

import importlib
import json
from typing import Any

from core.cache.base import CacheProvider
from core.exceptions import ConfigurationError, ProviderError, ValidationError


class RedisCacheProvider(CacheProvider):
    """Redis implementation of ORGANON's CacheProvider interface."""

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        default_ttl_seconds: int | None = 300,
        key_prefix: str = "organon:cache",
    ) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ConfigurationError("Redis url must be a non-empty string.")
        if default_ttl_seconds is not None and (
            isinstance(default_ttl_seconds, bool)
            or not isinstance(default_ttl_seconds, int)
            or default_ttl_seconds <= 0
        ):
            raise ConfigurationError("default_ttl_seconds must be a positive integer or None.")
        if not isinstance(key_prefix, str) or not key_prefix.strip():
            raise ConfigurationError("key_prefix must be a non-empty string.")

        self.url = url.strip()
        self.default_ttl_seconds = default_ttl_seconds
        self.key_prefix = key_prefix.strip(":")
        self.client: Any | None = None

    @staticmethod
    def _import_redis_asyncio() -> Any:
        try:
            return importlib.import_module("redis.asyncio")
        except ImportError as exc:
            raise ConfigurationError(
                "Optional dependency 'redis' is required for RedisCacheProvider."
            ) from exc

    def _make_key(self, tenant_id: str, key: str) -> str:
        return f"{self.key_prefix}:{len(tenant_id)}:{tenant_id}:{key}"

    def _tenant_pattern(self, tenant_id: str) -> str:
        return f"{self.key_prefix}:{len(tenant_id)}:{tenant_id}:*"

    @staticmethod
    def _validate_inputs(key: str, tenant_id: str) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")
        if not isinstance(key, str) or not key.strip():
            raise ValidationError("Cache key must be a non-empty string.")

    async def connect(self) -> None:
        """Connect to Redis."""

        if self.client is not None:
            return
        redis_async = self._import_redis_asyncio()
        self.client = redis_async.from_url(self.url, decode_responses=True)

    async def close(self) -> None:
        """Close the Redis client."""

        if self.client is None:
            return
        await self.client.aclose()
        self.client = None

    async def get(
        self,
        key: str,
        *,
        tenant_id: str,
    ) -> Any | None:
        if self.client is None:
            raise ProviderError("RedisCacheProvider is not connected.")
        self._validate_inputs(key, tenant_id)

        raw = await self.client.get(self._make_key(tenant_id, key))
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise ProviderError("Cached Redis payload is not valid JSON.") from exc

    async def set(
        self,
        key: str,
        value: Any,
        *,
        tenant_id: str,
        ttl_seconds: int | None = None,
    ) -> None:
        if self.client is None:
            raise ProviderError("RedisCacheProvider is not connected.")
        self._validate_inputs(key, tenant_id)
        if ttl_seconds is not None and (
            isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0
        ):
            raise ValidationError("ttl_seconds must be a positive integer or None.")

        effective_ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds
        serialized = json.dumps(value)
        redis_key = self._make_key(tenant_id, key)

        if effective_ttl is not None:
            await self.client.set(redis_key, serialized, ex=effective_ttl)
        else:
            await self.client.set(redis_key, serialized)

    async def delete(
        self,
        key: str,
        *,
        tenant_id: str,
    ) -> None:
        if self.client is None:
            raise ProviderError("RedisCacheProvider is not connected.")
        self._validate_inputs(key, tenant_id)
        await self.client.delete(self._make_key(tenant_id, key))

    async def clear_tenant(self, tenant_id: str) -> None:
        if self.client is None:
            raise ProviderError("RedisCacheProvider is not connected.")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")

        keys = [key async for key in self.client.scan_iter(match=self._tenant_pattern(tenant_id))]
        if keys:
            await self.client.delete(*keys)
