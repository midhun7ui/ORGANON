"""
ORGANON - In-Memory Cache Provider

Zero-dependency async tenant-isolated cache with TTL support.
"""

import asyncio
import time
from typing import Any

from core.cache.base import CacheProvider
from core.exceptions import ConfigurationError, ValidationError


class InMemoryCacheProvider(CacheProvider):
    """In-memory TTL cache scoped strictly by tenant_id."""

    def __init__(
        self,
        default_ttl_seconds: int | None = 300,
        max_entries_per_tenant: int = 1000,
    ) -> None:
        if default_ttl_seconds is not None and (
            isinstance(default_ttl_seconds, bool)
            or not isinstance(default_ttl_seconds, int)
            or default_ttl_seconds <= 0
        ):
            raise ConfigurationError("default_ttl_seconds must be a positive integer or None.")
        if (
            isinstance(max_entries_per_tenant, bool)
            or not isinstance(max_entries_per_tenant, int)
            or max_entries_per_tenant <= 0
        ):
            raise ConfigurationError("max_entries_per_tenant must be a positive integer.")

        self.default_ttl_seconds = default_ttl_seconds
        self.max_entries_per_tenant = max_entries_per_tenant
        self._lock = asyncio.Lock()
        self._store: dict[str, dict[str, tuple[Any, float | None]]] = {}

    @staticmethod
    def _validate_inputs(key: str, tenant_id: str) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")
        if not isinstance(key, str) or not key.strip():
            raise ValidationError("Cache key must be a non-empty string.")

    async def get(
        self,
        key: str,
        *,
        tenant_id: str,
    ) -> Any | None:
        self._validate_inputs(key, tenant_id)

        async with self._lock:
            tenant_cache = self._store.get(tenant_id)
            if not tenant_cache or key not in tenant_cache:
                return None

            value, expires_at = tenant_cache[key]
            if expires_at is not None and time.monotonic() >= expires_at:
                del tenant_cache[key]
                return None

            return value

    async def set(
        self,
        key: str,
        value: Any,
        *,
        tenant_id: str,
        ttl_seconds: int | None = None,
    ) -> None:
        self._validate_inputs(key, tenant_id)
        if ttl_seconds is not None and (
            isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0
        ):
            raise ValidationError("ttl_seconds must be a positive integer or None.")

        effective_ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds
        expires_at = (
            time.monotonic() + effective_ttl if effective_ttl is not None else None
        )

        async with self._lock:
            tenant_cache = self._store.setdefault(tenant_id, {})
            if key not in tenant_cache and len(tenant_cache) >= self.max_entries_per_tenant:
                oldest_key = next(iter(tenant_cache))
                del tenant_cache[oldest_key]
            tenant_cache[key] = (value, expires_at)

    async def delete(
        self,
        key: str,
        *,
        tenant_id: str,
    ) -> None:
        self._validate_inputs(key, tenant_id)

        async with self._lock:
            tenant_cache = self._store.get(tenant_id)
            if tenant_cache:
                tenant_cache.pop(key, None)

    async def clear_tenant(self, tenant_id: str) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValidationError("tenant_id must be a non-empty string.")

        async with self._lock:
            self._store.pop(tenant_id, None)
