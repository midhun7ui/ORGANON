"""
ORGANON - Cache Provider Interface

Defines the tenant-isolated contract for all ORGANON cache providers.
"""

from abc import ABC, abstractmethod
from typing import Any


class CacheProvider(ABC):
    """Abstract interface for tenant-scoped caching providers."""

    async def connect(self) -> None:
        """Initialize cache connection or resources."""
        pass

    async def close(self) -> None:
        """Release cache connection or resources."""
        pass

    @abstractmethod
    async def get(
        self,
        key: str,
        *,
        tenant_id: str,
    ) -> Any | None:
        """Retrieve a cached value for a tenant, or None if missing/expired."""
        pass

    @abstractmethod
    async def set(
        self,
        key: str,
        value: Any,
        *,
        tenant_id: str,
        ttl_seconds: int | None = None,
    ) -> None:
        """Store a cached value scoped to a tenant."""
        pass

    @abstractmethod
    async def delete(
        self,
        key: str,
        *,
        tenant_id: str,
    ) -> None:
        """Delete a cached entry for a tenant."""
        pass

    @abstractmethod
    async def clear_tenant(self, tenant_id: str) -> None:
        """Invalidate all cached entries belonging to a tenant."""
        pass
