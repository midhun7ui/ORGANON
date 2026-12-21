"""
ORGANON - Security Provider Registration

Registers built-in authentication, authorization, and resource ACL providers.
"""

from typing import Any

from core.registry import Registry
from core.security.base import AuthenticationProvider, AuthorizationProvider
from core.security.permissions import PermissionBasedAuthorization
from core.security.providers.api_key import APIKeyAuthenticationProvider
from core.security.providers.jwt import JWTAuthenticationProvider
from core.security.rbac import RoleBasedAuthorization
from core.security.resource_acl import (
    InMemoryResourceACLProvider,
    ResourceAuthorizationProvider,
    TenantScopedResourceACLProvider,
)


def register_security_providers(registry: Registry) -> None:
    """Register built-in security providers across authn, authz, and ACL categories."""

    registry.register(
        category="authentication",
        name="api_key",
        provider=APIKeyAuthenticationProvider,
    )
    registry.register(
        category="authentication",
        name="jwt",
        provider=JWTAuthenticationProvider,
    )
    registry.register(
        category="authorization",
        name="permissions",
        provider=PermissionBasedAuthorization,
    )
    registry.register(
        category="authorization",
        name="rbac",
        provider=RoleBasedAuthorization,
    )
    registry.register(
        category="resource_authorization",
        name="in_memory_acl",
        provider=InMemoryResourceACLProvider,
    )
    registry.register(
        category="resource_authorization",
        name="tenant_acl",
        provider=TenantScopedResourceACLProvider,
    )


def create_authentication_provider(
    registry: Registry,
    provider: str,
    config: dict[str, Any] | None = None,
) -> AuthenticationProvider:
    """Instantiate a registered authentication provider."""

    factory = registry.get("authentication", provider)
    return factory(**(config or {}))


def create_authorization_provider(
    registry: Registry,
    provider: str,
    config: dict[str, Any] | None = None,
) -> AuthorizationProvider:
    """Instantiate a registered authorization provider."""

    factory = registry.get("authorization", provider)
    return factory(**(config or {}))


def create_resource_authorization_provider(
    registry: Registry,
    provider: str,
    config: dict[str, Any] | None = None,
) -> ResourceAuthorizationProvider:
    """Instantiate a registered resource authorization provider."""

    factory = registry.get("resource_authorization", provider)
    return factory(**(config or {}))
