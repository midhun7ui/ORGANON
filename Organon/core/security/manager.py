"""
ORGANON - Security Manager

Coordinates fail-closed authentication, RBAC/Resource-ACL authorization,
and structured security audit logging.
"""

from collections.abc import Sequence
from typing import Any

from core.engine.security_context import SecurityContext
from core.exceptions import AuthenticationError, AuthorizationError
from core.observability.logging.base import Logger
from core.security.audit import SecurityAuditEvent, SecurityAuditLogger
from core.security.base import (
    AuthenticationProvider,
    AuthorizationProvider,
    UserContext,
)
from core.security.resource_acl import (
    ResourceAuthorizationProvider,
    ResourceContext,
)


class SecurityManager:
    """Coordinates authentication and authorization in ORGANON."""

    def __init__(
        self,
        authentication: AuthenticationProvider,
        authorization: AuthorizationProvider,
        resource_authorization: ResourceAuthorizationProvider | None = None,
        audit_logger: SecurityAuditLogger | Logger | None = None,
    ) -> None:
        self.authentication = authentication
        self.authorization = authorization
        self.resource_authorization = resource_authorization

        if isinstance(audit_logger, SecurityAuditLogger):
            self.audit_logger: SecurityAuditLogger | None = audit_logger
        elif audit_logger is not None:
            self.audit_logger = SecurityAuditLogger(logger=audit_logger)
        else:
            self.audit_logger = None

    def _audit(
        self,
        *,
        event_type: str,
        decision: str,
        action: str | None = None,
        user_id: str | None = None,
        tenant_id: str | None = None,
        resource_type: str | None = None,
        resource_ids: Sequence[str] = (),
        reason: str | None = None,
    ) -> None:
        if self.audit_logger is None:
            return

        self.audit_logger.record(
            SecurityAuditEvent(
                event_type=event_type,
                decision=decision,
                action=action,
                user_id=user_id,
                tenant_id=tenant_id,
                resource_type=resource_type,
                resource_ids=tuple(resource_ids),
                reason=reason,
            )
        )

    async def _authenticate_user(self, credentials: dict[str, Any]) -> UserContext:
        """Authenticate requester fail-closed and audit failures."""

        try:
            user = await self.authentication.authenticate(credentials)
        except AuthenticationError as exc:
            self._audit(
                event_type="authentication",
                decision="deny",
                reason=str(exc),
            )
            raise
        except Exception as exc:
            self._audit(
                event_type="authentication",
                decision="error",
                reason=type(exc).__name__,
            )
            raise AuthenticationError("Authentication verification failed.") from exc

        if not isinstance(user, UserContext):
            self._audit(
                event_type="authentication",
                decision="error",
                reason="Invalid UserContext returned by provider",
            )
            raise AuthenticationError("Authentication provider returned invalid user context.")

        return user

    async def _check_global_authorization(
        self,
        user: UserContext,
        action: str,
    ) -> None:
        """Verify global RBAC/permission authorization fail-closed."""

        try:
            is_authorized = await self.authorization.authorize(user, action)
        except AuthorizationError as exc:
            self._audit(
                event_type="authorization",
                decision="deny",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                reason=str(exc),
            )
            raise
        except Exception as exc:
            self._audit(
                event_type="authorization",
                decision="error",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                reason=type(exc).__name__,
            )
            raise AuthorizationError(
                f"Authorization verification failed for action '{action}'."
            ) from exc

        if is_authorized is not True:
            self._audit(
                event_type="authorization",
                decision="deny",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                reason="Global permission denied",
            )
            raise AuthorizationError(
                f"User '{user.user_id}' is not allowed to perform '{action}'."
            )

    async def _check_resource_acl(
        self,
        user: UserContext,
        resource: ResourceContext,
        action: str,
    ) -> bool:
        """Evaluate resource-level ACL fail-closed."""

        assert self.resource_authorization is not None
        try:
            has_access = await self.resource_authorization.authorize(
                user,
                resource,
                action,
            )
        except AuthorizationError as exc:
            self._audit(
                event_type="resource_authorization",
                decision="deny",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                resource_type=resource.resource_type,
                resource_ids=(resource.resource_id,),
                reason=str(exc),
            )
            raise
        except Exception as exc:
            self._audit(
                event_type="resource_authorization",
                decision="error",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                resource_type=resource.resource_type,
                resource_ids=(resource.resource_id,),
                reason=type(exc).__name__,
            )
            raise AuthorizationError(
                f"Resource authorization failed for '{resource.resource_id}'."
            ) from exc

        return has_access is True

    async def authorize(
        self,
        credentials: dict[str, Any],
        action: str,
    ) -> SecurityContext:
        """Authenticate a user and check global authorization."""

        user = await self._authenticate_user(credentials)
        await self._check_global_authorization(user, action)

        self._audit(
            event_type="authorization",
            decision="allow",
            action=action,
            user_id=user.user_id,
            tenant_id=user.tenant_id,
        )
        return SecurityContext.from_user(user)

    async def authorize_resource(
        self,
        credentials: dict[str, Any],
        action: str,
        resource: ResourceContext,
    ) -> SecurityContext:
        """Authenticate and authorize access to a single resource."""

        if self.resource_authorization is None:
            raise AuthorizationError(
                "Resource-level authorization is not configured."
            )

        user = await self._authenticate_user(credentials)
        await self._check_global_authorization(user, action)

        if resource.tenant_id != user.tenant_id:
            self._audit(
                event_type="resource_authorization",
                decision="deny",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                resource_type=resource.resource_type,
                resource_ids=(resource.resource_id,),
                reason="Cross-tenant access denied",
            )
            raise AuthorizationError(
                "Access to resources belonging to another tenant is denied."
            )

        has_resource_access = await self._check_resource_acl(user, resource, action)

        if not has_resource_access:
            self._audit(
                event_type="resource_authorization",
                decision="deny",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                resource_type=resource.resource_type,
                resource_ids=(resource.resource_id,),
                reason="Resource ACL denied",
            )
            raise AuthorizationError(
                f"User '{user.user_id}' is not allowed to perform "
                f"'{action}' on resource '{resource.resource_id}'."
            )

        self._audit(
            event_type="resource_authorization",
            decision="allow",
            action=action,
            user_id=user.user_id,
            tenant_id=user.tenant_id,
            resource_type=resource.resource_type,
            resource_ids=(resource.resource_id,),
        )
        return SecurityContext.from_user(user)

    async def authorize_resources(
        self,
        credentials: dict[str, Any],
        action: str,
        resource_ids: list[str],
        resource_type: str,
    ) -> SecurityContext:
        """Authenticate once and authorize access to multiple resources."""

        if self.resource_authorization is None:
            raise AuthorizationError(
                "Resource-level authorization is not configured."
            )

        if not isinstance(resource_ids, list) or not resource_ids:
            raise AuthorizationError(
                "At least one resource ID must be provided."
            )

        if not all(
            isinstance(resource_id, str) and resource_id.strip()
            for resource_id in resource_ids
        ):
            raise AuthorizationError(
                "Every resource ID must be a non-empty string."
            )

        if len(resource_ids) != len(set(resource_ids)):
            raise AuthorizationError(
                "Duplicate resource IDs are not allowed."
            )

        if not isinstance(resource_type, str) or not resource_type.strip():
            raise AuthorizationError(
                "Resource type must be a non-empty string."
            )

        user = await self._authenticate_user(credentials)
        await self._check_global_authorization(user, action)

        for resource_id in resource_ids:
            resource = ResourceContext(
                resource_id=resource_id,
                resource_type=resource_type,
                tenant_id=user.tenant_id,
            )
            has_resource_access = await self._check_resource_acl(user, resource, action)

            if not has_resource_access:
                self._audit(
                    event_type="resource_authorization",
                    decision="deny",
                    action=action,
                    user_id=user.user_id,
                    tenant_id=user.tenant_id,
                    resource_type=resource_type,
                    resource_ids=(resource_id,),
                    reason="Resource ACL denied",
                )
                raise AuthorizationError(
                    f"User '{user.user_id}' is not allowed to perform "
                    f"'{action}' on resource '{resource_id}'."
                )

        self._audit(
            event_type="resource_authorization",
            decision="allow",
            action=action,
            user_id=user.user_id,
            tenant_id=user.tenant_id,
            resource_type=resource_type,
            resource_ids=resource_ids,
        )
        return SecurityContext.from_user(user)

    async def filter_authorized_resources(
        self,
        security_context: SecurityContext,
        action: str,
        resource_ids: Sequence[str],
        resource_type: str = "document",
    ) -> set[str]:
        """Filter resource IDs to those the authenticated user may access.

        Fails closed when resource-level authorization is missing, inputs are
        invalid, or the underlying authorization provider raises an error.
        """

        if self.resource_authorization is None:
            raise AuthorizationError(
                "Resource-level authorization is not configured."
            )

        if not isinstance(security_context, SecurityContext):
            raise AuthorizationError("A valid SecurityContext is required.")

        if not isinstance(action, str) or not action.strip():
            raise AuthorizationError("Action must be a non-empty string.")

        if not isinstance(resource_type, str) or not resource_type.strip():
            raise AuthorizationError("Resource type must be a non-empty string.")

        user = UserContext(
            user_id=security_context.user_id,
            tenant_id=security_context.tenant_id,
            permissions=set(security_context.permissions),
            roles=set(security_context.roles),
        )

        await self._check_global_authorization(user, action)

        authorized_ids: set[str] = set()
        denied_ids: list[str] = []
        seen_ids: set[str] = set()

        for resource_id in resource_ids:
            if not isinstance(resource_id, str) or not resource_id.strip():
                raise AuthorizationError(
                    "Every resource ID must be a non-empty string."
                )

            if resource_id in seen_ids:
                continue
            seen_ids.add(resource_id)

            resource = ResourceContext(
                resource_id=resource_id,
                resource_type=resource_type,
                tenant_id=security_context.tenant_id,
            )

            if await self._check_resource_acl(user, resource, action):
                authorized_ids.add(resource_id)
            else:
                denied_ids.append(resource_id)

        if authorized_ids:
            self._audit(
                event_type="resource_filter",
                decision="allow",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                resource_type=resource_type,
                resource_ids=sorted(authorized_ids),
            )
        if denied_ids:
            self._audit(
                event_type="resource_filter",
                decision="deny",
                action=action,
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                resource_type=resource_type,
                resource_ids=sorted(denied_ids),
                reason="Filtered unauthorized resources",
            )

        return authorized_ids
