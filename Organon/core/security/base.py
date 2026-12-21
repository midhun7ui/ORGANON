# It should define the contract that all security implementations must follow,
# without deciding how authentication or authorization actually works.


# ORGANON - Security Base


from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class UserContext:
    """Represents the identity and security context of an authenticated user."""

    user_id: str
    tenant_id: str
    permissions: set[str] = field(default_factory=set)
    roles: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not isinstance(self.user_id, str) or not self.user_id.strip():
            raise ValueError("user_id must be a non-empty string.")
        if not isinstance(self.tenant_id, str) or not self.tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string.")
        if not isinstance(self.permissions, (set, frozenset)):
            raise ValueError("permissions must be a set or frozenset.")
        if not all(isinstance(p, str) and p.strip() for p in self.permissions):
            raise ValueError("Every permission must be a non-empty string.")
        if not isinstance(self.roles, (set, frozenset)):
            raise ValueError("roles must be a set or frozenset.")
        if not all(isinstance(r, str) and r.strip() for r in self.roles):
            raise ValueError("Every role must be a non-empty string.")


class AuthenticationProvider(ABC):
    """Base interface for all ORGANON authentication providers."""

    @abstractmethod
    async def authenticate(self, credentials: dict[str, Any]) -> UserContext:
        """Authenticate a requester and return their security context."""


class AuthorizationProvider(ABC):
    """Base interface for all ORGANON authorization providers."""

    @abstractmethod
    async def authorize(
        self,
        user: UserContext,
        action: str,
    ) -> bool:
        """Check whether a user is allowed to perform an action."""