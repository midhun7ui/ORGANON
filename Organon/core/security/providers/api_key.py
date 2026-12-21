"""
ORGANON - API Key Authentication Provider

Authenticates requests using SHA-256 hashed API keys and constant-time comparison.
"""

import hashlib
import hmac
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from core.exceptions import AuthenticationError, ConfigurationError
from core.security.base import AuthenticationProvider, UserContext


class APIKeyAuthenticationProvider(AuthenticationProvider):
    """Authenticate API keys mapped to validated UserContext identities."""

    def __init__(
        self,
        keys: Mapping[str, UserContext | dict[str, Any]],
    ) -> None:
        if not isinstance(keys, Mapping) or not keys:
            raise ConfigurationError("API keys mapping must be a non-empty mapping.")

        hashed_entries: dict[str, UserContext] = {}

        for raw_key, identity in keys.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ConfigurationError("API keys must be non-empty strings.")

            user = self._normalize_user_context(identity)
            digest = self._hash_key(raw_key)
            if digest in hashed_entries:
                raise ConfigurationError("Duplicate API key entry detected.")
            hashed_entries[digest] = user

        self._keys = MappingProxyType(hashed_entries)

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    @staticmethod
    def _normalize_user_context(identity: UserContext | dict[str, Any]) -> UserContext:
        if isinstance(identity, UserContext):
            return UserContext(
                user_id=identity.user_id,
                tenant_id=identity.tenant_id,
                permissions=set(identity.permissions),
                roles=set(identity.roles),
            )

        if isinstance(identity, dict):
            try:
                return UserContext(
                    user_id=identity["user_id"],
                    tenant_id=identity["tenant_id"],
                    permissions=set(identity.get("permissions", ())),
                    roles=set(identity.get("roles", ())),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigurationError(f"Invalid user identity mapping: {exc}") from exc

        raise ConfigurationError("API key identity must be a UserContext or dictionary.")

    @staticmethod
    def _extract_key(credentials: dict[str, Any]) -> str:
        if not isinstance(credentials, dict):
            raise AuthenticationError("Credentials must be a dictionary.")

        for field in ("api_key", "token"):
            value = credentials.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()

        auth_header = credentials.get("authorization")
        if isinstance(auth_header, str) and auth_header.strip():
            parts = auth_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()

        raise AuthenticationError("Missing API key credentials.")

    async def authenticate(self, credentials: dict[str, Any]) -> UserContext:
        """Authenticate an API key and return a fresh UserContext copy."""

        raw_key = self._extract_key(credentials)
        candidate_digest = self._hash_key(raw_key)

        matched_user: UserContext | None = None
        for stored_digest, user in self._keys.items():
            if hmac.compare_digest(candidate_digest, stored_digest):
                matched_user = user

        if matched_user is None:
            raise AuthenticationError("Invalid API key.")

        return UserContext(
            user_id=matched_user.user_id,
            tenant_id=matched_user.tenant_id,
            permissions=set(matched_user.permissions),
            roles=set(matched_user.roles),
        )
