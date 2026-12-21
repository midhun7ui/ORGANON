"""
ORGANON - JWT Authentication Provider

Zero-dependency HS256 JWT verifier with strict algorithm, signature,
issuer, audience, and expiration checks.
"""

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Sequence
from typing import Any

from core.exceptions import AuthenticationError, ConfigurationError
from core.security.base import AuthenticationProvider, UserContext


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(segment + padding)
    except Exception as exc:
        raise AuthenticationError("Malformed base64url segment in JWT.") from exc


def sign_hs256_jwt(payload: dict[str, Any], secret_key: str) -> str:
    """Create an HS256-signed JWT string for token issuance and testing."""

    if not isinstance(secret_key, str) or not secret_key.strip():
        raise ConfigurationError("secret_key must be a non-empty string.")

    header_b64 = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


class JWTAuthenticationProvider(AuthenticationProvider):
    """Authenticate requests bearing HS256 JSON Web Tokens."""

    _SUPPORTED_ALGORITHMS = frozenset({"HS256"})

    def __init__(
        self,
        secret_key: str,
        *,
        algorithms: Sequence[str] = ("HS256",),
        issuer: str | None = None,
        audience: str | None = None,
        leeway_seconds: int = 0,
        require_exp: bool = True,
    ) -> None:
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise ConfigurationError("JWT secret_key must be a non-empty string.")
        if not algorithms or not all(
            isinstance(alg, str) and alg in self._SUPPORTED_ALGORITHMS
            for alg in algorithms
        ):
            raise ConfigurationError(
                f"Unsupported JWT algorithms; allowed: {sorted(self._SUPPORTED_ALGORITHMS)}"
            )
        if issuer is not None and (not isinstance(issuer, str) or not issuer.strip()):
            raise ConfigurationError("JWT issuer must be a non-empty string or None.")
        if audience is not None and (not isinstance(audience, str) or not audience.strip()):
            raise ConfigurationError("JWT audience must be a non-empty string or None.")
        if isinstance(leeway_seconds, bool) or not isinstance(leeway_seconds, int) or leeway_seconds < 0:
            raise ConfigurationError("JWT leeway_seconds must be a non-negative integer.")
        if not isinstance(require_exp, bool):
            raise ConfigurationError("JWT require_exp must be a boolean.")

        self.secret_key = secret_key
        self.algorithms = tuple(algorithms)
        self.issuer = issuer
        self.audience = audience
        self.leeway_seconds = leeway_seconds
        self.require_exp = require_exp

    @staticmethod
    def _extract_token(credentials: dict[str, Any]) -> str:
        if not isinstance(credentials, dict):
            raise AuthenticationError("Credentials must be a dictionary.")

        token = credentials.get("token")
        if isinstance(token, str) and token.strip():
            return token.strip()

        auth_header = credentials.get("authorization")
        if isinstance(auth_header, str) and auth_header.strip():
            parts = auth_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()

        raise AuthenticationError("Missing JWT credentials.")

    @staticmethod
    def _parse_claims(payload: dict[str, Any]) -> UserContext:
        user_id = payload.get("sub") or payload.get("user_id")
        tenant_id = payload.get("tenant_id")
        roles = payload.get("roles", ())
        permissions = payload.get("permissions", ())

        if not isinstance(roles, (list, set, tuple, frozenset)):
            raise AuthenticationError("Invalid roles claim in JWT.")
        if not isinstance(permissions, (list, set, tuple, frozenset)):
            raise AuthenticationError("Invalid permissions claim in JWT.")

        try:
            return UserContext(
                user_id=user_id,
                tenant_id=tenant_id,
                roles=set(roles),
                permissions=set(permissions),
            )
        except ValueError as exc:
            raise AuthenticationError(f"Invalid identity claims in JWT: {exc}") from exc

    async def authenticate(self, credentials: dict[str, Any]) -> UserContext:
        """Verify JWT signature and claims and return a validated UserContext."""

        token = self._extract_token(credentials)
        parts = token.split(".")
        if len(parts) != 3 or not all(parts):
            raise AuthenticationError("Malformed JWT structure.")

        header_b64, payload_b64, signature_b64 = parts

        try:
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except AuthenticationError:
            raise
        except Exception as exc:
            raise AuthenticationError("Invalid JSON in JWT.") from exc

        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise AuthenticationError("JWT header and payload must be JSON objects.")

        alg = header.get("alg")
        if not isinstance(alg, str) or alg not in self.algorithms:
            raise AuthenticationError(f"Disallowed JWT algorithm: {alg!r}")

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(
            self.secret_key.encode("utf-8"),
            signing_input,
            hashlib.sha256,
        ).digest()
        provided_sig = _b64url_decode(signature_b64)

        if not hmac.compare_digest(provided_sig, expected_sig):
            raise AuthenticationError("Invalid JWT signature.")

        now = time.time()

        exp = payload.get("exp")
        if exp is None:
            if self.require_exp:
                raise AuthenticationError("JWT is missing required 'exp' claim.")
        elif isinstance(exp, bool) or not isinstance(exp, (int, float)):
            raise AuthenticationError("Invalid 'exp' claim in JWT.")
        elif now > float(exp) + self.leeway_seconds:
            raise AuthenticationError("JWT has expired.")

        nbf = payload.get("nbf")
        if nbf is not None:
            if isinstance(nbf, bool) or not isinstance(nbf, (int, float)):
                raise AuthenticationError("Invalid 'nbf' claim in JWT.")
            if now + self.leeway_seconds < float(nbf):
                raise AuthenticationError("JWT is not yet valid.")

        if self.issuer is not None and payload.get("iss") != self.issuer:
            raise AuthenticationError("JWT issuer mismatch.")

        if self.audience is not None:
            aud = payload.get("aud")
            valid_aud = (
                aud == self.audience
                or (isinstance(aud, list) and self.audience in aud)
            )
            if not valid_aud:
                raise AuthenticationError("JWT audience mismatch.")

        return self._parse_claims(payload)
