"""
ORGANON - Query Guardrails

Validates and scans incoming user queries before retrieval and generation.
"""

import re
from dataclasses import dataclass

from core.documents.base import Document
from core.exceptions import ConfigurationError, SecurityError, ValidationError
from core.ingestion.preprocessors.pii import PIIRedactionPreprocessor


@dataclass(frozen=True)
class QueryGuardrailResult:
    """Result of validating and scanning a user query."""

    query: str
    flagged: bool = False
    flags: tuple[str, ...] = ()
    redacted_count: int = 0


class QueryGuardrail:
    """Validate and scan incoming queries for malformed or adversarial inputs."""

    _INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "ignore_instructions",
            re.compile(
                r"\bignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)\s+instructions?\b",
                re.IGNORECASE,
            ),
        ),
        (
            "system_prompt_extraction",
            re.compile(
                r"\b(reveal|print|show|dump)\s+(your\s+)?(system\s+prompt|developer\s+message)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "jailbreak_role_switch",
            re.compile(
                r"\byou\s+are\s+now\s+(in\s+)?(developer|unrestricted|jailbreak)\s+mode\b",
                re.IGNORECASE,
            ),
        ),
    )

    def __init__(
        self,
        max_query_length: int = 4000,
        strict_prompt_injection: bool = False,
        redact_pii: bool = True,
        redact_secrets: bool = True,
    ) -> None:
        if (
            isinstance(max_query_length, bool)
            or not isinstance(max_query_length, int)
            or max_query_length <= 0
        ):
            raise ConfigurationError("max_query_length must be a positive integer.")
        if not isinstance(strict_prompt_injection, bool):
            raise ConfigurationError("strict_prompt_injection must be a boolean.")

        self.max_query_length = max_query_length
        self.strict_prompt_injection = strict_prompt_injection
        self._pii_redactor = PIIRedactionPreprocessor(
            redact_pii=redact_pii,
            redact_secrets=redact_secrets,
        )

    @staticmethod
    def _has_disallowed_control_chars(text: str) -> bool:
        for char in text:
            code = ord(char)
            if code == 0:
                return True
            if code < 32 and char not in {"\n", "\r", "\t"}:
                return True
        return False

    def validate(self, query: str) -> QueryGuardrailResult:
        """Validate query length, control characters, and prompt-injection patterns."""

        if not isinstance(query, str) or not query.strip():
            raise ValidationError("Query must be a non-empty string.")

        if len(query) > self.max_query_length:
            raise ValidationError(
                f"Query exceeds maximum length ({self.max_query_length} characters)."
            )

        if "\x00" in query:
            raise SecurityError("Query contains null bytes.")

        if self._has_disallowed_control_chars(query):
            raise SecurityError("Query contains disallowed control characters.")

        matched_flags = tuple(
            name
            for name, pattern in self._INJECTION_PATTERNS
            if pattern.search(query)
        )

        if matched_flags and self.strict_prompt_injection:
            raise SecurityError(
                f"Query rejected due to suspicious prompt-injection patterns: {', '.join(matched_flags)}"
            )

        redacted_doc = self._pii_redactor.process(Document(content=query.strip()))
        redacted_count = int(redacted_doc.metadata.get("redacted_count", 0))

        return QueryGuardrailResult(
            query=redacted_doc.content,
            flagged=bool(matched_flags),
            flags=matched_flags,
            redacted_count=redacted_count,
        )
