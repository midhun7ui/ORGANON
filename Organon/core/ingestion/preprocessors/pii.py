"""
ORGANON - PII & Secret Redaction Preprocessor

Detects and redacts common PII and secret credentials prior to indexing.
"""

import re

from core.documents.base import Document
from core.exceptions import ConfigurationError
from core.ingestion.preprocessors.base import Preprocessor


class PIIRedactionPreprocessor(Preprocessor):
    """Redact common PII and secret tokens from document content."""

    _RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
        (
            "private_key",
            re.compile(
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
            ),
            "[REDACTED_PRIVATE_KEY]",
        ),
        (
            "aws_access_key",
            re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
            "[REDACTED_SECRET]",
        ),
        (
            "bearer_or_api_key",
            re.compile(
                r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
            ),
            "[REDACTED_SECRET]",
        ),
        (
            "email",
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            "[REDACTED_EMAIL]",
        ),
        (
            "ssn",
            re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            "[REDACTED_SSN]",
        ),
        (
            "phone",
            re.compile(
                r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
            ),
            "[REDACTED_PHONE]",
        ),
    )

    def __init__(
        self,
        redact_pii: bool = True,
        redact_secrets: bool = True,
    ) -> None:
        if not isinstance(redact_pii, bool):
            raise ConfigurationError("redact_pii must be a boolean.")
        if not isinstance(redact_secrets, bool):
            raise ConfigurationError("redact_secrets must be a boolean.")

        self.redact_pii = redact_pii
        self.redact_secrets = redact_secrets

    def process(self, document: Document) -> Document:
        """Redact configured PII and secret patterns from document text."""

        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance.")

        content = document.content
        total_redactions = 0
        secret_categories = {"private_key", "aws_access_key", "bearer_or_api_key"}
        pii_categories = {"email", "ssn", "phone"}

        for category, pattern, replacement in self._RULES:
            if category in secret_categories and not self.redact_secrets:
                continue
            if category in pii_categories and not self.redact_pii:
                continue

            content, count = pattern.subn(replacement, content)
            total_redactions += count

        metadata = dict(document.metadata)
        metadata["redacted_count"] = total_redactions

        return Document(content=content, metadata=metadata)
