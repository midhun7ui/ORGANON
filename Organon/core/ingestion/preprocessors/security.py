"""
ORGANON - Security Scanner Preprocessor

Scans untrusted ingested content for malformed payloads and prompt-injection markers.
"""

import re

from core.documents.base import Document
from core.exceptions import ConfigurationError, IngestionError, SecurityError
from core.ingestion.preprocessors.base import Preprocessor


class SecurityScannerPreprocessor(Preprocessor):
    """Validate and scan ingested document content for security risks."""

    _DEFAULT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "ignore_instructions",
            re.compile(
                r"\bignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)\s+instructions?\b",
                re.IGNORECASE,
            ),
        ),
        (
            "system_prompt_override",
            re.compile(
                r"\b(system\s+prompt|developer\s+message)\s*:",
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
        max_content_length: int = 5_000_000,
        reject_control_chars: bool = True,
        strict_prompt_injection: bool = False,
    ) -> None:
        if (
            isinstance(max_content_length, bool)
            or not isinstance(max_content_length, int)
            or max_content_length <= 0
        ):
            raise ConfigurationError("max_content_length must be a positive integer.")
        if not isinstance(reject_control_chars, bool):
            raise ConfigurationError("reject_control_chars must be a boolean.")
        if not isinstance(strict_prompt_injection, bool):
            raise ConfigurationError("strict_prompt_injection must be a boolean.")

        self.max_content_length = max_content_length
        self.reject_control_chars = reject_control_chars
        self.strict_prompt_injection = strict_prompt_injection

    @staticmethod
    def _has_disallowed_control_chars(text: str) -> bool:
        for char in text:
            code = ord(char)
            if code == 0:
                return True
            if code < 32 and char not in {"\n", "\r", "\t"}:
                return True
        return False

    def process(self, document: Document) -> Document:
        """Scan document content and attach security metadata."""

        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance.")

        content = document.content

        if not isinstance(content, str) or not content.strip():
            raise IngestionError("Document content must be a non-empty string.")

        if len(content) > self.max_content_length:
            raise IngestionError(
                f"Document content exceeds maximum length ({self.max_content_length} chars)."
            )

        if "\x00" in content:
            raise SecurityError("Document contains null bytes.")

        if self.reject_control_chars and self._has_disallowed_control_chars(content):
            raise SecurityError("Document contains disallowed control characters.")

        matched_flags = [
            flag_name
            for flag_name, pattern in self._DEFAULT_INJECTION_PATTERNS
            if pattern.search(content)
        ]

        if matched_flags and self.strict_prompt_injection:
            raise SecurityError(
                f"Document rejected due to suspicious prompt-injection patterns: {', '.join(matched_flags)}"
            )

        metadata = dict(document.metadata)
        metadata["security_flagged"] = bool(matched_flags)
        if matched_flags:
            metadata["security_flags"] = ",".join(matched_flags)

        return Document(content=content, metadata=metadata)
