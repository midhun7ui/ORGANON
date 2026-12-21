"""
ORGANON - Output Validator

Validates citations, applies PII/secret guardrails, and enforces safe responses.
"""

import re
from dataclasses import dataclass, field

from core.documents.base import Document
from core.exceptions import GenerationError
from core.ingestion.preprocessors.pii import PIIRedactionPreprocessor
from core.retrieval.models import BuiltContext, Citation


@dataclass(frozen=True)
class OutputValidationResult:
    """Result of validating an LLM-generated answer."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class StreamingTextSanitizer:
    """Maintains a small sliding tail window to catch PII/secrets split across chunks."""

    def __init__(
        self,
        redactor: PIIRedactionPreprocessor,
        *,
        tail_size: int = 64,
    ) -> None:
        self._redactor = redactor
        self._tail_size = tail_size
        self._buffer = ""

    def push(self, delta: str) -> str:
        """Process a streaming delta and emit the safe, redacted prefix."""

        if not delta:
            return ""

        self._buffer += delta
        redacted = self._redactor.process(Document(content=self._buffer)).content

        if len(redacted) <= self._tail_size:
            self._buffer = redacted
            return ""

        safe_end = len(redacted) - self._tail_size
        # Prefer splitting at whitespace so words/tokens aren't cut mid-pattern.
        ws_idx = redacted.rfind(" ", 0, safe_end + 1)
        if ws_idx > 0:
            safe_end = ws_idx + 1

        emitted = redacted[:safe_end]
        self._buffer = redacted[safe_end:]
        return emitted

    def flush(self) -> str:
        """Flush and sanitize any remaining buffered tail at stream completion."""

        if not self._buffer:
            return ""
        final = self._redactor.process(Document(content=self._buffer)).content
        self._buffer = ""
        return final


class OutputValidator:
    """Validates generated answers for citation integrity and PII/secret leakage."""

    _CITATION_RE = re.compile(r"\[(\d+)\]")

    def __init__(
        self,
        *,
        redact_pii: bool = True,
        redact_secrets: bool = True,
    ) -> None:
        self._pii_redactor = PIIRedactionPreprocessor(
            redact_pii=redact_pii,
            redact_secrets=redact_secrets,
        )

    def sanitize_chunk(self, delta: str) -> str:
        """Scrub PII and secrets from a streaming output chunk."""

        if not isinstance(delta, str) or not delta:
            return delta
        return self._pii_redactor.process(Document(content=delta)).content

    def create_stream_sanitizer(
        self,
        *,
        tail_size: int = 64,
    ) -> StreamingTextSanitizer:
        """Create a boundary-aware streaming sanitizer for SSE deltas."""

        return StreamingTextSanitizer(
            redactor=self._pii_redactor,
            tail_size=tail_size,
        )

    def validate(
        self,
        raw_answer: str,
        built_context: BuiltContext,
    ) -> OutputValidationResult:
        """Sanitize leaks and validate inline citation markers against built context."""

        if not isinstance(raw_answer, str) or not raw_answer.strip():
            raise GenerationError("LLM provider returned an empty response.")

        warnings: list[str] = []
        redacted_doc = self._pii_redactor.process(Document(content=raw_answer.strip()))
        answer = redacted_doc.content

        redacted_count = int(redacted_doc.metadata.get("redacted_count", 0))
        if redacted_count > 0:
            warnings.append(
                f"Redacted {redacted_count} sensitive token(s) from generated output."
            )

        valid_map = {citation.index: citation for citation in built_context.citations}
        invalid_indices: list[int] = []
        referenced_indices: list[int] = []

        def _check_citation(match: re.Match[str]) -> str:
            idx = int(match.group(1))
            if idx in valid_map:
                if idx not in referenced_indices:
                    referenced_indices.append(idx)
                return match.group(0)
            if idx not in invalid_indices:
                invalid_indices.append(idx)
            return ""

        cleaned_answer = self._CITATION_RE.sub(_check_citation, answer)
        cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

        if invalid_indices:
            warnings.append(
                f"Removed ungrounded citation marker(s): {invalid_indices}"
            )

        if not cleaned_answer:
            raise GenerationError("Generated response was empty after output validation.")

        # Return only referenced citations when inline citations were emitted,
        # otherwise return all context citations that grounded the prompt.
        citations = (
            [valid_map[idx] for idx in referenced_indices]
            if referenced_indices
            else list(built_context.citations)
        )

        return OutputValidationResult(
            answer=cleaned_answer,
            citations=citations,
            warnings=warnings,
        )
