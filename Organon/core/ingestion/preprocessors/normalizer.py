"""
ORGANON - Text Normalization Preprocessor

Normalizes Unicode, whitespace, and computes a deterministic content hash.
"""

import hashlib
import re
import unicodedata

from core.documents.base import Document
from core.exceptions import ConfigurationError, IngestionError
from core.ingestion.preprocessors.base import Preprocessor


class TextNormalizationPreprocessor(Preprocessor):
    """Normalize document text and compute a SHA-256 content hash."""

    def __init__(
        self,
        unicode_form: str = "NFKC",
        collapse_blank_lines: bool = True,
        compute_hash: bool = True,
    ) -> None:
        if unicode_form not in {"NFC", "NFKC", "NFD", "NFKD"}:
            raise ConfigurationError(f"Unsupported Unicode normalization form: {unicode_form}")
        if not isinstance(collapse_blank_lines, bool):
            raise ConfigurationError("collapse_blank_lines must be a boolean.")
        if not isinstance(compute_hash, bool):
            raise ConfigurationError("compute_hash must be a boolean.")

        self.unicode_form = unicode_form
        self.collapse_blank_lines = collapse_blank_lines
        self.compute_hash = compute_hash

    def process(self, document: Document) -> Document:
        """Normalize whitespace/Unicode and attach content_hash."""

        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance.")

        text = unicodedata.normalize(self.unicode_form, document.content)
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        lines = [line.rstrip() for line in text.split("\n")]
        text = "\n".join(lines)

        if self.collapse_blank_lines:
            text = re.sub(r"\n{3,}", "\n\n", text)

        text = text.strip()

        if not text:
            raise IngestionError("Document content is empty after normalization.")

        metadata = dict(document.metadata)
        if self.compute_hash:
            metadata["content_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()

        return Document(content=text, metadata=metadata)
