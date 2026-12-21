"""
ORGANON - Preprocessor Registration

Registers built-in ingestion preprocessors with the ORGANON registry.
"""

from typing import Any

from core.ingestion.preprocessors.base import Preprocessor
from core.ingestion.preprocessors.normalizer import TextNormalizationPreprocessor
from core.ingestion.preprocessors.pii import PIIRedactionPreprocessor
from core.ingestion.preprocessors.security import SecurityScannerPreprocessor
from core.registry import Registry


def register_preprocessors(registry: Registry) -> None:
    """Register built-in document preprocessors."""

    registry.register(
        category="preprocessor",
        name="security_scanner",
        provider=SecurityScannerPreprocessor,
    )
    registry.register(
        category="preprocessor",
        name="pii_redaction",
        provider=PIIRedactionPreprocessor,
    )
    registry.register(
        category="preprocessor",
        name="text_normalizer",
        provider=TextNormalizationPreprocessor,
    )


def create_preprocessor(
    registry: Registry,
    provider: str,
    config: dict[str, Any] | None = None,
) -> Preprocessor:
    """Instantiate a registered preprocessor."""

    factory = registry.get("preprocessor", provider)
    return factory(**(config or {}))
