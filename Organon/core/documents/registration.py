
from pathlib import Path
from urllib.parse import urlparse

from core.documents.base import DocumentLoader
from core.documents.loaders.docx import DocxLoader
from core.documents.loaders.markdown import MarkdownLoader
from core.documents.loaders.pdf import PDFLoader
from core.documents.loaders.text import TextLoader
from core.documents.loaders.web import WebPageLoader
from core.exceptions import IngestionError
from core.registry import Registry

_EXTENSION_LOADER_MAP = {
    ".txt": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
    ".docx": "docx",
}


def register_document_loaders(registry: Registry) -> None:
    """Register available document loader providers."""

    registry.register(
        category="document_loader",
        name="text",
        provider=TextLoader,
    )
    registry.register(
        category="document_loader",
        name="markdown",
        provider=MarkdownLoader,
    )
    registry.register(
        category="document_loader",
        name="web",
        provider=WebPageLoader,
    )
    registry.register(
        category="document_loader",
        name="pdf",
        provider=PDFLoader,
    )
    registry.register(
        category="document_loader",
        name="docx",
        provider=DocxLoader,
    )


def resolve_loader_name(source: str | Path) -> str:
    """Determine the appropriate document loader provider name for a source."""

    if isinstance(source, str):
        parsed = urlparse(source.strip())
        if parsed.scheme.lower() in {"http", "https"}:
            return "web"

    suffix = Path(source).suffix.lower()
    loader_name = _EXTENSION_LOADER_MAP.get(suffix)

    if loader_name is None:
        raise IngestionError(
            f"No document loader registered for source '{source}'."
        )

    return loader_name


def create_document_loader(
    registry: Registry,
    provider: str,
    config: dict | None = None,
) -> DocumentLoader:
    """Create a document loader from the registry."""

    provider_factory = registry.get("document_loader", provider)

    loader = provider_factory(**(config or {}))

    return loader
