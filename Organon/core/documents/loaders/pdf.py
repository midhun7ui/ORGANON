"""
ORGANON - PDF Document Loader

Loads PDF files using the optional 'pypdf' dependency.
"""

import asyncio
import importlib
from pathlib import Path
from typing import Any

from core.documents.base import Document, DocumentLoader
from core.exceptions import ConfigurationError, IngestionError


class PDFLoader(DocumentLoader):
    """Load PDF documents into ORGANON Document objects."""

    @staticmethod
    def _import_pypdf() -> Any:
        try:
            return importlib.import_module("pypdf")
        except ImportError as exc:
            raise ConfigurationError(
                "Optional dependency 'pypdf' is required to use PDFLoader."
            ) from exc

    def _read_pdf_sync(self, path: Path) -> tuple[str, int]:
        pypdf = self._import_pypdf()

        try:
            reader = pypdf.PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
        except Exception as exc:
            raise IngestionError(f"Failed to read PDF file '{path}': {exc}") from exc

        text = "\n\n".join(page.strip() for page in pages if page.strip())
        return text, len(reader.pages)

    async def load(self, source: str | Path) -> list[Document]:
        """Load a PDF file into an ORGANON Document."""

        path = Path(source)

        if not path.exists():
            raise IngestionError(f"File not found: {path}")

        if not path.is_file():
            raise IngestionError(f"Source is not a file: {path}")

        if path.suffix.lower() != ".pdf":
            raise IngestionError(f"Unsupported file format: {path.suffix}")

        text, page_count = await asyncio.to_thread(self._read_pdf_sync, path)

        if not text.strip():
            raise IngestionError(f"PDF file contains no extractable text: {path}")

        return [
            Document(
                content=text,
                metadata={
                    "source": str(path),
                    "file_type": "pdf",
                    "page_count": page_count,
                },
            )
        ]
