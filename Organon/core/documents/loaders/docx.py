"""
ORGANON - DOCX Document Loader

Loads Microsoft Word (.docx) files using the optional 'python-docx' dependency.
"""

import asyncio
import importlib
from pathlib import Path
from typing import Any

from core.documents.base import Document, DocumentLoader
from core.exceptions import ConfigurationError, IngestionError


class DocxLoader(DocumentLoader):
    """Load DOCX documents into ORGANON Document objects."""

    @staticmethod
    def _import_docx() -> Any:
        try:
            return importlib.import_module("docx")
        except ImportError as exc:
            raise ConfigurationError(
                "Optional dependency 'python-docx' is required to use DocxLoader."
            ) from exc

    def _read_docx_sync(self, path: Path) -> str:
        docx = self._import_docx()

        try:
            word_doc = docx.Document(str(path))
            parts = [
                paragraph.text.strip()
                for paragraph in word_doc.paragraphs
                if paragraph.text and paragraph.text.strip()
            ]
            for table in word_doc.tables:
                for row in table.rows:
                    cells = [
                        cell.text.strip()
                        for cell in row.cells
                        if cell.text and cell.text.strip()
                    ]
                    if cells:
                        parts.append(" | ".join(cells))
        except Exception as exc:
            raise IngestionError(f"Failed to read DOCX file '{path}': {exc}") from exc

        return "\n\n".join(parts)

    async def load(self, source: str | Path) -> list[Document]:
        """Load a DOCX file into an ORGANON Document."""

        path = Path(source)

        if not path.exists():
            raise IngestionError(f"File not found: {path}")

        if not path.is_file():
            raise IngestionError(f"Source is not a file: {path}")

        if path.suffix.lower() != ".docx":
            raise IngestionError(f"Unsupported file format: {path.suffix}")

        text = await asyncio.to_thread(self._read_docx_sync, path)

        if not text.strip():
            raise IngestionError(f"DOCX file contains no extractable text: {path}")

        return [
            Document(
                content=text,
                metadata={
                    "source": str(path),
                    "file_type": "docx",
                },
            )
        ]
