"""
ORGANON - Markdown Document Loader

Loads Markdown files (.md, .markdown) into ORGANON Document objects.
"""

from pathlib import Path
from typing import Any

import yaml

from core.documents.base import Document, DocumentLoader
from core.exceptions import IngestionError


class MarkdownLoader(DocumentLoader):
    """Load Markdown files into ORGANON documents."""

    SUPPORTED_EXTENSIONS = {".md", ".markdown"}

    @staticmethod
    def _extract_frontmatter(text: str) -> tuple[dict[str, Any], str]:
        """Extract optional YAML frontmatter from a Markdown document."""

        lines = text.splitlines()

        if not lines or lines[0].strip() != "---":
            return {}, text

        end_index = None
        for index in range(1, len(lines)):
            if lines[index].strip() in {"---", "..."}:
                end_index = index
                break

        if end_index is None:
            return {}, text

        raw_frontmatter = "\n".join(lines[1:end_index])
        body = "\n".join(lines[end_index + 1 :]).lstrip("\n")

        try:
            parsed = yaml.safe_load(raw_frontmatter)
        except yaml.YAMLError:
            return {}, text

        if not isinstance(parsed, dict):
            return {}, text

        scalar_metadata = {
            str(key): value
            for key, value in parsed.items()
            if isinstance(key, str)
            and key.strip()
            and isinstance(value, (str, int, float, bool))
        }

        return scalar_metadata, body

    @staticmethod
    def _extract_title(text: str) -> str | None:
        """Extract the first ATX H1 heading if present."""

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# ") and len(stripped) > 2:
                return stripped[2:].strip()

        return None

    async def load(self, source: str | Path) -> list[Document]:
        """Load a Markdown file into an ORGANON Document."""

        path = Path(source)

        if not path.exists():
            raise IngestionError(f"File not found: {path}")

        if not path.is_file():
            raise IngestionError(f"Source is not a file: {path}")

        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise IngestionError(f"Unsupported file format: {path.suffix}")

        try:
            raw_content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise IngestionError(f"Failed to read Markdown file: {path}") from exc

        frontmatter_meta, body = self._extract_frontmatter(raw_content)

        if not body.strip():
            raise IngestionError(f"Markdown file is empty: {path}")

        metadata: dict[str, Any] = {
            **frontmatter_meta,
            "source": str(path),
            "file_type": "markdown",
        }

        if "title" not in metadata:
            title = self._extract_title(body)
            if title:
                metadata["title"] = title

        return [Document(content=body, metadata=metadata)]
