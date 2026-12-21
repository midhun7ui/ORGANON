"""
ORGANON - Structure-Aware Chunker

Splits Markdown and structured documents along heading boundaries.
"""

import re

from core.chunking.base import Chunker
from core.chunking.providers.recursive import RecursiveCharacterChunker
from core.documents.base import Document


class StructureAwareChunker(Chunker):
    """Split structured documents along headings while preserving section metadata."""

    _HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
    _FENCE_RE = re.compile(r"^\s*(```|~~~)")

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 100,
    ) -> None:
        self._fallback_chunker = RecursiveCharacterChunker(
            chunk_size=chunk_size,
            overlap=overlap,
        )
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _split_sections(self, text: str) -> list[tuple[str | None, str, str]]:
        """Extract (section_title, heading_path, section_text) tuples."""

        lines = text.splitlines(keepends=True)
        sections: list[tuple[str | None, str, str]] = []

        heading_stack: list[tuple[int, str]] = []
        current_title: str | None = None
        current_path = ""
        buffer: list[str] = []
        in_fence = False

        for line in lines:
            if self._FENCE_RE.match(line):
                in_fence = not in_fence
                buffer.append(line)
                continue

            if not in_fence:
                match = self._HEADING_RE.match(line.rstrip("\r\n"))
                if match:
                    existing_text = "".join(buffer).strip()
                    if existing_text:
                        sections.append((current_title, current_path, existing_text))

                    level = len(match.group(1))
                    title = match.group(2).strip()

                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, title))

                    current_title = title
                    current_path = " > ".join(item[1] for item in heading_stack)
                    buffer = [line]
                    continue

            buffer.append(line)

        trailing = "".join(buffer).strip()
        if trailing:
            sections.append((current_title, current_path, trailing))

        return sections

    def chunk(self, document: Document) -> list[Document]:
        """Split a structured document into heading-aware chunks."""

        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance.")

        if not document.content.strip():
            return []

        sections = self._split_sections(document.content)
        chunks: list[Document] = []

        for section_title, heading_path, section_text in sections:
            base_meta = dict(document.metadata)
            if section_title:
                base_meta["section_title"] = section_title
            if heading_path:
                base_meta["heading_path"] = heading_path

            section_doc = Document(content=section_text, metadata=base_meta)
            sub_chunks = self._fallback_chunker.chunk(section_doc)

            for sub_chunk in sub_chunks:
                sub_meta = dict(sub_chunk.metadata)
                sub_meta["chunk_index"] = len(chunks)
                chunks.append(Document(content=sub_chunk.content, metadata=sub_meta))

        return chunks
