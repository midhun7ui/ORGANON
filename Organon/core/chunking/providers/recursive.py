"""
ORGANON - Recursive Character Chunker

Splits documents hierarchically along natural text boundaries.
"""

from collections.abc import Sequence

from core.chunking.base import Chunker
from core.documents.base import Document


class RecursiveCharacterChunker(Chunker):
    """Split documents recursively using ordered boundary separators."""

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 100,
        separators: Sequence[str] | None = None,
        min_chunk_size: int = 0,
    ) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("Chunk size must be a positive integer.")

        if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
            raise ValueError("Overlap must be a non-negative integer.")

        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size.")

        if (
            isinstance(min_chunk_size, bool)
            or not isinstance(min_chunk_size, int)
            or min_chunk_size < 0
        ):
            raise ValueError("min_chunk_size must be a non-negative integer.")

        if min_chunk_size > chunk_size:
            raise ValueError("min_chunk_size cannot exceed chunk_size.")

        if separators is not None:
            if not isinstance(separators, Sequence) or isinstance(separators, (str, bytes)) or not separators:
                raise ValueError("Separators must be a non-empty sequence of strings.")
            if not all(isinstance(sep, str) for sep in separators):
                raise ValueError("All separators must be strings.")
            self.separators = tuple(separators)
        else:
            self.separators = self.DEFAULT_SEPARATORS

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size

    def _split_text(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """Recursively split text until pieces fit within chunk_size."""

        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        separator = separators[0] if separators else ""
        remaining_separators = separators[1:]

        if separator == "":
            step = self.chunk_size - self.overlap
            return [
                text[start : start + self.chunk_size]
                for start in range(0, len(text), step)
                if text[start : start + self.chunk_size].strip()
            ]

        if separator not in text:
            if remaining_separators:
                return self._split_text(text, remaining_separators)
            return self._split_text(text, ("",))

        raw_parts = text.split(separator)
        pieces: list[str] = []

        for index, part in enumerate(raw_parts):
            candidate = part if index == len(raw_parts) - 1 else f"{part}{separator}"
            if not candidate.strip():
                continue
            if len(candidate) > self.chunk_size:
                next_seps = remaining_separators if remaining_separators else ("",)
                pieces.extend(self._split_text(candidate, next_seps))
            else:
                pieces.append(candidate)

        return self._merge_pieces(pieces)

    def _merge_pieces(self, pieces: list[str]) -> list[str]:
        """Merge small adjacent pieces into chunks up to chunk_size with overlap."""

        if not pieces:
            return []

        chunks: list[str] = []
        current = ""

        for piece in pieces:
            if not current:
                current = piece
                continue

            if len(current) + len(piece) <= self.chunk_size:
                current += piece
            else:
                cleaned = current.strip()
                if cleaned:
                    chunks.append(cleaned)

                if self.overlap > 0:
                    tail = current[-self.overlap :]
                    # Avoid exceeding chunk_size when prepending overlap.
                    if len(tail) + len(piece) <= self.chunk_size:
                        current = tail + piece
                    else:
                        current = piece
                else:
                    current = piece

        cleaned = current.strip()
        if cleaned:
            chunks.append(cleaned)

        if self.min_chunk_size > 0 and len(chunks) > 1:
            coalesced: list[str] = []
            for item in chunks:
                if (
                    coalesced
                    and len(item) < self.min_chunk_size
                    and len(coalesced[-1]) + 1 + len(item) <= self.chunk_size
                ):
                    coalesced[-1] = f"{coalesced[-1]} {item}"
                else:
                    coalesced.append(item)
            chunks = coalesced

        return chunks

    def chunk(self, document: Document) -> list[Document]:
        """Split a document into recursively bounded chunks."""

        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance.")

        if not document.content.strip():
            return []

        raw_chunks = self._split_text(document.content, self.separators)

        return [
            Document(
                content=content,
                metadata={
                    **document.metadata,
                    "chunk_index": index,
                },
            )
            for index, content in enumerate(raw_chunks)
        ]
