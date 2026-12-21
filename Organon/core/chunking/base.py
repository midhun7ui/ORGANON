from abc import ABC, abstractmethod
from collections.abc import Sequence

from core.documents.base import Document


class Chunker(ABC):
    """Base interface for all document chunking strategies."""

    @abstractmethod
    def chunk(self, document: Document) -> list[Document]:
        """Split a document into smaller documents."""
        pass

    def chunk_batch(self, documents: Sequence[Document]) -> list[Document]:
        """Split a batch of documents into chunks sequentially."""

        chunks: list[Document] = []
        for document in documents:
            chunks.extend(self.chunk(document))
        return chunks