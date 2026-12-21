"""
ORGANON - Document Preprocessor Interface

Defines the base contract and execution chain for ingestion preprocessors.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from core.documents.base import Document


class Preprocessor(ABC):
    """Abstract base class for ingestion document preprocessors."""

    @abstractmethod
    def process(self, document: Document) -> Document:
        """Validate, sanitize, redact, or normalize a document."""
        pass


class PreprocessorChain:
    """Executes an ordered sequence of preprocessors over documents."""

    def __init__(self, preprocessors: Sequence[Preprocessor] | None = None) -> None:
        self.preprocessors: tuple[Preprocessor, ...] = tuple(preprocessors or ())

    def run(self, documents: Sequence[Document]) -> list[Document]:
        """Run every configured preprocessor over all documents in order."""

        processed_documents: list[Document] = []

        for document in documents:
            if not isinstance(document, Document):
                raise TypeError("Expected a Document instance.")

            current = Document(
                content=document.content,
                metadata=dict(document.metadata),
            )

            for preprocessor in self.preprocessors:
                current = preprocessor.process(current)

            processed_documents.append(current)

        return processed_documents
