"""
ORGANON - Semantic Chunker

Groups adjacent sentences into semantically coherent chunks.
"""

import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable

from core.chunking.base import Chunker
from core.chunking.providers.recursive import RecursiveCharacterChunker
from core.documents.base import Document


class SemanticChunker(Chunker):
    """Split documents along semantic shifts between consecutive sentences."""

    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
    _WORD_RE = re.compile(r"[A-Za-z0-9_]+")

    def __init__(
        self,
        max_chunk_size: int = 1000,
        similarity_threshold: float = 0.2,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        use_async_embeddings: bool = False,
    ) -> None:
        if isinstance(max_chunk_size, bool) or not isinstance(max_chunk_size, int) or max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer.")
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not 0.0 <= float(similarity_threshold) <= 1.0
        ):
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
        if embed_fn is not None and not callable(embed_fn):
            raise TypeError("embed_fn must be callable when provided.")
        if not isinstance(use_async_embeddings, bool):
            raise TypeError("use_async_embeddings must be a boolean.")

        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = float(similarity_threshold)
        self.embed_fn = embed_fn
        self.use_async_embeddings = use_async_embeddings
        self._fallback_chunker = RecursiveCharacterChunker(
            chunk_size=max_chunk_size,
            overlap=0,
        )

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        mag_a = math.sqrt(sum(a * a for a in vec_a))
        mag_b = math.sqrt(sum(b * b for b in vec_b))
        if mag_a == 0.0 or mag_b == 0.0:
            return 0.0
        return dot / (mag_a * mag_b)

    @classmethod
    def _lexical_similarity(cls, text_a: str, text_b: str) -> float:
        tokens_a = Counter(cls._WORD_RE.findall(text_a.lower()))
        tokens_b = Counter(cls._WORD_RE.findall(text_b.lower()))
        if not tokens_a or not tokens_b:
            return 0.0
        common = set(tokens_a) & set(tokens_b)
        dot = sum(tokens_a[word] * tokens_b[word] for word in common)
        mag_a = math.sqrt(sum(count * count for count in tokens_a.values()))
        mag_b = math.sqrt(sum(count * count for count in tokens_b.values()))
        if mag_a == 0.0 or mag_b == 0.0:
            return 0.0
        return dot / (mag_a * mag_b)

    def _adjacent_similarities(self, sentences: list[str]) -> list[float]:
        if len(sentences) < 2:
            return []

        if self.embed_fn is not None:
            vectors = self.embed_fn(sentences)
            if len(vectors) != len(sentences):
                raise ValueError("embed_fn returned a mismatched number of vectors.")
            return [
                self._cosine_similarity(vectors[i], vectors[i + 1])
                for i in range(len(sentences) - 1)
            ]

        return [
            self._lexical_similarity(sentences[i], sentences[i + 1])
            for i in range(len(sentences) - 1)
        ]

    def _group_sentences(
        self,
        document: Document,
        sentences: list[str],
        similarities: list[float],
    ) -> list[Document]:
        groups: list[str] = []
        current_sentences = [sentences[0]]
        current_len = len(sentences[0])

        for index in range(1, len(sentences)):
            sentence = sentences[index]
            similarity = similarities[index - 1]
            candidate_len = current_len + 1 + len(sentence)

            if similarity < self.similarity_threshold or candidate_len > self.max_chunk_size:
                groups.append(" ".join(current_sentences))
                current_sentences = [sentence]
                current_len = len(sentence)
            else:
                current_sentences.append(sentence)
                current_len = candidate_len

        if current_sentences:
            groups.append(" ".join(current_sentences))

        chunks: list[Document] = []
        for group in groups:
            if len(group) > self.max_chunk_size:
                sub_docs = self._fallback_chunker.chunk(
                    Document(content=group, metadata=dict(document.metadata))
                )
                for sub_doc in sub_docs:
                    sub_doc.metadata["chunk_index"] = len(chunks)
                    chunks.append(sub_doc)
            else:
                chunks.append(
                    Document(
                        content=group,
                        metadata={
                            **document.metadata,
                            "chunk_index": len(chunks),
                        },
                    )
                )

        return chunks

    def chunk(self, document: Document) -> list[Document]:
        """Group sentences into semantically bounded chunks."""

        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance.")

        if not document.content.strip():
            return []

        sentences = [
            part.strip()
            for part in self._SENTENCE_SPLIT_RE.split(document.content.strip())
            if part and part.strip()
        ]

        if not sentences:
            return []

        similarities = self._adjacent_similarities(sentences)
        return self._group_sentences(document, sentences, similarities)

    async def achunk(
        self,
        document: Document,
        *,
        async_embed_fn: Callable[[list[str]], Awaitable[list[list[float]]]] | None = None,
    ) -> list[Document]:
        """Group sentences asynchronously using a batched async embedding function."""

        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance.")

        if not document.content.strip():
            return []

        sentences = [
            part.strip()
            for part in self._SENTENCE_SPLIT_RE.split(document.content.strip())
            if part and part.strip()
        ]

        if not sentences:
            return []

        if len(sentences) < 2 or async_embed_fn is None:
            return self.chunk(document)

        vectors = await async_embed_fn(sentences)
        if len(vectors) != len(sentences):
            raise ValueError("async_embed_fn returned a mismatched number of vectors.")

        similarities = [
            self._cosine_similarity(vectors[i], vectors[i + 1])
            for i in range(len(sentences) - 1)
        ]
        return self._group_sentences(document, sentences, similarities)
