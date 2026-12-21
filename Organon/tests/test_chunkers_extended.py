import pytest

from core.chunking.providers.recursive import RecursiveCharacterChunker
from core.chunking.providers.semantic import SemanticChunker
from core.chunking.providers.structure_aware import StructureAwareChunker
from core.chunking.registration import create_chunker, register_chunkers
from core.documents.base import Document
from core.registry import Registry


def test_recursive_chunker_splits_along_paragraphs_and_sentences():
    text = (
        "Paragraph one has a few sentences. Here is another sentence.\n\n"
        "Paragraph two continues with more detail about ORGANON.\n\n"
        "Paragraph three wraps up the architecture."
    )
    chunker = RecursiveCharacterChunker(chunk_size=75, overlap=10)
    chunks = chunker.chunk(Document(content=text, metadata={"document_id": "doc-1"}))

    assert len(chunks) >= 3
    assert all(len(chunk.content) <= 75 for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["document_id"] == "doc-1" for chunk in chunks)


def test_structure_aware_chunker_preserves_headings_and_ignores_code_comments():
    md = (
        "# Overview\nIntro text.\n\n"
        "```python\n# not a heading\nx = 1\n```\n\n"
        "## Ingestion\nDetails about ingestion pipeline.\n"
    )
    chunker = StructureAwareChunker(chunk_size=200, overlap=20)
    chunks = chunker.chunk(Document(content=md, metadata={"document_id": "doc-2"}))

    assert len(chunks) == 2
    assert chunks[0].metadata["section_title"] == "Overview"
    assert chunks[0].metadata["heading_path"] == "Overview"
    assert "# not a heading" in chunks[0].content
    assert chunks[1].metadata["section_title"] == "Ingestion"
    assert chunks[1].metadata["heading_path"] == "Overview > Ingestion"


def test_semantic_chunker_groups_related_sentences_and_splits_topic_shifts():
    doc = Document(
        content=(
            "PostgreSQL stores document metadata reliably. "
            "PostgreSQL transactions guarantee atomic version updates. "
            "ChromaDB indexes vector embeddings for fast cosine search."
        ),
        metadata={"document_id": "doc-3"},
    )

    # Supply deterministic embeddings showing high similarity between s1/s2 and shift to s3.
    def fake_embed(sentences):
        mapping = {
            0: [1.0, 0.0],
            1: [0.95, 0.05],
            2: [0.0, 1.0],
        }
        return [mapping[i] for i in range(len(sentences))]

    chunker = SemanticChunker(max_chunk_size=500, similarity_threshold=0.5, embed_fn=fake_embed)
    chunks = chunker.chunk(doc)

    assert len(chunks) == 2
    assert "PostgreSQL stores" in chunks[0].content
    assert "PostgreSQL transactions" in chunks[0].content
    assert "ChromaDB indexes" in chunks[1].content


def test_chunker_registration_includes_all_strategies():
    registry = Registry()
    register_chunkers(registry)

    names = set(registry.list_providers("chunker"))
    assert {"fixed_size", "recursive", "structure_aware", "semantic"}.issubset(names)

    assert isinstance(create_chunker(registry, "recursive"), RecursiveCharacterChunker)
    assert isinstance(create_chunker(registry, "structure_aware"), StructureAwareChunker)
    assert isinstance(create_chunker(registry, "semantic"), SemanticChunker)
