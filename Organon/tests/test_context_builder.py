import pytest

from core.exceptions import ConfigurationError
from core.retrieval.context import ContextBuilder
from core.vectorstores.base import VectorSearchResult


def test_context_builder_insufficient_when_empty_or_below_threshold():
    builder = ContextBuilder(max_context_chars=1000, min_relevance_score=0.5)

    empty_ctx = builder.build([])
    assert empty_ctx.sufficient_context is False
    assert empty_ctx.citations == []
    assert empty_ctx.top_score == 0.0
    assert "No relevant documents" in empty_ctx.insufficiency_reason

    low_ctx = builder.build(
        [
            VectorSearchResult(
                id="c1",
                document="Weakly matching snippet",
                score=0.32,
                metadata={"document_id": "doc-1"},
            )
        ]
    )
    assert low_ctx.sufficient_context is False
    assert low_ctx.citations == []
    assert low_ctx.top_score == pytest.approx(0.32)
    assert "threshold" in low_ctx.insufficiency_reason


def test_context_builder_deduplicates_enforces_budget_and_formats_citations():
    builder = ContextBuilder(max_context_chars=260, min_relevance_score=0.4)

    results = [
        VectorSearchResult(
            id="v1:0",
            document="ORGANON enforces multi-tenant isolation.",
            score=0.91,
            metadata={
                "document_id": "doc-1",
                "version_id": "v1",
                "chunk_index": 0,
                "source": 'policy"1.md',
                "section_title": "Security",
            },
        ),
        VectorSearchResult(
            id="v1:1",
            document="ORGANON   enforces   multi-tenant isolation.",
            score=0.85,
            metadata={"document_id": "doc-1"},
        ),
        VectorSearchResult(
            id="v2:0",
            document="X" * 300,
            score=0.80,
            metadata={"document_id": "doc-2"},
        ),
    ]

    built = builder.build(results)

    assert built.sufficient_context is True
    assert len(built.citations) == 1
    assert built.citations[0].index == 1
    assert built.citations[0].document_id == "doc-1"
    assert built.citations[0].version_id == "v1"
    assert built.citations[0].chunk_index == 0
    assert built.citations[0].section_title == "Security"
    assert built.dropped_count == 2
    assert "<retrieved_context" in built.context_text
    assert "&quot;" in built.context_text


def test_context_builder_config_validation():
    with pytest.raises(ConfigurationError):
        ContextBuilder(max_context_chars=0)

    with pytest.raises(ConfigurationError):
        ContextBuilder(min_results=0)
