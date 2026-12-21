from unittest.mock import AsyncMock, MagicMock

import pytest

from core.application import Organon
from core.config.loader import parse_config
from core.config.schema import OrganonConfig, ProviderConfig, RetrievalConfig
from core.documents.models import DocumentRecord
from core.engine.engine import OrganonEngine
from core.exceptions import AuthorizationError, ConfigurationError
from core.generation.base import GenerationChunk, GenerationResponse, TokenUsage
from core.retrieval.bm25 import BM25Retriever
from core.security.base import AuthenticationProvider, UserContext
from core.security.manager import SecurityManager
from core.security.rbac import Permission, Role, RoleBasedAuthorization
from core.security.resource_acl import (
    InMemoryResourceACLProvider,
    ResourceACLRule,
    ResourceAuthorizationProvider,
)
from core.vectorstores.base import VectorSearchResult


class _StaticAuth(AuthenticationProvider):
    async def authenticate(self, credentials):
        if credentials.get("token") != "valid":
            raise AuthorizationError("Invalid credentials")
        return UserContext(user_id="user-1", tenant_id="tenant-A", roles={"reader"})


def _build_security_manager(resource_auth=None):
    rbac = RoleBasedAuthorization(
        roles={
            "reader": Role(
                name="reader",
                permissions=frozenset({Permission("document:read")}),
            )
        }
    )
    return SecurityManager(
        authentication=_StaticAuth(),
        authorization=rbac,
        resource_authorization=resource_auth,
    )


@pytest.mark.asyncio
async def test_query_does_not_call_llm_when_context_is_insufficient():
    llm_provider = AsyncMock()
    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="doc-1",
            document="Low relevance chunk",
            score=0.25,
            metadata={"document_id": "doc-1"},
        )
    ]
    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2]

    engine = OrganonEngine(
        security_manager=_build_security_manager(),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        retrieval_config=RetrievalConfig(min_relevance_score=0.6),
        llm_provider=llm_provider,
    )

    result = await engine.query(
        credentials={"token": "valid"},
        query="What is the policy?",
    )

    llm_provider.generate.assert_not_awaited()
    assert result.sufficient_context is False
    assert result.citations == []
    assert result.model is None
    assert result.retrieval_count == 1
    assert result.top_score == pytest.approx(0.25)
    assert "threshold" in result.insufficiency_reason
    assert "insufficient" in result.answer.lower() or "enough verified context" in result.answer.lower()

    # Streaming also must not call LLM when context is insufficient.
    stream_chunks = [
        chunk
        async for chunk in engine.stream_query(
            credentials={"token": "valid"},
            query="What is the policy?",
        )
    ]
    llm_provider.stream.assert_not_called()
    assert len(stream_chunks) == 1
    assert stream_chunks[0].finish_reason == "insufficient_context"


@pytest.mark.asyncio
async def test_query_invokes_llm_when_context_is_sufficient():
    llm_provider = AsyncMock()
    llm_provider.generate.return_value = GenerationResponse(
        content="ORGANON isolates tenants cleanly [1].",
        model="gpt-4o-mini",
        usage=TokenUsage(prompt_tokens=40, completion_tokens=8, total_tokens=48),
        finish_reason="stop",
    )

    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="v1:0",
            document="ORGANON enforces strict tenant isolation.",
            score=0.92,
            metadata={"document_id": "doc-1", "version_id": "v1", "chunk_index": 0},
        )
    ]
    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2]

    engine = OrganonEngine(
        security_manager=_build_security_manager(),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        retrieval_config=RetrievalConfig(min_relevance_score=0.5),
        llm_provider=llm_provider,
    )

    result = await engine.query(
        credentials={"token": "valid"},
        query="How does ORGANON isolate tenants?",
    )

    llm_provider.generate.assert_awaited_once()
    assert result.sufficient_context is True
    assert result.answer == "ORGANON isolates tenants cleanly [1]."
    assert result.model == "gpt-4o-mini"
    assert result.usage.total_tokens == 48
    assert len(result.citations) == 1
    assert result.citations[0].document_id == "doc-1"


@pytest.mark.asyncio
async def test_automatic_resource_acl_filters_unauthorized_docs_before_generation():
    acl = InMemoryResourceACLProvider(
        rules={
            ("tenant-A", "document", "allowed-doc"): (
                ResourceACLRule(
                    principal_type="user",
                    principal_id="user-1",
                    actions=frozenset({"document:read"}),
                ),
            ),
            # secret-doc has no rule granting user-1 read access.
        }
    )

    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="v-secret:0",
            document="TOP SECRET SALARY DATA",
            score=0.99,
            metadata={"document_id": "secret-doc", "version_id": "v-secret"},
        ),
        VectorSearchResult(
            id="v-allowed:0",
            document="Public engineering handbook.",
            score=0.80,
            metadata={"document_id": "allowed-doc", "version_id": "v-allowed"},
        ),
    ]
    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2]

    llm_provider = AsyncMock()
    llm_provider.generate.return_value = GenerationResponse(
        content="The handbook applies [1].",
        model="claude-3-5-sonnet-latest",
        usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
    )

    engine = OrganonEngine(
        security_manager=_build_security_manager(resource_auth=acl),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
    )

    result = await engine.query(
        credentials={"token": "valid"},
        query="What guidelines apply?",
    )

    # Secret doc must never enter LLM context, citations, or returned chunks.
    sent_request = llm_provider.generate.await_args.args[0]
    assert "TOP SECRET SALARY DATA" not in sent_request.context
    assert "secret-doc" not in sent_request.context
    assert "Public engineering handbook." in sent_request.context

    assert [c.document_id for c in result.citations] == ["allowed-doc"]
    assert all(chunk.metadata["document_id"] == "allowed-doc" for chunk in result.retrieved_chunks)


@pytest.mark.asyncio
async def test_resource_acl_denies_all_results_and_skips_llm_when_none_authorized():
    acl = InMemoryResourceACLProvider(rules={})
    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="v1:0",
            document="Restricted document",
            score=0.95,
            metadata={"document_id": "secret-doc"},
        )
    ]
    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2]
    llm_provider = AsyncMock()

    engine = OrganonEngine(
        security_manager=_build_security_manager(resource_auth=acl),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
    )

    result = await engine.query(credentials={"token": "valid"}, query="Read secret")

    llm_provider.generate.assert_not_awaited()
    assert result.sufficient_context is False
    assert result.citations == []
    assert result.retrieved_chunks == []


@pytest.mark.asyncio
async def test_resource_acl_fails_closed_when_provider_errors_or_id_missing():
    failing_acl = AsyncMock(spec=ResourceAuthorizationProvider)
    failing_acl.authorize.side_effect = RuntimeError("ACL backend unreachable")

    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="v1:0",
            document="Doc text",
            score=0.9,
            metadata={"document_id": "doc-1"},
        )
    ]
    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2]
    llm_provider = AsyncMock()

    engine = OrganonEngine(
        security_manager=_build_security_manager(resource_auth=failing_acl),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
    )

    with pytest.raises(AuthorizationError, match="failed"):
        await engine.query(credentials={"token": "valid"}, query="Anything")

    llm_provider.generate.assert_not_awaited()

    # Missing resource identity also fails closed.
    vector_store.search.return_value = [
        VectorSearchResult(id="", document="Orphan chunk", score=0.9, metadata={})
    ]
    with pytest.raises(AuthorizationError, match="missing resource identity"):
        await engine.retrieve_documents(credentials={"token": "valid"}, query="Anything")


@pytest.mark.asyncio
async def test_active_version_filtering_excludes_archived_chunks():
    metadata_store = AsyncMock()
    metadata_store.get_document.return_value = DocumentRecord(
        id="doc-1",
        tenant_id="tenant-A",
        current_version_id="ver-2",
    )

    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="ver-1:0",
            document="Stale archived chunk",
            score=0.99,
            metadata={"document_id": "doc-1", "version_id": "ver-1"},
        ),
        VectorSearchResult(
            id="ver-2:0",
            document="Fresh active chunk",
            score=0.85,
            metadata={"document_id": "doc-1", "version_id": "ver-2"},
        ),
    ]
    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2]

    engine = OrganonEngine(
        security_manager=_build_security_manager(),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        metadata_store=metadata_store,
    )

    results = await engine.retrieve_documents(credentials={"token": "valid"}, query="Latest?")
    assert len(results) == 1
    assert results[0].id == "ver-2:0"
    assert results[0].document == "Fresh active chunk"


@pytest.mark.asyncio
async def test_application_wires_retrieval_reranker_and_llm_providers(monkeypatch):
    metadata_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    vector_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    embedding_provider = MagicMock(connect=AsyncMock(), close=AsyncMock())
    llm_provider = MagicMock(connect=AsyncMock(), close=AsyncMock())
    reranker = MagicMock(connect=AsyncMock(), close=AsyncMock())

    monkeypatch.setattr("core.application.create_metadata_store", lambda **kw: metadata_store)
    monkeypatch.setattr("core.application.create_vector_store", lambda **kw: vector_store)
    monkeypatch.setattr("core.application.create_embedding_provider", lambda **kw: embedding_provider)
    monkeypatch.setattr("core.application.create_llm_provider", lambda **kw: llm_provider)
    monkeypatch.setattr("core.application.create_reranker", lambda **kw: reranker)

    config = parse_config(
        {
            "metadata_store": {
                "provider": "postgresql",
                "config": {"database_url": "postgresql+asyncpg://u:p@localhost/db"},
            },
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "retrieval": {
                "mode": "hybrid",
                "default_top_k": 4,
                "reranker": {"provider": "lexical", "config": {}},
                "min_relevance_score": 0.4,
            },
            "llm": {
                "provider": "openai_compatible",
                "config": {"model": "llama3.1", "base_url": "http://localhost:11434/v1"},
            },
        }
    )

    app = Organon(config=config, security_manager=MagicMock())
    await app.initialize()

    assert "lexical" in app.registry.list_providers("reranker")
    assert "openai_compatible" in app.registry.list_providers("llm")
    assert "anthropic" in app.registry.list_providers("llm")
    assert app.engine.llm_provider is llm_provider
    assert app.engine.reranker is reranker
    assert isinstance(app.engine.bm25_retriever, BM25Retriever)
    llm_provider.connect.assert_awaited_once()
    reranker.connect.assert_awaited_once()

    await app.close()
    llm_provider.close.assert_awaited_once()
    reranker.close.assert_awaited_once()


def test_retrieval_config_validation():
    RetrievalConfig().validate()

    with pytest.raises(ValueError):
        RetrievalConfig(mode="invalid").validate()

    with pytest.raises(ValueError):
        RetrievalConfig(max_context_chars=0).validate()

    OrganonConfig(
        metadata_store=ProviderConfig("postgresql", {}),
        vector_store=ProviderConfig("chroma", {}),
        embedding=ProviderConfig("sentence_transformers", {}),
        retrieval=RetrievalConfig(),
        llm=ProviderConfig("anthropic", {"api_key": "k", "model": "claude-3-5-sonnet-latest"}),
    ).validate()
