import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.cache.providers.in_memory import InMemoryCacheProvider
from core.chunking.providers.recursive import RecursiveCharacterChunker
from core.chunking.providers.semantic import SemanticChunker
from core.config.loader import parse_config
from core.documents.base import Document
from core.documents.models import DocumentRecord, DocumentVersion, VersionStatus
from core.engine.engine import OrganonEngine
from core.exceptions import RetrievalError
from core.generation.base import GenerationChunk, GenerationResponse, TokenUsage
from core.ingestion.pipeline import IngestionPipeline
from core.security.base import AuthenticationProvider, UserContext
from core.security.manager import SecurityManager
from core.security.rbac import Permission, Role, RoleBasedAuthorization
from core.security.resource_acl import InMemoryResourceACLProvider, ResourceACLRule
from core.vectorstores.base import VectorSearchResult


class _MultiUserAuth(AuthenticationProvider):
    async def authenticate(self, credentials):
        user_id = credentials.get("user", "u1")
        tenant_id = credentials.get("tenant", "tenant-A")
        role = credentials.get("role", "reader")
        return UserContext(user_id=user_id, tenant_id=tenant_id, roles={role})


def _make_sec(acl=None):
    return SecurityManager(
        authentication=_MultiUserAuth(),
        authorization=RoleBasedAuthorization(
            {
                "reader": Role("reader", frozenset({Permission("document:read"), Permission("document:write")})),
                "viewer": Role("viewer", frozenset({Permission("document:read")})),
            }
        ),
        resource_authorization=acl,
    )


@pytest.mark.asyncio
async def test_semantic_cache_hit_miss_and_security_invalidation():
    cache = InMemoryCacheProvider()
    embedder = AsyncMock()
    embedder.embed_query.side_effect = [
        [1.0, 0.0],    # q1
        [0.99, 0.05],  # q2: cosine ~ 0.9987 -> hit
        [0.0, 1.0],    # q3: cosine = 0.0 -> miss
        [1.0, 0.0],    # q4 after version bump -> miss
    ]

    metadata_store = AsyncMock()
    current_ver = {"ver": "ver-1"}
    metadata_store.get_document.side_effect = lambda document_id, tenant_id: DocumentRecord(
        id=document_id,
        tenant_id=tenant_id,
        current_version_id=current_ver["ver"],
    )

    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="ver-1:0",
            document="ORGANON caches safely.",
            score=0.95,
            metadata={"document_id": "doc-1", "version_id": "ver-1"},
        )
    ]

    llm = AsyncMock()
    llm.generate.return_value = GenerationResponse(
        content="Cached safe answer [1].",
        model="gpt-4o-mini",
        usage=TokenUsage(10, 5, 15),
    )

    cfg = parse_config(
        {
            "metadata_store": {"provider": "postgresql", "config": {"database_url": "postgresql+asyncpg://u:p@db/app"}},
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "retrieval": {
                "semantic_cache_enabled": True,
                "semantic_cache_threshold": 0.92,
                "semantic_cache_ttl_seconds": 120,
            },
        }
    ).retrieval

    engine = OrganonEngine(
        security_manager=_make_sec(),
        vector_store=vector_store,
        embedding_provider=embedder,
        metadata_store=metadata_store,
        retrieval_config=cfg,
        llm_provider=llm,
        cache_provider=cache,
    )

    r1 = await engine.query({"user": "u1"}, "How does ORGANON cache?")
    assert r1.answer == "Cached safe answer [1]."
    assert llm.generate.await_count == 1

    # Similar query hits semantic cache -> LLM not called again.
    r2 = await engine.query({"user": "u1"}, "How is caching handled in ORGANON?")
    assert r2.answer == "Cached safe answer [1]."
    assert llm.generate.await_count == 1

    # Orthogonal query misses cache -> LLM called.
    await engine.query({"user": "u1"}, "Completely unrelated topic")
    assert llm.generate.await_count == 2

    # Stale version invalidates semantic cache hit -> falls back to live retrieval/LLM.
    current_ver["ver"] = "ver-2"
    vector_store.search.return_value = [
        VectorSearchResult(
            id="ver-2:0",
            document="Updated text",
            score=0.95,
            metadata={"document_id": "doc-1", "version_id": "ver-2"},
        )
    ]
    await engine.query({"user": "u1"}, "How does ORGANON cache?")
    assert llm.generate.await_count == 3


@pytest.mark.asyncio
async def test_semantic_cache_respects_acl_and_invalidates_on_reingestion(tmp_path):
    cache = InMemoryCacheProvider()
    acl_allowed = {"u1": True, "u2": False}

    class _DynamicACL(InMemoryResourceACLProvider):
        async def authorize(self, user, resource, action):
            return acl_allowed.get(user.user_id, False)

    embedder = AsyncMock()
    embedder.embed_query.return_value = [1.0, 0.0]
    embedder.embed_documents.return_value = [[1.0, 0.0]]

    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(id="d1", document="Secret policy", score=0.9, metadata={"document_id": "doc-1"})
    ]

    metadata_store = AsyncMock()
    metadata_store.get_document.return_value = None
    metadata_store.create_document.side_effect = lambda rec: rec
    metadata_store.create_version.return_value = DocumentVersion(id="v1", document_id="doc-1", version_number=1)
    metadata_store.activate_version.return_value = DocumentVersion(
        id="v1", document_id="doc-1", version_number=1, status=VersionStatus.ACTIVE
    )

    llm = AsyncMock()
    llm.generate.return_value = GenerationResponse(
        content="Policy answer [1].", model="gpt-4o-mini", usage=TokenUsage(5, 3, 8)
    )

    cfg = parse_config(
        {
            "metadata_store": {"provider": "postgresql", "config": {"database_url": "postgresql+asyncpg://u:p@db/app"}},
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "retrieval": {"semantic_cache_enabled": True, "min_relevance_score": 0.5},
        }
    ).retrieval

    engine = OrganonEngine(
        security_manager=_make_sec(acl=_DynamicACL(rules={})),
        vector_store=vector_store,
        embedding_provider=embedder,
        metadata_store=metadata_store,
        retrieval_config=cfg,
        llm_provider=llm,
        cache_provider=cache,
    )

    # User u1 populates cache.
    res1 = await engine.query({"user": "u1"}, "Policy?")
    assert res1.sufficient_context is True
    assert llm.generate.await_count == 1

    # Unauthorized u2 cannot use u1's cache entry and gets safe insufficient context.
    res2 = await engine.query({"user": "u2"}, "Policy?")
    assert res2.sufficient_context is False
    assert llm.generate.await_count == 1

    # If u1's ACL is revoked, cache hit is also invalidated and returns insufficient context.
    acl_allowed["u1"] = False
    res3 = await engine.query({"user": "u1"}, "Policy?")
    assert res3.sufficient_context is False
    assert llm.generate.await_count == 1

    # Ingestion invalidates semantic cache epoch.
    acl_allowed["u1"] = True
    f = tmp_path / "doc.txt"
    f.write_text("Updated policy", encoding="utf-8")
    await engine.ingest_document({"user": "u1"}, f, "doc-1")
    metadata_store.get_document.return_value = DocumentRecord(
        id="doc-1", tenant_id="tenant-A", current_version_id="v1"
    )
    res4 = await engine.query({"user": "u1"}, "Policy?")
    assert res4.sufficient_context is True
    assert llm.generate.await_count == 2


@pytest.mark.asyncio
async def test_parallel_ingestion_batched_embedding_upsert_and_rollback():
    loader = AsyncMock()
    loader.load.return_value = [Document(content="c1\n\nc2\n\nc3\n\nc4\n\nc5")]

    chunker = MagicMock()
    chunker.chunk.return_value = [
        Document(content=f"chunk-{i}", metadata={"document_id": "doc-1"}) for i in range(5)
    ]

    embed_batches = []

    async def _embed(texts):
        embed_batches.append(list(texts))
        await asyncio.sleep(0.01)
        return [[float(idx), 1.0] for idx, _ in enumerate(texts)]

    embedder = AsyncMock()
    embedder.embed_documents.side_effect = _embed

    upsert_batches = []
    vector_store = AsyncMock()

    async def _upsert(**kwargs):
        upsert_batches.append(list(kwargs["ids"]))

    vector_store.upsert.side_effect = _upsert

    metadata_store = AsyncMock()
    metadata_store.get_document.return_value = DocumentRecord(id="doc-1", tenant_id="t1")
    metadata_store.create_version.return_value = DocumentVersion(id="v1", document_id="doc-1", version_number=1)

    pipeline = IngestionPipeline(
        document_loader=loader,
        chunker=chunker,
        embedding_provider=embedder,
        vector_store=vector_store,
        metadata_store=metadata_store,
        embedding_batch_size=2,
        max_embedding_concurrency=2,
        upsert_batch_size=2,
    )

    res = await pipeline.ingest_document("src.txt", "doc-1", "t1")
    assert res.chunk_count == 5
    assert [len(b) for b in embed_batches] == [2, 2, 1]
    assert upsert_batches == [["v1:0", "v1:1"], ["v1:2", "v1:3"], ["v1:4"]]

    # Rollback deletes all chunk IDs when a later upsert batch fails.
    call_count = {"n": 0}

    async def _failing_upsert(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("Batch 2 failed")

    vector_store.upsert.side_effect = _failing_upsert
    with pytest.raises(RuntimeError, match="Batch 2 failed"):
        await pipeline.ingest_document("src.txt", "doc-1", "t1")

    vector_store.delete.assert_awaited_once_with(
        ids=["v1:0", "v1:1", "v1:2", "v1:3", "v1:4"],
        tenant_id="t1",
    )


@pytest.mark.asyncio
async def test_streaming_cross_chunk_secret_redaction_and_citations():
    llm = MagicMock()

    async def _stream(req):
        yield GenerationChunk(delta="Token is sk-abcdef")
        yield GenerationChunk(delta="ghijklmnop1234 and email is ")
        yield GenerationChunk(delta="bob@example.com [1].", finish_reason="stop", usage=TokenUsage(10, 8, 18))

    llm.stream = MagicMock(side_effect=_stream)
    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(id="doc-1", document="Handbook text", score=0.9, metadata={"document_id": "doc-1"})
    ]
    embedder = AsyncMock()
    embedder.embed_query.return_value = [0.1, 0.2]

    engine = OrganonEngine(
        security_manager=_make_sec(),
        vector_store=vector_store,
        embedding_provider=embedder,
        llm_provider=llm,
    )

    chunks = [c async for c in engine.stream_query({"user": "u1"}, "Show details")]
    full_text = "".join(c.delta for c in chunks)

    assert "sk-abcdefghijklmnop1234" not in full_text
    assert "bob@example.com" not in full_text
    assert "[REDACTED_SECRET]" in full_text
    assert "[REDACTED_EMAIL]" in full_text
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].usage.total_tokens == 18
    assert len(chunks[-1].citations) == 1
    assert chunks[-1].citations[0].document_id == "doc-1"


@pytest.mark.asyncio
async def test_optimized_chunking_coalescing_batch_and_async_semantic():
    chunker = RecursiveCharacterChunker(chunk_size=30, overlap=0, min_chunk_size=15)
    doc = Document(content="First sentence here.\n\nTiny.")
    chunks = chunker.chunk(doc)
    assert len(chunks) == 1
    assert "Tiny." in chunks[0].content

    batch_chunks = chunker.chunk_batch([doc, Document(content="Another doc.")])
    assert len(batch_chunks) == 2

    async def _async_embed(sentences):
        mapping = {0: [1.0, 0.0], 1: [0.99, 0.01], 2: [0.0, 1.0]}
        return [mapping[i] for i in range(len(sentences))]

    sem = SemanticChunker(max_chunk_size=500, similarity_threshold=0.5, use_async_embeddings=True)
    sem_chunks = await sem.achunk(
        Document(content="Alpha one. Alpha two. Beta shift."),
        async_embed_fn=_async_embed,
    )
    assert len(sem_chunks) == 2
    assert "Alpha two." in sem_chunks[0].content
    assert "Beta shift." in sem_chunks[1].content


@pytest.mark.asyncio
async def test_retrieval_optimizations_dedup_rerank_depth_and_timeout():
    # 1. Pre-rerank deduplication and configurable rerank_depth.
    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(id="1", document="Duplicate chunk text", score=0.95, metadata={"document_id": "d1"}),
        VectorSearchResult(id="2", document="Duplicate chunk text", score=0.90, metadata={"document_id": "d1"}),
        VectorSearchResult(id="3", document="Second unique chunk", score=0.85, metadata={"document_id": "d2"}),
        VectorSearchResult(id="4", document="Third unique chunk", score=0.80, metadata={"document_id": "d3"}),
    ]
    embedder = AsyncMock()
    embedder.embed_query.return_value = [0.1, 0.2]

    reranker_inputs = []
    reranker = AsyncMock()

    async def _rerank(query, results, top_n=None):
        reranker_inputs.append([r.id for r in results])
        return list(results)[:top_n]

    reranker.rerank.side_effect = _rerank

    cfg = parse_config(
        {
            "metadata_store": {"provider": "postgresql", "config": {"database_url": "postgresql+asyncpg://u:p@db/app"}},
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "retrieval": {
                "rerank_depth": 2,
                "reranker_top_n": 1,
                "deduplicate_before_rerank": True,
            },
        }
    ).retrieval

    engine = OrganonEngine(
        security_manager=_make_sec(),
        vector_store=vector_store,
        embedding_provider=embedder,
        retrieval_config=cfg,
        reranker=reranker,
    )

    out = await engine.retrieve_documents({"user": "u1"}, "query", top_k=2)
    # Duplicate "2" dropped before rerank, rerank_depth=2 keeps ["1", "3"], reranker_top_n=1 returns ["1"].
    assert reranker_inputs == [["1", "3"]]
    assert [r.id for r in out] == ["1"]

    # Per-query override changes depth dynamically.
    out_override = await engine.retrieve_documents(
        {"user": "u1"}, "query", top_k=3, rerank_depth=3, reranker_top_n=2
    )
    assert reranker_inputs[-1] == ["1", "3", "4"]
    assert [r.id for r in out_override] == ["1", "3"]

    # 2. Retrieval timeout raises RetrievalError.
    async def _slow_search(**kwargs):
        await asyncio.sleep(0.2)
        return []

    vector_store.search.side_effect = _slow_search
    cfg_timeout = parse_config(
        {
            "metadata_store": {"provider": "postgresql", "config": {"database_url": "postgresql+asyncpg://u:p@db/app"}},
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "retrieval": {"retrieval_timeout_seconds": 0.01},
        }
    ).retrieval
    engine_timeout = OrganonEngine(
        security_manager=_make_sec(),
        vector_store=vector_store,
        embedding_provider=embedder,
        retrieval_config=cfg_timeout,
    )
    with pytest.raises(RetrievalError, match="timed out"):
        await engine_timeout.retrieve_documents({"user": "u1"}, "slow query")
