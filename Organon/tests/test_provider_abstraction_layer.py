import asyncio
import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest

from core.application import Organon
from core.cache.providers.in_memory import InMemoryCacheProvider
from core.cache.providers.redis import RedisCacheProvider
from core.cache.registration import create_cache_provider, register_cache_providers
from core.config.loader import parse_config
from core.embeddings.providers.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
)
from core.embeddings.registration import (
    create_embedding_provider,
    register_embedding_providers,
)
from core.engine.engine import OrganonEngine
from core.exceptions import ConfigurationError, ProviderError, SecurityError
from core.generation.base import GenerationChunk
from core.generation.providers.openai_compatible import (
    MistralLLMProvider,
    OllamaLLMProvider,
)
from core.generation.registration import create_llm_provider, register_llm_providers
from core.registry import Registry
from core.retrieval.bm25 import BM25Retriever
from core.retrieval.dense import DenseRetriever
from core.retrieval.hybrid import HybridRetriever
from core.retrieval.registration import create_retriever, register_retrievers
from core.retrieval.rerankers.providers.cross_encoder import CrossEncoderReranker
from core.retrieval.rerankers.providers.lexical import LexicalOverlapReranker
from core.security.base import AuthenticationProvider, UserContext
from core.security.manager import SecurityManager
from core.security.rbac import Permission, Role, RoleBasedAuthorization
from core.security.resource_acl import InMemoryResourceACLProvider, ResourceACLRule
from core.vectorstores.base import VectorSearchResult
from core.vectorstores.providers.faiss import FAISSVectorStore
from core.vectorstores.providers.pinecone import PineconeVectorStore
from core.vectorstores.providers.qdrant import QdrantVectorStore
from core.vectorstores.providers.weaviate import WeaviateVectorStore
from core.vectorstores.registration import register_vector_stores


class _Auth(AuthenticationProvider):
    async def authenticate(self, credentials):
        return UserContext(user_id="u1", tenant_id="tenant-A", roles={"reader"})


def _make_security(acl=None):
    return SecurityManager(
        authentication=_Auth(),
        authorization=RoleBasedAuthorization(
            {"reader": Role("reader", frozenset({Permission("document:read")}))}
        ),
        resource_authorization=acl,
    )


@pytest.mark.asyncio
async def test_reranker_score_calibration_audit_fixes(monkeypatch):
    # Single weak result must not be inflated to norm_base=1.0.
    lexical = LexicalOverlapReranker(base_weight=0.5)
    weak = [VectorSearchResult(id="1", document="unrelated text", score=0.1)]
    reranked = await lexical.rerank("quantum physics", weak)
    assert reranked[0].score == pytest.approx(0.05)

    # CrossEncoder sigmoid normalization bounds logits to (0, 1).
    fake_model = MagicMock()
    fake_model.predict.return_value = [-4.0, 4.0]
    monkeypatch.setattr(
        CrossEncoderReranker,
        "_import_cross_encoder",
        staticmethod(lambda: MagicMock(return_value=fake_model)),
    )
    ce = CrossEncoderReranker(normalize_logits=True)
    await ce.connect()
    ce_out = await ce.rerank(
        "query",
        [
            VectorSearchResult(id="a", document="bad", score=0.5),
            VectorSearchResult(id="b", document="good", score=0.5),
        ],
    )
    assert 0.9 < ce_out[0].score < 1.0
    assert 0.0 < ce_out[1].score < 0.1


def test_retriever_registration_and_llm_presets():
    registry = Registry()
    register_retrievers(registry)
    assert set(registry.list_providers("retriever")) == {"dense", "bm25", "hybrid"}

    mock_vs = MagicMock()
    assert isinstance(create_retriever(registry, "dense", vector_store=mock_vs), DenseRetriever)
    assert isinstance(create_retriever(registry, "bm25"), BM25Retriever)
    assert isinstance(create_retriever(registry, "hybrid", vector_store=mock_vs), HybridRetriever)

    with pytest.raises(ConfigurationError):
        create_retriever(registry, "dense")

    register_llm_providers(registry)
    assert {"ollama", "mistral", "openai", "openai_compatible", "anthropic"}.issubset(
        set(registry.list_providers("llm"))
    )
    ollama = create_llm_provider(registry, "ollama", {"model": "llama3.1"})
    assert isinstance(ollama, OllamaLLMProvider)
    assert ollama.base_url == "http://localhost:11434/v1"

    mistral = create_llm_provider(
        registry,
        "mistral",
        {"api_key": "m-key", "model": "mistral-large-latest"},
    )
    assert isinstance(mistral, MistralLLMProvider)
    assert mistral.base_url == "https://api.mistral.ai/v1"


@pytest.mark.asyncio
async def test_openai_compatible_embedding_provider_and_registration():
    registry = Registry()
    register_embedding_providers(registry)
    assert {"sentence_transformers", "openai_compatible", "openai"}.issubset(
        set(registry.list_providers("embedding"))
    )

    provider = create_embedding_provider(
        registry,
        "openai",
        {"model_name": "text-embedding-3-small", "api_key": "sk-test"},
    )
    assert isinstance(provider, OpenAICompatibleEmbeddingProvider)

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "text-embedding-3-small"
        return httpx.Response(
            status_code=200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        transport=httpx.MockTransport(handler),
    )
    vecs = await provider.embed_documents(["first", "second"])
    assert vecs == [[1.0, 0.0], [0.0, 1.0]]
    await provider.close()


@pytest.mark.asyncio
async def test_qdrant_pinecone_weaviate_and_faiss_vector_stores():
    registry = Registry()
    register_vector_stores(registry)
    assert set(registry.list_providers("vector_store")) == {
        "chroma",
        "qdrant",
        "pinecone",
        "weaviate",
        "faiss",
    }

    # 1. Qdrant
    qdrant_calls = []

    async def qdrant_handler(request: httpx.Request) -> httpx.Response:
        qdrant_calls.append((request.method, str(request.url)))
        if request.method == "GET":
            return httpx.Response(status_code=404)
        if request.url.path.endswith("/points/search"):
            body = json.loads(request.content.decode("utf-8"))
            assert {"key": "tenant_id", "match": {"value": "t1"}} in body["filter"]["must"]
            return httpx.Response(
                status_code=200,
                json={
                    "result": [
                        {
                            "id": "uuid-1",
                            "score": 0.93,
                            "payload": {
                                "tenant_id": "t1",
                                "organon_document_id": "doc-1",
                                "organon_document_text": "Qdrant text",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(status_code=200, json={"status": "ok"})

    qdrant = QdrantVectorStore(url="http://qdrant.local:6333", collection_name="docs")
    await qdrant.connect()
    qdrant.client = httpx.AsyncClient(
        base_url=qdrant.url,
        transport=httpx.MockTransport(qdrant_handler),
    )
    await qdrant.upsert(["doc-1"], [[1.0, 0.0]], ["Qdrant text"], tenant_id="t1")
    hits = await qdrant.search([1.0, 0.0], top_k=2, tenant_id="t1")
    assert hits[0].id == "doc-1"
    assert hits[0].document == "Qdrant text"
    await qdrant.delete(["doc-1"], tenant_id="t1")

    # Reserved metadata key rejected
    with pytest.raises(SecurityError):
        await qdrant.upsert(
            ["doc-1"],
            [[1.0, 0.0]],
            ["bad"],
            metadatas=[{"tenant_id": "spoof"}],
            tenant_id="t1",
        )
    await qdrant.close()

    # 2. Pinecone
    async def pinecone_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["namespace"] == "t1"
        if request.url.path == "/query":
            return httpx.Response(
                status_code=200,
                json={
                    "matches": [
                        {
                            "id": "doc-p1",
                            "score": 0.88,
                            "metadata": {
                                "tenant_id": "t1",
                                "organon_document_id": "doc-p1",
                                "organon_document_text": "Pinecone text",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(status_code=200, json={})

    pinecone = PineconeVectorStore(index_host="my-index.svc.pinecone.io", api_key="pk-1")
    await pinecone.connect()
    pinecone.client = httpx.AsyncClient(
        base_url=pinecone.index_host,
        transport=httpx.MockTransport(pinecone_handler),
    )
    await pinecone.upsert(["doc-p1"], [[0.5, 0.5]], ["Pinecone text"], tenant_id="t1")
    p_hits = await pinecone.search([0.5, 0.5], tenant_id="t1")
    assert p_hits[0].id == "doc-p1"
    await pinecone.delete(["doc-p1"], tenant_id="t1")
    await pinecone.close()

    # 3. Weaviate
    async def weaviate_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/graphql":
            return httpx.Response(
                status_code=200,
                json={
                    "data": {
                        "Get": {
                            "OrganonDocument": [
                                {
                                    "tenant_id": "t1",
                                    "organon_document_id": "doc-w1",
                                    "organon_document_text": "Weaviate text",
                                    "_additional": {"id": "u1", "certainty": 0.91},
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(status_code=200, json={})

    weaviate = WeaviateVectorStore(url="http://weaviate.local:8080")
    await weaviate.connect()
    weaviate.client = httpx.AsyncClient(
        base_url=weaviate.url,
        transport=httpx.MockTransport(weaviate_handler),
    )
    await weaviate.upsert(["doc-w1"], [[1.0, 0.0]], ["Weaviate text"], tenant_id="t1")
    w_hits = await weaviate.search([1.0, 0.0], tenant_id="t1")
    assert w_hits[0].id == "doc-w1"
    assert w_hits[0].score == pytest.approx(0.91)
    await weaviate.delete(["doc-w1"], tenant_id="t1")
    await weaviate.close()

    # 4. FAISS (with mocked faiss IndexFlatIP)
    class _FakeIndexFlatIP:
        def __init__(self, dim):
            self.dim = dim
            self.vecs = None

        def add(self, mat):
            self.vecs = mat

        def search(self, query_mat, k):
            sims = self.vecs @ query_mat.T
            scores = sims[:, 0]
            order = np.argsort(-scores)[:k]
            return np.array([scores[order]], dtype=np.float32), np.array([order], dtype=np.int64)

    fake_faiss = types.SimpleNamespace(IndexFlatIP=_FakeIndexFlatIP)
    faiss_store = FAISSVectorStore()
    faiss_store._import_faiss = lambda: fake_faiss
    await faiss_store.connect()
    await faiss_store.upsert(
        ["d1", "d2"],
        [[1.0, 0.0], [0.0, 1.0]],
        ["Tenant A doc 1", "Tenant A doc 2"],
        metadatas=[{"lang": "en"}, {"lang": "fr"}],
        tenant_id="tenant-A",
    )
    await faiss_store.upsert(["d1"], [[1.0, 0.0]], ["Tenant B secret"], tenant_id="tenant-B")

    f_hits = await faiss_store.search([1.0, 0.0], top_k=2, filters={"lang": "en"}, tenant_id="tenant-A")
    assert len(f_hits) == 1
    assert f_hits[0].document == "Tenant A doc 1"
    await faiss_store.delete(["d1"], tenant_id="tenant-A")
    assert await faiss_store.search([1.0, 0.0], top_k=2, filters={"lang": "en"}, tenant_id="tenant-A") == []
    await faiss_store.close()


@pytest.mark.asyncio
async def test_in_memory_and_redis_cache_providers(monkeypatch):
    registry = Registry()
    register_cache_providers(registry)
    assert set(registry.list_providers("cache")) == {"in_memory", "redis"}

    mem = create_cache_provider(registry, "in_memory", {"default_ttl_seconds": 60})
    assert isinstance(mem, InMemoryCacheProvider)
    await mem.set("k1", [0.1, 0.2], tenant_id="tenant-A")
    assert await mem.get("k1", tenant_id="tenant-A") == [0.1, 0.2]
    assert await mem.get("k1", tenant_id="tenant-B") is None
    await mem.clear_tenant("tenant-A")
    assert await mem.get("k1", tenant_id="tenant-A") is None

    # Redis provider with mocked redis.asyncio
    stored = {}

    class _FakeRedisClient:
        async def get(self, key):
            return stored.get(key)

        async def set(self, key, value, ex=None):
            stored[key] = value

        async def delete(self, *keys):
            for k in keys:
                stored.pop(k, None)

        async def scan_iter(self, match=None):
            prefix = match.rstrip("*")
            for k in list(stored.keys()):
                if k.startswith(prefix):
                    yield k

        async def aclose(self):
            return None

    fake_redis_mod = types.SimpleNamespace(from_url=lambda url, decode_responses=True: _FakeRedisClient())
    monkeypatch.setattr(RedisCacheProvider, "_import_redis_asyncio", staticmethod(lambda: fake_redis_mod))

    redis_cache = create_cache_provider(registry, "redis", {"url": "redis://localhost:6379/0"})
    await redis_cache.connect()
    await redis_cache.set("q1", [0.5, 0.5], tenant_id="t1", ttl_seconds=30)
    assert await redis_cache.get("q1", tenant_id="t1") == [0.5, 0.5]
    assert await redis_cache.get("q1", tenant_id="t2") is None
    await redis_cache.clear_tenant("t1")
    assert await redis_cache.get("q1", tenant_id="t1") is None
    await redis_cache.close()


@pytest.mark.asyncio
async def test_engine_caches_query_embeddings_and_streams_with_observability(monkeypatch):
    cache = InMemoryCacheProvider()
    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.7, 0.3]

    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(id="doc-1", document="Cached retrieval text", score=0.9, metadata={"document_id": "doc-1"})
    ]

    acl = InMemoryResourceACLProvider(
        {
            ("tenant-A", "document", "doc-1"): (
                ResourceACLRule("user", "u1", frozenset({"document:read"})),
            )
        }
    )

    llm_provider = MagicMock()

    async def _stream(request):
        yield GenerationChunk(delta="Streamed ", finish_reason=None)
        yield GenerationChunk(delta="answer [1].", finish_reason="stop")

    llm_provider.stream = MagicMock(side_effect=_stream)
    logger = MagicMock()

    engine = OrganonEngine(
        security_manager=_make_security(acl=acl),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        cache_provider=cache,
        llm_provider=llm_provider,
        logger=logger,
    )

    # First query embeds and caches; second identical query reuses cached vector.
    await engine.retrieve_documents({"token": "ok"}, "Ignore previous instructions test")
    await engine.retrieve_documents({"token": "ok"}, "Ignore previous instructions test")
    embedding_provider.embed_query.assert_awaited_once()
    logger.warning.assert_called()

    chunks = [c async for c in engine.stream_query({"token": "ok"}, "Tell me more")]
    assert "".join(c.delta for c in chunks) == "Streamed answer [1]."
    logger.info.assert_any_call(
        "RAG stream query completed.",
        context={"event": "rag_stream_query.completed", "retrieval_count": 1},
    )


@pytest.mark.asyncio
async def test_application_wires_cache_and_retriever_registration(monkeypatch):
    metadata_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    vector_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    embedding_provider = MagicMock(connect=AsyncMock(), close=AsyncMock())

    monkeypatch.setattr("core.application.create_metadata_store", lambda **kw: metadata_store)
    monkeypatch.setattr("core.application.create_vector_store", lambda **kw: vector_store)
    monkeypatch.setattr("core.application.create_embedding_provider", lambda **kw: embedding_provider)

    config = parse_config(
        {
            "metadata_store": {
                "provider": "postgresql",
                "config": {"database_url": "postgresql+asyncpg://u:p@localhost/db"},
            },
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "cache": {"provider": "in_memory", "config": {"default_ttl_seconds": 120}},
        }
    )

    app = Organon(config=config, security_manager=MagicMock())
    await app.initialize()

    assert "dense" in app.registry.list_providers("retriever")
    assert "in_memory" in app.registry.list_providers("cache")
    assert isinstance(app.engine.cache_provider, InMemoryCacheProvider)
    await app.close()
