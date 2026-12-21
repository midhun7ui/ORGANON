
import math

import pytest
import pytest_asyncio

import core.vectorstores.providers.chroma as chroma_module
from core.exceptions import ConfigurationError, SecurityError
from core.vectorstores.providers.chroma import ChromaVectorStore


@pytest_asyncio.fixture
async def chroma_store():
    store = ChromaVectorStore(
        host="localhost",
        port=8000,
        collection_name="organon_pytest",
    )

    await store.connect()

    async def cleanup():
        # Clean up standard test documents.
        await store.delete(
            ids=["test-doc-1", "test-doc-2"],
            tenant_id="tenant-001",
        )

        # Clean up Tenant A test documents.
        await store.delete(
            ids=["shared-doc-001", "shared-delete-001", "security-test-3"],
            tenant_id="tenant-A",
        )

        # Clean up Tenant B test documents.
        await store.delete(
            ids=["shared-doc-001", "shared-delete-001", "tenant-filter-test"],
            tenant_id="tenant-B",
        )

    # Start every test with a clean state.
    await cleanup()

    try:
        yield store
    finally:
        # Clean up after every test, even if it fails.
        await cleanup()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_upsert(chroma_store):
    await chroma_store.upsert(
        ids=["test-doc-1", "test-doc-2"],
        vectors=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        documents=[
            "Python is a programming language.",
            "React is a JavaScript library.",
        ],
        metadatas=[
            {"category": "python"},
            {"category": "javascript"},
        ],
        tenant_id="tenant-001",
    )

    assert chroma_store.collection is not None
    assert await chroma_store.collection.count() == 2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_search(chroma_store):
    await chroma_store.upsert(
        ids=["test-doc-1", "test-doc-2"],
        vectors=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        documents=[
            "Python is a programming language.",
            "React is a JavaScript library.",
        ],
        tenant_id="tenant-001",
    )

    results = await chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=2,
        tenant_id="tenant-001",
    )

    assert len(results) == 2
    assert results[0].id == "test-doc-1"
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.0)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_metadata_filter(chroma_store):
    await chroma_store.upsert(
        ids=["test-doc-1", "test-doc-2"],
        vectors=[
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
        ],
        documents=[
            "Python is a programming language.",
            "Django is a Python web framework.",
        ],
        metadatas=[
            {"category": "python"},
            {"category": "django"},
        ],
        tenant_id="tenant-001",
    )

    results = await chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
        filters={"category": "django"},
        tenant_id="tenant-001",
    )

    assert len(results) == 1
    assert results[0].id == "test-doc-2"
    assert results[0].metadata["category"] == "django"
    assert results[0].metadata["tenant_id"] == "tenant-001"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_delete(chroma_store):
    await chroma_store.upsert(
        ids=["test-doc-1", "test-doc-2"],
        vectors=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        documents=[
            "Python documentation.",
            "React documentation.",
        ],
        tenant_id="tenant-001",
    )

    # Delete one document within the specified tenant.
    await chroma_store.delete(
        ids=["test-doc-1"],
        tenant_id="tenant-001",
    )

    # Search for the remaining documents.
    results = await chroma_store.search(
        query_vector=[0.0, 1.0, 0.0],
        top_k=5,
        tenant_id="tenant-001",
    )

    assert len(results) == 1
    assert results[0].id == "test-doc-2"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_tenant_duplicate_ids(chroma_store):
    # Tenant A stores a document.
    await chroma_store.upsert(
        ids=["shared-doc-001"],
        vectors=[[1.0, 0.0, 0.0]],
        documents=["Private document belonging to Tenant A."],
        tenant_id="tenant-A",
    )

    # Tenant B stores a document with the same original ID.
    await chroma_store.upsert(
        ids=["shared-doc-001"],
        vectors=[[0.0, 1.0, 0.0]],
        documents=["Private document belonging to Tenant B."],
        tenant_id="tenant-B",
    )

    # Search as Tenant A.
    tenant_a_results = await chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
        tenant_id="tenant-A",
    )

    # Search as Tenant B.
    tenant_b_results = await chroma_store.search(
        query_vector=[0.0, 1.0, 0.0],
        top_k=5,
        tenant_id="tenant-B",
    )

    assert len(tenant_a_results) == 1
    assert len(tenant_b_results) == 1

    assert tenant_a_results[0].id == "shared-doc-001"
    assert tenant_b_results[0].id == "shared-doc-001"

    assert tenant_a_results[0].document == (
        "Private document belonging to Tenant A."
    )

    assert tenant_b_results[0].document == (
        "Private document belonging to Tenant B."
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_tenant_delete_isolation(chroma_store):
    # Both tenants store a document with the same original ID.
    await chroma_store.upsert(
        ids=["shared-delete-001"],
        vectors=[[1.0, 0.0, 0.0]],
        documents=["Tenant A private document."],
        tenant_id="tenant-A",
    )

    await chroma_store.upsert(
        ids=["shared-delete-001"],
        vectors=[[0.0, 1.0, 0.0]],
        documents=["Tenant B private document."],
        tenant_id="tenant-B",
    )

    # Tenant A deletes its document.
    await chroma_store.delete(
        ids=["shared-delete-001"],
        tenant_id="tenant-A",
    )

    # Search as Tenant A.
    tenant_a_results = await chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
        tenant_id="tenant-A",
    )

    # Search as Tenant B.
    tenant_b_results = await chroma_store.search(
        query_vector=[0.0, 1.0, 0.0],
        top_k=5,
        tenant_id="tenant-B",
    )

    assert len(tenant_a_results) == 0

    assert len(tenant_b_results) == 1
    assert tenant_b_results[0].document == "Tenant B private document."


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_tenant_filter_cannot_be_overridden(chroma_store):
    # Store a document belonging to Tenant B.
    await chroma_store.upsert(
        ids=["tenant-filter-test"],
        vectors=[[1.0, 0.0, 0.0]],
        documents=["Private document belonging to Tenant B."],
        tenant_id="tenant-B",
    )

    # Tenant A attempts to search using Tenant B's tenant_id filter.
    results = await chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
        filters={"tenant_id": "tenant-B"},
        tenant_id="tenant-A",
    )

    # Tenant A must never receive Tenant B's document.
    assert len(results) == 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_rejects_reserved_tenant_metadata(chroma_store):

    with pytest.raises(SecurityError):
        await chroma_store.upsert(
            ids=["security-test-1"],
            vectors=[[0.1, 0.2, 0.3]],
            documents=["Test document"],
            metadatas=[{"tenant_id": "tenant-B"}],
            tenant_id="tenant-A",
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_rejects_reserved_document_id_metadata(chroma_store):

    with pytest.raises(SecurityError):
        await chroma_store.upsert(
            ids=["security-test-2"],
            vectors=[[0.1, 0.2, 0.3]],
            documents=["Test document"],
            metadatas=[{"organon_document_id": "fake-id"}],
            tenant_id="tenant-A",
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chroma_accepts_custom_metadata(chroma_store):

    await chroma_store.upsert(
        ids=["security-test-3"],
        vectors=[[0.1, 0.2, 0.3]],
        documents=["Test document"],
        metadatas=[{"category": "research"}],
        tenant_id="tenant-A",
    )

    results = await chroma_store.search(
        query_vector=[0.1, 0.2, 0.3],
        tenant_id="tenant-A",
    )

    assert len(results) > 0
    assert results[0].metadata["category"] == "research"
    assert results[0].metadata["tenant_id"] == "tenant-A"

def test_chroma_rejects_invalid_port():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="localhost",
            port=70000,
            collection_name="organon_test",
        )

def test_chroma_rejects_invalid_host():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="",
            port=8000,
            collection_name="organon_test",
        )

def test_chroma_rejects_whitespace_host():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="   ",
            port=8000,
            collection_name="organon_test",
        )

def test_chroma_rejects_invalid_collection_name():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="localhost",
            port=8000,
            collection_name="   ",
        )

def test_chroma_rejects_boolean_port():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="localhost",
            port=True,
            collection_name="organon_test",
        )

def test_chroma_rejects_string_port():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="localhost",
            port="8000",
            collection_name="organon_test",
        )

def test_chroma_rejects_zero_port():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="localhost",
            port=0,
            collection_name="organon_test",
        )

def test_chroma_accepts_maximum_valid_port():
    store = ChromaVectorStore(
        host="localhost",
        port=65535,
        collection_name="organon_test",
    )

    assert store.port == 65535

def test_chroma_accepts_minimum_valid_port():
    store = ChromaVectorStore(
        host="localhost",
        port=1,
        collection_name="organon_test",
    )

    assert store.port == 1

def test_chroma_rejects_port_above_maximum():
    with pytest.raises(ConfigurationError):
        ChromaVectorStore(
            host="localhost",
            port=65536,
            collection_name="organon_test",
        )


def _matches_where(metadata: dict, where: dict | None) -> bool:
    """Evaluate simple ChromaDB equality and $and filter expressions."""
    if not where:
        return True
    if "$and" in where:
        return all(_matches_where(metadata, clause) for clause in where["$and"])
    return all(metadata.get(key) == value for key, value in where.items())


def _cosine_distance(a: list[float], b: list[float]) -> float:
    """Compute cosine distance matching ChromaDB's cosine metric."""
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)
    return 1.0 - similarity


class _FakeChromaCollection:
    """In-memory async fake mirroring the ChromaDB collection API."""

    def __init__(self, name: str, metadata: dict | None = None) -> None:
        self.name = name
        self.metadata = metadata
        self.records: dict[str, tuple[list[float], str, dict]] = {}
        self.last_query_where: dict | None = None

    async def count(self) -> int:
        return len(self.records)

    async def upsert(self, *, ids, embeddings, documents, metadatas) -> None:
        for doc_id, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
            self.records[doc_id] = (list(emb), doc, dict(meta))

    async def query(self, *, query_embeddings, n_results, where=None) -> dict:
        self.last_query_where = where
        query_vec = query_embeddings[0]
        matched = []
        for doc_id, (emb, doc, meta) in self.records.items():
            if _matches_where(meta, where):
                dist = _cosine_distance(query_vec, emb)
                matched.append((dist, doc_id, doc, dict(meta)))

        matched.sort(key=lambda item: item[0])
        top = matched[:n_results]

        return {
            "ids": [[item[1] for item in top]],
            "documents": [[item[2] for item in top]],
            "metadatas": [[item[3] for item in top]],
            "distances": [[item[0] for item in top]],
        }

    async def delete(self, *, ids, where=None) -> None:
        for doc_id in ids:
            record = self.records.get(doc_id)
            if record is not None and _matches_where(record[2], where):
                del self.records[doc_id]


class _FakeAsyncChromaClient:
    """In-memory async fake for chromadb.AsyncHttpClient."""

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.collections: dict[str, _FakeChromaCollection] = {}

    async def get_or_create_collection(self, *, name: str, metadata: dict | None = None):
        if name not in self.collections:
            self.collections[name] = _FakeChromaCollection(name=name, metadata=metadata)
        return self.collections[name]


@pytest_asyncio.fixture
async def unit_chroma_store(monkeypatch):
    clients: list[_FakeAsyncChromaClient] = []

    async def _fake_async_http_client(*, host: str, port: int):
        client = _FakeAsyncChromaClient(host=host, port=port)
        clients.append(client)
        return client

    monkeypatch.setattr(chroma_module.chromadb, "AsyncHttpClient", _fake_async_http_client)

    store = ChromaVectorStore(
        host="localhost",
        port=8000,
        collection_name="organon_unit",
    )
    await store.connect()
    return store


@pytest.mark.asyncio
async def test_unit_chroma_connect_initializes_cosine_collection(unit_chroma_store):
    assert unit_chroma_store.client is not None
    assert unit_chroma_store.collection is not None
    assert unit_chroma_store.collection.name == "organon_unit"
    assert unit_chroma_store.collection.metadata == {"hnsw:space": "cosine"}


@pytest.mark.asyncio
async def test_unit_chroma_upsert_and_search(unit_chroma_store):
    await unit_chroma_store.upsert(
        ids=["doc-1", "doc-2"],
        vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        documents=["Python guide", "React guide"],
        metadatas=[{"category": "python"}, {"category": "javascript"}],
        tenant_id="tenant-001",
    )

    assert await unit_chroma_store.collection.count() == 2

    results = await unit_chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=2,
        tenant_id="tenant-001",
    )

    assert len(results) == 2
    assert results[0].id == "doc-1"
    assert results[0].score == pytest.approx(1.0)
    assert results[0].metadata == {"category": "python", "tenant_id": "tenant-001"}
    assert "organon_document_id" not in results[0].metadata
    assert results[1].score == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_unit_chroma_tenant_isolation_and_filter_protection(unit_chroma_store):
    await unit_chroma_store.upsert(
        ids=["shared-id"],
        vectors=[[1.0, 0.0, 0.0]],
        documents=["Tenant A secret"],
        metadatas=[{"category": "finance"}],
        tenant_id="tenant-A",
    )
    await unit_chroma_store.upsert(
        ids=["shared-id"],
        vectors=[[1.0, 0.0, 0.0]],
        documents=["Tenant B secret"],
        metadatas=[{"category": "finance"}],
        tenant_id="tenant-B",
    )

    tenant_a_results = await unit_chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
        filters={"category": "finance"},
        tenant_id="tenant-A",
    )
    assert len(tenant_a_results) == 1
    assert tenant_a_results[0].document == "Tenant A secret"
    assert unit_chroma_store.collection.last_query_where == {
        "$and": [{"tenant_id": "tenant-A"}, {"category": "finance"}]
    }

    override_attempt = await unit_chroma_store.search(
        query_vector=[1.0, 0.0, 0.0],
        top_k=5,
        filters={"tenant_id": "tenant-B"},
        tenant_id="tenant-A",
    )
    assert override_attempt == []


@pytest.mark.asyncio
async def test_unit_chroma_delete_isolated_to_tenant(unit_chroma_store):
    await unit_chroma_store.upsert(
        ids=["shared-id"],
        vectors=[[1.0, 0.0, 0.0]],
        documents=["Tenant A doc"],
        tenant_id="tenant-A",
    )
    await unit_chroma_store.upsert(
        ids=["shared-id"],
        vectors=[[0.0, 1.0, 0.0]],
        documents=["Tenant B doc"],
        tenant_id="tenant-B",
    )

    await unit_chroma_store.delete(ids=["shared-id"], tenant_id="tenant-A")

    assert await unit_chroma_store.search([1.0, 0.0, 0.0], tenant_id="tenant-A") == []
    tenant_b = await unit_chroma_store.search([0.0, 1.0, 0.0], tenant_id="tenant-B")
    assert len(tenant_b) == 1
    assert tenant_b[0].document == "Tenant B doc"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reserved_metadata",
    [{"tenant_id": "tenant-B"}, {"organon_document_id": "fake-id"}],
)
async def test_unit_chroma_rejects_reserved_metadata(unit_chroma_store, reserved_metadata):
    with pytest.raises(SecurityError):
        await unit_chroma_store.upsert(
            ids=["doc-1"],
            vectors=[[0.1, 0.2, 0.3]],
            documents=["Test document"],
            metadatas=[reserved_metadata],
            tenant_id="tenant-A",
        )


@pytest.mark.asyncio
async def test_unit_chroma_requires_connection_and_tenant():
    disconnected = ChromaVectorStore()

    with pytest.raises(RuntimeError, match="not connected"):
        await disconnected.upsert(["id-1"], [[0.1, 0.2]], ["doc"], tenant_id="t1")
    with pytest.raises(RuntimeError, match="not connected"):
        await disconnected.search([0.1, 0.2], tenant_id="t1")
    with pytest.raises(RuntimeError, match="not connected"):
        await disconnected.delete(["id-1"], tenant_id="t1")

    disconnected.collection = _FakeChromaCollection("organon")
    with pytest.raises(ValueError, match="tenant_id"):
        await disconnected.upsert(["id-1"], [[0.1, 0.2]], ["doc"], tenant_id="  ")
    with pytest.raises(ValueError, match="tenant_id"):
        await disconnected.search([0.1, 0.2], tenant_id="")
    with pytest.raises(ValueError, match="tenant_id"):
        await disconnected.delete(["id-1"], tenant_id="  ")
