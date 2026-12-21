from unittest.mock import AsyncMock, MagicMock

import pytest

from core.application import Organon
from core.chunking.providers.recursive import RecursiveCharacterChunker
from core.config.loader import parse_config
from core.config.schema import IngestionConfig, OrganonConfig, ProviderConfig
from core.documents.base import Document
from core.documents.models import DocumentRecord, DocumentVersion, VersionStatus
from core.engine.engine import OrganonEngine
from core.engine.security_context import SecurityContext
from core.exceptions import (
    AuthorizationError,
    ConfigurationError,
    SecurityError,
    ValidationError,
)
from core.ingestion.models import IngestionItem
from core.ingestion.pipeline import IngestionPipeline
from core.ingestion.preprocessors.normalizer import TextNormalizationPreprocessor
from core.ingestion.preprocessors.pii import PIIRedactionPreprocessor
from core.ingestion.preprocessors.security import SecurityScannerPreprocessor


def _build_metadata_store_mock():
    metadata_store = AsyncMock()
    metadata_store.get_document.return_value = None
    metadata_store.create_document.side_effect = lambda record: record
    counter = {"n": 0}

    def _create_version(document_id, tenant_id):
        counter["n"] += 1
        return DocumentVersion(
            id=f"ver-{counter['n']}",
            document_id=document_id,
            version_number=counter["n"],
            status=VersionStatus.PROCESSING,
        )

    def _activate_version(document_id, version_id, tenant_id):
        return DocumentVersion(
            id=version_id,
            document_id=document_id,
            version_number=1,
            status=VersionStatus.ACTIVE,
        )

    metadata_store.create_version.side_effect = _create_version
    metadata_store.activate_version.side_effect = _activate_version
    return metadata_store


@pytest.mark.asyncio
async def test_pipeline_ingest_document_runs_preprocessors_and_returns_result():
    loader = AsyncMock()
    loader.load.return_value = [
        Document(
            content="Email alice@example.com\r\n\r\n\r\nPlease review.",
            metadata={"source": "policy.txt"},
        )
    ]
    embedding_provider = AsyncMock()
    embedding_provider.embed_documents.return_value = [[0.1, 0.2, 0.3]]
    vector_store = AsyncMock()
    metadata_store = _build_metadata_store_mock()

    pipeline = IngestionPipeline(
        document_loader=loader,
        chunker=RecursiveCharacterChunker(chunk_size=500, overlap=50),
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        metadata_store=metadata_store,
        preprocessors=[
            SecurityScannerPreprocessor(),
            PIIRedactionPreprocessor(),
            TextNormalizationPreprocessor(),
        ],
    )

    result = await pipeline.ingest_document(
        source="policy.txt",
        document_id="doc-001",
        tenant_id="tenant-A",
        metadata={"department": "legal"},
    )

    assert result.document_id == "doc-001"
    assert result.tenant_id == "tenant-A"
    assert result.version_id == "ver-1"
    assert result.status == "active"
    assert result.chunk_count == 1
    assert result.redacted_count == 1
    assert result.security_flagged is False
    assert isinstance(result.content_hash, str) and len(result.content_hash) == 64

    stored_kwargs = vector_store.upsert.await_args.kwargs
    assert "[REDACTED_EMAIL]" in stored_kwargs["documents"][0]
    assert "alice@example.com" not in stored_kwargs["documents"][0]
    assert stored_kwargs["metadatas"][0]["department"] == "legal"


@pytest.mark.asyncio
async def test_pipeline_rejects_reserved_caller_metadata():
    loader = AsyncMock()
    loader.load.return_value = [Document(content="hello")]
    pipeline = IngestionPipeline(
        document_loader=loader,
        chunker=RecursiveCharacterChunker(),
        embedding_provider=AsyncMock(),
        vector_store=AsyncMock(),
        metadata_store=_build_metadata_store_mock(),
    )

    with pytest.raises(SecurityError, match="reserved"):
        await pipeline.ingest_document(
            source="a.txt",
            document_id="doc-1",
            tenant_id="tenant-A",
            metadata={"tenant_id": "tenant-B"},
        )


@pytest.mark.asyncio
async def test_pipeline_ingest_batch_handles_partial_failures():
    loader = AsyncMock()

    async def _load(src):
        if "bad" in str(src):
            raise RuntimeError("Unreadable file")
        return [Document(content=f"Content from {src}")]

    loader.load.side_effect = _load
    embedding_provider = AsyncMock()
    embedding_provider.embed_documents.return_value = [[0.5, 0.5]]
    vector_store = AsyncMock()
    metadata_store = _build_metadata_store_mock()

    pipeline = IngestionPipeline(
        document_loader=loader,
        chunker=RecursiveCharacterChunker(),
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    batch = await pipeline.ingest_batch(
        items=[
            IngestionItem(source="good.txt", document_id="doc-1"),
            IngestionItem(source="bad.txt", document_id="doc-2"),
        ],
        tenant_id="tenant-A",
        max_concurrency=2,
    )

    assert batch.total == 2
    assert batch.succeeded == 1
    assert batch.failed == 1
    assert batch.results[0].status == "active"
    assert batch.results[1].status == "failed"
    assert "Unreadable file" in batch.results[1].error


@pytest.mark.asyncio
async def test_engine_ingest_document_and_batch_enforce_authz_and_wire_pipeline(tmp_path):
    doc1 = tmp_path / "one.txt"
    doc1.write_text("Contact ops@organon.dev for access.", encoding="utf-8")
    doc2 = tmp_path / "two.md"
    doc2.write_text("# Architecture\n\nModular RAG.", encoding="utf-8")

    security_context = SecurityContext(
        user_id="user-1",
        tenant_id="tenant-A",
        permissions=frozenset({"document:write"}),
    )
    security_manager = AsyncMock()
    security_manager.authorize_resources.return_value = security_context

    embedding_provider = AsyncMock()
    embedding_provider.embed_documents.return_value = [[0.2, 0.8]]
    vector_store = AsyncMock()
    metadata_store = _build_metadata_store_mock()

    engine = OrganonEngine(
        security_manager=security_manager,
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        metadata_store=metadata_store,
    )

    single = await engine.ingest_document(
        credentials={"token": "ok"},
        source=doc1,
        document_id="doc-txt-1",
    )
    assert single.status == "active"
    assert single.redacted_count == 1
    security_manager.authorize_resources.assert_awaited_with(
        credentials={"token": "ok"},
        action="document:write",
        resource_ids=["doc-txt-1"],
        resource_type="document",
    )

    batch = await engine.ingest_documents_batch(
        credentials={"token": "ok"},
        items=[
            IngestionItem(source=doc1, document_id="doc-txt-2"),
            IngestionItem(source=doc2, document_id="doc-md-1"),
        ],
    )
    assert batch.total == 2
    assert batch.succeeded == 2
    assert batch.failed == 0


@pytest.mark.asyncio
async def test_engine_ingest_document_requires_metadata_store_and_authz():
    security_manager = AsyncMock()
    security_manager.authorize_resources.return_value = SecurityContext(
        user_id="u1",
        tenant_id="t1",
        permissions=frozenset({"document:write"}),
    )

    engine = OrganonEngine(
        security_manager=security_manager,
        vector_store=AsyncMock(),
        embedding_provider=AsyncMock(),
    )

    with pytest.raises(ConfigurationError, match="MetadataStore"):
        await engine.ingest_document(
            credentials={"token": "ok"},
            source="notes.txt",
            document_id="doc-1",
        )

    security_manager.authorize_resources.side_effect = AuthorizationError("Denied")
    with pytest.raises(AuthorizationError):
        await engine.ingest_document(
            credentials={"token": "bad"},
            source="notes.txt",
            document_id="doc-1",
        )

    with pytest.raises(ValidationError):
        await engine.ingest_documents_batch(credentials={"token": "ok"}, items=[])


@pytest.mark.asyncio
async def test_application_wires_metadata_store_and_preprocessors_to_engine(monkeypatch):
    metadata_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    vector_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    embedding_provider = MagicMock(connect=AsyncMock(), close=AsyncMock())

    monkeypatch.setattr("core.application.create_metadata_store", lambda **kw: metadata_store)
    monkeypatch.setattr("core.application.create_vector_store", lambda **kw: vector_store)
    monkeypatch.setattr("core.application.create_embedding_provider", lambda **kw: embedding_provider)

    config = parse_config(
        {
            "metadata_store": {"provider": "postgresql", "config": {"database_url": "postgresql+asyncpg://u:p@localhost/db"}},
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "ingestion": {
                "chunker": {"provider": "structure_aware", "config": {"chunk_size": 800, "overlap": 80}},
                "preprocessors": ["security_scanner", "text_normalizer"],
                "max_concurrency": 2,
            },
        }
    )

    app = Organon(config=config, security_manager=MagicMock())
    await app.initialize()

    assert "security_scanner" in app.registry.list_providers("preprocessor")
    assert "pii_redaction" in app.registry.list_providers("preprocessor")
    assert "text_normalizer" in app.registry.list_providers("preprocessor")
    assert app.engine.metadata_store is metadata_store
    assert app.engine.registry is app.registry
    assert app.engine.ingestion_config.chunker.provider == "structure_aware"
    assert app.engine.ingestion_config.max_concurrency == 2

    await app.close()


def test_ingestion_config_validation():
    cfg = IngestionConfig()
    cfg.validate()

    with pytest.raises(ValueError):
        IngestionConfig(max_concurrency=0).validate()

    with pytest.raises(ValueError):
        IngestionConfig(preprocessors=["  "]).validate()

    full = OrganonConfig(
        metadata_store=ProviderConfig("postgresql", {}),
        vector_store=ProviderConfig("chroma", {}),
        embedding=ProviderConfig("sentence_transformers", {}),
        ingestion=cfg,
    )
    full.validate()
